"""
Avaliacao no test set fixo do STL-10 (8.000 imagens):
  Self-training MULTI (Trial 302, threshold=0.366, MAX_ITER=10, early stop patience=3)

Splits e arquitetura identicos ao experimento original.
Roda na GPU do liae-daniela.

Os outros 3 numeros do STL ja existem (do baseline_stl10.py):
  - Sup. completo 4250: 0,7301
  - Baseline 500:       0,4948
  - Semi mono (T155):   0,4706
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time
import copy
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import STL10
import torchvision.transforms as transforms

print(f"PyTorch {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ==============================================
# CONFIG — identica ao experimento
# ==============================================

N_LABELED = 500
VAL_OPTUNA_SAMPLES = 750
N_UNLABELED_POOL = 20000
MAX_ITER = 10
PREDICT_BATCH_SIZE = 256
N_CLASSES = 10

STL10_MEAN = [0.4467, 0.4398, 0.4066]
STL10_STD = [0.2603, 0.2566, 0.2713]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

# Config EXATA do melhor trial multi (Trial 302 Pareto, val_acc=0.4827)
BEST = dict(
    n_filters1=64, n_filters2=128, n_filters3=128,
    n_fc1=512, n_fc2=256,
    dropout_conv=0.1254233401144094, dropout_fc=0.2468268065710423,
    use_block4=False, n_filters4=0,
    batch_size=128, lr=0.0003568426123255, weight_decay=2.2887381144600957e-05,
    n_epochs=20, threshold_fixo=0.3659565028629208,
)

# ==============================================
# TRANSFORMS — identicos ao experimento
# ==============================================

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(96, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=STL10_MEAN, std=STL10_STD),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=STL10_MEAN, std=STL10_STD),
])

# ==============================================
# DATASETS
# ==============================================

class AugmentedDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img = Image.fromarray(np.transpose(self.images[idx], (1, 2, 0)))
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, self.labels[idx]

class PredictionDataset(Dataset):
    def __init__(self, images, transform=None):
        self.images = images
        self.transform = transform
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img = Image.fromarray(np.transpose(self.images[idx], (1, 2, 0)))
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img

# ==============================================
# CNN — identica ao experimento
# ==============================================

class STL10_CNN_Variavel(nn.Module):
    def __init__(self, n_filters1=64, n_filters2=128, n_filters3=256,
                 n_fc1=512, n_fc2=256, dropout_conv=0.25, dropout_fc=0.3,
                 use_block4=False, n_filters4=512):
        super().__init__()
        self.use_block4 = use_block4
        self.block1 = nn.Sequential(
            nn.Conv2d(3, n_filters1, 3, padding=1), nn.BatchNorm2d(n_filters1), nn.ReLU(),
            nn.Conv2d(n_filters1, n_filters1, 3, padding=1), nn.BatchNorm2d(n_filters1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_conv))
        self.block2 = nn.Sequential(
            nn.Conv2d(n_filters1, n_filters2, 3, padding=1), nn.BatchNorm2d(n_filters2), nn.ReLU(),
            nn.Conv2d(n_filters2, n_filters2, 3, padding=1), nn.BatchNorm2d(n_filters2), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_conv))
        self.block3 = nn.Sequential(
            nn.Conv2d(n_filters2, n_filters3, 3, padding=1), nn.BatchNorm2d(n_filters3), nn.ReLU(),
            nn.Conv2d(n_filters3, n_filters3, 3, padding=1), nn.BatchNorm2d(n_filters3), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_conv))
        if use_block4:
            self.block4 = nn.Sequential(
                nn.Conv2d(n_filters3, n_filters4, 3, padding=1), nn.BatchNorm2d(n_filters4), nn.ReLU(),
                nn.Conv2d(n_filters4, n_filters4, 3, padding=1), nn.BatchNorm2d(n_filters4), nn.ReLU(),
                nn.MaxPool2d(2), nn.Dropout2d(dropout_conv))
            flat_size = n_filters4 * 6 * 6
        else:
            self.block4 = None
            flat_size = n_filters3 * 12 * 12
        self.fc_block = nn.Sequential(
            nn.Linear(flat_size, n_fc1), nn.ReLU(), nn.Dropout(dropout_fc),
            nn.Linear(n_fc1, n_fc2), nn.ReLU(), nn.Dropout(dropout_fc * 0.5),
            nn.Linear(n_fc2, N_CLASSES))

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        if self.block4 is not None:
            x = self.block4(x)
        x = x.view(x.size(0), -1)
        return self.fc_block(x)

# ==============================================
# AUXILIARES
# ==============================================

def predict_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
    model.eval()
    loader = DataLoader(PredictionDataset(X, transform=eval_transform),
                        batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    all_preds = []
    with torch.no_grad():
        for batch_X in loader:
            preds = model(batch_X.to(DEVICE)).argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
    return np.concatenate(all_preds)

def predict_proba_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
    model.eval()
    loader = DataLoader(PredictionDataset(X, transform=eval_transform),
                        batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    all_probs = []
    with torch.no_grad():
        for batch_X in loader:
            probs = F.softmax(model(batch_X.to(DEVICE)), dim=1)
            all_probs.append(probs.cpu().numpy())
    return np.vstack(all_probs)

def train_model(X_train, y_train, n_epochs, batch_size, lr, weight_decay,
                n_filters1, n_filters2, n_filters3, n_fc1, n_fc2,
                dropout_conv, dropout_fc, use_block4, n_filters4,
                optimizer_type='adamw'):
    modelo = STL10_CNN_Variavel(
        n_filters1=n_filters1, n_filters2=n_filters2, n_filters3=n_filters3,
        n_fc1=n_fc1, n_fc2=n_fc2, dropout_conv=dropout_conv, dropout_fc=dropout_fc,
        use_block4=use_block4, n_filters4=n_filters4,
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    if optimizer_type == 'adamw':
        opt = optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = optim.Adam(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader = DataLoader(
        AugmentedDataset(X_train, y_train, transform=train_transform),
        batch_size=min(batch_size, len(X_train)),
        shuffle=True, num_workers=2, pin_memory=True)
    scheduler = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
        steps_per_epoch=len(train_loader), epochs=n_epochs)
    modelo.train()
    for epoch in range(n_epochs):
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.long().to(DEVICE)
            opt.zero_grad()
            loss = criterion(modelo(batch_X), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            scheduler.step()
    return modelo

# ==============================================
# CARREGAR DADOS — mesmos splits do experimento
# ==============================================

print("\nCarregando STL-10...")
stl10_train = STL10(root='./cache_stl10', split='train', download=True)
stl10_test = STL10(root='./cache_stl10', split='test', download=True)
stl10_unlabeled = STL10(root='./cache_stl10', split='unlabeled', download=True)

X_train_all = stl10_train.data
y_train_all = np.array(stl10_train.labels, dtype=np.int64)
X_test = stl10_test.data
y_test = np.array(stl10_test.labels, dtype=np.int64)

X_unlabeled_full = stl10_unlabeled.data
rng_pool = np.random.RandomState(42)
pool_indices = rng_pool.choice(len(X_unlabeled_full), size=N_UNLABELED_POOL, replace=False)
X_unlabeled_pool = X_unlabeled_full[pool_indices]
del X_unlabeled_full

X_train_rest, X_val, y_train_rest, y_val = train_test_split(
    X_train_all, y_train_all, test_size=VAL_OPTUNA_SAMPLES,
    random_state=42, stratify=y_train_all)

_, X_labeled, _, y_labeled = train_test_split(
    X_train_rest, y_train_rest, test_size=N_LABELED,
    random_state=42, stratify=y_train_rest)

print(f"  Labeled (500):      {len(X_labeled)}")
print(f"  Val:                {len(X_val)}")
print(f"  Test:               {len(X_test)}")
print(f"  Unlabeled pool:     {len(X_unlabeled_pool)}")
print(f"\n  Arquitetura: Conv[{BEST['n_filters1']},{BEST['n_filters2']},{BEST['n_filters3']}] "
      f"FC[{BEST['n_fc1']},{BEST['n_fc2']}]  use_block4={BEST['use_block4']}")

# ==============================================
# SELF-TRAINING MULTI (Trial 302)
# ==============================================

print("\n" + "=" * 60)
print("  SELF-TRAINING — Trial 302 (multi-objetivo)")
print(f"     500 labels + 20k unlabeled, threshold={BEST['threshold_fixo']:.4f}")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

X_treino = X_labeled.copy()
y_treino = y_labeled.copy()
pool_mask = np.ones(len(X_unlabeled_pool), dtype=bool)

melhor_acc_val = 0
melhor_modelo = None
best_for_stop = 0
iters_sem_melhoria = 0

t0 = time.time()
for i in range(MAX_ITER):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    modelo = train_model(X_treino, y_treino, **{k: BEST[k] for k in
        ['n_epochs', 'batch_size', 'lr', 'weight_decay',
         'n_filters1', 'n_filters2', 'n_filters3', 'n_fc1', 'n_fc2',
         'dropout_conv', 'dropout_fc', 'use_block4', 'n_filters4']})

    X_pool = X_unlabeled_pool[pool_mask]
    probas = predict_proba_batch(modelo, X_pool)
    confianca = np.max(probas, axis=1)
    predicoes = np.argmax(probas, axis=1)
    mask_sel = confianca >= BEST['threshold_fixo']
    n_novas = int(np.sum(mask_sel))

    if n_novas > 0:
        X_treino = np.concatenate([X_treino, X_pool[mask_sel]])
        y_treino = np.concatenate([y_treino, predicoes[mask_sel]])
        indices_pool = np.where(pool_mask)[0]
        pool_mask[indices_pool[mask_sel]] = False

    acc_val = accuracy_score(y_val, predict_batch(modelo, X_val))
    if acc_val > melhor_acc_val:
        melhor_acc_val = acc_val
        melhor_modelo = copy.deepcopy(modelo)

    if acc_val > best_for_stop + 0.001:
        best_for_stop = acc_val
        iters_sem_melhoria = 0
    else:
        iters_sem_melhoria += 1

    print(f"  Iter {i+1}/{MAX_ITER}: +{n_novas} amostras, total={len(X_treino)}, "
          f"val_acc={acc_val:.4f}, best={melhor_acc_val:.4f}, pool={int(np.sum(pool_mask))}")

    if np.sum(pool_mask) == 0 or n_novas == 0 or iters_sem_melhoria >= 3:
        motivo = ("pool esgotado" if np.sum(pool_mask) == 0
                  else "0 amostras" if n_novas == 0
                  else f"estagnacao ({iters_sem_melhoria} iters)")
        print(f"  Parada: {motivo}")
        break
    del modelo

tempo = time.time() - t0
acc_test = accuracy_score(y_test, predict_batch(melhor_modelo, X_test))

print(f"\n  RESULTADO SELF-TRAINING MULTI (Trial 302):")
print(f"    Val acc (melhor):  {melhor_acc_val:.4f}")
print(f"    Test acc:          {acc_test:.4f} ({acc_test*100:.2f}%)")
print(f"    Tempo: {tempo:.1f}s")

print("\n" + "=" * 60)
print("RESUMO STL-10 — test set (8000 imgs)")
print("=" * 60)
print(f"\n  {'Metodo':<55} {'Val Acc':>8} {'Test Acc':>9}")
print(f"  {'-'*55} {'-'*8} {'-'*9}")
print(f"  {'Baseline supervisionado (500 amostras)':<55} {'0.4920':>8} {'0.4948':>9}  [baseline_stl10.py]")
print(f"  {'Semi-supervisionado MONO (Trial 155)':<55} {'0.4840':>8} {'0.4706':>9}  [baseline_stl10.py]")
print(f"  {'Semi-supervisionado MULTI (Trial 302)':<55} {melhor_acc_val:>8.4f} {acc_test:>9.4f}  [este script]")
print(f"  {'Supervisionado completo (4250 amostras)':<55} {'0.7133':>8} {'0.7301':>9}  [baseline_stl10.py]")
