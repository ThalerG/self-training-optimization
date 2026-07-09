"""
validacao_teste.py — Secao 5.3.4 do PFC (Validacao no conjunto de teste)

Consolida em UMA execucao os 8 cenarios de validacao no teste, reusando a logica
exata dos scripts ja testados (eval_test_mnist.py, baseline_stl10.py,
eval_test_stl_multi.py): mesmas classes, mesmos splits (seed=42), mesmos
transforms e mesmos criterios de parada.

  MNIST  (test 20.000):
    - Baseline supervisionado (130 rotuladas)
    - Semi-supervisionado MONO  (Trial 173, thr=0.860, MAX_ITER=30)
    - Semi-supervisionado MULTI (Trial 278, thr=0.662, MAX_ITER=30)
    - Supervisionado completo (~49.370 rotuladas)
  STL-10 (test 8.000):
    - Baseline supervisionado (500 rotuladas)
    - Semi-supervisionado MONO  (Trial 155, thr=0.402, MAX_ITER=10 + early stop pat.=3)
    - Semi-supervisionado MULTI (Trial 302, thr=0.366, MAX_ITER=10 + early stop pat.=3)
    - Supervisionado completo (4.250 rotuladas)

Rodar no liae-daniela (GPU):  conda activate mnist && python validacao_teste.py
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import time
import copy
from sklearn.metrics import accuracy_score

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Dataset

print(f"PyTorch {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

N_CLASSES = 10
PREDICT_BATCH_SIZE = 256

# Resultados consolidados: nome -> dict(val, test, dataset)
RES = []


# =====================================================================
#  MNIST
# =====================================================================
def run_mnist():
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split

    N_LABELED = 130
    TEST_SAMPLES = 20000
    VAL_OPTUNA_SAMPLES = 500
    MAX_ITER = 30

    BEST_MONO = dict(
        n_filters1=64, n_filters2=32, n_fc1=256, n_fc2=128,
        dropout_conv=0.1148264529585899, dropout_fc=0.3216259054722802,
        batch_size=64, lr=0.0031569678892718, weight_decay=0.0001264228259471,
        n_epochs=14, threshold_fixo=0.8601698155682924, optimizer_type='adam',
    )
    BEST_MULTI = dict(
        n_filters1=64, n_filters2=128, n_fc1=128, n_fc2=128,
        dropout_conv=0.1472659310486625, dropout_fc=0.3404460046972835,
        batch_size=64, lr=0.0006088188496927, weight_decay=6.83631406502272e-05,
        n_epochs=18, threshold_fixo=0.6620552822737414, optimizer_type='adam',
    )

    class MNIST_CNN_Variavel(nn.Module):
        def __init__(self, n_filters1=32, n_filters2=64, n_fc1=256, n_fc2=128,
                     dropout_conv=0.25, dropout_fc=0.3):
            super().__init__()
            self.conv_block = nn.Sequential(
                nn.Conv2d(1, n_filters1, 3, padding=1), nn.BatchNorm2d(n_filters1), nn.ReLU(),
                nn.Conv2d(n_filters1, n_filters1, 3, padding=1), nn.BatchNorm2d(n_filters1), nn.ReLU(),
                nn.MaxPool2d(2), nn.Dropout2d(dropout_conv),
                nn.Conv2d(n_filters1, n_filters2, 3, padding=1), nn.BatchNorm2d(n_filters2), nn.ReLU(),
                nn.Conv2d(n_filters2, n_filters2, 3, padding=1), nn.BatchNorm2d(n_filters2), nn.ReLU(),
                nn.MaxPool2d(2), nn.Dropout2d(dropout_conv),
            )
            self.fc_block = nn.Sequential(
                nn.Linear(n_filters2 * 7 * 7, n_fc1), nn.ReLU(), nn.Dropout(dropout_fc),
                nn.Linear(n_fc1, n_fc2), nn.ReLU(), nn.Dropout(dropout_fc * 0.5),
                nn.Linear(n_fc2, N_CLASSES),
            )

        def forward(self, x):
            x = self.conv_block(x)
            x = x.view(x.size(0), -1)
            return self.fc_block(x)

    def _to_4d(X):
        if X.ndim in (2, 3):
            return X.reshape(-1, 1, 28, 28)
        return X

    def predict_proba_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
        model.eval()
        X = _to_4d(X)
        out = []
        with torch.no_grad():
            for i in range(0, X.shape[0], batch_size):
                xb = torch.FloatTensor(X[i:i+batch_size]).to(DEVICE)
                out.append(F.softmax(model(xb), dim=1).cpu().numpy())
        return np.vstack(out)

    def predict_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
        return np.argmax(predict_proba_batch(model, X, batch_size), axis=1)

    def train_model(X_train, y_train, n_epochs, batch_size, lr, weight_decay,
                    n_filters1, n_filters2, n_fc1, n_fc2,
                    dropout_conv, dropout_fc, optimizer_type='adamw'):
        modelo = MNIST_CNN_Variavel(n_filters1, n_filters2, n_fc1, n_fc2,
                                    dropout_conv, dropout_fc).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        opt = (optim.AdamW if optimizer_type == 'adamw' else optim.Adam)(
            modelo.parameters(), lr=lr, weight_decay=weight_decay)
        X_t = torch.FloatTensor(_to_4d(X_train)).to(DEVICE)
        y_t = torch.LongTensor(y_train).to(DEVICE)
        loader = DataLoader(TensorDataset(X_t, y_t),
                            batch_size=min(batch_size, len(X_train)),
                            shuffle=True, drop_last=False)
        sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                    steps_per_epoch=len(loader), epochs=n_epochs)
        modelo.train()
        for _ in range(n_epochs):
            for bx, by in loader:
                opt.zero_grad()
                loss = criterion(modelo(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                opt.step()
                sched.step()
        return modelo

    def self_training(X_lab, y_lab, X_pool, X_val, y_val, BEST, label):
        print(f"\n{'='*60}\n  MNIST SELF-TRAINING — {label}  (thr={BEST['threshold_fixo']:.4f})\n{'='*60}")
        torch.manual_seed(42); np.random.seed(42)
        Xtr, ytr, pool = X_lab.copy(), y_lab.copy(), X_pool.copy()
        best_val, best_model = 0, None
        t0 = time.time()
        for i in range(MAX_ITER):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            modelo = train_model(Xtr, ytr, **{k: BEST[k] for k in
                ['n_epochs', 'batch_size', 'lr', 'weight_decay', 'n_filters1',
                 'n_filters2', 'n_fc1', 'n_fc2', 'dropout_conv', 'dropout_fc', 'optimizer_type']})
            probas = predict_proba_batch(modelo, pool)
            conf = np.max(probas, axis=1); pred = np.argmax(probas, axis=1)
            sel = conf >= BEST['threshold_fixo']; n_novas = int(sel.sum())
            if n_novas > 0:
                Xtr = np.vstack([Xtr, pool[sel]]); ytr = np.concatenate([ytr, pred[sel]])
                pool = pool[~sel]
            acc_val = accuracy_score(y_val, predict_batch(modelo, X_val))
            if acc_val > best_val:
                best_val, best_model = acc_val, copy.deepcopy(modelo)
            print(f"  Iter {i+1}/{MAX_ITER}: +{n_novas}, total={len(Xtr)}, val={acc_val:.4f}, best={best_val:.4f}, pool={len(pool)}")
            if len(pool) == 0 or n_novas == 0:
                break
            del modelo
        return best_model, best_val, time.time() - t0

    print("\nCarregando MNIST...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X = (mnist.data.astype(np.float32) / 255.0).reshape(-1, 28, 28)
    y = mnist.target.astype(np.int64)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SAMPLES, random_state=42, stratify=y)
    X_rest, X_val, y_rest, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_OPTUNA_SAMPLES, random_state=42, stratify=y_temp)
    X_unlab, X_lab, y_unlab, y_lab = train_test_split(
        X_rest, y_rest, test_size=N_LABELED, random_state=42, stratify=y_rest)
    print(f"  labeled={len(X_lab)} pool={len(X_unlab)} val={len(X_val)} test={len(X_test)}")

    # 1. baseline 130 (3 runs, melhor val)
    print(f"\n{'='*60}\n  MNIST BASELINE — 130 rotuladas\n{'='*60}")
    bv, bm = 0, None
    t0 = time.time()
    for r in range(3):
        torch.manual_seed(42 + r)
        m = train_model(X_lab, y_lab, n_epochs=40, **{k: BEST_MONO[k] for k in
            ['batch_size', 'lr', 'weight_decay', 'n_filters1', 'n_filters2',
             'n_fc1', 'n_fc2', 'dropout_conv', 'dropout_fc', 'optimizer_type']})
        v = accuracy_score(y_val, predict_batch(m, X_val))
        print(f"  Run {r+1}/3: val={v:.4f}")
        if v > bv:
            bv, bm = v, copy.deepcopy(m)
        del m
    t_base = accuracy_score(y_test, predict_batch(bm, X_test))
    RES.append(dict(dataset='MNIST', metodo='Baseline supervisionado (130)', val=bv, test=t_base))

    # 2. semi mono
    mm, vmo, _ = self_training(X_lab, y_lab, X_unlab, X_val, y_val, BEST_MONO, 'Trial 173 (mono)')
    RES.append(dict(dataset='MNIST', metodo='Semi-supervisionado MONO (T173)',
                    val=vmo, test=accuracy_score(y_test, predict_batch(mm, X_test))))

    # 3. semi multi
    mx, vmu, _ = self_training(X_lab, y_lab, X_unlab, X_val, y_val, BEST_MULTI, 'Trial 278 (multi)')
    RES.append(dict(dataset='MNIST', metodo='Semi-supervisionado MULTI (T278)',
                    val=vmu, test=accuracy_score(y_test, predict_batch(mx, X_test))))

    # 4. supervisionado completo
    print(f"\n{'='*60}\n  MNIST SUPERVISIONADO COMPLETO — {len(X_unlab)+len(X_lab)} rotuladas\n{'='*60}")
    torch.manual_seed(42); np.random.seed(42)
    Xf = np.vstack([X_unlab, X_lab]); yf = np.concatenate([y_unlab, y_lab])
    mf = train_model(Xf, yf, n_epochs=30, **{k: BEST_MONO[k] for k in
        ['batch_size', 'lr', 'weight_decay', 'n_filters1', 'n_filters2',
         'n_fc1', 'n_fc2', 'dropout_conv', 'dropout_fc', 'optimizer_type']})
    RES.append(dict(dataset='MNIST', metodo='Supervisionado completo (49.370)',
                    val=accuracy_score(y_val, predict_batch(mf, X_val)),
                    test=accuracy_score(y_test, predict_batch(mf, X_test))))


# =====================================================================
#  STL-10
# =====================================================================
def run_stl():
    from sklearn.model_selection import train_test_split
    from PIL import Image
    from torchvision.datasets import STL10
    import torchvision.transforms as transforms

    N_LABELED = 500
    VAL_OPTUNA_SAMPLES = 750
    N_UNLABELED_POOL = 20000
    MAX_ITER = 10
    STL10_MEAN = [0.4467, 0.4398, 0.4066]
    STL10_STD = [0.2603, 0.2566, 0.2713]

    BEST_MONO = dict(  # Trial 155
        n_filters1=64, n_filters2=64, n_filters3=128, n_fc1=512, n_fc2=128,
        dropout_conv=0.1101, dropout_fc=0.2342, use_block4=False, n_filters4=0,
        batch_size=64, lr=0.000743, weight_decay=0.001247,
        n_epochs=20, threshold_fixo=0.4018, optimizer_type='adamw',
    )
    BEST_MULTI = dict(  # Trial 302
        n_filters1=64, n_filters2=128, n_filters3=128, n_fc1=512, n_fc2=256,
        dropout_conv=0.1254233401144094, dropout_fc=0.2468268065710423,
        use_block4=False, n_filters4=0,
        batch_size=128, lr=0.0003568426123255, weight_decay=2.2887381144600957e-05,
        n_epochs=20, threshold_fixo=0.3659565028629208, optimizer_type='adamw',
    )

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(96, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=STL10_MEAN, std=STL10_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean=STL10_MEAN, std=STL10_STD)])

    class AugmentedDataset(Dataset):
        def __init__(self, images, labels, transform=None):
            self.images, self.labels, self.transform = images, labels, transform
        def __len__(self): return len(self.images)
        def __getitem__(self, idx):
            img = Image.fromarray(np.transpose(self.images[idx], (1, 2, 0)))
            img = self.transform(img) if self.transform else transforms.ToTensor()(img)
            return img, self.labels[idx]

    class PredictionDataset(Dataset):
        def __init__(self, images, transform=None):
            self.images, self.transform = images, transform
        def __len__(self): return len(self.images)
        def __getitem__(self, idx):
            img = Image.fromarray(np.transpose(self.images[idx], (1, 2, 0)))
            return self.transform(img) if self.transform else transforms.ToTensor()(img)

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
                flat = n_filters4 * 6 * 6
            else:
                self.block4 = None
                flat = n_filters3 * 12 * 12
            self.fc_block = nn.Sequential(
                nn.Linear(flat, n_fc1), nn.ReLU(), nn.Dropout(dropout_fc),
                nn.Linear(n_fc1, n_fc2), nn.ReLU(), nn.Dropout(dropout_fc * 0.5),
                nn.Linear(n_fc2, N_CLASSES))

        def forward(self, x):
            x = self.block1(x); x = self.block2(x); x = self.block3(x)
            if self.block4 is not None:
                x = self.block4(x)
            x = x.view(x.size(0), -1)
            return self.fc_block(x)

    def predict_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
        model.eval()
        loader = DataLoader(PredictionDataset(X, eval_transform), batch_size=batch_size,
                            shuffle=False, num_workers=2, pin_memory=True)
        out = []
        with torch.no_grad():
            for xb in loader:
                out.append(model(xb.to(DEVICE)).argmax(dim=1).cpu().numpy())
        return np.concatenate(out)

    def predict_proba_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
        model.eval()
        loader = DataLoader(PredictionDataset(X, eval_transform), batch_size=batch_size,
                            shuffle=False, num_workers=2, pin_memory=True)
        out = []
        with torch.no_grad():
            for xb in loader:
                out.append(F.softmax(model(xb.to(DEVICE)), dim=1).cpu().numpy())
        return np.vstack(out)

    def train_model(X_train, y_train, n_epochs, batch_size, lr, weight_decay,
                    n_filters1, n_filters2, n_filters3, n_fc1, n_fc2,
                    dropout_conv, dropout_fc, use_block4, n_filters4,
                    optimizer_type='adamw'):
        modelo = STL10_CNN_Variavel(n_filters1, n_filters2, n_filters3, n_fc1, n_fc2,
                                    dropout_conv, dropout_fc, use_block4, n_filters4).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        opt = (optim.AdamW if optimizer_type == 'adamw' else optim.Adam)(
            modelo.parameters(), lr=lr, weight_decay=weight_decay)
        loader = DataLoader(AugmentedDataset(X_train, y_train, train_transform),
                            batch_size=min(batch_size, len(X_train)),
                            shuffle=True, num_workers=2, pin_memory=True)
        sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                    steps_per_epoch=len(loader), epochs=n_epochs)
        modelo.train()
        for _ in range(n_epochs):
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.long().to(DEVICE)
                opt.zero_grad()
                loss = criterion(modelo(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                opt.step()
                sched.step()
        return modelo

    def self_training(X_lab, y_lab, pool_full, X_val, y_val, BEST, label):
        print(f"\n{'='*60}\n  STL SELF-TRAINING — {label}  (thr={BEST['threshold_fixo']:.4f})\n{'='*60}")
        torch.manual_seed(42); np.random.seed(42)
        Xtr, ytr = X_lab.copy(), y_lab.copy()
        pool_mask = np.ones(len(pool_full), dtype=bool)
        best_val, best_model, best_stop, sem_melhora = 0, None, 0, 0
        t0 = time.time()
        for i in range(MAX_ITER):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            modelo = train_model(Xtr, ytr, **{k: BEST[k] for k in
                ['n_epochs', 'batch_size', 'lr', 'weight_decay', 'n_filters1',
                 'n_filters2', 'n_filters3', 'n_fc1', 'n_fc2', 'dropout_conv',
                 'dropout_fc', 'use_block4', 'n_filters4', 'optimizer_type']})
            Xp = pool_full[pool_mask]
            probas = predict_proba_batch(modelo, Xp)
            conf = np.max(probas, axis=1); pred = np.argmax(probas, axis=1)
            sel = conf >= BEST['threshold_fixo']; n_novas = int(sel.sum())
            if n_novas > 0:
                Xtr = np.concatenate([Xtr, Xp[sel]]); ytr = np.concatenate([ytr, pred[sel]])
                idx = np.where(pool_mask)[0]; pool_mask[idx[sel]] = False
            acc_val = accuracy_score(y_val, predict_batch(modelo, X_val))
            if acc_val > best_val:
                best_val, best_model = acc_val, copy.deepcopy(modelo)
            if acc_val > best_stop + 0.001:
                best_stop, sem_melhora = acc_val, 0
            else:
                sem_melhora += 1
            print(f"  Iter {i+1}/{MAX_ITER}: +{n_novas}, total={len(Xtr)}, val={acc_val:.4f}, best={best_val:.4f}, pool={int(pool_mask.sum())}")
            if pool_mask.sum() == 0 or n_novas == 0 or sem_melhora >= 3:
                break
            del modelo
        return best_model, best_val, time.time() - t0

    print("\nCarregando STL-10...")
    tr = STL10(root='./cache_stl10', split='train', download=True)
    te = STL10(root='./cache_stl10', split='test', download=True)
    un = STL10(root='./cache_stl10', split='unlabeled', download=True)
    X_all, y_all = tr.data, np.array(tr.labels, dtype=np.int64)
    X_test, y_test = te.data, np.array(te.labels, dtype=np.int64)
    rng = np.random.RandomState(42)
    pool = un.data[rng.choice(len(un.data), size=N_UNLABELED_POOL, replace=False)]
    X_rest, X_val, y_rest, y_val = train_test_split(
        X_all, y_all, test_size=VAL_OPTUNA_SAMPLES, random_state=42, stratify=y_all)
    X_sup, X_lab, y_sup, y_lab = train_test_split(
        X_rest, y_rest, test_size=N_LABELED, random_state=42, stratify=y_rest)
    print(f"  labeled={len(X_lab)} sup_resto={len(X_sup)} val={len(X_val)} test={len(X_test)} pool={len(pool)}")

    # 1. baseline 500 (3 runs)
    print(f"\n{'='*60}\n  STL BASELINE — 500 rotuladas\n{'='*60}")
    bv, bm = 0, None
    for r in range(3):
        torch.manual_seed(42 + r)
        m = train_model(X_lab, y_lab, n_epochs=40, **{k: BEST_MONO[k] for k in
            ['batch_size', 'lr', 'weight_decay', 'n_filters1', 'n_filters2',
             'n_filters3', 'n_fc1', 'n_fc2', 'dropout_conv', 'dropout_fc',
             'use_block4', 'n_filters4', 'optimizer_type']})
        v = accuracy_score(y_val, predict_batch(m, X_val))
        print(f"  Run {r+1}/3: val={v:.4f}")
        if v > bv:
            bv, bm = v, copy.deepcopy(m)
        del m
    RES.append(dict(dataset='STL-10', metodo='Baseline supervisionado (500)',
                    val=bv, test=accuracy_score(y_test, predict_batch(bm, X_test))))

    # 2. semi mono T155
    mm, vmo, _ = self_training(X_lab, y_lab, pool, X_val, y_val, BEST_MONO, 'Trial 155 (mono)')
    RES.append(dict(dataset='STL-10', metodo='Semi-supervisionado MONO (T155)',
                    val=vmo, test=accuracy_score(y_test, predict_batch(mm, X_test))))

    # 3. semi multi T302
    mx, vmu, _ = self_training(X_lab, y_lab, pool, X_val, y_val, BEST_MULTI, 'Trial 302 (multi)')
    RES.append(dict(dataset='STL-10', metodo='Semi-supervisionado MULTI (T302)',
                    val=vmu, test=accuracy_score(y_test, predict_batch(mx, X_test))))

    # 4. supervisionado completo 4250
    print(f"\n{'='*60}\n  STL SUPERVISIONADO COMPLETO — 4250 rotuladas\n{'='*60}")
    torch.manual_seed(42); np.random.seed(42)
    Xf = np.concatenate([X_sup, X_lab]); yf = np.concatenate([y_sup, y_lab])
    mf = train_model(Xf, yf, n_epochs=30, **{k: BEST_MONO[k] for k in
        ['batch_size', 'lr', 'weight_decay', 'n_filters1', 'n_filters2',
         'n_filters3', 'n_fc1', 'n_fc2', 'dropout_conv', 'dropout_fc',
         'use_block4', 'n_filters4', 'optimizer_type']})
    RES.append(dict(dataset='STL-10', metodo='Supervisionado completo (4.250)',
                    val=accuracy_score(y_val, predict_batch(mf, X_val)),
                    test=accuracy_score(y_test, predict_batch(mf, X_test))))


# =====================================================================
#  MAIN
# =====================================================================
if __name__ == '__main__':
    run_mnist()
    run_stl()

    print("\n\n" + "#" * 64)
    print("#  TABELA CONSOLIDADA — Secao 5.3.4 (Validacao no conjunto de teste)")
    print("#" * 64)
    for ds in ('MNIST', 'STL-10'):
        print(f"\n  {ds}")
        print(f"  {'Metodo':<42} {'Val Acc':>9} {'Test Acc':>9}")
        print(f"  {'-'*42} {'-'*9} {'-'*9}")
        for r in [x for x in RES if x['dataset'] == ds]:
            print(f"  {r['metodo']:<42} {r['val']:>9.4f} {r['test']:>9.4f}")
    print("\n  (copie estes numeros para a Secao 5.3.4)\n")
