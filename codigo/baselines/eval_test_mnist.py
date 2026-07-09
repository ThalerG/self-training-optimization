"""
Avaliacao no test set fixo do MNIST (20.000 imagens):
  1. Baseline supervisionado (130 amostras rotuladas)
  2. Self-training mono (Trial 173, threshold=0.860, MAX_ITER=30)
  3. Self-training multi (Trial 278, threshold=0.662, MAX_ITER=30)
  4. Supervisionado completo (49.370 amostras rotuladas)

Splits e arquitetura identicos ao experimento original.
Roda na GPU do liae-daniela.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

print(f"PyTorch {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ==============================================
# CONFIG — identica ao experimento
# ==============================================

N_LABELED = 130
TEST_SAMPLES = 20000
VAL_OPTUNA_SAMPLES = 500
MAX_ITER = 30
PREDICT_BATCH_SIZE = 256
N_CLASSES = 10

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

# Config EXATA do melhor trial mono (Trial 173, val_acc=0.944)
BEST_MONO = dict(
    n_filters1=64, n_filters2=32,
    n_fc1=256, n_fc2=128,
    dropout_conv=0.1148264529585899, dropout_fc=0.3216259054722802,
    batch_size=64, lr=0.0031569678892718, weight_decay=0.0001264228259471,
    n_epochs=14, threshold_fixo=0.8601698155682924,
    optimizer_type='adam',
)

# Config EXATA do melhor trial multi (Trial 278 Pareto, val_acc=0.950)
BEST_MULTI = dict(
    n_filters1=64, n_filters2=128,
    n_fc1=128, n_fc2=128,
    dropout_conv=0.1472659310486625, dropout_fc=0.3404460046972835,
    batch_size=64, lr=0.0006088188496927, weight_decay=6.83631406502272e-05,
    n_epochs=18, threshold_fixo=0.6620552822737414,
    optimizer_type='adam',
)

# ==============================================
# CNN — identica ao experimento
# ==============================================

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

# ==============================================
# AUXILIARES
# ==============================================

def _to_4d(X):
    if X.ndim == 2:
        return X.reshape(-1, 1, 28, 28)
    if X.ndim == 3:
        return X.reshape(-1, 1, 28, 28)
    return X

def predict_proba_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
    model.eval()
    X = _to_4d(X)
    n = X.shape[0]
    all_probs = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            X_batch = torch.FloatTensor(X[i:i+batch_size]).to(DEVICE)
            probs = F.softmax(model(X_batch), dim=1)
            all_probs.append(probs.cpu().numpy())
    return np.vstack(all_probs)

def predict_batch(model, X, batch_size=PREDICT_BATCH_SIZE):
    return np.argmax(predict_proba_batch(model, X, batch_size), axis=1)

def train_model(X_train, y_train, n_epochs, batch_size, lr, weight_decay,
                n_filters1, n_filters2, n_fc1, n_fc2,
                dropout_conv, dropout_fc, optimizer_type='adamw'):
    X_train_4d = _to_4d(X_train)
    modelo = MNIST_CNN_Variavel(
        n_filters1=n_filters1, n_filters2=n_filters2,
        n_fc1=n_fc1, n_fc2=n_fc2,
        dropout_conv=dropout_conv, dropout_fc=dropout_fc,
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    if optimizer_type == 'adamw':
        opt = optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = optim.Adam(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    X_t = torch.FloatTensor(X_train_4d).to(DEVICE)
    y_t = torch.LongTensor(y_train).to(DEVICE)
    train_loader = DataLoader(TensorDataset(X_t, y_t),
                              batch_size=min(batch_size, len(X_train)),
                              shuffle=True, drop_last=False)
    scheduler = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
        steps_per_epoch=len(train_loader), epochs=n_epochs)
    modelo.train()
    for epoch in range(n_epochs):
        for batch_X, batch_y in train_loader:
            opt.zero_grad()
            loss = criterion(modelo(batch_X), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            scheduler.step()
    return modelo

def self_training(X_labeled, y_labeled, X_pool, X_val, y_val, BEST, label):
    print("\n" + "=" * 60)
    print(f"  SELF-TRAINING — {label}")
    print(f"     {len(X_labeled)} labels + {len(X_pool)} pool, threshold={BEST['threshold_fixo']:.4f}")
    print("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    X_treino = X_labeled.copy()
    y_treino = y_labeled.copy()
    X_pool_atual = X_pool.copy()
    melhor_acc_val = 0
    melhor_modelo = None

    t0 = time.time()
    for i in range(MAX_ITER):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        modelo = train_model(X_treino, y_treino, **{k: BEST[k] for k in
            ['n_epochs', 'batch_size', 'lr', 'weight_decay',
             'n_filters1', 'n_filters2', 'n_fc1', 'n_fc2',
             'dropout_conv', 'dropout_fc', 'optimizer_type']})

        probas = predict_proba_batch(modelo, X_pool_atual)
        confianca = np.max(probas, axis=1)
        predicoes = np.argmax(probas, axis=1)
        mask_sel = confianca >= BEST['threshold_fixo']
        n_novas = int(np.sum(mask_sel))

        if n_novas > 0:
            X_treino = np.vstack([X_treino, X_pool_atual[mask_sel]])
            y_treino = np.concatenate([y_treino, predicoes[mask_sel]])
            X_pool_atual = X_pool_atual[~mask_sel]

        acc_val = accuracy_score(y_val, predict_batch(modelo, X_val))
        if acc_val > melhor_acc_val:
            melhor_acc_val = acc_val
            melhor_modelo = copy.deepcopy(modelo)

        print(f"  Iter {i+1}/{MAX_ITER}: +{n_novas} amostras, total={len(X_treino)}, "
              f"val_acc={acc_val:.4f}, best={melhor_acc_val:.4f}, pool={len(X_pool_atual)}")

        if len(X_pool_atual) == 0 or n_novas == 0:
            print(f"  Parada: {'pool esgotado' if len(X_pool_atual) == 0 else '0 amostras'}")
            break
        del modelo

    tempo = time.time() - t0
    return melhor_modelo, melhor_acc_val, tempo, len(X_treino)

# ==============================================
# CARREGAR DADOS — mesmos splits do experimento
# ==============================================

print("\nCarregando MNIST...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
X = mnist.data.astype(np.float32) / 255.0
y = mnist.target.astype(np.int64)
X_images = X.reshape(-1, 28, 28)

X_temp, X_test, y_temp, y_test = train_test_split(
    X_images, y, test_size=TEST_SAMPLES, random_state=42, stratify=y)

X_rest, X_val, y_rest, y_val = train_test_split(
    X_temp, y_temp, test_size=VAL_OPTUNA_SAMPLES, random_state=42, stratify=y_temp)

X_unlabeled, X_labeled, y_unlabeled, y_labeled = train_test_split(
    X_rest, y_rest, test_size=N_LABELED, random_state=42, stratify=y_rest)

print(f"  Labeled (130):       {len(X_labeled)}")
print(f"  Unlabeled pool:      {len(X_unlabeled)}")
print(f"  Val:                 {len(X_val)}")
print(f"  Test:                {len(X_test)}")
print(f"  Supervised completo: {len(X_unlabeled)} (mesmos dados com rotulos reais)")

# ==============================================
# 1. BASELINE — 130 amostras supervisionadas
# ==============================================

print("\n" + "=" * 60)
print("  1. BASELINE — 130 amostras supervisionadas (arquitetura Trial 173)")
print("=" * 60)

torch.manual_seed(42); np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

best_val_130 = 0
best_model_130 = None
t0 = time.time()
for run in range(3):
    torch.manual_seed(42 + run)
    modelo = train_model(X_labeled, y_labeled, n_epochs=40, **{k: BEST_MONO[k] for k in
        ['batch_size', 'lr', 'weight_decay',
         'n_filters1', 'n_filters2', 'n_fc1', 'n_fc2',
         'dropout_conv', 'dropout_fc', 'optimizer_type']})
    val_acc = accuracy_score(y_val, predict_batch(modelo, X_val))
    print(f"  Run {run+1}/3: val_acc={val_acc:.4f}")
    if val_acc > best_val_130:
        best_val_130 = val_acc
        best_model_130 = copy.deepcopy(modelo)
    del modelo
tempo_130 = time.time() - t0
acc_test_130 = accuracy_score(y_test, predict_batch(best_model_130, X_test))
print(f"\n  RESULTADO BASELINE 130:")
print(f"    Val acc (melhor):  {best_val_130:.4f}")
print(f"    Test acc:          {acc_test_130:.4f} ({acc_test_130*100:.2f}%)")
print(f"    Tempo: {tempo_130:.1f}s")

# ==============================================
# 2. SELF-TRAINING MONO (Trial 173)
# ==============================================

modelo_mono, val_mono, tempo_mono, samples_mono = self_training(
    X_labeled, y_labeled, X_unlabeled, X_val, y_val, BEST_MONO,
    label="Trial 173 (mono)")
acc_test_mono = accuracy_score(y_test, predict_batch(modelo_mono, X_test))
print(f"\n  RESULTADO SELF-TRAINING MONO:")
print(f"    Val acc (melhor):  {val_mono:.4f}")
print(f"    Test acc:          {acc_test_mono:.4f} ({acc_test_mono*100:.2f}%)")
print(f"    Tempo: {tempo_mono:.1f}s")
print(f"    Amostras finais:   {samples_mono}")

# ==============================================
# 3. SELF-TRAINING MULTI (Trial 278)
# ==============================================

modelo_multi, val_multi, tempo_multi, samples_multi = self_training(
    X_labeled, y_labeled, X_unlabeled, X_val, y_val, BEST_MULTI,
    label="Trial 278 (multi)")
acc_test_multi = accuracy_score(y_test, predict_batch(modelo_multi, X_test))
print(f"\n  RESULTADO SELF-TRAINING MULTI:")
print(f"    Val acc (melhor):  {val_multi:.4f}")
print(f"    Test acc:          {acc_test_multi:.4f} ({acc_test_multi*100:.2f}%)")
print(f"    Tempo: {tempo_multi:.1f}s")
print(f"    Amostras finais:   {samples_multi}")

# ==============================================
# 4. SUPERVISIONADO COMPLETO — 49.370 amostras
# ==============================================

print("\n" + "=" * 60)
print(f"  4. SUPERVISIONADO COMPLETO — {len(X_unlabeled)} amostras rotuladas")
print("=" * 60)

torch.manual_seed(42); np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

X_full = np.vstack([X_unlabeled, X_labeled])
y_full = np.concatenate([y_unlabeled, y_labeled])

t0 = time.time()
modelo_full = train_model(X_full, y_full, n_epochs=30, **{k: BEST_MONO[k] for k in
    ['batch_size', 'lr', 'weight_decay',
     'n_filters1', 'n_filters2', 'n_fc1', 'n_fc2',
     'dropout_conv', 'dropout_fc', 'optimizer_type']})
tempo_full = time.time() - t0
val_acc_full = accuracy_score(y_val, predict_batch(modelo_full, X_val))
acc_test_full = accuracy_score(y_test, predict_batch(modelo_full, X_test))
print(f"\n  RESULTADO SUPERVISIONADO COMPLETO:")
print(f"    Val acc:  {val_acc_full:.4f}")
print(f"    Test acc: {acc_test_full:.4f} ({acc_test_full*100:.2f}%)")
print(f"    Tempo: {tempo_full:.1f}s")

# ==============================================
# RESUMO FINAL
# ==============================================

print("\n" + "=" * 60)
print(f"COMPARACAO MNIST — mesmo test set ({TEST_SAMPLES} imgs)")
print("=" * 60)
print(f"\n  {'Metodo':<55} {'Val Acc':>8} {'Test Acc':>9}")
print(f"  {'-'*55} {'-'*8} {'-'*9}")
print(f"  {'1. Baseline supervisionado (130 amostras)':<55} {best_val_130:>8.4f} {acc_test_130:>9.4f}")
print(f"  {'2. Semi-supervisionado MONO (Trial 173)':<55} {val_mono:>8.4f} {acc_test_mono:>9.4f}")
print(f"  {'3. Semi-supervisionado MULTI (Trial 278)':<55} {val_multi:>8.4f} {acc_test_multi:>9.4f}")
print(f"  {'4. Supervisionado completo (49370 amostras)':<55} {val_acc_full:>8.4f} {acc_test_full:>9.4f}")
print()
print(f"  Ganho semi mono  vs baseline (test): {(acc_test_mono  - acc_test_130)*100:+.2f} pp")
print(f"  Ganho semi multi vs baseline (test): {(acc_test_multi - acc_test_130)*100:+.2f} pp")
print(f"  Gap semi mono  ate sup completo (test): {(acc_test_full - acc_test_mono )*100:+.2f} pp")
print(f"  Gap semi multi ate sup completo (test): {(acc_test_full - acc_test_multi)*100:+.2f} pp")
