"""
Experimento de selecao do classificador base (Secao 5.3.1 do PFC).

Compara CNN x Regressao Logistica em condicoes IDENTICAS para justificar
empiricamente a escolha do classificador base do autotreinamento.

PROTOCOLO (supervisionado puro, sem self-training):
  - Ambos treinam SO nas 130 amostras rotuladas (mesmos splits do experimento).
  - Avaliacao no test set fixo de 20.000 imagens.
  - Metricas: acuracia, precisao/recall/F1 macro, tempo de treino.
  - A CNN reusa a arquitetura/config EXATA do baseline (Trial 173 / BEST_MONO),
    3 seeds com selecao pelo melhor val (identico ao eval_test_mnist.py).
  - A RegLog reusa StandardScaler + LogisticRegression (mesmo pipeline do
    script original auto_treinamento.py), com max_iter alto para garantir
    convergencia (corrige o max_iter baixo apontado na revisao).

Roda na GPU do liae-daniela:
  CUDA_VISIBLE_DEVICES=0 nohup ~/miniconda3/bin/python selecao_classificador.py \
      > saida_selecao.log 2>&1 &
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import time
import copy

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report)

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
# CONFIG — identica ao experimento (eval_test_mnist.py)
# ==============================================

N_LABELED = 130
TEST_SAMPLES = 20000
VAL_OPTUNA_SAMPLES = 500
PREDICT_BATCH_SIZE = 256
N_CLASSES = 10
CNN_EPOCHS = 40          # mesmo do baseline supervisionado 130
CNN_RUNS = 3             # 3 seeds, pega melhor val (igual baseline)
REGLOG_MAX_ITER = 1000   # alto p/ garantir convergencia (corrige max_iter baixo)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

# Config EXATA do melhor trial mono (Trial 173) — mesma arquitetura do baseline
BEST_MONO = dict(
    n_filters1=64, n_filters2=32,
    n_fc1=256, n_fc2=128,
    dropout_conv=0.1148264529585899, dropout_fc=0.3216259054722802,
    batch_size=64, lr=0.0031569678892718, weight_decay=0.0001264228259471,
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
# AUXILIARES CNN (identicos ao eval_test_mnist.py)
# ==============================================

def _to_4d(X):
    if X.ndim in (2, 3):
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

print(f"  Labeled (130): {len(X_labeled)} | Val: {len(X_val)} | Test: {len(X_test)}")

# versoes achatadas (784) para a RegLog
X_labeled_flat = X_labeled.reshape(len(X_labeled), -1)
X_val_flat = X_val.reshape(len(X_val), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

def metricas(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0)
    return acc, p, r, f1

# ==============================================
# 1. CNN — supervisionada nas 130 (3 seeds, melhor val)
# ==============================================

print("\n" + "=" * 60)
print("  1. CNN — supervisionada nas 130 amostras (arquitetura Trial 173)")
print("=" * 60)

best_val_cnn = 0
best_model_cnn = None
t0 = time.time()
for run in range(CNN_RUNS):
    torch.manual_seed(42 + run); np.random.seed(42 + run)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    modelo = train_model(X_labeled, y_labeled, n_epochs=CNN_EPOCHS, **{k: BEST_MONO[k] for k in
        ['batch_size', 'lr', 'weight_decay',
         'n_filters1', 'n_filters2', 'n_fc1', 'n_fc2',
         'dropout_conv', 'dropout_fc', 'optimizer_type']})
    val_acc = accuracy_score(y_val, predict_batch(modelo, X_val))
    print(f"  Run {run+1}/{CNN_RUNS}: val_acc={val_acc:.4f}")
    if val_acc > best_val_cnn:
        best_val_cnn = val_acc
        best_model_cnn = copy.deepcopy(modelo)
    del modelo
tempo_cnn = time.time() - t0

y_pred_cnn = predict_batch(best_model_cnn, X_test)
acc_cnn, p_cnn, r_cnn, f1_cnn = metricas(y_test, y_pred_cnn)
print(f"\n  CNN — teste ({TEST_SAMPLES} imgs):")
print(f"    Acuracia: {acc_cnn:.4f} | Precisao(macro): {p_cnn:.4f} | "
      f"Recall(macro): {r_cnn:.4f} | F1(macro): {f1_cnn:.4f}")
print(f"    Tempo de treino: {tempo_cnn:.1f}s")
print("\n  Relatorio por classe (CNN):")
print(classification_report(y_test, y_pred_cnn, digits=4, zero_division=0))

# ==============================================
# 2. REGRESSAO LOGISTICA — supervisionada nas 130
# ==============================================

print("\n" + "=" * 60)
print("  2. Regressao Logistica — supervisionada nas 130 amostras")
print("=" * 60)

scaler = StandardScaler()
X_labeled_scaled = scaler.fit_transform(X_labeled_flat)
X_test_scaled = scaler.transform(X_test_flat)

t0 = time.time()
reglog = LogisticRegression(
    C=1.0, max_iter=REGLOG_MAX_ITER, solver='lbfgs',
    random_state=42, n_jobs=-1)
reglog.fit(X_labeled_scaled, y_labeled)
tempo_reglog = time.time() - t0

y_pred_reglog = reglog.predict(X_test_scaled)
acc_rl, p_rl, r_rl, f1_rl = metricas(y_test, y_pred_reglog)
print(f"\n  RegLog — teste ({TEST_SAMPLES} imgs):")
print(f"    Acuracia: {acc_rl:.4f} | Precisao(macro): {p_rl:.4f} | "
      f"Recall(macro): {r_rl:.4f} | F1(macro): {f1_rl:.4f}")
print(f"    Tempo de treino: {tempo_reglog:.1f}s")
print(f"    Iteracoes ate convergir: {reglog.n_iter_}")
print("\n  Relatorio por classe (RegLog):")
print(classification_report(y_test, y_pred_reglog, digits=4, zero_division=0))

# ==============================================
# TABELA FINAL — pronta para a Secao 5.3.1
# ==============================================

print("\n" + "=" * 60)
print("  RESUMO — selecao do classificador (teste 20.000 imgs)")
print("=" * 60)
print(f"\n  {'Classificador':<22} {'Acuracia':>9} {'Precisao':>9} {'Recall':>8} {'F1':>7} {'Tempo(s)':>9}")
print(f"  {'-'*22} {'-'*9} {'-'*9} {'-'*8} {'-'*7} {'-'*9}")
print(f"  {'CNN':<22} {acc_cnn:>9.4f} {p_cnn:>9.4f} {r_cnn:>8.4f} {f1_cnn:>7.4f} {tempo_cnn:>9.1f}")
print(f"  {'Regressao Logistica':<22} {acc_rl:>9.4f} {p_rl:>9.4f} {r_rl:>8.4f} {f1_rl:>7.4f} {tempo_reglog:>9.1f}")
print(f"\n  Diferenca de acuracia (CNN - RegLog): {(acc_cnn - acc_rl)*100:+.2f} pp")

print("\n  --- Linhas LaTeX (virgula decimal) ---")
def br(x): return f"{x*100:.1f}".replace('.', '{,}')
print(f"  CNN & {br(acc_cnn)}\\% & {br(p_cnn)}\\% & {br(r_cnn)}\\% & {br(f1_cnn)}\\% \\\\")
print(f"  Regressão logística & {br(acc_rl)}\\% & {br(p_rl)}\\% & {br(r_rl)}\\% & {br(f1_rl)}\\% \\\\")
