import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import optuna
import seaborn as sns
import os
from datetime import datetime
import pandas as pd
import time
import sqlite3
import pickle
import copy
from PIL import Image

# ==============================================
# IMPORTAÇÕES DO PYTORCH
# ==============================================

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    import torchvision
    from torchvision.datasets import STL10
    import torchvision.transforms as transforms
    print("✅ PyTorch importado com sucesso")
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   Torchvision version: {torchvision.__version__}")
    print(f"   CUDA disponível: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memória GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
except ImportError:
    print("❌ PyTorch não está instalado. Instale com: pip install torch torchvision")
    exit(1)

# ==============================================
# FUNÇÕES AUXILIARES PARA MÉTRICAS INTERMEDIÁRIAS
# ==============================================

def calcular_estabilidade_variacao(acuracias):
    if len(acuracias) <= 1:
        return 0.0
    std_val = np.std(acuracias)
    return max(0, 1 - (std_val / 0.25))

def calcular_estabilidade_monotonia(acuracias):
    if len(acuracias) <= 1:
        return 0.0
    melhorias = 0
    for i in range(1, len(acuracias)):
        if acuracias[i] > acuracias[i-1]:
            melhorias += 1
    return melhorias / (len(acuracias) - 1)

def calcular_estabilidade_composta(acuracias, confiancas_por_iteracao):
    if len(acuracias) <= 1:
        return 0.0
    estab_acuracia = calcular_estabilidade_variacao(acuracias) * 0.4
    estab_monotonia = calcular_estabilidade_monotonia(acuracias) * 0.3
    if confiancas_por_iteracao and len(confiancas_por_iteracao) > 1:
        medias_confianca = [np.mean(conf) if len(conf) > 0 else 0 for conf in confiancas_por_iteracao]
        estab_confianca = calcular_estabilidade_variacao(medias_confianca) * 0.3
    else:
        estab_confianca = 0
    return estab_acuracia + estab_monotonia + estab_confianca

# ==============================================
# CONFIGURAÇÃO PARA STL-10 — MONO-OBJETIVO
# ==============================================

print("=" * 80)
print("🔬 PESQUISA: OTIMIZAÇÃO MONO-OBJETIVO EM AUTO-TREINAMENTO — STL-10")
print("=" * 80)
print(f"Início: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")

N_LABELED = 500
VAL_OPTUNA_SAMPLES = 750
N_SUCCESSFUL_TRIALS = 200
MAX_TOTAL_TRIALS = 1000
MAX_ITER = 10
PREDICT_BATCH_SIZE = 256
N_UNLABELED_POOL = 20000
IMG_SIZE = 96
N_CHANNELS = 3
N_CLASSES = 10

STL10_MEAN = [0.4467, 0.4398, 0.4066]
STL10_STD = [0.2603, 0.2566, 0.2713]

print(f"\n🎯 CONFIGURAÇÃO PARA STL-10 (96×96 RGB, 10 classes):")
print(f"   • Rotuladas iniciais: {N_LABELED}")
print(f"   • Pool não-rotulado: {N_UNLABELED_POOL:,} imagens (subsample de 100k)")
print(f"   • Teste: 8.000 imagens")
print(f"   • Validação Optuna: {VAL_OPTUNA_SAMPLES}")
print(f"   • Trials alvo: {N_SUCCESSFUL_TRIALS} (máx total: {MAX_TOTAL_TRIALS})")
print(f"   • Otimização: MONO-OBJETIVO (Acurácia)")
print(f"   • Iterações: FIXO em {MAX_ITER} com early stopping por estagnação (patience=3)")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Dispositivo: {DEVICE}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

# ==============================================
# TRANSFORMS E DATASET CUSTOMIZADO
# ==============================================

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(96, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=STL10_MEAN, std=STL10_STD)
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=STL10_MEAN, std=STL10_STD)
])

class AugmentedDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        img = Image.fromarray(np.transpose(img, (1, 2, 0)))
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
        img = self.images[idx]
        img = Image.fromarray(np.transpose(img, (1, 2, 0)))
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img

# ==============================================
# ARQUITETURA CNN VARIÁVEL PARA STL-10
# ==============================================

class STL10_CNN_Variavel(nn.Module):
    def __init__(self, n_filters1=64, n_filters2=128, n_filters3=256,
                 n_fc1=512, n_fc2=256, dropout_conv=0.25, dropout_fc=0.3,
                 use_block4=False, n_filters4=512):
        super().__init__()

        self.use_block4 = use_block4
        self.n_filters1 = n_filters1
        self.n_filters2 = n_filters2
        self.n_filters3 = n_filters3
        self.n_filters4 = n_filters4
        self.n_fc1 = n_fc1
        self.n_fc2 = n_fc2

        self.block1 = nn.Sequential(
            nn.Conv2d(N_CHANNELS, n_filters1, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters1), nn.ReLU(),
            nn.Conv2d(n_filters1, n_filters1, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_conv)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(n_filters1, n_filters2, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters2), nn.ReLU(),
            nn.Conv2d(n_filters2, n_filters2, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters2), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_conv)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(n_filters2, n_filters3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters3), nn.ReLU(),
            nn.Conv2d(n_filters3, n_filters3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters3), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_conv)
        )

        if use_block4:
            self.block4 = nn.Sequential(
                nn.Conv2d(n_filters3, n_filters4, kernel_size=3, padding=1),
                nn.BatchNorm2d(n_filters4), nn.ReLU(),
                nn.Conv2d(n_filters4, n_filters4, kernel_size=3, padding=1),
                nn.BatchNorm2d(n_filters4), nn.ReLU(),
                nn.MaxPool2d(2), nn.Dropout2d(dropout_conv)
            )
            flat_size = n_filters4 * 6 * 6
        else:
            self.block4 = None
            flat_size = n_filters3 * 12 * 12

        self.fc_block = nn.Sequential(
            nn.Linear(flat_size, n_fc1), nn.ReLU(), nn.Dropout(dropout_fc),
            nn.Linear(n_fc1, n_fc2), nn.ReLU(), nn.Dropout(dropout_fc * 0.5),
            nn.Linear(n_fc2, N_CLASSES)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        if self.block4 is not None:
            x = self.block4(x)
        x = x.view(x.size(0), -1)
        x = self.fc_block(x)
        return x

    def predict_proba_batch(self, X, batch_size=PREDICT_BATCH_SIZE):
        self.eval()
        dataset = PredictionDataset(X, transform=eval_transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
        all_probs = []
        with torch.no_grad():
            for batch_X in loader:
                batch_X = batch_X.to(DEVICE)
                outputs = self(batch_X)
                probabilities = F.softmax(outputs, dim=1)
                all_probs.append(probabilities.cpu().numpy())
                del batch_X, outputs, probabilities
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return np.vstack(all_probs)

    def predict_batch(self, X, batch_size=PREDICT_BATCH_SIZE):
        probas = self.predict_proba_batch(X, batch_size)
        return np.argmax(probas, axis=1)

    def calcular_flops(self):
        flops = 0
        flops += 2 * 3 * 3 * N_CHANNELS * self.n_filters1 * 96 * 96
        flops += 2 * 3 * 3 * self.n_filters1 * self.n_filters1 * 96 * 96
        flops += 2 * 3 * 3 * self.n_filters1 * self.n_filters2 * 48 * 48
        flops += 2 * 3 * 3 * self.n_filters2 * self.n_filters2 * 48 * 48
        flops += 2 * 3 * 3 * self.n_filters2 * self.n_filters3 * 24 * 24
        flops += 2 * 3 * 3 * self.n_filters3 * self.n_filters3 * 24 * 24
        if self.use_block4:
            flops += 2 * 3 * 3 * self.n_filters3 * self.n_filters4 * 12 * 12
            flops += 2 * 3 * 3 * self.n_filters4 * self.n_filters4 * 12 * 12
            flat_size = self.n_filters4 * 6 * 6
        else:
            flat_size = self.n_filters3 * 12 * 12
        flops += 2 * flat_size * self.n_fc1
        flops += 2 * self.n_fc1 * self.n_fc2
        flops += 2 * self.n_fc2 * N_CLASSES
        return flops

# ==============================================
# CLASSE DE AUTO-TREINAMENTO PARA STL-10
# ==============================================

class AutoTreinamentoSTL10:
    def __init__(self, n_filters1=64, n_filters2=128, n_filters3=256,
                 n_fc1=512, n_fc2=256, dropout_conv=0.25, dropout_fc=0.3,
                 use_block4=False, n_filters4=512,
                 strategy='fixed_threshold', strategy_params=None,
                 max_iter=30, n_epochs=20, batch_size=64,
                 lr=0.001, weight_decay=1e-4, optimizer_type='adamw'):

        self.n_filters1 = n_filters1
        self.n_filters2 = n_filters2
        self.n_filters3 = n_filters3
        self.n_fc1 = n_fc1
        self.n_fc2 = n_fc2
        self.dropout_conv = dropout_conv
        self.dropout_fc = dropout_fc
        self.use_block4 = use_block4
        self.n_filters4 = n_filters4

        self.strategy = strategy
        self.strategy_params = strategy_params or {}
        self.max_iter = max_iter
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.optimizer_type = optimizer_type

        self.model = None
        self.historico = []
        self.amostras_por_iteracao = []
        self.threshold_fixo = None
        self.tempo_total_treinamento = 0

        self.confiancas_por_iteracao = []
        self.taxas_selecao_por_iteracao = []
        self.convergencia_detalhada = []

    def _train_model(self, X_train, y_train):
        modelo = STL10_CNN_Variavel(
            n_filters1=self.n_filters1, n_filters2=self.n_filters2,
            n_filters3=self.n_filters3, n_fc1=self.n_fc1, n_fc2=self.n_fc2,
            dropout_conv=self.dropout_conv, dropout_fc=self.dropout_fc,
            use_block4=self.use_block4, n_filters4=self.n_filters4
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss()

        if self.optimizer_type == 'adamw':
            optimizer = optim.AdamW(modelo.parameters(), lr=self.lr,
                                   weight_decay=self.weight_decay)
        else:
            optimizer = optim.Adam(modelo.parameters(), lr=self.lr,
                                  weight_decay=self.weight_decay)

        train_dataset = AugmentedDataset(X_train, y_train, transform=train_transform)
        train_loader = DataLoader(train_dataset,
                                  batch_size=min(self.batch_size, len(X_train)),
                                  shuffle=True, drop_last=False,
                                  num_workers=2, pin_memory=True)

        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr,
            steps_per_epoch=len(train_loader), epochs=self.n_epochs
        )

        modelo.train()
        for epoch in range(self.n_epochs):
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(DEVICE)
                batch_y = batch_y.long().to(DEVICE)
                optimizer.zero_grad()
                outputs = modelo(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                del batch_X, batch_y, outputs, loss

        return modelo

    def _select_samples(self, confianca, predicoes, iteracao):
        if self.threshold_fixo is None:
            self.threshold_fixo = self.strategy_params.get('threshold_fixo', 0.85)
            print(f"      🎲 Threshold fixo definido: {self.threshold_fixo:.3f}")

        threshold = self.threshold_fixo
        mask = confianca >= threshold

        print(f"      Confiança: min={confianca.min():.3f}, "
              f"mediana={np.median(confianca):.3f}, max={confianca.max():.3f}")
        print(f"      Threshold: {threshold:.3f}, Selecionadas: {np.sum(mask)}/{len(confianca)}")

        return mask, threshold

    def treinar(self, X_rotulado, y_rotulado, X_nao_rotulado, X_val, y_val, trial_number=None):
        checkpoint_path = None
        if trial_number is not None:
            os.makedirs('checkpoints_stl10_mono', exist_ok=True)
            checkpoint_path = f'checkpoints_stl10_mono/trial_{trial_number}.pkl'

        X_treino = X_rotulado.copy()
        y_treino = y_rotulado.copy()
        pool_mask = np.ones(len(X_nao_rotulado), dtype=bool)
        start_iter = 0

        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"   ♻️  Retomando checkpoint: trial_{trial_number}.pkl")
            with open(checkpoint_path, 'rb') as f:
                ckpt = pickle.load(f)
            start_iter = ckpt['iter_completed']
            X_treino = ckpt['X_treino']
            y_treino = ckpt['y_treino']
            pool_mask = ckpt['pool_mask']
            self.historico = ckpt['historico']
            self.amostras_por_iteracao = ckpt['amostras_por_iteracao']
            self.convergencia_detalhada = ckpt['convergencia_detalhada']
            self.confiancas_por_iteracao = ckpt['confiancas_por_iteracao']
            self.taxas_selecao_por_iteracao = ckpt['taxas_selecao_por_iteracao']
            print(f"   ✅ Retomando da iteração {start_iter + 1}, {len(X_treino):,} amostras")

        melhor_acuracia_val = max([h['acuracia'] for h in self.historico]) if self.historico else -1.0
        self.melhor_modelo = None
        best_acc_for_stopping = melhor_acuracia_val
        iteracoes_sem_melhoria = 0

        print(f"\n🔄 INICIANDO AUTO-TREINAMENTO STL-10 (MONO-OBJETIVO)")
        print(f"   Arquitetura: Conv[{self.n_filters1},{self.n_filters2},{self.n_filters3}]"
              f"{f',{self.n_filters4}' if self.use_block4 else ''}, FC[{self.n_fc1},{self.n_fc2}]")
        print(f"   Amostras iniciais: {len(X_rotulado):,}")
        print(f"   Pool: {np.sum(pool_mask):,}")
        print(f"   Max iterações: {self.max_iter}")
        print("-" * 60)

        if self.threshold_fixo is None:
            self.threshold_fixo = self.strategy_params.get('threshold_fixo', 0.85)

        tempo_inicio_total = time.time()

        for i in range(start_iter, self.max_iter):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            tempo_inicio_iteracao = time.time()

            modelo = self._train_model(X_treino, y_treino)

            X_pool_atual = X_nao_rotulado[pool_mask]
            n_pool = len(X_pool_atual)
            print(f"   🔍 Prevendo em {n_pool:,} amostras...")
            probabilidades = modelo.predict_proba_batch(X_pool_atual, batch_size=PREDICT_BATCH_SIZE)
            confianca = np.max(probabilidades, axis=1)
            predicoes = np.argmax(probabilidades, axis=1)

            self.confiancas_por_iteracao.append(confianca)

            mask_selecionadas, threshold_usado = self._select_samples(confianca, predicoes, i)
            n_novas_amostras = np.sum(mask_selecionadas)

            taxa_selecao = n_novas_amostras / n_pool if n_pool > 0 else 0
            self.taxas_selecao_por_iteracao.append(taxa_selecao)

            if n_novas_amostras > 0:
                X_treino = np.concatenate([X_treino, X_pool_atual[mask_selecionadas]])
                y_treino = np.concatenate([y_treino, predicoes[mask_selecionadas]])
                indices_pool = np.where(pool_mask)[0]
                indices_removidos = indices_pool[mask_selecionadas]
                pool_mask[indices_removidos] = False

            y_pred_val = modelo.predict_batch(X_val, batch_size=PREDICT_BATCH_SIZE)
            acuracia = accuracy_score(y_val, y_pred_val)

            if acuracia > melhor_acuracia_val:
                melhor_acuracia_val = acuracia
                self.melhor_modelo = copy.deepcopy(modelo)

            # Early stopping por estagnação
            if acuracia > best_acc_for_stopping + 0.001:
                best_acc_for_stopping = acuracia
                iteracoes_sem_melhoria = 0
            else:
                iteracoes_sem_melhoria += 1

            tempo_iteracao = time.time() - tempo_inicio_iteracao

            self.convergencia_detalhada.append({
                'iteracao': i + 1, 'acuracia': acuracia,
                'confianca_media': np.mean(confianca) if n_pool > 0 else 0,
                'confianca_std': np.std(confianca) if n_pool > 0 else 0,
                'taxa_selecao': taxa_selecao,
                'amostras_adicionadas': n_novas_amostras,
                'tempo_iteracao': tempo_iteracao
            })

            self.amostras_por_iteracao.append({
                'iteracao': i + 1, 'threshold_usado': threshold_usado,
                'novas_amostras': n_novas_amostras, 'total_amostras': len(X_treino),
                'confianca_media': np.mean(confianca[mask_selecionadas]) if n_novas_amostras > 0 else 0,
                'amostras_restantes': int(np.sum(pool_mask)),
                'acuracia_val': acuracia, 'tempo_iteracao': tempo_iteracao
            })

            self.historico.append({'iteracao': i + 1, 'acuracia': acuracia})

            print(f"📊 Iteração {i+1}/{self.max_iter}: "
                  f"Amostras={len(X_treino):,}(+{n_novas_amostras:,}), "
                  f"Acc={acuracia:.4f}, Th={threshold_usado:.3f}, T={tempo_iteracao:.1f}s")

            if checkpoint_path:
                with open(checkpoint_path, 'wb') as f:
                    pickle.dump({
                        'iter_completed': i + 1,
                        'X_treino': X_treino, 'y_treino': y_treino,
                        'pool_mask': pool_mask,
                        'historico': self.historico,
                        'amostras_por_iteracao': self.amostras_por_iteracao,
                        'convergencia_detalhada': self.convergencia_detalhada,
                        'confiancas_por_iteracao': self.confiancas_por_iteracao,
                        'taxas_selecao_por_iteracao': self.taxas_selecao_por_iteracao,
                    }, f)

            if np.sum(pool_mask) == 0 or n_novas_amostras == 0 or iteracoes_sem_melhoria >= 3:
                motivo = ("pool esgotado" if np.sum(pool_mask) == 0
                          else "0 amostras selecionadas" if n_novas_amostras == 0
                          else f"estagnação ({iteracoes_sem_melhoria} iters sem melhoria)")
                print(f"   → Parada: {motivo}")
                break

            self.modelo_atual = modelo
            del modelo

        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        self.tempo_total_treinamento = time.time() - tempo_inicio_total
        self.modelo_final = self.melhor_modelo if self.melhor_modelo is not None else (
            self.modelo_atual if hasattr(self, 'modelo_atual') else None
        )

        print(f"\n📈 RESUMO: {len(self.historico)}/{self.max_iter} iterações, "
              f"Melhor acc={melhor_acuracia_val:.4f}, Tempo={self.tempo_total_treinamento:.1f}s")

        return self

    def calcular_metricas_intermediarias(self):
        if not self.convergencia_detalhada:
            return {}
        acuracias = [d['acuracia'] for d in self.convergencia_detalhada]
        taxas_selecao = [d['taxa_selecao'] for d in self.convergencia_detalhada]
        confiancas_medias = [d['confianca_media'] for d in self.convergencia_detalhada]
        return {
            'acuracia_inicial': acuracias[0],
            'acuracia_final': acuracias[-1],
            'melhoria_absoluta': acuracias[-1] - acuracias[0] if len(acuracias) > 1 else 0,
            'taxa_convergencia': (acuracias[-1] - acuracias[0]) / len(acuracias) if len(acuracias) > 1 else 0,
            'estabilidade_variacao': calcular_estabilidade_variacao(acuracias),
            'estabilidade_monotonia': calcular_estabilidade_monotonia(acuracias),
            'estabilidade_composta': calcular_estabilidade_composta(acuracias, self.confiancas_por_iteracao),
            'taxa_selecao_media': np.mean(taxas_selecao) if taxas_selecao else 0,
            'taxa_selecao_std': np.std(taxas_selecao) if len(taxas_selecao) > 1 else 0,
            'confianca_media_geral': np.mean(confiancas_medias) if confiancas_medias else 0,
            'total_amostras_adicionadas': sum([d['amostras_adicionadas'] for d in self.convergencia_detalhada]),
        }

    def prever(self, X):
        if self.modelo_final is None:
            raise ValueError("Modelo não treinado")
        return self.modelo_final.predict_batch(X, batch_size=PREDICT_BATCH_SIZE)

# ==============================================
# CARREGAR E PREPARAR DADOS STL-10
# ==============================================

print("\n📊 CARREGANDO E PREPARANDO DADOS STL-10...")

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

print(f"   • Train: {len(X_train_all):,} | Test: {len(X_test):,} | Unlabeled: {len(X_unlabeled_pool):,}")

# Dividir train (5000) → val(750) + labeled(250) + supervised(4000)
X_train_rest, X_val, y_train_rest, y_val = train_test_split(
    X_train_all, y_train_all, test_size=VAL_OPTUNA_SAMPLES,
    random_state=42, stratify=y_train_all
)

X_supervised, X_labeled, y_supervised, y_labeled = train_test_split(
    X_train_rest, y_train_rest, test_size=N_LABELED,
    random_state=42, stratify=y_train_rest
)

X_baseline = X_labeled.copy()
y_baseline = y_labeled.copy()

print(f"   • Supervisionado: {len(X_supervised):,} | Labeled: {len(X_labeled):,} | Val: {len(X_val):,}")

# ==============================================
# OTIMIZAÇÃO MONO-OBJETIVO
# ==============================================

def objetivo_mono_stl10(trial):
    """Mono-objetivo: maximizar acurácia (STL-10)"""

    n_filters1 = trial.suggest_categorical('n_filters1', [32, 64])
    n_filters2 = trial.suggest_categorical('n_filters2', [64, 128])
    n_filters3 = trial.suggest_categorical('n_filters3', [128, 256])
    use_block4 = trial.suggest_categorical('use_block4', [True, False])
    n_filters4 = trial.suggest_categorical('n_filters4', [256, 512]) if use_block4 else 0
    n_fc1 = trial.suggest_categorical('n_fc1', [256, 512])
    n_fc2 = trial.suggest_categorical('n_fc2', [128, 256])
    dropout_conv = trial.suggest_float('dropout_conv', 0.1, 0.5)
    dropout_fc = trial.suggest_float('dropout_fc', 0.2, 0.6)

    lr = trial.suggest_float('lr', 0.0001, 0.005, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
    optimizer_type = trial.suggest_categorical('optimizer', ['adam', 'adamw'])

    threshold_fixo = trial.suggest_float('threshold_fixo', 0.3, 0.95)

    BATCH_SIZE = trial.suggest_categorical('batch_size', [64, 128, 256])
    N_EPOCHS = trial.suggest_int('n_epochs', 8, 20)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    auto_treinamento = AutoTreinamentoSTL10(
        n_filters1=n_filters1, n_filters2=n_filters2, n_filters3=n_filters3,
        n_fc1=n_fc1, n_fc2=n_fc2,
        dropout_conv=dropout_conv, dropout_fc=dropout_fc,
        use_block4=use_block4, n_filters4=n_filters4,
        strategy='fixed_threshold',
        strategy_params={'threshold_fixo': threshold_fixo},
        max_iter=MAX_ITER,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE,
        lr=lr, weight_decay=weight_decay, optimizer_type=optimizer_type
    )
    auto_treinamento.threshold_fixo = threshold_fixo

    try:
        auto_treinamento.treinar(
            X_labeled, y_labeled, X_unlabeled_pool,
            X_val, y_val, trial_number=trial.number
        )

        if auto_treinamento.historico and len(auto_treinamento.historico) > 1:
            melhor_acuracia = max([h['acuracia'] for h in auto_treinamento.historico])

            if auto_treinamento.amostras_por_iteracao:
                total_adicionado = auto_treinamento.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
                eficiencia_dados = total_adicionado / len(X_unlabeled_pool)
            else:
                eficiencia_dados = 0

            if auto_treinamento.tempo_total_treinamento < 10.0:
                print(f"    ⚠️  Trial {trial.number}: Tempo muito baixo. Descartando.")
                return float('inf')

            if melhor_acuracia < 0.12:
                print(f"    ⚠️  Trial {trial.number}: Acurácia muito baixa ({melhor_acuracia:.4f}). Descartando.")
                return float('inf')

            trial.set_user_attr('melhor_acuracia', melhor_acuracia)
            trial.set_user_attr('eficiencia_dados', eficiencia_dados)
            trial.set_user_attr('tempo_total', auto_treinamento.tempo_total_treinamento)
            trial.set_user_attr('batch_size', BATCH_SIZE)
            trial.set_user_attr('n_epochs', N_EPOCHS)
            trial.set_user_attr('n_filters1', n_filters1)
            trial.set_user_attr('n_filters2', n_filters2)
            trial.set_user_attr('n_filters3', n_filters3)
            trial.set_user_attr('use_block4', use_block4)
            trial.set_user_attr('n_filters4', n_filters4)
            trial.set_user_attr('n_fc1', n_fc1)
            trial.set_user_attr('n_fc2', n_fc2)
            trial.set_user_attr('threshold_fixo', threshold_fixo)

            trial.set_user_attr('acuracia_display', f"{melhor_acuracia:.4f}")
            trial.set_user_attr('uso_amostras_display', f"{eficiencia_dados*100:.1f}%")
            trial.set_user_attr('tempo_display', f"{auto_treinamento.tempo_total_treinamento:.1f}s")
            arch_str = f"Conv[{n_filters1},{n_filters2},{n_filters3}"
            if use_block4:
                arch_str += f",{n_filters4}"
            arch_str += f"], FC[{n_fc1},{n_fc2}]"
            trial.set_user_attr('arquitetura_display', arch_str)
            trial.set_user_attr('iteracoes_display', f"{len(auto_treinamento.historico)}")

            print(f"    ✅ Trial {trial.number}: A={melhor_acuracia:.4f}, U={eficiencia_dados:.3f}, "
                  f"T={auto_treinamento.tempo_total_treinamento:.1f}s")

            # Mono-objetivo: minimizar (1 - acurácia)
            return 1 - melhor_acuracia

        print(f"    ❌ Trial {trial.number}: Sem histórico suficiente.")
        return float('inf')

    except Exception as e:
        print(f"   ❌ Erro no trial {trial.number}: {str(e)[:200]}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float('inf')

# ==============================================
# EXECUTAR OTIMIZAÇÃO MONO-OBJETIVO
# ==============================================

print(f"\n🔬 EXECUTANDO ATÉ {N_SUCCESSFUL_TRIALS} TRIALS — MONO-OBJETIVO STL-10")
print("   Objetivo: Maximizar Acurácia")
print("=" * 80)

storage_name = "sqlite:///optuna_studies_stl10_mono_v4.db"

# Tentar retomar estudo existente no DB
study_name = None
try:
    existing_studies = optuna.study.get_all_study_summaries(storage=storage_name)
    for s in sorted(existing_studies, key=lambda x: x.n_trials, reverse=True):
        if s.study_name.startswith('stl10_mono_arquitetura_variavel_') and s.n_trials > 0:
            study_name = s.study_name
            print(f"📂 Retomando estudo existente: {study_name} ({s.n_trials} trials)")
            break
except Exception:
    pass

if study_name is None:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    study_name = f'stl10_mono_arquitetura_variavel_{timestamp}'
    print(f"📋 Criando novo estudo: {study_name}")

print(f"📁 DB: {storage_name}")
print(f"📋 Study: {study_name}")

study_mono = optuna.create_study(
    direction="minimize",
    study_name=study_name,
    sampler=optuna.samplers.TPESampler(seed=42, consider_prior=True, prior_weight=1.0),
    storage=storage_name,
    load_if_exists=True
)

study_mono.set_user_attr("dataset", "STL-10")
study_mono.set_user_attr("model", "STL10_CNN_Variavel")
study_mono.set_user_attr("n_labeled", N_LABELED)
study_mono.set_user_attr("n_unlabeled", len(X_unlabeled_pool))
study_mono.set_user_attr("objective", "Acurácia")
study_mono.set_user_attr("optimizer", "TPE")
study_mono.set_user_attr("max_iter", f"{MAX_ITER} (fixo)")

def contar_trials_sucesso(study):
    return len([t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
                and 'melhor_acuracia' in t.user_attrs])

n_sucesso = contar_trials_sucesso(study_mono)
print(f"   • Trials bem-sucedidos: {n_sucesso}/{N_SUCCESSFUL_TRIALS}")

while contar_trials_sucesso(study_mono) < N_SUCCESSFUL_TRIALS:
    n_sucesso = contar_trials_sucesso(study_mono)
    n_total = len(study_mono.trials)
    if n_total >= MAX_TOTAL_TRIALS:
        print(f"\n⚠️  LIMITE: {n_total} trials. Sucesso: {n_sucesso}/{N_SUCCESSFUL_TRIALS}.")
        break
    print(f"\n▶️  TRIAL {n_total + 1} (sucesso: {n_sucesso}/{N_SUCCESSFUL_TRIALS})")
    study_mono.optimize(objetivo_mono_stl10, n_trials=1)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"\n✅ OTIMIZAÇÃO MONO-OBJETIVO STL-10 CONCLUÍDA")

# ==============================================
# ANÁLISE DOS RESULTADOS
# ==============================================

print("\n" + "=" * 80)
print("📊 RESULTADOS — MONO-OBJETIVO STL-10")
print("=" * 80)

trials = study_mono.trials
trials_validos = [t for t in trials
                  if t.state == optuna.trial.TrialState.COMPLETE
                  and 'melhor_acuracia' in t.user_attrs]

print(f"   • Trials totais: {len(trials)}")
print(f"   • Trials válidos: {len(trials_validos)}")

if trials_validos:
    acuracias = [t.user_attrs['melhor_acuracia'] for t in trials_validos]
    eficiencias = [t.user_attrs.get('eficiencia_dados', 0) for t in trials_validos]
    tempos = [t.user_attrs.get('tempo_total', 0) for t in trials_validos]

    print(f"\n   • Acurácia: {np.mean(acuracias):.4f} ± {np.std(acuracias):.4f}")
    print(f"   • Melhor: {np.max(acuracias):.4f}")
    print(f"   • Efic. dados média: {np.mean(eficiencias)*100:.1f}%")
    print(f"   • Tempo médio: {np.mean(tempos):.1f}s")

    # Melhor trial
    best_trial = study_mono.best_trial
    print(f"\n🏆 MELHOR TRIAL:")
    print(f"   • Acurácia: {best_trial.user_attrs['melhor_acuracia']:.4f}")
    print(f"   • Parâmetros:")
    for k, v in best_trial.params.items():
        print(f"     {k}: {v}")

    # ==============================================
    # TREINAR MODELO FINAL
    # ==============================================

    print("\n" + "=" * 70)
    print("🧪 TREINANDO MODELO FINAL — MONO-OBJETIVO STL-10")
    print("=" * 70)

    params = best_trial.params
    auto_final = AutoTreinamentoSTL10(
        n_filters1=params.get('n_filters1', 64),
        n_filters2=params.get('n_filters2', 128),
        n_filters3=params.get('n_filters3', 256),
        n_fc1=params.get('n_fc1', 512),
        n_fc2=params.get('n_fc2', 256),
        dropout_conv=params.get('dropout_conv', 0.25),
        dropout_fc=params.get('dropout_fc', 0.3),
        use_block4=params.get('use_block4', False),
        n_filters4=params.get('n_filters4', 512),
        strategy='fixed_threshold',
        strategy_params={'threshold_fixo': params.get('threshold_fixo', 0.85)},
        max_iter=MAX_ITER,
        n_epochs=params.get('n_epochs', 20),
        batch_size=params.get('batch_size', 64),
        lr=params.get('lr', 0.001),
        weight_decay=params.get('weight_decay', 1e-4),
        optimizer_type=params.get('optimizer', 'adamw')
    )
    auto_final.threshold_fixo = params.get('threshold_fixo', 0.85)

    auto_final.treinar(X_labeled, y_labeled, X_unlabeled_pool, X_val, y_val)

    modelo_final_test = STL10_CNN_Variavel(
        n_filters1=params.get('n_filters1', 64),
        n_filters2=params.get('n_filters2', 128),
        n_filters3=params.get('n_filters3', 256),
        n_fc1=params.get('n_fc1', 512),
        n_fc2=params.get('n_fc2', 256),
        use_block4=params.get('use_block4', False),
        n_filters4=params.get('n_filters4', 512)
    )
    flops_final = modelo_final_test.calcular_flops()

    if auto_final.amostras_por_iteracao:
        total_adicionado = auto_final.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
        uso_real = total_adicionado / len(X_unlabeled_pool)
        iteracoes_realizadas = len(auto_final.historico)
    else:
        uso_real = 0
        iteracoes_realizadas = 0

    semi_final_samples = auto_final.amostras_por_iteracao[-1]['total_amostras'] if auto_final.amostras_por_iteracao else N_LABELED
    tempo_total_semi = auto_final.tempo_total_treinamento

else:
    print("❌ Nenhum trial válido.")
    auto_final = AutoTreinamentoSTL10(max_iter=MAX_ITER)
    auto_final.treinar(X_labeled, y_labeled, X_unlabeled_pool, X_val, y_val)
    semi_final_samples = N_LABELED
    tempo_total_semi = auto_final.tempo_total_treinamento

# ==============================================
# SUPERVISIONADO + BASELINE
# ==============================================

print("\n" + "=" * 70)
print("🏆 TREINANDO SUPERVISIONADO COMPLETO — STL-10")
print("=" * 70)

modelo_supervisionado = STL10_CNN_Variavel().to(DEVICE)
sup_dataset = AugmentedDataset(X_supervised, y_supervised, transform=train_transform)
sup_loader = DataLoader(sup_dataset, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(modelo_supervisionado.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.001,
    steps_per_epoch=len(sup_loader), epochs=30)

modelo_supervisionado.train()
tempo_inicio_supervisionado = time.time()
for epoch in range(30):
    for images, labels in sup_loader:
        images = images.to(DEVICE)
        labels = labels.long().to(DEVICE)
        optimizer.zero_grad()
        outputs = modelo_supervisionado(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
    if (epoch + 1) % 10 == 0:
        print(f"   Época {epoch+1}/30")
tempo_total_supervisionado = time.time() - tempo_inicio_supervisionado

print(f"\n📊 TREINANDO BASELINE ({len(X_baseline):,} amostras)...")
modelo_baseline = STL10_CNN_Variavel().to(DEVICE)
bl_dataset = AugmentedDataset(X_baseline, y_baseline, transform=train_transform)
bl_loader = DataLoader(bl_dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
optimizer_bl = optim.AdamW(modelo_baseline.parameters(), lr=0.001, weight_decay=1e-4)
scheduler_bl = optim.lr_scheduler.OneCycleLR(optimizer_bl, max_lr=0.001,
    steps_per_epoch=len(bl_loader), epochs=40)

modelo_baseline.train()
tempo_inicio_baseline = time.time()
for epoch in range(40):
    for images, labels in bl_loader:
        images = images.to(DEVICE)
        labels = labels.long().to(DEVICE)
        optimizer_bl.zero_grad()
        outputs = modelo_baseline(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_bl.step()
        scheduler_bl.step()
tempo_total_baseline = time.time() - tempo_inicio_baseline

# ==============================================
# AVALIAÇÃO COMPARATIVA
# ==============================================

print("\n" + "=" * 70)
print("📊 AVALIAÇÃO COMPARATIVA FINAL — STL-10 (MONO-OBJETIVO)")
print("=" * 70)

modelo_supervisionado.eval()
y_pred_sup = modelo_supervisionado.predict_batch(X_test, batch_size=PREDICT_BATCH_SIZE)
supervised_acc = accuracy_score(y_test, y_pred_sup)

if auto_final and hasattr(auto_final, 'prever'):
    y_pred_semi = auto_final.prever(X_test)
    semi_acc = accuracy_score(y_test, y_pred_semi)
else:
    semi_acc = 0.0

modelo_baseline.eval()
y_pred_bl = modelo_baseline.predict_batch(X_test, batch_size=PREDICT_BATCH_SIZE)
baseline_acc = accuracy_score(y_test, y_pred_bl)

if auto_final and auto_final.amostras_por_iteracao:
    total_ad = auto_final.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
    uso_semi = total_ad / len(X_unlabeled_pool) * 100
    iteracoes_realizadas = len(auto_final.historico)
else:
    uso_semi = 0
    iteracoes_realizadas = 0

print(f"\n{'MÉTODO':<35} {'ACURÁCIA':<10} {'USO AMOSTRAS':<15} {'TEMPO (s)':<12}")
print("-" * 75)
print(f"{'1. SUPERVISIONADO':<35} {supervised_acc:<10.4f} {'N/A':<15} {tempo_total_supervisionado:<12.1f}")
print(f"{'2. SEMI-SUPERVISIONADO (Mono)':<35} {semi_acc:<10.4f} {uso_semi:<14.1f}% {tempo_total_semi:<12.1f}")
print(f"{'3. BASELINE':<35} {baseline_acc:<10.4f} {'N/A':<15} {tempo_total_baseline:<12.1f}")

if baseline_acc > 0:
    print(f"\n   • Melhoria sobre baseline: {((semi_acc - baseline_acc) / baseline_acc * 100):+.1f}%")
if supervised_acc > 0:
    print(f"   • Gap para supervisionado: {((supervised_acc - semi_acc) / supervised_acc * 100):.1f}%")

# ==============================================
# SALVAR RESULTADOS
# ==============================================

with open(f'study_{study_name}.pkl', 'wb') as f:
    pickle.dump(study_mono, f)

try:
    df = study_mono.trials_dataframe()
    df.to_csv(f'trials_{study_name}.csv', index=False)
    print(f"\n✅ Resultados salvos: study_{study_name}.pkl + CSV")
except Exception as e:
    print(f"⚠️  Erro CSV: {e}")

with open(f'resumo_{study_name}.txt', 'w', encoding='utf-8') as f:
    f.write(f"RESUMO: {study_name}\n{'='*50}\n")
    f.write(f"Dataset: STL-10 | Objetivo: Acurácia (TPE)\n")
    f.write(f"Trials: {len(trials)} total, {len(trials_validos)} válidos\n")
    if trials_validos:
        f.write(f"Melhor acurácia: {np.max(acuracias):.4f}\n")
        f.write(f"Média: {np.mean(acuracias):.4f}\n")

print(f"\n💡 Dashboard: optuna-dashboard sqlite:///optuna_studies_stl10_mono_v4.db")
print("\n" + "=" * 80)
print("✅ OTIMIZAÇÃO MONO-OBJETIVO STL-10 CONCLUÍDA!")
print("=" * 80)
