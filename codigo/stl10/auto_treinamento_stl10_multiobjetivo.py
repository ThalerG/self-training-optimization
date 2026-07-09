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
    """Calcula estabilidade baseada na variação entre iterações"""
    if len(acuracias) <= 1:
        return 0.0
    std_val = np.std(acuracias)
    return max(0, 1 - (std_val / 0.25))

def calcular_estabilidade_monotonia(acuracias):
    """Calcula estabilidade baseada em monotonicidade"""
    if len(acuracias) <= 1:
        return 0.0
    melhorias = 0
    for i in range(1, len(acuracias)):
        if acuracias[i] > acuracias[i-1]:
            melhorias += 1
    return melhorias / (len(acuracias) - 1)

def calcular_estabilidade_composta(acuracias, confiancas_por_iteracao):
    """Métrica composta de estabilidade"""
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
# CONFIGURAÇÃO PARA STL-10
# ==============================================

print("=" * 80)
print("🔬 PESQUISA: OTIMIZAÇÃO MULTI-OBJETIVO EM AUTO-TREINAMENTO — STL-10")
print("=" * 80)
print(f"Início: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")

N_LABELED = 500               # Rotuladas iniciais (50 por classe, stratified)
VAL_OPTUNA_SAMPLES = 750       # Validação estável e exclusiva para Optuna
N_SUCCESSFUL_TRIALS = 200      # Trials de sucesso alvo
MAX_TOTAL_TRIALS = 1000        # Limite de segurança
MAX_ITER = 10                  # Iterações máximas de auto-treinamento
PREDICT_BATCH_SIZE = 256       # Batch para previsão
N_UNLABELED_POOL = 20000       # Subsample do pool não-rotulado
IMG_SIZE = 96
N_CHANNELS = 3
N_CLASSES = 10

# Normalização STL-10 (valores pré-calculados)
STL10_MEAN = [0.4467, 0.4398, 0.4066]
STL10_STD = [0.2603, 0.2566, 0.2713]

print(f"\n🎯 CONFIGURAÇÃO PARA STL-10 (96×96 RGB, 10 classes):")
print(f"   • Rotuladas iniciais (semi-supervisionado): {N_LABELED}")
print(f"   • Pool não-rotulado: {N_UNLABELED_POOL:,} imagens (subsample de 100k)")
print(f"   • Teste: 8.000 imagens (split STL-10)")
print(f"   • Validação Optuna (estável): {VAL_OPTUNA_SAMPLES}")
print(f"   • Trials de sucesso alvo: {N_SUCCESSFUL_TRIALS} (máx total: {MAX_TOTAL_TRIALS})")
print(f"   • Otimização: 2-OBJETIVOS (Acurácia vs Uso de Amostras)")
print(f"   • Iterações: FIXO em {MAX_ITER} com early stopping por estagnação (patience=3)")

# Configurar device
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
    """Dataset com augmentation on-the-fly para treino"""
    def __init__(self, images, labels, transform=None):
        self.images = images    # numpy uint8 (N, 3, 96, 96)
        self.labels = labels    # numpy int
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]  # (3, 96, 96) uint8
        img = Image.fromarray(np.transpose(img, (1, 2, 0)))  # -> (96, 96, 3) para PIL
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, self.labels[idx]

class PredictionDataset(Dataset):
    """Dataset para predição (sem labels)"""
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
    """CNN variável para STL-10 (96×96 RGB) — 3 blocos obrigatórios + 1 opcional"""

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

        # Block 1: 3×96×96 → f1×48×48
        self.block1 = nn.Sequential(
            nn.Conv2d(N_CHANNELS, n_filters1, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters1),
            nn.ReLU(),
            nn.Conv2d(n_filters1, n_filters1, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_conv)
        )

        # Block 2: f1×48×48 → f2×24×24
        self.block2 = nn.Sequential(
            nn.Conv2d(n_filters1, n_filters2, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters2),
            nn.ReLU(),
            nn.Conv2d(n_filters2, n_filters2, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_conv)
        )

        # Block 3: f2×24×24 → f3×12×12
        self.block3 = nn.Sequential(
            nn.Conv2d(n_filters2, n_filters3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters3),
            nn.ReLU(),
            nn.Conv2d(n_filters3, n_filters3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_conv)
        )

        # Block 4 (opcional): f3×12×12 → f4×6×6
        if use_block4:
            self.block4 = nn.Sequential(
                nn.Conv2d(n_filters3, n_filters4, kernel_size=3, padding=1),
                nn.BatchNorm2d(n_filters4),
                nn.ReLU(),
                nn.Conv2d(n_filters4, n_filters4, kernel_size=3, padding=1),
                nn.BatchNorm2d(n_filters4),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout_conv)
            )
            flat_size = n_filters4 * 6 * 6
        else:
            self.block4 = None
            flat_size = n_filters3 * 12 * 12

        self.fc_block = nn.Sequential(
            nn.Linear(flat_size, n_fc1),
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(n_fc1, n_fc2),
            nn.ReLU(),
            nn.Dropout(dropout_fc * 0.5),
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
        """Previsão em batches — X é numpy uint8 (N, 3, 96, 96)"""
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
        """Estimativa de FLOPs para uma imagem 96×96 RGB"""
        flops = 0
        # Block 1
        flops += 2 * 3 * 3 * N_CHANNELS * self.n_filters1 * 96 * 96
        flops += 2 * 3 * 3 * self.n_filters1 * self.n_filters1 * 96 * 96
        # Block 2 (após pool → 48×48)
        flops += 2 * 3 * 3 * self.n_filters1 * self.n_filters2 * 48 * 48
        flops += 2 * 3 * 3 * self.n_filters2 * self.n_filters2 * 48 * 48
        # Block 3 (após pool → 24×24)
        flops += 2 * 3 * 3 * self.n_filters2 * self.n_filters3 * 24 * 24
        flops += 2 * 3 * 3 * self.n_filters3 * self.n_filters3 * 24 * 24
        # Block 4 (opcional, após pool → 12×12)
        if self.use_block4:
            flops += 2 * 3 * 3 * self.n_filters3 * self.n_filters4 * 12 * 12
            flops += 2 * 3 * 3 * self.n_filters4 * self.n_filters4 * 12 * 12
            flat_size = self.n_filters4 * 6 * 6
        else:
            flat_size = self.n_filters3 * 12 * 12
        # FC
        flops += 2 * flat_size * self.n_fc1
        flops += 2 * self.n_fc1 * self.n_fc2
        flops += 2 * self.n_fc2 * N_CLASSES
        return flops

# ==============================================
# CLASSE DE AUTO-TREINAMENTO PARA STL-10
# ==============================================

class AutoTreinamentoSTL10:
    """Auto-treinamento com CNN de arquitetura variável para STL-10"""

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
        """Treina o modelo com DataLoader e augmentation"""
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
            optimizer,
            max_lr=self.lr,
            steps_per_epoch=len(train_loader),
            epochs=self.n_epochs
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
        """Seleção com threshold fixo"""
        if self.threshold_fixo is None:
            self.threshold_fixo = self.strategy_params.get('threshold_fixo', 0.85)
            print(f"      🎲 Threshold fixo definido: {self.threshold_fixo:.3f}")

        threshold = self.threshold_fixo
        mask = confianca >= threshold

        print(f"      Confiança: min={confianca.min():.3f}, "
              f"mediana={np.median(confianca):.3f}, "
              f"max={confianca.max():.3f}")
        print(f"      Threshold fixo: {threshold:.3f}")
        print(f"      Amostras acima do threshold: {np.sum(mask)}/{len(confianca)}")

        return mask, threshold

    def treinar(self, X_rotulado, y_rotulado, X_nao_rotulado, X_val, y_val, trial_number=None):
        """Processo de auto-treinamento com coleta de métricas"""
        checkpoint_path = None
        if trial_number is not None:
            os.makedirs('checkpoints_stl10', exist_ok=True)
            checkpoint_path = f'checkpoints_stl10/trial_{trial_number}.pkl'

        # Inicializar estado
        X_treino = X_rotulado.copy()
        y_treino = y_rotulado.copy()
        # Pool: manter como referência + máscara (evita copiar 100K imagens)
        pool_mask = np.ones(len(X_nao_rotulado), dtype=bool)
        start_iter = 0

        # Retomar de checkpoint se existir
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
            print(f"   ✅ Retomando da iteração {start_iter + 1}, {len(X_treino):,} amostras já rotuladas")

        melhor_acuracia_val = max([h['acuracia'] for h in self.historico]) if self.historico else -1.0
        self.melhor_modelo = None
        best_acc_for_stopping = melhor_acuracia_val
        iteracoes_sem_melhoria = 0

        print(f"\n🔄 INICIANDO AUTO-TREINAMENTO STL-10")
        print(f"   Arquitetura: Conv[{self.n_filters1},{self.n_filters2},{self.n_filters3}]"
              f"{f',{self.n_filters4}' if self.use_block4 else ''}, FC[{self.n_fc1},{self.n_fc2}]")
        print(f"   Amostras iniciais: {len(X_rotulado):,} rotuladas")
        print(f"   Amostras não-rotuladas disponíveis: {np.sum(pool_mask):,}")
        print(f"   Máximo de iterações: {self.max_iter}")
        print("-" * 60)

        if self.threshold_fixo is None:
            self.threshold_fixo = self.strategy_params.get('threshold_fixo', 0.85)
            print(f"   🎲 Threshold fixo definido: {self.threshold_fixo:.3f}")

        tempo_inicio_total = time.time()

        for i in range(start_iter, self.max_iter):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            tempo_inicio_iteracao = time.time()

            # Treinar modelo
            modelo = self._train_model(X_treino, y_treino)

            # Prever no pool não-rotulado (só as amostras que ainda estão no pool)
            X_pool_atual = X_nao_rotulado[pool_mask]
            n_pool = len(X_pool_atual)
            print(f"   🔍 Prevendo em {n_pool:,} amostras não-rotuladas...")
            probabilidades = modelo.predict_proba_batch(X_pool_atual, batch_size=PREDICT_BATCH_SIZE)
            confianca = np.max(probabilidades, axis=1)
            predicoes = np.argmax(probabilidades, axis=1)

            self.confiancas_por_iteracao.append(confianca)

            # Selecionar amostras confiantes
            mask_selecionadas, threshold_usado = self._select_samples(confianca, predicoes, i)
            n_novas_amostras = np.sum(mask_selecionadas)

            taxa_selecao = n_novas_amostras / n_pool if n_pool > 0 else 0
            self.taxas_selecao_por_iteracao.append(taxa_selecao)

            # Adicionar ao treino
            if n_novas_amostras > 0:
                X_treino = np.concatenate([X_treino, X_pool_atual[mask_selecionadas]])
                y_treino = np.concatenate([y_treino, predicoes[mask_selecionadas]])
                # Atualizar pool_mask: remover as selecionadas
                indices_pool = np.where(pool_mask)[0]
                indices_removidos = indices_pool[mask_selecionadas]
                pool_mask[indices_removidos] = False

            # Avaliar na validação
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

            detalhes_iteracao = {
                'iteracao': i + 1,
                'acuracia': acuracia,
                'confianca_media': np.mean(confianca) if n_pool > 0 else 0,
                'confianca_std': np.std(confianca) if n_pool > 0 else 0,
                'taxa_selecao': taxa_selecao,
                'amostras_adicionadas': n_novas_amostras,
                'tempo_iteracao': tempo_iteracao
            }
            self.convergencia_detalhada.append(detalhes_iteracao)

            self.amostras_por_iteracao.append({
                'iteracao': i + 1,
                'threshold_usado': threshold_usado,
                'novas_amostras': n_novas_amostras,
                'total_amostras': len(X_treino),
                'confianca_media': np.mean(confianca[mask_selecionadas]) if n_novas_amostras > 0 else 0,
                'amostras_restantes': int(np.sum(pool_mask)),
                'acuracia_val': acuracia,
                'tempo_iteracao': tempo_iteracao
            })

            self.historico.append({'iteracao': i + 1, 'acuracia': acuracia})

            print(f"📊 Iteração {i+1}/{self.max_iter}:")
            print(f"   → Amostras rotuladas: {len(X_treino):,} (+{n_novas_amostras:,})")
            print(f"   → Acurácia validação: {acuracia:.4f}")
            print(f"   → Threshold usado: {threshold_usado:.3f}")
            print(f"   → Taxa de seleção: {taxa_selecao:.3f}")
            print(f"   → Tempo desta iteração: {tempo_iteracao:.1f}s")

            # Salvar checkpoint
            if checkpoint_path:
                with open(checkpoint_path, 'wb') as f:
                    pickle.dump({
                        'iter_completed': i + 1,
                        'X_treino': X_treino,
                        'y_treino': y_treino,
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

        # Deletar checkpoint ao concluir
        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        self.tempo_total_treinamento = time.time() - tempo_inicio_total

        self.modelo_final = self.melhor_modelo if self.melhor_modelo is not None else (
            self.modelo_atual if hasattr(self, 'modelo_atual') else None
        )

        print(f"\n📈 RESUMO DO AUTO-TREINAMENTO:")
        print(f"   • Iterações completadas: {len(self.historico)}/{self.max_iter}")
        print(f"   • Tempo total de treinamento: {self.tempo_total_treinamento:.1f}s")
        if self.historico:
            print(f"   • Acurácia inicial:            {self.historico[0]['acuracia']:.4f}")
            print(f"   • Acurácia final (última iter): {self.historico[-1]['acuracia']:.4f}")
            print(f"   • Acurácia melhor iteração:    {melhor_acuracia_val:.4f}  ← modelo_final")
            print(f"   • Crescimento do dataset: {((self.amostras_por_iteracao[-1]['total_amostras'] - len(X_rotulado)) / len(X_rotulado) * 100):.1f}%")

        return self

    def calcular_metricas_intermediarias(self):
        """Calcula todas as métricas intermediárias do processo"""
        if not self.convergencia_detalhada:
            return {}

        acuracias = [d['acuracia'] for d in self.convergencia_detalhada]
        taxas_selecao = [d['taxa_selecao'] for d in self.convergencia_detalhada]
        confiancas_medias = [d['confianca_media'] for d in self.convergencia_detalhada]

        metricas = {
            'acuracia_inicial': acuracias[0] if acuracias else 0,
            'acuracia_final': acuracias[-1] if acuracias else 0,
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
        return metricas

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

X_train_all = stl10_train.data       # (5000, 3, 96, 96) uint8
y_train_all = np.array(stl10_train.labels, dtype=np.int64)

X_test = stl10_test.data              # (8000, 3, 96, 96) uint8
y_test = np.array(stl10_test.labels, dtype=np.int64)

X_unlabeled_full = stl10_unlabeled.data  # (100000, 3, 96, 96) uint8
rng_pool = np.random.RandomState(42)
pool_indices = rng_pool.choice(len(X_unlabeled_full), size=N_UNLABELED_POOL, replace=False)
X_unlabeled_pool = X_unlabeled_full[pool_indices]
del X_unlabeled_full  # liberar ~2.6 GB de RAM

print(f"\n📈 Dados carregados:")
print(f"   • Train (rotulado): {len(X_train_all):,} imagens")
print(f"   • Test: {len(X_test):,} imagens")
print(f"   • Unlabeled: {len(X_unlabeled_pool):,} imagens")

# Dividir o train (5000) em: val(750) + labeled(250) + supervised(4000)
X_train_rest, X_val, y_train_rest, y_val = train_test_split(
    X_train_all, y_train_all,
    test_size=VAL_OPTUNA_SAMPLES,
    random_state=42,
    stratify=y_train_all
)

X_supervised, X_labeled, y_supervised, y_labeled = train_test_split(
    X_train_rest, y_train_rest,
    test_size=N_LABELED,
    random_state=42,
    stratify=y_train_rest
)

# Baseline: apenas as 250 amostras rotuladas iniciais
X_baseline = X_labeled.copy()
y_baseline = y_labeled.copy()

print(f"\n✅ DISTRIBUIÇÃO FINAL DOS DADOS:")
print(f"   • Supervisionado completo: {len(X_supervised):,} imagens rotuladas")
print(f"   • Semi-supervisionado:")
print(f"     - Rotuladas iniciais: {len(X_labeled):,} imagens")
print(f"     - Não-rotuladas disponíveis: {len(X_unlabeled_pool):,} imagens")
print(f"   • Baseline ({N_LABELED} amostras rotuladas): {len(X_baseline):,} imagens")
print(f"   • Validação Optuna (fixada): {len(X_val):,} imagens")
print(f"   • Teste (FIXO para todos): {len(X_test):,} imagens")

# ==============================================
# OTIMIZAÇÃO 2-OBJETIVOS COM ARQUITETURA VARIÁVEL
# ==============================================

def objetivo_2objetivos_stl10(trial):
    """Função objetivo com 2 objetivos: Acurácia e Uso de Amostras (STL-10)"""

    # ========== HIPERPARÂMETROS DA ARQUITETURA ==========
    n_filters1 = trial.suggest_categorical('n_filters1', [32, 64])
    n_filters2 = trial.suggest_categorical('n_filters2', [64, 128])
    n_filters3 = trial.suggest_categorical('n_filters3', [128, 256])
    use_block4 = trial.suggest_categorical('use_block4', [True, False])
    n_filters4 = trial.suggest_categorical('n_filters4', [256, 512]) if use_block4 else 0
    n_fc1 = trial.suggest_categorical('n_fc1', [256, 512])
    n_fc2 = trial.suggest_categorical('n_fc2', [128, 256])
    dropout_conv = trial.suggest_float('dropout_conv', 0.1, 0.5)
    dropout_fc = trial.suggest_float('dropout_fc', 0.2, 0.6)

    # ========== HIPERPARÂMETROS DE TREINAMENTO ==========
    lr = trial.suggest_float('lr', 0.0001, 0.005, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
    optimizer_type = trial.suggest_categorical('optimizer', ['adam', 'adamw'])

    # ========== THRESHOLD FIXO ==========
    threshold_fixo = trial.suggest_float('threshold_fixo', 0.3, 0.95)

    # ========== BATCH SIZE E EPOCHS ==========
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
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=lr,
        weight_decay=weight_decay,
        optimizer_type=optimizer_type
    )
    auto_treinamento.threshold_fixo = threshold_fixo

    try:
        auto_treinamento.treinar(
            X_labeled, y_labeled,
            X_unlabeled_pool,
            X_val, y_val,
            trial_number=trial.number
        )

        if auto_treinamento.historico and len(auto_treinamento.historico) > 1:
            metricas = auto_treinamento.calcular_metricas_intermediarias()

            melhor_acuracia = max([h['acuracia'] for h in auto_treinamento.historico])

            if auto_treinamento.amostras_por_iteracao:
                total_adicionado = auto_treinamento.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
                eficiencia_dados = total_adicionado / len(X_unlabeled_pool)
            else:
                eficiencia_dados = 0

            # Filtrar trials ruins (ajustado para STL-10)
            if auto_treinamento.tempo_total_treinamento < 10.0:
                print(f"    ⚠️  Trial {trial.number}: Tempo muito baixo ({auto_treinamento.tempo_total_treinamento:.1f}s). Descartando.")
                return (1.0, 1.0)

            if melhor_acuracia < 0.12:
                print(f"    ⚠️  Trial {trial.number}: Acurácia muito baixa ({melhor_acuracia:.4f}). Descartando.")
                return (1.0, 1.0)

            # Armazenar métricas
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
                  f"T={auto_treinamento.tempo_total_treinamento:.1f}s, "
                  f"Iters={len(auto_treinamento.historico)}/{MAX_ITER}")

            return (1 - melhor_acuracia, 1 - eficiencia_dados)

        print(f"    ❌ Trial {trial.number}: Sem histórico suficiente. Descartando.")
        return (1.0, 1.0)

    except Exception as e:
        print(f"   ❌ Erro no trial {trial.number}: {str(e)[:200]}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (1.0, 1.0)

# ==============================================
# EXECUTAR OTIMIZAÇÃO 2-OBJETIVOS COM SQLITE
# ==============================================

print(f"\n🔬 EXECUTANDO ATÉ {N_SUCCESSFUL_TRIALS} TRIALS BEM-SUCEDIDOS — 2 OBJETIVOS STL-10")
print("   Objetivos: 1) Maximizar Acurácia, 2) Maximizar Uso de Amostras")
print(f"   Iterações: fixas em {MAX_ITER} com early stopping por estagnação")
print("=" * 80)

storage_name = "sqlite:///optuna_studies_stl10_v4.db"

# Tentar retomar estudo existente no DB
study_name = None
try:
    existing_studies = optuna.study.get_all_study_summaries(storage=storage_name)
    for s in sorted(existing_studies, key=lambda x: x.n_trials, reverse=True):
        if s.study_name.startswith('stl10_2obj_arquitetura_variavel_') and s.n_trials > 0:
            study_name = s.study_name
            print(f"📂 Retomando estudo existente: {study_name} ({s.n_trials} trials)")
            break
except Exception:
    pass

if study_name is None:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    study_name = f'stl10_2obj_arquitetura_variavel_{timestamp}'
    print(f"📋 Criando novo estudo: {study_name}")

print(f"📁 Armazenando estudos em: {storage_name}")
print(f"📋 Nome do estudo: {study_name}")

study_2obj = optuna.create_study(
    directions=["minimize", "minimize"],
    study_name=study_name,
    sampler=optuna.samplers.NSGAIISampler(
        population_size=15,
        seed=42
    ),
    storage=storage_name,
    load_if_exists=True
)

study_2obj.set_user_attr("dataset", "STL-10")
study_2obj.set_user_attr("model", "STL10_CNN_Variavel")
study_2obj.set_user_attr("n_labeled", N_LABELED)
study_2obj.set_user_attr("n_unlabeled", len(X_unlabeled_pool))
study_2obj.set_user_attr("objectives", "1. Acurácia, 2. Uso de Amostras")
study_2obj.set_user_attr("optimizer", "NSGA-II")
study_2obj.set_user_attr("max_iter", f"{MAX_ITER} (fixo, early stopping por estagnação)")
study_2obj.set_user_attr("n_successful_trials_target", N_SUCCESSFUL_TRIALS)

def callback_2obj(study, trial):
    if trial.values and len(trial.values) == 2:
        acuracia = 1 - trial.values[0]
        uso_amostras = 1 - trial.values[1]
        tempo = trial.user_attrs.get('tempo_total', 0)
        print(f"  Trial {trial.number}: A={acuracia:.4f}, U={uso_amostras*100:.1f}%, T={tempo:.1f}s")

def contar_trials_sucesso(study):
    return len([t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
                and 'melhor_acuracia' in t.user_attrs])

n_sucesso = contar_trials_sucesso(study_2obj)
n_total = len(study_2obj.trials)
print(f"\n   • Trials bem-sucedidos: {n_sucesso}/{N_SUCCESSFUL_TRIALS}")
print(f"   • Trials totais executados: {n_total}")

while contar_trials_sucesso(study_2obj) < N_SUCCESSFUL_TRIALS:
    n_sucesso = contar_trials_sucesso(study_2obj)
    n_total = len(study_2obj.trials)
    if n_total >= MAX_TOTAL_TRIALS:
        print(f"\n⚠️  LIMITE DE SEGURANÇA: {n_total} trials totais. Sucesso: {n_sucesso}/{N_SUCCESSFUL_TRIALS}. Encerrando.")
        break
    print(f"\n▶️  TRIAL {n_total + 1} (sucesso: {n_sucesso}/{N_SUCCESSFUL_TRIALS})")
    study_2obj.optimize(objetivo_2objetivos_stl10, n_trials=1, callbacks=[callback_2obj])
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"\n✅ OTIMIZAÇÃO 2-OBJETIVOS STL-10 CONCLUÍDA")

# ==============================================
# ANÁLISE DOS RESULTADOS
# ==============================================

print("\n" + "=" * 80)
print("📊 RESULTADOS DA OTIMIZAÇÃO 2-OBJETIVOS — STL-10")
print("=" * 80)

trials = study_2obj.trials
trials_validos = []
trials_descartados = []

for t in trials:
    if t.values is not None and len(t.values) == 2:
        acuracia = 1 - t.values[0]
        tempo = t.user_attrs.get('tempo_total', 0)
        if tempo >= 10.0 and acuracia >= 0.15 and all(v < 0.99 for v in t.values):
            trials_validos.append(t)
        else:
            trials_descartados.append(t)

print(f"\n📈 ESTATÍSTICAS DOS TRIALS:")
print(f"   • Trials totais executados: {len(trials)}")
print(f"   • Trials válidos: {len(trials_validos)}")
print(f"   • Trials descartados: {len(trials_descartados)}")

if len(trials_validos) > 0:
    objetivos_array = np.array([t.values for t in trials_validos])
    acuracias = 1 - objetivos_array[:, 0]
    uso_amostras_array = 1 - objetivos_array[:, 1]
    tempos = [t.user_attrs.get('tempo_total', 0) for t in trials_validos]

    print(f"\n📈 ESTATÍSTICAS DOS {len(trials_validos)} TRIALS VÁLIDOS:")
    print(f"   • Acurácia média: {np.mean(acuracias):.4f} ± {np.std(acuracias):.4f}")
    print(f"   • Uso de amostras médio: {np.mean(uso_amostras_array)*100:.1f}% ± {np.std(uso_amostras_array)*100:.1f}%")
    print(f"   • Tempo médio: {np.mean(tempos):.1f}s ± {np.std(tempos):.1f}s")
    print(f"   • Melhor acurácia: {np.max(acuracias):.4f}")
    print(f"   • Maior uso de amostras: {np.max(uso_amostras_array)*100:.1f}%")

    correlacao = np.corrcoef(acuracias, uso_amostras_array)[0, 1]
    print(f"   • Correlação Acurácia-Uso: {correlacao:.3f}")

# ==============================================
# FRONTEIRA DE PARETO
# ==============================================

print("\n" + "=" * 80)
print("🏆 FRONTEIRA DE PARETO — STL-10")
print("=" * 80)

if len(trials_validos) > 0:
    study_temp = optuna.create_study(directions=["minimize", "minimize"])
    for trial_valido in trials_validos:
        study_temp.add_trial(trial_valido)
    pareto_trials = study_temp.best_trials
else:
    pareto_trials = []

print(f"\n🔍 {len(pareto_trials)} soluções na fronteira de Pareto:")

for i, trial in enumerate(pareto_trials):
    if trial.values and len(trial.values) == 2:
        acuracia = 1 - trial.values[0]
        uso_amostras = 1 - trial.values[1]
        tempo = trial.user_attrs.get('tempo_total', 0)
        threshold = trial.params.get('threshold_fixo', 0)
        print(f"\n  Solução {i+1}: A={acuracia:.4f}, U={uso_amostras*100:.1f}%, T={tempo:.1f}s, Th={threshold:.3f}")

# ==============================================
# SELEÇÃO DA MELHOR SOLUÇÃO PARETO
# ==============================================

print("\n" + "=" * 80)
print("🚀 SELEÇÃO DA MELHOR SOLUÇÃO PARETO — STL-10")
print("=" * 80)

if len(pareto_trials) > 0:
    pontuacoes = []
    for trial in pareto_trials:
        if trial.values and len(trial.values) == 2:
            acuracia = 1 - trial.values[0]
            uso_amostras = 1 - trial.values[1]
            pontuacao = (0.7 * acuracia) + (0.3 * uso_amostras)
            pontuacoes.append(pontuacao)

    if pontuacoes:
        melhor_idx = np.argmax(pontuacoes)
        melhor_trial_pareto = pareto_trials[melhor_idx]

        acuracia_melhor = 1 - melhor_trial_pareto.values[0]
        uso_amostras_melhor = 1 - melhor_trial_pareto.values[1]
        tempo_melhor = melhor_trial_pareto.user_attrs.get('tempo_total', 0)

        print(f"\n🎯 SOLUÇÃO SELECIONADA:")
        print(f"   • Acurácia: {acuracia_melhor:.4f}")
        print(f"   • Uso de amostras: {uso_amostras_melhor*100:.1f}%")
        print(f"   • Tempo: {tempo_melhor:.1f}s")
        print(f"   • Pontuação: {pontuacoes[melhor_idx]:.3f}")

        print(f"\n⚙️  PARÂMETROS OTIMIZADOS:")
        for key, value in melhor_trial_pareto.params.items():
            print(f"   • {key}: {value}")

        # ==============================================
        # TREINAR MODELO FINAL
        # ==============================================

        print("\n" + "=" * 70)
        print("🧪 TREINANDO MODELO FINAL COM PARÂMETROS OTIMIZADOS — STL-10")
        print("=" * 70)

        params = melhor_trial_pareto.params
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

        auto_final.treinar(
            X_labeled, y_labeled,
            X_unlabeled_pool,
            X_val, y_val
        )

        modelo_final_test = STL10_CNN_Variavel(
            n_filters1=params.get('n_filters1', 64),
            n_filters2=params.get('n_filters2', 128),
            n_filters3=params.get('n_filters3', 256),
            n_fc1=params.get('n_fc1', 512),
            n_fc2=params.get('n_fc2', 256),
            dropout_conv=params.get('dropout_conv', 0.25),
            dropout_fc=params.get('dropout_fc', 0.3),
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

        print(f"\n📊 RESUMO DO MODELO FINAL:")
        print(f"   • Acurácia melhor iter: {max(h['acuracia'] for h in auto_final.historico):.4f}")
        print(f"   • Uso de amostras: {uso_real*100:.1f}%")
        print(f"   • Iterações: {iteracoes_realizadas}/{MAX_ITER}")
        print(f"   • Tempo: {auto_final.tempo_total_treinamento:.1f}s")
        print(f"   • FLOPs: {flops_final/1e6:.1f}M")

        semi_final_samples = auto_final.amostras_por_iteracao[-1]['total_amostras'] if auto_final.amostras_por_iteracao else N_LABELED
        tempo_total_semi = auto_final.tempo_total_treinamento

    else:
        auto_final = None
        semi_final_samples = N_LABELED
        tempo_total_semi = 0
else:
    print("❌ Sem soluções Pareto. Usando parâmetros padrão.")
    auto_final = AutoTreinamentoSTL10(max_iter=MAX_ITER)
    auto_final.treinar(X_labeled, y_labeled, X_unlabeled_pool, X_val, y_val)
    semi_final_samples = auto_final.amostras_por_iteracao[-1]['total_amostras'] if auto_final.amostras_por_iteracao else N_LABELED
    tempo_total_semi = auto_final.tempo_total_treinamento

# ==============================================
# TREINAR MODELO SUPERVISIONADO COMPLETO
# ==============================================

print("\n" + "=" * 70)
print("🏆 TREINANDO MODELO SUPERVISIONADO COMPLETO — STL-10")
print(f"   ({len(X_supervised):,} amostras rotuladas)")
print("=" * 70)

modelo_supervisionado = STL10_CNN_Variavel().to(DEVICE)

sup_dataset = AugmentedDataset(X_supervised, y_supervised, transform=train_transform)
sup_loader = DataLoader(sup_dataset, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(modelo_supervisionado.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.001,
    steps_per_epoch=len(sup_loader),
    epochs=30
)

print(f"Treinando com {len(X_supervised):,} amostras rotuladas...")
modelo_supervisionado.train()

tempo_inicio_supervisionado = time.time()
for epoch in range(30):
    epoch_inicio = time.time()
    running_loss = 0

    for images, labels in sup_loader:
        images = images.to(DEVICE)
        labels = labels.long().to(DEVICE)
        optimizer.zero_grad()
        outputs = modelo_supervisionado(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()

    tempo_epoch = time.time() - epoch_inicio
    if (epoch + 1) % 5 == 0:
        print(f"   Época {epoch+1}/30 - Loss: {running_loss/len(sup_loader):.4f} - Tempo: {tempo_epoch:.1f}s")

tempo_total_supervisionado = time.time() - tempo_inicio_supervisionado
print(f"   Tempo total supervisionado: {tempo_total_supervisionado:.1f}s")

# ==============================================
# TREINAR MODELO BASELINE
# ==============================================

print("\n" + "=" * 70)
print("📊 TREINANDO MODELO BASELINE — STL-10")
print(f"   (Apenas {len(X_baseline):,} amostras rotuladas)")
print("=" * 70)

modelo_baseline = STL10_CNN_Variavel().to(DEVICE)

baseline_dataset = AugmentedDataset(X_baseline, y_baseline, transform=train_transform)
baseline_loader = DataLoader(baseline_dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)

optimizer_baseline = optim.AdamW(modelo_baseline.parameters(), lr=0.001, weight_decay=1e-4)
scheduler_baseline = optim.lr_scheduler.OneCycleLR(
    optimizer_baseline,
    max_lr=0.001,
    steps_per_epoch=len(baseline_loader),
    epochs=40
)

print(f"Treinando baseline com {len(X_baseline):,} amostras rotuladas...")
modelo_baseline.train()

tempo_inicio_baseline = time.time()
for epoch in range(40):
    epoch_inicio = time.time()
    epoch_loss = 0
    for images, labels in baseline_loader:
        images = images.to(DEVICE)
        labels = labels.long().to(DEVICE)
        optimizer_baseline.zero_grad()
        outputs = modelo_baseline(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_baseline.step()
        scheduler_baseline.step()
        epoch_loss += loss.item()

    tempo_epoch = time.time() - epoch_inicio
    if (epoch + 1) % 10 == 0:
        print(f"   Época {epoch+1}/40 - Loss: {epoch_loss/len(baseline_loader):.4f} - Tempo: {tempo_epoch:.1f}s")

tempo_total_baseline = time.time() - tempo_inicio_baseline
print(f"   Tempo total baseline: {tempo_total_baseline:.1f}s")

# ==============================================
# AVALIAÇÃO COMPARATIVA FINAL
# ==============================================

print("\n" + "=" * 70)
print("📊 AVALIAÇÃO COMPARATIVA FINAL — STL-10 (2 OBJETIVOS)")
print(f"   (Todos testados nas mesmas {len(X_test):,} amostras)")
print("=" * 70)

# Supervisionado
modelo_supervisionado.eval()
y_pred_supervised = modelo_supervisionado.predict_batch(X_test, batch_size=PREDICT_BATCH_SIZE)
supervised_acc = accuracy_score(y_test, y_pred_supervised)

# Semi-supervisionado
if auto_final and hasattr(auto_final, 'prever'):
    y_pred_semi = auto_final.prever(X_test)
    semi_acc = accuracy_score(y_test, y_pred_semi)
else:
    semi_acc = 0.0

# Baseline
modelo_baseline.eval()
y_pred_baseline = modelo_baseline.predict_batch(X_test, batch_size=PREDICT_BATCH_SIZE)
baseline_acc = accuracy_score(y_test, y_pred_baseline)

if auto_final and auto_final.amostras_por_iteracao:
    total_adicionado = auto_final.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
    uso_semi = total_adicionado / len(X_unlabeled_pool) * 100
    iteracoes_realizadas = len(auto_final.historico)
else:
    uso_semi = 0
    iteracoes_realizadas = 0

flops_supervisionado = modelo_supervisionado.calcular_flops()
flops_semi = modelo_final_test.calcular_flops() if 'modelo_final_test' in locals() else flops_supervisionado
flops_baseline = modelo_baseline.calcular_flops()

print(f"\n🎯 COMPARAÇÃO DETALHADA:")
print("-" * 130)
print(f"{'MÉTODO':<35} {'AMOSTRAS':<12} {'ACURÁCIA':<10} {'USO AMOSTRAS':<15} {'ITERAÇÕES':<12} {'TEMPO (s)':<12} {'FLOPs (M)':<10}")
print("-" * 130)
print(f"{'1. SUPERVISIONADO COMPLETO':<35} {len(X_supervised):<12,} {supervised_acc:<10.4f} {'N/A':<15} {'N/A':<12} {tempo_total_supervisionado:<12.1f} {flops_supervisionado/1e6:<10.1f}")
print(f"{'2. SEMI-SUPERVISIONADO (2 Obj)':<35} {semi_final_samples:<12,} {semi_acc:<10.4f} {uso_semi:<14.1f}% {iteracoes_realizadas:<12} {tempo_total_semi:<12.1f} {flops_semi/1e6:<10.1f}")
print(f"{'3. BASELINE':<35} {len(X_baseline):<12,} {baseline_acc:<10.4f} {'N/A':<15} {'N/A':<12} {tempo_total_baseline:<12.1f} {flops_baseline/1e6:<10.1f}")

print(f"\n📈 ANÁLISE:")
if baseline_acc > 0:
    print(f"   • Melhoria sobre baseline: {((semi_acc - baseline_acc) / baseline_acc * 100):+.1f}%")
if supervised_acc > 0:
    print(f"   • Gap para supervisionado: {((supervised_acc - semi_acc) / supervised_acc * 100):.1f}%")
print(f"   • Uso de amostras não-rotuladas: {uso_semi:.1f}%")

# ==============================================
# SALVAR RESULTADOS
# ==============================================

print("\n" + "=" * 80)
print("💾 SALVANDO RESULTADOS")
print("=" * 80)

with open(f'study_{study_name}.pkl', 'wb') as f:
    pickle.dump(study_2obj, f)
print(f"✅ Estudo salvo em: study_{study_name}.pkl")

try:
    df_trials = study_2obj.trials_dataframe()
    if not df_trials.empty:
        csv_filename = f'trials_{study_name}.csv'
        df_trials.to_csv(csv_filename, index=False, encoding='utf-8')
        print(f"✅ Trials exportados: {csv_filename} ({len(df_trials)} trials)")
except Exception as e:
    print(f"⚠️  Erro ao exportar CSV: {e}")

with open(f'resumo_{study_name}.txt', 'w', encoding='utf-8') as f:
    f.write(f"RESUMO DO ESTUDO: {study_name}\n")
    f.write("=" * 50 + "\n")
    f.write(f"Dataset: STL-10 (96×96 RGB, 10 classes)\n")
    f.write(f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
    f.write(f"Trials executados: {len(trials)}\n")
    f.write(f"Trials válidos: {len(trials_validos)}\n")
    f.write(f"Objetivos: Acurácia e Uso de Amostras\n")
    f.write(f"Iterações: fixas em {MAX_ITER} com early stopping\n")
    f.write(f"Configuração: {N_LABELED} rotuladas + {len(X_unlabeled_pool):,} não-rotuladas\n\n")
    if trials_validos:
        acuracias_res = [1 - t.values[0] for t in trials_validos]
        usos_res = [1 - t.values[1] for t in trials_validos]
        f.write(f"Acurácia média: {np.mean(acuracias_res):.4f}\n")
        f.write(f"Melhor acurácia: {np.max(acuracias_res):.4f}\n")
        f.write(f"Uso médio: {np.mean(usos_res)*100:.1f}%\n")

print(f"\n📁 ARQUIVOS GERADOS:")
print(f"   • optuna_studies_stl10_v4.db")
print(f"   • study_{study_name}.pkl")
print(f"   • trials_{study_name}.csv")
print(f"   • resumo_{study_name}.txt")

print("\n💡 Para dashboard: optuna-dashboard sqlite:///optuna_studies_stl10_v4.db")

print("\n" + "=" * 80)
print("✅ OTIMIZAÇÃO 2-OBJETIVOS STL-10 CONCLUÍDA COM SUCESSO!")
print("=" * 80)
