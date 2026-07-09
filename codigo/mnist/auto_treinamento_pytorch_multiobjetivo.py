import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import optuna
import seaborn as sns
import os
from datetime import datetime
import pandas as pd
from sklearn.cluster import KMeans
import time
import sqlite3
import pickle
import copy

# ==============================================
# IMPORTAÇÕES DO PYTORCH
# ==============================================

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    print("✅ PyTorch importado com sucesso")
    print(f"   PyTorch version: {torch.__version__}")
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
    # Quanto menor o desvio padrão, mais estável
    # Normalizar para 0-1 (assumindo que std max possível é 0.5)
    std_val = np.std(acuracias)
    return max(0, 1 - (std_val / 0.25))  # 0.25 é um limite razoável

def calcular_estabilidade_monotonia(acuracias):
    """Calcula estabilidade baseada em monotonicidade (quanto mais melhorias, melhor)"""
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
    
    # 1. Estabilidade da acurácia (40%)
    estab_acuracia = calcular_estabilidade_variacao(acuracias) * 0.4
    
    # 2. Monotonicidade (30%)
    estab_monotonia = calcular_estabilidade_monotonia(acuracias) * 0.3
    
    # 3. Estabilidade da confiança (30%)
    if confiancas_por_iteracao and len(confiancas_por_iteracao) > 1:
        medias_confianca = [np.mean(conf) if len(conf) > 0 else 0 for conf in confiancas_por_iteracao]
        estab_confianca = calcular_estabilidade_variacao(medias_confianca) * 0.3
    else:
        estab_confianca = 0
    
    return estab_acuracia + estab_monotonia + estab_confianca

# ==============================================
# CONFIGURAÇÃO REVISADA PARA COMPARAÇÃO JUSTA
# ==============================================

print("=" * 80)
print("🔬 PESQUISA REVISADA: OTIMIZAÇÃO COM MÉTRICAS INTERMEDIÁRIAS")
print("=" * 80)
print(f"Início: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")

# Configurações otimizadas para 70,000 amostras totais
N_LABELED = 130             # Rotuladas iniciais para semi-supervisionado
TEST_SAMPLES = 20000        # Teste fixo para todos
VAL_OPTUNA_SAMPLES = 500    # Validação estável e exclusiva para avaliação do Optuna

N_SUCCESSFUL_TRIALS = 200    # Trials de sucesso alvo (com treinamento real)
MAX_TOTAL_TRIALS = 400       # Limite de segurança (evita loop infinito)
MAX_ITER = 30               # Iterações máximas de auto-treinamento (fixo; early stopping por estagnação)
PREDICT_BATCH_SIZE = 256    # Batch para previsão

print(f"\n🎯 CONFIGURAÇÃO PARA COMPARAÇÃO JUSTA (MNIST: 70,000 imagens):")
print(f"   • Rotuladas iniciais (semi-supervisionado): {N_LABELED}")
print(f"   • Pool não-rotulado: todas as amostras restantes (~49.370)")
print(f"   • Teste (todos os métodos): {TEST_SAMPLES}")
print(f"   • Validação Optuna (estável): {VAL_OPTUNA_SAMPLES}")
print(f"   • Trials de sucesso alvo: {N_SUCCESSFUL_TRIALS} (máx total: {MAX_TOTAL_TRIALS})")
print(f"   • Otimização: 2-OBJETIVOS (Acurácia vs Uso de Amostras)")
print(f"   • Iterações: FIXO em {MAX_ITER} com early stopping por estagnação")

# Configurar device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Dispositivo: {DEVICE}")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

# ==============================================
# ARQUITETURA CNN VARIÁVEL (COM HIPERPARÂMETROS)
# ==============================================

class MNIST_CNN_Variavel(nn.Module):
    """CNN variável para MNIST - arquitetura definida por hiperparâmetros"""
    
    def __init__(self, n_filters1=32, n_filters2=64, n_fc1=256, n_fc2=128, dropout_conv=0.25, dropout_fc=0.3):
        super().__init__()
        
        # Arquitetura variável - definida por hiperparâmetros
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, n_filters1, kernel_size=3, padding=1),  # Camada 1: n_filters1 filtros
            nn.BatchNorm2d(n_filters1),
            nn.ReLU(),
            nn.Conv2d(n_filters1, n_filters1, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_conv),
            
            nn.Conv2d(n_filters1, n_filters2, kernel_size=3, padding=1),  # Camada 2: n_filters2 filtros
            nn.BatchNorm2d(n_filters2),
            nn.ReLU(),
            nn.Conv2d(n_filters2, n_filters2, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_conv)
        )
        
        self.fc_block = nn.Sequential(
            nn.Linear(n_filters2 * 7 * 7, n_fc1),  # FC1: n_fc1 unidades
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(n_fc1, n_fc2),               # FC2: n_fc2 unidades  
            nn.ReLU(),
            nn.Dropout(dropout_fc * 0.5),
            nn.Linear(n_fc2, 10)                   # Saída: 10 classes
        )
        
        self.n_filters1 = n_filters1
        self.n_filters2 = n_filters2
        self.n_fc1 = n_fc1
        self.n_fc2 = n_fc2
        
    def forward(self, x):
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        x = self.fc_block(x)
        return x
    
    def predict_proba_batch(self, X, batch_size=PREDICT_BATCH_SIZE):
        """Previsão em batches"""
        self.eval()
        
        if X.ndim == 2:
            X = X.reshape(-1, 1, 28, 28)
        elif X.ndim == 3:
            X = X.reshape(-1, 1, 28, 28)
        
        n_samples = X.shape[0]
        all_probs = []
        
        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                batch_end = min(i + batch_size, n_samples)
                X_batch = X[i:batch_end]
                
                X_tensor = torch.FloatTensor(X_batch).to(DEVICE)
                outputs = self(X_tensor)
                probabilities = F.softmax(outputs, dim=1)
                all_probs.append(probabilities.cpu().numpy())
                
                del X_tensor, outputs, probabilities
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        return np.vstack(all_probs)
    
    def predict_batch(self, X, batch_size=PREDICT_BATCH_SIZE):
        probas = self.predict_proba_batch(X, batch_size)
        return np.argmax(probas, axis=1)
    
    def calcular_flops(self):
        """Calcula estimativa de FLOPs para uma única imagem 28x28"""
        # Fórmula simplificada para FLOPs
        # Conv: 2 * kernel_h * kernel_w * in_channels * out_channels * output_h * output_w
        # FC: 2 * input_features * output_features
        
        flops = 0
        
        # Primeira conv (3x3, 1 -> n_filters1)
        flops += 2 * 3 * 3 * 1 * self.n_filters1 * 28 * 28
        
        # Segunda conv (3x3, n_filters1 -> n_filters1)
        flops += 2 * 3 * 3 * self.n_filters1 * self.n_filters1 * 28 * 28
        
        # Terceira conv (3x3, n_filters1 -> n_filters2) - após pooling (14x14)
        flops += 2 * 3 * 3 * self.n_filters1 * self.n_filters2 * 14 * 14
        
        # Quarta conv (3x3, n_filters2 -> n_filters2)
        flops += 2 * 3 * 3 * self.n_filters2 * self.n_filters2 * 14 * 14
        
        # FC1
        flops += 2 * (self.n_filters2 * 7 * 7) * self.n_fc1
        
        # FC2
        flops += 2 * self.n_fc1 * self.n_fc2
        
        # FC3 (output)
        flops += 2 * self.n_fc2 * 10
        
        return flops

# ==============================================
# CLASSE DE AUTO-TREINAMENTO COM ARQUITETURA VARIÁVEL
# ==============================================

class AutoTreinamentoArquiteturaVariavel:
    """Auto-treinamento com CNN de arquitetura variável"""
    
    def __init__(self, n_filters1=32, n_filters2=64, n_fc1=256, n_fc2=128,
                 dropout_conv=0.25, dropout_fc=0.3,
                 strategy='fixed_threshold', strategy_params=None, 
                 max_iter=10, n_epochs=15, batch_size=64, 
                 lr=0.001, weight_decay=1e-4, optimizer_type='adamw'):
        
        self.n_filters1 = n_filters1
        self.n_filters2 = n_filters2
        self.n_fc1 = n_fc1
        self.n_fc2 = n_fc2
        self.dropout_conv = dropout_conv
        self.dropout_fc = dropout_fc
        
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
        
        # Coleta de métricas intermediárias
        self.confiancas_por_iteracao = []
        self.taxas_selecao_por_iteracao = []
        self.convergencia_detalhada = []
    
    def _train_model(self, X_train, y_train):
        """Treina o modelo variável com os dados fornecidos"""
        if X_train.ndim == 2:
            X_train_reshaped = X_train.reshape(-1, 1, 28, 28)
        else:
            X_train_reshaped = X_train
        
        # Criar modelo com arquitetura definida por hiperparâmetros
        modelo = MNIST_CNN_Variavel(
            n_filters1=self.n_filters1,
            n_filters2=self.n_filters2,
            n_fc1=self.n_fc1,
            n_fc2=self.n_fc2,
            dropout_conv=self.dropout_conv,
            dropout_fc=self.dropout_fc
        ).to(DEVICE)
        
        criterion = nn.CrossEntropyLoss()
        
        # Escolher otimizador
        if self.optimizer_type == 'adamw':
            optimizer = optim.AdamW(modelo.parameters(), lr=self.lr, 
                                  weight_decay=self.weight_decay)
        else:  # adam
            optimizer = optim.Adam(modelo.parameters(), lr=self.lr, 
                                 weight_decay=self.weight_decay)
        
        X_train_tensor = torch.FloatTensor(X_train_reshaped).to(DEVICE)
        y_train_tensor = torch.LongTensor(y_train).to(DEVICE)
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, 
                                 batch_size=min(self.batch_size, len(X_train)), 
                                 shuffle=True, drop_last=False)
        
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=self.lr,
            steps_per_epoch=len(train_loader),
            epochs=self.n_epochs
        )
        
        modelo.train()
        for epoch in range(self.n_epochs):
            epoch_loss = 0.0
            batches_processed = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = modelo(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()
                batches_processed += 1
        
        return modelo
    
    def _select_samples(self, confianca, predicoes, iteracao):
        """Seleção com threshold fixo (agora definido diretamente como hiperparâmetro)"""
        if self.strategy == 'fixed_threshold':
            # O threshold fixo já deve ter sido definido diretamente como hiperparâmetro
            if self.threshold_fixo is None:
                # Se não foi definido, usar valor padrão do strategy_params
                self.threshold_fixo = self.strategy_params.get('threshold_fixo', 0.7)
                print(f"      🎲 Threshold fixo definido: {self.threshold_fixo:.3f}")
            
            threshold = self.threshold_fixo
            
            mask = confianca >= threshold
            
            print(f"      Confiança: min={confianca.min():.3f}, "
                  f"mediana={np.median(confianca):.3f}, "
                  f"max={confianca.max():.3f}")
            print(f"      Threshold fixo: {threshold:.3f}")
            print(f"      Amostras acima do threshold: {np.sum(mask)}/{len(confianca)}")
            
            return mask, threshold
        else:
            threshold = 0.95
            mask = confianca >= threshold
            return mask, threshold
    
    def treinar(self, X_rotulado, y_rotulado, X_nao_rotulado, X_val, y_val, trial_number=None):
        """Processo de auto-treinamento com coleta de métricas"""
        # Setup de checkpoint
        checkpoint_path = None
        if trial_number is not None:
            os.makedirs('checkpoints', exist_ok=True)
            checkpoint_path = f'checkpoints/trial_{trial_number}.pkl'

        # Inicializar estado
        X_treino = X_rotulado.copy()
        y_treino = y_rotulado.copy()
        X_pool = X_nao_rotulado.copy()
        start_iter = 0

        # Retomar de checkpoint se existir
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"   ♻️  Retomando checkpoint: trial_{trial_number}.pkl")
            with open(checkpoint_path, 'rb') as f:
                ckpt = pickle.load(f)
            start_iter = ckpt['iter_completed']
            X_treino = ckpt['X_treino']
            y_treino = ckpt['y_treino']
            X_pool = ckpt['X_pool']
            self.historico = ckpt['historico']
            self.amostras_por_iteracao = ckpt['amostras_por_iteracao']
            self.convergencia_detalhada = ckpt['convergencia_detalhada']
            self.confiancas_por_iteracao = ckpt['confiancas_por_iteracao']
            self.taxas_selecao_por_iteracao = ckpt['taxas_selecao_por_iteracao']
            print(f"   ✅ Retomando da iteração {start_iter + 1}, {len(X_treino):,} amostras já rotuladas")

        # Rastrear melhor modelo por acurácia de validação
        # Quando retomando de checkpoint, inicializa pelo histórico já disponível
        # (pesos das iterações anteriores não são recuperáveis do checkpoint)
        melhor_acuracia_val = max([h['acuracia'] for h in self.historico]) if self.historico else -1.0
        self.melhor_modelo = None

        print(f"\n🔄 INICIANDO AUTO-TREINAMENTO COM ARQUITETURA VARIÁVEL")
        print(f"   Arquitetura: Conv[{self.n_filters1},{self.n_filters2}], FC[{self.n_fc1},{self.n_fc2}]")
        print(f"   Amostras iniciais: {len(X_rotulado):,} rotuladas")
        print(f"   Amostras não-rotuladas disponíveis: {len(X_nao_rotulado):,}")
        print(f"   Máximo de iterações: {self.max_iter}")
        print("-" * 60)
        
        # Inicializar threshold fixo
        if self.threshold_fixo is None:
            self.threshold_fixo = self.strategy_params.get('threshold_fixo', 0.7)
            print(f"   🎲 Threshold fixo definido: {self.threshold_fixo:.3f}")
        
        tempo_inicio_total = time.time()
        
        for i in range(start_iter, self.max_iter):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            tempo_inicio_iteracao = time.time()
            
            # Treinar modelo
            modelo = self._train_model(X_treino, y_treino)
            
            # Prever no pool não-rotulado
            print(f"   🔍 Prevendo em {len(X_pool):,} amostras não-rotuladas...")
            probabilidades = modelo.predict_proba_batch(X_pool, batch_size=PREDICT_BATCH_SIZE)
            confianca = np.max(probabilidades, axis=1)
            predicoes = np.argmax(probabilidades, axis=1)
            
            # Armazenar confianças para métricas de estabilidade
            self.confiancas_por_iteracao.append(confianca)
            
            # Selecionar amostras confiantes
            mask, threshold_usado = self._select_samples(confianca, predicoes, i)
            n_novas_amostras = np.sum(mask)
            
            # Calcular taxa de seleção
            taxa_selecao = n_novas_amostras / len(confianca) if len(confianca) > 0 else 0
            self.taxas_selecao_por_iteracao.append(taxa_selecao)
            
            # Adicionar ao treino
            if n_novas_amostras > 0:
                X_treino = np.vstack([X_treino, X_pool[mask]])
                y_treino = np.concatenate([y_treino, predicoes[mask]])
                X_pool = X_pool[~mask]
            
            # Avaliar na validação
            y_pred_val = modelo.predict_batch(X_val, batch_size=PREDICT_BATCH_SIZE)
            acuracia = accuracy_score(y_val, y_pred_val)

            # Salvar cópia do modelo se for o melhor até agora
            if acuracia > melhor_acuracia_val:
                melhor_acuracia_val = acuracia
                self.melhor_modelo = copy.deepcopy(modelo)

            tempo_iteracao = time.time() - tempo_inicio_iteracao
            
            # Armazenar detalhes da convergência
            detalhes_iteracao = {
                'iteracao': i + 1,
                'acuracia': acuracia,
                'confianca_media': np.mean(confianca) if len(confianca) > 0 else 0,
                'confianca_std': np.std(confianca) if len(confianca) > 0 else 0,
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
                'confianca_media': np.mean(confianca[mask]) if n_novas_amostras > 0 else 0,
                'amostras_restantes': len(X_pool),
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

            # Salvar checkpoint ao final de cada iteração
            if checkpoint_path:
                with open(checkpoint_path, 'wb') as f:
                    pickle.dump({
                        'iter_completed': i + 1,
                        'X_treino': X_treino,
                        'y_treino': y_treino,
                        'X_pool': X_pool,
                        'historico': self.historico,
                        'amostras_por_iteracao': self.amostras_por_iteracao,
                        'convergencia_detalhada': self.convergencia_detalhada,
                        'confiancas_por_iteracao': self.confiancas_por_iteracao,
                        'taxas_selecao_por_iteracao': self.taxas_selecao_por_iteracao,
                    }, f)

            if len(X_pool) == 0 or n_novas_amostras == 0:
                print(f"   → Condição de parada atingida")
                break
            
            self.modelo_atual = modelo
            del modelo
        
        # Deletar checkpoint ao concluir com sucesso
        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        self.tempo_total_treinamento = time.time() - tempo_inicio_total

        # modelo_final = melhor modelo por acurácia de validação (não o último)
        # Garante que o modelo usado em teste corresponde ao melhor_acuracia do Optuna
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
            # 1. Métricas de convergência
            'acuracia_inicial': acuracias[0] if acuracias else 0,
            'acuracia_final': acuracias[-1] if acuracias else 0,
            'melhoria_absoluta': acuracias[-1] - acuracias[0] if len(acuracias) > 1 else 0,
            'taxa_convergencia': (acuracias[-1] - acuracias[0]) / len(acuracias) if len(acuracias) > 1 else 0,
            
            # 2. Métricas de estabilidade
            'estabilidade_variacao': calcular_estabilidade_variacao(acuracias),
            'estabilidade_monotonia': calcular_estabilidade_monotonia(acuracias),
            'estabilidade_composta': calcular_estabilidade_composta(acuracias, self.confiancas_por_iteracao),
            
            # 3. Métricas de eficiência do processo
            'taxa_selecao_media': np.mean(taxas_selecao) if taxas_selecao else 0,
            'taxa_selecao_std': np.std(taxas_selecao) if len(taxas_selecao) > 1 else 0,
            'confianca_media_geral': np.mean(confiancas_medias) if confiancas_medias else 0,
            
            # 4. Métricas de uso de dados
            'total_amostras_adicionadas': sum([d['amostras_adicionadas'] for d in self.convergencia_detalhada]),
        }
        
        return metricas
    
    def prever(self, X):
        if self.modelo_final is None:
            raise ValueError("Modelo não treinado")
        return self.modelo_final.predict_batch(X, batch_size=PREDICT_BATCH_SIZE)

# ==============================================
# CARREGAR E PREPARAR DADOS COM DIVISÃO INTELIGENTE
# ==============================================

print("\n📊 CARREGANDO E PREPARANDO DADOS MNIST (70,000 imagens)...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
X, y = mnist.data.astype(np.float32), mnist.target.astype(int)

X = X / 255.0
X_images = X.reshape(-1, 28, 28)

print(f"\n📈 Dataset completo: {len(X_images):,} imagens")

print("\n🎯 DIVISÃO ESTRATÉGICA DOS 70,000 DADOS:")

# Separar teste (20,000) - FIXO PARA TODOS
X_temp, X_test, y_temp, y_test = train_test_split(
    X_images, y, 
    test_size=TEST_SAMPLES, 
    random_state=42, 
    stratify=y
)

# Separar validação exclusiva do Optuna (500) — pequena, estável e fixada
X_rest, X_val, y_rest, y_val = train_test_split(
    X_temp, y_temp,
    test_size=VAL_OPTUNA_SAMPLES,
    random_state=42,
    stratify=y_temp
)

print(f"   ✅ Teste: {len(X_test):,} imagens (todos os métodos)")
print(f"   ✅ Validação Optuna (estável): {len(X_val):,} imagens")

# Do restante (~49,500), separar 130 rotuladas iniciais para o semi-supervisionado
X_unlabeled, X_labeled, y_unlabeled, y_labeled = train_test_split(
    X_rest, y_rest,
    test_size=N_LABELED,
    random_state=42,
    stratify=y_rest
)

# Pool não-rotulado: ~49,370 amostras (todas as restantes)
# Supervisionado completo usa os mesmos dados com rótulos verdadeiros disponíveis
X_supervised = X_unlabeled.copy()
y_supervised = y_unlabeled.copy()

# Baseline: apenas as 130 amostras rotuladas iniciais (limite inferior)
X_baseline = X_labeled.copy()
y_baseline = y_labeled.copy()

print(f"\n✅ DISTRIBUIÇÃO FINAL DOS DADOS:")
print(f"   • Supervisionado completo: {len(X_supervised):,} imagens rotuladas")
print(f"   • Semi-supervisionado:")
print(f"     - Rotuladas iniciais: {len(X_labeled):,} imagens")
print(f"     - Não-rotuladas disponíveis: {len(X_unlabeled):,} imagens")
print(f"   • Baseline ({N_LABELED} amostras rotuladas): {len(X_baseline):,} imagens")
print(f"   • Validação Optuna (fixada): {len(X_val):,} imagens")
print(f"   • Teste (FIXO para todos): {len(X_test):,} imagens")

# Achatar para 784 features
X_labeled_flat = X_labeled.reshape(-1, 784)
X_unlabeled_flat = X_unlabeled.reshape(-1, 784)
X_val_flat = X_val.reshape(-1, 784)
X_test_flat = X_test.reshape(-1, 784)
X_supervised_flat = X_supervised.reshape(-1, 784)
X_baseline_flat = X_baseline.reshape(-1, 784)

# ==============================================
# FUNÇÃO PARA INICIAR DASHBOARD DO OPTUNA
# ==============================================

def iniciar_dashboard_optuna():
    """Inicia o dashboard do Optuna para visualização interativa"""
    print("\n" + "=" * 80)
    print("🌐 DASHBOARD INTERATIVO DO OPTUNA")
    print("=" * 80)
    
    print(f"\n📊 Dashboard disponível em: http://127.0.0.1:8080/")
    print(f"   • Database: optuna_studies.db")
    print(f"\n📈 VISUALIZAÇÕES DISPONÍVEIS:")
    print(f"   1. 📈 Gráfico de Pareto - Acurácia vs Uso de Amostras")
    print(f"   2. 📊 Contorno (Contour Plot) - relação entre parâmetros e objetivos")
    print(f"   3. 📉 Slice Plot - análise de hiperparâmetros individuais")
    print(f"   4. 🎯 Parallel Coordinate Plot - visualização multidimensional")
    print(f"   5. 📋 Tabela de Trials - com todos os detalhes")
    print(f"   6. 🔍 Importância de Parâmetros - quais mais influenciam")
    
    print(f"\n⚙️  COMANDO PARA INICIAR MANUALMENTE:")
    print(f"   $ optuna-dashboard sqlite:///optuna_studies.db")
    
    print(f"\n⏳ Iniciando servidor...")
    print("   Pressione Ctrl+C para encerrar o dashboard.")
    print("-" * 80)
    
    try:
        import subprocess
        import webbrowser
        import time
        import threading
        
        def abrir_navegador():
            time.sleep(3)
            webbrowser.open("http://127.0.0.1:8080")
        
        # Iniciar thread para abrir navegador
        browser_thread = threading.Thread(target=abrir_navegador)
        browser_thread.daemon = True
        browser_thread.start()
        
        # Iniciar servidor do dashboard
        subprocess.run([
            "optuna-dashboard", 
            "sqlite:///optuna_studies.db",
            "--port", "8080",
            "--host", "0.0.0.0"
        ])
        
    except KeyboardInterrupt:
        print("\n🔴 Dashboard encerrado pelo usuário.")
    except FileNotFoundError:
        print("\n⚠️  Optuna-dashboard não encontrado. Instale com:")
        print("   pip install optuna-dashboard")
        print("\n   Ou execute manualmente:")
        print("   $ optuna-dashboard sqlite:///optuna_studies.db")
    except Exception as e:
        print(f"\n⚠️  Erro ao iniciar dashboard: {e}")
        print("\n   Execute manualmente:")
        print("   $ optuna-dashboard sqlite:///optuna_studies.db")

# ==============================================
# OTIMIZAÇÃO 2-OBJETIVOS COM ARQUITETURA VARIÁVEL
# ==============================================

def objetivo_2objetivos_arquitetura_variavel(trial):
    """Função objetivo com 2 objetivos: Acurácia e Uso de Amostras"""
    
    # ========== HIPERPARÂMETROS DA ARQUITETURA ==========
    n_filters1 = trial.suggest_categorical('n_filters1', [16, 32, 64])
    n_filters2 = trial.suggest_categorical('n_filters2', [32, 64, 128])
    n_fc1 = trial.suggest_categorical('n_fc1', [128, 256, 512])
    n_fc2 = trial.suggest_categorical('n_fc2', [64, 128, 256])
    dropout_conv = trial.suggest_float('dropout_conv', 0.1, 0.5)
    dropout_fc = trial.suggest_float('dropout_fc', 0.1, 0.5)
    
    # ========== HIPERPARÂMETROS DE TREINAMENTO ==========
    lr = trial.suggest_float('lr', 0.0001, 0.01, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True)
    optimizer_type = trial.suggest_categorical('optimizer', ['adam', 'adamw'])
    
    # ========== HIPERPARÂMETRO DE THRESHOLD FIXO DIRETO ==========
    threshold_fixo = trial.suggest_float('threshold_fixo', 0.5, 0.98)
    
    strategy_params = {
        'threshold_fixo': threshold_fixo
    }
    
    # ========== HIPERPARÂMETROS DE TREINAMENTO ==========
    BATCH_SIZE = trial.suggest_categorical('batch_size', [64, 128, 256])
    N_EPOCHS = trial.suggest_int('n_epochs', 5, 20)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Criar instância do auto-treinamento com arquitetura variável
    auto_treinamento = AutoTreinamentoArquiteturaVariavel(
        n_filters1=n_filters1,
        n_filters2=n_filters2,
        n_fc1=n_fc1,
        n_fc2=n_fc2,
        dropout_conv=dropout_conv,
        dropout_fc=dropout_fc,
        strategy='fixed_threshold',
        strategy_params=strategy_params,
        max_iter=MAX_ITER,  # Fixo em 30 com early stopping por estagnação
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE,
        lr=lr,
        weight_decay=weight_decay,
        optimizer_type=optimizer_type
    )
    
    # Definir threshold fixo diretamente
    auto_treinamento.threshold_fixo = threshold_fixo
    
    try:
        # Usar pool completo (~49.370 amostras) para consistência com o modelo final
        X_unlabeled_subset = X_unlabeled_flat
        
        auto_treinamento.treinar(
            X_labeled_flat, y_labeled,
            X_unlabeled_subset,
            X_val_flat, y_val,
            trial_number=trial.number
        )
        
        if auto_treinamento.historico and len(auto_treinamento.historico) > 1:
            # ========== CALCULAR MÉTRICAS ==========
            metricas = auto_treinamento.calcular_metricas_intermediarias()
            
            # 1. ACURÁCIA FINAL (MAXIMIZAR)
            melhor_acuracia = max([h['acuracia'] for h in auto_treinamento.historico])
            
            # 2. USO DE AMOSTRAS (MAXIMIZAR) - proporção de amostras não-rotuladas utilizadas
            if auto_treinamento.amostras_por_iteracao:
                total_adicionado = auto_treinamento.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
                eficiencia_dados = total_adicionado / len(X_unlabeled_subset)  # 0 a 1
            else:
                eficiencia_dados = 0
            
            # ========== FILTRAR TRIALS RUINS ==========
            if auto_treinamento.tempo_total_treinamento < 2.0:
                print(f"    ⚠️  Trial {trial.number}: Tempo muito baixo ({auto_treinamento.tempo_total_treinamento:.1f}s). Descartando trial.")
                return (1.0, 1.0)  # Valores altos para descartar
            
            if melhor_acuracia < 0.5:
                print(f"    ⚠️  Trial {trial.number}: Acurácia muito baixa ({melhor_acuracia:.4f}). Descartando trial.")
                return (1.0, 1.0)
            
            # ========== ARMAZENAR MÉTRICAS PARA ANÁLISE ==========
            trial.set_user_attr('melhor_acuracia', melhor_acuracia)
            trial.set_user_attr('eficiencia_dados', eficiencia_dados)
            trial.set_user_attr('tempo_total', auto_treinamento.tempo_total_treinamento)
            trial.set_user_attr('batch_size', BATCH_SIZE)
            trial.set_user_attr('n_epochs', N_EPOCHS)
            trial.set_user_attr('n_filters1', n_filters1)
            trial.set_user_attr('n_filters2', n_filters2)
            trial.set_user_attr('n_fc1', n_fc1)
            trial.set_user_attr('n_fc2', n_fc2)
            trial.set_user_attr('threshold_fixo', threshold_fixo)

            # Adicionar metadados para dashboard
            trial.set_user_attr('acuracia_display', f"{melhor_acuracia:.4f}")
            trial.set_user_attr('uso_amostras_display', f"{eficiencia_dados*100:.1f}%")
            trial.set_user_attr('tempo_display', f"{auto_treinamento.tempo_total_treinamento:.1f}s")
            trial.set_user_attr('arquitetura_display', f"Conv[{n_filters1},{n_filters2}], FC[{n_fc1},{n_fc2}]")
            trial.set_user_attr('iteracoes_display', f"{len(auto_treinamento.historico)}")

            # ========== DEBUG ==========
            print(f"    ✅ Trial {trial.number}: A={melhor_acuracia:.4f}, U={eficiencia_dados:.3f}, "
                  f"T={auto_treinamento.tempo_total_treinamento:.1f}s, "
                  f"Iters={len(auto_treinamento.historico)}/{MAX_ITER}, "
                  f"Arch=[{n_filters1},{n_filters2},{n_fc1},{n_fc2}]")
            
            # ========== RETORNAR 2 OBJETIVOS ==========
            # Minimizamos (1 - acurácia) e (1 - eficiencia_dados)
            # Para maximizar acurácia e uso de amostras
            return (1 - melhor_acuracia, 1 - eficiencia_dados)
        
        # Se falhou ou teve apenas 1 iteração
        print(f"    ❌ Trial {trial.number}: Sem histórico suficiente. Descartando trial.")
        return (1.0, 1.0)
    
    except Exception as e:
        print(f"   ❌ Erro no trial {trial.number}: {str(e)[:100]}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (1.0, 1.0)

# ==============================================
# EXECUTAR OTIMIZAÇÃO 2-OBJETIVOS COM SQLITE
# ==============================================

print(f"\n🔬 EXECUTANDO ATÉ {N_SUCCESSFUL_TRIALS} TRIALS BEM-SUCEDIDOS COM OTIMIZAÇÃO 2-OBJETIVOS")
print("   Objetivos: 1) Maximizar Acurácia, 2) Maximizar Uso de Amostras (100% das não-rotuladas)")
print(f"   Iterações: fixas em {MAX_ITER} com early stopping por estagnação")
print("=" * 80)

# Criar nome único para o estudo
study_name = 'mnist_2obj_arquitetura_variavel_20260319_1111'
storage_name = f"sqlite:///optuna_studies.db"  # Banco de dados SQLite

print(f"📁 Armazenando estudos em: {storage_name}")

# Criar estudo multi-objetivo COM 2 OBJETIVOS e SQLite
study_2obj = optuna.create_study(
    directions=["minimize", "minimize"],  # DOIS objetivos
    study_name=study_name,
    sampler=optuna.samplers.NSGAIISampler(
        population_size=25,
        seed=42
    ),
    storage=storage_name,  # Usar SQLite para persistência
    load_if_exists=True    # Carregar estudo existente se houver
) 

# Adicionar metadados ao estudo para dashboard
study_2obj.set_user_attr("dataset", "MNIST")
study_2obj.set_user_attr("model", "CNN_Variavel")
study_2obj.set_user_attr("n_labeled", N_LABELED)
study_2obj.set_user_attr("n_unlabeled", len(X_unlabeled_flat))
study_2obj.set_user_attr("objectives", "1. Acurácia, 2. Uso de Amostras")
study_2obj.set_user_attr("optimizer", "NSGA-II")
study_2obj.set_user_attr("max_iter", f"{MAX_ITER} (fixo, early stopping por estagnação)")
study_2obj.set_user_attr("n_successful_trials_target", N_SUCCESSFUL_TRIALS)

# Callback para monitoramento
def callback_2obj(study, trial):
    if trial.number % 1 == 0 and trial.values and len(trial.values) == 2:
        acuracia = 1 - trial.values[0]
        uso_amostras = 1 - trial.values[1]
        tempo = trial.user_attrs.get('tempo_total', 0)
        # Adicionar metadados para dashboard
        trial.set_user_attr("acuracia_display", f"{acuracia:.4f}")
        trial.set_user_attr("uso_amostras_display", f"{uso_amostras*100:.1f}%")
        trial.set_user_attr("tempo_display", f"{tempo:.1f}s")

        print(f"  Trial {trial.number}: A={acuracia:.4f}, U={uso_amostras*100:.1f}%, T={tempo:.1f}s")

# Contar trials com treinamento real (user_attr 'melhor_acuracia' só é setado em trials bem-sucedidos)
def contar_trials_sucesso(study):
    return len([t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
                and 'melhor_acuracia' in t.user_attrs])

# Executar otimização até atingir N_SUCCESSFUL_TRIALS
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
    study_2obj.optimize(objetivo_2objetivos_arquitetura_variavel, n_trials=1, callbacks=[callback_2obj])
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"\n✅ OTIMIZAÇÃO 2-OBJETIVOS CONCLUÍDA")

# ==============================================
# ANÁLISE DOS RESULTADOS 2-OBJETIVOS
# ==============================================

print("\n" + "=" * 80)
print("📊 RESULTADOS DA OTIMIZAÇÃO 2-OBJETIVOS")
print("=" * 80)

# Obter todos os trials
trials = study_2obj.trials

# Filtrar trials válidos
trials_validos = []
trials_descartados = []

for t in trials:
    if t.values is not None and len(t.values) == 2:
        acuracia = 1 - t.values[0]
        uso_amostras = 1 - t.values[1]
        tempo = t.user_attrs.get('tempo_total', 0)
        
        # Critérios para trial válido
        if tempo >= 2.0 and acuracia >= 0.5 and all(v < 0.99 for v in t.values):
            trials_validos.append(t)
        else:
            trials_descartados.append(t)

print(f"\n📈 ESTATÍSTICAS DOS TRIALS:")
print(f"   • Trials totais executados: {len(trials)}")
print(f"   • Trials válidos: {len(trials_validos)}")
print(f"   • Trials descartados: {len(trials_descartados)}")

if len(trials_validos) > 0:
    # Converter para array numpy para análise
    objetivos_array = np.array([t.values for t in trials_validos])
    
    # Converter de "valores a minimizar" para "métricas desejadas"
    acuracias = 1 - objetivos_array[:, 0]
    uso_amostras_array = 1 - objetivos_array[:, 1]
    tempos = [t.user_attrs.get('tempo_total', 0) for t in trials_validos]

    print(f"\n📈 ESTATÍSTICAS DOS {len(trials_validos)} TRIALS VÁLIDOS:")
    print(f"   • Acurácia média: {np.mean(acuracias):.4f} ± {np.std(acuracias):.4f}")
    print(f"   • Uso de amostras médio: {np.mean(uso_amostras_array)*100:.1f}% ± {np.std(uso_amostras_array)*100:.1f}%")
    print(f"   • Tempo médio: {np.mean(tempos):.1f}s ± {np.std(tempos):.1f}s")
    print(f"   • Melhor acurácia: {np.max(acuracias):.4f}")
    print(f"   • Maior uso de amostras: {np.max(uso_amostras_array)*100:.1f}%")
    print(f"   • Menor tempo: {np.min(tempos):.1f}s")

    # Calcular relação entre objetivos
    correlacao = np.corrcoef(acuracias, uso_amostras_array)[0, 1]
    print(f"   • Correlação Acurácia-Uso: {correlacao:.3f}")
    
else:
    print("\n❌ Nenhum trial válido encontrado após filtragem.")
    print("   Todos os trials foram descartados por terem tempo < 2s ou acurácia < 0.5")

# ==============================================
# IDENTIFICAR FRONTEIRA DE PARETO (2 OBJETIVOS)
# ==============================================

print("\n" + "=" * 80)
print("🏆 FRONTEIRA DE PARETO - SOLUÇÕES ÓTIMAS (2 Objetivos)")
print("=" * 80)

# Obter trials da fronteira de Pareto
if len(trials_validos) > 0:
    study_temp = optuna.create_study(directions=["minimize", "minimize"])
    for trial_valido in trials_validos:
        study_temp.add_trial(trial_valido)
    
    pareto_trials = study_temp.best_trials
else:
    pareto_trials = []

print(f"\n🔍 Encontradas {len(pareto_trials)} soluções na fronteira de Pareto:")

for i, trial in enumerate(pareto_trials):
    if trial.values and len(trial.values) == 2:
        acuracia = 1 - trial.values[0]
        uso_amostras = 1 - trial.values[1]
        tempo = trial.user_attrs.get('tempo_total', 0)
        threshold = trial.params.get('threshold_fixo', 0)
        n_filters1 = trial.params.get('n_filters1', 0)
        n_filters2 = trial.params.get('n_filters2', 0)
        n_fc1 = trial.params.get('n_fc1', 0)
        n_fc2 = trial.params.get('n_fc2', 0)
        print(f"\n  Solução {i+1}:")
        print(f"    • Acurácia: {acuracia:.4f}")
        print(f"    • Uso de amostras: {uso_amostras*100:.1f}%")
        print(f"    • Tempo total: {tempo:.1f}s")
        print(f"    • Threshold fixo: {threshold:.3f}")
        print(f"    • Arquitetura: Conv[{n_filters1},{n_filters2}], FC[{n_fc1},{n_fc2}]")
        print(f"    • Outros parâmetros: lr={trial.params.get('lr', 0):.5f}, "
              f"batch={trial.params.get('batch_size', 0)}, "
              f"epochs={trial.params.get('n_epochs', 0)}")

# ==============================================
# SELEÇÃO DA MELHOR SOLUÇÃO PARETO
# ==============================================

print("\n" + "=" * 80)
print("🚀 SELEÇÃO DA MELHOR SOLUÇÃO PARETO")
print("=" * 80)

if len(pareto_trials) > 0:
    # Estratégia de seleção: equilíbrio entre acurácia e uso de amostras
    # Iterações são fixas (MAX_ITER=30), portanto não entram no critério de seleção
    pontuacoes = []
    for trial in pareto_trials:
        if trial.values and len(trial.values) == 2:
            acuracia = 1 - trial.values[0]
            uso_amostras = 1 - trial.values[1]

            # Pontuação composta: 70% acurácia + 30% uso de amostras
            pontuacao = (0.7 * acuracia) + (0.3 * uso_amostras)
            pontuacoes.append(pontuacao)
    
    if pontuacoes:
        melhor_idx = np.argmax(pontuacoes)
        melhor_trial_pareto = pareto_trials[melhor_idx]
        
        acuracia_melhor = 1 - melhor_trial_pareto.values[0]
        uso_amostras_melhor = 1 - melhor_trial_pareto.values[1]
        tempo_melhor = melhor_trial_pareto.user_attrs.get('tempo_total', 0)

        print(f"\n🎯 SOLUÇÃO SELECIONADA (melhor equilíbrio Acurácia-Uso de Amostras):")
        print(f"   • Acurácia: {acuracia_melhor:.4f}")
        print(f"   • Uso de amostras: {uso_amostras_melhor*100:.1f}%")
        print(f"   • Iterações máximas: {MAX_ITER} (fixo)")
        print(f"   • Tempo de treinamento: {tempo_melhor:.1f}s")
        print(f"   • Pontuação de equilíbrio: {pontuacoes[melhor_idx]:.3f}")
        
        print(f"\n⚙️  PARÂMETROS OTIMIZADOS:")
        for key, value in melhor_trial_pareto.params.items():
            print(f"   • {key}: {value}")
        
        # ==============================================
        # TREINAR MODELO FINAL COM MELHORES PARÂMETROS
        # ==============================================
        
        print("\n" + "=" * 70)
        print("🧪 TREINANDO MODELO FINAL COM PARÂMETROS OTIMIZADOS")
        print("=" * 70)
        
        # Extrair parâmetros do melhor trial Pareto
        n_filters1_melhor = melhor_trial_pareto.params.get('n_filters1', 32)
        n_filters2_melhor = melhor_trial_pareto.params.get('n_filters2', 64)
        n_fc1_melhor = melhor_trial_pareto.params.get('n_fc1', 256)
        n_fc2_melhor = melhor_trial_pareto.params.get('n_fc2', 128)
        dropout_conv_melhor = melhor_trial_pareto.params.get('dropout_conv', 0.25)
        dropout_fc_melhor = melhor_trial_pareto.params.get('dropout_fc', 0.3)
        
        lr_melhor = melhor_trial_pareto.params.get('lr', 0.001)
        weight_decay_melhor = melhor_trial_pareto.params.get('weight_decay', 1e-4)
        optimizer_type_melhor = melhor_trial_pareto.params.get('optimizer', 'adamw')
        batch_size_melhor = melhor_trial_pareto.params.get('batch_size', 128)
        n_epochs_melhor = melhor_trial_pareto.params.get('n_epochs', 15)
        threshold_fixo_melhor = melhor_trial_pareto.params.get('threshold_fixo', 0.7)

        estrategia_params = {
            'threshold_fixo': threshold_fixo_melhor
        }
        
        auto_final = AutoTreinamentoArquiteturaVariavel(
            n_filters1=n_filters1_melhor,
            n_filters2=n_filters2_melhor,
            n_fc1=n_fc1_melhor,
            n_fc2=n_fc2_melhor,
            dropout_conv=dropout_conv_melhor,
            dropout_fc=dropout_fc_melhor,
            strategy='fixed_threshold',
            strategy_params=estrategia_params,
            max_iter=MAX_ITER,  # Fixo em 30 com early stopping por estagnação
            n_epochs=n_epochs_melhor,
            batch_size=batch_size_melhor,
            lr=lr_melhor,
            weight_decay=weight_decay_melhor,
            optimizer_type=optimizer_type_melhor
        )
        
        # Definir threshold fixo
        auto_final.threshold_fixo = threshold_fixo_melhor
        
        # Treinar com todos os dados não-rotulados
        auto_final.treinar(
            X_labeled_flat, y_labeled,
            X_unlabeled_flat,
            X_val_flat, y_val
        )
        
        # Calcular FLOPs do modelo final
        modelo_final_test = MNIST_CNN_Variavel(
            n_filters1=n_filters1_melhor,
            n_filters2=n_filters2_melhor,
            n_fc1=n_fc1_melhor,
            n_fc2=n_fc2_melhor,
            dropout_conv=dropout_conv_melhor,
            dropout_fc=dropout_fc_melhor
        )
        flops_final = modelo_final_test.calcular_flops()
        
        # Calcular uso real de amostras
        if auto_final.amostras_por_iteracao:
            total_adicionado = auto_final.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
            uso_real = total_adicionado / len(X_unlabeled_flat)
            iteracoes_realizadas = len(auto_final.historico)
        else:
            uso_real = 0
            iteracoes_realizadas = 0
        
        print(f"\n📊 RESUMO DO MODELO FINAL OTIMIZADO:")
        print(f"   • Arquitetura: Conv[{n_filters1_melhor},{n_filters2_melhor}], FC[{n_fc1_melhor},{n_fc2_melhor}]")
        print(f"   • Acurácia final: {auto_final.historico[-1]['acuracia']:.4f}")
        print(f"   • Uso de amostras: {uso_real*100:.1f}% ({total_adicionado}/{len(X_unlabeled_flat)})")
        print(f"   • Iterações realizadas: {iteracoes_realizadas}/{MAX_ITER} (early stopping por estagnação)")
        print(f"   • Tempo total: {auto_final.tempo_total_treinamento:.1f}s")
        print(f"   • FLOPs: {flops_final/1e6:.1f}M")
        print(f"   • Threshold fixo usado: {threshold_fixo_melhor:.3f}")
        
        semi_final_samples = auto_final.amostras_por_iteracao[-1]['total_amostras'] if auto_final.amostras_por_iteracao else N_LABELED
        tempo_total_semi = auto_final.tempo_total_treinamento
        
    else:
        print("❌ Não foi possível calcular pontuação para soluções Pareto.")
        auto_final = None
        semi_final_samples = N_LABELED
        tempo_total_semi = 0
else:
    print("❌ Não foi possível selecionar uma solução Pareto. Usando parâmetros padrão.")
    
    # Parâmetros padrão
    auto_final = AutoTreinamentoArquiteturaVariavel(
        n_filters1=32,
        n_filters2=64,
        n_fc1=256,
        n_fc2=128,
        dropout_conv=0.25,
        dropout_fc=0.3,
        strategy='fixed_threshold',
        strategy_params={'threshold_fixo': 0.7},
        max_iter=MAX_ITER,
        n_epochs=15,
        batch_size=128,
        lr=0.001,
        weight_decay=1e-4,
        optimizer_type='adamw'
    )
    
    auto_final.treinar(
        X_labeled_flat, y_labeled,
        X_unlabeled_flat,
        X_val_flat, y_val
    )
    
    semi_final_samples = auto_final.amostras_por_iteracao[-1]['total_amostras'] if auto_final.amostras_por_iteracao else N_LABELED
    tempo_total_semi = auto_final.tempo_total_treinamento

# ==============================================
# VISUALIZAÇÃO DA FRONTEIRA DE PARETO (2 OBJETIVOS)
# ==============================================

if len(trials_validos) > 0:
    print("\n" + "=" * 80)
    print("📈 VISUALIZAÇÃO DA FRONTEIRA DE PARETO")
    print("=" * 80)
    
    # Preparar dados para visualização
    acuracias_viz = []
    uso_amostras_viz = []
    cores_viz = []
    thresholds_viz = []
    arquiteturas_viz = []
    iteracoes_viz = []
    
    for t in trials_validos:
        acuracias_viz.append(1 - t.values[0])
        uso_amostras_viz.append(1 - t.values[1])
        # Cor baseada no tempo (mais escuro = mais tempo)
        tempo_rel = t.user_attrs.get('tempo_total', 0) / max(tempos) if max(tempos) > 0 else 0
        cores_viz.append(tempo_rel)
        thresholds_viz.append(t.params.get('threshold_fixo', 0))
        # Iterações realizadas efetivamente (early stopping pode reduzir abaixo de MAX_ITER)
        iter_str = t.user_attrs.get('iteracoes_display', str(MAX_ITER))
        iteracoes_viz.append(int(iter_str) if str(iter_str).isdigit() else MAX_ITER)
        
        # Representar arquitetura como um número único para cor
        n_f1 = t.params.get('n_filters1', 16)
        n_f2 = t.params.get('n_filters2', 32)
        n_fc1 = t.params.get('n_fc1', 128)
        n_fc2 = t.params.get('n_fc2', 64)
        arquitetura_code = n_f1 * 0.1 + n_f2 * 0.01 + n_fc1 * 0.001 + n_fc2 * 0.0001
        arquiteturas_viz.append(arquitetura_code)
    
    # Identificar soluções Pareto
    pareto_acuracias = []
    pareto_uso = []
    pareto_iteracoes = []
    
    for t in pareto_trials:
        if t.values and len(t.values) == 2:
            pareto_acuracias.append(1 - t.values[0])
            pareto_uso.append(1 - t.values[1])
            iter_str = t.user_attrs.get('iteracoes_display', str(MAX_ITER))
            pareto_iteracoes.append(int(iter_str) if str(iter_str).isdigit() else MAX_ITER)
    
    # Criar gráfico
    plt.figure(figsize=(16, 12))
    
    # Gráfico 1: Fronteira de Pareto com cores por número de iterações
    plt.subplot(2, 3, 1)
    scatter1 = plt.scatter(uso_amostras_viz, acuracias_viz, 
                         c=iteracoes_viz, cmap='viridis', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)
    
    # Destacar fronteira de Pareto
    if pareto_acuracias:
        # Ordenar por uso de amostras para linha contínua
        pareto_sorted = sorted(zip(pareto_uso, pareto_acuracias))
        pareto_uso_sorted, pareto_acuracias_sorted = zip(*pareto_sorted)
        
        plt.plot(pareto_uso_sorted, pareto_acuracias_sorted, 
                'r--', linewidth=2, label='Fronteira de Pareto')
        plt.scatter(pareto_uso, pareto_acuracias, 
                   c='red', s=150, marker='*', edgecolors='black', 
                   linewidth=1, label='Soluções Pareto', zorder=5)
    
    # Destacar melhor solução
    if 'melhor_trial_pareto' in locals():
        melhor_uso = 1 - melhor_trial_pareto.values[1]
        melhor_acuracia = 1 - melhor_trial_pareto.values[0]
        plt.scatter(melhor_uso, melhor_acuracia, 
                   c='yellow', s=250, marker='X', edgecolors='black',
                   linewidth=2, label='Melhor Solução', zorder=10)
    
    plt.xlabel('Uso de Amostras Não-Rotuladas', fontsize=12)
    plt.ylabel('Acurácia', fontsize=12)
    plt.title('Fronteira de Pareto: Acurácia vs Uso de Amostras\n(Cores: Iterações Realizadas)', fontsize=14)
    plt.colorbar(scatter1, label='Iterações Realizadas')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Gráfico 2: Relação entre Threshold e Acurácia
    plt.subplot(2, 3, 2)
    scatter2 = plt.scatter(thresholds_viz, acuracias_viz,
                         c=uso_amostras_viz, cmap='plasma', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)

    # Linha de tendência
    if len(thresholds_viz) > 1:
        z = np.polyfit(thresholds_viz, acuracias_viz, 1)
        p = np.poly1d(z)
        x_range = np.linspace(min(thresholds_viz), max(thresholds_viz), 100)
        plt.plot(x_range, p(x_range), "r--", alpha=0.7,
                label=f'Tendência (r={np.corrcoef(thresholds_viz, acuracias_viz)[0,1]:.3f})')

    plt.xlabel('Threshold Fixo', fontsize=12)
    plt.ylabel('Acurácia', fontsize=12)
    plt.title('Impacto do Threshold na Acurácia', fontsize=14)
    plt.colorbar(scatter2, label='Uso de Amostras')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Gráfico 3: Relação entre Threshold e Uso de Amostras
    plt.subplot(2, 3, 3)
    scatter3 = plt.scatter(thresholds_viz, uso_amostras_viz,
                         c=acuracias_viz, cmap='coolwarm', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)

    plt.xlabel('Threshold Fixo', fontsize=12)
    plt.ylabel('Uso de Amostras', fontsize=12)
    plt.title('Impacto do Threshold no Uso de Amostras', fontsize=14)
    plt.colorbar(scatter3, label='Acurácia')
    plt.grid(True, alpha=0.3)

    # Gráfico 4: Iterações Realizadas vs Acurácia
    plt.subplot(2, 3, 4)
    scatter4 = plt.scatter(iteracoes_viz, acuracias_viz,
                         c=uso_amostras_viz, cmap='viridis', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)
    plt.xlabel('Iterações Realizadas (early stopping)', fontsize=12)
    plt.ylabel('Acurácia', fontsize=12)
    plt.title('Iterações Realizadas vs Acurácia\n(Cores: Uso de Amostras)', fontsize=14)
    plt.colorbar(scatter4, label='Uso de Amostras')
    plt.grid(True, alpha=0.3)

    # Gráfico 5: Arquitetura vs Desempenho
    plt.subplot(2, 3, 5)
    scatter5 = plt.scatter(arquiteturas_viz, acuracias_viz,
                         c=thresholds_viz, cmap='plasma', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)
    plt.xlabel('Código de Arquitetura', fontsize=12)
    plt.ylabel('Acurácia', fontsize=12)
    plt.title('Impacto da Arquitetura na Acurácia\n(Cores: Threshold)', fontsize=14)
    plt.colorbar(scatter5, label='Threshold')
    plt.grid(True, alpha=0.3)

    # Gráfico 6: Tempo vs Iterações Realizadas
    plt.subplot(2, 3, 6)
    scatter6 = plt.scatter(iteracoes_viz, tempos,
                         c=acuracias_viz, cmap='RdYlGn', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)

    # Linha de tendência para tempo
    if len(iteracoes_viz) > 1:
        z_time = np.polyfit(iteracoes_viz, tempos, 1)
        p_time = np.poly1d(z_time)
        x_range_time = np.linspace(min(iteracoes_viz), max(iteracoes_viz), 100)
        plt.plot(x_range_time, p_time(x_range_time), "b--", alpha=0.7,
                label=f'Tempo ≈ {z_time[0]:.1f}s/iteração')

    plt.xlabel('Iterações Realizadas', fontsize=12)
    plt.ylabel('Tempo Total (s)', fontsize=12)
    plt.title('Tempo vs Iterações Realizadas (early stopping)', fontsize=14)
    plt.colorbar(scatter6, label='Acurácia')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'pareto_2objetivos_variavel_com_iteracoes.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Gráfico da fronteira de Pareto salvo como 'pareto_2objetivos_variavel_com_iteracoes.png'")

# ==============================================
# TREINAR MODELO SUPERVISIONADO COMPLETO
# ==============================================

print("\n" + "=" * 70)
print("🏆 TREINANDO MODELO SUPERVISIONADO COMPLETO")
print(f"   ({len(X_supervised):,} amostras rotuladas)")
print("=" * 70)

# Usar arquitetura padrão para supervisionado
modelo_supervisionado = MNIST_CNN_Variavel().to(DEVICE)

X_supervised_reshaped = X_supervised.reshape(-1, 1, 28, 28)

X_train_tensor = torch.FloatTensor(X_supervised_reshaped).to(DEVICE)
y_train_tensor = torch.LongTensor(y_supervised).to(DEVICE)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(modelo_supervisionado.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, 
    max_lr=0.001,
    steps_per_epoch=len(train_loader),
    epochs=15
)

print(f"Treinando com {len(X_supervised):,} amostras rotuladas...")
modelo_supervisionado.train()

tempo_inicio_supervisionado = time.time()
for epoch in range(15):
    epoch_inicio = time.time()
    running_loss = 0
    
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = modelo_supervisionado(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
    
    tempo_epoch = time.time() - epoch_inicio
    
    if (epoch + 1) % 3 == 0:
        print(f"   Época {epoch+1}/15 - Loss: {running_loss/len(train_loader):.4f} - Tempo: {tempo_epoch:.1f}s")

tempo_total_supervisionado = time.time() - tempo_inicio_supervisionado
print(f"   Tempo total de treinamento supervisionado: {tempo_total_supervisionado:.1f}s")

# ==============================================
# TREINAR MODELO BASELINE
# ==============================================

print("\n" + "=" * 70)
print("📊 TREINANDO MODELO BASELINE")
print(f"   (Apenas {len(X_baseline):,} amostras rotuladas)")
print("=" * 70)

modelo_baseline = MNIST_CNN_Variavel().to(DEVICE)

X_baseline_reshaped = X_baseline.reshape(-1, 1, 28, 28)
X_baseline_tensor = torch.FloatTensor(X_baseline_reshaped).to(DEVICE)
y_baseline_tensor = torch.LongTensor(y_baseline).to(DEVICE)
baseline_dataset = TensorDataset(X_baseline_tensor, y_baseline_tensor)
baseline_loader = DataLoader(baseline_dataset, batch_size=64, shuffle=True)

optimizer_baseline = optim.AdamW(modelo_baseline.parameters(), lr=0.001, weight_decay=1e-4)
scheduler_baseline = optim.lr_scheduler.OneCycleLR(
    optimizer_baseline,
    max_lr=0.001,
    steps_per_epoch=len(baseline_loader),
    epochs=20
)

print(f"Treinando baseline com {len(X_baseline):,} amostras rotuladas...")
modelo_baseline.train()

tempo_inicio_baseline = time.time()
for epoch in range(20):
    epoch_inicio = time.time()
    epoch_loss = 0
    for images, labels in baseline_loader:
        optimizer_baseline.zero_grad()
        outputs = modelo_baseline(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_baseline.step()
        scheduler_baseline.step()
        epoch_loss += loss.item()
    
    tempo_epoch = time.time() - epoch_inicio
    
    if (epoch + 1) % 5 == 0:
        print(f"   Época {epoch+1}/20 - Loss: {epoch_loss/len(baseline_loader):.4f} - Tempo: {tempo_epoch:.1f}s")

tempo_total_baseline = time.time() - tempo_inicio_baseline
print(f"   Tempo total de treinamento baseline: {tempo_total_baseline:.1f}s")

# ==============================================
# AVALIAÇÃO COMPARATIVA (MESMO CONJUNTO DE TESTE)
# ==============================================

print("\n" + "=" * 70)
print("📊 AVALIAÇÃO COMPARATIVA FINAL - 2 OBJETIVOS")
print(f"   (Todos testados nas mesmas {TEST_SAMPLES:,} amostras)")
print("=" * 70)

print(f"\n🔍 Avaliando todos os modelos em {len(X_test):,} amostras de teste...")

# 1. Supervisionado
modelo_supervisionado.eval()
y_pred_supervised = modelo_supervisionado.predict_batch(X_test_flat, batch_size=PREDICT_BATCH_SIZE)
supervised_acc = accuracy_score(y_test, y_pred_supervised)

# 2. Semi-supervisionado (2 objetivos)
if auto_final and hasattr(auto_final, 'prever'):
    y_pred_semi = auto_final.prever(X_test_flat)
    semi_acc = accuracy_score(y_test, y_pred_semi)
else:
    semi_acc = 0.0

# 3. Baseline
modelo_baseline.eval()
y_pred_baseline = modelo_baseline.predict_batch(X_test_flat, batch_size=PREDICT_BATCH_SIZE)
baseline_acc = accuracy_score(y_test, y_pred_baseline)

# Calcular uso de amostras do semi-supervisionado
if auto_final and auto_final.amostras_por_iteracao:
    total_adicionado = auto_final.amostras_por_iteracao[-1]['total_amostras'] - N_LABELED
    uso_semi = total_adicionado / len(X_unlabeled_flat) * 100
    iteracoes_realizadas = len(auto_final.historico)
else:
    uso_semi = 0
    iteracoes_realizadas = 0

# Calcular FLOPs
flops_supervisionado = modelo_supervisionado.calcular_flops()
flops_semi = modelo_final_test.calcular_flops() if 'modelo_final_test' in locals() else flops_supervisionado
flops_baseline = modelo_baseline.calcular_flops()

# ==============================================
# RESULTADOS COMPARATIVOS FINAIS - 2 OBJETIVOS
# ==============================================

print("\n" + "=" * 80)
print("📊 RESULTADOS COMPARATIVOS FINAIS - 2 OBJETIVOS")
print("=" * 80)

print(f"\n🎯 COMPARAÇÃO DETALHADA DOS MÉTODOS:")
print("-" * 130)
print(f"{'MÉTODO':<35} {'AMOSTRAS':<12} {'ACURÁCIA':<10} {'USO AMOSTRAS':<15} {'ITERAÇÕES':<12} {'TEMPO (s)':<12} {'FLOPs (M)':<10}")
print("-" * 130)

print(f"{'1. SUPERVISIONADO COMPLETO':<35} {len(X_supervised):<12,} {supervised_acc:<10.4f} {'N/A':<15} {'N/A':<12} {tempo_total_supervisionado:<12.1f} {flops_supervisionado/1e6:<10.1f}")
print(f"{'2. SEMI-SUPERVISIONADO (2 Obj)':<35} {semi_final_samples:<12,} {semi_acc:<10.4f} {uso_semi:<14.1f}% {iteracoes_realizadas:<12} {tempo_total_semi:<12.1f} {flops_semi/1e6:<10.1f}")
print(f"{'3. BASELINE':<35} {len(X_baseline):<12,} {baseline_acc:<10.4f} {'N/A':<15} {'N/A':<12} {tempo_total_baseline:<12.1f} {flops_baseline/1e6:<10.1f}")

print(f"\n📈 ANÁLISE COMPARATIVA - 2 OBJETIVOS:")
if baseline_acc > 0:
    melhoria_acur = ((semi_acc - baseline_acc) / baseline_acc * 100)
    print(f"   • Melhoria de acurácia sobre baseline: {melhoria_acur:+.1f}%")
    
if supervised_acc > 0:
    gap_superv = ((supervised_acc - semi_acc) / supervised_acc * 100)
    print(f"   • Gap para supervisionado completo: {gap_superv:.1f}%")

print(f"   • Uso de amostras não-rotuladas: {uso_semi:.1f}% (meta: 100%)")
print(f"   • Iterações realizadas: {iteracoes_realizadas}")

if uso_semi > 80:
    print(f"   • ✅ Excelente uso de amostras: {uso_semi:.1f}%")
elif uso_semi > 60:
    print(f"   • ⚠️  Bom uso de amostras: {uso_semi:.1f}%")
elif uso_semi > 0:
    print(f"   • ⚠️  Uso moderado de amostras: {uso_semi:.1f}%")

if tempo_total_supervisionado > 0:
    economia_tempo = tempo_total_supervisionado - tempo_total_semi
    percent_tempo = tempo_total_semi/tempo_total_supervisionado*100
    print(f"   • Economia de tempo vs supervisionado: {economia_tempo:.1f}s ({percent_tempo:.1f}% do tempo)")

# ==============================================
# ANÁLISE DE TRADE-OFF ENTRE OBJETIVOS
# ==============================================

print("\n" + "=" * 80)
print("🔍 ANÁLISE DE TRADE-OFF ENTRE ACURÁCIA, USO DE AMOSTRAS E ITERAÇÕES")
print("=" * 80)

if len(trials_validos) > 1:
    # Criar DataFrame para análise
    dados_tradeoff = []
    
    for t in trials_validos:
        if t.values and len(t.values) == 2:
            dados_tradeoff.append({
                'acuracia': 1 - t.values[0],
                'uso_amostras': 1 - t.values[1],
                'tempo': t.user_attrs.get('tempo_total', 0),
                'threshold_fixo': t.params.get('threshold_fixo', 0),
                'lr': t.params.get('lr', 0),
                'batch_size': t.params.get('batch_size', 0),
                'n_filters1': t.params.get('n_filters1', 0),
                'n_filters2': t.params.get('n_filters2', 0),
                'n_fc1': t.params.get('n_fc1', 0),
                'n_fc2': t.params.get('n_fc2', 0)
            })
    
    df_tradeoff = pd.DataFrame(dados_tradeoff)
    
    # Calcular correlação
    correlacao = df_tradeoff['acuracia'].corr(df_tradeoff['uso_amostras'])
    
    print(f"\n📊 CORRELAÇÃO ENTRE OBJETIVOS: {correlacao:.3f}")
    if correlacao > 0.3:
        print(f"   • Positiva: Geralmente, maior uso de amostras leva a maior acurácia")
    elif correlacao < -0.3:
        print(f"   • Negativa: Há um trade-off entre uso de amostras e acurácia")
    else:
        print(f"   • Fraca: Os objetivos são relativamente independentes")
    
    print(f"\n📊 IMPACTO DOS HIPERPARÂMETROS:")
    print(f"   • Correlação Threshold-Acurácia: {df_tradeoff['threshold_fixo'].corr(df_tradeoff['acuracia']):.3f}")
    print(f"   • Correlação Threshold-Uso: {df_tradeoff['threshold_fixo'].corr(df_tradeoff['uso_amostras']):.3f}")
    print(f"   • Correlação n_filters1-Acurácia: {df_tradeoff['n_filters1'].corr(df_tradeoff['acuracia']):.3f}")
    print(f"   • Correlação n_fc1-Acurácia: {df_tradeoff['n_fc1'].corr(df_tradeoff['acuracia']):.3f}")

# ==============================================
# SALVAR RESULTADOS E PREPARAR PARA DASHBOARD
# ==============================================

print("\n" + "=" * 80)
print("💾 SALVANDO RESULTADOS PARA ANÁLISE")
print("=" * 80)

# Salvar estudo em arquivo pickle
import pickle
with open(f'study_{study_name}.pkl', 'wb') as f:
    pickle.dump(study_2obj, f)
print(f"✅ Estudo salvo em: study_{study_name}.pkl")

# Exportar todos os trials para DataFrame
try:
    df_trials = study_2obj.trials_dataframe()
    
    if not df_trials.empty:
        # Adicionar colunas calculadas
        df_trials['acuracia'] = 1 - df_trials['values_0']
        df_trials['uso_amostras'] = 1 - df_trials['values_1']
        df_trials['uso_amostras_%'] = df_trials['uso_amostras'] * 100
        
        # Extrair atributos de usuário
        for attr in ['melhor_acuracia', 'eficiencia_dados', 'tempo_total', 'batch_size',
                    'n_epochs', 'n_filters1', 'n_filters2',
                    'n_fc1', 'n_fc2', 'threshold_fixo']:
            if f'user_attrs_{attr}' in df_trials.columns:
                df_trials[attr] = df_trials[f'user_attrs_{attr}']
        
        # Salvar para CSV
        csv_filename = f'trials_{study_name}.csv'
        df_trials.to_csv(csv_filename, index=False, encoding='utf-8')
        print(f"✅ Trials exportados para CSV: {csv_filename}")
        print(f"   • Total de trials: {len(df_trials)}")
        
        # Estatísticas básicas
        print(f"\n📊 ESTATÍSTICAS DO CSV:")
        print(f"   • Acurácia média: {df_trials['acuracia'].mean():.4f}")
        print(f"   • Uso médio de amostras: {df_trials['uso_amostras_%'].mean():.1f}%")
        print(f"   • Melhor acurácia: {df_trials['acuracia'].max():.4f}")
        print(f"   • Maior uso: {df_trials['uso_amostras_%'].max():.1f}%")
except Exception as e:
    print(f"⚠️  Erro ao exportar trials para CSV: {e}")

# Criar arquivo de resumo
with open(f'resumo_{study_name}.txt', 'w', encoding='utf-8') as f:
    f.write(f"RESUMO DO ESTUDO: {study_name}\n")
    f.write("=" * 50 + "\n")
    f.write(f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
    f.write(f"Trials executados: {len(trials)}\n")
    f.write(f"Trials válidos: {len(trials_validos)}\n")
    f.write(f"Objetivos: Acurácia e Uso de Amostras\n")
    f.write(f"Iterações: fixas em {MAX_ITER} com early stopping por estagnação\n")
    f.write(f"Configuração: {N_LABELED} rotuladas + ~49370 não-rotuladas\n\n")

    if trials_validos:
        acuracias = [1 - t.values[0] for t in trials_validos]
        usos = [1 - t.values[1] for t in trials_validos]

        f.write(f"Acurácia média: {np.mean(acuracias):.4f}\n")
        f.write(f"Uso médio de amostras: {np.mean(usos)*100:.1f}%\n")
        f.write(f"Melhor acurácia: {np.max(acuracias):.4f}\n")
        f.write(f"Maior uso: {np.max(usos)*100:.1f}%\n")

print(f"\n📁 ARQUIVOS GERADOS:")
print(f"   • optuna_studies.db - Banco de dados com todos os estudos (para dashboard)")
print(f"   • study_{study_name}.pkl - Estudo em formato pickle")
print(f"   • trials_{study_name}.csv - Dados completos dos trials")
print(f"   • resumo_{study_name}.txt - Resumo do estudo")
print(f"   • pareto_2objetivos_variavel_com_iteracoes.png - Visualização da fronteira de Pareto")

# ==============================================
# OPÇÃO PARA INICIAR DASHBOARD
# ==============================================

print("\n" + "=" * 80)
print("🎯 DASHBOARD INTERATIVO DO OPTUNA")
print("=" * 80)

print("\n📊 O dashboard do Optuna permite:")
print("   • Visualizar a fronteira de Pareto interativamente")
print("   • Analisar a importância de cada hiperparâmetro (incluindo número de iterações)")
print("   • Filtrar e ordenar trials por diferentes critérios")
print("   • Ver relações entre parâmetros e objetivos")
print("   • Exportar gráficos e dados")

resposta = input("\nDeseja iniciar o dashboard agora? (s/n): ")

if resposta.lower() == 's':
    iniciar_dashboard_optuna()
else:
    print("\n⚠️  Dashboard não iniciado.")
    print("\n💡 Para iniciar manualmente em outro momento:")
    print("   1. Abra um terminal")
    print("   2. Execute: optuna-dashboard sqlite:///optuna_studies.db")
    print("   3. Acesse: http://127.0.0.1:8080")
    print(f"\n   Para focar neste estudo: optuna-dashboard sqlite:///optuna_studies.db --study-names {study_name}")

# ==============================================
# RELATÓRIO FINAL - 2 OBJETIVOS
# ==============================================

print("\n" + "=" * 80)
print("📋 RELATÓRIO FINAL - 2 OBJETIVOS (Acurácia e Uso de Amostras)")
print("=" * 80)

print(f"\n📅 Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
print(f"⚙️  Configuração:")
print(f"   • Objetivos: Maximizar Acurácia e Maximizar Uso de Amostras")
print(f"   • Meta: Usar 100% das {len(X_unlabeled):,} amostras não-rotuladas")
print(f"   • Arquitetura: CNN Variável (hiperparâmetros otimizados)")
print(f"   • Iterações: fixas em {MAX_ITER} com early stopping por estagnação")
print(f"   • Supervisionado: {len(X_supervised):,} amostras rotuladas")
print(f"   • Semi-supervisionado: {N_LABELED:,} rotuladas iniciais + {len(X_unlabeled):,} não-rotuladas")
print(f"   • Baseline: {len(X_baseline):,} amostras rotuladas")
print(f"   • Teste: {TEST_SAMPLES:,} amostras")
print(f"   • Device: {DEVICE}")
print(f"   • Trials bem-sucedidos: {contar_trials_sucesso(study_2obj)}/{N_SUCCESSFUL_TRIALS} (total: {len(study_2obj.trials)})")

print(f"\n📊 RESULTADOS GERAIS:")
print(f"   1. Supervisionado Completo: {supervised_acc:.4f} em {tempo_total_supervisionado:.1f}s")
print(f"   2. Semi-supervisionado (2 Obj): {semi_acc:.4f} em {tempo_total_semi:.1f}s ({iteracoes_realizadas} iterações)")
print(f"   3. Baseline: {baseline_acc:.4f} em {tempo_total_baseline:.1f}s")

print(f"\n🎯 ALCANCE DOS OBJETIVOS:")
print(f"   • Acurácia alcançada: {semi_acc:.4f}")
if supervised_acc > 0:
    print(f"     → {semi_acc/supervised_acc*100:.1f}% do supervisionado completo")
print(f"   • Uso de amostras: {uso_semi:.1f}% das não-rotuladas")
print(f"     → Meta: 100%, Alcance: {uso_semi:.1f}%")
print(f"   • Iterações realizadas: {iteracoes_realizadas}/{MAX_ITER} (early stopping por estagnação)")

print(f"\n⏱️  EFICIÊNCIA TEMPORAL:")
print(f"   • Tempo total semi-supervisionado: {tempo_total_semi:.1f}s")
if tempo_total_supervisionado > 0:
    print(f"   • Economia: {tempo_total_supervisionado - tempo_total_semi:.1f}s "
          f"({tempo_total_semi/tempo_total_supervisionado*100:.1f}% do tempo supervisionado)")

print(f"\n📈 CONCLUSÕES:")
if uso_semi > 90:
    print(f"   ✅ SUCESSO: Uso excelente de amostras ({uso_semi:.1f}%)")
elif uso_semi > 70:
    print(f"   ✅ BOM: Bom uso de amostras ({uso_semi:.1f}%)")
elif uso_semi > 50:
    print(f"   ⚠️  MODERADO: Uso moderado de amostras ({uso_semi:.1f}%)")
else:
    print(f"   ⚠️  LIMITADO: Baixo uso de amostras ({uso_semi:.1f}%)")

if semi_acc > baseline_acc * 1.2:
    print(f"   ✅ Grande melhoria sobre baseline (+{((semi_acc/baseline_acc-1)*100):.1f}%)")
elif semi_acc > baseline_acc:
    print(f"   ⚠️  Melhoria moderada sobre baseline (+{((semi_acc/baseline_acc-1)*100):.1f}%)")

print("\n✅ OTIMIZAÇÃO 2-OBJETIVOS COM ARQUITETURA VARIÁVEL CONCLUÍDA COM SUCESSO!")
print("=" * 80)

# Medir tempo total da execução
tempo_total_execucao = time.time() - datetime.now().timestamp()
print(f"\n⏱️  Tempo total da execução: {abs(tempo_total_execucao):.1f} segundos")