# Otimização Multiobjetivo em Modelos Semi-Supervisionados

Código-fonte do Projeto de Fim de Curso (PFC) sobre aprendizado semi-supervisionado por
auto-treinamento (*self-training*), comparando a otimização de hiperparâmetros
**mono-objetivo** (apenas acurácia, via TPE) contra **multiobjetivo**
(acurácia + eficiência no uso de amostras, via NSGA-II), usando o Optuna.

O estudo é conduzido em dois conjuntos de dados de imagens: **MNIST** e **STL-10**.

## Pergunta de pesquisa

Existe vantagem prática em otimizar dois objetivos (acurácia e eficiência de dados)
em vez de apenas a acurácia, no contexto de auto-treinamento com uma CNN?

## Estrutura do repositório

```
codigo/
  mnist/       Auto-treinamento no MNIST (mono e multiobjetivo)
  stl10/       Auto-treinamento no STL-10 (mono e multiobjetivo)
  baselines/   Baselines supervisionados, avaliação no conjunto de teste
               e seleção do classificador (CNN x Regressão Logística)
  graficos/    Geração das figuras (acurácia, eficiência, fronteira de Pareto,
               convergência dos estudos Optuna)
  analise/     Análises comparativas (viés de threshold, convergência de
               configurações, tamanho de rede x objetivos) e figuras do texto
resultados/
  csv/         Trials exportados dos estudos Optuna (MNIST e STL-10)
  figuras/     Gráficos gerados a partir dos CSVs
requirements.txt
```

## Como executar

Requer Python 3.10+ com as dependências listadas:

```bash
pip install -r requirements.txt
```

Os experimentos principais (arquitetura CNN + laço de auto-treinamento + busca Optuna):

```bash
python codigo/mnist/auto_treinamento_pytorch_monoobjetivo.py
python codigo/mnist/auto_treinamento_pytorch_multiobjetivo.py
python codigo/stl10/auto_treinamento_stl10_monoobjetivo.py
python codigo/stl10/auto_treinamento_stl10_multiobjetivo.py
```

Cada estudo persiste os trials em um banco SQLite do Optuna e exporta um CSV.
Os scripts em `codigo/graficos/` e `codigo/analise/` leem esses CSVs
(disponíveis em `resultados/csv/`) para produzir as figuras.

## Metodologia (resumo)

- **Classificador:** CNN com número de blocos e filtros parametrizáveis, treinada do zero
  (sem *pre-training* nem *skip connections*).
- **Auto-treinamento:** a partir de um pequeno conjunto rotulado, o modelo gera
  pseudo-rótulos para um pool não rotulado; amostras acima de um limiar de confiança
  (*threshold*) são incorporadas ao treino, iterativamente.
- **Otimização:** Optuna com TPE (mono-objetivo) e NSGA-II (multiobjetivo), 200 trials
  válidos por estudo.
- **Splits estratificados** com semente fixa (`seed=42`) para reprodutibilidade.
- **Avaliação:** acurácia em conjunto de teste isolado, comparada a baselines
  supervisionados (conjunto rotulado pequeno e conjunto completo).

## Dependências

Ver `requirements.txt`: PyTorch, torchvision, Optuna, scikit-learn, NumPy, matplotlib, seaborn.
