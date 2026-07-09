"""
Gráfico de evolução da ACURÁCIA — MNIST
Mono (TPE) vs Multi (NSGA-II) sobrepostos, com linha best-so-far.

Como rodar no VSCode (PowerShell):
    cd "caminho/para/pfc-auto-treinamento"
    python grafico_acuracia_mnist.py

CSVs lidos: csv_mono_final.csv e csv_multi_final.csv (na mesma pasta deste script).
PNG salvo na mesma pasta deste script.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Configuração de caminhos (relativos ao script, funcionam no Windows e WSL)
# ============================================================
BASE = Path(__file__).resolve().parent
OUT = BASE / "grafico_acuracia_mnist.png"

COR_MONO = "#3B6FB6"     # azul
COR_MULTI = "#E07B39"    # laranja
COR_GRAFITE = "#1F2A44"
COR_GRID = "#D7DBE0"

# ============================================================
# Carregamento e limpeza
# ============================================================
df_mono_raw = pd.read_csv(BASE / "csv_mono_final.csv")
df_multi_raw = pd.read_csv(BASE / "csv_multi_final.csv")

df_mono = df_mono_raw[df_mono_raw["State"] == "COMPLETE"].copy()
df_multi = df_multi_raw[df_multi_raw["State"] == "COMPLETE"].copy()

# Sentinelas: Optuna registra trials inválidos como Value=inf (mono) e
# (Obj0=1.0, Obj1=1.0) (multi). Esses entram como COMPLETE mas devem ser excluídos.
df_mono = df_mono[df_mono["Value"] != np.inf].copy()
df_multi = df_multi[df_multi["Objective 0"] < 1.0].copy()

# Acurácia:
#   - mono:  Value = 1 - acurácia (minimização) -> acurácia = 1 - Value
#   - multi: Objective 0 = 1 - acurácia (minimização) -> acurácia = 1 - Obj0
df_mono["accuracy"] = 1.0 - pd.to_numeric(df_mono["Value"], errors="coerce")
df_multi["accuracy"] = 1.0 - pd.to_numeric(df_multi["Objective 0"], errors="coerce")

df_mono = df_mono.dropna(subset=["accuracy"]).sort_values("Number").reset_index(drop=True)
df_multi = df_multi.dropna(subset=["accuracy"]).sort_values("Number").reset_index(drop=True)

# Remapeia para ordem ordinal entre os válidos (1..N)
df_mono["trial_ordinal"] = np.arange(1, len(df_mono) + 1)
df_multi["trial_ordinal"] = np.arange(1, len(df_multi) + 1)

# Best-so-far (máximo acumulado)
df_mono["best_so_far"] = df_mono["accuracy"].cummax()
df_multi["best_so_far"] = df_multi["accuracy"].cummax()

print(f"Mono  - trials validos: {len(df_mono)}")
print(f"Multi - trials validos: {len(df_multi)}")
print(
    f"\nMono  -> media {df_mono['accuracy'].mean():.4f} | "
    f"mediana {df_mono['accuracy'].median():.4f} | "
    f"max {df_mono['accuracy'].max():.4f}"
)
print(
    f"Multi -> media {df_multi['accuracy'].mean():.4f} | "
    f"mediana {df_multi['accuracy'].median():.4f} | "
    f"max {df_multi['accuracy'].max():.4f}"
)

# ============================================================
# Gráfico
# ============================================================
fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)

# pontos brutos
ax.scatter(
    df_mono["trial_ordinal"], df_mono["accuracy"],
    s=18, color=COR_MONO, alpha=0.30, zorder=2, label=None,
)
ax.scatter(
    df_multi["trial_ordinal"], df_multi["accuracy"],
    s=18, color=COR_MULTI, alpha=0.30, zorder=2, label=None,
)

# best-so-far (linha cheia)
ax.plot(
    df_mono["trial_ordinal"], df_mono["best_so_far"],
    color=COR_MONO, linewidth=2.2, zorder=4,
    label=f"Mono (TPE) - best so far ({df_mono['accuracy'].max():.4f})",
)
ax.plot(
    df_multi["trial_ordinal"], df_multi["best_so_far"],
    color=COR_MULTI, linewidth=2.2, zorder=4,
    label=f"Multi (NSGA-II) - best so far ({df_multi['accuracy'].max():.4f})",
)

ax.set_title(
    "Evolução da acurácia — MNIST",
    fontsize=14, weight="bold", color=COR_GRAFITE, pad=12,
)
ax.set_xlabel("Trial válido (ordem de execução)", fontsize=11, color=COR_GRAFITE)
ax.set_ylabel("Acurácia (validação)", fontsize=11, color=COR_GRAFITE)

ax.grid(True, linestyle=":", linewidth=0.7, color=COR_GRID, zorder=1)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
for spine in ("left", "bottom"):
    ax.spines[spine].set_color(COR_GRAFITE)
ax.tick_params(colors=COR_GRAFITE)

ax.legend(loc="lower right", frameon=True, fontsize=9, framealpha=0.95)

plt.tight_layout()
plt.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
print(f"\nOK: {OUT}")
