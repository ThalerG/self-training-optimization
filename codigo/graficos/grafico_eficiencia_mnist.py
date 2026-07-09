"""
Gráfico de evolução da EFICIÊNCIA DE DADOS — MNIST
Mono (TPE) vs Multi (NSGA-II) sobrepostos.

Como rodar no VSCode (PowerShell):
    cd "caminho/para/pfc-auto-treinamento"
    python grafico_eficiencia_mnist.py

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
OUT = BASE / "grafico_eficiencia_mnist.png"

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

# Eficiência:
#   - mono:  UserAttribute eficiencia_dados (registrado pelo objective_callback)
#   - multi: Objective 1 = 1 - eficiência (minimização) -> eficiência = 1 - Obj1
df_mono["efficiency"] = pd.to_numeric(
    df_mono["UserAttribute eficiencia_dados"], errors="coerce"
)
df_multi["efficiency"] = 1.0 - pd.to_numeric(df_multi["Objective 1"], errors="coerce")

# Descartar trials sem eficiência registrada (primeiros trials antigos) e
# trials degenerados (eficiência < 0.5 indica que pseudo-label aceitou ~tudo do pool).
df_mono = df_mono.dropna(subset=["efficiency"])
df_multi = df_multi.dropna(subset=["efficiency"])
df_mono = df_mono[df_mono["efficiency"] > 0.5].sort_values("Number").reset_index(drop=True)
df_multi = df_multi[df_multi["efficiency"] > 0.5].sort_values("Number").reset_index(drop=True)

# Remapeia para ordem ordinal entre os válidos (1..N)
df_mono["trial_ordinal"] = np.arange(1, len(df_mono) + 1)
df_multi["trial_ordinal"] = np.arange(1, len(df_multi) + 1)

print(f"Mono  - trials com eficiencia: {len(df_mono)}")
print(f"Multi - trials com eficiencia: {len(df_multi)}")
print(
    f"\nMono  -> media {df_mono['efficiency'].mean():.4f} | "
    f"mediana {df_mono['efficiency'].median():.4f} | "
    f"std {df_mono['efficiency'].std():.4f}"
)
print(
    f"Multi -> media {df_multi['efficiency'].mean():.4f} | "
    f"mediana {df_multi['efficiency'].median():.4f} | "
    f"std {df_multi['efficiency'].std():.4f}"
)

# ============================================================
# Gráfico
# ============================================================
fig, ax = plt.subplots(figsize=(11, 5.5), dpi=200)

mono_ma = df_mono["efficiency"].expanding().mean()
multi_ma = df_multi["efficiency"].expanding().mean()

# pontos brutos
ax.scatter(
    df_mono["trial_ordinal"], df_mono["efficiency"],
    s=18, color=COR_MONO, alpha=0.30, zorder=2, label=None,
)
ax.scatter(
    df_multi["trial_ordinal"], df_multi["efficiency"],
    s=18, color=COR_MULTI, alpha=0.30, zorder=2, label=None,
)

# média móvel pontilhada
ax.plot(
    df_mono["trial_ordinal"], mono_ma,
    color=COR_MONO, linewidth=2.0, linestyle=":", zorder=4,
    label="Mono (TPE) - média acumulada",
)
ax.plot(
    df_multi["trial_ordinal"], multi_ma,
    color=COR_MULTI, linewidth=2.0, linestyle=":", zorder=4,
    label="Multi (NSGA-II) - média acumulada",
)

ax.set_title(
    "Evolução da eficiência — MNIST",
    fontsize=14, weight="bold", color=COR_GRAFITE, pad=12,
)
ax.set_xlabel("Trial válido (ordem de execução)", fontsize=11, color=COR_GRAFITE)
ax.set_ylabel("Eficiência de dados", fontsize=11, color=COR_GRAFITE)

ax.grid(True, linestyle=":", linewidth=0.7, color=COR_GRID, zorder=1)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
for spine in ("left", "bottom"):
    ax.spines[spine].set_color(COR_GRAFITE)
ax.tick_params(colors=COR_GRAFITE)

ax.set_ylim(0.95, 1.005)
ax.legend(loc="lower right", frameon=True, fontsize=9, framealpha=0.95)

plt.tight_layout()
plt.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
print(f"\nOK: {OUT}")
