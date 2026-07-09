"""
Gráfico de barras da validação no conjunto de teste (Secao 5.3.4).
Compara, por dataset, as 4 acurácias de teste:
supervisionado incompleto, semi mono, semi multi, supervisionado completo.
Dados reais (rodados no liae-daniela, 2026-06-26).
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parents[2] / "resultados" / "figuras"
OUT.mkdir(parents=True, exist_ok=True)

COR_BASE = "#7F8C9A"   # supervisionado incompleto (cinza)
COR_MONO = "#3B6FB6"   # semi mono (azul)
COR_MULTI = "#E07B39"  # semi multi (laranja)
COR_SUP = "#4E9A6B"    # supervisionado completo (verde)
COR_GRAFITE = "#1F2A44"
COR_GRID = "#D7DBE0"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 12, "figure.dpi": 200,
})

rotulos = ["Supervisionado\nincompleto", "Semi\nmono-objetivo",
           "Semi\nmultiobjetivo", "Supervisionado\ncompleto"]
cores = [COR_BASE, COR_MONO, COR_MULTI, COR_SUP]

dados = {
    "MNIST (teste com 20.000 imagens)":  [0.9111, 0.9168, 0.8996, 0.9946],
    "STL-10 (teste com 8.000 imagens)":  [0.4948, 0.4706, 0.4546, 0.7301],
}


def pct(x, pos=None):
    return f"{x*100:.0f}\\%".replace("\\%", "%")


fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))

for ax, (titulo, vals) in zip(axes, dados.items()):
    x = np.arange(len(vals))
    barras = ax.bar(x, vals, color=cores, width=0.66, zorder=3,
                    edgecolor="white", linewidth=0.8)
    # linhas de referência: supervisionado incompleto (baseline) e completo (teto)
    ax.axhline(vals[0], color=COR_BASE, linestyle="--", linewidth=1.3,
               alpha=0.9, zorder=2)
    ax.axhline(vals[3], color=COR_BASE, linestyle="--", linewidth=1.3,
               alpha=0.9, zorder=2)
    # rótulos de valor em cima de cada barra
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.012, f"{v*100:.2f}%".replace(".", ","),
                ha="center", va="bottom", fontsize=10, color=COR_GRAFITE,
                fontweight="bold")
    ax.set_title(titulo, weight="bold", color=COR_GRAFITE, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(rotulos)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v*100:.0f}%"))
    ax.set_ylabel("Acurácia de teste", color=COR_GRAFITE)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, color=COR_GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(COR_GRAFITE)
    ax.tick_params(colors=COR_GRAFITE)

fig.tight_layout()
out = OUT / "acuracia-teste.png"
fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("OK:", out)
