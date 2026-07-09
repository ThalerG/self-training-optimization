"""
Gera as 6 figuras de resultado do PFC (Figs 10-15) padronizadas.

Ajustes pedidos pelo Flávio:
- Eficiência: linha pontilhada = média ACUMULADA (expanding mean) até cada ensaio.
- Acurácia: curva best-so-far PONTILHADA.
- Pareto: zoom no espaço de minimização (1 - eficiência) x (1 - acurácia),
  com os pontos da fronteira visíveis e anotados.

Saída: resultados/figuras/  com os nomes exatos do \\includegraphics.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE = Path(__file__).resolve().parents[2] / "resultados" / "csv"
OUT = Path(__file__).resolve().parents[2] / "resultados" / "figuras"
OUT.mkdir(parents=True, exist_ok=True)

COR_MONO = "#3B6FB6"
COR_MULTI = "#E07B39"
COR_PARETO = "#C0392B"
COR_GRAFITE = "#1F2A44"
COR_GRID = "#D7DBE0"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "figure.dpi": 200,
})

DOT = (0, (1, 1.2))   # pontilhado denso


def virg(x, pos=None):
    return f"{x:.2f}".replace(".", ",")


def virg4(x, pos=None):
    return f"{x:.4f}".replace(".", ",")


def estiliza(ax):
    ax.grid(True, linestyle=":", linewidth=0.8, color=COR_GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(COR_GRAFITE)
    ax.tick_params(colors=COR_GRAFITE)


def salva(fig, nome):
    fmt = "jpeg" if nome.lower().endswith((".jpeg", ".jpg")) else "png"
    fig.savefig(OUT / nome, dpi=220, bbox_inches="tight", facecolor="white",
                format=fmt, pil_kwargs={"quality": 95} if fmt == "jpeg" else None)
    plt.close(fig)


def carrega(mono_csv, multi_csv):
    m = pd.read_csv(BASE / mono_csv)
    x = pd.read_csv(BASE / multi_csv)
    m = m[m["State"] == "COMPLETE"].copy()
    x = x[x["State"] == "COMPLETE"].copy()
    m = m[m["Value"] != np.inf].copy()
    x = x[x["Objective 0"] < 1.0].copy()
    m["acc"] = 1.0 - pd.to_numeric(m["Value"], errors="coerce")
    x["acc"] = 1.0 - pd.to_numeric(x["Objective 0"], errors="coerce")
    m["eff"] = pd.to_numeric(m["UserAttribute eficiencia_dados"], errors="coerce")
    x["eff"] = 1.0 - pd.to_numeric(x["Objective 1"], errors="coerce")
    m = m.dropna(subset=["acc"]).sort_values("Number").reset_index(drop=True)
    x = x.dropna(subset=["acc"]).sort_values("Number").reset_index(drop=True)
    return m, x


def fig_acuracia(mono, multi, titulo, arq):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xm = np.arange(1, len(mono) + 1)
    xx = np.arange(1, len(multi) + 1)
    ax.scatter(xm, mono["acc"], s=16, color=COR_MONO, alpha=0.28, zorder=2)
    ax.scatter(xx, multi["acc"], s=16, color=COR_MULTI, alpha=0.28, zorder=2)
    bm, bx = mono["acc"].cummax(), multi["acc"].cummax()
    ax.plot(xm, bm, color=COR_MONO, linewidth=2.8, linestyle=DOT, zorder=4,
            label=f"Mono-objetivo (TPE): melhor acumulada ({virg4(bm.iloc[-1])})")
    ax.plot(xx, bx, color=COR_MULTI, linewidth=2.8, linestyle=DOT, zorder=4,
            label=f"Multiobjetivo (NSGA-II): melhor acumulada ({virg4(bx.iloc[-1])})")
    ax.set_title(titulo, weight="bold", color=COR_GRAFITE, pad=10)
    ax.set_xlabel("Ensaio (ordem de execução)", color=COR_GRAFITE)
    ax.set_ylabel("Acurácia de validação", color=COR_GRAFITE)
    ax.yaxis.set_major_formatter(FuncFormatter(virg))
    estiliza(ax)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    salva(fig, arq)
    print("OK:", arq, f"| best mono={bm.iloc[-1]:.4f} multi={bx.iloc[-1]:.4f}")


def fig_eficiencia(mono, multi, titulo, arq, ylim):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xm = np.arange(1, len(mono) + 1)
    xx = np.arange(1, len(multi) + 1)
    # média acumulada sobre ensaios não degenerados (efic > 0,5), mesmo critério da Tabela
    cmm = mono["eff"].where(mono["eff"] > 0.5).expanding().mean()
    cmx = multi["eff"].where(multi["eff"] > 0.5).expanding().mean()
    ax.scatter(xm, mono["eff"], s=16, color=COR_MONO, alpha=0.25, zorder=2,
               label="Mono-objetivo (TPE)")
    ax.scatter(xx, multi["eff"], s=16, color=COR_MULTI, alpha=0.25, zorder=2,
               label="Multiobjetivo (NSGA-II)")
    ax.plot(xm, cmm, color=COR_MONO, linewidth=2.8, linestyle=DOT, zorder=4,
            label=f"Mono-objetivo: média acumulada ({virg4(cmm.iloc[-1])})")
    ax.plot(xx, cmx, color=COR_MULTI, linewidth=2.8, linestyle=DOT, zorder=4,
            label=f"Multiobjetivo: média acumulada ({virg4(cmx.iloc[-1])})")
    ax.set_title(titulo, weight="bold", color=COR_GRAFITE, pad=10)
    ax.set_xlabel("Ensaio (ordem de execução)", color=COR_GRAFITE)
    ax.set_ylabel("Eficiência no uso de amostras", color=COR_GRAFITE)
    ax.yaxis.set_major_formatter(FuncFormatter(virg))
    ax.set_ylim(*ylim)
    estiliza(ax)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    salva(fig, arq)
    print("OK:", arq, f"| média acum final mono={cmm.iloc[-1]:.4f} multi={cmx.iloc[-1]:.4f}")


def pareto_front(acc, eff):
    pts = np.column_stack([acc, eff])
    keep = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i == j:
                continue
            if (pts[j, 0] >= pts[i, 0] and pts[j, 1] >= pts[i, 1] and
                    (pts[j, 0] > pts[i, 0] or pts[j, 1] > pts[i, 1])):
                keep[i] = False
                break
    return keep


def fig_pareto(multi, titulo, arq):
    fig, ax = plt.subplots(figsize=(9.5, 6))
    acc = multi["acc"].to_numpy()
    eff = multi["eff"].to_numpy()
    ax.scatter(acc, eff, s=24, color=COR_MULTI, alpha=0.35, zorder=2,
               label="Ensaios multiobjetivo")
    keep = pareto_front(acc, eff)
    pf = multi[keep].copy().sort_values("acc")
    ax.plot(pf["acc"], pf["eff"], color=COR_PARETO, linewidth=1.8, linestyle="--", zorder=4)
    ax.scatter(pf["acc"], pf["eff"], s=95, color=COR_PARETO, zorder=5,
               edgecolor="white", linewidth=1.2,
               label=f"Fronteira de Pareto (n={int(keep.sum())})")
    # zoom em maximização: fronteira no canto superior direito (acurácia e
    # eficiência altas), cortando a cauda de ensaios de baixa eficiência.
    yo = 1.0 - acc
    eff_gap = max((1.0 - pf["eff"]).max() * 4.0, 0.003)
    acc_lo = 1.0 - max((1.0 - pf["acc"]).max() * 1.35, np.quantile(yo, 0.55))
    acc_hi = 1.0 - (yo.min() - 0.012)
    ax.set_xlim(acc_lo, acc_hi)                        # acurácia (objetivo 1)
    ax.set_ylim(1.0 - eff_gap, 1.0 + eff_gap * 0.06)   # eficiência (objetivo 2)
    ax.set_title(titulo, weight="bold", color=COR_GRAFITE, pad=10)
    ax.set_xlabel("Acurácia (Objetivo 1)", color=COR_GRAFITE)
    ax.set_ylabel("Eficiência (Objetivo 2)", color=COR_GRAFITE)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.3f}".replace(".", ",")))
    ax.yaxis.set_major_formatter(FuncFormatter(virg4))
    estiliza(ax)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)
    fig.tight_layout()
    salva(fig, arq)
    print("OK:", arq, f"| pareto n={int(keep.sum())} accs={sorted(pf['acc'].round(4).tolist())}")


# ---------- MNIST ----------
m_mono, m_multi = carrega("csv_mono_final.csv", "csv_multi_final.csv")
fig_acuracia(m_mono, m_multi, "Evolução da acurácia ao longo dos ensaios no MNIST", "acurcaia-mnist.png")
fig_eficiencia(m_mono, m_multi, "Evolução da eficiência no uso de amostras no MNIST", "eficiencia-mnist.png", (0.95, 1.005))
fig_pareto(m_multi, "Fronteira de Pareto do estudo multiobjetivo no MNIST", "pareto-mnist.jpeg")

# ---------- STL-10 ----------
s_mono, s_multi = carrega("csv_mono_obj_stl.csv", "csv_multi_stl.csv")
fig_acuracia(s_mono, s_multi, "Evolução da acurácia ao longo dos ensaios no STL-10", "stl-acuracia.jpeg")
fig_eficiencia(s_mono, s_multi, "Evolução da eficiência no uso de amostras no STL-10", "eficiencia-stl10.jpeg", (0.0, 1.03))
fig_pareto(s_multi, "Fronteira de Pareto do estudo multiobjetivo no STL-10", "pareto-stl.jpeg")

print("\nFiguras geradas em:", OUT)
