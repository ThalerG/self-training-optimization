"""
Frentes de Pareto INTERATIVAS — MNIST e STL-10 (NSGA-II).
Abre DUAS janelas matplotlib independentes (uma por dataset) com toolbar
para zoom/pan. Para salvar a vista atual: usar o botão de salvar (disquete)
da própria toolbar do matplotlib, ou Print Screen.

Como rodar no VSCode (PowerShell):
    cd "caminho/para/pfc-auto-treinamento"
    python grafico_pareto_interativo.py

CSVs lidos: csv_multi_final.csv (MNIST) e csv_multi_stl.csv (STL-10).
"""

from pathlib import Path

import matplotlib
# Backend interativo (Windows: TkAgg costuma vir por padrão com a instalação
# padrão do Python; se der erro, trocar para "Qt5Agg")
matplotlib.use("TkAgg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

COR_MULTI = "#E07B39"
COR_PARETO = "#1F2A44"
COR_GRID = "#D7DBE0"
COR_GRAFITE = "#1F2A44"


def carrega_multi(caminho_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(caminho_csv)
    df = df[df["State"] == "COMPLETE"].copy()
    df = df[df["Objective 0"] < 1.0].copy()
    df["accuracy"] = 1.0 - pd.to_numeric(df["Objective 0"], errors="coerce")
    df["efficiency"] = 1.0 - pd.to_numeric(df["Objective 1"], errors="coerce")
    df = df.dropna(subset=["accuracy", "efficiency"]).reset_index(drop=True)
    return df


def pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    pontos = df[["accuracy", "efficiency"]].to_numpy()
    n = len(pontos)
    dominado = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominado[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if (pontos[j, 0] >= pontos[i, 0]
                    and pontos[j, 1] >= pontos[i, 1]
                    and (pontos[j, 0] > pontos[i, 0]
                         or pontos[j, 1] > pontos[i, 1])):
                dominado[i] = True
                break
    return df[~dominado].sort_values("accuracy").reset_index(drop=True)


def plota_pareto_interativo(df: pd.DataFrame, frente: pd.DataFrame,
                             titulo: str, num_figura: int) -> None:
    fig, ax = plt.subplots(num=num_figura, figsize=(10, 7))
    fig.canvas.manager.set_window_title(titulo)

    ax.scatter(df["accuracy"], df["efficiency"],
               s=28, color=COR_MULTI, alpha=0.45, zorder=2,
               label=f"Todos os trials válidos (n={len(df)})")

    ax.plot(frente["accuracy"], frente["efficiency"],
            color=COR_PARETO, linewidth=1.8, linestyle="--", zorder=3,
            alpha=0.85)
    ax.scatter(frente["accuracy"], frente["efficiency"],
               s=110, color=COR_PARETO, edgecolor="white", linewidth=1.4,
               zorder=4, label=f"Frente de Pareto (n={len(frente)})")

    # rótulos textuais nos pontos da frente
    for _, row in frente.iterrows():
        ax.annotate(
            f"acc={row['accuracy']:.3f}\nef={row['efficiency']:.3f}",
            (row["accuracy"], row["efficiency"]),
            xytext=(8, 8), textcoords="offset points",
            fontsize=9, color=COR_GRAFITE,
            bbox=dict(facecolor="white", edgecolor="#cccccc",
                      boxstyle="round,pad=0.3", alpha=0.9),
        )

    ax.set_title(titulo, fontsize=14, weight="bold",
                 color=COR_GRAFITE, pad=12)
    ax.set_xlabel("Acurácia (validação)", fontsize=11, color=COR_GRAFITE)
    ax.set_ylabel("Eficiência de dados", fontsize=11, color=COR_GRAFITE)

    ax.grid(True, linestyle=":", linewidth=0.7, color=COR_GRID, zorder=1)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COR_GRAFITE)
    ax.tick_params(colors=COR_GRAFITE)

    ax.legend(loc="lower left", frameon=True, fontsize=10, framealpha=0.95)
    plt.tight_layout()


df_mnist = carrega_multi(BASE / "csv_multi_final.csv")
frente_mnist = pareto_front(df_mnist)
print(f"MNIST  - trials válidos: {len(df_mnist)} | Pareto: {len(frente_mnist)}")
print(frente_mnist[["accuracy", "efficiency"]])
plota_pareto_interativo(
    df_mnist, frente_mnist,
    "Frente de Pareto — MNIST (NSGA-II)",
    num_figura=1,
)

df_stl = carrega_multi(BASE / "csv_multi_stl.csv")
frente_stl = pareto_front(df_stl)
print(f"\nSTL-10 - trials válidos: {len(df_stl)} | Pareto: {len(frente_stl)}")
print(frente_stl[["accuracy", "efficiency"]])
plota_pareto_interativo(
    df_stl, frente_stl,
    "Frente de Pareto — STL-10 (NSGA-II)",
    num_figura=2,
)

print(
    "\nDuas janelas abertas — use a toolbar (lupa = zoom, mão = pan, "
    "disquete = salvar PNG da vista atual). Feche as duas para encerrar."
)
plt.show()
