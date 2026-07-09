"""
Frentes de Pareto — MNIST e STL-10 (estudos multi-objetivo NSGA-II).
Gera DOIS PNGs separados (um por dataset) na mesma pasta deste script.

Como rodar no VSCode (PowerShell):
    cd "caminho/para/pfc-auto-treinamento"
    python grafico_pareto.py

CSVs lidos: csv_multi_final.csv (MNIST) e csv_multi_stl.csv (STL-10).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

COR_MULTI = "#E07B39"      # laranja (todos os trials)
COR_PARETO = "#1F2A44"     # grafite (frente de Pareto)
COR_GRID = "#D7DBE0"
COR_GRAFITE = "#1F2A44"


def carrega_multi(caminho_csv: Path) -> pd.DataFrame:
    """Carrega CSV de estudo multi-objetivo, filtra sentinelas e converte
    objetivos minimizados em (accuracy, efficiency) maximizados."""
    df = pd.read_csv(caminho_csv)
    df = df[df["State"] == "COMPLETE"].copy()
    df = df[df["Objective 0"] < 1.0].copy()  # remove sentinelas
    df["accuracy"] = 1.0 - pd.to_numeric(df["Objective 0"], errors="coerce")
    df["efficiency"] = 1.0 - pd.to_numeric(df["Objective 1"], errors="coerce")
    df = df.dropna(subset=["accuracy", "efficiency"]).reset_index(drop=True)
    return df


def pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna apenas os pontos não-dominados (Pareto-óptimos) maximizando
    accuracy e efficiency. Ordena por accuracy crescente para plot da linha."""
    pontos = df[["accuracy", "efficiency"]].to_numpy()
    n = len(pontos)
    dominado = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominado[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            # j domina i se j é >= em ambos e > em pelo menos um
            if (pontos[j, 0] >= pontos[i, 0]
                    and pontos[j, 1] >= pontos[i, 1]
                    and (pontos[j, 0] > pontos[i, 0]
                         or pontos[j, 1] > pontos[i, 1])):
                dominado[i] = True
                break
    frente = df[~dominado].sort_values("accuracy").reset_index(drop=True)
    return frente


def plota_pareto(df: pd.DataFrame, frente: pd.DataFrame, titulo: str,
                  arquivo_saida: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6), dpi=200)

    # nuvem de trials válidos
    ax.scatter(df["accuracy"], df["efficiency"],
               s=22, color=COR_MULTI, alpha=0.35, zorder=2,
               label=f"Todos os trials válidos (n={len(df)})")

    # frente de Pareto (linha + pontos destacados)
    ax.plot(frente["accuracy"], frente["efficiency"],
            color=COR_PARETO, linewidth=1.8, linestyle="--", zorder=3,
            alpha=0.8)
    ax.scatter(frente["accuracy"], frente["efficiency"],
               s=70, color=COR_PARETO, edgecolor="white", linewidth=1.2,
               zorder=4, label=f"Frente de Pareto (n={len(frente)})")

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

    ax.legend(loc="lower left", frameon=True, fontsize=9, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(arquivo_saida, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"OK: {arquivo_saida}")


# ============================================================
# MNIST
# ============================================================
df_mnist = carrega_multi(BASE / "csv_multi_final.csv")
frente_mnist = pareto_front(df_mnist)
print(f"MNIST  - trials válidos: {len(df_mnist)} | Pareto: {len(frente_mnist)}")
plota_pareto(
    df_mnist, frente_mnist,
    "Frente de Pareto — MNIST (NSGA-II)",
    BASE / "grafico_pareto_mnist.png",
)

# ============================================================
# STL-10
# ============================================================
df_stl = carrega_multi(BASE / "csv_multi_stl.csv")
frente_stl = pareto_front(df_stl)
print(f"STL-10 - trials válidos: {len(df_stl)} | Pareto: {len(frente_stl)}")
plota_pareto(
    df_stl, frente_stl,
    "Frente de Pareto — STL-10 (NSGA-II)",
    BASE / "grafico_pareto_stl10.png",
)
