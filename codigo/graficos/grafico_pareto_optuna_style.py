"""
Frentes de Pareto no ESTILO DASHBOARD DO OPTUNA — MNIST e STL-10.
Eixos = objetivos minimizados (1 - eficiência) × (1 - acurácia), colormap
azul por número do trial, frente de Pareto destacada em vermelho.
Janelas matplotlib INTERATIVAS (toolbar com zoom/pan/salvar).

Como rodar no VSCode (PowerShell):
    cd "caminho/para/pfc-auto-treinamento"
    python grafico_pareto_optuna_style.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

COR_GRID = "#D7DBE0"
COR_GRAFITE = "#1F2A44"
COR_PARETO = "#C0392B"  # vermelho (igual dashboard Optuna)


def carrega_multi(caminho_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(caminho_csv)
    df = df[df["State"] == "COMPLETE"].copy()
    df = df[df["Objective 0"] < 1.0].copy()  # remove sentinelas
    df["obj0"] = pd.to_numeric(df["Objective 0"], errors="coerce")
    df["obj1"] = pd.to_numeric(df["Objective 1"], errors="coerce")
    df = df.dropna(subset=["obj0", "obj1"]).sort_values("Number").reset_index(drop=True)
    # remapeia para ordem ordinal entre os válidos (1..N) para o colormap
    df["trial_ordinal"] = np.arange(1, len(df) + 1)
    return df


def pareto_front_min(df: pd.DataFrame) -> pd.DataFrame:
    """Frente de Pareto MINIMIZANDO obj0 e obj1."""
    pontos = df[["obj0", "obj1"]].to_numpy()
    n = len(pontos)
    dominado = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominado[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            # j domina i se ambos <= e pelo menos um <
            if (pontos[j, 0] <= pontos[i, 0]
                    and pontos[j, 1] <= pontos[i, 1]
                    and (pontos[j, 0] < pontos[i, 0]
                         or pontos[j, 1] < pontos[i, 1])):
                dominado[i] = True
                break
    return df[~dominado].sort_values("obj1").reset_index(drop=True)


def plota_pareto_optuna(df: pd.DataFrame, frente: pd.DataFrame,
                         titulo: str, num_figura: int) -> None:
    fig, ax = plt.subplots(num=num_figura, figsize=(11, 6.5))
    fig.canvas.manager.set_window_title(titulo)

    # eixo X = Objective 1 (= 1 - eficiência), eixo Y = Objective 0 (= 1 - acurácia)
    # mesma convenção do dashboard do Optuna no print enviado
    sc = ax.scatter(
        df["obj1"], df["obj0"],
        c=df["trial_ordinal"], cmap="Blues",
        vmin=1, vmax=len(df),
        s=35, alpha=0.85, edgecolor="white", linewidth=0.4,
        zorder=2, label=None,
    )

    # linha tracejada leve conectando os pontos da frente de Pareto
    ax.plot(
        frente["obj1"], frente["obj0"],
        color=COR_PARETO, linewidth=1.2, linestyle="--",
        alpha=0.6, zorder=3,
    )

    # frente de Pareto em vermelho
    ax.scatter(
        frente["obj1"], frente["obj0"],
        s=90, color=COR_PARETO, edgecolor="white", linewidth=1.2,
        zorder=4, label=f"Frente de Pareto (n={len(frente)})",
    )

    # anções: acurácia e eficiência ao lado de cada ponto da frente
    for _, row in frente.iterrows():
        acc = 1.0 - row["obj0"]
        ef = 1.0 - row["obj1"]
        ax.annotate(
            f"acc={acc:.6f}\nef={ef:.6f}",
            (row["obj1"], row["obj0"]),
            xytext=(8, 8), textcoords="offset points",
            fontsize=8.5, color=COR_GRAFITE,
            bbox=dict(facecolor="white", edgecolor="#cccccc",
                      boxstyle="round,pad=0.25", alpha=0.92),
            zorder=5,
        )

    ax.set_title(titulo, fontsize=13, weight="bold",
                 color=COR_GRAFITE, pad=10)
    ax.set_xlabel("Objective 1  (= 1 − eficiência)", fontsize=11, color=COR_GRAFITE)
    ax.set_ylabel("Objective 0  (= 1 − acurácia)", fontsize=11, color=COR_GRAFITE)

    ax.grid(True, linestyle=":", linewidth=0.7, color=COR_GRID, zorder=1)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(COR_GRAFITE)
    ax.tick_params(colors=COR_GRAFITE)

    cbar = plt.colorbar(sc, ax=ax, label="Trial válido (1..N)")
    cbar.outline.set_visible(False)

    ax.legend(loc="upper right", frameon=True, fontsize=10, framealpha=0.95)
    plt.tight_layout()


# ============ MNIST ============
df_mnist = carrega_multi(BASE / "csv_multi_final.csv")
frente_mnist = pareto_front_min(df_mnist)
print(f"MNIST  - trials válidos: {len(df_mnist)} | Pareto: {len(frente_mnist)}")
print(frente_mnist[["trial_ordinal", "obj0", "obj1"]])
plota_pareto_optuna(
    df_mnist, frente_mnist,
    "Frente de Pareto — MNIST (NSGA-II)",
    num_figura=1,
)

# ============ STL-10 ============
df_stl = carrega_multi(BASE / "csv_multi_stl.csv")
frente_stl = pareto_front_min(df_stl)
print(f"\nSTL-10 - trials válidos: {len(df_stl)} | Pareto: {len(frente_stl)}")
print(frente_stl[["trial_ordinal", "obj0", "obj1"]])
plota_pareto_optuna(
    df_stl, frente_stl,
    "Frente de Pareto — STL-10 (NSGA-II)",
    num_figura=2,
)

print(
    "\nDuas janelas abertas — use a toolbar (lupa = zoom, mão = pan, "
    "disquete = salvar PNG da vista atual). Feche as duas para encerrar."
)
plt.show()
