"""
Hipótese: redes maiores favorecem eficiência (uso de amostras) mas pioram acurácia?
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "resultados" / "csv"
df_multi_raw = pd.read_csv(BASE / "csv_multi_stl.csv")
df_mono_raw = pd.read_csv(BASE / "csv_mono_obj_stl.csv")

# Limpeza
df_multi = df_multi_raw[df_multi_raw["State"] == "COMPLETE"].copy()
df_multi["accuracy"] = 1.0 - df_multi["Objective 0"]
df_multi["efficiency"] = 1.0 - df_multi["Objective 1"]
df_multi = df_multi[(df_multi["Objective 0"] < 1.0) & (df_multi["accuracy"] >= 0.12)]
df_multi["method"] = "multi"

df_mono = df_mono_raw[df_mono_raw["State"] == "COMPLETE"].copy()
df_mono["accuracy"] = 1.0 - df_mono["Value"]
df_mono["efficiency"] = pd.to_numeric(df_mono["UserAttribute eficiencia_dados"], errors="coerce")
df_mono = df_mono[(df_mono["Value"] != np.inf) & (df_mono["accuracy"] >= 0.12)]
df_mono["method"] = "mono"

# Calcular "tamanho da rede" como proxy
def calc_network_size(df):
    """Proxy do tamanho da rede: soma de parâmetros das camadas."""
    f1 = df["Param n_filters1"].values
    f2 = df["Param n_filters2"].values
    f3 = df["Param n_filters3"].values
    fc1 = df["Param n_fc1"].values
    fc2 = df["Param n_fc2"].values
    b4 = df["Param use_block4"].values
    f4 = df["Param n_filters4"].fillna(0).values

    # Parâmetros conv aproximados (kernel 3x3, 2 convs por bloco)
    # Bloco 1: 3*3*3*f1*2 (input RGB)
    # Bloco 2: 3*3*f1*f2*2
    # Bloco 3: 3*3*f2*f3*2
    # Bloco 4 (se ativo): 3*3*f3*f4*2
    conv_params = (3*3*3*f1*2 + 3*3*f1*f2*2 + 3*3*f2*f3*2)
    conv_params_b4 = np.where(b4, 3*3*f3*f4*2, 0)

    # FC params: último_feature_map * fc1 + fc1*fc2 + fc2*10
    # Simplificado: fc1 + fc1*fc2 + fc2*10 (feature map size depende de pooling)
    fc_params = fc1 * fc2 + fc2 * 10

    total = conv_params + conv_params_b4 + fc_params
    return total

df_multi["net_size"] = calc_network_size(df_multi)
df_mono["net_size"] = calc_network_size(df_mono)

# Categorizar tamanho
for df in [df_multi, df_mono]:
    q33 = df["net_size"].quantile(0.33)
    q66 = df["net_size"].quantile(0.66)
    df["size_cat"] = pd.cut(df["net_size"], bins=[0, q33, q66, float("inf")],
                            labels=["pequena", "média", "grande"])

# ============================================================
# 1. Tamanho da rede vs ambos objetivos
# ============================================================
print("=" * 70)
print("1. TAMANHO DA REDE vs ACURÁCIA e EFICIÊNCIA")
print("=" * 70)

for name, df in [("MULTI", df_multi), ("MONO", df_mono)]:
    corr_acc, p_acc = stats.spearmanr(df["net_size"], df["accuracy"])
    corr_eff, p_eff = stats.spearmanr(df["net_size"], df["efficiency"])

    print(f"\n  {name}:")
    print(f"    net_size → acurácia:   r={corr_acc:+.4f} (p={p_acc:.6f}) {'***' if p_acc<0.001 else ''}")
    print(f"    net_size → eficiência: r={corr_eff:+.4f} (p={p_eff:.6f}) {'***' if p_eff<0.001 else ''}")

# ============================================================
# 2. Acurácia e eficiência por categoria de tamanho
# ============================================================
print("\n" + "=" * 70)
print("2. MÉTRICAS POR CATEGORIA DE TAMANHO")
print("=" * 70)

for name, df in [("MULTI", df_multi), ("MONO", df_mono)]:
    print(f"\n  --- {name} ---")
    print(f"    {'Tamanho':<10} {'N':>4} {'Acc média':>10} {'Acc max':>10} {'Eff média':>10} {'Net size médio':>15}")
    for cat in ["pequena", "média", "grande"]:
        sub = df[df["size_cat"] == cat]
        if len(sub) == 0:
            continue
        print(f"    {cat:<10} {len(sub):>4} {sub['accuracy'].mean():>10.4f} "
              f"{sub['accuracy'].max():>10.4f} {sub['efficiency'].mean():>10.4f} "
              f"{sub['net_size'].mean():>15.0f}")

# ============================================================
# 3. Decomposição por componentes individuais
# ============================================================
print("\n" + "=" * 70)
print("3. CADA COMPONENTE DA REDE vs ACURÁCIA e EFICIÊNCIA")
print("=" * 70)

components = [
    ("n_filters1", "Param n_filters1"),
    ("n_filters2", "Param n_filters2"),
    ("n_filters3", "Param n_filters3"),
    ("n_fc1", "Param n_fc1"),
    ("n_fc2", "Param n_fc2"),
    ("use_block4", "Param use_block4"),
    ("batch_size", "Param batch_size"),
]

# Combinar para análise geral
df_all = pd.concat([df_multi, df_mono], ignore_index=True)

for comp_name, col in components:
    print(f"\n  --- {comp_name} ---")

    for method_name, df in [("MULTI", df_multi), ("MONO", df_mono), ("TODOS", df_all)]:
        vals = sorted(df[col].dropna().unique())
        if len(vals) <= 5:  # Categórico ou poucos valores
            parts = []
            for v in vals:
                sub = df[df[col] == v]
                parts.append(f"    {method_name} {comp_name}={v}: n={len(sub):3d}  "
                           f"acc={sub['accuracy'].mean():.4f}  eff={sub['efficiency'].mean():.4f}")
            print("\n".join(parts))
        else:
            corr_a, p_a = stats.spearmanr(df[col], df["accuracy"])
            corr_e, p_e = stats.spearmanr(df[col], df["efficiency"])
            print(f"    {method_name}: →acc r={corr_a:+.4f} (p={p_a:.4f})  →eff r={corr_e:+.4f} (p={p_e:.4f})")

# ============================================================
# 4. Controlando threshold: rede grande vs pequena
# ============================================================
print("\n" + "=" * 70)
print("4. CONTROLANDO THRESHOLD: rede grande vs pequena")
print("=" * 70)

# Usar todos os trials combinados para ter mais poder estatístico
df_all_low_thr = df_all[(df_all["Param threshold_fixo"] >= 0.30) & (df_all["Param threshold_fixo"] < 0.45)]

print(f"\n  Threshold fixo em [0.30, 0.45) — {len(df_all_low_thr)} trials:")
for cat in ["pequena", "média", "grande"]:
    sub = df_all_low_thr[df_all_low_thr["size_cat"] == cat]
    if len(sub) == 0:
        continue
    print(f"    Rede {cat:<10}: n={len(sub):3d}  acc={sub['accuracy'].mean():.4f}  "
          f"eff={sub['efficiency'].mean():.4f}  net_size={sub['net_size'].mean():.0f}")

df_all_mid_thr = df_all[(df_all["Param threshold_fixo"] >= 0.40) & (df_all["Param threshold_fixo"] < 0.55)]
print(f"\n  Threshold fixo em [0.40, 0.55) — {len(df_all_mid_thr)} trials:")
for cat in ["pequena", "média", "grande"]:
    sub = df_all_mid_thr[df_all_mid_thr["size_cat"] == cat]
    if len(sub) == 0:
        continue
    print(f"    Rede {cat:<10}: n={len(sub):3d}  acc={sub['accuracy'].mean():.4f}  "
          f"eff={sub['efficiency'].mean():.4f}  net_size={sub['net_size'].mean():.0f}")

# ============================================================
# 5. filters2: o divisor de águas (64 vs 128)
# ============================================================
print("\n" + "=" * 70)
print("5. n_filters2: O DIVISOR DE ÁGUAS (64 vs 128)")
print("=" * 70)

for name, df in [("MULTI", df_multi), ("MONO", df_mono), ("TODOS", df_all)]:
    for f2_val in [64, 128]:
        sub = df[df["Param n_filters2"] == f2_val]
        if len(sub) == 0:
            continue
        print(f"  {name} filters2={f2_val}: n={len(sub):3d}  "
              f"acc={sub['accuracy'].mean():.4f}  eff={sub['efficiency'].mean():.4f}  "
              f"melhor_acc={sub['accuracy'].max():.4f}")

# Controlando threshold: filters2=64 vs 128, threshold < 0.45
print(f"\n  Controlando threshold [0.30, 0.45):")
for name, df in [("MULTI", df_multi), ("MONO", df_mono)]:
    sub_thr = df[(df["Param threshold_fixo"] >= 0.30) & (df["Param threshold_fixo"] < 0.45)]
    for f2_val in [64, 128]:
        sub = sub_thr[sub_thr["Param n_filters2"] == f2_val]
        if len(sub) < 3:
            continue
        print(f"    {name} thr<0.45, f2={f2_val}: n={len(sub):3d}  "
              f"acc={sub['accuracy'].mean():.4f}  eff={sub['efficiency'].mean():.4f}")

# ============================================================
# 6. batch_size: 64 vs 128 — controlando outros fatores
# ============================================================
print("\n" + "=" * 70)
print("6. BATCH SIZE: 64 vs 128 — CONTROLADO")
print("=" * 70)

for name, df in [("MULTI", df_multi), ("MONO", df_mono), ("TODOS", df_all)]:
    for bs in [64, 128, 256]:
        sub = df[df["Param batch_size"] == bs]
        if len(sub) < 3:
            continue
        print(f"  {name} bs={bs}: n={len(sub):3d}  acc={sub['accuracy'].mean():.4f}  "
              f"eff={sub['efficiency'].mean():.4f}  melhor={sub['accuracy'].max():.4f}")

# Controlando: mesmo threshold E mesmo filters2
print(f"\n  Controlando threshold [0.30, 0.45) E filters2=64:")
for name, df in [("TODOS", df_all)]:
    sub_ctrl = df[(df["Param threshold_fixo"] >= 0.30) &
                  (df["Param threshold_fixo"] < 0.45) &
                  (df["Param n_filters2"] == 64)]
    for bs in [64, 128]:
        sub = sub_ctrl[sub_ctrl["Param batch_size"] == bs]
        if len(sub) < 3:
            continue
        print(f"    {name} bs={bs}: n={len(sub):3d}  acc={sub['accuracy'].mean():.4f}  eff={sub['efficiency'].mean():.4f}")

print(f"\n  Controlando threshold [0.40, 0.55) E filters2=64:")
for name, df in [("TODOS", df_all)]:
    sub_ctrl = df[(df["Param threshold_fixo"] >= 0.40) &
                  (df["Param threshold_fixo"] < 0.55) &
                  (df["Param n_filters2"] == 64)]
    for bs in [64, 128]:
        sub = sub_ctrl[sub_ctrl["Param batch_size"] == bs]
        if len(sub) < 3:
            continue
        print(f"    {name} bs={bs}: n={len(sub):3d}  acc={sub['accuracy'].mean():.4f}  eff={sub['efficiency'].mean():.4f}")

# ============================================================
# 7. RESUMO: a rede favorece eficiência ou acurácia?
# ============================================================
print("\n" + "=" * 70)
print("7. RESUMO")
print("=" * 70)

print("""
  Hipótese testada: redes maiores favorecem eficiência mas pioram acurácia?

  Evidências a verificar:
  1. Correlação net_size → eficiência: positiva? (rede grande = mais dados usados)
  2. Correlação net_size → acurácia: negativa? (rede grande = pior generalização)
  3. Se sim: o NSGA-II é atraído por redes grandes via 2º objetivo (eficiência)
     mesmo que isso prejudique o 1º objetivo (acurácia)
""")
