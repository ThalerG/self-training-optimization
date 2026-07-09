"""
Análise de convergência de configurações: NSGA-II vs TPE
Quais configs cada método preferiu? Convergem para o mesmo lugar?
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

df_mono = df_mono_raw[df_mono_raw["State"] == "COMPLETE"].copy()
df_mono["accuracy"] = 1.0 - df_mono["Value"]
df_mono["efficiency"] = pd.to_numeric(df_mono["UserAttribute eficiencia_dados"], errors="coerce")
df_mono = df_mono[(df_mono["Value"] != np.inf) & (df_mono["accuracy"] >= 0.12)]

# Parâmetros de interesse
cat_params = ["Param batch_size", "Param use_block4", "Param optimizer"]
cont_params = ["Param threshold_fixo", "Param n_epochs", "Param lr", "Param dropout_conv",
               "Param dropout_fc", "Param weight_decay",
               "Param n_filters1", "Param n_filters2", "Param n_filters3",
               "Param n_fc1", "Param n_fc2"]

# ============================================================
# 1. DISTRIBUIÇÃO DOS PARÂMETROS CATEGÓRICOS
# ============================================================
print("=" * 70)
print("1. PARÂMETROS CATEGÓRICOS — DISTRIBUIÇÃO")
print("=" * 70)

for p in cat_params:
    print(f"\n  {p}:")
    dist_m = df_multi[p].value_counts(normalize=True).sort_index()
    dist_s = df_mono[p].value_counts(normalize=True).sort_index()
    all_vals = sorted(set(dist_m.index) | set(dist_s.index))
    print(f"    {'Valor':<12} {'Multi':>8} {'Mono':>8} {'Diff':>8}")
    for v in all_vals:
        pm = dist_m.get(v, 0)
        ps = dist_s.get(v, 0)
        print(f"    {str(v):<12} {pm:>7.1%} {ps:>7.1%} {pm-ps:>+7.1%}")

# ============================================================
# 2. PARÂMETROS CONTÍNUOS — ESTATÍSTICAS
# ============================================================
print("\n" + "=" * 70)
print("2. PARÂMETROS CONTÍNUOS — DISTRIBUIÇÃO")
print("=" * 70)

for p in cont_params:
    if p not in df_multi.columns or p not in df_mono.columns:
        continue
    vm = df_multi[p].dropna()
    vs = df_mono[p].dropna()
    if len(vm) == 0 or len(vs) == 0:
        continue

    u_stat, p_val = stats.mannwhitneyu(vm, vs, alternative="two-sided")
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else ""))

    print(f"\n  {p}: {sig}")
    print(f"    {'':12} {'Multi':>10} {'Mono':>10} {'Diff':>10}")
    print(f"    {'Média':12} {vm.mean():>10.4f} {vs.mean():>10.4f} {vm.mean()-vs.mean():>+10.4f}")
    print(f"    {'Mediana':12} {vm.median():>10.4f} {vs.median():>10.4f} {vm.median()-vs.median():>+10.4f}")
    print(f"    {'Std':12} {vm.std():>10.4f} {vs.std():>10.4f}")
    print(f"    {'Min':12} {vm.min():>10.4f} {vs.min():>10.4f}")
    print(f"    {'Max':12} {vm.max():>10.4f} {vs.max():>10.4f}")
    print(f"    p-value: {p_val:.6f}")

# ============================================================
# 3. ARQUITETURA CNN — CONFIGURAÇÕES MAIS FREQUENTES
# ============================================================
print("\n" + "=" * 70)
print("3. ARQUITETURAS CNN MAIS FREQUENTES")
print("=" * 70)

arch_cols = ["Param n_filters1", "Param n_filters2", "Param n_filters3", "Param n_fc1", "Param n_fc2", "Param use_block4"]

def arch_string(row):
    f1 = int(row["Param n_filters1"])
    f2 = int(row["Param n_filters2"])
    f3 = int(row["Param n_filters3"])
    fc1 = int(row["Param n_fc1"])
    fc2 = int(row["Param n_fc2"])
    b4 = row["Param use_block4"]
    f4 = int(row["Param n_filters4"]) if b4 and pd.notna(row.get("Param n_filters4")) else None
    if f4:
        return f"Conv[{f1},{f2},{f3},{f4}] FC[{fc1},{fc2}]"
    return f"Conv[{f1},{f2},{f3}] FC[{fc1},{fc2}]"

df_multi["arch"] = df_multi.apply(arch_string, axis=1)
df_mono["arch"] = df_mono.apply(arch_string, axis=1)

print("\n  Top-10 arquiteturas MULTI:")
for arch, count in df_multi["arch"].value_counts().head(10).items():
    pct = count / len(df_multi) * 100
    acc_mean = df_multi.loc[df_multi["arch"] == arch, "accuracy"].mean()
    print(f"    {arch:<40} n={count:3d} ({pct:5.1f}%)  acc={acc_mean:.4f}")

print("\n  Top-10 arquiteturas MONO:")
for arch, count in df_mono["arch"].value_counts().head(10).items():
    pct = count / len(df_mono) * 100
    acc_mean = df_mono.loc[df_mono["arch"] == arch, "accuracy"].mean()
    print(f"    {arch:<40} n={count:3d} ({pct:5.1f}%)  acc={acc_mean:.4f}")

# ============================================================
# 4. CONFIG COMPLETA DOS TOP-10 — COMPARAÇÃO LADO A LADO
# ============================================================
print("\n" + "=" * 70)
print("4. CONFIG COMPLETA — TOP-10 DE CADA")
print("=" * 70)

all_params = ["Param batch_size", "Param optimizer", "Param threshold_fixo",
              "Param n_epochs", "Param lr", "Param dropout_conv", "Param dropout_fc",
              "Param weight_decay", "Param use_block4",
              "Param n_filters1", "Param n_filters2", "Param n_filters3",
              "Param n_fc1", "Param n_fc2"]

top10_m = df_multi.nlargest(10, "accuracy")
top10_s = df_mono.nlargest(10, "accuracy")

print("\n  Médias dos parâmetros nos TOP-10:")
print(f"    {'Parâmetro':<25} {'Multi':>12} {'Mono':>12} {'Concordam?':>12}")
print(f"    {'-'*25} {'-'*12} {'-'*12} {'-'*12}")

for p in all_params:
    vm = top10_m[p]
    vs = top10_s[p]
    try:
        mean_m = pd.to_numeric(vm, errors="coerce").mean()
        mean_s = pd.to_numeric(vs, errors="coerce").mean()
        if pd.isna(mean_m) or pd.isna(mean_s):
            raise ValueError
        param_range = max(pd.to_numeric(df_multi[p], errors="coerce").max(),
                          pd.to_numeric(df_mono[p], errors="coerce").max()) - \
                      min(pd.to_numeric(df_multi[p], errors="coerce").min(),
                          pd.to_numeric(df_mono[p], errors="coerce").min())
        if param_range > 0:
            rel_diff = abs(mean_m - mean_s) / param_range
            same = "✅" if rel_diff < 0.2 else "❌"
        else:
            same = "✅"
        print(f"    {p:<25} {mean_m:>12.4f} {mean_s:>12.4f} {same:>12}")
    except (ValueError, TypeError):
        mode_m = vm.mode().iloc[0] if len(vm.mode()) > 0 else "?"
        mode_s = vs.mode().iloc[0] if len(vs.mode()) > 0 else "?"
        same = "✅" if str(mode_m) == str(mode_s) else "❌"
        print(f"    {p:<25} {str(mode_m):>12} {str(mode_s):>12} {same:>12}")

# ============================================================
# 5. CONVERGÊNCIA TEMPORAL — configs mudam ao longo dos trials?
# ============================================================
print("\n" + "=" * 70)
print("5. EVOLUÇÃO TEMPORAL — como cada método explora ao longo dos trials")
print("=" * 70)

# Dividir em quartis temporais
for label, df, name in [("MULTI", df_multi, "multi"), ("MONO", df_mono, "mono")]:
    print(f"\n  --- {label} ---")
    n = len(df)
    quartile_size = n // 4
    quartiles = {
        "Q1 (1-50)": df.iloc[:quartile_size],
        "Q2 (51-100)": df.iloc[quartile_size:2*quartile_size],
        "Q3 (101-150)": df.iloc[2*quartile_size:3*quartile_size],
        "Q4 (151-200)": df.iloc[3*quartile_size:],
    }

    key_params = ["Param threshold_fixo", "Param batch_size", "Param n_epochs", "Param lr"]
    print(f"    {'Quartil':<16}", end="")
    for p in key_params:
        short = p.replace("Param ", "")
        print(f" {short:>12}", end="")
    print(f" {'acc_média':>10}")

    for q_name, q_df in quartiles.items():
        print(f"    {q_name:<16}", end="")
        for p in key_params:
            if q_df[p].dtype == object or q_df[p].dtype == bool:
                print(f" {str(q_df[p].mode().iloc[0]):>12}", end="")
            else:
                print(f" {q_df[p].mean():>12.4f}", end="")
        print(f" {q_df['accuracy'].mean():>10.4f}")

# ============================================================
# 6. RESUMO: CONVERGÊNCIA DE CONFIGS
# ============================================================
print("\n" + "=" * 70)
print("6. RESUMO — CONVERGÊNCIA DE CONFIGURAÇÕES")
print("=" * 70)

# Contar concordâncias
agreements = []
disagreements = []

checks = [
    ("batch_size", top10_m["Param batch_size"].mode().iloc[0], top10_s["Param batch_size"].mode().iloc[0]),
    ("optimizer", top10_m["Param optimizer"].mode().iloc[0], top10_s["Param optimizer"].mode().iloc[0]),
    ("use_block4", top10_m["Param use_block4"].mode().iloc[0], top10_s["Param use_block4"].mode().iloc[0]),
    ("n_epochs", f"{top10_m['Param n_epochs'].mean():.0f}", f"{top10_s['Param n_epochs'].mean():.0f}"),
    ("threshold", f"{top10_m['Param threshold_fixo'].mean():.3f}", f"{top10_s['Param threshold_fixo'].mean():.3f}"),
    ("n_filters1", f"{top10_m['Param n_filters1'].mode().iloc[0]}", f"{top10_s['Param n_filters1'].mode().iloc[0]}"),
    ("n_filters2", f"{top10_m['Param n_filters2'].mode().iloc[0]}", f"{top10_s['Param n_filters2'].mode().iloc[0]}"),
    ("n_filters3", f"{top10_m['Param n_filters3'].mode().iloc[0]}", f"{top10_s['Param n_filters3'].mode().iloc[0]}"),
    ("n_fc1", f"{top10_m['Param n_fc1'].mode().iloc[0]}", f"{top10_s['Param n_fc1'].mode().iloc[0]}"),
    ("n_fc2", f"{top10_m['Param n_fc2'].mode().iloc[0]}", f"{top10_s['Param n_fc2'].mode().iloc[0]}"),
]

print(f"\n  {'Parâmetro':<15} {'NSGA-II':>12} {'TPE':>12} {'Status':>10}")
print(f"  {'-'*15} {'-'*12} {'-'*12} {'-'*10}")
for name, val_m, val_s in checks:
    same = "✅ IGUAL" if str(val_m) == str(val_s) else "❌ DIFERE"
    print(f"  {name:<15} {str(val_m):>12} {str(val_s):>12} {same:>10}")

n_agree = sum(1 for _, vm, vs in checks if str(vm) == str(vs))
n_total = len(checks)
print(f"\n  Concordância: {n_agree}/{n_total} parâmetros ({n_agree/n_total*100:.0f}%)")

# Top config de cada
print(f"\n  --- PERFIL DO TRIAL ÓTIMO ---")
best_m = df_multi.loc[df_multi["accuracy"].idxmax()]
best_s = df_mono.loc[df_mono["accuracy"].idxmax()]

print(f"\n  {'Parâmetro':<20} {'Melhor MULTI':>15} {'Melhor MONO':>15}")
print(f"  {'-'*20} {'-'*15} {'-'*15}")
for p in all_params:
    vm = best_m[p]
    vs = best_s[p]
    if isinstance(vm, float):
        print(f"  {p.replace('Param ',''):<20} {vm:>15.4f} {vs:>15.4f}")
    else:
        print(f"  {p:<20} {str(vm):>15} {str(vs):>15}")
print(f"  {'accuracy':<20} {best_m['accuracy']:>15.4f} {best_s['accuracy']:>15.4f}")
print(f"  {'efficiency':<20} {best_m['efficiency']:>15.4f} {best_s.get('efficiency', float('nan')):>15.4f}")
