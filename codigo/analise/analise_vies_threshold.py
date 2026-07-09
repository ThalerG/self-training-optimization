"""
Investigação: se usar mais dados = mais acurácia, por que o multi não converge mais rápido?
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "resultados" / "csv"
df_multi_raw = pd.read_csv(BASE / "csv_multi_stl.csv")
df_mono_raw = pd.read_csv(BASE / "csv_mono_obj_stl.csv")

# Limpeza (mesma da análise anterior)
df_multi = df_multi_raw[df_multi_raw["State"] == "COMPLETE"].copy()
df_multi["accuracy"] = 1.0 - df_multi["Objective 0"]
df_multi["efficiency"] = 1.0 - df_multi["Objective 1"]
df_multi = df_multi[(df_multi["Objective 0"] < 1.0) & (df_multi["accuracy"] >= 0.12)]

df_mono = df_mono_raw[df_mono_raw["State"] == "COMPLETE"].copy()
df_mono["accuracy"] = 1.0 - df_mono["Value"]
df_mono["efficiency"] = pd.to_numeric(df_mono["UserAttribute eficiencia_dados"], errors="coerce")
df_mono = df_mono[(df_mono["Value"] != np.inf) & (df_mono["accuracy"] >= 0.12)]

print("=" * 70)
print("POR QUE O MULTI NÃO CONVERGE MAIS RÁPIDO?")
print("=" * 70)

# ============================================================
# 1. A correlação é ENTRE trials, não DENTRO de um trial
# ============================================================
print("\n" + "-" * 50)
print("1. CORRELAÇÃO ENTRE TRIALS: threshold → acurácia")
print("-" * 50)

# No MULTI: threshold baixo → mais dados → mais acurácia?
corr_thr_acc_multi, p_m = stats.spearmanr(df_multi["Param threshold_fixo"], df_multi["accuracy"])
corr_thr_acc_mono, p_s = stats.spearmanr(df_mono["Param threshold_fixo"], df_mono["accuracy"])

print(f"  Multi — correlação threshold → acurácia: r={corr_thr_acc_multi:.4f} (p={p_m:.6f})")
print(f"  Mono  — correlação threshold → acurácia: r={corr_thr_acc_mono:.4f} (p={p_s:.6f})")

# Correlação eficiência → acurácia
corr_eff_acc_multi, _ = stats.spearmanr(df_multi["efficiency"], df_multi["accuracy"])
corr_eff_acc_mono, _ = stats.spearmanr(
    df_mono["efficiency"].dropna(),
    df_mono.loc[df_mono["efficiency"].notna(), "accuracy"]
)
print(f"\n  Multi — correlação eficiência → acurácia: r={corr_eff_acc_multi:.4f}")
print(f"  Mono  — correlação eficiência → acurácia: r={corr_eff_acc_mono:.4f}")

# ============================================================
# 2. Acurácia média por FAIXA de threshold
# ============================================================
print("\n" + "-" * 50)
print("2. ACURÁCIA MÉDIA POR FAIXA DE THRESHOLD")
print("-" * 50)

bins = [(0.30, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.75), (0.75, 0.95)]
print(f"\n  {'Faixa':<12} {'Multi (n, acc)':<25} {'Mono (n, acc)':<25}")
print(f"  {'-'*12} {'-'*25} {'-'*25}")
for lo, hi in bins:
    mask_m = (df_multi["Param threshold_fixo"] >= lo) & (df_multi["Param threshold_fixo"] < hi)
    mask_s = (df_mono["Param threshold_fixo"] >= lo) & (df_mono["Param threshold_fixo"] < hi)

    n_m = mask_m.sum()
    n_s = mask_s.sum()
    acc_m = df_multi.loc[mask_m, "accuracy"].mean() if n_m > 0 else float("nan")
    acc_s = df_mono.loc[mask_s, "accuracy"].mean() if n_s > 0 else float("nan")
    eff_m = df_multi.loc[mask_m, "efficiency"].mean() if n_m > 0 else float("nan")
    eff_s = df_mono.loc[mask_s, "efficiency"].mean() if n_s > 0 else float("nan")

    print(f"  [{lo:.2f},{hi:.2f})  n={n_m:3d} acc={acc_m:.4f} eff={eff_m:.4f}   "
          f"n={n_s:3d} acc={acc_s:.4f} eff={eff_s:.4f}")

# ============================================================
# 3. Comparação JUSTA: mesma faixa de threshold
# ============================================================
print("\n" + "-" * 50)
print("3. COMPARAÇÃO JUSTA: multi vs mono NA MESMA FAIXA de threshold")
print("-" * 50)

# Faixa onde multi concentra (0.30-0.45)
mask_m_low = (df_multi["Param threshold_fixo"] >= 0.30) & (df_multi["Param threshold_fixo"] < 0.45)
mask_s_low = (df_mono["Param threshold_fixo"] >= 0.30) & (df_mono["Param threshold_fixo"] < 0.45)

acc_m_low = df_multi.loc[mask_m_low, "accuracy"]
acc_s_low = df_mono.loc[mask_s_low, "accuracy"]

print(f"\n  Faixa [0.30, 0.45) — zona preferida do multi:")
print(f"    Multi: n={len(acc_m_low)}, acc média={acc_m_low.mean():.4f}, melhor={acc_m_low.max():.4f}")
print(f"    Mono:  n={len(acc_s_low)}, acc média={acc_s_low.mean():.4f}, melhor={acc_s_low.max():.4f}")
if len(acc_m_low) > 10 and len(acc_s_low) > 10:
    u, p = stats.mannwhitneyu(acc_m_low, acc_s_low, alternative="two-sided")
    print(f"    Mann-Whitney p={p:.6f}")

# Faixa onde mono explora mais (0.45-0.60)
mask_m_mid = (df_multi["Param threshold_fixo"] >= 0.45) & (df_multi["Param threshold_fixo"] < 0.60)
mask_s_mid = (df_mono["Param threshold_fixo"] >= 0.45) & (df_mono["Param threshold_fixo"] < 0.60)

acc_m_mid = df_multi.loc[mask_m_mid, "accuracy"]
acc_s_mid = df_mono.loc[mask_s_mid, "accuracy"]

print(f"\n  Faixa [0.45, 0.60) — zona preferida do mono:")
print(f"    Multi: n={len(acc_m_mid)}, acc média={acc_m_mid.mean():.4f}, melhor={acc_m_mid.max():.4f}")
print(f"    Mono:  n={len(acc_s_mid)}, acc média={acc_s_mid.mean():.4f}, melhor={acc_s_mid.max():.4f}")
if len(acc_m_mid) > 5 and len(acc_s_mid) > 5:
    u, p = stats.mannwhitneyu(acc_m_mid, acc_s_mid, alternative="two-sided")
    print(f"    Mann-Whitney p={p:.6f}")

# ============================================================
# 4. Onde está o PICO de acurácia por threshold?
# ============================================================
print("\n" + "-" * 50)
print("4. PICO DE ACURÁCIA vs THRESHOLD (janela deslizante)")
print("-" * 50)

# Combinar ambos para ver o padrão geral
all_thr = np.concatenate([df_multi["Param threshold_fixo"].values, df_mono["Param threshold_fixo"].values])
all_acc = np.concatenate([df_multi["accuracy"].values, df_mono["accuracy"].values])
all_method = np.array(["multi"] * len(df_multi) + ["mono"] * len(df_mono))

# Janela deslizante de 0.05
print(f"\n  {'Centro':<8} {'N total':<8} {'Acc média':<10} {'Melhor':<8}")
for center in np.arange(0.325, 0.925, 0.05):
    mask = (all_thr >= center - 0.05) & (all_thr < center + 0.05)
    if mask.sum() >= 5:
        print(f"  {center:.3f}   {mask.sum():<8} {all_acc[mask].mean():.4f}    {all_acc[mask].max():.4f}")

# ============================================================
# 5. O multi usa MAIS dados — mas de que qualidade?
# ============================================================
print("\n" + "-" * 50)
print("5. EFICIÊNCIA vs QUALIDADE: o paradoxo")
print("-" * 50)

# Top-20 trials de cada com seus thresholds e eficiências
top20_multi = df_multi.nlargest(20, "accuracy")
top20_mono = df_mono.nlargest(20, "accuracy")

print(f"\n  Top-20 MULTI:")
print(f"    Threshold médio: {top20_multi['Param threshold_fixo'].mean():.4f}")
print(f"    Eficiência média: {top20_multi['efficiency'].mean():.4f}")
print(f"    Acurácia média: {top20_multi['accuracy'].mean():.4f}")

print(f"\n  Top-20 MONO:")
print(f"    Threshold médio: {top20_mono['Param threshold_fixo'].mean():.4f}")
print(f"    Eficiência média: {top20_mono['efficiency'].mean():.4f}")
print(f"    Acurácia média: {top20_mono['accuracy'].mean():.4f}")

print(f"\n  Diferença de threshold top-20: "
      f"{top20_mono['Param threshold_fixo'].mean() - top20_multi['Param threshold_fixo'].mean():+.4f} "
      f"(mono usa threshold MAIS ALTO)")
print(f"  Diferença de eficiência top-20: "
      f"{top20_mono['efficiency'].mean() - top20_multi['efficiency'].mean():+.4f}")
print(f"  Diferença de acurácia top-20: "
      f"{top20_mono['accuracy'].mean() - top20_multi['accuracy'].mean():+.4f}")

# ============================================================
# 6. Quantos trials o mono explorou na zona de threshold baixo?
#    E mesmo lá, ele performa melhor?
# ============================================================
print("\n" + "-" * 50)
print("6. MONO NA ZONA DO MULTI: threshold < 0.40")
print("-" * 50)

mask_m = df_multi["Param threshold_fixo"] < 0.40
mask_s = df_mono["Param threshold_fixo"] < 0.40

print(f"  Multi com threshold < 0.40: {mask_m.sum()} trials, acc média = {df_multi.loc[mask_m, 'accuracy'].mean():.4f}")
print(f"  Mono  com threshold < 0.40: {mask_s.sum()} trials, acc média = {df_mono.loc[mask_s, 'accuracy'].mean():.4f}")

if mask_m.sum() > 10 and mask_s.sum() > 10:
    u, p = stats.mannwhitneyu(
        df_multi.loc[mask_m, "accuracy"],
        df_mono.loc[mask_s, "accuracy"],
        alternative="two-sided"
    )
    print(f"  Mann-Whitney (threshold < 0.40): p={p:.6f}")
    print(f"  → Mesmo na zona preferida do multi, {'mono' if df_mono.loc[mask_s, 'accuracy'].mean() > df_multi.loc[mask_m, 'accuracy'].mean() else 'multi'} tem acurácia maior")

# ============================================================
# 7. O que o mono descobriu que o multi não conseguiu?
# ============================================================
print("\n" + "-" * 50)
print("7. BATCH SIZE NOS TOP TRIALS — achado surpresa")
print("-" * 50)

print(f"  Top-10 MULTI — batch_size: {top20_multi.head(10)['Param batch_size'].value_counts().to_dict()}")
print(f"  Top-10 MONO  — batch_size: {top20_mono.head(10)['Param batch_size'].value_counts().to_dict()}")

# Acurácia por batch size
for bs in [64, 128, 256]:
    mask_m = df_multi["Param batch_size"] == bs
    mask_s = df_mono["Param batch_size"] == bs
    if mask_m.sum() > 0 and mask_s.sum() > 0:
        print(f"\n  batch_size={bs}:")
        print(f"    Multi: n={mask_m.sum()}, acc={df_multi.loc[mask_m, 'accuracy'].mean():.4f}")
        print(f"    Mono:  n={mask_s.sum()}, acc={df_mono.loc[mask_s, 'accuracy'].mean():.4f}")

# ============================================================
# 8. RESUMO DA RESPOSTA
# ============================================================
print("\n" + "=" * 70)
print("RESUMO: POR QUE MAIS DADOS ≠ MAIS ACURÁCIA NO MULTI")
print("=" * 70)

print("""
  A correlação positiva acc↔eff é ENTRE TRIALS, não causal.

  O que acontece:
  1. Configs boas (bom LR, boas camadas, bom optimizer) → acurácia alta
  2. Configs boas TAMBÉM produzem pseudo-labels confiáveis → usa mais dados
  3. Portanto: acc alta E eff alta são CONSEQUÊNCIAS da mesma causa (boa config)

  O MULTI interpreta isso ao contrário:
  - "Usar mais dados → mais acurácia" (confunde correlação com causação)
  - Então empurra threshold para baixo para maximizar eficiência
  - Mas threshold baixo = aceitar pseudo-labels de baixa confiança = RUÍDO

  O MONO não tem esse viés:
  - Explora livremente todo o espaço de threshold
  - Descobre que threshold ~0.45-0.50 é o sweet spot
  - Aceita bastante dado MAS filtra os piores pseudo-labels

  Em resumo: a correlação é ESPÚRIA do ponto de vista causal.
  Usar mais dados não CAUSA mais acurácia — ambas são efeitos de boa config.
  O 2º objetivo engana o NSGA-II com esta ilusão.
""")
