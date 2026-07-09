"""
Análise Comparativa STL-10: Multi-objetivo (NSGA-II) vs Mono-objetivo (TPE)
TCC — Self-training semi-supervisionado com Optuna
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

# ============================================================
# FASE 1 — Carregamento e Limpeza
# ============================================================

BASE = Path(__file__).resolve().parents[2] / "resultados" / "csv"
df_multi_raw = pd.read_csv(BASE / "csv_multi_stl.csv")
df_mono_raw = pd.read_csv(BASE / "csv_mono_obj_stl.csv")

print("=" * 70)
print("FASE 1 — LIMPEZA DOS DADOS")
print("=" * 70)

print(f"\n--- MULTI-OBJETIVO (bruto) ---")
print(f"Total de trials: {len(df_multi_raw)}")
print(f"Estados: {df_multi_raw['State'].value_counts().to_dict()}")

print(f"\n--- MONO-OBJETIVO (bruto) ---")
print(f"Total de trials: {len(df_mono_raw)}")
print(f"Estados: {df_mono_raw['State'].value_counts().to_dict()}")

# Filtrar apenas COMPLETE
df_multi_complete = df_multi_raw[df_multi_raw["State"] == "COMPLETE"].copy()
df_mono_complete = df_mono_raw[df_mono_raw["State"] == "COMPLETE"].copy()

# Converter objetivos para acurácia real
# Multi: Objective 0 = 1 - accuracy (minimizado)
df_multi_complete["accuracy"] = 1.0 - df_multi_complete["Objective 0"]
df_multi_complete["efficiency"] = 1.0 - df_multi_complete["Objective 1"]

# Mono: Value = 1 - accuracy (minimizado), inf = falha
df_mono_complete["accuracy"] = 1.0 - df_mono_complete["Value"]

# Descartar sentinelas: multi com Obj0=1.0 (acc=0), mono com Value=inf (acc=-inf)
df_multi_valid = df_multi_complete[
    (df_multi_complete["Objective 0"] < 1.0) &
    (df_multi_complete["accuracy"] >= 0.12)
].copy()

df_mono_valid = df_mono_complete[
    (df_mono_complete["Value"] != np.inf) &
    (df_mono_complete["accuracy"] >= 0.12)
].copy()

# Checar se há trials sem UserAttributes preenchidos (fase problemática)
multi_no_attrs = df_multi_valid["UserAttribute melhor_acuracia"].isna()
print(f"\n--- MULTI: trials COMPLETE mas sem UserAttributes: {multi_no_attrs.sum()} ---")
if multi_no_attrs.sum() > 0:
    print("  Esses trials serão DESCARTADOS (fase problemática)")
    problematic_trials = df_multi_valid[multi_no_attrs]["Number"].tolist()
    if len(problematic_trials) <= 20:
        print(f"  Trial numbers: {problematic_trials}")
    else:
        print(f"  Trial numbers (primeiros 20): {problematic_trials[:20]}...")
    df_multi_valid = df_multi_valid[~multi_no_attrs]

mono_no_attrs = df_mono_valid["UserAttribute melhor_acuracia"].isna()
print(f"\n--- MONO: trials COMPLETE mas sem UserAttributes: {mono_no_attrs.sum()} ---")
if mono_no_attrs.sum() > 0:
    df_mono_valid = df_mono_valid[~mono_no_attrs]

# Extrair eficiência do mono a partir de UserAttribute
if "UserAttribute eficiencia_dados" in df_mono_valid.columns:
    df_mono_valid["efficiency"] = pd.to_numeric(
        df_mono_valid["UserAttribute eficiencia_dados"], errors="coerce"
    )

print(f"\n--- RESULTADO DA LIMPEZA ---")
print(f"Multi válidos: {len(df_multi_valid)} (de {len(df_multi_raw)} brutos)")
print(f"Mono válidos:  {len(df_mono_valid)} (de {len(df_mono_raw)} brutos)")
print(f"Multi taxa sucesso: {len(df_multi_valid)/len(df_multi_raw)*100:.1f}%")
print(f"Mono taxa sucesso:  {len(df_mono_valid)/len(df_mono_raw)*100:.1f}%")

acc_multi = df_multi_valid["accuracy"].values
acc_mono = df_mono_valid["accuracy"].values

# ============================================================
# FASE 2 — Métricas Primárias (Acurácia)
# ============================================================

print("\n" + "=" * 70)
print("FASE 2 — MÉTRICAS PRIMÁRIAS (ACURÁCIA)")
print("=" * 70)

def summary_stats(arr, name):
    print(f"\n  {name}:")
    print(f"    N trials válidos: {len(arr)}")
    print(f"    Melhor:   {arr.max():.4f} ({arr.max()*100:.2f}%)")
    print(f"    Pior:     {arr.min():.4f} ({arr.min()*100:.2f}%)")
    print(f"    Média:    {arr.mean():.4f} ({arr.mean()*100:.2f}%)")
    print(f"    Mediana:  {np.median(arr):.4f} ({np.median(arr)*100:.2f}%)")
    print(f"    Std:      {arr.std():.4f}")
    print(f"    CV:       {arr.std()/arr.mean():.4f}")
    print(f"    P25:      {np.percentile(arr, 25):.4f}")
    print(f"    P75:      {np.percentile(arr, 75):.4f}")
    print(f"    P90:      {np.percentile(arr, 90):.4f}")

summary_stats(acc_multi, "MULTI-OBJETIVO")
summary_stats(acc_mono, "MONO-OBJETIVO")

# Teste Mann-Whitney U (não-paramétrico)
u_stat, p_value = stats.mannwhitneyu(acc_multi, acc_mono, alternative="two-sided")
n1, n2 = len(acc_multi), len(acc_mono)
rank_biserial = 1 - (2 * u_stat) / (n1 * n2)

# Cohen's d
pooled_std = np.sqrt((acc_multi.std()**2 + acc_mono.std()**2) / 2)
cohens_d = (acc_multi.mean() - acc_mono.mean()) / pooled_std if pooled_std > 0 else 0

print(f"\n  --- TESTE ESTATÍSTICO (acurácia) ---")
print(f"  Mann-Whitney U: {u_stat:.1f}")
print(f"  p-value: {p_value:.6f} {'✅ SIGNIFICATIVO' if p_value < 0.05 else '❌ NÃO significativo'} (α=0.05)")
print(f"  Rank-biserial r: {rank_biserial:.4f}")
print(f"  Cohen's d: {cohens_d:.4f} (multi - mono)")
print(f"  Interpretação d: ", end="")
d_abs = abs(cohens_d)
if d_abs < 0.2:
    print("efeito NEGLIGÍVEL")
elif d_abs < 0.5:
    print("efeito PEQUENO")
elif d_abs < 0.8:
    print("efeito MÉDIO")
else:
    print("efeito GRANDE")

diff = acc_multi.mean() - acc_mono.mean()
print(f"\n  Diferença média: {diff:+.4f} ({'multi' if diff > 0 else 'mono'} melhor)")
print(f"  Melhor trial: {'MULTI' if acc_multi.max() > acc_mono.max() else 'MONO'} "
      f"({max(acc_multi.max(), acc_mono.max()):.4f} vs {min(acc_multi.max(), acc_mono.max()):.4f})")

# ============================================================
# FASE 3 — 2º Objetivo (Eficiência de Dados)
# ============================================================

print("\n" + "=" * 70)
print("FASE 3 — EFICIÊNCIA DE DADOS (2º OBJETIVO)")
print("=" * 70)

eff_multi = df_multi_valid["efficiency"].values
eff_mono = df_mono_valid["efficiency"].dropna().values

summary_stats(eff_multi, "EFICIÊNCIA — MULTI")
if len(eff_mono) > 0:
    summary_stats(eff_mono, "EFICIÊNCIA — MONO")

# Correlação acurácia x eficiência
corr_multi, p_corr_multi = stats.spearmanr(acc_multi, eff_multi)
print(f"\n  --- CORRELAÇÃO ACURÁCIA ↔ EFICIÊNCIA ---")
print(f"  Multi (Spearman): r={corr_multi:.4f}, p={p_corr_multi:.6f}")
if len(eff_mono) > 0:
    corr_mono, p_corr_mono = stats.spearmanr(
        df_mono_valid["accuracy"].values[:len(eff_mono)], eff_mono
    )
    print(f"  Mono  (Spearman): r={corr_mono:.4f}, p={p_corr_mono:.6f}")

# Pareto front (multi)
def find_pareto(acc, eff):
    """Retorna máscara dos pontos Pareto-ótimos (maximizando ambos)."""
    n = len(acc)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if acc[j] >= acc[i] and eff[j] >= eff[i] and (acc[j] > acc[i] or eff[j] > eff[i]):
                is_pareto[i] = False
                break
    return is_pareto

pareto_mask = find_pareto(acc_multi, eff_multi)
n_pareto = pareto_mask.sum()
print(f"\n  --- PARETO FRONT (multi) ---")
print(f"  Trials Pareto-ótimos: {n_pareto} de {len(acc_multi)} ({n_pareto/len(acc_multi)*100:.1f}%)")

pareto_acc = acc_multi[pareto_mask]
pareto_eff = eff_multi[pareto_mask]
print(f"  Range acurácia Pareto: [{pareto_acc.min():.4f}, {pareto_acc.max():.4f}]")
print(f"  Range eficiência Pareto: [{pareto_eff.min():.4f}, {pareto_eff.max():.4f}]")
spread = np.sqrt((pareto_acc.max() - pareto_acc.min())**2 + (pareto_eff.max() - pareto_eff.min())**2)
print(f"  Spread (distância euclidiana extremos): {spread:.4f}")

# Hypervolume simplificado (área sob Pareto front, ref point = (0, 0))
sorted_idx = np.argsort(pareto_acc)
sorted_acc = pareto_acc[sorted_idx]
sorted_eff = pareto_eff[sorted_idx]
hv = 0
for i in range(len(sorted_acc)):
    if i == 0:
        width = sorted_acc[i]
    else:
        width = sorted_acc[i] - sorted_acc[i - 1]
    hv += width * sorted_eff[i]
# Add the remaining area from last point to max
if len(sorted_acc) > 0:
    hv += (1.0 - sorted_acc[-1]) * 0  # ref point efficiency = 0
print(f"  Hypervolume (ref=[0,0]): {hv:.4f}")

# ============================================================
# FASE 4 — Métricas Intermediárias
# ============================================================

print("\n" + "=" * 70)
print("FASE 4 — MÉTRICAS INTERMEDIÁRIAS")
print("=" * 70)

# 4.1 Convergência
print("\n  --- 4.1 CONVERGÊNCIA ---")

# Curva de convergência: melhor acurácia acumulada
multi_cummax = np.maximum.accumulate(acc_multi)
mono_cummax = np.maximum.accumulate(acc_mono)

# Trial em que atingiu 90% do melhor final
best_multi = acc_multi.max()
best_mono = acc_mono.max()
threshold_90_multi = 0.9 * best_multi
threshold_90_mono = 0.9 * best_mono

trial_90_multi = np.argmax(multi_cummax >= threshold_90_multi)
trial_90_mono = np.argmax(mono_cummax >= threshold_90_mono)

print(f"  Multi — melhor: {best_multi:.4f}, 90% target: {threshold_90_multi:.4f}, atingido no trial: {trial_90_multi}")
print(f"  Mono  — melhor: {best_mono:.4f}, 90% target: {threshold_90_mono:.4f}, atingido no trial: {trial_90_mono}")

# Primeiros N trials
for n in [20, 50, 100]:
    n_m = min(n, len(acc_multi))
    n_s = min(n, len(acc_mono))
    print(f"\n  Primeiros {n} trials:")
    print(f"    Multi — média: {acc_multi[:n_m].mean():.4f}, melhor: {acc_multi[:n_m].max():.4f}")
    print(f"    Mono  — média: {acc_mono[:n_s].mean():.4f}, melhor: {acc_mono[:n_s].max():.4f}")

# Convergência em marcos
print(f"\n  Melhor acurácia acumulada em marcos:")
for mark in [10, 25, 50, 100, 150, 200]:
    m_idx = min(mark, len(multi_cummax)) - 1
    s_idx = min(mark, len(mono_cummax)) - 1
    m_val = multi_cummax[m_idx] if m_idx >= 0 else 0
    s_val = mono_cummax[s_idx] if s_idx >= 0 else 0
    leader = "MULTI" if m_val > s_val else ("MONO" if s_val > m_val else "EMPATE")
    print(f"    Trial {mark:3d}: Multi={m_val:.4f}  Mono={s_val:.4f}  → {leader}")

# 4.2 Exploração de hiperparâmetros
print("\n  --- 4.2 EXPLORAÇÃO DE HIPERPARÂMETROS ---")

threshold_multi = df_multi_valid["Param threshold_fixo"].values
threshold_mono = df_mono_valid["Param threshold_fixo"].values

print(f"\n  Threshold (Param threshold_fixo):")
print(f"    Multi — média: {threshold_multi.mean():.4f}, std: {threshold_multi.std():.4f}, "
      f"min: {threshold_multi.min():.4f}, max: {threshold_multi.max():.4f}")
print(f"    Mono  — média: {threshold_mono.mean():.4f}, std: {threshold_mono.std():.4f}, "
      f"min: {threshold_mono.min():.4f}, max: {threshold_mono.max():.4f}")

# Distribuição por faixas de threshold
print(f"\n  Distribuição de threshold por faixa:")
bins = [(0.3, 0.45), (0.45, 0.6), (0.6, 0.75), (0.75, 0.95)]
for lo, hi in bins:
    n_multi = ((threshold_multi >= lo) & (threshold_multi < hi)).sum()
    n_mono = ((threshold_mono >= lo) & (threshold_mono < hi)).sum()
    pct_multi = n_multi / len(threshold_multi) * 100
    pct_mono = n_mono / len(threshold_mono) * 100
    print(f"    [{lo:.2f}, {hi:.2f}): Multi={n_multi:3d} ({pct_multi:5.1f}%)  Mono={n_mono:3d} ({pct_mono:5.1f}%)")

# Epochs
epochs_multi = df_multi_valid["Param n_epochs"].values
epochs_mono = df_mono_valid["Param n_epochs"].values
print(f"\n  n_epochs:")
print(f"    Multi — média: {epochs_multi.mean():.1f}, std: {epochs_multi.std():.1f}")
print(f"    Mono  — média: {epochs_mono.mean():.1f}, std: {epochs_mono.std():.1f}")

# use_block4
block4_multi = df_multi_valid["Param use_block4"].value_counts(normalize=True)
block4_mono = df_mono_valid["Param use_block4"].value_counts(normalize=True)
print(f"\n  use_block4:")
print(f"    Multi: {block4_multi.to_dict()}")
print(f"    Mono:  {block4_mono.to_dict()}")

# Optimizer
opt_multi = df_multi_valid["Param optimizer"].value_counts(normalize=True)
opt_mono = df_mono_valid["Param optimizer"].value_counts(normalize=True)
print(f"\n  Optimizer:")
print(f"    Multi: {opt_multi.to_dict()}")
print(f"    Mono:  {opt_mono.to_dict()}")

# Entropy das distribuições categóricas
def entropy(series):
    probs = series.value_counts(normalize=True).values
    return -np.sum(probs * np.log2(probs + 1e-10))

cat_params = ["Param batch_size", "Param use_block4", "Param optimizer"]
print(f"\n  Entropy das distribuições categóricas (bits):")
for p in cat_params:
    if p in df_multi_valid.columns and p in df_mono_valid.columns:
        h_multi = entropy(df_multi_valid[p])
        h_mono = entropy(df_mono_valid[p])
        print(f"    {p}: Multi={h_multi:.3f}  Mono={h_mono:.3f}  "
              f"→ {'Multi mais diverso' if h_multi > h_mono else 'Mono mais diverso'}")

# 4.3 Robustez e Consistência
print("\n  --- 4.3 ROBUSTEZ E CONSISTÊNCIA ---")

cv_multi = acc_multi.std() / acc_multi.mean()
cv_mono = acc_mono.std() / acc_mono.mean()
print(f"  Coeficiente de variação: Multi={cv_multi:.4f}  Mono={cv_mono:.4f}")
print(f"  → {'Multi' if cv_multi < cv_mono else 'Mono'} mais consistente")

# Taxa de trials "bons"
thresholds_quality = [0.30, 0.35, 0.40, 0.43, 0.45]
print(f"\n  Taxa de trials acima de thresholds de qualidade:")
for t in thresholds_quality:
    pct_m = (acc_multi >= t).sum() / len(acc_multi) * 100
    pct_s = (acc_mono >= t).sum() / len(acc_mono) * 100
    leader = "MULTI" if pct_m > pct_s else ("MONO" if pct_s > pct_m else "EMPATE")
    print(f"    ≥{t:.0%}: Multi={pct_m:5.1f}%  Mono={pct_s:5.1f}%  → {leader}")

# Tail risk
print(f"\n  Tail risk (trials ruins):")
for floor in [0.20, 0.25, 0.30]:
    pct_m = (acc_multi < floor).sum() / len(acc_multi) * 100
    pct_s = (acc_mono < floor).sum() / len(acc_mono) * 100
    print(f"    <{floor:.0%}: Multi={pct_m:5.1f}%  Mono={pct_s:5.1f}%")

# 4.4 Eficiência de busca
print("\n  --- 4.4 EFICIÊNCIA DE BUSCA ---")

total_multi = len(df_multi_raw)
total_mono = len(df_mono_raw)
valid_multi = len(df_multi_valid)
valid_mono = len(df_mono_valid)
print(f"  Taxa de sucesso (válidos/total):")
print(f"    Multi: {valid_multi}/{total_multi} = {valid_multi/total_multi*100:.1f}%")
print(f"    Mono:  {valid_mono}/{total_mono} = {valid_mono/total_mono*100:.1f}%")

# Regret curve
best_overall = max(acc_multi.max(), acc_mono.max())
regret_multi = best_overall - multi_cummax
regret_mono = best_overall - mono_cummax
print(f"\n  Regret (vs melhor global = {best_overall:.4f}):")
for mark in [10, 50, 100, 200]:
    m_idx = min(mark, len(regret_multi)) - 1
    s_idx = min(mark, len(regret_mono)) - 1
    print(f"    Trial {mark:3d}: Multi={regret_multi[m_idx]:.4f}  Mono={regret_mono[s_idx]:.4f}")

# ============================================================
# FASE 5 — Análise de Hiperparâmetros dos Top Trials
# ============================================================

print("\n" + "=" * 70)
print("FASE 5 — TOP-10 TRIALS DE CADA MÉTODO")
print("=" * 70)

param_cols = [c for c in df_multi_valid.columns if c.startswith("Param ")]

top10_multi = df_multi_valid.nlargest(10, "accuracy")
top10_mono = df_mono_valid.nlargest(10, "accuracy")

print("\n  --- TOP-10 MULTI-OBJETIVO ---")
for _, row in top10_multi.iterrows():
    print(f"  Trial {int(row['Number']):3d}: acc={row['accuracy']:.4f}  eff={row['efficiency']:.4f}  "
          f"thr={row['Param threshold_fixo']:.3f}  ep={int(row['Param n_epochs'])}  "
          f"bs={int(row['Param batch_size'])}  opt={row['Param optimizer']}  "
          f"b4={row['Param use_block4']}")

print("\n  --- TOP-10 MONO-OBJETIVO ---")
for _, row in top10_mono.iterrows():
    eff_val = row.get('efficiency', float('nan'))
    print(f"  Trial {int(row['Number']):3d}: acc={row['accuracy']:.4f}  eff={eff_val:.4f}  "
          f"thr={row['Param threshold_fixo']:.3f}  ep={int(row['Param n_epochs'])}  "
          f"bs={int(row['Param batch_size'])}  opt={row['Param optimizer']}  "
          f"b4={row['Param use_block4']}")

# Threshold médio dos top-10
thr_top_multi = top10_multi["Param threshold_fixo"].mean()
thr_top_mono = top10_mono["Param threshold_fixo"].mean()
print(f"\n  Threshold médio top-10: Multi={thr_top_multi:.4f}  Mono={thr_top_mono:.4f}")

# Eficiência média dos top-10
eff_top_multi = top10_multi["efficiency"].mean()
print(f"  Eficiência média top-10 multi: {eff_top_multi:.4f}")
if "efficiency" in top10_mono.columns:
    eff_top_mono = top10_mono["efficiency"].dropna().mean()
    print(f"  Eficiência média top-10 mono:  {eff_top_mono:.4f}")

# ============================================================
# FASE 6 — Comparação com MNIST
# ============================================================

print("\n" + "=" * 70)
print("FASE 6 — COMPARAÇÃO COM MNIST")
print("=" * 70)

print("""
  MNIST (resultados anteriores):
    Mono melhor acurácia: 0.9440   Multi: 0.9380
    Mono média:           0.9002   Multi: 0.8721
    Cenário: C (mono superior)
    Causa: eficiência trivial (~100%), 2º objetivo não discrimina
    Correlação acc↔eff: +0.58 (positiva, redundante)
""")

print(f"  STL-10 (esta análise):")
print(f"    Mono melhor acurácia: {acc_mono.max():.4f}   Multi: {acc_multi.max():.4f}")
print(f"    Mono média:           {acc_mono.mean():.4f}   Multi: {acc_multi.mean():.4f}")
print(f"    Correlação acc↔eff multi: {corr_multi:.4f}")

# ============================================================
# FASE 7 — Conclusão
# ============================================================

print("\n" + "=" * 70)
print("FASE 7 — CONCLUSÃO")
print("=" * 70)

# Determinar cenário
if p_value < 0.05:
    if acc_multi.mean() > acc_mono.mean():
        cenario = "A (MULTI SUPERIOR)"
    else:
        cenario = "C (MONO SUPERIOR)"
else:
    # Não significativo — checar se há vantagem em métricas secundárias
    cenario = "B (EQUIVALENTE) ou C (tendência mono)"

print(f"\n  CENÁRIO IDENTIFICADO: {cenario}")
print(f"  p-value: {p_value:.6f}")
print(f"  Cohen's d: {cohens_d:.4f}")
print(f"  Diferença média acurácia: {diff:+.4f}")
print(f"  Melhor trial global: {'MULTI' if acc_multi.max() > acc_mono.max() else 'MONO'}")

# Vantagens do multi (se existirem)
print(f"\n  --- VANTAGENS DO MULTI (se houver) ---")
advantages = []
if trial_90_multi < trial_90_mono:
    advantages.append(f"Convergência mais rápida (trial {trial_90_multi} vs {trial_90_mono})")
if cv_multi < cv_mono:
    advantages.append(f"Mais consistente (CV {cv_multi:.4f} vs {cv_mono:.4f})")
if n_pareto > 1 and spread > 0.1:
    advantages.append(f"Pareto front com spread real ({n_pareto} pontos, spread={spread:.4f})")

# Checar se multi tem mais trials bons em algum threshold
for t in thresholds_quality:
    pct_m = (acc_multi >= t).sum() / len(acc_multi) * 100
    pct_s = (acc_mono >= t).sum() / len(acc_mono) * 100
    if pct_m > pct_s + 5:  # margem de 5pp
        advantages.append(f"Mais trials ≥{t:.0%}: {pct_m:.1f}% vs {pct_s:.1f}%")

if advantages:
    for a in advantages:
        print(f"  ✅ {a}")
else:
    print("  ❌ Nenhuma vantagem significativa identificada")

# Desvantagens do multi
print(f"\n  --- DESVANTAGENS DO MULTI ---")
disadvantages = []
if acc_multi.max() < acc_mono.max():
    disadvantages.append(f"Melhor acurácia inferior ({acc_multi.max():.4f} vs {acc_mono.max():.4f})")
if acc_multi.mean() < acc_mono.mean():
    disadvantages.append(f"Média inferior ({acc_multi.mean():.4f} vs {acc_mono.mean():.4f})")
if threshold_multi.mean() < threshold_mono.mean() - 0.05:
    disadvantages.append(f"Viés para thresholds baixos (média {threshold_multi.mean():.3f} vs {threshold_mono.mean():.3f})")

if disadvantages:
    for d in disadvantages:
        print(f"  ❌ {d}")
else:
    print("  ✅ Nenhuma desvantagem significativa identificada")

print("\n" + "=" * 70)
print("FIM DA ANÁLISE")
print("=" * 70)
