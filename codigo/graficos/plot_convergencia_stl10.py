import csv
import os
import matplotlib.pyplot as plt
import numpy as np

def load_valid_trials(path, acc_col='UserAttribute melhor_acuracia',
                      eff_col='UserAttribute eficiencia_dados',
                      thr_col='UserAttribute threshold_fixo',
                      val_col=None):
    with open(path, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    numbers, accs, effs, thresholds = [], [], [], []
    for r in rows:
        acc = r.get(acc_col, '').strip()
        if not acc:
            continue
        if val_col and r.get(val_col, '').strip() in ('inf', '-inf', 'nan', ''):
            continue
        numbers.append(int(r['Number']))
        accs.append(float(acc))
        eff = r.get(eff_col, '').strip()
        effs.append(float(eff) if eff else None)
        thr = r.get(thr_col, '').strip()
        thresholds.append(float(thr) if thr else None)
    return numbers, accs, effs, thresholds

ANALISES = str(Path(__file__).resolve().parents[2] / "resultados" / "csv")
BASE = os.path.dirname(os.path.abspath(__file__))

multi_nums, multi_accs, multi_effs, multi_ths = load_valid_trials(
    os.path.join(ANALISES, 'csv_multi_stl.csv'))
mono_nums, mono_accs, mono_effs, mono_ths = load_valid_trials(
    os.path.join(ANALISES, 'csv_mono_obj_stl.csv'), val_col='Value')

# Running max (melhor acurácia acumulada)
multi_best = np.maximum.accumulate(multi_accs)
mono_best = np.maximum.accumulate(mono_accs)

trials_multi = np.arange(1, len(multi_accs) + 1)
trials_mono = np.arange(1, len(mono_accs) + 1)

# ============================================================
# PLOT 1: Convergência sobreposta — STL-10
# ============================================================
fig, ax = plt.subplots(figsize=(14, 7))

# Scatter (fundo)
ax.scatter(trials_multi, multi_accs, alpha=0.2, s=12, color='#2196F3', zorder=2)
ax.scatter(trials_mono, mono_accs, alpha=0.2, s=12, color='#FF9800', zorder=2)

# Linhas de convergência (running max)
ax.plot(trials_multi, multi_best, '--', color='#0D47A1', linewidth=2.5,
        label=f'Multi-Obj (NSGA-II) — max {max(multi_accs):.4f}', zorder=4)
ax.plot(trials_mono, mono_best, '--', color='#E65100', linewidth=2.5,
        label=f'Mono-Obj (TPE) — max {max(mono_accs):.4f}', zorder=4)

# Linhas horizontais do máximo
ax.axhline(y=max(multi_accs), color='#0D47A1', linewidth=0.8, alpha=0.3, linestyle=':')
ax.axhline(y=max(mono_accs), color='#E65100', linewidth=0.8, alpha=0.3, linestyle=':')

ax.set_title('Convergência: Multi-Objetivo vs Mono-Objetivo — STL-10', fontsize=15, fontweight='bold')
ax.set_xlabel('Trial (bem-sucedido)', fontsize=12)
ax.set_ylabel('Melhor Acurácia Acumulada', fontsize=12)
ax.legend(loc='lower right', fontsize=12)
ax.grid(True, alpha=0.3)

y_min = min(min(multi_accs), min(mono_accs)) - 0.02
y_max = max(max(multi_accs), max(mono_accs)) + 0.01
ax.set_ylim(y_min, y_max)

plt.tight_layout()
plt.savefig(os.path.join(BASE, 'plot_convergencia_stl10.png'), dpi=150, bbox_inches='tight')

# ============================================================
# PLOT 2: Acurácia vs Eficiência de Dados (Pareto-like)
# ============================================================
fig2, ax2 = plt.subplots(figsize=(12, 7))

effs_multi_clean = [e if e is not None else 0 for e in multi_effs]
effs_mono_clean = [e if e is not None else 0 for e in mono_effs]

ax2.scatter(np.array(effs_multi_clean) * 100, multi_accs, alpha=0.6, s=30,
            color='#2196F3', edgecolors='#0D47A1', linewidths=0.5,
            label=f'Multi-Obj ({len(multi_accs)} trials)', zorder=3)
ax2.scatter(np.array(effs_mono_clean) * 100, mono_accs, alpha=0.6, s=30,
            color='#FF9800', edgecolors='#E65100', linewidths=0.5,
            label=f'Mono-Obj ({len(mono_accs)} trials)', zorder=3)

ax2.set_title('Acurácia vs Eficiência de Dados — STL-10', fontsize=15, fontweight='bold')
ax2.set_xlabel('Eficiência de Dados (% do pool utilizado)', fontsize=12)
ax2.set_ylabel('Melhor Acurácia', fontsize=12)
ax2.legend(loc='lower right', fontsize=12)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(BASE, 'plot_acuracia_vs_eficiencia_stl10.png'), dpi=150, bbox_inches='tight')

# ============================================================
# PLOT 3: Acurácia vs Threshold
# ============================================================
fig3, ax3 = plt.subplots(figsize=(12, 7))

ths_multi_clean = [t for t in multi_ths if t is not None]
accs_multi_ths = [a for a, t in zip(multi_accs, multi_ths) if t is not None]
ths_mono_clean = [t for t in mono_ths if t is not None]
accs_mono_ths = [a for a, t in zip(mono_accs, mono_ths) if t is not None]

ax3.scatter(ths_multi_clean, accs_multi_ths, alpha=0.6, s=30, color='#2196F3',
            edgecolors='#0D47A1', linewidths=0.5,
            label='Multi-Obj', zorder=3)
ax3.scatter(ths_mono_clean, accs_mono_ths, alpha=0.6, s=30, color='#FF9800',
            edgecolors='#E65100', linewidths=0.5,
            label='Mono-Obj', zorder=3)

ax3.set_title('Acurácia vs Threshold — STL-10', fontsize=15, fontweight='bold')
ax3.set_xlabel('Threshold Fixo', fontsize=12)
ax3.set_ylabel('Melhor Acurácia', fontsize=12)
ax3.legend(loc='upper left', fontsize=12)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(BASE, 'plot_acuracia_vs_threshold_stl10.png'), dpi=150, bbox_inches='tight')

plt.show()

# Resumo
print(f"\n{'='*60}")
print(f"Multi-objetivo: {len(multi_accs)} trials | Max: {max(multi_accs):.4f} | Média: {np.mean(multi_accs):.4f} ± {np.std(multi_accs):.4f}")
print(f"Mono-objetivo:  {len(mono_accs)} trials | Max: {max(mono_accs):.4f} | Média: {np.mean(mono_accs):.4f} ± {np.std(mono_accs):.4f}")
print(f"\nCorrelação Acurácia×Eficiência:")
print(f"  Multi: {np.corrcoef(multi_accs, effs_multi_clean)[0,1]:.3f}")
print(f"  Mono:  {np.corrcoef(mono_accs, effs_mono_clean)[0,1]:.3f}")
print(f"\nThreshold médio:")
print(f"  Multi: {np.mean(ths_multi_clean):.3f} ± {np.std(ths_multi_clean):.3f}")
print(f"  Mono:  {np.mean(ths_mono_clean):.3f} ± {np.std(ths_mono_clean):.3f}")
