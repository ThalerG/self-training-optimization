import csv
import os
import matplotlib.pyplot as plt
import numpy as np

def load_valid_trials(path, acc_col='UserAttribute melhor_acuracia',
                      eff_col='UserAttribute eficiencia_dados', val_col=None):
    with open(path, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    numbers, accs, effs = [], [], []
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
    return numbers, accs, effs

BASE = os.path.dirname(os.path.abspath(__file__))
multi_nums, multi_accs, multi_effs = load_valid_trials(os.path.join(BASE, 'csv_multi_atual.csv'))
mono_nums, mono_accs, mono_effs = load_valid_trials(os.path.join(BASE, 'csv_mono_atual.csv'), val_col='Value')

# Running max (melhor acurácia acumulada)
multi_best = np.maximum.accumulate(multi_accs)
mono_best = np.maximum.accumulate(mono_accs)

trials_multi = np.arange(1, len(multi_accs) + 1)
trials_mono = np.arange(1, len(mono_accs) + 1)

# ============================================================
# PLOT: Convergência sobreposta — MNIST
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

ax.set_title('Convergência: Multi-Objetivo vs Mono-Objetivo — MNIST', fontsize=15, fontweight='bold')
ax.set_xlabel('Trial (bem-sucedido)', fontsize=12)
ax.set_ylabel('Melhor Acurácia Acumulada', fontsize=12)
ax.legend(loc='lower right', fontsize=12)
ax.grid(True, alpha=0.3)

y_min = min(min(multi_accs), min(mono_accs)) - 0.02
y_max = max(max(multi_accs), max(mono_accs)) + 0.01
ax.set_ylim(y_min, y_max)

plt.tight_layout()
plt.savefig(os.path.join(BASE, 'plot_convergencia_mnist.png'), dpi=150, bbox_inches='tight')
plt.show()

print(f"\nMulti-objetivo: {len(multi_accs)} trials | Max: {max(multi_accs):.4f} | Média: {np.mean(multi_accs):.4f} ± {np.std(multi_accs):.4f}")
print(f"Mono-objetivo:  {len(mono_accs)} trials | Max: {max(mono_accs):.4f} | Média: {np.mean(mono_accs):.4f} ± {np.std(mono_accs):.4f}")
