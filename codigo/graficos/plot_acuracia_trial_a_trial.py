import csv
import os
import matplotlib.pyplot as plt
from matplotlib.backend_bases import PickEvent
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

# Caminhos relativos (CSVs na mesma pasta do script)
BASE = os.path.dirname(os.path.abspath(__file__))
multi_nums, multi_accs, multi_effs = load_valid_trials(os.path.join(BASE, 'csv_multi_final.csv'))
mono_nums, mono_accs, mono_effs = load_valid_trials(os.path.join(BASE, 'csv_mono_final.csv'), val_col='Value')

# Melhor acurácia acumulada (running max)
multi_best = np.maximum.accumulate(multi_accs)
mono_best = np.maximum.accumulate(mono_accs)

trials_multi = np.arange(1, len(multi_accs) + 1)
trials_mono = np.arange(1, len(mono_accs) + 1)

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=False)

# --- Multi-objetivo ---
sc_multi = ax1.scatter(trials_multi, multi_accs, alpha=0.4, s=15, color='#2196F3',
                       label='Acurácia do trial', picker=True, pickradius=5)
ax1.plot(trials_multi, multi_best, '--', color='#0D47A1', linewidth=1.8,
         label='Melhor acurácia até o momento')
ax1.set_title('Multi-Objetivo (NSGA-II)', fontsize=14, fontweight='bold')
ax1.set_ylabel('Acurácia')
ax1.set_xlabel('Trial')
ax1.legend(loc='lower right')
ax1.set_ylim(0.5, 1.0)
ax1.grid(True, alpha=0.3)
ax1.axhline(y=max(multi_accs), color='#0D47A1', linewidth=0.8, alpha=0.4, linestyle=':')
ax1.text(len(multi_accs), max(multi_accs), f' {max(multi_accs):.4f}',
         va='bottom', fontsize=9, color='#0D47A1')

# --- Mono-objetivo ---
sc_mono = ax2.scatter(trials_mono, mono_accs, alpha=0.4, s=15, color='#FF9800',
                      label='Acurácia do trial', picker=True, pickradius=5)
ax2.plot(trials_mono, mono_best, '--', color='#E65100', linewidth=1.8,
         label='Melhor acurácia até o momento')
ax2.set_title('Mono-Objetivo (TPE)', fontsize=14, fontweight='bold')
ax2.set_ylabel('Acurácia')
ax2.set_xlabel('Trial')
ax2.legend(loc='lower right')
ax2.set_ylim(0.5, 1.0)
ax2.grid(True, alpha=0.3)
ax2.axhline(y=max(mono_accs), color='#E65100', linewidth=0.8, alpha=0.4, linestyle=':')
ax2.text(len(mono_accs), max(mono_accs), f' {max(mono_accs):.4f}',
         va='bottom', fontsize=9, color='#E65100')

# --- Tooltip interativo via mplcursors (hover) ---
annot_multi = ax1.annotate("", xy=(0, 0), xytext=(15, 15),
                           textcoords="offset points",
                           bbox=dict(boxstyle="round,pad=0.4", fc="#E3F2FD", ec="#1565C0", alpha=0.95),
                           arrowprops=dict(arrowstyle="->", color="#1565C0"),
                           fontsize=9, visible=False, zorder=10)

annot_mono = ax2.annotate("", xy=(0, 0), xytext=(15, 15),
                          textcoords="offset points",
                          bbox=dict(boxstyle="round,pad=0.4", fc="#FFF3E0", ec="#E65100", alpha=0.95),
                          arrowprops=dict(arrowstyle="->", color="#E65100"),
                          fontsize=9, visible=False, zorder=10)

def update_annot(annot, scatter, idx, nums, accs, effs):
    pos = scatter.get_offsets()[idx]
    annot.xy = pos
    eff_str = f"{effs[idx]:.4f}" if effs[idx] is not None else "N/A"
    annot.set_text(f"Trial #{idx + 1}\nAcurácia: {accs[idx]:.4f}\nEfic. dados: {eff_str}")
    annot.set_visible(True)

def on_hover(event):
    for annot, scatter, nums, accs, effs in [
        (annot_multi, sc_multi, multi_nums, multi_accs, multi_effs),
        (annot_mono, sc_mono, mono_nums, mono_accs, mono_effs),
    ]:
        if event.inaxes == scatter.axes:
            cont, ind = scatter.contains(event)
            if cont:
                idx = ind["ind"][0]
                update_annot(annot, scatter, idx, nums, accs, effs)
                fig.canvas.draw_idle()
                return
            elif annot.get_visible():
                annot.set_visible(False)
                fig.canvas.draw_idle()
        elif annot.get_visible():
            annot.set_visible(False)
            fig.canvas.draw_idle()

fig.canvas.mpl_connect("motion_notify_event", on_hover)

plt.tight_layout()
plt.savefig(os.path.join(BASE, 'plot_acuracia_trial_a_trial.png'), dpi=150, bbox_inches='tight')
plt.show()

print(f"Multi-objetivo: {len(multi_accs)} trials válidos | Melhor: {max(multi_accs):.4f}")
print(f"Mono-objetivo:  {len(mono_accs)} trials válidos | Melhor: {max(mono_accs):.4f}")
