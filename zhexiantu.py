import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.rcParams.update({
    'font.size': 11,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})

fig, ax = plt.subplots(figsize=(5.5, 3.8))

# X-axis iterations
iters = np.arange(0, 91, 1)

# --- Simulate data curves based on the figure ---

# 1. DeYO (Ours): starts ~53%, dips slightly around iter 5, then steadily rises to ~73%
np.random.seed(42)
deyo = 53 + (iters / 90) * 20
deyo[:5] = [53, 51, 50, 49.5, 50]
deyo[5:15] = np.linspace(50, 54, 10)
deyo[15:] = np.linspace(54, 73, len(iters[15:]))
deyo += np.random.normal(0, 0.3, len(iters))

# 2. Pre-adaptation: constant ~68%
pre_adapt = np.full_like(iters, 68.0, dtype=float)

# 3. TENT: starts ~53%, slight rise then gradually falls to ~54%
tent = np.zeros_like(iters, dtype=float)
tent[:5] = [53, 51, 49, 48, 48.5]
tent[5:15] = np.linspace(49, 53, 10)
tent[15:40] = np.linspace(53, 55, 25)
tent[40:] = np.linspace(55, 54, len(iters[40:]))
tent += np.random.normal(0, 0.4, len(iters))

# 4. SAR: starts ~53%, dips, then gradually rises to ~55%
sar = np.zeros_like(iters, dtype=float)
sar[:5] = [53, 50, 48, 47, 47.5]
sar[5:15] = np.linspace(48, 52, 10)
sar[15:] = np.linspace(52, 55.5, len(iters[15:]))
sar += np.random.normal(0, 0.4, len(iters))

# 5. EATA: starts ~53%, dips, stays flat ~52-53%
eata = np.zeros_like(iters, dtype=float)
eata[:5] = [53, 50.5, 48.5, 47.5, 47]
eata[5:15] = np.linspace(47.5, 51, 10)
eata[15:] = np.linspace(51, 53, len(iters[15:]))
eata += np.random.normal(0, 0.4, len(iters))

# --- Plot ---
ax.plot(iters, deyo, color='#1f77b4', linestyle='-', linewidth=1.8, label='DeYO (Ours)')
ax.plot(iters, pre_adapt, color='black', linestyle='--', linewidth=1.8, label='Pre-adaptation')
ax.plot(iters, tent, color='#ff7f0e', linestyle='-.', linewidth=1.8, label='TENT')
ax.plot(iters, sar, color='#2ca02c', linestyle='--', linewidth=1.8, label='SAR')
ax.plot(iters, eata, color='#d62728', linestyle=':', linewidth=1.8, label='EATA')

# --- Formatting ---
ax.set_xlabel('Iteration')
ax.set_ylabel('Accuracy (%)')
ax.set_xlim(0, 90)
ax.set_ylim(45, 75)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
ax.set_yticks([50, 55, 60, 65, 70])
ax.legend(loc='upper left', fontsize=8.5, framealpha=0.9, edgecolor='none')
ax.grid(False)

plt.tight_layout()
plt.savefig('/home/yfj/htta/zhexiantu/accuracy_plot.png', dpi=200, bbox_inches='tight')
plt.show()
print("Plot saved.")