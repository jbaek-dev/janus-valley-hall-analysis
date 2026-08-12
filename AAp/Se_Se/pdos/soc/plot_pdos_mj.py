#!/usr/bin/env python3
"""
m_j-resolved PDOS analysis for the d-orbitals of Mo (atom #1) and W (atom #4)
in MoSSe/WSSe Se–Se bilayer (SOC).

QE projwfc.x convention with SOC enabled (lspinorb=.true.):
  d_j1.5  (j=3/2)  → 4 m_j sublevels:  m_j = -3/2, -1/2, +1/2, +3/2
  d_j2.5  (j=5/2)  → 6 m_j sublevels:  m_j = -5/2, -3/2, -1/2, +1/2, +3/2, +5/2

Physics target — K-valley spin-valley locking:
  In monolayer TMDCs (and inherited by the bilayer K state) the top of
  the valence band at K is approximately a |L=2, m_L = ±2⟩ orbital
  (d_{x²−y²} ± i·d_{xy}).  Coupling with spin via SOC pushes this into
  the |j=5/2, m_j = ±5/2⟩ Kramers pair, which is exactly the σ⁺/σ⁻
  optical-selection eigenstate.  If the *m_j-resolved* PDOS shows
  |m_j|=5/2 dominating over |m_j|=3/2, 1/2, then the spin-valley
  locking has the textbook orbital fidelity.

Outputs (PNG + PDF):
  pdos_mj_W_jresolved.{png,pdf}   per-|m_j| breakdown for W d   (zoom near VBM/CBM)
  pdos_mj_Mo_jresolved.{png,pdf}  per-|m_j| breakdown for Mo d
  pdos_mj_combined.{png,pdf}      both elements side by side
  pdos_mj_report.txt              integrated weights + ratios

Run:
  python3 plot_pdos_mj.py        (defaults to AA Se_Se directory)
"""
import os, sys, glob, re
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE     = os.path.dirname(os.path.abspath(__file__))
E_FERMI  = -5.5632          # AAp Se_Se VBM
VBM      =  0.0
CBM      =  1.1162
GAP      =  CBM - VBM
PREFIX   = "janus_pdos"
E_ZOOM   = (-1.2, 1.5)
E_INT    = 0.5              # integration window below VBM

# m_j ordering in QE PDOS columns (lowest m_j first)
MJ_J52 = [-5/2, -3/2, -1/2, +1/2, +3/2, +5/2]   # d_j2.5
MJ_J32 = [      -3/2, -1/2, +1/2, +3/2     ]   # d_j1.5


def load_mj(path, mj_list):
    """Read a j-resolved file and return (E_shifted, dict{|m_j|: ldos}).
    Adds Kramers pairs (m_j and -m_j) so we get |m_j| classes."""
    arr = np.loadtxt(path, comments="#")
    E   = arr[:, 0] - E_FERMI
    cols = arr[:, 2:]                # skip "E", "ldos(E)" columns
    out = {}
    for ic, mj in enumerate(mj_list):
        key = abs(mj)
        out[key] = out.get(key, 0) + cols[:, ic]
    return E, out                    # dict keyed by |m_j| ∈ {1/2, 3/2, 5/2}


def find_file(atm, elem, j_label):
    pattern = os.path.join(
        HERE, f"{PREFIX}.pdos_atm#{atm}({elem})_wfc#*({j_label})"
    )
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"no match for {pattern}")
    return files[0]


def gather(elem):
    """elem == 'Mo' (atm#1) or 'W' (atm#4). Return E and {label: ldos}."""
    atm = {'Mo': 1, 'W': 4}[elem]
    E, mj52 = load_mj(find_file(atm, elem, 'd_j2.5'), MJ_J52)
    _, mj32 = load_mj(find_file(atm, elem, 'd_j1.5'), MJ_J32)
    out = {}
    out[r'$j=5/2,\ |m_j|=5/2$'] = mj52[5/2]
    out[r'$j=5/2,\ |m_j|=3/2$'] = mj52[3/2]
    out[r'$j=5/2,\ |m_j|=1/2$'] = mj52[1/2]
    out[r'$j=3/2,\ |m_j|=3/2$'] = mj32[3/2]
    out[r'$j=3/2,\ |m_j|=1/2$'] = mj32[1/2]
    return E, out


def trapz_window(E, y, e0, e1):
    m = (E >= e0) & (E <= e1)
    return np.trapezoid(y[m], E[m])


# ── Style ──
mpl.rcParams.update({
    'font.family': 'serif', 'font.size': 11, 'mathtext.fontset': 'cm',
    'axes.linewidth': 0.8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

# Color: |m_j|=5/2 highlighted (target state), others in muted greys/blues
COLORS = {
    r'$j=5/2,\ |m_j|=5/2$': '#d62728',  # red — target Kramers pair
    r'$j=5/2,\ |m_j|=3/2$': '#7f9bbf',  # muted blue
    r'$j=5/2,\ |m_j|=1/2$': '#9ec5e8',  # lighter blue
    r'$j=3/2,\ |m_j|=3/2$': '#5c5c5c',  # dark grey
    r'$j=3/2,\ |m_j|=1/2$': '#a0a0a0',  # light grey
}
LINESTYLES = {
    r'$j=5/2,\ |m_j|=5/2$': '-',
    r'$j=5/2,\ |m_j|=3/2$': '-',
    r'$j=5/2,\ |m_j|=1/2$': '-',
    r'$j=3/2,\ |m_j|=3/2$': '--',
    r'$j=3/2,\ |m_j|=1/2$': '--',
}
LINEWIDTHS = {
    r'$j=5/2,\ |m_j|=5/2$': 1.9,
    r'$j=5/2,\ |m_j|=3/2$': 1.3,
    r'$j=5/2,\ |m_j|=1/2$': 1.3,
    r'$j=3/2,\ |m_j|=3/2$': 1.2,
    r'$j=3/2,\ |m_j|=1/2$': 1.2,
}


def plot_one(ax, elem, E, data):
    for label, y in data.items():
        ax.plot(E, y, color=COLORS[label], ls=LINESTYLES[label],
                lw=LINEWIDTHS[label], label=label, zorder=5 if '5/2' in label and '|m_j|=5/2' in label else 4)
    ax.axvspan(VBM, CBM, color='#ffe9c2', alpha=0.6, zorder=0, lw=0)
    ax.axvline(VBM, color='k', ls='--', lw=0.7); ax.axvline(CBM, color='k', ls='--', lw=0.7)
    m = (E >= E_ZOOM[0]) & (E <= E_ZOOM[1])
    ymax = max(y[m].max() for y in data.values()) * 1.15
    ax.set_xlim(E_ZOOM); ax.set_ylim(0, ymax)
    ax.set_xlabel(r'$E - E_{\mathrm{VBM}}$ (eV)', fontsize=12)
    ax.set_ylabel('PDOS (states / eV)', fontsize=12)
    ax.minorticks_on()
    ax.legend(fontsize=8.5, loc='upper left', frameon=False, ncol=1, handlelength=1.6)
    ax.set_title(rf'{elem} $d$  m$_j$-resolved (zoom near VBM)', fontsize=12)


# ── Load both elements ──
E_W,  W_data  = gather('W')
E_Mo, Mo_data = gather('Mo')


# ── (1) W only ──
fig, ax = plt.subplots(figsize=(7.4, 4.8))
plot_one(ax, 'W', E_W, W_data)
plt.tight_layout()
fig.savefig(os.path.join(HERE, 'pdos_mj_W_jresolved.png'))
fig.savefig(os.path.join(HERE, 'pdos_mj_W_jresolved.pdf'))
plt.close(fig)
print('Saved: pdos_mj_W_jresolved.{png,pdf}')


# ── (2) Mo only ──
fig, ax = plt.subplots(figsize=(7.4, 4.8))
plot_one(ax, 'Mo', E_Mo, Mo_data)
plt.tight_layout()
fig.savefig(os.path.join(HERE, 'pdos_mj_Mo_jresolved.png'))
fig.savefig(os.path.join(HERE, 'pdos_mj_Mo_jresolved.pdf'))
plt.close(fig)
print('Saved: pdos_mj_Mo_jresolved.{png,pdf}')


# ── (3) Combined: W (left) + Mo (right) ──
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=False)
plot_one(axes[0], 'W',  E_W,  W_data)
plot_one(axes[1], 'Mo', E_Mo, Mo_data)
plt.tight_layout()
fig.savefig(os.path.join(HERE, 'pdos_mj_combined.png'))
fig.savefig(os.path.join(HERE, 'pdos_mj_combined.pdf'))
plt.close(fig)
print('Saved: pdos_mj_combined.{png,pdf}')


# ── (4) Numerical report ──
# Two integration windows:
#   wide  : [VBM-0.5, VBM] (matches Table 5 of v7 report; bulk of valence)
#   tight : [VBM-0.10, VBM] (isolates K-valley top — only the Kramers pair lives here)
WINDOWS = [
    ('wide',  VBM - 0.50, VBM),
    ('tight', VBM - 0.10, VBM),
]

e0, e1 = WINDOWS[0][1], WINDOWS[0][2]
report = []
report.append(f"m_j-resolved d-PDOS — AAp Se_Se (SOC)")
report.append(f"VBM = 0 eV (E_F = {E_FERMI} eV shifted)")
report.append(f"CBM = {CBM:.4f} eV,  gap = {GAP:.4f} eV")
report.append(f"Integration window: [{e0:.2f}, {e1:.2f}] eV  ({E_INT*1000:.0f} meV below VBM)")
report.append("")
report.append("Per-|m_j| integrated weight in [VBM-0.5, VBM]")
report.append(f"{'state':<28} {'W (states)':>12} {'Mo (states)':>13}")
report.append("-" * 54)
for label in W_data.keys():
    iW  = trapz_window(E_W,  W_data[label],  e0, e1)
    iMo = trapz_window(E_Mo, Mo_data[label], e0, e1)
    plain = label.replace('$', '').replace('\\', '').replace('  ', ' ')
    report.append(f"{plain:<28} {iW:>12.4f} {iMo:>13.4f}")

# Totals per j and per element
W_j52  = sum(trapz_window(E_W,  W_data[k],  e0, e1) for k in W_data if '5/2,\\ |m_j|' in k)
W_j32  = sum(trapz_window(E_W,  W_data[k],  e0, e1) for k in W_data if '3/2,\\ |m_j|' in k)
Mo_j52 = sum(trapz_window(E_Mo, Mo_data[k], e0, e1) for k in Mo_data if '5/2,\\ |m_j|' in k)
Mo_j32 = sum(trapz_window(E_Mo, Mo_data[k], e0, e1) for k in Mo_data if '3/2,\\ |m_j|' in k)

# Key ratio: |m_j|=5/2 dominance within j=5/2
W_5over3   = trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=5/2$'], e0, e1) / max(
             trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=3/2$'], e0, e1), 1e-9)
W_5over1   = trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=5/2$'], e0, e1) / max(
             trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=1/2$'], e0, e1), 1e-9)
Mo_5over3  = trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=5/2$'], e0, e1) / max(
             trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=3/2$'], e0, e1), 1e-9)
Mo_5over1  = trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=5/2$'], e0, e1) / max(
             trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=1/2$'], e0, e1), 1e-9)

# Fraction of total d that is |m_j|=5/2
def total_d(data, E):
    return sum(trapz_window(E, y, e0, e1) for y in data.values())
W_total  = total_d(W_data,  E_W)
Mo_total = total_d(Mo_data, E_Mo)
W_purity  = trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=5/2$'], e0, e1) / max(W_total,  1e-9)
Mo_purity = trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=5/2$'], e0, e1) / max(Mo_total, 1e-9)

report.append("")
report.append(f"Sub-totals:")
report.append(f"  W   d_j=5/2 total:  {W_j52:.4f}     d_j=3/2 total:  {W_j32:.4f}")
report.append(f"  Mo  d_j=5/2 total:  {Mo_j52:.4f}     d_j=3/2 total:  {Mo_j32:.4f}")
report.append("")
report.append("Spin-valley locking diagnostics (target: dominant |m_j|=5/2 within j=5/2):")
report.append(f"  W   |m_j|=5/2 / |m_j|=3/2  ratio:  {W_5over3:.2f}")
report.append(f"  W   |m_j|=5/2 / |m_j|=1/2  ratio:  {W_5over1:.2f}")
report.append(f"  Mo  |m_j|=5/2 / |m_j|=3/2  ratio:  {Mo_5over3:.2f}")
report.append(f"  Mo  |m_j|=5/2 / |m_j|=1/2  ratio:  {Mo_5over1:.2f}")
report.append("")
report.append(f"Orbital purity of K-valley hole state |j=5/2, m_j=±5/2⟩:")
report.append(f"  W   |m_j|=5/2 / total d-PDOS  =  {W_purity*100:.1f}%")
report.append(f"  Mo  |m_j|=5/2 / total d-PDOS  =  {Mo_purity*100:.1f}%")
report.append("")
report.append("Interpretation: the textbook K-valley spin-valley-locked hole state")
report.append("is |L=2, m_L=±2⟩ ⊗ |s_z=±1/2⟩ → |j=5/2, m_j=±5/2⟩. The two ratios above")
report.append("measure (i) how cleanly W d_{j=5/2} is dominated by the |m_j|=5/2 component")
report.append("(target ≫ 1) and (ii) what fraction of the W d weight near VBM lives in")
report.append("that single Kramers pair (target close to 50%).")
report.append("")
report.append("=" * 60)
report.append("Tight-window analysis: [VBM-0.10, VBM] — isolates K-valley top")
report.append("=" * 60)
report.append("")
e0t, e1t = VBM - 0.10, VBM
W_5  = trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=5/2$'], e0t, e1t)
W_3  = trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=3/2$'], e0t, e1t)
W_1  = trapz_window(E_W,  W_data[r'$j=5/2,\ |m_j|=1/2$'], e0t, e1t)
W_t  = sum(trapz_window(E_W, y, e0t, e1t) for y in W_data.values())
Mo_5 = trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=5/2$'], e0t, e1t)
Mo_3 = trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=3/2$'], e0t, e1t)
Mo_1 = trapz_window(E_Mo, Mo_data[r'$j=5/2,\ |m_j|=1/2$'], e0t, e1t)
Mo_t = sum(trapz_window(E_Mo, y, e0t, e1t) for y in Mo_data.values())
report.append(f"  W   |m_j|=5/2 = {W_5:.4f},  |m_j|=3/2 = {W_3:.4f},  |m_j|=1/2 = {W_1:.4f}")
report.append(f"  Mo  |m_j|=5/2 = {Mo_5:.4f},  |m_j|=3/2 = {Mo_3:.4f},  |m_j|=1/2 = {Mo_1:.4f}")
report.append(f"  W   |m_j|=5/2 / |m_j|=1/2  =  {W_5/max(W_1,1e-9):.2f}")
report.append(f"  Mo  |m_j|=5/2 / |m_j|=1/2  =  {Mo_5/max(Mo_1,1e-9):.2f}")
report.append(f"  W   |m_j|=5/2 / total d   =  {W_5/max(W_t,1e-9)*100:.1f}%")
report.append(f"  Mo  |m_j|=5/2 / total d   =  {Mo_5/max(Mo_t,1e-9)*100:.1f}%")
report.append("")
report.append("Compare with the wide window: a sharper |m_j|=5/2 / |m_j|=1/2 ratio")
report.append("here would mean the K-valley top is the cleanest |m_j|=5/2 of the")
report.append("entire valence manifold — the further we go below VBM the more")
report.append("|m_j|=1/2 (m_L=0, d_z² character) leaks in from non-K bands.")

txt = '\n'.join(report)
with open(os.path.join(HERE, 'pdos_mj_report.txt'), 'w') as f:
    f.write(txt + '\n')
print('Saved: pdos_mj_report.txt')
print()
print(txt)
