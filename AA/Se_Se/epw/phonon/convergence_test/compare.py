#!/usr/bin/env python3
"""
Phonon q-mesh convergence test for Janus AA Se_Se bilayer.
Compare 6x6x1 IFC Fourier-interpolated frequencies to direct 12x12x1 DFPT
at 3 test q-points that are NOT on the 6x6 grid.
"""
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEST_QPTS = [
    (12, 2,  (0.000000000, 0.096225045, 0.0)),
    (12,12,  (0.083333333, 0.529237747, 0.0)),
    (12,16,  (0.166666667, 0.577350269, 0.0)),
]

def parse_matdyn_freq(path):
    """Returns list of (qcoord, [freqs_cm-1])"""
    txt = open(path).read()
    blocks = re.findall(
        r'\s+([-\d.E\s]+)\n((?:\s*[-\d.E ]+\n){0,6})',
        txt
    )
    qfreqs = []
    lines = txt.strip().splitlines()
    i = 1  # skip &plot header
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) >= 3:
            try:
                q = tuple(float(x) for x in parts[:3])
                freqs = []
                j = i + 1
                while j < len(lines) and len(freqs) < 18:
                    nums = [float(x) for x in lines[j].split()]
                    freqs.extend(nums)
                    j += 1
                qfreqs.append((q, freqs[:18]))
                i = j
                continue
            except ValueError:
                pass
        i += 1
    return qfreqs

def parse_dyn_freq(path):
    """Return list of 18 frequencies in cm-1 from a QE .dyn file"""
    freqs = []
    for line in open(path):
        m = re.search(r'freq \(\s*\d+\) =\s+[-\d.]+ \[THz\] =\s+([-\d.]+) \[cm-1\]', line)
        if m:
            freqs.append(float(m.group(1)))
    return freqs

# Load interpolated (6x6 → q2r → matdyn at 12x12 test q's)
interp = parse_matdyn_freq('matdyn.freq')

# Load direct DFPT (12x12 dynN)
direct = []
DYNDIR = '/home/jbaek27/work/Janus_TMDC/qe/AA/Se_Se/epw/phonon/_pre_nimage19_dyn'
for grid, qidx, qcoord in TEST_QPTS:
    f = parse_dyn_freq(f'{DYNDIR}/janus_epw.dyn{qidx}')
    direct.append((qcoord, f))

# Build comparison table
print(f"{'q-point':<28} {'mode':<5} {'interp (cm-1)':<14} {'direct (cm-1)':<14} {'diff (cm-1)':<12}")
print("-"*80)
all_diffs = []
for (qi, fi), (qd, fd) in zip(interp, direct):
    qlabel = f"({qi[0]:.4f},{qi[1]:.4f},{qi[2]:.1f})"
    max_abs = 0
    for m in range(18):
        d = fi[m] - fd[m]
        all_diffs.append((qlabel, m+1, fi[m], fd[m], d))
        max_abs = max(max_abs, abs(d))
        marker = "  *" if abs(d) > 10 else ""
        print(f"{qlabel:<28} {m+1:<5} {fi[m]:<14.3f} {fd[m]:<14.3f} {d:+.3f}{marker}")
    print(f"   ↑ max|Δ| = {max_abs:.2f} cm-1\n")

# Statistics
diffs_arr = np.array([x[4] for x in all_diffs])
diffs_pos = np.array([x[4] for x in all_diffs if x[3] > 0])  # exclude imag direct
print(f"OVERALL:        max|Δ| = {np.abs(diffs_arr).max():.2f} cm-1, "
      f"RMS = {np.sqrt(np.mean(diffs_arr**2)):.2f} cm-1, "
      f"n = {len(diffs_arr)}")
print(f"POSITIVE-FREQ:  max|Δ| = {np.abs(diffs_pos).max():.2f} cm-1, "
      f"RMS = {np.sqrt(np.mean(diffs_pos**2)):.2f} cm-1, "
      f"n = {len(diffs_pos)}")

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
qlabels_short = ['Near Γ:\nq=(0, 0.096, 0)',
                 'Mid BZ:\nq=(0.083, 0.529, 0)',
                 'Near K:\nq=(0.167, 0.577, 0)']
colors = ['#cc4444', '#447acc', '#44aa44']

for ax, (qi, fi), (qd, fd), title, color in zip(axes, interp, direct, qlabels_short, colors):
    modes = np.arange(1, 19)
    ax.plot(modes, fd, 'o-', color='black', label='Direct 12×12 DFPT', mfc='white', ms=8, lw=1.5, zorder=3)
    ax.plot(modes, fi, 's', color=color, label='6×6 IFC interp.', ms=7, zorder=4)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel('Mode index')
    ax.set_title(title)
    ax.set_xticks([1, 6, 12, 18])
    ax.grid(alpha=0.3)
    # diff inset (residual)
    ax_in = ax.twinx()
    diffs = np.array(fi) - np.array(fd)
    ax_in.bar(modes, diffs, alpha=0.25, color=color, width=0.6)
    ax_in.set_ylim(-50, 50)
    ax_in.axhline(0, color='gray', lw=0.5)
    ax_in.set_ylabel('Δ = interp − direct (cm⁻¹)', color=color, fontsize=9)
    ax_in.tick_params(axis='y', labelcolor=color, labelsize=8)
    max_d = np.abs(diffs).max()
    ax.text(0.05, 0.95, f'max|Δ| = {max_d:.1f} cm⁻¹',
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(boxstyle='round', fc='white', alpha=0.8))

axes[0].set_ylabel('Frequency (cm⁻¹)')
axes[0].legend(loc='lower right', fontsize=9)
plt.suptitle('Janus AA Se_Se phonon q-mesh convergence: 6×6×1 IFC interpolation vs direct 12×12 DFPT',
             fontsize=11, y=1.00)
plt.tight_layout()
plt.savefig('qmesh_convergence.png', dpi=160, bbox_inches='tight')
plt.savefig('qmesh_convergence.pdf', bbox_inches='tight')
print("\nSaved: qmesh_convergence.png + .pdf")
