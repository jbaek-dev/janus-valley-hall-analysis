#!/usr/bin/env python3
"""
Phonon q-mesh convergence test — apples-to-apples comparison.
Both interpolated (6x6 → q2r → matdyn) and direct (12x12 DFPT) use the SAME
long-range treatment: 3D-periodic Ewald (loto_2d=.false.), matching what raw
DFPT in QE uses. Also shows 2D-LR (loto_2d=.true.) for production-style dispersion.
"""
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEST_QPTS = [
    (12, 2,  (0.000000000, 0.096225045, 0.0), 'Near Γ\nq=(0, 0.096, 0)'),
    (12,12,  (0.083333333, 0.529237747, 0.0), 'Mid BZ\nq=(0.083, 0.529, 0)'),
    (12,16,  (0.166666667, 0.577350269, 0.0), 'Near K\nq=(0.167, 0.577, 0)'),
]

def parse_matdyn_freq(path):
    lines = open(path).read().strip().splitlines()
    qfreqs = []
    i = 1
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) >= 3:
            try:
                q = tuple(float(x) for x in parts[:3])
                freqs = []
                j = i + 1
                while j < len(lines) and len(freqs) < 18:
                    freqs.extend(float(x) for x in lines[j].split())
                    j += 1
                qfreqs.append((q, freqs[:18]))
                i = j
                continue
            except ValueError:
                pass
        i += 1
    return qfreqs

def parse_dyn_freq(path):
    freqs = []
    for line in open(path):
        m = re.search(r'freq \(\s*\d+\) =\s+[-\d.]+ \[THz\] =\s+([-\d.]+) \[cm-1\]', line)
        if m:
            freqs.append(float(m.group(1)))
    return freqs

interp_3d = parse_matdyn_freq('matdyn_3d.freq')   # loto_2d=.false.
interp_2d = parse_matdyn_freq('matdyn.freq')      # loto_2d=.true.

DYNDIR = '/home/jbaek27/work/Janus_TMDC/qe/AA/Se_Se/epw/phonon/_pre_nimage19_dyn'
direct = [parse_dyn_freq(f'{DYNDIR}/janus_epw.dyn{qidx}') for _, qidx, _, _ in TEST_QPTS]

# Print summary
print(f"{'q-point':<22} {'3D-LR max|Δ|':<14} {'2D-LR max|Δ|':<14}")
print("-"*55)
for k, ((qi3, fi3), fd, (qi2, fi2), (g, qidx, qc, label)) in enumerate(
        zip(interp_3d, direct, interp_2d, TEST_QPTS)):
    d3 = np.array(fi3) - np.array(fd)
    d2 = np.array(fi2) - np.array(fd)
    print(f"{label[:22]:<22} {np.abs(d3).max():<14.2f} {np.abs(d2).max():<14.2f}")
print()

# Detailed table for 3D-LR (apples-to-apples)
print("\n=== 3D-LR (apples-to-apples) detailed comparison ===")
print(f"{'q':<20} {'mode':<5} {'interp':<10} {'direct':<10} {'Δ':<8}")
all_d3 = []
for ((qi, fi), fd, tp) in zip(interp_3d, direct, TEST_QPTS):
    label = tp[3].replace('\n', ' ')
    for m in range(18):
        d = fi[m] - fd[m]
        all_d3.append(d)
        marker = " *" if abs(d) > 10 else ""
        print(f"{label[:20]:<20} {m+1:<5} {fi[m]:<10.2f} {fd[m]:<10.2f} {d:+7.2f}{marker}")
    print()

d3_arr = np.array(all_d3)
print(f"\n3D-LR OVERALL: max|Δ| = {np.abs(d3_arr).max():.2f} cm-1, "
      f"RMS = {np.sqrt(np.mean(d3_arr**2)):.2f} cm-1")

# Plot — 2 panels per q: lines + residual
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True,
                          gridspec_kw={'height_ratios': [3, 1.2], 'hspace': 0.05})

colors_3d = '#1f77b4'  # blue
colors_2d = '#d62728'  # red
modes = np.arange(1, 19)

for k, ((qi3, fi3), (qi2, fi2), fd, (g, qidx, qc, label)) in enumerate(
        zip(interp_3d, interp_2d, direct, TEST_QPTS)):
    ax = axes[0, k]
    ax.plot(modes, fd, 'o-', color='black', mfc='white',
            ms=9, lw=1.5, label='Direct 12×12 DFPT', zorder=4)
    ax.plot(modes, fi3, 's', color=colors_3d, ms=7,
            label='6×6 IFC interp.\n(3D-LR, apples-to-apples)', zorder=5)
    ax.plot(modes, fi2, '^', color=colors_2d, ms=7, alpha=0.7,
            label='6×6 IFC interp.\n(2D-LR, production)', zorder=3)
    ax.axhline(0, color='gray', ls=':', lw=0.8)
    ax.set_title(label, fontsize=11)
    ax.set_ylabel('Frequency (cm⁻¹)' if k == 0 else '')
    ax.grid(alpha=0.3)
    if k == 0:
        ax.legend(loc='lower right', fontsize=8.5)

    # residual panel
    axr = axes[1, k]
    d3 = np.array(fi3) - np.array(fd)
    d2 = np.array(fi2) - np.array(fd)
    width = 0.4
    axr.bar(modes - width/2, d3, width, color=colors_3d, alpha=0.7, label='3D-LR')
    axr.bar(modes + width/2, d2, width, color=colors_2d, alpha=0.7, label='2D-LR')
    axr.axhline(0, color='black', lw=0.5)
    axr.axhline(10, color='green', lw=0.5, ls='--', alpha=0.5)
    axr.axhline(-10, color='green', lw=0.5, ls='--', alpha=0.5)
    axr.set_xlabel('Mode index')
    axr.set_ylabel('Δ = interp − direct\n(cm⁻¹)' if k == 0 else '')
    axr.set_xticks([1, 4, 8, 12, 16, 18])
    axr.set_ylim(-30, 30)
    axr.grid(alpha=0.3)
    if k == 0:
        axr.legend(fontsize=8, loc='upper right')

    max3 = np.abs(d3).max()
    max2 = np.abs(d2).max()
    ax.text(0.03, 0.97, f'max|Δ|: 3D={max3:.1f}, 2D={max2:.1f} cm⁻¹',
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(boxstyle='round', fc='white', alpha=0.85))

plt.suptitle('Janus AA Se_Se: 6×6×1 IFC convergence vs direct 12×12 DFPT — green band: ±10 cm⁻¹',
             fontsize=12, y=0.995)
plt.tight_layout()
plt.savefig('qmesh_convergence.png', dpi=160, bbox_inches='tight')
plt.savefig('qmesh_convergence.pdf', bbox_inches='tight')
print("\nSaved: qmesh_convergence.png + .pdf")
