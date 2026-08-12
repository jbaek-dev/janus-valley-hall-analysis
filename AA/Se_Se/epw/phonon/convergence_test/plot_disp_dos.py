#!/usr/bin/env python3
"""
Plot phonon dispersion (Γ-M-K-Γ) + DOS side-by-side for Janus AA Se_Se.
Input: matdyn.disp.freq (dispersion), phonon.dos
Output: phonon_disp_dos.png/.pdf
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# -------- Parse dispersion --------
def parse_matdyn_freq(path):
    """Return q-path-distance array, freq array (nq x nbnd)"""
    lines = open(path).read().strip().splitlines()
    header = lines[0]
    # &plot nbnd= 18, nks= 201 /
    nbnd = int(header.split('nbnd=')[1].split(',')[0])
    nks  = int(header.split('nks=')[1].split('/')[0])
    qs = []
    freqs = []
    i = 1
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) >= 3:
            qs.append([float(x) for x in parts[:3]])
            fs = []
            j = i + 1
            while j < len(lines) and len(fs) < nbnd:
                fs.extend(float(x) for x in lines[j].split())
                j += 1
            freqs.append(fs[:nbnd])
            i = j
        else:
            i += 1
    qs = np.array(qs)
    freqs = np.array(freqs)
    # cumulative distance along path
    dq = np.linalg.norm(np.diff(qs, axis=0), axis=1)
    path = np.concatenate(([0], np.cumsum(dq)))
    return path, qs, freqs

path, qs, freqs = parse_matdyn_freq('matdyn.disp.freq')
print(f"Dispersion: {freqs.shape[0]} q-points x {freqs.shape[1]} bands")

# -------- Identify high-symmetry tick locations --------
# Path: M → K → Γ → K' → M'
# segments: 40 + 60 + 60 + 60 + 1 = 221 points
n_MK    = 40
n_KG    = 60
n_GKp   = 60
n_KpMp  = 60
tick_idx = [0, n_MK, n_MK + n_KG, n_MK + n_KG + n_GKp, n_MK + n_KG + n_GKp + n_KpMp]
tick_pos = [path[i] for i in tick_idx]
tick_lab = ['M', 'K', r'$\Gamma$', "K'", "M'"]

# -------- Parse DOS --------
def parse_phonon_dos(path):
    """Return frequency array (cm-1) and DOS array."""
    data = np.loadtxt(path, comments='#')
    return data[:, 0], data[:, 1]

dos_freq, dos_val = parse_phonon_dos('phonon.dos')
print(f"DOS: {len(dos_freq)} freq points, max freq = {dos_freq.max():.1f} cm-1")

# -------- Plot --------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5),
                               sharey=True,
                               gridspec_kw={'width_ratios': [2.5, 1], 'wspace': 0.05})

# Dispersion
for ib in range(freqs.shape[1]):
    ax1.plot(path, freqs[:, ib], 'k-', lw=0.9, alpha=0.85)

# Zero line
ax1.axhline(0, color='red', ls=':', lw=0.6, alpha=0.6)

# Title update
ax1.set_title('Phonon dispersion along M-K-$\\Gamma$-K\'-M\' (valley physics path)')

# High-symmetry vertical lines + labels
for tp in tick_pos[1:-1]:
    ax1.axvline(tp, color='gray', lw=0.5, alpha=0.5)
ax1.set_xticks(tick_pos)
ax1.set_xticklabels(tick_lab)
ax1.set_xlim(path[0], path[-1])
ax1.set_ylabel('Frequency (cm$^{-1}$)')
ax1.set_xlabel('Wave vector')
ax1.grid(alpha=0.25, axis='y')

# Highlight K position
K_idx = tick_idx[1]   # K is the 2nd high-symmetry point in M-K-Γ-K'-M'
Kp_idx = tick_idx[3]  # K' is the 4th
ax1.annotate('K-valley',
             xy=(path[K_idx], 250),
             xytext=(path[K_idx] - 0.08*path[-1], 380),
             fontsize=9, ha='center', color='blue',
             arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7))
ax1.annotate("K'-valley",
             xy=(path[Kp_idx], 250),
             xytext=(path[Kp_idx] + 0.08*path[-1], 380),
             fontsize=9, ha='center', color='red',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))

# DOS panel
ax2.plot(dos_val, dos_freq, 'k-', lw=1.0)
ax2.fill_betweenx(dos_freq, 0, dos_val, alpha=0.2, color='gray')
ax2.set_xlabel('DOS (states/cm$^{-1}$)')
ax2.set_title('Phonon DOS')
ax2.set_xlim(0, dos_val.max() * 1.1)
ax2.grid(alpha=0.25)

# Match y-limits
ymin = min(freqs.min(), 0) - 30
ymax = freqs.max() + 30
ax1.set_ylim(ymin, ymax)
ax2.set_ylim(ymin, ymax)

plt.suptitle('Janus AA Se_Se phonon spectrum  '
             '(PBE + ONCV-FR + SOC, 6×6×1 DFPT + 2D-Fröhlich post-correction)',
             fontsize=10, y=0.99)
plt.tight_layout()
plt.savefig('phonon_disp_dos.png', dpi=160, bbox_inches='tight')
plt.savefig('phonon_disp_dos.pdf', bbox_inches='tight')

# -------- Sanity output --------
print("\n=== Key features ===")
print(f"Max frequency:  {freqs.max():.2f} cm-1")
print(f"Min frequency:  {freqs.min():.2f} cm-1 (negative = imaginary mode)")
print(f"\nPhonon energies at K (mode-by-mode):")
for ib, f in enumerate(freqs[K_idx]):
    print(f"  mode {ib+1:2d}: {f:7.2f} cm-1  =  {f * 0.12398:.2f} meV")

print(f"\nSaved: phonon_disp_dos.png + .pdf")
