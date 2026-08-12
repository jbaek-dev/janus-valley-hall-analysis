#!/usr/bin/env python3
# Phonon dispersion (AA Se-Se) with the dominant intervalley phonon (~120 cm-1 = 14.8 meV)
# overlaid at K. Source: matdyn_asr.disp.freq (matdyn interp, path M-K-G-K'-M').
import re, sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

FREQ = sys.argv[1] if len(sys.argv) > 1 else "/lus/eagle/projects/Janus_TMDC_GPU/jbaek27/Janus_TMDC/qe/AA/Se_Se/epw/phonon/asr_fix/matdyn_asr.disp.freq"
head = open(FREQ).readline()
nbnd = int(re.search(r'nbnd=\s*(\d+)', head).group(1))
nks  = int(re.search(r'nks=\s*(\d+)',  head).group(1))
rest = open(FREQ).read().split('\n', 1)[1]
d = np.array(rest.split(), dtype=float)
nper = d.size // nks
d = d.reshape(nks, nper)
q  = d[:, :nper-nbnd]            # q-coords (cartesian 2pi/a)
fr = d[:, nper-nbnd:]            # 18 frequencies (cm-1)

ds = np.zeros(nks)
ds[1:] = np.cumsum(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1))   # path distance
idx = [0, 40, 100, 160, 220]; lab = ['M', 'K', r'$\Gamma$', "K'", "M'"]   # M-K-G-K'-M'
DOM = 120.0                       # dominant intervalley phonon cm-1 (=14.8 meV)

print("K (idx40) freqs cm-1:", np.round(fr[40], 1))
print("global min freq cm-1:", round(float(fr.min()), 1), " max:", round(float(fr.max()), 1))

fig, ax = plt.subplots(figsize=(7.2, 4.9))
for b in range(nbnd):
    ax.plot(ds, fr[:, b], color='0.30', lw=0.9)
ax.axhline(DOM, color='C3', ls='--', lw=1.6)
ax.text(ds[-1]*0.50, DOM+10, r'dominant intervalley phonon  $\hbar\omega\approx$15 meV (120 cm$^{-1}$)',
        color='C3', fontsize=8.5)
for s in ['K', "K'"]:
    i = idx[lab.index(s)]
    near = fr[i][np.abs(fr[i]-DOM) < 35]
    ax.scatter([ds[i]]*len(near), near, color='C3', zorder=5, s=30)
for i in idx[1:-1]:
    ax.axvline(ds[i], color='0.75', lw=0.8)
ax.axhline(0, color='0.8', lw=0.6)
ax.set_xticks([ds[i] for i in idx]); ax.set_xticklabels(lab)
ax.set_xlim(ds[0], ds[-1]); ax.set_ylim(-40, float(fr.max())+18)
ax.set_ylabel(r'phonon frequency (cm$^{-1}$)')
ax.set_title('Phonon dispersion (AA Se-Se): dominant intervalley phonon sits at K')
ax.annotate('K modes near 120 cm$^{-1}$\n= the valley-killing phonon',
            xy=(ds[40], DOM), xytext=(ds[40]+abs(ds[-1])*0.06, DOM+95),
            arrowprops=dict(arrowstyle='->', color='C3'), fontsize=8, color='C3')
fig.tight_layout()
out = "/lus/eagle/projects/Janus_TMDC_GPU/jbaek27/Janus_TMDC/qe/AA/Se_Se/phonon_dispersion_K.png"
fig.savefig(out, dpi=180); print("saved:", out)
