#!/usr/bin/env python3
# Figure 5(d) -- Spin- and layer-resolved band structure of AA-Se/Se (MoSSe-WSSe Janus)
# along M-K-Gamma-K'-M'. Band points colored by <S_z> (out-of-plane spin, diverging map),
# marker size/edge shaded by layer character (W-layer vs Mo-layer).
# npj publication style: serif ~10-11pt, white bg, no title, panel label "(d)".
import os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- locate data relative to this script (no hardcoded remote ROOT) ---
# szproj -> Se_Se -> AA -> Janus_TMDC_4stacks -> QuantumEspresso -> <project root>
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.abspath(os.path.join(
    HERE, '..', '..', '..', '..', '..', 'manuscript', 'figures'))
os.makedirs(OUTDIR, exist_ok=True)

def _isf(s):
    try:
        float(s); return True
    except ValueError:
        return False

def read_plot(fn):
    """Parse a QE bands.x .dat (or .dat.N spin component) file -> (kpts, values[nk,nb])."""
    L = open(fn).read().split('\n')
    m = re.search(r'nbnd=\s*(\d+),\s*nks=\s*(\d+)', L[0])
    nb = int(m.group(1))
    i = 1; ks = []; vals = []
    while i < len(L):
        p = L[i].split()
        if len(p) == 3 and _isf(p[0]):
            ks.append([float(x) for x in p]); i += 1; b = []
            while len(b) < nb:
                b += [float(x) for x in L[i].split()]; i += 1
            vals.append(b)
        else:
            i += 1
    return np.array(ks), np.array(vals)

ks, E   = read_plot(os.path.join(HERE, 'bands_sz.dat'))     # eigenvalues (eV)
_,  SZ  = read_plot(os.path.join(HERE, 'bands_sz.dat.3'))   # <S_z> projection (sigma_3)
nk, nb  = E.shape

# --- layer character (Mo-layer fraction) per (k,band) from projwfc output ---
# atoms 1-3 = MoSSe layer ; atoms 4-6 = WSSe layer.  W-fraction = 1 - Mo-fraction.
st_atom = {}
for line in open(os.path.join(HERE, 'projwfc_sz.out')):
    mm = re.match(r'\s*state #\s*(\d+):\s*atom\s*(\d+)', line)
    if mm:
        st_atom[int(mm.group(1))] = int(mm.group(2))
def _is_mo(s): return st_atom[s] <= 3

MO = np.full((nk, nb), np.nan); ki = -1; bnd = None; mo = tot = 0.0
for line in open(os.path.join(HERE, 'projwfc_sz.out')):
    if re.match(r'\s*k =\s+-?\d', line):
        ki += 1; bnd = None; continue
    if ki < 0:
        continue
    me = re.match(r'\s*====\s*e\(\s*(\d+)\)', line)
    if me:
        bnd = int(me.group(1)); mo = 0.0; tot = 0.0; continue
    if bnd is not None:
        for c, s in re.findall(r'([01]\.\d+)\*\[#\s*(\d+)\]', line):
            c = float(c); s = int(s); tot += c; mo += c if _is_mo(s) else 0.0
        if tot > 0 and 0 <= ki < nk and bnd - 1 < nb:
            MO[ki, bnd - 1] = mo / tot
W_FRAC = 1.0 - MO  # 1 = WSSe layer, 0 = MoSSe layer

# --- k-path coordinate ---
kd = np.zeros(nk)
for i in range(1, nk):
    kd[i] = kd[i-1] + np.linalg.norm(ks[i] - ks[i-1])
hs  = [0, 20, 40, 60, 80]
hsl = ['M', 'K', r'$\Gamma$', "K$'$", "M$'$"]

# --- reference energy: VBM = 0 (true global VBM is the K-VBM, band index 51) ---
VBM_BAND = 51
VBM = E[:, VBM_BAND].max()           # -5.540 eV, located at K
Eref = E - VBM

# verified key points
ikK = 20                              # K
sz_K_vbm  = SZ[ikK, VBM_BAND]        # +0.499
w_K_vbm   = W_FRAC[ikK, VBM_BAND]    # ~0.99 (W-layer)
soc_split = (E[ikK, 51] - E[ikK, 50]) * 1000.0  # meV

# ---------------------------------------------------------------- plotting
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
    'mathtext.fontset': 'cm',        # matches fig5_mj_locking.png (a-c)
    'font.size': 10.5,
    'axes.linewidth': 0.8,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

fig, ax = plt.subplots(figsize=(3.6, 3.3))

X = np.repeat(kd[:, None], nb, axis=1).ravel()
Y = Eref.ravel()
C = SZ.ravel()
Wc = W_FRAC.ravel()

# layer shading: marker size encodes layer character.
# WSSe-layer states larger + opaque, MoSSe-layer states smaller + lighter.
Wfill = np.where(np.isnan(Wc), 0.5, Wc)
size  = 4.0 + 9.0 * Wfill            # 4 (Mo) .. 13 (W)
alpha = 0.45 + 0.45 * Wfill          # 0.45 (Mo) .. 0.90 (W)

# draw strong-|Sz| points last so saturated valley tops sit on top
o = np.argsort(np.abs(C))
sc = ax.scatter(X[o], Y[o], c=C[o], cmap='coolwarm',
                vmin=-0.5, vmax=0.5, s=size[o],
                linewidths=0, alpha=alpha[o], rasterized=True)

ax.set_ylim(-1.5, 2.0)
ax.set_xlim(kd[0], kd[-1])
for i in hs:
    ax.axvline(kd[i], color='0.55', lw=0.5, alpha=0.6)
ax.axhline(0.0, color='0.4', ls='--', lw=0.6)               # VBM reference
ax.set_xticks([kd[i] for i in hs])
ax.set_xticklabels(hsl)
ax.set_ylabel('Energy (eV)')
ax.tick_params(axis='both', which='both', direction='in', length=3.5,
               top=True, right=True)

# colorbar for <S_z>
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.025)
cb.set_label(r'$\langle S_z\rangle$', fontsize=10.5)
cb.set_ticks([-0.5, -0.25, 0.0, 0.25, 0.5])
cb.outline.set_linewidth(0.8)
# force opaque colorbar (scatter alpha bleeds into the colorbar otherwise)
cb.solids.set_alpha(1.0)

# --- annotation: 99.8% Ising-locked K-VBM on WSSe layer ---
# placed in the wide gap window around Gamma so it never hides band points
ax.annotate(r'K-VBM: $\langle S_z\rangle\!=\!+0.499$' + '\n'
            + '99.8% out-of-plane (WSSe)',
            xy=(kd[ikK], 0.0), xytext=(kd[40], 0.62),
            fontsize=7.2, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.28', fc='white',
                      ec='0.55', lw=0.6, alpha=0.95),
            arrowprops=dict(arrowstyle='->', lw=0.8, color='0.25',
                            connectionstyle='arc3,rad=-0.15'))

# type-II K-CBM on MoSSe layer
ax.annotate('K-CBM (MoSSe)',
            xy=(kd[ikK], E[ikK, 52] - VBM),
            xytext=(kd[40], E[ikK, 52] - VBM + 0.42),
            fontsize=7.2, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.22', fc='white',
                      ec='0.55', lw=0.6, alpha=0.95),
            arrowprops=dict(arrowstyle='->', lw=0.8, color='0.25',
                            connectionstyle='arc3,rad=0.15'))

# layer-character legend (marker size proxy)
leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor='0.35',
              markersize=6.5, label='WSSe layer', alpha=0.9),
       Line2D([0], [0], marker='o', color='w', markerfacecolor='0.35',
              markersize=3.2, label='MoSSe layer', alpha=0.7)]
ax.legend(handles=leg, loc='lower left', fontsize=6.6, frameon=True,
          framealpha=0.9, handletextpad=0.3, borderpad=0.35,
          labelspacing=0.25, edgecolor='0.6')

# panel label "(d)": plain-weight serif title above the axes, matching the
# (a)/(b)/(c) panel-letter style in fig5_mj_locking.png (ax.set_title, not a
# bold in-axes corner label -- that placement was overlapping the K-CBM
# scatter cluster in the top-left of the data).
ax.set_title('(d)', fontsize=12, loc='left')

fig.tight_layout(pad=0.5)
png = os.path.join(OUTDIR, 'fig5d_spintexture.png')
pdf = os.path.join(OUTDIR, 'fig5d_spintexture.pdf')
fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(pdf, dpi=300, bbox_inches='tight', facecolor='white')
print('saved:', png)
print('saved:', pdf)
print('k-path  : M-K-Gamma-Kprime-Mprime  (nk=%d, segments at idx %s)' % (nk, hs))
print('VBM ref : %.4f eV (band %d, at K)' % (VBM, VBM_BAND + 1))
print('K-VBM   : <Sz>=%.3f  W-frac=%.3f  SOC-split=%.1f meV' %
      (sz_K_vbm, w_K_vbm, soc_split))
print('Kprime  : <Sz>=%.3f (opposite sign -> Ising/spin-valley locking)' %
      SZ[60, VBM_BAND])
print('K-CBM   : <Sz>=%.3f  Mo-frac=%.3f (type-II)' %
      (SZ[ikK, 52], MO[ikK, 52]))
