#!/usr/bin/env python3
"""
PDOS plots for MoSSe/WSSe AA Se_Se bilayer (SOC, j-resolved).

Reads QE projwfc.x output in the same directory.
Outputs (PNG + PDF):
  (1) pdos_element.{png,pdf}        — total DOS + element-resolved (Mo-d, W-d, S-p, Se-p)
  (2) pdos_layer.{png,pdf}          — MoSSe layer vs WSSe layer
  (3) pdos_d_jresolved.{png,pdf}    — Mo/W d-orbitals split into j=3/2, 5/2 (zoom near VBM)
  (4) pdos_all.{png,pdf}            — 3-panel composite of the above

Conventions:
  * Energies shifted so VBM = 0 (E_F = -5.5403 eV → subtract this).
  * SOC: ldos(E) column already sums over m-sublevels for a given (L, j).
  * Atom indexing (from QE input):
      #1 Mo  (MoSSe layer, bottom)
      #2 S   (MoSSe layer, outer)
      #3 Se  (MoSSe layer, interface)
      #4 W   (WSSe layer, top)
      #5 Se  (WSSe layer, interface)
      #6 S   (WSSe layer, outer)
"""
import os, re, glob
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────
HERE     = os.path.dirname(os.path.abspath(__file__))
E_FERMI  = -5.5632           # VBM energy (eV) — shift to 0
VBM      =  0.0
CBM      =  1.1162           # −4.3791 − (−5.5403)
GAP      =  CBM - VBM
SOC_K    =  0.273            # SOC splitting at K (eV), valence band
E_MIN, E_MAX = -8.0, 2.0     # plot window
E_ZOOM   = (-1.2, 1.5)       # Plot 3 zoom window

PREFIX   = "janus_pdos"

# ── Regex for filenames ─────────────────────────────────────────────
RE = re.compile(
    r".*atm#(?P<atm>\d+)\((?P<elem>[A-Za-z]+)\)_wfc#(?P<wfc>\d+)\((?P<orb>[a-z]_j[\d.]+)\)$"
)


def load_tot():
    path = os.path.join(HERE, PREFIX + ".pdos_tot")
    E, dos, pdos = np.loadtxt(path, unpack=True, comments="#")
    return E - E_FERMI, dos


def scan_files():
    """Return list of dicts: atom idx, element, wfc idx, orbital label, filepath."""
    files = glob.glob(os.path.join(HERE, PREFIX + ".pdos_atm#*"))
    out = []
    for f in files:
        m = RE.match(f)
        if not m: continue
        out.append(dict(path=f, atm=int(m['atm']), elem=m['elem'],
                        wfc=int(m['wfc']), orb=m['orb']))
    return out


def read_ldos(path):
    """Return (E_shifted, ldos) — ldos is the 2nd column, sum over m."""
    arr = np.loadtxt(path, comments="#")
    return arr[:, 0] - E_FERMI, arr[:, 1]


def sum_ldos(records, filt):
    """Sum ldos over records matching filt(record) → True. Returns (E, total)."""
    E_ref = None
    tot   = None
    for rec in records:
        if not filt(rec): continue
        E, y = read_ldos(rec['path'])
        if E_ref is None:
            E_ref = E
            tot = np.zeros_like(y)
        tot += y
    return E_ref, tot


# ── Load all data ────────────────────────────────────────────────────
E_tot, DOS_tot = load_tot()
records = scan_files()
print(f"Loaded {len(records)} j-resolved PDOS files")

# Element-resolved sums
E_ref, Mo_d = sum_ldos(records, lambda r: r['elem']=='Mo' and r['orb'].startswith('d_'))
_,     W_d  = sum_ldos(records, lambda r: r['elem']=='W'  and r['orb'].startswith('d_'))
_,     S_p  = sum_ldos(records, lambda r: r['elem']=='S'  and r['orb'].startswith('p_'))
_,     Se_p = sum_ldos(records, lambda r: r['elem']=='Se' and r['orb'].startswith('p_'))

# Layer-resolved: MoSSe = atoms 1,2,3; WSSe = atoms 4,5,6 (all orbitals)
_, MoSSe_all = sum_ldos(records, lambda r: r['atm'] in (1, 2, 3))
_, WSSe_all  = sum_ldos(records, lambda r: r['atm'] in (4, 5, 6))

# j-resolved d-orbitals
_, Mo_d_j32 = sum_ldos(records, lambda r: r['elem']=='Mo' and r['orb']=='d_j1.5')
_, Mo_d_j52 = sum_ldos(records, lambda r: r['elem']=='Mo' and r['orb']=='d_j2.5')
_, W_d_j32  = sum_ldos(records, lambda r: r['elem']=='W'  and r['orb']=='d_j1.5')
_, W_d_j52  = sum_ldos(records, lambda r: r['elem']=='W'  and r['orb']=='d_j2.5')

# ── Publication rcParams ─────────────────────────────────────────────
mpl.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'mathtext.fontset': 'cm',
    'axes.linewidth': 0.8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 4.5, 'ytick.major.size': 4.5,
    'xtick.minor.size': 2.5, 'ytick.minor.size': 2.5,
    'legend.frameon': False, 'legend.fontsize': 10,
    'savefig.bbox': 'tight', 'savefig.dpi': 300,
})

C_GAP   = '#ffe9c2'
C_MO    = '#1f77b4'
C_W     = '#d62728'
C_S     = '#2ca02c'
C_SE    = '#ff7f0e'
C_LAY1  = '#377eb8'   # MoSSe
C_LAY2  = '#e41a1c'   # WSSe


def dress_axes(ax, xlim=(E_MIN, E_MAX), ymax=None, ylabel="DOS (states / eV)"):
    ax.axvspan(VBM, CBM, color=C_GAP, alpha=0.6, zorder=0, lw=0)
    ax.axvline(VBM, color='k', ls='--', lw=0.7, zorder=1)
    ax.axvline(CBM, color='k', ls='--', lw=0.7, zorder=1)
    ax.set_xlabel(r'$E - E_{\mathrm{VBM}}$ (eV)', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlim(xlim)
    if ymax is not None: ax.set_ylim(0, ymax)
    ax.minorticks_on()


def annotate_gap(ax, y_frac=0.9):
    ymin, ymax = ax.get_ylim()
    y = ymin + y_frac*(ymax - ymin)
    ax.annotate(f'gap = {GAP:.3f} eV', xy=((VBM+CBM)/2, y),
                ha='center', va='center',
                fontsize=9.5, color='#8a6d1a',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#c9a14a', lw=0.6))


# ════════════════════════════════════════════════════════════════════
# PLOT 1: Element-resolved PDOS
# ════════════════════════════════════════════════════════════════════
def plot_element(ax):
    ax.fill_between(E_tot, DOS_tot, 0, color='0.82', lw=0, label='Total DOS', zorder=2)
    ax.plot(E_ref, Mo_d, color=C_MO, lw=1.4, label='Mo $d$', zorder=5)
    ax.plot(E_ref, W_d,  color=C_W,  lw=1.4, label='W $d$',  zorder=5)
    ax.plot(E_ref, S_p,  color=C_S,  lw=1.2, label='S $p$ (both layers)', zorder=4)
    ax.plot(E_ref, Se_p, color=C_SE, lw=1.2, label='Se $p$ (both layers)', zorder=4)
    # crop to window
    m = (E_tot >= E_MIN) & (E_tot <= E_MAX)
    ymax = max(DOS_tot[m].max(), Mo_d[m].max(), W_d[m].max()) * 1.08
    dress_axes(ax, ymax=ymax)
    annotate_gap(ax)
    ax.legend(loc='upper left', ncol=1)
    ax.set_title('(a) Element-resolved PDOS — MoSSe / WSSe (AAp, Se–Se)', fontsize=12)


# ════════════════════════════════════════════════════════════════════
# PLOT 2: Layer-resolved PDOS
# ════════════════════════════════════════════════════════════════════
def plot_layer(ax):
    ax.fill_between(E_ref, MoSSe_all, 0, color=C_LAY1, alpha=0.35, lw=0,
                    label='MoSSe layer (Mo + S + Se)', zorder=3)
    ax.plot(E_ref, MoSSe_all, color=C_LAY1, lw=1.3, zorder=4)
    ax.fill_between(E_ref, WSSe_all, 0, color=C_LAY2, alpha=0.35, lw=0,
                    label='WSSe layer (W + Se + S)', zorder=3)
    ax.plot(E_ref, WSSe_all, color=C_LAY2, lw=1.3, zorder=4)

    m = (E_ref >= E_MIN) & (E_ref <= E_MAX)
    ymax = max(MoSSe_all[m].max(), WSSe_all[m].max()) * 1.08
    dress_axes(ax, ymax=ymax)
    annotate_gap(ax)

    # Indicate which layer owns VBM / CBM via small arrows (read off the data)
    i_vbm = np.argmin(np.abs(E_ref - (VBM - 0.05)))
    vbm_owner = 'MoSSe' if MoSSe_all[i_vbm] > WSSe_all[i_vbm] else 'WSSe'
    i_cbm = np.argmin(np.abs(E_ref - (CBM + 0.05)))
    cbm_owner = 'MoSSe' if MoSSe_all[i_cbm] > WSSe_all[i_cbm] else 'WSSe'

    ax.text(VBM - 0.1, ymax*0.62, f'VBM: {vbm_owner}', ha='right', fontsize=10,
            color=C_LAY1 if vbm_owner=='MoSSe' else C_LAY2, fontweight='bold')
    ax.text(CBM + 0.1, ymax*0.62, f'CBM: {cbm_owner}', ha='left', fontsize=10,
            color=C_LAY1 if cbm_owner=='MoSSe' else C_LAY2, fontweight='bold')

    ax.legend(loc='upper left')
    ax.set_title('(b) Layer-resolved PDOS', fontsize=12)


# ════════════════════════════════════════════════════════════════════
# PLOT 3: Mo vs W d-orbitals, j-resolved (zoom ±1 eV around VBM/CBM)
# ════════════════════════════════════════════════════════════════════
def plot_d_jresolved(ax):
    ax.plot(E_ref, Mo_d_j52, color=C_MO, lw=1.6,
            label=r'Mo $d_{j=5/2}$', zorder=5)
    ax.plot(E_ref, Mo_d_j32, color=C_MO, lw=1.4, ls='--',
            label=r'Mo $d_{j=3/2}$', zorder=5)
    ax.plot(E_ref, W_d_j52,  color=C_W,  lw=1.6,
            label=r'W $d_{j=5/2}$',  zorder=5)
    ax.plot(E_ref, W_d_j32,  color=C_W,  lw=1.4, ls='--',
            label=r'W $d_{j=3/2}$',  zorder=5)

    m = (E_ref >= E_ZOOM[0]) & (E_ref <= E_ZOOM[1])
    ymax = max(Mo_d_j52[m].max(), Mo_d_j32[m].max(),
               W_d_j52[m].max(),  W_d_j32[m].max()) * 1.12
    dress_axes(ax, xlim=E_ZOOM, ymax=ymax)

    # SOC splitting at K, marker at VBM and VBM−ΔSOC
    ax.annotate('', xy=(VBM, ymax*0.80), xytext=(VBM - SOC_K, ymax*0.80),
                arrowprops=dict(arrowstyle='<->', color='#555555', lw=1.0))
    ax.text(VBM - SOC_K/2, ymax*0.85, rf'$\Delta_{{\mathrm{{SOC}}}}^{{K}} = {SOC_K*1000:.0f}$ meV',
            ha='center', fontsize=10, color='#444')

    ax.legend(loc='upper left', ncol=2, fontsize=9.5)
    ax.set_title('(c) $d$-orbital PDOS, $j$-resolved (zoom near VBM/CBM)', fontsize=12)


# ── Save individual + combined ───────────────────────────────────────
def save(fig, name):
    for ext in ('png', 'pdf'):
        out = os.path.join(HERE, f'{name}.{ext}')
        fig.savefig(out)
        print(f'Saved: {out}')
    plt.close(fig)


# (1) element
fig, ax = plt.subplots(figsize=(7.4, 4.8))
plot_element(ax); plt.tight_layout()
save(fig, 'pdos_element')

# (2) layer
fig, ax = plt.subplots(figsize=(7.4, 4.8))
plot_layer(ax); plt.tight_layout()
save(fig, 'pdos_layer')

# (3) d-orbital, j-resolved zoom
fig, ax = plt.subplots(figsize=(7.4, 4.8))
plot_d_jresolved(ax); plt.tight_layout()
save(fig, 'pdos_d_jresolved')

# (all) composite
fig, axes = plt.subplots(3, 1, figsize=(8.5, 12.0))
plot_element(axes[0])
plot_layer(axes[1])
plot_d_jresolved(axes[2])
plt.tight_layout()
save(fig, 'pdos_all')

# ── Companion text report ────────────────────────────────────────────
def integrate_near(E, y, e0, e1):
    m = (E >= e0) & (E <= e1)
    return np.trapz(y[m], E[m])

txt = os.path.join(HERE, 'pdos_report.txt')
with open(txt, 'w') as f:
    f.write("PDOS summary — AAp Se_Se (SOC)\n")
    f.write(f"VBM = 0 eV (E_F = {E_FERMI} eV shifted)\n")
    f.write(f"CBM = {CBM:.4f} eV,  gap = {GAP:.4f} eV\n")
    f.write(f"SOC splitting at K (valence): Delta_SOC = {SOC_K*1000:.1f} meV\n\n")

    # Integrated states 0.5 eV below VBM (hole pocket proxy)
    e0, e1 = VBM - 0.5, VBM
    f.write(f"Integrated states in [VBM-0.5, VBM] = [{e0:.2f}, {e1:.2f}] eV:\n")
    f.write(f"  MoSSe layer total:   {integrate_near(E_ref, MoSSe_all, e0, e1):.4f}\n")
    f.write(f"  WSSe  layer total:   {integrate_near(E_ref, WSSe_all,  e0, e1):.4f}\n")
    rat = integrate_near(E_ref, MoSSe_all, e0, e1) / max(integrate_near(E_ref, WSSe_all, e0, e1), 1e-9)
    f.write(f"  ratio MoSSe/WSSe:    {rat:.2f}  (>>1 ⇒ hole on MoSSe;  <<1 ⇒ hole on WSSe)\n")
    f.write(f"  Mo d-total:          {integrate_near(E_ref, Mo_d, e0, e1):.4f}\n")
    f.write(f"  W  d-total:          {integrate_near(E_ref, W_d,  e0, e1):.4f}\n")
    f.write(f"  Mo d_j=5/2:          {integrate_near(E_ref, Mo_d_j52, e0, e1):.4f}\n")
    f.write(f"  Mo d_j=3/2:          {integrate_near(E_ref, Mo_d_j32, e0, e1):.4f}\n")
    f.write(f"  W  d_j=5/2:          {integrate_near(E_ref, W_d_j52,  e0, e1):.4f}\n")
    f.write(f"  W  d_j=3/2:          {integrate_near(E_ref, W_d_j32,  e0, e1):.4f}\n\n")

    # Integrated states 0.5 eV above CBM (electron pocket proxy)
    e0, e1 = CBM, CBM + 0.5
    f.write(f"Integrated states in [CBM, CBM+0.5] = [{e0:.2f}, {e1:.2f}] eV:\n")
    f.write(f"  MoSSe layer total:   {integrate_near(E_ref, MoSSe_all, e0, e1):.4f}\n")
    f.write(f"  WSSe  layer total:   {integrate_near(E_ref, WSSe_all,  e0, e1):.4f}\n")
    f.write(f"  Mo d-total:          {integrate_near(E_ref, Mo_d, e0, e1):.4f}\n")
    f.write(f"  W  d-total:          {integrate_near(E_ref, W_d,  e0, e1):.4f}\n")

print(f'Saved: {txt}')
print('Done.')
