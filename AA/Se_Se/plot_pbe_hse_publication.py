"""
Publication-quality PBE/HSE06 band figures for Janus AA Se_Se (post-2D-fix).

Two deliverables:
  (1) pbe_hse_overlay_pub.{pdf,png}      -- black PBE + red HSE06 on one panel
  (2) pbe_hse_sidebyside_pub.{pdf,png}   -- left PBE (black) | right HSE06 (red)

Inputs (both no-2D, no-D3, same SCF geometry):
  PBE: band/soc_no2D/Se_Se_soc_no2D.dat   (QE bands.x output, SOC)
  HSE: hse/wannier/janus_hse_band.dat     (Wannier interpolation)

Energy zero  : valence-band maximum (VBM) of each method
Window       : +/- 5 eV
Path         : M - K - Gamma - K' - M'
Style        : OriginPro-like (4-side frame, inward ticks on all sides)
"""
import os
import re
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon, FancyArrowPatch
from matplotlib.lines import Line2D

HEV = 27.211386
BASE = os.path.dirname(os.path.abspath(__file__))

# -------- colors / style --------
C_PBE = "#111111"   # near-black
C_HSE = "#d11212"   # red
LW    = 1.0
EWIN  = 5.0         # +/- eV window

PBE_DAT = f"{BASE}/band/soc_no2D/Se_Se_soc_no2D.dat"
HSE_DAT = f"{BASE}/hse/wannier/janus_hse_band.dat"
PBE_XML = f"{BASE}/epw/tmp/janus_epw_Se_Se.save/data-file-schema.xml"
HSE_XML = f"{BASE}/hse/scf/tmp/janus_hse_Se_Se.save/data-file-schema.xml"

LABELS = ["M", "K", r"$\Gamma$", "K'", "M'"]


# ----------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------
def load_pbe_qe_band(filepath):
    with open(filepath) as f:
        text = f.read()
    m = re.search(r"nbnd=\s*(\d+).*nks=\s*(\d+)", text)
    nbnd, nks = int(m.group(1)), int(m.group(2))
    body = text.split("/", 1)[1].strip()
    lines = body.split("\n")
    n_e_lines = (nbnd + 9) // 10
    kpts, energies = [], []
    for i in range(nks):
        idx = i * (1 + n_e_lines)
        k = list(map(float, lines[idx].split()))
        e_str = " ".join(lines[idx + 1: idx + 1 + n_e_lines])
        e = list(map(float, e_str.split()))
        kpts.append(k)
        energies.append(e)
    return np.array(kpts), np.array(energies)


def load_wannier_band(filepath):
    """Wannier band.dat: (dist, energy) pairs; bands separated by blank
    lines OR each new band restarts at dist=0."""
    with open(filepath) as f:
        text = f.read()
    bands, cur = [], []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            if cur:
                bands.append(np.array(cur)); cur = []
            continue
        p = s.split()
        if len(p) == 2:
            d, e = float(p[0]), float(p[1])
            if d == 0.0 and cur:
                bands.append(np.array(cur)); cur = []
            cur.append([d, e])
    if cur:
        bands.append(np.array(cur))
    return bands


def find_global_vbm(xml_path):
    root = ET.parse(xml_path).getroot()
    vbm = -1e10
    for ke in root.findall(".//ks_energies"):
        e = [float(x) * HEV for x in ke.find("eigenvalues").text.split()]
        o = [float(x) for x in ke.find("occupations").text.split()]
        nocc = sum(1 for occ in o if occ > 0.5)
        if nocc > 0 and e[nocc - 1] > vbm:
            vbm = e[nocc - 1]
    return vbm


def kdist(kpts):
    d = np.zeros(len(kpts))
    for i in range(1, len(kpts)):
        d[i] = d[i - 1] + np.linalg.norm(kpts[i] - kpts[i - 1])
    return d


# ----------------------------------------------------------------------
# Load + reference to VBM
# ----------------------------------------------------------------------
print("Loading PBE band ...")
pbe_kpts, pbe_e = load_pbe_qe_band(PBE_DAT)
pbe_dist = kdist(pbe_kpts)
pbe_x = pbe_dist / pbe_dist[-1]
print(f"  PBE: {pbe_kpts.shape[0]} k-pts, {pbe_e.shape[1]} bands")

print("Loading HSE Wannier band ...")
hse_bands = load_wannier_band(HSE_DAT)
hse_max = max(b[:, 0].max() for b in hse_bands)
print(f"  HSE: {len(hse_bands)} bands")

print("VBMs ...")
pbe_vbm = find_global_vbm(PBE_XML)
hse_vbm = find_global_vbm(HSE_XML)
print(f"  PBE VBM = {pbe_vbm:.4f} eV | HSE VBM = {hse_vbm:.4f} eV")

# High-symmetry x positions (from bands_pp.out / labelinfo), normalized to [0,1]
pbe_hs_dist = [0.0, 0.3329, 1.0022, 1.6715, 2.0048]
HS_X = [d / pbe_dist[-1] for d in pbe_hs_dist]   # M K G K' M'  in [0,1]
K_X, G_X, KP_X = HS_X[1], HS_X[2], HS_X[3]

# PBE energies referenced to VBM, on the normalized x-axis
PBE_E0 = pbe_e - pbe_vbm

# HSE bands as list of (x_norm, E-VBM)
HSE_PLOT = [np.column_stack([b[:, 0] / hse_max, b[:, 1] - hse_vbm]) for b in hse_bands]


# ----------------------------------------------------------------------
# Gap diagnostics (direct gap at K)
# ----------------------------------------------------------------------
NOCC_PBE = 52   # occupied spinor bands (from SCF data-file-schema.xml)

def _pbe_col(x):
    """Sorted PBE eigenvalues (VBM-referenced) at the k-point nearest x."""
    return np.sort(PBE_E0[int(np.argmin(np.abs(pbe_x - x))), :])

def _hse_col(x):
    """Sorted HSE Wannier eigenvalues (VBM-referenced) at the column nearest x."""
    return np.sort(np.array([b[int(np.argmin(np.abs(b[:, 0] - x))), 1]
                             for b in HSE_PLOT]))

def pbe_gap_at(x):
    c = _pbe_col(x)
    return c[NOCC_PBE - 1], c[NOCC_PBE], c[NOCC_PBE] - c[NOCC_PBE - 1]

# HSE valence/conduction split at midgap (no occupations in Wannier output).
_HSE_CBM = min(c[c > 0.3].min() for c in (_hse_col(x) for x in np.linspace(0, 1, 400)))
_HSE_MID = 0.5 * _HSE_CBM

def hse_gap_at(x):
    c = _hse_col(x)
    vb = c[c < _HSE_MID].max()
    cb = c[c > _HSE_MID].min()
    return vb, cb, cb - vb

pbe_K = pbe_gap_at(K_X)
hse_K = hse_gap_at(K_X)
print(f"  PBE K-direct gap = {pbe_K[2]:.3f} eV (VB {pbe_K[0]:.3f}, CB {pbe_K[1]:.3f})")
print(f"  HSE K-direct gap = {hse_K[2]:.3f} eV (VB {hse_K[0]:.3f}, CB {hse_K[1]:.3f})")
print(f"  Delta(HSE-PBE)   = {hse_K[2]-pbe_K[2]:+.3f} eV")

# Fundamental (global) gaps -- VBM is referenced to 0
PBE_CBM_G = min(_pbe_col(x)[NOCC_PBE] for x in pbe_x)
PBE_VBM_G = max(_pbe_col(x)[NOCC_PBE - 1] for x in pbe_x)
PBE_FUND = PBE_CBM_G - PBE_VBM_G
HSE_FUND = _HSE_CBM - 0.0
print(f"  PBE fundamental gap = {PBE_FUND:.3f} eV | HSE fundamental gap = {HSE_FUND:.3f} eV")


# ----------------------------------------------------------------------
# Shared styling helpers
# ----------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "ytick.minor.size": 3,
    "xtick.top": True,
    "ytick.right": True,
    "ytick.minor.visible": True,
    "savefig.dpi": 600,
})


def style_panel(ax, ylabel=True, show_gridlines=True):
    ax.set_xlim(0, 1)
    ax.set_ylim(-EWIN, EWIN)
    ax.set_xticks(HS_X)
    ax.set_xticklabels(LABELS, fontsize=14)
    ax.set_yticks(range(-int(EWIN), int(EWIN) + 1, 1))
    ax.tick_params(axis="y", labelsize=12)
    ax.tick_params(which="both", top=True, right=True)
    if ylabel:
        ax.set_ylabel(r"$E - E_{\mathrm{VBM}}$ (eV)", fontsize=14)
    # E = 0 reference
    ax.axhline(0, color="0.25", lw=0.8, ls=(0, (5, 4)), zorder=0.5)
    # high-symmetry vertical lines (interior points only)
    if show_gridlines:
        for x in (K_X, G_X, KP_X):
            ax.axvline(x, color="0.55", lw=0.6, zorder=0.4)


def draw_bz_inset(ax, loc=(0.045, 0.68, 0.30, 0.30), fs=9):
    """Hexagonal Brillouin zone with the M-K-Gamma path, on an opaque
    white card so it reads cleanly over the bands."""
    iax = ax.inset_axes(loc)
    iax.set_aspect("equal")
    iax.set_xticks([]); iax.set_yticks([])
    for s in iax.spines.values():
        s.set_edgecolor("0.45"); s.set_linewidth(0.8)
    iax.set_facecolor("white")
    iax.patch.set_alpha(0.96)
    iax.set_zorder(20)

    R = 1.0
    # pointy-top hexagon -> K points sit on the corners (angles 30,90,...)
    hexp = RegularPolygon((0, 0), numVertices=6, radius=R,
                          orientation=0, fill=False, ec="0.15", lw=1.2)
    iax.add_patch(hexp)
    G_pt = np.array([0.0, 0.0])
    K_pt = np.array([R * np.cos(np.deg2rad(30)), R * np.sin(np.deg2rad(30))])   # corner
    mK_pt = -K_pt                                                              # opposite corner
    M_pt = np.array([R * np.cos(np.deg2rad(30)), 0.0])                         # edge midpoint (angle 0)

    # path  Gamma -> M -> K  (solid) and Gamma -> -K (dashed, echoes -K leg)
    iax.plot([G_pt[0], M_pt[0]], [G_pt[1], M_pt[1]], color=C_HSE, lw=1.5, zorder=3)
    iax.plot([M_pt[0], K_pt[0]], [M_pt[1], K_pt[1]], color=C_HSE, lw=1.5, zorder=3)
    iax.plot([G_pt[0], mK_pt[0]], [G_pt[1], mK_pt[1]], color=C_HSE, lw=1.2,
             ls=(0, (3, 2)), zorder=3)
    for p in (G_pt, M_pt, K_pt, mK_pt):
        iax.plot(*p, "o", ms=3.4, color="0.1", zorder=4)
    iax.text(G_pt[0] - 0.06, G_pt[1] - 0.34, r"$\Gamma$", fontsize=fs, ha="center", va="top")
    iax.text(M_pt[0] + 0.12, M_pt[1] - 0.10, "M", fontsize=fs, ha="left", va="top")
    iax.text(K_pt[0] + 0.10, K_pt[1] + 0.06, "K", fontsize=fs, ha="left", va="bottom")
    iax.text(mK_pt[0] - 0.10, mK_pt[1] - 0.06, "-K", fontsize=fs, ha="right", va="top")
    iax.set_xlim(-1.45, 1.55)
    iax.set_ylim(-1.45, 1.45)
    return iax


# ----------------------------------------------------------------------
# FIGURE 1 -- overlay
# ----------------------------------------------------------------------
def make_overlay(show_gap=True, show_bz=True, show_tag=True):
    fig, ax = plt.subplots(figsize=(5.0, 6.2))
    for b in range(PBE_E0.shape[1]):
        ax.plot(pbe_x, PBE_E0[:, b], color=C_PBE, lw=LW, zorder=2)
    for band in HSE_PLOT:
        ax.plot(band[:, 0], band[:, 1], color=C_HSE, lw=LW, zorder=3)
    style_panel(ax, ylabel=True, show_gridlines=True)

    if show_bz:
        draw_bz_inset(ax, loc=(0.035, 0.66, 0.30, 0.30))

    if show_tag:
        ax.text(0.5, 0.973, "AA Se–Se", transform=ax.transAxes,
                ha="center", va="top", fontsize=11.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.30", fc="#ffe27a",
                          ec="0.4", lw=0.8))

    if show_gap:
        txt = ("$E_g$ at K (direct)\n"
               f"PBE  {pbe_K[2]:.2f} eV\n"
               f"HSE06  {hse_K[2]:.2f} eV\n"
               f"$\\Delta$ +{hse_K[2]-pbe_K[2]:.2f} eV")
        ax.text(0.030, 0.035, txt, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.22", fc="white",
                          ec="0.5", lw=0.6, alpha=0.96))

    fig.tight_layout(pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{BASE}/pbe_hse_overlay_pub.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("saved overlay")


# ----------------------------------------------------------------------
# FIGURE 2 -- side by side
# ----------------------------------------------------------------------
def make_sidebyside(show_gap=True, show_bz=True):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.6, 5.6), sharey=True,
                                   gridspec_kw={"wspace": 0.14})
    # left: PBE
    for b in range(PBE_E0.shape[1]):
        axL.plot(pbe_x, PBE_E0[:, b], color=C_PBE, lw=LW, zorder=2)
    style_panel(axL, ylabel=True, show_gridlines=True)
    # right: HSE
    for band in HSE_PLOT:
        axR.plot(band[:, 0], band[:, 1], color=C_HSE, lw=LW, zorder=2)
    style_panel(axR, ylabel=False, show_gridlines=True)

    # material tag, top-center spanning
    fig.text(0.5, 0.965, "Janus AA Se–Se", ha="center", va="top",
             fontsize=12.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.30", fc="#ffe27a",
                       ec="0.4", lw=0.8))

    if show_bz:
        draw_bz_inset(axL, loc=(0.58, 0.63, 0.33, 0.33))

    if show_gap:
        axL.text(0.955, 0.040,
                 f"$E_g$ = {PBE_FUND:.2f} eV\n$E_g^{{K}}$ = {pbe_K[2]:.2f} eV",
                 transform=axL.transAxes, ha="right", va="bottom", fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="0.5",
                           lw=0.7, alpha=0.96))
        axR.text(0.955, 0.040,
                 f"$E_g$ = {HSE_FUND:.2f} eV\n$E_g^{{K}}$ = {hse_K[2]:.2f} eV",
                 transform=axR.transAxes, ha="right", va="bottom", fontsize=10,
                 color=C_HSE,
                 bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="0.5",
                           lw=0.7, alpha=0.96))

    fig.tight_layout(pad=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{BASE}/pbe_hse_sidebyside_pub.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("saved side-by-side")


if __name__ == "__main__":
    make_overlay(show_bz=False)
    make_sidebyside(show_bz=False)
    print("DONE")
