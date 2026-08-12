#!/usr/bin/env python3
"""
Post-processing: Berry curvature plot + Valley Chern number
Reads: any berry_wb_results_*.npz (from WannierBerri run or berry_direct.py)
Adapts to actual grid shape automatically.

BZ corner convention — QE hex (a2 = 120° rotation of a1, b1·b2 angle = 60°):
K  = (1/3, 1/3) crystal = (b1+b2)/3    [matches QE band path]
K' = (-1/3,-1/3) crystal = -(b1+b2)/3

Usage:
  python3.11 plot_berry_wb.py [input.npz] [output_tag]
  python3.11 plot_berry_wb.py berry_wb_results_NEW_NK120.npz NEW_NK120
  python3.11 plot_berry_wb.py                              # defaults to NEW_NK120
"""

import sys, os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import griddata as scipy_griddata
from scipy.ndimage import gaussian_filter
import matplotlib as mpl

# ── Parse CLI args ──────────────────────────────────────────────────
INPUT_FILE = sys.argv[1] if len(sys.argv) > 1 else "berry_wb_results_NEW_NK120.npz"
TAG        = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(os.path.basename(INPUT_FILE))[0].replace("berry_wb_results_", "")
VMAX_RAW_FIXED = 15.0  # Set to None to restore automatic scaling for panel (b)
CASE_CODE = Path(__file__).resolve().parents[3].name
CASE_LABEL = {"AA": "AA", "AAp": "AA'", "AB": "AB"}.get(CASE_CODE, CASE_CODE)
STACK_CODE = Path(__file__).resolve().parents[2].name
STACK_LABEL = STACK_CODE.replace("_", "–")
print(f"Reading: {INPUT_FILE}")
print(f"Tag:     {TAG}")

# ── Load results ────────────────────────────────────────────────────
data = np.load(INPUT_FILE)

Omega_z_occ  = data["Omega_z_occ"]    # (Nk1, Nk2)
Omega_z_all  = data["Omega_z"]        # (Nk1, Nk2, nbands)
E_shifted    = data["E_shifted"]       # (Nk1, Nk2, nbands)
recip_lat    = data["recip_lattice"]  # (3, 3)
E_FERMI      = float(data["E_FERMI"])
NUM_WANN     = int(data["NUM_WANN"])

# Use ACTUAL grid dimensions from data shape, not the stored NK
Nk1, Nk2 = Omega_z_occ.shape
print(f"Loaded: grid={Nk1}×{Nk2}, NUM_WANN={NUM_WANN}, E_F={E_FERMI} eV")
print(f"Omega_z_occ range: [{Omega_z_occ.min():.2f}, {Omega_z_occ.max():.2f}] Å²")

# ── Reciprocal lattice (2D) ─────────────────────────────────────────
b1 = recip_lat[0, :2]
b2 = recip_lat[1, :2]
cos_angle = np.dot(b1, b2) / (np.linalg.norm(b1) * np.linalg.norm(b2))
angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
print(f"b1 = ({b1[0]:.6f}, {b1[1]:.6f}), |b1| = {np.linalg.norm(b1):.4f}")
print(f"b2 = ({b2[0]:.6f}, {b2[1]:.6f}), |b2| = {np.linalg.norm(b2):.4f}")
print(f"Angle(b1,b2) = {angle_deg:.1f}°")

# ── Build Γ-centered Cartesian k-grid ───────────────────────────────
fi = np.arange(Nk1) / Nk1
fj = np.arange(Nk2) / Nk2
FI, FJ = np.meshgrid(fi, fj, indexing='ij')

# Shift [0,1) → [-0.5, 0.5) for Γ-centering
FI_c = np.where(FI >= 0.5, FI - 1.0, FI)
FJ_c = np.where(FJ >= 0.5, FJ - 1.0, FJ)
KX_c = FI_c * b1[0] + FJ_c * b2[0]
KY_c = FI_c * b1[1] + FJ_c * b2[1]

# Roll data to match Γ-centered coordinates
si = Nk1 // 2
sj = Nk2 // 2
Omega_z_plot = np.roll(np.roll(Omega_z_occ, si, axis=0), sj, axis=1)
KX_c = np.roll(np.roll(KX_c, si, axis=0), sj, axis=1)
KY_c = np.roll(np.roll(KY_c, si, axis=0), sj, axis=1)

# ── Hexagonal BZ (60° convention) ──────────────────────────────────
# For b1, b2 at ~60°: Wigner-Seitz BZ corners (all equidistant from Γ)
# Alternating K and K' type corners
corners_frac = [(1,1), (-1,2), (-2,1), (-1,-1), (1,-2), (2,-1)]
bz_corners = np.array([(n1*b1 + n2*b2)/3 for n1, n2 in corners_frac])

# Verify: all corners should be at equal distance from Γ
corner_dists = np.linalg.norm(bz_corners, axis=1)
print(f"BZ corner distances: {corner_dists.round(4)} (should be ~equal)")

bz_corners_closed = np.vstack([bz_corners, bz_corners[0]])
bz_path = MplPath(bz_corners_closed)

# K  = (1/3, 1/3)  → corners[0], [2], [4]  (differ by ±b1 or ±b2)
# K' = (-1/3,-1/3)  → corners[1], [3], [5]  (time-reversal partner)
# Note: corner[0]=(1,1)/3=K, corner[1]=(-1,2)/3=K'+b2, corner[2]=(-2,1)/3=K-b1, etc.
K_all  = bz_corners[[0, 2, 4]]   # K-type corners
Kp_all = bz_corners[[3, 1, 5]]   # K'-type corners (reorder so [0] is primary)
M_points = np.array([(bz_corners[i] + bz_corners[(i+1)%6])/2 for i in range(6)])

print(f"K  = ({K_all[0][0]:.4f}, {K_all[0][1]:.4f})  [should be ≈ (0.650, 1.131)]")
print(f"K' = ({Kp_all[0][0]:.4f}, {Kp_all[0][1]:.4f})  [should be ≈ (-0.650, -1.131)]")

# Verify K matches QE convention
K_qe = (b1 + b2) / 3
print(f"QE K=(1/3,1/3): ({K_qe[0]:.4f}, {K_qe[1]:.4f})  match K_all[0]? {np.allclose(K_all[0], K_qe)}")

# ── Signed-log transform ────────────────────────────────────────────
def signed_log(v, threshold=10.0):
    out = np.empty_like(v, dtype=float)
    mask = np.abs(v) > threshold
    out[mask]  = np.log10(np.abs(v[mask])) * np.sign(v[mask])
    out[~mask] = v[~mask] / threshold
    return out

Omega_log = signed_log(Omega_z_plot)

# ── Interpolate for smooth BZ plot ──────────────────────────────────
kx_flat = KX_c.ravel()
ky_flat = KY_c.ravel()
oz_flat = Omega_log.ravel()
oz_raw_flat = Omega_z_plot.ravel()   # raw (un-logged) for panel (b) of Fig 2

translations = [
    np.array([0,0]), b1, -b1, b2, -b2,
    b1+b2, -(b1+b2), b1-b2, -(b1-b2),
]

r_max = np.max(np.linalg.norm(bz_corners, axis=1)) * 1.15
kx_ext, ky_ext, oz_ext, oz_raw_ext = [], [], [], []
for t in translations:
    kx_t = kx_flat + t[0]
    ky_t = ky_flat + t[1]
    r = np.sqrt(kx_t**2 + ky_t**2)
    mask = r < r_max
    kx_ext.append(kx_t[mask])
    ky_ext.append(ky_t[mask])
    oz_ext.append(oz_flat[mask])
    oz_raw_ext.append(oz_raw_flat[mask])

kx_ext = np.concatenate(kx_ext)
ky_ext = np.concatenate(ky_ext)
oz_ext = np.concatenate(oz_ext)
oz_raw_ext = np.concatenate(oz_raw_ext)

ngrid = 500
margin = 0.05
xi = np.linspace(bz_corners[:,0].min()-margin, bz_corners[:,0].max()+margin, ngrid)
yi = np.linspace(bz_corners[:,1].min()-margin, bz_corners[:,1].max()+margin, ngrid)
Xi, Yi = np.meshgrid(xi, yi)

Zi = scipy_griddata((kx_ext, ky_ext), oz_ext, (Xi, Yi), method='linear')
Zi = gaussian_filter(Zi, sigma=1.2)

# Raw (linear-scale) folded map for Fig 2 panel (b)
Zi_raw = scipy_griddata((kx_ext, ky_ext), oz_raw_ext, (Xi, Yi), method='linear')
Zi_raw = gaussian_filter(Zi_raw, sigma=1.2)

pts = np.column_stack([Xi.ravel(), Yi.ravel()])
inside = bz_path.contains_points(pts).reshape(Xi.shape)
Zi[~inside] = np.nan
Zi_raw[~inside] = np.nan

# ════════════════════════════════════════════════════════════════════
#  FIGURE 1: Berry curvature map
# ════════════════════════════════════════════════════════════════════
mpl.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'mathtext.fontset': 'cm', 'axes.linewidth': 0.6,
})

fig, ax = plt.subplots(figsize=(5.5, 5.5))

vabs = min(np.nanmax(np.abs(Zi)), 4.0)
vmin, vmax = -vabs, vabs
levels = np.linspace(vmin, vmax, 300)
norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

cf = ax.contourf(Xi, Yi, Zi, levels=levels, cmap='RdBu_r', norm=norm, extend='both')

# White exterior mask
big = 5
outer = [(-big,-big),(big,-big),(big,big),(-big,big),(-big,-big)]
outer_codes = [MplPath.MOVETO]+[MplPath.LINETO]*3+[MplPath.CLOSEPOLY]
inner = list(bz_corners_closed[::-1])
inner_codes = [MplPath.MOVETO]+[MplPath.LINETO]*(len(inner)-2)+[MplPath.CLOSEPOLY]
ax.add_patch(PathPatch(MplPath(list(outer)+list(inner), outer_codes+inner_codes),
                       facecolor='white', edgecolor='none', zorder=4))

# BZ boundary
ax.plot(bz_corners_closed[:,0], bz_corners_closed[:,1], 'k-', lw=1.4, zorder=6)

# Γ
ax.plot(0, 0, 'o', color='white', ms=7, markeredgecolor='k', markeredgewidth=1.2, zorder=10)
ax.annotate(r'$\Gamma$', (0,0), textcoords='offset points', xytext=(8,-3),
            fontsize=15, fontweight='bold', zorder=10)

# K markers (green circles)
for kpt in K_all:
    ax.plot(*kpt, 'o', color='#1b9e77', ms=7, markeredgecolor='k', markeredgewidth=0.7, zorder=10)
ax.annotate(r'$K$', K_all[0], textcoords='offset points', xytext=(-18, 5),
            fontsize=15, fontweight='bold', color='#1b9e77', zorder=10)

# K' markers (orange squares)
for kpt in Kp_all:
    ax.plot(*kpt, 's', color='#d95f02', ms=7, markeredgecolor='k', markeredgewidth=0.7, zorder=10)
ax.annotate(r"$K'$", Kp_all[0], textcoords='offset points', xytext=(8, 3),
            fontsize=15, fontweight='bold', color='#d95f02', zorder=10)

# M markers (midpoints of BZ edges)
for mpt in M_points:
    ax.plot(*mpt, '+', color='#555555', ms=6, markeredgewidth=1.0, zorder=8)

# Colorbar
cbar = fig.colorbar(cf, ax=ax, shrink=0.75, aspect=28, pad=0.03)
ticks = np.arange(int(np.floor(vmin)), int(np.ceil(vmax))+1)
ticklabels = []
for n in ticks:
    if n < 0:   ticklabels.append(r'$-10^{%d}$' % abs(n))
    elif n == 0: ticklabels.append(r'$0$')
    else:        ticklabels.append(r'$10^{%d}$' % n)
cbar.set_ticks(ticks)
cbar.set_ticklabels(ticklabels)
cbar.set_label(r'$\Omega_z(\mathbf{k})$ [Å$^2$]', fontsize=13, labelpad=8)

pad_ax = 0.15
ax.set_xlim(bz_corners[:,0].min()-pad_ax, bz_corners[:,0].max()+pad_ax)
ax.set_ylim(bz_corners[:,1].min()-pad_ax, bz_corners[:,1].max()+pad_ax)
ax.set_aspect('equal')
ax.set_xlabel(r'$k_x$ [Å$^{-1}$]', fontsize=13)
ax.set_ylabel(r'$k_y$ [Å$^{-1}$]', fontsize=13)
ax.tick_params(direction='in', which='both', top=True, right=True, labelsize=10)
ax.set_title(rf'Berry curvature $\Omega_z$ — {CASE_LABEL} / {STACK_LABEL}  [{TAG}]', fontsize=13, pad=12)

plt.tight_layout()
outbase = f"berry_curvature_{TAG}_"
fig.savefig(outbase + "hexBZ.pdf", dpi=300, bbox_inches='tight')
fig.savefig(outbase + "hexBZ.png", dpi=300, bbox_inches='tight')
print(f"\nSaved: {outbase}hexBZ.pdf/png")
plt.close()


# ════════════════════════════════════════════════════════════════════
#  VALLEY CHERN NUMBER
# ════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Valley Chern Number Calculation")
print("=" * 60)

BZ_area = abs(np.cross(b1, b2))
dk_area = BZ_area / (Nk1 * Nk2)
print(f"BZ area: {BZ_area:.6f} Å⁻², dk: {dk_area:.8f} Å⁻²")

# All equivalent K/K' including periodic images
K_equiv, Kp_equiv = [], []
for g1 in [-1, 0, 1]:
    for g2 in [-1, 0, 1]:
        G = g1*b1 + g2*b2
        for kpt in K_all:  K_equiv.append(kpt + G)
        for kpt in Kp_all: Kp_equiv.append(kpt + G)
K_equiv  = np.array(K_equiv)
Kp_equiv = np.array(Kp_equiv)

# Also include Γ periodic images
Gamma_equiv = []
for g1 in [-1, 0, 1]:
    for g2 in [-1, 0, 1]:
        Gamma_equiv.append(g1*b1 + g2*b2)
Gamma_equiv = np.array(Gamma_equiv)

# Voronoi assignment: each k-point → nearest K, K', or Γ
def min_dist(kx, ky, pts):
    dx = kx[:,:,None] - pts[None,None,:,0]
    dy = ky[:,:,None] - pts[None,None,:,1]
    return np.sqrt(dx**2 + dy**2).min(axis=-1)

dist_K  = min_dist(KX_c, KY_c, K_equiv)
dist_Kp = min_dist(KX_c, KY_c, Kp_equiv)
dist_G  = min_dist(KX_c, KY_c, Gamma_equiv)

# M-point periodic images
M_equiv = []
for g1 in [-1, 0, 1]:
    for g2 in [-1, 0, 1]:
        G = g1*b1 + g2*b2
        for mpt in M_points: M_equiv.append(mpt + G)
M_equiv = np.array(M_equiv)
dist_M = min_dist(KX_c, KY_c, M_equiv)

valley_K  = (dist_K < dist_Kp) & (dist_K < dist_G) & (dist_K < dist_M)
valley_Kp = (dist_Kp < dist_K) & (dist_Kp < dist_G) & (dist_Kp < dist_M)

# Inside BZ mask
pts_grid = np.column_stack([KX_c.ravel(), KY_c.ravel()])
in_bz = bz_path.contains_points(pts_grid).reshape(Nk1, Nk2)

valley_K  &= in_bz
valley_Kp &= in_bz

C_K  = Omega_z_plot[valley_K].sum()  * dk_area / (2*np.pi)
C_Kp = Omega_z_plot[valley_Kp].sum() * dk_area / (2*np.pi)
# Match the direct Kubo log definition: integrate over the full periodic grid.
C_total = Omega_z_occ.sum() * dk_area / (2*np.pi)

print(f"\n  C(K valley)  = {C_K:+.6f}")
print(f"  C(K' valley) = {C_Kp:+.6f}")
print(f"  C(total BZ)  = {C_total:+.6f}")
print(f"  ΔC = C(K)-C(K') = {C_K - C_Kp:+.6f}")

if abs(C_K + C_Kp) < 0.3 * max(abs(C_K), abs(C_Kp), 0.01):
    print("  ✓ Valley contrast: C(K) ≈ -C(K')")
else:
    print(f"  ⚠ Valley contrast ratio: |C(K)+C(K')|/max = {abs(C_K+C_Kp)/max(abs(C_K),abs(C_Kp),0.01):.3f}")

# ── Per-band valley Chern (top valence bands) ──────────────────────
E_rolled = np.roll(np.roll(E_shifted, si, axis=0), sj, axis=1)
Oz_rolled = np.roll(np.roll(Omega_z_all, si, axis=0), sj, axis=1)

E_at_K = E_rolled[valley_K].mean(axis=0)
occ_bands = np.where(E_at_K < 0)[0]
val_top4 = occ_bands[np.argsort(E_at_K[occ_bands])[-4:]][::-1]

print(f"\nTop 4 valence bands at K valley:")
for ib in val_top4:
    Oz_b = Oz_rolled[:, :, ib]
    c_k  = Oz_b[valley_K].sum()  * dk_area / (2*np.pi)
    c_kp = Oz_b[valley_Kp].sum() * dk_area / (2*np.pi)
    print(f"  Band {ib:2d}: E_K={E_at_K[ib]:+.4f} eV | C_K={c_k:+.4f}, C_K'={c_kp:+.4f}, ΔC={c_k-c_kp:+.4f}")


# ════════════════════════════════════════════════════════════════════
#  FIGURE 2: Valley partition + Chern analysis
# ════════════════════════════════════════════════════════════════════
fig2, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))

# Panel (a): Valley partition map
ax = axes[0]
valley_map = np.full_like(KX_c, np.nan)
valley_map[valley_K]  = +1
valley_map[valley_Kp] = -1
valley_map[in_bz & ~valley_K & ~valley_Kp] = 0

ax.pcolormesh(KX_c, KY_c, valley_map, cmap='RdBu', vmin=-1.5, vmax=1.5, shading='nearest')
ax.plot(bz_corners_closed[:,0], bz_corners_closed[:,1], 'k-', lw=1.2)
for kpt in K_all:  ax.plot(*kpt, 'o', color='#1b9e77', ms=7, markeredgecolor='k', markeredgewidth=0.7, zorder=10)
for kpt in Kp_all: ax.plot(*kpt, 's', color='#d95f02', ms=7, markeredgecolor='k', markeredgewidth=0.7, zorder=10)
ax.plot(0, 0, 'ko', ms=4, zorder=10)
ax.set_aspect('equal')
ax.set_title(r'(a) Valley partition', fontsize=12)
ax.set_xlabel(r'$k_x$ [Å$^{-1}$]', fontsize=11)
ax.set_ylabel(r'$k_y$ [Å$^{-1}$]', fontsize=11)

# Panel (b): Ω_z(occ) folded map in hex BZ (linear-scale, same folded data as Fig 1)
ax = axes[1]
if VMAX_RAW_FIXED is None:
    vmax_raw = min(np.nanpercentile(np.abs(Zi_raw), 97), 20)
else:
    vmax_raw = VMAX_RAW_FIXED
pcm = ax.pcolormesh(Xi, Yi, Zi_raw,
                     cmap='RdBu_r', vmin=-vmax_raw, vmax=vmax_raw, shading='auto')
ax.plot(bz_corners_closed[:,0], bz_corners_closed[:,1], 'k-', lw=1.2)
for kpt in K_all:  ax.plot(*kpt, 'o', color='#1b9e77', ms=6, markeredgecolor='k', markeredgewidth=0.5, zorder=10)
for kpt in Kp_all: ax.plot(*kpt, 's', color='#d95f02', ms=6, markeredgecolor='k', markeredgewidth=0.5, zorder=10)
ax.set_aspect('equal')
ax.set_title(r'(b) $\Omega_z^{\mathrm{occ}}(\mathbf{k})$ [Å$^2$]', fontsize=12)
ax.set_xlabel(r'$k_x$ [Å$^{-1}$]', fontsize=11)
fig2.colorbar(pcm, ax=ax, shrink=0.85)

# Panel (c): Chern numbers grouped by integration convention
# Convention 1: Voronoi (C_K, C_Kp computed above)
# Convention 2,3,4: disk of radius r_max in reduced-coords around K/K'
ax = axes[2]

def hex_periodic_r(KX_red, KY_red, k0x, k0y):
    dx = (KX_red - k0x + 0.5) % 1.0 - 0.5
    dy = (KY_red - k0y + 0.5) % 1.0 - 0.5
    return np.sqrt(dx*dx + dy*dy)

# Reduced-coord grid (unshifted 0..1 range) for disk masks
KX_red, KY_red = np.meshgrid(np.arange(Nk1)/Nk1, np.arange(Nk2)/Nk2, indexing='ij')
Om_occ_unroll = Omega_z_occ   # original (un-rolled) reduced-coord grid

def disk_chern(r):
    mK  = hex_periodic_r(KX_red, KY_red, 1/3, 1/3) < r
    mKp = hex_periodic_r(KX_red, KY_red, 2/3, 2/3) < r
    cK  = Om_occ_unroll[mK ].sum() * dk_area / (2*np.pi)
    cKp = Om_occ_unroll[mKp].sum() * dk_area / (2*np.pi)
    return cK, cKp

r_disks = [0.10, 0.20, 0.40]
rows = [('Voronoi', C_K, C_Kp)]
for r in r_disks:
    cK, cKp = disk_chern(r)
    rows.append((f'r={r:.2f}', cK, cKp))

x = np.arange(len(rows))
w = 0.27
cK_vals  = [row[1] for row in rows]
cKp_vals = [row[2] for row in rows]
dC_vals  = [row[1] - row[2] for row in rows]

b1_ = ax.bar(x - w, cK_vals,  w, color='#1b9e77', edgecolor='k', lw=0.5, label=r'$C_K$')
b2_ = ax.bar(x,     cKp_vals, w, color='#d95f02', edgecolor='k', lw=0.5, label=r"$C_{K'}$")
b3_ = ax.bar(x + w, dC_vals,  w, color='#7570b3', edgecolor='k', lw=0.5, label=r'$\Delta C$')

for bars, vals in [(b1_, cK_vals), (b2_, cKp_vals), (b3_, dC_vals)]:
    for bar, val in zip(bars, vals):
        y = bar.get_height()
        yoff = 0.04 if val >= 0 else -0.04
        ax.text(bar.get_x()+bar.get_width()/2, y+yoff, f'{val:+.2f}',
                ha='center', va='bottom' if val >= 0 else 'top',
                fontsize=8, fontweight='bold')

ax.axhline(0, color='k', linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels([row[0] for row in rows], fontsize=10)
ax.set_ylabel('Chern number', fontsize=12)
ax.set_title('(c) Valley Chern vs integration convention', fontsize=12)
ax.legend(fontsize=9, loc='best', ncol=3, frameon=False)
ax.tick_params(labelsize=10)
ax.grid(axis='y', alpha=0.25)

plt.tight_layout()
fig2.savefig(outbase + "valley_chern.png", dpi=300, bbox_inches='tight')
fig2.savefig(outbase + "valley_chern.pdf", dpi=300, bbox_inches='tight')
print(f"Saved: {outbase}valley_chern.png/pdf")

# Text report
with open(outbase + "valley_chern_results.txt", "w") as f:
    f.write(f"Valley Chern Number Results — {CASE_LABEL} {STACK_CODE}  [{TAG}]\n")
    f.write(f"Source: {INPUT_FILE}\n")
    f.write(f"Grid: {Nk1}×{Nk2}×1, E_F={E_FERMI} eV\n")
    f.write(f"K  = (1/3, 1/3) crystal = ({K_all[0][0]:.4f}, {K_all[0][1]:.4f}) Å⁻¹\n")
    f.write(f"K' = (-1/3,-1/3) crystal = ({Kp_all[0][0]:.4f}, {Kp_all[0][1]:.4f}) Å⁻¹\n")
    f.write(f"{'='*50}\n")
    f.write(f"C(K)   = {C_K:+.6f}\n")
    f.write(f"C(K')  = {C_Kp:+.6f}\n")
    f.write(f"C(tot) = {C_total:+.6f}\n")
    f.write(f"ΔC     = {C_K-C_Kp:+.6f}\n\n")
    f.write("Disk integration (reduced-coord radius around K=(1/3,1/3), K'=(2/3,2/3)):\n")
    for r in r_disks:
        cK, cKp = disk_chern(r)
        f.write(f"  r={r:.2f}:  C_K={cK:+.4f}, C_K'={cKp:+.4f}, ΔC={cK-cKp:+.4f}\n")
    f.write("\nPer-band (top valence, Voronoi):\n")
    for ib in val_top4:
        Oz_b = Oz_rolled[:,:,ib]
        c_k  = Oz_b[valley_K].sum()  * dk_area / (2*np.pi)
        c_kp = Oz_b[valley_Kp].sum() * dk_area / (2*np.pi)
        f.write(f"  Band {ib:2d}: E={E_at_K[ib]:+.4f} eV, C_K={c_k:+.4f}, C_K'={c_kp:+.4f}\n")
print(f"Saved: {outbase}valley_chern_results.txt")

plt.close('all')
print("\nDone.")
