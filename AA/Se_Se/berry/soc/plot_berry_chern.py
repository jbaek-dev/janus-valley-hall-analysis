#!/usr/bin/env python3
"""
Post-processing: Berry curvature plot + Valley Chern number
Reads: berry_wb_results.npz (from run_berry_wannierberri.py)
Saves: berry_curvature_wb_hexBZ.png/pdf, valley_chern_results.txt

Can run locally (only numpy + matplotlib needed, no WannierBerri).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import griddata as scipy_griddata
import matplotlib as mpl

# ── Load results ────────────────────────────────────────────────────
data = np.load("berry_wb_results.npz")
Omega_z_occ  = data["Omega_z_occ"]    # (NK, NK)  occupied-band sum
Omega_z_all  = data["Omega_z"]        # (NK, NK, nbands)
E_shifted    = data["E_shifted"]       # (NK, NK, nbands)
kpoints      = data["kpoints"]        # (nk, 3)   fractional
recip_lat    = data["recip_lattice"]  # (3, 3)    Å⁻¹
NK           = int(data["NK"])
E_FERMI      = float(data["E_FERMI"])
NUM_WANN     = int(data["NUM_WANN"])

print(f"Loaded: NK={NK}, NUM_WANN={NUM_WANN}, E_F={E_FERMI} eV")
print(f"Omega_z_occ shape: {Omega_z_occ.shape}")

# ── Reciprocal lattice vectors (2D) ────────────────────────────────
b1 = recip_lat[0, :2]  # (bx, by) of b1
b2 = recip_lat[1, :2]  # (bx, by) of b2
print(f"b1 = ({b1[0]:.6f}, {b1[1]:.6f})")
print(f"b2 = ({b2[0]:.6f}, {b2[1]:.6f})")

# ── Cartesian k-coordinates from fractional ─────────────────────────
# Grid: fractional coords are (i/NK, j/NK, 0) for i,j in [0, NK)
fi = np.arange(NK) / NK
fj = np.arange(NK) / NK
FI, FJ = np.meshgrid(fi, fj, indexing='ij')

# k_cart = f1 * b1 + f2 * b2
KX = FI * b1[0] + FJ * b2[0]
KY = FI * b1[1] + FJ * b2[1]

# ── Shift to Γ-centered ────────────────────────────────────────────
# Original grid is [0,1) × [0,1) in fractional → shift to [-0.5, 0.5)
FI_c = np.where(FI >= 0.5, FI - 1.0, FI)
FJ_c = np.where(FJ >= 0.5, FJ - 1.0, FJ)
KX_c = FI_c * b1[0] + FJ_c * b2[0]
KY_c = FI_c * b1[1] + FJ_c * b2[1]

# Also need to roll the data arrays correspondingly
shift_i = NK // 2
shift_j = NK // 2
Omega_z_plot = np.roll(np.roll(Omega_z_occ, shift_i, axis=0), shift_j, axis=1)
KX_c = np.roll(np.roll(KX_c, shift_i, axis=0), shift_j, axis=1)
KY_c = np.roll(np.roll(KY_c, shift_i, axis=0), shift_j, axis=1)

# ── Hexagonal BZ corners ───────────────────────────────────────────
corners_frac = [(2, 1), (1, 2), (-1, 1), (-2, -1), (-1, -2), (1, -1)]
bz_corners = np.array([(n1*b1 + n2*b2)/3 for n1, n2 in corners_frac])
bz_corners_closed = np.vstack([bz_corners, bz_corners[0]])

K_all  = bz_corners[[1, 3, 5]]   # K-type corners
Kp_all = bz_corners[[0, 2, 4]]   # K′-type corners
M_points = np.array([(bz_corners[i] + bz_corners[(i+1)%6])/2 for i in range(6)])

bz_path = MplPath(bz_corners_closed)

print(f"\nK  = ({K_all[0][0]:.4f}, {K_all[0][1]:.4f}) Å⁻¹")
print(f"K' = ({Kp_all[0][0]:.4f}, {Kp_all[0][1]:.4f}) Å⁻¹")

# ── Signed-log transform ───────────────────────────────────────────
def signed_log(v, threshold=10.0):
    out = np.empty_like(v, dtype=float)
    mask = np.abs(v) > threshold
    out[mask]  = np.log10(np.abs(v[mask])) * np.sign(v[mask])
    out[~mask] = v[~mask] / threshold
    return out

Omega_log = signed_log(Omega_z_plot)

# ── Interpolate onto regular grid for smooth plotting ───────────────
# Periodic extension for BZ filling
kx_flat = KX_c.ravel()
ky_flat = KY_c.ravel()
oz_flat = Omega_log.ravel()

translations = [
    np.array([0, 0]),
    b1, -b1, b2, -b2,
    b1+b2, -(b1+b2), b1-b2, -(b1-b2),
]

kx_ext, ky_ext, oz_ext = [], [], []
r_max = np.max(np.linalg.norm(bz_corners, axis=1)) * 1.15
for t in translations:
    kx_t = kx_flat + t[0]
    ky_t = ky_flat + t[1]
    r = np.sqrt(kx_t**2 + ky_t**2)
    mask = r < r_max
    kx_ext.append(kx_t[mask])
    ky_ext.append(ky_t[mask])
    oz_ext.append(oz_flat[mask])

kx_ext = np.concatenate(kx_ext)
ky_ext = np.concatenate(ky_ext)
oz_ext = np.concatenate(oz_ext)

ngrid = 500
margin = 0.02
xi = np.linspace(bz_corners[:,0].min() - margin, bz_corners[:,0].max() + margin, ngrid)
yi = np.linspace(bz_corners[:,1].min() - margin, bz_corners[:,1].max() + margin, ngrid)
Xi, Yi = np.meshgrid(xi, yi)

Zi = scipy_griddata((kx_ext, ky_ext), oz_ext, (Xi, Yi), method='linear')

# Smooth
from scipy.ndimage import gaussian_filter
Zi = gaussian_filter(Zi, sigma=1.2)

# Mask outside BZ
pts = np.column_stack([Xi.ravel(), Yi.ravel()])
inside = bz_path.contains_points(pts).reshape(Xi.shape)
Zi[~inside] = np.nan

# ── Figure: Berry curvature map ─────────────────────────────────────
mpl.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'mathtext.fontset': 'cm',
    'axes.linewidth': 0.6,
})

fig, ax = plt.subplots(figsize=(5.5, 5.5))

vabs = min(np.nanmax(np.abs(Zi)), 4.0)
vmin, vmax = -vabs, vabs
levels = np.linspace(vmin, vmax, 300)
norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
cmap = plt.cm.RdBu_r

cf = ax.contourf(Xi, Yi, Zi, levels=levels, cmap=cmap, norm=norm, extend='both')

# White exterior
big = 5
outer = [(-big,-big),(big,-big),(big,big),(-big,big),(-big,-big)]
outer_codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
inner = list(bz_corners_closed[::-1])
inner_codes = [MplPath.MOVETO] + [MplPath.LINETO]*(len(inner)-2) + [MplPath.CLOSEPOLY]
mask_patch = PathPatch(MplPath(list(outer)+list(inner), outer_codes+inner_codes),
                       facecolor='white', edgecolor='none', zorder=4)
ax.add_patch(mask_patch)

# BZ boundary
ax.plot(bz_corners_closed[:,0], bz_corners_closed[:,1], '-', color='k', linewidth=1.4, zorder=6)

# Γ
ax.plot(0, 0, 'o', color='white', markersize=7, markeredgecolor='k', markeredgewidth=1.2, zorder=10)
ax.annotate(r'$\Gamma$', (0, 0), textcoords='offset points', xytext=(8, -3),
            fontsize=15, fontweight='bold', zorder=10)

# K
for kpt in K_all:
    ax.plot(*kpt, 'o', color='#1b9e77', markersize=7, markeredgecolor='k',
            markeredgewidth=0.7, zorder=10)
ax.annotate(r'$K$', K_all[0], textcoords='offset points', xytext=(-20, 5),
            fontsize=15, fontweight='bold', color='#1b9e77', zorder=10)

# K′
for kpt in Kp_all:
    ax.plot(*kpt, 's', color='#d95f02', markersize=7, markeredgecolor='k',
            markeredgewidth=0.7, zorder=10)
ax.annotate(r"$K'$", Kp_all[0], textcoords='offset points', xytext=(8, 3),
            fontsize=15, fontweight='bold', color='#d95f02', zorder=10)

# M
for mpt in M_points:
    ax.plot(*mpt, '+', color='#555555', markersize=6, markeredgewidth=1.0, zorder=8)

# Colorbar
cbar = fig.colorbar(cf, ax=ax, shrink=0.75, aspect=28, pad=0.03)
ticks = np.arange(int(np.floor(vmin)), int(np.ceil(vmax)) + 1)
ticklabels = []
for n in ticks:
    if n < 0:   ticklabels.append(r'$-10^{%d}$' % abs(n))
    elif n == 0: ticklabels.append(r'$0$')
    else:        ticklabels.append(r'$10^{%d}$' % n)
cbar.set_ticks(ticks)
cbar.set_ticklabels(ticklabels)
cbar.set_label(r'$\Omega_z(\mathbf{k})$ [Å$^2$]', fontsize=13, labelpad=8)

pad_ax = 0.12
ax.set_xlim(bz_corners[:,0].min() - pad_ax, bz_corners[:,0].max() + pad_ax)
ax.set_ylim(bz_corners[:,1].min() - pad_ax, bz_corners[:,1].max() + pad_ax)
ax.set_aspect('equal')
ax.set_xlabel(r'$k_x$ [Å$^{-1}$]', fontsize=13)
ax.set_ylabel(r'$k_y$ [Å$^{-1}$]', fontsize=13)
ax.tick_params(direction='in', which='both', top=True, right=True, labelsize=10)
ax.set_title(r'Berry curvature $\Omega_z$ — AA / Se–Se (WannierBerri)', fontsize=13, pad=12)

plt.tight_layout()
fig.savefig("berry_curvature_wb_hexBZ.pdf", dpi=300, bbox_inches='tight')
fig.savefig("berry_curvature_wb_hexBZ.png", dpi=300, bbox_inches='tight')
print("\nSaved: berry_curvature_wb_hexBZ.pdf/png")
plt.close()


# ════════════════════════════════════════════════════════════════════
#  VALLEY CHERN NUMBER CALCULATION
# ════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Valley Chern Number Calculation")
print("=" * 60)

BZ_area = abs(np.cross(b1, b2))
dk_area = BZ_area / (NK * NK)
print(f"BZ area: {BZ_area:.6f} Å⁻²")
print(f"dk element: {dk_area:.8f} Å⁻²")

# ── Define valley regions ───────────────────────────────────────────
# K valley: hexagonal Voronoi cell around K point
# K′ valley: hexagonal Voronoi cell around K' point
# Simple approach: assign each k-point to nearest K or K' corner

# All equivalent K and K' points (including periodic images)
K_equiv  = []
Kp_equiv = []
for g1 in [-1, 0, 1]:
    for g2 in [-1, 0, 1]:
        G = g1 * b1 + g2 * b2
        for kpt in K_all:
            K_equiv.append(kpt + G)
        for kpt in Kp_all:
            Kp_equiv.append(kpt + G)
K_equiv  = np.array(K_equiv)
Kp_equiv = np.array(Kp_equiv)

# For each grid point, find distance to nearest K and K'
def min_dist_to_set(kx, ky, pts):
    """Minimum distance from (kx,ky) to any point in pts"""
    dx = kx[:, :, None] - pts[None, None, :, 0]
    dy = ky[:, :, None] - pts[None, None, :, 1]
    return np.sqrt(dx**2 + dy**2).min(axis=-1)

dist_K  = min_dist_to_set(KX_c, KY_c, K_equiv)
dist_Kp = min_dist_to_set(KX_c, KY_c, Kp_equiv)
dist_G  = np.sqrt(KX_c**2 + KY_c**2)

# Also consider distance to Γ and M for proper Voronoi
# But for valley Chern, we only integrate around K and K'
# Use the standard approach: K valley = closer to K than to K' or Γ

valley_K  = (dist_K < dist_Kp) & (dist_K < dist_G)
valley_Kp = (dist_Kp < dist_K) & (dist_Kp < dist_G)

# Also need to be inside BZ
pts_grid = np.column_stack([KX_c.ravel(), KY_c.ravel()])
in_bz = bz_path.contains_points(pts_grid).reshape(NK, NK)

valley_K  = valley_K & in_bz
valley_Kp = valley_Kp & in_bz

# Need to use the UNROLLED data (Omega_z_occ corresponds to the shifted grid)
# Actually we use the original grid Omega_z_occ (before roll for plotting)
# KX_c and KY_c are already shifted, and Omega_z_plot was rolled to match
# Let's use the rolled version consistently

# Valley Chern numbers
C_K  = Omega_z_plot[valley_K].sum()  * dk_area / (2 * np.pi)
C_Kp = Omega_z_plot[valley_Kp].sum() * dk_area / (2 * np.pi)
C_total = Omega_z_plot[in_bz].sum()  * dk_area / (2 * np.pi)

# ── Alternative: per-band valley Chern ──────────────────────────────
# Roll per-band data too
E_shifted_rolled = np.roll(np.roll(E_shifted, shift_i, axis=0), shift_j, axis=1)
Omega_z_rolled   = np.roll(np.roll(Omega_z_all, shift_i, axis=0), shift_j, axis=1)

# Top valence bands at K: find band indices with E < 0 closest to 0
# Average E at K-valley points
E_at_Kvalley = E_shifted_rolled[valley_K].mean(axis=0)  # (nbands,)
occ_bands = np.where(E_at_Kvalley < 0)[0]
val_top2 = occ_bands[np.argsort(E_at_Kvalley[occ_bands])[-2:]]  # top 2 VB

print(f"\nTop 2 valence band indices: {val_top2}")
print(f"  Energies at K valley: {E_at_Kvalley[val_top2]} eV")

for ib in val_top2:
    Oz_band = Omega_z_rolled[:, :, ib]
    c_k  = Oz_band[valley_K].sum()  * dk_area / (2 * np.pi)
    c_kp = Oz_band[valley_Kp].sum() * dk_area / (2 * np.pi)
    print(f"  Band {ib}: C_K = {c_k:+.4f}, C_K' = {c_kp:+.4f}")

# ── Print summary ──────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"  Valley Chern Numbers (occupied bands sum)")
print(f"{'='*50}")
print(f"  C(K valley)  = {C_K:+.6f}")
print(f"  C(K' valley) = {C_Kp:+.6f}")
print(f"  C(total BZ)  = {C_total:+.6f}")
print(f"  C(K) - C(K') = {C_K - C_Kp:+.6f}")
print(f"{'='*50}")

# Verify: K and K' should have opposite Chern → nonzero valley contrast
if abs(C_K + C_Kp) < 0.5 * max(abs(C_K), abs(C_Kp)):
    print("  ✓ Valley contrast confirmed: C(K) ≈ -C(K')")
else:
    print("  ⚠ Valley contrast weak or absent")

# ── Valley partition visualization ──────────────────────────────────
fig2, (ax_v, ax_o) = plt.subplots(1, 2, figsize=(10.5, 5))

# Panel 1: Valley partition map
valley_map = np.zeros_like(KX_c)
valley_map[valley_K]  = +1
valley_map[valley_Kp] = -1

ax_v.pcolormesh(KX_c, KY_c, valley_map, cmap='RdBu', vmin=-1.5, vmax=1.5, shading='nearest')
ax_v.plot(bz_corners_closed[:,0], bz_corners_closed[:,1], 'k-', linewidth=1.2)
for kpt in K_all:
    ax_v.plot(*kpt, 'o', color='#1b9e77', markersize=8, markeredgecolor='k', markeredgewidth=0.7, zorder=10)
for kpt in Kp_all:
    ax_v.plot(*kpt, 's', color='#d95f02', markersize=8, markeredgecolor='k', markeredgewidth=0.7, zorder=10)
ax_v.plot(0, 0, 'ko', markersize=5, zorder=10)
ax_v.set_aspect('equal')
ax_v.set_title(r'Valley partition ($K$ red, $K^\prime$ blue)', fontsize=12)
ax_v.set_xlabel(r'$k_x$ [Å$^{-1}$]')
ax_v.set_ylabel(r'$k_y$ [Å$^{-1}$]')

# Panel 2: Omega_z in K valley only
Oz_Konly = np.where(valley_K, Omega_z_plot, np.nan)
Oz_Kponly = np.where(valley_Kp, Omega_z_plot, np.nan)

vmax_v = max(np.nanmax(np.abs(Oz_Konly)), np.nanmax(np.abs(Oz_Kponly)))
vmax_v = min(vmax_v, 500)
ax_o.pcolormesh(KX_c, KY_c, Oz_Konly, cmap='Reds', vmin=0, vmax=vmax_v, shading='nearest')
ax_o.pcolormesh(KX_c, KY_c, -Oz_Kponly, cmap='Blues', vmin=0, vmax=vmax_v, shading='nearest')
ax_o.plot(bz_corners_closed[:,0], bz_corners_closed[:,1], 'k-', linewidth=1.2)
ax_o.set_aspect('equal')
ax_o.set_title(r'$|\Omega_z|$ by valley ($K$ red, $K^\prime$ blue)', fontsize=12)
ax_o.set_xlabel(r'$k_x$ [Å$^{-1}$]')
ax_o.set_ylabel(r'$k_y$ [Å$^{-1}$]')

# Add Chern text
txt = (f"$C_K = {C_K:+.3f}$\n$C_{{K'}} = {C_Kp:+.3f}$\n"
       f"$\\Delta C = {C_K - C_Kp:+.3f}$")
ax_o.text(0.02, 0.98, txt, transform=ax_o.transAxes, fontsize=11,
          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

plt.tight_layout()
fig2.savefig("valley_chern_partition.png", dpi=300, bbox_inches='tight')
fig2.savefig("valley_chern_partition.pdf", dpi=300, bbox_inches='tight')
print("\nSaved: valley_chern_partition.png/pdf")

# ── Save text report ────────────────────────────────────────────────
with open("valley_chern_results.txt", "w") as f:
    f.write("Valley Chern Number Results\n")
    f.write(f"System: AA Se_Se Janus TMDC bilayer (MoSSe/WSSe), SOC\n")
    f.write(f"Grid: {NK}x{NK}x1, E_F = {E_FERMI} eV\n")
    f.write(f"{'='*50}\n")
    f.write(f"C(K valley)   = {C_K:+.6f}\n")
    f.write(f"C(K' valley)  = {C_Kp:+.6f}\n")
    f.write(f"C(total BZ)   = {C_total:+.6f}\n")
    f.write(f"ΔC = C(K)-C(K') = {C_K - C_Kp:+.6f}\n")
    f.write(f"{'='*50}\n")
    f.write(f"\nPer-band valley Chern (top valence):\n")
    for ib in val_top2:
        Oz_band = Omega_z_rolled[:, :, ib]
        c_k  = Oz_band[valley_K].sum()  * dk_area / (2 * np.pi)
        c_kp = Oz_band[valley_Kp].sum() * dk_area / (2 * np.pi)
        f.write(f"  Band {ib}: C_K={c_k:+.4f}, C_K'={c_kp:+.4f}, E_K={E_at_Kvalley[ib]:.4f} eV\n")

print("Saved: valley_chern_results.txt")
print("\nDone.")

plt.close('all')
