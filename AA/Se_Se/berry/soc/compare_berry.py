#!/usr/bin/env python3
"""
Compare two berry_wb_results_*.npz files side-by-side.
- r_max scan: ΔC, |C_K|+|C_K'|, |C_total| as function of integration disk radius
- Ω_z(k) maps in hex BZ (matplotlib)
- per-band valley Chern table for top valence bands

Usage:
  python3.11 compare_berry.py berry_wb_results_OLD_NK60.npz berry_wb_results_NEW_NK60.npz [labels OLD NEW]
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.colors import TwoSlopeNorm

E_FERMI_DEFAULT = -5.5403


def hex_r(kx, ky, k0x, k0y):
    """Periodic distance in reduced coords (treats BZ as a torus, fine for small r)."""
    dx = (kx - k0x + 0.5) % 1.0 - 0.5
    dy = (ky - k0y + 0.5) % 1.0 - 0.5
    return np.sqrt(dx*dx + dy*dy)


def load_one(path, E_FERMI=E_FERMI_DEFAULT):
    d = np.load(path)
    Om = d['Omega_z']                   # (NK, NK, NW)
    E  = d['E_kn']                       # (NK, NK, NW)
    NK = int(d['NK'])
    NW = int(d['NUM_WANN'])
    rcp = d['recip_lattice']
    Om_occ = np.where(E - E_FERMI < 0, Om, 0).sum(-1)

    kx = np.arange(NK)/NK
    ky = np.arange(NK)/NK
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    BZ = abs(np.cross(rcp[0,:2], rcp[1,:2]))
    dk = BZ / (NK*NK)
    return dict(path=path, Om=Om, E=E, Om_occ=Om_occ, NK=NK, NW=NW,
                rcp=rcp, BZ=BZ, dk=dk, KX=KX, KY=KY)


def chern_at_r(dat, r_max, K=(1/3, 1/3), Kp=(2/3, 2/3)):
    KX, KY, Om_occ, dk = dat['KX'], dat['KY'], dat['Om_occ'], dat['dk']
    mK  = hex_r(KX, KY, *K)  < r_max
    mKp = hex_r(KX, KY, *Kp) < r_max
    C_K  = Om_occ[mK ].sum() * dk / (2*np.pi)
    C_Kp = Om_occ[mKp].sum() * dk / (2*np.pi)
    return C_K, C_Kp, mK.sum(), mKp.sum()


def per_band_chern(dat, r_max=0.10, K=(1/3, 1/3), Kp=(2/3, 2/3),
                   E_FERMI=E_FERMI_DEFAULT, n_top=4):
    """Per-band C_K, C_K' for top n_top occupied bands at K."""
    KX, KY, Om, E, dk = dat['KX'], dat['KY'], dat['Om'], dat['E'], dat['dk']
    mK  = hex_r(KX, KY, *K)  < r_max
    mKp = hex_r(KX, KY, *Kp) < r_max
    NW = dat['NW']

    # Mean band energies at K disk
    E_K_mean = np.array([E[..., ib][mK].mean() for ib in range(NW)])
    occ = np.where(E_K_mean - E_FERMI < 0)[0]
    top = occ[np.argsort(E_K_mean[occ])[-n_top:]][::-1]

    rows = []
    for ib in top:
        Ob = Om[..., ib]
        cK  = Ob[mK ].sum() * dk / (2*np.pi)
        cKp = Ob[mKp].sum() * dk / (2*np.pi)
        rows.append((ib, E_K_mean[ib] - E_FERMI, cK, cKp, cK - cKp))
    return rows


def plot_omega_map(ax, dat, label, vmax=None):
    """Γ-centered Ω_z(occ) heatmap in hex BZ — using direct mesh, no interpolation."""
    KX, KY, Om_occ = dat['KX'], dat['KY'], dat['Om_occ']
    rcp = dat['rcp']
    NK = dat['NK']

    # Roll to Γ-center
    si = NK // 2
    Om_p = np.roll(np.roll(Om_occ, si, 0), si, 1)
    F1 = np.where(KX >= 0.5, KX - 1.0, KX)
    F2 = np.where(KY >= 0.5, KY - 1.0, KY)
    F1 = np.roll(np.roll(F1, si, 0), si, 1)
    F2 = np.roll(np.roll(F2, si, 0), si, 1)
    b1, b2 = rcp[0, :2], rcp[1, :2]
    Kx_c = F1 * b1[0] + F2 * b2[0]
    Ky_c = F1 * b1[1] + F2 * b2[1]

    # Hex BZ corners
    corners_frac = [(1,1), (-1,2), (-2,1), (-1,-1), (1,-2), (2,-1)]
    corners = np.array([(n1*b1 + n2*b2)/3 for n1, n2 in corners_frac])
    bz_path = MplPath(np.vstack([corners, corners[0]]))

    if vmax is None:
        vmax = np.percentile(np.abs(Om_p), 97)
    vmax = min(vmax, 40)

    pcm = ax.pcolormesh(Kx_c, Ky_c, Om_p, cmap='RdBu_r',
                        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
                        shading='nearest')
    ax.plot(*np.vstack([corners, corners[0]]).T, 'k-', lw=1.2)

    # K, K' markers
    K_qe  = (b1 + b2) / 3
    Kp_qe = 2 * (b1 + b2) / 3
    # Bring K' inside the BZ via -b1-b2
    Kp_in = Kp_qe - (b1 + b2)
    ax.plot(*K_qe,  'o', color='#1b9e77', ms=8, mec='k', mew=0.6, zorder=10)
    ax.plot(*Kp_in, 's', color='#d95f02', ms=8, mec='k', mew=0.6, zorder=10)
    ax.plot(0, 0, 'o', color='white', ms=6, mec='k', mew=0.8, zorder=10)

    ax.set_aspect('equal')
    pad = 0.1
    ax.set_xlim(corners[:,0].min()-pad, corners[:,0].max()+pad)
    ax.set_ylim(corners[:,1].min()-pad, corners[:,1].max()+pad)
    ax.set_xlabel(r'$k_x$ [Å$^{-1}$]')
    ax.set_ylabel(r'$k_y$ [Å$^{-1}$]')
    ax.set_title(f'{label}: Ω_z(occ), peak ±{np.abs(Om_p).max():.1f} Å²')
    return pcm


def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    p1, p2 = sys.argv[1], sys.argv[2]
    label1 = sys.argv[3] if len(sys.argv) > 3 else "OLD"
    label2 = sys.argv[4] if len(sys.argv) > 4 else "NEW"

    d1 = load_one(p1)
    d2 = load_one(p2)
    print(f"Loaded {p1}: NK={d1['NK']}")
    print(f"Loaded {p2}: NK={d2['NK']}")

    # ── r_max scan ──────────────────────────────────────────────────
    rs = np.linspace(0.04, 0.40, 30)
    scan = {label1: [], label2: []}
    for r in rs:
        for lab, d in [(label1, d1), (label2, d2)]:
            cK, cKp, nK, nKp = chern_at_r(d, r)
            scan[lab].append((r, cK, cKp, cK - cKp, nK))
    s1 = np.array(scan[label1])
    s2 = np.array(scan[label2])

    print(f"\n{'r':>6} | {label1:>22} | {label2:>22}")
    print(f"{'':>6} | {'C_K   C_K'+chr(39)+'    ΔC   nK':>22} | {'C_K   C_K'+chr(39)+'    ΔC   nK':>22}")
    print('-'*78)
    for i, r in enumerate(rs):
        a = s1[i]; b = s2[i]
        print(f"{r:6.3f} | "
              f"{a[1]:+.4f} {a[2]:+.4f} {a[3]:+.4f}  {int(a[4]):>4} | "
              f"{b[1]:+.4f} {b[2]:+.4f} {b[3]:+.4f}  {int(b[4]):>4}")

    # Find r_max that maximizes |ΔC| for each
    i1 = np.argmax(np.abs(s1[:,3]))
    i2 = np.argmax(np.abs(s2[:,3]))
    print(f"\n  Best r for {label1}: r={s1[i1,0]:.3f}, ΔC={s1[i1,3]:+.4f}")
    print(f"  Best r for {label2}: r={s2[i2,0]:.3f}, ΔC={s2[i2,3]:+.4f}")

    # ── Per-band ────────────────────────────────────────────────────
    print(f"\nPer-band valley Chern (top 4 valence at K, r_max=0.10):")
    for lab, d in [(label1, d1), (label2, d2)]:
        print(f"\n  --- {lab} ---")
        rows = per_band_chern(d, r_max=0.10)
        print(f"  {'band':>5}  {'E-E_F':>9}  {'C_K':>9}  {'C_K'+chr(39):>9}  {'ΔC':>9}")
        for ib, dE, cK, cKp, dC in rows:
            print(f"  {ib:>5}  {dE:+9.4f}  {cK:+9.4f}  {cKp:+9.4f}  {dC:+9.4f}")

    # ── Plot 1: r_max scan ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(s1[:,0], s1[:,3], 'o-', color='C0', label=f'{label1}: ΔC')
    ax.plot(s2[:,0], s2[:,3], 's-', color='C3', label=f'{label2}: ΔC')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('r_max (reduced k units)')
    ax.set_ylabel('ΔC = C_K - C_K′')
    ax.set_title('Valley Chern difference vs integration radius')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(s1[:,0], np.abs(s1[:,1]), 'o-', color='C0', label=f'{label1}: |C_K|', alpha=0.7)
    ax.plot(s1[:,0], np.abs(s1[:,2]), 'o--', color='C0', label=f'{label1}: |C_K′|', alpha=0.7, mfc='none')
    ax.plot(s2[:,0], np.abs(s2[:,1]), 's-', color='C3', label=f'{label2}: |C_K|', alpha=0.7)
    ax.plot(s2[:,0], np.abs(s2[:,2]), 's--', color='C3', label=f'{label2}: |C_K′|', alpha=0.7, mfc='none')
    ax.set_xlabel('r_max (reduced k units)')
    ax.set_ylabel('|C_valley|')
    ax.set_title('Per-valley Chern magnitude')
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('compare_rmax_scan.png', dpi=200, bbox_inches='tight')
    plt.savefig('compare_rmax_scan.pdf', bbox_inches='tight')
    print("\nSaved: compare_rmax_scan.{png,pdf}")
    plt.close()

    # ── Plot 2: Ω_z maps side-by-side ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    vshare = max(np.percentile(np.abs(d1['Om_occ']), 97),
                 np.percentile(np.abs(d2['Om_occ']), 97))
    pcm1 = plot_omega_map(axes[0], d1, label1, vmax=vshare)
    pcm2 = plot_omega_map(axes[1], d2, label2, vmax=vshare)
    fig.colorbar(pcm1, ax=axes[0], shrink=0.8, label=r'$\Omega_z^{occ}$ [Å²]')
    fig.colorbar(pcm2, ax=axes[1], shrink=0.8, label=r'$\Omega_z^{occ}$ [Å²]')
    plt.tight_layout()
    plt.savefig('compare_omega_maps.png', dpi=200, bbox_inches='tight')
    plt.savefig('compare_omega_maps.pdf', bbox_inches='tight')
    print("Saved: compare_omega_maps.{png,pdf}")
    plt.close()

    print("\nDONE.")


if __name__ == "__main__":
    main()
