#!/usr/bin/env python3
"""Analyze berry_wb_results_*.npz — valley Chern, ΔC, K vs K' asymmetry."""
import sys, os
import numpy as np

def analyze(path, r_max=0.15, E_FERMI=-5.5403):
    d = np.load(path)
    Om  = d['Omega_z']          # (NK, NK, NW)
    E   = d['E_kn']
    NK  = int(d['NK'])
    NW  = int(d['NUM_WANN'])
    rcp = d['recip_lattice']

    Om_occ = np.where(E - E_FERMI < 0, Om, 0).sum(-1)

    kx = np.arange(NK)/NK; ky = np.arange(NK)/NK
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    def hex_r(kx, ky, k0x, k0y):
        dx = (kx - k0x + 0.5) % 1.0 - 0.5
        dy = (ky - k0y + 0.5) % 1.0 - 0.5
        return np.sqrt(dx*dx + dy*dy)

    # QE hex convention (a2 = 120° rotation of a1): K = (1/3, 1/3), K' = (2/3, 2/3)
    # Verified against Ω_z 2D map: peaks sit at these reduced-coord centers.
    # DO NOT USE (1/3, 2/3) — that is the 60°-rotated lattice convention and puts
    # the disk off-peak, producing ΔC ~50x too small (prior bug, 2026-04-18 fix).
    mK  = hex_r(KX, KY, 1/3, 1/3) < r_max
    mKp = hex_r(KX, KY, 2/3, 2/3) < r_max

    BZ = abs(np.cross(rcp[0,:2], rcp[1,:2]))
    dk = BZ / (NK*NK)

    C_K  = Om_occ[mK ].sum()*dk/(2*np.pi)
    C_Kp = Om_occ[mKp].sum()*dk/(2*np.pi)
    C_T  = Om_occ.sum()*dk/(2*np.pi)

    print(f"\n=== {os.path.basename(path)} ===")
    print(f"  NK={NK}, NUM_WANN={NW}, r_max={r_max}")
    print(f"  Ω_z(occ) range: [{Om_occ.min():.3f}, {Om_occ.max():.3f}] Å²")
    print(f"  Ω_z(occ) at K  max/min: {Om_occ[mK ].max():+.2f} / {Om_occ[mK ].min():+.2f}")
    print(f"  Ω_z(occ) at K' max/min: {Om_occ[mKp].max():+.2f} / {Om_occ[mKp].min():+.2f}")
    print(f"  valley Chern  C_K   = {C_K :+.4f}")
    print(f"  valley Chern  C_K'  = {C_Kp:+.4f}")
    print(f"  ΔC = C_K − C_K'     = {C_K - C_Kp:+.4f}")
    print(f"  C_total             = {C_T :+.6f}  (should ≈ 0 if TR)")
    return dict(NK=NK, C_K=C_K, C_Kp=C_Kp, dC=C_K-C_Kp, C_tot=C_T, Om_occ=Om_occ, recip=rcp, Om=Om, E=E)

if __name__ == "__main__":
    import glob
    paths = sys.argv[1:] or sorted(glob.glob("berry_wb_results*.npz"))
    for p in paths:
        analyze(p)
