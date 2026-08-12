#!/usr/bin/env python3
# Valley-Hall conductivity vs Fermi level (gate transfer curve) from the saved
# Berry object. sigma^v_xy(E_F) = [C_K(E_F) - C_K'(E_F)] in units of e^2/h.
# (2D AHC: sigma_xy^valley = (e^2/h) * (1/2pi) integral f*Omega over the valley.)
# numpy-only, no WannierBerri, no HPC. Extends analyze_berry.py to an E_F sweep.
import numpy as np, sys

NPZ = sys.argv[1] if len(sys.argv) > 1 else "berry_wb_results_NEW_NK120.npz"
RMAX = 0.20
d = np.load(NPZ)
Om = d['Omega_z']; E = d['E_kn']; NK = int(d['NK']); rcp = d['recip_lattice']
EF0 = float(d['E_FERMI'])                 # = VBM for this semiconductor (band 31)
VBM = float(E[E <= EF0 + 1e-6].max())     # true valence max
print(f"# {NPZ}  NK={NK}  E_FERMI(npz)={EF0:.4f}  VBM(ref)={VBM:.4f} eV  disk r={RMAX}")

kx = np.arange(NK)/NK; ky = np.arange(NK)/NK
KX, KY = np.meshgrid(kx, ky, indexing='ij')
def hexr(a, b, x0, y0):
    dx = (a-x0+0.5) % 1.0 - 0.5; dy = (b-y0+0.5) % 1.0 - 0.5
    return np.sqrt(dx*dx+dy*dy)
mK  = hexr(KX, KY, 1/3, 1/3) < RMAX      # QE hex: K=(1/3,1/3), K'=(2/3,2/3)
mKp = hexr(KX, KY, 2/3, 2/3) < RMAX
BZ = abs(np.cross(rcp[0, :2], rcp[1, :2])); dk = BZ/(NK*NK)

print("# E_F-VBM(eV)   C_K       C_Kp     sigma^v_xy[e^2/h]=dC   sigma_tot(TR~0)")
for dEF in np.arange(-0.50, 0.1001, 0.025):
    EF = VBM + dEF
    Om_occ = np.where(E - EF < 0, Om, 0).sum(-1)
    C_K  = Om_occ[mK ].sum()*dk/(2*np.pi)
    C_Kp = Om_occ[mKp].sum()*dk/(2*np.pi)
    C_T  = Om_occ.sum()*dk/(2*np.pi)
    print(f"  {dEF:+.3f}      {C_K:+.4f}  {C_Kp:+.4f}     {C_K-C_Kp:+.4f}          {C_T:+.4f}")
print("# E_F-VBM=0 row should reproduce the manuscript ΔC (~1.48 for AA).")
print("# Sweep = gate transfer curve: how valley-Hall signal turns on with hole doping.")
