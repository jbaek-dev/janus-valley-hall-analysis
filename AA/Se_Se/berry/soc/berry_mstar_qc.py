#!/usr/bin/env python3
# QC: is the Berry-Wannier object FLAT at K-VBM (like the EPW one) or does it
# reproduce the true DFT band? Fit hole m* at K from the Berry npz E_kn and
# compare to the DFT value (0.33 m_e). If ~0.33 -> Berry object clean ->
# sigma^v_xy is a bulletproof anchor. numpy-only.
import numpy as np, sys
NPZ = sys.argv[1] if len(sys.argv) > 1 else "berry_wb_results_NEW_NK120.npz"
d = np.load(NPZ)
E = d['E_kn']; NK = int(d['NK']); rcp = d['recip_lattice']
b1 = rcp[0, :2]; b2 = rcp[1, :2]
iK = NK // 3                      # K=(1/3,1/3) -> grid index (NK/3, NK/3)
eK = E[iK, iK, :]
EF0 = float(d['E_FERMI'])         # VBM band is the highest at/below E_FERMI (NOT topmost Wannier band = conduction)
cand = np.where(eK <= EF0 + 1e-4)[0]
nvbm = int(cand[np.argmax(eK[cand])]); VBM = float(eK[nvbm])
print(f"# {NPZ}  NK={NK}, K idx=({iK},{iK}), VBM band={nvbm}, E(K)={VBM:.4f} eV")

def kcart(i, j):
    return (i/NK)*b1 + (j/NK)*b2
kK = kcart(iK, iK)
# sample along K->Gamma diagonal (i,i) decreasing, and K->M (i, fixed) for cross-check
def collect(stepfun, n=14):
    dks, Es = [], []
    for j in range(n):
        i2, j2 = stepfun(j)
        dks.append(np.linalg.norm(kcart(i2, j2) - kK)); Es.append(E[i2, j2, nvbm])
    return np.array(dks), np.array(Es)
dkG, EG = collect(lambda j: (iK-j, iK-j))   # toward Gamma
dkM, EM = collect(lambda j: (iK-j, iK))     # toward M-ish (one axis)

def mstar(dks, Es, w):
    sel = dks <= w
    if sel.sum() < 3: return float('nan'), sel.sum()
    A = -np.polyfit(dks[sel]**2, Es[sel]-VBM, 1)[0]
    return (3.80998/A if A > 0 else float('nan')), int(sel.sum())

print(f"# grid step along K->G ~ {dkG[1]:.4f} Ang^-1")
print(" window(Ang^-1) | m*/m_e (K->G) | m*/m_e (K->M axis)")
for w in (0.03, 0.05, 0.08, 0.12):
    mG, nG = mstar(dkG, EG, w); mM, nM = mstar(dkM, EM, w)
    print(f"   <= {w:.2f}        |  {mG:6.3f} ({nG}pt) |  {mM:6.3f} ({nM}pt)")
print("# DFT band fit gave 0.33 m_e. If Berry object ~0.33 -> clean (NOT flat).")
print("# If Berry object ~2.2 -> it is also flat (then sigma^v_xy QC fails - flag).")
