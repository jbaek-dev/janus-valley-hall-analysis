#!/usr/bin/env python3
"""
Direct Berry curvature calc from existing system_R_saved/ (OLD dis_froz=-5.55 data).
Bypasses wannierberri.run() to stay inside sandbox RAM budget.

Implements:
  H(k)    = Σ_R H(R) e^{2πi k·R}
  dH/dk_α = Σ_R H(R) * (2πi R_α) e^{2πi k·R}
  A_α(k)  = Σ_R A_α(R) e^{2πi k·R}
  v_α,nm  = <n| dH/dk_α |m> + i (E_n - E_m) <n| A_α |m>   (correction term)
          Simpler: for Berry curvature, use the band-resolved Kubo formula:
  Ω_z^n(k) = -2 Im Σ_{m≠n} v_{nm,x} v_{mn,y} / (E_n - E_m)^2

Writes berry_wb_results_OLD_NK{NK}.npz
"""
import os, sys, time, gc, traceback
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")

# WD: current dir by default. Override with $WD if running from elsewhere.
WD = os.environ.get("WD", os.getcwd())
os.chdir(WD)

# SRC: which System_R dir to load. OLD = dis_froz=-5.55 baseline,
#       NEW = dis_froz=-4.0 (system_R_saved_v2).
SRC     = os.environ.get("SRC", "system_R_saved")
TAG     = os.environ.get("TAG", "OLD" if SRC == "system_R_saved" else "NEW")
NK      = int(os.environ.get("NK", "48"))
E_FERMI = float(os.environ.get("E_FERMI", "-5.5632"))
OUT     = os.environ.get("OUT", f"berry_wb_results_{TAG}_NK{NK}.npz")
LOG     = open(f"run_log_direct_{TAG}_NK{NK}.txt", "w", buffering=1)

def log(m=""):
    print(m, flush=True); LOG.write(str(m)+"\n"); LOG.flush()
def now(): return time.strftime('%H:%M:%S')

try:
    t0 = time.time()
    log(f"[{now()}] Direct Berry calc from {SRC}/  NK={NK}")

    # Load R-space data
    log(f"[{now()}] Load H(R), A(R), R-vectors...")
    iRvec   = np.load(f"{SRC}/iRvec.npz")["arr_0"]                # (nR, 3)
    real_lat= np.load(f"{SRC}/real_lattice.npz")["arr_0"]          # (3,3)
    H_R     = np.load(f"{SRC}/_XX_R_Ham.npz")["arr_0"]            # (nR, nw, nw)
    A_R     = np.load(f"{SRC}/_XX_R_AA.npz")["arr_0"]             # (nR, nw, nw, 3) cart
    nR, NW, _ = H_R.shape
    assert A_R.shape == (nR, NW, NW, 3)
    log(f"  nR={nR}, num_wann={NW}")
    log(f"  real_lattice=\n{real_lat}")

    recip_lat = 2*np.pi * np.linalg.inv(real_lat).T
    log(f"  recip_lat=\n{recip_lat}")
    BZ_area = abs(np.cross(recip_lat[0,:2], recip_lat[1,:2]))
    log(f"  BZ area = {BZ_area:.6f} Å⁻²")

    # Build k-grid: in reduced (fractional) coords, kpts_red ∈ [0,1)^2 × {0}
    kx = np.arange(NK) / NK
    ky = np.arange(NK) / NK
    KX, KY = np.meshgrid(kx, ky, indexing='ij')                   # (NK, NK)
    kpts_red = np.stack([KX, KY, np.zeros_like(KX)], axis=-1).reshape(-1, 3)  # (Nk,3)
    Nk = kpts_red.shape[0]
    kpts_cart = kpts_red @ recip_lat                              # (Nk, 3) cart

    # For each k, phase = e^{2πi k·R_red}  where R_red are integer lattice vecs (iRvec)
    # Precompute: phase = exp(2πi kpts_red @ iRvec.T)
    # Shape: (Nk, nR). float32 helps but keep complex128 for accuracy.
    # For 2304 k × 7215 R = 16.6M complex128 = 265 MB. OK.
    log(f"[{now()}] Compute phases (Nk={Nk}, nR={nR})...")
    phase = np.exp(2j*np.pi * (kpts_red @ iRvec.T))               # (Nk, nR) complex128
    log(f"  phase ready, {phase.nbytes/1e6:.0f} MB")

    # Precompute R in Cartesian for dH/dk and A ← already A_R is cart
    R_cart = iRvec @ real_lat                                      # (nR, 3) Å
    # dH/dk_α (k) in CARTESIAN: Σ_R H(R) * i * R_α(cart) * e^{2πi k·R}
    # (because k·R = k_cart · R_cart / (2π)? No — k_red·R_red = k_cart·R_cart/(2π))
    # → ∂/∂k_cart = i * R_cart * exp(2πi k_red · R_red)
    # Wait the formula is: H(k) = Σ_R H(R) exp(i k_cart · R_cart). If we use k_red·R_red·2π = k_cart·R_cart, yes.
    # So ∂H/∂k_α^cart = Σ_R H(R) * i R_α^cart * exp(...)
    # This gives v_α in eV·Å if R in Å.

    # Build outputs
    E_kn      = np.empty((Nk, NW), dtype=np.float64)
    Omega_z_n = np.empty((Nk, NW), dtype=np.float64)
    # Band velocity: we compute it, but only store Ω_z

    log(f"[{now()}] Diagonalize + compute Ω_z k-by-k...")
    t_start = time.time()

    # Vectorized H(k) is big: (Nk, nw, nw) = 2304×44×44×16 = 71 MB. OK.
    # But building dH/dk_α (k) for 3 cart dirs at once is also small.
    # We'll vectorize over k in CHUNKS to stay memory-safe.
    CHUNK = 32    # k-points per batch

    for ki in range(0, Nk, CHUNK):
        kj = min(ki + CHUNK, Nk)
        ph = phase[ki:kj]                                 # (c, nR)
        # H(k): einsum
        Hk = np.einsum('ck,krs->crs', ph, H_R)            # (c, nw, nw)
        # dH/dk_α (cart) = i * Σ_R R_α(cart) H(R) e^{2πi k·R}
        #   = i * einsum('ck, ka, krs -> cars', phase, R_cart, H_R)
        #   (a = 3 cart dirs)
        dHk = 1j * np.einsum('ck,ka,krs->cars', ph, R_cart, H_R)  # (c, 3, nw, nw)
        # A_α(k) = Σ_R A_α(R) e^{2πi k·R}
        Ak  = np.einsum('ck,krsa->cars', ph, A_R)         # (c, 3, nw, nw)

        # Diagonalize H(k) per k: Hermitian ⇒ eigh
        # (c, nw) eigvals, (c, nw, nw) eigvecs U[:, :, n]=nth vector
        E_ck, U_ck = np.linalg.eigh(Hk)                   # Hk ≈ U @ diag(E) @ U†

        # Velocity in band basis:
        # v_α^nm = <n| dH/dk_α |m>  + i (E_n - E_m) <n| A_α |m>
        # But A(R) already in wannier basis, so <n|A|m> = U† A(k) U
        # Combined: v_α = U† dH_α U + i (diag_E) · (U† A_α U) - i (U† A_α U) · (diag_E)
        # which simplifies to U† (dH_α + i[H, A_α]) U. Equivalently:
        # Use gauge-covariant velocity.
        # For Berry curvature, the Kubo formula is invariant under unitary gauge if we use:
        # v̄_α = U† dH_α U - i ΔE * (U† A_α U)    where ΔE_nm = E_n - E_m
        # Actually the gauge-covariant velocity is:
        # v_α,nm = <n| dH_α |m>  — i (E_n - E_m) A_α,nm(k)   ← this includes the A(k) correction
        # Standard form (WYSJ 2006 convention):

        # Transform dH and A to band basis
        # U_ck shape (c, nw, nw), vec in columns
        # dH_band = U†[c] @ dHk[c, a] @ U[c] for each c, a
        # Efficient einsum:
        # dH_band[c,a,n,m] = conj(U[c,p,n]) * dHk[c,a,p,q] * U[c,q,m]
        U = U_ck
        Uc = np.conj(U)
        dH_band = np.einsum('cpn,capq,cqm->canm', Uc, dHk, U)   # (c, 3, nw, nw)
        A_band  = np.einsum('cpn,capq,cqm->canm', Uc, Ak,  U)    # (c, 3, nw, nw)

        # Gauge-covariant velocity: v_α,nm = dH_band_α,nm - i (E_n - E_m) A_band_α,nm
        # Build ΔE[c,n,m] = E_n - E_m
        dE = E_ck[:, :, None] - E_ck[:, None, :]                 # (c, nw, nw)
        v_band = dH_band - 1j * dE[:, None, :, :] * A_band        # (c, 3, nw, nw)

        # Berry curvature z: Ω_z^n = -2 Im Σ_{m≠n} v_{nm,x} v_{mn,y} / (E_n - E_m)²
        # Handle m==n: set denom to inf (so contribution zero)
        denom = dE**2                                              # (c, nw, nw)
        # Avoid divide-by-zero for diag
        np.fill_diagonal_k = None  # placeholder
        # Set diagonal elements of denom to large (so 1/denom→0)
        # Use mask
        mask = np.eye(NW, dtype=bool)                              # (nw, nw)
        # Near-degeneracy cutoff (matches wannierberri default degen_thresh=1e-4 eV)
        DE_CUT = 1e-4
        kill = mask | (np.abs(dE) < DE_CUT)
        denom_safe = np.where(kill, 1.0, denom)
        inv_denom = 1.0 / denom_safe
        inv_denom = np.where(kill, 0.0, inv_denom)

        # Σ_m v_nm,x v_mn,y / (E_n - E_m)^2
        # term[c,n] = Σ_m v_band[c,0,n,m] * v_band[c,1,m,n] * inv_denom[c,n,m]
        vxy = v_band[:, 0, :, :] * v_band[:, 1, :, :].transpose(0, 2, 1)  # (c, nw, nw)
        Omega_batch = -2.0 * np.imag(np.sum(vxy * inv_denom, axis=-1))    # (c, nw)

        E_kn[ki:kj]      = E_ck
        Omega_z_n[ki:kj] = Omega_batch

        if (ki // CHUNK) % 10 == 0:
            el = time.time() - t_start
            done = kj
            if done > 0:
                eta = el * (Nk - done) / done
                log(f"  k {done}/{Nk}  el={el:.1f}s  eta={eta:.1f}s")

    log(f"[{now()}] Band calc done in {time.time()-t_start:.1f}s")

    # Reshape into (NK, NK, NW)
    E_kn_grid      = E_kn.reshape(NK, NK, NW)
    Omega_z_grid   = Omega_z_n.reshape(NK, NK, NW)
    E_shift_grid   = E_kn_grid - E_FERMI

    # Occupied sum
    Omega_z_occ = np.where(E_shift_grid < 0, Omega_z_grid, 0.0).sum(-1)
    dk = BZ_area / (NK * NK)
    C_total = Omega_z_occ.sum() * dk / (2*np.pi)

    np.savez_compressed(OUT,
        Omega_z=Omega_z_grid, Omega_z_occ=Omega_z_occ,
        E_kn=E_kn_grid, E_shifted=E_shift_grid,
        kpoints=kpts_red.reshape(NK, NK, 3), recip_lattice=recip_lat,
        NK=NK, E_FERMI=E_FERMI, NUM_WANN=NW,
        source="direct kubo calc on OLD system_R_saved (dis_froz_max=-5.55)",
    )
    log(f"[{now()}] Saved {OUT}")
    log(f"  Ω_z(occ) range [{Omega_z_occ.min():.3f}, {Omega_z_occ.max():.3f}] Å²")
    log(f"  Ω_z(occ) sum   {Omega_z_occ.sum():.3f}")
    log(f"  C_total        {C_total:.6f}")
    log(f"  BZ area        {BZ_area:.6f}")
    log(f"TOTAL {time.time()-t0:.1f}s")

except Exception as e:
    log(f"UNCAUGHT: {e}")
    log(traceback.format_exc())
finally:
    LOG.close()
