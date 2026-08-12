#!/usr/bin/env python3
"""
Berry curvature calculation using WannierBerri 26.4.5
Optimized: use npar for parallel System_R build, save system for reuse
"""
import multiprocessing
multiprocessing.set_start_method('fork', force=True)

import os, time
import numpy as np
os.environ["OMP_NUM_THREADS"] = "8"

import wannierberri as wberri
from wannierberri import calculators
from wannierberri.w90files import WannierData


def main():
    print(f"WannierBerri version: {wberri.__version__}")

    SEEDNAME  = "janus"
    NK        = 300              # 300 for publication, 100 for test
    NUM_WANN  = 44
    E_FERMI   = -5.5403
    PERIODIC  = [True, True, True]   # avoid WB 26.4.5 bug in check_periodic for 2D
    SYSTEM_NPZ = "system_R_saved"

    # ── Try loading saved system first ──────────────────────────────
    t0 = time.time()
    if os.path.exists(SYSTEM_NPZ):
        print("=" * 60)
        print(f"Loading saved System_R from {SYSTEM_NPZ}/ ...")
        system = wberri.System_R.from_npz(SYSTEM_NPZ)
        print(f"  Loaded in {time.time()-t0:.1f} s")
    else:
        # ── Step 1: Load Wannier90 data ─────────────────────────────
        print("=" * 60)
        print("Step 1: Loading Wannier90 files ...")
        wandata = WannierData.from_w90_files(
            seedname=SEEDNAME,
            files=("win", "chk", "eig", "mmn"),
        )
        print(f"  num_wann={wandata.num_wann}, mp_grid={wandata.mp_grid}")
        print(f"  Loaded in {time.time()-t0:.1f} s")

        # ── Step 2: Build System_R ──────────────────────────────────
        t1 = time.time()
        print("=" * 60)
        print("Step 2: Building System_R (berry=True, npar=8) ...")
        system = wberri.System_R.from_wannierdata(
            wandata,
            berry=True,
            periodic=PERIODIC,
            ws_dist_tol=0.1,
        )
        print(f"  Built in {time.time()-t1:.1f} s")

        # Save for future runs
        print(f"  Saving system to {SYSTEM_NPZ}/ ...")
        system.to_npz(SYSTEM_NPZ)
        print(f"  Saved.")

    print(f"  real_lattice =\n{system.real_lattice}")
    print(f"  recip_lattice =\n{system.recip_lattice}")
    print(f"  num_wann = {system.num_wann}")

    # ── Step 3: Grid + calculators ──────────────────────────────────
    print("=" * 60)
    print(f"Step 3: Setting up {NK}×{NK}×1 grid ...")

    grid = wberri.Grid(system, NK=[NK, NK, 1])
    ibands = np.arange(NUM_WANN)

    tab = calculators.TabulatorAll(
        tabulators={
            "Energy":          calculators.tabulate.Energy(),
            "berry_curvature": calculators.tabulate.BerryCurvature(),
        },
        ibands=ibands,
        mode="grid",
    )

    # ── Step 4: Run ─────────────────────────────────────────────────
    t2 = time.time()
    print("=" * 60)
    print("Step 4: Running Berry curvature calculation ...")

    result = wberri.run(
        system,
        grid=grid,
        calculators={"tabulate": tab},
        fout_name="berry_wb",
        parallel=False,
        use_irred_kpt=False,
        symmetrize=False,
        adpt_num_iter=0,
    )
    print(f"  Done in {time.time()-t2:.1f} s")

    # ── Step 5: Extract ─────────────────────────────────────────────
    print("=" * 60)
    print("Step 5: Extracting results ...")

    # result is a ResultDict; access via .results dict
    results_dict = result.results if hasattr(result, 'results') else result.as_dict()
    tab_result = results_dict["tabulate"]

    E_grid     = tab_result.get_data(quantity="Energy")
    Omega_grid = tab_result.get_data(quantity="berry_curvature")
    print(f"  E_grid shape: {E_grid.shape}")
    print(f"  Omega_grid shape: {Omega_grid.shape}")

    # Flexible shape handling
    if Omega_grid.ndim == 5:
        Omega_z = Omega_grid[:, :, 0, :, 2]
        E_kn    = E_grid[:, :, 0, :]
    elif Omega_grid.ndim == 4:
        if Omega_grid.shape[2] == 1:
            Omega_z = Omega_grid[:, :, 0, :]
            E_kn    = E_grid[:, :, 0, :]
        else:
            Omega_z = Omega_grid[:, :, :, 2]
            E_kn    = E_grid
    else:
        Omega_z = Omega_grid
        E_kn    = E_grid

    recip_lattice = system.recip_lattice

    E_shifted = E_kn - E_FERMI
    occ_mask = E_shifted < 0.0
    Omega_z_occ = np.where(occ_mask, Omega_z, 0.0).sum(axis=-1)

    outfile = "berry_wb_results.npz"
    np.savez_compressed(outfile,
        Omega_z=Omega_z, Omega_z_occ=Omega_z_occ,
        E_kn=E_kn, E_shifted=E_shifted,
        recip_lattice=recip_lattice,
        NK=NK, E_FERMI=E_FERMI, NUM_WANN=NUM_WANN)
    print(f"  Saved: {outfile}")

    # ── Summary ─────────────────────────────────────────────────────
    print("=" * 60)
    BZ_area = abs(np.cross(recip_lattice[0, :2], recip_lattice[1, :2]))
    dk_area = BZ_area / (NK * NK)
    C_total = Omega_z_occ.sum() * dk_area / (2 * np.pi)
    print(f"  Grid: {NK}×{NK}×1")
    print(f"  Ω_z(occ) range: [{Omega_z_occ.min():.2f}, {Omega_z_occ.max():.2f}] Å²")
    print(f"  Total Chern: {C_total:.6f}")
    print(f"  Total time: {time.time()-t0:.1f} s")
    print("=" * 60)


if __name__ == '__main__':
    main()
