#!/usr/bin/env python3
"""
Berry curvature calculation using WannierBerri 26.4.5
System: AA Se_Se Janus TMDC bilayer (MoSSe/WSSe), SOC

Usage:
  python3.11 run_berry_wannierberri.py            # full run
  python3.11 run_berry_wannierberri.py --save-only # only save system_R then exit (fast)
  python3.11 run_berry_wannierberri.py --serial    # disable parallel (debug)

Reads:  janus.chk, janus.eig, janus.mmn (from Wannier90)
Saves:  berry_wb_results.npz, system_R_saved_v2/, run_log.txt
"""

import os
import sys
import time
import traceback
import multiprocessing as mp

os.environ["OMP_NUM_THREADS"] = "8"

# macOS compatibility: force 'fork' start method (must be set before wberri import).
# 'spawn' (default on macOS Py3.8+) re-imports the script in children → infinite recursion.
try:
    mp.set_start_method("fork", force=True)
except RuntimeError:
    pass

import numpy as np

# ── parameters ──────────────────────────────────────────────────────
SEEDNAME  = "janus"
NK        = 300              # k-mesh: NK × NK × 1
NUM_WANN  = 44
E_FERMI   = -5.5632
PERIODIC  = [True, True, False]

# Parse CLI flags
SAVE_ONLY = "--save-only" in sys.argv
SERIAL    = "--serial" in sys.argv

# ── persistent log file (always flushed) ─────────────────────────────
LOG_PATH = "run_log.txt"
_log_fh = open(LOG_PATH, "w", buffering=1)  # line-buffered

def log(msg=""):
    """Print + write to log, both flushed immediately."""
    print(msg, flush=True)
    _log_fh.write(str(msg) + "\n")
    _log_fh.flush()
    os.fsync(_log_fh.fileno())


def stage(name):
    log("=" * 60)
    log(f"[{time.strftime('%H:%M:%S')}] {name}")
    log("=" * 60)


def main():
    t_total = time.time()

    log(f"Run started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  SAVE_ONLY = {SAVE_ONLY}")
    log(f"  SERIAL    = {SERIAL}")
    log(f"  NK        = {NK}")
    log(f"  CWD       = {os.getcwd()}")

    # ── Step 0: Import WannierBerri ─────────────────────────────────
    stage("Step 0: Importing wannierberri")
    try:
        import wannierberri as wberri
        from wannierberri import calculators
        from wannierberri.w90files import WannierData
        log(f"  WannierBerri version: {wberri.__version__}")

        # Patch wannierberri 26.4.5 internal bug:
        # check_periodic() has TWO typos: self.nRvec → self.rvec.nRvec (line 481)
        # and self.iRvec assignment fails too (line 487). The check is purely
        # cosmetic for our 2D system (mp_grid_z=1 means kz=0 only, so R_z≠0
        # vectors have phase e^{i·0·R_z}=1 — including or excluding gives
        # identical results). Replace with no-op.
        import wannierberri.system.system_R as _sR
        _sR.System_R.check_periodic = lambda self: None
        log("  patched System_R.check_periodic → no-op (wberri 26.4.5 typo bug)")
    except Exception as e:
        log(f"  FATAL: import failed: {e}")
        log(traceback.format_exc())
        return

    # ── Step 1: Load Wannier90 data ─────────────────────────────────
    stage("Step 1: Loading Wannier90 files (.chk, .eig, .mmn)")
    t0 = time.time()
    try:
        wandata = WannierData.from_w90_files(
            seedname=SEEDNAME,
            files=("win", "chk", "eig", "mmn"),
        )
        log(f"  num_wann = {wandata.num_wann}")
        log(f"  mp_grid  = {wandata.mp_grid}")
        log(f"  Loaded in {time.time()-t0:.1f} s")
    except Exception as e:
        log(f"  FATAL in Step 1: {e}")
        log(traceback.format_exc())
        return

    # ── Step 2: Build System_R + save ───────────────────────────────
    stage("Step 2: Building System_R (berry=True)")
    t1 = time.time()
    try:
        system = wberri.System_R.from_wannierdata(
            wandata, berry=True, periodic=PERIODIC,
        )
        log(f"  num_wann       = {system.num_wann}")
        log(f"  real_lattice   =\n{system.real_lattice}")
        log(f"  recip_lattice  =\n{system.recip_lattice}")
        log(f"  Built in {time.time()-t1:.1f} s")
    except Exception as e:
        log(f"  FATAL in Step 2: {e}")
        log(traceback.format_exc())
        return

    # Save system_R for offline verification
    try:
        system.save_npz("system_R_saved_v2")
        log("  system_R saved to ./system_R_saved_v2/")
    except Exception as e:
        log(f"  WARN: system_R save failed: {e}")

    if SAVE_ONLY:
        log("[--save-only flag set] exiting after system_R save.")
        log(f"Total time: {time.time()-t_total:.1f} s")
        return

    # ── Step 3: Build grid + tabulator ──────────────────────────────
    stage(f"Step 3: Setting up {NK}×{NK}×1 grid + calculators")
    try:
        grid = wberri.Grid(system=system, FFT=[NK, NK, 1])
        ibands = np.arange(NUM_WANN)
        tab = calculators.TabulatorAll(
            tabulators={
                "Energy":          calculators.tabulate.Energy(),
                "berry_curvature": calculators.tabulate.BerryCurvature(),
            },
            ibands=ibands,
            mode="grid",
            save_mode="bin",
        )
        log("  grid + tabulator ready")
    except Exception as e:
        log(f"  FATAL in Step 3: {e}")
        log(traceback.format_exc())
        return

    # ── Step 4: Run Berry curvature calc ────────────────────────────
    stage(f"Step 4: Running Berry curvature ({'parallel' if not SERIAL else 'SERIAL'})")
    t2 = time.time()
    parallel_flag = (not SERIAL)
    try:
        result = wberri.run(
            system,
            grid=grid,
            calculators={"tabulate": tab},
            fout_name="berry_wb",
            parallel=parallel_flag,
            use_irred_kpt=True,
            symmetrize=True,
            adpt_num_iter=0,
        )
        log(f"  Calculation done in {time.time()-t2:.1f} s")
    except Exception as e:
        log(f"  parallel calc failed: {e}")
        log(traceback.format_exc())
        if parallel_flag:
            log("  Retrying with parallel=False ...")
            try:
                t2b = time.time()
                result = wberri.run(
                    system, grid=grid,
                    calculators={"tabulate": tab},
                    fout_name="berry_wb",
                    parallel=False,
                    use_irred_kpt=True,
                    symmetrize=True,
                    adpt_num_iter=0,
                )
                log(f"  SERIAL run done in {time.time()-t2b:.1f} s")
            except Exception as e2:
                log(f"  FATAL: SERIAL fallback also failed: {e2}")
                log(traceback.format_exc())
                return
        else:
            return

    # ── Step 5: Extract + save results ──────────────────────────────
    stage("Step 5: Extracting results")
    try:
        tab_result = result["tabulate"]
        E_grid     = tab_result.get_data(quantity="Energy")
        Omega_grid = tab_result.get_data(quantity="berry_curvature")
        Omega_z = Omega_grid[:, :, 0, :, 2]
        E_kn    = E_grid[:, :, 0, :]
        kpoints = tab_result.kpoints
        recip_lattice = system.recip_lattice

        log(f"  Omega_z shape: {Omega_z.shape}")
        log(f"  E_kn shape:    {E_kn.shape}")
        log(f"  kpoints shape: {kpoints.shape}")

        E_shifted = E_kn - E_FERMI
        occ_mask = E_shifted < 0.0
        Omega_z_occ = np.where(occ_mask, Omega_z, 0.0).sum(axis=-1)
        log(f"  Omega_z_occ shape: {Omega_z_occ.shape}")
    except Exception as e:
        log(f"  FATAL in Step 5: {e}")
        log(traceback.format_exc())
        return

    # ── Step 6: Save .npz + summary ─────────────────────────────────
    stage("Step 6: Saving npz + summary")
    try:
        outfile = "berry_wb_results.npz"
        np.savez_compressed(
            outfile,
            Omega_z=Omega_z, Omega_z_occ=Omega_z_occ,
            E_kn=E_kn, E_shifted=E_shifted,
            kpoints=kpoints, recip_lattice=recip_lattice,
            NK=NK, E_FERMI=E_FERMI, NUM_WANN=NUM_WANN,
        )
        log(f"  Saved: {outfile}")

        BZ_area = abs(np.cross(recip_lattice[0, :2], recip_lattice[1, :2]))
        dk_area = BZ_area / (NK * NK)
        C_total = Omega_z_occ.sum() * dk_area / (2 * np.pi)
        log("Summary:")
        log(f"  Grid: {NK}×{NK}×1 = {NK*NK} k-points")
        log(f"  Bands: {NUM_WANN}")
        log(f"  Ω_z(occ) range: [{Omega_z_occ.min():.2f}, {Omega_z_occ.max():.2f}] Å²")
        log(f"  Ω_z(occ) mean:  {Omega_z_occ.mean():.6e} Å²")
        log(f"  BZ area: {BZ_area:.6f} Å⁻²")
        log(f"  Total Chern (all occ): {C_total:.6f}")
        log(f"  Total time: {time.time()-t_total:.1f} s")
    except Exception as e:
        log(f"  FATAL in Step 6: {e}")
        log(traceback.format_exc())
        return

    log("=" * 60)
    log("DONE.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"UNCAUGHT EXCEPTION: {e}")
        log(traceback.format_exc())
    finally:
        _log_fh.close()
