#!/usr/bin/env python3
"""Supplementary Figure S1: band structures of all twelve MoSSe/WSSe configurations.

Layout: 6 rows x 4 columns.
  rows    = {AA, AA', AB} x {no SOC, SOC}
  columns = the four chalcogen interface types, S/S, S/Se, Se/S, Se/Se

Every panel is aligned to its own valence-band maximum (E - E_VBM = 0) and carries
the VBM and CBM markers with their k-space locations, which is the evidence behind
Condition 1 of the screening: only the Se/Se column has the VBM at K together with
the CBM displaced onto the K-Gamma path.

Data source: QE bands.x output, {AA,AAp,AB}/{S_S,S_Se,Se_S,Se_Se}/band/{soc,nosoc}/*.dat.gnu
with the k-path and electron count read from the matching band_*.in / band_*.out.
"""

from __future__ import annotations

import glob
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

QE_ROOT = "/Users/jongmin/Workspace/Valleytronics/QuantumEspresso/Janus_TMDC_4stacks"
OUT_DIR = "/Users/jongmin/Workspace/Valleytronics/manuscript/figures"

REGISTRIES = [("AA", "AA"), ("AAp", "AA$'$"), ("AB", "AB")]
INTERFACES = [("S_S", "S/S"), ("S_Se", "S/Se"), ("Se_S", "Se/S"), ("Se_Se", "Se/Se")]
SPINS = [("nosoc", "no SOC", "#7a7a7a"), ("soc", "SOC", "#c1272d")]

HIGH_SYM = {
    (0.5, 0.0, 0.0): "M",
    (1 / 3, 1 / 3, 0.0): "K",
    (0.0, 0.0, 0.0): r"$\Gamma$",
    (-1 / 3, -1 / 3, 0.0): "K$'$",
    (0.0, -0.5, 0.0): "M",
}


def read_bands(path):
    """QE .dat.gnu -> (x[nk], e[nbnd, nk]) in eV."""
    blocks, cur = [], []
    for raw in open(path):
        s = raw.strip()
        if not s:
            if cur:
                blocks.append(cur)
                cur = []
            continue
        f = s.split()
        if len(f) >= 2:
            cur.append((float(f[0]), float(f[1])))
    if cur:
        blocks.append(cur)
    blocks = [b for b in blocks if b]
    x = np.array([p[0] for p in blocks[0]])
    e = np.array([[p[1] for p in b] for b in blocks])
    return x, e


def read_meta(band_dir, spin, x):
    """Occupied-band count and k-path ticks from the QE input/output in band_dir."""
    out = glob.glob(os.path.join(band_dir, "band_*.out"))
    nelec, is_soc = None, (spin == "soc")
    if out:
        t = open(out[0], errors="ignore").read()
        m = re.search(r"number of electrons\s*=\s*([\d.]+)", t)
        if m:
            nelec = float(m.group(1))
        is_soc = bool(re.search(r"noncolin\s*=\s*\.true\.|lspinorb\s*=\s*\.true\.", t, re.I)) or is_soc
    nocc = int(round(nelec if is_soc else nelec / 2)) if nelec else None

    inp = [p for p in glob.glob(os.path.join(band_dir, "band_*.in"))]
    ticks, labels = [x[0], x[-1]], ["", ""]
    if inp:
        lines = open(inp[0], errors="ignore").read().splitlines()
        ki = next((i for i, l in enumerate(lines) if l.strip().startswith("K_POINTS")), None)
        if ki is not None:
            n = int(lines[ki + 1].split()[0])
            pts = []
            for j in range(n):
                f = lines[ki + 2 + j].split()
                pts.append((tuple(round(float(v), 6) for v in f[:3]),
                            int(float(f[3])) if len(f) > 3 else 0))
            labels = []
            for xyz, _ in pts:
                lab = "?"
                for ref, name in HIGH_SYM.items():
                    if all(abs(a - b) < 1e-3 for a, b in zip(xyz, ref)):
                        lab = name
                        break
                labels.append(lab)
            idx, run = [0], 0
            for _, ns in pts[:-1]:
                run += ns
                idx.append(min(run, len(x) - 1))
            ticks = [x[i] for i in idx]
    return nocc, ticks, labels


def kloc(xv, ticks, labels):
    tol = (ticks[-1] - ticks[0]) * 2e-3
    for t, l in zip(ticks, labels):
        if abs(xv - t) <= tol:
            return l
    for i in range(len(ticks) - 1):
        if ticks[i] <= xv <= ticks[i + 1]:
            return f"{labels[i]}–{labels[i+1]}"
    return "?"


def panel(ax, reg_dir, itf_dir, spin, color, show_ylabel, show_xticks):
    bd = os.path.join(QE_ROOT, reg_dir, itf_dir, "band", spin)
    dat = sorted(glob.glob(os.path.join(bd, "*.dat.gnu")))[0]
    x, e = read_bands(dat)
    nocc, ticks, labels = read_meta(bd, spin, x)

    vb, cb = e[:nocc], e[nocc:]
    iv = np.unravel_index(np.argmax(vb), vb.shape)
    ic = np.unravel_index(np.argmin(cb), cb.shape)
    evbm, xv = vb[iv], x[iv[1]]
    ecbm, xc = cb[ic], x[ic[1]]
    e = e - evbm
    gap = ecbm - evbm

    # direct gap at the K point
    ik = int(np.argmin(np.abs(x - ticks[1])))
    kdir = cb[:, ik].min() - vb[:, ik].max()

    ylo, yhi = -2.2, 2.8
    for t in ticks[1:-1]:
        ax.axvline(t, color="0.78", lw=0.5, zorder=0)
    ax.axhline(0, color="0.78", lw=0.5, zorder=0)
    for b in e:                      # only the bands that enter the plotted window
        if b.max() >= ylo and b.min() <= yhi:
            ax.plot(x, b, color=color, lw=0.55, zorder=2)

    ax.plot([xv], [0], "v", ms=4.5, color="#0a1c9c", mec="white", mew=0.4, zorder=5)
    ax.plot([xc], [gap], "^", ms=4.5, color="#0a1c9c", mec="white", mew=0.4, zorder=5)

    lv, lc = kloc(xv, ticks, labels), kloc(xc, ticks, labels)
    ax.text(0.5, 0.975, f"VBM {lv}   CBM {lc}   $E_\\mathrm{{g}}$ {gap:.2f} eV",
            transform=ax.transAxes, fontsize=5.9, color="#0a1c9c",
            va="top", ha="center", zorder=6,
            bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="none", alpha=0.88))

    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(ylo, yhi)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels if show_xticks else [], fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5, length=2)
    ax.set_yticks([-2, -1, 0, 1, 2])
    if show_ylabel:
        ax.set_ylabel(r"$E-E_\mathrm{VBM}$ (eV)", fontsize=7, labelpad=1.5)
    else:
        ax.set_yticklabels([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    return dict(gap=gap, kdir=kdir, vbm=lv, cbm=lc, nocc=nocc, nk=len(x), nbnd=e.shape[0])


def main():
    fig, axes = plt.subplots(6, 4, figsize=(7.4, 9.8), sharex=True)
    plt.subplots_adjust(left=0.115, right=0.995, top=0.945, bottom=0.042,
                        hspace=0.17, wspace=0.07)

    report = {}
    for ri, (reg_dir, reg_lab) in enumerate(REGISTRIES):
        for si, (spin, spin_lab, color) in enumerate(SPINS):
            row = 2 * ri + si
            for ci, (itf_dir, itf_lab) in enumerate(INTERFACES):
                ax = axes[row, ci]
                info = panel(ax, reg_dir, itf_dir, spin, color,
                             show_ylabel=(ci == 0), show_xticks=(row == 5))
                report[(reg_lab, itf_lab, spin)] = info
                if row == 0:
                    ax.set_title(itf_lab, fontsize=9.5, pad=5)
            axes[row, 0].text(-0.40, 0.5, f"{reg_lab}, {spin_lab}",
                              transform=axes[row, 0].transAxes,
                              fontsize=8.5, rotation=90, va="center", ha="center")

    fig.text(0.5, 0.978,
             "Interface type (chalcogen pair facing across the van der Waals gap)",
             ha="center", fontsize=9)

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"figS1_bands_all12.{ext}"), dpi=400)
    plt.close(fig)

    def clean(s):
        return s.replace("$\\Gamma$", "G").replace("K$'$", "K'").replace("–", "-")

    print(f"{'config':<13}{'spin':<7}{'VBM':<7}{'CBM':<7}{'gap(eV)':>9}{'K-direct(eV)':>14}"
          f"{'nocc':>6}{'nk':>6}")
    for (reg, itf, spin), d in report.items():
        print(f"{clean(reg)+'-'+itf:<13}{spin:<7}{clean(d['vbm']):<7}{clean(d['cbm']):<7}"
              f"{d['gap']:9.3f}{d['kdir']:14.3f}{d['nocc']:6d}{d['nk']:6d}")


if __name__ == "__main__":
    main()
