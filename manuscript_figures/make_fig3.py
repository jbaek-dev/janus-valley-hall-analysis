#!/usr/bin/env python3
"""Figure 3 for the MoSSe/WSSe bilayer manuscript (npj Comput. Mater. style).

Three-condition screening figure.

Panel (a)
    Valence-band dispersion along K -> Gamma for the three Se/Se stackings
    (AA red, AA' orange, AB blue), aligned at the K-valley VBM = 0. A dashed
    gray line marks the 5 k_B T_300 = 130 meV criterion. The AA curve dips
    ~230 meV by Gamma; AA' ~88 meV; AB ~72 meV (the K->Gamma hole barriers).

    Data source: Wannier-interpolated SOC bands
        {QE}/{AA,AAp,AB}/Se_Se/berry/soc/janus_band.dat
    with the k-path label indices in the companion janus_band.labelinfo.dat
    (M=1, K=151, G=453, KP=755, M2=905; 905 k-points per band). The valence
    band is traced from K by energy continuity (Wannier bands cross through the
    gap, so a single fixed band index does not track the valence manifold).
    Energies are referenced to the Fermi level read from janus.win
    (fermi_energy), then shifted so the K-valley VBM sits at 0. REAL band data.

Panel (b)
    Three-condition screening summary across all TWELVE configurations
    {AA, AA', AB} x {S/S, S/Se, Se/S, Se/Se}, as a 12-row x 3-column grid of
    green (pass) / red (fail) cells. Only AA-Se/Se passes all three and is
    highlighted as the unique all-pass row.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
QE_ROOT = Path(
    "/Users/jongmin/Workspace/Valleytronics/"
    "QuantumEspresso/Janus_TMDC_4stacks"
)
OUT_DIR = Path(
    "/Users/jongmin/Workspace/Valleytronics/"
    "manuscript/figures"
)

# --------------------------------------------------------------------------
# Style (npj Computational Materials: clean, serif, white background)
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 10,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "mathtext.fontset": "dejavuserif",
})

GREEN = "#2ca02c"
RED = "#d62728"

# Stacking colours for panel (a)
STACK_COLOR = {"AA": "#d62728", "AAp": "#ff7f0e", "AB": "#1f77b4"}
STACK_LABEL = {"AA": "AA", "AAp": "AA$'$", "AB": "AB"}

# Per-case Fermi energies (eV) read from berry/soc/janus.win (fermi_energy);
# they match the PDOS E_FERMI values exactly. Used only as a fallback if the
# .win file is unreadable.
FERMI_FALLBACK = {"AA": -5.5403, "AAp": -5.5632, "AB": -5.5885}
# Mid-gap offset above VBM (eV) used to separate valence from conduction at the
# trace start point. Half of the (VBM->CBM) gap from the PDOS analysis.
MIDGAP = {"AA": 0.581, "AAp": 0.558, "AB": 0.591}

CASES = ["AA", "AAp", "AB"]


# --------------------------------------------------------------------------
# Band-data parsing  (panel a)
# --------------------------------------------------------------------------
def read_fermi(case: str) -> float:
    win = QE_ROOT / case / "Se_Se" / "berry" / "soc" / "janus.win"
    try:
        for line in win.read_text().splitlines():
            if "fermi_energy" in line and "=" in line:
                return float(line.split("=")[1].split()[0])
    except Exception:
        pass
    return FERMI_FALLBACK[case]


def read_labelinfo(case: str) -> Dict[str, int]:
    """Return {label: 1-based k-point index} from janus_band.labelinfo.dat."""
    p = QE_ROOT / case / "Se_Se" / "berry" / "soc" / "janus_band.labelinfo.dat"
    out: Dict[str, int] = {}
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = int(parts[1])
    return out


def load_wannier_bands(case: str):
    """Parse janus_band.dat -> (kdist[N], E[nbands, N]).

    Wannier90 band format: blocks of `kdist energy` separated by blank lines,
    one block per band.
    """
    p = QE_ROOT / case / "Se_Se" / "berry" / "soc" / "janus_band.dat"
    blocks: List = []
    ck: List[float] = []
    ce: List[float] = []
    for line in p.read_text().splitlines():
        if line.strip() == "":
            if ck:
                blocks.append((np.array(ck), np.array(ce)))
                ck, ce = [], []
            continue
        a, b = line.split()[:2]
        ck.append(float(a))
        ce.append(float(b))
    if ck:
        blocks.append((np.array(ck), np.array(ce)))
    kdist = blocks[0][0]
    E = np.array([blk[1] for blk in blocks])  # (nbands, N)
    return kdist, E


def trace_valence(E: np.ndarray, midgap: float, i_start: int) -> np.ndarray:
    """Trace the top valence band starting at k-index i_start by energy
    continuity (predict next energy from local slope, pick the nearest band).

    Wannier bands cross through the gap, so the valence manifold is not a fixed
    band index; continuity tracking follows the physical valence curve.
    E is energy relative to the Fermi level, shape (nbands, N).
    """
    nb, npts = E.shape
    cand = [b for b in range(nb) if E[b, i_start] < midgap]
    cur = max(cand, key=lambda b: E[b, i_start])
    track = np.zeros(npts)
    track[i_start] = E[cur, i_start]

    prev_e, prev_slope = E[cur, i_start], 0.0
    for i in range(i_start + 1, npts):
        pred = prev_e + prev_slope
        best = min(range(nb), key=lambda b: abs(E[b, i] - pred))
        track[i] = E[best, i]
        prev_slope = track[i] - prev_e
        prev_e = track[i]

    prev_e, prev_slope = E[cur, i_start], 0.0
    for i in range(i_start - 1, -1, -1):
        pred = prev_e - prev_slope
        best = min(range(nb), key=lambda b: abs(E[b, i] - pred))
        track[i] = E[best, i]
        prev_slope = prev_e - track[i]
        prev_e = track[i]
    return track


def valence_K_to_G(case: str):
    """Return (x[0..1], E_meV) for the topmost valence band from K to Gamma,
    aligned so K-VBM = 0. x runs 0 (K) -> 1 (Gamma)."""
    ef = read_fermi(case)
    labels = read_labelinfo(case)
    iK = labels["K"] - 1        # 0-based
    iG = labels["G"] - 1
    kdist, E = load_wannier_bands(case)
    Erel = E - ef
    track = trace_valence(Erel, MIDGAP[case], iK)
    track = track - track[iK]   # K-VBM -> 0

    seg_E = track[iK:iG + 1] * 1000.0           # meV
    seg_k = kdist[iK:iG + 1]
    x = (seg_k - seg_k[0]) / (seg_k[-1] - seg_k[0])  # 0..1
    return x, seg_E


# --------------------------------------------------------------------------
# Panel (a): valence dispersion K -> Gamma
# --------------------------------------------------------------------------
def draw_panel_a(ax):
    barriers = {}
    ends = {}
    for case in CASES:
        x, E = valence_K_to_G(case)
        barriers[case] = -(E[-1] - E[0])  # E(K)-E(G), positive = barrier
        ends[case] = E[-1]
        passed = barriers[case] > 130.0
        mark = r"$\checkmark$ passes C2" if passed else r"$\times$ fails C2"
        ax.plot(x, E, color=STACK_COLOR[case], lw=2.0,
                label=f"{STACK_LABEL[case]} ($\\Delta_{{K\\to\\Gamma}}$="
                      f"{barriers[case]:.0f} meV)\n{mark}",
                zorder=5, solid_capstyle="round")

    # y window: a bit below the deepest curve minimum, a touch above 0
    y_lo, y_hi = -330, 60

    # Shade the region that satisfies C2 (E(Gamma) more than 130 meV below
    # the K-VBM) in pale green, and the region that fails it in pale red,
    # so a curve's endpoint at Gamma (x=1) lands visibly in the pass/fail
    # zone -- this is the quantity C2 actually tests, not where a curve
    # dips near K.
    ax.axhspan(y_lo, -130.0, color="#2ca02c", alpha=0.08, zorder=0)
    ax.axhspan(-130.0, 0.0, color="#d62728", alpha=0.06, zorder=0)

    # 5 k_B T_300 = 130 meV criterion (= condition C2's threshold)
    ax.axhline(-130.0, color="0.45", lw=1.3, ls=(0, (6, 4)), zorder=3)
    ax.text(0.985, -130.0 + 6, r"C2 threshold: $5\,k_\mathrm{B}T_{300}$ = 130 meV",
            ha="right", va="bottom", fontsize=8.5, color="0.30",
            transform=ax.get_yaxis_transform(), zorder=6)

    # K-VBM reference line at 0
    ax.axhline(0.0, color="0.75", lw=0.8, ls="-", zorder=1)

    # Endpoint markers at Gamma, colored/filled by pass, hollow by fail --
    # ties directly to the legend's checkmark/cross.
    for case in CASES:
        passed = barriers[case] > 130.0
        ax.plot([1.0], [ends[case]], marker="o", markersize=6,
                markerfacecolor=(STACK_COLOR[case] if passed else "white"),
                markeredgecolor=STACK_COLOR[case], markeredgewidth=1.6,
                zorder=7, clip_on=False)

    ax.set_xlim(0, 1)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"$K$", r"$\Gamma$"], fontsize=11)
    ax.set_ylabel(r"$E - E_\mathrm{VBM}^{K}$ (meV)", fontsize=10)
    ax.tick_params(direction="in", which="both", top=True, right=True,
                   labelsize=9)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.95,
              edgecolor="0.7", handlelength=1.6, borderpad=0.5,
              labelspacing=0.35)
    ax.text(0.025, 0.965, "(a)", transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left")
    return barriers


# --------------------------------------------------------------------------
# Panel (b): three-condition screening grid (12 configs x 3 conditions)
# --------------------------------------------------------------------------
# rows top -> bottom, grouped by stacking. Each entry: (label, [c1, c2, c3])
# True = pass (green), False = fail (red).
# True = pass, False = fail, None = not evaluated (screen is sequential:
# C2/C3 are run only for configurations that clear C1).
SCREEN_ROWS = [
    ("AA-S/S",    [False, None,  None ]),
    ("AA-S/Se",   [False, None,  None ]),
    ("AA-Se/S",   [True,  False, None ]),   # passes C1 (VBM@K, CBM off K); fails C2 (78 meV)
    ("AA-Se/Se",  [True,  True,  True ]),   # unique all-pass
    ("AA$'$-S/S",   [False, None,  None ]),
    ("AA$'$-S/Se",  [False, None,  None ]),
    ("AA$'$-Se/S",  [False, None,  None ]),
    ("AA$'$-Se/Se", [True,  False, False]),
    ("AB-S/S",    [False, None,  None ]),
    ("AB-S/Se",   [False, None,  None ]),
    ("AB-Se/S",   [False, None,  None ]),
    ("AB-Se/Se",  [True,  False, False]),
]

COND_SHORT = ["C1", "C2", "C3"]
COND_KEY = [
    r"C1 = indirect gap, VBM at $K$",
    r"C2 = $K\!\to\!\Gamma$ hole barrier $> 5\,k_\mathrm{B}T_{300}$ (130 meV)",
    r"C3 = $|m_j|{=}5/2$ purity $> 90\%$",
]


def draw_panel_b(ax):
    n_rows = len(SCREEN_ROWS)
    n_cols = 3
    cell_w, cell_h = 1.0, 1.0
    gap = 0.10  # gap between cells

    x_lbl_left = -2.05   # left extent reserved for row labels
    ax.set_xlim(x_lbl_left, n_cols + 1.7)
    ax.set_ylim(-1.25, n_rows + 2.6)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")

    all_pass_row = next(i for i, (_, c) in enumerate(SCREEN_ROWS) if all(c))

    # Column headers (short, above the grid)
    for c in range(n_cols):
        ax.text(c + 0.5, -0.16, COND_SHORT[c], ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color="#222222")

    # Cells
    for r, (label, conds) in enumerate(SCREEN_ROWS):
        is_all_pass = all(conds)
        # row label
        ax.text(-0.18, r + 0.5, label, ha="right", va="center",
                fontsize=8.4,
                fontweight="bold" if is_all_pass else "normal",
                color="#111111" if is_all_pass else "#333333", zorder=5)
        for c, ok in enumerate(conds):
            col = GREEN if ok else (RED if ok is False else "#d8d8d8")
            x0 = c + gap / 2
            y0 = r + gap / 2
            ax.add_patch(Rectangle(
                (x0, y0), cell_w - gap, cell_h - gap,
                facecolor=col, edgecolor="white", linewidth=1.0,
                alpha=0.92 if ok is not None else 0.75, zorder=3))
            cx, cy = c + 0.5, r + 0.5
            if ok is None:
                # not evaluated: en-dash stroke
                ax.plot([cx - 0.14, cx + 0.14], [cy, cy], color="#888888",
                        lw=2.2, solid_capstyle="round", zorder=4)
                continue
            # Draw the check / cross as vector strokes (font-independent).
            if ok:
                ax.plot([cx - 0.20, cx - 0.04, cx + 0.22],
                        [cy + 0.02, cy + 0.18, cy - 0.20],
                        color="white", lw=2.4, solid_capstyle="round",
                        solid_joinstyle="round", zorder=4)
            else:
                ax.plot([cx - 0.17, cx + 0.17], [cy - 0.17, cy + 0.17],
                        color="white", lw=2.4, solid_capstyle="round",
                        zorder=4)
                ax.plot([cx - 0.17, cx + 0.17], [cy + 0.17, cy - 0.17],
                        color="white", lw=2.4, solid_capstyle="round",
                        zorder=4)

    # "all pass" callout on the right of the unique row
    ax.annotate("passes all three",
                xy=(n_cols + 0.02, all_pass_row + 0.5),
                xytext=(n_cols + 0.30, all_pass_row + 0.5),
                ha="left", va="center", fontsize=8.0, color=GREEN,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=1.2),
                annotation_clip=False, zorder=6)

    # Condition key below the grid
    y_key = n_rows + 0.35
    for i, txt in enumerate(COND_KEY):
        ax.text(x_lbl_left + 0.10, y_key + i * 0.62, txt,
                ha="left", va="top", fontsize=7.6, color="#333333")

    ax.text(x_lbl_left, -1.05, "(b)", fontsize=13, fontweight="bold",
            va="bottom", ha="left", transform=ax.transData)


# --------------------------------------------------------------------------
# Build the figure
# --------------------------------------------------------------------------
def main():
    fig = plt.figure(figsize=(7.2, 3.7))
    gs = fig.add_gridspec(
        nrows=1, ncols=2, width_ratios=[1.0, 1.18],
        wspace=0.34, left=0.085, right=0.88, top=0.90, bottom=0.115,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    barriers = draw_panel_a(ax_a)
    draw_panel_b(ax_b)

    # Shared pass/fail legend
    legend_handles = [
        Line2D([0], [0], marker="s", linestyle="", markersize=9,
               markerfacecolor=GREEN, markeredgecolor="white", label="pass"),
        Line2D([0], [0], marker="s", linestyle="", markersize=9,
               markerfacecolor=RED, markeredgecolor="white", label="fail"),
        Line2D([0], [0], marker="s", linestyle="", markersize=9,
               markerfacecolor="#d8d8d8", markeredgecolor="white",
               label="not evaluated (sequential screen)"),
    ]
    fig.legend(handles=legend_handles, loc="upper right", ncol=3,
               frameon=False, fontsize=9, bbox_to_anchor=(0.99, 1.03),
               handletextpad=0.25, columnspacing=1.0)

    png = OUT_DIR / "fig3_screening.png"
    pdf = OUT_DIR / "fig3_screening.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("panel (a) K->Gamma barriers (meV):",
          {k: round(v, 1) for k, v in barriers.items()})
    print("wrote:", png)
    print("wrote:", pdf)


if __name__ == "__main__":
    main()
