#!/usr/bin/env python3
"""Plot MoSSe/WSSe AA'-stacking structures from relax input files (TOP VIEW).

Top view projects atom positions onto the x-y plane so that the lateral
(in-plane) offset between Mo and W can be clearly inspected.  This is
especially useful for AA' and AB stackings where Mo and W do NOT sit on
top of each other.

Usage:
    python visualize_aap_topview.py

Outputs:
    Janus_TMDC_4stacks/AAp/visuals/<stack>_topview.png
    Janus_TMDC_4stacks/AAp/visuals/AAp_stacking_topview_compare.png
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg", force=True)
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
STACKS = ["S_S", "S_Se", "Se_S", "Se_Se"]

COLOR_BY_ELEMENT = {
    "Mo": "#1f77b4",   # blue
    "W":  "#ff7f0e",   # orange
    "S":  "#9467bd",   # purple
    "Se": "#2ca02c",   # green
}

# Marker shape distinguishes element type at a glance
MARKER_BY_ELEMENT = {
    "Mo": "o",   # circle
    "W":  "s",   # square
    "S":  "^",   # triangle-up
    "Se": "D",   # diamond
}

# Marker size range: atoms with higher z appear larger (closer to viewer from top)
SIZE_BY_Z = (60, 200)

# Human-readable stacking description
STACK_DESCRIPTION = {
    "S_S":  "Mo-S | S-W  interface",
    "S_Se": "Mo-S | Se-W interface",
    "Se_S": "Mo-Se| S-W  interface",
    "Se_Se":"Mo-Se| Se-W interface",
}


# ---------------------------------------------------------------------------
# QE input parser  (identical logic to visualize_aap_stacks.py)
# ---------------------------------------------------------------------------

def _is_numeric_token(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def parse_qe_input(path: Path):
    """Return (cell [3x3 Å], element_names, cart_coords [Nx3 Å])."""
    lines = path.read_text().splitlines()
    cell = None
    cell_unit = None
    atoms: List[Tuple[str, np.ndarray]] = []
    coord_unit = None

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("CELL_PARAMETERS"):
            cell_unit = (
                line[line.find("(") + 1: line.find(")")].strip()
                if ("(" in line and ")" in line)
                else "angstrom"
            )
            cell = []
            j = i + 1
            while j < len(lines) and len(cell) < 3:
                raw = lines[j].strip(); j += 1
                if not raw or raw.startswith("#"):
                    continue
                cell.append([float(x) for x in raw.split()[:3]])
            cell = np.array(cell, dtype=float)
            i = j
            continue

        if line.startswith("ATOMIC_POSITIONS"):
            coord_unit = (
                line[line.find("(") + 1: line.find(")")].strip()
                if ("(" in line and ")" in line)
                else "angstrom"
            )
            j = i + 1
            while j < len(lines):
                raw = lines[j].strip(); j += 1
                if not raw or raw.startswith("#"):
                    continue
                if raw.startswith("&") or raw.startswith("K_POINTS"):
                    break
                parts = raw.split()
                if len(parts) >= 4 and _is_numeric_token(parts[1]):
                    atoms.append((parts[0], np.array([float(x) for x in parts[1:4]])))
            i = j
            continue
        i += 1

    if cell is None:
        raise ValueError(f"CELL_PARAMETERS not found in {path}")
    if not atoms:
        raise ValueError(f"ATOMIC_POSITIONS not found in {path}")

    frac  = np.stack([c for _, c in atoms], axis=0)
    names = [e for e, _ in atoms]

    if coord_unit == "crystal":
        cart = frac @ cell
    else:
        cart = frac           # already Cartesian Å

    return cell, names, cart


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit_cell_corners(a1: np.ndarray, a2: np.ndarray) -> tuple:
    """x,y arrays of the unit-cell parallelogram (closed loop)."""
    pts = np.array([
        [0., 0.],
        a1,
        a1 + a2,
        a2,
        [0., 0.],
    ])
    return pts[:, 0], pts[:, 1]


def _draw_unit_cell(ax, a1, a2, lw=1.6, color="k"):
    cx, cy = _unit_cell_corners(a1, a2)
    ax.plot(cx, cy, color=color, lw=lw, ls="-", zorder=3)
    # Lattice-vector arrows
    for v, label, offset in [(a1, "a₁", np.array([0., -0.4])),
                              (a2, "a₂", np.array([-0.5, 0.1]))]:
        ax.annotate(
            "", xy=v , xytext=[0, 0],
            arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
            zorder=4,
        )
        ax.text(
            v[0] / 2 + offset[0], v[1] / 2 + offset[1],
            label, fontsize=8, ha="center", va="center", color=color,
        )


def _wrap_to_cell(xy: np.ndarray, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Wrap a 2-D point into the [0,1)×[0,1) fractional range of the unit cell."""
    cell2 = np.stack([a1, a2], axis=0)          # (2,2)
    frac  = np.linalg.solve(cell2.T, xy)
    frac  = frac - np.floor(frac)
    return frac @ cell2


# ---------------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------------

def _plot_one_structure_topview(stack: str, outdir: Path) -> Path:
    path = ROOT / stack / "relax" / "relax.in"
    cell, names, cart = parse_qe_input(path)

    # In-plane lattice vectors (x-y components of the 3-D cell)
    a1 = cell[0, :2]
    a2 = cell[1, :2]

    x = cart[:, 0]
    y = cart[:, 1]
    z = cart[:, 2]

    # Marker size proportional to z → higher atoms look bigger (front-most)
    z_min, z_max = float(z.min()), float(z.max())
    span = max(z_max - z_min, 1e-8)
    sizes = SIZE_BY_Z[0] + (z - z_min) / span * (SIZE_BY_Z[1] - SIZE_BY_Z[0])

    fig, ax = plt.subplots(figsize=(7, 7))

    # ── 1. Ghost atoms in neighbouring unit cells ─────────────────────────
    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:
            if di == 0 and dj == 0:
                continue
            shift = di * a1 + dj * a2
            for elem, (xi, yi), s in zip(names, zip(x, y), sizes):
                ax.scatter(
                    xi + shift[0], yi + shift[1],
                    s=s * 0.45,
                    c=COLOR_BY_ELEMENT.get(elem, "gray"),
                    marker=MARKER_BY_ELEMENT.get(elem, "o"),
                    alpha=0.20,
                    edgecolors="gray",
                    linewidth=0.3,
                    zorder=2,
                )

    # ── 2. Unit-cell boundary + lattice vectors ───────────────────────────
    _draw_unit_cell(ax, a1, a2)

    # ── 3. Main-cell atoms ────────────────────────────────────────────────
    for elem, xi, yi, zi, s in zip(names, x, y, z, sizes):
        ax.scatter(
            xi, yi,
            s=s,
            c=COLOR_BY_ELEMENT.get(elem, "gray"),
            marker=MARKER_BY_ELEMENT.get(elem, "o"),
            edgecolors="k",
            linewidth=0.8,
            zorder=5,
        )
        ax.text(
            xi, yi + 0.22,
            f"{elem}\nz={zi:.3f}",
            ha="center", va="bottom",
            fontsize=7.5,
            zorder=6,
        )

    # ── 4. Mo → W lateral offset arrow ───────────────────────────────────
    mo_idx = next((i for i, n in enumerate(names) if n == "Mo"), None)
    w_idx  = next((i for i, n in enumerate(names) if n == "W"),  None)

    if mo_idx is not None and w_idx is not None:
        mo_xy = cart[mo_idx, :2]
        w_xy  = cart[w_idx,  :2]
        delta = w_xy - mo_xy
        lateral_dist = float(np.linalg.norm(delta))

        ax.annotate(
            "",
            xy=w_xy, xytext=mo_xy,
            arrowprops=dict(
                arrowstyle="->",
                color="red",
                lw=2.0,
                mutation_scale=15,
            ),
            zorder=7,
        )
        mid = 0.5 * (mo_xy + w_xy)
        perp = np.array([-delta[1], delta[0]])
        perp /= np.linalg.norm(perp) + 1e-12
        label_pos = mid + perp * 0.35
        ax.text(
            label_pos[0], label_pos[1],
            f"Mo→W Δxy: {lateral_dist:.4f} Å",
            fontsize=8, color="red", ha="center", va="center",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white", edgecolor="red", alpha=0.85,
            ),
            zorder=8,
        )

    # ── 5. Interlayer chalcogen lateral offset ────────────────────────────
    # Find the chalcogen closest to Mo from above and closest to W from below
    chalc_idx = [i for i, n in enumerate(names) if n in {"S", "Se"}]
    if mo_idx is not None and w_idx is not None and len(chalc_idx) >= 2:
        z_mo = float(cart[mo_idx, 2])
        z_w  = float(cart[w_idx,  2])
        mid_z = 0.5 * (z_mo + z_w)

        # chalcogen in the interlayer gap: closest above midz from Mo side,
        # closest below midz from W side (or just nearest pair to midz)
        below = [i for i in chalc_idx if cart[i, 2] < mid_z]
        above = [i for i in chalc_idx if cart[i, 2] >= mid_z]

        ch_lo = max(below, key=lambda i: cart[i, 2]) if below else None
        ch_hi = min(above, key=lambda i: cart[i, 2]) if above else None

        if ch_lo is not None and ch_hi is not None:
            lo_xy = cart[ch_lo, :2]
            hi_xy = cart[ch_hi, :2]
            ch_delta     = hi_xy - lo_xy
            ch_lat_dist  = float(np.linalg.norm(ch_delta))

            ax.annotate(
                "",
                xy=hi_xy, xytext=lo_xy,
                arrowprops=dict(
                    arrowstyle="->",
                    color="#555555",
                    lw=1.4,
                    linestyle="dashed",
                    mutation_scale=12,
                ),
                zorder=7,
            )
            ch_mid = 0.5 * (lo_xy + hi_xy)
            if ch_lat_dist > 0.01:
                ch_perp = np.array([-ch_delta[1], ch_delta[0]])
                ch_perp /= np.linalg.norm(ch_perp) + 1e-12
                ch_label_pos = ch_mid - ch_perp * 0.35
            else:
                ch_label_pos = ch_mid + np.array([0.4, 0.0])

            ax.text(
                ch_label_pos[0], ch_label_pos[1],
                f"{names[ch_lo]}→{names[ch_hi]} Δxy: {ch_lat_dist:.4f} Å",
                fontsize=7.5, color="#333333", ha="center", va="center",
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor="white", edgecolor="#555555", alpha=0.80,
                ),
                zorder=8,
            )

    # ── 6. Axes formatting ────────────────────────────────────────────────
    ax.set_aspect("equal")
    ax.set_xlabel("x (Å)", fontsize=10)
    ax.set_ylabel("y (Å)", fontsize=10)

    # Determine plot limits: encompass unit cell + small margin
    all_corners = np.array([
        [0, 0], a1.tolist(), (a1 + a2).tolist(), a2.tolist()
    ])
    pad = max(float(np.linalg.norm(a1)), float(np.linalg.norm(a2))) * 0.15
    ax.set_xlim(all_corners[:, 0].min() - pad, all_corners[:, 0].max() + pad)
    ax.set_ylim(all_corners[:, 1].min() - pad, all_corners[:, 1].max() + pad)

    # ── 7. Legend ─────────────────────────────────────────────────────────
    legend_handles = [
        Line2D([0], [0], marker=MARKER_BY_ELEMENT[e], linestyle="", color="w",
               label=e, markerfacecolor=COLOR_BY_ELEMENT[e],
               markeredgecolor="k", markersize=9)
        for e in ("Mo", "W", "S", "Se")
    ] + [
        Line2D([0], [0], linestyle="-",  color="red",     lw=2, label="Mo→W  lateral Δ"),
        Line2D([0], [0], linestyle="--", color="#555555",  lw=1.4, label="Chalc. lateral Δ"),
        mpatches.Patch(facecolor="white", edgecolor="k", label="smaller = lower z"),
        mpatches.Patch(facecolor="white", edgecolor="k",
                       label="larger  = higher z", linewidth=2),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=7.5,
              framealpha=0.9)

    # ── 8. Title ──────────────────────────────────────────────────────────
    desc = STACK_DESCRIPTION.get(stack, stack)
    ax.set_title(
        f"Top view (x-y)  —  AA' stack: {stack}\n"
        f"({desc})\n"
        f"|a₁| = {np.linalg.norm(a1):.4f} Å   "
        f"|a₂| = {np.linalg.norm(a2):.4f} Å",
        fontsize=10,
    )

    fig.tight_layout()
    out_png = outdir / f"{stack}_topview.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# Comparison grid
# ---------------------------------------------------------------------------

def _make_comparison(plots: Iterable[Path], outdir: Path) -> Path:
    plots = list(plots)
    n = len(plots)
    ncols = 2
    nrows = (n + 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 6.5 * nrows))
    axes_flat = axes.flatten() if n > 1 else [axes]

    for ax, p in zip(axes_flat, plots):
        img = plt.imread(p)
        ax.imshow(img)
        ax.set_title(p.stem, fontsize=11)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("AA' Stacking — Top View Comparison", fontsize=13, y=1.01)
    fig.tight_layout()
    out = outdir / "AAp_stacking_topview_compare.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    outdir = ROOT / "visuals"
    outdir.mkdir(exist_ok=True)

    outputs: List[Path] = []
    for stack in STACKS:
        inp = ROOT / stack / "relax" / "relax.in"
        if not inp.exists():
            print(f"[skip] {inp} not found")
            continue
        print(f"[plot] {stack} …", end=" ", flush=True)
        out = _plot_one_structure_topview(stack, outdir)
        outputs.append(out)
        print(f"→ {out.name}")

    if not outputs:
        raise RuntimeError("No structures were plotted; check input paths.")

    comp = _make_comparison(outputs, outdir)
    print("\nWrote:")
    for p in outputs:
        print(f"  {p}")
    print(f"  {comp}")


if __name__ == "__main__":
    main()

