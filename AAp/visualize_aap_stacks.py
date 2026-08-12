#!/usr/bin/env python3
"""Plot MoSSe/WSSe AAp-stacking structures from relax input files.

Usage:
    python visualize_aap_stacks.py

Outputs:
    Janus_TMDC_4stacks/visuals/<stack>.png
    Janus_TMDC_4stacks/visuals/AAp_stacking_compare.png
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

ROOT = Path(__file__).resolve().parent
STacks = ["S_S", "S_Se", "Se_S", "Se_Se"]

COLOR_BY_ELEMENT = {
    "Mo": "#1f77b4",
    "W": "#ff7f0e",
    "S": "#9467bd",
    "Se": "#2ca02c",
}

SIZE_BY_Z = (40, 120)

# User clarified labeling convention
CHALCOGEN_LABEL = {
    "S_S": {
        "interlayer_mo": "S",
        "interlayer_w": "Se",
    },
    "S_Se": {
        "interlayer_mo": "S",
        "interlayer_w": "Se",
    },
    "Se_S": {
        "interlayer_mo": "Se",
        "interlayer_w": "S",
    },
    "Se_Se": {
        "interlayer_mo": "Se",
        "interlayer_w": "S",
    },
}


def _is_numeric_token(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def parse_qe_input(path: Path):
    lines = path.read_text().splitlines()
    cell = None
    cell_unit = None
    atoms: List[Tuple[str, np.ndarray]] = []
    coord_unit = None

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("CELL_PARAMETERS"):
            if "(" in line and ")" in line:
                cell_unit = line[line.find("(") + 1 : line.find(")")].strip()
            else:
                cell_unit = "angstrom"
            cell = []
            j = i + 1
            while j < len(lines) and len(cell) < 3:
                raw = lines[j].strip()
                j += 1
                if not raw or raw.startswith("#"):
                    continue
                vals = [float(x) for x in raw.split()[:3]]
                cell.append(vals)
            cell = np.array(cell, dtype=float)
            i = j
            continue

        if line.startswith("ATOMIC_POSITIONS"):
            if "(" in line and ")" in line:
                coord_unit = line[line.find("(") + 1 : line.find(")")].strip()
            else:
                coord_unit = "angstrom"
            j = i + 1
            while j < len(lines):
                raw = lines[j].strip()
                j += 1
                if not raw or raw.startswith("#"):
                    continue
                # stop at next QE section
                if raw.startswith("&") or raw.startswith("K_POINTS"):
                    break
                parts = raw.split()
                if len(parts) >= 4 and _is_numeric_token(parts[1]):
                    elem = parts[0]
                    xyz = np.array([float(x) for x in parts[1:4]], dtype=float)
                    atoms.append((elem, xyz))
            i = j
            continue
        i += 1

    if cell is None:
        raise ValueError(f"CELL_PARAMETERS not found in {path}")
    if not atoms:
        raise ValueError(f"ATOMIC_POSITIONS not found in {path}")

    frac = np.stack([coord for _, coord in atoms], axis=0)
    names = [elem for elem, _ in atoms]

    if coord_unit == "crystal" and cell is not None:
        cart = frac @ cell
    elif coord_unit == "angstrom":
        cart = frac
    else:
        # Default to Cartesian if unit is missing/unknown
        cart = frac if frac.shape[1] == 3 else frac @ cell

    return cell, names, cart


def _get_interlayer_chalcogens(names: List[str], cart: np.ndarray) -> Tuple[int, int]:
    chalcogen_idx = [i for i, elem in enumerate(names) if elem in {"S", "Se"}]
    if len(chalcogen_idx) < 2:
        raise ValueError("Need at least two chalcogen atoms to determine interlayer pair.")

    metal_idx = [i for i, elem in enumerate(names) if elem in {"Mo", "W"}]
    if len(metal_idx) < 2:
        raise ValueError("Need both Mo and W atoms to determine interlayer region.")

    mo_idx = metal_idx[0]
    w_idx = metal_idx[1]
    if names[mo_idx] != "Mo":
        mo_idx, w_idx = w_idx, mo_idx

    z_mo = cart[mo_idx, 2]
    z_w = cart[w_idx, 2]
    mid_z = 0.5 * (z_mo + z_w)

    below_mid = [i for i in chalcogen_idx if cart[i, 2] <= mid_z]
    above_mid = [i for i in chalcogen_idx if cart[i, 2] >= mid_z]

    chosen: List[int] = []
    if below_mid:
        chosen.append(max(below_mid, key=lambda i: cart[i, 2]))
    if above_mid:
        chosen.append(min(above_mid, key=lambda i: cart[i, 2]))

    if len(chosen) < 2:
        chosen = sorted(chalcogen_idx, key=lambda i: abs(cart[i, 2] - mid_z))[:2]

    if len(chosen) != 2:
        raise ValueError("Failed to identify two interlayer chalcogen atoms.")

    if cart[chosen[0], 2] > cart[chosen[1], 2]:
        chosen[0], chosen[1] = chosen[1], chosen[0]

    return int(chosen[0]), int(chosen[1])


def _plot_one_structure(stack: str, outdir: Path):
    path = ROOT / stack / "relax" / "relax.in"
    cell, names, cart = parse_qe_input(path)
    z = cart[:, 2]

    z_min, z_max = float(np.min(z)), float(np.max(z))
    span = max(z_max - z_min, 1e-8)
    size_scale = SIZE_BY_Z[0] + (z - z_min) / span * (SIZE_BY_Z[1] - SIZE_BY_Z[0])

    fig = plt.figure(figsize=(7, 6))
    ax_side = fig.add_subplot(111)
    cell_xy = cell[:2, :2]
    corners = np.array(
        [
            [0.0, 0.0],
            cell_xy[0],
            cell_xy[0] + cell_xy[1],
            cell_xy[1],
            [0.0, 0.0],
        ]
    )
    x_margin = 0.05 * (np.max(corners[:, 0]) - np.min(corners[:, 0]) + 1e-8)
    x_min_top = float(np.min(corners[:, 0])) - x_margin
    x_max_top = float(np.max(corners[:, 0])) + x_margin

    # Distance annotations
    metal_idx = [i for i, elem in enumerate(names) if elem in {"Mo", "W"}]
    if len(metal_idx) == 2:
        i_mo = metal_idx[0] if names[metal_idx[0]] == "Mo" else metal_idx[1]
        i_w = metal_idx[1] if names[metal_idx[1]] == "W" else metal_idx[0]
        metal_dist = float(abs(cart[i_mo, 2] - cart[i_w, 2]))
        x_line = x_min_top + 0.06 * (x_max_top - x_min_top)
        z_mo, z_w = cart[i_mo, 2], cart[i_w, 2]
        x_side_x = x_line
    else:
        metal_dist = None
        x_side_x = None
        z_mo = z_w = None

    # Side view
    for elem, pos, s in zip(names, cart, size_scale):
        x = float(pos[0])
        zz = float(pos[2]) if len(pos) >= 3 else float(pos[1])
        ax_side.scatter(
            x,
            zz,
            s=s,
            c=COLOR_BY_ELEMENT.get(elem, "gray"),
            edgecolors="k",
            linewidth=0.6,
        )
    for elem, pos, zz in zip(names, cart, z):
        x = float(pos[0])
        ax_side.text(
            x,
            zz + 0.5,
            f"{elem}\n{zz:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for zl in np.linspace(z_min, z_max, 6):
        ax_side.axhline(zl, ls="--", lw=0.5, color="0.6")
    try:
        ch1, ch2 = _get_interlayer_chalcogens(names, cart)
        inter_chalcogen_dist = float(abs(cart[ch1, 2] - cart[ch2, 2]))
        ax_side.plot(
            [cart[ch1, 0], cart[ch2, 0]],
            [cart[ch1, 2], cart[ch2, 2]],
            color="black",
            ls="--",
            lw=1.2,
        )
        mid_x_ch = 0.5 * (cart[ch1, 0] + cart[ch2, 0])
        mid_z_ch = 0.5 * (cart[ch1, 2] + cart[ch2, 2])
        inter_name = f"{names[ch1]}-{names[ch2]} (Δz)"
        ax_side.text(
            mid_x_ch + 0.015 * (x_max_top - x_min_top),
            mid_z_ch,
            f"{inter_name}: {inter_chalcogen_dist:.4f} Å",
            fontsize=8,
            va="center",
            ha="left",
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="white",
                edgecolor="black",
                alpha=0.8,
            ),
        )
    except ValueError:
        inter_chalcogen_dist = None

    if metal_dist is not None:
        ax_side.plot([x_side_x, x_side_x], [z_mo, z_w], color="black", lw=1.6)
        ax_side.text(
            x_side_x + 0.03 * (x_max_top - x_min_top),
            0.5 * (z_mo + z_w),
            f"Mo-W (Δz): {metal_dist:.4f} Å",
            fontsize=8,
            va="center",
            ha="left",
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="white",
                edgecolor="black",
                alpha=0.8,
            ),
        )
    ax_side.set_title("Side view (x-z)")
    ax_side.set_xlabel("x (Å)")
    ax_side.set_ylabel("z (Å)")
    ax_side.set_ylim(z_min - 0.8, z_max + 0.8)
    ax_side.set_xlim(x_min_top, x_max_top)
    ax_side.set_aspect(1.0 * (x_max_top - x_min_top) / (z_max - z_min + 1e-8))

    # Shared legend and labels
    legend_elems = [
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", label="Mo", markerfacecolor=COLOR_BY_ELEMENT["Mo"], markeredgecolor="k"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", label="W", markerfacecolor=COLOR_BY_ELEMENT["W"], markeredgecolor="k"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", label="S", markerfacecolor=COLOR_BY_ELEMENT["S"], markeredgecolor="k"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", label="Se", markerfacecolor=COLOR_BY_ELEMENT["Se"], markeredgecolor="k"),
    ]
    ax_side.legend(handles=legend_elems, loc="upper right")

    label = CHALCOGEN_LABEL[stack]
    text = (
        f"Stack: {stack} (AAp)\n"
        f"Mo interlayer-side chalcogen: {label['interlayer_mo']}\n"
        f"W interlayer-side chalcogen: {label['interlayer_w']}\n"
        f"z range = {z_min:.3f} - {z_max:.3f} Å"
    )
    fig.suptitle(text)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_png = outdir / f"{stack}.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def _make_comparison(plots: Iterable[Path], outdir: Path):
    fig = plt.figure(figsize=(14, 7))
    axes = fig.subplots(2, 2)

    for ax, p in zip(axes.flatten(), plots):
        img = plt.imread(p)
        ax.imshow(img)
        ax.set_title(p.stem)
        ax.axis("off")

    for ax in axes.flatten()[len(plots) :]:
        ax.axis("off")

    out = outdir / "AAp_stacking_compare.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main():
    outdir = ROOT / "visuals"
    outdir.mkdir(exist_ok=True)

    outputs = []
    for stack in STacks:
        inp = ROOT / stack / "relax" / "relax.in"
        if not inp.exists():
            print(f"[skip] {inp} not found")
            continue
        print(f"[ok] {stack}")
        outputs.append(_plot_one_structure(stack, outdir))

    if not outputs:
        raise RuntimeError("No structures were plotted; check input paths.")

    comp = _make_comparison(outputs, outdir)
    print("Wrote:")
    for p in outputs:
        print(f" - {p}")
    print(f" - {comp}")


if __name__ == "__main__":
    main()
