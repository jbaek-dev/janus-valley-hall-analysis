#!/usr/bin/env python3
"""Plot QE band structures with VBM/CBM annotations in the requested style."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


LABEL_MAP = {
    (0.5, 0.0, 0.0): "M",
    (1.0 / 3.0, 1.0 / 3.0, 0.0): "K",
    (0.0, 0.0, 0.0): r"$\Gamma$",
    (-1.0 / 3.0, -1.0 / 3.0, 0.0): "K'",
    (0.0, -0.5, 0.0): "M",
}


@dataclass
class ParsedData:
    path: Path
    structure: str
    spin: str
    bands: List[List[tuple[float, float]]]
    occupied: int
    tick_positions: List[float]
    tick_labels: List[str]


def parse_dat_gnu(path: Path) -> List[List[tuple[float, float]]]:
    bands: List[List[tuple[float, float]]] = []
    current: List[tuple[float, float]] = []

    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                if current:
                    bands.append(current)
                    current = []
                continue
            parts = line.split()
            if len(parts) >= 2:
                current.append((float(parts[0]), float(parts[1])))

    if current:
        bands.append(current)
    return [band for band in bands if band]


def parse_occupied_bands(sim_dir: Path, total_bands: int) -> int:
    for fname in ["band_nosoc.out", "band_soc.out", "bands_pp.out", "band.out"]:
        out_path = sim_dir / fname
        if not out_path.exists():
            continue
        text = out_path.read_text(encoding="utf-8", errors="ignore")
        match = re.search(r"number of electrons\s*=\s*([0-9]+(?:\.[0-9]+)?)", text)
        if match:
            nelec = float(match.group(1))
            is_soc = bool(
                re.search(r"\bnoncolin\s*=\s*\.true\.", text, re.IGNORECASE)
                or re.search(r"\blspinorb\s*=\s*\.true\.", text, re.IGNORECASE)
                or re.search(r"spin-orbit", text, re.IGNORECASE)
            )
            occupied = nelec if is_soc else (nelec / 2.0)
            return max(1, min(int(math.ceil(occupied - 1e-9)), total_bands))
    return max(1, min(total_bands // 2, total_bands))


def parse_kpath_metadata(sim_dir: Path, x_values: List[float]) -> tuple[List[float], List[str]]:
    in_candidates = ["band_nosoc.in", "band_soc.in", "bands.in", "band.in"]
    in_path = None
    for name in in_candidates:
        candidate = sim_dir / name
        if candidate.exists():
            in_path = candidate
            break

    if in_path is None:
        return [x_values[0], x_values[-1]], ["k-start", "k-end"]

    lines = in_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    k_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("K_POINTS"):
            k_idx = idx
            break
    if k_idx is None or k_idx + 2 >= len(lines):
        return [x_values[0], x_values[-1]], ["k-start", "k-end"]

    n_points = int(lines[k_idx + 1].strip())
    coords = []
    for offset in range(n_points):
        parts = lines[k_idx + 2 + offset].split()
        xyz = tuple(round(float(v), 6) for v in parts[:3])
        nstep = int(float(parts[3])) if len(parts) >= 4 else 0
        coords.append((xyz, nstep))

    labels = []
    for xyz, _ in coords:
        label = "k"
        for ref_xyz, ref_label in LABEL_MAP.items():
            if all(abs(a - b) < 1e-4 for a, b in zip(xyz, ref_xyz)):
                label = ref_label
                break
        labels.append(label)

    indices = [0]
    running = 0
    for _, nstep in coords[:-1]:
        running += nstep
        indices.append(min(running, len(x_values) - 1))

    tick_positions = [x_values[idx] for idx in indices]
    return tick_positions, labels


def find_vbm_cbm(bands: List[List[tuple[float, float]]], occupied: int) -> tuple[float, float, float, float]:
    vbm = -float("inf")
    cbm = float("inf")
    vbm_x = float("nan")
    cbm_x = float("nan")

    for band_idx, band in enumerate(bands):
        ys = [y for _, y in band]
        xs = [x for x, _ in band]
        if band_idx < occupied:
            local_max = max(ys)
            if local_max > vbm:
                max_idx = ys.index(local_max)
                vbm = local_max
                vbm_x = xs[max_idx]
        else:
            local_min = min(ys)
            if local_min < cbm:
                min_idx = ys.index(local_min)
                cbm = local_min
                cbm_x = xs[min_idx]
    return vbm, vbm_x, cbm, cbm_x


def classify_k_location(x: float, tick_positions: List[float], tick_labels: List[str]) -> str:
    tol = max((tick_positions[-1] - tick_positions[0]) * 1e-3, 1e-4)
    for pos, label in zip(tick_positions, tick_labels):
        if abs(x - pos) <= tol:
            return label

    for i in range(len(tick_positions) - 1):
        left = tick_positions[i]
        right = tick_positions[i + 1]
        if left <= x <= right:
            return f"{tick_labels[i]}-{tick_labels[i + 1]}"
    return "path"


def classify_k_location_with_near(x: float, tick_positions: List[float], tick_labels: List[str]) -> str:
    base = classify_k_location(x, tick_positions, tick_labels)
    total = tick_positions[-1] - tick_positions[0]
    if total <= 0:
        return base

    for pos, label in zip(tick_positions, tick_labels):
        if label == r"$\Gamma$":
            if abs(x - pos) <= 0.02 * total:
                return "near " + label
            break
    return base


def shift_bands_to_vbm(bands: List[List[tuple[float, float]]], vbm: float) -> List[List[tuple[float, float]]]:
    return [[(x, y - vbm) for x, y in band] for band in bands]


def detect_soc_splitting(data: ParsedData, shifted_bands: List[List[tuple[float, float]]]) -> tuple[float, float] | None:
    if data.spin != "soc":
        return None

    for pos, label in zip(data.tick_positions, data.tick_labels):
        if label == "K":
            target_x = pos
            break
    else:
        return None

    tol = max((data.tick_positions[-1] - data.tick_positions[0]) * 1e-3, 1e-4)
    energies = []
    for band_idx in range(min(data.occupied + 4, len(shifted_bands))):
        band = shifted_bands[band_idx]
        for x, y in band:
            if abs(x - target_x) <= tol:
                energies.append((band_idx, y))
                break

    valence = sorted([y for idx, y in energies if idx < data.occupied], reverse=True)
    if len(valence) < 2:
        return None
    return target_x, valence[0] - valence[1]


def plot_one(data: ParsedData, out_dir: Path) -> Path:
    x_all = [x for band in data.bands for x, _ in band]
    y_all = [y for band in data.bands for _, y in band]
    x_min, x_max = min(x_all), max(x_all)

    raw_vbm, raw_vbm_x, raw_cbm, raw_cbm_x = find_vbm_cbm(data.bands, data.occupied)
    shifted_bands = shift_bands_to_vbm(data.bands, raw_vbm)
    vbm = 0.0
    cbm = raw_cbm - raw_vbm

    shifted_y = [y for band in shifted_bands for _, y in band]
    y_min = min(shifted_y)
    y_max = max(shifted_y)

    fig, ax = plt.subplots(figsize=(6.2, 6.5))
    fig.patch.set_facecolor("#efefef")
    ax.set_facecolor("#efefef")

    for x_pos in data.tick_positions:
        ax.axvline(x_pos, color="gray", linestyle="--", linewidth=0.7, alpha=0.35, zorder=0)
    ax.axhline(0.0, color="gray", linewidth=0.8, alpha=0.7, zorder=0)

    for band in shifted_bands:
        ax.plot(
            [x for x, _ in band],
            [y for _, y in band],
            color="#53bb7a",
            linewidth=1.0,
            alpha=1.0,
        )

    ax.scatter([raw_vbm_x], [vbm], marker="v", s=80, color="#aa0000", zorder=5)
    ax.scatter([raw_cbm_x], [cbm], marker="^", s=80, color="#0a1c9c", zorder=5)

    gap = cbm - vbm
    arrow_x = x_min + 0.58 * (x_max - x_min)
    dx = x_max - x_min
    vbm_text_x = raw_vbm_x + 0.08 * dx
    vbm_text_y = 0.18
    cbm_text_x = raw_cbm_x + 0.07 * dx
    cbm_text_y = cbm + 0.2
    gap_text_x = arrow_x + 0.03 * dx
    gap_text_y = gap / 2.0
    gamma_pos = None
    for pos, label in zip(data.tick_positions, data.tick_labels):
        if label == r"$\Gamma$":
            gamma_pos = pos
            break

    if abs(vbm_text_x - gap_text_x) < 0.11 * dx and abs(vbm_text_y - gap_text_y) < 0.5:
        vbm_text_x = raw_vbm_x + 0.13 * dx
        vbm_text_y = 0.34
        gap_text_x = arrow_x + 0.10 * dx

    if abs(cbm_text_x - gap_text_x) < 0.12 * dx and abs(cbm_text_y - gap_text_y) < 0.7:
        cbm_text_x = raw_cbm_x - 0.17 * dx
        cbm_text_y = min(cbm + 0.35, 1.35)

    if abs(cbm_text_x - vbm_text_x) < 0.15 * dx and abs(cbm_text_y - vbm_text_y) < 0.9:
        if raw_cbm_x >= raw_vbm_x:
            cbm_text_x = raw_cbm_x + 0.12 * dx
        else:
            cbm_text_x = raw_cbm_x - 0.17 * dx
        cbm_text_y = min(cbm + 0.45, 1.45)

    if abs(vbm_text_x - gap_text_x) < 0.14 * dx and abs(vbm_text_y - gap_text_y) < 0.55:
        vbm_text_x = raw_vbm_x + 0.16 * dx
        vbm_text_y = 0.42

    # When the VBM is near Gamma, keep the red label below the axis and the gap text above it.
    if gamma_pos is not None and abs(raw_vbm_x - gamma_pos) < 0.06 * dx:
        vbm_text_x = raw_vbm_x + 0.16 * dx
        vbm_text_y = -0.34
        gap_text_x = arrow_x + 0.10 * dx
        gap_text_y = max(gap / 2.0, 0.62)

    if data.spin == "soc":
        vbm_label = classify_k_location_with_near(raw_vbm_x, data.tick_positions, data.tick_labels)
    else:
        vbm_label = classify_k_location(raw_vbm_x, data.tick_positions, data.tick_labels)
    cbm_label = classify_k_location(raw_cbm_x, data.tick_positions, data.tick_labels)

    ax.annotate(
        f"VBM @ {vbm_label}\n({raw_vbm:.4f} eV)",
        xy=(raw_vbm_x, vbm),
        xytext=(vbm_text_x, vbm_text_y),
        color="#aa0000",
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color="#aa0000", lw=1.2),
    )
    ax.annotate(
        f"CBM @ {cbm_label}\n({raw_cbm:.4f} eV)",
        xy=(raw_cbm_x, cbm),
        xytext=(cbm_text_x, cbm_text_y),
        color="#0a1c9c",
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color="#0a1c9c", lw=1.2),
    )

    ax.annotate(
        "",
        xy=(arrow_x, cbm),
        xytext=(arrow_x, vbm),
        arrowprops=dict(arrowstyle="<->", color="darkgreen", lw=1.7),
    )
    gap_kind = "Indirect" if abs(raw_cbm_x - raw_vbm_x) > 1e-3 else "Direct"
    ax.text(
        gap_text_x,
        gap_text_y,
        f"{gap_kind}\ngap\n{gap:.4f} eV",
        color="darkgreen",
        fontsize=11,
        va="center",
    )

    splitting = detect_soc_splitting(data, shifted_bands)
    if splitting is not None and splitting[1] > 1e-3:
        split_x, split_e = splitting
        ax.annotate(
            "",
            xy=(split_x - 0.035 * (x_max - x_min), 0.0),
            xytext=(split_x - 0.035 * (x_max - x_min), -split_e),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.6),
        )
        ax.text(
            split_x - 0.06 * (x_max - x_min),
            -split_e / 2.0,
            f"SOC\n{split_e * 1000:.0f} meV",
            color="darkorange",
            fontsize=10,
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff6e8", ec="darkorange", lw=0.8),
        )

    flavor = "noncollinear SOC" if data.spin == "soc" else "no SOC"
    ax.text(
        x_min + 0.01 * (x_max - x_min),
        y_min + 0.12,
        f"VBM = 0 eV  |  DFT-D3(BJ)  |  {flavor}",
        color="gray",
        fontsize=10,
    )

    ax.set_xlim(x_min - 0.01 * (x_max - x_min), x_max + 0.01 * (x_max - x_min))
    ax.set_ylim(max(-3.5, y_min - 0.1), min(2.0, y_max + 0.1))
    ax.set_xticks(data.tick_positions)
    ax.set_xticklabels(data.tick_labels, fontsize=16)
    ax.set_ylabel("Energy (eV)", fontsize=15)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_title(f"{data.structure}  -  {data.spin} Band Structure", fontsize=16, fontweight="bold")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{data.structure}_{data.spin}.png"
    fig.tight_layout()
    fig.savefig(out_file, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_file


def build_summary(outputs: List[tuple[str, Path]], out_dir: Path) -> None:
    order = [
        "S_S_nosoc",
        "S_Se_nosoc",
        "Se_S_nosoc",
        "Se_Se_nosoc",
        "S_S_soc",
        "S_Se_soc",
        "Se_S_soc",
        "Se_Se_soc",
    ]
    by_name = {name: path for name, path in outputs}
    fig, axes = plt.subplots(2, 4, figsize=(16, 14))
    axes_flat = axes.flatten()

    for idx, key in enumerate(order):
        ax = axes_flat[idx]
        if key not in by_name:
            ax.axis("off")
            continue
        ax.imshow(mpimg.imread(by_name[key]))
        ax.set_title(key, fontsize=11)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "band_diagrams_soc_nosoc_4x2.png", dpi=180)
    plt.close(fig)


def discover_dat_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for stack_dir in sorted(root.iterdir()):
        if stack_dir.is_dir() and not stack_dir.name.startswith("."):
            for spin in ("nosoc", "soc"):
                files.extend(sorted((stack_dir / "band" / spin).glob("*.dat.gnu")))
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="Janus_TMDC_4stacks")
    parser.add_argument("--out", default="band_plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    outputs: List[tuple[str, Path]] = []
    for dat_path in discover_dat_files(root):
        structure = dat_path.parent.parent.parent.name
        spin = dat_path.parent.name
        bands = parse_dat_gnu(dat_path)
        occupied = parse_occupied_bands(dat_path.parent, len(bands))
        x_values = [x for x, _ in bands[0]]
        tick_positions, tick_labels = parse_kpath_metadata(dat_path.parent, x_values)
        data = ParsedData(
            path=dat_path,
            structure=structure,
            spin=spin,
            bands=bands,
            occupied=occupied,
            tick_positions=tick_positions,
            tick_labels=tick_labels,
        )
        outputs.append((f"{structure}_{spin}", plot_one(data, out_dir)))

    build_summary(outputs, out_dir)


if __name__ == "__main__":
    main()
