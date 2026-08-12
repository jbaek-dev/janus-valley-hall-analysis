#!/usr/bin/env python3
"""Figure 1 for the MoSSe/WSSe bilayer manuscript (npj Comput. Mater. style).

Panels:
  (a-c) Side-view VESTA-style ball-and-stick of AA, AA', AB registries (Se/Se interface)
  (d-f) Top-view of the same configurations (in-plane registry)
  (g)   Schematic of the four chalcogen interface types for the AA stacking.

Rendering: matplotlib mimicking VESTA (radial-gradient shaded spheres,
bicolor cylinder-shaded bonds, single fixed light direction). Colors and
relative atomic radii are taken directly from VESTA's own elements.ini
(/Users/jongmin/Workspace/_tools/VESTA/VESTA.app/Contents/Resources/elements.ini)
so panel colors match what VESTA itself renders.

Parsing: ASE read(..., format='espresso-in') with a manual fallback.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
QE_ROOT = Path(
    "/Users/jongmin/Workspace/Valleytronics/QuantumEspresso/Janus_TMDC_4stacks"
)
OUT_DIR = Path(
    "/Users/jongmin/Workspace/Valleytronics/manuscript/figures"
)

REGISTRIES = [
    ("AA", QE_ROOT / "AA" / "Se_Se" / "relax" / "relax.in"),
    ("AA$'$", QE_ROOT / "AAp" / "Se_Se" / "relax" / "relax.in"),
    ("AB", QE_ROOT / "AB" / "Se_Se" / "relax" / "relax.in"),
]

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

# Element colours: VESTA defaults, read directly from elements.ini
COLOR = {
    "Mo": "#B486B0",
    "W":  "#8E8A80",
    "S":  "#FFFA00",
    "Se": "#9AEF10",
}
# Display radius (Angstrom-ish), scaled 0.45x from VESTA's covalent radius
# column (Mo 1.40, W 1.41, S 1.04, Se 1.04) so ball-and-stick sticks stay
# visible between non-touching spheres, matching VESTA's default style.
RADIUS = {"Mo": 0.63, "W": 0.635, "S": 0.468, "Se": 0.468}
# Covalent-ish radii used only for bond detection (Angstrom)
COV = {"Mo": 1.54, "W": 1.62, "S": 1.05, "Se": 1.20}
BOND_TOL = 1.30  # bond if dist < BOND_TOL*(cov_i+cov_j)

ELEMS = ["Mo", "W", "S", "Se"]

# Fixed light direction (unit-ish vector, upper-left) used for every sphere
# and bond so the whole figure reads as one consistent illumination.
LIGHT = np.array([-0.42, 0.42])


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def _manual_parse(path: Path):
    """Fallback QE pw.x input parser -> (cell 3x3, names, cart Nx3) in Angstrom."""
    lines = path.read_text().splitlines()
    cell = None
    coord_unit = None
    names: List[str] = []
    coords: List[np.ndarray] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.upper().startswith("CELL_PARAMETERS"):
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
        if line.upper().startswith("ATOMIC_POSITIONS"):
            coord_unit = (line[line.find("(")+1:line.find(")")].strip().lower()
                          if "(" in line and ")" in line else "alat")
            j = i + 1
            while j < len(lines):
                raw = lines[j].strip(); j += 1
                if not raw or raw.startswith("#"):
                    continue
                if raw.startswith("&") or raw.upper().startswith("K_POINTS"):
                    break
                parts = raw.split()
                if len(parts) >= 4:
                    try:
                        xyz = [float(x) for x in parts[1:4]]
                    except ValueError:
                        continue
                    names.append(parts[0])
                    coords.append(np.array(xyz))
            i = j
            continue
        i += 1
    if cell is None or not names:
        raise ValueError(f"Could not parse {path}")
    frac = np.stack(coords, axis=0)
    if coord_unit and coord_unit.startswith("crystal"):
        cart = frac @ cell
    else:
        cart = frac
    return cell, names, cart


def parse_structure(path: Path):
    """Try ASE first, fall back to manual. Returns (cell, names, cart, method)."""
    try:
        from ase.io import read
        atoms = read(str(path), format="espresso-in")
        cell = np.array(atoms.get_cell())
        names = list(atoms.get_chemical_symbols())
        cart = np.array(atoms.get_positions())
        return cell, names, cart, "ASE"
    except Exception:
        cell, names, cart = _manual_parse(path)
        return cell, names, cart, "manual"


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def replicate_grid(cell, names, cart, di_range, dj_range):
    """Replicate atoms along a1 (di_range) and a2 (dj_range).

    Returns names, cart, and the (di, dj) replica index for every atom so
    callers can select exactly which in-plane copies to keep/crop to.
    """
    a1, a2 = cell[0], cell[1]
    out_names, out_cart, out_idx = [], [], []
    for di in di_range:
        for dj in dj_range:
            shift = di * a1 + dj * a2
            for nm, c in zip(names, cart):
                out_names.append(nm)
                out_cart.append(c + shift)
                out_idx.append((di, dj))
    return out_names, np.array(out_cart), out_idx


METALS = {"Mo", "W"}


def find_bonds(names, cart):
    """Metal-chalcogen bonds only (no spurious metal-metal or
    chalcogen-chalcogen 'bonds' from a loose distance cutoff catching
    next-nearest-neighbor in-plane spacing)."""
    bonds = []
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            if (names[i] in METALS) == (names[j] in METALS):
                continue
            d = np.linalg.norm(cart[i] - cart[j])
            if d < 0.1:
                continue
            cut = BOND_TOL * (COV[names[i]] + COV[names[j]])
            if d <= cut:
                bonds.append((i, j))
    return bonds


# --------------------------------------------------------------------------
# VESTA-style shaded rendering primitives
# --------------------------------------------------------------------------
def _mix(color, target, frac):
    c = np.array(to_rgb(color))
    t = np.array(target)
    return tuple(np.clip(c * (1 - frac) + t * frac, 0, 1))


def sphere_rgba(base_hex, size=72, light=LIGHT):
    """Radial-gradient shaded sphere raster (RGBA), lit from `light`."""
    lin = np.linspace(-1, 1, size)
    x, y = np.meshgrid(lin, lin)
    r = np.sqrt(x**2 + y**2)
    mask = r <= 1.0

    base = np.array(to_rgb(base_hex))
    # Lambertian-ish falloff toward the rim (darker at edge)
    shade = np.clip(1.0 - 0.62 * r**1.6, 0.0, 1.0)
    # Specular highlight centred at `light`
    d_light = np.sqrt((x - light[0])**2 + (y - light[1])**2)
    highlight = np.clip(1.0 - d_light / 0.85, 0.0, 1.0) ** 3.2

    img = np.zeros((size, size, 4))
    for c in range(3):
        val = base[c] * shade + highlight * (1.0 - base[c] * 0.15)
        img[..., c] = np.clip(val, 0.0, 1.0)
    # thin dark rim for a crisp silhouette (like VESTA's outlined balls)
    rim = (r > 0.90) & mask
    img[rim, 0:3] *= 0.55
    img[..., 3] = mask.astype(float)
    return img


_SPHERE_CACHE = {}


def draw_ball(ax, xy, elem, r=None, zorder=10):
    r = RADIUS[elem] if r is None else r
    key = (elem, r)
    if key not in _SPHERE_CACHE:
        _SPHERE_CACHE[key] = sphere_rgba(COLOR[elem])
    img = _SPHERE_CACHE[key]
    ax.imshow(img, extent=(xy[0] - r, xy[0] + r, xy[1] - r, xy[1] + r),
              zorder=zorder, interpolation="bilinear")


def draw_bond(ax, p1, p2, c1, c2, lw=3.6, zorder=5):
    """Bicolor cylinder-shaded bond: split at the midpoint, each half
    colored by its nearer atom, with a rim/base/highlight stack faking a
    lit tube (thin, crisp split -- matches VESTA's default stick style)."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    mid = 0.5 * (p1 + p2)
    d = p2 - p1
    dn = np.linalg.norm(d)
    if dn < 1e-9:
        return
    perp = np.array([-d[1], d[0]]) / dn
    # perpendicular component of the light direction sets highlight offset
    off = perp * 0.045 * np.sign(np.dot(perp, LIGHT) + 1e-9)

    for (a, b, color) in [(p1, mid, c1), (mid, p2, c2)]:
        rim_c = _mix(color, (0, 0, 0), 0.55)
        mid_c = _mix(color, (1, 1, 1), 0.30)
        hi_c = _mix(color, (1, 1, 1), 0.80)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=rim_c, lw=lw,
                solid_capstyle="butt", zorder=zorder, alpha=1.0)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw * 0.72,
                solid_capstyle="butt", zorder=zorder + 0.02, alpha=1.0)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=mid_c, lw=lw * 0.42,
                solid_capstyle="butt", zorder=zorder + 0.04, alpha=1.0)
        ax.plot([a[0] + off[0], b[0] + off[0]], [a[1] + off[1], b[1] + off[1]],
                color=hi_c, lw=lw * 0.16, solid_capstyle="butt",
                zorder=zorder + 0.06, alpha=0.95)


def panel_label(ax, text):
    """Panel letter placed just above the axes box (whitespace margin),
    never overlapping the rendered structure."""
    ax.text(-0.03, 1.04, text, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="left", zorder=50)


# --------------------------------------------------------------------------
# Side-view panel
# --------------------------------------------------------------------------
def draw_side(ax, cell, names, cart, label, n_cols=3):
    """Side view showing n_cols repeats of the metal-metal spacing along a1.

    Width is measured along u_hat = a1/|a1| (not the raw x-axis) so that a
    non-orthogonal a2 replica -- used only to fake into-page depth -- never
    smears extra columns into the cropping window. depth (v, the in-plane
    direction perpendicular to a1) only ever affects z-order, never the
    plotted x-position.
    """
    a1_xy = cell[0, :2]
    u_hat = a1_xy / np.linalg.norm(a1_xy)
    v_hat = np.array([-u_hat[1], u_hat[0]])
    a1len = np.linalg.norm(a1_xy)

    half = n_cols // 2
    di_range = range(-half - 2, n_cols - half + 2)   # extra for bond continuity
    # a2 is not perpendicular to a1 in this hexagonal cell, so replicating
    # along it (dj != 0) would also shift atoms in u and silently double
    # the apparent column count. A side view is a single unit-cell-thick
    # slice: dj = 0 only.
    dj_range = range(0, 1)
    rnames, rcart, ridx = replicate_grid(cell, names, cart, di_range, dj_range)

    bonds = find_bonds(rnames, rcart)
    u = rcart[:, :2] @ u_hat
    v = rcart[:, :2] @ v_hat
    proj = np.column_stack([u, rcart[:, 2]])
    d = v - v.min()
    d = (d / (d.max() + 1e-9)) * 3.0

    # Keep = atoms whose true in-plane u (not replica index) lands in window
    u0 = (cart[:, :2] @ u_hat).mean()
    u_lo = u0 - 0.5 * n_cols * a1len
    u_hi = u0 + 0.5 * n_cols * a1len
    keep = (u >= u_lo - 1e-6) & (u <= u_hi + 1e-6)

    for (i, j) in bonds:
        if not (keep[i] or keep[j]):
            continue
        zc = 0.5 * (d[i] + d[j])
        draw_bond(ax, proj[i], proj[j], COLOR[rnames[i]], COLOR[rnames[j]],
                  lw=3.4, zorder=5 + zc)

    order = np.argsort(d)
    for idx in order:
        if not keep[idx]:
            continue
        draw_ball(ax, proj[idx], rnames[idx], zorder=10 + d[idx])

    kept_xy = proj[keep]
    kept_r = np.array([RADIUS[n] for n, k in zip(rnames, keep) if k])
    pad = 0.35
    x_lo = (kept_xy[:, 0] - kept_r).min() - pad
    x_hi = (kept_xy[:, 0] + kept_r).max() + pad
    z_lo = (kept_xy[:, 1] - kept_r).min() - pad
    z_hi = (kept_xy[:, 1] + kept_r).max() + pad
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(z_lo, z_hi)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, label)


# --------------------------------------------------------------------------
# Top-view panel
# --------------------------------------------------------------------------
def draw_top(ax, cell, names, cart, label, n_cells=3, scalebar=False):
    a1, a2 = cell[0, :2], cell[1, :2]
    half = n_cells // 2
    di_range = range(-half - 1, n_cells - half + 1)
    rnames, rcart, ridx = replicate_grid(cell, names, cart, di_range, di_range)
    proj = rcart[:, :2]
    zdepth = rcart[:, 2]

    keep_i = set(range(-half, n_cells - half))
    keep = np.array([(di in keep_i) and (dj in keep_i) for (di, dj) in ridx])

    bonds = find_bonds(rnames, np.column_stack([proj, zdepth]))
    d = zdepth - zdepth.min()
    d = (d / (d.max() + 1e-9)) * 3.0

    for (i, j) in bonds:
        if not (keep[i] or keep[j]):
            continue
        zc = 0.5 * (d[i] + d[j])
        draw_bond(ax, proj[i], proj[j], COLOR[rnames[i]], COLOR[rnames[j]],
                  lw=2.6, zorder=5 + zc)

    order = np.argsort(d)
    for idx in order:
        if not keep[idx]:
            continue
        draw_ball(ax, proj[idx], rnames[idx], r=RADIUS[rnames[idx]] * 0.92,
                  zorder=10 + d[idx])

    # Unit-cell parallelogram outline (the central cell)
    corners = np.array([[0, 0], a1, a1 + a2, a2, [0, 0]])
    ax.plot(corners[:, 0], corners[:, 1], color="0.35", lw=0.9,
            ls=(0, (4, 3)), zorder=40)

    kept_xy = proj[keep]
    kept_r = np.array([RADIUS[n] * 0.92 for n, k in zip(rnames, keep) if k])
    pad = 0.45
    x_lo = (kept_xy[:, 0] - kept_r).min() - pad
    x_hi = (kept_xy[:, 0] + kept_r).max() + pad
    y_lo = (kept_xy[:, 1] - kept_r).min() - pad
    y_hi = (kept_xy[:, 1] + kept_r).max() + pad
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, label)

    if scalebar:
        x_right = x_hi - 0.5
        y0 = y_lo + 0.5
        x0 = x_right - 5.0
        ax.plot([x0, x_right], [y0, y0], color="k", lw=2.6,
                solid_capstyle="butt", zorder=41)
        ax.text(0.5 * (x0 + x_right), y0 - 0.35, r"5 $\mathrm{\AA}$",
                ha="center", va="top", fontsize=9, zorder=41)


# --------------------------------------------------------------------------
# Panel (g): chalcogen interface schematic
# --------------------------------------------------------------------------
def draw_interface_schematic(ax):
    """Four AA-stacking chalcogen interface types: S/S, S/Se, Se/S, Se/Se.

    Naming convention (matches the QE directory layout, e.g. AA/S_Se):
    first label = MoSSe (bottom layer) interface-facing chalcogen,
    second label = WSSe (top layer) interface-facing chalcogen.
    Each column draws BOTH full trilayers (outer chalcogen - metal -
    interface chalcogen) in a zig-zag so it reads as two X-M-Y slabs
    bracketing a gap, not a single ambiguous vertical chain.
    """
    interfaces = [
        ("S/S",   "S",  "S"),
        ("S/Se",  "S",  "Se"),
        ("Se/S",  "Se", "S"),
        ("Se/Se", "Se", "Se"),
    ]
    n = len(interfaces)
    OTHER = {"S": "Se", "Se": "S"}  # a Janus layer's outer face is the
                                     # complementary chalcogen to its
                                     # interface face (single monolayer,
                                     # flipped -- never the same species
                                     # on both faces)

    col_pitch = 3.2
    zag = 0.55  # horizontal zig-zag offset for chalcogen atoms
    # Mirror-symmetric trilayer geometry about the interface gap so WSSe
    # and MoSSe bonds are the same length (equally visible) on both sides.
    gap_half = 1.0
    bond_dy = 1.4
    # Top layer = WSSe: outer S/Se (top) - W - interface chalcogen (facing down)
    y_top_inter = gap_half
    y_w = y_top_inter + bond_dy
    y_top_outer = y_w + bond_dy
    # gap
    y_bot_inter = -gap_half
    y_mo = y_bot_inter - bond_dy
    y_bot_outer = y_mo - bond_dy

    rscale = 1.0

    for k, (name, mo_chal, w_chal) in enumerate(interfaces):
        x0 = k * col_pitch
        w_out_chal = OTHER[w_chal]
        mo_out_chal = OTHER[mo_chal]

        # --- WSSe (top) trilayer: outer(+zag) - W - interface(-zag) ---
        p_w = (x0, y_w)
        p_top_out = (x0 + zag, y_top_outer)
        p_top_in = (x0 - zag, y_top_inter)
        draw_bond(ax, p_w, p_top_out, COLOR["W"], COLOR[w_out_chal], lw=2.4, zorder=5)
        draw_bond(ax, p_w, p_top_in, COLOR["W"], COLOR[w_chal], lw=2.4, zorder=5)

        # --- MoSSe (bottom) trilayer: interface(+zag) - Mo - outer(-zag) ---
        p_mo = (x0, y_mo)
        p_bot_in = (x0 + zag, y_bot_inter)
        p_bot_out = (x0 - zag, y_bot_outer)
        draw_bond(ax, p_mo, p_bot_in, COLOR["Mo"], COLOR[mo_chal], lw=2.4, zorder=5)
        draw_bond(ax, p_mo, p_bot_out, COLOR["Mo"], COLOR[mo_out_chal], lw=2.4, zorder=5)

        # interface gap (dashed guide, not a bond)
        ax.plot([x0 - zag, x0 + zag], [y_top_inter, y_bot_inter],
                color="0.55", lw=1.0, ls=(0, (2, 2)), zorder=4)

        draw_ball(ax, p_top_out, w_out_chal, r=RADIUS[w_out_chal] * rscale, zorder=11)
        draw_ball(ax, p_w, "W", r=RADIUS["W"] * rscale, zorder=11)
        draw_ball(ax, p_top_in, w_chal, r=RADIUS[w_chal] * rscale, zorder=11)
        draw_ball(ax, p_bot_in, mo_chal, r=RADIUS[mo_chal] * rscale, zorder=11)
        draw_ball(ax, p_mo, "Mo", r=RADIUS["Mo"] * rscale, zorder=11)
        draw_ball(ax, p_bot_out, mo_out_chal, r=RADIUS[mo_out_chal] * rscale, zorder=11)

        ax.text(x0, y_bot_outer - 1.05, name, ha="center", va="top", fontsize=10)

    # Layer labels at the left edge
    x_lab = -0.5 * col_pitch - 0.55
    ax.text(x_lab, 0.5 * (y_top_outer + y_top_inter), "WSSe",
            ha="center", va="center", fontsize=8.5, color="0.2", rotation=90)
    ax.text(x_lab, 0.5 * (y_bot_outer + y_bot_inter), "MoSSe",
            ha="center", va="center", fontsize=8.5, color="0.2", rotation=90)
    # "interface" bracket annotation on the right
    x_br = (n - 1) * col_pitch + 0.62 * col_pitch
    ax.annotate("", xy=(x_br, y_top_inter), xytext=(x_br, y_bot_inter),
                arrowprops=dict(arrowstyle="<->", color="0.4", lw=1.0))
    ax.text(x_br + 0.20, 0.5 * (y_top_inter + y_bot_inter), "interface",
            ha="left", va="center", fontsize=8, color="0.3", rotation=90)

    ax.set_xlim(x_lab - 0.7, x_br + 1.5)
    ax.set_ylim(y_bot_outer - 1.9, y_top_outer + RADIUS["W"] + 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    panel_label(ax, "(g)")


# --------------------------------------------------------------------------
# Build the figure
# --------------------------------------------------------------------------
def main():
    method_used = set()
    structures = []
    for name, path in REGISTRIES:
        cell, names, cart, method = parse_structure(path)
        method_used.add(method)
        structures.append((name, cell, names, cart))

    fig = plt.figure(figsize=(7.2, 9.6))
    gs = fig.add_gridspec(
        nrows=4, ncols=2,
        height_ratios=[1.0, 1.0, 1.0, 0.66],
        width_ratios=[1.0, 1.0],
        hspace=0.30, wspace=0.10,
        left=0.04, right=0.97, top=0.94, bottom=0.045,
    )

    side_labels = ["(a)", "(b)", "(c)"]
    top_labels = ["(d)", "(e)", "(f)"]

    for row, (name, cell, names, cart) in enumerate(structures):
        ax_side = fig.add_subplot(gs[row, 0])
        ax_top = fig.add_subplot(gs[row, 1])
        draw_side(ax_side, cell, names, cart, side_labels[row], n_cols=3)
        draw_top(ax_top, cell, names, cart, top_labels[row], n_cells=3,
                 scalebar=(row == 0))
        # registry name centred above the row pair (left panel), clear of
        # the panel-letter margin (placed even higher, y=1.12).
        ax_side.text(0.5, 1.12, name, transform=ax_side.transAxes,
                     ha="center", va="bottom", fontsize=10.5)

    # Column captions (top once)
    fig.axes[0].set_title("Side view", fontsize=10, pad=30)
    fig.axes[1].set_title("Top view", fontsize=10, pad=30)

    # Panel (g) spanning both columns
    ax_g = fig.add_subplot(gs[3, :])
    draw_interface_schematic(ax_g)

    # Shared element legend (top of figure, horizontal)
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=9,
               markerfacecolor=COLOR[e], markeredgecolor="k", label=e)
        for e in ELEMS
    ]
    fig.legend(handles=legend_handles, loc="upper center",
               ncol=4, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.6,
               handletextpad=0.3)

    png = OUT_DIR / "fig1_structures.png"
    pdf = OUT_DIR / "fig1_structures.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("method:", ",".join(sorted(method_used)))
    print("wrote:", png)
    print("wrote:", pdf)


if __name__ == "__main__":
    main()
