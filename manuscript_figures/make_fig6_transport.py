#!/usr/bin/env python3
# Figure 6 — Room-temperature valley-Hall transport (3-panel, npj style).
#   (a) tau_iv(T) from EPW band-28 linewidths (REAL data) + Kim et al. datum.
#   (b) sigma^v_xy(E_F) = [C(K)-C(K')] e^2/h from the AA Berry/Chern npz (REAL data).
#   (c) device schematic (matplotlib illustration, no external data).
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle

# ----------------------------------------------------------------------------
# paths
QE = "/Users/jongmin/Workspace/Valleytronics/QuantumEspresso/Janus_TMDC_4stacks"
LW_DIR = os.path.join(QE, "AA/Se_Se/epw/run_iv")
NPZ    = os.path.join(QE, "AA/Se_Se/berry/soc/berry_wb_results_AA_NK120.npz")
OUTDIR = "/Users/jongmin/Workspace/Valleytronics/manuscript/figures"
OUT_PNG = os.path.join(OUTDIR, "fig6_transport.png")
OUT_PDF = os.path.join(OUTDIR, "fig6_transport.pdf")

# ----------------------------------------------------------------------------
# npj-ish style: serif ~10-11 pt, white bg, no title
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})
C_K  = "#1f4fd1"   # blue  = K valley
C_KP = "#d12020"   # red   = K' valley
HBAR = 0.6582119   # meV*ps

# ----------------------------------------------------------------------------
# PANEL (a) data: REAL EPW band-28 Im(Sigma) read from linewidth.elself.*K files
def read_imsigma(T):
    f = os.path.join(LW_DIR, "linewidth.elself.%0.3fK" % T)
    val = None
    with open(f) as fh:
        for line in fh:
            if line.lstrip().startswith("#"):
                continue
            c = line.split()
            if len(c) >= 4 and int(c[1]) == 28:   # band 28 = K-VBM hole carrier
                val = float(c[3].replace("E", "e"))
    return val

Ta = np.array([25, 50, 100, 150, 200, 250, 300, 350, 400.0])
Im = np.array([read_imsigma(t) for t in Ta])     # meV
tau = HBAR / (2.0 * Im) / 1e3                     # ns   (tau = hbar/2ImSigma)
# grid-converged room-temperature value (g120/g150 patch)
tau_rt = (1.511 + 1.505) / 2.0                    # ~1.5 ns @300 K

# single zone-corner-phonon absorption fit (anchored at 300 K), hbar*omega = 14.8 meV
kB = 0.0861733
w  = 14.8
A  = Im[6] / (1.0 / (np.exp(w / (kB * 300)) - 1))
Tg = np.linspace(40, 400, 500)
tau_fit = HBAR / (2.0 * A / (np.exp(w / (kB * Tg)) - 1)) / 1e3

# ----------------------------------------------------------------------------
# PANEL (b) data: REAL Berry/Chern -> sigma^v_xy(E_F) (same recipe as sigma_vxy_EF.py)
RMAX = 0.20
d = np.load(NPZ)
Om = d["Omega_z"]; E = d["E_kn"]; NK = int(d["NK"]); rcp = d["recip_lattice"]
EF0 = float(d["E_FERMI"])
VBM = float(E[E <= EF0 + 1e-6].max())
kx = np.arange(NK) / NK; ky = np.arange(NK) / NK
KX, KY = np.meshgrid(kx, ky, indexing="ij")
def hexr(a, b, x0, y0):
    dx = (a - x0 + 0.5) % 1.0 - 0.5; dy = (b - y0 + 0.5) % 1.0 - 0.5
    return np.sqrt(dx * dx + dy * dy)
mK  = hexr(KX, KY, 1/3, 1/3) < RMAX          # QE hex: K=(1/3,1/3)
mKp = hexr(KX, KY, 2/3, 2/3) < RMAX          #         K'=(2/3,2/3)
BZ = abs(rcp[0, 0] * rcp[1, 1] - rcp[0, 1] * rcp[1, 0]); dk = BZ / (NK * NK)
dEF = np.arange(-0.575, 0.00001, 0.025)      # clean physical window (K-valley manifold)
svxy = []
for de in dEF:
    EF = VBM + de
    Om_occ = np.where(E - EF < 0, Om, 0).sum(-1)
    cK  = Om_occ[mK].sum()  * dk / (2 * np.pi)
    cKp = Om_occ[mKp].sum() * dk / (2 * np.pi)
    svxy.append(cK - cKp)
svxy = np.array(svxy)

# =============================================================================
fig = plt.figure(figsize=(13.2, 4.05))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.12],
                      left=0.055, right=0.985, bottom=0.145, top=0.90, wspace=0.30)
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[0, 2])

def panel_label(ax, s, dx=-0.155, dy=1.045):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left")

# ---------------------- (a) tau_iv(T) ---------------------------------------
m = Ta >= 50
axa.semilogy(Tg, tau_fit, "-", color=C_K, lw=1.6, zorder=2,
             label=r"single zone-corner phonon, $\hbar\omega$=14.8 meV")
axa.semilogy(Ta[m], tau[m], "o", ms=6.5, color=C_K, mec="white", mew=0.6,
             zorder=4, label="this work (EPW, band 28)")
axa.semilogy(Ta[~m], tau[~m], "o", ms=6.5, mfc="white", mec=C_K, mew=1.3,
             zorder=4, label="25 K (noise-floor)")
axa.semilogy([300], [tau_rt], "s", ms=9, color="#e08a00", mec="black", mew=0.6,
             zorder=5, label="RT grid-converged (g120/g150)")
# Kim et al. cryogenic resident-hole datum ~10 ns @ 77 K (Sci. Adv. 3,
# e1700518, 2017, Fig. 4e). Error bar digitized directly from that figure
# (pixel-calibrated against the 100/10/1/0.1/0.01 ns gridlines): the 77 K
# point's whisker spans ~7-14 ns, not the -4/+12 ns previously used here
# (unsourced; overstated the upper bound by >60%).
axa.errorbar([77], [10], yerr=[[3], [4]], fmt="D", ms=7.5, color=C_KP,
             mec="black", mew=0.5, capsize=3, elinewidth=1.0, zorder=6,
             label=r"Kim $et\ al.$, 77 K (resident hole)")
axa.axvline(300, color="0.55", ls=":", lw=1.0, zorder=1)
axa.annotate(r"300 K: $\tau_{iv}\!\approx\!1.5$ ns",
             xy=(284, tau_rt * 0.94), xytext=(150, 0.55),
             arrowprops=dict(arrowstyle="->", color="#e08a00", lw=1.0),
             fontsize=8, color="#a06000")
axa.set_xlabel("Temperature (K)")
axa.set_ylabel(r"$\tau_{iv}$  (ns)")
axa.set_xlim(0, 412)
axa.set_ylim(0.4, 3000)
axa.legend(loc="upper right", framealpha=0.95, handlelength=1.6, borderpad=0.4)
axa.tick_params(direction="in", top=True, right=True, which="both")
panel_label(axa, "(a)")

# ---------------------- (b) sigma^v_xy(E_F) ---------------------------------
axb.plot(dEF, svxy, "-", color=C_K, lw=2.0, zorder=2)
axb.scatter(dEF, svxy, s=22, color=C_K, edgecolor="white", linewidth=0.5, zorder=3)
axb.axhline(1.4793, color=C_KP, ls="--", lw=1.1, zorder=1)
axb.text(-0.555, 1.51, r"$\Delta C = 1.48$  (AA)", color=C_KP, fontsize=8.5, va="bottom")
axb.scatter([0.0], [svxy[-1]], s=70, color=C_KP, edgecolor="black",
            linewidth=0.6, zorder=4)
axb.annotate(r"VBM", xy=(-0.010, svxy[-1] - 0.045), xytext=(-0.13, 1.18),
             arrowprops=dict(arrowstyle="->", color="0.3", lw=0.9), fontsize=8.5)
axb.text(-0.48, 0.45, "hole-doped\n(gate)", fontsize=7.8, color="0.35", va="center")
axb.annotate("", xy=(-0.05, 0.55), xytext=(-0.45, 0.55),
             arrowprops=dict(arrowstyle="->", color="0.45", lw=1.2))
axb.text(-0.25, 0.62, "increasing $E_F$ (less hole doping)",
         fontsize=7.4, color="0.45", ha="center")
axb.set_xlabel(r"$E_F - E_{\mathrm{VBM}}$  (eV)")
axb.set_ylabel(r"$\sigma^{v}_{xy}=[C(K)-C(K')]$   ($e^2/h$)")
axb.set_xlim(-0.60, 0.04)
axb.set_ylim(0.30, 1.62)
axb.tick_params(direction="in", top=True, right=True, which="both")
panel_label(axb, "(b)")

# ---------------------- (c) device schematic --------------------------------
axc.set_xlim(0, 10); axc.set_ylim(-0.2, 10.2); axc.set_aspect("equal")
axc.axis("off")
panel_label(axc, "(c)", dx=-0.02, dy=1.045)

# bilayer 2D channel
ch_x, ch_y, ch_w, ch_h = 1.6, 3.0, 6.8, 3.4
chan = FancyBboxPatch((ch_x, ch_y), ch_w, ch_h,
                      boxstyle="round,pad=0.02,rounding_size=0.15",
                      linewidth=1.4, edgecolor="#444444", facecolor="#eef1f7", zorder=2)
axc.add_patch(chan)
axc.text(ch_x + ch_w / 2, ch_y + ch_h + 0.92, "Janus TMDC bilayer (AA)",
         ha="center", fontsize=8.5, color="#333333")

# source / drain electrodes (left/right)
for ex in (ch_x - 0.55, ch_x + ch_w + 0.05):
    axc.add_patch(Rectangle((ex, ch_y - 0.15), 0.5, ch_h + 0.3,
                  facecolor="#c9a227", edgecolor="black", lw=0.8, zorder=3))
axc.text(ch_x - 0.30, ch_y - 0.55, "S", ha="center", fontsize=9, fontweight="bold")
axc.text(ch_x + ch_w + 0.30, ch_y - 0.55, "D", ha="center", fontsize=9, fontweight="bold")

# in-plane electric field E along the channel (left->right)
axc.add_patch(FancyArrowPatch((ch_x + 0.4, ch_y + ch_h / 2),
                              (ch_x + ch_w - 0.4, ch_y + ch_h / 2),
                              arrowstyle="-|>", mutation_scale=15,
                              color="#2e7d32", lw=2.0, zorder=4))
axc.text(ch_x + 1.0, ch_y + ch_h / 2 + 0.30, r"$E$",
         ha="center", fontsize=9.5, color="#1b5e20", fontweight="bold")

# sigma+ optical WRITE at left end (creates K-valley holes)
axc.add_patch(FancyArrowPatch((ch_x + 0.2, ch_y + ch_h + 1.7),
                              (ch_x + 0.9, ch_y + ch_h + 0.25),
                              arrowstyle="-|>", mutation_scale=14,
                              color="#7b1fa2", lw=2.0, zorder=5))
axc.text(ch_x - 0.55, ch_y + ch_h + 1.85, r"$\sigma^{+}$ write",
         fontsize=9, color="#6a1b9a", fontweight="bold")

# valley-Hall deflection: K (blue) up-edge, K' (red) down-edge
top_e = ch_y + ch_h - 0.45
bot_e = ch_y + 0.45
for i, xx in enumerate(np.linspace(ch_x + 1.6, ch_x + ch_w - 0.8, 3)):
    # K holes -> top edge (blue)
    axc.add_patch(Circle((xx, ch_y + ch_h / 2 + 0.15), 0.16,
                  facecolor=C_K, edgecolor="white", lw=0.5, zorder=6))
    axc.add_patch(FancyArrowPatch((xx, ch_y + ch_h / 2 + 0.32),
                                  (xx + 0.45, top_e),
                                  arrowstyle="-|>", mutation_scale=9,
                                  color=C_K, lw=1.4, zorder=6))
    # K' holes -> bottom edge (red)
    axc.add_patch(Circle((xx, ch_y + ch_h / 2 - 0.15), 0.16,
                  facecolor=C_KP, edgecolor="white", lw=0.5, zorder=6))
    axc.add_patch(FancyArrowPatch((xx, ch_y + ch_h / 2 - 0.32),
                                  (xx + 0.45, bot_e),
                                  arrowstyle="-|>", mutation_scale=9,
                                  color=C_KP, lw=1.4, zorder=6))
axc.text(ch_x + 1.4, top_e + 0.03, r"$K$ (blue)", color=C_K,
         fontsize=8, ha="left", va="bottom", fontweight="bold")
axc.text(ch_x + 1.4, bot_e - 0.09, r"$K'$ (red)", color=C_KP,
         fontsize=8, ha="left", va="top", fontweight="bold")

# transverse Hall-voltage read electrodes (top/bottom) + V_H
axc.add_patch(Rectangle((ch_x + ch_w / 2 - 0.6, ch_y + ch_h + 0.02), 1.2, 0.32,
              facecolor="#9e9e9e", edgecolor="black", lw=0.7, zorder=3))
axc.add_patch(Rectangle((ch_x + ch_w / 2 - 0.6, ch_y - 0.34), 1.2, 0.32,
              facecolor="#9e9e9e", edgecolor="black", lw=0.7, zorder=3))
axc.add_patch(FancyArrowPatch((ch_x + ch_w / 2 + 1.05, ch_y + ch_h + 0.18),
                              (ch_x + ch_w / 2 + 1.05, ch_y - 0.18),
                              arrowstyle="<|-|>", mutation_scale=10,
                              color="black", lw=1.2, zorder=5))
axc.text(ch_x + ch_w / 2 + 1.35, ch_y + ch_h / 2 + 0.55, r"$V_H$",
         fontsize=10, va="center", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
axc.text(ch_x + ch_w / 2, ch_y + ch_h + 0.62, "electrical / optical read",
         ha="center", fontsize=7.6, color="#444444")

# AA <-> AA' structural on/off switch inset
sw_x, sw_y = 0.45, 0.35
axc.add_patch(FancyBboxPatch((sw_x, sw_y), 9.1, 1.7,
              boxstyle="round,pad=0.05,rounding_size=0.1",
              linewidth=1.0, edgecolor="#888888", facecolor="#fbfbf4", zorder=1))
axc.text(sw_x + 0.25, sw_y + 1.30, "structural switch", fontsize=8,
         fontweight="bold", color="#333333", va="center")
# ON (AA): big DeltaC
axc.text(sw_x + 0.12, sw_y + 0.55, r"AA: $\Delta C=1.48$  (ON)", fontsize=8.2,
         color="#1b5e20", va="center")
# OFF (AA'): small DeltaC
axc.text(sw_x + 4.9, sw_y + 0.55, r"AA$'$: $\Delta C=0.45$  (OFF)", fontsize=8.2,
         color="#b71c1c", va="center")
axc.add_patch(FancyArrowPatch((sw_x + 4.05, sw_y + 0.55), (sw_x + 4.88, sw_y + 0.55),
              arrowstyle="<|-|>", mutation_scale=6, color="#555555", lw=1.3, zorder=2))

# =============================================================================
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight")
print("saved:", OUT_PNG)
print("saved:", OUT_PDF)
print("(a) tau_iv: 25K=%.0f ns, 300K=%.2f ns, 400K=%.2f ns  | Kim datum 10 ns @77K"
      % (tau[0], tau_rt, tau[-1]))
print("(b) sigma^v_xy: %.2f -> %.2f e^2/h over E_F = %.3f..0.0 eV  (DeltaC@VBM=%.3f)"
      % (svxy[0], svxy[-1], dEF[0], svxy[-1]))
