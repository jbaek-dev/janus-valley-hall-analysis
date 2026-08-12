#!/usr/bin/env python3
# Gate-tunable valley-Hall conductivity sigma^v_xy(E_F) for AA Se_Se.
# Data = output of sigma_vxy_EF.py on berry_wb_results_AA_NK120.npz (numpy, no HPC).
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

dEF = np.array([-0.50,-0.475,-0.45,-0.425,-0.40,-0.375,-0.35,-0.325,-0.30,-0.275,
                -0.25,-0.225,-0.20,-0.175,-0.15,-0.125,-0.10,-0.075,-0.05,-0.025,
                 0.0, 0.025, 0.05, 0.075, 0.10])
sxy = np.array([0.717,0.798,0.880,0.961,1.014,1.067,1.121,1.169,1.190,1.212,
                1.235,1.255,1.276,1.299,1.324,1.347,1.369,1.396,1.420,1.447,
                1.479,1.479,1.479,1.478,1.478])

fig, ax = plt.subplots(figsize=(6.2,4.7))
ax.axvspan(-0.5, 0.0, color='C0', alpha=0.06)                      # hole-doping (gate) window
ax.plot(dEF, sxy, '-o', color='C0', ms=4, lw=1.7, label=r'$\sigma^v_{xy}(E_F)$  (AA, Berry/Wannier)')
ax.axhline(0.45, ls='--', color='0.5', lw=1.2)
ax.text(-0.49, 0.49, "AA' level (registry OFF) = 0.45", fontsize=8, color='0.4')
ax.plot([0.0], [1.479], 's', ms=9, color='C3')
ax.annotate(r'$\sigma^v_{xy}(\mathrm{VBM})=1.48$', xy=(0.0,1.479), xytext=(-0.235,1.39),
            arrowprops=dict(arrowstyle='->', color='C3'), color='C3', fontsize=9)
ax.set_xlabel(r'$E_F - E_{\mathrm{VBM}}$  (eV)    ($\leftarrow$ more hole doping / gate)')
ax.set_ylabel(r'valley-Hall conductivity  $\sigma^v_{xy}$  ($e^2/h$)')
ax.set_title('Gate-tunable valley-Hall conductivity (AA Se-Se)')
ax.set_xlim(-0.52, 0.12); ax.set_ylim(0.3, 1.6)
ax.text(0.03, 0.06, r'gate-tunable 0.72 $\to$ 1.48 $e^2/h$', transform=ax.transAxes, fontsize=9)
ax.legend(fontsize=8, loc='lower right')
fig.tight_layout()
out = "/lus/eagle/projects/Janus_TMDC_GPU/jbaek27/Janus_TMDC/qe/AA/Se_Se/berry/soc/gate_transfer_curve.png"
fig.savefig(out, dpi=180); print("saved:", out)
