# janus-valley-hall-analysis

Analysis and plotting scripts supporting: Baek, J. and Shi, L., "First-principles design of a
room-temperature hole valley-Hall transport channel in a Janus MoSSe/WSSe bilayer" (submitted to
npj Computational Materials).

Raw Quantum ESPRESSO / Wannier90 / WannierBerri / EPW input and output data, plus the
band-effective-mass fitting script (`mstar_fit.py`), are deposited separately on Zenodo:
https://doi.org/10.5281/zenodo.21894893 (CC0).

## Layout

Mirrors the calculation tree: `<registry>/<interface>/<calc-stage>/...`. `manuscript_figures/`
holds the scripts that generate the manuscript's main-text and supplementary figures directly.
Scripts are grouped by what they analyze: Berry curvature and valley Chern integrals (`berry/`),
projected DOS and spin-valley purity (`pdos/`), spin texture (`szproj/`), intervalley lifetime and
temperature dependence (`epw/run_iv/`), phonon convergence checks (`epw/phonon/`), and structure
visualization (top-level `visualize_*.py`).

## License

CC0 1.0 Universal.
