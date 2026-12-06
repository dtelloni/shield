# SHIELD Multi-Scale Heliospheric Simulator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24899569.svg)](https://doi.org/10.5281/zenodo.24899569)

Modular synthetic generator for multi-point inner-heliosphere solar wind time series. The framework couples analytical representations of large-scale heliospheric structures with stationary multifractal turbulence confined to the inertial range ($\tau \le T_{\mathrm{break}}$) and radial advective inter-node correlation.

Interactive web interface (no installation required):
[https://shield-multi-scale-model.streamlit.app/](https://shield-multi-scale-model.streamlit.app/)

## Model components

- **Background solar wind:** stationary Parker spiral geometry, radial ideal-MHD expansion laws, and bimodal slow/fast stream mixing.
- **Turbulent cascade:** stationary continuous log-normal multiplicative cascade (Bacry-Muzy / Lübke et al., 2024) or inertial-range-confined random-shifted binomial cascade, with analytical scaling exponents $\zeta_q$, WKB radial evolution for transverse Alfvénic modes ($\delta b_\perp \propto r^{-3/2}$, $\delta v_\perp \propto r^{-1/2}$), transverse Alfvénic coupling in Alfvén units, and multiplicative log-normal positive thermodynamics for proton density $n$ and temperature $T$.
- **Inter-node correlation:** radial advective spatial correlation matrix $C_{ij} = \exp(-\Delta s_{\perp,ij}/\lambda_\perp - \vert{}\Delta t_{\mathrm{adv},ij}\vert{}/\tau_c)$ applied via Cholesky mixing of the underlying Gaussian drivers.
- **Macroscopic transients:** localized Corotating Interaction Region (CIR) compression, total-pressure-balanced Heliospheric Current and Plasma Sheet (HCS/HPS) crossings with polarity-consistent cross-helicity reversal, and 3D self-similar expanding Lundquist Coronal Mass Ejections (CMEs) with curved bow-shock fronts propagated via the Drag-Based Model (DBM).

## Repository contents

- `app.py`: computational engine (`run_simulation`, `default_config`, `theoretical_zeta_q`) and Streamlit web interface.
- `reproduce_figures.py`: verification benchmark suite and script reproducing all figures of the accompanying manuscript.
- `requirements.txt`: Python package dependencies.

## Quick start

```bash
git clone [https://github.com/](https://github.com/)dtelloni/shield.git
cd shield
pip install -r requirements.txt
```

Launch the interactive simulator locally:

```bash
streamlit run app.py
```

Run the numerical verification benchmarks and regenerate all manuscript figures in `./figures/`:

```bash
python reproduce_figures.py
```

## Citation

If you use this software, please cite the accompanying paper and the Zenodo archive:

- D. Telloni, S. Guastavino, M. Piana, *A Modular Multiscale Synthetic Framework for Multi-Point Modeling of the Inner Heliosphere*, Communications in Nonlinear Science and Numerical Simulation (submitted).
- Software archive: `https://doi.org/10.5281/zenodo.24899569`

## License

Released under the MIT License. See `LICENSE` for details.
