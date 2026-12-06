# SHIELD Multi-Scale Heliospheric Simulator

[![DOI](https://zenodo.org/badge/DOI/<ZENODO_DOI>.svg)](https://doi.org/<ZENODO_DOI>)

Modular synthetic generator for multi-point inner-heliosphere solar wind time series. The framework couples analytical representations of large-scale heliospheric structures with stationary multifractal turbulence confined to the inertial range ($\tau \le T_{\mathrm{break}}$) and radial advective inter-node correlation.

Interactive web interface (no installation required):
[https://shield-multi-scale-model.streamlit.app/](https://shield-multi-scale-model.streamlit.app/)

## Model components

- **Background solar wind:** stationary Parker spiral geometry, radial ideal-MHD expansion laws, and bimodal slow/fast stream mixing.
- **Turbulent cascade:** stationary continuous log-normal multiplicative cascade (Bacry-Muzy / Lübke et al., 2024) or inertial-range-confined random-shifted binomial cascade, with analytical scaling exponents $\zeta_q$, WKB radial evolution for transverse Alfvénic modes ($\delta b_\perp \propto r^{-3/2}$, $\delta v_\perp \propto r^{-1/2}$), transverse Alfvénic coupling in Alfvén units, and multiplicative log-normal positive thermodynamics for proton density $n$ and temperature $T$.
- **Inter-node correlation:** radial advective spatial correlation matrix $C_{ij} = \exp(-\Delta s_{\perp,ij}/\lambda_\perp - |\Delta t_{\mathrm{adv},ij}|/\tau_c)$ applied via Cholesky mixing of the underlying Gaussian drivers.
- **Macroscopic transients:** localized Corotating Interaction Region (CIR) compression, total-pressure-balanced Heliospheric Current and Plasma Sheet (HCS/HPS) crossings with polarity-consistent cross-helicity reversal, and 3D self-similar expanding Lundquist Coronal Mass Ejections (CMEs) with curved bow-shock fronts propagated via the Drag-Based Model (DBM).

## Repository contents

- `app.py`: computational engine (`run_simulation`, `default_config`, `theoretical_zeta_q`) and Streamlit web interface.
- `reproduce_figures.py`: verification benchmark suite and script reproducing all figures of the accompanying manuscript.
- `requirements.txt`: Python package dependencies.

## Quick start

```bash
git clone [https://github.com/](https://github.com/)<GITHUB_USER>/<REPO_NAME>.git
cd <REPO_NAME>
pip install -r requirements.txt
