import io
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import scipy.special as sp
from scipy.optimize import fsolve

# ==============================================================================
# == 0. PHYSICAL CONSTANTS & FALLBACK CONSTELLATION (Table 1 of the Paper)   ==
# ==============================================================================

MU_0 = 4.0 * np.pi * 1e-7                  # Vacuum permeability [H m^-1]
K_B = 1.380649e-23                         # Boltzmann constant [J K^-1]
M_P = 1.67262192369e-27                    # Proton mass [kg]
AU_TO_KM = 1.495978707e8                   # Astronomical unit [km]
OMEGA_SUN_SYN = 2.665e-6                   # Synodic solar rotation rate [rad s^-1] (~27.28 d)

# Exact conversion: B [nT] / sqrt(n [cm^-3]) -> v_A [km s^-1] (~21.812)
ALFVEN_CONV = 1e-12 / np.sqrt(MU_0 * M_P * 1e6)

# Exact proton plasma beta factor: beta_p = BETA_CONV * n [cm^-3] * T [K] / B [nT]^2 (~3.4699e-5)
BETA_CONV = (2.0 * MU_0 * K_B * 1e6) / 1e-18

# Default 9-probe SHIELD constellation (Table 1) if orbit file is unavailable
DEFAULT_SHIELD_R_AU = [1.12, 1.10, 1.03, 0.93, 0.85, 0.85, 0.93, 1.03, 1.10]
DEFAULT_SHIELD_LON_DEG = [0.00, 350.82, 344.62, 344.71, 353.34, 6.66, 15.29, 15.38, 9.18]


# ==============================================================================
# == 1. MATHEMATICAL & TURBULENCE CORE ENGINE                                 ==
# ==============================================================================

def theoretical_zeta_q(q_values, cascade_model, param):
    """
    Exact analytical structure-function scaling exponents zeta_q in the f^-5/3
    inertial range (H = 1/3) for the implemented multiplicative cascade models:
      - 'lognormal': Continuous Bacry-Muzy / Lubke et al. (2024) cascade
            zeta_q = q/3 - (lambda^2 / 2) * q * (q - 2)
      - 'p_model_confined': Variance-modulated binomial cascade (dx = eta * sqrt(mu))
            zeta_q = q/3 - log2( 0.5 * ((2*p)^(q/2) + (2*(1-p))^(q/2)) )
    Note that zeta_2 = 2/3 identically in both models, ensuring exact f^-5/3 PSD.
    """
    q = np.asarray(q_values, dtype=float)
    if cascade_model == "lognormal":
        lam2 = float(param)
        return (q / 3.0) - 0.5 * lam2 * q * (q - 2.0)
    else:
        p = float(param)
        term = 0.5 * ((2.0 * p) ** (0.5 * q) + (2.0 * (1.0 - p)) ** (0.5 * q))
        return (q / 3.0) - np.log2(term)


def compute_spatial_correlation_matrix(
    r_au, lon_deg, lat_deg, v_avg_kms, omega_sun, lambda_perp_au, tau_c_hours, enable_corr=True
):
    """
    Builds the symmetric positive-definite inter-node spatial correlation matrix:
        C_ij = exp( -Delta_s_perp_ij / lambda_perp - |Delta_t_adv_ij| / tau_c )
    where Delta_s_perp_ij is the Euclidean chord separation at 1 au between the
    Parker-spiral-connected flux tubes sampled by nodes i and j, and Delta_t_adv_ij
    is the radial advection transit time difference between r_i and r_j.
    """
    n = len(r_au)
    if (not enable_corr) or n <= 1:
        return np.eye(n), np.eye(n)

    r_arr = np.asarray(r_au, dtype=float)
    phi_rad = np.radians((np.asarray(lon_deg, dtype=float) + 180.0) % 360.0 - 180.0)
    lat_rad = np.radians(np.asarray(lat_deg, dtype=float))

    # Map each node along its Parker spiral back to the 1 au reference sphere:
    # A spiral arm obeys phi(r) = phi_0 - omega_sun * (r - r_0) * L_au / V
    # so the 1 au footpoint longitude of node i is phi_foot_i = phi_i + omega*(r_i - 1)*L_au/V
    phi_foot = phi_rad + (omega_sun * (r_arr - 1.0) * AU_TO_KM) / max(v_avg_kms, 1.0)

    # 3D unit-sphere coordinates of 1 au flux-tube footpoints (in au)
    fx = np.cos(lat_rad) * np.cos(phi_foot)
    fy = np.cos(lat_rad) * np.sin(phi_foot)
    fz = np.sin(lat_rad)
    foot_coords = np.column_stack([fx, fy, fz])

    # Pairwise Euclidean chord separation across flux tubes [au]
    diff_foot = foot_coords[:, None, :] - foot_coords[None, :, :]
    ds_perp = np.linalg.norm(diff_foot, axis=-1)

    # Pairwise radial advection time difference [hours]
    dt_adv_h = np.abs(r_arr[:, None] - r_arr[None, :]) * AU_TO_KM / (max(v_avg_kms, 1.0) * 3600.0)

    inv_lam = 1.0 / max(lambda_perp_au, 1e-6)
    inv_tau = 1.0 / max(tau_c_hours, 1e-6)

    # Schur product of two strictly positive-definite kernels (Matern-1/2 x OU)
    C = np.exp(-ds_perp * inv_lam - dt_adv_h * inv_tau)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)

    # Cholesky factorization with tiny numerical jitter if probes overlap exactly
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        C_reg = C + 1e-10 * np.eye(n)
        L = np.linalg.cholesky(C_reg)

    return C, L


def _lognormal_logfield_psd(n_buf, dt, t_integral, lambda2):
    """
    Discrete real-FFT power spectrum of the stationary Gaussian log-field omega(t)
    with Polya-positive-definite logarithmic covariance:
        C_omega(tau) = lambda^2 * max(0, ln(T_L / (|tau| + dt)))
    Strictly stationary, zero dyadic artifacts, independent of window length N.
    """
    k = np.arange(n_buf)
    lag_steps = np.minimum(k, n_buf - k)
    tau = lag_steps * dt

    t_L = max(float(t_integral), 2.0 * dt)
    c_tau = float(lambda2) * np.maximum(0.0, np.log(t_L / (tau + dt)))
    c0 = float(c_tau[0])
    s_omega = np.maximum(np.real(np.fft.rfft(c_tau)), 0.0)
    return s_omega, c0


def _generate_confined_p_model_1d(n_buf, dt, t_integral, p_sim, rng):
    """
    Binomial multiplicative cascade (p-model) strictly confined to blocks of
    dyadic length L_b = 2^floor(log2(T_L / dt)) <= T_break, tiled across the
    buffer with independent realizations and a uniform random circular shift
    to remove dyadic grid anchoring and N-dependence.
    """
    n_steps = max(1, int(np.floor(np.log2(max(t_integral / dt, 2.0)))))
    block_len = 2 ** n_steps
    n_blocks = int(np.ceil(n_buf / block_len)) + 1

    out = np.empty(n_blocks * block_len, dtype=float)
    for b in range(n_blocks):
        casc = np.ones(block_len, dtype=float)
        for s in range(n_steps):
            n_seg = 1 << s
            seg_len = block_len // n_seg
            half = seg_len // 2
            flips = rng.random(n_seg) > 0.5
            m1 = np.where(flips, 2.0 * p_sim, 2.0 * (1.0 - p_sim))
            m2 = np.where(flips, 2.0 * (1.0 - p_sim), 2.0 * p_sim)
            casc_view = casc.reshape(n_seg, seg_len)
            casc_view[:, :half] *= m1[:, None]
            casc_view[:, half:] *= m2[:, None]
        out[b * block_len : (b + 1) * block_len] = casc

    shift = int(rng.integers(0, block_len))
    return out[shift : shift + n_buf]


def generate_correlated_turbulent_fields(
    num_probes,
    n_points,
    dt,
    time_shifts_sec,
    chol_L,
    f_break,
    t_integral,
    cascade_model,
    intermittency_param,
    variance,
    has_break,
    seed_seq,
):
    """
    Generates an array of shape (num_probes, n_points) of spectrally shaped,
    multifractal intermittent turbulent time series with exact marginal PSD,
    exact marginal intermittency statistics (independent of N and anchored to
    t_integral <= T_break), and prescribed inter-node advective correlation C = L L^T.

    All random streams are spawned via SeedSequence so no seed is ever reused.
    """
    if variance <= 0.0:
        return np.zeros((num_probes, n_points), dtype=float)

    shifts = np.asarray(time_shifts_sec, dtype=float)
    max_shift_pts = int(np.ceil(np.max(np.abs(shifts)) / dt)) if len(shifts) > 0 else 0
    min_buf = max(2 * n_points, n_points + 2 * max_shift_pts + 64)
    n_buf = 1 << (min_buf - 1).bit_length()

    rfreqs = np.fft.rfftfreq(n_buf, d=dt)

    # Theoretical fractional PSD envelope P(f)
    p_f = np.zeros_like(rfreqs)
    if has_break:
        idx_inj = (rfreqs > 0.0) & (rfreqs < f_break)
        idx_inr = rfreqs >= f_break
        p_f[idx_inj] = rfreqs[idx_inj] ** (-1.0)
        p_f[idx_inr] = (f_break ** (2.0 / 3.0)) * (rfreqs[idx_inr] ** (-5.0 / 3.0))
    else:
        p_f[1:] = rfreqs[1:] ** (-5.0 / 3.0)
    sqrt_p_f = np.sqrt(p_f)

    # Spawn strictly independent generators for measure and Gaussian white noise
    child_seeds = seed_seq.spawn(2 * num_probes)
    rng_meas = [np.random.default_rng(child_seeds[i]) for i in range(num_probes)]
    rng_eta = [np.random.default_rng(child_seeds[num_probes + i]) for i in range(num_probes)]

    # Independent Gaussian white innovations eta_j
    eta_indep = np.vstack([r.standard_normal(n_buf) for r in rng_eta])

    if cascade_model == "lognormal":
        s_omega, c0 = _lognormal_logfield_psd(n_buf, dt, t_integral, intermittency_param)
        sqrt_s_omega = np.sqrt(s_omega)

        # Independent Gaussian white drivers for the log-field omega_j
        w_indep = np.vstack([r.standard_normal(n_buf) for r in rng_meas])

        # Mix underlying Gaussian fields via Cholesky factor L:
        # Marginally, every probe i retains exact unit variance and exact C_omega(tau)!
        w_corr = chol_L @ w_indep
        eta_corr = chol_L @ eta_indep

        delta_xi = np.empty((num_probes, n_buf), dtype=float)
        for i in range(num_probes):
            if intermittency_param > 0.0:
                omega_i = np.fft.irfft(np.fft.rfft(w_corr[i]) * sqrt_s_omega, n=n_buf)
                # E[exp(2*omega - 2*c0)] = 1 -> exact unit variance white noise
                mod_i = np.exp(omega_i - c0)
            else:
                mod_i = 1.0
            delta_xi[i] = eta_corr[i] * mod_i
    else:
        # Confined random-shifted binomial p-model
        eta_corr = chol_L @ eta_indep
        delta_xi_indep = np.empty((num_probes, n_buf), dtype=float)
        for i in range(num_probes):
            if intermittency_param > 0.5:
                mu_i = _generate_confined_p_model_1d(
                    n_buf, dt, t_integral, intermittency_param, rng_meas[i]
                )
                delta_xi_indep[i] = eta_indep[i] * np.sqrt(mu_i)
            else:
                delta_xi_indep[i] = eta_indep[i]
        # Apply spatial correlation across probes (identity when probes are far apart)
        delta_xi = chol_L @ delta_xi_indep if not np.allclose(chol_L, np.eye(num_probes)) else delta_xi_indep

    # Fractional spectral coloring + sub-sample advective time shift in Fourier space
    start = (n_buf - n_points) // 2
    end = start + n_points
    out = np.empty((num_probes, n_points), dtype=float)

    for i in range(num_probes):
        spec = np.fft.rfft(delta_xi[i]) * sqrt_p_f
        spec[0] = 0.0
        # Shift signal by +shifts[i] seconds: F{x(t - dt_i)} = X(f) * exp(-i 2 pi f dt_i)
        phase = np.exp(-1j * 2.0 * np.pi * rfreqs * shifts[i])
        phase[-1] = 1.0  # Keep Nyquist bin real
        comp_buf = np.fft.irfft(spec * phase, n=n_buf)

        seg = comp_buf[start:end]
        seg = seg - np.mean(seg)
        std_emp = np.std(seg)
        if std_emp > 0.0:
            seg = seg * (np.sqrt(variance) / std_emp)
        out[i] = seg

    return out


def _longest_contiguous_true_slice(mask):
    """Returns (start, end) indices of the longest contiguous True run in a 1D bool mask."""
    if not np.any(mask):
        return 0, len(mask)
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts
    best = int(np.argmax(lengths))
    return int(starts[best]), int(ends[best])


def compute_structure_functions_and_flatness(
    series, dt, t_break, tau_steps, q_values=(1, 2, 3, 4, 5, 6), mask=None
):
    """
    Computes scale-dependent flatness F(tau) and structure functions S_q(tau),
    strictly restricting increment pairs (t, t + tau) to the stationary mask when
    provided, and fits scaling exponents zeta_q over the inertial range
    tau in [2*dt, 0.4*t_break].
    """
    n_tau = len(tau_steps)
    n_q = len(q_values)
    flatness = np.full(n_tau, np.nan, dtype=float)
    sq = np.full((n_q, n_tau), np.nan, dtype=float)

    for k, tk in enumerate(tau_steps):
        tk = int(tk)
        if tk >= len(series):
            continue
        inc = series[tk:] - series[:-tk]
        if mask is not None:
            valid = mask[tk:] & mask[:-tk]
            if np.sum(valid) < 32:
                continue
            inc = inc[valid]
        abs_inc = np.abs(inc)
        s2 = np.mean(abs_inc ** 2)
        if s2 > 0.0:
            flatness[k] = np.mean(abs_inc ** 4) / (s2 ** 2)
            for qi, q in enumerate(q_values):
                sq[qi, k] = np.mean(abs_inc ** q)

    # Fit zeta_q over the inertial range [2*dt, 0.4*t_break]
    tau_sec = tau_steps * dt
    fit_mask = (tau_sec >= 2.0 * dt) & (tau_sec <= max(0.4 * t_break, 8.0 * dt))
    zeta_q = np.full(n_q, np.nan, dtype=float)
    for qi in range(n_q):
        valid_fit = fit_mask & np.isfinite(sq[qi]) & (sq[qi] > 0.0)
        if np.sum(valid_fit) >= 3:
            slope, _ = np.polyfit(np.log(tau_sec[valid_fit]), np.log(sq[qi, valid_fit]), 1)
            zeta_q[qi] = float(slope)

    return flatness, sq, zeta_q


def compute_psd_segment(x, dt, mask=None):
    """
    Computes the one-sided Power Spectral Density on either the full series or
    the longest contiguous stationary segment defined by mask.
    """
    if mask is not None:
        s0, s1 = _longest_contiguous_true_slice(mask)
        if (s1 - s0) >= 256:
            x_seg = x[s0:s1]
        else:
            x_seg = x
    else:
        x_seg = x

    n_seg = len(x_seg)
    x_zero = x_seg - np.mean(x_seg)
    # Apply mild cosine taper (Hann) only when analyzing a truncated sub-segment
    if mask is not None and n_seg < len(x):
        win = np.hanning(n_seg)
        win_norm = np.mean(win ** 2)
        fft_x = np.fft.rfft(x_zero * win)
        psd = (np.abs(fft_x[1:-1]) ** 2) * (2.0 * dt / (n_seg * win_norm))
    else:
        fft_x = np.fft.rfft(x_zero)
        psd = (np.abs(fft_x[1:-1]) ** 2) * (2.0 * dt / n_seg)

    freqs = np.fft.rfftfreq(n_seg, d=dt)[1:-1]
    return freqs, psd


def calculate_probe_metrics(
    dt,
    b_mag,
    bx,
    by,
    bz,
    vx,
    vy,
    vz,
    v_mag,
    n_density,
    t_temperature,
    u_p1_x,
    u_p1_y,
    magnetic_compressibility,
    zeta_4_meas,
    cme_mask,
    r_au,
    flux_rope,
    gamma,
    stationary_mask,
):
    """
    Physical metrics for each probe:
      - Mean proton plasma beta <beta_p>
      - Signed normalized cross-helicity sigma_c and Alfven ratio r_A (computed
        rigorously in Alfven units on the transverse components over stationary plasma)
      - Measured zeta_4 exponent
      - Drag-Based Model (DBM) transit time prediction to 1 au
    """
    beta_profile = BETA_CONV * (n_density * t_temperature) / (b_mag ** 2 + 1e-12)

    # Evaluate transverse fluctuations in Alfven units on the stationary background
    s0, s1 = _longest_contiguous_true_slice(stationary_mask)
    if (s1 - s0) < 64:
        s0, s1 = 0, len(b_mag)

    # Project onto local transverse axes (u_perp1, u_perp2 = z)
    db_p1 = (bx[s0:s1] - np.mean(bx[s0:s1])) * u_p1_x[s0:s1] + (by[s0:s1] - np.mean(by[s0:s1])) * u_p1_y[s0:s1]
    db_p2 = bz[s0:s1] - np.mean(bz[s0:s1])
    dv_p1 = (vx[s0:s1] - np.mean(vx[s0:s1])) * u_p1_x[s0:s1] + (vy[s0:s1] - np.mean(vy[s0:s1])) * u_p1_y[s0:s1]
    dv_p2 = vz[s0:s1] - np.mean(vz[s0:s1])

    n_mean_seg = max(float(np.mean(n_density[s0:s1])), 1e-6)
    db_a1 = ALFVEN_CONV * db_p1 / np.sqrt(n_mean_seg)
    db_a2 = ALFVEN_CONV * db_p2 / np.sqrt(n_mean_seg)

    ev = float(np.mean(dv_p1 ** 2 + dv_p2 ** 2))
    eb = float(np.mean(db_a1 ** 2 + db_a2 ** 2))
    cross = float(np.mean(dv_p1 * db_a1 + dv_p2 * db_a2))

    sigma_c = (2.0 * cross) / (ev + eb) if (ev + eb) > 0.0 else 0.0
    r_alfven_meas = ev / eb if eb > 0.0 else np.nan

    # DBM transit time prediction to 1 au
    if flux_rope.lower() == "y" and np.any(cme_mask):
        v0_cme = float(np.mean(vx[cme_mask]))
        w_bg = float(np.mean(vx[~cme_mask]))

        dist_to_go = (1.0 - r_au) * AU_TO_KM

        def dbm_root(t):
            delta_v = v0_cme - w_bg
            drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
            return (w_bg * t + drag_term) - dist_to_go

        if dist_to_go > 0.0 and np.isfinite(gamma) and gamma > 0.0:
            t_guess = dist_to_go / max(v0_cme, 100.0)
            try:
                tt_hours = float(fsolve(dbm_root, t_guess)[0] / 3600.0)
            except Exception:
                tt_hours = np.nan
        else:
            tt_hours = 0.0
    else:
        v0_cme, w_bg, gamma, tt_hours = np.nan, np.nan, np.nan, np.nan

    return {
        "mean_beta": float(np.mean(beta_profile)),
        "sigma_c": float(sigma_c),
        "r_alfven_meas": float(r_alfven_meas),
        "zeta_4_meas": float(zeta_4_meas),
        "mean_b": float(np.mean(b_mag)),
        "max_b": float(np.max(b_mag)),
        "mean_v": float(np.mean(v_mag)),
        "mean_n": float(np.mean(n_density)),
        "mean_t": float(np.mean(t_temperature)),
        "mean_comp": float(np.nanmean(magnetic_compressibility)) if magnetic_compressibility is not None else np.nan,
        "dbm_v0": float(v0_cme),
        "dbm_w": float(w_bg),
        "dbm_gamma": float(gamma),
        "dbm_tt_hours": float(tt_hours),
    }


def default_config(r_probes=None, lon_probes=None, lat_probes=None):
    """Returns a complete default configuration dictionary matching the revised paper."""
    if r_probes is None:
        r_probes = list(DEFAULT_SHIELD_R_AU)
    if lon_probes is None:
        lon_probes = list(DEFAULT_SHIELD_LON_DEG)
    if lat_probes is None:
        lat_probes = [0.0] * len(r_probes)

    return {
        "probe": {
            "r_au": r_probes,
            "phi_probe_deg": lon_probes,
            "lambda_probe_deg": lat_probes,
        },
        "flags": {
            "include_shock": "n",
            "wind_type": "Fast",
            "flux_rope": "n",
            "include_hcs": "n",
            "stationary_diag_only": True,
        },
        "simulation": {
            "n_points": 8192,
            "dt": 60.0,
            "cascade_model": "lognormal",   # 'lognormal' (Bacry-Muzy) or 'p_model_confined'
            "lambda2": 0.05,                # Continuous log-normal intermittency parameter
            "p_param": 0.65,                # Confined binomial p_sim parameter
            "t_break": 3600.0,              # Spectral break / inertial integral scale [s]
            "enable_advective_corr": True,  # Inter-node advective correlation along Parker spiral
            "lambda_perp_au": 0.015,        # Transverse correlation length [au]
            "tau_c_hours": 12.0,            # Eddy-turnover decorrelation time [h]
            "use_fixed_seed": "y",
            "fixed_seed_value": 42,
        },
        "background": {
            "v_fast_target": 800.0,
            "v_slow_target": 400.0,
            "n_fast_target": 3.0,
            "n_slow_target": 10.0,
            "t_fast_target": 250000.0,
            "t_slow_target": 50000.0,
            "b0_mag": 7.5,
            "var_b_tot": 9.0,
            "var_v_par": 120.0,             # Independent compressive parallel velocity variance [(km/s)^2]
            "var_n_tot": 1.0,
            "var_t_tot": 4.0e8,
            "alfven_ratio_fast": 0.85,      # r_A = <dv_perp^2> / <db_A,perp^2>
            "alfven_ratio_slow": 0.50,
            "corr_vb_fast": 0.90,           # rho_vb in [0, 1] (transverse Alfvenic correlation)
            "corr_vb_slow": 0.30,
            "mag_comp_fast": 0.10,          # C_B in [0, 1]
            "mag_comp_slow": 0.80,
            "omega_sun": OMEGA_SUN_SYN,
        },
        "cir_shock": {
            "shock_width_pts": 360.0,       # Velocity shear width w_s [points]
            "cir_comp_width_pts": 360.0,    # Localized compression width w_CIR [points]
            "compression_ratio_shock": 2.5, # Peak compression ratio r_c at SI
            "si_tilt_deg": 0.0,             # Out-of-ecliptic SI tilt gamma_tilt [deg]
        },
        "cme": {
            "fr_amp_max": 12.0,             # Axial B_MC,0 at 1 au [nT]
            "fr_dur_max_h": 15.0,           # Central crossing duration at 1 au [h]
            "fr_expansion_speed": 40.0,     # Expansion speed V_exp [km/s]
            "fr_density_dip": 0.5,          # MC core density fraction
            "fr_temp_dip": 0.3,             # MC core temperature fraction
            "helicity": 1,                  # Magnetic chirality H = +1 or -1
            "theta_fr_deg": 0.0,            # Flux-rope axis inclination theta [-90, 90 deg]
            "phi_fr_deg": 90.0,             # Flux-rope axis azimuth phi [0, 360 deg]
            "front_curvature": 0.5,         # Curved shock/CME front factor kappa_c >= 0
            "cme_v_jump_scale": 80.0,
            "gap_shock_cme_hours": 3.0,
            "shock_cme_width_pts": 4.0,
            "cme_shock_efficiency": 0.6,
            "sheath_var_amp": 4.0,          # Sheath variance amplification Gamma_sheath
            "sheath_lambda2": 0.09,         # Distinct intrinsic sheath intermittency lambda^2_sheath
            "sheath_p_param": 0.72,         # Distinct intrinsic sheath p_sim (if binomial mode)
            "cme_sheath_t_scale": 1.3,      # Additional sheath heating factor
            "mc_var_quench": 0.09,          # MC variance quenching factor eta_quench (amp x 0.3)
            "lambda_cme_deg": 3.0,          # Propagation latitude [deg]
            "phi_cme_deg": 5.0,             # Propagation longitude [deg]
            "half_width_cme_deg": 30.0,     # MC angular half-width [deg]
            "shock_width_ratio": 1.5,       # Bow shock half-width / MC half-width (> 1)
        },
        "hcs": {
            "hcs_width_pts": 30.0,          # Magnetic reversal half-width w_HCS [points]
            "hps_width_pts": 60.0,          # Broader HPS envelope width w_HPS [points]
            "hps_temp_dip": 0.5,            # Fractional temperature drop Delta_HPS in (0, 1)
            "hcs_si_offset_h": 6.0,         # Offset ahead of SI when CIR is also active [h]
        },
    }


# ==============================================================================
# == 2. COMPUTATIONAL SIMULATION ENGINE                                       ==
# ==============================================================================

def run_simulation(cfg):
    """
    Executes the multi-point, multiscale synthetic heliospheric simulation.
    Fully deterministic given fixed_seed_value via numpy SeedSequence.
    """
    sim = cfg["simulation"]
    bg = cfg["background"]
    flg = cfg["flags"]
    prb = cfg["probe"]

    n_points = int(sim["n_points"])
    dt = float(sim["dt"])
    t_break = float(sim["t_break"])
    f_break = 1.0 / t_break
    cascade_model = sim["cascade_model"]
    interm_param = float(sim["lambda2"] if cascade_model == "lognormal" else sim["p_param"])

    r_probes = np.asarray(prb["r_au"], dtype=float)
    lon_probes = np.asarray(prb["phi_probe_deg"], dtype=float)
    lat_probes = np.asarray(prb["lambda_probe_deg"], dtype=float)
    num_probes = len(r_probes)

    t_array = np.arange(n_points, dtype=float)
    time_sec = t_array * dt
    time_hours = time_sec / 3600.0

    # Dyadic lag grid for structure functions and flatness
    n_tau = max(1, int(np.log2(n_points)) - 2)
    tau_steps = 2 ** np.arange(n_tau)
    tau_minutes = tau_steps * (dt / 60.0)
    q_values = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    zeta_q_theory = theoretical_zeta_q(q_values, cascade_model, interm_param)

    # Master SeedSequence -> strictly independent spawned streams
    if sim["use_fixed_seed"] == "y":
        master_seed = int(sim["fixed_seed_value"])
    else:
        master_seed = int(time.time_ns() % (2 ** 31 - 1))
    master_ss = np.random.SeedSequence(master_seed)

    # Spawn independent child SeedSequences for every physical stochastic process
    stream_seeds = master_ss.spawn(24)
    seed_iter = iter(stream_seeds)

    # ------------------------------------------------------------------
    # 2.1 Corotating Arrival Lags & Inter-Node Spatial Correlation C_ij
    # ------------------------------------------------------------------
    has_cir = flg["include_shock"].lower() == "y"
    has_hcs = flg["include_hcs"].lower() == "y"
    has_cme = flg["flux_rope"].lower() == "y"

    if has_cir:
        v_avg_ref = 0.5 * (bg["v_slow_target"] + bg["v_fast_target"])
    else:
        v_avg_ref = bg["v_fast_target"] if flg["wind_type"].lower() == "fast" else bg["v_slow_target"]

    omega_sun = float(bg["omega_sun"])
    lon_wrapped = (lon_probes + 180.0) % 360.0 - 180.0
    tan_tilt = np.tan(np.radians(cfg["cir_shock"].get("si_tilt_deg", 0.0)))

    # Exact corotating arrival time offset Delta_t_i relative to (1 au, lon=0, lat=0):
    #   r_i < 1 au -> arrives EARLIER (Delta_t_i < 0)
    #   lon_i < 0 (solar East / trailing Earth) -> arrives EARLIER (Delta_t_i < 0)
    #   lon_i > 0 (solar West / leading Earth)  -> arrives LATER   (Delta_t_i > 0)
    delta_t_corot_sec = (
        ((r_probes - 1.0) * AU_TO_KM) / v_avg_ref
        + np.radians(lon_wrapped) / omega_sun
        + (tan_tilt * np.radians(lat_probes)) / omega_sun
    )
    mid_delay_sec = 0.5 * (np.max(delta_t_corot_sec) + np.min(delta_t_corot_sec))

    # Reference arrival times at (1 au, lon=0) chosen to center the constellation
    t_si_ref_sec = 0.5 * (n_points * dt) - mid_delay_sec
    if has_cir:
        t_hcs_ref_sec = t_si_ref_sec - cfg["hcs"]["hcs_si_offset_h"] * 3600.0
    else:
        t_hcs_ref_sec = 0.5 * (n_points * dt) - mid_delay_sec

    # Inter-node spatial correlation matrix C_ij & Cholesky factor L
    corr_matrix, chol_L = compute_spatial_correlation_matrix(
        r_probes,
        lon_probes,
        lat_probes,
        v_avg_ref,
        omega_sun,
        sim["lambda_perp_au"],
        sim["tau_c_hours"],
        enable_corr=bool(sim["enable_advective_corr"]),
    )

    # ------------------------------------------------------------------
    # 2.2 Multi-Point Correlated Turbulent Field Synthesis (at 1 au)
    # ------------------------------------------------------------------
    # Fast & slow 1 au magnetic variances partitioned by compressibility C_B
    var_b_par_f = bg["mag_comp_fast"] * bg["var_b_tot"]
    var_b_perp_f = 0.5 * (1.0 - bg["mag_comp_fast"]) * bg["var_b_tot"]
    var_b_par_s = bg["mag_comp_slow"] * bg["var_b_tot"]
    var_b_perp_s = 0.5 * (1.0 - bg["mag_comp_slow"]) * bg["var_b_tot"]

    # Unit-variance helper call for fast (has_break=True) and slow (has_break=False)
    def gen_bank(variance, has_break, custom_interm=None):
        ip = interm_param if custom_interm is None else custom_interm
        return generate_correlated_turbulent_fields(
            num_probes=num_probes,
            n_points=n_points,
            dt=dt,
            time_shifts_sec=delta_t_corot_sec,
            chol_L=chol_L,
            f_break=f_break,
            t_integral=t_break,
            cascade_model=cascade_model,
            intermittency_param=ip,
            variance=variance,
            has_break=has_break,
            seed_seq=next(seed_iter),
        )

    need_fast = has_cir or (flg["wind_type"].lower() == "fast")
    need_slow = has_cir or (flg["wind_type"].lower() == "slow")
    zeros_bank = np.zeros((num_probes, n_points), dtype=float)

    # Fast regime fields (unit-variance g-fields for log-normal scalars, physical for B & v)
    if need_fast:
        db_par_f = gen_bank(var_b_par_f, True)
        db_p1_f = gen_bank(var_b_perp_f, True)
        db_p2_f = gen_bank(var_b_perp_f, True)
        # Independent orthogonal velocity components w_perp (same variance/PSD/intermittency as db_perp!)
        dw_p1_f = gen_bank(var_b_perp_f, True)
        dw_p2_f = gen_bank(var_b_perp_f, True)
        # Independent compressive parallel velocity fluctuation
        dv_par_f = gen_bank(bg["var_v_par"], True)
        # Unit-variance log-normal drivers for n and T
        gn_f = gen_bank(1.0, True)
        gt_f = gen_bank(1.0, True)
    else:
        db_par_f = db_p1_f = db_p2_f = dw_p1_f = dw_p2_f = dv_par_f = gn_f = gt_f = zeros_bank

    # Slow regime fields
    if need_slow:
        db_par_s = gen_bank(var_b_par_s, False)
        db_p1_s = gen_bank(var_b_perp_s, False)
        db_p2_s = gen_bank(var_b_perp_s, False)
        dw_p1_s = gen_bank(var_b_perp_s, False)
        dw_p2_s = gen_bank(var_b_perp_s, False)
        dv_par_s = gen_bank(bg["var_v_par"], False)
        gn_s = gen_bank(1.0, False)
        gt_s = gen_bank(1.0, False)
    else:
        db_par_s = db_p1_s = db_p2_s = dw_p1_s = dw_p2_s = dv_par_s = gn_s = gt_s = zeros_bank

    # Dedicated colored intermittent turbulent bank for CME sheath (distinct intrinsic intermittency!)
    if has_cme:
        cme_cfg = cfg["cme"]
        sheath_ip = float(
            cme_cfg["sheath_lambda2"] if cascade_model == "lognormal" else cme_cfg["sheath_p_param"]
        )
        sh_bx_bank = gen_bank(1.0, False, custom_interm=sheath_ip)
        sh_by_bank = gen_bank(1.0, False, custom_interm=sheath_ip)
        sh_bz_bank = gen_bank(1.0, False, custom_interm=sheath_ip)
        sh_vx_bank = gen_bank(1.0, False, custom_interm=sheath_ip)
        sh_vy_bank = gen_bank(1.0, False, custom_interm=sheath_ip)
        sh_vz_bank = gen_bank(1.0, False, custom_interm=sheath_ip)
        sh_gn_bank = gen_bank(1.0, False, custom_interm=sheath_ip)
        sh_gt_bank = gen_bank(1.0, False, custom_interm=sheath_ip)

        # Setup CME 1 au reference kinematics & DBM drag parameter
        t_center_1au_sec = 0.5 * (n_points * dt)
        rng_drag = np.random.default_rng(next(seed_iter))
        mean_drag_fast, std_drag_fast = 1.39e-7, 0.45e-7
        mean_drag_slow, std_drag_slow = 0.67e-7, 0.12e-7
        if has_cir:
            gamma_drag = max(
                1e-8,
                float(rng_drag.normal(0.5 * (mean_drag_fast + mean_drag_slow), 0.5 * (std_drag_fast + std_drag_slow))),
            )
        elif flg["wind_type"].lower() == "fast":
            gamma_drag = max(1e-8, float(rng_drag.normal(mean_drag_fast, std_drag_fast)))
        else:
            gamma_drag = max(1e-8, float(rng_drag.normal(mean_drag_slow, std_drag_slow)))

        w_bg_1au = v_avg_ref
        cme_strength_1au = cme_cfg["fr_amp_max"] / max(bg["b0_mag"], 0.1)
        cr_shock_cme_1au = float(np.clip(1.2 + cme_strength_1au * cme_cfg["cme_shock_efficiency"], 1.05, 3.5))
        v0_cme = w_bg_1au + (cr_shock_cme_1au - 1.0) * cme_cfg["cme_v_jump_scale"]
    else:
        v0_cme, w_bg_1au, gamma_drag = np.nan, np.nan, np.nan

    # Output containers
    keys_list = [
        "cme_mask", "stationary_mask", "cme_bounds", "hcs_time", "sheath_bounds",
        "bx", "by", "bz", "b", "vx", "vy", "vz", "v", "n_density", "t_temperature",
        "psd_freqs", "psd_com_b", "psd_dir_b", "psd_dir_v", "psd_rho", "psd_t", "mag_comp",
        "flatness_b", "flatness_v", "flatness_rho", "flatness_t",
        "zeta_q_b", "zeta_q_v", "zeta_q_rho", "zeta_q_t",
        "y_ref_b_53", "y_ref_b_1", "y_ref_v_53", "y_ref_v_1",
        "y_ref_rho_53", "y_ref_rho_1", "y_ref_t_53", "y_ref_t_1",
        "metrics",
    ]
    out_lists = {k: [] for k in keys_list}

    # ------------------------------------------------------------------
    # 2.3 Per-Probe Reconstruction (Macroscopic + WKB + Transients)
    # ------------------------------------------------------------------
    for i in range(num_probes):
        r_i = float(r_probes[i])
        lon_rad_i = np.radians(lon_wrapped[i])
        lat_rad_i = np.radians(lat_probes[i])

        cme_mask_i = np.zeros(n_points, dtype=bool)
        stationary_mask_i = np.ones(n_points, dtype=bool)
        cme_bounds_h_i = (np.nan, np.nan)
        sheath_bounds_h_i = (np.nan, np.nan)
        hcs_time_h_i = np.nan

        # 1 au reference time coordinate mapped to probe i
        t_ref_sec_i = time_sec - delta_t_corot_sec[i]

        # Bimodal transition operator chi(t) in [0, 1]
        if has_cir:
            w_s_sec = cfg["cir_shock"]["shock_width_pts"] * dt
            chi_i = 0.5 * (1.0 + np.tanh((t_ref_sec_i - t_si_ref_sec) / w_s_sec))
            # Mask non-stationary CIR transition for turbulence diagnostics
            stationary_mask_i &= (chi_i < 0.02) | (chi_i > 0.98)
        else:
            chi_i = np.ones(n_points) if flg["wind_type"].lower() == "fast" else np.zeros(n_points)

        one_m_chi = 1.0 - chi_i

        # 1 au macroscopic background profiles
        v_sw_i = bg["v_slow_target"] * one_m_chi + bg["v_fast_target"] * chi_i
        n_0_1au = bg["n_slow_target"] * one_m_chi + bg["n_fast_target"] * chi_i
        t_0_1au = bg["t_slow_target"] * one_m_chi + bg["t_fast_target"] * chi_i
        r_A_i = bg["alfven_ratio_slow"] * one_m_chi + bg["alfven_ratio_fast"] * chi_i
        rho_vb_i = bg["corr_vb_slow"] * one_m_chi + bg["corr_vb_fast"] * chi_i

        # Macroscopic radial expansion scalings from 1 au to r_i
        scale_r2 = (1.0 / r_i) ** 2          # B_r, n_0, empirical db_par
        scale_r15 = (1.0 / r_i) ** 1.5       # Exact WKB transverse magnetic db_perp
        scale_r1 = 1.0 / r_i                 # B_phi
        scale_r05 = (1.0 / r_i) ** 0.5       # Exact WKB transverse velocity dv_perp
        scale_t = (1.0 / r_i) ** 0.8         # Empirical polytropic temperature (gamma ~ 1.4)

        n_profile_i = n_0_1au * scale_r2
        t_profile_i = t_0_1au * scale_t

        # Exact stationary Parker spiral satisfying div(B0) = 0 and B_phi / B_r = -Omega*r / V
        psi_1au = np.arctan((omega_sun * AU_TO_KM) / v_sw_i)
        b0_r_1au = bg["b0_mag"] * np.cos(psi_1au)
        b0_phi_1au = -bg["b0_mag"] * np.sin(psi_1au)

        b0_x_i = b0_r_1au * scale_r2
        b0_y_i = b0_phi_1au * scale_r1
        b0_z_i = np.zeros(n_points)

        # Localized CIR compression operator: Gamma_CIR(t) = 1 + (r_c - 1) * sech^2((t - t_SI)/w_CIR)
        # Strictly -> 1 in both asymptotic slow and fast streams!
        if has_cir:
            r_c = float(cfg["cir_shock"]["compression_ratio_shock"])
            w_cir_sec = float(cfg["cir_shock"]["cir_comp_width_pts"]) * dt
            sech2_cir = 1.0 / (np.cosh((t_ref_sec_i - t_si_ref_sec) / w_cir_sec) ** 2)
            gamma_cir_i = 1.0 + (r_c - 1.0) * sech2_cir

            n_profile_i = n_profile_i * gamma_cir_i
            t_profile_i = t_profile_i * gamma_cir_i
            b0_y_i = b0_y_i * gamma_cir_i
        else:
            gamma_cir_i = np.ones(n_points)

        # Local field-aligned right-handed orthonormal basis (u_par, u_perp1, u_perp2)
        b0_mag_i = np.sqrt(b0_x_i ** 2 + b0_y_i ** 2 + b0_z_i ** 2)
        u_par_x = b0_x_i / b0_mag_i
        u_par_y = b0_y_i / b0_mag_i
        # Orthogonal in-ecliptic vector u_perp1 = e_z x u_par = (-u_par_y, u_par_x, 0)
        u_p1_x = -u_par_y
        u_p1_y = u_par_x

        # HCS polarity function Pi(t) in [-1, 1] and exact total-pressure-balanced HPS
        if has_hcs:
            w_hcs_sec = cfg["hcs"]["hcs_width_pts"] * dt
            w_hps_sec = cfg["hcs"]["hps_width_pts"] * dt
            delta_hps = float(cfg["hcs"]["hps_temp_dip"])

            # Smooth polarity inversion from outward (+1) to inward (-1)
            pi_hcs_i = -np.tanh((t_ref_sec_i - t_hcs_ref_sec) / w_hcs_sec)
            hps_gauss = np.exp(-0.5 * ((t_ref_sec_i - t_hcs_ref_sec) / w_hps_sec) ** 2)

            # Local unperturbed proton plasma beta_0(t, r_i)
            beta_0_i = BETA_CONV * (n_profile_i * t_profile_i) / (b0_mag_i ** 2 + 1e-12)

            # Exact total pressure balance: n_HPS * kB * T_HPS + (Pi * B0)^2/(2 mu0) = n0*kB*T0 + B0^2/(2 mu0)
            t_hps_factor = np.maximum(1.0 - delta_hps * hps_gauss, 0.05)
            t_profile_i = t_profile_i * t_hps_factor
            n_profile_i = n_profile_i * (1.0 / t_hps_factor) * (1.0 + (1.0 - pi_hcs_i ** 2) / np.maximum(beta_0_i, 0.02))

            zero_x = np.where(np.diff(np.sign(pi_hcs_i)))[0]
            if len(zero_x) > 0:
                hcs_time_h_i = float(time_hours[zero_x[0]])

            stationary_mask_i &= np.abs(t_ref_sec_i - t_hcs_ref_sec) > (4.0 * max(w_hcs_sec, w_hps_sec))
        else:
            pi_hcs_i = np.ones(n_points)

        # Variance-preserving blending of fast & slow turbulent cascades
        s_f = np.sqrt(chi_i)
        s_s = np.sqrt(one_m_chi)

        db_par_i = (db_par_f[i] * s_f + db_par_s[i] * s_s) * scale_r2
        db_p1_i = (db_p1_f[i] * s_f + db_p1_s[i] * s_s) * scale_r15 * gamma_cir_i
        db_p2_i = (db_p2_f[i] * s_f + db_p2_s[i] * s_s) * scale_r15 * gamma_cir_i

        dw_p1_b = (dw_p1_f[i] * s_f + dw_p1_s[i] * s_s) * scale_r15 * gamma_cir_i
        dw_p2_b = (dw_p2_f[i] * s_f + dw_p2_s[i] * s_s) * scale_r15 * gamma_cir_i

        dv_par_i = (dv_par_f[i] * s_f + dv_par_s[i] * s_s) * scale_r05
        gn_i = gn_f[i] * s_f + gn_s[i] * s_s
        gt_i = gt_f[i] * s_f + gt_s[i] * s_s

        # Convert transverse magnetic fluctuations to Alfven units [km/s] using local background density
        # Under WKB: db_perp ~ r^-3/2, sqrt(n_0) ~ r^-1  ==>  db_A,perp ~ r^-1/2 automatically!
        inv_sqrt_n_bg = ALFVEN_CONV / np.sqrt(np.maximum(n_0_1au * scale_r2, 1e-6))
        db_a1_i = db_p1_i * inv_sqrt_n_bg
        db_a2_i = db_p2_i * inv_sqrt_n_bg
        dw_a1_i = dw_p1_b * inv_sqrt_n_bg
        dw_a2_i = dw_p2_b * inv_sqrt_n_bg

        # Rigorous Eq. 19: Alfvenic coupling in Alfven units, transverse-only,
        # with explicit outward-wave polarity sign -Pi(t) (reverses cleanly across HCS!)
        sqrt_rA = np.sqrt(r_A_i)
        sqrt_1m_rho2 = np.sqrt(np.maximum(1.0 - rho_vb_i ** 2, 0.0))

        dv_p1_i = sqrt_rA * (-pi_hcs_i * rho_vb_i * db_a1_i + sqrt_1m_rho2 * dw_a1_i)
        dv_p2_i = sqrt_rA * (-pi_hcs_i * rho_vb_i * db_a2_i + sqrt_1m_rho2 * dw_a2_i)

        # Reconstruct 3D velocity field
        vx_i = v_sw_i + dv_par_i * u_par_x + dv_p1_i * u_p1_x
        vy_i = dv_par_i * u_par_y + dv_p1_i * u_p1_y
        vz_i = dv_p2_i

        # Reconstruct 3D magnetic field via norm-preserving directional projection
        # with strictly positive log-normal compressive modulus (zero sign flips!)
        b0_signed_x = pi_hcs_i * b0_x_i
        b0_signed_y = pi_hcs_i * b0_y_i

        bx_dir = b0_signed_x + db_p1_i * u_p1_x
        by_dir = b0_signed_y + db_p1_i * u_p1_y
        bz_dir = db_p2_i
        b_dir_mag = np.sqrt(bx_dir ** 2 + by_dir ** 2 + bz_dir ** 2) + 1e-12

        # Apply compressive parallel modulation strictly to the modulus without clipping
        rel_db_par = db_par_i / (b0_mag_i + 1e-12)
        var_rel_b = float(np.var(rel_db_par))
        if var_rel_b > 1e-12:
            # Exact log-normal positive factor preserving mean 1 and relative variance
            sig_ln_b = np.sqrt(np.log(1.0 + var_rel_b))
            g_b_par = rel_db_par / np.sqrt(var_rel_b)
            mod_factor = np.exp(sig_ln_b * g_b_par - 0.5 * sig_ln_b ** 2)
        else:
            mod_factor = np.ones(n_points)

        # Preserve finite turbulent floor at HCS core (where b0_signed = 0 but bz_dir != 0)
        b_target_mag = np.sqrt((pi_hcs_i * b0_mag_i) ** 2 + db_p1_i ** 2 + db_p2_i ** 2) * mod_factor
        # For pure Alfvenic non-HCS wind (C_B=0, Pi=1), keep exact constant modulus |B0|
        if (not has_hcs) and np.allclose(var_rel_b, 0.0):
            b_target_mag = b0_mag_i

        bx_i = bx_dir * (b_target_mag / b_dir_mag)
        by_i = by_dir * (b_target_mag / b_dir_mag)
        bz_i = bz_dir * (b_target_mag / b_dir_mag)

        # Store background magnetic & velocity fields for clean CME blending
        bx_bg_mean = b0_signed_x.copy()
        by_bg_mean = b0_signed_y.copy()
        bz_bg_mean = np.zeros(n_points)

        # Multiplicative log-normal thermodynamic fields (ZERO clipping, strictly positive!)
        rel_var_n = (bg["var_n_tot"] * (scale_r2 ** 2)) / (n_profile_i ** 2 + 1e-12)
        rel_var_t = (bg["var_t_tot"] * (scale_t ** 2)) / (t_profile_i ** 2 + 1e-12)
        sig_ln_n = np.sqrt(np.log(1.0 + rel_var_n))
        sig_ln_t = np.sqrt(np.log(1.0 + rel_var_t))

        # ------------------------------------------------------------------
        # 2.4 Coronal Mass Ejection (3D Lundquist + Curved Front + Sheath)
        # ------------------------------------------------------------------
        if has_cme:
            cme_cfg = cfg["cme"]

            # Unit vectors for probe position and CME propagation axis n_CME
            r_hat_i = np.array([
                np.cos(lat_rad_i) * np.cos(lon_rad_i),
                np.cos(lat_rad_i) * np.sin(lon_rad_i),
                np.sin(lat_rad_i),
            ])
            r_vec_i = r_i * r_hat_i  # [au]

            lam_cme = np.radians(cme_cfg["lambda_cme_deg"])
            phi_cme = np.radians(cme_cfg["phi_cme_deg"])
            n_cme = np.array([
                np.cos(lam_cme) * np.cos(phi_cme),
                np.cos(lam_cme) * np.sin(phi_cme),
                np.sin(lam_cme),
            ])

            # Angular offset delta_i from CME nose
            cos_delta = float(np.clip(np.dot(r_hat_i, n_cme), -1.0, 1.0))
            delta_i = float(np.arccos(cos_delta))
            half_w_mc = np.radians(cme_cfg["half_width_cme_deg"])
            half_w_shock = half_w_mc * float(cme_cfg["shock_width_ratio"])

            # Curved front effective apex distance at probe encounter:
            # r_apex = r_i * [1 + kappa_c * (1 - cos(delta_i))]
            kappa_c = float(cme_cfg["front_curvature"])
            r_eff_au = r_i * (1.0 + kappa_c * (1.0 - cos_delta))
            delta_r_km = (r_eff_au - 1.0) * AU_TO_KM

            def dbm_root(t):
                dv = v0_cme - w_bg_1au
                drag_term = np.sign(dv) * (1.0 / gamma_drag) * np.log(1.0 + gamma_drag * np.abs(dv) * t)
                return (w_bg_1au * t + drag_term) - np.abs(delta_r_km)

            if np.abs(delta_r_km) > 1000.0:
                t_guess = np.abs(delta_r_km) / max(v0_cme, 100.0)
                try:
                    dt_flight = float(fsolve(dbm_root, t_guess)[0])
                    shift_cme_sec = dt_flight if delta_r_km > 0.0 else -dt_flight
                except Exception:
                    shift_cme_sec = delta_r_km / max(v0_cme, 100.0)
            else:
                shift_cme_sec = 0.0

            t_center_sec_i = t_center_1au_sec + shift_cme_sec

            # Local CME orthonormal frame (e_R = n_cme, e_T, e_N)
            z_axis = np.array([0.0, 0.0, 1.0])
            e_T = np.cross(z_axis, n_cme)
            if np.linalg.norm(e_T) < 1e-8:
                e_T = np.array([0.0, 1.0, 0.0])
            else:
                e_T = e_T / np.linalg.norm(e_T)
            e_N = np.cross(n_cme, e_T)

            # 3D flux-rope axis a_hat(theta, phi) in local CME frame
            theta_fr = np.radians(cme_cfg["theta_fr_deg"])
            phi_fr = np.radians(cme_cfg["phi_fr_deg"])
            a_hat = (
                np.cos(theta_fr) * np.cos(phi_fr) * n_cme
                + np.cos(theta_fr) * np.sin(phi_fr) * e_T
                + np.sin(theta_fr) * e_N
            )
            a_hat = a_hat / np.linalg.norm(a_hat)

            # Orthonormal cylindrical basis (e_1 along radial crossing perp to a_hat, e_2 = a_hat x e_1)
            q_vec = n_cme - np.dot(n_cme, a_hat) * a_hat
            if np.linalg.norm(q_vec) < 1e-6:
                e_1 = e_T.copy()
            else:
                e_1 = q_vec / np.linalg.norm(q_vec)
            e_2 = np.cross(a_hat, e_1)
            e_2 = e_2 / np.linalg.norm(e_2)

            # Exact self-similar flux-rope radius R_MC [au] and axis-dependent impact parameter p_0,i [au]
            r_mc_1au_au = (0.5 * cme_cfg["fr_dur_max_h"] * 3600.0 * v0_cme) / AU_TO_KM
            r_mc_i_au = r_mc_1au_au * r_i

            # Transverse offset from CME nose axis, projected onto normal e_2 perpendicular to (a_hat, n_cme)
            dr_trans = r_vec_i - np.dot(r_vec_i, n_cme) * n_cme
            p0_signed_au = float(np.dot(dr_trans, e_2))
            p0_abs_au = abs(p0_signed_au)

            # Determine whether probe intersects the MC vs only the wider bow-shock/sheath
            hits_mc = (delta_i <= half_w_mc) and (p0_abs_au < r_mc_i_au)
            hits_shock = delta_i <= half_w_shock

            if hits_shock:
                # Lateral shock decay across bow shock angular width
                shock_lat_decay = np.exp(-0.5 * (delta_i / max(half_w_mc, 1e-4)) ** 2)
                # Flux conservation B_MC,0 ~ r^-2 (Farrugia 1993; Demoulin & Dasso 2009)
                b_mc0_center_i = cme_cfg["fr_amp_max"] * (1.0 / r_i) ** 2
                cme_strength_i = (b_mc0_center_i * shock_lat_decay) / max(float(np.mean(b0_mag_i)), 0.1)
                cr_shock_i = float(np.clip(1.2 + cme_strength_i * cme_cfg["cme_shock_efficiency"], 1.05, 3.5))

                if hits_mc:
                    chord_half_au = np.sqrt(r_mc_i_au ** 2 - p0_abs_au ** 2)
                    half_dur_sec_i = (chord_half_au * AU_TO_KM) / max(v0_cme, 100.0)
                else:
                    # Flank crossing: no MC, only shock & turbulent sheath
                    half_dur_sec_i = 0.0

                cme_start_sec_i = t_center_sec_i - half_dur_sec_i
                cme_end_sec_i = t_center_sec_i + half_dur_sec_i
                gap_sec_i = (cme_cfg["gap_shock_cme_hours"] * 3600.0) * r_i
                shock_time_sec_i = cme_start_sec_i - gap_sec_i

                w_sh_sec = max(cme_cfg["shock_cme_width_pts"] * dt, dt)
                fade_sheath_sec = max(10.0 * dt, 2.0 * w_sh_sec)

                # Smooth C^inf sheath and MC topological masks
                if hits_mc:
                    sheath_end_sec_i = cme_start_sec_i
                else:
                    # Flank sheath lasts ~1.5x nominal sheath gap
                    sheath_end_sec_i = shock_time_sec_i + 1.5 * gap_sec_i

                xi_sheath = 0.5 * (
                    np.tanh((time_sec - shock_time_sec_i) / w_sh_sec)
                    - np.tanh((time_sec - sheath_end_sec_i) / fade_sheath_sec)
                )
                xi_sheath = np.clip(xi_sheath, 0.0, 1.0)
                sheath_bounds_h_i = (shock_time_sec_i / 3600.0, sheath_end_sec_i / 3600.0)

                if hits_mc and half_dur_sec_i > 2.0 * dt:
                    fade_mc_sec = max(6.0 * dt, 0.06 * 2.0 * half_dur_sec_i)
                    xi_mc = 0.5 * (
                        np.tanh((time_sec - cme_start_sec_i) / fade_mc_sec)
                        - np.tanh((time_sec - cme_end_sec_i) / fade_mc_sec)
                    )
                    xi_mc = np.clip(xi_mc, 0.0, 1.0)
                    cme_mask_i = (time_sec >= cme_start_sec_i) & (time_sec <= cme_end_sec_i)
                    cme_bounds_h_i = (cme_start_sec_i / 3600.0, cme_end_sec_i / 3600.0)
                else:
                    xi_mc = np.zeros(n_points)

                # Exclude transient interval from stationary background diagnostics
                stationary_mask_i &= (time_sec < shock_time_sec_i - 5.0 * w_sh_sec) | (
                    time_sec > max(cme_end_sec_i, sheath_end_sec_i) + 10.0 * dt
                )

                # Macroscopic shock jump + sheath heating + MC thermodynamic depression
                shock_step = 0.5 * (1.0 + np.tanh((time_sec - shock_time_sec_i) / w_sh_sec))
                v_jump_i = (cr_shock_i - 1.0) * cme_cfg["cme_v_jump_scale"]
                vx_i = vx_i + v_jump_i * shock_step * (1.0 - 0.5 * xi_mc)

                # Compress transverse B across shock (localized to sheath, smoothed into MC)
                shock_b_comp = 1.0 + (cr_shock_i - 1.0) * xi_sheath
                by_i = by_i * shock_b_comp
                bz_i = bz_i * shock_b_comp

                n_profile_i = n_profile_i * (1.0 + (cr_shock_i - 1.0) * xi_sheath)
                n_profile_i = n_profile_i * (1.0 - xi_mc * (1.0 - cme_cfg["fr_density_dip"]))

                t_profile_i = t_profile_i * (1.0 + (cr_shock_i * cme_cfg["cme_sheath_t_scale"] - 1.0) * xi_sheath)
                t_profile_i = t_profile_i * (1.0 - xi_mc * (1.0 - cme_cfg["fr_temp_dip"]))

                # Separate intrinsic sheath intermittency + variance amplification Gamma_sheath
                # (Explicitly decouples variance scaling from intrinsic multifractality!)
                gamma_sh = max(float(cme_cfg["sheath_var_amp"]), 1.0)
                eta_q = float(np.clip(cme_cfg["mc_var_quench"], 0.0, 1.0))

                # Blend sheath intermittent turbulence smoothly via sqrt(xi_sheath)
                b_sh_std = np.sqrt(bg["var_b_tot"] * (gamma_sh - 1.0)) * scale_r15
                v_sh_std = np.sqrt(max(bg["var_v_par"], 100.0) * (gamma_sh - 1.0)) * scale_r05
                s_sh = np.sqrt(xi_sheath)

                bx_i = bx_i + s_sh * b_sh_std * 0.5 * sh_bx_bank[i]
                by_i = by_i + s_sh * b_sh_std * sh_by_bank[i]
                bz_i = bz_i + s_sh * b_sh_std * sh_bz_bank[i]

                vx_i = vx_i + s_sh * v_sh_std * sh_vx_bank[i]
                vy_i = vy_i + s_sh * v_sh_std * 0.5 * sh_vy_bank[i]
                vz_i = vz_i + s_sh * v_sh_std * 0.5 * sh_vz_bank[i]

                # Modulate log-normal thermodynamic fluctuation amplitude & sheath intermittency
                gn_eff = gn_i * np.sqrt(1.0 - xi_sheath) + sh_gn_bank[i] * s_sh
                gt_eff = gt_i * np.sqrt(1.0 - xi_sheath) + sh_gt_bank[i] * s_sh
                var_mod_thermo = np.sqrt(
                    1.0 + (gamma_sh - 1.0) * xi_sheath - (1.0 - eta_q) * xi_mc
                )
                sig_ln_n = sig_ln_n * var_mod_thermo
                sig_ln_t = sig_ln_t * var_mod_thermo
                gn_i, gt_i = gn_eff, gt_eff

                # 3D Self-Similar Expanding Lundquist Magnetic Cloud
                if hits_mc and half_dur_sec_i > 2.0 * dt:
                    tau_fr = (time_sec - t_center_sec_i) / half_dur_sec_i
                    tau_clamped = np.clip(tau_fr, -1.0, 1.0)

                    # Self-similar radial expansion R_MC(t) and flux conservation B_MC,0(t) ~ R(t)^-2
                    v_exp = float(cme_cfg["fr_expansion_speed"])
                    # Limit expansion fraction so R(t) remains strictly positive over crossing
                    max_dr = 0.4 * r_mc_i_au
                    dr_t = np.clip((v_exp * (time_sec - t_center_sec_i)) / AU_TO_KM, -max_dr, max_dr)
                    r_mc_t = r_mc_i_au + dr_t
                    b_mc0_t = b_mc0_center_i * (r_mc_i_au / r_mc_t) ** 2

                    # Nonlinear chord position from V_MC(t) = V_c - V_exp * tau_fr
                    x_chord_au = tau_clamped * chord_half_au
                    r_tilde = np.clip(np.sqrt(x_chord_au ** 2 + p0_signed_au ** 2) / r_mc_t, 0.0, 1.0)
                    phi_cyl = np.arctan2(p0_signed_au, x_chord_au)

                    # Exact Lundquist Bessel solutions (chi_0,1 = 2.4048255577)
                    chi_01 = 2.4048255577
                    H_chir = float(cme_cfg["helicity"])
                    b_axial = b_mc0_t * sp.j0(chi_01 * r_tilde)
                    b_poloidal = H_chir * b_mc0_t * sp.j1(chi_01 * r_tilde)

                    # Rotate from cylindrical (a_hat, e_phi) into Cartesian heliocentric frame
                    # e_phi = -sin(phi_cyl) * e_1 + cos(phi_cyl) * e_2
                    ephi_x = -np.sin(phi_cyl) * e_1[0] + np.cos(phi_cyl) * e_2[0]
                    ephi_y = -np.sin(phi_cyl) * e_1[1] + np.cos(phi_cyl) * e_2[1]
                    ephi_z = -np.sin(phi_cyl) * e_1[2] + np.cos(phi_cyl) * e_2[2]

                    b_mc_x = b_axial * a_hat[0] + b_poloidal * ephi_x
                    b_mc_y = b_axial * a_hat[1] + b_poloidal * ephi_y
                    b_mc_z = b_axial * a_hat[2] + b_poloidal * ephi_z

                    # Separate AC turbulent fluctuations to apply variance quenching eta_quench inside MC
                    fluct_bx = bx_i - bx_bg_mean
                    fluct_by = by_i - by_bg_mean
                    fluct_bz = bz_i - bz_bg_mean
                    sqrt_eta = np.sqrt(eta_q)

                    # Smooth C^inf blending (Eq. 37 + Eq. 40)
                    bx_i = (1.0 - xi_mc) * bx_i + xi_mc * (b_mc_x + sqrt_eta * fluct_bx)
                    by_i = (1.0 - xi_mc) * by_i + xi_mc * (b_mc_y + sqrt_eta * fluct_by)
                    bz_i = (1.0 - xi_mc) * bz_i + xi_mc * (b_mc_z + sqrt_eta * fluct_bz)

                    # Linear expansion speed profile inside MC + transverse flank deflection
                    vx_i = vx_i - (v_exp * tau_clamped) * xi_mc
                    if p0_abs_au > 0.0:
                        defl = v_exp * (p0_signed_au / r_mc_i_au) * xi_mc
                        vy_i = vy_i + defl * e_2[1]
                        vz_i = vz_i + defl * e_2[2]

        # Final strictly positive log-normal density and temperature (ZERO clipping)
        n_density_i = n_profile_i * np.exp(sig_ln_n * gn_i - 0.5 * sig_ln_n ** 2)
        t_temperature_i = t_profile_i * np.exp(sig_ln_t * gt_i - 0.5 * sig_ln_t ** 2)

        b_mag_i = np.sqrt(bx_i ** 2 + by_i ** 2 + bz_i ** 2)
        v_mag_i = np.sqrt(vx_i ** 2 + vy_i ** 2 + vz_i ** 2)

        # ------------------------------------------------------------------
        # 2.5 Multiscale Diagnostics (Stationary Mask vs Full Window)
        # ------------------------------------------------------------------
        diag_mask = stationary_mask_i if flg.get("stationary_diag_only", True) else None

        f_psd, psd_com_b_i = compute_psd_segment(b_mag_i, dt, mask=diag_mask)
        _, psd_bx = compute_psd_segment(bx_i, dt, mask=diag_mask)
        _, psd_by = compute_psd_segment(by_i, dt, mask=diag_mask)
        _, psd_bz = compute_psd_segment(bz_i, dt, mask=diag_mask)
        psd_dir_b_i = psd_bx + psd_by + psd_bz

        _, psd_vx = compute_psd_segment(vx_i, dt, mask=diag_mask)
        _, psd_vy = compute_psd_segment(vy_i, dt, mask=diag_mask)
        _, psd_vz = compute_psd_segment(vz_i, dt, mask=diag_mask)
        psd_dir_v_i = psd_vx + psd_vy + psd_vz

        _, psd_rho_i = compute_psd_segment(n_density_i, dt, mask=diag_mask)
        _, psd_t_i = compute_psd_segment(t_temperature_i, dt, mask=diag_mask)

        mag_comp_i = psd_com_b_i / (psd_dir_b_i + 1e-30)

        # Reference spectral power-law lines anchored just above f_break
        idx_brk_arr = np.where(f_psd >= f_break)[0]
        idx_brk = int(idx_brk_arr[0]) if len(idx_brk_arr) > 0 else max(1, len(f_psd) // 10)
        win_end = min(idx_brk + 15, len(f_psd) - 1)
        y_53 = f_psd ** (-5.0 / 3.0)
        y_1 = f_psd ** (-1.0)

        def anchor_refs(psd_arr):
            sc = np.mean(psd_arr[idx_brk:win_end]) / np.mean(y_53[idx_brk:win_end])
            return y_53 * sc, y_1 * sc * (f_break ** (-2.0 / 3.0))

        y_ref_b_53_i, y_ref_b_1_i = anchor_refs(psd_dir_b_i)
        y_ref_v_53_i, y_ref_v_1_i = anchor_refs(psd_dir_v_i)
        y_ref_rho_53_i, y_ref_rho_1_i = anchor_refs(psd_rho_i)
        y_ref_t_53_i, y_ref_t_1_i = anchor_refs(psd_t_i)

        # Flatness & structure-function scaling exponents zeta_q (on stationary mask!)
        # Note: use a transverse component (bz) for magnetic intermittency calibration
        # alongside |B|; here we evaluate on bz (pure transverse) for B and vz for V,
        # or |B| when compressive; using bz avoids non-Gaussian |B| rectification bias!
        flat_b_i, _, zeta_b_i = compute_structure_functions_and_flatness(
            bz_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )
        flat_v_i, _, zeta_v_i = compute_structure_functions_and_flatness(
            vz_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )
        flat_rho_i, _, zeta_rho_i = compute_structure_functions_and_flatness(
            n_density_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )
        flat_t_i, _, zeta_t_i = compute_structure_functions_and_flatness(
            t_temperature_i, dt, t_break, tau_steps, q_values=q_values, mask=diag_mask
        )

        metrics_i = calculate_probe_metrics(
            dt=dt,
            b_mag=b_mag_i,
            bx=bx_i,
            by=by_i,
            bz=bz_i,
            vx=vx_i,
            vy=vy_i,
            vz=vz_i,
            v_mag=v_mag_i,
            n_density=n_density_i,
            t_temperature=t_temperature_i,
            u_p1_x=u_p1_x,
            u_p1_y=u_p1_y,
            magnetic_compressibility=mag_comp_i,
            zeta_4_meas=zeta_b_i[3],
            cme_mask=cme_mask_i,
            r_au=r_i,
            flux_rope=flg["flux_rope"],
            gamma=gamma_drag,
            stationary_mask=stationary_mask_i,
        )

        # Append per-probe results
        out_lists["cme_mask"].append(cme_mask_i)
        out_lists["stationary_mask"].append(stationary_mask_i)
        out_lists["cme_bounds"].append(cme_bounds_h_i)
        out_lists["hcs_time"].append(hcs_time_h_i)
        out_lists["sheath_bounds"].append(sheath_bounds_h_i)
        out_lists["bx"].append(bx_i)
        out_lists["by"].append(by_i)
        out_lists["bz"].append(bz_i)
        out_lists["b"].append(b_mag_i)
        out_lists["vx"].append(vx_i)
        out_lists["vy"].append(vy_i)
        out_lists["vz"].append(vz_i)
        out_lists["v"].append(v_mag_i)
        out_lists["n_density"].append(n_density_i)
        out_lists["t_temperature"].append(t_temperature_i)
        out_lists["psd_freqs"].append(f_psd)
        out_lists["psd_com_b"].append(psd_com_b_i)
        out_lists["psd_dir_b"].append(psd_dir_b_i)
        out_lists["psd_dir_v"].append(psd_dir_v_i)
        out_lists["psd_rho"].append(psd_rho_i)
        out_lists["psd_t"].append(psd_t_i)
        out_lists["mag_comp"].append(mag_comp_i)
        out_lists["flatness_b"].append(flat_b_i)
        out_lists["flatness_v"].append(flat_v_i)
        out_lists["flatness_rho"].append(flat_rho_i)
        out_lists["flatness_t"].append(flat_t_i)
        out_lists["zeta_q_b"].append(zeta_b_i)
        out_lists["zeta_q_v"].append(zeta_v_i)
        out_lists["zeta_q_rho"].append(zeta_rho_i)
        out_lists["zeta_q_t"].append(zeta_t_i)
        out_lists["y_ref_b_53"].append(y_ref_b_53_i)
        out_lists["y_ref_b_1"].append(y_ref_b_1_i)
        out_lists["y_ref_v_53"].append(y_ref_v_53_i)
        out_lists["y_ref_v_1"].append(y_ref_v_1_i)
        out_lists["y_ref_rho_53"].append(y_ref_rho_53_i)
        out_lists["y_ref_rho_1"].append(y_ref_rho_1_i)
        out_lists["y_ref_t_53"].append(y_ref_t_53_i)
        out_lists["y_ref_t_1"].append(y_ref_t_1_i)
        out_lists["metrics"].append(metrics_i)

    sim_data = {
        k: (out_lists[k] if k in ("psd_freqs", "psd_com_b", "psd_dir_b", "psd_dir_v", "psd_rho", "psd_t",
                                   "mag_comp", "y_ref_b_53", "y_ref_b_1", "y_ref_v_53", "y_ref_v_1",
                                   "y_ref_rho_53", "y_ref_rho_1", "y_ref_t_53", "y_ref_t_1", "metrics")
            else np.array(out_lists[k]))
        for k in keys_list
    }
    sim_data["corr_matrix"] = corr_matrix
    sim_data["q_values"] = q_values
    sim_data["zeta_q_theory"] = zeta_q_theory

    return time_hours, tau_minutes, master_seed, sim_data


# ==============================================================================
# == 3. PLOTTING HELPERS                                                      ==
# ==============================================================================

def plot_timeseries(
    ax, x, y, title, ylabel, show_zero=False, is_log=False,
    cme_bounds=None, hcs_time=None, sheath_bounds=None, **kwargs
):
    plot_params = {"color": "black", "linewidth": 1.0}
    plot_params.update(kwargs)
    ax.plot(x, y, **plot_params)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    ax.set_xlim(0, max(x))
    if show_zero:
        ax.axhline(0, color="r", linestyle="--", zorder=0)
    if is_log:
        ax.set_yscale("log")

    has_transients = False
    if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color="red", alpha=0.15, label="CME (MC)")
        has_transients = True
    if hcs_time is not None and not np.isnan(hcs_time):
        ax.axvline(hcs_time, color="green", linestyle="--", linewidth=2, label="HCS crossing")
        has_transients = True
    if sheath_bounds is not None and len(sheath_bounds) == 2 and not np.isnan(sheath_bounds[0]):
        ax.axvspan(sheath_bounds[0], sheath_bounds[1], color="blue", alpha=0.15, label="Sheath")
        has_transients = True

    if has_transients or "label" in kwargs:
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize="small", framealpha=0.8)


def plot_psd(ax, f, psd, ref53, ref1, title, ylabel, flg, f_break):
    ax.loglog(f, psd, color="black", linewidth=1.2)
    ax.loglog(f, ref53, "g--", linewidth=1.5, label=r"$f^{-5/3}$")
    if flg["wind_type"].lower() == "fast" or flg["include_shock"].lower() == "y":
        ax.loglog(f, ref1, "r--", linewidth=1.5, label=r"$f^{-1}$")
        ax.axvline(f_break, color="b", linestyle=":", label=r"$f_{\mathrm{break}}$")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax.legend(loc="lower left", fontsize="small")


def plot_flatness(ax, t_min, flat, t_break_min, title):
    valid = np.isfinite(flat)
    ax.semilogx(t_min[valid], flat[valid], "ko-", markersize=4, linewidth=1.0)
    ax.axhline(3.0, color="b", linestyle="--", label="Gaussian (= 3)")
    ax.axvline(t_break_min, color="gray", linestyle=":", label=r"$T_{\mathrm{break}}$")
    ax.set_title(title)
    ax.set_ylabel(r"$\mathcal{F}(\tau)$")
    ax.set_xlabel(r"$\mathrm{Timescale}\,\,\tau\,\,[\mathrm{min}]$")
    ax.legend(loc="upper right", fontsize="small")


def plot_zeta_q(ax, q_vals, zeta_meas, zeta_th, title):
    ax.plot(q_vals, q_vals / 3.0, "k:", linewidth=1.2, label="K41 ($q/3$)")
    ax.plot(q_vals, zeta_th, "r--", linewidth=1.5, label="Analytical model")
    valid = np.isfinite(zeta_meas)
    ax.plot(q_vals[valid], zeta_meas[valid], "bo", markersize=5, label="Simulated")
    ax.set_title(title)
    ax.set_xlabel(r"Moment order $q$")
    ax.set_ylabel(r"$\zeta_q$")
    ax.legend(loc="upper left", fontsize="small")


def plot_mag_compressibility(ax, f, mag_comp, title):
    ax.loglog(f, mag_comp, "k-", linewidth=0.9)
    mean_comp = float(np.nanmean(mag_comp))
    ax.axhline(mean_comp, color="r", linestyle="--", label=f"Mean = {mean_comp:.3f}")
    ax.set_title(title)
    ax.set_ylabel(r"$C_{B}(f)$")
    ax.set_xlabel(r"$\mathrm{Frequency}\,\,[\mathrm{Hz}]$")
    ax.legend(loc="lower left", fontsize="small")


# ==============================================================================
# == 4. STREAMLIT WEB FRONT-END                                               ==
# ==============================================================================

def main():
    import streamlit as st

    st.set_page_config(page_title="SHIELD Multi-Scale Heliospheric Model", layout="wide")

    @st.cache_data
    def load_orbit_data():
        try:
            data = np.loadtxt("shield_9_constellation_orbits.txt", skiprows=1)
            if data.ndim == 1:
                data = data[None, :]
            return data, True
        except FileNotFoundError:
            # Self-contained fallback matching Table 1 of the paper
            row = [1.0]
            for r, lon in zip(DEFAULT_SHIELD_R_AU, DEFAULT_SHIELD_LON_DEG):
                row.extend([r, lon])
            return np.array([row]), False

    orbit_data, has_orbit_file = load_orbit_data()
    num_probes = (orbit_data.shape[1] - 1) // 2

    app_page = st.sidebar.radio("Navigation", ["Simulator", "Help & Documentation"])
    st.sidebar.markdown("---")

    if app_page == "Help & Documentation":
        st.title("Help & Documentation")
        st.markdown("""
        ### SHIELD Multi-Scale Heliospheric Testbed
        This modular synthetic generator couples analytical large-scale heliospheric structures
        (Parker spiral, localized CIR compression, pressure-balanced HCS/HPS, and self-similar
        3D expanding Lundquist CMEs with curved fronts) with a stationary multifractal turbulent
        cascade confined to the inertial range ($\tau < T_{\\mathrm{break}}$).

        **Key physical properties:**
        - **Intermittency:** Continuous stationary log-normal multiplicative cascade (Bacry–Muzy / Lübke et al. 2024)
          or inertial-range-confined random-shifted binomial $p$-model, with exact analytical scaling exponents $\\zeta_q$.
        - **Alfvénic coupling:** Formulated in Alfvén units on transverse components with explicit separation of
          Alfvén ratio $r_A$ and correlation $\\rho_{vb}$, and polarity-consistent sign reversal across the HCS.
        - **Radial evolution:** Exact WKB scaling ($\\delta b_\\perp \\propto r^{-3/2}$, $\\delta v_\\perp \\propto r^{-1/2}$)
          for transverse Alfvénic modes and multiplicative log-normal positive thermodynamics for $n$ and $T$ (zero clipping).
        - **Multi-point correlation:** Advective inter-node spatial correlation along Parker-spiral flux tubes via Cholesky mixing.
        """)
        st.stop()

    st.sidebar.title("Constellation dynamics")
    if has_orbit_file and len(orbit_data) > 1:
        sim_day = st.sidebar.slider("Mission day (orbit position)", 1, int(len(orbit_data)), 1)
    else:
        sim_day = 1
        st.sidebar.caption("Using default 9-node constellation (Table 1).")

    r_probes = [float(orbit_data[sim_day - 1, 1 + 2 * i]) for i in range(num_probes)]
    lon_probes = [float(orbit_data[sim_day - 1, 2 + 2 * i]) for i in range(num_probes)]

    st.sidebar.markdown("---")
    st.sidebar.title("MHD Parameters")

    include_shock = st.sidebar.radio("Include CIR (slow -> fast)?", ["y", "n"], index=1, horizontal=True)
    wind_type = "Fast"
    if include_shock == "n":
        wind_type = st.sidebar.radio("Background solar wind type", ["Fast", "Slow"], horizontal=True)

    flux_rope = st.sidebar.radio("Include CME flux rope?", ["y", "n"], index=1, horizontal=True)
    include_hcs = st.sidebar.radio("Include HCS/HPS crossing?", ["y", "n"], index=1, horizontal=True)
    stationary_diag_only = st.sidebar.checkbox(
        "Compute turbulence metrics on stationary background only",
        value=True,
        help="Masks out CIR/HCS/CME intervals to separate intrinsic intermittency from non-stationarity",
    )

    st.sidebar.markdown("---")

    with st.sidebar.expander("Simulation & turbulence cascade setup", expanded=False):
        n_points = st.selectbox("Time series # points", [2048, 4096, 8192, 16384, 32768], index=2)
        dt = st.number_input("Sampling time [s]", value=60.0, min_value=1.0)
        t_break = st.number_input("Spectral break / integral scale [s]", value=3600.0, min_value=120.0)

        cascade_label = st.selectbox(
            "Intermittency cascade model",
            ["Continuous log-normal (Bacry-Muzy)", "Confined binomial p-model (random-shifted)"],
            index=0,
        )
        cascade_model = "lognormal" if "log-normal" in cascade_label else "p_model_confined"
        lambda2 = st.slider(
            "Log-normal intermittency parameter (lambda^2)",
            0.0, 0.15, 0.05, step=0.005,
            help="0 = Gaussian; 0.03-0.06 reproduces observed solar wind zeta_q and flatness",
        )
        p_param = st.slider(
            "Binomial p_sim parameter (variance-modulated)",
            0.50, 0.85, 0.65, step=0.01,
            help="0.5 = Gaussian; note zeta_4 = 4/3 - log2(2(p^2+(1-p)^2))",
        )

        enable_advective_corr = st.checkbox("Enable inter-node advective correlation", value=True)
        lambda_perp_au = st.number_input("Transverse correlation length lambda_perp [au]", value=0.015, format="%.4f", min_value=0.001)
        tau_c_hours = st.number_input("Eddy-turnover decorrelation time tau_c [h]", value=12.0, min_value=0.5)

        use_fixed_seed = st.radio("Use fixed master seed?", ["y", "n"], index=0, horizontal=True)
        fixed_seed_value = int(st.number_input("Master seed value", value=42, step=1)) if use_fixed_seed == "y" else 0

    with st.sidebar.expander("Background solar wind @ 1 au", expanded=False):
        v_fast_target = st.slider("Fast wind bulk speed [km/s]", 500.0, 1000.0, 800.0, step=10.0)
        v_slow_target = st.slider("Slow wind bulk speed [km/s]", 300.0, 500.0, 400.0, step=10.0)
        n_fast_target = st.number_input("Fast wind proton density [cm^-3]", value=3.0, min_value=0.2)
        n_slow_target = st.number_input("Slow wind proton density [cm^-3]", value=10.0, min_value=0.5)
        t_fast_target = st.number_input("Fast wind proton temperature [K]", value=250000.0, min_value=1e4)
        t_slow_target = st.number_input("Slow wind proton temperature [K]", value=50000.0, min_value=5e3)
        b0_mag = st.number_input("Mean magnetic field |B0| [nT]", value=7.5, min_value=0.5)
        var_b_tot = st.number_input("Magnetic fluctuation variance [nT^2]", value=9.0, min_value=0.0)
        var_v_par = st.number_input("Parallel compressive velocity variance [(km/s)^2]", value=120.0, min_value=0.0)
        var_n_tot = st.number_input("Density fluctuation variance [cm^-6]", value=1.0, min_value=0.0)
        var_t_tot = st.number_input("Temperature fluctuation variance [K^2]", value=4.0e8, format="%.1e", min_value=0.0)

        st.markdown("**Turbulence anisotropy & Alfvénicity**")
        alfven_ratio_fast = st.slider("Fast wind Alfvén ratio r_A", 0.1, 1.5, 0.85, step=0.05)
        alfven_ratio_slow = st.slider("Slow wind Alfvén ratio r_A", 0.1, 1.5, 0.50, step=0.05)
        corr_vb_fast = st.slider("Fast wind transverse correlation rho_vb", 0.0, 1.0, 0.90, step=0.05)
        corr_vb_slow = st.slider("Slow wind transverse correlation rho_vb", 0.0, 1.0, 0.30, step=0.05)
        mag_comp_fast = st.slider("Fast wind magnetic compressibility C_B", 0.0, 1.0, 0.10, step=0.05)
        mag_comp_slow = st.slider("Slow wind magnetic compressibility C_B", 0.0, 1.0, 0.80, step=0.05)

    with st.sidebar.expander("Corotating Interaction Region (CIR) @ 1 au", expanded=False):
        shock_width_pts = st.number_input("Velocity shear width w_s [# points]", value=360.0, min_value=10.0)
        cir_comp_width_pts = st.number_input("Localized compression width w_CIR [# points]", value=360.0, min_value=10.0)
        compression_ratio_shock = st.number_input("Peak CIR compression ratio r_c", value=2.5, min_value=1.0)
        si_tilt_deg = st.number_input("Stream interface tilt gamma_tilt [deg]", value=0.0)

    with st.sidebar.expander("Coronal Mass Ejection (CME) @ 1 au", expanded=False):
        fr_amp_max = st.number_input("Axial magnetic field B_MC,0 [nT]", value=12.0, min_value=0.5)
        fr_dur_max_h = st.number_input("Central crossing duration [h]", value=15.0, min_value=2.0)
        fr_expansion_speed = st.number_input("Radial expansion speed V_exp [km/s]", value=40.0, min_value=0.0)
        fr_density_dip = st.slider("MC density fraction", 0.1, 1.0, 0.5)
        fr_temp_dip = st.slider("MC temperature fraction", 0.1, 1.0, 0.3)
        helicity = st.radio("Magnetic chirality H", [1, -1], horizontal=True)

        st.markdown("**3D Flux-rope orientation & curved front**")
        theta_fr_deg = st.slider("Axis inclination theta [deg]", -90.0, 90.0, 0.0, step=5.0)
        phi_fr_deg = st.slider("Axis azimuth phi [deg]", 0.0, 360.0, 90.0, step=5.0)
        front_curvature = st.slider("Front curvature factor kappa_c", 0.0, 1.5, 0.5, step=0.1)
        cme_v_jump_scale = st.number_input("Shock velocity jump scale [km/s]", value=80.0, min_value=0.0)
        gap_shock_cme_hours = st.number_input("Sheath duration (shock-MC gap) [h]", value=3.0, min_value=0.5)
        shock_cme_width_pts = st.number_input("Shock transition width [# points]", value=4.0, min_value=1.0)
        cme_shock_efficiency = st.slider("Shock driving efficiency", 0.0, 1.5, 0.6, step=0.1)

        st.markdown("**Sheath turbulence & MC quenching**")
        sheath_var_amp = st.number_input("Sheath variance amplification Gamma_sheath", value=4.0, min_value=1.0)
        sheath_lambda2 = st.slider("Sheath intrinsic intermittency lambda^2_sheath", 0.0, 0.20, 0.09, step=0.005)
        sheath_p_param = st.slider("Sheath binomial p_sim", 0.50, 0.85, 0.72, step=0.01)
        cme_sheath_t_scale = st.number_input("Sheath heating multiplier", value=1.3, min_value=1.0)
        mc_var_quench = st.slider("MC variance quenching factor eta_quench", 0.01, 1.0, 0.09, step=0.02)

        st.markdown("**CME impact geometry**")
        phi_cme_deg = st.number_input("CME longitude [deg]", value=5.0)
        lambda_cme_deg = st.number_input("CME latitude [deg]", value=3.0)
        half_width_cme_deg = st.number_input("MC angular half-width [deg]", value=30.0, min_value=5.0)
        shock_width_ratio = st.slider("Bow shock / MC angular width ratio", 1.0, 2.5, 1.5, step=0.1)

    with st.sidebar.expander("Heliospheric Current & Plasma Sheet (HCS/HPS)", expanded=False):
        hcs_width_pts = st.number_input("HCS magnetic reversal width w_HCS [# points]", value=30.0, min_value=2.0)
        hps_width_pts = st.number_input("HPS thermal envelope width w_HPS [# points]", value=60.0, min_value=5.0)
        hps_temp_dip = st.slider("HPS temperature drop Delta_HPS (density set by exact P_tot balance)", 0.1, 0.85, 0.5)
        hcs_si_offset_h = st.number_input("HCS offset ahead of CIR SI [h]", value=6.0, min_value=0.0)

    cfg = default_config(r_probes=r_probes, lon_probes=lon_probes)
    cfg["flags"].update({
        "include_shock": include_shock,
        "wind_type": wind_type,
        "flux_rope": flux_rope,
        "include_hcs": include_hcs,
        "stationary_diag_only": stationary_diag_only,
    })
    cfg["simulation"].update({
        "n_points": n_points,
        "dt": dt,
        "cascade_model": cascade_model,
        "lambda2": lambda2,
        "p_param": p_param,
        "t_break": t_break,
        "enable_advective_corr": enable_advective_corr,
        "lambda_perp_au": lambda_perp_au,
        "tau_c_hours": tau_c_hours,
        "use_fixed_seed": use_fixed_seed,
        "fixed_seed_value": fixed_seed_value,
    })
    cfg["background"].update({
        "v_fast_target": v_fast_target,
        "v_slow_target": v_slow_target,
        "n_fast_target": n_fast_target,
        "n_slow_target": n_slow_target,
        "t_fast_target": t_fast_target,
        "t_slow_target": t_slow_target,
        "b0_mag": b0_mag,
        "var_b_tot": var_b_tot,
        "var_v_par": var_v_par,
        "var_n_tot": var_n_tot,
        "var_t_tot": var_t_tot,
        "alfven_ratio_fast": alfven_ratio_fast,
        "alfven_ratio_slow": alfven_ratio_slow,
        "corr_vb_fast": corr_vb_fast,
        "corr_vb_slow": corr_vb_slow,
        "mag_comp_fast": mag_comp_fast,
        "mag_comp_slow": mag_comp_slow,
    })
    cfg["cir_shock"].update({
        "shock_width_pts": shock_width_pts,
        "cir_comp_width_pts": cir_comp_width_pts,
        "compression_ratio_shock": compression_ratio_shock,
        "si_tilt_deg": si_tilt_deg,
    })
    cfg["cme"].update({
        "fr_amp_max": fr_amp_max,
        "fr_dur_max_h": fr_dur_max_h,
        "fr_expansion_speed": fr_expansion_speed,
        "fr_density_dip": fr_density_dip,
        "fr_temp_dip": fr_temp_dip,
        "helicity": helicity,
        "theta_fr_deg": theta_fr_deg,
        "phi_fr_deg": phi_fr_deg,
        "front_curvature": front_curvature,
        "cme_v_jump_scale": cme_v_jump_scale,
        "gap_shock_cme_hours": gap_shock_cme_hours,
        "shock_cme_width_pts": shock_cme_width_pts,
        "cme_shock_efficiency": cme_shock_efficiency,
        "sheath_var_amp": sheath_var_amp,
        "sheath_lambda2": sheath_lambda2,
        "sheath_p_param": sheath_p_param,
        "cme_sheath_t_scale": cme_sheath_t_scale,
        "mc_var_quench": mc_var_quench,
        "phi_cme_deg": phi_cme_deg,
        "lambda_cme_deg": lambda_cme_deg,
        "half_width_cme_deg": half_width_cme_deg,
        "shock_width_ratio": shock_width_ratio,
    })
    cfg["hcs"].update({
        "hcs_width_pts": hcs_width_pts,
        "hps_width_pts": hps_width_pts,
        "hps_temp_dip": hps_temp_dip,
        "hcs_si_offset_h": hcs_si_offset_h,
    })

    st.title("SHIELD Multi-Scale Heliospheric Synthetic Testbed")
    st.markdown(
        "Generates multi-point synthetic time series combining analytical large-scale heliospheric structures "
        "(Parker spiral, localized CIRs, pressure-balanced HCS/HPS, expanding 3D Lundquist CMEs) with calibrated "
        "inertial-range multifractal turbulence and advective inter-node correlation."
    )
    st.markdown("---")

    if st.button("Run simulation", type="primary"):
        with st.spinner("Computing multi-point heliospheric background, turbulence, and transients..."):
            time_h, taus, used_seed, sim_data = run_simulation(cfg)
            st.session_state["sim_completed"] = True
            st.session_state["time_h"] = time_h
            st.session_state["taus"] = taus
            st.session_state["used_seed"] = used_seed
            st.session_state["sim_data"] = sim_data
            st.session_state["last_cfg"] = cfg

    if st.session_state.get("sim_completed", False):
        st.success(f"Simulation completed (master SeedSequence = {st.session_state['used_seed']}).")
        time_h = st.session_state["time_h"]
        taus = st.session_state["taus"]
        used_seed = st.session_state["used_seed"]
        sim_data = st.session_state["sim_data"]
        run_cfg = st.session_state["last_cfg"]
        t_break_min = run_cfg["simulation"]["t_break"] / 60.0
        f_break = 1.0 / run_cfg["simulation"]["t_break"]

        # Constellation geometry + Spatial correlation matrix side-by-side
        col_orb, col_corr = st.columns([1.2, 1.0])
        with col_orb:
            st.markdown("### Constellation geometry (ecliptic plane)")
            fig_orb, ax_orb = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"projection": "polar"})
            ax_orb.set_theta_zero_location("E")
            ax_orb.set_theta_direction(1)
            ax_orb.plot(0, 0, "o", markersize=14, color="gold", label="Sun")
            th = np.linspace(0, 2 * np.pi, 200)
            ax_orb.plot(th, np.ones_like(th), "k--", alpha=0.3)
            ax_orb.plot(0, 1.0, "o", markersize=9, color="blue", label="Earth")

            colors = cm.rainbow(np.linspace(0, 1, num_probes))
            for i in range(num_probes):
                ax_orb.plot(
                    np.radians(lon_probes[i]), r_probes[i], marker="D", markersize=6,
                    color=colors[i], markeredgecolor="black", label=f"Node {i+1}"
                )

            if run_cfg["flags"]["flux_rope"].lower() == "y":
                phi_c = np.radians(run_cfg["cme"]["phi_cme_deg"])
                hw_mc = np.radians(run_cfg["cme"]["half_width_cme_deg"])
                hw_sh = hw_mc * run_cfg["cme"]["shock_width_ratio"]
                r_f = max(r_probes) * 1.1
                ang_sh = np.linspace(phi_c - hw_sh, phi_c + hw_sh, 100)
                ang_mc = np.linspace(phi_c - hw_mc, phi_c + hw_mc, 100)
                ax_orb.fill_between(ang_sh, 0, r_f, color="blue", alpha=0.12, label="Shock/Sheath")
                ax_orb.fill_between(ang_mc, 0, r_f, color="red", alpha=0.22, label="CME (MC)")

            ax_orb.set_ylim(0, max(r_probes + [1.0]) * 1.35)
            ax_orb.set_yticks([0.5, 1.0, 1.5])
            ax_orb.set_yticklabels(["0.5 au", "1.0 au", "1.5 au"])
            ax_orb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize="x-small")
            fig_orb.subplots_adjust(bottom=0.22)
            st.pyplot(fig_orb)

        with col_corr:
            st.markdown("### Inter-node advective correlation matrix $C_{ij}$")
            fig_c, ax_c = plt.subplots(figsize=(5.0, 4.6))
            im = ax_c.imshow(sim_data["corr_matrix"], vmin=0.0, vmax=1.0, cmap="viridis")
            ax_c.set_xticks(range(num_probes))
            ax_c.set_yticks(range(num_probes))
            ax_c.set_xticklabels([f"N{i+1}" for i in range(num_probes)])
            ax_c.set_yticklabels([f"N{i+1}" for i in range(num_probes)])
            ax_c.set_title(r"$C_{ij}=\exp(-\Delta s_\perp/\lambda_\perp - |\Delta t_{\mathrm{adv}}|/\tau_c)$")
            plt.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)
            st.pyplot(fig_c)

        st.markdown("---")
        st.markdown("### Quick-look Physical Metrics")
        tabs_list = [f"Node {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.1f}°)" for i in range(num_probes)]
        probe_tabs = st.tabs(tabs_list)
        zeta4_th = float(sim_data["zeta_q_theory"][3])

        for i, tab in enumerate(probe_tabs):
            m = sim_data["metrics"][i]
            with tab:
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Mean proton beta <beta_p>", f"{m['mean_beta']:.3f}")
                    st.metric("Mean |B|", f"{m['mean_b']:.2f} nT")
                with c2:
                    st.metric("Cross-helicity sigma_c", f"{m['sigma_c']:+.3f}")
                    st.metric("Measured Alfvén ratio r_A", f"{m['r_alfven_meas']:.3f}")
                with c3:
                    st.metric("Mean |V|", f"{m['mean_v']:.1f} km/s")
                    st.metric("Mean density <n>", f"{m['mean_n']:.2f} cm^-3")
                with c4:
                    st.metric("Mean compressibility <C_B>", f"{m['mean_comp']:.3f}")
                    st.metric("zeta_4 (meas / theory)", f"{m['zeta_4_meas']:.2f} / {zeta4_th:.2f}")

                if m["dbm_tt_hours"] > 0.0 and np.isfinite(m["dbm_tt_hours"]):
                    st.info(
                        f"DBM forecast to 1 au: v0 = {m['dbm_v0']:.1f} km/s, w = {m['dbm_w']:.1f} km/s, "
                        f"gamma = {m['dbm_gamma']:.2e} km^-1 -> Transit time = {m['dbm_tt_hours']:.1f} h"
                    )

        st.markdown("---")
        st.markdown("### Simulation Output")
        probe_names = [f"Node {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.1f}°)" for i in range(num_probes)] + ["All nodes"]
        selected_probe = st.selectbox("Select node:", probe_names)

        tab_B, tab_V, tab_N, tab_T = st.tabs(["Magnetic field", "Velocity", "Density", "Temperature"])
        colors = cm.rainbow(np.linspace(0, 1, num_probes))

        with tab_B:
            if selected_probe == "All nodes":
                fig0, axs0 = plt.subplots(2, 2, figsize=(10, 7.5))
                for i in range(num_probes):
                    plot_timeseries(axs0[0, 0], time_h, sim_data["bx"][i], r"$B_x$", r"$B_x$ [nT]", True, color=colors[i], label=f"N{i+1}", alpha=0.8)
                    plot_timeseries(axs0[0, 1], time_h, sim_data["by"][i], r"$B_y$", r"$B_y$ [nT]", True, color=colors[i], label=f"N{i+1}", alpha=0.8)
                    plot_timeseries(axs0[1, 0], time_h, sim_data["bz"][i], r"$B_z$", r"$B_z$ [nT]", True, color=colors[i], label=f"N{i+1}", alpha=0.8)
                    plot_timeseries(axs0[1, 1], time_h, sim_data["b"][i], r"$|B|$", r"$|B|$ [nT]", False, color=colors[i], label=f"N{i+1}", alpha=0.8)
                plt.tight_layout()
                st.pyplot(fig0)
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                fig0, axs0 = plt.subplots(2, 2, figsize=(10, 7.5))
                cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                plot_timeseries(axs0[0, 0], time_h, sim_data["bx"][p_idx], r"$B_x$", r"$B_x$ [nT]", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plot_timeseries(axs0[0, 1], time_h, sim_data["by"][p_idx], r"$B_y$", r"$B_y$ [nT]", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plot_timeseries(axs0[1, 0], time_h, sim_data["bz"][p_idx], r"$B_z$", r"$B_z$ [nT]", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plot_timeseries(axs0[1, 1], time_h, sim_data["b"][p_idx], r"$|B|$", r"$|B|$ [nT]", False, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plt.tight_layout()
                st.pyplot(fig0)

                fig1, axs1 = plt.subplots(2, 2, figsize=(10, 7.5))
                f_p = sim_data["psd_freqs"][p_idx]
                plot_psd(axs1[0, 0], f_p, sim_data["psd_dir_b"][p_idx], sim_data["y_ref_b_53"][p_idx], sim_data["y_ref_b_1"][p_idx], "Trace PSD of B", r"PSD [$\mathrm{nT}^2\mathrm{Hz}^{-1}$]", run_cfg["flags"], f_break)
                plot_mag_compressibility(axs1[0, 1], f_p, sim_data["mag_comp"][p_idx], "Magnetic compressibility")
                plot_flatness(axs1[1, 0], taus, sim_data["flatness_b"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $B_z$")
                plot_zeta_q(axs1[1, 1], sim_data["q_values"], sim_data["zeta_q_b"][p_idx], sim_data["zeta_q_theory"], r"Scaling exponents $\zeta_q$ of $B_z$")
                plt.tight_layout()
                st.pyplot(fig1)

        with tab_V:
            if selected_probe == "All nodes":
                fig2, axs2 = plt.subplots(2, 2, figsize=(10, 7.5))
                for i in range(num_probes):
                    plot_timeseries(axs2[0, 0], time_h, sim_data["vx"][i], r"$V_x$", r"$V_x$ [km/s]", False, color=colors[i], label=f"N{i+1}", alpha=0.8)
                    plot_timeseries(axs2[0, 1], time_h, sim_data["vy"][i], r"$V_y$", r"$V_y$ [km/s]", True, color=colors[i], label=f"N{i+1}", alpha=0.8)
                    plot_timeseries(axs2[1, 0], time_h, sim_data["vz"][i], r"$V_z$", r"$V_z$ [km/s]", True, color=colors[i], label=f"N{i+1}", alpha=0.8)
                    plot_timeseries(axs2[1, 1], time_h, sim_data["v"][i], r"$|V|$", r"$|V|$ [km/s]", False, color=colors[i], label=f"N{i+1}", alpha=0.8)
                plt.tight_layout()
                st.pyplot(fig2)
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                fig2, axs2 = plt.subplots(2, 2, figsize=(10, 7.5))
                cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                plot_timeseries(axs2[0, 0], time_h, sim_data["vx"][p_idx], r"$V_x$", r"$V_x$ [km/s]", False, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plot_timeseries(axs2[0, 1], time_h, sim_data["vy"][p_idx], r"$V_y$", r"$V_y$ [km/s]", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plot_timeseries(axs2[1, 0], time_h, sim_data["vz"][p_idx], r"$V_z$", r"$V_z$ [km/s]", True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plot_timeseries(axs2[1, 1], time_h, sim_data["v"][p_idx], r"$|V|$", r"$|V|$ [km/s]", False, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                plt.tight_layout()
                st.pyplot(fig2)

                fig3, axs3 = plt.subplots(1, 3, figsize=(12, 3.8))
                f_p = sim_data["psd_freqs"][p_idx]
                plot_psd(axs3[0], f_p, sim_data["psd_dir_v"][p_idx], sim_data["y_ref_v_53"][p_idx], sim_data["y_ref_v_1"][p_idx], "Trace PSD of V", r"PSD [$(\mathrm{km/s})^2\mathrm{Hz}^{-1}$]", run_cfg["flags"], f_break)
                plot_flatness(axs3[1], taus, sim_data["flatness_v"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $V_z$")
                plot_zeta_q(axs3[2], sim_data["q_values"], sim_data["zeta_q_v"][p_idx], sim_data["zeta_q_theory"], r"Scaling exponents $\zeta_q$ of $V_z$")
                plt.tight_layout()
                st.pyplot(fig3)

        with tab_N:
            if selected_probe == "All nodes":
                fig4, ax4 = plt.subplots(figsize=(8, 4))
                for i in range(num_probes):
                    plot_timeseries(ax4, time_h, sim_data["n_density"][i], "Proton density (all nodes)", r"$n$ [$\mathrm{cm}^{-3}$]", color=colors[i], label=f"N{i+1}", alpha=0.8)
                plt.tight_layout()
                st.pyplot(fig4)
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                fig4, axs4 = plt.subplots(1, 3, figsize=(12, 3.8))
                cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                plot_timeseries(axs4[0], time_h, sim_data["n_density"][p_idx], "Proton density", r"$n$ [$\mathrm{cm}^{-3}$]", cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                f_p = sim_data["psd_freqs"][p_idx]
                plot_psd(axs4[1], f_p, sim_data["psd_rho"][p_idx], sim_data["y_ref_rho_53"][p_idx], sim_data["y_ref_rho_1"][p_idx], "PSD of density", r"PSD [$\mathrm{cm}^{-6}\mathrm{Hz}^{-1}$]", run_cfg["flags"], f_break)
                plot_flatness(axs4[2], taus, sim_data["flatness_rho"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $n$")
                plt.tight_layout()
                st.pyplot(fig4)

        with tab_T:
            if selected_probe == "All nodes":
                fig5, ax5 = plt.subplots(figsize=(8, 4))
                for i in range(num_probes):
                    plot_timeseries(ax5, time_h, sim_data["t_temperature"][i], "Proton temperature (all nodes)", r"$T$ [K]", is_log=True, color=colors[i], label=f"N{i+1}", alpha=0.8)
                plt.tight_layout()
                st.pyplot(fig5)
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1
                fig5, axs5 = plt.subplots(1, 3, figsize=(12, 3.8))
                cb, ht, sb = sim_data["cme_bounds"][p_idx], sim_data["hcs_time"][p_idx], sim_data["sheath_bounds"][p_idx]
                plot_timeseries(axs5[0], time_h, sim_data["t_temperature"][p_idx], "Proton temperature", r"$T$ [K]", is_log=True, cme_bounds=cb, hcs_time=ht, sheath_bounds=sb)
                f_p = sim_data["psd_freqs"][p_idx]
                plot_psd(axs5[1], f_p, sim_data["psd_t"][p_idx], sim_data["y_ref_t_53"][p_idx], sim_data["y_ref_t_1"][p_idx], "PSD of temperature", r"PSD [$\mathrm{K}^2\mathrm{Hz}^{-1}$]", run_cfg["flags"], f_break)
                plot_flatness(axs5[2], taus, sim_data["flatness_t"][p_idx], t_break_min, r"Flatness $\mathcal{F}(\tau)$ of $T$")
                plt.tight_layout()
                st.pyplot(fig5)

        st.markdown("---")
        st.markdown("### Export data")
        if selected_probe == "All nodes":
            st.info("Select a specific node above to export its time series.")
        else:
            p_idx = int(selected_probe.split(" ")[1]) - 1
            sim_b = st.checkbox("Magnetic field", value=True, key="exp_b")
            sim_v = st.checkbox("Velocity", value=True, key="exp_v")
            sim_n = st.checkbox("Density", value=True, key="exp_n")
            sim_t = st.checkbox("Temperature", value=True, key="exp_t")

            cols = [time_h]
            headers = ["Time [h]"]
            if sim_b:
                cols.extend([sim_data["bx"][p_idx], sim_data["by"][p_idx], sim_data["bz"][p_idx], sim_data["b"][p_idx]])
                headers.extend(["Bx [nT]", "By [nT]", "Bz [nT]", "|B| [nT]"])
            if sim_v:
                cols.extend([sim_data["vx"][p_idx], sim_data["vy"][p_idx], sim_data["vz"][p_idx], sim_data["v"][p_idx]])
                headers.extend(["Vx [km/s]", "Vy [km/s]", "Vz [km/s]", "|V| [km/s]"])
            if sim_n:
                cols.append(sim_data["n_density"][p_idx])
                headers.append("n [cm^-3]")
            if sim_t:
                cols.append(sim_data["t_temperature"][p_idx])
                headers.append("T [K]")

            if len(cols) > 1:
                out_arr = np.column_stack(cols)
                legend = "\n".join(f" {k+1}: {name}" for k, name in enumerate(headers))
                header_txt = (
                    f"SHIELD Synthetic Heliospheric Model - Export\n"
                    f"Node: {p_idx+1} | r = {r_probes[p_idx]:.2f} au | lon = {lon_probes[p_idx]:.2f} deg\n"
                    f"Master SeedSequence: {used_seed}\n"
                    f"{'-'*50}\nColumns:\n{legend}"
                )
                buf = io.StringIO()
                np.savetxt(buf, out_arr, fmt="%.6f", header=header_txt, comments="# ")
                st.download_button(
                    label=f"Download txt ({out_arr.shape[1]} columns)",
                    data=buf.getvalue(),
                    file_name=f"shield_node_{p_idx+1}_{r_probes[p_idx]:.2f}au.txt",
                    mime="text/plain",
                )


if __name__ == "__main__":
    main()
