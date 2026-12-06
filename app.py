import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import time
import io
import scipy.special as sp
import scipy.signal as signal
from scipy.optimize import fsolve

st.set_page_config(page_title="SHIELD Multi-Scale Heliospheric Model", layout="wide")

# ===============================
# == 1. MATHEMATICAL FUNCTIONS ==
# ===============================

def generate_p_model(n_points, p, seed):
    """Intermittency function (p-model)"""
    rng = np.random.RandomState(seed)
    cascade = np.ones(n_points)
    n_steps = int(np.log2(n_points))

    for i in range(n_steps):
        n_segments = 2**i
        segment_len = n_points // n_segments

        for j in range(n_segments):
            if rng.rand() > 0.5:
                m1, m2 = 2.0 * p, 2.0 * (1.0 - p)
            else:
                m1, m2 = 2.0 * (1.0 - p), 2.0 * p

            start_idx = j * segment_len
            mid_idx = start_idx + segment_len // 2
            end_idx = start_idx + segment_len

            cascade[start_idx:mid_idx] *= m1
            cascade[mid_idx:end_idx] *= m2

    return cascade

def shape_component(n_points, dt, f_break, p_param, variance, seed, pos_freqs, has_break):
    """Spectral shaping function"""
    cascade_measure = generate_p_model(n_points, p_param, seed)
    rng = np.random.RandomState(seed)
    gaussian_noise = rng.randn(n_points)
    intermittent_noise = gaussian_noise * np.sqrt(cascade_measure)

    # Theoretical spectrum
    p_f = np.zeros(n_points)
    if has_break == 1:
        idx_inj = np.where(pos_freqs < f_break)[0]
        idx_inr = np.where(pos_freqs >= f_break)[0]
        if len(idx_inj) > 0:
            p_f[idx_inj] = pos_freqs[idx_inj]**(-1.0)
        if len(idx_inr) > 0:
            p_f[idx_inr] = (f_break**(-1.0)) * (pos_freqs[idx_inr]/f_break)**(-5.0/3.0)
    else:
        p_f[1:] = pos_freqs[1:]**(-5.0/3.0)

    fft_noise = np.fft.fft(intermittent_noise)
    fft_shaped = fft_noise * np.sqrt(p_f)
    fft_shaped[0] = 0.0

    comp_time = np.real(np.fft.ifft(fft_shaped))
    comp_time = comp_time * (np.sqrt(variance) / np.std(comp_time))

    return comp_time - np.mean(comp_time)

def calculate_probe_metrics(dt, n_points, b, bz, vx, vz, v, n_density, t_temperature, magnetic_compressibility, cme_mask, r_au, flux_rope, gamma):
    """Physical metrics for each SHIELD probe, including the DBM for the prediction of the transit time to Earth (1 au)"""
    # 1. Plasma beta
    beta_profile = 3.4689e-5 * (n_density * t_temperature) / (b**2 + 1e-5)

    # 2. Alfvénicity
    width_hr = 1.0
    width = int(width_hr * 3600.0 / dt) + 1
    vaz = 21.81 * bz / np.sqrt(n_density)

    r_series = np.zeros(n_points - width + 1)

    for i in range(n_points - width + 1):
        window_x = vz[i : i + width]
        window_y = vaz[i : i + width]

        with np.errstate(invalid='ignore'):
            corr = np.corrcoef(window_x, window_y)[0, 1]
            r_series[i] = corr if not np.isnan(corr) else 0.0

    r_measured = np.mean(r_series)

    # 3. DBM transit time prediction
    if flux_rope.lower() == 'y' and np.any(cme_mask):
        v0_cme = np.mean(vx[cme_mask])
        w_bg = np.mean(vx[~cme_mask])

        r0_km = r_au * 1.496e8
        r_target_km = 1.0 * 1.496e8
        dist_to_go = r_target_km - r0_km

        def dbm_root(t):
            delta_v = v0_cme - w_bg
            drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
            return (w_bg * t + drag_term) - dist_to_go

        if dist_to_go > 0:
            t_guess = dist_to_go / v0_cme
            try:
                tt_seconds = fsolve(dbm_root, t_guess)[0]
                tt_hours = tt_seconds / 3600.0
            except:
                tt_hours = np.nan
        else:
            # If the probe is already at >= 1.0 au, no forecast is returned
            tt_hours = 0.0
    else:
        v0_cme, w_bg, gamma, tt_hours = np.nan, np.nan, np.nan, np.nan

    # Metrics
    metrics_dict = {
        'mean_beta': float(np.mean(beta_profile)),
        'r_measured': float(r_measured),
        'mean_b': float(np.mean(b)),
        'max_b': float(np.max(b)),
        'mean_v': float(np.mean(v)),
        'mean_n': float(np.mean(n_density)),
        'mean_t': float(np.mean(t_temperature)),
        'mean_comp': float(np.mean(magnetic_compressibility)) if magnetic_compressibility is not None else np.nan,
        'dbm_v0': float(v0_cme),
        'dbm_w': float(w_bg),
        'dbm_gamma': float(gamma),
        'dbm_tt_hours': float(tt_hours)
    }

    return metrics_dict

# =======================
# == 2. USER INTERFACE ==
# =======================

# Orbital data Loading
@st.cache_data
def load_orbit_data():
    try:
        return np.loadtxt("shield_9_constellation_orbits.txt", skiprows=1)
    except FileNotFoundError:
        st.error("Error: SHIELD constellation orbit file not found!")
        st.stop()

orbit_data = load_orbit_data()

# Number of probes
num_columns = orbit_data.shape[1]
num_probes = (num_columns - 1) // 2

# Navigation
app_page = st.sidebar.radio("📌 Navigation", ["Simulator", "Help & Documentation"])
st.sidebar.markdown("---")

# Help page
if app_page == "Help & Documentation":
    st.title("📖 Help & Documentation")
    st.info("Documentation goes here...")
    st.stop()

# Main switches (flags)
st.sidebar.title("🛰 Constellation dynamics")
sim_day = st.sidebar.slider("Mission day (orbit position)", 1, int(len(orbit_data)), 1, help=f"Selects the exact orbital geometry of the {num_probes}-probe constellation for this run")
r_probes = [orbit_data[sim_day - 1, 1 + 2*i] for i in range(num_probes)]
lon_probes = [orbit_data[sim_day - 1, 2 + 2*i] for i in range(num_probes)]

st.sidebar.markdown("---")

st.sidebar.title("🌀 MHD Parameters")
st.sidebar.markdown("---")

# Main switches (flags)
include_shock = st.sidebar.radio("Include CIR shock (slow -> fast)?", ['y', 'n'], horizontal=True, help="Simulates a Corotating Interaction Region (CIR) created by the impact of a fast solar wind stream interacting with a slow one")
wind_type = 'f'
if include_shock == 'n':
    wind_type = st.sidebar.radio("Background solar wind type", ['Fast', 'Slow'], horizontal=True, help="Selects the background solar wind type (fast, tenuous, and Alfvénic, or slow, dense, and more compressible)")

flux_rope = st.sidebar.radio("Include CME flux rope?", ['y', 'n'], horizontal=True, help="Injects a Coronal Mass Ejection (CME) modeled as a magnetic flux rope into the time series")
include_hcs = st.sidebar.radio("Include HCS crossing?", ['y', 'n'], horizontal=True, help="Simulates the crossing of the Heliospheric Current Sheet (HCS), resulting in a magnetic polarity inversion and density enhancement")

st.sidebar.markdown("---")

# Expander: global and simulation parameters
with st.sidebar.expander("⚙️ Simulation setup", expanded=False):
    n_points = st.selectbox("Time series # points", [2048, 4096, 8192, 16384, 32768], index=2, help="Total number of simulation points (must be a power of 2 to optimize the FFT algorithm)")
    dt = st.number_input("Sampling time [s]", value=60.0, help="Temporal resolution (sampling time) of the simulated data in seconds")
    p_param = st.slider("Intermittency level (p-model)", 0.5, 0.9, 0.72, step=0.01, help="Intermittency model parameter: values close to 1 indicate highly intermittent turbulence, while 0.5 indicates no intermittency")
    t_break = st.number_input("Spectral break [s]", value=3600.0, help="Time scale separating the injection region from the inertial range")

    use_fixed_seed = st.radio("Use fixed master seed?", ['y', 'n'], index=1, horizontal=True, help="Fixes the random number generator to reproduce the exact same time series in subsequent runs")
    fixed_seed_value = 0
    if use_fixed_seed == 'y':
        fixed_seed_value = st.number_input("Master seed value", value=0, step=1, help="Integer value of the master seed")

# Expander: background solar wind
with st.sidebar.expander("💨 Background solar wind @ 1 au", expanded=False):
    v_fast_target = st.slider("Fast wind bulk speed [km/s]", 500.0, 1000.0, 800.0, step=10.0, help="Average bulk speed of the fast solar wind stream")
    v_slow_target = st.slider("Slow wind bulk speed [km/s]", 300.0, 500.0, 400.0, step=10.0, help="Average bulk speed of the slow solar wind stream")
    n_fast_target = st.number_input("Fast wind plasma density [cm⁻³]", value=3.0, help="Average proton density in the fast solar wind stream")
    n_slow_target = st.number_input("Slow wind plasma density [cm⁻³]", value=10.0, help="Average proton density in the slow solar wind stream")
    t_fast_target = st.number_input("Fast wind plasma temperature [K]", value=250000.0, help="Average plasma temperature in the fast solar wind stream")
    t_slow_target = st.number_input("Slow wind plasma temperature [K]", value=50000.0, help="Average plasma temperature in the slow solar wind stream")
    b0_mag = st.number_input("Mean magnetic field [nT]", value=7.5, help="Average intensity of the background Interplanetary Magnetic Field (IMF)")
    var_b_tot = st.number_input("Total variance of magnetic field fluctuations [nT²]", value=9.0, help="Total energy of the turbulent magnetic field fluctuations")
    var_v_tot = st.number_input("Total variance of velocity field fluctuations [(km/s)²]", value=600.0, help="Total energy of the turbulent velocity field fluctuations")
    var_n_tot = st.number_input("Variance of plasma density fluctuations [cm⁻⁶]", value=1.0, help="Variance of the proton density fluctuations")
    var_t_tot = st.number_input("Variance of plasma temperature fluctuations [K²]", value=4.0e8, format="%.1e", help="Variance of the plasma temperature fluctuations")

    st.markdown("**Turbulence properties**")
    r_fast = st.slider("Fast wind Alfvénicity", 0.0, 1.0, 0.9, step=0.05, help="Correlation degree between velocity and magnetic field fluctuations in the fast solar wind stream (1 = pure Alfvén modes)")
    r_slow = st.slider("Slow wind Alfvénicity", 0.0, 1.0, 0.3, step=0.05, help="Correlation degree between velocity and magnetic field fluctuations in the slow solar wind stream (0 = pure compressive modes)")
    mag_comp_fast = st.slider("Fast wind magnetic compressibility", 0.0, 1.0, 0.1, step=0.05, help="Magnetic compressibility in the fast solar wind stream (low values indicate primarily 2D turbulence)")
    mag_comp_slow = st.slider("Slow wind magnetic compressibility", 0.0, 1.0, 0.8, step=0.05, help="Magnetic compressibility in the slow solar wind stream (values close to 1 indicate primarily slab turbulence)")

# Expander: CIR shock dynamics
with st.sidebar.expander("⚡ Corotating Interaction Region (CIR) @ 1 au", expanded=False):
    shock_width_pts = st.number_input("Stream transition width [# points]", value=360.0, help="Extent in points of the velocity transition from slow to fast wind")
    compression_ratio_shock = st.number_input("CIR shock compression ratio", value=2.5, help="Amplification factor for density and magnetic field across the CIR shock wave")

# Expander: CME dynamics
with st.sidebar.expander("💥 Coronal Mass Ejection (CME) @ 1 au", expanded=False):
    fr_amp_max = st.number_input("Maximum amplitude of the CME magnetic field [nT]", value=5.0, help="Magnetic field strength at the center of the CME")
    fr_dur_max_h = st.number_input("CME maximum duration [h]", value=15.0, help="Total transit duration if the CME is crossed perfectly along its center")
    fr_expansion_speed = st.number_input("CME radial expansion speed [km/s]", value=40.0, help="Internal expansion speed of the CME (generates the classic sawtooth profile)")
    fr_density_dip = st.slider("CME density drop (fraction)", 0.1, 1.0, 0.4, help="Fraction of plasma density dip inside the CME (typically more tenuous than the surrounding wind)")
    fr_temp_dip = st.slider("CME temperature drop (fraction)", 0.1, 1.0, 0.4, help="Fraction of plasma temperature dip inside the CME (which expands and cools)")

    st.markdown("**Internal flux rope & shock parameters**")
    theta_fr_deg = st.number_input("Flux rope tilt angle (theta) [deg]", value=90.0, help="Tilt of the CME flux rope cylinder axis (90° = axis in the YZ plane perpendicular to the radial direction)")
    phi_fr_deg = st.number_input("Flux rope azimuthal angle (phi) [deg]", value=90.0, help="Azimuthal orientation of the CME flux rope axis")
    asymmetry_factor = st.number_input("Flux rope magnetic asymmetry factor", value=0.0, help="Simulates the asymmetric compression on the CME front (0 = ideal symmetric model, >1 = stronger field at the leading edge)")
    cme_v_jump_scale = st.number_input("CME shock velocity jump scale [km/s]", value=80.0, help="Magnitude of the radial velocity jump at the CME-driven shock wave")
    gap_shock_cme_hours = st.number_input("Time gap between shock and CME [h]", value=3.0, help="Time gap between the CME-driven shock wave passage and the entry into the CME flux rope")
    shock_cme_width_pts = st.number_input("CME shock transition width [# points]", value=2.0, help="Steepness of the CME-driven shock transition in data points")
    cme_shock_efficiency = st.slider("CME shock driving efficiency", 0.0, 1.5, 0.6, step=0.1, help="Factor linking the CME magnetic strength to the compression ratio of the preceding shock")

    st.markdown("**CME sheath region**")
    cme_sheath_n_scale = st.number_input("Sheath density fluctuation scale", value=2.0, help="Amplification factor of density fluctuations in the CME turbulent sheath")
    cme_sheath_t_scale = st.number_input("Sheath bulk heating factor", value=1.5, help="Multiplicative factor for the average heating of the compressed plasma in the CME turbulent sheath")
    cme_sheath_t_fluct_scale = st.number_input("Sheath thermal fluctuation amplitude [K]", value=50000.0, help="Amplitude of the thermal noise added in the CME sheath region")
    cme_sheath_v_par_scale = st.number_input("Sheath parallel velocity turbulence [km/s]", value=40.0, help="Level of longitudinal kinematic noise added to the CME sheath")
    cme_sheath_v_perp_scale = st.number_input("Sheath transverse velocity turbulence [km/s]", value=20.0, help="Level of transverse kinematic noise (flow deflections) added to the CME sheath")

    st.markdown("**CME impact geometry**")
    phi_cme_deg = st.number_input("CME longitude (w/r the Sun-Earth direction) [deg]", value=5.0, help="Longitudinal propagation direction of the CME in the ecliptic plane")
    lambda_cme_deg = st.number_input("CME latitude (elevation w/r the ecliptic plane) [deg]", value=3.0, help="Latitudinal propagation direction of the CME (elevation from the ecliptic plane)")
    half_width_cme_deg = st.number_input("CME width [deg]", value=30.0, help="Angular half-width of the CME (used to calculate the impact parameter with the spacecraft)")

# Expander: HCS dynamics
with st.sidebar.expander("〰️ Heliospheric Current Sheet (HCS) @ 1 au", expanded=False):
    hcs_width_pts = st.number_input("HCS transition width [# points]", value=30.0, help="Number of points over which the magnetic field rotation and polarity inversion occur")
    hps_density_peak = st.number_input("Heliospheric Plasma Sheet (HPS) density peak [cm⁻³]", value=15.0, help="Maximum plasma density peak that typically characteristic of HPS")
    hps_temp_dip = st.slider("HPS temperature dip (fraction)", 0.1, 0.9, 0.5, help="Temperature reduction at the center of the HPS corresponding to the density increase (for pressure balance)")

# Dynamic Dictionary
cfg = {
    'probe': {'r_au': r_probes, 'phi_probe_deg': lon_probes, 'lambda_probe_deg': [0.0] * num_probes},
    'flags': {'include_shock': include_shock, 'wind_type': wind_type, 'flux_rope': flux_rope, 'include_hcs': include_hcs},
	'simulation': {'n_points': n_points, 'dt': dt, 'p_param': p_param, 't_break': t_break, 'use_fixed_seed': use_fixed_seed, 'fixed_seed_value': fixed_seed_value},
    'background': {
        'v_fast_target': v_fast_target, 'v_slow_target': v_slow_target, 'n_fast_target': n_fast_target, 'n_slow_target': n_slow_target, 't_fast_target': t_fast_target, 't_slow_target': t_slow_target,
        'b0_mag': b0_mag, 'var_b_tot': var_b_tot, 'var_v_tot': var_v_tot, 'var_n_tot': var_n_tot, 'var_t_tot': var_t_tot,
        'r_fast': r_fast, 'r_slow': r_slow, 'mag_comp_fast': mag_comp_fast, 'mag_comp_slow': mag_comp_slow, 'omega_sun': 2.7e-6
    },
    'cir_shock': {'shock_width_pts': shock_width_pts, 'compression_ratio_shock': compression_ratio_shock},
    'cme': {
        'fr_amp_max': fr_amp_max, 'fr_dur_max_h': fr_dur_max_h, 'fr_expansion_speed': fr_expansion_speed, 'fr_density_dip': fr_density_dip, 'fr_temp_dip': fr_temp_dip,
        'theta_fr_deg': theta_fr_deg, 'phi_fr_deg': phi_fr_deg, 'asymmetry_factor': asymmetry_factor,
        'cme_v_jump_scale': cme_v_jump_scale, 'gap_shock_cme_hours': gap_shock_cme_hours, 'shock_cme_width_pts': shock_cme_width_pts, 'cme_shock_efficiency': cme_shock_efficiency,
        'cme_sheath_n_scale': cme_sheath_n_scale, 'cme_sheath_t_scale': cme_sheath_t_scale, 'cme_sheath_t_fluct_scale': cme_sheath_t_fluct_scale, 'cme_sheath_v_par_scale': cme_sheath_v_par_scale, 'cme_sheath_v_perp_scale': cme_sheath_v_perp_scale,
        'lambda_cme_deg': lambda_cme_deg, 'phi_cme_deg': phi_cme_deg, 'half_width_cme_deg': half_width_cme_deg
    },
    'hcs': {'hcs_width_pts': hcs_width_pts, 'hps_density_peak': hps_density_peak, 'hps_temp_dip': hps_temp_dip}
}

# =============================
# == 3. COMPUTATIONAL ENGINE ==
# =============================

def run_simulation(cfg):
    sim = cfg['simulation']
    bg = cfg['background']
    flg = cfg['flags']
    prb = cfg['probe']

    n_points = sim['n_points']
    dt = sim['dt']
    p_param = sim['p_param']
    f_break = 1.0 / sim['t_break']

    r_probes = prb['r_au']
    lon_probes = prb['phi_probe_deg']
    lat_probes = prb['lambda_probe_deg']
    num_probes = len(r_probes)

    n_tau = max(1, int(np.log2(n_points)) - 1)
    tau = 2**np.arange(n_tau)
    tau_minutes = tau * (dt / 60.0)

    n_half = n_points // 2
    freqs = np.fft.fftfreq(n_points, d=dt)
    pos_freqs = np.abs(freqs)
    pos_freqs[0] = pos_freqs[1]

    plot_freqs = pos_freqs[1:n_half]
    idx_break = np.where(plot_freqs >= f_break)[0][0] if len(np.where(plot_freqs >= f_break)[0]) > 0 else 10
    window_end = min(idx_break + 10, n_half - 3)
    y_ref_53 = plot_freqs**(-5.0/3.0)
    y_ref_1 = plot_freqs**(-1.0)

    norm_fft = lambda x: np.fft.fft(x - np.mean(x)) / n_points

    au_to_km = 1.495978707e8
    t_array = np.arange(n_points)
    time_hours = t_array * dt / 3600.0
    time_sec = t_array * dt

    if sim['use_fixed_seed'] == 'y':
        master_seed = int(sim['fixed_seed_value'])
    else:
        master_seed = int(time.time())

    cme_mask_probes = []
    cme_bounds_probes = []
    hcs_time_probes = []
    sheath_bounds_probes = []
    vx_probes = []
    vy_probes = []
    vz_probes = []
    v_sw_probes = []
    n_density_probes = []
    t_temperature_probes = []
    bx_probes = []
    by_probes = []
    bz_probes = []
    b_probes = []

    psd_com_b_probes = []
    psd_dir_b_probes = []
    psd_dir_v_probes = []
    psd_rho_probes = []
    psd_t_probes = []
    mag_comp_probes = []
    flatness_b_probes = []
    flatness_v_probes = []
    flatness_rho_probes = []
    flatness_t_probes = []

    y_ref_b_53_probes = []
    y_ref_b_1_probes = []
    y_ref_v_53_probes = []
    y_ref_v_1_probes = []
    y_ref_rho_53_probes = []
    y_ref_rho_1_probes = []
    y_ref_t_53_probes = []
    y_ref_t_1_probes = []

    metrics_list_probes = []

    # Large-scale background solar wind at 1 au
    v_fast = np.zeros(n_points)
    shock_idx = -1

    v_avg_est = (bg['v_slow_target'] + bg['v_fast_target']) / 2.0
    delays_est = []
    for i in range(num_probes):
        dR_km = (1.0 - r_probes[i]) * au_to_km
        dt_R = dR_km / v_avg_est
        lon_wrapped_est = (lon_probes[i] + 180) % 360 - 180
        dt_L = np.radians(lon_wrapped_est) / bg['omega_sun']
        delays_est.append(dt_R - dt_L)
    mid_delay = (np.max(delays_est) + np.min(delays_est)) / 2.0

    if flg['include_shock'].lower() == 'y':
        shock_time_sec = (n_points * dt) / 2.0 - mid_delay
        shock_idx = shock_time_sec / dt

        v_fast = 0.5 * (1.0 + np.tanh((t_array - shock_idx) / cfg['cir_shock']['shock_width_pts']))
    else:
        v_fast[:] = 1.0 if flg['wind_type'].lower() == 'fast' else 0.0

    v_slow = 1.0 - v_fast

    v_sw_profile = bg['v_slow_target'] * v_slow + bg['v_fast_target'] * v_fast
    r_profile = bg['r_slow'] * v_slow + bg['r_fast'] * v_fast
    mag_comp_profile = bg['mag_comp_slow'] * v_slow + bg['mag_comp_fast'] * v_fast
    n_profile = bg['n_slow_target'] * v_slow + bg['n_fast_target'] * v_fast
    t_profile = bg['t_slow_target'] * v_slow + bg['t_fast_target'] * v_fast

    # Fast solar wind properties
    var_b_par_f = bg['mag_comp_fast'] * bg['var_b_tot']
    var_b_perp_f = (1.0 - bg['mag_comp_fast']) * bg['var_b_tot'] / 2.0

    # Slow solar wind properties
    var_b_par_s = bg['mag_comp_slow'] * bg['var_b_tot']
    var_b_perp_s = (1.0 - bg['mag_comp_slow']) * bg['var_b_tot'] / 2.0

    scale_v = np.sqrt(bg['var_v_tot'] / bg['var_b_tot'])

    # HCS/HPS at 1 au
    hcs_profile = np.ones(n_points)
    hcs_idx = -1

    if flg['include_hcs'].lower() == 'y':
        hcs_cfg = cfg['hcs']
        hcs_time_sec = (n_points * dt) / 2.0 - mid_delay
        hcs_idx = hcs_time_sec / dt
        hcs_time_h = hcs_idx * dt / 3600.0

        hcs_profile = -1.0 * np.tanh((t_array - hcs_idx) / hcs_cfg['hcs_width_pts'])

        hps_exp = np.exp(-((t_array - hcs_idx) / (hcs_cfg['hcs_width_pts'] * 1.5))**2)
        n_profile += hcs_cfg['hps_density_peak'] * hps_exp
        t_profile -= (t_profile * (1.0 - hcs_cfg['hps_temp_dip'])) * hps_exp

    # Setup of the CME at 1 au and the Drag-Based Model (DBM) kinematics
    t_center_1au_sec = (n_points * dt) / 2.0 # CME exactly in the middle of the simulated time series at 1 au

    if flg['flux_rope'].lower() == 'y':
        cme_cfg = cfg['cme']
        rng_drag = np.random.RandomState(master_seed + 3)

        # Background solar wind bulk speed at 1 au in the middle of the time series
        idx_center = int(n_points / 2)
        fr_dur_max_pts = int((cme_cfg['fr_dur_max_h'] * 3600.0) / dt)
        half_window = fr_dur_max_pts // 2

        idx_start = max(0, idx_center - half_window)
        idx_end = min(n_points, idx_center + half_window)

        w_bg_1au = np.mean(v_sw_profile[idx_start:idx_end])

        # CME magnetic field strength and shock at 1 au
        cme_strength_1au = cme_cfg['fr_amp_max'] / bg['b0_mag']
        cr_shock_cme_1au = np.clip(1.2 + (cme_strength_1au * cme_cfg['cme_shock_efficiency']), a_min=None, a_max=3.5)

        # CME and CME-driven shock arrival times at 1 au
        cme_start_sec_1au = t_center_1au_sec - (cme_cfg['fr_dur_max_h'] * 3600.0 / 2.0)
        shock_cme_sec_1au = cme_start_sec_1au - (cme_cfg['gap_shock_cme_hours'] * 3600.0)

        # Analytical derivation of the CME propagation speed
        v_jump_1au = (cr_shock_cme_1au - 1.0) * cme_cfg['cme_v_jump_scale']
        v0_cme = w_bg_1au + v_jump_1au

        # Flare onset time
        t_transit_1au_sec = (1.0 * au_to_km) / v0_cme
        cme_launch_sec_global = shock_cme_sec_1au - t_transit_1au_sec
        cme_launch_idx_global = int(cme_launch_sec_global / dt)

        # Statistical drag parameters from the literature
        mean_drag_fast, std_drag_fast = 1.39e-7, 0.45e-7
        mean_drag_slow, std_drag_slow = 0.67e-7, 0.12e-7

        if flg['include_shock'].lower() == 'y':
            gamma = rng_drag.normal((mean_drag_fast + mean_drag_slow) / 2.0, (std_drag_fast + std_drag_slow) / 2.0)
        else:
            if flg['wind_type'].lower() == 'fast':
                gamma = rng_drag.normal(mean_drag_fast, std_drag_fast)
            else:
                gamma = rng_drag.normal(mean_drag_slow, std_drag_slow)
    else:
        v0_cme, w_bg_1au, gamma = np.nan, np.nan, np.nan
        cme_launch_idx_global = -1

    # Back-projection of the large-scale background solar wind at 1 au on the SHIELD probes
    for i in range(num_probes):
        cme_mask_i = np.zeros(n_points, dtype=bool)
        cme_bounds_h_i = None
        hcs_time_h_i = None
        sheath_bounds_h_i = None

        r_au_i = r_probes[i]
        lon_rad_i = np.radians(lon_probes[i])

        # 1. Radial shift
        delta_r_km = (1.0 - r_au_i) * au_to_km
        shift_rad_sec = delta_r_km / v_avg_est

        # 2. Co-rotating (longitudinal) shift
        lon_wrapped_i = (lon_probes[i] + 180) % 360 - 180
        shift_lon_sec = np.radians(lon_wrapped_i) / bg['omega_sun']

        # Exact linear mapping of the local probe time to the 1 AU reference frame
        probe_time_sec = time_sec - shift_rad_sec + shift_lon_sec

        # Exact analytical evaluation
        if flg['include_shock'].lower() == 'y':
            v_fast_i = 0.5 * (1.0 + np.tanh((probe_time_sec / dt - shock_idx) / cfg['cir_shock']['shock_width_pts']))
        else:
            v_fast_i = np.ones(n_points) if flg['wind_type'].lower() == 'fast' else np.zeros(n_points)

        v_slow_i = 1.0 - v_fast_i

        v_sw_profile_i = bg['v_slow_target'] * v_slow_i + bg['v_fast_target'] * v_fast_i
        r_profile_i = bg['r_slow'] * v_slow_i + bg['r_fast'] * v_fast_i
        mag_comp_profile_i = bg['mag_comp_slow'] * v_slow_i + bg['mag_comp_fast'] * v_fast_i
        n_profile_i = bg['n_slow_target'] * v_slow_i + bg['n_fast_target'] * v_fast_i
        t_profile_i = bg['t_slow_target'] * v_slow_i + bg['t_fast_target'] * v_fast_i

        if flg['include_hcs'].lower() == 'y':
            hcs_cfg = cfg['hcs']
            hps_exp_i = np.exp(-((probe_time_sec / dt - hcs_idx) / (hcs_cfg['hcs_width_pts'] * 1.5))**2)
            n_profile_i += hcs_cfg['hps_density_peak'] * hps_exp_i
            t_profile_i -= (t_profile_i * (1.0 - hcs_cfg['hps_temp_dip'])) * hps_exp_i

        base_seed_i = master_seed + (i * 100)

        # Fast solar wind turbulence at the SHIELD probes
        db_par_f_i = shape_component(n_points, dt, f_break, p_param, var_b_par_f, base_seed_i + 4, pos_freqs, 1)
        db_perp1_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 5, pos_freqs, 1)
        db_perp2_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 6, pos_freqs, 1)
        dn_par_f_i = shape_component(n_points, dt, f_break, p_param, var_b_par_f, base_seed_i + 7, pos_freqs, 1)
        dn_perp1_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 8, pos_freqs, 1)
        dn_perp2_f_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_f, base_seed_i + 9, pos_freqs, 1)

        # Slow solar wind turbulence at the SHIELD probes
        db_par_s_i = shape_component(n_points, dt, f_break, p_param, var_b_par_s, base_seed_i + 10, pos_freqs, 0)
        db_perp1_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 11, pos_freqs, 0)
        db_perp2_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 12, pos_freqs, 0)
        dn_par_s_i = shape_component(n_points, dt, f_break, p_param, var_b_par_s, base_seed_i + 13, pos_freqs, 0)
        dn_perp1_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 14, pos_freqs, 0)
        dn_perp2_s_i = shape_component(n_points, dt, f_break, p_param, var_b_perp_s, base_seed_i + 15, pos_freqs, 0)

        # Mixing fast/slow solar wind turbulence at the SHIELD probes
        db_par_i = db_par_f_i * np.sqrt(v_fast_i) + db_par_s_i * np.sqrt(v_slow_i)
        db_perp1_i = db_perp1_f_i * np.sqrt(v_fast_i) + db_perp1_s_i * np.sqrt(v_slow_i)
        db_perp2_i = db_perp2_f_i * np.sqrt(v_fast_i) + db_perp2_s_i * np.sqrt(v_slow_i)

        dn_par_i = dn_par_f_i * np.sqrt(v_fast_i) + dn_par_s_i * np.sqrt(v_slow_i)
        dn_perp1_i = dn_perp1_f_i * np.sqrt(v_fast_i) + dn_perp1_s_i * np.sqrt(v_slow_i)
        dn_perp2_i = dn_perp2_f_i * np.sqrt(v_fast_i) + dn_perp2_s_i * np.sqrt(v_slow_i)

        d_rho_f_i = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], base_seed_i + 16, pos_freqs, 1)
        d_rho_s_i = shape_component(n_points, dt, f_break, p_param, bg['var_n_tot'], base_seed_i + 17, pos_freqs, 0)
        d_rho_fluct_i = d_rho_f_i * np.sqrt(v_fast_i) + d_rho_s_i * np.sqrt(v_slow_i)

        d_t_f_i = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], base_seed_i + 18, pos_freqs, 1)
        d_t_s_i = shape_component(n_points, dt, f_break, p_param, bg['var_t_tot'], base_seed_i + 19, pos_freqs, 0)
        d_t_fluct_i = d_t_f_i * np.sqrt(v_fast_i) + d_t_s_i * np.sqrt(v_slow_i)

        dv_par_i = scale_v * (r_profile_i * db_par_i + np.sqrt(1.0 - r_profile_i**2) * dn_par_i)
        dv_perp1_i = scale_v * (r_profile_i * db_perp1_i + np.sqrt(1.0 - r_profile_i**2) * dn_perp1_i)
        dv_perp2_i = scale_v * (r_profile_i * db_perp2_i + np.sqrt(1.0 - r_profile_i**2) * dn_perp2_i)

        # Scaling factors
        scale_r2_i = (1.0 / r_au_i)**2
        scale_r1_i = (1.0 / r_au_i)
        scale_t_i = (1.0 / r_au_i)**0.8

        # Parker's spiral angle at the SHIELD probes
        r_km_i = r_au_i * au_to_km
        psi_i = np.arctan((bg['omega_sun'] * r_km_i) / v_sw_profile_i)

        b0_x_i = bg['b0_mag'] * np.cos(psi_i) * scale_r2_i
        b0_y_i = bg['b0_mag'] * np.sin(psi_i) * scale_r1_i
        b0_z_i = np.zeros(n_points)

        u_par_x_i, u_par_y_i = np.cos(psi_i), np.sin(psi_i)
        u_p1_x_i, u_p1_y_i = -np.sin(psi_i), np.cos(psi_i)

        # Large-scale background solar wind and turbulence scaling
        n_profile_i *= scale_r2_i
        t_profile_i *= scale_t_i

        db_par_i *= scale_r2_i
        db_perp1_i *= scale_r1_i
        db_perp2_i *= scale_r1_i
        d_rho_fluct_i *= scale_r2_i
        d_t_fluct_i *= scale_t_i

        bx_tmp_i = b0_x_i + db_perp1_i * u_p1_x_i
        by_tmp_i = b0_y_i + db_perp1_i * u_p1_y_i
        bz_tmp_i = b0_z_i + db_perp2_i * 1.0

        b_tmp_mag_i = np.sqrt(bx_tmp_i**2 + by_tmp_i**2 + bz_tmp_i**2)
        b_target_i = np.sqrt(b0_x_i**2 + b0_y_i**2 + b0_z_i**2) + db_par_i

        bx_i = bx_tmp_i * (b_target_i / b_tmp_mag_i)
        by_i = by_tmp_i * (b_target_i / b_tmp_mag_i)
        bz_i = bz_tmp_i * (b_target_i / b_tmp_mag_i)

        vx_i = v_sw_profile_i + dv_par_i * u_par_x_i + dv_perp1_i * u_p1_x_i
        vy_i = dv_par_i * u_par_y_i + dv_perp1_i * u_p1_y_i
        vz_i = dv_perp2_i

        # Time shift of the 1 au CIR shock profile on the SHIELD probes
        if flg['include_shock'].lower() == 'y':
            cr_shock = cfg['cir_shock']['compression_ratio_shock']
            shock_profile_i = 1.0 * v_slow_i + cr_shock * v_fast_i

            by_i *= shock_profile_i
            bz_i *= shock_profile_i
            n_profile_i *= shock_profile_i
            t_profile_i *= shock_profile_i

        # Time shift of the 1 au HCS/HPS crossing profile on the SHIELD probes
        if flg['include_hcs'].lower() == 'y':
            hcs_profile_i = -1.0 * np.tanh((probe_time_sec / dt - hcs_idx) / cfg['hcs']['hcs_width_pts'])

            bx_i *= hcs_profile_i
            by_i *= hcs_profile_i

            zero_crossings = np.where(np.diff(np.sign(hcs_profile_i)))[0]
            if len(zero_crossings) > 0:
                hcs_time_h_i = time_hours[zero_crossings[0]]

        # DBM time propagation and CME generation on the SHIELD probes
        if flg['flux_rope'].lower() == 'y':
            r_target_km = r_au_i * au_to_km
            r_1au_km = 1.0 * au_to_km
            delta_r_cme_km = r_target_km - r_1au_km

            # Integrated analytical equation of the DBM
            def dbm_root(t):
                delta_v = v0_cme - w_bg_1au
                drag_term = np.sign(delta_v) * (1.0 / gamma) * np.log(1.0 + gamma * np.abs(delta_v) * t)
                return (w_bg_1au * t + drag_term) - np.abs(delta_r_cme_km)

            if np.abs(delta_r_cme_km) > 1000.0:
                t_guess = np.abs(delta_r_cme_km) / v0_cme
                try:
                    dt_flight_sec = fsolve(dbm_root, t_guess)[0]
                    shift_cme_sec = dt_flight_sec if delta_r_cme_km > 0 else -dt_flight_sec
                except:
                    shift_cme_sec = delta_r_cme_km / v0_cme
            else:
                shift_cme_sec = 0.0

            t_center_sec_i = t_center_1au_sec + shift_cme_sec

            # CME radial expansion on the SHIELD probes
            r_cme_1au = cme_cfg['fr_dur_max_h'] / 2.0
            r_cme_i = r_cme_1au * r_au_i
            fr_amp_max_i = cme_cfg['fr_amp_max'] * (1.0 / r_au_i)**1.5

            lambda_probe_i = np.radians(lat_probes[i])
            phi_probe_i = np.radians(lon_probes[i])
            lambda_cme = np.radians(cme_cfg['lambda_cme_deg'])
            phi_cme = np.radians(cme_cfg['phi_cme_deg'])

            cos_delta_i = np.sin(lambda_probe_i)*np.sin(lambda_cme) + np.cos(lambda_probe_i)*np.cos(lambda_cme)*np.cos(phi_probe_i - phi_cme)
            delta_angle_i = np.arccos(np.clip(cos_delta_i, -1.0, 1.0))
            half_width_cme = np.radians(cme_cfg['half_width_cme_deg'])

            impact_dist_i = (delta_angle_i / half_width_cme) * r_cme_i

            if impact_dist_i < r_cme_i:
                rope_half_i = np.sqrt(r_cme_i**2 - impact_dist_i**2)
                fr_dur_h_i = rope_half_i * 2.0
                fr_amp_i = fr_amp_max_i * (1.0 - (impact_dist_i/r_cme_i)**2)
            else:
                fr_dur_h_i = 0.0
                fr_amp_i = 0.0

            # 1. Definition of CME times
            cme_start_sec_i = t_center_sec_i - (fr_dur_h_i * 3600.0 / 2.0)
            cme_end_sec_i = t_center_sec_i + (fr_dur_h_i * 3600.0 / 2.0)
            cme_start_idx_i = int(cme_start_sec_i / dt)
            cme_end_idx_i = int(cme_end_sec_i / dt)

            gap_sec_i = (cme_cfg['gap_shock_cme_hours'] * 3600.0) * r_au_i
            shock_cme_time_sec_i = cme_start_sec_i - gap_sec_i
            shock_cme_idx_i = int(shock_cme_time_sec_i / dt)

            # 2. Global topological operators C^\infty
            # Sheath (from shock_cme_idx_i to cme_start_idx_i)
            fade_sheath = max(10.0, cme_cfg['shock_cme_width_pts'] * 2.0)
            Xi_sheath = 0.5 * (np.tanh((t_array - shock_cme_idx_i) / cme_cfg['shock_cme_width_pts']) -
                               np.tanh((t_array - cme_start_idx_i) / fade_sheath))

            # Magnetic Cloud (from cme_start_idx_i to cme_end_idx_i)
            fade_mc = max(10.0, (fr_dur_h_i * 3600.0 / dt) * 0.05)
            Xi_mc = 0.5 * (np.tanh((t_array - cme_start_idx_i) / fade_mc) -
                           np.tanh((t_array - cme_end_idx_i) / fade_mc))

            # 3. Thermodynamics
            b_bg_local_i = np.sqrt(b0_x_i**2 + b0_y_i**2 + b0_z_i**2) + 1e-5
            shock_lateral_decay = np.exp(-0.5 * (impact_dist_i / r_cme_i)**2)
            cme_strength_i = (fr_amp_max_i * shock_lateral_decay) / np.mean(b_bg_local_i)
            cr_shock_cme_i = np.clip(1.2 + (cme_strength_i * cme_cfg['cme_shock_efficiency']), a_min=None, a_max=3.5)

            # Density and temperature
            n_profile_i *= (1.0 + (cr_shock_cme_i - 1.0) * Xi_sheath)
            n_profile_i *= (1.0 - Xi_mc * (1.0 - cme_cfg['fr_density_dip']))

            t_profile_i *= (1.0 + (cr_shock_cme_i * cme_cfg['cme_sheath_t_scale'] - 1.0) * Xi_sheath)
            t_profile_i *= (1.0 - Xi_mc * (1.0 - cme_cfg['fr_temp_dip']))

            # Turbulence quenching
            eta_quench = 0.5
            quenching_mask = 1.0 - Xi_mc * (1.0 - eta_quench)
            d_rho_fluct_i *= quenching_mask
            d_t_fluct_i *= quenching_mask

            # CME-driven shock on the background
            shock_cme_profile_i = 1.0 + (cr_shock_cme_i - 1.0) * 0.5 * (1.0 + np.tanh((t_array - shock_cme_idx_i) / cme_cfg['shock_cme_width_pts']))
            by_i *= shock_cme_profile_i
            bz_i *= shock_cme_profile_i

            v_jump_i = (cr_shock_cme_i - 1.0) * cme_cfg['cme_v_jump_scale']
            vx_i += v_jump_i * (0.5 * (1.0 + np.tanh((t_array - shock_cme_idx_i) / cme_cfg['shock_cme_width_pts'])))

            # 4. Flux rope generation
            theta_fr = np.radians(cme_cfg['theta_fr_deg'])
            phi_fr = np.radians(cme_cfg['phi_fr_deg'])

            tau_fr_i = (t_array*dt - t_center_sec_i) / (fr_dur_h_i * 3600.0 / 2.0 + 1e-10)
            idx_fr_i = np.where(np.abs(tau_fr_i) <= 1.0)[0]

            if len(idx_fr_i) > 0 and fr_dur_h_i > 0:
                cme_mask_i[idx_fr_i] = True
                cme_bounds_h_i = (cme_start_sec_i / 3600.0, cme_end_sec_i / 3600.0)

                decay_profile_i = np.exp(-cme_cfg['asymmetry_factor'] * (tau_fr_i[idx_fr_i] + 1.0) / 2.0)
                alpha_r_i = 2.4048 * np.abs(tau_fr_i[idx_fr_i])
                b_axial_i = fr_amp_i * sp.j0(alpha_r_i) * decay_profile_i
                b_poloidal_i = np.where(np.abs(tau_fr_i[idx_fr_i]) <= 1.0,
                                        fr_amp_i * sp.j1(alpha_r_i) * np.sign(tau_fr_i[idx_fr_i]) * decay_profile_i,
                                        0.0)

                n_x, n_y, n_z = np.cos(theta_fr), np.sin(theta_fr), 0.0
                p1_x, p1_y, p1_z = -np.sin(theta_fr), np.cos(theta_fr), 0.0
                p2_x, p2_y, p2_z = 0.0, 0.0, 1.0

                pol_p1_i = b_poloidal_i * np.cos(phi_fr)
                pol_p2_i = b_poloidal_i * np.sin(phi_fr)

                # DC/AC filtering and quenching in B
                mean_bx = b0_x_i[idx_fr_i].copy()
                mean_by = b0_y_i[idx_fr_i].copy()
                mean_bz = b0_z_i[idx_fr_i].copy()

                if flg['include_shock'].lower() == 'y':
                    mean_by *= shock_profile_i[idx_fr_i]
                    mean_bz *= shock_profile_i[idx_fr_i]

                if flg['include_hcs'].lower() == 'y':
                    mean_bx *= hcs_profile_i[idx_fr_i]
                    mean_by *= hcs_profile_i[idx_fr_i]

                # Pure turbulent noise (AC)
                fluct_x = bx_i[idx_fr_i] - mean_bx
                fluct_y = by_i[idx_fr_i] - mean_by
                fluct_z = bz_i[idx_fr_i] - mean_bz

                # Quenching pperator: attenuates only high-frequency fluctuations by 30%
                eta_quench_b = 0.30

                # Reconstruction: DC average + damped noise + Lundquist CME
                bx_i[idx_fr_i] = mean_bx + fluct_x * eta_quench_b + (b_axial_i*n_x + pol_p1_i*p1_x + pol_p2_i*p2_x)
                by_i[idx_fr_i] = mean_by + fluct_y * eta_quench_b + (b_axial_i*n_y + pol_p1_i*p1_y + pol_p2_i*p2_y)
                bz_i[idx_fr_i] = mean_bz + fluct_z * eta_quench_b + (b_axial_i*n_z + pol_p1_i*p1_z + pol_p2_i*p2_z)

                vx_i[idx_fr_i] -= cme_cfg['fr_expansion_speed'] * tau_fr_i[idx_fr_i]

                if impact_dist_i > 0.0:
                    impact_azimuth_i = np.arctan2(lambda_probe_i - lambda_cme, phi_probe_i - phi_cme)
                    v_transverse_i = cme_cfg['fr_expansion_speed'] * (impact_dist_i / r_cme_i)
                    vy_i[idx_fr_i] += (v_transverse_i * np.cos(impact_azimuth_i)) * Xi_mc[idx_fr_i]
                    vz_i[idx_fr_i] += (v_transverse_i * np.sin(impact_azimuth_i)) * Xi_mc[idx_fr_i]

            # 5. Noise sheath
            if shock_cme_idx_i > 0 and cme_start_idx_i > shock_cme_idx_i:
                sheath_len_i = cme_start_idx_i - shock_cme_idx_i
                sheath_idx_i = shock_cme_idx_i + np.arange(sheath_len_i)

                if len(sheath_idx_i) > 0:
                    sheath_bounds_h_i = (time_hours[sheath_idx_i[0]], time_hours[sheath_idx_i[-1]])
                    sheath_turbulence_i = 1.0 + (cr_shock_cme_i - 1.0) * 0.4
                    noise_amp_i = (cr_shock_cme_i - 1.0) * 0.3

                    bx_i[sheath_idx_i] *= (1.0 + np.random.RandomState(base_seed_i + 20).randn(sheath_len_i) * (noise_amp_i / 2.0))
                    by_i[sheath_idx_i] *= sheath_turbulence_i * (1.0 + np.random.RandomState(base_seed_i + 21).randn(sheath_len_i) * noise_amp_i)
                    bz_i[sheath_idx_i] *= sheath_turbulence_i * (1.0 + np.random.RandomState(base_seed_i + 22).randn(sheath_len_i) * noise_amp_i)

                    vx_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 23).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_v_par_scale']
                    vy_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 24).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_v_perp_scale']
                    vz_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 25).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_v_perp_scale']

                    d_rho_fluct_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 26).randn(sheath_len_i) * noise_amp_i * cme_cfg['cme_sheath_n_scale']
                    d_t_fluct_i[sheath_idx_i] += np.random.RandomState(base_seed_i + 27).randn(sheath_len_i) * noise_amp_i * float(cme_cfg['cme_sheath_t_fluct_scale'])

        # Solar wind plasma and magnetic field times series at the SHIELD probes
        n_density_i = np.clip(n_profile_i + d_rho_fluct_i, a_min=0.1, a_max=None)
        t_temperature_i = np.clip(t_profile_i + d_t_fluct_i, a_min=1000.0, a_max=None)

        # Power Spectral Density (PSD)
        fft_b_i = norm_fft(np.sqrt(bx_i**2 + by_i**2 + bz_i**2))
        fft_bx_i = norm_fft(bx_i)
        fft_by_i = norm_fft(by_i)
        fft_bz_i = norm_fft(bz_i)
        fft_vx_i = norm_fft(vx_i)
        fft_vy_i = norm_fft(vy_i)
        fft_vz_i = norm_fft(vz_i)
        fft_rho_i = norm_fft(n_density_i)
        fft_t_i = norm_fft(t_temperature_i)

        psd_com_b_i = (np.abs(fft_b_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_b_i = (np.abs(fft_bx_i[1:n_half])**2 + np.abs(fft_by_i[1:n_half])**2 + np.abs(fft_bz_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_dir_v_i = (np.abs(fft_vx_i[1:n_half])**2 + np.abs(fft_vy_i[1:n_half])**2 + np.abs(fft_vz_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_rho_i = (np.abs(fft_rho_i[1:n_half])**2) * 2.0 * dt * n_points
        psd_t_i = (np.abs(fft_t_i[1:n_half])**2) * 2.0 * dt * n_points

        scale_b_i = np.mean(psd_dir_b_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_b_53_i = y_ref_53 * scale_b_i
        y_ref_b_1_i = y_ref_1 * scale_b_i * (f_break**(-2.0/3.0))

        scale_v_i = np.mean(psd_dir_v_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_v_53_i = y_ref_53 * scale_v_i
        y_ref_v_1_i = y_ref_1 * scale_v_i * (f_break**(-2.0/3.0))

        scale_rho_i = np.mean(psd_rho_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_rho_53_i = y_ref_53 * scale_rho_i
        y_ref_rho_1_i = y_ref_1 * scale_rho_i * (f_break**(-2.0/3.0))

        scale_t_i = np.mean(psd_t_i[idx_break:window_end]) / np.mean(y_ref_53[idx_break:window_end])
        y_ref_t_53_i = y_ref_53 * scale_t_i
        y_ref_t_1_i = y_ref_1 * scale_t_i * (f_break**(-2.0/3.0))

        magnetic_compressibility_i = psd_com_b_i / psd_dir_b_i

        # Flatness (intermittency)
        flatness_b_i = np.zeros(n_tau)
        flatness_v_i = np.zeros(n_tau)
        flatness_rho_i = np.zeros(n_tau)
        flatness_t_i = np.zeros(n_tau)

        for k in range(n_tau):
            tk = int(tau[k])

            db_i = np.sqrt(bx_i**2 + by_i**2 + bz_i**2)[tk:] - np.sqrt(bx_i**2 + by_i**2 + bz_i**2)[:-tk]
            dv_i = np.sqrt(vx_i**2 + vy_i**2 + vz_i**2)[tk:] - np.sqrt(vx_i**2 + vy_i**2 + vz_i**2)[:-tk]
            d_rho_i = n_density_i[tk:] - n_density_i[:-tk]
            d_t_i = t_temperature_i[tk:] - t_temperature_i[:-tk]

            flatness_b_i[k] = np.mean(np.abs(db_i)**4) / (np.mean(np.abs(db_i)**2)**2) if np.mean(np.abs(db_i)**2) > 0 else np.nan
            flatness_v_i[k] = np.mean(np.abs(dv_i)**4) / (np.mean(np.abs(dv_i)**2)**2) if np.mean(np.abs(dv_i)**2) > 0 else np.nan
            flatness_rho_i[k] = np.mean(np.abs(d_rho_i)**4) / (np.mean(np.abs(d_rho_i)**2)**2) if np.mean(np.abs(d_rho_i)**2) > 0 else np.nan
            flatness_t_i[k] = np.mean(np.abs(d_t_i)**4) / (np.mean(np.abs(d_t_i)**2)**2) if np.mean(np.abs(d_t_i)**2) > 0 else np.nan

        # Physical metrics
        metrics_i = calculate_probe_metrics(dt, n_points, np.sqrt(bx_i**2 + by_i**2 + bz_i**2), bz_i, vx_i, vz_i, np.sqrt(vx_i**2 + vy_i**2 + vz_i**2), n_density_i, t_temperature_i, magnetic_compressibility_i, cme_mask_i, r_au_i, flg['flux_rope'], gamma)

        # Saving time series
        cme_mask_probes.append(cme_mask_i)
        cme_bounds_probes.append(cme_bounds_h_i)
        hcs_time_probes.append(hcs_time_h_i)
        sheath_bounds_probes.append(sheath_bounds_h_i)

        vx_probes.append(vx_i)
        vy_probes.append(vy_i)
        vz_probes.append(vz_i)
        v_sw_probes.append(np.sqrt(vx_i**2 + vy_i**2 + vz_i**2))
        n_density_probes.append(n_density_i)
        t_temperature_probes.append(t_temperature_i)
        bx_probes.append(bx_i)
        by_probes.append(by_i)
        bz_probes.append(bz_i)
        b_probes.append(np.sqrt(bx_i**2 + by_i**2 + bz_i**2))

        psd_com_b_probes.append(psd_com_b_i)
        psd_dir_b_probes.append(psd_dir_b_i)
        psd_dir_v_probes.append(psd_dir_v_i)
        psd_rho_probes.append(psd_rho_i)
        psd_t_probes.append(psd_t_i)
        mag_comp_probes.append(magnetic_compressibility_i)
        flatness_b_probes.append(flatness_b_i)
        flatness_v_probes.append(flatness_v_i)
        flatness_rho_probes.append(flatness_rho_i)
        flatness_t_probes.append(flatness_t_i)

        y_ref_b_53_probes.append(y_ref_b_53_i)
        y_ref_b_1_probes.append(y_ref_b_1_i)
        y_ref_v_53_probes.append(y_ref_v_53_i)
        y_ref_v_1_probes.append(y_ref_v_1_i)
        y_ref_rho_53_probes.append(y_ref_rho_53_i)
        y_ref_rho_1_probes.append(y_ref_rho_1_i)
        y_ref_t_53_probes.append(y_ref_t_53_i)
        y_ref_t_1_probes.append(y_ref_t_1_i)

        metrics_list_probes.append(metrics_i)

    sim_data = {
        'cme_mask': np.array(cme_mask_probes),
        'cme_bounds': np.array(cme_bounds_probes),
        'hcs_time': np.array(hcs_time_probes),
        'sheath_bounds': np.array(sheath_bounds_probes),

        'bx': np.array(bx_probes), 'by': np.array(by_probes), 'bz': np.array(bz_probes), 'b': np.array(b_probes),
        'vx': np.array(vx_probes), 'vy': np.array(vy_probes), 'vz': np.array(vz_probes), 'v': np.array(v_sw_probes),
        'n_density': np.array(n_density_probes),
        't_temperature': np.array(t_temperature_probes),

        'psd_com_b': np.array(psd_com_b_probes),
        'psd_dir_b': np.array(psd_dir_b_probes),
        'psd_dir_v': np.array(psd_dir_v_probes),
        'psd_rho': np.array(psd_rho_probes),
        'psd_t': np.array(psd_t_probes),
        'mag_comp': np.array(mag_comp_probes),

        'flatness_b': np.array(flatness_b_probes),
        'flatness_v': np.array(flatness_v_probes),
        'flatness_rho': np.array(flatness_rho_probes),
        'flatness_t': np.array(flatness_t_probes),

        'y_ref_b_53': np.array(y_ref_b_53_probes), 'y_ref_b_1': np.array(y_ref_b_1_probes),
        'y_ref_v_53': np.array(y_ref_v_53_probes), 'y_ref_v_1': np.array(y_ref_v_1_probes),
        'y_ref_rho_53': np.array(y_ref_rho_53_probes), 'y_ref_rho_1': np.array(y_ref_rho_1_probes),
        'y_ref_t_53': np.array(y_ref_t_53_probes), 'y_ref_t_1': np.array(y_ref_t_1_probes),

        'metrics': np.array(metrics_list_probes)
    }

    return time_hours, plot_freqs, tau_minutes, master_seed, sim_data

# Plot definition
def plot_timeseries(ax, x, y, title, ylabel, show_zero=False, is_log=False, cme_bounds=None, hcs_time=None, sheath_bounds=None, **kwargs):
    plot_params = {'color': 'black', 'linewidth': 1}
    plot_params.update(kwargs)
    ax.plot(x, y, **plot_params)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r'$Time\,\,[h]$')
    ax.set_xlim(0, max(x))
    if show_zero: ax.axhline(0, color='r', linestyle='--', zorder=0)
    if is_log: ax.set_yscale('log')

    has_transients = False
    if cme_bounds is not None and len(cme_bounds) == 2 and not np.isnan(cme_bounds[0]):
        ax.axvspan(cme_bounds[0], cme_bounds[1], color='red', alpha=0.15, label='CME')
        has_transients = True
    if hcs_time is not None and not np.isnan(hcs_time):
        ax.axvline(hcs_time, color='green', linestyle='--', linewidth=2, label='HCS crossing')
        has_transients = True
    if sheath_bounds is not None and len(sheath_bounds) == 2 and not np.isnan(sheath_bounds[0]):
        ax.axvspan(sheath_bounds[0], sheath_bounds[1], color='blue', alpha=0.15, label='Sheath region')
        has_transients = True

    if has_transients or 'label' in kwargs:
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize='small', framealpha=0.8)

def plot_psd(ax, f, psd, ref53, ref1, title, ylabel, flg, f_break):
    ax.loglog(f, psd, color='black', linewidth=1.5)
    ax.loglog(f, ref53, 'g--', linewidth=1.5)
    idx_53 = int(len(f) * 0.8)
    ax.text(f[idx_53], ref53[idx_53] * 2.5, r'$f^{-5/3}$', color='green', fontsize=12, fontweight='bold')
    if flg['wind_type'].lower() == 'fast' or flg['include_shock'].lower() == 'y':
        ax.loglog(f, ref1, 'r--', linewidth=1.5)
        ax.axvline(f_break, color='b', linestyle=':')
        idx_break = np.where(f >= f_break)[0]
        idx_1 = int(idx_break[0] * 0.5) if len(idx_break) > 0 else int(len(f) * 0.1)
        ax.text(f[idx_1], ref1[idx_1] * 2.5, r'$f^{-1}$', color='red', fontsize=12, fontweight='bold')
        ax.text(f_break * 1.15, 0.9, r'$f_{break}$', color='blue', fontsize=12, fontweight='bold', transform=ax.get_xaxis_transform())
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r'$Frequency\,\,[Hz]$')

def plot_flatness(ax, t, flat, title):
    ax.semilogx(t, flat, 'ko', markersize=4)
    ax.axhline(3.0, color='b', linestyle='--')
    ax.text(min(t)*1.2, 3.3, 'Gaussian threshold (=3)', color='b')
    ax.set_title(title)
    ax.set_ylabel(r'$\mathcal{F}(\tau)$')
    ax.set_xlabel(r'$Time scale\,\,\tau$ [min]')

def plot_mag_compressibility(ax, f, mag_comp, title):
    ax.loglog(f, mag_comp, 'k-')
    mean_comp = np.mean(mag_comp)
    ax.axhline(mean_comp, color='r', linestyle='--')
    ax.text(min(f)*1.5, mean_comp*1.5, f'Average={mean_comp:.3f}', color='r')
    ax.set_title(title)
    ax.set_ylabel(r'$C_{B}$')
    ax.set_xlabel(r'$Frequency\,\,[Hz]$')

# ======================
# == 4. WEB FRONT-END ==
# ======================

st.title("🛰 Multi-Scale Heliospheric Model")
st.markdown("""
This simulator generates multi-scale, high-resolution synthetic time series of the solar wind and main heliospheric transients, such as Coronal Mass Ejections (CMEs), Corotating Interaction Regions (CIRs), Heliospheric Current Sheet (HCS) crossings. It is designed to test the multi-spacecraft SHIELD mission performance and provide a testing environment for predictive *Space Weather* algorithms.
""")
st.markdown("---")
st.write("Use the sidebar to configure the transients and solar wind plasma properties")

if st.button("Run simulation", type="primary"):
    with st.spinner('Computing MHD turbulent cascade and solar wind transients...'):
        time_h, freqs, taus, scale_h, used_seed, sim_data = run_simulation(cfg)

        # Saving to session_state
        st.session_state['sim_completed'] = True
        st.session_state['time_h'] = time_h
        st.session_state['freqs'] = freqs
        st.session_state['taus'] = taus
        st.session_state['scale_h'] = scale_h
        st.session_state['used_seed'] = used_seed
        st.session_state['sim_data'] = sim_data

if st.session_state.get('sim_completed', False):

    st.success('Simulation successfully completed!')

    time_h = st.session_state['time_h']
    freqs = st.session_state['freqs']
    taus = st.session_state['taus']
    scale_h = st.session_state['scale_h']
    used_seed = st.session_state['used_seed']
    sim_data = st.session_state['sim_data']

    # Multi-spacecraft orbital diagram
    st.markdown("### 🪐 SHIELD constellation overview")
    st.markdown("**2D diagram of the CME impact on the SHIELD constellation in the ecliptic plane**")

    fig_orb, ax_orb = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
    ax_orb.set_theta_zero_location('E')
    ax_orb.set_theta_direction(1) # Counterclockwise

    # Sun and Earth's orbit (reference)
    ax_orb.plot(0, 0, 'yo', markersize=15, color='yellow', label='Sun')
    theta_orbit = np.linspace(0, 2*np.pi, 200)
    ax_orb.plot(theta_orbit, np.ones_like(theta_orbit)*1.0, 'k--', alpha=0.3)
    ax_orb.plot(0, 1.0, 'go', markersize=10, color='blue', label='Earth')

    # Key Region 1 (KR1)
    x1 = np.linspace(1.0, 0.0, 50)
    y1 = -np.sqrt(3) * (x1 - 1.0)
    y2 = np.linspace(np.sqrt(3), -np.sqrt(3), 50)
    x2 = np.zeros_like(y2)
    x3 = np.linspace(0.0, 1.0, 50)
    y3 = np.sqrt(3) * (x3 - 1.0)
    x_poly = np.concatenate([x1, x2, x3])
    y_poly = np.concatenate([y1, y2, y3])
    theta_poly = np.arctan2(y_poly, x_poly)
    r_poly = np.hypot(x_poly, y_poly)

    ax_orb.fill(theta_poly, r_poly, color='gold', alpha=0.2, label='Key Region 1', zorder=1)

    # Individual probes in the SHIELD constellation
    colors = cm.rainbow(np.linspace(0, 1, num_probes))
    for i in range(num_probes):
        c = colors[i % len(colors)]
        ax_orb.plot(np.radians(lon_probes[i]), r_probes[i], marker='D', markersize=5, color=c, markeredgecolor='black', label=f"Probe {i+1}")

    # CME (if present)
    if cfg['flags']['flux_rope'].lower() == 'y':
        phi_cme = np.radians(cfg['cme']['phi_cme_deg'])
        half_width_cme = np.radians(cfg['cme']['half_width_cme_deg'])

        max_r = max(r_probes) if r_probes else 1.0
        r_cme_front = max_r * 1.10

        cme = np.linspace(phi_cme - half_width_cme, phi_cme + half_width_cme, 100)
        ax_orb.fill_between(cme, 0, np.ones_like(cme) * r_cme_front, color='red', alpha=0.25, label='CME')
        ax_orb.plot([phi_cme, phi_cme], [0, r_cme_front], 'r-', linewidth=1.5, label='CME axis')

    ax_orb.set_ylim(0, max(r_probes + [1.0]) * 1.4)
    ax_orb.set_yticks([0.5, 1.0, 1.5])
    ax_orb.set_yticklabels(['0.5 au', '1.0 au', '1.5 au'])
    ax_orb.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    fig_orb.subplots_adjust(bottom=0.25)

    st.pyplot(fig_orb, use_container_width=True)
    st.caption(f"Schematic representation of the impact geometry of the simulated Coronal Mass Ejection (CME) with SHIELD")

    st.markdown("---")

    # Physical metrics panel (quick-look)
    st.markdown("### 📊 Quick-look Physical Parameters of the Run")

    # One tab for each SHIELD probe in the constellation
    tabs_list = [f"🛰 Probe {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.2f}°)" for i in range(num_probes)]
    probe_tabs = st.tabs(tabs_list)

    for i, tab in enumerate(probe_tabs):
        # Metrics for all the SHIELD probes
        m = sim_data['metrics'][i]

        with tab:
            st.markdown(f"**Metrics for Probe {i+1} at distance {r_probes[i]:.2f} au and longitude {lon_probes[i]:.2f}°**")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(label="Mean plasma beta ⟨β⟩", value=f"{m['mean_beta']:.3f}")
                st.metric(label="Mean magnetic field intensity ⟨|B|⟩", value=f"{m['mean_b']:.2f} nT")
            with col2:
                st.metric(label="Mean Alfvénicity", value=f"{m['r_measured']:.3f}")
                st.metric(label="Magnetic field intensity peak", value=f"{m['max_b']:.2f} nT")
            with col3:
                st.metric(label="Mean solar wind bulk speed ⟨|V|⟩", value=f"{m['mean_v']:.1f} km/s")
                st.metric(label="Mean solar wind plasma density ⟨n⟩", value=f"{m['mean_n']:.2f} cm⁻³")
            with col4:
                st.metric(label="Average magnetic compressibility", value=f"{m['mean_comp']:.3f}")

                t_parts = f"{m['mean_t']:.1e}".split('e')
                t_base = t_parts[0]
                t_exp = str(int(t_parts[1])).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
                st.metric(label="Mean solar wind plasma temperature ⟨T⟩", value=f"{t_base} × 10{t_exp} K")

            st.markdown("---")

            # DBM transit time prediction for SHIELD probes at <= 1.0 au
            if m['dbm_tt_hours'] > 0 and not np.isnan(m['dbm_tt_hours']):
                st.markdown("### 🏎️ Drag-Based Model (DBM) Forecast (to 1 au)")
                st.markdown(f"**Kinematic propagation of the CME from the SHIELD probe to Earth calculated solving the non-linear aerodynamic drag equation**")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric(label="Local CME initial velocity ($v_{0}$)", value=f"{m['dbm_v0']:.1f} km/s")
                c2.metric(label="Local background solar wind speed ($w$)", value=f"{m['dbm_w']:.1f} km/s")
                c3.metric(label="Drag parameter ($\gamma$)", value=f"{m['dbm_gamma']:.2e} km⁻¹")

                tt_days = m['dbm_tt_hours'] / 24.0
                c4.metric(label="Predicted transit time to 1 au", value=f"{m['dbm_tt_hours']:.1f} h", delta=f"{tt_days:.1f} days", delta_color="off")
            elif m['dbm_tt_hours'] == 0.0:
                st.info("💡 Probe at or beyond 1 au. DBM forecast towards Earth not applicable")
            else:
                st.info("💡 No CME was detected crossing this probe in the current run")

            st.markdown("---")

    st.markdown("### 📈 Simulation output")
    probe_names = [f"Probe {i+1} ({r_probes[i]:.2f} au, {lon_probes[i]:.2f}°)" for i in range(num_probes)] + ["All probes"]
    selected_probe = st.selectbox("Select the probe:", probe_names)

    tab_main_1 = st.tabs(["**Synthetic data**"])

    with tab_main_1:
        tab_B, tab_V, tab_N, tab_T, tab_SEP = st.tabs(["Magnetic field", "Solar wind velocity", "Density", "Temperature", "Particle"])

        with tab_B:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig0, axs0 = plt.subplots(2, 2, figsize=(10, 8))
                fig0.suptitle('Magnetic field (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs0[0,0], time_h, sim_data['bx'][i], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs0[0,1], time_h, sim_data['by'][i], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs0[1,0], time_h, sim_data['bz'][i], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs0[1,1], time_h, sim_data['b'][i],  r'$|B|$',   r'$|B|\,\,[nT]$',   show_zero=False, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig0)
                st.caption(rf"Simulated magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig0, axs0 = plt.subplots(2, 2, figsize=(10, 8))
                fig0.suptitle(f'Magnetic field at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs0[0,0], time_h, sim_data['bx'][p_idx], r'$B_{x}$', r'$B_{x}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs0[0,1], time_h, sim_data['by'][p_idx], r'$B_{y}$', r'$B_{y}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs0[1,0], time_h, sim_data['bz'][p_idx], r'$B_{z}$', r'$B_{z}\,\,[nT]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs0[1,1], time_h, sim_data['b'][p_idx], r'$|B|$', r'$|B|\,\,[nT]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig0)
                st.caption(rf"Simulated magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")

                # Spectral analysis
                fig01, axs01 = plt.subplots(2, 2, figsize=(10, 8))
                fig01.suptitle(f'Power Spectral Density (PSD), flatness & magnetic compressibility of B at {r_probes[p_idx]:.2f} au')

                plot_psd(axs01[0,0], freqs, sim_data['psd_dir_b'][p_idx], sim_data['y_ref_b_53'][p_idx], sim_data['y_ref_b_1'][p_idx], r'$PSD$', r'$PSD\,\,[nT^{2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs01[1,0], taus, sim_data['flatness_b'][p_idx], r'$Flatness$')
                plot_mag_compressibility(axs01[0,1], freqs, sim_data['mag_comp'][p_idx], r'$Magnetic\,\,compressibility$')

                axs01[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig01)
                st.caption(rf"Power Spectral Density (PSD), flatness, and magnetic compressibility spectrum of the simulated magnetic field vector $\mathbf{{B}}$ time series")

                st.markdown("---")

        with tab_V:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig02, axs02 = plt.subplots(2, 2, figsize=(10, 8))
                fig02.suptitle('Solar wind plasma velocity (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs02[0,0], time_h, sim_data['vx'][i], r'$V_{x}$', r'$V_{x}\,\,[km s^{-1}]$', show_zero=False, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs02[0,1], time_h, sim_data['vy'][i], r'$V_{y}$', r'$V_{y}\,\,[km s^{-1}]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs02[1,0], time_h, sim_data['vz'][i], r'$V_{z}$', r'$V_{z}\,\,[km s^{-1}]$', show_zero=True, color=c, label=lbl, alpha=0.8)
                    plot_timeseries(axs02[1,1], time_h, sim_data['v'][i],  r'$|V|$',   r'$|V|\,\,[km s^{-1}]$',   show_zero=False, color=c, label=lbl, alpha=0.8)

                plt.tight_layout()
                st.pyplot(fig02)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig02, axs02 = plt.subplots(2, 2, figsize=(10, 8))
                fig02.suptitle(f'Solar wind plasma velocity at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs02[0,0], time_h, sim_data['vx'][p_idx], r'$V_{x}$', r'$V_{x}\,\,[km s^{-1}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02[0,1], time_h, sim_data['vy'][p_idx], r'$V_{y}$', r'$V_{y}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02[1,0], time_h, sim_data['vz'][p_idx], r'$V_{z}$', r'$V_{z}\,\,[km s^{-1}]$', show_zero=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])
                plot_timeseries(axs02[1,1], time_h, sim_data['v'][p_idx], r'$|V|$', r'$|V|\,\,[km s^{-1}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                plt.tight_layout()
                st.pyplot(fig02)
                st.caption(rf"Simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

                # Spectral analysis
                fig03, axs03 = plt.subplots(2, 2, figsize=(10, 8))
                fig03.suptitle(f'Power Spectral Density (PSD) & flatness of V at {r_probes[p_idx]:.2f} au')

                plot_psd(axs03[0,0], freqs, sim_data['psd_dir_v'][p_idx], sim_data['y_ref_v_53'][p_idx], sim_data['y_ref_v_1'][p_idx], r'$PSD$', r'$PSD\,\,[km^{2} s^{-2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs03[0,1], taus, sim_data['flatness_v'][p_idx], r'$Flatness$')
                axs03[1,0].axis('off'); axs03[1,1].axis('off')

                plt.tight_layout()
                st.pyplot(fig03)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the simulated solar wind velocity vector $\mathbf{{V}}$ time series")

                st.markdown("---")

        with tab_N:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig04, axs04 = plt.subplots(1, 2, figsize=(10, 4))
                fig04.suptitle('Solar wind plasma density (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs04[0], time_h, sim_data['n_density'][i], r'$Density$', r'$Density\,\,[cm^{-3}]$', show_zero=False, color=c, label=lbl, alpha=0.8)

                axs04[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig04)
                st.caption(rf"Simulated solar wind plasma density $\rho$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig04, axs04 = plt.subplots(1, 2, figsize=(10, 4))
                fig04.suptitle(f'Solar wind plasma density at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs04[0], time_h, sim_data['n_density'][p_idx], r'$Density$', r'$Density\,\,[cm^{-3}]$', cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs04[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig04)
                st.caption(rf"Simulated solar wind plasma density $\rho$ time series")

                st.markdown("---")

                # Spectral analysis
                fig05, axs05 = plt.subplots(1, 2, figsize=(10, 4))
                fig05.suptitle(f'Power Spectral Density (PSD) & flatness of $\\rho$ at {r_probes[p_idx]:.2f} au')

                plot_psd(axs05[0], freqs, sim_data['psd_rho'][p_idx], sim_data['y_ref_rho_53'][p_idx], sim_data['y_ref_rho_1'][p_idx], r'$PSD$', r'$PSD\,\,[cm^{-6} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs05[1], taus, sim_data['flatness_rho'][p_idx], r'$Flatness$')

                plt.tight_layout()
                st.pyplot(fig05)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the simulated solar wind plasma density $\rho$ time series")

                st.markdown("---")

        with tab_T:
            if selected_probe == "All probes":
                colors = cm.rainbow(np.linspace(0, 1, num_probes))

                # Time series
                fig06, axs06 = plt.subplots(1, 2, figsize=(10, 4))
                fig06.suptitle('Solar wind plasma temperature (all SHIELD probes)')

                for i in range(num_probes):
                    c = colors[i]
                    lbl = f"Probe {i+1}"

                    plot_timeseries(axs06[0], time_h, sim_data['t_temperature'][i], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, color=c, label=lbl, alpha=0.8)

                axs06[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig06)
                st.caption(rf"Simulated solar wind plasma temperature $T$ time series")

                st.markdown("---")
            else:
                p_idx = int(selected_probe.split(" ")[1]) - 1

                # Time series
                fig06, axs06 = plt.subplots(1, 2, figsize=(10, 4))
                fig06.suptitle(f'Solar wind plasma temperature at {r_probes[p_idx]:.2f} au')

                plot_timeseries(axs06[0], time_h, sim_data['t_temperature'][p_idx], r'$Temperature$', r'$Temperature\,\,[K]$', is_log=True, cme_bounds=sim_data['cme_bounds'][p_idx], hcs_time=sim_data['hcs_time'][p_idx], sheath_bounds=sim_data['sheath_bounds'][p_idx])

                axs06[1].axis('off')

                plt.tight_layout()
                st.pyplot(fig06)
                st.caption(rf"Simulated solar wind plasma temperature $T$ time series")

                st.markdown("---")

                # Spectral analysis
                fig07, axs07 = plt.subplots(1, 2, figsize=(10, 4))
                fig07.suptitle(f'Power Spectral Density (PSD) & flatness of T at {r_probes[p_idx]:.2f} au')

                plot_psd(axs07[0], freqs, sim_data['psd_t'][p_idx], sim_data['y_ref_t_53'][p_idx], sim_data['y_ref_t_1'][p_idx], r'$PSD$', r'$PSD\,\,[K^{2} Hz^{-1}]$', cfg['flags'], 1.0 / cfg['simulation']['t_break'])
                plot_flatness(axs07[1], taus, sim_data['flatness_t'][p_idx], r'$Flatness$')

                plt.tight_layout()
                st.pyplot(fig07)
                st.caption(rf"Power Spectral Density (PSD) and flatness of the simulated solar wind plasma temperature $T$ time series")

                st.markdown("---")

    # Data download
    st.markdown("### 💾 Export data")
    st.markdown(f'**Select the datasets and variables to download for Probe {p_idx+1} ({r_probes[p_idx]:.2f} au, {lon_probes[p_idx]:.2f}°):**')

    col1, col2, col3 = st.columns(3)

    with col1:
        export_sim = st.checkbox("**(1) Synthetic data**", value=True, key="exp_sim")
        if export_sim:
            sim_b = st.checkbox("Magnetic field", key="sim_b")
            sim_v = st.checkbox("Solar wind velocity", key="sim_v")
            sim_n = st.checkbox("Density", key="sim_n")
            sim_t = st.checkbox("Temperature", key="sim_t")

    if not (export_sim):
        st.warning("⚠️ Select at least one dataset and variable to download")
    else:
        data_columns = [time_h]
        header_names = ["Time [h]"]

        p_idx = int(selected_probe.split(" ")[1]) - 1

        if export_sim:
            if sim_b:
                data_columns.extend([sim_data['bx'][p_idx], sim_data['by'][p_idx], sim_data['bz'][p_idx], sim_data['b'][p_idx]])
                header_names.extend(["Bx [nT]", "By [nT]", "Bz [nT]", "B [nT]"])

            if sim_v:
                data_columns.extend([sim_data['vx'][p_idx], sim_data['vy'][p_idx], sim_data['vz'][p_idx], sim_data['v'][p_idx]])
                header_names.extend(["Vx [km/s]", "Vy [km/s]", "Vz [km/s]", "V [km/s]"])

            if sim_n:
                data_columns.extend([sim_data['n_density'][p_idx]])
                header_names.extend(["n [1/cm3]"])

            if sim_t:
                data_columns.extend([sim_data['t_temperature'][p_idx]])
                header_names.extend(["T [K]"])

        if len(data_columns) == 1:
            st.warning("⚠️ Check at least one variable")
        else:
            out_data = np.column_stack(data_columns)

            columns_legend = "\n".join([f" {i+1}: {name}" for i, name in enumerate(header_names)])

            full_header = (
                f"SHIELD Mission - Time series export\n"
                f"Probe: {p_idx + 1} | Heliocentric distance: {r_probes[p_idx]:.2f} au | Heliographic longitute: {lon_probes[i]:.2f}°\n"
                f"Random seed: {used_seed}\n"
                f"{'-' * 50}\n"
                f"Columns:\n"
                f"{columns_legend}"
            )

            buffer = io.StringIO()
            np.savetxt(buffer, out_data, fmt="%.6f", header=full_header, comments="# ")

            st.download_button(
                label=f"💾 Download txt file ({out_data.shape[1]} columns)",
                data=buffer.getvalue(),
                file_name=f"shield_data_P{p_idx + 1}_{r_probes[p_idx]:.2f}au.txt",
                mime="text/plain"
            )
