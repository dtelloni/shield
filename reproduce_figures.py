"""
Numerical verification suite and manuscript figure reproduction script.
Imports the core simulation engine directly from app.py.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from app import (
    AU_TO_KM,
    ALFVEN_CONV,
    DEFAULT_SHIELD_R_AU,
    DEFAULT_SHIELD_LON_DEG,
    default_config,
    run_simulation,
    theoretical_zeta_q,
    compute_structure_functions_and_flatness,
    plot_psd,
    plot_flatness,
    plot_mag_compressibility,
)

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def lagged_corr(x, y, max_lag_pts):
    """Normalized Pearson cross-correlation corr(x(t), y(t + k)) over [-max_lag, max_lag]."""
    x0 = x - np.mean(x)
    y0 = y - np.mean(y)
    sx = np.std(x0)
    sy = np.std(y0)
    lags = np.arange(-max_lag_pts, max_lag_pts + 1)
    vals = np.zeros_like(lags, dtype=float)
    for idx, k in enumerate(lags):
        if k > 0:
            vals[idx] = np.mean(x0[:-k] * y0[k:]) / (sx * sy)
        elif k < 0:
            vals[idx] = np.mean(x0[-k:] * y0[:k]) / (sx * sy)
        else:
            vals[idx] = np.mean(x0 * y0) / (sx * sy)
    return lags, vals


def run_verification_suite():
    print("=" * 78)
    print("SHIELD MULTISCALE MODEL - NUMERICAL VERIFICATION BENCHMARKS")
    print("=" * 78)
    results = {}

    # 1-2. Ensemble ESS zeta_q calibration, N-invariance, and f^-1 Gaussianity
    n_ens = 25
    q_vals = np.array([1, 2, 3, 4, 5, 6], dtype=float)

    def ensemble_stats(n_pts, cascade_model, param):
        flats, zetas = [], []
        for s in range(n_ens):
            c = default_config(r_probes=[1.0], lon_probes=[0.0])
            c["simulation"]["n_points"] = n_pts
            c["simulation"]["cascade_model"] = cascade_model
            if cascade_model == "lognormal":
                c["simulation"]["lambda2"] = param
            else:
                c["simulation"]["p_param"] = param
            c["simulation"]["fixed_seed_value"] = 1000 + s
            _, taus, _, d = run_simulation(c)
            flats.append(d["flatness_b"][0])
            zetas.append(d["zeta_q_b"][0])
        return (
            taus,
            np.nanmean(flats, axis=0),
            np.nanstd(flats, axis=0),
            np.nanmean(zetas, axis=0),
            np.nanstd(zetas, axis=0),
        )

    taus_8k, fl_8k_ln, fl_8k_ln_sd, z_8k_ln, z_8k_ln_sd = ensemble_stats(8192, "lognormal", 0.02)
    taus_16k, fl_16k_ln, _, _, _ = ensemble_stats(16384, "lognormal", 0.02)
    _, fl_8k_pm, _, z_8k_pm, z_8k_pm_sd = ensemble_stats(8192, "p_model_confined", 0.60)

    z_th_ln = theoretical_zeta_q(q_vals, "lognormal", 0.02)
    z_th_pm = theoretical_zeta_q(q_vals, "p_model_confined", 0.60)

    n_inv_rel_err = abs(fl_8k_ln[0] - fl_16k_ln[0]) / fl_8k_ln[0]
    flat_large_scale = float(fl_8k_ln[taus_8k == 256.0][0])
    pass_t1 = (n_inv_rel_err < 0.08) and (2.8 <= flat_large_scale <= 3.35)
    print(
        f"[{'PASS' if pass_t1 else 'FAIL'}] Check 1 (N-invariance & large-scale Gaussianity): "
        f"F_1min(8k)={fl_8k_ln[0]:.2f} vs F_1min(16k)={fl_16k_ln[0]:.2f} (diff={100*n_inv_rel_err:.1f}%), "
        f"F(256 min)={flat_large_scale:.2f}"
    )

    z4_err_ln = abs(z_8k_ln[3] - z_th_ln[3])
    z4_err_pm = abs(z_8k_pm[3] - z_th_pm[3])
    pass_t2 = (z4_err_ln < 0.04) and (z4_err_pm < 0.04)
    print(
        f"[{'PASS' if pass_t2 else 'FAIL'}] Check 2 (ESS zeta_q calibration, M={n_ens}): "
        f"LogNorm zeta_4={z_8k_ln[3]:.3f} (model={z_th_ln[3]:.3f}), "
        f"Confined binomial zeta_4={z_8k_pm[3]:.3f} (model={z_th_pm[3]:.3f})"
    )

    results["cal"] = (
        taus_8k, fl_8k_ln, fl_8k_ln_sd, taus_16k, fl_16k_ln,
        q_vals, z_8k_ln, z_8k_ln_sd, z_th_ln, z_8k_pm, z_8k_pm_sd, z_th_pm,
    )

    # 3. Intrinsic intermittency vs non-stationary variance modulation
    c_gauss = default_config(r_probes=[1.0], lon_probes=[0.0])
    c_gauss["simulation"]["lambda2"] = 0.0
    _, taus_ns, _, d_g = run_simulation(c_gauss)
    bz_g = d_g["bz"][0]
    bz_g_step = bz_g.copy()
    i0 = int(0.425 * len(bz_g_step))
    i1 = int(0.575 * len(bz_g_step))
    bz_g_step[i0:i1] *= np.sqrt(10.0)

    c_int = default_config(r_probes=[1.0], lon_probes=[0.0])
    c_int["simulation"]["lambda2"] = 0.02
    _, _, _, d_i = run_simulation(c_int)
    bz_i = d_i["bz"][0]
    bz_i_scaled = bz_i * 2.0

    tau_steps = (taus_ns * 60.0 / 60.0).astype(int)
    f_gauss, _, _ = compute_structure_functions_and_flatness(bz_g, 60.0, 3600.0, tau_steps)
    f_g_step, _, _ = compute_structure_functions_and_flatness(bz_g_step, 60.0, 3600.0, tau_steps)
    f_int, _, _ = compute_structure_functions_and_flatness(bz_i, 60.0, 3600.0, tau_steps)
    f_int_sc, _, _ = compute_structure_functions_and_flatness(bz_i_scaled, 60.0, 3600.0, tau_steps)

    scale_inv_err = float(np.nanmax(np.abs(f_int - f_int_sc)))
    f_step_256 = float(f_g_step[taus_ns == 256.0][0])
    pass_t3 = (scale_inv_err < 1e-12) and (f_g_step[0] > 6.5) and (f_step_256 > 5.0)
    print(
        f"[{'PASS' if pass_t3 else 'FAIL'}] Check 3 (Intermittency vs non-stationarity): "
        f"const-scale diff={scale_inv_err:.1e}, Gauss+10xBurst F(1m)={f_g_step[0]:.2f}, F(256m)={f_step_256:.2f}"
    )
    results["nonstat"] = (taus_ns, f_gauss, f_g_step, f_int, f_int_sc)

    # 4. Localized CIR asymptotic states
    n_fast_ens, t_fast_ens, n_peak_ens = [], [], []
    n_macro_fast = t_macro_fast = 0.0
    for s in range(15):
        c_cir = default_config(r_probes=[1.0], lon_probes=[0.0])
        c_cir["flags"]["include_shock"] = "y"
        c_cir["background"].update({
            "n_slow_target": 20.0, "n_fast_target": 3.0,
            "t_slow_target": 5e4, "t_fast_target": 5e5,
        })
        c_cir["cir_shock"]["compression_ratio_shock"] = 2.5
        c_cir["simulation"]["fixed_seed_value"] = 3000 + s
        _, _, _, d_cir = run_simulation(c_cir)
        n_fast_ens.append(float(np.mean(d_cir["n_density"][0][-1000:])))
        t_fast_ens.append(float(np.mean(d_cir["t_temperature"][0][-1000:])))
        n_peak_ens.append(float(np.max(d_cir["n_macro"][0])))
        if s == 0:
            n_macro_fast = float(d_cir["n_macro"][0][-1])
            t_macro_fast = float(d_cir["t_macro"][0][-1])

    n_fast_mean = float(np.mean(n_fast_ens))
    t_fast_mean = float(np.mean(t_fast_ens))
    pass_t4 = (
        abs(n_macro_fast - 3.0) < 1e-4
        and abs(t_macro_fast - 5e5) < 10.0
        and abs(n_fast_mean - 3.0) < 0.25
        and abs(t_fast_mean - 5e5) < 3e4
        and n_peak_ens[0] > 28.0
    )
    print(
        f"[{'PASS' if pass_t4 else 'FAIL'}] Check 4 (Localized CIR asymptotics, M=15): "
        f"macro n_fast={n_macro_fast:.4f} (ens={n_fast_mean:.2f}), "
        f"macro T_fast={t_macro_fast:.2e} (ens={t_fast_mean:.2e}), macro peak={n_peak_ens[0]:.1f}"
    )

    # 5. HCS/HPS total pressure balance and cross-helicity sign flip
    c_hcs = default_config(r_probes=[1.0], lon_probes=[0.0])
    c_hcs["flags"]["include_hcs"] = "y"
    _, _, _, d_hcs = run_simulation(c_hcs)
    p_tot = d_hcs["p_tot_macro"][0]
    p_rel_spread = float((np.max(p_tot) - np.min(p_tot)) / np.mean(p_tot))

    def sector_sigma_c(sl):
        bz_s = d_hcs["bz"][0][sl] - np.mean(d_hcs["bz"][0][sl])
        vz_s = d_hcs["vz"][0][sl] - np.mean(d_hcs["vz"][0][sl])
        n_s = float(np.mean(d_hcs["n_density"][0][sl]))
        ba_s = ALFVEN_CONV * bz_s / np.sqrt(n_s)
        return float(2.0 * np.mean(vz_s * ba_s) / (np.mean(vz_s ** 2) + np.mean(ba_s ** 2)))

    sc_out = sector_sigma_c(slice(200, 2500))
    sc_in = sector_sigma_c(slice(-2500, -200))
    pass_t5 = (p_rel_spread < 1e-10) and (sc_out < -0.7) and (sc_in > 0.7)
    print(
        f"[{'PASS' if pass_t5 else 'FAIL'}] Check 5 (HCS/HPS pressure balance & sigma_c flip): "
        f"dP_tot/P_tot={p_rel_spread:.2e}, sigma_c(out)={sc_out:+.3f}, sigma_c(in)={sc_in:+.3f}"
    )

    # 6. WKB radial scaling of transverse fluctuations
    b_ratios, v_ratios = [], []
    for s in range(15):
        c_wkb = default_config(r_probes=[0.85, 1.12], lon_probes=[0.0, 0.0])
        c_wkb["simulation"]["enable_advective_corr"] = False
        c_wkb["simulation"]["fixed_seed_value"] = 2000 + s
        _, _, _, d_w = run_simulation(c_wkb)
        b_ratios.append(np.std(d_w["bz"][0]) / np.std(d_w["bz"][1]))
        v_ratios.append(np.std(d_w["vz"][0]) / np.std(d_w["vz"][1]))
    th_b_rat = (1.12 / 0.85) ** 1.5
    th_v_rat = (1.12 / 0.85) ** 0.5
    pass_t6 = (abs(np.mean(b_ratios) - th_b_rat) / th_b_rat < 0.05) and (abs(np.mean(v_ratios) - th_v_rat) / th_v_rat < 0.05)
    print(
        f"[{'PASS' if pass_t6 else 'FAIL'}] Check 6 (WKB radial scaling 0.85 vs 1.12 au, M=15): "
        f"db_perp ratio={np.mean(b_ratios):.3f} (th={th_b_rat:.3f}), dv_perp ratio={np.mean(v_ratios):.3f} (th={th_v_rat:.3f})"
    )

    # 7. Transverse Alfvenic coupling in Alfven units
    ra_list, sc_list, cb_list, pc_list = [], [], [], []
    for s in range(15):
        c_e19 = default_config(r_probes=[1.0], lon_probes=[0.0])
        c_e19["background"]["alfven_ratio_fast"] = 0.85
        c_e19["background"]["corr_vb_fast"] = 0.90
        c_e19["background"]["mag_comp_fast"] = 0.25
        c_e19["simulation"]["fixed_seed_value"] = 4000 + s
        _, _, _, d_e19 = run_simulation(c_e19)
        m19 = d_e19["metrics"][0]
        ra_list.append(m19["r_alfven_meas"])
        sc_list.append(m19["sigma_c"])
        cb_list.append(m19["mean_comp"])
        pc_list.append(float(np.corrcoef(d_e19["vx"][0], d_e19["b"][0])[0, 1]))

    sc_th = -(2.0 * np.sqrt(0.85) / 1.85) * 0.90
    ra_mean, sc_mean, cb_mean, pc_mean = map(float, [np.mean(ra_list), np.mean(sc_list), np.mean(cb_list), np.mean(pc_list)])
    pass_t7 = (abs(sc_mean - sc_th) < 0.03) and (abs(ra_mean - 0.85) < 0.04) and (abs(cb_mean - 0.25) < 0.04) and (abs(pc_mean) < 0.10)
    print(
        f"[{'PASS' if pass_t7 else 'FAIL'}] Check 7 (Transverse Alfvenic coupling, M=15): "
        f"r_A={ra_mean:.3f} (0.85), sigma_c={sc_mean:+.3f} (th={sc_th:+.3f}), "
        f"C_B={cb_mean:.3f} (0.25), corr(Vx,|B|)={pc_mean:+.3f}"
    )

    # 8. Log-normal thermodynamic positivity
    min_n = float(np.min(d_i["n_density"][0]))
    min_t = float(np.min(d_i["t_temperature"][0]))
    mean_n = float(np.mean(d_i["n_density"][0]))
    pass_t8 = (min_n > 0.0) and (min_t > 0.0) and (abs(mean_n - 3.0) < 0.15)
    print(
        f"[{'PASS' if pass_t8 else 'FAIL'}] Check 8 (Log-normal positivity): "
        f"min(n)={min_n:.3f} > 0, mean(n)={mean_n:.3f} (target 3.0), min(T)={min_t:.1f} K > 0"
    )

    # 9. Inter-node radial advective correlation
    c_sh = default_config()
    _, _, _, d_sh = run_simulation(c_sh)
    lags, cc_34 = lagged_corr(d_sh["bz"][3], d_sh["bz"][2], max_lag_pts=600)
    lags, cc_13 = lagged_corr(d_sh["bz"][0], d_sh["bz"][2], max_lag_pts=600)
    peak_idx = int(np.argmax(cc_34))
    peak_lag_h = lags[peak_idx] / 60.0
    exp_lag_h = (1.03 - 0.93) * AU_TO_KM / (800.0 * 3600.0)
    c34_th = float(d_sh["corr_matrix"][2, 3])
    pass_t9 = (abs(peak_lag_h - exp_lag_h) < 0.25) and (cc_34[peak_idx] > 0.40) and (np.max(np.abs(cc_13)) < 0.25)
    print(
        f"[{'PASS' if pass_t9 else 'FAIL'}] Check 9 (Inter-node advective correlation): "
        f"N4->N3 peak={cc_34[peak_idx]:.3f} (C_th={c34_th:.3f}) at lag={peak_lag_h:.2f}h (th={exp_lag_h:.2f}h); "
        f"N1-N3 max|cc|={np.max(np.abs(cc_13)):.3f}"
    )
    results["adv_corr"] = (d_sh["corr_matrix"], lags / 60.0, cc_34, cc_13, exp_lag_h, c34_th)

    # 10. Combined CIR + HCS + CME run across all 9 nodes
    c_all = default_config()
    c_all["flags"].update({"include_shock": "y", "include_hcs": "y", "flux_rope": "y"})
    _, _, _, d_all = run_simulation(c_all)
    all_finite = all(np.all(np.isfinite(d_all[k])) for k in ("bx", "by", "bz", "vx", "vy", "vz", "n_density", "t_temperature"))
    pass_t10 = all_finite and (np.min(d_all["n_density"]) > 0.0) and (np.min(d_all["t_temperature"]) > 0.0)
    print(
        f"[{'PASS' if pass_t10 else 'FAIL'}] Check 10 (Combined CIR+HCS+CME 9-node run): "
        f"all_finite={all_finite}, min(n)={np.min(d_all['n_density']):.3f}, min(T)={np.min(d_all['t_temperature']):.1f} K"
    )

    all_passed = all([pass_t1, pass_t2, pass_t3, pass_t4, pass_t5, pass_t6, pass_t7, pass_t8, pass_t9, pass_t10])
    print("=" * 78)
    print(f"BENCHMARK SUMMARY: {'ALL 10 CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 78)
    return results


def generate_paper_figures(audit_results):
    print("\nGenerating figures in ./figures/ ...")
    colors9 = cm.rainbow(np.linspace(0, 1, 9))

    # Fig. 1: Constellation geometry, correlation matrix C_ij, and lagged coherence
    corr_mat, lag_h, cc_34, cc_13, exp_lag_h, c34_th = audit_results["adv_corr"]
    fig = plt.figure(figsize=(13.5, 4.3))

    ax1 = fig.add_subplot(1, 3, 1, projection="polar")
    ax1.set_theta_zero_location("E")
    ax1.set_theta_direction(1)
    ax1.plot(0, 0, "o", markersize=13, color="gold", label="Sun")
    th = np.linspace(0, 2 * np.pi, 200)
    ax1.plot(th, np.ones_like(th), "k--", alpha=0.35)
    ax1.plot(0, 1.0, "o", markersize=8, color="blue", label="Earth")
    for i in range(9):
        ax1.plot(
            np.radians(DEFAULT_SHIELD_LON_DEG[i]),
            DEFAULT_SHIELD_R_AU[i],
            "D",
            markersize=6,
            color=colors9[i],
            markeredgecolor="k",
            label=rf"$\mathrm{{N}}_{{{i+1}}}$",
        )
    ax1.set_ylim(0, 1.45)
    ax1.set_yticks([0.5, 1.0, 1.5])
    ax1.set_yticklabels([r"$0.5\ \mathrm{au}$", r"$1.0\ \mathrm{au}$", r"$1.5\ \mathrm{au}$"])
    ax1.set_title("(a) 9-node constellation geometry", pad=12)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=7.5, frameon=False)

    ax2 = fig.add_subplot(1, 3, 2)
    im = ax2.imshow(corr_mat, vmin=0, vmax=1, cmap="viridis")
    ax2.set_xticks(range(9))
    ax2.set_yticks(range(9))
    ax2.set_xticklabels([rf"$\mathrm{{N}}_{{{i+1}}}$" for i in range(9)], fontsize=8)
    ax2.set_yticklabels([rf"$\mathrm{{N}}_{{{i+1}}}$" for i in range(9)], fontsize=8)
    ax2.set_title(r"(b) Advective correlation matrix $C_{ij}$")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(lag_h, cc_34, "b-", lw=1.4, label=r"Radially aligned ($\mathrm{N}_4 \to \mathrm{N}_3$)")
    ax3.plot(lag_h, cc_13, "gray", lw=1.0, alpha=0.8, label=r"Azimuthally separated ($\mathrm{N}_1$--$\mathrm{N}_3$)")
    ax3.axvline(exp_lag_h, color="r", ls="--", lw=1.2, label=rf"$\Delta r/V = {exp_lag_h:.2f}\ \mathrm{{h}}$")
    ax3.axhline(c34_th, color="b", ls=":", lw=1.1, label=rf"$C_{{34}} = {c34_th:.2f}$")
    ax3.set_xlim(-10, 10)
    ax3.set_xlabel(r"Time lag $\tau\,\,[\mathrm{h}]$")
    ax3.set_ylabel(r"Cross-correlation of $B_z$")
    ax3.set_title("(c) Lagged inter-node coherence")
    ax3.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig("figures/fig1_constellation_corr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 2: Multi-point localized CIR
    c_cir = default_config()
    c_cir["flags"]["include_shock"] = "y"
    c_cir["background"].update({
        "n_slow_target": 20.0, "n_fast_target": 3.0,
        "t_slow_target": 5e4, "t_fast_target": 5e5,
    })
    c_cir["cir_shock"]["compression_ratio_shock"] = 2.5
    t_h, _, _, d_cir = run_simulation(c_cir)

    fig, axs = plt.subplots(3, 1, figsize=(8.5, 9.0), sharex=True)
    for i in range(9):
        axs[0].plot(t_h, d_cir["v"][i], color=colors9[i], lw=0.9, label=rf"$\mathrm{{N}}_{{{i+1}}}$", alpha=0.85)
        axs[1].plot(t_h, d_cir["n_density"][i], color=colors9[i], lw=0.9, alpha=0.85)
        axs[2].plot(t_h, d_cir["t_temperature"][i], color=colors9[i], lw=0.9, alpha=0.85)
    axs[0].set_ylabel(r"$|V|\,\,[\mathrm{km\,s}^{-1}]$")
    axs[0].set_title("Solar wind speed")
    axs[0].legend(ncol=3, fontsize=7.5, loc="upper left")
    axs[1].set_ylabel(r"$n\,\,[\mathrm{cm}^{-3}]$")
    axs[1].set_title("Proton density (localized CIR compression)")
    axs[2].set_ylabel(r"$T\,\,[\mathrm{K}]$")
    axs[2].set_title("Proton temperature")
    axs[2].set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    axs[2].set_xlim(0, t_h[-1])
    fig.tight_layout()
    fig.savefig("figures/fig2_cir_multipoint.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 3: Multi-point pressure-balanced HCS/HPS crossing
    c_hcs = default_config()
    c_hcs["flags"]["include_hcs"] = "y"
    t_h, _, _, d_hcs = run_simulation(c_hcs)

    fig, axs = plt.subplots(5, 1, figsize=(8.5, 11.5), sharex=True)
    for i in range(9):
        axs[0].plot(t_h, d_hcs["bx"][i], color=colors9[i], lw=0.8, label=rf"$\mathrm{{N}}_{{{i+1}}}$", alpha=0.85)
        axs[1].plot(t_h, d_hcs["by"][i], color=colors9[i], lw=0.8, alpha=0.85)
        axs[2].plot(t_h, d_hcs["b"][i], color=colors9[i], lw=0.8, alpha=0.85)
        axs[3].plot(t_h, d_hcs["n_density"][i], color=colors9[i], lw=0.8, alpha=0.85)
        axs[4].plot(t_h, d_hcs["t_temperature"][i], color=colors9[i], lw=0.8, alpha=0.85)
    axs[0].axhline(0, color="r", ls="--", lw=1.0)
    axs[0].set_ylabel(r"$B_x\,\,[\mathrm{nT}]$")
    axs[0].legend(ncol=3, fontsize=7, loc="upper right")
    axs[1].axhline(0, color="r", ls="--", lw=1.0)
    axs[1].set_ylabel(r"$B_y\,\,[\mathrm{nT}]$")
    axs[2].set_ylabel(r"$|B|\,\,[\mathrm{nT}]$")
    axs[3].set_ylabel(r"$n\,\,[\mathrm{cm}^{-3}]$")
    axs[4].set_ylabel(r"$T\,\,[\mathrm{K}]$")
    axs[4].set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
    axs[4].set_xlim(0, t_h[-1])
    fig.suptitle("Multi-point HCS and pressure-balanced HPS crossing", y=0.995)
    fig.tight_layout()
    fig.savefig("figures/fig3_hcs_multipoint.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 4: ESS zeta_q calibration, N-invariance, and intermittency vs non-stationarity
    (
        taus_8k, fl_8k_ln, fl_8k_ln_sd, taus_16k, fl_16k_ln,
        q_vals, z_8k_ln, z_8k_ln_sd, z_th_ln, z_8k_pm, z_8k_pm_sd, z_th_pm,
    ) = audit_results["cal"]
    taus_ns, f_gauss, f_g_step, f_int, f_int_sc = audit_results["nonstat"]

    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))

    z_rsh_07 = 1.0 - np.log2(0.70 ** (q_vals / 3.0) + 0.30 ** (q_vals / 3.0))
    axs[0].plot(q_vals, q_vals / 3.0, "k:", lw=1.2, label=r"K41 ($q/3$)")
    axs[0].plot(q_vals, z_rsh_07, "g-", lw=1.5, alpha=0.7, label=r"Obs. RSH ($p_{\mathrm{RSH}}=0.70$)")
    axs[0].plot(q_vals, z_th_ln, "r--", lw=1.4, label=r"Log-normal ($\lambda^2=0.02$)")
    axs[0].errorbar(q_vals, z_8k_ln, yerr=z_8k_ln_sd, fmt="ro", ms=4.5, capsize=3, label="Log-normal ensemble (ESS)")
    axs[0].errorbar(q_vals + 0.08, z_8k_pm, yerr=z_8k_pm_sd, fmt="bs", ms=4.0, capsize=3, label=r"Confined $p_{\mathrm{sim}}=0.60$ (ESS)")
    axs[0].set_xlabel(r"Moment order $q$")
    axs[0].set_ylabel(r"$\zeta_q$")
    axs[0].set_title(r"(a) ESS structure-function calibration $\zeta_q$")
    axs[0].legend(fontsize=7.0, loc="upper left")

    axs[1].errorbar(taus_8k, fl_8k_ln, yerr=fl_8k_ln_sd, fmt="ko-", ms=4, capsize=2.5, label=r"$N=8192$ ($5.7\ \mathrm{d}$)")
    axs[1].semilogx(taus_16k[: len(taus_8k)], fl_16k_ln[: len(taus_8k)], "rs--", ms=4, lw=1.2, label=r"$N=16384$ ($11.4\ \mathrm{d}$)")
    axs[1].axhline(3.0, color="b", ls="--", lw=1.1, label=r"Gaussian ($\mathcal{F}=3$)")
    axs[1].axvline(60.0, color="gray", ls=":", lw=1.3, label=r"$T_{\mathrm{break}} = 60\ \mathrm{min}$")
    axs[1].set_xscale("log")
    axs[1].set_xlabel(r"Timescale $\tau\,\,[\mathrm{min}]$")
    axs[1].set_ylabel(r"$\mathcal{F}(\tau)$")
    axs[1].set_title(r"(b) $N$-invariance and inertial confinement")
    axs[1].legend(fontsize=7.5, loc="upper right")

    axs[2].semilogx(taus_ns, f_gauss, "g--", lw=1.3, label=r"Stationary Gaussian ($\lambda^2=0$)")
    axs[2].semilogx(taus_ns, f_g_step, "m^-", ms=4, lw=1.2, label=r"Gaussian + $15\%$ ($10\times$ variance burst)")
    axs[2].semilogx(taus_ns, f_int, "ko-", ms=4, lw=1.2, label=r"Intermittent ($\lambda^2=0.02$)")
    axs[2].semilogx(taus_ns, f_int_sc, "c+", ms=6, mew=1.3, label=r"Same $\times 4$ constant variance")
    axs[2].axhline(3.0, color="b", ls=":", lw=1.0, label=r"Gaussian ($\mathcal{F}=3$)")
    axs[2].set_xlabel(r"Timescale $\tau\,\,[\mathrm{min}]$")
    axs[2].set_ylabel(r"$\mathcal{F}(\tau)$")
    axs[2].set_title("(c) Intermittency vs non-stationarity")
    axs[2].legend(fontsize=7.0, loc="upper right")

    fig.tight_layout()
    fig.savefig("figures/fig4_turbulence_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figs. 5 & 6: Slow wind and fast wind spectral and statistical diagnostics
    for w_type, fname in [("Slow", "fig5_slow_wind_spectra.png"), ("Fast", "fig6_fast_wind_spectra.png")]:
        c_w = default_config(r_probes=[1.0], lon_probes=[0.0])
        c_w["flags"]["wind_type"] = w_type
        _, taus_w, _, d_w = run_simulation(c_w)

        fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.8))
        plot_psd(
            axs[0],
            d_w["psd_freqs"][0],
            d_w["psd_dir_b"][0],
            d_w["y_ref_b_53"][0],
            d_w["y_ref_b_1"][0],
            rf"{w_type} wind trace PSD of $\mathbf{{B}}$",
            r"$\mathrm{PSD}\,\,[\mathrm{nT}^2\,\mathrm{Hz}^{-1}]$",
            c_w["flags"],
            1.0 / c_w["simulation"]["t_break"],
        )
        plot_mag_compressibility(
            axs[1],
            d_w["comp_freqs"][0],
            d_w["mag_comp"][0],
            r"Magnetic compressibility $C_B(f)$",
            mean_comp=d_w["metrics"][0]["mean_comp"],
        )
        plot_flatness(axs[2], taus_w, d_w["flatness_b"][0], 60.0, r"Flatness $\mathcal{F}(\tau)$ of $B_z$")
        fig.tight_layout()
        fig.savefig(f"figures/{fname}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig. 7: CME core intersection vs flank shock/sheath encounter
    c_cme = default_config()
    c_cme["flags"]["flux_rope"] = "y"
    c_cme["cme"]["phi_cme_deg"] = 0.0
    c_cme["cme"]["lambda_cme_deg"] = 0.0
    c_cme["cme"]["half_width_cme_deg"] = 12.0
    c_cme["cme"]["shock_width_ratio"] = 1.6
    t_h, _, _, d_cme = run_simulation(c_cme)

    fig, axs = plt.subplots(4, 2, figsize=(12.5, 9.5), sharex=True)
    for col, (idx, label_title) in enumerate([
        (0, r"Node 1 (Core MC + Sheath)"),
        (7, r"Node 8 (Flank Shock/Sheath Only)"),
    ]):
        cb = d_cme["cme_bounds"][idx]
        sb = d_cme["sheath_bounds"][idx]
        for r_ax, (arr, ylab, zline) in enumerate([
            (d_cme["by"][idx], r"$B_y\,\,[\mathrm{nT}]$", True),
            (d_cme["bz"][idx], r"$B_z\,\,[\mathrm{nT}]$", True),
            (d_cme["b"][idx], r"$|B|\,\,[\mathrm{nT}]$", False),
            (d_cme["v"][idx], r"$|V|\,\,[\mathrm{km\,s}^{-1}]$", False),
        ]):
            ax = axs[r_ax, col]
            ax.plot(t_h, arr, "k-", lw=0.9)
            if zline:
                ax.axhline(0, color="r", ls="--", lw=0.8)
            if not np.isnan(sb[0]):
                ax.axvspan(sb[0], sb[1], color="blue", alpha=0.15, label="Sheath")
            if not np.isnan(cb[0]):
                ax.axvspan(cb[0], cb[1], color="red", alpha=0.15, label="CME (MC)")
            if col == 0:
                ax.set_ylabel(ylab)
            if r_ax == 0:
                ax.set_title(label_title)
                ax.legend(fontsize=8, loc="upper right")
        axs[3, col].set_xlabel(r"$\mathrm{Time}\,\,[\mathrm{h}]$")
        axs[3, col].set_xlim(35, 95)

    fig.tight_layout()
    fig.savefig("figures/fig7_cme_core_vs_flank.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Done. Figures saved in ./figures/.")


if __name__ == "__main__":
    res = run_verification_suite()
    generate_paper_figures(res)
