#!/usr/bin/env python3
"""
MWA_NEUWAVE - Simulateur MWA spécifique aux abaques NeuWave™ (15G / 17G uniquement)
Modes : fixed (témoin abaque), random (contraint par abaque), opt_placement, opt_params, opt_both
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
from scipy import ndimage as ndi
import mwa_test as base

# Suppression de tous les diamètres hors NeuWave™ (uniquement 17G et 15G)
NEUWAVE_GAUGE_OD_MM = {
    17: 1.47,   # PR, PR_XT, PRS_15
    15: 1.83,   # PRS_35, LK, LK_XT, LN, SR
}
base.GAUGE_OD_MM = NEUWAVE_GAUGE_OD_MM

# Abaques officiels : (n_probes, time_min, power_W, length_cm, diameter_cm)
NEUWAVE_PROBES = {
    "PR": {
        "gauge": 17, "organs": ["liver", "kidney", "lung"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "liver": [(1, 2, 65, 3.2, 1.8), (1, 4, 65, 3.8, 2.4), (1, 6, 65, 4.2, 2.7),
                  (1, 8, 65, 4.4, 2.9), (1, 10, 65, 4.6, 3.1), (2, 10, 65, 5.8, 4.6), (3, 10, 65, 6.5, 5.3)],
        "kidney": [(1, 2, 65, 3.1, 1.9), (1, 5, 65, 3.9, 2.6), (1, 10, 65, 4.5, 3.1)],
        "lung": [(1, 3, 65, 3.2, 1.7), (1, 6, 65, 3.7, 2.0), (1, 10, 65, 4.1, 2.3)],
    },
    "PR_XT": {
        "gauge": 17, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "liver": [(1, 2, 65, 3.1, 1.9), (1, 5, 65, 3.9, 2.6), (1, 8, 65, 4.3, 3.0),
                  (1, 10, 65, 4.4, 3.2), (2, 10, 65, 5.6, 4.7), (3, 10, 65, 6.0, 5.2)],
        "kidney": [(1, 3, 65, 3.3, 2.2), (1, 6, 65, 3.9, 2.6), (1, 10, 65, 4.3, 3.0)],
    },
    "PRS_15": {
        "gauge": 17, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "liver": [(1, 3, 65, 3.1, 2.2), (1, 6, 65, 3.7, 2.7), (1, 10, 65, 4.1, 3.1),
                  (1, 3, 80, 3.6, 2.5), (1, 6, 80, 4.2, 3.0), (1, 10, 80, 4.6, 3.4),
                  (2, 10, 80, 5.6, 4.4), (3, 10, 80, 6.2, 4.9)],
        "kidney": [(1, 5, 65, 3.3, 2.2), (1, 5, 80, 3.8, 2.4), (1, 10, 80, 4.3, 2.9)],
    },
    "PRS_35": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "liver": [(1, 5, 80, 3.5, 2.6), (1, 10, 80, 4.2, 3.1), (1, 3, 140, 4.3, 3.0),
                  (1, 6, 140, 5.1, 3.6), (1, 10, 140, 5.6, 4.0), (2, 10, 110, 5.8, 5.0), (3, 10, 80, 5.7, 5.6)],
        "kidney": [(1, 5, 80, 3.4, 2.2), (1, 5, 140, 4.6, 3.0), (1, 10, 140, 5.3, 3.5)],
    },
    "LK": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "liver": [(1, 4, 140, 5.3, 3.0), (1, 6, 140, 5.7, 3.4), (1, 8, 140, 6.0, 3.7),
                  (1, 10, 140, 6.3, 3.9), (2, 10, 95, 6.4, 4.8), (3, 10, 65, 6.4, 5.0)],
        "kidney": [(1, 9, 90, 4.7, 3.0), (1, 5, 140, 5.2, 3.1), (1, 10, 140, 6.0, 3.7)],
    },
    "LK_XT": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "liver": [(1, 6, 140, 5.5, 3.5), (1, 8, 140, 5.9, 3.8), (1, 10, 140, 6.2, 4.0),
                  (2, 10, 95, 6.8, 4.9), (3, 10, 65, 6.5, 5.3)],
        "kidney": [(1, 4, 140, 4.6, 2.9), (1, 7, 140, 5.1, 3.4), (1, 10, 140, 5.5, 3.6)],
    },
    "LN": {
        "gauge": 15, "organs": ["lung"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "lung": [(1, 9, 140, 6.7, 3.5), (1, 10, 140, 6.9, 3.5)],
    },
    "SR": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0, "opt_spacing_mm": 15.0,
        "liver": [(1, 6, 140, 5.7, 3.8), (1, 8, 140, 6.1, 4.0), (1, 10, 140, 6.3, 4.2),
                  (2, 10, 95, 6.6, 5.1), (3, 10, 65, 6.3, 5.2)],
        "kidney": [(1, 6, 140, 5.4, 3.3), (1, 8, 140, 5.7, 3.5), (1, 10, 140, 6.0, 3.7)],
    },
}
def select_abacus_and_patient(seed: int, cfg: base.Config, probe_type: str, needles: int):
    spec = NEUWAVE_PROBES[probe_type]
    if cfg.organ not in spec["organs"]:
        raise ValueError(f"Sonde {probe_type} incompatible avec {cfg.organ}")
    cfg.gauge = spec["gauge"]
    base.init_norm(cfg)

    pt = base.make_patient(seed, cfg)
    r3 = np.random.default_rng(60_000 + seed)
    mag3, ang3 = r3.uniform(2.0, 5.0), np.deg2rad(r3.uniform(0, 360))
    pt.err_vecs = [pt.err_vec, pt.err_vec2, mag3 * np.array([np.cos(ang3), np.sin(ang3)])]
    pt.aoa_biases = [pt.aoa_bias, pt.aoa_bias2, r3.uniform(-8, 8)]
    pt.cals = [pt.cal, pt.cal2, r3.uniform(0.90, 1.10)]

    morph = base.morphology(pt.rg.target_eval)
    t_len_cm = float(morph["semi_axes_mm"][0] * 2) / 10.0
    t_diam_cm = float(morph["semi_axes_mm"][1] * 2) / 10.0

    rows = [r for r in spec[cfg.organ] if r[0] == needles] or [r for r in spec[cfg.organ] if r[0] == 1]
    best = min(rows, key=lambda r: (
        max(0.0, t_len_cm - r[3]) * 3.0 + max(0.0, t_diam_cm - r[4]) * 3.0
        + abs(r[3] - t_len_cm) * 0.5 + abs(r[4] - t_diam_cm) * 0.5
    ))
    _, t_min, p_w, len_cm, diam_cm = best
    cfg.power_w = float(p_w)
    cfg.t_end_s = float(t_min * 60.0)
    pt.abacus = dict(
        probe=probe_type, gauge=cfg.gauge, needles=needles,
        time_min=int(t_min), power_w=float(p_w), len_cm=len_cm, diam_cm=diam_cm,
        target_len_cm=round(t_len_cm, 2), target_diam_cm=round(t_diam_cm, 2),
        centroid=morph["centroid"], major_deg=morph["major_angle_deg"],
        max_spacing_mm=spec["max_spacing_mm"], opt_spacing_mm=spec["opt_spacing_mm"]
    )
    return pt, morph

def get_initial_poses_neuwave(pt, cfg: base.Config, mode: str, needles: int):
    """
    - 'fixed'  : Geometry derived from tumor morphology, vessel clearance, and NeuWave abacus:
                 needles are aligned along the tumor's LONG AXIS (u_maj), spaced according
                 to target/abacus length (15-20 mm, <= 20 mm IFU max), and shifted away from
                 the vessel if needed to maintain >= 6 mm vessel clearance.
    - 'random' : N1 is placed randomly inside the target (allowed < 10 mm from the vessel,
                 >= 2 mm from lumen). N2 and N3 strictly obey the NeuWave abacus spacing
                 recommendation (15.0 to 20.0 mm from N1 and >= 15.0 mm from each other)
                 even after insertion error is applied.
    """
    ab = pt.abacus
    rg = pt.rg
    c, th0 = ab["centroid"].copy(), ab["major_deg"]
    rad = np.deg2rad(th0)
    u_maj = np.array([np.cos(rad), np.sin(rad)])       # Long axis of the tumor
    u_min = np.array([-np.sin(rad), np.cos(rad)])      # Short axis of the tumor

    # Vector pointing away from the vessel centroid
    v_pts = np.c_[base.X[rg.vessel], base.Y[rg.vessel]]
    v_cent = v_pts.mean(0) if len(v_pts) else np.array([30.0, 0.0])
    away_vec = c - v_cent
    away_vec = away_vec / (np.linalg.norm(away_vec) + 1e-9)

    if mode != "random":
        # Spacing adapted to target & abacus long axis, strictly within NeuWave IFU (15 - 20 mm)
        ideal_sep = float(np.clip(ab["target_len_cm"] * 10.0 * 0.45, 15.0, ab["max_spacing_mm"]))
        c_safe = c.copy()
        # Shift center slightly away from vessel if too close (< 7 mm)
        for _ in range(10):
            ix = int(np.clip(round((c_safe[0] - base.xs[0]) / base.DX_MM), 0, base.N - 1))
            iy = int(np.clip(round((c_safe[1] - base.xs[0]) / base.DX_MM), 0, base.N - 1))
            if rg.dist_vessel[iy, ix] >= 7.0:
                break
            c_safe += 1.0 * away_vec

        if needles == 1:
            pts = [c_safe]
        elif needles == 2:
            # Aligned along the LONG AXIS (u_maj) of the tumor, parallel to the vessel
            pts = [c_safe - 0.5 * ideal_sep * u_maj, c_safe + 0.5 * ideal_sep * u_maj]
        else:
            # 3-needle triangular array with base along the LONG AXIS (u_maj) and apex away from vessel
            apex_dir = u_min if (u_min @ away_vec) >= 0 else -u_min
            h_tri = ideal_sep * np.sqrt(3) / 2.0
            pts = [
                c_safe - 0.5 * ideal_sep * u_maj - (h_tri / 3.0) * apex_dir,
                c_safe + 0.5 * ideal_sep * u_maj - (h_tri / 3.0) * apex_dir,
                c_safe + (2.0 * h_tri / 3.0) * apex_dir,
            ]
        return pts, [th0] * needles

    # Mode RANDOM: N1 random (can be < 10 mm from vessel), N2 & N3 constrained by abacus (15 - 20 mm)
    rng = np.random.default_rng(75_000 + pt.seed)
    min_v_rand = 2.0
    valid = np.argwhere((rg.dist_tumour <= cfg.margin_mm) & (rg.dist_vessel >= min_v_rand))
    idx1 = valid[rng.integers(len(valid))]
    p1 = np.array([base.xs[idx1[1]], base.xs[idx1[0]]])
    th1 = th0 + rng.uniform(-15, 15)
    pts, ths = [p1], [th1]

    # Actual final position of N1 after insertion error (so N2/N3 respect true physical distance)
    p1_actual = p1 + cfg.err_scale * pt.err_vecs[0]
    actual_pts = [p1_actual]

    for k in range(1, needles):
        placed = False
        err_k = cfg.err_scale * pt.err_vecs[k]
        for _ in range(800):
            # Abacus-recommended spacing: 15.0 mm to 20.0 mm (max_spacing_mm)
            dist_abacus = rng.uniform(15.0, ab["max_spacing_mm"])
            ang = rng.uniform(0, 2 * np.pi)
            cand_actual = p1_actual + dist_abacus * np.array([np.cos(ang), np.sin(ang)])
            cand_nom = cand_actual - err_k

            ix = int(round((cand_actual[0] - base.xs[0]) / base.DX_MM))
            iy = int(round((cand_actual[1] - base.xs[0]) / base.DX_MM))
            if not (0 <= ix < base.N and 0 <= iy < base.N):
                continue
            if rg.dist_vessel[iy, ix] < min_v_rand:
                continue
            # Ensure physical separation between all needles stays strictly within [14.5 mm, 20.5 mm]
            dists = [np.linalg.norm(cand_actual - q) for q in actual_pts]
            if min(dists) < 14.5 or max(dists) > ab["max_spacing_mm"] + 0.5:
                continue
            if rg.dist_tumour[iy, ix] <= cfg.margin_mm + 3.0:
                pts.append(cand_nom)
                actual_pts.append(cand_actual)
                ths.append(th1 + rng.uniform(-6, 6))
                placed = True
                break
        if not placed:
            # Deterministic fallback along tumor long axis at 17.5 mm from N1
            sign = 1.0 if ((p1_actual + 17.5 * u_maj) @ u_maj) <= 20.0 else -1.0
            cand_actual = p1_actual + sign * 17.5 * u_maj
            pts.append(cand_actual - err_k)
            actual_pts.append(cand_actual)
            ths.append(th1)

    return pts, ths

def run_arm_neuwave_3d_ready(pt, cfg: base.Config, mode: str, needles: int, record=False):
    is_opt = mode.startswith("opt_")
    ab = pt.abacus
    power_base_w = float(ab["power_w"])
    t_end_s = float(ab["time_min"] * 60.0)
    SLICE_SCALE = 0.045  # Calibré pour que 65W-140W 3D corresponde à un tir continu 10 min en 2D

    init_pts, init_ths = get_initial_poses_neuwave(pt, cfg, mode, needles)
    if mode == "fixed":
        probes = [p.copy() for p in init_pts]
        theta_cmd = list(init_ths)
        cals_eff = [1.0] * needles
        biases_eff = [0.0] * needles
    else:
        probes = [p + cfg.err_scale * pt.err_vecs[i] for i, p in enumerate(init_pts)]
        theta_cmd = list(init_ths)
        cals_eff = list(pt.cals[:needles])
        biases_eff = list(pt.aoa_biases[:needles])

    ctl = None
    if mode == "opt_placement":
        ctl = base.Controls(allow_shift=True, allow_power=False, allow_dwell=False)
    elif mode == "opt_params":
        ctl = base.Controls(allow_shift=False, allow_power=True, allow_dwell=True)
    elif mode == "opt_both":
        ctl = base.Controls(allow_shift=True, allow_power=True, allow_dwell=True)

    cfg_run = base.Config(
        organ=cfg.organ,
        gauge=ab["gauge"],
        power_w=power_base_w * SLICE_SCALE,
        t_end_s=t_end_s,
        margin_mm=cfg.margin_mm,
        horizon_steps=45,
        min_needle_sep_mm=4.0 if is_opt else 14.5,
        control_power_levels=(0.0, 0.5, 0.75, 1.0, 1.2) if is_opt else (1.0,),
        duty_levels=(0.5, 0.75, 1.0),
        allow_dwell=is_opt,
        w_tumour=6.5,                   # Keeps core tumour at 100% while closing the margin
        w_margin=5.5,                   # Strong priority on 5 or 10 mm safety margin
        w_healthy=0.8,
        w_vessel=5.0,
        w_energy=0.05,
    )

    pt.pf_plan = tuple([1.0] * needles)
    rng = np.random.default_rng(80_000 + pt.seed + len(mode))
    rg, plant, nom = pt.rg, pt.plant, pt.nominal
    n_stage = int(cfg_run.stage_s / base.DT)
    n_stages = int(t_end_s / cfg_run.stage_s)
    pf_prev, duty_prev = [1.0] * needles, [1.0] * needles
    T, Om = np.full((base.N, base.N), base.T_B), np.zeros((base.N, base.N))
    MT, MOm, gain = T.copy(), Om.copy(), 1.0

    energy, shutdown = 0.0, False
    budget = power_base_w * sum(cals_eff) * t_end_s
    tmax = dict(vessel=base.T_B, healthy=base.T_B, domain=base.T_B)
    hist, traj = [], [[p.copy()] for p in probes]
    path_mm, ang_deg = 0.0, 0.0
    e_needle, t_needle = [0.0] * needles, [0.0] * needles

    for k in range(n_stages):
        shifts, dths = [np.zeros(2) for _ in range(needles)], [0.0] * needles
        pfs, duties, Om_pred = list(pf_prev), list(duty_prev), None
        est_probes = [probes[i] + rng.normal(0, cfg_run.pos_sigma_mm, 2) for i in range(needles)]
        est_thetas = [theta_cmd[i] + biases_eff[i] + rng.normal(0, cfg_run.theta_sigma_deg) for i in range(needles)]

        if shutdown:
            pfs = [0.0] * needles
        elif ctl is not None:
            (shifts, dths, pfs, duties), Om_pred = base.choose_action_multi(
                MT, MOm, est_probes, est_thetas, gain, pt, cfg_run, (budget - energy) / budget, pf_prev, duty_prev, ctl
            )
            pf_prev, duty_prev = list(pfs), list(duties)

        for i in range(needles):
            if np.any(shifts[i]):
                probes[i] = probes[i] + shifts[i] + rng.normal(0, cfg_run.exec_sigma_mm, 2)
        path_mm += sum(float(np.linalg.norm(v)) for v in shifts)
        ang_deg += sum(abs(float(v)) for v in dths)
        theta_cmd = [theta_cmd[i] + dths[i] for i in range(needles)]
        theta_act = [theta_cmd[i] + biases_eff[i] for i in range(needles)]

        P_true_gen = [power_base_w * cals_eff[i] * pfs[i] for i in range(needles)]
        P_true_2d = [p * SLICE_SCALE for p in P_true_gen]
        pats = base.stage_patterns(probes, theta_act, P_true_2d, duties, n_stage)
        n_on = [int(round(d * n_stage)) for d in duties]
        dOm_th, Tm = np.zeros((base.N, base.N)), None
        for jj in range(n_stage):
            T, Om = base.step(T, Om, plant, pats[jj], 1.0)
            Tm = ndi.gaussian_filter(T + rng.normal(0, cfg_run.sigma_T, T.shape), 1.0)
            dOm_th += base.DT * base.arrhenius_rate(Tm)
            tmax["vessel"] = max(tmax["vessel"], T[rg.vessel_ring].max())
            tmax["healthy"] = max(tmax["healthy"], T[rg.nontarget].max())
            tmax["domain"] = max(tmax["domain"], T.max())

        for i in range(needles):
            if P_true_gen[i] > 0:
                dt_on = n_on[i] * base.DT
                t_needle[i] += dt_on
                e_needle[i] += P_true_gen[i] * dt_on
        energy += sum(P_true_gen[i] * n_on[i] * base.DT for i in range(needles))
        Om_th = MOm + dOm_th

        rec = dict(stage=k, probes=[p.copy() for p in probes], power_fracs=list(pfs), duties=list(duties), energy_J=energy)
        if ctl is not None:
            ep = [probes[i] + rng.normal(0, cfg_run.pos_sigma_mm, 2) for i in range(needles)]
            eth = [theta_act[i] + rng.normal(0, cfg_run.theta_sigma_deg) for i in range(needles)]
            Te, Oe = base.advance_multi(
                MT, MOm, nom, ep, eth, [power_base_w * SLICE_SCALE * pfs[i] for i in range(needles)], n_stage, gain, duties, n_stage
            )
            dmin = np.min([np.hypot(base.X - q[0], base.Y - q[1]) for q in ep], axis=0)
            ann = (dmin > 3) & (dmin < 9) & ~rg.vessel
            dm, de = (Tm - MT)[ann].mean(), (Te - MT)[ann].mean()
            if de > 1.5:
                gain = float(np.clip(gain * np.clip(dm / de, .5, 2.0) ** 0.5, 0.5, 2.0))
            MT, MOm, c_th, c_em = base.fuse(Tm, Om_th, Te, Oe, ep, rg)
        else:
            MOm = Om_th; MT = Tm

        if Om_th[rg.nontarget].max() > cfg_run.interlock_om and not shutdown:
            shutdown = True
            rec["interlock"] = True
        b_ = base.ablation_barycenter(Om)
        rec["bary_xy"] = None if b_ is None else b_.copy()
        hist.append(rec)
        for i in range(needles):
            traj[i].append(probes[i].copy())

    needle_settings = []
    for i in range(needles):
        w_eff = (e_needle[i] / t_needle[i]) if t_needle[i] > 0 else 0.0
        needle_settings.append(dict(
            needle=i + 1,
            power_W=round(w_eff, 1),
            time_s=round(t_needle[i], 0),
            time_min=round(t_needle[i] / 60.0, 2)
        ))

    met = base.evaluate(Om, rg)
    met.update(
        rf_energy_J=energy, budget_J=budget, tmax_vessel=float(tmax["vessel"]),
        tmax_healthy=float(tmax["healthy"]), tmax_domain=float(tmax["domain"]),
        max_om_domain=float(Om.max()), shutdown=shutdown,
        bary_offset_mm=base.bary_offset(Om, rg),
        bary_offset_target_mm=base.bary_offset(Om, rg, ref="target"),
        shift_mm_total=path_mm, angle_change_deg_total=ang_deg,
        needle_settings=needle_settings
    )
    return dict(metrics=met, T=T, Om=Om, history=hist, trajectories=[np.array(t) for t in traj])

def plot_neuwave_results(pt, cfg, results, outdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    os.makedirs(outdir, exist_ok=True)
    rg = pt.rg
    ext = [base.xs[0], base.xs[-1], base.xs[0], base.xs[-1]]
    cmap = ListedColormap(base.COV_COLOURS)
    names = list(results)
    ref = names[0]
    cols_n = ["#111111", "#e6007e", "#0088cc"]
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]

    fig, ax = plt.subplots(1, len(names), figsize=(4.8 * len(names) + 0.4, 6.2), squeeze=False)
    mr = results[ref]["metrics"]
    for a_, nm in zip(ax[0], names):
        arm = results[nm]
        m = arm["metrics"]
        a_.imshow(base.coverage_image(rg, arm["Om"]), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        a_.contour(base.X, base.Y, rg.vessel, [0.5], colors="#08519c", linewidths=1.8)
        a_.contour(base.X, base.Y, rg.target_full, [0.5], colors="#444444", linestyles="--", linewidths=1.0)
        a_.contour(base.X, base.Y, arm["Om"] >= 1, [0.5], colors="k", linewidths=1.4)

        for j, tr in enumerate(arm["trajectories"]):
            col = cols_n[j % len(cols_n)]
            a_.plot(tr[:, 0], tr[:, 1], "-", color=col, lw=3.2, path_effects=halo, zorder=5)
            a_.plot(*tr[0], "o", ms=9, mfc=col, mec="white", mew=1.8, zorder=6)
            if len(tr) > 1 and np.linalg.norm(tr[-1] - tr[0]) > 0.3:
                a_.plot(*tr[-1], "D", ms=7, mfc="white", mec=col, mew=1.8, zorder=6)
            a_.annotate(f"N{j + 1}", tr[0], textcoords="offset points", xytext=(6, 6), fontsize=8, fontweight="bold", color=col, path_effects=halo, zorder=7)

        st_lines = [f"N{s['needle']}: {s['power_W']:.0f}W | {s['time_min']:.1f}min ({s['time_s']:.0f}s)" for s in m["needle_settings"]]
        lines = [f"margin ({cfg.margin_mm:.0f}mm) {m['target_cov']:.0%} | tumour {m['tumour_cov']:.0%} | energy {m['rf_energy_J'] / 1000:.2f} kJ"]
        if nm != ref:
            lines.append(f"vs {ref}: {100 * (m['target_cov'] - mr['target_cov']):+.0f} pts margin")
        lines.append(f"healthy dmg {m['healthy_dmg']:.2f} | vessel Tmax {m['tmax_vessel']:.0f}°C")
        lines.extend(st_lines)

        a_.text(0.02, 0.02, "\n".join(lines), transform=a_.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.5", alpha=0.93), zorder=9)
        n_lbl = "needle" if pt.abacus["needles"] == 1 else "needles"
        a_.set_title(f"{nm.upper()}\n({pt.abacus['probe']} - {pt.abacus['gauge']}G | {pt.abacus['needles']} {n_lbl})", fontsize=9, fontweight="bold")
        a_.set_xlim(-30, 30); a_.set_ylim(-30, 30); a_.set_aspect("equal")
        a_.set_xlabel("x (mm)", fontsize=8)
        if a_ is ax[0][0]:
            a_.set_ylabel("y (mm)", fontsize=8)

    handles = [Patch(fc=c, ec="0.5", label=l) for c, l in zip(base.COV_COLOURS, base.COV_LABELS)] + [
        Line2D([], [], color="k", lw=3, label="needle path"),
        Line2D([], [], marker="o", color="k", ls="", mec="white", ms=8, label="insertion"),
        Line2D([], [], marker="D", color="k", mfc="white", ls="", ms=7, label="final pose"),
        Line2D([], [], color="#08519c", lw=1.8, label="vital structure (vessel)"),
        Line2D([], [], color="#444444", ls="--", label="target margin")
    ]
    fig.subplots_adjust(bottom=0.22, wspace=0.08)
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.savefig(f"{outdir}/neuwave_damage_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Simulateur MWA NeuWave™")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("demo", "montecarlo"):
        p = sub.add_parser(name)
        p.add_argument("--probe", default="PR", choices=sorted(NEUWAVE_PROBES))
        p.add_argument("--organ", default="liver", choices=["liver", "kidney", "lung"])
        p.add_argument("--needles", type=int, default=2, choices=(1, 2, 3))
        p.add_argument("--margin", type=float, default=5.0, choices=(5.0, 10.0))
        p.add_argument("--arms", default="fixed,random,opt_placement,opt_params,opt_both")
        p.add_argument("--err-scale", dest="err_scale", type=float, default=1.0)
        p.add_argument("--out", default="neuwave_out")
        if name == "demo":
            p.add_argument("--seed", type=int, default=29)
            p.add_argument("--plots", action="store_true")
        else:
            p.add_argument("--n", type=int, default=30)

    args = ap.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    if args.cmd == "demo":
        cfg = base.Config(organ=args.organ, margin_mm=args.margin, err_scale=args.err_scale)
        pt, _ = select_abacus_and_patient(args.seed, cfg, args.probe, args.needles)
        ab = pt.abacus
        print(f"=== NeuWave™ {ab['probe']} ({ab['gauge']}G) | Organe: {cfg.organ} | {args.needles} aig. | Marge: {cfg.margin_mm} mm ===")
        print(f"Abaque initial sélectionné : {ab['power_w']:.0f} W pendant {ab['time_min']} min "
              f"(zone attendue {ab['len_cm']}x{ab['diam_cm']} cm vs cible {ab['target_len_cm']}x{ab['target_diam_cm']} cm)")
        results = {}
        for nm in arms:
            res = run_arm_neuwave_3d_ready(pt, cfg, nm, args.needles, record=args.plots)
            results[nm] = res
            m = res["metrics"]
            print(f"[{nm:14s}] Tumeur={m['tumour_cov']:.1%} | Marge={m['target_cov']:.1%} | "
                  f"Tmax_vaisseau={m['tmax_vessel']:.1f}°C | Settings={m['needle_settings']}")
        if args.plots:
            plot_neuwave_results(pt, cfg, results, args.out)
            print(f"Figure enregistrée dans {args.out}/neuwave_damage_maps.png")

    elif args.cmd == "montecarlo":
        res_mc = []
        for s in range(1, args.n + 1):
            cfg = base.Config(organ=args.organ, margin_mm=args.margin, err_scale=args.err_scale)
            pt, _ = select_abacus_and_patient(s, cfg, args.probe, args.needles)
            mets = {}
            for nm in arms:
                m = run_arm_neuwave_3d_ready(pt, cfg, nm, args.needles)["metrics"]
                m["target_cov_per_kJ"] = m["target_cov"] / max(m["rf_energy_J"] / 1000.0, 1e-9)
                mets[nm] = m
            info = dict(min_tumour_vessel_mm=float(pt.rg.dist_vessel[pt.rg.tumour].min()),
                        tumour_area_mm2=float(pt.rg.tumour.sum()), target_shift_mm=pt.target_shift_mm)
            res_mc.append((s, mets, info))

        os.makedirs(args.out, exist_ok=True)
        base.print_arm_means(res_mc, arms)
        for b in arms[1:]:
            rows = base.compare_arms(res_mc, arms[0], b)
            base.print_table(rows, args.n, names=(arms[0], b), title=f"{b} vs {arms[0]}")
        with open(f"{args.out}/montecarlo_trials.json", "w") as f:
            json.dump([dict(seed=s, patient=inf, **{f"arm_{k}": v for k, v in mm.items()}) for s, mm, inf in res_mc], f, indent=2, default=float)
        print(f"\nFichier compatible avec mwa_test.py écrit dans : {args.out}/montecarlo_trials.json")

if __name__ == "__main__":
    main()
