#!/usr/bin/env python3
"""
MWA_NEUWAVE - Extension de mwa_test.py intégrant les abaques officiels NeuWave™,
le support 1/2/3 aiguilles, les marges 5/10 mm, le placement random contraint par abaques,
et l'optimisation libre (placement vs paramètres), tout en conservant 100 % de mwa_test.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
from scipy import ndimage as ndi

# Import intégral de votre script original (doit être dans le même dossier)
import mwa_test as base

# 1. Restriction stricte aux Gauges des aiguilles NeuWave™ (suppression des autres diamètres)
NEUWAVE_GAUGE_OD_MM = {
    17: 1.47,   # Sondes fines 17G : PR, PR_XT, PRS_15
    15: 1.83,   # Sondes larges 15G : PRS_35, LK, LK_XT, LN, SR
}
base.GAUGE_OD_MM = NEUWAVE_GAUGE_OD_MM

# 2. Abaques officiels NeuWave™ : (n_probes, time_min, power_W, length_cm, diameter_cm)
NEUWAVE_PROBES = {
    "PR": {
        "gauge": 17, "organs": ["liver", "kidney", "lung"], "max_spacing_mm": 20.0,
        "liver": [(1, 2, 65, 3.2, 1.8), (1, 4, 65, 3.8, 2.4), (1, 6, 65, 4.2, 2.7),
                  (1, 8, 65, 4.4, 2.9), (1, 10, 65, 4.6, 3.1), (2, 10, 65, 5.8, 4.6), (3, 10, 65, 6.5, 5.3)],
        "kidney": [(1, 2, 65, 3.1, 1.9), (1, 5, 65, 3.9, 2.6), (1, 10, 65, 4.5, 3.1)],
        "lung": [(1, 3, 65, 3.2, 1.7), (1, 6, 65, 3.7, 2.0), (1, 10, 65, 4.1, 2.3)],
    },
    "PR_XT": {
        "gauge": 17, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0,
        "liver": [(1, 2, 65, 3.1, 1.9), (1, 5, 65, 3.9, 2.6), (1, 8, 65, 4.3, 3.0),
                  (1, 10, 65, 4.4, 3.2), (2, 10, 65, 5.6, 4.7), (3, 10, 65, 6.0, 5.2)],
        "kidney": [(1, 3, 65, 3.3, 2.2), (1, 6, 65, 3.9, 2.6), (1, 10, 65, 4.3, 3.0)],
    },
    "PRS_15": {
        "gauge": 17, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0,
        "liver": [(1, 3, 65, 3.1, 2.2), (1, 6, 65, 3.7, 2.7), (1, 10, 65, 4.1, 3.1),
                  (1, 3, 80, 3.6, 2.5), (1, 6, 80, 4.2, 3.0), (1, 10, 80, 4.6, 3.4),
                  (2, 10, 80, 5.6, 4.4), (3, 10, 80, 6.2, 4.9)],
        "kidney": [(1, 5, 65, 3.3, 2.2), (1, 5, 80, 3.8, 2.4), (1, 10, 80, 4.3, 2.9)],
    },
    "PRS_35": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0,
        "liver": [(1, 5, 80, 3.5, 2.6), (1, 10, 80, 4.2, 3.1), (1, 3, 140, 4.3, 3.0),
                  (1, 6, 140, 5.1, 3.6), (1, 10, 140, 5.6, 4.0), (2, 10, 110, 5.8, 5.0), (3, 10, 80, 5.7, 5.6)],
        "kidney": [(1, 5, 80, 3.4, 2.2), (1, 5, 140, 4.6, 3.0), (1, 10, 140, 5.3, 3.5)],
    },
    "LK": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0,
        "liver": [(1, 4, 140, 5.3, 3.0), (1, 6, 140, 5.7, 3.4), (1, 8, 140, 6.0, 3.7),
                  (1, 10, 140, 6.3, 3.9), (2, 10, 95, 6.4, 4.8), (3, 10, 65, 6.4, 5.0)],
        "kidney": [(1, 9, 90, 4.7, 3.0), (1, 5, 140, 5.2, 3.1), (1, 10, 140, 6.0, 3.7)],
    },
    "LK_XT": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0,
        "liver": [(1, 6, 140, 5.5, 3.5), (1, 8, 140, 5.9, 3.8), (1, 10, 140, 6.2, 4.0),
                  (2, 10, 95, 6.8, 4.9), (3, 10, 65, 6.5, 5.3)],
        "kidney": [(1, 4, 140, 4.6, 2.9), (1, 7, 140, 5.1, 3.4), (1, 10, 140, 5.5, 3.6)],
    },
    "LN": {
        "gauge": 15, "organs": ["lung"], "max_spacing_mm": 20.0,
        "lung": [(1, 9, 140, 6.7, 3.5), (1, 10, 140, 6.9, 3.5)],
    },
    "SR": {
        "gauge": 15, "organs": ["liver", "kidney"], "max_spacing_mm": 20.0,
        "liver": [(1, 6, 140, 5.7, 3.8), (1, 8, 140, 6.1, 4.0), (1, 10, 140, 6.3, 4.2),
                  (2, 10, 95, 6.6, 5.1), (3, 10, 65, 6.3, 5.2)],
        "kidney": [(1, 6, 140, 5.4, 3.3), (1, 8, 140, 5.7, 3.5), (1, 10, 140, 6.0, 3.7)],
    },
}
def select_abacus_and_patient(seed: int, cfg: base.Config, probe_type: str, needles: int):
    """Génère le patient (compatible 1, 2 ou 3 aiguilles) et choisit automatiquement
    dans l'abaque NeuWave le couple (Puissance, Temps) cohérent pour couvrir tumeur + marge."""
    spec = NEUWAVE_PROBES[probe_type]
    if cfg.organ not in spec["organs"]:
        raise ValueError(f"Sonde {probe_type} incompatible avec {cfg.organ} (valide: {spec['organs']})")
    cfg.gauge = spec["gauge"]
    base.init_norm(cfg)

    pt = base.make_patient(seed, cfg)
    # Ajout d'une 3e aiguille indépendante si needles == 3
    r3 = np.random.default_rng(60_000 + seed)
    mag3, ang3 = r3.uniform(2, 6), np.deg2rad(r3.uniform(0, 360))
    pt.err_vecs = [pt.err_vec, pt.err_vec2, mag3 * np.array([np.cos(ang3), np.sin(ang3)])]
    pt.aoa_biases = [pt.aoa_bias, pt.aoa_bias2, r3.uniform(-10, 10)]
    pt.cals = [pt.cal, pt.cal2, r3.uniform(0.85, 1.15)]

    # Calcul des dimensions de la cible (tumeur + marge 5 ou 10 mm hors vaisseaux)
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
        time_min=t_min, power_w=p_w, len_cm=len_cm, diam_cm=diam_cm,
        target_len_cm=round(t_len_cm, 2), target_diam_cm=round(t_diam_cm, 2),
        centroid=morph["centroid"], major_deg=morph["major_angle_deg"],
        max_spacing_mm=spec["max_spacing_mm"]
    )
    return pt, morph


def get_initial_poses_neuwave(pt, cfg: base.Config, mode: str, needles: int):
    """
    - 'fixed'  : placement témoin symétrique calqué sur les abaques (espacement <= 20 mm).
    - 'random' : aiguille 1 aléatoire dans la cible ; aiguilles 2 et 3 suivent les
                 recommandations des abaques par rapport à N1 (8 à 20 mm, hors structures à risque).
    """
    ab = pt.abacus
    c, th0 = ab["centroid"], ab["major_deg"]
    rad = np.deg2rad(th0)
    u_maj = np.array([np.cos(rad), np.sin(rad)])
    u_min = np.array([-np.sin(rad), np.cos(rad)])

    if mode != "random":
        sep = min(15.0, ab["max_spacing_mm"] * 0.75)
        if needles == 1:
            pts = [c.copy()]
        elif needles == 2:
            pts = [c - 0.5 * sep * u_min, c + 0.5 * sep * u_min]
        else:
            r_tri = sep / np.sqrt(3)
            pts = [c + r_tri * u_maj,
                   c - 0.5 * r_tri * u_maj + 0.5 * sep * u_min,
                   c - 0.5 * r_tri * u_maj - 0.5 * sep * u_min]
        return pts, [th0] * needles

    # Mode RANDOM contraint par abaques pour N2 et N3
    rng = np.random.default_rng(75_000 + pt.seed)
    valid = np.argwhere(pt.rg.target_eval & (pt.rg.dist_vessel >= cfg.min_vessel_dist_mm))
    idx1 = valid[rng.integers(len(valid))]
    p1 = np.array([base.xs[idx1[1]], base.xs[idx1[0]]])
    th1 = th0 + rng.uniform(-20, 20)
    pts, ths = [p1], [th1]

    for k in range(1, needles):
        placed = False
        for _ in range(500):
            dist_n1 = rng.uniform(max(8.0, cfg.min_needle_sep_mm), ab["max_spacing_mm"])
            ang = rng.uniform(0, 2 * np.pi)
            cand = p1 + dist_n1 * np.array([np.cos(ang), np.sin(ang)])
            ix = int(round((cand[0] - base.xs[0]) / base.DX_MM))
            iy = int(round((cand[1] - base.xs[0]) / base.DX_MM))
            if not (0 <= ix < base.N and 0 <= iy < base.N):
                continue
            if pt.rg.dist_vessel[iy, ix] < cfg.min_vessel_dist_mm:
                continue
            if any(np.linalg.norm(cand - q) < max(8.0, cfg.min_needle_sep_mm) for q in pts):
                continue
            if pt.rg.dist_tumour[iy, ix] <= cfg.margin_mm + 2.0:
                pts.append(cand)
                ths.append(th1 + rng.uniform(-8, 8))
                placed = True
                break
        if not placed:
            pts.append(p1 + 14.0 * u_min * (1 if k == 1 else -1))
            ths.append(th1)
    return pts, ths


def run_arm_neuwave_3d_ready(pt, cfg: base.Config, mode: str, needles: int, record=False):
    """Exécute un bras NeuWave (1, 2 ou 3 aiguilles) :
    - 'fixed'         : témoin abaque
    - 'random'        : N1 aléatoire, N2/N3 contraints par abaque
    - 'opt_placement' : optimisation libre du placement (hors abaque)
    - 'opt_params'    : optimisation libre des puissances & durées par aiguille (hors abaque)
    - 'opt_both'      : optimisation libre placement + paramètres"""
    is_opt = mode.startswith("opt_")
    init_pts, init_ths = get_initial_poses_neuwave(pt, cfg, mode, needles)
    probes = [p + cfg.err_scale * pt.err_vecs[i] for i, p in enumerate(init_pts)]
    theta_cmd = list(init_ths)

    # Définition des libertés du contrôleur (utilise directement base.Controls et base.choose_action_multi)
    ctl = None
    if mode == "opt_placement":
        ctl = base.Controls(allow_shift=True, allow_power=False, allow_dwell=False)
    elif mode == "opt_params":
        ctl = base.Controls(allow_shift=False, allow_power=True, allow_dwell=True)
    elif mode == "opt_both":
        ctl = base.Controls(allow_shift=True, allow_power=True, allow_dwell=True)

    # En mode optimisé, on autorise jusqu'à 120% de puissance et des espacements libres
    cfg_run = base.Config(**vars(cfg))
    if is_opt:
        cfg_run.control_power_levels = (0.0, 0.25, 0.5, 0.75, 1.0, 1.2)
        cfg_run.min_needle_sep_mm = 4.0

    pt.pf_plan = tuple([1.0] * needles)
    rng = np.random.default_rng(80_000 + pt.seed + len(mode))
    rg, plant, nom = pt.rg, pt.plant, pt.nominal
    n_stage, n_stages = int(cfg_run.stage_s / base.DT), int(cfg_run.t_end_s / cfg_run.stage_s)
    pf_prev, duty_prev = [1.0] * needles, [1.0] * needles
    T, Om = np.full((base.N, base.N), base.T_B), np.zeros((base.N, base.N))
    MT, MOm, gain = T.copy(), Om.copy(), 1.0

    energy, shutdown = 0.0, False
    budget = cfg_run.power_w * sum(pt.cals[:needles]) * cfg_run.t_end_s
    tmax = dict(vessel=base.T_B, healthy=base.T_B, domain=base.T_B)
    hist, traj = [], [[p.copy()] for p in probes]
    path_mm, ang_deg = 0.0, 0.0
    e_needle, t_needle = [0.0] * needles, [0.0] * needles

    for k in range(n_stages):
        shifts, dths = [np.zeros(2) for _ in range(needles)], [0.0] * needles
        pfs, duties, Om_pred = list(pf_prev), list(duty_prev), None
        est_probes = [probes[i] + rng.normal(0, cfg_run.pos_sigma_mm, 2) for i in range(needles)]
        est_thetas = [theta_cmd[i] + pt.aoa_biases[i] + rng.normal(0, cfg_run.theta_sigma_deg) for i in range(needles)]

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
        theta_act = [theta_cmd[i] + pt.aoa_biases[i] for i in range(needles)]

        P_true = [cfg_run.power_w * pt.cals[i] * pfs[i] for i in range(needles)]
        pats = base.stage_patterns(probes, theta_act, P_true, duties, n_stage)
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
            dt_on = n_on[i] * base.DT
            t_needle[i] += dt_on
            e_needle[i] += P_true[i] * dt_on
        energy += sum(P_true[i] * n_on[i] * base.DT for i in range(needles))
        Om_th = MOm + dOm_th

        rec = dict(stage=k, probes=[p.copy() for p in probes], power_fracs=list(pfs), duties=list(duties), energy_J=energy)
        if ctl is not None:
            ep = [probes[i] + rng.normal(0, cfg_run.pos_sigma_mm, 2) for i in range(needles)]
            eth = [theta_act[i] + rng.normal(0, cfg_run.theta_sigma_deg) for i in range(needles)]
            Te, Oe = base.advance_multi(MT, MOm, nom, ep, eth, [cfg_run.power_w * pfs[i] for i in range(needles)], n_stage, gain, duties, n_stage)
            dmin = np.min([np.hypot(base.X - q[0], base.Y - q[1]) for q in ep], axis=0)
            ann = (dmin > 3) & (dmin < 9) & ~rg.vessel
            dm, de = (Tm - MT)[ann].mean(), (Te - MT)[ann].mean()
            if de > 1.5:
                gain = float(np.clip(gain * np.clip(dm / de, .5, 2.0) ** 0.5, 0.5, 2.0))
            MT, MOm, c_th, c_em = base.fuse(Tm, Om_th, Te, Oe, ep, rg)
        else:
            MOm = Om_th; MT = Tm

        if Om_th[rg.nontarget].max() > cfg_run.interlock_om and not shutdown:
            shutdown = True; rec["interlock"] = True
        b_ = base.ablation_barycenter(Om); rec["bary_xy"] = None if b_ is None else b_.copy()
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
        rf_energy_J=energy,
        budget_J=budget,
        tmax_vessel=float(tmax["vessel"]),
        tmax_healthy=float(tmax["healthy"]),
        tmax_domain=float(tmax["domain"]),
        max_om_domain=float(Om.max()),
        shutdown=shutdown,
        bary_offset_mm=base.bary_offset(Om, rg),
        bary_offset_target_mm=base.bary_offset(Om, rg, ref="target"),
        shift_mm_total=path_mm,
        angle_change_deg_total=ang_deg,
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
        lines = [f"marge ({cfg.margin_mm:.0f}mm) {m['target_cov']:.0%} | tumeur {m['tumour_cov']:.0%} | RF {m['rf_energy_J'] / 1000:.2f} kJ"]
        if nm != ref:
            lines.append(f"vs {ref}: {100 * (m['target_cov'] - mr['target_cov']):+.0f} pts marge")
        lines.append(f"dmg sain {m['healthy_dmg']:.2f} | Tmax vaisseau {m['tmax_vessel']:.0f}°C")
        lines.extend(st_lines)

        a_.text(0.02, 0.02, "\n".join(lines), transform=a_.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.5", alpha=0.93), zorder=9)
        a_.set_title(f"{nm.upper()}\n({pt.abacus['probe']} - {pt.abacus['gauge']}G | {pt.abacus['needles']} aig.)", fontsize=9, fontweight="bold")
        a_.set_xlim(-30, 30); a_.set_ylim(-30, 30); a_.set_aspect("equal")
        a_.set_xlabel("x (mm)", fontsize=8)
        if a_ is ax[0][0]:
            a_.set_ylabel("y (mm)", fontsize=8)

    handles = [Patch(fc=c, ec="0.5", label=l) for c, l in zip(base.COV_COLOURS, base.COV_LABELS)] + [
        Line2D([], [], color="k", lw=3, label="trajectoire"),
        Line2D([], [], marker="o", color="k", ls="", mec="white", ms=8, label="insertion"),
        Line2D([], [], marker="D", color="k", mfc="white", ls="", ms=7, label="pose finale"),
        Line2D([], [], color="#08519c", lw=1.8, label="structure à risque"),
        Line2D([], [], color="#444444", ls="--", label="marge cible")
    ]
    fig.subplots_adjust(bottom=0.22, wspace=0.08)
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.savefig(f"{outdir}/neuwave_damage_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Simulateur MWA NeuWave™ (conserve 100 % de mwa_test.py)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("demo", "montecarlo"):
        p = sub.add_parser(name)
        p.add_argument("--probe", default="PR", choices=sorted(NEUWAVE_PROBES), help="Sonde NeuWave (PR/PR_XT/PRS_15=17G | PRS_35/LK/LK_XT/LN/SR=15G)")
        p.add_argument("--organ", default="liver", choices=["liver", "kidney", "lung"])
        p.add_argument("--needles", type=int, default=2, choices=(1, 2, 3), help="1, 2 ou 3 aiguilles")
        p.add_argument("--margin", type=float, default=5.0, choices=(5.0, 10.0), help="Marge 5 ou 10 mm hors structures à risque")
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
        print(f"Abaque initial sélectionné : {ab['power_w']} W pendant {ab['time_min']} min "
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

