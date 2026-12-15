#!/usr/bin/env python3
"""
MWA_NEUWAVE - Simulateur MWA spécifique aux abaques NeuWave™ (15G / 17G uniquement)
Modes : fixed (témoin abaque), random (contraint par abaque), opt_placement, opt_params, opt_both

Corrections appliquées :
  [B]  control_power_levels : 0.0 retiré des niveaux opt_* (garde 1.2).
  [C1] MIN_VESSEL_CLEARANCE_MM = 2.0  (restauré depuis mwa_test.py).
  [C2] allowed_d = max(margin_mm, cur_d)  (restauré).
  [C3] rotation ±30°  (restauré).
  [C4] energy_left_frac passé à choose_action_neuwave_opt, gate sur pf > 0.
  [C5] hold_pf(i) restauré.
  [E]  plot : flèche insertion -> pose finale.
  [R]  anti-permutation / anti-dérive des aiguilles opt_placement / opt_both (voir OPT_REG) :
       zone de confiance autour du point d'insertion, pénalité de déplacement (L2), pénalité de
       rotation collective (Procrustes), rejet des trajectoires qui se croisent, distance
       minimale au vaisseau (jamais plus près que min(5 mm, distance actuelle)),
       barrière thermique douce sur le vaisseau (dès 43 °C). Remplace [C1] (2 mm) et
       le garde d'exécution v_new >= 4.0.
  [S]  plancher de couverture de la marge (opt_*) : pénalité quadratique si la couverture prédite
       de target_eval (Om >= 1) est < 95 %, plancher monté progressivement en fin de traitement.
  [T]  RANDOM : (1) demo = K tirages indépendants (--random-draws, défaut 20), tirage médian tracé +
       médiane [IQR] dans l'encadré ; (2) à 1 aiguille, N1 tiré au hasard dans la tumeur (>= 2 mm du
       vaisseau) au lieu d'être identique à FIXED. Tirage 0 inchangé pour >= 2 aiguilles.
  [D]  abaques (fusion édition DeepSeek) : sonde PRS_35 (15G) ajoutée, PRS_15 rein et LK foie mis à jour.

  [K]  calibration ex vivo sur l'abaque NeuWave PR foie : SLICE_SCALE 0.045 -> 0.235, AY 0.85 -> 0.426,
       DELTA 14 -> 8 mm (surcharge locale de mwa_test, qui reste inchangé).

  [I]  plan de coupe TRANSVERSAL : les aiguilles sont parallèles et perpendiculaires au plan simulé (ce sont des
       points), donc motif d'antenne ISOTROPE (AY = AX), calibration ex vivo sur le seul diamètre D de l'abaque
       (la longueur L de l'abaque est hors plan). Le placement en ligne / triangle du bras fixed est correct tel quel.
       SLICE_SCALE / AY / DELTA sont lus dans neuwave_calib_iso.json s'il existe (sortie de la recalibration).
  [P]  puissance réduite si besoin : --power-factor {auto|x}. Un facteur global f (appliqué à tous les bras d'un patient)
       multiplie la puissance de l'abaque. 'auto' choisit f dans POWER_FACTORS via le bras fixed : couverture de la marge
       >= 95 %, pas d'interlock, zone d'ablation (Om >= 1) ne touchant pas le bord de la grille patient (64 mm, trop
       étroite pour les zones multi-sondes), puis moindres dégâts sains. L'abaque 2-3 sondes est surdimensionné pour les
       tumeurs synthétiques : réduire P limite l'ablation hors cible.

Non modifié (signalé) :
  - duty_levels = (0.5, 0.75, 1.0).
  - pt.pf_plan = 1.0 (restaurer exigerait plan_two_probes).
  - opt_placement non désactivé.
"""
from __future__ import annotations
import argparse, json, os, warnings
import numpy as np
from scipy import ndimage as ndi
import mwa_test as base

# Uniquement 17G et 15G (NeuWave™)
NEUWAVE_GAUGE_OD_MM = {
    17: 1.47,   # PR, PR_XT, PRS_15
    15: 1.83,   # PRS_35, LK, LK_XT, LN, SR
}
base.GAUGE_OD_MM = NEUWAVE_GAUGE_OD_MM

# [K] Calibration ex vivo sur l'abaque NeuWave(TM) PR foie (w = 0, sans vaisseau, 65 W, 1 sonde 2-10 min).
#     Ajustés par moindres carrés sur le log des rapports (L, D) modèle/abaque aux 5 durées, puis VALIDÉS
#     (non ajustés) sur 2 et 3 sondes et sur PRS_15 / PRS_35 / LK foie.  Voir neuwave_exvivo_check.py.
#     mwa_test.py n'est PAS modifié : les paramètres du motif d'antenne sont surchargés ici uniquement.
#     [I] Plan transversal (aiguilles = points) : motif isotrope AY = AX, ajustement sur le diamètre D seul.
#         ATTENTION : SLICE_SCALE et DELTA ci-dessous sont les valeurs de l'ancien ajustement LONGITUDINAL (0.235 / 8.0)
#         tant que neuwave_calib_iso.json (clés scale, AY, DELTA ; issu de la recalibration isotrope) est absent.
NEUWAVE_SLICE_SCALE = 0.235     # puissance 2-D = puissance abaque x NEUWAVE_SLICE_SCALE (remplace 0.045)
NEUWAVE_AY = float(base.AX)     # motif isotrope : demi-largeur = demi-largeur axiale (ancien : 0.426 ; mwa_test : 0.85)
NEUWAVE_DELTA_MM = 8.0          # longueur d'atténuation du motif (mwa_test : 14.0)
_HERE = os.path.dirname(os.path.abspath(__file__))
_CALIB_ALL = {}
_CALIB_SOURCE = None
for _fname in ("neuwave_calib_iso_all.json", "neuwave_calib_iso.json"):
    _path = os.path.join(_HERE, _fname)
    if os.path.exists(_path):
        with open(_path) as _f:
            _c = json.load(_f)
        NEUWAVE_SLICE_SCALE = float(_c.get("scale", NEUWAVE_SLICE_SCALE))
        NEUWAVE_AY = float(_c.get("AY", NEUWAVE_AY))
        NEUWAVE_DELTA_MM = float(_c.get("DELTA", NEUWAVE_DELTA_MM))
        _CALIB_ALL = _c.get("calibrations", {})
        _CALIB_SOURCE = _fname
        break
else:
    warnings.warn("neuwave_calib_iso_all.json / neuwave_calib_iso.json absent : SLICE_SCALE/DELTA = ancien ajustement longitudinal, "
                  "à remplacer par la recalibration isotrope (diamètre D).", RuntimeWarning)
base.AY, base.DELTA_MM = NEUWAVE_AY, NEUWAVE_DELTA_MM   # init_norm() renormalise G_VOL avec ces valeurs


def apply_probe_organ_calibration(probe_type: str, organ: str) -> None:
    """Charge (scale, AY, DELTA) propres au couple (probe_type, organ) depuis neuwave_calib_iso_all.json si disponible."""
    global NEUWAVE_SLICE_SCALE, NEUWAVE_AY, NEUWAVE_DELTA_MM
    entry = _CALIB_ALL.get(probe_type, {}).get(organ)
    if entry is not None:
        NEUWAVE_SLICE_SCALE = float(entry["scale"])
        NEUWAVE_AY = float(entry["AY"])
        NEUWAVE_DELTA_MM = float(entry["DELTA"])
        base.AY, base.DELTA_MM = NEUWAVE_AY, NEUWAVE_DELTA_MM
    elif _CALIB_ALL:
        warnings.warn(f"Calibration absente pour ({probe_type}, {organ}) dans {_CALIB_SOURCE} ; valeurs par défaut conservées.", RuntimeWarning)
# Régularisation de l'optimiseur (opt_placement / opt_both) : évite les déplacements inutiles,
# les permutations d'aiguilles identiques et la dérive vers le vaisseau.
OPT_REG = dict(
    max_disp_mm=5.0,            # zone de confiance autour du point d'insertion
    max_disp_recovery_mm=8.0,   # idem si l'aiguille est hors cible (mode "recovery")
    lam_dist=0.05,              # pénalité [points d'objectif / mm] sur ||p_final - p_init||
    lam_rot=1.0,                # pénalité sur la rotation collective (sin(theta) de Procrustes, N >= 2)
    min_vessel_clear_mm=5.0,    # distance mini au vaisseau (jamais plus près que min(5 mm, distance actuelle))
    t_soft_C=43.0,              # début de la barrière thermique douce sur le vaisseau
    margin_floor=0.95,          # [S] couverture minimale visée de target_eval (marge incluse)
    lam_cov=40.0,               # [S] pénalité lam_cov * (plancher - couverture prédite)**2
    floor_ramp=(0.4, 0.9),      # [S] plancher nul avant 40 % du temps de traitement, plein à 90 %
    lam_T=1.0,                  # poids de la barrière : lam_T * ((Tv - t_soft)/(T_limit - t_soft))**2
    exec_min_vessel_mm=4.0,     # garde d'exécution (bruit inclus)
)


def _seg_intersect(a, b, c, d) -> bool:
    """True si les segments [a,b] et [c,d] se croisent strictement (2-D)."""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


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
    apply_probe_organ_calibration(probe_type, cfg.organ)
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
    pt.power_factor = 1.0
    pt.abacus = dict(
        probe=probe_type, gauge=cfg.gauge, needles=needles,
        time_min=int(t_min), power_w=float(p_w), len_cm=len_cm, diam_cm=diam_cm,
        target_len_cm=round(t_len_cm, 2), target_diam_cm=round(t_diam_cm, 2),
        centroid=morph["centroid"], major_deg=morph["major_angle_deg"],
        max_spacing_mm=spec["max_spacing_mm"], opt_spacing_mm=spec["opt_spacing_mm"]
    )
    return pt, morph
  
# [P] facteurs de réduction de puissance essayés par le mode 'auto' (1.0 = puissance de l'abaque)
POWER_FACTORS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
POWER_COV_FLOOR = 0.95


def _touches_border(Om) -> bool:
    m = Om >= 1.0
    return bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())


def choose_power_factor(pt, cfg: base.Config, needles: int, cov_floor: float = POWER_COV_FLOOR) -> float:
    """[P] Choisit le facteur de puissance f via le bras fixed (même f pour tous les bras du patient).
    Retenus : pas d'interlock et zone d'ablation hors bord de grille. Parmi eux : couverture de marge >= cov_floor
    avec dégâts sains minimaux (à égalité, f le plus grand) ; sinon meilleure couverture ; sinon f minimal."""
    trials = []
    for f in POWER_FACTORS:
        pt.power_factor = f
        r = run_arm_neuwave_3d_ready(pt, cfg, "fixed", needles)
        m = r["metrics"]
        ok = (not m["shutdown"]) and (not _touches_border(r["Om"]))
        trials.append((f, float(m["target_cov"]), float(m["healthy_dmg"]), ok))
    feas = [t for t in trials if t[3]]
    good = [t for t in feas if t[1] >= cov_floor]
    if good:
        best = min(good, key=lambda t: (round(t[2], 6), -t[0]))
    elif feas:
        best = max(feas, key=lambda t: (t[1], t[0]))
    else:
        best = trials[-1]
    pt.power_factor_trials = [dict(f=t[0], target_cov=t[1], healthy_dmg=t[2], ok=t[3]) for t in trials]
    pt.power_factor = float(best[0])
    return pt.power_factor


def resolve_power_factor(pt, cfg: base.Config, needles: int, spec) -> float:
    """[P] spec : 'auto' ou un nombre (facteur fixe, ex. 0.7)."""
    if str(spec).lower() == "auto":
        return choose_power_factor(pt, cfg, needles)
    pt.power_factor = float(spec)
    return pt.power_factor


def _pf_arg(x):
    if str(x).lower() == "auto":
        return "auto"
    v = float(x)
    if not (0.0 < v <= 1.5):
        raise argparse.ArgumentTypeError("--power-factor : 'auto' ou un nombre dans ]0, 1.5]")
    return v


def get_initial_poses_neuwave(pt, cfg: base.Config, mode: str, needles: int, draw: int = 0):
    """
    - N1 identique dans toutes les configurations.
    - 'fixed'  : N2 (et N3) le long du grand axe (espacement abaque 15-20 mm).
    - 'random' : N2 (et N3) aléatoire dans l'espacement abaque et >= 2.0 mm du vaisseau.
                 À 1 aiguille, N1 est lui-même tiré au hasard dans la tumeur (>= 2 mm du vaisseau).
                 `draw` change le tirage (draw=0 : tirage historique pour >= 2 aiguilles).
    """
    ab = pt.abacus
    rg = pt.rg
    c, th0 = ab["centroid"].copy(), ab["major_deg"]
    rad = np.deg2rad(th0)
    u_maj = np.array([np.cos(rad), np.sin(rad)])
    u_min = np.array([-np.sin(rad), np.cos(rad)])

    v_pts = np.c_[base.X[rg.vessel], base.Y[rg.vessel]]
    v_cent = v_pts.mean(0) if len(v_pts) else np.array([30.0, 0.0])
    away_vec = c - v_cent
    away_vec = away_vec / (np.linalg.norm(away_vec) + 1e-9)

    c_safe = c.copy()
    for _ in range(10):
        ix = int(np.clip(round((c_safe[0] - base.xs[0]) / base.DX_MM), 0, base.N - 1))
        iy = int(np.clip(round((c_safe[1] - base.xs[0]) / base.DX_MM), 0, base.N - 1))
        if rg.dist_vessel[iy, ix] >= 7.0:
            break
        c_safe += 1.0 * away_vec

    ideal_sep = float(np.clip(ab["target_len_cm"] * 10.0 * 0.45, 15.0, ab["max_spacing_mm"]))

    if needles == 1:
        p1 = c_safe.copy()
    elif needles == 2:
        p1 = c_safe - 0.5 * ideal_sep * u_maj
    else:
        apex_dir = u_min if (u_min @ away_vec) >= 0 else -u_min
        h_tri = ideal_sep * np.sqrt(3) / 2.0
        p1 = c_safe - 0.5 * ideal_sep * u_maj - (h_tri / 3.0) * apex_dir

    if mode != "random":
        if needles == 1:
            pts = [p1]
        elif needles == 2:
            pts = [p1, c_safe + 0.5 * ideal_sep * u_maj]
        else:
            apex_dir = u_min if (u_min @ away_vec) >= 0 else -u_min
            h_tri = ideal_sep * np.sqrt(3) / 2.0
            pts = [
                p1,
                c_safe + 0.5 * ideal_sep * u_maj - (h_tri / 3.0) * apex_dir,
                c_safe + (2.0 * h_tri / 3.0) * apex_dir,
            ]
        return pts, [th0] * needles

    rng = np.random.default_rng(75_000 + pt.seed + 1_000 * draw)
    min_v_rand = 2.0
    if needles == 1:                                   # [T] N1 aléatoire (sinon RANDOM == FIXED)
        iy_c, ix_c = np.nonzero(rg.tumour & (rg.dist_vessel >= min_v_rand))
        if len(ix_c):
            kk = int(rng.integers(len(ix_c)))
            p1 = np.array([base.X[iy_c[kk], ix_c[kk]], base.Y[iy_c[kk], ix_c[kk]]], dtype=float)
    pts, ths = [p1.copy()], [th0 if needles > 1 else th0 + rng.uniform(-8, 8)]

    for k in range(1, needles):
        placed = False
        for _ in range(800):
            dist_abacus = rng.uniform(15.0, ab["max_spacing_mm"])
            ang = rng.uniform(0, 2 * np.pi)
            cand = p1 + dist_abacus * np.array([np.cos(ang), np.sin(ang)])
            ix = int(round((cand[0] - base.xs[0]) / base.DX_MM))
            iy = int(round((cand[1] - base.xs[0]) / base.DX_MM))
            if not (0 <= ix < base.N and 0 <= iy < base.N):
                continue
            if rg.dist_vessel[iy, ix] < min_v_rand:
                continue
            dists = [np.linalg.norm(cand - q) for q in pts]
            if min(dists) < 14.5 or max(dists) > ab["max_spacing_mm"] + 0.5:
                continue
            if rg.dist_tumour[iy, ix] <= cfg.margin_mm + 4.0:
                pts.append(cand)
                ths.append(th0 + rng.uniform(-8, 8))
                placed = True
                break
        if not placed:
            sign = 1.0 if ((p1 + 17.5 * u_maj) @ u_maj) <= 20.0 else -1.0
            pts.append(p1 + sign * 17.5 * u_maj)
            ths.append(th0)

    return pts, ths
  
def choose_action_neuwave_opt(MT, MOm, est_probes, est_thetas, gain, pt, cfg_run,
                              pf_prev, duty_prev, mode, energy_left_frac=1.0, init_pts=None, t_now_s=0.0):
    """
    Reprend la logique de choose_action_multi de mwa_test.py.
    [C1] MIN_VESSEL_CLEARANCE_MM = 2.0   [C2] allowed_d = max(margin, cur_d)
    [C3] rotation ±30°   [C4] energy_left_frac : gate sur pf > 0   [C5] hold_pf(i)
    [R]  régularisation OPT_REG (init_pts = points d'insertion) : zone de confiance, pénalités
         déplacement/rotation, anti-croisement, distance vaisseau, barrière thermique.
    """
    rg, nom = pt.rg, pt.nominal
    K = len(est_probes)
    can_move = mode in ("opt_placement", "opt_both")
    can_tune = mode in ("opt_params", "opt_both")
    MIN_VESSEL_CLEARANCE_MM = OPT_REG["min_vessel_clear_mm"]          # [R]
    init = [np.asarray(q, float) for q in (init_pts if init_pts is not None else est_probes)]
    MIN_PROBE_SEP_MM = cfg_run.min_needle_sep_mm

    unc = rg.target_eval & ((1.0 - np.exp(-MOm)) < 0.632)
    owner = np.argmin([np.hypot(base.X - p[0], base.Y - p[1]) for p in est_probes], axis=0)

    def hold_pf(i):                        # [C5]
        return float(pt.pf_plan[i]) if energy_left_frac > 0 else 0.0

    acts = []                              # [C5]
    for i in range(K):
        if not can_tune:
            acts.append((np.zeros(2), 0.0, hold_pf(i), 1.0))
        else:
            acts.append((np.zeros(2), 0.0,
                         float(pf_prev[i]) if energy_left_frac > 0 else 0.0,
                         float(duty_prev[i])))

    def eval_cost(a_):
        pr = [est_probes[i] + a_[i][0] for i in range(K)]
        th = [est_thetas[i] + a_[i][1] for i in range(K)]
        pw = [cfg_run.power_w * a_[i][2] for i in range(K)]
        du = [a_[i][3] for i in range(K)]
        e_frac = sum(v[2] * v[3] for v in a_) * cfg_run.horizon_steps * base.DT / (K * cfg_run.t_end_s)
        T, Om = base.advance_multi(MT, MOm, nom, pr, th, pw, cfg_run.horizon_steps, gain, du, int(cfg_run.stage_s / base.DT))
        J = base._cost(T, Om, rg, cfg_run, e_frac)
        Tv = float(T[rg.vessel_ring].max())                              # [R] barrière thermique douce
        t_soft = OPT_REG["t_soft_C"]
        if Tv > t_soft:
            J += OPT_REG["lam_T"] * ((Tv - t_soft) / max(cfg_run.vessel_T_limit - t_soft, 1e-6)) ** 2
        # [S] plancher de couverture : un déficit de marge coûte beaucoup plus qu'un léger excès sain
        r0, r1 = OPT_REG["floor_ramp"]
        t_h = t_now_s + cfg_run.horizon_steps * base.DT
        floor = OPT_REG["margin_floor"] * float(np.clip((t_h / cfg_run.t_end_s - r0) / (r1 - r0), 0.0, 1.0))
        if floor > 0.0:
            cov = float((Om[rg.target_eval] >= 1.0).mean())
            if cov < floor:
                J += OPT_REG["lam_cov"] * (floor - cov) ** 2
        return J, Om

    def reg_cost(i, sh):
        """[R] pénalité de déplacement (L2) + rotation collective (Procrustes) si l'aiguille i prend le décalage sh."""
        fin = [est_probes[j] + (sh if j == i else acts[j][0]) for j in range(K)]
        pen = OPT_REG["lam_dist"] * sum(float(np.linalg.norm(fin[j] - init[j])) for j in range(K))
        if K >= 2:
            ci, cf = np.mean(init, axis=0), np.mean(fin, axis=0)
            cross = sum((init[j][0] - ci[0]) * (fin[j][1] - cf[1]) - (init[j][1] - ci[1]) * (fin[j][0] - cf[0])
                        for j in range(K))
            denom = sum(float(np.sum((init[j] - ci) ** 2)) for j in range(K)) + 1e-9
            pen += OPT_REG["lam_rot"] * abs(cross) / denom
        return pen

    def crosses(i, newp):
        """[R] True si le segment init_i -> newp croise celui d'une autre aiguille (init_j -> pose proposée)."""
        return any(_seg_intersect(init[i], newp, init[j], est_probes[j] + acts[j][0])
                   for j in range(K) if j != i)

    for _ in range(cfg_run.coord_sweeps):
        for i in range(K):
            ep = est_probes[i]
            cur_d, v_cur = base._dist_at(rg, ep)
            v_cur = 0.0 if v_cur is None else float(v_cur)
            recovery = cur_d is None or cur_d > cfg_run.margin_mm
            allowed_d = cfg_run.margin_mm if cur_d is None else max(cfg_run.margin_mm, cur_d)   # [C2]
            max_disp = OPT_REG["max_disp_recovery_mm"] if recovery else OPT_REG["max_disp_mm"]     # [R]
            disp_cur = float(np.linalg.norm(ep - init[i]))

            shifts, dth_align = [np.zeros(2)], 0.0
            if can_move:
                mine = unc & (owner == i)
                if mine.sum() < 3:
                    mine = unc
                if mine.sum() >= 3:
                    cu = np.array([base.X[mine].mean(), base.Y[mine].mean()])
                    dv = cu - ep
                    nrm = np.linalg.norm(dv)
                    if nrm > 1e-6:
                        dv /= nrm
                        shifts += [1.5 * dv, 3.0 * dv] + ([6.0 * dv] if recovery else [])
                        tgt = np.degrees(np.arctan2(dv[1], dv[0]))
                        dth_align = float(np.clip(((tgt - est_thetas[i] + 90) % 180) - 90, -30, 30))  # [C3]
                shifts += [np.array(v) for v in ([1.5, 0], [-1.5, 0], [0, 1.5], [0, -1.5])]

            if can_tune:                   # [C4] + [C5]
                levels = tuple(cfg_run.control_power_levels)
            else:
                levels = (hold_pf(i),)

            dths = (0.0,) if dth_align == 0.0 else (0.0, dth_align)
            others = [est_probes[j] + acts[j][0] for j in range(K) if j != i]
            sep_cur = min(np.linalg.norm(ep - q) for q in others) if others else np.inf

            best_i = (np.inf, acts[i])
            for sh in shifts:
                newp = ep + sh
                if can_move:
                    d_new, v_new = base._dist_at(rg, newp)
                    if d_new is None or d_new > allowed_d:
                        continue
                    if np.any(sh):
                        # [R] jamais plus près du vaisseau que min(5 mm, distance actuelle)
                        if v_new < min(MIN_VESSEL_CLEARANCE_MM, v_cur) - 1e-9:
                            continue
                        # [R] zone de confiance autour de l'insertion (on autorise de revenir vers l'insertion)
                        disp_new = float(np.linalg.norm(newp - init[i]))
                        if disp_new > max_disp and disp_new > disp_cur:
                            continue
                        # [R] pas de croisement de trajectoires (=> pas d'échange N1/N2)
                        if crosses(i, newp):
                            continue
                    sep_new = min(np.linalg.norm(newp - q) for q in others) if others else np.inf
                    if np.any(sh) and sep_new < MIN_PROBE_SEP_MM and sep_new < sep_cur:
                        continue
                    approach = cfg_run.w_approach * d_new / 10.0 if recovery else 0.0
                    approach += reg_cost(i, sh)                          # [R]
                else:
                    approach = 0.0

                for dth in dths:
                    for pf in levels:
                        if pf > 0 and energy_left_frac <= 0:   # [C4]
                            continue
                        trial = list(acts)
                        trial[i] = (sh, dth, pf, 1.0)
                        J, _ = eval_cost(trial)
                        if np.isfinite(J) and (J + approach) < best_i[0]:
                            best_i = (J + approach, (sh, dth, pf, 1.0))

            if can_tune and cfg_run.allow_dwell and best_i[1] is not None and energy_left_frac > 0:   # [C4]
                sh, dth, _pf, _du = best_i[1]
                approach = 0.0
                if can_move:
                    d_new, _ = base._dist_at(rg, ep + sh)
                    approach = cfg_run.w_approach * d_new / 10.0 if (recovery and d_new is not None) else 0.0
                    approach += reg_cost(i, sh)                          # [R]
                for pf in levels:
                    if pf <= 0:
                        continue
                    for du in cfg_run.duty_levels:
                        if du >= 1.0:
                            continue
                        trial = list(acts)
                        trial[i] = (sh, dth, pf, du)
                        J, _ = eval_cost(trial)
                        if np.isfinite(J) and (J + approach) < best_i[0]:
                            best_i = (J + approach, (sh, dth, pf, du))

            acts[i] = best_i[1]

    _, Om_pred = eval_cost(acts)
    return ([a[0] for a in acts], [a[1] for a in acts], [a[2] for a in acts], [a[3] for a in acts]), Om_pred

def run_arm_neuwave_3d_ready(pt, cfg: base.Config, mode: str, needles: int, record=False, draw: int = 0):
    is_opt = mode.startswith("opt_")
    ab = pt.abacus
    power_base_w = float(ab["power_w"]) * float(getattr(pt, "power_factor", 1.0))   # [P] puissance réduite si besoin
    t_end_s = float(ab["time_min"] * 60.0)
    SLICE_SCALE = NEUWAVE_SLICE_SCALE   # [K] calibré ex vivo (était 0.045)

    init_pts, init_ths = get_initial_poses_neuwave(pt, cfg, mode, needles, draw=draw)
    probes = [p.copy() for p in init_pts]
    theta_cmd = list(init_ths)

    cals_eff = list(pt.cals[:needles])
    biases_eff = list(pt.aoa_biases[:needles])

    # [B]  0.0 retiré des niveaux opt_* (garde 1.2 = changement minimal strict).
    # [C6] duty_levels : PAS dans fait 5, non touché (reste (0.5, 0.75, 1.0) comme l'original).
    cfg_run = base.Config(
        organ=cfg.organ,
        gauge=ab["gauge"],
        power_w=power_base_w * SLICE_SCALE,
        t_end_s=t_end_s,
        margin_mm=cfg.margin_mm,
        horizon_steps=15,
        min_needle_sep_mm=8.0,
        control_power_levels=(0.5, 0.75, 1.0, 1.2) if is_opt else (1.0,),
        duty_levels=(0.5, 0.75, 1.0),
        allow_dwell=is_opt,
    )

    # [C7] pt.pf_plan = 1.0 maintenu : restaurer exigerait plan_two_probes (hors périmètre).
    pt.pf_plan = tuple([1.0] * needles)
    rng = np.random.default_rng(80_000 + pt.seed + len(mode) + 7_919 * draw)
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
        elif is_opt and (k % 2 == 0):
            # [C4] energy_left_frac passé à choose_action_neuwave_opt
            energy_left_frac = (budget - energy) / budget if budget > 0 else 0.0
            (shifts, dths, pfs, duties), Om_pred = choose_action_neuwave_opt(
                MT, MOm, est_probes, est_thetas, gain, pt, cfg_run,
                pf_prev, duty_prev, mode, energy_left_frac, init_pts=init_pts,
                t_now_s=k * cfg_run.stage_s
            )
            pf_prev, duty_prev = list(pfs), list(duties)

        for i in range(needles):
            if np.any(shifts[i]):
                cand_p = probes[i] + shifts[i] + rng.normal(0, cfg_run.exec_sigma_mm, 2)
                d_new, v_new = base._dist_at(rg, cand_p)
                _, v_old = base._dist_at(rg, probes[i])
                v_old = 0.0 if v_old is None else float(v_old)
                # [R] garde d'exécution : pas plus près du vaisseau que min(4 mm, distance actuelle),
                #     et jamais hors du rayon de confiance (+1 mm de marge pour le bruit d'exécution)
                in_tr = np.linalg.norm(cand_p - init_pts[i]) <= OPT_REG["max_disp_recovery_mm"] + 1.0
                if d_new is not None and v_new >= min(OPT_REG["exec_min_vessel_mm"], v_old) and in_tr:
                    probes[i] = cand_p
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
        if is_opt:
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
            MOm = Om_th
            MT = Tm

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

def run_random_draws(pt, cfg: base.Config, needles: int, K: int, record=False):
    """[T] K tirages RANDOM indépendants pour le même patient. Renvoie le tirage médian (selon target_cov)
    avec res["mc"] = statistiques (médiane, IQR, moyenne, écart-type, min, max) sur les K tirages."""
    runs = [run_arm_neuwave_3d_ready(pt, cfg, "random", needles, record=record, draw=d) for d in range(K)]
    cov = np.array([r["metrics"]["target_cov"] for r in runs], dtype=float)
    idx = int(np.argmin(np.abs(cov - np.median(cov))))
    stats = {}
    for key in ("target_cov", "tumour_cov", "tmax_vessel", "healthy_dmg", "rf_energy_J"):
        v = np.array([r["metrics"][key] for r in runs], dtype=float)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        stats[key] = dict(median=float(q2), q1=float(q1), q3=float(q3), mean=float(v.mean()),
                          std=float(v.std(ddof=1)) if K > 1 else 0.0, min=float(v.min()), max=float(v.max()))
    res = dict(runs[idx])
    res["mc"] = dict(n=K, shown_draw=idx, stats=stats)
    return res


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
            # [E] flèche insertion -> pose finale (fait 7 : la polyligne est erratique).
            if len(tr) > 1 and np.linalg.norm(tr[-1] - tr[0]) > 0.3:
                a_.annotate("", xy=tr[-1], xytext=tr[0],
                            arrowprops=dict(arrowstyle="->", color=col, lw=2.6,
                                            shrinkA=6, shrinkB=6,
                                            path_effects=halo), zorder=5)
            else:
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
        if "mc" in arm:                                                             # [T]
            st, n_mc = arm["mc"]["stats"], arm["mc"]["n"]
            tc, tv = st["target_cov"], st["tmax_vessel"]
            lines.append(f"median of {n_mc} draws: margin {tc['median']:.0%} [{tc['q1']:.0%}-{tc['q3']:.0%}] "
                         f"| vessel Tmax max {tv['max']:.0f}°C")
        lines.extend(st_lines)

        a_.text(0.02, 0.02, "\n".join(lines), transform=a_.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.5", alpha=0.93), zorder=9)
        n_lbl = "needle" if pt.abacus["needles"] == 1 else "needles"
        tag = f" (median of {arm['mc']['n']})" if "mc" in arm else ""
        a_.set_title(f"{nm.upper()}{tag}\n({pt.abacus['probe']} - {pt.abacus['gauge']}G | {pt.abacus['needles']} {n_lbl})", fontsize=9, fontweight="bold")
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
  
def _mc_single_patient(task):
    s, organ, margin, err_scale, probe, needles, arms, pf_spec = task
    cfg = base.Config(organ=organ, margin_mm=margin, err_scale=err_scale)
    pt, _ = select_abacus_and_patient(s, cfg, probe, needles)
    resolve_power_factor(pt, cfg, needles, pf_spec)                         # [P]
    mets = {}
    for nm in arms:
        m = run_arm_neuwave_3d_ready(pt, cfg, nm, needles)["metrics"]
        m["target_cov_per_kJ"] = m["target_cov"] / max(m["rf_energy_J"] / 1000.0, 1e-9)
        mets[nm] = m
    ab_clean = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in pt.abacus.items()}
    info = dict(
        min_tumour_vessel_mm=float(pt.rg.dist_vessel[pt.rg.tumour].min()),
        tumour_area_mm2=float(pt.rg.tumour.sum()),
        target_shift_mm=pt.target_shift_mm,
        abacus=ab_clean,
        power_factor=float(pt.power_factor),
    )
    return (s, mets, info)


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
        p.add_argument("--power-factor", dest="power_factor", type=_pf_arg, default="auto",
                       help="[P] facteur sur la puissance de l'abaque : 'auto' (réduit si besoin pour tenir la marge, "
                            "sans interlock ni saturation de grille) ou un nombre (ex. 0.7)")
        if name == "demo":
            p.add_argument("--seed", type=int, default=29)
            p.add_argument("--plots", action="store_true")
            p.add_argument("--random-draws", dest="random_draws", type=int, default=20,
                           help="nombre de tirages RANDOM indépendants (le tirage médian est tracé)")
        else:
            p.add_argument("--n", type=int, default=50)
            p.add_argument("--jobs", type=int, default=4, help="Parallel worker processes")

    args = ap.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    if args.cmd == "demo":
        cfg = base.Config(organ=args.organ, margin_mm=args.margin, err_scale=args.err_scale)
        pt, _ = select_abacus_and_patient(args.seed, cfg, args.probe, args.needles)
        resolve_power_factor(pt, cfg, args.needles, args.power_factor)         # [P]
        ab = pt.abacus
        print(f"=== NeuWave™ {ab['probe']} ({ab['gauge']}G) | Organ: {cfg.organ} | {args.needles} needle(s) | Margin: {cfg.margin_mm} mm ===")
        print(f"Calibration ({_CALIB_SOURCE or 'fallback'}): scale={NEUWAVE_SLICE_SCALE:.5f} | AY={NEUWAVE_AY:.2f} | DELTA={NEUWAVE_DELTA_MM:.2f} mm")
        print(f"Selected abacus: {ab['power_w']:.0f} W for {ab['time_min']} min "
              f"(expected {ab['len_cm']}x{ab['diam_cm']} cm vs target {ab['target_len_cm']}x{ab['target_diam_cm']} cm)")
        print(f"Power factor [P]: x{pt.power_factor:.2f} -> {ab['power_w'] * pt.power_factor:.0f} W per needle"
              + (f" | trials {[(t['f'], round(t['target_cov'], 2), t['ok']) for t in pt.power_factor_trials]}"
                 if hasattr(pt, 'power_factor_trials') else ""))
        results = {}
        for nm in arms:
            if nm == "random" and args.random_draws > 1:
                res = run_random_draws(pt, cfg, args.needles, args.random_draws, record=args.plots)
            else:
                res = run_arm_neuwave_3d_ready(pt, cfg, nm, args.needles, record=args.plots)
            results[nm] = res
            m = res["metrics"]
            print(f"[{nm:14s}] Tumour={m['tumour_cov']:.1%} | Margin={m['target_cov']:.1%} | "
                  f"Vessel_Tmax={m['tmax_vessel']:.1f}°C | Settings={m['needle_settings']}")
            if "mc" in res:                                                         # [T]
                st = res["mc"]["stats"]
                print(f"{'':16s}  RANDOM x{res['mc']['n']} (affiché = tirage médian n°{res['mc']['shown_draw']}): "
                      f"margin median {st['target_cov']['median']:.1%} [IQR {st['target_cov']['q1']:.1%}-{st['target_cov']['q3']:.1%}, "
                      f"min {st['target_cov']['min']:.1%}] | tumour median {st['tumour_cov']['median']:.1%} | "
                      f"Vessel_Tmax median {st['tmax_vessel']['median']:.1f}°C (max {st['tmax_vessel']['max']:.1f}°C) | "
                      f"healthy {st['healthy_dmg']['median']:.2f} | energy {st['rf_energy_J']['median'] / 1000:.2f} kJ")
        if args.plots:
            plot_neuwave_results(pt, cfg, results, args.out)
            print(f"Figure saved to {args.out}/neuwave_damage_maps.png")

    elif args.cmd == "montecarlo":
        tasks = [
            (s, args.organ, args.margin, args.err_scale, args.probe, args.needles, arms, args.power_factor)
            for s in range(1, args.n + 1)
        ]
        if args.jobs > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=args.jobs) as ex:
                res_mc = list(ex.map(_mc_single_patient, tasks))
        else:
            res_mc = [_mc_single_patient(t) for t in tasks]

        os.makedirs(args.out, exist_ok=True)
        base.print_arm_means(res_mc, arms)
        for b in arms[1:]:
            rows = base.compare_arms(res_mc, arms[0], b)
            base.print_table(rows, args.n, names=(arms[0], b), title=f"{b} vs {arms[0]}")
        with open(f"{args.out}/montecarlo_trials.json", "w") as f:
            json.dump([dict(seed=s, patient=inf, **{f"arm_{k}": v for k, v in mm.items()}) for s, mm, inf in res_mc], f, indent=2, default=float)
        print(f"\nSaved {args.n} paired trials ({args.needles} needles) to: {args.out}/montecarlo_trials.json")


if __name__ == "__main__":
    main()
