#!/usr/bin/env python3
"""
MWA_TEST - patient-specific, anatomy-aware, closed-loop microwave ablation (MWA)
research simulator.  (2-D reference implementation of the workflow in the slides.)

Pipeline implemented
  1. Synthetic patient generator (Monte Carlo factors of the "design variables" slide)
  2. Tumour morphology: centroid c_T, covariance C_T, eigen-decomposition, radial
     profile, curvature
  3. Vital-structure quantification: neighbourhood N_r, V_vital(r), surface-patch
     (vital-facing) volumes, distances, distance bands, vessel diameter/length
  4. Geometry-informed probe positioning: candidate set P={p_1..p_K}, coarse screen,
     "exact confirmation" by full forward simulation
  5. Physics: SAR = sigma|E|^2/rho  ->  Pennes bioheat  ->  Arrhenius damage,
     with tissue-state feedback (conductivity / perfusion change with damage) and
     vessel heat-sink (effective-perfusion model derived from flow rate)
  6. Dual-tuning closed-loop controller: thermal sensing + MWA_TEST (EM-model) sensing,
     confidence-weighted fusion into a treatment-state map M_k, receding-horizon
     repositioning with safety gating
  7. Fixed-vs-repositioning matched-pair Monte Carlo with paired t / Wilcoxon /
     Cohen's dz / Holm correction
  8. TWO-NEEDLE mode (--needles 2): needle #1 is placed by the single-needle planner;
     candidate positions for needle #2 are then explored virtually (nominal model),
     scoring the combined ablation (coverage, healthy / vessel damage, vessel safety)
     AND the offset of the ablation barycentre from the tumour centroid, while the two
     needle powers are tuned jointly.  The repositioning controller then moves both needles
     (coordinate descent over per-needle shift / angle / power, with a minimum
     needle-to-needle separation).  Heating of the two antennas is a LINEAR
     SUPERPOSITION of their SAR patterns (no antenna-antenna coupling is modelled).
  9. Named control ARMS (--arms), so that motion and settings can be compared separately:
       fixed              needle(s) frozen at the insertion pose, planned power held
       settings           needle(s) frozen in position AND angle; the controller tunes only
                          power fraction and dwell (duty cycle) per 10 s stage
       suggested_repositioning              controller may shift / re-angle the needle(s) AND tune power / dwell
       settings_n1frozen  (2 needles) needle #1 frozen (pose, and power if --freeze-n1-power);
                          needle #2 settings-only (frozen pose, power / dwell tuned)
       suggested_repositioning_n1frozen     (2 needles) needle #1 pose frozen (power per --freeze-n1-power);
                          needle #2 fully repositionable ("add a 2nd needle without moving the 1st")
     In a 2-needle trial, single_fixed / single_settings / single_suggested_repositioning run the same
     arms on needle #1 alone (matched single-needle reference).
       n2_repositioning[@S]    (2 needles) needle #1 inserted and held fixed from t = 0; needle #2 is NOT
                          present at first.  At t = S seconds (default --n2-intro, 30 s) the
                          fused treatment-state map is read, the best position / angle for needle #2
                          and the power fractions of both needles are chosen by virtual exploration
                          from that state, needle #2 is inserted (with its own placement error) and
                          both needles then stay fixed ("introduce a second needle adaptively").
 10. NEEDLE-CONFIGURATION EXPERIMENT (--arms configs, 2 needles, paired on the same seeds):
       1 single_fixed   one needle, fixed          3 n2_repositioning   needle 1 fixed + needle 2 introduced adaptively
       2 fixed          two needles, both fixed    4 suggested_repositioning         both needles repositionable
     Default comparisons: 1:2 (gain of a 2nd needle), 2:3 (gain of introducing it adaptively),
     3:4 (value of full flexibility).  The barycentre offset and coverage per kJ are reported for this preset.
 11. CO-PILOT SCENARIO (--arms copilot): the operator has placed needle #1 (never moved); the assistant predicts the
     ablation of needle #1 alone, finds the UNDER-TREATED residual of the target and SUGGESTS where to insert needle #2
     (one insertion, no repositioning, no path / angle change); optionally it also adapts the settings:
       secondary_introduced        N2 at the suggested position, settings NOT adapted (planned protocol powers) -> value of WHERE
       secondary_introduced_adapt  same position, power fractions of both needles tuned                       -> WHERE + HOW
       secondary_random            N2 at a random admissible position, settings not adapted (null control)    -> an extra needle alone
       secondary_random_adapt      random position + adapted settings (completes the 2 x 2 design)
     By default needle #2 is inserted before the heating starts (--secondary-intro 0; secondary_introduced@S delays it to S seconds).
     If the predicted residual is empty, needle #2 is judged unnecessary (n2_skipped).  Logged: introduction time,
     insertions after start (1), distance of N2 to the residual centroid, cos(direction of N2, missing side of N1).
     (n2_repositioning / n2_random are the earlier variants: placement AND power chosen jointly from the observed state.)
     Optional extras (montecarlo): --ni A:B [--ni-margin 0.05]  one-sided paired NON-INFERIORITY test of A vs B
     (tumour coverage, target coverage, Dice; margin to be pre-specified), --stratify  near / far-from-vessel
     strata (median split of the minimum tumour-vessel distance), --report-efficiency  target coverage per kJ.
     Safety gate and hard interlock apply identically in every arm.

!! RESEARCH SOFTWARE - synthetic 2-D physics, NOT validated, NOT for clinical use. !!

Usage
  python mwa_test.py demo   --seed 29 --plots
  python mwa_test.py montecarlo --n 40 --jobs 4 --out results
  python mwa_test.py analyze --seed 3
  python mwa_test.py demo --organ kidney --gauge 15 --power 30 --time 90
  python mwa_test.py demo --seed 29 --needles 2 --plots
  python mwa_test.py montecarlo --n 20 --jobs 4 --needles 2 --out results2
  python mwa_test.py montecarlo --n 20 --arms fixed,settings,suggested_repositioning --compare settings:suggested_repositioning
  python mwa_test.py demo --needles 2 --arms fixed,suggested_repositioning_n1frozen,suggested_repositioning --no-freeze-n1-power --plots
  python mwa_test.py export-summary --trials results/montecarlo_trials.json --out arm_summary
  python mwa_test.py select-case --trials results/montecarlo_trials.json --focus-arm suggested_repositioning --out figure_case
"""
from __future__ import annotations
import argparse, json, os, sys
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi
from scipy import stats

# ----------------------------------------------------------------------------
# Grid and constants
# ----------------------------------------------------------------------------
N = 64                      # grid points per side
DX_MM = 1.0                 # pixel size [mm]
DX = DX_MM * 1e-3           # [m]
DA = DX * DX
xs = (np.arange(N) - (N - 1) / 2) * DX_MM
X, Y = np.meshgrid(xs, xs)  # X: columns, Y: rows  (mm)

T_B = 37.0                  # blood / body temperature [C]
RHO_B, C_B = 1060.0, 3600.0
DT = 1.0                    # solver time step [s]
# Arrhenius parameters (liver, literature-typical)
LN_A, EA, R_GAS = np.log(7.39e39), 2.577e5, 8.314

# Antenna deposition pattern (normalised, anisotropic, 2-D slice)
AX, AY, DELTA_MM, R0_MM = 1.35, 0.85, 14.0, 4.0
SIGMA_REF = 0.9             # reference conductivity used in normalisation [S/m]


@dataclass
class Config:
    organ: str = "liver"               # liver | kidney | lung | thyroid | breast
    gauge: int = 14                    # needle gauge (11-17G) -> antenna core radius
    power_w: float = 20.0
    t_end_s: float = 120.0
    stage_s: float = 10.0
    horizon_steps: int = 15
    margin_mm: float = 5.0
    band_mm: float = 8.0               # healthy peri-target band used for metrics
    active_len_mm: float = 20.0        # effective antenna thickness in 2-D->3-D mapping
    # sensing
    sigma_T: float = 2.0               # thermometry noise [C]
    pos_sigma_mm: float = 0.6          # MWA_TEST probe-position sensing noise
    theta_sigma_deg: float = 3.0       # MWA_TEST angle-of-arrival sensing noise
    exec_sigma_mm: float = 0.3         # repositioning execution noise
    # safety
    vessel_T_limit: float = 50.0
    nontarget_om_limit: float = 3.0    # controller gate
    interlock_om: float = 8.0          # hard shutdown (both arms)
    # controller cost weights
    w_tumour: float = 3.0
    w_margin: float = 1.5
    w_healthy: float = 2.5
    w_vessel: float = 4.0
    w_energy: float = 0.15
    w_approach: float = 1.0            # pull toward the tumour when the probe starts far outside
    # planner
    coarse_dose_K: float = 90.0
    min_vessel_dist_mm: float = 3.0
    top_k_exact: int = 12
    # two-needle planning / control
    min_needle_sep_mm: float = 6.0     # minimum needle-to-needle distance
    power_grid: tuple = (0.25, 0.5, 1.0)  # power fractions explored for each needle (joint tuning);
                                          # add 0.0 to let the planner switch a needle off
    lam_bary: float = 0.0              # penalty [objective points / mm] on barycentre-to-centroid offset
                                       # (0 = barycentre OFF in planning; kept as an optional tie-breaker)
    lam_energy: float = 3.0            # small penalty on mean power fraction (tie-breaker)
    coord_sweeps: int = 1              # coordinate-descent sweeps over the needles in the controller
    # controller settings (power / dwell)
    control_power_levels: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)   # power fractions available to the controller
    duty_levels: tuple = (0.25, 0.5, 0.75, 1.0)  # dwell: fraction of each stage the needle is ON
    allow_dwell: bool = True           # let the controller choose a per-stage duty cycle
    freeze_n1_power: bool = True       # *_n1frozen arms: hold needle #1 at its planned power too
    n2_intro_s: float = 30.0           # n2_repositioning: time at which needle #2 is introduced [s]
    err_scale: float = 1.0             # multiplies every needle placement error (robustness to navigation error)
    n1_placement: str = "random"       # needle #1 placement, varied per simulation: planned | random | eccentric | top
    n1_alt_names: tuple = ("CENTRAL", "CENTRAL_MINOR", "ECCENTRIC_50", "ECCENTRIC_75", "BOUNDARY")   # pool for random / eccentric
    n1_ecc_min_mm: float = 4.0         # 'eccentric': keep placements whose predicted ablation barycentre is >= this far from the ideal centre
    secondary_pf: tuple = None         # secondary_* arms, settings NOT adapted: power fractions (N1, N2); None = the planned protocol powers (pt.pf_plan), as in 'fixed'
    residual_min_px: int = 3           # secondary_* arms: below this many untreated target voxels needle #2 is not needed
    secondary_intro_s: float = 0.0     # secondary_* arms: insertion time of needle #2 [s]; 0 = before the heating starts


G_VOL = None  # set in init_norm()


def pattern(px, py, theta_deg):
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    u = (X - px) * c + (Y - py) * s
    v = -(X - px) * s + (Y - py) * c
    r = np.sqrt((u / AX) ** 2 + (v / AY) ** 2)
    return np.exp(-r / DELTA_MM) / (r ** 2 + R0_MM ** 2)


def init_norm(cfg: Config):
    """Apply organ / gauge settings and normalise the antenna pattern."""
    global G_VOL, BASE, R0_MM
    if cfg.organ not in ORGANS:
        raise ValueError(f"organ must be one of {sorted(ORGANS)}")
    if cfg.gauge not in GAUGE_OD_MM:
        raise ValueError(f"gauge must be one of {sorted(GAUGE_OD_MM)}")
    BASE = {**ORGANS[cfg.organ], 2: _VESSEL}
    R0_MM = R0_PER_OD * GAUGE_OD_MM[cfg.gauge]
    G_VOL = pattern(0, 0, 0).sum() * DA * (cfg.active_len_mm * 1e-3)


def sar_field(sigma_eff, rho, probe, theta, P_w):
    """SAR = sigma |E|^2 / rho   [W/kg].  |E|^2 scaled so the unit-power pattern
    integrates to P over the active volume."""
    E2 = P_w * pattern(probe[0], probe[1], theta) / (G_VOL * SIGMA_REF)  # V^2/m^2 (scaled)
    return sigma_eff * E2 / rho


# ----------------------------------------------------------------------------
# Tissue properties
# ----------------------------------------------------------------------------
# Organ presets: label 0 = parenchyma, label 1 = tumour, label 2 = blood vessel.
# rho [kg/m3], c [J/kg/K], k [W/m/K], w perfusion [1/s], sigma [S/m] (~2.45 GHz).
# !! Non-liver values are ILLUSTRATIVE placeholders - replace with values from the
# !! IT'IS Tissue Properties Database / your own literature review before use.
_VESSEL = dict(rho=1060., c=3600., k=0.52, w=0.0, sigma=2.50)
ORGANS = {
    "liver":   {0: dict(rho=1050., c=3600., k=0.52, w=0.0064, sigma=0.90),
                1: dict(rho=1045., c=3650., k=0.55, w=0.0040, sigma=1.40)},
    "kidney":  {0: dict(rho=1050., c=3700., k=0.54, w=0.0300, sigma=1.50),
                1: dict(rho=1045., c=3650., k=0.55, w=0.0150, sigma=1.60)},
    "lung":    {0: dict(rho=400.,  c=3800., k=0.28, w=0.0020, sigma=0.40),
                1: dict(rho=1040., c=3650., k=0.55, w=0.0040, sigma=1.30)},
    "thyroid": {0: dict(rho=1050., c=3600., k=0.50, w=0.0200, sigma=1.00),
                1: dict(rho=1045., c=3650., k=0.52, w=0.0100, sigma=1.30)},
    "breast":  {0: dict(rho=980.,  c=3000., k=0.35, w=0.0010, sigma=0.50),
                1: dict(rho=1040., c=3600., k=0.50, w=0.0030, sigma=1.40)},
}
BASE = {**ORGANS["liver"], 2: _VESSEL}

# Needle gauge -> outer diameter [mm]. In this model the gauge only sets the
# antenna core radius R0 (thicker needle = broader, cooler core). Shaft heating,
# power-handling limits and cooling are NOT modelled.
GAUGE_OD_MM = {11: 3.05, 12: 2.77, 13: 2.41, 14: 2.11, 15: 1.83, 16: 1.65, 17: 1.47}
R0_PER_OD = 4.0 / 2.11   # calibrated so 14G -> R0 = 4 mm (the default)


def vessel_perfusion_from_flow(D_mm, u_ms=0.10, L_mm=25.0, w_cap=0.30):
    """Effective-perfusion heat-sink: Vdot = pi D^2/4 * u, divided by the heated
    segment volume (A*L)  ->  w = u/L [1/s], capped for numerical stability."""
    Vdot = np.pi * (D_mm * 1e-3) ** 2 / 4 * u_ms
    seg_vol = np.pi * (D_mm * 1e-3) ** 2 / 4 * (L_mm * 1e-3)
    return float(min(Vdot / seg_vol, w_cap))


class Props:
    def __init__(self, labels, jit=None, vessel_w=0.15):
        jit = jit or {}
        g = lambda k: jit.get(k, 1.0)
        self.labels = labels
        shape = labels.shape
        self.rho, self.c, self.k, self.w, self.sigma = (np.zeros(shape) for _ in range(5))
        for lab, name in ((0, "liver"), (1, "tumour"), (2, "vessel")):
            m = labels == lab
            b = BASE[lab]
            th = g(f"{name}_th")
            self.rho[m] = b["rho"] * th
            self.c[m] = b["c"] * th
            self.k[m] = b["k"] * th
            self.w[m] = (vessel_w if lab == 2 else b["w"] * g(f"{name}_perf"))
            self.sigma[m] = b["sigma"] * g(f"{name}_die")
        self.vessel = labels == 2
        self.not_vessel = (~self.vessel).astype(float)
        self.rhoc = self.rho * self.c
        kp = np.pad(self.k, 1, mode="edge")
        kc = kp[1:-1, 1:-1]
        self.ke = 0.5 * (kc + kp[1:-1, 2:]); self.kw_ = 0.5 * (kc + kp[1:-1, :-2])
        self.kn = 0.5 * (kc + kp[2:, 1:-1]); self.ks = 0.5 * (kc + kp[:-2, 1:-1])


def arrhenius_rate(T):
    return np.exp(LN_A - EA / (R_GAS * (T + 273.15)))


def step(T, Om, pr: Props, sar_unit, rho_sar_scale):
    """One explicit step of Pennes bioheat + Arrhenius, with tissue-state feedback.
    rho c dT/dt = div(k grad T) + rho_b c_b w (T_b - T) + Q_e ,  Q_e = rho*SAR"""
    dmg = 1.0 - np.exp(-Om)
    sigma_eff = pr.sigma * (1.0 - 0.5 * dmg * pr.not_vessel)      # dielectric state change
    Q = sigma_eff * sar_unit * rho_sar_scale                       # = rho * SAR
    Tp = np.pad(T, 1, constant_values=T_B)
    lap = (pr.ke * (Tp[1:-1, 2:] - T) + pr.kw_ * (Tp[1:-1, :-2] - T)
           + pr.kn * (Tp[2:, 1:-1] - T) + pr.ks * (Tp[:-2, 1:-1] - T)) / DX ** 2
    w_eff = pr.w * np.where(pr.vessel, 1.0, 1.0 - dmg)             # perfusion shutdown
    perf = RHO_B * C_B * w_eff * (T_B - T)
    Tn = np.minimum(T + DT * (lap + perf + Q) / pr.rhoc, 100.0)
    return Tn, Om + DT * arrhenius_rate(Tn)


def advance(T, Om, pr, probe, theta, P_w, n, gain=1.0, duty=1.0, n_stage=10):
    """duty < 1: within every stage of n_stage steps the antenna is ON for the first
    round(duty*n_stage) steps and OFF for the rest (explicit dwell control)."""
    pat = pattern(probe[0], probe[1], theta) / (G_VOL * SIGMA_REF)
    scale = P_w * gain
    n_on = n_stage if duty >= 1.0 else int(round(duty * n_stage))
    for j in range(n):
        T, Om = step(T, Om, pr, pat, scale if (j % n_stage) < n_on else 0.0)
    return T, Om


def pattern_multi(probes, thetas, powers_w):
    """Superposition of several antennas: sum_i P_i * pattern_i, with the same
    normalisation as the single-needle case.  Each needle has its own power [W]."""
    pat = np.zeros((N, N))
    for p, th, P in zip(probes, thetas, powers_w):
        if P > 0:
            pat += P * pattern(p[0], p[1], th)
    return pat / (G_VOL * SIGMA_REF)


def stage_patterns(probes, thetas, powers_w, duties, n_stage):
    """List (length n_stage) of heating patterns for one control stage.  Needle i is ON
    for the first round(duty_i*n_stage) steps and OFF afterwards (dwell control)."""
    duties = list(duties)
    if all(d >= 1.0 for d in duties):
        pat = pattern_multi(probes, thetas, powers_w)
        return [pat] * n_stage
    pats = [pattern_multi([p], [t], [P]) for p, t, P in zip(probes, thetas, powers_w)]
    zero, cache, out = np.zeros((N, N)), {}, []
    for j in range(n_stage):
        key = tuple(j < int(round(d * n_stage)) for d in duties)
        if key not in cache:
            cache[key] = sum((q for q, on in zip(pats, key) if on), zero)
        out.append(cache[key])
    return out


def advance_multi(T, Om, pr, probes, thetas, powers_w, n, gain=1.0, duty=None, n_stage=10):
    """Multi-needle counterpart of advance(): linear superposition of the SAR patterns
    (no antenna-antenna coupling), optional per-needle duty cycle (scalar or list).
    With one needle and duty=1 it is identical to advance()."""
    K = len(probes)
    duty = [1.0] * K if duty is None else ([duty] * K if np.isscalar(duty) else list(duty))
    pats = stage_patterns(probes, thetas, np.asarray(powers_w, float) * gain, duty, n_stage)
    for j in range(n):
        T, Om = step(T, Om, pr, pats[j % n_stage], 1.0)             # power already folded into pat
    return T, Om


def ablation_barycenter(Om, weight=True):
    """Barycentre [mm] of the ablated zone (Omega >= 1); optionally damage-weighted.
    Returns None when nothing is ablated."""
    abl = Om >= 1.0
    if not abl.any():
        return None
    if weight:
        w = (1.0 - np.exp(-Om))[abl]
        return np.array([np.average(X[abl], weights=w), np.average(Y[abl], weights=w)])
    return np.array([X[abl].mean(), Y[abl].mean()])


def ideal_centre(rg):
    """Centre of the DESIRED ablation (target_eval = margin zone without the vessel ring).  It differs from the
    tumour centroid when the vessel forces an asymmetric ablation."""
    return np.array([X[rg.target_eval].mean(), Y[rg.target_eval].mean()])


def bary_offset(Om, rg, none_value=30.0, ref="tumour"):
    """Distance [mm] between the ablation barycentre and the tumour centroid (ref='tumour') or the ideal
    centre of the desired ablation (ref='target').  none_value if nothing is ablated."""
    b = ablation_barycenter(Om)
    if b is None:
        return none_value
    c = np.array([X[rg.tumour].mean(), Y[rg.tumour].mean()]) if ref == "tumour" else ideal_centre(rg)
    return float(np.linalg.norm(b - c))


# ----------------------------------------------------------------------------
# Patient generator and regions
# ----------------------------------------------------------------------------
class Regions:
    def __init__(self, labels, margin_mm, band_mm):
        self.tumour = labels == 1
        self.vessel = labels == 2
        self.dist_tumour = ndi.distance_transform_edt(~self.tumour) * DX_MM
        self.dist_vessel = ndi.distance_transform_edt(~self.vessel) * DX_MM
        self.target_full = self.dist_tumour <= margin_mm
        self.vessel_ring = ndi.binary_dilation(self.vessel, iterations=1)
        self.target_eval = self.target_full & ~self.vessel_ring
        self.margin_ring = self.target_full & ~self.tumour & ~self.vessel_ring
        self.band = (self.dist_tumour > margin_mm) & (self.dist_tumour <= margin_mm + band_mm) & ~self.vessel_ring
        self.nontarget = ~self.target_full & ~self.vessel_ring
        self.near_vessel = (self.dist_vessel <= 4.0).astype(float)


@dataclass
class Patient:
    seed: int
    labels: np.ndarray
    rg: Regions
    plant: Props          # "true" physics (jittered)
    nominal: Props        # what the planner / controller believes
    cal: float            # true antenna power calibration factor
    aoa_bias: float       # deg, orientation calibration bias
    err_vec: np.ndarray   # initial placement error [mm]
    geom: dict = field(default_factory=dict)
    xy_plan: np.ndarray = None
    theta_plan: float = 0.0
    probe_start: np.ndarray = None
    # second needle (two-needle mode); drawn from an independent RNG stream so that
    # the single-needle patients are unchanged
    xy_plan2: np.ndarray = None
    theta_plan2: float = 0.0
    probe_start2: np.ndarray = None
    pf_plan: tuple = (1.0, 1.0)     # planned power fractions (needle 1, needle 2)
    err_vec2: np.ndarray = None
    aoa_bias2: float = 0.0
    cal2: float = 1.0
    n1_id: str = ""                          # candidate chosen for needle #1 (planned or alternative placement)
    n1_name: str = ""
    n2_name: str = ""                        # candidate chosen for needle #2 by the offline two-needle plan
    n1_bary_pred: float = float("nan")       # predicted offset [mm] of the needle-#1-only ablation barycentre from the ideal centre
    n1_bary_xy: np.ndarray = None
    target_shift_mm: float = 0.0             # tumour centroid -> desired-ablation (target) centroid [mm]: asymmetry of the objective


def make_patient(seed: int, cfg: Config) -> Patient:
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(9, 13), rng.uniform(6, 9)
    rot = np.deg2rad(rng.uniform(0, 360))
    c0 = rng.uniform(-4, 4, 2)
    xr = (X - c0[0]) * np.cos(rot) + (Y - c0[1]) * np.sin(rot)
    yr = -(X - c0[0]) * np.sin(rot) + (Y - c0[1]) * np.cos(rot)
    tumour = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
    # protected vessel near the prescribed margin
    side = rng.choice([-1, 1])
    ext_x = np.sqrt((a * np.cos(rot)) ** 2 + (b * np.sin(rot)) ** 2)
    vx = c0[0] + side * (ext_x + cfg.margin_mm + rng.uniform(-3, 3))
    vy = c0[1] + rng.uniform(-3, 3)
    sx, sy = rng.uniform(2.5, 3.5), rng.uniform(11, 15)
    vessel = (((X - vx) / sx) ** 2 + ((Y - vy) / sy) ** 2 <= 1.0) & ~tumour
    labels = np.zeros((N, N), int); labels[tumour] = 1; labels[vessel] = 2
    rg = Regions(labels, cfg.margin_mm, cfg.band_mm)

    U = lambda lo, hi: rng.uniform(lo, hi)
    jit = {"liver_th": U(.9, 1.1), "tumour_th": U(.9, 1.1), "liver_die": U(.9, 1.1),
           "tumour_die": U(.9, 1.1), "liver_perf": U(.9, 1.1), "tumour_perf": U(.9, 1.1)}
    Dv = 2 * min(sx, sy)
    vw = vessel_perfusion_from_flow(Dv)
    plant = Props(labels, jit, vessel_w=vw)
    nominal = Props(labels, None, vessel_w=vw)
    mag, ang = U(3, 8), np.deg2rad(U(0, 360))
    pt = Patient(seed, labels, rg, plant, nominal, cal=U(.85, 1.15), aoa_bias=U(-10, 10),
                 err_vec=mag * np.array([np.cos(ang), np.sin(ang)]),
                 geom=dict(a=a, b=b, rot_deg=np.rad2deg(rot), centre=c0, vessel_semi=(sx, sy)))
    r2 = np.random.default_rng(20_000 + seed)                       # independent stream for needle #2
    mag2, ang2 = r2.uniform(3, 8), np.deg2rad(r2.uniform(0, 360))
    pt.err_vec2 = mag2 * np.array([np.cos(ang2), np.sin(ang2)])
    pt.aoa_bias2, pt.cal2 = r2.uniform(-10, 10), r2.uniform(.85, 1.15)
    return pt


# ----------------------------------------------------------------------------
# Tumour morphology and vital-structure quantification
# ----------------------------------------------------------------------------
def morphology(mask):
    """c_T = (1/V)∫x dV ;  C_T = (1/V)∫(x-c)(x-c)^T dV ; eigen-decomposition;
    radial profile r(theta), perimeter and local curvature (star-shaped targets)."""
    pts = np.c_[X[mask], Y[mask]]
    V = mask.sum() * DA * 1e6                                   # "volume" (area in 2-D) mm^2
    c = pts.mean(0)
    C = (pts - c).T @ (pts - c) / len(pts)
    lam, vec = np.linalg.eigh(C)
    lam, vec = lam[::-1], vec[:, ::-1]
    nang = 72
    ang = np.linspace(0, 2 * np.pi, nang, endpoint=False)
    rs = np.linspace(0, 30, 241)
    rr = np.zeros(nang)
    for i, t in enumerate(ang):
        xx = (c[0] - xs[0]) / DX_MM + rs * np.cos(t) / DX_MM
        yy = (c[1] - xs[0]) / DX_MM + rs * np.sin(t) / DX_MM
        vals = ndi.map_coordinates(mask.astype(float), [yy, xx], order=1, mode="constant")
        idx = np.where(vals >= 0.5)[0]
        rr[i] = rs[idx.max()] if len(idx) else 0
    rr = ndi.uniform_filter1d(rr, 3, mode="wrap")
    h = 2 * np.pi / nang
    r1 = (np.roll(rr, -1) - np.roll(rr, 1)) / (2 * h)
    r2 = (np.roll(rr, -1) - 2 * rr + np.roll(rr, 1)) / h ** 2
    kappa = (rr ** 2 + 2 * r1 ** 2 - rr * r2) / np.power(rr ** 2 + r1 ** 2, 1.5)
    P = np.sum(np.hypot(*np.diff(np.c_[rr * np.cos(ang), rr * np.sin(ang)], axis=0, append=[[rr[0], 0]]).T))
    return dict(centroid=c, cov=C, eigvals=lam, eigvecs=vec, area_mm2=V, perimeter_mm=float(P),
                semi_axes_mm=2 * np.sqrt(lam), major_angle_deg=float(np.degrees(np.arctan2(vec[1, 0], vec[0, 0]))),
                circularity=float(4 * np.pi * V / P ** 2), radial=rr, radial_angles=ang,
                curvature_mean=float(np.mean(kappa)), curvature_max=float(kappa.max()))


def quantify_vitals(rg: Regions, region, vital, r_mm=10.0, n_patches=8, bands=(2, 5, 10), conf=1.0):
    """Items 1-9 of 'Quantification of vital anatomical structures' (2-D version)."""
    dist = ndi.distance_transform_edt(~region) * DX_MM
    Nr = dist <= r_mm                                              # N_r(Omega_R)
    out = {"r_mm": r_mm}
    out["V_vital_mm2"] = float((vital & Nr).sum() * DX_MM ** 2)    # sum I_vital I_N dV
    # surface patches Gamma_k via angular sectors; W_k = nearest-surface assignment
    c = np.array([X[region].mean(), Y[region].mean()])
    sector = (np.floor((np.arctan2(Y - c[1], X - c[0]) + np.pi) / (2 * np.pi) * n_patches).astype(int)) % n_patches
    out["V_vital_facing_k"] = [float((vital & Nr & (sector == k)).sum() * DX_MM ** 2) for k in range(n_patches)]
    out["V_vital_facing_total"] = float(sum(out["V_vital_facing_k"]))
    d_v = dist[vital]
    out["min_dist_mm"] = float(d_v.min()) if d_v.size else None
    out["mean_dist_mm"] = float(d_v.mean()) if d_v.size else None
    out["distance_bands_fraction"] = {f"<= {b} mm": float((d_v <= b).mean()) if d_v.size else 0.0 for b in bands}
    if vital.any():
        pts = np.c_[X[vital], Y[vital]]
        C = np.cov(pts.T, bias=True); lam, vec = np.linalg.eigh(C)
        ax = vec[:, 1]
        out["structure_area_mm2"] = float(vital.sum() * DX_MM ** 2)
        out["centerline_length_mm"] = float(np.sqrt(12 * lam[1]))   # rectangle approx
        out["local_diameter_mm"] = float(2 * ndi.distance_transform_edt(vital).max() * DX_MM)
        n_hat = (np.array([X[vital].mean(), Y[vital].mean()]) - c); n_hat /= np.linalg.norm(n_hat) + 1e-9
        out["orientation_vs_target_surface_deg"] = float(np.degrees(np.arccos(abs(ax @ n_hat))))
    out["segmentation_confidence"] = conf
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def evaluate(Om, rg: Regions):
    dmg = Om >= 1.0
    d = 1 - np.exp(-Om)
    A, B = dmg, rg.target_full
    return dict(tumour_cov=float(dmg[rg.tumour].mean()),
                target_cov=float(dmg[rg.target_eval].mean()),
                dice=float(2 * (A & B).sum() / (A.sum() + B.sum() + 1e-9)),
                healthy_dmg=float(d[rg.band].mean()),
                vessel_dmg=float(d[rg.vessel_ring].mean()),
                max_nontarget_om=float(Om[rg.nontarget].max()))


# ----------------------------------------------------------------------------
# Geometry-informed probe positioning
# ----------------------------------------------------------------------------
def generate_candidates(pt: Patient, cfg: Config):
    m = morphology(pt.rg.tumour)
    c, ang0 = m["centroid"], m["major_angle_deg"]
    cands = [dict(name="CENTRAL", xy=c.copy(), theta=ang0), dict(name="CENTRAL_MINOR", xy=c.copy(), theta=ang0 + 90)]
    for k in range(8):
        phi = np.deg2rad(ang0 + 45 * k)
        r_b = float(np.interp(phi % (2 * np.pi), np.r_[m["radial_angles"], 2 * np.pi], np.r_[m["radial"], m["radial"][0]]))
        u = np.array([np.cos(phi), np.sin(phi)])
        spec = {"ECCENTRIC_50": 0.5 * r_b, "ECCENTRIC_75": 0.75 * r_b, "BOUNDARY": r_b,
                "MARGIN_IN": r_b + 0.5 * cfg.margin_mm, "OUTSIDE_2": r_b + 2.0}
        for nm, rad in spec.items():
            for th in (ang0, ang0 + 90):
                cands.append(dict(name=nm, xy=c + rad * u, theta=th, dir_deg=45 * k))
    ok = []
    for cd in cands:                                                 # access / safety constraints
        ix = int(round((cd["xy"][0] - xs[0]) / DX_MM)); iy = int(round((cd["xy"][1] - xs[0]) / DX_MM))
        if 0 <= ix < N and 0 <= iy < N and pt.rg.dist_vessel[iy, ix] >= cfg.min_vessel_dist_mm:
            ok.append(cd)
    for i, cd in enumerate(ok):
        cd["id"] = f"C{i}"
    return ok, m


def objective(met):
    return 100 * (met["tumour_cov"] + met["target_cov"]) - 60 * met["healthy_dmg"] - 60 * met["vessel_dmg"]


def plan_probe(pt: Patient, cfg: Config):
    cands, morph = generate_candidates(pt, cfg)
    rg, nom = pt.rg, pt.nominal
    # coarse screen: conduction-free deposited-energy proxy
    for cd in cands:
        sar = sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], cfg.power_w)
        dose = sar * cfg.t_end_s / nom.c                            # K, no losses
        hit = dose >= cfg.coarse_dose_K
        cd["coarse"] = float(hit[rg.tumour].mean() + hit[rg.target_eval].mean()
                             - hit[rg.band].mean() - 2 * hit[rg.vessel_ring].mean())
    top = sorted(cands, key=lambda d: -d["coarse"])[:cfg.top_k_exact]
    n = int(cfg.t_end_s / DT)
    for cd in top:                                                  # exact confirmation
        T, Om = advance(np.full((N, N), T_B), np.zeros((N, N)), nom, cd["xy"], cd["theta"], cfg.power_w, n)
        cd["metrics"] = evaluate(Om, rg); cd["confirmed"] = objective(cd["metrics"])
    top.sort(key=lambda d: -d["confirmed"])
    best = top[0]                                                   # best confirmed single-needle plan
    ideal = ideal_centre(rg)
    chosen = best if cfg.n1_placement == "planned" else _pick_alternative_n1(pt, cfg, cands, top, nom, ideal)
    pt.xy_plan, pt.theta_plan = chosen["xy"].copy(), chosen["theta"]
    pt.probe_start = chosen["xy"] + cfg.err_scale * pt.err_vec
    pt.n1_id, pt.n1_name = chosen.get("id", ""), chosen["name"]
    _, Om1 = advance(np.full((N, N), T_B), np.zeros((N, N)), nom, pt.xy_plan, pt.theta_plan, cfg.power_w, n)
    b1 = ablation_barycenter(Om1)                                   # predicted needle-#1-only ablation
    pt.n1_bary_xy = None if b1 is None else b1
    pt.n1_bary_pred = 30.0 if b1 is None else float(np.linalg.norm(b1 - ideal))
    pt.target_shift_mm = float(np.linalg.norm(ideal - np.array([X[rg.tumour].mean(), Y[rg.tumour].mean()])))
    return top, morph


def _pick_alternative_n1(pt, cfg, cands, top, nom, ideal):
    """Needle #1 is NOT frozen at one plan across simulations: one alternative placement is drawn per patient
    (seeded), so that the first ablation starts centred in some simulations and off-centre in others.
      random    uniform over the admissible inside / boundary candidates (cfg.n1_alt_names)
      eccentric same pool restricted to placements whose predicted single-needle ablation barycentre lies
                >= cfg.n1_ecc_min_mm from the ideal centre (forces an asymmetric first ablation)
      top       uniform over the top-k confirmed plans"""
    rng = np.random.default_rng(40_000 + pt.seed)
    if cfg.n1_placement == "top":
        pool = list(top)
    else:
        pool = [c for c in cands if c["name"] in cfg.n1_alt_names] or list(cands)
        if cfg.n1_placement == "eccentric":
            offs = []
            for cd in pool:
                hit = sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], cfg.power_w) * cfg.t_end_s / nom.c >= cfg.coarse_dose_K
                b = ablation_barycenter(hit.astype(float))
                offs.append(30.0 if b is None else float(np.linalg.norm(b - ideal)))
            ecc = [c for c, o in zip(pool, offs) if o >= cfg.n1_ecc_min_mm]
            pool = ecc or [pool[int(np.argmax(offs))]]
    return pool[int(rng.integers(len(pool)))]


def plan_two_probes(pt: Patient, cfg: Config):
    """Sequential two-needle planning.
      1. needle #1 = best single-needle plan (plan_probe, run first if needed);
      2. every admissible position / orientation for needle #2 is explored VIRTUALLY
         with the nominal model (coarse superposed-dose screen -> exact confirmation);
      3. for each confirmed candidate the powers of BOTH needles are tuned jointly on
         cfg.power_grid; the score is the usual objective, minus a penalty on the offset
         between the ablation barycentre and the tumour centroid, minus a small energy
         term, minus a penalty if the vessel / non-target safety limits are exceeded.
    Sets pt.xy_plan2, pt.theta_plan2, pt.probe_start2, pt.pf_plan.  Returns (ranking, morph)."""
    if pt.xy_plan is None:
        plan_probe(pt, cfg)
    rg, nom = pt.rg, pt.nominal
    p1, th1 = pt.xy_plan.copy(), pt.theta_plan
    cands, morph = generate_candidates(pt, cfg)
    cands = [c for c in cands if np.linalg.norm(c["xy"] - p1) >= cfg.min_needle_sep_mm]
    n = int(cfg.t_end_s / DT)
    sar1 = sar_field(nom.sigma, nom.rho, p1, th1, cfg.power_w)
    for cd in cands:                                                # coarse screen (both needles on)
        sar = sar1 + sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], cfg.power_w)
        hit = sar * cfg.t_end_s / nom.c >= cfg.coarse_dose_K
        off = 0.0
        if cfg.lam_bary > 0:                                        # barycentre term is optional (default off)
            b = ablation_barycenter(hit.astype(float))
            off = 30.0 if b is None else float(np.linalg.norm(b - morph["centroid"]))
        cd["coarse"] = float(hit[rg.tumour].mean() + hit[rg.target_eval].mean()
                             - hit[rg.band].mean() - 2 * hit[rg.vessel_ring].mean() - 0.02 * cfg.lam_bary * off)
    top = sorted(cands, key=lambda d: -d["coarse"])[:cfg.top_k_exact]
    T0, Om0 = np.full((N, N), T_B), np.zeros((N, N))
    for cd in top:                                                  # exact confirmation + joint power tuning
        cd["confirmed"] = -np.inf
        for pf1 in cfg.power_grid:
            for pf2 in cfg.power_grid:
                if pf1 == 0 and pf2 == 0:
                    continue
                T, Om = advance_multi(T0, Om0, nom, [p1, cd["xy"]], [th1, cd["theta"]],
                                      [cfg.power_w * pf1, cfg.power_w * pf2], n)
                met = evaluate(Om, rg)
                off = bary_offset(Om, rg)
                score = objective(met) - cfg.lam_bary * off - cfg.lam_energy * (pf1 + pf2) / 2
                if T[rg.vessel_ring].max() > cfg.vessel_T_limit or met["max_nontarget_om"] > cfg.nontarget_om_limit:
                    score -= 50.0                                   # explicit safety penalty
                if score > cd["confirmed"]:
                    cd.update(confirmed=float(score), pf=(pf1, pf2), metrics=met,
                              bary_offset=off, Om_pred=Om)
    top.sort(key=lambda d: -d["confirmed"])
    best = top[0]
    pt.xy_plan2, pt.theta_plan2 = best["xy"].copy(), best["theta"]
    pt.pf_plan = tuple(float(v) for v in best["pf"])
    pt.probe_start2 = best["xy"] + cfg.err_scale * pt.err_vec2
    pt.n2_name = best["name"]
    return top, morph


# ----------------------------------------------------------------------------
# Dual-tuning closed-loop controller
# ----------------------------------------------------------------------------
def plan_n2_online(pt: Patient, cfg: Config, MT, MOm, gain, est_p1, est_th1, n_rem, rng=None):
    """Introduce needle #2 from the OBSERVED state.  Starting from the fused treatment-state
    estimate (MT, MOm) with needle #1 at its estimated pose, every admissible pose for needle #2 is
    explored virtually for the remaining n_rem steps (coarse screen of the still-untreated target,
    then exact forward simulation), and the power fractions of both needles are tuned jointly on
    cfg.power_grid.  Same score as plan_two_probes (objective, energy, safety).
    Returns dict(xy, theta, pf, id, name, score)."""
    rg, nom = pt.rg, pt.nominal
    cands, _morph = generate_candidates(pt, cfg)
    cands = [c for c in cands if np.linalg.norm(c["xy"] - est_p1) >= cfg.min_needle_sep_mm]
    if not cands:                                                    # degenerate: fall back to the offline plan
        return dict(xy=pt.xy_plan2.copy(), theta=pt.theta_plan2, pf=tuple(pt.pf_plan), id="offline", name="OFFLINE", score=np.nan)
    t_rem, P_eff, done = n_rem * DT, cfg.power_w * gain, MOm >= 1.0
    sar1 = sar_field(nom.sigma, nom.rho, est_p1, est_th1, P_eff)
    for cd in cands:                                                 # coarse screen on the still-untreated target
        hit = (sar1 + sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], P_eff)) * t_rem / nom.c >= cfg.coarse_dose_K
        tot, new = hit | done, hit & ~done
        cd["coarse"] = float(tot[rg.tumour].mean() + tot[rg.target_eval].mean()
                             - new[rg.band].mean() - 2 * new[rg.vessel_ring].mean())
    if rng is not None:                                              # control arm: random admissible placement, power still tuned
        pool = [c for c in cands if c["name"] in cfg.n1_alt_names] or cands
        top = [pool[int(rng.integers(len(pool)))]]
    else:
        top = sorted(cands, key=lambda d: -d["coarse"])[:cfg.top_k_exact]
    best = None
    for cd in top:                                                   # exact confirmation + joint power tuning
        for pf1 in cfg.power_grid:
            for pf2 in cfg.power_grid:
                if pf1 == 0 and pf2 == 0:
                    continue
                T, Om = advance_multi(MT, MOm, nom, [est_p1, cd["xy"]], [est_th1, cd["theta"]],
                                      [cfg.power_w * pf1, cfg.power_w * pf2], n_rem, gain)
                met = evaluate(Om, rg)
                score = objective(met) - cfg.lam_energy * (pf1 + pf2) / 2
                if cfg.lam_bary > 0:
                    score -= cfg.lam_bary * bary_offset(Om, rg)
                if T[rg.vessel_ring].max() > cfg.vessel_T_limit or met["max_nontarget_om"] > cfg.nontarget_om_limit:
                    score -= 50.0
                if best is None or score > best["score"]:
                    best = dict(xy=cd["xy"].copy(), theta=cd["theta"], pf=(float(pf1), float(pf2)),
                                id=cd["id"], name=cd["name"], score=float(score))
    return best


def plan_secondary(pt: Patient, cfg: Config, MT, MOm, gain, est_p1, est_th1, n_rem, placement="optimised", adapt=False, rng=None):
    """Co-pilot suggestion of the second needle.  Needle #1 stays where the operator put it.
      1. predict the ablation of needle #1 ALONE from the current treatment state to the end of the treatment;
      2. residual = target_eval voxels still below the ablation threshold (Omega < 1);  empty -> return None (N2 not needed);
      3. choose the pose of needle #2 among the admissible candidates (anchored on the tumour centroid, vessel / healthy / non-target
         constraints through the objective): coarse screen of the residual covered, then exact forward simulation of N1 + N2 at the
         fixed settings (cfg.secondary_pf, default = the planned protocol powers) ('random' = random admissible pose, the null control);
      4. adapt=True additionally tunes the power fractions of both needles at that pose (cfg.power_grid).
    Returns dict(xy, theta, pf, id, name, residual_px, dist_resid, cos_missing ...) or None."""
    rg, nom = pt.rg, pt.nominal
    pf1, pf2 = cfg.secondary_pf if cfg.secondary_pf is not None else pt.pf_plan      # standard protocol powers unless overridden
    _, Om1 = advance(MT, MOm, nom, est_p1, est_th1, cfg.power_w * pf1, n_rem, gain)         # needle #1 alone
    residual = rg.target_eval & (Om1 < 1.0)
    n_res = int(residual.sum())
    if n_res < cfg.residual_min_px:
        return None
    res_c = np.array([X[residual].mean(), Y[residual].mean()])
    b1 = ablation_barycenter(Om1)
    miss_from = est_p1 if b1 is None else b1                          # the 'missing side' points from the N1 ablation to the residual
    cands, _m = generate_candidates(pt, cfg)
    cands = [c for c in cands if np.linalg.norm(c["xy"] - est_p1) >= cfg.min_needle_sep_mm]
    if not cands:
        return None

    def run_pair(cd, f1, f2):
        T, Om = advance_multi(MT, MOm, nom, [est_p1, cd["xy"]], [est_th1, cd["theta"]], [cfg.power_w * f1, cfg.power_w * f2], n_rem, gain)
        return T, evaluate(Om, rg)

    def unsafe(T, met):
        return 50.0 if (T[rg.vessel_ring].max() > cfg.vessel_T_limit or met["max_nontarget_om"] > cfg.nontarget_om_limit) else 0.0

    if placement == "random":
        pool = [c for c in cands if c["name"] in cfg.n1_alt_names] or cands
        best = pool[int(rng.integers(len(pool)))]
    else:
        t_rem, P2, done = n_rem * DT, cfg.power_w * gain * pf2, Om1 >= 1.0
        for cd in cands:                                              # coarse: residual covered, minus new collateral
            hit2 = sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], P2) * t_rem / nom.c >= cfg.coarse_dose_K
            new = hit2 & ~done
            cd["coarse"] = float((hit2 & residual).sum() / n_res - new[rg.band].mean() - 2 * new[rg.vessel_ring].mean())
        best, best_sc = None, -np.inf
        for cd in sorted(cands, key=lambda d: -d["coarse"])[:cfg.top_k_exact]:
            T, met = run_pair(cd, pf1, pf2)
            sc = objective(met) - unsafe(T, met)
            if sc > best_sc: best, best_sc = cd, sc
    pf, score = (float(pf1), float(pf2)), float("nan")
    if adapt:                                                         # settings adapted at the chosen pose
        score = -np.inf
        for f1 in cfg.power_grid:
            for f2 in cfg.power_grid:
                T, met = run_pair(best, f1, f2)
                sc = objective(met) - cfg.lam_energy * (f1 + f2) / 2 - unsafe(T, met)
                if sc > score: score, pf = sc, (float(f1), float(f2))
    v2, vm = best["xy"] - est_p1, res_c - miss_from
    cosv = float(v2 @ vm / (np.linalg.norm(v2) * np.linalg.norm(vm))) if min(np.linalg.norm(v2), np.linalg.norm(vm)) > 1e-9 else float("nan")
    return dict(xy=best["xy"].copy(), theta=best["theta"], pf=pf, id=best["id"], name=best["name"], score=float(score),
                residual_px=n_res, resid_centroid=res_c, dist_resid=float(np.linalg.norm(best["xy"] - res_c)), cos_missing=cosv)


def fuse(Tm, Om_th, Te, Oe, est_probe, rg):
    """Confidence-weighted fusion of the thermal-sensing and MWA_TEST (EM-model) estimates."""
    ep = np.atleast_2d(est_probe)                                    # one or several needles
    r = np.min([np.hypot(X - q[0], Y - q[1]) for q in ep], axis=0)  # distance to the nearest needle
    gy, gx = np.gradient(Tm, DX_MM)
    s_th = 0.6 + 0.15 * np.hypot(gx, gy)
    s_em = 0.5 + 0.06 * r + 1.5 * rg.near_vessel
    c_th, c_em = 1 / s_th ** 2, 1 / s_em ** 2
    w = c_th / (c_th + c_em)
    return w * Tm + (1 - w) * Te, w * Om_th + (1 - w) * Oe, c_th, c_em


def rollout_cost(MT, MOm, nom, rg, probe, theta, P_w, gain, cfg, e_frac, duty=1.0):
    T, Om = advance(MT, MOm, nom, probe, theta, P_w, cfg.horizon_steps, gain, duty, int(cfg.stage_s / DT))
    return _cost(T, Om, rg, cfg, e_frac), Om


def _cost(T, Om, rg, cfg, e_frac):
    d = 1 - np.exp(-Om)
    J = (cfg.w_tumour * (1 - d[rg.tumour].mean()) + cfg.w_margin * (1 - d[rg.margin_ring].mean())
         + cfg.w_healthy * d[rg.band].mean() + cfg.w_vessel * d[rg.vessel_ring].mean() + cfg.w_energy * e_frac)
    if T[rg.vessel_ring].max() > cfg.vessel_T_limit or Om[rg.nontarget].max() > cfg.nontarget_om_limit:
        J += 5.0                                                    # safety gate
    return J


# ----------------------------------------------------------------------------
# Control arms
# ----------------------------------------------------------------------------
ARMS_1 = ("fixed", "settings", "suggested_repositioning")
ARMS_2 = ("fixed", "settings", "settings_n1frozen", "suggested_repositioning_n1frozen", "suggested_repositioning",
          "n2_repositioning", "n2_random", "secondary_introduced", "secondary_introduced_adapt",
          "secondary_random", "secondary_random_adapt")
SECONDARY_SPEC = {"secondary_introduced": ("optimised", False), "secondary_introduced_adapt": ("optimised", True),
                  "secondary_random": ("random", False), "secondary_random_adapt": ("random", True)}   # (placement, settings adapted)
STAGED_ARMS = ("n2_repositioning", "n2_random") + tuple(SECONDARY_SPEC)   # needle #2 introduced during the treatment
_ARM_OFFSET = dict(fixed=0, suggested_repositioning=1, settings=2, settings_n1frozen=3,
                   suggested_repositioning_n1frozen=4, n2_repositioning=5, n2_random=6,
                   secondary_introduced=7, secondary_introduced_adapt=8, secondary_random=9, secondary_random_adapt=10)   # RNG stream offsets
CONFIG_ARMS = ("single_fixed", "fixed", "n2_repositioning", "suggested_repositioning")   # the four needle configurations (--arms configs)
COPILOT_ARMS = ("single_fixed", "fixed", "secondary_random", "secondary_introduced", "secondary_introduced_adapt")
PRESETS = dict(configs=CONFIG_ARMS, copilot=COPILOT_ARMS)                  # --arms configs | copilot
LEGACY_ARMS = dict(steer="suggested_repositioning", adaptive="suggested_repositioning",
                   steer_n1frozen="suggested_repositioning_n1frozen", n2_adaptive="n2_repositioning")


def canon_arm(x):
    """Map legacy arm names (steer, adaptive, steer_n1frozen, n2_adaptive; with 'single_' prefix / '@S' suffix) to the current names."""
    x = x.strip(); pre = "single_" if x.startswith("single_") else ""
    base, at, val = x[len(pre):].partition("@")
    return pre + LEGACY_ARMS.get(base, base) + at + val


@dataclass
class Controls:
    """What the controller is allowed to change.
    allow_shift : any needle may be translated / re-angled (unless frozen in freeze_pose)
    allow_power : power fraction may be tuned (unless frozen in freeze_power)
    allow_dwell : per-stage duty cycle may be tuned
    freeze_pose[i] / freeze_power[i] : needle i is held at its pose / planned power."""
    allow_shift: bool = True
    allow_power: bool = True
    allow_dwell: bool = False
    freeze_pose: tuple = ()
    freeze_power: tuple = ()

    def can_move(self, i):
        return self.allow_shift and not (i < len(self.freeze_pose) and self.freeze_pose[i])

    def power_frozen(self, i):
        return (not self.allow_power) or (i < len(self.freeze_power) and self.freeze_power[i])


def controls_for(mode, cfg, K):
    """Controls for a named arm (None = open loop, 'fixed')."""
    if mode == "fixed":
        return None
    dw, nf = bool(cfg.allow_dwell), (False,) * K
    if mode == "settings":
        return Controls(False, True, dw, (True,) * K, nf)
    if mode == "suggested_repositioning":
        return Controls(True, True, dw, nf, nf)
    if K < 2:
        raise ValueError(f"arm '{mode}' needs two needles")
    fp = (bool(cfg.freeze_n1_power),) + (False,) * (K - 1)
    if mode == "settings_n1frozen":
        return Controls(False, True, dw, (True,) * K, fp)
    if mode == "suggested_repositioning_n1frozen":
        return Controls(True, True, dw, (True,) + (False,) * (K - 1), fp)
    raise ValueError(f"unknown arm '{mode}'")


def choose_action(MT, MOm, est_probe, est_theta, gain, pt, cfg, energy_left_frac, ctl=None, pf_hold=1.0):
    """Single-needle receding-horizon controller.  ctl restricts what may change (see Controls).
    Stage 1 screens (shift, angle, power) at full duty; stage 2 (dwell) refines the duty cycle
    for the best candidate.  Returns ((shift, dth, pf, duty), predicted Omega) or (None, None)."""
    ctl = ctl or Controls(allow_dwell=False, freeze_pose=(False,), freeze_power=(False,))
    rg, nom = pt.rg, pt.nominal
    unc = rg.target_eval & ((1 - np.exp(-MOm)) < 0.632)             # Omega < 1 -> untreated

    def tumour_dist(p):                                              # distance to tumour at point p [mm]
        ix = int(round((p[0] - xs[0]) / DX_MM)); iy = int(round((p[1] - xs[0]) / DX_MM))
        if not (0 <= ix < N and 0 <= iy < N): return None, None
        return rg.dist_tumour[iy, ix], rg.dist_vessel[iy, ix]

    can_move = ctl.can_move(0)
    cur_d, _ = tumour_dist(est_probe)
    recovery = cur_d is None or cur_d > cfg.margin_mm                # probe landed outside the allowed zone
    allowed_d = cfg.margin_mm if cur_d is None else max(cfg.margin_mm, cur_d)   # never move farther away
    shifts = [np.zeros(2)]
    dth_align = 0.0
    if can_move and unc.sum() >= 3:
        cu = np.array([X[unc].mean(), Y[unc].mean()])
        dv = cu - est_probe; nrm = np.linalg.norm(dv)
        if nrm > 1e-6:
            dv /= nrm
            shifts += [1.5 * dv, 3.0 * dv] + ([6.0 * dv] if recovery else [])
            tgt = np.degrees(np.arctan2(dv[1], dv[0]))
            dth_align = float(np.clip(((tgt - est_theta + 90) % 180) - 90, -30, 30))
    if can_move:
        shifts += [np.array(s) for s in ([1.5, 0], [-1.5, 0], [0, 1.5], [0, -1.5])]
    levels = (float(pf_hold),) if ctl.power_frozen(0) else tuple(cfg.control_power_levels)
    dths = (0.0,) if dth_align == 0.0 else (0.0, dth_align)

    def evaluate_action(newp, dth, pf, duty, approach):
        e_frac = pf * duty * cfg.horizon_steps * DT / cfg.t_end_s
        J, Om = rollout_cost(MT, MOm, nom, rg, newp, est_theta + dth, cfg.power_w * pf, gain, cfg, e_frac, duty)
        return J + approach, Om

    best = (np.inf, None, None)
    for s in shifts:
        newp = est_probe + s
        if can_move:
            d_new, v_new = tumour_dist(newp)
            if d_new is None or v_new < 2.0 or d_new > allowed_d: continue
            approach = cfg.w_approach * d_new / 10.0 if recovery else 0.0
        else:
            approach = 0.0                                           # pose frozen: nothing to validate
        for dth in dths:
            for pf in levels:
                if pf > 0 and energy_left_frac <= 0: continue
                J, Om = evaluate_action(newp, dth, pf, 1.0, approach)
                if np.isfinite(J) and J < best[0]: best = (J, (s, dth, pf, 1.0), Om)
    if ctl.allow_dwell and best[1] is not None and not ctl.power_frozen(0) and energy_left_frac > 0:
        s, dth, _pf, _du = best[1]; newp = est_probe + s
        approach = 0.0
        if can_move:
            d_new, _v = tumour_dist(newp)
            approach = cfg.w_approach * d_new / 10.0 if recovery else 0.0
        for pf in levels:                                            # dwell refinement around the best geometry
            if pf <= 0: continue
            for duty in cfg.duty_levels:
                if duty >= 1.0: continue
                J, Om = evaluate_action(newp, dth, pf, duty, approach)
                if np.isfinite(J) and J < best[0]: best = (J, (s, dth, pf, duty), Om)
    return best[1], best[2]


def _dist_at(rg, p):
    """(distance to tumour, distance to vessel) [mm] at point p, or (None, None) off-grid."""
    ix = int(round((p[0] - xs[0]) / DX_MM)); iy = int(round((p[1] - xs[0]) / DX_MM))
    if not (0 <= ix < N and 0 <= iy < N):
        return None, None
    return rg.dist_tumour[iy, ix], rg.dist_vessel[iy, ix]


def choose_action_multi(MT, MOm, est_probes, est_thetas, gain, pt, cfg, energy_left_frac, pf_prev, duty_prev, ctl):
    """Receding-horizon control of several needles by coordinate descent: each needle in
    turn picks its best (shift, angle, power, duty) with the others held at their current
    action.  ctl.freeze_pose / freeze_power hold a needle at its pose / planned power.
    Uncovered target voxels are shared (nearest-needle ownership); needles may not approach
    each other below cfg.min_needle_sep_mm.
    Returns ((shifts, dths, pfs, duties), predicted Omega)."""
    rg, nom = pt.rg, pt.nominal
    K = len(est_probes)
    unc = rg.target_eval & ((1 - np.exp(-MOm)) < 0.632)
    owner = np.argmin([np.hypot(X - p[0], Y - p[1]) for p in est_probes], axis=0)

    def hold_pf(i):
        return float(pt.pf_plan[i]) if energy_left_frac > 0 else 0.0

    acts = []
    for i in range(K):
        if ctl.power_frozen(i):
            acts.append((np.zeros(2), 0.0, hold_pf(i), 1.0))
        else:
            acts.append((np.zeros(2), 0.0, float(pf_prev[i]) if energy_left_frac > 0 else 0.0, float(duty_prev[i])))

    def joint_cost(a_):
        pr = [est_probes[i] + a_[i][0] for i in range(K)]
        th = [est_thetas[i] + a_[i][1] for i in range(K)]
        pw = [cfg.power_w * a_[i][2] for i in range(K)]
        du = [a_[i][3] for i in range(K)]
        e_frac = sum(v[2] * v[3] for v in a_) * cfg.horizon_steps * DT / (K * cfg.t_end_s)
        T, Om = advance_multi(MT, MOm, nom, pr, th, pw, cfg.horizon_steps, gain, du, int(cfg.stage_s / DT))
        return _cost(T, Om, rg, cfg, e_frac), Om

    for _ in range(cfg.coord_sweeps):
        for i in range(K):
            movable, pow_frozen = ctl.can_move(i), ctl.power_frozen(i)
            if not movable and pow_frozen:
                continue                                             # fully frozen needle: nothing to decide
            ep = est_probes[i]
            cur_d, _v = _dist_at(rg, ep)
            recovery = cur_d is None or cur_d > cfg.margin_mm
            allowed_d = cfg.margin_mm if cur_d is None else max(cfg.margin_mm, cur_d)
            shifts, dth_align = [np.zeros(2)], 0.0
            if movable:
                mine = unc & (owner == i)
                if mine.sum() < 3:
                    mine = unc
                if mine.sum() >= 3:
                    cu = np.array([X[mine].mean(), Y[mine].mean()])
                    dv = cu - ep; nrm = np.linalg.norm(dv)
                    if nrm > 1e-6:
                        dv /= nrm
                        shifts += [1.5 * dv, 3.0 * dv] + ([6.0 * dv] if recovery else [])
                        tgt = np.degrees(np.arctan2(dv[1], dv[0]))
                        dth_align = float(np.clip(((tgt - est_thetas[i] + 90) % 180) - 90, -30, 30))
                shifts += [np.array(v) for v in ([1.5, 0], [-1.5, 0], [0, 1.5], [0, -1.5])]
            levels = (hold_pf(i),) if pow_frozen else tuple(cfg.control_power_levels)
            dths = (0.0,) if dth_align == 0.0 else (0.0, dth_align)
            others = [est_probes[j] + acts[j][0] for j in range(K) if j != i]
            sep_cur = min(np.linalg.norm(ep - q) for q in others) if others else np.inf

            def action_cost(sh, dth, pf, duty, approach):
                trial = list(acts); trial[i] = (sh, dth, pf, duty)
                J, _om = joint_cost(trial)
                return J + approach

            best_i = (np.inf, None)
            for sh in shifts:
                newp = ep + sh
                if movable:
                    d_new, v_new = _dist_at(rg, newp)
                    if d_new is None or v_new < 2.0 or d_new > allowed_d:
                        continue
                    sep_new = min(np.linalg.norm(newp - q) for q in others) if others else np.inf
                    if np.any(sh) and sep_new < cfg.min_needle_sep_mm and sep_new < sep_cur:
                        continue                                    # never move closer than the minimum separation
                    approach = cfg.w_approach * d_new / 10.0 if recovery else 0.0
                else:
                    approach = 0.0
                for dth in dths:
                    for pf in levels:
                        if pf > 0 and energy_left_frac <= 0:
                            continue
                        J = action_cost(sh, dth, pf, 1.0, approach)
                        if np.isfinite(J) and J < best_i[0]:
                            best_i = (J, (sh, dth, pf, 1.0))
            if ctl.allow_dwell and best_i[1] is not None and not pow_frozen and energy_left_frac > 0:
                sh, dth, _pf, _du = best_i[1]
                approach = 0.0
                if movable:
                    d_new, _v = _dist_at(rg, ep + sh)
                    approach = cfg.w_approach * d_new / 10.0 if recovery else 0.0
                for pf in levels:                                    # dwell refinement around the best geometry
                    if pf <= 0:
                        continue
                    for duty in cfg.duty_levels:
                        if duty >= 1.0:
                            continue
                        J = action_cost(sh, dth, pf, duty, approach)
                        if np.isfinite(J) and J < best_i[0]:
                            best_i = (J, (sh, dth, pf, duty))
            if best_i[1] is not None:
                acts[i] = best_i[1]
    _, Om_pred = joint_cost(acts)
    return ([a[0] for a in acts], [a[1] for a in acts], [a[2] for a in acts], [a[3] for a in acts]), Om_pred


def run_arm(pt: Patient, cfg: Config, mode: str, record=False):
    """Single-needle arm.  mode: fixed | settings | suggested_repositioning  ('adaptive' is an alias of 'suggested_repositioning')."""
    mode = canon_arm(mode)
    assert mode in ARMS_1, f"single-needle arms: {ARMS_1}"
    ctl = controls_for(mode, cfg, 1)
    rng = np.random.default_rng(10_000 + pt.seed + _ARM_OFFSET[mode])
    rg, plant, nom = pt.rg, pt.plant, pt.nominal
    n_stage, n_stages = int(cfg.stage_s / DT), int(cfg.t_end_s / cfg.stage_s)
    probe, theta_cmd = pt.probe_start.copy(), pt.theta_plan
    T, Om = np.full((N, N), T_B), np.zeros((N, N))
    MT, MOm, gain = T.copy(), Om.copy(), 1.0
    energy, shutdown = 0.0, False
    budget = cfg.power_w * pt.cal * cfg.t_end_s
    tmax = dict(vessel=T_B, healthy=T_B, domain=T_B)
    hist, trajectory = [], [probe.copy()]
    path_mm, ang_deg = 0.0, 0.0                                     # parameters changed: repositioned path / angle
    for k in range(n_stages):
        shift, dth, pf, duty, Om_pred = np.zeros(2), 0.0, 1.0, 1.0, None
        est_probe = probe + rng.normal(0, cfg.pos_sigma_mm, 2)
        est_theta = theta_cmd + pt.aoa_bias + rng.normal(0, cfg.theta_sigma_deg)
        if shutdown:
            pf = 0.0
        elif ctl is not None:
            act, Om_pred = choose_action(MT, MOm, est_probe, est_theta, gain, pt, cfg, (budget - energy) / budget, ctl)
            if act is not None: shift, dth, pf, duty = act
        if np.any(shift):
            probe = probe + shift + rng.normal(0, cfg.exec_sigma_mm, 2)
        path_mm += float(np.linalg.norm(shift)); ang_deg += abs(float(dth))
        theta_cmd += dth
        theta_act = theta_cmd + pt.aoa_bias
        est_probe = probe + rng.normal(0, cfg.pos_sigma_mm, 2)      # MWA_TEST sensing of the new pose
        est_theta = theta_act + rng.normal(0, cfg.theta_sigma_deg)
        P_true = cfg.power_w * pt.cal * pf
        pat = pattern(probe[0], probe[1], theta_act) / (G_VOL * SIGMA_REF)
        n_on = int(round(duty * n_stage))                           # dwell: ON for the first n_on steps of the stage
        dOm_th, Tm = np.zeros((N, N)), None
        for jj in range(n_stage):
            T, Om = step(T, Om, plant, pat, P_true if jj < n_on else 0.0)
            Tm = ndi.gaussian_filter(T + rng.normal(0, cfg.sigma_T, T.shape), 1.0)   # thermometry frame
            dOm_th += DT * arrhenius_rate(Tm)
            tmax["vessel"] = max(tmax["vessel"], T[rg.vessel_ring].max())
            tmax["healthy"] = max(tmax["healthy"], T[rg.nontarget].max())
            tmax["domain"] = max(tmax["domain"], T.max())
        energy += P_true * n_on * DT
        Om_th = MOm + dOm_th                                        # thermal-sensing damage estimate
        rec = dict(stage=k, probe=probe.copy(), power_frac=pf, duty=duty, shift=shift.copy(), energy_J=energy)
        if ctl is not None:
            Te, Oe = advance(MT, MOm, nom, est_probe, est_theta, cfg.power_w * pf, n_stage, gain, duty, n_stage)  # MWA_TEST estimate
            ann = (np.hypot(X - est_probe[0], Y - est_probe[1]) > 3) & (np.hypot(X - est_probe[0], Y - est_probe[1]) < 9) & ~rg.vessel
            dm, de = (Tm - MT)[ann].mean(), (Te - MT)[ann].mean()
            if de > 1.5:                                            # dynamic tissue calibration
                gain = float(np.clip(gain * np.clip(dm / de, .5, 2.0) ** 0.5, 0.5, 2.0))
            MT, MOm, c_th, c_em = fuse(Tm, Om_th, Te, Oe, est_probe, rg)
            dis = np.abs((1 - np.exp(-Om_th)) - (1 - np.exp(-Oe))) > 0.4
            f = 1 - np.exp(-MOm)
            rec.update(gain=gain, fused_tumour_cov=float((MOm[rg.tumour] >= 1).mean()),
                       fused_target_cov=float((MOm[rg.target_eval] >= 1).mean()),
                       disagreement_frac=float(dis[rg.target_full | (rg.dist_tumour < 12)].mean()),
                       repositioning_dir_deg=(float(np.degrees(np.arctan2(shift[1], shift[0]))) if np.any(shift) else None))
            if record:
                rec["map"] = dict(treated=MOm >= 1, untreated=rg.target_eval & (MOm < 1),
                                  predicted_future=(Om_pred >= 1) & (MOm < 1) if Om_pred is not None else None,
                                  thermal_conf=c_th, mwa_test_conf=c_em, disagreement=dis, fused_Om=MOm.copy())
        else:
            MOm = Om_th; MT = Tm
        if Om_th[rg.nontarget].max() > cfg.interlock_om and not shutdown:
            shutdown = True; rec["interlock"] = True                # hard safety interlock, all arms
        b_ = ablation_barycenter(Om); rec["bary_xy"] = None if b_ is None else b_.copy()   # true ablation barycentre (analysis only)
        hist.append(rec); trajectory.append(probe.copy())
    met = evaluate(Om, rg)
    met.update(rf_energy_J=energy, budget_J=budget, tmax_vessel=float(tmax["vessel"]),
               tmax_healthy=float(tmax["healthy"]), tmax_domain=float(tmax["domain"]),
               max_om_domain=float(Om.max()), shutdown=shutdown, bary_offset_mm=bary_offset(Om, rg),
               bary_offset_target_mm=bary_offset(Om, rg, ref="target"), shift_mm_total=path_mm, angle_change_deg_total=ang_deg)
    return dict(metrics=met, T=T, Om=Om, history=hist, trajectory=np.array(trajectory))


def run_arm_multi(pt: Patient, cfg: Config, mode: str, record=False):
    """Two-needle arm (same sensing / fusion / interlock logic as run_arm).
    mode: fixed | settings | settings_n1frozen | suggested_repositioning_n1frozen | suggested_repositioning | n2_repositioning[@seconds]
    'fixed' holds both needles at the insertion pose and at the PLANNED joint power fractions.
    'n2_repositioning' starts with needle #1 alone and introduces needle #2 at t = intro time from the
    observed (fused) treatment state; both needles are then held fixed (see module docstring)."""
    mode = canon_arm(mode)
    base, _, intro_txt = mode.partition("@")
    assert base in ARMS_2, f"two-needle arms: {ARMS_2}"
    staged = base in STAGED_ARMS
    K = 2
    ctl = None if staged else controls_for(base, cfg, K)
    intro_s = float(intro_txt) if intro_txt else (cfg.secondary_intro_s if base in SECONDARY_SPEC else cfg.n2_intro_s)
    k_intro = int(round(intro_s / cfg.stage_s))
    rng = np.random.default_rng(30_000 + pt.seed + _ARM_OFFSET[base] + (int(round(intro_s)) if staged else 0))
    rg, plant, nom = pt.rg, pt.plant, pt.nominal
    n_stage, n_stages = int(cfg.stage_s / DT), int(cfg.t_end_s / cfg.stage_s)
    active = [True, not staged]                                     # needle #2 absent until introduced
    probes = [pt.probe_start.copy(), pt.probe_start2.copy() if not staged else np.full(2, np.nan)]
    theta_cmd = [pt.theta_plan, pt.theta_plan2 if not staged else np.nan]
    bias, cals = [pt.aoa_bias, pt.aoa_bias2], [pt.cal, pt.cal2]
    pf_prev, duty_prev = list(pt.pf_plan), [1.0] * K
    pf_stage, n2_plan, n2_skipped = [1.0, 0.0], None, False         # staged arm: power fractions currently in force
    T, Om = np.full((N, N), T_B), np.zeros((N, N))
    MT, MOm, gain = T.copy(), Om.copy(), 1.0
    energy, shutdown = 0.0, False
    budget = cfg.power_w * sum(cals) * cfg.t_end_s
    tmax = dict(vessel=T_B, healthy=T_B, domain=T_B)
    hist, traj = [], [[p.copy()] for p in probes]
    path_mm, ang_deg = 0.0, 0.0
    for k in range(n_stages):
        shifts, dths, duties, Om_pred = [np.zeros(2) for _ in range(K)], [0.0] * K, [1.0] * K, None
        pfs = list(pf_stage) if staged else list(pt.pf_plan)
        est_probes, est_thetas = [None] * K, [None] * K
        for i in range(K):
            if active[i]: est_probes[i] = probes[i] + rng.normal(0, cfg.pos_sigma_mm, 2)
        for i in range(K):
            if active[i]: est_thetas[i] = theta_cmd[i] + bias[i] + rng.normal(0, cfg.theta_sigma_deg)
        if staged and not active[1] and k == k_intro and not shutdown:
            n_rem = (n_stages - k) * n_stage
            if base in SECONDARY_SPEC:                               # co-pilot: N1 stays, N2 suggested from the residual of N1 alone
                plc, adp = SECONDARY_SPEC[base]
                n2_plan = plan_secondary(pt, cfg, MT, MOm, gain, est_probes[0], est_thetas[0], n_rem, plc, adp,
                                         rng=np.random.default_rng(50_000 + pt.seed) if plc == "random" else None)
                n2_skipped = n2_plan is None                         # empty residual: a second needle is not needed
            else:                                                    # earlier variants: joint search from the observed state
                n2_plan = plan_n2_online(pt, cfg, MT, MOm, gain, est_probes[0], est_thetas[0], n_rem,
                                         rng=np.random.default_rng(50_000 + pt.seed) if base == "n2_random" else None)
            if n2_plan is not None:
                n2_plan["stage"] = k
                probes[1] = n2_plan["xy"] + cfg.err_scale * pt.err_vec2      # single insertion, with its own placement error
                theta_cmd[1] = n2_plan["theta"]
                active[1] = True
                pf_stage = list(n2_plan["pf"]); pfs = list(pf_stage)
                est_probes[1] = probes[1] + rng.normal(0, cfg.pos_sigma_mm, 2)
                est_thetas[1] = theta_cmd[1] + bias[1] + rng.normal(0, cfg.theta_sigma_deg)
        if shutdown:
            pfs = [0.0] * K
        elif ctl is not None:
            (shifts, dths, pfs, duties), Om_pred = choose_action_multi(
                MT, MOm, est_probes, est_thetas, gain, pt, cfg, (budget - energy) / budget, pf_prev, duty_prev, ctl)
            pf_prev, duty_prev = list(pfs), list(duties)
        for i in range(K):
            if np.any(shifts[i]):
                probes[i] = probes[i] + shifts[i] + rng.normal(0, cfg.exec_sigma_mm, 2)
        path_mm += sum(float(np.linalg.norm(v)) for v in shifts); ang_deg += sum(abs(float(v)) for v in dths)
        theta_cmd = [theta_cmd[i] + dths[i] for i in range(K)]
        theta_act = [theta_cmd[i] + bias[i] for i in range(K)]
        est_probes = [probes[i] + rng.normal(0, cfg.pos_sigma_mm, 2) if active[i] else None for i in range(K)]   # sensing of the new poses
        est_thetas = [theta_act[i] + rng.normal(0, cfg.theta_sigma_deg) if active[i] else None for i in range(K)]
        P_true = [cfg.power_w * cals[i] * pfs[i] if active[i] else 0.0 for i in range(K)]
        pats = stage_patterns(probes, theta_act, P_true, duties, n_stage)   # dwell: ON then OFF within the stage
        n_on = [int(round(d * n_stage)) for d in duties]
        dOm_th, Tm = np.zeros((N, N)), None
        for jj in range(n_stage):
            T, Om = step(T, Om, plant, pats[jj], 1.0)
            Tm = ndi.gaussian_filter(T + rng.normal(0, cfg.sigma_T, T.shape), 1.0)
            dOm_th += DT * arrhenius_rate(Tm)
            tmax["vessel"] = max(tmax["vessel"], T[rg.vessel_ring].max())
            tmax["healthy"] = max(tmax["healthy"], T[rg.nontarget].max())
            tmax["domain"] = max(tmax["domain"], T.max())
        energy += sum(P_true[i] * n_on[i] * DT for i in range(K))
        Om_th = MOm + dOm_th
        rec = dict(stage=k, probes=[p.copy() for p in probes], power_fracs=list(pfs), duties=list(duties),
                   shifts=[s_.copy() for s_ in shifts], energy_J=energy, active=list(active))
        if ctl is not None or staged:                                # fused treatment-state estimate
            idx = [i for i in range(K) if active[i]]
            ep, eth = [est_probes[i] for i in idx], [est_thetas[i] for i in idx]
            Te, Oe = advance_multi(MT, MOm, nom, ep, eth, [cfg.power_w * pfs[i] for i in idx], n_stage, gain,
                                   [duties[i] for i in idx], n_stage)
            dmin = np.min([np.hypot(X - q[0], Y - q[1]) for q in ep], axis=0)
            ann = (dmin > 3) & (dmin < 9) & ~rg.vessel
            dm, de = (Tm - MT)[ann].mean(), (Te - MT)[ann].mean()
            if de > 1.5:
                gain = float(np.clip(gain * np.clip(dm / de, .5, 2.0) ** 0.5, 0.5, 2.0))
            MT, MOm, c_th, c_em = fuse(Tm, Om_th, Te, Oe, ep, rg)
            dis = np.abs((1 - np.exp(-Om_th)) - (1 - np.exp(-Oe))) > 0.4
            rec.update(gain=gain, fused_tumour_cov=float((MOm[rg.tumour] >= 1).mean()),
                       fused_target_cov=float((MOm[rg.target_eval] >= 1).mean()),
                       disagreement_frac=float(dis[rg.target_full | (rg.dist_tumour < 12)].mean()))
            if record:
                rec["map"] = dict(treated=MOm >= 1, untreated=rg.target_eval & (MOm < 1),
                                  predicted_future=(Om_pred >= 1) & (MOm < 1) if Om_pred is not None else None,
                                  thermal_conf=c_th, mwa_test_conf=c_em, disagreement=dis, fused_Om=MOm.copy())
        else:
            MOm = Om_th; MT = Tm
        if Om_th[rg.nontarget].max() > cfg.interlock_om and not shutdown:
            shutdown = True; rec["interlock"] = True
        b_ = ablation_barycenter(Om); rec["bary_xy"] = None if b_ is None else b_.copy()
        hist.append(rec)
        for i in range(K):
            traj[i].append(probes[i].copy())
    met = evaluate(Om, rg)
    met.update(rf_energy_J=energy, budget_J=budget, tmax_vessel=float(tmax["vessel"]),
               tmax_healthy=float(tmax["healthy"]), tmax_domain=float(tmax["domain"]),
               max_om_domain=float(Om.max()), shutdown=shutdown, bary_offset_mm=bary_offset(Om, rg),
               bary_offset_target_mm=bary_offset(Om, rg, ref="target"), shift_mm_total=path_mm, angle_change_deg_total=ang_deg)
    if staged:
        met["n2_intro_s"] = float(n2_plan["stage"] * cfg.stage_s) if n2_plan is not None else float("nan")
        met["insertions_after_start"] = 1.0 if n2_plan is not None else 0.0
        met["n2_skipped"] = bool(n2_skipped)
        for key, src in (("n2_dist_residual_mm", "dist_resid"), ("n2_cos_missing_side", "cos_missing"), ("residual_px_at_intro", "residual_px")):
            met[key] = float(n2_plan[src]) if (n2_plan is not None and src in n2_plan) else float("nan")
    trajs = [np.array(t) for t in traj]
    out = dict(metrics=met, T=T, Om=Om, history=hist, trajectory=trajs[0], trajectories=trajs)
    if n2_plan is not None:
        out["n2_plan"] = n2_plan
    return out


def valid_arms(needles):
    return list(ARMS_1) if needles == 1 else list(ARMS_2) + ["single_" + a for a in ARMS_1]


def run_named_arm(pt, cfg, arm, needles, record=False):
    if arm.startswith("single_"):                                   # needle #1 alone, same patient
        return run_arm(pt, cfg, arm[len("single_"):], record)
    return (run_arm if needles == 1 else run_arm_multi)(pt, cfg, arm, record)


def run_trial_arms(seed, cfg=None, arms=("fixed", "suggested_repositioning"), needles=1, record=False):
    """Plan (needle #1, and needle #2 + joint powers if needles == 2), then run every named arm
    on the SAME patient.  Returns dict(pt, ranking, ranking2, morph, results={arm: result})."""
    cfg = cfg or Config(); init_norm(cfg)
    pt = make_patient(seed, cfg)
    ranking, morph = plan_probe(pt, cfg)
    ranking2 = plan_two_probes(pt, cfg)[0] if needles == 2 else None
    results = {a: run_named_arm(pt, cfg, a, needles, record) for a in arms}
    return dict(pt=pt, ranking=ranking, ranking2=ranking2, morph=morph, results=results)


def run_trial(seed, cfg=None, record=False):
    """Legacy single-needle helper: fixed vs suggested_repositioning ('adaptive')."""
    o = run_trial_arms(seed, cfg, ("fixed", "suggested_repositioning"), 1, record)
    return o["pt"], o["ranking"], o["morph"], o["results"]["fixed"], o["results"]["suggested_repositioning"]


# ----------------------------------------------------------------------------
# Monte Carlo + statistics
# ----------------------------------------------------------------------------
# Barycentre offset is still computed (metrics['bary_offset_mm']) but is NOT a reported endpoint.
BARY_ENDPOINT = ("bary_offset_mm", "Barycentre offset to tumour centroid (mm)")      # opt-in (--report-bary / --arms configs)
BARY_TARGET_ENDPOINT = ("bary_offset_target_mm", "Barycentre offset to ideal centre (mm)")   # ideal = centre of the desired ablation
EFFICIENCY_ENDPOINT = ("target_cov_per_kJ", "Target coverage per kJ")   # opt-in (--report-efficiency / --arms configs)
ENDPOINTS = [("tumour_cov", "Tumour coverage"), ("target_cov", "Target (margin) coverage"), ("dice", "Target Dice"),
             ("healthy_dmg", "Mean healthy damage"), ("vessel_dmg", "Mean vessel damage"),
             ("max_nontarget_om", "Max non-target Arrhenius dose"), ("rf_energy_J", "RF energy (J)")]


def _mc_worker(args):
    seed, cfg, needles, arms = args
    o = run_trial_arms(seed, cfg, arms, needles)
    pt = o["pt"]; rg = pt.rg
    tc, ideal = np.array([X[rg.tumour].mean(), Y[rg.tumour].mean()]), ideal_centre(rg)
    mets = {}
    for a in arms:
        m = dict(o["results"][a]["metrics"])
        m["target_cov_per_kJ"] = m["target_cov"] / max(m["rf_energy_J"] / 1000.0, 1e-9)   # efficiency: coverage per kJ delivered
        mets[a] = m
    info = dict(min_tumour_vessel_mm=float(rg.dist_vessel[rg.tumour].min()), tumour_area_px=int(rg.tumour.sum()),
                tumour_area_mm2=float(rg.tumour.sum() * DX_MM ** 2), target_full_px=int(rg.target_full.sum()),
                target_eval_px=int(rg.target_eval.sum()), target_shift_mm=pt.target_shift_mm,
                n1_name=pt.n1_name, n1_rel_xy=[float(v) for v in (pt.xy_plan - tc)], n1_bary_pred_mm=float(pt.n1_bary_pred))
    if needles == 2:
        info.update(n2_name=pt.n2_name, n2_rel_xy=[float(v) for v in (pt.xy_plan2 - tc)], n2_pf=[float(v) for v in pt.pf_plan])
        if pt.n1_bary_xy is not None:                                # does the offline needle-#2 plan point to the missing side?
            d1, d2 = ideal - pt.n1_bary_xy, pt.xy_plan2 - pt.xy_plan
            if np.linalg.norm(d1) > 1e-6 and np.linalg.norm(d2) > 1e-6:
                info["n2_dir_cos"] = float(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2)))
    online = {}
    for a in arms:
        q = o["results"][a].get("n2_plan")
        if q is not None:
            online[a] = dict(name=q["name"], rel_xy=[float(v) for v in (q["xy"] - tc)], pf=[float(v) for v in q["pf"]],
                             intro_s=float(q["stage"] * cfg.stage_s))
            online[a].update({kk: float(q[kk]) for kk in ("dist_resid", "cos_missing", "residual_px") if kk in q})
    info["n2_online"] = online
    return seed, mets, info


def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(1.0, run)
    return adj


def paired_table(A, B):
    """Matched-pair statistics for B - A (lists of metric dicts, same patients) over ENDPOINTS."""
    rows = []
    for key, label in ENDPOINTS:
        f = np.array([m[key] for m in A]); a = np.array([m[key] for m in B]); d = a - f
        t, pt_ = stats.ttest_rel(a, f)
        try: pw = stats.wilcoxon(a, f).pvalue
        except ValueError: pw = 1.0
        se = d.std(ddof=1) / np.sqrt(len(d)); h = stats.t.ppf(.975, len(d) - 1) * se
        rows.append(dict(endpoint=label, mean_a=f.mean(), sd_a=f.std(ddof=1), mean_b=a.mean(),
                         sd_b=a.std(ddof=1), diff=d.mean(), ci_lo=d.mean() - h, ci_hi=d.mean() + h,
                         p_t=pt_, p_wilcoxon=pw, cohens_dz=d.mean() / (d.std(ddof=1) + 1e-12)))
    for r, pa in zip(rows, holm([r["p_t"] for r in rows])): r["p_holm"] = pa
    return rows


def monte_carlo(n=40, jobs=1, cfg=None, seed0=1, needles=1, arms=None):
    """Run every arm on n matched patients.  Returns res = [(seed, {arm: metrics}), ...]."""
    cfg = cfg or Config()
    arms = tuple(arms or default_arms(needles))
    tasks = [(s, cfg, needles, arms) for s in range(seed0, seed0 + n)]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex: res = list(ex.map(_mc_worker, tasks))
    else:
        res = [_mc_worker(t) for t in tasks]
    return res


def default_arms(needles):
    return ("fixed", "settings", "suggested_repositioning") if needles == 1 else ("fixed", "settings_n1frozen", "suggested_repositioning_n1frozen", "suggested_repositioning")


def compare_arms(res, A, B):
    """Matched-pair table for arm B minus arm A."""
    return paired_table([r[1][A] for r in res], [r[1][B] for r in res])


NI_ENDPOINTS = (("tumour_cov", "Tumour coverage"), ("target_cov", "Target (margin) coverage"), ("dice", "Target Dice"))


def noninferiority(res, A, B, margin):
    """One-sided paired non-inferiority of arm A versus arm B (higher = better endpoints).
    H0: mean(A - B) <= -margin.  A is declared non-inferior when the one-sided 95 % lower bound of
    mean(A - B) lies above -margin (equivalently p < 0.05).  The margin must be pre-specified;
    no multiplicity correction is applied across the three co-primary endpoints."""
    rows = []
    for key, label in NI_ENDPOINTS:
        d = np.array([r[1][A][key] - r[1][B][key] for r in res]); n = len(d)
        se = d.std(ddof=1) / np.sqrt(n) + 1e-12
        lo = d.mean() - stats.t.ppf(0.95, n - 1) * se
        p = float(1 - stats.t.cdf((d.mean() + margin) / se, n - 1))
        rows.append(dict(endpoint=label, mean_diff=float(d.mean()), lower95_one_sided=float(lo), margin=margin,
                         p_noninferiority=p, noninferior=bool(lo > -margin)))
    return rows


def print_noninferiority(rows, A, B, n):
    print(f"\nNon-inferiority of {A} vs {B} (n = {n}; margin = {rows[0]['margin']:g}; H0: mean({A} - {B}) <= -margin)")
    print(f"{'Endpoint':32s}{'mean diff':>12s}{'1-sided 95% LB':>18s}{'p':>10s}{'non-inferior':>15s}")
    for r in rows:
        print(f"{r['endpoint']:32s}{r['mean_diff']:+12.3f}{r['lower95_one_sided']:+18.3f}{r['p_noninferiority']:10.3f}{str(r['noninferior']):>15s}")


def print_table(rows, n, names=("A", "B"), title=None):
    A, B = names
    W = max(22, len(A) + 2, len(B) + 2)
    print(f"\n{title or 'Monte Carlo matched-pair results'} (n = {n}; diff = {B} - {A})")
    print(f"{'Endpoint':40s}{A:>{W}s}{B:>{W}s}{'Diff [95% CI]':>28s}{'p(t)':>10s}{'dz':>7s}{'Holm p':>10s}")
    for r in rows:
        ca, cb = f"{r['mean_a']:.3f}({r['sd_a']:.3f})", f"{r['mean_b']:.3f}({r['sd_b']:.3f})"
        print(f"{r['endpoint']:40s}{ca:>{W}s}{cb:>{W}s}{r['diff']:+9.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]{r['p_t']:10.2e}{r['cohens_dz']:7.2f}{r['p_holm']:10.2e}")


def _w(arms, minimum=20):
    return max(minimum, max(len(a) for a in arms) + 2)


def print_arm_means(res, arms):
    W = _w(arms)
    print(f"\nArm means (sd) over n = {len(res)} matched patients")
    print(f"{'Endpoint':40s}" + "".join(f"{a:>{W}s}" for a in arms))
    for key, label in ENDPOINTS:
        cells = []
        for a in arms:
            v = np.array([r[1][a][key] for r in res], float)
            cells.append(f"{v.mean():.3f}({(v.std(ddof=1) if len(v) > 1 else 0):.3f})")
        print(f"{label:40s}" + "".join(f"{c:>{W}s}" for c in cells))
    for thr in (0.5, 0.95):                                          # reliability: failure rates
        print(f"{'Tumour cov < ' + str(thr) + ' (fraction)':40s}" +
              "".join(f"{np.mean([r[1][a]['tumour_cov'] < thr for r in res]):>{W}.2f}" for a in arms))
    print(f"{'Interlock shutdown (fraction)':40s}" + "".join(f"{np.mean([float(r[1][a]['shutdown']) for r in res]):>{W}.2f}" for a in arms))


REACH_COSTS = [("rf_energy_J", "median RF energy (kJ)", 1e-3), ("healthy_dmg", "median healthy damage", 1.0),
               ("vessel_dmg", "median vessel damage", 1.0), ("max_nontarget_om", "median max non-target dose", 1.0),
               ("tmax_vessel", "median vessel Tmax (degC)", 1.0)]


def print_reach(res, arms, targets):
    """[A] For each margin-coverage objective: fraction of patients reaching it per arm and the median cost
    (energy, healthy damage, vessel damage / temperature, non-target dose) among those who do."""
    W = _w(arms); out = {}
    print("\n[A] Margin-coverage objectives: who reaches them, and at what cost")
    print("    (medians are taken among the patients reaching the objective in that arm - the case mix differs between arms)")
    for thr in targets:
        reached = {a: np.array([r[1][a]["target_cov"] >= thr for r in res]) for a in arms}
        print(f"\n  Objective: margin (target) coverage >= {thr:.0%}")
        print(f"  {'':34s}" + "".join(f"{a:>{W}s}" for a in arms))
        print(f"  {'patients reaching it (fraction)':34s}" + "".join(f"{reached[a].mean():>{W}.2f}" for a in arms))
        out[f"{thr:.2f}"] = {a: dict(fraction=float(reached[a].mean())) for a in arms}
        for key, lab, sc in REACH_COSTS:
            cells = []
            for a in arms:
                v = np.array([r[1][a][key] for r in res], float)[reached[a]]
                cells.append(f"{np.median(v) * sc:.3f}" if v.size else "-")
                if v.size: out[f"{thr:.2f}"][a]["median_" + key] = float(np.median(v) * sc)
            print(f"  {lab:34s}" + "".join(f"{c:>{W}s}" for c in cells))
    return out


def print_parameter_changes(res, arms):
    """Which parameters actually change in each arm (what the clinician would have to do differently)."""
    W = _w(arms)
    print("\n[A'] Parameters changed (means over patients)")
    print(f"  {'':44s}" + "".join(f"{a:>{W}s}" for a in arms))
    def row(label, fn):
        cells = []
        for a in arms:
            try: v = np.array([fn(r[1][a]) for r in res], float); cells.append(f"{np.nanmean(v):.2f}")
            except (KeyError, TypeError, ZeroDivisionError): cells.append("-")
        print(f"  {label:44s}" + "".join(f"{c:>{W}s}" for c in cells))
    row("effective power (RF energy / full-power budget)", lambda m: m["rf_energy_J"] / m["budget_J"])
    row("needle repositioning path (mm)", lambda m: m["shift_mm_total"])
    row("total angle change (deg)", lambda m: m["angle_change_deg_total"])
    row("needle #2 introduced at (s)", lambda m: m["n2_intro_s"])
    row("needle insertions after the start", lambda m: m["insertions_after_start"])
    row("N2 distance to the residual centroid (mm)", lambda m: m["n2_dist_residual_mm"])
    row("cos(N2 direction, missing side of N1)", lambda m: m["n2_cos_missing_side"])


def cost_of_gain(res, arms, base, n_boot=2000, seed=0):
    """[B] Cost of the gain versus the baseline arm: margin-coverage gain (percentage points) per extra kJ and
    per extra percentage point of healthy damage, with bootstrap 95 % CI (patients resampled)."""
    rng = np.random.default_rng(seed); n = len(res); rows = []
    A = lambda arm, key: np.array([r[1][arm][key] for r in res], float)
    idx = rng.integers(n, size=(n_boot, n))

    def ratio(num, den):
        pt_ = num.mean() / den.mean() if den.mean() > 1e-12 else np.nan        # only defined when the cost increases
        nm, dm = num[idx].mean(1), den[idx].mean(1)
        if (dm > 0).mean() >= 0.975:
            r = nm / dm; return pt_, float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))
        return pt_, np.nan, np.nan                                   # cost change not clearly positive: ratio unstable
    for arm in arms:
        if arm == base: continue
        dcov = 100 * (A(arm, "target_cov") - A(base, "target_cov"))
        dkj = (A(arm, "rf_energy_J") - A(base, "rf_energy_J")) / 1000
        dh = 100 * (A(arm, "healthy_dmg") - A(base, "healthy_dmg"))
        dnt = A(arm, "max_nontarget_om") - A(base, "max_nontarget_om")
        dvt = A(arm, "tmax_vessel") - A(base, "tmax_vessel")
        rk, rh = ratio(dcov, dkj), ratio(dcov, dh)
        if dcov.mean() > 0 and dkj.mean() <= 0: verdict = "gain at no extra energy"
        elif dcov.mean() <= 0 and dkj.mean() > 0: verdict = "more energy, no gain"
        elif dcov.mean() <= 0 and dkj.mean() <= 0: verdict = "less energy, less coverage"
        else: verdict = ""
        rows.append(dict(arm=arm, base=base, d_cov_pts=float(dcov.mean()), d_energy_kJ=float(dkj.mean()), d_healthy_pts=float(dh.mean()),
                         d_max_nontarget=float(dnt.mean()), d_vessel_Tmax=float(dvt.mean()),
                         cov_pts_per_kJ=float(rk[0]), cov_pts_per_kJ_ci=[rk[1], rk[2]],
                         cov_pts_per_healthy_pt=float(rh[0]), cov_pts_per_healthy_pt_ci=[rh[1], rh[2]], verdict=verdict))
    return rows


def print_cost_of_gain(rows, base):
    print(f"\n[B] Cost of the gain versus '{base}' (margin coverage in percentage points; ratios use the means over patients)")
    W = max(len(r["arm"]) for r in rows) + 2 if rows else 10
    print(f"  {'arm':{W}s}{'d_cov(pts)':>11s}{'d_E(kJ)':>9s}{'cov/kJ':>9s}{'[95% CI]':>18s}{'d_healthy(pts)':>16s}{'cov/healthy':>12s}{'d_nontarget':>13s}{'d_Tves(C)':>10s}  note")
    f = lambda v: "   n.d." if not np.isfinite(v) else f"{v:6.2f}"
    for r in rows:
        ci = "[n.d.]" if not np.isfinite(r["cov_pts_per_kJ_ci"][0]) else f"[{r['cov_pts_per_kJ_ci'][0]:.1f},{r['cov_pts_per_kJ_ci'][1]:.1f}]"
        print(f"  {r['arm']:{W}s}{r['d_cov_pts']:+11.1f}{r['d_energy_kJ']:+9.2f}{f(r['cov_pts_per_kJ']):>9s}{ci:>18s}"
              f"{r['d_healthy_pts']:+16.1f}{f(r['cov_pts_per_healthy_pt']):>12s}{r['d_max_nontarget']:+13.1f}{r['d_vessel_Tmax']:+10.1f}  {r['verdict']}")
    print("  (n.d. = not defined: the cost change is not clearly positive, so the ratio is unstable)")


def print_placement_analysis(res, arms, lam_bary, n1_placement):
    """Is the benefit of a second needle trivial?  Shows what drives needle #2 and whether the barycentre
    systematically moves to the centre."""
    from collections import Counter
    info = [r[2] for r in res if r[2]]
    print("\n[C] Placement analysis - is 'put the 2nd needle in the under-treated zone' trivial in this model?")
    print(f"  needle #1 placement mode: {n1_placement}   |   barycentre penalty in the needle-#2 planner: lam_bary = {lam_bary:g}"
          + ("  -> unknown (no run_meta.json found next to the trials file)" if lam_bary != lam_bary else
             ("  -> placement of needle #2 is NOT driven by a barycentre penalty (objective-driven)" if lam_bary == 0 else
              "  -> placement of needle #2 IS partly driven by the barycentre penalty: an imposed constraint, not an emergent result")))
    print("  Structural drivers that pull needle #2 towards the centre regardless of lam_bary: (i) candidate positions are anchored on the tumour")
    print("  centroid (CENTRAL .. OUTSIDE_2), (ii) the objective rewards tumour / margin coverage, (iii) the repositioning controller moves")
    print("  towards the centroid of untreated target voxels.  The 'n2_random' arm (if run) is the null control for the value of WHERE.")
    if info and "n1_name" in info[0]:
        c1 = Counter(i["n1_name"] for i in info)
        print("  needle #1 placements drawn:", ", ".join(f"{k} x{v}" for k, v in c1.most_common()))
        bp = np.array([i["n1_bary_pred_mm"] for i in info if i.get("n1_bary_pred_mm") == i.get("n1_bary_pred_mm")])
        if bp.size: print(f"  needle-#1-only ablation: predicted barycentre offset from the ideal centre = {bp.mean():.1f} mm (range {bp.min():.1f}-{bp.max():.1f})")
        ts = np.array([i["target_shift_mm"] for i in info]);
        print(f"  asymmetry of the objective (tumour centroid -> target centroid): mean {ts.mean():.1f} mm (range {ts.min():.1f}-{ts.max():.1f})")
    i2 = [i for i in info if "n2_name" in i]
    if i2:
        c2 = Counter(i["n2_name"] for i in i2)
        d = np.array([np.hypot(*i["n2_rel_xy"]) for i in i2]); cs = np.array([i["n2_dir_cos"] for i in i2 if "n2_dir_cos" in i])
        print("  offline needle-#2 plan:", ", ".join(f"{k} x{v}" for k, v in c2.most_common()),
              f"| distance to tumour centroid {d.mean():.1f} mm")
        if cs.size: print(f"  direction of needle #2 relative to the missing side of the needle-#1 ablation: mean cos = {cs.mean():+.2f}; points to the missing side in {np.mean(cs > 0):.0%} of cases")
    for a in arms:
        if a in SECONDARY_SPEC and "n2_skipped" in res[0][1][a]:
            print(f"  {a}: needle #2 judged unnecessary (empty residual after needle #1) in {np.mean([bool(r[1][a]['n2_skipped']) for r in res]):.0%} of cases")
        on = [i["n2_online"][a] for i in info if a in i.get("n2_online", {})]
        if on:
            print(f"  {a}: needle #2 placed online at", ", ".join(f"{k} x{v}" for k, v in Counter(q["name"] for q in on).most_common()),
                  f"| mean distance to tumour centroid {np.mean([np.hypot(*q['rel_xy']) for q in on]):.1f} mm")
            dr = [q["dist_resid"] for q in on if "dist_resid" in q]
            cs = np.array([q["cos_missing"] for q in on if q.get("cos_missing") == q.get("cos_missing") and "cos_missing" in q])
            if dr and cs.size:
                print(f"      distance of N2 to the centroid of the residual (untreated target): {np.mean(dr):.1f} mm | "
                      f"cos(direction of N2, missing side of N1): mean {cs.mean():+.2f}, positive in {np.mean(cs > 0):.0%}")
    ref = "single_fixed" if "single_fixed" in arms else arms[0]
    print(f"  barycentre of the final ablation versus the reference arm '{ref}' (positive drop = moves towards the target):")
    for key, lab in (("bary_offset_mm", "offset to tumour centroid"), ("bary_offset_target_mm", "offset to ideal centre")):
        if key not in res[0][1][ref]: continue
        r0 = np.array([r[1][ref][key] for r in res], float)
        for a in arms:
            if a == ref: continue
            v = np.array([r[1][a][key] for r in res], float); drop = r0 - v
            print(f"    {a:34s} {lab:26s}: {r0.mean():5.2f} -> {v.mean():5.2f} mm | drop in {np.mean(drop > 0):.0%} of cases (mean {drop.mean():+.2f} mm)")


STRATA = dict(vessel=("min_tumour_vessel_mm", "tumour-vessel distance (mm)"),
              n1_bary=("n1_bary_pred_mm", "needle-1-only barycentre offset (mm)"),
              asymmetry=("target_shift_mm", "objective asymmetry, tumour->target centroid (mm)"))


def print_stratified(res, arms, pairs, by="vessel"):
    """Arm means and paired differences in two strata (median split of a patient-level covariate)."""
    key, label = STRATA[by]
    vals = np.array([r[2].get(key, np.nan) for r in res], float)
    if not np.isfinite(vals).any():
        print(f"\nStratification by {label}: covariate not available in these data"); return
    med = float(np.nanmedian(vals))
    keys = [("target_cov", "Target coverage"), ("healthy_dmg", "Healthy damage"), ("vessel_dmg", "Vessel damage"),
            ("max_nontarget_om", "Max non-target dose")]
    W = _w(arms)
    for name, mask in ((f"LOW  {label} <= {med:.2f}", vals <= med), (f"HIGH {label} > {med:.2f}", vals > med)):
        sub = [r for r, m in zip(res, mask) if m]
        print(f"\nStratum: {name}, n = {len(sub)}")
        if len(sub) < 3:
            print("  too few patients for statistics"); continue
        print(f"{'':34s}" + "".join(f"{a:>{W}s}" for a in arms))
        for k_, lab in keys:
            cells = [f"{np.mean([r[1][a][k_] for r in sub]):.3f}({np.std([r[1][a][k_] for r in sub], ddof=1):.3f})" for a in arms]
            print(f"{lab:34s}" + "".join(f"{c:>{W}s}" for c in cells))
        for A_, B_ in pairs:
            d = np.array([r[1][B_]["target_cov"] - r[1][A_]["target_cov"] for r in sub])
            pv = stats.ttest_rel([r[1][B_]["target_cov"] for r in sub], [r[1][A_]["target_cov"] for r in sub]).pvalue
            print(f"  target coverage, {B_} - {A_}: {d.mean():+.3f} (paired t p = {pv:.3g})")


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
COV_COLOURS = ["#f2f2f2", "#b2abd2", "#fdb863", "#a6dba0", "#d7191c", "#1b7837"]
COV_LABELS = ["outside the target", "collateral ablation (healthy tissue)", "margin missed", "margin covered", "tumour missed", "tumour covered"]
NEEDLE_COLOURS = ["#111111", "#e6007e"]                               # needle #1 black, needle #2 magenta


def coverage_image(rg, Om):
    """Categorical coverage map: 0 outside | 1 collateral | 2 margin missed | 3 margin covered | 4 tumour missed | 5 tumour covered."""
    abl = Om >= 1.0
    img = np.zeros((N, N), int)
    img[abl & ~rg.target_full & ~rg.vessel_ring] = 1
    marg = rg.target_eval & ~rg.tumour
    img[marg & ~abl] = 2; img[marg & abl] = 3
    img[rg.tumour & ~abl] = 4; img[rg.tumour & abl] = 5
    return img


def make_plots(pt, ranking, arms, outdir, ranking2=None, show_bary=False, stage_s=10.0):
    """arms: {arm_name: result}.  Damage maps show REACHED vs MISSED coverage (tumour / margin) in the background,
    the needle paths as thick lines (insertion = filled circle, final pose = diamond) and, on every panel, the
    coverage gain and RF-energy cost relative to the first arm.  Barycentre markers only with show_bary."""
    import textwrap
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    os.makedirs(outdir, exist_ok=True)
    rg = pt.rg; ext = [xs[0], xs[-1], xs[0], xs[-1]]
    cmap = ListedColormap(COV_COLOURS); ideal = ideal_centre(rg)
    names = list(arms); ref = names[0]
    halo = lambda w=2.5: [pe.withStroke(linewidth=w, foreground="white")]

    def outlines(ax, Om=None):
        ax.contour(X, Y, rg.vessel, [.5], colors="#08519c", linewidths=1.8)
        ax.contour(X, Y, rg.target_full, [.5], colors="#444444", linestyles="--", linewidths=1.0)
        if Om is not None: ax.contour(X, Y, Om >= 1, [.5], colors="k", linewidths=1.4)
        ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.set_aspect("equal")

    def needles(ax, trs, labels=True):
        for j, tr in enumerate(trs):
            tr = np.asarray(tr, float); tr = tr[np.isfinite(tr[:, 0])]
            if not len(tr): continue
            col = NEEDLE_COLOURS[j]
            ax.plot(tr[:, 0], tr[:, 1], "-", color=col, lw=3.5, solid_capstyle="round", path_effects=halo(6.5), zorder=5)
            ax.plot(*tr[0], "o", ms=10, mfc=col, mec="white", mew=2, zorder=6)                       # insertion
            if len(tr) > 1 and np.linalg.norm(tr[-1] - tr[0]) > 0.3:
                ax.plot(*tr[-1], "D", ms=7, mfc="white", mec=col, mew=2, zorder=6)                  # final pose
            if labels:
                ax.annotate(f"N{j + 1}", tr[0], textcoords="offset points", xytext=(7, 7), fontsize=8, fontweight="bold",
                            color=col, path_effects=halo(), zorder=7)

    handles = [Patch(fc=c, ec="0.5", label=l) for c, l in zip(COV_COLOURS, COV_LABELS)] + [
        Line2D([], [], color="k", lw=3.5, label="needle path"), Line2D([], [], marker="o", color="k", ls="", mec="white", ms=9, label="insertion"),
        Line2D([], [], marker="D", color="k", mfc="white", ls="", ms=7, label="final pose"),
        Line2D([], [], color="#08519c", lw=1.8, label="vessel"), Line2D([], [], color="#444444", ls="--", label="margin limit"),
        Line2D([], [], color="k", lw=1.4, label="ablation boundary (Omega >= 1)")]

    fig, ax = plt.subplots(1, len(names), figsize=(4.6 * len(names) + 0.4, 5.4), squeeze=False)
    mr = arms[ref]["metrics"]
    for a_, nm in zip(ax[0], names):
        arm = arms[nm]; m = arm["metrics"]
        a_.imshow(coverage_image(rg, arm["Om"]), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        outlines(a_, arm["Om"])
        needles(a_, arm.get("trajectories", [arm["trajectory"]]))
        if show_bary:
            b = ablation_barycenter(arm["Om"])
            a_.plot(*ideal, "kd", ms=6); 
            if b is not None: a_.plot(*b, "w*", ms=13, mec="k", zorder=8)
        lines = [f"margin {m['target_cov']:.0%} | tumour {m['tumour_cov']:.0%} | RF {m['rf_energy_J'] / 1000:.2f} kJ"]
        lines.append("reference arm" if nm == ref else
                     f"vs {textwrap.shorten(ref, 24)}: {100 * (m['target_cov'] - mr['target_cov']):+.0f} pts margin, {(m['rf_energy_J'] - mr['rf_energy_J']) / 1000:+.2f} kJ")
        lines.append(f"healthy dmg {m['healthy_dmg']:.2f} | vessel Tmax {m['tmax_vessel']:.0f} C")
        a_.text(0.02, 0.02, "\n".join(lines), transform=a_.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.92), zorder=9)
        a_.set_title(textwrap.fill(nm.replace("_", " "), 22) + ("\nINTERLOCK" if m["shutdown"] else ""), fontsize=9)
        a_.set_xticks([]); a_.set_yticks([])
    fig.subplots_adjust(bottom=0.16, wspace=0.06)
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(f"{outdir}/final_damage_maps.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # barycentre of the ablation: distance to the ideal centre over time, and its path in the plane
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cols = plt.get_cmap("tab10")
    for i, nm in enumerate(names):
        hist = arms[nm]["history"]
        t_ = np.array([(h["stage"] + 1) * stage_s for h in hist])
        bx = [h.get("bary_xy") for h in hist]
        off = np.array([np.linalg.norm(b - ideal) if b is not None else np.nan for b in bx])
        ax[0].plot(t_, off, "-o", ms=3, lw=2, color=cols(i), label=nm.replace("_", " "))
        pts = np.array([b for b in bx if b is not None])
        if len(pts):
            ax[1].plot(pts[:, 0], pts[:, 1], "-", color=cols(i), lw=2, alpha=0.9)
            ax[1].plot(*pts[0], "o", color=cols(i), mec="white", ms=7); ax[1].plot(*pts[-1], "D", color=cols(i), mec="white", ms=7)
    if pt.n1_bary_xy is not None:
        ax[1].plot(*pt.n1_bary_xy, "o", mfc="none", mec="k", mew=1.5, ms=11, label="needle-1-only prediction")
    ax[1].plot(*ideal, "kd", ms=8, label="ideal centre (desired ablation)")
    ax[1].contour(X, Y, rg.tumour, [.5], colors="#d7191c", linewidths=1.4); ax[1].contour(X, Y, rg.target_full, [.5], colors="#444444", linestyles="--")
    ax[1].contour(X, Y, rg.vessel, [.5], colors="#08519c", linewidths=1.6)
    ax[1].set_xlim(-25, 25); ax[1].set_ylim(-25, 25); ax[1].set_aspect("equal")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("distance: ablation barycentre -> ideal centre (mm)"); ax[0].legend(fontsize=7)
    ax[0].set_title("Evolution of the ablation barycentre")
    ax[1].set_title("Barycentre path (o start, diamond end); red = tumour, dashed = margin limit"); ax[1].legend(fontsize=7, loc="lower right")
    fig.savefig(f"{outdir}/barycentre_evolution.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    for nm in names:
        maps = [h for h in arms[nm]["history"] if "map" in h]
        if not maps: continue
        h = maps[len(maps) // 2]; mp = h["map"]
        fig, ax = plt.subplots(1, 4, figsize=(16, 4))
        st = np.zeros((N, N)); st[mp["treated"]] = 1; st[mp["untreated"]] = 2
        if mp["predicted_future"] is not None: st[mp["predicted_future"] & mp["untreated"]] = 3
        ax[0].imshow(st, origin="lower", extent=ext, cmap="viridis"); ax[0].set_title(f"[{nm}] Treatment-state map M_k (stage {h['stage']})\n1 treated | 2 untreated | 3 predicted-next", fontsize=9)
        ax[1].imshow(mp["thermal_conf"], origin="lower", extent=ext); ax[1].set_title("Thermal confidence")
        ax[2].imshow(mp["mwa_test_conf"], origin="lower", extent=ext); ax[2].set_title("MWA_TEST confidence")
        ax[3].imshow(mp["disagreement"], origin="lower", extent=ext, cmap="gray_r"); ax[3].set_title("Disagreement regions")
        for a_ in ax: outlines(a_)
        fig.savefig(f"{outdir}/treatment_state_map_{nm}.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    ctrl = [nm for nm in names if nm != "fixed" and not nm.endswith("_fixed")]
    if ctrl:                                                          # effective power (power fraction x duty) per stage
        fig, ax = plt.subplots(1, len(ctrl), figsize=(4.6 * len(ctrl), 3.4), squeeze=False)
        for a_, nm in zip(ax[0], ctrl):
            hist = arms[nm]["history"]; st_ = [h["stage"] for h in hist]
            if "power_fracs" in hist[0]:
                for i in range(len(hist[0]["power_fracs"])):
                    a_.step(st_, [h["power_fracs"][i] * h["duties"][i] for h in hist], where="mid", label=f"needle {i + 1}", color=NEEDLE_COLOURS[i], lw=2)
            else:
                a_.step(st_, [h["power_frac"] * h["duty"] for h in hist], where="mid", label="needle 1", color=NEEDLE_COLOURS[0], lw=2)
            a_.set_ylim(-0.05, 1.05); a_.set_xlabel("stage"); a_.set_ylabel("effective power (pf x duty)")
            a_.set_title(textwrap.fill(nm.replace("_", " "), 26), fontsize=8); a_.legend(fontsize=7)
        fig.savefig(f"{outdir}/control_history.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([f"#{i + 1} {c['id']} ({c['name']})" for i, c in enumerate(ranking)][::-1], [c["confirmed"] for c in ranking][::-1])
    ax.set_xlabel("Confirmed objective"); ax.set_title(f"Top single-needle plans (needle #1 used here: {pt.n1_id} {pt.n1_name}, mode '{pt.n1_name and ''}')".replace(", mode ''", ""))
    fig.savefig(f"{outdir}/probe_candidates.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    if ranking2:
        best = ranking2[0]
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw=dict(wspace=0.9))
        ax[0].imshow(coverage_image(rg, best["Om_pred"]), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        outlines(ax[0], best["Om_pred"])
        needles(ax[0], [np.array([pt.xy_plan]), np.array([pt.xy_plan2])])
        bm = best["metrics"]
        ax[0].text(0.02, 0.02, f"planned power fractions (N1, N2) = {best['pf']}\npredicted margin {bm['target_cov']:.0%} | tumour {bm['tumour_cov']:.0%}",
                   transform=ax[0].transAxes, fontsize=8, va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.92))
        ttl = "Planned 2-needle ablation (nominal model)"
        if show_bary: ttl += f"\nbarycentre offset {best['bary_offset']:.1f} mm"
        ax[0].set_title(ttl); ax[0].set_xticks([]); ax[0].set_yticks([])
        ax[0].legend(handles=handles[:6], loc="upper left", fontsize=6.5, frameon=True)
        ax[1].barh([f"#{i + 1} {c['id']} {c['name']} pf={c['pf']}" for i, c in enumerate(ranking2)][::-1],
                   [c["confirmed"] for c in ranking2][::-1])
        ax[1].set_xlabel("Joint objective (coverage / damage / energy / safety terms)")
        ax[1].set_title("Needle #2 candidates after virtual exploration + joint power tuning")
        fig.savefig(f"{outdir}/two_needle_plan.png", dpi=130, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def cfg_from_args(a):
    cfg = Config(organ=a.organ, gauge=a.gauge, power_w=a.power, t_end_s=a.time)
    cfg.lam_bary = getattr(a, "lam_bary", cfg.lam_bary)
    cfg.min_needle_sep_mm = getattr(a, "min_sep", cfg.min_needle_sep_mm)
    cfg.n2_intro_s = getattr(a, "n2_intro", cfg.n2_intro_s)
    cfg.secondary_intro_s = getattr(a, "secondary_intro", cfg.secondary_intro_s)
    cfg.err_scale = getattr(a, "err_scale", cfg.err_scale)
    if getattr(a, "n1_placement", None): cfg.n1_placement = a.n1_placement
    cfg.n1_ecc_min_mm = getattr(a, "n1_ecc_min", cfg.n1_ecc_min_mm)
    if getattr(a, "margin", None) is not None: cfg.margin_mm = a.margin
    if getattr(a, "power_levels", None):
        try: lv = sorted({float(x) for x in a.power_levels.split(",")})
        except ValueError: sys.exit("--power-levels must be a comma-separated list, e.g. 0,0.25,0.5,0.75,1")
        if not lv or lv[0] < 0 or lv[-1] > 1: sys.exit("--power-levels values must lie in [0, 1]")
        cfg.control_power_levels = tuple(lv)
    if getattr(a, "dwell", None) is not None: cfg.allow_dwell = a.dwell
    if getattr(a, "freeze_n1_power", None) is not None: cfg.freeze_n1_power = a.freeze_n1_power
    if not 1 <= cfg.power_w <= 150: sys.exit("--power must be 1-150 W")
    if cfg.t_end_s < cfg.stage_s or cfg.t_end_s > 1200: sys.exit(f"--time must be {cfg.stage_s:.0f}-1200 s")
    cfg.t_end_s = round(cfg.t_end_s / cfg.stage_s) * cfg.stage_s      # whole control stages
    if cfg.gauge >= 16 and cfg.power_w > 40:
        print("WARNING: high power through a thin needle - shaft heating is not modelled.", file=sys.stderr)
    nd = getattr(a, "needles", 1)
    print(f"Settings: organ={cfg.organ}, needle={cfg.gauge}G (R0={R0_PER_OD * GAUGE_OD_MM[cfg.gauge]:.1f} mm), "
          f"power={cfg.power_w:g} W{' per needle' if nd == 2 else ''}, time={cfg.t_end_s:g} s, needles={nd}")
    print(f"Controller: power levels={cfg.control_power_levels}, dwell={'on, duty ' + str(cfg.duty_levels) if cfg.allow_dwell else 'off'}"
          + (f", freeze_n1_power={cfg.freeze_n1_power}" if nd == 2 else ""))
    print(f"Workflow: margin={cfg.margin_mm:g} mm (vessel ring excluded from the target), needle #1 placement={cfg.n1_placement}, "
          f"lam_bary={cfg.lam_bary:g}, placement-error scale={cfg.err_scale:g}")
    return cfg


def add_common(p):
    p.add_argument("--organ", default="liver", choices=sorted(ORGANS))
    p.add_argument("--gauge", type=int, default=14, choices=sorted(GAUGE_OD_MM), help="needle gauge (G)")
    p.add_argument("--power", type=float, default=20.0, help="antenna power [W] (per needle)")
    p.add_argument("--time", type=float, default=120.0, help="ablation time [s]")
    p.add_argument("--needles", type=int, default=1, choices=(1, 2), help="1 = single needle, 2 = sequential two-needle planning + control")
    p.add_argument("--arms", default=None, help="comma-separated control arms (1 needle: fixed,settings,suggested_repositioning; "
                   "2 needles: fixed,settings,settings_n1frozen,suggested_repositioning_n1frozen,suggested_repositioning and single_<arm>)")
    p.add_argument("--power-levels", dest="power_levels", default=None, help="controller power fractions, e.g. 0,0.25,0.5,0.75,1")
    p.add_argument("--dwell", dest="dwell", action=argparse.BooleanOptionalAction, default=None, help="per-stage duty-cycle control (default: on)")
    p.add_argument("--freeze-n1-power", dest="freeze_n1_power", action=argparse.BooleanOptionalAction, default=None,
                   help="*_n1frozen arms: also hold needle #1 at its planned power (default: on)")
    p.add_argument("--lam-bary", dest="lam_bary", type=float, default=0.0, help="two-needle planner: penalty per mm of barycentre offset (default 0 = off)")
    p.add_argument("--min-sep", dest="min_sep", type=float, default=6.0, help="two-needle: minimum needle-to-needle distance [mm]")
    p.add_argument("--show-bary", dest="show_bary", action="store_true", help="debug: show barycentre markers / offsets")
    p.add_argument("--report-bary", dest="report_bary", action="store_true", help="include the barycentre offset among the reported endpoints (automatic with --arms configs)")
    p.add_argument("--n2-intro", dest="n2_intro", type=float, default=30.0, help="n2_repositioning: time [s] at which needle #2 is introduced (or use n2_repositioning@S)")
    p.add_argument("--secondary-intro", dest="secondary_intro", type=float, default=0.0,
                   help="secondary_* arms: time [s] at which needle #2 is inserted (0 = before heating; or use secondary_introduced@S)")
    p.add_argument("--err-scale", dest="err_scale", type=float, default=1.0, help="multiplier on all needle placement errors (robustness to navigation error)")
    p.add_argument("--n1-placement", dest="n1_placement", default=None, choices=("planned", "random", "eccentric", "top"),
                   help="needle #1 placement per simulation: planned = best single plan (frozen across patients' logic), random = alternative drawn per patient "
                        "(default), eccentric = alternative forcing an off-centre first ablation, top = random among the top-k plans")
    p.add_argument("--n1-ecc-min", dest="n1_ecc_min", type=float, default=4.0, help="eccentric mode: minimum predicted barycentre offset of the first ablation [mm]")
    p.add_argument("--margin", type=float, default=None, help="desired ablation margin around the tumour [mm] (default 5)")


def parse_arms(spec, needles):
    """'configs' (alone or inside a list) expands to the four needle configurations; legacy names (steer, n2_adaptive, ...)
    are accepted; 'n2_repositioning@S' / 'n2_random@S' set the introduction time in seconds."""
    valid = valid_arms(needles)
    toks = []
    for x in (spec.split(",") if spec else default_arms(needles)):
        x = x.strip()
        toks += list(PRESETS[x]) if x in PRESETS else [x]
    arms = []
    for x in toks:
        x = canon_arm(x)
        base, at, val = x.partition("@")
        try: ok = base in valid and (not at or (base in STAGED_ARMS and float(val) >= 0))
        except ValueError: ok = False
        if x and not ok: sys.exit(f"unknown arm '{x}' for --needles {needles}; valid: {valid} (n2_repositioning@<seconds> allowed)")
        if x and x not in arms: arms.append(x)
    return arms


def parse_pairs(spec, arms):
    if spec:
        pairs = []
        for tok in spec.split(","):
            try: A, B = [canon_arm(x) for x in tok.split(":")]
            except ValueError: sys.exit("--compare expects pairs like settings:suggested_repositioning,fixed:settings")
            if A not in arms or B not in arms: sys.exit(f"--compare arms must be among --arms {arms}")
            pairs.append((A, B))
        return pairs
    if all(c in arms for c in COPILOT_ARMS):                         # co-pilot study: value of a suggested 2nd needle, of WHERE, of the settings
        return [("single_fixed", "secondary_introduced"), ("secondary_random", "secondary_introduced"),
                ("secondary_introduced", "secondary_introduced_adapt"), ("fixed", "secondary_introduced"), ("single_fixed", "secondary_random")]
    if all(c in arms for c in CONFIG_ARMS):                          # 1->2 (2nd needle), 2->3 (repositioning intro), 3->4 (flexibility)
        pairs = [(CONFIG_ARMS[i], CONFIG_ARMS[i + 1]) for i in range(len(CONFIG_ARMS) - 1)]
        if "n2_random" in arms: pairs.append(("n2_random", "n2_repositioning"))   # value of WHERE the 2nd needle goes
        return pairs
    pairs = [(arms[0], b) for b in arms[1:]]
    if "settings" in arms and "suggested_repositioning" in arms and ("settings", "suggested_repositioning") not in pairs:
        pairs.append(("settings", "suggested_repositioning"))
    return pairs


def _fmt_metrics(m, show_bary=False):
    return ", ".join(f"{k}={m[k]:.3f}" if isinstance(m[k], float) else f"{k}={m[k]}"
                     for k in m if show_bary or k != "bary_offset_mm")


def _preset_in(spec):
    return bool(spec) and any(x.strip() in PRESETS for x in spec.split(","))


def cmd_demo(a):
    if _preset_in(a.arms): a.needles = 2
    cfg = cfg_from_args(a); arms = parse_arms(a.arms, a.needles)
    o = run_trial_arms(a.seed, cfg, arms, a.needles, record=a.plots)
    pt, morph, r1, r2 = o["pt"], o["morph"], o["ranking"], o["ranking2"]
    print(f"Patient seed {a.seed}: tumour semi-axes ≈ {morph['semi_axes_mm'].round(1)} mm, "
          f"major axis {morph['major_angle_deg']:.0f}°, circularity {morph['circularity']:.2f}; "
          f"objective asymmetry (tumour -> target centroid) = {pt.target_shift_mm:.1f} mm")
    print(f"Needle #1 [{cfg.n1_placement}]: {pt.n1_id} ({pt.n1_name}) at {pt.xy_plan.round(1)}; predicted single-needle ablation barycentre "
          f"{pt.n1_bary_pred:.1f} mm from the ideal centre; placement error {np.linalg.norm(pt.err_vec):.2f} mm, "
          f"AOA bias {pt.aoa_bias:+.1f}°, power cal x{pt.cal:.2f}")
    if a.needles == 2:
        print(f"Needle #2: {r2[0]['id']} ({pt.n2_name}) at {pt.xy_plan2.round(1)}; placement error {np.linalg.norm(pt.err_vec2):.2f} mm, "
              f"AOA bias {pt.aoa_bias2:+.1f}°, power cal x{pt.cal2:.2f}")
        print(f"Planned joint power fractions (needle 1, needle 2) = {pt.pf_plan}"
              + (f"; planned barycentre offset = {r2[0]['bary_offset']:.2f} mm" if a.show_bary else ""))
    for nm in arms:
        print(f"\n[{nm}] " + _fmt_metrics(o["results"][nm]["metrics"], a.show_bary))
        if "n2_plan" in o["results"][nm]:
            q = o["results"][nm]["n2_plan"]
            print(f"    needle #2 introduced at t = {q['stage'] * cfg.stage_s:g} s: {q['id']} ({q['name']}) at {np.round(q['xy'], 1)}, "
                  f"power fractions (n1, n2) = {q['pf']}")
    if a.plots:
        make_plots(pt, r1, o["results"], a.out, ranking2=r2, show_bary=a.show_bary, stage_s=cfg.stage_s); print(f"\nPlots written to {a.out}/")


def cmd_analyze(a):
    cfg = cfg_from_args(a); init_norm(cfg); pt = make_patient(a.seed, cfg)
    m = morphology(pt.rg.tumour)
    print("Tumour morphology:")
    for k in ("centroid", "eigvals", "semi_axes_mm", "major_angle_deg", "area_mm2", "perimeter_mm", "circularity", "curvature_mean", "curvature_max"):
        print(f"  {k}: {np.round(m[k], 3)}")
    print("Vital-structure quantification (r = 10 mm):")
    print(json.dumps(quantify_vitals(pt.rg, pt.rg.tumour, pt.rg.vessel), indent=2))


def print_workflow(res, meta):
    info = [r[2] for r in res if r[2]]
    margin = meta.get("margin_mm", float("nan"))
    area = np.median([i["tumour_area_mm2"] for i in info]) if info and "tumour_area_mm2" in info[0] else float("nan")
    frac = np.median([i["target_eval_px"] / i["target_full_px"] for i in info]) if info and "target_eval_px" in info[0] else float("nan")
    print("\n=== Clinical workflow modelled ===")
    print(f" Step 1  Identify the lesion: tumour mask (median area {area:.0f} mm2; n = {len(res)} synthetic patients).")
    print(f" Step 2  Define the desired margin: {margin:g} mm around the tumour (target_full = distance <= margin); the vessel ring is excluded,")
    print(f"         giving target_eval (median {frac:.0%} of target_full) - the desired ablation is therefore ASYMMETRIC near the vessel.")
    print(" Step 3  Adjust the parameters for the location and the constraints: needle #1 placement (varied per simulation), a 2nd needle")
    print("         (introduced / repositioned), power and dwell; constraints = vessel, healthy tissue, non-target dose.")
    print(" Question: to reach a margin-coverage objective (e.g. >= 95 %), WHICH parameters must change and at WHAT COST")
    print("           (RF energy, healthy damage, non-target dose, vessel temperature)?  -> tables [A], [A'], [B]; placement check -> [C]")


def analyze_results(res, arms, pairs, a, meta, out):
    """Shared by 'montecarlo' and 'report': workflow header, arm means, paired comparisons, [A] objectives reached,
    [A'] parameters changed, [B] cost of the gain, [C] placement analysis, optional non-inferiority / strata."""
    os.makedirs(out, exist_ok=True); n = len(res)
    m0 = res[0][1][arms[0]]
    for flag, ep in ((a.report_bary, BARY_ENDPOINT), (a.report_bary, BARY_TARGET_ENDPOINT), (a.report_efficiency, EFFICIENCY_ENDPOINT)):
        if (flag or meta.get("preset")) and ep[0] in m0 and ep not in ENDPOINTS: ENDPOINTS.append(ep)
    print_workflow(res, meta)
    print_arm_means(res, arms)
    for A, B in pairs:
        rows = compare_arms(res, A, B)
        print_table(rows, n, names=(A, B), title=f"{B} vs {A}")
        with open(f"{out}/montecarlo_{A}_vs_{B}.json", "w") as f: json.dump(rows, f, indent=2, default=float)
    targets = [float(x) / 100 for x in a.targets.split(",")]
    reach = print_reach(res, arms, targets)
    with open(f"{out}/objectives_reached.json", "w") as f: json.dump(reach, f, indent=2, default=float)
    print_parameter_changes(res, arms)
    base = canon_arm(a.baseline) if a.baseline else ("single_fixed" if ("secondary_introduced" in arms and "single_fixed" in arms)
                                                      else ("fixed" if "fixed" in arms else arms[0]))
    if base not in arms: sys.exit(f"--baseline must be among the arms {arms}")
    cost = cost_of_gain(res, arms, base)
    print_cost_of_gain(cost, base)
    with open(f"{out}/cost_of_gain.json", "w") as f: json.dump(cost, f, indent=2, default=float)
    print_placement_analysis(res, arms, meta.get("lam_bary", float("nan")), meta.get("n1_placement", "unknown"))
    for A, B in (parse_pairs(a.ni, arms) if a.ni else []):
        rows = noninferiority(res, A, B, a.ni_margin)
        print_noninferiority(rows, A, B, n)
        with open(f"{out}/noninferiority_{A}_vs_{B}.json", "w") as f: json.dump(rows, f, indent=2, default=float)
    if a.stratify:
        for by in (list(STRATA) if a.stratify == "all" else [x.strip() for x in a.stratify.split(",")]):
            if by not in STRATA: sys.exit(f"--stratify values: {list(STRATA)} or all")
            print_stratified(res, arms, pairs, by)


def load_trials(path):
    """Read a montecarlo_trials.json.  Legacy keys (arm_steer, arm_n2_adaptive, arm_steer_n1frozen, arm_adaptive, and the very old
    fixed / adaptive layout) are mapped to the current arm names; new files are always written with the new names."""
    raw = json.load(open(path)); res = []
    for t in raw:
        mets = {canon_arm(k[4:]): v for k, v in t.items() if k.startswith("arm_")}
        if not mets:
            mets = {canon_arm(k): t[k] for k in ("fixed", "adaptive") if k in t}
        for m in mets.values():
            if "target_cov_per_kJ" not in m and "rf_energy_J" in m:
                m["target_cov_per_kJ"] = m["target_cov"] / max(m["rf_energy_J"] / 1000.0, 1e-9)
        res.append((t["seed"], mets, t.get("patient", {})))
    return res


def cmd_mc(a):
    preset = _preset_in(a.arms)
    if preset: a.needles = 2
    cfg = cfg_from_args(a); arms = parse_arms(a.arms, a.needles); pairs = parse_pairs(a.compare, arms)
    print(f"Arms: {', '.join(arms)}")
    res = monte_carlo(a.n, a.jobs, cfg, needles=a.needles, arms=arms)
    os.makedirs(a.out, exist_ok=True)
    meta = dict(preset=preset, needles=a.needles, arms=arms, n=a.n, organ=cfg.organ, gauge=cfg.gauge, lam_bary=cfg.lam_bary, n1_placement=cfg.n1_placement,
                margin_mm=cfg.margin_mm, power_w=cfg.power_w, t_end_s=cfg.t_end_s, err_scale=cfg.err_scale, n2_intro_s=cfg.n2_intro_s,
                min_needle_sep_mm=cfg.min_needle_sep_mm, control_power_levels=list(cfg.control_power_levels), allow_dwell=cfg.allow_dwell)
    with open(f"{a.out}/run_meta.json", "w") as f: json.dump(meta, f, indent=2, default=float)
    with open(f"{a.out}/montecarlo_trials.json", "w") as f:
        json.dump([dict(seed=s_, patient=info, **{"arm_" + k: v for k, v in mm.items()}) for s_, mm, info in res],
                  f, indent=1, default=float)
    analyze_results(res, arms, pairs, a, meta, a.out)
    print(f"\nSaved to {a.out}/")


def cmd_report(a):
    """Re-analyse an existing montecarlo_trials.json (current or legacy layout) without re-simulating."""
    res = load_trials(a.trials)
    avail = list(res[0][1])
    arms = [canon_arm(x) for x in a.arms.split(",")] if a.arms else avail
    miss = [x for x in arms if x not in avail]
    if miss: sys.exit(f"arms {miss} not in the file; available: {avail}")
    meta = {}
    mp = os.path.join(os.path.dirname(os.path.abspath(a.trials)), "run_meta.json")
    if os.path.exists(mp): meta = json.load(open(mp))
    meta.setdefault("margin_mm", a.margin if a.margin is not None else 5.0)
    if a.margin is not None: meta["margin_mm"] = a.margin
    pairs = parse_pairs(a.compare, arms)
    print(f"Report from {a.trials}: n = {len(res)} patients, arms: {', '.join(arms)}")
    analyze_results(res, arms, pairs, a, meta, a.out)
    print(f"\nSaved to {a.out}/")


def _write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def cmd_export_summary(a):
    """Per-arm mean (sd) table + matched-pair significance table (CSV and JSON) from a montecarlo_trials.json
    (current or legacy layout).  Statistics are the same as in the Monte Carlo report (paired t, Wilcoxon, Cohen's dz,
    Holm across the endpoints of each comparison; --holm-scope pooled adds a Holm correction across ALL comparisons)."""
    res = load_trials(a.trials); n = len(res)
    avail = list(res[0][1])
    arms = [canon_arm(x) for x in a.arms.split(",")] if a.arms else avail
    miss = [x for x in arms if x not in avail]
    if miss: sys.exit(f"arms {miss} not in the file; available: {avail}")
    m0 = res[0][1][arms[0]]
    for flag, ep in ((a.report_bary, BARY_ENDPOINT), (a.report_bary, BARY_TARGET_ENDPOINT), (a.report_efficiency, EFFICIENCY_ENDPOINT)):
        if flag and ep[0] in m0 and ep not in ENDPOINTS: ENDPOINTS.append(ep)
    os.makedirs(a.out, exist_ok=True)
    # (1) per-arm summary
    header = ["endpoint"] + [f"{arm}_{t}" for arm in arms for t in ("mean", "sd")]
    rows = []
    for key, label in ENDPOINTS:
        cells = []
        for arm in arms:
            v = np.array([r[1][arm][key] for r in res], float); cells += [round(float(v.mean()), 4), round(float(v.std(ddof=1)) if n > 1 else 0.0, 4)]
        rows.append([label] + cells)
    for thr in (0.5, 0.95):
        rows.append([f"Tumour cov < {thr} (fraction)"] + sum([[round(float(np.mean([r[1][arm]["tumour_cov"] < thr for r in res])), 3), ""] for arm in arms], []))
    rows.append(["Interlock shutdown (fraction)"] + sum([[round(float(np.mean([float(r[1][arm]["shutdown"]) for r in res])), 3), ""] for arm in arms], []))
    _write_csv(f"{a.out}/arm_summary.csv", header, rows)
    # (2) significance
    if a.compare: pairs = parse_pairs(a.compare, arms)
    else: pairs = list(dict.fromkeys([(arms[0], b) for b in arms[1:]] + [(arms[i], arms[i + 1]) for i in range(len(arms) - 1)]))
    tables = {f"{B}_vs_{A}": compare_arms(res, A, B) for A, B in pairs}
    pooled = a.holm_scope == "pooled"
    if pooled:
        allp = holm([r["p_t"] for rows_ in tables.values() for r in rows_]); i = 0
        for rows_ in tables.values():
            for r in rows_: r["p_holm_pooled"] = float(allp[i]); i += 1
    sig_header = ["comparison", "endpoint", "mean_A", "sd_A", "mean_B", "sd_B", "diff_B_minus_A", "ci_lo", "ci_hi", "p_t", "p_wilcoxon", "cohens_dz", "p_holm_per_comparison"] + (["p_holm_pooled"] if pooled else [])
    sig_rows = []
    for (A, B), rows_ in zip(pairs, tables.values()):
        for r in rows_:
            sig_rows.append([f"{B} vs {A}", r["endpoint"], round(r["mean_a"], 4), round(r["sd_a"], 4), round(r["mean_b"], 4), round(r["sd_b"], 4),
                             round(r["diff"], 4), round(r["ci_lo"], 4), round(r["ci_hi"], 4), f"{r['p_t']:.3e}", f"{r['p_wilcoxon']:.3e}",
                             round(r["cohens_dz"], 3), f"{r['p_holm']:.3e}"] + ([f"{r['p_holm_pooled']:.3e}"] if pooled else []))
    _write_csv(f"{a.out}/arm_significance.csv", sig_header, sig_rows)
    with open(f"{a.out}/arm_significance.json", "w") as f: json.dump(tables, f, indent=2, default=float)
    print(f"n = {n} matched patients; arms: {', '.join(arms)}")
    print_arm_means(res, arms)
    for (A, B), rows_ in zip(pairs, tables.values()): print_table(rows_, n, names=(A, B), title=f"{B} vs {A}")
    print(f"\nWrote {a.out}/arm_summary.csv, arm_significance.csv, arm_significance.json" + ("  (Holm: per comparison and pooled)" if pooled else ""))


SELECT_KEYS = ["tumour_cov", "target_cov", "dice", "healthy_dmg", "vessel_dmg", "max_nontarget_om", "tmax_healthy", "tmax_vessel",
               "rf_energy_J", "shift_mm_total", "bary_offset_target_mm"]


def _pareto_front(points):
    """points: (idx, coverage, injury).  Non-dominated = no other point with higher coverage AND lower injury."""
    return [(i, c, j) for i, c, j in points
            if not any(c2 >= c and j2 <= j and (c2 > c or j2 < j) for i2, c2, j2 in points if i2 != i)]


def _knee(front):
    """Knee of the coverage / injury front: the point that gains most coverage per unit of injury, i.e. the largest SIGNED
    normalised distance below the line joining the extreme points (more coverage than injury)."""
    if len(front) == 1: return front[0][0]
    pts = sorted(front, key=lambda t: t[1]); (_, c0, j0), (_, c1, j1) = pts[0], pts[-1]
    sc, sj = (c1 - c0) or 1e-9, (j1 - j0) or 1e-9
    return max(pts, key=lambda t: ((t[1] - c0) / sc - (t[2] - j0) / sj))[0]


def cmd_select_case(a):
    """Predefined, criterion-based choice of the case shown in the figure (never eyeballed), plus a ranked candidate table.
    Rules:  constrained (default) - among cases with tumour_cov >= threshold in the focus arm, the lowest injury metric
            (falls back to the Pareto knee if no case reaches the threshold);
            knee   - Pareto knee of (tumour coverage, injury);
            median_gain - the case whose gain over the baseline arm is closest to the median gain (typical case).
    The same seed is then shown for every arm.  NOTE: 'constrained' and 'knee' pick a favourable case of the focus arm - say so
    in the figure legend; use 'median_gain' for an unbiased 'typical' example."""
    res = load_trials(a.trials)
    avail = list(res[0][1])
    focus, base = canon_arm(a.focus_arm.replace("arm_", "", 1)), canon_arm(a.baseline_arm.replace("arm_", "", 1))
    if focus not in avail: sys.exit(f"focus arm '{focus}' not in the file; available: {avail}")
    rows = [r for r in res if focus in r[1]]
    have_base = base in avail
    inj = a.injury
    pts = [(i, r[1][focus]["tumour_cov"], r[1][focus][inj]) for i, r in enumerate(rows)]
    gain = np.array([r[1][focus][a.gain_metric] - r[1][base][a.gain_metric] for r in rows]) if have_base else None
    elig = [t for t in pts if t[1] >= a.cov_threshold - 1e-9]
    if a.rule == "median_gain":
        if not have_base: sys.exit(f"--rule median_gain needs the baseline arm '{base}' in the file")
        ci = int(np.argmin(np.abs(gain - np.median(gain)))); rule = f"typical case: {a.gain_metric} gain over {base} closest to the median ({np.median(gain):+.3f})"
    elif a.rule == "knee" or not elig:
        ci = _knee(_pareto_front(pts))
        rule = (f"Pareto knee of (tumour_cov, {inj})" if a.rule == "knee" else f"no case reached tumour_cov >= {a.cov_threshold:g}: Pareto knee of (tumour_cov, {inj})")
    else:
        ci = min(elig, key=lambda t: (t[2], -rows[t[0]][1][focus]["target_cov"], rows[t[0]][0]))[0]
        rule = f"coverage-constrained: tumour_cov >= {a.cov_threshold:g}, then minimum {inj}"
    seed, info, arms_c = rows[ci][0], rows[ci][2], rows[ci][1]
    os.makedirs(a.out, exist_ok=True)
    # ranked candidate table
    is_el = lambda i: pts[i][1] >= a.cov_threshold - 1e-9
    order = sorted(range(len(rows)), key=lambda i: (0, pts[i][2]) if is_el(i) else (1, -pts[i][1]))
    cov_keys = ["min_tumour_vessel_mm", "target_shift_mm", "n1_name", "n1_bary_pred_mm"]
    header = ["seed", "eligible", "selected"] + SELECT_KEYS + (["gain_" + a.gain_metric] if have_base else []) + cov_keys
    trows = []
    for i in order:
        m, inf = rows[i][1][focus], rows[i][2]
        trows.append([rows[i][0], int(is_el(i)), int(i == ci)] + [round(m[k], 4) if isinstance(m.get(k), (int, float)) else "" for k in SELECT_KEYS]
                     + ([round(float(gain[i]), 4)] if have_base else []) + [inf.get(k, "") if not isinstance(inf.get(k), float) else round(inf[k], 3) for k in cov_keys])
    _write_csv(f"{a.out}/candidate_table.csv", header, trows)
    all_arms = list(arms_c)
    _write_csv(f"{a.out}/selected_case_all_arms.csv", ["metric"] + all_arms,
               [[k] + [round(arms_c[x][k], 4) if isinstance(arms_c[x].get(k), (int, float)) else "" for x in all_arms] for k in SELECT_KEYS])
    # where does the chosen case sit in the distribution?  (makes the representativeness explicit)
    pctl = lambda vals, v: float(np.mean(np.asarray(vals) <= v) * 100)
    where = dict(tumour_cov_percentile=pctl([p[1] for p in pts], pts[ci][1]), injury_percentile_lower_is_better=pctl([p[2] for p in pts], pts[ci][2]))
    if have_base: where["gain_percentile"] = pctl(gain, gain[ci])
    # significance of the focus arm versus the baseline (paired, all patients)
    sig = None
    if have_base and len(rows) >= 3:
        sig = {r["endpoint"]: r for r in compare_arms(rows, base, focus)}
        with open(f"{a.out}/significance.json", "w") as f: json.dump(dict(focus=focus, baseline=base, endpoints=sig), f, indent=2, default=float)
    meta = {}
    mp = os.path.join(os.path.dirname(os.path.abspath(a.trials)), "run_meta.json")
    if os.path.exists(mp): meta = json.load(open(mp))
    cmd = f"python mwa_test.py demo --seed {seed} --plots --out {a.out}/figure"
    if meta:
        cmd += f" --needles {meta.get('needles', 1)} --arms {','.join(meta.get('arms', all_arms))}"
        for flag, key in (("--organ", "organ"), ("--gauge", "gauge"), ("--power", "power_w"), ("--time", "t_end_s"), ("--margin", "margin_mm"),
                          ("--n1-placement", "n1_placement"), ("--lam-bary", "lam_bary"), ("--err-scale", "err_scale")):
            if key in meta: cmd += f" {flag} {meta[key]}"
    else:
        cmd += f" --arms {','.join(all_arms)}   # + the options of the original run (no run_meta.json found)"
    summary = dict(trials_file=a.trials, focus_arm=focus, baseline_arm=base if have_base else None, selection_rule=rule, injury_metric=inj,
                   selected_seed=seed, n_cases=len(rows), n_eligible=len(elig), where_the_case_sits=where,
                   selected_metrics_focus={k: arms_c[focus].get(k) for k in SELECT_KEYS}, figure_command=cmd,
                   caveat=("favourable case of the focus arm, chosen by a predefined rule; state this in the figure legend"
                           if a.rule != "median_gain" else "typical case (median gain over the baseline)"))
    with open(f"{a.out}/selection_summary.json", "w") as f: json.dump(summary, f, indent=2, default=float)
    print("=" * 74 + "\nSELECTED CASE FOR THE FIGURE\n" + "=" * 74)
    print(f"  file / focus arm : {a.trials}  /  {focus}\n  rule             : {rule}\n  selected seed    : {seed}  (shown for EVERY arm)")
    print(f"  tumour_cov       : {arms_c[focus]['tumour_cov']:.3f}\n  {inj:<17s}: {arms_c[focus][inj]:.4f}\n  eligible cases   : {len(elig)} / {len(rows)}")
    print(f"  position in the distribution: tumour_cov percentile {where['tumour_cov_percentile']:.0f}, injury percentile {where['injury_percentile_lower_is_better']:.0f} (lower = less injury)"
          + (f", gain percentile {where['gain_percentile']:.0f}" if have_base else ""))
    if a.rule != "median_gain": print("  NOTE: this rule picks a favourable case of the focus arm - report it as such (or use --rule median_gain for a typical case).")
    if sig:
        for k in ("Tumour coverage", inj and dict(healthy_dmg="Mean healthy damage", vessel_dmg="Mean vessel damage", max_nontarget_om="Max non-target Arrhenius dose").get(inj)):
            if k in sig: r = sig[k]; print(f"  {focus} vs {base}, {k}: diff {r['diff']:+.3f}, p_t = {r['p_t']:.2e}, dz = {r['cohens_dz']:.2f} (n = {len(rows)})")
    print("-" * 74 + f"\n  candidate table -> {a.out}/candidate_table.csv\n  chosen case, all arms -> {a.out}/selected_case_all_arms.csv\n  re-run for the figure:\n    {cmd}\n" + "=" * 74)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("demo"); d.add_argument("--seed", type=int, default=29); d.add_argument("--plots", action="store_true"); d.add_argument("--out", default="mwa_test_out"); add_common(d); d.set_defaults(f=cmd_demo)
    m = sp.add_parser("montecarlo"); m.add_argument("--n", type=int, default=40); m.add_argument("--jobs", type=int, default=1); m.add_argument("--out", default="mwa_test_out")
    m.add_argument("--ni", default=None, help="non-inferiority tests 'A:B' (is A non-inferior to B), comma-separated, e.g. n2_repositioning:suggested_repositioning")
    m.add_argument("--ni-margin", dest="ni_margin", type=float, default=0.05, help="non-inferiority margin on coverage / Dice (absolute; default 0.05)")
    m.add_argument("--stratify", nargs="?", const="vessel", default=None,
                   help="two-strata analysis (median split); values: vessel, n1_bary, asymmetry (comma-separated) or all; default when given alone: vessel")
    m.add_argument("--targets", default="80,90,95,99", help="margin-coverage objectives [%%] for table [A]")
    m.add_argument("--baseline", default=None, help="baseline arm for the cost-of-gain table [B] (default: fixed)")
    m.add_argument("--report-efficiency", dest="report_efficiency", action="store_true", help="include target coverage per kJ among the endpoints (automatic with --arms configs)")
    m.add_argument("--compare", default=None, help="matched-pair comparisons, e.g. settings:suggested_repositioning,fixed:settings (default: every arm vs the first, plus settings:suggested_repositioning)"); add_common(m); m.set_defaults(f=cmd_mc)
    n = sp.add_parser("analyze"); n.add_argument("--seed", type=int, default=1); add_common(n); n.set_defaults(f=cmd_analyze)
    r = sp.add_parser("report", help="re-analyse a montecarlo_trials.json (also legacy files) without re-simulating")
    r.add_argument("--trials", required=True); r.add_argument("--arms", default=None); r.add_argument("--compare", default=None)
    r.add_argument("--targets", default="80,90,95,99"); r.add_argument("--baseline", default=None)
    r.add_argument("--ni", default=None); r.add_argument("--ni-margin", dest="ni_margin", type=float, default=0.05)
    r.add_argument("--stratify", nargs="?", const="vessel", default=None); r.add_argument("--margin", type=float, default=None)
    r.add_argument("--report-bary", dest="report_bary", action="store_true"); r.add_argument("--report-efficiency", dest="report_efficiency", action="store_true")
    r.add_argument("--out", default="mwa_test_report"); r.set_defaults(f=cmd_report)
    e = sp.add_parser("export-summary", help="per-arm mean (sd) table + matched-pair significance table (CSV / JSON) from a montecarlo_trials.json")
    e.add_argument("--trials", required=True); e.add_argument("--arms", default=None); e.add_argument("--compare", default=None,
                   help="A:B pairs (default: every arm vs the first, plus consecutive arms)")
    e.add_argument("--holm-scope", dest="holm_scope", choices=("per-comparison", "pooled"), default="per-comparison")
    e.add_argument("--report-bary", dest="report_bary", action="store_true"); e.add_argument("--report-efficiency", dest="report_efficiency", action="store_true")
    e.add_argument("--out", default="arm_summary"); e.set_defaults(f=cmd_export_summary)
    c = sp.add_parser("select-case", help="criterion-based choice of the representative case for the figure")
    c.add_argument("--trials", required=True); c.add_argument("--focus-arm", dest="focus_arm", default="suggested_repositioning_n1frozen")
    c.add_argument("--baseline-arm", dest="baseline_arm", default="fixed")
    c.add_argument("--rule", choices=("constrained", "knee", "median_gain"), default="constrained")
    c.add_argument("--cov-threshold", dest="cov_threshold", type=float, default=1.0)
    c.add_argument("--injury", default="healthy_dmg", choices=("healthy_dmg", "vessel_dmg", "max_nontarget_om", "tmax_healthy", "tmax_vessel"))
    c.add_argument("--gain-metric", dest="gain_metric", default="target_cov", choices=("tumour_cov", "target_cov", "dice"))
    c.add_argument("--out", default="figure_case"); c.set_defaults(f=cmd_select_case)
    args = ap.parse_args(); args.f(args)
