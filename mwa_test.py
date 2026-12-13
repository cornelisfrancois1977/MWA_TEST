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
     steering with safety gating
  7. Fixed-vs-adaptive matched-pair Monte Carlo with paired t / Wilcoxon /
     Cohen's dz / Holm correction
  8. TWO-NEEDLE mode (--needles 2): needle #1 is placed by the single-needle planner;
     candidate positions for needle #2 are then explored virtually (nominal model),
     scoring the combined ablation (coverage, healthy / vessel damage, vessel safety)
     AND the offset of the ablation barycentre from the tumour centroid, while the two
     needle powers are tuned jointly.  The adaptive controller then steers both needles
     (coordinate descent over per-needle shift / angle / power, with a minimum
     needle-to-needle separation).  Heating of the two antennas is a LINEAR
     SUPERPOSITION of their SAR patterns (no antenna-antenna coupling is modelled).
  9. Named control ARMS (--arms), so that motion and settings can be compared separately:
       fixed              needle(s) frozen at the insertion pose, planned power held
       settings           needle(s) frozen in position AND angle; the controller tunes only
                          power fraction and dwell (duty cycle) per 10 s stage
       steer              controller may shift / re-angle the needle(s) AND tune power / dwell
       settings_n1frozen  (2 needles) needle #1 frozen (pose, and power if --freeze-n1-power);
                          needle #2 settings-only (frozen pose, power / dwell tuned)
       steer_n1frozen     (2 needles) needle #1 pose frozen (power per --freeze-n1-power);
                          needle #2 fully steerable ("add a 2nd needle without moving the 1st")
     In a 2-needle trial, single_fixed / single_settings / single_steer run the same
     arms on needle #1 alone (matched single-needle reference).
       n2_adaptive[@S]    (2 needles) needle #1 inserted and held fixed from t = 0; needle #2 is NOT
                          present at first.  At t = S seconds (default --n2-intro, 30 s) the
                          fused treatment-state map is read, the best position / angle for needle #2
                          and the power fractions of both needles are chosen by virtual exploration
                          from that state, needle #2 is inserted (with its own placement error) and
                          both needles then stay fixed ("introduce a second needle adaptively").
 10. NEEDLE-CONFIGURATION EXPERIMENT (--arms configs, 2 needles, paired on the same seeds):
       1 single_fixed   one needle, fixed          3 n2_adaptive   needle 1 fixed + needle 2 introduced adaptively
       2 fixed          two needles, both fixed    4 steer         both needles repositionable
     Default comparisons: 1:2 (gain of a 2nd needle), 2:3 (gain of introducing it adaptively),
     3:4 (value of full flexibility).  The barycentre offset and coverage per kJ are reported for this preset.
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
  python mwa_test.py montecarlo --n 20 --arms fixed,settings,steer --compare settings:steer
  python mwa_test.py demo --needles 2 --arms fixed,steer_n1frozen,steer --no-freeze-n1-power --plots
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
    exec_sigma_mm: float = 0.3         # steering execution noise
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
    n2_intro_s: float = 30.0           # n2_adaptive: time at which needle #2 is introduced [s]
    err_scale: float = 1.0             # multiplies every needle placement error (robustness to navigation error)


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


def bary_offset(Om, rg, none_value=30.0):
    """Distance [mm] between the ablation barycentre and the tumour centroid
    (none_value if nothing is ablated, so that statistics stay finite)."""
    b = ablation_barycenter(Om)
    if b is None:
        return none_value
    return float(np.linalg.norm(b - np.array([X[rg.tumour].mean(), Y[rg.tumour].mean()])))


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
    best = top[0]
    pt.xy_plan, pt.theta_plan = best["xy"].copy(), best["theta"]
    pt.probe_start = best["xy"] + cfg.err_scale * pt.err_vec
    return top, morph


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
    return top, morph


# ----------------------------------------------------------------------------
# Dual-tuning closed-loop controller
# ----------------------------------------------------------------------------
def plan_n2_online(pt: Patient, cfg: Config, MT, MOm, gain, est_p1, est_th1, n_rem):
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
ARMS_1 = ("fixed", "settings", "steer")
ARMS_2 = ("fixed", "settings", "settings_n1frozen", "steer_n1frozen", "steer", "n2_adaptive")
_ARM_OFFSET = dict(fixed=0, steer=1, settings=2, settings_n1frozen=3, steer_n1frozen=4, n2_adaptive=5)   # RNG stream offsets
CONFIG_ARMS = ("single_fixed", "fixed", "n2_adaptive", "steer")   # the four needle configurations (--arms configs)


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
    if mode == "steer":
        return Controls(True, True, dw, nf, nf)
    if K < 2:
        raise ValueError(f"arm '{mode}' needs two needles")
    fp = (bool(cfg.freeze_n1_power),) + (False,) * (K - 1)
    if mode == "settings_n1frozen":
        return Controls(False, True, dw, (True,) * K, fp)
    if mode == "steer_n1frozen":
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
    """Single-needle arm.  mode: fixed | settings | steer  ('adaptive' is an alias of 'steer')."""
    mode = "steer" if mode == "adaptive" else mode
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
                       steer_dir_deg=(float(np.degrees(np.arctan2(shift[1], shift[0]))) if np.any(shift) else None))
            if record:
                rec["map"] = dict(treated=MOm >= 1, untreated=rg.target_eval & (MOm < 1),
                                  predicted_future=(Om_pred >= 1) & (MOm < 1) if Om_pred is not None else None,
                                  thermal_conf=c_th, mwa_test_conf=c_em, disagreement=dis, fused_Om=MOm.copy())
        else:
            MOm = Om_th; MT = Tm
        if Om_th[rg.nontarget].max() > cfg.interlock_om and not shutdown:
            shutdown = True; rec["interlock"] = True                # hard safety interlock, all arms
        hist.append(rec); trajectory.append(probe.copy())
    met = evaluate(Om, rg)
    met.update(rf_energy_J=energy, budget_J=budget, tmax_vessel=float(tmax["vessel"]),
               tmax_healthy=float(tmax["healthy"]), tmax_domain=float(tmax["domain"]),
               max_om_domain=float(Om.max()), shutdown=shutdown, bary_offset_mm=bary_offset(Om, rg))
    return dict(metrics=met, T=T, Om=Om, history=hist, trajectory=np.array(trajectory))


def run_arm_multi(pt: Patient, cfg: Config, mode: str, record=False):
    """Two-needle arm (same sensing / fusion / interlock logic as run_arm).
    mode: fixed | settings | settings_n1frozen | steer_n1frozen | steer | n2_adaptive[@seconds]
    'fixed' holds both needles at the insertion pose and at the PLANNED joint power fractions.
    'n2_adaptive' starts with needle #1 alone and introduces needle #2 at t = intro time from the
    observed (fused) treatment state; both needles are then held fixed (see module docstring)."""
    mode = "steer" if mode == "adaptive" else mode
    base, _, intro_txt = mode.partition("@")
    assert base in ARMS_2, f"two-needle arms: {ARMS_2}"
    staged = base == "n2_adaptive"
    K = 2
    ctl = None if staged else controls_for(base, cfg, K)
    intro_s = float(intro_txt) if intro_txt else cfg.n2_intro_s
    k_intro = int(round(intro_s / cfg.stage_s))
    rng = np.random.default_rng(30_000 + pt.seed + _ARM_OFFSET[base] + (int(round(intro_s)) if staged else 0))
    rg, plant, nom = pt.rg, pt.plant, pt.nominal
    n_stage, n_stages = int(cfg.stage_s / DT), int(cfg.t_end_s / cfg.stage_s)
    active = [True, not staged]                                     # needle #2 absent until introduced
    probes = [pt.probe_start.copy(), pt.probe_start2.copy() if not staged else np.full(2, np.nan)]
    theta_cmd = [pt.theta_plan, pt.theta_plan2 if not staged else np.nan]
    bias, cals = [pt.aoa_bias, pt.aoa_bias2], [pt.cal, pt.cal2]
    pf_prev, duty_prev = list(pt.pf_plan), [1.0] * K
    pf_stage, n2_plan = [1.0, 0.0], None                            # staged arm: power fractions currently in force
    T, Om = np.full((N, N), T_B), np.zeros((N, N))
    MT, MOm, gain = T.copy(), Om.copy(), 1.0
    energy, shutdown = 0.0, False
    budget = cfg.power_w * sum(cals) * cfg.t_end_s
    tmax = dict(vessel=T_B, healthy=T_B, domain=T_B)
    hist, traj = [], [[p.copy()] for p in probes]
    for k in range(n_stages):
        shifts, dths, duties, Om_pred = [np.zeros(2) for _ in range(K)], [0.0] * K, [1.0] * K, None
        pfs = list(pf_stage) if staged else list(pt.pf_plan)
        est_probes, est_thetas = [None] * K, [None] * K
        for i in range(K):
            if active[i]: est_probes[i] = probes[i] + rng.normal(0, cfg.pos_sigma_mm, 2)
        for i in range(K):
            if active[i]: est_thetas[i] = theta_cmd[i] + bias[i] + rng.normal(0, cfg.theta_sigma_deg)
        if staged and not active[1] and k == k_intro and not shutdown:
            # --- introduce needle #2 from the observed treatment state --------------------------
            n2_plan = plan_n2_online(pt, cfg, MT, MOm, gain, est_probes[0], est_thetas[0], (n_stages - k) * n_stage)
            n2_plan["stage"] = k
            probes[1] = n2_plan["xy"] + cfg.err_scale * pt.err_vec2          # insertion with its own placement error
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
        hist.append(rec)
        for i in range(K):
            traj[i].append(probes[i].copy())
    met = evaluate(Om, rg)
    met.update(rf_energy_J=energy, budget_J=budget, tmax_vessel=float(tmax["vessel"]),
               tmax_healthy=float(tmax["healthy"]), tmax_domain=float(tmax["domain"]),
               max_om_domain=float(Om.max()), shutdown=shutdown, bary_offset_mm=bary_offset(Om, rg))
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


def run_trial_arms(seed, cfg=None, arms=("fixed", "steer"), needles=1, record=False):
    """Plan (needle #1, and needle #2 + joint powers if needles == 2), then run every named arm
    on the SAME patient.  Returns dict(pt, ranking, ranking2, morph, results={arm: result})."""
    cfg = cfg or Config(); init_norm(cfg)
    pt = make_patient(seed, cfg)
    ranking, morph = plan_probe(pt, cfg)
    ranking2 = plan_two_probes(pt, cfg)[0] if needles == 2 else None
    results = {a: run_named_arm(pt, cfg, a, needles, record) for a in arms}
    return dict(pt=pt, ranking=ranking, ranking2=ranking2, morph=morph, results=results)


def run_trial(seed, cfg=None, record=False):
    """Legacy single-needle helper: fixed vs steer ('adaptive')."""
    o = run_trial_arms(seed, cfg, ("fixed", "steer"), 1, record)
    return o["pt"], o["ranking"], o["morph"], o["results"]["fixed"], o["results"]["steer"]


# ----------------------------------------------------------------------------
# Monte Carlo + statistics
# ----------------------------------------------------------------------------
# Barycentre offset is still computed (metrics['bary_offset_mm']) but is NOT a reported endpoint.
BARY_ENDPOINT = ("bary_offset_mm", "Ablation-barycentre offset (mm)")   # opt-in (--report-bary / --arms configs)
EFFICIENCY_ENDPOINT = ("target_cov_per_kJ", "Target coverage per kJ")   # opt-in (--report-efficiency / --arms configs)
ENDPOINTS = [("tumour_cov", "Tumour coverage"), ("target_cov", "Target (margin) coverage"), ("dice", "Target Dice"),
             ("healthy_dmg", "Mean healthy damage"), ("vessel_dmg", "Mean vessel damage"),
             ("max_nontarget_om", "Max non-target Arrhenius dose"), ("rf_energy_J", "RF energy (J)")]


def _mc_worker(args):
    seed, cfg, needles, arms = args
    o = run_trial_arms(seed, cfg, arms, needles)
    rg = o["pt"].rg
    info = dict(min_tumour_vessel_mm=float(rg.dist_vessel[rg.tumour].min()), tumour_area_px=int(rg.tumour.sum()))
    mets = {}
    for a in arms:
        m = dict(o["results"][a]["metrics"])
        m["target_cov_per_kJ"] = m["target_cov"] / max(m["rf_energy_J"] / 1000.0, 1e-9)   # efficiency: coverage per kJ delivered
        mets[a] = m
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
    return ("fixed", "settings", "steer") if needles == 1 else ("fixed", "settings_n1frozen", "steer_n1frozen", "steer")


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


def print_stratified(res, arms, pairs):
    """Arm means and paired differences in two strata: tumours near / far from the vessel
    (median split of the minimum tumour-vessel distance)."""
    dist = np.array([r[2]["min_tumour_vessel_mm"] for r in res]); med = float(np.median(dist))
    keys = [("target_cov", "Target coverage"), ("healthy_dmg", "Healthy damage"), ("vessel_dmg", "Vessel damage"),
            ("max_nontarget_om", "Max non-target dose")]
    for name, mask in ((f"NEAR vessel (distance <= {med:g} mm)", dist <= med), (f"FAR from vessel (distance > {med:g} mm)", dist > med)):
        sub = [r for r, m in zip(res, mask) if m]
        print(f"\nStratum: {name}, n = {len(sub)}")
        if len(sub) < 3:
            print("  too few patients for statistics"); continue
        print(f"{'':32s}" + "".join(f"{a:>20s}" for a in arms))
        for key, label in keys:
            cells = [f"{np.mean([r[1][a][key] for r in sub]):10.3f}({np.std([r[1][a][key] for r in sub], ddof=1):.3f})" for a in arms]
            print(f"{label:32s}" + "".join(f"{c:>20s}" for c in cells))
        for A, B in pairs:
            d = np.array([r[1][B]["target_cov"] - r[1][A]["target_cov"] for r in sub])
            pv = stats.ttest_rel([r[1][B]["target_cov"] for r in sub], [r[1][A]["target_cov"] for r in sub]).pvalue
            print(f"  target coverage, {B} - {A}: {d.mean():+.3f} (paired t p = {pv:.3g})")


def print_table(rows, n, names=("A", "B"), title=None):
    A, B = names
    print(f"\n{title or 'Monte Carlo matched-pair results'} (n = {n}; diff = {B} - {A})")
    print(f"{'Endpoint':32s}{A:>22s}{B:>22s}{'Diff [95% CI]':>28s}{'p(t)':>10s}{'dz':>7s}{'Holm p':>10s}")
    for r in rows:
        print(f"{r['endpoint']:32s}{r['mean_a']:15.3f}({r['sd_a']:.3f}){r['mean_b']:15.3f}({r['sd_b']:.3f})"
              f"{r['diff']:+9.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]{r['p_t']:10.2e}{r['cohens_dz']:7.2f}{r['p_holm']:10.2e}")


def print_arm_means(res, arms):
    print(f"\nArm means (sd) over n = {len(res)} matched patients")
    print(f"{'Endpoint':32s}" + "".join(f"{a:>20s}" for a in arms))
    for key, label in ENDPOINTS:
        cells = []
        for a in arms:
            v = np.array([r[1][a][key] for r in res]); cells.append(f"{v.mean():10.3f}({v.std(ddof=1) if len(v) > 1 else 0:.3f})")
        print(f"{label:32s}" + "".join(f"{c:>20s}" for c in cells))
    for thr in (0.5, 0.95):                                          # reliability: failure rates
        print(f"{'Tumour cov < ' + str(thr) + ' (fraction)':32s}" +
              "".join(f"{np.mean([r[1][a]['tumour_cov'] < thr for r in res]):>20.2f}" for a in arms))
    print(f"{'Interlock shutdown (fraction)':32s}" + "".join(f"{np.mean([float(r[1][a]['shutdown']) for r in res]):>20.2f}" for a in arms))


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def make_plots(pt, ranking, arms, outdir, ranking2=None, show_bary=False):
    """arms: {arm_name: result}.  One damage-map panel per arm; one treatment-state map per
    controlled arm.  The barycentre star / offset text only appears with show_bary (debug)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    rg = pt.rg; ext = [xs[0], xs[-1], xs[0], xs[-1]]
    tc = np.array([X[rg.tumour].mean(), Y[rg.tumour].mean()])

    def contours(ax):
        ax.contour(X, Y, rg.tumour, [.5], colors="r", linewidths=1.5)
        ax.contour(X, Y, rg.target_full, [.5], colors="orange", linestyles="--")
        ax.contour(X, Y, rg.vessel, [.5], colors="b", linewidths=1.5)
        ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.set_aspect("equal")

    def mark_centres(ax, Om):
        ax.plot(*tc, "rx", ms=9, mew=2)                              # tumour centroid
        if show_bary:
            b = ablation_barycenter(Om)
            if b is not None: ax.plot(*b, "w*", ms=13, mec="k")       # ablation barycentre (debug)

    names = list(arms)
    fig, ax = plt.subplots(1, len(names), figsize=(5.0 * len(names) + 1.6, 5.6), squeeze=False)
    for a_, nm in zip(ax[0], names):
        arm = arms[nm]
        im = a_.imshow(np.log10(arm["Om"] + 1e-3), origin="lower", extent=ext, cmap="inferno", vmin=-3, vmax=2)
        a_.contour(X, Y, arm["Om"] >= 1, [.5], colors="w")
        contours(a_)
        multi = "trajectories" in arm
        for j, tr in enumerate(arm.get("trajectories", [arm["trajectory"]])):
            col = "cm"[j]
            a_.plot(tr[:, 0], tr[:, 1], col + ".-", ms=4)
            ok_ = np.where(np.isfinite(tr[:, 0]))[0]                   # needle #2 may be inserted late (NaN before)
            if ok_.size: a_.plot(*tr[ok_[0]], col + "s")
        if "n2_plan" in arm:                                           # needle #2 chosen online from the observed state
            a_.plot(*pt.xy_plan, "g+", ms=12); a_.plot(*arm["n2_plan"]["xy"], "gx", ms=11, mew=2)
        else:
            for pp in ([pt.xy_plan] + ([pt.xy_plan2] if multi else [])): a_.plot(*pp, "g+", ms=12)
        mark_centres(a_, arm["Om"])
        m = arm["metrics"]
        ttl = f"{nm}\ntumour {m['tumour_cov']:.0%}  target {m['target_cov']:.0%}  Dice {m['dice']:.2f}"
        if show_bary: ttl += f"\nbarycentre offset {m['bary_offset_mm']:.1f} mm"
        a_.set_title(ttl + ("\nINTERLOCK" if m["shutdown"] else ""), fontsize=9)
    fig.colorbar(im, ax=list(ax[0]), label="log10 Arrhenius Ω (white = Ω≥1; x = tumour centroid)", fraction=0.025, pad=0.02)
    fig.savefig(f"{outdir}/final_damage_maps.png", dpi=130, bbox_inches="tight"); plt.close(fig)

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
        for a_ in ax: contours(a_)
        fig.savefig(f"{outdir}/treatment_state_map_{nm}.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # control history (power fraction x duty per stage) for every controlled arm
    ctrl = [nm for nm in names if nm != "fixed" and not nm.endswith("_fixed")]
    if ctrl:
        fig, ax = plt.subplots(1, len(ctrl), figsize=(5.0 * len(ctrl), 3.4), squeeze=False)
        for a_, nm in zip(ax[0], ctrl):
            hist = arms[nm]["history"]; st_ = [h["stage"] for h in hist]
            if "power_fracs" in hist[0]:
                for i in range(len(hist[0]["power_fracs"])):
                    a_.step(st_, [h["power_fracs"][i] * h["duties"][i] for h in hist], where="mid", label=f"needle {i+1}")
            else:
                a_.step(st_, [h["power_frac"] * h["duty"] for h in hist], where="mid", label="needle 1")
            a_.set_ylim(-0.05, 1.05); a_.set_xlabel("stage"); a_.set_ylabel("effective power fraction (pf x duty)")
            a_.set_title(nm, fontsize=9); a_.legend(fontsize=7)
        fig.savefig(f"{outdir}/control_history.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([f"#{i+1} {c['id']} ({c['name']})" for i, c in enumerate(ranking)][::-1], [c["confirmed"] for c in ranking][::-1])
    ax.set_xlabel("Confirmed objective"); ax.set_title("Top geometries after exact confirmation (needle #1)")
    fig.savefig(f"{outdir}/probe_candidates.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    if ranking2:
        best = ranking2[0]
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw=dict(wspace=0.85))
        im = ax[0].imshow(np.log10(best["Om_pred"] + 1e-3), origin="lower", extent=ext, cmap="inferno", vmin=-3, vmax=2)
        ax[0].contour(X, Y, best["Om_pred"] >= 1, [.5], colors="w"); contours(ax[0])
        ax[0].plot(*pt.xy_plan, "g+", ms=14, mew=2); ax[0].plot(*pt.xy_plan2, "gx", ms=12, mew=2)
        mark_centres(ax[0], best["Om_pred"])
        ttl = f"Planned 2-needle ablation (nominal model)\npower fractions {best['pf']}"
        if show_bary: ttl += f"  barycentre offset {best['bary_offset']:.1f} mm"
        ax[0].set_title(ttl)
        fig.colorbar(im, ax=ax[0], label="log10 Ω", fraction=0.046, pad=0.04)
        ax[1].barh([f"#{i+1} {c['id']} {c['name']} pf={c['pf']}" for i, c in enumerate(ranking2)][::-1],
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
    cfg.err_scale = getattr(a, "err_scale", cfg.err_scale)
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
    return cfg


def add_common(p):
    p.add_argument("--organ", default="liver", choices=sorted(ORGANS))
    p.add_argument("--gauge", type=int, default=14, choices=sorted(GAUGE_OD_MM), help="needle gauge (G)")
    p.add_argument("--power", type=float, default=20.0, help="antenna power [W] (per needle)")
    p.add_argument("--time", type=float, default=120.0, help="ablation time [s]")
    p.add_argument("--needles", type=int, default=1, choices=(1, 2), help="1 = single needle, 2 = sequential two-needle planning + control")
    p.add_argument("--arms", default=None, help="comma-separated control arms (1 needle: fixed,settings,steer; "
                   "2 needles: fixed,settings,settings_n1frozen,steer_n1frozen,steer and single_<arm>)")
    p.add_argument("--power-levels", dest="power_levels", default=None, help="controller power fractions, e.g. 0,0.25,0.5,0.75,1")
    p.add_argument("--dwell", dest="dwell", action=argparse.BooleanOptionalAction, default=None, help="per-stage duty-cycle control (default: on)")
    p.add_argument("--freeze-n1-power", dest="freeze_n1_power", action=argparse.BooleanOptionalAction, default=None,
                   help="*_n1frozen arms: also hold needle #1 at its planned power (default: on)")
    p.add_argument("--lam-bary", dest="lam_bary", type=float, default=0.0, help="two-needle planner: penalty per mm of barycentre offset (default 0 = off)")
    p.add_argument("--min-sep", dest="min_sep", type=float, default=6.0, help="two-needle: minimum needle-to-needle distance [mm]")
    p.add_argument("--show-bary", dest="show_bary", action="store_true", help="debug: show barycentre markers / offsets")
    p.add_argument("--report-bary", dest="report_bary", action="store_true", help="include the barycentre offset among the reported endpoints (automatic with --arms configs)")
    p.add_argument("--n2-intro", dest="n2_intro", type=float, default=30.0, help="n2_adaptive: time [s] at which needle #2 is introduced (or use n2_adaptive@S)")
    p.add_argument("--err-scale", dest="err_scale", type=float, default=1.0, help="multiplier on all needle placement errors (robustness to navigation error)")


def parse_arms(spec, needles):
    """'configs' expands to the four needle configurations; 'n2_adaptive@S' sets the introduction time."""
    valid = valid_arms(needles)
    if spec and spec.strip() == "configs":
        spec = ",".join(CONFIG_ARMS)
    arms = []
    for x in (spec.split(",") if spec else default_arms(needles)):
        x = {"adaptive": "steer", "single_adaptive": "single_steer"}.get(x.strip(), x.strip())
        base, at, val = x.partition("@")
        try: ok = base in valid and (not at or (base == "n2_adaptive" and float(val) >= 0))
        except ValueError: ok = False
        if x and not ok: sys.exit(f"unknown arm '{x}' for --needles {needles}; valid: {valid} (n2_adaptive@<seconds> allowed)")
        if x and x not in arms: arms.append(x)
    return arms


def parse_pairs(spec, arms):
    if spec:
        pairs = []
        for tok in spec.split(","):
            try: A, B = [x.strip() for x in tok.split(":")]
            except ValueError: sys.exit("--compare expects pairs like settings:steer,fixed:settings")
            A, B = ({"adaptive": "steer"}.get(A, A), {"adaptive": "steer"}.get(B, B))
            if A not in arms or B not in arms: sys.exit(f"--compare arms must be among --arms {arms}")
            pairs.append((A, B))
        return pairs
    if list(arms) == list(CONFIG_ARMS):                              # 1->2 (2nd needle), 2->3 (adaptive intro), 3->4 (flexibility)
        return [(arms[i], arms[i + 1]) for i in range(len(arms) - 1)]
    pairs = [(arms[0], b) for b in arms[1:]]
    if "settings" in arms and "steer" in arms and ("settings", "steer") not in pairs:
        pairs.append(("settings", "steer"))
    return pairs


def _fmt_metrics(m, show_bary=False):
    return ", ".join(f"{k}={m[k]:.3f}" if isinstance(m[k], float) else f"{k}={m[k]}"
                     for k in m if show_bary or k != "bary_offset_mm")


def cmd_demo(a):
    if a.arms and a.arms.strip() == "configs": a.needles = 2
    cfg = cfg_from_args(a); arms = parse_arms(a.arms, a.needles)
    o = run_trial_arms(a.seed, cfg, arms, a.needles, record=a.plots)
    pt, morph, r1, r2 = o["pt"], o["morph"], o["ranking"], o["ranking2"]
    print(f"Patient seed {a.seed}: tumour semi-axes ≈ {morph['semi_axes_mm'].round(1)} mm, "
          f"major axis {morph['major_angle_deg']:.0f}°, circularity {morph['circularity']:.2f}")
    print(f"Needle #1: {r1[0]['id']} ({r1[0]['name']}) at {pt.xy_plan.round(1)}; placement error {np.linalg.norm(pt.err_vec):.2f} mm, "
          f"AOA bias {pt.aoa_bias:+.1f}°, power cal x{pt.cal:.2f}")
    if a.needles == 2:
        print(f"Needle #2: {r2[0]['id']} ({r2[0]['name']}) at {pt.xy_plan2.round(1)}; placement error {np.linalg.norm(pt.err_vec2):.2f} mm, "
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
        make_plots(pt, r1, o["results"], a.out, ranking2=r2, show_bary=a.show_bary); print(f"\nPlots written to {a.out}/")


def cmd_analyze(a):
    cfg = cfg_from_args(a); init_norm(cfg); pt = make_patient(a.seed, cfg)
    m = morphology(pt.rg.tumour)
    print("Tumour morphology:")
    for k in ("centroid", "eigvals", "semi_axes_mm", "major_angle_deg", "area_mm2", "perimeter_mm", "circularity", "curvature_mean", "curvature_max"):
        print(f"  {k}: {np.round(m[k], 3)}")
    print("Vital-structure quantification (r = 10 mm):")
    print(json.dumps(quantify_vitals(pt.rg, pt.rg.tumour, pt.rg.vessel), indent=2))


def cmd_mc(a):
    preset = bool(a.arms and a.arms.strip() == "configs")
    if preset: a.needles = 2
    cfg = cfg_from_args(a); arms = parse_arms(a.arms, a.needles); pairs = parse_pairs(a.compare, arms)
    if (a.report_bary or preset) and BARY_ENDPOINT not in ENDPOINTS: ENDPOINTS.append(BARY_ENDPOINT)
    if (a.report_efficiency or preset) and EFFICIENCY_ENDPOINT not in ENDPOINTS: ENDPOINTS.append(EFFICIENCY_ENDPOINT)
    ni_pairs = parse_pairs(a.ni, arms) if a.ni else []
    print(f"Arms: {', '.join(arms)}")
    res = monte_carlo(a.n, a.jobs, cfg, needles=a.needles, arms=arms)
    os.makedirs(a.out, exist_ok=True)
    print_arm_means(res, arms)
    for A, B in pairs:
        rows = compare_arms(res, A, B)
        print_table(rows, a.n, names=(A, B), title=f"{B} vs {A}")
        with open(f"{a.out}/montecarlo_{A}_vs_{B}.json", "w") as f: json.dump(rows, f, indent=2, default=float)
    for A, B in ni_pairs:
        rows = noninferiority(res, A, B, a.ni_margin)
        print_noninferiority(rows, A, B, a.n)
        with open(f"{a.out}/noninferiority_{A}_vs_{B}.json", "w") as f: json.dump(rows, f, indent=2, default=float)
    if a.stratify:
        print_stratified(res, arms, pairs)
    with open(f"{a.out}/montecarlo_trials.json", "w") as f:
        json.dump([dict(seed=s_, patient=info, **{"arm_" + k: v for k, v in mm.items()}) for s_, mm, info in res],
                  f, indent=1, default=float)
    print(f"\nSaved to {a.out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("demo"); d.add_argument("--seed", type=int, default=29); d.add_argument("--plots", action="store_true"); d.add_argument("--out", default="mwa_test_out"); add_common(d); d.set_defaults(f=cmd_demo)
    m = sp.add_parser("montecarlo"); m.add_argument("--n", type=int, default=40); m.add_argument("--jobs", type=int, default=1); m.add_argument("--out", default="mwa_test_out")
    m.add_argument("--ni", default=None, help="non-inferiority tests 'A:B' (is A non-inferior to B), comma-separated, e.g. n2_adaptive:steer")
    m.add_argument("--ni-margin", dest="ni_margin", type=float, default=0.05, help="non-inferiority margin on coverage / Dice (absolute; default 0.05)")
    m.add_argument("--stratify", action="store_true", help="also report near / far-from-vessel strata")
    m.add_argument("--report-efficiency", dest="report_efficiency", action="store_true", help="include target coverage per kJ among the endpoints (automatic with --arms configs)")
    m.add_argument("--compare", default=None, help="matched-pair comparisons, e.g. settings:steer,fixed:settings (default: every arm vs the first, plus settings:steer)"); add_common(m); m.set_defaults(f=cmd_mc)
    n = sp.add_parser("analyze"); n.add_argument("--seed", type=int, default=1); add_common(n); n.set_defaults(f=cmd_analyze)
    args = ap.parse_args(); args.f(args)
