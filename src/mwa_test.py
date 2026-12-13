#!/usr/bin/env python3
"""
MWA_TEST - patient-specific, anatomy-aware, closed-loop microwave ablation (MWA)
research simulator.  (2-D reference implementation of the workflow in the slides.)
!! RESEARCH SOFTWARE - synthetic 2-D physics, NOT validated, NOT for clinical use. !!
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import Counter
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
LN_A, EA, R_GAS = np.log(7.39e39), 2.577e5, 8.314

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
    band_mm: float = 8.0
    active_len_mm: float = 20.0
    # sensing
    sigma_T: float = 2.0
    pos_sigma_mm: float = 0.6
    theta_sigma_deg: float = 3.0
    exec_sigma_mm: float = 0.3
    # safety
    vessel_T_limit: float = 50.0
    nontarget_om_limit: float = 3.0
    interlock_om: float = 8.0
    # controller cost weights
    w_tumour: float = 3.0
    w_margin: float = 1.5
    w_healthy: float = 2.5
    w_vessel: float = 4.0
    w_energy: float = 0.15
    w_approach: float = 1.0
    # planner
    coarse_dose_K: float = 90.0
    min_vessel_dist_mm: float = 3.0
    top_k_exact: int = 12
    # two-needle planning / control
    min_needle_sep_mm: float = 6.0
    power_grid: tuple = (0.25, 0.5, 1.0)
    lam_bary: float = 0.0
    lam_energy: float = 3.0
    coord_sweeps: int = 1
    # controller settings (power / dwell)
    control_power_levels: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    duty_levels: tuple = (0.25, 0.5, 0.75, 1.0)
    allow_dwell: bool = True
    freeze_n1_power: bool = True
    n2_intro_s: float = 30.0
    err_scale: float = 1.0
    n1_placement: str = "random"
    n1_alt_names: tuple = ("CENTRAL", "CENTRAL_MINOR", "ECCENTRIC_50", "ECCENTRIC_75", "BOUNDARY")
    n1_ecc_min_mm: float = 4.0


G_VOL = None


def pattern(px, py, theta_deg):
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    u = (X - px) * c + (Y - py) * s
    v = -(X - px) * s + (Y - py) * c
    r = np.sqrt((u / AX) ** 2 + (v / AY) ** 2)
    return np.exp(-r / DELTA_MM) / (r ** 2 + R0_MM ** 2)


def init_norm(cfg: Config):
    global G_VOL, BASE, R0_MM
    if cfg.organ not in ORGANS:
        raise ValueError(f"organ must be one of {sorted(ORGANS)}")
    if cfg.gauge not in GAUGE_OD_MM:
        raise ValueError(f"gauge must be one of {sorted(GAUGE_OD_MM)}")
    BASE = {**ORGANS[cfg.organ], 2: _VESSEL}
    R0_MM = R0_PER_OD * GAUGE_OD_MM[cfg.gauge]
    G_VOL = pattern(0, 0, 0).sum() * DA * (cfg.active_len_mm * 1e-3)


def sar_field(sigma_eff, rho, probe, theta, P_w):
    E2 = P_w * pattern(probe[0], probe[1], theta) / (G_VOL * SIGMA_REF)
    return sigma_eff * E2 / rho


# ----------------------------------------------------------------------------
# Tissue properties
# ----------------------------------------------------------------------------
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

GAUGE_OD_MM = {11: 3.05, 12: 2.77, 13: 2.41, 14: 2.11, 15: 1.83, 16: 1.65, 17: 1.47}
R0_PER_OD = 4.0 / 2.11


def vessel_perfusion_from_flow(D_mm, u_ms=0.10, L_mm=25.0, w_cap=0.30):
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
    dmg = 1.0 - np.exp(-Om)
    sigma_eff = pr.sigma * (1.0 - 0.5 * dmg * pr.not_vessel)
    Q = sigma_eff * sar_unit * rho_sar_scale
    Tp = np.pad(T, 1, constant_values=T_B)
    lap = (pr.ke * (Tp[1:-1, 2:] - T) + pr.kw_ * (Tp[1:-1, :-2] - T)
           + pr.kn * (Tp[2:, 1:-1] - T) + pr.ks * (Tp[:-2, 1:-1] - T)) / DX ** 2
    w_eff = pr.w * np.where(pr.vessel, 1.0, 1.0 - dmg)
    perf = RHO_B * C_B * w_eff * (T_B - T)
    Tn = np.minimum(T + DT * (lap + perf + Q) / pr.rhoc, 100.0)
    return Tn, Om + DT * arrhenius_rate(Tn)


def advance(T, Om, pr, probe, theta, P_w, n, gain=1.0, duty=1.0, n_stage=10):
    pat = pattern(probe[0], probe[1], theta) / (G_VOL * SIGMA_REF)
    scale = P_w * gain
    n_on = n_stage if duty >= 1.0 else int(round(duty * n_stage))
    for j in range(n):
        T, Om = step(T, Om, pr, pat, scale if (j % n_stage) < n_on else 0.0)
    return T, Om


def pattern_multi(probes, thetas, powers_w):
    pat = np.zeros((N, N))
    for p, th, P in zip(probes, thetas, powers_w):
        if P > 0:
            pat += P * pattern(p[0], p[1], th)
    return pat / (G_VOL * SIGMA_REF)


def stage_patterns(probes, thetas, powers_w, duties, n_stage):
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
    K = len(probes)
    duty = [1.0] * K if duty is None else ([duty] * K if np.isscalar(duty) else list(duty))
    pats = stage_patterns(probes, thetas, np.asarray(powers_w, float) * gain, duty, n_stage)
    for j in range(n):
        T, Om = step(T, Om, pr, pats[j % n_stage], 1.0)
    return T, Om
def ablation_barycenter(Om, weight=True):
    abl = Om >= 1.0
    if not abl.any():
        return None
    if weight:
        w = (1.0 - np.exp(-Om))[abl]
        return np.array([np.average(X[abl], weights=w), np.average(Y[abl], weights=w)])
    return np.array([X[abl].mean(), Y[abl].mean()])


def ideal_centre(rg):
    return np.array([X[rg.target_eval].mean(), Y[rg.target_eval].mean()])


def bary_offset(Om, rg, none_value=30.0, ref="tumour"):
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
    plant: Props
    nominal: Props
    cal: float
    aoa_bias: float
    err_vec: np.ndarray
    geom: dict = field(default_factory=dict)
    xy_plan: np.ndarray = None
    theta_plan: float = 0.0
    probe_start: np.ndarray = None
    xy_plan2: np.ndarray = None
    theta_plan2: float = 0.0
    probe_start2: np.ndarray = None
    pf_plan: tuple = (1.0, 1.0)
    err_vec2: np.ndarray = None
    aoa_bias2: float = 0.0
    cal2: float = 1.0
    n1_id: str = ""
    n1_name: str = ""
    n2_name: str = ""
    n1_bary_pred: float = float("nan")
    n1_bary_xy: np.ndarray = None
    target_shift_mm: float = 0.0


def make_patient(seed: int, cfg: Config) -> Patient:
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(9, 13), rng.uniform(6, 9)
    rot = np.deg2rad(rng.uniform(0, 360))
    c0 = rng.uniform(-4, 4, 2)
    xr = (X - c0[0]) * np.cos(rot) + (Y - c0[1]) * np.sin(rot)
    yr = -(X - c0[0]) * np.sin(rot) + (Y - c0[1]) * np.cos(rot)
    tumour = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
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
    r2 = np.random.default_rng(20_000 + seed)
    mag2, ang2 = r2.uniform(3, 8), np.deg2rad(r2.uniform(0, 360))
    pt.err_vec2 = mag2 * np.array([np.cos(ang2), np.sin(ang2)])
    pt.aoa_bias2, pt.cal2 = r2.uniform(-10, 10), r2.uniform(.85, 1.15)
    return pt


# ----------------------------------------------------------------------------
# Tumour morphology and vital-structure quantification
# ----------------------------------------------------------------------------
def morphology(mask):
    pts = np.c_[X[mask], Y[mask]]
    V = mask.sum() * DA * 1e6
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
    for cd in cands:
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
    for cd in cands:
        sar = sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], cfg.power_w)
        dose = sar * cfg.t_end_s / nom.c
        hit = dose >= cfg.coarse_dose_K
        cd["coarse"] = float(hit[rg.tumour].mean() + hit[rg.target_eval].mean()
                             - hit[rg.band].mean() - 2 * hit[rg.vessel_ring].mean())
    top = sorted(cands, key=lambda d: -d["coarse"])[:cfg.top_k_exact]
    n = int(cfg.t_end_s / DT)
    for cd in top:
        T, Om = advance(np.full((N, N), T_B), np.zeros((N, N)), nom, cd["xy"], cd["theta"], cfg.power_w, n)
        cd["metrics"] = evaluate(Om, rg); cd["confirmed"] = objective(cd["metrics"])
    top.sort(key=lambda d: -d["confirmed"])
    best = top[0]
    ideal = ideal_centre(rg)
    chosen = best if cfg.n1_placement == "planned" else _pick_alternative_n1(pt, cfg, cands, top, nom, ideal)
    pt.xy_plan, pt.theta_plan = chosen["xy"].copy(), chosen["theta"]
    pt.probe_start = chosen["xy"] + cfg.err_scale * pt.err_vec
    pt.n1_id, pt.n1_name = chosen.get("id", ""), chosen["name"]
    _, Om1 = advance(np.full((N, N), T_B), np.zeros((N, N)), nom, pt.xy_plan, pt.theta_plan, cfg.power_w, n)
    b1 = ablation_barycenter(Om1)
    pt.n1_bary_xy = None if b1 is None else b1
    pt.n1_bary_pred = 30.0 if b1 is None else float(np.linalg.norm(b1 - ideal))
    pt.target_shift_mm = float(np.linalg.norm(ideal - np.array([X[rg.tumour].mean(), Y[rg.tumour].mean()])))
    return top, morph


def _pick_alternative_n1(pt, cfg, cands, top, nom, ideal):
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
    if pt.xy_plan is None:
        plan_probe(pt, cfg)
    rg, nom = pt.rg, pt.nominal
    p1, th1 = pt.xy_plan.copy(), pt.theta_plan
    cands, morph = generate_candidates(pt, cfg)
    cands = [c for c in cands if np.linalg.norm(c["xy"] - p1) >= cfg.min_needle_sep_mm]
    n = int(cfg.t_end_s / DT)
    sar1 = sar_field(nom.sigma, nom.rho, p1, th1, cfg.power_w)
    for cd in cands:
        sar = sar1 + sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], cfg.power_w)
        hit = sar * cfg.t_end_s / nom.c >= cfg.coarse_dose_K
        off = 0.0
        if cfg.lam_bary > 0:
            b = ablation_barycenter(hit.astype(float))
            off = 30.0 if b is None else float(np.linalg.norm(b - morph["centroid"]))
        cd["coarse"] = float(hit[rg.tumour].mean() + hit[rg.target_eval].mean()
                             - hit[rg.band].mean() - 2 * hit[rg.vessel_ring].mean() - 0.02 * cfg.lam_bary * off)
    top = sorted(cands, key=lambda d: -d["coarse"])[:cfg.top_k_exact]
    T0, Om0 = np.full((N, N), T_B), np.zeros((N, N))
    for cd in top:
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
                    score -= 50.0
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
    rg, nom = pt.rg, pt.nominal
    cands, _morph = generate_candidates(pt, cfg)
    cands = [c for c in cands if np.linalg.norm(c["xy"] - est_p1) >= cfg.min_needle_sep_mm]
    if not cands:
        return dict(xy=pt.xy_plan2.copy(), theta=pt.theta_plan2, pf=tuple(pt.pf_plan), id="offline", name="OFFLINE", score=np.nan)
    t_rem, P_eff, done = n_rem * DT, cfg.power_w * gain, MOm >= 1.0
    sar1 = sar_field(nom.sigma, nom.rho, est_p1, est_th1, P_eff)
    for cd in cands:
        hit = (sar1 + sar_field(nom.sigma, nom.rho, cd["xy"], cd["theta"], P_eff)) * t_rem / nom.c >= cfg.coarse_dose_K
        tot, new = hit | done, hit & ~done
        cd["coarse"] = float(tot[rg.tumour].mean() + tot[rg.target_eval].mean()
                             - new[rg.band].mean() - 2 * new[rg.vessel_ring].mean())
    if rng is not None:
        pool = [c for c in cands if c["name"] in cfg.n1_alt_names] or cands
        top = [pool[int(rng.integers(len(pool)))]]
    else:
        top = sorted(cands, key=lambda d: -d["coarse"])[:cfg.top_k_exact]
    best = None
    for cd in top:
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
    ep = np.atleast_2d(est_probe)
    r = np.min([np.hypot(X - q[0], Y - q[1]) for q in ep], axis=0)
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
        J += 5.0
    return J


# ----------------------------------------------------------------------------
# Control arms
# ----------------------------------------------------------------------------
ARMS_1 = ("fixed", "settings", "suggested_repositioning")
ARMS_2 = ("fixed", "settings", "settings_n1frozen", "suggested_repositioning_n1frozen", "suggested_repositioning",
          "n2_repositioning", "n2_random")
STAGED_ARMS = ("n2_repositioning", "n2_random")
_ARM_OFFSET = dict(fixed=0, suggested_repositioning=1, settings=2, settings_n1frozen=3,
                   suggested_repositioning_n1frozen=4, n2_repositioning=5, n2_random=6)
CONFIG_ARMS = ("single_fixed", "fixed", "n2_repositioning", "suggested_repositioning")
LEGACY_ARMS = dict(steer="suggested_repositioning", adaptive="suggested_repositioning",
                   steer_n1frozen="suggested_repositioning_n1frozen", n2_adaptive="n2_repositioning")


def canon_arm(x):
    x = x.strip(); pre = "single_" if x.startswith("single_") else ""
    base, at, val = x[len(pre):].partition("@")
    return pre + LEGACY_ARMS.get(base, base) + at + val


@dataclass
class Controls:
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
    ctl = ctl or Controls(allow_dwell=False, freeze_pose=(False,), freeze_power=(False,))
    rg, nom = pt.rg, pt.nominal
    unc = rg.target_eval & ((1 - np.exp(-MOm)) < 0.632)

    def tumour_dist(p):
        ix = int(round((p[0] - xs[0]) / DX_MM)); iy = int(round((p[1] - xs[0]) / DX_MM))
        if not (0 <= ix < N and 0 <= iy < N): return None, None
        return rg.dist_tumour[iy, ix], rg.dist_vessel[iy, ix]

    can_move = ctl.can_move(0)
    cur_d, _ = tumour_dist(est_probe)
    recovery = cur_d is None or cur_d > cfg.margin_mm
    allowed_d = cfg.margin_mm if cur_d is None else max(cfg.margin_mm, cur_d)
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
            approach = 0.0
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
        for pf in levels:
            if pf <= 0: continue
            for duty in cfg.duty_levels:
                if duty >= 1.0: continue
                J, Om = evaluate_action(newp, dth, pf, duty, approach)
                if np.isfinite(J) and J < best[0]: best = (J, (s, dth, pf, duty), Om)
    return best[1], best[2]


def _dist_at(rg, p):
    ix = int(round((p[0] - xs[0]) / DX_MM)); iy = int(round((p[1] - xs[0]) / DX_MM))
    if not (0 <= ix < N and 0 <= iy < N):
        return None, None
    return rg.dist_tumour[iy, ix], rg.dist_vessel[iy, ix]


def choose_action_multi(MT, MOm, est_probes, est_thetas, gain, pt, cfg, energy_left_frac, pf_prev, duty_prev, ctl):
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
                continue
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
                        continue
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
                for pf in levels:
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
    path_mm, ang_deg = 0.0, 0.0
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
        est_probe = probe + rng.normal(0, cfg.pos_sigma_mm, 2)
        est_theta = theta_act + rng.normal(0, cfg.theta_sigma_deg)
        P_true = cfg.power_w * pt.cal * pf
        pat = pattern(probe[0], probe[1], theta_act) / (G_VOL * SIGMA_REF)
        n_on = int(round(duty * n_stage))
        dOm_th, Tm = np.zeros((N, N)), None
        for jj in range(n_stage):
            T, Om = step(T, Om, plant, pat, P_true if jj < n_on else 0.0)
            Tm = ndi.gaussian_filter(T + rng.normal(0, cfg.sigma_T, T.shape), 1.0)
            dOm_th += DT * arrhenius_rate(Tm)
            tmax["vessel"] = max(tmax["vessel"], T[rg.vessel_ring].max())
            tmax["healthy"] = max(tmax["healthy"], T[rg.nontarget].max())
            tmax["domain"] = max(tmax["domain"], T.max())
        energy += P_true * n_on * DT
        Om_th = MOm + dOm_th
        rec = dict(stage=k, probe=probe.copy(), power_frac=pf, duty=duty, shift=shift.copy(), energy_J=energy)
        if ctl is not None:
            Te, Oe = advance(MT, MOm, nom, est_probe, est_theta, cfg.power_w * pf, n_stage, gain, duty, n_stage)
            ann = (np.hypot(X - est_probe[0], Y - est_probe[1]) > 3) & (np.hypot(X - est_probe[0], Y - est_probe[1]) < 9) & ~rg.vessel
            dm, de = (Tm - MT)[ann].mean(), (Te - MT)[ann].mean()
            if de > 1.5:
                gain = float(np.clip(gain * np.clip(dm / de, .5, 2.0) ** 0.5, 0.5, 2.0))
            MT, MOm, c_th, c_em = fuse(Tm, Om_th, Te, Oe, est_probe, rg)
            dis = np.abs((1 - np.exp(-Om_th)) - (1 - np.exp(-Oe))) > 0.4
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
            shutdown = True; rec["interlock"] = True
        b_ = ablation_barycenter(Om); rec["bary_xy"] = None if b_ is None else b_.copy()
        hist.append(rec); trajectory.append(probe.copy())
    met = evaluate(Om, rg)
    met.update(mw_energy_J=energy, budget_J=budget, tmax_vessel=float(tmax["vessel"]),
               tmax_healthy=float(tmax["healthy"]), tmax_domain=float(tmax["domain"]),
               max_om_domain=float(Om.max()), shutdown=shutdown, bary_offset_mm=bary_offset(Om, rg),
               bary_offset_target_mm=bary_offset(Om, rg, ref="target"), shift_mm_total=path_mm, angle_change_deg_total=ang_deg)
    return dict(metrics=met, T=T, Om=Om, history=hist, trajectory=np.array(trajectory))

def run_arm_multi(pt: Patient, cfg: Config, mode: str, record=False):
    mode = canon_arm(mode)
    base, _, intro_txt = mode.partition("@")
    assert base in ARMS_2, f"two-needle arms: {ARMS_2}"
    staged = base in STAGED_ARMS
    K = 2
    ctl = None if staged else controls_for(base, cfg, K)
    intro_s = float(intro_txt) if intro_txt else cfg.n2_intro_s
    k_intro = int(round(intro_s / cfg.stage_s))
    rng = np.random.default_rng(30_000 + pt.seed + _ARM_OFFSET[base] + (int(round(intro_s)) if staged else 0))
    rg, plant, nom = pt.rg, pt.plant, pt.nominal
    n_stage, n_stages = int(cfg.stage_s / DT), int(cfg.t_end_s / cfg.stage_s)
    active = [True, not staged]
    probes = [pt.probe_start.copy(), pt.probe_start2.copy() if not staged else np.full(2, np.nan)]
    theta_cmd = [pt.theta_plan, pt.theta_plan2 if not staged else np.nan]
    bias, cals = [pt.aoa_bias, pt.aoa_bias2], [pt.cal, pt.cal2]
    pf_prev, duty_prev = list(pt.pf_plan), [1.0] * K
    pf_stage, n2_plan = [1.0, 0.0], None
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
            n2_plan = plan_n2_online(pt, cfg, MT, MOm, gain, est_probes[0], est_thetas[0], (n_stages - k) * n_stage,
                                     rng=np.random.default_rng(50_000 + pt.seed) if base == "n2_random" else None)
            n2_plan["stage"] = k
            probes[1] = n2_plan["xy"] + cfg.err_scale * pt.err_vec2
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
        est_probes = [probes[i] + rng.normal(0, cfg.pos_sigma_mm, 2) if active[i] else None for i in range(K)]
        est_thetas = [theta_act[i] + rng.normal(0, cfg.theta_sigma_deg) if active[i] else None for i in range(K)]
        P_true = [cfg.power_w * cals[i] * pfs[i] if active[i] else 0.0 for i in range(K)]
        pats = stage_patterns(probes, theta_act, P_true, duties, n_stage)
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
        if ctl is not None or staged:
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
    met.update(mw_energy_J=energy, budget_J=budget, tmax_vessel=float(tmax["vessel"]),
               tmax_healthy=float(tmax["healthy"]), tmax_domain=float(tmax["domain"]),
               max_om_domain=float(Om.max()), shutdown=shutdown, bary_offset_mm=bary_offset(Om, rg),
               bary_offset_target_mm=bary_offset(Om, rg, ref="target"), shift_mm_total=path_mm, angle_change_deg_total=ang_deg)
    if staged:
        met["n2_intro_s"] = float(n2_plan["stage"] * cfg.stage_s) if n2_plan is not None else float("nan")
    trajs = [np.array(t) for t in traj]
    out = dict(metrics=met, T=T, Om=Om, history=hist, trajectory=trajs[0], trajectories=trajs)
    if n2_plan is not None:
        out["n2_plan"] = n2_plan
    return out


def valid_arms(needles):
    return list(ARMS_1) if needles == 1 else list(ARMS_2) + ["single_" + a for a in ARMS_1]


def run_named_arm(pt, cfg, arm, needles, record=False):
    if arm.startswith("single_"):
        return run_arm(pt, cfg, arm[len("single_"):], record)
    return (run_arm if needles == 1 else run_arm_multi)(pt, cfg, arm, record)


def parse_arms(spec, needles):
    valid = valid_arms(needles)
    toks = []
    for x in (spec.split(",") if spec else ("fixed", "settings", "suggested_repositioning")):
        x = x.strip()
        toks += list(CONFIG_ARMS) if x == "configs" else [x]
    arms = []
    for x in toks:
        x = canon_arm(x)
        base, at, val = x.partition("@")
        try:
            ok = base in valid and (not at or (base in STAGED_ARMS and float(val) >= 0))
        except ValueError:
            ok = False
        if x and not ok:
            sys.exit(f"unknown arm '{x}' for --needles {needles}; valid: {valid}")
        if x and x not in arms:
            arms.append(x)
    return arms


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
COV_COLOURS = ["#f2f2f2", "#b2abd2", "#fdb863", "#a6dba0", "#d7191c", "#1b7837"]
COV_LABELS = ["outside the target", "collateral ablation (healthy tissue)", "margin missed", "margin covered", "tumour missed", "tumour covered"]
NEEDLE_COLOURS = ["#111111", "#e6007e"]


def coverage_image(rg, Om):
    abl = Om >= 1.0
    img = np.zeros((N, N), int)
    img[abl & ~rg.target_full & ~rg.vessel_ring] = 1
    marg = rg.target_eval & ~rg.tumour
    img[marg & ~abl] = 2
    img[marg & abl] = 3
    img[rg.tumour & ~abl] = 4
    img[rg.tumour & abl] = 5
    return img


def make_plots(pt, ranking, arms, outdir, ranking2=None, show_bary=False, stage_s=10.0):
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    os.makedirs(outdir, exist_ok=True)
    rg = pt.rg
    ext = [xs[0], xs[-1], xs[0], xs[-1]]
    cmap = ListedColormap(COV_COLOURS)
    ideal = ideal_centre(rg)
    names = list(arms)
    ref = names[0]
    halo = lambda w=2.5: [pe.withStroke(linewidth=w, foreground="white")]

    def outlines(ax, Om=None):
        ax.contour(X, Y, rg.vessel, [0.5], colors="#08519c", linewidths=1.8)
        ax.contour(X, Y, rg.target_full, [0.5], colors="#444444", linestyles="--", linewidths=1.0)
        if Om is not None:
            ax.contour(X, Y, Om >= 1, [0.5], colors="k", linewidths=1.4)
        ax.set_xlim(-30, 30)
        ax.set_ylim(-30, 30)
        ax.set_aspect("equal")

    def needles(ax, trs, labels=True):
        for j, tr in enumerate(trs):
            tr = np.asarray(tr, float)
            tr = tr[np.isfinite(tr[:, 0])]
            if not len(tr):
                continue
            col = NEEDLE_COLOURS[j]
            ax.plot(tr[:, 0], tr[:, 1], "-", color=col, lw=3.5, solid_capstyle="round", path_effects=halo(6.5), zorder=5)
            ax.plot(*tr[0], "o", ms=10, mfc=col, mec="white", mew=2, zorder=6)
            if len(tr) > 1 and np.linalg.norm(tr[-1] - tr[0]) > 0.3:
                ax.plot(*tr[-1], "D", ms=7, mfc="white", mec=col, mew=2, zorder=6)
            if labels:
                ax.annotate(f"N{j + 1}", tr[0], textcoords="offset points", xytext=(7, 7), fontsize=8, fontweight="bold",
                            color=col, path_effects=halo(), zorder=7)

    handles = [Patch(fc=c, ec="0.5", label=l) for c, l in zip(COV_COLOURS, COV_LABELS)] + [
        Line2D([], [], color="k", lw=3.5, label="needle path"),
        Line2D([], [], marker="o", color="k", ls="", mec="white", ms=9, label="insertion"),
        Line2D([], [], marker="D", color="k", mfc="white", ls="", ms=7, label="final pose"),
        Line2D([], [], color="#08519c", lw=1.8, label="vessel"),
        Line2D([], [], color="#444444", ls="--", label="margin limit"),
        Line2D([], [], color="k", lw=1.4, label="ablation boundary (Omega >= 1)")
    ]

    fig, ax = plt.subplots(1, len(names), figsize=(4.6 * len(names) + 0.4, 5.4), squeeze=False)
    mr = arms[ref]["metrics"]
    for a_, nm in zip(ax[0], names):
        arm = arms[nm]
        m = arm["metrics"]
        a_.imshow(coverage_image(rg, arm["Om"]), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        outlines(a_, arm["Om"])
        needles(a_, arm.get("trajectories", [arm["trajectory"]]))
        if show_bary:
            b = ablation_barycenter(arm["Om"])
            a_.plot(*ideal, "kd", ms=6)
            if b is not None:
                a_.plot(*b, "w*", ms=13, mec="k", zorder=8)
        lines = [f"margin {m['target_cov']:.0%} | tumour {m['tumour_cov']:.0%} | MW {m['mw_energy_J'] / 1000:.2f} kJ"]
        lines.append("reference arm" if nm == ref else
                     f"vs {textwrap.shorten(ref, 24)}: {100 * (m['target_cov'] - mr['target_cov']):+.0f} pts margin, {(m['mw_energy_J'] - mr['mw_energy_J']) / 1000:+.2f} kJ")
        lines.append(f"healthy dmg {m['healthy_dmg']:.2f} | vessel Tmax {m['tmax_vessel']:.0f} C")
        a_.text(0.02, 0.02, "\n".join(lines), transform=a_.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.92), zorder=9)
        a_.set_title(textwrap.fill(nm.replace("_", " "), 22) + ("\nINTERLOCK" if m["shutdown"] else ""), fontsize=9)
        a_.set_xticks([])
        a_.set_yticks([])
    fig.subplots_adjust(bottom=0.16, wspace=0.06)
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(f"{outdir}/final_damage_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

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
            ax[1].plot(*pts[0], "o", color=cols(i), mec="white", ms=7)
            ax[1].plot(*pts[-1], "D", color=cols(i), mec="white", ms=7)
    if pt.n1_bary_xy is not None:
        ax[1].plot(*pt.n1_bary_xy, "o", mfc="none", mec="k", mew=1.5, ms=11, label="needle-1-only prediction")
    ax[1].plot(*ideal, "kd", ms=8, label="ideal centre (desired ablation)")
    ax[1].contour(X, Y, rg.tumour, [0.5], colors="#d7191c", linewidths=1.4)
    ax[1].contour(X, Y, rg.target_full, [0.5], colors="#444444", linestyles="--")
    ax[1].contour(X, Y, rg.vessel, [0.5], colors="#08519c", linewidths=1.6)
    ax[1].set_xlim(-25, 25)
    ax[1].set_ylim(-25, 25)
    ax[1].set_aspect("equal")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("distance: ablation barycentre -> ideal centre (mm)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Evolution of the ablation barycentre")
    ax[1].set_title("Barycentre path (o start, diamond end); red = tumour, dashed = margin limit")
    ax[1].legend(fontsize=7, loc="lower right")
    fig.savefig(f"{outdir}/barycentre_evolution.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    ctrl = [nm for nm in names if nm != "fixed" and not nm.endswith("_fixed")]
    if ctrl:
        fig, ax = plt.subplots(1, len(ctrl), figsize=(4.6 * len(ctrl), 3.4), squeeze=False)
        for a_, nm in zip(ax[0], ctrl):
            hist = arms[nm]["history"]
            st_ = [h["stage"] for h in hist]
            if "power_fracs" in hist[0]:
                for i in range(len(hist[0]["power_fracs"])):
                    a_.step(st_, [h["power_fracs"][i] * h["duties"][i] for h in hist], where="mid", label=f"needle {i + 1}", color=NEEDLE_COLOURS[i], lw=2)
            else:

                a_.step(st_, [h["power_frac"] * h["duty"] for h in hist], where="mid", label="needle 1", color=NEEDLE_COLOURS[0], lw=2)
            a_.set_ylim(-0.05, 1.05)
            a_.set_xlabel("stage")
            a_.set_ylabel("effective power (pf x duty)")
            a_.set_title(textwrap.fill(nm.replace("_", " "), 26), fontsize=8)
            a_.legend(fontsize=7)
        fig.savefig(f"{outdir}/control_history.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

