#!/usr/bin/env python3
"""
MWA_CLINICAL_CALIB - Patient-specific calibration & validation module from 2D segmented images
(Pre-ablation anatomy [with or without vessels], Intra-op needles, Post-ablation ground truth).
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar
import matplotlib.image as mpimg

import mwa_test as base
import mwa_neuwave as nw


def _read_mask_2d(path: str, px_mm: float, is_binary: bool = False) -> np.ndarray:
    """Loads a 2D mask (.npy, .png, .jpg, .tif) and resamples it to the NxN (1.0 mm) grid."""
    if path.endswith(".npy"):
        arr = np.load(path)
    else:
        raw = mpimg.imread(path)
        if raw.ndim == 3:
            # Map RGB colors to discrete integer classes if RGB PNG is provided
            rgb = (raw[..., :3] * 255).round().astype(int) if raw.max() <= 1.0 else raw[..., :3].astype(int)
            # Class 0: black/dark background; Class 1: red/green/gray tumor; Class 2: blue vessel
            is_bg = rgb.sum(axis=-1) < 30
            is_blue = (rgb[..., 2] > 120) & (rgb[..., 2] > rgb[..., 0] + 40) & (rgb[..., 2] > rgb[..., 1] + 40)
            arr = np.zeros(rgb.shape[:2], dtype=int)
            arr[~is_bg & ~is_blue] = 1
            arr[is_blue] = 2
        else:
            arr = raw

    if is_binary:
        arr = (arr > 0).astype(int)
    else:
        # Normalize arbitrary grayscale levels (e.g., 0, 128, 255) to 0, 1, 2
        vals = np.unique(arr)
        if len(vals) <= 4 and not np.array_equal(vals, np.arange(len(vals))):
            mapped = np.zeros_like(arr, dtype=int)
            for idx, v in enumerate(sorted(vals)):
                mapped[arr == v] = idx
            arr = mapped
        else:
            arr = np.rint(arr).astype(int)

    # Resample from source pixel spacing (px_mm) onto base.N x base.N (1.0 mm) grid centered on image
    zoom_factor = px_mm / base.DX_MM
    if abs(zoom_factor - 1.0) > 1e-3:
        arr = ndi.zoom(arr, zoom_factor, order=0)

    out = np.zeros((base.N, base.N), dtype=int)
    h, w = arr.shape[:2]
    src_y0 = max(0, (h - base.N) // 2)
    src_x0 = max(0, (w - base.N) // 2)
    dst_y0 = max(0, (base.N - h) // 2)
    dst_x0 = max(0, (base.N - w) // 2)
    copy_h = min(base.N - dst_y0, h - src_y0)
    copy_w = min(base.N - dst_x0, w - src_x0)
    out[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = arr[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    return out


def extract_needles_from_mask(needle_mask: np.ndarray) -> tuple[list[np.ndarray], list[float], list[str]]:
    """Extracts needle center coordinates (x, y) in mm, orientation angles (deg),
    and geometry type ('cross-sectional point' vs 'in-plane shaft') from a 2D mask."""
    unique_vals = [v for v in np.unique(needle_mask) if v > 0]
    if len(unique_vals) > 1:
        components = [(needle_mask == v) for v in sorted(unique_vals)]
    else:
        labeled, n_comp = ndi.label(needle_mask > 0)
        components = [(labeled == i) for i in range(1, n_comp + 1)]

    if not components:
        raise ValueError("No segmented needles found in needles mask.")

    probes, thetas, modes = [], [], []
    components.sort(key=lambda m: (float(base.Y[m].mean()), float(base.X[m].mean())))
    for comp in components[:3]:
        pts = np.c_[base.X[comp], base.Y[comp]]
        center = pts.mean(axis=0)
        is_point = True
        angle_deg = 0.0
        if len(pts) >= 4:
            cov = (pts - center).T @ (pts - center) / len(pts)
            eigvals, vecs = np.linalg.eigh(cov)
            # Aspect ratio > 2.5 indicates an elongated shaft; otherwise treat as cross-sectional point
            if eigvals[1] / max(eigvals[0], 1e-6) > 2.5:
                is_point = False
                angle_deg = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))
        probes.append(center)
        thetas.append(angle_deg)
        modes.append("cross-sectional point" if is_point else "in-plane shaft")
    return probes, thetas, modes

def build_patient_from_images(pre_path: str, needles_path: str, post_path: str,
                              cfg: base.Config, probe_type: str, px_mm: float = 1.0):
    """Creates a Patient object directly from segmented pre-ablation, needle, and post-ablation images."""
    labels = _read_mask_2d(pre_path, px_mm, is_binary=False)
    labels = np.clip(labels, 0, 2)  # 0=parenchyma, 1=tumour, 2=vessel (optional)
    if not (labels == 1).any():
        raise ValueError("Pre-ablation image must contain tumour pixels (label 1).")

    needle_mask = _read_mask_2d(needles_path, px_mm, is_binary=False)
    obs_probes, obs_thetas, obs_modes = extract_needles_from_mask(needle_mask)
    pt.obs_modes = obs_modes

    post_mask = _read_mask_2d(post_path, px_mm, is_binary=True) > 0

    spec = nw.NEUWAVE_PROBES[probe_type]
    cfg.gauge = spec["gauge"]
    base.init_norm(cfg)

    rg = base.Regions(labels, cfg.margin_mm, cfg.band_mm)
    # Handle cases WITHOUT vessels cleanly (prevent empty-slice max() errors)
    has_vessel = bool(rg.vessel.any())
    vw = base.vessel_perfusion_from_flow(4.0) if has_vessel else 0.0
    nominal = base.Props(labels, None, vessel_w=vw)
    plant = base.Props(labels, None, vessel_w=vw)

    pt = base.Patient(
        seed=0,
        labels=labels,
        rg=rg,
        plant=plant,
        nominal=nominal,
        cal=1.0,
        aoa_bias=0.0,
        err_vec=np.zeros(2),
        geom=dict(has_vessel=has_vessel, px_mm=px_mm),
    )
    pt.cals = [1.0] * needles
    pt.aoa_biases = [0.0] * needles
    pt.err_vecs = [np.zeros(2) for _ in range(needles)]
    pt.obs_probes = obs_probes
    pt.obs_thetas = obs_thetas
    pt.post_mask = post_mask

    # Select coherent abacus reference for this segmented lesion
    morph = base.morphology(rg.target_eval)
    t_len_cm = float(morph["semi_axes_mm"][0] * 2) / 10.0
    t_diam_cm = float(morph["semi_axes_mm"][1] * 2) / 10.0
    rows = [r for r in spec[cfg.organ] if r[0] == needles] or [r for r in spec[cfg.organ] if r[0] == 1]
    best = min(rows, key=lambda r: (
        max(0.0, t_len_cm - r[3]) * 3.0 + max(0.0, t_diam_cm - r[4]) * 3.0
        + abs(r[3] - t_len_cm) * 0.5 + abs(r[4] - t_diam_cm) * 0.5
    ))
    _, t_min, p_w, len_cm, diam_cm = best
    pt.abacus = dict(
        probe=probe_type, gauge=cfg.gauge, needles=needles,
        time_min=int(t_min), power_w=float(p_w), len_cm=len_cm, diam_cm=diam_cm,
        target_len_cm=round(t_len_cm, 2), target_diam_cm=round(t_diam_cm, 2),
        centroid=morph["centroid"], major_deg=morph["major_angle_deg"],
        max_spacing_mm=spec["max_spacing_mm"], opt_spacing_mm=spec["opt_spacing_mm"],
    )
    return pt

def _simulate_replay(pt, cfg: base.Config, power_w: float, time_min: float, cal_scale: float):
    """Simulates the exact clinical needle poses and settings for a given calibration multiplier."""
    needles = len(pt.obs_probes)
    t_end_s = float(time_min * 60.0)
    n_stage = int(cfg.stage_s / base.DT)
    n_stages = max(1, int(round(t_end_s / cfg.stage_s)))
    SLICE_SCALE = 0.045 * cal_scale

    T = np.full((base.N, base.N), base.T_B)
    Om = np.zeros((base.N, base.N))
    P_2d = [power_w * SLICE_SCALE] * needles
    pats = base.stage_patterns(pt.obs_probes, pt.obs_thetas, P_2d, [1.0] * needles, n_stage)

    tmax_v = base.T_B
    for _ in range(n_stages):
        for jj in range(n_stage):
            T, Om = base.step(T, Om, pt.plant, pats[jj], 1.0)
            if pt.rg.vessel_ring.any():
                tmax_v = max(tmax_v, float(T[pt.rg.vessel_ring].max()))
    return T, Om, tmax_v


def calibrate_patient_model(pt, cfg: base.Config, actual_power_w: float, actual_time_min: float):
    """Finds the patient-specific calibration factor maximizing Dice overlap with post-ablation mask."""
    gt = pt.post_mask

    def neg_dice(scale: float) -> float:
        _, Om, _ = _simulate_replay(pt, cfg, actual_power_w, actual_time_min, scale)
        sim = Om >= 1.0
        inter = float((sim & gt).sum())
        denom = float(sim.sum() + gt.sum())
        return -(2.0 * inter / (denom + 1e-9))

    res = minimize_scalar(neg_dice, bounds=(0.35, 2.50), method="bounded", options={"xatol": 1e-2})
    best_scale = float(res.x)
    best_dice = float(-res.fun)

    T, Om, tmax_v = _simulate_replay(pt, cfg, actual_power_w, actual_time_min, best_scale)
    needles = len(pt.obs_probes)
    energy_J = actual_power_w * needles * (actual_time_min * 60.0)
    met = base.evaluate(Om, pt.rg)
    if not pt.rg.vessel_ring.any():
        met["vessel_dmg"] = 0.0
    met.update(
        rf_energy_J=energy_J,
        tmax_vessel=tmax_v,
        calibration_scale=round(best_scale, 3),
        gt_dice=round(best_dice, 4),
        needle_settings=[
            dict(needle=i + 1, power_W=actual_power_w, time_s=round(actual_time_min * 60.0), time_min=actual_time_min)
            for i in range(needles)
        ],
    )
    return best_scale, dict(
        metrics=met, T=T, Om=Om,
        trajectories=[np.array([p, p]) for p in pt.obs_probes]
    )


def evaluate_ground_truth(pt, actual_power_w: float, actual_time_min: float):
    """Computes clinical coverage metrics directly from the segmented post-ablation mask."""
    gt_Om = np.where(pt.post_mask, 2.0, 0.0)
    met = base.evaluate(gt_Om, pt.rg)
    if not pt.rg.vessel_ring.any():
        met["vessel_dmg"] = 0.0
    needles = len(pt.obs_probes)
    met.update(
        rf_energy_J=actual_power_w * needles * (actual_time_min * 60.0),
        tmax_vessel=np.nan,
        needle_settings=[
            dict(needle=i + 1, power_W=actual_power_w, time_s=round(actual_time_min * 60.0), time_min=actual_time_min)
            for i in range(needles)
        ],
    )
    return dict(
        metrics=met, T=np.full((base.N, base.N), base.T_B), Om=gt_Om,
        trajectories=[np.array([p, p]) for p in pt.obs_probes]
    )

def plot_clinical_comparison(pt, cfg, results: dict, outdir: str):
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
    cols_n = ["#111111", "#e6007e", "#0088cc"]
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]

    fig, ax = plt.subplots(1, len(names), figsize=(4.8 * len(names) + 0.4, 6.2), squeeze=False)
    for a_, nm in zip(ax[0], names):
        arm = results[nm]
        m = arm["metrics"]
        a_.imshow(base.coverage_image(rg, arm["Om"]), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        if rg.vessel.any():
            a_.contour(base.X, base.Y, rg.vessel, [0.5], colors="#08519c", linewidths=1.8)
        a_.contour(base.X, base.Y, rg.target_full, [0.5], colors="#444444", linestyles="--", linewidths=1.0)
        # Overlay actual clinical post-ablation contour in cyan on simulated panels for direct visual comparison
        if nm != "clinical_actual":
            a_.contour(base.X, base.Y, pt.post_mask, [0.5], colors="#00ffff", linestyles=":", linewidths=1.8)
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
        if "gt_dice" in m:
            lines.append(f"Dice vs clinical: {m['gt_dice']:.2f} (cal={m['calibration_scale']:.2f}x)")
        v_str = f"vessel Tmax {m['tmax_vessel']:.0f}°C" if np.isfinite(m["tmax_vessel"]) else "no vessel / clinical GT"
        lines.append(f"healthy dmg {m['healthy_dmg']:.2f} | {v_str}")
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
        Line2D([], [], color="#00ffff", ls=":", lw=2, label="actual clinical ablation"),
        Line2D([], [], color="#08519c", lw=1.8, label="vessel (if present)"),
        Line2D([], [], color="#444444", ls="--", label="target margin"),
    ]
    fig.subplots_adjust(bottom=0.22, wspace=0.08)
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.savefig(f"{outdir}/clinical_vs_simulated.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def _find_case_dirs(root_dir: str) -> list[str]:
    """Finds all directories containing pre.*, needles.*, and post.* masks (single case or batch cohort)."""
    found = []
    for dirpath, _, filenames in os.walk(root_dir):
        has_pre = any(f.startswith("pre.") for f in filenames)
        has_needles = any(f.startswith("needles.") for f in filenames)
        has_post = any(f.startswith("post.") for f in filenames)
        if has_pre and has_needles and has_post:
            found.append(dirpath)
    return sorted(found)


def generate_dummy_cases(out_root: str):
    """Generates two ready-to-upload sample patient folders (with & without vessels, point & shaft needles)."""
    import matplotlib.image as mpimg
    os.makedirs(out_root, exist_ok=True)
    yy, xx = np.mgrid[0:128, 0:128]
    cx, cy = 64, 64

    # Case 1: Tumor + Blue Vessel + 2 Cross-Sectional Point Needles + metadata.json
    c1 = os.path.join(out_root, "Patient_01_vessel")
    os.makedirs(c1, exist_ok=True)
    pre1 = np.zeros((128, 128, 3), dtype=np.uint8)
    tum1 = ((xx - cx) / 14.0) ** 2 + ((yy - cy) / 20.0) ** 2 <= 1.0
    ves1 = ((xx - (cx - 22)) / 5.0) ** 2 + ((yy - cy) / 26.0) ** 2 <= 1.0
    pre1[tum1] = [220, 40, 40]      # Red = Tumour
    pre1[ves1] = [20, 60, 230]      # Blue = Vessel
    mpimg.imsave(os.path.join(c1, "pre.png"), pre1)

    ndl1 = np.zeros((128, 128), dtype=np.uint8)
    ndl1[cy - 10:cy - 7, cx - 1:cx + 2] = 255   # Cross-sectional point needle N1
    ndl1[cy + 8:cy + 11, cx - 1:cx + 2] = 255   # Cross-sectional point needle N2
    mpimg.imsave(os.path.join(c1, "needles.png"), ndl1, cmap="gray")

    post1 = (((xx - (cx + 2)) / 21.0) ** 2 + ((yy - cy) / 27.0) ** 2 <= 1.0).astype(np.uint8) * 255
    mpimg.imsave(os.path.join(c1, "post.png"), post1, cmap="gray")

    with open(os.path.join(c1, "metadata.json"), "w") as f:
        json.dump({"probe": "PR", "organ": "liver", "margin": 5.0, "px_mm": 0.5, "actual_power": 65, "actual_time": 10}, f, indent=2)

    # Case 2: Tumor WITHOUT Vessel + 1 In-Plane Shaft Needle + metadata.json
    c2 = os.path.join(out_root, "Patient_02_no_vessel")
    os.makedirs(c2, exist_ok=True)
    pre2 = np.zeros((128, 128), dtype=np.uint8)
    tum2 = ((xx - cx) / 16.0) ** 2 + ((yy - cy) / 14.0) ** 2 <= 1.0
    pre2[tum2] = [220, 40, 40]
    mpimg.imsave(os.path.join(c2, "pre.png"), pre2)

    ndl2 = np.zeros((128, 128), dtype=np.uint8)
    ndl2[cy - 1:cy + 2, cx - 18:cx + 18] = 255  # Horizontal in-plane shaft needle
    mpimg.imsave(os.path.join(c2, "needles.png"), ndl2, cmap="gray")

    post2 = (((xx - cx) / 24.0) ** 2 + ((yy - cy) / 22.0) ** 2 <= 1.0).astype(np.uint8) * 255
    mpimg.imsave(os.path.join(c2, "post.png"), post2, cmap="gray")

    with open(os.path.join(c2, "metadata.json"), "w") as f:
        json.dump({"probe": "LK", "organ": "liver", "margin": 5.0, "px_mm": 0.5, "actual_power": 140, "actual_time": 6}, f, indent=2)

    print(f"Dummy test folders generated in '{out_root}/' (Patient_01_vessel & Patient_02_no_vessel).")

def _process_single_case(case_dir: str, args, out_dir: str) -> dict:
    """Runs calibration + digital twin comparison for one segmented patient directory,
    honoring optional per-patient metadata.json overrides."""
    case_name = os.path.basename(os.path.normpath(case_dir))
    pre_file = sorted([os.path.join(case_dir, f) for f in os.listdir(case_dir) if f.startswith("pre.")])[0]
    needles_file = sorted([os.path.join(case_dir, f) for f in os.listdir(case_dir) if f.startswith("needles.")])[0]
    post_file = sorted([os.path.join(case_dir, f) for f in os.listdir(case_dir) if f.startswith("post.")])[0]

    # Load optional per-patient metadata.json overrides
    meta = {}
    meta_path = os.path.join(case_dir, "metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

    probe_use = meta.get("probe", args.probe)
    organ_use = meta.get("organ", args.organ)
    margin_use = float(meta.get("margin", args.margin))
    px_mm_use = float(meta.get("px_mm", args.px_mm))
    p_override = meta.get("actual_power", args.actual_power)
    t_override = meta.get("actual_time", args.actual_time)

    cfg = base.Config(organ=organ_use, margin_mm=margin_use)
    pt = build_patient_from_images(pre_file, needles_file, post_file, cfg, probe_use, px_mm=px_mm_use)
    needles = len(pt.obs_probes)
    p_clin = float(p_override) if p_override is not None else pt.abacus["power_w"]
    t_clin = float(t_override) if t_override is not None else pt.abacus["time_min"]

    print(f"\n=== Case: {case_name} | {pt.abacus['probe']} ({pt.abacus['gauge']}G) | {needles} needle(s) | Vessel: {pt.geom['has_vessel']} ===")
    for i, (xy, th, md) in enumerate(zip(pt.obs_probes, pt.obs_thetas, getattr(pt, "obs_modes", ["unknown"] * needles))):
        print(f"  Needle N{i+1} [{md}]: center=({xy[0]:.1f}, {xy[1]:.1f}) mm, angle={th:.1f} deg")

    results = {}
    results["clinical_actual"] = evaluate_ground_truth(pt, p_clin, t_clin)
    cal_scale, cal_res = calibrate_patient_model(pt, cfg, p_clin, t_clin)
    results["calibrated_replay"] = cal_res

    pt.cals = [cal_scale] * needles
    for arm in [a.strip() for a in args.sim_arms.split(",") if a.strip()]:
        res = nw.run_arm_neuwave_3d_ready(pt, cfg, arm, needles, record=False)
        sim_mask = res["Om"] >= 1.0
        dice_gt = float(2.0 * (sim_mask & pt.post_mask).sum() / (sim_mask.sum() + pt.post_mask.sum() + 1e-9))
        res["metrics"]["gt_dice"] = round(dice_gt, 4)
        res["metrics"]["calibration_scale"] = round(cal_scale, 3)
        results[arm] = res

    for nm, r in results.items():
        m = r["metrics"]
        print(f"  [{nm:18s}] Tumour={m['tumour_cov']:.1%} | Margin={m['target_cov']:.1%} | Dice_vs_Clinical={m.get('gt_dice', 1.0):.2f}")

    os.makedirs(out_dir, exist_ok=True)
    plot_clinical_comparison(pt, cfg, results, out_dir)
    with open(f"{out_dir}/clinical_comparison.json", "w") as f:
        json.dump({k: v["metrics"] for k, v in results.items()}, f, indent=2, default=float)

    return dict(
        case=case_name,
        probe=pt.abacus["probe"],
        gauge=pt.abacus["gauge"],
        needles=needles,
        has_vessel=pt.geom["has_vessel"],
        calibration_scale=round(cal_scale, 3),
        replay_dice=cal_res["metrics"]["gt_dice"],
        arms={k: v["metrics"] for k, v in results.items()},
    )

def main():
    import csv
    ap = argparse.ArgumentParser(description="Patient-Specific & Batch MWA Calibration from 2D Segmented Masks")
    ap.add_argument("--make-dummy", default=None, help="Generate dummy test cases in this folder and exit")
    ap.add_argument("--batch-dir", default=None, help="Root folder containing one or multiple patient case folders")
    ap.add_argument("--pre", default=None, help="Single-case pre-ablation segmented mask")
    ap.add_argument("--needles-img", default=None, help="Single-case segmented needles mask")
    ap.add_argument("--post", default=None, help="Single-case post-ablation segmented mask")
    ap.add_argument("--probe", default="PR", choices=sorted(nw.NEUWAVE_PROBES))
    ap.add_argument("--organ", default="liver", choices=["liver", "kidney", "lung"])
    ap.add_argument("--margin", type=float, default=5.0, choices=(5.0, 10.0))
    ap.add_argument("--px-mm", type=float, default=1.0, help="Pixel spacing [mm/pixel]")
    ap.add_argument("--actual-power", type=float, default=None, help="Actual generator power [W]")
    ap.add_argument("--actual-time", type=float, default=None, help="Actual ablation time [min]")
    ap.add_argument("--sim-arms", default="fixed,opt_placement,opt_params,opt_both")
    ap.add_argument("--out", default="clinical_calib_out")
    args = ap.parse_args()

    if args.make_dummy:
        generate_dummy_cases(args.make_dummy)
        return

    os.makedirs(args.out, exist_ok=True)
    cohort_records = []

    if args.batch_dir:
        case_dirs = _find_case_dirs(args.batch_dir)
        if not case_dirs:
            raise ValueError(f"No valid case folders (containing pre.*, needles.*, post.*) found in {args.batch_dir}")
        print(f"Found {len(case_dirs)} clinical case(s) in {args.batch_dir}")
        for cdir in case_dirs:
            cname = os.path.basename(os.path.normpath(cdir))
            sub_out = args.out if len(case_dirs) == 1 else os.path.join(args.out, cname)
            cohort_records.append(_process_single_case(cdir, args, sub_out))
    elif args.pre and args.needles_img and args.post:
        tmp_dir = os.path.dirname(os.path.abspath(args.pre))
        cohort_records.append(_process_single_case(tmp_dir, args, args.out))
    else:
        raise ValueError("Provide --make-dummy, --batch-dir, OR all three of --pre, --needles-img, --post.")

    with open(f"{args.out}/cohort_summary.json", "w") as f:
        json.dump(cohort_records, f, indent=2, default=float)

    csv_rows = []
    for rec in cohort_records:
        for arm_name, m in rec["arms"].items():
            csv_rows.append(dict(
                case=rec["case"],
                probe=rec["probe"],
                gauge=rec["gauge"],
                needles=rec["needles"],
                has_vessel=rec["has_vessel"],
                calibration_scale=rec["calibration_scale"],
                mode=arm_name,
                tumour_cov=round(m["tumour_cov"], 4),
                margin_cov=round(m["target_cov"], 4),
                dice_target=round(m["dice"], 4),
                dice_vs_clinical=m.get("gt_dice", 1.0),
                healthy_dmg=round(m["healthy_dmg"], 4),
                vessel_dmg=round(m["vessel_dmg"], 4),
                vessel_tmax_C=round(m["tmax_vessel"], 1) if np.isfinite(m["tmax_vessel"]) else "",
                energy_kJ=round(m["rf_energy_J"] / 1000.0, 2),
            ))
    if csv_rows:
        with open(f"{args.out}/cohort_summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nCohort summary saved to {args.out}/cohort_summary.csv ({len(cohort_records)} case(s))")

if __name__ == "__main__":
    main()
