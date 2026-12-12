# MWA_TEST – Patient-Specific Adaptive Microwave Ablation Simulator

> **Research prototype.** Synthetic 2-D physics, not validated, **not for clinical use.**

MWA_TEST is a computational framework that treats microwave ablation (MWA) as a
patient-specific, closed-loop problem rather than a fixed geometric output. It links
anatomy, microwave energy deposition, bioheat transfer, thermal injury and
vital-structure risk in one workflow, and compares a fixed protocol against an
adaptive "dual-tuning" controller.

Author: Dr. Mohamed Mahmoud Bayoumi, interventional radiologist and researcher.

## Workflow

1. **Synthetic patient generation** – randomised tumour size/orientation, vessel
   position, tissue-property jitter, placement error, power and angle calibration error.
2. **Tumour morphology** – centroid `c_T`, covariance `C_T`, eigen-decomposition,
   radial profile, perimeter, curvature.
3. **Vital-structure quantification** – neighbourhood `N_r`, `V_vital(r)`,
   surface-patch (vital-facing) volumes, distances and distance bands, vessel
   diameter and centerline length.
4. **Geometry-informed probe positioning** – candidate set `P = {p_1 … p_K}`,
   coarse screening, exact confirmation by forward simulation.
5. **Physics** – `SAR = σ|E|²/ρ` → Pennes bioheat → Arrhenius damage, with
   tissue-state feedback and a flow-derived vessel heat-sink.
6. **Dual-tuning closed loop** – thermal sensing + MWA_TEST model estimate, fused by
   confidence into a treatment-state map `M_k`; receding-horizon steering with
   safety gating.
7. **Matched-pair Monte Carlo** – paired t, Wilcoxon, Cohen's dz, Holm correction.

## Install

```bash
git clone https://github.com/YOUR-USERNAME/mwa_test.git
cd mwa_test
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python mwa_test.py demo --seed 29 --plots        # one trial, writes figures to mwa_test_out/
python mwa_test.py montecarlo --n 40 --jobs 4    # fixed vs adaptive statistics
python mwa_test.py analyze --seed 3              # morphology + vital-structure report
```

## Example results (n = 40 synthetic patients, seeds 1–40)

| Endpoint | Fixed | Adaptive |
|---|---|---|
| Tumour coverage | 0.862 | 0.990 |
| Target (margin) coverage | 0.619 | 0.740 |
| Target Dice | 0.712 | 0.811 |
| Mean healthy damage | 0.123 | 0.094 |
| Max non-target Arrhenius dose | 14.3 | 1.5 |

Mean vessel damage and RF energy differences were not significant after Holm
correction. Full table: `examples/montecarlo_summary.json`.

![Final damage maps](examples/final_damage_maps.png)
![Treatment-state map](examples/treatment_state_map.png)

## Limitations

- 2-D slice with a heuristic antenna deposition pattern; **not** a full-wave 3-D
  electromagnetic–thermal solver. The deposition scale (`active_len_mm`) was tuned
  so the fixed arm resembles typical coverage numbers.
- "Steering" is modelled as an effective shift of the deposition centre and an
  orientation change.
- Fusion and cost-function weights are heuristics, not fitted values.
- Results are from synthetic patients and are not evidence of clinical benefit.

## Roadmap

- 3-D electromagnetic–thermal solver (e.g. COMSOL, openEMS) replacing `sar_field()` / `step()`
- Explicit vessel-flow model alongside effective perfusion
- Ex-vivo / phantom validation
- Real pre-, intra- and post-procedural imaging as input

## Citation

See `CITATION.cff`.

## License

MIT (see `LICENSE`). Change this if you want different terms.
