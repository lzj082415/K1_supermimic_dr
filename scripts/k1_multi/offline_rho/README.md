# Stage-1 offline rho check

No training.  Loads the mixed H15 checkpoint, fills replay, samples 512
states, runs two independent action-noise rollouts per state, and saves
`G`, `rho`, `V`, and tracking errors.

## Run

```bash
cd /path/to/K1_supermimic_dr
git pull

# default: H15 mixed hard-cap checkpoint, act noise sigma=0.05
bash scripts/k1_multi/offline_rho/run_offline_rho_h15.sh

# or pass a checkpoint explicitly
bash scripts/k1_multi/offline_rho/run_offline_rho_h15.sh \
  /root/gpufree-data/k1/runs/k1_mixed_cap_scheme_b_s42_20261126-170106/h_15k/model_final.pt
```

Output:

```text
${RUN_ROOT}/offline_rho_h15_act_s42_<stamp>/
  rho_states.npz
  rho_summary.json
```

## Analyze

```bash
python scripts/k1_multi/offline_rho/analyze_offline_rho.py \
  --npz ${RUN_ROOT}/offline_rho_h15_act_s42_<stamp>/rho_states.npz
```

Look at:

- `rho_vs_logG_r2`: if > 0.8, `rho` is essentially `G`; L2-B is a soft cap.
- `bands`: does `rho` vary inside a G band?
- `hard_cap_binding_k10`: if tiny, the hard cap barely binds.

## Stage 2

If `rho_vs_logG_r2 < 0.8`, the next step is simulator trust on 256 states:
perturb actions along the model gradient, run the simulator ±δ, and compute
`trust = (J+ - J-)/(2εG)`.  That script is separate; do not run it until
stage 1 shows `rho` is not just `G`.
