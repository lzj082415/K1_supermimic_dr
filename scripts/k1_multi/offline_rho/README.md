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

---

# Stage A: cheap proxy vs true rho

Goal: no table, no extra online probe.  Test whether a **within-rollout**
proxy predicts true rho:

```text
coh    = ||mean_t g_t|| / mean_t ||g_t||
smooth = 1 - mean_t ||g_{t+1} - g_t|| / (||g_t|| + eps)
stable = 1 / (1 + std_t ||g_t|| / (mean_t ||g_t|| + eps))
proxy  = coh * smooth * stable
```

Per state: one main rollout for the proxy, two independent rho rollouts.
Gate: `r2_rho_proxy >= 0.5`, and preferably `r2_rho_logG_proxy - r2_rho_logG >= 0.05`.

## Run (LAFAN1 proprio deterministic checkpoint)

```bash
cd /path/to/K1_supermimic_dr
git pull

# EDIT the checkpoint and motion path
CKPT=/root/gpufree-data/k1/runs/<run>/model_11000.pt \
MOTION_TRAIN=/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz \
ACTOR_OBS=proprio STOCHASTIC=0 SIGMA=0.1 STATES=512 \
bash scripts/k1_multi/offline_rho/run_offline_proxy.sh
```

For a mixed `rep_state` checkpoint:

```bash
CKPT=/root/gpufree-data/k1/runs/.../h_15k/model_final.pt \
MOTION_TRAIN=/root/gpufree-data/k1/datasets/k1_cmu_lafan1_accad_50hz_train \
ACTOR_OBS=rep_state STOCHASTIC=0 SIGMA=0.1 STATES=512 \
bash scripts/k1_multi/offline_rho/run_offline_proxy.sh
```

For a Gaussian checkpoint:

```bash
ACTOR_OBS=proprio STOCHASTIC=1 SIGMA=0.0 STATES=512 \
bash scripts/k1_multi/offline_rho/run_offline_proxy.sh
```

Output:

```text
${RUN_ROOT}/offline_proxy_<actor_obs>_stoch<0|1>_s42_<stamp>/
  proxy_states.npz
  proxy_summary.json
```

## Analyze

```bash
python scripts/k1_multi/offline_rho/analyze_offline_proxy.py \
  --npz ${RUN_ROOT}/offline_proxy_.../proxy_states.npz
```

Decision:

- `r2_rho_proxy >= 0.5` and `proxy_adds_over_logG == true`: use proxy as weight;
- `r2_rho_proxy < 0.5`: proxy fails; do not use it;
- `r2_rho_proxy` high but `proxy_adds_over_logG == false`: proxy is a restatement of G; use soft cap instead.
