# 方案 B：混合集 hard/soft cap 严格对照

四次训练 + 一次校准（CMU + LAFAN1 + ACCAD train split）。

| 步骤 | 脚本 | 训练？ | 说明 |
|------|------|--------|------|
| 1 | `run_01_c0_15k.sh` | ✅ | C0，15k，`cap_mode=off` |
| 2 | `run_02_h_15k.sh` | ✅ | H，15k，`hard`，存 `model_15000.pt` |
| 3 | `run_03_calibrate.sh` | ❌ | 在 H@15k 上校准 → `softcap_obs.json` |
| 4 | `run_04_h_continue_30k.sh` | ✅ | 同一 ckpt 续训 → 30k，继续 hard |
| 5 | `run_05_s_continue_30k.sh` | ✅ | 同一 ckpt 续训 → 30k，改 soft |

协议：`actor_obs=rep_state`，`actuator_delay_steps=0 0`，`compile_mode=off`，同一 `MOTION_DIR_TRAIN` / seed。

## 准备划分

```bash
bash scripts/k1_multi/prepare_k1_mixed_train_eval_split.sh
# 重建: FORCE=1 bash ...
```

生成：

- `.../k1_cmu_lafan1_accad_50hz_train`（训练，含 `lafan__`/`cmu__`/`accad__` 前缀）
- `.../k1_cmu_lafan1_accad_50hz_eval`（评测，与 train 无交集）
- `.../k1_cmu_lafan1_accad_50hz_split_manifest.json`

## 一键跑

```bash
cd /root/gpufree-data/K1_supermimic_dr
bash scripts/k1_multi/cap_scheme_b/run_all_scheme_b.sh
```

也可逐步跑；共享同一实验目录：

```bash
export EXPERIMENT_DIR=/root/gpufree-data/k1/runs/k1_mixed_cap_scheme_b_s42_<stamp>
bash scripts/k1_multi/cap_scheme_b/run_01_c0_15k.sh
# ...
```

## 评测

```bash
EXPERIMENT_DIR=... bash scripts/k1_multi/cap_scheme_b/run_eval_ckpts.sh
```

按 `lafan__` / `cmu__` / `accad__` 报 mean / worst10 / worst1 / fall。
