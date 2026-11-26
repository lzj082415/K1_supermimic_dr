# L2-A：hard cap / calibrated soft cap 使用说明

本分支在 `supermimic_aligned` 上加入：

- `cap_mode=off|hard|soft`
- hard cap：`w_b = min(1, k * median(G) / G_b)`，论文 Eq. 5
- soft cap：`w_b = 1 / (1 + (x_b / x0) ** alpha)`，`x_b = G_b / median(G)`
- 离线校准：`--calibrate`，用 512 个 replay state、每个两条带噪声 rollout，估计
  `w(G) = E<g,g'> / E||g||^2` 并按 band 拟合 `x0, alpha`

所有改动在：

```
source/booster_train/booster_train/tasks/manager_based/supermimic_aligned/
  cap.py                  # 权重、两遍反传、校准拟合
  learner.py              # improve 分发 + rollout_grads
  runner.py               # calibrate_softcap
  train.py                # CLI
  config.py               # cap 字段
  tests/test_cap.py       # CPU 单测
```

## 1. 官方 vanilla 基线（C0）

当前 `AlignedCfg` 默认是 proprio + delay(4,8)，所以必须显式覆盖：

```bash
python -m booster_train.tasks.manager_based.supermimic_aligned.train \
  --headless --device cuda:0 \
  --task Booster-K1-MultiMotion-SuperMimicAligned-v0 \
  --motion_dir /root/gpufree-share/datasets/LAFAN1_G1_to_K1_50hz_full/npz \
  --num_envs 4096 --iterations 32000 --seed 42 \
  --actor_obs rep_state \
  --actuator_delay_steps 0 0 \
  --output /root/gpufree-data/k1_multi/official_repro_s42_$(date +%Y%m%d_%H%M%S)
```

## 2. hard cap 基线

```bash
... 同上 ... \
  --cap_mode hard --cap_k 10 \
  --output /root/gpufree-data/k1_multi/cap10_s42_...
```

## 3. 校准 soft cap

先用 hard cap 的 15k/32k checkpoint（或官方 32k checkpoint）：

```bash
python -m booster_train.tasks.manager_based.supermimic_aligned.train \
  --headless --device cuda:0 \
  --task Booster-K1-MultiMotion-SuperMimicAligned-v0 \
  --motion_dir /root/gpufree-share/datasets/LAFAN1_G1_to_K1_50hz_full/npz \
  --num_envs 4096 \
  --actor_obs rep_state \
  --actuator_delay_steps 0 0 \
  --checkpoint /path/to/hardcap_or_official_model.pt \
  --calibrate --calib_states 512 --calib_noise obs --calib_sigma 0.05 \
  --calib_output /path/to/softcap_obs.json \
  --output /root/gpufree-data/k1_multi/calib_$(date +%Y%m%d_%H%M%S)
```

`--calib_noise`：

- `obs`：只给 actor 观测加传感器噪声（更贴论文 Test 1）；
- `act`：给动作加 `sigma` 噪声（更在 world-model 训练分布内）；
- `none`：只做 debug，`w≡1`，不要用于训练。

推荐先跑 `obs`，再跑 `act σ=0.05` 作对照，看两个 `x0/alpha` 是否接近。

## 4. soft cap 训练

从同一 checkpoint 续训（推荐，和 hard 臂对齐）：

```bash
... 同上 ... \
  --checkpoint /path/to/model_15000.pt --iterations 30000 \
  --cap_mode soft --softcap_json /path/to/softcap_obs.json \
  --output /root/gpufree-data/k1_multi/softcap_s42_...
```

从零训练（不推荐，校准策略与训练策略不同）：

```bash
... 同上 ... \
  --cap_mode soft --softcap_json /path/to/softcap_obs.json \
  --output /root/gpufree-data/k1_multi/softcap_scratch_s42_...
```

## 5. 全片段评测

```bash
python -m booster_train.tasks.manager_based.supermimic_aligned.train \
  --headless --device cuda:0 \
  --task Booster-K1-MultiMotion-SuperMimicAligned-v0 \
  --motion_dir /root/gpufree-share/datasets/LAFAN1_G1_to_K1_50hz_full/npz \
  --actor_obs rep_state --actuator_delay_steps 0 0 \
  --checkpoint /path/model_15000.pt \
  --eval --eval_max_steps 20000 \
  --eval_output /path/evaluation_15000.json \
  --output /root/gpufree-data/k1_multi/eval_$(date +%Y%m%d_%H%M%S)
```

- 40 条 clip，一 env 一条；`evaluation=True`、`motion.play=True`、`episode_length_s=1e5`；
- 从第一帧播到最后一帧，无 10 s 截断、无噪声、无 DR；
- 输出 `evaluation.json`：`normalized_return`、`worst10`、`worst1`、`fall_rate`、`per_clip`。

## 6. 输出

`softcap.json`：

```json
{
  "x0": 6.3,
  "alpha": 1.8,
  "median": 0.42,
  "bands": [{"x": 0.2, "w": 0.98, "n": 64}, ...],
  "soft_mean_w": 0.79,
  "hard_mean_w": 0.82,
  "noise": "obs",
  "sigma": 0.05,
  "states": 512
}
```

- `x0` 是相对 `median(G)` 的拐点；
- `soft_mean_w` 是校准 batch 上的平均权重；和 `hard_mean_w` 比较，判断 soft cap 是更松还是更紧；
- 若 `soft_mean_w` 明显低于 `hard_mean_w`，训练时可以加 `--cap_target_mean <hard_mean_w>` 做 matched mean weight 对照。

## 7. 训练日志

新增：

- `Policy/cap_weight_mean`
- `Policy/cap_binding`
- `Policy/cap_removed_norm`
- `Policy/grad_median`
- `Policy/grad_p99`, `Policy/grad_p995`
- `Policy/grad_max_over_median`

对照 hard/soft 时，至少同时看 `cap_weight_mean` 和 `cap_removed_norm`，否则可能只是学习率不同。

## 8. 注意事项

1. **soft cap 的第二遍反传必须用第一遍存下的 `history`**。`cap.py` 已经这么做；不要在第二遍重新调 `_actor_history`（DR runner 会重采噪声）。
2. **`torch.compile(reduce-overhead)` 可能和二次反传冲突**。第一次跑建议加 `--compile_mode off`，确认数值后再开 `default`/`reduce-overhead`。
3. **先跑 smoke**：

```bash
... --smoke --cap_mode hard --actor_obs rep_state --actuator_delay_steps 0 0 --compile_mode off
```

4 env、12 步、4 步 horizon；能跑通再上 4096 env。
4. **校准用的噪声是“测量用”**，不进入训练更新；official 本身是确定性的。
5. **校准分布与训练分布不完全一致**：soft cap 用带噪 rollout 的 G 校准，训练用 clean G。噪声越小，两者越接近；用 `obs`/`act` 两个版本对照。
6. **先跑单测**：

```bash
pytest -q source/booster_train/booster_train/tasks/manager_based/supermimic_aligned/tests/test_cap.py
```

7. **T1/T2 对拍**（建议在正式 15k 前做）：
   - `--cap_k 1e9` 的 hard cap 应与 `cap_mode=off` 的 actor grad 一致；
   - B=4、H=3 的逐样本暴力对拍。

## 9. 公平对照协议（推荐）

soft cap 的曲线是在某个 checkpoint 上校准的；直接从头训练 soft cap 会引入“校准策略 vs 训练策略”的差异。推荐从**同一个 hard cap checkpoint** 续训：

1. hard cap 跑到 15k，存 `model_15000.pt`；
2. 在这个 checkpoint 上 `--calibrate` 得到 `softcap_obs.json`；
3. 从同一个 `model_15000.pt` 续训 15k：
   - hard 臂：`--cap_mode hard --iterations 30000`
   - soft 臂：`--cap_mode soft --softcap_json ... --iterations 30000`
4. 两边都到 30k，固定 full-clip eval 对比。

`runner.load` 会把 `self.steps` 恢复到 15000；`--iterations 30000` 正好再训 15k。replay 不保存，会在续训开始时重新填充，这是已知差异，但两臂相同。

如果坚持从头训练：用 hard cap 15k 的 checkpoint 校准，然后 hard/soft 各自从零 15k；结论要注明校准策略与训练策略不同。

## 10. 推荐实验顺序

1. C0 official（2 seeds）
2. hard cap k=10（2 seeds，15k）
3. 在 hard cap 15k 上校准 `softcap_obs.json`
4. 从同一 checkpoint 续训：hard 15k vs soft 15k（2 seeds）
5. soft 臂加 `--cap_target_mean` = hard 臂实测 `Policy/cap_weight_mean`，排除“只是降权”
6. 如果 soft cap 不赢，停止；如果赢，再考虑 L2-B（R_b 带 G 之外的信息）

## 11. 评测提醒

`Train/episode_norm_return` 是 10 s 段上的训练指标；hard/soft 的最终对比至少要做到：

- 同一 checkpoint、同一 seed、同一 clip 集；
- 固定 full-clip eval（首帧、无噪声、无 10 s 截断）；
- 报 mean / worst10 / worst1 / fall rate。

没有 full-clip eval 时，只能把 10 s 指标当“训练过程参考”，不要据此宣布 soft cap 更好。
