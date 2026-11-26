# K1 SuperMimic DR — 核心训练代码

本仓库只含**可改代码与机器人资产**，不含动作库、仿真环境安装包、训练权重。

## 目录

| 路径 | 说明 |
|------|------|
| `booster_assets/` | K1 URDF / meshes / 少量内置 motions（`BOOSTER_ASSETS_DIR`） |
| `booster_k1_train/` | Isaac Lab 训练包（含 `supermimic_dr` 等） |
| `scripts/k1_multi/` | 启动 / 自动关机脚本 |

## 本机依赖（需自备）

- Isaac Sim + Isaac Lab（与现机一致的路径即可，或改 `run_isaacsim_python.sh`）
- 动作库自行拷贝，例如：
  - `CMU_R1_to_K1_50hz_full_adjusted`
  - `LAFAN1_G1_to_K1_50hz_full`
  - `ACCAD_R1_to_K1_50hz_full_adjusted`
- 多库合并时可用 symlink 目录，再传 `--motion_dir`

## 安装提示

```bash
# 资产包
pip install -e ./booster_assets

# 训练包（需已配置好 Isaac Lab 的 PYTHONPATH）
pip install -e ./booster_k1_train/source/booster_train
```

把脚本里的绝对路径改成你本机路径后再启动，例如：

```bash
bash scripts/k1_multi/run_k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_seed42.sh
```

## 当前 DR 默认（代码内）

- `actor_obs=proprio`，确定性策略
- 延迟 4–8 物理步（≈20–40 ms）
- 摩擦 μ ∈ **[0.3, 0.8]**（脚底；静摩擦 = 1.15×动摩擦）
- mass / motor / CoM / push / 扩展 context（mass、motor、delay）

## 不包含

- `gpufree-share/datasets/**` 动作数据  
- `*.pt` 权重、TensorBoard 日志、Isaac / `.venv`
