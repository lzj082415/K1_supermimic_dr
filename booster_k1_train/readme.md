# booster_train 本地修改记录

> 上游官方说明见 `README.md`（已加入 `.gitignore`，仅本地保留，不提交到 Git）。  
> 本文件用于记录你在本仓库的修改、环境约定与待办，便于协作与回溯。

## 环境

| 项目 | 说明 |
|------|------|
| Conda / venv | （填写，例如 `lzj-isaac_lab`） |
| Isaac Lab | （版本，例如 2.2） |
| Isaac Sim | （版本，例如 5.0） |
| booster_assets 路径 | （`pip install -e` 后的 `BOOSTER_ASSETS_DIR`） |

## 安装备忘

```bash
# booster_assets
cd /path/to/booster_assets && python -m pip install -e .

# booster_train
cd /path/to/booster_train && python -m pip install -e source/booster_train
```

## 修改记录

按时间倒序填写（日期 + 改了什么 + 原因）。

### YYYY-MM-DD

- **文件**：
- **改动**：
- **原因 / 备注**：

---

## 待办 / 协商项

- [ ] （与导师/同事待确认的事项）
- [ ] 

## 常用命令

```bash
python scripts/list_envs.py
python scripts/rsl_rl/train.py --task=<TASK_NAME> --headless --device cuda:0
python scripts/rsl_rl/play.py --task=<TASK_NAME> --checkpoint=<CHECKPOINT_PATH>
python scripts/csv_to_npz.py --headless --input_file=... --input_fps=... --output_name=...
```

## 与上游差异摘要


