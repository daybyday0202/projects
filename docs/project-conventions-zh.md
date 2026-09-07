# 项目管理约定

**日期**: 2026-09-05　**适用范围**: 本仓库全部代码、脚本、文档与实验产物

目的：让任何人（包括几周后的自己）能从仓库本身回答三个问题：现在有效的结论是什么、它来自哪次运行、那次运行是怎么跑出来的。

---

## 1. 目录与职责

| 目录 | 放什么 | 进 Git？ |
|---|---|---|
| `src/` | 训练代码。`src/train.py` 是主方法唯一入口；第三方方法放 `src/external/<name>/`，入口为 `python -m src.external.<name>.main` | 是 |
| `scripts/` | 可重复执行的流程脚本，前缀固定：`run_`（跑实验）、`test_`（验证门）、`verify_`（一致性检查）、`analyze_`（读结果出表）、`prepare_`/`validate_`（数据） | 是 |
| `docs/` | 研究、数据、方案、现状、路线文档；`docs/README.md` 是索引 | 是 |
| `docs/experiments/` | 实验登记表 | 是 |
| `data/domainnet/manifests/` | 原始清单 | 是 |
| `data/domainnet/{images,metadata}/` | 图片与生成划分 | 否 |
| `results/runs/<run>/` | 运行产物 | 否 |
| `tmp/` | 一切临时物：日志、worktree、调试输出 | 否（已 ignore） |
| 仓库根目录 | 只放 `README.md`、`AGENTS.md`、`requirements.txt`、配置文件。离线权重包、tar 等部署物不放仓库内；若必须暂放，路径需被 `.gitignore` 覆盖 | — |

## 2. 命名

- **运行目录**：`<实验线>-<用途>-<YYYYMMDD>-<HHMMSS>`，如 `icon-8task-pilot-20260905-171804`、`gate-group-metrics-full-20260905-183932`。多种子用 `<run>/seed_<s>/<config>/`。
- **实验线**：短横线小写，目前有 `icon-8task`、`gate`（验证）、主方法线待定名（建议 `mymethod-10task`）。
- **文档**：`<主题>-<YYYYMMDD 可选>-<语言>.md`，中文用 `-zh`；一个主题有多个阶段时用后缀区分：`-execution-plan`、`-status`、`-roadmap`、`-report`。
- **配置名**：ICON 四配置固定为 `adapter_only` / `adapter_cast` / `adapter_ic` / `adapter_cast_ic`，脚本与分析器都依赖这组名字。

## 3. 实验生命周期

```
方案 → 验证门 → 正式运行 → 判读 → 归档/决策
```

1. **方案**：写入 `docs/`，包含研究问题、配置、参数、**预注册判读规则**（在看到数据之前写下什么算有效应、什么算无效应）。
2. **验证门**：任何触及训练或评估路径的代码改动，必须先跑 `scripts/test_*.sh` 并通过；门的通过标准写在脚本头部注释和路线文档里。门未通过不得启动正式运行。
3. **正式运行**：只用 `scripts/run_*.sh` 启动，不手敲命令；启动时在 `docs/experiments/registry-zh.md` 登记。开发阶段对比用 `val` 集，`test` 集只用于最终报告。
4. **判读**：按预注册规则写结论，进入对应文档；结论必须给出运行目录名。
5. **归档**：有效运行保留；`失败` 与 `无效` 的运行在登记表中标注后可删除目录（登记表保留记录）。

## 4. 结果可信度的硬性检查（ICON 线）

- 日志中 `Unfreezing adapter` 计数必须等于 `num_tasks - 1`，否则该运行无效。
- `--epochs` 必须大于 `--num_freeze_epochs`（脚本已拒绝 ≤3）。
- 报告漂移相关结论时用 `group_summary`（按组/按域），不用 `final_average_accuracy`（任务等权、被 real 稀释约 12 倍）。
- 单种子差异不作结论；至少 3 种子并报告 std。
- 复现性：`main.py` 已固定 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.benchmark=False`、`torch.use_deterministic_algorithms(True)`（严格模式）。在此设置下同种子运行**必须逐位一致**，验证门阶段 3 以此为硬条件。不得放宽这些设置；确定性修复之前的运行（含 `icon-8task-pilot-20260905-171804`）与现行代码不可逐位比较，只能做数量级对照。根因见 roadmap §5。

## 5. Git 与提交

- 分支：一条实验线一个分支（当前 `icon-8task-experiment-20260905`），完成一个阶段合回 `main`。
- 提交时机：验证门通过后提交代码与文档；实验中途不提交半成品脚本。
- 提交内容：代码、脚本、文档、清单。**不提交** 图片、metadata、`results/`、`tmp/`、权重、tar 包、日志、PDF。
- 提交信息：首行 `<范围>: <做了什么>`，如 `icon: record per-group accuracy inside evaluate()`；正文写为什么与如何验证（门的运行目录）。
- 不留长期 stash；现有 `stash@{0}`（基于 bd54a59）应尽快检视：有用则提交，无用则 `git stash drop`。

## 6. 文档维护

- 新文档加入 `docs/README.md` 索引并标状态。
- 文档被后续发现推翻时不删除，改标 `历史`，并在顶部加订正框指向现行文档（先例：`icon-8task-pilot-execution-plan-zh.md`）。
- 数字必须能追溯到运行目录；文档中出现的每个准确率都应能在对应 `crossed_results.json` 或 `analysis.txt` 里找到。

## 7. 定期清理（每完成一个阶段）

- 删除登记表中标 `失败` / `可删` 的运行目录。
- `git worktree prune`；删除 `tmp/` 下已完成任务的日志。
- 检查 `git status` 无意外未跟踪文件。
