# ICON 8任务 Pilot 执行现状

**日期**: 2026-09-05
**实验代号**: icon-8task-pilot
**环境**: Linux，2x RTX 4090
**状态**: 实验已跑通，但**结果不足以支持任何结论**

本文档记录截至 2026-09-05 的实际执行情况、与原方案
（`icon-8task-pilot-execution-plan-zh.md`）的偏差，以及后续建议。

> **订正（2026-09-05 晚）**：本文属历史文档。对分析部分的重新评估见
> `icon-8task-pilot-roadmap-zh.md` §一；「管线是确定性的」一说已被证伪——同种子重跑在 adapter 解冻后
> 会出现单图级差异，根因是 SDPA memory-efficient 注意力反向不确定，已在 `main.py` 修复（roadmap §5）。
> 本文所列数字产生于修复之前，与现行代码不可逐位比较。

---

## 一、执行环境（已确认）

原方案附录 A 的环境描述为占位路径，实际配置如下：

```bash
source /opt/data/data/anaconda3/bin/activate
conda activate cil_project
```

- Python 3.9，torch 2.5.1，timm 1.0.29
- `which python` 应为 `/opt/data/data/anaconda3/envs/cil_project/bin/python`
- 不存在名为 `domainnet` 的 conda 环境

### 预训练权重

`TORCH_HOME` 环境变量为 `/data/models/torch`，因此 timm 在
`/data/models/torch/hub/checkpoints/` 下解析 checkpoint，**不是** `~/.cache/torch`。

ViT-B/16 in21k 权重从离线包安装：

```bash
bash domainnet-icon-server-bundle-20260906/install_model.sh /data/models/torch
```

- 大小 412815506 字节
- SHA256 `ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d`
- 已验证可离线加载（85.8M 参数，前向输出 `[2, 768]`），无网络请求

装错位置的症状：训练进程静默卡在下载 `storage.googleapis.com`，缓存目录里堆积
`.partial` 文件。

以上内容已同步到 `AGENTS.md`。

---

## 二、已修复的 bug：CAST 被静默禁用

### 症状

首轮实验（`results/runs/icon-8task-pilot-20260905-165337`）四个配置坍缩成两个值：

| 配置 | 最终平均 |
|---|---|
| `adapter_only` | 89.962054 |
| `adapter_cast` | 89.962054 |
| `adapter_ic` | 89.918155 |
| `adapter_cast_ic` | 89.918155 |

`adapter_only` 与 `adapter_cast` 的准确率矩阵**逐位相同**，结果文件仅
`cast_enabled`、`cast_branch_batches`、`cast_branch_tasks` 三个记账字段不同。

### 根因

`scripts/run_icon_8task_pilot.sh` 原设 `EPOCHS=3`，与 `--num_freeze_epochs` 的默认值
3 相撞。`src/external/icon/engine.py:501` 的解冻条件是：

```python
if epoch == args.num_freeze_epochs:
    # 解冻 adapter
```

epoch 只取 0/1/2，等号永不成立。日志证据：

```
Freezing adapter   出现 7 次（task 1-7）
Unfreezing adapter 出现 0 次
```

adapter 参数在 task 0 之后**全程冻结**。CAST 损失作用于 adapter
（`diff_adapter` 来自 `model.get_adapter()`），梯度全部落在 `requires_grad=False`
的参数上——损失照算、`cast_branch_batches` 照增，但对权重零影响。

副作用不止于 CAST：task 1-7 的 adapter 本身也从未训练过。

### 修复

`scripts/run_icon_8task_pilot.sh` 改为 `EPOCHS=5`（保持 `num_freeze_epochs=3`
与论文一致，每任务留 2 个 epoch 真实训练）。验证：`Freezing` 与 `Unfreezing`
现在成对出现（1:1）。

该陷阱已记入 `AGENTS.md`。

### 结论

`icon-8task-pilot-20260905-165337` 整轮**作废**，不可用于任何分析。

---

## 三、有效运行的结果

**运行目录**: `results/runs/icon-8task-pilot-20260905-171804`
**参数**: `SEED=20260905`，`EPOCHS=5`，`BATCH_SIZE=32`，`NUM_TASKS=8`
**耗时**: Round 1 各约 10.5 分钟，Round 2 各约 16.3 分钟

### 整体结果

| 配置 | CAST | IC | 最终平均 | vs baseline | 头节点数 |
|---|---|---|---|---|---|
| `adapter_only` | ✗ | ✗ | 91.070 | — | 80 |
| `adapter_cast` | ✓ | ✗ | 90.999 | −0.071 | 80 |
| `adapter_ic` | ✗ | ✓ | 91.051 | −0.019 | 86 |
| `adapter_cast_ic` | ✓ | ✓ | 91.171 | +0.101 | 86 |

四组两两均不相同，机制确认生效：CAST 分支执行 4040 batch（task 3-7），
IC 扩展 6 个节点（80 → 86）。

### 分歧起点

管线是**确定性的**——四组在 task 0/1/2 上逐位相同（**订正**：这只说明四组在前三个任务内没有分歧，
不能推出管线可逐位复现；后来发现同种子重跑在解冻后会有差异，见 roadmap §5）：

```
训练完 task0 后 task0: 98.250 / 98.250 / 98.250 / 98.250
训练完 task1 后 task1: 96.750 / 96.750 / 96.750 / 96.750
训练完 task2 后 task2: 94.875 / 94.875 / 94.875 / 94.875
```

首次分歧精确出现在 task 3（第一次风格漂移）：

```
训练完 task3 后、task0 上: only=92.500 cast=92.500 ic=93.375 cast_ic=93.250
adapter_only vs adapter_cast 首次分歧:
  训练完 task3 后、task2 上: only=93.125  cast=93.250
```

因此配置间差异是机制真实造成的，**不是随机数抖动**。

### 效应稳定性

| 配置 | 平均 delta | 逐任务标准差 | 正/负 |
|---|---|---|---|
| `adapter_cast` | −0.071 | 0.543 | 3/4 |
| `adapter_ic` | −0.019 | 1.031 | 4/3 |
| `adapter_cast_ic` | +0.101 | 0.795 | 5/3 |

均值比自身逐任务波动小一个数量级。同一配置可在 task 0 上 +1.25、task 5 上
−1.91。方向不稳定，单种子无法判断符号是否可复现。

### 漂移类表现

从 `ic_class_history` 提取（仅 IC 启用的两组有此数据）：

| | `adapter_ic` | `adapter_cast_ic` |
|---|---|---|
| 类 0-9 在 real 上 | 98.25 | 98.25 |
| 类 0-9 在漂移域上 | 90.80 | 91.20 |
| — clipart | 95.60 | 96.00 |
| — sketch | 88.00 | 88.80 |
| — painting | 88.80 | 88.80 |

**风格漂移造成 7.5 点掉分**（98.25 → 90.80）。

---

## 四、核心问题：实验设计对研究问题不敏感

### 量级对比

| | 幅度 |
|---|---|
| 风格漂移造成的掉点 | **7.5 点** |
| 四个配置之间的差异 | **0.17 点** |

要研究的问题（漂移掉 7.5 点）真实且严重，但四组配置在该问题上的区分度只有
其 1/40。

### 原因：漂移信号过于稀薄

实际 8 任务训练集构成：

| 来源 | 样本数 | 占比 |
|---|---|---|
| `real`（类 0-79，每任务 10 新类） | 35,182 | 91.9% |
| `clipart`（task 3 漂移，类 0-4） | 951 | 2.5% |
| `sketch`（task 5 漂移，类 5-9） | 814 | 2.1% |
| `painting`（task 7 漂移，类 0-4） | 1,329 | 3.5% |

- 漂移数据仅占 **8.1%**
- 80 个类中仅 **10 个**（0-9）经历过漂移，其余 70 个只见过 real
- 类 0-4 被漂移两次（clipart @ task3、painting @ task7），类 5-9 一次（sketch @ task5）
- 混合任务内部为 10 个新类 vs 5 个漂移类，且漂移样本量远小于新类

CAST 池化的对象里漂移信号本就稀薄，机制既没有失效的空间，也没有生效的空间。

### 对结论的影响

即使补做多种子实验，最可能的结果是「四组无显著差异」。但该结论的成因是
**漂移信号太弱、实验测不动**，而非「ICON 的任务级机制在混合任务下失效」。
后者才是有价值的发现，而当前数据**无法区分这两种解释**。

原方案 §9.2 已预见此风险，给出的方向是「更激进的混合任务（50% 旧类 vs 50% 新类）」。

---

## 五、次要问题

### 5.1 baseline 缺少 Old-Class 指标

`ic_class_history` 仅在 IC 启用时记录：

| 配置 | 记录条数 |
|---|---|
| `adapter_only` | 0 |
| `adapter_cast` | 0 |
| `adapter_ic` | 80 |
| `adapter_cast_ic` | 80 |

原方案第四节将 Old-Class TAG 定为「核心优化目标」，但 baseline 无此数据，
四组无法在该指标上完整对比。

可能的解法：`--crossed-ic-detection-diagnostic`（`engine.py:31`），该开关只记录
检测事件、不启用 IC 机制，且与 `--crossed-paper-ic` 互斥。**尚未验证**它是否
改变训练行为——需先确认加此开关后 `adapter_only` 结果与现有一致，否则不构成
同一对照。

### 5.2 方案文档场景描述与实际数据不符

`icon-8task-pilot-execution-plan-zh.md` 第一节描述的任务构成与
`data/domainnet/metadata/controlled/task_config.json` 实际生成的划分是两套设计：

| | 方案文档 | 实际数据 |
|---|---|---|
| 新类来源域 | task 0-1 clipart、2-3 painting、4-5 real、6-7 sketch、8 infograph | **全部来自 `real`** |
| 混合任务位置 | Task **2 / 4 / 6** | Task **3 / 5 / 7** |
| 域数量 | 5（含 infograph） | **4（无 infograph）** |
| 单次漂移规模 | 1 / 3 / 4 个旧类 | 固定 5 个旧类 |

`data/domainnet/images/` 与 `data/domainnet/manifests/` 中只有
clipart / painting / real / sketch，**不存在 infograph**。

实际划分遵循 `README.md` 与 `docs/research-overview.md` 的 10 任务设计
（task 3/5/7/9 漂移），`--num_tasks 8` 截断至 task 0-7。日志印证：

```
CAST branch active for crossed task 3; history_shifts=3, clusters=2
```

**影响**：方案第六节「任务级分析」全部围绕 Task 2/4/6 撰写，论文第 5 章亦
预规划了这三个任务的 breakdown。按实际数据应分析 **Task 3/5/7**。分析与
撰写前必须先订正本文档，否则会照着不存在的场景写结论。

### 5.3 `--num_tasks 8` 截断的代价

被排除的内容：

- task 9 的第 4 次漂移事件（clipart，类 10-14，825 样本）
- real 类 80-99（8,150 样本）

四次漂移事件只用到三次。

### 5.4 审计字段路径误导

`crossed_data_audit.json` 的 `metadata_path` 记录为
`/opt/data/data/Class-incremental-learning-with-large-domain-shift-main/data/domainnet_controlled`，
与实际传入的 `data/domainnet/metadata/controlled` 不符。

已核验 `train_manifest_sha256` 一致
（`6b42d53da4840f856bf702d10b50bfc77443de97e10a2404be97cdb4c9e456d1`），
`missing_images: 0`，**数据内容无误**，但该字段本身有误导性。

### 5.5 单种子

全部结果基于 `SEED=20260905` 单次运行，无误差棒。

---

## 六、建议的下一步

按优先级：

1. **订正 `icon-8task-pilot-execution-plan-zh.md`** —— 阻塞后续所有分析与撰写，
   耗时极短。需修正任务构成、混合任务编号、域列表、复现规模。

2. **重新生成漂移更密集的划分** —— 让实验对研究问题具备判别力的前提。
   需提高漂移类数量与样本占比，使 CAST 的任务级池化真正面临「单任务内两类
   异质信号」的压力。参考方案 §9.2 的 50/50 方向。

3. **验证 `--crossed-ic-detection-diagnostic` 无副作用，补齐 baseline 的
   Old-Class 数据** —— 使四组在核心指标上可比。

4. **多种子重跑（3-5 种子）** —— 在 2 完成后进行；在当前稀薄信号下先做多种子
   意义有限。

---

## 附：文件位置

- 作废运行：`results/runs/icon-8task-pilot-20260905-165337`
- 有效运行：`results/runs/icon-8task-pilot-20260905-171804`
- 每配置产出：`config.json`、`crossed_results.json`、`crossed_data_audit.json`、
  `stdout.log`、逐任务 `log_*_stats.txt`
