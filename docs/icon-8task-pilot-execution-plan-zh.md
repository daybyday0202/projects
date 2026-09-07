# ICON 8任务完整实验执行方案

> **订正（2026-09-05）**：本方案第一节的任务构成与实际数据不符。实际划分由
> `data/domainnet/metadata/controlled/task_config.json` 决定：新类**全部来自 real**，
> 混合任务在 **Task 3 / 5 / 7**（不是 2 / 4 / 6），每次固定 **5 个旧类**复现
> （3: 类 0-4 clipart；5: 类 5-9 sketch；7: 类 0-4 painting），**没有 infograph 域**。
> 第六节「任务级分析」中提到的 Task 2/4/6 应一律读作 Task 3/5/7。
> 现行执行方式与后续计划见 `icon-8task-pilot-roadmap-zh.md`，本文件仅作历史记录。

**日期**: 2026-09-05  
**实验代号**: icon-8task-pilot  
**执行环境**: Linux服务器，2x RTX 4090  
**预计总耗时**: 4-8小时（实验）+ 4-6小时（分析）+ 10-12小时（论文初稿）

---

## 一、研究问题

**核心问题**: ICON/VIL 的任务级假设（CAST 按任务池化 shift、IC 按任务扩展分类器）在**混合任务场景**下是否失效？

**混合任务定义**: 同一任务内既有新类首次出现，又有旧类以新风格复现。

**DomainNet 8任务场景**:
- Task 0: clipart 新类 0-9（基础任务）
- Task 1: clipart 新类 10-19
- Task 2: painting 新类 20-29 + 旧类 2 复现
- Task 3: painting 新类 30-39
- Task 4: real 新类 40-49 + 旧类 3/4/5 复现
- Task 5: real 新类 50-59
- Task 6: sketch 新类 60-69 + 旧类 6/7/8/9 复现
- Task 7: sketch 新类 70-79
- Task 8: infograph 新类 80-99（纯新类，无复现）

**已终止方向回避**: CTGM（梯度冲突）、prototype-gating（节点数偏置）、3-support floor（AMR 最小支持）。

---

## 二、实验设计

### 2.1 对比配置

| 配置名 | Adapter | CAST | IC | 说明 |
|--------|---------|------|----|----|
| `adapter_only` | ✓ | ✗ | ✗ | 仅 domain adapter，无 shift 池化，无节点扩展 |
| `adapter_cast` | ✓ | ✓ | ✗ | + CAST 任务级 shift 池化 |
| `adapter_ic` | ✓ | ✗ | ✓ | + IC 类级节点扩展 |
| `adapter_cast_ic` | ✓ | ✓ | ✓ | 完整 ICON（论文配置） |

### 2.2 超参数（与 5任务 smoke 一致）

```bash
SEED=20260905
DATA_ROOT="../../../data/domainnet"
EPOCHS=3
BATCH_SIZE=32
NUM_TASKS=8
```

### 2.3 执行策略

**并行方案**（充分利用 2 GPU）:
- **Round 1**: `adapter_only` (GPU0) + `adapter_cast` (GPU1)
- **Round 2**: `adapter_ic` (GPU0) + `adapter_cast_ic` (GPU1)

**每个配置预计耗时**: 1.5-2小时 × 8任务 ≈ 2小时  
**总实验耗时**: 2轮 × 2小时 = 4小时（理想）～ 8小时（含排错）

---

## 三、服务器执行步骤

### 3.1 环境准备

```bash
cd /path/to/domainnet-cil
git pull origin main

# 确认数据完整性
ls -lh data/domainnet/manifests/
# 应包含: clipart_*, painting_*, real_*, sketch_*, infograph_*

# 确认 VIL 代码
ls -lh tmp/external_sota/vil/
# 应包含: crossed_domainnet.py, crossed_ic.py, engine.py

# 激活环境（根据服务器实际情况调整）
source /path/to/venv/bin/activate
```

### 3.2 运行实验脚本

```bash
cd /path/to/domainnet-cil
bash scripts/run_icon_8task_pilot.sh
```

**脚本已配置**:
- 自动创建 `results/runs/icon-8task-pilot-<timestamp>/` 目录结构
- 每个配置的标准输出重定向到 `stdout.log`
- 并行执行 + 进度回显

### 3.3 监控进度

**实时查看某配置的训练日志**:
```bash
tail -f results/runs/icon-8task-pilot-*/adapter_only/stdout.log
```

**检查 GPU 占用**:
```bash
watch -n 1 nvidia-smi
```

**预期现象**:
- GPU0 和 GPU1 同时满载（~90%+ 利用率）
- 每个任务训练约 10-15 分钟
- Round 1 完成后自动启动 Round 2

---

## 四、评估指标

### 4.1 主要指标

| 指标 | 定义 | 目标 |
|------|------|------|
| **TAG** | Task-Agnostic 平均准确率（所有类） | 保持或提升 |
| **Old-Class TAG** | 仅复现旧类的平均准确率 | 核心优化目标 |
| **New-Class TAG** | 仅新类的平均准确率 | 保护指标 |
| **Recurrent Task Acc** | Task 2/4/6 的任务内准确率 | 关键诊断 |

### 4.2 成功标准

**Type 1（改进型）**:
- 任一配置在 Old-Class TAG 上显著优于 `adapter_only`（+2% 以上）
- 同时 Overall TAG 不下降（-0.5% 以内）

**Type 2（场景型）**:
- 证明 `adapter_cast_ic`（完整 ICON）在混合任务上**不是最优**
- 给出原因分析（任务级池化 vs 类级需求的不匹配）
- 提出针对性改进（即使改进幅度不大）

**底线**: 4个配置必须全部跑通，产生完整的 8任务学习曲线。

---

## 五、数据收集清单

实验完成后，从 `results/runs/icon-8task-pilot-*/` 收集：

### 5.1 必需文件

- [ ] `adapter_only/stdout.log`
- [ ] `adapter_cast/stdout.log`
- [ ] `adapter_ic/stdout.log`
- [ ] `adapter_cast_ic/stdout.log`
- [ ] 每个配置的 `results.json` 或等效指标文件
- [ ] 如有可视化：learning curves, confusion matrix

### 5.2 关键数值提取

对每个配置，提取：
```python
{
  "config": "adapter_cast_ic",
  "overall_tag": 72.3,
  "old_class_tag": 68.5,  # 类 2,3,4,5,6,7,8,9 的平均
  "new_class_tag": 73.1,
  "task_2_acc": 71.2,
  "task_4_acc": 69.8,
  "task_6_acc": 70.5,
  "final_adapter_count": 8,
  "final_node_count": 29  # 如果启用 IC
}
```

---

## 六、分析维度

### 6.1 配置间对比

**CAST 的作用**:
- 对比 `adapter_only` vs `adapter_cast`
- 对比 `adapter_ic` vs `adapter_cast_ic`
- 预期：CAST 在混合任务可能无效（因为池化整个任务）

**IC 的作用**:
- 对比 `adapter_only` vs `adapter_ic`
- 对比 `adapter_cast` vs `adapter_cast_ic`
- 预期：IC 可能有效（扩展了复现类的节点）

### 6.2 任务级分析

**Task 2（首个混合任务）**:
- 新类 20-29 vs 旧类 2
- CAST 是否错误地将二者池化为同一 shift？

**Task 4（多旧类复现）**:
- 新类 40-49 vs 旧类 3/4/5
- IC 扩展 3 个节点，是否改善了旧类准确率？

**Task 6（最大混合任务）**:
- 新类 60-69 vs 旧类 6/7/8/9
- 累积漂移是否已导致 adapter 饱和？

### 6.3 失败模式识别

如果所有配置效果相近：
- 说明 CAST 和 IC 在 8任务下都未发挥作用
- 论文角度：揭示任务级机制的局限性
- 改进方向：类级 CAST（class-wise shift detection）或 event-driven IC

---

## 七、论文初稿结构（预规划）

### Title（待定）
"Task-Level Assumptions Fail in Mixed Class-Incremental Scenarios: An Analysis of ICON on Sparse Style Recurrence"

### Abstract (150-200 words)
- 问题：现有 CIL 方法假设任务内类同质
- 场景：DomainNet 混合任务（新类 + 旧类复现）
- 发现：ICON 的 CAST（任务级）和 IC（类级）效果不匹配
- 贡献：8任务对比实验 + 失效分析 + 改进方向

### 1. Introduction
- CIL 中的 domain shift 问题
- 现有方法的任务级假设
- 真实场景的复杂性（sparse recurrence）
- 本文贡献：首个系统评估 ICON 在混合任务下的工作

### 2. Related Work
- Class-Incremental Learning (iCaRL, LwF, FACIL baseline)
- Domain Adaptation in CIL (VIL/ICON, AMR)
- CAST 机制（adapter clustering）
- IC 机制（dynamic classifier expansion）

### 3. Problem Formulation
- 8-task DomainNet 设置
- 混合任务定义
- Sparse style recurrence 统计

### 4. Method Analysis
- ICON 原论文假设
- 混合任务下的机制失配
- 4 个 ablation 配置的理论预期

### 5. Experiments
- 实验设置（数据、超参、硬件）
- 4 配置对比结果
- 任务级 breakdown（Task 2/4/6 详细分析）
- 可视化：learning curves, recurrent class accuracy

### 6. Discussion
- CAST 为何失效（任务级池化 vs 类级需求）
- IC 的部分有效性
- 改进方向：class-wise CAST, event-driven expansion

### 7. Conclusion
- 任务级假设在混合场景下不足
- 需要更细粒度的机制
- 本工作为后续研究提供基准

### 8. Limitations and Future Work
- 仅在 DomainNet 验证
- 未实现完整的类级 CAST（留作 future work）
- 硬件限制（未测试更大规模）

---

## 八、时间线（24小时倒排）

| 时间段 | 任务 | 产出 | 负责人 |
|--------|------|------|--------|
| **H0-H8** | 运行 8任务实验 | 4 个配置的完整日志 | 服务器自动执行 |
| **H8-H10** | 收集数据，提取指标 | `results_summary.json` | 你（手动或脚本） |
| **H10-H14** | 绘制图表，分析失效模式 | 3-5 张关键图 + 分析笔记 | 你 + 我辅助 |
| **H14-H18** | 写 Introduction + Related Work | 论文前 2 节 | 我主笔 + 你审校 |
| **H18-H20** | 写 Experiments + Results | 论文核心章节 | 我主笔 + 你审校 |
| **H20-H22** | 写 Discussion + Conclusion | 论文后 2 节 | 我主笔 + 你审校 |
| **H22-H24** | 整合全文，格式调整 | 完整初稿 PDF | 共同完成 |

**风险缓冲**: 如果实验耗时超过 8小时，压缩分析时间（H10-H14 → H10-H12），论文初稿可以简化 Related Work。

---

## 九、失败应对

### 9.1 实验失败（某配置崩溃）

**症状**: CUDA OOM, NaN loss, 代码报错  
**应对**:
1. 降低 `BATCH_SIZE=16`（牺牲速度）
2. 单 GPU 串行执行（牺牲并行）
3. 保留成功的配置，论文中诚实说明失败原因

### 9.2 结果无显著差异

**症状**: 4 个配置 TAG 都在 ±1% 以内  
**应对**:
- **不是失败！** 这本身是有价值的 negative result
- 论文角度：CAST 和 IC 在 8任务下效果中性
- 改进方向：更激进的混合任务（50% 旧类 vs 50% 新类）

### 9.3 时间不足

**应对**:
- 优先保证 Experiments 和 Results 章节完整
- Introduction 和 Related Work 可以用模板快速填充
- Discussion 可以简化为 1 页要点

---

## 十、下一步行动

### 你需要做的（服务器端）

1. **立即执行**:
   ```bash
   cd /path/to/domainnet-cil
   git pull
   bash scripts/run_icon_8task_pilot.sh
   ```

2. **监控**（可选但建议）:
   - 开一个 tmux/screen 会话
   - 每小时检查一次 GPU 状态和日志

3. **实验完成后**:
   - 将 `results/runs/icon-8task-pilot-*/` 整个目录打包
   - 发给我或提交到 git（如果文件不大）

### 我需要做的（本地端）

1. **等待实验结果**（H0-H8）
2. **准备论文模板**（H8-H10）:
   - LaTeX 框架
   - 图表脚本（Python/matplotlib）
3. **分析 + 撰写**（H10-H24）

---

## 附录A：快速验证清单

实验开始前，在服务器上运行：

```bash
# 1. 确认 Python 环境
python --version  # 应为 3.8+
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

# 2. 确认数据完整性
python scripts/validate_domainnet.py

# 3. 确认 VIL 代码可导入
cd tmp/external_sota/vil
python -c "from crossed_domainnet import DomainNetCrossedDataset; print('OK')"

# 4. 确认输出目录可写
mkdir -p results/runs/test_write && rmdir results/runs/test_write

# 5. 干跑脚本（不实际执行）
bash -n scripts/run_icon_8task_pilot.sh  # 检查语法
```

全部通过后，再执行正式实验。

---

**方案结束。请确认无误后提交 git，我在实验结果回来后继续推进论文撰写。**
