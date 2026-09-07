# 文档索引

所有文档按「主题-日期-语言」命名（见 `project-conventions-zh.md`）。
状态含义：**现行** = 当前有效、应以其为准；**历史** = 保留作记录，内容可能已过时；**已订正** = 顶部有订正说明。

## 项目与数据

| 文档 | 状态 | 内容 |
|---|---|---|
| `research-overview.md` | 现行 | 研究问题、10 任务 DomainNet 划分、主方法 `my_method`、指标定义 |
| `data-preparation.md` | 现行 | 数据目录结构、受控划分生成与验证、Git 规则 |
| `数据集使用差异说明.md` | 现行 | 本项目 crossed metadata 加载方式与 ICON 原始源码的差异 |
| `project-conventions-zh.md` | 现行 | 项目管理约定：命名、实验生命周期、登记、提交与清理规则 |

## ICON 8 任务 Pilot（实验线 `icon-8task`）

| 文档 | 状态 | 内容 |
|---|---|---|
| `icon-8task-pilot-execution-plan-zh.md` | 历史 / 已订正 | 原始执行方案。任务构成描述与实际数据不符，顶部有订正框 |
| `icon-8task-pilot-status-20260905-zh.md` | 历史 / 已订正 | 9 月 5 日执行现状：EPOCHS=3 冻结 bug、首轮有效结果、对实验设计的判断。「管线确定性」一说已订正 |
| `icon-8task-pilot-roadmap-zh.md` | 现行 | 对现状分析的重新评估、分阶段推进路线、验证门与预注册判读规则、不确定性根因与修复、阶段 1 结果、阶段 2 多种子结果与判读（§6：无可分辨效应）、风格磁铁效应的 val/test 确认（§6.7/§6.8） |
| `icon-style-negatives-plan-zh.md` | 现行 | 深度审查结论（掩码 CE 是磁铁效应的根因）、`--crossed-style-negatives` 干预设计（magnet / all_old）、预注册预测与护栏、验证门、第一轮 val 结果（淘汰，近因偏置机理，§六）、第二轮 detach 变体（§七） |

## 实验登记

| 文档 | 状态 | 内容 |
|---|---|---|
| `experiments/registry-zh.md` | 现行 | `results/runs/` 下每次运行的目的、参数、有效性与结论；新增运行必须登记 |

## 阅读顺序

1. 新成员：`../README.md` → `research-overview.md` → `data-preparation.md` → `project-conventions-zh.md`
2. 接手 ICON 实验：`icon-8task-pilot-roadmap-zh.md` → `icon-style-negatives-plan-zh.md` → `experiments/registry-zh.md` → `../AGENTS.md` 的 ICON 章节
