# DomainNet 实验运行指南

## 实验概述

DomainNet 跨域类增量学习实验模拟真实场景：
- 持续学习新的语义类别（从 Real 域）
- 同时适应旧类别的新风格/域迁移（Clipart、Sketch、Painting）

## 前置准备

### 1. 环境配置

确保已激活 cil 虚拟环境并安装依赖：
```bash
conda activate cil
pip install torch torchvision matplotlib numpy tensorboard
```

### 2. 数据准备

#### 数据目录结构
```
data/
├── domainnet_controlled/          # 元数据目录（已处理好的任务划分）
│   ├── train.txt                  # 格式: 图片路径 类别ID 域名
│   ├── val.txt
│   ├── test.txt
│   ├── task_config.json           # 10个任务的配置
│   └── class_mapping.json         # 类别名称到ID的映射
│
└── domainnet/                     # 原始图片目录
    ├── real/
    │   ├── aircraft_carrier/
    │   ├── airplane/
    │   └── ... (100个类别文件夹)
    ├── clipart/
    ├── sketch/
    └── painting/
```

#### 检查数据是否就绪
```bash
# 检查元数据文件
ls -la data/domainnet_controlled/

# 检查图片目录
ls -la data/domainnet/real/ | head -20
```

## 10个任务的详细配置

```
Task 0: 10个新类 (类别 0-9)   从 Real 域
Task 1: 10个新类 (类别 10-19)  从 Real 域
Task 2: 10个新类 (类别 20-29)  从 Real 域
Task 3: 10个新类 (类别 30-39)  从 Real + 5个旧类 (0-4) 从 Clipart 域 ⭐
Task 4: 10个新类 (类别 40-49)  从 Real 域
Task 5: 10个新类 (类别 50-59)  从 Real + 5个旧类 (5-9) 从 Sketch 域 ⭐
Task 6: 10个新类 (类别 60-69)  从 Real 域
Task 7: 10个新类 (类别 70-79)  从 Real + 5个旧类 (0-4) 从 Painting 域 ⭐
Task 8: 10个新类 (类别 80-89)  从 Real 域
Task 9: 10个新类 (类别 90-99)  从 Real + 5个旧类 (10-14) 从 Clipart 域 ⭐
```

关键挑战：
- **新语义学习**：每个任务都有10个从未见过的新类别
- **域迁移适应**：Task 3、5、7、9 需要重新学习已知类别的新风格
- **防止遗忘**：不能忘记之前学过的类别和域

## 运行单个实验

### 方法1：使用批处理脚本（推荐）

**Windows:**
```bash
# 编辑 run_single_experiment.bat，设置正确的数据路径
notepad run_single_experiment.bat

# 运行
run_single_experiment.bat
```

**Linux/Mac:**
```bash
# 编辑脚本，设置正确的数据路径
nano run_domainnet_experiments.sh

# 运行单个实验
cd Dif_dataset/main_code
bash ../../run_domainnet_experiments.sh
```

### 方法2：手动运行命令

```bash
cd Dif_dataset/main_code

# 基本命令（需要修改数据路径）
python main_domainnet.py \
  --gpu 0 \
  --seed 0 \
  --approach my_method \
  --network resnet18 \
  --nepochs 100 \
  --batch-size 128 \
  --lr 0.05 \
  --num-tasks 10 \
  --domainnet-path "E:/Git/实验/fsdownload/data/domainnet_controlled" \
  --domainnet-image-base-path "E:/Git/实验/fsdownload/data/domainnet" \
  --output-dir "../../outputs/my_method_test"
```

## 可用的学习方法

### 基线方法
```bash
--approach finetuning          # 朴素微调（上界，会严重遗忘）
--approach ewc --lamb 5000     # Elastic Weight Consolidation
--approach lwf --lamb 1        # Learning without Forgetting
```

### Semantic 增强方法
```bash
--approach semantic_ce                 # 语义感知交叉熵
--approach semantic_proto_replay       # 原型重放
--approach semantic_multi_proto_replay # 多原型重放
--approach semantic_ce_cluster         # 聚类增强
```

### 提出的方法
```bash
--approach my_method           # 你的主要研究方法
```

## 重要参数说明

### 必需参数
- `--domainnet-path`: 元数据目录路径（包含 train.txt, task_config.json）
- `--domainnet-image-base-path`: 图片根目录路径

### 训练参数
- `--nepochs 100`: 每个任务训练的epoch数（快速测试用3）
- `--batch-size 128`: 批大小（显存不足可降为64）
- `--lr 0.05`: 初始学习率
- `--network resnet18`: 骨干网络（resnet18/resnet50）

### 实验控制
- `--gpu 0`: GPU ID（如果有多张卡）
- `--seed 0`: 随机种子（可用0、1、2运行多次取平均）
- `--output-dir`: 结果保存目录

## 输出文件说明

实验完成后，在 `--output-dir` 指定的目录下会生成：

```
outputs/my_method_test/
├── config.json                    # 实验配置
├── results.json                   # 数值结果（准确率、遗忘率矩阵）
├── training.log                   # 训练日志
├── heat_map_*.pdf                 # 准确率热力图
└── forg_*.pdf                     # 遗忘率热力图
```

### results.json 结构
```json
{
  "acc_taw": [[...], ...],         # Task-Aware 准确率矩阵
  "acc_tag": [[...], ...],         # Task-Agnostic 准确率矩阵
  "forg_taw": [[...], ...],        # Task-Aware 遗忘率矩阵
  "forg_tag": [[...], ...],        # Task-Agnostic 遗忘率矩阵
  "summary": {
    "avg_acc_taw": 0.75,           # 平均准确率
    "avg_acc_tag": 0.68,
    "avg_forg_taw": 0.12,          # 平均遗忘率
    "avg_forg_tag": 0.18
  }
}
```

## 实验监控

### 训练过程中
```bash
# 实时查看训练日志
tail -f outputs/my_method_test/training.log

# 查看GPU使用情况
nvidia-smi -l 1
```

### 关键指标
- **Accuracy (准确率)**: 在所有已学习任务上的平均准确率
- **Forgetting (遗忘率)**: 与历史最高准确率相比的下降幅度
- **TAW vs TAG**: 
  - TAW (Task-Aware): 测试时知道任务ID
  - TAG (Task-Agnostic): 测试时不知道任务ID（更真实）

## 批量运行多个实验

编辑 `run_domainnet_experiments.sh` 来运行完整的对比实验：

```bash
# 运行所有基线方法
bash run_domainnet_experiments.sh

# 或者手动运行特定方法
cd Dif_dataset/main_code

# 循环运行多个seed
for seed in 0 1 2; do
  python main_domainnet.py \
    --gpu 0 --seed $seed \
    --approach my_method \
    --network resnet18 \
    --nepochs 100 \
    --batch-size 128 \
    --domainnet-path "../../data/domainnet_controlled" \
    --domainnet-image-base-path "../../data/domainnet" \
    --output-dir "../../outputs/my_method_seed${seed}"
done
```

## 常见问题

### Q1: 找不到数据文件
```
FileNotFoundError: [Errno 2] No such file or directory: '.../train.txt'
```
**解决**: 检查 `--domainnet-path` 和 `--domainnet-image-base-path` 是否正确

### Q2: 显存不足（OOM）
```
RuntimeError: CUDA out of memory
```
**解决**: 
- 降低 `--batch-size` (128 → 64 → 32)
- 使用更小的网络 (resnet50 → resnet18)

### Q3: 图片加载失败
```
FileNotFoundError: [Errno 2] No such file or directory: '.../real/class_name/image.jpg'
```
**解决**: 确保 `domainnet_image_base_path` 指向包含 real/clipart/sketch/painting 的目录

### Q4: 训练时间估算
- **完整实验** (100 epochs, 10 tasks): ~8-12 小时（GPU）
- **快速测试** (3 epochs, 10 tasks): ~20-30 分钟（GPU）

## 快速测试流程

用于验证代码和数据是否正常：

```bash
cd Dif_dataset/main_code

# 3个epoch的快速测试
python main_domainnet.py \
  --gpu 0 --seed 0 \
  --approach finetuning \
  --network resnet18 \
  --nepochs 3 \
  --batch-size 64 \
  --domainnet-path "你的路径/domainnet_controlled" \
  --domainnet-image-base-path "你的路径/domainnet" \
  --output-dir "../../outputs/quick_test"
```

如果能正常运行并在 `outputs/quick_test/` 生成结果文件，说明环境配置成功！

## 结果分析

运行完成后，查看关键指标：

```bash
# 查看最终结果
python -c "import json; r=json.load(open('outputs/my_method_test/results.json')); print('Avg Acc:', r['summary']['avg_acc_tag'], 'Avg Forg:', r['summary']['avg_forg_tag'])"

# 查看准确率热力图
# 使用PDF阅读器打开 outputs/my_method_test/heat_map_*.pdf
```
