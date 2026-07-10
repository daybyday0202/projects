# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a continual/incremental learning research codebase implementing multiple approaches for mitigating catastrophic forgetting in neural networks. The project focuses on class-incremental learning where models learn new tasks sequentially without forgetting previously learned knowledge.

Two main implementations exist:
- `main_code/` - Simplified baseline implementation
- `Dif_dataset/main_code/` - Extended implementation with semantic-based methods and domain shift experiments

## Running Experiments

### Basic Experiment (main_code)
```bash
cd main_code
python main.py --datasets cifar100 --num-tasks 5 --approach finetuning --network resnet18 --nepochs 200 --lr 0.1 --batch-size 64
```

### Advanced Experiment (Dif_dataset)
```bash
cd Dif_dataset/main_code
python main.py --gpu 0 --seed 0 --datasets cifar100 --num-tasks 4 --approach semantic_ce --network resnet32 --nepochs 200 --lr 0.1 --batch-size 64 --num-workers 4
```

### DomainNet Cross-Domain Experiments

DomainNet experiments test **cross-domain class-incremental learning** where the model faces both new semantic classes and domain shifts simultaneously.

**Quick start:**
```bash
cd Dif_dataset/main_code
python main_domainnet.py --gpu 0 --seed 0 \
  --approach my_method \
  --network resnet18 \
  --nepochs 100 \
  --batch-size 128 \
  --lr 0.05 \
  --domainnet-path "path/to/domainnet_controlled" \
  --domainnet-image-base-path "path/to/domainnet"
```

**Using provided batch scripts:**
```bash
# Windows
run_single_experiment.bat

# Linux/Mac
bash run_domainnet_experiments.sh
```

### Key Parameters
- `--approach`: Learning method (see Available Approaches below)
- `--datasets`: Dataset name (cifar100, mnist, svhn, domainnet)
- `--num-tasks`: Number of incremental tasks
- `--network`: Base architecture (resnet18, resnet32, resnet50)
- `--nepochs`: Training epochs per task
- `--lr`: Initial learning rate
- `--batch-size`: Batch size for training
- `--seed`: Random seed for reproducibility

## Architecture

### Core Components

**Incremental Learning Base Class** (`approach/incremental_learning.py`)
- `Inc_Learning_Appr`: Abstract base class for all continual learning approaches
- Defines train loop with pre_train_process, train_loop, post_train_process hooks
- Handles learning rate scheduling, warmup, and model checkpointing
- Each approach inherits from this and implements specific methods

**Network Wrapper** (`networks/network.py`)
- `LLL_Net`: Lifelong learning network wrapper
- Manages dynamic head expansion for new tasks
- Maintains `task_offset` and `task_cls` for multi-head architectures
- Supports both single-head (task-agnostic) and multi-head (task-aware) evaluation

**Data Loading** (`datasets/`)
- `get_loaders()`: Returns train/val/test loaders for all tasks
- `dataset_config`: Configuration mapping for supported datasets
- `ExemplarsDataset`: Memory buffer management for replay-based methods
- Task construction handles class-incremental splits

### Available Approaches

**Baseline Methods** (in both main_code and Dif_dataset):
- `finetuning`: Naive fine-tuning baseline
- `ewc`: Elastic Weight Consolidation
- `lwf`: Learning without Forgetting
- `icarl`: Incremental Classifier and Representation Learning

**Semantic Methods** (Dif_dataset only):
- `semantic_ce`: Semantic-aware cross-entropy
- `semantic_ewc`: Semantic-enhanced EWC
- `semantic_lwf`: Semantic-enhanced LwF
- `semantic_icarl`: Semantic-enhanced iCARL
- `semantic_er_ce`: Semantic experience replay with CE
- `semantic_proto_replay`: Prototype-based semantic replay
- `semantic_multi_proto_replay`: Multi-prototype semantic replay
- `semantic_ce_proto_compare`: Semantic CE with prototype comparison
- `semantic_ce_cluster`: Semantic CE with clustering

**Proposed Method**:
- `my_method`: Custom approach (main research contribution, 63KB implementation)

### Evaluation Metrics

The main.py scripts compute two types of accuracy matrices:
- `acc_taw`: Task-Aware accuracy (knows task identity at test time)
- `acc_tag`: Task-Agnostic accuracy (doesn't know task identity)
- `forg_taw/forg_tag`: Forgetting metrics computed as max_previous_acc - current_acc

Results are visualized as heatmaps saved to PDF files.

## DomainNet Cross-Domain Class-Incremental Learning

### Experimental Design

DomainNet experiments simulate a realistic scenario where:
1. **New semantic classes** arrive continuously (Real domain)
2. **Domain shifts** occur for previously learned classes (Clipart, Sketch, Painting domains)

**Task Configuration (10 tasks, 100 classes total):**
- **Task 0-2**: Learn 30 new classes (0-29) from Real domain only
- **Task 3**: Learn 10 new classes (30-39) from Real + 5 old classes (0-4) from **Clipart** ✨
- **Task 4**: Learn 10 new classes (40-49) from Real domain only
- **Task 5**: Learn 10 new classes (50-59) from Real + 5 old classes (5-9) from **Sketch** ✨
- **Task 6**: Learn 10 new classes (60-69) from Real domain only
- **Task 7**: Learn 10 new classes (70-79) from Real + 5 old classes (0-4) from **Painting** ✨
- **Task 8**: Learn 10 new classes (80-89) from Real domain only
- **Task 9**: Learn 10 new classes (90-99) from Real + 5 old classes (10-14) from **Clipart** ✨

This design tests the model's ability to:
- Learn new semantic concepts without forgetting old ones
- Adapt to domain shifts for previously learned classes
- Handle both challenges simultaneously (tasks 3, 5, 7, 9)

### Data Structure

DomainNet requires two directories:

1. **Metadata directory** (`domainnet_controlled/`):
   - `train.txt`, `val.txt`, `test.txt`: Format: `image_path class_id domain`
   - `task_config.json`: Task-wise class and domain assignments
   - `class_mapping.json`: Class name to ID mapping

2. **Image directory** (`domainnet/`):
   ```
   domainnet/
   ├── real/
   │   └── class_name/
   │       └── *.jpg
   ├── clipart/
   ├── sketch/
   └── painting/
   ```

### Dataset Preparation Scripts

```bash
# Download DomainNet dataset
python Dif_dataset/scripts/download_domainnet.py

# Extract downloaded archives
python Dif_dataset/scripts/extract_domainnet.py

# Prepare dataset structure
python Dif_dataset/scripts/prepare_domainnet.py

# Create controlled task splits (generates train.txt, task_config.json, etc.)
python Dif_dataset/scripts/prepare_domainnet_controlled.py \
  --input-dir data/domainnet \
  --output-dir data/domainnet_controlled \
  --num-classes 100 \
  --style-rich-classes 20

# Verify dataset integrity
python Dif_dataset/scripts/verify_domainnet.py
```

### Key DomainNet Parameters

- `--domainnet-path`: Path to metadata directory (train.txt, task_config.json)
- `--domainnet-image-base-path`: Path to actual image directory
- `--num-tasks`: Always 10 for the standard configuration
- `--network`: resnet18 (recommended) or resnet50
- `--batch-size`: 128 (default), reduce if OOM
- `--nepochs`: 100 (standard), or 3 for quick testing

## Experiment Calibration System

This repository includes an `experiment-calibration/` package for systematic research experiment tracking. This is an auxiliary tool, not part of the core continual learning code.

To use the experiment calibration system, refer to [experiment-calibration/README.md](experiment-calibration/README.md) for initialization and usage instructions.

## Project Structure

```
fsdownload/
├── main_code/                    # Simplified baseline implementation
│   ├── approach/                 # Learning approaches (finetuning, ewc, lwf, icarl)
│   ├── datasets/                 # Data loading utilities
│   ├── networks/                 # Neural network architectures
│   └── main.py                   # Entry point for basic experiments
├── Dif_dataset/                  # Extended implementation
│   ├── main_code/
│   │   ├── approach/             # Extended approaches including semantic methods
│   │   ├── datasets/             # Extended data handling with DomainNet
│   │   ├── networks/             # Network architectures
│   │   ├── main.py               # Entry point for extended experiments
│   │   └── main_domainnet.py    # DomainNet-specific experiments
│   ├── scripts/                  # Dataset preparation scripts
│   ├── outputs/                  # Experimental results (config.json, results.json)
│   └── requirements.txt          # Python dependencies
├── scripts/                      # Additional utility scripts
└── experiment-calibration/       # Experiment tracking system (optional)
```

## Dependencies

Install required packages:
```bash
pip install torch>=1.7.1 torchvision>=0.8.2 matplotlib numpy tensorboard
```

Or using the requirements file:
```bash
pip install -r Dif_dataset/requirements.txt
```

## Output Files

Experiments save results in JSON format under `Dif_dataset/outputs/<experiment_name>/`:
- `config.json`: Experiment configuration and hyperparameters
- `results.json`: Accuracy and forgetting metrics

Visualization outputs:
- `heat_map_show.pdf`: Accuracy heatmap across tasks
- `fog.pdf`: Forgetting heatmap across tasks

## Code Conventions

- All Chinese comments in the code translate to:
  - "数据类别如下：每个task用括号表示，括号里是该task包含的类别" = "Data classes are as follows: each task is shown in parentheses, with classes contained in that task"
  - "当前epoch为" = "Current epoch is"
  - "task X上的结果为" = "Results on task X"
  - "准确率" = "Accuracy"
  - "遗忘率" = "Forgetting rate"
  - "训练完毕" = "Training completed"
  - "遗忘程度如下" = "Forgetting levels as follows"

- Seed management: Use `--seed` parameter for reproducibility
- GPU selection: Use `--gpu` parameter (Dif_dataset) or defaults to GPU 0
- The codebase assumes CUDA availability; CPU fallback is implemented but may be slow

## Adding New Approaches

To implement a new continual learning approach:

1. Create a new file in `approach/` inheriting from `Inc_Learning_Appr`
2. Implement the `Appr` class with required methods:
   - `train_epoch(t, trn_loader)`: Single epoch training logic
   - `eval(t, tst_loader)`: Evaluation logic
   - `criterion(t, outputs, targets)`: Loss computation
3. Add approach name to `approach/__init__.py` in `__all__`
4. Optionally override:
   - `extra_parser()`: Add custom CLI arguments
   - `exemplars_dataset_class()`: Specify replay buffer type
   - `pre_train_process()`, `post_train_process()`: Task boundary hooks

The base class handles optimizer setup, learning rate scheduling, and checkpointing automatically.
