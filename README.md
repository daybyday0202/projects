# DomainNet Continual Learning Experiments

该项目包含 DomainNet 风格数据上的跨域类增量学习实验代码，以及 MNIST、CIFAR-100、SVHN 等数据集上的持续学习基线实现。

## 仓库内容

- `fsdownload/main_code/`：当前持续学习训练流水线，包括数据加载器、网络封装以及 Finetuning、EWC、iCaRL、LwF 等方法。
- `fsdownload/Dif_dataset/main_code/`：DomainNet 实验流水线和语义增强方法。
- `fsdownload/scripts/`：DomainNet 子集准备与校验工具。
- `fsdownload/Dif_dataset/scripts/`：DomainNet 下载、解压、划分和验证脚本。
- `*_train.txt`、`*_test.txt`：`clipart`、`painting`、`real`、`sketch` 四个域的数据清单。
- `fsdownload/DomainNet实验指南.md`：DomainNet 实验配置与运行说明。

## 数据说明

本地 DomainNet 图片和恢复用 ZIP 归档合计约 27 GB，且多个归档超过 GitHub 的 100 MB 单文件限制，因此不纳入 Git 历史。仓库保留数据清单和准备脚本，以便在本地恢复相同目录结构：

```text
clipart/class_name/image.jpg
painting/class_name/image.jpg
real/class_name/image.jpg
sketch/class_name/image.jpg
```

下载或准备数据后，请保持上述目录名以及清单中的相对路径不变。

## 环境安装

```bash
python3 -m pip install -r fsdownload/Dif_dataset/requirements.txt
```

## 快速运行

运行一个较小的持续学习实验：

```bash
python3 fsdownload/main_code/main.py \
  --datasets mnist \
  --num-tasks 5 \
  --network resnet32 \
  --seed 12342 \
  --nepochs 10 \
  --batch-size 128 \
  --approach lwf
```

运行 DomainNet 批量实验前，请先修改 `fsdownload/run_domainnet_experiments.sh` 中的 `DOMAINNET_META` 和 `DOMAINNET_IMAGES`：

```bash
bash fsdownload/run_domainnet_experiments.sh
```

检查准备好的 DomainNet 子集：

```bash
python3 fsdownload/scripts/check_domainnet_subset.py --help
```

训练生成的日志、检查点、PDF 图表和输出目录均由 `.gitignore` 排除。
