# DomainNet Cross-Domain Continual Learning

该项目研究一种更接近真实场景的类增量学习问题：模型持续学习新语义类别时，部分旧类别还会以新的视觉域或风格再次出现。

唯一训练入口是 `src/train.py`。主要方法 `my_method` 使用固定 Simplex ETF 语义骨架、域感知锚点、动态高斯微簇和特征蒸馏，在新类学习、旧类保持与风格适应之间取得平衡。

## 目录结构

```text
.
├── src/
│   ├── train.py                  # 唯一训练入口
│   ├── approach/                 # my_method、基线和消融方法
│   ├── datasets/                 # DomainNet 加载与任务标签映射
│   └── networks/                 # ResNet 和持续学习网络包装
├── scripts/
│   ├── prepare_domainnet_controlled.py
│   ├── validate_domainnet.py
│   ├── run_smoke.sh
│   └── run_domainnet_experiments.sh
├── data/domainnet/
│   ├── images/                   # 本地图片，不提交 Git
│   ├── manifests/                # 原始四域 train/test 清单
│   └── metadata/                 # 生成的受控任务划分，不提交 Git
├── results/
│   ├── runs/                     # 当前实验输出，不提交 Git
│   └── archive/                  # 本地历史结果归档，不提交 Git
└── docs/                         # 研究与数据准备说明
```

## 环境

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 数据准备

四个图片域应位于 `data/domainnet/images/{clipart,painting,real,sketch}`，八个原始清单位于 `data/domainnet/manifests/`。

生成完整的 100 类、10 任务受控划分：

```bash
.venv/bin/python scripts/prepare_domainnet_controlled.py --overwrite
.venv/bin/python scripts/validate_domainnet.py
```

更多细节见 [数据准备说明](docs/data-preparation.md)。

## 运行实验

先运行覆盖前四个任务和首次风格漂移的快速检查：

```bash
bash scripts/run_smoke.sh
```

单独运行主方法：

```bash
.venv/bin/python src/train.py \
  --datasets domainnet \
  --num-tasks 10 \
  --network resnet18 \
  --approach my_method \
  --nepochs 100 \
  --batch-size 128
```

运行统一配置下的基线、原型重放和主方法：

```bash
bash scripts/run_domainnet_experiments.sh
```

输出统一写入 `results/runs/<experiment>/`，包含 `config.json`、`results.json`、`training.log` 和热力图 PDF。

## 研究定义

每个任务引入 10 个 `real` 域新类；Task 3、5、7、9 额外让旧类分别以 `clipart`、`sketch`、`painting`、`clipart` 风格出现。完整研究假设、损失函数和指标解释见 [研究说明](docs/research-overview.md)。
