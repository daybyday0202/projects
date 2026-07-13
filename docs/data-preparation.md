# 数据准备

## 本地结构

```text
data/domainnet/
├── images/
│   ├── clipart/<class>/<image>.jpg
│   ├── painting/<class>/<image>.jpg
│   ├── real/<class>/<image>.jpg
│   └── sketch/<class>/<image>.jpg
├── manifests/
│   ├── clipart_train.txt
│   ├── clipart_test.txt
│   ├── painting_train.txt
│   ├── painting_test.txt
│   ├── real_train.txt
│   ├── real_test.txt
│   ├── sketch_train.txt
│   └── sketch_test.txt
└── metadata/
    ├── controlled/                # 完整实验划分
    └── smoke/                     # 快速验证划分
```

原始清单中的路径必须保持 `domain/class_name/image.jpg` 格式，并相对于 `images/` 解析。

## 生成完整划分

```bash
.venv/bin/python scripts/prepare_domainnet_controlled.py \
  --manifests data/domainnet/manifests \
  --images data/domainnet/images \
  --output data/domainnet/metadata/controlled \
  --overwrite
```

脚本选择 20 个跨域样本充足的类别作为风格类候选，再选择 80 个 `real` 样本充足的类别，生成：

- `train.txt`、`val.txt`、`test.txt`
- `class_mapping.json`
- `task_config.json`
- `statistics.json`

## 验证

```bash
.venv/bin/python scripts/validate_domainnet.py \
  --metadata data/domainnet/metadata/controlled \
  --images data/domainnet/images
```

验证器检查元数据文件、类别 ID、域名称和引用的图片路径。

## Git 规则

图片和生成的 metadata 不提交 Git。八个原始 manifests、生成脚本和任务定义提交 Git，以便复现同一划分。源 ZIP 已在解压并核对图片后删除，避免本地保存两份相同数据。
