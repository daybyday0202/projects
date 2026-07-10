#!/usr/bin/env python3
"""
DomainNet 数据集下载脚本

DomainNet 是大规模跨域数据集，包含6个域：
- real: 真实图像
- clipart: 剪贴画风格
- sketch: 素描风格
- painting: 油画风格
- infograph: 信息图表
- quickdraw: 简笔画

本项目使用其中4个域：real, clipart, sketch, painting

下载方式：
1. 方式A: 使用 Kaggle API (推荐)
2. 方式B: 使用 gdown 从 Google Drive
3. 方式C: 手动下载

使用方法：
    # 方式A: Kaggle API
    pip install kaggle
    kaggle datasets download -d mei1963/domainnet -p ../data/domainnet --unzip
    
    # 方式B: 本脚本
    python download_domainnet.py --method gdown --output ../data/domainnet
"""

import os
import sys
import zipfile
import argparse
import shutil
from pathlib import Path


# ============ 下载源配置 ============

# Google Drive 文件ID (需要自行获取或更新)
# 建议从 https://github.com/northeastern-datalab/DomainNet-Datasets 获取最新链接
GDRIVE_IDS = {
    'real': None,       # 需要替换
    'clipart': None,
    'sketch': None,
    'painting': None,
    'infograph': None,
    'quickdraw': None,
}

# Kaggle 数据集名称
KAGGLE_DATASET = "mei1963/domainnet"


def check_gdown():
    """检查gdown是否安装"""
    try:
        import gdown
        return True
    except ImportError:
        return False


def check_kaggle():
    """检查kaggle是否安装且配置"""
    try:
        import kaggle
        # 检查是否配置了API密钥
        return os.path.exists(os.path.expanduser('~/.kaggle/kaggle.json'))
    except ImportError:
        return False


def download_with_kaggle(output_dir):
    """使用 Kaggle API 下载"""
    print("=" * 60)
    print("使用 Kaggle API 下载 DomainNet")
    print("=" * 60)
    
    if not check_kaggle():
        print("错误: Kaggle 未安装或未配置")
        print("请运行: pip install kaggle")
        print("并配置: ~/.kaggle/kaggle.json")
        return False
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        print(f"从 Kaggle 下载数据集到: {output_dir}")
        api.dataset_download_files(KAGGLE_DATASET, path=output_dir, unzip=True)
        
        print("Kaggle 下载完成!")
        return True
    except Exception as e:
        print(f"Kaggle 下载失败: {e}")
        return False


def download_with_gdown(output_dir, domains=None):
    """使用 gdown 从 Google Drive 下载"""
    print("=" * 60)
    print("使用 gdown 从 Google Drive 下载")
    print("=" * 60)
    
    if not check_gdown():
        print("正在安装 gdown...")
        os.system('pip install gdown')
    
    import gdown
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 注意: 这些ID需要更新为实际可用的链接
    # 建议从 https://github.com/northeastern-datalab/DomainNet-Datasets 获取
    print("\n警告: Google Drive 链接可能已过期")
    print("建议使用方法A (Kaggle) 或方法C (手动下载)")
    print()
    
    # 如果有可用的ID，尝试下载
    available_ids = {k: v for k, v in GDRIVE_IDS.items() if v}
    if not available_ids:
        print("没有可用的 Google Drive 链接")
        return False
    
    success_count = 0
    for domain in (domains or list(available_ids.keys())):
        if domain not in available_ids or not available_ids[domain]:
            continue
        
        output_path = os.path.join(output_dir, f'{domain}.zip')
        if os.path.exists(output_path):
            print(f"[{domain}] 已存在，跳过")
            success_count += 1
            continue
        
        print(f"[{domain}] 正在下载...")
        try:
            url = f'https://drive.google.com/uc?id={available_ids[domain]}'
            gdown.download(url, output_path, quiet=False)
            success_count += 1
        except Exception as e:
            print(f"[{domain}] 下载失败: {e}")
    
    return success_count > 0


def download_manual_instructions(output_dir):
    """显示手动下载说明"""
    print("=" * 60)
    print("手动下载说明")
    print("=" * 60)
    print(f"""
由于官方下载链接可能已失效，请使用以下方式之一下载 DomainNet：

方式A: Kaggle (推荐)
--------------------------
1. 安装 Kaggle API:
   pip install kaggle

2. 配置 API 密钥:
   - 访问 https://www.kaggle.com/account
   - 点击 "Create New API Token"
   - 将 kaggle.json 放到 ~/.kaggle/ 目录

3. 下载数据集:
   kaggle datasets download -d mei1963/domainnet -p {output_dir} --unzip

方式B: Hugging Face
--------------------------
1. 访问: https://huggingface.co/datasets/wltjr1007/DomainNet
2. 下载需要的域

方式C: 手动下载
--------------------------
1. 访问官方页面: http://ai.bu.edu/DomainNet/
2. 或访问 GitHub: https://github.com/northeastern-datalab/DomainNet-Datasets
3. 手动下载并解压到: {output_dir}

下载后运行预处理:
   python scripts/prepare_domainnet.py --input {output_dir} --output {output_dir}_filtered
""")


def download_http_fallback(output_dir, domains=None):
    """尝试HTTP下载（官方地址可能已失效）"""
    print("=" * 60)
    print("尝试 HTTP 下载 (可能已失效)")
    print("=" * 60)
    
    import urllib.request
    
    # 可能的备用URL
    URLs = [
        "http://csr.bu.edu/ftp/visDA/2019/",
        "https://mega.nz/folder/",  # 需要具体链接
    ]
    
    print("官方 HTTP 地址可能已失效")
    print("请使用 Kaggle 或手动下载方式")
    
    return False


def extract_all(output_dir):
    """解压所有zip文件"""
    print("\n" + "=" * 60)
    print("解压文件...")
    print("=" * 60)
    
    for item in os.listdir(output_dir):
        item_path = os.path.join(output_dir, item)
        
        if item.endswith('.zip'):
            print(f"解压: {item}")
            try:
                with zipfile.ZipFile(item_path, 'r') as zip_ref:
                    zip_ref.extractall(output_dir)
                print(f"  -> 完成")
            except Exception as e:
                print(f"  -> 失败: {e}")
        elif os.path.isdir(item_path):
            # 检查子目录是否有zip文件
            for subitem in os.listdir(item_path):
                if subitem.endswith('.zip'):
                    subitem_path = os.path.join(item_path, subitem)
                    print(f"解压: {subitem}")
                    try:
                        with zipfile.ZipFile(subitem_path, 'r') as zip_ref:
                            zip_ref.extractall(item_path)
                        print(f"  -> 完成")
                    except Exception as e:
                        print(f"  -> 失败: {e}")


def list_download_options():
    """列出下载选项"""
    print("=" * 60)
    print("DomainNet 下载方式")
    print("=" * 60)
    
    print(f"""
【方式A】Kaggle API (推荐)
--------------------------
状态: {"可用" if check_kaggle() else "未配置"}
命令: kaggle datasets download -d {KAGGLE_DATASET} -p <输出目录> --unzip

【方式B】gdown (Google Drive)
--------------------------
状态: {"可用" if check_gdown() else "未安装"}
注意: 需要有效的 Google Drive 链接

【方式C】手动下载
--------------------------
状态: 始终可用
步骤:
1. 访问 https://www.kaggle.com/datasets/mei1963/domainnet
2. 下载并解压
3. 使用 --manual 选项指定目录

【方式D】Hugging Face
--------------------------
状态: 可用
访问: https://huggingface.co/datasets/wltjr1007/DomainNet
""")


def main():
    parser = argparse.ArgumentParser(description='下载 DomainNet 数据集')
    parser.add_argument('--output', '-o', type=str, default='../data/domainnet',
                        help='输出目录 (默认: ../data/domainnet)')
    parser.add_argument('--domains', '-d', type=str, nargs='+',
                        choices=['real', 'clipart', 'sketch', 'painting', 'infograph', 'quickdraw', 'all'],
                        default=['real', 'clipart', 'sketch', 'painting'],
                        help='要下载的域')
    parser.add_argument('--extract', '-e', action='store_true',
                        help='下载后自动解压')
    parser.add_argument('--method', '-m', type=str,
                        choices=['kaggle', 'gdown', 'http', 'manual', 'list'],
                        default='list',
                        help='下载方式')
    parser.add_argument('--skip-extract', action='store_true',
                        help='跳过解压步骤')
    
    args = parser.parse_args()
    
    output_dir = os.path.abspath(args.output)
    
    # 处理 all 参数
    if 'all' in args.domains:
        domains = ['real', 'clipart', 'sketch', 'painting', 'infograph', 'quickdraw']
    else:
        domains = args.domains
    
    if args.method == 'list':
        list_download_options()
        return
    
    success = False
    
    if args.method == 'kaggle':
        success = download_with_kaggle(output_dir)
    elif args.method == 'gdown':
        success = download_with_gdown(output_dir, domains)
    elif args.method == 'http':
        success = download_http_fallback(output_dir, domains)
    elif args.method == 'manual':
        download_manual_instructions(output_dir)
        return
    
    if success and args.extract and not args.skip_extract:
        extract_all(output_dir)
    
    if success:
        print("\n" + "=" * 60)
        print("下载完成!")
        print(f"数据目录: {output_dir}")
        print("=" * 60)
        print("\n下一步: 运行预处理脚本")
        print(f"  python scripts/prepare_domainnet.py --input {output_dir}")
    else:
        download_manual_instructions(output_dir)


if __name__ == '__main__':
    main()
