#!/usr/bin/env python3
"""
DomainNet 数据预处理脚本 - 适配 domainnet_use 目录版

读取已解压的 domainnet_use/ 目录中的 *_train.txt / *_test.txt，
生成实验所需的 domainnet_filtered/ 目录（含 task_config.json、class_mapping.json）。

数据格式（domainnet_use/ 中的 txt 文件）:
    domain/class_name/file.jpg class_id(原始ID，不连续)

使用方法：
    cd Dif_dataset
    python scripts/prepare_domainnet.py --input ../data/domainnet_use --output ../data/domainnet_filtered
"""

import os
import sys
import json
import random
import argparse


# ============ Task 划分配置（基于重映射后的连续ID 0-99） ============
# new_classes: 当前任务新增类别（来自 real 域）
# style_classes: 旧类的新风格（来自 style_domain 域）
TASK_CONFIG = {
    0: {'new_classes': list(range(0, 10)),   'style_classes': None,              'style_domain': None},
    1: {'new_classes': list(range(10, 20)),  'style_classes': None,              'style_domain': None},
    2: {'new_classes': list(range(20, 30)),  'style_classes': None,              'style_domain': None},
    3: {'new_classes': list(range(30, 40)),  'style_classes': list(range(0, 5)), 'style_domain': 'clipart'},
    4: {'new_classes': list(range(40, 50)),  'style_classes': None,              'style_domain': None},
    5: {'new_classes': list(range(50, 60)),  'style_classes': list(range(5, 10)),'style_domain': 'sketch'},
    6: {'new_classes': list(range(60, 70)),  'style_classes': None,              'style_domain': None},
    7: {'new_classes': list(range(70, 80)),  'style_classes': list(range(0, 5)), 'style_domain': 'painting'},
    8: {'new_classes': list(range(80, 90)),  'style_classes': None,              'style_domain': None},
    9: {'new_classes': list(range(90, 100)), 'style_classes': list(range(10, 15)),'style_domain': 'clipart'},
}


def get_needed_classes():
    """获取每个域需要加载的重映射后类ID集合"""
    needed = {
        'real':     set(range(0, 100)),
        'clipart':  set(),
        'sketch':   set(),
        'painting': set(),
    }
    for config in TASK_CONFIG.values():
        if config['style_classes'] and config['style_domain']:
            needed[config['style_domain']].update(config['style_classes'])
    return needed


def build_class_remapping(input_dir):
    """
    从 domainnet_use/real_train.txt 收集所有实际类别ID，
    按升序排列后映射为连续的 0, 1, 2, ... 99。

    返回:
        original_to_new: {原始ID: 新ID}
        id_to_name: {新ID: class_name}
    """
    orig_ids = set()
    id_to_classname = {}

    real_train = os.path.join(input_dir, 'real_train.txt')
    if not os.path.exists(real_train):
        print(f"错误: 找不到 {real_train}")
        return None, None

    with open(real_train, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(' ', 1)
            if len(parts) != 2:
                continue
            img_path, cid_str = parts
            cid = int(cid_str)
            orig_ids.add(cid)
            if cid not in id_to_classname:
                # 路径格式: real/class_name/file.jpg
                id_to_classname[cid] = img_path.split('/')[1]

    sorted_ids = sorted(orig_ids)
    if len(sorted_ids) != 100:
        print(f"警告: 找到 {len(sorted_ids)} 个类别（期望100），继续处理...")

    original_to_new = {orig: new for new, orig in enumerate(sorted_ids)}
    id_to_name = {original_to_new[orig]: name for orig, name in id_to_classname.items()}

    print(f"类别重映射: {len(sorted_ids)} 个类别，原始ID {sorted_ids[0]}-{sorted_ids[-2]}, {sorted_ids[-1]} → 新ID 0-{len(sorted_ids)-1}")
    return original_to_new, id_to_name


def read_txt_file(filepath, needed_new_ids, original_to_new):
    """
    读取 domainnet_use 格式的 txt 文件，筛选所需类别，并重映射类别ID。
    返回: [(img_path, new_class_id, domain), ...]
    """
    samples = []
    if not os.path.exists(filepath):
        print(f"  [警告] 文件不存在: {filepath}")
        return samples

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(' ', 1)
            if len(parts) != 2:
                continue
            img_path, orig_cid_str = parts
            orig_cid = int(orig_cid_str)
            if orig_cid not in original_to_new:
                continue  # 不在映射表中（非目标100类）
            new_cid = original_to_new[orig_cid]
            if new_cid not in needed_new_ids:
                continue
            domain = img_path.split('/')[0]
            samples.append((img_path, new_cid, domain))
    return samples


def build_filtered_dataset(input_dir, output_dir, original_to_new, train_ratio=0.8, seed=42):
    """读取 domainnet_use/，按需筛选，写入 domainnet_filtered/"""
    print("\n" + "=" * 60)
    print("筛选并合并数据...")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    needed = get_needed_classes()
    domains = ['real', 'clipart', 'sketch', 'painting']

    all_train, all_test = [], []
    for domain in domains:
        needed_ids = needed[domain]
        if not needed_ids:
            print(f"  {domain}: 无需加载")
            continue

        train_file = os.path.join(input_dir, f'{domain}_train.txt')
        test_file  = os.path.join(input_dir, f'{domain}_test.txt')

        trn = read_txt_file(train_file, needed_ids, original_to_new)
        tst = read_txt_file(test_file,  needed_ids, original_to_new)
        print(f"  {domain}: 训练 {len(trn)}, 测试 {len(tst)}")
        all_train.extend(trn)
        all_test.extend(tst)

    random.seed(seed)
    random.shuffle(all_train)
    split = int(len(all_train) * train_ratio)
    train_samples = all_train[:split]
    val_samples   = all_train[split:]

    def write_file(path, samples):
        with open(path, 'w') as f:
            for img_path, cid, domain in samples:
                f.write(f"{img_path} {cid} {domain}\n")

    write_file(os.path.join(output_dir, 'train.txt'), train_samples)
    write_file(os.path.join(output_dir, 'val.txt'),   val_samples)
    write_file(os.path.join(output_dir, 'test.txt'),  all_test)

    print(f"\n写入完成: train={len(train_samples)}, val={len(val_samples)}, test={len(all_test)}")
    return len(train_samples), len(val_samples), len(all_test)


def generate_task_config(output_dir):
    """将 TASK_CONFIG 写入 task_config.json"""
    config = {str(k): v for k, v in TASK_CONFIG.items()}
    with open(os.path.join(output_dir, 'task_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    print("task_config.json 已保存")


def save_class_mapping(output_dir, id_to_name):
    """保存 {class_name: new_id} 映射"""
    mapping = {name: new_id for new_id, name in id_to_name.items()}
    with open(os.path.join(output_dir, 'class_mapping.json'), 'w') as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)
    print(f"class_mapping.json 已保存（{len(mapping)} 个类别）")


def verify_output(output_dir):
    required = ['train.txt', 'val.txt', 'test.txt', 'class_mapping.json', 'task_config.json']
    print("\n验证输出:")
    all_ok = True
    for fn in required:
        fp = os.path.join(output_dir, fn)
        if os.path.exists(fp):
            size = os.path.getsize(fp)
            print(f"  [OK] {fn} ({size} bytes)")
        else:
            print(f"  [缺失] {fn}")
            all_ok = False
    return all_ok


def main():
    parser = argparse.ArgumentParser(description='预处理 DomainNet (domainnet_use) 数据集')
    parser.add_argument('--input', '-i', default='../data/domainnet_use',
                        help='domainnet_use 目录（含 *_train.txt 等）')
    parser.add_argument('--output', '-o', default='../data/domainnet_filtered',
                        help='输出目录')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='训练/验证切分比例（默认 0.8）')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    input_path  = os.path.abspath(args.input)
    output_path = os.path.abspath(args.output)
    print(f"输入目录: {input_path}")
    print(f"输出目录: {output_path}")

    if not os.path.exists(input_path):
        print(f"错误: 输入目录不存在: {input_path}")
        sys.exit(1)

    os.makedirs(output_path, exist_ok=True)

    # 建立类别重映射
    original_to_new, id_to_name = build_class_remapping(input_path)
    if original_to_new is None:
        sys.exit(1)

    save_class_mapping(output_path, id_to_name)

    trn_n, val_n, tst_n = build_filtered_dataset(
        input_path, output_path, original_to_new,
        train_ratio=args.train_ratio, seed=args.seed
    )

    generate_task_config(output_path)
    verify_output(output_path)

    print("\n" + "=" * 60)
    print("预处理完成!")
    print(f"  训练: {trn_n}  验证: {val_n}  测试: {tst_n}")
    print(f"  输出: {output_path}")
    print("=" * 60)


if __name__ == '__main__':
    main()