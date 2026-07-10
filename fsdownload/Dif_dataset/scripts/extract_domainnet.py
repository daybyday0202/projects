#!/usr/bin/env python3
"""
DomainNet 数据集提取脚本 - 按域重新编号版

从原始 domainnet/ 目录中提取被选中的类别，并为每个域重新编号 0, 1, 2, ...

新的目录结构（与 domainnet/ 完全一致）:
    domainnet_selected/
    ├── real/
    │   ├── 0/  (原始类名不变) → 类ID=0
    │   ├── 1/
    │   ├── ...
    │   ├── 99/ → 类ID=99
    │   ├── train.txt
    │   ├── val.txt
    │   └── test.txt
    ├── clipart/
    │   ├── 0/  (原始类0) → 类ID=0
    │   ├── 1/  (原始类1) → 类ID=1
    │   ├── ...
    │   ├── 14/ (原始类14) → 类ID=14
    │   ├── train.txt
    │   ├── val.txt
    │   └── test.txt
    ├── sketch/   (原始类5-9 → 新ID 0-4)
    └── painting/  (原始类0-4 → 新ID 0-4)

使用方法:
    python extract_domainnet.py --input ../data/domainnet --output ../data/domainnet_selected
"""

import os
import sys
import json
import random
import shutil
import argparse
from collections import defaultdict


# ============ Task 划分配置（必须与 prepare_domainnet.py 保持一致）============
TASK_CONFIG = {
    0: {'new_classes': list(range(0, 10)), 'style_classes': None, 'style_domain': None},
    1: {'new_classes': list(range(10, 20)), 'style_classes': None, 'style_domain': None},
    2: {'new_classes': list(range(20, 30)), 'style_classes': None, 'style_domain': None},
    3: {'new_classes': list(range(30, 40)), 'style_classes': list(range(0, 5)), 'style_domain': 'clipart'},
    4: {'new_classes': list(range(40, 50)), 'style_classes': None, 'style_domain': None},
    5: {'new_classes': list(range(50, 60)), 'style_classes': list(range(5, 10)), 'style_domain': 'sketch'},
    6: {'new_classes': list(range(60, 70)), 'style_classes': None, 'style_domain': None},
    7: {'new_classes': list(range(70, 80)), 'style_classes': list(range(0, 5)), 'style_domain': 'painting'},
    8: {'new_classes': list(range(80, 90)), 'style_classes': None, 'style_domain': None},
    9: {'new_classes': list(range(90, 100)), 'style_classes': list(range(10, 15)), 'style_domain': 'clipart'},
}


def get_domain_class_mapping(class_mapping, task_config):
    """
    计算每个域需要保留哪些原始类，以及如何重新编号。

    返回:
        {
            'real': {
                'selected': [0, 1, 2, ..., 99],  # 原始类ID
                'new_id': {0: 0, 1: 1, ..., 99: 99}  # 原始ID → 新ID（不变）
            },
            'clipart': {
                'selected': [0, 1, 2, 3, 4, 10, 11, 12, 13, 14],
                'new_id': {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9, ...},
                # 15个类，新ID范围 0-14
            },
            ...
        }
    """
    # 统计每个域需要哪些原始类
    domain_needed = defaultdict(set)
    for task_id, config in task_config.items():
        if config['style_classes'] and config['style_domain']:
            domain = config['style_domain']
            domain_needed[domain].update(config['style_classes'])
    # real 域需要全部100个类
    domain_needed['real'] = set(range(0, 100))

    result = {}
    for domain, selected in domain_needed.items():
        sorted_selected = sorted(selected)
        new_id = {orig: new for new, orig in enumerate(sorted_selected)}
        result[domain] = {
            'selected': sorted_selected,
            'new_id': new_id,
        }
        print(f"  [{domain}] 选中 {len(sorted_selected)} 个类, 新ID范围 0-{len(sorted_selected)-1}")

    return result


def get_class_name_to_id(class_mapping):
    """
    从 class_mapping.json 加载 name -> original_class_id 映射。
    class_mapping.json 格式: {"class_name": id} (id 范围 0-99)
    """
    with open(class_mapping, 'r') as f:
        mapping = json.load(f)
    # 反转: name -> original_id (注意json中id可能是int或string)
    return {k: int(v) for k, v in mapping.items()}


def read_txt_lines(filepath):
    """读取txt文件，返回行列表"""
    if not os.path.exists(filepath):
        return []
    with open(filepath, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def parse_txt_line(line):
    """
    解析一行原始txt数据。
    格式: clipart/aircraft_carrier/clipart_001_000018.jpg 0
    返回: (class_name, original_class_id, full_img_path)
    """
    parts = line.split()
    if len(parts) < 2:
        return None
    # parts[0]: clipart/aircraft_carrier/xxx.jpg
    # parts[1]: original_class_id
    path_parts = parts[0].split('/')
    if len(path_parts) < 3:
        return None
    domain = path_parts[0]
    class_name = path_parts[1]
    img_path = '/'.join(path_parts[1:])  # class_name/xxx.jpg
    original_id = int(parts[1])
    return class_name, original_id, img_path


def build_name_to_new_id(class_name_to_id, domain_map, domain):
    """
    为指定域构建 class_name -> new_class_id 的映射。
    """
    mapping = {}
    for name, orig_id in class_name_to_id.items():
        if orig_id in domain_map[domain]['new_id']:
            new_id = domain_map[domain]['new_id'][orig_id]
            mapping[name] = new_id
    return mapping


def extract_domain(domain, input_dir, output_dir, domain_map, name_to_new_id,
                   train_ratio=0.8, copy_images=True):
    """
    提取单个域的数据。

    Args:
        domain: 域名称 (real/clipart/sketch/painting)
        input_dir: 原始 domainnet 目录
        output_dir: domainnet_selected 目录
        domain_map: 每个域的类选择和重编号信息
        name_to_new_id: class_name -> new_class_id 映射
        train_ratio: 训练集比例
        copy_images: 是否复制图片文件
    """
    print(f"\n{'='*60}")
    print(f"处理域: {domain}")
    print('='*60)

    selected_orig_ids = set(domain_map[domain]['selected'])

    # 读取原始 txt
    train_txt = read_txt_lines(os.path.join(input_dir, f'{domain}_train.txt'))
    test_txt = read_txt_lines(os.path.join(input_dir, f'{domain}_test.txt'))

    print(f"  原始训练样本: {len(train_txt)}")
    print(f"  原始测试样本: {len(test_txt)}")

    # 筛选并转换
    def filter_and_convert(lines):
        converted = []
        for line in lines:
            parsed = parse_txt_line(line)
            if parsed is None:
                continue
            class_name, orig_id, img_path = parsed
            if orig_id not in selected_orig_ids:
                continue
            new_id = name_to_new_id.get(class_name)
            if new_id is None:
                continue
            # img_name 格式: class_name/xxx.jpg → 提取文件名
            img_name = os.path.basename(img_path)
            # 新的路径: new_id/img_name（子文件夹名是新ID）
            new_img_path = f"{new_id}/{img_name}"
            converted.append({
                'img_path': new_img_path,  # 指向新目录: 0/xxx.jpg, 14/xxx.jpg
                'new_id': new_id,
                'domain': domain,
            })
        return converted

    train_data = filter_and_convert(train_txt)
    test_data = filter_and_convert(test_txt)

    print(f"  筛选后训练样本: {len(train_data)}")
    print(f"  筛选后测试样本: {len(test_data)}")

    # 打乱训练集
    random.seed(42)
    random.shuffle(train_data)

    # 划分训练/验证
    split_idx = int(len(train_data) * train_ratio)
    val_data = train_data[split_idx:]
    train_data = train_data[:split_idx]

    print(f"  最终训练样本: {len(train_data)}")
    print(f"  最终验证样本: {len(val_data)}")
    print(f"  最终测试样本: {len(test_data)}")

    # 写入新的 txt 文件
    domain_out = os.path.join(output_dir, domain)
    os.makedirs(domain_out, exist_ok=True)

    def write_txt(filepath, data_list):
        lines = [f"{d['img_path']} {d['new_id']} {d['domain']}" for d in data_list]
        with open(filepath, 'w') as f:
            f.write('\n'.join(lines))

    write_txt(os.path.join(domain_out, 'train.txt'), train_data)
    write_txt(os.path.join(domain_out, 'val.txt'), val_data)
    write_txt(os.path.join(domain_out, 'test.txt'), test_data)

    # 复制图片
    if copy_images:
        print(f"  复制图片...")
        copied = 0
        skipped = 0
        for data_list in [train_data, val_data, test_data]:
            for item in data_list:
                # item['img_path']: new_id/img_name
                img_name = os.path.basename(item['img_path'])
                # 原始文件: input_dir/domain/英文类名/img_name
                # 需要从 class_mapping 反查英文名
                orig_class_name = None
                for name, nid in name_to_new_id.items():
                    if nid == item['new_id']:
                        orig_class_name = name
                        break
                if orig_class_name is None:
                    continue
                src = os.path.join(input_dir, domain, orig_class_name, img_name)
                dst_dir = os.path.join(output_dir, domain, str(item['new_id']))
                os.makedirs(dst_dir, exist_ok=True)
                dst = os.path.join(dst_dir, img_name)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    copied += 1
                else:
                    skipped += 1
        print(f"  复制完成: {copied} 新文件, {skipped} 已存在跳过")

    return {
        'train': len(train_data),
        'val': len(val_data),
        'test': len(test_data),
    }


def generate_class_mapping_files(output_dir, domain_map, class_name_to_id):
    """
    为每个域生成 class_name -> new_class_id 的映射文件，
    以及原始ID -> 英文名的反向映射。
    """
    for domain, info in domain_map.items():
        domain_dir = os.path.join(output_dir, domain)
        os.makedirs(domain_dir, exist_ok=True)

        # 原始类名 -> new_id
        name_to_new = {}
        for name, orig_id in class_name_to_id.items():
            if orig_id in info['new_id']:
                name_to_new[name] = info['new_id'][orig_id]

        mapping_file = os.path.join(domain_dir, 'class_mapping.json')
        with open(mapping_file, 'w') as f:
            json.dump(name_to_new, f, indent=2, ensure_ascii=False)

        print(f"  [{domain}] class_mapping.json: {len(name_to_new)} 个类")

    # 生成全局 task_config（按新编号）
    task_config_out = {}
    for task_id, config in TASK_CONFIG.items():
        new_config = {
            'new_classes': config['new_classes'].copy(),
            'style_classes': config['style_classes'].copy() if config['style_classes'] else None,
            'style_domain': config['style_domain'],
        }
        task_config_out[str(task_id)] = new_config

    task_config_file = os.path.join(output_dir, 'task_config.json')
    with open(task_config_file, 'w') as f:
        json.dump(task_config_out, f, indent=2)
    print(f"\n  task_config.json 已保存")


def print_summary(output_dir, domain_stats):
    """打印汇总信息"""
    print(f"\n{'='*60}")
    print("提取完成 - 汇总")
    print('='*60)

    total_train = 0
    total_val = 0
    total_test = 0
    for domain, stats in domain_stats.items():
        print(f"  [{domain}] train={stats['train']}, val={stats['val']}, test={stats['test']}")
        total_train += stats['train']
        total_val += stats['val']
        total_test += stats['test']

    print(f"\n  总计: train={total_train}, val={total_val}, test={total_test}")
    print(f"\n  输出目录: {output_dir}")
    print(f"\n  新目录结构示例:")
    print(f"    domainnet_selected/real/0/...")
    print(f"    domainnet_selected/real/99/...")
    print(f"    domainnet_selected/clipart/0/...")
    print(f"    domainnet_selected/clipart/14/...")
    print(f"    domainnet_selected/sketch/0/...")
    print(f"    domainnet_selected/sketch/4/...")
    print(f"    domainnet_selected/painting/0/...")
    print(f"    domainnet_selected/painting/4/...")


def verify_output(output_dir, domain_map):
    """验证输出"""
    print(f"\n{'='*60}")
    print("验证输出")
    print('='*60)

    all_ok = True
    for domain in domain_map.keys():
        domain_dir = os.path.join(output_dir, domain)
        for fname in ['train.txt', 'val.txt', 'test.txt', 'class_mapping.json']:
            fpath = os.path.join(domain_dir, fname)
            if os.path.exists(fpath):
                print(f"  [OK] {domain}/{fname}")
            else:
                print(f"  [MISSING] {domain}/{fname}")
                all_ok = False

    task_config = os.path.join(output_dir, 'task_config.json')
    if os.path.exists(task_config):
        print(f"  [OK] task_config.json")
    else:
        print(f"  [MISSING] task_config.json")
        all_ok = False

    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description='从原始 DomainNet 提取选中类别，按域重新编号 0, 1, 2, ...')
    parser.add_argument('--input', '-i', type=str,
                       default='../data/domainnet',
                       help='原始 domainnet 目录（包含 real/ real_train.txt 等）')
    parser.add_argument('--output', '-o', type=str,
                       default='../data/domainnet_selected',
                       help='输出目录')
    parser.add_argument('--train-ratio', '-r', type=float, default=0.8,
                       help='训练集比例 (默认: 0.8)')
    parser.add_argument('--no-copy', action='store_true',
                       help='仅生成 txt 和映射文件，不复制图片')
    parser.add_argument('--mapping', '-m', type=str,
                       default=None,
                       help='class_mapping.json 路径（默认: input/domainnet_filtered/class_mapping.json）')

    args = parser.parse_args()

    input_dir = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output)

    # 查找 class_mapping.json
    if args.mapping:
        class_mapping_path = os.path.abspath(args.mapping)
    else:
        # 尝试从 domainnet_filtered 读取
        potential = os.path.join(os.path.dirname(input_dir), 'domainnet_filtered', 'class_mapping.json')
        if os.path.exists(potential):
            class_mapping_path = potential
        else:
            class_mapping_path = os.path.join(input_dir, 'class_mapping.json')

    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"类别映射: {class_mapping_path}")

    if not os.path.exists(input_dir):
        print(f"错误: 输入目录不存在: {input_dir}")
        sys.exit(1)

    if not os.path.exists(class_mapping_path):
        print(f"错误: class_mapping.json 不存在: {class_mapping_path}")
        sys.exit(1)

    # 加载类名映射
    class_name_to_id = get_class_name_to_id(class_mapping_path)
    print(f"\n加载类别映射: {len(class_name_to_id)} 个类")

    # 计算每个域的类选择和重编号
    print(f"\n每个域的类选择:")
    domain_map = get_domain_class_mapping(class_name_to_id, TASK_CONFIG)

    # 为每个域构建 class_name -> new_id
    for domain in domain_map.keys():
        domain_map[domain]['name_to_new'] = build_name_to_new_id(
            class_name_to_id, domain_map, domain)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 生成 task_config.json（全局）
    generate_class_mapping_files(output_dir, domain_map, class_name_to_id)

    # 提取各域数据
    domain_stats = {}
    for domain in ['real', 'clipart', 'sketch', 'painting']:
        if domain not in domain_map:
            continue
        stats = extract_domain(
            domain=domain,
            input_dir=input_dir,
            output_dir=output_dir,
            domain_map=domain_map,
            name_to_new_id=domain_map[domain]['name_to_new'],
            train_ratio=args.train_ratio,
            copy_images=not args.no_copy,
        )
        domain_stats[domain] = stats

    # 汇总
    print_summary(output_dir, domain_stats)

    # 验证
    verify_output(output_dir, domain_map)

    print(f"\n{'='*60}")
    print("全部完成！")
    print('='*60)
    print(f"\n提示: 新目录中每个子文件夹(如 real/0/, clipart/0/)直接以数字为名，")
    print(f"      无需映射即可直接使用文件夹名作为类别标签。")
    print(f"\n下一步: 更新 dataset_config.py 将路径指向 domainnet_selected")


if __name__ == '__main__':
    main()
