#!/usr/bin/env python3
"""
DomainNet 数据集验证脚本

功能：
1. 检查数据集完整性
2. 验证类别数量
3. 检查图像格式
4. 验证Task划分
5. 生成数据报告

使用方法：
    python verify_domainnet.py --input ../data/domainnet_filtered
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict
from PIL import Image


# ============ Task 划分配置 ============
TASK_CONFIG = {
    0: {'new_classes': list(range(1, 11)), 'style_classes': None, 'style_domain': None},
    1: {'new_classes': list(range(11, 21)), 'style_classes': None, 'style_domain': None},
    2: {'new_classes': list(range(21, 31)), 'style_classes': None, 'style_domain': None},
    3: {'new_classes': list(range(31, 41)), 'style_classes': list(range(1, 6)), 'style_domain': 'clipart'},
    4: {'new_classes': list(range(41, 51)), 'style_classes': None, 'style_domain': None},
    5: {'new_classes': list(range(51, 61)), 'style_classes': list(range(6, 11)), 'style_domain': 'sketch'},
    6: {'new_classes': list(range(61, 71)), 'style_classes': None, 'style_domain': None},
    7: {'new_classes': list(range(71, 81)), 'style_classes': list(range(1, 6)), 'style_domain': 'painting'},
    8: {'new_classes': list(range(81, 91)), 'style_classes': None, 'style_domain': None},
    9: {'new_classes': list(range(91, 101)), 'style_classes': list(range(11, 16)), 'style_domain': 'clipart'},
}


def verify_directory_structure(base_path):
    """验证目录结构"""
    print("=" * 60)
    print("1. 验证目录结构")
    print("=" * 60)
    
    required_files = ['train.txt', 'test.txt', 'class_mapping.json']
    
    errors = []
    warnings = []
    
    # 检查文件
    for filename in required_files:
        file_path = os.path.join(base_path, filename)
        if not os.path.exists(file_path):
            errors.append(f"缺少文件: {filename}")
        else:
            print(f"[OK] 文件存在: {filename}")
    
    return errors, warnings


def verify_class_coverage(base_path, mapping_file=None):
    """验证类别覆盖"""
    print("\n" + "=" * 60)
    print("2. 验证类别覆盖")
    print("=" * 60)
    
    errors = []
    warnings = []
    
    # 加载映射
    mapping = {}
    if mapping_file and os.path.exists(mapping_file):
        with open(mapping_file, 'r') as f:
            mapping = json.load(f)
    
    # 从 train.txt/test.txt 中收集实际使用的类别和域
    train_file = os.path.join(base_path, 'train.txt')
    test_file = os.path.join(base_path, 'test.txt')
    
    used_classes = set()
    used_domains = set()
    
    for filepath in [train_file, test_file]:
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        path_part = parts[0]  # e.g. ambulance/sketch_004_000072.jpg
                        class_id = int(parts[1])
                        used_classes.add(class_id)
                        domain = path_part.split('/')[1].split('_')[0] if '/' in path_part else path_part.split('_')[0]
                        used_domains.add(domain)
    
    print(f"使用的类别: {len(used_classes)} 个")
    print(f"使用的域: {sorted(used_domains)}")
    
    # 检查是否覆盖了所有需要的类 (1-100)
    all_needed = set(range(1, 101))
    missing_classes = all_needed - used_classes
    if missing_classes:
        errors.append(f"缺少类别: {sorted(missing_classes)}")
    else:
        print("[OK] 所有 100 个类别都已覆盖")
    
    # 检查是否覆盖了 task 配置中需要的域
    task_domains = set()
    for config in TASK_CONFIG.values():
        if config['style_domain']:
            task_domains.add(config['style_domain'])
    
    missing_domains = task_domains - used_domains
    if missing_domains:
        errors.append(f"缺少域: {missing_domains}")
    else:
        print("[OK] 所有任务需要的域都已覆盖")
    
    return errors, warnings


def verify_task_split(base_path, mapping_file=None):
    """验证Task划分"""
    print("\n" + "=" * 60)
    print("4. 验证Task划分")
    print("=" * 60)
    
    errors = []
    warnings = []
    
    # 加载映射: name -> id
    name_to_id = {}
    if mapping_file and os.path.exists(mapping_file):
        with open(mapping_file, 'r') as f:
            name_to_id = json.load(f)
    id_to_name = {int(v): k for k, v in name_to_id.items()}
    
    # 检查train.txt和test.txt
    train_file = os.path.join(base_path, 'train.txt')
    test_file = os.path.join(base_path, 'test.txt')
    
    if not os.path.exists(train_file):
        errors.append("train.txt 不存在")
        return errors, warnings
    
    if not os.path.exists(test_file):
        errors.append("test.txt 不存在")
        return errors, warnings
    
    # 加载划分文件
    with open(train_file, 'r') as f:
        train_lines = [line.strip() for line in f if line.strip()]
    
    with open(test_file, 'r') as f:
        test_lines = [line.strip() for line in f if line.strip()]
    
    print(f"训练集: {len(train_lines)} 样本")
    print(f"测试集: {len(test_lines)} 样本")
    
    # 统计每个Task的样本
    for task_id, config in TASK_CONFIG.items():
        new_classes = config['new_classes']
        style_classes = config['style_classes']
        style_domain = config['style_domain']
        
        # 用 ID -> 英文名 来匹配 train.txt 中的路径
        # 格式: class_name/clipart_fmt_xxx.jpg 或 class_name/sketch_fmt_xxx.jpg
        new_class_names = [id_to_name.get(cid, str(cid)) for cid in new_classes]
        train_count = sum(1 for line in train_lines
                         if any(line.startswith(f'{cn}/') for cn in new_class_names))
        test_count = sum(1 for line in test_lines
                        if any(line.startswith(f'{cn}/') for cn in new_class_names))

        print(f"Task {task_id}: 新类 {len(new_classes)} 类, "
              f"训练 {train_count}, 测试 {test_count}")

        # 检查混合Task
        if style_classes and style_domain:
            style_class_names = [id_to_name.get(cid, str(cid)) for cid in style_classes]
            # 路径格式: class_name/clipart_fmt_xxx.jpg 或 class_name/sketch_fmt_xxx.jpg
            # 域名前没有下划线，如 alarm_clock/sketch_003_... 或 The_Eiffel_Tower/clipart_309_...
            style_train = sum(1 for line in train_lines
                            if f'/{style_domain}_' in line and
                            any(line.startswith(f'{cn}/') for cn in style_class_names))
            style_test = sum(1 for line in test_lines
                           if f'/{style_domain}_' in line and
                           any(line.startswith(f'{cn}/') for cn in style_class_names))
            
            print(f"         旧类风格: {style_domain} {len(style_classes)} 类, "
                  f"训练 {style_train}, 测试 {style_test}")
    
    return errors, warnings


def generate_report(base_path, all_errors, all_warnings):
    """生成验证报告"""
    print("\n" + "=" * 60)
    print("验证报告")
    print("=" * 60)
    
    report = {
        'base_path': base_path,
        'errors': all_errors,
        'warnings': all_warnings,
        'status': 'PASS' if len(all_errors) == 0 else 'FAIL',
    }
    
    if all_errors:
        print(f"\n错误 ({len(all_errors)}):")
        for error in all_errors[:20]:  # 最多显示20个
            print(f"  - {error}")
        if len(all_errors) > 20:
            print(f"  ... 还有 {len(all_errors) - 20} 个错误")
    
    if all_warnings:
        print(f"\n警告 ({len(all_warnings)}):")
        for warning in all_warnings[:20]:
            print(f"  - {warning}")
        if len(all_warnings) > 20:
            print(f"  ... 还有 {len(all_warnings) - 20} 个警告")
    
    if not all_errors:
        print("\n[SUCCESS] 数据集验证通过!")
    else:
        print("\n[FAIL] 数据集验证失败，请修复上述错误")
    
    # 保存报告
    report_file = os.path.join(base_path, 'verification_report.json')
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n报告已保存: {report_file}")
    
    return report


def main():
    parser = argparse.ArgumentParser(description='验证 DomainNet 数据集')
    parser.add_argument('--input', '-i', type=str,
                       default='../data/domainnet_filtered',
                       help='数据集目录')
    parser.add_argument('--skip-image-check', action='store_true',
                       help='跳过图像文件检查')
    parser.add_argument('--skip-dim-check', action='store_true',
                       help='跳过尺寸检查')
    
    args = parser.parse_args()
    
    input_path = os.path.abspath(args.input)
    
    print(f"验证目录: {input_path}")
    print()
    
    if not os.path.exists(input_path):
        print(f"错误: 目录不存在: {input_path}")
        sys.exit(1)
    
    all_errors = []
    all_warnings = []
    
    # 1. 目录结构
    errors, warnings = verify_directory_structure(input_path)
    all_errors.extend(errors)
    all_warnings.extend(warnings)
    
    # 2. 类别覆盖
    mapping_file = os.path.join(input_path, 'class_mapping.json')
    errors, warnings = verify_class_coverage(input_path, mapping_file)
    all_errors.extend(errors)
    all_warnings.extend(warnings)
    
    # 3. 图像文件 - 直接从 train.txt 抽样验证
    if not args.skip_image_check:
        print("\n" + "=" * 60)
        print("3. 验证图像文件")
        print("=" * 60)
        
        img_errors = []
        img_warnings = []
        
        train_file = os.path.join(input_path, 'train.txt')
        if os.path.exists(train_file):
            with open(train_file, 'r') as f:
                sample_lines = [line.strip() for line in f if line.strip()][:200]
            
            domainnet_root = os.path.dirname(os.path.dirname(input_path))
            domain_stats = defaultdict(lambda: {'total': 0, 'valid': 0, 'corrupt': 0})
            
            for line in sample_lines:
                parts = line.split()
                if len(parts) < 3:
                    continue
                rel_path = parts[0]   # ambulance/sketch_004_000072.jpg
                domain = parts[2]     # sketch / real / clipart / painting
                img_name = rel_path.split('/')[1]  # sketch_004_000072.jpg
                full_path = os.path.join(domainnet_root, domain, rel_path)
                domain_stats[domain]['total'] += 1
                
                if os.path.exists(full_path):
                    try:
                        with Image.open(full_path) as img:
                            img.verify()
                        with Image.open(full_path) as img:
                            w, h = img.size
                            if w < 32 or h < 32:
                                img_warnings.append(f"[{rel_path}] 尺寸过小: {w}x{h}")
                            domain_stats[domain]['valid'] += 1
                    except Exception as e:
                        img_errors.append(f"[{rel_path}] 损坏: {str(e)}")
                        domain_stats[domain]['corrupt'] += 1
                else:
                    domain_stats[domain]['corrupt'] += 1
            
            for domain, stat in domain_stats.items():
                print(f"[{domain}] 抽检 {stat['total']}, "
                      f"有效 {stat['valid']}, 损坏 {stat['corrupt']}")
            
            if img_errors:
                print(f"\n损坏图像 ({len(img_errors)}):")
                for e in img_errors[:10]:
                    print(f"  - {e}")
            if img_warnings:
                print(f"\n警告 ({len(img_warnings)}):")
                for w in img_warnings[:10]:
                    print(f"  - {w}")
            
            all_errors.extend(img_errors)
            all_warnings.extend(img_warnings)
    
    # 4. Task划分
    errors, warnings = verify_task_split(input_path, mapping_file)
    all_errors.extend(errors)
    all_warnings.extend(warnings)
    
    # 5. 图像尺寸分布 - 从 train.txt 抽样统计
    if not args.skip_dim_check:
        print("\n" + "=" * 60)
        print("5. 检查图像尺寸分布 (抽样)")
        print("=" * 60)
        
        train_file = os.path.join(input_path, 'train.txt')
        if os.path.exists(train_file):
            with open(train_file, 'r') as f:
                sample_lines = [line.strip() for line in f if line.strip()]
            
            domainnet_root = os.path.dirname(os.path.dirname(input_path))
            domain_sizes = defaultdict(list)
            
            for line in sample_lines:
                parts = line.split()
                if len(parts) < 3:
                    continue
                rel_path = parts[0]   # ambulance/sketch_xxx.jpg
                domain = parts[2]     # sketch / real / clipart / painting
                full_path = os.path.join(domainnet_root, domain, rel_path)
                if not os.path.exists(full_path):
                    continue
                try:
                    with Image.open(full_path) as img:
                        w, h = img.size
                        domain_sizes[domain].append((w, h))
                except:
                    pass
            
            for domain, sizes in sorted(domain_sizes.items()):
                if sizes:
                    widths = [s[0] for s in sizes]
                    heights = [s[1] for s in sizes]
                    print(f"[{domain}] 抽检 {len(sizes)} 张, "
                          f"宽: {min(widths)}-{max(widths)}, 高: {min(heights)}-{max(heights)}, "
                          f"均值: {sum(widths)//len(widths)}x{sum(heights)//len(heights)}")
    
    # 生成报告
    generate_report(input_path, all_errors, all_warnings)
    
    if all_errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
