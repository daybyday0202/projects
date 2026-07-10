#!/usr/bin/env python3
"""
将 DomainNet 数据集缩减为前 100 个类别（按字母序排列）。

结构：
  domainnet/
    clipart/          ← 完整 345 类
    painting/
    real/
    sketch/
    clipart_train.txt
    clipart_test.txt
    ...

输出：
  domainnet_use/
    clipart/          ← 仅前 100 类
    painting/
    real/
    sketch/
    clipart_train.txt  ← 仅包含前 100 类样本的 txt
    clipart_test.txt
    painting_train.txt
    painting_test.txt
    real_train.txt
    real_test.txt
    sketch_train.txt
    sketch_test.txt
"""

import os
import shutil
import argparse
from pathlib import Path


def get_first_n_classes(src_dir: Path, n: int) -> list[str]:
    """按字母序返回 src_dir 中前 n 个类别（子目录）名称列表。"""
    classes = sorted([d.name for d in src_dir.iterdir() if d.is_dir()])
    return classes[:n]


def copy_class_folders(src_dir: Path, dst_dir: Path, selected_classes: list[str]):
    """将 src_dir 中指定的类别文件夹复制到 dst_dir。"""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for cls in selected_classes:
        src_cls = src_dir / cls
        dst_cls = dst_dir / cls
        if src_cls.is_dir():
            shutil.copytree(src_cls, dst_cls)
            print(f"  复制类: {cls}")
        else:
            print(f"  警告: 类别目录不存在，跳过: {src_cls}")


def filter_txt_file(src_txt: Path, dst_txt: Path, selected_classes: set[str]):
    """从 src_txt 中筛选出仅属于 selected_classes 的行，写入 dst_txt。"""
    total_lines = 0
    kept_lines = 0
    with open(src_txt, "r", encoding="utf-8", errors="replace") as fin, \
         open(dst_txt, "w", encoding="utf-8") as fout:
        for line in fin:
            total_lines += 1
            parts = line.rstrip("\n").split()
            if not parts:
                continue
            # txt 格式: "<domain>/<class>/<filename> <label>"，取第一部分的中间段
            path_part = parts[0]
            # 路径形如 "clipart/aircraft_carrier/..."
            # 用 '/' 分割，取第二段为类别名
            segments = path_part.split("/")
            if len(segments) >= 2:
                cls = segments[1]
            else:
                cls = ""
            if cls in selected_classes:
                fout.write(line)
                kept_lines += 1
    print(f"  {src_txt.name}: {total_lines} 行 → {kept_lines} 行（保留 {len(selected_classes)} 类）")


def main():
    parser = argparse.ArgumentParser(description="构建 DomainNet 前 100 类子集")
    parser.add_argument(
        "--src",
        type=str,
        default="E:/Git/Class-incremental-learning-with-large-domain-shift-main/data/domainnet",
        help="原始 DomainNet 路径",
    )
    parser.add_argument(
        "--dst",
        type=str,
        default="E:/Git/Class-incremental-learning-with-large-domain-shift-main/data/domainnet_use",
        help="输出路径",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=100,
        help="保留的类别数量（默认 100）",
    )
    args = parser.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)
    n_classes = args.n

    # 四个风格域
    domains = ["clipart", "painting", "real", "sketch"]
    txt_suffixes = ["_train.txt", "_test.txt"]

    # ----------------------------------------------------------
    # 步骤 1：以 clipart 的类别顺序为基准（已验证四域类名一致）
    # ----------------------------------------------------------
    ref_dir = src_root / domains[0]
    selected_classes = get_first_n_classes(ref_dir, n_classes)
    selected_set = set(selected_classes)
    print(f"\n已选择前 {n_classes} 个类别（按字母序）:\n  {selected_classes}\n")

    # ----------------------------------------------------------
    # 步骤 2：复制类别文件夹
    # ----------------------------------------------------------
    print("=" * 60)
    print("复制类别文件夹 ...")
    print("=" * 60)
    for domain in domains:
        print(f"\n[{domain}]")
        src_dir = src_root / domain
        dst_dir = dst_root / domain
        copy_class_folders(src_dir, dst_dir, selected_classes)

    # ----------------------------------------------------------
    # 步骤 3：筛选 txt 文件
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("筛选 txt 文件 ...")
    print("=" * 60)
    for domain in domains:
        for suffix in txt_suffixes:
            src_txt = src_root / f"{domain}{suffix}"
            if src_txt.exists():
                dst_txt = dst_root / f"{domain}{suffix}"
                filter_txt_file(src_txt, dst_txt, selected_set)
            else:
                print(f"  警告: 文件不存在，跳过: {src_txt}")

    # ----------------------------------------------------------
    # 步骤 4：输出汇总
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("完成！输出结构：")
    print("=" * 60)
    for domain in domains:
        domain_dir = dst_root / domain
        n_copied = len([d for d in domain_dir.iterdir() if d.is_dir()]) if domain_dir.exists() else 0
        n_images = sum(len(list(d.iterdir())) for d in domain_dir.iterdir() if d.is_dir()) if domain_dir.exists() else 0
        print(f"  {domain}/         → {n_copied} 个类别文件夹, 约 {n_images} 张图片")
        for suffix in txt_suffixes:
            txt_path = dst_root / f"{domain}{suffix}"
            if txt_path.exists():
                with open(txt_path) as f:
                    n_lines = sum(1 for _ in f)
                print(f"  {domain}{suffix}  → {n_lines} 行")


if __name__ == "__main__":
    main()
