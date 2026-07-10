#!/usr/bin/env python3
"""
检查 domainnet_use 文件夹的内容完整性。

检查项：
  1. 四个域目录均存在，且类别数均为 n
  2. 四个域之间类别名完全一致（无缺失/多余/拼写差异）
  3. 四个 txt 文件均存在
  4. 每个 txt 中每行的类别名都落在选中的前 n 类中
  5. 每个 txt 中记录的图片数量与对应类别文件夹中的实际图片数量一致
  6. 每个域中每个类别文件夹的图片数量与对应 txt 中出现的次数一致
  7. dst 中的每个类别文件夹与 src 中同名文件夹的图片数量一致
"""

import os
import argparse
import json
from pathlib import Path
from collections import defaultdict


# ---------- 辅助函数 ----------

def get_first_n_classes(src_dir: Path, n: int) -> list[str]:
    """按字母序返回 src_dir 中前 n 个类别目录名称列表。"""
    classes = sorted([d.name for d in src_dir.iterdir() if d.is_dir()])
    return classes[:n]


def parse_txt(txt_path: Path) -> tuple[dict[str, int], dict[str, set[str]]]:
    """
    解析 txt 文件，返回两个 dict：
      class_count  : {class_name: 出现次数}
      class_images : {class_name: {image_filename, ...}}
    """
    class_count = defaultdict(int)
    class_images = defaultdict(set)

    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            path_part = parts[0]  # e.g. "clipart/aircraft_carrier/xxx.jpg"
            segments = path_part.split("/")
            if len(segments) >= 2:
                cls = segments[1]
                fname = segments[-1] if len(segments) >= 3 else ""
            else:
                cls = ""
                fname = ""
            class_count[cls] += 1
            if fname:
                class_images[cls].add(fname)

    return dict(class_count), dict(class_images)


def count_images_in_folder(domain_dir: Path, cls: str) -> int:
    """统计类别文件夹中的图片文件数量。"""
    cls_dir = domain_dir / cls
    if not cls_dir.is_dir():
        return 0
    return sum(1 for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"))


# ---------- 检查函数 ----------

def check_domains_exist(dst_root: Path, domains: list[str], n_classes: int) -> dict:
    """检查 1: 四个域目录存在且类别数正确。"""
    result = {"ok": True, "details": []}
    for domain in domains:
        domain_dir = dst_root / domain
        if not domain_dir.is_dir():
            result["ok"] = False
            result["details"].append(f"  [FAIL] 域目录不存在: {domain_dir}")
            continue
        actual = len([d for d in domain_dir.iterdir() if d.is_dir()])
        if actual != n_classes:
            result["ok"] = False
            result["details"].append(f"  [FAIL] {domain}/ 类别数 {actual} ≠ 期望 {n_classes}")
        else:
            result["details"].append(f"  [OK]   {domain}/ 类别数 = {actual}")
    return result


def check_class_consistency(dst_root: Path, domains: list[str]) -> dict:
    """检查 2: 四个域之间的类别名完全一致。"""
    result = {"ok": True, "details": [], "class_sets": {}}
    all_classes = set()
    for domain in domains:
        domain_dir = dst_root / domain
        classes = set(d.name for d in domain_dir.iterdir() if d.is_dir()) if domain_dir.is_dir() else set()
        result["class_sets"][domain] = classes
        all_classes = classes if not all_classes else all_classes & classes
        result["details"].append(f"  {domain}/ 共 {len(classes)} 个类别")

    # 检查交集是否等于每个集合
    for domain in domains:
        diff = result["class_sets"][domain] - all_classes
        if diff:
            result["ok"] = False
            result["details"].append(f"  [FAIL] {domain}/ 存在其他域没有的类别: {diff}")

    if result["ok"]:
        result["details"].append(f"  [OK]   四域类别完全一致，共 {len(all_classes)} 个")
    return result


def check_txt_exist(dst_root: Path, domains: list[str]) -> dict:
    """检查 3: 八个 txt 文件均存在。"""
    result = {"ok": True, "details": []}
    txt_suffixes = ["_train.txt", "_test.txt"]
    for domain in domains:
        for suffix in txt_suffixes:
            txt_path = dst_root / f"{domain}{suffix}"
            if txt_path.exists():
                result["details"].append(f"  [OK]   {domain}{suffix} 存在 ({txt_path.stat().st_size / 1024:.1f} KB)")
            else:
                result["ok"] = False
                result["details"].append(f"  [FAIL] 文件不存在: {txt_path}")
    return result


def check_txt_classes_in_selected(txt_paths: dict, selected_set: set[str]) -> dict:
    """检查 4: txt 中每行的类别名都落在选中的 n 类中。"""
    result = {"ok": True, "details": [], "errors": []}
    for domain, txt_path in txt_paths.items():
        bad_classes = set()
        bad_lines = 0
        with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
            for lineno, line in enumerate(f, 1):
                parts = line.strip().split()
                if not parts:
                    continue
                segments = parts[0].split("/")
                if len(segments) >= 2:
                    cls = segments[1]
                else:
                    cls = ""
                if cls and cls not in selected_set:
                    bad_classes.add(cls)
                    bad_lines += 1
        if bad_lines:
            result["ok"] = False
            result["details"].append(f"  [FAIL] {domain}_train.txt 中有 {bad_lines} 行类别不在选中范围: {bad_classes}")
        else:
            result["details"].append(f"  [OK]   {domain}_train.txt 类别全部合法")

    # 同时检查 test txt
    for domain in ["clipart", "painting", "real", "sketch"]:
        txt_path = txt_paths.get(domain, Path())
        test_txt = txt_path.parent / f"{domain}_test.txt"
        if test_txt.exists():
            bad_classes = set()
            bad_lines = 0
            with open(test_txt, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    segments = parts[0].split("/")
                    if len(segments) >= 2:
                        cls = segments[1]
                    else:
                        cls = ""
                    if cls and cls not in selected_set:
                        bad_classes.add(cls)
                        bad_lines += 1
            if bad_lines:
                result["ok"] = False
                result["details"].append(f"  [FAIL] {domain}_test.txt 中有 {bad_lines} 行类别不在选中范围: {bad_classes}")
            else:
                result["details"].append(f"  [OK]   {domain}_test.txt 类别全部合法")
    return result


def check_folder_vs_txt(dst_root: Path, domains: list[str], selected_classes: list[str]) -> dict:
    """
    检查 5: 每个域中每个类别文件夹的图片数量与 txt 中出现的次数一致。
    """
    result = {"ok": True, "details": [], "errors": []}
    txt_suffixes = ["_train.txt", "_test.txt"]

    for domain in domains:
        domain_dir = dst_root / domain
        for cls in selected_classes:
            folder_count = count_images_in_folder(domain_dir, cls)
            txt_count = 0
            for suffix in txt_suffixes:
                txt_path = domain_dir.parent / f"{domain}{suffix}"
                if txt_path.exists():
                    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            parts = line.strip().split()
                            if not parts:
                                continue
                            segments = parts[0].split("/")
                            if len(segments) >= 2 and segments[1] == cls:
                                txt_count += 1
            if folder_count != txt_count:
                result["ok"] = False
                err = f"  [FAIL] {domain}/{cls}: 文件夹 {folder_count} 张 ≠ txt {txt_count} 条记录"
                result["details"].append(err)
                result["errors"].append(err)
        result["details"].append(f"  [OK]   {domain}/ 所有类别文件夹与 txt 记录数一致")
    return result


def check_dst_vs_src(src_root: Path, dst_root: Path, domains: list[str], selected_classes: list[str]) -> dict:
    """
    检查 6: dst 中每个类别文件夹的图片数量与 src 中同名文件夹一致。
    """
    result = {"ok": True, "details": [], "errors": []}
    for domain in domains:
        src_dir = src_root / domain
        dst_dir = dst_root / domain
        for cls in selected_classes:
            src_count = count_images_in_folder(src_dir, cls)
            dst_count = count_images_in_folder(dst_dir, cls)
            if src_count != dst_count:
                result["ok"] = False
                err = f"  [FAIL] {domain}/{cls}: src={src_count} 张, dst={dst_count} 张，不一致！"
                result["details"].append(err)
                result["errors"].append(err)
    if result["ok"]:
        result["details"].append(f"  [OK]   dst 与 src 所有对应类别文件夹图片数量完全一致")
    return result


def check_txt_line_counts(src_root: Path, dst_root: Path, domains: list[str], selected_set: set[str]) -> dict:
    """
    检查 7: dst txt 中的行数与 src txt 中仅包含选中类别的行数一致。
    """
    result = {"ok": True, "details": [], "errors": []}
    txt_suffixes = ["_train.txt", "_test.txt"]

    for domain in domains:
        for suffix in txt_suffixes:
            src_txt = src_root / f"{domain}{suffix}"
            dst_txt = dst_root / f"{domain}{suffix}"
            if not src_txt.exists():
                continue

            # 统计 src 中属于选中类的行数
            src_filtered_count = 0
            with open(src_txt, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    segments = parts[0].split("/")
                    if len(segments) >= 2 and segments[1] in selected_set:
                        src_filtered_count += 1

            # 统计 dst 中的行数
            dst_count = 0
            if dst_txt.exists():
                with open(dst_txt, "r", encoding="utf-8", errors="replace") as f:
                    dst_count = sum(1 for _ in f)
            else:
                result["details"].append(f"  [WARN] dst txt 不存在: {dst_txt}")
                continue

            if src_filtered_count != dst_count:
                result["ok"] = False
                err = f"  [FAIL] {domain}{suffix}: src筛选后={src_filtered_count} 行, dst={dst_count} 行"
                result["details"].append(err)
                result["errors"].append(err)
            else:
                result["details"].append(f"  [OK]   {domain}{suffix}: {dst_count} 行（与 src 筛选后一致）")
    return result


# ---------- 主函数 ----------

def main():
    parser = argparse.ArgumentParser(description="检查 domainnet_use 文件夹的内容完整性")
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
        help="期望的类别数量",
    )
    parser.add_argument(
        "--json",
        type=str,
        default="",
        help="将检查结果输出为 JSON 文件路径（可选）",
    )
    args = parser.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)
    n_classes = args.n
    domains = ["clipart", "painting", "real", "sketch"]

    # 确定选中的类别列表（按字母序前 n 个）
    ref_dir = src_root / domains[0]
    selected_classes = get_first_n_classes(ref_dir, n_classes)
    selected_set = set(selected_classes)

    print("=" * 60)
    print("检查 1: 域目录存在且类别数正确")
    print("=" * 60)
    r1 = check_domains_exist(dst_root, domains, n_classes)
    for d in r1["details"]:
        print(d)

    print("\n" + "=" * 60)
    print("检查 2: 四域类别名一致性")
    print("=" * 60)
    r2 = check_class_consistency(dst_root, domains)
    for d in r2["details"]:
        print(d)

    print("\n" + "=" * 60)
    print("检查 3: txt 文件存在性")
    print("=" * 60)
    r3 = check_txt_exist(dst_root, domains)
    for d in r3["details"]:
        print(d)

    print("\n" + "=" * 60)
    print("检查 4: txt 中类别是否在选中范围内")
    print("=" * 60)
    txt_paths = {domain: dst_root / f"{domain}_train.txt" for domain in domains}
    r4 = check_txt_classes_in_selected(txt_paths, selected_set)
    for d in r4["details"]:
        print(d)

    print("\n" + "=" * 60)
    print("检查 5: 类别文件夹图片数 vs txt 记录数")
    print("=" * 60)
    r5 = check_folder_vs_txt(dst_root, domains, selected_classes)
    for d in r5["details"]:
        print(d)
    if r5["errors"]:
        for e in r5["errors"][:20]:
            print(f"  {e}")
        if len(r5["errors"]) > 20:
            print(f"  ... 共 {len(r5['errors'])} 条不一致")

    print("\n" + "=" * 60)
    print("检查 6: dst vs src 类别文件夹图片数量一致性")
    print("=" * 60)
    r6 = check_dst_vs_src(src_root, dst_root, domains, selected_classes)
    for d in r6["details"]:
        print(d)
    if r6["errors"]:
        for e in r6["errors"][:20]:
            print(f"  {e}")
        if len(r6["errors"]) > 20:
            print(f"  ... 共 {len(r6['errors'])} 条不一致")

    print("\n" + "=" * 60)
    print("检查 7: dst txt 行数 vs src txt 筛选后行数")
    print("=" * 60)
    r7 = check_txt_line_counts(src_root, dst_root, domains, selected_set)
    for d in r7["details"]:
        print(d)

    # ---------- 汇总 ----------
    all_ok = all([r1["ok"], r2["ok"], r3["ok"], r4["ok"], r5["ok"], r6["ok"], r7["ok"]])
    print("\n" + "=" * 60)
    if all_ok:
        print("✅ 所有检查通过！domainnet_use 内容完整。")
    else:
        print("❌ 存在检查失败项，请查看上方详情。")
    print("=" * 60)

    # ---------- JSON 输出 ----------
    if args.json:
        summary = {
            "all_ok": all_ok,
            "checks": {
                "domain_exist": r1,
                "class_consistency": r2,
                "txt_exist": r3,
                "txt_class_valid": r4,
                "folder_vs_txt": r5,
                "dst_vs_src": r6,
                "txt_line_counts": r7,
            }
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n详细报告已保存至: {args.json}")


if __name__ == "__main__":
    main()
