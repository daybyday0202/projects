#!/usr/bin/env python3
"""
Build a task-aware controlled DomainNet-CIL split from raw DomainNet metadata.

Input manifests contain lines like:
    domain/class_name/file.jpg original_class_id

Output files match src/datasets/domainnet_dataset.py:
    domain/class_name/file.jpg semantic_id domain
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


DOMAINS = ["real", "clipart", "sketch", "painting"]
STYLE_DOMAINS = ["clipart", "sketch", "painting"]

TASK_CONFIG = {
    0: {"new_classes": list(range(0, 10)), "style_classes": None, "style_domain": None},
    1: {"new_classes": list(range(10, 20)), "style_classes": None, "style_domain": None},
    2: {"new_classes": list(range(20, 30)), "style_classes": None, "style_domain": None},
    3: {"new_classes": list(range(30, 40)), "style_classes": list(range(0, 5)), "style_domain": "clipart"},
    4: {"new_classes": list(range(40, 50)), "style_classes": None, "style_domain": None},
    5: {"new_classes": list(range(50, 60)), "style_classes": list(range(5, 10)), "style_domain": "sketch"},
    6: {"new_classes": list(range(60, 70)), "style_classes": None, "style_domain": None},
    7: {"new_classes": list(range(70, 80)), "style_classes": list(range(0, 5)), "style_domain": "painting"},
    8: {"new_classes": list(range(80, 90)), "style_classes": None, "style_domain": None},
    9: {"new_classes": list(range(90, 100)), "style_classes": list(range(10, 15)), "style_domain": "clipart"},
}


STYLE_RICH_SEMANTIC_IDS = set(range(20))


def parse_raw_line(line):
    parts = line.strip().split()
    if len(parts) < 2:
        return None
    img_path = parts[0]
    path_parts = img_path.split("/")
    if len(path_parts) < 3:
        return None
    domain, class_name = path_parts[0], path_parts[1]
    if domain not in DOMAINS:
        return None
    return {
        "path": img_path,
        "domain": domain,
        "class_name": class_name,
        "orig_id": int(parts[1]),
    }


def read_raw_domainnet(manifests_dir):
    data = {domain: {"train": defaultdict(list), "test": defaultdict(list)} for domain in DOMAINS}
    original_ids = {}

    for domain in DOMAINS:
        for split in ["train", "test"]:
            txt_path = manifests_dir / f"{domain}_{split}.txt"
            if not txt_path.exists():
                raise FileNotFoundError(f"Missing raw metadata file: {txt_path}")
            with txt_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    sample = parse_raw_line(line)
                    if sample is None:
                        continue
                    class_name = sample["class_name"]
                    data[domain][split][class_name].append(sample)
                    original_ids.setdefault(class_name, sample["orig_id"])

    return data, original_ids


def count_samples(raw_data, class_name, domain, split):
    return len(raw_data[domain][split].get(class_name, []))


def class_count_summary(raw_data, class_name):
    return {
        domain: {
            "train": count_samples(raw_data, class_name, domain, "train"),
            "test": count_samples(raw_data, class_name, domain, "test"),
        }
        for domain in DOMAINS
    }


def style_score(counts):
    style_train_min = min(counts[domain]["train"] for domain in STYLE_DOMAINS)
    style_test_min = min(counts[domain]["test"] for domain in STYLE_DOMAINS)
    real_train = counts["real"]["train"]
    real_test = counts["real"]["test"]
    return (
        min(real_train, style_train_min),
        min(real_test, style_test_min),
        real_train,
        real_test,
        style_train_min,
        style_test_min,
    )


def real_score(counts):
    return (
        counts["real"]["train"],
        counts["real"]["test"],
    )


def has_real_eval_capacity(counts, args):
    return (
        counts["real"]["train"] >= args.real_val_per_class
        and counts["real"]["test"] >= args.real_test_per_class
    )


def has_style_eval_capacity(counts, args):
    return all(
        counts[domain]["train"] >= args.style_val_per_class
        and counts[domain]["test"] >= args.style_test_per_class
        for domain in STYLE_DOMAINS
    )


def select_classes(raw_data, original_ids, args):
    if args.style_rich_classes < 15:
        raise RuntimeError("--style-rich-classes must be at least 15 for the current task_config.")
    if args.style_rich_classes > args.num_classes:
        raise RuntimeError("--style-rich-classes cannot exceed --num-classes.")

    class_info = {}
    for class_name in sorted(original_ids):
        counts = class_count_summary(raw_data, class_name)
        class_info[class_name] = {
            "counts": counts,
            "style_score": style_score(counts),
            "real_score": real_score(counts),
        }

    style_candidates = [
        name for name in class_info
        if has_real_eval_capacity(class_info[name]["counts"], args)
        and has_style_eval_capacity(class_info[name]["counts"], args)
    ]
    style_ranked = sorted(
        style_candidates,
        key=lambda name: (*class_info[name]["style_score"], name),
        reverse=True,
    )
    if len(style_ranked) < args.style_rich_classes:
        raise RuntimeError(
            f"Only {len(style_ranked)} style-rich classes satisfy fixed val/test requirements, "
            f"but --style-rich-classes={args.style_rich_classes}."
        )
    style_rich = style_ranked[:args.style_rich_classes]

    remaining = [name for name in class_info if name not in set(style_rich)]
    real_candidates = [
        name for name in remaining
        if has_real_eval_capacity(class_info[name]["counts"], args)
    ]
    real_ranked = sorted(
        real_candidates,
        key=lambda name: (*class_info[name]["real_score"], name),
        reverse=True,
    )
    real_rich_needed = args.num_classes - args.style_rich_classes
    if len(real_ranked) < real_rich_needed:
        raise RuntimeError(
            f"Only {len(real_ranked)} real-rich classes satisfy fixed val/test requirements, "
            f"but need {real_rich_needed}."
        )
    real_rich = real_ranked[:real_rich_needed]

    selected = style_rich + real_rich
    if len(selected) < args.num_classes:
        raise RuntimeError(
            f"Only selected {len(selected)} classes, but --num-classes={args.num_classes}."
        )

    selection = {
        "mode": "fixed_style_rich_then_real_rich",
        "style_rich_classes": style_rich,
        "real_rich_classes": real_rich,
        "style_rich_semantic_ids": sorted(STYLE_RICH_SEMANTIC_IDS),
        "ranking": {
            "style_rich": "filter by fixed real/style val-test capacity, then sort by joint real-style bottleneck train/test capacity",
            "real_rich": "filter by fixed real val-test capacity, then sort by real train/test after removing style-rich classes",
        },
    }
    return selected, class_info, selection


def needed_semantic_ids_by_domain(num_classes):
    needed = {"real": set(range(num_classes)), "clipart": set(), "sketch": set(), "painting": set()}
    for config in TASK_CONFIG.values():
        style_classes = config["style_classes"] or []
        style_domain = config["style_domain"]
        if style_domain:
            needed[style_domain].update(style_classes)
    return needed


def per_domain_sample_counts(semantic_id, domain, args):
    if domain == "real":
        val_needed = args.real_val_per_class
        test_needed = args.real_test_per_class
    else:
        val_needed = args.style_val_per_class
        test_needed = args.style_test_per_class

    if args.train_per_class is None:
        train_needed = None
    else:
        train_needed = args.train_per_class

    return train_needed, val_needed, test_needed


def sample_class_domain(raw_data, class_name, semantic_id, domain, args, rng):
    raw_train = sorted(raw_data[domain]["train"][class_name], key=lambda s: s["path"])
    raw_test = sorted(raw_data[domain]["test"][class_name], key=lambda s: s["path"])
    rng.shuffle(raw_train)
    rng.shuffle(raw_test)

    train_needed, val_needed, test_needed = per_domain_sample_counts(semantic_id, domain, args)

    if len(raw_train) < val_needed or len(raw_test) < test_needed:
        raise RuntimeError(
            f"Not enough samples for {class_name}/{domain}: "
            f"train={len(raw_train)}, test={len(raw_test)}, "
            f"required val={val_needed}, test={test_needed}"
        )

    remaining_train = len(raw_train) - val_needed
    if train_needed is None:
        train_needed = remaining_train
    elif remaining_train < train_needed:
        raise RuntimeError(
            f"Not enough train samples for {class_name}/{domain}: "
            f"available after val={remaining_train}, required train={train_needed}"
        )

    def convert(sample):
        return {
            "path": sample["path"],
            "class_id": semantic_id,
            "domain": domain,
            "class_name": class_name,
        }

    train = [convert(s) for s in raw_train[:train_needed]]
    val = [convert(s) for s in raw_train[train_needed:train_needed + val_needed]]
    test = [convert(s) for s in raw_test[:test_needed]]
    return train, val, test


def build_splits(raw_data, selected_classes, args):
    rng = random.Random(args.seed)
    needed = needed_semantic_ids_by_domain(args.num_classes)
    splits = {"train": [], "val": [], "test": []}

    for domain in DOMAINS:
        for semantic_id in sorted(needed[domain]):
            class_name = selected_classes[semantic_id]
            train, val, test = sample_class_domain(raw_data, class_name, semantic_id, domain, args, rng)
            splits["train"].extend(train)
            splits["val"].extend(val)
            splits["test"].extend(test)

    for split in splits.values():
        rng.shuffle(split)

    return splits


def write_split(path, samples):
    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(f"{sample['path']} {sample['class_id']} {sample['domain']}\n")


def task_samples(samples, task_config):
    new_classes = set(task_config["new_classes"])
    style_classes = set(task_config["style_classes"] or [])
    style_domain = task_config["style_domain"]
    selected = []
    for sample in samples:
        cid = sample["class_id"]
        domain = sample["domain"]
        if cid in new_classes and domain == "real":
            selected.append({**sample, "task_part": "new"})
        elif style_domain and cid in style_classes and domain == style_domain:
            selected.append({**sample, "task_part": "style"})
    return selected


def summarize_counts(samples):
    by_class = Counter(sample["class_id"] for sample in samples)
    by_domain = Counter(sample["domain"] for sample in samples)
    values = list(by_class.values())
    return {
        "total": len(samples),
        "num_classes": len(by_class),
        "by_domain": dict(sorted(by_domain.items())),
        "by_class": {str(k): v for k, v in sorted(by_class.items())},
        "class_min": min(values) if values else 0,
        "class_max": max(values) if values else 0,
        "class_max_min_ratio": (max(values) / min(values)) if values and min(values) > 0 else None,
    }


def summarize_used_domain_counts(samples):
    by_class_domain = Counter((sample["class_id"], sample["domain"]) for sample in samples)
    values = list(by_class_domain.values())
    return {
        "used_class_domain_min": min(values) if values else 0,
        "used_class_domain_max": max(values) if values else 0,
        "used_class_domain_max_min_ratio": (max(values) / min(values)) if values and min(values) > 0 else None,
    }


def build_statistics(args, selected_classes, class_mapping, class_info, selection, splits):
    stats = {
        "args": vars(args),
        "selection": selection,
        "selected_classes": selected_classes,
        "class_mapping": class_mapping,
        "global": {},
        "tasks": {},
        "raw_counts_selected": {},
    }

    for split, samples in splits.items():
        summary = summarize_counts(samples)
        summary.update(summarize_used_domain_counts(samples))
        stats["global"][split] = summary

    for task_id, config in TASK_CONFIG.items():
        task_info = {}
        for split, samples in splits.items():
            selected = task_samples(samples, config)
            summary = summarize_counts(selected)
            summary.update(summarize_used_domain_counts(selected))
            parts = Counter(sample["task_part"] for sample in selected)
            summary["new_total"] = parts.get("new", 0)
            summary["style_total"] = parts.get("style", 0)
            summary["style_new_ratio"] = (
                summary["style_total"] / summary["new_total"] if summary["new_total"] > 0 else None
            )
            task_info[split] = summary
        stats["tasks"][str(task_id)] = task_info

    for class_name in selected_classes:
        info = class_info[class_name]
        stats["raw_counts_selected"][class_name] = {
            "counts": info["counts"],
            "style_score": info["style_score"],
            "real_score": info["real_score"],
        }

    return stats


def write_outputs(output_dir, selected_classes, splits, stats, args):
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output directory is not empty: {output_dir}. Use --overwrite to replace metadata files.")
    output_dir.mkdir(parents=True, exist_ok=True)

    write_split(output_dir / "train.txt", splits["train"])
    write_split(output_dir / "val.txt", splits["val"])
    write_split(output_dir / "test.txt", splits["test"])

    class_mapping = {name: idx for idx, name in enumerate(selected_classes)}
    with (output_dir / "class_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=2, ensure_ascii=False)

    with (output_dir / "task_config.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in TASK_CONFIG.items()}, f, indent=2)

    with (output_dir / "statistics.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)


def check_image_paths(images_dir, splits):
    missing = []
    for split in ["train", "val", "test"]:
        for sample in splits[split]:
            if not (images_dir / sample["path"]).exists():
                missing.append(sample["path"])
    return missing


def print_summary(selected_classes, splits, stats, output_dir):
    print("\n" + "=" * 80)
    print("Controlled DomainNet-CIL split generated")
    print("=" * 80)
    print(f"selected_classes={len(selected_classes)}")
    print(f"output={output_dir}")
    print("selection=20 style-rich classes + 80 real-rich classes")
    for split in ["train", "val", "test"]:
        summary = stats["global"][split]
        domain_ratio = summary["used_class_domain_max_min_ratio"]
        domain_ratio_text = f"{domain_ratio:.2f}" if domain_ratio is not None else "NA"
        print(
            f"[{split}] total={summary['total']} classes={summary['num_classes']} "
            f"class_min={summary['class_min']} class_max={summary['class_max']} "
            f"used_class_domain_min={summary['used_class_domain_min']} "
            f"used_class_domain_max={summary['used_class_domain_max']} "
            f"used_domain_ratio={domain_ratio_text} domains={summary['by_domain']}"
        )

    print("\nTask-aware counts:")
    for task_id in range(10):
        parts = []
        for split in ["train", "val", "test"]:
            summary = stats["tasks"][str(task_id)][split]
            ratio = summary["class_max_min_ratio"]
            ratio_text = f"{ratio:.2f}" if ratio is not None else "NA"
            used_ratio = summary["used_class_domain_max_min_ratio"]
            used_ratio_text = f"{used_ratio:.2f}" if used_ratio is not None else "NA"
            style_ratio = summary["style_new_ratio"]
            style_text = f", style/new={style_ratio:.2f}" if style_ratio is not None else ""
            parts.append(
                f"{split}:total={summary['total']},min={summary['class_min']},"
                f"max={summary['class_max']},ratio={ratio_text},used_domain_ratio={used_ratio_text}{style_text}"
            )
        print(f"  Task {task_id}: " + " | ".join(parts))


def main():
    parser = argparse.ArgumentParser(description="Build a task-aware controlled DomainNet-CIL split")
    parser.add_argument("--manifests", default="data/domainnet/manifests",
                        help="Directory containing the eight raw DomainNet split manifests")
    parser.add_argument("--images", default="data/domainnet/images",
                        help="Directory containing clipart/painting/real/sketch image folders")
    parser.add_argument("--output", "-o", default="data/domainnet/metadata/controlled",
                        help="Output metadata directory")
    parser.add_argument("--num-classes", type=int, default=100, help="Number of semantic classes to select")
    parser.add_argument("--style-rich-classes", type=int, default=20,
                        help="Number of style-rich classes placed first in semantic ID order")
    parser.add_argument("--train-per-class", type=int, default=None,
                        help="Optional train cap per used class-domain. Default uses all raw train samples after val holdout.")
    parser.add_argument("--real-val-per-class", type=int, default=40)
    parser.add_argument("--real-test-per-class", type=int, default=80)
    parser.add_argument("--style-val-per-class", type=int, default=20)
    parser.add_argument("--style-test-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite files if output directory already exists")
    args = parser.parse_args()

    if args.num_classes != 100:
        print("错误: 当前 10-task 配置只支持 --num-classes 100。")
        sys.exit(1)

    manifests_dir = Path(args.manifests).resolve()
    images_dir = Path(args.images).resolve()
    output_dir = Path(args.output).resolve()
    if not manifests_dir.exists():
        print(f"错误: 清单目录不存在: {manifests_dir}")
        sys.exit(1)
    if not images_dir.exists():
        print(f"错误: 图片目录不存在: {images_dir}")
        sys.exit(1)

    print(f"清单目录: {manifests_dir}")
    print(f"图片目录: {images_dir}")
    print(f"输出目录: {output_dir}")

    try:
        raw_data, original_ids = read_raw_domainnet(manifests_dir)
        selected_classes, class_info, selection = select_classes(raw_data, original_ids, args)
        class_mapping = {name: idx for idx, name in enumerate(selected_classes)}
        splits = build_splits(raw_data, selected_classes, args)
        stats = build_statistics(args, selected_classes, class_mapping, class_info, selection, splits)
        missing = check_image_paths(images_dir, splits)
        if missing:
            raise RuntimeError(f"Sampled image paths are missing under {images_dir}: {missing[:5]}")
        write_outputs(output_dir, selected_classes, splits, stats, args)
    except Exception as exc:
        print(f"错误: {exc}")
        sys.exit(1)

    print_summary(selected_classes, splits, stats, output_dir)
    print("\n输出文件:")
    for name in ["train.txt", "val.txt", "test.txt", "class_mapping.json", "task_config.json", "statistics.json"]:
        print(f"  {output_dir / name}")


if __name__ == "__main__":
    main()
