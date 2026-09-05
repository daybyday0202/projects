"""Manifest-driven DomainNet stream for crossed-event VIL transplants.

This module adapts frozen project metadata to the official VIL data interface.
It intentionally does not add event-aware optimization or routing: each mixed
task remains one ordinary DataLoader and therefore produces one CAST shift.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class CrossedDomainNetDataset(Dataset):
    def __init__(self, records, image_base_path, transform=None):
        self.records = list(records)
        self.image_base_path = os.path.abspath(image_base_path)
        self.transform = transform
        self.targets = [int(record["class_id"]) for record in self.records]
        self.classes = sorted(set(self.targets))
        self.domains = [record["domain"] for record in self.records]
        self.roles = [record["role"] for record in self.records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_path = os.path.join(self.image_base_path, record["path"])
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(record["class_id"])


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_rank(record):
    return hashlib.sha256(record["path"].encode("utf-8")).hexdigest()


def _read_manifest(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 3:
                raise ValueError(
                    f"Expected three fields in {path}:{line_number}, got {len(fields)}"
                )
            relative_path, class_id, domain = fields
            records.append({
                "path": relative_path,
                "class_id": int(class_id),
                "domain": domain,
            })
    return records


def _event_records(records, task_id, config, limit):
    new_classes = {int(value) for value in config.get("new_classes") or []}
    return_classes = {int(value) for value in config.get("style_classes") or []}
    return_domain = config.get("style_domain")
    selected = []
    for record in records:
        class_id = int(record["class_id"])
        domain = record["domain"]
        role = None
        if class_id in new_classes and domain == "real":
            role = "task_new"
        elif class_id in return_classes and return_domain and domain == return_domain:
            role = "return_current"
        if role is not None:
            selected.append({**record, "role": role, "task_id": int(task_id)})

    grouped = defaultdict(list)
    for record in selected:
        grouped[(record["class_id"], record["domain"])].append(record)

    limited = []
    for key in sorted(grouped):
        group = sorted(grouped[key], key=_path_rank)
        limited.extend(group if limit <= 0 else group[:limit])
    return sorted(limited, key=lambda item: (item["class_id"], item["domain"], _path_rank(item)))


def _record_fingerprint(record):
    return hashlib.sha256(
        f"{record['path']}|{record['class_id']}|{record['domain']}".encode("utf-8")
    ).hexdigest()


def _evaluation_group_audit(eval_records_by_task, task_config):
    audits = []
    seen_records = []
    for task_id, current_records in enumerate(eval_records_by_task):
        seen_records.extend(current_records)
        config = task_config[str(task_id)]
        new_classes = {int(value) for value in config.get("new_classes") or []}
        return_classes = {int(value) for value in config.get("style_classes") or []}
        groups = {
            "task_new": [],
            "return_current": [],
            "return_old": [],
            "peripheral_old": [],
        }
        for record in seen_records:
            if record["task_id"] == task_id and record["class_id"] in new_classes:
                group = "task_new"
            elif record["task_id"] == task_id and record["class_id"] in return_classes:
                group = "return_current"
            elif record["class_id"] in return_classes:
                group = "return_old"
            else:
                group = "peripheral_old"
            groups[group].append(_record_fingerprint(record))

        group_sets = {name: set(values) for name, values in groups.items()}
        group_names = list(group_sets)
        overlaps = {}
        for left_index, left in enumerate(group_names):
            for right in group_names[left_index + 1:]:
                overlap = group_sets[left] & group_sets[right]
                if overlap:
                    overlaps[f"{left}&{right}"] = sorted(overlap)
        overall = {_record_fingerprint(record) for record in seen_records}
        union = set().union(*group_sets.values())
        audits.append({
            "task_id": task_id,
            "group_counts": {
                name: len(values) for name, values in groups.items()
            },
            "overall_count": len(overall),
            "pairwise_overlaps": overlaps,
            "union_matches_overall": union == overall,
            "unique_overall_records": len(overall) == len(seen_records),
        })
    return audits


def build_crossed_domainnet(args, transform_train, transform_eval, verify_images=True):
    metadata_path = Path(args.crossed_metadata_path).resolve()
    image_base_path = Path(args.crossed_image_base_path).resolve()
    with open(metadata_path / "task_config.json", "r", encoding="utf-8") as handle:
        task_config = json.load(handle)
    with open(metadata_path / "class_mapping.json", "r", encoding="utf-8") as handle:
        class_mapping = json.load(handle)

    task_ids = sorted(int(value) for value in task_config)
    requested_tasks = int(args.num_tasks)
    if requested_tasks < 1 or requested_tasks > len(task_ids):
        raise ValueError(
            f"--num_tasks must be in [1, {len(task_ids)}] for crossed metadata"
        )
    task_ids = task_ids[:requested_tasks]

    train_path = metadata_path / "train.txt"
    eval_path = metadata_path / f"{args.crossed_eval_split}.txt"
    train_records = _read_manifest(train_path)
    eval_records = _read_manifest(eval_path)

    split_datasets = []
    class_mask = []
    domain_list = []
    task_audits = []
    eval_records_by_task = []
    all_missing = []

    for task_id in task_ids:
        config = task_config[str(task_id)]
        train_task = _event_records(
            train_records,
            task_id,
            config,
            int(args.crossed_max_train_per_class_domain),
        )
        eval_task = _event_records(
            eval_records,
            task_id,
            config,
            int(args.crossed_max_eval_per_class_domain),
        )
        expected_classes = sorted(set(
            [int(value) for value in config.get("new_classes") or []]
            + [int(value) for value in config.get("style_classes") or []]
        ))
        observed_classes = sorted(set(record["class_id"] for record in train_task))
        if observed_classes != expected_classes:
            raise RuntimeError(
                f"Task {task_id} classes mismatch: expected {expected_classes}, "
                f"observed {observed_classes}"
            )
        if not train_task or not eval_task:
            raise RuntimeError(f"Task {task_id} has an empty train or eval split")

        if verify_images:
            for record in train_task + eval_task:
                full_path = image_base_path / record["path"]
                if not full_path.is_file():
                    all_missing.append(str(full_path))

        train_dataset = CrossedDomainNetDataset(
            train_task, image_base_path, transform=transform_train
        )
        eval_dataset = CrossedDomainNetDataset(
            eval_task, image_base_path, transform=transform_eval
        )
        split_datasets.append((train_dataset, eval_dataset))
        eval_records_by_task.append(eval_task)
        class_mask.append(expected_classes)
        domains = sorted(set(record["domain"] for record in train_task))
        domain_list.append("+".join(domains))
        task_audits.append({
            "task_id": task_id,
            "class_mask": expected_classes,
            "new_classes": [int(value) for value in config.get("new_classes") or []],
            "return_classes": [int(value) for value in config.get("style_classes") or []],
            "return_domain": config.get("style_domain"),
            "train_count": len(train_task),
            "eval_count": len(eval_task),
            "train_domain_counts": dict(sorted(Counter(
                record["domain"] for record in train_task
            ).items())),
            "train_role_counts": dict(sorted(Counter(
                record["role"] for record in train_task
            ).items())),
            "eval_domain_counts": dict(sorted(Counter(
                record["domain"] for record in eval_task
            ).items())),
            "eval_role_counts": dict(sorted(Counter(
                record["role"] for record in eval_task
            ).items())),
        })

    if all_missing:
        preview = "\n".join(all_missing[:10])
        raise FileNotFoundError(
            f"Missing {len(all_missing)} crossed-stream images. First entries:\n{preview}"
        )

    selected_class_ids = sorted(set(
        class_id for mask in class_mask for class_id in mask
    ))
    args.nb_classes = max(selected_class_ids) + 1
    args.class_num = args.nb_classes
    args.domain_num = len(set(
        record["domain"] for record in train_records
    ))
    args.num_tasks = len(task_ids)

    audit = {
        "protocol": "ICON crossed-stream smoke",
        "evidence_level": "data-compatible Adapter/CAST transplant; IC disabled",
        "metadata_path": str(metadata_path),
        "image_base_path": str(image_base_path),
        "train_manifest_sha256": _sha256_file(train_path),
        "eval_manifest": eval_path.name,
        "eval_manifest_sha256": _sha256_file(eval_path),
        "task_config_sha256": _sha256_file(metadata_path / "task_config.json"),
        "class_mapping_sha256": _sha256_file(metadata_path / "class_mapping.json"),
        "num_classes": args.nb_classes,
        "available_metadata_classes": len(class_mapping),
        "num_tasks": args.num_tasks,
        "max_train_per_class_domain": int(args.crossed_max_train_per_class_domain),
        "max_eval_per_class_domain": int(args.crossed_max_eval_per_class_domain),
        "tasks": task_audits,
        "evaluation_groups": _evaluation_group_audit(
            eval_records_by_task, task_config
        ),
        "missing_images": 0,
    }
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "crossed_data_audit.json", "w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)

    return split_datasets, class_mask, domain_list, args
