#!/usr/bin/env python3
"""Validate controlled DomainNet metadata and referenced image paths."""

import argparse
import json
from collections import Counter
from pathlib import Path


REQUIRED_FILES = ["train.txt", "val.txt", "test.txt", "class_mapping.json", "task_config.json"]
VALID_DOMAINS = {"clipart", "painting", "real", "sketch"}


def read_split(path):
    samples = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 3:
                raise ValueError(f"{path}:{line_number}: expected '<path> <class_id> <domain>'")
            image_path, class_id, domain = parts
            if domain not in VALID_DOMAINS:
                raise ValueError(f"{path}:{line_number}: invalid domain '{domain}'")
            samples.append((image_path, int(class_id), domain))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="data/domainnet/metadata/controlled")
    parser.add_argument("--images", default="data/domainnet/images")
    parser.add_argument("--max-image-checks", type=int, default=500,
                        help="Maximum paths checked per split; use 0 to check all")
    args = parser.parse_args()

    metadata = Path(args.metadata).resolve()
    images = Path(args.images).resolve()
    missing_files = [name for name in REQUIRED_FILES if not (metadata / name).is_file()]
    if missing_files:
        raise SystemExit(f"Missing metadata files under {metadata}: {', '.join(missing_files)}")
    if not images.is_dir():
        raise SystemExit(f"Image directory does not exist: {images}")

    class_mapping = json.loads((metadata / "class_mapping.json").read_text(encoding="utf-8"))
    task_config = json.loads((metadata / "task_config.json").read_text(encoding="utf-8"))
    valid_class_ids = set(class_mapping.values())
    if len(task_config) == 0:
        raise SystemExit("task_config.json contains no tasks")

    for split in ["train", "val", "test"]:
        samples = read_split(metadata / f"{split}.txt")
        bad_labels = sorted({class_id for _, class_id, _ in samples} - valid_class_ids)
        if bad_labels:
            raise SystemExit(f"{split}: class IDs missing from class_mapping.json: {bad_labels[:10]}")

        candidates = samples if args.max_image_checks == 0 else samples[:args.max_image_checks]
        missing_images = [path for path, _, _ in candidates if not (images / path).is_file()]
        if missing_images:
            raise SystemExit(f"{split}: missing images under {images}: {missing_images[:5]}")

        domains = Counter(domain for _, _, domain in samples)
        print(f"{split}: samples={len(samples)} classes={len(set(y for _, y, _ in samples))} "
              f"domains={dict(sorted(domains.items()))} checked_images={len(candidates)}")

    print(f"OK: {len(class_mapping)} semantic classes, {len(task_config)} tasks")


if __name__ == "__main__":
    main()
