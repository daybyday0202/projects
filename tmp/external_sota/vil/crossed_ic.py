"""Class-wise ICON IC detection bookkeeping for crossed-stream diagnostics."""

from __future__ import annotations

import math
from collections import defaultdict


class ClassWiseICTracker:
    def __init__(self, gamma, threshold_floor):
        self.gamma = float(gamma)
        self.threshold_floor = float(threshold_floor)
        self.history = defaultdict(list)
        self.seen_classes = set()

    def partition(self, current_classes):
        current = {int(value) for value in current_classes}
        eligible = sorted(current & self.seen_classes)
        new_classes = sorted(current - self.seen_classes)
        return eligible, new_classes

    def propose(self, current_classes, current_accuracy):
        eligible, new_classes = self.partition(current_classes)
        entries = []
        for class_id in eligible:
            history = self.history[class_id]
            history_values = [float(item["accuracy"]) for item in history]
            history_mean = sum(history_values) / len(history_values)
            current = float(current_accuracy[class_id])
            if history_mean <= 0.0:
                status = "undefined_zero_history"
                raw_score = None
                threshold = self.threshold_floor
                decision = False
            else:
                status = "defined"
                raw_score = self.gamma * (history_mean - current) / history_mean
                threshold = max(self.threshold_floor, math.tanh(raw_score))
                decision = current <= threshold
            entries.append({
                "class_id": class_id,
                "history_exposures": len(history_values),
                "history_values": history_values,
                "history_mean": history_mean,
                "current_accuracy": current,
                "raw_score": raw_score,
                "threshold": threshold,
                "decision": bool(decision),
                "status": status,
            })
        return {
            "seen_before": sorted(self.seen_classes),
            "current_classes": sorted(int(value) for value in current_classes),
            "eligible_classes": eligible,
            "new_classes": new_classes,
            "entries": entries,
        }

    def record_exposure(self, task_id, domain_signature, class_accuracy):
        recorded = []
        for class_id, accuracy in sorted(class_accuracy.items()):
            if isinstance(domain_signature, dict):
                class_domain = domain_signature.get(
                    class_id, domain_signature.get(str(class_id))
                )
                if class_domain is None:
                    raise KeyError(f"Missing domain signature for class {class_id}")
            else:
                class_domain = domain_signature
            item = {
                "task_id": int(task_id),
                "domain_signature": str(class_domain),
                "accuracy": float(accuracy),
            }
            self.history[int(class_id)].append(item)
            self.seen_classes.add(int(class_id))
            recorded.append({"class_id": int(class_id), **item})
        return recorded

    def export_history(self):
        return {
            str(class_id): list(items)
            for class_id, items in sorted(self.history.items())
        }
