import json
import os
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F

from .incremental_learning import Inc_Learning_Appr
from .my_method import MicroClusterStore
from datasets.dataset_config import dataset_config


class Appr(Inc_Learning_Appr):
    def __init__(self, model, device, nepochs=100, lr=0.05, lr_min=1e-4, lr_factor=3,
                 lr_patience=5, clipgrad=10000, momentum=0, wd=0, multi_softmax=False,
                 wu_nepochs=0, wu_lr_factor=1, fix_bn=False, eval_on_train=False,
                 exemplars_dataset=None, c_total=None, log_split_metrics=False,
                 k_max=5, tau_merge=2.5, tau_delete=5, log_proto_metrics=False):
        super().__init__(model, device, nepochs, lr, lr_min, lr_factor, lr_patience,
                         clipgrad, momentum, wd, multi_softmax, wu_nepochs, wu_lr_factor,
                         fix_bn, eval_on_train, exemplars_dataset)
        self.task_config = self._load_task_config()
        if c_total is None:
            semantic_ids = []
            for cfg in self.task_config.values():
                semantic_ids.extend(cfg.get('new_classes', []))
                semantic_ids.extend(cfg.get('style_classes', []) or [])
            c_total = max(semantic_ids) + 1 if semantic_ids else 100
        self.c_total = int(c_total)
        self.log_split_metrics = bool(log_split_metrics)
        self.log_proto_metrics = bool(log_proto_metrics)
        self.model.semantic_classifier = torch.nn.Linear(model.out_size, self.c_total).to(device)
        self.store = MicroClusterStore(model.out_size, k_max=k_max, tau_merge=tau_merge, tau_delete=tau_delete)
        self.center_means = {}
        self.center_counts = {}

    @staticmethod
    def extra_parser(args):
        parser = ArgumentParser()
        parser.add_argument('--semantic-c-total', dest='c_total', default=None, type=int)
        parser.add_argument('--log-split-metrics', action='store_true')
        parser.add_argument('--k-max', default=5, type=int,
                            help='Max micro-clusters per class')
        parser.add_argument('--tau-merge', default=2.5, type=float,
                            help='Mahalanobis merge threshold')
        parser.add_argument('--tau-delete', default=5, type=int,
                            help='Min samples to keep a cluster')
        parser.add_argument('--log-proto-metrics', dest='log_proto_metrics', action='store_true')
        parser.add_argument('--log-cluster-metrics', dest='log_proto_metrics', action='store_true',
                            help='Alias for --log-proto-metrics')
        return parser.parse_known_args(args)

    @staticmethod
    def exemplars_dataset_class():
        return None

    def _get_optimizer(self):
        params = list(self.model.model.parameters()) + list(self.model.semantic_classifier.parameters())
        return torch.optim.SGD(params, lr=self.lr, weight_decay=self.wd, momentum=self.momentum)

    def train_epoch(self, t, trn_loader):
        self.model.train()
        if self.fix_bn and t > 0:
            self.model.freeze_bn()
        for batch in trn_loader:
            images, targets, _ = self._unpack_batch(batch)
            images = images.to(self.device)
            targets = targets.to(self.device)
            _, feats = self.model(images, return_features=True)
            semantic_targets = self._targets_to_semantic(t, targets)
            loss = self._semantic_ce_loss(feats, semantic_targets, current_t=t)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipgrad)
            self.optimizer.step()

    def post_train_process(self, t, trn_loader):
        self._update_representations(t, trn_loader)

    def eval(self, t, val_loader, val_loader_1=None):
        current_t = len(self.model.heads) - 1
        task_ids = self._task_semantic_ids(t)
        seen_ids = self._seen_semantic_ids(current_t)
        with torch.no_grad():
            self.model.eval()
            total_loss, total_sem_taw, total_sem_tag, total_num = 0.0, 0.0, 0.0, 0
            total_center, total_center_num = 0.0, 0
            total_micro, total_micro_num = 0.0, 0
            split = {
                'new': {
                    'n': 0, 'sem_taw': 0.0, 'sem_tag': 0.0,
                    'center': 0.0, 'center_n': 0, 'micro': 0.0, 'micro_n': 0,
                },
                'style': {
                    'n': 0, 'sem_taw': 0.0, 'sem_tag': 0.0,
                    'center': 0.0, 'center_n': 0, 'micro': 0.0, 'micro_n': 0,
                },
            }
            for batch in val_loader:
                images, targets, _ = self._unpack_batch(batch)
                images = images.to(self.device)
                targets = targets.to(self.device)
                _, feats = self.model(images, return_features=True)
                logits = self.model.semantic_classifier(feats)
                semantic_targets = self._targets_to_semantic(t, targets)
                loss = self._semantic_ce_loss_from_logits(logits, semantic_targets, seen_ids)
                pred_taw = self._predict_from_ids(logits, task_ids)
                pred_tag = self._predict_from_ids(logits, seen_ids)
                hits_sem_taw = (pred_taw == semantic_targets).float()
                hits_sem_tag = (pred_tag == semantic_targets).float()
                total_loss += loss.item() * len(targets)
                total_sem_taw += hits_sem_taw.sum().item()
                total_sem_tag += hits_sem_tag.sum().item()
                total_num += len(targets)

                center_hits = self._center_predict_hits(feats, semantic_targets, seen_ids)
                center_valid = center_hits >= 0
                if center_valid.any():
                    total_center += center_hits[center_valid].sum().item()
                    total_center_num += int(center_valid.sum().item())

                micro_hits = self._micro_predict_hits(feats, semantic_targets, seen_ids)
                micro_valid = micro_hits >= 0
                if micro_valid.any():
                    total_micro += micro_hits[micro_valid].sum().item()
                    total_micro_num += int(micro_valid.sum().item())

                if self.log_split_metrics or self.log_proto_metrics:
                    decoded = self._decode_task_targets(t, targets)
                    if decoded is not None:
                        for name, mask in [('style', decoded['style_mask']), ('new', decoded['new_mask'])]:
                            n = int(mask.sum().item())
                            if n > 0:
                                split[name]['n'] += n
                                split[name]['sem_taw'] += hits_sem_taw[mask].sum().item()
                                split[name]['sem_tag'] += hits_sem_tag[mask].sum().item()
                                center_mask = center_valid & mask
                                if center_mask.any():
                                    split[name]['center'] += center_hits[center_mask].sum().item()
                                    split[name]['center_n'] += int(center_mask.sum().item())
                                micro_mask = micro_valid & mask
                                if micro_mask.any():
                                    split[name]['micro'] += micro_hits[micro_mask].sum().item()
                                    split[name]['micro_n'] += int(micro_mask.sum().item())

        n = max(total_num, 1)
        center_acc = total_center / max(total_center_num, 1)
        micro_acc = total_micro / max(total_micro_num, 1)
        if self.log_split_metrics or self.log_proto_metrics:
            parts = []
            for name in ['new', 'style']:
                sn = split[name]['n']
                if sn > 0:
                    part = (
                        f"{name}:n={sn},sem_taw={split[name]['sem_taw'] / sn:.3f},"
                        f"sem_tag={split[name]['sem_tag'] / sn:.3f}"
                    )
                    cn = split[name]['center_n']
                    mn = split[name]['micro_n']
                    if cn > 0:
                        part += f",center={split[name]['center'] / cn:.3f},center_n={cn}"
                    if mn > 0:
                        part += f",micro={split[name]['micro'] / mn:.3f},micro_n={mn}"
                    parts.append(part)
            if parts:
                print(f"| SemanticCEProtoCompare eval task={t} current={current_t}: " + " | ".join(parts))
        if self.log_proto_metrics:
            print(
                f"| SemanticCEProtoCompare eval proto task={t} current={current_t}: "
                f"sem_taw={total_sem_taw / n:.3f}, sem_tag={total_sem_tag / n:.3f}, "
                f"center={center_acc:.3f}, center_n={total_center_num}, "
                f"micro={micro_acc:.3f}, micro_n={total_micro_num}"
            )
        return total_loss / n, center_acc, micro_acc

    def criterion(self, t, outputs, targets):
        raise RuntimeError('semantic_ce_proto_compare overrides train_epoch and does not use criterion(outputs, targets)')

    def _semantic_ce_loss(self, feats, semantic_targets, current_t):
        logits = self.model.semantic_classifier(feats)
        return self._semantic_ce_loss_from_logits(logits, semantic_targets, self._seen_semantic_ids(current_t))

    def _semantic_ce_loss_from_logits(self, logits, semantic_targets, class_ids):
        ids_t = torch.tensor(class_ids, dtype=torch.long, device=self.device)
        logits_seen = logits[:, ids_t]
        id_to_local = {sid: i for i, sid in enumerate(class_ids)}
        local_targets = torch.tensor(
            [id_to_local[int(y.item())] for y in semantic_targets],
            dtype=torch.long,
            device=self.device,
        )
        return F.cross_entropy(logits_seen, local_targets)

    def _predict_from_ids(self, logits, class_ids):
        ids_t = torch.tensor(class_ids, dtype=torch.long, device=self.device)
        pred_local = logits[:, ids_t].argmax(1)
        return ids_t[pred_local]

    @torch.no_grad()
    def _center_predict_hits(self, feats, semantic_targets, class_ids):
        known = sorted(cid for cid in self.center_means if cid in set(class_ids))
        hits = torch.full_like(semantic_targets, -1, dtype=torch.float32, device=self.device)
        if feats.numel() == 0 or not known:
            return hits
        centers_np = np.stack([self.center_means[cid] for cid in known])
        centers = torch.from_numpy(centers_np).to(device=feats.device, dtype=feats.dtype)
        dists = ((feats.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(dim=2)
        pred_idx = torch.argmin(dists, dim=1)
        class_ids_t = torch.tensor(known, dtype=torch.long, device=self.device)
        preds = class_ids_t[pred_idx]
        known_set = set(known)
        valid = torch.tensor(
            [int(y.item()) in known_set for y in semantic_targets],
            dtype=torch.bool,
            device=self.device,
        )
        hits[valid] = (preds[valid] == semantic_targets[valid]).float()
        return hits

    @torch.no_grad()
    def _micro_predict_hits(self, feats, semantic_targets, class_ids):
        known = sorted(cid for cid in self.store.known_classes() if cid in set(class_ids))
        hits = torch.full_like(semantic_targets, -1, dtype=torch.float32, device=self.device)
        if feats.numel() == 0 or not known:
            return hits
        dist_cols = [self.store.mahal_distance_torch(feats, cid) for cid in known]
        dists_t = torch.stack(dist_cols, dim=1)
        pred_idx = torch.argmin(dists_t, dim=1)
        class_ids_t = torch.tensor(known, dtype=torch.long, device=self.device)
        preds = class_ids_t[pred_idx]
        known_set = set(known)
        valid = torch.tensor(
            [int(y.item()) in known_set for y in semantic_targets],
            dtype=torch.bool,
            device=self.device,
        )
        hits[valid] = (preds[valid] == semantic_targets[valid]).float()
        return hits

    def _update_representations(self, t, trn_loader):
        config = self._get_task_cfg(t) or {}
        new_classes = set(int(x) for x in config.get('new_classes', []))
        style_classes = set(int(x) for x in (config.get('style_classes') or []))
        self.model.eval()
        class_feats = {}
        with torch.no_grad():
            for batch in trn_loader:
                images, targets, _ = self._unpack_batch(batch)
                images = images.to(self.device)
                targets = targets.to(self.device)
                _, feats = self.model(images, return_features=True)
                feats_np = feats.cpu().numpy()
                decoded = self._decode_task_targets(t, targets)
                if decoded is None:
                    targets_np = targets.detach().cpu().numpy()
                    for sid, feat in zip(targets_np, feats_np):
                        class_feats.setdefault(int(sid), []).append(feat)
                    continue

                local_targets = decoded['local_targets']
                style_count = decoded['style_ids_t'].numel()
                style_mask = decoded['style_mask']
                new_mask = decoded['new_mask']
                if new_mask.any() and decoded['new_ids_t'].numel() > 0:
                    new_local = (local_targets[new_mask] - style_count).long()
                    new_sem = decoded['new_ids_t'][new_local].detach().cpu().numpy()
                    new_feats = feats_np[new_mask.detach().cpu().numpy()]
                    for sid, feat in zip(new_sem, new_feats):
                        class_feats.setdefault(int(sid), []).append(feat)
                if style_mask.any() and decoded['style_ids_t'].numel() > 0:
                    style_local = local_targets[style_mask].long()
                    style_sem = decoded['style_ids_t'][style_local].detach().cpu().numpy()
                    style_feats = feats_np[style_mask.detach().cpu().numpy()]
                    for sid, feat in zip(style_sem, style_feats):
                        class_feats.setdefault(int(sid), []).append(feat)

        for gid, feats in class_feats.items():
            feats_arr = np.stack(feats)
            self._update_center(gid, feats_arr)
            if gid in new_classes:
                self.store.init_class(gid, feats_arr)
            elif gid in style_classes:
                if gid in self.store.clusters:
                    self.store.update_style(gid, feats_arr)
                else:
                    self.store.init_class(gid, feats_arr)
            elif gid not in self.store.clusters:
                self.store.init_class(gid, feats_arr)
        if self.log_proto_metrics:
            self._log_representation_stats(t, sorted(new_classes), sorted(style_classes))

    def _update_center(self, class_id, features):
        class_id = int(class_id)
        new_count = int(len(features))
        new_mean = features.mean(axis=0).astype(np.float32, copy=False)
        if class_id not in self.center_means:
            self.center_means[class_id] = new_mean
            self.center_counts[class_id] = new_count
            return
        old_count = self.center_counts[class_id]
        old_mean = self.center_means[class_id]
        total = old_count + new_count
        self.center_means[class_id] = ((old_count * old_mean + new_count * new_mean) / total).astype(np.float32, copy=False)
        self.center_counts[class_id] = total

    def _log_representation_stats(self, t, new_classes, style_classes):
        known_micro = sorted(self.store.known_classes())
        cluster_counts = {cid: len(self.store.clusters[cid]) for cid in known_micro}
        avg_k = sum(cluster_counts.values()) / max(len(cluster_counts), 1)
        multi = [cid for cid, k in cluster_counts.items() if k > 1]
        style_k = {cid: cluster_counts[cid] for cid in style_classes if cid in cluster_counts}
        print(
            f"| SemanticCEProtoCompare reps t={t}: "
            f"center_classes={len(self.center_means)}, micro_classes={len(known_micro)}, "
            f"avg_k={avg_k:.2f}, multi_k={multi}, style_k={style_k}, new={new_classes}"
        )

    def _load_task_config(self):
        path = os.path.join(dataset_config['domainnet']['path'], 'task_config.json')
        with open(path, 'r') as f:
            return json.load(f)

    def _get_task_cfg(self, t):
        if t in self.task_config:
            return self.task_config[t]
        return self.task_config.get(str(t))

    def _decode_task_targets(self, t, targets):
        cfg = self._get_task_cfg(t)
        if cfg is None:
            return None
        style_ids = cfg.get('style_classes') or []
        new_ids = cfg.get('new_classes') or []
        offset = int(self.model.task_offset[t].item())
        local_targets = (targets - offset).long()
        num_style = len(style_ids)
        style_mask = local_targets < num_style
        return {
            'local_targets': local_targets,
            'style_mask': style_mask,
            'new_mask': ~style_mask,
            'style_ids_t': torch.tensor(style_ids, dtype=torch.long, device=self.device),
            'new_ids_t': torch.tensor(new_ids, dtype=torch.long, device=self.device),
        }

    def _targets_to_semantic(self, t, targets):
        decoded = self._decode_task_targets(t, targets)
        if decoded is None:
            return targets.long()
        local_targets = decoded['local_targets']
        style_mask = decoded['style_mask']
        new_mask = decoded['new_mask']
        style_ids_t = decoded['style_ids_t']
        new_ids_t = decoded['new_ids_t']
        num_style = style_ids_t.numel()
        semantic_targets = torch.empty_like(local_targets, dtype=torch.long)
        if style_mask.any() and num_style > 0:
            semantic_targets[style_mask] = style_ids_t[local_targets[style_mask]]
        if new_mask.any() and new_ids_t.numel() > 0:
            new_local = (local_targets[new_mask] - num_style).long()
            semantic_targets[new_mask] = new_ids_t[new_local]
        return semantic_targets

    def _task_semantic_ids(self, t):
        cfg = self._get_task_cfg(t)
        if cfg is not None:
            return sorted(set((cfg.get('style_classes') or []) + (cfg.get('new_classes') or [])))
        off = int(self.model.task_offset[t].item())
        ncla = int(self.model.task_cls[t].item())
        return list(range(off, off + ncla))

    def _seen_semantic_ids(self, t):
        ids = []
        for u in range(t + 1):
            ids.extend(self._task_semantic_ids(u))
        return sorted(set(ids))

    @staticmethod
    def _unpack_batch(batch):
        if len(batch) == 3:
            images, targets, is_style = batch
            return images, targets, is_style
        images, targets = batch
        return images, targets, None
