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
                 lamb_cluster=0.1, k_max=5, tau_merge=2.5, tau_delete=5,
                 log_cluster_metrics=False):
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
        self.lamb_cluster = float(lamb_cluster)
        self.log_cluster_metrics = bool(log_cluster_metrics)
        self.model.semantic_classifier = torch.nn.Linear(model.out_size, self.c_total).to(device)
        self.store = MicroClusterStore(model.out_size, k_max=k_max, tau_merge=tau_merge, tau_delete=tau_delete)
        self._cluster_epoch_stats = None

    @staticmethod
    def extra_parser(args):
        parser = ArgumentParser()
        parser.add_argument('--semantic-c-total', dest='c_total', default=None, type=int)
        parser.add_argument('--log-split-metrics', action='store_true')
        parser.add_argument('--lamb-cluster', default=0.1, type=float,
                            help='Weight for style-sample micro-cluster regularization')
        parser.add_argument('--k-max', default=5, type=int,
                            help='Max micro-clusters per class')
        parser.add_argument('--tau-merge', default=2.5, type=float,
                            help='Mahalanobis merge threshold')
        parser.add_argument('--tau-delete', default=5, type=int,
                            help='Min samples to keep a cluster')
        parser.add_argument('--log-cluster-metrics', action='store_true')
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
        self._cluster_epoch_stats = {'count': 0, 'correct': 0, 'loss_sum': 0.0}
        for batch in trn_loader:
            images, targets, _ = self._unpack_batch(batch)
            images = images.to(self.device)
            targets = targets.to(self.device)
            _, feats = self.model(images, return_features=True)
            semantic_targets = self._targets_to_semantic(t, targets)
            loss = self._semantic_ce_loss(feats, semantic_targets, current_t=t)

            decoded = self._decode_task_targets(t, targets)
            if decoded is not None and self.lamb_cluster > 0:
                style_mask = decoded['style_mask']
                if style_mask.any():
                    cluster_loss = self._cluster_loss(feats[style_mask], semantic_targets[style_mask])
                    loss = loss + self.lamb_cluster * cluster_loss

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipgrad)
            self.optimizer.step()
        if self.log_cluster_metrics:
            self._log_cluster_epoch_stats(t)

    def post_train_process(self, t, trn_loader):
        self._update_clusters(t, trn_loader)

    def eval(self, t, val_loader, val_loader_1=None):
        current_t = len(self.model.heads) - 1
        task_ids = self._task_semantic_ids(t)
        seen_ids = self._seen_semantic_ids(current_t)
        with torch.no_grad():
            self.model.eval()
            total_loss, total_taw, total_tag, total_num = 0.0, 0.0, 0.0, 0
            total_cluster, total_cluster_num = 0.0, 0
            split = {
                'new': {'n': 0, 'taw': 0.0, 'tag': 0.0, 'cluster': 0.0, 'cluster_n': 0},
                'style': {'n': 0, 'taw': 0.0, 'tag': 0.0, 'cluster': 0.0, 'cluster_n': 0},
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
                hits_taw = (pred_taw == semantic_targets).float()
                hits_tag = (pred_tag == semantic_targets).float()
                total_loss += loss.item() * len(targets)
                total_taw += hits_taw.sum().item()
                total_tag += hits_tag.sum().item()
                total_num += len(targets)

                cluster_hits = self._cluster_predict_hits(feats, semantic_targets)
                cluster_valid = cluster_hits >= 0
                if cluster_valid.any():
                    total_cluster += cluster_hits[cluster_valid].sum().item()
                    total_cluster_num += int(cluster_valid.sum().item())

                if self.log_split_metrics or self.log_cluster_metrics:
                    decoded = self._decode_task_targets(t, targets)
                    if decoded is not None:
                        for name, mask in [('style', decoded['style_mask']), ('new', decoded['new_mask'])]:
                            n = int(mask.sum().item())
                            if n > 0:
                                split[name]['n'] += n
                                split[name]['taw'] += hits_taw[mask].sum().item()
                                split[name]['tag'] += hits_tag[mask].sum().item()
                                if self.log_cluster_metrics:
                                    valid = cluster_valid & mask
                                    if valid.any():
                                        split[name]['cluster'] += cluster_hits[valid].sum().item()
                                        split[name]['cluster_n'] += int(valid.sum().item())

        n = max(total_num, 1)
        if self.log_split_metrics or self.log_cluster_metrics:
            parts = []
            for name in ['new', 'style']:
                sn = split[name]['n']
                if sn > 0:
                    part = f"{name}:n={sn},taw={split[name]['taw'] / sn:.3f},tag={split[name]['tag'] / sn:.3f}"
                    cn = split[name]['cluster_n']
                    if self.log_cluster_metrics and cn > 0:
                        part += f",cluster={split[name]['cluster'] / cn:.3f},cluster_n={cn}"
                    parts.append(part)
            if parts:
                print(f"| SemanticCECluster eval task={t} current={current_t}: " + " | ".join(parts))
        if self.log_cluster_metrics and total_cluster_num > 0:
            print(
                f"| SemanticCECluster eval cluster task={t} current={current_t}: "
                f"acc={total_cluster / total_cluster_num:.3f}, n={total_cluster_num}"
            )
        return total_loss / n, total_taw / n, total_tag / n

    def criterion(self, t, outputs, targets):
        raise RuntimeError('semantic_ce_cluster overrides train_epoch and does not use criterion(outputs, targets)')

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

    def _cluster_loss(self, feats, semantic_targets):
        known = sorted(self.store.known_classes())
        valid_classes = [cid for cid in known if cid in set(int(y.item()) for y in semantic_targets)]
        if feats.numel() == 0 or not valid_classes:
            return torch.tensor(0.0, device=self.device)

        class_ids = sorted(known)
        id_to_local = {cid: i for i, cid in enumerate(class_ids)}
        valid_mask = torch.tensor(
            [int(y.item()) in id_to_local for y in semantic_targets],
            dtype=torch.bool,
            device=self.device,
        )
        if not valid_mask.any():
            return torch.tensor(0.0, device=self.device)

        feats_valid = feats[valid_mask]
        targets_valid = semantic_targets[valid_mask]
        dist_cols = [self.store.mahal_distance_torch(feats_valid, cid) for cid in class_ids]
        dists_t = torch.stack(dist_cols, dim=1)
        logits = -dists_t
        local_targets = torch.tensor(
            [id_to_local[int(y.item())] for y in targets_valid],
            dtype=torch.long,
            device=self.device,
        )
        loss = F.cross_entropy(logits, local_targets)
        if self.log_cluster_metrics and self._cluster_epoch_stats is not None:
            pred = logits.argmax(dim=1)
            stats = self._cluster_epoch_stats
            stats['count'] += int(local_targets.numel())
            stats['correct'] += int((pred == local_targets).sum().item())
            stats['loss_sum'] += float(loss.item()) * int(local_targets.numel())
        return loss

    @torch.no_grad()
    def _cluster_predict_hits(self, feats, semantic_targets):
        known = sorted(self.store.known_classes())
        hits = torch.full_like(semantic_targets, -1, dtype=torch.float32, device=self.device)
        if feats.numel() == 0 or not known:
            return hits
        class_ids = sorted(known)
        dist_cols = [self.store.mahal_distance_torch(feats, cid) for cid in class_ids]
        dists_t = torch.stack(dist_cols, dim=1)
        pred_idx = torch.argmin(dists_t, dim=1)
        class_ids_t = torch.tensor(class_ids, dtype=torch.long, device=self.device)
        preds = class_ids_t[pred_idx]
        valid = torch.tensor(
            [int(y.item()) in known for y in semantic_targets],
            dtype=torch.bool,
            device=self.device,
        )
        hits[valid] = (preds[valid] == semantic_targets[valid]).float()
        return hits

    def _log_cluster_epoch_stats(self, t):
        stats = self._cluster_epoch_stats
        if stats is None or stats['count'] == 0:
            print(f"| SemanticCECluster train cluster t={t}: no eligible style samples")
            return
        n = max(stats['count'], 1)
        print(
            f"| SemanticCECluster train cluster t={t}: samples={n} "
            f"acc={stats['correct'] / n:.3f} loss={stats['loss_sum'] / n:.3f}"
        )

    def _update_clusters(self, t, trn_loader):
        config = self._get_task_cfg(t) or {}
        new_classes = config.get('new_classes', [])
        style_classes = config.get('style_classes') or []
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

        for gid in new_classes:
            if gid in class_feats and len(class_feats[gid]) >= 2:
                self.store.init_class(gid, np.stack(class_feats[gid]))
        for gid in style_classes:
            if gid in class_feats and len(class_feats[gid]) >= 2:
                if gid in self.store.clusters:
                    self.store.update_style(gid, np.stack(class_feats[gid]))
                else:
                    self.store.init_class(gid, np.stack(class_feats[gid]))
        if self.log_cluster_metrics:
            known = sorted(self.store.known_classes())
            print(f"| SemanticCECluster clusters t={t}: classes={len(known)} ids={known}")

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
