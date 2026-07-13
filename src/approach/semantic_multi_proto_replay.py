import json
import os
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F

from .incremental_learning import Inc_Learning_Appr
from datasets.dataset_config import dataset_config


class Appr(Inc_Learning_Appr):
    def __init__(self, model, device, nepochs=100, lr=0.05, lr_min=1e-4, lr_factor=3,
                 lr_patience=5, clipgrad=10000, momentum=0, wd=0, multi_softmax=False,
                 wu_nepochs=0, wu_lr_factor=1, fix_bn=False, eval_on_train=False,
                 exemplars_dataset=None, c_total=None, log_split_metrics=False,
                 memory_per_class=20, replay_batch_size=128):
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
        self.memory_per_class = int(memory_per_class)
        self.replay_batch_size = int(replay_batch_size)
        self.model.semantic_classifier = torch.nn.Linear(model.out_size, self.c_total).to(device)
        self.replay_buffer = {}
        self.proto_means = {}

    @staticmethod
    def extra_parser(args):
        parser = ArgumentParser()
        parser.add_argument('--semantic-c-total', dest='c_total', default=None, type=int)
        parser.add_argument('--log-split-metrics', action='store_true')
        parser.add_argument('--memory-per-class', default=20, type=int)
        parser.add_argument('--replay-batch-size', default=128, type=int)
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

            replay_images, replay_targets = self._sample_replay()
            if replay_images is not None:
                replay_images = replay_images.to(self.device)
                replay_targets = replay_targets.to(self.device)
                _, replay_feats = self.model(replay_images, return_features=True)
                loss = loss + self._semantic_ce_loss(replay_feats, replay_targets, current_t=t)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipgrad)
            self.optimizer.step()

    def post_train_process(self, t, trn_loader):
        self._update_replay_buffer(t, trn_loader)
        self._rebuild_prototypes()
        self._log_replay_buffer(t)

    def eval(self, t, val_loader, val_loader_1=None):
        current_t = len(self.model.heads) - 1
        task_ids = self._task_semantic_ids(t)
        seen_ids = self._seen_semantic_ids(current_t)
        with torch.no_grad():
            self.model.eval()
            total_loss, total_taw, total_tag, total_num = 0.0, 0.0, 0.0, 0
            split = {
                'new': {'n': 0, 'taw': 0.0, 'tag': 0.0},
                'style': {'n': 0, 'taw': 0.0, 'tag': 0.0},
            }
            for batch in val_loader:
                images, targets, _ = self._unpack_batch(batch)
                images = images.to(self.device)
                targets = targets.to(self.device)
                _, feats = self.model(images, return_features=True)
                logits = self.model.semantic_classifier(feats)
                semantic_targets = self._targets_to_semantic(t, targets)
                loss = self._semantic_ce_loss_from_logits(logits, semantic_targets, seen_ids)
                hits_taw = self._proto_predict_hits(feats, semantic_targets, task_ids)
                hits_tag = self._proto_predict_hits(feats, semantic_targets, seen_ids)
                total_loss += loss.item() * len(targets)
                total_taw += hits_taw.sum().item()
                total_tag += hits_tag.sum().item()
                total_num += len(targets)

                if self.log_split_metrics:
                    decoded = self._decode_task_targets(t, targets)
                    if decoded is not None:
                        for name, mask in [('style', decoded['style_mask']), ('new', decoded['new_mask'])]:
                            n = int(mask.sum().item())
                            if n > 0:
                                split[name]['n'] += n
                                split[name]['taw'] += hits_taw[mask].sum().item()
                                split[name]['tag'] += hits_tag[mask].sum().item()

        n = max(total_num, 1)
        if self.log_split_metrics:
            parts = []
            for name in ['new', 'style']:
                sn = split[name]['n']
                if sn > 0:
                    parts.append(
                        f"{name}:n={sn},multi_proto_taw={split[name]['taw'] / sn:.3f},"
                        f"multi_proto_tag={split[name]['tag'] / sn:.3f}"
                    )
            if parts:
                print(f"| SemanticMultiProtoReplay eval task={t} current={current_t}: " + " | ".join(parts))
        return total_loss / n, total_taw / n, total_tag / n

    def criterion(self, t, outputs, targets):
        raise RuntimeError('semantic_multi_proto_replay overrides train_epoch and does not use criterion(outputs, targets)')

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

    @torch.no_grad()
    def _proto_predict_hits(self, feats, semantic_targets, class_ids):
        known = sorted(cid for cid in set(class_ids) if any(key[0] == cid for key in self.proto_means))
        if feats.numel() == 0 or not known:
            return torch.zeros_like(semantic_targets, dtype=torch.float32, device=self.device)
        class_dists = []
        for cid in known:
            centers = [self.proto_means[key] for key in sorted(self.proto_means) if key[0] == cid]
            centers_np = np.stack(centers)
            centers_t = torch.from_numpy(centers_np).to(device=feats.device, dtype=feats.dtype)
            dists = ((feats.unsqueeze(1) - centers_t.unsqueeze(0)) ** 2).sum(dim=2).min(dim=1).values
            class_dists.append(dists)
        dist_mat = torch.stack(class_dists, dim=1)
        pred_idx = torch.argmin(dist_mat, dim=1)
        class_ids_t = torch.tensor(known, dtype=torch.long, device=self.device)
        preds = class_ids_t[pred_idx]
        return (preds == semantic_targets).float()

    def _sample_replay(self):
        if self.replay_batch_size <= 0 or self._replay_size() == 0:
            return None, None
        keys = sorted(key for key, samples in self.replay_buffer.items() if samples)
        if not keys:
            return None, None
        per_key = max(1, self.replay_batch_size // len(keys))
        images = []
        targets = []
        for key in keys:
            samples = self.replay_buffer[key]
            k = min(per_key, len(samples))
            if k <= 0:
                continue
            idx = np.random.choice(len(samples), size=k, replace=False)
            for i in idx:
                images.append(samples[i])
                targets.append(key[0])
        if not images:
            return None, None
        if len(images) > self.replay_batch_size:
            idx = np.random.choice(len(images), size=self.replay_batch_size, replace=False)
            images = [images[i] for i in idx]
            targets = [targets[i] for i in idx]
        return torch.stack(images, dim=0), torch.tensor(targets, dtype=torch.long)

    def _replay_size(self):
        return int(sum(len(v) for v in self.replay_buffer.values()))

    def _update_replay_buffer(self, t, trn_loader):
        if self.memory_per_class <= 0:
            return
        key_to_imgs = {}
        for batch in trn_loader:
            images, targets, _ = self._unpack_batch(batch)
            targets = targets.to(self.device)
            semantic_targets = self._targets_to_semantic(t, targets).detach().cpu().numpy()
            variants = self._targets_to_variants(t, targets)
            for img_t, sid, variant in zip(images.detach().cpu(), semantic_targets, variants):
                key_to_imgs.setdefault((int(sid), variant), []).append(img_t)

        for key, imgs in key_to_imgs.items():
            if len(imgs) > self.memory_per_class:
                idx = np.random.choice(len(imgs), size=self.memory_per_class, replace=False)
                selected = [imgs[i] for i in idx]
            else:
                selected = imgs
            self.replay_buffer[key] = selected

    @torch.no_grad()
    def _rebuild_prototypes(self):
        self.proto_means = {}
        if self._replay_size() == 0:
            return
        self.model.eval()
        for key, samples in self.replay_buffer.items():
            if not samples:
                continue
            feats_all = []
            for start in range(0, len(samples), 128):
                images = torch.stack(samples[start:start + 128], dim=0).to(self.device)
                _, feats = self.model(images, return_features=True)
                feats_all.append(feats.detach().cpu().numpy())
            feats_np = np.concatenate(feats_all, axis=0)
            self.proto_means[key] = feats_np.mean(axis=0).astype(np.float32, copy=False)

    def _log_replay_buffer(self, t):
        if self.memory_per_class <= 0:
            print(f"| SemanticMultiProtoReplay replay t={t}: disabled")
            return
        counts = {key: len(samples) for key, samples in sorted(self.replay_buffer.items()) if samples}
        total = sum(counts.values())
        semantic_classes = len(set(key[0] for key in counts))
        variants = len(counts)
        print(
            f"| SemanticMultiProtoReplay replay t={t}: total={total}, "
            f"classes={semantic_classes}, variants={variants}, "
            f"memory_per_class={self.memory_per_class}, prototypes={len(self.proto_means)}"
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
            'style_domain': cfg.get('style_domain'),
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

    def _targets_to_variants(self, t, targets):
        decoded = self._decode_task_targets(t, targets)
        if decoded is None:
            return ['real'] * int(targets.numel())
        style_domain = decoded['style_domain'] or 'style'
        style_mask = decoded['style_mask'].detach().cpu().numpy().astype(bool)
        return [style_domain if is_style else 'real' for is_style in style_mask]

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
