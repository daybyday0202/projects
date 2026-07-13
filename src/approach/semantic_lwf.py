import json
import os
from argparse import ArgumentParser
from copy import deepcopy

import torch
import torch.nn.functional as F

from .incremental_learning import Inc_Learning_Appr
from datasets.dataset_config import dataset_config


class Appr(Inc_Learning_Appr):
    """Semantic LwF baseline for DomainNet-CIL.

    Uses a single 100-class semantic classifier and distills previous semantic
    logits over old seen semantic IDs. Mixed-task style samples are decoded back
    to their original semantic labels before training and evaluation.
    """

    def __init__(self, model, device, nepochs=100, lr=0.05, lr_min=1e-4, lr_factor=3,
                 lr_patience=5, clipgrad=10000, momentum=0, wd=0, multi_softmax=False,
                 wu_nepochs=0, wu_lr_factor=1, fix_bn=False, eval_on_train=False,
                 exemplars_dataset=None, c_total=None, log_split_metrics=False,
                 lamb=1.0, T=2.0):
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
        self.lamb = float(lamb)
        self.T = float(T)
        self.model.semantic_classifier = torch.nn.Linear(model.out_size, self.c_total).to(device)
        self.model_old = None

    @staticmethod
    def extra_parser(args):
        parser = ArgumentParser()
        parser.add_argument('--semantic-c-total', dest='c_total', default=None, type=int)
        parser.add_argument('--log-split-metrics', action='store_true')
        parser.add_argument('--lamb', default=1.0, type=float)
        parser.add_argument('--T', default=2.0, type=float)
        return parser.parse_known_args(args)

    @staticmethod
    def exemplars_dataset_class():
        return None

    def _get_optimizer(self):
        params = list(self.model.model.parameters()) + list(self.model.semantic_classifier.parameters())
        return torch.optim.SGD(params, lr=self.lr, weight_decay=self.wd, momentum=self.momentum)

    def pre_train_process(self, t, trn_loader):
        if t > 0:
            self.model_old = deepcopy(self.model)
            self.model_old.eval()
            self.model_old.freeze_all()
        super().pre_train_process(t, trn_loader)

    def train_epoch(self, t, trn_loader):
        self.model.train()
        if self.fix_bn and t > 0:
            self.model.freeze_bn()
        for batch in trn_loader:
            images, targets, _ = self._unpack_batch(batch)
            images = images.to(self.device)
            targets = targets.to(self.device)

            _, feats = self.model(images, return_features=True)
            logits = self.model.semantic_classifier(feats)
            semantic_targets = self._targets_to_semantic(t, targets)
            loss = self._semantic_ce_loss_from_logits(logits, semantic_targets, self._seen_semantic_ids(t))

            if t > 0 and self.model_old is not None and self.lamb > 0:
                with torch.no_grad():
                    _, old_feats = self.model_old(images, return_features=True)
                    old_logits = self.model_old.semantic_classifier(old_feats)
                loss = loss + self.lamb * self._distill_loss(logits, old_logits, self._seen_semantic_ids(t - 1))

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipgrad)
            self.optimizer.step()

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
                pred_taw = self._predict_from_ids(logits, task_ids)
                pred_tag = self._predict_from_ids(logits, seen_ids)
                hits_taw = (pred_taw == semantic_targets).float()
                hits_tag = (pred_tag == semantic_targets).float()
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
                        f"{name}:n={sn},taw={split[name]['taw'] / sn:.3f},tag={split[name]['tag'] / sn:.3f}"
                    )
            if parts:
                print(f"| SemanticLwF eval task={t} current={current_t}: " + " | ".join(parts))
        return total_loss / n, total_taw / n, total_tag / n

    def criterion(self, t, outputs, targets):
        raise RuntimeError('semantic_lwf overrides train_epoch and does not use criterion(outputs, targets)')

    def _distill_loss(self, logits, old_logits, old_ids):
        if len(old_ids) == 0:
            return torch.tensor(0.0, device=self.device)
        ids_t = torch.tensor(old_ids, dtype=torch.long, device=self.device)
        temperature = max(self.T, 1e-6)
        student = F.log_softmax(logits[:, ids_t] / temperature, dim=1)
        teacher = F.softmax(old_logits[:, ids_t] / temperature, dim=1)
        return F.kl_div(student, teacher, reduction='batchmean') * (temperature ** 2)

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
