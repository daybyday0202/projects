"""
Dynamic Micro-Cluster Prototype Method for Class-Incremental Learning with Intra-Class Style Drift

Key design:
    - Global Simplex ETF classifier: W_global ∈ ℝ^(C_total × D)
      Each class vector w_c satisfies:
          ||w_c||² = D / C_total
          w_i · w_j = -D / (C_total(C_total-1))  for i ≠ j
    - Heads are bypassed at inference; logits = features @ W_global^T
    - Micro-cluster prototypes handle style-variant classes

Loss design:
    L = L_CE(feat @ W_t^T) + L_proto(style) + lambda_d * L_feat_distill(old)

Micro-cluster update (after each task):
    - new_classes: fit GMM+BIC on backbone features to initialize K Gaussian clusters
    - style_classes: merge into existing cluster (if Mahalanobis dist <= tau_merge) or add new cluster
    - redundancy cleanup: merge near clusters, delete sparse clusters
"""

import torch
import torch.nn.functional as F
import numpy as np
import time
from copy import deepcopy
from argparse import ArgumentParser
from sklearn.mixture import GaussianMixture

from .incremental_learning import Inc_Learning_Appr


def construct_simplex_etf(C_total, D, seed=42):
    """Construct a global Simplex ETF weight matrix W ∈ ℝ^(C_total × D).

    Properties:
        - All rows have equal norm: ||w_i||² = D / C_total
        - All off-diagonal entries equal: W @ W^T has diag = D/C_total,
          off-diag = -D / (C_total * (C_total - 1))

    This is NOT orthogonal (w_i · w_j ≠ 0 for i≠j). It is a true Simplex ETF.

    Requires: D >= C_total - 1
    Construction: project centered simplex vertices from ℝ^C into the
    rank-(C-1) subspace, then expand to ℝ^D via an orthogonal matrix.
    """
    assert D >= C_total - 1, f"Need D >= C-1, got D={D}, C={C_total}"

    # 1) Centered projection matrix: rank = C-1
    P = np.eye(C_total) - np.ones((C_total, C_total)) / C_total  # (C, C)

    # 2) Eigen-decomposition to extract the (C-1)-dim orthogonal basis of the
    #    centered subspace
    eigvals, eigvecs = np.linalg.eigh(P)
    # eigenvalues: one is ~0, the rest are 1
    B = eigvecs[:, -(C_total - 1):]  # (C, C-1), columns are orthonormal

    # 3) Scale to get unit-norm simplex vectors in that subspace:
    #    Y @ Y^T has diag=1, off-diag = -1/(C-1)
    Y = np.sqrt(C_total / (C_total - 1)) * B  # (C, C-1)

    # 4) Expand to D dimensions via a random orthogonal matrix R ∈ ℝ^(D × (C-1))
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    R = Q[:, :C_total - 1].T  # (C-1, D), rows are orthonormal

    # 5) W = sqrt(D/C) * Y @ R   (C, D)
    W = np.sqrt(D / C_total) * (Y @ R)  # (C_total, D)

    # Sanity check
    WWt = W @ W.T
    diag_val = WWt.diagonal().mean()
    off_diag_vals = [WWt[i, j] for i in range(C_total) for j in range(i + 1, C_total)]
    off_mean = np.mean(off_diag_vals)
    assert np.allclose(diag_val, D / C_total, atol=1e-6), \
        f"Diagonal mismatch: {diag_val} vs {D/C_total}"
    assert np.allclose(off_mean, -D / (C_total * (C_total - 1)), atol=1e-6), \
        f"Off-diagonal mismatch: {off_mean} vs {-D/(C_total*(C_total-1))}"

    return W.astype(np.float32)


class MicroClusterStore:
    """Per-class Gaussian micro-cluster storage."""

    def __init__(self, feat_dim, k_max=5, tau_merge=2.5, tau_delete=5):
        self.feat_dim = feat_dim
        self.k_max = k_max
        self.tau_merge = tau_merge
        self.tau_delete = tau_delete
        # clusters[class_id] = list of {'mean': np.ndarray(D,), 'cov': np.ndarray(D,D), 'n': int}
        self.clusters = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def init_class(self, class_id, features: np.ndarray):
        """Fit GMM+BIC on features and store as initial clusters for class_id."""
        clusters = self._fit_gmm(features)
        self.clusters[class_id] = clusters
        self._finalize_class(class_id)

    def update_style(self, class_id, features: np.ndarray):
        """Update clusters for class_id with style-variant features.

        If the mean of the new distribution is within tau_merge of an existing
        cluster, merge; otherwise add a new cluster. Then prune redundant clusters.
        """
        if class_id not in self.clusters or len(self.clusters[class_id]) == 0:
            # First time seeing this class (shouldn't normally happen for style tasks)
            self.init_class(class_id, features)
            return

        new_clusters = self._fit_gmm(features)
        for nc in new_clusters:
            merged = False
            for ec in self.clusters[class_id]:
                dist = self._mahal_between_means(nc['mean'], ec['mean'], ec['cov'])
                if dist <= self.tau_merge:
                    # Merge: weighted update of mean and cov
                    total_n = ec['n'] + nc['n']
                    delta = nc['mean'] - ec['mean']
                    ec['mean'] = (ec['n'] * ec['mean'] + nc['n'] * nc['mean']) / total_n
                    ec['cov'] = (ec['n'] * ec['cov'] + nc['n'] * nc['cov']) / total_n + \
                                (ec['n'] * nc['n'] / total_n ** 2) * np.outer(delta, delta)
                    ec['n'] = total_n
                    merged = True
                    break
            if not merged:
                self.clusters[class_id].append(nc)

        self._prune(class_id)
        self._finalize_class(class_id)

    def mahal_distance(self, feat: np.ndarray, class_id: int) -> float:
        """Minimum Mahalanobis distance from feat to any cluster of class_id."""
        if class_id not in self.clusters:
            return float('inf')
        min_dist = float('inf')
        for c in self.clusters[class_id]:
            d = self._mahal(feat, c['mean'], c['cov'], c.get('cov_inv'))
            if d < min_dist:
                min_dist = d
        return min_dist

    def mahal_distance_torch(self, feats: torch.Tensor, class_id: int) -> torch.Tensor:
        """Differentiable minimum Mahalanobis distance (B,) for a batch of features.

        Keeps gradients so L_proto can back-propagate through the backbone.
        cov_inv tensors are pre-cached on the same device as feats.
        """
        if class_id not in self.clusters:
            return torch.full((feats.shape[0],), float('inf'), device=feats.device)

        device = feats.device
        dtype = feats.dtype
        min_dists = None
        for c in self.clusters[class_id]:
            mean_t, cov_inv_t = self._get_torch_cache(c, device, dtype)

            diff = feats - mean_t                          # (B, D)
            # d²_i = diff_i @ cov_inv @ diff_i
            d_sq = torch.einsum('bi,ij,bj->b', diff, cov_inv_t, diff)
            d = torch.sqrt(d_sq.clamp(min=0))             # (B,)

            min_dists = d if min_dists is None else torch.minimum(min_dists, d)

        return min_dists  # (B,)

    def known_classes(self):
        return list(self.clusters.keys())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit_gmm(self, features: np.ndarray):
        """Select K via BIC, fit GMM, return list of cluster dicts."""
        n = len(features)
        k_max = min(self.k_max, n)
        best_k, best_bic, best_gmm = 1, np.inf, None
        for k in range(1, k_max + 1):
            try:
                gmm = GaussianMixture(n_components=k, covariance_type='full',
                                      reg_covar=1e-4, max_iter=200, n_init=3)
                gmm.fit(features)
                bic = gmm.bic(features)
                if bic < best_bic:
                    best_bic, best_k, best_gmm = bic, k, gmm
            except Exception:
                continue
        if best_gmm is None:
            mean = features.mean(axis=0)
            cov = np.cov(features.T) + 1e-4 * np.eye(self.feat_dim)
            return [self._make_cluster(mean, cov, n)]

        clusters = []
        weights = best_gmm.weights_
        for k in range(best_k):
            n_k = max(int(weights[k] * n), 1)
            cov_k = best_gmm.covariances_[k] + 1e-4 * np.eye(self.feat_dim)
            clusters.append(self._make_cluster(best_gmm.means_[k], cov_k, n_k))
        return clusters

    def _mahal(self, x: np.ndarray, mean: np.ndarray, cov: np.ndarray, cov_inv: np.ndarray = None) -> float:
        if cov_inv is None:
            cov_inv = self._compute_cov_inv(cov)
        diff = x - mean
        return float(np.sqrt(diff @ cov_inv @ diff))

    def _mahal_between_means(self, m1: np.ndarray, m2: np.ndarray, cov: np.ndarray) -> float:
        return self._mahal(m1, m2, cov, self._compute_cov_inv(cov))

    def _prune(self, class_id: int):
        """Merge near clusters and delete sparse ones; cap at k_max."""
        cs = self.clusters[class_id]
        # delete sparse clusters
        cs = [c for c in cs if c['n'] >= self.tau_delete]
        if not cs:
            # keep at least one
            cs = self.clusters[class_id][:1]

        # iteratively merge nearest pair if over k_max
        while len(cs) > self.k_max:
            best_pair, best_dist = (0, 1), float('inf')
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    d = self._mahal_between_means(cs[i]['mean'], cs[j]['mean'], cs[i]['cov'])
                    if d < best_dist:
                        best_dist, best_pair = d, (i, j)
            i, j = best_pair
            total_n = cs[i]['n'] + cs[j]['n']
            delta = cs[j]['mean'] - cs[i]['mean']
            merged = {
                'mean': (cs[i]['n'] * cs[i]['mean'] + cs[j]['n'] * cs[j]['mean']) / total_n,
                'cov': (cs[i]['n'] * cs[i]['cov'] + cs[j]['n'] * cs[j]['cov']) / total_n +
                       (cs[i]['n'] * cs[j]['n'] / total_n ** 2) * np.outer(delta, delta),
                'n': total_n
            }
            merged['cov_inv'] = self._compute_cov_inv(merged['cov'])
            merged['_cache_key'] = None
            cs = [c for idx, c in enumerate(cs) if idx not in (i, j)] + [merged]

        self.clusters[class_id] = cs

    def _compute_cov_inv(self, cov: np.ndarray) -> np.ndarray:
        try:
            return np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(cov)

    def _make_cluster(self, mean: np.ndarray, cov: np.ndarray, n: int):
        cov_inv = self._compute_cov_inv(cov)
        return {
            'mean': mean.astype(np.float32, copy=False),
            'cov': cov.astype(np.float32, copy=False),
            'cov_inv': cov_inv.astype(np.float32, copy=False),
            'n': int(n),
            '_cache_key': None,
        }

    def _finalize_class(self, class_id: int):
        """Ensure inverse-cov cache is valid after cluster updates."""
        if class_id not in self.clusters:
            return
        for c in self.clusters[class_id]:
            if 'cov_inv' not in c or c['cov_inv'] is None:
                c['cov_inv'] = self._compute_cov_inv(c['cov']).astype(np.float32, copy=False)
            c['_cache_key'] = None

    def _get_torch_cache(self, cluster, device: torch.device, dtype: torch.dtype):
        cache_key = (str(device), str(dtype))
        if cluster.get('_cache_key') != cache_key:
            cluster['_mean_t'] = torch.from_numpy(cluster['mean']).to(device=device, dtype=dtype)
            cluster['_cov_inv_t'] = torch.from_numpy(cluster['cov_inv']).to(device=device, dtype=dtype)
            cluster['_cache_key'] = cache_key
        return cluster['_mean_t'], cluster['_cov_inv_t']


class Appr(Inc_Learning_Appr):
    """Dynamic Micro-Cluster Prototype approach for intra-class style drift CIL.

    Uses a global Simplex ETF classifier (fixed weights, no gradient updates)
    for new-class supervision. Style-variant classes are handled by the
    micro-cluster prototype store.
    """

    def __init__(self, model, device, nepochs=100, lr=0.05, lr_min=1e-4, lr_factor=3,
                 lr_patience=5, clipgrad=10000, momentum=0, wd=0, multi_softmax=False,
                 wu_nepochs=0, wu_lr_factor=1, fix_bn=False, eval_on_train=False,
                 exemplars_dataset=None,
                 lamb_proto=1.0, lamb_distill=1.0,
                 lamb_distill_new=None, lamb_distill_style=None,
                 lamb_style_etf=1.0, etf_ce_tau=0.1, etf_ce_norm=True,
                 style_etf_log=False,
                 k_max=5, tau_merge=2.5, tau_delete=5,
                 task_config=None, c_total=None,
                 etf_extended=False, etf_style_slots=20,
                 num_exemplars=0, replay_batch_size=128, lamb_replay=1.0,
                 delta_eps=0.3, delta_lr_mult=1.0,
                 time_profile=False):
        super().__init__(model, device, nepochs, lr, lr_min, lr_factor, lr_patience,
                         clipgrad, momentum, wd, multi_softmax, wu_nepochs, wu_lr_factor,
                         fix_bn, eval_on_train, exemplars_dataset)
        self.lamb_proto = lamb_proto
        self.lamb_distill = lamb_distill
        self.lamb_distill_new = lamb_distill if lamb_distill_new is None else float(lamb_distill_new)
        self.lamb_distill_style = lamb_distill if lamb_distill_style is None else float(lamb_distill_style)
        self.lamb_style_etf = float(lamb_style_etf)
        self.etf_ce_tau = float(etf_ce_tau)
        self.etf_ce_norm = bool(etf_ce_norm)
        self.style_etf_log = bool(style_etf_log)
        self.lamb_replay = lamb_replay
        self.num_exemplars = num_exemplars
        self.replay_batch_size = replay_batch_size
        self.time_profile = bool(time_profile)
        self.task_config = task_config or {}
        self._style_etf_epoch_stats = None
        self._style_etf_eval_stats = None
        self.etf_extended = bool(etf_extended)
        self.etf_style_slots = int(etf_style_slots)

        # Determine semantic class count (always 0..n_sem-1); ETF may have extra style rows.
        # Priority: explicit c_total > task_config-derived semantic max id + 1 > fallback.
        if c_total is not None:
            n_semantic = int(c_total)
        else:
            semantic_ids = []
            for cfg in self.task_config.values():
                semantic_ids.extend(cfg.get('new_classes', []))
                semantic_ids.extend(cfg.get('style_classes', []) or [])
            n_semantic = (max(semantic_ids) + 1) if semantic_ids else 0
            if n_semantic == 0:
                n_semantic = 100  # fallback for legacy scripts without task metadata

        self.n_semantic_classes = n_semantic
        if self.etf_extended:
            if self.etf_style_slots <= 0:
                raise ValueError('etf_style_slots must be positive when etf_extended is True')
            C_etf = self.n_semantic_classes + self.etf_style_slots
        else:
            C_etf = self.n_semantic_classes

        feat_dim = model.out_size
        self.W_global = construct_simplex_etf(C_etf, feat_dim)  # (C_etf, D)
        self.W_global_t = torch.from_numpy(self.W_global).to(device)
        self.W_global_t.requires_grad = False

        # Map each semantic id that ever appears as style_classes to a slot in [0, etf_style_slots).
        self._style_sem_to_slot = {}
        if self.etf_extended:
            style_semantics = set()
            for cfg in self.task_config.values():
                for s in (cfg.get('style_classes') or []):
                    style_semantics.add(int(s))
            style_list = sorted(style_semantics)
            if len(style_list) > self.etf_style_slots:
                raise ValueError(
                    f'etf_style_slots={self.etf_style_slots} not enough for '
                    f'{len(style_list)} unique style semantics {style_list}'
                )
            self._style_sem_to_slot = {c: i for i, c in enumerate(style_list)}
            print(
                f'| ETF extended: C_etf={C_etf} (semantic={self.n_semantic_classes}, '
                f'style_slots={self.etf_style_slots}), '
                f'style_semantics_mapped={len(self._style_sem_to_slot)}'
            )

        # ----------------------------------------------------------------
        # Domain-aware ETF anchor: W_eff[c, d] = W[c] + clamp_norm(delta[c, d], eps)
        # Solves the geometric impossibility of mapping multiple visual domains
        # of the same semantic class onto a single fixed ETF direction.
        # delta[c, d] is a small learnable offset (norm <= delta_eps), giving each
        # (class, domain) pair its own local anchor while keeping the shared
        # semantic centre W[c] fixed for long-term stability.
        # ----------------------------------------------------------------
        self.domain_to_id = {'real': 0, 'clipart': 1, 'painting': 2, 'sketch': 3}
        self.num_domains = len(self.domain_to_id)
        self.delta_eps = float(delta_eps)
        self.delta_lr_mult = float(delta_lr_mult)
        self.delta = torch.nn.Parameter(
            torch.zeros(C_etf, self.num_domains, feat_dim, device=device)
        )

        self.store = MicroClusterStore(feat_dim, k_max=k_max,
                                       tau_merge=tau_merge, tau_delete=tau_delete)
        self.model_old = None
        # Independent replay buffer: semantic_class_id -> list[image_tensor(C,H,W)]
        self.replay_buffer = {}

    @staticmethod
    def extra_parser(args):
        parser = ArgumentParser()
        parser.add_argument('--lamb-proto', default=1.0, type=float,
                            help='Weight for prototype contrastive loss (default=%(default)s)')
        parser.add_argument('--lamb-distill', default=1.0, type=float,
                            help='Weight for distillation loss (default=%(default)s)')
        parser.add_argument('--lamb-distill-new', default=None, type=float,
                            help='Distillation weight on new samples (default: follow --lamb-distill)')
        parser.add_argument('--lamb-distill-style', default=None, type=float,
                            help='Distillation weight on style samples (default: follow --lamb-distill)')
        parser.add_argument('--lamb-style-etf', default=1.0, type=float,
                            help='Weight for style ETF CE loss (default=%(default)s)')
        parser.add_argument('--etf-ce-tau', default=0.1, type=float,
                            help='Temperature for ETF CE logits (default=%(default)s)')
        parser.add_argument('--etf-ce-norm', dest='etf_ce_norm', action='store_true',
                            help='Normalize features/ETF anchors before ETF CE')
        parser.add_argument('--no-etf-ce-norm', dest='etf_ce_norm', action='store_false',
                            help='Disable feature/ETF normalization in ETF CE')
        parser.set_defaults(etf_ce_norm=True)
        parser.add_argument('--style-etf-log', action='store_true',
                            help='Print per-epoch style ETF diagnostic stats')
        parser.add_argument('--k-max', default=5, type=int,
                            help='Max micro-clusters per class (default=%(default)s)')
        parser.add_argument('--tau-merge', default=2.5, type=float,
                            help='Mahalanobis merge threshold (default=%(default)s)')
        parser.add_argument('--tau-delete', default=5, type=int,
                            help='Min samples to keep a cluster (default=%(default)s)')
        parser.add_argument('--num-exemplars', default=0, type=int,
                            help='Fixed replay memory size for base-class samples only (default=%(default)s)')
        parser.add_argument('--replay-batch-size', default=128, type=int,
                            help='Replay mini-batch size sampled each step (default=%(default)s)')
        parser.add_argument('--lamb-replay', default=1.0, type=float,
                            help='Weight for replay CE loss (default=%(default)s)')
        parser.add_argument('--delta-eps', default=0.3, type=float,
                            help='Norm bound for domain-aware anchor offset delta[c,d] (default=%(default)s)')
        parser.add_argument('--delta-lr-mult', default=1.0, type=float,
                            help='LR multiplier for delta parameter relative to backbone lr (default=%(default)s)')
        parser.add_argument('--etf-extended', action='store_true',
                            help='Extended ETF semantic-view classifier: semantic rows 0..C-1 plus auxiliary '
                                 'style-view rows tied to semantic classes. Style CE targets the corresponding '
                                 'view row and evaluation merges view evidence back to 100 semantic classes.')
        parser.add_argument('--etf-style-slots', default=20, type=int,
                            help='Number of auxiliary ETF rows for style supervision when --etf-extended (default=%(default)s)')
        parser.add_argument('--time-profile', action='store_true',
                            help='Print per-epoch eval/post-train time breakdown for debugging')
        return parser.parse_known_args(args)

    @staticmethod
    def exemplars_dataset_class():
        return None

    # ------------------------------------------------------------------
    # Optimizer override: include the learnable domain offset `delta`
    # ------------------------------------------------------------------

    def _get_optimizer(self):
        backbone_params = list(self.model.parameters())
        delta_lr = self.lr * self.delta_lr_mult
        param_groups = [
            {'params': backbone_params, 'lr': self.lr},
            {'params': [self.delta], 'lr': delta_lr},
        ]
        return torch.optim.SGD(param_groups, lr=self.lr,
                               weight_decay=self.wd, momentum=self.momentum)

    # ------------------------------------------------------------------
    # Domain-aware anchor helper
    # ------------------------------------------------------------------

    def _delta_clamped(self, c_ids: torch.Tensor, d_ids: torch.Tensor) -> torch.Tensor:
        """Return delta[c_ids, d_ids] with each row norm-clamped to <= delta_eps."""
        raw = self.delta[c_ids, d_ids]                     # (B, D)
        norm = raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = torch.minimum(torch.ones_like(norm), self.delta_eps / norm)
        return raw * scale

    def _eff_anchor(self, c_ids: torch.Tensor, d_ids: torch.Tensor) -> torch.Tensor:
        """Return (B, D): W[c] + clamp_norm(delta[c, d], eps)."""
        return self.W_global_t[c_ids] + self._delta_clamped(c_ids, d_ids)

    def _delta_clamped_full(self) -> torch.Tensor:
        """Return delta with each (c, d) row norm-clamped to <= delta_eps. Shape (C, ND, D)."""
        raw = self.delta                                                        # (C, ND, D)
        norm = raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)                   # (C, ND, 1)
        scale = torch.minimum(torch.ones_like(norm), self.delta_eps / norm)     # (C, ND, 1)
        return raw * scale

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------

    def pre_train_process(self, t, trn_loader):
        """Save teacher snapshot before training task t."""
        if t > 0:
            self.model_old = deepcopy(self.model)
            self.model_old.eval()
            self.model_old.freeze_all()
        super().pre_train_process(t, trn_loader)

    def train_epoch(self, t, trn_loader):
        """Single training epoch.

        DataLoader returns (images, targets, is_style) tuples for DomainNet.

        Backbone features are extracted, then ETF logits are computed via
        features @ W_global[task_offset:task_offset+ncla].T — bypassing the
        stored head weights entirely.
        """
        self.model.train()
        if self.fix_bn and t > 0:
            self.model.freeze_bn()
        self._style_etf_epoch_stats = {
            'count': 0,
            'correct': 0,
            'margin_sum': 0.0,
            'gt_sum': 0.0,
            'wrong_sum': 0.0,
        }

        for batch in trn_loader:
            images, targets, is_style = self._unpack_batch(batch)
            images = images.to(self.device)
            targets = targets.to(self.device)
            is_style = is_style.to(self.device)

            _, feats = self.model(images, return_features=True)  # (B, D)
            # logits are built inside criterion based on semantic class ids.
            loss = self.criterion(t, feats, targets, is_style, images)

            # Replay on base classes only (style classes are never stored).
            if self.num_exemplars > 0 and t > 0 and self._replay_size() > 0:
                replay_images, replay_sem_targets = self._sample_replay()
                if replay_images is not None:
                    replay_images = replay_images.to(self.device)
                    replay_sem_targets = replay_sem_targets.to(self.device)
                    _, feats_replay = self.model(replay_images, return_features=True)
                    loss = loss + self.lamb_replay * self._replay_ce_loss(feats_replay, replay_sem_targets, t)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipgrad)
            self.optimizer.step()
        if self.style_etf_log:
            self._log_style_etf_epoch_stats(t)

    def post_train_process(self, t, trn_loader):
        """Update micro-clusters after task t finishes."""
        if self.time_profile:
            t0 = time.time()
            self._update_clusters(t, trn_loader)
            t1 = time.time()
            self._update_replay_buffer(t, trn_loader)
            t2 = time.time()
            self._log_replay_buffer(t)
            t3 = time.time()
            print(
                f"| Post-train profile t={t}: "
                f"clusters={t1 - t0:.2f}s replay_update={t2 - t1:.2f}s "
                f"replay_log={t3 - t2:.2f}s total={t3 - t0:.2f}s"
            )
            return
        self._update_clusters(t, trn_loader)
        self._update_replay_buffer(t, trn_loader)
        self._log_replay_buffer(t)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def criterion(self, t, feats, targets, is_style, images):
        """
        L = L_CE_global(new)
            + lamb_style_etf * L_style_etf_ce(style)
            + lamb_proto * L_proto(style)
            + lamb_distill * L_feat_distill(old)

        Args:
            t: current task id
            feats: backbone feature tensor (B, D)
            targets: global labels (B,)
            is_style: bool mask (B,) — True for style-class samples
            images: input images (B, C, H, W) for distillation forward pass
        """
        loss = torch.tensor(0.0, device=self.device)

        decoded = self._decode_task_targets(t, targets)
        if decoded is None:
            # Legacy fallback: keep previous behavior for non-DomainNet pipelines.
            new_mask = ~is_style
            style_mask = is_style
            if new_mask.any():
                new_sem_targets = self._targets_to_semantic(t, targets[new_mask])
                loss = loss + self._etf_ce_loss(feats[new_mask], new_sem_targets, t)

            if style_mask.any() and self.lamb_style_etf > 0:
                style_sem_targets = self._targets_to_semantic(t, targets[style_mask])
                if self.etf_extended:
                    etf_rows = self._semantic_to_style_etf_rows(style_sem_targets)
                    logits_style, local_style = self._style_aux_etf_logits_and_targets(
                        feats[style_mask], etf_rows, domain_ids=None
                    )
                else:
                    logits_style, local_style = self._etf_logits_and_targets(
                        feats[style_mask], style_sem_targets, t
                    )
                if logits_style is not None:
                    loss = loss + self.lamb_style_etf * F.cross_entropy(logits_style, local_style)
                    if self.style_etf_log:
                        self._accumulate_style_etf_stats(logits_style.detach(), local_style.detach())
            if style_mask.any() and len(self.store.known_classes()) > 0:
                loss = loss + self.lamb_proto * self._proto_loss(feats[style_mask], targets[style_mask])
        else:
            new_mask = decoded['new_mask']
            style_mask = decoded['style_mask']
            local_targets = decoded['local_targets']
            style_ids_t = decoded['style_ids_t']
            new_ids_t = decoded['new_ids_t']

            # Resolve per-sample domain ids (new -> 'real', style -> task's style_domain).
            cfg = self._get_task_cfg(t) or {}
            real_d = self.domain_to_id.get('real', 0)
            style_d = self.domain_to_id.get(cfg.get('style_domain'), real_d)

            # --- L_CE_global(new): semantic ETF CE on all seen classes ---
            if new_mask.any() and new_ids_t.numel() > 0:
                new_local_targets = local_targets[new_mask] - style_ids_t.numel()
                new_sem_targets = new_ids_t[new_local_targets.long()]
                new_domain_ids = torch.full_like(new_sem_targets, real_d)
                loss = loss + self._etf_ce_loss(
                    feats[new_mask], new_sem_targets, t, domain_ids=new_domain_ids
                )

            # --- L_style_etf_ce: style samples are also anchored by ETF CE ---
            if style_mask.any() and style_ids_t.numel() > 0 and self.lamb_style_etf > 0:
                style_sem_targets = style_ids_t[local_targets[style_mask]]
                style_domain_ids = torch.full_like(style_sem_targets, style_d)
                if self.etf_extended:
                    etf_rows = self._semantic_to_style_etf_rows(style_sem_targets)
                    logits_style, local_style = self._style_aux_etf_logits_and_targets(
                        feats[style_mask], etf_rows, domain_ids=style_domain_ids
                    )
                else:
                    logits_style, local_style = self._etf_logits_and_targets(
                        feats[style_mask], style_sem_targets, t, domain_ids=style_domain_ids
                    )
                if logits_style is not None:
                    loss = loss + self.lamb_style_etf * F.cross_entropy(logits_style, local_style)
                    if self.style_etf_log:
                        self._accumulate_style_etf_stats(logits_style.detach(), local_style.detach())

            # --- L_proto: style classes (mapped back to semantic base IDs) ---
            if style_mask.any() and len(self.store.known_classes()) > 0 and style_ids_t.numel() > 0:
                loss = loss + self.lamb_proto * self._proto_loss(feats[style_mask], style_sem_targets)

        # --- L_feat_distill: feature-level distillation on new/style with separate weights ---
        if t > 0 and self.model_old is not None:
            if new_mask.any() and self.lamb_distill_new > 0:
                loss = loss + self.lamb_distill_new * self._feat_distill_loss(
                    images[new_mask], feats[new_mask]
                )
            if style_mask.any() and self.lamb_distill_style > 0:
                loss = loss + self.lamb_distill_style * self._feat_distill_loss(
                    images[style_mask], feats[style_mask]
                )

        return loss

    def _get_task_cfg(self, t):
        if not self.task_config:
            return None
        if t in self.task_config:
            return self.task_config[t]
        return self.task_config.get(str(t))

    def _decode_task_targets(self, t, targets):
        """Decode loader targets into local task labels and style/new masks.

        For DomainNet mixed tasks, loader labels are offset by cumulative task classes.
        We recover local labels and infer style/new regions from task_config.
        """
        cfg = self._get_task_cfg(t)
        if cfg is None:
            return None

        style_ids = cfg.get('style_classes') or []
        new_ids = cfg.get('new_classes') or []
        if len(style_ids) + len(new_ids) == 0:
            return None

        offset = int(self.model.task_offset[t].item())
        local_targets = targets - offset
        num_style = len(style_ids)
        style_mask = local_targets < num_style
        new_mask = ~style_mask

        return {
            'local_targets': local_targets.long(),
            'style_mask': style_mask,
            'new_mask': new_mask,
            'style_ids_t': torch.tensor(style_ids, dtype=torch.long, device=self.device),
            'new_ids_t': torch.tensor(new_ids, dtype=torch.long, device=self.device),
        }

    def _task_semantic_ids(self, t):
        """Semantic class ids used by ETF for task t."""
        cfg = self._get_task_cfg(t)
        if cfg is not None:
            style_ids = cfg.get('style_classes') or []
            new_ids = cfg.get('new_classes') or []
            ids = style_ids + new_ids
            if len(ids) > 0:
                return ids

        # Fallback for legacy datasets with contiguous offsets.
        off = int(self.model.task_offset[t].item())
        ncla = int(self.model.task_cls[t].item())
        return list(range(off, off + ncla))

    def _seen_semantic_ids(self, t):
        ids = []
        for u in range(t + 1):
            ids.extend(self._task_semantic_ids(u))
        return sorted(set(ids))

    def _targets_to_semantic(self, t, targets: torch.Tensor) -> torch.Tensor:
        """Map offset/global loader labels back to semantic class ids."""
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
            new_local_targets = (local_targets[new_mask] - num_style).long()
            semantic_targets[new_mask] = new_ids_t[new_local_targets]
        return semantic_targets

    def _etf_ce_loss(self, feats: torch.Tensor, semantic_targets: torch.Tensor, t: int,
                     tau: float = None, domain_ids: torch.Tensor = None) -> torch.Tensor:
        """ETF CE over all seen semantic classes.

        This gives style samples a direct semantic anchor in ETF space, while
        remaining compatible with prototype and distillation terms.

        If `domain_ids` is provided, the per-sample target anchor uses the
        domain-aware effective anchor W[c] + clamp_norm(delta[c, d], eps);
        non-target anchors use W_global only (so the relative simplex-ETF
        geometry is preserved at training-time logit construction).
        """
        logits, local_targets = self._etf_logits_and_targets(
            feats, semantic_targets, t, tau, domain_ids=domain_ids
        )
        if logits is None:
            return torch.tensor(0.0, device=self.device)
        return F.cross_entropy(logits, local_targets)

    def _etf_logits_and_targets(self, feats: torch.Tensor, semantic_targets: torch.Tensor,
                                t: int, tau: float = None, domain_ids: torch.Tensor = None):
        """Build ETF logits and local target indices over seen semantic classes.

        domain_ids (optional, shape (B,)): when given, the GT-class anchor for
        each sample is replaced by W[gt] + clamp_norm(delta[gt, d_i], eps),
        while non-GT logits use the static W_global. This concentrates the
        learnable offset where it matters (the row pulling the feature in)
        without distorting the inter-class repulsion structure.
        """
        seen_ids = self._seen_semantic_ids(t)
        if len(seen_ids) == 0 or feats.numel() == 0:
            return None, None
        if tau is None:
            tau = self.etf_ce_tau
        tau = max(float(tau), 1e-6)

        ids_t = torch.tensor(seen_ids, dtype=torch.long, device=self.device)
        W = self.W_global_t[ids_t]                                     # (K, D)
        feats_used = feats
        W_used = W
        if self.etf_ce_norm:
            feats_used = F.normalize(feats_used, dim=1)
            W_used = F.normalize(W_used, dim=1)
        logits = (feats_used @ W_used.T) / tau                         # (B, K)

        id_to_local = {sid: i for i, sid in enumerate(seen_ids)}
        local_targets = torch.tensor(
            [id_to_local[int(y.item())] for y in semantic_targets],
            dtype=torch.long,
            device=self.device
        )

        if domain_ids is not None and domain_ids.numel() > 0:
            # Replace the GT-class logit per sample with the effective anchor.
            gt_ids = semantic_targets.long()
            d_ids = domain_ids.long()
            W_eff = self._eff_anchor(gt_ids, d_ids)                    # (B, D)
            if self.etf_ce_norm:
                W_eff = F.normalize(W_eff, dim=1)
            gt_logits = (feats_used * W_eff).sum(dim=1) / tau          # (B,)
            row_idx = torch.arange(feats_used.size(0), device=self.device)
            logits = logits.clone()
            logits[row_idx, local_targets] = gt_logits

        return logits, local_targets

    def _semantic_to_style_etf_rows(self, sem: torch.Tensor) -> torch.Tensor:
        """Map semantic class ids to global ETF row indices (n_semantic + slot)."""
        rows = []
        for x in sem.detach().cpu().tolist():
            sid = int(x)
            if sid not in self._style_sem_to_slot:
                raise KeyError(
                    f'Semantic id {sid} is not in style ETF map '
                    f'(configured: {sorted(self._style_sem_to_slot.keys())})'
                )
            rows.append(self.n_semantic_classes + self._style_sem_to_slot[sid])
        return torch.tensor(rows, dtype=torch.long, device=sem.device)

    def _style_aux_etf_logits_and_targets(self, feats: torch.Tensor, etf_row_targets: torch.Tensor,
                                          tau: float = None, domain_ids: torch.Tensor = None):
        """ETF CE on auxiliary style rows only (indices n_semantic .. n_semantic+slots-1).

        etf_row_targets: global ETF indices, same length as feats.
        """
        n0 = self.n_semantic_classes
        ns = self.etf_style_slots
        if feats.numel() == 0 or etf_row_targets.numel() == 0:
            return None, None
        if tau is None:
            tau = self.etf_ce_tau
        tau = max(float(tau), 1e-6)

        aux_ids = torch.arange(n0, n0 + ns, dtype=torch.long, device=self.device)
        W = self.W_global_t[aux_ids]
        feats_used = feats
        W_used = W
        if self.etf_ce_norm:
            feats_used = F.normalize(feats_used, dim=1)
            W_used = F.normalize(W_used, dim=1)
        logits = (feats_used @ W_used.T) / tau

        local_targets = (etf_row_targets.long() - n0).to(torch.long)
        if (local_targets < 0).any() or (local_targets >= ns).any():
            raise ValueError('etf_row_targets outside auxiliary ETF range')

        if domain_ids is not None and domain_ids.numel() > 0:
            gt_rows = etf_row_targets.long()
            d_ids = domain_ids.long()
            W_eff = self._eff_anchor(gt_rows, d_ids)
            if self.etf_ce_norm:
                W_eff = F.normalize(W_eff, dim=1)
            gt_logits = (feats_used * W_eff).sum(dim=1) / tau
            row_idx = torch.arange(feats_used.size(0), device=self.device)
            logits = logits.clone()
            logits[row_idx, local_targets] = gt_logits

        return logits, local_targets

    @torch.no_grad()
    def _accumulate_style_etf_stats(self, logits: torch.Tensor, local_targets: torch.Tensor):
        if logits is None or local_targets is None or self._style_etf_epoch_stats is None:
            return
        if logits.numel() == 0 or local_targets.numel() == 0:
            return
        pred = logits.argmax(dim=1)
        gt_score = logits.gather(1, local_targets.view(-1, 1)).squeeze(1)
        wrong_logits = logits.clone()
        wrong_logits.scatter_(1, local_targets.view(-1, 1), -1e9)
        max_wrong = wrong_logits.max(dim=1).values
        margin = gt_score - max_wrong

        stats = self._style_etf_epoch_stats
        stats['count'] += int(local_targets.numel())
        stats['correct'] += int((pred == local_targets).sum().item())
        stats['margin_sum'] += float(margin.sum().item())
        stats['gt_sum'] += float(gt_score.sum().item())
        stats['wrong_sum'] += float(max_wrong.sum().item())

    def _log_style_etf_epoch_stats(self, t: int):
        stats = self._style_etf_epoch_stats
        if stats is None or stats['count'] == 0:
            print(f"| Style ETF train t={t}: no style samples")
            return
        n = max(stats['count'], 1)
        acc = stats['correct'] / n
        margin = stats['margin_sum'] / n
        gt_score = stats['gt_sum'] / n
        max_wrong = stats['wrong_sum'] / n
        print(
            f"| Style ETF train t={t}: samples={n} "
            f"acc={acc:.3f} margin={margin:.3f} "
            f"gt={gt_score:.3f} wrong={max_wrong:.3f}"
        )

    @torch.no_grad()
    def _accumulate_style_etf_eval_stats(self, logits: torch.Tensor, local_targets: torch.Tensor):
        if logits is None or local_targets is None or self._style_etf_eval_stats is None:
            return
        if logits.numel() == 0 or local_targets.numel() == 0:
            return
        pred = logits.argmax(dim=1)
        gt_score = logits.gather(1, local_targets.view(-1, 1)).squeeze(1)
        wrong_logits = logits.clone()
        wrong_logits.scatter_(1, local_targets.view(-1, 1), -1e9)
        max_wrong = wrong_logits.max(dim=1).values
        margin = gt_score - max_wrong

        stats = self._style_etf_eval_stats
        stats['count'] += int(local_targets.numel())
        stats['correct'] += int((pred == local_targets).sum().item())
        stats['margin_sum'] += float(margin.sum().item())
        stats['gt_sum'] += float(gt_score.sum().item())
        stats['wrong_sum'] += float(max_wrong.sum().item())

    def _log_style_etf_eval_stats(self, t: int):
        stats = self._style_etf_eval_stats
        if stats is None or stats['count'] == 0:
            print(f"| Style ETF eval t={t}: no style samples")
            return
        n = max(stats['count'], 1)
        acc = stats['correct'] / n
        margin = stats['margin_sum'] / n
        gt_score = stats['gt_sum'] / n
        max_wrong = stats['wrong_sum'] / n
        print(
            f"| Style ETF eval t={t}: samples={n} "
            f"acc={acc:.3f} margin={margin:.3f} "
            f"gt={gt_score:.3f} wrong={max_wrong:.3f}"
        )

    def _proto_loss(self, feats: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Prototype contrastive loss using differentiable Mahalanobis distance.

        Gradients flow back through feats to the backbone so the backbone is
        actively trained to pull style-variant features toward the correct
        semantic class clusters.
        """
        known = self.store.known_classes()
        if not known:
            return torch.tensor(0.0, device=self.device)

        # Build distance matrix fully in PyTorch — keeps grad_fn on feats
        class_ids = sorted(known)
        dist_cols = []
        for cid in class_ids:
            d = self.store.mahal_distance_torch(feats, cid)  # (B,), differentiable
            dist_cols.append(d)
        dists_t = torch.stack(dist_cols, dim=1)   # (B, num_known_classes)
        neg_dists = -dists_t                       # higher = closer

        # Ground truth index in class_ids list
        gt_indices = torch.tensor(
            [class_ids.index(int(t.item())) if int(t.item()) in class_ids else 0
             for t in targets],
            device=self.device, dtype=torch.long)

        return F.cross_entropy(neg_dists, gt_indices)

    def _feat_distill_loss(self, images, feats_student):
        """Feature-level distillation: pull student backbone features toward teacher features.

        We use cosine distance — only aligns direction, is scale-invariant and
        most stable in practice. Gradients back-propagate through feats_student
        to update the student backbone.
        """
        with torch.no_grad():
            _, feats_teacher = self.model_old(images, return_features=True)

        # Cosine similarity (higher = more aligned)
        cos_sim = F.cosine_similarity(feats_student, feats_teacher, dim=1)
        # Minimize (1 - cos) so that cosine similarity is maximized
        return (1 - cos_sim).mean()

    def _replay_size(self):
        return int(sum(len(v) for v in self.replay_buffer.values()))

    def _sample_replay(self):
        """Sample a replay mini-batch from independent buffer."""
        if self._replay_size() == 0:
            return None, None
        all_items = []
        for sid, samples in self.replay_buffer.items():
            for img in samples:
                all_items.append((img, sid))
        if len(all_items) == 0:
            return None, None

        k = min(self.replay_batch_size, len(all_items))
        idx = np.random.choice(len(all_items), size=k, replace=False)
        imgs = torch.stack([all_items[i][0] for i in idx], dim=0)
        labels = torch.tensor([all_items[i][1] for i in idx], dtype=torch.long)
        return imgs, labels

    def _replay_ce_loss(self, feats, sem_targets, t):
        """Replay CE over semantic classes seen so far."""
        seen_ids = self._seen_semantic_ids(t)
        if len(seen_ids) == 0:
            return torch.tensor(0.0, device=self.device)

        ids_t = torch.tensor(seen_ids, dtype=torch.long, device=self.device)
        logits = feats @ self.W_global_t[ids_t].T
        id_to_local = {sid: i for i, sid in enumerate(seen_ids)}
        local_targets = torch.tensor(
            [id_to_local[int(y.item())] for y in sem_targets],
            dtype=torch.long,
            device=self.device
        )
        return F.cross_entropy(logits, local_targets)

    def _update_replay_buffer(self, t, trn_loader):
        """Collect only base/new-class samples into independent replay buffer."""
        if self.num_exemplars <= 0:
            return

        cfg = self._get_task_cfg(t)
        if cfg is None:
            return
        new_ids = set(cfg.get('new_classes') or [])
        if not new_ids:
            return

        class_to_imgs = {}
        added_candidates = 0
        for batch in trn_loader:
            images, targets, _ = self._unpack_batch(batch)
            targets = targets.to(self.device)
            decoded = self._decode_task_targets(t, targets)
            if decoded is None:
                continue
            local_targets = decoded['local_targets']
            style_count = decoded['style_ids_t'].numel()
            new_ids_t = decoded['new_ids_t']
            new_mask = decoded['new_mask']
            if not new_mask.any():
                continue

            new_mask_cpu = new_mask.detach().cpu()
            batch_new_local = (local_targets[new_mask] - style_count).detach().cpu().numpy().astype(np.int64)
            batch_new_sem = new_ids_t[torch.tensor(batch_new_local, device=self.device, dtype=torch.long)]
            batch_imgs = images[new_mask_cpu].detach().cpu()
            added_candidates += int(new_mask.sum().item())

            for img_t, sid_t in zip(batch_imgs, batch_new_sem.detach().cpu()):
                sid = int(sid_t.item())
                if sid not in new_ids:
                    continue
                if sid not in class_to_imgs:
                    class_to_imgs[sid] = []
                class_to_imgs[sid].append(img_t)

        # Add sampled candidates from this task into replay buffer.
        for sid, imgs in class_to_imgs.items():
            if sid not in self.replay_buffer:
                self.replay_buffer[sid] = []
            self.replay_buffer[sid].extend(imgs)

        # Keep fixed total memory, balanced by semantic class.
        self._rebalance_replay_buffer()
        print(
            f"| Replay update t={t}: candidates_from_new={added_candidates}, "
            f"buffer_total={self._replay_size()}, buffer_classes={len(self.replay_buffer)}"
        )

    def _rebalance_replay_buffer(self):
        if self.num_exemplars <= 0 or self._replay_size() <= self.num_exemplars:
            return
        classes = sorted([sid for sid, samples in self.replay_buffer.items() if len(samples) > 0])
        if len(classes) == 0:
            return

        base = self.num_exemplars // len(classes)
        rem = self.num_exemplars % len(classes)
        quotas = {sid: base + (idx < rem) for idx, sid in enumerate(classes)}

        new_buffer = {}
        for sid in classes:
            samples = self.replay_buffer[sid]
            q = min(quotas[sid], len(samples))
            if q <= 0:
                continue
            if len(samples) <= q:
                new_buffer[sid] = samples
            else:
                pick = np.random.choice(len(samples), size=q, replace=False)
                new_buffer[sid] = [samples[i] for i in pick]
        self.replay_buffer = new_buffer

    def _log_replay_buffer(self, t):
        """Print replay buffer summary once per task."""
        if self.num_exemplars <= 0:
            return
        counts = {sid: len(samples) for sid, samples in sorted(self.replay_buffer.items()) if len(samples) > 0}
        total = sum(counts.values())
        if not counts:
            print(f"| Replay summary t={t}: empty buffer (budget={self.num_exemplars})")
            return
        counts_str = ", ".join([f"{sid}:{cnt}" for sid, cnt in counts.items()])
        print(
            f"| Replay summary t={t}: total={total}/{self.num_exemplars}, "
            f"classes={len(counts)} (base/new only)"
        )
        print(f"| Replay per-class counts: {counts_str}")

    # ------------------------------------------------------------------
    # Inference (prototype-based)
    # ------------------------------------------------------------------

    def eval(self, t, val_loader, val_loader_1=None):
        """Evaluate using Simplex ETF logits (TAG) and micro-cluster prototypes.

        - TAG accuracy: for each sample, compute ETF logits for all seen tasks
          and pick the task with highest confidence.
        - Prototype accuracy: use nearest micro-cluster (for style-variant classes
          this is more reliable than ETF).
        """
        with torch.no_grad():
            eval_start = time.time()
            etf_time, proto_time, ce_time = 0.0, 0.0, 0.0
            num_batches = 0
            total_loss, total_acc_taw, total_acc_proto, total_num = 0, 0, 0, 0
            best_task_counts = torch.zeros(t + 1, dtype=torch.long, device=self.device)
            semantic_to_task = {}
            for u in range(t + 1):
                for sid in self._task_semantic_ids(u):
                    semantic_to_task[int(sid)] = u
            seen_ids = self._seen_semantic_ids(t)
            seen_ids_t = torch.tensor(seen_ids, dtype=torch.long, device=self.device)
            id_to_local = {sid: i for i, sid in enumerate(seen_ids)}
            self._style_etf_eval_stats = {
                'count': 0,
                'correct': 0,
                'margin_sum': 0.0,
                'gt_sum': 0.0,
                'wrong_sum': 0.0,
            }
            self.model.eval()

            loader = val_loader if (t % 2 == 0 or val_loader_1 is None) else val_loader_1
            for batch in loader:
                num_batches += 1
                images, targets, is_style = self._unpack_batch(batch)
                images = images.to(self.device)
                targets = targets.to(self.device)
                is_style = is_style.to(self.device)
                semantic_targets = self._targets_to_semantic(t, targets)
                decoded = self._decode_task_targets(t, targets)
                if decoded is not None:
                    style_eval_mask = decoded['style_mask'] & (decoded['style_ids_t'].numel() > 0)
                else:
                    style_eval_mask = is_style.bool()

                _, feats = self.model(images, return_features=True)  # (B, D)
                B = len(targets)

                # ETF accuracy: domain-aware max-over-domain argmax over all seen classes.
                # logits[b, k] = max_d feats[b] @ (W[c_k] + clamp_norm(delta[c_k, d], eps))
                section_start = time.time()
                logits_seen = self._semantic_eval_logits(feats, seen_ids_t, t)
                pred_idx = logits_seen.argmax(dim=1)
                preds_global = seen_ids_t[pred_idx]
                if self.time_profile and len(semantic_to_task) > 0:
                    pred_tasks = torch.tensor(
                        [semantic_to_task.get(int(sid), 0) for sid in preds_global.detach().cpu().tolist()],
                        dtype=torch.long,
                        device=self.device,
                    )
                    best_task_counts += torch.bincount(pred_tasks, minlength=t + 1)
                if self.style_etf_log and style_eval_mask.any():
                    style_sem_targets = semantic_targets[style_eval_mask]
                    style_local_targets = torch.tensor(
                        [id_to_local[int(y.item())] for y in style_sem_targets],
                        dtype=torch.long,
                        device=self.device
                    )
                    self._accumulate_style_etf_eval_stats(
                        logits_seen[style_eval_mask].detach(),
                        style_local_targets.detach()
                    )
                hits_taw = (preds_global == semantic_targets).sum().item()
                total_acc_taw += hits_taw
                etf_time += (time.time() - section_start)

                # Prototype accuracy
                section_start = time.time()
                if len(self.store.known_classes()) > 0:
                    hits_proto = self._proto_predict(feats, semantic_targets)
                    total_acc_proto += hits_proto.sum().item()
                else:
                    total_acc_proto += hits_taw
                proto_time += (time.time() - section_start)

                # CE loss for monitoring
                section_start = time.time()
                if decoded is not None:
                    new_mask = decoded['new_mask']
                    if new_mask.any() and decoded['new_ids_t'].numel() > 0:
                        new_local_targets = decoded['local_targets'][new_mask] - decoded['style_ids_t'].numel()
                        logits_t = feats[new_mask] @ self.W_global_t[decoded['new_ids_t']].T
                        loss = F.cross_entropy(logits_t, new_local_targets)
                        total_loss += loss.item() * new_mask.sum().item()
                else:
                    new_mask = ~is_style
                    if new_mask.any():
                        off_t = int(self.model.task_offset[t].item())
                        ncla_t = int(self.model.task_cls[t].item())
                        logits_t = feats[new_mask] @ self.W_global_t[off_t:off_t + ncla_t].T
                        loss = F.cross_entropy(logits_t, targets[new_mask] - off_t)
                        total_loss += loss.item() * new_mask.sum().item()
                ce_time += (time.time() - section_start)

                total_num += B

        n = max(total_num, 1)
        if self.time_profile:
            total_eval_time = time.time() - eval_start
            route_total = int(best_task_counts.sum().item())
            route_stats = []
            if route_total > 0:
                counts_cpu = best_task_counts.detach().cpu().tolist()
                for u, cnt in enumerate(counts_cpu):
                    pct = 100.0 * cnt / route_total
                    route_stats.append(f"{u}:{cnt}({pct:.1f}%)")
            print(
                f"| Eval profile t={t}: total={total_eval_time:.2f}s "
                f"etf={etf_time:.2f}s proto={proto_time:.2f}s "
                f"monitor_ce={ce_time:.2f}s batches={num_batches}"
            )
            if route_stats:
                print(f"| Eval routing t={t}: best_task_hist " + ", ".join(route_stats))
            if self.style_etf_log:
                self._log_style_etf_eval_stats(t)
        return total_loss / n, total_acc_taw / n, total_acc_proto / n

    def _semantic_eval_logits(self, feats: torch.Tensor, seen_ids_t: torch.Tensor, t: int) -> torch.Tensor:
        delta_full = self._delta_clamped_full()
        W_eff_seen = self.W_global_t[seen_ids_t].unsqueeze(1) + delta_full[seen_ids_t]
        logits_full = torch.einsum('bd,knd->bkn', feats, W_eff_seen)
        logits_seen = logits_full.max(dim=2).values

        if not self.etf_extended or not self._style_sem_to_slot:
            return logits_seen

        active_style_semantics = set()
        for u in range(t + 1):
            cfg = self._get_task_cfg(u) or {}
            for sem_id in (cfg.get('style_classes') or []):
                active_style_semantics.add(int(sem_id))

        seen_local = {int(sid.item()): i for i, sid in enumerate(seen_ids_t)}
        merge_pairs = []
        for sem_id in sorted(active_style_semantics):
            if sem_id in seen_local and sem_id in self._style_sem_to_slot:
                merge_pairs.append((seen_local[sem_id], self.n_semantic_classes + self._style_sem_to_slot[sem_id]))
        if not merge_pairs:
            return logits_seen

        aux_rows = torch.tensor([row for _, row in merge_pairs], dtype=torch.long, device=self.device)
        W_eff_aux = self.W_global_t[aux_rows].unsqueeze(1) + delta_full[aux_rows]
        aux_logits_full = torch.einsum('bd,knd->bkn', feats, W_eff_aux)
        aux_logits = aux_logits_full.max(dim=2).values
        merged_logits = logits_seen.clone()
        for aux_col, (base_col, _) in enumerate(merge_pairs):
            merged_logits[:, base_col] = torch.maximum(merged_logits[:, base_col], aux_logits[:, aux_col])
        return merged_logits

    def _proto_predict(self, feats: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Predict labels via nearest micro-cluster on GPU, return hit tensor."""
        known = sorted(self.store.known_classes())
        if not known:
            return torch.zeros_like(targets, dtype=torch.float32, device=self.device)
        class_ids = sorted(known)
        dist_cols = []
        for cid in class_ids:
            d = self.store.mahal_distance_torch(feats, cid)  # (B,)
            dist_cols.append(d)
        dists_t = torch.stack(dist_cols, dim=1)  # (B, num_known_classes)
        pred_idx = torch.argmin(dists_t, dim=1)
        class_ids_t = torch.tensor(class_ids, dtype=torch.long, device=self.device)
        pred_t = class_ids_t[pred_idx]
        return (pred_t == targets).float()

    # ------------------------------------------------------------------
    # Cluster update (called in post_train_process)
    # ------------------------------------------------------------------

    def _update_clusters(self, t, trn_loader):
        """Collect features after task t and update micro-clusters."""
        config = self._get_task_cfg(t) or {}
        new_classes = config.get('new_classes', [])
        style_classes = config.get('style_classes') or []

        self.model.eval()
        # Collect features per class
        class_feats = {}   # global_class_id -> list of np.ndarray
        with torch.no_grad():
            for batch in trn_loader:
                images, targets, is_style = self._unpack_batch(batch)
                images = images.to(self.device)
                targets = targets.to(self.device)
                _, feats = self.model(images, return_features=True)
                feats_np = feats.cpu().numpy()
                decoded = self._decode_task_targets(t, targets)
                if decoded is None:
                    targets_np = targets.detach().cpu().numpy()
                    for i in range(len(targets_np)):
                        gid = int(targets_np[i])
                        if gid not in class_feats:
                            class_feats[gid] = []
                        class_feats[gid].append(feats_np[i])
                    continue

                local_targets = decoded['local_targets']
                style_count = decoded['style_ids_t'].numel()
                style_mask = decoded['style_mask']
                new_mask = decoded['new_mask']

                if new_mask.any() and decoded['new_ids_t'].numel() > 0:
                    new_local = (local_targets[new_mask] - style_count).long()
                    new_sem = decoded['new_ids_t'][new_local].detach().cpu().numpy()
                    new_feats = feats_np[new_mask.detach().cpu().numpy()]
                    for sid, f in zip(new_sem, new_feats):
                        gid = int(sid)
                        if gid not in class_feats:
                            class_feats[gid] = []
                        class_feats[gid].append(f)

                if style_mask.any() and decoded['style_ids_t'].numel() > 0:
                    style_local = local_targets[style_mask].long()
                    style_sem = decoded['style_ids_t'][style_local].detach().cpu().numpy()
                    style_feats = feats_np[style_mask.detach().cpu().numpy()]
                    for sid, f in zip(style_sem, style_feats):
                        gid = int(sid)
                        if gid not in class_feats:
                            class_feats[gid] = []
                        class_feats[gid].append(f)

        # Update new_classes: new_classes[i] is the global semantic class ID
        for gid in new_classes:
            if gid in class_feats and len(class_feats[gid]) >= 2:
                features = np.stack(class_feats[gid])
                self.store.init_class(gid, features)

        # Update style_classes: global id = original semantic id (no offset)
        for gid in style_classes:
            if gid in class_feats and len(class_feats[gid]) >= 2:
                features = np.stack(class_feats[gid])
                self.store.update_style(gid, features)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_batch(batch):
        """Handle both (images, targets) and (images, targets, is_style) batches."""
        if len(batch) == 3:
            images, targets, is_style = batch
            if not isinstance(is_style, torch.Tensor):
                is_style = torch.tensor(is_style, dtype=torch.bool)
            else:
                is_style = is_style.bool()
        else:
            images, targets = batch
            is_style = torch.zeros(len(targets), dtype=torch.bool)
        return images, targets, is_style
