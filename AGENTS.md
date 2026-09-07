# Repository Guidelines

## Project Structure

`src/train.py` is the only training entry point. Learning approaches live in `src/approach/`, dataset loading in `src/datasets/`, and model wrappers in `src/networks/`. Keep new approaches compatible with the existing `Appr` interface.

DomainNet utilities live in `scripts/`. Raw manifests are tracked under `data/domainnet/manifests/`; local images and generated task metadata are ignored. Experiment artifacts belong under `results/runs/` and must not be committed.

## Python Environment

Before running any Python command or script in this project, activate the conda environment:

```bash
source /opt/data/data/anaconda3/bin/activate
conda activate cil_project
```

Verify with `which python` — it should print `/opt/data/data/anaconda3/envs/cil_project/bin/python`. Project dependencies (PyTorch, timm, etc.) live only in this env; the system Python will fail with import or command-not-found errors.

## Pretrained Weights

`TORCH_HOME` is set to `/data/models/torch` in the environment, so timm resolves checkpoints under `/data/models/torch/hub/checkpoints/` — not `~/.cache/torch`. The ViT-B/16 in21k checkpoint the ICON code requests (`ViT-B_16.npz`) must live there or training will block trying to reach `storage.googleapis.com`.

Install it from the offline bundle, passing the torch root explicitly:

```bash
bash domainnet-icon-server-bundle-20260906/install_model.sh /data/models/torch
```

Verify offline loading before launching a run:

```bash
python -c "from src.external.icon.models import vit_base_patch16_224_in21k as f; f(pretrained=True, num_classes=0)"
```

## ICON Experiment Gotcha

`--epochs` must be strictly greater than `--num_freeze_epochs` (default 3). `engine.py:501` unfreezes adapters only when `epoch == num_freeze_epochs`, so with `--epochs 3` that branch never runs: adapters stay frozen for every task after task 0. CAST still computes its loss and increments `cast_branch_batches`, but the gradient lands on frozen parameters, so a `--use_cast_loss` run comes out bit-identical to one without it. Check any run's log has `Unfreezing adapter` before trusting a CAST comparison.

Two more traps when reading ICON results: the CAST branch activates once `len(adapter_vec) > k` (k=2), i.e. from task 3 onward regardless of drift, so its first activation coinciding with the first drift task is a coincidence, not detection; and `final_average_accuracy` is task-weighted over a stream that is 92% `real`, so mechanism effects on drift classes are diluted roughly twelvefold. Use `group_summary` in `crossed_results.json` (per-stage accuracy by evaluation group and domain) and `scripts/analyze_icon_pilot.py` for anything about drift.

## ICON Group Metrics And Test Gate

`crossed_results.json` carries `group_records` (per-record cells keyed `class|domain|role`) and `group_summary` (per-stage `by_group` / `by_domain`); `crossed_predictions.json` stores per-sample predictions. These are collected inside `evaluate()` from the existing sequential pass, so they add no data-loader iterations and consume no RNG. Any change to the training or evaluation path must keep `bash scripts/test_icon_group_metrics.sh --full` green. Stage 3 checks out `REF_REV` (default `4036892`, the last commit before the group-metric change) into `tmp/gate-ref-worktree`, overlays every `src/external/icon/*.py` except `engine.py`, and runs `adapter_cast_ic` from the working tree (GPU 0) and from the worktree (GPU 1) in the same session; the two accuracy matrices must be bit-identical. Historical runs are not a valid reference: before `main.py` set `CUBLAS_WORKSPACE_CONFIG`, `cudnn.benchmark=False` and `torch.use_deterministic_algorithms(True)`, the memory-efficient SDPA attention backward made repeated runs of the same seed differ once adapters were unfrozen (see `docs/icon-8task-pilot-roadmap-zh.md` §5). Do not relax those settings; runs produced before them (including `icon-8task-pilot-20260905-171804`) are not bit-comparable to current code.

`--crossed-style-negatives {none,magnet,all_old}` (default `none`) is the style-negative unmasking flag (`docs/icon-style-negatives-plan-zh.md`). In drift tasks it unmasks old-class logits as CE negatives only for the rows whose label is a returning (style-domain) class; new-class rows keep the original `train_mask`. `none` performs no tensor operation, so it must stay bit-identical to the pre-flag engine. Any change to this path must keep `bash scripts/test_icon_style_negatives.sh --full` green (CPU unit tests, a 10-task smoke comparing `none` against the saved pre-change engine in `tmp/style-neg-baseline/engine.py`, then the group-metric gate above). Runs: `scripts/run_icon_style_negatives.sh`; result directories are named `adapter_only_neg_<mode>` and are discovered by both analyzers.

Development comparisons use `--crossed-eval-split val` (`scripts/run_icon_8task_multiseed.sh`); `test` is reserved for final numbers.

## Commands

- `.venv/bin/python -m pip install -r requirements.txt`: install dependencies.
- `bash scripts/run_smoke.sh`: run the required four-task smoke experiment, including the first style-drift task.
- `.venv/bin/python scripts/prepare_domainnet_controlled.py --overwrite`: regenerate the controlled split.
- `.venv/bin/python scripts/validate_domainnet.py`: validate metadata and image references.
- `bash scripts/run_domainnet_experiments.sh`: run the comparison batch.

## Style And Testing

Use 4-space indentation and snake_case. Preserve domain names exactly: `clipart`, `painting`, `real`, and `sketch`. Avoid new top-level training entry points; add flags or helpers to `src/train.py` instead.

For code changes, run `python -m compileall` and `bash scripts/run_smoke.sh`. Confirm `config.json`, `results.json`, `training.log`, and all four ETF/Proto PDF plots are generated.

Do not commit images, generated metadata, checkpoints, caches, virtual environments, or experiment outputs.

## Project Conventions

Follow `docs/project-conventions-zh.md`: register every non-throwaway run in `docs/experiments/registry-zh.md` when you launch it, put all scratch files under `tmp/` (ignored), name run directories `<line>-<purpose>-<YYYYMMDD>-<HHMMSS>`, and add any new document to `docs/README.md` with a status. Superseded documents are marked historical with a correction box, never deleted.
