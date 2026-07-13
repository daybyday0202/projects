# Repository Guidelines

## Project Structure

`src/train.py` is the only training entry point. Learning approaches live in `src/approach/`, dataset loading in `src/datasets/`, and model wrappers in `src/networks/`. Keep new approaches compatible with the existing `Appr` interface.

DomainNet utilities live in `scripts/`. Raw manifests are tracked under `data/domainnet/manifests/`; local images and generated task metadata are ignored. Experiment artifacts belong under `results/runs/` and must not be committed.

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
