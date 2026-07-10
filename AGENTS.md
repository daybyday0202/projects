# Repository Guidelines

## Project Structure & Module Organization

This repository stores DomainNet-style image assets and continual-learning experiment code. The top-level `clipart/`, `painting/`, `real/`, and `sketch/` directories contain class-organized `.jpg` assets, with matching split manifests such as `clipart_train.txt` and `real_test.txt`. Keep those manifests aligned with the image folders. Large source archives (`*.zip`) are kept at the root for dataset recovery.

Experiment code lives under `fsdownload/`. Use `fsdownload/main_code/` for the current Python training pipeline: `approach/` contains learning methods, `datasets/` contains loaders and dataset configuration, `networks/` contains model wrappers, and `main.py` is the main entry point. Dataset preparation and validation utilities live in `fsdownload/scripts/` and `fsdownload/Dif_dataset/scripts/`.

## Build, Test, and Development Commands

- `python3 -m pip install -r fsdownload/Dif_dataset/requirements.txt`: install the PyTorch, torchvision, NumPy, matplotlib, and TensorBoard dependencies.
- `python3 fsdownload/main_code/main.py --datasets mnist --num-tasks 5 --network resnet32 --seed 12342 --nepochs 10 --batch-size 128 --approach lwf`: run a small continual-learning experiment.
- `bash fsdownload/run_domainnet_experiments.sh`: run the DomainNet experiment batch. Update the hard-coded `DOMAINNET_META` and `DOMAINNET_IMAGES` paths before using it.
- `python3 fsdownload/scripts/check_domainnet_subset.py --help`: inspect validation options for prepared subsets.

## Coding Style & Naming Conventions

Python code uses 4-space indentation and snake_case for functions, variables, and modules. Add new learning approaches as lowercase modules in `fsdownload/main_code/approach/`, exposing the same `Appr` interface used by existing methods like `finetuning.py`, `ewc.py`, and `lwf.py`. Preserve dataset domain names exactly: `clipart`, `painting`, `real`, and `sketch`.

## Testing Guidelines

There is no formal test suite yet. Validate dataset changes with the checker scripts before running training. For code changes, run at least one short experiment with low `--nepochs` and verify that `heat_map_show.pdf` and `fog.pdf` are produced without errors.

## Commit & Pull Request Guidelines

Git history is not available in this checkout, so use clear, imperative commit messages such as `Add DomainNet subset validation` or `Fix LwF exemplar loading`. Pull requests should summarize the experiment or data change, list commands run, note any modified dataset paths, and include screenshots or PDFs when visualization output changes.

## Data & Configuration Tips

Avoid renaming class folders or manifest paths casually; many scripts parse labels from paths like `clipart/class_name/image.jpg`. Do not commit generated checkpoints, temporary outputs, or duplicated extracted datasets unless they are required for reproduction.
