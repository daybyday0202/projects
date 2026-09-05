# ICON (Versatile Incremental Learning) Implementation

**Source**: VIL official repository  
**Paper**: "Make Prompt-based Black-Box Tuning Colorful: Boosting Model Generalization from Three Orthogonal Perspectives" (ECCV 2024)  
**Original Authors**: VIL team  
**License**: See LICENSE file in original repository  

## Files

- `crossed_domainnet.py`: DomainNet dataset loader for crossed domain scenarios
- `crossed_ic.py`: Incremental Classifier (IC) implementation
- `engine.py`: Training and evaluation engine with CAST loss
- `models.py`: Model wrapper for ViT with adapters
- `prompt.py`: Prompt and adapter modules
- `vision_transformer.py`: Vision Transformer backbone
- `utils.py`: Utility functions
- `requirements-icon.txt`: Dependencies

## Modifications

1. **DomainNet Integration**: Adapted `crossed_domainnet.py` to load DomainNet manifests from `data/domainnet/manifests/`
2. **8-Task Support**: Extended task configuration to support 8 tasks with sparse style recurrence
3. **Incremental Classifier**: Implemented class-wise node expansion as described in ICON paper

## Usage

Run from project root:

```bash
python -m src.external.icon.crossed_domainnet \
    --data_root data/domainnet \
    --num_tasks 8 \
    --epochs 3 \
    --batch_size 32 \
    --use_cast_loss True \
    --use_incremental_classifier True \
    --seed 20260905
```

Or use the pilot experiment script:

```bash
bash scripts/run_icon_8task_pilot.sh
```

## Citation

If you use this code, please cite the original VIL paper:

```bibtex
@inproceedings{vil2024,
  title={Make Prompt-based Black-Box Tuning Colorful: Boosting Model Generalization from Three Orthogonal Perspectives},
  author={VIL Team},
  booktitle={ECCV},
  year={2024}
}
```

## Status

- ✅ 5-task smoke test passed (2026-08-27)
- ✅ Class-wise IC mechanism validated (2026-08-27)
- 🔄 8-task pilot experiment pending (2026-09-05)
