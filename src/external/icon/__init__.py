# ICON (Versatile Incremental Learning) Implementation
# Source: VIL repository (ECCV 2024)
# Transplanted for DomainNet 8-task pilot experiment

from .crossed_domainnet import DomainNetCrossedDataset
from .crossed_ic import IncrementalClassifier
from .engine import train_one_epoch, evaluate

__all__ = [
    'DomainNetCrossedDataset',
    'IncrementalClassifier',
    'train_one_epoch',
    'evaluate',
]
