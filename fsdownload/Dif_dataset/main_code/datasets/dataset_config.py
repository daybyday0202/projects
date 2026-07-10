import os
from os.path import join, dirname, abspath

# 使用绝对路径，确保无论工作目录如何变化都能正确找到数据
_BASE_DATA_PATH = os.path.abspath(os.path.join(dirname(__file__), '..', '..', '..', 'data'))

dataset_config = {
    'mnist': {
        'path': join(_BASE_DATA_PATH, 'mnist'),
        'normalize': ((0.1307,), (0.3081,)),
    },
    'svhn': {
        'path': join(_BASE_DATA_PATH, 'svhn'),
        'resize': (28, 28),
        'crop': None,
        'flip': False,
        'normalize': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    },
    'domainnet': {
        'path': join(_BASE_DATA_PATH, 'domainnet_filtered'),
        'image_base_path': join(_BASE_DATA_PATH, 'domainnet_use'),
        'resize': (224, 224),
        'crop': 224,
        'flip': True,
        'normalize': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        'num_tasks': 10,
    },
}
for dset in dataset_config.keys():
    for k in ['resize', 'pad', 'crop', 'normalize', 'class_order', 'extend_channel']:
        if k not in dataset_config[dset].keys():
            dataset_config[dset][k] = None
    if 'flip' not in dataset_config[dset].keys():
        dataset_config[dset]['flip'] = False
