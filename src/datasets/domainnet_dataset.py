import os
import json
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class DomainNetDataset(Dataset):
    """DomainNet 跨域数据集类 - 支持域标签和Task划分"""

    def __init__(self, data, transform, class_indices=None, image_base_path=None):
        """
        初始化 DomainNet 数据集

        Args:
            data: 包含 'x' (图像路径), 'y' (标签), 'd' (域) 的字典
            transform: 图像变换
            class_indices: 类别索引
            image_base_path: 图像基础路径（domainnet根目录）
        """
        self.labels = data['y']
        self.images = data['x']
        self.domains = data.get('d', ['real'] * len(data['y']))
        self.transform = transform
        self.class_indices = class_indices
        self.image_base_path = image_base_path

    def __len__(self):
        """返回数据集样本数"""
        return len(self.images)

    def __getitem__(self, index):
        """获取一个样本"""
        img_path = self.images[index]
        domain = self.domains[index]
        full_path = os.path.join(self.image_base_path, img_path)
        x = Image.open(full_path).convert('RGB')
        x = self.transform(x)
        y = self.labels[index]
        return x, y


def get_domainnet_task_split(path, num_tasks=10, validation=0.1):
    """
    读取DomainNet数据并按照Task配置进行划分

    Args:
        path: directory containing controlled DomainNet metadata
        num_tasks: 任务数量（默认10）
        validation: 验证集比例

    Returns:
        data: 包含每个Task数据的字典
        taskcla: 任务类别列表 [(task_id, num_classes), ...]
        class_order: 类别顺序（固定顺序）
    """
    data = {}
    taskcla = []

    # 读取Task配置
    with open(os.path.join(path, 'task_config.json'), 'r') as f:
        task_config = json.load(f)

    # 读取类别映射
    with open(os.path.join(path, 'class_mapping.json'), 'r') as f:
        class_mapping = json.load(f)
        id_to_class = {v: k for k, v in class_mapping.items()}

    # 读取数据文件
    def read_data_file(filepath):
        """读取txt文件并返回数据列表"""
        samples = []
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 3:
                        img_path = parts[0]
                        class_id = int(parts[1])
                        domain = parts[2]
                        samples.append({
                            'path': img_path,
                            'class_id': class_id,
                            'domain': domain
                        })
        return samples

    train_samples = read_data_file(os.path.join(path, 'train.txt'))
    val_samples = read_data_file(os.path.join(path, 'val.txt'))
    test_samples = read_data_file(os.path.join(path, 'test.txt'))

    for task_id in range(num_tasks):
        config = task_config[str(task_id)]
        new_classes = config['new_classes']
        style_classes = config['style_classes']
        style_domain = config['style_domain']

        task_classes = new_classes.copy()
        if style_classes:
            task_classes.extend(style_classes)

        # 计算类别数
        ncla = len(task_classes)  # 例如 Task3: 10个新类 + 5个风格类 = 15
        num_style = len(style_classes) if style_classes else 0

        # 标签重映射：
        #   style_classes  (来自旧Task的类) → 映射到 0 .. num_style-1
        #   new_classes    (当前Task的新类)  → 映射到 num_style .. ncla-1
        def remap_labels(data_list):
            result = []
            for s in data_list:
                new_s = s.copy()
                cid = s['class_id']
                if style_classes and cid in style_classes:
                    # style class: 按class_id顺序排列映射到 0,1,2,3,4,...
                    new_s['class_id'] = style_classes.index(cid)
                elif cid in new_classes:
                    # new class: 相对于new_classes[0]偏移，加上style offset
                    new_s['class_id'] = (cid - new_classes[0]) + num_style
                result.append(new_s)
            return result

        trn_data = filter_samples(train_samples, task_classes, new_classes, style_classes, style_domain)
        val_data = filter_samples(val_samples, task_classes, new_classes, style_classes, style_domain)
        tst_data = filter_samples(test_samples, task_classes, new_classes, style_classes, style_domain)

        trn_data = remap_labels(trn_data)
        val_data = remap_labels(val_data)
        tst_data = remap_labels(tst_data)

        data[task_id] = {
            'name': f'task-{task_id}',
            'trn': {
                'x': [s['path'] for s in trn_data],
                'y': [s['class_id'] for s in trn_data],
                'd': [s['domain'] for s in trn_data]
            },
            'val': {
                'x': [s['path'] for s in val_data],
                'y': [s['class_id'] for s in val_data],
                'd': [s['domain'] for s in val_data]
            },
            'tst': {
                'x': [s['path'] for s in tst_data],
                'y': [s['class_id'] for s in tst_data],
                'd': [s['domain'] for s in tst_data]
            },
            'ncla': ncla
        }

        taskcla.append((task_id, ncla))

    data['ncla'] = sum([tc[1] for tc in taskcla])
    return data, taskcla


def filter_samples(samples, task_classes, new_classes, style_classes, style_domain):
    """筛选属于当前Task的样本"""
    filtered = []
    for sample in samples:
        cid = sample['class_id']
        domain = sample['domain']
        # 新类：来自real域
        if cid in new_classes:
            if domain == 'real':
                filtered.append(sample)
        # 旧类风格：来自对应域
        elif style_classes and cid in style_classes:
            if style_domain and domain == style_domain:
                filtered.append(sample)
    return filtered


def get_domainnet_data(path, num_tasks=10, validation=0.1, image_base_path=None):
    """
    获取DomainNet数据，按Task划分
    """
    if image_base_path is None:
        image_base_path = path
    path = os.path.abspath(path)
    image_base_path = os.path.abspath(image_base_path)
    data, taskcla = get_domainnet_task_split(path, num_tasks, validation)
    class_order = list(range(100))
    return data, taskcla, class_order
