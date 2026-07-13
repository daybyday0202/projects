import os
import sys
import torch
import random
import numpy as np


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True


class TeeLogger:
    """同时输出到终端和文件的日志工具"""

    def __init__(self, filepath):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        self.file = open(filepath, 'a', encoding='utf-8')
        self._orig_stdout = sys.stdout  # 保存原始 stdout，防止替换后的 print 触发无限递归

    def write(self, message):
        if message.strip():
            self._orig_stdout.write(message + '\n')
            self._orig_stdout.flush()
            self.file.write(message + '\n')
            self.file.flush()

    def flush(self):
        self._orig_stdout.flush()
        self.file.flush()


def setup_logger(output_dir, log_filename='training.log'):
    """设置日志系统，同时输出到终端和文件"""
    log_path = os.path.join(output_dir, log_filename)
    logger = TeeLogger(log_path)
    sys.stdout = logger
    sys.stderr = logger
    return logger
