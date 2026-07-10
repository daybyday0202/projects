import torch
from torch import nn
from copy import deepcopy
from torchvision import models as torchvision_models


class LLL_Net(nn.Module):
    """Basic class for implementing networks"""

    def __init__(self, model, remove_existing_head=False):
        head_var = model.head_var
        assert type(head_var) == str
        assert not remove_existing_head or hasattr(model, head_var), \
            "Given model does not have a variable called {}".format(head_var)
        assert not remove_existing_head or type(getattr(model, head_var)) in [nn.Sequential, nn.Linear], \
            "Given model's head {} does is not an instance of nn.Sequential or nn.Linear".format(head_var)
        super(LLL_Net, self).__init__()

        self.model = model

        # 为 ResNet 系列模型注册 hook，使 backbone.model.last_feature 可访问（兼容 lwf.py 写法）
        self._install_backbone_hook()

        last_layer = getattr(self.model, head_var)

        if remove_existing_head:
            if type(last_layer) == nn.Sequential:
                self.out_size = last_layer[-1].in_features
                del last_layer[-1]
            elif type(last_layer) == nn.Linear:
                self.out_size = last_layer.in_features
                setattr(self.model, head_var, nn.Sequential())
        else:
            self.out_size = last_layer.out_features

        self.heads = nn.ModuleList()
        self.task_cls = []
        self.task_offset = []
        self._initialize_weights()

    def _install_backbone_hook(self):
        """在 backbone 模型上安装 forward hook，使 model.last_feature 可被 lwf.py 访问"""
        if isinstance(self.model, torchvision_models.ResNet):
            target = self.model.layer4[-1]
            # 将 hook handle 保存到 backbone 上，防止被 GC
            self.model._feature_hook_handle = target.register_forward_hook(
                lambda m, inp, out: setattr(self.model, 'last_feature', out)
            )
        else:
            pass

    def add_head(self, num_outputs):
        """Add a new head with the corresponding number of outputs. Also update the number of classes per task and the
        corresponding offsets
        """
        self.heads.append(nn.Linear(self.out_size, num_outputs))
        self.task_cls = torch.tensor([head.out_features for head in self.heads])
        # task_offset[i] = 前i个head的out_features之和，即head i的全局标签起始值
        # 例如 task_cls=[10,10,10,15] -> offset=[0,10,20,30]
        self.task_offset = torch.zeros(len(self.task_cls), dtype=torch.long)
        for i in range(1, len(self.task_cls)):
            self.task_offset[i] = self.task_offset[i - 1] + self.task_cls[i - 1]

    def forward(self, x, return_features=False):
        """Applies the forward pass

        Simplification to work on multi-head only -- returns all head outputs in a list
        Args:
            x (tensor): input images
            return_features (bool): return the representations before the heads
        """
        x = self.model(x)
        assert (len(self.heads) > 0), "Cannot access any head"
        y = []
        for head in self.heads:
            y.append(head(x))
        if return_features:
            return y, x
        else:
            return y

    def get_copy(self):
        """Get weights from the model"""
        return deepcopy(self.state_dict())

    def set_state_dict(self, state_dict):
        """Load weights into the model"""
        self.load_state_dict(deepcopy(state_dict))
        return

    def freeze_all(self):
        """Freeze all parameters from the model, including the heads"""
        for param in self.parameters():
            param.requires_grad = False

    def freeze_backbone(self):
        """Freeze all parameters from the main model, but not the heads"""
        for param in self.model.parameters():
            param.requires_grad = False

    def freeze_bn(self):
        """Freeze all Batch Normalization layers from the model and use them in eval() mode"""
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def _initialize_weights(self):
        """Initialize weights using different strategies"""
        pass
