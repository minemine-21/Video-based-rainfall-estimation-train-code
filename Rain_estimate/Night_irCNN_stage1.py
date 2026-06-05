import os
import torch
import torch.nn as nn
from torchvision.models import resnet34, ResNet34_Weights

class irCNN(nn.Module):
    def __init__(self, pretrained=True, dropout_rate=0.6, fine_tune_strategy='fine_tune_last_block', weights_path=None):
        """
        Args:
            pretrained (bool): 是否加载ImageNet预训练权重。
            dropout_rate (float): 在回归头中使用的Dropout比率。
            fine_tune_strategy (str): 微调策略。
                - 'train_all': 训练整个模型的所有层。
                - 'fine_tune_last_block': 冻结除最后一个残差块(layer4)外的所有层，只训练layer4和新的回归头。
            weights_path (str or None): 如果提供，为用户自定义的权重文件路径（checkpoint 或 state_dict）。
                优先于 ImageNet 的 pretrained 参数；加载时使用宽松匹配（strict=False），以便兼容不同命名空间。
        """
        super(irCNN, self).__init__()
        
        # 1. 创建 ResNet34 实例（先不直接加载 ImageNet 权重，以便后续根据 weights_path 决定）
        self.resnet = resnet34(weights=None)

        # 允许用户通过 weights_path 加载自定义权重；如果未提供，再根据 pretrained 参数加载 ImageNet 权重
        if weights_path is not None:
            if os.path.exists(weights_path):
                ckpt = torch.load(weights_path, map_location='cpu')
                # 支持直接 state_dict 或包含 'state_dict' 字段的 checkpoint
                if isinstance(ckpt, dict) and 'state_dict' in ckpt:
                    state_dict = ckpt['state_dict']
                else:
                    state_dict = ckpt

                # 兼容 module. 前缀
                new_sd = {}
                for k, v in state_dict.items():
                    name = k
                    if k.startswith('module.'):
                        name = k[len('module.'):]
                    new_sd[name] = v

                # 尝试把权重加载到整个 resnet 模块，使用 strict=False 以兼容不同的键名/头部
                try:
                    self.resnet.load_state_dict(new_sd, strict=False)
                    print(f"已从 {weights_path} 加载自定义权重（resnet 部分，strict=False）")
                except Exception as e:
                    print(f"加载自定义权重时发生错误: {e}. 将继续使用随机初始化或 ImageNet 权重（如配置）。")
            else:
                print(f"指定的权重文件不存在: {weights_path}，将按照 pretrained 参数继续处理。")
        elif pretrained:
            # 如果用户没有提供自定义权重，但要求使用 ImageNet 预训练，则加载 ImageNet 权重
            weights1 = ResNet34_Weights.IMAGENET1K_V1
            self.resnet = resnet34(weights=weights1)

        # 2. 根据微调策略冻结网络层
        if fine_tune_strategy == 'fine_tune_last_block':
            print("微调策略: 冻结除 layer4 外的所有卷积层。")
            # 首先冻结所有参数
            for param in self.resnet.parameters():
                param.requires_grad = False
            
            # 然后只解冻最后一个残差块 (layer4) 的参数
            for param in self.resnet.layer4.parameters():
                param.requires_grad = True
        
        elif fine_tune_strategy == 'train_all':
            print("微调策略: 训练所有层。")
            pass
        
        else:
            raise ValueError("未知的 fine_tune_strategy，请选择 'train_all' 或 'fine_tune_last_block'")

        # 3. 替换原始的分类头为一个新的回归头
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=num_ftrs, out_features=1)
        )

    def forward(self, x):
        """
        前向传播
        """
        return self.resnet(x)
