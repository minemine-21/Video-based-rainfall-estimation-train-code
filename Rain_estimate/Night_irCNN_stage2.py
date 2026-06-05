import torch
import torch.nn as nn
from torchvision import models

class irCNN(nn.Module):
    """
    一个基于 ResNet 的模型，用于处理堆叠的图像帧。
    该模型实现了“后期融合”（Late Fusion）策略。
    """
    def __init__(self, fine_tune_strategy='train_all', stack_window=15):
        """
        初始化模型。
        Args:
            fine_tune_strategy (str): 权重更新策略。
            stack_window (int): 输入的图像帧数。
        """
        super(irCNN, self).__init__()
        
        if stack_window <= 0:
            raise ValueError("stack_window 必须是正整数。")
        self.stack_window = stack_window
        
        # 1. 加载预训练的 ResNet-34 模型
        self.resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        
        # 2. 替换最终的回归头
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features=num_ftrs, out_features=1)
        )

        # 3. temporal attention
        self.temporal_attn = nn.Linear(num_ftrs, 1, bias=False)

        # 4. 根据策略设置参数是否可训练
        if fine_tune_strategy == 'fine_tune_last_block':
            print("策略: 微调最后一个残差块和回归头。")
            for param in self.resnet.parameters():
                param.requires_grad = False
            for param in self.resnet.layer4.parameters():
                param.requires_grad = True
            for param in self.resnet.fc.parameters():
                param.requires_grad = True
            for param in self.temporal_attn.parameters():
                param.requires_grad = True
        else: # 'train_all'
            print("不冻结参数")

    def extract_features(self, x):
        """
        一个辅助函数，用于手动执行 ResNet 的特征提取过程。
        这可以确保层级名称不被改变。
        """
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)

        x = self.resnet.avgpool(x)
        return x

    def forward(self, x):
        """
        定义模型的前向传播逻辑。
        Args:
            x (Tensor): 输入张量，形状为 [B, T*C, H, W]。
        Returns:
            Tensor: 模型的输出，形状为 [B, 1]。
        """
        batch_size = x.shape[0]
        C_per_frame = 3

        # 1. 解构输入
        x = x.view(batch_size * self.stack_window, C_per_frame, x.shape[2], x.shape[3])
        
        # 2. 独立特征提取
        # 调用我们定义的辅助函数来处理每一帧
        features = self.extract_features(x)
        
        # 展平特征向量
        features = features.view(features.size(0), -1)
        
        # 3. 融合特征
        features = features.view(batch_size, self.stack_window, -1)
        attn_scores = self.temporal_attn(features)       
        attn_weights = torch.softmax(attn_scores, dim=1)  
        fused_features = torch.sum(features * attn_weights, dim=1)  
        
        # 4. 最终预测
        # 直接调用 resnet 的 fc 层
        output = self.resnet.fc(fused_features)
        
        return output