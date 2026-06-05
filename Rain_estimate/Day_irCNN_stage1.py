import torch
import torch.nn as nn
from torchvision import models

class CompactRainEncoder(nn.Module):
    def __init__(self, out_dim=512):
        super(CompactRainEncoder, self).__init__()

        self.features = nn.Sequential(
            # Layer 1: 224 -> 112
            # Input: 3, Output: 32 (相比原版的16增加了宽度)
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(32), 
            nn.ReLU(inplace=True),
            
            # Layer 2: 112 -> 56
            # Input: 32, Output: 64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(64), 
            nn.ReLU(inplace=True),
            
            # Layer 3: 56 -> 28
            # Input: 64, Output: 128
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(128), 
            nn.ReLU(inplace=True),
            
            # Layer 4: 28 -> 14
            # Input: 128, Output: 256
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(256), 
            nn.ReLU(inplace=True),
            
            # Layer 5: 14 -> 7
            # Input: 256, Output: out_dim (通常为 512)
            nn.Conv2d(256, out_dim, kernel_size=3, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(out_dim), 
            nn.ReLU(inplace=True),
        )
        
        # Global Average Pooling: [B, 512, 7, 7] -> [B, 512, 1, 1]
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        return x.flatten(1)

# class GatedFusion(nn.Module):
#     def __init__(self, dim_rgb, dim_rain, out_dim=512):
#         """
#         参数:
#             dim_rgb: RGB分支的输入维度 (例如 ResNet34 为 512)
#             dim_rain: 雨痕分支的输入维度 (例如 128)
#             out_dim: 融合后的输出维度
#         """
#         super(GatedFusion, self).__init__()
        
#         # 1. 特征对齐层：将两个不同维度的特征映射到相同的维度
#         self.fc_rgb = nn.Sequential(
#             nn.Linear(dim_rgb, out_dim),
#             nn.BatchNorm1d(out_dim),
#             nn.ReLU(inplace=True)
#         )
        
#         self.fc_rain = nn.Sequential(
#             nn.Linear(dim_rain, out_dim),
#             nn.BatchNorm1d(out_dim),
#             nn.ReLU(inplace=True)
#         )
        
#         # 2. 门控生成网络 (Gate Generator)
#         # 输入是两个特征的拼接，输出是一个 0-1 之间的权重向量
#         self.gate_net = nn.Sequential(
#             nn.Linear(out_dim * 2, out_dim),
#             nn.ReLU(inplace=True),
#             nn.Linear(out_dim, out_dim),
#             nn.Sigmoid()  # 关键：Sigmoid 将输出限制在 [0, 1] 之间
#         )

#     def forward(self, x_rgb, x_rain):
#         # 1. 对齐维度
#         feat_rgb = self.fc_rgb(x_rgb)    # [B, out_dim]
#         feat_rain = self.fc_rain(x_rain) # [B, out_dim]
        
#         # 2. 拼接特征以计算门控权重
#         combined = torch.cat([feat_rgb, feat_rain], dim=1) # [B, out_dim * 2]
        
#         # 3. 计算 Gate (注意力权重)
#         z = self.gate_net(combined) # [B, out_dim]，值在 0~1 之间
        
#         # 4. 加权融合
#         # 如果 z 接近 1，网络更关注 RGB 特征
#         # 如果 z 接近 0，网络更关注 雨痕 特征
#         # 这种结构允许网络对不同样本动态调整关注点
#         out = z * feat_rgb + (1 - z) * feat_rain
        
#         return out

class OptimizedDualNet(nn.Module):
    def __init__(self, rain_dim=512, dropout_rate=0.5):
        super(OptimizedDualNet, self).__init__()
        
        # --- 1. RGB 分支 ---
        # ResNet34
        rgb_backbone = models.resnet34(pretrained=True)
        self.rgb_encoder = nn.Sequential(*list(rgb_backbone.children())[:-1])
   
        # ResNet50
        # rgb_backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # self.rgb_encoder = nn.Sequential(*list(rgb_backbone.children())[:-1])

        self.rgb_feature_dim = rgb_backbone.fc.in_features  
        
        # --- 2. 雨痕 分支 ---
        self.rain_encoder = CompactRainEncoder(out_dim=rain_dim)

        # --- 3. 融合层 ---
        self.fusion_dim = self.rgb_feature_dim + rain_dim  # 原始拼接方案保留作参考
        # self.fusion_dim = 512
        # self.fusion_layer = GatedFusion(
        #     dim_rgb=self.rgb_feature_dim, 
        #     dim_rain=rain_dim, 
        #     out_dim=self.fusion_dim
        # )
        
        # --- 3. 回归头 ---
        total_dim = self.fusion_dim
        self.total_feature_dim = total_dim
        
        self.regressor = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=total_dim, out_features=1)
        )

    def forward(self, rgb_img, rain_binary_img):
        # 提取特征
        feat_rgb = self.rgb_encoder(rgb_img).flatten(1)          # [B, 512]
        feat_rain = self.rain_encoder(rain_binary_img)           # [B, rain_dim]
        
        # 特征融合
        feat_fused_spatial = torch.cat((feat_rgb, feat_rain), dim=1)  
        #feat_fused_spatial = self.fusion_layer(feat_rgb, feat_rain)  # [B, total_dim]
        
        # 预测
        return self.regressor(feat_fused_spatial)

