import torch
import torch.nn as nn
from torchvision import models


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1, act=True):
        super(ConvBNAct, self).__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch)
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduction=8):
        super(SqueezeExcite, self).__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class RainMBConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=2):
        super(RainMBConv, self).__init__()
        hidden = in_ch * expand_ratio
        self.use_residual = (stride == 1 and in_ch == out_ch)

        self.expand = ConvBNAct(in_ch, hidden, kernel_size=1, stride=1, act=True) if expand_ratio > 1 else nn.Identity()
        self.depthwise = ConvBNAct(hidden, hidden, kernel_size=3, stride=stride, groups=hidden, act=True)
        self.se = SqueezeExcite(hidden, reduction=8)
        self.project = ConvBNAct(hidden, out_ch, kernel_size=1, stride=1, act=False)

    def forward(self, x):
        out = self.expand(x)
        out = self.depthwise(out)
        out = self.se(out)
        out = self.project(out)
        if self.use_residual:
            out = out + x
        return out


class CompactRainEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super(CompactRainEncoder, self).__init__()

        self.features = nn.Sequential(
            # 单通道输入，针对雨痕几何纹理使用轻量 MBConv + SE
            ConvBNAct(1, 24, kernel_size=3, stride=2),         # 224 -> 112
            RainMBConv(24, 32, stride=1, expand_ratio=2),
            RainMBConv(32, 48, stride=2, expand_ratio=2),      # 112 -> 56
            RainMBConv(48, 96, stride=2, expand_ratio=2),      # 56 -> 28
            RainMBConv(96, 160, stride=2, expand_ratio=2),     # 28 -> 14
            RainMBConv(160, out_dim, stride=2, expand_ratio=2),# 14 -> 7
            RainMBConv(out_dim, out_dim, stride=1, expand_ratio=3),
            nn.SiLU(inplace=True),
        )
        
        # Global Average Pooling: [B, out_dim, 7, 7] -> [B, out_dim, 1, 1]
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
    def __init__(self, rain_dim=256, dropout_rate=0.5):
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

