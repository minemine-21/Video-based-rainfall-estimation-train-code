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

# ==========================================
# 1. 雨痕流编码器 (保持单帧版本设计)
# ==========================================
class CompactRainEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super(CompactRainEncoder, self).__init__()

        self.features = nn.Sequential(
            # 单通道输入，针对雨痕几何纹理使用轻量 MBConv + SE
            ConvBNAct(1, 24, kernel_size=3, stride=2),          # 224 -> 112
            RainMBConv(24, 32, stride=1, expand_ratio=2),
            RainMBConv(32, 48, stride=2, expand_ratio=2),       # 112 -> 56
            RainMBConv(48, 96, stride=2, expand_ratio=2),       # 56 -> 28
            RainMBConv(96, 160, stride=2, expand_ratio=2),      # 28 -> 14
            RainMBConv(160, out_dim, stride=2, expand_ratio=2), # 14 -> 7
            RainMBConv(out_dim, out_dim, stride=1, expand_ratio=3),
            nn.SiLU(inplace=True),
        )

        # Global Average Pooling: [B, out_dim, 7, 7] -> [B, out_dim, 1, 1]
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        return x.flatten(1)

class GatedFusion(nn.Module):
    def __init__(self, dim_rgb, dim_rain, out_dim=512):
        """
        参数:
            dim_rgb: RGB分支的输入维度 (例如 ResNet34 为 512)
            dim_rain: 雨痕分支的输入维度 (例如 128)
            out_dim: 融合后的输出维度
        """
        super(GatedFusion, self).__init__()
        
        # 1. 特征对齐层：将两个不同维度的特征映射到相同的维度
        self.fc_rgb = nn.Sequential(
            nn.Linear(dim_rgb, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True)
        )
        
        self.fc_rain = nn.Sequential(
            nn.Linear(dim_rain, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True)
        )
        
        # 2. 门控生成网络 (Gate Generator)
        # 输入是两个特征的拼接，输出是一个 0-1 之间的权重向量
        self.gate_net = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
            nn.Sigmoid()  # 关键：Sigmoid 将输出限制在 [0, 1] 之间
        )

    def forward(self, x_rgb, x_rain):
        # 1. 对齐维度
        feat_rgb = self.fc_rgb(x_rgb)    # [B, out_dim]
        feat_rain = self.fc_rain(x_rain) # [B, out_dim]
        
        # 2. 拼接特征以计算门控权重
        combined = torch.cat([feat_rgb, feat_rain], dim=1) # [B, out_dim * 2]
        
        # 3. 计算 Gate (注意力权重)
        z = self.gate_net(combined) # [B, out_dim]，值在 0~1 之间
        
        # 4. 加权融合
        # 如果 z 接近 1，网络更关注 RGB 特征
        # 如果 z 接近 0，网络更关注 雨痕 特征
        # 这种结构允许网络对不同样本动态调整关注点
        out = z * feat_rgb + (1 - z) * feat_rain
        
        return out

# ==========================================
# 2. 多帧双流融合网络
# ==========================================
class DualMultiFrameNet(nn.Module):
    def __init__(self, fine_tune_strategy='train_all', stack_window=15, rain_dim=256, dropout_rate=0.5, fusion_dim=512):
        super(DualMultiFrameNet, self).__init__()
        
        if stack_window <= 0:
            raise ValueError("stack_window 必须是正整数。")
        self.stack_window = stack_window
        self.rgb_channels_per_frame = 3
        self.rain_channels_per_frame = 1
        
        # --- A. RGB 分支 (ResNet50 Backbone) ---
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        #resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # 去掉全连接层，保留特征提取部分 (Output: 2048 channels)
        self.rgb_encoder = nn.Sequential(*list(resnet.children())[:-1])
        rgb_dim = resnet.fc.in_features  # ResNet50 输出 2048 维
        self.rgb_feature_dim = rgb_dim
        
        # --- B. 雨痕 分支 (Compact Encoder) ---
        # 这个分支通常不冻结，因为它需要从头学习
        self.rain_encoder = CompactRainEncoder(out_dim=rain_dim)
        
        # --- C. 融合层 (Gated Fusion) ---
        fusion_dim = rgb_dim + rain_dim  # 原始拼接方案保留作参考
        # self.fusion_layer = GatedFusion(dim_rgb=rgb_dim, dim_rain=rain_dim, out_dim=fusion_dim)
        self.fusion_dim = fusion_dim
        
        # --- D. 时间注意力机制 (Temporal Attention) ---
        self.temporal_attn = nn.Linear(self.fusion_dim, 1, bias=False)
        
        # --- E. 最终回归头 ---
        self.regressor = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=self.fusion_dim, out_features=1)
        )

        # --- F. 权重冻结策略 ---
        self._apply_fine_tune_strategy(fine_tune_strategy)

    def _apply_fine_tune_strategy(self, strategy):
        """
        应用微调策略。
        注意：我们通常总是训练 rain_encoder、temporal_attn 和 regressor。
        策略主要影响 rgb_encoder (ResNet)。
        """
        if strategy == 'fine_tune_last_block':
            print("策略: 冻结 ResNet 前层，仅微调 layer4，全参数训练 rain_encoder 和 head。")
            
            # 1. 冻结 RGB Encoder 的所有参数
            for param in self.rgb_encoder.parameters():
                param.requires_grad = False
            
            # 2. 解冻 ResNet 的 Layer4 (在 rgb_encoder 中，layer4 是索引为 7 的子模块)
            # ResNet children: [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool]
            # 对应的索引:       0      1    2     3        4       5       6       7       8
            # for param in self.rgb_encoder[6].parameters(): # layer4
            #     param.requires_grad = True
            for param in self.rgb_encoder[7].parameters(): # layer4
                param.requires_grad = True
                
        elif strategy == 'train_all':
            for param in self.parameters():
                param.requires_grad = True
        else:
            print("警告: 未知策略，默认所有参数参与训练。")

    def apply_fine_tune_strategy(self, strategy: str):
        """对已初始化模型重新应用微调策略，便于在加载权重后切换冻结/解冻配置。"""
        self._apply_fine_tune_strategy(strategy)

    def forward(self, rgb_stack, rain_stack):
        """
        Args:
            rgb_stack: [B, T*3, H, W]  (堆叠的 RGB 帧)
            rain_stack: [B, T*1, H, W] (堆叠的 雨痕 帧)
        Returns:
            Output: [B, 1]
        """
        batch_size = rgb_stack.shape[0]
        H, W = rgb_stack.shape[2], rgb_stack.shape[3]
        
        # ==========================================
        # 1. 维度重塑: [B, T*C, H, W] -> [B*T, C, H, W]
        # ==========================================
        # 这样我们可以利用 2D CNN 并行处理所有帧
        rgb_input = rgb_stack.view(batch_size * self.stack_window, self.rgb_channels_per_frame, H, W)
        rain_input = rain_stack.view(batch_size * self.stack_window, self.rain_channels_per_frame, H, W)
        
        # ==========================================
        # 2. 独立特征提取 (Spatial Feature Extraction)
        # ==========================================
        # RGB Stream -> [B*T, 512, 1, 1] -> flatten -> [B*T, 512]
        feat_rgb = self.rgb_encoder(rgb_input).flatten(1)
        
        # Rain Stream -> [B*T, rain_dim]
        feat_rain = self.rain_encoder(rain_input)
        
        # ==========================================
        # 3. 模态融合 (Modal Fusion)
        # ==========================================
        # 在时间维度展开前，先将 RGB 和 Rain 特征拼起来
        feat_fused_spatial = torch.cat((feat_rgb, feat_rain), dim=1)  # 原始拼接逻辑保留
        #feat_fused_spatial = self.fusion_layer(feat_rgb, feat_rain)
        
        # ==========================================
        # 4. 时间维度重整
        # ==========================================
        # [B*T, fusion_dim] -> [B, T, fusion_dim]
        feat_sequence = feat_fused_spatial.view(batch_size, self.stack_window, -1)
        
        # ==========================================
        # 5. 时间注意力融合 (Temporal Attention)
        # ==========================================
        # 计算每帧的得分: [B, T, fusion_dim] -> [B, T, 1]
        attn_scores = self.temporal_attn(feat_sequence)
        
        # Softmax 归一化权重: [B, T, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)
        
        # 加权求和: sum([B, T, fusion_dim] * [B, T, 1]) -> [B, fusion_dim]
        # 这里 dim=1 是时间维度
        feat_final = torch.sum(feat_sequence * attn_weights, dim=1)
        
        # ==========================================
        # 6. 最终回归 (Regression)
        # ==========================================
        # [B, fusion_dim] -> [B, 1]
        output = self.regressor(feat_final)
        
        return output

