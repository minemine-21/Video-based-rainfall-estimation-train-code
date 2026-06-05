# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class ChannelAttention3D(nn.Module):
#     def __init__(self, in_planes, ratio=16):
#         super(ChannelAttention3D, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool3d(1)
#         self.max_pool = nn.AdaptiveMaxPool3d(1)
           
#         self.fc = nn.Sequential(nn.Conv3d(in_planes, in_planes // ratio, 1, bias=False),
#                                nn.ReLU(),
#                                nn.Conv3d(in_planes // ratio, in_planes, 1, bias=False))
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         avg_out = self.fc(self.avg_pool(x))
#         max_out = self.fc(self.max_pool(x))
#         out = avg_out + max_out
#         return self.sigmoid(out)

# class SpatialAttention3D(nn.Module):
#     def __init__(self, kernel_size=7):
#         super(SpatialAttention3D, self).__init__()
#         assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
#         padding = 3 if kernel_size == 7 else 1
#         self.conv1 = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)
#         x = torch.cat([avg_out, max_out], dim=1)
#         x = self.conv1(x)
#         return self.sigmoid(x)

# class CBAM3D(nn.Module):
#     """ 3D Convolutional Block Attention Module """
#     def __init__(self, in_planes, ratio=16, kernel_size=7):
#         super(CBAM3D, self).__init__()
#         self.ca = ChannelAttention3D(in_planes, ratio)
#         self.sa = SpatialAttention3D(kernel_size)

#     def forward(self, x):
#         out = x * self.ca(x)
#         result = out * self.sa(out)
#         return result

# class DilatedResBlock3D(nn.Module):
#     """ 带有空洞卷积和注意力的残差块，增大感受野 """
#     def __init__(self, in_channels, out_channels, stride=1, dilation=2):
#         super(DilatedResBlock3D, self).__init__()
        
#         # 保持时序维度不变，只在空间维度进行空洞卷积
#         padding = dilation 
        
#         self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride,
#                                padding=(1, padding, padding), dilation=(1, dilation, dilation), bias=False)
#         self.bn1 = nn.InstanceNorm3d(out_channels) # 使用IN往往比BN在去雨中效果更好
#         self.relu = nn.ReLU(inplace=True)
        
#         self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1,
#                                padding=1, bias=False) # 第二层恢复普通卷积
#         self.bn2 = nn.InstanceNorm3d(out_channels)
        
#         self.cbam = CBAM3D(out_channels) # 关键：引入注意力
        
#         self.shortcut = nn.Sequential()
#         if stride != 1 or in_channels != out_channels:
#             self.shortcut = nn.Sequential(
#                 nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
#                 nn.InstanceNorm3d(out_channels)
#             )

#     def forward(self, x):
#         out = self.relu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
        
#         # 应用注意力
#         out = self.cbam(out)
        
#         out += self.shortcut(x)
#         out = self.relu(out)
#         return out
    
# class RainExtractor(nn.Module):
#     def __init__(self, opts=None, nc_out=1, nc_ch=32): # <--- 改动1: 默认 nc_out=1
#         super(RainExtractor, self).__init__()
        
#         # 1. 初始特征提取
#         self.conv_first = nn.Conv3d(3, nc_ch, kernel_size=3, padding=1)
        
#         # 2. 编码器 (Encoder) - 保持不变
#         self.layer1 = DilatedResBlock3D(nc_ch, nc_ch*2, dilation=1)
#         self.layer2 = DilatedResBlock3D(nc_ch*2, nc_ch*4, dilation=2)
#         self.layer3 = DilatedResBlock3D(nc_ch*4, nc_ch*4, dilation=4)
        
#         # 3. 差分流处理 (Difference Stream) - 保持不变
#         self.diff_conv = nn.Sequential(
#             nn.Conv3d(3, nc_ch, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv3d(nc_ch, nc_ch, kernel_size=3, padding=1)
#         )
        
#         # 4. 融合层 - 保持不变
#         self.fusion = nn.Conv3d(nc_ch*4 + nc_ch, nc_ch*2, kernel_size=1)
        
#         # 5. 解码器 (Decoder) - 保持不变
#         self.layer4 = DilatedResBlock3D(nc_ch*2, nc_ch*2, dilation=1)
#         self.layer5 = DilatedResBlock3D(nc_ch*2, nc_ch, dilation=1)
        
#         # 6. 输出层 - 压缩时序维度 7 -> 1
#         # kernel_size=(7, 3, 3) 直接将时序维度压扁
#         # <--- 注意: 这里输入是 nc_ch (32), 输出是 nc_out (1)
#         self.conv_last = nn.Conv3d(nc_ch, nc_out, kernel_size=(3, 3, 3), padding=(0, 1, 1), bias=True)
        
#         # <--- 改动2: 定义 Sigmoid
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         # x: [B, 3, 7, H, W]
        
#         # --- 主分支 ---
#         f0 = self.conv_first(x)         
#         f1 = self.layer1(f0)            
#         f2 = self.layer2(f1)            
#         f3 = self.layer3(f2)            
        
#         # --- 差分分支 ---
#         diff = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
#         diff = torch.cat([diff, torch.zeros_like(diff[:,:,0:1])], dim=2)
#         f_diff = self.diff_conv(diff)   
        
#         # --- 融合 ---
#         f_cat = torch.cat([f3, f_diff], dim=1) 
#         f_fused = self.fusion(f_cat)           
        
#         # --- 恢复 ---
#         f4 = self.layer4(f_fused) + f1 
#         f5 = self.layer5(f4) + f0      
        
#         # --- 输出 ---
#         # [B, 32, 7, H, W] -> [B, 1, 1, H, W]
#         out = self.conv_last(f5)
        
#         # Squeeze 时序维度 [B, 1, 1, H, W] -> [B, 1, H, W]
#         out = out.squeeze(2) 
        
#         # <--- 改动3: 使用 Sigmoid 输出概率 (0~1)
#         # 配合 BCELoss 使用
#         out = self.sigmoid(out) 
        
#         return out

import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention3D(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention3D, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.fc = nn.Sequential(nn.Conv3d(in_planes, in_planes // ratio, 1, bias=False),
                               nn.ReLU(),
                               nn.Conv3d(in_planes // ratio, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention3D(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention3D, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM3D(nn.Module):
    """ 3D Convolutional Block Attention Module """
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM3D, self).__init__()
        self.ca = ChannelAttention3D(in_planes, ratio)
        self.sa = SpatialAttention3D(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        result = out * self.sa(out)
        return result

class DilatedResBlock3D(nn.Module):
    """ 带有空洞卷积和注意力的残差块 """
    def __init__(self, in_channels, out_channels, stride=1, dilation=2):
        super(DilatedResBlock3D, self).__init__()
        
        padding = dilation
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride,
                               padding=(1, padding, padding), dilation=(1, dilation, dilation), bias=False)
        self.bn1 = nn.InstanceNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.InstanceNorm3d(out_channels)
        
        self.cbam = CBAM3D(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        out += self.shortcut(x)
        out = self.relu(out)
        return out

# --- 修改后的主模型 ---
class RainExtractor(nn.Module):
    def __init__(self, opts=None, nc_out=1, nc_ch=32):
        super(RainExtractor, self).__init__()
        
        # 1. 初始特征提取
        self.conv_first = nn.Conv3d(3, nc_ch, kernel_size=3, padding=1)
        
        # 2. 编码器 (Encoder)
        self.layer1 = DilatedResBlock3D(nc_ch, nc_ch*2, dilation=1)
        self.layer2 = DilatedResBlock3D(nc_ch*2, nc_ch*4, dilation=2)
        self.layer3 = DilatedResBlock3D(nc_ch*4, nc_ch*4, dilation=4)
        
        # 3. 过渡层
        self.fusion = nn.Conv3d(nc_ch*4, nc_ch*2, kernel_size=1)
        
        # 4. 解码器 (Decoder)
        self.layer4 = DilatedResBlock3D(nc_ch*2, nc_ch*2, dilation=1)
        self.layer5 = DilatedResBlock3D(nc_ch*2, nc_ch, dilation=1)
        
        # 5. 输出层
        self.conv_last = nn.Conv3d(nc_ch, nc_out, kernel_size=(3, 3, 3), padding=(0, 1, 1), bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, 3, 3, H, W]
        
        # --- 主分支 ---
        f0 = self.conv_first(x)         # [B, 32, 3, H, W]
        
        f1 = self.layer1(f0)            # [B, 64, 3, H, W]
        f2 = self.layer2(f1)            # [B, 128, 3, H, W]
        f3 = self.layer3(f2)            # [B, 128, 3, H, W]
        
        # --- 降维 ---
        # f3 [B, 128, 3, H, W] -> f_fused [B, 64, 3, H, W]
        f4 = self.fusion(f3) 
        
        # --- 恢复 ---
        # f4 需要与 f1 (64通道) 尺寸匹配
        f5 = self.layer4(f4) + f1  # [B, 64, 3, H, W]
        f6 = self.layer5(f5) + f0       # [B, 32, 3, H, W]
        
        # --- 输出 ---
        out = self.conv_last(f6)        # [B, 1, 1, H, W] (取决于kernel depth和padding)
                
        if out.shape[2] > 1:
            out = F.adaptive_avg_pool3d(out, (1, None, None))
            
        out = out.squeeze(2)            # [B, 1, H, W]
        out = self.sigmoid(out)
        
        return out