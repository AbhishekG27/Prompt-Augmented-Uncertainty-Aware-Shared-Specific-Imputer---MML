import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class AttentionModule(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_channels, reduction=16):
        super(AttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # Channel attention
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        attention = self.sigmoid(out).view(b, c, 1, 1)
        
        return x * attention.expand_as(x)


class SpatialAttentionModule(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        attention = self.sigmoid(out)
        
        return x * attention


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial)"""
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = AttentionModule(in_channels, reduction)
        self.spatial_attention = SpatialAttentionModule(kernel_size)
        
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ResNetAttention(nn.Module):
    """ResNet with Attention for AU Detection"""
    def __init__(self, num_aus=12, pretrained=True):
        super(ResNetAttention, self).__init__()
        
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Remove the last fully connected layer
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        
        # Get the number of input features
        self.in_features = resnet.fc.in_features
        
        # Add attention modules after each ResNet block
        self.attention1 = CBAM(256, reduction=16)
        self.attention2 = CBAM(512, reduction=16)
        self.attention3 = CBAM(1024, reduction=16)
        self.attention4 = CBAM(2048, reduction=16)
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
        
        # AU-specific branches (12 AUs: 1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
        self.au_branches = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.in_features, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, 6)  # 5 intensity levels + 1 for absence (0-5)
            ) for _ in range(num_aus)
        ])
        
    def forward(self, x):
        # Extract features
        x = self.features[0](x)  # conv1
        x = self.features[1](x)  # bn1
        x = self.features[2](x)  # relu
        x = self.features[3](x)  # maxpool
        
        # ResNet blocks with attention
        x = self.features[4](x)  # layer1
        x = self.attention1(x)
        
        x = self.features[5](x)  # layer2
        x = self.attention2(x)
        
        x = self.features[6](x)  # layer3
        x = self.attention3(x)
        
        x = self.features[7](x)  # layer4
        x = self.attention4(x)
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        
        # AU-specific predictions
        au_outputs = []
        for branch in self.au_branches:
            au_outputs.append(branch(x))
        
        return torch.stack(au_outputs, dim=1)  # Shape: (batch, num_aus, 6)


def create_model(num_aus=12, pretrained=True):
    """Create and return the ResNet-Attention model"""
    model = ResNetAttention(num_aus=num_aus, pretrained=pretrained)
    return model

