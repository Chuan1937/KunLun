"""Neural network building blocks for 1D well log models."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ConvBlock(nn.Module):
    """Conv1d + GroupNorm + GELU + optional dropout."""
    def __init__(self, in_ch, out_ch, kernel_size=7, stride=1, dilation=1,
                 dropout=0.1, groups=8):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride,
                              padding=padding, dilation=dilation)
        # Use GroupNorm (num_groups divides out_ch)
        ng = min(groups, out_ch)
        while out_ch % ng != 0:
            ng -= 1
        self.norm = nn.GroupNorm(ng, out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.act(self.norm(self.conv(x))))


class ResidualBlock(nn.Module):
    """Residual block: two conv layers with skip connection."""
    def __init__(self, channels, kernel_size=7, dilation=1, dropout=0.1):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, kernel_size, dilation=dilation, dropout=dropout)
        self.conv2 = ConvBlock(channels, channels, kernel_size, dilation=dilation, dropout=dropout)

    def forward(self, x):
        return x + self.conv2(self.conv1(x))


class DilatedTCNBlock(nn.Module):
    """Dilated TCN residual block."""
    def __init__(self, channels, kernel_size=7, dilation=1, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                               padding=padding, dilation=dilation)
        ng = min(8, channels)
        while channels % ng != 0:
            ng -= 1
        self.norm1 = nn.GroupNorm(ng, channels)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.norm2 = nn.GroupNorm(ng, channels)
        self.drop2 = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        out = self.drop1(self.act(self.norm1(self.conv1(x))))
        out = self.drop2(self.act(self.norm2(self.conv2(out))))
        return out + residual


class ConvNeXtBlock(nn.Module):
    """ConvNeXt-style 1D block with depthwise conv."""
    def __init__(self, channels, kernel_size=7, dilation=1, dropout=0.1, expansion=4):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        # Depthwise conv
        self.dwconv = nn.Conv1d(channels, channels, kernel_size,
                                padding=padding, dilation=dilation, groups=channels)
        self.norm = nn.LayerNorm(channels)
        # Pointwise expansion
        self.pwconv1 = nn.Conv1d(channels, channels * expansion, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(channels * expansion, channels, 1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # LayerScale
        self.gamma = nn.Parameter(torch.ones(channels) * 1e-6)

    def forward(self, x):
        residual = x
        out = self.dwconv(x)
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        out = self.pwconv1(out)
        out = self.act(out)
        out = self.drop(out)
        out = self.pwconv2(out)
        out = self.gamma.unsqueeze(-1) * out
        return out + residual


class Downsample(nn.Module):
    """Downsample by factor 2 with strided conv."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        ng = min(8, out_ch)
        while out_ch % ng != 0:
            ng -= 1
        self.norm = nn.GroupNorm(ng, out_ch)

    def forward(self, x):
        return self.norm(self.conv(x))


class Upsample(nn.Module):
    """Upsample by factor 2."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        ng = min(8, out_ch)
        while out_ch % ng != 0:
            ng -= 1
        self.norm = nn.GroupNorm(ng, out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='linear', align_corners=False)
        return self.act(self.norm(self.conv(x)))


class MultiHead(nn.Module):
    """Multi-task output head: gate logits + regression values."""
    def __init__(self, in_channels, num_targets=3):
        super().__init__()
        # Gate heads (boundary classification)
        self.gate_por = nn.Conv1d(in_channels, 1, 1)
        self.gate_perm = nn.Conv1d(in_channels, 1, 1)
        self.gate_sw = nn.Conv1d(in_channels, 1, 1)
        self.gate_joint = nn.Conv1d(in_channels, 1, 1)
        # Regression heads
        self.reg_por = nn.Conv1d(in_channels, 1, 1)
        self.reg_perm = nn.Conv1d(in_channels, 1, 1)
        self.reg_sw = nn.Conv1d(in_channels, 1, 1)

    def forward(self, x):
        return {
            'gate_por': self.gate_por(x).squeeze(1),
            'gate_perm': self.gate_perm(x).squeeze(1),
            'gate_sw': self.gate_sw(x).squeeze(1),
            'gate_joint': self.gate_joint(x).squeeze(1),
            'reg_por': self.reg_por(x).squeeze(1),
            'reg_perm': self.reg_perm(x).squeeze(1),
            'reg_sw': self.reg_sw(x).squeeze(1),
        }
