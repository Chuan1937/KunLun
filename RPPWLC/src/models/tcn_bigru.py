"""TCN + BiGRU context model for well log prediction.
Full-resolution multi-scale TCN backbone with BiGRU context branch."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.blocks import DilatedTCNBlock, MultiHead


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: [B, C, N]
        w = x.mean(dim=-1)  # [B, C]
        w = self.fc(w)  # [B, C]
        return x * w.unsqueeze(-1)


class MultiScaleTCNBlock(nn.Module):
    """Enhanced TCN block with depthwise conv, pointwise expansion, SE attention."""
    def __init__(self, channels, kernel_size=7, dilation=1, dropout=0.1, expansion=2):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        # Depthwise separable conv
        self.dwconv = nn.Conv1d(channels, channels, kernel_size,
                                padding=padding, dilation=dilation, groups=channels)
        ng = min(8, channels)
        while channels % ng != 0:
            ng -= 1
        self.norm1 = nn.GroupNorm(ng, channels)
        # Pointwise expansion
        self.pw1 = nn.Conv1d(channels, channels * expansion, 1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Conv1d(channels * expansion, channels, 1)
        self.norm2 = nn.GroupNorm(ng, channels)
        # SE attention
        self.se = SEBlock(channels)
        self.norm3 = nn.GroupNorm(ng, channels)

    def forward(self, x):
        residual = x
        out = self.dwconv(x)
        out = self.norm1(out)
        out = self.pw1(out)
        out = self.act(out)
        out = self.drop(out)
        out = self.pw2(out)
        out = self.norm2(out)
        out = self.se(out)
        return out + residual


class BiGRUContext(nn.Module):
    """BiGRU context branch with stride projection."""
    def __init__(self, in_channels, hidden_channels=128, num_layers=1,
                 stride=4, dropout=0.1):
        super().__init__()
        self.stride = stride
        # Project down to reduce sequence length
        self.proj_down = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=stride * 2 + 1,
                      stride=stride, padding=stride),
            nn.GroupNorm(8, in_channels),
            nn.GELU(),
        )
        # BiGRU
        self.bigru = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden_channels,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        # Project back to match input channels
        self.proj_up = nn.Conv1d(hidden_channels * 2, in_channels, 1)
        self.norm = nn.GroupNorm(8, in_channels)

    def forward(self, x, target_len):
        """x: [B, C, N], target_len: original sequence length."""
        # Downsample
        out = self.proj_down(x)  # [B, C, N//stride]
        # BiGRU: [B, C, L] -> [B, L, C]
        out = out.transpose(1, 2)
        out, _ = self.bigru(out)  # [B, L, hidden*2]
        # Project back: [B, L, hidden*2] -> [B, hidden*2, L]
        out = out.transpose(1, 2)
        out = self.proj_up(out)  # [B, C, L]
        out = self.norm(out)
        # Interpolate back to original length
        out = F.interpolate(out, size=target_len, mode='linear', align_corners=False)
        return out


class TCNBiGRUModel(nn.Module):
    """TCN backbone + BiGRU context branch for well log prediction."""

    def __init__(self, in_channels=44, hidden_channels=96, num_blocks=8,
                 kernel_size=7, dropout=0.1, bigru_hidden=128,
                 bigru_stride=4, fuse_channels=128):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=7, padding=3),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # TCN backbone (full resolution)
        dilations = [1, 2, 4, 8, 16, 32, 64, 1][:num_blocks]
        self.blocks = nn.ModuleList([
            MultiScaleTCNBlock(hidden_channels, kernel_size, d, dropout)
            for d in dilations
        ])

        # BiGRU context branch
        self.context = BiGRUContext(
            in_channels=hidden_channels,
            hidden_channels=bigru_hidden,
            stride=bigru_stride,
            dropout=dropout,
        )

        # Fusion: concatenate TCN + BiGRU -> project
        self.fuse = nn.Sequential(
            nn.Conv1d(hidden_channels * 2, fuse_channels, 1),
            nn.GroupNorm(8, fuse_channels),
            nn.GELU(),
        )

        # Output head
        self.head = MultiHead(fuse_channels)

    def forward(self, x):
        """x: [B, C, N] -> dict of predictions [B, N]"""
        # Stem
        out = self.stem(x)  # [B, H, N]
        N = out.shape[-1]

        # TCN backbone
        tcn_out = out
        for block in self.blocks:
            tcn_out = block(tcn_out)  # [B, H, N]

        # BiGRU context branch
        ctx_out = self.context(tcn_out, N)  # [B, H, N]

        # Fuse
        fused = torch.cat([tcn_out, ctx_out], dim=1)  # [B, 2H, N]
        fused = self.fuse(fused)  # [B, F, N]

        return self.head(fused)
