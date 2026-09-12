"""TCN model for well log prediction."""
import torch
import torch.nn as nn
from src.models.blocks import ConvBlock, DilatedTCNBlock, MultiHead


class TCNModel(nn.Module):
    """Temporal Convolutional Network with dilated residual blocks."""

    def __init__(self, in_channels=38, hidden_channels=64, num_blocks=7,
                 kernel_size=7, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=7, padding=3),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Dilated TCN blocks: dilation = 1, 2, 4, 8, 16, 32, 64
        dilations = [2 ** i for i in range(num_blocks)]
        self.blocks = nn.ModuleList([
            DilatedTCNBlock(hidden_channels, kernel_size, d, dropout)
            for d in dilations
        ])
        self.head = MultiHead(hidden_channels)

    def forward(self, x):
        """x: [B, C, N] -> dict of predictions [B, N]"""
        out = self.stem(x)
        for block in self.blocks:
            out = block(out)
        return self.head(out)
