"""ResUNet1D: U-Net with residual blocks for well log prediction."""
import torch
import torch.nn as nn
from src.models.blocks import ConvNeXtBlock, Downsample, Upsample, MultiHead


class Encoder(nn.Module):
    def __init__(self, channel_list, kernel_size=7, dropout=0.1):
        super().__init__()
        self.down_blocks = nn.ModuleList()
        self.res_blocks = nn.ModuleList()
        for i in range(len(channel_list) - 1):
            self.down_blocks.append(Downsample(channel_list[i], channel_list[i + 1]))
            self.res_blocks.append(ConvNeXtBlock(channel_list[i + 1], kernel_size,
                                                 dilation=1, dropout=dropout))

    def forward(self, x):
        skips = [x]
        for down, res in zip(self.down_blocks, self.res_blocks):
            x = down(x)
            x = res(x)
            skips.append(x)
        return x, skips


class Decoder(nn.Module):
    def __init__(self, channel_list, kernel_size=7, dropout=0.1):
        super().__init__()
        self.up_blocks = nn.ModuleList()
        self.res_blocks = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        # Reverse channel list for decoder
        rev = list(reversed(channel_list))
        for i in range(len(rev) - 1):
            self.up_blocks.append(Upsample(rev[i], rev[i + 1]))
            # 1x1 conv to reduce channels after skip concat
            self.skip_convs.append(nn.Conv1d(rev[i + 1] * 2, rev[i + 1], 1))
            self.res_blocks.append(ConvNeXtBlock(rev[i + 1], kernel_size,
                                                 dilation=1, dropout=dropout))

    def forward(self, x, skips):
        for i, (up, skip_conv, res) in enumerate(zip(self.up_blocks, self.skip_convs, self.res_blocks)):
            x = up(x)
            # Skip connection from encoder
            skip = skips[-(i + 2)]  # -2 because last skip is the bottleneck
            # Match lengths
            min_len = min(x.shape[-1], skip.shape[-1])
            x = x[..., :min_len]
            skip = skip[..., :min_len]
            x = torch.cat([x, skip], dim=1)
            x = skip_conv(x)  # reduce channels
            x = res(x)
        return x


class ResUNet1D(nn.Module):
    """U-Net with ConvNeXt-style blocks and skip connections."""

    def __init__(self, in_channels=38, base_channels=64,
                 channel_list=None, kernel_size=7, dropout=0.1):
        super().__init__()
        if channel_list is None:
            channel_list = [64, 96, 128, 192, 256]

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channel_list[0], kernel_size=7, padding=3),
            nn.GroupNorm(8, channel_list[0]),
            nn.GELU(),
        )
        self.encoder = Encoder(channel_list, kernel_size, dropout)
        # Bottleneck residual blocks at lowest resolution
        self.bottleneck = nn.Sequential(
            ConvNeXtBlock(channel_list[-1], kernel_size, dilation=1, dropout=dropout),
            ConvNeXtBlock(channel_list[-1], kernel_size, dilation=2, dropout=dropout),
        )
        # Decoder needs the stem skip too, so pass channel_list
        self.decoder = Decoder(channel_list, kernel_size, dropout)
        # Final projection to base_channels for head
        self.final_proj = nn.Conv1d(channel_list[0], channel_list[0], 1)
        self.head = MultiHead(channel_list[0])

    def forward(self, x):
        """x: [B, C, N] -> dict of predictions [B, N]"""
        x = self.stem(x)
        enc_out, skips = self.encoder(x)
        # Insert stem output as first skip
        skips = [x] + skips  # stem output + encoder skips
        bottleneck = self.bottleneck(enc_out)
        dec_out = self.decoder(bottleneck, skips)
        # Match output length to input length
        if dec_out.shape[-1] != x.shape[-1]:
            dec_out = dec_out[..., :x.shape[-1]]
        out = self.final_proj(dec_out)
        return self.head(out)
