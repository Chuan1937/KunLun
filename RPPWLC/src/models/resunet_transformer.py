"""ResUNet1D + Transformer bottleneck for well log prediction."""
import torch
import torch.nn as nn
import math
from src.models.blocks import ConvNeXtBlock, Downsample, Upsample, MultiHead
from src.models.resunet1d import Encoder


class TransformerBottleneck(nn.Module):
    """Transformer encoder at the bottleneck resolution."""
    def __init__(self, d_model=256, nhead=8, num_layers=4, ffn_dim=768,
                 dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, norm_first=True,
            activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """x: [B, C, L] -> [B, C, L]"""
        # Transformer expects [B, L, C]
        x = x.transpose(1, 2)
        x = self.transformer(x)
        x = self.norm(x)
        return x.transpose(1, 2)


class Decoder(nn.Module):
    def __init__(self, channel_list, kernel_size=7, dropout=0.1):
        super().__init__()
        self.up_blocks = nn.ModuleList()
        self.res_blocks = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        rev = list(reversed(channel_list))
        for i in range(len(rev) - 1):
            self.up_blocks.append(Upsample(rev[i], rev[i + 1]))
            self.skip_convs.append(nn.Conv1d(rev[i + 1] * 2, rev[i + 1], 1))
            self.res_blocks.append(ConvNeXtBlock(rev[i + 1], kernel_size,
                                                 dilation=1, dropout=dropout))

    def forward(self, x, skips):
        for i, (up, skip_conv, res) in enumerate(zip(self.up_blocks, self.skip_convs, self.res_blocks)):
            x = up(x)
            skip = skips[-(i + 2)]
            min_len = min(x.shape[-1], skip.shape[-1])
            x = x[..., :min_len]
            skip = skip[..., :min_len]
            x = torch.cat([x, skip], dim=1)
            x = skip_conv(x)
            x = res(x)
        return x


class ResUNetTransformer(nn.Module):
    """ResUNet1D with Transformer encoder at bottleneck."""

    def __init__(self, in_channels=38, base_channels=64,
                 channel_list=None, kernel_size=7, dropout=0.1,
                 transformer_d_model=256, transformer_layers=4,
                 transformer_heads=8, transformer_ffn_dim=768,
                 transformer_dropout=0.1):
        super().__init__()
        if channel_list is None:
            channel_list = [64, 96, 128, 192, 256]

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channel_list[0], kernel_size=7, padding=3),
            nn.GroupNorm(8, channel_list[0]),
            nn.GELU(),
        )
        self.encoder = Encoder(channel_list, kernel_size, dropout)

        # Transformer bottleneck
        self.bottleneck_conv = nn.Sequential(
            ConvNeXtBlock(channel_list[-1], kernel_size, dilation=1, dropout=dropout),
        )
        self.transformer = TransformerBottleneck(
            d_model=transformer_d_model,
            nhead=transformer_heads,
            num_layers=transformer_layers,
            ffn_dim=transformer_ffn_dim,
            dropout=transformer_dropout,
        )
        self.bottleneck_post = ConvNeXtBlock(channel_list[-1], kernel_size,
                                              dilation=2, dropout=dropout)

        self.decoder = Decoder(channel_list, kernel_size, dropout)
        self.final_proj = nn.Conv1d(channel_list[0], channel_list[0], 1)
        self.head = MultiHead(channel_list[0])

    def forward(self, x):
        x = self.stem(x)
        enc_out, skips = self.encoder(x)
        skips = [x] + skips

        # Bottleneck with transformer
        bottleneck = self.bottleneck_conv(enc_out)
        bottleneck = self.transformer(bottleneck)
        bottleneck = self.bottleneck_post(bottleneck)

        dec_out = self.decoder(bottleneck, skips)
        if dec_out.shape[-1] != x.shape[-1]:
            dec_out = dec_out[..., :x.shape[-1]]
        out = self.final_proj(dec_out)
        return self.head(out)
