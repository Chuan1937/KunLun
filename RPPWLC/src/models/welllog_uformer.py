"""Shallow 1D U-Net with a patch-level Transformer for well-log prediction.

E205A deliberately keeps the E200 multi-task output heads unchanged.  The
experiment therefore isolates the effect of the multi-resolution U-Net and
global patch Transformer backbone from any change to target modelling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import ConvNeXtBlock, MultiHead


def _group_count(channels, preferred=8):
    """Return a valid GroupNorm group count for ``channels``."""
    groups = min(preferred, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class DownsampleBlock(nn.Module):
    """Learned 2x reduction followed by normalization and activation."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=2,
                      padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.layers(x)


class ResizeProject(nn.Module):
    """Resize to an explicit sequence length and project channels."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x, target_length):
        x = F.interpolate(x, size=target_length, mode='linear',
                          align_corners=False)
        return self.project(x)


class AttentionGate1D(nn.Module):
    """Use decoder context to select useful encoder skip responses."""

    def __init__(self, skip_channels, decoder_channels):
        super().__init__()
        self.skip_projection = nn.Conv1d(skip_channels, skip_channels, 1)
        self.decoder_projection = nn.Conv1d(decoder_channels, skip_channels, 1)
        self.gate = nn.Conv1d(skip_channels, 1, 1)

    def forward(self, skip, decoder):
        if skip.shape[-1] != decoder.shape[-1]:
            decoder = F.interpolate(decoder, size=skip.shape[-1], mode='linear',
                                    align_corners=False)
        attention = self.gate(F.gelu(
            self.skip_projection(skip) + self.decoder_projection(decoder)
        )).sigmoid()
        return skip * attention


class SkipFusionBlock(nn.Module):
    """Attention-gated skip fusion followed by local ConvNeXt refinement."""

    def __init__(self, channels, kernel_size, dropout, num_blocks=1):
        super().__init__()
        self.gate = AttentionGate1D(channels, channels)
        self.fuse = nn.Sequential(
            nn.Conv1d(channels * 2, channels, 1),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[
            ConvNeXtBlock(channels, kernel_size=kernel_size, dropout=dropout)
            for _ in range(num_blocks)
        ])

    def forward(self, decoder, skip):
        gated_skip = self.gate(skip, decoder)
        return self.blocks(self.fuse(torch.cat([decoder, gated_skip], dim=1)))


class ConvPositionalEncoding(nn.Module):
    """Translation-friendly depthwise convolutional positional encoding."""

    def __init__(self, channels, kernel_size=5):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.position_conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding,
            groups=channels,
        )

    def forward(self, x):
        return x + self.position_conv(x)


class PatchTransformer(nn.Module):
    """Global context module operating on a compact sequence of patch tokens."""

    def __init__(self, d_model, num_layers, num_heads, ffn_dim, dropout):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.encoder(x)
        return self.norm(x).transpose(1, 2)


class WellLogUFormer(nn.Module):
    """E205A backbone: shallow U-Net plus patch Transformer and E200 heads.

    Input lengths need not be exact multiples of 16: decoder upsampling targets
    the recorded encoder lengths, and the final feature is resized to the input
    length before the prediction heads are evaluated.
    """

    def __init__(self, in_channels=44, stem_channels=64,
                 encoder_channels=(64, 96, 128), kernel_size=7,
                 dropout=0.05, blocks_per_stage=2, decoder_blocks=1,
                 patch_size=4, transformer_d_model=192,
                 transformer_layers=4, transformer_heads=6,
                 transformer_ffn_dim=768, transformer_dropout=0.10,
                 shared_channels=96):
        super().__init__()
        if len(encoder_channels) != 3:
            raise ValueError('encoder_channels must contain exactly [stage0, stage1, stage2].')
        if encoder_channels[0] != stem_channels:
            raise ValueError('stem_channels must equal encoder_channels[0].')
        if transformer_d_model % transformer_heads != 0:
            raise ValueError('transformer_d_model must be divisible by transformer_heads.')
        if patch_size < 1:
            raise ValueError('patch_size must be positive.')

        stage0_channels, stage1_channels, stage2_channels = encoder_channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, kernel_size=7, padding=3),
            nn.GroupNorm(_group_count(stem_channels), stem_channels),
            nn.GELU(),
        )
        self.stage0 = nn.Sequential(*[
            ConvNeXtBlock(stage0_channels, kernel_size=kernel_size,
                          dropout=dropout)
            for _ in range(blocks_per_stage)
        ])
        self.down1 = DownsampleBlock(stage0_channels, stage1_channels)
        self.stage1 = nn.Sequential(*[
            ConvNeXtBlock(stage1_channels, kernel_size=kernel_size,
                          dropout=dropout)
            for _ in range(blocks_per_stage)
        ])
        self.down2 = DownsampleBlock(stage1_channels, stage2_channels)
        self.stage2 = nn.Sequential(*[
            ConvNeXtBlock(stage2_channels, kernel_size=kernel_size,
                          dropout=dropout)
            for _ in range(blocks_per_stage)
        ])

        self.patch_embed = nn.Conv1d(
            stage2_channels, transformer_d_model, kernel_size=patch_size,
            stride=patch_size,
        )
        self.positional_encoding = ConvPositionalEncoding(transformer_d_model)
        self.transformer = PatchTransformer(
            d_model=transformer_d_model,
            num_layers=transformer_layers,
            num_heads=transformer_heads,
            ffn_dim=transformer_ffn_dim,
            dropout=transformer_dropout,
        )

        self.up2 = ResizeProject(transformer_d_model, stage2_channels)
        self.fuse2 = SkipFusionBlock(stage2_channels, kernel_size, dropout,
                                     decoder_blocks)
        self.up1 = ResizeProject(stage2_channels, stage1_channels)
        self.fuse1 = SkipFusionBlock(stage1_channels, kernel_size, dropout,
                                     decoder_blocks)
        self.up0 = ResizeProject(stage1_channels, stage0_channels)
        self.fuse0 = SkipFusionBlock(stage0_channels, kernel_size, dropout,
                                     decoder_blocks)

        self.shared_projection = nn.Sequential(
            nn.Conv1d(stage0_channels, shared_channels, 1),
            nn.GroupNorm(_group_count(shared_channels), shared_channels),
            nn.GELU(),
        )
        # E205A retains the existing independent E200 gate/regression heads.
        self.head = MultiHead(shared_channels)

    def forward(self, x):
        """Map ``[batch, channels, depth]`` inputs to E200-compatible outputs."""
        input_length = x.shape[-1]
        stage0 = self.stage0(self.stem(x))
        stage1 = self.stage1(self.down1(stage0))
        stage2 = self.stage2(self.down2(stage1))

        patches = self.patch_embed(stage2)
        if patches.shape[-1] == 0:
            raise ValueError('Input sequence is shorter than the configured patch_size after downsampling.')
        patches = self.positional_encoding(patches)
        patches = self.transformer(patches)

        decoder = self.up2(patches, stage2.shape[-1])
        decoder = self.fuse2(decoder, stage2)
        decoder = self.up1(decoder, stage1.shape[-1])
        decoder = self.fuse1(decoder, stage1)
        decoder = self.up0(decoder, stage0.shape[-1])
        decoder = self.fuse0(decoder, stage0)

        if decoder.shape[-1] != input_length:
            decoder = F.interpolate(decoder, size=input_length, mode='linear',
                                    align_corners=False)
        return self.head(self.shared_projection(decoder))
