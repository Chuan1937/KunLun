"""PetroH-Net: variable-attention + multi-scale temporal + optional MoE heads.

Designed for well-log reservoir parameter prediction.  The temporal backbone is
deliberately kept local (multi-scale depthwise convs, no very large dilation),
because E200/E202/E205A showed that enlarging the depth receptive field has
saturated.  The novelty is instead:

* VariableTransformer: attention *across well-log curves* at every depth point,
  so the model can learn joint responses (DEN/CNL, RT/RXO, GR/PE/DEN ...).
* InceptionTemporalBlock: parallel depthwise branches with different kernel
  sizes for thin/thick beds at full resolution.
* Optional state-conditioned Mixture-of-Experts regression heads.

The output keys stay compatible with MultiTaskLoss / inference / MultiHead:
gate_por/perm/sw/joint (logits) and reg_por/perm/sw (standardized log-space).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import DilatedTCNBlock, ConvNeXtBlock
from src.models.tcn_bigru import SEBlock


def _group_count(channels, preferred=8):
    groups = min(preferred, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class VariableTransformer(nn.Module):
    """Attention across well-log variables for every depth position.

    Input  [B, C, L] -> output [B, d_model, L].  Each curve becomes a token
    ``x_j * W_j + b_j + E_j`` and a small Transformer mixes the C tokens; a
    learned query pools them back to a single depth embedding.
    """

    def __init__(self, in_channels, d_model=32, num_layers=2, num_heads=4,
                 ffn_dim=128, dropout=0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError('d_model must be divisible by num_heads')
        self.in_channels = in_channels
        self.d_model = d_model
        self.value_weight = nn.Parameter(torch.randn(in_channels, d_model) * 0.02)
        self.value_bias = nn.Parameter(torch.zeros(in_channels, d_model))
        self.channel_embed = nn.Parameter(torch.randn(in_channels, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pool_query = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, C, L = x.shape
        xt = x.permute(0, 2, 1)                                   # [B, L, C]
        tokens = xt.unsqueeze(-1) * self.value_weight             # [B,L,C,d]
        tokens = tokens + self.value_bias + self.channel_embed
        tokens = tokens.reshape(B * L, C, self.d_model)
        tokens = self.norm(self.encoder(tokens))                  # [B*L, C, d]
        scores = torch.matmul(tokens, self.pool_query) / math.sqrt(self.d_model)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)     # [B*L, C, 1]
        pooled = (tokens * weights).sum(dim=1)                    # [B*L, d]
        pooled = self.out_proj(pooled).reshape(B, L, self.d_model)
        return pooled.permute(0, 2, 1)                            # [B, d, L]


class InceptionTemporalBlock(nn.Module):
    """Parallel multi-kernel depthwise branches + channel attention + residual."""

    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv1d(channels, channels, 7, padding=3, groups=channels),
            nn.Conv1d(channels, channels, 15, padding=7, groups=channels),
            nn.Conv1d(channels, channels, 7, padding=6, dilation=2,
                      groups=channels),
        ])
        self.project = nn.Conv1d(channels * 4, channels, 1)
        self.norm1 = nn.GroupNorm(_group_count(channels), channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.se = SEBlock(channels)
        self.norm2 = nn.GroupNorm(_group_count(channels), channels)

    def forward(self, x):
        residual = x
        out = torch.cat([b(x) for b in self.branches], dim=1)
        out = self.project(out)
        out = self.drop(self.act(self.norm1(out)))
        out = self.norm2(self.se(out))
        return out + residual


class MoERegressionHead(nn.Module):
    """Mixture of small expert MLPs with an input-conditioned router."""

    def __init__(self, in_channels, num_experts=4, state_dim=0):
        super().__init__()
        self.num_experts = num_experts
        hidden = max(in_channels // 2, 16)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, hidden, 1),
                nn.GELU(),
                nn.Conv1d(hidden, 1, 1),
            ) for _ in range(num_experts)
        ])
        self.router = nn.Sequential(
            nn.Conv1d(in_channels + state_dim, hidden, 1),
            nn.GELU(),
            nn.Conv1d(hidden, num_experts, 1),
        )

    def forward(self, x, state=None):
        if state is not None:
            router_in = torch.cat([x, state], dim=1)
        else:
            router_in = x
        weights = self.router(router_in).softmax(dim=1)           # [B, E, L]
        experts = torch.stack([e(x) for e in self.experts], dim=1)  # [B,E,1,L]
        out = (weights.unsqueeze(2) * experts).sum(dim=1)         # [B,1,L]
        return out.squeeze(1)


class MSRefinement(nn.Module):
    """Multi-stage temporal refinement over boundary logits (MS-TCN style).

    Stage 1 predicts the boundary logits; later stages take the shared feature
    plus the previous logits and add a residual correction, which smooths the
    long boundary segments that dominate the metric.
    """

    def __init__(self, in_channels, num_classes=4, num_stages=2,
                 kernel_size=5, dropout=0.1):
        super().__init__()
        self.stages = nn.ModuleList()
        for i in range(num_stages):
            cin = in_channels + (num_classes if i > 0 else 0)
            self.stages.append(nn.Sequential(
                nn.Conv1d(cin, in_channels, kernel_size, padding=kernel_size // 2),
                nn.GroupNorm(_group_count(in_channels), in_channels),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(in_channels, num_classes, 1),
            ))

    def forward(self, feat, init_logits):
        logits = init_logits
        for i, stage in enumerate(self.stages):
            x = torch.cat([feat, logits], dim=1) if i > 0 else feat
            out = stage(x)
            logits = out if i == 0 else logits + out
        return logits


class PetroHead(nn.Module):
    """Gates + regression heads (plain or state-conditioned MoE)."""

    def __init__(self, in_channels, use_moe=False, num_experts=4,
                 use_state=False, use_seg_refine=False, seg_stages=2):
        super().__init__()
        self.use_moe = use_moe
        self.use_state = use_state
        self.use_seg_refine = use_seg_refine
        if use_seg_refine:
            self.init_gates = nn.Conv1d(in_channels, 4, 1)
            self.refine = MSRefinement(in_channels, num_classes=4,
                                       num_stages=seg_stages)
        else:
            self.gate_por = nn.Conv1d(in_channels, 1, 1)
            self.gate_perm = nn.Conv1d(in_channels, 1, 1)
            self.gate_sw = nn.Conv1d(in_channels, 1, 1)
            self.gate_joint = nn.Conv1d(in_channels, 1, 1)

        if use_moe:
            state_dim = 1 if use_state else 0
            self.reg_por = MoERegressionHead(in_channels, num_experts, state_dim)
            self.reg_perm = MoERegressionHead(in_channels, num_experts, state_dim)
            self.reg_sw = MoERegressionHead(in_channels, num_experts, state_dim)
        else:
            self.reg_por = nn.Conv1d(in_channels, 1, 1)
            self.reg_perm = nn.Conv1d(in_channels, 1, 1)
            self.reg_sw = nn.Conv1d(in_channels, 1, 1)

    def forward(self, x):
        if self.use_seg_refine:
            finals = self.refine(x, self.init_gates(x))   # [B, 4, L]
            out = {
                'gate_por': finals[:, 0],
                'gate_perm': finals[:, 1],
                'gate_sw': finals[:, 2],
                'gate_joint': finals[:, 3],
            }
        else:
            out = {
                'gate_por': self.gate_por(x).squeeze(1),
                'gate_perm': self.gate_perm(x).squeeze(1),
                'gate_sw': self.gate_sw(x).squeeze(1),
                'gate_joint': self.gate_joint(x).squeeze(1),
            }
        state = None
        if self.use_state:
            state = torch.sigmoid(out['gate_joint']).unsqueeze(1)  # [B,1,L]

        if self.use_moe:
            out['reg_por'] = self.reg_por(x, state)
            out['reg_perm'] = self.reg_perm(x, state)
            out['reg_sw'] = self.reg_sw(x, state)
        else:
            out['reg_por'] = self.reg_por(x).squeeze(1)
            out['reg_perm'] = self.reg_perm(x).squeeze(1)
            out['reg_sw'] = self.reg_sw(x).squeeze(1)
        return out


class PetroHNet(nn.Module):
    """Variable-attention front-end + multi-scale temporal backbone."""

    def __init__(self, in_channels=44, use_variable_transformer=True,
                 d_model=32, var_layers=2, var_heads=4, var_ffn=128,
                 var_dropout=0.1, hidden_channels=96,
                 temporal_type='inception', num_blocks=6, kernel_size=7,
                 dropout=0.1, use_moe=False, num_experts=4, use_state=False,
                 use_seg_refine=False, seg_stages=2):
        super().__init__()
        self.use_variable_transformer = use_variable_transformer
        if use_variable_transformer:
            self.variable_transformer = VariableTransformer(
                in_channels, d_model, var_layers, var_heads, var_ffn,
                var_dropout)
            stem_in = d_model
        else:
            stem_in = in_channels

        self.stem = nn.Sequential(
            nn.Conv1d(stem_in, hidden_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if temporal_type == 'inception':
            self.blocks = nn.ModuleList([
                InceptionTemporalBlock(hidden_channels, dropout)
                for _ in range(num_blocks)
            ])
        elif temporal_type == 'tcn':
            base = [1, 2, 4, 8, 16, 32, 64]
            dilations = [base[i % len(base)] for i in range(num_blocks)]
            self.blocks = nn.ModuleList([
                DilatedTCNBlock(hidden_channels, kernel_size, d, dropout)
                for d in dilations
            ])
        elif temporal_type == 'convnext':
            self.blocks = nn.ModuleList([
                ConvNeXtBlock(hidden_channels, kernel_size=kernel_size,
                              dropout=dropout)
                for _ in range(num_blocks)
            ])
        else:
            raise ValueError(f'Unknown temporal_type: {temporal_type}')

        self.head = PetroHead(hidden_channels, use_moe, num_experts, use_state,
                              use_seg_refine, seg_stages)

    def forward(self, x):
        if self.use_variable_transformer:
            x = self.variable_transformer(x)
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)
