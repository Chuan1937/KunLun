"""Time-MoE-style patch Transformer with Mixture-of-Experts FFN.

Adapted to dense well-log regression: the sequence is patchified, encoded by a
bidirectional Transformer whose FFN is a soft MoE, then upsampled back to full
depth resolution for the shared gate/regression heads.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.petroh_net import PetroHead, _group_count


class MoEFFN(nn.Module):
    """Dense (soft) mixture of expert FFNs with a token router."""

    def __init__(self, d_model, ffn_dim, num_experts=4, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, ffn_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_dim, d_model),
            ) for _ in range(num_experts)
        ])

    def forward(self, x):
        w = self.router(x).softmax(dim=-1)              # [B, L, E]
        outs = torch.stack([e(x) for e in self.experts], dim=-2)  # [B,L,E,d]
        return (w.unsqueeze(-1) * outs).sum(dim=-2)


class MoETransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, num_experts, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.moe = MoEFFN(d_model, ffn_dim, num_experts, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0])
        x = x + self.drop(self.moe(self.norm2(x)))
        return x


class PetroTimeMoE(nn.Module):
    def __init__(self, in_channels=353, hidden_channels=128, patch_len=8,
                 d_model=128, num_layers=4, num_heads=4, ffn_dim=512,
                 num_experts=4, dropout=0.1, use_seg_refine=True,
                 seg_stages=2, dist_bins=0, recon_out=0, heads=True, **kwargs):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, 7, padding=3),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
        )
        self.patch_len = patch_len
        self.patch_embed = nn.Conv1d(hidden_channels, d_model,
                                     kernel_size=patch_len, stride=patch_len)
        self.layers = nn.ModuleList([
            MoETransformerLayer(d_model, num_heads, ffn_dim, num_experts,
                                dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.up = nn.Sequential(
            nn.Conv1d(d_model, hidden_channels, 1),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
        )
        self.local = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, 7, padding=3,
                      groups=hidden_channels),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
        )
        self.heads = bool(heads)
        self.head = (PetroHead(hidden_channels, use_seg_refine=use_seg_refine,
                               seg_stages=seg_stages) if self.heads else None)
        self.dist_bins = int(dist_bins)
        self.dist_head = (nn.Conv1d(hidden_channels, self.dist_bins, 1)
                          if self.dist_bins > 0 else None)
        # masked-reconstruction head (self-supervised pretraining)
        self.recon_out = int(recon_out)
        self.recon_head = (nn.Conv1d(hidden_channels, self.recon_out, 1)
                           if self.recon_out > 0 else None)

    def forward(self, x):
        L = x.shape[-1]
        h = self.stem(x)
        tokens = self.patch_embed(h).transpose(1, 2)      # [B, Lp, d]
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.norm(tokens).transpose(1, 2)        # [B, d, Lp]
        up = F.interpolate(tokens, size=L, mode='linear', align_corners=False)
        h = self.up(up) + h
        h = h + self.local(h)
        out = self.head(h) if self.heads else {}
        if self.dist_head is not None:
            out['sw_dist'] = self.dist_head(h)
        if self.recon_head is not None:
            out['recon'] = self.recon_head(h)
        return out
