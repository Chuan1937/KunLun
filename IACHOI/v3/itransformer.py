"""Compact iTransformer-style supervised model for causal 96-day windows.

Variates are tokens: each of the 18 channels is embedded from its raw
96-length history with a shared linear layer plus a learned variate
embedding; a static token carries the 7 history features, the indicator
embedding and the well-group embedding. A standard Transformer encoder
then mixes information across variates (no temporal patching), followed
by a pooled head that mirrors the repo's 46-class + short/long regressor
interface so it plugs into the same losses and decision protocol.

This is an independent implementation for the V3 escalation probe; it is
not the official iTransformer code.
"""
from __future__ import annotations

import torch
from torch import nn


class ITransformerLite(nn.Module):
    def __init__(self, seq_len=96, channels=18, dim=96, depth=2, heads=4,
                 dropout=0.10, regression_heads=True):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.seq_len = int(seq_len)
        self.channels = int(channels)
        self.regression_heads = bool(regression_heads)
        self.variate = nn.Linear(self.seq_len, dim)
        self.variate_pos = nn.Parameter(
            torch.randn(1, self.channels, dim) * 0.02)
        self.history = nn.Sequential(nn.Linear(7, dim), nn.GELU(),
                                     nn.LayerNorm(dim))
        self.indicator = nn.Embedding(5, dim)
        self.group = nn.Embedding(2048, dim)
        self.static_token = nn.Parameter(torch.randn(dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 3,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim * 2, 46))
        if self.regression_heads:
            self.short_head = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                nn.Linear(dim, 1))
            self.long_head = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                nn.Linear(dim, 1))

    def _tokens(self, sequence, history, indicator, group):
        if sequence.ndim != 3 or sequence.size(2) != self.channels:
            raise ValueError(f"Expected [B,S,{self.channels}] sequence")
        x = sequence.transpose(1, 2)                       # [B,C,S]
        tokens = self.variate(x) + self.variate_pos        # [B,C,dim]
        static = (self.history(history)
                  + self.indicator(indicator.long())
                  + self.group(group.long())
                  + self.static_token).unsqueeze(1)     # [B,1,dim]
        return torch.cat([tokens, static], dim=1)

    def _joint(self, sequence, history, indicator, group):
        h = self._tokens(sequence, history, indicator, group)
        h = self.encoder(h)
        z = self.norm(h.mean(dim=1))
        return self.output(z), z

    def forward(self, sequence, lag_corr, history, indicator, group,
                lag_corr_fwd=None):
        logits, _ = self._joint(sequence, history, indicator, group)
        return logits

    def forward_full(self, sequence, lag_corr, history, indicator, group,
                     lag_corr_fwd=None):
        """Same signature/outputs as DualStreamLagTransformer.forward_full."""
        logits, z = self._joint(sequence, history, indicator, group)
        short = (self.short_head(z).squeeze(-1)
                 if self.regression_heads else None)
        long = (self.long_head(z).squeeze(-1)
                if self.regression_heads else None)
        return logits, short, long
