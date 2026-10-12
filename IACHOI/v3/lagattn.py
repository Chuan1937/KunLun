"""Lag-attention network (TLGNN/TimeXer-inspired) for causal 96-day windows.

For every candidate lag tau in 0..45 the model builds an explicit response
representation

    S_tau(t) = f_theta( X_inj(t - tau), X_prod(t), H_t )

from the injection rolling window ending at day t-tau, the injection values
at exactly t-tau, the recent production state, and the pre-origin history
state; the lag scores are turned into P(tau | X, H) with a softmax and are
supervised directly by the competition labels (never by raw correlations).
A lag-attention pooled representation feeds the short/long regression heads.

This is an independent lightweight implementation inspired by time-lagged
relation graphs (TLGNN) and exogenous cross-attention (TimeXer); it is not
the official code of either paper.
"""
from __future__ import annotations

import torch
from torch import nn

INJ_COLS = [0, 1, 2, 3, 9, 10, 11, 12]
PROD_COLS = [4, 5, 6, 7, 8, 13, 14, 15, 16, 17]


class LagAttentionNet(nn.Module):
    def __init__(self, seq_len=96, channels=18, dim=96, n_lags=46, window=7,
                 dropout=0.10, regression_heads=True):
        super().__init__()
        if channels != 18:
            raise ValueError("expected the 18-channel v3 layout")
        self.seq_len = int(seq_len)
        self.n_lags = int(n_lags)
        self.window = int(window)
        self.regression_heads = bool(regression_heads)
        self.register_buffer("inj_cols",
                             torch.tensor(INJ_COLS, dtype=torch.long))
        self.register_buffer("prod_cols",
                             torch.tensor(PROD_COLS, dtype=torch.long))
        self.inj_embed = nn.Sequential(
            nn.Linear(2 * len(INJ_COLS), dim), nn.GELU())
        self.prod_embed = nn.Sequential(
            nn.Linear(len(PROD_COLS), dim), nn.GELU())
        # multiplicative lag interaction: inj(t-tau) * prod(t) in a learned
        # 32-dim space (the learnable analogue of lagged cross-correlation)
        self.inj_proj = nn.Linear(len(INJ_COLS), 32)
        self.prod_proj = nn.Linear(len(PROD_COLS), 32)
        # explicit lagged cross-correlation features: 8 inj x 10 prod pairs
        # of window-normalized correlation at each lag tau
        self.corr_embed = nn.Sequential(
            nn.Linear(len(INJ_COLS) * len(PROD_COLS), 64), nn.GELU())
        self.lag_bias = nn.Parameter(torch.zeros(n_lags))
        d_static = dim // 2
        self.d_static = d_static
        self.history = nn.Sequential(nn.Linear(7, d_static // 2), nn.GELU(),
                                     nn.LayerNorm(d_static // 2))
        self.indicator = nn.Embedding(5, d_static // 4)
        self.group = nn.Embedding(2048, d_static // 4)
        self.lag_mlp = nn.Sequential(
            nn.Linear(2 * dim + d_static + 64, dim), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.GELU())
        self.score = nn.Linear(dim, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(dim + d_static), nn.Linear(dim + d_static, dim),
            nn.GELU(), nn.Dropout(dropout))
        if self.regression_heads:
            self.short_head = nn.Linear(dim, 1)
            self.long_head = nn.Linear(dim, 1)

    def _static(self, history, indicator, group):
        h = self.history(history)
        return torch.cat([h, self.indicator(indicator.long()),
                          self.group(group.long())], dim=1)

    def forward_full(self, sequence, lag_corr, history, indicator, group,
                     lag_corr_fwd=None):
        if sequence.ndim != 3 or sequence.size(2) != 18:
            raise ValueError("Expected [B,S,18] sequences")
        t = sequence.size(1)
        if t < self.window + self.n_lags - 1:
            raise ValueError("Sequence too short for the lag grid")
        inj = sequence[:, :, self.inj_cols]
        prod = sequence[:, :, self.prod_cols]
        rolling = inj.unfold(1, self.window, 1).mean(-1)  # [B,T-w+1,8]
        taus = torch.arange(self.n_lags, device=sequence.device)
        roll_idx = (t - self.window) - taus                # ending at t-tau
        exact_idx = (t - 1) - taus                         # day t-tau
        inj_lag = rolling[:, roll_idx]                     # [B,46,8]
        inj_exact = inj[:, exact_idx]                      # [B,46,8]
        prod_recent = prod[:, -self.window:, :].mean(1)    # [B,10]
        # sharpen relative lag patterns: z-score across the lag axis
        mu = inj_lag.mean(1, keepdim=True)
        sd = inj_lag.std(1, keepdim=True).clamp_min(1e-4)
        inj_lag_z = (inj_lag - mu) / sd
        mu_e = inj_exact.mean(1, keepdim=True)
        sd_e = inj_exact.std(1, keepdim=True).clamp_min(1e-4)
        inj_exact_z = (inj_exact - mu_e) / sd_e
        # explicit windowed lagged cross-correlation per inj/prod pair
        inj_win = inj.unfold(1, self.window, 1)            # [B,T-w+1,8,7]
        win_lag = inj_win[:, roll_idx]                     # [B,46,8,7]
        a = win_lag - win_lag.mean(-1, keepdim=True)
        a = a / (a.norm(dim=-1, keepdim=True) + 1e-4)
        prod_win = prod[:, -self.window:, :]               # [B,10,7]
        b = prod_win - prod_win.mean(-1, keepdim=True)
        b = b / (b.norm(dim=-1, keepdim=True) + 1e-4)
        corr = torch.einsum("btcw,bwk->btck", a, b)        # [B,46,8,10]
        corr = corr.reshape(corr.shape[0], corr.shape[1], -1)
        e_corr = self.corr_embed(corr)
        e_inj = self.inj_embed(torch.cat([inj_lag_z, inj_exact_z], dim=-1))
        e_prod = self.prod_embed(prod_recent).unsqueeze(1).expand_as(e_inj)
        e_static = self._static(history, indicator, group)
        e_static_rep = e_static.unsqueeze(1).expand(-1, e_inj.size(1), -1)
        r = self.lag_mlp(torch.cat([e_inj, e_prod, e_static_rep, e_corr],
                                   dim=-1))
        lag_logits = self.score(r).squeeze(-1) + self.lag_bias  # [B,46]
        attn = lag_logits.softmax(dim=-1)
        pooled = (attn.unsqueeze(-1) * r).sum(dim=1)       # [B,dim]
        h = self.head(torch.cat([pooled, e_static], dim=1))
        short = (self.short_head(h).squeeze(-1)
                 if self.regression_heads else None)
        long = (self.long_head(h).squeeze(-1)
                if self.regression_heads else None)
        return lag_logits, short, long

    def forward(self, sequence, lag_corr, history, indicator, group,
                lag_corr_fwd=None):
        return self.forward_full(sequence, lag_corr, history, indicator,
                                 group, lag_corr_fwd)[0]
