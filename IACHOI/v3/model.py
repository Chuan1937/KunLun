"""Small two-stream temporal Transformer with explicit 0..45-day lag profile."""
import torch
from torch import nn
import torch.nn.functional as F


class DualStreamLagTransformer(nn.Module):
    def __init__(self, dim=96, heads=4, depth=2, dropout=0.10, patches=None,
                 forward_profile=False, profiles_in_model=True, lookahead=45,
                 regression_heads=False):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.forward_profile = bool(forward_profile)
        self.profiles_in_model = bool(profiles_in_model)
        self.lookahead = int(lookahead)
        if patches is None:
            patches = (96 + self.lookahead) // 8
        self.patches = int(patches)
        self.inj_patch = nn.Conv1d(8, dim, kernel_size=8, stride=8)
        self.prod_patch = nn.Conv1d(10, dim, kernel_size=8, stride=8)
        self.positional = nn.Parameter(torch.randn(1, patches, dim) * 0.02)
        layer_args = dict(d_model=dim, nhead=heads, dim_feedforward=dim * 3,
                          batch_first=True, dropout=dropout, norm_first=True)
        self.inj_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer_args), num_layers=depth)
        self.prod_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer_args), num_layers=depth)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                                batch_first=True)
        self.indicator = nn.Embedding(5, dim)
        self.group = nn.Embedding(2048, dim)
        self.history = nn.Sequential(nn.Linear(7, dim), nn.GELU(),
                                     nn.LayerNorm(dim))
        self.lag = nn.Sequential(nn.LayerNorm(46), nn.Linear(46, dim),
                                 nn.GELU(), nn.Linear(dim, dim))
        if self.forward_profile:
            self.lag_fwd = nn.Sequential(nn.LayerNorm(46), nn.Linear(46, dim),
                                         nn.GELU(), nn.Linear(dim, dim))
            self.lag_fwd_scale = nn.Parameter(torch.tensor(0.5))
        self.query_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.regression_heads = bool(regression_heads)
        self.output = nn.Sequential(nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, 46))
        if self.regression_heads:
            self.short_head = nn.Sequential(
                nn.LayerNorm(dim * 3), nn.Linear(dim * 3, dim), nn.GELU(),
                nn.Linear(dim, 1))
            self.long_head = nn.Sequential(
                nn.LayerNorm(dim * 3), nn.Linear(dim * 3, dim), nn.GELU(),
                nn.Linear(dim, 1))

    @staticmethod
    def _patch_padding(mask_times):
        """[B, L] bool validity per day -> [B, P] key_padding_mask (True = ignore)."""
        b, length = mask_times.shape
        p = length // 8
        padded = mask_times[:, :p * 8].reshape(b, p, 8).any(dim=2)
        pad = ~padded
        # never mask every key: softmax would be all -inf
        all_pad = pad.all(dim=1, keepdim=True)
        return pad & ~all_pad

    @staticmethod
    def _torch_lag_profile(sequence, indicator, j0, j1, min_mass=8):
        """Batched mask-weighted 46-lag correlation on the sequence device.

        sequence [B,S,18]; indicator [B] long. Returns [B,46] float32.
        """
        b, s, _ = sequence.shape
        device = sequence.device
        lag = torch.arange(46, device=device)
        y_idx = torch.arange(int(j0), int(j1) + 1, device=device)
        inj_idx = (y_idx.unsqueeze(0) - lag.unsqueeze(1)).long()  # [46,W]
        x = sequence[:, :, 0]                                   # [B,S]
        ind = indicator.long().view(b, 1, 1).expand(b, s, 1)
        y = sequence.gather(2, (4 + ind)).squeeze(2)            # [B,S]
        vx_all = sequence[:, :, 9]
        vy_all = sequence.gather(2, (13 + ind)).squeeze(2)      # [B,S]
        xa = x[:, inj_idx]                                      # [B,46,W]
        ya = y[:, y_idx].unsqueeze(1)                           # [B,1,W]
        vx = vx_all[:, inj_idx]
        vy = vy_all[:, y_idx].unsqueeze(1)
        valid = vx * vy
        mass = valid.sum(-1)
        denom_n = mass.clamp(min=1.0)
        mx = (xa * valid).sum(-1) / denom_n
        my = (ya * valid).sum(-1) / denom_n
        x0 = (xa - mx.unsqueeze(-1)) * valid
        y0 = (ya - my.unsqueeze(-1)) * valid
        num = (x0 * y0).sum(-1)
        den = ((x0 * x0).sum(-1) * (y0 * y0).sum(-1)).sqrt() + 1e-6
        corr = num / den
        return torch.where(mass >= min_mass, corr,
                           torch.zeros_like(corr))

    def _joint(self, sequence, lag_corr, history, indicator, group,
               lag_corr_fwd=None):
        if sequence.ndim != 3 or sequence.size(2) != 18:
            raise ValueError("Expected [batch,seq,18] raw values plus masks")
        if sequence.size(1) < self.patches * 8:
            raise ValueError("Sequence shorter than patch grid")
        if self.profiles_in_model and lag_corr is None:
            lag_corr = self._torch_lag_profile(sequence, indicator, 64, 95)
            if self.forward_profile:
                lag_corr_fwd = self._torch_lag_profile(
                    sequence, indicator, 96, 96 + self.lookahead - 1)
        inj_cols = [0, 1, 2, 3, 9, 10, 11, 12]
        prod_cols = [4, 5, 6, 7, 8, 13, 14, 15, 16, 17]
        inj = self.inj_patch(sequence[:, :, inj_cols].transpose(1, 2)).transpose(1, 2)
        prod = self.prod_patch(sequence[:, :, prod_cols].transpose(1, 2)).transpose(1, 2)
        inj_pad = self._patch_padding(sequence[:, :, 9:13].sum(-1) > 0)
        prod_pad = self._patch_padding(sequence[:, :, 13:18].sum(-1) > 0)
        inj = self.inj_encoder(inj + self.positional,
                               src_key_padding_mask=inj_pad)
        prod = self.prod_encoder(prod + self.positional,
                                 src_key_padding_mask=prod_pad)
        cross, _ = self.cross_attn(prod, inj, inj, need_weights=False,
                                   key_padding_mask=inj_pad)
        joint = prod + cross
        query = (self.indicator(indicator) + self.group(group) +
                 self.history(history) + self.lag(lag_corr)).unsqueeze(1)
        if self.forward_profile and lag_corr_fwd is not None:
            query = query + self.lag_fwd_scale * self.lag_fwd(
                lag_corr_fwd).unsqueeze(1)
        attended, _ = self.query_attention(query, joint, joint,
                                           need_weights=False,
                                           key_padding_mask=prod_pad)
        h = torch.cat([attended[:, 0], joint.mean(1), query[:, 0]], dim=1)
        return self.output(h), h

    def forward(self, sequence, lag_corr, history, indicator, group,
                lag_corr_fwd=None):
        """sequence [B,S,18]; lag_corr [B,46] or None (computed here); [B,46]."""
        logits, _ = self._joint(sequence, lag_corr, history, indicator, group,
                                lag_corr_fwd)
        return logits

    def forward_full(self, sequence, lag_corr, history, indicator, group,
                     lag_corr_fwd=None):
        """Returns (logits, short_pred, long_pred); regressors may be None."""
        logits, h = self._joint(sequence, lag_corr, history, indicator, group,
                                lag_corr_fwd)
        short = self.short_head(h).squeeze(-1) if self.regression_heads else None
        long = self.long_head(h).squeeze(-1) if self.regression_heads else None
        return logits, short, long


def ordinal_loss(logits, target, short_weight=0.5, ordinal_weight=0.15):
    """Categorical posterior loss + short/long auxiliary + ordinal expectation."""
    ce = F.cross_entropy(logits, target.long())
    p = logits.softmax(dim=-1)
    p_short = p[:, :4].sum(1).clamp(1e-5, 1 - 1e-5)
    binary = F.binary_cross_entropy(p_short, (target <= 3).float())
    index = torch.arange(46, device=logits.device).float()
    mae = ((p * (index[None, :] - target[:, None]).abs()).sum(1) / 45).mean()
    return ce + short_weight * binary + ordinal_weight * mae


def multitask_loss(logits, short_pred, long_pred, target, short_weight=0.5,
                   ordinal_weight=0.15, reg_weight=1.0):
    """Posterior loss plus task-specific short/long L1 regressors.

    The short regressor is trained only on true short rows and the long
    regressor only on true long rows, mirroring the proven V2 three-head
    protocol. Targets are labels before the fold origin only.
    """
    loss = ordinal_loss(logits, target, short_weight=short_weight,
                        ordinal_weight=ordinal_weight)
    if short_pred is None or long_pred is None:
        return loss
    short_mask = target <= 3
    if short_mask.any():
        loss = loss + reg_weight * F.l1_loss(
            short_pred[short_mask], target[short_mask].float()) / 45.0
    if (~short_mask).any():
        loss = loss + reg_weight * F.l1_loss(
            long_pred[~short_mask], target[~short_mask].float()) / 45.0
    return loss
