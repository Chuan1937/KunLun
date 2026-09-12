"""Loss functions aligned with official competition metric."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """Combined loss for gate classification + conditional regression."""

    def __init__(self, w_por=0.30, w_perm=0.35, w_sw=0.35,
                 w_gate=0.50, w_joint=0.10):
        super().__init__()
        self.w_por = w_por
        self.w_perm = w_perm
        self.w_sw = w_sw
        self.w_gate = w_gate
        self.w_joint = w_joint
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')

    def forward(self, preds, targets, boundaries):
        """
        preds: dict from model output
        targets: dict with POR, PERM, SW (raw values)
        boundaries: dict with POR, PERM, SW, JOINT (0/1 masks)
        """
        losses = {}

        # Gate losses (BCE)
        for gate_name, bnd_name in [('gate_por', 'POR'), ('gate_perm', 'PERM'),
                                     ('gate_sw', 'SW'), ('gate_joint', 'JOINT')]:
            if gate_name in preds and bnd_name in boundaries:
                loss = self.bce(preds[gate_name], boundaries[bnd_name])
                # Mask invalid targets
                bnd = boundaries[bnd_name]
                valid = torch.ones_like(bnd)  # boundary labels are always valid
                losses[gate_name] = (loss * valid).mean()

        # Regression losses (only on non-boundary valid samples)
        eps = 1e-5

        # POR regression
        if 'reg_por' in preds and 'POR' in targets and 'POR' in boundaries:
            mask = (boundaries['POR'] < 0.5) & torch.isfinite(targets['POR'])
            if mask.sum() > 0:
                pred = preds['reg_por'][mask]
                true = targets['POR'][mask]
                # Metric-aligned: normalize by 0.08*(|y|+eps)
                e = (pred - true) / (0.08 * (torch.abs(true) + eps))
                losses['reg_por'] = self.smooth_l1(e, torch.zeros_like(e)).mean()

        # PERM regression (in log10 space)
        if 'reg_perm' in preds and 'PERM' in targets and 'PERM' in boundaries:
            mask = (boundaries['PERM'] < 0.5) & torch.isfinite(targets['PERM']) & (targets['PERM'] > 0)
            if mask.sum() > 0:
                pred = preds['reg_perm'][mask]
                true_log = torch.log10(torch.clamp(targets['PERM'][mask], min=eps))
                losses['reg_perm'] = self.smooth_l1(pred, true_log).mean()

        # SW regression
        if 'reg_sw' in preds and 'SW' in targets and 'SW' in boundaries:
            mask = (boundaries['SW'] < 0.5) & torch.isfinite(targets['SW'])
            if mask.sum() > 0:
                pred = preds['reg_sw'][mask]
                true = targets['SW'][mask]
                # Metric-aligned: normalize by 0.05*(|y|+eps)
                e = (pred - true) / (0.05 * (torch.abs(true) + eps))
                losses['reg_sw'] = self.smooth_l1(e, torch.zeros_like(e)).mean()

        # Weighted total
        total = (self.w_por * losses.get('reg_por', torch.tensor(0.0)) +
                 self.w_perm * losses.get('reg_perm', torch.tensor(0.0)) +
                 self.w_sw * losses.get('reg_sw', torch.tensor(0.0)) +
                 self.w_gate * (losses.get('gate_por', torch.tensor(0.0)) +
                                losses.get('gate_perm', torch.tensor(0.0)) +
                                losses.get('gate_sw', torch.tensor(0.0))) / 3.0 +
                 self.w_joint * losses.get('gate_joint', torch.tensor(0.0)))

        return total, losses
