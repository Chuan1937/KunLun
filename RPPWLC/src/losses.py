"""Loss functions for E200 pipeline.
- Gate BCE masked by target validity
- Regression in standardized log/log10 space (SmoothL1)
- Curriculum support: gate-only mode for early epochs"""
import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    """Combined loss with log-space standardized regression."""

    def __init__(self, target_stats, w_por=0.30, w_perm=0.35, w_sw=0.35,
                 w_gate=0.50, w_joint=0.10, gate_only=False,
                 focal_gate=False, focal_gamma=2.0, reg_beta=0.5):
        super().__init__()
        self.focal_gate = focal_gate
        self.focal_gamma = focal_gamma
        self.w_por = w_por
        self.w_perm = w_perm
        self.w_sw = w_sw
        self.w_gate = w_gate
        self.w_joint = w_joint
        self.gate_only = gate_only
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none', beta=reg_beta)

        # Register target stats as buffers (move with model to device)
        self.register_buffer('por_mu', torch.tensor(target_stats['por']['mu']))
        self.register_buffer('por_sigma', torch.tensor(target_stats['por']['sigma']))
        self.register_buffer('perm_mu', torch.tensor(target_stats['perm']['mu']))
        self.register_buffer('perm_sigma', torch.tensor(target_stats['perm']['sigma']))
        self.register_buffer('sw_mu', torch.tensor(target_stats['sw']['mu']))
        self.register_buffer('sw_sigma', torch.tensor(target_stats['sw']['sigma']))
        self.por_delta = target_stats.get('por_delta', 0.01)
        self.sw_delta = target_stats.get('sw_delta', 1.0)

    def forward(self, preds, targets, boundaries, valid_masks):
        """
        preds: dict from model output (reg_* in standardized log space)
        targets: dict with POR, PERM, SW (raw values)
        boundaries: dict with POR, PERM, SW, JOINT (0/1 masks)
        valid_masks: dict with POR, PERM, SW (0/1 masks)
        """
        losses = {}

        # Gate losses (BCE) - masked by valid masks
        for gate_name, bnd_name in [('gate_por', 'POR'), ('gate_perm', 'PERM'),
                                     ('gate_sw', 'SW'), ('gate_joint', 'JOINT')]:
            if gate_name in preds and bnd_name in boundaries:
                gate_logits = preds[gate_name]
                gate_targets = boundaries[bnd_name]

                if bnd_name == 'JOINT':
                    # Joint gate: valid if all three targets are valid
                    if all(t in valid_masks for t in ['POR', 'PERM', 'SW']):
                        valid = valid_masks['POR'] * valid_masks['PERM'] * valid_masks['SW']
                    else:
                        valid = torch.ones_like(gate_targets)
                else:
                    valid = valid_masks.get(bnd_name, torch.ones_like(gate_targets))

                loss = self.bce(gate_logits, gate_targets)
                if self.focal_gate:
                    prob = torch.sigmoid(gate_logits)
                    pt = torch.where(gate_targets > 0.5, prob, 1.0 - prob)
                    loss = loss * (1.0 - pt).clamp(min=0.0) ** self.focal_gamma
                n_valid = valid.sum().clamp(min=1)
                losses[gate_name] = (loss * valid).sum() / n_valid

        if self.gate_only:
            total = (self.w_gate * (losses.get('gate_por', torch.tensor(0.0)) +
                                     losses.get('gate_perm', torch.tensor(0.0)) +
                                     losses.get('gate_sw', torch.tensor(0.0))) / 3.0 +
                     self.w_joint * losses.get('gate_joint', torch.tensor(0.0)))
            return total, losses

        # Regression losses in standardized log space
        # POR: z = log(POR + delta), z' = (z - mu) / sigma
        if 'reg_por' in preds and 'POR' in targets and 'POR' in boundaries and 'POR' in valid_masks:
            mask = (boundaries['POR'] < 0.5) & (valid_masks['POR'] > 0.5)
            if mask.sum() > 0:
                raw = torch.clamp(targets['POR'][mask], min=1e-6)
                z = torch.log(raw + self.por_delta)
                z_std = (z - self.por_mu) / self.por_sigma
                pred_std = preds['reg_por'][mask]
                losses['reg_por'] = self.smooth_l1(pred_std, z_std).mean()

        # PERM: z = log10(PERM), z' = (z - mu) / sigma
        if 'reg_perm' in preds and 'PERM' in targets and 'PERM' in boundaries and 'PERM' in valid_masks:
            mask = (boundaries['PERM'] < 0.5) & (valid_masks['PERM'] > 0.5)
            if mask.sum() > 0:
                raw = torch.clamp(targets['PERM'][mask], min=1e-6)
                z = torch.log10(raw)
                z_std = (z - self.perm_mu) / self.perm_sigma
                pred_std = preds['reg_perm'][mask]
                losses['reg_perm'] = self.smooth_l1(pred_std, z_std).mean()

        # SW: z = log(SW + delta), z' = (z - mu) / sigma
        if 'reg_sw' in preds and 'SW' in targets and 'SW' in boundaries and 'SW' in valid_masks:
            mask = (boundaries['SW'] < 0.5) & (valid_masks['SW'] > 0.5)
            if mask.sum() > 0:
                raw = torch.clamp(targets['SW'][mask], min=1e-6)
                z = torch.log(raw + self.sw_delta)
                z_std = (z - self.sw_mu) / self.sw_sigma
                pred_std = preds['reg_sw'][mask]
                losses['reg_sw'] = self.smooth_l1(pred_std, z_std).mean()

        # Weighted total
        total = (self.w_por * losses.get('reg_por', torch.tensor(0.0)) +
                 self.w_perm * losses.get('reg_perm', torch.tensor(0.0)) +
                 self.w_sw * losses.get('reg_sw', torch.tensor(0.0)) +
                 self.w_gate * (losses.get('gate_por', torch.tensor(0.0)) +
                                losses.get('gate_perm', torch.tensor(0.0)) +
                                losses.get('gate_sw', torch.tensor(0.0))) / 3.0 +
                 self.w_joint * losses.get('gate_joint', torch.tensor(0.0)))

        return total, losses
