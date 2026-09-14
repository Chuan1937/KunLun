"""Sliding window inference for full well prediction."""
import numpy as np
import torch
from tqdm import tqdm


@torch.no_grad()
def infer_well(model, well_data, channel_names, window=2048, stride=512,
               device='cuda', use_amp=True, extra_keys=()):
    """Run sliding window inference on a full well.
    
    Args:
        model: trained model
        well_data: dict from preprocessing (channels, depth, etc.)
        channel_names: list of channel names
        window: window size
        stride: stride (overlap = window - stride)
        device: torch device
    
    Returns:
        dict with gate probabilities and regression predictions (numpy)
    """
    model.eval()
    channels = well_data['channels']
    N = len(well_data['depth'])

    # Build full input [C, N]
    ch_list = []
    for ch_name in channel_names:
        if ch_name in channels:
            ch_list.append(channels[ch_name])
        else:
            ch_list.append(np.zeros(N, dtype=np.float32))
    x_full = np.stack(ch_list, axis=0)  # [C, N]
    x_tensor = torch.from_numpy(x_full).unsqueeze(0).to(device)  # [1, C, N]

    # Sliding window with weighted averaging
    # Use Hann window for center weighting
    weight = np.zeros(N, dtype=np.float32)
    accum = np.zeros(N, dtype=np.float32)

    # Output accumulators
    base_keys = ['gate_por', 'gate_perm', 'gate_sw', 'gate_joint',
                 'reg_por', 'reg_perm', 'reg_sw']
    extra_keys = list(extra_keys)
    outputs = {k: np.zeros(N, dtype=np.float32) for k in base_keys}
    extra_outs = {k: None for k in extra_keys}

    def _accumulate(preds, start, end, actual_len):
        w = hann[:actual_len]
        for k in base_keys:
            val = preds[k][0, :actual_len].detach().cpu().float().numpy()
            outputs[k][start:end] += val * w
        for k in extra_keys:
            if extra_outs[k] is None:
                extra_outs[k] = np.zeros((preds[k].shape[1], N), dtype=np.float32)
            val = preds[k][0, :, :actual_len].detach().cpu().float().numpy()
            extra_outs[k][:, start:end] += val * w

    # Hann window for blending
    hann = np.hanning(window).astype(np.float32)
    # Ensure no zero weights
    hann = np.maximum(hann, 0.01)

    num_windows = 0
    for start in range(0, max(1, N - window + 1), stride):
        end = min(start + window, N)
        actual_len = end - start

        # Pad if needed
        if actual_len < window:
            pad = window - actual_len
            x_chunk = torch.nn.functional.pad(
                x_tensor[:, :, start:end], (0, pad), mode='replicate')
        else:
            x_chunk = x_tensor[:, :, start:end]

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            preds = model(x_chunk)

        w = hann[:actual_len]
        _accumulate(preds, start, end, actual_len)
        accum[start:end] += w
        num_windows += 1

    # Handle remaining
    if N > num_windows * stride:
        start = max(0, N - window)
        end = N
        actual_len = end - start
        x_chunk = x_tensor[:, :, start:end]
        if actual_len < window:
            pad = window - actual_len
            x_chunk = torch.nn.functional.pad(x_chunk, (0, pad), mode='replicate')

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            preds = model(x_chunk)

        w = hann[:actual_len]
        _accumulate(preds, start, end, actual_len)
        accum[start:end] += w

    # Normalize
    accum = np.maximum(accum, 1e-8)
    for k in outputs:
        outputs[k] /= accum
    for k, v in extra_outs.items():
        outputs[k] = (v / accum[None, :]).astype(np.float32) if v is not None else None

    # Apply sigmoid to gate outputs
    for g in ['gate_por', 'gate_perm', 'gate_sw', 'gate_joint']:
        outputs[g] = 1.0 / (1.0 + np.exp(-np.clip(outputs[g], -20, 20)))

    return outputs


def infer_well_ensemble(models, well_data, channel_names, window=2048,
                        stride=512, device='cuda', use_amp=True):
    """Average predictions from multiple fold models."""
    all_outputs = None
    for model in models:
        out = infer_well(model, well_data, channel_names, window, stride, device, use_amp)
        if all_outputs is None:
            all_outputs = {k: v.copy() for k, v in out.items()}
        else:
            for k in all_outputs:
                all_outputs[k] += v
    for k in all_outputs:
        all_outputs[k] /= len(models)
    return all_outputs
