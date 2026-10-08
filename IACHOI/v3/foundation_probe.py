"""Frozen foundation-model smoke/probe; no weight downloads in unit tests.

Time-MoE officially exposes univariate float sequence generate(); MOMENT exposes
multivariate representation via MOMENTPipeline embedding task. Neither directly
predicts OPTIMAL_LAG_DAYS, so these probes are NOT competition submissions.

Run from IACHOI root, in a compatible isolated environment:
  python -m v3.foundation_probe timemoe --trust-remote-code --device cuda
  python -m v3.foundation_probe moment --device cuda
"""
import argparse
import numpy as np
import torch


def visible_probe_inputs(sequence, channel=0, horizon=7):
    """Build past-only foundation context and compare with visible future RAW.

    sequence [B,128,18] from LagDataset; t at index 95, visible post-t
    measurements only in bidirectional mode. No target lag labels needed.
    """
    if sequence.ndim != 3 or sequence.shape[1:] != (128, 18):
        raise ValueError("Expected [B,128,18]")
    if horizon < 1 or horizon > 32 or channel < 0 or channel > 8:
        raise ValueError("Invalid horizon/channel")
    ctx = sequence[:, :96, channel]
    ctx_mask = sequence[:, :96, 9+channel] > 0.5
    future = sequence[:, 96:96+horizon, channel]
    future_mask = sequence[:, 96:96+horizon, 9+channel] > 0.5
    if not np.asarray(future_mask).any():
        raise ValueError("Future RAW unavailable; cannot calculate surprise")
    return ctx, ctx_mask, future, future_mask


def normalize_context(values, masks):
    x = torch.as_tensor(values, dtype=torch.float32)
    m = torch.as_tensor(masks, dtype=torch.bool)
    n = m.sum(-1, keepdim=True).clamp_min(1)
    means = (torch.where(m, x, 0.0)).sum(-1, keepdim=True) / n
    v = (torch.where(m, x-means, 0.0) ** 2).sum(-1, keepdim=True) / n
    scale = v.clamp_min(1e-4).sqrt()
    filled = torch.where(m, x, means)
    return (filled-means)/scale, means, scale


@torch.inference_mode()
def timemoe_surprise(model, sequence, *, channel=0, horizon=7, device="cpu"):
    x, xm, future, fm = visible_probe_inputs(sequence, channel, horizon)
    normed, mean, scale = normalize_context(x, xm)
    output = model.generate(normed.to(device), max_new_tokens=horizon)
    if output.ndim != 2 or output.shape[1] < horizon:
        raise RuntimeError("Time-MoE did not return enough scalar predictions")
    predicted = output[:, -horizon:].detach().cpu() * scale + mean
    observed = torch.as_tensor(future)
    mask = torch.as_tensor(fm, dtype=torch.bool)
    mae = torch.where(mask, (predicted-observed).abs(), 0.).sum(-1) / mask.sum(-1).clamp_min(1)
    residual = torch.where(mask, predicted-observed, 0.).sum(-1) / mask.sum(-1).clamp_min(1)
    return torch.stack((mae, residual), dim=1).numpy()


@torch.inference_mode()
def moment_embedding(model, sequence, *, device="cpu"):
    x = torch.as_tensor(sequence[:, :, :9], dtype=torch.float32)
    mask = torch.as_tensor(sequence[:, :, 9:18] > 0.5)
    valid_time = mask.any(-1).float()
    # MOMENT-1 expects length 512; left pad real 128-day input, masked pad.
    padded = torch.nn.functional.pad(x.transpose(1,2), (384,0)).to(device)
    padded_mask = torch.nn.functional.pad(valid_time, (384,0)).to(device)
    outputs = model(x_enc=padded, input_mask=padded_mask)
    embeddings = getattr(outputs, "embeddings", None)
    if embeddings is None or embeddings.shape[0] != len(sequence):
        raise RuntimeError("MOMENT did not return sample-aligned embeddings")
    return embeddings.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("moment", "timemoe"))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    # Only a smoke test: this is not a trained or validated classifier.
    fake = np.zeros((2,128,18), np.float32)
    fake[:, :, :9] = np.random.default_rng(42).normal(size=(2,128,9))
    fake[:, :, 9:] = 1.0
    if args.model == "moment":
        try:
            from momentfm import MOMENTPipeline
        except ImportError as e:
            raise SystemExit("Install momentfm in separate environment") from e
        model = MOMENTPipeline.from_pretrained(
            args.checkpoint or "AutonLab/MOMENT-1-small",
            model_kwargs={"task_name": "embedding"})
        model.init()
        model = model.to(args.device).eval()
        emb = moment_embedding(model, fake, device=args.device)
        print("MOMENT embeddings", emb.shape)
    else:
        if not args.trust_remote_code:
            raise SystemExit("Time-MoE requires explicit --trust-remote-code. "
                             "Review source/revision first.")
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as e:
            raise SystemExit("Install compatible transformers==4.40.1 first") from e
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint or "Maple728/TimeMoE-50M",
            trust_remote_code=True, device_map=args.device)
        model.eval()
        surprise = timemoe_surprise(model, fake, channel=0, device=args.device)
        print("Time-MoE forecast-surprise", surprise.shape)
    print("Checkpoint loaded; NOT evidence of higher lag-classification score.")


if __name__ == "__main__":
    main()
