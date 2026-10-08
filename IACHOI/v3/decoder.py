"""46-class posterior -> 0..45 optimal score-oriented actions.

Expected utility is an approximation, not an exact optimizer for the clipped
competition metric. Adjust bias ONLY on calibration windows; never audit.
"""
import numpy as np


def calibrate_short_logodds(posterior, bias=0.0):
    q = np.asarray(posterior, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 46 or not np.isfinite(q).all():
        raise ValueError("Expected finite [N,46] posterior")
    if (q < 0).any() or (q.sum(axis=1) <= 0).any():
        raise ValueError("Posterior must be nonnegative with positive row sums")
    q = q / q.sum(axis=1, keepdims=True)
    old = np.clip(q[:, :4].sum(axis=1), 1e-7, 1 - 1e-7)
    ratio = np.exp(np.clip(float(bias), -8, 8))
    new = old * ratio / (1 - old + old * ratio)
    p = np.empty_like(q)
    p[:, :4] = q[:, :4] * (new / old)[:, None]
    p[:, 4:] = q[:, 4:] * ((1 - new) / (1 - old))[:, None]
    return p / p.sum(axis=1, keepdims=True)


def utility_matrix(posterior, prior_short=0.48, bias=0.0):
    q = calibrate_short_logodds(posterior, bias)
    prior = float(np.clip(prior_short, 0.1, 0.9))
    classes = np.arange(46)
    actions = classes[:, None]
    true = classes[None, :]
    seg_match = (actions <= 3) == (true <= 3)
    # Exact contest segment component, approximate MAE components.
    rewards = 60 * seg_match.astype(float)
    rewards[:, :4] -= (9.0 / prior) * np.abs(actions - true)[:, :4]
    rewards[:, 4:] -= (0.2 / (1.0 - prior)) * np.abs(actions - true)[:, 4:]
    return q @ rewards.T


def decide(posterior, prior_short=0.48, bias=0.0):
    return utility_matrix(posterior, prior_short=prior_short,
                          bias=bias).argmax(axis=1).astype(np.int16)


def decide_em(posterior, prior_short=0.48, bias=0.0, iters=8):
    """Self-consistent expected-score decoder.

    The contest score normalizes short/long MAE by the *true* number of
    short/long rows. With unlabeled test data the best available estimate is
    the model's own expected count ``sum_i P_i(short)``. We iterate that
    estimate (EM style): decisions change the expected counts only through the
    posterior, which is fixed, so we recompute the effective prior each round
    and stop when it stabilizes. No hidden labels are used.
    """
    q = calibrate_short_logodds(posterior, bias)
    prior = float(np.clip(prior_short, 0.1, 0.9))
    actions = None
    for _ in range(max(1, int(iters))):
        p_short = float(np.clip(q[:, :4].sum(axis=1).mean(), 0.05, 0.95))
        if abs(p_short - prior) < 1e-4:
            prior = p_short
            break
        prior = p_short
    actions = utility_matrix(q, prior_short=prior, bias=0.0).argmax(
        axis=1).astype(np.int16)
    return actions, float(prior)


def select_bias(labels, posterior, prior_short, metric, decision=None):
    """Called only on calibration (NOT audit) predictions and labels."""
    if decision is None:
        decision = decide
    options = {}
    for bias in (-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0):
        result = metric(labels, decision(posterior, prior_short, bias))
        options[bias] = float(result["score"])
    best = max(options, key=lambda b: options[b])
    return dict(bias=float(best),
                calibration_score=options[best],
                scores={str(k): v for k, v in options.items()})


def em_decision(posterior, prior_short=0.48, bias=0.0):
    """Adapter so select_bias can evaluate the self-consistent decoder."""
    return decide_em(posterior, prior_short=prior_short, bias=bias)[0]
