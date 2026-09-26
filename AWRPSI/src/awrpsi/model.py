"""Model zoo, feature conditioning and the saved-artifact contract.

Only a handful of independent fault events exist (11 annotations over 8 boilers),
so the bias here is deliberately conservative: shallow gradient boosting, a
strongly regularised linear model, and a small GPU MLP whose non-linear
inductive bias differs from both.  Their **rank** predictions are averaged,
which is what the decision threshold later consumes.

Everything needed at inference time lives in a single joblib artifact written by
:func:`save_artifact` and read back by :func:`load_artifact`; the predictor never
imports this module's training helpers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RANDOM_STATE = 20260926


# ---------------------------------------------------------------------------
# feature conditioning
# ---------------------------------------------------------------------------
class Winsorizer:
    """Per-feature quantile clipping with a constant fallback.

    Regimes outside the training period can produce absurd z-scores; clipping to
    the training quantiles keeps a single unseen slice from dominating a rank.
    """

    def __init__(self, lower_q: float = 0.001, upper_q: float = 0.999) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.lo_: np.ndarray | None = None
        self.hi_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Winsorizer":
        x = np.asarray(x, dtype=np.float64)
        self.lo_ = np.nanquantile(x, self.lower_q, axis=0)
        self.hi_ = np.nanquantile(x, self.upper_q, axis=0)
        self.lo_ = np.where(np.isfinite(self.lo_), self.lo_, -1.0)
        self.hi_ = np.where(np.isfinite(self.hi_), self.hi_, 1.0)
        self.hi_ = np.maximum(self.hi_, self.lo_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.lo_ is None or self.hi_ is None:
            raise RuntimeError("Winsorizer.transform called before fit")
        return np.clip(np.asarray(x, dtype=np.float64), self.lo_, self.hi_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def to_dict(self) -> dict:
        return {"lower_q": self.lower_q, "upper_q": self.upper_q, "lo": self.lo_, "hi": self.hi_}

    @classmethod
    def from_dict(cls, payload: dict) -> "Winsorizer":
        obj = cls(payload["lower_q"], payload["upper_q"])
        obj.lo_ = np.asarray(payload["lo"], dtype=np.float64)
        obj.hi_ = np.asarray(payload["hi"], dtype=np.float64)
        return obj


# ---------------------------------------------------------------------------
# individual learners
# ---------------------------------------------------------------------------
def make_gbm(
    seed: int = RANDOM_STATE,
    n_estimators: int = 300,
    num_leaves: int = 7,
    max_bin: int = 63,
    n_jobs: int = 8,
):
    """Shallow, heavily regularised LightGBM suited to ~170 positive windows.

    ``max_bin`` is cut to 63 and ``feature_pre_filter`` disabled: with a few
    hundred positives the fine-grained histogram buys nothing and costs roughly
    an order of magnitude in fit time across the LODO folds.
    """
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=num_leaves,
        min_child_samples=40,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        max_depth=4,
        max_bin=max_bin,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )


def make_logreg(seed: int = RANDOM_STATE, c: float = 0.05):
    """L2 logistic regression on standardised, winsorised features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def make_mlp(hidden: tuple[int, ...] = (64, 32), seed: int = RANDOM_STATE, epochs: int = 400):
    """Small MLP trained on the GPU when one is available.

    With a few hundred positives a wide net memorises instantly, so the net is
    kept narrow, heavily weight-decayed, and early-stopped on a random split.
    """
    import torch
    from torch import nn

    class TorchMLP:
        """sklearn-style wrapper so it can be averaged with the other members."""

        def __init__(self) -> None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.scaler_mean_: np.ndarray | None = None
            self.scaler_std_: np.ndarray | None = None
            self.net: nn.Module | None = None
            self.input_dim_: int | None = None

        # -- sklearn-ish API
        def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "TorchMLP":
            x = np.asarray(x, dtype=np.float32)
            y = np.asarray(y, dtype=np.float32)
            self.input_dim_ = x.shape[1]
            self.scaler_mean_ = x.mean(axis=0)
            self.scaler_std_ = x.std(axis=0)
            self.scaler_std_[self.scaler_std_ < 1e-6] = 1.0
            xs = torch.from_numpy((x - self.scaler_mean_) / self.scaler_std_).to(self.device)
            ys = torch.from_numpy(y).to(self.device)

            torch.manual_seed(seed)
            np.random.seed(seed)
            if sample_weight is not None:
                w = torch.from_numpy(np.asarray(sample_weight, dtype=np.float32)).to(self.device)
            layers: list[nn.Module] = []
            prev = self.input_dim_
            for width in hidden:
                layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(0.30)]
                prev = width
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers).to(self.device)

            # stratified-ish random split for early stopping
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(xs))
            cut = max(32, int(0.2 * len(xs)))
            val_idx = torch.from_numpy(np.ascontiguousarray(order[:cut])).to(self.device)
            tr_idx = torch.from_numpy(np.ascontiguousarray(order[cut:])).to(self.device)

            optimiser = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=1e-2)
            pos_weight = torch.tensor(
                [max(1.0, (len(ys) - ys.sum()) / max(ys.sum(), 1.0))], device=self.device
            )
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            xv, yv = xs[val_idx], ys[val_idx]

            best_state, best_val, patience = None, float("inf"), 0
            batch = 512
            for _ in range(epochs):
                self.net.train()
                perm = tr_idx[torch.randperm(len(tr_idx)).to(self.device)]
                for lo in range(0, len(perm), batch):
                    idx = perm[lo : lo + batch]
                    optimiser.zero_grad()
                    if sample_weight is not None:
                        loss = loss_fn(self.net(xs[idx]).squeeze(-1), ys[idx], weight=w[idx])
                    else:
                        loss = loss_fn(self.net(xs[idx]).squeeze(-1), ys[idx])
                    loss.backward()
                    optimiser.step()
                self.net.eval()
                with torch.no_grad():
                    val = loss_fn(self.net(xv).squeeze(-1), yv).item()
                if val < best_val - 1e-4:
                    best_val, patience = val, 0
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                else:
                    patience += 1
                    if patience >= 40:
                        break
            if best_state is not None:
                self.net.load_state_dict(best_state)
            return self

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            import torch

            if self.net is None:
                raise RuntimeError("TorchMLP.predict_proba called before fit")
            xs = (np.asarray(x, dtype=np.float32) - self.scaler_mean_) / self.scaler_std_
            tensor = torch.from_numpy(xs).to(self.device)
            self.net.eval()
            probs: list[np.ndarray] = []
            with torch.no_grad():
                for lo in range(0, len(tensor), 4096):
                    logits = self.net(tensor[lo : lo + 4096]).squeeze(-1)
                    probs.append(torch.sigmoid(logits).cpu().numpy())
            positive = np.concatenate(probs).astype(np.float64)
            return np.column_stack([1.0 - positive, positive])

        # -- persistence
        def get_params(self, deep: bool = True) -> dict:
            return {"hidden": hidden, "seed": seed, "epochs": epochs}

        def __getstate__(self) -> dict:
            return {
                "hidden": hidden,
                "seed": seed,
                "epochs": epochs,
                "device": str(self.device),
                "scaler_mean": self.scaler_mean_,
                "scaler_std": self.scaler_std_,
                "input_dim": self.input_dim_,
                "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()} if self.net else None,
            }

        def __setstate__(self, state: dict) -> None:
            from torch import nn

            self.device = torch.device(state["device"])
            self.scaler_mean_ = state["scaler_mean"]
            self.scaler_std_ = state["scaler_std"]
            self.input_dim_ = state["input_dim"]
            layers: list[nn.Module] = []
            prev = self.input_dim_
            for width in state["hidden"]:
                layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(0.30)]
                prev = width
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers).to(self.device)
            if state["state_dict"] is not None:
                self.net.load_state_dict(state["state_dict"])

    return TorchMLP()


# ---------------------------------------------------------------------------
# ensemble
# ---------------------------------------------------------------------------
def rank_normalise(scores: np.ndarray) -> np.ndarray:
    """Map scores to (0, 1) by rank; makes heterogeneous members comparable."""
    from scipy.stats import rankdata

    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 1:
        return np.ones(1)
    return (rankdata(scores) - 0.5) / scores.size


@dataclass
class RiskEnsemble:
    """Rank-average of heterogeneous members over a shared feature matrix."""

    feature_names: list[str]
    members: list[tuple[str, object]] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    winsorizer_: Winsorizer | None = None

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        builders: dict | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> "RiskEnsemble":
        self.winsorizer_ = Winsorizer().fit(x)
        xs = self.winsorizer_.transform(x)
        self.members = []
        for name, builder in (builders or default_builders()).items():
            model = builder()
            self._fit_member(model, xs, y, sample_weight)
            self.members.append((name, model))
        self.weights = {name: 1.0 for name, _ in self.members}
        return self

    @staticmethod
    def _fit_member(model, xs: np.ndarray, y: np.ndarray, sample_weight) -> None:
        """Fit one member, passing weights only where the learner accepts them.

        sklearn pipelines expose ``steps``; the torch wrapper does not, so it
        takes the weights through its own argument.
        """
        if hasattr(model, "steps"):
            model.fit(xs, y, clf__sample_weight=sample_weight)
        elif sample_weight is not None and hasattr(model, "fit_weighted"):
            model.fit_weighted(xs, y, sample_weight)
        else:
            model.fit(xs, y)

    def predict_rank(self, x: np.ndarray) -> np.ndarray:
        if self.winsorizer_ is None:
            raise RuntimeError("RiskEnsemble.predict_rank called before fit")
        xs = self.winsorizer_.transform(x)
        total = np.zeros(xs.shape[0], dtype=np.float64)
        wsum = 0.0
        for name, model in self.members:
            w = self.weights.get(name, 1.0)
            if w == 0.0:
                continue
            total += w * rank_normalise(model.predict_proba(xs)[:, 1])
            wsum += w
        return total / max(wsum, 1e-9)

    def member_scores(self, x: np.ndarray) -> dict[str, np.ndarray]:
        xs = self.winsorizer_.transform(x)
        return {name: model.predict_proba(xs)[:, 1] for name, model in self.members}


def default_builders(seed: int = RANDOM_STATE) -> dict:
    return {
        "gbm": lambda: make_gbm(seed=seed),
        "logreg": lambda: make_logreg(seed=seed),
        "mlp": lambda: make_mlp(seed=seed),
    }


# ---------------------------------------------------------------------------
# artifact
# ---------------------------------------------------------------------------
def save_artifact(path: str | Path, payload: dict) -> None:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path, compress=3)


def load_artifact(path: str | Path) -> dict:
    import joblib

    return joblib.load(path)


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
