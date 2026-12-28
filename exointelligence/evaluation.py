import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, brier_score_loss, log_loss, accuracy_score,
)


class MonotoneCalibration:
    """Positive-slope sigmoid of raw score, fit only on calibration group."""
    def fit(self, scores, labels):
        scores = np.asarray(scores, dtype=float)
        self.center = float(scores.mean())
        self.scale = max(float(scores.std()), 1e-8)
        x = (scores - self.center) / self.scale
        def objective(parameters):
            slope, bias = parameters
            logits = np.exp(slope) * x + bias
            return np.mean(np.logaddexp(0, logits) - labels * logits) + 1e-4 * slope ** 2
        result = minimize(objective, [0., 0.], method="L-BFGS-B",
                          bounds=[(-12, 6), (-20, 20)])
        if not result.success:
            raise ValueError(f"Calibration failed: {result.message}")
        self.log_slope, self.bias = result.x
        return self

    def predict(self, scores):
        return expit(np.exp(self.log_slope) * (np.asarray(scores) - self.center) / self.scale + self.bias)


def threshold_at_fpr(scores, labels, target):
    """Lowest threshold satisfying the validation FPR constraint; ties are atomic."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    negatives = scores[labels == 0]
    if len(negatives) == 0:
        raise ValueError("Validation requires negatives")
    candidates = np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)]
    valid = [t for t in candidates if np.mean(negatives >= t) <= target]
    return float(min(valid))


def metrics(y, raw, probability, threshold):
    y, raw, probability = map(np.asarray, (y, raw, probability))
    if len(np.unique(y)) != 2:
        raise ValueError("Both classes required")
    pred = probability >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    operating = raw >= threshold
    reliability = []
    for lo, hi in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
        mask = (probability >= lo) & ((probability < hi) if hi < 1 else (probability <= hi))
        if mask.any():
            reliability.append({"low": float(lo), "high": float(hi), "n": int(mask.sum()),
                                "mean_probability": float(probability[mask].mean()),
                                "positive_fraction": float(y[mask].mean())})
    return {"n": len(y), "positive": int(y.sum()), "AP": average_precision_score(y, raw),
            "ROC_AUC": roc_auc_score(y, raw), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "F1": f1_score(y, pred, zero_division=0),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "FPR": float(fp / (tn + fp)),
            "brier": brier_score_loss(y, probability), "log_loss": log_loss(y, probability, labels=[0, 1]),
            "reliability": reliability, "raw_threshold": float(threshold),
            "operating_recall": float(operating[y == 1].mean()),
            "operating_FPR": float(operating[y == 0].mean()),
            "operating_precision": precision_score(y, operating, zero_division=0)}


def bootstrap_ap(y, scores, groups, replicates, seed):
    """Paired group bootstrap, identical resamples for every model."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    blocks = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in scores}
    invalid = 0
    for _ in range(replicates):
        index = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        if len(np.unique(y[index])) < 2:
            invalid += 1
            continue
        for name, score in scores.items():
            draws[name].append(average_precision_score(y[index], np.asarray(score)[index]))
    def interval(values):
        return np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None
    pairs = {}
    for i, name in enumerate(scores):
        for baseline in list(scores)[:i]:
            pairs[f"{name} minus {baseline}"] = interval(np.asarray(draws[name]) - np.asarray(draws[baseline]))
    return {"replicates": replicates, "undefined": invalid,
            "AP_CI95": {name: interval(values) for name, values in draws.items()},
            "paired_AP_difference_CI95": pairs}
