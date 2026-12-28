"""Recompute test metrics directly from the per-target scores, without sklearn."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = {"cnn", "fusion", "lightgbm", "logistic", "physical", "prevalence"}


def compare(value, reference):
    if value is None or reference is None:
        if value is not reference:
            raise ValueError(f"Undefined metric mismatch: {value} vs {reference}")
        return
    np.testing.assert_allclose(value, reference, atol=1e-10, rtol=1e-9)


def rank_metrics(y, scores):
    order = np.argsort(-scores, kind="stable")
    # Equal scores enter the ranked list together, including the constant baseline.
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    hits = np.cumsum(y[order])[ends]
    precision = hits / (ends + 1)
    recall = hits / y.sum()
    ap = np.sum(np.diff(np.r_[0, recall]) * precision)

    # With 45 positives the full matrix of positive/negative pairs is small.
    pairs = scores[y == 1, None] - scores[y == 0][None, :]
    auc = ((pairs > 0).sum() + 0.5 * (pairs == 0).sum()) / pairs.size
    return ap, auc, precision, recall


def check_model(rows, reference):
    y = rows.binary_label.to_numpy()
    scores = rows.raw_score.to_numpy()
    p = rows.calibrated_probability.to_numpy()
    if not np.isfinite(scores).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid score or probability")
    ap, auc, precision, recall = rank_metrics(y, scores)
    selected = p >= 0.5
    tp = int(selected[y == 1].sum())
    fp = int(selected[y == 0].sum())
    tn = int((~selected[y == 0]).sum())
    fn = int((~selected[y == 1]).sum())
    metrics = {
        "AP": ap, "ROC_AUC": auc, "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn), "F1": 2 * tp / (2 * tp + fp + fn),
        "FPR": fp / (fp + tn), "brier": np.mean((p - y) ** 2),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
    for key, value in metrics.items():
        compare(value, reference[key])

    for key in ("fpr05", "precision90", "precision95"):
        thresholds = rows["threshold_" + key].unique()
        if len(thresholds) != 1:
            raise ValueError(f"Inconsistent {key} threshold")
        if pd.isna(thresholds[0]):
            continue
        accepted = scores >= thresholds[0]
        point = {
            "recall": accepted[y == 1].mean(),
            "FPR": accepted[y == 0].mean(),
            "precision": y[accepted].mean() if accepted.any() else None,
        }
        if key == "fpr05":
            compare(point["recall"], reference["operating_recall"])
            compare(point["FPR"], reference["operating_FPR"])
        else:
            for field, value in point.items():
                compare(value, reference[key + "_fixed"][field])

    for percent in (90, 95):
        feasible = recall[precision >= percent / 100]
        compare(feasible.max() if len(feasible) else None,
                reference[f"test_curve_recall_at_precision{percent}"])
    return ap, auc, tp, fp, fn


def main():
    rows = pd.read_csv(ROOT / "results/final_predictions.csv", float_precision="round_trip")
    saved = json.loads((ROOT / "results/final_metrics.json").read_text())["metrics"]
    if set(rows.model) != MODELS or set(saved) != MODELS:
        raise ValueError("Expected all six models")
    keys = ["uid", "target_id", "label", "binary_label"]
    targets = pd.read_csv(ROOT / "data/final_features.csv")[keys].sort_values("uid")
    if (len(targets) != 808 or targets.target_id.nunique() != 808
            or targets.uid.nunique() != 808 or targets.binary_label.sum() != 45):
        raise ValueError("Unexpected final cohort")
    print(f"{'model':14} {'AP':>7} {'ROC AUC':>8} {'TP':>4} {'FP':>4} {'FN':>4}")
    for name, group in rows.groupby("model"):
        observed = group[keys].sort_values("uid")
        pd.testing.assert_frame_equal(observed.reset_index(drop=True),
                                      targets.reset_index(drop=True))
        ap, auc, tp, fp, fn = check_model(group, saved[name])
        print(f"{name:14} {ap:7.4f} {auc:8.4f} {tp:4} {fp:4} {fn:4}")
    print("Verified all six models on the same 808 test targets.")


if __name__ == "__main__":
    main()
