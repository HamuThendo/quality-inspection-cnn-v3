"""Metrics for defect detection. The positive class is "defective"."""

import numpy as np


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Probability that a random defective image outscores a random good one."""
    good, bad = scores[labels == 0], scores[labels == 1]
    if len(good) == 0 or len(bad) == 0:
        return float("nan")
    diff = bad[:, None] - good[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    flagged = scores >= threshold
    tp = int((flagged & (labels == 1)).sum())
    fn = int((~flagged & (labels == 1)).sum())
    fp = int((flagged & (labels == 0)).sum())
    tn = int((~flagged & (labels == 0)).sum())

    def ratio(a: float, b: float) -> float:
        return a / b if b else float("nan")

    return {
        "accuracy": ratio(tp + tn, len(labels)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp),
        "false_acceptance_rate": ratio(fn, tp + fn),
        "false_rejection_rate": ratio(fp, tn + fp),
        "roc_auc": roc_auc(labels, scores),
        "confusion": {
            "defect_caught": tp,
            "defect_missed": fn,
            "good_rejected": fp,
            "good_accepted": tn,
        },
    }


def choose_threshold(labels: np.ndarray, scores: np.ndarray, target_recall: float) -> float:
    """Highest threshold that still catches `target_recall` of defects.

    Must be called with validation data. Choosing it on the test set would make the
    reported error rates meaningless.
    """
    defects = np.sort(np.asarray(scores)[np.asarray(labels) == 1])
    if len(defects) == 0:
        raise ValueError("There are no defective images to choose a threshold from.")
    may_miss = int(np.floor((1 - target_recall) * len(defects) + 1e-9))
    return float(defects[may_miss])


def grouped_confidence_intervals(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, list[float]]:
    """95% bootstrap intervals that resample whole products, not images.

    Photos of one product are not independent, so resampling images would give
    intervals that are far too narrow.
    """
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    samples: dict[str, list[float]] = {}
    for _ in range(n_resamples):
        picked = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[i] for i in picked])
        for key, value in classification_metrics(labels[rows], scores[rows], threshold).items():
            if key != "confusion":
                samples.setdefault(key, []).append(value)
    return {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in samples.items()}
