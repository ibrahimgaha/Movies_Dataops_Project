"""Métriques de classification multi-étiquettes, calculées en NumPy."""
from __future__ import annotations

import numpy as np


def average_precision_score(targets, scores):
    """AP par étiquette puis moyenne macro, comme sklearn.average_precision_score."""
    targets = np.asarray(targets, dtype=float)
    scores = np.asarray(scores, dtype=float)
    return float(np.mean([_average_precision(targets[:, index], scores[:, index])
                          for index in range(targets.shape[1])]))


def _average_precision(target, score):
    positives = target.sum()
    if positives == 0:
        return 0.0
    order = np.argsort(-score, kind="stable")
    ordered = target[order]
    precision = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    return float((precision * ordered).sum() / positives)


def roc_auc_score(targets, scores):
    """AUC par étiquette via les rangs de Mann-Whitney, moyenne macro."""
    targets = np.asarray(targets, dtype=float)
    scores = np.asarray(scores, dtype=float)
    values = [_roc_auc(targets[:, index], scores[:, index]) for index in range(targets.shape[1])]
    return float(np.nanmean(values))


def _roc_auc(target, score):
    positives = target.sum()
    negatives = len(target) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=float)
    first = 0
    while first < len(score):
        last = first
        while last + 1 < len(score) and sorted_score[last + 1] == sorted_score[first]:
            last += 1
        ranks[order[first:last + 1]] = (first + last) / 2 + 1
        first = last + 1
    return float((ranks[target == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def per_label_scores(targets, scores, labels, threshold):
    targets = np.asarray(targets, dtype=float)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype(float)
    rows = []
    for index, label in enumerate(labels):
        column, guess = targets[:, index], predicted[:, index]
        tp = float(((column == 1) & (guess == 1)).sum())
        fp = float(((column == 0) & (guess == 1)).sum())
        fn = float(((column == 1) & (guess == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "label": label,
            "support": int(column.sum()),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "average_precision": round(_average_precision(column, scores[:, index]), 4),
        })
    return rows


def multilabel_metrics(targets, scores, labels, threshold, loss=None):
    """F1 macro (métrique principale), AP macro, AUC macro et F1 micro."""
    targets = np.asarray(targets, dtype=float)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype(float)
    per_label = per_label_scores(targets, scores, labels, threshold)
    precision, recall, f1 = _micro(targets, predicted)
    metrics = {
        "f1_macro": round(float(np.mean([row["f1"] for row in per_label])), 4),
        "average_precision_macro": round(average_precision_score(targets, scores), 4),
        "roc_auc_macro": round(roc_auc_score(targets, scores), 4),
        "precision_micro": round(precision, 4),
        "recall_micro": round(recall, 4),
        "f1_micro": round(f1, 4),
        "hamming": round(float((targets != predicted).mean()), 4),
        "threshold": float(threshold),
        "labels_evaluated": len(labels),
        "per_label": per_label,
    }
    if loss is not None:
        metrics["loss"] = round(float(loss), 4)
    return metrics


def _micro(targets, predicted):
    tp = float(((targets == 1) & (predicted == 1)).sum())
    fp = float(((targets == 0) & (predicted == 1)).sum())
    fn = float(((targets == 1) & (predicted == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def best_threshold(targets, scores):
    """Seuil de décision choisi sur la validation, jamais sur le test."""
    targets = np.asarray(targets, dtype=float)
    scores = np.asarray(scores, dtype=float)
    best, chosen = -1.0, 0.5
    for threshold in np.arange(0.10, 0.91, 0.05):
        predicted = (scores >= threshold).astype(float)
        f1 = float(np.mean([
            _f1(targets[:, index], predicted[:, index]) for index in range(targets.shape[1])
        ]))
        if f1 > best:
            best, chosen = f1, float(threshold)
    return chosen, round(best, 4)


def _f1(target, guess):
    tp = float(((target == 1) & (guess == 1)).sum())
    fp = float(((target == 0) & (guess == 1)).sum())
    fn = float(((target == 1) & (guess == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def confusion_matrices(targets, scores, threshold, labels, limit=3):
    """Matrices une-contre-toutes des étiquettes les plus fréquentes."""
    targets = np.asarray(targets, dtype=float)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype(float)
    chosen = list(np.argsort(-targets.sum(axis=0))[:limit])
    output = []
    for index in chosen:
        column, guess = targets[:, index], predicted[:, index]
        output.append({
            "label": labels[index],
            "matrix": [
                [int(((column == 0) & (guess == 0)).sum()), int(((column == 0) & (guess == 1)).sum())],
                [int(((column == 1) & (guess == 0)).sum()), int(((column == 1) & (guess == 1)).sum())],
            ],
        })
    return output
