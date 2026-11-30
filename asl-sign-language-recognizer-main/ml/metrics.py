"""Metrics with explicit denominators, absent-class handling, and rejection coverage."""

import numpy as np


def probabilities(logits, temperature=1.0):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def classification_metrics(logits, targets, labels):
    logits = np.asarray(logits)
    targets = np.asarray(targets, dtype=int)
    if logits.ndim != 2 or logits.shape != (len(targets), len(labels)) or len(targets) == 0:
        raise ValueError("Nonempty logits/targets with the declared class count are required")
    if not np.isfinite(logits).all() or (targets < 0).any() or (targets >= len(labels)).any():
        raise ValueError("Invalid logits or target labels")
    ranking = np.argsort(-logits, axis=1, kind="stable")
    predictions = ranking[:, 0]
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = matrix.diagonal()
    recall = np.divide(tp, support, out=np.zeros(len(labels)), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(len(labels)), where=predicted > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(labels)),
        where=(precision + recall) > 0,
    )
    present = support > 0
    p = probabilities(logits)
    return {
        "samples": len(targets),
        "classes_evaluated": int(present.sum()),
        "top1": float(np.mean(predictions == targets)),
        "top5": float(np.mean((ranking[:, : min(5, len(labels))] == targets[:, None]).any(axis=1))),
        "macro_recall": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "macro_scope": "Classes with ground-truth support; absent classes listed explicitly",
        "loss": float(-np.log(p[np.arange(len(targets)), targets].clip(1e-12)).mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": [
            {
                "label": i,
                "gloss": gloss,
                "support": int(support[i]),
                "recall": float(recall[i]) if support[i] else None,
                "precision": float(precision[i]),
                "f1": float(f1[i]) if support[i] else None,
            }
            for i, gloss in enumerate(labels)
        ],
    }


def rejection_metrics(probs, targets, threshold):
    probs, targets = np.asarray(probs), np.asarray(targets)
    accepted = probs.max(axis=1) >= threshold
    known = targets >= 0
    positive_accept = accepted & known
    correct = probs.argmax(axis=1) == targets
    return {
        "threshold": float(threshold),
        "samples": len(targets),
        "known_samples": int(known.sum()),
        "negative_samples": int((~known).sum()),
        "acceptance_rate": float(accepted[known].mean()) if known.any() else None,
        "accepted_accuracy": float(correct[positive_accept].mean())
        if positive_accept.any()
        else None,
        "negative_false_acceptance": float(accepted[~known].mean()) if (~known).any() else None,
        "accepted_known_samples": int(positive_accept.sum()),
    }


def choose_threshold(probs, targets, min_accuracy=0.8, min_coverage=0.5):
    candidates = []
    for threshold in np.unique(np.r_[0.0, probs.max(axis=1), 1.0]):
        m = rejection_metrics(probs, targets, threshold)
        if (m["accepted_accuracy"] or 0) >= min_accuracy and (
            m["acceptance_rate"] or 0
        ) >= min_coverage:
            candidates.append(m)
    if not candidates:
        return {
            **rejection_metrics(probs, targets, 0.4),
            "objective_met": False,
            "threshold_status": "uncalibrated_fallback",
            "objective": {"accuracy": min_accuracy, "coverage": min_coverage},
        }
    winner = max(
        candidates, key=lambda x: (x["acceptance_rate"], x["accepted_accuracy"], -x["threshold"])
    )
    return {
        **winner,
        "objective_met": True,
        "threshold_status": "calibrated",
        "objective": {"accuracy": min_accuracy, "coverage": min_coverage},
    }


def selection_key(metrics):
    return (metrics["top1"], metrics["macro_recall"], -metrics["loss"])
