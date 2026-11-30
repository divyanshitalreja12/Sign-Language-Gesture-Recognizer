import numpy as np
import pytest

from ml.metrics import choose_threshold, classification_metrics, probabilities, rejection_metrics


def test_known_confusion_and_missing_class_denominator():
    logits = np.array([[5, 1, 0], [0, 5, 1], [0, 5, 1]])
    m = classification_metrics(logits, [0, 0, 1], ["a", "b", "c"])
    assert m["top1"] == pytest.approx(2 / 3)
    assert m["top5"] == 1
    assert m["macro_recall"] == 0.75
    assert m["per_class"][2]["recall"] is None
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 0]]


def test_coverage_and_negative_false_acceptance_are_separate():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.1, 0.9], [0.55, 0.45]])
    m = rejection_metrics(probs, np.array([0, 1, -1, -1]), 0.8)
    assert m["accepted_accuracy"] == 1
    assert m["acceptance_rate"] == 0.5
    assert m["negative_false_acceptance"] == 0.5
    assert rejection_metrics(probs, [0, 1, -1, -1], 1)["accepted_accuracy"] is None


def test_threshold_objective_and_fallback():
    probs = np.array([[0.9, 0.1], [0.6, 0.4]])
    chosen = choose_threshold(probs, np.array([0, 1]))
    assert chosen["objective_met"] and chosen["acceptance_rate"] == 0.5
    fail = choose_threshold(probs, np.array([1, 1]))
    assert not fail["objective_met"] and fail["threshold"] == 0.4


def test_temperature_preserves_ranking():
    logits = np.array([[3.0, 1.0, 0.0]])
    assert probabilities(logits, 2).argmax() == 0
    assert probabilities(logits, 2).max() < probabilities(logits).max()
