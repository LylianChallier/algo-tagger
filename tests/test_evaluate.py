import numpy as np

from tagger.evaluate import compute_metrics, f1_from_counts, tune_thresholds


def test_f1_from_counts():
    assert f1_from_counts(tp=2, fp=1, fn=1) == 2 * 2 / (2 * 2 + 1 + 1)
    assert f1_from_counts(0, 0, 0) == 0.0


def test_perfect_predictions():
    Y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    metrics = compute_metrics(Y, Y.astype(float), np.array([0.5, 0.5]), {"all": [0, 1]})
    assert all(v == 1.0 for v in metrics.values())


def test_macro_vs_micro():
    # tag 0 : 1 TP / 1 FN ; tag 1 : 4 TP. Macro != micro dès que les tags diffèrent
    Y = np.array([[1, 1], [1, 1], [0, 1], [0, 1]])
    P = np.array([[0.9, 0.9], [0.1, 0.9], [0.1, 0.9], [0.1, 0.9]])
    m = compute_metrics(Y, P, np.array([0.5, 0.5]), {"all": [0, 1]})
    assert np.isclose(m["all_MF1"], (2 / 3 + 1) / 2)
    assert np.isclose(m["all_mF1"], 2 * 5 / (2 * 5 + 0 + 1))
    # précision parfaite, rappel 1/2 sur le tag 0 et 1 sur le tag 1
    assert m["all_P"] == 1.0 and np.isclose(m["all_R"], 0.75)


def test_jaccard_accuracy():
    # ligne 0 : {0, 1} prédit {0} -> 1/2 ; ligne 1 : rien à prédire, rien prédit -> 1
    Y = np.array([[1, 1], [0, 0], [1, 0]])
    P = np.array([[0.9, 0.1], [0.1, 0.1], [0.9, 0.9]])
    m = compute_metrics(Y, P, np.array([0.5, 0.5]), {"all": [0, 1]})
    assert np.isclose(m["all_acc"], (1 / 2 + 1 + 1 / 2) / 3)


def test_threshold_separates_classes():
    Y = np.array([[1], [1], [0], [0]])
    P = np.array([[0.7], [0.6], [0.4], [0.3]])
    t = tune_thresholds(Y, P)[0]
    assert 0.4 < t <= 0.6
