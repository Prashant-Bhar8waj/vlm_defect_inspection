import numpy as np

from vlminspect import metrics


def test_perfect_prediction():
    t = np.array([[10, 10, 50, 50, 2], [100, 100, 140, 150, 0]], np.float32)
    s = metrics.score([t.copy()], [t])
    assert s["right_class"]["f1"] == 1.0 and s["any_class"]["f1"] == 1.0


def test_wrong_class_counts_only_without_class():
    t = np.array([[10, 10, 50, 50, 2]], np.float32)
    p = np.array([[10, 10, 50, 50, 3]], np.float32)
    s = metrics.score([p], [t])
    assert s["any_class"]["f1"] == 1.0 and s["right_class"]["f1"] == 0.0


def test_two_predictions_on_one_label_give_one_hit():
    t = np.array([[10, 10, 50, 50, 1]], np.float32)
    p = np.array([[10, 10, 50, 50, 1], [12, 12, 52, 52, 1]], np.float32)
    s = metrics.score([p], [t])
    assert s["right_class"]["precision"] == 0.5 and s["right_class"]["recall"] == 1.0


def test_one_box_over_the_whole_image_is_a_miss():
    t = np.array([[10, 10, 50, 50, 1]], np.float32)
    p = np.array([[0, 0, 640, 640, 1]], np.float32)
    assert metrics.score([p], [t])["any_class"]["f1"] == 0.0


def test_empty_inputs():
    assert metrics.score([np.zeros((0, 5), np.float32)], [np.zeros((0, 5), np.float32)])["any_class"]["f1"] == 0.0
