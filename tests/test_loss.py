from __future__ import annotations

from tinker_utils.loss import check


def test_spike_detection():
    history = [0.9, 1.0, 1.1, 1.0, 0.95, 1.0, 1.05, 1.0, 0.98, 1.0]
    res = check(step=11, loss=3.0, history=history, spike_threshold=2.0)
    assert res["is_spike"] is True


def test_plateau_detection():
    history = [1.0] * 100
    res = check(step=100, loss=1.0, history=history, plateau_eps=1e-6, plateau_window=50)
    assert res["is_plateau"] is True


def test_no_issues():
    history = [1.0 - i * 0.01 for i in range(50)]
    res = check(step=50, loss=history[-1], history=history)
    assert res["is_spike"] is False
    assert res["is_plateau"] is False
