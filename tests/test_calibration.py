"""予測勝率の後段校正（calibration.py）の検査。

いちばん大事な約束は「どの方式でも、同じレースの勝率の合計が1になること」。
"""

from __future__ import annotations

import numpy as np
import pytest

from keiba_ai import calibration as cal

RACES = 400
FIELD = 12
RNG = np.random.default_rng(20260921)


def _sample(temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ずれのある予測勝率を人工的に作る（実データは使わない）。

    本当の強さから1着馬を決め、予測勝率はわざと自信過剰（temperature<1）にしておく。
    """
    race_id = np.repeat(np.arange(RACES), FIELD)
    strength = RNG.normal(0.0, 1.0, RACES * FIELD)
    true_p = cal.softmax_within_race(race_id, strength)
    target = np.zeros(RACES * FIELD, dtype=int)
    for i in range(RACES):
        block = slice(i * FIELD, (i + 1) * FIELD)
        probabilities = true_p[block] / true_p[block].sum()
        target[i * FIELD + RNG.choice(FIELD, p=probabilities)] = 1
    q = cal._sigmoid(strength / temperature)  # 馬ごとの生の勝率（正規化前）
    return race_id, target, q


def test_every_method_keeps_race_probability_sum_at_one() -> None:
    race_id, target, q = _sample(temperature=0.6)
    calibrators = cal.fit_all(race_id, target, q)
    assert set(calibrators) >= {"none", "power", "temperature_softmax", "temperature_share",
                                "platt", "beta", "isotonic"}
    for name, calibrator in calibrators.items():
        p = calibrator.apply(race_id, q)
        sums = np.array([p[i * FIELD:(i + 1) * FIELD].sum() for i in range(RACES)])
        assert np.allclose(sums, 1.0, atol=1e-9), f"{name}: レース内の合計が1になっていない"
        assert (p > 0).all() and (p <= 1).all()


def test_temperature_scaling_keeps_the_order_within_a_race() -> None:
    """温度スケーリングはレース内の順位を変えない（期待値の1位が入れ替わらない）。"""
    race_id, target, q = _sample(temperature=0.6)
    calibrator = cal.fit_temperature_softmax(race_id, target, q)
    p = calibrator.apply(race_id, q)
    for i in range(RACES):
        block = slice(i * FIELD, (i + 1) * FIELD)
        assert list(np.argsort(-q[block])) == list(np.argsort(-p[block]))


def test_temperature_scaling_fixes_overconfidence() -> None:
    """自信過剰（temperature<1 で作った予測）を校正すると Race LogLoss と calibration が良くなる。"""
    race_id, target, q = _sample(temperature=0.6)
    before = cal.normalize_within_race(race_id, q)
    calibrator = cal.fit_temperature_softmax(race_id, target, q)
    after = calibrator.apply(race_id, q)
    assert calibrator.params["temperature"] > 1.0  # 散らばりを抑える向きに直る
    assert cal.race_nll(race_id, target, after) < cal.race_nll(race_id, target, before)
    assert cal.expected_calibration_error(target, after) < cal.expected_calibration_error(target, before)


def test_calibrated_probability_is_not_used_before_fitting() -> None:
    calibrator = cal.Calibrator("x", "x", "share")
    with pytest.raises(ValueError, match="当てはめ"):
        calibrator.apply(np.array([0, 0]), np.array([0.5, 0.5]))


def test_band_table_counts_and_difference() -> None:
    target = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.01, 0.03, 0.07, 0.15, 0.25, 0.40])
    rows = cal.band_table(target, p)
    assert [r["band"] for r in rows] == ["0〜2%", "2〜5%", "5〜10%", "10〜20%", "20〜30%", "30%以上"]
    assert [r["count"] for r in rows] == [1, 1, 1, 1, 1, 1]
    band = rows[2]
    assert band["mean_predicted"] == pytest.approx(0.07)
    assert band["actual_win_rate"] == pytest.approx(1.0)
    assert band["difference"] == pytest.approx(0.07 - 1.0)


def test_expected_calibration_error_is_zero_for_a_perfect_forecast() -> None:
    target = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    p = np.full(8, 0.5)
    assert cal.expected_calibration_error(target, p) == pytest.approx(0.0)


def test_softmax_is_not_moved_by_a_constant_shift() -> None:
    race_id = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([1.0, 0.0, -1.0, 2.0, 1.0, 0.5])
    assert np.allclose(cal.softmax_within_race(race_id, scores),
                       cal.softmax_within_race(race_id, scores + 3.7))


def test_normalize_handles_a_race_where_every_probability_is_tiny() -> None:
    race_id = np.array([0, 0, 0])
    p = cal.normalize_within_race(race_id, np.array([1e-12, 1e-12, 1e-12]))
    assert p.sum() == pytest.approx(1.0)
