"""WIN5 早期予想の中身（自信度・点数配分・推定的中確率）のテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from keiba_ai.win5 import (
    LEGS,
    POINT_CHOICES,
    Win5Plan,
    best_counts,
    build_plan,
    check_points,
    compare_point_plans,
    confidence_inputs,
    coverage_of,
    fit_confidence,
    normalize_probabilities,
    plan_from_selection,
    race_entropy,
)

# 1レース目は1強、2・3レース目は2頭中心、4・5レース目は混戦
LEG_PROBABILITIES = [
    np.array([0.55, 0.15, 0.10, 0.08, 0.07, 0.05]),
    np.array([0.30, 0.25, 0.15, 0.12, 0.10, 0.08]),
    np.array([0.28, 0.24, 0.18, 0.14, 0.09, 0.07]),
    np.array([0.16, 0.15, 0.14, 0.14, 0.14, 0.13, 0.14]),
    np.array([0.18, 0.16, 0.15, 0.14, 0.13, 0.12, 0.12]),
]
NUMBERS = [[f"{i + 1:02d}" for i in range(len(p))] for p in LEG_PROBABILITIES]


def test_point_choices_are_8_to_100_by_4() -> None:
    assert POINT_CHOICES[0] == 8 and POINT_CHOICES[-1] == 100
    assert all(points % 4 == 0 for points in POINT_CHOICES) and len(POINT_CHOICES) == 24
    for points in POINT_CHOICES:
        assert check_points(points) == points
    for wrong in (0, 6, 10, 104):
        with pytest.raises(ValueError):
            check_points(wrong)


def test_probabilities_sum_to_one_in_each_leg() -> None:
    for probabilities in LEG_PROBABILITIES:
        assert normalize_probabilities(probabilities).sum() == pytest.approx(1.0)
    # 合計が1でない入力も、レース内で正規化される
    assert normalize_probabilities(np.array([2.0, 1.0, 1.0])).tolist() == [0.5, 0.25, 0.25]


def test_coverage_is_the_sum_of_chosen_win_probabilities() -> None:
    assert coverage_of(LEG_PROBABILITIES[0], 1) == pytest.approx(0.55)
    assert coverage_of(LEG_PROBABILITIES[0], 2) == pytest.approx(0.70)
    assert coverage_of(np.array([0.30, 0.20, 0.50]), 2) == pytest.approx(0.80)


def test_total_points_is_the_product_of_leg_counts_and_never_exceeds_the_limit() -> None:
    for points in POINT_CHOICES:
        plan = build_plan(LEG_PROBABILITIES, NUMBERS, points)
        assert plan.total_points == int(np.prod(plan.counts))
        assert plan.total_points == np.prod([len(leg.horse_numbers) for leg in plan.legs])
        assert plan.total_points <= points
        assert len(plan.legs) == LEGS


def test_confident_leg_gets_fewer_horses_than_the_open_legs() -> None:
    plan = build_plan(LEG_PROBABILITIES, NUMBERS, 32)
    counts = plan.counts
    assert plan.total_points <= 32
    # 1強のレース（1レース目）は、混戦のレース（4・5レース目）より少ない頭数になる
    assert counts[0] < counts[3] and counts[0] < counts[4]
    assert plan.hit_probability == pytest.approx(np.prod([leg.coverage for leg in plan.legs]))


def test_plan_maximizes_hit_probability_within_the_limit() -> None:
    """全探索の結果が、上限以内のすべての組み合わせの中で最大であること。"""
    for points in (8, 20, 32, 64, 100):
        counts, value = best_counts(LEG_PROBABILITIES, points)
        best = 0.0
        sizes = [len(p) for p in LEG_PROBABILITIES]
        for n1 in range(1, sizes[0] + 1):
            for n2 in range(1, sizes[1] + 1):
                for n3 in range(1, sizes[2] + 1):
                    for n4 in range(1, sizes[3] + 1):
                        for n5 in range(1, sizes[4] + 1):
                            if n1 * n2 * n3 * n4 * n5 > points:
                                continue
                            product = 1.0
                            for probabilities, n in zip(LEG_PROBABILITIES, (n1, n2, n3, n4, n5), strict=True):
                                product *= coverage_of(probabilities, n)
                            best = max(best, product)
        assert value == pytest.approx(best)
        assert int(np.prod(counts)) <= points


def test_plan_does_not_have_to_use_every_point() -> None:
    """上限いっぱいまで使わなくてよい（増やしても推定的中確率が上がらないなら少ない点数を選ぶ）。"""
    # 3頭目以降の勝率が0のレースでは、頭数を増やしても推定的中確率は上がらない
    two_horse = [np.array([0.7, 0.3, 0.0, 0.0]) for _ in range(LEGS)]
    numbers = [[f"{i + 1:02d}" for i in range(4)] for _ in range(LEGS)]
    plan = build_plan(two_horse, numbers, 64)
    assert plan.total_points == 32 < 64 and plan.counts == (2, 2, 2, 2, 2)
    # 同じ推定的中確率になる組み合わせの中で、最も点数が少ないものが選ばれている
    assert plan.hit_probability == pytest.approx(best_counts(two_horse, 64)[1]) == pytest.approx(1.0)


def test_more_points_never_lowers_the_estimated_hit_probability() -> None:
    rows = compare_point_plans(LEG_PROBABILITIES, NUMBERS)
    probabilities = [row["hit_probability"] for row in rows]
    assert probabilities == sorted(probabilities)
    assert rows[0]["max_points"] == 8 and rows[-1]["max_points"] == 100
    assert all(row["used_points"] <= row["max_points"] for row in rows)


def test_manual_change_recomputes_points_and_probability() -> None:
    plan = build_plan(LEG_PROBABILITIES, NUMBERS, 32)
    selected = [list(leg.horse_numbers) for leg in plan.legs]
    selected[0].append(NUMBERS[0][1])  # 1レース目に1頭足す
    changed = plan_from_selection(LEG_PROBABILITIES, NUMBERS, selected)
    assert changed.total_points == plan.total_points * 2
    assert changed.hit_probability > plan.hit_probability
    assert changed.legs[0].coverage == pytest.approx(0.55 + 0.15)
    selected[3] = [NUMBERS[3][0]]  # 4レース目を1頭に減らす
    reduced = plan_from_selection(LEG_PROBABILITIES, NUMBERS, selected)
    assert reduced.total_points == changed.total_points // len(changed.legs[3].horse_numbers)
    assert reduced.hit_probability < changed.hit_probability
    with pytest.raises(ValueError):
        plan_from_selection(LEG_PROBABILITIES, NUMBERS, [["99"], *selected[1:]])


def test_confidence_inputs_and_entropy() -> None:
    x = confidence_inputs(LEG_PROBABILITIES[0])
    assert x["p1"] == pytest.approx(0.55) and x["p1_minus_p2"] == pytest.approx(0.40)
    assert x["p1_plus_p2_plus_p3"] == pytest.approx(0.80)
    assert race_entropy(LEG_PROBABILITIES[0]) < race_entropy(LEG_PROBABILITIES[3])  # 1強より混戦のほうが大きい


def test_confidence_is_calibrated_so_that_higher_score_means_higher_actual_win_rate() -> None:
    rng = np.random.default_rng(20260920)
    races, won = [], []
    for _ in range(3000):
        strength = rng.gamma(shape=rng.uniform(0.4, 2.5), size=rng.integers(8, 17))
        probabilities = strength / strength.sum()
        winner = rng.choice(len(probabilities), p=probabilities)
        races.append(probabilities)
        won.append(int(winner == int(np.argmax(probabilities))))
    model = fit_confidence(races, np.array(won), years=("2018", "2019"))
    scores = np.array([model.score(p) for p in races])
    assert scores.min() >= 0 and scores.max() <= 100
    actual = [np.mean(np.array(won)[(scores >= lo) & (scores < hi)]) for lo, hi in ((0, 34), (34, 67), (67, 101))]
    assert actual[0] < actual[1] < actual[2]  # 自信度が高い帯ほどAI1位の実勝率が高い
    assert model.label(LEG_PROBABILITIES[0]) in ("1強", "2頭中心", "混戦")
    restored = type(model).from_json(model.to_json())
    assert restored.score(LEG_PROBABILITIES[0]) == model.score(LEG_PROBABILITIES[0])


def test_plan_is_serialisable_for_the_snapshot() -> None:
    plan: Win5Plan = build_plan(LEG_PROBABILITIES, NUMBERS, 24)
    payload = plan.as_dict()
    assert payload["total_points"] == plan.total_points and len(payload["legs"]) == LEGS
    assert payload["legs"][0]["horse_numbers"] == list(plan.legs[0].horse_numbers)
