"""umaren_v3_threshold_research.py のテスト。8戦略固定・nested threshold validation・paired bootstrapを中心に。
historical researchのみ。馬連forward・単勝v8・v9 shadow等には一切触れない。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from test_umaren_v3_30x import drift_study_extended  # noqa: E402

from keiba_ai import umaren_v3_threshold_research as tr  # noqa: E402
from keiba_ai.umaren_runner import EVAL_YEARS  # noqa: E402
from keiba_ai.umaren_v3_30x import build_year_frame  # noqa: E402


# ---------------------------------------------------------------------------------------------------------
# 固定8戦略（要件1。grid searchはしない）
# ---------------------------------------------------------------------------------------------------------


def test_grid_is_exactly_the_eight_pre_registered_strategies():
    assert tr.ODDS_CAP_GRID == (20.0, 30.0, 40.0, 50.0)
    assert tr.EV_THRESHOLD_GRID == (1.00, 1.05)
    assert len(tr.GRID) == 8
    labels = {tr.strategy_label(p) for p in tr.GRID}
    assert labels == {"20x_ev1.00", "20x_ev1.05", "30x_ev1.00", "30x_ev1.05", "40x_ev1.00", "40x_ev1.05",
                      "50x_ev1.00", "50x_ev1.05"}


def test_primary_is_included_in_the_grid():
    assert any(p["odds_cap"] == tr.PRIMARY["odds_cap"] and p["ev_threshold"] == tr.PRIMARY["ev_threshold"] for p in tr.GRID)


# ---------------------------------------------------------------------------------------------------------
# development年の制約（要件4。2019/2020は組めない・2021だけ計算可能）
# ---------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pairs():
    return drift_study_extended(years=(2019, 2020, 2021, 2022, 2023, 2024), races_per_year=50)


def test_2020_cannot_be_evaluated_as_a_strict_test_year(pairs):
    """2019年しか学習に使えないデータで2020年をtest年にすると、predict_ratiosのstep1が空になり失敗する
    （このモジュールがdevelopment年を2021だけに絞っている理由の直接確認）。"""
    with pytest.raises(AssertionError):
        build_year_frame(pairs, 2020)


def test_2021_can_be_evaluated_as_a_strict_test_year(pairs):
    frame = build_year_frame(pairs, 2021)
    assert len(frame) > 0


def test_development_year_constant_is_2021():
    assert tr.DEVELOPMENT_YEAR == 2021


# ---------------------------------------------------------------------------------------------------------
# nested_threshold_validation: 年より前のデータだけを使っていること（要件4の核心）
# ---------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def frames(pairs):
    return {y: build_year_frame(pairs, y) for y in (2021, 2022, 2023, 2024)}


def test_nested_validation_uses_only_strictly_earlier_years(frames):
    result = tr.nested_threshold_validation(frames)
    assert result["2022"]["development_years_used"] == [2021]
    assert result["2022"]["reused_formal_years_labeled"] == []
    assert result["2023"]["development_years_used"] == [2021, 2022]
    assert result["2023"]["reused_formal_years_labeled"] == [2022]
    assert result["2024"]["development_years_used"] == [2021, 2022, 2023]
    assert result["2024"]["reused_formal_years_labeled"] == [2022, 2023]
    # 対象年自身は development_years_used に一度も含まれない
    for year_str, block in result.items():
        assert int(year_str) not in block["development_years_used"]


def test_nested_validation_selection_does_not_change_if_target_year_data_is_altered(frames):
    """対象年(2024)のデータをどう改変しても、development_years_used=[2021,2022,2023]から選ぶ2024の閾値選択
    そのものは変わらない（=評価年自身の結果で閾値を選んでいないことの直接確認）。"""
    base = tr.nested_threshold_validation(frames)
    tampered = dict(frames)
    tampered_frame = frames[2024].copy()
    rng = np.random.default_rng(3)
    tampered_frame["odds_final"] = tampered_frame["odds_final"] * rng.uniform(0.1, 20.0, len(tampered_frame))
    tampered_frame["hit"] = rng.integers(0, 2, len(tampered_frame))
    tampered[2024] = tampered_frame
    after = tr.nested_threshold_validation(tampered)
    assert base["2024"]["selection"]["selected"] == after["2024"]["selection"]["selected"]
    assert base["2023"]["selection"]["selected"] == after["2023"]["selection"]["selected"]  # 2023は2024データを見ないので当然不変


# ---------------------------------------------------------------------------------------------------------
# select_best_strategy: 最高ROIだけで選ばない（ゲート→優先順位）
# ---------------------------------------------------------------------------------------------------------


def _fake_summary(worst_year_roi, ci_lower, roi_pct, top10_share=5.0):
    return {"worst_year_roi": worst_year_roi, "best_year_roi": worst_year_roi + 5,
           "pooled": {"roi_pct": roi_pct, "roi_ci95": [ci_lower, ci_lower + 20]},
           "outlier_dependence": {"top10_share_of_payout_pct": top10_share}}


def test_select_best_strategy_does_not_simply_pick_highest_pooled_roi():
    """pooled ROIが最も高い戦略が、worst-year ROIやCI下限では劣る場合、選ばれないことを確認する。"""
    summaries = {
        "high_roi_but_fragile": _fake_summary(worst_year_roi=60.0, ci_lower=40.0, roi_pct=150.0),   # 最高ROIだが大崩れ年あり
        "stable_moderate": _fake_summary(worst_year_roi=95.0, ci_lower=88.0, roi_pct=99.0),          # ROIは並でも安定
    }
    pick = tr.select_best_strategy(summaries, collapse_floor=70.0)
    assert pick["selected"] == "stable_moderate"
    assert pick["gate_applied"] is True
    assert pick["n_passed_gate"] == 1  # fragileの方はゲートで落ちる


def test_select_best_strategy_uses_ci_lower_as_tiebreaker_when_worst_year_ties():
    summaries = {
        "a": _fake_summary(worst_year_roi=95.0, ci_lower=85.0, roi_pct=100.0),
        "b": _fake_summary(worst_year_roi=95.0, ci_lower=90.0, roi_pct=99.0),   # worst-yearは同じだがCI下限が高い
    }
    pick = tr.select_best_strategy(summaries)
    assert pick["selected"] == "b"


def test_select_best_strategy_falls_back_without_gate_if_everything_collapses():
    summaries = {"a": _fake_summary(worst_year_roi=10.0, ci_lower=5.0, roi_pct=20.0),
                "b": _fake_summary(worst_year_roi=5.0, ci_lower=2.0, roi_pct=15.0)}
    pick = tr.select_best_strategy(summaries, collapse_floor=70.0)
    assert pick["gate_applied"] is False
    assert pick["selected"] == "a"  # ゲート無しでも優先順位は適用する


# ---------------------------------------------------------------------------------------------------------
# paired_strategy_bootstrap（要件11）
# ---------------------------------------------------------------------------------------------------------


def test_paired_bootstrap_of_a_strategy_against_itself_is_zero(frames):
    frame = frames[2023]
    result = tr.paired_strategy_bootstrap(frame, tr.PRIMARY, tr.PRIMARY, draws=200)
    assert result["mean"] == pytest.approx(0.0, abs=1e-9)
    assert result["lo"] == pytest.approx(0.0, abs=1e-9)
    assert result["hi"] == pytest.approx(0.0, abs=1e-9)


def test_paired_bootstrap_handles_strategies_with_disjoint_race_sets(frames):
    """片方の戦略しか買わないレースがあっても（相手は0円・0払戻として扱われ）エラーにならない。"""
    frame = frames[2023]
    result = tr.paired_strategy_bootstrap(frame, {"odds_cap": 20.0, "ev_threshold": 1.05},
                                          {"odds_cap": 50.0, "ev_threshold": 1.00}, draws=200)
    assert "mean" in result and np.isfinite(result["mean"])


# ---------------------------------------------------------------------------------------------------------
# odds_cap_marginal_analysis（要件8: 上限を上げて追加される帯だけを見る）
# ---------------------------------------------------------------------------------------------------------


def test_odds_cap_marginal_bands_are_disjoint_and_match_grid(frames):
    frame = frames[2023]
    result = tr.odds_cap_marginal_analysis(frame, ev_threshold=1.00)
    assert set(result) == {"0-20", "20-30", "30-40", "40-50"}
    total_n = sum(v.get("n", 0) for v in result.values())
    eligible = frame[frame["ev_projected"] >= 1.00]
    assert total_n == int((eligible["predicted_final_odds"] <= 50.0).sum())


# ---------------------------------------------------------------------------------------------------------
# ev_threshold_paired_comparison（要件9）
# ---------------------------------------------------------------------------------------------------------


def test_ev_threshold_paired_comparison_ev105_is_a_subset_of_ev100(frames):
    frame = frames[2023]
    result = tr.ev_threshold_paired_comparison(frame, odds_cap=30.0)
    assert result["ev_ge_1.05"]["total_points"] <= result["ev_ge_1.00"]["total_points"]
    assert result["excluded_by_raising_to_1.05"]["points"] >= 0


# ---------------------------------------------------------------------------------------------------------
# PIT: predicted_final_odds/ev_projectedだけで選定すること（select_candidatesを再利用しているので、
# umaren_v3_30x側のPITテストで確認済み。ここでは本モジュール固有の集計関数が結果列を選定に使っていないことだけ確認）
# ---------------------------------------------------------------------------------------------------------


def test_strategy_summary_selection_is_unaffected_by_altering_results_after_the_fact(frames):
    frame = frames[2023]
    base = tr.strategy_summary({2023: frame}, (2023,), tr.PRIMARY, bootstrap_draws=200)
    tampered_frame = frame.copy()
    rng = np.random.default_rng(9)
    tampered_frame["odds_final"] = tampered_frame["odds_final"] * rng.uniform(0.1, 20.0, len(tampered_frame))
    tampered_frame["hit"] = rng.integers(0, 2, len(tampered_frame))
    after = tr.strategy_summary({2023: tampered_frame}, (2023,), tr.PRIMARY, bootstrap_draws=200)
    assert base["pooled"]["total_points"] == after["pooled"]["total_points"]
    assert base["pooled"]["purchased_races"] == after["pooled"]["purchased_races"]
