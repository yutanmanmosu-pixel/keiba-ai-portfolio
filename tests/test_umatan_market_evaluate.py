"""umatan_market_evaluate.py のテスト。実データはまだ無いため、すべて合成データで「コードが正しく動くこと」を
検証する（実際の効果・結論はここでは主張しない。馬単市場データ取得後にあらためて実データで確認する）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")  # umatan_market_evaluate は odds_momentum_driver(bootstrap_ci等)経由でlightgbmに依存する

from keiba_ai import umatan_market_evaluate as ume  # noqa: E402


# ---------------------------------------------------------------------------------------------------------
# 要件7: 市場確率
# ---------------------------------------------------------------------------------------------------------


def test_market_implied_probabilities_sum_to_one():
    odds = {("01", "02"): 10.0, ("02", "01"): 25.0, ("01", "03"): 40.0, ("03", "01"): 90.0}
    probs = ume.market_implied_probabilities(odds)
    assert sum(probs.values()) == pytest.approx(1.0)
    ume.assert_market_probabilities_sum_to_one(odds)  # 例外が出ないこと


def test_market_implied_probabilities_excludes_non_positive_odds():
    odds = {("01", "02"): 10.0, ("02", "01"): 0.0, ("01", "03"): -1.0}
    probs = ume.market_implied_probabilities(odds)
    assert set(probs) == {("01", "02")}
    assert probs[("01", "02")] == pytest.approx(1.0)


def test_market_implied_probabilities_empty_when_no_usable_odds():
    assert ume.market_implied_probabilities({}) == {}
    assert ume.market_implied_probabilities({("01", "02"): 0.0}) == {}


# ---------------------------------------------------------------------------------------------------------
# race-level評価指標
# ---------------------------------------------------------------------------------------------------------


def test_race_log_loss_for_realized_outcome_matches_manual_computation():
    p = np.array([0.1, 0.3, 0.02])
    got = ume.race_log_loss_for_realized_outcome(p)
    np.testing.assert_allclose(got, -np.log(p))


def _synthetic_comparison_frame(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """A(market)・B(Ordered PL)・C(direction residual)のうち、Cが一貫してAより実現ペアに高い確率を
    割り当てる合成データ（「一貫した追加価値がある」状況を意図的に作って評価コードの感度を確認する）。"""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.01, 0.2, n)
    market = np.clip(base * rng.uniform(0.85, 1.05, n), 1e-4, 0.9)
    ordered_pl = np.clip(base * rng.uniform(0.9, 1.1, n), 1e-4, 0.9)
    direction_residual = np.clip(base * rng.uniform(1.05, 1.3, n), 1e-4, 0.9)  # 常にAより高い確率を実現ペアに割り当てる
    return pd.DataFrame({"market_p": market, "ordered_pl_p": ordered_pl, "direction_residual_p": direction_residual})


def test_compare_arms_detects_consistent_improvement_of_direction_residual():
    frame = _synthetic_comparison_frame()
    result = ume.compare_arms(frame, market_col="market_p", ordered_pl_col="ordered_pl_p", direction_residual_col="direction_residual_p")
    assert result["C_direction_residual"].race_logloss < result["B_ordered_pl"].race_logloss < result["A_market"].race_logloss
    diag = result["improved_by_residual_and_underpriced_by_market"]
    assert diag["n_improved"] > 0
    assert 0.0 <= diag["share"] <= 1.0


def test_compare_arms_delta_vs_market_ci_excludes_zero_when_improvement_is_consistent():
    frame = _synthetic_comparison_frame(n=5000)
    result = ume.compare_arms(frame, market_col="market_p", ordered_pl_col="ordered_pl_p", direction_residual_col="direction_residual_p")
    ci = result["C_direction_residual"].delta_vs_market
    assert ci["hi"] < 0  # 一貫して改善している合成データなので、95%CIが0を除外するはず


# ---------------------------------------------------------------------------------------------------------
# 要件9: 予測最終オッズの評価コード
# ---------------------------------------------------------------------------------------------------------


def test_final_odds_metrics_runs_end_to_end_on_synthetic_data():
    rng = np.random.default_rng(1)
    n = 500
    actual = rng.uniform(2, 500, n)
    predicted = actual * rng.uniform(0.8, 1.25, n)
    frame = pd.DataFrame({"predicted": predicted, "actual": actual, "is_winner": (rng.uniform(0, 1, n) < 0.1).astype(int)})
    result = ume.final_odds_metrics(frame, predicted_col="predicted", actual_col="actual", is_winner_col="is_winner")
    assert result["overall"]["n"] == n
    assert result["overall"]["log_mae"] > 0
    assert result["winner_combination_only"]["n"] == int(frame["is_winner"].sum())
    assert len(result["odds_band"]) > 0


# ---------------------------------------------------------------------------------------------------------
# 要件10: EV定義
# ---------------------------------------------------------------------------------------------------------


def test_ev_current_and_ev_projected_are_distinct_and_correctly_computed():
    p = np.array([0.1, 0.2])
    current_odds = np.array([10.0, 5.0])
    predicted_final = np.array([9.0, 6.0])
    np.testing.assert_allclose(ume.ev_current(p, current_odds), [1.0, 1.0])
    np.testing.assert_allclose(ume.ev_projected(p, predicted_final), [0.9, 1.2])


# ---------------------------------------------------------------------------------------------------------
# 要件11: ROI評価（参考のみ）
# ---------------------------------------------------------------------------------------------------------


def test_roi_summary_runs_end_to_end_and_excludes_top_payouts():
    rng = np.random.default_rng(2)
    n = 300
    hit = rng.uniform(0, 1, n) < 0.05
    payout = np.where(hit, rng.uniform(1000, 50000, n), 0.0)
    payout[hit][:1] = 900000  # 最大払戻を意図的に大きくする
    stake = np.full(n, 100.0)
    year = rng.choice([2024, 2025], n)
    result = ume.roi_summary(stake, hit, payout, year=year, exclude_top_n=(1, 5, 10))
    assert result["all"]["bets"] == n
    assert "exclude_top_1_payout" in result and "exclude_top_5_payout" in result and "exclude_top_10_payout" in result
    assert result["exclude_top_1_payout"]["bets"] == n - 1
    assert set(result["by_year"]) <= {"2024", "2025"}
    assert "参考評価のみ" in result["note"]


def test_roi_summary_max_losing_streak_is_correct():
    hit = np.array([True, False, False, False, True, False, False])
    stake = np.full(len(hit), 100.0)
    payout = np.where(hit, 500.0, 0.0)
    result = ume.roi_summary(stake, hit, payout)
    assert result["all"]["max_losing_streak"] == 3


def test_roi_summary_handles_zero_bets_gracefully():
    empty = np.array([], dtype=bool)
    result = ume.roi_summary(np.array([]), empty, np.array([]))
    assert result["all"] == {"bets": 0}
