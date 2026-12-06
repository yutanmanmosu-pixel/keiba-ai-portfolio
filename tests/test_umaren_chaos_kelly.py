"""umaren_chaos_kelly.py のテスト。portfolio Kelly の既知ケース（§35）、選定→sizing→settlement の順序（§34）、
simulation の bankroll 更新・丸め・cap、block bootstrap の配管。本物のデータは使わない。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from keiba_ai import umaren_chaos_kelly as ck  # noqa: E402


# ---------------------------------------------------------------------------------------------------------
# §35 portfolio Kelly optimizer
# ---------------------------------------------------------------------------------------------------------


def test_single_candidate_matches_classic_kelly():
    p, o = 0.10, 15.0
    f = ck.portfolio_kelly(np.array([p]), np.array([o]))
    assert f[0] == pytest.approx((p * o - 1) / (o - 1), abs=1e-4)


def test_negative_edge_gets_zero_allocation():
    f = ck.portfolio_kelly(np.array([0.05, 0.10]), np.array([10.0, 30.0]))   # EV 0.5 / 3.0
    assert f[0] == 0.0 and f[1] > 0


def test_two_candidates_fractions_are_sane_and_sum_below_one():
    f = ck.portfolio_kelly(np.array([0.08, 0.06]), np.array([20.0, 25.0]))
    assert (f >= 0).all() and f.sum() < 1.0
    # 期待log wealthが、各組を単独Kellyで賭けた場合以上になっている（portfolio最適解の妥当性）
    def elw(fr):
        p, o = np.array([0.08, 0.06]), np.array([20.0, 25.0])
        return np.sum(p * np.log(1 - fr.sum() + fr * o)) + (1 - p.sum()) * np.log(1 - fr.sum())
    solo = np.array([(0.08 * 20 - 1) / 19, 0.0])
    assert elw(f) >= elw(solo) - 1e-9


def test_probabilities_summing_to_more_than_one_are_clipped_not_crashing():
    f = ck.portfolio_kelly(np.array([0.6, 0.6]), np.array([3.0, 3.0]))
    assert np.isfinite(f).all() and f.sum() < 1.0


def test_pair_order_invariance():
    p, o = np.array([0.05, 0.09, 0.07]), np.array([25.0, 12.0, 18.0])
    f1 = ck.portfolio_kelly(p, o)
    f2 = ck.portfolio_kelly(p[::-1], o[::-1])[::-1]
    np.testing.assert_allclose(f1, f2, atol=1e-5)


def test_fractional_kelly_is_quarter_of_full_before_caps():
    p, o = np.array([0.06]), np.array([18.0])    # full ≈ 0.0047 → 1/4 ≈ 0.0012、capに当たらない
    applied, full = ck.kelly_fractions(p, o)
    assert applied[0] == pytest.approx(0.25 * full[0])


def test_per_pair_cap_and_race_cap_are_respected():
    p, o = np.array([0.30, 0.30, 0.30]), np.array([5.0, 5.0, 5.0])   # 強いedge → capに当たる
    applied, full = ck.kelly_fractions(p, o)
    assert (applied <= ck.PAIR_EXPOSURE_CAP + 1e-12).all()
    assert applied.sum() <= ck.RACE_EXPOSURE_CAP + 1e-12
    assert full.sum() > applied.sum()


def test_race_cap_scales_proportionally():
    p, o = np.array([0.18, 0.18, 0.18, 0.18, 0.18]), np.array([8.0, 8.0, 8.0, 8.0, 8.0])   # EV 1.44 ×5 → 1/4 Kellyの合計が5%を超える
    applied, full = ck.kelly_fractions(p, o)
    raw = np.minimum(ck.KELLY_FRACTION * full, ck.PAIR_EXPOSURE_CAP)
    assert raw.sum() > ck.RACE_EXPOSURE_CAP, "テスト前提: capが効く強さのedgeにする"
    assert applied.sum() == pytest.approx(ck.RACE_EXPOSURE_CAP)
    np.testing.assert_allclose(applied / applied.sum(), raw / raw.sum(), atol=1e-9)   # 比例縮小


def test_yen_stake_rounds_down_to_100():
    np.testing.assert_array_equal(ck.yen_stake(np.array([0.00149, 0.0025, 0.0]), 100_000.0), [100.0, 200.0, 0.0])


# ---------------------------------------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------------------------------------


def _toy_bets() -> pd.DataFrame:
    rows = [
        # 日1: 2レース。同時刻の群あり
        {"race_id": "r1", "race_date": "2023-01-01", "start_time": "1000", "year_eval": 2023, "ev_rank": 1, "pair_probability": 0.10,
         "predicted_final_odds": 15.0, "ev_projected": 1.5, "odds_final": 14.0, "hit": 1, "kelly_fraction": 0.01, "kelly_full_fraction": 0.04,
         "chaos_quartile": "Q1"},
        {"race_id": "r1", "race_date": "2023-01-01", "start_time": "1000", "year_eval": 2023, "ev_rank": 2, "pair_probability": 0.05,
         "predicted_final_odds": 22.0, "ev_projected": 1.1, "odds_final": 30.0, "hit": 0, "kelly_fraction": 0.002, "kelly_full_fraction": 0.008,
         "chaos_quartile": "Q1"},
        {"race_id": "r2", "race_date": "2023-01-01", "start_time": "1000", "year_eval": 2023, "ev_rank": 1, "pair_probability": 0.08,
         "predicted_final_odds": 20.0, "ev_projected": 1.6, "odds_final": 25.0, "hit": 0, "kelly_fraction": 0.005, "kelly_full_fraction": 0.02,
         "chaos_quartile": "Q3"},
        {"race_id": "r3", "race_date": "2023-01-01", "start_time": "1500", "year_eval": 2023, "ev_rank": 1, "pair_probability": 0.08,
         "predicted_final_odds": 20.0, "ev_projected": 1.6, "odds_final": 25.0, "hit": 1, "kelly_fraction": 0.01, "kelly_full_fraction": 0.04,
         "chaos_quartile": "Q2"},
        # 日2
        {"race_id": "r4", "race_date": "2023-01-08", "start_time": "1000", "year_eval": 2023, "ev_rank": 1, "pair_probability": 0.04,
         "predicted_final_odds": 28.0, "ev_projected": 1.12, "odds_final": 40.0, "hit": 0, "kelly_fraction": 0.0004, "kelly_full_fraction": 0.0016,
         "chaos_quartile": "Q4"},
    ]
    return pd.DataFrame(rows)


def test_simulate_flat_is_100_yen_per_pair_and_settles_with_actual_payout():
    rec = ck.simulate(_toy_bets(), "FLAT")
    assert rec["stake"].tolist() == [200.0, 100.0, 100.0, 100.0]
    assert rec["payout"].tolist() == [1400.0, 0.0, 2500.0, 0.0]
    assert rec["bankroll_after"].iloc[-1] == pytest.approx(100_000 + 1400 + 2500 - 500)


def test_simulate_kelly_uses_group_start_bankroll_and_updates_after_group():
    rec = ck.simulate(_toy_bets(), "KELLY")
    # r1・r2 は同時刻の群 → 両方とも開始時 100,000 で sizing
    assert rec.iloc[0]["bankroll_before"] == 100_000 and rec.iloc[1]["bankroll_before"] == 100_000
    assert rec.iloc[0]["stake"] == 100_000 * 0.01 + 100_000 * 0.002        # 1000 + 200
    assert rec.iloc[1]["stake"] == 500.0
    # 群 settle 後: 100000 + 1400*10... payout = 14.0*1000 = 14000, 損失 200+500 → 100000+14000-1000-200-500
    after_group = 100_000 + 14_000 - 1_000 - 200 - 500
    assert rec.iloc[0]["bankroll_after"] == pytest.approx(after_group) and rec.iloc[1]["bankroll_after"] == pytest.approx(after_group)
    # r3 は更新後の bankroll で sizing（100円丸め）
    assert rec.iloc[2]["bankroll_before"] == pytest.approx(after_group)
    assert rec.iloc[2]["stake"] == np.floor(after_group * 0.01 / 100) * 100
    # r4: 0.0004 × ~115k = 46円 → 100円未満は 0 円（zero allocation として数える）
    assert rec.iloc[3]["stake"] == 0.0 and rec.iloc[3]["n_zero_alloc"] == 1
    assert rec.iloc[3]["continuous_stake"] > 0


def test_simulate_kelly_stake_never_depends_on_results(monkeypatch):
    bets = _toy_bets()
    base = ck.simulate(bets, "KELLY")
    tampered = bets.copy()
    tampered["hit"] = 1 - tampered["hit"]
    tampered["odds_final"] = tampered["odds_final"] * 3
    after = ck.simulate(tampered, "KELLY")
    # 最初の群（結果がまだ無い時点）の stake は完全に同じ
    assert base.iloc[0]["stake"] == after.iloc[0]["stake"] and base.iloc[1]["stake"] == after.iloc[1]["stake"]
    # 以後の stake は bankroll 経由でしか変わらない（比率は同じ）
    assert base.iloc[2]["stake"] / base.iloc[2]["bankroll_before"] == pytest.approx(after.iloc[2]["stake"] / after.iloc[2]["bankroll_before"], abs=0.001)


def test_path_summary_consistency():
    bets = _toy_bets()
    rec = ck.simulate(bets, "KELLY")
    s = ck.path_summary(rec, bets, eligible_races=6)
    assert s["purchased_races"] == 4 and s["skipped_races"] == 2 and s["bets"] == 5 and s["hits"] == 2
    assert s["ending_bankroll"] == pytest.approx(rec["bankroll_after"].iloc[-1])
    assert s["profit_yen"] == pytest.approx(s["ending_bankroll"] - 100_000)
    assert s["log_wealth_growth"] == pytest.approx(np.log(s["ending_bankroll"] / 100_000))
    assert s["zero_allocation_selected_pairs"] == 1
    assert s["max_drawdown_yen"] >= 0 and not s["ruin"]["below_50pct"]["reached"]


def test_outlier_removal_reduces_ending_bankroll():
    bets = _toy_bets()
    rec = ck.simulate(bets, "KELLY")
    out = ck.outlier_dependence(bets, "KELLY", rec)
    assert out["drop_top1"]["ending_bankroll"] < rec["bankroll_after"].iloc[-1]
    assert out["top_payout_share"]["top1"] > 0.5


def test_block_bootstrap_keeps_within_day_order_and_returns_cis():
    bets = _toy_bets()
    b = ck.block_bootstrap_paths(bets, "KELLY", draws=20)
    assert b["draws"] == 20 and b["block"] == "1 race day"
    assert b["ending_bankroll_ci95"][0] <= b["ending_bankroll_mean"] <= b["ending_bankroll_ci95"][1]


def test_paired_block_bootstrap_of_identical_strategies_is_zero():
    bets = _toy_bets()
    d = ck.paired_block_bootstrap(bets, bets, "KELLY", draws=20)
    assert d["ending_bankroll_diff"]["mean"] == pytest.approx(0.0) and d["log_growth_diff"]["hi"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------------------------------------
# §34 順序の監査 / chaos cutoffs の PIT / selection_mask
# ---------------------------------------------------------------------------------------------------------


def test_static_audit_of_stage_sources():
    audit = ck.audit_sources()
    assert all(audit.values()), audit


def test_selection_mask_uses_only_chaos_and_training_cutoffs():
    scored = pd.DataFrame({"race_id": ["a", "b", "c", "d"], "chaos_score": [1.0, 2.0, 3.0, 4.0], "chaos_q50": 2.5, "chaos_q75": 3.5})
    assert ck.selection_mask(scored, "ALL").tolist() == [True] * 4
    assert ck.selection_mask(scored, "SKIP-HIGH-25").tolist() == [True, True, True, False]
    assert ck.selection_mask(scored, "HARD-ONLY-50").tolist() == [True, True, False, False]


def test_chaos_cutoffs_come_from_training_years_only():
    from test_umaren_race_volatility import _synthetic_world
    from keiba_ai import umaren_race_volatility as rv
    pairs, horses, finish = _synthetic_world(seed=3, races_per_year=240)
    race = rv.build_race_frame(pairs, horses, finish)
    base = ck.chaos_scores_with_cutoffs(race, (2023,))
    tampered = race.copy()
    mask = tampered["year"] == 2023
    tampered.loc[mask, "log_payout"] = np.random.default_rng(1).normal(9, 2, int(mask.sum()))
    tampered.loc[mask, "payout_yen"] = np.exp(tampered.loc[mask, "log_payout"])
    after = ck.chaos_scores_with_cutoffs(tampered, (2023,))
    np.testing.assert_allclose(base["chaos_score"].to_numpy(), after["chaos_score"].to_numpy())
    assert base["chaos_q75"].iloc[0] == after["chaos_q75"].iloc[0] and base["chaos_quartile"].tolist() == after["chaos_quartile"].tolist()


def test_strategy_registry_is_exactly_six_and_kelly_constants_fixed():
    assert len(ck.STRATEGIES) == 6
    assert ck.KELLY_FRACTION == 0.25 and ck.RACE_EXPOSURE_CAP == 0.05 and ck.PAIR_EXPOSURE_CAP == 0.02
    assert ck.STARTING_BANKROLL == 100_000 and ck.STAKE_UNIT == 100
