"""馬連V3 EV ceiling研究のテスト（要件28）。

- candidateが正確に3つ / ceiling境界1.20・1.50 / REFILL・NO-REFILLの挙動 / 最大5点 / 30倍cap無変更 /
  EV下限1.00無変更 / 100円均等 / Kellyなし / chaos filterなし / 未来データ非使用 / 2026-09-25以降の除外 /
  未来結果を改変しても historical metrics・ranking・最終推奨が変わらないこと。
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_umaren_v3_30x import drift_study_extended  # noqa: E402

from keiba_ai import umaren_v3_ev_ceiling as ec  # noqa: E402
from keiba_ai.umaren_v3_30x import BET_YEN, MAX_POINTS, build_year_frame, select_candidates  # noqa: E402


@pytest.fixture(scope="module")
def pairs() -> pd.DataFrame:
    return drift_study_extended(years=(2021, 2022, 2023), races_per_year=50, seed=5)


@pytest.fixture(scope="module")
def frame(pairs: pd.DataFrame) -> pd.DataFrame:
    return build_year_frame(pairs, 2023)


def _manual_frame() -> pd.DataFrame:
    """1レースに7組（EVが高い順に 1.80/1.60/1.40/1.25/1.15/1.05/0.95）。REFILLの繰り上がりを確実に作る。
    予測オッズはすべて30倍以下（capの影響を受けない）。"""
    evs = [1.80, 1.60, 1.40, 1.25, 1.15, 1.05, 0.95]
    rows = []
    for i, ev in enumerate(evs):
        odds = 20.0
        rows.append({"race_id": "20230101010101", "a": 1, "b": i + 2, "pair_probability": ev / odds,
                     "predicted_final_odds": odds, "ev_projected": ev, "ev_current": ev, "odds5": odds,
                     "odds_final": odds, "hit": 1 if i == 5 else 0, "q_um": ev / odds * 0.9,
                     "um_rank_in_race": i + 1})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------
# candidate定義（要件2/3）
# ---------------------------------------------------------------------------------------------------------


def test_exactly_three_candidates_with_fixed_ceilings() -> None:
    assert len(ec.CANDIDATES) == 3
    assert ec.CANDIDATES == {"A_NO_CEILING": None, "B_CEILING_1.50": 1.50, "C_CEILING_1.20": 1.20}
    assert ec.BASELINE_KEY == "A_NO_CEILING"


def test_no_extra_ceiling_values_anywhere_in_module() -> None:
    """要件3: 1.10 / 1.15 / 1.25 / 1.30 / 1.40 / 2.00 等を候補として追加していない。"""
    assert set(ec.CANDIDATES.values()) == {None, 1.50, 1.20}
    ceilings = [c for c in ec.CANDIDATES.values() if c is not None]
    for forbidden in (1.10, 1.15, 1.25, 1.30, 1.40, 2.00):
        assert forbidden not in ceilings


def test_ceiling_boundaries_are_inclusive() -> None:
    """要件2: 1.00 <= EV <= ceiling（境界は含む）。"""
    frame = _manual_frame()
    exactly = frame.assign(ev_projected=[1.50, 1.20, 1.00, 1.19, 1.21, 1.49, 1.51])
    c120 = ec.select_with_ceiling(exactly, ev_ceiling=1.20, mode=ec.REFILL)
    assert sorted(c120["ev_projected"].round(2)) == [1.00, 1.19, 1.20]      # 1.20は残る・1.21は落ちる
    c150 = ec.select_with_ceiling(exactly, ev_ceiling=1.50, mode=ec.REFILL, max_points=10)
    assert 1.50 in list(c150["ev_projected"].round(2)) and 1.51 not in list(c150["ev_projected"].round(2))


# ---------------------------------------------------------------------------------------------------------
# REFILL / NO-REFILL（要件4/5）
# ---------------------------------------------------------------------------------------------------------


def test_refill_promotes_lower_ev_candidates_into_top5() -> None:
    frame = _manual_frame()
    base = ec.select_with_ceiling(frame, ev_ceiling=None, mode=ec.REFILL)
    assert sorted(base["ev_projected"].tolist(), reverse=True) == [1.80, 1.60, 1.40, 1.25, 1.15]
    refill = ec.select_with_ceiling(frame, ev_ceiling=1.20, mode=ec.REFILL)
    # 1.80/1.60/1.40/1.25 が除外され、1.15 と 1.05 だけが残る（0.95 はEV下限未満なので入らない）
    assert sorted(refill["ev_projected"].tolist(), reverse=True) == [1.15, 1.05]
    assert len(refill) == 2


def test_no_refill_only_deletes_and_never_adds() -> None:
    frame = _manual_frame()
    base = ec.select_with_ceiling(frame, ev_ceiling=None, mode=ec.REFILL)
    no_refill = ec.select_with_ceiling(frame, ev_ceiling=1.20, mode=ec.NO_REFILL)
    assert no_refill["ev_projected"].tolist() == [1.15]          # top5のうち ceiling以下は1.15だけ
    base_keys = set(map(tuple, base[["race_id", "a", "b"]].to_numpy()))
    nr_keys = set(map(tuple, no_refill[["race_id", "a", "b"]].to_numpy()))
    assert nr_keys <= base_keys                                   # 新規追加が一切ない（補充しない）


def test_refill_and_no_refill_differ_when_lower_candidates_exist() -> None:
    frame = _manual_frame()
    refill = ec.select_with_ceiling(frame, ev_ceiling=1.20, mode=ec.REFILL)
    no_refill = ec.select_with_ceiling(frame, ev_ceiling=1.20, mode=ec.NO_REFILL)
    assert len(refill) == 2 and len(no_refill) == 1                # 1.05が補充で入るかどうかの差
    assert ec.exclusion_analysis(frame, ev_ceiling=1.20, mode=ec.NO_REFILL)["replaced_combo_count"] == 0
    assert ec.exclusion_analysis(frame, ev_ceiling=1.20, mode=ec.REFILL)["replaced_combo_count"] == 1


def test_invalid_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="mode"):
        ec.select_with_ceiling(_manual_frame(), ev_ceiling=1.20, mode="SOMETHING_ELSE")


# ---------------------------------------------------------------------------------------------------------
# 固定仕様が変わっていないこと（要件1）
# ---------------------------------------------------------------------------------------------------------


def test_fixed_spec_constants_unchanged() -> None:
    assert ec.PRIMARY_ODDS_CAP == 30.0
    assert ec.PRIMARY_EV_THRESHOLD == 1.00
    assert ec.MAX_POINTS == 5
    assert float(BET_YEN) == 100.0


def test_max_five_points_enforced(frame: pd.DataFrame) -> None:
    for ceiling in ec.CANDIDATES.values():
        selected = ec.select_with_ceiling(frame, ev_ceiling=ceiling, mode=ec.REFILL)
        if selected.empty:
            continue
        assert selected.groupby("race_id").size().max() <= MAX_POINTS


def test_odds_cap_30_and_ev_min_100_unchanged(frame: pd.DataFrame) -> None:
    for ceiling in ec.CANDIDATES.values():
        selected = ec.select_with_ceiling(frame, ev_ceiling=ceiling, mode=ec.REFILL)
        if selected.empty:
            continue
        assert selected["predicted_final_odds"].max() <= 30.0 + 1e-9
        assert selected["ev_projected"].min() >= 1.00 - 1e-9


def test_flat_100_yen_stake_and_no_kelly(frame: pd.DataFrame) -> None:
    from keiba_ai.umaren_v3_30x import bets_from_selection

    bets = bets_from_selection(ec.select_with_ceiling(frame, ev_ceiling=1.20, mode=ec.REFILL))
    assert not bets.empty
    assert bets["cost"].nunique() == 1 and float(bets["cost"].iloc[0]) == 100.0
    source = inspect.getsource(ec)
    for forbidden in ("kelly_fraction", "portfolio_kelly", "umaren_chaos_kelly", "chaos_score"):
        assert forbidden not in source.lower().replace("kellyなし", "").replace("kelly: false", "")


def test_no_race_filter_or_chaos_filter_imported() -> None:
    source = inspect.getsource(ec)
    assert "umaren_chaos_kelly" not in source
    assert "umaren_race_volatility" not in source


# ---------------------------------------------------------------------------------------------------------
# forward holdout（要件6/7。最重要）
# ---------------------------------------------------------------------------------------------------------


def test_forward_holdout_cutoff_is_20260925() -> None:
    assert ec.FORWARD_HOLDOUT_CUTOFF == "20260925"
    assert ec.DEV_YEARS == (2022, 2023, 2024)
    assert ec.REFERENCE_YEARS == (2025, 2026)


def test_enforce_no_forward_holdout_removes_cutoff_onward() -> None:
    pairs = pd.DataFrame({"race_id": ["20260924010101", "20260925010101", "20260926010101", "20220101010101"],
                          "hit": [0, 1, 1, 0]})
    kept = ec.enforce_no_forward_holdout(pairs)
    assert sorted(kept["race_id"]) == ["20220101010101", "20260924010101"]


def test_run_all_only_loads_through_the_holdout_safe_loader() -> None:
    """run_all が pairs を読むのは load_pairs_holdout_safe 経由だけ（read_pickleを直接呼ばない）。"""
    source = inspect.getsource(ec.run_all)
    assert "load_pairs_holdout_safe" in source
    assert "read_pickle" not in source


def test_selection_never_touches_result_columns() -> None:
    """要件7: 選定は predicted_final_odds と ev_projected だけ（odds_final・hit・payoutを参照しない）。"""
    func = ec.select_with_ceiling
    body = inspect.getsource(func).split(func.__doc__)[-1] if func.__doc__ else inspect.getsource(func)
    for forbidden in ('["odds_final"]', "['odds_final']", '["hit"]', "['hit']", '["payout"]', "['payout']"):
        assert forbidden not in body


def _pipeline_metrics(frames_by_year: dict[int, pd.DataFrame]) -> dict[str, object]:
    """candidate選択に使う historical metrics 一式（ranking と最終推奨まで）。"""
    dev_pool = ec.pooled(frames_by_year, ec.DEV_YEARS)
    ref_pool = ec.pooled(frames_by_year, ec.REFERENCE_YEARS) if any(y in frames_by_year for y in ec.REFERENCE_YEARS) else dev_pool
    dev = {k: ec.evaluate_candidate(dev_pool, ev_ceiling=c) for k, c in ec.CANDIDATES.items()}
    ref = {k: ec.evaluate_candidate(ref_pool, ev_ceiling=c) for k, c in ec.CANDIDATES.items()}
    yearly = {k: ec.yearly_evaluation(frames_by_year, ec.DEV_YEARS, ev_ceiling=c) for k, c in ec.CANDIDATES.items()}
    paired = {"B_CEILING_1.50": ec.paired_bootstrap_ceiling(dev_pool, ceiling_a=1.50, ceiling_b=None, draws=200),
              "C_CEILING_1.20": ec.paired_bootstrap_ceiling(dev_pool, ceiling_a=1.20, ceiling_b=None, draws=200)}
    coverage = ec.coverage_block(dev)
    flags = ec.priority_flags(dev, yearly, ref, paired, coverage)
    return {"roi": {k: v["roi_pct"] for k, v in dev.items()}, "bets": {k: v["total_bets"] for k, v in dev.items()},
            "worst_year": {k: v["worst_year_roi_pct"] for k, v in yearly.items()},
            "flags": flags, "decision": ec.choose_forward_candidate(flags)}


def test_future_result_mutation_does_not_change_metrics_ranking_or_recommendation() -> None:
    """要件7: 2026-09-25以降の result / payout / final odds / hit を改変しても、historical metrics・
    candidate ranking・最終推奨が一切変わらない（そもそも guard で行ごと除外されるため）。"""
    # 2023年ぶんの frame を作るには step1(=2021以前) と tune(=2022) が必要。評価年は1年だけで十分
    # （pooled / yearly_evaluation は frames_by_year に無い年を自動で飛ばす）。
    base_pairs = drift_study_extended(years=(2021, 2022, 2023), races_per_year=40, seed=11)
    future = base_pairs[base_pairs["year"] == 2023].head(200).copy()
    future["race_id"] = "202609260101" + future.groupby("race_id").ngroup().astype(str).str.zfill(2)
    future["year"] = 2026
    contaminated = pd.concat([base_pairs, future], ignore_index=True)

    safe = ec.enforce_no_forward_holdout(contaminated)
    safe = safe[safe["odds_final"].notna()].reset_index(drop=True)
    frames = {2023: build_year_frame(safe, 2023)}
    before = _pipeline_metrics(frames)

    rng = np.random.default_rng(99)
    mutated = contaminated.copy()
    mask = mutated["race_id"].astype(str).str[:8] >= ec.FORWARD_HOLDOUT_CUTOFF
    assert mask.sum() > 0
    mutated.loc[mask, "hit"] = rng.integers(0, 2, int(mask.sum()))
    mutated.loc[mask, "odds_final"] = rng.uniform(1.0, 500.0, int(mask.sum()))
    safe2 = ec.enforce_no_forward_holdout(mutated)
    safe2 = safe2[safe2["odds_final"].notna()].reset_index(drop=True)
    frames2 = {2023: build_year_frame(safe2, 2023)}
    after = _pipeline_metrics(frames2)

    assert before["roi"] == after["roi"]
    assert before["bets"] == after["bets"]
    assert before["worst_year"] == after["worst_year"]
    assert before["decision"]["forward_candidate"] == after["decision"]["forward_candidate"]
    assert before["flags"] == after["flags"]


# ---------------------------------------------------------------------------------------------------------
# 集計の健全性（要件8〜21）
# ---------------------------------------------------------------------------------------------------------


def test_evaluate_candidate_reports_required_fields(frame: pd.DataFrame) -> None:
    result = ec.evaluate_candidate(frame, ev_ceiling=None)
    for key in ("purchase_races", "total_bets", "hits", "hit_rate_pct", "total_stake_yen", "payout_yen", "profit_yen",
                "roi_pct", "avg_bets_per_purchase_race", "max_losing_streak_races", "max_drawdown_yen",
                "roi_ci95", "roi_ci_lower", "roi_ci_upper", "race_profit_variance", "daily_profit_variance",
                "monthly_profit_variance", "profitable_day_pct", "median_daily_profit_yen", "worst_day", "best_day"):
        assert key in result, key
    assert result["total_stake_yen"] == pytest.approx(result["total_bets"] * 100.0)


def test_max_drawdown_is_non_negative_and_zero_when_no_bets() -> None:
    empty = pd.DataFrame(columns=["race_id", "cost", "payout"])
    assert ec.max_drawdown_yen(empty) == 0.0
    bets = pd.DataFrame({"race_id": ["20230101010101", "20230102010101", "20230103010101"],
                         "cost": [100.0, 100.0, 100.0], "payout": [0.0, 0.0, 500.0]})
    assert ec.max_drawdown_yen(bets) == pytest.approx(200.0)      # 2連敗ぶんが最大DD


def test_paired_bootstrap_is_race_level_not_bet_level(frame: pd.DataFrame) -> None:
    result = ec.paired_bootstrap_ceiling(frame, ceiling_a=1.20, ceiling_b=None, draws=300)
    assert result["unit"] == "race"
    source = inspect.getsource(ec.paired_bootstrap_ceiling)
    assert "groupby(\"race_id\")" in inspect.getsource(ec._per_race_cost_payout)
    assert "n = len(target_races)" in source          # resampleの単位がrace数であること
    assert result["n_valid_draws"] == 300


def test_paired_bootstrap_identical_candidates_gives_zero_difference(frame: pd.DataFrame) -> None:
    result = ec.paired_bootstrap_ceiling(frame, ceiling_a=1.20, ceiling_b=1.20, draws=200)
    assert result["mean_roi_diff_pt"] == pytest.approx(0.0, abs=1e-9)
    assert result["ci95_lower_pt"] == pytest.approx(0.0, abs=1e-9)


def test_ev_bins_match_the_required_five(frame: pd.DataFrame) -> None:
    assert ec.EV_BIN_LABELS == ["1.00-1.05", "1.05-1.10", "1.10-1.20", "1.20-1.50", "1.50+"]
    rows = ec.ev_bin_honesty(frame)
    assert [r["bin"] for r in rows] == ec.EV_BIN_LABELS


def test_odds_buckets_are_coarse_only() -> None:
    assert ec.ODDS_BUCKET_LABELS == ["<=10", "10-20", "20-30"]
    assert len(ec.ODDS_BUCKET_EDGES) == 4


def test_rank_interaction_covers_ranks_one_to_five(frame: pd.DataFrame) -> None:
    rows = ec.rank_interaction(frame)
    assert list(rows) == ["1", "2", "3", "4", "5"]
    for value in rows.values():
        assert set(value) == {"high_ev_1.20plus", "low_ev_below_1.20"}


def test_coverage_block_reports_reduction_versus_baseline(frame: pd.DataFrame) -> None:
    dev = {k: ec.evaluate_candidate(frame, ev_ceiling=c) for k, c in ec.CANDIDATES.items()}
    coverage = ec.coverage_block(dev)
    assert coverage[ec.BASELINE_KEY]["bets_reduction_pct"] == pytest.approx(0.0)
    assert coverage["C_CEILING_1.20"]["bets_reduction_pct"] >= 0.0


def test_freeze_manifest_is_prepared_but_not_applied() -> None:
    manifest = ec.build_freeze_manifest("C_CEILING_1.20")
    assert manifest["applied"] is False
    assert manifest["odds_cap"] == 30.0 and manifest["ev_minimum"] == 1.00
    assert manifest["ev_maximum"] == 1.20 and manifest["max_bets"] == 5 and manifest["flat_stake_yen"] == 100.0
    assert manifest["kelly"] is False and manifest["race_filter"] is None
    assert "承認" in manifest["note"]


def test_decision_defaults_to_no_ceiling_when_nothing_passes() -> None:
    flags = {"B_CEILING_1.50": {"all_checks_pass": False, "passed_checks": 3},
             "C_CEILING_1.20": {"all_checks_pass": False, "passed_checks": 5}}
    decision = ec.choose_forward_candidate(flags)
    assert decision["forward_candidate"] == "A_NO_CEILING" and decision["changed"] is False


def test_decision_prefers_looser_ceiling_when_both_pass() -> None:
    flags = {"B_CEILING_1.50": {"all_checks_pass": True, "passed_checks": 8},
             "C_CEILING_1.20": {"all_checks_pass": True, "passed_checks": 8}}
    decision = ec.choose_forward_candidate(flags)
    assert decision["forward_candidate"] == "B_CEILING_1.50" and decision["changed"] is True


def test_selection_matches_select_candidates_when_no_ceiling(frame: pd.DataFrame) -> None:
    """A（上限なし）は既存の select_candidates（現行primary）とまったく同じ選定になる。"""
    mine = ec.select_with_ceiling(frame, ev_ceiling=None, mode=ec.REFILL).sort_values(["race_id", "a", "b"]).reset_index(drop=True)
    existing = select_candidates(frame, odds_cap=30.0, ev_threshold=1.00, max_points=5).sort_values(["race_id", "a", "b"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, existing)
