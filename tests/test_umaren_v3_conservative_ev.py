"""馬連V3 EV_projected vs conservative EV 研究のテスト（要件36）。

- primary candidateが正確に2つ / AはEV_projected・Bはev_lower_projectedで**選定もranking**をする /
  pair_probabilityがA/Bで同一 / 30倍cap同一 / 最大5点 / 100円均等 / race filterなし / Kellyなし /
  新しい閾値を試していない / 未来データ非使用 / 2026-09-25以降の除外 / 未来結果の改変不変性 /
  Aの既存V3再現 / conservative の PIT 再構成 / **判定が reference を見る前に確定していること**。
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

from keiba_ai import umaren_v3_conservative_ev as cv  # noqa: E402
from keiba_ai.umaren_forward import UNC_A as PROD_UNC_A  # noqa: E402
from keiba_ai.umaren_forward import UNC_B as PROD_UNC_B  # noqa: E402
from keiba_ai.umaren_v3_30x import BET_YEN, MAX_POINTS, build_year_frame, select_candidates  # noqa: E402


@pytest.fixture(scope="module")
def pairs() -> pd.DataFrame:
    return drift_study_extended(years=(2021, 2022, 2023), races_per_year=60, seed=13)


@pytest.fixture(scope="module")
def frame(pairs: pd.DataFrame) -> pd.DataFrame:
    return cv.add_conservative_columns(build_year_frame(pairs, 2023))


# ---------------------------------------------------------------------------------------------------------
# 要件0/1: candidate定義と conservative EV の定義
# ---------------------------------------------------------------------------------------------------------


def test_exactly_two_primary_candidates() -> None:
    assert len(cv.CANDIDATES) == 2
    assert cv.CANDIDATES == {"A_PROJECTED": "ev_projected", "B_CONSERVATIVE": "ev_lower_projected"}
    assert cv.BASELINE_KEY == "A_PROJECTED"


def test_conservative_definition_matches_production_formula(frame: pd.DataFrame) -> None:
    """要件1・9: 本番 umaren_forward_b と同一式（p_lower × **点**予測オッズ）であること。"""
    p = frame["pair_probability"].to_numpy()
    expected_std = p * np.exp(PROD_UNC_A + PROD_UNC_B * np.log(p))
    expected_lower = np.clip(p - expected_std, 0.0, None)
    expected_ev = expected_lower * frame["predicted_final_odds"].to_numpy()
    np.testing.assert_allclose(frame["p_std"].to_numpy(), expected_std, rtol=1e-12)
    np.testing.assert_allclose(frame["p_lower"].to_numpy(), expected_lower, rtol=1e-12)
    np.testing.assert_allclose(frame["ev_lower_projected"].to_numpy(), expected_ev, rtol=1e-12)


def test_conservative_uses_the_same_point_odds_forecast_not_a_quantile(frame: pd.DataFrame) -> None:
    """馬連の conservative EV は『確率の下側』で、オッズ予測は点予測のまま（下側オッズ予測ではない）。"""
    definition = cv.conservative_definition()
    assert definition["is_quantile_of_odds"] is False
    assert definition["UNC_A"] == PROD_UNC_A and definition["UNC_B"] == PROD_UNC_B
    # ev_lower / ev_projected は「確率の縮小率」だけで決まり、オッズには依存しない
    ratio = frame["ev_lower_projected"] / frame["ev_projected"]
    expected = 1.0 - np.exp(PROD_UNC_A + PROD_UNC_B * np.log(frame["pair_probability"].to_numpy()))
    np.testing.assert_allclose(ratio.to_numpy(), expected, rtol=1e-10)


def test_conservative_is_always_lower_than_projected(frame: pd.DataFrame) -> None:
    assert (frame["ev_lower_projected"] < frame["ev_projected"]).all()


def test_shrink_ratio_is_nearly_uniform(frame: pd.DataFrame) -> None:
    """要件27の機構確認: 不確実性による差別化がほとんど無く、ほぼ一律に約4〜5%縮めるだけ。"""
    mech = cv.conservative_mechanism(frame)
    assert mech["is_nearly_uniform"] is True
    assert 0.93 < mech["shrink_ratio_mean"] < 0.98


# ---------------------------------------------------------------------------------------------------------
# 要件3〜6: 固定条件と選定指標
# ---------------------------------------------------------------------------------------------------------


def test_b_uses_conservative_for_both_selection_and_ranking(frame: pd.DataFrame) -> None:
    """要件5: EV_projectedで選んでからconservativeを表示するだけ、ではないこと。"""
    b = cv.select_by_metric(frame, metric="ev_lower_projected")
    assert (b["ev_lower_projected"] >= cv.PRIMARY_EV_THRESHOLD - 1e-12).all()          # 閾値も conservative
    per_race = b.groupby("race_id")
    for _, part in per_race:
        ordered = part.sort_values("ev_rank")
        assert ordered["ev_lower_projected"].is_monotonic_decreasing                    # rankingも conservative
    source = inspect.getsource(cv.select_by_metric)
    assert 'frame[metric]' in source.replace('eligible[metric]', 'frame[metric]')       # metric で閾値・rank


def test_a_uses_ev_projected(frame: pd.DataFrame) -> None:
    a = cv.select_by_metric(frame, metric="ev_projected")
    assert (a["ev_projected"] >= cv.PRIMARY_EV_THRESHOLD - 1e-12).all()


def test_same_pair_probability_for_both(frame: pd.DataFrame) -> None:
    """要件20: 確率モデルは同一。選定の違いだけ。"""
    a = cv.select_by_metric(frame, metric="ev_projected").set_index(["race_id", "a", "b"])["pair_probability"]
    b = cv.select_by_metric(frame, metric="ev_lower_projected").set_index(["race_id", "a", "b"])["pair_probability"]
    common = a.index.intersection(b.index)
    assert len(common) > 0
    np.testing.assert_allclose(a.loc[common].to_numpy(), b.loc[common].to_numpy(), rtol=1e-12)


def test_same_30x_cap_and_max5_and_flat_stake(frame: pd.DataFrame) -> None:
    from keiba_ai.umaren_v3_30x import bets_from_selection

    assert cv.PRIMARY_ODDS_CAP == 30.0 and cv.PRIMARY_EV_THRESHOLD == 1.00 and cv.MAX_POINTS == 5 and float(BET_YEN) == 100.0
    for metric in cv.CANDIDATES.values():
        selected = cv.select_by_metric(frame, metric=metric)
        assert selected["predicted_final_odds"].max() <= 30.0 + 1e-9        # cap は両方とも predicted_final_odds
        assert selected.groupby("race_id").size().max() <= MAX_POINTS
        bets = bets_from_selection(selected)
        assert bets["cost"].nunique() == 1 and float(bets["cost"].iloc[0]) == 100.0


def test_no_kelly_no_race_filter_no_new_thresholds() -> None:
    """要件31/32: 新しい閾値grid・blend率・min(projected, current)を導入していないことを構造で確認する
    （EV_BIN_EDGES の 1.05 等は要件19が指定した honesty bin なので閾値探索ではない）。"""
    source = inspect.getsource(cv)
    assert "umaren_chaos_kelly" not in source and "umaren_race_volatility" not in source
    assert "kelly_fraction" not in source.lower()
    # 閾値・上限の grid や blend 用の定数を一切持たない
    for forbidden_name in ("EV_MIN_GRID", "EV_THRESHOLD_GRID", "ODDS_CAP_GRID", "BLEND", "blend_weight", "CEILING"):
        assert not hasattr(cv, forbidden_name), forbidden_name
    # min(predicted_final_odds, odds5) のような新しい heuristic を作っていない（要件32）
    assert "np.minimum" not in source and "np.fmin" not in source
    # 選定の閾値・上限は本番固定値のみ
    assert cv.PRIMARY_EV_THRESHOLD == 1.00 and cv.PRIMARY_ODDS_CAP == 30.0
    signature = inspect.signature(cv.select_by_metric)
    assert signature.parameters["ev_min"].default == cv.PRIMARY_EV_THRESHOLD
    assert signature.parameters["odds_cap"].default == cv.PRIMARY_ODDS_CAP
    assert signature.parameters["max_points"].default == MAX_POINTS
    # モジュール内のどの呼び出しも、閾値・上限・点数に**本番定数以外のリテラル値を渡していない**
    import re

    allowed = {"PRIMARY_EV_THRESHOLD", "PRIMARY_ODDS_CAP", "MAX_POINTS"}
    for keyword in ("ev_min", "ev_threshold", "odds_cap", "max_points"):
        for value in re.findall(rf"\b{keyword}=([A-Za-z_][A-Za-z_0-9]*|[0-9.]+)", source):
            assert value in allowed, f"{keyword}={value} は本番定数以外の値"


def test_selection_never_reads_result_columns() -> None:
    func = cv.select_by_metric
    body = inspect.getsource(func).split(func.__doc__)[-1] if func.__doc__ else inspect.getsource(func)
    for forbidden in ('["odds_final"]', "['odds_final']", '["hit"]', "['hit']", '["payout"]', "['payout']"):
        assert forbidden not in body


# ---------------------------------------------------------------------------------------------------------
# 要件10: A の既存V3再現
# ---------------------------------------------------------------------------------------------------------


def test_candidate_a_reproduces_existing_v3_selection(frame: pd.DataFrame) -> None:
    mine = cv.select_by_metric(frame, metric="ev_projected").sort_values(["race_id", "a", "b"]).reset_index(drop=True)
    existing = select_candidates(frame, odds_cap=30.0, ev_threshold=1.00, max_points=5).sort_values(["race_id", "a", "b"]).reset_index(drop=True)
    assert len(mine) == len(existing)
    pd.testing.assert_frame_equal(mine[["race_id", "a", "b", "ev_projected"]], existing[["race_id", "a", "b", "ev_projected"]])


# ---------------------------------------------------------------------------------------------------------
# 要件16: B-only は ranking 変化でしか発生しない（Bの閾値はAより必ず厳しい）
# ---------------------------------------------------------------------------------------------------------


def test_b_only_can_only_come_from_ranking_change(frame: pd.DataFrame) -> None:
    b_only = cv.b_only_analysis(frame)
    if b_only.get("bets"):
        assert b_only["failed_a_ev_threshold"] == 0
        assert b_only["cause_is_ranking_change_only"] is True


def test_overlap_counts_are_consistent(frame: pd.DataFrame) -> None:
    o = cv.selection_overlap(frame)
    assert o["both"] + o["a_only"] == o["a_selected"]
    assert o["both"] + o["b_only"] == o["b_selected"]
    assert 0.0 <= o["jaccard"] <= 1.0


# ---------------------------------------------------------------------------------------------------------
# 要件7/8: forward holdout
# ---------------------------------------------------------------------------------------------------------


def test_cutoff_and_period_labels() -> None:
    assert cv.FORWARD_HOLDOUT_CUTOFF == "20260925"
    assert cv.DEV_YEARS == (2022, 2023, 2024) and cv.REFERENCE_YEARS == (2025, 2026)


def test_enforce_no_forward_holdout_removes_cutoff_onward() -> None:
    frame = pd.DataFrame({"race_id": ["20260924010101", "20260925010101", "20261001010101"], "hit": [0, 1, 1]})
    kept = cv.enforce_no_forward_holdout(frame)
    assert list(kept["race_id"]) == ["20260924010101"]


def test_run_all_loads_only_through_holdout_safe_loader() -> None:
    source = inspect.getsource(cv.run_all)
    assert "load_pairs_holdout_safe" in source and "read_pickle" not in source


def _historical_pipeline(frames: dict[int, pd.DataFrame]) -> dict[str, object]:
    pool = cv.pooled(frames, cv.DEV_YEARS)
    dev = {k: cv.evaluate_candidate(pool, metric=m) for k, m in cv.CANDIDATES.items()}
    yearly = {k: cv.yearly_evaluation(frames, cv.DEV_YEARS, metric=m) for k, m in cv.CANDIDATES.items()}
    paired = cv.paired_bootstrap(pool, metric_a="ev_lower_projected", metric_b="ev_projected", draws=200)
    coverage = cv.coverage_block(dev)
    honesty = {k: cv.ev_honesty(pool, metric=m) for k, m in cv.CANDIDATES.items()}
    optimism = cv.selection_induced_optimism(pool)
    decision = cv.decide_from_development_only(dev, yearly, paired, coverage, honesty, optimism)
    return {"roi": {k: v["roi_pct"] for k, v in dev.items()}, "bets": {k: v["total_bets"] for k, v in dev.items()},
            "overlap": cv.selection_overlap(pool), "paired": paired,
            "decision": decision["decision"], "checks": decision["checks"]}


def test_future_result_mutation_does_not_change_historical_comparison() -> None:
    """要件8: 2026-09-25以降の結果を改変しても historical metrics と A/B比較が変わらない。"""
    base = drift_study_extended(years=(2021, 2022, 2023), races_per_year=40, seed=17)
    future = base[base["year"] == 2023].head(240).copy()
    future["race_id"] = "202610010101" + future.groupby("race_id").ngroup().astype(str).str.zfill(2)
    future["year"] = 2026
    contaminated = pd.concat([base, future], ignore_index=True)

    safe = cv.enforce_no_forward_holdout(contaminated)
    safe = safe[safe["odds_final"].notna()].reset_index(drop=True)
    before = _historical_pipeline({2023: cv.add_conservative_columns(build_year_frame(safe, 2023))})

    rng = np.random.default_rng(5)
    mutated = contaminated.copy()
    mask = mutated["race_id"].astype(str).str[:8] >= cv.FORWARD_HOLDOUT_CUTOFF
    assert mask.sum() > 0
    mutated.loc[mask, "hit"] = rng.integers(0, 2, int(mask.sum()))
    mutated.loc[mask, "odds_final"] = rng.uniform(1.0, 400.0, int(mask.sum()))
    safe2 = cv.enforce_no_forward_holdout(mutated)
    safe2 = safe2[safe2["odds_final"].notna()].reset_index(drop=True)
    after = _historical_pipeline({2023: cv.add_conservative_columns(build_year_frame(safe2, 2023))})

    assert before["roi"] == after["roi"]
    assert before["bets"] == after["bets"]
    assert before["overlap"] == after["overlap"]
    assert before["paired"] == after["paired"]
    assert before["decision"] == after["decision"] and before["checks"] == after["checks"]


# ---------------------------------------------------------------------------------------------------------
# 要件9: conservative の PIT 再構成（評価年を使わない）
# ---------------------------------------------------------------------------------------------------------


def test_conservative_reconstruction_is_pit_safe(pairs: pd.DataFrame) -> None:
    """評価年(2023)の結果列を壊しても、選定に使う p / predicted_final_odds / ev_lower_projected は変わらない
    （＝選定材料が結果に依存していない）。"""
    clean = cv.add_conservative_columns(build_year_frame(pairs, 2023))
    broken = pairs.copy()
    mask = broken["year"] == 2023
    rng = np.random.default_rng(3)
    broken.loc[mask, "hit"] = rng.integers(0, 2, int(mask.sum()))
    broken.loc[mask, "odds_final"] = rng.uniform(1.0, 300.0, int(mask.sum()))
    after = cv.add_conservative_columns(build_year_frame(broken, 2023))
    for column in ("pair_probability", "predicted_final_odds", "ev_projected", "p_lower", "ev_lower_projected"):
        np.testing.assert_allclose(clean[column].to_numpy(), after[column].to_numpy(), rtol=1e-12)


def test_definition_records_pit_caveat_for_unc_constants() -> None:
    definition = cv.conservative_definition()
    assert "2025" in definition["uncertainty_provenance"]
    assert definition["pit_caveat"]


# ---------------------------------------------------------------------------------------------------------
# 要件29: reference を見る前に判定が確定していること
# ---------------------------------------------------------------------------------------------------------


def test_decision_function_cannot_see_reference() -> None:
    """シグネチャに reference 由来の引数が無いことを固定する（要件29をコードで担保）。"""
    params = list(inspect.signature(cv.decide_from_development_only).parameters)
    assert params == ["dev", "dev_yearly", "paired_dev", "coverage", "honesty_dev", "optimism_dev"]
    for name in params:
        assert "ref" not in name.lower()
    # 本体が reference 期間のデータに触る手段を持たない（docstring と返り値の説明文はヒットに数えない）
    func = cv.decide_from_development_only
    body = inspect.getsource(func).split(func.__doc__)[-1]
    for forbidden in ("REFERENCE_YEARS", "pooled(", "evaluate_candidate(", "build_year_frame(", "ALL_YEARS"):
        assert forbidden not in body, forbidden
    # 返り値には「referenceを使っていない」ことが明示される
    assert '"reference_used": False' in body


def test_run_all_computes_decision_before_reference() -> None:
    """run_all のソース上で、判定→freeze→reference の順序になっている。"""
    source = inspect.getsource(cv.run_all)
    decision_at = source.index("decide_from_development_only")
    reference_at = source.index("ref_pool = pooled(frames, REFERENCE_YEARS)")
    assert decision_at < reference_at
    assert source.index("frozen_at") < reference_at


def test_decision_defaults_to_a_when_checks_fail(frame: pd.DataFrame) -> None:
    dev = {k: cv.evaluate_candidate(frame, metric=m) for k, m in cv.CANDIDATES.items()}
    yearly = {k: cv.yearly_evaluation({2023: frame}, (2023,), metric=m) for k, m in cv.CANDIDATES.items()}
    paired = {"roi_diff_ci95": [-5.0, 5.0]}
    coverage = cv.coverage_block(dev)
    honesty = {k: cv.ev_honesty(frame, metric=m) for k, m in cv.CANDIDATES.items()}
    optimism = {"B_reduces_optimism_vs_A": False}
    decision = cv.decide_from_development_only(dev, yearly, paired, coverage, honesty, optimism)
    assert decision["decision"] == "A_PROJECTED" and decision["changed"] is False
    assert decision["reference_used"] is False


# ---------------------------------------------------------------------------------------------------------
# 集計の健全性
# ---------------------------------------------------------------------------------------------------------


def test_paired_bootstrap_is_race_level_and_reports_both_diffs(frame: pd.DataFrame) -> None:
    result = cv.paired_bootstrap(frame, metric_a="ev_lower_projected", metric_b="ev_projected", draws=300)
    assert result["unit"] == "race" and result["n_valid_draws"] == 300
    assert "roi_diff_ci95" in result and "profit_diff_ci95" in result
    assert "groupby(\"race_id\")" in inspect.getsource(cv._per_race)


def test_paired_bootstrap_identical_metric_is_zero(frame: pd.DataFrame) -> None:
    result = cv.paired_bootstrap(frame, metric_a="ev_projected", metric_b="ev_projected", draws=200)
    assert result["roi_diff_mean_pt"] == pytest.approx(0.0, abs=1e-9)
    assert result["profit_diff_mean_yen"] == pytest.approx(0.0, abs=1e-9)


def test_odds_error_stats_rates_sum_to_100(frame: pd.DataFrame) -> None:
    stats = cv._odds_error_stats(frame)
    assert stats["overprediction_rate_pct"] + stats["underprediction_rate_pct"] == pytest.approx(100.0, abs=1e-6)


def test_ev_bins_are_the_required_five(frame: pd.DataFrame) -> None:
    assert cv.EV_BIN_LABELS == ["1.00-1.05", "1.05-1.10", "1.10-1.20", "1.20-1.50", "1.50+"]
    assert [r["bin"] for r in cv.ev_honesty(frame, metric="ev_projected")] == cv.EV_BIN_LABELS


def test_invalid_metric_rejected(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="metric"):
        cv.select_by_metric(frame, metric="ev_current")


def test_freeze_manifest_not_applied() -> None:
    manifest = cv.build_freeze_manifest("B_CONSERVATIVE")
    assert manifest["applied"] is False
    assert manifest["selection_metric"] == "ev_lower_projected"
    assert manifest["odds_cap_on_predicted_final_odds"] == 30.0 and manifest["selection_threshold"] == 1.00
    assert manifest["max_bets"] == 5 and manifest["flat_stake_yen"] == 100.0
    assert manifest["kelly"] is False and manifest["race_filter"] is None
    assert "承認" in manifest["note"]
