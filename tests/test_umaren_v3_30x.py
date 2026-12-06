"""馬連 UMAREN-V3-30X-EV 戦略候補（umaren_v3_30x.py）のテスト。historical research専用・購入ルールではない。
点数選択ロジックの正しさ・PIT（実確定オッズ/払戻/結果を選定に使わない）・既存Bモデルとの整合を中心に。"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from test_umaren import synthetic_study  # noqa: E402

from keiba_ai import umaren_v3_30x as v3  # noqa: E402
from keiba_ai.umaren_runner import BET_YEN  # noqa: E402


def drift_study_extended(years=(2019, 2020, 2021, 2022, 2023, 2024), races_per_year=60, seed=0):
    """test_umaren.drift_study と同じ作り（odds_final を odds5 とノイズから合成）だが、年範囲を拡張できる版。"""
    pairs, _ = synthetic_study(years=years, races_per_year=races_per_year, seed=seed)
    rng = np.random.default_rng(seed + 1)
    pairs["odds_final"] = pairs["odds5"] * np.exp(rng.normal(0.0, 0.1, len(pairs)) + 0.05 * pairs["log_um"])
    return pairs


@pytest.fixture(scope="module")
def pairs():
    return drift_study_extended()


@pytest.fixture(scope="module")
def frame_2024(pairs):
    return v3.build_year_frame(pairs, 2024)


# ---------------------------------------------------------------------------------------------------------
# 要件17: PIT / leakage（最重要）
# ---------------------------------------------------------------------------------------------------------


def test_select_candidates_source_never_references_result_columns():
    """docstring内の「odds_final・hit は使わない」という説明文はヒットに数えない（実際の列アクセス
    frame["odds_final"] のような角括弧アクセスの有無だけを見る）。"""
    func = v3.select_candidates
    body_only = inspect.getsource(func).split(func.__doc__)[-1] if func.__doc__ else inspect.getsource(func)
    forbidden = ('["odds_final"]', "['odds_final']", '["hit"]', "['hit']", '["payout"]', "['payout']")
    hits = [w for w in forbidden if w in body_only]
    assert not hits, f"select_candidates が結果列に触れています: {hits}"


def test_selection_is_unchanged_when_actual_final_odds_and_hit_are_altered_after_the_fact(frame_2024):
    """選定（select_candidates）を固定した後に odds_final・hit をどう書き換えても、選ばれる組・順位は変わらない
    （＝選定が pair_probability / predicted_final_odds / ev_projected だけで決まっていることの直接確認）。"""
    base = v3.select_candidates(frame_2024, odds_cap=30.0, ev_threshold=1.0, max_points=5)
    tampered = frame_2024.copy()
    rng = np.random.default_rng(11)
    tampered["odds_final"] = tampered["odds_final"] * rng.uniform(0.1, 20.0, len(tampered))
    tampered["hit"] = rng.integers(0, 2, len(tampered))
    after = v3.select_candidates(tampered, odds_cap=30.0, ev_threshold=1.0, max_points=5)
    pd.testing.assert_frame_equal(
        base[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True),
        after[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True),
    )


def test_build_year_frame_never_uses_evaluation_year_final_odds_or_hit(pairs):
    """build_year_frame（predict_ratios・fit_gamma・fit_lambda・shrinkの組み合わせ）が、評価年自身の確定オッズ・
    的中を一切使っていないこと（個々の部品は test_umaren.py で確認済みだが、組み合わせ全体としても確認する）。"""
    base = v3.build_year_frame(pairs, 2023)
    tampered = pairs.copy()
    rows = tampered["year"] == 2023
    tampered.loc[rows, "odds_final"] = tampered.loc[rows, "odds_final"] * 5.0
    tampered.loc[rows, "hit"] = 1 - tampered.loc[rows, "hit"]
    after = v3.build_year_frame(tampered, 2023)
    for col in ("pair_probability", "predicted_final_odds", "ev_projected", "gamma", "shrink_lambda"):
        np.testing.assert_allclose(base[col].to_numpy(dtype=float), after[col].to_numpy(dtype=float),
                                   err_msg=f"{col}: 評価年自身の確定オッズ/的中がpredicted側に影響している（リーク）")


def test_build_year_frame_does_use_earlier_years_so_the_pit_test_is_not_vacuous(pairs):
    base = v3.build_year_frame(pairs, 2023)
    tampered = pairs.copy()
    rows = tampered["year"] == 2021
    tampered.loc[rows, "odds_final"] = tampered.loc[rows, "odds_final"] * 5.0
    after = v3.build_year_frame(tampered, 2023)
    assert not np.allclose(base["predicted_final_odds"].to_numpy(), after["predicted_final_odds"].to_numpy())


def test_build_year_frame_never_uses_future_years(pairs):
    with_future = v3.build_year_frame(pairs, 2023)
    without_future = v3.build_year_frame(pairs[pairs["year"] <= 2023].copy(), 2023)
    for col in ("pair_probability", "predicted_final_odds", "ev_projected"):
        np.testing.assert_allclose(with_future[col].to_numpy(dtype=float), without_future[col].to_numpy(dtype=float))


# ---------------------------------------------------------------------------------------------------------
# 要件2/4: 点数選択ロジック（段階的な点数・オッズ上限はpredicted_final_odds・実オッズではない）
# ---------------------------------------------------------------------------------------------------------


def _toy_frame() -> pd.DataFrame:
    """1レースぶんの手作りフレーム（race r1）。要件2の「候補数→点数」の対応を直接検証する。"""
    rows = []
    for i, (ev, odds, pfo) in enumerate([(1.5, 300.0, 10.0), (1.3, 200.0, 15.0), (1.2, 100.0, 20.0),
                                         (1.1, 50.0, 25.0), (1.05, 40.0, 28.0), (1.02, 30.0, 29.0)]):
        rows.append({"race_id": "r1", "a": i + 1, "b": i + 10, "ev_projected": ev, "predicted_final_odds": pfo,
                    "pair_probability": 0.1, "odds5": odds, "ev_current": 0.1 * odds, "odds_final": odds, "hit": 0})
    return pd.DataFrame(rows)


def test_candidate_count_maps_to_point_count_exactly_1_through_5():
    frame = _toy_frame()
    for n_candidates, expected_points in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 5)):
        sub = frame.head(n_candidates)
        selected = v3.select_candidates(sub, odds_cap=None, ev_threshold=1.0, max_points=5)
        assert len(selected) == expected_points, (n_candidates, expected_points, len(selected))


def test_zero_candidates_means_the_race_is_skipped_not_a_forced_minimum_bet():
    frame = _toy_frame()
    frame["ev_projected"] = 0.5  # 全組EV<1.0
    selected = v3.select_candidates(frame, odds_cap=None, ev_threshold=1.0, max_points=5)
    assert selected.empty
    bets = v3.bets_from_selection(selected)
    assert bets.empty  # 無理に1点買っていない


def test_odds_cap_uses_predicted_final_odds_not_current_or_actual_odds():
    """要件4の核心: 上限判定は predicted_final_odds。5分前現在オッズ(odds5)・確定オッズ(odds_final)には一切依存しない。"""
    frame = pd.DataFrame([
        {"race_id": "r1", "a": 1, "b": 2, "ev_projected": 1.5, "predicted_final_odds": 27.0, "odds5": 32.0, "odds_final": 5.0,
         "pair_probability": 0.1, "hit": 0},   # 現在オッズ32倍(>30)だが予測27倍(<=30) → 対象になり得る
        {"race_id": "r1", "a": 3, "b": 4, "ev_projected": 1.5, "predicted_final_odds": 33.0, "odds5": 25.0, "odds_final": 500.0,
         "pair_probability": 0.1, "hit": 0},   # 現在オッズ25倍(<=30)だが予測33倍(>30) → 対象外
    ])
    selected = v3.select_candidates(frame, odds_cap=30.0, ev_threshold=1.0, max_points=5)
    assert set(zip(selected["a"], selected["b"])) == {(1, 2)}


def test_odds_cap_none_means_no_cap():
    frame = _toy_frame()
    selected_capped = v3.select_candidates(frame, odds_cap=30.0, ev_threshold=1.0, max_points=5)
    selected_uncapped = v3.select_candidates(frame, odds_cap=None, ev_threshold=1.0, max_points=5)
    assert len(selected_uncapped) >= len(selected_capped)


def test_selection_ranked_by_ev_descending():
    frame = _toy_frame()
    selected = v3.select_candidates(frame, odds_cap=None, ev_threshold=1.0, max_points=5)
    assert list(selected.sort_values("ev_rank")["ev_projected"]) == sorted(selected["ev_projected"], reverse=True)


# ---------------------------------------------------------------------------------------------------------
# 要件3: 賭け金（1点100円均等買い）
# ---------------------------------------------------------------------------------------------------------


def test_bets_from_selection_cost_is_flat_100_yen_per_point():
    frame = _toy_frame()
    selected = v3.select_candidates(frame, odds_cap=None, ev_threshold=1.0, max_points=5)
    bets = v3.bets_from_selection(selected)
    assert (bets["cost"] == BET_YEN).all()
    assert BET_YEN == 100.0


def test_bets_from_selection_payout_is_hit_times_odds_final_times_bet_yen():
    frame = _toy_frame()
    frame.loc[0, "hit"] = 1
    frame.loc[0, "odds_final"] = 12.3
    selected = v3.select_candidates(frame, odds_cap=None, ev_threshold=1.0, max_points=5)
    bets = v3.bets_from_selection(selected)
    hit_row = bets[(bets["a"] == 1) & (bets["b"] == 10)]
    assert hit_row["payout"].iloc[0] == pytest.approx(12.3 * 100.0)
    assert (bets[bets["hit"] == 0]["payout"] == 0).all()


def test_points_in_race_column_matches_actual_bet_count():
    frame = _toy_frame()
    selected = v3.select_candidates(frame, odds_cap=None, ev_threshold=1.0, max_points=5)
    bets = v3.bets_from_selection(selected)
    assert (bets["points_in_race"] == len(bets)).all()  # 1レースしかないので全行が同じpoints_in_race


# ---------------------------------------------------------------------------------------------------------
# 要件6: evaluate_strategy（対象/購入/見送り・点数分布・stake/payout/収支の整合）
# ---------------------------------------------------------------------------------------------------------


def test_evaluate_strategy_race_counts_are_consistent(frame_2024):
    result = v3.evaluate_strategy(frame_2024, odds_cap=30.0, ev_threshold=1.0, max_points=5)
    assert result["target_races"] == frame_2024["race_id"].nunique()
    assert result["purchased_races"] + result["skipped_races"] == result["target_races"]
    assert sum(int(v) for v in result["races_by_point_count"].values()) == result["purchased_races"]
    assert result["profit_yen"] == pytest.approx(result["payout_yen"] - result["stake_yen"])
    assert result["stake_yen"] == pytest.approx(result["total_points"] * BET_YEN)


def test_evaluate_strategy_zero_candidates_everywhere_returns_empty_result(frame_2024):
    result = v3.evaluate_strategy(frame_2024, odds_cap=0.001, ev_threshold=1.0, max_points=5)
    assert result["purchased_races"] == 0 and result["total_points"] == 0
    assert result["bets"] == 0


# ---------------------------------------------------------------------------------------------------------
# 要件7/8: 点数別・順位別の内訳
# ---------------------------------------------------------------------------------------------------------


def test_points_breakdown_and_rank_breakdown_cover_1_to_5(frame_2024):
    selected = v3.select_candidates(frame_2024, odds_cap=30.0, ev_threshold=1.0, max_points=5)
    bets = v3.bets_from_selection(selected)
    points = v3.points_breakdown(bets)
    ranks = v3.rank_breakdown(bets)
    assert set(points) == {"1", "2", "3", "4", "5"}
    assert set(ranks) == {"1", "2", "3", "4", "5"}
    # rank1のbet数は「1点以上買ったレース数」と一致するはず（どのレースも必ずrank1を含む）
    assert ranks["1"]["bets"] == sum(v["races"] for v in points.values() if isinstance(v, dict) and "races" in v)


# ---------------------------------------------------------------------------------------------------------
# 要件5: predicted_final_odds帯別
# ---------------------------------------------------------------------------------------------------------


def test_odds_band_table_buckets_are_disjoint_and_cover_all_rows(frame_2024):
    table = v3.odds_band_table(frame_2024)
    assert sum(row["n"] for row in table) == len(frame_2024)
    labels = [row["band"] for row in table]
    assert labels == [l for l in v3.ODDS_BAND_LABELS if l in labels]  # 定義順を保っている


# ---------------------------------------------------------------------------------------------------------
# 要件10: baseline定義（Eはprimaryと完全一致するはず）
# ---------------------------------------------------------------------------------------------------------


def test_baseline_e_equals_primary_rule_exactly(frame_2024):
    e = v3.evaluate_strategy(frame_2024, **v3.BASELINE_DEFINITIONS["E_30x_top5"])
    primary = v3.evaluate_strategy(frame_2024, odds_cap=v3.PRIMARY_ODDS_CAP, ev_threshold=v3.PRIMARY_EV_THRESHOLD, max_points=v3.MAX_POINTS)
    assert e["roi_pct"] == pytest.approx(primary["roi_pct"])
    assert e["total_points"] == primary["total_points"]


def test_baseline_a_has_no_odds_cap():
    assert v3.BASELINE_DEFINITIONS["A_traditional_no_cap"]["odds_cap"] is None


def test_baseline_c_d_e_still_require_ev_threshold_one():
    for name in ("C_30x_top1", "D_30x_top3", "E_30x_top5"):
        assert v3.BASELINE_DEFINITIONS[name]["ev_threshold"] == 1.00


# ---------------------------------------------------------------------------------------------------------
# 要件9: sensitivity grid（事前固定した値。primaryを含む）
# ---------------------------------------------------------------------------------------------------------


def test_sensitivity_grids_contain_the_primary_values():
    assert v3.PRIMARY_EV_THRESHOLD in v3.EV_THRESHOLD_GRID
    assert v3.PRIMARY_ODDS_CAP in v3.ODDS_CAP_GRID
    assert v3.EV_THRESHOLD_GRID == (1.00, 1.05, 1.10, 1.15, 1.20)
    assert v3.ODDS_CAP_GRID == (20.0, 30.0, 40.0, None)


def test_ev_threshold_sensitivity_runs_for_every_grid_value(frame_2024):
    result = v3.ev_threshold_sensitivity(frame_2024)
    assert set(result) == {str(t) for t in v3.EV_THRESHOLD_GRID}


def test_odds_cap_sensitivity_runs_for_every_grid_value(frame_2024):
    result = v3.odds_cap_sensitivity(frame_2024)
    assert set(result) == {"20.0", "30.0", "40.0", "none"}


# ---------------------------------------------------------------------------------------------------------
# 要件12: 高配当依存性
# ---------------------------------------------------------------------------------------------------------


def test_outlier_dependence_shares_are_between_0_and_100_and_monotonic(frame_2024):
    selected = v3.select_candidates(frame_2024, odds_cap=30.0, ev_threshold=1.0, max_points=5)
    bets = v3.bets_from_selection(selected)
    out = v3.outlier_dependence(bets)
    if out.get("bets") == 0:
        pytest.skip("この合成データではpredicted_final_odds<=30の的中が無かった")
    for n in (1, 3, 5, 10):
        share = out[f"top{n}_share_of_payout_pct"]
        if share is not None:
            assert 0.0 <= share <= 100.0
    assert out["top1_share_of_payout_pct"] <= out["top10_share_of_payout_pct"] + 1e-9


def test_outlier_dependence_roi_excluding_top1_matches_bet_summary_drop(frame_2024):
    from keiba_ai.umaren_runner import bet_summary

    selected = v3.select_candidates(frame_2024, odds_cap=None, ev_threshold=1.0, max_points=5)
    bets = v3.bets_from_selection(selected)
    if bets.empty:
        pytest.skip("候補なし")
    out = v3.outlier_dependence(bets)
    summary = bet_summary(bets[["race_id", "cost", "payout"]], bets["race_id"].nunique())
    assert out["roi_excluding_top1_pct"] == pytest.approx(summary["roi_drop_top1"])


# ---------------------------------------------------------------------------------------------------------
# 要件14/15/16: 正直さ・確率calibration・final odds誤差（合成データでの実行確認。値そのものは実データで別途確認済み）
# ---------------------------------------------------------------------------------------------------------


def test_ev_honesty_table_runs_and_has_expected_bins(frame_2024):
    table = v3.ev_honesty_table(frame_2024)
    for row in table:
        assert row["bin"] in v3.EV_HONESTY_LABELS


def test_probability_calibration_capped_runs(frame_2024):
    result = v3.probability_calibration_capped(frame_2024)
    assert result["n"] <= len(frame_2024)
    assert "vs_market" in result


def test_final_odds_error_by_cap_runs_and_splits_by_cap(frame_2024):
    result = v3.final_odds_error_by_cap(frame_2024)
    assert result["predicted_final_odds_le_cap"]["n"] + result["predicted_final_odds_gt_cap"]["n"] <= len(frame_2024)


# ---------------------------------------------------------------------------------------------------------
# モデルの明示（要件1: どのBモデルを使っているか）
# ---------------------------------------------------------------------------------------------------------


def test_model_version_matches_the_existing_b_model():
    from keiba_ai.umaren_forward_b import MODEL_VERSION_B

    assert v3.MODEL_VERSION_B == MODEL_VERSION_B == "umaren-pl-v8adj-g080-lam065-m3-v1"
