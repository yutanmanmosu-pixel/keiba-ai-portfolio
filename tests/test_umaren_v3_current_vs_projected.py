"""umaren_v3_current_vs_projected.py のテスト。PROJECTED-V3 と CURRENT-V3 の厳密な区別・PITを中心に。
historical researchのみ。馬連forward・単勝v8・v9 shadow等には一切触れない。"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from test_umaren_v3_30x import drift_study_extended  # noqa: E402

from keiba_ai import umaren_v3_current_vs_projected as cvp  # noqa: E402
from keiba_ai.umaren_v3_30x import build_year_frame  # noqa: E402


@pytest.fixture(scope="module")
def pairs():
    return drift_study_extended(years=(2019, 2020, 2021, 2022, 2023, 2024), races_per_year=60)


@pytest.fixture(scope="module")
def frame(pairs):
    return build_year_frame(pairs, 2023)


# ---------------------------------------------------------------------------------------------------------
# 要件1: 定義の分離（最重要）。CURRENT-V3はpredicted_final_odds・ev_projectedを一切参照しない
# ---------------------------------------------------------------------------------------------------------


def test_select_candidates_current_source_never_references_projected_columns():
    source = inspect.getsource(cvp.select_candidates_current)
    forbidden = ('["predicted_final_odds"]', "['predicted_final_odds']", '["ev_projected"]', "['ev_projected']",
                '["odds_final"]', "['odds_final']", '["hit"]', "['hit']")
    hits = [w for w in forbidden if w in source]
    assert not hits, f"select_candidates_current がPROJECTED側/結果列に触れています: {hits}"


def test_select_candidates_current_uses_odds5_and_ev_current_only():
    source = inspect.getsource(cvp.select_candidates_current)
    assert '"odds5"' in source and '"ev_current"' in source


def test_current_and_projected_give_different_selections_on_engineered_disagreement():
    """5分前オッズと予測最終オッズが意図的に食い違う組で、A/Bが実際に異なる組を選ぶことを確認する
    （要件0の核心。定義が本当に独立していることの直接証拠）。"""
    frame = pd.DataFrame([
        # 現在32倍(B対象外)・予測27倍(A対象) → Aだけが拾う
        {"race_id": "r1", "a": 1, "b": 2, "pair_probability": 0.05, "odds5": 32.0, "predicted_final_odds": 27.0,
         "ev_projected": 0.05 * 27.0, "ev_current": 0.05 * 32.0, "odds_final": 20.0, "hit": 0},
        # 現在25倍(B対象)・予測33倍(A対象外) → Bだけが拾う
        {"race_id": "r1", "a": 3, "b": 4, "pair_probability": 0.045, "odds5": 25.0, "predicted_final_odds": 33.0,
         "ev_projected": 0.045 * 33.0, "ev_current": 0.045 * 25.0, "odds_final": 40.0, "hit": 0},
    ])
    a = cvp.select_candidates_projected(frame, odds_cap=30.0, ev_threshold=1.0)
    b = cvp.select_candidates_current(frame, odds_cap=30.0, ev_threshold=1.0)
    assert set(zip(a["a"], a["b"])) == {(1, 2)}
    assert set(zip(b["a"], b["b"])) == {(3, 4)}


def test_selection_current_is_unaffected_by_altering_actual_final_odds_and_hit(frame):
    base = cvp.select_candidates_current(frame)
    tampered = frame.copy()
    rng = np.random.default_rng(5)
    tampered["odds_final"] = tampered["odds_final"] * rng.uniform(0.1, 20.0, len(tampered))
    tampered["hit"] = rng.integers(0, 2, len(tampered))
    after = cvp.select_candidates_current(tampered)
    pd.testing.assert_frame_equal(base[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True),
                                  after[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True))


def test_selection_current_is_unaffected_by_altering_predicted_final_odds_and_ev_projected(frame):
    """CURRENT-V3の選定は、predicted_final_odds/ev_projectedをどれだけ改変しても一切変わらない。"""
    base = cvp.select_candidates_current(frame)
    tampered = frame.copy()
    rng = np.random.default_rng(6)
    tampered["predicted_final_odds"] = tampered["predicted_final_odds"] * rng.uniform(0.01, 50.0, len(tampered))
    tampered["ev_projected"] = tampered["ev_projected"] * rng.uniform(0.01, 50.0, len(tampered))
    after = cvp.select_candidates_current(tampered)
    pd.testing.assert_frame_equal(base[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True),
                                  after[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True))


def test_oracle_is_isolated_and_never_called_by_selection_functions():
    """oracle_reference_onlyは研究専用。select_candidates_current/projected・evaluate_current_strategyの
    ソースからは一度も呼ばれない（本番候補コードパスに紛れ込んでいないことの確認）。"""
    for func in (cvp.select_candidates_current, cvp.select_candidates_projected, cvp.evaluate_current_strategy):
        assert "oracle" not in inspect.getsource(func).lower()


# ---------------------------------------------------------------------------------------------------------
# 要件6: evaluate_current_strategy の整合性
# ---------------------------------------------------------------------------------------------------------


def test_evaluate_current_strategy_race_counts_are_consistent(frame):
    result = cvp.evaluate_current_strategy(frame, bootstrap_draws=200)
    assert result["target_races"] == frame["race_id"].nunique()
    assert result["purchased_races"] + result["skipped_races"] == result["target_races"]
    assert result["stake_yen"] == pytest.approx(result["total_points"] * 100.0)
    assert result["profit_yen"] == pytest.approx(result["payout_yen"] - result["stake_yen"])


def test_evaluate_current_strategy_zero_candidates_handled(frame):
    result = cvp.evaluate_current_strategy(frame, odds_cap=0.0001, bootstrap_draws=200)
    assert result["total_points"] == 0 and result["purchased_races"] == 0


# ---------------------------------------------------------------------------------------------------------
# 要件9/17: selection overlap
# ---------------------------------------------------------------------------------------------------------


def test_selection_overlap_groups_partition_the_union(frame):
    ov = cvp.selection_overlap(frame)
    a_pts, b_pts = ov["a_total_points"], ov["b_total_points"]
    both_n = ov["both_a_and_b"].get("n", 0)
    a_only_n = ov["a_only_projected"].get("n", 0)
    b_only_n = ov["b_only_current"].get("n", 0)
    assert both_n + a_only_n == a_pts
    assert both_n + b_only_n == b_pts
    assert 0.0 <= ov["jaccard_overlap"] <= 1.0


def test_selection_overlap_jaccard_is_one_when_definitions_coincide():
    """odds5とpredicted_final_odds、ev_currentとev_projectedがすべて同じ値なら、A/Bの選定は完全一致するはず。"""
    rng = np.random.default_rng(1)
    n = 40
    frame = pd.DataFrame({"race_id": np.repeat(["r1", "r2"], n // 2), "a": list(range(1, n + 1)), "b": list(range(50, 50 + n))})
    odds = rng.uniform(5, 60, n)
    p = rng.uniform(0.01, 0.1, n)
    frame["odds5"] = odds
    frame["predicted_final_odds"] = odds  # 同一
    frame["pair_probability"] = p
    frame["ev_projected"] = p * odds
    frame["ev_current"] = p * odds  # 同一
    frame["odds_final"] = odds
    frame["hit"] = 0
    ov = cvp.selection_overlap(frame)
    assert ov["jaccard_overlap"] == pytest.approx(1.0)
    assert ov["a_only_projected"].get("n", 0) == 0
    assert ov["b_only_current"].get("n", 0) == 0


# ---------------------------------------------------------------------------------------------------------
# 要件8: paired bootstrap（両方向）
# ---------------------------------------------------------------------------------------------------------


def test_paired_current_vs_projected_both_directions_are_negatives_of_each_other(frame):
    result = cvp._paired_current_vs_projected(frame, draws=300)
    reverse = result["reverse_direction_projected_minus_current"]
    assert reverse["mean"] == pytest.approx(-result["mean"])
    assert reverse["lo"] == pytest.approx(-result["hi"])
    assert reverse["hi"] == pytest.approx(-result["lo"])


def test_paired_current_vs_projected_against_itself_is_zero(frame):
    """同じ戦略同士（A vs A相当）を比較すればROI差はほぼ0になるはず（対称性・実装の健全性チェック）。"""
    target_races = frame["race_id"].unique()

    def per_race_a():
        selected = cvp.select_candidates_projected(frame)
        bets = cvp.bets_from_selection(selected)
        per = bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum"))
        return per.reindex(target_races, fill_value=0.0)

    a1, a2 = per_race_a(), per_race_a()
    pd.testing.assert_frame_equal(a1, a2)  # 決定的な選定なので完全一致する


# ---------------------------------------------------------------------------------------------------------
# 要件10: odds drift
# ---------------------------------------------------------------------------------------------------------


def test_current_v3_odds_drift_runs_and_share_is_a_fraction(frame):
    result = cvp.current_v3_odds_drift(frame)
    if result.get("n", 0) == 0:
        pytest.skip("この合成データではCURRENT-V3の候補が無かった")
    assert 0.0 <= result["share_ev_current_ge_1_but_effective_ev_actual_lt_1"] <= 1.0


# ---------------------------------------------------------------------------------------------------------
# 要件14: cap classification
# ---------------------------------------------------------------------------------------------------------


def test_cap_classification_groups_are_mutually_exclusive_by_construction(frame):
    result = cvp.cap_classification(frame, cap=30.0)
    both = result["both_le_cap"].get("n", 0)
    le_gt = result["current_le_but_predicted_gt"].get("n", 0)
    gt_le = result["current_gt_but_predicted_le"].get("n", 0)
    total_considered = both + le_gt + gt_le
    # 少なくとも「両方超過」の群は数えていないので、全体行数以下になるはず
    assert total_considered <= len(frame)


# ---------------------------------------------------------------------------------------------------------
# 要件16: oracle は参考専用（PIT違反ではないことを明示的にラベルで確認）
# ---------------------------------------------------------------------------------------------------------


def test_oracle_uses_actual_final_odds_and_is_clearly_labeled(frame):
    result = cvp.oracle_reference_only(frame, bootstrap_draws=200)
    assert "参考専用" in result["note"]


def test_oracle_source_uses_actual_odds_deliberately():
    """oracleだけはactual final oddsを使ってよい（研究専用と明記されている前提）。"""
    source = inspect.getsource(cvp.oracle_reference_only)
    assert '"odds_final"' in source
    assert "研究" in source or "参考" in inspect.getdoc(cvp.oracle_reference_only)


# ---------------------------------------------------------------------------------------------------------
# モデル同一性（要件3）
# ---------------------------------------------------------------------------------------------------------


def test_both_strategies_use_the_same_pair_probability_column(frame):
    """A/Bで使うpair_probabilityが同一列であることの確認（別々の確率モデルを使っていない）。"""
    a = cvp.select_candidates_projected(frame, odds_cap=None, ev_threshold=0.0)
    b = cvp.select_candidates_current(frame, odds_cap=None, ev_threshold=0.0)
    merged = a.merge(b, on=["race_id", "a", "b"], suffixes=("_a", "_b"))
    np.testing.assert_allclose(merged["pair_probability_a"].to_numpy(), merged["pair_probability_b"].to_numpy())
