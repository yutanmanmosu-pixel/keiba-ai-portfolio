"""win_odds_cap_research.py のテスト。単勝v8 EV戦略のオッズ上限（粗い5条件）研究。
EV thresholdを動かさないこと・2026-09-25以降を候補選定に使わないこと・ROIだけで採用しないことを確認する。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from keiba_ai import db
from keiba_ai.win_odds_cap_research import (
    EV_THRESHOLD_FIXED,
    FORWARD_HOLDOUT_CUTOFF,
    ODDS_CAP_CANDIDATES,
    AdoptionCheck,
    compare_to_baseline,
    enforce_no_forward_holdout,
    forward_holdout_only,
    load_frame,
    odds_band_diagnostic,
    run_grid,
    select_top_ev_per_race,
    settle,
    top_pick_per_race,
)

RACE_KEY = "202609010611"


def _insert_race(conn: sqlite3.Connection, race_id: str, race_date: str,
                 horses: list[tuple[str, float, float, int, str, float, int | None]]) -> None:
    """horses: (horse_number, win_probability, predicted_final_odds, finish_position, abnormal_code,
    actual_final_odds, payout_yen_or_None)。ev_projected は p×predicted_final_odds から自動計算する。"""
    with conn:
        for number, p, odds, finish, abnormal, actual_odds, payout in horses:
            ev = p * odds
            conn.execute(
                "INSERT INTO timepoint_predictions (race_id, race_key, race_date, place_code, place_name, race_number,"
                " post_time, slot, is_final, horse_number, horse_name, win_probability, predicted_final_odds, ev_projected,"
                " ev_projected_rank, expected_value, expected_value_rank, probability_rank, predicted_at, prediction_method,"
                " model_version, model_sha256, feature_set_version)"
                " VALUES (?, ?, ?, '06', '中山', '11', ?, '10', 0, ?, ?, ?, ?, ?, 1, ?, 1, 1, ?, 'base_lgbm',"
                " 'timepoint-v8-live-test', ?, 'jv-features-v8')",
                (race_id, RACE_KEY, race_date, f"{race_date}T15:45:00+09:00", number, f"馬{number}", p, odds, ev, ev,
                 f"{race_date}T15:40:00+09:00", "0" * 64))
            horse_id = f"h{race_id}{number}"
            conn.execute(
                "INSERT INTO jv_runners (race_id, horse_id, horse_number, data_kubun, record_created_date, fetched_at, source)"
                " VALUES (?, ?, ?, '2', ?, ?, 'test')",
                (race_id, horse_id, number, race_date.replace("-", ""), f"{race_date}T12:00:00+09:00"))
            conn.execute(
                "INSERT INTO jv_runner_results (race_id, horse_id, horse_number, abnormal_code, finish_position,"
                " data_kubun, record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, ?, '7', ?, ?, 'test')",
                (race_id, horse_id, number, abnormal, finish, race_date.replace("-", ""), f"{race_date}T18:00:00+09:00"))
            conn.execute(
                "INSERT INTO jv_final_win_odds (race_id, horse_id, horse_number, win_odds, data_kubun,"
                " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, '4', ?, ?, 'test')",
                (race_id, horse_id, number, actual_odds, race_date.replace("-", ""), f"{race_date}T18:00:00+09:00"))
            if payout is not None:
                conn.execute("INSERT INTO jv_payouts (race_id, bet_type, selection, payout_raw, payout_yen)"
                             " VALUES (?, 'win', ?, '', ?)", (race_id, number, payout))
        conn.execute(
            "INSERT INTO jv_payout_races (race_id, not_established_flags_json, special_payment_flags_json,"
            " refund_flags_json, refund_horse_flags_raw, refund_frame_flags_raw, refund_same_frame_flags_raw,"
            " data_kubun, record_created_date, fetched_at, source) VALUES (?, '[]', '[]', '[]', '0', '0', '0', '4', ?, ?, 'test')",
            (race_id, race_date.replace("-", ""), f"{race_date}T18:00:00+09:00"))


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "win_odds_cap.db") as connection:
        yield connection


def _simple_race(conn, race_id, race_date, *, winner_odds=3.0, winner_p=0.4, favorite_odds=None) -> None:  # noqa: ANN001
    """3頭立て。馬01が勝つ。馬03のオッズを変えて上限条件を切り分けやすくする。"""
    horses = [
        ("01", winner_p, winner_odds, 1, "0", winner_odds, int(round(winner_odds * 100))),
        ("02", 0.35, 2.5, 2, "0", 2.5, None),
        ("03", 0.25, favorite_odds if favorite_odds is not None else 60.0, 3, "0", 60.0, None),
    ]
    _insert_race(conn, race_id, race_date, horses)


# ---- load_frame ---------------------------------------------------------------------------------------


def test_load_frame_computes_target_and_year(conn: sqlite3.Connection) -> None:
    _simple_race(conn, "r1", "2022-04-10")
    frame = load_frame(conn)
    assert len(frame) == 3
    assert frame.loc[frame["horse_number"] == "01", "target"].iloc[0] == 1
    assert frame.loc[frame["horse_number"] == "02", "target"].iloc[0] == 0
    assert (frame["year"] == 2022).all()


def test_load_frame_excludes_scratched_horses(conn: sqlite3.Connection) -> None:
    """出走取消（異常区分1）はis_model_target_rowでFalseになるため評価対象から除く。"""
    horses = [("01", 0.5, 3.0, None, "1", None, None), ("02", 0.5, 4.0, 1, "0", 4.0, 400)]
    _insert_race(conn, "r2", "2022-05-01", horses)
    frame = load_frame(conn)
    assert list(frame["horse_number"]) == ["02"]


# ---- forward holdout guard ------------------------------------------------------------------------------


def test_enforce_no_forward_holdout_drops_2026_09_25_onward(conn: sqlite3.Connection) -> None:
    _simple_race(conn, "r1", "2026-09-24")
    _simple_race(conn, "r2", "2026-09-25")
    frame = load_frame(conn)
    kept = enforce_no_forward_holdout(frame)
    assert set(kept["race_date"]) == {"2026-09-24"}
    assert FORWARD_HOLDOUT_CUTOFF == "2026-09-25"


def test_forward_holdout_only_is_the_complement(conn: sqlite3.Connection) -> None:
    _simple_race(conn, "r1", "2026-09-24")
    _simple_race(conn, "r2", "2026-09-26")
    frame = load_frame(conn)
    assert set(forward_holdout_only(frame)["race_date"]) == {"2026-09-26"}
    assert set(enforce_no_forward_holdout(frame)["race_date"]) == {"2026-09-24"}


def test_future_result_mutation_does_not_change_selectable_frame(conn: sqlite3.Connection) -> None:
    """2026-09-25以降の結果（勝敗・払戻）を変えても、候補選定に使うフレームの中身は変わらない
    （そもそも行ごと除外されるため）。"""
    _simple_race(conn, "r1", "2026-09-20", winner_odds=25.0)
    _simple_race(conn, "r2", "2026-09-26", winner_odds=25.0)
    frame = load_frame(conn)
    before = enforce_no_forward_holdout(frame).copy()

    mutated = frame.copy()
    future_mask = mutated["race_date"] >= FORWARD_HOLDOUT_CUTOFF
    mutated.loc[future_mask, "target"] = 1 - mutated.loc[future_mask, "target"]
    mutated.loc[future_mask, "actual_win_payout_yen"] = 999999.0
    after = enforce_no_forward_holdout(mutated)
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))


# ---- select_top_ev_per_race ------------------------------------------------------------------------------


def test_select_top_ev_per_race_respects_odds_cap(conn: sqlite3.Connection) -> None:
    """馬03（60倍）がEV最大でも、上限30倍なら候補から外れ、次点が選ばれる。"""
    _simple_race(conn, "r1", "2026-01-10", winner_odds=3.0, winner_p=0.4)  # 馬03のEV = 0.25*60=15.0が最大
    frame = load_frame(conn)
    no_cap = select_top_ev_per_race(frame, odds_cap=None, ev_threshold=0.0)
    capped = select_top_ev_per_race(frame, odds_cap=30.0, ev_threshold=0.0)
    assert list(no_cap["horse_number"]) == ["03"]
    assert list(capped["horse_number"]) == ["01"]  # 03(60倍)は上限で除外、01(EV=1.2)が次点


def test_select_top_ev_per_race_respects_threshold(conn: sqlite3.Connection) -> None:
    _simple_race(conn, "r1", "2026-01-10")
    frame = load_frame(conn)
    high_threshold = select_top_ev_per_race(frame, odds_cap=None, ev_threshold=100.0)
    assert high_threshold.empty


def test_odds_cap_candidates_all_share_the_same_fixed_ev_threshold(conn: sqlite3.Connection) -> None:
    """今回はオッズ上限とEV thresholdを同時最適化しない＝5条件すべてEV thresholdが同じ値であることを固定する。"""
    _simple_race(conn, "r1", "2022-01-10")
    frame = load_frame(conn)
    grid = run_grid(frame, frame)
    thresholds = {cell["ev_threshold"] for cell in grid.values()}
    assert thresholds == {EV_THRESHOLD_FIXED}
    assert set(grid) == set(ODDS_CAP_CANDIDATES)
    assert len(grid) == 5


# ---- settle ----------------------------------------------------------------------------------------------


def test_settle_computes_roi_hits_and_drawdown() -> None:
    picks = pd.DataFrame({
        "race_date": ["2022-01-01", "2022-01-02", "2022-01-03"],
        "race_id": ["a", "b", "c"],
        "actual_win_payout_yen": [300.0, 0.0, 0.0],
        "ev_projected": [1.5, 1.2, 1.1],
        "target": [1, 0, 0],
        "win_probability": [0.4, 0.3, 0.3],
        "actual_final_odds": [3.0, 4.0, 3.5],
        "predicted_final_odds": [3.0, 4.0, 3.5],
    })
    result = settle(picks)
    assert result["bets"] == 3 and result["hits"] == 1
    assert result["stake_yen"] == 300 and result["payout_yen"] == 300.0
    assert result["roi_pct"] == pytest.approx(100.0)
    assert result["max_losing_streak_races"] == 2  # 最後の2件が連続不的中
    assert result["mean_actual_return_per_yen"] == pytest.approx((3.0 + 0.0 + 0.0) / 3)
    assert result["mean_predicted_ev"] == pytest.approx((1.5 + 1.2 + 1.1) / 3)


def test_settle_actual_over_predicted_ev_below_one_means_overestimated() -> None:
    picks = pd.DataFrame({
        "race_date": ["2022-01-01", "2022-01-02"], "race_id": ["a", "b"],
        "actual_win_payout_yen": [0.0, 0.0], "ev_projected": [2.0, 2.0], "target": [0, 0],
        "win_probability": [0.4, 0.4], "actual_final_odds": [5.0, 5.0], "predicted_final_odds": [5.0, 5.0],
    })
    result = settle(picks)
    assert result["actual_over_predicted_ev"] == pytest.approx(0.0)  # 一度も当たらなければ実績は0


def test_settle_top_n_exclusions_reduce_roi_when_dominated_by_one_hit() -> None:
    picks = pd.DataFrame({
        "race_date": [f"2022-01-{i:02d}" for i in range(1, 7)], "race_id": [f"r{i}" for i in range(6)],
        "actual_win_payout_yen": [10000.0, 0, 0, 0, 0, 0], "ev_projected": [1.5] * 6, "target": [1, 0, 0, 0, 0, 0],
        "win_probability": [0.3] * 6, "actual_final_odds": [100.0] * 6, "predicted_final_odds": [100.0] * 6,
    })
    result = settle(picks)
    assert result["roi_excl_top1_pct"] == pytest.approx(0.0)  # 唯一の的中を除けば回収率0


# ---- odds band diagnostic ---------------------------------------------------------------------------------


def test_odds_band_diagnostic_buckets_by_predicted_odds(conn: sqlite3.Connection) -> None:
    # 01: p=0.5×15倍=EV7.5（最大）で優勝。03のオッズを下げてEVで負けさせる（既定60倍だと03が最大になってしまう）
    _simple_race(conn, "r1", "2022-01-10", winner_odds=15.0, winner_p=0.5, favorite_odds=5.0)
    frame = load_frame(conn)
    top = top_pick_per_race(frame)
    assert len(top) == 1  # 1レース=1行
    rows = odds_band_diagnostic(frame)
    bands_with_bets = [r for r in rows if r["bets"] > 0]
    assert len(bands_with_bets) == 1 and bands_with_bets[0]["band"] == "<=20"
    assert bands_with_bets[0]["wins"] == 1


# ---- compare_to_baseline: ROIだけで採用しない -------------------------------------------------------------


def test_compare_to_baseline_flags_worse_drawdown_even_if_roi_higher() -> None:
    def _cell(worst_year, ci_lower, drawdown, streak, payout_share, log_loss, honesty, sample_ok=True):
        by_year = {"2022": {"bets": 100 if sample_ok else 5}}
        return {"development": {"worst_year_roi_pct": worst_year, "roi_ci95": [ci_lower, ci_lower + 20],
                               "pooled": {"max_drawdown_yen": drawdown, "max_losing_streak_races": streak,
                                          "top5_payout_share": payout_share, "calibration": {"log_loss": log_loss},
                                          "actual_over_predicted_ev": honesty},
                               "by_year": by_year},
               "reference": {}}

    grid = {
        "A_no_cap": _cell(90.0, 85.0, 1000.0, 10, 0.3, 0.5, 0.9),
        "B_worse_drawdown": _cell(95.0, 90.0, 5000.0, 10, 0.3, 0.5, 0.9),  # ROI良いが drawdown悪化
    }
    checks = compare_to_baseline(grid)
    assert isinstance(checks["B_worse_drawdown"], AdoptionCheck)
    assert checks["B_worse_drawdown"].drawdown_not_worse is False
    assert checks["B_worse_drawdown"].all_pass is False


def test_compare_to_baseline_passes_when_strictly_better_on_every_metric() -> None:
    def _cell(worst_year, ci_lower, drawdown, streak, payout_share, log_loss, honesty):
        by_year = {"2022": {"bets": 100}}
        return {"development": {"worst_year_roi_pct": worst_year, "roi_ci95": [ci_lower, ci_lower + 20],
                               "pooled": {"max_drawdown_yen": drawdown, "max_losing_streak_races": streak,
                                          "top5_payout_share": payout_share, "calibration": {"log_loss": log_loss},
                                          "actual_over_predicted_ev": honesty},
                               "by_year": by_year},
               "reference": {}}

    grid = {"A_no_cap": _cell(90.0, 85.0, 5000.0, 10, 0.5, 0.6, 0.8),
           "B_better": _cell(95.0, 90.0, 3000.0, 8, 0.4, 0.5, 0.9)}
    checks = compare_to_baseline(grid)
    assert checks["B_better"].all_pass is True
