"""v8_market_runner.py に追加した単勝オッズ上限（odds cap）粗探索の関数のテスト（2026-09-26）。
本体の学習（run()）は重いのでここでは呼ばない。odds_cap_rows・odds_band_diagnostic_rows だけを直接検証する。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from keiba_ai.v8_market_runner import (
    WIN_ODDS_CAP_CANDIDATES,
    WIN_ODDS_CAP_EV_THRESHOLD_FIXED,
    odds_band_diagnostic_rows,
    odds_cap_rows,
)

# 3レース×3頭。R1は馬03が60倍でEV最大（cap無しだけ選ばれる）、R2・R3は上限内の馬が勝つ
ROWS = pd.DataFrame({
    "race_id": ["R1", "R1", "R1", "R2", "R2", "R2", "R3", "R3", "R3"],
    "race_date": ["2022-01-01"] * 3 + ["2022-01-02"] * 3 + ["2022-01-03"] * 3,
    "horse_number": ["01", "02", "03"] * 3,
    "predicted_final_odds": [3.0, 2.5, 60.0, 4.0, 5.0, 90.0, 8.0, 6.0, 70.0],
    "final_odds": [3.2, 2.4, 55.0, 4.1, 5.2, 88.0, 7.8, 6.1, 65.0],
    "target": [0, 0, 1, 1, 0, 0, 0, 1, 0],
    "win_payout_yen": [None, None, 5500.0, 410.0, None, None, None, 610.0, None],
    "odds_10": [3.1, 2.6, 58.0, 4.2, 5.1, 85.0, 8.2, 6.2, 68.0],  # _summary() の mean_odds_at_bet に必要な列
})
P = np.array([0.35, 0.35, 0.25, 0.30, 0.25, 0.10, 0.15, 0.30, 0.10])


def test_odds_cap_rows_excludes_high_odds_horse_from_candidates() -> None:
    out = odds_cap_rows(ROWS, P, "predicted_final_odds")
    assert set(out) == set(WIN_ODDS_CAP_CANDIDATES)
    # A: 上限なし → R1は馬03(EV=0.25*60=15.0)が選ばれ、当たれば5500円
    a = out["A_no_cap"]
    assert a["odds_cap"] is None and a["ev_threshold"] == WIN_ODDS_CAP_EV_THRESHOLD_FIXED
    # C: 30倍以下 → R1の馬03(60倍)は除外され、次点(01: EV=0.35*3=1.05 か 02: EV=0.35*2.5=0.875)が選ばれる
    c = out["C_le30x"]
    assert c["bets"] == a["bets"]  # 各レース必ず1頭は上限内に候補がいるので購入数は変わらない設定
    assert c["payout_yen"] != a["payout_yen"]  # だが中身（払戻）は変わる


def test_odds_cap_rows_all_share_the_fixed_ev_threshold() -> None:
    out = odds_cap_rows(ROWS, P, "predicted_final_odds")
    assert {row["ev_threshold"] for row in out.values()} == {WIN_ODDS_CAP_EV_THRESHOLD_FIXED}


def test_odds_cap_rows_no_cap_matches_unfiltered_selection() -> None:
    out = odds_cap_rows(ROWS, P, "predicted_final_odds", caps={"A_no_cap": None})
    a = out["A_no_cap"]
    # 上限なしだと3レースとも馬03（大穴）がEV最大で選ばれる。的中するのはR1だけ（03が勝つのはR1のみ）
    assert a["bets"] == 3
    assert a["hits"] == 1
    assert a["payout_yen"] == pytest.approx(5500.0)


def test_odds_band_diagnostic_rows_buckets_top_pick_by_band() -> None:
    rows = odds_band_diagnostic_rows(ROWS, P, "predicted_final_odds")
    bands = {r["band"]: r for r in rows}
    assert set(bands) == {"<=20", "20-30", "30-40", "40-50", ">50"}
    assert bands["<=20"]["bets"] == 0  # 各レースのEV1位はすべて高オッズ側（cap無しで見た場合）
    assert bands[">50"]["bets"] == 3
    assert bands[">50"]["wins"] == 1  # 3レースとも馬03（>50倍）がEV1位だが、的中はR1だけ


def test_odds_band_diagnostic_rows_has_all_required_metrics_when_populated() -> None:
    rows = odds_band_diagnostic_rows(ROWS, P, "predicted_final_odds")
    populated = next(r for r in rows if r["bets"] > 0)
    for key in ("ai_predicted_probability_mean", "actual_win_rate", "calibration", "market_probability_mean",
               "ev_predicted_mean", "realized_return_per_yen", "actual_over_predicted_ev",
               "final_odds_prediction_log_mae", "winner_only_odds_error_log_mae"):
        assert key in populated, key


def test_odds_band_diagnostic_rows_empty_band_has_no_extra_keys() -> None:
    rows = odds_band_diagnostic_rows(ROWS, P, "predicted_final_odds")
    empty = next(r for r in rows if r["bets"] == 0)
    assert set(empty) == {"band", "bets"}
