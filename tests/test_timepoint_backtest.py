"""時系列オッズの時点抽出・単勝バックテスト・確率帯の集計のテスト（値はすべて架空）。"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from keiba_ai.expected_value import JST
from keiba_ai.jvdata import OddsWinPlaceBracket, RecordHeader
from keiba_ai.jv_service import select_timepoint_records
from keiba_ai.timepoint_backtest import (
    _max_losing_streak,
    backtest,
    bet_summary,
    calibration_bands,
    ev_table,
    stage_matrix,
)

POST = datetime(2025, 10, 4, 15, 0, tzinfo=JST)


def _o1(hhmm: str, kubun: str = "1") -> OddsWinPlaceBracket:
    announced = f"2025-10-04T{hhmm[:2]}:{hhmm[2:]}:00+09:00"
    return OddsWinPlaceBracket(RecordHeader("O1", kubun, "20251004", "2025100406040101"), f"1004{hhmm}", announced,
                               16, 16, "7", "7", "7", (), "0")


def test_timepoint_records_are_latest_announcements_before_each_slot_and_never_final_or_after_post() -> None:
    records = [_o1(t) for t in ("1420", "1426", "1431", "1438", "1441", "1449", "1455")] + [_o1("1500", "3"), _o1("1502", "4")]
    chosen = sorted(r.announced_at for r in select_timepoint_records(records, POST))
    assert [c[11:16] for c in chosen] == ["14:26", "14:38", "14:49"]  # ≤14:30 / ≤14:40 / ≤14:50 の最新
    # 確定オッズ（4）・発走後の値は選ばない。10分前より前の発表が無い時点は作らない
    assert all(r.header.data_kubun != "4" for r in select_timepoint_records(records, POST))
    assert select_timepoint_records([_o1("1455")], POST) == []


def _frame() -> pd.DataFrame:
    rows = []
    for r, (winner, odds) in enumerate([(1, [2.0, 5.0, 10.0]), (2, [3.0, 4.0, 20.0]), (3, [2.5, 6.0, 30.0]), (1, [1.5, 8.0, 11.0])]):
        for h in range(3):
            rows.append({"race_id": f"r{r}", "post_time": f"2025-01-0{r + 1}T1500", "horse_number": f"0{h + 1}", "target": int(h + 1 == winner),
                         "odds_10": odds[h], "win_payout_yen": odds[h] * 100 * 1.02 if h + 1 == winner else None})
    return pd.DataFrame(rows)


def test_backtest_uses_actual_payout_and_counts_streaks() -> None:
    frame = _frame()
    p = np.tile([0.5, 0.3, 0.2], 4)
    table = ev_table(frame, p)
    assert table.groupby("race_id")["ev_rank"].min().eq(1).all()
    first = table[table["ev_rank"] == 1]
    # r0: EV 1.0/1.5/2.0 → 03、r1: 1.5/1.2/4.0 → 03、r2: 1.25/1.8/6.0 → 03、r3: 0.75/2.4/2.2 → 02
    assert first.sort_values("race_id")["horse_number"].tolist() == ["03", "03", "03", "02"]
    summary = bet_summary(first)
    assert summary["bets"] == 4 and summary["hits"] == 1 and summary["stake_yen"] == 400
    assert summary["payout_yen"] == pytest.approx(30.0 * 100 * 1.02)  # r2 の03（30倍）が的中。払戻は実払戻の列
    assert summary["max_losing_streak"] == 2 and summary["mean_odds_at_bet"] == pytest.approx((10 + 20 + 30 + 8) / 4)
    result = backtest(frame, p)
    assert result["by_ev_threshold"][">1.5"]["bets"] == int((table["ev"] > 1.5).sum())
    assert _max_losing_streak(np.array([False, False, True, False, False, False])) == 3


def test_calibration_bands_cover_requested_ranges() -> None:
    frame = pd.DataFrame({"target": [0, 0, 1, 0, 1, 0, 1, 1]})
    p = np.array([0.01, 0.03, 0.07, 0.12, 0.17, 0.25, 0.40, 0.60])
    bands = calibration_bands(frame, p)
    assert [b["band"] for b in bands] == ["0〜2%", "2〜5%", "5〜10%", "10〜15%", "15〜20%", "20〜30%", "30〜50%", "50%以上"]
    assert all(b["rows"] == 1 for b in bands)
    assert bands[2]["calibration_gap"] == pytest.approx(0.07 - 1.0)


def test_stage_matrix_uses_only_slots_up_to_the_prediction_time() -> None:
    frame = pd.DataFrame({"race_id": ["r", "r"], "base_p": [0.6, 0.4], "odds_30": [2.0, 3.0], "odds_20": [1.8, 3.4], "odds_10": [1.5, 4.0]})
    thirty = stage_matrix(frame, "30")
    assert not any(c.endswith(("_20", "_10")) for c in thirty.columns)
    ten = stage_matrix(frame, "10")
    assert {"abs_change_30_20", "abs_change_20_10", "abs_change_30_10", "log_ratio_30_10"} <= set(ten.columns)
    assert ten["abs_change_20_10"].tolist() == pytest.approx([-0.3, 0.6])
