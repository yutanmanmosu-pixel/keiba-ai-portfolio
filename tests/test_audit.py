from __future__ import annotations

from pathlib import Path

import pandas as pd

from keiba_ai.audit import format_report, frame_from_batch, run_audit
from keiba_ai.target_csv import TargetCsvProvider


def _frame(rows: list[tuple[str, int | None, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "race_id": race_id,
                "race_date": "2017-01-05",
                "horse_number": f"{i + 1:02d}",
                "field_size": field_size,
                "finish_position_raw": finish,
                "abnormal_code_raw": code,
                "win_odds_final_raw": odds,
            }
            for i, (race_id, field_size, finish, code, odds) in enumerate(rows)
        ]
    )


def test_small_csv_audit(small_csv: Path) -> None:
    report = run_audit(frame_from_batch(TargetCsvProvider(small_csv).load()))
    assert report.row_count == 5
    assert report.race_count == 2
    assert (report.date_min, report.date_max) == ("2017-01-05", "2017-01-05")
    assert report.duplicate_keys == []
    assert report.field_size_mismatches == []
    assert report.finish_distribution["0"] == 1
    assert report.abnormal_distribution == {"0": 4, "1": 1}
    assert len(report.odds_negative) == 1
    assert report.odds_negative_by_abnormal == {"1": 1}
    text = format_report(report, "テスト")
    assert "異常コードの分布" in text


def test_field_size_mismatch_is_detected() -> None:
    frame = _frame([("R1", 3, "1", "0", "2.0"), ("R1", 3, "2", "0", "3.0"), ("R2", 1, "1", "0", "1.5")])
    report = run_audit(frame)
    assert report.field_size_mismatches == [("R1", "3", 2)]


def test_duplicate_keys_and_odds_problems_are_detected() -> None:
    frame = _frame([("R1", 3, "1", "0", ""), ("R1", 3, "2", "0", "0"), ("R1", 3, "3", "0", "abc")])
    frame.loc[1, "horse_number"] = "01"
    report = run_audit(frame)
    assert report.duplicate_keys == [("R1", "01", 2)]
    assert len(report.odds_missing) == 1
    assert len(report.odds_zero) == 1
    assert len(report.odds_unparsable) == 1
    assert report.has_problems
