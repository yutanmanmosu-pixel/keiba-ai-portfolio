from __future__ import annotations

from pathlib import Path

import pytest
from conftest import REAL_CSV, make_row, requires_real_csv, write_target_csv

from keiba_ai.errors import SourceFormatError
from keiba_ai.target_columns import EXPECTED_HEADER
from keiba_ai.target_csv import TargetCsvProvider


def test_parse_small_csv(small_csv: Path) -> None:
    batch = TargetCsvProvider(small_csv).load()
    assert len(batch.races) == 2
    assert len(batch.runners) == 5
    assert len(batch.results) == 5
    assert batch.odds_snapshots == []

    race = batch.races[0]
    assert race.race_id == "2017010505010101"
    assert race.race_date == "2017-01-05"
    assert race.place_code == "05"
    assert race.race_number == "01"
    assert race.distance_m == 1600
    assert race.source_race_key == "05171101"

    runner = batch.runners[0]
    assert runner.horse_number == "01"
    assert runner.horse_id == "01100001"  # 先頭ゼロを保持
    assert runner.jockey_id == "00660"
    assert runner.horse_name == "テストホース01"  # 空白詰めを除去
    assert runner.source_row_id == "0517110101"
    assert runner.source_line_number == 2
    assert runner.raw_values[19] == "01"
    assert runner.raw_values[13] == "テストホース01    "  # 原値は変更しない


def test_abnormal_row_keeps_raw_values(small_csv: Path) -> None:
    batch = TargetCsvProvider(small_csv).load()
    result = next(r for r in batch.results if r.race_id.endswith("02") and r.horse_number == "02")
    assert result.finish_position == 0
    assert result.abnormal_code_raw == "1"
    assert result.win_odds_final_raw == "  -5.0"
    assert result.win_odds_final is None  # 負の値はオッズとして使わない


def test_header_mismatch_is_rejected(tmp_path: Path) -> None:
    header = list(EXPECTED_HEADER)
    header[20], header[21] = header[21], header[20]
    path = write_target_csv(tmp_path / "bad.csv", [make_row()], header=tuple(header))
    with pytest.raises(SourceFormatError, match="見出し行"):
        TargetCsvProvider(path).load()


def test_column_count_mismatch_is_rejected(tmp_path: Path) -> None:
    path = write_target_csv(tmp_path / "bad.csv", [make_row()], header=EXPECTED_HEADER[:-1])
    with pytest.raises(SourceFormatError, match="列数"):
        TargetCsvProvider(path).load()


def test_duplicate_race_and_horse_number_is_rejected(tmp_path: Path) -> None:
    rows = [make_row(horse_number="01"), make_row(horse_number="01", horse_id="09999999")]
    path = write_target_csv(tmp_path / "dup.csv", rows)
    with pytest.raises(SourceFormatError, match="重複"):
        TargetCsvProvider(path).load()


def test_row_id_inconsistent_with_columns_is_rejected(tmp_path: Path) -> None:
    path = write_target_csv(tmp_path / "bad.csv", [make_row(target_row_id="0517110102")])
    with pytest.raises(SourceFormatError, match="一致しません"):
        TargetCsvProvider(path).load()


def test_row_id_without_leading_zero_is_rejected(tmp_path: Path) -> None:
    path = write_target_csv(tmp_path / "bad.csv", [make_row(target_row_id="517110101")])
    with pytest.raises(SourceFormatError, match="10桁"):
        TargetCsvProvider(path).load()


def test_non_cp932_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "utf8.csv"
    path.write_text(",".join(EXPECTED_HEADER) + "\n", encoding="utf-8")
    with pytest.raises(SourceFormatError):
        TargetCsvProvider(path).load()


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(SourceFormatError, match="見つかりません"):
        TargetCsvProvider(tmp_path / "none.csv").load()


@requires_real_csv
def test_real_csv_summary() -> None:
    batch = TargetCsvProvider(REAL_CSV).load()
    assert len(batch.runners) == 4275
    assert len(batch.races) == 288
    dates = sorted(r.race_date for r in batch.races)
    assert (dates[0], dates[-1]) == ("2017-01-05", "2017-01-29")
    assert all(len(r.race_id) == 16 for r in batch.races)
    assert batch.warnings == []
