"""CSVの列の位置と意味を固定するテスト。列対応を変えたらここも意図して変更すること。"""

from __future__ import annotations

import csv

from conftest import REAL_CSV, requires_real_csv

from keiba_ai.target_columns import (
    COL,
    EXPECTED_COLUMN_COUNT,
    EXPECTED_HEADER,
    NOT_FOR_FEATURES,
    SPEC_BY_NAME,
    TARGET_RESULT_COLUMNS,
    Timing,
)


def test_52_columns_in_order() -> None:
    assert EXPECTED_COLUMN_COUNT == 52
    assert [c.index for c in TARGET_RESULT_COLUMNS] == list(range(52))
    assert len({c.name for c in TARGET_RESULT_COLUMNS}) == 52


def test_key_column_positions_are_fixed() -> None:
    expected = {
        "year_yy": (0, "年"),
        "month": (1, "月"),
        "day": (2, "日"),
        "kai": (3, "回次"),
        "place_name": (4, "場所"),
        "nichi": (5, "日次"),
        "race_number": (6, "レース番号"),
        "distance_m": (11, "距離"),
        "field_size": (18, "頭数"),
        "horse_number": (19, "馬番"),
        "finish_position": (20, "確定着順"),
        "abnormal_code": (22, "異常コード"),
        "popularity": (24, "人気順"),
        "unnamed_27": (27, ""),
        "last_3f": (32, "上がり3Fタイム"),
        "horse_id": (37, "血統登録番号"),
        "jockey_id": (38, "騎手コード"),
        "target_row_id": (40, "レースID"),
        "win_odds_final": (48, "単勝オッズ"),
        "pci": (51, "PCI"),
    }
    for name, (index, header) in expected.items():
        assert COL[name] == index, name
        assert EXPECTED_HEADER[index] == header, name


def test_empty_header_column_is_not_used_for_features() -> None:
    assert EXPECTED_HEADER.count("") == 1
    assert SPEC_BY_NAME["unnamed_27"].timing is Timing.UNKNOWN


def test_post_race_and_market_columns_are_marked_not_for_features() -> None:
    must_block = {
        "finish_position", "arrival_position", "abnormal_code", "margin_time", "popularity", "run_time",
        "run_clock", "corner_1", "corner_2", "corner_3", "corner_4", "last_3f", "prize", "win_odds_final",
        "pci", "track_condition", "body_weight", "horse_mark_1", "race_mark_1", "unnamed_27",
    }
    assert must_block <= NOT_FOR_FEATURES


@requires_real_csv
def test_real_csv_header_matches_mapping() -> None:
    with REAL_CSV.open(encoding="cp932", newline="") as f:
        header = next(csv.reader(f))
    assert tuple(header) == EXPECTED_HEADER
