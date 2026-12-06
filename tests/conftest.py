"""テスト用の補助関数。ここで作るデータはすべて架空で、精度の確認には使わない。"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from keiba_ai.target_columns import COL, EXPECTED_COLUMN_COUNT, EXPECTED_HEADER

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_CSV = PROJECT_ROOT / "data" / "raw" / "target_results_201701_all.csv"

requires_real_csv = pytest.mark.skipif(not REAL_CSV.is_file(), reason="実データCSVが無い環境ではスキップ")


def make_row(
    *,
    yy: str = "17",
    month: str = "01",
    day: str = "05",
    place_code: str = "05",
    place_name: str = "東京",
    kai: str = "1",
    nichi: str = "1",
    race_number: str = "01",
    horse_number: str = "01",
    field_size: str = "3",
    **overrides: str,
) -> list[str]:
    """架空の成績CSV 1行（52列）。レースIDは他の列と整合するように作る。"""
    values: dict[str, str] = {
        "year_yy": yy,
        "month": month,
        "day": day,
        "kai": kai,
        "place_name": place_name,
        "nichi": nichi,
        "race_number": race_number,
        "race_name": "架空未勝利",
        "class_code": "7",
        "surface": "ダ",
        "course_code": "1",
        "distance_m": "1600",
        "track_condition": "良",
        "horse_name": f"テストホース{horse_number}    ",
        "sex": "牡",
        "age": "3",
        "jockey_name": "架空騎手",
        "carried_weight": "56.0",
        "field_size": field_size,
        "horse_number": horse_number,
        "finish_position": str(int(horse_number)),
        "arrival_position": str(int(horse_number)),
        "abnormal_code": "0",
        "margin_time": "0.1",
        "popularity": str(int(horse_number)),
        "run_time": "98.0",
        "run_clock": "1380",
        "unnamed_27": "0",
        "corner_1": "0",
        "corner_2": "0",
        "corner_3": "1",
        "corner_4": "1",
        "last_3f": "37.0",
        "body_weight": "480",
        "trainer_name": "架空調教師",
        "affiliation": "美",
        "prize": "0",
        "horse_id": f"0110{int(horse_number):04d}",
        "jockey_id": "00660",
        "trainer_id": "01054",
        "target_row_id": f"{place_code}{yy}{kai}{nichi}{race_number}{horse_number}",
        "win_odds_final": "   5.0",
        "horse_mark_1": "  ",
        "race_mark_1": "    ",
        "pci": "50.0",
    }
    values.update(overrides)
    row = [""] * EXPECTED_COLUMN_COUNT
    for name, value in values.items():
        row[COL[name]] = value
    return row


def write_target_csv(path: Path, rows: list[list[str]], header: tuple[str, ...] = EXPECTED_HEADER) -> Path:
    with path.open("w", encoding="cp932", newline="") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture
def small_csv(tmp_path: Path) -> Path:
    """2レース（3頭・2頭）の架空CSV。2レース目の2番は異常コードあり・オッズ-5.0。"""
    rows = [make_row(horse_number=f"{i:02d}") for i in (1, 2, 3)]
    rows += [
        make_row(race_number="02", horse_number="01", field_size="2"),
        make_row(
            race_number="02", horse_number="02", field_size="2",
            finish_position="0", arrival_position="0", abnormal_code="1", win_odds_final="  -5.0",
        ),
    ]
    return write_target_csv(tmp_path / "sample.csv", rows)


def synthetic_frame(n_dates: int = 12, races_per_day: int = 3, horses_per_race: int = 8, seed: int = 0) -> pd.DataFrame:
    """db.load_model_frame と同じ列を持つ架空データ（週1開催、同じ馬が繰り返し出走）。"""
    rng = np.random.default_rng(seed)
    start = date(2017, 1, 7)
    horse_pool = [f"{2014100000 + i}" for i in range(races_per_day * horses_per_race * 2)]
    rows = []
    for d in range(n_dates):
        race_date = (start + timedelta(days=7 * d)).isoformat()
        horses = rng.permutation(horse_pool)
        for r in range(races_per_day):
            race_id = race_date.replace("-", "") + f"050101{r + 1:02d}"
            order = rng.permutation(horses_per_race) + 1
            for h in range(horses_per_race):
                rows.append({
                    "race_id": race_id,
                    "race_date": race_date,
                    "place_code": "05",
                    "race_name": "架空500万下",
                    "class_code": "23",
                    "surface": "芝" if r % 2 else "ダ",
                    "distance_m": 1600 + 200 * r,
                    "field_size": horses_per_race,
                    "horse_number": f"{h + 1:02d}",
                    "horse_id": horses[r * horses_per_race + h],
                    "sex": "牡" if h % 2 else "牝",
                    "age": 3 + h % 3,
                    "carried_weight": 54.0 + h % 3,
                    "jockey_id": f"0{h % 5:04d}",
                    "finish_position": int(order[h]),
                    "finish_position_raw": str(order[h]),
                    "abnormal_code_raw": "0",
                    "last_3f_raw": f"{35 + rng.random() * 3:.1f}",
                    "win_odds_final_raw": f"{2 + rng.random() * 30:.1f}",
                    "win_odds_final": round(2 + rng.random() * 30, 1),
                })
    return pd.DataFrame(rows)
