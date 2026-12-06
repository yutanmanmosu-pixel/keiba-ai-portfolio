"""本番モデルのテスト用の架空データ（load_feature_source と同じ列）。値はすべて架空で、精度の確認には使わない。"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from keiba_ai.production_features import load_feature_source  # noqa: F401  列の契約の参照元

SOURCE_COLUMNS: tuple[str, ...] = (
    "race_id", "race_date", "race_key", "place_code", "race_number", "race_data_kubun", "track_code", "surface",
    "distance_m", "registered_count", "grade_code", "race_type_code", "condition_code_2yo", "condition_code_3yo",
    "condition_code_4yo", "condition_code_5up", "condition_code_youngest", "race_fetched_at", "horse_id",
    "horse_number", "horse_name", "frame_number", "sex_code", "age", "carried_weight", "jockey_code",
    "card_abnormal_code", "card_fetched_at", "result_abnormal_code", "finish_position", "last_3f_raw",
    "final_win_odds", "final_popularity", "win_payout_yen", "has_payout",
)


def race_rows(
    *, race_date: str, place: str = "05", race_no: int = 1, track_code: str = "11", surface: str = "芝",
    distance: int = 1600, condition: str = "005", data_kubun: str = "7",
    horses: list[tuple[str, str, int | None, str]],
) -> list[dict[str, object]]:
    """horses: (馬ID, 騎手コード, 確定着順 or None, 異常区分)。着順1位の馬に単勝払戻を付ける。"""
    day = date.fromisoformat(race_date)
    race_id = f"{day:%Y%m%d}{place}01{(day.toordinal() % 12) + 1:02d}{race_no:02d}"
    rows = []
    for i, (horse_id, jockey, position, code) in enumerate(horses, start=1):
        odds = float(2 + 3 * i)
        rows.append({
            "race_id": race_id, "race_date": race_date, "race_key": f"{day:%Y%m%d}{place}{race_no:02d}",
            "place_code": place, "race_number": f"{race_no:02d}", "race_data_kubun": data_kubun,
            "track_code": track_code, "surface": surface, "distance_m": distance, "registered_count": len(horses),
            "grade_code": "", "race_type_code": "13", "condition_code_2yo": "000", "condition_code_3yo": "000",
            "condition_code_4yo": "000", "condition_code_5up": condition, "condition_code_youngest": condition,
            "race_fetched_at": "2026-09-17T00:00:00+09:00", "horse_id": horse_id, "horse_number": f"{i:02d}",
            "horse_name": f"カクウ{i}", "frame_number": str((i + 1) // 2), "sex_code": "1", "age": 4,
            "carried_weight": 56.0, "jockey_code": jockey, "card_abnormal_code": code,
            "card_fetched_at": "2026-09-17T00:00:00+09:00", "result_abnormal_code": code,
            "finish_position": position, "last_3f_raw": f"{340 + i}" if position else "000",
            "final_win_odds": odds if code not in ("1", "2", "3") else None,
            "final_popularity": i if code not in ("1", "2", "3") else None,
            "win_payout_yen": odds * 100 if position == 1 else None, "has_payout": 1,
        })
    return rows


def synthetic_source(
    years: range = range(2017, 2026), dates_per_year: int = 6, races_per_day: int = 3, horses_per_race: int = 8,
    seed: int = 0,
) -> pd.DataFrame:
    """能力の高い馬ほど勝ちやすい架空データ（同じ馬・騎手が繰り返し出走）。"""
    rng = np.random.default_rng(seed)
    pool = [f"20{14 + i % 5}10{i:04d}" for i in range(80)]
    ability = dict(zip(pool, rng.normal(0, 1, len(pool))))
    jockeys = [f"0{1000 + j}" for j in range(8)]
    rows: list[dict[str, object]] = []
    for year in years:
        for k in range(dates_per_year):
            day = date(year, 1, 6) + timedelta(days=k * (360 // dates_per_year))
            for r in range(races_per_day):
                entrants = list(rng.choice(pool, horses_per_race, replace=False))
                strength = np.array([ability[h] for h in entrants]) + rng.normal(0, 0.8, horses_per_race)
                order = np.argsort(-strength)
                positions = np.empty(horses_per_race, dtype=int)
                positions[order] = np.arange(1, horses_per_race + 1)
                surface, track = (("芝", "11") if r % 2 == 0 else ("ダート", "24"))
                horses = [(h, jockeys[int(rng.integers(0, len(jockeys)))], int(positions[i]), "0") for i, h in enumerate(entrants)]
                race = race_rows(race_date=day.isoformat(), place="05" if r < 2 else "06", race_no=r + 1,
                                 track_code=track, surface=surface, distance=int(rng.choice([1200, 1400, 1600, 2000])),
                                 horses=horses)
                market = np.exp([ability[h] for h in entrants])
                fair = market / market.sum()
                for row, prob in zip(race, fair):
                    odds = round(max(1.1, 0.8 / prob), 1)
                    row["final_win_odds"] = odds
                    row["win_payout_yen"] = odds * 100 if row["finish_position"] == 1 else None
                ranks = pd.Series([-p for p in fair]).rank(method="first").astype(int).tolist()
                for row, rank in zip(race, ranks):
                    row["final_popularity"] = rank
                rows += race
    return pd.DataFrame(rows, columns=list(SOURCE_COLUMNS))
