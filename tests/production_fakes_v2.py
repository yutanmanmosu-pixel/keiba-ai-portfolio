"""jv-features-v2 のテスト用の架空データ（v1 の架空データに調教師コードと RA の馬場状態を足す）。値はすべて架空。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from production_fakes import race_rows, synthetic_source


def add_v2_columns(source: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """レースごとに馬場状態（芝は turf、ダートは dirt に 1〜4）、馬ごとに調教師コードを付ける。"""
    rng = np.random.default_rng(seed)
    frame = source.copy()
    races = frame["race_id"].drop_duplicates().tolist()
    codes = dict(zip(races, rng.choice(["1", "1", "1", "2", "3", "4"], len(races))))
    code = frame["race_id"].map(codes)
    turf = frame["surface"] == "芝"
    frame["turf_condition_code"] = np.where(turf, code, "0")
    frame["dirt_condition_code"] = np.where(turf, "0", code)
    horses = sorted(frame["horse_id"].unique())
    trainers = dict(zip(horses, [f"0{2000 + i % 6}" for i in range(len(horses))]))
    frame["trainer_code"] = frame["horse_id"].map(trainers)
    frame["turf_condition_code"] = frame["turf_condition_code"].astype(object)
    frame["dirt_condition_code"] = frame["dirt_condition_code"].astype(object)
    frame["trainer_code"] = frame["trainer_code"].astype(object)
    return frame


def synthetic_source_v2(**kwargs: object) -> pd.DataFrame:
    seed = int(kwargs.pop("seed", 0))  # type: ignore[arg-type]
    return add_v2_columns(synthetic_source(seed=seed, **kwargs), seed=seed)  # type: ignore[arg-type]


def race_rows_v2(*, track: str = "1", trainer: str = "01001", **kwargs: object) -> list[dict[str, object]]:
    """race_rows に馬場状態（そのレースの芝ダートの側に入れる）と調教師を足す。"""
    rows = race_rows(**kwargs)  # type: ignore[arg-type]
    for row in rows:
        turf = row["surface"] == "芝"
        row["turf_condition_code"] = track if turf else "0"
        row["dirt_condition_code"] = "0" if turf else track
        row["trainer_code"] = trainer
    return rows
