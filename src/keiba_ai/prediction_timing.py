"""予測を保存してよい時刻の判定。発走時刻以後（または発走時刻が不明）のレースには予測を新規保存しない。"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from keiba_ai.expected_value import JST


def race_start(race_date: object, start_time: object) -> datetime | None:
    """jv_races の開催日 YYYY-MM-DD と発走時刻 hhmm → 日本時間の発走時刻。不明なら None。"""
    text = "" if start_time is None or (isinstance(start_time, float) and pd.isna(start_time)) else str(start_time).strip()
    if not (len(text) == 4 and text.isdigit() and text != "0000"):
        return None
    try:
        day = date.fromisoformat(str(race_date))
    except ValueError:
        return None
    return datetime.combine(day, datetime.min.time(), JST).replace(hour=int(text[:2]), minute=int(text[2:]))


def split_started_races(races: pd.DataFrame, now: datetime) -> tuple[pd.DataFrame, dict[str, str]]:
    """(予測してよいレース, 保存しないレース → 理由)。now はタイムゾーン付き。"""
    if now.tzinfo is None:
        raise ValueError("now にはタイムゾーンが必要です")
    if races.empty:
        return races, {}
    blocked: dict[str, str] = {}
    keep = []
    for r in races.itertuples(index=False):
        start = race_start(r.race_date, r.start_time)
        key = str(r.race_key)
        if start is None:
            blocked[key] = "発走時刻が不明のため予測を保存しません"
            keep.append(False)
        elif now >= start:
            blocked[key] = f"発走時刻（{start:%H:%M}）を過ぎているため予測を保存しません"
            keep.append(False)
        else:
            keep.append(True)
    return races[keep].reset_index(drop=True), blocked
