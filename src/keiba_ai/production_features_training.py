"""調教の特徴量（v8 候補の追加グループ）。**v7 の本番コード・本番モデルは変更しない。**

作るもの（すべて「そのレースの日より前」の調教だけを使う）:
- days_since_last_workout / workouts_last7d / workouts_last14d
- final_workout_4f / final_workout_3f / final_workout_1f（レース直前の最終追い切り）
- workout_best_4f_last14d / workout_best_1f_last14d
- workout_count_since_last_race
- workout_speed_trend（直近の追い切り時計が、その馬の平常値よりどれだけ速いか）
- final_workout_vs_horse_baseline

未来情報の防止:
- 調教はレースIDを持たないので、「馬ID × 調教年月日 < レース日」だけで結びつける（当日の調教も使わない）。
- 美浦の坂路は 2004-11-29 以前が600m計測なので、`short_course = 1` の行は**4F・3Fの比較に使わない**。
- ウッドは美浦2000m・栗東1800mで計測距離が違うため、**時計の絶対値を混ぜず、坂路と分けて扱う**
  （ここでは坂路を主に使い、ウッドは本数の集計だけに使う）。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from keiba_ai.production_features import _day_numbers, _text
from keiba_ai.production_features_v2 import FeatureSpecV2, specs_payload, validate_feature_specs_v2

FEATURE_SET_VERSION = "jv-features-training"
RECENT_DAYS = (7, 14)
BASELINE_MIN_WORKOUTS = 3   # 平常値を出すのに必要な過去の追い切り本数

# ありえない時計を欠損にする範囲（秒）。取り込み時の欠損規則（0000/000 と 9999/999）をすり抜けた値への安全弁。
# 実測の分布は坂路4F 47〜93秒・1F 11〜22秒（0.1〜99.9パーセンタイル）で、ここでの上限はそれよりずっと緩い。
# 速い追い切りも遅いキャンターも残し、4F 148秒・1F 86秒のような明らかな異常だけを落とす。
PLAUSIBLE_SECONDS: dict[str, tuple[float, float]] = {
    "total_4f_seconds": (40.0, 120.0),
    "total_3f_seconds": (30.0, 100.0),
    "total_1f_seconds": (8.0, 40.0),
}

_TRAINING = ("jv_training_hanro.training_date", "jv_training_hanro.total_4f_seconds",
             "jv_training_hanro.total_3f_seconds", "jv_training_hanro.total_1f_seconds",
             "jv_training_wood.training_date")
_RES = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")


def _s(name: str, description: str) -> FeatureSpecV2:
    return FeatureSpecV2(name, "numeric", "training", _TRAINING, (*_TRAINING, *_RES), description)


TRAINING_SPECS: tuple[FeatureSpecV2, ...] = (
    _s("days_since_last_workout", "レース前の最後の追い切りからの日数"),
    _s("workouts_last7d", "レース前7日間の調教本数（坂路＋ウッド）"),
    _s("workouts_last14d", "同・14日間"),
    _s("final_workout_4f", "最終追い切りの4ハロン時計（秒。美浦600m期間は使わない）"),
    _s("final_workout_3f", "最終追い切りの3ハロン時計（秒）"),
    _s("final_workout_1f", "最終追い切りのラスト1ハロン時計（秒）"),
    _s("workout_best_4f_last14d", "14日間で最も速い4ハロン時計（秒）"),
    _s("workout_best_1f_last14d", "14日間で最も速いラスト1ハロン時計（秒）"),
    _s("workout_count_since_last_race", "前走から今回までの調教本数"),
    _s("workout_speed_trend", "直近3本の1ハロン時計の傾き（負なら速くなっている）"),
    _s("final_workout_vs_horse_baseline", "最終追い切りの1ハロン時計 − その馬の平常値（負なら速い）"),
)
TRAINING_FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in TRAINING_SPECS)


def validate_training() -> None:
    validate_feature_specs_v2(TRAINING_SPECS)


def definition_sha256() -> str:
    payload = {**specs_payload(FEATURE_SET_VERSION, TRAINING_SPECS), "recent_days": list(RECENT_DAYS),
               "baseline_min": BASELINE_MIN_WORKOUTS}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def load_training(conn: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    """坂路とウッドの調教を読む（取り込み前なら空の表）。"""
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    empty = pd.DataFrame(columns=["horse_id", "training_date", "training_time", "total_4f_seconds",
                                  "total_3f_seconds", "total_1f_seconds", "short_course"])
    # 調教時刻も読む。同じ馬・同じ日に2本以上の調教がある組が 6.8%（320,913 / 4,720,479）あり、
    # 時刻が無いと「最終追い切り」がどの1本になるか決まらない（並び順しだいで値が変わってしまう）
    hanro = pd.read_sql_query(
        "SELECT horse_id, training_date, training_time, total_4f_seconds, total_3f_seconds, total_1f_seconds,"
        " COALESCE(short_course, 0) AS short_course FROM jv_training_hanro", conn) if "jv_training_hanro" in tables else empty
    wood = pd.read_sql_query(
        "SELECT horse_id, training_date, training_time, total_4f_seconds, total_3f_seconds, total_1f_seconds,"
        " 0 AS short_course FROM jv_training_wood", conn) if "jv_training_wood" in tables else empty.copy()
    return {"hanro": _drop_impossible(hanro), "wood": _drop_impossible(wood)}


def load_training_for_horses(conn: sqlite3.Connection, horse_ids: list[str],
                             before_date: str | None = None) -> dict[str, pd.DataFrame]:
    """指定した馬の調教だけを読む（本番の予測用）。before_date より**前**の日付だけ（当日は読まない）。

    調教の特徴量は「その馬の、そのレース日より前の調教」だけで決まるので、対象馬の分だけ読めば
    全体（約580万本）を読んだときと同じ値になる。全部読むと遅く、メモリも重い。
    before_date は ISO 形式（YYYY-MM-DD）。DB の training_date も同じ形式で保存されている。
    """
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    columns = ("horse_id, training_date, training_time, total_4f_seconds, total_3f_seconds, total_1f_seconds")
    out: dict[str, pd.DataFrame] = {}
    for kind, table, short in (("hanro", "jv_training_hanro", "COALESCE(short_course, 0) AS short_course"),
                               ("wood", "jv_training_wood", "0 AS short_course")):
        if table not in tables or not horse_ids:
            out[kind] = pd.DataFrame(columns=["horse_id", "training_date", "training_time", "total_4f_seconds",
                                              "total_3f_seconds", "total_1f_seconds", "short_course"])
            continue
        frames = []
        for start in range(0, len(horse_ids), 500):  # SQLite の変数の上限を超えないように分けて読む
            chunk = horse_ids[start:start + 500]
            marks = ",".join("?" for _ in chunk)
            where = f"horse_id IN ({marks})" + (" AND training_date < ?" if before_date else "")
            params: list[object] = [*chunk] + ([before_date] if before_date else [])
            frames.append(pd.read_sql_query(f"SELECT {columns}, {short} FROM {table} WHERE {where}", conn,
                                            params=params))
        out[kind] = _drop_impossible(pd.concat(frames, ignore_index=True))
    return out


def _drop_impossible(frame: pd.DataFrame) -> pd.DataFrame:
    """ありえない時計（PLAUSIBLE_SECONDS の外）を欠損にする。行は消さない（本数の集計に残すため）。"""
    if frame.empty:
        return frame
    out = frame.copy()
    for column, (low, high) in PLAUSIBLE_SECONDS.items():
        if column in out:
            values = pd.to_numeric(out[column], errors="coerce")
            out[column] = values.where((values >= low) & (values <= high))
    return out


def build_training_features(source: pd.DataFrame, workouts: dict[str, pd.DataFrame],
                            rows: np.ndarray | None = None) -> pd.DataFrame:
    """調教の特徴量（キー列 + 11個）。source は出馬表・過去走の材料（race_date / horse_id が要る）。

    rows に行の位置を渡すと、その行だけ計算し、ほかは欠損のままにする（本番の予測用。対象レースの行だけでよい）。
    渡した行の値は、全行を計算したときと同じ（各行は自分の馬の、自分のレース日より前の調教だけで決まるため）。
    """
    validate_training()
    src = source.reset_index(drop=True)
    race_day = _day_numbers(src["race_date"])
    horse = _text(src["horse_id"]).to_numpy(dtype=object)

    hanro = workouts["hanro"].copy()
    wood = workouts["wood"].copy()
    for frame in (hanro, wood):
        if not frame.empty:
            frame["horse_id"] = frame["horse_id"].astype(str)
            frame["day"] = _day_numbers(frame["training_date"])
    hanro["kind"] = "hanro"
    wood["kind"] = "wood"
    all_workouts = pd.concat([hanro, wood], ignore_index=True) if len(hanro) or len(wood) else pd.DataFrame(
        columns=["horse_id", "day", "training_time", "total_4f_seconds", "total_3f_seconds", "total_1f_seconds",
                 "short_course", "kind"])

    out: dict[str, np.ndarray] = {name: np.full(len(src), np.nan) for name in TRAINING_FEATURE_NAMES}
    if all_workouts.empty:
        keys = pd.DataFrame({"race_id": src["race_id"].to_numpy(), "race_date": src["race_date"].to_numpy(),
                             "horse_id": src["horse_id"].to_numpy(), "horse_number": src["horse_number"].to_numpy()})
        result = pd.concat([keys, pd.DataFrame(out)], axis=1)
        result.index = source.index
        return result

    # 同じ日に複数本あるときは調教時刻の順にし、安定ソートで並びを決める。
    # 既定の quicksort は非安定で、無関係な行の並び替えで「最終追い切り」が変わってしまうため
    all_workouts["_time"] = all_workouts.get("training_time", pd.Series("", index=all_workouts.index)).fillna("").astype(str)
    by_horse: dict[str, pd.DataFrame] = {
        name: group.sort_values(["day", "_time"], kind="stable")
        for name, group in all_workouts.groupby("horse_id")}
    previous_race_day = _previous_race_day(src, horse, race_day)

    positions = range(len(src)) if rows is None else (int(i) for i in rows)
    for index in positions:
        group = by_horse.get(str(horse[index]))
        if group is None:
            continue
        past = group[group["day"] < race_day[index]]  # レース当日の調教も使わない
        if past.empty:
            continue
        last_day = float(past["day"].iloc[-1])
        out["days_since_last_workout"][index] = race_day[index] - last_day
        for days in RECENT_DAYS:
            window = past[past["day"] >= race_day[index] - days]
            out[f"workouts_last{days}d"][index] = float(len(window))
        # 最終追い切り（坂路のみ。美浦600m期間の4F・3Fは使わない）
        hanro_past = past[past["kind"] == "hanro"]
        if not hanro_past.empty:
            final = hanro_past.iloc[-1]
            usable = not bool(final.get("short_course", 0))
            out["final_workout_4f"][index] = float(final["total_4f_seconds"]) if usable and pd.notna(final["total_4f_seconds"]) else np.nan
            out["final_workout_3f"][index] = float(final["total_3f_seconds"]) if usable and pd.notna(final["total_3f_seconds"]) else np.nan
            out["final_workout_1f"][index] = float(final["total_1f_seconds"]) if pd.notna(final["total_1f_seconds"]) else np.nan
            recent = hanro_past[hanro_past["day"] >= race_day[index] - 14]
            usable_recent = recent[recent["short_course"] == 0]
            if not usable_recent.empty and usable_recent["total_4f_seconds"].notna().any():
                out["workout_best_4f_last14d"][index] = float(usable_recent["total_4f_seconds"].min())
            if not recent.empty and recent["total_1f_seconds"].notna().any():
                out["workout_best_1f_last14d"][index] = float(recent["total_1f_seconds"].min())
            # 平常値（14日より前の1ハロン時計の中央値）と、直近3本の傾き
            baseline_rows = hanro_past[hanro_past["day"] < race_day[index] - 14]["total_1f_seconds"].dropna()
            if len(baseline_rows) >= BASELINE_MIN_WORKOUTS and pd.notna(out["final_workout_1f"][index]):
                out["final_workout_vs_horse_baseline"][index] = out["final_workout_1f"][index] - float(baseline_rows.median())
            last_three = hanro_past["total_1f_seconds"].dropna().tail(3)
            if len(last_three) >= 3:
                out["workout_speed_trend"][index] = float(np.polyfit(np.arange(len(last_three), dtype=float),
                                                                    last_three.to_numpy(dtype=float), 1)[0])
        if not np.isnan(previous_race_day[index]):
            since = past[past["day"] > previous_race_day[index]]
            out["workout_count_since_last_race"][index] = float(len(since))

    keys = pd.DataFrame({"race_id": src["race_id"].to_numpy(), "race_date": src["race_date"].to_numpy(),
                         "horse_id": src["horse_id"].to_numpy(), "horse_number": src["horse_number"].to_numpy()})
    result = pd.concat([keys, pd.DataFrame(out)], axis=1)
    result.index = source.index
    return result


def _previous_race_day(src: pd.DataFrame, horse: np.ndarray, race_day: np.ndarray) -> np.ndarray:
    """その馬の前走の日（無ければ欠損）。"""
    from keiba_ai.production_features import _cumulative_before, row_status

    started = row_status(src).started.to_numpy()
    table = pd.DataFrame({"horse": horse, "day": race_day, "last": race_day})[started]
    table = table.sort_values(["horse", "day"], kind="stable").drop_duplicates(["horse", "day"], keep="last")
    joined = _cumulative_before(pd.DataFrame({"horse": horse, "day": race_day}), table, ["horse"], ["last"])
    return joined["last"].to_numpy(dtype=float)
