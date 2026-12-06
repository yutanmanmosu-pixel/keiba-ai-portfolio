"""jv-features-v8（候補・研究中）: v7（jv-features-v6 の187特徴量）に足す**新しい情報だけ**を作る。

**v7 の本番コード・本番モデルは変更しない。** ここで作るのは v7 に無い情報に絞った候補だけで、
v7 に既にある特徴量（days_since_prev・speed_index_trend・margin_trend・fast_pace_fit など）は作り直さない。

グループ:
- rotation … その馬自身の「いつものローテーション」と比べて、今回の間隔が長いか短いか
- trend    … 直近5走の傾き（上向き・横ばい・下向きを連続値で）
- lap      … ラップ形の傾きと、芝ダ別・距離別に分けたラップ適性
- relative … 同じコースの標準と比べたラップの相対評価
- content  … 前走の勝ち馬・上位馬の「その時点での実力」

判明時点（未来情報の防止）:
- すべて**過去走（対象レースより前の日）だけ**から作る。当該レースの結果・着差・ラップ・確定オッズは使わない。
- コースの標準ラップも「その過去走の日より前」のレースだけで作る（v6 のタイム指数と同じ考え方）。
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.production_features import _cumulative_before, _day_numbers, _text, row_status
from keiba_ai.production_features_v2 import (
    FeatureSpecV2,
    _join,
    _keyed_before,
    distance_band,
    resolve_track_condition_codes,
    specs_payload,
)
from keiba_ai.production_features_v4 import _num, corner_ratio, course_key
from keiba_ai.production_features_v5 import SPEED_MIN_SAMPLES, _rolling, run_time_seconds
from keiba_ai.production_features_v6 import (
    LAP_MIN_RACES,
    LAP_PRIOR_RACES,
    PACE_SHAPE_THRESHOLD,
    lap_statistics,
    margin_to_winner,
)
from keiba_ai.production_features_v6 import definition_sha256 as v6_definition_sha256

FEATURE_SET_VERSION = "jv-features-v8"
TREND_WINDOW = 5          # 傾きを見る直近の出走数
MIN_TREND_STARTS = 3      # 傾きを出すのに必要な最低出走数
INTERVAL_PRIOR_STARTS = 3.0  # 自分の平均間隔の縮小推定（全体平均へ寄せる仮想出走数）

_RES = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")
_TIME = ("jv_runner_results.run_time_raw", "jv_races.distance_m", "jv_races.place_code", "jv_races.surface",
         "jv_races.track_code", "jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code", *_RES)
_MARGIN = ("jv_runner_results.time_diff_raw", "jv_runner_results.run_time_raw", *_RES)
_LAP = ("jv_race_results.lap_times_raw", "jv_race_results.first_3f_seconds", "jv_race_results.last_3f_seconds", *_RES)
_DATE = ("jv_races.race_date", *_RES)
_CORNERS = tuple(f"jv_runner_results.corner_{i}_raw" for i in range(1, 5))


def _s(name: str, group: str, current: tuple[str, ...], history: tuple[str, ...], description: str) -> FeatureSpecV2:
    return FeatureSpecV2(name, "numeric", group, current, history, description)


NEW_SPECS_V8: tuple[FeatureSpecV2, ...] = (
    # P. ローテーション（その馬のいつもの間隔と比べる）
    _s("horse_mean_race_interval", "rotation", (), _DATE, "その馬の過去の出走間隔の平均（日。全体平均へ縮小）"),
    _s("horse_median_race_interval", "rotation", (), _DATE, "同・中央値（日）"),
    _s("interval_minus_mean", "rotation", (), _DATE, "今回の間隔 − その馬の平均間隔（正なら休み明け寄り）"),
    _s("interval_ratio_to_mean", "rotation", (), _DATE, "今回の間隔 ÷ その馬の平均間隔"),
    _s("interval_zscore", "rotation", (), _DATE, "その馬の間隔の分布に対する今回の間隔の標準化"),
    _s("first_up", "rotation", (), _DATE, "休み明け初戦（中90日以上のあと1走目）"),
    _s("second_up", "rotation", (), _DATE, "休み明け2走目"),
    _s("third_up", "rotation", (), _DATE, "休み明け3走目"),
    # Q. 近走の傾き（上向き・横ばい・下向きを連続値で）
    _s("speed_index_slope_5", "trend", (), _TIME, "直近5走のタイム指数の傾き（1走あたりの変化）"),
    _s("speed_index_slope_3", "trend", (), _TIME, "直近3走のタイム指数の傾き"),
    _s("margin_slope_5", "trend", (), _MARGIN, "直近5走の着差（秒）の傾き（負なら詰めてきている）"),
    _s("position_gain_slope_5", "trend", (), (*_CORNERS, *_RES), "直近5走の「4角位置比率 − 着順比率」の傾き"),
    _s("field_strength_slope_5", "trend", (), _TIME, "直近5走の相手（出走馬平均タイム指数）の傾き"),
    _s("performance_slope_5", "trend", (), (*_TIME, *_MARGIN), "直近5走の内容評価（タイム指数 − 着差指数×0.5）の傾き"),
    # R. ラップ深化
    _s("pace_shape_slope_5", "lap", (), _LAP, "直近5走のレースの前後半差の傾き（前傾寄りに変わってきているか）"),
    _s("last3_pace_shape_mean", "lap", (), _LAP, "直近3走のレースの前後半差の平均"),
    _s("lap_fit_same_surface", "lap", ("jv_races.surface",), (*_LAP, *_TIME, "jv_races.surface"),
       "同じ芝ダートでの「前傾適性 − 後傾適性」"),
    _s("lap_fit_same_distance", "lap", ("jv_races.distance_m",), (*_LAP, *_TIME, "jv_races.distance_m"),
       "同じ距離帯での「前傾適性 − 後傾適性」"),
    _s("acceleration_profile", "lap", (), _LAP, "過去走で、後3Fが中盤ラップの3F換算よりどれだけ速かったかの平均（秒。瞬発戦なら正）"),
    # S. ラップの相対評価（同じコースの標準と比べる）
    _s("race_first3f_vs_standard_mean", "relative", (), (*_LAP, "jv_races.place_code", "jv_races.surface", "jv_races.distance_m"),
       "過去走の前3Fが同コース標準よりどれだけ速かったかの平均（秒。正なら速い）"),
    _s("race_last3f_vs_standard_mean", "relative", (), (*_LAP, "jv_races.place_code", "jv_races.surface", "jv_races.distance_m"),
       "同・後3F"),
    _s("pace_shape_vs_course_mean", "relative", (), (*_LAP, "jv_races.place_code", "jv_races.surface", "jv_races.distance_m"),
       "過去走の前後半差が同コース標準からどれだけ離れていたかの平均"),
    _s("horse_closing_vs_race_pace_mean", "relative", (), (*_LAP, "jv_runner_results.last_3f_raw", *_RES),
       "過去走で、自分の上がり3Fがそのレースの後3Fよりどれだけ速かったかの平均（秒）"),
    # T. 内容評価の深化（相手の「その時点での実力」）
    _s("prev_winner_ability", "content", (), _TIME, "前走の勝ち馬が、その前走の時点で持っていた直近5走タイム指数"),
    _s("last5_winner_ability_mean", "content", (), _TIME, "直近5走の勝ち馬の、その時点での実力の平均"),
    _s("prev_top3_ability", "content", (), _TIME, "前走の上位3頭の、その時点での実力の平均"),
)
NEW_GROUPS_V8: tuple[str, ...] = ("rotation", "trend", "lap", "relative", "content")
FEATURE_NAMES_V8: tuple[str, ...] = tuple(s.name for s in NEW_SPECS_V8)


def definition_sha256() -> str:
    payload = {**specs_payload(FEATURE_SET_VERSION, NEW_SPECS_V8), "base": v6_definition_sha256(),
               "trend_window": TREND_WINDOW, "min_trend_starts": MIN_TREND_STARTS, "interval_prior": INTERVAL_PRIOR_STARTS,
               "interval_prior_source": "as-of（その日より前の全馬の間隔）。2026-09-21 に全期間平均から修正"}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _slope(frame: pd.DataFrame, column: str, window: int) -> np.ndarray:
    """馬ごとに、直近 window 走の値の傾き（最小二乗。x は0,1,2…）。出走が足りなければ欠損。"""
    def fit(values: pd.Series) -> float:
        y = values.to_numpy(dtype=float)
        ok = ~np.isnan(y)
        if ok.sum() < MIN_TREND_STARTS:
            return np.nan
        x = np.arange(len(y), dtype=float)[ok]
        y = y[ok]
        return float(np.polyfit(x, y, 1)[0])

    return (frame.groupby("horse", sort=False)[column]
            .rolling(window, min_periods=MIN_TREND_STARTS).apply(fit, raw=False)
            .reset_index(level=0, drop=True).sort_index().to_numpy(dtype=float))


def build_features_v8(source: pd.DataFrame) -> pd.DataFrame:  # noqa: C901
    """v8 の候補特徴量だけを作る（キー列 + 新しい特徴量）。v7 の特徴量は作らない。"""
    needed = ("time_diff_raw", "lap_times_raw", "race_first_3f_seconds", "race_last_3f_seconds")
    missing = [c for c in needed if c not in source]
    if missing:
        raise KeibaAIError(f"jv-features-v8 の作成に必要な列がありません: {', '.join(missing)}")
    src = source.reset_index(drop=True)
    day = _day_numbers(src["race_date"])
    status = row_status(src)
    started = status.started.to_numpy()
    valid = status.valid_finish.to_numpy()
    position = _num(src["finish_position"])
    horse = _text(src["horse_id"]).to_numpy(dtype=object)
    race = _text(src["race_id"])
    starters = status.started.groupby(race).transform("sum").to_numpy(dtype=float)
    finish_ratio = np.where(valid & (starters >= 2), (position - 1) / np.maximum(starters - 1, 1), np.nan)
    distance = _num(src["distance_m"])
    out: dict[str, np.ndarray] = {}

    # ---- 過去走ごとの素材（v6 と同じ定義のタイム指数・着差・ラップ） ----
    per100 = run_time_seconds(src["run_time_raw"]) / distance * 100
    track = resolve_track_condition_codes(src["surface"], src["turf_condition_code"], src["dirt_condition_code"])
    heavy = np.where(track.isin(["2", "3", "4"]).to_numpy(), "道悪", np.where((track == "1").to_numpy(), "良", "不明"))
    ckey = _join(course_key(src), pd.Series(heavy))
    timed = valid & ~np.isnan(per100)
    std = _keyed_before(ckey, day, ckey[timed], day[timed], {"n": np.ones(int(timed.sum())), "t": per100[timed]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        standard = np.where(std["n"] >= SPEED_MIN_SAMPLES, std["t"] / std["n"], np.nan)
    residual = np.where(timed, per100 - standard, np.nan)
    day_key = _join(pd.Series(src["race_date"]), _text(src["place_code"]), _text(src["surface"]))
    speed = -(residual - pd.Series(residual).groupby(day_key).transform("mean").to_numpy()) * 10
    margin = margin_to_winner(src, valid, position)
    margin_index = np.where(np.isnan(margin), np.nan, margin / distance * 100 * 10)
    combined = speed - 0.5 * margin_index
    field_speed = pd.Series(np.where(started, speed, np.nan)).groupby(race).transform("mean").to_numpy(float)
    c4 = corner_ratio(src["corner_4_raw"], starters)
    gain = c4 - finish_ratio

    first_3f = pd.to_numeric(src["race_first_3f_seconds"], errors="coerce").to_numpy(float)
    race_last_3f = pd.to_numeric(src["race_last_3f_seconds"], errors="coerce").to_numpy(float)
    lap_std, lap_mid = lap_statistics(src["lap_times_raw"])
    shape = first_3f - race_last_3f
    horse_last_3f = pd.to_numeric(_text(src["last_3f_raw"]), errors="coerce").where(lambda v: v > 0).to_numpy(float) / 10

    # コースごとの標準ラップ（その日より前のレースだけ）
    course = course_key(src).to_numpy(dtype=object)
    lap_known = started & ~np.isnan(shape)
    sums = _keyed_before(course, day, course[lap_known], day[lap_known],
                         {"n": np.ones(int(lap_known.sum())), "first": np.nan_to_num(first_3f[lap_known]),
                          "last": np.nan_to_num(race_last_3f[lap_known]), "shape": np.nan_to_num(shape[lap_known])}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        enough = sums["n"] >= LAP_MIN_RACES
        course_first = np.where(enough, sums["first"] / sums["n"], np.nan)
        course_last = np.where(enough, sums["last"] / sums["n"], np.nan)
        course_shape = np.where(enough, sums["shape"] / sums["n"], np.nan)

    # ---- P. ローテーション ----
    order = pd.DataFrame({"horse": horse, "day": day})[started].sort_values(["horse", "day"], kind="stable")
    order = order.reset_index(drop=True)
    interval = order.groupby("horse", sort=False)["day"].diff().to_numpy(dtype=float)
    history = pd.DataFrame({"horse": order["horse"], "day": order["day"], "interval": interval})
    grouped = history.groupby("horse", sort=False)["interval"]
    history["mean_interval"] = grouped.transform(lambda s: s.shift().expanding().mean())
    history["median_interval"] = grouped.transform(lambda s: s.shift().expanding().median())
    history["std_interval"] = grouped.transform(lambda s: s.shift().expanding().std())
    history["prev_interval"] = interval
    history = history.drop_duplicates(["horse", "day"], keep="last")
    joined = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), history,
                                ["horse"], ["mean_interval", "median_interval", "std_interval"])
    days_since = np.full(len(src), np.nan)
    last_day = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}),
                                  pd.DataFrame({"horse": order["horse"], "day": order["day"], "last": order["day"]})
                                  .drop_duplicates(["horse", "day"], keep="last"), ["horse"], ["last"])["last"].to_numpy(float)
    days_since = day - last_day
    # 縮小推定の寄せ先＝全馬の出走間隔の平均。**その行の日より前に観測された間隔だけ**で作る。
    # （以前は材料全体の np.nanmean で、評価対象より未来の間隔まで平均に入っていた。
    #   本番の材料は前日までなので値が食い違い、3日分の突き合わせで 4 特徴量が不一致になって発覚した）
    seen = np.isfinite(interval)
    everyone = _keyed_before(
        np.full(len(src), "all", dtype=object), day, np.full(int(seen.sum()), "all", dtype=object),
        order["day"].to_numpy()[seen], {"n": np.ones(int(seen.sum())), "s": interval[seen]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        overall_mean = np.where(everyone["n"] > 0, everyone["s"] / everyone["n"], np.nan)
    mean_interval = joined["mean_interval"].to_numpy(float)
    counts = _keyed_before(horse, day, horse[started], day[started], {"n": np.ones(int(started.sum()))}, None)["n"]
    shrunk_mean = np.where(np.isnan(mean_interval), overall_mean,
                           (mean_interval * counts + overall_mean * INTERVAL_PRIOR_STARTS) / (counts + INTERVAL_PRIOR_STARTS))
    out["horse_mean_race_interval"] = shrunk_mean
    out["horse_median_race_interval"] = joined["median_interval"].to_numpy(float)
    out["interval_minus_mean"] = days_since - shrunk_mean
    with np.errstate(divide="ignore", invalid="ignore"):
        out["interval_ratio_to_mean"] = np.where(shrunk_mean > 0, days_since / shrunk_mean, np.nan)
        deviation = joined["std_interval"].to_numpy(float)
        out["interval_zscore"] = np.where(deviation > 1, (days_since - shrunk_mean) / deviation, np.nan)
    # 休み明けからの本数（中90日以上を休養とみなす）
    layoff = np.where(np.isnan(interval), np.nan, (interval >= 90).astype(float))
    run_number = []
    counter, previous_horse = np.nan, None
    for horse_id, flag in zip(order["horse"].to_numpy(), layoff, strict=True):
        if horse_id != previous_horse:
            counter = 1.0 if np.isnan(flag) else (1.0 if flag else np.nan)
        elif flag == 1.0:
            counter = 1.0
        elif not np.isnan(counter):
            counter += 1.0
        run_number.append(counter)
        previous_horse = horse_id
    numbers = pd.DataFrame({"horse": order["horse"], "day": order["day"], "run": run_number})
    numbers = numbers.drop_duplicates(["horse", "day"], keep="last")
    current = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), numbers, ["horse"], ["run"])["run"].to_numpy(float)
    this_run = np.where(days_since >= 90, 1.0, current + 1)
    for name, value in (("first_up", 1.0), ("second_up", 2.0), ("third_up", 3.0)):
        out[name] = np.where(np.isnan(this_run), np.nan, (this_run == value).astype(float))

    # ---- Q・R・S・T: 過去走ごとの値 → 直近の傾き・平均 ----
    per_start = pd.DataFrame({
        "horse": horse, "day": day, "speed": speed, "margin": margin, "gain": gain, "field": field_speed,
        "combined": combined, "shape": shape,
        # 中盤ラップ（1ハロン）の3F換算と、実際の後3Fの差。正なら終いが中盤より速い＝瞬発戦
        "accel": np.where(np.isnan(race_last_3f) | np.isnan(lap_mid), np.nan, lap_mid * 3 - race_last_3f),
        "first_vs": np.where(np.isnan(first_3f) | np.isnan(course_first), np.nan, course_first - first_3f),
        "last_vs": np.where(np.isnan(race_last_3f) | np.isnan(course_last), np.nan, course_last - race_last_3f),
        "shape_vs": np.where(np.isnan(shape) | np.isnan(course_shape), np.nan, shape - course_shape),
        "closing_vs": np.where(np.isnan(horse_last_3f) | np.isnan(race_last_3f), np.nan, race_last_3f - horse_last_3f),
    })[started].sort_values(["horse", "day"], kind="stable").reset_index(drop=True)

    rolled = pd.DataFrame({"horse": per_start["horse"], "day": per_start["day"]})
    for name, column, window in (("speed_index_slope_5", "speed", 5), ("speed_index_slope_3", "speed", 3),
                                 ("margin_slope_5", "margin", 5), ("position_gain_slope_5", "gain", 5),
                                 ("field_strength_slope_5", "field", 5), ("performance_slope_5", "combined", 5),
                                 ("pace_shape_slope_5", "shape", 5)):
        rolled[name] = _slope(per_start, column, window)
    means3 = _rolling(per_start, ["shape"], 3, "mean")
    rolled["last3_pace_shape_mean"] = means3["shape"].to_numpy()
    means5 = _rolling(per_start, ["accel", "first_vs", "last_vs", "shape_vs", "closing_vs"], 5, "mean")
    rolled["acceleration_profile"] = means5["accel"].to_numpy()
    rolled["race_first3f_vs_standard_mean"] = means5["first_vs"].to_numpy()
    rolled["race_last3f_vs_standard_mean"] = means5["last_vs"].to_numpy()
    rolled["pace_shape_vs_course_mean"] = means5["shape_vs"].to_numpy()
    rolled["horse_closing_vs_race_pace_mean"] = means5["closing_vs"].to_numpy()
    columns = [c for c in rolled.columns if c not in ("horse", "day")]
    rolled = rolled.drop_duplicates(["horse", "day"], keep="last")
    last = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), rolled, ["horse"], columns)
    for name in columns:
        out[name] = last[name].to_numpy(float)

    # ---- R: 芝ダ別・距離帯別のラップ適性（前傾適性 − 後傾適性） ----
    fast = started & (shape >= PACE_SHAPE_THRESHOLD) & ~np.isnan(speed)
    slow = started & (shape <= -PACE_SHAPE_THRESHOLD) & ~np.isnan(speed)
    for name, other in (("lap_fit_same_surface", _text(src["surface"])), ("lap_fit_same_distance", distance_band(src["distance_m"]))):
        key = _join(pd.Series(horse), other)
        fits = {}
        for label, mask in (("fast", fast), ("slow", slow)):
            sums = _keyed_before(key, day, key[mask], day[mask], {"n": np.ones(int(mask.sum())), "s": speed[mask]}, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                fits[label] = np.where(sums["n"] > 0, sums["s"] / (sums["n"] + LAP_PRIOR_RACES), np.nan)
        out[name] = fits["fast"] - fits["slow"]

    # ---- T: 相手の「その時点での実力」（過去走の勝ち馬・上位3頭の直近5走タイム指数） ----
    ability_rolled = _rolling(pd.DataFrame({"horse": per_start["horse"], "speed": per_start["speed"]}), ["speed"], 5, "mean")
    ability_table = pd.DataFrame({"horse": per_start["horse"], "day": per_start["day"], "ability": ability_rolled["speed"].to_numpy()})
    ability_table = ability_table.drop_duplicates(["horse", "day"], keep="last")
    ability = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), ability_table, ["horse"], ["ability"])["ability"].to_numpy(float)
    winner_ability = pd.Series(np.where(valid & (position == 1), ability, np.nan)).groupby(race).transform("max").to_numpy(float)
    top3_ability = pd.Series(np.where(valid & (position <= 3), ability, np.nan)).groupby(race).transform("mean").to_numpy(float)
    opponents = pd.DataFrame({"horse": horse, "day": day, "winner": winner_ability, "top3": top3_ability})[started]
    opponents = opponents.sort_values(["horse", "day"], kind="stable").reset_index(drop=True)
    opponents_rolled = pd.DataFrame({"horse": opponents["horse"], "day": opponents["day"],
                                     "prev_winner_ability": opponents["winner"], "prev_top3_ability": opponents["top3"]})
    opponents_rolled["last5_winner_ability_mean"] = _rolling(opponents, ["winner"], 5, "mean")["winner"].to_numpy()
    opponents_rolled = opponents_rolled.drop_duplicates(["horse", "day"], keep="last")
    opponent_last = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), opponents_rolled, ["horse"],
                                       ["prev_winner_ability", "prev_top3_ability", "last5_winner_ability_mean"])
    for name in ("prev_winner_ability", "prev_top3_ability", "last5_winner_ability_mean"):
        out[name] = opponent_last[name].to_numpy(float)

    keys = pd.DataFrame({"race_id": src["race_id"].to_numpy(), "race_date": src["race_date"].to_numpy(),
                         "horse_id": src["horse_id"].to_numpy(), "horse_number": src["horse_number"].to_numpy()})
    extra = pd.DataFrame({name: np.asarray(out[name], dtype=float) for name in FEATURE_NAMES_V8})
    result = pd.concat([keys, extra], axis=1)
    result.index = source.index
    return result
