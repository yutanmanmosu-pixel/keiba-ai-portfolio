"""jv-features-v4（候補）: jv-features-v3 に、ブリンカー・乗り替わり・脚質・コース脚質バイアス・枠×コースバイアス・
内外回り・斤量増減を加えた特徴量。v3（本番候補の基準）は変更しない。

判明時点:
- 当該レースに使う列は出馬表（pre_race）だけ: ブリンカー（jv_runners.blinker）、斤量、枠番、騎手、トラックコード（内外回り）、距離、登録頭数。
- コーナー通過順（jv_runner_results.corner_*_raw）・脚質判定（running_style）・着順はレース後の値なので、
  前日までの過去走の集計にだけ使う（予測の出馬表では production_service_v2.POST_RACE_SOURCE_COLUMNS_V2 で空にする）。
- 集計はすべて「対象レースの日より前」（同日を含めない。merge_asof allow_exact_matches=False）。
- 馬体重（当日発表）は、過去データに発表時刻が無く予測時点で利用可能か確認できないため使わない。

グループ（アブレーション用。FeatureSpecV2.group）:
  blinker / jockey_change / style / course_style / course_frame / layout / weight_change

縮小推定の強さ（結果を見る前に固定。2025年以降は使っていない）:
- コース×脚質: 脚質別の全体勝率へ、事前の出走数 STYLE_PRIOR_STARTS で縮小した率 ÷ 全体勝率（比）
- コース×頭数帯×枠: 一様（1/頭数）を基準にした比 (勝数 + m) / (期待勝数 + m)、m = FRAME_PRIOR_EXPECTED_WINS
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.production_features import MISSING_CATEGORY, MISSING_JOCKEY_CODES, _cumulative_before, _day_numbers, _text, row_status
from keiba_ai.production_features_v2 import FeatureSpecV2, _join, _keyed_before, specs_payload, validate_feature_specs_v2
from keiba_ai.production_features_v3 import (
    EB_PRIOR_STARTS,
    FEATURE_SPECS_V3,
    FIXED_CATEGORIES_V3,
    build_features_v3,
    eb_rate,
    experience_band,
)
from keiba_ai.production_features_v3 import definition_sha256 as v3_definition_sha256

FEATURE_SET_VERSION = "jv-features-v4"
STYLE_WINDOW_STARTS = 5  # 脚質は直近5走から（1走で決めない）
STYLE_PRIOR_STARTS = 100.0
FRAME_PRIOR_EXPECTED_WINS = 10.0
FRAME_PRIOR_EXPECTED_TOP3 = 20.0
FIELD_BANDS: tuple[tuple[int, int, str], ...] = ((0, 10, "〜10頭"), (11, 14, "11〜14頭"), (15, 99, "15頭〜"))
FRAME_GROUPS: dict[int, str] = {1: "内", 2: "内", 3: "内", 4: "中", 5: "中", 6: "中", 7: "外", 8: "外"}
STYLE_CODES: dict[str, str] = {"1": "逃げ", "2": "先行", "3": "差し", "4": "追込"}
STYLE_KEYS: tuple[str, ...] = ("escape", "front", "stalker", "closer")
# トラックコード（コード表2009）→ コース形態。内回りと外回りを別のコースとして扱う
LAYOUT_BY_TRACK: dict[str, str] = {
    "10": "直線", "11": "内・単一", "12": "外回り", "13": "内→外", "14": "外→内", "15": "内2周", "16": "外2周",
    "17": "内・単一", "18": "外回り", "19": "内→外", "20": "外→内", "21": "内2周", "22": "外2周",
    "23": "ダート", "24": "ダート", "25": "ダート内", "26": "ダート外", "27": "サンド", "28": "サンド", "29": "ダート直線",
}
LAYOUT_CATEGORIES: tuple[str, ...] = (*sorted(set(LAYOUT_BY_TRACK.values())), MISSING_CATEGORY)
STYLE_CATEGORIES: tuple[str, ...] = (*STYLE_CODES.values(), MISSING_CATEGORY)

_RES = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")
_CORNERS = tuple(f"jv_runner_results.corner_{i}_raw" for i in range(1, 5))
_STYLE = ("jv_runner_results.running_style",)
_COURSE = ("jv_races.place_code", "jv_races.surface", "jv_races.distance_m", "jv_races.track_code")


def _s(name: str, group: str, current: tuple[str, ...], history: tuple[str, ...], description: str, kind: str = "numeric") -> FeatureSpecV2:
    return FeatureSpecV2(name, kind, group, current, history, description)


NEW_SPECS: tuple[FeatureSpecV2, ...] = (
    # A. ブリンカー
    _s("blinkers_now", "blinker", ("jv_runners.blinker",), (), "今回ブリンカー装着"),
    _s("blinkers_prev", "blinker", (), ("jv_runners.blinker", *_RES), "前走ブリンカー装着（前走なしは欠損）"),
    _s("first_time_blinkers", "blinker", ("jv_runners.blinker",), ("jv_runners.blinker", *_RES), "初ブリンカー（2017年以降の過去走で装着なし）"),
    _s("blinkers_removed", "blinker", ("jv_runners.blinker",), ("jv_runners.blinker", *_RES), "ブリンカーを外した（前走装着・今回なし）"),
    _s("blinkers_reapplied", "blinker", ("jv_runners.blinker",), ("jv_runners.blinker", *_RES), "再装着（前走なし・今回装着・過去に装着あり）"),
    # B. 乗り替わり
    _s("jockey_changed", "jockey_change", ("jv_runners.jockey_code",), ("jv_runners.jockey_code", *_RES), "前走から騎手が替わった（前走なしは欠損）"),
    _s("previous_jockey_strength", "jockey_change", (), ("jv_runners.jockey_code", *_RES),
       "前走騎手の経験ベイズ勝率（今回の予測日時点。v3 と同じ計算）"),
    _s("jockey_strength_delta", "jockey_change", ("jv_runners.jockey_code",), ("jv_runners.jockey_code", *_RES),
       "今回騎手 − 前走騎手の経験ベイズ勝率（正 = 騎手強化）"),
    _s("first_ride_by_current_jockey", "jockey_change", ("jv_runners.jockey_code", "jv_runners.horse_id"),
       ("jv_runners.jockey_code", *_RES), "今回の騎手がこの馬に初騎乗（過去走がある馬だけ。デビュー戦は欠損）"),
    _s("consecutive_rides_by_current_jockey", "jockey_change", ("jv_runners.jockey_code",), ("jv_runners.jockey_code", *_RES),
       "今回の騎手が直前まで連続で騎乗した回数（乗り替わりなら0）"),
    # C. 脚質（直近5走のコーナー通過位置と脚質判定）
    _s("early_position_ratio", "style", (), (*_CORNERS, *_RES), "序盤の位置比率（1角→2角→3角の最初にある値。0=先頭）直近5走平均"),
    _s("corner3_position_ratio", "style", (), (*_CORNERS, *_RES), "3角の位置比率 直近5走平均"),
    _s("corner4_position_ratio", "style", (), (*_CORNERS, *_RES), "4角の位置比率 直近5走平均"),
    _s("last3_corner_position_mean", "style", (), (*_CORNERS, *_RES), "4角の位置比率 直近3走平均"),
    _s("early_speed_style_score", "style", (), (*_CORNERS, *_RES), "先行力 = 1 − 序盤位置比率（直近5走）"),
    _s("style_escape_share", "style", (), (*_STYLE, *_RES), "直近5走の脚質判定のうち逃げの割合"),
    _s("style_front_share", "style", (), (*_STYLE, *_RES), "同 先行の割合"),
    _s("style_stalker_share", "style", (), (*_STYLE, *_RES), "同 差しの割合"),
    _s("style_closer_share", "style", (), (*_STYLE, *_RES), "同 追込の割合"),
    _s("horse_style_main", "style", (), (*_STYLE, *_RES), "直近5走で最も多い脚質（逃げ/先行/差し/追込）", "categorical"),
    _s("style_history_count", "style", (), (*_STYLE, *_RES), "脚質判定のある直近走の数（最大5）"),
    # D. コース脚質バイアス（競馬場×芝ダート×距離×内外回り）
    _s("course_escape_bias", "course_style", _COURSE, (*_COURSE, *_STYLE, *_RES), "このコースの逃げ馬の勝率 ÷ 逃げ全体の勝率（縮小推定）"),
    _s("course_front_bias", "course_style", _COURSE, (*_COURSE, *_STYLE, *_RES), "同 先行"),
    _s("course_stalker_bias", "course_style", _COURSE, (*_COURSE, *_STYLE, *_RES), "同 差し"),
    _s("course_closer_bias", "course_style", _COURSE, (*_COURSE, *_STYLE, *_RES), "同 追込"),
    _s("horse_style_course_fit", "course_style", _COURSE, (*_COURSE, *_STYLE, *_RES),
       "馬の脚質構成比 × log(コースの脚質バイアス) の和（正 = 有利な脚質）"),
    # E. 枠×コースバイアス（コース×頭数帯）
    _s("course_frame_win_bias", "course_frame", (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number"),
       (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number", *_RES), "この枠の勝ち数 ÷ 一様な期待勝数（縮小推定）"),
    _s("course_frame_top3_bias", "course_frame", (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number"),
       (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number", *_RES), "同 3着内"),
    _s("course_framegroup_win_bias", "course_frame", (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number"),
       (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number", *_RES), "内（1〜3枠）・中（4〜6枠）・外（7〜8枠）の勝ち数比"),
    _s("course_frame_bias_score", "course_frame", (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number"),
       (*_COURSE, "jv_races.registered_count", "jv_runners.frame_number", *_RES), "log(枠の勝ち数比)"),
    # F. 内回り・外回り
    _s("course_layout", "layout", ("jv_races.track_code",), (), "コース形態（内・単一/外回り/直線/ダートなど。トラックコードから）", "categorical"),
    _s("outer_course", "layout", ("jv_races.track_code",), (), "外回り"),
    _s("inner_course", "layout", ("jv_races.track_code",), (), "内回りまたは単一コース（芝）"),
    # G. 斤量増減
    _s("previous_carried_weight", "weight_change", (), ("jv_runners.carried_weight", *_RES), "前走の斤量"),
    _s("carried_weight_change", "weight_change", ("jv_runners.carried_weight",), ("jv_runners.carried_weight", *_RES), "今回 − 前走の斤量"),
    _s("carried_weight_change_abs", "weight_change", ("jv_runners.carried_weight",), ("jv_runners.carried_weight", *_RES), "斤量変化の絶対値"),
    _s("weight_increase_2kg", "weight_change", ("jv_runners.carried_weight",), ("jv_runners.carried_weight", *_RES), "2kg以上の斤量増"),
    _s("weight_decrease_2kg", "weight_change", ("jv_runners.carried_weight",), ("jv_runners.carried_weight", *_RES), "2kg以上の斤量減"),
)
FEATURE_SPECS_V4: tuple[FeatureSpecV2, ...] = (*FEATURE_SPECS_V3, *NEW_SPECS)
FEATURE_NAMES_V4: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V4)
NEW_GROUPS: tuple[str, ...] = ("blinker", "jockey_change", "style", "course_style", "course_frame", "layout", "weight_change")
FIXED_CATEGORIES_V4: dict[str, tuple[str, ...]] = {**FIXED_CATEGORIES_V3, "course_layout": LAYOUT_CATEGORIES,
                                                   "horse_style_main": STYLE_CATEGORIES}
SOURCE_COLUMNS_V4_EXTRA: tuple[str, ...] = ("blinker", "corner_1_raw", "corner_2_raw", "corner_3_raw", "corner_4_raw", "running_style")


def definition_sha256() -> str:
    payload = {
        **specs_payload(FEATURE_SET_VERSION, FEATURE_SPECS_V4), "base": v3_definition_sha256(),
        "style_window_starts": STYLE_WINDOW_STARTS, "style_prior_starts": STYLE_PRIOR_STARTS,
        "frame_prior": [FRAME_PRIOR_EXPECTED_WINS, FRAME_PRIOR_EXPECTED_TOP3], "field_bands": FIELD_BANDS,
        "frame_groups": FRAME_GROUPS, "layout_by_track": LAYOUT_BY_TRACK,
        "fixed_categories": {k: list(v) for k, v in FIXED_CATEGORIES_V4.items()},
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def spec_records() -> list[dict[str, object]]:
    return [asdict(s) for s in FEATURE_SPECS_V4]


# ---- 部品 --------------------------------------------------------------------------------------------------


def _num(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _previous(key: np.ndarray, day: np.ndarray, events: np.ndarray, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """同じキーの、day より前の直近のイベントの値（無ければ NaN / None）。"""
    frame = pd.DataFrame({"key": key[events], "day": day[events], **{k: v[events] for k, v in values.items()}})
    frame = frame.sort_values(["key", "day"], kind="stable").drop_duplicates(["key", "day"], keep="last")
    out = _cumulative_before(pd.DataFrame({"key": key, "day": day}), frame, ["key"], list(values))
    return {k: out[k].to_numpy() for k in values}


def layout_of(track_code: pd.Series) -> pd.Series:
    return _text(track_code).map(lambda c: LAYOUT_BY_TRACK.get(c.zfill(2) if c else c, MISSING_CATEGORY)).astype(object)


def course_key(src: pd.DataFrame) -> pd.Series:
    """競馬場×芝ダート×距離×コース形態（内回りと外回りは別のコース）。"""
    return pd.Series(_join(_text(src["place_code"]), _text(src["surface"]), _text(src["distance_m"]), layout_of(src["track_code"])),
                     index=src.index)


def field_band(registered: pd.Series) -> np.ndarray:
    n = _num(registered)
    labels = np.full(len(n), "", dtype=object)
    for lo, hi, label in FIELD_BANDS:
        labels[(n >= lo) & (n <= hi)] = label
    return labels


def corner_ratio(raw: pd.Series, starters: np.ndarray) -> np.ndarray:
    position = _num(raw)
    position = np.where(position >= 1, position, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(starters >= 2, (position - 1) / (starters - 1), np.nan)


def jockey_strength_asof(query: np.ndarray, day: np.ndarray, jockey: np.ndarray, events: np.ndarray, win: np.ndarray) -> np.ndarray:
    """任意の騎手（query）の、その日の前日までの経験ベイズ勝率（v3 の jockey_eb_win_rate_365d と同じ計算）。"""
    from keiba_ai.production_features import JOCKEY_WINDOW_DAYS

    known = ~pd.Series(query).fillna("").astype(str).isin(MISSING_JOCKEY_CODES).to_numpy()
    ones = np.ones(int(events.sum()))
    ev_j, ev_d, ev_w = jockey[events], day[events], win[events]
    career_q = _keyed_before(query, day, ev_j, ev_d, {"s": ones}, None)["s"]
    career_ev = _keyed_before(ev_j, ev_d, ev_j, ev_d, {"s": ones}, None)["s"]
    band_q = experience_band(career_q).astype(str).astype(object)
    band_ev = experience_band(career_ev).astype(str).astype(object)
    band_stats = _keyed_before(band_q, day, band_ev, ev_d, {"s": ones, "w": ev_w}, JOCKEY_WINDOW_DAYS)
    all_q = np.full(len(query), "all", dtype=object)
    overall = _keyed_before(all_q, day, np.full(len(ev_j), "all", dtype=object), ev_d, {"s": ones, "w": ev_w}, JOCKEY_WINDOW_DAYS)
    with np.errstate(divide="ignore", invalid="ignore"):
        prior = np.where(band_stats["s"] > 0, band_stats["w"] / band_stats["s"],
                         np.where(overall["s"] > 0, overall["w"] / overall["s"], np.nan))
    recent = _keyed_before(query, day, ev_j, ev_d, {"s": ones, "w": ev_w}, JOCKEY_WINDOW_DAYS)
    return np.where(known, eb_rate(recent["w"], recent["s"], prior, EB_PRIOR_STARTS["win"]), np.nan)


# ---- 作成 --------------------------------------------------------------------------------------------------


def build_features_v4(source: pd.DataFrame, *, v3: pd.DataFrame | None = None) -> pd.DataFrame:
    """1行=1頭の材料 → キー列＋ jv-features-v4（行の順番・index は入力と同じ）。"""
    validate_feature_specs_v2(FEATURE_SPECS_V4)
    missing = [c for c in SOURCE_COLUMNS_V4_EXTRA if c not in source]
    if missing:
        raise KeibaAIError(f"jv-features-v4 の作成に必要な列がありません: {', '.join(missing)}")
    base = (v3 if v3 is not None else build_features_v3(source)).reset_index(drop=True)
    src = source.reset_index(drop=True)
    n = len(src)
    day = _day_numbers(src["race_date"])
    status = row_status(src)
    started = status.started.to_numpy()
    win = status.win.to_numpy().astype(float)
    position = _num(src["finish_position"])
    top3 = (status.valid_finish.to_numpy() & (position <= 3)).astype(float)
    horse = _text(src["horse_id"]).to_numpy(dtype=object)
    race = _text(src["race_id"])
    starters = status.started.groupby(race).transform("sum").to_numpy(dtype=float)
    out: dict[str, np.ndarray] = {}

    # A. ブリンカー
    blink = (_text(src["blinker"]) == "1").to_numpy().astype(float)
    prev = _previous(horse, day, started, {"blinker": blink, "jockey": _text(src["jockey_code"]).to_numpy(dtype=object),
                                           "weight": _num(src["carried_weight"])})
    ever = _keyed_before(horse, day, horse[started], day[started], {"b": blink[started], "s": np.ones(int(started.sum()))}, None)
    prev_blink = pd.to_numeric(pd.Series(prev["blinker"]), errors="coerce").to_numpy(dtype=float)
    has_prev = ever["s"] > 0
    out["blinkers_now"] = blink
    out["blinkers_prev"] = np.where(has_prev, prev_blink, np.nan)
    out["first_time_blinkers"] = ((blink == 1) & (ever["b"] == 0)).astype(float)
    out["blinkers_removed"] = np.where(has_prev, ((blink == 0) & (prev_blink == 1)).astype(float), np.nan)
    out["blinkers_reapplied"] = np.where(has_prev, ((blink == 1) & (prev_blink == 0) & (ever["b"] > 0)).astype(float), np.nan)

    # B. 乗り替わり（前走騎手は馬の直前の出走から。騎手能力は今回の予測日時点の経験ベイズ勝率で比べる）
    jockey = _text(src["jockey_code"]).to_numpy(dtype=object)
    known_jockey = ~pd.Series(jockey).isin(MISSING_JOCKEY_CODES).to_numpy()
    jockey_events = started & known_jockey
    prev_jockey = pd.Series(prev["jockey"]).fillna("").astype(str).to_numpy(dtype=object)
    prev_known = has_prev & ~pd.Series(prev_jockey).isin(MISSING_JOCKEY_CODES).to_numpy()
    out["jockey_changed"] = np.where(prev_known & known_jockey, (prev_jockey != jockey).astype(float), np.nan)
    previous_strength = jockey_strength_asof(prev_jockey, day, jockey, jockey_events, win)
    out["previous_jockey_strength"] = np.where(prev_known, previous_strength, np.nan)
    current_strength = base["jockey_eb_win_rate_365d"].to_numpy(dtype=float)
    out["jockey_strength_delta"] = current_strength - out["previous_jockey_strength"]
    out["first_ride_by_current_jockey"] = np.where(has_prev & known_jockey, (base["jockey_horse_starts"].to_numpy() == 0).astype(float), np.nan)
    ev = pd.DataFrame({"horse": horse[started], "day": day[started], "jockey": jockey[started]}).sort_values(["horse", "day"], kind="stable")
    same = (ev["jockey"] == ev.groupby("horse")["jockey"].shift()).to_numpy()
    streak = np.zeros(len(ev))
    run = 0
    last_horse = None
    for i, (h, s) in enumerate(zip(ev["horse"].to_numpy(), same, strict=True)):
        run = run + 1 if (h == last_horse and s) else 1
        streak[i] = run
        last_horse = h
    ev["streak"] = streak
    ev = ev.drop_duplicates(["horse", "day"], keep="last")
    last = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), ev, ["horse"], ["jockey", "streak"])
    out["consecutive_rides_by_current_jockey"] = np.where(
        has_prev & known_jockey, np.where(last["jockey"].fillna("").to_numpy() == jockey, last["streak"].fillna(0).to_numpy(float), 0.0), np.nan)

    # C. 脚質（直近5走）
    ratios = {f"c{i}": corner_ratio(src[f"corner_{i}_raw"], starters) for i in range(1, 5)}
    early = np.where(~np.isnan(ratios["c1"]), ratios["c1"], np.where(~np.isnan(ratios["c2"]), ratios["c2"], ratios["c3"]))
    style_code = _text(src["running_style"]).to_numpy(dtype=object)
    style_known = np.isin(style_code, list(STYLE_CODES))
    per_start = pd.DataFrame({"horse": horse, "day": day, "early": early, "c3": ratios["c3"], "c4": ratios["c4"],
                              **{f"s_{k}": np.where(style_known, (style_code == code).astype(float), np.nan)
                                 for k, code in zip(STYLE_KEYS, STYLE_CODES, strict=True)}})[started]
    per_start = per_start.sort_values(["horse", "day"], kind="stable")
    per_start = per_start.reset_index(drop=True)
    per_start["known"] = per_start["s_escape"].notna().astype(float)
    columns = ["early", "c3", "c4", *(f"s_{k}" for k in STYLE_KEYS)]
    grouped = per_start.groupby("horse", sort=False)
    rolled = pd.DataFrame({"horse": per_start["horse"], "day": per_start["day"]})
    means = grouped[columns].rolling(STYLE_WINDOW_STARTS, min_periods=1).mean().reset_index(level=0, drop=True)
    rolled[columns] = means.sort_index()[columns]
    rolled["c4_last3"] = grouped["c4"].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
    rolled["style_n"] = grouped["known"].rolling(STYLE_WINDOW_STARTS, min_periods=1).sum().reset_index(level=0, drop=True).sort_index()
    rolled = rolled.drop_duplicates(["horse", "day"], keep="last")
    value_cols = ["early", "c3", "c4", "c4_last3", "style_n", *(f"s_{k}" for k in STYLE_KEYS)]
    style = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), rolled, ["horse"], value_cols)
    out["early_position_ratio"] = style["early"].to_numpy(float)
    out["corner3_position_ratio"] = style["c3"].to_numpy(float)
    out["corner4_position_ratio"] = style["c4"].to_numpy(float)
    out["last3_corner_position_mean"] = style["c4_last3"].to_numpy(float)
    out["early_speed_style_score"] = 1.0 - out["early_position_ratio"]
    shares = np.column_stack([style[f"s_{k}"].to_numpy(float) for k in STYLE_KEYS])
    for i, k in enumerate(STYLE_KEYS):
        out[f"style_{k}_share"] = shares[:, i]
    out["style_history_count"] = style["style_n"].fillna(0).to_numpy(float)
    labels = np.array(list(STYLE_CODES.values()), dtype=object)
    has_style = ~np.isnan(shares).all(axis=1)
    main = np.full(n, MISSING_CATEGORY, dtype=object)
    main[has_style] = labels[np.nanargmax(np.where(np.isnan(shares[has_style]), -1, shares[has_style]), axis=1)]
    out["horse_style_main"] = main

    # D. コース脚質バイアス（コース×脚質の勝率を、脚質全体の勝率へ縮小した比）
    course = course_key(src).to_numpy(dtype=object)
    style_events = started & style_known
    log_bias = np.zeros((n, len(STYLE_KEYS)))
    for i, (k, code) in enumerate(zip(STYLE_KEYS, STYLE_CODES, strict=True)):
        mask = style_events & (style_code == code)
        ones = np.ones(int(mask.sum()))
        at_course = _keyed_before(course, day, course[mask], day[mask], {"s": ones, "w": win[mask]}, None)
        all_key = np.full(n, "all", dtype=object)
        overall = _keyed_before(all_key, day, all_key[mask], day[mask], {"s": ones, "w": win[mask]}, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            base_rate = np.where(overall["s"] > 0, overall["w"] / overall["s"], np.nan)
            shrunk = (at_course["w"] + STYLE_PRIOR_STARTS * base_rate) / (at_course["s"] + STYLE_PRIOR_STARTS)
            bias = shrunk / base_rate
        out[f"course_{k}_bias"] = bias
        log_bias[:, i] = np.log(bias)
    out["horse_style_course_fit"] = np.where(has_style, np.nansum(np.nan_to_num(shares) * log_bias, axis=1), np.nan)

    # E. 枠×コースバイアス（コース×頭数帯。一様な期待値 1/頭数 に対する比を縮小）
    band = field_band(src["registered_count"])
    frame = _num(src["frame_number"])
    field = _num(src["registered_count"])
    valid_frame = (frame >= 1) & (frame <= 8) & (field >= 2)
    frame_text = np.where(valid_frame, np.nan_to_num(frame).astype(int).astype(str), "")
    group_text = np.array([FRAME_GROUPS.get(int(f), "") if v else "" for f, v in zip(np.nan_to_num(frame), valid_frame, strict=True)],
                          dtype=object)
    expected_win = np.where(field >= 2, 1.0 / np.maximum(starters, 2), np.nan)
    expected_top3 = np.where(field >= 2, np.minimum(3, starters) / np.maximum(starters, 2), np.nan)
    frame_events = started & valid_frame
    course_band = _join(pd.Series(course), pd.Series(band))
    for name, part, prior, success, expected in (
        ("course_frame_win_bias", frame_text, FRAME_PRIOR_EXPECTED_WINS, win, expected_win),
        ("course_frame_top3_bias", frame_text, FRAME_PRIOR_EXPECTED_TOP3, top3, expected_top3),
        ("course_framegroup_win_bias", group_text, FRAME_PRIOR_EXPECTED_WINS, win, expected_win),
    ):
        keys = _join(pd.Series(course_band), pd.Series(part))
        counts = _keyed_before(keys, day, keys[frame_events], day[frame_events],
                               {"w": success[frame_events], "e": np.nan_to_num(expected[frame_events])}, None)
        out[name] = np.where(valid_frame, (counts["w"] + prior) / (counts["e"] + prior), np.nan)
    out["course_frame_bias_score"] = np.log(out["course_frame_win_bias"])

    # F. 内回り・外回り
    layout = layout_of(src["track_code"]).to_numpy(dtype=object)
    out["course_layout"] = layout
    out["outer_course"] = np.isin(layout, ["外回り", "外2周", "外→内"]).astype(float)
    out["inner_course"] = np.isin(layout, ["内・単一", "内2周", "内→外"]).astype(float)

    # G. 斤量増減
    weight = _num(src["carried_weight"])
    prev_weight = pd.to_numeric(pd.Series(prev["weight"]), errors="coerce").to_numpy(dtype=float)
    out["previous_carried_weight"] = np.where(has_prev, prev_weight, np.nan)
    change = weight - out["previous_carried_weight"]
    out["carried_weight_change"] = change
    out["carried_weight_change_abs"] = np.abs(change)
    out["weight_increase_2kg"] = np.where(np.isnan(change), np.nan, (change >= 2).astype(float))
    out["weight_decrease_2kg"] = np.where(np.isnan(change), np.nan, (change <= -2).astype(float))

    extra = pd.DataFrame({s.name: out[s.name] for s in NEW_SPECS})
    for s in NEW_SPECS:
        extra[s.name] = extra[s.name].astype(object) if s.kind == "categorical" else extra[s.name].astype(float)
    result = pd.concat([base, extra], axis=1)
    keys = ["race_id", "race_date", "horse_id", "horse_number"]
    result = result.loc[:, [*keys, *FEATURE_NAMES_V4]]
    result.index = source.index
    return result


# ---- 採用版 jv-features-v4s（2024年の検証で、v3 に足してレース LogLoss が下がり Brier が悪化しなかったグループだけ） ----------
SELECTED_FEATURE_SET_VERSION = "jv-features-v4s"
SELECTED_GROUPS: tuple[str, ...] = ("blinker", "style", "course_style", "weight_change")
FEATURE_SPECS_V4S: tuple[FeatureSpecV2, ...] = (*FEATURE_SPECS_V3, *(s for s in NEW_SPECS if s.group in SELECTED_GROUPS))
FEATURE_NAMES_V4S: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V4S)


def selected_definition_sha256() -> str:
    payload = {"base": definition_sha256(), "selected_groups": list(SELECTED_GROUPS), "features": list(FEATURE_NAMES_V4S)}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
