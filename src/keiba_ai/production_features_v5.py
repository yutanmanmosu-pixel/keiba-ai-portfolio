"""jv-features-v5（候補）: jv-features-v4（7グループ全部）に、タイム指数・ペース・上がり＋位置取り・クラス昇降・前走レベル・
馬体重・調教師・ローテーションを加えた特徴量。v3・v4 は変更しない。

判明時点（未来情報の防止）:
- 走破タイム・上がり3F・コーナー通過順・着順はレース後の値で、前日までの過去走の集計にだけ使う（予測の出馬表では空にする）。
- タイム指数の標準タイムは「その過去走の日より前」のレースだけで作る（その日のレース自身は含めない）。当日の馬場差は、その過去走と同じ日・
  同じ競馬場・同じ芝ダートの他レースから作る（予測対象日より前の日なので予測時点で確定済み）。
- ペースは、出走馬それぞれの前日までの脚質（v4 の脚質特徴量）を当該レースで集計するだけ（当該レースの結果は使わない）。
- 前走レベルは、前走の出走馬がその前走の時点までに持っていたタイム指数の平均（その後の成績は使わない）。
- 馬体重（jv_runners.body_weight_raw。判明時点は当日 race_day）は、出馬表に入っているときだけ使う。運用では予測時刻までに
  取得した出馬表（0B15）の値だけで、未発表なら欠損（後から補完しない）。過去データでは確定済みの発表値。
- 調教師の率は経験ベイズ的に縮小する（調教師全体の365日平均へ、事前の出走数 TRAINER_PRIOR_STARTS）。調教師IDそのものは入力にしない。

グループ（アブレーション用）: speed / pace / closing / class / race_level / body_weight / trainer / rotation
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError, LeakageError
from keiba_ai.history_schema import column_timing
from keiba_ai.production_features import JOCKEY_WINDOW_DAYS, MISSING_CATEGORY, _cumulative_before, _day_numbers, _text, row_status
from keiba_ai.production_features_v2 import (
    FeatureSpecV2,
    _join,
    _keyed_before,
    distance_band,
    resolve_track_condition_codes,
    specs_payload,
    validate_feature_specs_v2,
)
from keiba_ai.production_features_v4 import (
    FEATURE_SPECS_V4,
    FIXED_CATEGORIES_V4,
    _num,
    _previous,
    build_features_v4,
    corner_ratio,
    course_key,
)
from keiba_ai.production_features_v4 import definition_sha256 as v4_definition_sha256

FEATURE_SET_VERSION = "jv-features-v5"
SPEED_MIN_SAMPLES = 20  # 標準タイムを作るのに必要な過去の完走数
TRAINER_PRIOR_STARTS = 50.0
LAYOFF_DAYS = 90
REFUND_CARD_CODES = frozenset({"1", "2", "3"})
# クラスの順序（コード表2007 競走条件・2003 グレード）
CLASS_BY_CONDITION: dict[str, float] = {"701": 1, "702": 1, "703": 1, "005": 2, "010": 3, "016": 4, "999": 5}
CLASS_BY_GRADE: dict[str, float] = {"L": 5.5, "C": 6, "D": 6, "B": 7, "A": 8}
BODY_WEIGHT_SOURCES = ("jv_runners.body_weight_raw", "jv_runners.weight_change_sign", "jv_runners.weight_change_raw")

_RES = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")
_TIME = ("jv_runner_results.run_time_raw", "jv_races.distance_m", "jv_races.place_code", "jv_races.surface", "jv_races.track_code",
         "jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code", *_RES)
_CORNERS = tuple(f"jv_runner_results.corner_{i}_raw" for i in range(1, 5))
_STYLE = ("jv_runner_results.running_style", *_CORNERS, *_RES)
_TRAINER = ("jv_runners.trainer_code",)


def _s(name: str, group: str, current: tuple[str, ...], history: tuple[str, ...], description: str, kind: str = "numeric") -> FeatureSpecV2:
    return FeatureSpecV2(name, kind, group, current, history, description)


NEW_SPECS_V5: tuple[FeatureSpecV2, ...] = (
    # B. タイム指数（0.1秒/100m 単位で標準より速いほど大きい。当日の馬場差を除く）
    _s("prev_speed_index", "speed", (), _TIME, "前走のタイム指数"),
    _s("last3_speed_index_mean", "speed", (), _TIME, "直近3走のタイム指数の平均"),
    _s("last5_speed_index_mean", "speed", (), _TIME, "直近5走のタイム指数の平均"),
    _s("speed_index_best_5", "speed", (), _TIME, "直近5走の最高タイム指数"),
    _s("speed_index_trend", "speed", (), _TIME, "前走 − 直近5走平均（上昇中なら正）"),
    _s("same_course_speed_index", "speed", ("jv_races.place_code", "jv_races.surface", "jv_races.distance_m", "jv_races.track_code"), _TIME,
       "同じコースでのタイム指数の平均（2017年以降）"),
    _s("same_distance_speed_index", "speed", ("jv_races.surface", "jv_races.distance_m"), _TIME, "同じ芝ダート・距離帯でのタイム指数の平均"),
    # C. ペース（出走馬の前日までの脚質を当該レースで集計）
    _s("num_escape_candidates", "pace", ("jv_runners.horse_id",), _STYLE, "逃げ候補の数（直近5走の逃げ割合0.4以上）"),
    _s("num_front_runners", "pace", ("jv_runners.horse_id",), _STYLE, "逃げ・先行候補の数（逃げ＋先行の割合0.5以上）"),
    _s("num_stalkers", "pace", ("jv_runners.horse_id",), _STYLE, "差し候補の数"),
    _s("num_closers", "pace", ("jv_runners.horse_id",), _STYLE, "追込候補の数"),
    _s("front_runner_ratio", "pace", ("jv_runners.horse_id", "jv_races.registered_count"), _STYLE, "逃げ・先行候補の割合"),
    _s("expected_pace_score", "pace", ("jv_runners.horse_id",), _STYLE, "先行力の上位3頭の平均（高いほど前が速い）"),
    _s("pace_pressure", "pace", ("jv_runners.horse_id",), _STYLE, "逃げ割合の合計 ＋ 先行割合の合計×0.5"),
    _s("horse_pace_fit", "pace", ("jv_runners.horse_id",), _STYLE, "（差し＋追込の割合 − 逃げ＋先行の割合）× ペース圧"),
    _s("expected_position_advantage", "pace", ("jv_runners.horse_id",), _STYLE, "自分の先行力 − 他の出走馬の先行力の平均"),
    _s("pace_style_interaction", "pace", ("jv_runners.horse_id",), _STYLE, "自分の先行力 × ペース圧"),
    _s("early_speed_rank_in_race", "pace", ("jv_runners.horse_id",), _STYLE, "先行力のレース内順位（割合。1=最も前）"),
    # D. 上がり＋位置取り（直近5走）
    _s("position_gain_mean_5", "closing", (), (*_STYLE,), "4角位置比率 − 着順比率 の直近5走平均（後ろから上げるほど正）"),
    _s("position_gain_best_5", "closing", (), (*_STYLE,), "同 直近5走の最大"),
    _s("last3f_vs_position_mean_5", "closing", (), (*_STYLE, "jv_runner_results.last_3f_raw"), "4角位置比率 − 上がり順位比率 の直近5走平均"),
    _s("strong_closer_count_5", "closing", (), (*_STYLE,), "直近5走で4角後方（比率0.5以上）から上位（着順比率0.25以下）に来た回数"),
    _s("front_hold_count_5", "closing", (), (*_STYLE,), "直近5走で4角前方（比率0.25以下）から上位に残った回数"),
    # E. クラス昇降
    _s("current_race_class", "class", ("jv_races.condition_code_youngest", "jv_races.grade_code"), (), "今回のクラス順位（未勝利1〜G1 8）"),
    _s("previous_race_class", "class", (), ("jv_races.condition_code_youngest", "jv_races.grade_code", *_RES), "前走のクラス順位"),
    _s("class_change", "class", ("jv_races.condition_code_youngest", "jv_races.grade_code"),
       ("jv_races.condition_code_youngest", "jv_races.grade_code", *_RES), "今回 − 前走のクラス順位"),
    _s("class_up_flag", "class", ("jv_races.condition_code_youngest", "jv_races.grade_code"),
       ("jv_races.condition_code_youngest", "jv_races.grade_code", *_RES), "昇級"),
    _s("class_down_flag", "class", ("jv_races.condition_code_youngest", "jv_races.grade_code"),
       ("jv_races.condition_code_youngest", "jv_races.grade_code", *_RES), "降級"),
    _s("same_class_flag", "class", ("jv_races.condition_code_youngest", "jv_races.grade_code"),
       ("jv_races.condition_code_youngest", "jv_races.grade_code", *_RES), "同じクラス"),
    # F. 前走レベル・今回のメンバー強度
    _s("previous_race_strength", "race_level", (), _TIME, "前走の出走馬の、その前走時点での直近5走タイム指数の平均"),
    _s("previous_race_mean_speed", "race_level", (), _TIME, "前走レース全体の走破タイム指数の平均"),
    _s("field_strength_mean", "race_level", ("jv_runners.horse_id",), _TIME, "今回の出走馬の直近5走タイム指数の平均"),
    _s("horse_vs_field_speed", "race_level", ("jv_runners.horse_id",), _TIME, "自分の直近5走タイム指数 − 今回のメンバー平均"),
    # G. 馬体重（出馬表に入っている発表値だけ。未発表は欠損）
    _s("body_weight", "body_weight", BODY_WEIGHT_SOURCES[:1], (), "馬体重（kg）"),
    _s("body_weight_change", "body_weight", BODY_WEIGHT_SOURCES, (), "前走からの増減（kg。発表値）"),
    _s("body_weight_change_abs", "body_weight", BODY_WEIGHT_SOURCES, (), "増減の絶対値"),
    _s("body_weight_vs_career_mean", "body_weight", BODY_WEIGHT_SOURCES[:1], ("jv_runners.body_weight_raw", *_RES), "今回 − 過去の平均体重"),
    _s("body_weight_zscore", "body_weight", BODY_WEIGHT_SOURCES[:1], ("jv_runners.body_weight_raw", *_RES), "過去の体重に対する標準化"),
    _s("carried_weight_body_weight_ratio", "body_weight", ("jv_runners.carried_weight", *BODY_WEIGHT_SOURCES[:1]), (), "斤量 ÷ 馬体重"),
    # H. 調教師（経験ベイズ縮小。IDそのものは入れない）
    _s("trainer_starts_365d", "trainer", _TRAINER, (*_TRAINER, *_RES), "調教師の過去365日の出走数"),
    _s("trainer_win_rate_365d", "trainer", _TRAINER, (*_TRAINER, *_RES), "調教師の過去365日勝率（全体平均へ縮小）"),
    _s("trainer_top3_rate_365d", "trainer", _TRAINER, (*_TRAINER, *_RES), "調教師の過去365日複勝率（全体平均へ縮小）"),
    _s("trainer_recent_30d_win_rate", "trainer", _TRAINER, (*_TRAINER, *_RES), "過去30日勝率（調教師の365日勝率へ縮小）"),
    _s("trainer_recent_90d_win_rate", "trainer", _TRAINER, (*_TRAINER, *_RES), "過去90日勝率（同上）"),
    _s("trainer_course_win_rate", "trainer", (*_TRAINER, "jv_races.place_code"), (*_TRAINER, *_RES), "調教師×競馬場の365日勝率（縮小）"),
    _s("trainer_surface_win_rate", "trainer", (*_TRAINER, "jv_races.surface"), (*_TRAINER, *_RES), "調教師×芝ダートの365日勝率（縮小）"),
    _s("trainer_distance_win_rate", "trainer", (*_TRAINER, "jv_races.distance_m"), (*_TRAINER, *_RES), "調教師×距離帯の365日勝率（縮小）"),
    _s("trainer_layoff_win_rate", "trainer", _TRAINER, (*_TRAINER, *_RES, "jv_races.race_date"), "休み明け（中90日以上）での勝率（縮小）"),
    # I. ローテーション
    _s("short_rest_flag", "rotation", (), ("jv_races.race_date", *_RES), "中2週以内（14日以内）"),
    _s("standard_rest_flag", "rotation", (), ("jv_races.race_date", *_RES), "15〜56日"),
    _s("long_layoff_flag", "rotation", (), ("jv_races.race_date", *_RES), "中90日以上（休み明け初戦）"),
    _s("starts_after_layoff", "rotation", (), ("jv_races.race_date", *_RES), "休み明けから何戦目か（休み明け初戦=1。休養なしの馬は欠損）"),
)
FEATURE_SPECS_V5: tuple[FeatureSpecV2, ...] = (*FEATURE_SPECS_V4, *NEW_SPECS_V5)
FEATURE_NAMES_V5: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V5)
NEW_GROUPS_V5: tuple[str, ...] = ("speed", "pace", "closing", "class", "race_level", "body_weight", "trainer", "rotation")
FIXED_CATEGORIES_V5: dict[str, tuple[str, ...]] = dict(FIXED_CATEGORIES_V4)
SOURCE_COLUMNS_V5_EXTRA: tuple[str, ...] = ("run_time_raw", "body_weight_raw", "weight_change_sign", "weight_change_raw")


def validate_v5() -> None:
    """馬体重（race_day）以外は v2 と同じ検査。馬体重は出馬表の発表値だけ（予測時刻までに取得した値。未発表は欠損）。"""
    validate_feature_specs_v2(tuple(s for s in FEATURE_SPECS_V5 if s.group != "body_weight"))
    for spec in (s for s in FEATURE_SPECS_V5 if s.group == "body_weight"):
        for source in spec.current_sources:
            table, column = source.split(".")
            timing = column_timing(table, column)
            if source not in (*BODY_WEIGHT_SOURCES, "jv_runners.carried_weight") or timing not in ("race_day", "pre_race"):
                raise LeakageError(f"馬体重の特徴量「{spec.name}」が許可されていない列「{source}」（{timing}）を使っています。")


def definition_sha256() -> str:
    payload = {**specs_payload(FEATURE_SET_VERSION, FEATURE_SPECS_V5), "base": v4_definition_sha256(),
               "speed_min_samples": SPEED_MIN_SAMPLES, "trainer_prior": TRAINER_PRIOR_STARTS, "layoff_days": LAYOFF_DAYS,
               "class_by_condition": CLASS_BY_CONDITION, "class_by_grade": CLASS_BY_GRADE,
               "fixed_categories": {k: list(v) for k, v in FIXED_CATEGORIES_V5.items()}}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


# ---- 部品 --------------------------------------------------------------------------------------------------


def run_time_seconds(raw: pd.Series) -> np.ndarray:
    """走破タイム原値 'MSST'（例 '1397' = 1分39秒7）→ 秒。0・空は NaN。"""
    text = _text(raw)
    ok = text.str.fullmatch(r"\d{4}") & (text != "0000")
    minutes = pd.to_numeric(text.str[:1].where(ok), errors="coerce")
    tenths = pd.to_numeric(text.str[1:].where(ok), errors="coerce")
    return (minutes * 60 + tenths / 10).to_numpy(dtype=float)


def race_class(condition: pd.Series, grade: pd.Series) -> np.ndarray:
    base = _text(condition).map(CLASS_BY_CONDITION).astype(float)
    graded = _text(grade).map(CLASS_BY_GRADE).astype(float)
    return np.where(~np.isnan(graded.to_numpy()), np.fmax(graded.to_numpy(), base.to_numpy()), base.to_numpy())


def _rolling(frame: pd.DataFrame, columns: list[str], window: int, how: str) -> pd.DataFrame:
    grouped = frame.groupby("horse", sort=False)[columns].rolling(window, min_periods=1)
    result = getattr(grouped, how)().reset_index(level=0, drop=True).sort_index()
    return result[columns]


def _shrunk(successes: np.ndarray, starts: np.ndarray, prior: np.ndarray, k: float = TRAINER_PRIOR_STARTS) -> np.ndarray:
    return (successes + k * prior) / (starts + k)


# ---- 作成 --------------------------------------------------------------------------------------------------


def build_features_v5(source: pd.DataFrame, *, v4: pd.DataFrame | None = None) -> pd.DataFrame:
    validate_v5()
    missing = [c for c in SOURCE_COLUMNS_V5_EXTRA if c not in source]
    if missing:
        raise KeibaAIError(f"jv-features-v5 の作成に必要な列がありません: {', '.join(missing)}")
    base = (v4 if v4 is not None else build_features_v4(source)).reset_index(drop=True)
    src = source.reset_index(drop=True)
    n = len(src)
    day = _day_numbers(src["race_date"])
    status = row_status(src)
    started = status.started.to_numpy()
    valid = status.valid_finish.to_numpy()
    win = status.win.to_numpy().astype(float)
    position = _num(src["finish_position"])
    top3 = (valid & (position <= 3)).astype(float)
    horse = _text(src["horse_id"]).to_numpy(dtype=object)
    race = _text(src["race_id"])
    starters = status.started.groupby(race).transform("sum").to_numpy(dtype=float)
    finish_ratio = np.where(valid & (starters >= 2), (position - 1) / np.maximum(starters - 1, 1), np.nan)
    out: dict[str, np.ndarray] = {}

    # ---- B. タイム指数（過去走ごと） ----
    distance = _num(src["distance_m"])
    per100 = run_time_seconds(src["run_time_raw"]) / distance * 100
    track = resolve_track_condition_codes(src["surface"], src["turf_condition_code"], src["dirt_condition_code"])
    heavy = np.where(track.isin(["2", "3", "4"]).to_numpy(), "道悪", np.where((track == "1").to_numpy(), "良", "不明"))
    ckey = _join(course_key(src), pd.Series(heavy))
    timed = valid & ~np.isnan(per100)
    ones = np.ones(int(timed.sum()))
    std = _keyed_before(ckey, day, ckey[timed], day[timed], {"n": ones, "t": per100[timed]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        standard = np.where(std["n"] >= SPEED_MIN_SAMPLES, std["t"] / std["n"], np.nan)
    residual = np.where(timed, per100 - standard, np.nan)
    day_key = _join(pd.Series(src["race_date"]), _text(src["place_code"]), _text(src["surface"]))
    day_variant = pd.Series(residual).groupby(day_key).transform("mean").to_numpy()
    speed = -(residual - day_variant) * 10  # 0.1秒/100m。速いほど大きい
    per_start = pd.DataFrame({"horse": horse, "day": day, "speed": speed})[started].sort_values(["horse", "day"], kind="stable")
    per_start = per_start.reset_index(drop=True)
    roll = pd.DataFrame({"horse": per_start["horse"], "day": per_start["day"], "prev": per_start["speed"]})
    roll["m3"] = _rolling(per_start, ["speed"], 3, "mean")["speed"].to_numpy()
    roll["m5"] = _rolling(per_start, ["speed"], 5, "mean")["speed"].to_numpy()
    roll["b5"] = _rolling(per_start, ["speed"], 5, "max")["speed"].to_numpy()
    roll = roll.drop_duplicates(["horse", "day"], keep="last")
    last = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), roll, ["horse"], ["prev", "m3", "m5", "b5"])
    out["prev_speed_index"] = last["prev"].to_numpy(float)
    out["last3_speed_index_mean"] = last["m3"].to_numpy(float)
    out["last5_speed_index_mean"] = last["m5"].to_numpy(float)
    out["speed_index_best_5"] = last["b5"].to_numpy(float)
    out["speed_index_trend"] = out["prev_speed_index"] - out["last5_speed_index_mean"]
    speed_known = started & ~np.isnan(speed)
    for name, key in (("same_course_speed_index", _join(pd.Series(horse), course_key(src))),
                      ("same_distance_speed_index", _join(pd.Series(horse), _text(src["surface"]), distance_band(src["distance_m"])))):
        sums = _keyed_before(key, day, key[speed_known], day[speed_known],
                             {"n": np.ones(int(speed_known.sum())), "t": speed[speed_known]}, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.where(sums["n"] > 0, sums["t"] / sums["n"], np.nan)

    # ---- C. ペース（v4 の脚質＝前日までの値を当該レースで集計。取消・除外の馬は数えない） ----
    card_code = _text(src["card_abnormal_code"])
    running = ~card_code.isin(REFUND_CARD_CODES).to_numpy()
    esc, front = base["style_escape_share"].to_numpy(float), base["style_front_share"].to_numpy(float)
    stalker, closer = base["style_stalker_share"].to_numpy(float), base["style_closer_share"].to_numpy(float)
    early = base["early_speed_style_score"].to_numpy(float)
    frame = pd.DataFrame({"race": race.to_numpy(), "run": running,
                          "esc": np.where(running, (esc >= 0.4).astype(float), 0.0),
                          "front": np.where(running, ((np.nan_to_num(esc) + np.nan_to_num(front)) >= 0.5).astype(float), 0.0),
                          "stalker": np.where(running, (stalker >= 0.5).astype(float), 0.0),
                          "closer": np.where(running, (closer >= 0.5).astype(float), 0.0),
                          "pressure": np.where(running, np.nan_to_num(esc) + 0.5 * np.nan_to_num(front), 0.0),
                          "early": np.where(running, early, np.nan)})
    grouped = frame.groupby("race", sort=False)
    field = grouped["run"].transform("sum").to_numpy(float)
    out["num_escape_candidates"] = grouped["esc"].transform("sum").to_numpy(float)
    out["num_front_runners"] = grouped["front"].transform("sum").to_numpy(float)
    out["num_stalkers"] = grouped["stalker"].transform("sum").to_numpy(float)
    out["num_closers"] = grouped["closer"].transform("sum").to_numpy(float)
    out["front_runner_ratio"] = np.where(field > 0, out["num_front_runners"] / np.maximum(field, 1), np.nan)
    out["expected_pace_score"] = grouped["early"].transform(lambda s: s.nlargest(3).mean()).to_numpy(float)
    pressure = grouped["pressure"].transform("sum").to_numpy(float)
    out["pace_pressure"] = pressure
    late = np.nan_to_num(stalker) + np.nan_to_num(closer) - np.nan_to_num(esc) - np.nan_to_num(front)
    out["horse_pace_fit"] = np.where(np.isnan(esc), np.nan, late * pressure)
    early_sum = grouped["early"].transform("sum").to_numpy(float)
    early_cnt = grouped["early"].transform("count").to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        others = np.where(early_cnt > 1, (early_sum - np.nan_to_num(early)) / (early_cnt - 1), np.nan)
    out["expected_position_advantage"] = early - others
    out["pace_style_interaction"] = early * pressure
    out["early_speed_rank_in_race"] = grouped["early"].rank(ascending=False, pct=True).to_numpy(float)

    # ---- D. 上がり＋位置取り（過去走ごと → 直近5走） ----
    c4 = corner_ratio(src["corner_4_raw"], starters)
    l3f = pd.to_numeric(_text(src["last_3f_raw"]), errors="coerce").where(lambda v: v > 0)
    l3f_rank = l3f.where(valid).groupby(race).rank(method="average")
    l3f_ratio = ((l3f_rank - 1) / (pd.Series(starters) - 1).where(lambda v: v >= 1)).to_numpy(float)
    gain = c4 - finish_ratio
    closing = pd.DataFrame({"horse": horse, "day": day, "gain": gain, "lvp": c4 - l3f_ratio,
                            "strong": np.where(np.isnan(gain), np.nan, ((c4 >= 0.5) & (finish_ratio <= 0.25)).astype(float)),
                            "hold": np.where(np.isnan(gain), np.nan, ((c4 <= 0.25) & (finish_ratio <= 0.25)).astype(float))})[started]
    closing = closing.sort_values(["horse", "day"], kind="stable").reset_index(drop=True)
    rolled = pd.DataFrame({"horse": closing["horse"], "day": closing["day"]})
    means = _rolling(closing, ["gain", "lvp"], 5, "mean")
    rolled["gain_m"], rolled["lvp_m"] = means["gain"].to_numpy(), means["lvp"].to_numpy()
    rolled["gain_b"] = _rolling(closing, ["gain"], 5, "max")["gain"].to_numpy()
    sums = _rolling(closing, ["strong", "hold"], 5, "sum")
    rolled["strong"], rolled["hold"] = sums["strong"].to_numpy(), sums["hold"].to_numpy()
    rolled = rolled.drop_duplicates(["horse", "day"], keep="last")
    cl = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), rolled, ["horse"], ["gain_m", "gain_b", "lvp_m", "strong", "hold"])
    out["position_gain_mean_5"] = cl["gain_m"].to_numpy(float)
    out["position_gain_best_5"] = cl["gain_b"].to_numpy(float)
    out["last3f_vs_position_mean_5"] = cl["lvp_m"].to_numpy(float)
    out["strong_closer_count_5"] = cl["strong"].to_numpy(float)
    out["front_hold_count_5"] = cl["hold"].to_numpy(float)

    # ---- E. クラス昇降 ----
    klass = race_class(src["condition_code_youngest"], src["grade_code"])
    prev = _previous(horse, day, started, {"klass": klass, "strength": np.zeros(n), "mean_speed": np.zeros(n)})
    prev_class = pd.to_numeric(pd.Series(prev["klass"]), errors="coerce").to_numpy(float)
    out["current_race_class"] = klass
    out["previous_race_class"] = prev_class
    change = klass - prev_class
    out["class_change"] = change
    out["class_up_flag"] = np.where(np.isnan(change), np.nan, (change > 0).astype(float))
    out["class_down_flag"] = np.where(np.isnan(change), np.nan, (change < 0).astype(float))
    out["same_class_flag"] = np.where(np.isnan(change), np.nan, (change == 0).astype(float))

    # ---- F. 前走レベル・メンバー強度（各レースの出走馬の「そのレース時点での」直近5走タイム指数の平均） ----
    ability = np.where(running, out["last5_speed_index_mean"], np.nan)
    race_strength = pd.Series(ability).groupby(race).transform("mean").to_numpy(float)
    race_mean_speed = pd.Series(np.where(started, speed, np.nan)).groupby(race).transform("mean").to_numpy(float)
    prev_race = _previous(horse, day, started, {"strength": race_strength, "mean_speed": race_mean_speed})
    out["previous_race_strength"] = pd.to_numeric(pd.Series(prev_race["strength"]), errors="coerce").to_numpy(float)
    out["previous_race_mean_speed"] = pd.to_numeric(pd.Series(prev_race["mean_speed"]), errors="coerce").to_numpy(float)
    out["field_strength_mean"] = race_strength
    out["horse_vs_field_speed"] = out["last5_speed_index_mean"] - race_strength

    # ---- G. 馬体重（出馬表の発表値。0・空は未発表として欠損） ----
    body = _num(src["body_weight_raw"])
    body = np.where((body >= 200) & (body <= 700), body, np.nan)
    sign = _text(src["weight_change_sign"])
    magnitude = _num(src["weight_change_raw"])
    change_kg = np.where(sign == "-", -magnitude, np.where(sign == "+", magnitude, np.where(np.isnan(body), np.nan, 0.0)))
    change_kg = np.where(np.isnan(body), np.nan, change_kg)
    out["body_weight"] = body
    out["body_weight_change"] = change_kg
    out["body_weight_change_abs"] = np.abs(change_kg)
    body_known = started & ~np.isnan(body)
    bw = _keyed_before(horse, day, horse[body_known], day[body_known],
                       {"n": np.ones(int(body_known.sum())), "s": body[body_known], "q": body[body_known] ** 2}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_bw = np.where(bw["n"] > 0, bw["s"] / bw["n"], np.nan)
        sd_bw = np.sqrt(np.maximum(np.where(bw["n"] > 1, bw["q"] / bw["n"] - mean_bw ** 2, np.nan), 0))
        out["body_weight_vs_career_mean"] = body - mean_bw
        out["body_weight_zscore"] = np.where(sd_bw > 0.5, (body - mean_bw) / sd_bw, np.nan)
        out["carried_weight_body_weight_ratio"] = _num(src["carried_weight"]) / body

    # ---- H. 調教師（縮小推定） ----
    trainer = _text(src["trainer_code"]).to_numpy(dtype=object)
    known_trainer = ~pd.Series(trainer).isin(["", "00000"]).to_numpy()
    tev = started & known_trainer
    t_ones = np.ones(int(tev.sum()))
    all_key = np.full(n, "all", dtype=object)
    overall = _keyed_before(all_key, day, all_key[tev], day[tev], {"s": t_ones, "w": win[tev], "t3": top3[tev]}, JOCKEY_WINDOW_DAYS)
    with np.errstate(divide="ignore", invalid="ignore"):
        base_win = np.where(overall["s"] > 0, overall["w"] / overall["s"], np.nan)
        base_top3 = np.where(overall["s"] > 0, overall["t3"] / overall["s"], np.nan)
    year = _keyed_before(trainer, day, trainer[tev], day[tev], {"s": t_ones, "w": win[tev], "t3": top3[tev]}, JOCKEY_WINDOW_DAYS)
    out["trainer_starts_365d"] = np.where(known_trainer, year["s"], 0.0)
    trainer_rate = np.where(known_trainer, _shrunk(year["w"], year["s"], base_win), np.nan)
    out["trainer_win_rate_365d"] = trainer_rate
    out["trainer_top3_rate_365d"] = np.where(known_trainer, _shrunk(year["t3"], year["s"], base_top3), np.nan)
    for name, window in (("trainer_recent_30d_win_rate", 30), ("trainer_recent_90d_win_rate", 90)):
        recent = _keyed_before(trainer, day, trainer[tev], day[tev], {"s": t_ones, "w": win[tev]}, window)
        out[name] = np.where(known_trainer, _shrunk(recent["w"], recent["s"], trainer_rate, 20.0), np.nan)
    for name, other in (("trainer_course_win_rate", _text(src["place_code"])), ("trainer_surface_win_rate", _text(src["surface"])),
                        ("trainer_distance_win_rate", distance_band(src["distance_m"]))):
        key = _join(pd.Series(trainer), other)
        counts = _keyed_before(key, day, key[tev], day[tev], {"s": t_ones, "w": win[tev]}, JOCKEY_WINDOW_DAYS)
        out[name] = np.where(known_trainer, _shrunk(counts["w"], counts["s"], trainer_rate, 20.0), np.nan)
    days_since = base["days_since_prev"].to_numpy(float)
    layoff_ev = tev & (days_since >= LAYOFF_DAYS)
    lay = _keyed_before(trainer, day, trainer[layoff_ev], day[layoff_ev], {"s": np.ones(int(layoff_ev.sum())), "w": win[layoff_ev]}, None)
    out["trainer_layoff_win_rate"] = np.where(known_trainer, _shrunk(lay["w"], lay["s"], trainer_rate, 20.0), np.nan)

    # ---- I. ローテーション ----
    has_prev = ~np.isnan(days_since)
    out["short_rest_flag"] = np.where(has_prev, (days_since <= 14).astype(float), np.nan)
    out["standard_rest_flag"] = np.where(has_prev, ((days_since >= 15) & (days_since <= 56)).astype(float), np.nan)
    out["long_layoff_flag"] = np.where(has_prev, (days_since >= LAYOFF_DAYS).astype(float), np.nan)
    seq = pd.DataFrame({"horse": horse, "day": day, "gap": days_since})[started].sort_values(["horse", "day"], kind="stable")
    counter = np.full(len(seq), np.nan)
    run_count, last_horse = np.nan, None
    for i, (h, gap) in enumerate(zip(seq["horse"].to_numpy(), seq["gap"].to_numpy(), strict=True)):
        if h != last_horse:
            run_count = np.nan
        if not np.isnan(gap) and gap >= LAYOFF_DAYS:
            run_count = 1.0
        elif not np.isnan(run_count):
            run_count += 1.0
        counter[i] = run_count
        last_horse = h
    seq["after"] = counter
    seq = seq.drop_duplicates(["horse", "day"], keep="last")
    prev_after = _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), seq, ["horse"], ["after"])["after"].to_numpy(float)
    out["starts_after_layoff"] = np.where(days_since >= LAYOFF_DAYS, 1.0, prev_after + 1)

    extra = pd.DataFrame({s.name: np.asarray(out[s.name], dtype=float) for s in NEW_SPECS_V5})
    result = pd.concat([base, extra], axis=1)
    keys = ["race_id", "race_date", "horse_id", "horse_number"]
    result = result.loc[:, [*keys, *FEATURE_NAMES_V5]]
    result.index = source.index
    return result


assert MISSING_CATEGORY  # 未使用 import の抑止（カテゴリは v4 と同じ）
