"""jv-features-v6（候補・研究中）: jv-features-v5 に、着差・着差×タイム指数・トリップ・
コース形状（データから学ぶ有利不利）・キャリア帯を加えた特徴量。**v3・v4・v5 は変更しない。**

判明時点（未来情報の防止）:
- 着差（jv_runner_results.time_diff_raw / margin_code / run_time_raw）はレース後の値なので、**過去走の集計にだけ**使う。
  当該レースの着差は一切使わない（予測の出馬表では空になる列）。
- タイム指数は v5 と同じ作り方（コース×良/道悪の標準タイムとの差。標準はその過去走の日より前のレースだけ）。
  v5 の本番コードを変更しないため、同じ計算をこの中でもう一度行う（定義は v5 と同じ。SPEED_MIN_SAMPLES を共有）。
- コース形状の有利不利（先行有利度・内枠有利度など）は、**そのレースの日より前**に同じコースで行われたレースの
  勝ち馬だけから作る（当日のレースは含まない）。
- キャリア帯は出走回数（career_starts。前走までの回数）から作るだけで、当該レースの結果は使わない。

グループ（アブレーション用）: margin / performance / trip / course_shape / career / lap
- lap（ラップ適性）は RA のラップ（jv_race_results の lap_times_raw・前後3F）を使う。取り込み前はすべて欠損になるので、
  評価では「ラップが入っている期間」でだけ意味を持つ（backfill-laps 実行後に評価する）。
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.production_features import MISSING_CATEGORY, _cumulative_before, _day_numbers, _text, row_status
from keiba_ai.production_features_v2 import (
    FeatureSpecV2,
    _join,
    _keyed_before,
    resolve_track_condition_codes,
    specs_payload,
    validate_feature_specs_v2,
)
from keiba_ai.production_features_v4 import _num, corner_ratio, course_key
from keiba_ai.production_features_v5 import (
    FEATURE_SPECS_V5,
    FIXED_CATEGORIES_V5,
    SPEED_MIN_SAMPLES,
    _rolling,
    build_features_v5,
    race_class,
    run_time_seconds,
)
from keiba_ai.production_features_v5 import definition_sha256 as v5_definition_sha256

FEATURE_SET_VERSION = "jv-features-v6"
CLOSE_MARGIN_SECONDS = 0.2  # 「僅差」とみなす着差
COURSE_MIN_WINNERS = 30  # コースの有利不利を出すのに必要な過去の勝ち馬数
PACE_SHAPE_THRESHOLD = 0.5  # 前3F − 後3F がこの秒数以上なら前傾、−この秒数以下なら後傾
LAP_MIN_RACES = 20  # コースの基準ラップを出すのに必要な過去レース数
LAP_PRIOR_RACES = 3.0  # ラップ適性の縮小推定（全体平均へ寄せる仮想レース数）
LAP_PRESSURE_WEIGHT = 0.3  # 予想ラップ形に対する、出走馬の先行圧の重み
CAREER_BANDS: tuple[tuple[float, float, str], ...] = ((0, 1, "0戦"), (1, 3, "1〜2戦"), (3, 6, "3〜5戦"), (6, np.inf, "6戦以上"))
CAREER_BAND_CATEGORIES: tuple[str, ...] = (*(label for _, _, label in CAREER_BANDS), MISSING_CATEGORY)
TURN_BY_TRACK: dict[str, str] = {  # トラックコード（コード表2009）→ 回り
    "10": "直線", "11": "左", "12": "左", "13": "左", "14": "左", "15": "左", "16": "左",
    "17": "右", "18": "右", "19": "右", "20": "右", "21": "右", "22": "右",
    "23": "左", "24": "右", "25": "右", "26": "右", "27": "左", "28": "右", "29": "直線",
    # 障害（コード51〜59）は襷・ダートと芝を行き来するため、回りはまとめて「障害」にする
    "51": "障害", "52": "障害", "53": "障害", "54": "障害", "55": "障害", "56": "障害", "57": "障害", "58": "障害", "59": "障害",
}
TURN_CATEGORIES: tuple[str, ...] = (*sorted(set(TURN_BY_TRACK.values())), MISSING_CATEGORY)

_RES = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")
_MARGIN = ("jv_runner_results.time_diff_raw", "jv_runner_results.margin_code", "jv_runner_results.run_time_raw", *_RES)
_TIME = ("jv_runner_results.run_time_raw", "jv_races.distance_m", "jv_races.place_code", "jv_races.surface", "jv_races.track_code",
         "jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code", *_RES)
_CORNERS = tuple(f"jv_runner_results.corner_{i}_raw" for i in range(1, 5))
_COURSE = ("jv_races.place_code", "jv_races.surface", "jv_races.distance_m", "jv_races.track_code")
_CLASS = ("jv_races.condition_code_youngest", "jv_races.grade_code")
_LAP = ("jv_race_results.lap_times_raw", "jv_race_results.first_3f_seconds", "jv_race_results.last_3f_seconds", *_RES)

SOURCE_COLUMNS_V6_EXTRA: tuple[str, ...] = ("time_diff_raw", "margin_code")
# 当該レースでは空にする列（予測の出馬表と未来情報の検査で使う。v5 の POST_RACE_SOURCE_COLUMNS_V2 に足す分）
POST_RACE_SOURCE_COLUMNS_V6: tuple[str, ...] = SOURCE_COLUMNS_V6_EXTRA


def _s(name: str, group: str, current: tuple[str, ...], history: tuple[str, ...], description: str, kind: str = "numeric") -> FeatureSpecV2:
    return FeatureSpecV2(name, kind, group, current, history, description)


def load_feature_source_v6(conn, from_date: str, to_date: str, race_ids: list[str] | None = None) -> pd.DataFrame:  # noqa: ANN001
    """v5 の材料に、着差の列（time_diff_raw / margin_code）だけを足して読む。

    v5 本番の読み込み（production_service_v2.load_feature_source_v2）は変更しない。v6 の研究はこの関数を使う。
    """
    from keiba_ai.production_service_v2 import load_feature_source_v2

    source = load_feature_source_v2(conn, from_date, to_date, race_ids)
    if all(c in source for c in (*SOURCE_COLUMNS_V6_EXTRA, "lap_times_raw", "race_first_3f_seconds")):
        return source  # 本番の読み込みが v6 の列も返すようになっている場合はそのまま使う
    extra = pd.read_sql_query(
        "SELECT re.race_id, re.horse_id, re.time_diff_raw, re.margin_code FROM jv_runner_results re"
        " JOIN jv_races ra ON ra.race_id = re.race_id WHERE ra.race_date BETWEEN ? AND ?",
        conn, params=[from_date, to_date], dtype="object")
    merged = source.merge(extra, on=["race_id", "horse_id"], how="left")
    laps = pd.read_sql_query(
        "SELECT rr.race_id, rr.lap_times_raw, rr.lap_count, rr.first_3f_seconds AS race_first_3f_seconds,"
        " rr.last_3f_seconds AS race_last_3f_seconds FROM jv_race_results rr"
        " JOIN jv_races ra ON ra.race_id = rr.race_id WHERE ra.race_date BETWEEN ? AND ?",
        conn, params=[from_date, to_date])
    merged = merged.merge(laps, on="race_id", how="left") if not laps.empty else merged.assign(
        lap_times_raw=None, lap_count=np.nan, race_first_3f_seconds=np.nan, race_last_3f_seconds=np.nan)
    merged.index = source.index
    return merged


NEW_SPECS_V6: tuple[FeatureSpecV2, ...] = (
    # J. 着差（秒。1着馬との差。勝った走りは0）
    _s("prev_margin_seconds", "margin", (), _MARGIN, "前走の1着馬との着差（秒）"),
    _s("last3_margin_mean", "margin", (), _MARGIN, "直近3走の着差の平均（秒）"),
    _s("last5_margin_mean", "margin", (), _MARGIN, "直近5走の着差の平均（秒）"),
    _s("best_margin_last5", "margin", (), _MARGIN, "直近5走で最も小さい着差（秒）"),
    _s("worst_margin_last5", "margin", (), _MARGIN, "直近5走で最も大きい着差（秒）"),
    _s("margin_trend", "margin", (), _MARGIN, "前走の着差 − 直近5走平均（負なら良くなっている）"),
    _s("class_adjusted_margin", "margin", (), (*_MARGIN, *_CLASS), "直近5走平均の「着差 − そのクラスの平均着差」（同クラス比較）"),
    _s("margin_per_100m_last5", "margin", (), (*_MARGIN, "jv_races.distance_m"), "直近5走平均の100mあたり着差（秒。距離の違いをならす）"),
    # K. 着差 × タイム指数（どの程度強い内容だったか）
    _s("prev_margin_index", "performance", (), (*_MARGIN, *_TIME), "前走の着差をタイム指数の単位（0.1秒/100m）に直した値"),
    _s("last5_margin_index_mean", "performance", (), (*_MARGIN, *_TIME), "直近5走の着差指数の平均"),
    _s("prev_winner_speed_index", "performance", (), (*_MARGIN, *_TIME), "前走の1着馬のタイム指数（相手の強さ）"),
    _s("last5_winner_speed_index_mean", "performance", (), (*_MARGIN, *_TIME), "直近5走の1着馬タイム指数の平均"),
    _s("relative_performance_to_field", "performance", (), _TIME, "直近5走平均の「自分のタイム指数 − そのレースの出走馬平均」"),
    _s("margin_speed_score", "performance", (), (*_MARGIN, *_TIME), "直近5走平均の「タイム指数 − 着差指数×0.5」（速さと着差の合成）"),
    _s("performance_score", "performance", (), (*_MARGIN, *_TIME), "直近5走の中で最も良い「タイム指数 − 着差指数×0.5」"),
    # L. トリップ
    _s("pace_adjusted_margin", "trip", (), (*_MARGIN, *_CORNERS, *_RES), "直近5走平均の「着差指数 − そのレースの平均着差指数」"),
    _s("closing_performance", "trip", (), (*_MARGIN, *_CORNERS, "jv_runner_results.last_3f_raw", *_RES),
       "直近5走平均の「(4角位置比率 − 上がり順位比率) − 着差指数の0.1倍」（後方から詰めたほど大きい）"),
    _s("front_hold_performance", "trip", (), (*_MARGIN, *_CORNERS, *_RES), "直近5走で4角前方（比率0.25以下）かつ僅差（0.2秒以内）だった回数"),
    _s("close_margin_count_5", "trip", (), _MARGIN, "直近5走で着差0.2秒以内だった回数"),
    _s("trip_performance_score", "trip", (), (*_MARGIN, *_CORNERS, *_RES),
       "直近5走平均の「(1 − 着順比率) + (4角位置比率 − 着順比率) − 着差指数の0.1倍」"),
    # M. コース形状（形そのものではなく、同じコースの過去の勝ち馬から学ぶ有利不利）
    _s("is_right_turn", "course_shape", ("jv_races.track_code",), (), "右回り（左回りは0。直線・障害は欠損）"),
    _s("is_straight_course", "course_shape", ("jv_races.track_code",), (), "直線コース"),
    _s("course_front_advantage", "course_shape", _COURSE, (*_COURSE, "jv_runner_results.running_style", *_RES),
       "このコースの過去の勝ち馬のうち逃げ・先行だった割合"),
    _s("course_closer_advantage", "course_shape", _COURSE, (*_COURSE, "jv_runner_results.running_style", *_RES),
       "このコースの過去の勝ち馬のうち差し・追込だった割合"),
    _s("course_inner_frame_advantage", "course_shape", _COURSE, (*_COURSE, "jv_runners.frame_number", *_RES),
       "0.5 − このコースの過去の勝ち馬の平均枠比率（正なら内枠有利）"),
    _s("course_mean_winning_last3f", "course_shape", _COURSE, (*_COURSE, "jv_runner_results.last_3f_raw", *_RES),
       "このコースの過去の勝ち馬の平均上がり3ハロン（秒）"),
    _s("course_style_fit", "course_shape", _COURSE, (*_COURSE, "jv_runner_results.running_style", *_RES),
       "自分の先行力 × このコースの先行有利度"),
    _s("course_frame_fit", "course_shape", (*_COURSE, "jv_runners.frame_number"), (*_COURSE, "jv_runners.frame_number", *_RES),
       "(0.5 − 自分の枠比率) × このコースの内枠有利度"),
    # N. キャリア（新馬・少キャリア馬）
    _s("career_starts_band", "career", (), _RES, "出走回数の帯（0戦=0 / 1〜2戦=1 / 3〜5戦=2 / 6戦以上=3）"),
    _s("is_debut", "career", (), _RES, "新馬（今回が初出走）"),
    _s("low_career_flag", "career", (), _RES, "キャリア2戦以下"),
    _s("field_mean_career_starts", "career", ("jv_runners.horse_id",), _RES, "今回の出走馬の平均出走回数"),
    _s("career_starts_vs_field", "career", ("jv_runners.horse_id",), _RES, "自分の出走回数 − 今回のメンバー平均"),
    # O. ラップ適性（RA のラップ。取り込み前はすべて欠損になる）
    _s("prev_race_pace_shape", "lap", (), _LAP, "前走のレースの前後半差（前3F − 後3F。正なら前が速い＝前傾）"),
    _s("last5_pace_shape_mean", "lap", (), _LAP, "直近5走のレースの前後半差の平均"),
    _s("last5_lap_variation_mean", "lap", (), _LAP, "直近5走のレースのラップのばらつき（標準偏差）の平均"),
    _s("fast_pace_fit", "lap", (), (*_LAP, *_TIME), "前傾ラップ（前後半差0.5秒以上）のレースでのタイム指数平均（縮小推定）"),
    _s("slow_pace_fit", "lap", (), (*_LAP, *_TIME), "後傾ラップ（前後半差−0.5秒以下）のレースでのタイム指数平均（縮小推定）"),
    _s("acceleration_fit", "lap", (), (*_LAP, *_TIME), "上がりの速いレース（レース後3Fが同コース平均より速い）でのタイム指数平均"),
    _s("sustained_pace_fit", "lap", (), (*_LAP, *_TIME), "ラップのばらつきが小さい持続戦でのタイム指数平均"),
    _s("late_kick_fit", "lap", (), (*_LAP, *_CORNERS, "jv_runner_results.last_3f_raw", *_RES),
       "後傾ラップのレースでの自分の上がり順位の良さ（1 − 上がり順位比率の平均）"),
    _s("lap_fit_gap", "lap", (), (*_LAP, *_TIME), "前傾適性 − 後傾適性（前が速い展開に強いほど正）"),
    _s("course_pace_shape_mean", "lap", _COURSE, (*_COURSE, *_LAP), "同じコースの過去レースの平均前後半差（予想ラップ形の基準）"),
    _s("expected_lap_type", "lap", (*_COURSE, "jv_runners.horse_id"), (*_COURSE, *_LAP, "jv_runner_results.running_style", *_RES),
       "今回の予想ラップ形（同コースの平均前後半差 ＋ 出走馬の先行圧による上乗せ）"),
    _s("horse_lap_fit", "lap", (*_COURSE, "jv_runners.horse_id"), (*_COURSE, *_LAP, *_TIME),
       "前傾適性 − 後傾適性 × 今回の予想ラップ形（前が速そうなレースで前傾適性の高い馬が大きくなる）"),
    _s("horse_pace_lap_fit", "lap", ("jv_runners.horse_id",), (*_LAP, *_TIME, "jv_runner_results.running_style", *_RES),
       "前傾適性 − 後傾適性 × 出走馬の先行圧（逃げ・先行が多いほど大きくなる）"),
)
FEATURE_SPECS_V6: tuple[FeatureSpecV2, ...] = (*FEATURE_SPECS_V5, *NEW_SPECS_V6)
FEATURE_NAMES_V6: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V6)
NEW_GROUPS_V6: tuple[str, ...] = ("margin", "performance", "trip", "course_shape", "career", "lap")
# v6 で増えるカテゴリ列はない（回りとキャリア帯は数値にした）。v5 の学習コードをそのまま使えるようにするため
FIXED_CATEGORIES_V6: dict[str, tuple[str, ...]] = dict(FIXED_CATEGORIES_V5)


def validate_v6() -> None:
    """v5 と同じ検査（着差はすべて過去走の集計にだけ使う）。馬体重だけ v5 と同じ扱いで別に見る。"""
    from keiba_ai.production_features_v5 import validate_v5

    validate_v5()
    validate_feature_specs_v2(NEW_SPECS_V6)


def definition_sha256() -> str:
    payload = {**specs_payload(FEATURE_SET_VERSION, FEATURE_SPECS_V6), "base": v5_definition_sha256(),
               "close_margin_seconds": CLOSE_MARGIN_SECONDS, "course_min_winners": COURSE_MIN_WINNERS,
               "career_bands": [[lo, None if np.isinf(hi) else hi, label] for lo, hi, label in CAREER_BANDS],
               "turn_by_track": TURN_BY_TRACK,
               "fixed_categories": {k: list(v) for k, v in FIXED_CATEGORIES_V6.items()}}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


# ---- 部品 --------------------------------------------------------------------------------------------------


def time_diff_seconds(raw: pd.Series) -> np.ndarray:
    """タイム差原値（符号＋3桁、0.1秒単位。例 '+006' = 0.6秒差）→ 秒。1着馬は2着馬との差（負）なので0にする。"""
    text = _text(raw).str.strip()
    ok = text.str.fullmatch(r"[+-]\d{3}")
    tenths = pd.to_numeric(text.str[1:].where(ok), errors="coerce")
    signed = np.where(text.str[:1].to_numpy() == "-", -tenths.to_numpy(dtype=float), tenths.to_numpy(dtype=float))
    return np.where(np.isnan(signed), np.nan, np.maximum(signed / 10, 0.0))


def margin_to_winner(src: pd.DataFrame, valid: np.ndarray, position: np.ndarray) -> np.ndarray:
    """1着馬との着差（秒）。走破タイムから計算し、足りないところはタイム差原値で補う。"""
    race = _text(src["race_id"])
    seconds = run_time_seconds(src["run_time_raw"])
    winner_time = pd.Series(np.where(valid & (position == 1), seconds, np.nan)).groupby(race).transform("min").to_numpy(float)
    computed = np.where(valid & ~np.isnan(seconds) & ~np.isnan(winner_time), np.maximum(seconds - winner_time, 0.0), np.nan)
    fallback = np.where(valid, time_diff_seconds(src["time_diff_raw"]), np.nan)
    return np.where(np.isnan(computed), fallback, computed)


def career_band_labels(starts: np.ndarray) -> np.ndarray:
    """出走回数 → 帯の名前（分析の見出し用。特徴量には数値の career_starts_band を使う）。"""
    labels = np.full(len(starts), MISSING_CATEGORY, dtype=object)
    for lo, hi, label in CAREER_BANDS:
        labels[(starts >= lo) & (starts < hi)] = label
    return labels


def career_band_index(starts: np.ndarray) -> np.ndarray:
    index = np.full(len(starts), np.nan)
    for i, (lo, hi, _label) in enumerate(CAREER_BANDS):
        index[(starts >= lo) & (starts < hi)] = float(i)
    return index


def lap_statistics(raw: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """ラップ原値（0.1秒単位のカンマ区切り）→ (ばらつき（標準偏差・秒）, 中盤ラップの平均（秒）)。未設定は欠損。"""
    std = np.full(len(raw), np.nan)
    mid = np.full(len(raw), np.nan)
    for i, text in enumerate(raw.fillna("").astype(str).to_numpy()):
        parts = [p for p in text.replace(" ", "").split(",") if p.isdigit() and int(p) > 0]
        if len(parts) < 3:
            continue
        values = np.array([int(p) for p in parts], dtype=float) / 10
        std[i] = float(values.std(ddof=0))
        middle = values[2:-2] if len(values) >= 7 else values[1:-1]
        mid[i] = float(middle.mean()) if len(middle) else float(values.mean())
    return std, mid


def _last(frame: pd.DataFrame, horse: np.ndarray, day: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """馬ごとに「その日より前の最後の行」を取る（v5 と同じ _cumulative_before の使い方）。"""
    table = frame.drop_duplicates(["horse", "day"], keep="last")
    return _cumulative_before(pd.DataFrame({"horse": horse, "day": day}), table, ["horse"], columns)


# ---- 作成 --------------------------------------------------------------------------------------------------


def build_features_v6(source: pd.DataFrame, *, v5: pd.DataFrame | None = None) -> pd.DataFrame:  # noqa: C901
    validate_v6()
    missing = [c for c in SOURCE_COLUMNS_V6_EXTRA if c not in source]
    if missing:
        raise KeibaAIError(f"jv-features-v6 の作成に必要な列がありません: {', '.join(missing)}")
    base = (v5 if v5 is not None else build_features_v5(source)).reset_index(drop=True)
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

    # ---- 過去走ごとの着差（秒）とタイム指数 ----
    margin = margin_to_winner(src, valid, position)
    # タイム指数は v5 と同じ定義（v5 の本番コードを変えないため、ここで同じ計算をする）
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
    day_variant = pd.Series(residual).groupby(day_key).transform("mean").to_numpy()
    speed = -(residual - day_variant) * 10  # 0.1秒/100m。速いほど大きい
    margin_index = np.where(np.isnan(margin), np.nan, margin / distance * 100 * 10)  # 着差を同じ単位に
    winner_index = speed + margin_index  # 1着馬のタイム指数
    field_speed_mean = pd.Series(np.where(started, speed, np.nan)).groupby(race).transform("mean").to_numpy(float)
    race_margin_index_mean = pd.Series(np.where(started, margin_index, np.nan)).groupby(race).transform("mean").to_numpy(float)

    # クラスごとの平均着差（その日より前のレースだけ）
    klass = race_class(src["condition_code_youngest"], src["grade_code"])
    class_key = np.where(np.isnan(klass), "?", klass.astype(str)).astype(object)
    margin_known = valid & ~np.isnan(margin)
    class_sums = _keyed_before(class_key, day, class_key[margin_known], day[margin_known],
                               {"n": np.ones(int(margin_known.sum())), "m": margin[margin_known]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        class_mean_margin = np.where(class_sums["n"] >= SPEED_MIN_SAMPLES, class_sums["m"] / class_sums["n"], np.nan)

    # ---- 過去走の表 → 直近3走・5走 ----
    c4 = corner_ratio(src["corner_4_raw"], starters)
    l3f = pd.to_numeric(_text(src["last_3f_raw"]), errors="coerce").where(lambda v: v > 0)
    l3f_rank = l3f.where(valid).groupby(race).rank(method="average")
    l3f_ratio = ((l3f_rank - 1) / (pd.Series(starters) - 1).where(lambda v: v >= 1)).to_numpy(float)
    l3f_seconds = l3f.to_numpy(float) / 10  # 上がり3ハロン原値は0.1秒単位（例 '0334' = 33.4秒）
    combined = speed - 0.5 * margin_index
    per_start = pd.DataFrame({
        "horse": horse, "day": day,
        "margin": margin, "margin100": np.where(np.isnan(margin), np.nan, margin / distance * 100),
        "class_adj": margin - class_mean_margin, "mindex": margin_index, "winner": winner_index,
        "relative": speed - field_speed_mean, "combined": combined,
        "pace_adj": margin_index - race_margin_index_mean,
        "closing": (c4 - l3f_ratio) - 0.1 * margin_index,
        "hold": np.where(np.isnan(margin), np.nan, ((c4 <= 0.25) & (margin <= CLOSE_MARGIN_SECONDS)).astype(float)),
        "close": np.where(np.isnan(margin), np.nan, (margin <= CLOSE_MARGIN_SECONDS).astype(float)),
        "trip": (1 - finish_ratio) + (c4 - finish_ratio) - 0.1 * margin_index,
    })[started].sort_values(["horse", "day"], kind="stable").reset_index(drop=True)
    rolled = pd.DataFrame({"horse": per_start["horse"], "day": per_start["day"], "prev_margin": per_start["margin"],
                           "prev_mindex": per_start["mindex"], "prev_winner": per_start["winner"]})
    means5 = _rolling(per_start, ["margin", "margin100", "class_adj", "mindex", "winner", "relative", "combined", "pace_adj",
                                  "closing", "trip"], 5, "mean")
    for column in means5.columns:
        rolled[f"m5_{column}"] = means5[column].to_numpy()
    rolled["m3_margin"] = _rolling(per_start, ["margin"], 3, "mean")["margin"].to_numpy()
    rolled["best_margin"] = _rolling(per_start, ["margin"], 5, "min")["margin"].to_numpy()
    rolled["worst_margin"] = _rolling(per_start, ["margin"], 5, "max")["margin"].to_numpy()
    rolled["best_combined"] = _rolling(per_start, ["combined"], 5, "max")["combined"].to_numpy()
    sums5 = _rolling(per_start, ["hold", "close"], 5, "sum")
    rolled["hold"], rolled["close"] = sums5["hold"].to_numpy(), sums5["close"].to_numpy()
    columns = [c for c in rolled.columns if c not in ("horse", "day")]
    last = _last(rolled, horse, day, columns)

    out["prev_margin_seconds"] = last["prev_margin"].to_numpy(float)
    out["last3_margin_mean"] = last["m3_margin"].to_numpy(float)
    out["last5_margin_mean"] = last["m5_margin"].to_numpy(float)
    out["best_margin_last5"] = last["best_margin"].to_numpy(float)
    out["worst_margin_last5"] = last["worst_margin"].to_numpy(float)
    out["margin_trend"] = out["prev_margin_seconds"] - out["last5_margin_mean"]
    out["class_adjusted_margin"] = last["m5_class_adj"].to_numpy(float)
    out["margin_per_100m_last5"] = last["m5_margin100"].to_numpy(float)
    out["prev_margin_index"] = last["prev_mindex"].to_numpy(float)
    out["last5_margin_index_mean"] = last["m5_mindex"].to_numpy(float)
    out["prev_winner_speed_index"] = last["prev_winner"].to_numpy(float)
    out["last5_winner_speed_index_mean"] = last["m5_winner"].to_numpy(float)
    out["relative_performance_to_field"] = last["m5_relative"].to_numpy(float)
    out["margin_speed_score"] = last["m5_combined"].to_numpy(float)
    out["performance_score"] = last["best_combined"].to_numpy(float)
    out["pace_adjusted_margin"] = last["m5_pace_adj"].to_numpy(float)
    out["closing_performance"] = last["m5_closing"].to_numpy(float)
    out["front_hold_performance"] = last["hold"].to_numpy(float)
    out["close_margin_count_5"] = last["close"].to_numpy(float)
    out["trip_performance_score"] = last["m5_trip"].to_numpy(float)

    # ---- コース形状（同じコースの、その日より前の勝ち馬だけから作る） ----
    turn = _text(src["track_code"]).map(lambda c: TURN_BY_TRACK.get(c.zfill(2) if c else c, MISSING_CATEGORY)).to_numpy(object)
    out["is_right_turn"] = np.where(turn == "右", 1.0, np.where(turn == "左", 0.0, np.nan))
    out["is_straight_course"] = (turn == "直線").astype(float)
    winner_row = valid & (position == 1)
    style = _text(src["running_style"]).to_numpy(dtype=object)
    frame_number = _num(src["frame_number"])  # 枠は1〜8。0.0（内）〜1.0（外）の比率にする
    frame_ratio = np.where((frame_number >= 1) & (frame_number <= 8), (frame_number - 1) / 7, np.nan)
    ckey_course = course_key(src).to_numpy(dtype=object)
    values = {"n": np.ones(int(winner_row.sum())),
              "front": np.isin(style[winner_row], ["1", "2"]).astype(float),
              "closer": np.isin(style[winner_row], ["3", "4"]).astype(float),
              "frame": np.nan_to_num(frame_ratio[winner_row]),
              "frame_n": (~np.isnan(frame_ratio[winner_row])).astype(float),
              "l3f": np.nan_to_num(l3f_seconds[winner_row]),
              "l3f_n": (~np.isnan(l3f_seconds[winner_row])).astype(float)}
    course = _keyed_before(ckey_course, day, ckey_course[winner_row], day[winner_row], values, None)
    enough = course["n"] >= COURSE_MIN_WINNERS
    with np.errstate(divide="ignore", invalid="ignore"):
        out["course_front_advantage"] = np.where(enough, course["front"] / course["n"], np.nan)
        out["course_closer_advantage"] = np.where(enough, course["closer"] / course["n"], np.nan)
        inner = np.where(enough & (course["frame_n"] > 0), 0.5 - course["frame"] / np.maximum(course["frame_n"], 1), np.nan)
        out["course_inner_frame_advantage"] = inner
        out["course_mean_winning_last3f"] = np.where(enough & (course["l3f_n"] > 0), course["l3f"] / np.maximum(course["l3f_n"], 1), np.nan)
    out["course_style_fit"] = base["early_speed_style_score"].to_numpy(float) * out["course_front_advantage"]
    out["course_frame_fit"] = (0.5 - frame_ratio) * inner

    # ---- キャリア帯 ----
    starts = base["career_starts"].to_numpy(float)
    out["career_starts_band"] = career_band_index(starts)
    out["is_debut"] = (starts < 1).astype(float)
    out["low_career_flag"] = (starts < 3).astype(float)
    card_running = ~_text(src["card_abnormal_code"]).isin(["1", "2", "3"]).to_numpy()
    field_mean = pd.Series(np.where(card_running, starts, np.nan)).groupby(race).transform("mean").to_numpy(float)
    out["field_mean_career_starts"] = field_mean
    out["career_starts_vs_field"] = starts - field_mean

    # ---- O. ラップ適性（RA のラップ。列が無い・未取り込みのときはすべて欠損） ----
    rows_n = len(src)
    first_3f = pd.to_numeric(src["race_first_3f_seconds"], errors="coerce").to_numpy(float) if "race_first_3f_seconds" in src \
        else np.full(rows_n, np.nan)
    race_last_3f = pd.to_numeric(src["race_last_3f_seconds"], errors="coerce").to_numpy(float) if "race_last_3f_seconds" in src \
        else np.full(rows_n, np.nan)
    lap_std, lap_mid = lap_statistics(src["lap_times_raw"] if "lap_times_raw" in src else pd.Series([None] * rows_n))
    shape = first_3f - race_last_3f  # 正なら前が速い（前傾）
    lap_known = started & ~np.isnan(shape)

    # コースごとの基準（その日より前のレースだけ）
    lap_course = _keyed_before(ckey_course, day, ckey_course[lap_known], day[lap_known],
                               {"n": np.ones(int(lap_known.sum())), "shape": np.nan_to_num(shape[lap_known]),
                                "l3f": np.nan_to_num(race_last_3f[lap_known]),
                                "l3f_n": (~np.isnan(race_last_3f[lap_known])).astype(float),
                                "std": np.nan_to_num(lap_std[lap_known]),
                                "std_n": (~np.isnan(lap_std[lap_known])).astype(float)}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        course_shape = np.where(lap_course["n"] >= LAP_MIN_RACES, lap_course["shape"] / lap_course["n"], np.nan)
        course_last_3f = np.where(lap_course["l3f_n"] >= LAP_MIN_RACES, lap_course["l3f"] / lap_course["l3f_n"], np.nan)
        course_std = np.where(lap_course["std_n"] >= LAP_MIN_RACES, lap_course["std"] / lap_course["std_n"], np.nan)
    out["course_pace_shape_mean"] = course_shape
    out["expected_lap_type"] = course_shape + np.where(np.isnan(base["pace_pressure"].to_numpy(float)), 0.0,
                                                       base["pace_pressure"].to_numpy(float) * LAP_PRESSURE_WEIGHT) \
        if "pace_pressure" in base else course_shape

    # 過去走ごとの区分（前傾・後傾・上がりの速いレース・持続戦）と、そこでのタイム指数
    fast = lap_known & (shape >= PACE_SHAPE_THRESHOLD)
    slow = lap_known & (shape <= -PACE_SHAPE_THRESHOLD)
    accel = lap_known & ~np.isnan(race_last_3f) & ~np.isnan(course_last_3f) & (race_last_3f < course_last_3f)
    sustained = lap_known & ~np.isnan(lap_std) & ~np.isnan(course_std) & (lap_std <= course_std)
    speed_ok = ~np.isnan(speed)
    overall = _keyed_before(np.full(rows_n, "all", dtype=object), day, np.full(int((started & speed_ok).sum()), "all", dtype=object),
                            day[started & speed_ok], {"n": np.ones(int((started & speed_ok).sum())), "s": speed[started & speed_ok]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        prior_speed = np.where(overall["n"] > 0, overall["s"] / overall["n"], np.nan)
    for name, mask in (("fast_pace_fit", fast), ("slow_pace_fit", slow), ("acceleration_fit", accel), ("sustained_pace_fit", sustained)):
        event = mask & speed_ok
        sums = _keyed_before(horse, day, horse[event], day[event], {"n": np.ones(int(event.sum())), "s": speed[event]}, None)
        out[name] = np.where(sums["n"] > 0, (sums["s"] + LAP_PRIOR_RACES * np.nan_to_num(prior_speed))
                             / (sums["n"] + LAP_PRIOR_RACES), np.nan)
    kick_event = slow & ~np.isnan(l3f_ratio)
    kick = _keyed_before(horse, day, horse[kick_event], day[kick_event],
                         {"n": np.ones(int(kick_event.sum())), "r": l3f_ratio[kick_event]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["late_kick_fit"] = np.where(kick["n"] > 0, 1 - kick["r"] / kick["n"], np.nan)
    out["lap_fit_gap"] = out["fast_pace_fit"] - out["slow_pace_fit"]
    out["horse_lap_fit"] = out["lap_fit_gap"] * out["expected_lap_type"]
    out["horse_pace_lap_fit"] = out["lap_fit_gap"] * (base["pace_pressure"].to_numpy(float) if "pace_pressure" in base else np.nan)

    lap_per_start = pd.DataFrame({"horse": horse, "day": day, "shape": shape, "std": lap_std, "mid": lap_mid})[started]
    lap_per_start = lap_per_start.sort_values(["horse", "day"], kind="stable").reset_index(drop=True)
    lap_rolled = pd.DataFrame({"horse": lap_per_start["horse"], "day": lap_per_start["day"], "prev_shape": lap_per_start["shape"]})
    lap_means = _rolling(lap_per_start, ["shape", "std"], 5, "mean")
    lap_rolled["m5_shape"], lap_rolled["m5_std"] = lap_means["shape"].to_numpy(), lap_means["std"].to_numpy()
    lap_last = _last(lap_rolled, horse, day, ["prev_shape", "m5_shape", "m5_std"])
    out["prev_race_pace_shape"] = lap_last["prev_shape"].to_numpy(float)
    out["last5_pace_shape_mean"] = lap_last["m5_shape"].to_numpy(float)
    out["last5_lap_variation_mean"] = lap_last["m5_std"].to_numpy(float)

    extra = pd.DataFrame({s.name: np.asarray(out[s.name], dtype=float) for s in NEW_SPECS_V6})
    result = pd.concat([base, extra], axis=1)
    keys = ["race_id", "race_date", "horse_id", "horse_number"]
    result = result.loc[:, [*keys, *FEATURE_NAMES_V6]]
    result.index = source.index
    return result
