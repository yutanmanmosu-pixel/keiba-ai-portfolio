"""jv-features-v2: jv-features-v1 の26特徴量に、馬場状態と騎手の組み合わせ成績を加えた特徴量（開発中・本番未昇格）。

v1（production_features.py）は変更しない。v1 の特徴量は build_production_features をそのまま呼んで作り、
v2 で追加する列だけをこのモジュールで作る（v1 の出力とハッシュは tests/test_feature_sets_v1_fixed.py で固定）。

馬場状態の判明時点（重要）:
- 過去の学習・評価では、RA（レース詳細）に記録された公式の馬場状態（jv_race_results.turf_condition_code /
  dirt_condition_code、コード表2010: 1良 2稍重 3重 4不良）を使う。保存されている RA はデータ区分7（成績確定）で、
  **発走10分前のスナップショットではなく最終記録である可能性が高い**（JV-Data仕様書では RA の天候・馬場状態は
  データ区分3以降にしか入らない）。
- 本番の予測では、作業A が保存する WE（馬場状態の発表）のうち、予測時刻以前に発表・取得された最新値だけを使う
  （production_service_v2 の provider）。学習（RA 最終記録）と予測（WE 発走前発表）で取得元と時点が違う。
- 当該レースに使ってよい historical_result の列は、許可リスト CURRENT_RACE_RESULT_ALLOWLIST の2列だけ。
  jv_race_results の出走頭数・入線頭数・天候などは説明変数に使わない（読み込みもしない）。**天候は使わない。**
- 芝のレースは芝の馬場状態、ダートのレースはダートの馬場状態を使う（resolve_track_condition_codes）。

過去走・騎手の集計はすべて対象レースの「前日まで」（同日のレースを含めない）。計算は v1 と同じく
キー×日の集約 → 累積和 → merge_asof（allow_exact_matches=False）→ 窓の差分 でベクトル化する。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError, LeakageError
from keiba_ai.history_schema import CURRENT_RACE_FEATURE_TIMINGS, HISTORY_FEATURE_TIMINGS, column_timing
from keiba_ai.ids import JRA_PLACE_CODES
from keiba_ai.jvdata import SEX_LABELS
from keiba_ai.production_features import (
    CONDITION_LABELS,
    FEATURE_SPECS,
    GRADE_LABELS,
    HISTORY_START,
    JOCKEY_WINDOW_DAYS,
    MISSING_CATEGORY,
    MISSING_JOCKEY_CODES,
    RACE_TYPE_LABELS,
    SHRINK_PRIOR_STARTS,
    _check_name,
    _cumulative_before,
    _day_numbers,
    _shrunk_rate,
    _text,
    build_production_features,
    row_status,
)
from keiba_ai.production_features import CATEGORICAL_FEATURES as V1_CATEGORICAL_FEATURES
from keiba_ai.production_features import FEATURE_NAMES as V1_FEATURE_NAMES
from keiba_ai.production_features import FEATURE_SET_VERSION as V1_FEATURE_SET_VERSION

FEATURE_SET_VERSION = "jv-features-v2"
NO_TRACK_FEATURE_SET_VERSION = "jv-features-v2-notrack"  # 馬場特徴量だけを除いた比較用（事前登録した除外版）

# ---- 馬場状態（コード表2010）。作業A の track_conditions と同じ値（統合時に共通化する） ----------------------
TRACK_CONDITION_LABELS: dict[str, str] = {"1": "良", "2": "稍重", "3": "重", "4": "不良"}
TRACK_MISSING_LABEL = "欠損"
TRACK_CONDITION_CATEGORIES: tuple[str, ...] = ("良", "稍重", "重", "不良", TRACK_MISSING_LABEL)
HEAVY_TRACK_CODES = frozenset({"2", "3", "4"})  # 道悪 = 稍重・重・不良
GOOD_TRACK_CODE = "1"
SURFACE_TURF = "芝"
SURFACE_DIRT = "ダート"

# 当該レースに使ってよい historical_result の列（RA の公式馬場状態だけ。天候・出走頭数・入線頭数は含めない）
CURRENT_RACE_RESULT_ALLOWLIST: frozenset[str] = frozenset({
    "jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code",
})

TRACK_CONDITION_PROVENANCE: dict[str, str] = {
    "training_and_development_source": (
        "RA（jv_race_results.turf_condition_code / dirt_condition_code。コード表2010）。保存済みの RA はデータ区分7（成績確定）で、"
        "発走10分前のスナップショットではなく最終記録である可能性が高い（JV-Data仕様書では RA の天候・馬場状態はデータ区分3以降にしか入らない）。"
        "当日のレース間で馬場状態が変わった場合、各レースの RA にはそのレースの記録が入る。"
    ),
    "prediction_source": (
        "WE（作業A の jv_track_condition_announcements。keiba_ai.track_conditions.latest_track_condition）。"
        "予測時刻（as_of）以前に発表かつ取得された最新の発表だけを使う。無ければ欠損（未発表）として予測する。"
    ),
    "mismatch_note": (
        "学習（RA 最終記録）と予測（WE 発走前発表）で取得元と時点が異なる。発走前の発表から最終記録までに馬場状態が変わると、"
        "学習時の分布とずれる。この影響は2026年に発走前保存した予測の前向き評価で確認する。"
    ),
    "weather": "天候は説明変数に使わない（読み込まない）。",
}

# ---- 距離帯・クラス区分（結果を見る前に固定） -------------------------------------------------------------
DISTANCE_BAND_EDGES: tuple[int, ...] = (1300, 1899, 2100, 2700)  # 〜1300 / 1301〜1899 / 1900〜2100 / 2101〜2700 / 2701〜
DISTANCE_BAND_LABELS: tuple[str, ...] = ("〜1300", "1301〜1899", "1900〜2100", "2101〜2700", "2701〜")
CLASS_BUCKET_BY_CONDITION: dict[str, str] = {
    "701": "新馬・未出走・未勝利", "702": "新馬・未出走・未勝利", "703": "新馬・未出走・未勝利",
    "005": "1勝クラス", "010": "2勝クラス", "016": "3勝クラス", "999": "オープン",
}
GRADED_CODES = frozenset({"A", "B", "C", "D", "F", "G", "H"})  # 重賞（L=リステッドはオープン扱い）
CLASS_BUCKET_GRADED = "重賞"
CLASS_BUCKET_OTHER = "その他"
MISSING_TRAINER_CODES = frozenset({"", "00000"})

# HistGradientBoosting のカテゴリ（固定一覧。一覧に無い値は欠損として扱う）
FIXED_CATEGORIES: dict[str, tuple[str, ...]] = {
    "sex": (*SEX_LABELS.values(), MISSING_CATEGORY),
    "place": (*JRA_PLACE_CODES.values(), MISSING_CATEGORY),
    "surface": (SURFACE_TURF, SURFACE_DIRT, "障害", MISSING_CATEGORY),
    "race_class": tuple(
        [label for condition in CONDITION_LABELS.values()
         for label in (condition, *(f"{condition}/{grade}" for grade in GRADE_LABELS.values()))] + [MISSING_CATEGORY]
    ),
    "age_condition": (*RACE_TYPE_LABELS.values(), MISSING_CATEGORY),
    "track_condition": TRACK_CONDITION_CATEGORIES,
    "prev_track_condition": TRACK_CONDITION_CATEGORIES,
}


@dataclass(frozen=True)
class FeatureSpecV2:
    """説明変数の定義。current_sources は当該レースの元列、history_sources は前日までの過去走の元列。"""

    name: str
    kind: str  # "numeric" / "categorical"
    group: str  # "v1" / "track" / "jockey"
    current_sources: tuple[str, ...]
    history_sources: tuple[str, ...]
    description: str


def _v1_specs() -> tuple[FeatureSpecV2, ...]:
    return tuple(
        FeatureSpecV2(s.name, s.kind, "v1", s.sources if s.origin == "current_race" else (),
                      s.sources if s.origin == "history" else (), s.description)
        for s in FEATURE_SPECS
    )


_TRACK_NOW = ("jv_races.surface", "jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code")
_TRACK_PAST = ("jv_races.surface", "jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code",
               "jv_runner_results.abnormal_code")
_WIN = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")

TRACK_SPECS: tuple[FeatureSpecV2, ...] = (
    FeatureSpecV2("track_condition", "categorical", "track", _TRACK_NOW, (),
                  "今回の馬場状態（芝は芝、ダートはダートの状態。良/稍重/重/不良/欠損）"),
    FeatureSpecV2("track_is_good", "numeric", "track", _TRACK_NOW, (), "今回が良馬場（欠損は0）"),
    FeatureSpecV2("track_is_heavy", "numeric", "track", _TRACK_NOW, (), "今回が道悪（稍重・重・不良。欠損は0）"),
    FeatureSpecV2("flag_track_condition_missing", "numeric", "track", _TRACK_NOW, (), "今回の馬場状態の欠損フラグ（未発表を含む）"),
    FeatureSpecV2("prev_track_condition", "categorical", "track", (), _TRACK_PAST,
                  "前走（前日までの直近の出走）の馬場状態（前走なし・不明は欠損）"),
    FeatureSpecV2("track_same_as_prev", "numeric", "track", _TRACK_NOW, _TRACK_PAST,
                  "今回と前走の馬場状態が同じ（どちらかが欠損なら欠損）"),
    FeatureSpecV2("track_goodness_changed", "numeric", "track", _TRACK_NOW, _TRACK_PAST,
                  "今回と前走で良馬場⇔道悪が変わった（どちらかが欠損なら欠損）"),
    FeatureSpecV2("same_track_starts", "numeric", "track", _TRACK_NOW, _TRACK_PAST,
                  "同じ芝ダート・同じ馬場状態での過去出走数（2017年以降・前日まで）"),
    FeatureSpecV2("same_track_win_rate", "numeric", "track", _TRACK_NOW, (*_TRACK_PAST, *_WIN),
                  "同じ芝ダート・同じ馬場状態の平滑化勝率（芝ダート別の365日基準勝率へ平滑化）"),
    FeatureSpecV2("same_track_finish_ratio_mean", "numeric", "track", _TRACK_NOW, (*_TRACK_PAST, *_WIN),
                  "同じ芝ダート・同じ馬場状態での平均着順比率（有効な着順が無ければ欠損）"),
    FeatureSpecV2("heavy_track_starts", "numeric", "track", (), _TRACK_PAST, "道悪（稍重・重・不良）での過去出走数"),
    FeatureSpecV2("heavy_track_win_rate", "numeric", "track", (), (*_TRACK_PAST, *_WIN),
                  "道悪での平滑化勝率（全体の365日基準勝率へ平滑化）"),
    FeatureSpecV2("flag_no_track_history", "numeric", "track", (), _TRACK_PAST,
                  "馬場状態が分かる過去出走が無いフラグ"),
)

_JOCKEY = ("jv_runners.jockey_code",)
_JOCKEY_PAST = ("jv_runners.jockey_code", *_WIN)


def _jockey_spec(name: str, current: tuple[str, ...], description: str) -> FeatureSpecV2:
    return FeatureSpecV2(name, "numeric", "jockey", (*_JOCKEY, *current), (*_JOCKEY_PAST, *current), description)


JOCKEY_SPECS: tuple[FeatureSpecV2, ...] = (
    _jockey_spec("jockey_place_starts_365d", ("jv_races.place_code",), "騎手×競馬場の過去365日出走数"),
    _jockey_spec("jockey_place_win_rate_365d", ("jv_races.place_code",), "騎手×競馬場の過去365日平滑化勝率（騎手全体の率へ平滑化）"),
    _jockey_spec("jockey_surface_starts_365d", ("jv_races.surface",), "騎手×芝ダートの過去365日出走数"),
    _jockey_spec("jockey_surface_win_rate_365d", ("jv_races.surface",), "騎手×芝ダートの過去365日平滑化勝率"),
    _jockey_spec("jockey_distance_starts_365d", ("jv_races.distance_m",), "騎手×距離帯の過去365日出走数"),
    _jockey_spec("jockey_distance_win_rate_365d", ("jv_races.distance_m",), "騎手×距離帯の過去365日平滑化勝率"),
    _jockey_spec("jockey_class_starts_365d", ("jv_races.condition_code_youngest", "jv_races.grade_code"),
                 "騎手×クラス区分の過去365日出走数"),
    _jockey_spec("jockey_class_win_rate_365d", ("jv_races.condition_code_youngest", "jv_races.grade_code"),
                 "騎手×クラス区分の過去365日平滑化勝率"),
    _jockey_spec("jockey_horse_starts", ("jv_runners.horse_id",), "騎手×対象馬の2017年以降の出走数（前日まで）"),
    _jockey_spec("jockey_horse_win_rate", ("jv_runners.horse_id",), "騎手×対象馬の平滑化勝率（騎手全体の率へ平滑化）"),
    _jockey_spec("jockey_trainer_starts", ("jv_runners.trainer_code",), "騎手×調教師の2017年以降の出走数（前日まで）"),
    _jockey_spec("jockey_trainer_win_rate", ("jv_runners.trainer_code",), "騎手×調教師の平滑化勝率（騎手全体の率へ平滑化）"),
)

FEATURE_SPECS_V2: tuple[FeatureSpecV2, ...] = (*_v1_specs(), *TRACK_SPECS, *JOCKEY_SPECS)
FEATURE_NAMES_V2: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V2)
TRACK_FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in TRACK_SPECS)
JOCKEY_FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in JOCKEY_SPECS)
FEATURE_SPECS_V2_NOTRACK: tuple[FeatureSpecV2, ...] = tuple(s for s in FEATURE_SPECS_V2 if s.group != "track")
# 当該レースの馬場状態によって値が変わる特徴量（実データの摂動検査で、これ以外が変わらないことを確かめる）
TRACK_CURRENT_DEPENDENT: tuple[str, ...] = tuple(s.name for s in TRACK_SPECS if s.current_sources)

SOURCE_COLUMNS_V2_EXTRA: tuple[str, ...] = ("trainer_code", "turf_condition_code", "dirt_condition_code")


# ---- 検査 ------------------------------------------------------------------------------------------------


def validate_feature_specs_v2(specs: tuple[FeatureSpecV2, ...] = FEATURE_SPECS_V2) -> None:
    """元列の判明時点を検査する。

    - 表は判明時点の分類に登録済みであること
    - 当該レースの元列は pre_race か、許可リスト（RA の芝・ダート馬場状態の2列）だけ。それ以外の historical_result
      （天候・出走頭数・入線頭数・着順など）や race_day・market・settlement などは LeakageError
    - 過去走の元列は pre_race / historical_result だけ
    """
    names = [s.name for s in specs]
    if len(names) != len(set(names)):
        raise KeibaAIError("特徴量の名前が重複しています。")
    for spec in specs:
        _check_name(spec.name)
        if spec.kind not in ("numeric", "categorical"):
            raise KeibaAIError(f"特徴量「{spec.name}」の種類が不正です: {spec.kind}")
        for source in spec.current_sources:
            timing = _timing(spec.name, source)
            if timing not in CURRENT_RACE_FEATURE_TIMINGS and source not in CURRENT_RACE_RESULT_ALLOWLIST:
                raise LeakageError(
                    f"説明変数「{spec.name}」が、判明時点「{timing}」の列「{source}」を当該レースに使っています。",
                    "当該レースに使える historical_result の列は RA の芝・ダート馬場状態（許可リスト）の2列だけです。",
                )
        for source in spec.history_sources:
            timing = _timing(spec.name, source)
            if timing not in HISTORY_FEATURE_TIMINGS:
                raise LeakageError(f"説明変数「{spec.name}」が、判明時点「{timing}」の列「{source}」を過去走の集計に使っています。")


def _timing(name: str, source: str) -> str:
    table, column = source.split(".")
    timing = column_timing(table, column)
    if timing is None:
        raise LeakageError(f"説明変数「{name}」の元列「{source}」の表が、判明時点の分類に登録されていません。")
    return timing


def assert_model_columns_v2(columns: list[str] | tuple[str, ...] | pd.Index, feature_names: tuple[str, ...]) -> None:
    """モデルに渡す列が、その特徴量セットの登録済み説明変数と完全に一致することを確認する。"""
    for column in columns:
        _check_name(str(column))
    if list(map(str, columns)) != list(feature_names):
        unknown = sorted(set(map(str, columns)) - set(feature_names))
        missing = sorted(set(feature_names) - set(map(str, columns)))
        raise LeakageError(
            f"特徴量セットと一致しない説明変数です（未登録: {', '.join(unknown) or 'なし'} / 不足: {', '.join(missing) or 'なし'}）。"
        )


def specs_payload(version: str, specs: tuple[FeatureSpecV2, ...]) -> dict[str, object]:
    return {
        "feature_set_version": version,
        "base_feature_set_version": V1_FEATURE_SET_VERSION,
        "features": [asdict(s) for s in specs],
        "current_race_result_allowlist": sorted(CURRENT_RACE_RESULT_ALLOWLIST),
        "track_condition_labels": TRACK_CONDITION_LABELS,
        "distance_band_edges": list(DISTANCE_BAND_EDGES),
        "class_bucket_by_condition": CLASS_BUCKET_BY_CONDITION,
        "graded_codes": sorted(GRADED_CODES),
        "shrink_prior_starts": SHRINK_PRIOR_STARTS,
        "jockey_window_days": JOCKEY_WINDOW_DAYS,
        "history_start": HISTORY_START,
        "fixed_categories": {k: list(v) for k, v in FIXED_CATEGORIES.items()},
    }


def definition_sha256(version: str, specs: tuple[FeatureSpecV2, ...]) -> str:
    payload = specs_payload(version, specs)
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


# ---- 変換 ------------------------------------------------------------------------------------------------


def normalize_track_code(value: object) -> str:
    """馬場状態コード → "1"〜"4"。それ以外（0・空・未発表・不明）は ""（欠損）。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.isdigit() and len(text) <= 2:
        text = str(int(text))
    return text if text in TRACK_CONDITION_LABELS else ""


def track_label(code: str) -> str:
    return TRACK_CONDITION_LABELS.get(normalize_track_code(code), TRACK_MISSING_LABEL)


def resolve_track_condition_codes(surface: pd.Series, turf: pd.Series, dirt: pd.Series) -> pd.Series:
    """芝のレースは芝の馬場状態、ダートのレースはダートの馬場状態を使う（障害など他は欠損）。値は "1"〜"4" か ""。"""
    surface_text = _text(surface)
    turf_code = turf.map(normalize_track_code) if len(turf) else turf.astype(object)
    dirt_code = dirt.map(normalize_track_code) if len(dirt) else dirt.astype(object)
    resolved = pd.Series("", index=surface.index, dtype=object)
    resolved = resolved.where(surface_text != SURFACE_TURF, turf_code)
    resolved = resolved.where(surface_text != SURFACE_DIRT, dirt_code)
    return resolved.fillna("").astype(object)


def distance_band(distance: pd.Series) -> pd.Series:
    values = pd.to_numeric(distance, errors="coerce").to_numpy(dtype=float)
    index = np.searchsorted(np.asarray(DISTANCE_BAND_EDGES, dtype=float), values, side="left")
    labels = np.asarray(DISTANCE_BAND_LABELS, dtype=object)[np.clip(index, 0, len(DISTANCE_BAND_LABELS) - 1)]
    return pd.Series(np.where(np.isnan(values), "", labels), index=distance.index, dtype=object)


def class_bucket(condition_code: pd.Series, grade_code: pd.Series) -> pd.Series:
    condition = _text(condition_code)
    grade = _text(grade_code)
    bucket = condition.map(lambda c: CLASS_BUCKET_BY_CONDITION.get(c, CLASS_BUCKET_OTHER))
    return bucket.where(~grade.isin(GRADED_CODES), CLASS_BUCKET_GRADED).astype(object)


# ---- 集計の部品 ------------------------------------------------------------------------------------------


def _keyed_before(
    query_key: np.ndarray, query_day: np.ndarray, event_key: np.ndarray, event_day: np.ndarray,
    values: dict[str, np.ndarray], window_days: int | None,
) -> dict[str, np.ndarray]:
    """キー×日で集約した値の累積和から、各クエリの [day-window, day) の合計（window=None なら day より前すべて）。

    同じ日（day）のイベントは含めない（merge_asof の allow_exact_matches=False）。
    """
    names = list(values)
    if len(event_key) == 0:
        return {name: np.zeros(len(query_key)) for name in names}
    events = (
        pd.DataFrame({"key": event_key, "day": event_day, **values})
        .groupby(["key", "day"], as_index=False, sort=True)[names].sum()
    )
    grouped = events.groupby("key", sort=False)
    for name in names:
        events[name] = grouped[name].cumsum().astype(float)
    until = _cumulative_before(pd.DataFrame({"key": query_key, "day": query_day}), events, ["key"], names).fillna(0.0)
    result = {name: until[name].to_numpy(dtype=float) for name in names}
    if window_days is not None:
        before = _cumulative_before(pd.DataFrame({"key": query_key, "day": query_day - window_days}), events, ["key"],
                                    names).fillna(0.0)
        for name in names:
            result[name] = result[name] - before[name].to_numpy(dtype=float)
    return result


def _join(*parts: pd.Series) -> np.ndarray:
    joined = parts[0].astype(str)
    for part in parts[1:]:
        joined = joined + "|" + part.astype(str)
    return joined.to_numpy(dtype=object)


# ---- 特徴量の作成 ----------------------------------------------------------------------------------------


def build_features_v2(source: pd.DataFrame) -> pd.DataFrame:
    """1行=1頭の材料から、キー列＋ jv-features-v2 の説明変数の表を作る（行の順番・index は入力と同じ）。

    v1 の26特徴量は build_production_features（v1 のまま）で作り、追加の特徴量をこの関数で作る。
    材料には v1 の列に加えて trainer_code・turf_condition_code・dirt_condition_code が必要。
    対象行の過去走・騎手の値は、自分より前の日付の行の結果だけで決まる。当該行の馬場状態は、その行の
    turf/dirt_condition_code（学習では RA、予測では発走前の WE から入れた値）だけから決まる。
    """
    validate_feature_specs_v2()
    missing = [c for c in SOURCE_COLUMNS_V2_EXTRA if c not in source]
    if missing:
        raise KeibaAIError(f"jv-features-v2 の作成に必要な列がありません: {', '.join(missing)}")
    v1 = build_production_features(source)
    src = source.reset_index(drop=True)
    n = len(src)
    day = _day_numbers(src["race_date"])
    horse = _text(src["horse_id"])
    race = _text(src["race_id"])
    surface = _text(src["surface"])
    status = row_status(src)
    started = status.started.to_numpy()
    win = status.win.astype(float).to_numpy()
    position = pd.to_numeric(src["finish_position"], errors="coerce").astype(float)
    starters = status.started.groupby(race).transform("sum")
    finish_ratio = ((position - 1) / (starters - 1)).where(status.valid_finish & (starters >= 2)).to_numpy(dtype=float)
    ratio_known = ~np.isnan(finish_ratio)

    track = resolve_track_condition_codes(src["surface"], src["turf_condition_code"], src["dirt_condition_code"])
    track_known = (track != "").to_numpy()
    out: dict[str, object] = {}

    # 基準勝率（前日までの365日）: 全体 / 芝ダート別
    base = _keyed_before(np.full(n, "all", dtype=object), day, np.full(int(started.sum()), "all", dtype=object),
                         day[started], {"s": np.ones(int(started.sum())), "w": win[started]}, JOCKEY_WINDOW_DAYS)
    with np.errstate(divide="ignore", invalid="ignore"):
        base_rate = np.where(base["s"] > 0, base["w"] / base["s"], np.nan)
    surface_arr = surface.to_numpy(dtype=object)
    surf = _keyed_before(surface_arr, day, surface_arr[started], day[started],
                         {"s": np.ones(int(started.sum())), "w": win[started]}, JOCKEY_WINDOW_DAYS)
    with np.errstate(divide="ignore", invalid="ignore"):
        surface_rate = np.where(surf["s"] > 0, surf["w"] / surf["s"], base_rate)

    # ---- 馬場 ----
    current_label = track.map(lambda c: TRACK_CONDITION_LABELS.get(c, TRACK_MISSING_LABEL))
    out["track_condition"] = current_label.astype(object).to_numpy()
    out["track_is_good"] = (track == GOOD_TRACK_CODE).astype(float).to_numpy()
    out["track_is_heavy"] = track.isin(HEAVY_TRACK_CODES).astype(float).to_numpy()
    out["flag_track_condition_missing"] = (~track_known).astype(float)

    horse_arr = horse.to_numpy(dtype=object)
    track_arr = track.to_numpy(dtype=object)
    events = pd.DataFrame({"horse_id": horse_arr[started], "day": day[started], "race_id": race.to_numpy()[started],
                           "track": track_arr[started]}).sort_values(["horse_id", "day", "race_id"], kind="stable")
    prev = _cumulative_before(pd.DataFrame({"horse_id": horse_arr, "day": day}), events, ["horse_id"], ["track"])
    prev_track = prev["track"].fillna("").astype(str).to_numpy(dtype=object)
    prev_known = prev_track != ""
    out["prev_track_condition"] = np.array([TRACK_CONDITION_LABELS.get(c, TRACK_MISSING_LABEL) for c in prev_track], dtype=object)
    both = track_known & prev_known
    out["track_same_as_prev"] = np.where(both, (track_arr == prev_track).astype(float), np.nan)
    out["track_goodness_changed"] = np.where(
        both, ((track_arr == GOOD_TRACK_CODE) != (prev_track == GOOD_TRACK_CODE)).astype(float), np.nan)

    known_events = started & track_known
    same_key_events = _join(horse[known_events], surface[known_events], track[known_events])
    same = _keyed_before(
        _join(horse, surface, track), day, same_key_events, day[known_events],
        {"s": np.ones(int(known_events.sum())), "w": win[known_events],
         "rsum": np.where(ratio_known, finish_ratio, 0.0)[known_events], "rcnt": ratio_known[known_events].astype(float)},
        None,
    )
    same_starts = np.where(track_known, same["s"], 0.0)
    out["same_track_starts"] = same_starts
    out["same_track_win_rate"] = _shrunk_rate(np.where(track_known, same["w"], 0.0), same_starts, surface_rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["same_track_finish_ratio_mean"] = np.where(track_known & (same["rcnt"] > 0), same["rsum"] / same["rcnt"], np.nan)

    heavy_events = started & track.isin(HEAVY_TRACK_CODES).to_numpy()
    heavy = _keyed_before(horse_arr, day, horse_arr[heavy_events], day[heavy_events],
                          {"s": np.ones(int(heavy_events.sum())), "w": win[heavy_events]}, None)
    out["heavy_track_starts"] = heavy["s"]
    out["heavy_track_win_rate"] = _shrunk_rate(heavy["w"], heavy["s"], base_rate)
    known_history = _keyed_before(horse_arr, day, horse_arr[known_events], day[known_events],
                                  {"s": np.ones(int(known_events.sum()))}, None)
    out["flag_no_track_history"] = (known_history["s"] == 0).astype(float)

    # ---- 騎手（全体 → 騎手全体 → 組み合わせ の順に平滑化） ----
    jockey = _text(src["jockey_code"])
    known_jockey = (~jockey.isin(MISSING_JOCKEY_CODES)).to_numpy()
    jockey_arr = jockey.to_numpy(dtype=object)
    jockey_events = started & known_jockey
    ones = np.ones(int(jockey_events.sum()))
    overall = _keyed_before(jockey_arr, day, jockey_arr[jockey_events], day[jockey_events],
                            {"s": ones, "w": win[jockey_events]}, JOCKEY_WINDOW_DAYS)
    jockey_rate = np.where(known_jockey, _shrunk_rate(overall["w"], overall["s"], base_rate), np.nan)

    trainer = _text(src["trainer_code"])
    known_trainer = (~trainer.isin(MISSING_TRAINER_CODES)).to_numpy()
    combos: tuple[tuple[str, pd.Series, np.ndarray, int | None], ...] = (
        ("jockey_place", _text(src["place_code"]), np.ones(n, dtype=bool), JOCKEY_WINDOW_DAYS),
        ("jockey_surface", surface, np.ones(n, dtype=bool), JOCKEY_WINDOW_DAYS),
        ("jockey_distance", distance_band(src["distance_m"]), np.ones(n, dtype=bool), JOCKEY_WINDOW_DAYS),
        ("jockey_class", class_bucket(src["condition_code_youngest"], src["grade_code"]), np.ones(n, dtype=bool),
         JOCKEY_WINDOW_DAYS),
        ("jockey_horse", horse, np.ones(n, dtype=bool), None),
        ("jockey_trainer", trainer, known_trainer, None),
    )
    for prefix, other, other_known, window in combos:
        keys = _join(jockey, other)
        usable = jockey_events & other_known
        counts = _keyed_before(keys, day, keys[usable], day[usable],
                               {"s": np.ones(int(usable.sum())), "w": win[usable]}, window)
        valid_query = known_jockey & other_known
        starts = np.where(valid_query, counts["s"], 0.0)
        wins = np.where(valid_query, counts["w"], 0.0)
        suffix = "_365d" if window is not None else ""
        out[f"{prefix}_starts{suffix}"] = starts
        out[f"{prefix}_win_rate{suffix}"] = np.where(known_jockey, _shrunk_rate(wins, starts, jockey_rate), np.nan)

    extra = pd.DataFrame({name: out[name] for name in (*TRACK_FEATURE_NAMES, *JOCKEY_FEATURE_NAMES)})
    for name in ("track_condition", "prev_track_condition"):
        extra[name] = extra[name].astype(object)
    for name in extra.columns:
        if name not in ("track_condition", "prev_track_condition"):
            extra[name] = extra[name].astype(float)
    result = pd.concat([v1.reset_index(drop=True), extra], axis=1)
    result.index = source.index
    assert_model_columns_v2([c for c in result.columns if c not in ("race_id", "race_date", "horse_id", "horse_number")],
                            FEATURE_NAMES_V2)
    return result


V2_CATEGORICAL_FEATURES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V2 if s.kind == "categorical")
assert set(V1_CATEGORICAL_FEATURES) <= set(V2_CATEGORICAL_FEATURES)
assert V1_FEATURE_NAMES == FEATURE_NAMES_V2[: len(V1_FEATURE_NAMES)]
