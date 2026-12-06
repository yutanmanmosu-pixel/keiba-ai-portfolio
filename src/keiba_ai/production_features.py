"""本番用勝率モデルの説明変数（JV-Link 由来のデータだけで作る）。学習・検証・最終テスト・当日予測で同じ関数を使う。

未来情報の混入防止（仕様 7章）:
- 当該レースから使うのは出馬表の時点で分かる列だけ。判明時点は history_schema.column_timing が "pre_race" の列に限る
  （出走頭数・異常区分・馬体重などは別分類）。過去走の集計は pre_race / historical_result の列だけ（validate_feature_specs で検査）。
- 着順・上がり3F などレース後の値は、対象レースの「前日まで」の過去走からだけ集計する。同じ日の先行レースも使わない。
- 確定オッズ・人気・払戻は説明変数に入れない（評価・期待値の計算だけに使う）。当日馬体重・当日馬場も今回は使わない。

履歴の範囲: 中央10場のレース（新馬戦・障害戦の結果を含む。地方・海外・レース中止は含まない）のうち、
HISTORY_START（2017-01-01、履歴準備期間の開始）以降。これより前の走は数えないため、2018年初めの馬は履歴が短く出る。

計算量: 行ごとのSQLや二重ループは使わない。前走は merge_asof（馬ごとに「前日まで」の直近の出走）、
同条件成績は「出走 × 距離差200m以内の距離値」に展開した累積数、騎手・基準勝率は日別累積和の差で求める。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from keiba_ai.eligibility import FINISH_POSITION_CODES, REFUND_CODES, STARTED_WITHOUT_FINISH_CODES
from keiba_ai.errors import KeibaAIError, LeakageError
from keiba_ai.history_schema import (
    CURRENT_RACE_FEATURE_TIMINGS,
    HISTORY_FEATURE_TIMINGS,
    column_timing,
    race_exclusion_reason,
)
from keiba_ai.ids import JRA_PLACE_CODES
from keiba_ai.jvdata import SEX_LABELS

FEATURE_SET_VERSION = "jv-features-v1"
HISTORY_START = "2017-01-01"
SHRINK_PRIOR_STARTS = 20  # 少数標本対策: (勝数 + 20×基準勝率) / (出走数 + 20)
JOCKEY_WINDOW_DAYS = 365
SAME_CONDITION_DISTANCE_M = 200
MISSING_CATEGORY = "(欠損)"
MISSING_JOCKEY_CODES = frozenset({"", "00000"})

# コード表 2007 競走条件コード / 2003 グレードコード / 2005 競走種別コード（表示用の名前。値の判定はコードで行う）
CONDITION_LABELS: dict[str, str] = {
    "005": "1勝クラス", "010": "2勝クラス", "016": "3勝クラス", "701": "新馬", "702": "未出走", "703": "未勝利",
    "999": "オープン",
}
GRADE_LABELS: dict[str, str] = {
    "A": "G1", "B": "G2", "C": "G3", "D": "重賞", "F": "J・G1", "G": "J・G2", "H": "J・G3", "L": "リステッド",
}  # E（重賞以外の特別競走）と空白（一般競走）はクラスを変えないので付けない
RACE_TYPE_LABELS: dict[str, str] = {
    "11": "2歳", "12": "3歳", "13": "3歳以上", "14": "4歳以上", "18": "障害3歳以上", "19": "障害4歳以上",
}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: Literal["numeric", "categorical"]
    origin: Literal["current_race", "history"]
    sources: tuple[str, ...]  # "表.列"。current_race は出走前の表の列だけ
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    # 当該レース（出馬表の時点で分かる値）
    FeatureSpec("age", "numeric", "current_race", ("jv_runners.age",), "年齢"),
    FeatureSpec("sex", "categorical", "current_race", ("jv_runners.sex_code",), "性別"),
    FeatureSpec("carried_weight", "numeric", "current_race", ("jv_runners.carried_weight",), "斤量"),
    FeatureSpec("frame_number", "numeric", "current_race", ("jv_runners.frame_number",), "枠番"),
    FeatureSpec("field_size", "numeric", "current_race", ("jv_races.registered_count",), "登録頭数"),
    FeatureSpec("place", "categorical", "current_race", ("jv_races.place_code",), "競馬場"),
    FeatureSpec("surface", "categorical", "current_race", ("jv_races.surface",), "芝ダート"),
    FeatureSpec("distance_m", "numeric", "current_race", ("jv_races.distance_m",), "距離"),
    FeatureSpec("race_class", "categorical", "current_race",
                ("jv_races.condition_code_youngest", "jv_races.grade_code"), "クラス（競走条件・グレード）"),
    FeatureSpec("age_condition", "categorical", "current_race", ("jv_races.race_type_code",), "年齢条件（競走種別）"),
    # 過去走（対象レースの前日まで）
    FeatureSpec("career_starts", "numeric", "history", ("jv_runner_results.abnormal_code",),
                "過去出走数（2017年以降・前日まで。取消・除外は数えない）"),
    FeatureSpec("prev_finish_ratio", "numeric", "history",
                ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code"),
                "前走着順比率 =(着順-1)/(出走頭数-1)。前走が中止・失格なら欠損"),
    FeatureSpec("last3_finish_ratio_mean", "numeric", "history", ("jv_runner_results.finish_position",),
                "直近3走の着順比率平均（有効な着順だけ）"),
    FeatureSpec("last3_valid_count", "numeric", "history", ("jv_runner_results.finish_position",),
                "直近3走のうち有効な着順の数"),
    FeatureSpec("days_since_prev", "numeric", "history", ("jv_races.race_date",), "前走からの日数"),
    FeatureSpec("prev_distance_diff", "numeric", "history", ("jv_races.distance_m",), "前走との距離差(m)"),
    FeatureSpec("prev_surface_changed", "numeric", "history", ("jv_races.surface",), "芝ダート変更フラグ"),
    FeatureSpec("prev_last3f_rank_ratio", "numeric", "history", ("jv_runner_results.last_3f_raw",),
                "前走上がり3Fのレース内順位比率（同順位は平均順位）"),
    FeatureSpec("same_cond_starts", "numeric", "history", ("jv_races.surface", "jv_races.distance_m"),
                "同じ芝ダート・距離差200m以内の過去出走数"),
    FeatureSpec("same_cond_win_rate", "numeric", "history", ("jv_runner_results.finish_position",),
                "同条件の平滑化勝率"),
    FeatureSpec("jockey_starts_365d", "numeric", "history", ("jv_runners.jockey_code",), "騎手の過去365日の出走数"),
    FeatureSpec("jockey_win_rate_365d", "numeric", "history", ("jv_runner_results.finish_position",),
                "騎手の過去365日の平滑化勝率"),
    FeatureSpec("flag_no_history", "numeric", "history", (), "過去出走なしフラグ"),
    FeatureSpec("flag_prev_not_finished", "numeric", "history", ("jv_runner_results.abnormal_code",),
                "前走が競走中止・失格フラグ"),
    FeatureSpec("flag_prev_last3f_missing", "numeric", "history", ("jv_runner_results.last_3f_raw",),
                "前走上がり順位の欠損フラグ"),
    FeatureSpec("flag_jockey_no_history", "numeric", "history", ("jv_runners.jockey_code",),
                "騎手の過去365日成績なし（騎手未定を含む）フラグ"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS)
NUMERIC_FEATURES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS if s.kind == "numeric")
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS if s.kind == "categorical")
KEY_COLUMNS: tuple[str, ...] = ("race_id", "race_date", "horse_id", "horse_number")

# モデルの入力に現れてはいけない列（レース後の値・市場の値・精算の値）
FORBIDDEN_MODEL_COLUMNS: frozenset[str] = frozenset({
    "target", "finish_position", "finish_position_raw", "arrival_position_raw", "result_abnormal_code",
    "card_abnormal_code", "abnormal_code", "run_time_raw", "last_3f_raw", "last_4f_raw", "time_diff_raw",
    "final_win_odds", "final_popularity", "win_odds", "popularity", "win_payout_yen", "payout_yen",
    "starters_count", "body_weight_raw", "weather_code", "turf_condition_code", "dirt_condition_code",
})
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = ("odds", "popularity", "payout")

SOURCE_TEXT_COLUMNS: tuple[str, ...] = (
    "race_id", "race_date", "race_key", "place_code", "race_number", "race_data_kubun", "track_code", "surface",
    "grade_code", "race_type_code", "condition_code_2yo", "condition_code_3yo", "condition_code_4yo",
    "condition_code_5up", "condition_code_youngest", "horse_id", "horse_number", "horse_name", "frame_number",
    "sex_code", "jockey_code", "card_abnormal_code", "card_fetched_at", "race_fetched_at", "result_abnormal_code",
    "last_3f_raw",
)

_SOURCE_SQL = """
SELECT
    ra.race_id, ra.race_date, ra.race_key, ra.place_code, ra.race_number, ra.data_kubun AS race_data_kubun,
    ra.track_code, ra.surface, ra.distance_m, ra.registered_count, ra.grade_code, ra.race_type_code,
    ra.condition_code_2yo, ra.condition_code_3yo, ra.condition_code_4yo, ra.condition_code_5up,
    ra.condition_code_youngest, ra.fetched_at AS race_fetched_at,
    ru.horse_id, ru.horse_number, ru.horse_name, ru.frame_number, ru.sex_code, ru.age, ru.carried_weight,
    ru.jockey_code, ru.abnormal_code AS card_abnormal_code, ru.fetched_at AS card_fetched_at,
    re.abnormal_code AS result_abnormal_code, re.finish_position, re.last_3f_raw,
    fo.win_odds AS final_win_odds, fo.popularity AS final_popularity,
    pw.payout_yen AS win_payout_yen, pr.race_id IS NOT NULL AS has_payout
FROM jv_runners ru
JOIN jv_races ra ON ra.race_id = ru.race_id
LEFT JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id
LEFT JOIN jv_final_win_odds fo ON fo.race_id = ru.race_id AND fo.horse_id = ru.horse_id
LEFT JOIN jv_payouts pw ON pw.race_id = ru.race_id AND pw.bet_type = 'win' AND pw.selection = ru.horse_number
LEFT JOIN jv_payout_races pr ON pr.race_id = ru.race_id
WHERE ra.race_date BETWEEN ? AND ?
  AND ra.place_code IN ({places})
  AND ra.data_kubun NOT IN ('0', '9', 'A', 'B')
  {extra}
ORDER BY ra.race_date, ra.race_id, ru.horse_number, ru.horse_id
"""


def load_feature_source(
    conn: sqlite3.Connection, from_date: str, to_date: str, race_ids: list[str] | None = None
) -> pd.DataFrame:
    """特徴量の材料（1行=1頭）。当該レースの出走前の列、結果、確定オッズ、HR 単勝払戻を1回のSQLで読む。

    結果・オッズ・払戻の列は、ラベル・評価・過去走の集計にだけ使い、当該レースの説明変数には入らない。
    race_ids を渡すと、その期間のうち指定レースだけを読む（予測対象の出馬表）。
    """
    places = ",".join(f"'{code}'" for code in JRA_PLACE_CODES)
    params: list[object] = [from_date, to_date]
    extra = ""
    if race_ids is not None:
        extra = f"AND ra.race_id IN ({','.join('?' for _ in race_ids)})"
        params += race_ids
    return pd.read_sql_query(
        _SOURCE_SQL.format(places=places, extra=extra), conn, params=params,
        dtype={c: "object" for c in SOURCE_TEXT_COLUMNS},
    )


# ---- 判定・検査 ------------------------------------------------------------------------------------------


def validate_feature_specs(specs: tuple[FeatureSpec, ...] = FEATURE_SPECS) -> None:
    """説明変数の元列の判明時点を検査する（history_schema の TABLE_TIMING / COLUMN_TIMING）。

    - 元列の表は、すべて判明時点の分類に登録済みであること（未登録の表は使えない）
    - 当該レース（current_race）の元列は pre_race の列だけ
    - 過去走（history）の元列は pre_race か historical_result の列だけ。市場（オッズ・人気）・払戻・モデル出力・
      当日発表・管理情報は、どちらにも使えない
    - 説明変数の名前に禁止名（着順・オッズ・払戻など）を含まない
    """
    for spec in specs:
        _check_name(spec.name)
        allowed = CURRENT_RACE_FEATURE_TIMINGS if spec.origin == "current_race" else HISTORY_FEATURE_TIMINGS
        for source in spec.sources:
            table, column = source.split(".")
            timing = column_timing(table, column)
            if timing is None:
                raise LeakageError(f"説明変数「{spec.name}」の元列「{source}」の表が、判明時点の分類に登録されていません。")
            if timing not in allowed:
                where = "当該レース" if spec.origin == "current_race" else "過去走の集計"
                raise LeakageError(f"説明変数「{spec.name}」が、判明時点「{timing}」の列「{source}」を{where}に使っています。")


def _check_name(name: str) -> None:
    if name in FORBIDDEN_MODEL_COLUMNS or any(s in name.lower() for s in FORBIDDEN_SUBSTRINGS):
        raise LeakageError(
            f"レース後の値・オッズ・払戻「{name}」は説明変数に使えません。",
            "勝率モデルには出馬表時点の情報と前日までの成績だけを入れてください。",
        )


def assert_model_columns(columns: list[str] | tuple[str, ...] | pd.Index) -> None:
    """モデルに渡す列が、登録済みの説明変数だけであることを確認する（学習直前・予測直前に呼ぶ）。"""
    for column in columns:
        _check_name(str(column))
    unknown = [str(c) for c in columns if c not in FEATURE_NAMES]
    if unknown or len(columns) != len(FEATURE_NAMES):
        raise LeakageError(
            f"登録されていない説明変数、または不足があります: {', '.join(unknown) or '不足'}",
            "新しい説明変数は production_features.py の FEATURE_SPECS に判明時点とあわせて登録してください。",
        )


@dataclass(frozen=True)
class RowStatus:
    """結果の異常区分と確定着順から作る行の状態（eligibility.py の関数と同じ判定をベクトルで行う）。"""

    has_result: pd.Series
    refund: pd.Series  # 取消・除外（1〜3）
    started: pd.Series  # 実際に出走（0・6・7で着順あり、または4・5）= 学習行
    valid_finish: pd.Series  # 有効な完走着順（0・6・7で着順1以上）
    win: pd.Series


def row_status(source: pd.DataFrame) -> RowStatus:
    code = source["result_abnormal_code"].fillna("").astype(str).str.strip()
    position = pd.to_numeric(source["finish_position"], errors="coerce")
    valid = code.isin(FINISH_POSITION_CODES) & (position >= 1)
    started = code.isin(STARTED_WITHOUT_FINISH_CODES) | valid
    return RowStatus(
        has_result=source["result_abnormal_code"].notna(),
        refund=code.isin(REFUND_CODES),
        started=started,
        valid_finish=valid,
        win=valid & (position == 1),
    )


# ---- 特徴量の作成 ----------------------------------------------------------------------------------------


def _day_numbers(race_dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(race_dates, format="%Y-%m-%d").to_numpy("datetime64[D]").astype(np.int64)


def _text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _category(values: pd.Series) -> pd.Series:
    text = _text(values)
    return text.where(text != "", MISSING_CATEGORY).astype(object)


def _shrunk_rate(wins: np.ndarray, starts: np.ndarray, base: np.ndarray) -> np.ndarray:
    return (wins + SHRINK_PRIOR_STARTS * base) / (starts + SHRINK_PRIOR_STARTS)


def _cumulative_before(
    queries: pd.DataFrame, events: pd.DataFrame, by: list[str], value_columns: list[str]
) -> pd.DataFrame:
    """各クエリ行（day）について、同じ by の events のうち day が厳密に小さい最後の行の値を返す（行は queries の順）。"""
    left = queries.assign(_order=np.arange(len(queries))).sort_values("day", kind="stable")
    right = events.sort_values("day", kind="stable")[[*by, "day", *value_columns]]
    merged = pd.merge_asof(left, right, on="day", by=by, allow_exact_matches=False, direction="backward")
    return merged.sort_values("_order", kind="stable").reset_index(drop=True)[value_columns]


def build_production_features(source: pd.DataFrame) -> pd.DataFrame:
    """1行=1頭の材料から、キー列＋説明変数の表を作る（行の順番・index は入力と同じ）。

    材料には、予測・学習の対象行と、それより前の過去走の行を一緒に入れる。対象行の値は、自分より前の日付の行の
    結果だけで決まる（同じ日・後の日の結果、オッズ、払戻を変えても変わらない。tests/test_production_features.py）。
    """
    validate_feature_specs()
    missing = [c for c in ("race_id", "race_date", "horse_id", "horse_number", "surface", "distance_m",
                           "result_abnormal_code", "finish_position", "last_3f_raw", "jockey_code") if c not in source]
    if missing:
        raise KeibaAIError(f"特徴量の作成に必要な列がありません: {', '.join(missing)}")
    src = source.reset_index(drop=True)
    n = len(src)
    day = _day_numbers(src["race_date"])
    horse = _text(src["horse_id"])
    race = _text(src["race_id"])
    distance = pd.to_numeric(src["distance_m"], errors="coerce").astype(float)
    surface = _text(src["surface"])
    status = row_status(src)
    position = pd.to_numeric(src["finish_position"], errors="coerce").astype(float)

    # レース内の値（そのレースより後の日付の対象行の履歴としてだけ使われる）
    starters = status.started.groupby(race).transform("sum")
    finish_ratio = ((position - 1) / (starters - 1)).where(status.valid_finish & (starters >= 2))
    last3f = pd.to_numeric(_text(src["last_3f_raw"]), errors="coerce")
    last3f = last3f.where(status.valid_finish & (last3f > 0) & (last3f < 999))
    l3f_rank = last3f.groupby(race).rank(method="average")
    l3f_count = last3f.groupby(race).transform("count")
    l3f_ratio = ((l3f_rank - 1) / (l3f_count - 1)).where(l3f_count >= 2)

    out: dict[str, np.ndarray] = {}

    # 基準勝率: 対象日の前日までの365日間の全出走（中止・失格は負け）
    started_days = pd.DataFrame({"day": day[status.started], "win": status.win[status.started].astype(float)})
    daily = started_days.groupby("day")["win"].agg(["size", "sum"]).sort_index()
    cum_starts = np.concatenate(([0.0], daily["size"].cumsum().to_numpy(dtype=float)))
    cum_wins = np.concatenate(([0.0], daily["sum"].cumsum().to_numpy(dtype=float)))
    days_index = daily.index.to_numpy()
    hi = np.searchsorted(days_index, day, side="left")
    lo = np.searchsorted(days_index, day - JOCKEY_WINDOW_DAYS, side="left")
    base_starts = cum_starts[hi] - cum_starts[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        base_rate = np.where(base_starts > 0, (cum_wins[hi] - cum_wins[lo]) / base_starts, np.nan)

    # 馬の過去走（出走した走だけ）。前走 = 前日までの直近の出走
    events = pd.DataFrame({
        "horse_id": horse, "day": day, "race_id": race, "distance": distance, "surface": surface,
        "ratio": finish_ratio, "l3f_ratio": l3f_ratio, "finished": status.valid_finish.astype(float),
        "win": status.win.astype(float),
    })[status.started].sort_values(["horse_id", "day", "race_id"], kind="stable")
    by_horse = events.groupby("horse_id", sort=False)
    events["career_starts"] = by_horse.cumcount() + 1.0
    recent = np.column_stack([events["ratio"], by_horse["ratio"].shift(1), by_horse["ratio"].shift(2)]).astype(float)
    counts = (~np.isnan(recent)).sum(axis=1)
    events["last3_valid_count"] = counts.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        events["last3_mean"] = np.where(counts > 0, np.nansum(recent, axis=1) / counts, np.nan)
    events["prev_day"] = events["day"].astype(float)
    prev_columns = ["prev_day", "distance", "surface", "ratio", "l3f_ratio", "finished", "career_starts",
                    "last3_mean", "last3_valid_count"]
    prev = _cumulative_before(pd.DataFrame({"horse_id": horse, "day": day}), events, ["horse_id"], prev_columns)
    has_prev = prev["prev_day"].notna().to_numpy()
    out["career_starts"] = prev["career_starts"].fillna(0.0).to_numpy(dtype=float)
    out["prev_finish_ratio"] = prev["ratio"].to_numpy(dtype=float)
    out["last3_finish_ratio_mean"] = prev["last3_mean"].to_numpy(dtype=float)
    out["last3_valid_count"] = prev["last3_valid_count"].fillna(0.0).to_numpy(dtype=float)
    out["days_since_prev"] = day - prev["prev_day"].to_numpy(dtype=float)
    out["prev_distance_diff"] = distance.to_numpy() - prev["distance"].to_numpy(dtype=float)
    out["prev_surface_changed"] = np.where(has_prev, (prev["surface"].fillna("").to_numpy() != surface.to_numpy()), np.nan).astype(float)
    out["prev_last3f_rank_ratio"] = prev["l3f_ratio"].to_numpy(dtype=float)
    out["flag_no_history"] = (~has_prev).astype(float)
    out["flag_prev_not_finished"] = (has_prev & (prev["finished"].to_numpy() == 0)).astype(float)
    out["flag_prev_last3f_missing"] = np.isnan(out["prev_last3f_rank_ratio"]).astype(float)

    # 同条件（同じ芝ダート・距離差200m以内）: 各出走を、それに当てはまる距離値の数だけ複製して累積する
    distances = np.unique(distance.dropna().to_numpy())
    ev_distance = events["distance"].to_numpy(dtype=float)
    known = ~np.isnan(ev_distance)
    lo_idx = np.where(known, np.searchsorted(distances, ev_distance - SAME_CONDITION_DISTANCE_M, side="left"), 0)
    hi_idx = np.where(known, np.searchsorted(distances, ev_distance + SAME_CONDITION_DISTANCE_M, side="right"), 0)
    repeats = hi_idx - lo_idx
    rows = np.repeat(np.arange(len(events)), repeats)
    offsets = np.arange(len(rows)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    expanded = pd.DataFrame({
        "horse_id": events["horse_id"].to_numpy()[rows],
        "surface": events["surface"].to_numpy()[rows],
        "qdist": distances[np.repeat(lo_idx, repeats) + offsets] if len(rows) else np.array([], dtype=float),
        "day": events["day"].to_numpy()[rows],
        "win": events["win"].to_numpy()[rows],
    }).sort_values(["horse_id", "surface", "qdist", "day"], kind="stable")
    by_condition = expanded.groupby(["horse_id", "surface", "qdist"], sort=False)
    expanded["cond_starts"] = by_condition.cumcount() + 1.0
    expanded["cond_wins"] = by_condition["win"].cumsum()
    cond = _cumulative_before(
        pd.DataFrame({"horse_id": horse, "surface": surface, "qdist": distance, "day": day}),
        expanded, ["horse_id", "surface", "qdist"], ["cond_starts", "cond_wins"],
    )
    cond_starts = cond["cond_starts"].fillna(0.0).to_numpy(dtype=float)
    out["same_cond_starts"] = cond_starts
    out["same_cond_win_rate"] = _shrunk_rate(cond["cond_wins"].fillna(0.0).to_numpy(dtype=float), cond_starts, base_rate)

    # 騎手の過去365日（前日まで）: 騎手×日の累積から、[対象日-365, 対象日) の差を取る
    jockey = _text(src["jockey_code"])
    known_jockey = ~jockey.isin(MISSING_JOCKEY_CODES)
    jockey_days = (
        pd.DataFrame({"jockey": jockey, "day": day, "win": status.win.astype(float)})[status.started & known_jockey]
        .groupby(["jockey", "day"], as_index=False)["win"].agg(starts="size", wins="sum")
        .sort_values(["jockey", "day"], kind="stable")
    )
    by_jockey = jockey_days.groupby("jockey", sort=False)
    jockey_days["cum_starts"] = by_jockey["starts"].cumsum().astype(float)
    jockey_days["cum_wins"] = by_jockey["wins"].cumsum().astype(float)
    until_prev_day = _cumulative_before(pd.DataFrame({"jockey": jockey, "day": day}), jockey_days, ["jockey"],
                                        ["cum_starts", "cum_wins"]).fillna(0.0)
    before_window = _cumulative_before(pd.DataFrame({"jockey": jockey, "day": day - JOCKEY_WINDOW_DAYS}), jockey_days,
                                       ["jockey"], ["cum_starts", "cum_wins"]).fillna(0.0)
    j_starts = np.where(known_jockey, (until_prev_day["cum_starts"] - before_window["cum_starts"]).to_numpy(), 0.0)
    j_wins = np.where(known_jockey, (until_prev_day["cum_wins"] - before_window["cum_wins"]).to_numpy(), 0.0)
    out["jockey_starts_365d"] = j_starts
    out["jockey_win_rate_365d"] = np.where(known_jockey, _shrunk_rate(j_wins, j_starts, base_rate), np.nan)
    out["flag_jockey_no_history"] = (j_starts == 0).astype(float)

    # 当該レース（出馬表の時点で分かる値）
    out["age"] = pd.to_numeric(src["age"], errors="coerce").astype(float).to_numpy()
    out["carried_weight"] = pd.to_numeric(src["carried_weight"], errors="coerce").astype(float).to_numpy()
    frame_number = pd.to_numeric(src["frame_number"], errors="coerce").astype(float)
    out["frame_number"] = frame_number.where(frame_number >= 1).to_numpy()
    field_size = pd.to_numeric(src["registered_count"], errors="coerce").astype(float)
    out["field_size"] = field_size.where(field_size >= 1).to_numpy()
    out["distance_m"] = distance.to_numpy()

    features = pd.DataFrame({name: out[name] for name in NUMERIC_FEATURES})
    features["sex"] = _category(_text(src["sex_code"]).map(lambda c: SEX_LABELS.get(c, c)))
    features["place"] = _category(_text(src["place_code"]).map(lambda c: JRA_PLACE_CODES.get(c, c)))
    features["surface"] = _category(surface)
    condition = _text(src["condition_code_youngest"]).map(lambda c: CONDITION_LABELS.get(c, c))
    grade = _text(src["grade_code"]).map(lambda g: GRADE_LABELS.get(g, ""))
    features["race_class"] = _category(condition.where(grade == "", condition + "/" + grade))
    features["age_condition"] = _category(_text(src["race_type_code"]).map(lambda c: RACE_TYPE_LABELS.get(c, c)))

    keys = pd.DataFrame({"race_id": race, "race_date": _text(src["race_date"]), "horse_id": horse,
                         "horse_number": _text(src["horse_number"])})
    result = pd.concat([keys, features.loc[:, list(FEATURE_NAMES)]], axis=1)
    result.index = source.index
    assert_model_columns([c for c in result.columns if c not in KEY_COLUMNS])
    return result


# ---- 学習・評価用の表 --------------------------------------------------------------------------------------


EVAL_COLUMNS: tuple[str, ...] = (
    "place_code", "race_key", "surface_label", "target", "result_abnormal_code", "final_win_odds", "final_popularity",
    "win_payout_yen", "has_payout", "field_rows",
)


@dataclass
class ModelDataset:
    frame: pd.DataFrame  # KEY_COLUMNS + FEATURE_NAMES + EVAL_COLUMNS（評価列は説明変数に入らない）
    races_by_reason: dict[str, int] = field(default_factory=dict)
    rows_by_code: dict[str, int] = field(default_factory=dict)  # 学習から除外した行（異常区分）
    kept_abnormal_rows: dict[str, int] = field(default_factory=dict)  # 学習に残した0以外の行


def prepare_model_dataset(source: pd.DataFrame, features: pd.DataFrame, from_date: str, to_date: str) -> ModelDataset:
    """学習・評価に使う行を選び、目的変数（最終公式着順で1着なら1）と評価用の列を付ける。

    - 予測対象外のレース（新馬・障害・地方・海外・レース中止）は除く（history_schema.race_exclusion_reason）。
    - 取消・除外（異常区分1〜3）と未定義コードの行は除く。競走中止・失格（4・5）は目的変数0で残す。
    - 1着同着（または1着なし）のレースはレース単位で除く。回収率は HR の実払戻（win_payout_yen）で精算する。
    """
    in_period = (source["race_date"] >= from_date) & (source["race_date"] <= to_date)
    src = source[in_period]
    feats = features[in_period]
    status = row_status(src)

    races = src.drop_duplicates("race_id")
    reasons = {
        r.race_id: race_exclusion_reason(
            place_code=str(r.place_code), data_kubun=str(r.race_data_kubun), track_code=str(r.track_code or ""),
            condition_codes=(r.condition_code_2yo, r.condition_code_3yo, r.condition_code_4yo, r.condition_code_5up,
                             r.condition_code_youngest),
        )
        for r in races.itertuples(index=False)
    }
    race_reason = src["race_id"].map(reasons)
    no_result_races = set(src.loc[~status.has_result, "race_id"]) - set(src.loc[status.has_result, "race_id"])
    race_reason = race_reason.where(race_reason.notna() | ~src["race_id"].isin(no_result_races), "結果なし")
    target_race = race_reason.isna()

    code = _text(src["result_abnormal_code"])
    dataset_ok = target_race & status.started
    rows_by_code = code[target_race & ~status.started].value_counts().to_dict()
    kept_abnormal = code[dataset_ok & (code != "0")].value_counts().to_dict()

    winners = status.win[dataset_ok].groupby(src.loc[dataset_ok, "race_id"]).sum()
    sizes = dataset_ok[dataset_ok].groupby(src.loc[dataset_ok, "race_id"]).size()
    bad_races = {**{r: "対象馬が2頭未満" for r in sizes[sizes < 2].index},
                 **{r: "1着同着・1着なし" for r in winners[(winners != 1) & (sizes >= 2)].index}}
    race_reason = race_reason.where(race_reason.notna() | ~src["race_id"].isin(bad_races), src["race_id"].map(bad_races))
    keep = dataset_ok & race_reason.isna()

    frame = feats[keep].copy()
    kept = src[keep]
    frame["place_code"] = kept["place_code"].to_numpy()
    frame["race_key"] = kept["race_key"].to_numpy()
    frame["surface_label"] = _text(kept["surface"]).to_numpy()
    frame["target"] = status.win[keep].astype(int).to_numpy()
    frame["result_abnormal_code"] = code[keep].to_numpy()
    frame["final_win_odds"] = pd.to_numeric(kept["final_win_odds"], errors="coerce").to_numpy(dtype=float)
    frame["final_popularity"] = pd.to_numeric(kept["final_popularity"], errors="coerce").to_numpy(dtype=float)
    frame["win_payout_yen"] = pd.to_numeric(kept["win_payout_yen"], errors="coerce").to_numpy(dtype=float)
    frame["has_payout"] = kept["has_payout"].astype(bool).to_numpy()
    frame["field_rows"] = frame.groupby("race_id")["race_id"].transform("size").to_numpy()
    race_level = race_reason.dropna().groupby(src["race_id"]).first().value_counts().to_dict()
    return ModelDataset(
        frame=frame.reset_index(drop=True),
        races_by_reason={str(k): int(v) for k, v in race_level.items()},
        rows_by_code={str(k) or "(結果なし)": int(v) for k, v in rows_by_code.items()},
        kept_abnormal_rows={str(k): int(v) for k, v in kept_abnormal.items()},
    )


# ---- データ識別・キャッシュ ------------------------------------------------------------------------------


def source_fingerprint(conn: sqlite3.Connection, from_date: str, to_date: str) -> dict[str, list[object]]:
    """期間内の材料データの件数・最新作成日・取得日時。どれかが変わればキャッシュを作り直す。"""
    in_range = "ra.race_date BETWEEN ? AND ?"
    queries = {
        "jv_races": f"SELECT COUNT(*), MAX(ra.record_created_date), MAX(ra.fetched_at) FROM jv_races ra WHERE {in_range}",
        "jv_runners": "SELECT COUNT(*), MAX(t.record_created_date), MAX(t.fetched_at) FROM jv_runners t"
                      f" JOIN jv_races ra ON ra.race_id = t.race_id WHERE {in_range}",
        "jv_runner_results": "SELECT COUNT(*), MAX(t.record_created_date), MAX(t.fetched_at) FROM jv_runner_results t"
                             f" JOIN jv_races ra ON ra.race_id = t.race_id WHERE {in_range}",
        "jv_final_win_odds": "SELECT COUNT(*), MAX(t.record_created_date), MAX(t.fetched_at) FROM jv_final_win_odds t"
                             f" JOIN jv_races ra ON ra.race_id = t.race_id WHERE {in_range}",
        "jv_payout_races": "SELECT COUNT(*), MAX(t.record_created_date), MAX(t.fetched_at) FROM jv_payout_races t"
                           f" JOIN jv_races ra ON ra.race_id = t.race_id WHERE {in_range}",
        "jv_payouts": "SELECT COUNT(*), SUM(t.payout_yen), NULL FROM jv_payouts t"
                      f" JOIN jv_races ra ON ra.race_id = t.race_id WHERE {in_range} AND t.bet_type = 'win'",
    }
    return {table: list(conn.execute(sql, (from_date, to_date)).fetchone()) for table, sql in queries.items()}


def fingerprint_key(fingerprint: dict[str, list[object]], from_date: str, to_date: str) -> str:
    payload = {"feature_set": FEATURE_SET_VERSION, "from": from_date, "to": to_date, "source": fingerprint}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def frame_hash(frame: pd.DataFrame) -> str:
    """表の内容（列名・値・順番）の SHA-256。学習・検証データの識別に使う。"""
    digest = hashlib.sha256(",".join(map(str, frame.columns)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()
