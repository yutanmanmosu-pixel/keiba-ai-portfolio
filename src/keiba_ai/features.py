"""勝率モデルの説明変数を作る。学習と予測で同じ関数を使う。

未来情報の混入防止（仕様 7章）:
- 当該レースの値は、出馬表の時点で分かる列（target_columns.Timing.PRE_RACE）だけを使う。
- 着順・上がり等のレース後の値は「対象レースの前日まで」の過去走からだけ集計する。
  同じ日の先行レースの結果も使わない。
- 単勝オッズ・人気は説明変数に入れない（期待値計算の段階だけで使う）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from keiba_ai.eligibility import is_model_target_row, is_valid_finish_for_history
from keiba_ai.errors import KeibaAIError, LeakageError
from keiba_ai.target_columns import NOT_FOR_FEATURES, SPEC_BY_NAME, Timing

SHRINK_PRIOR_STARTS = 20  # 少数標本対策: (勝数 + 20×基準勝率) / (出走数 + 20)
JOCKEY_WINDOW_DAYS = 365
SAME_CONDITION_DISTANCE_M = 200
MISSING_CATEGORY = "(欠損)"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: Literal["numeric", "categorical"]
    origin: Literal["current_race", "history"]
    source_columns: tuple[str, ...]  # target_columns の内部名
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec("age", "numeric", "current_race", ("age",), "年齢"),
    FeatureSpec("carried_weight", "numeric", "current_race", ("carried_weight",), "今回斤量"),
    FeatureSpec("field_size", "numeric", "current_race", ("field_size",), "頭数"),
    FeatureSpec("distance_m", "numeric", "current_race", ("distance_m",), "距離"),
    FeatureSpec("sex", "categorical", "current_race", ("sex",), "性別"),
    FeatureSpec("place_code", "categorical", "current_race", ("place_name",), "競馬場"),
    FeatureSpec("surface", "categorical", "current_race", ("surface",), "芝ダート"),
    FeatureSpec("class_code", "categorical", "current_race", ("class_code",), "クラス"),
    FeatureSpec("hist_starts", "numeric", "history", ("finish_position", "abnormal_code"), "有効な完走着順のある過去走数"),
    FeatureSpec("prev_finish_ratio", "numeric", "history", ("finish_position", "abnormal_code"), "前走着順比率"),
    FeatureSpec("last3_finish_ratio_mean", "numeric", "history", ("finish_position", "abnormal_code"), "直近3走の着順比率平均"),
    FeatureSpec("days_since_prev", "numeric", "history", ("finish_position", "abnormal_code"), "前走からの日数"),
    FeatureSpec("prev_distance_diff", "numeric", "history", ("distance_m",), "前走との距離差"),
    FeatureSpec("prev_surface_changed", "numeric", "history", ("surface",), "芝ダート変更フラグ"),
    FeatureSpec("prev_last3f_rank_ratio", "numeric", "history", ("last_3f",), "前走上がり3Fのレース内順位比率"),
    FeatureSpec("same_cond_starts", "numeric", "history", ("surface", "distance_m"), "同じ芝ダート・距離差200m以内の過去出走数"),
    FeatureSpec("same_cond_win_rate", "numeric", "history", ("finish_position",), "同条件の過去勝率（縮小推定）"),
    FeatureSpec("jockey_starts_365d", "numeric", "history", ("jockey_id",), "騎手の過去365日の出走数"),
    FeatureSpec("jockey_win_rate_365d", "numeric", "history", ("jockey_id", "finish_position"), "騎手の過去365日の勝率（縮小推定）"),
    FeatureSpec("flag_no_history", "numeric", "history", (), "過去走なしフラグ"),
    FeatureSpec("flag_prev_last3f_missing", "numeric", "history", ("last_3f",), "前走上がり欠損フラグ"),
    FeatureSpec("flag_jockey_no_history", "numeric", "history", ("jockey_id",), "騎手の過去成績なしフラグ"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS)
NUMERIC_FEATURES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS if s.kind == "numeric")
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS if s.kind == "categorical")
KEY_COLUMNS: tuple[str, ...] = ("race_id", "race_date", "horse_number")

REQUIRED_INPUT_COLUMNS: tuple[str, ...] = (
    "race_id", "race_date", "horse_number", "horse_id", "jockey_id", "sex", "age", "carried_weight",
    "field_size", "place_code", "surface", "distance_m", "class_code",
    "finish_position", "abnormal_code_raw", "last_3f_raw",
)

# 説明変数の名前として絶対に現れてはいけない名前（原値の *_raw 形式も含む）
FORBIDDEN_FEATURE_NAMES: frozenset[str] = frozenset(
    {*NOT_FOR_FEATURES, *(f"{name}_raw" for name in NOT_FOR_FEATURES), "target", "win_odds", "odds"}
)


def validate_feature_specs() -> None:
    """当該レース由来の説明変数が、出馬表の時点で分かる列だけから作られているか確認する。"""
    for spec in FEATURE_SPECS:
        if spec.name in FORBIDDEN_FEATURE_NAMES:
            raise LeakageError(f"説明変数「{spec.name}」はレース後の情報またはオッズのため使えません。")
        if spec.origin == "current_race":
            for source in spec.source_columns:
                if SPEC_BY_NAME[source].timing is not Timing.PRE_RACE:
                    raise LeakageError(
                        f"説明変数「{spec.name}」が、出馬表の時点では分からない列「{SPEC_BY_NAME[source].header}」"
                        "を当該レースから使っています。"
                    )


def assert_no_leakage(columns: list[str] | tuple[str, ...] | pd.Index) -> None:
    """モデルに渡す列が許可済みの説明変数だけかを確認する。"""
    forbidden = [c for c in columns if c in FORBIDDEN_FEATURE_NAMES or "odds" in str(c).lower()]
    if forbidden:
        raise LeakageError(
            f"レース後にしか分からない情報またはオッズが説明変数に含まれています: {', '.join(map(str, forbidden))}",
            "勝率モデルには出馬表時点の情報と前日までの成績だけを入れてください。",
        )
    unknown = [c for c in columns if c not in FEATURE_NAMES]
    if unknown:
        raise LeakageError(
            f"登録されていない説明変数があります: {', '.join(map(str, unknown))}",
            "新しい説明変数は features.py の FEATURE_SPECS に判明時点とあわせて登録してください。",
        )


def _shrunk_rate(wins: np.ndarray, starts: np.ndarray, base: np.ndarray) -> np.ndarray:
    return (wins + SHRINK_PRIOR_STARTS * base) / (starts + SHRINK_PRIOR_STARTS)


def _window_counts(
    event_days: np.ndarray, event_wins: np.ndarray, query_days: np.ndarray, window_days: int
) -> tuple[np.ndarray, np.ndarray]:
    """各 query_day について [query_day - window_days, query_day) の出走数・勝数を数える（当日は含めない）。"""
    order = np.argsort(event_days, kind="stable")
    days = event_days[order]
    cum_wins = np.concatenate(([0], np.cumsum(event_wins[order])))
    hi = np.searchsorted(days, query_days, side="left")
    lo = np.searchsorted(days, query_days - window_days, side="left")
    return (hi - lo).astype(float), (cum_wins[hi] - cum_wins[lo]).astype(float)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """1行=1頭の表から、キー列＋説明変数の表を作る（行の順番・indexは入力と同じ）。"""
    validate_feature_specs()
    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in frame.columns]
    if missing:
        raise KeibaAIError(f"特徴量の作成に必要な列がありません: {', '.join(missing)}")

    df = frame.loc[:, list(REQUIRED_INPUT_COLUMNS)].copy()
    n = len(df)
    day = np.array([date.fromisoformat(str(d)).toordinal() for d in df["race_date"]], dtype=np.int64)
    position = pd.to_numeric(df["finish_position"], errors="coerce").to_numpy(dtype=float)
    pairs = list(zip(df["abnormal_code_raw"], df["finish_position"]))
    # valid  : 有効な完走着順（着順比率・上がり順位・前走の特定に使う）
    # started: 実際に出走した行（出走数・勝率に使う。競走中止・失格は負けとして数える）
    valid = np.array([is_valid_finish_for_history(a, f) for a, f in pairs], dtype=bool)
    started = np.array([is_model_target_row(a, f) for a, f in pairs], dtype=bool)
    win = (valid & (position == 1)).astype(float)
    distance = pd.to_numeric(df["distance_m"], errors="coerce").to_numpy(dtype=float)
    surface = df["surface"].astype(str).to_numpy()
    race_ids = df["race_id"].astype(str)

    # レース内の着順比率・上がり順位比率（そのレースの結果。後の日付のレースの履歴としてだけ使う）
    n_valid = pd.Series(valid, index=df.index).groupby(race_ids).transform("sum").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        finish_ratio = np.where(valid & (n_valid >= 2), (position - 1) / (n_valid - 1), np.nan)
    last3f = pd.to_numeric(df["last_3f_raw"].astype(str).str.strip(), errors="coerce")
    last3f = last3f.where(pd.Series(valid, index=df.index) & (last3f > 0))
    l3f_rank = last3f.groupby(race_ids).rank(method="average").to_numpy(dtype=float)
    l3f_count = last3f.groupby(race_ids).transform("count").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        l3f_ratio = np.where(l3f_count >= 2, (l3f_rank - 1) / (l3f_count - 1), np.nan)

    # 基準勝率: 予測日の前日までの365日間、全騎乗の勝率
    base_starts, base_wins = _window_counts(day[started], win[started], day, JOCKEY_WINDOW_DAYS)
    with np.errstate(divide="ignore", invalid="ignore"):
        base_rate = np.where(base_starts > 0, base_wins / base_starts, np.nan)

    out = {name: np.full(n, np.nan) for name in FEATURE_NAMES if name not in CATEGORICAL_FEATURES}

    # 騎手の過去365日（前日まで）
    jockey = df["jockey_id"].fillna("").astype(str).str.strip().to_numpy()
    out["jockey_starts_365d"][:] = 0.0
    for jockey_id in np.unique(jockey):
        if jockey_id == "":
            continue
        rows = np.flatnonzero(jockey == jockey_id)
        events = rows[started[rows]]
        starts, wins = _window_counts(day[events], win[events], day[rows], JOCKEY_WINDOW_DAYS)
        out["jockey_starts_365d"][rows] = starts
        out["jockey_win_rate_365d"][rows] = _shrunk_rate(wins, starts, base_rate[rows])
    out["flag_jockey_no_history"] = (out["jockey_starts_365d"] == 0).astype(float)

    # 馬の過去走（前日まで）。同じ日の行をすべて計算してから履歴に加える。
    horse = df["horse_id"].astype(str).to_numpy()
    order = np.lexsort((race_ids.to_numpy(), day, horse))
    past: list[int] = []  # 有効な完走着順のある過去走
    past_started: list[int] = []  # 実際に出走した過去走（競走中止・失格を含む）
    current_horse: str | None = None
    i = 0
    while i < n:
        idx = order[i]
        if horse[idx] != current_horse:
            current_horse, past, past_started = horse[idx], [], []
        j = i
        while j < n and horse[order[j]] == current_horse and day[order[j]] == day[idx]:
            j += 1
        same_day = order[i:j]
        for r in same_day:
            out["hist_starts"][r] = len(past)
            out["flag_no_history"][r] = float(not past)
            if past:
                prev = past[-1]
                out["prev_finish_ratio"][r] = finish_ratio[prev]
                recent = finish_ratio[past[-3:]]
                if not np.all(np.isnan(recent)):
                    out["last3_finish_ratio_mean"][r] = np.nanmean(recent)
                out["days_since_prev"][r] = day[r] - day[prev]
                out["prev_distance_diff"][r] = distance[r] - distance[prev]
                out["prev_surface_changed"][r] = float(surface[r] != surface[prev])
                out["prev_last3f_rank_ratio"][r] = l3f_ratio[prev]
            out["flag_prev_last3f_missing"][r] = float(not past or np.isnan(l3f_ratio[past[-1]]))
            same = [p for p in past_started if surface[p] == surface[r] and abs(distance[p] - distance[r]) <= SAME_CONDITION_DISTANCE_M]
            out["same_cond_starts"][r] = len(same)
            out["same_cond_win_rate"][r] = _shrunk_rate(
                np.array(win[same].sum()), np.array(float(len(same))), np.array(base_rate[r])
            )
        past.extend(int(r) for r in same_day if valid[r])
        past_started.extend(int(r) for r in same_day if started[r])
        i = j

    features = pd.DataFrame(out, index=df.index)
    for name in CATEGORICAL_FEATURES:
        features[name] = df[name].map(lambda v: MISSING_CATEGORY if pd.isna(v) or str(v).strip() == "" else str(v)).astype(object)
    for name in ("age", "carried_weight", "field_size", "distance_m"):
        features[name] = pd.to_numeric(df[name], errors="coerce").astype(float)

    result = pd.concat([df.loc[:, list(KEY_COLUMNS)], features.loc[:, list(FEATURE_NAMES)]], axis=1)
    assert_no_leakage([c for c in result.columns if c not in KEY_COLUMNS])
    return result
