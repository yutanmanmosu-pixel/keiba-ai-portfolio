"""jv-features-v3: jv-features-v2 の騎手成績を「経験の近い騎手群の平均へ縮小する経験ベイズ推定」に置き換えた特徴量（v3 LightGBM 用）。

v1・v2（production_features.py / production_features_v2.py）は変更しない。v2 の列は build_features_v2 で作り、
騎手の率の列だけを入れ替える。

騎乗数が少ない騎手の過大評価（2026-09-19 に確認）:
- v1・v2 の騎手勝率は (勝数 + 20×全体の基準勝率) / (出走数 + 20)。縮小先が「全体の平均勝率（約8.3%）」なので、
  実績の少ない騎手ほど全体平均に引き寄せられる。ところが 2019〜2024年の実データでは、それまでの騎乗数が 500 未満の
  騎手の勝率は 5〜6.6%、減量騎手（見習区分1〜4）は 4.4〜5.4% で、全体平均より低い。したがって新人は平均扱いされて過大評価になる。
- v3 は縮小先を「その日の前日までの騎乗数で分けた経験帯の平均（前日までの365日）」にし、縮小の強さ（事前の騎乗数 k）は
  学習期間 2018〜2022年のデータから経験ベイズ（騎手間の真のばらつき = 観測分散 − 二項分散、モーメント法）で推定した固定値を使う。
  例: 3戦1勝の新人は v2 の方式で約11.6%、v3 では約8.5%（経験帯の平均 6.2% と実績の加重平均）。
- 騎手・調教師・馬の生のIDは入力に使わない（カテゴリ化しない）ので、ID の丸暗記による過学習は起きない。
- 見習区分（jv_runners.apprentice_code。出馬表で分かる減量騎手の区分）をカテゴリとして加える。

過去の集計はすべて対象レースの前日まで（同日を含めない）。騎乗数は 2017年以降のデータ内で数える（それより前は無い）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.production_features import (
    HISTORY_START,
    JOCKEY_WINDOW_DAYS,
    MISSING_CATEGORY,
    MISSING_JOCKEY_CODES,
    _day_numbers,
    _text,
    row_status,
)
from keiba_ai.production_features_v2 import (
    FEATURE_SPECS_V2,
    FIXED_CATEGORIES as V2_FIXED_CATEGORIES,
    MISSING_TRAINER_CODES,
    FeatureSpecV2,
    _join,
    _keyed_before,
    assert_model_columns_v2,
    build_features_v2,
    class_bucket,
    distance_band,
    specs_payload,
    validate_feature_specs_v2,
)

FEATURE_SET_VERSION = "jv-features-v3"

# ---- 経験ベイズの設定（2018〜2022年のデータで推定した固定値。結果を見る前に固定し、定義ハッシュに含める） --------------
# 経験帯: 前日までの騎乗数（2017年以降）が 0〜49 / 50〜199 / 200〜999 / 1000〜
EXPERIENCE_BAND_EDGES: tuple[int, ...] = (50, 200, 1000)
# 事前の騎乗数 k（経験帯の平均を差し引いた後の、騎手間の真の率のばらつき τ² から k = m(1−m)/τ² − 1。騎乗30以上の騎手で推定）
EB_PRIOR_STARTS: dict[str, float] = {"win": 33.0, "top2": 22.0, "top3": 19.0}
EB_PRIOR_NOTE = (
    "2018〜2022年の騎乗（騎乗数30以上の騎手）で、経験帯の平均との差の分散から二項分散を引いた τ² を求め、"
    "k = m(1−m)/τ² − 1 とした（win 33.4 / top2 22.4 / top3 19.1 を丸めた値）。2023年以降のデータは使っていない。"
)
APPRENTICE_CATEGORIES: tuple[str, ...] = ("0", "1", "2", "3", "4", "9", MISSING_CATEGORY)

# v2 の騎手の率のうち、全体平均（または全体平均へ縮小した騎手の率）へ縮小していて新人を過大評価する列（v3 では使わない）
REPLACED_V2_FEATURES: tuple[str, ...] = (
    "jockey_win_rate_365d", "jockey_place_win_rate_365d", "jockey_surface_win_rate_365d",
    "jockey_distance_win_rate_365d", "jockey_class_win_rate_365d", "jockey_horse_win_rate", "jockey_trainer_win_rate",
)

_WIN = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")
_JOCKEY = ("jv_runners.jockey_code",)
_JOCKEY_PAST = ("jv_runners.jockey_code", *_WIN)


def _spec(name: str, current: tuple[str, ...], description: str, kind: str = "numeric") -> FeatureSpecV2:
    return FeatureSpecV2(name, kind, "jockey_eb", (*_JOCKEY, *current), (*_JOCKEY_PAST, *current), description)


JOCKEY_EB_SPECS: tuple[FeatureSpecV2, ...] = (
    FeatureSpecV2("apprentice_code", "categorical", "jockey_eb", ("jv_runners.apprentice_code",), (),
                  "見習区分（減量騎手の区分。出馬表で分かる。0=なし 1〜4=減量 9=その他）"),
    _spec("jockey_career_starts", (), "騎手の2017年以降・前日までの騎乗数（実績の量）"),
    _spec("jockey_eb_win_rate_365d", (), "騎手の過去365日勝率を経験帯の平均へ経験ベイズ縮小（k=33）"),
    _spec("jockey_eb_top2_rate_365d", (), "騎手の過去365日連対率を経験帯の平均へ経験ベイズ縮小（k=22）"),
    _spec("jockey_eb_top3_rate_365d", (), "騎手の過去365日複勝率を経験帯の平均へ経験ベイズ縮小（k=19）"),
    _spec("jockey_eb_win_rate_career", (), "騎手の2017年以降の勝率を経験帯の平均へ経験ベイズ縮小（k=33）"),
    _spec("jockey_place_eb_win_rate_365d", ("jv_races.place_code",), "騎手×競馬場の過去365日勝率（騎手の縮小後勝率へ縮小）"),
    _spec("jockey_surface_eb_win_rate_365d", ("jv_races.surface",), "騎手×芝ダートの過去365日勝率（騎手の縮小後勝率へ縮小）"),
    _spec("jockey_distance_eb_win_rate_365d", ("jv_races.distance_m",), "騎手×距離帯の過去365日勝率（騎手の縮小後勝率へ縮小）"),
    _spec("jockey_class_eb_win_rate_365d", ("jv_races.condition_code_youngest", "jv_races.grade_code"),
          "騎手×クラス区分の過去365日勝率（騎手の縮小後勝率へ縮小）"),
    _spec("jockey_horse_eb_win_rate", ("jv_runners.horse_id",), "騎手×対象馬の勝率（騎手の縮小後通算勝率へ縮小）"),
    _spec("jockey_trainer_eb_win_rate", ("jv_runners.trainer_code",), "騎手×調教師の勝率（騎手の縮小後通算勝率へ縮小）"),
)

FEATURE_SPECS_V3: tuple[FeatureSpecV2, ...] = (
    *(s for s in FEATURE_SPECS_V2 if s.name not in REPLACED_V2_FEATURES), *JOCKEY_EB_SPECS,
)
FEATURE_NAMES_V3: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V3)
JOCKEY_EB_FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in JOCKEY_EB_SPECS)
FIXED_CATEGORIES_V3: dict[str, tuple[str, ...]] = {**V2_FIXED_CATEGORIES, "apprentice_code": APPRENTICE_CATEGORIES}
SOURCE_COLUMNS_V3_EXTRA: tuple[str, ...] = ("apprentice_code",)


def definition_sha256() -> str:
    payload = {
        **specs_payload(FEATURE_SET_VERSION, FEATURE_SPECS_V3),
        "base_feature_set_version": "jv-features-v2",
        "replaced_v2_features": list(REPLACED_V2_FEATURES),
        "experience_band_edges": list(EXPERIENCE_BAND_EDGES),
        "eb_prior_starts": EB_PRIOR_STARTS,
        "fixed_categories": {k: list(v) for k, v in FIXED_CATEGORIES_V3.items()},
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def spec_records() -> list[dict[str, object]]:
    return [asdict(s) for s in FEATURE_SPECS_V3]


def experience_band(career_starts: np.ndarray) -> np.ndarray:
    """前日までの騎乗数 → 経験帯 0〜3。"""
    return np.searchsorted(np.asarray(EXPERIENCE_BAND_EDGES, dtype=float), career_starts, side="right")


def eb_rate(successes: np.ndarray, starts: np.ndarray, prior_mean: np.ndarray, prior_starts: float) -> np.ndarray:
    """(成功数 + k×事前平均) / (騎乗数 + k)。騎乗数0なら事前平均そのもの。"""
    return (successes + prior_starts * prior_mean) / (starts + prior_starts)


def build_features_v3(source: pd.DataFrame) -> pd.DataFrame:
    """1行=1頭の材料 → キー列＋ jv-features-v3（行の順番・index は入力と同じ）。材料には v2 の列＋ apprentice_code が必要。"""
    validate_feature_specs_v2(FEATURE_SPECS_V3)
    missing = [c for c in SOURCE_COLUMNS_V3_EXTRA if c not in source]
    if missing:
        raise KeibaAIError(f"jv-features-v3 の作成に必要な列がありません: {', '.join(missing)}")
    v2 = build_features_v2(source).drop(columns=list(REPLACED_V2_FEATURES))
    src = source.reset_index(drop=True)
    n = len(src)
    day = _day_numbers(src["race_date"])
    status = row_status(src)
    started = status.started.to_numpy()
    position = pd.to_numeric(src["finish_position"], errors="coerce").to_numpy(dtype=float)
    valid = status.valid_finish.to_numpy()
    outcome = {
        "win": status.win.to_numpy().astype(float),
        "top2": (valid & (position <= 2)).astype(float),
        "top3": (valid & (position <= 3)).astype(float),
    }
    jockey = _text(src["jockey_code"])
    known = (~jockey.isin(MISSING_JOCKEY_CODES)).to_numpy()
    jockey_arr = jockey.to_numpy(dtype=object)
    events = started & known
    ones = np.ones(int(events.sum()))

    # 前日までの騎乗数（2017年以降）→ 経験帯。イベント行の経験帯も「その行の前日まで」の騎乗数で決める（同じ値の使い回し）
    career = _keyed_before(jockey_arr, day, jockey_arr[events], day[events], {"s": ones}, None)["s"]
    career = np.where(known, career, 0.0)
    band = experience_band(career).astype(str).astype(object)

    # 経験帯の平均（前日までの365日。帯の騎乗が無ければ全体の365日平均、それも無ければ欠損）
    event_values = {k: v[events] for k, v in outcome.items()}
    band_stats = _keyed_before(band, day, band[events], day[events], {"s": ones, **event_values}, JOCKEY_WINDOW_DAYS)
    all_key = np.full(n, "all", dtype=object)
    overall = _keyed_before(all_key, day, all_key[events], day[events], {"s": ones, **event_values}, JOCKEY_WINDOW_DAYS)
    prior: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in outcome:
            fallback = np.where(overall["s"] > 0, overall[k] / overall["s"], np.nan)
            prior[k] = np.where(band_stats["s"] > 0, band_stats[k] / band_stats["s"], fallback)

    out: dict[str, np.ndarray] = {}
    apprentice = _text(src["apprentice_code"])
    out["apprentice_code"] = apprentice.where(apprentice.isin(APPRENTICE_CATEGORIES[:-1]), MISSING_CATEGORY).to_numpy(dtype=object)
    out["jockey_career_starts"] = career
    recent = _keyed_before(jockey_arr, day, jockey_arr[events], day[events], {"s": ones, **event_values}, JOCKEY_WINDOW_DAYS)
    whole = _keyed_before(jockey_arr, day, jockey_arr[events], day[events], {"s": ones, "win": event_values["win"]}, None)
    for k in outcome:
        out[f"jockey_eb_{k}_rate_365d"] = np.where(known, eb_rate(recent[k], recent["s"], prior[k], EB_PRIOR_STARTS[k]), np.nan)
    jockey_rate = out["jockey_eb_win_rate_365d"]
    jockey_career_rate = np.where(known, eb_rate(whole["win"], whole["s"], prior["win"], EB_PRIOR_STARTS["win"]), np.nan)
    out["jockey_eb_win_rate_career"] = jockey_career_rate

    trainer = _text(src["trainer_code"])
    known_trainer = (~trainer.isin(MISSING_TRAINER_CODES)).to_numpy()
    always = np.ones(n, dtype=bool)
    combos: tuple[tuple[str, pd.Series, np.ndarray, int | None, np.ndarray], ...] = (
        ("jockey_place_eb_win_rate_365d", _text(src["place_code"]), always, JOCKEY_WINDOW_DAYS, jockey_rate),
        ("jockey_surface_eb_win_rate_365d", _text(src["surface"]), always, JOCKEY_WINDOW_DAYS, jockey_rate),
        ("jockey_distance_eb_win_rate_365d", distance_band(src["distance_m"]), always, JOCKEY_WINDOW_DAYS, jockey_rate),
        ("jockey_class_eb_win_rate_365d", class_bucket(src["condition_code_youngest"], src["grade_code"]), always,
         JOCKEY_WINDOW_DAYS, jockey_rate),
        ("jockey_horse_eb_win_rate", _text(src["horse_id"]), always, None, jockey_career_rate),
        ("jockey_trainer_eb_win_rate", trainer, known_trainer, None, jockey_career_rate),
    )
    for name, other, other_known, window, base in combos:
        keys = _join(jockey, other)
        usable = events & other_known
        counts = _keyed_before(keys, day, keys[usable], day[usable], {"s": np.ones(int(usable.sum())), "w": outcome["win"][usable]},
                               window)
        valid_query = known & other_known
        starts = np.where(valid_query, counts["s"], 0.0)
        wins = np.where(valid_query, counts["w"], 0.0)
        out[name] = np.where(known, eb_rate(wins, starts, base, EB_PRIOR_STARTS["win"]), np.nan)

    extra = pd.DataFrame({name: out[name] for name in JOCKEY_EB_FEATURE_NAMES})
    extra["apprentice_code"] = extra["apprentice_code"].astype(object)
    for name in JOCKEY_EB_FEATURE_NAMES[1:]:
        extra[name] = extra[name].astype(float)
    result = pd.concat([v2.reset_index(drop=True), extra], axis=1)
    keys = ["race_id", "race_date", "horse_id", "horse_number"]
    result = result.loc[:, [*keys, *FEATURE_NAMES_V3]]
    result.index = source.index
    assert_model_columns_v2([c for c in result.columns if c not in keys], FEATURE_NAMES_V3)
    return result


assert HISTORY_START == "2017-01-01"
