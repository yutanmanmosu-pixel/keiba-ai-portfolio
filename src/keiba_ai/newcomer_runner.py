"""新馬戦（デビュー戦）を予測できるかの検討（evaluate-newcomer）。**候補のまま。昇格しない。**

新馬戦は全馬が初出走なので、過去走から作る特徴量（v5〜v8 の大半）が使えない。
使えるのは「走る前から分かるもの」だけ:
- 血統（生まれた時点で決まる不変情報）
- 調教（レース日より前の追い切り）
- 騎手・調教師の実績（レース日より前の成績）
- 枠順・馬体重（当日発表。**本番モデルは当日発表を説明変数に使わない**ので、この構成は研究用と明示する）

比べる構成（2022〜2024年の walk-forward。2025・2026年は参考にも使わない）:
- 一様（1÷出走頭数）… 何も情報が無いときの基準
- P_pedigree            … 血統だけ
- T_training            … 調教だけ
- PT_both               … 血統＋調教
- PTX_both_plus         … 血統＋調教＋騎手・調教師・枠順・馬体重

未来情報の防止:
- 集計はすべて `_keyed_before`（merge_asof の allow_exact_matches=False）で「そのレースの日より前」に限る。
- 学習は対象年より前の新馬戦だけで行い、検証年のレースは学習に入れない。
- 馬体重は当日発表（race_day）なので、使う構成を名前で分け、報告にも but 書きを残す。
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import v4_experiment as ex
from keiba_ai.history_schema import race_exclusion_reason
from keiba_ai.production_features import _day_numbers, _text, row_status
from keiba_ai.production_features_pedigree import (
    PEDIGREE_FEATURE_NAMES,
    attach_pedigree,
    build_pedigree_features,
    load_pedigree,
)
from keiba_ai.production_features_training import (
    TRAINING_FEATURE_NAMES,
    build_training_features,
    load_training,
)
from keiba_ai.production_features_v2 import _keyed_before
from keiba_ai.production_features_v6 import load_feature_source_v6
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q
from keiba_ai.v8_pedigree_runner import feature_set_of

VALIDATION_YEARS = (2022, 2023, 2024)
PEOPLE_PRIOR_STARTS = 40.0  # 騎手・調教師の勝率の縮小（仮想出走数）
# v5 baseline のパラメータを決めたときの学習行数。新馬戦はこれより2桁小さいので、葉の最小データ数をそのまま
# 使うと木が育たない（min_child_samples=1000 に対して1年あたり約4,000行しかない）。
# 学習行数に比例して縮める**固定の規則**にして、検証年を見ての調整はしない。
REFERENCE_TRAIN_ROWS = 294_056
MIN_CHILD_SAMPLES_FLOOR = 50
MAX_TREES_FOR_SMALL_DATA = 300
# 馬体重として受け取る範囲（kg）。000（未発表）・999（計測不能）を落とすための安全弁
MIN_BODY_WEIGHT_KG, MAX_BODY_WEIGHT_KG = 200.0, 800.0
# 新馬戦では必ず欠損になる調教特徴量（前走が無いので作れない）
NEWCOMER_UNUSABLE_TRAINING: frozenset[str] = frozenset({"workout_count_since_last_race"})
EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "jockey_winrate_before", "trainer_winrate_before", "trainer_newcomer_winrate_before",
    "frame_number_value", "horse_number_value", "field_size", "body_weight_kg",
)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def newcomer_rows(source: pd.DataFrame) -> pd.Series:
    """新馬戦（かつ中央・平地・中止でない）の行だけ True。"""
    races = source.drop_duplicates("race_id")
    reasons = {
        r.race_id: race_exclusion_reason(
            place_code=str(r.place_code), data_kubun=str(r.race_data_kubun), track_code=str(r.track_code or ""),
            condition_codes=(r.condition_code_2yo, r.condition_code_3yo, r.condition_code_4yo, r.condition_code_5up,
                             r.condition_code_youngest),
        )
        for r in races.itertuples(index=False)
    }
    return source["race_id"].map(reasons).eq("新馬戦")


def _shrunk_rate(keys: np.ndarray, day: np.ndarray, usable: np.ndarray, win: np.ndarray,
                 prior: np.ndarray, strength: float) -> np.ndarray:
    """キーごとの「その日より前」の勝率（経験ベイズ縮小）。キーが空の行は欠損。"""
    known = pd.notna(pd.Series(keys)).to_numpy() & (pd.Series(keys).astype(str) != "").to_numpy()
    pick = usable & known
    counts = _keyed_before(keys, day, keys[pick], day[pick],
                           {"n": np.ones(int(pick.sum())), "w": win[pick]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = (counts["w"] + strength * prior) / (counts["n"] + strength)
    return np.where(known, rate, np.nan)


def build_people_features(source: pd.DataFrame, weights: pd.DataFrame, is_newcomer: np.ndarray) -> pd.DataFrame:
    """騎手・調教師の実績と、枠順・馬体重（当日発表）。すべてレース日より前の情報で作る。

    騎手・調教師の勝率は**全レース**（新馬戦以外も含む）の過去成績から作る。新馬戦だけに絞ると
    件数が少なすぎて雑音になるため。調教師だけは「新馬戦での勝率」も別に作る（仕上げの巧拙を見るため）。
    """
    src = source.reset_index(drop=True)
    day = _day_numbers(src["race_date"])
    status = row_status(src)
    started = status.started.to_numpy()
    win = status.win.to_numpy().astype(float)

    everything = np.full(len(src), "all", dtype=object)
    overall = _keyed_before(everything, day, everything[started], day[started],
                            {"n": np.ones(int(started.sum())), "w": win[started]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        prior = np.where(overall["n"] > 0, overall["w"] / overall["n"], np.nan)
    prior = np.where(np.isnan(prior), float(np.nanmean(win[started])) if started.any() else np.nan, prior)

    jockey = _text(src["jockey_code"]).to_numpy(dtype=object)
    trainer = _text(src["trainer_code"]).to_numpy(dtype=object)
    out = {
        "jockey_winrate_before": _shrunk_rate(jockey, day, started, win, prior, PEOPLE_PRIOR_STARTS),
        "trainer_winrate_before": _shrunk_rate(trainer, day, started, win, prior, PEOPLE_PRIOR_STARTS),
        "trainer_newcomer_winrate_before": _shrunk_rate(trainer, day, started & is_newcomer, win, prior,
                                                        PEOPLE_PRIOR_STARTS),
        "frame_number_value": pd.to_numeric(src["frame_number"], errors="coerce").to_numpy(float),
        "horse_number_value": pd.to_numeric(src["horse_number"], errors="coerce").to_numpy(float),
        "field_size": src.groupby("race_id")["horse_number"].transform("size").to_numpy(float),
    }
    weight_by_key = {}
    if not weights.empty:
        weight_by_key = {(str(r.race_id), str(r.horse_number)): r.weight_kg for r in weights.itertuples(index=False)}
    out["body_weight_kg"] = np.array(
        [weight_by_key.get((str(a), str(b)), np.nan) for a, b in zip(src["race_id"], src["horse_number"], strict=True)],
        dtype=float)

    keys = pd.DataFrame({"race_id": src["race_id"].to_numpy(), "horse_number": src["horse_number"].to_numpy()})
    result = pd.concat([keys, pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in out.items()})], axis=1)
    result.index = source.index
    return result


def load_weights(conn: sqlite3.Connection) -> pd.DataFrame:
    """馬体重（当日発表）。過去分は出馬表（SE）の原値に入っている。

    `jv_horse_weights` は当週の速報（WH）だけなので過去レースには使えない。
    `jv_runners.body_weight_raw` は3桁の原値で、000 は未発表、999 は計測不能（どちらも欠損として扱う）。
    """
    frame = pd.read_sql_query(
        "SELECT race_id, horse_number, body_weight_raw FROM jv_runners", conn,
        dtype={"race_id": "object", "horse_number": "object", "body_weight_raw": "object"})
    raw = frame["body_weight_raw"].fillna("").str.strip()
    value = pd.to_numeric(raw.where(raw.str.isdigit(), None), errors="coerce")
    frame["weight_kg"] = value.where((value >= MIN_BODY_WEIGHT_KG) & (value <= MAX_BODY_WEIGHT_KG))
    return frame[["race_id", "horse_number", "weight_kg"]]


def uniform_report(rows: pd.DataFrame) -> dict[str, object]:
    """何も情報が無いときの基準（同じレースの全馬に等しい確率）。"""
    size = rows.groupby("race_id")["horse_number"].transform("size").to_numpy(float)
    return ex.prob_report(rows, pd.Series(1.0 / size, index=rows.index))


def params_for(params: dict[str, float], train_rows: int) -> dict[str, float]:
    """学習行数に合わせて縮めたパラメータ（規則は固定。検証年を見て変えない）。"""
    ratio = train_rows / REFERENCE_TRAIN_ROWS
    return {**params,
            "min_child_samples": max(MIN_CHILD_SAMPLES_FLOOR, int(params["min_child_samples"] * ratio)),
            "n_estimators": min(int(params["n_estimators"]), MAX_TREES_FOR_SMALL_DATA)}


def walk_forward(frame: pd.DataFrame, names: list[str], params: dict[str, float]) -> dict[str, object]:
    years: dict[str, object] = {}
    for year in VALIDATION_YEARS:
        fs = feature_set_of(names, "tmp")
        fit = frame[frame["race_date"] < f"{year}-01-01"].reset_index(drop=True)
        rows = frame[frame["race_date"].str.startswith(str(year))].reset_index(drop=True)
        if fit.empty or rows.empty:
            continue
        q = predict_q(fit_lgbm(fs, params_for(params, len(fit)), fit), fs, rows)
        report = ex.prob_report(rows, ex.normalize(rows["race_id"], q))
        report.pop("calibration", None)
        report["train_rows"] = int(len(fit))
        report["rows"] = int(len(rows))
        report["params"] = params_for(params, len(fit))
        years[str(year)] = report
    return {"years": years,
            "mean_race_log_loss": float(np.mean([v["race_log_loss"] for v in years.values()])),
            "mean_log_loss": float(np.mean([v["log_loss"] for v in years.values()])),
            "mean_brier_score": float(np.mean([v["brier_score"] for v in years.values()])),
            "mean_roc_auc": float(np.mean([v["roc_auc"] for v in years.values()])),
            "mean_calibration_error": float(np.mean([v["calibration_error"] for v in years.values()]))}


def build_frame(conn: sqlite3.Connection, from_date: str, to_date: str) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """新馬戦だけの学習表と、構成ごとの特徴量の名前を返す。"""
    log(f"材料を読む: {from_date} 〜 {to_date}")
    source = load_feature_source_v6(conn, from_date, to_date)
    is_newcomer = newcomer_rows(source).to_numpy()
    log(f"  全 {len(source):,}行 / 新馬戦 {int(is_newcomer.sum()):,}行")

    pedigree = load_pedigree(conn)
    log(f"血統: {len(pedigree):,}頭")
    attached = attach_pedigree(source, pedigree)
    pedigree_features = build_pedigree_features(attached)

    workouts = load_training(conn)
    log(f"調教: 坂路 {len(workouts['hanro']):,}本 / ウッド {len(workouts['wood']):,}本")
    training_features = build_training_features(source, workouts)

    log("騎手・調教師・枠順・馬体重")
    people = build_people_features(source, load_weights(conn), is_newcomer)

    status = row_status(source)
    frame = pd.DataFrame({
        "race_id": source["race_id"].to_numpy(), "race_date": source["race_date"].to_numpy(),
        "horse_id": source["horse_id"].to_numpy(), "horse_number": source["horse_number"].to_numpy(),
        # 目的変数の列名は本番と同じ target（1着なら1）。v4_experiment.prob_report と fit_lgbm がこの名前を使う
        "target": status.win.to_numpy().astype(int),
    })
    for features, columns in ((pedigree_features, PEDIGREE_FEATURE_NAMES),
                              (training_features, TRAINING_FEATURE_NAMES)):
        for column in columns:
            frame[column] = features[column].to_numpy()
    for column in EXTRA_FEATURE_NAMES:
        frame[column] = people[column].to_numpy()

    keep = is_newcomer & status.started.to_numpy()
    frame = frame[keep].reset_index(drop=True)
    # 1着が1頭のレースだけ（1着同着・1着なしは評価できない）
    winners = frame.groupby("race_id")["target"].transform("sum")
    sizes = frame.groupby("race_id")["target"].transform("size")
    frame = frame[(winners == 1) & (sizes >= 2)].reset_index(drop=True)
    log(f"学習・検証に使う新馬戦: {frame['race_id'].nunique():,}レース / {len(frame):,}行")

    # 新馬戦では必ず欠損になる調教特徴量は外す（前走が無いので「前走からの調教本数」が作れない）
    training = [n for n in TRAINING_FEATURE_NAMES if n not in NEWCOMER_UNUSABLE_TRAINING]
    configurations = {
        "P_pedigree": list(PEDIGREE_FEATURE_NAMES),
        "T_training": training,
        "PT_both": [*PEDIGREE_FEATURE_NAMES, *training],
        "PTX_both_plus": [*PEDIGREE_FEATURE_NAMES, *training, *EXTRA_FEATURE_NAMES],
    }
    return frame, configurations


def run(conn: sqlite3.Connection, *, params: dict[str, float], from_date: str = "2017-01-01",
        to_date: str = "2024-12-31") -> dict[str, object]:
    started = time.perf_counter()
    frame, configurations = build_frame(conn, from_date, to_date)
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "validation_years": VALIDATION_YEARS, "rows": int(len(frame)),
        "races": int(frame["race_id"].nunique()),
        "coverage": {name: float(frame[name].notna().mean())
                     for name in (*PEDIGREE_FEATURE_NAMES, *TRAINING_FEATURE_NAMES, *EXTRA_FEATURE_NAMES)},
        "notes": [
            "新馬戦は本番の予測対象外。ここは実現可能性の調査で、昇格はしない",
            "PTX_both_plus の馬体重は当日発表（race_day）。本番モデルは当日発表を説明変数に使わない",
            "2025・2026年は選択にも参考にも使わない",
            f"新馬戦は行数が少ないので、葉の最小データ数を学習行数に比例させて縮めた"
            f"（基準 {REFERENCE_TRAIN_ROWS:,}行・下限 {MIN_CHILD_SAMPLES_FLOOR}）。規則は固定で、検証年を見て変えていない",
        ],
    }
    arms: dict[str, object] = {}
    uniform_years = {}
    for year in VALIDATION_YEARS:
        rows = frame[frame["race_date"].str.startswith(str(year))].reset_index(drop=True)
        if not rows.empty:
            uniform_years[str(year)] = uniform_report(rows)
    arms["U_uniform"] = {
        "years": uniform_years,
        "mean_race_log_loss": float(np.mean([v["race_log_loss"] for v in uniform_years.values()])),
        "mean_log_loss": float(np.mean([v["log_loss"] for v in uniform_years.values()])),
        "mean_brier_score": float(np.mean([v["brier_score"] for v in uniform_years.values()])),
        "mean_roc_auc": float(np.mean([v["roc_auc"] for v in uniform_years.values()])),
        "mean_calibration_error": float(np.mean([v["calibration_error"] for v in uniform_years.values()])),
    }
    for name, names in configurations.items():
        log(f"{name}（{len(names)}特徴量）")
        arms[name] = walk_forward(frame, names, params)
    base = arms["U_uniform"]
    for arm in arms.values():
        arm["better_every_year"] = all(  # type: ignore[index]
            arm["years"][str(y)]["race_log_loss"] < base["years"][str(y)]["race_log_loss"]  # type: ignore[index]
            for y in VALIDATION_YEARS if str(y) in arm["years"] and str(y) in base["years"])  # type: ignore[index]
    report["arms"] = arms
    report["feature_counts"] = {name: len(names) for name, names in configurations.items()}
    report["seconds"] = round(time.perf_counter() - started, 1)
    return report
