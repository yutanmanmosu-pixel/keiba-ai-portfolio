"""本番モデル用の処理の組立て: 特徴量キャッシュ、未来情報の実データ検査、特徴量の監査、出馬表への予測と保存。"""

from __future__ import annotations

import json
import pickle
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai import db, jv_store
from keiba_ai.eligibility import REFUND_CODES
from keiba_ai.errors import KeibaAIError
from keiba_ai.expected_value import STALE_HISTORY_DAYS
from keiba_ai.history_schema import race_exclusion_reason
from keiba_ai.production_features import (
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    FEATURE_SET_VERSION,
    HISTORY_START,
    NUMERIC_FEATURES,
    ModelDataset,
    build_production_features,
    fingerprint_key,
    load_feature_source,
    prepare_model_dataset,
    source_fingerprint,
)
from keiba_ai.production_model import ModelBundle, Periods, predict_frame, top_contributions

POST_RACE_SOURCE_COLUMNS = ("result_abnormal_code", "finish_position", "last_3f_raw", "final_win_odds",
                            "final_popularity", "win_payout_yen")


# ---- 特徴量キャッシュ ----------------------------------------------------------------------------------


@dataclass
class DatasetBuild:
    dataset: ModelDataset
    manifest: dict[str, object]
    from_cache: bool


def build_or_load_dataset(
    conn: sqlite3.Connection, cache_dir: Path, *, to_date: str, periods: Periods = Periods(), rebuild: bool = False
) -> DatasetBuild:
    """2017年〜to_date の材料だけを SQL で読み、特徴量と評価表（2018年〜to_date）を作ってキャッシュする。

    学習・検証では to_date=2024-12-31 とし、2025年の行はデータベースから読み込まない（最終テストだけが2025年まで読む）。
    キャッシュのキーは特徴量の版・期間・材料データの件数と更新日時。データが変われば作り直す。
    """
    fingerprint = source_fingerprint(conn, periods.history_start, to_date)
    key = fingerprint_key(fingerprint, periods.history_start, to_date)
    path = cache_dir / f"production_dataset_{key[:16]}.pkl"
    manifest_path = path.with_suffix(".json")
    if path.is_file() and manifest_path.is_file() and not rebuild:
        with path.open("rb") as f:
            dataset = pickle.load(f)
        return DatasetBuild(dataset, json.loads(manifest_path.read_text(encoding="utf-8")), from_cache=True)

    started = time.perf_counter()
    source = load_feature_source(conn, periods.history_start, to_date)
    loaded = time.perf_counter()
    if source.empty:
        raise KeibaAIError("特徴量の材料になる過去データがありません。", "先に backfill-history で過去データを取得してください。")
    source_max = str(source["race_date"].max())
    if source_max > to_date:
        raise KeibaAIError(f"読み込んだ材料に {to_date} より後のレース（{source_max}）が含まれています。")
    features = build_production_features(source)
    built = time.perf_counter()
    dataset = prepare_model_dataset(source, features, periods.train_from, to_date)
    prepared = time.perf_counter()
    manifest: dict[str, object] = {
        "created_at": db.now_iso(),
        "feature_set_version": FEATURE_SET_VERSION,
        "cache_key": key,
        "history_from": periods.history_start,
        "dataset_from": periods.train_from,
        "dataset_to": to_date,
        "source_query": {"from": periods.history_start, "to": to_date},
        "source_max_race_date": source_max,
        "dataset_max_race_date": str(dataset.frame["race_date"].max()) if len(dataset.frame) else None,
        "source_fingerprint": fingerprint,
        "source_rows": int(len(source)),
        "dataset_rows": int(len(dataset.frame)),
        "dataset_races": int(dataset.frame["race_id"].nunique()),
        "races_excluded_by_reason": dataset.races_by_reason,
        "rows_excluded_by_abnormal_code": dataset.rows_by_code,
        "abnormal_rows_kept": dataset.kept_abnormal_rows,
        "seconds": {"load_sql": round(loaded - started, 1), "features": round(built - loaded, 1),
                    "prepare": round(prepared - built, 1)},
        "file": path.name,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return DatasetBuild(dataset, manifest, from_cache=False)


# ---- 未来情報の実データ検査 --------------------------------------------------------------------------------


def leak_check(conn: sqlite3.Connection, check_date: str, *, to_date: str, periods: Periods = Periods()) -> dict[str, object]:
    """実データで、check_date の行の特徴量が「当日以降の結果を消した材料」から作っても変わらないことを確かめる。

    比較A: 2017年〜to_date の材料で作った特徴量
    比較B: 2017年〜check_date の材料で、check_date 当日の行の結果・オッズ・払戻を空にして作った特徴量
    """
    full_source = load_feature_source(conn, periods.history_start, to_date)
    full = build_production_features(full_source)
    cut = full_source[full_source["race_date"] <= check_date].copy()
    on_date = cut["race_date"] == check_date
    if not on_date.any():
        raise KeibaAIError(f"{check_date} のレースが保存されていません。", "開催日を指定してください。")
    cut.loc[on_date, list(POST_RACE_SOURCE_COLUMNS)] = None
    partial = build_production_features(cut)
    left = full.loc[on_date[on_date].index, list(FEATURE_NAMES)]
    right = partial.loc[on_date[on_date].index, list(FEATURE_NAMES)]
    mismatched: list[str] = []
    for name in FEATURE_NAMES:
        a, b = left[name], right[name]
        if name in NUMERIC_FEATURES:
            same = np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True, rtol=0, atol=1e-12)
        else:
            same = (a == b).to_numpy()
        if not same.all():
            mismatched.append(f"{name}（{int((~same).sum())}行）")
    return {"check_date": check_date, "rows": int(on_date.sum()), "mismatched_features": mismatched}


# ---- 特徴量の監査 ------------------------------------------------------------------------------------------


def feature_audit(dataset: ModelDataset) -> dict[str, object]:
    """年別の件数、特徴量ごとの欠損率と平均（結果・オッズは見ない）、カテゴリの種類数。"""
    frame = dataset.frame
    year = frame["race_date"].str.slice(0, 4)
    by_year = {str(y): {"rows": int(len(g)), "races": int(g["race_id"].nunique())} for y, g in frame.groupby(year)}
    numeric: dict[str, dict[str, object]] = {}
    for name in NUMERIC_FEATURES:
        column = frame[name]
        numeric[name] = {
            "missing_pct": float(column.isna().mean() * 100),
            "mean": None if column.isna().all() else float(column.mean()),
            "missing_pct_by_year": {str(y): round(float(v * 100), 1) for y, v in column.isna().groupby(year).mean().items()},
        }
    categorical = {
        name: {"levels": int(frame[name].nunique()), "top": frame[name].value_counts().head(8).to_dict()}
        for name in CATEGORICAL_FEATURES
    }
    return {"by_year": by_year, "numeric": numeric, "categorical": categorical}


# ---- 予測 -----------------------------------------------------------------------------------------------


@dataclass
class PredictionOutcome:
    predicted_at: str
    table: pd.DataFrame  # 予測した馬（race_id, race_key, horse_number, horse_name, p, q, 主な寄与, 履歴なし）
    skipped_races: dict[str, str] = field(default_factory=dict)  # race_key -> 予測しなかった理由
    scratched: dict[str, list[str]] = field(default_factory=dict)  # race_key -> 取消・除外で除いた馬番
    latest_result_date: str | None = None
    history_gap_days: int | None = None
    saved_rows: int = 0


def target_races(conn: sqlite3.Connection, *, race_key: str | None = None, race_date: str | None = None) -> pd.DataFrame:
    if race_key:
        sql, params = "SELECT * FROM jv_races WHERE race_key = ?", (race_key,)
    else:
        sql, params = "SELECT * FROM jv_races WHERE race_date = ? ORDER BY place_code, race_number", (race_date,)
    return pd.read_sql_query(sql, conn, params=params, dtype="object")


def predict_and_save(
    conn: sqlite3.Connection, bundle: ModelBundle, races: pd.DataFrame, *, save: bool = True, explain: bool = False,
    predicted_at: str | None = None,
) -> PredictionOutcome:
    """保存済みの出馬表（jv_races / jv_runners）に予測し、win_predictions へ追記する（上書きしない）。

    結果が保存されていない出馬表でも動く。説明変数は学習と同じ build_production_features で、材料は
    「2017年〜対象日の前日」の過去走と、対象レースの出馬表（結果・オッズ・払戻の列は空にする）。
    """
    stamp = predicted_at or db.now_iso()
    outcome = PredictionOutcome(predicted_at=stamp, table=pd.DataFrame())
    if races.empty:
        return outcome
    dates = sorted(races["race_date"].unique())
    if len(dates) != 1:
        raise KeibaAIError("予測は1開催日ずつ実行してください。")
    race_date = str(dates[0])
    eligible: list[str] = []
    for r in races.itertuples(index=False):
        reason = race_exclusion_reason(
            place_code=str(r.place_code), data_kubun=str(r.data_kubun), track_code=str(r.track_code or ""),
            condition_codes=(r.condition_code_2yo, r.condition_code_3yo, r.condition_code_4yo, r.condition_code_5up,
                             r.condition_code_youngest),
        )
        if reason:
            outcome.skipped_races[str(r.race_key)] = f"予測対象外（{reason}）"
        else:
            eligible.append(str(r.race_id))
    if not eligible:
        return outcome

    card = load_feature_source(conn, race_date, race_date, race_ids=eligible)
    card[list(POST_RACE_SOURCE_COLUMNS)] = None  # 当該レースの結果・オッズ・払戻は使わない（保存されていても消す）
    for race_id, rows in card.groupby("race_id"):
        key = str(rows["race_key"].iloc[0])
        if (rows["horse_number"].fillna("00") == "00").any():
            outcome.skipped_races[key] = "馬番が未確定（出走馬名表の段階）"
    card = card[~card["race_key"].isin(outcome.skipped_races)]
    scratched = card["card_abnormal_code"].fillna("").str.strip().isin(REFUND_CODES)
    for key, rows in card[scratched].groupby("race_key"):
        outcome.scratched[str(key)] = sorted(rows["horse_number"].tolist())
    card = card[~scratched]
    for race_id, rows in card.groupby("race_id"):
        if len(rows) < 2:
            outcome.skipped_races[str(rows["race_key"].iloc[0])] = "出走予定馬が2頭未満"
    card = card[~card["race_key"].isin(outcome.skipped_races)].reset_index(drop=True)
    if card.empty:
        return outcome

    day_before = (date.fromisoformat(race_date) - timedelta(days=1)).isoformat()
    history = load_feature_source(conn, HISTORY_START, day_before)
    with_results = history["result_abnormal_code"].notna()
    outcome.latest_result_date = str(history.loc[with_results, "race_date"].max()) if with_results.any() else None
    if outcome.latest_result_date:
        outcome.history_gap_days = (date.fromisoformat(race_date) - date.fromisoformat(outcome.latest_result_date)).days
    source = pd.concat([history, card], ignore_index=True)
    features = build_production_features(source).iloc[len(history):].reset_index(drop=True)

    result = predict_frame(bundle, features)
    result["race_key"] = card["race_key"].to_numpy()
    result["horse_name"] = card["horse_name"].to_numpy()
    result["flag_no_history"] = features["flag_no_history"].to_numpy()
    result["career_starts"] = features["career_starts"].to_numpy()
    if explain:
        result["contributions"] = top_contributions(bundle, features)
    snapshot = max(str(card["card_fetched_at"].max()), str(card["race_fetched_at"].max()))
    outcome.table = result.sort_values(["race_key", "horse_number"], kind="stable").reset_index(drop=True)
    if save:
        rows = [
            {"race_id": r.race_id, "horse_number": r.horse_number, "win_probability": float(r.p),
             "raw_win_probability": float(r.q), "horse_id": r.horse_id, "model_version": bundle.version,
             "ev_threshold": bundle.ev_threshold, "ev_odds_cap": bundle.ev_odds_cap, "input_snapshot_at": snapshot,
             "history_through": outcome.latest_result_date, "model_sha256": bundle.metadata["model_sha256"],
             "predicted_at": stamp}
            for r in outcome.table.itertuples(index=False)
        ]
        outcome.saved_rows = jv_store.save_win_predictions(conn, rows)
    return outcome


def history_gap_warning(outcome: PredictionOutcome) -> str | None:
    if outcome.history_gap_days is None:
        return "過去の結果が保存されていないため、履歴の特徴量はすべて「履歴なし」になります。"
    if outcome.history_gap_days > STALE_HISTORY_DAYS:
        return (
            f"保存済みの過去結果は {outcome.latest_result_date} までです（対象日の{outcome.history_gap_days}日前）。"
            "前走からの日数・直近の成績・騎手の365日成績が実際と異なるため、この予測は参考になりません。"
            "backfill-history（前月まで）と import-current-results（今月の確定成績）でその後の期間を取得してから予測し直してください。"
        )
    return None


def peak_memory_mb() -> float | None:
    """このプロセスの最大メモリ使用量（Windows はピークのワーキングセット）。取得できなければ None。"""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
        psapi = ctypes.WinDLL("psapi")  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 1024 / 1024
    except (AttributeError, OSError):
        pass
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        return None


def now_label() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
