"""jv-features-v2 の処理の組立て: 読み取り専用の DB 接続、材料の読込（2024年まで）、v2 専用キャッシュ、
未来情報の実データ検査、出馬表への予測（発走前の馬場状態は差し替え可能な provider から取る）と保存。

作業A との約束（keiba_ai.track_conditions。この作業の worktree には存在しない）:
    latest_track_condition(conn, *, race_date, place_code, surface, as_of) -> TrackConditionSnapshot | None
    as_of 以前に発表かつ取得された最新の発表だけを返し、無ければ None（未発表）。surface は "芝" / "ダート"。
既定の provider はこの関数を遅延 import し、無ければ「作業A の馬場状態データが未統合のため欠損扱い」と警告して、
予測結果と保存行に欠損であることを記録する（黙って欠損にしない）。
"""

from __future__ import annotations

import json
import pickle
import sqlite3
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from keiba_ai import db
from keiba_ai.eligibility import REFUND_CODES
from keiba_ai.errors import KeibaAIError, LeakageError
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.history_schema import race_exclusion_reason
from keiba_ai.ids import JRA_PLACE_CODES
from keiba_ai.production_features import HISTORY_START, SOURCE_TEXT_COLUMNS, ModelDataset, prepare_model_dataset, source_fingerprint
from keiba_ai.production_features_v2 import (
    FEATURE_NAMES_V2,
    FEATURE_SET_VERSION,
    SURFACE_DIRT,
    SURFACE_TURF,
    TRACK_CONDITION_LABELS,
    TRACK_CONDITION_PROVENANCE,
    TRACK_CURRENT_DEPENDENT,
    build_features_v2,
    definition_sha256,
    normalize_track_code,
)
from keiba_ai.production_features_v2 import FEATURE_SPECS_V2
from keiba_ai.production_model_v2 import DEV_DATA_TO, ComparisonPeriods, ModelBundleV2, predict_frame_v2

# 当該レースの結果・市場・払戻の列（予測の出馬表と検査では空にする）。RA の馬場状態は別に扱う
POST_RACE_SOURCE_COLUMNS_V2 = ("result_abnormal_code", "finish_position", "last_3f_raw", "final_win_odds",
                               "final_popularity", "win_payout_yen",
                               # v4: コーナー通過順・脚質判定（レース後の値。過去走の集計にだけ使う）
                               "corner_1_raw", "corner_2_raw", "corner_3_raw", "corner_4_raw", "running_style",
                               # v5: 走破タイム（レース後の値。過去走のタイム指数にだけ使う）
                               "run_time_raw",
                               # v6: 着差・ラップ（レース後の値。過去走の集計にだけ使う）
                               "time_diff_raw", "margin_code", "lap_times_raw", "lap_count",
                               "race_first_3f_seconds", "race_last_3f_seconds")
RA_TRACK_COLUMNS = ("turf_condition_code", "dirt_condition_code")
TRACK_MODULE_MISSING_WARNING = "作業A の馬場状態データ（keiba_ai.track_conditions）が未統合のため、馬場状態は欠損扱いで予測します。"


# ---- 読み取り専用の接続・材料 --------------------------------------------------------------------------------


@contextmanager
def connect_read_only(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """SQLite を読み取り専用（mode=ro）で開く。表の作成・列の追加も行わない（db.connect は書き込みを伴うため使わない）。"""
    path = Path(db_path)
    if not path.is_file():
        raise KeibaAIError(f"データベースが見つかりません: {db_path}")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


_SOURCE_SQL_V2 = """
SELECT
    ra.race_id, ra.race_date, ra.race_key, ra.place_code, ra.race_number, ra.data_kubun AS race_data_kubun,
    ra.track_code, ra.surface, ra.distance_m, ra.registered_count, ra.grade_code, ra.race_type_code,
    ra.condition_code_2yo, ra.condition_code_3yo, ra.condition_code_4yo, ra.condition_code_5up,
    ra.condition_code_youngest, ra.fetched_at AS race_fetched_at,
    ru.horse_id, ru.horse_number, ru.horse_name, ru.frame_number, ru.sex_code, ru.age, ru.carried_weight,
    ru.jockey_code, ru.trainer_code, ru.apprentice_code, ru.abnormal_code AS card_abnormal_code, ru.fetched_at AS card_fetched_at,
    re.abnormal_code AS result_abnormal_code, re.finish_position, re.last_3f_raw,
    re.corner_1_raw, re.corner_2_raw, re.corner_3_raw, re.corner_4_raw, re.running_style, ru.blinker,
    re.run_time_raw, ru.body_weight_raw, ru.weight_change_sign, ru.weight_change_raw,
    rr.turf_condition_code, rr.dirt_condition_code,
    re.time_diff_raw, re.margin_code,
    rr.lap_times_raw, rr.lap_count, rr.first_3f_seconds AS race_first_3f_seconds, rr.last_3f_seconds AS race_last_3f_seconds,
    fo.win_odds AS final_win_odds, fo.popularity AS final_popularity,
    pw.payout_yen AS win_payout_yen, pr.race_id IS NOT NULL AS has_payout
FROM jv_runners ru
JOIN jv_races ra ON ra.race_id = ru.race_id
LEFT JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id
LEFT JOIN jv_race_results rr ON rr.race_id = ru.race_id
LEFT JOIN jv_final_win_odds fo ON fo.race_id = ru.race_id AND fo.horse_id = ru.horse_id
LEFT JOIN jv_payouts pw ON pw.race_id = ru.race_id AND pw.bet_type = 'win' AND pw.selection = ru.horse_number
LEFT JOIN jv_payout_races pr ON pr.race_id = ru.race_id
WHERE ra.race_date BETWEEN ? AND ?
  AND ra.place_code IN ({places})
  AND ra.data_kubun NOT IN ('0', '9', 'A', 'B')
  {extra}
ORDER BY ra.race_date, ra.race_id, ru.horse_number, ru.horse_id
"""
# jv_race_results から読む列は、RA の芝・ダート馬場状態の2列だけ（天候・出走頭数・入線頭数は読まない）
SOURCE_TEXT_COLUMNS_V2 = (*SOURCE_TEXT_COLUMNS, "trainer_code", "turf_condition_code", "dirt_condition_code", "apprentice_code",
                          "corner_1_raw", "corner_2_raw", "corner_3_raw", "corner_4_raw", "running_style", "blinker",
                          "run_time_raw", "body_weight_raw", "weight_change_sign", "weight_change_raw",
                          # v6: 着差とラップ（いずれもレース後の値。過去走の集計にだけ使い、当該レースでは空にする）
                          "time_diff_raw", "margin_code", "lap_times_raw")


def load_feature_source_v2(
    conn: sqlite3.Connection, from_date: str, to_date: str, race_ids: list[str] | None = None
) -> pd.DataFrame:
    places = ",".join(f"'{code}'" for code in JRA_PLACE_CODES)
    params: list[object] = [from_date, to_date]
    extra = ""
    if race_ids is not None:
        extra = f"AND ra.race_id IN ({','.join('?' for _ in race_ids)})"
        params += race_ids
    return pd.read_sql_query(_SOURCE_SQL_V2.format(places=places, extra=extra), conn, params=params,
                             dtype={c: "object" for c in SOURCE_TEXT_COLUMNS_V2})


def require_development_range(to_date: str) -> None:
    if to_date > DEV_DATA_TO:
        raise KeibaAIError(
            f"v2 の特徴量構築・学習・比較で読み込めるのは {DEV_DATA_TO} までです（指定: {to_date}）。2025年は読み込みません。"
        )


def load_development_source(conn: sqlite3.Connection, *, from_date: str = HISTORY_START, to_date: str = DEV_DATA_TO) -> pd.DataFrame:
    """学習・比較用の材料。SQL の期間の上限は 2024-12-31 に固定し、読み込んだ最終開催日も検査する。"""
    require_development_range(to_date)
    source = load_feature_source_v2(conn, from_date, to_date)
    if len(source) and str(source["race_date"].max()) > DEV_DATA_TO:
        raise KeibaAIError(f"読み込んだ材料に {DEV_DATA_TO} より後のレースが含まれています。")
    return source


def source_fingerprint_v2(conn: sqlite3.Connection, from_date: str, to_date: str) -> dict[str, list[object]]:
    fingerprint = source_fingerprint(conn, from_date, to_date)
    fingerprint["jv_race_results"] = list(conn.execute(
        "SELECT COUNT(*), MAX(t.record_created_date), MAX(t.fetched_at) FROM jv_race_results t"
        " JOIN jv_races ra ON ra.race_id = t.race_id WHERE ra.race_date BETWEEN ? AND ?", (from_date, to_date)).fetchone())
    return fingerprint


def cache_key_v2(fingerprint: dict[str, list[object]], from_date: str, to_date: str) -> str:
    import hashlib

    payload = {"feature_set": FEATURE_SET_VERSION, "definition": definition_sha256(FEATURE_SET_VERSION, FEATURE_SPECS_V2),
               "from": from_date, "to": to_date, "source": fingerprint}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def default_cache_dir_v2(db_path: str | Path) -> Path:
    return Path(db_path).parent / "features_v2"


@dataclass
class DatasetBuildV2:
    dataset: ModelDataset
    manifest: dict[str, object]
    from_cache: bool


def build_or_load_dataset_v2(
    conn: sqlite3.Connection, cache_dir: Path, *, to_date: str = DEV_DATA_TO, periods: ComparisonPeriods = ComparisonPeriods(),
    rebuild: bool = False,
) -> DatasetBuildV2:
    """2017年〜to_date（2024-12-31 まで）の材料から v2 の評価表（2018年〜）を作り、v2 専用のキャッシュに保存する。"""
    require_development_range(to_date)
    fingerprint = source_fingerprint_v2(conn, periods.history_start, to_date)
    key = cache_key_v2(fingerprint, periods.history_start, to_date)
    path = cache_dir / f"{FEATURE_SET_VERSION}_dataset_{key[:16]}.pkl"
    manifest_path = path.with_suffix(".json")
    if path.is_file() and manifest_path.is_file() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("feature_set_version") != FEATURE_SET_VERSION or manifest.get("source_max_race_date", "") > DEV_DATA_TO:
            raise KeibaAIError(f"v2 のキャッシュの内容が想定と違います: {manifest_path}")
        with path.open("rb") as f:
            dataset = pickle.load(f)
        return DatasetBuildV2(dataset, manifest, from_cache=True)

    started = time.perf_counter()
    source = load_development_source(conn, from_date=periods.history_start, to_date=to_date)
    loaded = time.perf_counter()
    if source.empty:
        raise KeibaAIError("特徴量の材料になる過去データがありません。")
    features = build_features_v2(source)
    built = time.perf_counter()
    dataset = prepare_model_dataset(source, features, periods.fit_from, to_date)
    prepared = time.perf_counter()
    frame = dataset.frame
    manifest: dict[str, object] = {
        "created_at": db.now_iso(),
        "feature_set_version": FEATURE_SET_VERSION,
        "feature_definition_sha256": definition_sha256(FEATURE_SET_VERSION, FEATURE_SPECS_V2),
        "cache_key": key,
        "history_from": periods.history_start,
        "dataset_from": periods.fit_from,
        "dataset_to": to_date,
        "source_query": {"from": periods.history_start, "to": to_date,
                         "note": "SQL の race_date の上限を 2024-12-31 に固定。2025年は読み込まない。"},
        "source_max_race_date": str(source["race_date"].max()),
        "dataset_max_race_date": str(frame["race_date"].max()) if len(frame) else None,
        "source_fingerprint": fingerprint,
        "source_rows": int(len(source)),
        "dataset_rows": int(len(frame)),
        "dataset_races": int(frame["race_id"].nunique()),
        "races_excluded_by_reason": dataset.races_by_reason,
        "rows_excluded_by_abnormal_code": dataset.rows_by_code,
        "abnormal_rows_kept": dataset.kept_abnormal_rows,
        "track_condition_provenance": TRACK_CONDITION_PROVENANCE,
        "seconds": {"load_sql": round(loaded - started, 1), "features": round(built - loaded, 1),
                    "prepare": round(prepared - built, 1)},
        "file": path.name,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return DatasetBuildV2(dataset, manifest, from_cache=False)


# ---- 未来情報の実データ検査 --------------------------------------------------------------------------------


def _mismatches(left: pd.DataFrame, right: pd.DataFrame, names: tuple[str, ...]) -> dict[str, int]:
    categorical = set(get_feature_set(FEATURE_SET_VERSION).categorical)
    result: dict[str, int] = {}
    for name in names:
        if name in categorical:
            same = (left[name].astype(str) == right[name].astype(str)).to_numpy()
        else:
            same = np.isclose(left[name].to_numpy(dtype=float), right[name].to_numpy(dtype=float), equal_nan=True, rtol=0, atol=1e-12)
        if not same.all():
            result[name] = int((~same).sum())
    return result


def leak_check_v2(conn: sqlite3.Connection, check_date: str, *, to_date: str = DEV_DATA_TO) -> dict[str, object]:
    """実データで v2 の未来情報を検査する。

    A: 2017年〜to_date の材料で作った特徴量
    B: 2017年〜check_date の材料で、check_date 当日の行の結果・オッズ・払戻を空にした特徴量 → A と全特徴量が一致すること
    C: B からさらに check_date 当日の RA 馬場状態を空にした特徴量 → 当該レースの馬場状態に依存する特徴量以外は A と一致すること
       （過去走・騎手の集計に当日の馬場状態が入っていないことの確認）
    """
    require_development_range(to_date)
    full_source = load_development_source(conn, to_date=to_date)
    full = build_features_v2(full_source)
    cut = full_source[full_source["race_date"] <= check_date].copy()
    on_date = cut["race_date"] == check_date
    if not on_date.any():
        raise KeibaAIError(f"{check_date} のレースが保存されていません。")
    cut.loc[on_date, list(POST_RACE_SOURCE_COLUMNS_V2)] = None
    partial = build_features_v2(cut)
    no_track = cut.copy()
    no_track.loc[on_date, list(RA_TRACK_COLUMNS)] = None
    partial_no_track = build_features_v2(no_track)
    index = on_date[on_date].index
    left = full.loc[index]
    other = tuple(n for n in FEATURE_NAMES_V2 if n not in TRACK_CURRENT_DEPENDENT)
    return {
        "check_date": check_date,
        "rows": int(on_date.sum()),
        "mismatched_after_removing_results": _mismatches(left, partial.loc[index], FEATURE_NAMES_V2),
        "mismatched_non_current_track_after_removing_track": _mismatches(left, partial_no_track.loc[index], other),
        "current_track_features_changed": _mismatches(left, partial_no_track.loc[index], TRACK_CURRENT_DEPENDENT),
    }


# ---- 発走前の馬場状態（provider） ----------------------------------------------------------------------------


class TrackConditionSnapshotLike(Protocol):
    race_date: str
    place_code: str
    surface: str
    condition_code: str
    condition_label: str
    official_timestamp: str | None
    fetched_at: str
    data_kubun: str
    source: str


TrackConditionProvider = Callable[..., "TrackConditionSnapshotLike | None"]


@dataclass
class ProviderStatus:
    available: bool
    note: str


def default_track_condition_provider() -> tuple[TrackConditionProvider | None, ProviderStatus]:
    """作業A の keiba_ai.track_conditions.latest_track_condition を遅延 import する。無ければ明示の警告を出して None。"""
    try:
        from keiba_ai.track_conditions import latest_track_condition_with_initial_state  # type: ignore[import-not-found]
    except ImportError:
        warnings.warn(TRACK_MODULE_MISSING_WARNING, UserWarning, stacklevel=2)
        return None, ProviderStatus(available=False, note=TRACK_MODULE_MISSING_WARNING)
    # 本番予測は発表時刻の無い前日初期状態も使う版（取得時刻が予測時刻以前のときだけ。2026-09-17 決定）
    return latest_track_condition_with_initial_state, ProviderStatus(
        available=True, note="keiba_ai.track_conditions.latest_track_condition_with_initial_state")


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.astimezone()


TRACK_SOURCE_TIMED = "timed_announcement"
TRACK_SOURCE_INITIAL = "initial_undated"
TRACK_SOURCE_MISSING = "missing"


@dataclass(frozen=True)
class TrackConditionUsed:
    race_id: str
    surface: str
    code: str  # "1"〜"4"、欠損は ""
    label: str
    status: str  # announced / not_announced / provider_unavailable / unknown_code
    official_timestamp: str | None
    fetched_at: str | None
    source: str | None
    # 情報源: timed_announcement（発表時刻付き）/ initial_undated（発表時刻の無い初期状態）/ missing（欠損）
    selection_source: str = TRACK_SOURCE_MISSING
    available_at: str | None = None  # 予測で採用した「利用可能になった時刻」（発表時刻付き: 発表と取得の遅い方、初期状態: 取得時刻）
    as_of: str | None = None  # 予測時刻
    initial_state_used: bool = False


def lookup_track_conditions(
    conn: sqlite3.Connection, races: pd.DataFrame, *, as_of: str, provider: TrackConditionProvider | None,
) -> dict[str, TrackConditionUsed]:
    """各レースについて、as_of 以前に発表・取得された最新の馬場状態を provider から取る（芝は芝、ダートはダート）。

    provider が as_of より後の発表・取得を返したら LeakageError（未来の発表は使わない）。
    """
    as_of_time = _parse_time(as_of)
    used: dict[str, TrackConditionUsed] = {}
    for r in races.drop_duplicates("race_id").itertuples(index=False):
        race_id, surface = str(r.race_id), str(r.surface or "").strip()
        if provider is None:
            used[race_id] = TrackConditionUsed(race_id, surface, "", "欠損", "provider_unavailable", None, None, None, as_of=as_of)
            continue
        if surface not in (SURFACE_TURF, SURFACE_DIRT):
            used[race_id] = TrackConditionUsed(race_id, surface, "", "欠損", "not_turf_or_dirt", None, None, None, as_of=as_of)
            continue
        snapshot = provider(conn, race_date=str(r.race_date), place_code=str(r.place_code), surface=surface, as_of=as_of)
        if snapshot is None:
            used[race_id] = TrackConditionUsed(race_id, surface, "", "欠損", "not_announced", None, None, None, as_of=as_of)
            continue
        if (str(snapshot.race_date), str(snapshot.place_code), str(snapshot.surface)) != (str(r.race_date), str(r.place_code), surface):
            raise KeibaAIError(f"馬場状態の発表が対象レース（{r.race_date} {r.place_code} {surface}）と一致しません。")
        for label, stamp in (("発表時刻", snapshot.official_timestamp), ("取得時刻", snapshot.fetched_at)):
            moment = _parse_time(stamp)
            if moment is not None and as_of_time is not None and moment > as_of_time:
                raise LeakageError(f"予測時刻 {as_of} より後の馬場状態（{label} {stamp}）は使えません。")
        if _parse_time(snapshot.fetched_at) is None:
            raise LeakageError("取得時刻の無い馬場状態は、予測時刻以前に利用できたと確認できないため使えません。")
        code = normalize_track_code(snapshot.condition_code)
        status = "announced" if code else ("not_announced" if not str(snapshot.condition_code).strip() else "unknown_code")
        if snapshot.official_timestamp:
            source = TRACK_SOURCE_TIMED
            available_at = max((snapshot.official_timestamp, snapshot.fetched_at), key=lambda t: _parse_time(t))  # type: ignore[arg-type,return-value]
        else:
            source = TRACK_SOURCE_INITIAL  # 発表時刻の無い初期状態: 取得時刻から利用可能
            available_at = snapshot.fetched_at
        if not code:
            source = TRACK_SOURCE_MISSING  # 記録はあっても有効な馬場状態が無い（未発表・不明）
        used[race_id] = TrackConditionUsed(
            race_id, surface, code, TRACK_CONDITION_LABELS.get(code, "欠損"), status,
            snapshot.official_timestamp, snapshot.fetched_at, snapshot.source,
            selection_source=source, available_at=available_at, as_of=as_of,
            initial_state_used=source == TRACK_SOURCE_INITIAL,
        )
    return used


def apply_track_conditions(card: pd.DataFrame, used: dict[str, TrackConditionUsed]) -> pd.DataFrame:
    """出馬表の行の RA 馬場状態の列を空にしてから、発走前の発表の値を芝なら turf、ダートなら dirt に入れる。"""
    result = card.copy()
    result["turf_condition_code"] = None
    result["dirt_condition_code"] = None
    codes = result["race_id"].map(lambda race_id: used[str(race_id)].code if str(race_id) in used else "")
    surface = result["surface"].fillna("").astype(str).str.strip()
    result.loc[surface == SURFACE_TURF, "turf_condition_code"] = codes[surface == SURFACE_TURF]
    result.loc[surface == SURFACE_DIRT, "dirt_condition_code"] = codes[surface == SURFACE_DIRT]
    result["turf_condition_code"] = result["turf_condition_code"].astype(object)
    result["dirt_condition_code"] = result["dirt_condition_code"].astype(object)
    return result


# ---- 予測 -----------------------------------------------------------------------------------------------


@dataclass
class PredictionOutcomeV2:
    predicted_at: str
    table: pd.DataFrame
    skipped_races: dict[str, str] = field(default_factory=dict)
    scratched: dict[str, list[str]] = field(default_factory=dict)
    latest_result_date: str | None = None
    history_gap_days: int | None = None
    track_conditions: dict[str, TrackConditionUsed] = field(default_factory=dict)
    provider_status: ProviderStatus | None = None
    saved_rows: int = 0
    features: pd.DataFrame | None = None  # 予測に使った出馬表の特徴量（時点モデルの入力。保存はしない）


PREDICTION_V2_COLUMNS = (
    "race_id", "horse_number", "win_probability", "model_version", "predicted_at", "raw_win_probability", "horse_id",
    "ev_threshold", "ev_odds_cap", "input_snapshot_at", "history_through", "model_sha256", "feature_set_version",
    "track_condition_code", "track_condition_status", "track_condition_announced_at",
    "track_condition_source", "track_condition_fetched_at", "track_condition_available_at", "track_condition_as_of",
    "track_condition_initial_used",
)


def save_win_predictions_v2(conn: sqlite3.Connection, rows: list[dict[str, object]]) -> int:
    """v2 の予測を win_predictions に追記する（上書きしない）。モデル版・特徴量版は必須。"""
    for row in rows:
        if not str(row.get("model_version") or "").strip() or not str(row.get("feature_set_version") or "").strip():
            raise ValueError("v2 の予測にはモデル版（model_version）と特徴量版（feature_set_version）が必要です")
    before = conn.total_changes
    with conn:
        conn.executemany(
            f"INSERT OR IGNORE INTO win_predictions ({', '.join(PREDICTION_V2_COLUMNS)})"
            f" VALUES ({', '.join(':' + c for c in PREDICTION_V2_COLUMNS)})",
            [{c: row.get(c) for c in PREDICTION_V2_COLUMNS} for row in rows],
        )
    return conn.total_changes - before


def predict_and_save_v2(
    conn: sqlite3.Connection, bundle: ModelBundleV2, races: pd.DataFrame, *, save: bool = True,
    predicted_at: str | None = None, track_provider: TrackConditionProvider | None | str = "default",
) -> PredictionOutcomeV2:
    """保存済みの出馬表に v2 モデルで予測し、win_predictions に追記する。

    材料は「2017年〜対象日の前日」の過去走と、対象レースの出馬表（結果・オッズ・払戻・RA の馬場状態は空にする）。
    当該レースの馬場状態は track_provider から、予測時刻（predicted_at）以前の最新の発表だけを入れる。
    track_provider="default" は作業A の関数を遅延 import する（無ければ警告して欠損扱い）。
    """
    stamp = predicted_at or db.now_iso()
    outcome = PredictionOutcomeV2(predicted_at=stamp, table=pd.DataFrame())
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

    card = load_feature_source_v2(conn, race_date, race_date, race_ids=eligible)
    card[list(POST_RACE_SOURCE_COLUMNS_V2)] = None
    for _, rows in card.groupby("race_id"):
        if (rows["horse_number"].fillna("00") == "00").any():
            outcome.skipped_races[str(rows["race_key"].iloc[0])] = "馬番が未確定（出走馬名表の段階）"
    card = card[~card["race_key"].isin(outcome.skipped_races)]
    scratched = card["card_abnormal_code"].fillna("").str.strip().isin(REFUND_CODES)
    for key, rows in card[scratched].groupby("race_key"):
        outcome.scratched[str(key)] = sorted(rows["horse_number"].tolist())
    card = card[~scratched]
    for _, rows in card.groupby("race_id"):
        if len(rows) < 2:
            outcome.skipped_races[str(rows["race_key"].iloc[0])] = "出走予定馬が2頭未満"
    card = card[~card["race_key"].isin(outcome.skipped_races)].reset_index(drop=True)
    if card.empty:
        return outcome

    if track_provider == "default":
        provider, outcome.provider_status = default_track_condition_provider()
    else:
        provider = track_provider  # type: ignore[assignment]
        outcome.provider_status = ProviderStatus(available=provider is not None,
                                                 note="指定された provider" if provider is not None else "provider なし（欠損扱い）")
    outcome.track_conditions = lookup_track_conditions(conn, card, as_of=stamp, provider=provider)
    card = apply_track_conditions(card, outcome.track_conditions)

    day_before = (date.fromisoformat(race_date) - timedelta(days=1)).isoformat()
    history = load_feature_source_v2(conn, HISTORY_START, day_before)
    with_results = history["result_abnormal_code"].notna()
    outcome.latest_result_date = str(history.loc[with_results, "race_date"].max()) if with_results.any() else None
    if outcome.latest_result_date:
        outcome.history_gap_days = (date.fromisoformat(race_date) - date.fromisoformat(outcome.latest_result_date)).days
    source = pd.concat([history, card], ignore_index=True)
    # モデルに登録された特徴量セットで作る（v2 は build_features_v2 と同じ列・値。v3 LightGBM もこの経路を使う）
    # 血統・調教のように DB を読む特徴量セットには、接続と「ここから後ろが対象レース」の位置を渡す
    # （それ以外の特徴量セットは、これまでどおり材料だけで作る。値も変わらない）
    features = bundle.feature_set.build(source, conn, target_from=len(history)).iloc[len(history):].reset_index(drop=True)

    outcome.features = features
    result = predict_frame_v2(bundle, features)
    result["race_key"] = card["race_key"].to_numpy()
    result["horse_name"] = card["horse_name"].to_numpy()
    result["flag_no_history"] = features["flag_no_history"].to_numpy()
    result["career_starts"] = features["career_starts"].to_numpy()
    result["track_condition"] = features["track_condition"].to_numpy()
    for column, attribute in (("track_condition_status", "status"), ("track_condition_source", "selection_source"),
                              ("track_condition_announced_at", "official_timestamp"), ("track_condition_fetched_at", "fetched_at"),
                              ("track_condition_available_at", "available_at"), ("track_condition_as_of", "as_of"),
                              ("track_condition_initial_used", "initial_state_used")):
        result[column] = result["race_id"].map(lambda r, a=attribute: getattr(outcome.track_conditions[str(r)], a)).to_numpy()
    snapshot = max(str(card["card_fetched_at"].max()), str(card["race_fetched_at"].max()))
    outcome.table = result.sort_values(["race_key", "horse_number"], kind="stable").reset_index(drop=True)
    if save:
        rows = []
        for r in outcome.table.itertuples(index=False):
            used = outcome.track_conditions[str(r.race_id)]
            rows.append({
                "race_id": r.race_id, "horse_number": r.horse_number, "win_probability": float(r.p),
                "raw_win_probability": float(r.q), "horse_id": r.horse_id, "model_version": bundle.version,
                "ev_threshold": None, "ev_odds_cap": None, "input_snapshot_at": snapshot,
                "history_through": outcome.latest_result_date, "model_sha256": bundle.metadata["model_sha256"],
                "predicted_at": stamp, "feature_set_version": bundle.feature_set.version,
                "track_condition_code": used.code or None, "track_condition_status": used.status,
                "track_condition_announced_at": used.official_timestamp,
                "track_condition_source": used.selection_source, "track_condition_fetched_at": used.fetched_at,
                "track_condition_available_at": used.available_at, "track_condition_as_of": used.as_of,
                "track_condition_initial_used": int(used.initial_state_used),
            })
        outcome.saved_rows = save_win_predictions_v2(conn, rows)
    return outcome
