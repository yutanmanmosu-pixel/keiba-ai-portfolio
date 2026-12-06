"""発走前の並行予測: 同じレースに v1（本番モデル設定のモデル）と v2 HGB（登録済みの実験モデル）を、別のモデル版として保存する。

- 予測時刻は1回の実行で1つ（v1 と v2 で同じ）。発走時刻以後・発走時刻不明のレースは保存しない。
- v1 → v2 の順に実行する。片方が失敗しても、もう片方の結果はそのまま記録し、失敗を完了扱いにしない。
- v2 の馬場状態は予測時刻以前に取得したものだけ（keiba_ai.production_service_v2.lookup_track_conditions）。
- --only-if-track-changed: 直前に保存した v2 予測と馬場状態（コード・情報源・発表時刻）が同じレースは保存しない。
  変わったレースだけ、新しい予測時刻の行を追加する（過去の予測は上書きしない）。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from keiba_ai.prediction_timing import split_started_races

MODEL_V1 = "v1"
MODEL_V2 = "v2"
STATUS_SAVED = "saved"
STATUS_NOT_SAVED = "not_saved"  # --no-save
STATUS_NO_TARGET = "no_target"
STATUS_FAILED = "failed"


@dataclass
class ModelRun:
    label: str
    status: str
    model_version: str | None = None
    saved_rows: int = 0
    predicted_races: list[str] = field(default_factory=list)
    skipped_races: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    outcome: object | None = None

    @property
    def ok(self) -> bool:
        return self.status in (STATUS_SAVED, STATUS_NOT_SAVED, STATUS_NO_TARGET)


@dataclass
class ForwardPrediction:
    predicted_at: str
    blocked_races: dict[str, str]
    runs: dict[str, ModelRun]

    @property
    def complete(self) -> bool:
        return all(run.ok for run in self.runs.values())


def _status(saved_rows: int, predicted: list[str], save: bool) -> str:
    if not predicted:
        return STATUS_NO_TARGET
    return STATUS_SAVED if save else STATUS_NOT_SAVED


def latest_saved_track(conn: sqlite3.Connection, race_id: str, model_version: str) -> tuple[str, str, str, str] | None:
    row = conn.execute(
        "SELECT COALESCE(track_condition_code, ''), COALESCE(track_condition_source, ''),"
        " COALESCE(track_condition_announced_at, ''), predicted_at FROM win_predictions"
        " WHERE race_id = ? AND model_version = ? ORDER BY predicted_at DESC LIMIT 1",
        (race_id, model_version),
    ).fetchone()
    return tuple(str(v) for v in row) if row else None  # type: ignore[return-value]


def races_with_changed_track(
    conn: sqlite3.Connection, races: pd.DataFrame, *, model_version: str, as_of: str, provider: object,
) -> tuple[pd.DataFrame, dict[str, str]]:
    from keiba_ai.production_service_v2 import lookup_track_conditions

    if races.empty:
        return races, {}
    used = lookup_track_conditions(conn, races, as_of=as_of, provider=provider)  # type: ignore[arg-type]
    keep, unchanged = [], {}
    for r in races.itertuples(index=False):
        current = used[str(r.race_id)]
        previous = latest_saved_track(conn, str(r.race_id), model_version)
        now_key = (current.code or "", current.selection_source or "", current.official_timestamp or "")
        if previous is not None and previous[:3] == now_key:
            unchanged[str(r.race_key)] = f"馬場状態に変化なし（{current.label}、前回の v2 予測 {previous[3]}）"
            keep.append(False)
        else:
            keep.append(True)
    return races[keep].reset_index(drop=True), unchanged


def predict_forward(
    conn: sqlite3.Connection,
    races: pd.DataFrame,
    *,
    now: datetime,
    which: tuple[str, ...] = (MODEL_V1, MODEL_V2),
    load_v1: Callable[[], object],
    load_v2: Callable[[], object],
    save: bool = True,
    only_if_track_changed: bool = False,
    track_provider: object = "default",
) -> ForwardPrediction:
    from keiba_ai.production_service import predict_and_save
    from keiba_ai.production_service_v2 import default_track_condition_provider, predict_and_save_v2

    stamp = now.isoformat(timespec="seconds")
    open_races, blocked = split_started_races(races, now)
    result = ForwardPrediction(predicted_at=stamp, blocked_races=blocked, runs={})

    if MODEL_V1 in which:
        run = ModelRun(MODEL_V1, STATUS_FAILED)
        try:
            bundle = load_v1()
            run.model_version = bundle.version  # type: ignore[attr-defined]
            if not open_races.empty:
                outcome = predict_and_save(conn, bundle, open_races, save=save, predicted_at=stamp)  # type: ignore[arg-type]
                run.outcome, run.saved_rows, run.skipped_races = outcome, outcome.saved_rows, dict(outcome.skipped_races)
                run.predicted_races = sorted(outcome.table["race_key"].unique()) if not outcome.table.empty else []
            run.status = _status(run.saved_rows, run.predicted_races, save)
        except Exception as error:  # 失敗は記録して v2 へ進む（成功扱いにしない）
            run.status, run.error = STATUS_FAILED, f"{type(error).__name__}: {getattr(error, 'message', None) or error}"
        result.runs[MODEL_V1] = run

    if MODEL_V2 in which:
        run = ModelRun(MODEL_V2, STATUS_FAILED)
        try:
            _registration, bundle = load_v2()  # type: ignore[misc]
            run.model_version = bundle.version
            provider = track_provider
            if provider == "default":
                provider, _status_note = default_track_condition_provider()
            targets = open_races
            if only_if_track_changed and not targets.empty:
                targets, unchanged = races_with_changed_track(conn, targets, model_version=bundle.version, as_of=stamp, provider=provider)
                run.skipped_races.update(unchanged)
            if not targets.empty:
                outcome = predict_and_save_v2(conn, bundle, targets, save=save, predicted_at=stamp, track_provider=provider)  # type: ignore[arg-type]
                run.outcome, run.saved_rows = outcome, outcome.saved_rows
                run.skipped_races.update(outcome.skipped_races)
                run.predicted_races = sorted(outcome.table["race_key"].unique()) if not outcome.table.empty else []
            run.status = _status(run.saved_rows, run.predicted_races, save)
        except Exception as error:
            run.status, run.error = STATUS_FAILED, f"{type(error).__name__}: {getattr(error, 'message', None) or error}"
        result.runs[MODEL_V2] = run
    return result
