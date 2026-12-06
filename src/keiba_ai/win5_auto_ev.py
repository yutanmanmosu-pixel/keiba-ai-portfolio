"""WIN5「期待値重視」モードの11時前後自動スナップショット（2026-09-26導入）。

背景: 2026-09-26 は predict-win5 --save を手動実行しただけで、期待値重視モード（win5_ev）は
「表示するだけ」で保存しなかった。2026-09-27以降は次の流れを人手を介さず自動化する:

  朝: fetch-win5 でその日のWIN5対象5レースを確定し、predict-win5 --save でAI予測を保存する
      （まだ現在オッズは使わない＝早期予想のまま）。
  11:00 前後: 対象5レースだけの現在単勝オッズを能動取得する。5レース全て揃うまで
      11:00 / 11:05 / 11:10 / 11:15 の周期で再試行する（本モジュールはJV-Linkへの1回ぶんの
      取得だけを行い、再試行の周期そのものは呼び出し側＝Windows タスクスケジューラに任せる。
      冪等でどの時点で何度呼ばれても安全 -- 既に全部揃っていれば何もしない）。
  揃った最初の時点: 朝のAI勝率と現在オッズから期待値重視プラン（win5_ev.compare_modes と同じロジック、
      変更なし）を作り、win5_ev_auto_snapshots に保存する。
      predicted_at（AI予測時刻）・odds_acquired_at（オッズ取得時刻）・decision_confirmed_at（確定時刻）
      の3つを分けて記録する。一度保存したら、後から取得したオッズで上書きしない（追記のみ・1日1回）。

JV-Linkへのアクセスは必ず `jvlink_lock.jvlink_exclusive`（RESEARCH_TIMEOUT_SECONDS）を経由する
（本番の run-timepoints を待たせすぎないように、取れなければ諦めて次の呼び出しに回す）。
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from keiba_ai import db
from keiba_ai.errors import KeibaAIError
from keiba_ai.jvlink_client import JvLinkSession
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_lock import RESEARCH_TIMEOUT_SECONDS
from keiba_ai.win5 import LEGS
from keiba_ai.win5_commands import build_win5_view, load_saved_legs, save_win5_prediction, win5_legs

DEFAULT_POINTS = 32
LOCK_LABEL = "win5_auto_ev"


def is_win5_day(conn: sqlite3.Connection, race_date: str) -> bool:
    """`jv_win5_events` に既に取り込み済みかどうか（fetch-win5 実行後に判定できる）。"""
    win5_id = race_date.replace("-", "")
    row = conn.execute("SELECT 1 FROM jv_win5_events WHERE win5_id = ?", (win5_id,)).fetchone()
    return row is not None


# ---- 朝: 対象5レース確定 + AI予測保存 -----------------------------------------------------------------


def fetch_win5_card(session: JvLinkSession, conn: sqlite3.Connection, race_date: str) -> bool:
    """0B51 でその日のWIN5対象5レースを取り込む。戻り値は「その日にWIN5があったか」。"""
    from keiba_ai.jv_service import fetch_win5

    win5_id = race_date.replace("-", "")
    result = fetch_win5(session, conn, win5_id)
    if result.outcome.status == "no_data":
        return is_win5_day(conn, race_date)  # 前回までに取り込み済みなら、当日の再取得が no_data でも WIN5 の日ではある
    return True


def morning_predict_if_needed(conn: sqlite3.Connection, race_date: str, *, points: int = DEFAULT_POINTS,
                              models_dir: Path | None = None) -> dict[str, object] | None:
    """朝のAI予測（勝率重視・現在オッズ不使用）がまだ無ければ作って保存する。既にあれば何もしない（冪等）。

    戻り値: 保存した/既にあった予測の要約。WIN5対象5レースがDBに無ければ None。
    """
    from keiba_ai.win5_commands import WIN5_MODELS_DIR

    prediction, _legs = load_saved_legs(conn, race_date)
    if prediction is not None:
        return {"created": False, "prediction_id": prediction["win5_prediction_id"], "predicted_at": prediction["predicted_at"]}
    if len(win5_legs(conn, race_date)) != LEGS:
        return None
    view = build_win5_view(conn, race_date=race_date, points=points, models_dir=models_dir or WIN5_MODELS_DIR)
    prediction_id = save_win5_prediction(conn, view)
    return {"created": True, "prediction_id": prediction_id, "predicted_at": view["predicted_at"]}


# ---- 11:00前後: 現在オッズの能動取得（1回ぶん。再試行の周期は呼び出し側） -----------------------------------


def fetch_leg_odds_once(session: JvLinkSession, conn: sqlite3.Connection, race_ids: list[str]) -> dict[str, str]:
    """5レースぶんの現在単勝オッズ（0B31）を1回ずつ取得する（無いものは無いままでよい。例外は個別に吸収する）。

    戻り値: race_id -> 状態（"ok" / "no_data" / エラーメッセージ）。呼び出し元はこれをログに残せる。
    """
    from keiba_ai.jv_service import fetch_win_odds

    statuses: dict[str, str] = {}
    for race_id in race_ids:
        try:
            result = fetch_win_odds(session, conn, race_id, "0B31")
            statuses[race_id] = result.outcome.status
        except JvLinkError as exc:  # noqa: PERF203  1レースの失敗で残り4レースを諦めない
            statuses[race_id] = f"error: {exc}"
    return statuses


def legs_ready(conn: sqlite3.Connection, race_ids: list[str]) -> bool:
    """5レース全てに現在オッズ（odds_snapshots）が保存済みか。"""
    from keiba_ai import win5_ev

    odds = win5_ev.load_current_odds(conn, race_ids)
    return len(race_ids) == LEGS and all(race_id in odds and odds[race_id].odds for race_id in race_ids)


def try_fetch_current_odds(conn: sqlite3.Connection, race_date: str, *,
                           lock_timeout_seconds: float = RESEARCH_TIMEOUT_SECONDS,
                           session_factory=None) -> dict[str, object]:
    """11:00前後の1回ぶんの試行: 対象5レースの現在オッズ取得を試み、揃ったかどうかを返す。

    JV-Linkが他プロセス使用中で取れない場合は例外を出さず「busy」として返す（呼び出し元は次の周期に回す）。
    """
    from keiba_ai.jv_commands import open_session as _default_open_session

    open_session = session_factory or (lambda: _default_open_session(lock_timeout_seconds=lock_timeout_seconds, lock_label=LOCK_LABEL))
    legs = win5_legs(conn, race_date)
    if len(legs) != LEGS:
        return {"win5_day": False, "ready": False}
    race_ids = [str(leg["race_id"]) for leg in legs]
    try:
        with open_session() as session:
            statuses = fetch_leg_odds_once(session, conn, race_ids)
    except JvLinkError as exc:
        return {"win5_day": True, "ready": legs_ready(conn, race_ids), "busy": True, "error": str(exc)}
    return {"win5_day": True, "ready": legs_ready(conn, race_ids), "busy": False, "statuses": statuses}


# ---- 揃った時点: 期待値重視プランの構築・保存（追記のみ・1日1回） ---------------------------------------------


def existing_snapshot(conn: sqlite3.Connection, race_date: str) -> sqlite3.Row | None:
    """既に11時snapshotが保存済みか（保存済みなら二度と作り直さない＝後から取得したオッズで上書きしない）。"""
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM win5_ev_auto_snapshots WHERE race_date = ? ORDER BY win5_ev_snapshot_id DESC LIMIT 1",
                       (race_date,)).fetchone()
    return row


def save_ev_snapshot(conn: sqlite3.Connection, *, win5_id: str, race_date: str, based_on_prediction_id: int,
                     ai_predicted_at: str, odds_acquired_at: str, decision_confirmed_at: str,
                     plan: dict[str, object], method: str, min_coverage: float, hit_floor_ratio: float) -> int:
    legs_payload = [{"leg": leg["leg"], "race_id": leg["race_id"], "coverage": leg["coverage"],
                     "horse_numbers": leg["horse_numbers"]} for leg in plan["legs"]]  # type: ignore[index]
    with conn:
        cursor = conn.execute(
            "INSERT INTO win5_ev_auto_snapshots (win5_id, race_date, based_on_prediction_id, ai_predicted_at,"
            " odds_acquired_at, decision_confirmed_at, method, min_coverage, hit_floor_ratio, max_points,"
            " total_points, hit_probability, baseline_hit_probability, legs_json, note)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (win5_id, race_date, based_on_prediction_id, ai_predicted_at, odds_acquired_at, decision_confirmed_at,
             method, min_coverage, hit_floor_ratio, plan["max_points"], plan["total_points"], plan["hit_probability"],
             plan["baseline_hit_probability"], json.dumps(legs_payload, ensure_ascii=False),
             "11時前後の現在オッズが揃った時点の自動スナップショット（自動購入は行わない）"))
    return int(cursor.lastrowid)


def build_and_save_ev_snapshot(conn: sqlite3.Connection, race_date: str, *, points: int | None = None,
                               method: str | None = None, min_coverage: float | None = None,
                               hit_floor_ratio: float | None = None, now: str | None = None) -> dict[str, object]:
    """現在オッズが5レース分揃っている前提で、期待値重視プランを作って保存する（冪等: 既にあれば何もしない）。

    win5_ev.compare_modes をそのまま使う（既存WIN5ロジック・モデル・閾値は変更しない）。
    """
    from keiba_ai import win5_ev

    existing = existing_snapshot(conn, race_date)
    if existing is not None:
        return {"created": False, "reason": "already_saved", "win5_ev_snapshot_id": existing["win5_ev_snapshot_id"]}

    prediction, legs = load_saved_legs(conn, race_date)
    if prediction is None:
        raise KeibaAIError(f"{race_date} の朝のWIN5予測（win5_predictions）がありません。先に morning_predict_if_needed を実行してください。")
    race_ids = [str(leg["race_id"]) for leg in legs]
    settings = win5_ev.load_settings()
    method = method or settings["method"]  # type: ignore[assignment]
    min_coverage = settings["min_coverage"] if min_coverage is None else min_coverage  # type: ignore[assignment]
    hit_floor_ratio = settings["hit_floor_ratio"] if hit_floor_ratio is None else hit_floor_ratio  # type: ignore[assignment]
    odds = win5_ev.load_current_odds(conn, race_ids)
    if not legs_ready(conn, race_ids):
        raise KeibaAIError(f"{race_date} は現在オッズが5レース分揃っていません（{len(odds)}/{LEGS}）。")
    markets = win5_ev.leg_markets(legs, odds)
    comparison = win5_ev.compare_modes(markets, points or prediction["max_points"], method=method,
                                       min_coverage=min_coverage, hit_floor_ratio=hit_floor_ratio)
    plan = comparison["ev_mode"]
    odds_acquired_at = max((market.odds_as_of for market in markets if market.odds_as_of), default=db.now_iso())
    decision_confirmed_at = now or db.now_iso()
    snapshot_id = save_ev_snapshot(
        conn, win5_id=race_date.replace("-", ""), race_date=race_date,
        based_on_prediction_id=prediction["win5_prediction_id"], ai_predicted_at=prediction["predicted_at"],
        odds_acquired_at=odds_acquired_at, decision_confirmed_at=decision_confirmed_at, plan=plan,
        method=method, min_coverage=min_coverage, hit_floor_ratio=hit_floor_ratio)
    return {"created": True, "win5_ev_snapshot_id": snapshot_id, "ai_predicted_at": prediction["predicted_at"],
            "odds_acquired_at": odds_acquired_at, "decision_confirmed_at": decision_confirmed_at, "plan": plan}
