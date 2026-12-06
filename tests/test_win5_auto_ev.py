"""win5_auto_ev.py のテスト。11時前後の自動スナップショットが、朝の予測を壊さず・後から取得したオッズで
上書きせず・冪等に動くことを確かめる（2026-09-26 導入。今日の手動 predict-win5 だけでは不十分という指摘への対応）。"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_win5_snapshot import RACE_DATE, WIN5_ID, _insert_cards, _view  # noqa: E402

from keiba_ai import db, win5_auto_ev  # noqa: E402
from keiba_ai.errors import KeibaAIError  # noqa: E402
from keiba_ai.win5_commands import save_win5_prediction  # noqa: E402

OTHER_DATE = "2026-09-14"


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "win5_auto_ev.db") as connection:
        yield connection


def _insert_odds(conn: sqlite3.Connection, race_ids: list[str], *, as_of: str = "2026-09-13T11:03:00+09:00") -> None:
    with conn:
        for race_id in race_ids:
            for number, odds_value in ((f"{n:02d}", 2.0 + n) for n in range(1, 5)):
                conn.execute(
                    "INSERT INTO odds_snapshots (race_id, bet_type, horse_number, odds, popularity, odds_status,"
                    " data_kubun, official_timestamp, fetched_at, source, content_hash)"
                    " VALUES (?, 'win', ?, ?, ?, 'ok', '2', ?, ?, 'test', ?)",
                    (race_id, number, odds_value, int(odds_value), as_of, as_of, f"{race_id}-{number}-{as_of}"))


# ---- is_win5_day -----------------------------------------------------------------------------------------


def test_is_win5_day_true_only_after_cards_are_inserted(conn: sqlite3.Connection) -> None:
    assert win5_auto_ev.is_win5_day(conn, RACE_DATE) is False
    _insert_cards(conn)
    with conn:
        conn.execute("INSERT INTO jv_win5_events (win5_id, race_date, data_kubun, record_created_date, fetched_at, source)"
                     " VALUES (?, ?, '1', '20260911', '2026-09-11T12:00:00+09:00', 'test')", (WIN5_ID, RACE_DATE))
    assert win5_auto_ev.is_win5_day(conn, RACE_DATE) is True
    assert win5_auto_ev.is_win5_day(conn, OTHER_DATE) is False


# ---- morning_predict_if_needed ----------------------------------------------------------------------------


def test_morning_predict_returns_none_when_no_target_races(conn: sqlite3.Connection) -> None:
    assert win5_auto_ev.morning_predict_if_needed(conn, RACE_DATE) is None


def test_morning_predict_is_idempotent_and_does_not_duplicate(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    prediction_id = save_win5_prediction(conn, _view(race_ids))
    result = win5_auto_ev.morning_predict_if_needed(conn, RACE_DATE)
    assert result == {"created": False, "prediction_id": prediction_id, "predicted_at": "2026-09-13T09:30:00+09:00"}
    count = conn.execute("SELECT COUNT(*) FROM win5_predictions").fetchone()[0]
    assert count == 1  # 既存があれば新規作成しない


# ---- legs_ready / fetch_leg_odds_once --------------------------------------------------------------------


def test_legs_ready_requires_all_five(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    assert win5_auto_ev.legs_ready(conn, race_ids) is False
    _insert_odds(conn, race_ids[:4])
    assert win5_auto_ev.legs_ready(conn, race_ids) is False  # 4/5 ではまだ
    _insert_odds(conn, race_ids[4:])
    assert win5_auto_ev.legs_ready(conn, race_ids) is True


def test_fetch_leg_odds_once_isolates_per_race_failures(conn: sqlite3.Connection, monkeypatch) -> None:
    from keiba_ai import win5_auto_ev as module
    from keiba_ai.jvlink_errors import JvLinkError

    race_ids = ["R1", "R2", "R3"]
    calls = []

    def fake_fetch_win_odds(session, connection, race_id, dataspec):  # noqa: ANN001, ARG001
        calls.append(race_id)
        if race_id == "R2":
            raise JvLinkError("JVRTOpen", -401)

        class _Result:
            class _Outcome:
                status = "ok"
            outcome = _Outcome()
        return _Result()

    monkeypatch.setattr("keiba_ai.jv_service.fetch_win_odds", fake_fetch_win_odds)
    statuses = module.fetch_leg_odds_once(object(), conn, race_ids)
    assert calls == race_ids  # R2 の失敗で R3 を諦めない
    assert statuses["R1"] == "ok" and statuses["R3"] == "ok"
    assert statuses["R2"].startswith("error:")


# ---- try_fetch_current_odds: busyを吸収して次回に回す ----------------------------------------------------


def test_try_fetch_current_odds_reports_busy_without_raising(conn: sqlite3.Connection) -> None:
    from keiba_ai.jvlink_lock import JvLinkBusyError

    race_ids = _insert_cards(conn)

    class _AlwaysBusySession:
        def __enter__(self):  # noqa: ANN204
            raise JvLinkBusyError(1.0, "test")

        def __exit__(self, *exc):  # noqa: ANN002, ANN204
            return False

    result = win5_auto_ev.try_fetch_current_odds(conn, RACE_DATE, session_factory=lambda: _AlwaysBusySession())
    assert result == {"win5_day": True, "ready": False, "busy": True, "error": str(JvLinkBusyError(1.0, "test"))}


def test_try_fetch_current_odds_not_win5_day_when_no_cards(conn: sqlite3.Connection) -> None:
    result = win5_auto_ev.try_fetch_current_odds(conn, RACE_DATE, session_factory=lambda: (_ for _ in ()).throw(AssertionError))
    assert result == {"win5_day": False, "ready": False}  # 対象5レースが無ければセッションすら開かない


# ---- build_and_save_ev_snapshot: 本体 ----------------------------------------------------------------------


def test_build_and_save_ev_snapshot_requires_morning_prediction_first(conn: sqlite3.Connection) -> None:
    _insert_cards(conn)
    with pytest.raises(KeibaAIError, match="朝のWIN5予測"):
        win5_auto_ev.build_and_save_ev_snapshot(conn, RACE_DATE)


def test_build_and_save_ev_snapshot_requires_all_odds_ready(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    save_win5_prediction(conn, _view(race_ids))
    _insert_odds(conn, race_ids[:3])
    with pytest.raises(KeibaAIError, match="揃っていません"):
        win5_auto_ev.build_and_save_ev_snapshot(conn, RACE_DATE)


def test_build_and_save_ev_snapshot_records_three_distinct_timestamps(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    view = _view(race_ids)
    prediction_id = save_win5_prediction(conn, view)
    as_of = "2026-09-13T11:04:00+09:00"
    _insert_odds(conn, race_ids, as_of=as_of)

    result = win5_auto_ev.build_and_save_ev_snapshot(conn, RACE_DATE, now="2026-09-13T11:04:30+09:00")
    assert result["created"] is True
    assert result["ai_predicted_at"] == view["predicted_at"] == "2026-09-13T09:30:00+09:00"
    assert result["odds_acquired_at"] == as_of
    assert result["decision_confirmed_at"] == "2026-09-13T11:04:30+09:00"
    # 3つとも異なる（朝の予測時刻 ≠ オッズ取得時刻 ≠ 確定時刻）ことがそもそもの要件
    assert len({result["ai_predicted_at"], result["odds_acquired_at"], result["decision_confirmed_at"]}) == 3

    row = conn.execute("SELECT win5_id, based_on_prediction_id, ai_predicted_at, odds_acquired_at, decision_confirmed_at,"
                       " legs_json FROM win5_ev_auto_snapshots WHERE win5_ev_snapshot_id = ?",
                       (result["win5_ev_snapshot_id"],)).fetchone()
    assert row[0] == WIN5_ID and row[1] == prediction_id
    assert row[2] == view["predicted_at"] and row[3] == as_of and row[4] == "2026-09-13T11:04:30+09:00"
    legs = json.loads(row[5])
    assert len(legs) == 5 and {leg["leg"] for leg in legs} == {1, 2, 3, 4, 5}


def test_build_and_save_ev_snapshot_is_idempotent_and_never_overwrites(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    save_win5_prediction(conn, _view(race_ids))
    _insert_odds(conn, race_ids, as_of="2026-09-13T11:00:00+09:00")
    first = win5_auto_ev.build_and_save_ev_snapshot(conn, RACE_DATE, now="2026-09-13T11:00:30+09:00")
    assert first["created"] is True

    # 後から更新されたオッズが来ても、既存スナップショットは上書きされない
    _insert_odds(conn, race_ids, as_of="2026-09-13T11:10:00+09:00")
    second = win5_auto_ev.build_and_save_ev_snapshot(conn, RACE_DATE, now="2026-09-13T11:10:30+09:00")
    assert second == {"created": False, "reason": "already_saved", "win5_ev_snapshot_id": first["win5_ev_snapshot_id"]}
    count = conn.execute("SELECT COUNT(*) FROM win5_ev_auto_snapshots").fetchone()[0]
    assert count == 1
    stored_odds_time = conn.execute("SELECT odds_acquired_at FROM win5_ev_auto_snapshots").fetchone()[0]
    assert stored_odds_time == "2026-09-13T11:00:00+09:00"  # 古い方のまま


def test_win5_ev_auto_snapshots_is_append_only(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    save_win5_prediction(conn, _view(race_ids))
    _insert_odds(conn, race_ids)
    result = win5_auto_ev.build_and_save_ev_snapshot(conn, RACE_DATE, now="2026-09-13T11:03:30+09:00")
    for statement, params in (
        ("UPDATE win5_ev_auto_snapshots SET total_points = 999 WHERE win5_ev_snapshot_id = ?", (result["win5_ev_snapshot_id"],)),
        ("DELETE FROM win5_ev_auto_snapshots WHERE win5_ev_snapshot_id = ?", (result["win5_ev_snapshot_id"],)),
    ):
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"), conn:
            conn.execute(statement, params)


def test_existing_snapshot_is_none_when_nothing_saved(conn: sqlite3.Connection) -> None:
    assert win5_auto_ev.existing_snapshot(conn, RACE_DATE) is None
