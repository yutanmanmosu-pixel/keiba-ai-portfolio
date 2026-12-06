"""scripts/run_local_threshold_sweep_gate.py のテスト。17:00より前は動かない・ロックで二重実行を防ぐ・
win v8が処理中なら待つ、を確認する。実際のresearch実行（run_all）は呼ばない（重いため。importだけ確認）。"""
from __future__ import annotations

import importlib.util
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "run_local_threshold_sweep_gate", Path(__file__).resolve().parents[1] / "scripts" / "run_local_threshold_sweep_gate.py")
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)

JST = ZoneInfo("Asia/Tokyo")


def test_is_past_safe_time_boundary():
    assert not gate.is_past_safe_time(datetime(2026, 9, 26, 16, 59, tzinfo=JST))
    assert gate.is_past_safe_time(datetime(2026, 9, 26, 17, 0, tzinfo=JST))
    assert gate.is_past_safe_time(datetime(2026, 9, 26, 20, 0, tzinfo=JST))


def _make_db(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    """rows: [(race_id, status), ...]。jv_races と最小限の timepoint_runs を作る。"""
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE jv_races (race_id TEXT PRIMARY KEY, race_date TEXT)")
    conn.execute("CREATE TABLE timepoint_runs (race_id TEXT, slot TEXT, status TEXT)")
    for i, (race_id, status) in enumerate(rows):
        conn.execute("INSERT INTO jv_races VALUES (?, ?)", (race_id, gate.TARGET_DATE))
        conn.execute("INSERT INTO timepoint_runs VALUES (?, ?, ?)", (race_id, "5", status))
    conn.commit()
    conn.close()
    return path


def test_win_v8_idle_when_all_completed_or_missed(tmp_path):
    path = _make_db(tmp_path, [("r1", "completed"), ("r2", "missed"), ("r3", "completed")])
    assert gate.win_v8_idle_for_today(path) is True


def test_win_v8_not_idle_when_a_slot_is_running(tmp_path):
    path = _make_db(tmp_path, [("r1", "completed"), ("r2", "running")])
    assert gate.win_v8_idle_for_today(path) is False


def test_win_v8_not_idle_when_no_rows_at_all(tmp_path):
    """fetch-week自体が未実行など、判定材料が無いときは安全側（idleではない）に倒す。"""
    path = _make_db(tmp_path, [])
    assert gate.win_v8_idle_for_today(path) is False


def test_check_safe_blocks_before_1700(tmp_path, monkeypatch):
    path = _make_db(tmp_path, [("r1", "completed")])
    monkeypatch.setattr(gate.db, "DEFAULT_DB_PATH", path)
    ok, reason = gate.check_safe(datetime(2026, 9, 26, 16, 0, tzinfo=JST))
    assert not ok and "17:00" in reason


def test_check_safe_blocks_when_lock_exists(tmp_path, monkeypatch):
    path = _make_db(tmp_path, [("r1", "completed")])
    monkeypatch.setattr(gate.db, "DEFAULT_DB_PATH", path)
    lock = tmp_path / "sweep.lock"
    lock.write_text("x", encoding="utf-8")
    monkeypatch.setattr(gate, "LOCK_PATH", lock)
    ok, reason = gate.check_safe(datetime(2026, 9, 26, 18, 0, tzinfo=JST))
    assert not ok and "ロック" in reason


def test_check_safe_blocks_when_win_v8_still_running(tmp_path, monkeypatch):
    path = _make_db(tmp_path, [("r1", "running")])
    monkeypatch.setattr(gate.db, "DEFAULT_DB_PATH", path)
    monkeypatch.setattr(gate, "LOCK_PATH", tmp_path / "sweep.lock")
    ok, reason = gate.check_safe(datetime(2026, 9, 26, 18, 0, tzinfo=JST))
    assert not ok and "win v8" in reason


def test_check_safe_blocks_when_memory_low(tmp_path, monkeypatch):
    path = _make_db(tmp_path, [("r1", "completed")])
    monkeypatch.setattr(gate.db, "DEFAULT_DB_PATH", path)
    monkeypatch.setattr(gate, "LOCK_PATH", tmp_path / "sweep.lock")
    monkeypatch.setattr(gate, "available_memory_mb", lambda: 100.0)
    ok, reason = gate.check_safe(datetime(2026, 9, 26, 18, 0, tzinfo=JST))
    assert not ok and "メモリ" in reason


def test_check_safe_passes_when_all_conditions_met(tmp_path, monkeypatch):
    path = _make_db(tmp_path, [("r1", "completed"), ("r2", "missed")])
    monkeypatch.setattr(gate.db, "DEFAULT_DB_PATH", path)
    monkeypatch.setattr(gate, "LOCK_PATH", tmp_path / "sweep.lock")
    monkeypatch.setattr(gate, "available_memory_mb", lambda: 4000.0)
    ok, reason = gate.check_safe(datetime(2026, 9, 26, 18, 0, tzinfo=JST))
    assert ok


def test_main_does_not_create_lock_when_unsafe(tmp_path, monkeypatch):
    path = _make_db(tmp_path, [("r1", "running")])
    monkeypatch.setattr(gate.db, "DEFAULT_DB_PATH", path)
    lock = tmp_path / "sweep.lock"
    monkeypatch.setattr(gate, "LOCK_PATH", lock)
    monkeypatch.setattr(gate, "GATE_LOG", tmp_path / "gate.log")
    monkeypatch.setattr(gate, "is_past_safe_time", lambda now=None: True)
    assert gate.main() == 0
    assert not lock.exists()


def test_main_creates_lock_and_calls_run_all_exactly_once_when_safe(tmp_path, monkeypatch):
    path = _make_db(tmp_path, [("r1", "completed")])
    monkeypatch.setattr(gate.db, "DEFAULT_DB_PATH", path)
    lock = tmp_path / "sweep.lock"
    done = tmp_path / "sweep.done"
    monkeypatch.setattr(gate, "LOCK_PATH", lock)
    monkeypatch.setattr(gate, "DONE_PATH", done)
    monkeypatch.setattr(gate, "GATE_LOG", tmp_path / "gate.log")
    monkeypatch.setattr(gate, "is_past_safe_time", lambda now=None: True)
    monkeypatch.setattr(gate, "available_memory_mb", lambda: 4000.0)
    calls = []
    fake_module = type("m", (), {"run_all": staticmethod(lambda: calls.append(1) or {"elapsed_min": 1.2})})
    import sys
    monkeypatch.setitem(sys.modules, "keiba_ai.umaren_v3_local_threshold_surface", fake_module)
    assert gate.main() == 0
    assert lock.exists() and done.exists() and len(calls) == 1
    # 2回目の呼び出し（例えば5分後の再トリガー）はロックにより何もしない
    assert gate.main() == 0
    assert len(calls) == 1
