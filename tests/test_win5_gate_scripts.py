"""WIN5 自動化ゲートスクリプト（朝・11時・共通部分）のテスト。実際のJV-Linkやモデルは呼ばない
（win5_auto_ev 自体は tests/test_win5_auto_ev.py で確認済み）。ここでは:
  - 冪等性（.done があれば何もしない、.lock があれば二重実行しない、失敗しても .done を書かず次回に回す）
  - 各ゲートの分岐（開催日でない／既に完了／まだ揃っていない／busy／成功）
を確認する。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):  # noqa: ANN201
    """importlib.util.module_from_spec は sys.modules に登録しない。登録しないままだと、読み込んだ
    run_win5_*_gate.py 内の `from _win5_gate_common import ...` が（sys.path 経由の）別の・パッチが効かない
    _win5_gate_common モジュールを新たに読み込んでしまい、テストの monkeypatch（LOG_DIR の差し替え）が
    効かず、実物の logs/ に書き込んでしまう（実際に一度これで汚染した）。sys.modules に登録して防ぐ。"""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_win5_gate_common")


@pytest.fixture(autouse=True)
def _isolated_log_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "LOG_DIR", tmp_path / "logs")
    yield


def test_run_once_per_day_skips_when_already_done():
    calls = []
    common.done_path("t", "2026-09-27").parent.mkdir(parents=True, exist_ok=True)
    common.done_path("t", "2026-09-27").write_text("前回完了", encoding="utf-8")
    common.run_once_per_day("t", "2026-09-27", lambda: calls.append(1) or "今回の要約")
    assert calls == []  # 既に完了しているので action は呼ばれない


def test_run_once_per_day_skips_when_locked():
    common.lock_path("t", "2026-09-27").parent.mkdir(parents=True, exist_ok=True)
    common.lock_path("t", "2026-09-27").touch()
    calls = []
    common.run_once_per_day("t", "2026-09-27", lambda: calls.append(1) or "要約")
    assert calls == []
    assert not common.done_path("t", "2026-09-27").exists()


def test_run_once_per_day_writes_done_on_success_and_releases_lock():
    common.run_once_per_day("t", "2026-09-27", lambda: "成功しました")
    assert common.done_path("t", "2026-09-27").read_text(encoding="utf-8") == "成功しました"
    assert not common.lock_path("t", "2026-09-27").exists()


def test_run_once_per_day_does_not_write_done_when_action_returns_none_and_releases_lock():
    common.run_once_per_day("t", "2026-09-27", lambda: None)
    assert not common.done_path("t", "2026-09-27").exists()
    assert not common.lock_path("t", "2026-09-27").exists()  # 次回また試行できる


def test_run_once_per_day_records_failure_without_done_and_allows_retry():
    calls = []

    def action():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("一時的な失敗")
        return "2回目で成功"

    common.run_once_per_day("t", "2026-09-27", action)
    assert not common.done_path("t", "2026-09-27").exists()
    assert "一時的な失敗" in common.failed_path("t", "2026-09-27").read_text(encoding="utf-8")
    assert not common.lock_path("t", "2026-09-27").exists()  # 失敗してもロックは外れ、次回に再試行できる

    common.run_once_per_day("t", "2026-09-27", action)  # 次回の呼び出し（成功）
    assert common.done_path("t", "2026-09-27").read_text(encoding="utf-8") == "2回目で成功"
    assert not common.failed_path("t", "2026-09-27").exists()  # 成功したら過去の失敗記録は消す


# ---- run_win5_morning_gate.py -------------------------------------------------------------------------


@pytest.fixture
def morning_gate(tmp_path, monkeypatch):  # noqa: ANN201
    from keiba_ai import db

    monkeypatch.setattr(db, "DEFAULT_DB_PATH", tmp_path / "morning.db")
    module = _load("run_win5_morning_gate")
    monkeypatch.setattr(module, "run_once_per_day", lambda name, race_date, action: action())  # 中身だけ直接検証する
    return module


def test_morning_gate_reports_not_a_win5_day(morning_gate, monkeypatch):
    import keiba_ai.jv_commands as jv_commands
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(jv_commands, "open_session", lambda **kw: _FakeSession())  # noqa: ARG005
    monkeypatch.setattr(win5_auto_ev, "fetch_win5_card", lambda session, conn, race_date: False)  # noqa: ARG005
    summary = morning_gate._run("2026-09-27")
    assert "WIN5開催日ではありません" in summary


def test_morning_gate_saves_new_prediction(morning_gate, monkeypatch):
    import keiba_ai.jv_commands as jv_commands
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(jv_commands, "open_session", lambda **kw: _FakeSession())  # noqa: ARG005
    monkeypatch.setattr(win5_auto_ev, "fetch_win5_card", lambda session, conn, race_date: True)  # noqa: ARG005
    monkeypatch.setattr(win5_auto_ev, "morning_predict_if_needed",
                        lambda conn, race_date, **kw: {"created": True, "prediction_id": 7, "predicted_at": "2026-09-27T07:30:00+09:00"})
    summary = morning_gate._run("2026-09-27")
    assert "新規保存" in summary and "7" in summary


def test_morning_gate_raises_when_win5_day_but_no_legs_found(morning_gate, monkeypatch):
    import keiba_ai.jv_commands as jv_commands
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(jv_commands, "open_session", lambda **kw: _FakeSession())  # noqa: ARG005
    monkeypatch.setattr(win5_auto_ev, "fetch_win5_card", lambda session, conn, race_date: True)  # noqa: ARG005
    monkeypatch.setattr(win5_auto_ev, "morning_predict_if_needed", lambda conn, race_date, **kw: None)
    with pytest.raises(RuntimeError, match="対象5レースがDBに見つかりません"):
        morning_gate._run("2026-09-27")


# ---- run_win5_1100_gate.py -----------------------------------------------------------------------------


@pytest.fixture
def gate_1100(tmp_path, monkeypatch):  # noqa: ANN201
    from keiba_ai import db

    monkeypatch.setattr(db, "DEFAULT_DB_PATH", tmp_path / "gate1100.db")
    module = _load("run_win5_1100_gate")
    monkeypatch.setattr(module, "run_once_per_day", lambda name, race_date, action: action())
    return module


def test_gate_1100_skips_when_not_win5_day(gate_1100, monkeypatch):
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(win5_auto_ev, "is_win5_day", lambda conn, race_date: False)
    assert "WIN5開催日ではありません" in gate_1100._run("2026-09-27")


def test_gate_1100_skips_when_already_saved(gate_1100, monkeypatch):
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(win5_auto_ev, "is_win5_day", lambda conn, race_date: True)
    monkeypatch.setattr(win5_auto_ev, "existing_snapshot", lambda conn, race_date: {"win5_ev_snapshot_id": 3})
    assert "既にスナップショット保存済み" in gate_1100._run("2026-09-27")


def test_gate_1100_defers_when_no_morning_prediction_yet(gate_1100, monkeypatch):
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(win5_auto_ev, "is_win5_day", lambda conn, race_date: True)
    monkeypatch.setattr(win5_auto_ev, "existing_snapshot", lambda conn, race_date: None)
    monkeypatch.setattr(win5_auto_ev, "load_saved_legs", lambda conn, race_date: (None, []))
    assert gate_1100._run("2026-09-27") is None  # 次回に回す（.doneを書かない）


def test_gate_1100_defers_when_busy(gate_1100, monkeypatch):
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(win5_auto_ev, "is_win5_day", lambda conn, race_date: True)
    monkeypatch.setattr(win5_auto_ev, "existing_snapshot", lambda conn, race_date: None)
    monkeypatch.setattr(win5_auto_ev, "load_saved_legs", lambda conn, race_date: ({"win5_prediction_id": 1}, []))
    monkeypatch.setattr(win5_auto_ev, "try_fetch_current_odds", lambda conn, race_date: {"busy": True, "ready": False})
    assert gate_1100._run("2026-09-27") is None


def test_gate_1100_defers_when_not_ready(gate_1100, monkeypatch):
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(win5_auto_ev, "is_win5_day", lambda conn, race_date: True)
    monkeypatch.setattr(win5_auto_ev, "existing_snapshot", lambda conn, race_date: None)
    monkeypatch.setattr(win5_auto_ev, "load_saved_legs", lambda conn, race_date: ({"win5_prediction_id": 1}, []))
    monkeypatch.setattr(win5_auto_ev, "try_fetch_current_odds",
                        lambda conn, race_date: {"busy": False, "ready": False, "statuses": {}})
    assert gate_1100._run("2026-09-27") is None


def test_gate_1100_saves_snapshot_when_all_ready(gate_1100, monkeypatch):
    import keiba_ai.win5_auto_ev as win5_auto_ev

    monkeypatch.setattr(win5_auto_ev, "is_win5_day", lambda conn, race_date: True)
    monkeypatch.setattr(win5_auto_ev, "existing_snapshot", lambda conn, race_date: None)
    monkeypatch.setattr(win5_auto_ev, "load_saved_legs", lambda conn, race_date: ({"win5_prediction_id": 1}, []))
    monkeypatch.setattr(win5_auto_ev, "try_fetch_current_odds", lambda conn, race_date: {"busy": False, "ready": True})
    monkeypatch.setattr(win5_auto_ev, "build_and_save_ev_snapshot", lambda conn, race_date: {
        "created": True, "win5_ev_snapshot_id": 9, "ai_predicted_at": "2026-09-27T07:30:00+09:00",
        "odds_acquired_at": "2026-09-27T11:03:00+09:00", "decision_confirmed_at": "2026-09-27T11:03:05+09:00"})
    summary = gate_1100._run("2026-09-27")
    assert "id=9" in summary and "AI予測時刻=2026-09-27T07:30:00+09:00" in summary


class _FakeSession:
    def __enter__(self):  # noqa: ANN204
        return object()

    def __exit__(self, *exc):  # noqa: ANN002, ANN204
        return False
