"""scripts/run_timepoints_gate.py のテスト（開催日の朝に run-timepoints を1つだけ自動起動するゲート）。

実際に run-timepoints は起動しない（launch を差し替える）。確認するのは:
開催日でなければ起動しない / 既に動いていれば二重起動しない / publish の設定を明示的に渡す / 冪等。
"""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):  # noqa: ANN201
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_win5_gate_common")
gate = _load("run_timepoints_gate")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(gate, "LOG_DIR", tmp_path / "logs")
    yield


def _db(tmp_path: Path, race_date: str | None) -> Path:
    path = tmp_path / "races.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE jv_races (race_id TEXT, race_date TEXT)")
    if race_date:
        conn.execute("INSERT INTO jv_races VALUES ('r1', ?)", (race_date,))
    conn.commit()
    conn.close()
    return path


def test_publish_settings_are_explicit_so_env_var_cannot_be_missed() -> None:
    """2026-09-26 の失敗（環境変数を古いシェルが拾えない）を繰り返さないため、明示的に渡す。"""
    assert gate.PUBLISH_PROJECT == "example-public"
    assert gate.PUBLISH_URL.startswith("https://")
    source = gate.launch.__doc__ or ""
    import inspect

    body = inspect.getsource(gate.launch)
    assert "--publish-project" in body and "--publish-url" in body and "--auto-publish" in body
    assert "PUBLISH_PROJECT" in body and "PUBLISH_URL" in body
    assert source is not None


def test_does_nothing_when_not_a_race_day(tmp_path, monkeypatch) -> None:
    from keiba_ai import db

    monkeypatch.setattr(db, "DEFAULT_DB_PATH", _db(tmp_path, None))
    launched: list[str] = []
    monkeypatch.setattr(gate, "launch", lambda race_date: launched.append(race_date))
    summary = gate._run("2026-09-27")
    assert launched == []
    assert "開催日ではありません" in summary


def test_launches_once_on_a_race_day(tmp_path, monkeypatch) -> None:
    from keiba_ai import db

    monkeypatch.setattr(db, "DEFAULT_DB_PATH", _db(tmp_path, "2026-09-27"))
    calls: list[str] = []

    def fake_launch(race_date: str) -> int:
        calls.append(race_date)
        return 4242

    monkeypatch.setattr(gate, "launch", fake_launch)
    summary = gate._run("2026-09-27")
    assert calls == ["2026-09-27"] and "PID 4242" in summary


def test_does_not_double_start_when_already_running(tmp_path, monkeypatch) -> None:
    from keiba_ai import db

    monkeypatch.setattr(db, "DEFAULT_DB_PATH", _db(tmp_path, "2026-09-27"))
    gate.pid_path("2026-09-27").parent.mkdir(parents=True, exist_ok=True)
    gate.pid_path("2026-09-27").write_text("1234", encoding="utf-8")
    monkeypatch.setattr(gate, "_alive", lambda pid: True)
    launched: list[str] = []
    monkeypatch.setattr(gate, "launch", lambda race_date: launched.append(race_date))
    summary = gate._run("2026-09-27")
    assert launched == [] and "二重起動しません" in summary


def test_restarts_when_recorded_process_is_gone(tmp_path, monkeypatch) -> None:
    from keiba_ai import db

    monkeypatch.setattr(db, "DEFAULT_DB_PATH", _db(tmp_path, "2026-09-27"))
    gate.pid_path("2026-09-27").parent.mkdir(parents=True, exist_ok=True)
    gate.pid_path("2026-09-27").write_text("1234", encoding="utf-8")
    monkeypatch.setattr(gate, "_alive", lambda pid: False)
    monkeypatch.setattr(gate, "launch", lambda race_date: 777)
    assert "PID 777" in gate._run("2026-09-27")


def test_main_is_idempotent_for_the_day(tmp_path, monkeypatch) -> None:
    from keiba_ai import db

    monkeypatch.setattr(db, "DEFAULT_DB_PATH", _db(tmp_path, common.today_str()))
    calls: list[int] = []
    monkeypatch.setattr(gate, "launch", lambda race_date: calls.append(1) or 999)
    assert gate.main() == 0 and len(calls) == 1
    assert gate.main() == 0 and len(calls) == 1          # .done があるので2回目は起動しない
