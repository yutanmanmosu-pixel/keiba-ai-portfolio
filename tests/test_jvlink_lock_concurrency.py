"""複数プロセスが同時に JV-Link を使おうとしたときの直列化を、実機の名前付きMutexで確かめる。

**本番の Mutex 名は使わない**（動いている run-timepoints を待たせないため、テスト専用の名前を使う）。
JV-Link 自体は呼ばず、「セッションを開いている区間」を sleep で模す。確かめるのは3点:
  1. どの2プロセスの区間も重ならない（直列化）
  2. 本番（長いtimeout）は研究プロセスに負けない（必ず取れる）
  3. 研究（短いtimeout）は取れなければ JvLinkBusyError で返ってきて、次の周期で取り直せる
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows の名前付きMutex")

WORKER = textwrap.dedent(
    """
    import json, sys, time
    from keiba_ai.jvlink_lock import JvLinkBusyError, _Win32Mutex, jvlink_exclusive

    name, label, timeout, hold, rounds = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    factory = lambda: _Win32Mutex(name)
    spans, busy = [], 0
    for _ in range(rounds):
        try:
            with jvlink_exclusive(timeout, label, lock_factory=factory):
                began = time.time()
                time.sleep(hold)
                spans.append((began, time.time()))
        except JvLinkBusyError:
            busy += 1          # 本番を待たせず、この周期は見送って次へ（既存のループ構造と同じ）
        time.sleep(0.02)
    print(json.dumps({"label": label, "spans": spans, "busy": busy}))
    """
)


def _run(tmp_path: Path, mutex: str, jobs: list[tuple[str, float, float, int]]) -> dict[str, dict]:
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve()), "PYTHONIOENCODING": "utf-8"}
    procs = [(label, subprocess.Popen(
        [sys.executable, str(script), mutex, label, str(timeout), str(hold), str(rounds)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env))
        for label, timeout, hold, rounds in jobs]
    out: dict[str, dict] = {}
    for label, proc in procs:
        stdout, stderr = proc.communicate(timeout=180)
        assert proc.returncode == 0, f"{label}: {stderr}"
        out[label] = json.loads(stdout.strip().splitlines()[-1])
    return out


def _overlaps(spans: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    ordered = sorted(spans)
    return [(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1) if ordered[i][1] > ordered[i + 1][0]]


def test_three_processes_never_hold_the_lock_at_the_same_time(tmp_path: Path) -> None:
    """run-timepoints + umaren_forward + v9_shadow の3本を模しても、区間は必ず直列になる。"""
    mutex = f"Global\\KeibaAI_JVLink_Test_{os.getpid()}_serialize"
    results = _run(tmp_path, mutex, [("run-timepoints", 60.0, 0.15, 6),
                                     ("umaren_forward", 5.0, 0.05, 6),
                                     ("v9_shadow_record", 5.0, 0.05, 6)])
    every = [tuple(s) for r in results.values() for s in r["spans"]]
    assert len(every) >= 12
    assert _overlaps(every) == [], _overlaps(every)


def test_production_always_gets_the_lock_even_while_research_runs(tmp_path: Path) -> None:
    """本番は長く待てるので、研究側が回っていても1回も取り逃さない。"""
    mutex = f"Global\\KeibaAI_JVLink_Test_{os.getpid()}_production"
    results = _run(tmp_path, mutex, [("run-timepoints", 60.0, 0.1, 8),
                                     ("umaren_forward", 5.0, 0.05, 20)])
    assert results["run-timepoints"]["busy"] == 0
    assert len(results["run-timepoints"]["spans"]) == 8
    assert _overlaps([tuple(s) for r in results.values() for s in r["spans"]]) == []


def test_research_defers_instead_of_blocking_when_production_holds_it_longer(tmp_path: Path) -> None:
    """本番が長く保持している間、研究側は待ち続けずに JvLinkBusyError で戻る（2026-09-27 の17件と同じ挙動）。"""
    mutex = f"Global\\KeibaAI_JVLink_Test_{os.getpid()}_busy"
    results = _run(tmp_path, mutex, [("run-timepoints", 60.0, 1.2, 3),
                                     ("umaren_forward", 0.2, 0.02, 10)])
    research = results["umaren_forward"]
    assert research["busy"] >= 1, research          # 少なくとも1回は見送った
    assert len(research["spans"]) >= 1, research     # それでも空いた隙に取れている（次の周期で再試行できる）
    assert results["run-timepoints"]["busy"] == 0    # 本番は影響を受けない


def test_research_timeout_is_shorter_than_production() -> None:
    from keiba_ai.jvlink_lock import PRODUCTION_TIMEOUT_SECONDS, RESEARCH_TIMEOUT_SECONDS

    assert RESEARCH_TIMEOUT_SECONDS < PRODUCTION_TIMEOUT_SECONDS
    assert (RESEARCH_TIMEOUT_SECONDS, PRODUCTION_TIMEOUT_SECONDS) == (10.0, 120.0)
