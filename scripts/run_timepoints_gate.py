"""開催日の朝に run-timepoints（単勝v8の本番予測）を自動で1つだけ起動するゲート。

日次のタスクスケジューラから繰り返し呼ばれる想定（例: 08:00開始・10分おき・4時間）。

安全設計:
- **二重起動しない**: 起動したプロセスのPIDを記録し、生きていれば何もしない（JV-Linkの取り合いを避ける）。
- **開催日でなければ何もしない**: その日の出馬表（jv_races）が無ければ終了する。
- **public publish の取りこぼしを防ぐ**: `--publish-project` / `--publish-url` を**明示的に**渡す
  （2026-09-26 に、古いシェルが `KEIBA_PUBLIC_PAGES_PROJECT` を拾えず公開が終日失敗したため）。
- run-timepoints 自体は従来と同じコマンド。予測ロジック・モデル・閾値は一切変えない。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _win5_gate_common import LOG_DIR, REPO_ROOT, log, now_jst, run_once_per_day, today_str  # noqa: E402

NAME = "run_timepoints_gate"
PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
PUBLISH_PROJECT = "example-public"                      # 明示的に渡す（環境変数に頼らない）
PUBLISH_URL = "https://example-public.pages.dev"


def pid_path(race_date: str) -> Path:
    return LOG_DIR / f"{NAME}_{race_date}.pid"


def _alive(pid: int) -> bool:
    """Windows で PID が生きているか（tasklist で確認する。追加の依存を増やさない）。"""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return str(pid) in (out.stdout or "")


def already_running(race_date: str) -> bool:
    path = pid_path(race_date)
    if not path.is_file():
        return False
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    return _alive(pid)


def is_race_day(race_date: str) -> bool:
    import sqlite3

    from keiba_ai import db

    conn = sqlite3.connect(f"file:{Path(db.DEFAULT_DB_PATH).as_posix()}?mode=ro", uri=True)
    try:
        count = conn.execute("SELECT COUNT(*) FROM jv_races WHERE race_date = ?", (race_date,)).fetchone()[0]
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    return int(count) > 0


def launch(race_date: str) -> int:
    """run-timepoints を別プロセスで起動して PID を返す（このゲート自身はすぐ終わる）。"""
    stamp = race_date.replace("-", "")
    out = LOG_DIR / f"run_timepoints_{stamp}_auto.out"
    command = [str(PYTHON), "-u", "-m", "keiba_ai", "run-timepoints", "--date", stamp, "--auto-publish",
               "--publish-project", PUBLISH_PROJECT, "--publish-url", PUBLISH_URL]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handle = out.open("ab")
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               cwd=str(REPO_ROOT), creationflags=flags, close_fds=True)
    pid_path(race_date).write_text(str(process.pid), encoding="utf-8")
    return process.pid


def _run(race_date: str) -> str | None:
    if not is_race_day(race_date):
        return f"{race_date} は開催日ではありません（出馬表なし）。"
    if already_running(race_date):
        return f"{race_date}: run-timepoints は既に起動しています（二重起動しません）。"
    pid = launch(race_date)
    log(NAME, f"{race_date}: run-timepoints を起動しました（PID {pid}・--publish-project {PUBLISH_PROJECT}）。")
    return f"{race_date}: run-timepoints を起動しました（PID {pid}）。"


def main() -> int:
    race_date = today_str()
    log(NAME, f"開始 {race_date} {now_jst().isoformat(timespec='seconds')}")
    return run_once_per_day(NAME, race_date, lambda: _run(race_date))


if __name__ == "__main__":
    raise SystemExit(main())
