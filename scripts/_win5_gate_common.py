"""WIN5 自動化ゲートスクリプト（朝・11時）の共通部分。

日付ごとに .lock / .done / .failed を分けることで、Windows タスクスケジューラから毎日・同じタスクとして
繰り返し呼ばれても安全にする（1試行＝1回の呼び出し。失敗しても .done を書かないので次回呼び出しで再試行する。
.lock は「今まさに実行中」の重複防止だけが目的で、1試行が終われば必ず外す＝日をまたいで残さない）。
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

JST = ZoneInfo("Asia/Tokyo")
LOG_DIR = REPO_ROOT / "logs"


def now_jst() -> datetime:
    return datetime.now(JST)


def today_str(now: datetime | None = None) -> str:
    return (now or now_jst()).strftime("%Y-%m-%d")


def log(name: str, message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{now_jst().isoformat(timespec='seconds')}  {message}"
    print(line)
    with open(LOG_DIR / f"{name}.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def done_path(name: str, race_date: str) -> Path:
    return LOG_DIR / f"{name}_{race_date}.done"


def lock_path(name: str, race_date: str) -> Path:
    return LOG_DIR / f"{name}_{race_date}.lock"


def failed_path(name: str, race_date: str) -> Path:
    return LOG_DIR / f"{name}_{race_date}.failed"


def run_once_per_day(name: str, race_date: str, action) -> int:  # noqa: ANN001
    """1日1回の完了を目指す1試行ぶんを、安全にラップして実行する共通ロジック。

    action() は完了したら人間可読な要約文字列を返す。まだ完了条件を満たさない（例: オッズが揃っていない）
    場合は None を返す（.done を書かず、次回の呼び出しに委ねる）。例外は .failed に記録し、
    タスクスケジューラの次回呼び出しでの再試行に委ねる（ここでは握りつぶさずログに残すだけ）。
    """
    done = done_path(name, race_date)
    if done.exists():
        log(name, f"{race_date}: 既に完了済みです（{done.name}）。何もしません。")
        return 0
    lock = lock_path(name, race_date)
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock, "x")  # noqa: SIM115  排他的な存在チェックのためだけに使う
        fh.close()
    except FileExistsError:
        log(name, f"{race_date}: 別の実行が進行中の可能性があります（{lock.name} が既に存在）。今回はスキップします。")
        return 0
    try:
        summary = action()
        if summary is None:
            log(name, f"{race_date}: まだ完了条件を満たしていません。次回の呼び出しで再試行します。")
        else:
            done.write_text(summary, encoding="utf-8")
            log(name, f"{race_date}: 完了しました。{summary}")
            failed = failed_path(name, race_date)
            if failed.exists():
                failed.unlink()  # 過去の失敗記録は成功したら消す（紛らわしさを避ける）
    except Exception as exc:  # noqa: BLE001  クラッシュさせず記録して次回に回す
        failed_path(name, race_date).write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        log(name, f"{race_date}: 失敗しました（次回に再試行します）: {type(exc).__name__}: {exc}")
    finally:
        lock.unlink(missing_ok=True)
    return 0
