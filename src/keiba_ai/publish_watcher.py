"""5分前の予測が増えたら公開ページを更新する見張り（watch-publish）。

`run-timepoints` とは**まったく別のプロセス**として動く。DB は読むだけで、本番の予測・保存には触れない。
`run-timepoints --auto-publish` が使えないとき（すでに走っている最中など）の代わりになる。

やること:
1. DB を読み取り専用で開き、その日の「5分前の予測が入ったレース」の数を数える
2. 増えていたら、少し待って（debounce）から `publish-public` を別プロセスで動かす
3. 公開が失敗しても、この見張りは止まらない（次の周期で作り直す）

**本番を止めない**ための決まり:
- DB は読み取り専用（`mode=ro` ＋ `PRAGMA query_only`）。書き込みは一切しない。
- 問い合わせは1行だけの軽いものにして、本番の書き込みを待たせない。
- 例外はすべてこの中で受け止め、ログに残して次の周期へ進む。
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DEFAULT_POLL_SECONDS = 20.0
DEFAULT_DEBOUNCE_SECONDS = 20.0


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def finished_final_slots(db_path: str | Path, race_date: str, final_slot: str = "5") -> int:
    """その日の「最終時点の予測が保存できたレース」の数。DB は読むだけ。"""
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON")
        row = conn.execute(
            "SELECT COUNT(DISTINCT r.race_id) FROM timepoint_runs r"
            " JOIN jv_races ra ON ra.race_id = r.race_id"
            " WHERE ra.race_date = ? AND r.slot = ? AND r.status = 'completed'",
            (race_date, final_slot)).fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def publish_once(db_path: str, race_date: str, project: str | None, url: str | None,
                 log_path: Path | None) -> bool:
    """公開を別プロセスで動かし、終わるまで待つ（見張り自身は本番とは無関係なので待ってよい）。"""
    command = [sys.executable, "-m", "keiba_ai", "--db", db_path,
               "publish-public", "--date", race_date.replace("-", ""), "--quiet"]
    if project:
        command += ["--project", project]
    if url:
        command += ["--url", url]
    handle = None
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("a", encoding="utf-8")
            handle.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] 公開処理を開始します（{race_date}）\n")
            handle.flush()
        completed = subprocess.run(command, stdout=handle or subprocess.DEVNULL,  # noqa: S603
                                   stderr=subprocess.STDOUT, timeout=300)
        return completed.returncode == 0
    except Exception as error:  # noqa: BLE001  公開の失敗で見張りを止めない
        log(f"公開に失敗しました（次の周期で試し直します）: {type(error).__name__}")
        return False
    finally:
        if handle is not None:
            handle.close()


def watch(db_path: str, race_date: str, *, project: str | None, url: str | None, log_path: Path | None,
          poll_seconds: float = DEFAULT_POLL_SECONDS, debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
          max_cycles: int = 0) -> int:
    log(f"{race_date} の5分前予測を見張ります（{poll_seconds:.0f}秒ごと・{debounce_seconds:.0f}秒まとめ）。"
        "本番の run-timepoints には触れません。終了は Ctrl+C")
    published = finished_final_slots(db_path, race_date)
    log(f"いまの5分前予測: {published}レース（この分はすでに公開済みとみなします）")
    cycles = 0
    try:
        while True:
            cycles += 1
            if max_cycles and cycles > max_cycles:
                return 0
            time.sleep(poll_seconds)
            try:
                current = finished_final_slots(db_path, race_date)
            except Exception as error:  # noqa: BLE001  DB が一時的に読めなくても止めない
                log(f"DB を読めませんでした（次の周期で試し直します）: {type(error).__name__}")
                continue
            if current <= published:
                continue
            log(f"5分前予測が増えました（{published} → {current}レース）。{debounce_seconds:.0f}秒まとめてから公開します")
            time.sleep(debounce_seconds)
            try:  # まとめている間にさらに増えた分も一緒に出す
                current = finished_final_slots(db_path, race_date)
            except Exception:  # noqa: BLE001
                pass
            if publish_once(db_path, race_date, project, url, log_path):
                published = current
                log(f"公開しました（{published}レース分）")
            else:
                log("公開できませんでした。次に5分前予測が増えたときに作り直します")
    except KeyboardInterrupt:
        log("見張りを終了しました（本番の run-timepoints は動いたままです）")
        return 130


def add_watch_command(sub) -> None:  # noqa: ANN001
    parser = sub.add_parser("watch-publish",
                            help="5分前予測が増えたら公開ページを更新する見張り（run-timepoints とは別プロセス）")
    parser.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    parser.add_argument("--project", default=None, help="Cloudflare Pages のプロジェクト名")
    parser.add_argument("--url", default=None, help="公開URL（反映確認に使う）")
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--debounce-seconds", type=float, default=DEFAULT_DEBOUNCE_SECONDS)
    parser.add_argument("--publish-log", default=str(Path("logs") / "publish.log"))
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.set_defaults(func=cmd_watch_publish)


def cmd_watch_publish(args) -> int:  # noqa: ANN001
    import os

    from keiba_ai import db
    from keiba_ai.public_publish import DEFAULT_PROJECT_ENV, DEFAULT_URL_ENV

    race_date = args.date if "-" in args.date else f"{args.date[:4]}-{args.date[4:6]}-{args.date[6:]}"
    return watch(str(args.db or db.DEFAULT_DB_PATH), race_date,
                 project=args.project or os.environ.get(DEFAULT_PROJECT_ENV) or None,
                 url=args.url or os.environ.get(DEFAULT_URL_ENV) or None,
                 log_path=Path(args.publish_log) if args.publish_log else None,
                 poll_seconds=args.poll_seconds, debounce_seconds=args.debounce_seconds,
                 max_cycles=args.max_cycles)
