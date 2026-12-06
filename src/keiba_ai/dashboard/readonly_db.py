"""SQLite を読取り専用で開く。画面から DB を変更しない（表の作成・列の追加・ジャーナルの復旧もしない）。

- URI の mode=ro で開き、さらに PRAGMA query_only で書込みを拒否する。keiba_ai.db.connect は使わない
  （そちらは表の作成・列の追加を行うため）。
- 取込み中（別プロセスが書込み中）でロックされていたら、少し待って再試行する。読む間は1つの読取りトランザクションにして、
  途中で別の取込みが確定しても、1回の表示の中で古い値と新しい値が混ざらないようにする。
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

BUSY_TIMEOUT_SECONDS = 2.0
RETRY_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 0.5


class DatabaseNotFound(Exception):
    """DB ファイルが無い（読取り専用では新しく作らない）。"""


def is_lock_error(error: BaseException) -> bool:
    text = str(error).lower()
    return isinstance(error, sqlite3.OperationalError) and ("locked" in text or "busy" in text)


@contextmanager
def connect_readonly(db_path: str | Path, *, timeout: float | None = None) -> Iterator[sqlite3.Connection]:
    path = Path(db_path).resolve()
    timeout = BUSY_TIMEOUT_SECONDS if timeout is None else timeout
    if not path.is_file():
        raise DatabaseNotFound(str(path))
    # mode=ro: ファイルを作らない・書かない。autocommit（isolation_level=None）にして、読取りトランザクションを明示する。
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=timeout, isolation_level=None)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("BEGIN")  # 以降の SELECT を同じ時点のデータで読む
        try:
            yield conn
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
    finally:
        conn.close()


def read_with_retry(
    db_path: str | Path,
    reader: Callable[[sqlite3.Connection], T],
    *,
    attempts: int | None = None,
    wait_seconds: float | None = None,
    timeout: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """reader(conn) を読取り専用の接続で実行する。ロック中なら wait_seconds 待って attempts 回まで試す（既定は定数）。"""
    attempts = RETRY_ATTEMPTS if attempts is None else attempts
    wait_seconds = RETRY_WAIT_SECONDS if wait_seconds is None else wait_seconds
    for attempt in range(1, attempts + 1):
        try:
            with connect_readonly(db_path, timeout=timeout) as conn:
                return reader(conn)
        except sqlite3.OperationalError as error:
            if not is_lock_error(error) or attempt == attempts:
                raise
            sleep(wait_seconds)
    raise AssertionError("unreachable")
