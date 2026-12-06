"""JV-Link への同時アクセスを防ぐ、プロセス間の排他ロック（Windowsの名前付きMutex）。

**実機で確認された現象（2026-09-26）**: `run-timepoints` + `umaren_forward record` + `v9_shadow_record record`
を同時に起動すると、JV-Link・ネットワーク自体は正常（単独の `fetch-odds`/`fetch-win5` は即座に成功する）にも
かかわらず、`run-timepoints` が25分以上まったく進まなくなった（無応答・低CPU・エラーは出ない）。3プロセスを
止めて `run-timepoints` だけにしたところ、約90秒で正常に予測が完了した。

原因は JV-Link（JRA-VANの受信ソフトと通信するCOM）が、複数プロセスから同時にセッション
（JVInit〜JVClose）を開かれることを想定しておらず、無期限にブロックするため、と推定される。

対症療法（sleepを増やす等）ではなく、**OSレベルの名前付きMutexで「同時に1プロセスだけがJV-Linkセッションを
持てる」ことを保証する**。無期限に待つのではなく、`timeout_seconds` を過ぎたら `JvLinkBusyError` を送出して
呼び出し元に制御を返す（呼び出し元は「今回の周期はあきらめて次のpollで再試行する」という、
run-timepoints・umaren_forward・v9_shadow_record が既に持っているループ構造にそのまま乗せられる）。

優先順位を守るため、呼び出し側ごとに timeout を変える:
  - run-timepoints（本番。最優先）: 長め（`PRODUCTION_TIMEOUT_SECONDS`）。他が使用中でも待てば良い。
  - umaren_forward / v9_shadow_record（研究・shadow）: 短め（`RESEARCH_TIMEOUT_SECONDS`）。
    取れなければ本番を待たせず、このレースは次の周期に回す。
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator

from keiba_ai.jvlink_errors import JvLinkError

MUTEX_NAME = "Global\\KeibaAI_JVLink_ExclusiveAccess"
PRODUCTION_TIMEOUT_SECONDS = 120.0
RESEARCH_TIMEOUT_SECONDS = 10.0


class JvLinkBusyError(JvLinkError):
    """指定時間内にJV-Linkの排他ロックを取得できなかった（他プロセスが使用中）。

    `JvLinkError` を継承しているので、既存の `except JvLinkError` （run-timepoints・umaren_forward に
    既にある「セッションを開けない場合は次の周期で再試行する」処理）がこの例外も自動的に拾う。
    無期限にブロックしていた旧挙動と違い、必ずこの例外を投げて呼び出し元へ制御を返す。"""

    def __init__(self, timeout_seconds: float, label: str = "") -> None:
        message = (f"JV-Linkが他のプロセスで使用中のため、{timeout_seconds:.0f}秒待っても取得できませんでした"
                  f"{f'（{label}）' if label else ''}。")
        hint = "このプロセスは今回の試行を見送り、次の機会に再試行します（複数プロセスが同時にJV-Linkを使おうとした場合に発生します）。"
        super().__init__("JVLinkExclusiveLock", None, message=message, hint=hint)
        self.category = "contention"


class _NullLock:
    """テスト・ロック無効化用（実際のOS Mutexを使わない）。"""

    def acquire(self, timeout_seconds: float) -> bool:  # noqa: ARG002
        return True

    def release(self) -> None:
        return None


class _Win32Mutex:
    """`win32event` の名前付きMutexを1回ぶんラップする薄いクラス（テストで差し替えられるようにクラスに分離）。"""

    def __init__(self, name: str = MUTEX_NAME) -> None:
        self._name = name
        self._handle = None

    def acquire(self, timeout_seconds: float) -> bool:
        import win32event

        self._handle = win32event.CreateMutex(None, False, self._name)
        result = win32event.WaitForSingleObject(self._handle, int(timeout_seconds * 1000))
        return result != win32event.WAIT_TIMEOUT

    def release(self) -> None:
        import win32api
        import win32event

        if self._handle is None:
            return
        try:
            win32event.ReleaseMutex(self._handle)
        except Exception:  # noqa: BLE001  正常に取れていなければ何もしない（二重解放を防ぐ）
            pass
        finally:
            win32api.CloseHandle(self._handle)
            self._handle = None


def _make_lock() -> _Win32Mutex | _NullLock:
    return _Win32Mutex()


@contextlib.contextmanager
def jvlink_exclusive(timeout_seconds: float = PRODUCTION_TIMEOUT_SECONDS, label: str = "",
                     lock_factory=_make_lock) -> Iterator[None]:
    """このブロックの間だけ、システム全体で唯一のJV-Linkアクセス権を持つ。取れなければ待たず
    `JvLinkBusyError` を送出する（無期限ブロックの再発防止が最重要。呼び出し元でcatchしてループを続ける）。"""
    lock = lock_factory()
    got = lock.acquire(timeout_seconds)
    if not got:
        raise JvLinkBusyError(timeout_seconds, label)
    try:
        yield
    finally:
        lock.release()
