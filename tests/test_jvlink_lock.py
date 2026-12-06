"""jvlink_lock.py のテスト。複数プロセスが同時にJV-Linkセッションを開くと無期限にブロックしていた
実機での問題（2026-09-26）への対策。ロックが取れなければ待たずにJvLinkBusyErrorを送出することを確認する。"""
from __future__ import annotations

import threading
import time

import pytest

from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_lock import (MUTEX_NAME, PRODUCTION_TIMEOUT_SECONDS, RESEARCH_TIMEOUT_SECONDS, JvLinkBusyError,
                                  _NullLock, _Win32Mutex, jvlink_exclusive)


def test_jvlink_busy_error_is_a_jvlink_error():
    """既存の `except JvLinkError` （run-timepoints・umaren_forward）がこの例外も自動的に拾えることが最重要。"""
    exc = JvLinkBusyError(30.0, "test-label")
    assert isinstance(exc, JvLinkError)
    assert "test-label" in str(exc)
    assert "30" in str(exc)
    assert exc.category == "contention"


def test_jvlink_exclusive_succeeds_when_lock_available():
    with jvlink_exclusive(timeout_seconds=1.0, lock_factory=_NullLock):
        pass  # 例外が出なければ成功


def test_jvlink_exclusive_raises_busy_error_when_unavailable():
    class _AlwaysBusy:
        def acquire(self, timeout_seconds: float) -> bool:  # noqa: ARG002
            return False

        def release(self) -> None:
            pass

    with pytest.raises(JvLinkBusyError):
        with jvlink_exclusive(timeout_seconds=0.1, label="unit-test", lock_factory=_AlwaysBusy):
            pytest.fail("到達しないはず")


def test_jvlink_exclusive_releases_lock_even_on_exception_inside_block():
    released = []

    class _Tracking:
        def acquire(self, timeout_seconds: float) -> bool:  # noqa: ARG002
            return True

        def release(self) -> None:
            released.append(1)

    with pytest.raises(ValueError):
        with jvlink_exclusive(timeout_seconds=1.0, lock_factory=_Tracking):
            raise ValueError("内側の失敗")
    assert released == [1]


def test_production_timeout_longer_than_research_timeout():
    """優先順位（本番>研究）を守るため、本番は長め、研究系は短めのtimeoutにする設計であることを固定する。"""
    assert PRODUCTION_TIMEOUT_SECONDS > RESEARCH_TIMEOUT_SECONDS


@pytest.mark.skipif(not __import__("sys").platform.startswith("win"), reason="Win32名前付きMutexが必要")
def test_real_win32_mutex_serializes_across_threads():
    """実際のOS Mutexで、別スレッドが保持している間は取れず、timeoutまで待ってから諦めることを確認する。

    注意: Windowsの名前付きMutexは「所有スレッド」単位で管理される（同一スレッドが同じMutexを2つのハンドル
    経由で取っても、既に持っていれば即座に成功する＝再帰的に取れる）。そのため同一スレッド内の2ハンドルでは
    排他性を検証できず、別スレッドを使う必要がある（run-timepoints・umaren_forwardは別プロセス＝当然別スレッド
    なので、本番で問題になる状況を正しく再現できている）。"""
    name = f"{MUTEX_NAME}_test_{id(object())}"
    a = _Win32Mutex(name)
    b = _Win32Mutex(name)
    held = threading.Event()
    release_now = threading.Event()

    def hold_in_other_thread() -> None:
        a.acquire(1.0)
        held.set()
        release_now.wait(2.0)
        a.release()

    thread = threading.Thread(target=hold_in_other_thread)
    thread.start()
    assert held.wait(1.0), "別スレッドがMutexを取得できなかった"
    started = time.perf_counter()
    got_b = b.acquire(0.3)
    elapsed = time.perf_counter() - started
    assert got_b is False   # 別スレッドが持っている間はbは取れない
    assert elapsed >= 0.25   # 実際に待ってからtimeoutしている（即座にFalseを返す実装ミスではない）
    release_now.set()
    thread.join()
    assert b.acquire(1.0) is True   # 解放後はbが取れる
    b.release()


@pytest.mark.skipif(not __import__("sys").platform.startswith("win"), reason="Win32名前付きMutexが必要")
def test_real_win32_mutex_second_thread_waits_and_then_succeeds():
    """バックグラウンドで先に取ったロックが解放されると、待っていた側が成功することを確認する。"""
    name = f"{MUTEX_NAME}_test_{id(object())}"
    a = _Win32Mutex(name)
    b = _Win32Mutex(name)
    results = []
    assert a.acquire(1.0) is True

    def hold_then_release() -> None:
        time.sleep(0.2)
        a.release()

    thread = threading.Thread(target=hold_then_release)
    thread.start()
    results.append(b.acquire(2.0))
    thread.join()
    assert results == [True]
    b.release()
