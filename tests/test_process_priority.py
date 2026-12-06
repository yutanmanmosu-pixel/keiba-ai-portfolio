"""研究プロセスの優先度を実際に下げられること（2026-09-27 に黙って失敗していた）。

`argtypes`/`restype` を宣言しないと、`GetCurrentProcess()` の擬似ハンドル -1 が 32bit に切り詰められて
`HANDLE` として渡らず、`SetPriorityClass` が ERROR_INVALID_HANDLE(6) で失敗する。例外は出ないので
`except Exception: pass` に飲まれ、本番が BELOW_NORMAL・馬連が NORMAL という優先度の逆転が起きていた。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from keiba_ai.umaren_forward import BELOW_NORMAL_PRIORITY_CLASS, lower_process_priority

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows の優先度クラスの話")


def _priority_class() -> int:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    kernel32.GetPriorityClass.restype = wintypes.DWORD
    value = int(kernel32.GetPriorityClass(kernel32.GetCurrentProcess()))
    assert value != 0, "GetPriorityClass が失敗した（ハンドルの渡し方が壊れている）"
    return value


def _set_priority_class(value: int) -> None:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    assert kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), value)


def test_lower_process_priority_actually_lowers_it() -> None:
    before = _priority_class()
    try:
        assert lower_process_priority() is True          # 成功したかどうかが戻り値で分かる
        assert _priority_class() == BELOW_NORMAL_PRIORITY_CLASS
    finally:
        _set_priority_class(before)                       # テストプロセスを元に戻す
    assert _priority_class() == before


def test_the_broken_untyped_call_is_what_used_to_fail() -> None:
    """型を宣言しない呼び方は失敗する（この回帰が再発したら分かるように残す）。"""
    import ctypes

    kernel32 = ctypes.windll.kernel32
    ok = kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    assert not ok, "型なしの呼び方が成功するようになったら、この回帰テストは不要"
    assert ctypes.GetLastError() == 6  # ERROR_INVALID_HANDLE


def test_production_run_timepoints_does_not_lower_its_own_priority() -> None:
    """本番（run-timepoints）自身の優先度は下げない（研究側だけ下げる）。"""
    source = Path("src/keiba_ai/timepoint_commands.py").read_text(encoding="utf-8")
    assert "lower_process_priority" not in source
    for module in ("umaren_forward", "v9_shadow_record"):
        assert "lower_process_priority" in Path(f"src/keiba_ai/{module}.py").read_text(encoding="utf-8")
