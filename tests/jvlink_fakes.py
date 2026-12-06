"""COM を使えない環境でも JvLinkSession を動かすための偽の JV-Link。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class FakeComError(Exception):
    """pythoncom.com_error の代わり。args[0] が HRESULT。"""


class FakeJvLink:
    """JVDTLab.JVLink の COM オブジェクトの代わり。

    responses[(dataspec, key)] は JVRTOpen の応答のリスト。1回呼ぶごとに先頭から使い、最後の応答は繰り返す。
    応答は (戻り値, レコードのリスト) または Exception（JVGets 中に送出する）。
    """

    m_JVLinkVersion = "0500"

    def __init__(self, init_rc: int = 0) -> None:
        self.init_rc = init_rc
        self.responses: dict[tuple[str, str], list[Any]] = {}
        self.calls: list[tuple[Any, ...]] = []
        self.gets_queue: list[tuple[int, Any, str]] = []
        self.gets_hook: Callable[[], None] | None = None
        self.open_stored_response: tuple[int, int, int, str] = (-1, 0, 0, "")
        self.status_values: list[int] = []
        self.stored_files: list[tuple[str, list[bytes]]] = []

    def set_response(self, dataspec: str, key: str, *responses: Any) -> None:
        self.responses[(dataspec, key)] = list(responses)

    def _queue_records(self, filename: str, records: list[bytes]) -> None:
        for record in records:
            self.gets_queue.append((len(record), memoryview(record + b"\x00"), filename))
        self.gets_queue.append((-1, None, filename))

    def JVInit(self, sid: str) -> int:
        self.calls.append(("JVInit", sid))
        return self.init_rc

    def JVRTOpen(self, dataspec: str, key: str) -> int:
        self.calls.append(("JVRTOpen", dataspec, key))
        queue = self.responses.get((dataspec, key), [(-1, [])])
        response = queue.pop(0) if len(queue) > 1 else queue[0]
        self.gets_queue = []
        if isinstance(response, BaseException):
            self.gets_queue = [(0, response, "")]
            return 0
        rc, records = response
        if rc == 0:
            self._queue_records(f"{dataspec}{key}.rtd", records)
            self.gets_queue.append((0, None, ""))
        return rc

    def JVOpen(self, dataspec: str, fromtime: str, option: int, a: int, b: int, c: str) -> tuple[int, int, int, str]:
        self.calls.append(("JVOpen", dataspec, fromtime, option))
        self.gets_queue = []
        for filename, records in self.stored_files:
            self._queue_records(filename, records)
        self.gets_queue.append((0, None, ""))
        return self.open_stored_response

    def JVStatus(self) -> int:
        self.calls.append(("JVStatus",))
        return self.status_values.pop(0) if len(self.status_values) > 1 else self.status_values[0]

    def JVGets(self, buff: bytearray, size: int, filename: bytearray) -> tuple[int, Any, str]:
        self.calls.append(("JVGets",))
        if self.gets_hook:
            self.gets_hook()
        item = self.gets_queue.pop(0)
        if isinstance(item[1], BaseException):
            raise item[1]
        return item

    def JVSkip(self) -> None:
        self.calls.append(("JVSkip",))
        # 現在のファイルの残りを読み飛ばす（次の -1 まで捨てる）
        while self.gets_queue and self.gets_queue[0][0] > 0:
            self.gets_queue.pop(0)

    def JVClose(self) -> int:
        self.calls.append(("JVClose",))
        return 0

    def count(self, name: str) -> int:
        return sum(1 for c in self.calls if c[0] == name)


class FakeRuntime:
    """jvlink_client.ComRuntime の代わり。"""

    def __init__(self, jv: FakeJvLink | None = None, dispatch_error: int | None = None) -> None:
        self.jv = jv or FakeJvLink()
        self.dispatch_error = dispatch_error
        self.initialized = 0
        self.uninitialized = 0

    def co_initialize(self) -> None:
        self.initialized += 1

    def co_uninitialize(self) -> None:
        self.uninitialized += 1

    def dispatch(self, prog_id: str) -> FakeJvLink:
        assert prog_id == "JVDTLab.JVLink"
        if self.dispatch_error is not None:
            raise FakeComError(self.dispatch_error, "クラスが登録されていません", None, None)
        return self.jv

    def com_error_hresult(self, exc: BaseException) -> int | None:
        return int(exc.args[0]) if isinstance(exc, FakeComError) else None
