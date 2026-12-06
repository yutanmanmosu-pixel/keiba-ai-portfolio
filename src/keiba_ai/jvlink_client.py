"""JV-Link（COM）を呼ぶ薄いアダプタ。解析・DB保存・表示はここに書かない。

ポートフォリオ版について: JV-Link（COM）を実際に呼ぶ処理は、JRA-VAN の SDK・インターフェース仕様書に基づくため
非公開とし、メソッドのシグネチャだけを残して RedactedInPortfolio を送出する。
排他ロック（jvlink_lock.py）との連携のための引数は残している。テストでは同じ形の偽物セッションを使う。
"""

from __future__ import annotations

from keiba_ai.portfolio_redaction import RedactedInPortfolio  # noqa: F401

import struct
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_lock import PRODUCTION_TIMEOUT_SECONDS, jvlink_exclusive
from keiba_ai.jvlink_specs import SOFTWARE_ID

PROG_ID = "JVDTLab.JVLink"

# COMのHRESULT（Windows SDK winerror.h）
_HRESULT_CLASS_NOT_REGISTERED = -2147221164  # REGDB_E_CLASSNOTREG
_HRESULT_INVALID_CLASS_STRING = -2147221005  # CO_E_CLASSSTRING

BITNESS_HINT = (
    "Pythonのbit数とJV-Linkのbit数が一致しているか確認してください。"
    "このツールは64bit版Pythonから64bit版JV-Link（Ver.5.0.0以降）を使います。"
    "python -m keiba_ai jvlink-check で詳しく確認できます。"
)


def python_bits() -> int:
    return struct.calcsize("P") * 8


@dataclass(frozen=True)
class OpenResult:
    """JVOpen の結果。"""

    read_count: int
    download_count: int
    last_file_timestamp: str


class ComRuntime:
    """pythoncom と win32com を遅延読込する。テストでは同じ形の偽物を渡す。"""

    def __init__(self) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.ComRuntime.__init__")

    def co_initialize(self) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.ComRuntime.co_initialize")

    def co_uninitialize(self) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.ComRuntime.co_uninitialize")

    def dispatch(self, prog_id: str) -> Any:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.ComRuntime.dispatch")

    def com_error_hresult(self, exc: BaseException) -> int | None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.ComRuntime.com_error_hresult")


class JvLinkSession:
    """JV-Link 1インスタンス分のセッション。1つのスレッド内で使う（COMのアパートメントを跨がない）。"""

    def __init__(
        self,
        runtime: Any | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 0.5,
        download_timeout_seconds: float = 600.0,
        download_progress: Callable[[int, int], None] | None = None,
        lock_timeout_seconds: float = PRODUCTION_TIMEOUT_SECONDS,
        lock_label: str = "",
    ) -> None:
        self._runtime_arg = runtime
        self._runtime: Any = None
        self._jv: Any = None
        self._sleep = sleep
        self._poll_interval = poll_interval
        self._download_timeout = download_timeout_seconds  # 進捗（完了ファイル数）が増えない状態の上限秒数
        self._download_progress = download_progress
        self._co_initialized = False
        self._is_open = False
        self._stored_mode = False
        self.current_filename = ""
        # 複数プロセスが同時にJV-Linkセッションを開くと無期限にブロックする実機での既知の問題への対策。
        # lock_timeout_seconds・lock_labelは呼び出し元（run-timepoints=長め、研究系=短め）で使い分ける。
        self._lock_timeout_seconds = lock_timeout_seconds
        self._lock_label = lock_label
        self._lock_cm: Any = None

    # ---- 開始・終了 --------------------------------------------------------------------------------

    def __enter__(self) -> JvLinkSession:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.__enter__")

    def __exit__(self, *exc: object) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.__exit__")

    def start(self) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.start")

    def _release_lock(self) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession._release_lock")

    def shutdown(self) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.shutdown")

    @property
    def version(self) -> str:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.version")

    def _require(self) -> Any:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession._require")

    # ---- 取得要求 ----------------------------------------------------------------------------------

    def rt_open(self, dataspec: str, key: str) -> bool:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.rt_open")

    def open_stored(self, dataspec: str, fromtime: str, option: int) -> OpenResult | None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.open_stored")

    def _wait_for_download(self, download_count: int) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession._wait_for_download")

    # ---- 読出し ------------------------------------------------------------------------------------

    def records(self, wanted_types: Iterable[str] | None = None) -> Iterator[bytes]:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.records")

    def read_stream(self) -> Iterator[tuple[str, bytes | None]]:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.read_stream")

    def skip_file(self) -> None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.skip_file")

    @property
    def total_read_size_kb(self) -> int | None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.total_read_size_kb")

    def close(self) -> int | None:
        """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
        raise RedactedInPortfolio("jvlink_client.JvLinkSession.close")
