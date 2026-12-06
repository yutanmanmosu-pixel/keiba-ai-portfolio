"""JV-Link メソッドの戻り値（コード）を扱う例外。

ポートフォリオ版について: JV-Linkインターフェース仕様書のコード表（各コードの意味）は契約上の配慮から非公開とし、
空の表にしている。例外クラスと分類（通信エラーかどうか等）の仕組みは自作部分として公開している。
"""

from __future__ import annotations

from keiba_ai.portfolio_redaction import RedactedInPortfolio  # noqa: F401

from dataclasses import dataclass

from keiba_ai.errors import KeibaAIError


@dataclass(frozen=True)
class CodeInfo:
    meaning: str
    hint: str
    category: str  # ok / no_data / parameter / usage / config / auth / internal / server / download / setup



# ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく値のため）
OPEN_CODES: dict[int, CodeInfo] = {}

# ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく値のため）
INIT_CODES: dict[int, CodeInfo] = {}


# ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく値のため）
STATUS_CODES: dict[int, CodeInfo] = {}

# ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく値のため）
READ_CODES: dict[int, CodeInfo] = {}

METHOD_CODES: dict[str, dict[int, CodeInfo]] = {
    "JVInit": INIT_CODES,
    "JVOpen": OPEN_CODES,
    "JVRTOpen": OPEN_CODES,
    "JVStatus": STATUS_CODES,
    "JVGets": READ_CODES,
    "JVRead": READ_CODES,
    "JVClose": {0: CodeInfo("正常", "", "ok")},
}

COMMUNICATION_CATEGORIES = frozenset({"server", "download"})

CATEGORY_LABELS: dict[str, str] = {
    "ok": "正常",
    "no_data": "該当データなし",
    "parameter": "パラメータ不正",
    "usage": "呼出し順序の誤り",
    "config": "JV-Link設定の問題",
    "auth": "認証・利用キーの問題",
    "internal": "JV-Link内部エラー",
    "server": "通信エラー（サーバー）",
    "download": "通信エラー（ダウンロード）",
    "setup": "セットアップ処理",
    "contention": "他プロセスが使用中（排他ロック取得待ちタイムアウト）",
    "unknown": "仕様書に記載のないコード",
}


def code_info(method: str, code: int) -> CodeInfo:
    table = METHOD_CODES.get(method, {})
    if code in table:
        return table[code]
    return CodeInfo(
        "仕様書に記載のないコード",
        "JV-Linkインターフェース仕様書のコード表を確認してください。",
        "unknown",
    )


def describe(method: str, code: int) -> str:
    """例: 'JVRTOpen の戻り値 -301（認証エラー）'"""
    return f"{method} の戻り値 {code}（{code_info(method, code).meaning}）"


class JvLinkError(KeibaAIError):
    """JV-Link が負のエラーコードを返した、またはCOMの呼出しに失敗した。"""

    def __init__(self, method: str, code: int | None, message: str | None = None, hint: str | None = None) -> None:
        info = code_info(method, code) if code is not None else None
        text = message or (describe(method, code) if code is not None else f"{method} の呼出しに失敗しました")
        super().__init__(text, hint if hint is not None else (info.hint if info else ""))
        self.method = method
        self.code = code
        self.category = info.category if info else "unknown"

    @property
    def is_communication_error(self) -> bool:
        return self.category in COMMUNICATION_CATEGORIES

    @property
    def category_label(self) -> str:
        return CATEGORY_LABELS.get(self.category, self.category)
