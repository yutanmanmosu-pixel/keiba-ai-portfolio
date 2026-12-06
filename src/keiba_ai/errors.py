"""利用者に表示するエラー。メッセージは原因と対処が分かる日本語にする。"""

from __future__ import annotations


class KeibaAIError(Exception):
    """このアプリが想定しているエラー。CLIは内容と対処だけを表示する。"""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class SourceFormatError(KeibaAIError):
    """CSV等の入力形式が想定と違う。"""


class InsufficientDataError(KeibaAIError):
    """学習に必要なデータ量・期間が足りない。"""


class LeakageError(KeibaAIError):
    """レース後にしか分からない情報が説明変数に混入しようとした。"""
