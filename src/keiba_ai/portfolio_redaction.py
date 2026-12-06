"""ポートフォリオ版で非公開にした処理の目印。

JRA-VAN Data Lab. の仕様書・SDK に基づく部分（固定長レコードのバイト位置、JV-Link の COM 呼出し、
仕様書のコード表）は、契約上の配慮から公開版に含めていない。該当する関数はシグネチャだけを残し、
呼ばれるとこの例外を送出する。
"""

from __future__ import annotations


class RedactedInPortfolio(NotImplementedError):
    """公開版では非公開にした処理が呼ばれた。"""

    def __init__(self, name: str) -> None:
        super().__init__(f"{name} はポートフォリオ版では非公開です（JRA-VAN の仕様書・SDK に基づく実装のため）。")
        self.name = name
