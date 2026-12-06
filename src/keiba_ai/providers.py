"""データ取得元のインターフェース。TARGET CSV と JV-Link を差し替え可能にする。"""

from __future__ import annotations

from typing import Protocol

from keiba_ai.records import SourceBatch


class RaceDataProvider(Protocol):
    """取得元が満たすべき形。load() は内部形式（records.py）に変換済みのデータを返す。"""

    source_type: str

    def load(self) -> SourceBatch: ...


class JvLinkProvider:
    """JV-Link取得を学習用の内部形式（SourceBatch）へ変換する取得元（未対応）。

    Phase 2 では、JV-Link の出馬表・馬体重・オッズを jv_races / jv_runners / jv_horse_weights /
    odds_snapshots に保存する（jv_service.py）。TARGET CSV 由来の races / runners へは混ぜない。
    理由: 血統登録番号（JV-Dataは10桁、TARGET CSVは8桁）・クラスコード等の対応をまだ公式資料で確認していないため。
    """

    source_type = "jvlink"

    def load(self) -> SourceBatch:
        raise NotImplementedError(
            "JV-Linkのデータを学習用の races / runners へ変換する処理は未実装です（Phase 2 では jv_races 等へ保存）。"
            "docs/jvlink_plan.md を参照してください。"
        )
