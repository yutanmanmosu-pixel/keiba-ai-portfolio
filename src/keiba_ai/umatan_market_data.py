"""馬単（umatan/exacta）市場データの取得準備。**まだJV-Linkへの新規接続は行わない。**

このモジュールは「馬単オッズ・払戻を将来取得するための土台」であり、実際の取得（`fetch`系コマンド）は
JV-Link Starter Kit 側で馬単のデータ種別がGUIで有効化されていることを人間が確認した後にしか実行できない
（`docs/umatan_market_data_plan.md` 参照）。

**根拠（推測禁止・ローカルの公式資料のみを使用）**:
- `JRA-VAN Data Lab. SDK Ver5.0.0`（`<ユーザーのDownloads>\\JVDTLABSDK500_64bit\\`。各PCのSDK展開先）
  「JV-Data構造体/Python版/JVData_Struct.py」`JV_O4_ODDS_UMATAN` / `ODDS_UMATAN_INFO` / `JV_HR_PAY.PayUmatan`
- 「JV-Data仕様書 第4.9.0.1版」フォーマット「10.オッズ4（馬単）」「4.払戻」「データ種別一覧」
- 馬単オッズのデータ種別は **0B34**（速報オッズ・馬単。レコード種別 O4）。中間・前日売最終・最終・確定を
  すべてこの1種別でカバーする（単勝の0B31・馬連の0B32と同じ設計）。**馬連の0B42（時系列。集計済み・提供期間
  1年間）に対応する「0B44」的な時系列専用データ種別は、JV-Data仕様書に0B4Xを網羅的に検索しても存在しない**
  （0B41・0B42のみ）。したがって馬単の時系列オッズは、0B34を自分で継続的にポーリングして自分で時系列に
  組み立てる以外に方法が無く、**過去に遡って取得することはできない**（提供期間1週間。今後のレースぶんしか
  時系列を作れない）。
- 馬単の払戻・返還/特払/不成立は、単勝と同じ HR（払戻）レコードの中に既に構造として存在する
  （`<馬単払戻>`、不成立/特払/返還フラグ）。HRは既存の
  `0B15`（速報レース情報）で既に取得しているデータ種別なので、**払戻についてはデータ種別の新規追加は不要**
  （パース処理の拡張だけで足りる）。ただし、過去のHRレコードの生バイト列はどこにも保存されておらず
  （本番DBは解析済みの単勝払戻だけを保持）、過去分の馬単払戻を得るには HR を「RACE」データ種別の
  セットアップデータ（option=3/4）として再取得する必要がある（新しいデータ種別の追加ではないが、
  実際の取得＝JV-Linkへの新規アクセスであることに変わりはない）。
"""
from __future__ import annotations

from keiba_ai.portfolio_redaction import RedactedInPortfolio  # noqa: F401

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from keiba_ai.jvdata import JvDataFormatError, RecordHeader, _field, _header, _int_or_none, official_timestamp  # noqa: PLC2701

RESEARCH_DB_PATH = Path("data") / "umatan" / "umatan_market.db"

# JV-Data仕様書「10.オッズ4（馬単）」項番2・データ区分。単勝(O1)・馬連(O2)と同じ並び。
ODDS_DATA_KUBUN_LABELS: dict[str, str] = {
    "1": "中間", "2": "前日売最終", "3": "最終", "4": "確定", "5": "確定(月曜)", "9": "レース中止", "0": "該当レコード削除",
}
PRE_RACE_KUBUN = frozenset({"1", "2", "3"})  # 発走前（予測に使ってよい）
FINAL_KUBUN = frozenset({"4", "5"})          # 確定（評価・払戻の根拠にだけ使う。予測には使わない）

UMATAN_ODDS_DATASPEC = "0B34"     # 速報オッズ（馬単）。中間〜確定をすべてこの1種別でカバーする
UMATAN_RECORD_TYPE = "O4"
UMATAN_PAIR_COUNT = 306           # 18頭立ての順列数（18×17）。JVData_Struct.py JV_O4_ODDS_UMATAN と同じ

# JV-Data仕様書 10.オッズ4（馬単）項番14b。特殊値（2004年8月13日以前は9999.9倍が上限で "099999" がその印）
EXACTA_ODDS_SPECIAL: dict[str, str] = {
    "099999": "over_limit",   # 9999.9倍以上（2004-08-13以前の上限マーカー。それ以降は実数値そのものが入る）
    "000000": "no_votes", "------": "cancelled_before_sale", "******": "cancelled_after_sale",
}

PAY_INFO2_LENGTH = 16


@dataclass(frozen=True)
class ExactaOdds:
    """1組（着順つき）ぶんの馬単オッズ。horse_first→horse_second の順（順序を保つ。canonical化しない）。"""

    horse_first: str   # 馬番（2桁）。1着側
    horse_second: str  # 馬番（2桁）。2着側
    odds: float | None
    odds_raw: str
    popularity: int | None
    popularity_raw: str
    status: str  # ok / over_limit / no_votes / cancelled_before_sale / cancelled_after_sale / unknown


@dataclass(frozen=True)
class OddsExacta:
    """O4（馬単オッズ）レコード1件。"""

    header: RecordHeader
    announced_raw: str
    announced_at: str | None
    registered_count: int | None
    starters_count: int | None
    sale_flag: str  # 0:発売なし 1:発売前取消 3:発売後取消 7:発売あり
    pairs: tuple[ExactaOdds, ...]  # 発売あり・登録ありの組だけ（空欄は除く）
    total_votes_raw: str

    @property
    def data_kubun_label(self) -> str:
        return ODDS_DATA_KUBUN_LABELS.get(self.header.data_kubun, "不明")

    @property
    def is_pre_race(self) -> bool:
        return self.header.data_kubun in PRE_RACE_KUBUN

    @property
    def is_final(self) -> bool:
        return self.header.data_kubun in FINAL_KUBUN


def _parse_exacta_entry(data: bytes, base: int) -> ExactaOdds | None:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("umatan_market_data._parse_exacta_entry")


def parse_o4(data: bytes) -> OddsExacta:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("umatan_market_data.parse_o4")


@dataclass(frozen=True)
class UmatanPayout:
    """<馬単払戻>（HRレコード内）の1件。"""

    horse_first: str
    horse_second: str
    payout_raw: str
    payout_yen: int | None
    popularity_raw: str
    popularity: int | None


def parse_hr_umatan_payouts(data: bytes) -> tuple[UmatanPayout, ...]:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("umatan_market_data.parse_hr_umatan_payouts")


# HRの不成立/特払/返還フラグ（各9賭式×1バイト）は、本番の jv_payout_races（not_established_flags_json 等）に
# "exacta" キーとして**既に保存済み**（既存の win 向けパイプラインが全賭式ぶん解析しているため。§監査で確認済み）。
# ここで重複して実装しない。評価コードは jv_payout_races を読み取り専用でJOINして使う（umaren_prediction_results
# と同じ設計。src/keiba_ai/umatan_market_evaluate.py 参照）。


# ---------------------------------------------------------------------------------------------------------
# DBスキーマ（研究用・別ファイル。本番DBには一切書かない）
# ---------------------------------------------------------------------------------------------------------

SCHEMA = """
-- 馬単オッズの時系列スナップショット（自前でポーリングして作る。JRA-VAN側の時系列一括提供は無い）。
-- 馬単は順序つきなので horse_a→horse_b と horse_b→horse_a は別行（canonical化しない）。
CREATE TABLE IF NOT EXISTS umatan_snapshots (
    race_id          TEXT NOT NULL,
    slot             TEXT NOT NULL,      -- 自前のポーリング区分（例: '30'/'20'/'10'/'5'。0B34由来のdata_kubunとは別概念）
    horse_a          TEXT NOT NULL,      -- 1着側（先着）を想定する馬番
    horse_b          TEXT NOT NULL,      -- 2着側（後着）を想定する馬番
    odds             REAL,
    odds_raw         TEXT,
    odds_status      TEXT NOT NULL,
    popularity       INTEGER,
    data_kubun       TEXT NOT NULL,      -- O4のデータ区分（1-5,9,0）
    announcement_time TEXT,              -- 発表月日時分（O4から。JST ISO8601）
    snapshot_time    TEXT NOT NULL,      -- このPCが実際にO4を取得した時刻（JST ISO8601）
    source           TEXT NOT NULL,      -- jvlink:0B34
    PRIMARY KEY (race_id, slot, horse_a, horse_b)
);
CREATE INDEX IF NOT EXISTS idx_umatan_snapshots_race ON umatan_snapshots(race_id, slot);
CREATE TRIGGER IF NOT EXISTS umatan_snapshots_no_update BEFORE UPDATE ON umatan_snapshots
BEGIN SELECT RAISE(ABORT, 'umatan_snapshots は追記のみです（保存済みの時点オッズは変更できません）'); END;
CREATE TRIGGER IF NOT EXISTS umatan_snapshots_no_delete BEFORE DELETE ON umatan_snapshots
BEGIN SELECT RAISE(ABORT, 'umatan_snapshots は追記のみです（保存済みの時点オッズは削除できません）'); END;

-- 馬単の確定オッズ（O4のデータ区分=4/5の回）。horse_a→horse_bの順序を保つ。
CREATE TABLE IF NOT EXISTS umatan_final_odds (
    race_id      TEXT NOT NULL,
    horse_a      TEXT NOT NULL,
    horse_b      TEXT NOT NULL,
    final_odds   REAL,
    popularity   INTEGER,
    announced_at TEXT,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (race_id, horse_a, horse_b)
);
CREATE TRIGGER IF NOT EXISTS umatan_final_odds_no_update BEFORE UPDATE ON umatan_final_odds
BEGIN SELECT RAISE(ABORT, 'umatan_final_odds は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umatan_final_odds_no_delete BEFORE DELETE ON umatan_final_odds
BEGIN SELECT RAISE(ABORT, 'umatan_final_odds は追記のみです'); END;

-- 馬単払戻（HRの<馬単払戻>から。的中組だけが入る。返還・特払・不成立の有無は本番DBの jv_payout_races を
-- 読み取り専用でJOINして判定する。ここに重複して持たない＝二重管理・不整合を避ける）。
CREATE TABLE IF NOT EXISTS umatan_payouts (
    race_id      TEXT NOT NULL,
    first_horse  TEXT NOT NULL,
    second_horse TEXT NOT NULL,
    payout_yen   INTEGER,
    popularity   INTEGER,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (race_id, first_horse, second_horse)
);
CREATE TRIGGER IF NOT EXISTS umatan_payouts_no_update BEFORE UPDATE ON umatan_payouts
BEGIN SELECT RAISE(ABORT, 'umatan_payouts は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umatan_payouts_no_delete BEFORE DELETE ON umatan_payouts
BEGIN SELECT RAISE(ABORT, 'umatan_payouts は追記のみです'); END;
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


@contextmanager
def connect(db_path: str | Path = RESEARCH_DB_PATH) -> Iterator[sqlite3.Connection]:
    """研究用DB（本番DBとは別ファイル）を開く。無ければ作る。ensure_schema も実行する。`with` で使うと
    きちんと閉じる（db.connect() と同じ規約）。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        ensure_schema(conn)
        yield conn
    finally:
        conn.close()
