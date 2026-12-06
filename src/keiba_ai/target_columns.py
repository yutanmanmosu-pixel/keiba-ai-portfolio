"""TARGET frontier JV「成績CSV」（52列）の列対応表。

列名の自動推測に頼らず、**列の位置**と**意味**をここで固定する。
位置・見出し・判明時点を変更した場合は tests/test_target_columns.py も更新すること。

判明時点（timing）は、勝率モデルの説明変数に使えるかを判断するための分類。
- IDENTIFIER : 結合・追跡用のID。説明変数にはしない。
- PRE_RACE   : 枠順確定後の出馬表の時点で分かる値。
- RACE_DAY   : 当日発走前に分かるが、取得時刻を保存できるまで使わない値（馬場状態・馬体重）。
- POST_RACE  : レース後にしか分からない値。当該レースの説明変数に絶対に使わない。
- FINAL_MARKET: 確定オッズ・確定人気。説明変数に使わない（期待値計算・事後比較専用）。
- UNKNOWN    : 意味や記録時点が未確認。確認できるまで説明変数に使わない。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Timing(StrEnum):
    IDENTIFIER = "identifier"
    PRE_RACE = "pre_race"
    RACE_DAY = "race_day"
    POST_RACE = "post_race"
    FINAL_MARKET = "final_market"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ColumnSpec:
    index: int
    header: str
    name: str
    timing: Timing
    note: str = ""


TARGET_RESULT_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec(0, "年", "year_yy", Timing.IDENTIFIER, "西暦下2桁"),
    ColumnSpec(1, "月", "month", Timing.IDENTIFIER),
    ColumnSpec(2, "日", "day", Timing.IDENTIFIER),
    ColumnSpec(3, "回次", "kai", Timing.IDENTIFIER),
    ColumnSpec(4, "場所", "place_name", Timing.PRE_RACE),
    ColumnSpec(5, "日次", "nichi", Timing.IDENTIFIER),
    ColumnSpec(6, "レース番号", "race_number", Timing.IDENTIFIER),
    ColumnSpec(7, "レース名", "race_name", Timing.PRE_RACE),
    ColumnSpec(8, "クラスコード", "class_code", Timing.PRE_RACE, "コードの正式な意味は未確認"),
    ColumnSpec(9, "芝・ダ", "surface", Timing.PRE_RACE),
    ColumnSpec(10, "コースコード", "course_code", Timing.PRE_RACE, "コードの正式な意味は未確認"),
    ColumnSpec(11, "距離", "distance_m", Timing.PRE_RACE),
    ColumnSpec(12, "馬場状態", "track_condition", Timing.RACE_DAY),
    ColumnSpec(13, "馬名", "horse_name", Timing.PRE_RACE, "末尾に空白詰めあり"),
    ColumnSpec(14, "性別", "sex", Timing.PRE_RACE),
    ColumnSpec(15, "年齢", "age", Timing.PRE_RACE),
    ColumnSpec(16, "騎手名", "jockey_name", Timing.PRE_RACE),
    ColumnSpec(17, "斤量", "carried_weight", Timing.PRE_RACE),
    ColumnSpec(18, "頭数", "field_size", Timing.PRE_RACE, "取消馬を含む登録頭数か要確認"),
    ColumnSpec(19, "馬番", "horse_number", Timing.IDENTIFIER, "2桁ゼロ埋め文字列"),
    ColumnSpec(20, "確定着順", "finish_position", Timing.POST_RACE, "異常時は0"),
    ColumnSpec(21, "入線着順", "arrival_position", Timing.POST_RACE),
    ColumnSpec(22, "異常コード", "abnormal_code", Timing.POST_RACE, "JRA-VANコード表2101 異常区分コード（eligibility.py）"),
    ColumnSpec(23, "着差タイム", "margin_time", Timing.POST_RACE),
    ColumnSpec(24, "人気順", "popularity", Timing.FINAL_MARKET, "確定人気"),
    ColumnSpec(25, "走破タイム", "run_time", Timing.POST_RACE, "秒"),
    ColumnSpec(26, "走破時計", "run_clock", Timing.POST_RACE),
    ColumnSpec(27, "", "unnamed_27", Timing.UNKNOWN, "見出しが空欄。意味未確認"),
    ColumnSpec(28, "通過順1", "corner_1", Timing.POST_RACE),
    ColumnSpec(29, "通過順2", "corner_2", Timing.POST_RACE),
    ColumnSpec(30, "通過順3", "corner_3", Timing.POST_RACE),
    ColumnSpec(31, "通過順4", "corner_4", Timing.POST_RACE),
    ColumnSpec(32, "上がり3Fタイム", "last_3f", Timing.POST_RACE),
    ColumnSpec(33, "馬体重", "body_weight", Timing.RACE_DAY),
    ColumnSpec(34, "調教師", "trainer_name", Timing.PRE_RACE),
    ColumnSpec(35, "所属地", "affiliation", Timing.PRE_RACE),
    ColumnSpec(36, "賞金", "prize", Timing.POST_RACE),
    ColumnSpec(37, "血統登録番号", "horse_id", Timing.IDENTIFIER),
    ColumnSpec(38, "騎手コード", "jockey_id", Timing.IDENTIFIER),
    ColumnSpec(39, "調教師コード", "trainer_id", Timing.IDENTIFIER),
    ColumnSpec(40, "レースID", "target_row_id", Timing.IDENTIFIER, "場所2+年2+回1+日1+R2+馬番2"),
    ColumnSpec(41, "現馬主名", "owner_name_current", Timing.UNKNOWN, "「現」馬主のため出走当時と異なる可能性"),
    ColumnSpec(42, "生産者名", "breeder_name", Timing.PRE_RACE),
    ColumnSpec(43, "父馬名", "sire_name", Timing.PRE_RACE),
    ColumnSpec(44, "母馬名", "dam_name", Timing.PRE_RACE),
    ColumnSpec(45, "母の父馬名", "broodmare_sire_name", Timing.PRE_RACE),
    ColumnSpec(46, "毛色", "coat_color", Timing.PRE_RACE),
    ColumnSpec(47, "生年月日", "birth_date", Timing.PRE_RACE),
    ColumnSpec(48, "単勝オッズ", "win_odds_final", Timing.FINAL_MARKET, "確定単勝オッズ"),
    ColumnSpec(49, "馬印1", "horse_mark_1", Timing.UNKNOWN, "ユーザー印。記入時点が不明"),
    ColumnSpec(50, "レース印1", "race_mark_1", Timing.UNKNOWN, "ユーザー印。記入時点が不明"),
    ColumnSpec(51, "PCI", "pci", Timing.POST_RACE, "レース結果から算出される指数"),
)

EXPECTED_COLUMN_COUNT = len(TARGET_RESULT_COLUMNS)
EXPECTED_HEADER: tuple[str, ...] = tuple(c.header for c in TARGET_RESULT_COLUMNS)

# 位置で値を取り出すための索引（例: COL["horse_number"] -> 19）
COL: dict[str, int] = {c.name: c.index for c in TARGET_RESULT_COLUMNS}
SPEC_BY_NAME: dict[str, ColumnSpec] = {c.name: c for c in TARGET_RESULT_COLUMNS}

# 当該レースの説明変数に使ってはいけない列（内部名）
NOT_FOR_FEATURES: frozenset[str] = frozenset(
    c.name
    for c in TARGET_RESULT_COLUMNS
    if c.timing in (Timing.POST_RACE, Timing.FINAL_MARKET, Timing.RACE_DAY, Timing.UNKNOWN)
)
