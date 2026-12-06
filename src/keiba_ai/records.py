"""取得元（TARGET CSV / 将来のJV-Link）に依存しない内部データ形式。

IDや馬番などの識別子はすべて文字列で持ち、先頭ゼロを保持する。
数値に変換できない値は黙って0にせず None にし、原値（*_raw）を残す。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RaceRecord:
    race_id: str  # YYYYMMDD + 場所2 + 回次2 + 日次2 + R2（16桁）
    race_date: str  # YYYY-MM-DD
    place_code: str
    place_name: str
    kai: str
    nichi: str
    race_number: str
    race_name: str
    class_code: str
    surface: str
    course_code: str
    distance_m: int | None
    track_condition: str
    field_size: int | None
    source_race_key: str  # 取得元でのレースキー（TARGETはレースIDの先頭8桁）


@dataclass(frozen=True)
class RunnerRecord:
    race_id: str
    horse_number: str  # "01"〜"18"
    horse_id: str
    horse_name: str
    sex: str
    age: int | None
    carried_weight: float | None
    jockey_id: str
    jockey_name: str
    trainer_id: str
    trainer_name: str
    affiliation: str
    body_weight_raw: str
    source_row_id: str  # 取得元の行ID（TARGETはレースID10桁）
    source_line_number: int  # CSVの行番号（見出し行=1）
    raw_values: tuple[str, ...]  # 取得元の原値（全列）


@dataclass(frozen=True)
class ResultRecord:
    race_id: str
    horse_number: str
    finish_position: int | None
    finish_position_raw: str
    arrival_position_raw: str
    abnormal_code_raw: str
    margin_time_raw: str
    popularity_raw: str
    run_time_raw: str
    run_clock_raw: str
    corner_1_raw: str
    corner_2_raw: str
    corner_3_raw: str
    corner_4_raw: str
    last_3f_raw: str
    prize_raw: str
    win_odds_final_raw: str
    win_odds_final: float | None  # 正の数として読めた場合のみ。0以下・欠損はNone
    pci_raw: str


@dataclass(frozen=True)
class OddsSnapshotRecord:
    """発売中オッズの時点記録（1頭・1組合せ分）。確定オッズとは別に保存する。"""

    race_id: str
    bet_type: str  # "win" など
    horse_number: str  # 単勝は馬番。組合せ式別では1頭目
    selection_2: str
    selection_3: str
    odds: float | None  # 数値として使えるオッズ。無投票・取消などは None
    odds_low: float | None
    odds_high: float | None
    odds_raw: str
    popularity: int | None
    odds_status: str
    data_kubun: str
    official_timestamp: str | None  # 提供元の時刻。無い場合は取得時刻で代用せず None
    official_timestamp_raw: str
    fetched_at: str  # このPCで取得した時刻
    content_hash: str  # 同じ内容の重複登録を防ぐための値


@dataclass
class SourceBatch:
    """取得元から読み込んだ1回分のデータ。"""

    source_type: str
    source_name: str
    source_sha256: str
    header: tuple[str, ...]
    races: list[RaceRecord] = field(default_factory=list)
    runners: list[RunnerRecord] = field(default_factory=list)
    results: list[ResultRecord] = field(default_factory=list)
    odds_snapshots: list[OddsSnapshotRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
