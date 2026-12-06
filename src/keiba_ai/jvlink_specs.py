"""JV-Link で扱うデータ種別と、要求キーの検証。

根拠:
- JV-Linkインターフェース仕様書 第4.9.0.1版 JVRTOpen（p.22）
  key は提供単位に応じて "YYYYMMDDJJKKHHRR" / "YYYYMMDDJJRR"（レース毎）、"YYYYMMDD"（開催日単位）。
- JV-Data仕様書 第4.9.0.1版「データ種別一覧」「データ提供タイミング・提供単位」
- JV-Linkインターフェース仕様書 JVInit（p.10）: 開発中のソフトウェアIDは "UNKNOWN"。
"""

from __future__ import annotations

from keiba_ai.portfolio_redaction import RedactedInPortfolio  # noqa: F401

from dataclasses import dataclass
from datetime import date

from keiba_ai.errors import SourceFormatError
from keiba_ai.ids import JRA_PLACE_CODES

# JVInit に渡すソフトウェアID。利用キーではない（利用キーはJV-Link設定画面で管理する）。
SOFTWARE_ID = "UNKNOWN"


# JRAのレース番号は1日12Rまで。
MAX_RACE_NUMBER = 12


@dataclass(frozen=True)
class DataSpec:
    spec_id: str
    name: str
    api: str  # "JVRTOpen"（速報系） / "JVOpen"（蓄積系）
    key_units: tuple[str, ...]  # "race"（YYYYMMDDJJRR）/ "date"（YYYYMMDD）
    record_types: tuple[str, ...]
    provision: str  # 提供時期・期間の要約（JV-Data仕様書）
    bet_type: str | None = None  # オッズの場合の式別（odds_snapshots.bet_type）
    implemented: bool = True


# ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく値のため）
DATA_SPECS: dict[str, DataSpec] = {}

# JVOpen の option（インターフェース仕様書 p.18）
JVOPEN_OPTION_NORMAL = 1
JVOPEN_OPTION_THIS_WEEK = 2
JVOPEN_OPTION_SETUP = 3
JVOPEN_OPTION_SETUP_NO_DIALOG = 4  # ダイアログ無しセットアップ（初回のみダイアログを表示）

# 過去データの取得（Phase 3A）: RACE のセットアップデータから読むレコード種別。
# JV-Data仕様書「データ種別一覧（3）セットアップデータ」RACE = RA SE HR H1 H6 O1〜O6 WF JG。
# 蓄積系は1ファイル1レコード種別なので、これ以外のファイルは JVSkip で読み飛ばす。
# WF（30.重勝式(WIN5)）は2011年4月以降が提供される。それ以前の月には WF ファイル自体が無い。
HISTORY_DATASPEC = "RACE"
HISTORY_RECORD_TYPES: tuple[str, ...] = ("RA", "SE", "HR", "WF")


@dataclass(frozen=True)
class BackfillSpec:
    """セットアップデータ（JVOpen option=3/4）で過去分を取り込む単位。backfill-* コマンドが使う。

    chunking="month" は開催月（調教は調教月）ごとに JVOpen を分ける。"single" は期間を分けずに1回で読む
    （血統はレース日で分かれないため）。earliest は JV-Data仕様書「データ種別一覧（3）セットアップデータ」の下限。
    """

    kind: str  # コマンドの --kind に渡す名前
    dataspec: str
    record_types: tuple[str, ...]
    earliest: date
    label: str
    chunking: str = "month"
    table: str = ""  # 取り込み状況を数える表（調教のみ）
    note: str = ""  # 提供範囲の注意書き（コマンドが表示する）


# 調教のセットアップデータ（JV-Data仕様書「データ種別一覧（3）セットアップデータ」）
TRAINING_SPECS: dict[str, BackfillSpec] = {
    "hanro": BackfillSpec(
        "hanro", "SLOP", ("HC",), date(2003, 1, 1), "坂路調教", table="jv_training_hanro",
        note="美浦の坂路は2004年11月29日以前が600m計測です（その行は short_course=1 を立て、4ハロンの時計を"
             "他と比べられないようにします）。",
    ),
    "wood": BackfillSpec(
        "wood", "WOOD", ("WC",), date(2021, 7, 27), "ウッドチップ調教", table="jv_training_wood",
        note="ウッドチップは美浦2021年7月27日・栗東2021年12月7日以降の提供です（美浦2000m・栗東1800m計測のため、"
             "栗東では10ハロンの時計が設定されません）。",
    ),
}

# 血統のセットアップデータ。開催日で分かれないので期間を月に分けない
PEDIGREE_SPEC = BackfillSpec(
    "pedigree", "BLOD", ("SK", "HN", "BT", "BR"), date(1986, 1, 1), "血統情報", chunking="single",
    note="SK（産駒マスタ）・HN（繁殖馬マスタ）は1986年以降、BT（系統情報）は全件が対象です。",
)


# 当月の結果取込み（作業A）: 通常データ（option=1）の RACE。月曜14:00頃に提供される確定レース情報（成績）を読む。
# JV-Data仕様書「データ提供タイミング・提供単位（1）蓄積系」RACE 月曜 確定レース情報、提供期間1年間。
CURRENT_RESULTS_DATASPEC = "RACE"
CURRENT_RESULTS_OPTION = JVOPEN_OPTION_NORMAL


def get_spec(spec_id: str) -> DataSpec:
    spec = DATA_SPECS.get(spec_id)
    if spec is None:
        raise SourceFormatError(f"データ種別ID「{spec_id}」はこのツールで扱っていません。")
    if not spec.implemented:
        raise SourceFormatError(
            f"データ種別ID「{spec_id}」（{spec.name}）は将来用として定義のみで、まだ取得処理を実装していません。"
        )
    return spec


@dataclass(frozen=True)
class RaceKey:
    """JVRTOpen のレース毎キー "YYYYMMDDJJRR"。"""

    raw: str
    race_date: date
    place_code: str
    race_number: str

    @property
    def date_key(self) -> str:
        return self.raw[:8]

    @property
    def place_name(self) -> str:
        return JRA_PLACE_CODES.get(self.place_code, self.place_code)

    @property
    def label(self) -> str:
        return f"{self.race_date:%Y-%m-%d} {self.place_name} {int(self.race_number)}R"


def _parse_date(text: str, what: str) -> date:
    try:
        return date(int(text[0:4]), int(text[4:6]), int(text[6:8]))
    except ValueError:
        raise SourceFormatError(f"{what}「{text}」の年月日が実在しない日付です。", "YYYYMMDD の形式で指定してください。") from None


def parse_date_key(text: str) -> date:
    """開催日単位のキー "YYYYMMDD" を検証する。"""
    value = text.strip()
    if len(value) != 8 or not value.isdigit():
        raise SourceFormatError(f"日付「{text}」が YYYYMMDD（8桁の数字）ではありません。", "例: 20260913")
    return _parse_date(value, "日付")


def parse_race_key(text: str) -> RaceKey:
    """レース指定キー "YYYYMMDDJJRR"（年月日8桁+競馬場コード2桁+レース番号2桁）を検証する。"""
    value = text.strip()
    if len(value) != 12 or not value.isdigit():
        raise SourceFormatError(
            f"レースキー「{text}」が YYYYMMDDJJRR（12桁の数字）ではありません。",
            "例: 202609130611（2026年9月13日 中山(06) 11R）。競馬場コード: "
            + "、".join(f"{code}={name}" for code, name in JRA_PLACE_CODES.items()),
        )
    race_date = _parse_date(value[:8], "レースキーの日付")
    place_code = value[8:10]
    if place_code not in JRA_PLACE_CODES:
        raise SourceFormatError(
            f"レースキー「{text}」の競馬場コード「{place_code}」は中央競馬（01〜10）ではありません。",
            "JV-Data仕様書 コード表2001 の 01〜10 を指定してください。",
        )
    race_number = value[10:12]
    if not 1 <= int(race_number) <= MAX_RACE_NUMBER:
        raise SourceFormatError(f"レースキー「{text}」のレース番号「{race_number}」は 01〜{MAX_RACE_NUMBER} の範囲外です。")
    return RaceKey(raw=value, race_date=race_date, place_code=place_code, race_number=race_number)


def race_key_from_race_id(race_id: str) -> str:
    """内部レースID（16桁: YYYYMMDD+JJ+KK+HH+RR）から JVRTOpen 用12桁キーを作る。"""
    if len(race_id) != 16 or not race_id.isdigit():
        raise SourceFormatError(f"レースID「{race_id}」が16桁の数字ではありません。")
    return race_id[:10] + race_id[14:16]
