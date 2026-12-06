"""JV-Data（JRA-VAN）レコードの解析結果の型と、表示用のラベル。

ポートフォリオ版について: 固定長レコードのバイト位置・レコード長など、JRA-VAN Data Lab. の仕様書・SDK に
基づく解析処理は契約上の配慮から非公開とし、関数のシグネチャだけを残して RedactedInPortfolio を送出する。
解析結果の型（dataclass）、表示用ラベル、日時・数値の変換ヘルパーは自作部分として公開している。
"""

from __future__ import annotations

from keiba_ai.portfolio_redaction import RedactedInPortfolio  # noqa: F401

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from keiba_ai.eligibility import code_label
from keiba_ai.errors import SourceFormatError
from keiba_ai.ids import JRA_PLACE_CODES

JST = timezone(timedelta(hours=9))




def _is_compact(data: bytes, record_type: str) -> bool:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._is_compact")


class JvDataFormatError(SourceFormatError):
    """レコード長・文字コード・値の形式が JV-Data仕様書と合わない。"""


def _field(data: bytes, start: int, length: int, record_type: str, name: str) -> str:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._field")


def _text(data: bytes, start: int, length: int, record_type: str, name: str) -> str:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._text")


def _int_or_none(raw: str) -> int | None:
    value = raw.strip()
    return int(value) if value.isdigit() else None


def _tenths_or_none(raw: str) -> float | None:
    """0.1秒単位で提供されるタイム（例 "124" = 12.4秒）を秒にする。

    空白（未設定）と 0（平地競走のみ設定・障害競走のみ設定の項目で、対象外のときの初期値）は欠損として None。
    """
    value = raw.strip()
    if not value.isdigit() or int(value) == 0:
        return None
    return int(value) / 10


def _code_or_none(raw: str) -> str | None:
    """未設定のコード（空白・すべて0）を欠損にする。

    マスタ系レコードの繁殖登録番号・生産者コード・輸入年は、該当が無いとき空白かゼロ埋めで提供される
    （JV-Data仕様書 18.繁殖馬マスタ／19.産駒マスタ の「初期値」）。キー項目にはこの関数を使わない。
    """
    value = raw.strip()
    if not value or set(value) == {"0"}:
        return None
    return value


def _iso_date_or_none(raw: str) -> str | None:
    """yyyymmdd 8桁を YYYY-MM-DD にする。空白・ゼロ・桁数違いは None。"""
    value = raw.strip()
    if len(value) != 8 or not value.isdigit() or value == "00000000":
        return None
    return f"{value[0:4]}-{value[4:6]}-{value[6:8]}"


def check_record(data: bytes, record_type: str) -> None:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.check_record")


def record_type_of(data: bytes) -> str:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.record_type_of")


# ---- 共通構造体（JVData_Struct.py RECORD_ID / RACE_ID / MDHM） ------------------------------------


@dataclass(frozen=True)
class RecordHeader:
    record_type: str  # レコード種別ID
    data_kubun: str  # データ区分
    created_date: str  # データ作成年月日 yyyymmdd
    race_id: str  # 開催年4+開催月日4+競馬場2+回次2+日次2+R2= 内部レースID

    @property
    def race_date_iso(self) -> str:
        return f"{self.race_id[0:4]}-{self.race_id[4:6]}-{self.race_id[6:8]}"

    @property
    def place_code(self) -> str:
        return self.race_id[8:10]

    @property
    def kai(self) -> str:
        return self.race_id[10:12]

    @property
    def nichi(self) -> str:
        return self.race_id[12:14]

    @property
    def race_number(self) -> str:
        return self.race_id[14:16]

    @property
    def race_key(self) -> str:
        """JVRTOpen 用 YYYYMMDDJJRR"""
        return self.race_id[:10] + self.race_id[14:16]


def _header(data: bytes, record_type: str) -> RecordHeader:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._header")


@dataclass(frozen=True)
class MasterHeader:
    """レースに紐づかないレコード（マスタ系・調教系）の共通ヘッダ。

    SK / HN / BT / BR / HC / WC はヘッダの後ろが競走識別情報ではなく各レコード固有のキーなので、
    RecordHeader（_header）ではなくこちらを使う。
    """

    record_type: str  # レコード種別ID
    data_kubun: str  # データ区分1:新規・初期値 2:更新 0:該当レコード削除
    created_date: str  # データ作成年月日 yyyymmdd


def _master_header(data: bytes, record_type: str) -> MasterHeader:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._master_header")


def official_timestamp(mdhm: str, race_id: str) -> str | None:
    """発表月日時分（MMDDhhmm）を日本時間の ISO 8601 にする。

    月日時分に年が無いため開催年を使う。発表月が開催月より後（例: 1月開催で12月発表）の場合だけ前年とする。
    初期値（"00000000"・空白）や実在しない日時は None（受信時刻では埋めない）。
    """
    value = mdhm.strip()
    if len(value) != 8 or not value.isdigit() or value == "00000000":
        return None
    year = int(race_id[0:4])
    month, day, hour, minute = int(value[0:2]), int(value[2:4]), int(value[4:6]), int(value[6:8])
    if month > int(race_id[4:6]):
        year -= 1
    try:
        return datetime(year, month, day, hour, minute, tzinfo=JST).isoformat()
    except ValueError:
        return None


# ---- コードの意味（JV-Data仕様書） -------------------------------------------------------------------

RACE_DATA_KUBUN_LABELS: dict[str, str] = {
    "1": "出走馬名表（木曜）",
    "2": "出馬表（金・土曜）",
    "3": "速報成績（3着まで確定）",
    "4": "速報成績（5着まで確定）",
    "5": "速報成績（全馬着順確定）",
    "6": "速報成績（全馬着順+コーナ通過順）",
    "7": "成績（月曜）",
    "A": "地方競馬",
    "B": "海外国際レース",
    "9": "レース中止",
    "0": "該当レコード削除",
}

ODDS_DATA_KUBUN_LABELS: dict[str, str] = {
    "1": "中間",
    "2": "前日売最終",
    "3": "最終",
    "4": "確定",
    "5": "確定（月曜）",
    "9": "レース中止",
    "0": "該当レコード削除",
}

SALE_FLAG_LABELS: dict[str, str] = {"0": "発売なし", "1": "発売前取消", "3": "発売後取消", "7": "発売あり"}

# コード表 2202.性別コード
SEX_LABELS: dict[str, str] = {"1": "牡", "2": "牝", "3": "セ"}


def surface_from_track_code(track_code: str) -> str:
    """コード表 2009.トラックコード → 芝 / ダート / サンド / 障害。未定義は空文字。"""
    if not track_code.isdigit():
        return ""
    code = int(track_code)
    if 10 <= code <= 22:
        return "芝"
    if 23 <= code <= 26 or code == 29:
        return "ダート"
    if code in (27, 28):
        return "サンド"
    if 51 <= code <= 59:
        return "障害"
    return ""


# ---- 2.レース詳細（RA） --------------------------------------------------------------------------------


@dataclass(frozen=True)
class RaceDetail:
    header: RecordHeader
    weekday_code: str
    race_name: str  # 競走名本題
    race_name_sub: str  # 競走名副題
    race_name_short10: str  # 競走名略称10文字
    grade_code: str
    race_type_code: str  # 競走種別コード
    condition_code_youngest: str  # 競走条件コード 最若年条件
    distance_m: int | None
    track_code: str
    course_kubun: str
    start_time: str  # 発走時刻 hhmm
    registered_count: int | None  # 登録頭数
    starters_count: int | None  # 出走頭数
    # 以下は Phase 3A で追加
    race_symbol_code: str = ""  # 競走記号コードコード表2006
    weight_type_code: str = ""  # 重量種別コードコード表2008
    condition_codes: tuple[str, ...] = ()  # 競走条件コード 2歳/3歳/4歳/5歳以上/最若年コード表2007
    finishers_count: int | None = None  # 入線頭数※成績
    weather_code: str = ""  # 天候コードコード表2011 ※当日発表
    turf_condition_code: str = ""  # 芝馬場状態コードコード表2010
    dirt_condition_code: str = ""  # ダート馬場状態コード
    # 以下はラップ関連。いずれも成績で設定される
    lap_times_raw: tuple[str, ...] = ()  # ラップタイム単位0.1秒。平地競走のみ設定
    jump_mile_time_raw: str = ""  # 障害マイルタイム分＋秒。障害競走のみ設定（例 1分57秒2 = "1572"）
    first_3f_raw: str = ""  # 前3ハロンタイム99.9秒。平地競走のみ設定
    first_4f_raw: str = ""  # 前4ハロンタイム
    last_3f_raw: str = ""  # 後3ハロンタイム
    last_4f_raw: str = ""  # 後4ハロンタイム

    @property
    def surface(self) -> str:
        return surface_from_track_code(self.track_code)

    @property
    def lap_times(self) -> tuple[float, ...]:
        """設定されているラップタイム（秒）。空白・000 の枠は欠損として含めない。"""
        return tuple(t for t in (_tenths_or_none(raw) for raw in self.lap_times_raw) if t is not None)

    @property
    def lap_times_text(self) -> str:
        """保存用に、設定されているラップタイムの原値をカンマ区切りにしたもの（1件も無ければ空文字）。"""
        return ",".join(raw.strip() for raw in self.lap_times_raw if _tenths_or_none(raw) is not None)

    @property
    def first_3f_seconds(self) -> float | None:
        return _tenths_or_none(self.first_3f_raw)

    @property
    def first_4f_seconds(self) -> float | None:
        return _tenths_or_none(self.first_4f_raw)

    @property
    def last_3f_seconds(self) -> float | None:
        return _tenths_or_none(self.last_3f_raw)

    @property
    def last_4f_seconds(self) -> float | None:
        return _tenths_or_none(self.last_4f_raw)

    @property
    def data_kubun_label(self) -> str:
        return RACE_DATA_KUBUN_LABELS.get(self.header.data_kubun, "未定義")


def parse_ra(data: bytes) -> RaceDetail:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_ra")


# ---- 3.馬毎レース情報（SE） ----------------------------------------------------------------------------


@dataclass(frozen=True)
class RunnerDetail:
    header: RecordHeader
    frame_number: str  # 枠番
    horse_number: str  # 馬番（出走馬名表の時点では初期値 "00"）
    horse_id: str  # 血統登録番号（10桁）
    horse_name: str
    sex_code: str
    age: int | None
    affiliation_code: str  # 東西所属コード
    trainer_code: str
    trainer_name: str
    carried_weight: float | None  # 負担重量（単位0.1kg → kg）
    blinker: str
    jockey_code: str
    jockey_name: str
    apprentice_code: str
    body_weight_raw: str  # 馬体重 3バイト（000:出走取消 999:計量不能 空白:未発表）
    weight_change_sign: str
    weight_change_raw: str
    abnormal_code: str  # 異常区分コード（コード表2101）
    finish_position_raw: str  # 確定着順
    win_odds_raw: str  # 単勝オッズ（999.9倍で設定）
    popularity_raw: str
    # 以下は Phase 3A で追加
    horse_symbol_code: str = ""  # 馬記号コード
    breed_code: str = ""  # 品種コード
    coat_color_code: str = ""  # 毛色コード
    jockey_code_before: str = ""  # 変更前騎手コード
    arrival_position_raw: str = ""  # 入線順位
    dead_heat_kubun: str = ""  # 同着区分0:同着馬なし 1:同着馬あり
    dead_heat_count: str = ""  # 同着頭数
    run_time_raw: str = ""  # 走破タイム9分99秒9
    margin_code: str = ""  # 着差コード
    corner_positions_raw: tuple[str, ...] = ()  # 1〜4コーナーでの順位
    prize_main_raw: str = ""  # 獲得本賞金単位百円
    last_4f_raw: str = ""  # 後4ハロンタイム
    last_3f_raw: str = ""  # 後3ハロンタイム99.9秒
    time_diff_raw: str = ""  # タイム差
    running_style: str = ""  # 今回レース脚質判定

    @property
    def sex(self) -> str:
        return SEX_LABELS.get(self.sex_code, "")

    @property
    def abnormal_label(self) -> str:
        return code_label(self.abnormal_code)


def parse_se(data: bytes) -> RunnerDetail:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_se")


# ---- 4.払戻（HR） ------------------------------------------------------------------------------------------

# 不成立・特払・返還フラグの並び（JV-Data仕様書 4.払戻 項番12〜38。6番目は予備）
PAYOUT_BET_TYPES: tuple[str, ...] = (
    "win", "place", "bracket_quinella", "quinella", "wide", "reserved", "exacta", "trio", "trifecta",
)

HR_DATA_KUBUN_LABELS: dict[str, str] = {
    "1": "速報成績（払戻金確定）",
    "2": "成績（月曜）",
    "9": "レース中止",
    "0": "該当レコード削除",
}


@dataclass(frozen=True)
class WinPayout:
    horse_number: str  # 単勝的中馬番（00: 発売なし・特払・不成立）
    payout_raw: str
    payout_yen: int | None  # 払戻金（特払・不成立の金額も入る）
    popularity_raw: str
    popularity: int | None


@dataclass(frozen=True)
class PayoutRecord:
    header: RecordHeader
    registered_count: int | None
    starters_count: int | None
    not_established_flags: dict[str, str]  # 不成立フラグ（0:なし 1:あり）
    special_payment_flags: dict[str, str]  # 特払フラグ
    refund_flags: dict[str, str]  # 返還フラグ
    refund_horse_flags_raw: str  # 返還馬番情報（馬番01〜28、"1"=発売後取消で返還対象）
    refund_frame_flags_raw: str  # 返還枠番情報（枠番1〜8）
    refund_same_frame_flags_raw: str  # 返還同枠情報（枠番1〜8）
    win_payouts: tuple[WinPayout, ...]  # 馬番が空白の枠は含めない（3同着まで）

    @property
    def refund_horse_numbers(self) -> tuple[str, ...]:
        return tuple(f"{i + 1:02d}" for i, flag in enumerate(self.refund_horse_flags_raw) if flag == "1")

    @property
    def data_kubun_label(self) -> str:
        return HR_DATA_KUBUN_LABELS.get(self.header.data_kubun, "未定義")


def _flags(data: bytes, start: int, name: str) -> dict[str, str]:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._flags")


def parse_hr(data: bytes) -> PayoutRecord:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_hr")


# ---- 7.オッズ1（単複枠）（O1） --------------------------------------------------------------------------

# 単勝オッズ部の特殊値（JV-Data仕様書 7.オッズ1 項番17b）
WIN_ODDS_SPECIAL: dict[str, str] = {
    "9999": "over_limit",  # 999.9倍以上
    "0000": "no_votes",  # 無投票
    "----": "cancelled_before_sale",  # 発売前取消
    "****": "cancelled_after_sale",  # 発売後取消
}

ODDS_STATUS_LABELS: dict[str, str] = {
    "ok": "",
    "over_limit": "999.9倍以上",
    "no_votes": "無投票",
    "cancelled_before_sale": "発売前取消",
    "cancelled_after_sale": "発売後取消",
    "unknown": "仕様外の値",
}

CANCELLED_ODDS_STATUSES = frozenset({"cancelled_before_sale", "cancelled_after_sale"})


@dataclass(frozen=True)
class WinOdds:
    horse_number: str
    odds: float | None  # 数値として使えるオッズ（倍）。特殊値は None
    odds_raw: str
    popularity: int | None
    popularity_raw: str
    status: str  # ok / over_limit / no_votes / cancelled_before_sale / cancelled_after_sale / unknown

    @property
    def status_label(self) -> str:
        return ODDS_STATUS_LABELS.get(self.status, self.status)


@dataclass(frozen=True)
class OddsWinPlaceBracket:
    header: RecordHeader
    announced_raw: str  # 発表月日時分 MMDDhhmm
    announced_at: str | None  # 日本時間 ISO 8601。初期値なら None
    registered_count: int | None
    starters_count: int | None
    win_sale_flag: str  # 発売フラグ 単勝
    place_sale_flag: str
    bracket_sale_flag: str
    win_odds: tuple[WinOdds, ...]  # 登録なし（空白）の枠は含めない
    win_total_votes_raw: str  # 単勝票数合計（単位百円）

    @property
    def data_kubun_label(self) -> str:
        return ODDS_DATA_KUBUN_LABELS.get(self.header.data_kubun, "未定義")

    @property
    def win_sale_label(self) -> str:
        return SALE_FLAG_LABELS.get(self.win_sale_flag, "未定義")


def _parse_win_odds_entry(data: bytes, offset: int) -> WinOdds | None:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._parse_win_odds_entry")


def parse_o1(data: bytes) -> OddsWinPlaceBracket:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_o1")


# ---- 30.重勝式(WIN5)（WF） -------------------------------------------------------------------------------

# WF のデータ区分（JV-Data仕様書 30.重勝式(WIN5) 項番2）
WF_DATA_KUBUN_LABELS: dict[str, str] = {
    "1": "重勝式詳細発表時",
    "2": "重勝式対象1レース目確定時",
    "3": "重勝式払戻発表時",
    "7": "成績（月曜）",
    "9": "重勝式中止時",
    "0": "該当レコード削除",
}

# 繰返回数（仕様書 30. 項番7・10・16 / JVData_Struct.py JV_WF_INFO.SetDataB）
WIN5_LEGS = 5
WIN5_PAYOUT_ENTRIES = 243


@dataclass(frozen=True)
class Win5TargetRace:
    """<重勝式対象レース情報>の1件。"""

    leg: int  # 何レース目か（1〜5）
    kaisai_date: str  # WF レコードの開催年月日8桁（race_id の前半）
    place_code: str
    kai: str  # 開催回[第N回]
    nichi: str  # 開催日目[N日目]
    race_number: str

    @property
    def race_id(self) -> str:
        """内部レースID（16桁）。ids.build_race_id と同じ並び（開催年月日8+場所2+回次2+日次2+R2）。"""
        return f"{self.kaisai_date}{self.place_code}{self.kai}{self.nichi}{self.race_number}"

    @property
    def race_key(self) -> str:
        """JVRTOpen 用 YYYYMMDDJJRR"""
        return f"{self.kaisai_date}{self.place_code}{self.race_number}"

    @property
    def place_name(self) -> str:
        return JRA_PLACE_CODES.get(self.place_code, self.place_code)


@dataclass(frozen=True)
class Win5Payout:
    """<重勝式払戻情報>の1件。"""

    combination: str  # 組番（5レース分の馬番。的中無でも設定される）
    payout_raw: str  # 重勝式払戻金 9バイト（的中無は 000000000）
    payout_yen: int | None
    hit_votes_raw: str  # 的中票数 10バイト（的中無は 0000000000）
    hit_votes: int | None


@dataclass(frozen=True)
class Win5Record:
    """30.重勝式(WIN5) の WF レコード。競走識別情報が無く、キーは開催年月日だけ。"""

    record_type: str
    data_kubun: str
    created_date: str  # データ作成年月日 yyyymmdd
    kaisai_date: str  # 開催年4+ 開催月日4= キー
    targets: tuple[Win5TargetRace, ...]  # 未設定（空白）の枠は含めない
    sold_votes_raw: str  # 重勝式発売票数
    valid_votes_raw: tuple[str, ...]  # <有効票数情報>。対象レースと同じ並び
    refund_flag: str
    not_established_flag: str
    no_hit_flag: str
    carryover_initial_raw: str  # キャリーオーバー金額初期
    carryover_balance_raw: str  # キャリーオーバー金額残高
    payouts: tuple[Win5Payout, ...]  # 組番が空白の枠は含めない

    @property
    def win5_id(self) -> str:
        """jv_win5_events.win5_id（開催年月日8桁）。"""
        return self.kaisai_date

    @property
    def race_date_iso(self) -> str:
        return f"{self.kaisai_date[0:4]}-{self.kaisai_date[4:6]}-{self.kaisai_date[6:8]}"

    @property
    def carryover_initial_yen(self) -> int | None:
        return _int_or_none(self.carryover_initial_raw)

    @property
    def carryover_balance_yen(self) -> int | None:
        return _int_or_none(self.carryover_balance_raw)

    @property
    def data_kubun_label(self) -> str:
        return WF_DATA_KUBUN_LABELS.get(self.data_kubun, "未定義")


def _wf_header(data: bytes) -> tuple[str, str, str]:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._wf_header")


def _parse_win5_target(data: bytes, leg: int, kaisai_date: str) -> Win5TargetRace | None:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._parse_win5_target")


def _parse_win5_payout(data: bytes, index: int) -> Win5Payout | None:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._parse_win5_payout")


def parse_wf(data: bytes) -> Win5Record:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_wf")


# ---- 101.馬体重（WH） ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class HorseWeight:
    horse_number: str
    horse_name: str
    weight_raw: str
    weight_kg: int | None  # 002〜998 のときだけ
    change_sign: str
    change_raw: str
    change_kg: int | None  # 符号付き。001〜998 のときだけ（000:前差なし は 0）
    status: str  # ok / not_measured（999:計量不能）/ cancelled（000:出走取消）/ not_set

    @property
    def status_label(self) -> str:
        return {"ok": "", "not_measured": "計量不能", "cancelled": "出走取消", "not_set": "未発表"}.get(self.status, "")


@dataclass(frozen=True)
class HorseWeightRecord:
    header: RecordHeader
    announced_raw: str
    announced_at: str | None
    weights: tuple[HorseWeight, ...]


def _parse_weight_entry(data: bytes, offset: int) -> HorseWeight | None:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._parse_weight_entry")


def parse_wh(data: bytes) -> HorseWeightRecord:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_wh")


# ---- 19.産駒マスタ（SK） -------------------------------------------------------------------------------

# 3代血統（SK 項番13）の並び。jv_horse_pedigree の列名と1:1で対応させる
# （JV-Data仕様書 19.産駒マスタ 項番13: 父・母・父父・父母・母父・母母・父父父・父父母・父母父・父母母・
#   母父父・母父母・母母父・母母母）。
PEDIGREE_ANCESTOR_COLUMNS: tuple[str, ...] = (
    "sire_id", "dam_id",
    "sire_sire_id", "sire_dam_id", "dam_sire_id", "dam_dam_id",
    "sire_sire_sire_id", "sire_sire_dam_id", "sire_dam_sire_id", "sire_dam_dam_id",
    "dam_sire_sire_id", "dam_sire_dam_id", "dam_dam_sire_id", "dam_dam_dam_id",
)
PEDIGREE_ANCESTOR_COUNT = len(PEDIGREE_ANCESTOR_COLUMNS)


@dataclass(frozen=True)
class HorsePedigree:
    """19.産駒マスタ（SK）。馬の一生で変わらない項目だけを持つ（競走馬マスタ UM は可変なので使わない）。"""

    header: MasterHeader
    horse_id: str  # 血統登録番号= キー。jv_runners.horse_id と同じ体系
    birth_date_raw: str  # 生年月日 yyyymmdd
    sex_code: str  # 性別コード
    breed_code: str  # 品種コード
    coat_color_code: str  # 毛色コード
    import_kubun: str  # 産駒持込区分
    import_year_raw: str  # 輸入年
    breeder_code_raw: str  # 生産者コード
    birthplace_name: str  # 産地名
    ancestors_raw: tuple[str, ...]  # 3代血統 繁殖登録番号

    @property
    def birth_date(self) -> str | None:
        return _iso_date_or_none(self.birth_date_raw)

    @property
    def import_year(self) -> str | None:
        return _code_or_none(self.import_year_raw)

    @property
    def breeder_code(self) -> str | None:
        return _code_or_none(self.breeder_code_raw)

    @property
    def ancestors(self) -> dict[str, str | None]:
        """列名 → 繁殖登録番号（未設定は None）。"""
        # 実データが仕様より短い場合は、入っている分だけ返す（残りは列に入れない＝NULL のまま）
        return {
            column: _code_or_none(raw)
            for column, raw in zip(PEDIGREE_ANCESTOR_COLUMNS, self.ancestors_raw, strict=False)
        }

    @property
    def sire_id(self) -> str | None:
        return _code_or_none(self.ancestors_raw[0]) if self.ancestors_raw else None

    @property
    def dam_sire_id(self) -> str | None:
        """母父（broodmare sire）。3代血統の5番目。"""
        return _code_or_none(self.ancestors_raw[4]) if len(self.ancestors_raw) > 4 else None


def parse_sk(data: bytes) -> HorsePedigree:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_sk")


# ---- 18.繁殖馬マスタ（HN） -----------------------------------------------------------------------------


@dataclass(frozen=True)
class BreedingHorse:
    """18.繁殖馬マスタ（HN）。父馬・母馬の繁殖登録番号をたどれば4代以上へ遡れる。

    仕様書の特記事項どおり、同一馬に複数の繁殖登録番号が付くことがある。名寄せは特徴量側で行う
    （血統登録番号 horse_id か馬名欧字 name_en を使う。外国繁殖馬は horse_id が初期値）。
    """

    header: MasterHeader
    breeding_id: str  # 繁殖登録番号= キー
    horse_id_raw: str  # 血統登録番号。外国繁殖馬などは初期値
    delete_kubun: str  # 繁殖馬削除区分
    name: str  # 馬名
    name_kana: str  # 馬名半角カナ
    name_en: str  # 馬名欧字
    birth_year_raw: str  # 生年
    sex_code: str  # 性別コード
    breed_code: str  # 品種コード
    coat_color_code: str  # 毛色コード
    import_kubun: str  # 繁殖馬持込区分
    import_year_raw: str  # 輸入年
    birthplace_name: str  # 産地名
    sire_breeding_id_raw: str  # 父馬繁殖登録番号
    dam_breeding_id_raw: str  # 母馬繁殖登録番号

    @property
    def horse_id(self) -> str | None:
        return _code_or_none(self.horse_id_raw)

    @property
    def birth_year(self) -> str | None:
        return _code_or_none(self.birth_year_raw)

    @property
    def import_year(self) -> str | None:
        return _code_or_none(self.import_year_raw)

    @property
    def sire_breeding_id(self) -> str | None:
        return _code_or_none(self.sire_breeding_id_raw)

    @property
    def dam_breeding_id(self) -> str | None:
        return _code_or_none(self.dam_breeding_id_raw)


def parse_hn(data: bytes) -> BreedingHorse:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_hn")


# ---- 26.系統情報（BT） ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bloodline:
    """26.系統情報（BT）。系統IDは2桁ごとに親系統をたどれる（先頭から切れば粗い系統になる）。

    系統説明（項番7）は読まない（モデルに使わず、レコードの大半を占めるため）。
    """

    header: MasterHeader
    breeding_id: str  # 繁殖登録番号= キー
    lineage_id: str  # 系統ID
    lineage_name: str  # 系統名


def parse_bt(data: bytes) -> Bloodline:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_bt")


# ---- 16.生産者マスタ（BR） -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Breeder:
    """16.生産者マスタ（BR）。コードと名前の辞書としてだけ使う。

    本年・累計成績情報（項番10）は書き換わる値なので読まない（保存しなければ誤って説明変数にできない）。
    """

    header: MasterHeader
    breeder_code: str  # 生産者コード= キー
    name: str  # 生産者名(法人格有)
    name_no_corp: str  # 生産者名(法人格無)
    name_kana: str  # 生産者名半角カナ(法人格無)
    name_en: str  # 生産者名欧字(法人格無)
    address_pref_name: str  # 生産者住所自治省名


def parse_br(data: bytes) -> Breeder:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_br")


# ---- 22.坂路調教（HC）/ 32.ウッドチップ調教（WC） -------------------------------------------------------

# トレセン区分（HC/WC 項番4）
TRAINING_CENTER_LABELS: dict[str, str] = {"0": "美浦", "1": "栗東"}
MIHO_CENTER_CODE = "0"
# 美浦の坂路は2004年11月29日以前が600m計測、11月30日以降が800m計測（仕様書 共有情報 22.坂路調教）。
# それ以前の「4ハロンタイム合計(800M〜0M)」は800m区間の時計ではないので、4F同士を比べてはいけない。
MIHO_SHORT_COURSE_LAST_DATE = "20041129"
# ウッドチップの計測距離（仕様書 共有情報 32.）。栗東は1800mなので10ハロン(2000M〜0M)は設定されない
WOOD_MEASURE_LENGTH_M: dict[str, int] = {"0": 2000, "1": 1800}
# ウッドチップのコース（項番8）・馬場周り（項番9）
WOOD_COURSE_LABELS: dict[str, str] = {"0": "A", "1": "B", "2": "C", "3": "D", "4": "E"}
WOOD_AROUND_LABELS: dict[str, str] = {"0": "右", "1": "左"}
# ウッドチップのハロン合計（項番11〜27）の並び。先頭が10ハロン(2000M〜0M)、末尾が2ハロン(400M〜0M)
WOOD_TOTAL_FURLONGS: tuple[int, ...] = (10, 9, 8, 7, 6, 5, 4, 3, 2)


def _training_tenths(raw: str, *, over_limit_is_missing: bool = False) -> float | None:
    """調教の時計（0.1秒単位）を秒にする。

    測定不良のとき `0000`（4バイト項目）・`000`（3バイト項目）が入る（仕様書 22./32. の項目説明）ので、
    既存の _tenths_or_none と同じく 0 と空白は欠損にする。
    ウッドチップ（WC）はこれに加えて 999.9秒以上・99.9秒以上のとき `9999`・`999` が入るため、
    over_limit_is_missing=True で上限超過も欠損にする（時計として使える値ではない）。
    """
    value = raw.strip()
    if over_limit_is_missing and value and set(value) == {"9"}:
        return None
    return _tenths_or_none(value)


def _training_keys(data: bytes, record_type: str) -> tuple[str, str, str, str]:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata._training_keys")


@dataclass(frozen=True)
class HanroTraining:
    """22.坂路調教（HC）。レコード長60。キーは トレセン区分・調教年月日・調教時刻・血統登録番号。"""

    header: MasterHeader
    center_code: str  # トレセン区分0:美浦 1:栗東
    training_date: str  # 調教年月日 yyyymmdd
    training_time: str  # 調教時刻 hhmm
    horse_id: str  # 血統登録番号
    total_4f_raw: str  # 4ハロンタイム合計(800M〜0M)
    lap_4f_to_3f_raw: str  # ラップタイム(800M〜600M)
    total_3f_raw: str  # 3ハロンタイム合計(600M〜0M)
    lap_3f_to_2f_raw: str  # ラップタイム(600M〜400M)
    total_2f_raw: str  # 2ハロンタイム合計(400M〜0M)
    lap_2f_to_1f_raw: str  # ラップタイム(400M〜200M)
    total_1f_raw: str  # ラップタイム(200M〜0M)

    @property
    def training_date_iso(self) -> str:
        return f"{self.training_date[0:4]}-{self.training_date[4:6]}-{self.training_date[6:8]}"

    @property
    def center_name(self) -> str:
        return TRAINING_CENTER_LABELS.get(self.center_code, "")

    @property
    def short_course(self) -> bool:
        """美浦の600m計測期間（2004年11月29日以前）か。4ハロンの時計を他と比べてはいけない行の目印。"""
        return self.center_code == MIHO_CENTER_CODE and self.training_date <= MIHO_SHORT_COURSE_LAST_DATE

    @property
    def total_4f_seconds(self) -> float | None:
        return _training_tenths(self.total_4f_raw)

    @property
    def lap_4f_to_3f_seconds(self) -> float | None:
        return _training_tenths(self.lap_4f_to_3f_raw)

    @property
    def total_3f_seconds(self) -> float | None:
        return _training_tenths(self.total_3f_raw)

    @property
    def lap_3f_to_2f_seconds(self) -> float | None:
        return _training_tenths(self.lap_3f_to_2f_raw)

    @property
    def total_2f_seconds(self) -> float | None:
        return _training_tenths(self.total_2f_raw)

    @property
    def lap_2f_to_1f_seconds(self) -> float | None:
        return _training_tenths(self.lap_2f_to_1f_raw)

    @property
    def total_1f_seconds(self) -> float | None:
        return _training_tenths(self.total_1f_raw)


def parse_hc(data: bytes) -> HanroTraining:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_hc")


@dataclass(frozen=True)
class WoodTraining:
    """32.ウッドチップ調教（WC）。レコード長105。キーは HC と同じ4項目。

    美浦は2000m、栗東は1800m計測なので、栗東では10ハロン(2000M〜0M)が設定されない。
    測定不良（0000/000）に加えて上限超過（9999/999）も欠損として扱う（仕様書 32. の項目説明）。
    """

    header: MasterHeader
    center_code: str  # トレセン区分
    training_date: str  # 調教年月日
    training_time: str  # 調教時刻
    horse_id: str  # 血統登録番号
    course_code: str  # コース0:A 1:B 2:C 3:D 4:E
    around_code: str  # 馬場周り0:右 1:左
    totals_raw: tuple[str, ...]  # ハロン合計。WOOD_TOTAL_FURLONGS の順
    laps_raw: tuple[str, ...]  # ラップ+ ラップ(200M〜0M)

    @property
    def training_date_iso(self) -> str:
        return f"{self.training_date[0:4]}-{self.training_date[4:6]}-{self.training_date[6:8]}"

    @property
    def center_name(self) -> str:
        return TRAINING_CENTER_LABELS.get(self.center_code, "")

    @property
    def measure_length_m(self) -> int | None:
        return WOOD_MEASURE_LENGTH_M.get(self.center_code)

    @property
    def course(self) -> str:
        return WOOD_COURSE_LABELS.get(self.course_code, "")

    @property
    def direction(self) -> str:
        return WOOD_AROUND_LABELS.get(self.around_code, "")

    def total_seconds(self, furlongs: int) -> float | None:
        """指定ハロンの合計タイム（秒）。設定が無い・測定不良・上限超過は None。"""
        return _training_tenths(
            self.totals_raw[WOOD_TOTAL_FURLONGS.index(furlongs)], over_limit_is_missing=True
        )

    @property
    def total_4f_seconds(self) -> float | None:
        return self.total_seconds(4)

    @property
    def total_3f_seconds(self) -> float | None:
        return self.total_seconds(3)

    @property
    def total_2f_seconds(self) -> float | None:
        return self.total_seconds(2)

    @property
    def total_1f_seconds(self) -> float | None:
        """ラップ(200M〜0M)。坂路と同じく、最後の1ハロンはラップがそのまま合計になる。"""
        return _training_tenths(self.laps_raw[-1], over_limit_is_missing=True)


def parse_wc(data: bytes) -> WoodTraining:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("jvdata.parse_wc")


def place_name(place_code: str) -> str:
    return JRA_PLACE_CODES.get(place_code, place_code)
