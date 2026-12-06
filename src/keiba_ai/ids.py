"""レースIDなど識別子の生成・分解。すべて文字列で扱い、先頭ゼロを保持する。"""

from __future__ import annotations

from dataclasses import dataclass

from keiba_ai.errors import SourceFormatError

# JRA-VANのデータ提供開始（1986年）より前の下2桁は存在しないため、86〜99を1900年代とみなす。
_TWO_DIGIT_YEAR_PIVOT = 86

# JRA-VAN競馬場コード（中央10場）。場所名との照合に使い、不一致は警告にとどめる。
JRA_PLACE_CODES: dict[str, str] = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}


def expand_two_digit_year(yy: str) -> int:
    """TARGETの年（下2桁）を西暦4桁にする。例: "17" -> 2017"""
    if len(yy) != 2 or not yy.isdigit():
        raise SourceFormatError(
            f"年の値「{yy}」を西暦下2桁として読めません。",
            "TARGETの出力設定で年が2桁の数字になっているか確認してください。",
        )
    value = int(yy)
    return 1900 + value if value >= _TWO_DIGIT_YEAR_PIVOT else 2000 + value


def build_race_id(
    year: int, month: int, day: int, place_code: str, kai: int, nichi: int, race_number: int
) -> str:
    """内部レースID（16桁）: YYYYMMDD + 場所2 + 回次2 + 日次2 + R2。

    JV-Dataのレースキーと同じ並び（年・月日・場所・回次・日次・レース番号）を想定している。
    Phase 2で公式仕様書と照合し、違いがあればこの関数だけを直す。
    """
    if len(place_code) != 2 or not place_code.isdigit():
        raise SourceFormatError(f"場所コード「{place_code}」が2桁の数字ではありません。")
    for label, value, upper in (
        ("月", month, 12),
        ("日", day, 31),
        ("回次", kai, 99),
        ("日次", nichi, 99),
        ("レース番号", race_number, 99),
    ):
        if not 1 <= value <= upper:
            raise SourceFormatError(f"{label}の値「{value}」が範囲外です。")
    return f"{year:04d}{month:02d}{day:02d}{place_code}{kai:02d}{nichi:02d}{race_number:02d}"


@dataclass(frozen=True)
class TargetRowId:
    """TARGETのレースID（10桁）: 場所2 + 年2 + 回次1 + 日次1 + R2 + 馬番2"""

    raw: str
    place_code: str
    year_yy: str
    kai: str
    nichi: str
    race_number: str
    horse_number: str

    @property
    def race_key(self) -> str:
        """馬番を除いた8桁。同じレースの馬で共通になる。"""
        return self.raw[:8]


def parse_target_row_id(raw: str) -> TargetRowId:
    value = raw.strip()
    if len(value) != 10 or not value.isdigit():
        raise SourceFormatError(
            f"レースID「{raw}」が10桁の数字ではありません。",
            "Excel等で開いて保存すると先頭の0が消えることがあります。TARGETから出力し直してください。",
        )
    return TargetRowId(
        raw=value,
        place_code=value[0:2],
        year_yy=value[2:4],
        kai=value[4],
        nichi=value[5],
        race_number=value[6:8],
        horse_number=value[8:10],
    )
