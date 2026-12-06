"""TARGET frontier JV の成績CSVを読み込み、内部形式へ変換する。

元のCSVは読み取るだけで変更しない。
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from keiba_ai.errors import SourceFormatError
from keiba_ai.ids import JRA_PLACE_CODES, build_race_id, expand_two_digit_year, parse_target_row_id
from keiba_ai.records import RaceRecord, ResultRecord, RunnerRecord, SourceBatch
from keiba_ai.target_columns import COL, EXPECTED_COLUMN_COUNT, EXPECTED_HEADER

SOURCE_TYPE = "target_csv"
ENCODING = "cp932"
_MAX_PROBLEMS_SHOWN = 10


class TargetCsvProvider:
    """TARGETの成績CSV（52列・CP932）を読む取得元。"""

    source_type = SOURCE_TYPE

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> SourceBatch:
        header, rows = read_csv_rows(self.path)
        return parse_target_rows(header, rows, source_name=str(self.path), source_sha256=file_sha256(self.path))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv_rows(path: Path) -> tuple[tuple[str, ...], list[tuple[int, list[str]]]]:
    """見出し行と、(行番号, 値のリスト) の一覧を返す。値はすべて文字列のまま。"""
    if not path.is_file():
        raise SourceFormatError(
            f"CSVファイルが見つかりません: {path}",
            "プロジェクトのフォルダ（keiba-ai）で実行しているか、ファイル名が正しいか確認してください。",
        )
    try:
        with path.open("r", encoding=ENCODING, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                raise SourceFormatError(f"CSVが空です: {path}")
            rows = [(reader.line_num, row) for row in reader if row]
    except UnicodeDecodeError as exc:
        raise SourceFormatError(
            f"CSVを文字コードCP932（Shift_JIS）として読めませんでした（{exc.start}バイト目付近）。",
            "TARGETから出力したCSVをそのまま指定してください。Excelで保存し直すと文字コードが変わることがあります。",
        ) from exc
    return tuple(header), rows


def _check_header(header: tuple[str, ...]) -> None:
    if len(header) != EXPECTED_COLUMN_COUNT:
        raise SourceFormatError(
            f"列数が{len(header)}列でした。成績CSVは{EXPECTED_COLUMN_COUNT}列を想定しています。",
            "TARGETの出力形式（出力項目の設定）が前回と同じか確認してください。",
        )
    mismatches = [
        f"{i + 1}列目: 想定「{expected}」 実際「{actual}」"
        for i, (expected, actual) in enumerate(zip(EXPECTED_HEADER, header))
        if expected != actual
    ]
    if mismatches:
        raise SourceFormatError(
            "見出し行が想定している列の並びと違います。\n  " + "\n  ".join(mismatches[:_MAX_PROBLEMS_SHOWN]),
            "列の並びが変わると別の値を読み込んでしまうため、取込を中止しました。"
            "出力設定を元に戻すか、src/keiba_ai/target_columns.py の対応表を更新してください。",
        )


def _to_int(value: str) -> int | None:
    text = value.strip()
    return int(text) if text.isdigit() else None


def _to_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except ValueError:
        return None


def parse_target_rows(
    header: tuple[str, ...],
    rows: list[tuple[int, list[str]]],
    source_name: str,
    source_sha256: str,
) -> SourceBatch:
    _check_header(header)
    batch = SourceBatch(source_type=SOURCE_TYPE, source_name=source_name, source_sha256=source_sha256, header=header)
    problems: list[str] = []
    races: dict[str, RaceRecord] = {}
    race_lines: dict[str, int] = {}
    race_ids_by_key: dict[str, set[str]] = defaultdict(set)
    seen_numbers: dict[tuple[str, str], list[int]] = defaultdict(list)
    seen_horses: dict[tuple[str, str], list[int]] = defaultdict(list)

    for line, values in rows:
        if len(values) != EXPECTED_COLUMN_COUNT:
            problems.append(f"{line}行目: 列数が{len(values)}列です（想定{EXPECTED_COLUMN_COUNT}列）")
            continue

        def v(name: str) -> str:
            return values[COL[name]]

        try:
            row_id = parse_target_row_id(v("target_row_id"))
            year = expand_two_digit_year(v("year_yy").strip())
        except SourceFormatError as exc:
            problems.append(f"{line}行目: {exc.message}")
            continue

        month, day = _to_int(v("month")), _to_int(v("day"))
        kai, nichi, race_no = _to_int(v("kai")), _to_int(v("nichi")), _to_int(v("race_number"))
        horse_no = _to_int(v("horse_number"))
        if None in (month, day, kai, nichi, race_no, horse_no):
            problems.append(f"{line}行目: 月・日・回次・日次・レース番号・馬番のいずれかが数字ではありません")
            continue
        assert month is not None and day is not None and kai is not None
        assert nichi is not None and race_no is not None and horse_no is not None

        # レースID（10桁）と個別の列が同じレース・馬を指しているか
        expected_parts = {
            "年": (row_id.year_yy, v("year_yy").strip()),
            "回次": (int(row_id.kai), kai),
            "日次": (int(row_id.nichi), nichi),
            "レース番号": (int(row_id.race_number), race_no),
            "馬番": (int(row_id.horse_number), horse_no),
        }
        diffs = [label for label, (a, b) in expected_parts.items() if a != b]
        if diffs:
            problems.append(f"{line}行目: レースID「{row_id.raw}」と列の値が一致しません（{'、'.join(diffs)}）")
            continue

        horse_id = v("horse_id").strip()
        if not horse_id.isdigit():
            problems.append(f"{line}行目: 血統登録番号「{v('horse_id')}」が数字ではありません")
            continue

        try:
            race_id = build_race_id(year, month, day, row_id.place_code, kai, nichi, race_no)
        except SourceFormatError as exc:
            problems.append(f"{line}行目: {exc.message}")
            continue

        place_name = v("place_name").strip()
        known = JRA_PLACE_CODES.get(row_id.place_code)
        if known is not None and known != place_name:
            batch.warnings.append(
                f"{line}行目: 場所コード{row_id.place_code}（{known}）と場所名「{place_name}」が一致しません"
            )

        horse_number = f"{horse_no:02d}"
        race = RaceRecord(
            race_id=race_id,
            race_date=f"{year:04d}-{month:02d}-{day:02d}",
            place_code=row_id.place_code,
            place_name=place_name,
            kai=str(kai),
            nichi=str(nichi),
            race_number=f"{race_no:02d}",
            race_name=v("race_name").strip(),
            class_code=v("class_code").strip(),
            surface=v("surface").strip(),
            course_code=v("course_code").strip(),
            distance_m=_to_int(v("distance_m")),
            track_condition=v("track_condition").strip(),
            field_size=_to_int(v("field_size")),
            source_race_key=row_id.race_key,
        )
        if race_id in races:
            if races[race_id] != race:
                problems.append(
                    f"{line}行目: 同じレース（{race_id}）なのに、{race_lines[race_id]}行目とレース情報"
                    "（レース名・距離・頭数など）が異なります"
                )
                continue
        else:
            races[race_id] = race
            race_lines[race_id] = line
        race_ids_by_key[row_id.race_key].add(race_id)

        seen_numbers[(race_id, horse_number)].append(line)
        seen_horses[(race_id, horse_id)].append(line)

        odds_raw = v("win_odds_final")
        odds_value = _to_float(odds_raw)
        batch.runners.append(
            RunnerRecord(
                race_id=race_id,
                horse_number=horse_number,
                horse_id=horse_id,
                horse_name=v("horse_name").strip(),
                sex=v("sex").strip(),
                age=_to_int(v("age")),
                carried_weight=_to_float(v("carried_weight")),
                jockey_id=v("jockey_id").strip(),
                jockey_name=v("jockey_name").strip(),
                trainer_id=v("trainer_id").strip(),
                trainer_name=v("trainer_name").strip(),
                affiliation=v("affiliation").strip(),
                body_weight_raw=v("body_weight"),
                source_row_id=row_id.raw,
                source_line_number=line,
                raw_values=tuple(values),
            )
        )
        batch.results.append(
            ResultRecord(
                race_id=race_id,
                horse_number=horse_number,
                finish_position=_to_int(v("finish_position")),
                finish_position_raw=v("finish_position"),
                arrival_position_raw=v("arrival_position"),
                abnormal_code_raw=v("abnormal_code"),
                margin_time_raw=v("margin_time"),
                popularity_raw=v("popularity"),
                run_time_raw=v("run_time"),
                run_clock_raw=v("run_clock"),
                corner_1_raw=v("corner_1"),
                corner_2_raw=v("corner_2"),
                corner_3_raw=v("corner_3"),
                corner_4_raw=v("corner_4"),
                last_3f_raw=v("last_3f"),
                prize_raw=v("prize"),
                win_odds_final_raw=odds_raw,
                win_odds_final=odds_value if odds_value is not None and odds_value > 0 else None,
                pci_raw=v("pci"),
            )
        )

    for (race_id, horse_number), lines in seen_numbers.items():
        if len(lines) > 1:
            problems.append(f"レース{race_id} 馬番{horse_number} が重複しています（{', '.join(map(str, lines))}行目）")
    for (race_id, horse_id), lines in seen_horses.items():
        if len(lines) > 1:
            problems.append(f"レース{race_id} 血統登録番号{horse_id} が重複しています（{', '.join(map(str, lines))}行目）")
    for key, ids in race_ids_by_key.items():
        if len(ids) > 1:
            problems.append(f"TARGETのレースキー{key}が複数の日付に現れます: {', '.join(sorted(ids))}")

    if problems:
        shown = "\n  ".join(problems[:_MAX_PROBLEMS_SHOWN])
        more = f"\n  ……ほか{len(problems) - _MAX_PROBLEMS_SHOWN}件" if len(problems) > _MAX_PROBLEMS_SHOWN else ""
        raise SourceFormatError(
            f"CSVに取り込めない行が{len(problems)}件あります。データベースには何も保存していません。\n  {shown}{more}",
            "該当行をTARGETで確認し、出力し直してください。元のCSVは変更していません。",
        )

    batch.races = list(races.values())
    return batch
