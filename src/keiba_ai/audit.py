"""取込データの検査。CSV取込時（保存前）と audit コマンド（保存後）で同じ検査を使う。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from keiba_ai.eligibility import ABNORMAL_CODE_LABELS, code_label
from keiba_ai.records import SourceBatch

AUDIT_COLUMNS = (
    "race_id", "race_date", "horse_number", "field_size",
    "finish_position_raw", "abnormal_code_raw", "win_odds_final_raw",
)
_MAX_LISTED = 20


@dataclass
class AuditReport:
    row_count: int
    race_count: int
    date_min: str | None
    date_max: str | None
    date_count: int
    duplicate_keys: list[tuple[str, str, int]] = field(default_factory=list)
    field_size_mismatches: list[tuple[str, str, int]] = field(default_factory=list)
    finish_distribution: Counter[str] = field(default_factory=Counter)
    abnormal_distribution: Counter[str] = field(default_factory=Counter)
    odds_missing: list[tuple[str, str]] = field(default_factory=list)
    odds_unparsable: list[tuple[str, str, str]] = field(default_factory=list)
    odds_zero: list[tuple[str, str]] = field(default_factory=list)
    odds_negative: list[tuple[str, str, str]] = field(default_factory=list)
    odds_negative_by_abnormal: Counter[str] = field(default_factory=Counter)

    @property
    def has_problems(self) -> bool:
        return bool(
            self.duplicate_keys or self.field_size_mismatches or self.odds_missing
            or self.odds_unparsable or self.odds_zero or self.odds_negative
        )


def frame_from_batch(batch: SourceBatch) -> pd.DataFrame:
    races = {r.race_id: r for r in batch.races}
    results = {(r.race_id, r.horse_number): r for r in batch.results}
    rows = []
    for runner in batch.runners:
        race = races[runner.race_id]
        result = results[(runner.race_id, runner.horse_number)]
        rows.append({
            "race_id": runner.race_id,
            "race_date": race.race_date,
            "horse_number": runner.horse_number,
            "field_size": race.field_size,
            "finish_position_raw": result.finish_position_raw,
            "abnormal_code_raw": result.abnormal_code_raw,
            "win_odds_final_raw": result.win_odds_final_raw,
        })
    return pd.DataFrame(rows, columns=list(AUDIT_COLUMNS))


def run_audit(frame: pd.DataFrame) -> AuditReport:
    df = frame.loc[:, list(AUDIT_COLUMNS)]
    dates = sorted(df["race_date"].dropna().unique())
    report = AuditReport(
        row_count=len(df),
        race_count=int(df["race_id"].nunique()),
        date_min=dates[0] if dates else None,
        date_max=dates[-1] if dates else None,
        date_count=len(dates),
    )

    key_counts = df.groupby(["race_id", "horse_number"]).size()
    report.duplicate_keys = [(r, h, int(n)) for (r, h), n in key_counts[key_counts > 1].items()]

    for race_id, group in df.groupby("race_id", sort=True):
        sizes = sorted({"" if pd.isna(s) else str(int(s)) for s in group["field_size"]})
        if sizes != [str(len(group))]:
            report.field_size_mismatches.append((str(race_id), "/".join(sizes) or "(空欄)", len(group)))

    report.finish_distribution = Counter(str(v).strip() for v in df["finish_position_raw"])
    report.abnormal_distribution = Counter(str(v).strip() for v in df["abnormal_code_raw"])

    for row in df.itertuples(index=False):
        raw = "" if row.win_odds_final_raw is None else str(row.win_odds_final_raw)
        text = raw.strip()
        key = (str(row.race_id), str(row.horse_number))
        if text == "":
            report.odds_missing.append(key)
            continue
        try:
            value = float(text)
        except ValueError:
            report.odds_unparsable.append((*key, raw))
            continue
        if value == 0:
            report.odds_zero.append(key)
        elif value < 0:
            report.odds_negative.append((*key, text))
            report.odds_negative_by_abnormal[str(row.abnormal_code_raw).strip()] += 1
    return report


def _position_sort_key(value: str) -> tuple[int, str]:
    return (int(value), "") if value.isdigit() else (10_000, value)


def _format_counter(counter: Counter[str], total: int, with_code_label: bool = False) -> list[str]:
    return [
        f"    {key or '(空欄)':>6} : {count:>6}件 ({count / total:6.2%})"
        + (f"  {code_label(key)}" if with_code_label else "")
        for key, count in sorted(counter.items(), key=lambda kv: _position_sort_key(kv[0]))
    ]


def _format_list(items: list[tuple[str, ...]], label: str) -> list[str]:
    lines = [f"    {label}: {len(items)}件"]
    lines += [f"      - {' / '.join(map(str, item))}" for item in items[:_MAX_LISTED]]
    if len(items) > _MAX_LISTED:
        lines.append(f"      ……ほか{len(items) - _MAX_LISTED}件")
    return lines


def format_report(report: AuditReport, title: str) -> str:
    total = max(report.row_count, 1)
    lines = [f"===== {title} =====", ""]
    lines.append("[件数と期間]")
    lines.append(f"    行数（出走馬の数）: {report.row_count}")
    lines.append(f"    レース数          : {report.race_count}")
    if report.date_min:
        lines.append(f"    期間              : {report.date_min} 〜 {report.date_max}（開催日 {report.date_count}日）")
    lines.append("")

    lines.append("[レースID＋馬番の重複]")
    if report.duplicate_keys:
        lines += _format_list(report.duplicate_keys, "重複（レースID / 馬番 / 件数）")
    else:
        lines.append("    なし")
    lines.append("")

    lines.append("[各レースの行数と「頭数」列の一致]")
    if report.field_size_mismatches:
        lines += _format_list(report.field_size_mismatches, "不一致（レースID / 頭数列 / 行数）")
    else:
        lines.append(f"    全{report.race_count}レースで一致")
    lines.append("")

    lines.append("[確定着順の分布]  ※0は完走着順なし（異常コードを参照）")
    lines += _format_counter(report.finish_distribution, total)
    lines.append("")

    lines.append("[異常コードの分布]  ※JRA-VANコード表2101。1〜3は学習・評価・購入から除外、4・5は負けとして学習に使用")
    lines += _format_counter(report.abnormal_distribution, total, with_code_label=True)
    unknown = sorted(k for k in report.abnormal_distribution if k not in ABNORMAL_CODE_LABELS)
    if unknown:
        lines.append(f"    ※未定義のコード（{', '.join(k or '(空欄)' for k in unknown)}）は学習・評価に使いません。")
    lines.append("")

    lines.append("[単勝オッズ（確定）の検査]")
    lines += _format_list(report.odds_missing, "欠損（レースID / 馬番）")
    lines += _format_list(report.odds_unparsable, "数値として読めない（レースID / 馬番 / 原値）")
    lines += _format_list(report.odds_zero, "ゼロ（レースID / 馬番）")
    lines += _format_list(report.odds_negative, "負の値（レースID / 馬番 / 原値）")
    if report.odds_negative_by_abnormal:
        breakdown = "、".join(f"コード{k}: {v}件" for k, v in sorted(report.odds_negative_by_abnormal.items()))
        lines.append(f"    負の値の異常コード内訳: {breakdown}")
        lines.append("    ※負の値はオッズとして使わず、原値のまま保存しています。")
    lines.append("")

    if report.has_problems:
        lines.append("結果: 確認が必要な項目があります（上の件数が0でない項目）。")
    else:
        lines.append("結果: 重大な問題は見つかりませんでした。")
    return "\n".join(lines)
