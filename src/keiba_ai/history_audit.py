"""過去データの品質監査と、既存 TARGET CSV 取込との件数照合。

照合は「開催日・競馬場コード・レース番号・馬番」の複合キーだけで行う。馬IDの桁数を削る・馬名で結合するといった
推測の変換はしない。馬IDの関係は観察結果（件数）として報告するだけで、結合や補正には使わない。

勝ち負けの契約（学習と回収率で参照する値が違う）:
- 学習ラベル（1着か）: jv_runner_results の最終公式着順（finish_position）と異常区分。
- 回収率の精算: jv_payouts（HR）の実払戻。
通常は両者の1着馬が一致する。払戻確定後に1着入線馬が失格・降着になった場合は、公式1着馬に単勝払戻がなく、
払戻は入線1着馬に付いたまま残る。監査ではこれを欠損と数えず「公式結果と実払戻の相違」として別に表示する。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd

from keiba_ai.eligibility import ABNORMAL_CODE_LABELS, REFUND_CODES
from keiba_ai.history_schema import race_exclusion_reason
from keiba_ai.jvdata import RACE_DATA_KUBUN_LABELS

STARTED_CODES = ("0", "4", "5", "6", "7")  # 実際に出走した（コード表2101）
FINISHED_CODES = ("0", "6", "7")  # 確定着順が有効
POST_ARRIVAL_CHANGE_CODES = frozenset({"5", "7"})  # 入線後に着順が変わる: 失格・降着
VALID_HORSE_NUMBER = r"0[1-9]|1\d|2[0-8]"  # 馬番01〜28（HR 返還馬番情報の範囲）


def _races(conn: sqlite3.Connection, from_date: str, to_date: str) -> pd.DataFrame:
    races = pd.read_sql_query(
        "SELECT ra.race_id, ra.race_date, ra.place_code, ra.race_number, ra.track_code, ra.data_kubun,"
        " ra.registered_count, ra.condition_code_2yo, ra.condition_code_3yo, ra.condition_code_4yo,"
        " ra.condition_code_5up, ra.condition_code_youngest, rr.starters_count AS result_starters,"
        " rr.race_id IS NOT NULL AS has_result, pr.race_id IS NOT NULL AS has_payout"
        " FROM jv_races ra LEFT JOIN jv_race_results rr ON rr.race_id = ra.race_id"
        " LEFT JOIN jv_payout_races pr ON pr.race_id = ra.race_id"
        " WHERE ra.race_date BETWEEN ? AND ?",
        conn, params=(from_date, to_date), dtype="object",
    )
    races["exclusion_reason"] = [
        race_exclusion_reason(
            place_code=str(r.place_code), data_kubun=str(r.data_kubun), track_code=str(r.track_code or ""),
            condition_codes=(r.condition_code_2yo, r.condition_code_3yo, r.condition_code_4yo, r.condition_code_5up,
                             r.condition_code_youngest),
        )
        for r in races.itertuples(index=False)
    ]
    races["month"] = races["race_date"].str.slice(0, 7)
    return races


def _runners(conn: sqlite3.Connection, from_date: str, to_date: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT ru.race_id, ra.race_date, ru.horse_number, ru.horse_id, ru.frame_number, ru.jockey_code,"
        " ru.trainer_code, ru.carried_weight, re.abnormal_code, re.arrival_position_raw, re.finish_position,"
        " re.last_3f_raw,"
        " re.race_id IS NOT NULL AS has_result, fo.win_odds, fo.popularity"
        " FROM jv_runners ru JOIN jv_races ra ON ra.race_id = ru.race_id"
        " LEFT JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id"
        " LEFT JOIN jv_final_win_odds fo ON fo.race_id = ru.race_id AND fo.horse_id = ru.horse_id"
        " WHERE ra.race_date BETWEEN ? AND ?",
        conn, params=(from_date, to_date),
        dtype={"race_id": "object", "race_date": "object", "horse_number": "object", "horse_id": "object",
               "frame_number": "object", "jockey_code": "object", "trainer_code": "object", "abnormal_code": "object",
               "arrival_position_raw": "object", "last_3f_raw": "object"},
    )


@dataclass
class PayoutDiscrepancy:
    """公式1着馬（最終の確定着順）と、HR の単勝払戻が付いた馬番が一致しないレース。"""

    race_label: str
    official_winners: tuple[str, ...]  # 確定着順1位の馬番
    paid_numbers: tuple[str, ...]  # 単勝払戻がある馬番（00 = 発売なし・特払・不成立は除く）
    explanation: str | None  # 説明できる相違なら理由。None は説明できない欠損・相違


@dataclass
class MonthAudit:
    month: str
    races: int
    target_races: int
    excluded: dict[str, int]
    runners: int
    target_runners: int
    races_without_result: int
    runners_without_result: int
    duplicate_runner_keys: int
    missing: dict[str, int]
    abnormal_counts: dict[str, int]
    started: int
    odds_joined: int
    races_with_payout: int
    winner_payout_joined: int
    races_with_winner: int
    refund_mismatches: int
    field_size_mismatches: int
    # 公式1着馬と単勝払戻の馬番が一致しないレース（説明できる相違と、説明できない欠損の両方）
    payout_discrepancies: list[PayoutDiscrepancy] = field(default_factory=list)
    # 予測対象外レース（開催中止など）の特殊行。対象レースの重複・欠損には含めない。キーは除外理由
    excluded_duplicate_runner_keys: dict[str, int] = field(default_factory=dict)
    excluded_special_numbers: dict[str, int] = field(default_factory=dict)  # "除外理由 馬番NN" -> 行数

    @property
    def explained_payout_discrepancies(self) -> int:
        return sum(1 for d in self.payout_discrepancies if d.explanation)

    @property
    def unexplained_payout_discrepancies(self) -> int:
        return sum(1 for d in self.payout_discrepancies if not d.explanation)


@dataclass
class HistoryAudit:
    from_date: str
    to_date: str
    months: list[MonthAudit] = field(default_factory=list)
    record_errors: int = 0
    notes: list[str] = field(default_factory=list)


def _refund_mismatches(conn: sqlite3.Connection, race_ids: list[str], runners: pd.DataFrame) -> int:
    """HR の返還馬番情報（発売後取消）と、SE の異常区分 1〜3 の馬番を比べ、食い違うレース数を数える。

    返還馬番情報は「発売後取消し」のみ（仕様書 HR 項番39）。発売前の取消は返還対象に現れないので、
    HR 側にある馬番が SE 側で取消・除外になっていないケースだけを食い違いとして数える。
    """
    if not race_ids:
        return 0
    placeholders = ",".join("?" for _ in race_ids)
    rows = conn.execute(
        f"SELECT race_id, refund_horse_flags_raw FROM jv_payout_races WHERE race_id IN ({placeholders})", race_ids
    ).fetchall()
    cancelled = (
        runners[runners["abnormal_code"].isin(REFUND_CODES)].groupby("race_id")["horse_number"].apply(set).to_dict()
    )
    mismatches = 0
    for race_id, flags in rows:
        refunded = {f"{i + 1:02d}" for i, flag in enumerate(flags or "") if flag == "1"}
        if not refunded <= cancelled.get(race_id, set()):
            mismatches += 1
    return mismatches


def _race_label(race_date: str, place_code: str, race_number: object) -> str:
    return f"{race_date} 場{place_code} {int(race_number)}R"


def _explain_payout_discrepancy(race_runners: pd.DataFrame, official: set[str], paid: set[str]) -> str | None:
    """公式1着馬と単勝払戻の馬番が違う理由を、異常区分・入線順位・確定着順から判定する（レースIDには依存しない）。

    説明できるのは「公式1着ではないのに払戻が付いた馬が、すべて入線順位01で、異常区分が失格(5)・降着(7)」のとき。
    払戻が確定した後に着順が変わった（事後の失格・降着）ケースで、払戻は入線順のまま残る。
    払戻がない、払戻の付いた馬が入線1着でない、などは説明できない相違として None を返す。
    """
    extra = paid - official
    if not extra:
        return None
    by_number = race_runners.drop_duplicates("horse_number").set_index("horse_number")
    if not extra <= set(by_number.index):
        return None
    rows = by_number.loc[sorted(extra)]
    codes = set(rows["abnormal_code"].fillna(""))
    arrivals = set(rows["arrival_position_raw"].fillna("").str.strip())
    if arrivals != {"01"} or not codes <= POST_ARRIVAL_CHANGE_CODES or rows["finish_position"].eq(1).any():
        return None
    labels = "・".join(f"{ABNORMAL_CODE_LABELS[c]}({c})" for c in sorted(codes))
    return f"1着入線馬が事後に{labels}。公式着順は変更後、単勝払戻は入線順で確定済み"


def _payout_checks(
    t_runners: pd.DataFrame, target_races: pd.DataFrame, payouts: pd.DataFrame
) -> tuple[int, list[PayoutDiscrepancy]]:
    """1着のある対象レースで、公式1着馬（確定着順1）と HR の単勝払戻の馬番を比べる。

    戻り値: (馬番の集合が一致したレース数, 一致しなかったレース)。1着同着は1着馬すべてに払戻があるときだけ一致。
    """
    winners = t_runners[t_runners["finish_position"] == 1]
    if winners.empty:
        return 0, []
    race_ids = set(winners["race_id"])
    race_payouts = payouts[payouts["race_id"].isin(race_ids) & (payouts["horse_number"] != "00")]
    paid_by_race = race_payouts.groupby("race_id")["horse_number"].apply(set).to_dict()
    runners_by_race = dict(tuple(t_runners[t_runners["race_id"].isin(race_ids)].groupby("race_id")))
    race_info = target_races.set_index("race_id")
    matched = 0
    discrepancies: list[PayoutDiscrepancy] = []
    for race_id, race_winners in winners.groupby("race_id", sort=True):
        official = set(race_winners["horse_number"])
        paid = paid_by_race.get(race_id, set())
        if official == paid:
            matched += 1
            continue
        info = race_info.loc[race_id]
        discrepancies.append(PayoutDiscrepancy(
            race_label=_race_label(info["race_date"], info["place_code"], info["race_number"]),
            official_winners=tuple(sorted(official)),
            paid_numbers=tuple(sorted(paid)),
            explanation=_explain_payout_discrepancy(runners_by_race[race_id], official, paid),
        ))
    return matched, discrepancies


def run_history_audit(conn: sqlite3.Connection, from_date: str, to_date: str) -> HistoryAudit:
    audit = HistoryAudit(from_date, to_date)
    races = _races(conn, from_date, to_date)
    runners = _runners(conn, from_date, to_date)
    audit.record_errors = int(conn.execute("SELECT COUNT(*) FROM history_record_errors").fetchone()[0])
    if races.empty:
        audit.notes.append("この期間のレースは保存されていません。")
        return audit
    runners = runners.merge(races[["race_id", "month", "exclusion_reason", "registered_count", "result_starters"]], on="race_id")
    payouts = pd.read_sql_query(
        "SELECT race_id, selection AS horse_number FROM jv_payouts WHERE bet_type = 'win'", conn, dtype="object"
    )
    for month, month_races in races.groupby("month", sort=True):
        m_runners = runners[runners["month"] == month]
        target_races = month_races[month_races["exclusion_reason"].isna()]
        t_runners = m_runners[m_runners["exclusion_reason"].isna()]
        results_expected = t_runners[t_runners["race_id"].isin(target_races.loc[target_races["has_result"] == 1, "race_id"])]
        # 重複・馬番の検査は予測対象レースの行だけ。開催中止レースの馬番99などは対象外の特殊行として別に数える
        numbered = t_runners[t_runners["horse_number"] != "00"]
        x_runners = m_runners[m_runners["exclusion_reason"].notna()]
        x_special = x_runners[~x_runners["horse_number"].str.fullmatch(VALID_HORSE_NUMBER)]
        started = t_runners[t_runners["abnormal_code"].isin(STARTED_CODES)]
        finished = t_runners[t_runners["abnormal_code"].isin(FINISHED_CODES)]
        races_with_winner = t_runners.loc[t_runners["finish_position"] == 1, "race_id"].nunique()
        winner_joined, payout_discrepancies = _payout_checks(t_runners, target_races, payouts)
        rows_per_race = t_runners.groupby("race_id").size()
        registered = target_races.set_index("race_id")["registered_count"].astype("Int64")
        field_mismatch = int((rows_per_race.reindex(registered.index).fillna(0).astype(int) != registered.fillna(-1)).sum())
        audit.months.append(MonthAudit(
            month=str(month),
            races=len(month_races),
            target_races=len(target_races),
            excluded=month_races["exclusion_reason"].dropna().value_counts().to_dict(),
            runners=len(m_runners),
            target_runners=len(t_runners),
            races_without_result=int((target_races["has_result"] != 1).sum()),
            runners_without_result=int((results_expected["has_result"] != 1).sum()),
            duplicate_runner_keys=int(numbered.duplicated(["race_id", "horse_number"]).sum()),
            missing={
                "馬番なし(00)": int((t_runners["horse_number"] == "00").sum()),
                "馬番が01〜28以外(00を除く)": int((~numbered["horse_number"].str.fullmatch(VALID_HORSE_NUMBER)).sum()),
                "血統登録番号が10桁数字でない": int((~t_runners["horse_id"].str.fullmatch(r"\d{10}")).sum()),
                "騎手コードなし": int(t_runners["jockey_code"].fillna("").str.strip().isin(["", "00000"]).sum()),
                "調教師コードなし": int(t_runners["trainer_code"].fillna("").str.strip().isin(["", "00000"]).sum()),
                "斤量なし": int(t_runners["carried_weight"].isna().sum()),
                "枠番なし(出走馬)": int(started["frame_number"].fillna("0").isin(["0", ""]).sum()),
                "上がり3Fなし(完走馬)": int(finished["last_3f_raw"].fillna("").str.strip().isin(["", "000", "999"]).sum()),
                "確定着順なし(完走馬)": int(finished["finish_position"].isna().sum()),
            },
            abnormal_counts=t_runners["abnormal_code"].fillna("(結果なし)").value_counts().to_dict(),
            started=len(started),
            odds_joined=int(started["win_odds"].notna().sum()),
            races_with_payout=int((target_races["has_payout"] == 1).sum()),
            winner_payout_joined=int(winner_joined),
            races_with_winner=int(races_with_winner),
            refund_mismatches=_refund_mismatches(conn, target_races["race_id"].tolist(), t_runners),
            field_size_mismatches=field_mismatch,
            payout_discrepancies=payout_discrepancies,
            excluded_duplicate_runner_keys={
                str(reason): int(count)
                for reason, count in x_runners[x_runners.duplicated(["race_id", "horse_number"])]
                .groupby("exclusion_reason").size().items()
            },
            excluded_special_numbers={
                f"{reason} 馬番{number}": int(count)
                for (reason, number), count in x_special.groupby(["exclusion_reason", "horse_number"]).size().items()
            },
        ))
    return audit


def _rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "―"
    percent = f"{numerator / denominator * 100:.1f}"
    if percent == "100.0" and numerator < denominator:
        percent = "99.9"  # 四捨五入で全件一致に見せない
    return f"{percent}%（{numerator}/{denominator}）"


def _sum_dicts(dicts: Iterable[dict[str, int]]) -> dict[str, int]:
    summed: dict[str, int] = {}
    for d in dicts:
        for k, v in d.items():
            summed[k] = summed.get(k, 0) + v
    return summed


def _format_payout_discrepancies(discrepancies: list[PayoutDiscrepancy], limit: int = 10) -> list[str]:
    explained = [d for d in discrepancies if d.explanation]
    unexplained = [d for d in discrepancies if not d.explanation]
    numbers = lambda xs: "・".join(xs) or "なし"  # noqa: E731
    lines = [
        "[公式結果と実払戻の相違]（対象レースのみ。学習ラベル＝最終の確定着順、回収率＝HR の実払戻）",
        f"  説明できる相違（欠損ではありません）: {len(explained)}レース",
    ]
    lines += [
        f"    {d.race_label}  公式1着 馬番{numbers(d.official_winners)} / 単勝払戻 馬番{numbers(d.paid_numbers)}  {d.explanation}"
        for d in explained
    ]
    lines.append(f"  説明できない欠損・相違: {len(unexplained)}レース")
    lines += [
        f"    {d.race_label}  公式1着 馬番{numbers(d.official_winners)} / 単勝払戻 馬番{numbers(d.paid_numbers)}"
        for d in unexplained[:limit]
    ]
    if len(unexplained) > limit:
        lines.append(f"    ほか {len(unexplained) - limit}レース")
    return lines


def format_history_audit(audit: HistoryAudit) -> str:
    lines = [f"過去データの品質監査（開催日 {audit.from_date} 〜 {audit.to_date}）"]
    lines += [f"  {note}" for note in audit.notes]
    if not audit.months:
        return "\n".join(lines)
    by_year: dict[str, list[MonthAudit]] = {}
    for m in audit.months:
        by_year.setdefault(m.month[:4], []).append(m)
    lines.append("")
    lines.append("[年別・月別] レース数（対象/全体）・出走行数（対象/全体）・結合率（対象レースのみ）")
    lines.append("  公式1着=単勝払戻: 確定着順1位の馬番と HR の単勝払戻の馬番が一致したレース")
    lines.append("  払戻相違: 一致しなかったレース数（説明可＝事後の失格・降着など / 不明＝欠損の疑い）")
    header = "  月        レース     出走行     単勝オッズ結合(出走馬)      払戻あり(レース)       公式1着=単勝払戻        払戻相違(説明可/不明)"
    lines.append(header)
    for year, months in by_year.items():
        for m in months:
            lines.append(
                f"  {m.month}  {m.target_races:>4}/{m.races:<4}  {m.target_runners:>5}/{m.runners:<5}  "
                f"{_rate(m.odds_joined, m.started):<24}  {_rate(m.races_with_payout, m.target_races):<20}  "
                f"{_rate(m.winner_payout_joined, m.races_with_winner):<20}  "
                f"{m.explained_payout_discrepancies}/{m.unexplained_payout_discrepancies}"
            )
        total = lambda attr: sum(getattr(x, attr) for x in months)  # noqa: E731
        lines.append(
            f"  {year}計   {total('target_races'):>4}/{total('races'):<4}  {total('target_runners'):>5}/{total('runners'):<5}  "
            f"{_rate(total('odds_joined'), total('started')):<24}  {_rate(total('races_with_payout'), total('target_races')):<20}  "
            f"{_rate(total('winner_payout_joined'), total('races_with_winner')):<20}  "
            f"{total('explained_payout_discrepancies')}/{total('unexplained_payout_discrepancies')}"
        )
    all_m = audit.months
    total = lambda attr: sum(getattr(x, attr) for x in all_m)  # noqa: E731
    lines.append("")
    lines.append("[除外したレース]（公式コードで判定。新馬戦の結果は履歴として保存済み）")
    excluded: dict[str, int] = {}
    for m in all_m:
        for k, v in m.excluded.items():
            excluded[k] = excluded.get(k, 0) + v
    lines += [f"  {k}: {v}レース" for k, v in sorted(excluded.items())] or ["  なし"]
    x_duplicates = _sum_dicts(m.excluded_duplicate_runner_keys for m in all_m)
    x_special = _sum_dicts(m.excluded_special_numbers for m in all_m)
    if x_duplicates or x_special:
        lines.append("  対象外レースの特殊行（学習・評価に使わないため、下の重複・欠損には含めません）:")
        lines += [f"    {k}: 同じレース・馬番の重複 {v}" for k, v in sorted(x_duplicates.items())]
        lines += [f"    {k}: {v}行" for k, v in sorted(x_special.items())]
    lines.append("")
    lines.append("[欠損・重複・整合性]（対象レースのみ）")
    lines.append(f"  結果（成績）のないレース: {total('races_without_result')}  結果のない出走行: {total('runners_without_result')}")
    lines.append(f"  同じレース・馬番の重複: {total('duplicate_runner_keys')}")
    missing: dict[str, int] = {}
    for m in all_m:
        for k, v in m.missing.items():
            missing[k] = missing.get(k, 0) + v
    lines += [f"  {k}: {v}" for k, v in missing.items()]
    lines.append(f"  登録頭数と出走行数が合わないレース: {total('field_size_mismatches')}")
    lines.append(f"  払戻の返還馬番がSEの取消・除外と合わないレース: {total('refund_mismatches')}")
    lines.append(f"  仕様と合わず保存しなかったレコード（全期間）: {audit.record_errors}")
    lines.append("")
    lines += _format_payout_discrepancies([d for m in all_m for d in m.payout_discrepancies])
    lines.append("")
    lines.append("[異常区分コード]（コード表2101。原値のまま保存）")
    codes: dict[str, int] = {}
    for m in all_m:
        for k, v in m.abnormal_counts.items():
            codes[k] = codes.get(k, 0) + v
    for code, count in sorted(codes.items()):
        lines.append(f"  {code} {ABNORMAL_CODE_LABELS.get(code, '')}: {count}")
    return "\n".join(lines)


# ---- TARGET CSV 取込との照合 ------------------------------------------------------------------------------


@dataclass
class TargetComparison:
    from_date: str = ""  # 照合した開催日の範囲（監査期間と TARGET 取込データの重なり）
    to_date: str = ""
    target_races: int = 0
    jv_races: int = 0
    matched_races: int = 0
    target_only_races: list[str] = field(default_factory=list)
    jv_only_races: list[str] = field(default_factory=list)
    jv_only_races_by_kubun: dict[str, int] = field(default_factory=dict)  # JVにだけあるレースのデータ区分
    race_id_mismatches: int = 0
    target_rows: int = 0
    jv_rows: int = 0
    matched_rows: int = 0
    target_only_rows: list[str] = field(default_factory=list)
    jv_only_rows: list[str] = field(default_factory=list)
    jv_only_by_code: dict[str, int] = field(default_factory=dict)
    agreement: dict[str, tuple[int, int]] = field(default_factory=dict)  # 項目 -> (一致, 比較件数)
    horse_id_observation: dict[str, int] = field(default_factory=dict)


def compare_with_target(conn: sqlite3.Connection, from_date: str, to_date: str) -> TargetComparison | None:
    """TARGET 取込データがある開催日の範囲だけで照合する（TARGET に無い期間を「JVにだけある」と数えない）。"""
    bounds = conn.execute(
        "SELECT MIN(race_date), MAX(race_date) FROM races WHERE race_date BETWEEN ? AND ?", (from_date, to_date)
    ).fetchone()
    if bounds[0] is None:
        return None
    from_date, to_date = bounds
    target = pd.read_sql_query(
        "SELECT ra.race_id, ra.race_date, ra.place_code, ra.race_number, ru.horse_number, ru.horse_id, ru.jockey_id,"
        " ru.carried_weight, re.abnormal_code_raw, re.finish_position, re.win_odds_final"
        " FROM runners ru JOIN races ra ON ra.race_id = ru.race_id"
        " LEFT JOIN results re ON re.race_id = ru.race_id AND re.horse_number = ru.horse_number"
        " WHERE ra.race_date BETWEEN ? AND ?",
        conn, params=(from_date, to_date),
        dtype={"race_id": "object", "race_date": "object", "place_code": "object", "race_number": "object",
               "horse_number": "object", "horse_id": "object", "jockey_id": "object", "abnormal_code_raw": "object"},
    )
    if target.empty:
        return None
    jv = pd.read_sql_query(
        "SELECT ra.race_id, ra.race_date, ra.place_code, ra.race_number, ra.data_kubun, ru.horse_number, ru.horse_id,"
        " ru.jockey_code, ru.carried_weight, re.abnormal_code, re.finish_position, fo.win_odds"
        " FROM jv_runners ru JOIN jv_races ra ON ra.race_id = ru.race_id"
        " LEFT JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id"
        " LEFT JOIN jv_final_win_odds fo ON fo.race_id = ru.race_id AND fo.horse_id = ru.horse_id"
        " WHERE ra.race_date BETWEEN ? AND ? AND ra.place_code IN ('01','02','03','04','05','06','07','08','09','10')"
        " AND ra.data_kubun NOT IN ('A', 'B')",
        conn, params=(from_date, to_date),
        dtype={"race_id": "object", "race_date": "object", "place_code": "object", "race_number": "object",
               "data_kubun": "object", "horse_number": "object", "horse_id": "object", "jockey_code": "object",
               "abnormal_code": "object"},
    )
    cmp = TargetComparison(from_date=from_date, to_date=to_date)
    race_key = ["race_date", "place_code", "race_number"]
    t_races = target.drop_duplicates(race_key)
    j_races = jv.drop_duplicates(race_key)
    cmp.target_races, cmp.jv_races = len(t_races), len(j_races)
    merged_races = t_races.merge(j_races, on=race_key, how="outer", suffixes=("_t", "_j"), indicator=True)
    cmp.matched_races = int((merged_races["_merge"] == "both").sum())
    label = lambda r: f"{r.race_date} 場{r.place_code} {int(r.race_number)}R"  # noqa: E731
    cmp.target_only_races = [label(r) for r in merged_races[merged_races["_merge"] == "left_only"].itertuples()]
    jv_only_races = merged_races[merged_races["_merge"] == "right_only"]
    cmp.jv_only_races = [label(r) for r in jv_only_races.itertuples()]
    cmp.jv_only_races_by_kubun = jv_only_races["data_kubun"].value_counts().to_dict()
    both_races = merged_races[merged_races["_merge"] == "both"]
    cmp.race_id_mismatches = int((both_races["race_id_t"] != both_races["race_id_j"]).sum())

    row_key = [*race_key, "horse_number"]
    cmp.target_rows, cmp.jv_rows = len(target), len(jv)
    rows = target.merge(jv, on=row_key, how="outer", suffixes=("_t", "_j"), indicator=True)
    both = rows[rows["_merge"] == "both"]
    cmp.matched_rows = len(both)
    row_label = lambda r: f"{r.race_date} 場{r.place_code} {int(r.race_number)}R 馬番{r.horse_number}"  # noqa: E731
    cmp.target_only_rows = [row_label(r) for r in rows[rows["_merge"] == "left_only"].itertuples()]
    jv_only = rows[rows["_merge"] == "right_only"]
    cmp.jv_only_rows = [row_label(r) for r in jv_only.itertuples()]
    cmp.jv_only_by_code = jv_only["abnormal_code"].fillna("(結果なし)").value_counts().to_dict()

    def agree(name: str, left: pd.Series, right: pd.Series) -> None:
        valid = left.notna() & right.notna()
        cmp.agreement[name] = (int((left[valid] == right[valid]).sum()), int(valid.sum()))

    def num(column: str) -> pd.Series:
        return pd.to_numeric(both[column], errors="coerce").round(1)

    agree("異常区分コード", both["abnormal_code_raw"].str.strip(), both["abnormal_code"])
    agree("確定着順", num("finish_position_t"), num("finish_position_j"))
    agree("確定単勝オッズ", num("win_odds_final"), num("win_odds"))
    agree("騎手コード(5桁)", both["jockey_id"], both["jockey_code"])
    agree("斤量", num("carried_weight_t"), num("carried_weight_j"))

    t_id, j_id = both["horse_id_t"].fillna(""), both["horse_id_j"].fillna("")
    cmp.horse_id_observation = {
        "照合した行": len(both),
        "TARGETの馬IDが8桁数字": int(t_id.str.fullmatch(r"\d{8}").sum()),
        "JVの血統登録番号が10桁数字": int(j_id.str.fullmatch(r"\d{10}").sum()),
        "TARGET馬ID = JV血統登録番号の下8桁（観察のみ・変換には使わない）": int((t_id == j_id.str.slice(2)).sum()),
        "上記が一致しない行": int((t_id != j_id.str.slice(2)).sum()),
    }
    return cmp


def format_target_comparison(cmp: TargetComparison | None) -> str:
    if cmp is None:
        return "[TARGET CSV との照合] この期間の TARGET 取込データはありません。"
    lines = [
        "[TARGET CSV との照合]（キー: 開催日・競馬場コード・レース番号・馬番。補正はしていません）",
        f"  照合した開催日: {cmp.from_date} 〜 {cmp.to_date}（監査期間のうち TARGET 取込データがある範囲）",
    ]
    lines.append(f"  レース: TARGET {cmp.target_races} / JV（中央） {cmp.jv_races} / 一致 {cmp.matched_races}")
    if cmp.target_only_races:
        lines.append(f"    TARGETにだけある: {len(cmp.target_only_races)}  例: {', '.join(cmp.target_only_races[:5])}")
    if cmp.jv_only_races:
        kubun = "、".join(
            f"{RACE_DATA_KUBUN_LABELS.get(k, k)}({k}): {v}" for k, v in sorted(cmp.jv_only_races_by_kubun.items())
        )
        lines.append(f"    JVにだけある: {len(cmp.jv_only_races)}（データ区分 {kubun}）  例: {', '.join(cmp.jv_only_races[:5])}")
    lines.append(f"    内部レースID（回次・日次を含む16桁）の不一致: {cmp.race_id_mismatches}")
    lines.append(f"  出走行: TARGET {cmp.target_rows} / JV（中央） {cmp.jv_rows} / 一致 {cmp.matched_rows}")
    if cmp.target_only_rows:
        lines.append(f"    TARGETにだけある: {len(cmp.target_only_rows)}  例: {', '.join(cmp.target_only_rows[:5])}")
    if cmp.jv_only_rows:
        lines.append(
            f"    JVにだけある: {len(cmp.jv_only_rows)}  異常区分の内訳: {json.dumps(cmp.jv_only_by_code, ensure_ascii=False)}"
            f"  例: {', '.join(cmp.jv_only_rows[:5])}"
        )
    lines.append("  一致した行での項目の一致:")
    for name, (same, total) in cmp.agreement.items():
        lines.append(f"    {name}: {_rate(same, total)}")
    lines.append("  馬IDの観察（公式の変換規則は未確認のため、結合・変換には使いません）:")
    for name, count in cmp.horse_id_observation.items():
        lines.append(f"    {name}: {count}")
    return "\n".join(lines)
