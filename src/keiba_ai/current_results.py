"""当月の確定済み結果（RA / SE / HR）を、月の途中でも過去データの表へ取り込む。

公式資料で確認した事項（JRA-VAN Data Lab. SDK Ver5.0.0）:
- JV-Data仕様書「データ提供タイミング・提供単位（1）蓄積系データ」: RACE は月曜14:00頃に「確定レース情報」を
  開催日単位（同一開催日の全開催場の全レース）で提供。提供期間1年間。木曜は出走馬名表、金土曜は出馬表。
- JV-Linkインターフェース仕様書 JVOpen: option=1（通常データ）は「サーバーが提供している全てのデータの中から dataspec が
  合致し、fromtime より大きくかつ現在時刻までに提供された」データを返す。option=3/4 のセットアップデータは前月まで。
  → 対象月の1日000000を fromtime にして RACE を option=1 で開く（その月に提供された出走馬名表・出馬表・成績）。
- 同 JVOpen「JVRead/JVGets の中断・再開」: 通常データは最後に読み込んだファイルのタイムスタンプを次の fromtime に使う方法が
  示されている。このツールは fromtime を対象月の1日に固定し、読み終えたファイル名を DB に記録して、再実行時に同じ
  パラメータで JVOpen し、読込済みのファイルを JVSkip する（fromtime 以降に提供された全ファイルが毎回対象になるため、
  読み残しが出ない。セットアップデータの中断・再開と同じ手順）。lastfiletimestamp は記録だけする。
- 同 JVSkip: 蓄積系データは1ファイル1レコード種別。RA / SE / HR 以外のファイルは JVSkip する。
- JV-Data仕様書 フォーマット 2.レース詳細 / 3.馬毎レース情報 項番2 データ区分:
  1:出走馬名表(木曜) 2:出馬表(金・土曜) 3:速報成績(3着まで確定) 4:速報成績(5着まで確定) 5:速報成績(全馬着順確定)
  6:速報成績(全馬着順+コーナ通過順) 7:成績(月曜) A:地方競馬 B:海外国際レース 9:レース中止 0:該当レコード削除。
  同じ表の設定表で、3・4 は着順の確定した馬だけ（特記事項 3. 項番2）、5 は入線順位・同着区分・後3ハロンが初期値、
  6 は確定単勝オッズ等が「値を設定する場合としない場合が混在」。
- 同 4.払戻 項番2: 1:速報成績(払戻金確定) 2:成績(月曜) 9:レース中止 0:該当レコード削除。
- 特記事項「開催中止時の運用」: 蓄積系の成績登録日に RA / SE はデータ区分9（レース中止）で提供、払戻は提供なし。

このモジュールの判断（安全側）:
- 結果の表（jv_race_results / jv_runner_results / jv_final_win_odds）に保存するのは、RA / SE のデータ区分 7（成績・月曜）と
  9（レース中止）だけ。1〜6 は「確定前（出馬表・速報成績の途中）」として結果の表に入れず、件数だけを記録する。
  A（地方）・B（海外。成績の登録が数回に分かれる）も結果の表に入れず件数だけを記録する。
- 払戻（jv_payout_races / jv_payouts）に保存するのは HR のデータ区分 2（成績・月曜）と 9 だけ。1（速報）は件数だけ。
- 出馬表の表（jv_races / jv_runners）は、Phase 3A の HistoryBatch と同じくデータ区分0以外を保存する（予測にも使う出走前の項目）。
- データ区分0（該当レコード削除）は Phase 3A と同じく、既存行が同じか古ければ削除する。
- 上書きは開発ガイド 3.3.5 どおり、データ作成年月日が同じか新しいときだけ（jv_store.upsert_newer_many）。
"""

from __future__ import annotations

import shutil
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from keiba_ai import db, jv_store
from keiba_ai.errors import KeibaAIError
from keiba_ai.history_backfill import DiskSpaceError
from keiba_ai.history_store import final_win_odds_row, race_result_row, runner_result_row, save_payout
from keiba_ai.jvdata import (
    HR_DATA_KUBUN_LABELS,
    RACE_DATA_KUBUN_LABELS,
    JvDataFormatError,
    PayoutRecord,
    RaceDetail,
    RunnerDetail,
    parse_hr,
    parse_ra,
    parse_se,
    record_type_of,
)
from keiba_ai.jvlink_client import JvLinkSession
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_specs import CURRENT_RESULTS_DATASPEC, CURRENT_RESULTS_OPTION, HISTORY_RECORD_TYPES

CURRENT_RESULTS_SOURCE = "jvlink:RACE:normal"
DEFAULT_BATCH_RECORDS = 5000
DEFAULT_MIN_FREE_MB = 2048

# 結果の表に保存するデータ区分（確定済み）
CONFIRMED_RACE_KUBUN: frozenset[str] = frozenset({"7", "9"})
CONFIRMED_PAYOUT_KUBUN: frozenset[str] = frozenset({"2", "9"})
# 確定単勝オッズ・人気を保存するデータ区分（SE 項番52・53 が「○」なのは 7 だけ）
CONFIRMED_FINAL_ODDS_KUBUN: frozenset[str] = frozenset({"7"})
DELETE_KUBUN = "0"


# ---- 対象月 ------------------------------------------------------------------------------------------------


def _first_of_month(day: date) -> date:
    return day.replace(day=1)


def _previous_month(day: date) -> date:
    return (_first_of_month(day) - timedelta(days=1)).replace(day=1)


@dataclass(frozen=True)
class MonthPlan:
    month: date  # 1日

    @property
    def fromtime(self) -> str:
        return f"{self.month:%Y%m}01000000"

    @property
    def label(self) -> str:
        return f"{self.month:%Y-%m}"


def plan_month(month_text: str | None, *, today: date | None = None) -> MonthPlan:
    """対象月（YYYYMM）。指定なしなら今月。今月と前月だけを受け付ける（前々月以前は backfill-history の対象）。

    前月も受け付けるのは、月末の開催（例: 土曜が月末・日曜が翌月1日）の成績が翌月の月曜に提供され、
    前月分のセットアップデータがまだ揃っていない月初にも取り込めるようにするため。
    """
    today = today or date.today()
    current = _first_of_month(today)
    if month_text is None:
        return MonthPlan(current)
    value = month_text.strip()
    if len(value) != 6 or not value.isdigit() or not 1 <= int(value[4:]) <= 12:
        raise KeibaAIError(f"対象月「{month_text}」が YYYYMM（6桁の数字）ではありません。", "例: 202609")
    month = date(int(value[:4]), int(value[4:]), 1)
    if month not in (current, _previous_month(today)):
        raise KeibaAIError(
            f"対象月 {month:%Y-%m} は取り込めません（今月 {current:%Y-%m} と前月 {_previous_month(today):%Y-%m} だけ）。",
            "前々月以前の結果は python -m keiba_ai backfill-history（セットアップデータ）で取得してください。",
        )
    return MonthPlan(month)


# ---- 進捗表 ------------------------------------------------------------------------------------------------


def ensure_import(conn: sqlite3.Connection, plan: MonthPlan) -> tuple[int, str]:
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO current_results_imports (dataspec, option, month, fromtime, status)"
            " VALUES (?, ?, ?, ?, 'pending')",
            (CURRENT_RESULTS_DATASPEC, CURRENT_RESULTS_OPTION, plan.label, plan.fromtime),
        )
    row = conn.execute(
        "SELECT import_id, status FROM current_results_imports WHERE dataspec = ? AND option = ? AND month = ?",
        (CURRENT_RESULTS_DATASPEC, CURRENT_RESULTS_OPTION, plan.label),
    ).fetchone()
    return int(row[0]), str(row[1])


def _set_import(conn: sqlite3.Connection, import_id: int, **values: object) -> None:
    values["updated_at"] = db.now_iso()
    assignments = ", ".join(f"{k} = ?" for k in values)
    with conn:
        conn.execute(f"UPDATE current_results_imports SET {assignments} WHERE import_id = ?", (*values.values(), import_id))


def _safe_set_import(conn: sqlite3.Connection, import_id: int, **values: object) -> None:
    try:
        _set_import(conn, import_id, **values)
    except sqlite3.Error:
        pass


def completed_files(conn: sqlite3.Connection, import_id: int) -> set[str]:
    return {r[0] for r in conn.execute("SELECT filename FROM current_results_files WHERE import_id = ?", (import_id,))}


def reset_import(conn: sqlite3.Connection, import_id: int) -> None:
    """読込済みファイルの記録を消して最初から読み直す（保存済みの結果は消さない。再保存しても重複しない）。"""
    with conn:
        for table in ("current_results_files", "current_results_unconfirmed", "current_results_record_errors"):
            conn.execute(f"DELETE FROM {table} WHERE import_id = ?", (import_id,))
        conn.execute(
            "UPDATE current_results_imports SET status = 'pending', files_done = 0, records_read = 0, records_saved = 0,"
            " record_errors = 0, finished_at = NULL, message = NULL WHERE import_id = ?",
            (import_id,),
        )


# ---- 保存 ------------------------------------------------------------------------------------------------


@dataclass
class ConfirmedResultsBatch:
    """RA / SE / HR をためて、確定済みのものだけを結果の表へ書き込む。トランザクションは呼出し側が持つ。"""

    fetched_at: str
    source: str = CURRENT_RESULTS_SOURCE
    fetch_id: int | None = None
    races: list[RaceDetail] = field(default_factory=list)
    runners: list[RunnerDetail] = field(default_factory=list)
    payouts: list[PayoutRecord] = field(default_factory=list)

    @property
    def pending(self) -> int:
        return len(self.races) + len(self.runners) + len(self.payouts)

    def add(self, data: bytes) -> bool:
        kind = record_type_of(data)
        if kind == "RA":
            self.races.append(parse_ra(data))
        elif kind == "SE":
            self.runners.append(parse_se(data))
        elif kind == "HR":
            self.payouts.append(parse_hr(data))
        else:
            return False
        return True

    def flush(self, conn: sqlite3.Connection) -> tuple[int, Counter[tuple[str, str, str]]]:
        """戻り値: (変更行数, 結果に保存しなかったレコード {(種別, レースID, データ区分): 件数})。"""
        common = {"fetched_at": self.fetched_at, "source": self.source, "fetch_id": self.fetch_id}
        unconfirmed: Counter[tuple[str, str, str]] = Counter()
        changed = 0
        race_cards, race_results = [], []
        for race in self.races:
            h = race.header
            if h.data_kubun == DELETE_KUBUN:
                for table in ("jv_races", "jv_race_results"):
                    changed += jv_store.delete_not_newer(conn, table, {"race_id": h.race_id}, h.created_date)
                continue
            race_cards.append(jv_store.race_card_row(race, **common))  # type: ignore[arg-type]
            if h.data_kubun in CONFIRMED_RACE_KUBUN:
                race_results.append(race_result_row(race, common))
            else:
                unconfirmed[("RA", h.race_id, h.data_kubun)] += 1
        runner_cards, runner_results, final_odds = [], [], []
        for r in self.runners:
            h = r.header
            if h.data_kubun == DELETE_KUBUN:
                key = {"race_id": h.race_id, "horse_id": r.horse_id}
                for table in ("jv_runners", "jv_runner_results", "jv_final_win_odds"):
                    changed += jv_store.delete_not_newer(conn, table, key, h.created_date)
                continue
            runner_cards.append(jv_store.runner_card_row(r, **common))  # type: ignore[arg-type]
            if h.data_kubun in CONFIRMED_RACE_KUBUN:
                runner_results.append(runner_result_row(r, common))
                if h.data_kubun in CONFIRMED_FINAL_ODDS_KUBUN:
                    final_odds.append(final_win_odds_row(r, common))
            else:
                unconfirmed[("SE", h.race_id, h.data_kubun)] += 1
        changed += jv_store.upsert_newer_many(conn, "jv_races", race_cards, ("race_id",))
        changed += jv_store.upsert_newer_many(conn, "jv_race_results", race_results, ("race_id",))
        changed += jv_store.upsert_newer_many(conn, "jv_runners", runner_cards, ("race_id", "horse_id"))
        changed += jv_store.upsert_newer_many(conn, "jv_runner_results", runner_results, ("race_id", "horse_id"))
        changed += jv_store.upsert_newer_many(conn, "jv_final_win_odds", final_odds, ("race_id", "horse_id"))
        for payout in self.payouts:
            h = payout.header
            if h.data_kubun == DELETE_KUBUN or h.data_kubun in CONFIRMED_PAYOUT_KUBUN:
                changed += save_payout(conn, payout, common)
            else:
                unconfirmed[("HR", h.race_id, h.data_kubun)] += 1
        self.races.clear()
        self.runners.clear()
        self.payouts.clear()
        return changed, unconfirmed


def _record_unconfirmed(conn: sqlite3.Connection, import_id: int, unconfirmed: Counter[tuple[str, str, str]]) -> None:
    conn.executemany(
        "INSERT INTO current_results_unconfirmed (import_id, record_type, race_id, data_kubun, records) VALUES (?, ?, ?, ?, ?)"
        " ON CONFLICT (import_id, record_type, race_id, data_kubun) DO UPDATE SET records = records + excluded.records",
        [(import_id, kind, race_id, kubun, count) for (kind, race_id, kubun), count in unconfirmed.items()],
    )


# ---- 取得 ------------------------------------------------------------------------------------------------


@dataclass
class ImportResult:
    import_id: int
    month: str
    status: str  # done / no_data
    files_read: int = 0
    files_skipped_resume: int = 0
    files_skipped_type: int = 0
    records_read: int = 0
    records_saved: int = 0
    unconfirmed_records: int = 0
    record_errors: int = 0
    seconds: float = 0.0
    read_count: int = 0
    download_count: int = 0
    last_file_timestamp: str = ""


class _ImportRunner:
    def __init__(
        self, session: JvLinkSession, conn: sqlite3.Connection, import_id: int, *, db_path: Path, min_free_mb: int,
        batch_records: int, report: Callable[[str], None],
    ) -> None:
        self.session, self.conn, self.import_id = session, conn, import_id
        self.db_path, self.min_free_mb, self.batch_records, self.report = db_path, min_free_mb, batch_records, report
        self.batch = ConfirmedResultsBatch(fetched_at=db.now_iso())
        self.file_read = 0
        self.file_saved = 0
        # 確定前の件数はファイルを読み終えたときにだけ記録する（途中で止まったファイルを読み直しても二重に数えない）
        self.file_unconfirmed: Counter[tuple[str, str, str]] = Counter()
        self.total_saved = 0
        self.total_unconfirmed = 0

    def check_disk(self) -> None:
        free_mb = shutil.disk_usage(self.db_path.resolve().parent).free // (1024 * 1024)
        if free_mb < self.min_free_mb:
            raise DiskSpaceError(
                f"保存先ドライブの空き容量が {free_mb}MB で、下限 {self.min_free_mb}MB を下回りました。",
                "空き容量を増やしてから同じコマンドを再実行すると、読み終えたファイルの続きから取得します。",
            )

    def flush(self) -> None:
        if self.batch.pending == 0:
            return
        self.check_disk()
        with self.conn:
            changed, unconfirmed = self.batch.flush(self.conn)
        self.file_saved += changed
        self.file_unconfirmed.update(unconfirmed)

    def finish_file(self, filename: str, record_type: str, *, skipped: bool = False) -> None:
        self.check_disk()
        changed = 0
        unconfirmed: Counter[tuple[str, str, str]] = Counter()
        with self.conn:
            if self.batch.pending:
                changed, unconfirmed = self.batch.flush(self.conn)
            file_unconfirmed = self.file_unconfirmed + unconfirmed
            _record_unconfirmed(self.conn, self.import_id, file_unconfirmed)
            saved, not_confirmed = self.file_saved + changed, sum(file_unconfirmed.values())
            self.conn.execute(
                "INSERT OR REPLACE INTO current_results_files (import_id, filename, record_type, records_read, records_saved,"
                " unconfirmed_records, skipped, completed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (self.import_id, filename, record_type, self.file_read, saved, not_confirmed, int(skipped), db.now_iso()),
            )
            self.conn.execute(
                "UPDATE current_results_imports SET files_done = files_done + 1, records_read = records_read + ?,"
                " records_saved = records_saved + ?, updated_at = ? WHERE import_id = ?",
                (self.file_read, saved, db.now_iso(), self.import_id),
            )
        self.total_saved += saved
        self.total_unconfirmed += not_confirmed
        if not skipped:
            self.report(f"      {filename}  {record_type} {self.file_read}件（保存・更新 {saved}件、確定前で結果に入れない {not_confirmed}件）")
        self.file_read = self.file_saved = 0
        self.file_unconfirmed = Counter()

    def record_error(self, filename: str, data: bytes, exc: JvDataFormatError) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO current_results_record_errors (import_id, filename, record_type, race_id_raw, message, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (self.import_id, filename, record_type_of(data), data[11:27].decode("ascii", errors="replace"), exc.message,
                 db.now_iso()),
            )
            self.conn.execute(
                "UPDATE current_results_imports SET record_errors = record_errors + 1 WHERE import_id = ?", (self.import_id,)
            )

    def run(self, plan: MonthPlan, result: ImportResult) -> None:
        done_files = completed_files(self.conn, self.import_id)
        opened = self.session.open_stored(CURRENT_RESULTS_DATASPEC, plan.fromtime, CURRENT_RESULTS_OPTION)
        if opened is None:
            result.status = "no_data"
            return
        result.read_count, result.download_count = opened.read_count, opened.download_count
        result.last_file_timestamp = opened.last_file_timestamp
        _set_import(self.conn, self.import_id, read_count=opened.read_count, download_count=opened.download_count,
                    last_file_timestamp=opened.last_file_timestamp)
        self.report(f"    JVOpen 正常: 読込ファイル {opened.read_count}  ダウンロード {opened.download_count}"
                    f"  最新ファイルの提供時刻 {opened.last_file_timestamp or '（なし）'}")
        current: str | None = None
        current_type = ""
        for filename, data in self.session.read_stream():
            if data is None:
                if current is not None:
                    self.finish_file(current, current_type)
                    result.files_read += 1
                current = None
                continue
            if filename != current:
                if current is not None:
                    self.finish_file(current, current_type)
                    result.files_read += 1
                current, current_type = filename, record_type_of(data)
                if filename in done_files:
                    self.session.skip_file()
                    result.files_skipped_resume += 1
                    current = None
                    continue
                if current_type not in HISTORY_RECORD_TYPES:
                    self.session.skip_file()
                    self.finish_file(filename, current_type, skipped=True)
                    result.files_skipped_type += 1
                    current = None
                    continue
            self.file_read += 1
            result.records_read += 1
            try:
                self.batch.add(data)
            except JvDataFormatError as exc:
                self.record_error(filename, data, exc)
                result.record_errors += 1
            if self.batch.pending >= self.batch_records:
                self.flush()
        if current is not None:
            self.finish_file(current, current_type)
            result.files_read += 1
        result.records_saved = self.total_saved
        result.unconfirmed_records = self.total_unconfirmed
        result.status = "done"


def run_current_month_import(
    session: JvLinkSession,
    conn: sqlite3.Connection,
    plan: MonthPlan,
    *,
    db_path: Path,
    redo: bool = False,
    min_free_mb: int = DEFAULT_MIN_FREE_MB,
    batch_records: int = DEFAULT_BATCH_RECORDS,
    report: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
) -> ImportResult:
    """対象月の通常データ（RACE option=1）を読み、確定済みの結果だけを過去データの表へ保存する。

    完了済みでも毎回 JVOpen する（その後に提供されたファイルを読むため）。読込済みのファイルは JVSkip する。
    redo=True なら読込済みの記録を消して全ファイルを読み直す（重複はしない）。
    Ctrl+C・JV-Linkのエラー・ディスク不足では、コミット前の分だけを捨てて interrupted / failed にし、例外をそのまま上げる。
    """
    import_id, status = ensure_import(conn, plan)
    if redo:
        reset_import(conn, import_id)
    resumed = conn.execute("SELECT COUNT(*) FROM current_results_files WHERE import_id = ?", (import_id,)).fetchone()[0]
    report(f"\n  [{plan.label}] JVOpen RACE option={CURRENT_RESULTS_OPTION} fromtime={plan.fromtime}"
           + (f"（読込済み {resumed}ファイルを読み飛ばします。前回の状態: {status}）" if resumed else ""))
    _set_import(conn, import_id, status="running", started_at=db.now_iso(), message=None)
    result = ImportResult(import_id, plan.label, "running")
    runner = _ImportRunner(session, conn, import_id, db_path=db_path, min_free_mb=min_free_mb,
                           batch_records=batch_records, report=report)
    started = clock()
    try:
        runner.run(plan, result)
    except KeyboardInterrupt:
        _safe_set_import(conn, import_id, status="interrupted", message="Ctrl+C で中断")
        raise
    except JvLinkError as exc:
        _safe_set_import(conn, import_id, status="failed", message=exc.message)
        raise
    except (DiskSpaceError, sqlite3.Error) as exc:
        _safe_set_import(conn, import_id, status="interrupted", message=str(exc))
        raise
    finally:
        session.close()
        result.seconds = clock() - started
    message = "該当データ無し（JVOpen の戻り値 -1）" if result.status == "no_data" else None
    _set_import(conn, import_id, status="done", finished_at=db.now_iso(), message=message)
    return result


# ---- 集計（表示用） ----------------------------------------------------------------------------------------


@dataclass
class UnconfirmedSummary:
    races_by_label: dict[str, int]  # データ区分の説明 → レース数（結果の表に入れなかったレコードのあるレース）
    races_still_without_result: int  # そのうち、確定済みの結果がまだ保存されていないレース
    payouts_by_label: dict[str, int]


def unconfirmed_summary(conn: sqlite3.Connection, import_id: int) -> UnconfirmedSummary:
    rows = conn.execute(
        "SELECT u.record_type, u.race_id, u.data_kubun,"
        " EXISTS (SELECT 1 FROM jv_race_results rr WHERE rr.race_id = u.race_id AND rr.data_kubun IN ('7', '9'))"
        " FROM current_results_unconfirmed u WHERE u.import_id = ?",
        (import_id,),
    ).fetchall()
    by_label: dict[str, set[str]] = {}
    payouts: dict[str, set[str]] = {}
    without: set[str] = set()
    for kind, race_id, kubun, has_confirmed in rows:
        if kind == "HR":
            payouts.setdefault(HR_DATA_KUBUN_LABELS.get(kubun, f"データ区分{kubun}"), set()).add(race_id)
            continue
        by_label.setdefault(RACE_DATA_KUBUN_LABELS.get(kubun, f"データ区分{kubun}"), set()).add(race_id)
        if not has_confirmed:
            without.add(race_id)
    return UnconfirmedSummary(
        races_by_label={k: len(v) for k, v in sorted(by_label.items())},
        races_still_without_result=len(without),
        payouts_by_label={k: len(v) for k, v in sorted(payouts.items())},
    )


def latest_confirmed_result_date(conn: sqlite3.Connection) -> str | None:
    """結果の表にある確定済み結果（データ区分7）の最終開催日。表示用。"""
    row = conn.execute(
        "SELECT MAX(ra.race_date) FROM jv_race_results rr JOIN jv_races ra ON ra.race_id = rr.race_id"
        " WHERE rr.data_kubun = '7'"
    ).fetchone()
    return row[0] if row else None
