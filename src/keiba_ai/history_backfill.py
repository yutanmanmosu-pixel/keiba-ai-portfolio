"""過去データ（2017〜2025年など）の取得。JV-Link 蓄積系 JVOpen のセットアップデータを使う。

公式資料で確定させた事項:
- dataspec = "RACE"（JV-Data仕様書「データ種別一覧（3）セットアップデータ」: RA SE HR H1 H6 O1〜O6 WF JG）
- option = 4（ダイアログ無しセットアップ。初回のみ取得元選択ダイアログを表示。インターフェース仕様書 JVOpen）
  通常データ（option=1）の RACE は提供期間1年間のため、2017年等は取得できない（実機でも戻り値 -1）。
- fromtime = "開始-終了"（YYYYMMDDhhmmss-YYYYMMDDhhmmss）。セットアップ時の FROM タイムはレースの開催日などが対象
  （開発ガイド 3.3.4）。期間を区切って複数回取得するときは「取得終了日に設定した日時を次の FROM タイムに設定する」。
- 実機（2026-09-17）で確認したファイル単位: セットアップデータは開催月ごとに1ファイル（レコード種別ごと）で、
  ファイル名は「種別2字 + VM + YYYYMM99 + 作成日時14桁 + .jvd」（例: RAVM2016129920230808171910.jvd）。
  fromtime の期間はこの YYYYMM99 に対して効く（20161231235959-20170131235959 で2016年12月分が返り、
  20170104235959-20170105235959 は -1）。
  → 開催月ごとに「当月1日000000-翌月1日000000」とし、前回の終了時刻を次の開始時刻に使う。日単位の指定はしない。
- 読み込むレコード種別は RA / SE / HR。蓄積系は1ファイル1レコード種別なので、他のファイルは JVSkip する。
- 中断・再開: 読み終えたファイル名を保存し、再開時は同じパラメータで JVOpen してそのファイルを JVSkip する
  （インターフェース仕様書 JVOpen「セットアップデータの中断・再開」）。
- 保存はファイル単位・一定件数ごとにコミットする。取得範囲外の開催日のレコードが含まれても、公式データとして保存する
  （同じ作成日以上のときだけ上書きするので重複しない）。

データ種別は引数で渡す（既定は RACE）。血統（BLOD）・坂路調教（SLOP）・ウッドチップ調教（WOOD）も、
同じ中断・再開のしくみ（history_backfill_chunks / history_backfill_files）でそのまま取得できる。
blood/調教のセットアップのファイル単位は実機で未確認のため、ファイル名には依存しない作りのままにしてある。
"""

from __future__ import annotations

import shutil
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from keiba_ai import db
from keiba_ai.errors import KeibaAIError
from keiba_ai.history_store import HistoryBatch
from keiba_ai.jvdata import JvDataFormatError, record_type_of
from keiba_ai.jvlink_client import JvLinkSession
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_specs import HISTORY_DATASPEC, HISTORY_RECORD_TYPES, JVOPEN_OPTION_SETUP_NO_DIALOG

HISTORY_SOURCE = "jvlink:RACE:setup"
DEFAULT_BATCH_RECORDS = 5000
DEFAULT_MIN_FREE_MB = 2048
# JRA-VAN Data Lab. の中央競馬データは1986年以降（JV-Data仕様書 特記事項）
EARLIEST_DATE = date(1986, 1, 1)
# WIN5（WF）のセットアップデータは2011年4月以降（JV-Data仕様書「データ種別一覧（3）セットアップデータ」）
WIN5_EARLIEST_DATE = date(2011, 4, 1)
# 提供範囲の説明（plan_chunks の下限日エラーに出す文言）
EARLIEST_PROVISION = "JRA-VAN の提供範囲（1986年以降）"


def setup_source(dataspec: str) -> str:
    """セットアップデータの取得経路名（jv_record_sources.source）。RACE は HISTORY_SOURCE と同じ。"""
    return f"jvlink:{dataspec}:setup"


class DiskSpaceError(KeibaAIError):
    """保存先ドライブの空き容量が下限を下回った。"""


def _next_month(day: date) -> date:
    return (day.replace(day=1) + timedelta(days=32)).replace(day=1)


@dataclass(frozen=True)
class ChunkPlan:
    """開催月1か月分（from_date = 1日、to_date = 末日）。

    fromtime_text を渡した場合は月単位に分けず、その FROM タイムをそのまま使う（血統マスタなど、
    開催日・調教日で分かれないデータ種別のため）。
    """

    from_date: date
    to_date: date
    fromtime_text: str | None = None

    @property
    def fromtime(self) -> str:
        if self.fromtime_text:
            return self.fromtime_text
        return f"{self.from_date:%Y%m}01000000-{_next_month(self.from_date):%Y%m%d}000000"

    @property
    def label(self) -> str:
        return f"{self.from_date:%Y-%m-%d}〜{self.to_date:%Y-%m-%d}"


def plan_chunks(
    from_date: date, to_date: date, *, earliest: date = EARLIEST_DATE, provision: str = EARLIEST_PROVISION
) -> list[ChunkPlan]:
    """開催日の期間を、それを含む開催月ごとに分ける（セットアップデータは月単位のため、月の途中の日付は月全体になる）。

    調教（SLOP / WOOD）は開催日ではなく調教日の期間だが、月単位に分ける点は同じ。
    earliest / provision はデータ種別ごとの提供下限（JV-Data仕様書「データ種別一覧（3）セットアップデータ」）。
    """
    if from_date > to_date:
        raise KeibaAIError(f"開始日 {from_date} が終了日 {to_date} より後です。")
    if from_date < earliest:
        raise KeibaAIError(f"開始日 {from_date} は{provision}より前です。")
    if _next_month(to_date) > date.today().replace(day=1):
        raise KeibaAIError(
            f"終了日 {to_date} の月は、まだセットアップデータ（前月までのデータ）として提供されていません。",
            "過去データは前月までを指定してください。今週のデータは fetch-week / fetch-race を使います。",
        )
    chunks = []
    start = from_date.replace(day=1)
    while start <= to_date:
        chunks.append(ChunkPlan(start, _next_month(start) - timedelta(days=1)))
        start = _next_month(start)
    return chunks


def plan_single_chunk(from_date: date, to_date: date) -> list[ChunkPlan]:
    """期間を分けずに1回の JVOpen で読む計画（血統 BLOD 用）。

    血統は開催日で分かれないため、月ごとに分けても同じファイルを何度も読むだけになる。
    FROM タイムは「開始日000000-終了日000000」の1本だけにする。
    """
    if from_date > to_date:
        raise KeibaAIError(f"開始日 {from_date} が終了日 {to_date} より後です。")
    return [ChunkPlan(from_date, to_date, f"{from_date:%Y%m%d}000000-{to_date:%Y%m%d}000000")]


def races_missing_laps(conn: sqlite3.Connection, from_date: date, to_date: date) -> list[tuple[str, int, int]]:
    """保存済みの成績のうち、ラップがまだ入っていないレースを開催月ごとに数える。

    戻り値は (開催月 YYYY-MM, 成績のあるレース数, ラップ未保存のレース数)。
    ラップ列を足す前に取り込んだ成績は lap_times_raw が NULL のまま（既存行は移行で NULL になる）。
    平地以外（障害競走）はラップが元から設定されないため、空文字で保存済みの行は「取り込み済み」と数える。
    """
    return [
        (str(month), int(races), int(missing))
        for month, races, missing in conn.execute(
            "SELECT substr(ra.race_date, 1, 7), COUNT(*),"
            " SUM(CASE WHEN rr.lap_times_raw IS NULL THEN 1 ELSE 0 END)"
            " FROM jv_races ra JOIN jv_race_results rr ON rr.race_id = ra.race_id"
            " WHERE ra.race_date BETWEEN ? AND ? GROUP BY 1 ORDER BY 1",
            (from_date.isoformat(), to_date.isoformat()),
        )
    ]


def win5_events_by_month(conn: sqlite3.Connection, from_date: date, to_date: date) -> list[tuple[str, int, int]]:
    """保存済みの開催日と WIN5（WF）の取り込み済み件数を開催月ごとに数える。

    戻り値は (開催月 YYYY-MM, 保存済みの開催日数, WIN5 の取り込み済み件数)。
    WIN5 は開催日すべてで行われるわけではない（主に日曜）ので、件数が開催日数より少ないのは正常。
    WF を読む前に取り込んだ月は jv_win5_events が0件のまま（WF ファイルは JVSkip で捨てられていた）。
    """
    return [
        (str(month), int(days), int(saved))
        for month, days, saved in conn.execute(
            "SELECT substr(ra.race_date, 1, 7) AS month, COUNT(DISTINCT ra.race_date),"
            " (SELECT COUNT(*) FROM jv_win5_events w WHERE substr(w.race_date, 1, 7) = substr(ra.race_date, 1, 7))"
            " FROM jv_races ra WHERE ra.race_date BETWEEN ? AND ? GROUP BY 1 ORDER BY 1",
            (from_date.isoformat(), to_date.isoformat()),
        )
    ]


def pedigree_coverage(conn: sqlite3.Connection) -> dict[str, int]:
    """保存済みの血統情報の件数と、出走馬のうち血統がまだ入っていない頭数（DBを読むだけ）。

    戻り値のキー: jv_horse_pedigree / jv_breeding_horses / jv_bloodlines / jv_breeders の件数、
    runner_horses（jv_runners の異なり血統登録番号）、missing_horses（産駒マスタが無い頭数）。
    """
    counts = {
        table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in ("jv_horse_pedigree", "jv_breeding_horses", "jv_bloodlines", "jv_breeders")
    }
    counts["runner_horses"] = int(conn.execute("SELECT COUNT(DISTINCT horse_id) FROM jv_runners").fetchone()[0])
    counts["missing_horses"] = int(
        conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT ru.horse_id FROM jv_runners ru"
            " WHERE NOT EXISTS (SELECT 1 FROM jv_horse_pedigree p WHERE p.horse_id = ru.horse_id))"
        ).fetchone()[0]
    )
    return counts


def training_rows_by_month(
    conn: sqlite3.Connection, table: str, from_date: date, to_date: date
) -> list[tuple[str, int, int]]:
    """保存済みの調教レコードを調教月ごとに数える。戻り値は (調教月 YYYY-MM, レコード数, 異なり馬数)。"""
    if table not in ("jv_training_hanro", "jv_training_wood"):
        raise KeibaAIError(f"調教の表ではありません: {table}")
    return [
        (str(month), int(rows), int(horses))
        for month, rows, horses in conn.execute(
            f"SELECT substr(training_date, 1, 7), COUNT(*), COUNT(DISTINCT horse_id) FROM {table}"
            " WHERE training_date BETWEEN ? AND ? GROUP BY 1 ORDER BY 1",
            (from_date.isoformat(), to_date.isoformat()),
        )
    ]


# ---- 進捗表 ------------------------------------------------------------------------------------------------


def ensure_chunk(
    conn: sqlite3.Connection, plan: ChunkPlan, option: int, dataspec: str = HISTORY_DATASPEC
) -> tuple[int, str]:
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO history_backfill_chunks (dataspec, option, from_date, to_date, fromtime, status)"
            " VALUES (?, ?, ?, ?, ?, 'pending')",
            (dataspec, option, plan.from_date.isoformat(), plan.to_date.isoformat(), plan.fromtime),
        )
    row = conn.execute(
        "SELECT chunk_id, status FROM history_backfill_chunks WHERE dataspec = ? AND option = ? AND from_date = ?"
        " AND to_date = ?",
        (dataspec, option, plan.from_date.isoformat(), plan.to_date.isoformat()),
    ).fetchone()
    return int(row[0]), str(row[1])


def _set_chunk(conn: sqlite3.Connection, chunk_id: int, **values: object) -> None:
    values["updated_at"] = db.now_iso()
    assignments = ", ".join(f"{k} = ?" for k in values)
    with conn:
        conn.execute(f"UPDATE history_backfill_chunks SET {assignments} WHERE chunk_id = ?", (*values.values(), chunk_id))


def _safe_set_chunk(conn: sqlite3.Connection, chunk_id: int, **values: object) -> None:
    """中断処理中の状態更新。ディスク不足などで書けなくても元の例外を優先する（再開地点はファイル単位で残っている）。"""
    try:
        _set_chunk(conn, chunk_id, **values)
    except sqlite3.Error:
        pass


def completed_files(conn: sqlite3.Connection, chunk_id: int) -> set[str]:
    return {r[0] for r in conn.execute("SELECT filename FROM history_backfill_files WHERE chunk_id = ?", (chunk_id,))}


def reset_chunk(conn: sqlite3.Connection, chunk_id: int) -> None:
    with conn:
        conn.execute("DELETE FROM history_backfill_files WHERE chunk_id = ?", (chunk_id,))
        conn.execute("DELETE FROM history_record_errors WHERE chunk_id = ?", (chunk_id,))
        conn.execute(
            "UPDATE history_backfill_chunks SET status = 'pending', files_done = 0, records_read = 0, records_saved = 0,"
            " record_errors = 0, elapsed_seconds = 0, finished_at = NULL, message = NULL WHERE chunk_id = ?",
            (chunk_id,),
        )


# ---- 1チャンクの取得 ---------------------------------------------------------------------------------------


@dataclass
class ChunkResult:
    chunk_id: int
    status: str  # done / no_data / skipped
    files_read: int = 0
    files_skipped_resume: int = 0
    files_skipped_type: int = 0
    records_read: int = 0
    records_saved: int = 0
    record_errors: int = 0
    seconds: float = 0.0
    read_count: int = 0
    download_count: int = 0
    total_read_kb: int | None = None


class _ChunkRunner:
    def __init__(
        self,
        session: JvLinkSession,
        conn: sqlite3.Connection,
        chunk_id: int,
        *,
        db_path: Path,
        min_free_mb: int,
        batch_records: int,
        report: Callable[[str], None],
        dataspec: str = HISTORY_DATASPEC,
        record_types: tuple[str, ...] = HISTORY_RECORD_TYPES,
    ) -> None:
        self.session, self.conn, self.chunk_id = session, conn, chunk_id
        self.db_path, self.min_free_mb, self.batch_records = db_path, min_free_mb, batch_records
        self.report = report
        self.dataspec, self.record_types = dataspec, record_types
        self.batch = HistoryBatch(fetched_at=db.now_iso(), source=setup_source(dataspec))
        self.file_read = 0
        self.file_saved = 0
        self.total_saved = 0  # コミット済みの変更行数（チャンク全体）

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
            changed = self.batch.flush(self.conn)
        self.file_saved += changed
        self.total_saved += changed

    def finish_file(self, filename: str, record_type: str, *, skipped: bool = False) -> None:
        """ファイル1つ分を保存し、完了として記録する（同じトランザクション）。"""
        self.check_disk()
        changed = 0
        with self.conn:
            if self.batch.pending:
                changed = self.batch.flush(self.conn)
            self.conn.execute(
                "INSERT OR REPLACE INTO history_backfill_files (chunk_id, filename, record_type, records_read,"
                " records_saved, skipped, completed_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (self.chunk_id, filename, record_type, self.file_read, self.file_saved + changed, int(skipped), db.now_iso()),
            )
            self.conn.execute(
                "UPDATE history_backfill_chunks SET files_done = files_done + 1, records_read = records_read + ?,"
                " records_saved = records_saved + ?, updated_at = ? WHERE chunk_id = ?",
                (self.file_read, self.file_saved + changed, db.now_iso(), self.chunk_id),
            )
        # コミットできた後にだけ数える（ディスク不足などで失敗した分は数えない）
        self.file_saved += changed
        self.total_saved += changed
        if not skipped:
            self.report(f"      {filename}  {record_type} {self.file_read}件（保存・更新 {self.file_saved}件）")
        self.file_read = 0
        self.file_saved = 0

    def record_error(self, filename: str, data: bytes, exc: JvDataFormatError) -> None:
        race_id_raw = data[11:27].decode("ascii", errors="replace")
        with self.conn:
            self.conn.execute(
                "INSERT INTO history_record_errors (chunk_id, filename, record_type, race_id_raw, message, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (self.chunk_id, filename, record_type_of(data), race_id_raw, exc.message, db.now_iso()),
            )
            self.conn.execute(
                "UPDATE history_backfill_chunks SET record_errors = record_errors + 1 WHERE chunk_id = ?", (self.chunk_id,)
            )

    def run(self, fromtime: str, option: int, result: ChunkResult) -> None:
        done_files = completed_files(self.conn, self.chunk_id)
        opened = self.session.open_stored(self.dataspec, fromtime, option)
        if opened is None:
            result.status = "no_data"
            return
        result.read_count, result.download_count = opened.read_count, opened.download_count
        result.total_read_kb = self.session.total_read_size_kb
        _set_chunk(
            self.conn, self.chunk_id, read_count=opened.read_count, download_count=opened.download_count,
            total_read_kb=result.total_read_kb, last_file_timestamp=opened.last_file_timestamp,
        )
        self.report(
            f"    JVOpen 正常: 読込ファイル {opened.read_count}  ダウンロード {opened.download_count}"
            + (f"  データ量 約{result.total_read_kb:,}KB" if result.total_read_kb else "")
        )
        current: str | None = None
        current_type = ""
        for filename, data in self.session.read_stream():
            if data is None:  # ファイルの終わり（-1）
                if current is not None:
                    self.finish_file(current, current_type)
                    result.files_read += 1
                current = None
                continue
            if filename != current:
                if current is not None:  # -1 を挟まずに次のファイルへ進んだ場合
                    self.finish_file(current, current_type)
                    result.files_read += 1
                current, current_type = filename, record_type_of(data)
                if filename in done_files:
                    self.session.skip_file()
                    result.files_skipped_resume += 1
                    current = None
                    continue
                if current_type not in self.record_types:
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
        result.status = "done"


def run_backfill(
    session: JvLinkSession,
    conn: sqlite3.Connection,
    chunks: list[ChunkPlan],
    *,
    db_path: Path,
    option: int = JVOPEN_OPTION_SETUP_NO_DIALOG,
    redo: bool = False,
    min_free_mb: int = DEFAULT_MIN_FREE_MB,
    batch_records: int = DEFAULT_BATCH_RECORDS,
    report: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
    dataspec: str = HISTORY_DATASPEC,
    record_types: tuple[str, ...] = HISTORY_RECORD_TYPES,
) -> Iterator[ChunkResult]:
    """チャンクを順に取得する。完了済みは飛ばす（redo=True なら取り直す）。

    dataspec / record_types を変えれば、血統（BLOD）や調教（SLOP / WOOD）も同じしくみで取得できる。
    Ctrl+C・JV-Linkのエラー・ディスク不足では、コミット前の分だけを捨て、チャンクを interrupted / failed にして
    例外をそのまま上げる。読み終えたファイルの記録は残るので、同じコマンドで続きから再開できる。
    """
    for plan in chunks:
        chunk_id, status = ensure_chunk(conn, plan, option, dataspec)
        if status == "done" and not redo:
            yield ChunkResult(chunk_id, "skipped")
            continue
        if redo and status == "done":
            reset_chunk(conn, chunk_id)
        resumed = conn.execute("SELECT COUNT(*) FROM history_backfill_files WHERE chunk_id = ?", (chunk_id,)).fetchone()[0]
        report(f"\n  [{plan.label}] fromtime={plan.fromtime}" + (f"（再開: 読込済み {resumed}ファイルを読み飛ばします）" if resumed else ""))
        _set_chunk(conn, chunk_id, status="running", started_at=db.now_iso(), message=None)
        result = ChunkResult(chunk_id, "running")
        runner = _ChunkRunner(
            session, conn, chunk_id, db_path=db_path, min_free_mb=min_free_mb, batch_records=batch_records,
            report=report, dataspec=dataspec, record_types=record_types,
        )
        started = clock()
        try:
            runner.run(plan.fromtime, option, result)
        except KeyboardInterrupt:
            _safe_set_chunk(conn, chunk_id, status="interrupted", message="Ctrl+C で中断")
            raise
        except JvLinkError as exc:
            _safe_set_chunk(conn, chunk_id, status="failed", message=exc.message)
            raise
        except (DiskSpaceError, sqlite3.Error) as exc:
            _safe_set_chunk(conn, chunk_id, status="interrupted", message=str(exc))
            raise
        finally:
            session.close()
            result.seconds = clock() - started
            try:
                with conn:
                    conn.execute(
                        "UPDATE history_backfill_chunks SET elapsed_seconds = elapsed_seconds + ? WHERE chunk_id = ?",
                        (result.seconds, chunk_id),
                    )
            except sqlite3.Error:
                pass
        final_status = "done"
        message = "該当データ無し（JVOpen の戻り値 -1）" if result.status == "no_data" else None
        _set_chunk(conn, chunk_id, status=final_status, finished_at=db.now_iso(), message=message)
        yield result
