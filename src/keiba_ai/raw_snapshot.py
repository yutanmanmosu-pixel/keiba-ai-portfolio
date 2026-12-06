"""JRA/JV-Data の生データ pickle スナップショット。既存の特徴量 pickle（`data/snapshots/v7_features_*.pkl` 等）とは別物。

**目的**: あとから特徴量定義を変更する・リーク監査をやり直す・別モデルを作るときに、SQLite / JV-Link へ再アクセスせず
再構築できるようにする。**特徴量化・正規化・集計はしない。** 各テーブルは、対応する DB の生テーブルにできるだけ
近い形（列名・型・生コードのまま）で保存する。

**未来情報についての約束**: この pickle には確定オッズ・払戻・着順などの「結果」を含む（意図的に含めてよい、と指示されている）。
だからこそ、これは「学習でそのまま使える特徴量」ではない。**特徴量化するときは、必ず対象レースの発走時刻（race_datetime）
より前の行・時点だけを使う PIT/as-of 処理を通すこと。** このモジュール自身は as-of フィルタを一切行わない。

**保存の作り**: 1つの巨大な結合済み DataFrame ではなく、テーブル単位の DataFrame を dict にまとめる形。
メモリを安全にするため、ディスクへは「metadata → 表1 → 表2 → …」の順で複数回 `pickle.dump` する（1テーブルずつ
読んで書いて解放する）。読み込み側の `load_raw_snapshot()` は、この並びを1回の呼び出しで元の
`{"metadata": {...}, "tables": {name: DataFrame, ...}}` に復元するので、呼び出し側はストリーミングを意識しなくてよい。

**含めていないもの**（生の競走データではなく、パイプラインの運用ログ・進捗管理・モデルの出力のため）:
`jv_record_sources`（8000万行超の来歴ログ）・`jv_fetch_log`・`import_runs`・`history_backfill_*`・`current_results_*`・
`timepoint_runs`・`timepoint_predictions`（モデル出力）・`win_predictions`（旧モデル出力）・`umaren_predictions`
（前向き記録の予測・別途 forward 記録として保存済み）・`umaren_forward_runs`・`umaren_settlements`・WIN5関連。

**PII・秘密情報**: 対象テーブルはすべて JRA が公表する競走・血統・調教データで、APIキー・Cookie・トークン・
パスワード・.env・ローカルの個人情報は含まれない（このプロジェクトの DB スキーマにそもそも保存していない）。
"""

from __future__ import annotations

import hashlib
import pickle
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from keiba_ai import db
from keiba_ai.expected_value import JST

FORMAT_VERSION = "1.0"
DEFAULT_MAIN_DB = Path(db.DEFAULT_DB_PATH)
DEFAULT_UMAREN_DB = Path("data") / "umaren" / "umaren_research.db"
DEFAULT_OUT_DIR = Path("data") / "snapshots"
HASH_CHUNK_BYTES = 16 * 1024 * 1024

# 日付範囲の要約に使う列（この優先順で最初に見つかった列を「この表の日付」として報告する。値そのものは変えない）
DATE_CANDIDATES: tuple[str, ...] = ("race_date", "training_date", "birth_date", "announced_at", "official_timestamp",
                                    "record_created_date", "attempted_at", "fetched_at")


@dataclass(frozen=True)
class TableSpec:
    key: str          # pickle 内のキー名
    source: str        # "main" | "umaren"
    table: str          # DB 上のテーブル名
    note: str = ""


# 含めるテーブル。key は pickle 内の名前、source はどちらの DB か、table は実テーブル名。
TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec("races", "main", "jv_races", "レース詳細（JV-Data 2.）。data_kubun=9 が中止、条件コードに新馬等の判定材料"),
    TableSpec("runners", "main", "jv_runners", "出走馬（JV-Data 3.）。騎手・調教師の名前とコードもここに含む（別マスタ表はない）"),
    TableSpec("race_results", "main", "jv_race_results", "レース成績（天候・馬場状態・ラップ）"),
    TableSpec("runner_results", "main", "jv_runner_results", "馬ごとの成績（着順・コーナー通過順・上がり3F 等）"),
    TableSpec("horse_weights", "main", "jv_horse_weights", "馬体重（速報）"),
    TableSpec("win_odds_snapshots", "main", "odds_snapshots", "単勝オッズの時系列（取得のたびに追記）"),
    TableSpec("win_odds_timepoint", "main", "timepoint_odds", "本番 run-timepoints が保存した時点オッズ（30/20/10/5分前）"),
    TableSpec("win_odds_final", "main", "jv_final_win_odds", "確定単勝オッズ・人気"),
    TableSpec("payouts", "main", "jv_payouts", "単勝払戻"),
    TableSpec("payout_races", "main", "jv_payout_races", "レース単位の払戻情報（不成立・特払・返還フラグ＝取消の記録）"),
    TableSpec("pedigree", "main", "jv_horse_pedigree", "血統（SK 産駒。5代血統の登録番号）"),
    TableSpec("breeding_horses", "main", "jv_breeding_horses", "繁殖馬（HN）"),
    TableSpec("bloodlines", "main", "jv_bloodlines", "系統（BT）"),
    TableSpec("breeders", "main", "jv_breeders", "生産者（BR）"),
    TableSpec("training_hanro", "main", "jv_training_hanro", "坂路調教（SLOP/HC）"),
    TableSpec("training_wood", "main", "jv_training_wood", "ウッドチップ調教（WOOD/WC）"),
    TableSpec("track_condition_announcements", "main", "jv_track_condition_announcements", "馬場状態の発表"),
    TableSpec("track_condition_observations", "main", "jv_track_condition_observations", "馬場状態の観測（発表との対応）"),
    TableSpec("track_condition_fetches", "main", "jv_track_condition_fetches", "馬場状態の取得履歴"),
    TableSpec("umaren_final_odds_raw", "main", "umaren_final_odds", "馬連の確定オッズ（前向き記録の結果側。精算が進むと増える）"),
    TableSpec("umaren_payouts_raw", "main", "umaren_payouts", "馬連の払戻（前向き記録の結果側）"),
    TableSpec("legacy_races", "main", "races", "旧スキーマ（TARGET CSV 由来）のレース表。jv_races とは別系統"),
    TableSpec("legacy_runners", "main", "runners", "旧スキーマの出走馬表"),
    TableSpec("legacy_results", "main", "results", "旧スキーマの成績表"),
    TableSpec("umaren_odds_timepoint", "umaren", "quinella_snapshots", "馬連の時点オッズ（30/20/10/5分前・確定。組ごとのJSON）"),
    TableSpec("umaren_odds_progress", "umaren", "quinella_progress", "馬連時点オッズの取り込み進捗（レースごとの取得済み時点）"),
)

# 明示的に含めない（運用ログ・進捗・モデル出力）。理由をここにまとめる（メタデータにも書き出す）
EXCLUDED_TABLES: dict[str, str] = {
    "jv_record_sources": "由来ログ（8000万行超）。生の競走データではない",
    "jv_fetch_log": "JV-Link 取得履歴（運用ログ）",
    "import_runs": "取込み実行のログ",
    "current_results_files": "現在成績取込みの進捗管理",
    "current_results_imports": "現在成績取込みの実行ログ",
    "current_results_record_errors": "取込みエラーログ",
    "current_results_unconfirmed": "未確定レコードの一時管理",
    "history_backfill_chunks": "過去データ取込みの進捗管理",
    "history_backfill_files": "過去データ取込みのファイル単位ログ",
    "history_record_errors": "取込みエラーログ",
    "timepoint_runs": "本番 run-timepoints の実行スケジュール管理（値そのものは持たない）",
    "timepoint_predictions": "モデルの予測結果（生データではない）",
    "win_predictions": "旧モデル（v1/v2）の予測結果",
    "umaren_predictions": "馬連の前向き記録の予測（別に forward 記録として保存済み・モデル出力）",
    "umaren_forward_runs": "馬連前向き記録の実行ログ",
    "umaren_settlements": "馬連前向き記録の精算状況（進捗フラグ）",
    "win5_events": "WIN5（今回の対象外）", "win5_races": "WIN5（今回の対象外）", "win5_payouts": "WIN5（今回の対象外）",
    "win5_predictions": "WIN5 予測（モデル出力）", "win5_prediction_legs": "WIN5 予測（モデル出力）",
    "win5_prediction_horses": "WIN5 予測（モデル出力）",
}


def _sha256_file(path: Path, chunk_size: int = HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _primary_key(conn: sqlite3.Connection, table: str) -> list[str]:
    rows = sorted((r[5], r[1]) for r in conn.execute(f'PRAGMA table_info("{table}")') if r[5] > 0)
    return [name for _, name in rows]


def _column_names(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]


def _row_count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])


def _date_column(columns: list[str]) -> str | None:
    for candidate in DATE_CANDIDATES:
        if candidate in columns:
            return candidate
    return None


def _date_range(conn: sqlite3.Connection, table: str, column: str | None) -> dict[str, str | None] | None:
    if column is None:
        return None
    row = conn.execute(f'SELECT MIN("{column}"), MAX("{column}") FROM "{table}" WHERE "{column}" IS NOT NULL').fetchone()
    return {"column": column, "min": row[0], "max": row[1]}


def _schema_fingerprint(main_conn: sqlite3.Connection, umaren_conn: sqlite3.Connection | None,
                        specs: tuple[TableSpec, ...]) -> str:
    """含めたテーブルの CREATE TABLE 文をまとめた sha256。このプロジェクトに DB のバージョン番号は無いので、
    スキーマそのものの指紋を「schema version」として使う（列が増減すれば必ず変わる）。"""
    statements = []
    for spec in specs:
        conn = main_conn if spec.source == "main" else umaren_conn
        if conn is None:
            continue
        row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (spec.table,)).fetchone()
        statements.append(f"-- {spec.source}:{spec.table}\n{row[0] if row else ''}")
    return hashlib.sha256("\n".join(sorted(statements)).encode("utf-8")).hexdigest()


def _open_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def build_metadata(main_db: Path, umaren_db: Path | None, specs: tuple[TableSpec, ...] = TABLE_SPECS,
                   *, created_at: datetime | None = None) -> dict[str, object]:
    """メタデータだけを組み立てる（行数は COUNT(*) だけで、表そのものは読まない。軽い）。"""
    created_at = created_at or datetime.now(JST)
    main_conn = _open_readonly(main_db)
    umaren_conn = _open_readonly(umaren_db) if umaren_db and umaren_db.is_file() else None
    try:
        tables: dict[str, dict[str, object]] = {}
        row_counts: dict[str, int] = {}
        column_counts: dict[str, int] = {}
        for spec in specs:
            conn = main_conn if spec.source == "main" else umaren_conn
            if conn is None:
                continue
            columns = _column_names(conn, spec.table)
            entry = {"source_db": spec.source, "source_table": spec.table, "note": spec.note,
                     "rows": _row_count(conn, spec.table), "columns": len(columns), "column_names": columns,
                     "primary_key": _primary_key(conn, spec.table)}
            date_col = _date_column(columns)
            entry["date_range"] = _date_range(conn, spec.table, date_col)
            tables[spec.key] = entry
            row_counts[spec.key] = entry["rows"]
            column_counts[spec.key] = entry["columns"]
        overall_dates = tables.get("races", {}).get("date_range")
        main_stat = main_db.stat()
        source: dict[str, object] = {
            "main_db_path": str(main_db), "main_db_size_bytes": main_stat.st_size,
            "main_db_mtime": datetime.fromtimestamp(main_stat.st_mtime, tz=JST).isoformat(timespec="seconds"),
            "main_db_sha256": None,  # build_snapshot が別途埋める（ハッシュは重いのでメタデータ単体生成では省略できる）
        }
        if umaren_conn is not None:
            umaren_stat = umaren_db.stat()  # type: ignore[union-attr]
            source["umaren_db_path"] = str(umaren_db)
            source["umaren_db_size_bytes"] = umaren_stat.st_size
            source["umaren_db_mtime"] = datetime.fromtimestamp(umaren_stat.st_mtime, tz=JST).isoformat(timespec="seconds")
            source["umaren_db_sha256"] = None
        else:
            source["umaren_db_path"] = None
        return {
            "snapshot_format_version": FORMAT_VERSION,
            "created_at": created_at.isoformat(timespec="seconds"),
            "source": source,
            "schema_version": _schema_fingerprint(main_conn, umaren_conn, specs),
            "date_range": overall_dates,
            "row_counts": row_counts,
            "column_counts": column_counts,
            "tables": tables,
            "tables_order": [s.key for s in specs if (main_conn if s.source == "main" else umaren_conn) is not None],
            "excluded_tables": dict(EXCLUDED_TABLES),
            "notes": [
                "特徴量化・正規化・集計はしていない。各表はDBの生テーブルにできるだけ近い形。",
                "確定オッズ・払戻・着順など未来の結果を含む。特徴量生成時は race_datetime 以前だけを使う PIT/as-of 処理を必ず通すこと。",
                "騎手・調教師の情報は別マスタ表ではなく runners（jv_runners）に列として含まれる（このDBにマスタ表は無い）。",
                "レースの中止・取消は races（jv_races.data_kubun='9' 等の条件コード）と payout_races（返還フラグ）で判定できる。",
                "APIキー・Cookie・トークン・パスワード・.env・ローカルの個人情報は、対象テーブルのいずれにも保存されていない。",
            ],
        }
    finally:
        main_conn.close()
        if umaren_conn is not None:
            umaren_conn.close()


def build_snapshot(out_path: str | Path, *, main_db: str | Path = DEFAULT_MAIN_DB,
                   umaren_db: str | Path | None = DEFAULT_UMAREN_DB, specs: tuple[TableSpec, ...] = TABLE_SPECS,
                   log=print) -> dict[str, object]:
    """raw pickle を作る。1テーブルずつ読んで書いて解放する（すべてを同時にメモリへ乗せない）。

    ファイルの並び: metadata → 表1 → 表2 → …（tables_order の順）。`load_raw_snapshot()` で1回の呼び出しに戻せる。
    本番DBは読取り専用で開く（PRAGMA query_only=ON）。書き込みは一切しない。
    """
    main_db, umaren_db = Path(main_db), Path(umaren_db) if umaren_db else None
    if umaren_db is not None and not umaren_db.is_file():
        log(f"馬連の研究DBが見つかりません（{umaren_db}）。馬連の時点オッズは含めずに続けます。")
        umaren_db = None
    started = time.perf_counter()
    log("メタデータ（行数・列・日付範囲）を集計します（表そのものはまだ読みません）…")
    metadata = build_metadata(main_db, umaren_db, specs)
    log(f"  ハッシュを計算します（本番DB {metadata['source']['main_db_size_bytes'] / 1e9:.2f}GB。時間がかかります）…")
    metadata["source"]["main_db_sha256"] = _sha256_file(main_db)
    if umaren_db is not None:
        metadata["source"]["umaren_db_sha256"] = _sha256_file(umaren_db)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    main_conn = _open_readonly(main_db)
    umaren_conn = _open_readonly(umaren_db) if umaren_db is not None else None
    try:
        with open(out_path, "wb") as handle:
            pickle.dump(metadata, handle, protocol=pickle.HIGHEST_PROTOCOL)
            for spec in specs:
                conn = main_conn if spec.source == "main" else umaren_conn
                if conn is None:
                    continue
                t0 = time.perf_counter()
                frame = pd.read_sql_query(f'SELECT * FROM "{spec.table}"', conn)
                pickle.dump(frame, handle, protocol=pickle.HIGHEST_PROTOCOL)
                mb = frame.memory_usage(deep=True).sum() / 1e6
                log(f"  {spec.key:32s} ({spec.source}:{spec.table}) {len(frame):>9,}行 {frame.shape[1]:>2}列  "
                    f"{mb:>8.1f}MB  {time.perf_counter() - t0:>5.1f}秒")
                del frame
    finally:
        main_conn.close()
        if umaren_conn is not None:
            umaren_conn.close()
    metadata["file_size_bytes"] = out_path.stat().st_size
    metadata["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    log(f"完了: {out_path}（{metadata['file_size_bytes'] / 1e9:.2f}GB、{metadata['elapsed_seconds']:.0f}秒）")
    return metadata


def load_raw_snapshot(path: str | Path, *, only: list[str] | None = None) -> dict[str, object]:
    """build_snapshot() が作った pickle を読む。`only` を指定すると、その表だけ読み込む（他は読み飛ばす。速い）。"""
    path = Path(path)
    with open(path, "rb") as handle:
        metadata = pickle.load(handle)
        tables: dict[str, pd.DataFrame] = {}
        for key in metadata["tables_order"]:
            if only is not None and key not in only:
                pickle.load(handle)  # 読み飛ばす（バイト列はスキップできないため、デシリアライズはするが保持しない）
                continue
            tables[key] = pickle.load(handle)
    return {"metadata": metadata, "tables": tables}


def peek_metadata(path: str | Path) -> dict[str, object]:
    """先頭の metadata だけを読む（表は一切読まない。一瞬で終わる）。"""
    with open(Path(path), "rb") as handle:
        return pickle.load(handle)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="JRA/JV-Data の生データ pickle スナップショットを作る（既存の特徴量pickleとは別）")
    parser.add_argument("--out", default=None, help=f"出力先（既定: {DEFAULT_OUT_DIR}/raw_jra_YYYYMMDD.pkl）")
    parser.add_argument("--main-db", default=str(DEFAULT_MAIN_DB))
    parser.add_argument("--umaren-db", default=str(DEFAULT_UMAREN_DB))
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else DEFAULT_OUT_DIR / f"raw_jra_{datetime.now(JST):%Y%m%d}.pkl"
    build_snapshot(out, main_db=args.main_db, umaren_db=args.umaren_db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
