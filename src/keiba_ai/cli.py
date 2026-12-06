"""コマンドライン操作。

    python -m keiba_ai import-target data/raw/target_results_201701_all.csv
    python -m keiba_ai audit
    python -m keiba_ai train-baseline [--allow-smoke-test]
    python -m keiba_ai jvlink-check [--online]
    python -m keiba_ai fetch-race --race-key YYYYMMDDJJRR
    python -m keiba_ai fetch-odds --race-key YYYYMMDDJJRR
    python -m keiba_ai fetch-timeseries-odds --race-key YYYYMMDDJJRR
    python -m keiba_ai watch-odds --date YYYYMMDD --interval-seconds 60
    python -m keiba_ai fetch-week
    python -m keiba_ai expected-value --race-key YYYYMMDDJJRR
    python -m keiba_ai fetch-win5 --date YYYYMMDD
    python -m keiba_ai show-win5 --date YYYYMMDD
    python -m keiba_ai backfill-history --from-date YYYYMMDD --to-date YYYYMMDD
    python -m keiba_ai backfill-win5 --from-date YYYYMMDD --to-date YYYYMMDD [--dry-run]
    python -m keiba_ai backfill-pedigree [--dry-run]
    python -m keiba_ai backfill-training --kind hanro|wood|both --from-date YYYYMMDD --to-date YYYYMMDD [--dry-run]
    python -m keiba_ai history-status
    python -m keiba_ai audit-history --from-date YYYYMMDD --to-date YYYYMMDD
    python -m keiba_ai build-features
    python -m keiba_ai train-production
    python -m keiba_ai model-info
    python -m keiba_ai run-final-test
    python -m keiba_ai final-test-report
    python -m keiba_ai predict-win --date YYYYMMDD
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from keiba_ai import db
from keiba_ai.audit import format_report, frame_from_batch, run_audit
from keiba_ai.errors import KeibaAIError
from keiba_ai.dataset_snapshot import add_dataset_snapshot_commands  # 学習・評価に使ったデータセットの pickle 保存
from keiba_ai.forward_commands import add_forward_commands  # v2 HGB の前向き評価（実験・本番未昇格）
from keiba_ai.lgbm_commands import add_lgbm_commands  # v3 LightGBM の学習・評価
from keiba_ai.timepoint_commands import add_timepoint_commands  # 発走30/20/10分前の予測
from keiba_ai.public_export import add_public_commands  # 外部公開用の書き出し（読むだけ）
from keiba_ai.publish_watcher import add_watch_command  # 公開ページの見張り（本番とは別プロセス）
from keiba_ai.win5_commands import add_win5_commands  # WIN5 の早期予想（単勝運用とは別）
from keiba_ai.history_commands import add_history_commands
from keiba_ai.jv_commands import add_jvlink_commands
from keiba_ai.production_commands import add_production_commands
from keiba_ai.production_commands_v2 import add_v2_commands  # jv-features-v2（開発中・本番未昇格）
from keiba_ai.target_csv import TargetCsvProvider


def cmd_import_target(args: argparse.Namespace) -> int:
    provider = TargetCsvProvider(args.csv_path)
    print(f"CSVを読み込んでいます: {provider.path}")
    batch = provider.load()
    for warning in batch.warnings:
        print(f"警告: {warning}")
    print(format_report(run_audit(frame_from_batch(batch)), "取込前の検査（CSV）"))
    print()
    with db.connect(args.db) as conn:
        before = db.table_counts(conn)
        run_id = db.save_batch(conn, batch)
        after = db.table_counts(conn)
    print(f"データベースに保存しました: {args.db}（取込番号 {run_id}）")
    for table in ("races", "runners", "results", "odds_snapshots"):
        added = after[table] - before[table]
        print(f"    {table:<15}: {after[table]:>6}件（今回の増加 {added}件）")
    if after["runners"] == before["runners"] and before["runners"] > 0:
        print("    ※件数が増えていないのは、同じデータが取込済みで上書きされたためです（重複はしません）。")
    print("    ※このCSVには締切前のオッズが無いため、odds_snapshots には保存していません（確定オッズは results に保存）。")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    if not Path(args.db).is_file():
        raise KeibaAIError(
            f"データベースが見つかりません: {args.db}",
            "先に python -m keiba_ai import-target <CSVファイル> を実行してください。",
        )
    with db.connect(args.db) as conn:
        counts = db.table_counts(conn)
        frame = db.load_model_frame(conn)
        runs = conn.execute(
            "SELECT import_run_id, started_at, status, source_file, row_count FROM import_runs ORDER BY import_run_id"
        ).fetchall()
    print(format_report(run_audit(frame), f"データベースの検査（{args.db}）"))
    print()
    print("[テーブル件数]")
    for table, count in counts.items():
        print(f"    {table:<15}: {count}件")
    print("[取込履歴]")
    for run_id, started_at, status, source_file, row_count in runs:
        print(f"    #{run_id} {started_at} {status:<8} {row_count}行 {source_file}")
    return 0


def cmd_train_baseline(args: argparse.Namespace) -> int:
    from keiba_ai.train import format_training_report, run_baseline  # scikit-learnの読込は学習時だけ

    if not Path(args.db).is_file():
        raise KeibaAIError(
            f"データベースが見つかりません: {args.db}",
            "先に python -m keiba_ai import-target <CSVファイル> を実行してください。",
        )
    with db.connect(args.db) as conn:
        frame = db.load_model_frame(conn)
    report = run_baseline(frame, allow_smoke_test=args.allow_smoke_test, models_dir=Path(args.models_dir))
    print(format_training_report(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m keiba_ai", description="競馬予想AI（Phase 3B: 本番用勝率モデル・期待値検証）")
    parser.add_argument("--db", default=str(db.DEFAULT_DB_PATH), help="SQLiteファイル（既定: %(default)s）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_import = sub.add_parser("import-target", help="TARGETの成績CSVを検査してデータベースへ保存する")
    p_import.add_argument("csv_path", help="TARGETから出力したCSV（CP932・52列）")
    p_import.set_defaults(func=cmd_import_target)

    p_audit = sub.add_parser("audit", help="データベースの内容を検査して表示する")
    p_audit.set_defaults(func=cmd_audit)

    p_train = sub.add_parser("train-baseline", help="ロジスティック回帰の勝率モデルを学習・評価する")
    p_train.add_argument(
        "--allow-smoke-test",
        action="store_true",
        help="データ期間が365日未満でも動作確認用として学習する（予想には使えない）",
    )
    p_train.add_argument("--models-dir", default="models", help="モデルの保存先（既定: %(default)s）")
    p_train.set_defaults(func=cmd_train_baseline)

    add_jvlink_commands(sub)
    add_history_commands(sub)
    add_production_commands(sub)
    add_v2_commands(sub)
    add_forward_commands(sub)
    add_lgbm_commands(sub)
    add_timepoint_commands(sub)
    add_win5_commands(sub)
    add_public_commands(sub)
    add_watch_command(sub)
    add_dataset_snapshot_commands(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeibaAIError as exc:
        print(f"\nエラー: {exc.message}", file=sys.stderr)
        if exc.hint:
            print(f"対処: {exc.hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n中断しました。", file=sys.stderr)
        return 130
