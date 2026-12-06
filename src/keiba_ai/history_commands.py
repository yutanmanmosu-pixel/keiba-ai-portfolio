"""過去データ取得（Phase 3A）のコマンド。"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import date
from pathlib import Path

from keiba_ai import db, jv_commands
from keiba_ai.errors import KeibaAIError
from keiba_ai.history_audit import compare_with_target, format_history_audit, format_target_comparison, run_history_audit
from keiba_ai.history_backfill import (
    DEFAULT_BATCH_RECORDS,
    DEFAULT_MIN_FREE_MB,
    WIN5_EARLIEST_DATE,
    ChunkPlan,
    DiskSpaceError,
    pedigree_coverage,
    plan_chunks,
    plan_single_chunk,
    races_missing_laps,
    run_backfill,
    training_rows_by_month,
    win5_events_by_month,
)
from keiba_ai.jvlink_client import JvLinkSession
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_specs import (
    HISTORY_DATASPEC,
    HISTORY_RECORD_TYPES,
    PEDIGREE_SPEC,
    TRAINING_SPECS,
    BackfillSpec,
    parse_date_key,
)

STATUS_LABELS = {
    "pending": "未取得",
    "running": "取得中（前回が異常終了した可能性）",
    "interrupted": "中断",
    "failed": "失敗",
    "done": "完了",
}


def open_history_session() -> JvLinkSession:
    """ダウンロード進捗を表示するセッション。テストで差し替える。"""
    last_shown = {"value": -1}

    def progress(done: int, total: int) -> None:
        # 10%刻みと完了時だけ表示する
        step = max(1, total // 10)
        if done == total or done // step != last_shown["value"] // step:
            last_shown["value"] = done
            print(f"    ダウンロード {done}/{total} ファイル")

    return jv_commands.open_session(download_timeout_seconds=900.0, download_progress=progress)


def _date_range(args: argparse.Namespace) -> tuple[date, date]:
    return parse_date_key(args.from_date), parse_date_key(args.to_date)


def _resume_hint(args: argparse.Namespace, command: str = "backfill-history") -> str:
    options = ""
    if getattr(args, "kind", None):
        options += f" --kind {args.kind}"
    if getattr(args, "from_date", None) and getattr(args, "to_date", None):
        options += f" --from-date {args.from_date} --to-date {args.to_date}"
    return (
        f"同じコマンド（python -m keiba_ai {command}{options}）を"
        "再実行すると、読み終えたファイルを飛ばして続きから取得します。進捗は python -m keiba_ai history-status で確認できます。"
    )


def cmd_backfill_history(args: argparse.Namespace) -> int:
    from_date, to_date = _date_range(args)
    chunks = plan_chunks(from_date, to_date)
    print(
        f"過去データを取得します: 開催月 {chunks[0].from_date:%Y-%m} 〜 {chunks[-1].from_date:%Y-%m}"
        f"（{len(chunks)}か月分、JVOpen RACE option=4 セットアップデータ）"
    )
    if from_date != chunks[0].from_date or to_date != chunks[-1].to_date:
        print("  ※セットアップデータは開催月単位で提供されるため、指定日を含む月全体を取得します。")
    print("  保存対象: RA（レース詳細）/ SE（馬毎レース情報）/ HR（払戻）/ WF（重勝式 WIN5）。"
          "他のレコード種別は JVSkip します。")
    print("  Ctrl+C で止めても、読み終えたファイルまでは保存され、同じコマンドで続きから再開できます。")
    if args.dry_run:
        for chunk in chunks:
            print(f"    {chunk.label}  fromtime={chunk.fromtime}")
        return 0
    return _execute_backfill(args, chunks, redo=args.redo, command="backfill-history")


def _execute_backfill(
    args: argparse.Namespace,
    chunks: list[ChunkPlan],
    *,
    redo: bool,
    command: str,
    dataspec: str = HISTORY_DATASPEC,
    record_types: tuple[str, ...] = HISTORY_RECORD_TYPES,
    next_step: str | None = None,
    option: int | None = None,
) -> int:
    """JVOpen のセットアップデータの取得を実行して結果を表示する（backfill-* 共通）。

    option を省略すると従来どおりセットアップ（option=4）。差分データ（BLDN など）は option=1 を渡す。

    dataspec / record_types を変えれば、血統（BLOD）や調教（SLOP / WOOD）も同じ経路で取得できる。
    """
    db_path = Path(args.db)
    totals = {"read": 0, "saved": 0, "errors": 0, "seconds": 0.0, "kb": 0}
    try:
        with db.connect(db_path) as conn, open_history_session() as session:
            for result in run_backfill(
                session, conn, chunks, db_path=db_path, redo=redo, min_free_mb=args.min_free_mb,
                batch_records=args.batch_records, dataspec=dataspec, record_types=record_types,
                **({} if option is None else {"option": option}),
            ):
                if result.status == "skipped":
                    continue
                totals["read"] += result.records_read
                totals["saved"] += result.records_saved
                totals["errors"] += result.record_errors
                totals["seconds"] += result.seconds
                totals["kb"] += result.total_read_kb or 0
                if result.status == "no_data":
                    print("    該当データ無し（JVOpen の戻り値 -1）")
                else:
                    print(
                        f"    完了: {result.files_read}ファイル（種別外で読み飛ばし {result.files_skipped_type}、"
                        f"再開で読み飛ばし {result.files_skipped_resume}）  {result.records_read}レコード  "
                        f"形式エラー {result.record_errors}  {result.seconds:.0f}秒"
                    )
    except KeyboardInterrupt:
        print("\nCtrl+C を受け付けました。コミット前の分だけを取り消し、JVClose と COM の解放をしました。")
        print(f"  {_resume_hint(args, command)}")
        return 130
    except JvLinkError as exc:
        raise KeibaAIError(exc.message, f"{exc.hint} {_resume_hint(args, command)}".strip()) from exc
    except DiskSpaceError as exc:
        raise KeibaAIError(exc.message, f"{exc.hint} {_resume_hint(args, command)}") from exc
    except sqlite3.OperationalError as exc:
        raise KeibaAIError(
            f"データベースへの書き込みに失敗しました: {exc}",
            f"ディスクの空き容量やファイルの使用状況を確認してください。{_resume_hint(args, command)}",
        ) from exc
    print(
        f"\n取得完了: {totals['read']}レコード読込、保存・更新 {totals['saved']}行、形式エラー {totals['errors']}件、"
        f"{totals['seconds']:.0f}秒" + (f"、JV-Linkデータ量 約{totals['kb']:,}KB" if totals["kb"] else "")
    )
    print(next_step or f"次に品質監査: python -m keiba_ai audit-history --from-date {args.from_date} --to-date {args.to_date}")
    return 0


def cmd_backfill_laps(args: argparse.Namespace) -> int:
    """既に取り込んだ期間の RA を読み直して、ラップ関連項目（RA 項番52〜57）を埋める。

    取得方式は backfill-history と同じ（JVOpen RACE option=4 セットアップデータ）。新しい取得方式は作らない。
    ラップ列を足す前に取り込んだ月は history_backfill_chunks が done のため、常に redo（読み直し）で実行する。
    保存は既存の更新規則どおりで、内容が変わる行（＝ラップが空だった行）だけが更新される。
    """
    from_date, to_date = _date_range(args)
    chunks = plan_chunks(from_date, to_date)
    print(
        f"ラップタイムを取り込みます: 開催月 {chunks[0].from_date:%Y-%m} 〜 {chunks[-1].from_date:%Y-%m}"
        f"（{len(chunks)}か月分、backfill-history と同じ JVOpen RACE option=4 セットアップデータを読み直します）"
    )
    print("  保存先: jv_race_results のラップ列（lap_times_raw / lap_count / 前後3F・4F）。RA 項番52〜57。")
    print("  読み直しなので、既に完了している月も対象になります（同じ内容の行は更新しません）。")
    db_path = Path(args.db)
    if not db_path.is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    with db.connect(db_path) as conn:
        months = races_missing_laps(conn, chunks[0].from_date, chunks[-1].to_date)
    total_races = sum(races for _, races, _ in months)
    total_missing = sum(missing for _, _, missing in months)
    print("\n[対象]（保存済みの成績のうち、ラップがまだ入っていないレース）")
    if not months:
        print("  この期間に保存済みの成績はありません。先に backfill-history を実行してください。")
    for month, races, missing in months:
        print(f"  {month}  成績のあるレース {races:>5}  ラップ未保存 {missing:>5}")
    print(f"  合計: {total_missing} / {total_races} レース")
    if args.dry_run:
        for chunk in chunks:
            print(f"    {chunk.label}  fromtime={chunk.fromtime}")
        return 0
    return _execute_backfill(args, chunks, redo=True, command="backfill-laps")


def cmd_backfill_win5(args: argparse.Namespace) -> int:
    """既に取り込んだ期間の WF（30.重勝式(WIN5)）を読み直して、WIN5 の対象5レース・払戻を取り込む。

    取得方式は backfill-history と同じ（JVOpen RACE option=4 セットアップデータ）。新しい取得方式は作らない。
    WF を読む前に取り込んだ月は history_backfill_chunks が done で、WF ファイルは JVSkip で捨てられているため、
    backfill-laps と同じく常に redo（読み直し）で実行する。RA / SE / HR は同じ内容なら更新されない。
    """
    from_date, to_date = _date_range(args)
    chunks = plan_chunks(from_date, to_date)
    print(
        f"WIN5（重勝式）を取り込みます: 開催月 {chunks[0].from_date:%Y-%m} 〜 {chunks[-1].from_date:%Y-%m}"
        f"（{len(chunks)}か月分、backfill-history と同じ JVOpen RACE option=4 セットアップデータを読み直します）"
    )
    print("  保存先: jv_win5_events / jv_win5_races（対象5レース）/ jv_win5_payouts（組番・払戻金・的中票数）。"
          "JV-Data仕様書 30.重勝式(WIN5)。")
    print("  読み直しなので、既に完了している月も対象になります（同じ内容の行は更新しません）。")
    if chunks[0].from_date < WIN5_EARLIEST_DATE:
        print(f"  ※WIN5 の提供は {WIN5_EARLIEST_DATE:%Y-%m} 以降です。それ以前の月には WF ファイルがありません。")
    db_path = Path(args.db)
    if not db_path.is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    with db.connect(db_path) as conn:
        months = win5_events_by_month(conn, chunks[0].from_date, chunks[-1].to_date)
    total_days = sum(days for _, days, _ in months)
    total_saved = sum(saved for _, _, saved in months)
    print("\n[対象]（保存済みの開催日と、取り込み済みの WIN5 の件数）")
    if not months:
        print("  この期間に保存済みのレースはありません。先に backfill-history を実行してください。")
    for month, days, saved in months:
        print(f"  {month}  開催日 {days:>3}  WIN5 取り込み済み {saved:>3}")
    print(f"  合計: 開催日 {total_days}  WIN5 取り込み済み {total_saved}（WIN5 は主に日曜のみのため開催日数より少なくなります）")
    if args.dry_run:
        for chunk in chunks:
            print(f"    {chunk.label}  fromtime={chunk.fromtime}")
        return 0
    return _execute_backfill(args, chunks, redo=True, command="backfill-win5")


# ---- 血統（BLOD）と調教（SLOP / WOOD） ---------------------------------------------------------------------


def cmd_backfill_pedigree(args: argparse.Namespace) -> int:
    """血統（BLOD: SK 産駒マスタ / HN 繁殖馬マスタ / BT 系統情報 / BR 生産者マスタ）を取り込む。

    血統は開催日で分かれないので、期間を月に分けず1回の JVOpen（option=4 セットアップ）で読む。
    競走馬マスタ（UM）は取り込まない（賞金・着回数などが書き換わる可変マスタで、過去レースに使うと未来情報になる）。
    """
    spec = PEDIGREE_SPEC
    to_date = date.today()
    chunks = plan_single_chunk(spec.earliest, to_date)
    print(
        f"{spec.label}を取り込みます: {spec.earliest:%Y-%m-%d} 〜 {to_date:%Y-%m-%d}"
        f"（JVOpen {spec.dataspec} option=4 セットアップデータ、1回の JVOpen で読みます）"
    )
    print("  保存対象: SK（産駒マスタ→jv_horse_pedigree）/ HN（繁殖馬マスタ→jv_breeding_horses）/ "
          "BT（系統情報→jv_bloodlines）/ BR（生産者マスタ→jv_breeders）。他のレコード種別は JVSkip します。")
    print(f"  ※{spec.note}")
    print("  ※BR（生産者マスタ）は公式には DIFF で提供されるため、BLOD に含まれなければ取り込まれません。")
    print("  Ctrl+C で止めても、読み終えたファイルまでは保存され、同じコマンドで続きから再開できます。")
    db_path = Path(args.db)
    if db_path.is_file():
        with db.connect(db_path) as conn:
            counts = pedigree_coverage(conn)
        print("\n[対象]（保存済みの血統情報と、出走馬のうち産駒マスタがまだ無い頭数）")
        for table in ("jv_horse_pedigree", "jv_breeding_horses", "jv_bloodlines", "jv_breeders"):
            print(f"  {table:<20}: {counts[table]:>8}")
        print(f"  出走馬（異なり血統登録番号）: {counts['runner_horses']}  うち血統が未取得: {counts['missing_horses']}")
    elif args.dry_run:
        print(f"\n[対象] データベースがまだありません: {args.db}")
    if args.dry_run:
        for chunk in chunks:
            print(f"    {chunk.label}  fromtime={chunk.fromtime}")
        return 0
    return _execute_backfill(
        args, chunks, redo=args.redo, command="backfill-pedigree",
        dataspec=spec.dataspec, record_types=spec.record_types,
        next_step="次に確認: python -m keiba_ai backfill-pedigree --dry-run（取り込み済みの件数を表示します）",
    )


# 血統の差分データ。BLOD のセットアップは 2023-07-31 分で終わっており、それ以降に登録された馬
# （2023年生まれ以降）の産駒マスタは BLDN（血統情報の差分）から取り込む。
PEDIGREE_UPDATE_DATASPEC = "BLDN"
PEDIGREE_UPDATE_DEFAULT_FROM = date(2023, 8, 1)


def cmd_update_pedigree(args: argparse.Namespace) -> int:
    """血統（SK 産駒マスタ・HN 繁殖馬マスタ・BT 系統・BR 生産者）の差分を取り込む。

    保存先と更新規則は backfill-pedigree と同じ（データ作成年月日が同じか新しいときだけ反映。競走馬マスタ UM は取り込まない）。
    再開できる（読み終えたファイルは飛ばす）。
    """
    from keiba_ai.jvlink_specs import JVOPEN_OPTION_NORMAL

    from_date = parse_date_key(args.from_date) if args.from_date else PEDIGREE_UPDATE_DEFAULT_FROM
    to_date = date.today()
    chunks = plan_single_chunk(from_date, to_date)
    print(f"血統の差分を取り込みます: {from_date:%Y-%m-%d} 〜 {to_date:%Y-%m-%d}"
          f"（JVOpen {PEDIGREE_UPDATE_DATASPEC} option=1 通常データ）")
    print("  保存対象: SK（産駒マスタ）/ HN（繁殖馬マスタ）/ BT（系統情報）/ BR（生産者マスタ）。UM は取り込みません。")
    db_path = Path(args.db)
    if db_path.is_file():
        with db.connect(db_path) as conn:
            counts = pedigree_coverage(conn)
        print(f"\n[いまの状態] 産駒マスタ {counts['jv_horse_pedigree']:,}件 / 出走馬 {counts['runner_horses']}頭のうち"
              f"血統が未取得 {counts['missing_horses']}頭")
    if args.dry_run:
        for chunk in chunks:
            print(f"    {chunk.label}  fromtime={chunk.fromtime}")
        return 0
    return _execute_backfill(
        args, chunks, redo=args.redo, command="update-pedigree",
        dataspec=PEDIGREE_UPDATE_DATASPEC, record_types=PEDIGREE_SPEC.record_types, option=JVOPEN_OPTION_NORMAL,
        next_step="次に確認: python -m keiba_ai update-pedigree --dry-run（取り込み後の未取得の頭数を表示します）",
    )


def _training_kinds(kind: str) -> list[BackfillSpec]:
    if kind == "both":
        return [TRAINING_SPECS["hanro"], TRAINING_SPECS["wood"]]
    return [TRAINING_SPECS[kind]]


def cmd_backfill_training(args: argparse.Namespace) -> int:
    """調教（SLOP: HC 坂路 / WOOD: WC ウッドチップ）を調教月ごとに取り込む。

    取得のしくみは backfill-history と同じ（JVOpen option=4 セットアップデータ、ファイル単位で中断・再開）。
    JV-Data に併せ馬・先着/遅れ・最終追い切りの区分は無く、入っているのは時計と日付だけ。
    """
    from_date, to_date = _date_range(args)
    db_path = Path(args.db)
    # 提供範囲の検査は取得を始める前にまとめて行う（--kind both で片方だけ取り込んで止まらないように）
    planned = [
        (spec, plan_chunks(
            from_date, to_date, earliest=spec.earliest,
            provision=f"{spec.label}（{spec.dataspec}）の提供範囲（{spec.earliest} 以降）",
        ))
        for spec in _training_kinds(args.kind)
    ]
    for spec, chunks in planned:
        print(
            f"\n{spec.label}を取り込みます: 調教月 {chunks[0].from_date:%Y-%m} 〜 {chunks[-1].from_date:%Y-%m}"
            f"（{len(chunks)}か月分、JVOpen {spec.dataspec} option=4 セットアップデータ）"
        )
        print(f"  保存先: {spec.table}（トレセン区分・調教年月日・調教時刻・血統登録番号がキー）。"
              f"読むレコード種別: {' / '.join(spec.record_types)}。他は JVSkip します。")
        print(f"  ※{spec.note}")
        print("  ※測定不良（0000 / 000）は欠損として保存します" +
              ("。上限超過（9999 / 999）も欠損にします。" if spec.kind == "wood" else "。"))
        if not db_path.is_file():
            if not args.dry_run:
                raise KeibaAIError(f"データベースが見つかりません: {args.db}")
            print(f"  [対象] データベースがまだありません: {args.db}")
        else:
            with db.connect(db_path) as conn:
                months = training_rows_by_month(conn, spec.table, chunks[0].from_date, chunks[-1].to_date)
            print("\n  [対象]（保存済みの調教レコード）")
            if not months:
                print("    この期間の調教はまだ1件も入っていません。")
            for month, rows, horses in months:
                print(f"    {month}  レコード {rows:>7}  異なり馬 {horses:>6}")
            print(f"    合計: {sum(r for _, r, _ in months)}レコード")
        if args.dry_run:
            for chunk in chunks:
                print(f"    {chunk.label}  fromtime={chunk.fromtime}")
            continue
        code = _execute_backfill(
            args, chunks, redo=args.redo, command="backfill-training",
            dataspec=spec.dataspec, record_types=spec.record_types,
            next_step=(f"次に確認: python -m keiba_ai backfill-training --kind {spec.kind} "
                       f"--from-date {args.from_date} --to-date {args.to_date} --dry-run"),
        )
        if code != 0:
            return code
    return 0


def _current_resume_hint(args: argparse.Namespace) -> str:
    month = f" --month {args.month}" if args.month else ""
    return (
        f"同じコマンド（python -m keiba_ai import-current-results{month}）を再実行すると、"
        "読み終えたファイルを飛ばして続きから取得します。"
    )


def cmd_import_current_results(args: argparse.Namespace) -> int:
    from keiba_ai.current_results import (
        CURRENT_RESULTS_OPTION,
        latest_confirmed_result_date,
        plan_month,
        run_current_month_import,
        unconfirmed_summary,
    )

    plan = plan_month(args.month)
    print(f"当月の確定済み結果を取り込みます: 対象月 {plan.label}（JVOpen RACE option={CURRENT_RESULTS_OPTION} 通常データ、"
          f"fromtime={plan.fromtime}）")
    print("  保存対象: RA / SE はデータ区分7（成績・月曜）と9（レース中止）、HR はデータ区分2（成績・月曜）と9。"
          "出走馬名表・出馬表・速報成績の途中などの確定前データは結果の表に入れず、件数だけを表示します。")
    print("  成績は開催の翌週月曜14:00頃に提供されます。Ctrl+C で止めても、同じコマンドで続きから再開できます。")
    if args.dry_run:
        return 0
    db_path = Path(args.db)
    try:
        with db.connect(db_path) as conn, open_history_session() as session:
            result = run_current_month_import(
                session, conn, plan, db_path=db_path, redo=args.redo, min_free_mb=args.min_free_mb,
                batch_records=args.batch_records,
            )
            summary = unconfirmed_summary(conn, result.import_id)
            latest = latest_confirmed_result_date(conn)
    except KeyboardInterrupt:
        print("\nCtrl+C を受け付けました。コミット前の分だけを取り消し、JVClose と COM の解放をしました。")
        print(f"  {_current_resume_hint(args)}")
        return 130
    except JvLinkError as exc:
        raise KeibaAIError(exc.message, f"{exc.hint} {_current_resume_hint(args)}".strip()) from exc
    except DiskSpaceError as exc:
        raise KeibaAIError(exc.message, f"{exc.hint} {_current_resume_hint(args)}") from exc
    except sqlite3.OperationalError as exc:
        raise KeibaAIError(
            f"データベースへの書き込みに失敗しました: {exc}",
            f"ディスクの空き容量やファイルの使用状況を確認してください。{_current_resume_hint(args)}",
        ) from exc
    if result.status == "no_data":
        print("    該当データ無し（JVOpen の戻り値 -1）。この月にはまだ提供されたデータがありません。")
    else:
        print(
            f"    完了: {result.files_read}ファイル（種別外で読み飛ばし {result.files_skipped_type}、"
            f"読込済みで読み飛ばし {result.files_skipped_resume}）  {result.records_read}レコード  "
            f"保存・更新 {result.records_saved}行  形式エラー {result.record_errors}  {result.seconds:.0f}秒"
        )
    print(f"\n[確定前のため結果の表に入れなかったもの]（対象月 {plan.label} の取込み全体）")
    if not summary.races_by_label and not summary.payouts_by_label:
        print("  なし")
    for label, races in summary.races_by_label.items():
        print(f"  {label}: {races}レース")
    for label, races in summary.payouts_by_label.items():
        print(f"  払戻 {label}: {races}レース")
    if summary.races_by_label:
        print(f"  うち確定済みの結果がまだ無いレース: {summary.races_still_without_result}")
    print(f"\n保存済みの確定成績（データ区分7）の最終開催日: {latest or 'なし'}")
    print("次に品質監査: python -m keiba_ai audit-history --from-date YYYYMMDD --to-date YYYYMMDD（対象月の期間）")
    return 0


def cmd_history_status(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    with db.connect(db_path) as conn:
        chunks = conn.execute(
            "SELECT from_date, to_date, status, files_done, read_count, records_read, records_saved, record_errors,"
            " elapsed_seconds, total_read_kb, message FROM history_backfill_chunks ORDER BY from_date"
        ).fetchall()
        coverage = conn.execute(
            "SELECT MIN(ra.race_date), MAX(ra.race_date), COUNT(*) FROM jv_races ra"
            " WHERE EXISTS (SELECT 1 FROM jv_race_results rr WHERE rr.race_id = ra.race_id)"
        ).fetchone()
        counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("jv_races", "jv_runners", "jv_race_results", "jv_runner_results", "jv_final_win_odds",
                      "jv_payout_races", "jv_payouts", "history_record_errors")
        }
        current_imports = conn.execute(
            "SELECT month, status, files_done, read_count, records_read, records_saved, record_errors, updated_at, message"
            " FROM current_results_imports ORDER BY month"
        ).fetchall()
    if current_imports:
        print("[当月の結果取込み]（import-current-results。1行 = 対象月1つ。毎回、その後に提供されたファイルを追加で読みます）")
        for month, status, files, read_count, records, saved, errors, updated, message in current_imports:
            files_text = f"{files}/{read_count}" if read_count is not None else f"{files}"
            print(f"  {month}  {STATUS_LABELS.get(status, status):<8}  ファイル {files_text}  レコード {records}  "
                  f"保存・更新 {saved}  形式エラー {errors}  最終更新 {updated or ''}" + (f"  {message}" if message else ""))
        print()
    if not chunks:
        print("過去データの取得記録はまだありません。")
        print("  例: python -m keiba_ai backfill-history --from-date 20170101 --to-date 20170131")
        return 0
    print("[取得の進捗]（1行 = 1か月分の JVOpen）")
    print("  期間                     状態      ファイル  レコード  保存・更新  形式エラー   秒   データ量KB")
    for f, t, status, files, read_count, records, saved, errors, secs, kb, message in chunks:
        files_text = f"{files}/{read_count}" if read_count is not None else f"{files}"
        print(
            f"  {f}〜{t}  {STATUS_LABELS.get(status, status):<8}  {files_text:>8}  {records:>8}  {saved:>10}  "
            f"{errors:>8}  {secs:>5.0f}  {kb or '':>10}" + (f"  {message}" if message else "")
        )
    unfinished = [c for c in chunks if c[2] != "done"]
    print()
    if unfinished:
        first = unfinished[0]
        print(f"再開地点: {first[0]}〜{first[1]}（{STATUS_LABELS.get(first[2], first[2])}、読込済み {first[3]}ファイル）")
        print("  同じ期間の backfill-history を再実行すると、読込済みファイルを JVSkip して続きから取得します。")
    else:
        print("未完了の期間はありません。")
    print(f"\n[保存済み] 成績のあるレースの開催日: {coverage[0]} 〜 {coverage[1]}（{coverage[2]}レース）")
    for table, count in counts.items():
        print(f"  {table:<22}: {count}")
    print(f"  DBファイル: {db_path}（{db_path.stat().st_size / 1024 / 1024:.1f}MB）")
    return 0


def cmd_audit_history(args: argparse.Namespace) -> int:
    from_date, to_date = _date_range(args)
    if not Path(args.db).is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    with db.connect(args.db) as conn:
        audit = run_history_audit(conn, from_date.isoformat(), to_date.isoformat())
        comparison = compare_with_target(conn, from_date.isoformat(), to_date.isoformat())
    print(format_history_audit(audit))
    print()
    print(format_target_comparison(comparison))
    return 0


def add_history_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("backfill-history", help="指定期間の過去データ（出馬表・成績・払戻）をJV-Linkセットアップデータで取得する")
    p.add_argument("--from-date", required=True, help="開催日の開始 YYYYMMDD（含む）")
    p.add_argument("--to-date", required=True, help="開催日の終了 YYYYMMDD（含む）")
    p.add_argument("--redo", action="store_true", help="完了済みの期間も取り直す（重複はしない）")
    p.add_argument("--min-free-mb", type=int, default=DEFAULT_MIN_FREE_MB, help="保存先の空き容量の下限MB（既定: %(default)s）")
    p.add_argument("--batch-records", type=int, default=DEFAULT_BATCH_RECORDS, help="この件数ごとにコミット（既定: %(default)s）")
    p.add_argument("--dry-run", action="store_true", help="取得せず、JVOpen の期間の分け方だけ表示する")
    p.set_defaults(func=cmd_backfill_history)

    p = sub.add_parser("backfill-laps",
                       help="取り込み済みの期間の RA を読み直して、ラップタイム（前後3F・4F含む）を jv_race_results に入れる")
    p.add_argument("--from-date", required=True, help="開催日の開始 YYYYMMDD（含む）")
    p.add_argument("--to-date", required=True, help="開催日の終了 YYYYMMDD（含む）")
    p.add_argument("--min-free-mb", type=int, default=DEFAULT_MIN_FREE_MB, help="保存先の空き容量の下限MB（既定: %(default)s）")
    p.add_argument("--batch-records", type=int, default=DEFAULT_BATCH_RECORDS, help="この件数ごとにコミット（既定: %(default)s）")
    p.add_argument("--dry-run", action="store_true", help="取得せず、ラップ未保存のレース数と JVOpen の期間の分け方だけ表示する")
    p.set_defaults(func=cmd_backfill_laps)

    p = sub.add_parser("backfill-win5",
                       help="取り込み済みの期間の WF を読み直して、WIN5（重勝式）の対象5レース・払戻を取り込む")
    p.add_argument("--from-date", required=True, help="開催日の開始 YYYYMMDD（含む）")
    p.add_argument("--to-date", required=True, help="開催日の終了 YYYYMMDD（含む）")
    p.add_argument("--min-free-mb", type=int, default=DEFAULT_MIN_FREE_MB, help="保存先の空き容量の下限MB（既定: %(default)s）")
    p.add_argument("--batch-records", type=int, default=DEFAULT_BATCH_RECORDS, help="この件数ごとにコミット（既定: %(default)s）")
    p.add_argument("--dry-run", action="store_true", help="取得せず、取り込み済みの WIN5 件数と JVOpen の期間の分け方だけ表示する")
    p.set_defaults(func=cmd_backfill_win5)

    p = sub.add_parser("backfill-pedigree",
                       help="血統（BLOD: 産駒マスタ・繁殖馬マスタ・系統情報・生産者マスタ）をセットアップデータで取得する")
    p.add_argument("--redo", action="store_true", help="完了済みでも取り直す（重複はしない）")
    p.add_argument("--min-free-mb", type=int, default=DEFAULT_MIN_FREE_MB, help="保存先の空き容量の下限MB（既定: %(default)s）")
    p.add_argument("--batch-records", type=int, default=DEFAULT_BATCH_RECORDS, help="この件数ごとにコミット（既定: %(default)s）")
    p.add_argument("--dry-run", action="store_true",
                   help="取得せず、取り込み済みの件数と JVOpen のパラメータだけ表示する（JV-Link を開かない）")
    p.set_defaults(func=cmd_backfill_pedigree)
    p = sub.add_parser("update-pedigree",
                       help="血統の差分（BLDN: 2023-08 以降の産駒マスタ・繁殖馬マスタなど）を通常データで取り込む")
    p.add_argument("--from-date", default=None,
                   help="この日以降の差分を取る YYYYMMDD（既定: 20230801。BLOD のセットアップが終わった翌月）")
    p.add_argument("--redo", action="store_true", help="完了済みでも取り直す（重複はしない）")
    p.add_argument("--min-free-mb", type=int, default=DEFAULT_MIN_FREE_MB, help="保存先の空き容量の下限MB（既定: %(default)s）")
    p.add_argument("--batch-records", type=int, default=DEFAULT_BATCH_RECORDS, help="この件数ごとにコミット（既定: %(default)s）")
    p.add_argument("--dry-run", action="store_true", help="取得せず、いまの状態と JVOpen のパラメータだけ表示する")
    p.set_defaults(func=cmd_update_pedigree)

    p = sub.add_parser("backfill-training",
                       help="調教（SLOP: 坂路 / WOOD: ウッドチップ）を調教月ごとにセットアップデータで取得する")
    p.add_argument("--kind", choices=("hanro", "wood", "both"), default="hanro",
                   help="hanro=坂路（2003年〜） wood=ウッドチップ（2021年〜） both=両方（既定: %(default)s）")
    p.add_argument("--from-date", required=True, help="調教日の開始 YYYYMMDD（含む）")
    p.add_argument("--to-date", required=True, help="調教日の終了 YYYYMMDD（含む）")
    p.add_argument("--redo", action="store_true", help="完了済みの月も取り直す（重複はしない）")
    p.add_argument("--min-free-mb", type=int, default=DEFAULT_MIN_FREE_MB, help="保存先の空き容量の下限MB（既定: %(default)s）")
    p.add_argument("--batch-records", type=int, default=DEFAULT_BATCH_RECORDS, help="この件数ごとにコミット（既定: %(default)s）")
    p.add_argument("--dry-run", action="store_true",
                   help="取得せず、取り込み済みの件数と JVOpen の期間の分け方だけ表示する（JV-Link を開かない）")
    p.set_defaults(func=cmd_backfill_training)

    p = sub.add_parser("import-current-results",
                       help="今月（または前月）の確定済み結果を通常データ（JVOpen RACE option=1）で過去データの表へ取り込む")
    p.add_argument("--month", help="対象月 YYYYMM（今月か前月。既定: 今月）")
    p.add_argument("--redo", action="store_true", help="読込済みのファイルも読み直す（重複はしない）")
    p.add_argument("--min-free-mb", type=int, default=DEFAULT_MIN_FREE_MB, help="保存先の空き容量の下限MB（既定: %(default)s）")
    p.add_argument("--batch-records", type=int, default=DEFAULT_BATCH_RECORDS, help="この件数ごとにコミット（既定: %(default)s）")
    p.add_argument("--dry-run", action="store_true", help="取得せず、対象月と JVOpen のパラメータだけ表示する")
    p.set_defaults(func=cmd_import_current_results)

    p = sub.add_parser("history-status", help="過去データ取得の進捗と再開地点を表示する")
    p.set_defaults(func=cmd_history_status)

    p = sub.add_parser("audit-history", help="指定期間の過去データを監査する（年別・月別の件数、欠損、重複、異常コード、結合率、TARGET照合）")
    p.add_argument("--from-date", required=True, help="開催日の開始 YYYYMMDD")
    p.add_argument("--to-date", required=True, help="開催日の終了 YYYYMMDD")
    p.set_defaults(func=cmd_audit_history)
