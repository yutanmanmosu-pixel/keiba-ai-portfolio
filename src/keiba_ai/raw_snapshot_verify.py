"""raw pickle スナップショット（raw_snapshot.py）の検証。本番DBは読取り専用で照合にだけ使う。何も書き換えない。

確認する項目:
- pickle を再読み込みできる
- 各テーブルの行数が DB と一致する
- 主キーの重複がない
- 日付範囲がメタデータと一致する
- 欠損率のサマリ
- ファイルサイズ・読み込み時間
- （オプション）raw pickle だけから、既存の特徴量生成パイプライン（jv-features-v6）を小規模サンプルで再現できること
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

from keiba_ai import db
from keiba_ai.raw_snapshot import DEFAULT_MAIN_DB, DEFAULT_UMAREN_DB, load_raw_snapshot, peek_metadata


def verify(path: str | Path, *, main_db: str | Path = DEFAULT_MAIN_DB, umaren_db: str | Path = DEFAULT_UMAREN_DB,
          log=print) -> dict[str, object]:
    path = Path(path)
    report: dict[str, object] = {"path": str(path), "file_size_bytes": path.stat().st_size}
    log(f"ファイルサイズ: {report['file_size_bytes'] / 1e9:.2f}GB")

    log("先頭のメタデータだけを読みます（軽い確認）…")
    meta_only = peek_metadata(path)
    report["metadata_only_matches_tables_order"] = list(meta_only["tables_order"]) == list(meta_only["row_counts"])

    log("全テーブルを再読み込みします…")
    t0 = time.perf_counter()
    loaded = load_raw_snapshot(path)
    load_seconds = time.perf_counter() - t0
    report["load_seconds"] = round(load_seconds, 1)
    log(f"  読み込み時間: {load_seconds:.1f}秒")
    metadata, tables = loaded["metadata"], loaded["tables"]
    report["tables_loaded"] = len(tables)
    report["tables_expected"] = len(metadata["tables_order"])

    log("DBの行数と突き合わせます…")
    main_conn = sqlite3.connect(f"file:{Path(main_db).resolve().as_posix()}?mode=ro", uri=True)
    main_conn.execute("PRAGMA query_only = ON")
    umaren_conn = None
    if Path(umaren_db).is_file():
        umaren_conn = sqlite3.connect(f"file:{Path(umaren_db).resolve().as_posix()}?mode=ro", uri=True)
        umaren_conn.execute("PRAGMA query_only = ON")
    row_count_mismatches = {}
    for key, frame in tables.items():
        info = metadata["tables"][key]
        conn = main_conn if info["source_db"] == "main" else umaren_conn
        if conn is None:
            continue
        live_count = conn.execute(f'SELECT COUNT(*) FROM "{info["source_table"]}"').fetchone()[0]
        pickle_count = len(frame)
        if pickle_count != info["rows"] or pickle_count != live_count:
            row_count_mismatches[key] = {"pickle": pickle_count, "metadata": info["rows"], "live_db_now": live_count}
    report["row_count_mismatches"] = row_count_mismatches
    log(f"  行数不一致: {len(row_count_mismatches)}件" + ("" if not row_count_mismatches else f" {row_count_mismatches}"))
    if main_conn is not None:
        main_conn.close()
    if umaren_conn is not None:
        umaren_conn.close()

    log("主キーの重複を確認します…")
    duplicate_keys = {}
    for key, frame in tables.items():
        pk = metadata["tables"][key]["primary_key"]
        if not pk or frame.empty:
            continue
        dup = int(frame.duplicated(subset=pk).sum())
        if dup:
            duplicate_keys[key] = dup
    report["duplicate_primary_keys"] = duplicate_keys
    log(f"  主キー重複: {len(duplicate_keys)}表" + ("" if not duplicate_keys else f" {duplicate_keys}"))

    log("日付範囲をメタデータと突き合わせます…")
    date_range_mismatches = {}
    for key, frame in tables.items():
        info = metadata["tables"][key]["date_range"]
        if info is None or frame.empty:
            continue
        column = info["column"]
        series = frame[column].dropna()
        if series.empty:
            continue
        actual = {"min": str(series.min()), "max": str(series.max())}
        if actual["min"] != str(info["min"]) or actual["max"] != str(info["max"]):
            date_range_mismatches[key] = {"metadata": info, "actual": actual}
    report["date_range_mismatches"] = date_range_mismatches
    log(f"  日付範囲の不一致: {len(date_range_mismatches)}表" + ("" if not date_range_mismatches else f" {date_range_mismatches}"))

    log("欠損率のサマリを作ります…")
    missing_summary = {}
    for key, frame in tables.items():
        if frame.empty:
            missing_summary[key] = {}
            continue
        rate = frame.isna().mean()
        worst = rate.sort_values(ascending=False)
        worst = worst[worst > 0].head(5)
        missing_summary[key] = {"overall_missing_rate": round(float(rate.mean()), 4),
                                "top_missing_columns": {c: round(float(v), 4) for c, v in worst.items()}}
    report["missing_rate_summary"] = missing_summary

    ok = not report["row_count_mismatches"] and not report["duplicate_primary_keys"] and not report["date_range_mismatches"]
    report["ok"] = ok
    log(f"\n結果: {'OK' if ok else '要確認'}")
    return report


# raw pickle のキー → その表が対応する DB のテーブル名（一時DBへ書き戻すときに使う。raw_snapshot.TABLE_SPECS と対応）
_RAW_KEY_TO_TABLE: dict[str, str] = {
    "races": "jv_races", "runners": "jv_runners", "runner_results": "jv_runner_results", "race_results": "jv_race_results",
    "win_odds_final": "jv_final_win_odds", "payouts": "jv_payouts", "payout_races": "jv_payout_races",
}


def verify_feature_pipeline_sample(path: str | Path, *, from_date: str = "2024-01-01", to_date: str = "2024-01-31",
                                   tmp_db: str | Path | None = None, log=print) -> dict[str, object]:
    """raw pickle だけから（本番DBには一切アクセスせず）、本番と同じ特徴量パイプラインを小規模サンプルで再現できるか確認する。

    手順: raw pickle から対象テーブルを読み、from_date〜to_date の行だけを一時 SQLite（本番と同じスキーマ）へ書き戻し、
    本番の読み込み関数 `load_feature_source_v2`（→ v6 は `load_feature_source_v6`）と `build_features_v6` を**そのまま**呼ぶ。
    コードを一切変えずに通せることが、raw pickle から再構築できることの確認になる。
    """
    from keiba_ai.production_features_v6 import build_features_v6, load_feature_source_v6

    loaded = load_raw_snapshot(path, only=list(_RAW_KEY_TO_TABLE))
    tables = loaded["tables"]
    races = tables["races"]
    in_range = races[(races["race_date"] >= from_date) & (races["race_date"] <= to_date)]
    if in_range.empty:
        return {"ok": False, "reason": f"{from_date}〜{to_date} のレースが raw pickle にありません"}
    race_ids = set(in_range["race_id"])
    tmp_path = Path(tmp_db) if tmp_db else Path(path).parent / f".raw_snapshot_pipeline_check_{int(time.time())}.db"
    tmp_path.unlink(missing_ok=True)
    try:
        with db.connect(tmp_path) as conn:
            for key, table in _RAW_KEY_TO_TABLE.items():
                frame = tables[key]
                frame = frame[frame["race_id"].isin(race_ids)] if "race_id" in frame.columns else frame
                if not frame.empty:
                    frame.to_sql(table, conn, if_exists="append", index=False)
            conn.commit()
            source = load_feature_source_v6(conn, from_date, to_date)
            ok, reason, built_shape = True, None, None
            try:
                built = build_features_v6(source)
                built_shape = (int(len(built)), int(built.shape[1]))
            except Exception as exc:  # noqa: BLE001  再現できるかどうかの確認なので、失敗も結果として記録する
                ok, reason = False, f"{type(exc).__name__}: {exc}"
        return {"ok": ok and source["race_id"].nunique() > 0, "reason": reason, "date_range": [from_date, to_date],
                "races_reconstructed": int(source["race_id"].nunique()), "source_rows": int(len(source)),
                "built_shape": built_shape,
                "note": "raw pickle → 一時SQLite（本番と同じスキーマ）へ書き戻し → 本番の load_feature_source_v6 / "
                        "build_features_v6 をそのまま実行。コードは変更していない。"}
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="raw pickle スナップショットの検証")
    parser.add_argument("path")
    parser.add_argument("--out", default=None, help="検証結果（JSON）の保存先")
    parser.add_argument("--skip-pipeline-check", action="store_true")
    args = parser.parse_args(argv)
    report = verify(args.path)
    if not args.skip_pipeline_check:
        print("\n特徴量パイプラインの小規模再現を確認します…")
        report["feature_pipeline_sample"] = verify_feature_pipeline_sample(args.path)
        print(report["feature_pipeline_sample"])
        report["ok"] = report["ok"] and bool(report["feature_pipeline_sample"]["ok"])
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"\n保存: {args.out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
