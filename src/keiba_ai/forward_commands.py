"""v2 HGB の前向き評価（2026年・実験モデル・本番未昇格）のコマンド。

    python -m keiba_ai plan-forward-v2                      前向き評価の計画を結果を見る前に読み取り専用で保存
    python -m keiba_ai train-forward-v2                     固定した v2 HGB を 2018〜2024年で学習し、実験モデルとして登録
    python -m keiba_ai forward-status                       登録した v2 実験モデルと SHA-256 の照合結果を表示
    python -m keiba_ai predict-forward --date YYYYMMDD      発走前に v1（本番）→ v2（実験）の順に予測を保存
    python -m keiba_ai predict-forward --date YYYYMMDD --only v2 --only-if-track-changed   馬場状態が変わったレースだけ v2 を再予測
    python -m keiba_ai evaluate-forward                     保存済みの発走前予測だけで v1 と v2 を比較（モデルは実行しない）

本番モデル設定（config/production_model.json）は読むだけで変更しない。学習・評価の DB は読み取り専用で開く。
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from keiba_ai import db
from keiba_ai.errors import KeibaAIError
from keiba_ai.forward_v2 import DEFAULT_FORWARD_DIR
from keiba_ai.jvlink_specs import parse_date_key, parse_race_key
from keiba_ai.production_model import DEFAULT_MODELS_DIR
from keiba_ai.production_selection import DEFAULT_CONFIG_PATH


def _now() -> datetime:
    """現在時刻（タイムゾーン付き）。テストで差し替える。"""
    return datetime.now().astimezone()


def _resources(started: float) -> str:
    from keiba_ai.production_service import peak_memory_mb

    peak = peak_memory_mb()
    return f"所要時間 {time.perf_counter() - started:.0f}秒" + (f"、最大メモリ 約{peak:,.0f}MB" if peak else "")


def cmd_plan_forward_v2(args: argparse.Namespace) -> int:
    from keiba_ai.forward_v2 import build_forward_plan, production_reference, write_forward_plan

    v1 = production_reference(Path(args.production_config))
    plan = build_forward_plan(v1=v1)
    path, sha = write_forward_plan(Path(args.forward_dir), plan)
    v2 = plan["candidates"][1]  # type: ignore[index]
    print(f"前向き評価の計画を保存しました（読み取り専用。結果を見る前）: {path}")
    print(f"  SHA-256 {sha}")
    print(f"  v1（本番・対照）: {v1['model_version']}  model.joblib {v1['model_sha256']}")
    print(f"  v2（実験）: {v2['model_family']} / {v2['feature_set_version']}  特徴量定義 {v2['feature_definition_sha256']}")
    print(f"  HGB 設定: {v2['hgb_settings']}")
    print("  学習 2018-01-01〜2024-12-31（2017年は履歴準備）。2025年以降は読み込みません。")
    return 0


def cmd_train_forward_v2(args: argparse.Namespace) -> int:
    from keiba_ai.forward_v2 import (
        REGISTRATION_FILE,
        build_training_dataset,
        load_training_source,
        production_reference,
        read_registration,
        register_forward_model,
        summary_text,
        train_forward_model,
        verify_forward_plan,
    )
    from keiba_ai.production_service_v2 import connect_read_only

    started = time.perf_counter()
    forward_dir = Path(args.forward_dir)
    if (forward_dir / REGISTRATION_FILE).exists():
        raise KeibaAIError(f"v2 実験モデルは登録済みです（{forward_dir / REGISTRATION_FILE}）。予測保存後にモデルを変更しないため、学習し直しません。")
    _plan, plan_sha = verify_forward_plan(forward_dir)
    v1 = production_reference(Path(args.production_config))
    with connect_read_only(args.db) as conn:
        training = load_training_source(conn)
    audit = training.audit
    print("学習の材料（DB は読み取り専用。SQL の上限 2024-12-31）")
    print("  年ごとの行数: " + "、".join(f"{y} {n:,}" for y, n in audit["rows_by_year"].items()))  # type: ignore[union-attr]
    print(f"  2025年 {audit['rows_2025']}行 / 2026年 {audit['rows_2026']}行  読み込んだ最終開催日 {audit['max_race_date_loaded']}")
    dataset, info = build_training_dataset(training)
    print(f"  学習表 {info['dataset_rows']:,}行 / {info['dataset_races']:,}レース（年ごと: {info['dataset_rows_by_year']}）")
    result = train_forward_model(dataset, forward_dir=forward_dir, plan_sha256=plan_sha, source_audit=audit, dataset_info=info)
    register_forward_model(forward_dir, result.model_dir, v1=v1)
    print(summary_text(read_registration(forward_dir)))
    print(f"  OOF の fold: {[f['predict_year'] for f in result.metadata['calibration']['folds']]}"  # type: ignore[index]
          f"  参考 α（2019〜2023年の fold だけ）{result.metadata['calibration']['reference_alpha_2019_2023_folds']}")  # type: ignore[index]
    print("本番モデル設定は変更していません（v2 は実験モデル・本番未採用）。" + _resources(started))
    return 0


def cmd_forward_status(args: argparse.Namespace) -> int:
    from keiba_ai.forward_v2 import production_reference, read_registration, summary_text

    registration = read_registration(Path(args.forward_dir))
    print(summary_text(registration))
    current = production_reference(Path(args.production_config))
    same = current["model_version"] == registration.v1["model_version"] and current["model_sha256"] == registration.v1["model_sha256"]
    print(f"現在の本番モデル設定: {current['model_version']}（{'登録時の v1 と同じ' if same else '登録時の v1 と違います。前向き評価の v1 は登録時のモデルです'}）")
    print("ファイルの SHA-256 は登録時と一致しています。")
    return 0


def _load_v1(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from keiba_ai.production_model import load_bundle
    from keiba_ai.production_selection import select_model_dir

    return lambda: load_bundle(select_model_dir(model_version=None, models_dir=Path(args.models_dir),
                                                config_path=Path(args.production_config)))


def cmd_predict_forward(args: argparse.Namespace) -> int:
    from keiba_ai.forward_predict import MODEL_V1, MODEL_V2, predict_forward
    from keiba_ai.forward_v2 import load_forward_bundle
    from keiba_ai.production_service import target_races

    if not Path(args.db).is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    if args.only_if_track_changed and args.only != "v2":
        raise KeibaAIError("--only-if-track-changed は --only v2 と一緒に使ってください（v1 は馬場状態を使いません）。")
    which = {"both": (MODEL_V1, MODEL_V2), "v1": (MODEL_V1,), "v2": (MODEL_V2,)}[args.only]
    started = time.perf_counter()
    now = _now()
    with db.connect(args.db) as conn:
        if args.race_key:
            races = target_races(conn, race_key=parse_race_key(args.race_key).raw)
        else:
            races = target_races(conn, race_date=parse_date_key(args.date).isoformat())
        if races.empty:
            raise KeibaAIError("指定したレースの出馬表が保存されていません。", "先に fetch-week で出馬表を取得してください。")
        result = predict_forward(conn, races, now=now, which=which, load_v1=_load_v1(args),
                                 load_v2=lambda: load_forward_bundle(Path(args.forward_dir)), save=not args.no_save,
                                 only_if_track_changed=args.only_if_track_changed)
    print(f"発走前の並行予測  予測時刻 {result.predicted_at}")
    for key, reason in sorted(result.blocked_races.items()):
        print(f"  {key}: {reason}")
    labels = {MODEL_V1: "v1 本番", MODEL_V2: "v2 実験モデル・本番未採用"}
    for label, run in result.runs.items():
        print(f"\n[{labels[label]}] {run.model_version or '（読込前に失敗）'}")
        if run.status == "failed":
            print(f"  *** 失敗: {run.error} ***")
            print(f"  このモデルの予測は{'保存していません' if not run.saved_rows else f'{run.saved_rows}行だけ保存しています'}。")
            continue
        for key, reason in sorted(run.skipped_races.items()):
            print(f"  {key}: 予測しません（{reason}）")
        if run.status == "no_target":
            print("  予測したレースはありません。")
            continue
        outcome = run.outcome
        if label == MODEL_V2:
            for race_key in run.predicted_races:
                rows = outcome.table[outcome.table["race_key"] == race_key]  # type: ignore[attr-defined]
                used = outcome.track_conditions[str(rows["race_id"].iloc[0])]  # type: ignore[attr-defined]
                print(f"  {race_key} {len(rows)}頭  馬場 {used.label}（{used.selection_source}、発表 {used.official_timestamp or '―'}、"
                      f"取得 {used.fetched_at or '―'}、採用 {used.available_at or '―'}）")
        else:
            for race_key in run.predicted_races:
                rows = outcome.table[outcome.table["race_key"] == race_key]  # type: ignore[attr-defined]
                print(f"  {race_key} {len(rows)}頭")
        print(f"  {'--no-save のため保存していません。' if args.no_save else f'win_predictions に {run.saved_rows}行を追記しました。'}")
    print()
    if not result.complete:
        failed = [labels[k] for k, r in result.runs.items() if r.status == "failed"]
        ok = [f"{labels[k]}（{r.saved_rows}行）" for k, r in result.runs.items() if r.status != "failed"]
        print(f"*** 未完了: {'・'.join(failed)} が失敗しました。" + (f" 保存済み: {'・'.join(ok)}。" if ok else "")
              + " 原因を直してから、失敗したモデルだけを --only で予測し直してください。 ***")
        print(_resources(started))
        return 1
    print("完了: " + "・".join(f"{labels[k]} {r.saved_rows}行" for k, r in result.runs.items()) + f"  {_resources(started)}")
    return 0


def cmd_evaluate_forward(args: argparse.Namespace) -> int:
    from keiba_ai.forward_evaluation import evaluate_forward, format_evaluation
    from keiba_ai.forward_v2 import _dumps, append_log, read_registration, write_read_only
    from keiba_ai.production_service_v2 import connect_read_only

    forward_dir = Path(args.forward_dir)
    registration = read_registration(forward_dir)
    with connect_read_only(args.db) as conn:
        report = evaluate_forward(conn, registration)
    print(format_evaluation(report))
    if not args.no_save_report:
        stamp = datetime.fromisoformat(str(report["evaluated_at"]))
        path = forward_dir / "evaluations" / f"evaluation-{stamp:%Y%m%d-%H%M%S}.json"
        sha = write_read_only(path, _dumps(report))
        append_log(forward_dir, {"event": "evaluate", "file": str(path.relative_to(forward_dir)), "sha256": sha,
                                 "races_latest": report["snapshots"]["latest"]["races"]})  # type: ignore[index]
        print(f"\n保存（読み取り専用。Git 管理外）: {path}")
    return 0


def add_forward_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--forward-dir", default=str(DEFAULT_FORWARD_DIR), help="前向き評価の保存先（既定: %(default)s）")
        p.add_argument("--production-config", default=str(DEFAULT_CONFIG_PATH), help="本番モデル設定（読むだけ。既定: %(default)s）")
        p.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="v1 本番モデルの保存先（既定: %(default)s）")

    p = sub.add_parser("plan-forward-v2", help="[実験] v1 と v2 HGB の前向き評価の計画を、結果を見る前に読み取り専用で保存する")
    common(p)
    p.set_defaults(func=cmd_plan_forward_v2)

    p = sub.add_parser("train-forward-v2", help="[実験] 固定した v2 HGB を 2018〜2024年で学習し、前向き評価の実験モデルとして登録する")
    common(p)
    p.set_defaults(func=cmd_train_forward_v2)

    p = sub.add_parser("forward-status", help="[実験] 登録した v2 実験モデルの版・設定・SHA-256 を照合して表示する")
    common(p)
    p.set_defaults(func=cmd_forward_status)

    p = sub.add_parser("predict-forward", help="発走前に v1（本番）と v2（実験）の予測を別のモデル版として保存する")
    common(p)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--race-key", help="YYYYMMDDJJRR（1レース）")
    target.add_argument("--date", help="YYYYMMDD（その日の対象レースすべて）")
    p.add_argument("--only", choices=("both", "v1", "v2"), default="both", help="予測するモデル（既定: %(default)s。v1 → v2 の順）")
    p.add_argument("--only-if-track-changed", action="store_true", help="--only v2 のとき、前回の v2 予測から馬場状態が変わったレースだけ保存する")
    p.add_argument("--no-save", action="store_true", help="表示だけして保存しない")
    p.set_defaults(func=cmd_predict_forward)

    p = sub.add_parser("evaluate-forward", help="[実験] 保存済みの発走前予測だけで v1 と v2 を比較する（モデルは実行しない）")
    common(p)
    p.add_argument("--no-save-report", action="store_true", help="評価結果をファイルに保存しない")
    p.set_defaults(func=cmd_evaluate_forward)

