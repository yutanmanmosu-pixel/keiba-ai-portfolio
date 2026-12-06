"""jv-features-v2 と HistGradientBoosting の比較用コマンド（開発中・本番未昇格）。

    python -m keiba_ai --db <DB> build-features-v2                   v2 特徴量の構築・監査・未来情報の実データ検査（2024年まで）
    python -m keiba_ai --db <DB> plan-comparison-v2 --run-id <ID>    比較計画を結果を見る前に読み取り専用で保存
    python -m keiba_ai --db <DB> train-candidate-v2 --run-id <ID> --candidate all   候補の学習（2023年で選択・OOF で α）
    python -m keiba_ai --db <DB> report-comparison-v2 --run-id <ID>  2024年の開発用比較（1回だけ）
    python -m keiba_ai --db <DB> predict-win-v2 --model-version <版> --date YYYYMMDD   v2 モデルで予測（発走前の馬場状態）

学習・比較の DB は読み取り専用（mode=ro）で開く。予測だけが win_predictions に追記する。
本番モデル設定（config/production_model.json）は変更しない。
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from keiba_ai import db
from keiba_ai.errors import KeibaAIError
from keiba_ai.jvlink_specs import parse_date_key, parse_race_key
from keiba_ai.production_model_v2 import CANDIDATES, DEFAULT_MODELS_DIR_V2, DEV_DATA_TO, get_candidate


def _resources(started: float) -> str:
    from keiba_ai.production_service import peak_memory_mb

    peak = peak_memory_mb()
    return f"所要時間 {time.perf_counter() - started:.0f}秒" + (f"、最大メモリ 約{peak:,.0f}MB" if peak else "")


def _cache_dir(args: argparse.Namespace) -> Path:
    from keiba_ai.production_service_v2 import default_cache_dir_v2

    return Path(args.features_dir) if args.features_dir else default_cache_dir_v2(args.db)


def _load_dataset(args: argparse.Namespace, rebuild: bool = False):  # type: ignore[no-untyped-def]
    from keiba_ai.production_service_v2 import build_or_load_dataset_v2, connect_read_only

    with connect_read_only(args.db) as conn:
        return build_or_load_dataset_v2(conn, _cache_dir(args), to_date=DEV_DATA_TO, rebuild=rebuild)


def _data_info(manifest: dict[str, object]) -> dict[str, object]:
    return {k: manifest[k] for k in ("cache_key", "feature_definition_sha256", "source_fingerprint", "source_query",
                                     "source_max_race_date", "races_excluded_by_reason", "rows_excluded_by_abnormal_code")}


# ---- build-features-v2 -----------------------------------------------------------------------------------


def cmd_build_features_v2(args: argparse.Namespace) -> int:
    from keiba_ai.feature_sets import get_feature_set
    from keiba_ai.production_service_v2 import connect_read_only, leak_check_v2

    started = time.perf_counter()
    build = _load_dataset(args, rebuild=args.rebuild)
    m = build.manifest
    print("jv-features-v2 の構築（開発中・本番未昇格。DB は読み取り専用で開きます）")
    print(f"  {'キャッシュを使用' if build.from_cache else '新しく作成'}: {_cache_dir(args) / str(m['file'])}")
    print(f"  特徴量の版: {m['feature_set_version']}  定義 SHA-256 {m['feature_definition_sha256']}  キャッシュキー {str(m['cache_key'])[:16]}")
    print(f"  SQL の読込期間: {m['source_query']['from']} 〜 {m['source_query']['to']}  読み込んだ最終開催日: {m['source_max_race_date']}（2025年は読み込みません）")  # type: ignore[index]
    print(f"  材料 {m['source_rows']:,}行  評価表 {m['dataset_rows']:,}行 / {m['dataset_races']:,}レース")
    if not build.from_cache:
        print(f"  作成時間: {m['seconds']}")
    print("  馬場状態の取得元（学習・評価）: " + str(m["track_condition_provenance"]["training_and_development_source"]))  # type: ignore[index]
    print("  馬場状態の取得元（予測）: " + str(m["track_condition_provenance"]["prediction_source"]))  # type: ignore[index]
    frame = build.dataset.frame
    fs = get_feature_set("jv-features-v2")
    year = frame["race_date"].str.slice(0, 4)
    print("\n[v2 で追加した数値の特徴量] 欠損率（全体）・平均（結果・オッズは表示しません）")
    v1_names = set(get_feature_set("jv-features-v1").feature_names)
    for name in fs.numeric:
        if name in v1_names:
            continue
        column = frame[name]
        print(f"  {name:<34} 欠損 {column.isna().mean() * 100:5.1f}%  平均 {column.mean():.4f}")
    print("\n[v2 で追加したカテゴリ]")
    for name in ("track_condition", "prev_track_condition"):
        print(f"  {name}: " + "、".join(f"{k} {v}" for k, v in frame[name].value_counts().items()))
    print("  年別の今回の馬場状態の欠損率: " + "、".join(
        f"{y} {v * 100:.1f}%" for y, v in (frame["track_condition"] == "欠損").groupby(year).mean().items()))
    if not args.no_leak_check:
        with connect_read_only(args.db) as conn:
            leak = leak_check_v2(conn, args.leak_check_date)
        print(f"\n[未来情報の実データ検査] {leak['check_date']}（{leak['rows']}行）")
        print(f"  当日の結果・オッズ・払戻を消しても全特徴量が同じ: {'一致' if not leak['mismatched_after_removing_results'] else leak['mismatched_after_removing_results']}")
        print(f"  当日の RA 馬場状態を消しても、当該レースの馬場以外の特徴量が同じ: {'一致' if not leak['mismatched_non_current_track_after_removing_track'] else leak['mismatched_non_current_track_after_removing_track']}")
        print(f"  （当該レースの馬場状態に依存する特徴量の変化: {leak['current_track_features_changed']}）")
        if leak["mismatched_after_removing_results"] or leak["mismatched_non_current_track_after_removing_track"]:
            print(_resources(started))
            raise KeibaAIError("未来情報の検査で不一致がありました。学習に進まないでください。")
    print(f"\n{_resources(started)}")
    return 0


# ---- plan / train / report --------------------------------------------------------------------------------


def _run_dir(args: argparse.Namespace) -> Path:
    return Path(args.models_dir) / args.run_id


def cmd_plan_comparison_v2(args: argparse.Namespace) -> int:
    from keiba_ai.production_comparison_v2 import build_plan, write_plan
    from keiba_ai.production_model_v2 import ComparisonPeriods

    started = time.perf_counter()
    run_id = args.run_id or f"v2cmp-{datetime.now():%Y%m%d-%H%M%S}"
    args.run_id = run_id
    build = _load_dataset(args)
    plan = build_plan(run_id=run_id, dataset=build.dataset.frame, data_info=_data_info(build.manifest), periods=ComparisonPeriods())
    path, sha = write_plan(_run_dir(args), Path(args.models_dir), plan)
    print(f"比較計画を保存しました（読み取り専用。結果を見る前）: {path}")
    print(f"  SHA-256 {sha}")
    print(f"  候補: {', '.join(c['name'] + '(' + c['role'] + ')' for c in plan['candidates'])}")  # type: ignore[index, union-attr]
    print(f"  データ: 2023年まで {plan['data']['through_2023_rows']:,}行 / 2024年 {plan['data']['dev_2024_rows']:,}行（SQL 上限 {DEV_DATA_TO}）")  # type: ignore[index]
    print(_resources(started))
    return 0


def cmd_train_candidate_v2(args: argparse.Namespace) -> int:
    from keiba_ai.production_comparison_v2 import _model_dirs, verify_plan
    from keiba_ai.production_model_v2 import ComparisonPeriods, fit_candidate

    started = time.perf_counter()
    run_dir = _run_dir(args)
    plan, plan_sha = verify_plan(run_dir, Path(args.models_dir))
    names = [c.name for c in CANDIDATES] if args.candidate == "all" else [get_candidate(args.candidate).name]
    build = _load_dataset(args)
    periods = ComparisonPeriods()
    frame = build.dataset.frame
    through_2023 = frame[frame["race_date"] <= periods.final_fit_to].reset_index(drop=True)  # 2024年の行は候補の学習に渡さない
    for name in names:
        if name in _model_dirs(run_dir):
            print(f"  {name}: 学習済み（{_model_dirs(run_dir)[name].name}）。飛ばします。")
            continue
        step = time.perf_counter()
        result = fit_candidate(through_2023, get_candidate(name), run_dir=run_dir, run_id=args.run_id, plan_sha256=plan_sha,
                               periods=periods, data_info=_data_info(build.manifest))
        m = result.metadata
        print(f"  {name}: {result.version}  params={m['params']}  α={m['calibration']['alpha']}"  # type: ignore[index]
              f"  内訳 {m['timing_seconds']}  {time.perf_counter() - step:.0f}秒")
        print(f"    model.joblib SHA-256 {m['model_sha256']}")
    print(f"候補の学習に2024年の行は使っていません（学習・選択・補正は {periods.final_fit_to} まで）。{_resources(started)}")
    return 0


def cmd_report_comparison_v2(args: argparse.Namespace) -> int:
    from keiba_ai.production_comparison_v2 import COMPARISON_REPORT, evaluate_development_2024, format_report

    started = time.perf_counter()
    run_dir = _run_dir(args)
    build = _load_dataset(args)
    report = evaluate_development_2024(build.dataset.frame, run_dir=run_dir, models_dir=Path(args.models_dir))
    print(format_report(report))
    print(f"保存（読み取り専用）: {run_dir / (COMPARISON_REPORT + '.json')} / .txt")
    print(_resources(started))
    return 0


# ---- predict-win-v2 --------------------------------------------------------------------------------------


def _now() -> datetime:
    """現在時刻（タイムゾーン付き）。テストで差し替える。"""
    return datetime.now().astimezone()


def cmd_predict_win_v2(args: argparse.Namespace) -> int:
    from keiba_ai.prediction_timing import split_started_races
    from keiba_ai.production_model_v2 import find_model_dir_v2, load_bundle_v2
    from keiba_ai.production_service import target_races
    from keiba_ai.production_service_v2 import predict_and_save_v2

    if not Path(args.db).is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    started = time.perf_counter()
    bundle = load_bundle_v2(find_model_dir_v2(Path(args.models_dir), args.model_version))
    with db.connect(args.db) as conn:
        if args.race_key:
            races = target_races(conn, race_key=parse_race_key(args.race_key).raw)
        else:
            races = target_races(conn, race_date=parse_date_key(args.date).isoformat())
        if races.empty:
            raise KeibaAIError("指定したレースの出馬表が保存されていません。")
        now = _now()
        races, blocked = split_started_races(races, now)  # 発走時刻以後（不明を含む）のレースには予測を保存しない
        outcome = predict_and_save_v2(conn, bundle, races, save=not args.no_save, predicted_at=now.isoformat(timespec="seconds"))
        outcome.skipped_races.update(blocked)
    print(f"予測（開発中の v2 モデル・本番未昇格）: {bundle.version}  特徴量 {bundle.feature_set.version}  α={bundle.calibration_alpha}"
          f"  予測時刻 {outcome.predicted_at}")
    status = outcome.provider_status
    if status is not None and not status.available:
        print(f"\n*** 警告: {status.note} 予測結果と win_predictions に「provider_unavailable（欠損）」として記録します。 ***\n")
    for key, reason in sorted(outcome.skipped_races.items()):
        print(f"  {key}: 予測しません（{reason}）")
    for key, rows in (outcome.table.groupby("race_key", sort=True) if not outcome.table.empty else []):
        used = outcome.track_conditions[str(rows["race_id"].iloc[0])]
        print(f"\n  {key}  {len(rows)}頭  馬場状態 {used.label}（情報源 {used.selection_source}、発表 {used.official_timestamp or '―'}、"
              f"取得 {used.fetched_at or '―'}、採用時刻 {used.available_at or '―'}、初期状態 {'使用' if used.initial_state_used else '不使用'}）")
        for r in rows.sort_values(["p", "horse_number"], ascending=[False, True]).itertuples(index=False):
            print(f"    {int(r.horse_number):>2} {str(r.horse_name or ''):<12} p {r.p:.3f}  q {r.q:.3f}")
    print(f"\n  {'--no-save のため保存していません。' if args.no_save else f'win_predictions に {outcome.saved_rows}行を追記しました。'}")
    print(f"  {_resources(started)}")
    return 0


def add_v2_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    def common(p: argparse.ArgumentParser, *, run_id: bool = False, required: bool = True) -> None:
        p.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR_V2), help="v2 のモデル・計画の保存先（既定: %(default)s）")
        p.add_argument("--features-dir", help="v2 特徴量キャッシュの保存先（既定: DB と同じフォルダの features_v2）")
        if run_id:
            p.add_argument("--run-id", required=required, help="比較の実行ID（models/v2/<実行ID>/）")

    p = sub.add_parser("build-features-v2", help="[開発中] jv-features-v2 を構築・監査し、未来情報を実データで検査する（2024年まで）")
    common(p)
    p.add_argument("--rebuild", action="store_true", help="キャッシュがあっても作り直す")
    p.add_argument("--leak-check-date", default="2024-06-01", help="実データで未来情報を検査する開催日（既定: %(default)s）")
    p.add_argument("--no-leak-check", action="store_true", help="実データの未来情報検査を省略する")
    p.set_defaults(func=cmd_build_features_v2)

    p = sub.add_parser("plan-comparison-v2", help="[開発中] v2 比較の計画を結果を見る前に読み取り専用で保存する")
    common(p, run_id=True, required=False)
    p.set_defaults(func=cmd_plan_comparison_v2)

    p = sub.add_parser("train-candidate-v2", help="[開発中] 計画に登録した候補を学習する（2023年で選択、OOF で α、2018〜2023年で保存）")
    common(p, run_id=True)
    p.add_argument("--candidate", default="all", help=f"候補名（{', '.join(c.name for c in CANDIDATES)}）または all")
    p.set_defaults(func=cmd_train_candidate_v2)

    p = sub.add_parser("report-comparison-v2", help="[開発中] 2024年の開発用比較を1回だけ実行して保存する")
    common(p, run_id=True)
    p.set_defaults(func=cmd_report_comparison_v2)

    p = sub.add_parser("predict-win-v2", help="[開発中] v2 の比較モデルで出馬表に予測し、win_predictions に追記する（本番未昇格）")
    common(p)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--race-key", help="YYYYMMDDJJRR")
    target.add_argument("--date", help="YYYYMMDD")
    p.add_argument("--model-version", required=True, help="使う v2 のモデル版（既定は無し。明示が必要）")
    p.add_argument("--no-save", action="store_true", help="表示だけして保存しない")
    p.set_defaults(func=cmd_predict_win_v2)
