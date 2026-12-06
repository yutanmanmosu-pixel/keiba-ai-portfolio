"""本番用勝率モデル（Phase 3B）のコマンド。

    python -m keiba_ai build-features                 特徴量の構築・監査（既定は2024年まで。2025年は読まない）
    python -m keiba_ai train-production               2024年までで C・確率補正・期待値購入ルールを決め、本番モデルを学習
    python -m keiba_ai model-info [--details]         保存済みモデルの情報（設定・補正・係数・2024年の比較）
    python -m keiba_ai run-final-test                 2025年の最終テスト（1回だけ）
    python -m keiba_ai final-test-report              保存済みの最終テスト結果を表示
    python -m keiba_ai predict-win --date YYYYMMDD    出馬表へ予測して win_predictions に保存
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from keiba_ai import db
from keiba_ai.errors import KeibaAIError
from keiba_ai.jvlink_specs import parse_date_key, parse_race_key
from keiba_ai.production_eval import (
    POST_RACE_NOTICE,
    format_odds_bands,
    format_period_report,
    format_rule_table,
    rule_label,
)
from keiba_ai.production_features import FEATURE_SPECS
from keiba_ai.production_model import (
    DEFAULT_MODELS_DIR,
    Periods,
    ensure_final_test_allowed,
    final_test_log,
    format_final_test_text,
    load_bundle,
    load_final_test_report,
    model_dirs,
    resolve_model_dir,
    run_final_test,
    train_production,
    write_final_test_plan,
)
from keiba_ai.production_selection import (
    DEFAULT_CONFIG_PATH,
    load_production_config,
    promote_model,
    resolve_production_model,
    select_model_dir,
)

# 2025年の位置づけ（最終評価の計画・レポートに残す）
HOLDOUT_NOTE = (
    "結果指標を未確認の予約済みホールドアウト。2025年の行は、以前の処理（修正前のコード）で旧特徴量キャッシュに読み込まれたが、"
    "成績指標は集計・表示されておらず、C・確率補正α・期待値購入ルールの選択にも使用していない。"
    "そのため「完全に未読のテスト」ではない。旧キャッシュと旧モデルは評価前に削除した。"
)


def _selected_dir(args: argparse.Namespace) -> Path:
    """--model-version の指定があればそのモデル、無ければ本番モデル設定（config/production_model.json）が指すモデル。"""
    return select_model_dir(model_version=args.model_version, models_dir=Path(args.models_dir),
                            config_path=Path(args.production_config))


def _production_label(args: argparse.Namespace, version: str) -> str:
    if not args.model_version:
        return "本番モデル設定のモデル"
    try:
        production = load_production_config(Path(args.production_config)).model_version
    except KeibaAIError:
        return "明示したモデル（本番モデル設定は読めません）"
    return "明示したモデル（本番モデルと同じ）" if production == version else f"明示したモデル（本番モデルは {production}）"


def _require_db(path: str) -> None:
    if not Path(path).is_file():
        raise KeibaAIError(f"データベースが見つかりません: {path}")


def _cache_dir(args: argparse.Namespace) -> Path:
    return Path(args.features_dir) if args.features_dir else Path(args.db).parent / "features"


def _resources(started: float) -> str:
    from keiba_ai.production_service import peak_memory_mb

    peak = peak_memory_mb()
    return f"所要時間 {time.perf_counter() - started:.0f}秒" + (f"、最大メモリ 約{peak:,.0f}MB" if peak else "")


def _pct(value: object, digits: int = 2) -> str:
    return "―" if value is None else f"{float(value) * 100:.{digits}f}%"  # type: ignore[arg-type]


def _rule_text(rule: object) -> str:
    if not isinstance(rule, dict):
        return "不採用（見送り）"
    return rule_label(float(rule["threshold"]), rule.get("odds_cap"))  # type: ignore[arg-type]


# ---- build-features --------------------------------------------------------------------------------------


def cmd_build_features(args: argparse.Namespace) -> int:
    from keiba_ai.production_service import build_or_load_dataset, feature_audit, leak_check

    _require_db(args.db)
    to_date = parse_date_key(args.to_date).isoformat()
    started = time.perf_counter()
    with db.connect(args.db) as conn:
        build = build_or_load_dataset(conn, _cache_dir(args), to_date=to_date, rebuild=args.rebuild)
        leak = None if args.no_leak_check else leak_check(conn, args.leak_check_date, to_date=to_date)
    m = build.manifest
    print(f"特徴量の構築（JV-Link データのみ。2017年は履歴準備、2018年〜{to_date} を評価表に保存）")
    print(f"  {'キャッシュを使用' if build.from_cache else '新しく作成'}: {_cache_dir(args) / str(m['file'])}")
    print(f"  特徴量の版: {m['feature_set_version']}  キャッシュキー: {str(m['cache_key'])[:16]}")
    print(f"  SQL の読込期間: {m['source_query']['from']} 〜 {m['source_query']['to']}  読み込んだ最終開催日: {m['source_max_race_date']}")  # type: ignore[index]
    print(f"  材料の行数（中央10場）: {m['source_rows']:,}  評価表: {m['dataset_rows']:,}行 / {m['dataset_races']:,}レース")
    if not build.from_cache:
        s = m["seconds"]
        print(f"  作成時間: SQL読込 {s['load_sql']}秒 / 特徴量 {s['features']}秒 / 対象行の選択 {s['prepare']}秒")  # type: ignore[index]
    print("  除外したレース: " + "、".join(f"{k} {v}" for k, v in sorted(m["races_excluded_by_reason"].items())))  # type: ignore[union-attr]
    print("  除外した行（異常区分）: " + "、".join(f"{k} {v}" for k, v in sorted(m["rows_excluded_by_abnormal_code"].items())))  # type: ignore[union-attr]
    print("  負け（目的変数0）として残した行: " + "、".join(f"{k} {v}" for k, v in sorted(m["abnormal_rows_kept"].items())))  # type: ignore[union-attr]
    audit = feature_audit(build.dataset)
    years = list(audit["by_year"])  # type: ignore[arg-type]
    print("\n[年別の評価表]（結果・オッズは表示しません）")
    for year, item in audit["by_year"].items():  # type: ignore[union-attr]
        print(f"  {year}: {item['races']:>5}レース {item['rows']:>6}行")
    shown = [y for y in (years[0], years[-1]) if y] if years else []
    print(f"\n[数値の特徴量] 欠損率（全体 / {' / '.join(shown)}年）・平均")
    for spec in FEATURE_SPECS:
        if spec.kind != "numeric":
            continue
        item = audit["numeric"][spec.name]  # type: ignore[index]
        by_year = item["missing_pct_by_year"]
        mean = "―" if item["mean"] is None else f"{item['mean']:.3f}"
        per_year = " / ".join(f"{by_year.get(y, '―')}%" for y in shown)
        print(f"  {spec.name:<26} {item['missing_pct']:5.1f}% / {per_year}  平均 {mean}  {spec.description}")
    print("\n[カテゴリの特徴量]")
    for name, item in audit["categorical"].items():  # type: ignore[union-attr]
        print(f"  {name}: {item['levels']}種類  " + "、".join(f"{k} {v}" for k, v in item["top"].items()))
    print("\n[未来情報の検査]")
    print("  当該レースの列は出走前の表（jv_races / jv_runners）の出馬表項目だけ。着順・異常区分・タイム・上がり・確定オッズ・人気・払戻・馬体重は入力にしません。")
    if leak is not None:
        result = "一致（当日以降の結果を消しても特徴量は同じ）" if not leak["mismatched_features"] else "不一致: " + "、".join(leak["mismatched_features"])  # type: ignore[arg-type]
        print(f"  実データ検査 {leak['check_date']}（{leak['rows']}行）: {result}")
        if leak["mismatched_features"]:
            print(f"\n{_resources(started)}")
            raise KeibaAIError("未来情報の検査で不一致がありました。学習に進まないでください。")
    print(f"\n{_resources(started)}")
    return 0


# ---- train-production ------------------------------------------------------------------------------------


def format_selection(selection: dict[str, object]) -> str:
    """selection.json（2024年までで決めた設定と、その根拠の比較）を表示用の文字列にする。"""
    lines: list[str] = []
    c = selection["c_selection"]
    assert isinstance(c, dict)
    lines.append("[C の選択]（2018〜2023年で学習 → 2024年の Log Loss）")
    for row in c["candidates"]:
        lines.append(f"  C={row['C']:<5} 補正前 q/Σq: {row['valid_log_loss_p']:.5f}  q: {row['valid_log_loss_q']:.5f}"
                     f"  反復{row['iterations']}回 {row['fit_seconds']}秒")
    lines.append(f"  選択: C={c['selected_c']}（{c['rule']}）")

    cal = selection["calibration"]
    assert isinstance(cal, dict)
    lines.append("\n[確率補正]")
    lines.append(f"  式: {cal['formula']}")
    lines.append(f"  α の決め方: {cal['objective']}")
    lines.append(f"  {cal['fit_data_note']}")
    lines.append("  時系列 fold（各年を、その前年までだけで学習したモデルで予測）:")
    for fold in cal["folds"]:
        lines.append(f"    学習 {fold['fit_years']}（{fold['fit_rows']:,}行、最終 {fold['fit_max_race_date']}）"
                     f" → 予測 {fold['predict_year']}（{fold['predict_rows']:,}行、最初 {fold['predict_min_race_date']}）")
    lines.append(f"  選択された α = {cal['alpha']}（out-of-fold {cal['oof_rows']:,}行 / {cal['oof_races']:,}レース。"
                 f"勝ち馬の負の対数尤度/レース: α=1 {cal['oof_nll_per_race_alpha_1']:.4f} → {cal['oof_nll_per_race_selected_alpha']:.4f}）")
    oof = cal["oof_comparison"]
    lines.append(f"  out-of-fold（2019〜2023年）: LogLoss 補正前 {oof['before']['normalized_uncalibrated_p']['log_loss']:.5f}"
                 f" → 補正後 {oof['after']['normalized_p']['log_loss']:.5f} / Brier {oof['before']['normalized_uncalibrated_p']['brier_score']:.5f}"
                 f" → {oof['after']['normalized_p']['brier_score']:.5f}")

    valid = cal["valid_2024_comparison"]
    before, after = valid["before"], valid["after"]
    lines.append("\n[補正前後の比較: 2024年]（C 選択モデル＝2018〜2023年で学習。α は2024年を使わずに決定）")
    lines.append(f"  LogLoss 補正前 {before['normalized_p']['log_loss']:.5f} → 補正後 {after['normalized_p']['log_loss']:.5f}"
                 f"  / Brier {before['normalized_p']['brier_score']:.5f} → {after['normalized_p']['brier_score']:.5f}"
                 f"  / ROC-AUC {before['normalized_p']['roc_auc']:.4f} → {after['normalized_p']['roc_auc']:.4f}")
    market = after["market_subset"]["market_implied"]
    if market:
        lines.append(f"  参考: 確定オッズ逆数（事後比較） LogLoss {market['log_loss']:.5f} / Brier {market['brier_score']:.5f}")
    lines.append(f"  推定勝率1位の勝率: {_pct(before['top_pick_win_rate']['model_p'], 1)}（補正はレース内の順位を変えません）")
    lines.append(f"  LogLoss 生の確率q {before['raw_q']['log_loss']:.5f} / Brier {before['raw_q']['brier_score']:.5f}（レース内で合計1にしていない値）")
    lines.append("  確率帯別（生の確率q の帯 ／ 補正前 q/Σq の帯 ／ 補正後 p の帯 → 件数・予測平均・実勝率）:")
    for qb, b, a in zip(before["calibration_q"], before["calibration_p"], after["calibration_p"]):
        raw = f"{qb['count']:>6}件 予測{_pct(qb['mean_predicted'])} 実{_pct(qb['actual_win_rate'])}" if qb["count"] else "     0件"
        left = f"{b['count']:>6}件 予測{_pct(b['mean_predicted'])} 実{_pct(b['actual_win_rate'])}" if b["count"] else "     0件"
        right = f"{a['count']:>6}件 予測{_pct(a['mean_predicted'])} 実{_pct(a['actual_win_rate'])}" if a["count"] else "     0件"
        lines.append(f"    {b['range']}: {raw} ／ {left} ／ {right}")
    lines.append(f"  確定オッズ帯別（{POST_RACE_NOTICE}）:")
    lines += format_odds_bands(valid["odds_bands"]["rows"], (("q", "q"), ("p_uncalibrated", "補正前p"), ("p", "補正後p")))
    lines.append("  確定オッズ帯別（out-of-fold 2019〜2023年・補正後αを適用）:")
    lines += format_odds_bands(oof["odds_bands"], (("q", "q"), ("p_uncalibrated", "補正前p"), ("p", "補正後p")))

    rules = selection["rule_selection"]
    assert isinstance(rules, dict)
    lines.append(f"\n[期待値購入ルールの候補: 2024年・補正後p]（{POST_RACE_NOTICE}）")
    lines.append(f"  規則: {rules['definition']}")
    lines.append(f"  採否の条件: {rules['adoption_criteria']}")
    lines += format_rule_table(rules["table_2024"], monthly=True)
    lines.append("  参考: 補正前pで同じ候補を比べた場合")
    lines += format_rule_table(valid["rule_table_before_calibration"])
    lines.append(f"\n[決定] 期待値購入ルール: {rules['status']}{'（' + _rule_text(rules['adopted']) + '）' if rules['adopted'] else ''}")
    lines.append(f"  理由: {rules['reason']}")
    return "\n".join(lines)


def cmd_train_production(args: argparse.Namespace) -> int:
    from keiba_ai.production_service import build_or_load_dataset

    _require_db(args.db)
    started = time.perf_counter()
    periods = Periods()
    models_dir = Path(args.models_dir)
    if final_test_log(models_dir):
        print("注意: 2025年の最終テストは既に実行済みです。新しく学習するモデルの2025年成績は「未使用テスト」ではありません。")
    with db.connect(args.db) as conn:
        # 学習・検証では 2024-12-31 までしかデータベースから読まない（2025年の行は読み込まない）
        build = build_or_load_dataset(conn, _cache_dir(args), to_date=periods.valid_to, rebuild=args.rebuild_features)
    frame = build.dataset.frame
    m = build.manifest
    data_info = {
        "feature_cache_key": m["cache_key"],
        "source_fingerprint": m["source_fingerprint"],
        "source_query": m["source_query"],
        "source_max_race_date": m["source_max_race_date"],
        "races_excluded_by_reason": m["races_excluded_by_reason"],
    }
    print(f"データの読込: SQL {m['source_query']['from']} 〜 {m['source_query']['to']}（最終開催日 {m['source_max_race_date']}）"  # type: ignore[index]
          f"  評価表 {len(frame):,}行（{frame['race_date'].min()} 〜 {frame['race_date'].max()}）。2025年は読み込んでいません。")
    result = train_production(frame, models_dir=models_dir, periods=periods, data_info=data_info)
    selection = json.loads((result.model_dir / "selection.json").read_text(encoding="utf-8"))
    print("\n" + format_selection(selection))
    print(f"\n設定を保存しました: {result.model_dir / 'selection.json'}")
    print(f"  SHA-256: {result.metadata['selection_sha256']}")
    print(f"本番モデル（{periods.train_from}〜{periods.valid_to} で再学習、α={result.metadata['calibration']['alpha']}）: "  # type: ignore[index]
          f"{result.model_dir / 'model.joblib'}")
    print(f"  SHA-256: {result.metadata['model_sha256']}")
    print("\n" + format_period_report("2024年 検証（2018〜2023年で学習・補正後p）", result.validation_report))
    print(f"\n学習の内訳: {result.metadata['timing_seconds']}  {_resources(started)}")
    print("2025年の最終テストは実行していません（run-final-test は明示的に実行したときだけ動きます）。")
    return 0


# ---- model-info ------------------------------------------------------------------------------------------


def cmd_model_info(args: argparse.Namespace) -> int:
    from keiba_ai.production_eval import format_settlement
    from keiba_ai.production_model import coefficients

    models_dir = Path(args.models_dir)
    dirs = model_dirs(models_dir)
    bundle = load_bundle(_selected_dir(args))
    m = bundle.metadata
    print(f"モデル: {m['version']}（{_production_label(args, bundle.version)}。{models_dir} の保存済み {len(dirs)}件）")
    print(f"  作成日時: {m['created_at']}")
    print(f"  学習期間: {m['training_period']['from']}〜{m['training_period']['to']}（{m['training_period']['note']}）")  # type: ignore[index]
    print(f"  C: {m['selected_c']}  確率補正 α: {bundle.calibration_alpha}（{'補正なし' if 'calibration' not in m else m['calibration']['formula']}）")  # type: ignore[index]
    status = m.get("ev_rule_status", "閾値のみの旧形式")
    print(f"  期待値購入ルール: {_rule_text(bundle.ev_rule)}（{status}）")
    print(f"  特徴量の版: {m['feature_set_version']}  特徴量 {len(m['features'])}個")  # type: ignore[arg-type]
    for f in m["features"]:  # type: ignore[attr-defined]
        print(f"    {f['name']:<26} {'数値' if f['kind'] == 'numeric' else 'カテゴリ'}  {'当該レース' if f['origin'] == 'current_race' else '過去走'}  {f['description']}")
    data = m["data"]
    print(f"  データ: 学習 {data['train_rows']:,}行/{data['train_races']:,}レース、検証 {data['valid_rows']:,}行/{data['valid_races']:,}レース"  # type: ignore[index]
          f"  特徴量キャッシュ {str(data['feature_cache_key'])[:16]}  読込期間 {data.get('source_query', '記録なし')}"  # type: ignore[union-attr]
          f"  使用した最終開催日 {data.get('max_race_date_used', data.get('source_max_race_date', '記録なし'))}")  # type: ignore[union-attr]
    print(f"  selection.json SHA-256: {m['selection_sha256']}（照合済み）")
    print(f"  model.joblib   SHA-256: {m['model_sha256']}（照合済み）")
    print(f"  学習時間: {m['timing_seconds']}  パッケージ: {m['versions']}")
    report = load_final_test_report(bundle)
    print(f"  最終テスト: {report['final_test']['status'] + ' ' + report['final_test']['run_at'] if report else '未実行'}")  # type: ignore[index]
    print(f"\n係数の大きい入力（上位{args.top}。標準化後の数値・OneHot に対する係数。モデル内部の判断材料で、因果関係ではありません）:")
    for row in coefficients(bundle.model)[: args.top]:
        print(f"  {row['coefficient']:+.3f}  {str(row['input']).split('__', 1)[-1]}")
    selection = json.loads((bundle.model_dir / "selection.json").read_text(encoding="utf-8"))
    if args.details and "calibration" in selection:
        print("\n" + format_selection(selection))
    elif "threshold_selection" in selection:  # 補正導入前の版
        print("\n[2024年の閾値比較（旧形式）]")
        for row in selection["threshold_selection"]["table_2024"]:
            print("  " + format_settlement(f"閾値{row['threshold']:.2f}", row))
    else:
        print(f"\n2024年の補正前後の比較・購入ルール候補は --details で表示します（決定: {selection['rule_selection']['status']}）。")
    if args.validation_report:
        validation = json.loads((bundle.model_dir / "validation_report.json").read_text(encoding="utf-8"))
        print("\n" + format_period_report("2024年 検証", validation))
    return 0


# ---- final test ------------------------------------------------------------------------------------------


def cmd_run_final_test(args: argparse.Namespace) -> int:
    from keiba_ai.production_service import build_or_load_dataset

    _require_db(args.db)
    started = time.perf_counter()
    models_dir = Path(args.models_dir)
    bundle = load_bundle(_selected_dir(args))
    periods = Periods(**bundle.metadata["periods"])  # type: ignore[arg-type]
    print(f"最終テスト: モデル {bundle.version}  C={bundle.metadata['selected_c']}  α={bundle.calibration_alpha}"
          f"  期待値購入ルール={_rule_text(bundle.ev_rule)}（学習時に固定・ハッシュ照合）")
    ensure_final_test_allowed(models_dir, args.allow_rerun)  # 実行済みなら2025年を読む前に止まる
    # 2025年を読む前に、固定した設定・ハッシュ・特徴量定義・データ期間を読み取り専用で保存する
    plan_path, plan_sha = write_final_test_plan(bundle, holdout_note=HOLDOUT_NOTE)
    print(f"評価計画を保存しました（読み取り専用）: {plan_path}  SHA-256 {plan_sha}")
    with db.connect(args.db) as conn:
        build = build_or_load_dataset(conn, _cache_dir(args), to_date=periods.test_to)
    report = run_final_test(bundle, build.dataset.frame, models_dir=models_dir, allow_rerun=args.allow_rerun,
                            holdout_note=HOLDOUT_NOTE)
    print("\n" + format_final_test_text(report))
    print(f"保存（読み取り専用）: {final_test_log(models_dir)[-1]}")
    print(_resources(started))
    return 0


def cmd_final_test_report(args: argparse.Namespace) -> int:
    bundle = load_bundle(_selected_dir(args))
    report = load_final_test_report(bundle)
    if report is None:
        print(f"モデル {bundle.version} の最終テストはまだ実行していません。")
        print("  設定を確定させてから python -m keiba_ai run-final-test を1回だけ実行してください。")
        return 0
    text = bundle.model_dir / "final_test_report.txt"
    print(text.read_text(encoding="utf-8") if text.is_file() else format_final_test_text(report))
    return 0


# ---- set-production-model -------------------------------------------------------------------------------


def cmd_set_production_model(args: argparse.Namespace) -> int:
    config_path = Path(args.production_config)
    model_dir = resolve_model_dir(Path(args.models_dir), args.model_version)
    bundle = load_bundle(model_dir)  # selection.json・model.joblib の SHA-256 と特徴量一覧を照合する
    try:
        current = load_production_config(config_path).model_version if config_path.is_file() else "（未登録）"
    except KeibaAIError:
        current = "（読めない設定）"
    print(f"本番モデルの変更: {current} → {bundle.version}")
    print(f"  特徴量版 {bundle.metadata['feature_set_version']}  model.joblib SHA-256 {bundle.metadata['model_sha256']}")
    if not args.confirm:
        print("  --confirm が無いため、本番モデル設定は変更していません。")
        return 1
    config, previous = promote_model(model_dir=model_dir, config_path=config_path, note=args.note)
    resolve_production_model(config_path)  # 書き込んだ設定で本番モデルを解決できることを確かめる
    print(f"  本番モデル設定を更新しました: {config_path}（以前: {previous.model_version if previous else '未登録'}、選択日時 {config.selected_at}）")
    return 0


# ---- predict-win -----------------------------------------------------------------------------------------


def _now() -> datetime:
    """現在時刻（タイムゾーン付き）。テストで差し替える。"""
    return datetime.now().astimezone()


def cmd_predict_win(args: argparse.Namespace) -> int:
    from keiba_ai.prediction_timing import split_started_races
    from keiba_ai.production_service import history_gap_warning, predict_and_save, target_races

    _require_db(args.db)
    started = time.perf_counter()
    bundle = load_bundle(_selected_dir(args))
    with db.connect(args.db) as conn:
        if args.race_key:
            races = target_races(conn, race_key=parse_race_key(args.race_key).raw)
        else:
            races = target_races(conn, race_date=parse_date_key(args.date).isoformat())
        if races.empty:
            raise KeibaAIError("指定したレースの出馬表が保存されていません。",
                               "先に fetch-week または fetch-race で出馬表を取得してください。")
        now = _now()
        races, blocked = split_started_races(races, now)  # 発走時刻以後（不明を含む）のレースには予測を保存しない
        outcome = predict_and_save(conn, bundle, races, save=not args.no_save, explain=args.explain,
                                   predicted_at=now.isoformat(timespec="seconds"))
        outcome.skipped_races.update(blocked)
    print(f"予測: モデル {bundle.version}（{_production_label(args, bundle.version)}）  予測時刻 {outcome.predicted_at}  α={bundle.calibration_alpha}"
          f"  期待値購入ルール {_rule_text(bundle.ev_rule)}")
    warning = history_gap_warning(outcome)
    if warning:
        print(f"\n*** 警告: {warning} ***\n")
    for key, reason in sorted(outcome.skipped_races.items()):
        print(f"  {key}: 予測しません（{reason}）")
    table = outcome.table
    for key, rows in (table.groupby("race_key", sort=True) if not table.empty else []):
        scratched = outcome.scratched.get(str(key))
        print(f"\n  {key}  {len(rows)}頭" + (f"（取消・除外で除いた馬番: {', '.join(scratched)}）" if scratched else ""))
        for r in rows.sort_values(["p", "horse_number"], ascending=[False, True]).itertuples(index=False):
            note = "履歴なし" if r.flag_no_history else f"過去{int(r.career_starts)}走"
            line = f"    {int(r.horse_number):>2} {str(r.horse_name or ''):<12} p {r.p:.3f}  q {r.q:.3f}  {note}"
            if args.explain:
                line += f"  主な寄与: {r.contributions}"
            print(line)
    if args.explain:
        print("\n  ※寄与はモデル内部の判断材料（係数×標準化後の入力）で、因果関係ではありません。")
    if args.no_save:
        print("\n  --no-save のため保存していません。")
    else:
        print(f"\n  win_predictions に {outcome.saved_rows}行を追記しました（過去の予測は上書きしません）。")
        print("  期待値: python -m keiba_ai expected-value --race-key <YYYYMMDDJJRR>（先に fetch-odds で最新オッズを取得）")
    print(f"  {_resources(started)}")
    return 0


def add_production_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    def common(p: argparse.ArgumentParser, *, features: bool = False) -> None:
        p.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="モデルの保存先（既定: %(default)s）")
        p.add_argument("--production-config", default=str(DEFAULT_CONFIG_PATH),
                       help="本番モデル設定ファイル（既定: %(default)s。--model-version が無いときに使うモデル）")
        if features:
            p.add_argument("--features-dir", help="特徴量キャッシュの保存先（既定: DB と同じフォルダの features）")

    p = sub.add_parser("build-features", help="本番モデルの特徴量を構築・キャッシュし、欠損と未来情報を監査する")
    common(p, features=True)
    p.add_argument("--to-date", default="20241231", help="読み込む最終開催日 YYYYMMDD（既定: %(default)s。最終テスト期間は読まない）")
    p.add_argument("--rebuild", action="store_true", help="キャッシュがあっても作り直す")
    p.add_argument("--leak-check-date", default="2024-06-01", help="実データで未来情報を検査する開催日（YYYY-MM-DD。既定: %(default)s）")
    p.add_argument("--no-leak-check", action="store_true", help="実データの未来情報検査を省略する")
    p.set_defaults(func=cmd_build_features)

    p = sub.add_parser("train-production", help="2024年までで C・確率補正・期待値購入ルールを決め、2018〜2024年で本番モデルを学習・保存する")
    common(p, features=True)
    p.add_argument("--rebuild-features", action="store_true", help="特徴量キャッシュを作り直す")
    p.set_defaults(func=cmd_train_production)

    p = sub.add_parser("model-info", help="保存済みの本番モデルの設定・補正・特徴量・係数を表示する")
    common(p)
    p.add_argument("--model-version", help="表示するモデル版（既定: 本番モデル設定ファイル config/production_model.json が指すモデル。最新のモデルを自動では選ばない）")
    p.add_argument("--top", type=int, default=20, help="表示する係数の数（既定: %(default)s）")
    p.add_argument("--details", action="store_true", help="2024年の補正前後の比較と購入ルール候補の表を表示する")
    p.add_argument("--validation-report", action="store_true", help="2024年検証の詳細レポートも表示する")
    p.set_defaults(func=cmd_model_info)

    p = sub.add_parser("run-final-test", help="2025年の最終テストを1回だけ実行する（実行済みなら止まる）")
    common(p, features=True)
    p.add_argument("--model-version", help="対象のモデル版（既定: 本番モデル設定ファイル config/production_model.json が指すモデル。最新のモデルを自動では選ばない）")
    p.add_argument("--allow-rerun", action="store_true", help="実行済みでも再実行する（結果は再実行として記録）")
    p.set_defaults(func=cmd_run_final_test)

    p = sub.add_parser("final-test-report", help="保存済みの2025年最終テスト結果を表示する（再計算しない）")
    common(p)
    p.add_argument("--model-version", help="対象のモデル版（既定: 本番モデル設定ファイル config/production_model.json が指すモデル。最新のモデルを自動では選ばない）")
    p.set_defaults(func=cmd_final_test_report)

    p = sub.add_parser("set-production-model", help="本番モデルを明示的に変更する（本番モデル設定ファイルを書き換える唯一の操作）")
    common(p)
    p.add_argument("--model-version", required=True, help="本番にするモデル版（--models-dir の中から探す）")
    p.add_argument("--note", default="", help="変更理由などのメモ（秘密情報は書かない）")
    p.add_argument("--confirm", action="store_true", help="確認済みとして設定ファイルを書き換える（無ければ内容を表示して止まる）")
    p.set_defaults(func=cmd_set_production_model)

    p = sub.add_parser("predict-win", help="保存済みの出馬表に勝率を予測し、win_predictions に追記する")
    common(p)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--race-key", help="YYYYMMDDJJRR（1レース）")
    target.add_argument("--date", help="YYYYMMDD（その日の対象レースすべて）")
    p.add_argument("--model-version", help="使うモデル版（既定: 本番モデル設定ファイル config/production_model.json が指すモデル。最新のモデルを自動では選ばない）")
    p.add_argument("--explain", action="store_true", help="各馬の主な入力寄与を表示する")
    p.add_argument("--no-save", action="store_true", help="表示だけして保存しない")
    p.set_defaults(func=cmd_predict_win)
