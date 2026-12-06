"""v3 LightGBM のコマンド: train-lgbm（学習・保存）/ evaluate-lgbm（v1・v2 との比較評価）。

本番モデル設定（config/production_model.json）・v2 の前向き評価の登録（models/v2/forward-2026）は変更しない。
"""

from __future__ import annotations

import argparse
import json
import stat
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from keiba_ai import db
from keiba_ai.errors import KeibaAIError

DEFAULT_ARCHIVE = Path.home() / "Documents" / "keiba-ai-archive" / "v2-comparison-2024"


def _now() -> datetime:
    return datetime.now().astimezone()


def _write_read_only(path: Path, payload: object) -> None:
    if path.exists():
        raise KeibaAIError(f"すでにあります（上書きしません）: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    path.chmod(stat.S_IREAD)


def cmd_train_lgbm(args: argparse.Namespace) -> int:
    from keiba_ai.feature_sets import get_feature_set
    from keiba_ai.lgbm_evaluation import training_frame_v3
    from keiba_ai.production_model_lgbm import LgbmPeriods, _period, save_lgbm_model, select_lgbm

    periods = LgbmPeriods()
    models_dir = Path(args.models_dir)
    started = time.perf_counter()
    with db.connect(args.db) as conn:
        frame = training_frame_v3(conn, to_date=periods.final_fit_to)  # SQL の上限は 2024-12-31（2025年以降は読まない）
    print(f"学習データ: {len(frame):,}行 / {frame['race_id'].nunique():,}レース（{frame['race_date'].min()}〜{frame['race_date'].max()}）"
          f"  作成 {time.perf_counter() - started:.0f}秒")
    feature_set = get_feature_set("jv-features-v3")
    fit_rows = _period(frame, periods.fit_from, periods.select_fit_to)
    select_rows = _period(frame, periods.select_from, periods.select_to)
    print(f"設定の選択: {periods.fit_from}〜{periods.select_fit_to} で学習 → {periods.select_from[:4]}年で比較（{len(fit_rows):,}行 → {len(select_rows):,}行）")
    selection = select_lgbm(feature_set, fit_rows, select_rows)
    for c in selection["candidates"]:  # type: ignore[union-attr]
        print(f"  {c['params']}  本数 {c['best_n_estimators']:>4}  2023年 LogLoss(p) {c['best_select_log_loss_p']:.6f}  {c['seconds']}秒")
    print(f"  選択: {selection['selected_params']}")
    info = {"feature_rows": int(len(frame))}
    for role, fit_to in (("dev", periods.dev_fit_to), ("final", periods.final_fit_to)):
        rows = frame[frame["race_date"] <= fit_to].reset_index(drop=True)
        result = save_lgbm_model(rows, models_dir=models_dir, role=role, fit_to=fit_to, selection=selection, periods=periods,
                                 data_info=info, now=_now())
        print(f"保存（{role}・{fit_to[:4]}年まで学習）: {result.model_dir}  α={result.metadata['calibration']['alpha']}")  # type: ignore[index]
    print(f"所要時間 {time.perf_counter() - started:.0f}秒。本番モデル設定は変更していません。")
    return 0


def _find(models_dir: Path, role: str, version: str | None) -> Path:
    if version:
        path = models_dir / version
        if not (path / "metadata.json").is_file():
            raise KeibaAIError(f"モデルがありません: {path}")
        return path
    matches = sorted(p for p in models_dir.glob(f"win-lgbm-v3-{role}-*") if (p / "metadata.json").is_file())
    if not matches:
        raise KeibaAIError(f"LightGBM の {role} モデルがありません。先に train-lgbm を実行してください。")
    return matches[-1]


def cmd_evaluate_lgbm(args: argparse.Namespace) -> int:
    import numpy as np

    from keiba_ai.forward_v2 import load_forward_bundle
    from keiba_ai.lgbm_evaluation import (
        archive_model_dir,
        build_evaluation_data,
        jockey_inexperience_report,
        leak_check_v3,
        model_probabilities,
        model_report,
        paired_race_difference,
    )
    from keiba_ai.production_model_v2 import load_bundle_v2
    from keiba_ai.production_selection import select_model_dir

    models_dir = Path(args.models_dir)
    dev_dir, final_dir = _find(models_dir, "dev", args.dev_version), _find(models_dir, "final", args.final_version)
    started = time.perf_counter()
    with db.connect(args.db) as conn:
        to_date = args.to_date or str(conn.execute(
            "SELECT MAX(ra.race_date) FROM jv_runner_results re JOIN jv_races ra ON ra.race_id = re.race_id").fetchone()[0])
        data = build_evaluation_data(conn, to_date=to_date)
        _, forward_v2 = load_forward_bundle(Path(args.forward_dir))
        v1_dir = select_model_dir(model_version=None, models_dir=Path("models") / "production", config_path=Path(args.production_config))
    frame = data.frame
    print(f"評価行: {len(frame):,}行（{frame['race_date'].min()}〜{frame['race_date'].max()}）  作成 {time.perf_counter() - started:.0f}秒")
    report: dict[str, object] = {"created_at": _now().isoformat(timespec="seconds"), "to_date": to_date,
                                 "metric_note": "p はレース内合計1。race_log_loss = 勝ち馬の −log p の平均。Accuracy は使わない。"}

    # 開発用（2024年）: 2023年まで学習した3モデル
    dev = frame[(frame["race_date"] >= "2024-01-01") & (frame["race_date"] <= "2024-12-31")].reset_index(drop=True)
    dev_models = {"lgbm_v3": load_bundle_v2(dev_dir)}
    archive = Path(args.archive)
    for name, prefix in (("hgb_v2", "win-hgb-v2"), ("logreg_v1", "win-logreg-v1")):
        path = archive_model_dir(archive, prefix)
        if path is not None:
            dev_models[name] = load_bundle_v2(path)
    dev_p = {name: model_probabilities(bundle, dev) for name, bundle in dev_models.items()}
    report["development_2024"] = {
        "population": "2024年の予測対象レース（学習・選択・補正に2024年を使っていない3モデル）",
        "models": {name: {"version": b.version, **model_report(dev, dev_p[name])} for name, b in dev_models.items()},
        "paired_lgbm_minus_hgb_v2": paired_race_difference(dev, dev_p["lgbm_v3"], dev_p["hgb_v2"]) if "hgb_v2" in dev_p else None,
        "jockey_inexperience": jockey_inexperience_report(dev, dev_p),
    }

    # 未使用期間（2025年〜）: 2024年まで学習した3モデル
    hold = frame[frame["race_date"] >= "2025-01-01"].reset_index(drop=True)
    hold_models = {"lgbm_v3": load_bundle_v2(final_dir), "hgb_v2_forward": forward_v2}
    hold_p = {name: model_probabilities(bundle, hold) for name, bundle in hold_models.items()}
    v1_p = _v1_probabilities(v1_dir, hold)
    if v1_p is not None:
        hold_p["logreg_v1_production"] = v1_p
    report["holdout_2025_on"] = {
        "population": f"2025-01-01〜{to_date} の予測対象レース（3モデルとも2024年までの学習で、この期間を見ていない）",
        "models": {name: {"version": hold_models[name].version if name in hold_models else v1_dir.name, **model_report(hold, p)}
                   for name, p in hold_p.items()},
        "paired_lgbm_minus_hgb_v2": paired_race_difference(hold, hold_p["lgbm_v3"], hold_p["hgb_v2_forward"]),
        "paired_lgbm_minus_v1": paired_race_difference(hold, hold_p["lgbm_v3"], hold_p["logreg_v1_production"]) if v1_p is not None else None,
        "jockey_inexperience": jockey_inexperience_report(hold, hold_p),
    }
    checks = [leak_check_v3(data.source, d) for d in args.leak_check_dates]
    report["leak_checks_v3"] = checks
    report["probability_sums"] = {name: float(np.abs(
        hold.assign(p=p).groupby("race_id")["p"].sum() - 1).max()) for name, p in hold_p.items()}

    for section in ("development_2024", "holdout_2025_on"):
        print(f"\n[{section}] {report[section]['population']}")  # type: ignore[index]
        for name, m in report[section]["models"].items():  # type: ignore[index]
            print(f"  {name:22s} races {m['races']:>6,}  race-LogLoss {m['race_log_loss']:.4f}  LogLoss {m['log_loss']:.5f}"
                  f"  Brier {m['brier_score']:.5f}  AUC {m['roc_auc']:.4f}  1位的中 {m['top1_win_rate']:.3f}")
    out = models_dir / "evaluations" / f"evaluation-{_now():%Y%m%d-%H%M%S}.json"
    _write_read_only(out, report)
    print(f"\n未来情報の検査: {[(c['check_date'], c['mismatched_after_removing_results']) for c in checks]}")
    print(f"保存（読み取り専用）: {out}")
    return 0


def _v1_probabilities(v1_dir: Path, rows):  # noqa: ANN001, ANN202
    """v1 本番モデル（jv-features-v1。v2 の表の v1 部分）の p。"""
    from keiba_ai.production_model import load_bundle, predict_frame
    from keiba_ai.production_features import FEATURE_NAMES as V1_NAMES

    bundle = load_bundle(v1_dir)
    features = rows.loc[:, ["race_id", "race_date", "horse_id", "horse_number", *V1_NAMES]]
    return predict_frame(bundle, features)["p"].to_numpy(dtype=float)


def cmd_evaluate_v4(args: argparse.Namespace) -> int:
    """v4 候補（新特徴量・市場補正型勝率・最終オッズ予測・EV1位＋見送り閾値）の総合評価。v3 は変更しない。"""
    import hashlib

    import joblib

    from keiba_ai import v4_runner

    models_dir = Path(args.models_dir)
    final_v3 = _find(models_dir, "final", None)
    params = json.loads((final_v3 / "metadata.json").read_text(encoding="utf-8"))["params"]
    with db.connect(args.db) as conn:
        report = v4_runner.run(conn, v3_params=params)
    artifacts = report.pop("_artifacts")
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    directory = models_dir / "candidates" / f"timepoint-v4-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    files = {"base_model.joblib": artifacts["base_model"], "final_odds_model.joblib": artifacts["final_odds_model"],
             **{f"win_model_{slot}.joblib": model for slot, model in artifacts["win_models"].items()}}
    shas = {}
    for name, obj in files.items():
        joblib.dump(obj, directory / name)
        shas[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    from keiba_ai.feature_sets import get_feature_set

    fs = get_feature_set(artifacts["base_feature_set"])
    meta = {
        "version": f"timepoint-v4-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
        "base_feature_set_version": fs.version, "base_feature_definition_sha256": fs.definition_sha256(),
        "base_alpha": artifacts["base_alpha"], "base_params": artifacts["base_params"], "base_column": artifacts["base_column"],
        "base_training": "2018〜2024年（v3 と同じ設定。α は2021〜2023年の時系列 out-of-fold）",
        "win_model_method": artifacts["win_models"]["10"].method,
        "win_model_training": "2021〜2023年で学習・2024年で方式・木の本数・α を選択（2025・2026年は評価だけ）",
        "final_odds_target": artifacts["final_odds_model"].target, "sha256": shas,
        "evaluation": f"v4-evaluation-{stamp}.json",
    }
    (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    saved = {"candidate": str(directory)}
    report["saved_candidates"] = saved
    out = models_dir / "evaluations" / f"v4-evaluation-{stamp}.json"
    _write_read_only(out, report)
    print(f"保存（読み取り専用）: {out}")
    return 0


def cmd_evaluate_v5(args: argparse.Namespace) -> int:
    """v5 候補の総合評価と保存（有効にはしない。v4 が有効なまま）。"""
    import hashlib

    import joblib

    from keiba_ai import v5_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v4-baseline.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        report = v5_runner.run(conn, params=baseline["base_params"], v4_meta=baseline)
    artifacts = report.pop("_artifacts")
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    directory = models_dir / "candidates" / f"timepoint-v5-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    files = {"base_model.joblib": artifacts["base_model"], "final_odds_model.joblib": artifacts["final_odds_model"],
             "final_odds_conservative.joblib": artifacts["final_odds_conservative"], "market_model.joblib": artifacts["market_model"],
             **{f"win_model_{slot}.joblib": model for slot, model in artifacts["win_models"].items()}}
    shas = {}
    for name, obj in files.items():
        joblib.dump(obj, directory / name)
        shas[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    from keiba_ai.production_features_v5 import definition_sha256 as v5_sha

    meta = {"version": f"timepoint-v5-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
            "base_feature_set_version": "jv-features-v5", "base_feature_names": artifacts["base_features"],
            "base_feature_definition_sha256": v5_sha(), "base_alpha": artifacts["base_alpha"], "base_params": baseline["base_params"],
            "base_column": "base_logit_v5", "sha256": shas, "evaluation": f"v5-evaluation-{stamp}.json",
            "baseline": "baselines/v4-baseline.json", "status": "候補（有効化していない。v4 が有効）"}
    (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report["saved_candidate"] = str(directory)
    out = models_dir / "evaluations" / f"v5-evaluation-{stamp}.json"
    _write_read_only(out, report)
    print(f"保存（読み取り専用）: {out}")
    return 0


def cmd_evaluate_v6(args: argparse.Namespace) -> int:
    """v6 候補（着差・内容評価・トリップ・コース形状・キャリア）の評価と保存。有効化はしない（本番は v5 のまま）。"""
    import hashlib

    import joblib

    from keiba_ai import v6_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        report = v6_runner.run(conn, params=baseline["base_params"], v5_meta=baseline)
    artifacts = report.pop("_artifacts")
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    directory = models_dir / "candidates" / f"base-v6-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    joblib.dump(artifacts["base_model"], directory / "base_model.joblib")
    shas = {"base_model.joblib": hashlib.sha256((directory / "base_model.joblib").read_bytes()).hexdigest()}
    from keiba_ai.production_features_v6 import definition_sha256 as v6_sha

    meta = {"version": f"base-v6-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
            "base_feature_set_version": "jv-features-v6", "base_feature_names": artifacts["base_features"],
            "base_feature_definition_sha256": v6_sha(), "base_alpha": artifacts["base_alpha"], "base_params": baseline["base_params"],
            "base_column": "base_logit_v6", "sha256": shas, "evaluation": f"v6-evaluation-{stamp}.json",
            "baseline": "baselines/v5-baseline.json",
            "status": "候補（有効化していない。本番は v5）。時点予測に使うには市場補正モデルと最終オッズモデルの学習が別に必要"}
    (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report["saved_candidate"] = str(directory)
    out = models_dir / "evaluations" / f"v6-evaluation-{stamp}.json"
    _write_read_only(out, report)
    print(f"保存（読み取り専用）: {out}")
    print(f"候補: {directory}（本番は v5 のまま）")
    return 0


def cmd_evaluate_v6_market(args: argparse.Namespace) -> int:
    """v6 の市場補正型勝率・最終オッズモデルを学習し、EV方式（current / projected / conservative）を比べる。昇格はしない。"""
    import hashlib

    import joblib

    from keiba_ai import v6_market_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    candidate = models_dir / "candidates" / args.candidate
    meta = json.loads((candidate / "metadata.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        report = v6_market_runner.run(conn, params=baseline["base_params"], v6_meta=meta)
    artifacts = report.pop("_artifacts")
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    directory = models_dir / "candidates" / f"timepoint-v6-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    files = {"final_odds_model.joblib": artifacts["final_odds_median"],
             "final_odds_conservative.joblib": artifacts["final_odds_conservative"],
             **{f"win_model_{slot}.joblib": model for slot, model in artifacts["win_models"].items()}}
    shas = {}
    for name, obj in files.items():
        joblib.dump(obj, directory / name)
        shas[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    for name in ("base_model.joblib",):  # 基本モデルは v6 候補のものをそのまま使う（複製しない）
        shas[name] = meta["sha256"][name]
    payload = {"version": f"timepoint-v6-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
               "base_candidate": args.candidate, "base_feature_set_version": meta["base_feature_set_version"],
               "base_feature_names": meta["base_feature_names"], "base_alpha": artifacts["base_alpha"],
               "base_params": baseline["base_params"], "base_column": "base_logit_v6", "sha256": shas,
               "final_odds_target": artifacts["chosen_final_target"], "evaluation": f"v6-market-{stamp}.json",
               "baseline": "baselines/v5-baseline.json", "primary_ev": report["primary_ev"]["primary"],
               "status": "候補（有効化していない。本番は v5）"}
    (directory / "metadata.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report["saved_candidate"] = str(directory)
    out = models_dir / "evaluations" / f"v6-market-{stamp}.json"
    _write_read_only(out, report)
    print(f"保存（読み取り専用）: {out}")
    print(f"候補: {directory}（本番は v5 のまま）")
    print(f"Primary EV（2022〜2024年だけで判定）: {report['primary_ev']['primary']}")
    return 0


def cmd_evaluate_v7(args: argparse.Namespace) -> int:
    """v7 候補（5分前）の評価。5分前オッズが未取り込みなら、その旨だけ表示して終わる。"""
    import hashlib

    import joblib

    from keiba_ai import v7_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    meta = json.loads((models_dir / "candidates" / args.candidate / "metadata.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        report = v7_runner.run(conn, params=baseline["base_params"], v6_meta=meta)
    if "_artifacts" not in report:
        print(report.get("status", "評価できませんでした。"))
        return 0
    artifacts = report.pop("_artifacts")
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    directory = models_dir / "candidates" / f"timepoint-v7-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    files = {"final_odds_model_5.joblib": artifacts["final_odds_5"], "final_odds_conservative_5.joblib": artifacts["final_odds_5_conservative"],
             **{f"win_model_{slot}.joblib": model for slot, model in artifacts["win_models"].items()}}
    shas = {}
    for name, obj in files.items():
        joblib.dump(obj, directory / name)
        shas[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    payload = {"version": f"timepoint-v7-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
               "base_candidate": args.candidate, "base_feature_set_version": meta["base_feature_set_version"],
               "base_feature_names": meta["base_feature_names"], "base_alpha": artifacts["base_alpha"],
               "base_params": baseline["base_params"], "base_column": "base_logit_v6", "sha256": shas,
               "slots": ["30", "20", "10", "5"], "final_slot": "5", "fallback_slot": "10",
               "evaluation": f"v7-{stamp}.json", "status": "候補（有効化していない。本番は v5）"}
    (directory / "metadata.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report["saved_candidate"] = str(directory)
    out = models_dir / "evaluations" / f"v7-{stamp}.json"
    _write_read_only(out, report)
    print(f"保存（読み取り専用）: {out}")
    print(f"候補: {directory}（本番は v5 のまま）")
    return 0


def cmd_evaluate_v8(args: argparse.Namespace) -> int:
    """v8 候補の研究。v7 は変更せず、候補として保存するだけ。"""
    import hashlib

    import joblib

    from keiba_ai import v8_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        report = v8_runner.run(conn, params=baseline["base_params"], snapshot_path=args.snapshot)
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    out = models_dir / "evaluations" / f"v8-evaluation-{stamp}.json"
    if report["ablation"]["improved_vs_v7"]:
        from keiba_ai.production_features_v8 import definition_sha256 as v8_sha
        from keiba_ai.v8_runner import feature_set_of

        directory = models_dir / "candidates" / f"base-v8-candidate-{stamp}"
        directory.mkdir(parents=True, exist_ok=False)
        from keiba_ai.dataset_snapshot import load_snapshot

        snapshot = load_snapshot(args.snapshot)
        frame = snapshot["train"]
        print("候補モデルを学習（2018〜2024年）")
        fs = feature_set_of(list(report["chosen_features"]), "jv-features-v8")
        from keiba_ai.production_features_v6 import load_feature_source_v6
        from keiba_ai.production_features_v8 import FEATURE_NAMES_V8, build_features_v8
        from keiba_ai.production_model_lgbm import fit_lgbm

        with db.connect(args.db) as conn:
            extra = build_features_v8(load_feature_source_v6(conn, "2017-01-01", str(frame["race_date"].max())))
        extra["horse_number"] = extra["horse_number"].astype(str).str.zfill(2)
        frame = frame.copy()
        frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
        merged = frame.merge(extra[["race_id", "horse_number", *FEATURE_NAMES_V8]], on=["race_id", "horse_number"], how="left")
        model = fit_lgbm(fs, baseline["base_params"], merged.reset_index(drop=True))
        joblib.dump(model, directory / "base_model.joblib")
        sha = hashlib.sha256((directory / "base_model.joblib").read_bytes()).hexdigest()
        meta = {"version": f"base-v8-candidate-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
                "base_feature_set_version": "jv-features-v8", "base_feature_names": report["chosen_features"],
                "v8_feature_definition_sha256": v8_sha(), "base_params": baseline["base_params"],
                "base_column": "base_logit_v8", "sha256": {"base_model.joblib": sha},
                "snapshot": args.snapshot, "evaluation": f"v8-evaluation-{stamp}.json",
                "status": "候補（有効化していない。本番は v7）"}
        (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        report["saved_candidate"] = str(directory)
        print(f"候補: {directory}（本番は v7 のまま）")
    _write_read_only(out, report)
    print(f"保存（読み取り専用）: {out}")
    return 0


def _v8_names_from(evaluation_path: str | None) -> list[str]:
    """v8 の評価 JSON から「採用された v8 の特徴量だけ」を取り出す（指定が無ければ全部）。"""
    from keiba_ai.production_features_v8 import FEATURE_NAMES_V8

    if not evaluation_path:
        return list(FEATURE_NAMES_V8)
    report = json.loads(Path(evaluation_path).read_text(encoding="utf-8"))
    return [name for name in report["chosen_features"] if name in set(FEATURE_NAMES_V8)]


def cmd_evaluate_v8_plus(args: argparse.Namespace) -> int:
    """血統・調教を足した v8 候補の研究（v7 baseline / v8 / +血統 / +調教 / +両方）。

    **本番は v7 のまま変えない。** 結果は読み取り専用の JSON として保存するだけで、モデルは差し替えない。
    採否の判断は 2022〜2024年の walk-forward だけで行い、2025・2026年は参考にも使わない。
    """
    from keiba_ai import v8_pedigree_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    v8_names = _v8_names_from(args.v8_evaluation)
    print(f"v8 の候補特徴量 {len(v8_names)}個を土台にします"
          f"（{args.v8_evaluation or 'jv-features-v8 の全特徴量'}）")
    with db.connect(args.db) as conn:
        report = v8_pedigree_runner.run(conn, params=baseline["base_params"], snapshot_path=args.snapshot,
                                        v8_names=v8_names, with_pedigree=not args.skip_pedigree,
                                        with_training=not args.skip_training)
    report["v8_features"] = v8_names
    out = models_dir / "evaluations" / f"v8-plus-evaluation-{_now():%Y%m%d-%H%M%S}.json"
    _write_read_only(out, report)
    print("\n[2022〜2024年の平均]")
    for name, arm in report["arms"].items():  # type: ignore[union-attr]
        print(f"  {name:<24} レースLogLoss={arm['mean_race_log_loss']:.6f}"
              f"  Brier={arm['mean_brier_score']:.6f}  AUC={arm['mean_roc_auc']:.6f}"
              f"  calib={arm['mean_calibration_error']:.6f}  3年すべて改善={arm['better_every_year']}")
    print(f"\n保存（読み取り専用）: {out}")
    print("本番は v7 のままです（このコマンドはモデルを差し替えません）。")
    return 0


def v8_plus_frame(args: argparse.Namespace, *, splits: tuple[str, ...] = ("train", "reference")):  # noqa: ANN201
    """v8（v7＋血統＋調教）の特徴量つきの表。作るのに時間がかかるので pickle に取っておく。

    キャッシュは中身の再計算をせずに読み直すためだけのもので、無ければ作って保存する。
    """
    from keiba_ai import v8_pedigree_runner

    cache = Path(args.frame_cache) if getattr(args, "frame_cache", None) else None
    if cache is not None and cache.is_file():
        print(f"特徴量の表をキャッシュから読みます: {cache}")
        payload = pd.read_pickle(cache)
        return payload["frame"], list(payload["base_names"]), list(payload["pedigree"]), list(payload["training"])
    with db.connect(args.db) as conn:
        frame, base_names, pedigree_names, training_names = v8_pedigree_runner.build_frame(
            conn, args.snapshot, splits=splits)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"frame": frame, "base_names": base_names, "pedigree": pedigree_names,
                      "training": training_names, "snapshot": args.snapshot, "splits": list(splits),
                      "created_at": _now().isoformat(timespec="seconds")}, cache)
        print(f"特徴量の表を保存しました（作り直さずに読めます）: {cache}")
    return frame, base_names, pedigree_names, training_names


def cmd_calibrate_v8(args: argparse.Namespace) -> int:
    """v8 の予測勝率の後段校正を比べる。**本番は v7 のまま。モデルは差し替えない。**"""
    from keiba_ai import v8_calibration_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    frame, base_names, pedigree_names, training_names = v8_plus_frame(args)
    v8_names = _v8_names_from(args.v8_evaluation)
    names = [*base_names, *v8_names, *pedigree_names, *training_names]
    arms = {"v7_baseline": list(base_names), "v8_pedigree_training": names}
    print(f"v7 baseline: {len(base_names)}特徴量 / v8+血統+調教: {len(names)}特徴量 / {len(frame):,}行")
    report = v8_calibration_runner.run(frame, arms=arms, params=baseline["base_params"])
    report["feature_groups"] = {"base": len(base_names), "v8": len(v8_names),
                                "pedigree": len(pedigree_names), "training": len(training_names)}
    out = models_dir / "evaluations" / f"v8-calibration-{_now():%Y%m%d-%H%M%S}.json"
    _write_read_only(out, report)
    for arm_name, arm in report["arms"].items():  # type: ignore[union-attr]
        print(f"\n[{arm_name}（{arm['feature_count']}特徴量）2022〜2024年の平均]")
        for name, value in arm["validation_mean"].items():
            print(f"  {name:<20} レースLogLoss={value['race_log_loss']:.6f}  Brier={value['brier_score']:.6f}"
                  f"  AUC={value['roc_auc']:.6f}  calib={value['calibration_error']:.6f}")
        print(f"  採用する校正方式: {arm['chosen']['method']}（{arm['chosen']['reason']}）")
    print(f"\n保存（読み取り専用）: {out}")
    print("本番は v7 のままです。")
    return 0


def cmd_evaluate_v8_market(args: argparse.Namespace) -> int:
    """v8 の市場補正モデル（30/20/10/5分前）を新しく学習し、v7 と EV まで比べる。**本番は変えない。**"""
    from keiba_ai import v8_market_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    frame, base_names, pedigree_names, training_names = v8_plus_frame(args)
    v8_names = _v8_names_from(args.v8_evaluation)
    names = [*base_names, *v8_names, *pedigree_names, *training_names]
    print(f"v7: {len(base_names)}特徴量 / v8: {len(names)}特徴量 / {len(frame):,}行")
    with db.connect(args.db) as conn:
        report = v8_market_runner.run(conn, params=baseline["base_params"], frame=frame,
                                      v7_names=list(base_names), v8_names=names, strict=args.strict)
    artifacts = report.pop("_artifacts", None)
    out = models_dir / "evaluations" / f"v8-market-{_now():%Y%m%d-%H%M%S}.json"
    _write_read_only(out, report)
    for label, summary in (("2022〜2024年（判断に使う）", report["validation_summary"]),
                           ("2025・2026年（参考のみ）", report["reference_summary"])):
        print(f"\n[{label}]")
        for name, value in summary.items():  # type: ignore[union-attr]
            if name == "years":
                continue
            print(f"  {name:<12} レースLogLoss={value['mean_race_log_loss']:.6f}  Brier={value['mean_brier_score']:.6f}"
                  f"  AUC={value['mean_roc_auc']:.6f}  calib={value['mean_calibration_error']:.6f}")
            for kind in ("EV_current", "EV_projected", "EV_conservative"):
                parts = []
                for threshold in ("1.00", "1.05"):
                    row = value[f"{kind}_{threshold}"]
                    rate = row["recovery_rate_pct"]
                    # 端末が cp932 のことがあるので「≥」のような文字は使わない
                    parts.append(f"{threshold}以上: {row['bets']:,}点 回収率 {rate:.1f}%"
                                 if rate is not None else f"{threshold}以上: 購入なし")
                print(f"      {kind:<16} " + " / ".join(parts))
    print(f"\n保存（読み取り専用）: {out}")
    if artifacts and args.save_candidate:
        directory = _save_v8_candidate(models_dir, artifacts, report, names, out.name)
        print(f"候補を保存しました（**有効化していません。本番は v7 のまま**）: {directory}")
    print("active model は v7 のままです。")
    return 0


def _save_v8_candidate(models_dir: Path, artifacts: dict, report: dict, names: list[str], evaluation: str) -> Path:  # type: ignore[type-arg]
    """v8 の候補一式を保存する（timepoint-v8-live-*）。**登録はしない＝有効化されない。**"""
    import hashlib

    import joblib

    stamp = f"{_now():%Y%m%d-%H%M%S}"
    directory = models_dir / "candidates" / f"timepoint-v8-live-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    # ファイル名は TimepointCandidate が読む名前に合わせる（win_model_{slot} / final_odds_model /
    # final_odds_conservative / final_odds_model_5 / final_odds_conservative_5）
    files = {}
    for slot, model in artifacts["win_models_v8"].items():
        files[f"win_model_{slot}.joblib"] = model
    files["final_odds_model.joblib"] = artifacts["final_odds_10"]
    files["final_odds_conservative.joblib"] = artifacts["final_odds_10_conservative"]
    files["final_odds_model_5.joblib"] = artifacts["final_odds_5"]
    files["final_odds_conservative_5.joblib"] = artifacts["final_odds_5_conservative"]
    sha: dict[str, str] = {}
    for filename, payload in files.items():
        joblib.dump(payload, directory / filename)
        sha[filename] = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
    meta = {
        "version": f"timepoint-v8-live-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
        "status": "候補（有効化していない。本番は v7）",
        "slots": list(report["slots"]), "final_slot": "5",
        "base_feature_set_version": "jv-features-v8-pedigree-training", "base_feature_names": names,
        "base_column": "base_logit_v8", "base_alpha": artifacts["base_alpha_v8"],
        "sha256": sha, "evaluation": evaluation,
        "note": "有効化するには activate-timepoint-model を明示的に実行する必要がある",
        "not_loadable_yet": [
            "base_model.joblib（2018〜2024年で学習した基本モデル）がまだ入っていない",
            "特徴量セット 'jv-features-v8-pedigree-training' が feature_sets.py に未登録",
            "血統・調教の特徴量は DB（jv_horse_pedigree / jv_training_*）を読む必要があり、"
            "いまの builder（source だけを受け取る形）では作れない。本番の特徴量作成の経路を変える必要がある",
        ],
    }
    (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return directory


def cmd_build_v8_live(args: argparse.Namespace) -> int:
    """v8 の本番候補（timepoint-v8-live-*）をゼロから学習して作る。**有効化はしない。v7 は変更しない。**"""
    from keiba_ai import v8_live_builder

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    frame, base_names, pedigree_names, training_names = v8_plus_frame(args)
    v8_names = _v8_names_from(args.v8_evaluation)
    names = [*base_names, *v8_names, *pedigree_names, *training_names]
    market_path = Path(args.market_data)
    if not market_path.is_file():
        raise KeibaAIError(f"市場つきの表がありません: {market_path}",
                           "先に market-edge を実行して作るか、--market-data で指定してください。")
    market_data = pd.read_pickle(market_path)
    print(f"v8: {len(names)}特徴量（v7 の基本{len(base_names)} ＋ v8 の追加{len(v8_names)} ＋ 血統{len(pedigree_names)} ＋ 調教{len(training_names)}）")
    directory = v8_live_builder.build_v8_live(
        db_connection_placeholder(args), params=baseline["base_params"], frame=frame, names=names,
        market_data=market_data, models_dir=models_dir,
        evaluations={"features": Path(args.v8_evaluation).name if args.v8_evaluation else "",
                     "strict_market_comparison": args.evaluation_note})
    print(f"\n候補: {directory.name}")
    print("有効化していません（active model は v7 のままです）。")
    return 0


def db_connection_placeholder(args: argparse.Namespace):  # noqa: ANN201
    """候補づくりでは DB を読まない（表はキャッシュから読む）。将来の拡張のため接続の形だけ揃える。"""
    return None


def cmd_market_edge(args: argparse.Namespace) -> int:
    """市場に対する超過価値の研究。**本番は v7 のまま。モデルは差し替えない。**"""
    from keiba_ai import market_edge_runner as edge

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    predictions_path = Path(args.predictions)
    if predictions_path.is_file() and not args.rebuild:
        print(f"予測表をキャッシュから読みます: {predictions_path}")
        predictions = pd.read_pickle(predictions_path)
    else:
        frame, base_names, pedigree_names, training_names = v8_plus_frame(args)
        v8_names = _v8_names_from(args.v8_evaluation)
        names = [*base_names, *v8_names, *pedigree_names, *training_names]
        print(f"v7: {len(base_names)}特徴量 / v8: {len(names)}特徴量 / {len(frame):,}行 / seed {len(edge.SEEDS)}本")
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with db.connect(args.db) as conn:
            predictions = edge.build_predictions(conn, params=baseline["base_params"], frame=frame,
                                                 v7_names=list(base_names), v8_names=names,
                                                 out_path=str(predictions_path),
                                                 data_cache=args.data_cache)
    if not len(predictions):
        raise KeibaAIError("予測表が空です。")
    report = edge.analyse(predictions)
    out = models_dir / "evaluations" / f"market-edge-{_now():%Y%m%d-%H%M%S}.json"
    _write_read_only(out, report)

    print("\n[2022〜2024年の平均：市場と比べてどうか]")
    print(f"  {'方式':<22}{'レースLogLoss':>14}{'市場との差':>12}{'Brier差':>11}{'AUC':>9}  3年とも市場超え")
    for name, v in report["validation"]["quality"].items():  # type: ignore[index]
        print(f"  {name:<22}{v['mean_race_log_loss']:>14.6f}{v['mean_delta_race_log_loss_vs_market']:>+12.6f}"
              f"{v['mean_delta_brier_vs_market']:>+11.6f}{v['mean_roc_auc']:>9.6f}  "
              f"{'はい' if v['better_than_market_every_year'] else 'いいえ'}")
    print(f"\n保存（読み取り専用）: {out}")
    print("active model は v7 のままです。")
    return 0


def cmd_v8_importance(args: argparse.Namespace) -> int:
    """血統・調教の特徴量が実際に効いているか（gain / SHAP / permutation）。本番は変えない。"""
    from keiba_ai import v8_pedigree_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    frame, base_names, pedigree_names, training_names = v8_plus_frame(args, splits=("train",))
    v8_names = _v8_names_from(args.v8_evaluation)
    names = [*base_names, *v8_names, *pedigree_names, *training_names]
    watched = [*pedigree_names, *training_names]
    print(f"重要度を測る特徴量: 血統 {len(pedigree_names)}個 / 調教 {len(training_names)}個")
    report = v8_pedigree_runner.importance_of(frame, names, baseline["base_params"], watched)
    report["created_at"] = _now().isoformat(timespec="seconds")
    report["pedigree_features"] = pedigree_names
    report["training_features"] = training_names
    out = models_dir / "evaluations" / f"v8-importance-{_now():%Y%m%d-%H%M%S}.json"
    _write_read_only(out, report)
    print(f"\n2024年の基準 レースLogLoss: {report['base_race_log_loss_2024']:.6f}")
    print(f"{'特徴量':<34}{'gain順位':>9}{'gain比':>9}{'SHAP比':>9}{'permutation':>13}")
    for row in report["watched"]:  # type: ignore[union-attr]
        delta = row["permutation_race_log_loss_increase"]
        print(f"  {str(row['feature']):<32}{row['rank_by_gain']:>7}{row['gain_share']:>9.4f}"
              f"{row['shap_share']:>9.4f}{(f'{delta:+.6f}' if delta is not None else '—'):>13}")
    print(f"\n保存（読み取り専用）: {out}")
    return 0


def cmd_evaluate_newcomer(args: argparse.Namespace) -> int:
    """新馬戦を予測できるかの調査（血統だけ／調教だけ／両方／両方＋騎手・調教師・枠順・馬体重）。

    **新馬戦は本番の予測対象外のままにする。** このコマンドは読み取り専用の JSON を書くだけで、
    本番のモデル・設定・画面はいっさい変えない。
    """
    from keiba_ai import newcomer_runner

    models_dir = Path(args.models_dir)
    baseline = json.loads((models_dir / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        report = newcomer_runner.run(conn, params=baseline["base_params"],
                                     from_date=args.from_date, to_date=args.to_date)
    out = models_dir / "evaluations" / f"newcomer-evaluation-{_now():%Y%m%d-%H%M%S}.json"
    _write_read_only(out, report)
    print(f"\n新馬戦 {report['races']:,}レース / {report['rows']:,}行")
    print("[2022〜2024年の平均]")
    for name, arm in report["arms"].items():  # type: ignore[union-attr]
        print(f"  {name:<16} レースLogLoss={arm['mean_race_log_loss']:.6f}"
              f"  Brier={arm['mean_brier_score']:.6f}  AUC={arm['mean_roc_auc']:.6f}"
              f"  一様より3年すべて良い={arm['better_every_year']}")
    print(f"\n保存（読み取り専用）: {out}")
    print("新馬戦は本番の予測対象外のままです（このコマンドは本番を変えません）。")
    return 0


def _walk_forward_metrics(evaluation: dict) -> dict:  # type: ignore[type-arg]
    """評価 JSON から 2022〜2024年の年別指標と 2025・2026年の参考値だけを取り出す（値は加工しない）。"""
    keys = ("races", "rows", "race_log_loss", "log_loss", "brier_score", "roc_auc", "calibration_error")
    years: dict[str, object] = {}
    for year, part in evaluation.get("walk_forward", {}).items():
        long = part.get("long") or part.get(next(iter(part), ""), {})
        probability = long.get("probability", {}) if isinstance(long, dict) else {}
        strategies = long.get("strategies", {}) if isinstance(long, dict) else {}
        first = (strategies.get("EV_projected") or [{}])[0]
        years[year] = {**{k: probability.get(k) for k in keys},
                       "ev_projected_all_races_recovery_pct": first.get("recovery_rate_pct"),
                       "final_odds_log_mae": long.get("final_odds_log_mae") if isinstance(long, dict) else None}
    reference: dict[str, object] = {}
    for label, part in evaluation.get("reference", {}).items():
        rows = (part.get("strategies_v5") or part.get("strategies_v4") or {}).get("EV_projected") or []
        reference[label] = {"ev_projected_all_races": rows[0] if rows else None}
    return {"validation_2022_2024": years, "reference_2025_2026": reference,
            "base_walk_forward_mean_race_log_loss": {name: part.get("mean_race_log_loss")
                                                     for name, part in evaluation.get("v4_vs_v5_base_walk_forward", {}).items()}}


def cmd_freeze_baseline(args: argparse.Namespace) -> int:
    """候補を基準として固定する。候補ディレクトリ・評価 JSON・登録簿は読むだけで、何も書き換えない。"""
    import hashlib

    models_dir = Path(args.models_dir)
    directory = models_dir / "candidates" / args.candidate
    if not directory.is_dir():
        raise KeibaAIError(f"候補が見つかりません: {directory}")
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    files_sha256 = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir()) if path.is_file()}
    evaluation_name = meta.get("evaluation")
    evaluation_path = models_dir / "evaluations" / evaluation_name if evaluation_name else None
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8")) if evaluation_path and evaluation_path.exists() else {}
    registry = models_dir / "timepoint_registry.json"
    active = json.loads(registry.read_text(encoding="utf-8")).get("active") if registry.exists() else None
    payload = {
        "name": args.name, "frozen_at": f"{_now():%Y-%m-%d}", "candidate_dir": str(directory), "files_sha256": files_sha256,
        "registry_active_at_freeze": active, "base_feature_set_version": meta.get("base_feature_set_version"),
        "base_feature_definition_sha256": meta.get("base_feature_definition_sha256"), "base_params": meta.get("base_params"),
        "base_alpha": meta.get("base_alpha"), "base_column": meta.get("base_column"),
        "evaluation_file": evaluation_name,
        "evaluation_sha256": hashlib.sha256(evaluation_path.read_bytes()).hexdigest() if evaluation_path and evaluation_path.exists() else None,
        "metrics": _walk_forward_metrics(evaluation),
        "revert": f"python -m keiba_ai activate-timepoint-model --candidate {args.candidate}",
        "note": "比較の基準。候補ファイルは削除・上書きしないこと。",
    }
    out = models_dir / "baselines" / f"{args.name}.json"
    _write_read_only(out, payload)
    print(f"基準として固定（読み取り専用）: {out}")
    print(f"  候補: {directory}（ファイル {len(files_sha256)}件の SHA-256 を記録）")
    print(f"  特徴量: {payload['base_feature_set_version']}  定義SHA-256: {str(payload['base_feature_definition_sha256'])[:12]}…")
    print(f"  戻し方: {payload['revert']}")
    return 0


def add_lgbm_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("train-lgbm", help="v3 LightGBM を学習して保存する（開発評価用: 2023年まで / 運用: 2024年まで）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_train_lgbm)
    p = sub.add_parser("evaluate-lgbm", help="v3 LightGBM を v1・v2 と比べる（2024年の開発評価と2025年以降の未使用期間）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.add_argument("--dev-version", default=None)
    p.add_argument("--final-version", default=None)
    p.add_argument("--forward-dir", default=str(Path("models") / "v2" / "forward-2026"))
    p.add_argument("--production-config", default=str(Path("config") / "production_model.json"))
    p.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    p.add_argument("--to-date", default=None, help="評価の最終開催日（既定: 確定結果がある最終日）")
    p.add_argument("--leak-check-dates", nargs="*", default=["2024-06-02", "2026-09-13"])
    p.set_defaults(func=cmd_evaluate_lgbm)
    p = sub.add_parser("evaluate-v4", help="v4 候補（新特徴量・市場補正型勝率・最終オッズ・EV1位＋見送り閾値）を評価する")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v4)
    p = sub.add_parser("evaluate-v5", help="v5 候補（タイム指数・ペース・変化率オッズ・市場乖離など）を評価して保存する（有効化しない）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v5)
    p = sub.add_parser("evaluate-v6", help="v6 候補（着差・内容評価・トリップ・コース形状・キャリア）を評価して保存する（有効化しない）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v6)
    p = sub.add_parser("evaluate-v6-market", help="v6 の市場補正型勝率・最終オッズを学習し、EV方式（current/projected/conservative）を比べる")
    p.add_argument("--candidate", required=True, help="v6 の基本モデル候補（例: base-v6-20260920-104850）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v6_market)
    p = sub.add_parser("evaluate-v7", help="v7 候補（v6 ＋ 5分前の市場情報）を評価する。5分前オッズの取り込みが前提（有効化しない）")
    p.add_argument("--candidate", required=True, help="v6 の基本モデル候補（例: base-v6-20260920-104850）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v7)
    p = sub.add_parser("evaluate-v8", help="v8 候補（ローテーション深化・近走trend・ラップ深化・相対ラップ・内容評価）を研究する（昇格しない）")
    p.add_argument("--snapshot", default="data/snapshots/v7_features_20260920.pkl", help="v7 の特徴量スナップショット（pickle）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v8)
    p = sub.add_parser("evaluate-v8-plus", help="血統・調教を足した v8 候補を研究する（v7 baseline / v8 / +血統 / +調教 / +両方。昇格しない）")
    p.add_argument("--snapshot", default="data/snapshots/v7_features_20260920.pkl", help="v7 の特徴量スナップショット（pickle）")
    p.add_argument("--v8-evaluation", default=None, help="v8 の評価 JSON（採用された v8 特徴量だけを使う。省略すると全部）")
    p.add_argument("--skip-pedigree", action="store_true", help="血統の構成を作らない")
    p.add_argument("--skip-training", action="store_true", help="調教の構成を作らない（取り込みが途中のときに使う）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v8_plus)
    p = sub.add_parser("calibrate-v8", help="v8（v7＋血統＋調教）の予測勝率の後段校正を比べる（昇格しない）")
    p.add_argument("--snapshot", default="data/snapshots/v7_features_20260920.pkl", help="v7 の特徴量スナップショット（pickle）")
    p.add_argument("--v8-evaluation", default=None, help="v8 の評価 JSON（採用された v8 特徴量だけを使う。省略すると全部）")
    p.add_argument("--frame-cache", default="data/snapshots/v8_plus_frame.pkl",
                   help="v8＋血統＋調教の表のキャッシュ（無ければ作る。作り直すときは消す）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_calibrate_v8)
    p = sub.add_parser("v8-importance", help="v8 の血統・調教の特徴量が効いているかを gain / SHAP / permutation で見る")
    p.add_argument("--snapshot", default="data/snapshots/v7_features_20260920.pkl", help="v7 の特徴量スナップショット（pickle）")
    p.add_argument("--v8-evaluation", default=None, help="v8 の評価 JSON（採用された v8 特徴量だけを使う。省略すると全部）")
    p.add_argument("--frame-cache", default="data/snapshots/v8_plus_frame.pkl", help="v8＋血統＋調教の表のキャッシュ")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_v8_importance)
    p = sub.add_parser("market-edge", help="市場に対する超過価値を直接さがす研究（strict nested walk-forward。昇格しない）")
    p.add_argument("--snapshot", default="data/snapshots/v7_features_20260920.pkl")
    p.add_argument("--v8-evaluation", default=None, help="v8 の評価 JSON（採用された v8 特徴量だけを使う）")
    p.add_argument("--frame-cache", default="data/snapshots/v8_plus_frame.pkl")
    p.add_argument("--predictions", default="data/snapshots/market_edge_predictions.pkl",
                   help="1行ごとの予測表（無ければ作る。分析だけやり直すときはこれを使い回す）")
    p.add_argument("--rebuild", action="store_true", help="予測表を作り直す")
    p.add_argument("--data-cache", default="data/snapshots/market_edge_data.pkl",
                   help="基本勝率と時点オッズを付けた表のキャッシュ（作り直すときは消す）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_market_edge)
    p = sub.add_parser("build-v8-live", help="v8 の本番候補（timepoint-v8-live-*）をゼロから学習して作る（有効化しない）")
    p.add_argument("--snapshot", default="data/snapshots/v7_features_20260920.pkl")
    p.add_argument("--v8-evaluation", default=None, help="v8 の評価 JSON（採用された v8 特徴量だけを使う）")
    p.add_argument("--frame-cache", default="data/snapshots/v8_plus_frame.pkl")
    p.add_argument("--market-data", default="data/snapshots/market_edge_data.pkl", help="基本勝率と時点オッズを付けた表")
    p.add_argument("--evaluation-note", default="v8-market-20260921-033340.json / market-edge-20260921-174033.json",
                   help="metadata に残す評価の名前")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_build_v8_live)
    p = sub.add_parser("evaluate-v8-market", help="v8 の市場補正モデル（30/20/10/5分前）を新しく学習し、v7 と EV まで比べる（昇格しない）")
    p.add_argument("--snapshot", default="data/snapshots/v7_features_20260920.pkl", help="v7 の特徴量スナップショット（pickle）")
    p.add_argument("--v8-evaluation", default=None, help="v8 の評価 JSON（採用された v8 特徴量だけを使う。省略すると全部）")
    p.add_argument("--frame-cache", default="data/snapshots/v8_plus_frame.pkl", help="v8＋血統＋調教の表のキャッシュ")
    p.add_argument("--save-candidate", action="store_true",
                   help="候補一式（timepoint-v8-live-*）を保存する。**保存しても有効化はされない**")
    p.add_argument("--strict", action="store_true",
                   help="厳密版: 木の本数・べき乗αを評価年の1年前だけで決める（評価年を調整に使わない）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_v8_market)
    p = sub.add_parser("evaluate-newcomer", help="新馬戦を予測できるかを調べる（血統・調教・騎手調教師枠順馬体重の4構成。昇格しない）")
    p.add_argument("--from-date", default="2017-01-01", help="材料の開始日（既定: %(default)s）")
    p.add_argument("--to-date", default="2024-12-31", help="材料の終了日（既定: %(default)s。2025年以降は使わない）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_newcomer)
    p = sub.add_parser("freeze-baseline", help="候補モデルを基準（baseline）として読み取り専用で固定する（モデルファイルは動かさない）")
    p.add_argument("--candidate", required=True, help="候補ディレクトリ名（例: timepoint-v5-20260920-040707）")
    p.add_argument("--name", required=True, help="基準の名前（例: v5-baseline）")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_freeze_baseline)
