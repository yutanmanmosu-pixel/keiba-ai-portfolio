"""jv-features-v2 の比較計画（結果を見る前に読み取り専用で保存）と、2024年の開発用比較（1回だけ）。

- 計画ファイル models/v2/<実行ID>/comparison_plan.json: 候補モデル、特徴量一覧と定義ハッシュ、ハイパーパラメータ候補、
  除外条件、期間の分割、選択基準、比較指標、ブートストラップの設定、馬場状態の取得元の違い、2025年を読まないこと。
  読み取り専用で保存し、SHA-256 を models/v2/comparison_log.jsonl に記録する。
- 2024年の開発用比較 comparison_report_2024.json / .txt: 候補の学習がすべて終わった後に1回だけ実行する
  （既にあれば止まる）。2024年は開発用の検証で、未使用ホールドアウトではない。2025年は一切評価しない。
  確定オッズ帯別の評価は締切後の値を使った事後診断。期待値購入ルールは再選択しない。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.metrics import probability_metrics
from keiba_ai.production_eval import POST_RACE_NOTICE, add_probabilities, odds_band_report, probability_report
from keiba_ai.production_features import frame_hash
from keiba_ai.production_features_v2 import (
    FEATURE_SPECS_V2,
    HEAVY_TRACK_CODES,
    TRACK_CONDITION_CATEGORIES,
    TRACK_CONDITION_LABELS,
    TRACK_CONDITION_PROVENANCE,
    TRACK_FEATURE_NAMES,
    specs_payload,
)
from keiba_ai.production_model import EXCLUSION_RULES, _json_default, package_versions
from keiba_ai.production_model_v2 import (
    CANDIDATES,
    DEV_DATA_TO,
    HGB_FIXED_PARAMS,
    HGB_PARAM_GRID,
    SELECTION_METRIC,
    SELECTION_TIE_TOLERANCE,
    ComparisonPeriods,
    ModelBundleV2,
    _period,
    hgb_grid,
    load_bundle_v2,
    predict_q,
    training_columns,
)
from keiba_ai.production_model import C_CANDIDATES

COMPARISON_PLAN = "comparison_plan.json"
COMPARISON_REPORT = "comparison_report_2024"
COMPARISON_LOG = "comparison_log.jsonl"
BOOTSTRAP_SETTINGS: dict[str, object] = {
    "replicates": 2000,
    "seed": 20240101,
    "unit": "レース（同じレースの全馬をまとめて復元抽出）",
    "paired": True,
    "interval": "パーセンタイル法 2.5%〜97.5%",
    "metrics": ["補正後 p の Log Loss（全馬の平均）", "補正後 p の Brier（全馬の平均）"],
    "difference": "差 = 左のモデル − 右のモデル（負なら左のモデルが良い）",
}
COMPARISON_PAIRS: tuple[tuple[str, str], ...] = (
    ("logreg-v2", "logreg-v1"),
    ("hgb-v2", "logreg-v1"),
    ("hgb-v2", "logreg-v2"),
    ("logreg-v2", "logreg-v2notrack"),  # 馬場特徴量の追加効果（ロジスティック回帰）
    ("hgb-v2", "hgb-v2notrack"),  # 馬場特徴量の追加効果（HGB）
)
ODDS_100_PLUS = "100倍超"
COMPARISON_METRICS: tuple[str, ...] = (
    "Log Loss・Brier・ROC-AUC（補正前 q/Σq と補正後 p、生の q）",
    "確率帯別の予測勝率と実勝率（補正前・補正後）",
    "馬場状態別（良・稍重・重・不良・欠損）の件数・予測勝率・実勝率・Log Loss・Brier、良馬場と道悪（と欠損）に分けた性能",
    "馬場特徴量あり・なし（jv-features-v2 と jv-features-v2-notrack）の差",
    "確定オッズ帯別（30倍以下 / 30〜50 / 50〜100 / 100倍超）の予測勝率と実勝率（締切後の値による事後診断）。100倍超の大穴の過大評価が改善したか",
    "レース内の確率合計（補正後 p が 1）",
    "レース単位のペアブートストラップによるモデル差の95%区間",
)
DECISION_RULE = (
    "結果を見る前に固定: (1) 候補（role=candidate）のうち、2024年の補正後 p の Log Loss が最も小さいものを「2026年の前向き評価へ進める第一候補」とする。"
    "(2) ただし jv-features-v1 のロジスティック回帰との差（候補 − v1）のブートストラップ95%区間の上限が0未満でなければ、v1 を維持する。"
    "(3) 馬場特徴量の追加効果は、あり − なし の差の95%区間で判断する（区間が0を含めば効果は確認できないとする）。"
    "(4) この比較だけでは本番モデルに昇格しない（set-production-model は実行しない）。2024年の結果を見た後に候補・特徴量・ハイパーパラメータを追加・変更しない。"
)


def _write_read_only(path: Path, data: bytes) -> str:
    if path.exists():
        raise KeibaAIError(f"{path.name} は既にあります。保存済みの計画・評価ファイルは上書きしません。")
    path.write_bytes(data)
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    return hashlib.sha256(data).hexdigest()


def _dumps(payload: object) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")


def _append_log(models_dir: Path, entry: dict[str, object]) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    with (models_dir / COMPARISON_LOG).open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_log(models_dir: Path) -> list[dict[str, object]]:
    path = models_dir / COMPARISON_LOG
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---- 計画 ------------------------------------------------------------------------------------------------


def build_plan(*, run_id: str, dataset: pd.DataFrame, data_info: dict[str, object], periods: ComparisonPeriods,
               now: datetime | None = None) -> dict[str, object]:
    if (dataset["race_date"] > DEV_DATA_TO).any():
        raise KeibaAIError(f"比較計画には {DEV_DATA_TO} までのデータだけを使います（2025年は読み込みません）。")
    through_2023 = _period(dataset, periods.fit_from, periods.final_fit_to)
    dev_2024 = _period(dataset, periods.dev_eval_from, periods.dev_eval_to)
    feature_sets = {}
    for version in sorted({c.feature_set_version for c in CANDIDATES}):
        fs = get_feature_set(version)
        feature_sets[version] = {
            "features": list(fs.feature_names), "numeric": list(fs.numeric), "categorical": list(fs.categorical),
            "definition_sha256": fs.definition_sha256(), "description": fs.description, "comparison_only": fs.comparison_only,
        }
    return {
        "created_at": (now or datetime.now()).astimezone().isoformat(timespec="seconds"),
        "run_id": run_id,
        "purpose": "jv-features-v2（馬場・騎手）と HistGradientBoosting の開発用比較。結果を見る前に、候補・設定・評価方法を固定する。",
        "status": "開発中・本番未昇格。2024年は開発用の検証（未使用ホールドアウトではない）。2025年は読み込まず、評価もしない。",
        "candidates": [asdict(c) for c in CANDIDATES],
        "feature_sets": feature_sets,
        "feature_definition_v2": specs_payload("jv-features-v2", FEATURE_SPECS_V2),
        "track_features_removed_in_notrack": list(TRACK_FEATURE_NAMES),
        "hyperparameters": {
            "logistic_regression": {"C_candidates": list(C_CANDIDATES), "max_iter": 2000, "class_weight": None},
            "hist_gradient_boosting": {"fixed": HGB_FIXED_PARAMS, "grid": {k: list(v) for k, v in HGB_PARAM_GRID.items()},
                                       "grid_order_simple_first": hgb_grid(),
                                       "categorical": "固定一覧の OrdinalEncoder（一覧外は欠損）を categorical_features に名前で明示。One-Hot なし。",
                                       "missing_numeric": "NaN のまま"},
        },
        "selection": {"metric": SELECTION_METRIC, "tie_tolerance": SELECTION_TIE_TOLERANCE,
                      "logistic_regression": "C 候補を2018〜2022年で学習し2023年で比較（差が許容以下なら小さい C）。",
                      "hist_gradient_boosting": "各設定を2018〜2022年で上限1500回学習し、staged_predict_proba で2023年の反復ごとの Log Loss から反復回数を選ぶ。設定はその最小値で比較（差が許容以下なら単純な設定）。"},
        "calibration": {"method": "power scaling p_i = q_i^α / Σ_j q_j^α", "fit_data": "2019〜2023年の時系列 out-of-fold（各年を前年までで学習したモデルで予測）だけ",
                        "not_used": "2024年は α の決定に使わない"},
        "periods": asdict(periods),
        "model_fit_for_development_comparison": {"from": periods.fit_from, "to": periods.final_fit_to},
        "development_comparison": {"from": periods.dev_eval_from, "to": periods.dev_eval_to, "runs": "1回だけ"},
        "data_query": {"from": periods.history_start, "to": DEV_DATA_TO,
                       "note": "SQL の race_date の上限を 2024-12-31 に固定（コードでも上限を強制）。DB コピーも 2024-12-31 が最終開催日。"},
        "data": {**data_info, "through_2023_sha256": frame_hash(through_2023), "dev_2024_sha256": frame_hash(dev_2024),
                 "through_2023_rows": int(len(through_2023)), "dev_2024_rows": int(len(dev_2024)),
                 "dev_2024_races": int(dev_2024["race_id"].nunique())},
        "exclusion_rules": list(EXCLUSION_RULES),
        "comparison_metrics": list(COMPARISON_METRICS),
        "comparison_pairs": [{"left": a, "right": b} for a, b in COMPARISON_PAIRS],
        "bootstrap": BOOTSTRAP_SETTINGS,
        "decision_rule": DECISION_RULE,
        "track_condition_provenance": TRACK_CONDITION_PROVENANCE,
        "post_race_notice": POST_RACE_NOTICE,
        "not_done": ["2025年の読込・評価", "期待値購入ルールの再選択", "2024年の結果を見た後の候補・特徴量・設定の追加や変更", "本番モデルへの昇格"],
        "forward_evaluation_plan": ("最終的な前向き評価には、2026年に発走前に保存した予測（win_predictions。model_version・feature_set_version・"
                                    "発走前の WE 馬場状態の状態を記録）を使う。今回は計画の記録だけで、実施していない。"),
        "versions": package_versions(),
    }


def write_plan(run_dir: Path, models_dir: Path, plan: dict[str, object]) -> tuple[Path, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / COMPARISON_PLAN
    sha = _write_read_only(path, _dumps(plan))
    _append_log(models_dir, {"at": plan["created_at"], "run_id": plan["run_id"], "event": "plan", "file": f"{plan['run_id']}/{COMPARISON_PLAN}",
                             "sha256": sha})
    return path, sha


def verify_plan(run_dir: Path, models_dir: Path) -> tuple[dict[str, object], str]:
    """計画ファイルが存在し、読み取り専用で、記録した SHA-256 と一致することを確かめる。"""
    path = run_dir / COMPARISON_PLAN
    if not path.is_file():
        raise KeibaAIError(f"比較計画がありません: {path}", "先に plan-comparison-v2 を実行してください。")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    logged = [e for e in read_log(models_dir) if e.get("run_id") == run_dir.name and e.get("event") == "plan"]
    if not logged or logged[-1]["sha256"] != sha:
        raise KeibaAIError("比較計画の SHA-256 が記録と一致しません（計画が変更された可能性があります）。")
    if os.access(path, os.W_OK):
        raise KeibaAIError("比較計画が読み取り専用になっていません。")
    return json.loads(path.read_text(encoding="utf-8")), sha


# ---- 2024年の開発用比較 ---------------------------------------------------------------------------------------


def _goodness(track: pd.Series) -> pd.Series:
    labels = {TRACK_CONDITION_LABELS["1"]: "良", **{TRACK_CONDITION_LABELS[c]: "道悪（稍重・重・不良）" for c in HEAVY_TRACK_CODES}}
    return track.map(lambda v: labels.get(v, "欠損")).astype(object)


def _segment(frame: pd.DataFrame, key: pd.Series, order: tuple[str, ...]) -> list[dict[str, object]]:
    rows = []
    for value in order:
        part = frame[key == value]
        row: dict[str, object] = {"segment": value, "rows": int(len(part)), "races": int(part["race_id"].nunique()),
                                  "wins": int(part["target"].sum()) if len(part) else 0}
        if len(part):
            y = part["target"].to_numpy()
            after, before = probability_metrics(y, part["p"].to_numpy()), probability_metrics(y, part["p_uncalibrated"].to_numpy())
            row.update({"actual_win_rate": float(y.mean()), "mean_p": float(part["p"].mean()),
                        "mean_p_uncalibrated": float(part["p_uncalibrated"].mean()),
                        "log_loss_p": after["log_loss"], "brier_p": after["brier_score"], "roc_auc_p": after["roc_auc"],
                        "log_loss_p_uncalibrated": before["log_loss"], "brier_p_uncalibrated": before["brier_score"]})
        rows.append(row)
    return rows


def _row_losses(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)), (p - y) ** 2


def paired_bootstrap(frame: pd.DataFrame, left: np.ndarray, right: np.ndarray, *, replicates: int, seed: int) -> dict[str, object]:
    """レース単位のペアブートストラップ（左 − 右 の差。全馬平均の Log Loss と Brier）。"""
    codes, _ = pd.factorize(frame["race_id"])
    races = int(codes.max()) + 1
    y = frame["target"].to_numpy(dtype=float)
    ll_l, br_l = _row_losses(y, left)
    ll_r, br_r = _row_losses(y, right)
    counts = np.bincount(codes, minlength=races).astype(float)
    diff_ll = np.bincount(codes, weights=ll_l - ll_r, minlength=races)
    diff_br = np.bincount(codes, weights=br_l - br_r, minlength=races)
    rng = np.random.default_rng(seed)
    samples_ll = np.empty(replicates)
    samples_br = np.empty(replicates)
    for i in range(replicates):
        weights = np.bincount(rng.integers(0, races, races), minlength=races).astype(float)
        n = float(weights @ counts)
        samples_ll[i] = (weights @ diff_ll) / n
        samples_br[i] = (weights @ diff_br) / n
    total = float(counts.sum())

    def summary(point: float, samples: np.ndarray) -> dict[str, float]:
        low, high = np.percentile(samples, [2.5, 97.5])
        return {"difference": point, "ci95_low": float(low), "ci95_high": float(high),
                "share_left_better": float((samples < 0).mean())}

    return {"log_loss_p": summary(float(diff_ll.sum() / total), samples_ll),
            "brier_p": summary(float(diff_br.sum() / total), samples_br), "races": races, "rows": int(total)}


def _model_dirs(run_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted(run_dir.iterdir()):
        if (path / "metadata.json").is_file():
            candidate = json.loads((path / "metadata.json").read_text(encoding="utf-8")).get("candidate")
            if candidate in found:
                raise KeibaAIError(f"候補 {candidate} のモデルが複数あります（{found[candidate].name} / {path.name}）。")
            found[str(candidate)] = path
    return found


def evaluate_development_2024(
    dataset: pd.DataFrame, *, run_dir: Path, models_dir: Path, periods: ComparisonPeriods = ComparisonPeriods(),
    now: datetime | None = None,
) -> dict[str, object]:
    """保存済みの全候補を、計画・ハッシュを照合してから2024年で1回だけ評価し、読み取り専用で保存する。"""
    started = time.perf_counter()
    if (dataset["race_date"] > DEV_DATA_TO).any():
        raise KeibaAIError("2025年以降の行が含まれています。開発用比較は2024年までのデータだけで行います。")
    plan, plan_sha = verify_plan(run_dir, models_dir)
    if (run_dir / f"{COMPARISON_REPORT}.json").exists():
        raise KeibaAIError("この実行IDの2024年開発用比較は実行済みです。再実行しません（結果を見た後に変更しないため）。")
    dirs = _model_dirs(run_dir)
    missing = [c.name for c in CANDIDATES if c.name not in dirs]
    if missing:
        raise KeibaAIError(f"学習が終わっていない候補があります: {', '.join(missing)}", "train-candidate-v2 で学習してから実行してください。")
    through_2023 = _period(dataset, periods.fit_from, periods.final_fit_to)
    dev = _period(dataset, periods.dev_eval_from, periods.dev_eval_to)
    if frame_hash(through_2023) != plan["data"]["through_2023_sha256"] or frame_hash(dev) != plan["data"]["dev_2024_sha256"]:  # type: ignore[index]
        raise KeibaAIError("評価表が計画時と一致しません（特徴量・除外条件・データのいずれかが変わっています）。比較を中止しました。")

    bundles: dict[str, ModelBundleV2] = {}
    for candidate in CANDIDATES:
        bundle = load_bundle_v2(dirs[candidate.name])
        m = bundle.metadata
        fs = get_feature_set(candidate.feature_set_version)
        checks = {
            "comparison_plan_sha256": m["comparison_plan_sha256"] == plan_sha,
            "feature_definition": m["feature_definition_sha256"] == plan["feature_sets"][fs.version]["definition_sha256"],  # type: ignore[index]
            "family": m["model_family"] == candidate.family,
            "train_sha256": m["train_sha256"] == frame_hash(through_2023.loc[:, training_columns(fs)]),
            "periods": m["periods"] == plan["periods"],
        }
        if not all(checks.values()):
            raise KeibaAIError(f"候補 {candidate.name} の保存物が計画と一致しません: {[k for k, v in checks.items() if not v]}")
        bundles[candidate.name] = bundle

    track = dev["track_condition"].astype(str)
    scored: dict[str, pd.DataFrame] = {}
    models: dict[str, dict[str, object]] = {}
    for candidate in CANDIDATES:
        bundle = bundles[candidate.name]
        q = predict_q(bundle.model, bundle.feature_set, dev)
        frame = add_probabilities(dev, q, bundle.calibration_alpha)
        scored[candidate.name] = frame
        odds_rows = odds_band_report(frame)
        models[candidate.name] = {
            "version": bundle.version,
            "model_family": bundle.metadata["model_family"],
            "feature_set_version": bundle.metadata["feature_set_version"],
            "role": candidate.role,
            "params": bundle.metadata["params"],
            "alpha": bundle.calibration_alpha,
            "model_sha256_verified": bundle.metadata["model_sha256"],
            "probability": probability_report(frame),
            "track_condition_segments": _segment(frame, track, TRACK_CONDITION_CATEGORIES),
            "good_vs_heavy": _segment(frame, _goodness(track), ("良", "道悪（稍重・重・不良）", "欠損")),
            "odds_bands_post_race": odds_rows,
            "odds_100_plus": next((r for r in odds_rows if r["band"] == ODDS_100_PLUS), None),
        }
    bootstrap = BOOTSTRAP_SETTINGS
    pairs = []
    for left, right in COMPARISON_PAIRS:
        result = paired_bootstrap(dev, scored[left]["p"].to_numpy(), scored[right]["p"].to_numpy(),
                                  replicates=int(bootstrap["replicates"]), seed=int(bootstrap["seed"]))  # type: ignore[call-overload]
        pairs.append({"left": left, "right": right, **result})
    report: dict[str, object] = {
        "run_id": run_dir.name,
        "evaluated_at": (now or datetime.now()).astimezone().isoformat(timespec="seconds"),
        "status": "2024年の開発用比較（1回だけ）。2024年は開発用の検証で、未使用ホールドアウトではない。2025年は読み込んでおらず、評価していない。",
        "plan_file": COMPARISON_PLAN,
        "plan_sha256_verified": plan_sha,
        "dev_2024_sha256_verified": plan["data"]["dev_2024_sha256"],  # type: ignore[index]
        "data_max_race_date": str(dataset["race_date"].max()),
        "period": {"from": str(dev["race_date"].min()), "to": str(dev["race_date"].max()), "rows": int(len(dev)),
                   "races": int(dev["race_id"].nunique())},
        "models_fit_on": {"from": periods.fit_from, "to": periods.final_fit_to},
        "track_condition_provenance": TRACK_CONDITION_PROVENANCE,
        "track_condition_distribution_2024": {k: int(v) for k, v in track.value_counts().items()},
        "post_race_notice": POST_RACE_NOTICE,
        "models": models,
        "bootstrap": {"settings": bootstrap, "pairs": pairs},
        "decision_rule": DECISION_RULE,
        "decision": decide(models, pairs),
        "seconds": round(time.perf_counter() - started, 1),
    }
    json_sha = _write_read_only(run_dir / f"{COMPARISON_REPORT}.json", _dumps(report))
    text_sha = _write_read_only(run_dir / f"{COMPARISON_REPORT}.txt", format_report(report).encode("utf-8"))
    _append_log(models_dir, {"at": report["evaluated_at"], "run_id": run_dir.name, "event": "development_comparison_2024",
                             "file": f"{run_dir.name}/{COMPARISON_REPORT}.json", "sha256": json_sha,
                             "text_sha256": text_sha, "plan_sha256": plan_sha})
    return report


def decide(models: dict[str, dict[str, object]], pairs: list[dict[str, object]]) -> dict[str, object]:
    """事前に固定した DECISION_RULE を機械的に適用する（本番昇格はしない）。"""
    candidates = {name: m for name, m in models.items() if m["role"] == "candidate"}
    best = min(candidates, key=lambda n: float(candidates[n]["probability"]["normalized_p"]["log_loss"]))  # type: ignore[index]
    by_pair = {(p["left"], p["right"]): p for p in pairs}
    result: dict[str, object] = {"lowest_log_loss_candidate": best}
    if best == "logreg-v1":
        result["first_candidate_for_forward_evaluation"] = "logreg-v1"
        result["reason"] = "2024年の補正後 Log Loss は v1 のロジスティック回帰が最も小さかった。"
    else:
        interval = by_pair[(best, "logreg-v1")]["log_loss_p"]  # type: ignore[index]
        improved = float(interval["ci95_high"]) < 0  # type: ignore[index]
        result["first_candidate_for_forward_evaluation"] = best if improved else "logreg-v1（維持）"
        result["reason"] = (f"{best} − logreg-v1 の Log Loss 差 {float(interval['difference']):+.5f}"  # type: ignore[index]
                            f"（95%区間 {float(interval['ci95_low']):+.5f}〜{float(interval['ci95_high']):+.5f}）"  # type: ignore[index]
                            + ("。区間の上限が0未満のため改善を確認。" if improved else "。区間が0を含む（または悪化）ため v1 を維持。"))
    track_effects = {}
    for left, right in (("logreg-v2", "logreg-v2notrack"), ("hgb-v2", "hgb-v2notrack")):
        interval = by_pair[(left, right)]["log_loss_p"]  # type: ignore[index]
        high, low = float(interval["ci95_high"]), float(interval["ci95_low"])  # type: ignore[index]
        track_effects[f"{left} − {right}"] = ("改善を確認（区間の上限<0）" if high < 0 else "悪化（区間の下限>0）" if low > 0 else "効果は確認できない（区間が0を含む）")
    result["track_feature_effect"] = track_effects
    result["promotion"] = "本番モデルには昇格しない（この比較の範囲外）。"
    return result


# ---- 表示 ------------------------------------------------------------------------------------------------


def _f(value: object, digits: int = 5) -> str:
    return "―" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{float(value):.{digits}f}"  # type: ignore[arg-type]


def _pct(value: object) -> str:
    return "―" if value is None else f"{float(value) * 100:.2f}%"  # type: ignore[arg-type]


def format_report(report: dict[str, object]) -> str:
    lines = [f"jv-features-v2 開発用比較 2024年  実行ID {report['run_id']}  評価 {report['evaluated_at']}",
             f"位置づけ: {report['status']}",
             f"計画 SHA-256 {report['plan_sha256_verified']}（照合済み） / 2024年評価表 SHA-256 {report['dev_2024_sha256_verified']}",
             f"期間 {report['period']['from']}〜{report['period']['to']}  {report['period']['rows']}行 / {report['period']['races']}レース"  # type: ignore[index]
             f"  学習 {report['models_fit_on']['from']}〜{report['models_fit_on']['to']}  読み込んだ最終開催日 {report['data_max_race_date']}",  # type: ignore[index]
             "馬場状態の取得元: " + str(report["track_condition_provenance"]["training_and_development_source"]),  # type: ignore[index]
             "  予測時: " + str(report["track_condition_provenance"]["prediction_source"]),  # type: ignore[index]
             f"2024年の馬場状態の件数: {report['track_condition_distribution_2024']}", ""]
    models = report["models"]
    assert isinstance(models, dict)
    lines.append("[全体]（補正前 q/Σq → 補正後 p。LogLoss・Brier は小さいほど良い、ROC-AUC は大きいほど良い）")
    for name, m in models.items():
        prob = m["probability"]
        before, after, raw = prob["normalized_uncalibrated_p"], prob["normalized_p"], prob["raw_q"]
        lines.append(f"  {name:<17} {m['version']:<34} α={m['alpha']}  params={m['params']}")
        lines.append(f"    LogLoss {_f(before['log_loss'])} → {_f(after['log_loss'])}  Brier {_f(before['brier_score'])} → {_f(after['brier_score'])}"
                     f"  ROC-AUC {_f(before['roc_auc'], 4)} → {_f(after['roc_auc'], 4)}  （生の q: LogLoss {_f(raw['log_loss'])}）"
                     f"  1位の勝率 {_pct(prob['top_pick_win_rate']['model_p'])}"
                     f"  レース内合計 p {_f(prob['race_probability_sums']['p']['min'], 6)}〜{_f(prob['race_probability_sums']['p']['max'], 6)}")
    lines.append("\n[確率帯別]（補正後 p の帯: 件数 予測平均 / 実勝率）")
    for name, m in models.items():
        bands = "  ".join(f"{b['range']}:{b['count']}件 {_pct(b['mean_predicted'])}/{_pct(b['actual_win_rate'])}"
                          for b in m["probability"]["calibration_p"] if b["count"])
        lines.append(f"  {name:<17} {bands}")
    lines.append("\n[馬場状態別]（件数 / 実勝率 / 補正後 p 平均 / LogLoss / Brier）")
    for name, m in models.items():
        lines.append(f"  {name}")
        for seg in (*m["track_condition_segments"], *m["good_vs_heavy"]):
            if not seg["rows"]:
                lines.append(f"    {seg['segment']:<16} 0件")
                continue
            lines.append(f"    {seg['segment']:<16} {seg['rows']:>6}件 実{_pct(seg['actual_win_rate'])} 予測{_pct(seg['mean_p'])}"
                         f" LogLoss {_f(seg['log_loss_p'])} Brier {_f(seg['brier_p'])} AUC {_f(seg['roc_auc_p'], 4)}")
    lines.append(f"\n[確定オッズ帯別]（{report['post_race_notice']}）件数 / 実勝率 / 補正後 p 平均 / 補正前 p 平均")
    for name, m in models.items():
        parts = []
        for row in m["odds_bands_post_race"]:
            if row["rows"]:
                parts.append(f"{row['band']}:{row['rows']}件 実{_pct(row['actual_win_rate'])} p{_pct(row['p']['mean_predicted'])} 補正前{_pct(row['p_uncalibrated']['mean_predicted'])}")
        lines.append(f"  {name:<17} " + "  ".join(parts))
    lines.append("\n[ペアブートストラップ]（差 = 左 − 右。負なら左が良い。レース単位2000回・乱数固定）")
    for pair in report["bootstrap"]["pairs"]:  # type: ignore[index]
        ll, br = pair["log_loss_p"], pair["brier_p"]
        lines.append(f"  {pair['left']} − {pair['right']}: LogLoss {ll['difference']:+.6f}（95% {ll['ci95_low']:+.6f}〜{ll['ci95_high']:+.6f}）"
                     f"  Brier {br['difference']:+.7f}（95% {br['ci95_low']:+.7f}〜{br['ci95_high']:+.7f}）")
    decision = report["decision"]
    assert isinstance(decision, dict)
    lines.append(f"\n[事前に固定した判断規則の適用] {report['decision_rule']}")
    lines.append(f"  第一候補: {decision['first_candidate_for_forward_evaluation']}  理由: {decision['reason']}")
    lines.append(f"  馬場特徴量の追加効果: {decision['track_feature_effect']}")
    lines.append(f"  {decision['promotion']}")
    return "\n".join(lines) + "\n"
