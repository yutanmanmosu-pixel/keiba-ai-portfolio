"""v3 LightGBM の学習データ作成と評価（LogLoss・Brier・AUC・確率校正・新人騎手の検査・未来情報の検査）。

評価の比較は同じ行・同じ期間で行う:
- 開発用（2024年）: LightGBM 開発モデル（2023年まで学習）と、v2 比較時の hgb-v2 / logreg-v1（どちらも2023年まで学習。アーカイブ）
- 未使用期間（2025-01-01〜最新の確定結果）: LightGBM 運用モデル・v2 前向きモデル・v1 本番モデル（いずれも2024年まで学習）
勝率はレース内で合計1に正規化済みの p（各モデルの power scaling 後）。Accuracy は使わない。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.feature_sets import KEY_COLUMNS, get_feature_set
from keiba_ai.metrics import calibration_table, probability_metrics
from keiba_ai.production_features import HISTORY_START, prepare_model_dataset
from keiba_ai.production_features_v2 import build_features_v2
from keiba_ai.production_features_v3 import FEATURE_NAMES_V3, build_features_v3
from keiba_ai.production_model_v2 import ModelBundleV2, predict_frame_v2
from keiba_ai.production_service_v2 import POST_RACE_SOURCE_COLUMNS_V2, load_feature_source_v2

CALIBRATION_BINS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)


@dataclass
class EvaluationData:
    source: pd.DataFrame
    frame: pd.DataFrame  # 評価行（キー・target・v2 と v3 の特徴量）


def build_evaluation_data(conn: sqlite3.Connection, *, to_date: str, dataset_from: str = "2018-01-01") -> EvaluationData:
    """2017年〜to_date の材料から、v2（v1 を含む）と v3 の特徴量を同じ行で作る。"""
    source = load_feature_source_v2(conn, HISTORY_START, to_date)
    if source.empty:
        raise KeibaAIError("評価に使う過去データがありません。")
    v2 = build_features_v2(source)
    v3 = build_features_v3(source)
    dataset = prepare_model_dataset(source, v2, dataset_from, to_date)
    frame = dataset.frame
    extra = [c for c in FEATURE_NAMES_V3 if c not in frame.columns]
    v3_part = v3.loc[:, [*KEY_COLUMNS, *extra]]
    frame = frame.merge(v3_part, on=list(KEY_COLUMNS), how="left", validate="one_to_one")
    return EvaluationData(source=source, frame=frame)


def training_frame_v3(conn: sqlite3.Connection, *, to_date: str) -> pd.DataFrame:
    source = load_feature_source_v2(conn, HISTORY_START, to_date)
    if len(source) and str(source["race_date"].max()) > to_date:
        raise KeibaAIError(f"材料に {to_date} より後のレースが含まれています。")
    features = build_features_v3(source)
    return prepare_model_dataset(source, features, "2018-01-01", to_date).frame


def model_probabilities(bundle: ModelBundleV2, frame: pd.DataFrame) -> np.ndarray:
    """評価行にモデルの p（レース内合計1）を付ける。行の順番は frame と同じ。"""
    features = frame.loc[:, [*KEY_COLUMNS, *bundle.feature_set.feature_names]]
    return predict_frame_v2(bundle, features)["p"].to_numpy(dtype=float)


def race_log_loss(frame: pd.DataFrame, p: np.ndarray) -> float:
    """レース単位の Log Loss（勝ち馬の −log p の平均）。"""
    winners = frame["target"].to_numpy() == 1
    return float(-np.mean(np.log(np.clip(p[winners], 1e-15, 1.0))))


def model_report(frame: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    y = frame["target"].to_numpy()
    metrics = probability_metrics(y, p)
    top = pd.DataFrame({"race": frame["race_id"].to_numpy(), "p": p, "y": y}).sort_values(["race", "p"], ascending=[True, False])
    first = top.groupby("race", sort=False).head(1)
    table = calibration_table(y, p, bins=CALIBRATION_BINS)
    return {
        "rows": int(len(frame)), "races": int(frame["race_id"].nunique()),
        "race_log_loss": race_log_loss(frame, p),
        "log_loss": float(metrics["log_loss"]), "brier_score": float(metrics["brier_score"]), "roc_auc": float(metrics["roc_auc"]),
        "top1_win_rate": float(first["y"].mean()),
        "calibration": table.to_dict(orient="records") if isinstance(table, pd.DataFrame) else table,
    }


def paired_race_difference(frame: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, *, replicates: int = 2000,
                           seed: int = 20260919) -> dict[str, float]:
    """a − b のレース Log Loss の差（負なら a が良い）と、レース単位の再標本化による95%区間。"""
    winners = frame["target"].to_numpy() == 1
    diff = -np.log(np.clip(p_a[winners], 1e-15, 1)) + np.log(np.clip(p_b[winners], 1e-15, 1))
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(replicates)])
    return {"mean": float(diff.mean()), "ci95_low": float(np.percentile(means, 2.5)), "ci95_high": float(np.percentile(means, 97.5)),
            "races": int(len(diff))}


def jockey_inexperience_report(frame: pd.DataFrame, probabilities: dict[str, np.ndarray]) -> dict[str, object]:
    """騎乗数の少ない騎手の馬について、特徴量の騎手勝率・モデルの予測勝率の平均と、実際の勝率を比べる。"""
    career = frame["jockey_career_starts"].to_numpy(dtype=float)
    bands = {"0〜49騎乗": career < 50, "50〜199騎乗": (career >= 50) & (career < 200), "200〜999騎乗": (career >= 200) & (career < 1000),
             "1000騎乗〜": career >= 1000}
    y = frame["target"].to_numpy(dtype=float)
    rows = []
    for label, mask in bands.items():
        if not mask.any():
            continue
        row: dict[str, object] = {
            "band": label, "rows": int(mask.sum()), "actual_win_rate": float(y[mask].mean()),
            "feature_v1v2_jockey_win_rate_365d_mean": float(np.nanmean(frame.loc[mask, "jockey_win_rate_365d"].to_numpy(dtype=float))),
            "feature_v3_jockey_eb_win_rate_365d_mean": float(np.nanmean(frame.loc[mask, "jockey_eb_win_rate_365d"].to_numpy(dtype=float))),
        }
        for name, p in probabilities.items():
            row[f"model_{name}_mean_p"] = float(p[mask].mean())
        rows.append(row)
    return {"note": "予測勝率の平均が実際の勝率より大きいほど過大評価。騎乗数は2017年以降・前日まで。", "bands": rows}


def leak_check_v3(source: pd.DataFrame, check_date: str) -> dict[str, object]:
    """check_date 当日の結果・オッズ・払戻・当日の RA 馬場以外を変えずに空にして v3 を作り直し、馬場以外の全特徴量が一致すること。

    A: 材料（check_date まで）で作った v3 / B: check_date 当日の行の結果・オッズ・払戻を空にして作った v3 → 全特徴量が一致
    """
    cut = source[source["race_date"] <= check_date].copy()
    on_date = cut["race_date"] == check_date
    if not on_date.any():
        raise KeibaAIError(f"{check_date} のレースがありません。")
    full = build_features_v3(cut)
    blank = cut.copy()
    blank.loc[on_date, list(POST_RACE_SOURCE_COLUMNS_V2)] = None
    partial = build_features_v3(blank)
    index = on_date[on_date].index
    categorical = set(get_feature_set("jv-features-v3").categorical)
    mismatched: dict[str, int] = {}
    for name in FEATURE_NAMES_V3:
        a, b = full.loc[index, name], partial.loc[index, name]
        same = (a.astype(str) == b.astype(str)).to_numpy() if name in categorical else np.isclose(
            a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True, rtol=0, atol=1e-12)
        if not same.all():
            mismatched[name] = int((~same).sum())
    return {"check_date": check_date, "rows": int(on_date.sum()), "mismatched_after_removing_results": mismatched}


def archive_model_dir(archive_root: Path, prefix: str) -> Path | None:
    matches = sorted(p for p in archive_root.glob(f"*/{prefix}-*") if (p / "metadata.json").is_file())
    return matches[0] if len(matches) == 1 else None
