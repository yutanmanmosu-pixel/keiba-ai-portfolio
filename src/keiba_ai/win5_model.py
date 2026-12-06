"""WIN5 の早期予想モデル（馬体重の発表前・オッズが無くても予測できる勝率モデル）。

v5 本番の時点予測（30/20/10分前）とは別のモデル・別の保存先で、**v5 の本番コード・本番モデルは変更しない。**

使える情報（予測時点までに分かるものだけ）:
- 出馬表（枠・斤量・騎手・調教師・ブリンカー）、過去走から作る指標（タイム指数・着差・前走レベル・クラス・脚質・
  予想ペース・コース適性）、ローテーション。
- **使わない**: 馬体重（当日発表なので早期予想では未発表。特徴量セットから外す）、オッズ・人気（そもそも基本モデルは使わない）、
  当該レースの結果。

勝率はレース内で合計1に正規化する（power_normalize。α は時系列 out-of-fold で決める）。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.feature_sets import get_feature_set
from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_features import HISTORY_START, prepare_model_dataset
from keiba_ai.production_features_v5 import FEATURE_SPECS_V5
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import ModelBundleV2, predict_q
from keiba_ai.production_service_v2 import load_development_source
from keiba_ai.win5 import ConfidenceModel, fit_confidence

EXCLUDED_GROUPS: tuple[str, ...] = ("body_weight",)  # 当日発表のものは早期予想では使わない
SELECTION_DATA_TO = "2024-12-31"
OOF_YEARS = range(2019, 2025)
CALIBRATION_YEARS = ("2019-01-01", "2023-12-31")
CONFIDENCE_YEARS = (2022, 2023, 2024)


def early_feature_names() -> list[str]:
    """v5 の特徴量から、当日発表の馬体重グループを除いたもの。"""
    return [s.name for s in FEATURE_SPECS_V5 if s.group not in EXCLUDED_GROUPS]


def early_feature_set(names: list[str] | None = None, version: str = "jv-features-v5-early"):  # noqa: ANN201
    chosen = names or early_feature_names()
    full = get_feature_set("jv-features-v5")
    return replace(full, version=version, feature_names=tuple(chosen), numeric=tuple(n for n in chosen if n in full.numeric),
                   categorical=tuple(n for n in chosen if n in full.categorical))


def win5_bundle(directory: Path, meta: dict[str, object], model: object) -> ModelBundleV2:
    """保存した早期モデルを、既存の予測経路（predict_and_save_v2）で使えるようにする。"""
    feature_set = early_feature_set(list(meta["feature_names"]))  # type: ignore[arg-type]

    class Win5Bundle(ModelBundleV2):
        @property
        def feature_set(self):  # noqa: ANN202
            return feature_set

    return Win5Bundle(model_dir=directory, model=model, metadata={
        "version": f"{meta['version']}/win5-early", "feature_set_version": "jv-features-v5",
        "calibration": {"alpha": meta["alpha"]}, "model_sha256": meta["sha256"]["base_model.joblib"],  # type: ignore[index]
        "model_file": "base_model.joblib", "training_data_version": f"jv-history-{HISTORY_START}-to-{SELECTION_DATA_TO}"})


def _yearly_out_of_fold(frame: pd.DataFrame, feature_set, params: dict[str, float]) -> np.ndarray:  # noqa: ANN001
    """各年を「その年より前」で学習して予測する（時系列 out-of-fold）。"""
    q = np.full(len(frame), np.nan)
    for year in OOF_YEARS:
        fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame["race_date"].str.startswith(str(year)).to_numpy()
        if not rows.any() or fit.empty:
            continue
        q[rows] = predict_q(fit_lgbm(feature_set, params, fit), feature_set, frame[rows])
    return q


def train_early_model(conn, *, params: dict[str, float], log=print) -> dict[str, object]:  # noqa: ANN001
    """早期モデルを学習し、α と自信度の校正、年ごとの当たり具合を返す（保存は呼び出し側）。"""
    log("材料（2017年〜2024年）と特徴量（v5 から馬体重を除く）")
    source = load_development_source(conn, to_date=SELECTION_DATA_TO)
    names = early_feature_names()
    feature_set = early_feature_set(names)
    features = get_feature_set("jv-features-v5").build(source)
    frame = prepare_model_dataset(source, features, "2018-01-01", SELECTION_DATA_TO).frame
    log(f"学習行 {len(frame):,}（特徴量 {len(names)}。馬体重グループは除外）")

    q = _yearly_out_of_fold(frame, feature_set, params)
    ok = ~np.isnan(q)
    train = ok & frame["race_date"].between(*CALIBRATION_YEARS).to_numpy()
    alpha = fit_power_calibration(pd.DataFrame({"race_id": frame.loc[train, "race_id"], "q": q[train],
                                                "target": frame.loc[train, "target"]})).alpha
    p = np.full(len(frame), np.nan)
    p[ok] = power_normalize(frame.loc[ok, "race_id"], q[ok], alpha)
    log(f"α = {alpha:.4f}")

    from keiba_ai import v4_experiment as ex

    years: dict[str, object] = {}
    for year in CONFIDENCE_YEARS:
        rows = frame["race_date"].str.startswith(str(year)).to_numpy() & ok
        report = ex.prob_report(frame[rows].reset_index(drop=True), p[rows])
        report.pop("calibration")
        years[str(year)] = report

    # 自信度の校正（2022〜2024年の out-of-fold 予測を使う。AI1位が勝ったかを当てる）
    part = frame[ok & frame["race_date"].str.slice(0, 4).isin([str(y) for y in CONFIDENCE_YEARS]).to_numpy()].copy()
    part["p"] = p[ok & frame["race_date"].str.slice(0, 4).isin([str(y) for y in CONFIDENCE_YEARS]).to_numpy()]
    races, top1_won = [], []
    for _, rows in part.groupby("race_id", sort=False):
        probabilities = rows["p"].to_numpy(float)
        if len(probabilities) < 2 or not np.isfinite(probabilities).all():
            continue
        races.append(probabilities)
        top1_won.append(int(rows["target"].to_numpy()[int(np.argmax(probabilities))] == 1))
    confidence = fit_confidence(races, np.array(top1_won), years=tuple(str(y) for y in CONFIDENCE_YEARS))
    log(f"自信度の校正: {len(races):,}レース")

    scores = np.array([confidence.score(probabilities) for probabilities in races])
    won = np.array(top1_won, dtype=float)
    bands = []
    for lo, hi, label in ((0, 20, "0〜19"), (20, 40, "20〜39"), (40, 60, "40〜59"), (60, 80, "60〜79"), (80, 101, "80〜100")):
        mask = (scores >= lo) & (scores < hi)
        if mask.any():
            bands.append({"band": label, "races": int(mask.sum()), "ai_top1_win_rate": float(won[mask].mean()),
                          "mean_ai_top1_probability": float(np.mean([p_[np.argmax(p_)] for p_, m in zip(races, mask, strict=True) if m]))})

    log("最終モデル（2018〜2024年）を学習")
    model = fit_lgbm(feature_set, params, frame.reset_index(drop=True))
    return {"model": model, "alpha": float(alpha), "confidence": confidence, "feature_names": names,
            "train_rows": int(len(frame)), "metrics_by_year": years, "confidence_bands": bands,
            "confidence_races": len(races)}


def predict_legs(conn, bundle: ModelBundleV2, race_ids: list[str], predicted_at: str) -> pd.DataFrame:  # noqa: ANN001
    """指定レースの早期勝率（レース内合計1）。保存はしない。"""
    from keiba_ai.production_service_v2 import predict_and_save_v2

    races = pd.read_sql_query(
        "SELECT race_id, race_key, race_date, place_code, place_name, race_number, race_name, start_time, data_kubun, track_code,"
        " condition_code_2yo, condition_code_3yo, condition_code_4yo, condition_code_5up, condition_code_youngest"
        f" FROM jv_races WHERE race_id IN ({','.join('?' for _ in race_ids)}) ORDER BY start_time, race_id",
        conn, params=race_ids, dtype="object")
    if races.empty:
        return pd.DataFrame()
    outcome = predict_and_save_v2(conn, bundle, races, save=False, predicted_at=predicted_at)
    table = outcome.table
    if table.empty:
        return table
    table = table.merge(races[["race_id", "place_name", "race_number", "race_name", "start_time"]], on="race_id", how="left")
    return table
