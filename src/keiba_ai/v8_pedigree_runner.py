"""血統・調教を足した v8 候補の評価（evaluate-v8-plus）。**v7 の本番は変更しない。候補のまま。**

比較する構成（2022〜2024年の walk-forward。2025・2026年は参考のみ）:
- v7 baseline（187特徴量。スナップショットから読む）
- v8 current（v7 ＋ 重複を除いた v8 候補）
- v8 + pedigree（さらに血統8個）
- v8 + training（さらに調教）
- v8 + pedigree + training

指標: レース LogLoss・LogLoss・Brier・calibration（主）、AUC（副）。回収率は採否の理由にしない。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import v4_experiment as ex
from keiba_ai.dataset_snapshot import load_snapshot
from keiba_ai.production_features_pedigree import (
    PEDIGREE_FEATURE_NAMES,
    attach_pedigree,
    build_pedigree_features,
    load_pedigree,
)
from keiba_ai.production_features_v6 import load_feature_source_v6
from keiba_ai.production_features_v8 import FEATURE_NAMES_V8, build_features_v8
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q

VALIDATION_YEARS = (2022, 2023, 2024)


def feature_set_of(names: list[str], version: str):  # noqa: ANN201
    """名前の並びから FeatureSet を作る。分類型の列以外はすべて数値として渡す。

    v8_runner.feature_set_of は v8 の特徴量しか数値として通さないので、血統・調教の列がモデルに届かない。
    ここでは「jv-features-v6 で分類型として登録されている列」だけを分類型にし、残りは数値にする。
    """
    from dataclasses import replace

    from keiba_ai.feature_sets import get_feature_set

    base = get_feature_set("jv-features-v6")
    categorical = tuple(n for n in names if n in base.categorical)
    numeric = tuple(n for n in names if n not in set(categorical))
    missing = set(names) - set(numeric) - set(categorical)
    if missing:  # 取りこぼすとモデルに届かず、比較が「差なし」になってしまう
        raise ValueError(f"特徴量セットに入らなかった列があります: {sorted(missing)}")
    return replace(base, version=version, feature_names=tuple(names), numeric=numeric, categorical=categorical)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def walk_forward(frame: pd.DataFrame, names: list[str], params: dict[str, float]) -> dict[str, object]:
    years: dict[str, object] = {}
    for year in VALIDATION_YEARS:
        fs = feature_set_of(names, "tmp")
        fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame[frame["race_date"].str.startswith(str(year))].reset_index(drop=True)
        q = predict_q(fit_lgbm(fs, params, fit), fs, rows)
        report = ex.prob_report(rows, ex.normalize(rows["race_id"], q))
        report.pop("calibration")
        years[str(year)] = report
    return {"years": years,
            "mean_race_log_loss": float(np.mean([v["race_log_loss"] for v in years.values()])),
            "mean_log_loss": float(np.mean([v["log_loss"] for v in years.values()])),
            "mean_brier_score": float(np.mean([v["brier_score"] for v in years.values()])),
            "mean_roc_auc": float(np.mean([v["roc_auc"] for v in years.values()])),
            "mean_calibration_error": float(np.mean([v["calibration_error"] for v in years.values()]))}


def build_frame(conn, snapshot_path: str, *, with_pedigree: bool = True, with_training: bool = True,  # noqa: ANN001, ANN201
                splits: tuple[str, ...] = ("train",)):
    """スナップショットの v7 特徴量に、v8・血統・調教の候補を突き合わせた表を作る。

    splits で使う区間を選ぶ。既定は train（2018〜2024年）だけ。
    ("train", "reference") にすると 2025・2026年の行も入る（**参考用。採否の判断には使わない**）。
    validation は train と重なるので足さない。
    """
    snapshot = load_snapshot(snapshot_path)
    base_names = list(snapshot["feature_names"])
    parts = [snapshot[s] for s in splits if len(snapshot[s])]
    frame = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0].copy()
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
    to_date = str(frame["race_date"].max())
    log("材料を読む（v6 の読み込み経路）")
    source = load_feature_source_v6(conn, "2017-01-01", to_date)

    log("v8 候補の特徴量")
    extra = build_features_v8(source)
    extra["horse_number"] = extra["horse_number"].astype(str).str.zfill(2)
    frame = frame.merge(extra[["race_id", "horse_number", *FEATURE_NAMES_V8]], on=["race_id", "horse_number"], how="left")

    pedigree_names: list[str] = []
    if with_pedigree:
        pedigree = load_pedigree(conn)
        log(f"血統: {len(pedigree):,}頭ぶん読み込み")
        if not pedigree.empty:
            attached = attach_pedigree(source, pedigree)
            features = build_pedigree_features(attached)
            features["horse_number"] = features["horse_number"].astype(str).str.zfill(2)
            frame = frame.merge(features[["race_id", "horse_number", *PEDIGREE_FEATURE_NAMES]],
                                on=["race_id", "horse_number"], how="left")
            pedigree_names = list(PEDIGREE_FEATURE_NAMES)

    training_names: list[str] = []
    if with_training:
        from keiba_ai.production_features_training import (
            TRAINING_FEATURE_NAMES,
            build_training_features,
            load_training,
        )

        workouts = load_training(conn)
        log(f"調教: 坂路 {len(workouts['hanro']):,}本 / ウッド {len(workouts['wood']):,}本")
        if len(workouts["hanro"]) or len(workouts["wood"]):
            features = build_training_features(source, workouts)
            features["horse_number"] = features["horse_number"].astype(str).str.zfill(2)
            frame = frame.merge(features[["race_id", "horse_number", *TRAINING_FEATURE_NAMES]],
                                on=["race_id", "horse_number"], how="left")
            training_names = list(TRAINING_FEATURE_NAMES)
    return frame, base_names, pedigree_names, training_names


def importance_of(frame: pd.DataFrame, names: list[str], params: dict[str, float],
                  watched: list[str], *, sample_rows: int = 30_000) -> dict[str, object]:
    """血統・調教の特徴量をモデルが本当に使っているか（gain / SHAP / permutation）。

    permutation は「その列だけ行をシャッフルして Race LogLoss がどれだけ悪くなるか」で測る。
    gain・SHAP は学習時の使われ方、permutation は予測への効き方を見るので、3つ並べて判断する。
    """
    from keiba_ai.production_model_v2 import model_input

    fs = feature_set_of(names, "importance")
    fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] <= "2023-12-31")].reset_index(drop=True)
    check = frame[frame["race_date"].str.startswith("2024")].reset_index(drop=True)
    model = fit_lgbm(fs, params, fit)

    sample = check.sample(min(sample_rows, len(check)), random_state=20260921).reset_index(drop=True)
    design = model.named_steps["preprocess"].transform(model_input(sample, fs))
    booster = model.named_steps["model"].booster_
    contributions = booster.predict(design, pred_contrib=True)[:, :-1]
    table = pd.DataFrame({"feature": list(design.columns), "gain": booster.feature_importance("gain"),
                          "mean_abs_shap": np.abs(contributions).mean(axis=0)})
    table["gain_share"] = table["gain"] / max(table["gain"].sum(), 1e-12)
    table["shap_share"] = table["mean_abs_shap"] / max(table["mean_abs_shap"].sum(), 1e-12)
    table["rank_by_gain"] = table["gain"].rank(ascending=False).astype(int)

    # permutation: 2024年の全行で、列を1つずつ入れ替えて Race LogLoss の悪化量を見る
    base_loss = ex.prob_report(check, ex.normalize(check["race_id"], predict_q(model, fs, check)))["race_log_loss"]
    rng = np.random.default_rng(20260921)
    permutation: dict[str, float] = {}
    for name in watched:
        if name not in check.columns:
            continue
        shuffled = check.copy()
        shuffled[name] = check[name].to_numpy()[rng.permutation(len(check))]
        loss = ex.prob_report(shuffled, ex.normalize(shuffled["race_id"], predict_q(model, fs, shuffled)))["race_log_loss"]
        permutation[name] = float(loss - base_loss)  # 正なら「その列を壊すと悪くなる」＝効いている

    watched_rows = table[table["feature"].isin(watched)].sort_values("gain", ascending=False)
    rows = watched_rows.to_dict(orient="records")
    for row in rows:
        row["permutation_race_log_loss_increase"] = permutation.get(str(row["feature"]))
    return {"base_race_log_loss_2024": float(base_loss), "watched": rows,
            "top20_overall": table.sort_values("gain", ascending=False).head(20).to_dict(orient="records"),
            "note": "学習は2018〜2023年、測るのは2024年。permutation はその列だけ行をシャッフルした悪化量"}


def run(conn, *, params: dict[str, float], snapshot_path: str, v8_names: list[str],  # noqa: ANN001
        with_pedigree: bool = True, with_training: bool = True) -> dict[str, object]:
    started = time.perf_counter()
    frame, base_names, pedigree_names, training_names = build_frame(
        conn, snapshot_path, with_pedigree=with_pedigree, with_training=with_training)
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "snapshot": snapshot_path,
        "validation_years": VALIDATION_YEARS, "rows": int(len(frame)),
        "pedigree_features": pedigree_names, "training_features": training_names,
        "coverage": {name: float(frame[name].notna().mean()) for name in (*pedigree_names, *training_names)},
        "notes": ["2025・2026年は選択に使わない", "本番は v7 のまま。これは候補の研究",
                  "血統は不変情報、調教はレース日より前のものだけを使う"],
    }
    arms: dict[str, object] = {}
    configurations = {"A_v7_baseline": base_names, "B_v8_current": base_names + v8_names}
    if pedigree_names:
        configurations["C_v8_pedigree"] = base_names + v8_names + pedigree_names
    if training_names:
        configurations["D_v8_training"] = base_names + v8_names + training_names
    if pedigree_names and training_names:
        configurations["E_v8_pedigree_training"] = base_names + v8_names + pedigree_names + training_names
    for name, names in configurations.items():
        log(f"{name}（{len(names)}特徴量）")
        arms[name] = walk_forward(frame, names, params)
    base = arms["A_v7_baseline"]
    for name, arm in arms.items():
        arm["better_every_year"] = all(  # type: ignore[index]
            arm["years"][str(y)]["race_log_loss"] < base["years"][str(y)]["race_log_loss"] for y in VALIDATION_YEARS)  # type: ignore[index]
    report["arms"] = arms
    report["seconds"] = round(time.perf_counter() - started, 1)
    return report
