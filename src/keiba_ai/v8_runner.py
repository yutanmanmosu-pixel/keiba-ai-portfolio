"""v8 候補の研究（evaluate-v8）。**v7 の本番コード・本番モデルは変更しない。v8 は候補のまま。**

やり方:
- v7 の187特徴量は `data/snapshots/v7_features_*.pkl`（確定済みスナップショット）から読む（DBから作り直さない）。
- v8 の候補特徴量だけを DB から作り、race_id・horse_number で突き合わせる。
- 重複の確認 → グループ別アブレーション（2022〜2024年の walk-forward）→ 有効グループの重要度。

採否の規則（結果を見る前に固定）:
- 主指標はレース LogLoss・LogLoss・Brier・calibration。AUC は副指標。**回収率は参考で、採否の理由にしない。**
- グループを採用するのは「2022・2023・2024年の**3年すべて**でレース LogLoss が v7 より小さく、3年平均の Brier が悪化しない」場合だけ。
  1年だけ大きく改善して他の年が悪化するグループは採用しない。
- 2025・2026年は参考のみ（特徴量の選択には使わない）。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import v4_experiment as ex
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.production_features_v6 import load_feature_source_v6
from keiba_ai.production_features_v8 import FEATURE_NAMES_V8, NEW_GROUPS_V8, NEW_SPECS_V8, build_features_v8
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q

VALIDATION_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
HIGH_CORRELATION = 0.90  # これ以上は「ほぼ同じ情報」とみなして報告する


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def feature_set_of(names: list[str], version: str):  # noqa: ANN201
    """v7（jv-features-v6）の特徴量セットに v8 の列を足した FeatureSet を作る。"""
    from dataclasses import replace

    base = get_feature_set("jv-features-v6")
    numeric = tuple(n for n in names if n in base.numeric or n in FEATURE_NAMES_V8)
    categorical = tuple(n for n in names if n in base.categorical)
    return replace(base, version=version, feature_names=tuple(names), numeric=numeric, categorical=categorical)


def fit_predict(frame: pd.DataFrame, names: list[str], params: dict[str, float], year: int):  # noqa: ANN201
    fs = feature_set_of(names, "tmp")
    fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
    rows = frame[frame["race_date"].str.startswith(str(year))].reset_index(drop=True)
    q = predict_q(fit_lgbm(fs, params, fit), fs, rows)
    return rows, ex.normalize(rows["race_id"], q)


def walk_forward(frame: pd.DataFrame, names: list[str], params: dict[str, float]) -> dict[str, object]:
    years: dict[str, object] = {}
    for year in VALIDATION_YEARS:
        rows, p = fit_predict(frame, names, params, year)
        report = ex.prob_report(rows, p)
        report.pop("calibration")
        years[str(year)] = report
    return {"years": years,
            "mean_race_log_loss": float(np.mean([v["race_log_loss"] for v in years.values()])),
            "mean_log_loss": float(np.mean([v["log_loss"] for v in years.values()])),
            "mean_brier_score": float(np.mean([v["brier_score"] for v in years.values()])),
            "mean_roc_auc": float(np.mean([v["roc_auc"] for v in years.values()])),
            "mean_calibration_error": float(np.mean([v["calibration_error"] for v in years.values()]))}


def duplication_report(frame: pd.DataFrame, base_names: list[str]) -> dict[str, object]:
    """v8 の候補が、v7 の187特徴量とどれだけ同じ情報を持っているか（相関）。"""
    sample = frame[frame["race_date"] >= "2022-01-01"]
    sample = sample.sample(min(60000, len(sample)), random_state=20260920)
    base = sample[base_names].apply(pd.to_numeric, errors="coerce")
    rows = []
    for name in FEATURE_NAMES_V8:
        values = pd.to_numeric(sample[name], errors="coerce")
        if values.notna().sum() < 1000:
            rows.append({"feature": name, "missing_rate": float(values.isna().mean()), "note": "欠損が多い"})
            continue
        correlation = base.corrwith(values).abs().sort_values(ascending=False)
        top = correlation.head(1)
        rows.append({"feature": name, "missing_rate": float(values.isna().mean()),
                     "closest_v7_feature": str(top.index[0]), "abs_correlation": float(top.iloc[0]),
                     "duplicate": bool(top.iloc[0] >= HIGH_CORRELATION)})
    return {"threshold": HIGH_CORRELATION, "rows": rows,
            "duplicates": [r["feature"] for r in rows if r.get("duplicate")]}


def importance_report(frame: pd.DataFrame, names: list[str], params: dict[str, float], new_names: list[str]) -> dict[str, object]:
    """採用した新特徴量を、モデルが本当に使っているか（gain と SHAP の大きさ）。"""
    from keiba_ai.production_model_v2 import model_input

    fs = feature_set_of(names, "importance")
    fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] <= "2024-12-31")].reset_index(drop=True)
    model = fit_lgbm(fs, params, fit)
    sample = fit[fit["race_date"].str.startswith("2024")].sample(min(30000, int((fit["race_date"].str[:4] == "2024").sum())),
                                                                 random_state=20260920)
    design = model.named_steps["preprocess"].transform(model_input(sample, fs))
    booster = model.named_steps["model"].booster_
    contributions = booster.predict(design, pred_contrib=True)[:, :-1]
    table = pd.DataFrame({"feature": list(design.columns), "gain": booster.feature_importance("gain"),
                          "mean_abs_shap": np.abs(contributions).mean(axis=0)})
    table["gain_share"] = table["gain"] / table["gain"].sum()
    table["shap_share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    table["rank_by_gain"] = table["gain"].rank(ascending=False).astype(int)
    new_rows = table[table["feature"].isin(new_names)].sort_values("gain", ascending=False)
    return {"new_features": new_rows.to_dict(orient="records"),
            "top20_overall": table.sort_values("gain", ascending=False).head(20).to_dict(orient="records")}


def run(conn, *, params: dict[str, float], snapshot_path: str) -> dict[str, object]:  # noqa: ANN001
    started = time.perf_counter()
    from keiba_ai.dataset_snapshot import load_snapshot

    log(f"v7 のスナップショットを読む: {snapshot_path}")
    snapshot = load_snapshot(snapshot_path)
    base_names = list(snapshot["feature_names"])
    frame = snapshot["train"]  # 2018-01-01〜2024-12-31（学習・検証に使う期間）
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "snapshot": snapshot_path, "snapshot_created_at": snapshot.get("created_at"),
        "base_model_version": snapshot.get("model_version"), "base_feature_version": snapshot.get("feature_version"),
        "base_feature_count": len(base_names), "validation_years": VALIDATION_YEARS,
        "rule": ("3年すべてでレース LogLoss が改善し、3年平均の Brier が悪化しないグループだけ採用。"
                 "回収率は採否の理由にしない。2025・2026年は選択に使わない"),
        "notes": ["v7 の187特徴量はスナップショットから読み、DBから作り直していない",
                  "本番は v7 のまま。v8 は候補として保存するだけ"],
    }
    log(f"v7 特徴量 {len(base_names)}個 / 行 {len(frame):,}")

    log("v8 の候補特徴量を作る（DBから。v7 の特徴量は作らない）")
    to_date = str(frame["race_date"].max())
    source = load_feature_source_v6(conn, "2017-01-01", to_date)
    extra = build_features_v8(source)
    extra["horse_number"] = extra["horse_number"].astype(str).str.zfill(2)
    frame = frame.copy()
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
    merged = frame.merge(extra[["race_id", "horse_number", *FEATURE_NAMES_V8]], on=["race_id", "horse_number"], how="left")
    if len(merged) != len(frame):
        raise ValueError(f"突き合わせで行数が変わりました: {len(frame)} → {len(merged)}")
    report["merged_rows"] = int(len(merged))
    report["new_feature_missing_rate"] = {name: float(merged[name].isna().mean()) for name in FEATURE_NAMES_V8}
    log(f"突き合わせ {len(merged):,}行（新特徴量 {len(FEATURE_NAMES_V8)}個）")

    log("重複の確認（v7 の特徴量との相関）")
    report["duplication"] = duplication_report(merged, base_names)
    if report["duplication"]["duplicates"]:
        log(f"  ほぼ同じ情報: {report['duplication']['duplicates']}")

    groups = {g: [s.name for s in NEW_SPECS_V8 if s.group == g] for g in NEW_GROUPS_V8}
    log("A: v7 baseline（2022〜2024年）")
    arms: dict[str, dict[str, object]] = {"A_v7_baseline": walk_forward(merged, base_names, params)}
    base = arms["A_v7_baseline"]
    for group, names in groups.items():
        log(f"+{group}")
        arms[f"+{group}"] = walk_forward(merged, base_names + names, params)
    kept = []
    for group in groups:
        arm = arms[f"+{group}"]
        better_every_year = all(arm["years"][str(y)]["race_log_loss"] < base["years"][str(y)]["race_log_loss"]
                                for y in VALIDATION_YEARS)
        brier_ok = arm["mean_brier_score"] <= base["mean_brier_score"] + 1e-6
        if better_every_year and brier_ok:
            kept.append(group)
    selected = base_names + [n for g in kept for n in groups[g]]
    if kept:
        log(f"採用グループ: {kept}")
        arms["F_selected"] = walk_forward(merged, selected, params)
    all_new = base_names + list(FEATURE_NAMES_V8)
    log("全部入り")
    arms["G_all"] = walk_forward(merged, all_new, params)
    candidates = {name: arms[name] for name in ("F_selected", "G_all") if name in arms}
    chosen = min(candidates, key=lambda k: candidates[k]["mean_race_log_loss"]) if candidates else "A_v7_baseline"
    chosen_names = {"F_selected": selected, "G_all": all_new, "A_v7_baseline": base_names}[chosen]
    improved = bool(candidates and candidates[chosen]["mean_race_log_loss"] < base["mean_race_log_loss"]
                    and all(candidates[chosen]["years"][str(y)]["race_log_loss"] < base["years"][str(y)]["race_log_loss"]
                            for y in VALIDATION_YEARS))
    report["ablation"] = {"arms": arms, "kept_groups": kept, "chosen": chosen,
                          "chosen_feature_count": len(chosen_names), "improved_vs_v7": improved}
    log(f"選ばれた構成: {chosen}（{len(chosen_names)}特徴量・v7より改善: {improved}）")

    if improved:
        log("重要度（gain・SHAP）")
        new_in_chosen = [n for n in FEATURE_NAMES_V8 if n in chosen_names]
        report["importance"] = importance_report(merged, chosen_names, params, new_in_chosen)
    report["chosen_features"] = chosen_names
    report["seconds"] = round(time.perf_counter() - started, 1)
    return report
