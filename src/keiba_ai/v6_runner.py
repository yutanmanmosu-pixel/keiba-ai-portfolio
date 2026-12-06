"""v6 候補の基本モデル評価（evaluate-v6）。**v5 の本番コード・本番モデルは変更しない。**

比較の基準は models/lgbm/baselines/v5-baseline.json の v5（本番で稼働中）。

期間（2025・2026年は選択に使わない）:
- 年ごとの検証（2022・2023・2024年。各年を 2018年〜前年で学習）。
- 採否の規則（結果を見る前に固定）:
  * 単独追加の採否は「3年平均のレース LogLoss が v5 より小さく、3年平均の Brier が悪化しない」。
  * 最終の組み合わせは、採用されたグループを全部入れたものと「全部入り」のうち、3年平均のレース LogLoss が小さいほう。
- ラップ適性（RA のラップ）は取り込みが済んでから別グループとして追加する。この評価には入っていない。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import v4_experiment as ex
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.metrics import calibration_table
from keiba_ai.production_calibration import power_normalize
from keiba_ai.production_features import HISTORY_START, prepare_model_dataset
from keiba_ai.production_features_v5 import FEATURE_SPECS_V5
from keiba_ai.production_features_v6 import (
    CAREER_BANDS,
    FEATURE_SPECS_V6,
    NEW_GROUPS_V6,
    build_features_v6,
    load_feature_source_v6,
)
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q

VALIDATION_YEARS = (2022, 2023, 2024)
SELECTION_DATA_TO = "2024-12-31"  # 選択に使う期間の上限（2025・2026年は読まない）
LOW_CAREER_STARTS = 3  # 「少キャリア」= 出走2戦以下


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def feature_set_of(names: list[str], version: str):  # noqa: ANN201
    """v6 の表から、指定した特徴量だけを使う FeatureSet を作る（作成は build_features_v6）。"""
    from dataclasses import replace

    specs = {s.name: s for s in FEATURE_SPECS_V6}
    full = get_feature_set("jv-features-v6")
    return replace(full, version=version, feature_names=tuple(names), numeric=tuple(n for n in names if specs[n].kind == "numeric"),
                   categorical=tuple(n for n in names if specs[n].kind == "categorical"))


def fit_predict(frame: pd.DataFrame, names: list[str], params: dict[str, float], fit_to_year: int, eval_year: int):  # noqa: ANN201
    """2018年〜fit_to_year で学習し、eval_year の行の勝率（レース内合計1）を返す。"""
    fs = feature_set_of(names, "tmp")
    fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{fit_to_year + 1}-01-01")].reset_index(drop=True)
    rows = frame[frame["race_date"].str.startswith(str(eval_year))].reset_index(drop=True)
    q = predict_q(fit_lgbm(fs, params, fit), fs, rows)
    return rows, ex.normalize(rows["race_id"], q)


def walk_forward(frame: pd.DataFrame, names: list[str], params: dict[str, float], *, keep_rows: bool = False) -> dict[str, object]:
    years: dict[str, object] = {}
    kept: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for year in VALIDATION_YEARS:
        rows, p = fit_predict(frame, names, params, year - 1, year)
        report = ex.prob_report(rows, p)
        report.pop("calibration")
        years[str(year)] = report
        if keep_rows:
            kept[str(year)] = (rows, p)
    result: dict[str, object] = {
        "years": years,
        "mean_race_log_loss": float(np.mean([v["race_log_loss"] for v in years.values()])),
        "mean_brier_score": float(np.mean([v["brier_score"] for v in years.values()])),
        "mean_log_loss": float(np.mean([v["log_loss"] for v in years.values()])),
        "mean_roc_auc": float(np.mean([v["roc_auc"] for v in years.values()])),
    }
    if keep_rows:
        result["_rows"] = kept
    return result


def _win_payout_roi(rows: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    """参考: 各レースで AI 勝率1位の馬を単勝100円で買ったときの回収率（選択には使わない）。"""
    table = rows.assign(p=p).sort_values(["race_id", "p", "horse_number"], ascending=[True, False, True])
    top = table.groupby("race_id", sort=False).head(1)
    hits = top["target"].to_numpy() == 1
    payout = float(top.loc[hits, "win_payout_yen"].fillna(0).sum())
    return {"races": int(len(top)), "hits": int(hits.sum()), "hit_rate": float(hits.mean()) if len(top) else None,
            "recovery_rate_pct": payout / (100 * len(top)) * 100 if len(top) else None}


def _band_report(rows: pd.DataFrame, p: np.ndarray, mask: np.ndarray) -> dict[str, object]:
    part, probability = rows[mask].reset_index(drop=True), p[mask]
    if part.empty or part["target"].nunique() < 2:
        return {"rows": int(mask.sum()), "note": "データ不足"}
    report = ex.prob_report(part, probability)
    table = report.pop("calibration")
    report["calibration"] = [row for row in table if row["count"]]
    return report


def career_band_analysis(frame: pd.DataFrame, names: list[str], params: dict[str, float], label: str) -> dict[str, object]:
    """キャリア帯ごとの当たり具合（3年ぶんをまとめて集計）。"""
    parts, probabilities = [], []
    for year in VALIDATION_YEARS:
        rows, p = fit_predict(frame, names, params, year - 1, year)
        parts.append(rows)
        probabilities.append(p)
    rows = pd.concat(parts, ignore_index=True)
    p = np.concatenate(probabilities)
    starts = pd.to_numeric(rows["career_starts"], errors="coerce").to_numpy(float)
    bands = {band: _band_report(rows, p, (starts >= lo) & (starts < hi)) for lo, hi, band in CAREER_BANDS}
    return {"model": label, "bands": bands, "all": _band_report(rows, p, np.ones(len(rows), dtype=bool))}


def low_career_model(frame: pd.DataFrame, names: list[str], params: dict[str, float]) -> dict[str, object]:
    """少キャリア（2戦以下）専用モデル vs 全馬共通モデル。データが足りなければ作らない。"""
    fs = feature_set_of(names, "low-career")
    out: dict[str, object] = {"rule": f"出走{LOW_CAREER_STARTS}戦未満の行だけで学習し、同じ行で比べる", "years": {}}
    for year in VALIDATION_YEARS:
        fit_all = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame[frame["race_date"].str.startswith(str(year))].reset_index(drop=True)
        low_fit = fit_all[pd.to_numeric(fit_all["career_starts"], errors="coerce") < LOW_CAREER_STARTS].reset_index(drop=True)
        low_rows = rows[pd.to_numeric(rows["career_starts"], errors="coerce") < LOW_CAREER_STARTS].reset_index(drop=True)
        if len(low_fit) < 20000 or low_rows.empty:
            out["years"][str(year)] = {"note": f"データ不足（学習 {len(low_fit)}行）", "rows": int(len(low_rows))}
            continue
        shared_q = predict_q(fit_lgbm(fs, params, fit_all), fs, low_rows)
        special_q = predict_q(fit_lgbm(fs, params, low_fit), fs, low_rows)
        # 少キャリア馬だけを取り出すと「レース内合計1」にはならないので、勝率は素のままで比べる
        both = {}
        for name, q in (("shared", shared_q), ("low_career_only", special_q)):
            report = ex.prob_report(low_rows.assign(race_id=low_rows["race_id"]), np.clip(q, 1e-9, 1 - 1e-9))
            report.pop("calibration")
            both[name] = report
        out["years"][str(year)] = {"train_rows_low_career": int(len(low_fit)), "eval_rows": int(len(low_rows)), **both}
    return out


# ---- 本体 ------------------------------------------------------------------------------------------------------


def run(conn, *, params: dict[str, float], v5_meta: dict[str, object]) -> dict[str, object]:  # noqa: ANN001
    started = time.perf_counter()
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "baseline": "models/lgbm/baselines/v5-baseline.json",
        "baseline_candidate": v5_meta.get("candidate_dir"),
        "validation_years": VALIDATION_YEARS,
        "data_to": SELECTION_DATA_TO,
        "notes": ["2025・2026年は選択に使わない（この評価では読み込んでいない）",
                  "ラップ適性は RA のラップ取り込み後に追加する（この評価には入っていない）",
                  "本番は v5 のまま。v6 は候補として保存するだけ"],
    }
    log("材料（着差つき）と特徴量（v3 → v4 → v5 → v6）")
    source = load_feature_source_v6(conn, HISTORY_START, SELECTION_DATA_TO)
    features = build_features_v6(source)
    frame = prepare_model_dataset(source, features, "2018-01-01", SELECTION_DATA_TO).frame
    log(f"評価行 {len(frame):,}")

    v5_names = [s.name for s in FEATURE_SPECS_V5]
    groups = {g: [s.name for s in FEATURE_SPECS_V6 if s.group == g] for g in NEW_GROUPS_V6}
    # 中身が全部欠損のグループ（例: ラップ未取り込み）は評価しない
    coverage = {g: float(frame[names].notna().any(axis=1).mean()) for g, names in groups.items()}
    unavailable = [g for g, value in coverage.items() if value == 0.0]
    for group in unavailable:
        log(f"{group}: データが入っていないため評価しない（ラップは backfill-laps 後に評価する）")
        groups.pop(group)
    all_new = [n for names in groups.values() for n in names]

    log("A: v5 baseline（2022〜2024年）")
    arms: dict[str, dict[str, object]] = {"A_v5_baseline": walk_forward(frame, v5_names, params)}
    base = arms["A_v5_baseline"]
    for group, names in groups.items():
        log(f"+{group}")
        arms[f"+{group}"] = walk_forward(frame, v5_names + names, params)
    if "margin" in groups and "lap" in groups:  # 依頼の D: 着差＋ラップ
        log("+margin+lap")
        arms["D_margin_lap"] = walk_forward(frame, v5_names + groups["margin"] + groups["lap"], params)
    log("全部入り")
    arms["G_all"] = walk_forward(frame, v5_names + all_new, params)

    kept = [g for g in groups
            if arms[f"+{g}"]["mean_race_log_loss"] < base["mean_race_log_loss"]
            and arms[f"+{g}"]["mean_brier_score"] <= base["mean_brier_score"] + 1e-6]
    selected_names = v5_names + [n for g in kept for n in groups[g]]
    if kept and selected_names != v5_names + all_new:
        log(f"採用グループのみ: {kept}")
        arms["F_selected"] = walk_forward(frame, selected_names, params)
    candidates = {name: arms[name] for name in ("G_all", "F_selected") if name in arms}
    chosen = min(candidates, key=lambda k: candidates[k]["mean_race_log_loss"]) if candidates else "A_v5_baseline"
    chosen_names = {"G_all": v5_names + all_new, "F_selected": selected_names, "A_v5_baseline": v5_names}[chosen]
    report["ablation"] = {
        "rule": "単独追加は3年平均のレース LogLoss が v5 より小さく Brier が悪化しないこと。最終は採用グループ版と全部入りのうち平均が小さいほう",
        "arms": {name: {k: v for k, v in arm.items() if not k.startswith("_")} for name, arm in arms.items()},
        "kept_groups": kept, "chosen": chosen, "chosen_feature_count": len(chosen_names),
        "improved_vs_v5": bool(candidates and candidates[chosen]["mean_race_log_loss"] < base["mean_race_log_loss"]),
        "group_coverage": coverage, "groups_not_evaluated": unavailable,
    }
    log(f"選ばれた組み合わせ: {chosen}（{len(chosen_names)}特徴量）")

    log("キャリア帯ごとの当たり具合")
    report["career_bands"] = {"v5": career_band_analysis(frame, v5_names, params, "v5"),
                              "v6": career_band_analysis(frame, chosen_names, params, f"v6（{chosen}）")}
    log("少キャリア専用モデルの比較")
    report["low_career_model"] = low_career_model(frame, chosen_names, params)

    log("参考: AI1位の単勝回収率（選択には使わない）")
    reference: dict[str, object] = {}
    for label, names in (("v5", v5_names), ("v6", chosen_names)):
        rows_by_year = {}
        for year in VALIDATION_YEARS:
            rows, p = fit_predict(frame, names, params, year - 1, year)
            rows_by_year[str(year)] = _win_payout_roi(rows, p)
        reference[label] = rows_by_year
    report["reference_top1_recovery"] = reference

    log("最終モデル（2018〜2024年）を学習して候補として保存する準備")
    fs = feature_set_of(chosen_names, "jv-features-v6")
    final_model = fit_lgbm(fs, params, frame.reset_index(drop=True))
    q = predict_q(final_model, fs, frame.reset_index(drop=True))
    alpha = float(v5_meta.get("base_alpha") or 1.0)
    p = power_normalize(frame["race_id"], q, alpha)
    report["final_model"] = {"train_rows": int(len(frame)), "features": chosen_names, "alpha_from_v5_baseline": alpha,
                             "calibration": [row for row in calibration_table(frame["target"].to_numpy(), p) if row["count"]]}
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["_artifacts"] = {"base_model": final_model, "base_features": chosen_names, "base_alpha": alpha}
    return report
