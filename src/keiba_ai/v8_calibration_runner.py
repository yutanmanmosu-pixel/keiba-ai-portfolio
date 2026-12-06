"""v8（v7 ＋ 血統 ＋ 調教）の確率校正の比較（calibrate-v8）。**本番は v7 のまま。v8 は候補。**

やること:
1. v8 の基本モデルを walk-forward で学習し、検証年の勝率を出す。
2. 校正のパラメータは「検証年より前」だけで決める（入れ子の walk-forward）。
3. 無調整・温度スケーリング（softmax / 合計で割る）・Platt・isotonic・beta を同じ土俵で比べる。
4. Race LogLoss・LogLoss・Brier・AUC・calibration error・確率帯ごとの実勝率を出す。
5. 2025・2026年は参考としてのみ計算する（方式の選択には使わない）。

入れ子の walk-forward（未来情報を入れないための組み方）:

    検証年 Y の予測  : 2018〜Y-1 で学習したモデル M(Y) を Y に当てる
    校正の当てはめ   : 2018〜Y-2 で学習したモデル M(Y-1) を Y-1 に当てた予測（out-of-sample）

    例）Y=2024 → 予測は M(2024)（2018〜2023学習）、校正は M(2023)（2018〜2022学習）の2023年予測で決める

こうすると、校正パラメータも検証年のデータを一切見ない。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import calibration as cal
from keiba_ai import v4_experiment as ex
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q
from keiba_ai.v8_pedigree_runner import feature_set_of

VALIDATION_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
TRAIN_FROM = "2018-01-01"
# 校正の当てはめに使う年（検証年の1年前）。ここも検証年より前なので未来情報にはならない
CALIBRATION_YEAR_OFFSET = 1


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _rows_of_year(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    return frame[frame["race_date"].str.startswith(str(year))].reset_index(drop=True)


def _train_before(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    return frame[(frame["race_date"] >= TRAIN_FROM) & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)


def base_predictions(frame: pd.DataFrame, names: list[str], params: dict[str, float],
                     year: int) -> tuple[pd.DataFrame, np.ndarray]:
    """その年を学習に含まないモデルで、その年の生の勝率（正規化前）を出す。"""
    fs = feature_set_of(names, "tmp")
    fit = _train_before(frame, year)
    rows = _rows_of_year(frame, year)
    if fit.empty or rows.empty:
        return rows, np.empty(0)
    return rows, predict_q(fit_lgbm(fs, params, fit), fs, rows)


def metrics_of(rows: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    """指標ひとそろい。確率帯の表（信頼性曲線）も付ける。"""
    report = ex.prob_report(rows, p)
    report.pop("calibration", None)
    target = rows["target"].to_numpy()
    report["bands"] = cal.band_table(target, p)
    report["band_calibration_error"] = cal.expected_calibration_error(target, p)
    report["mean_predicted"] = float(np.mean(p))
    report["max_predicted"] = float(np.max(p)) if len(p) else None
    return report


def run_arm(frame: pd.DataFrame, names: list[str], params: dict[str, float], label: str) -> dict[str, object]:
    """1つの特徴量構成について、校正方式ごとの年別の結果を出す。"""
    years: dict[str, object] = {}
    calibrators_by_year: dict[str, dict[str, object]] = {}
    for year in (*VALIDATION_YEARS, *REFERENCE_YEARS):
        rows, q = base_predictions(frame, names, params, year)
        if not len(q):
            continue
        log(f"[{label}] {year}年: 予測 {len(rows):,}行 / {rows['race_id'].nunique():,}レース")

        # 校正は「1年前のモデルの、1年前に対する予測」で当てはめる（検証年を一切見ない）
        calibration_year = year - CALIBRATION_YEAR_OFFSET
        fit_rows, fit_q = base_predictions(frame, names, params, calibration_year)
        if not len(fit_q):
            continue
        calibrators = cal.fit_all(fit_rows["race_id"].to_numpy(), fit_rows["target"].to_numpy(), fit_q)
        calibrators_by_year[str(year)] = {name: c.describe() for name, c in calibrators.items()}
        log(f"  校正の当てはめ: {calibration_year}年 {len(fit_rows):,}行 → " +
            " / ".join(f"{n}={c.params}" for n, c in calibrators.items() if c.params))

        race_id = rows["race_id"].to_numpy()
        per_method = {name: metrics_of(rows, c.apply(race_id, q)) for name, c in calibrators.items()}
        years[str(year)] = {"races": int(rows["race_id"].nunique()), "rows": int(len(rows)),
                            "calibration_fit_year": calibration_year, "methods": per_method}
    return {"label": label, "feature_count": len(names), "by_year": years, "calibrators": calibrators_by_year,
            "validation_mean": _mean_over(years, VALIDATION_YEARS),
            "reference_mean": _mean_over(years, REFERENCE_YEARS),
            "chosen": choose_method(years)}


def run(frame: pd.DataFrame, *, arms: dict[str, list[str]], params: dict[str, float]) -> dict[str, object]:
    """複数の特徴量構成（v7 / v8）を、同じ校正方式の並びで比べる。

    v7 も v8 と同じ校正をかけて比べないと公平にならない（本番 v7 はもともとべき乗正規化を通している）。
    """
    started = time.perf_counter()
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "validation_years": VALIDATION_YEARS, "reference_years": REFERENCE_YEARS,
        "rows": int(len(frame)), "methods": list(cal.METHOD_ORDER),
        "rule": ("校正パラメータは検証年より前だけで決める（入れ子の walk-forward）。"
                 "どの方式もレース内の勝率合計を1にする。採否は 2022〜2024年だけで決め、2025・2026年は参考"),
        "notes": ["本番は v7 のまま。v8 は候補", "回収率は採否の理由にしない（確率の質で決める）",
                  "v7 も v8 と同じ校正をかけて比べる（本番 v7 はもともとべき乗正規化を通している）"],
    }
    report["arms"] = {name: run_arm(frame, names, params, name) for name, names in arms.items()}
    report["seconds"] = round(time.perf_counter() - started, 1)
    return report


def _mean_over(years: dict[str, object], wanted: tuple[int, ...]) -> dict[str, object]:
    """指定した年の平均（方式ごと）。"""
    keys = [str(y) for y in wanted if str(y) in years]
    if not keys:
        return {}
    methods = list(years[keys[0]]["methods"])  # type: ignore[index]
    out: dict[str, object] = {}
    for name in methods:
        values = [years[k]["methods"][name] for k in keys]  # type: ignore[index]
        out[name] = {
            "years": keys,
            "race_log_loss": float(np.mean([v["race_log_loss"] for v in values])),
            "log_loss": float(np.mean([v["log_loss"] for v in values])),
            "brier_score": float(np.mean([v["brier_score"] for v in values])),
            "roc_auc": float(np.mean([v["roc_auc"] for v in values])),
            "calibration_error": float(np.mean([v["calibration_error"] for v in values])),
            "band_calibration_error": float(np.mean([v["band_calibration_error"] for v in values])),
        }
    return out


def choose_method(years: dict[str, object]) -> dict[str, object]:
    """採用する校正方式を、2022〜2024年だけで決める（あらかじめ決めた規則）。

    規則:
    1. 無調整より calibration error が良い方式だけを候補にする
    2. そのうち Race LogLoss が無調整より悪くならない方式だけを残す
    3. 残った中から、3年平均の calibration error がいちばん小さい方式を採る
    4. 同じくらい（差が1e-4未満）なら、壊れにくい順（本番と同じべき乗 → 温度 → Platt → beta → isotonic）で先を採る
    """
    keys = [str(y) for y in VALIDATION_YEARS if str(y) in years]
    if not keys:
        return {"method": "none", "reason": "検証年の結果がありません"}
    mean = _mean_over(years, VALIDATION_YEARS)
    base = mean["none"]
    preference = ["power", "temperature_softmax", "temperature_share", "platt", "beta", "isotonic"]
    candidates = []
    for name in preference:
        if name not in mean:
            continue
        value = mean[name]
        better_calibration = value["calibration_error"] < base["calibration_error"]  # type: ignore[index]
        not_worse_loss = value["race_log_loss"] <= base["race_log_loss"] + 1e-6  # type: ignore[index]
        if better_calibration and not_worse_loss:
            candidates.append((name, value))
    if not candidates:
        return {"method": "none", "reason": "無調整より校正が良くならなかった", "mean": mean}
    best = min(c[1]["calibration_error"] for c in candidates)  # type: ignore[index]
    name = next(n for n, v in candidates if v["calibration_error"] <= best + 1e-4)  # type: ignore[index]
    return {"method": name, "reason": "無調整より calibration が良く、Race LogLoss も悪化しない中で最良",
            "candidates": [n for n, _ in candidates], "mean": mean}
