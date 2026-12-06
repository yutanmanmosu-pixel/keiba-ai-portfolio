"""直前オッズモメンタム研究の実行係。既存データのみ（新規 JV-Link 取得なし）。strict nested walk-forward。

単勝v8本番・run-timepoints・管理UI・公開ページ・馬連forward・WIN5 には一切触れない。読むのは
`data/snapshots/market_edge_data.pkl` / `market_edge_predictions.pkl` だけ（どちらも既存の研究キャッシュ）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from keiba_ai.odds_momentum import (ALL_VARIANTS, EVAL_YEARS, FIRST_YEAR, FLOOR, REFERENCE_YEARS, assert_no_five_minute_leak,
                                    compute_derived_features, feature_columns)
from keiba_ai.production_calibration import power_normalize, race_negative_log_likelihood

SEEDS = (20260925, 20260926, 20260927)
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 500, "feature_fraction": 0.85,
         "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "num_threads": 4}
MAX_ROUNDS = 600


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


# ---------------------------------------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------------------------------------


def load_frame(data_path: str, pred_path: str) -> pd.DataFrame:  # noqa: ARG001  pred_path は使わない（下の注記）
    """market_edge_data.pkl だけで完結させる（target・base_p_v8 が2019年から入っており、market_edge_predictions.pkl
    は2021年からしか無いため使わない）。base_p_v8 を「v8 AI勝率」として使う（年ごとの正しい out-of-fold 予測。
    馬連v1/v2研究・当プロジェクトの他のresidualモデルと同じ入力で、既に監査済み）。"""
    frame = pd.read_pickle(data_path)
    frame["p_v8"] = frame["base_p_v8"]
    frame = compute_derived_features(frame)
    frame["year"] = frame["race_date"].str[:4].astype(int)
    frame["race_code"] = pd.factorize(frame["race_id"])[0]
    # 現在時点の市場勝率（1/オッズをレース内で正規化）。horizon ごとに参照時点が違うので両方作っておく
    for horizon, col in (("10", "odds_10min"), ("5", "odds_5min")):
        inv = 1.0 / frame[col]
        frame[f"market_prob_{horizon}"] = inv / inv.groupby(frame["race_id"]).transform("sum")
    return frame


# ---------------------------------------------------------------------------------------------------------
# 評価指標
# ---------------------------------------------------------------------------------------------------------


def race_log_loss(race: np.ndarray, p: np.ndarray, target: np.ndarray) -> np.ndarray:
    codes = pd.factorize(race)[0]
    mass = np.bincount(codes, weights=p * target, minlength=codes.max() + 1)
    return -np.log(np.clip(mass, FLOOR, 1.0))


def race_brier(race: np.ndarray, p: np.ndarray, target: np.ndarray) -> np.ndarray:
    codes = pd.factorize(race)[0]
    return np.bincount(codes, weights=(p - target) ** 2, minlength=codes.max() + 1)


def calibration_error(p: np.ndarray, target: np.ndarray, bins: int = 20) -> float:
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        total += len(chunk) * abs(p[chunk].mean() - target[chunk].mean())
    return float(total / len(p))


def bootstrap_ci(values: np.ndarray, draws: int = 2000, seed: int = 20260925) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975))}


def metrics_block(test: pd.DataFrame, p: np.ndarray, horizon: str) -> dict[str, object]:
    race, target = test["race_id"].to_numpy(), test["target"].to_numpy(dtype=float)
    market = test[f"market_prob_{horizon}"].to_numpy()
    v8 = test["p_v8"].to_numpy()
    ll, br = race_log_loss(race, p, target), race_brier(race, p, target)
    return {"races": int(test["race_id"].nunique()), "race_logloss": float(ll.mean()), "race_brier": float(br.mean()),
           "calibration_error": calibration_error(p, target), "auc": float(roc_auc_score(target, p)),
           "delta_vs_market": bootstrap_ci(ll - race_log_loss(race, market, target)),
           "delta_vs_v8": bootstrap_ci(ll - race_log_loss(race, v8, target)),
           "delta_brier_vs_v8": bootstrap_ci(br - race_brier(race, v8, target))}


# ---------------------------------------------------------------------------------------------------------
# strict nested walk-forward: 候補ひとつぶんの学習
# ---------------------------------------------------------------------------------------------------------


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, FLOOR, 1 - FLOOR) / np.clip(1 - p, FLOOR, 1 - FLOOR))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def fit_variant(frame: pd.DataFrame, year: int, horizon: str, variant: str, seeds: tuple[int, ...] = SEEDS,
                placebo: str | None = None) -> dict[str, object]:
    """1つの候補（horizon×variant）を、評価年 year について strict nested で学習する。

    どの variant も **v8のロジットを init_score にした残差ブースティング**（v8の情報量を落とさず、
    「市場・モメンタムから見て v8 をどちらへ直すべきか」だけを学習する。要件6のF方式を全candidateの標準にした）。

    placebo: None（通常） / "shuffle_race"（レース内でtarget shuffle） / "shuffle_year"（学習年のmomentum列を
    別の学習年へランダム対応、レース内のtargetはそのまま）。どちらも評価年自身は変更しない。
    """
    feats = feature_columns(horizon, variant)
    assert_no_five_minute_leak(horizon, feats)
    y_of = frame["year"].to_numpy()
    step1 = frame[(y_of >= FIRST_YEAR) & (y_of <= year - 2)].copy()
    tune = frame[y_of == year - 1].copy()
    final = frame[(y_of >= FIRST_YEAR) & (y_of <= year - 1)].copy()
    test = frame[y_of == year].copy()
    assert step1["year"].max() < tune["year"].min() <= tune["year"].max() < test["year"].min()
    assert final["year"].max() < test["year"].min()

    def target_of(part: pd.DataFrame) -> np.ndarray:
        y = part["target"].to_numpy().astype(float).copy()
        if placebo == "shuffle_race":
            rng = np.random.default_rng(7)
            for _, idx in part.groupby("race_id").indices.items():
                y[idx] = rng.permutation(y[idx])
        return y

    momentum_cols = [c for c in feats if c not in ("log_odds_10min", "rank_10min", "market_share_10min",
                                                    "log_odds_5min", "rank_5min", "market_share_5min")]

    def features_of(part: pd.DataFrame, seed_offset: int = 0) -> pd.DataFrame:
        x = part[feats].copy()
        if placebo == "shuffle_year" and momentum_cols:
            rng = np.random.default_rng(11 + seed_offset)
            donor_years = part["year"].to_numpy()
            pool = frame[(frame["year"] >= FIRST_YEAR) & (frame["year"] < year)]
            for col in momentum_cols:
                x[col] = pool[col].to_numpy()[rng.integers(0, len(pool), size=len(part))]
        return x

    step1_init = _logit(step1["p_v8"].to_numpy())
    tune_init = _logit(tune["p_v8"].to_numpy())
    final_init = _logit(final["p_v8"].to_numpy())
    test_init = _logit(test["p_v8"].to_numpy())

    d_step1 = lgb.Dataset(features_of(step1), target_of(step1), init_score=step1_init)
    d_tune = lgb.Dataset(features_of(tune), target_of(tune), init_score=tune_init)
    model1 = lgb.train({**PARAMS, "seed": seeds[0]}, d_step1, MAX_ROUNDS, valid_sets=[d_tune],
                       callbacks=[lgb.early_stopping(40, verbose=False)])
    rounds = max(int(model1.best_iteration), 1)
    tune_q = _sigmoid(model1.predict(features_of(tune), raw_score=True) + tune_init)
    from scipy.optimize import minimize_scalar

    fit_alpha = minimize_scalar(lambda a: race_negative_log_likelihood(tune["race_id"].to_numpy(), tune_q, tune["target"].to_numpy(), a),
                                bounds=(0.3, 3.0), method="bounded").x

    raws = np.zeros((len(seeds), len(test)))
    final_target = target_of(final)
    for i, seed in enumerate(seeds):
        model = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(features_of(final, i), final_target, init_score=final_init), rounds)
        raws[i] = _sigmoid(model.predict(features_of(test), raw_score=True) + test_init)
    p_final = power_normalize(test["race_id"].to_numpy(), raws.mean(axis=0), float(fit_alpha))
    gain = dict(sorted({f: float(v) for f, v in zip(feats, model.feature_importance("gain"))}.items(), key=lambda kv: -kv[1])[:10])
    return {"p": p_final, "p_std": raws.std(axis=0), "test": test, "rounds": rounds, "alpha": float(fit_alpha),
           "n_features": len(feats), "top_gain": gain}


# ---------------------------------------------------------------------------------------------------------
# 解釈可能な基礎分析（モデルを作る前の単純な条件付き集計）
# ---------------------------------------------------------------------------------------------------------

GROUP_EDGES = (0.0, 0.10, 0.30, 0.70, 0.90, 1.0)
GROUP_LABELS = ("上位10%強く売れた", "10〜30%", "中央40%", "30〜10%（売られた）", "下位10%売られた")


def momentum_group_table(part: pd.DataFrame, horizon: str) -> list[dict[str, object]]:
    """30→参照時点の log_ratio を5群に分け、各群の実勝率・現在市場勝率・v8勝率などを比べる（記述統計。モデル選択には使わない）。"""
    col = "log_ratio_30_to_10" if horizon == "10" else "log_ratio_30_to_5"
    momentum = part[col].to_numpy()
    order = np.argsort(momentum)  # 小さい（強く負＝オッズが下がった＝強く売れた）ほど先頭
    n = len(order)
    rows = []
    for lo, hi, label in zip(GROUP_EDGES[:-1], GROUP_EDGES[1:], GROUP_LABELS):
        idx = order[int(n * lo):int(n * hi)]
        if len(idx) == 0:
            continue
        sub = part.iloc[idx]
        market, v8, actual = sub[f"market_prob_{horizon}"].mean(), sub["p_v8"].mean(), sub["target"].mean()
        rows.append({"group": label, "n": int(len(idx)), "mean_momentum_log_ratio": float(momentum[idx].mean()),
                     "mean_current_market_prob": float(market), "mean_v8_prob": float(v8), "actual_win_rate": float(actual),
                     "actual_over_market": float(actual / market) if market > 0 else None,
                     "actual_over_v8": float(actual / v8) if v8 > 0 else None,
                     "calibration_gap_vs_market": float(actual - market), "calibration_gap_vs_v8": float(actual - v8)})
    return rows


def conditional_3way_table(part: pd.DataFrame, horizon: str, *, terciles: int = 3, momentum_bins: int = 5,
                           min_n: int = 150) -> list[dict[str, object]]:
    """market勝率tercile × v8勝率tercile × momentum quintile。セルが薄ければ報告だけしてn<min_nを明示する。"""
    col = "log_ratio_30_to_10" if horizon == "10" else "log_ratio_30_to_5"
    market_bin = pd.qcut(part[f"market_prob_{horizon}"], terciles, labels=False, duplicates="drop")
    v8_bin = pd.qcut(part["p_v8"], terciles, labels=False, duplicates="drop")
    mom_bin = pd.qcut(part[col], momentum_bins, labels=False, duplicates="drop")
    grouped = pd.DataFrame({"m": market_bin, "v": v8_bin, "g": mom_bin, "target": part["target"].to_numpy(),
                            "market": part[f"market_prob_{horizon}"].to_numpy(), "v8": part["p_v8"].to_numpy()})
    rows = []
    for (m, v, g), sub in grouped.groupby(["m", "v", "g"], observed=True):
        rows.append({"market_tercile": int(m), "v8_tercile": int(v), "momentum_bin": int(g), "n": int(len(sub)),
                     "low_n": bool(len(sub) < min_n), "actual_win_rate": float(sub["target"].mean()),
                     "mean_market_prob": float(sub["market"].mean()), "mean_v8_prob": float(sub["v8"].mean()),
                     "actual_over_market": float(sub["target"].mean() / sub["market"].mean()) if sub["market"].mean() > 0 else None})
    return sorted(rows, key=lambda r: (r["market_tercile"], r["v8_tercile"], r["momentum_bin"]))


def year_by_year_signal(frame: pd.DataFrame, horizon: str) -> dict[str, dict[str, object]]:
    """年別に、上位10%モメンタム群の actual/market 比を見る（記述のみ。モデル選択・特徴量選択には使わない）。"""
    col = "log_ratio_30_to_10" if horizon == "10" else "log_ratio_30_to_5"
    out = {}
    for year, part in frame.groupby("year"):
        threshold = part[col].quantile(0.10)
        top = part[part[col] <= threshold]
        market, actual = top[f"market_prob_{horizon}"].mean(), top["target"].mean()
        out[str(year)] = {"n": int(len(top)), "actual_win_rate": float(actual), "mean_market_prob": float(market),
                          "actual_over_market": float(actual / market) if market > 0 else None}
    return out


# ---------------------------------------------------------------------------------------------------------
# steam horse（閾値は 2019-2021 だけで決め、2022年以降には適用するだけ。評価年で閾値を決めない）
# ---------------------------------------------------------------------------------------------------------


def steam_horse_definitions(frame: pd.DataFrame, horizon: str) -> dict[str, float]:
    threshold_pool = frame[(frame["year"] >= 2019) & (frame["year"] <= 2021)]
    defs = {"30_to_ref_top10pct": float(threshold_pool[f"log_ratio_30_to_{horizon}"].quantile(0.10))}
    if horizon == "5":
        defs["10_to_5_top10pct"] = float(threshold_pool["log_ratio_10_to_5"].quantile(0.10))
    return defs


def steam_horse_table(frame: pd.DataFrame, horizon: str, defs: dict[str, float], years: tuple[int, ...]) -> dict[str, object]:
    part = frame[frame["year"].isin(years)]
    ref_col = f"log_ratio_30_to_{horizon}"
    rel_rank_col = f"momentum_rank_in_race_{horizon}"
    masks = {"30→参照時点 上位10%": part[ref_col] <= defs["30_to_ref_top10pct"],
            "レース内で最も強く売れた（相対1位）": part[rel_rank_col] == 1}
    if horizon == "5":
        masks["10→5 上位10%"] = part["log_ratio_10_to_5"] <= defs["10_to_5_top10pct"]
    out = {}
    for label, mask in masks.items():
        sub = part[mask]
        if sub.empty:
            continue
        market, v8, actual = sub[f"market_prob_{horizon}"].mean(), sub["p_v8"].mean(), sub["target"].mean()
        out[label] = {"starters": int(len(sub)), "wins": int(sub["target"].sum()), "actual_win_rate": float(actual),
                     "mean_market_prob": float(market), "mean_v8_prob": float(v8),
                     "actual_over_market": float(actual / market) if market > 0 else None,
                     "actual_over_v8": float(actual / v8) if v8 > 0 else None}
    return out


# ---------------------------------------------------------------------------------------------------------
# 勝率改善 vs 最終オッズ予測改善（要件8）: モメンタムは最終オッズを読んでいるだけではないか
# ---------------------------------------------------------------------------------------------------------


def fit_final_odds_ratio(frame: pd.DataFrame, year: int, horizon: str, use_momentum: bool) -> dict[str, object]:
    """log(確定オッズ / 参照時点オッズ) を予測する回帰。モメンタムを入れる場合と入れない場合を比べる。"""
    ref_odds_col = f"odds_{horizon}min"
    base_feats = [f"log_odds_{horizon}min", f"rank_{horizon}min", f"market_share_{horizon}min"]
    mom_feats = feature_columns(horizon, "e_all")
    feats = base_feats + ([c for c in mom_feats if c not in base_feats] if use_momentum else [])
    y_of = frame["year"].to_numpy()
    final_odds = pd.to_numeric(frame["final_odds"], errors="coerce")
    target_all = np.log(final_odds / frame[ref_odds_col])
    usable_mask = target_all.notna() & np.isfinite(target_all)
    usable = frame[usable_mask].copy()
    target = target_all[usable_mask]
    y_u = y_of[usable_mask.to_numpy()]
    step1 = usable[(y_u >= FIRST_YEAR) & (y_u <= year - 2)]
    tune = usable[y_u == year - 1]
    final = usable[(y_u >= FIRST_YEAR) & (y_u <= year - 1)]
    test = usable[y_u == year]
    reg_params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 500,
                 "lambda_l2": 10.0, "verbose": -1, "num_threads": 4, "seed": 20260928}
    model1 = lgb.train(reg_params, lgb.Dataset(step1[feats], target.loc[step1.index]), MAX_ROUNDS,
                       valid_sets=[lgb.Dataset(tune[feats], target.loc[tune.index])], callbacks=[lgb.early_stopping(40, verbose=False)])
    rounds = max(int(model1.best_iteration), 1)
    model = lgb.train(reg_params, lgb.Dataset(final[feats], target.loc[final.index]), rounds)
    pred = model.predict(test[feats])
    actual = target.loc[test.index].to_numpy()
    return {"mae_log": float(np.abs(pred - actual).mean()), "rmse_log": float(np.sqrt(((pred - actual) ** 2).mean())),
           "rounds": rounds, "n": int(len(test)), "n_features": len(feats)}


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def run_horizon(frame: pd.DataFrame, horizon: str, out_path: str) -> dict[str, object]:
    log(f"===== horizon={horizon}分前candidate =====")
    result: dict[str, object] = {"horizon": horizon, "years": {}}
    pooled_eval = frame[frame["year"].isin(EVAL_YEARS)]
    result["momentum_group_table_pooled_2022_2024"] = momentum_group_table(pooled_eval, horizon)
    result["momentum_group_table_reference_2025_2026"] = momentum_group_table(frame[frame["year"].isin(REFERENCE_YEARS)], horizon)
    log("条件付き3元表（market tercile × v8 tercile × momentum quintile）を作ります…")
    result["conditional_3way_pooled_2022_2024"] = conditional_3way_table(pooled_eval, horizon)
    result["year_by_year_top_decile_signal"] = year_by_year_signal(frame, horizon)
    defs = steam_horse_definitions(frame, horizon)
    result["steam_horse_definitions_from_2019_2021"] = defs
    result["steam_horse_table_2022_2024"] = steam_horse_table(frame, horizon, defs, EVAL_YEARS)
    result["steam_horse_table_2025_2026_reference"] = steam_horse_table(frame, horizon, defs, REFERENCE_YEARS)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    for year in (*EVAL_YEARS, *REFERENCE_YEARS):
        log(f"--- {horizon}分前 {year}年 ---")
        entry: dict[str, object] = {}
        arms: dict[str, np.ndarray] = {}
        test_ref = None
        for variant in ALL_VARIANTS:
            fitted = fit_variant(frame, year, horizon, variant)
            arms[variant] = fitted["p"]
            test_ref = fitted["test"]
            entry[variant] = {"rounds": fitted["rounds"], "alpha": fitted["alpha"], "n_features": fitted["n_features"],
                              "top_gain": fitted["top_gain"], **metrics_block(fitted["test"], fitted["p"], horizon)}
            log(f"  {variant:18s} raceLL {entry[variant]['race_logloss']:.4f}  Δv8 {entry[variant]['delta_vs_v8']['mean']:+.4f}"
                f"  [{entry[variant]['delta_vs_v8']['lo']:+.4f},{entry[variant]['delta_vs_v8']['hi']:+.4f}]  rounds={fitted['rounds']}")
        entry["a_v8_baseline"] = metrics_block(test_ref, test_ref["p_v8"].to_numpy(), horizon)
        entry["final_odds_ratio_without_momentum"] = fit_final_odds_ratio(frame, year, horizon, use_momentum=False)
        entry["final_odds_ratio_with_momentum"] = fit_final_odds_ratio(frame, year, horizon, use_momentum=True)
        result["years"][str(year)] = entry
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("placebo・positive control（2023年）…")
    placebo_shuffle = fit_variant(frame, 2023, horizon, "e_all", seeds=SEEDS[:2], placebo="shuffle_race")
    placebo_yearshuffle = fit_variant(frame, 2023, horizon, "e_all", seeds=SEEDS[:2], placebo="shuffle_year")
    actual_2023 = fit_variant(frame, 2023, horizon, "e_all", seeds=SEEDS[:2])
    market_2023 = actual_2023["test"][f"market_prob_{horizon}"].to_numpy()

    def delta_vs_market(fitted: dict) -> float:
        race, target = fitted["test"]["race_id"].to_numpy(), fitted["test"]["target"].to_numpy(dtype=float)
        return float((race_log_loss(race, fitted["p"], target) - race_log_loss(race, market_2023, target)).mean())

    positive = fit_positive_control(frame, 2023, horizon, seeds=SEEDS[:2])
    result["placebo_and_positive_control_2023"] = {
        "actual_e_all_delta_vs_market": delta_vs_market(actual_2023),
        "placebo_shuffle_race_label_delta_vs_market": delta_vs_market(placebo_shuffle),
        "placebo_shuffle_year_momentum_delta_vs_market": delta_vs_market(placebo_yearshuffle),
        "positive_control_uses_final_odds_delta_vs_market": delta_vs_market(positive),
        "reading": "偽薬(ラベルshuffle・年shuffle)はactualより悪化(Δが実際より大きい)、陽性対照(確定オッズを特徴量に混入)は"
                  "actualよりはるかに良く(Δが大きく負)なるはず。actualはこの2つの間に収まるはず。"}
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"{horizon}分前candidate 完了")
    return result


def fit_positive_control(frame: pd.DataFrame, year: int, horizon: str, seeds: tuple[int, ...]) -> dict[str, object]:
    """研究用テストだけに使う。確定オッズ（未来情報）を特徴量に混ぜて、異常に強い改善が出ることを確認する。本番candidateには絶対に使わない。"""
    leaked = frame.copy()
    leaked["LEAK_final_log_odds"] = np.log(pd.to_numeric(leaked["final_odds"], errors="coerce"))
    feats = feature_columns(horizon, "e_all") + ["LEAK_final_log_odds"]
    y_of = leaked["year"].to_numpy()
    step1 = leaked[(y_of >= FIRST_YEAR) & (y_of <= year - 2)]
    tune = leaked[y_of == year - 1]
    final = leaked[(y_of >= FIRST_YEAR) & (y_of <= year - 1)]
    test = leaked[y_of == year]
    m1 = lgb.train({**PARAMS, "seed": seeds[0]}, lgb.Dataset(step1[feats], step1["target"]), MAX_ROUNDS,
                   valid_sets=[lgb.Dataset(tune[feats], tune["target"])], callbacks=[lgb.early_stopping(40, verbose=False)])
    rounds = max(int(m1.best_iteration), 1)
    raws = np.zeros((len(seeds), len(test)))
    for i, seed in enumerate(seeds):
        model = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(final[feats], final["target"]), rounds)
        raws[i] = model.predict(test[feats])
    p = power_normalize(test["race_id"].to_numpy(), raws.mean(axis=0), 1.0)
    return {"p": p, "test": test}


def run_all(data_path: str, pred_path: str, out_dir: str) -> None:
    started = time.perf_counter()
    log("材料を読みます（既存の market_edge_data / market_edge_predictions。JV-Linkは使いません）…")
    frame = load_frame(data_path, pred_path)
    log(f"行数 {len(frame):,} / レース {frame['race_id'].nunique():,} / 年 {sorted(frame['year'].unique())}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for horizon in ("10", "5"):
        run_horizon(frame, horizon, str(Path(out_dir) / f"odds_momentum_{horizon}min.json"))
    log(f"全体完了 {(time.perf_counter() - started) / 60:.1f}分")


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="直前オッズモメンタム研究（既存データのみ・strict nested walk-forward）")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    p.add_argument("--predictions", default="data/snapshots/market_edge_predictions.pkl")
    p.add_argument("--out-dir", default="models/lgbm/evaluations")
    args = p.parse_args(argv)
    run_all(args.data, args.predictions, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
