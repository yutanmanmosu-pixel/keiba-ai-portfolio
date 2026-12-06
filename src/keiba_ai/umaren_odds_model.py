"""馬連の「5分前 → 確定オッズ」予測と EV_projected の研究。**研究のみ。購入ルールも本番も変えない。**

EV_projected = pair_probability × predicted_final_umaren_odds

なぜ必要か: EV_current（5分前オッズ基準）は、実現より 5〜13% 高く出る。当たった組の確定オッズは5分前より短くなる
（当たる組に後から資金が集まる）ため。ここを補正できるかを、strict nested walk-forward で確かめる。

比較する予測（すべて 5分前までの情報だけを入力にする。確定オッズは目的変数と評価にだけ使う）:
  M0  補正なし（確定 = 5分前）         … EV_current
  M1  5分前オッズの帯ごとの平均比率     … 2019〜Y-1年の平均だけ
  M2  LightGBM（全組で 確定/5分前 を予測） … predicted_final_umaren_odds（ユーザー定義の EV_projected）
  M3  LightGBM（当たった組だけで学習）    … E[確定/5分前 | 当たり, X]。払戻の期待値に必要なのは「当たったときの確定オッズ」
                                            なので、本来の意味に近い（学習は当たりの行だけ＝年約3,000行）

strict nested walk-forward（評価年 Y）:
  step1: 学習 = 2019〜Y-2 / tune = Y-1 → 木の本数（early stopping）と、平均に戻す係数（smearing）を決める
  step2: 学習 = 2019〜Y-1（固定の本数）→ Y を予測。Y のデータは何にも使わない。2025・2026 は reference only。

最上位 edge 帯の過信: 単勝側の確率を市場へ寄せる温度 λ（p' ∝ q^(1-λ) p^λ）を、tune 年（Y-1）の Race LogLoss だけで決める。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from keiba_ai.umaren_runner import (EDGE_BINS, EDGE_LABELS, EVAL_YEARS, FIRST_YEAR, FLOOR, PAIR_CORE, REFERENCE_YEARS, bet_summary,
                                    compare_to_market, fit_gamma, log, plackett_luce_pair, probability_metrics, race_log_loss, strategies)

ODDS_BANDS = [0, 5, 10, 20, 50, 100, 300, np.inf]
EV_BINS = [-np.inf, 0.5, 0.8, 1.0, 1.2, 1.5, np.inf]
EV_LABELS = ["<0.5", "0.5-0.8", "0.8-1.0", "1.0-1.2", "1.2-1.5", ">=1.5"]
DRIFT_FEATURES = PAIR_CORE
# ライブ（発走5分前の記録）で作れる特徴量だけ。基本勝率（base_p_v8）は使わない。定義は umaren_forward.live_drift_features と同じ
LIVE_DRIFT_FEATURES = ["log_um", "um_shift_30", "um_shift_20", "um_shift_10", "log_odds5", "pop5", "um_rank_in_race", "lm_min", "lm_max",
                       "pmkt_sum", "n_horses"]
REG_PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 300, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "num_threads": 4}
HIT_PARAMS = {**REG_PARAMS, "num_leaves": 4, "min_child_samples": 100, "learning_rate": 0.03}
SEEDS = (20260927, 20260928)
MAX_ROUNDS = 600


def _fit_reg(x, y, params, *, valid=None, rounds=None, seed=0):
    p = {**params, "seed": seed}
    if valid is not None:
        model = lgb.train(p, lgb.Dataset(x, y), MAX_ROUNDS, valid_sets=[lgb.Dataset(*valid)], callbacks=[lgb.early_stopping(50, verbose=False)])
        return model, max(int(model.best_iteration), 1)
    return lgb.train(p, lgb.Dataset(x, y), rounds), rounds


def band_table(odds5: pd.Series, ratio: pd.Series) -> dict[str, float]:
    band = pd.cut(odds5, ODDS_BANDS)
    return {str(k): float(v) for k, v in ratio.groupby(band, observed=True).mean().items()}


def apply_band(odds5: pd.Series, table: dict[str, float]) -> np.ndarray:
    band = pd.cut(odds5, ODDS_BANDS).astype(str)
    return band.map(table).fillna(1.0).to_numpy(dtype=float)


def predict_ratios(pairs: pd.DataFrame, year: int, seeds=SEEDS, features: list[str] | None = None) -> dict[str, object]:
    """評価年 year の各組について、確定/5分前 の予測比率（M1〜M3）を strict nested で作る。"""
    feats = features or DRIFT_FEATURES
    y_of = pairs["year"].to_numpy()
    step1 = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 2)]
    tune = pairs[y_of == year - 1]
    final = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 1)]
    test = pairs[y_of == year]
    assert step1["year"].max() < tune["year"].min() and final["year"].max() < test["year"].min()
    target = lambda f: np.log(f["odds_final"].to_numpy() / f["odds5"].to_numpy())  # noqa: E731
    out: dict[str, np.ndarray] = {"M0": np.ones(len(test))}
    info: dict[str, object] = {}

    ratio_final = final["odds_final"] / final["odds5"]
    out["M1"] = apply_band(test["odds5"], band_table(final["odds5"], ratio_final))

    # M2: 全組
    m, rounds = _fit_reg(step1[feats], target(step1), REG_PARAMS, valid=(tune[feats], target(tune)), seed=SEEDS[0])
    resid = target(tune) - m.predict(tune[feats])
    smear = float(np.mean(np.exp(resid)))                       # exp(log 予測) の平均を、比率の平均に戻す係数（tune 年で決める）
    pred = np.mean([np.exp(_fit_reg(final[feats], target(final), REG_PARAMS, rounds=rounds, seed=s)[0].predict(test[feats]))
                    for s in seeds], axis=0)
    out["M2"] = pred * smear
    info["M2_rounds"], info["M2_smear"] = rounds, smear

    # M3: 当たった組だけ
    s1h, th, fh = step1[step1["hit"] == 1], tune[tune["hit"] == 1], final[final["hit"] == 1]
    m3, rounds3 = _fit_reg(s1h[feats], target(s1h), HIT_PARAMS, valid=(th[feats], target(th)), seed=SEEDS[0])
    smear3 = float(np.mean(np.exp(target(th) - m3.predict(th[feats]))))
    pred3 = np.mean([np.exp(_fit_reg(fh[feats], target(fh), HIT_PARAMS, rounds=rounds3, seed=s)[0].predict(test[feats]))
                     for s in seeds], axis=0)
    out["M3"] = pred3 * smear3
    info["M3_rounds"], info["M3_smear"], info["M3_train_hits"] = rounds3, smear3, int(len(fh))
    return {"ratios": out, "info": info, "test": test, "tune": tune}


def odds_accuracy(test: pd.DataFrame, ratios: dict[str, np.ndarray]) -> dict[str, object]:
    """予測オッズの精度。全組と、当たった組（払戻に効くのはこちら）で比べる。"""
    actual = np.log(test["odds_final"].to_numpy() / test["odds5"].to_numpy())
    hit = test["hit"].to_numpy() == 1
    out: dict[str, object] = {}
    for name, ratio in ratios.items():
        pred = np.log(ratio)
        err = pred - actual
        out[name] = {"all_mae_log": float(np.abs(err).mean()), "all_rmse_log": float(np.sqrt((err ** 2).mean())),
                     "all_mean_ratio_pred": float(ratio.mean()), "all_mean_ratio_actual": float(np.exp(actual).mean()),
                     "hit_mean_ratio_pred": float(ratio[hit].mean()), "hit_mean_ratio_actual": float(np.exp(actual[hit]).mean()),
                     "hit_mae_log": float(np.abs(err[hit]).mean()), "hit_rmse_log": float(np.sqrt((err[hit] ** 2).mean()))}
    return out


def ev_calibration(test: pd.DataFrame, ev: np.ndarray) -> list[dict[str, object]]:
    """EV の帯ごとに、EV の平均と、実現した払戻倍率（当たり × 確定オッズ）の平均を比べる。1に近いほど EV が正直。"""
    realized = test["hit"].to_numpy() * test["odds_final"].fillna(0).to_numpy()
    frame = pd.DataFrame({"bin": pd.cut(ev, EV_BINS, labels=EV_LABELS), "ev": ev, "realized": realized})
    rows = []
    for label in EV_LABELS:
        part = frame[frame["bin"] == label]
        if len(part) >= 50:
            rows.append({"bin": label, "n": int(len(part)), "ev_mean": float(part["ev"].mean()), "realized_mean": float(part["realized"].mean()),
                         "realized_over_ev": float(part["realized"].mean() / part["ev"].mean())})
    return rows


def ev_bias(test: pd.DataFrame, ev: np.ndarray, threshold: float = 1.0) -> dict[str, float]:
    """EV >= threshold の組の、EV の平均と実現の平均（ROI 参考値ではなく EV の正直さ）。"""
    mask = ev >= threshold
    realized = test["hit"].to_numpy() * test["odds_final"].fillna(0).to_numpy()
    return {"n": int(mask.sum()), "ev_mean": float(ev[mask].mean()) if mask.any() else float("nan"),
            "realized_mean": float(realized[mask].mean()) if mask.any() else float("nan")}


# ---- 過信の校正 ------------------------------------------------------------------------------------------


def shrink_toward_market(p: np.ndarray, q: np.ndarray, race: np.ndarray, lam: float) -> np.ndarray:
    """p' ∝ q^(1-λ) p^λ（レース内で合計1）。λ=1 で無補正、λ=0 で市場。"""
    z = (1 - lam) * np.log(np.clip(q, FLOOR, 1)) + lam * np.log(np.clip(p, FLOOR, 1))
    top = pd.Series(z).groupby(race).transform("max").to_numpy()
    w = np.exp(z - top)
    return w / pd.Series(w).groupby(race).transform("sum").to_numpy()


def fit_lambda(tune: pd.DataFrame, p: np.ndarray) -> float:
    race, hit = tune["race_id"].to_numpy(), tune["hit"].to_numpy(dtype=float)
    grid = np.round(np.arange(0.3, 1.001, 0.05), 2)
    scores = [race_log_loss(race, shrink_toward_market(p, tune["q_um"].to_numpy(), race, lam), hit).mean() for lam in grid]
    return float(grid[int(np.argmin(scores))])


def pl_v8adj(frame: pd.DataFrame, gamma: float) -> np.ndarray:
    return plackett_luce_pair(frame["adj_v8_a"].to_numpy(), frame["adj_v8_b"].to_numpy(), frame["race_code"].to_numpy(), gamma)


def calibration_by_edge(test: pd.DataFrame, p: np.ndarray) -> list[dict[str, object]]:
    edge = np.log(np.clip(p, FLOOR, 1) / test["q_um"].to_numpy())
    frame = pd.DataFrame({"bin": pd.cut(edge, EDGE_BINS, labels=EDGE_LABELS), "p": p, "q": test["q_um"].to_numpy(), "hit": test["hit"].to_numpy()})
    rows = []
    for label in EDGE_LABELS:
        part = frame[frame["bin"] == label]
        if len(part) >= 50:
            rows.append({"bin": label, "n": int(len(part)), "ai_mean_p": float(part["p"].mean()), "market_mean_p": float(part["q"].mean()),
                         "realized_rate": float(part["hit"].mean()), "realized_over_ai": float(part["hit"].mean() / part["p"].mean()),
                         "realized_over_market": float(part["hit"].mean() / part["q"].mean())})
    return rows


# ---- 前向き記録用の最終モデル（M3・ライブ特徴量） ------------------------------------------------------------------


def train_live_m3(pairs_cache: str, out_dir: str, *, tune_year: int = 2025) -> dict[str, object]:
    """前向き記録（B: λ補正＋M3）に使う最終モデルを作る。研究と同じ手順で、学習は当たり組だけ。

    step1: 学習 2019〜tune_year-1 / tune = tune_year → 木の本数・smearing・γ・λ を決める（tune 年より後は使わない）
    step2: 2019〜tune_year の当たり組で、決めた本数のまま学習し直す（seed 2本）。
    """
    import hashlib

    pairs, _ = pd.read_pickle(pairs_cache)
    pairs = pairs[pairs["odds_final"].notna() & (pairs["year"] <= tune_year)].reset_index(drop=True)
    feats = LIVE_DRIFT_FEATURES
    target = lambda f: np.log(f["odds_final"].to_numpy() / f["odds5"].to_numpy())  # noqa: E731
    hits = pairs[pairs["hit"] == 1]
    s1, tune, full = hits[hits["year"] <= tune_year - 1], hits[hits["year"] == tune_year], hits
    m, rounds = _fit_reg(s1[feats], target(s1), HIT_PARAMS, valid=(tune[feats], target(tune)), seed=SEEDS[0])
    smear = float(np.mean(np.exp(target(tune) - m.predict(tune[feats]))))
    tune_all = pairs[pairs["year"] == tune_year]
    gamma = fit_gamma(tune_all, "adj_v8_a", "adj_v8_b")
    lam = fit_lambda(tune_all, pl_v8adj(tune_all, gamma))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for i, seed in enumerate(SEEDS):
        model, _ = _fit_reg(full[feats], target(full), HIT_PARAMS, rounds=rounds, seed=seed)
        name = f"model_seed{i}.txt"
        model.save_model(str(out / name))
        files[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    config = {"odds_model_version": "umaren-drift-m3-v1", "features": feats, "rounds": rounds, "smear": smear, "gamma": gamma,
              "shrink_lambda": lam, "trained_through_year": tune_year, "train_hit_rows": int(len(full)), "files_sha256": files,
              "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "note": "当たり組だけで学習（E[確定/5分前 | 当たり]）。ライブで作れる特徴量のみ。2026年以降のデータは使っていない"}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    return config


# ---- 実行 ------------------------------------------------------------------------------------------------


def run(pairs_cache: str, out_path: str) -> dict[str, object]:
    started = time.perf_counter()
    pairs, reasons = pd.read_pickle(pairs_cache)
    pairs = pairs[pairs["odds_final"].notna()].reset_index(drop=True)
    log(f"組合せ {len(pairs):,}行 / {pairs['race_id'].nunique():,}レース")
    result: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "years": {}}
    for year in (*EVAL_YEARS, *REFERENCE_YEARS):
        log(f"=== {year} ===")
        fit = predict_ratios(pairs, year)
        test, tune, ratios = fit["test"], fit["tune"], fit["ratios"]
        gamma = fit_gamma(tune, "adj_v8_a", "adj_v8_b")               # 単勝側の PL の γ は tune 年で決める（記録側の PL_GAMMA と同じ手順）
        p_a = pl_v8adj(test, gamma)
        lam = fit_lambda(tune, pl_v8adj(tune, gamma))                   # 過信の補正 λ も tune 年だけで決める
        p_s = shrink_toward_market(p_a, test["q_um"].to_numpy(), test["race_id"].to_numpy(), lam)
        odds5 = test["odds5"].to_numpy()
        market = test["q_um"].to_numpy()
        races_n = int(test["race_id"].nunique())
        probs = {"A": p_a, "A_shrink": p_s}
        entry: dict[str, object] = {"info": {**fit["info"], "gamma": gamma, "lambda": lam}, "odds_accuracy": odds_accuracy(test, ratios),
                                    "probability": {n: {**probability_metrics(test, p), "vs_market": compare_to_market(test, p, market)} for n, p in probs.items()},
                                    "calibration_by_edge": {n: calibration_by_edge(test, p) for n, p in probs.items()},
                                    "ev_calibration": {}, "ev_ge_1": {}, "strategies": {}}
        for pname, p in probs.items():
            for mname in ("M0", "M1", "M2", "M3"):
                key = f"{pname}|{mname}"
                ev = p * odds5 * ratios[mname]
                entry["ev_calibration"][key] = ev_calibration(test, ev)
                entry["ev_ge_1"][key] = ev_bias(test, ev, 1.0)
                if mname in ("M0", "M2", "M3"):
                    entry["strategies"][key] = strategies(test, p, None, races_n, ev_values=ev)
        result["years"][str(year)] = entry
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        acc = entry["odds_accuracy"]
        log(f"{year}: 当たり組の確定/5分前 実績 {acc['M0']['hit_mean_ratio_actual']:.3f} / 予測 M2 {acc['M2']['hit_mean_ratio_pred']:.3f} M3 {acc['M3']['hit_mean_ratio_pred']:.3f} / λ {lam} γ {gamma}")
    result["elapsed_min"] = round((time.perf_counter() - started) / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連の5分前→確定オッズ予測と EV_projected の研究（購入ルールは作らない）")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren-odds-v1.json")
    p.add_argument("--train-live-m3", metavar="OUT_DIR", help="前向き記録用の最終モデル（M3・ライブ特徴量）を作って保存する")
    args = p.parse_args(argv)
    if args.train_live_m3:
        print(train_live_m3(args.cache, args.train_live_m3))
        return 0
    run(args.cache, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
