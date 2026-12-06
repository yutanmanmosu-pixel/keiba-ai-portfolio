"""馬連 v2 研究。**既存データ（pairs_cache / market_edge_data / 馬連研究DB）だけを使う。新規 backfill・JV-Link 操作はしない。**

v1（`umaren_runner.py`）の結論: PL(v8・5分前市場補正) が馬連市場に対して安定して勝つ唯一の方式で、専用のペア分類（C）は
上回らなかった。v2 の問い: **PL を土台に固定し、その「誤差」だけを補うモデルを足せるか**（ゼロからのペア分類はもうやらない）。

設計（残差ブースティング）:
  1. PL baseline: v1 と同じ手順で、tune 年だけで γ を決めた Plackett-Luce 確率 p_PL。
  2. 残差モデル: LightGBM 二値分類器を、**init_score = logit(p_PL)** から学習する（p_PL を土台にした残差だけを木で学習する。
     ゼロからの学習ではない）。学習・early stopping は「当たり/外れ」のラベルで行うが、出発点は必ず p_PL。
  3. 予測: 木の出力（raw_score）+ 評価対象年の logit(p_PL) を合算 → sigmoid → レース内で正規化（べき乗温度は tune 年で決定）。
  4. 特徴量は2系統: C=時系列オッズを含まない（市場・能力・血統・調教・騎手・調教師・脚質・枠・人気順位など）、
     D=C＋馬連オッズの時系列（30/20/10分前・変化率・人気順位変化）。どちらが効くかを分けて見る。

strict nested walk-forward は v1 と同じ規則（評価年 Y: 学習=…Y-2 / tune=Y-1 でパラメータ決定 → 学習=…Y-1 で本番モデル）。
2025・2026 は reference only。
"""

from __future__ import annotations

import time
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from keiba_ai.umaren_runner import (EDGE_BINS, EDGE_LABELS, EVAL_YEARS, FIRST_YEAR, FLOOR, REFERENCE_YEARS, SEEDS, add_pair_features,
                                    bet_summary, build_pairs, build_top2_horses, compare_to_market, fit_gamma, load_finish,
                                    load_snapshots, log, plackett_luce_pair, power_normalize, probability_metrics, race_log_loss,
                                    strategies)
from keiba_ai.umaren_odds_model import ODDS_BANDS, apply_band, band_table

# ---- 追加の per-horse 列（market_edge_data から。既存の HORSE_COLUMNS に無いもの） ------------------------------------
HORSE_COLUMNS_V2_EXTRA: tuple[str, ...] = (
    # 血統（v8p の8特徴量のうち、父・母父の成績）
    "sire_surface_winrate", "sire_distance_winrate", "sire_going_winrate", "sire_course_winrate",
    "broodmare_sire_surface_winrate", "broodmare_sire_distance_winrate",
    # 調教（坂路・ウッドから作った特徴量）と調教師の近走成績
    "days_since_last_workout", "workouts_last7d", "final_workout_4f", "final_workout_3f",
    "workout_best_4f_last14d", "workout_speed_trend", "final_workout_vs_horse_baseline",
    "trainer_recent_30d_win_rate",  # trainer_win_rate_365d は v1 の HORSE_COLUMNS に既にあるので重複させない
)
# 対称化（min/max/diff）で加える列。順不同なので (A,B) と (B,A) で同じ値になる
PAIR_V2_EXTRA_COLUMNS: tuple[str, ...] = HORSE_COLUMNS_V2_EXTRA
RESID_FEATURES_NO_TS: tuple[str, ...] = (
    "log_um", "log_odds5", "pop5", "um_rank_in_race", "lw_min", "lw_max", "lm_min", "lm_max",
    "edge_sum", "edge_min", "edge_max", "p_sum", "p_prod", "p_ratio_abs", "pmkt_sum", "n_horses",
    "rank_min", "rank_max", "rank_diff", "frame_min", "frame_max", "frame_diff",
    "style_min", "style_max", "style_diff", "jockey_min", "jockey_max", "jockey_diff",
    "trainer_min", "trainer_max", "trainer_diff", "race_expected_pace_score", "race_pace_pressure",
    *(f"{c}_min" for c in PAIR_V2_EXTRA_COLUMNS), *(f"{c}_max" for c in PAIR_V2_EXTRA_COLUMNS), *(f"{c}_diff" for c in PAIR_V2_EXTRA_COLUMNS),
)
RESID_FEATURES_WITH_TS: tuple[str, ...] = RESID_FEATURES_NO_TS + (
    "um_shift_30", "um_shift_20", "um_shift_10", "drift_min", "drift_max", "drift_diff", "momentum_min", "momentum_max", "momentum_diff",
)
RESID_PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 300, "feature_fraction": 0.8,
               "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "num_threads": 4}
MAX_ROUNDS = 800


def load_horses_v2(data_path: str, pred_path: str) -> pd.DataFrame:
    """v1 の load_horses に、血統・調教・調教師の列を足しただけ（市場・単勝側の作りは v1 と同一）。"""
    from keiba_ai.umaren_runner import HORSE_COLUMNS, load_horses

    base = load_horses(data_path, pred_path)
    data = pd.read_pickle(data_path)
    wanted = [c for c in HORSE_COLUMNS_V2_EXTRA if c in data.columns and c not in base.columns]
    missing = [c for c in HORSE_COLUMNS_V2_EXTRA if c not in data.columns]
    duplicate = [c for c in HORSE_COLUMNS_V2_EXTRA if c in base.columns]
    if missing:
        log(f"警告: market_edge_data に無い列（スキップ）: {missing}")
    if duplicate:
        log(f"警告: v1 の HORSE_COLUMNS と重複するため足さない列: {duplicate}")
    extra_cols = ["race_id", "horse_number", *wanted]
    return base.merge(data[extra_cols].drop_duplicates(["race_id", "horse_number"]), on=["race_id", "horse_number"], how="left")


def _horse_lookup(horses: pd.DataFrame) -> pd.DataFrame:
    return horses.set_index(["race_id", "num"])


def add_pair_features_v2(pairs: pd.DataFrame, horses: pd.DataFrame) -> pd.DataFrame:
    """v1 の対称特徴量に、血統・調教・調教師の対称特徴量（min/max/diff）を足す。既存の列は変えない。"""
    lookup = _horse_lookup(horses)
    keys_a = pd.MultiIndex.from_arrays([pairs["race_id"], pairs["a"]])
    keys_b = pd.MultiIndex.from_arrays([pairs["race_id"], pairs["b"]])
    out = pairs.copy()
    for name in PAIR_V2_EXTRA_COLUMNS:
        if name not in horses.columns:
            continue
        va = lookup[name].reindex(keys_a).to_numpy(dtype=float)
        vb = lookup[name].reindex(keys_b).to_numpy(dtype=float)
        out[f"{name}_min"], out[f"{name}_max"] = np.fmin(va, vb), np.fmax(va, vb)
        out[f"{name}_diff"] = np.abs(va - vb)
    return out


def build_pairs_v2(prod_db: str, data_path: str, pred_path: str, research_path: str, *, log_fn=log) -> pd.DataFrame:
    """既存データだけからペア表を作る（v1 と同じ組合せ判定・正解ラベル。血統・調教の対称特徴量を追加）。"""
    import sqlite3
    from pathlib import Path

    conn = sqlite3.connect(f"file:{Path(prod_db).as_posix()}?mode=ro", uri=True)
    log_fn("v2: 血統・調教つきの単勝側の表を読む")
    horses = load_horses_v2(data_path, pred_path)
    finish = load_finish(conn)
    conn.close()
    snaps = load_snapshots(research_path)
    snaps.pop("_times", None)
    log_fn("v2: 馬連の全組合せ表を作る（v1 と同じ判定）")
    pairs, reasons = build_pairs(horses, finish, snaps)
    pairs = add_pair_features(pairs, horses)          # v1 の対称特徴量（時系列オッズ・市場・脚質・騎手・調教師・枠・人気順位）
    pairs = add_pair_features_v2(pairs, horses)        # 追加: 血統・調教・調教師の近走成績
    no_hit = pairs.groupby("race_id")["hit"].sum()
    pairs = pairs[~pairs["race_id"].isin(no_hit[no_hit == 0].index)].reset_index(drop=True)
    pairs["race_code"] = pd.factorize(pairs["race_id"])[0]
    log_fn(f"v2: 組合せ {len(pairs):,}行 / {pairs['race_id'].nunique():,}レース  除外: {reasons}")
    return pairs


# ---------------------------------------------------------------------------------------------------------
# PL baseline（v1 と同一手順）と、その上に乗せる残差モデル
# ---------------------------------------------------------------------------------------------------------


def pl_baseline(pairs: pd.DataFrame, year: int) -> dict[str, object]:
    """評価年 year の PL(v8・5分前市場補正)。γ は tune 年（Y-1）だけで決める。"""
    y_of = pairs["year"].to_numpy()
    tune = pairs[y_of == year - 1]
    test = pairs[y_of == year]
    gamma = fit_gamma(tune, "adj_v8_a", "adj_v8_b")
    p_pl = plackett_luce_pair(test["adj_v8_a"].to_numpy(), test["adj_v8_b"].to_numpy(), test["race_code"].to_numpy(), gamma)
    return {"p": p_pl, "gamma": gamma, "test": test}


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, FLOOR, 1 - FLOOR) / np.clip(1 - p, FLOOR, 1 - FLOOR))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def _fit_gbm(x, y, init, *, valid=None, valid_init=None, rounds=None, seed=0, params=RESID_PARAMS):
    p = {**params, "seed": seed}
    train_set = lgb.Dataset(x, y, init_score=init)
    if valid is not None:
        valid_set = lgb.Dataset(*valid, init_score=valid_init)
        model = lgb.train(p, train_set, MAX_ROUNDS, valid_sets=[valid_set], callbacks=[lgb.early_stopping(50, verbose=False)])
        return model, max(int(model.best_iteration), 1)
    return lgb.train(p, train_set, rounds), rounds


def fit_alpha(race: np.ndarray, q: np.ndarray, hit: np.ndarray) -> float:
    result = minimize_scalar(lambda a: race_log_loss(race, power_normalize(race, q, a), hit).mean(), bounds=(0.3, 2.5), method="bounded")
    return float(result.x)


def fit_residual_model(pairs: pd.DataFrame, year: int, feature_cols: tuple[str, ...], seeds: tuple[int, ...] = SEEDS,
                       placebo: bool = False) -> dict[str, object]:
    """PL を土台にした残差ブースティング。tune 年（Y-1）で木の本数・べき乗温度を決め、評価年 Y は一切使わない。"""
    y_of = pairs["year"].to_numpy()
    step1 = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 2)]
    tune = pairs[y_of == year - 1]
    final = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 1)]
    test = pairs[y_of == year]
    assert step1["year"].max() < tune["year"].min() and final["year"].max() < test["year"].min()
    gamma = fit_gamma(tune, "adj_v8_a", "adj_v8_b")

    def pl_of(frame: pd.DataFrame) -> np.ndarray:
        return plackett_luce_pair(frame["adj_v8_a"].to_numpy(), frame["adj_v8_b"].to_numpy(), frame["race_code"].to_numpy(), gamma)

    def label(frame: pd.DataFrame) -> np.ndarray:
        y = frame["hit"].to_numpy().copy()
        if placebo:
            rng = np.random.default_rng(3)
            for _, idx in frame.groupby("race_id").indices.items():
                y[idx] = rng.permutation(y[idx])
        return y

    step1_init, tune_init = _logit(pl_of(step1)), _logit(pl_of(tune))
    model1, rounds = _fit_gbm(step1[list(feature_cols)], label(step1), step1_init, valid=(tune[list(feature_cols)], label(tune)),
                              valid_init=tune_init, seed=seeds[0])
    tune_pred = _sigmoid(model1.predict(tune[list(feature_cols)], raw_score=True) + tune_init)
    alpha = fit_alpha(tune["race_id"].to_numpy(), tune_pred, tune["hit"].to_numpy(dtype=float))

    final_init = _logit(pl_of(final))
    test_init = _logit(pl_of(test))
    raw = np.zeros((len(seeds), len(test)))
    for i, seed in enumerate(seeds):
        model, _ = _fit_gbm(final[list(feature_cols)], label(final), final_init, rounds=rounds, seed=seed)
        raw[i] = _sigmoid(model.predict(test[list(feature_cols)], raw_score=True) + test_init)
    p_mean = power_normalize(test["race_id"].to_numpy(), raw.mean(axis=0), alpha)
    p_std = raw.std(axis=0)
    return {"p": p_mean, "p_std": p_std, "gamma": gamma, "rounds": rounds, "alpha": alpha, "test": test,
            "top_gain": dict(sorted({f: float(v) for f, v in zip(feature_cols, model.feature_importance("gain"))}.items(),
                                    key=lambda kv: -kv[1])[:8])}


# ---------------------------------------------------------------------------------------------------------
# final odds v2: 5分前だけ vs 時系列込み（既存 M3 の学習手順のまま、特徴量だけ変える）
# ---------------------------------------------------------------------------------------------------------

FINAL_ODDS_5MIN_ONLY: tuple[str, ...] = ("log_um", "log_odds5", "pop5", "um_rank_in_race", "lm_min", "lm_max", "pmkt_sum", "n_horses")
FINAL_ODDS_WITH_TS: tuple[str, ...] = (*FINAL_ODDS_5MIN_ONLY, "um_shift_30", "um_shift_20", "um_shift_10")
HIT_PARAMS = {**RESID_PARAMS, "num_leaves": 4, "min_child_samples": 100, "learning_rate": 0.03}


def fit_final_odds_v2(pairs: pd.DataFrame, year: int, feature_cols: tuple[str, ...], seeds: tuple[int, ...] = (20260930, 20260931)) -> dict[str, object]:
    """当たり組だけで学習した確定/5分前オッズ比率の予測（v1 の M3 と同じ手順）。特徴量だけ 5分前限定 or 時系列込みで比べる。"""
    y_of = pairs["year"].to_numpy()
    step1, tune = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 2)], pairs[y_of == year - 1]
    final, test = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 1)], pairs[y_of == year]
    target = lambda f: np.log(f["odds_final"].to_numpy() / f["odds5"].to_numpy())  # noqa: E731
    s1h, th, fh = step1[step1["hit"] == 1], tune[tune["hit"] == 1], final[final["hit"] == 1]
    feats = list(feature_cols)
    m = lgb.train({**HIT_PARAMS, "seed": seeds[0]}, lgb.Dataset(s1h[feats], target(s1h)), MAX_ROUNDS,
                  valid_sets=[lgb.Dataset(th[feats], target(th))], callbacks=[lgb.early_stopping(50, verbose=False)])
    rounds = max(int(m.best_iteration), 1)
    smear = float(np.mean(np.exp(target(th) - m.predict(th[feats]))))
    pred = np.mean([np.exp(lgb.train({**HIT_PARAMS, "seed": s}, lgb.Dataset(fh[feats], target(fh)), rounds).predict(test[feats]))
                    for s in seeds], axis=0)
    ratio = pred * smear
    actual = np.log(test["odds_final"].to_numpy() / test["odds5"].to_numpy())
    hit = test["hit"].to_numpy() == 1
    return {"ratio": ratio, "test": test, "rounds": rounds, "smear": smear, "train_hit_rows": int(len(fh)),
            "hit_mean_ratio_pred": float(ratio[hit].mean()), "hit_mean_ratio_actual": float(np.exp(actual[hit]).mean()),
            "hit_mae_log": float(np.abs(np.log(ratio[hit]) - actual[hit]).mean())}
