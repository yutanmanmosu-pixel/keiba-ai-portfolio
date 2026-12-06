"""馬連 pair_probability そのものの改善研究（「Top2 残差」）。**historical research のみ。本番には一切触れない。**

目的: 「購入閾値・オッズ上限をさらに最適化する前に、馬連そのものの pair_probability を改善できるか」を最後に
確認する。改善できなければ、現行 PL（`umaren_odds_model.pl_v8adj` + `shrink_toward_market`。既存の馬連Bモデル
`umaren-pl-v8adj-g080-lam065-m3-v1`）を最終形として固定し、この研究系列を終了する。

設計（§3投資調査ゲートの結論）: 既存PLが内部で使う「正のstrength」は adj_v8（単勝v8の、レースで正規化された
勝率）そのものであり、`plackett_luce_pair(pa, pb, race, gamma)` は pa・pb を確率として扱う（gamma=1 の
`1/(1-pa)` 項が確率であることを前提にしているため）。したがって新しい strength は必ず

    adjusted_prob_i = renormalize_within_race( exp( log(base_prob_i) + alpha * residual_i ) )

の形（log-strength空間に残差を加えてから、レース内で確率に戻す）にする。logit(probability) など別の表現は
使わない。base_prob は「V8」= adj_v8（既存そのまま）、または「V9」= 本研究で年ごとに strict nested walk-forward
で再生成した v8+市場モメンタム残差（`odds_momentum_driver.fit_variant`）。**本番の v9 shadow（frozen manifest）
は一切使わず・一切変更しない**（v9-equivalent は毎回このモジュール内で計算し直す）。

4候補（すべて同じ `PL(gamma) -> shrink_toward_market(lambda)` パイプラインを通す。既存Bモデルの構造は変えない）:
    A. V8-PL          = plackett_luce_pair(adj_v8)  -> shrink            （現行そのまま）
    B. V9-PL          = plackett_luce_pair(adj_v9)  -> shrink
    C. V8-TOP2-PL     = plackett_luce_pair(adj_v8 + alpha*top2_residual) -> shrink
    D. V9-TOP2-PL     = plackett_luce_pair(adj_v9 + alpha*top2_residual) -> shrink

モデル選択は Race LogLoss だけで行う（ROI はモデル選択に使わない。§24 の順序: 確率モデルを固定した後にだけ
参考としてROIを見る）。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from keiba_ai import db
from keiba_ai.odds_momentum_driver import fit_variant, load_frame as load_momentum_frame
from keiba_ai.umaren_odds_model import fit_lambda, shrink_toward_market
from keiba_ai.umaren_runner import (EVAL_YEARS, FIRST_YEAR, FLOOR, LGB_PARAMS, MAX_ROUNDS, REFERENCE_YEARS, SEEDS,
                                    _shuffle_horse, build_top2_horses, calibration_error, compare_to_market, fit_gamma, load_finish,
                                    load_horses, log, paired_bootstrap, plackett_luce_pair, probability_metrics, race_log_loss)
from keiba_ai.umaren_style_data import EXISTING_STABILITY_COLUMNS, STYLE_SHARE_COLUMNS, load_horse_top2_rate, load_style_lookup

# ---------------------------------------------------------------------------------------------------------
# 事前固定（結果を見て後から変えない）
# ---------------------------------------------------------------------------------------------------------

HORIZONS: tuple[str, ...] = ("5", "10")
# v9-equivalent の variant は5分・10分とも "c_relative" に統一する（5分は本番frozenの唯一候補。10分はB/Cが
# 同着だったため、本研究では5分と揃えて "c_relative" を使う。これは結果を見る前に決めた簡略化）。
V9_VARIANT = "c_relative"
V9_LOOKUP_YEARS: tuple[int, ...] = tuple(range(EVAL_YEARS[0] - 1, REFERENCE_YEARS[-1] + 1))  # 2021..2026
ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)   # 0(=現行PLのまま)を必ず含む
RESID_SEEDS: tuple[int, ...] = SEEDS   # umaren_runner と同じ5seed（既存C候補と同条件にそろえる）
BAKEOFF_YEAR = 2023   # T1/T2/T3手法の一回きりの比較に使う年（headline結果には使わない）

# Top2残差モデルの特徴量。境界を固定し「特徴量爆発」を避ける（§7）。5分/10分で市場由来列だけ入れ替える。
TOP2_RESID_FEATURES_SHARED: tuple[str, ...] = (
    "edge", "field_size", "p_v7_base", "early_speed_style_score", "expected_pace_score", "pace_pressure",
    "jockey_eb_win_rate_365d", "trainer_win_rate_365d", *STYLE_SHARE_COLUMNS, "horse_top2_rate_last5",
    *EXISTING_STABILITY_COLUMNS,
)
TOP2_RESID_FEATURES_5: tuple[str, ...] = (*TOP2_RESID_FEATURES_SHARED, "rank_5min", "log_ratio_30_to_5", "market_momentum_10_to_5")
TOP2_RESID_FEATURES_10: tuple[str, ...] = (*TOP2_RESID_FEATURES_SHARED, "rank_10min", "log_ratio_30_to_10", "odds_momentum_10")
FEATURES_BY_HORIZON: dict[str, tuple[str, ...]] = {"5": TOP2_RESID_FEATURES_5, "10": TOP2_RESID_FEATURES_10}
# T3(簡易ロジスティック)専用の最小特徴量（§6「簡単な線形/ロジスティックの基準」）
T3_SIMPLE_FEATURES: tuple[str, ...] = ("edge", "expected_pace_score")
# 陽性対照専用。通常のFEATURES_BY_HORIZONには絶対に入れない（test_no_leak_feature_in_production_listsで確認）
LEAK_FEATURE = "LEAK_actual_top2_rank"


# ---------------------------------------------------------------------------------------------------------
# データ組み立て
# ---------------------------------------------------------------------------------------------------------

RAW_EXTRA_COLUMNS: tuple[str, ...] = ("horse_id", "rank_10min", "log_ratio_30_to_10", "log_ratio_20_to_10",
                                      "log_ratio_10_to_5", "log_ratio_30_to_20")


def load_horses_wide(data_path: str, pred_path: str) -> pd.DataFrame:
    """既存 umaren_runner.load_horses に、10分軸・horse_id など追加の生列をマージしたもの。
    既存関数は変更せず、そのまま呼んで結果を拡張する。"""
    horses = load_horses(data_path, pred_path)
    raw = pd.read_pickle(data_path)
    extra_cols = [c for c in RAW_EXTRA_COLUMNS if c in raw.columns]
    extra = raw[["race_id", "horse_number", *extra_cols]].copy()
    horses = horses.merge(extra, on=["race_id", "horse_number"], how="left")
    horses["odds_momentum_10"] = horses["log_ratio_20_to_10"] - horses["log_ratio_30_to_20"]
    return horses


def build_horse_frame(data_path: str = "data/snapshots/market_edge_data.pkl",
                      pred_path: str = "data/snapshots/market_edge_predictions.pkl",
                      db_path: str | Path = db.DEFAULT_DB_PATH) -> pd.DataFrame:
    """(race_id, num) 単位のTop2残差研究用フレーム。adj_v8・脚質・ペース・安定性列を全部含む。"""
    horses = load_horses_wide(data_path, pred_path)
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        finish = load_finish(conn)
    finally:
        conn.close()
    horses_top2 = build_top2_horses(horses, finish)
    style = load_style_lookup(data_path)
    raw_ids = pd.read_pickle(data_path)[["race_id", "horse_number", "horse_id", "race_date"]]
    top2_rate = load_horse_top2_rate(finish, raw_ids)
    frame = horses_top2.merge(style, on=["race_id", "num"], how="left").merge(top2_rate, on=["race_id", "num"], how="left")
    return frame


def build_v9_lookup(momentum_frame: pd.DataFrame, horizon: str, years: tuple[int, ...] = V9_LOOKUP_YEARS,
                    variant: str = V9_VARIANT) -> pd.DataFrame:
    """race_id, num, year -> p_v9（レース内で正規化済み）。strict nested walk-forwardで年ごとに再生成する
    （本番のv9 shadow frozen manifestは一切使わない・一切変更しない）。"""
    rows = []
    for year in years:
        result = fit_variant(momentum_frame, year, horizon, variant)
        test = result["test"]
        rows.append(pd.DataFrame({"race_id": test["race_id"].to_numpy(), "num": test["horse_number"].astype(int).to_numpy(),
                                  "year": year, "p_v9": result["p"], "alpha_v9": result["alpha"]}))
    return pd.concat(rows, ignore_index=True)


def _merge_horse_to_pairs(pairs: pd.DataFrame, race_id: np.ndarray, num: np.ndarray, value: np.ndarray,
                          out_a: str, out_b: str) -> pd.DataFrame:
    """馬単位の値(race_id, num)をペア表へ a側・b側の両方として付与する（add_pair_features と同じ組立て方）。"""
    lookup = pd.Series(np.asarray(value, dtype=float), index=pd.MultiIndex.from_arrays([race_id, num]))
    out = pairs.copy()
    out[out_a] = lookup.reindex(pd.MultiIndex.from_arrays([out["race_id"], out["a"]])).to_numpy()
    out[out_b] = lookup.reindex(pd.MultiIndex.from_arrays([out["race_id"], out["b"]])).to_numpy()
    return out


def add_v9_strength(pairs: pd.DataFrame, v9_lookup: pd.DataFrame) -> pd.DataFrame:
    lu = v9_lookup.set_index(["race_id", "num"])["p_v9"]
    out = pairs.copy()
    out["adj_v9_a"] = lu.reindex(pd.MultiIndex.from_arrays([out["race_id"], out["a"]])).to_numpy()
    out["adj_v9_b"] = lu.reindex(pd.MultiIndex.from_arrays([out["race_id"], out["b"]])).to_numpy()
    return out


# ---------------------------------------------------------------------------------------------------------
# 既存パイプライン（PL(gamma) -> shrink_toward_market(lambda)）を、任意のstrength列に対して回す
# ---------------------------------------------------------------------------------------------------------


def candidate_pair_probability(pairs: pd.DataFrame, year: int, a_col: str, b_col: str) -> dict[str, object]:
    """候補A・Bなど「残差を足さない」候補向け。gamma・lambdaは年ごとnested（tune=year-1）。
    既存Bモデルと数式的に同一のパイプライン（`umaren_v3_30x.build_year_frame` と同じ式）。"""
    y_of = pairs["year"].to_numpy()
    tune = pairs[y_of == year - 1]
    test = pairs[y_of == year]
    assert tune[a_col].notna().all() and test[a_col].notna().all(), f"{a_col} に欠損があります(year={year})"
    gamma = fit_gamma(tune, a_col, b_col)
    p_tune = plackett_luce_pair(tune[a_col].to_numpy(), tune[b_col].to_numpy(), tune["race_code"].to_numpy(), gamma)
    lam = fit_lambda(tune, p_tune)
    p_test = plackett_luce_pair(test[a_col].to_numpy(), test[b_col].to_numpy(), test["race_code"].to_numpy(), gamma)
    p_s = shrink_toward_market(p_test, test["q_um"].to_numpy(), test["race_id"].to_numpy(), lam)
    return {"p": p_s, "gamma": gamma, "lambda": lam, "test": test}


# ---------------------------------------------------------------------------------------------------------
# Top2 残差（T1: 二値残差ブースティング。主方式）
# ---------------------------------------------------------------------------------------------------------


def fit_top2_residual_t1(horse_frame: pd.DataFrame, year: int, base_col: str, features: tuple[str, ...],
                         seeds: tuple[int, ...] = RESID_SEEDS, placebo: bool = False,
                         extra_feature: str | None = None, resid_params: dict | None = None) -> dict[str, object]:
    """T1: Top2の二値残差ブースティング。init_score = log(base_col)（既存strengthをそのまま初期値にする）。
    木の生スコアがそのまま「log-strength空間の残差」になる（v9残差ブースティングと同じ考え方）。

    resid_params: LGB_PARAMS への上書き（既定はNone=本番同等のmin_child_samples=300のまま。小さい合成データでの
    テスト時だけ min_child_samples を下げるために使う。umaren_runner._fit と同じ考え方）。"""
    params = {**LGB_PARAMS, **(resid_params or {})}
    feats = list(features) + ([extra_feature] if extra_feature else [])
    # base_col（adj_v8 は2021年から、p_v9 も本研究では2021年から）が実際に存在する最初の年を、step1の下限にする。
    # FIRST_YEAR(2019)を無条件に使うと、2019-2020年にbase_colがNaNの行が混ざり学習が壊れる。
    first_year_eff = int(horse_frame.loc[horse_frame[base_col].notna(), "year"].min())
    y_of = horse_frame["year"].to_numpy()
    step1 = horse_frame[(y_of >= first_year_eff) & (y_of <= year - 2)]
    tune = horse_frame[y_of == year - 1]
    final = horse_frame[(y_of >= first_year_eff) & (y_of <= year - 1)]
    test = horse_frame[y_of == year]
    if len(step1) == 0:
        raise ValueError(f"{base_col}: year={year} は step1（{first_year_eff}〜{year - 2}）が空でnested walk-forwardを組めません"
                         f"（{base_col} の最初の年={first_year_eff}）")
    assert step1["year"].max() < tune["year"].min() <= tune["year"].max() < test["year"].min()
    assert final["year"].max() < test["year"].min()

    def init(frame: pd.DataFrame) -> np.ndarray:
        return np.log(np.clip(frame[base_col].to_numpy(dtype=float), FLOOR, 1.0))

    def target(frame: pd.DataFrame) -> np.ndarray:
        return _shuffle_horse(frame, placebo)

    d_step1 = lgb.Dataset(step1[feats], target(step1), init_score=init(step1))
    d_tune = lgb.Dataset(tune[feats], tune["top2"].to_numpy(), init_score=init(tune))
    model1 = lgb.train({**params, "seed": seeds[0]}, d_step1, MAX_ROUNDS, valid_sets=[d_tune],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
    rounds = max(int(model1.best_iteration), 1)
    tune_residual = model1.predict(tune[feats], raw_score=True)

    final_y = target(final)
    raws = np.zeros((len(seeds), len(test)))
    for i, seed in enumerate(seeds):
        m = lgb.train({**params, "seed": seed}, lgb.Dataset(final[feats], final_y, init_score=init(final)), rounds)
        raws[i] = m.predict(test[feats], raw_score=True)
    test_residual = raws.mean(axis=0)
    gain = None
    if not placebo:
        gain = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
        gain = {k: round(float(v / max(gain.sum(), 1e-9)), 4) for k, v in gain.head(8).items()}
    return {"test": test, "tune": tune, "tune_residual": tune_residual, "test_residual": test_residual,
           "test_residual_std": raws.std(axis=0), "rounds": rounds, "top_gain": gain}


def apply_residual(frame: pd.DataFrame, base_col: str, residual: np.ndarray, alpha: float) -> np.ndarray:
    """adjusted_prob = renormalize_within_race( exp( log(base) + alpha*residual ) )。§13 正規化要件。"""
    log_adj = np.log(np.clip(frame[base_col].to_numpy(dtype=float), FLOOR, 1.0)) + alpha * np.asarray(residual, dtype=float)
    race = frame["race_id"].to_numpy()
    top = pd.Series(log_adj).groupby(race).transform("max").to_numpy()
    raw = np.exp(log_adj - top)
    return raw / pd.Series(raw).groupby(race).transform("sum").to_numpy()


def build_residual_candidate(pairs: pd.DataFrame, horse_frame: pd.DataFrame, year: int, *, base_col: str,
                             features: tuple[str, ...], seeds: tuple[int, ...] = RESID_SEEDS,
                             alpha_grid: tuple[float, ...] = ALPHA_GRID, placebo: bool = False,
                             extra_feature: str | None = None, resid_params: dict | None = None) -> dict[str, object]:
    """候補C・D。T1残差を、既存の PL(gamma)->shrink(lambda) パイプラインへ差し込む。
    alphaは tune年(year-1)のRace LogLossでnested tuning（0を含むgridから選ぶ）。
    gamma・lambdaは、まずalpha=0の値で固定してalphaを選び、選んだalphaで最後にもう一度だけ引き直す
    （2段nested。gamma/lambdaをalpha gridの1点ごとに引き直す3重ループは計算コストの都合で行わない。§12）。"""
    a_col, b_col = f"{base_col}_a", f"{base_col}_b"
    fit = fit_top2_residual_t1(horse_frame, year, base_col, features, seeds, placebo, extra_feature, resid_params)
    test_h, tune_h = fit["test"], fit["tune"]

    y_of = pairs["year"].to_numpy()
    tune_p = pairs[y_of == year - 1]
    test_p = pairs[y_of == year]

    gamma0 = fit_gamma(tune_p, a_col, b_col)
    p0_tune = plackett_luce_pair(tune_p[a_col].to_numpy(), tune_p[b_col].to_numpy(), tune_p["race_code"].to_numpy(), gamma0)
    lam0 = fit_lambda(tune_p, p0_tune)

    def pair_logloss_for_alpha(alpha: float) -> float:
        adj = apply_residual(tune_h, base_col, fit["tune_residual"], alpha)
        merged = _merge_horse_to_pairs(tune_p, tune_h["race_id"].to_numpy(), tune_h["num"].to_numpy(), adj, "_adj_a", "_adj_b")
        p = plackett_luce_pair(merged["_adj_a"].to_numpy(), merged["_adj_b"].to_numpy(), merged["race_code"].to_numpy(), gamma0)
        p_s = shrink_toward_market(p, merged["q_um"].to_numpy(), merged["race_id"].to_numpy(), lam0)
        return float(race_log_loss(merged["race_id"].to_numpy(), p_s, merged["hit"].to_numpy(dtype=float)).mean())

    alpha_scores = {a: pair_logloss_for_alpha(a) for a in alpha_grid}
    alpha_star = min(alpha_scores, key=alpha_scores.get)

    adj_tune_star = apply_residual(tune_h, base_col, fit["tune_residual"], alpha_star)
    merged_tune_star = _merge_horse_to_pairs(tune_p, tune_h["race_id"].to_numpy(), tune_h["num"].to_numpy(),
                                             adj_tune_star, "_adj_a", "_adj_b")
    gamma_star = fit_gamma(merged_tune_star, "_adj_a", "_adj_b")
    p_star_tune = plackett_luce_pair(merged_tune_star["_adj_a"].to_numpy(), merged_tune_star["_adj_b"].to_numpy(),
                                     merged_tune_star["race_code"].to_numpy(), gamma_star)
    lam_star = fit_lambda(merged_tune_star, p_star_tune)

    adj_test = apply_residual(test_h, base_col, fit["test_residual"], alpha_star)
    merged_test = _merge_horse_to_pairs(test_p, test_h["race_id"].to_numpy(), test_h["num"].to_numpy(),
                                        adj_test, "_adj_a", "_adj_b")
    assert merged_test["_adj_a"].notna().all() and merged_test["_adj_b"].notna().all(), "調整後strengthに欠損があります"
    p_test = plackett_luce_pair(merged_test["_adj_a"].to_numpy(), merged_test["_adj_b"].to_numpy(),
                                merged_test["race_code"].to_numpy(), gamma_star)
    p_s_test = shrink_toward_market(p_test, merged_test["q_um"].to_numpy(), merged_test["race_id"].to_numpy(), lam_star)

    return {"p": p_s_test, "test": merged_test, "alpha": alpha_star, "gamma": gamma_star, "lambda": lam_star,
           "gamma0": gamma0, "lambda0": lam0, "alpha_scores": alpha_scores, "rounds": fit["rounds"],
           "top_gain": fit["top_gain"], "test_horse_frame": test_h, "test_residual": fit["test_residual"],
           "alpha_applied_test": adj_test}


# ---------------------------------------------------------------------------------------------------------
# T2 / T3（手法の一回きりの比較専用。headline結果には使わない）
# ---------------------------------------------------------------------------------------------------------


def fit_top2_residual_t2_lambdarank(horse_frame: pd.DataFrame, year: int, features: tuple[str, ...],
                                    seed: int = RESID_SEEDS[0]) -> dict[str, object]:
    """T2: ランキング(lambdarank)残差。relevance = 2(1着)/1(2着)/0(それ以外)。init_scoreは使わない
    （lambdarankでは標準的でないため）。生スコアをそのままresidualとして扱う。"""
    y_of = horse_frame["year"].to_numpy()
    step1 = horse_frame[(y_of >= FIRST_YEAR) & (y_of <= year - 2)].sort_values("race_id")
    tune = horse_frame[y_of == year - 1].sort_values("race_id")
    final = horse_frame[(y_of >= FIRST_YEAR) & (y_of <= year - 1)].sort_values("race_id")
    test = horse_frame[y_of == year].sort_values("race_id")

    def relevance(frame: pd.DataFrame) -> np.ndarray:
        fp = frame["finish_position"].to_numpy()
        return np.where(fp == 1, 2, np.where(fp == 2, 1, 0)).astype(int)

    def group(frame: pd.DataFrame) -> np.ndarray:
        return frame.groupby("race_id", sort=False).size().to_numpy()

    params = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 300,
             "lambda_l2": 10.0, "verbose": -1, "num_threads": 4, "seed": seed, "label_gain": [0, 1, 2]}
    d_step1 = lgb.Dataset(step1[list(features)], relevance(step1), group=group(step1))
    d_tune = lgb.Dataset(tune[list(features)], relevance(tune), group=group(tune))
    model1 = lgb.train(params, d_step1, MAX_ROUNDS, valid_sets=[d_tune], callbacks=[lgb.early_stopping(50, verbose=False)])
    rounds = max(int(model1.best_iteration), 1)
    model = lgb.train(params, lgb.Dataset(final[list(features)], relevance(final), group=group(final)), rounds)
    return {"test": test, "tune": tune, "tune_residual": model1.predict(tune[list(features)]),
           "test_residual": model.predict(test[list(features)]), "rounds": rounds}


def fit_top2_residual_t3_simple(horse_frame: pd.DataFrame, year: int, base_col: str,
                                features: tuple[str, ...] = T3_SIMPLE_FEATURES) -> dict[str, object]:
    """T3: 単純なロジスティック回帰（GBMを使わない最小の基準）。少数の特徴量だけで top2 を直接予測し、
    logit(予測) - log(base) を残差として扱う（「複雑な木は本当に必要か」の下限比較用）。"""
    y_of = horse_frame["year"].to_numpy()
    final = horse_frame[(y_of >= FIRST_YEAR) & (y_of <= year - 1)].dropna(subset=[*features, base_col])
    tune = horse_frame[y_of == year - 1].dropna(subset=[*features, base_col])
    test = horse_frame[y_of == year].dropna(subset=[*features, base_col])
    model = LogisticRegression(max_iter=200).fit(final[list(features)], final["top2"])

    def resid(frame: pd.DataFrame) -> np.ndarray:
        prob = np.clip(model.predict_proba(frame[list(features)])[:, 1], FLOOR, 1 - FLOOR)
        logit = np.log(prob / (1 - prob))
        return logit - np.log(np.clip(frame[base_col].to_numpy(dtype=float), FLOOR, 1.0))

    return {"test": test, "tune": tune, "tune_residual": resid(tune), "test_residual": resid(test)}


def bake_off_residual_methods(horse_frame: pd.DataFrame, pairs: pd.DataFrame, *, year: int = BAKEOFF_YEAR,
                              base_col: str = "adj_v8", horizon: str = "5", alpha: float = 1.0) -> dict[str, object]:
    """T1 vs T2 vs T3 を、1年・alpha=1.0固定の一回きりの比較で見る（headlineのcandidate生成には使わない、
    「どの残差方式を主方式に採用するか」を決めるためだけの軽量比較。§6）。判定は test年のRace LogLossで行う。"""
    features = FEATURES_BY_HORIZON[horizon]
    a_col, b_col = f"{base_col}_a", f"{base_col}_b"
    y_of = pairs["year"].to_numpy()
    test_p = pairs[y_of == year]
    gamma0 = fit_gamma(pairs[y_of == year - 1], a_col, b_col)
    lam0 = fit_lambda(pairs[y_of == year - 1],
                      plackett_luce_pair(pairs[y_of == year - 1][a_col].to_numpy(), pairs[y_of == year - 1][b_col].to_numpy(),
                                        pairs[y_of == year - 1]["race_code"].to_numpy(), gamma0))

    def score(method_fit: dict) -> float:
        test_h = method_fit["test"]
        adj = apply_residual(test_h, base_col, method_fit["test_residual"], alpha)
        merged = _merge_horse_to_pairs(test_p, test_h["race_id"].to_numpy(), test_h["num"].to_numpy(), adj, "_adj_a", "_adj_b")
        p = plackett_luce_pair(merged["_adj_a"].to_numpy(), merged["_adj_b"].to_numpy(), merged["race_code"].to_numpy(), gamma0)
        p_s = shrink_toward_market(p, merged["q_um"].to_numpy(), merged["race_id"].to_numpy(), lam0)
        return float(race_log_loss(merged["race_id"].to_numpy(), p_s, merged["hit"].to_numpy(dtype=float)).mean())

    t1 = fit_top2_residual_t1(horse_frame, year, base_col, features)
    t2 = fit_top2_residual_t2_lambdarank(horse_frame, year, features)
    t3 = fit_top2_residual_t3_simple(horse_frame, year, base_col)
    baseline_ll = float(race_log_loss(test_p["race_id"].to_numpy(),
                                      shrink_toward_market(plackett_luce_pair(test_p[a_col].to_numpy(), test_p[b_col].to_numpy(),
                                                                              test_p["race_code"].to_numpy(), gamma0),
                                                          test_p["q_um"].to_numpy(), test_p["race_id"].to_numpy(), lam0),
                                      test_p["hit"].to_numpy(dtype=float)).mean())
    scores = {"baseline_alpha0": baseline_ll, "T1_binary_residual": score(t1), "T2_lambdarank_residual": score(t2),
             "T3_simple_logistic": score(t3)}
    return {"year": year, "base_col": base_col, "horizon": horizon, "alpha_fixed": alpha, "race_logloss": scores,
           "winner": min(scores, key=scores.get)}


# ---------------------------------------------------------------------------------------------------------
# Top2周辺化キャリブレーション（§20）
# ---------------------------------------------------------------------------------------------------------


def horse_marginal_top2(test_pairs: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """pair_probability をレース内で馬ごとに足し上げると、その馬のP(Top2)になる（順不同ペアなので両側を足す）。"""
    left = pd.DataFrame({"race_id": test_pairs["race_id"].to_numpy(), "num": test_pairs["a"].to_numpy(), "p": p})
    right = pd.DataFrame({"race_id": test_pairs["race_id"].to_numpy(), "num": test_pairs["b"].to_numpy(), "p": p})
    return pd.concat([left, right], ignore_index=True).groupby(["race_id", "num"])["p"].sum().reset_index(name="p_top2_marginal")


def top2_marginal_calibration(test_pairs: pd.DataFrame, p: np.ndarray, horse_frame: pd.DataFrame) -> dict[str, object]:
    marg = horse_marginal_top2(test_pairs, p)
    joined = marg.merge(horse_frame[["race_id", "num", "top2"]], on=["race_id", "num"], how="inner")
    pr, hit = joined["p_top2_marginal"].to_numpy(), joined["top2"].to_numpy(dtype=float)
    return {"n_horses": int(len(joined)), "mean_predicted_p_top2": float(pr.mean()), "mean_actual_top2_rate": float(hit.mean()),
           "auc": float(roc_auc_score(hit, pr)) if len(np.unique(hit)) > 1 else None,
           "calibration_error": calibration_error(pr, hit, bins=min(20, max(1, len(joined) // 50)))}


# ---------------------------------------------------------------------------------------------------------
# 陽性対照・偽薬のリーク検査コードパス（§22）
# ---------------------------------------------------------------------------------------------------------


def fit_positive_control(horse_frame: pd.DataFrame, pairs: pd.DataFrame, year: int, *, base_col: str = "adj_v8",
                         horizon: str = "5", resid_params: dict | None = None) -> dict[str, object]:
    """陽性対照専用。確定着順そのものから作った特徴量(LEAK_FEATURE)を混ぜて、Race LogLossが異常に良くなる
    ことを確認する。通常のFEATURES_BY_HORIZONには絶対に含めない（test_leak_feature_never_in_production_features
    で確認）。"""
    leaked = horse_frame.copy()
    leaked[LEAK_FEATURE] = -leaked["finish_position"].fillna(99).to_numpy(dtype=float)   # 着順が良いほど大きい値
    return build_residual_candidate(pairs, leaked, year, base_col=base_col, features=FEATURES_BY_HORIZON[horizon],
                                    seeds=RESID_SEEDS[:2], extra_feature=LEAK_FEATURE, resid_params=resid_params)


def fit_placebo(horse_frame: pd.DataFrame, pairs: pd.DataFrame, year: int, *, base_col: str = "adj_v8",
                horizon: str = "5", resid_params: dict | None = None) -> dict[str, object]:
    """偽薬。top2ラベルをレース内でシャッフルしてから同じ手続きを回す。効果が消えるはず。"""
    return build_residual_candidate(pairs, horse_frame, year, base_col=base_col, features=FEATURES_BY_HORIZON[horizon],
                                    seeds=RESID_SEEDS[:2], placebo=True, resid_params=resid_params)


# ---------------------------------------------------------------------------------------------------------
# 年ごとのA/B/C/D比較・JSON生成（§14〜§20）
# ---------------------------------------------------------------------------------------------------------


def paired_candidate_diff(test: pd.DataFrame, p_new: np.ndarray, p_ref: np.ndarray) -> dict[str, float]:
    """Race LogLossの差(new - ref)を、レース単位のpaired bootstrapで見る（C-A・D-A・D-Bなど。§16）。"""
    race = test["race_id"].to_numpy()
    hit = test["hit"].to_numpy(dtype=float)
    d_ll = race_log_loss(race, p_new, hit) - race_log_loss(race, p_ref, hit)
    return paired_bootstrap(d_ll)


def calibration_bins(test: pd.DataFrame, p: np.ndarray, n_bins: int = 10) -> list[dict[str, object]]:
    """pair_probability自体の低/中/高帯で、予測平均と実現率を比べる（§19）。"""
    hit = test["hit"].to_numpy(dtype=float)
    order = np.argsort(p)
    rows = []
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        rows.append({"n": int(len(chunk)), "mean_predicted_p": float(p[chunk].mean()), "mean_actual_rate": float(hit[chunk].mean()),
                     "actual_over_predicted": float(hit[chunk].mean() / max(p[chunk].mean(), FLOOR))})
    return rows


def year_comparison(pairs: pd.DataFrame, horse_frame: pd.DataFrame, v9_lookup: pd.DataFrame, year: int, horizon: str,
                    *, resid_params: dict | None = None) -> dict[str, object]:
    """1年・1horizonについて、A/B/C/Dの4候補すべてを作り、比較指標をまとめる。

    注意: C・D（Top2残差）は、base_col（adj_v8・p_v9とも2021年から）のstep1（学習=1年目）を組むのに
    「base_colの最初の年」+2年分必要なため、2022年は評価できない（step1が空になる）。A・Bはgamma/lambdaの
    tune年(year-1)だけで済むため2022年も評価できる。2022年はA・Bだけの結果になる（§17で開示する既知の制約。
    Bモデル(M3)のstrict nested walk-forwardが2019-2020年に組めないのと同じ種類の制約）。"""
    pairs_v9 = add_v9_strength(pairs, v9_lookup)
    features = FEATURES_BY_HORIZON[horizon]

    a = candidate_pair_probability(pairs, year, "adj_v8_a", "adj_v8_b")
    b = candidate_pair_probability(pairs_v9, year, "adj_v9_a", "adj_v9_b")
    test = a["test"]
    market = test["q_um"].to_numpy()
    arms = {"A_V8_PL": {"p": a["p"], "gamma": a["gamma"], "lam": a["lambda"]},
           "B_V9_PL": {"p": b["p"], "gamma": b["gamma"], "lam": b["lambda"]}}
    skipped: dict[str, str] = {}
    try:
        c = build_residual_candidate(pairs, horse_frame, year, base_col="adj_v8", features=features, resid_params=resid_params)
        arms["C_V8_TOP2_PL"] = {"p": c["p"], "alpha": c["alpha"], "gamma": c["gamma"], "lam": c["lambda"], "top_gain": c["top_gain"]}
    except ValueError as exc:
        skipped["C_V8_TOP2_PL"] = str(exc)
    try:
        # add_v9_strength は pairs 上に adj_v9_a/adj_v9_b という列名を作る（add_v9_strength参照）。
        # horse_frame側もbase_col="adj_v9"として同じ接頭辞にそろえる（p_v9のままだとpairs側の列名(adj_v9_a)と
        # 食い違ってKeyErrorになる。実データで実際に発生したバグ）。
        horse_frame_v9 = horse_frame.merge(v9_lookup[["race_id", "num", "p_v9"]].rename(columns={"p_v9": "adj_v9"}),
                                           on=["race_id", "num"], how="left")
        d = build_residual_candidate(pairs_v9, horse_frame_v9, year, base_col="adj_v9", features=features, resid_params=resid_params)
        arms["D_V9_TOP2_PL"] = {"p": d["p"], "alpha": d["alpha"], "gamma": d["gamma"], "lam": d["lambda"], "top_gain": d["top_gain"]}
    except ValueError as exc:
        skipped["D_V9_TOP2_PL"] = str(exc)

    metrics = {}
    for name, arm in arms.items():
        m = probability_metrics(test, arm["p"])
        m["vs_market"] = compare_to_market(test, arm["p"], market)
        m["calibration_bins"] = calibration_bins(test, arm["p"])
        m["top2_marginal"] = top2_marginal_calibration(test, arm["p"], horse_frame[horse_frame["year"] == year])
        for k in ("gamma", "lam", "alpha", "top_gain"):
            if k in arm:
                m[k] = arm[k]
        metrics[name] = m
    diffs = {}
    diff_specs = (("C_minus_A", "C_V8_TOP2_PL", "A_V8_PL"), ("D_minus_A", "D_V9_TOP2_PL", "A_V8_PL"),
                 ("D_minus_B", "D_V9_TOP2_PL", "B_V9_PL"), ("D_minus_C", "D_V9_TOP2_PL", "C_V8_TOP2_PL"),
                 ("B_minus_A", "B_V9_PL", "A_V8_PL"))
    for diff_name, candidate_name, ref_name in diff_specs:
        if candidate_name in arms and ref_name in arms:
            diffs[diff_name] = paired_candidate_diff(test, arms[candidate_name]["p"], arms[ref_name]["p"])
    return {"year": year, "horizon": horizon, "test_races": int(test["race_id"].nunique()), "metrics": metrics, "paired_diffs": diffs,
           "skipped": skipped, "raw": {"test": test, "probs": {k: v["p"] for k, v in arms.items()}}}


def segment_breakdown(test: pd.DataFrame, p_new: np.ndarray, p_ref: np.ndarray, horse_frame_year: pd.DataFrame,
                      dimension: str) -> dict[str, object]:
    """§21: 候補Dが明確に改善した場合だけ使う条件別内訳（本研究の結論ではDは採用しなかったため、
    実データに対しては呼んでいない）。dimension: 'size'|'popularity' のみ実装（'surface'・'style'等の
    追加はこの関数の呼び出しが実際に必要になった時点で拡張する）。horse_frame_year は現状未使用
    （インターフェースだけ用意している。将来styleなど馬フレーム由来の軸を足すときに使う）。"""
    from keiba_ai.umaren_driver import size_group
    if dimension == "size":
        group = test["n_horses"].round().astype(int).map(size_group)
    elif dimension == "popularity":
        group = pd.cut(test["um_rank_in_race"], [0, 3, 8, np.inf], labels=["1-3位人気", "4-8位人気", "9位以下"])
    else:
        raise ValueError(f"未対応のdimension: {dimension}")
    out = {}
    for label in pd.unique(group.dropna()):
        mask = (group == label).to_numpy()
        if mask.sum() < 30:
            continue
        sub_test = test[mask]
        diff = paired_candidate_diff(sub_test, p_new[mask], p_ref[mask]) if sub_test["race_id"].nunique() > 5 else None
        out[str(label)] = {"n_pairs": int(mask.sum()), "delta_race_logloss_vs_ref": diff}
    return out


# ---------------------------------------------------------------------------------------------------------
# メイン実行
# ---------------------------------------------------------------------------------------------------------


def run_all(data_path: str = "data/snapshots/market_edge_data.pkl", pred_path: str = "data/snapshots/market_edge_predictions.pkl",
           pairs_cache: str = "data/umaren/pairs_cache.pkl", db_path: str | Path = db.DEFAULT_DB_PATH,
           out_path: str = "models/lgbm/evaluations/umaren_top2_latent_research.json") -> dict[str, object]:
    started = datetime.now()
    log("horse_frame・pairsを読み込む")
    horse_frame = build_horse_frame(data_path, pred_path, db_path)
    pairs, _ = pd.read_pickle(pairs_cache)

    log("T1/T2/T3手法の一回きりの比較(bake-off)")
    bakeoff = bake_off_residual_methods(horse_frame, pairs, year=BAKEOFF_YEAR, base_col="adj_v8", horizon="5")

    result: dict[str, object] = {"created_at": started.astimezone().isoformat(timespec="seconds"), "bakeoff": bakeoff, "years": {}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    for horizon in HORIZONS:
        log(f"=== horizon={horizon}分: v9-equivalentを年ごとに再生成 ===")
        momentum_frame = load_momentum_frame(data_path, pred_path)
        v9_lookup = build_v9_lookup(momentum_frame, horizon)
        for year in (*EVAL_YEARS, *REFERENCE_YEARS):
            log(f"--- horizon={horizon} year={year} ---")
            yc = year_comparison(pairs, horse_frame, v9_lookup, year, horizon)
            key = f"h{horizon}_{year}"
            result["years"][key] = {"year": year, "horizon": horizon, "test_races": yc["test_races"],
                                    "metrics": yc["metrics"], "paired_diffs": yc["paired_diffs"], "skipped": yc["skipped"]}
            Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
            parts = []
            for name in ("A_V8_PL", "B_V9_PL", "C_V8_TOP2_PL", "D_V9_TOP2_PL"):
                if name in yc["metrics"]:
                    m = yc["metrics"][name]
                    alpha_note = f"(alpha={m['alpha']})" if "alpha" in m else ""
                    parts.append(f"{name}={m['race_logloss']:.4f}{alpha_note}")
                elif name in yc["skipped"]:
                    parts.append(f"{name}=skipped")
            log(f"{key}: " + " ".join(parts))

    log("=== 偽薬・陽性対照（2023年・5分） ===")
    placebo = fit_placebo(horse_frame, pairs, 2023, base_col="adj_v8", horizon="5")
    leak = fit_positive_control(horse_frame, pairs, 2023, base_col="adj_v8", horizon="5")
    market_2023 = placebo["test"]["q_um"].to_numpy()
    result["leak_controls"] = {
        "placebo_delta_vs_market": compare_to_market(placebo["test"], placebo["p"], market_2023)["delta_race_logloss"],
        "positive_control_delta_vs_market": compare_to_market(leak["test"], leak["p"], market_2023)["delta_race_logloss"],
        "reading": "偽薬は市場より明確には良くならない、陽性対照は大幅に良くなるはず"}
    result["elapsed_min"] = round((datetime.now() - started).total_seconds() / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連Top2残差研究（strict nested walk-forward）。本番には一切触れない")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    p.add_argument("--predictions", default="data/snapshots/market_edge_predictions.pkl")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren_top2_latent_research.json")
    args = p.parse_args(argv)
    run_all(args.data, args.predictions, args.cache, db.DEFAULT_DB_PATH, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
