"""脚質ペアの同時好走相関の診断。**historical research のみ。本番には一切触れない。**

`umaren_top2_latent.py`（Top2 horse residual）とは別の仮説。逃げ×逃げ・差し×差し のような同じ脚質の2頭が、
現行V8-PL（`pair_probability`）の独立的な予測より多く／少なく同時に1・2着へ来ていないかを、まず記述分析（モデル
を作らない）で確認し、V8-PL・単勝AI勝率・市場人気を統制しても残るかを見る。一貫した相関が確認できた場合だけ、
既存の確率（V8-PL または Top2-PL）の後段に小さなペア相関残差を足す候補（E）を作る。

想定ペース（slow/mid/high）は `race_expected_pace_score`（出走馬の"直近5走の脚質割合"から作る、予測時点で
既知の値。結果ラップは一切使わない。`production_features_v5.py` で確認済み）を、開発年(2019-2021)だけで決めた
固定の3分位境界で区分する（評価年のデータで境界を決め直すことは絶対にしない）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

from keiba_ai.umaren_runner import FLOOR, compare_to_market, paired_bootstrap, probability_metrics, race_log_loss
from keiba_ai.umaren_style_data import STYLE_LABELS, all_style_pair_labels, bucket_pace, classify_style_pair, fit_pace_bucket_edges

DEV_YEARS: tuple[int, ...] = (2019, 2020, 2021)
FORMAL_YEARS: tuple[int, ...] = (2022, 2023, 2024)
REFERENCE_YEARS: tuple[int, ...] = (2025, 2026)
_STYLE_POS = {label: i for i, label in enumerate(STYLE_LABELS)}
# §2で明示された「特に確認」する(想定ペース, 脚質ペア)の組合せ。事前に固定（結果を見て追加しない）
HIGHLIGHTED_PACE_STYLE_COMBOS: tuple[tuple[str, str], ...] = (
    ("slow", "逃げ×逃げ"), ("slow", "逃げ×先行"), ("slow", "先行×先行"),
    ("high", "差し×差し"), ("high", "差し×追込"), ("high", "追込×追込"),
)
SAME_STYLE_COUNT_BUCKETS = [-np.inf, 3, np.inf]
SAME_STYLE_COUNT_LABELS = ["2-3頭", "4頭以上"]


# ---------------------------------------------------------------------------------------------------------
# 脚質・ペース特徴をペア表へ付与する
# ---------------------------------------------------------------------------------------------------------


def race_style_counts(style_lookup: pd.DataFrame) -> pd.DataFrame:
    """レースごとの脚質別頭数（逃げ/先行/差し/追込）。"""
    counts = style_lookup.pivot_table(index="race_id", columns="horse_style_main", aggfunc="size", fill_value=0)
    for label in STYLE_LABELS:
        if label not in counts.columns:
            counts[label] = 0
    counts = counts[list(STYLE_LABELS)].rename(columns={label: f"count_{label}" for label in STYLE_LABELS})
    return counts.reset_index()


def add_style_pair_features(pairs: pd.DataFrame, style_lookup: pd.DataFrame, pace_edges: tuple[float, float] | None = None,
                            pace_col: str = "race_expected_pace_score") -> pd.DataFrame:
    """pairsに style_a/style_b/style_pair/same_style/style_distance/pace_bucket/same_style_countを付与する。"""
    lookup = style_lookup.set_index(["race_id", "num"])["horse_style_main"]
    out = pairs.copy()
    out["style_a"] = lookup.reindex(pd.MultiIndex.from_arrays([out["race_id"], out["a"]])).to_numpy()
    out["style_b"] = lookup.reindex(pd.MultiIndex.from_arrays([out["race_id"], out["b"]])).to_numpy()
    out["style_pair"] = classify_style_pair(out["style_a"], out["style_b"]).to_numpy()
    out["same_style"] = (out["style_a"] == out["style_b"]) & out["style_a"].isin(STYLE_LABELS)

    known = out["style_a"].map(_STYLE_POS), out["style_b"].map(_STYLE_POS)
    out["style_distance"] = np.abs(known[0].to_numpy(dtype=float) - known[1].to_numpy(dtype=float))

    counts = race_style_counts(style_lookup)
    out = out.merge(counts, on="race_id", how="left")

    def count_of(style_series: pd.Series) -> np.ndarray:
        arr = np.zeros(len(out))
        for label in STYLE_LABELS:
            mask = (style_series == label).to_numpy()
            arr[mask] = out.loc[mask, f"count_{label}"].to_numpy()
        return arr

    out["count_style_a"], out["count_style_b"] = count_of(out["style_a"]), count_of(out["style_b"])
    out["same_style_count"] = np.where(out["same_style"], out["count_style_a"],
                                       out["count_style_a"] + out["count_style_b"])

    if pace_edges is None:
        pace_edges = fit_pace_bucket_edges(pairs, DEV_YEARS, pace_col)
    out["pace_bucket"] = bucket_pace(out[pace_col], pace_edges).astype(object)
    out.attrs["pace_edges"] = pace_edges
    return out


# ---------------------------------------------------------------------------------------------------------
# Part 1/2/3: 記述分析（モデルを作らない）
# ---------------------------------------------------------------------------------------------------------


def _describe_group(part: pd.DataFrame, prob_col: str) -> dict[str, object]:
    n = len(part)
    if n == 0:
        return {"n": 0}
    hit, p = part["hit"].to_numpy(dtype=float), part[prob_col].to_numpy(dtype=float)
    expected = float(p.sum())
    actual = float(hit.sum())
    return {"n": int(n), "n_races": int(part["race_id"].nunique()), "pl_predicted_mean": float(p.mean()),
           "expected_hits": expected, "actual_hits": actual,
           "actual_over_expected": (actual / expected) if expected > 0 else None,
           "calibration_gap": float(hit.mean() - p.mean())}


def descriptive_by_style_pair(pairs_ws: pd.DataFrame, prob_col: str = "pair_probability") -> dict[str, dict]:
    """Part 1: 脚質ペアごとの pair数・PL予測平均・期待/実際のhit数・calibration差。"""
    return {label: _describe_group(pairs_ws[pairs_ws["style_pair"] == label], prob_col) for label in all_style_pair_labels()}


def descriptive_by_style_pair_and_pace(pairs_ws: pd.DataFrame, prob_col: str = "pair_probability") -> dict[str, dict]:
    """Part 2: (想定ペース, 脚質ペア) ごとの同じ集計。"""
    out = {}
    for pace in ("slow", "mid", "high"):
        for style in all_style_pair_labels():
            key = f"{pace}__{style}"
            part = pairs_ws[(pairs_ws["pace_bucket"] == pace) & (pairs_ws["style_pair"] == style)]
            out[key] = _describe_group(part, prob_col)
    return out


def highlighted_pace_style_table(pairs_ws: pd.DataFrame, prob_col: str = "pair_probability") -> dict[str, dict]:
    """§2で名指しされた6組合せだけを取り出した表（見落とし防止用）。"""
    out = {}
    for pace, style in HIGHLIGHTED_PACE_STYLE_COMBOS:
        part = pairs_ws[(pairs_ws["pace_bucket"] == pace) & (pairs_ws["style_pair"] == style)]
        out[f"{pace}__{style}"] = _describe_group(part, prob_col)
    return out


def same_style_count_table(pairs_ws: pd.DataFrame, prob_col: str = "pair_probability") -> dict[str, dict]:
    """Part 3: 「同じ脚質のペア」を、その脚質の頭数帯（2-3頭 / 4頭以上）で分ける。"""
    same = pairs_ws[pairs_ws["same_style"]].copy()
    same["count_bucket"] = pd.cut(same["same_style_count"], SAME_STYLE_COUNT_BUCKETS, labels=SAME_STYLE_COUNT_LABELS)
    out = {}
    for style in STYLE_LABELS:
        style_label = f"{style}×{style}"
        for bucket in SAME_STYLE_COUNT_LABELS:
            part = same[(same["style_pair"] == style_label) & (same["count_bucket"] == bucket)]
            out[f"{style_label}__{bucket}"] = _describe_group(part, prob_col)
    return out


# ---------------------------------------------------------------------------------------------------------
# Part 4: 強さ（V8-PL・市場）を統制しても残るか
# ---------------------------------------------------------------------------------------------------------


def strength_controlled_regression(pairs_ws: pd.DataFrame, prob_col: str = "pair_probability",
                                   highlighted: tuple[tuple[str, str], ...] = HIGHLIGHTED_PACE_STYLE_COMBOS) -> dict[str, object]:
    """hit ~ log(pair_probability) + log(市場pair確率) + same_style_count + [注目組合せのダミー] のロジスティック回帰。
    脚質ダミー群を含むモデルと含まないモデルを尤度比検定(LR test)で比べる（単純な実的中率比較だけで判断しない。§4）。
    ダミーは§2で名指しされた6組合せだけに絞る（モデルを爆発させない）。"""
    df = pairs_ws.dropna(subset=[prob_col, "q_um", "style_pair", "pace_bucket", "same_style_count"]).copy()
    df = df[(df[prob_col] > 0) & (df["q_um"] > 0)]
    df["log_p"] = np.log(np.clip(df[prob_col].to_numpy(dtype=float), FLOOR, 1))
    df["log_q"] = np.log(np.clip(df["q_um"].to_numpy(dtype=float), FLOOR, 1))
    flag_cols = []
    for pace, style in highlighted:
        name = f"flag_{pace}__{style}"
        df[name] = ((df["pace_bucket"] == pace) & (df["style_pair"] == style)).astype(float)
        flag_cols.append(name)
    base_cols = ["log_p", "log_q", "same_style_count"]
    y = df["hit"].to_numpy(dtype=int)
    x_restricted = df[base_cols].to_numpy(dtype=float)
    x_full = df[base_cols + flag_cols].to_numpy(dtype=float)

    m_restricted = LogisticRegression(max_iter=500).fit(x_restricted, y)
    m_full = LogisticRegression(max_iter=500).fit(x_full, y)

    def loglik(model: LogisticRegression, x: np.ndarray) -> float:
        p = np.clip(model.predict_proba(x)[:, 1], FLOOR, 1 - FLOOR)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))

    ll_r, ll_f = loglik(m_restricted, x_restricted), loglik(m_full, x_full)
    lr_stat = max(0.0, 2 * (ll_f - ll_r))
    p_value = float(chi2.sf(lr_stat, df=len(flag_cols)))
    coefs = {name: float(c) for name, c in zip(flag_cols, m_full.coef_[0][len(base_cols):])}
    return {"n": int(len(df)), "loglik_restricted": ll_r, "loglik_full": ll_f, "lr_stat": float(lr_stat),
           "degrees_of_freedom": len(flag_cols), "p_value": p_value, "flag_coefficients": coefs,
           "reading": "p_valueが小さいほど、統制後も脚質×ペースの組合せに追加情報がある証拠"}


# ---------------------------------------------------------------------------------------------------------
# Part 5/6: 年別・レース単位bootstrap
# ---------------------------------------------------------------------------------------------------------


def race_level_bootstrap_gap(subset: pd.DataFrame, prob_col: str = "pair_probability", draws: int = 2000,
                             seed: int = 20260926) -> dict[str, object]:
    """actual_rate - expected_rate（pair_probability合計に対する実際のhit）を、レース単位でbootstrapする。
    同じレースの複数該当ペアはまとめて1つの再抽出単位にする（pairレベルの疑似独立性を避ける。§6）。"""
    agg = subset.groupby("race_id").agg(hit_sum=("hit", "sum"), p_sum=(prob_col, "sum"), n=("hit", "size"))
    n_races = len(agg)
    if n_races == 0:
        return {"n_races": 0, "n_pairs": 0}
    rng = np.random.default_rng(seed)
    hit_arr, p_arr, n_arr = agg["hit_sum"].to_numpy(float), agg["p_sum"].to_numpy(float), agg["n"].to_numpy(float)
    idx = rng.integers(0, n_races, size=(draws, n_races))
    denom = n_arr[idx].sum(axis=1)
    boot_gap = (hit_arr[idx].sum(axis=1) - p_arr[idx].sum(axis=1)) / np.maximum(denom, 1.0)
    total_n = float(n_arr.sum())
    point_gap = float(hit_arr.sum() / total_n - p_arr.sum() / total_n) if total_n > 0 else None
    return {"n_races": int(n_races), "n_pairs": int(total_n), "actual_rate": float(hit_arr.sum() / total_n) if total_n else None,
           "expected_rate": float(p_arr.sum() / total_n) if total_n else None, "gap_point": point_gap,
           "gap_ci95": [float(np.quantile(boot_gap, 0.025)), float(np.quantile(boot_gap, 0.975))]}


def year_by_year_highlighted(pairs_ws: pd.DataFrame, years: tuple[int, ...], prob_col: str = "pair_probability",
                             draws: int = 2000) -> dict[str, dict]:
    """Part 5+6: §2の6組合せについて、年ごとの記述統計 + race-level bootstrapをまとめる。
    特定年だけに出る相関は採用しない、という判断のための材料（判断そのものはこの関数の外で行う）。"""
    out: dict[str, dict] = {}
    for pace, style in HIGHLIGHTED_PACE_STYLE_COMBOS:
        key = f"{pace}__{style}"
        out[key] = {}
        for year in years:
            part = pairs_ws[(pairs_ws["year"] == year) & (pairs_ws["pace_bucket"] == pace) & (pairs_ws["style_pair"] == style)]
            out[key][str(year)] = {**_describe_group(part, prob_col), "bootstrap": race_level_bootstrap_gap(part, prob_col, draws)}
    return out


def build_flag_matrix(pairs_ws: pd.DataFrame, highlighted: tuple[tuple[str, str], ...]) -> tuple[np.ndarray, list[str]]:
    flag_cols = []
    frame = pairs_ws.copy()
    for pace, style in highlighted:
        name = f"flag_{pace}__{style}"
        frame[name] = ((frame["pace_bucket"] == pace) & (frame["style_pair"] == style)).astype(float)
        flag_cols.append(name)
    return frame[flag_cols].to_numpy(dtype=float), flag_cols


def _fit_offset_logistic(offset: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 10.0) -> np.ndarray:
    """P(y=1) = sigmoid(offset + X @ beta) の beta を最尤推定する。offset（=log(base_prob)）の係数は
    1.0に固定する（sklearnのLogisticRegressionはoffsetをサポートしないため、scipy.optimizeで直接最適化する）。
    既存の log(PL_pair) 自体は変えず、beta*interaction だけを足す、という§7の式をそのまま実装したもの。"""
    def neg_loglik(beta: np.ndarray) -> float:
        z = offset + x @ beta
        p = np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -50, 50))), FLOOR, 1 - FLOOR)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum() + 0.5 * l2 * float((beta ** 2).sum()))

    result = minimize(neg_loglik, x0=np.zeros(x.shape[1]), method="L-BFGS-B")
    return result.x


def fit_style_pair_correction(pooled_pairs_ws: pd.DataFrame, year: int, *, base_prob_col: str = "pair_probability",
                              highlighted: tuple[tuple[str, str], ...] = HIGHLIGHTED_PACE_STYLE_COMBOS,
                              first_year: int = 2022) -> dict[str, object]:
    """候補E: log(pair_weight) = log(base_prob) + beta・flags のペア単位残差。§7/§8。

    pooled_pairs_ws は複数年ぶんの候補確率(base_prob_col。候補A=V8-PL、または勝った方のTop2-PL)を含む、
    add_style_pair_features 済みのペア表。学習=[first_year, year-1]・評価=year（単純な1段split。
    ロジスティック回帰には木の本数のような早期終了パラメータが無く、2段nestedにする実益が薄いための簡略化）。
    正規化は「レース内で合計1になるよう割るだけ」（既にペア確率なのでPLの再構成は不要。§8）。"""
    y_of = pooled_pairs_ws["year"].to_numpy()
    train = pooled_pairs_ws[(y_of >= first_year) & (y_of <= year - 1)].dropna(
        subset=[base_prob_col, "style_pair", "pace_bucket", "same_style_count"])
    test = pooled_pairs_ws[y_of == year].dropna(subset=[base_prob_col, "style_pair", "pace_bucket", "same_style_count"])
    if len(train) == 0:
        raise ValueError(f"year={year}: 候補Eの学習データが空です(first_year={first_year})。"
                         f"pair_probability自体が{first_year}年からしか無いための制約（§17類似の既知の制約）。")

    x_train, flag_cols = build_flag_matrix(train, highlighted)
    offset_train = np.log(np.clip(train[base_prob_col].to_numpy(dtype=float), FLOOR, 1))
    beta = _fit_offset_logistic(offset_train, x_train, train["hit"].to_numpy(dtype=float))

    x_test, _ = build_flag_matrix(test, highlighted)
    offset_test = np.log(np.clip(test[base_prob_col].to_numpy(dtype=float), FLOOR, 1))
    log_weight = offset_test + x_test @ beta
    race = test["race_id"].to_numpy()
    top = pd.Series(log_weight).groupby(race).transform("max").to_numpy()
    raw = np.exp(log_weight - top)
    p_e = raw / pd.Series(raw).groupby(race).transform("sum").to_numpy()
    return {"p": p_e, "test": test, "beta": dict(zip(flag_cols, beta.tolist())), "train_years": f"{first_year}-{year - 1}",
           "train_n": int(len(train))}


def compare_a_b_c(pairs_a: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, e_fit: dict[str, object]) -> dict[str, object]:
    """§9: A(V8-PL) / B(Top2-PL) / C(B+style補正) を、testの行が全て揃っている前提で比べる。
    p_a・p_bはpairs_aと同じ行順、e_fit["test"]はpairs_aのサブセット（fit_style_pair_correctionの評価年分）。"""
    test_e, p_c = e_fit["test"], e_fit["p"]
    idx = test_e.index
    p_a_sub, p_b_sub = pd.Series(p_a, index=pairs_a.index).loc[idx].to_numpy(), pd.Series(p_b, index=pairs_a.index).loc[idx].to_numpy()
    market = test_e["q_um"].to_numpy()

    def block(p: np.ndarray) -> dict[str, object]:
        m = probability_metrics(test_e, p)
        m["vs_market"] = compare_to_market(test_e, p, market)
        return m

    race, hit = test_e["race_id"].to_numpy(), test_e["hit"].to_numpy(dtype=float)
    diff_c_minus_b = paired_bootstrap(race_log_loss(race, p_c, hit) - race_log_loss(race, p_b_sub, hit))
    diff_c_minus_a = paired_bootstrap(race_log_loss(race, p_c, hit) - race_log_loss(race, p_a_sub, hit))
    return {"A_V8_PL": block(p_a_sub), "B_Top2_PL": block(p_b_sub), "C_Top2_PL_plus_style": block(p_c),
           "C_minus_B": diff_c_minus_b, "C_minus_A": diff_c_minus_a, "beta": e_fit["beta"], "train_years": e_fit["train_years"]}


def consistency_verdict(year_table: dict[str, dict], years: tuple[int, ...], min_n_races: int = 30) -> dict[str, object]:
    """§10成功条件の一次判定: 各組合せについて、対象formal年すべてでサンプルが十分か・calibration_gapの符号が
    一貫しているか・bootstrap CIが0を除外する年がいくつあるかを機械的に集計する。最終採否はこの結果を見て人が判断する
    材料であり、ここで自動採用はしない。"""
    out = {}
    for key, per_year in year_table.items():
        signs, ci_excludes_zero_favorable = [], 0
        enough_years = 0
        for year in years:
            row = per_year.get(str(year), {})
            if row.get("n", 0) < min_n_races:
                continue
            enough_years += 1
            gap = row.get("calibration_gap")
            if gap is not None:
                signs.append(np.sign(gap))
            boot = row.get("bootstrap", {})
            ci = boot.get("gap_ci95")
            if ci and ci[0] > 0:
                ci_excludes_zero_favorable += 1
        consistent_sign = len(signs) > 0 and len(set(signs)) == 1
        out[key] = {"years_with_enough_data": enough_years, "consistent_sign": bool(consistent_sign),
                   "years_ci_excludes_zero_favorable": ci_excludes_zero_favorable,
                   "meets_all_formal_years": enough_years == len(years) and consistent_sign}
    return out
