"""馬連V3: 30倍/EV1.00周辺の local threshold sweep（25セル固定grid）と、高EV帯honesty診断。
**historical research のみ。本番（単勝v8・v9 shadow・run-timepoints・Cloudflare・dashboard・馬連forward・WIN5・
production prediction・現行馬連PL・PROJECTED-V3）には一切触れない。**

固定する戦略仕様（全candidate共通）: 5分前snapshot・PROJECTED-V3（現行PL、無変更）・predicted_final_odds使用・
EV_projected使用・EV降順・最大5点・1点100円均等・候補0なら見送り・race filterなし・Kellyなし。

**最重要: forward holdout隔離。** 2026-09-25以降（今日2026-09-26を含む）は true forward holdout。
`enforce_no_forward_holdout` が `pairs_cache.pkl` を読んだ直後に、race_id の日付が2026-09-25以降の行を
完全に取り除く（以後どの関数にもそれらの行は渡らない）。閾値選択・candidate ranking・plateau判定・
EV ceiling判断・rule選択のいずれにも、2026-09-25以降の結果・払戻・着順・確定オッズを一切使わない。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from keiba_ai.umaren_runner import log
from keiba_ai.umaren_v3_30x import (MAX_POINTS, PRIMARY_EV_THRESHOLD, PRIMARY_ODDS_CAP, _odds_error_block, bets_from_selection,
                                    build_year_frame, evaluate_strategy, outlier_dependence, select_candidates)

# ---------------------------------------------------------------------------------------------------------
# 最重要: forward holdout ガード（事前固定。以後変更しない）
# ---------------------------------------------------------------------------------------------------------

FORWARD_HOLDOUT_CUTOFF = "20260925"   # この日付(YYYYMMDD)以降は true forward holdout。閾値選択に絶対に使わない


def enforce_no_forward_holdout(pairs: pd.DataFrame) -> pd.DataFrame:
    """race_id の先頭8桁（YYYYMMDD）が FORWARD_HOLDOUT_CUTOFF 以降の行を完全に除去する。
    この関数を通していない pairs を他のどの関数にも渡してはいけない（run_all はここだけでロードする）。"""
    race_date = pairs["race_id"].astype(str).str[:8]
    kept = pairs[race_date < FORWARD_HOLDOUT_CUTOFF].reset_index(drop=True)
    dropped = int(len(pairs) - len(kept))
    if dropped:
        log(f"forward holdout ガード: race_id >= {FORWARD_HOLDOUT_CUTOFF} の {dropped} 行を除外しました（true forward holdout）。")
    return kept


def load_pairs_holdout_safe(pairs_cache: str = "data/umaren/pairs_cache.pkl") -> pd.DataFrame:
    pairs, _ = pd.read_pickle(pairs_cache)
    return enforce_no_forward_holdout(pairs)


# ---------------------------------------------------------------------------------------------------------
# 事前固定（結果を見てから変えない）
# ---------------------------------------------------------------------------------------------------------

DEV_YEARS: tuple[int, ...] = (2022, 2023, 2024)     # historical development / robustness mapping（複数研究で既に参照済み）
REFERENCE_YEARS: tuple[int, ...] = (2025, 2026)     # historical reference（2026は cutoff により自動的に 09-24 以前だけになる）
ALL_YEARS: tuple[int, ...] = (*DEV_YEARS, *REFERENCE_YEARS)
ODDS_CAP_GRID: tuple[float, ...] = (24.0, 27.0, 30.0, 33.0, 36.0)
EV_MIN_GRID: tuple[float, ...] = (0.98, 1.00, 1.02, 1.04, 1.06)
GRID: tuple[dict[str, float], ...] = tuple({"odds_cap": c, "ev_threshold": e} for c in ODDS_CAP_GRID for e in EV_MIN_GRID)
assert len(GRID) == 25
PRIMARY: dict[str, float] = {"odds_cap": PRIMARY_ODDS_CAP, "ev_threshold": PRIMARY_EV_THRESHOLD}
GRID_BOOTSTRAP_DRAWS = 2000          # 25セル×複数年ぶん回すため、セル単位はこれで固定
PROMISING_BOOTSTRAP_DRAWS = 5000     # 有望candidateだけ、primaryとのpaired比較でこちらを使う（§9）
EV_BIN_EDGES = [0.98, 1.00, 1.05, 1.10, 1.20, 1.50, np.inf]
EV_BIN_LABELS = ("A_0.98-1.00", "B_1.00-1.05", "C_1.05-1.10", "D_1.10-1.20", "E_1.20-1.50", "F_1.50+")
HIGH_EV_LABEL, LOW_EV_LABEL = "E_1.20-1.50", "B_1.00-1.05"   # §13の比較対象（1.50+はサンプルが薄いためEを主に使う）
EV_CEILING_MIN_SAMPLE_PER_YEAR = 100    # §16条件4（事前固定）


def cell_key(odds_cap: float, ev_threshold: float) -> str:
    return f"{int(odds_cap)}x_ev{ev_threshold:.2f}"


# ---------------------------------------------------------------------------------------------------------
# データ（既存Bモデルを再学習せず、年ごとの strict nested walk-forward 出力を再現する）
# ---------------------------------------------------------------------------------------------------------


def build_frames_by_year(pairs: pd.DataFrame, years: tuple[int, ...] = ALL_YEARS) -> dict[int, pd.DataFrame]:
    """pairs は enforce_no_forward_holdout 済みであること（呼び出し側の責任。run_all はここを必ず経由する）。"""
    out = {}
    for year in years:
        log(f"B相当の再現（再学習ではない）: {year}年…")
        out[year] = build_year_frame(pairs, year)
    return out


def pooled(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...]) -> pd.DataFrame:
    return pd.concat([frames_by_year[y] for y in years if y in frames_by_year], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------
# paired bootstrap（race-level。candidate と primary の ROI 差）
# ---------------------------------------------------------------------------------------------------------


def _per_race_cost_payout(frame: pd.DataFrame, target_races: np.ndarray, odds_cap: float, ev_threshold: float) -> pd.DataFrame:
    selected = select_candidates(frame, odds_cap=odds_cap, ev_threshold=ev_threshold, max_points=MAX_POINTS)
    bets = bets_from_selection(selected)
    if bets.empty:
        return pd.DataFrame({"cost": 0.0, "payout": 0.0}, index=target_races)
    per_race = bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum"))
    return per_race.reindex(target_races, fill_value=0.0)


def paired_bootstrap_roi(frame: pd.DataFrame, params_a: dict[str, float], params_b: dict[str, float],
                         draws: int = PROMISING_BOOTSTRAP_DRAWS, seed: int = 20260926) -> dict[str, object]:
    """race-level paired bootstrap（要件9・25.6）。a=候補・b=primary。"""
    target_races = frame["race_id"].unique()
    a = _per_race_cost_payout(frame, target_races, **params_a)
    b = _per_race_cost_payout(frame, target_races, **params_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(target_races), size=(draws, len(target_races)))
    ca, pa = a["cost"].to_numpy()[idx], a["payout"].to_numpy()[idx]
    cb, pb = b["cost"].to_numpy()[idx], b["payout"].to_numpy()[idx]
    sum_ca, sum_cb = ca.sum(axis=1), cb.sum(axis=1)
    roi_a = np.where(sum_ca > 0, pa.sum(axis=1) / np.where(sum_ca == 0, np.nan, sum_ca) * 100, np.nan)
    roi_b = np.where(sum_cb > 0, pb.sum(axis=1) / np.where(sum_cb == 0, np.nan, sum_cb) * 100, np.nan)
    diff = roi_a - roi_b
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return {"n_valid_draws": 0}
    return {"candidate": cell_key(**params_a), "reference": cell_key(**params_b), "n_valid_draws": int(len(diff)),
           "mean": float(diff.mean()), "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975))}


# ---------------------------------------------------------------------------------------------------------
# §4 基本評価 / §5 年別 / §6 外れ値依存
# ---------------------------------------------------------------------------------------------------------


def bet_count_breakdown(bets: pd.DataFrame, max_points: int = MAX_POINTS) -> dict[str, object]:
    """§19。races/ROI/hit rate を 1〜5点別に。"""
    if bets.empty:
        return {}
    per_race_points = bets.groupby("race_id")["race_id"].transform("size")
    out = {}
    for n in range(1, max_points + 1):
        sub = bets[per_race_points == n]
        if sub.empty:
            out[str(n)] = {"races": 0}
            continue
        out[str(n)] = {"races": int(sub["race_id"].nunique()), "bets": int(len(sub)),
                       "roi_pct": float(sub["payout"].sum() / sub["cost"].sum() * 100), "hit_rate_pct": float(sub["hit"].mean() * 100)}
    return out


def cell_summary(frame_pooled: pd.DataFrame, frames_by_year: dict[int, pd.DataFrame], years_for_yearly: tuple[int, ...],
                 odds_cap: float, ev_threshold: float, *, bootstrap_draws: int = GRID_BOOTSTRAP_DRAWS) -> dict[str, object]:
    """§4〜§6: 1セルぶんの基本評価・年別・外れ値依存。"""
    base = evaluate_strategy(frame_pooled, odds_cap=odds_cap, ev_threshold=ev_threshold, bootstrap_draws=bootstrap_draws)
    selected_pooled = select_candidates(frame_pooled, odds_cap=odds_cap, ev_threshold=ev_threshold, max_points=MAX_POINTS)
    bets_pooled = bets_from_selection(selected_pooled)
    yearly: dict[str, dict] = {}
    for year in years_for_yearly:
        yf = frames_by_year.get(year)
        if yf is None or yf.empty:
            yearly[str(year)] = {"bets": 0}
            continue
        ys = evaluate_strategy(yf, odds_cap=odds_cap, ev_threshold=ev_threshold, bootstrap_draws=500)
        yearly[str(year)] = {"bets": ys.get("total_points", 0), "roi_pct": ys.get("roi_pct"), "profit_yen": ys.get("profit_yen"),
                             "purchased_races": ys.get("purchased_races")}
    roi_values = [v["roi_pct"] for v in yearly.values() if v.get("roi_pct") is not None]
    out = {"odds_cap": odds_cap, "ev_threshold": ev_threshold, "cell": cell_key(odds_cap, ev_threshold), "base": base,
          "yearly": yearly, "worst_year_roi_pct": min(roi_values) if roi_values else None,
          "best_year_roi_pct": max(roi_values) if roi_values else None,
          "roi_std_across_years": float(np.std(roi_values)) if len(roi_values) > 1 else None,
          "positive_profit_years": int(sum(1 for v in yearly.values() if (v.get("profit_yen") or 0) > 0)),
          "outliers": outlier_dependence(bets_pooled), "bet_count_breakdown": bet_count_breakdown(bets_pooled)}
    return out


def run_grid(pairs: pd.DataFrame, frames_by_year: dict[int, pd.DataFrame]) -> dict[str, dict]:
    dev_pool = pooled(frames_by_year, DEV_YEARS)
    ref_pool = pooled(frames_by_year, REFERENCE_YEARS)
    result = {}
    for params in GRID:
        key = cell_key(**params)
        log(f"grid cell {key}")
        result[key] = {"development": cell_summary(dev_pool, frames_by_year, DEV_YEARS, **params),
                      "reference": cell_summary(ref_pool, frames_by_year, REFERENCE_YEARS, **params)}
    return result


# ---------------------------------------------------------------------------------------------------------
# §7 neighborhood / plateau分析、§8 heatmap
# ---------------------------------------------------------------------------------------------------------


def _grid_index(odds_cap: float, ev_threshold: float) -> tuple[int, int]:
    return ODDS_CAP_GRID.index(odds_cap), EV_MIN_GRID.index(ev_threshold)


def neighbor_stats(grid: dict[str, dict], period: str, metric: str = "roi_pct") -> dict[str, dict]:
    """§7: 上下左右＋斜めの隣接セル（5x5内）で own vs neighbor を比較する。period: 'development'|'reference'。"""
    def value(i: int, j: int) -> float | None:
        cap, ev = ODDS_CAP_GRID[i], EV_MIN_GRID[j]
        return grid[cell_key(cap, ev)][period]["base"].get(metric)

    def ci_lower(i: int, j: int) -> float | None:
        cap, ev = ODDS_CAP_GRID[i], EV_MIN_GRID[j]
        ci = grid[cell_key(cap, ev)][period]["base"].get("roi_ci95")
        return ci[0] if ci else None

    out = {}
    for params in GRID:
        i, j = _grid_index(params["odds_cap"], params["ev_threshold"])
        neighbors = [(i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if not (di == 0 and dj == 0)]
        neighbors = [(ni, nj) for ni, nj in neighbors if 0 <= ni < len(ODDS_CAP_GRID) and 0 <= nj < len(EV_MIN_GRID)]
        nvals = [v for v in (value(ni, nj) for ni, nj in neighbors) if v is not None]
        ncis = [v for v in (ci_lower(ni, nj) for ni, nj in neighbors) if v is not None]
        own = value(i, j)
        out[cell_key(**params)] = {
            "own_roi": own, "n_neighbors": len(nvals), "neighbor_mean_roi": float(np.mean(nvals)) if nvals else None,
            "neighbor_min_roi": float(np.min(nvals)) if nvals else None, "neighbor_roi_std": float(np.std(nvals)) if nvals else None,
            "neighbor_mean_ci_lower": float(np.mean(ncis)) if ncis else None,
            "own_minus_neighbor_mean": (own - float(np.mean(nvals))) if own is not None and nvals else None,
            "classification": _classify_peak_or_plateau(own, nvals)}
    return out


def _classify_peak_or_plateau(own: float | None, neighbors: list[float]) -> str:
    if own is None or not neighbors:
        return "insufficient_data"
    gap = own - float(np.mean(neighbors))
    spread = float(np.std(neighbors))
    if gap > 5.0 and gap > 2 * max(spread, 1e-9):
        return "peak_isolated(overfit_risk)"
    if abs(gap) <= 3.0 and spread <= 6.0:
        return "plateau"
    return "mixed"


def heatmap_matrices(grid: dict[str, dict], period: str) -> dict[str, list[list[float | None]]]:
    """§8: A pooled ROI / B CI lower / C worst-year ROI / D max losing streak / E max drawdown / F top5 payout share / G neighbor mean ROI。
    行=odds_cap（昇順）・列=ev_threshold（昇順）。"""
    neigh = neighbor_stats(grid, period)

    def mat(fn) -> list[list[float | None]]:
        return [[fn(grid[cell_key(cap, ev)]) for ev in EV_MIN_GRID] for cap in ODDS_CAP_GRID]

    return {"odds_cap_rows": list(ODDS_CAP_GRID), "ev_threshold_cols": list(EV_MIN_GRID),
           "A_pooled_roi": mat(lambda c: c[period]["base"].get("roi_pct")),
           "B_ci_lower": mat(lambda c: (c[period]["base"].get("roi_ci95") or [None, None])[0]),
           "C_worst_year_roi": mat(lambda c: c[period]["worst_year_roi_pct"]),
           "D_max_losing_streak": mat(lambda c: c[period]["base"].get("max_losing_streak_races")),
           "E_max_drawdown_proxy_roi_drop_top10": mat(lambda c: c[period]["base"].get("roi_drop_top10")),
           "F_top5_payout_share_pct": mat(lambda c: c[period]["outliers"].get("top5_share_of_payout_pct")),
           "G_neighbor_mean_roi": [[neigh[cell_key(cap, ev)]["neighbor_mean_roi"] for ev in EV_MIN_GRID] for cap in ODDS_CAP_GRID]}


# ---------------------------------------------------------------------------------------------------------
# §9 現行30/1.00との比較
# ---------------------------------------------------------------------------------------------------------


def compare_to_primary(grid: dict[str, dict], period: str) -> dict[str, dict]:
    primary = grid[cell_key(**PRIMARY)][period]
    out = {}
    for params in GRID:
        key = cell_key(**params)
        if key == cell_key(**PRIMARY):
            continue
        c = grid[key][period]
        out[key] = {"roi_diff_pt": _sub(c["base"].get("roi_pct"), primary["base"].get("roi_pct")),
                   "worst_year_roi_diff_pt": _sub(c["worst_year_roi_pct"], primary["worst_year_roi_pct"]),
                   "ci_lower_diff_pt": _sub((c["base"].get("roi_ci95") or [None])[0], (primary["base"].get("roi_ci95") or [None])[0]),
                   "max_drawdown_proxy_diff": _sub(c["base"].get("roi_drop_top10"), primary["base"].get("roi_drop_top10")),
                   "losing_streak_diff": _sub(c["base"].get("max_losing_streak_races"), primary["base"].get("max_losing_streak_races")),
                   "top5_dependence_diff_pt": _sub(c["outliers"].get("top5_share_of_payout_pct"), primary["outliers"].get("top5_share_of_payout_pct")),
                   "bet_count_diff": _sub(c["base"].get("total_points"), primary["base"].get("total_points"))}
    return out


def _sub(a: float | None, b: float | None) -> float | None:
    return (a - b) if a is not None and b is not None else None


def promising_candidates(grid: dict[str, dict], *, min_dev_roi_gain_pt: float = 1.5) -> list[dict[str, float]]:
    """有望candidateの機械抽出（§9のpaired bootstrapを回す対象を絞るためだけ。採否そのものはこれで決めない）。
    development pooled ROIがprimaryよりmin_dev_roi_gain_pt以上高いセルだけを対象にする（結果を見て閾値を変えない）。"""
    primary_roi = grid[cell_key(**PRIMARY)]["development"]["base"].get("roi_pct")
    out = []
    for params in GRID:
        key = cell_key(**params)
        if key == cell_key(**PRIMARY):
            continue
        roi = grid[key]["development"]["base"].get("roi_pct")
        if roi is not None and primary_roi is not None and roi - primary_roi >= min_dev_roi_gain_pt:
            out.append(params)
    return out


# ---------------------------------------------------------------------------------------------------------
# §10〜§14 HIGH-EV HONESTY DIAGNOSTIC
# ---------------------------------------------------------------------------------------------------------


def ev_bin_table(frame: pd.DataFrame, odds_cap: float, ev_threshold: float) -> list[dict[str, object]]:
    """§10・§11: 購入対象（odds_cap・ev_thresholdで選ばれた組）を EV_projected の6binへ分解。"""
    selected = select_candidates(frame, odds_cap=odds_cap, ev_threshold=ev_threshold, max_points=MAX_POINTS)
    if selected.empty:
        return []
    band = pd.cut(selected["ev_projected"], EV_BIN_EDGES, labels=EV_BIN_LABELS, include_lowest=True)
    rows = []
    for label in EV_BIN_LABELS:
        part = selected[band == label]
        if part.empty:
            continue
        realized = part["hit"] * part["odds_final"].fillna(0)
        ev_mean = float(part["ev_projected"].mean())
        realized_mean = float(realized.mean())
        winners = part[part["hit"] == 1]
        err = _odds_error_block(part)
        rows.append({"bin": label, "bets": int(len(part)), "hits": int(part["hit"].sum()), "predicted_ev_mean": ev_mean,
                    "actual_return_per_yen": realized_mean, "actual_over_predicted_ev": (realized_mean / ev_mean) if ev_mean > 0 else None,
                    "roi_pct": float(realized.sum() / len(part) * 100), "payout_share_pct": None,
                    "winner_predicted_final_odds_mean": float(winners["predicted_final_odds"].mean()) if len(winners) else None,
                    "final_odds_log_mae": err.get("log_mae"), "n_for_odds_error": err.get("n")})
    total_payout = float((selected["hit"] * selected["odds_final"].fillna(0)).sum())
    for row in rows:
        part = selected[band == row["bin"]]
        pay = float((part["hit"] * part["odds_final"].fillna(0)).sum())
        row["payout_share_pct"] = float(pay / total_payout * 100) if total_payout > 0 else None
    return rows


def ev_bin_year_table(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...], odds_cap: float,
                      ev_threshold: float) -> dict[str, list[dict]]:
    return {str(y): ev_bin_table(frames_by_year[y], odds_cap, ev_threshold) for y in years if y in frames_by_year}


def ev_honesty_monotonicity(bin_table: list[dict[str, object]]) -> dict[str, object]:
    """§12: predicted EVが高いbinほどactual returnも高いか（本来期待される単調性）。"""
    rows = [r for r in bin_table if r.get("bets", 0) >= 20]
    if len(rows) < 3:
        return {"n_bins": len(rows), "spearman": None, "monotonic": None}
    order = list(range(len(rows)))
    actual = [r["actual_return_per_yen"] for r in rows]
    rho = spearmanr(order, actual).statistic
    # calibration slope相当: predicted EVの差分に対するactual returnの差分の回帰係数
    pred = np.array([r["predicted_ev_mean"] for r in rows])
    act = np.array(actual)
    slope = float(np.polyfit(pred, act, 1)[0]) if len(pred) >= 2 and np.std(pred) > 0 else None
    monotonic = all(actual[i] <= actual[i + 1] + 1e-9 for i in range(len(actual) - 1))
    return {"n_bins": len(rows), "bins": [r["bin"] for r in rows], "actual_return_by_bin": actual, "spearman": float(rho) if rho is not None else None,
           "calibration_slope": slope, "monotonic_nondecreasing": bool(monotonic)}


def high_ev_breakdown(frame: pd.DataFrame, odds_cap: float, ev_threshold: float) -> dict[str, object]:
    """§13: EV>=1.20（bin E+F）と EV 1.00-1.05（bin B）で、確率・市場・オッズ誤差・人気帯を比べる。"""
    selected = select_candidates(frame, odds_cap=odds_cap, ev_threshold=ev_threshold, max_points=MAX_POINTS)
    if selected.empty:
        return {}
    band = pd.cut(selected["ev_projected"], EV_BIN_EDGES, labels=EV_BIN_LABELS, include_lowest=True)
    high = selected[band.isin(["E_1.20-1.50", "F_1.50+"])]
    low = selected[band == LOW_EV_LABEL]
    out = {}
    for label, part in (("high_ev_1.20+", high), ("low_ev_1.00-1.05", low)):
        if part.empty:
            out[label] = {"n": 0}
            continue
        p, hit = part["pair_probability"].to_numpy(), part["hit"].to_numpy(dtype=float)
        edge = np.log(np.clip(p, 1e-12, 1) / part["q_um"].to_numpy())
        err = _odds_error_block(part)
        out[label] = {"n": int(len(part)), "pair_probability_mean": float(p.mean()), "actual_hit_rate": float(hit.mean()),
                     "calibration_gap_prob_vs_hit": float(hit.mean() - p.mean()), "market_probability_mean": float(part["q_um"].mean()),
                     "ai_market_edge_log_mean": float(edge.mean()), "predicted_final_odds_mean": float(part["predicted_final_odds"].mean()),
                     "actual_final_odds_mean": float(part["odds_final"].mean()), "final_odds_log_mae": err.get("log_mae"),
                     "final_odds_predicted_over_actual_mean": err.get("predicted_over_actual_mean"),
                     "current_to_final_drift_mean": float((part["odds_final"] / part["odds5"]).mean()),
                     "avg_realized_payout_when_hit": float((part[part["hit"] == 1]["odds_final"] * 100).mean()) if part["hit"].sum() else None,
                     "avg_ev_rank": float(part["ev_rank"].mean()), "avg_um_rank_in_race": float(part["um_rank_in_race"].mean())}
    if out.get("high_ev_1.20+", {}).get("n") and out.get("low_ev_1.00-1.05", {}).get("n"):
        h, low_ = out["high_ev_1.20+"], out["low_ev_1.00-1.05"]
        out["diagnosis"] = {
            "probability_overestimation": bool(h["calibration_gap_prob_vs_hit"] < low_["calibration_gap_prob_vs_hit"] - 0.005),
            "odds_overprediction": bool(h["final_odds_predicted_over_actual_mean"] and low_["final_odds_predicted_over_actual_mean"]
                                        and h["final_odds_predicted_over_actual_mean"] > low_["final_odds_predicted_over_actual_mean"] + 0.03),
            "note": "probability_overestimation=Aの勝率過大評価／odds_overprediction=Bの最終オッズ過大予測／両方Trueなら混合(C)／両方Falseで悪化するなら分散(D)の可能性"}
    return out


def odds_cap_ev_interaction(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...]) -> dict[str, dict]:
    """§14: 高EV帯(E+F)のactual/predicted EVが、oddsCapごとにどう変わるか（EV閾値は1.00に固定して比較）。"""
    pool = pooled(frames_by_year, years)
    out = {}
    for cap in ODDS_CAP_GRID:
        selected = select_candidates(pool, odds_cap=cap, ev_threshold=1.00, max_points=MAX_POINTS)
        if selected.empty:
            out[str(int(cap))] = {"n": 0}
            continue
        band = pd.cut(selected["ev_projected"], EV_BIN_EDGES, labels=EV_BIN_LABELS, include_lowest=True)
        high = selected[band.isin(["E_1.20-1.50", "F_1.50+"])]
        if high.empty:
            out[str(int(cap))] = {"n": 0}
            continue
        realized = float((high["hit"] * high["odds_final"].fillna(0)).mean())
        ev_mean = float(high["ev_projected"].mean())
        out[str(int(cap))] = {"n": int(len(high)), "actual_over_predicted_ev": (realized / ev_mean) if ev_mean > 0 else None}
    return out


def ev_ceiling_gate(frames_by_year: dict[int, pd.DataFrame]) -> dict[str, object]:
    """§16: EV ceiling研究へ進む価値があるかの機械判定（5条件）。今回はEV上限candidateを一切実行しない（§15・§17）。"""
    dev_years, ref_years = DEV_YEARS, REFERENCE_YEARS
    per_year_high = {}
    for y in (*dev_years, *ref_years):
        empty_row = {"n": 0, "actual_over_predicted_ev": None, "actual_over_predicted_ev_excl_top3": None}
        yf = frames_by_year.get(y)
        if yf is None or yf.empty:
            per_year_high[str(y)] = dict(empty_row)
            continue
        selected = select_candidates(yf, odds_cap=PRIMARY_ODDS_CAP, ev_threshold=1.00, max_points=MAX_POINTS)
        band = pd.cut(selected["ev_projected"], EV_BIN_EDGES, labels=EV_BIN_LABELS, include_lowest=True) if not selected.empty else None
        high = selected[band.isin(["E_1.20-1.50", "F_1.50+"])] if band is not None else selected.iloc[0:0]
        if high.empty:
            per_year_high[str(y)] = dict(empty_row)
            continue
        realized = float((high["hit"] * high["odds_final"].fillna(0)).mean())
        ev_mean = float(high["ev_projected"].mean())
        ratio = (realized / ev_mean) if ev_mean > 0 else None
        # 条件3: 上位3当たりを除いてもratioが悪いままか
        top3 = high.sort_values("odds_final", ascending=False).head(3).index
        rest = high.drop(index=top3)
        if len(rest):
            realized_ex = float((rest["hit"] * rest["odds_final"].fillna(0)).mean())
            ev_ex = float(rest["ev_projected"].mean())
            ratio_ex_top3 = (realized_ex / ev_ex) if ev_ex > 0 else None
        else:
            ratio_ex_top3 = None
        per_year_high[str(y)] = {"n": int(len(high)), "actual_over_predicted_ev": ratio, "actual_over_predicted_ev_excl_top3": ratio_ex_top3}

    dev_ratios = [per_year_high[str(y)]["actual_over_predicted_ev"] for y in dev_years]
    ref_ratios = [per_year_high[str(y)]["actual_over_predicted_ev"] for y in ref_years]
    dev_ns = [per_year_high[str(y)]["n"] for y in dev_years]
    cond1 = all(r is not None and r < 1.0 for r in dev_ratios)
    cond2 = all(r is not None and r < 1.0 for r in ref_ratios if r is not None)
    cond3 = all(per_year_high[str(y)]["actual_over_predicted_ev_excl_top3"] is not None and per_year_high[str(y)]["actual_over_predicted_ev_excl_top3"] < 1.0
               for y in dev_years)
    cond4 = all(n >= EV_CEILING_MIN_SAMPLE_PER_YEAR for n in dev_ns)
    cond5_check = odds_cap_ev_interaction(frames_by_year, dev_years).get("30", {}).get("actual_over_predicted_ev")
    cond5 = cond5_check is not None and cond5_check < 1.0
    all_pass = bool(cond1 and cond2 and cond3 and cond4 and cond5)
    return {"per_year_high_ev": per_year_high, "condition_1_dev_years_same_direction": cond1,
           "condition_2_reference_same_direction": cond2, "condition_3_not_explained_by_top3_payouts": cond3,
           "condition_4_sufficient_sample": cond4, "condition_5_reproduces_at_30x": cond5,
           "gate_passes_propose_ev_ceiling_research": all_pass,
           "note": "gateを満たしてもEV ceilingのbacktestは今回一切実行していない（§17）。人間の許可後に別研究として実施する。"}


# ---------------------------------------------------------------------------------------------------------
# §18 odds prediction accuracy by cap
# ---------------------------------------------------------------------------------------------------------


def odds_accuracy_by_cap(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...]) -> dict[str, dict]:
    pool = pooled(frames_by_year, years)
    out = {}
    for cap in ODDS_CAP_GRID:
        sub = pool[pool["predicted_final_odds"] <= cap]
        winners = sub[sub["hit"] == 1]
        out[str(int(cap))] = {"all_combo": _odds_error_block(sub), "winner_combo": _odds_error_block(winners) if len(winners) else {"n": 0}}
    return out


# ---------------------------------------------------------------------------------------------------------
# §22 candidate selection priority（機械フラグ。最終判断は人が下すための材料）
# ---------------------------------------------------------------------------------------------------------

PRIORITY_ORDER = ("neighborhood_plateau", "worst_year_roi", "ci_lower", "outlier_dependence", "drawdown_streak", "sample_size",
                  "ev_honesty", "pooled_roi")


def candidate_priority_flags(grid: dict[str, dict], neigh_dev: dict[str, dict]) -> dict[str, dict]:
    """§20/§21: 各セルについて、primaryと比べた優先順位チェックリストを機械的に埋める（真偽判定のみ。最終選択は文章で行う）。"""
    primary_key = cell_key(**PRIMARY)
    p_dev = grid[primary_key]["development"]
    out = {}
    for params in GRID:
        key = cell_key(**params)
        c_dev = grid[key]["development"]
        c_ref = grid[key]["reference"]
        n = neigh_dev[key]
        flags = {
            "1_neighborhood_is_plateau_not_isolated_peak": n["classification"] in ("plateau", "insufficient_data") if key != primary_key else True,
            "2_worst_year_roi_not_worse": (c_dev["worst_year_roi_pct"] or 0) >= (p_dev["worst_year_roi_pct"] or 0) - 1.0,
            "3_ci_lower_not_worse": ((c_dev["base"].get("roi_ci95") or [0])[0]) >= ((p_dev["base"].get("roi_ci95") or [0])[0]) - 1.0,
            "4_outlier_dependence_not_worse": (c_dev["outliers"].get("top5_share_of_payout_pct") or 0) <= (p_dev["outliers"].get("top5_share_of_payout_pct") or 100) + 3.0,
            "5_drawdown_streak_not_worse": (c_dev["base"].get("max_losing_streak_races") or 999) <= (p_dev["base"].get("max_losing_streak_races") or 0) + 5,
            "6_sufficient_sample": (c_dev["base"].get("total_points") or 0) >= 200,
            "8_pooled_roi_meaningfully_better": ((c_dev["base"].get("roi_pct") or 0) - (p_dev["base"].get("roi_pct") or 0)) >= 1.5}
        flags["reference_does_not_collapse"] = (c_ref["base"].get("roi_pct") or 0) >= (grid[primary_key]["reference"]["base"].get("roi_pct") or 0) - 3.0
        flags["all_robustness_criteria_pass"] = all(v for k, v in flags.items() if k != "8_pooled_roi_meaningfully_better")
        out[key] = flags
    return out


# ---------------------------------------------------------------------------------------------------------
# freeze準備（§23）
# ---------------------------------------------------------------------------------------------------------


def build_freeze_manifest(odds_cap: float, ev_threshold: float, *, pair_model: str = "umaren-pl-v8adj-g080-lam065-m3-v1") -> dict[str, object]:
    return {"strategy": "PROJECTED-V3", "pair_model": pair_model, "predicted_final_odds_cap": odds_cap, "ev_projected_min": ev_threshold,
           "max_bets": MAX_POINTS, "flat_stake_yen": 100, "race_filter": None, "kelly": None,
           "note": "forward candidate（『真の最適値』ではない）。実際のforward rule変更は人間への報告後に行う。",
           "prepared_at": datetime.now().astimezone().isoformat(timespec="seconds")}


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl",
           out_path: str = "models/lgbm/evaluations/umaren_v3_local_threshold_surface.json") -> dict[str, object]:
    started = datetime.now()
    log(f"forward holdout cutoff = {FORWARD_HOLDOUT_CUTOFF}（この日付以降は一切使わない）")
    pairs = load_pairs_holdout_safe(pairs_cache)
    frames_by_year = build_frames_by_year(pairs, ALL_YEARS)
    log("25セルgrid評価")
    grid = run_grid(pairs, frames_by_year)

    result: dict[str, object] = {"created_at": started.astimezone().isoformat(timespec="seconds"),
                                 "forward_holdout_cutoff": FORWARD_HOLDOUT_CUTOFF, "dev_years": list(DEV_YEARS),
                                 "reference_years": list(REFERENCE_YEARS), "grid_odds_cap": list(ODDS_CAP_GRID),
                                 "grid_ev_threshold": list(EV_MIN_GRID), "primary": PRIMARY, "grid": grid}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("§7/§8 neighborhood・heatmap")
    result["neighbor_development"] = neighbor_stats(grid, "development")
    result["neighbor_reference"] = neighbor_stats(grid, "reference")
    result["heatmap_development"] = heatmap_matrices(grid, "development")
    result["heatmap_reference"] = heatmap_matrices(grid, "reference")

    log("§9 primaryとの比較・有望candidateのpaired bootstrap")
    result["compare_to_primary_development"] = compare_to_primary(grid, "development")
    result["compare_to_primary_reference"] = compare_to_primary(grid, "reference")
    promising = promising_candidates(grid)
    result["promising_candidates"] = promising
    dev_pool, ref_pool = pooled(frames_by_year, DEV_YEARS), pooled(frames_by_year, REFERENCE_YEARS)
    result["paired_bootstrap_promising"] = {
        "development": {cell_key(**p): paired_bootstrap_roi(dev_pool, p, PRIMARY) for p in promising},
        "reference": {cell_key(**p): paired_bootstrap_roi(ref_pool, p, PRIMARY) for p in promising}}

    log("§10〜14 high-EV honesty診断")
    result["ev_bin_primary_development_pooled"] = ev_bin_table(dev_pool, **PRIMARY)
    result["ev_bin_primary_reference_pooled"] = ev_bin_table(ref_pool, **PRIMARY)
    result["ev_bin_primary_by_year"] = ev_bin_year_table(frames_by_year, (*DEV_YEARS, *REFERENCE_YEARS), **PRIMARY)
    result["ev_honesty_monotonicity_development"] = ev_honesty_monotonicity(result["ev_bin_primary_development_pooled"])
    result["ev_honesty_monotonicity_reference"] = ev_honesty_monotonicity(result["ev_bin_primary_reference_pooled"])
    result["ev_honesty_monotonicity_by_year"] = {y: ev_honesty_monotonicity(t) for y, t in result["ev_bin_primary_by_year"].items()}
    result["high_ev_breakdown_development"] = high_ev_breakdown(dev_pool, **PRIMARY)
    result["high_ev_breakdown_reference"] = high_ev_breakdown(ref_pool, **PRIMARY)
    result["odds_cap_ev_interaction_development"] = odds_cap_ev_interaction(frames_by_year, DEV_YEARS)
    result["odds_cap_ev_interaction_reference"] = odds_cap_ev_interaction(frames_by_year, REFERENCE_YEARS)
    result["ev_ceiling_gate"] = ev_ceiling_gate(frames_by_year)

    log("§18 odds prediction accuracy")
    result["odds_accuracy_by_cap_development"] = odds_accuracy_by_cap(frames_by_year, DEV_YEARS)
    result["odds_accuracy_by_cap_reference"] = odds_accuracy_by_cap(frames_by_year, REFERENCE_YEARS)

    log("§20/21 candidate priority flags")
    result["candidate_priority_flags"] = candidate_priority_flags(grid, result["neighbor_development"])

    result["elapsed_min"] = round((datetime.now() - started).total_seconds() / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連V3 local threshold surface（25セル固定grid・高EV honesty診断）")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren_v3_local_threshold_surface.json")
    args = p.parse_args(argv)
    run_all(args.cache, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
