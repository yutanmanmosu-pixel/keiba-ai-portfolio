"""馬連V3: 「荒れやすいレースを見送る価値」×「100円均等 vs 1/4 portfolio Kelly 資金配分」の研究。
**historical research のみ。本番（単勝v8・v9 shadow・run-timepoints・Cloudflare・dashboard・馬連forward・WIN5・
production prediction・現行馬連PL・PROJECTED-V3）には一切触れない。**

事前登録した 3×2=6 戦略だけを比較する（結果を見て skip率・Kelly係数・cap を追加探索しない）:
  race selection: A. ALL / B. SKIP-HIGH-25（chaos score 上位25%を見送り） / C. HARD-ONLY-50（下位50%だけ）
  stake:          1. FLAT（1点100円） / 2. KELLY（portfolio Kelly の 1/4、1レース5%・1組2% の上限、100円丸め）

組の選択は全戦略で PROJECTED-V3 に完全固定（predicted_final_odds<=30・EV_projected>=1.00・EV降順・最大5点・0組は見送り。
`umaren_v3_30x.select_candidates` をそのまま使う）。chaos score は `umaren_race_volatility` の ridge（評価年より前の年だけで
fit。競馬場・距離帯・surface・夏・頭数帯・クラス＋事前固定 interaction）をそのまま使い、50/75 percentile も評価年より前の
学習年の予測値から決める（evaluation year 自身の分布は使わない）。

事前固定した設計（§29 等。結果を見る前に決めた）:
  - 時系列処理の単位 = (race_date, start_time) が同じレース群。群の開始時 bankroll で stake を決め、群の settlement 後に更新。
  - Kelly の block bootstrap = **1開催日を1ブロック**、日を復元抽出、日内の順序は維持、1000本の wealth path を再計算。
    FLAT/KELLY の paired 比較は同じ日列を両戦略に使う。
  - geometric growth = (ending/starting)^(1/購入レース数) − 1（1購入レースあたり）。log wealth growth = ln(ending/starting)。
  - 「大当たり除外」は、レース単位払戻の上位 k 件（k=1,3,5,10）を payout=0 にして（stake はそのまま）path を再計算。
"""
from __future__ import annotations

import inspect
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from keiba_ai.umaren_odds_model import ev_calibration
from keiba_ai.umaren_race_volatility import (FIRST_YEAR, build_v3_frames, design_matrix, fit_volatility_regression, load_race_frame,
                                             paired_roi_bootstrap)
from keiba_ai.umaren_runner import (BET_YEN, EVAL_YEARS, FLOOR, REFERENCE_YEARS, calibration_error, compare_to_market, log, race_brier,
                                    race_log_loss)
from keiba_ai.umaren_v3_30x import MAX_POINTS, PRIMARY_EV_THRESHOLD, PRIMARY_ODDS_CAP, select_candidates

# ---------------------------------------------------------------------------------------------------------
# 事前固定
# ---------------------------------------------------------------------------------------------------------

SELECTIONS: tuple[str, ...] = ("ALL", "SKIP-HIGH-25", "HARD-ONLY-50")
STAKE_MODES: tuple[str, ...] = ("FLAT", "KELLY")
STRATEGIES: dict[str, tuple[str, str]] = {"A1": ("ALL", "FLAT"), "A2": ("ALL", "KELLY"), "B1": ("SKIP-HIGH-25", "FLAT"),
                                          "B2": ("SKIP-HIGH-25", "KELLY"), "C1": ("HARD-ONLY-50", "FLAT"), "C2": ("HARD-ONLY-50", "KELLY")}
KELLY_FRACTION = 0.25
RACE_EXPOSURE_CAP = 0.05
PAIR_EXPOSURE_CAP = 0.02
STARTING_BANKROLL = 100_000.0
STAKE_UNIT = 100.0
FLAT_STAKE = float(BET_YEN)
EV_BANDS = [1.00, 1.05, 1.10, 1.20, np.inf]
EV_BAND_LABELS = ["1.00-1.05", "1.05-1.10", "1.10-1.20", "1.20+"]
FLAT_BOOTSTRAP_DRAWS = 5000
KELLY_BLOCK_BOOTSTRAP_DRAWS = 1000
OUTLIER_KS = (1, 3, 5, 10)
RUIN_LEVELS = {"below_50pct": 0.5 * STARTING_BANKROLL, "below_25pct": 0.25 * STARTING_BANKROLL, "below_10000yen": 10_000.0}


# ---------------------------------------------------------------------------------------------------------
# chaos score（前回の ridge をそのまま。percentile は学習年の予測値から）
# ---------------------------------------------------------------------------------------------------------


def chaos_scores_with_cutoffs(race: pd.DataFrame, years: tuple[int, ...]) -> pd.DataFrame:
    """評価年 Y: FIRST_YEAR〜Y-1 で fit した ridge の予測値 = chaos_score。q25/q50/q75 は学習年の予測値の分位。
    `umaren_race_volatility.chaos_score_walk_forward` と同じモデル（同じ design_matrix・同じ alpha）。"""
    parts = []
    for year in years:
        train = race[(race["year"] >= FIRST_YEAR) & (race["year"] <= year - 1)]
        test = race[race["year"] == year].copy()
        assert len(train) > 0 and train["year"].max() < year
        fit = fit_volatility_regression(train, "log_payout")
        cols = fit["columns"]
        train_pred = fit["model"].predict(design_matrix(train)[cols].to_numpy())
        q25, q50, q75 = (float(np.quantile(train_pred, q)) for q in (0.25, 0.50, 0.75))
        test["chaos_score"] = fit["model"].predict(design_matrix(test)[cols].to_numpy())
        test["chaos_q25"], test["chaos_q50"], test["chaos_q75"] = q25, q50, q75
        test["chaos_quartile"] = np.select([test["chaos_score"] <= q25, test["chaos_score"] <= q50, test["chaos_score"] <= q75],
                                           ["Q1", "Q2", "Q3"], default="Q4")
        parts.append(test)
    return pd.concat(parts, ignore_index=True)


def selection_mask(scored: pd.DataFrame, selection: str) -> pd.Series:
    """レース条件だけで決まる（chaos_score と学習年分位だけ）。結果・確率・EVは使わない。"""
    if selection == "ALL":
        return pd.Series(True, index=scored.index)
    if selection == "SKIP-HIGH-25":
        return scored["chaos_score"] <= scored["chaos_q75"]
    if selection == "HARD-ONLY-50":
        return scored["chaos_score"] <= scored["chaos_q50"]
    raise ValueError(selection)


# ---------------------------------------------------------------------------------------------------------
# Portfolio Kelly（§8〜§11）
# ---------------------------------------------------------------------------------------------------------


def portfolio_kelly(p: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """max Σ_i p_i log(1 − F + f_i O_i) + (1 − Σp) log(1 − F)、f_i>=0、F=Σf_i<1 の数値解（full Kelly）。
    同一レースの馬連は相互排他なので独立binary Kellyではなくこの形にする。入力は pair_probability と predicted_final_odds だけ。"""
    p = np.asarray(p, dtype=float)
    odds = np.asarray(odds, dtype=float)
    k = len(p)
    if k == 0:
        return np.zeros(0)
    p_other = max(0.0, 1.0 - p.sum())

    def neg_log_wealth(f: np.ndarray) -> float:
        total = f.sum()
        if total >= 1.0 - 1e-9:
            return 1e6
        win = 1.0 - total + f * odds
        if np.any(win <= 0):
            return 1e6
        return -(np.sum(p * np.log(win)) + p_other * np.log(1.0 - total))

    edge = p * odds - 1.0
    x0 = np.where(edge > 0, np.clip(edge / np.maximum(odds - 1.0, 1e-9), 0, 0.2) / max(k, 1), 0.0)
    res = minimize(neg_log_wealth, x0, method="SLSQP", bounds=[(0.0, 0.99)] * k,
                   constraints=[{"type": "ineq", "fun": lambda f: 0.999 - f.sum()}], options={"maxiter": 500, "ftol": 1e-12})
    f = np.clip(res.x, 0.0, None)
    # 負のedgeの組は解析的に0（数値誤差を切る）
    f[edge <= 0] = 0.0
    f[f < 1e-9] = 0.0
    return f


def kelly_fractions(p: np.ndarray, odds: np.ndarray, *, fraction: float = KELLY_FRACTION, race_cap: float = RACE_EXPOSURE_CAP,
                    pair_cap: float = PAIR_EXPOSURE_CAP) -> tuple[np.ndarray, np.ndarray]:
    """返り値: (適用比率, full Kelly比率)。適用比率 = fraction×full → 1組上限 → レース合計上限（比例縮小）の順。"""
    full = portfolio_kelly(p, odds)
    f = np.minimum(fraction * full, pair_cap)
    total = f.sum()
    if total > race_cap:
        f = f * (race_cap / total)
    return f, full


def yen_stake(fraction: np.ndarray, bankroll: float, unit: float = STAKE_UNIT) -> np.ndarray:
    return np.floor(fraction * bankroll / unit) * unit


# ---------------------------------------------------------------------------------------------------------
# 購入候補表（全6戦略共通の組選択。PROJECTED-V3 に完全固定）
# ---------------------------------------------------------------------------------------------------------


def load_race_times(data_path: str = "data/snapshots/market_edge_data.pkl") -> pd.DataFrame:
    h = pd.read_pickle(data_path).drop_duplicates("race_id")[["race_id", "race_date", "start_time"]]
    return h.reset_index(drop=True)


def build_candidate_table(frames: dict[int, pd.DataFrame], scored: pd.DataFrame, race_times: pd.DataFrame) -> pd.DataFrame:
    """1行=1候補組（V3で選ばれた組）。Kelly比率は pair_probability・predicted_final_odds だけから計算しておく
    （bankroll非依存の比率。円額は simulation 中に bankroll から決める）。odds_final・hit は settlement 専用列。"""
    frame = pd.concat(frames.values(), ignore_index=True)
    selected = select_candidates(frame, odds_cap=PRIMARY_ODDS_CAP, ev_threshold=PRIMARY_EV_THRESHOLD, max_points=MAX_POINTS)
    cols = ["race_id", "a", "b", "ev_rank", "pair_probability", "predicted_final_odds", "ev_projected", "odds5", "odds_final", "hit", "year_eval"]
    bets = selected[cols].copy()
    bets = bets.merge(scored[["race_id", "chaos_score", "chaos_quartile", "chaos_q50", "chaos_q75"]], on="race_id", how="left")
    bets = bets.merge(race_times, on="race_id", how="left")
    bets["kelly_fraction"] = 0.0
    bets["kelly_full_fraction"] = 0.0
    for _, idx in bets.groupby("race_id").indices.items():
        f, full = kelly_fractions(bets["pair_probability"].to_numpy()[idx], bets["predicted_final_odds"].to_numpy()[idx])
        bets.iloc[idx, bets.columns.get_loc("kelly_fraction")] = f
        bets.iloc[idx, bets.columns.get_loc("kelly_full_fraction")] = full
    return bets.sort_values(["race_date", "start_time", "race_id", "ev_rank"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------
# simulation（時系列。群の開始時 bankroll で sizing、settlement 後に更新）
# ---------------------------------------------------------------------------------------------------------


def simulate(bets: pd.DataFrame, mode: str, *, starting_bankroll: float = STARTING_BANKROLL,
             payout_override: np.ndarray | None = None) -> pd.DataFrame:
    """bets: build_candidate_table の（選択・年で絞った）サブセット。返り値: 1行=1購入レースの記録。
    stake sizing は kelly_fraction（p・Oだけ由来）と群開始時の bankroll だけ。settlement で odds_final・hit を使う。"""
    if bets.empty:
        return pd.DataFrame(columns=["race_id", "race_date", "start_time", "year", "stake", "payout", "bankroll_before", "bankroll_after",
                                     "exposure", "n_pairs", "n_zero_alloc", "continuous_stake"])
    order = bets.sort_values(["race_date", "start_time", "race_id", "ev_rank"]).reset_index(drop=True)
    hit = order["hit"].to_numpy(dtype=float)
    odds_final = order["odds_final"].fillna(0).to_numpy(dtype=float)
    frac = order["kelly_fraction"].to_numpy(dtype=float)
    pay_unit = hit * odds_final if payout_override is None else payout_override
    race_ids = order["race_id"].to_numpy()
    group_key = (order["race_date"].astype(str) + "|" + order["start_time"].astype(str)).to_numpy()
    bankroll = float(starting_bankroll)
    records = []
    start = 0
    n = len(order)
    while start < n:
        end = start
        while end < n and group_key[end] == group_key[start]:
            end += 1
        b0 = bankroll
        delta = 0.0
        r0 = start
        while r0 < end:
            r1 = r0
            while r1 < end and race_ids[r1] == race_ids[r0]:
                r1 += 1
            sl = slice(r0, r1)
            if mode == "FLAT":
                stake = np.full(r1 - r0, FLAT_STAKE)
                cont = stake.copy()
            else:
                cont = frac[sl] * b0
                stake = yen_stake(frac[sl], b0)
            payout = pay_unit[sl] * stake
            records.append({"race_id": race_ids[r0], "race_date": order["race_date"].iat[r0], "start_time": order["start_time"].iat[r0],
                            "year": int(order["year_eval"].iat[r0]), "stake": float(stake.sum()), "payout": float(payout.sum()),
                            "bankroll_before": b0, "exposure": float(stake.sum() / b0) if b0 > 0 else 0.0, "n_pairs": int(r1 - r0),
                            "n_zero_alloc": int((stake == 0).sum()), "continuous_stake": float(cont.sum()),
                            "chaos_quartile": order["chaos_quartile"].iat[r0]})
            delta += float(payout.sum() - stake.sum())
            r0 = r1
        bankroll = b0 + delta
        # 群内の各レースに群settlement後のbankrollを記録（同時刻の群は同時決済とみなす。§15）
        n_races_in_group = len({race_ids[i] for i in range(start, end)})
        for rec in records[-n_races_in_group:]:
            rec["bankroll_after"] = bankroll
        start = end
    return pd.DataFrame(records)


def path_summary(records: pd.DataFrame, bets: pd.DataFrame, eligible_races: int, starting_bankroll: float = STARTING_BANKROLL) -> dict[str, object]:
    """§20/§21/§28 の指標。records=simulate の出力、bets=その戦略の候補組（hit 数用）。"""
    if records.empty:
        return {"eligible_races": eligible_races, "purchased_races": 0, "bets": 0, "starting_bankroll": starting_bankroll,
                "ending_bankroll": starting_bankroll}
    stake, payout = float(records["stake"].sum()), float(records["payout"].sum())
    path = np.concatenate([[starting_bankroll], records["bankroll_after"].to_numpy(dtype=float)])
    peak = np.maximum.accumulate(path)
    dd_yen = float((peak - path).max())
    dd_pct = float(((peak - path) / np.maximum(peak, 1e-9)).max() * 100)
    won = (records["payout"] > 0).to_numpy()
    streak = best = 0
    for w in won:
        streak = 0 if w else streak + 1
        best = max(best, streak)
    ending = float(path[-1])
    n_purchased = int(len(records))
    ruin = {}
    for name, level in RUIN_LEVELS.items():
        below = records[records["bankroll_after"] < level]
        ruin[name] = {"reached": bool(len(below)), "first_date": str(below["race_date"].iloc[0]) if len(below) else None}
    ruin["unable_to_bet"] = {"reached": bool((records["stake"] == 0).any() and (records["bankroll_before"] < STAKE_UNIT).any())}
    stake_bets = bets[bets["race_id"].isin(records["race_id"])]
    return {"eligible_races": int(eligible_races), "purchased_races": n_purchased, "skipped_races": int(eligible_races - n_purchased),
            "bets": int(len(stake_bets)), "hits": int(stake_bets["hit"].sum()),
            "hit_rate_pct": float(stake_bets["hit"].mean() * 100) if len(stake_bets) else None,
            "starting_bankroll": starting_bankroll, "ending_bankroll": ending, "profit_yen": ending - starting_bankroll,
            "total_stake_yen": stake, "total_payout_yen": payout, "roi_pct": float(payout / stake * 100) if stake > 0 else None,
            "bankroll_multiple": ending / starting_bankroll, "log_wealth_growth": float(np.log(max(ending, 1e-9) / starting_bankroll)),
            "geometric_growth_per_race_pct": float(((max(ending, 1e-9) / starting_bankroll) ** (1 / n_purchased) - 1) * 100),
            "avg_bets_per_purchased_race": float(len(stake_bets) / n_purchased), "max_losing_streak_races": int(best),
            "max_drawdown_yen": dd_yen, "max_drawdown_pct": dd_pct, "largest_race_exposure_pct": float(records["exposure"].max() * 100),
            "avg_race_exposure_pct": float(records["exposure"].mean() * 100), "median_race_exposure_pct": float(records["exposure"].median() * 100),
            "zero_allocation_selected_pairs": int(records["n_zero_alloc"].sum()), "bankroll_minimum": float(path.min()),
            "continuous_vs_rounded_stake_ratio": float(stake / records["continuous_stake"].sum()) if records["continuous_stake"].sum() > 0 else None,
            "ruin": ruin}


def daily_monthly(records: pd.DataFrame) -> dict[str, object]:
    if records.empty:
        return {}
    day = records.groupby("race_date").agg(stake=("stake", "sum"), payout=("payout", "sum"), ending=("bankroll_after", "last"))
    day["profit"] = day["payout"] - day["stake"]
    day["roi"] = day["payout"] / day["stake"] * 100
    month = records.assign(month=records["race_date"].str[:7]).groupby("month").agg(stake=("stake", "sum"), payout=("payout", "sum"))
    month["profit"] = month["payout"] - month["stake"]
    month["roi"] = month["payout"] / month["stake"] * 100
    # 月内 drawdown（月ごとのpathから）
    mdd = {}
    for m, part in records.assign(month=records["race_date"].str[:7]).groupby("month"):
        path = np.concatenate([[part["bankroll_before"].iloc[0]], part["bankroll_after"].to_numpy()])
        mdd[m] = float((np.maximum.accumulate(path) - path).max())
    return {"days": int(len(day)), "profitable_day_pct": float((day["profit"] > 0).mean() * 100), "daily_profit_std": float(day["profit"].std()),
            "daily_roi_std": float(day["roi"].std()), "worst_day": {"date": str(day["profit"].idxmin()), "profit": float(day["profit"].min())},
            "best_day": {"date": str(day["profit"].idxmax()), "profit": float(day["profit"].max())},
            "months": int(len(month)), "profitable_month_pct": float((month["profit"] > 0).mean() * 100),
            "monthly_profit_std": float(month["profit"].std()), "monthly_roi_std": float(month["roi"].std()),
            "worst_month": {"month": str(month["profit"].idxmin()), "profit": float(month["profit"].min())},
            "max_monthly_drawdown_yen": float(max(mdd.values())) if mdd else 0.0}


def outlier_dependence(bets: pd.DataFrame, mode: str, base_records: pd.DataFrame) -> dict[str, object]:
    """§33: 上位 k 件の払戻イベント（レース単位）を payout=0 にして再simulation。"""
    if base_records.empty:
        return {}
    ranked = base_records.sort_values("payout", ascending=False)["race_id"].tolist()
    order = bets.sort_values(["race_date", "start_time", "race_id", "ev_rank"]).reset_index(drop=True)
    pay_unit = (order["hit"].to_numpy(dtype=float) * order["odds_final"].fillna(0).to_numpy(dtype=float))
    out = {}
    for k in OUTLIER_KS:
        drop = set(ranked[:k])
        over = np.where(order["race_id"].isin(drop).to_numpy(), 0.0, pay_unit)
        rec = simulate(order, mode, payout_override=over)
        st, pay = rec["stake"].sum(), rec["payout"].sum()
        out[f"drop_top{k}"] = {"ending_bankroll": float(rec["bankroll_after"].iloc[-1]), "roi_pct": float(pay / st * 100) if st > 0 else None,
                               "log_wealth_growth": float(np.log(max(rec["bankroll_after"].iloc[-1], 1e-9) / STARTING_BANKROLL))}
    top = base_records.sort_values("payout", ascending=False)["payout"].to_numpy()
    total = base_records["payout"].sum()
    out["top_payout_share"] = {f"top{k}": float(top[:k].sum() / total) if total > 0 else None for k in OUTLIER_KS}
    return out


# ---------------------------------------------------------------------------------------------------------
# bootstrap（§29・§30）
# ---------------------------------------------------------------------------------------------------------


def _day_blocks(bets: pd.DataFrame) -> list[pd.DataFrame]:
    order = bets.sort_values(["race_date", "start_time", "race_id", "ev_rank"])
    return [part for _, part in order.groupby("race_date", sort=True)]


def block_bootstrap_paths(bets: pd.DataFrame, mode: str, draws: int = KELLY_BLOCK_BOOTSTRAP_DRAWS, seed: int = 20260928,
                          day_indices: np.ndarray | None = None) -> dict[str, object]:
    """1開催日=1ブロックの復元抽出で wealth path を再計算。day_indices を渡すと同じ日列（paired比較用）を使う。"""
    blocks = _day_blocks(bets)
    n_days = len(blocks)
    if n_days == 0:
        return {"draws": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(draws, n_days)) if day_indices is None else day_indices
    endings, growths, dds = np.empty(len(idx)), np.empty(len(idx)), np.empty(len(idx))
    for d, days in enumerate(idx):
        parts = []
        for j, day in enumerate(days):
            part = blocks[day].copy()
            part["race_date"] = f"{j:05d}"     # 抽出順を日付の代わりに使う（日内の順序は start_time/race_id で維持）
            parts.append(part)
        rec = simulate(pd.concat(parts, ignore_index=True), mode)
        path = np.concatenate([[STARTING_BANKROLL], rec["bankroll_after"].to_numpy()])
        endings[d] = path[-1]
        growths[d] = np.log(max(path[-1], 1e-9) / STARTING_BANKROLL)
        dds[d] = (np.maximum.accumulate(path) - path).max()
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]  # noqa: E731
    return {"draws": int(len(idx)), "block": "1 race day", "ending_bankroll_ci95": q(endings), "ending_bankroll_mean": float(endings.mean()),
            "log_growth_ci95": q(growths), "log_growth_mean": float(growths.mean()), "max_drawdown_ci95": q(dds),
            "prob_ending_below_start": float((endings < STARTING_BANKROLL).mean()), "_endings": endings, "_growths": growths, "_dds": dds,
            "_idx": idx}


def paired_block_bootstrap(bets_a: pd.DataFrame, bets_b: pd.DataFrame, mode: str, draws: int = KELLY_BLOCK_BOOTSTRAP_DRAWS,
                           seed: int = 20260928) -> dict[str, object]:
    """同じ日列を両戦略に使う paired block bootstrap（a − b）。日集合は両者の和集合で作り、その日に候補が無い戦略は素通り。"""
    all_days = sorted(set(bets_a["race_date"]) | set(bets_b["race_date"]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(all_days), size=(draws, len(all_days)))
    day_arr = np.array(all_days)

    def run(bets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        by_day = {d: part for d, part in bets.groupby("race_date")}
        endings, growths, dds = np.empty(draws), np.empty(draws), np.empty(draws)
        for d in range(draws):
            parts = []
            for j, di in enumerate(idx[d]):
                part = by_day.get(day_arr[di])
                if part is not None:
                    part = part.copy()
                    part["race_date"] = f"{j:05d}"
                    parts.append(part)
            if not parts:
                endings[d], growths[d], dds[d] = STARTING_BANKROLL, 0.0, 0.0
                continue
            rec = simulate(pd.concat(parts, ignore_index=True), mode)
            path = np.concatenate([[STARTING_BANKROLL], rec["bankroll_after"].to_numpy()])
            endings[d] = path[-1]
            growths[d] = np.log(max(path[-1], 1e-9) / STARTING_BANKROLL)
            dds[d] = (np.maximum.accumulate(path) - path).max()
        return endings, growths, dds

    ea, ga, da = run(bets_a)
    eb, gb, db = run(bets_b)
    q = lambda a: {"mean": float(a.mean()), "lo": float(np.quantile(a, 0.025)), "hi": float(np.quantile(a, 0.975))}  # noqa: E731
    return {"draws": draws, "block": "1 race day", "ending_bankroll_diff": q(ea - eb), "log_growth_diff": q(ga - gb),
            "max_drawdown_diff": q(da - db)}


# ---------------------------------------------------------------------------------------------------------
# 診断（§18・§19・§26・§27）
# ---------------------------------------------------------------------------------------------------------


def quartile_flat_diagnostics(bets: pd.DataFrame, scored: pd.DataFrame, years: tuple[int, ...]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for year in years:
        out[str(year)] = {}
        for qn in ("Q1", "Q2", "Q3", "Q4"):
            eligible = int(((scored["year"] == year) & (scored["chaos_quartile"] == qn)).sum())
            sub = bets[(bets["year_eval"] == year) & (bets["chaos_quartile"] == qn)]
            rec = simulate(sub, "FLAT")
            s = path_summary(rec, sub, eligible)
            s["top5_payout_share"] = outlier_dependence(sub, "FLAT", rec).get("top_payout_share", {}).get("top5") if not rec.empty else None
            out[str(year)][qn] = {k: s.get(k) for k in ("eligible_races", "purchased_races", "bets", "hits", "roi_pct", "profit_yen",
                                                        "max_losing_streak_races", "max_drawdown_yen", "top5_payout_share")}
    return out


def low_vs_high_diagnostics(frames: dict[int, pd.DataFrame], scored: pd.DataFrame, bets: pd.DataFrame, years: tuple[int, ...]) -> dict[str, dict]:
    """§19: LOW(chaos<=q50) vs HIGH(>q50) で、pair_probability の質・予測オッズ誤差・EV honesty・EV rank別ROI を比べる。"""
    frame = pd.concat([frames[y] for y in years], ignore_index=True)
    frame = frame.merge(scored[["race_id", "chaos_score", "chaos_q50"]], on="race_id", how="inner")
    out = {}
    for label, mask in (("LOW", frame["chaos_score"] <= frame["chaos_q50"]), ("HIGH", frame["chaos_score"] > frame["chaos_q50"])):
        part = frame[mask]
        race, hit, p, q = part["race_id"].to_numpy(), part["hit"].to_numpy(dtype=float), part["pair_probability"].to_numpy(), part["q_um"].to_numpy()
        ll = race_log_loss(race, p, hit)
        err = np.log(part["predicted_final_odds"].to_numpy() / part["odds_final"].to_numpy())
        winners = part["hit"] == 1
        sel = bets[bets["race_id"].isin(part["race_id"])]
        rank_roi = {}
        for r in range(1, MAX_POINTS + 1):
            s = sel[sel["ev_rank"] == r]
            if len(s):
                rank_roi[str(r)] = {"bets": int(len(s)), "roi_pct": float((s["hit"] * s["odds_final"].fillna(0)).sum() / len(s) * 100)}
        realized_ev = float((sel["hit"] * sel["odds_final"].fillna(0)).mean()) if len(sel) else None
        out[label] = {"races": int(part["race_id"].nunique()), "pairs": int(len(part)), "race_logloss": float(ll.mean()),
                      "race_brier": float(race_brier(race, p, hit).mean()), "calibration_error": calibration_error(p, hit),
                      "vs_market_delta_race_logloss": compare_to_market(part, p, q)["delta_race_logloss"],
                      "predicted_final_odds_log_mae_all": float(np.nanmean(np.abs(err))), "predicted_final_odds_log_mae_winners": float(np.nanmean(np.abs(err[winners]))),
                      "predicted_final_odds_log_bias_winners": float(np.nanmean(err[winners])),
                      "ev_honesty_bands": ev_calibration(sel, sel["ev_projected"].to_numpy()) if len(sel) else [],
                      "selected_bets": int(len(sel)), "selected_ev_projected_mean": float(sel["ev_projected"].mean()) if len(sel) else None,
                      "selected_realized_return_mean": realized_ev,
                      "actual_over_predicted_ev": (realized_ev / float(sel["ev_projected"].mean())) if len(sel) else None,
                      "roi_by_ev_rank": rank_roi}
    return out


def ev_band_kelly_diagnostics(bets: pd.DataFrame, records_kelly: pd.DataFrame) -> dict[str, dict]:
    """§26: EV帯別に FLAT stake・Kelly stake・実現リターン・Kelly の損益寄与。Kelly 円額は各レース開始時 bankroll で復元する。"""
    b0 = records_kelly.set_index("race_id")["bankroll_before"]
    sub = bets[bets["race_id"].isin(b0.index)].copy()
    sub["kelly_stake"] = yen_stake(sub["kelly_fraction"].to_numpy(), sub["race_id"].map(b0).to_numpy())
    sub["band"] = pd.cut(sub["ev_projected"], EV_BANDS, labels=EV_BAND_LABELS, right=False)
    out = {}
    for label in EV_BAND_LABELS:
        part = sub[sub["band"] == label]
        if part.empty:
            continue
        ret = part["hit"] * part["odds_final"].fillna(0)
        out[label] = {"bets": int(len(part)), "flat_stake_yen": float(len(part) * FLAT_STAKE), "kelly_stake_yen": float(part["kelly_stake"].sum()),
                      "kelly_share_of_stake": None, "actual_return_per_yen": float(ret.mean()), "ev_projected_mean": float(part["ev_projected"].mean()),
                      "flat_profit_yen": float((ret * FLAT_STAKE - FLAT_STAKE).sum()),
                      "kelly_profit_yen": float((ret * part["kelly_stake"] - part["kelly_stake"]).sum()),
                      "kelly_avg_fraction_pct": float(part["kelly_fraction"].mean() * 100)}
    total = sum(v["kelly_stake_yen"] for v in out.values())
    for v in out.values():
        v["kelly_share_of_stake"] = float(v["kelly_stake_yen"] / total) if total > 0 else None
    return out


def kelly_allocation_diagnostics(bets: pd.DataFrame) -> dict[str, dict]:
    """§27: EV rank / pair_probability帯 / 予測オッズ帯 / chaos quartile 別の平均 Kelly 比率(%)。"""
    b = bets.copy()
    b["p_bin"] = pd.cut(b["pair_probability"], [0, 0.03, 0.05, 0.08, 0.12, 1.0], labels=["<3%", "3-5%", "5-8%", "8-12%", "12%+"])
    b["odds_bin"] = pd.cut(b["predicted_final_odds"], [0, 10, 15, 20, 25, 30.01], labels=["<10", "10-15", "15-20", "20-25", "25-30"])

    def table(col: str) -> dict[str, dict]:
        out = {}
        for k, part in b.groupby(col, observed=True):
            out[str(k)] = {"bets": int(len(part)), "avg_kelly_fraction_pct": float(part["kelly_fraction"].mean() * 100),
                           "max_kelly_fraction_pct": float(part["kelly_fraction"].max() * 100),
                           "share_zero_fraction": float((part["kelly_fraction"] == 0).mean())}
        return out

    return {"by_ev_rank": table("ev_rank"), "by_pair_probability": table("p_bin"), "by_predicted_odds": table("odds_bin"),
            "by_chaos_quartile": table("chaos_quartile"),
            "overall": {"avg_fraction_pct": float(b["kelly_fraction"].mean() * 100), "max_fraction_pct": float(b["kelly_fraction"].max() * 100),
                        "share_pairs_at_pair_cap": float((b["kelly_fraction"] >= PAIR_EXPOSURE_CAP - 1e-12).mean()),
                        "avg_full_kelly_fraction_pct": float(b["kelly_full_fraction"].mean() * 100)}}


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def evaluate_strategy(bets_all: pd.DataFrame, scored: pd.DataFrame, selection: str, mode: str, years: tuple[int, ...],
                      *, reset_each_year: bool) -> dict[str, object]:
    eligible_mask = selection_mask(scored, selection) & scored["year"].isin(years)
    eligible_races = scored.loc[eligible_mask, "race_id"]
    bets = bets_all[bets_all["race_id"].isin(eligible_races)]
    if reset_each_year:
        parts, per_year = [], {}
        for y in years:
            sub = bets[bets["year_eval"] == y]
            rec = simulate(sub, mode)
            per_year[str(y)] = path_summary(rec, sub, int((scored.loc[eligible_mask, "year"] == y).sum()))
            parts.append(rec)
        records = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return {"per_year": per_year, "records": records, "bets": bets, "eligible_races": int(len(eligible_races))}
    records = simulate(bets, mode)
    summary = path_summary(records, bets, int(len(eligible_races)))
    summary["daily_monthly"] = daily_monthly(records)
    summary["outliers"] = outlier_dependence(bets, mode, records)
    return {"summary": summary, "records": records, "bets": bets, "eligible_races": int(len(eligible_races))}


def coverage_cost(base: dict[str, object], filtered: dict[str, object]) -> dict[str, float]:
    b, f = base["summary"], filtered["summary"]
    return {"race_coverage_pct": float(filtered["eligible_races"] / base["eligible_races"] * 100) if base["eligible_races"] else None,
            "purchased_races_ratio": float(f["purchased_races"] / b["purchased_races"]) if b.get("purchased_races") else None,
            "stake_reduction_pct": float((1 - f["total_stake_yen"] / b["total_stake_yen"]) * 100) if b.get("total_stake_yen") else None,
            "profit_opportunity_loss_yen": float(b["profit_yen"] - f["profit_yen"])}


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl", data_path: str = "data/snapshots/market_edge_data.pkl",
            out_path: str = "models/lgbm/evaluations/umaren_chaos_kelly_research.json") -> dict[str, object]:
    started = datetime.now()
    all_years = (*EVAL_YEARS, *REFERENCE_YEARS)
    log("レース単位フレーム・chaos score（評価年以前だけ）")
    race, pairs = load_race_frame(pairs_cache, data_path)
    scored = chaos_scores_with_cutoffs(race, all_years)
    log("PROJECTED-V3 の年別再現と候補組（全戦略共通）")
    frames = build_v3_frames(pairs, all_years)
    bets_all = build_candidate_table(frames, scored, load_race_times(data_path))
    result: dict[str, object] = {"created_at": started.astimezone().isoformat(timespec="seconds"),
                                 "preregistered": {"strategies": STRATEGIES, "kelly_fraction": KELLY_FRACTION, "race_cap": RACE_EXPOSURE_CAP,
                                                   "pair_cap": PAIR_EXPOSURE_CAP, "starting_bankroll": STARTING_BANKROLL, "stake_unit": STAKE_UNIT,
                                                   "block_bootstrap": "1 race day blocks, 1000 draws, within-day order kept",
                                                   "flat_bootstrap_draws": FLAT_BOOTSTRAP_DRAWS,
                                                   "selection_rule": "predicted_final_odds<=30, EV_projected>=1.00, EV desc, max 5, skip if 0"},
                                 "chaos_cutoffs": {str(y): {k: float(scored[scored["year"] == y][k].iloc[0]) for k in ("chaos_q25", "chaos_q50", "chaos_q75")}
                                                   for y in all_years},
                                 "candidate_pairs": int(len(bets_all)), "candidate_races": int(bets_all["race_id"].nunique())}
    log("§18 quartile / §19 LOW vs HIGH")
    result["quartile_flat_by_year"] = quartile_flat_diagnostics(bets_all, scored, all_years)
    result["low_vs_high_formal"] = low_vs_high_diagnostics(frames, scored, bets_all, EVAL_YEARS)
    result["low_vs_high_reference"] = low_vs_high_diagnostics(frames, scored, bets_all, REFERENCE_YEARS)

    evals: dict[str, dict] = {}
    for code, (sel, mode) in STRATEGIES.items():
        log(f"戦略 {code} ({sel} × {mode})")
        evals[code] = {"formal_pooled": evaluate_strategy(bets_all, scored, sel, mode, EVAL_YEARS, reset_each_year=False),
                       "reference_pooled": evaluate_strategy(bets_all, scored, sel, mode, REFERENCE_YEARS, reset_each_year=False),
                       "by_year": evaluate_strategy(bets_all, scored, sel, mode, all_years, reset_each_year=True)}
    result["strategies"] = {code: {"selection": STRATEGIES[code][0], "stake_mode": STRATEGIES[code][1],
                                   "formal_pooled": e["formal_pooled"]["summary"], "reference_pooled": e["reference_pooled"]["summary"],
                                   "by_year": e["by_year"]["per_year"]} for code, e in evals.items()}

    log("§26/§27 Kelly 診断")
    result["ev_band_kelly_formal"] = ev_band_kelly_diagnostics(evals["A2"]["formal_pooled"]["bets"], evals["A2"]["formal_pooled"]["records"])
    result["kelly_allocation"] = kelly_allocation_diagnostics(bets_all[bets_all["year_eval"].isin(EVAL_YEARS)])

    log("§29 bootstrap（FLAT race-level 5000 / KELLY day-block 1000）")
    boot: dict[str, dict] = {}
    for code, e in evals.items():
        mode = STRATEGIES[code][1]
        boot[code] = {}
        for period in ("formal_pooled", "reference_pooled"):
            bets = e[period]["bets"]
            if mode == "FLAT":
                rec = e[period]["records"]
                per_race = rec[["race_id", "stake", "payout"]].rename(columns={"stake": "cost"})
                target = scored.loc[selection_mask(scored, STRATEGIES[code][0]) & scored["year"].isin(EVAL_YEARS if period == "formal_pooled" else REFERENCE_YEARS), "race_id"].to_numpy()
                rng = np.random.default_rng(20260928)
                pr = per_race.set_index("race_id").reindex(target, fill_value=0.0)
                idx = rng.integers(0, len(pr), size=(FLAT_BOOTSTRAP_DRAWS, len(pr)))
                c, p = pr["cost"].to_numpy()[idx], pr["payout"].to_numpy()[idx]
                roi = p.sum(axis=1) / np.where(c.sum(axis=1) == 0, np.nan, c.sum(axis=1)) * 100
                roi = roi[np.isfinite(roi)]
                boot[code][period] = {"draws": FLAT_BOOTSTRAP_DRAWS, "roi_ci95": [float(np.quantile(roi, 0.025)), float(np.quantile(roi, 0.975))]}
            else:
                b = block_bootstrap_paths(bets, "KELLY")
                boot[code][period] = {k: v for k, v in b.items() if not k.startswith("_")}
    result["bootstrap"] = boot

    log("§30 paired 比較")
    paired: dict[str, dict] = {}
    for period, yrs in (("formal_pooled", EVAL_YEARS), ("reference_pooled", REFERENCE_YEARS)):
        target_all = scored.loc[scored["year"].isin(yrs), "race_id"].to_numpy()
        paired[period] = {}
        for filt, base in (("B1", "A1"), ("C1", "A1")):
            ra, rb = evals[filt][period]["records"], evals[base][period]["records"]
            paired[period][f"{filt}_minus_{base}"] = paired_roi_bootstrap(
                ra[["race_id", "stake", "payout"]].rename(columns={"stake": "cost"}), rb[["race_id", "stake", "payout"]].rename(columns={"stake": "cost"}),
                target_all, draws=FLAT_BOOTSTRAP_DRAWS)
        for filt, base in (("B2", "A2"), ("C2", "A2")):
            paired[period][f"{filt}_minus_{base}"] = paired_block_bootstrap(evals[filt][period]["bets"], evals[base][period]["bets"], "KELLY")
        for sel_code, (flat, kelly) in {"ALL": ("A1", "A2"), "SKIP": ("B1", "B2"), "HARD": ("C1", "C2")}.items():
            f, k = evals[flat][period]["summary"], evals[kelly][period]["summary"]
            paired[period][f"KELLY_vs_FLAT_{sel_code}"] = {m: {"FLAT": f.get(m), "KELLY": k.get(m)} for m in
                                                          ("profit_yen", "roi_pct", "max_drawdown_yen", "max_drawdown_pct", "ending_bankroll",
                                                           "log_wealth_growth", "geometric_growth_per_race_pct", "max_losing_streak_races")}
            paired[period][f"KELLY_vs_FLAT_{sel_code}"]["daily_profit_std"] = {"FLAT": f["daily_monthly"].get("daily_profit_std"), "KELLY": k["daily_monthly"].get("daily_profit_std")}
            paired[period][f"KELLY_vs_FLAT_{sel_code}"]["monthly_profit_std"] = {"FLAT": f["daily_monthly"].get("monthly_profit_std"), "KELLY": k["daily_monthly"].get("monthly_profit_std")}
    result["paired"] = paired
    result["coverage_cost"] = {period: {code: coverage_cost(evals["A1" if STRATEGIES[code][1] == "FLAT" else "A2"][period], evals[code][period])
                                        for code in ("B1", "C1", "B2", "C2")} for period in ("formal_pooled", "reference_pooled")}
    result["worst_year"] = {code: {"formal": min(v["by_year"][str(y)].get("roi_pct") or 0 for y in EVAL_YEARS),
                                   "formal_ending_bankroll_min": min(v["by_year"][str(y)].get("ending_bankroll") or 0 for y in EVAL_YEARS)}
                            for code, v in result["strategies"].items()}
    result["elapsed_min"] = round((datetime.now() - started).total_seconds() / 60, 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分")
    return result


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def audit_sources() -> dict[str, bool]:
    """§34: 各段階のソースに禁止語が無いことの静的監査（テストからも呼ぶ）。"""
    forbidden_result = ('["odds_final"]', "['odds_final']", '["hit"]', "['hit']", '["payout"]')
    return {"selection_mask_uses_no_results_or_probabilities": not any(w in inspect.getsource(selection_mask) for w in
                                                                        (*forbidden_result, "pair_probability", "ev_projected", "predicted_final_odds")),
            "kelly_uses_no_results": not any(w in inspect.getsource(portfolio_kelly) + inspect.getsource(kelly_fractions) for w in forbidden_result),
            "chaos_uses_no_results": not any(w in inspect.getsource(chaos_scores_with_cutoffs) for w in
                                             (*forbidden_result, "pair_probability", "ev_projected"))}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連V3 chaos filter × Kelly 研究（historical research のみ）")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren_chaos_kelly_research.json")
    args = p.parse_args(argv)
    run_all(args.cache, args.data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
