"""馬連V3: EV ceiling（EV上限）研究。**historical research のみ。本番系には一切触れない。**

触らないもの（要件0）: 単勝v8・v9 shadow・run-timepoints・Cloudflare・dashboard・WIN5・馬連forward・
production DB schema・現行馬連PL・PROJECTED-V3。ここは既存モデルの出力を読むだけで、再学習も本番変更もしない。

**固定する馬連V3仕様（要件1。全candidate共通・今回変更しない）**:
5分前snapshot / pair_probability=現行V8→PL / predicted_final_odds <= 30.0 / EV_projected >= 1.00 /
EV_projected降順 / 最大5点 / 1点100円均等 / 候補0なら見送り / race filterなし / Kellyなし。
**今回変更するのは EV_projected の上限（ceiling）だけ。**

**candidateは3つだけ（要件2・3。結果を見て1.10/1.15/1.25/1.30/1.40/2.00等を追加しない）**:
- A NO-CEILING     : 1.00 <= EV_projected（上限なし。現行baseline）
- B CEILING-1.50   : 1.00 <= EV_projected <= 1.50
- C CEILING-1.20   : 1.00 <= EV_projected <= 1.20

**ceiling適用順序（要件4。REFILL方式をprimaryとする）**:
1) predicted_final_odds <= 30 → 2) EV_projected >= 1.00 → 3) EV ceiling適用 →
4) 残った候補をEV_projected降順 → 5) 最大5点
＝ ceilingを超えた組を除外した後、その下にある候補で最大5点まで補充してよい。

**NO-REFILL（要件5）は secondary diagnostic のみ**: NO-CEILINGのtop5を先に決め、ceiling超過だけ削除して
補充しない。高EV除外そのものの効果と、下位EV候補への置換効果を分離するためだけに使い、
新しいforward candidateとして最適化はしない。

**forward contamination guard（要件6・7）**: 2022-2024=development、2025〜2026-09-24=reference、
2026-09-25以降=true forward holdout。`enforce_no_forward_holdout`（= evaluation_date < 2026-09-25 の保証）を
pairs読み込み直後に必ず通し、以後どの関数にも 2026-09-25 以降の行を渡さない。candidate選択・ranking・
最終推奨に holdout 期間の result / payout / final odds / hit / ROI を一切使わない。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.umaren_runner import BET_YEN, bet_summary, calibration_error, log
from keiba_ai.umaren_v3_30x import (MAX_POINTS, PRIMARY_EV_THRESHOLD, PRIMARY_ODDS_CAP, bets_from_selection, outlier_dependence,
                                    select_candidates)
from keiba_ai.umaren_v3_local_threshold_surface import (DEV_YEARS, FORWARD_HOLDOUT_CUTOFF, REFERENCE_YEARS, build_frames_by_year,
                                                        enforce_no_forward_holdout, high_ev_breakdown, load_pairs_holdout_safe, pooled)

# ---------------------------------------------------------------------------------------------------------
# 事前固定（要件1〜4。結果を見てから変えない）
# ---------------------------------------------------------------------------------------------------------

ALL_YEARS: tuple[int, ...] = (*DEV_YEARS, *REFERENCE_YEARS)

# 要件2: candidateはこの3つだけ（要件3で追加を禁止）
CANDIDATES: dict[str, float | None] = {
    "A_NO_CEILING": None,
    "B_CEILING_1.50": 1.50,
    "C_CEILING_1.20": 1.20,
}
assert len(CANDIDATES) == 3, "要件2/3: candidateは正確に3つ（上限なし・1.50・1.20）"
BASELINE_KEY = "A_NO_CEILING"

REFILL, NO_REFILL = "REFILL", "NO_REFILL"           # 要件4（primary）／要件5（diagnosticのみ）
PAIRED_BOOTSTRAP_DRAWS = 5000                        # 要件10: 最低5000回・race単位
BASIC_BOOTSTRAP_DRAWS = 2000
SEED = 20260926

# 要件13: EV帯のbin（この5binを維持）
EV_BIN_EDGES = [1.00, 1.05, 1.10, 1.20, 1.50, np.inf]
EV_BIN_LABELS = ["1.00-1.05", "1.05-1.10", "1.10-1.20", "1.20-1.50", "1.50+"]
HIGH_EV_FLOOR = 1.20                                  # 要件14: この値以上を「高EV」とする
# 要件15: 粗いoddsバケットだけ（細かいgrid探索は禁止）
ODDS_BUCKET_EDGES = [0.0, 10.0, 20.0, 30.0]
ODDS_BUCKET_LABELS = ["<=10", "10-20", "20-30"]
# 要件22.7: coverage（購入機会）をこれ以上失う候補は「失いすぎ」とする（事前固定）
MIN_COVERAGE_RATIO_VS_BASELINE = 0.50


def candidate_label(ev_ceiling: float | None) -> str:
    return "no_ceiling" if ev_ceiling is None else f"ceiling_{ev_ceiling:.2f}"


# ---------------------------------------------------------------------------------------------------------
# 要件4/5: 選定（ceilingの適用順序）
# ---------------------------------------------------------------------------------------------------------


def select_with_ceiling(frame: pd.DataFrame, *, ev_ceiling: float | None, mode: str = REFILL,
                        odds_cap: float = PRIMARY_ODDS_CAP, ev_min: float = PRIMARY_EV_THRESHOLD,
                        max_points: int = MAX_POINTS) -> pd.DataFrame:
    """選定に使うのは predicted_final_odds と ev_projected だけ（odds_final・hit は一切参照しない）。

    REFILL（primary・要件4）: cap → EV下限 → **ceiling** → EV降順 → 最大5点。
      ceiling超過を取り除いた後の集合の中で順位を付け直すので、下位EV候補が5点目までに繰り上がる（＝補充される）。
    NO_REFILL（diagnosticのみ・要件5）: cap → EV下限 → EV降順 → 最大5点（＝現行A）を先に確定し、
      そこから ceiling超過だけを削除する（補充しない）。
    """
    if mode not in (REFILL, NO_REFILL):
        raise ValueError(f"mode は {REFILL} か {NO_REFILL}: {mode}")
    if mode == REFILL:
        eligible = frame if ev_ceiling is None else frame[frame["ev_projected"] <= ev_ceiling]
        return select_candidates(eligible, odds_cap=odds_cap, ev_threshold=ev_min, max_points=max_points)
    base = select_candidates(frame, odds_cap=odds_cap, ev_threshold=ev_min, max_points=max_points)
    if ev_ceiling is None or base.empty:
        return base
    return base[base["ev_projected"] <= ev_ceiling].copy()


def _race_order(bets: pd.DataFrame) -> pd.DataFrame:
    """race_id は先頭8桁が開催日(YYYYMMDD)なので、race_id の昇順が時系列順になる。"""
    return bets.sort_values("race_id", kind="stable")


def max_drawdown_yen(bets: pd.DataFrame) -> float:
    """レース単位の収支を時系列に積み上げたときの最大ドローダウン（円）。"""
    if bets.empty:
        return 0.0
    per_race = _race_order(bets).groupby("race_id", sort=False).agg(cost=("cost", "sum"), payout=("payout", "sum"))
    profit = (per_race["payout"] - per_race["cost"]).to_numpy(dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(profit)))
    return float((np.maximum.accumulate(cumulative) - cumulative).max())


def _daily_table(bets: pd.DataFrame) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame(columns=["day", "bets", "stake_yen", "payout_yen", "profit_yen", "roi_pct"])
    work = bets.copy()
    work["day"] = work["race_id"].astype(str).str[:8]
    daily = work.groupby("day").agg(bets=("cost", "size"), stake_yen=("cost", "sum"), payout_yen=("payout", "sum")).reset_index()
    daily["profit_yen"] = daily["payout_yen"] - daily["stake_yen"]
    daily["roi_pct"] = daily["payout_yen"] / daily["stake_yen"] * 100
    return daily


# ---------------------------------------------------------------------------------------------------------
# 要件8: 基本評価 / 要件19: 分散 / 要件20: coverage / 要件21: 日次
# ---------------------------------------------------------------------------------------------------------


def evaluate_candidate(frame: pd.DataFrame, *, ev_ceiling: float | None, mode: str = REFILL,
                       draws: int = BASIC_BOOTSTRAP_DRAWS) -> dict[str, object]:
    """1候補ぶんの基本評価（要件8）。race単位bootstrapの95%CIは既存 bet_summary を再利用する。"""
    target_races = int(frame["race_id"].nunique())
    selected = select_with_ceiling(frame, ev_ceiling=ev_ceiling, mode=mode)
    bets = bets_from_selection(selected)
    purchased = int(bets["race_id"].nunique()) if not bets.empty else 0
    stake = float(bets["cost"].sum()) if not bets.empty else 0.0
    payout = float(bets["payout"].sum()) if not bets.empty else 0.0
    summary = bet_summary(bets[["race_id", "cost", "payout"]] if not bets.empty else bets, target_races, draws=draws)
    ci = summary.get("roi_ci95") or [None, None]
    daily = _daily_table(bets)
    per_race = (_race_order(bets).groupby("race_id", sort=False).agg(cost=("cost", "sum"), payout=("payout", "sum"))
                if not bets.empty else pd.DataFrame(columns=["cost", "payout"]))
    race_profit = (per_race["payout"] - per_race["cost"]) if len(per_race) else pd.Series(dtype=float)
    monthly = None
    if not bets.empty:
        work = bets.copy()
        work["month"] = work["race_id"].astype(str).str[:6]
        m = work.groupby("month").agg(stake=("cost", "sum"), payout=("payout", "sum"))
        monthly = (m["payout"] - m["stake"])
    return {
        "ev_ceiling": ev_ceiling, "mode": mode, "label": candidate_label(ev_ceiling),
        "odds_cap": PRIMARY_ODDS_CAP, "ev_min": PRIMARY_EV_THRESHOLD, "max_points": MAX_POINTS, "stake_per_bet_yen": float(BET_YEN),
        # 要件8
        "target_races": target_races, "purchase_races": purchased, "skipped_races": target_races - purchased,
        "total_bets": int(len(bets)), "hits": int(summary.get("hits", 0)),
        "hit_rate_pct": summary.get("hit_rate_pct"),
        "total_stake_yen": stake, "payout_yen": payout, "profit_yen": payout - stake,
        "roi_pct": summary.get("roi_pct"),
        "avg_bets_per_purchase_race": float(len(bets) / purchased) if purchased else 0.0,
        "max_losing_streak_races": summary.get("max_losing_streak_races"),
        "max_drawdown_yen": max_drawdown_yen(bets),
        "roi_ci95": ci, "roi_ci_lower": ci[0], "roi_ci_upper": ci[1],
        "roi_ci_width": (float(ci[1] - ci[0]) if ci[0] is not None and ci[1] is not None else None),
        # 要件19（分散）
        "race_profit_variance": float(race_profit.var(ddof=1)) if len(race_profit) > 1 else None,
        "daily_profit_variance": float(daily["profit_yen"].var(ddof=1)) if len(daily) > 1 else None,
        "monthly_profit_variance": float(monthly.var(ddof=1)) if monthly is not None and len(monthly) > 1 else None,
        # 要件21（日次）
        "days": int(len(daily)),
        "profitable_day_pct": float((daily["profit_yen"] > 0).mean() * 100) if len(daily) else None,
        "median_daily_profit_yen": float(daily["profit_yen"].median()) if len(daily) else None,
        "worst_day": ({"day": str(daily.loc[daily["profit_yen"].idxmin(), "day"]),
                       "profit_yen": float(daily["profit_yen"].min())} if len(daily) else None),
        "best_day": ({"day": str(daily.loc[daily["profit_yen"].idxmax(), "day"]),
                      "profit_yen": float(daily["profit_yen"].max())} if len(daily) else None),
        # 要件18（外れ値依存）
        "outlier_dependence": outlier_dependence(bets),
    }


def yearly_evaluation(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...], *, ev_ceiling: float | None,
                      mode: str = REFILL) -> dict[str, object]:
    """要件9: 年別（races/bets/hits/ROI/profit/最大連敗/最大DD）＋ worst/best/std。"""
    rows: dict[str, dict[str, object]] = {}
    for year in years:
        if year not in frames_by_year:
            continue
        summary = evaluate_candidate(frames_by_year[year], ev_ceiling=ev_ceiling, mode=mode)
        rows[str(year)] = {k: summary[k] for k in ("target_races", "purchase_races", "total_bets", "hits", "roi_pct",
                                                  "profit_yen", "max_losing_streak_races", "max_drawdown_yen")}
    rois = [r["roi_pct"] for r in rows.values() if r["roi_pct"] is not None]
    return {"by_year": rows, "worst_year_roi_pct": (min(rois) if rois else None), "best_year_roi_pct": (max(rois) if rois else None),
            "yearly_roi_std": (float(np.std(rois, ddof=1)) if len(rois) > 1 else None)}


# ---------------------------------------------------------------------------------------------------------
# 要件10: race-level paired bootstrap（bet単位は禁止）
# ---------------------------------------------------------------------------------------------------------


def _per_race_cost_payout(frame: pd.DataFrame, target_races: np.ndarray, *, ev_ceiling: float | None,
                          mode: str = REFILL) -> pd.DataFrame:
    selected = select_with_ceiling(frame, ev_ceiling=ev_ceiling, mode=mode)
    bets = bets_from_selection(selected)
    if bets.empty:
        return pd.DataFrame({"cost": 0.0, "payout": 0.0}, index=target_races)
    per_race = bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum"))
    return per_race.reindex(target_races, fill_value=0.0)


def paired_bootstrap_ceiling(frame: pd.DataFrame, *, ceiling_a: float | None, ceiling_b: float | None,
                             mode: str = REFILL, draws: int = PAIRED_BOOTSTRAP_DRAWS, seed: int = SEED) -> dict[str, object]:
    """要件10: race単位でresampleした ROI差（a - b）の95%CI。**bet単位のbootstrapはしない。**"""
    target_races = frame["race_id"].unique()
    a = _per_race_cost_payout(frame, target_races, ev_ceiling=ceiling_a, mode=mode)
    b = _per_race_cost_payout(frame, target_races, ev_ceiling=ceiling_b, mode=mode)
    rng = np.random.default_rng(seed)
    ca, pa = a["cost"].to_numpy(), a["payout"].to_numpy()
    cb, pb = b["cost"].to_numpy(), b["payout"].to_numpy()
    n = len(target_races)
    diffs = np.empty(draws, dtype=float)
    for i in range(draws):
        idx = rng.integers(0, n, size=n)
        sum_ca, sum_cb = ca[idx].sum(), cb[idx].sum()
        roi_a = pa[idx].sum() / sum_ca * 100 if sum_ca > 0 else np.nan
        roi_b = pb[idx].sum() / sum_cb * 100 if sum_cb > 0 else np.nan
        diffs[i] = roi_a - roi_b
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return {"n_valid_draws": 0}
    return {"candidate": candidate_label(ceiling_a), "reference": candidate_label(ceiling_b), "unit": "race",
            "n_valid_draws": int(len(diffs)), "mean_roi_diff_pt": float(diffs.mean()),
            "ci95_lower_pt": float(np.quantile(diffs, 0.025)), "ci95_upper_pt": float(np.quantile(diffs, 0.975)),
            "crosses_zero": bool(np.quantile(diffs, 0.025) <= 0 <= np.quantile(diffs, 0.975))}


# ---------------------------------------------------------------------------------------------------------
# 要件11/12: ceilingで何が除外され、何が代わりに入ったか
# ---------------------------------------------------------------------------------------------------------

_KEY_COLUMNS = ["race_id", "a", "b"]


def _combo_stats(part: pd.DataFrame) -> dict[str, object]:
    if part.empty:
        return {"bets": 0}
    realized = part["hit"] * part["odds_final"].fillna(0)
    ev_mean = float(part["ev_projected"].mean())
    return {"bets": int(len(part)), "races": int(part["race_id"].nunique()),
            "predicted_ev_mean": ev_mean, "predicted_final_odds_mean": float(part["predicted_final_odds"].mean()),
            "pair_probability_mean": float(part["pair_probability"].mean()),
            "hits": int(part["hit"].sum()), "actual_hit_rate_pct": float(part["hit"].mean() * 100),
            "stake_yen": float(len(part) * BET_YEN), "payout_yen": float(realized.sum() * BET_YEN),
            "realized_roi_pct": float(realized.mean() * 100),
            "actual_over_predicted_ev": (float(realized.mean()) / ev_mean) if ev_mean > 0 else None}


def exclusion_analysis(frame: pd.DataFrame, *, ev_ceiling: float, mode: str = REFILL) -> dict[str, object]:
    """要件11: baseline A と比べて、何組・何レースが除外され、何組が置換されたか（＋除外組の実績）。"""
    base = select_with_ceiling(frame, ev_ceiling=None, mode=REFILL)
    cand = select_with_ceiling(frame, ev_ceiling=ev_ceiling, mode=mode)
    base_bets, cand_bets = bets_from_selection(base), bets_from_selection(cand)
    excluded = base[base["ev_projected"] > ev_ceiling] if not base.empty else base
    base_keys = set(map(tuple, base[_KEY_COLUMNS].to_numpy())) if not base.empty else set()
    cand_keys = set(map(tuple, cand[_KEY_COLUMNS].to_numpy())) if not cand.empty else set()
    replacement_keys = cand_keys - base_keys
    base_stake = float(base_bets["cost"].sum()) if not base_bets.empty else 0.0
    cand_stake = float(cand_bets["cost"].sum()) if not cand_bets.empty else 0.0
    base_payout = float(base_bets["payout"].sum()) if not base_bets.empty else 0.0
    cand_payout = float(cand_bets["payout"].sum()) if not cand_bets.empty else 0.0
    base_hits = int((base_bets["payout"] > 0).sum()) if not base_bets.empty else 0
    cand_hits = int((cand_bets["payout"] > 0).sum()) if not cand_bets.empty else 0
    return {
        "ev_ceiling": ev_ceiling, "mode": mode,
        "excluded_combo_count": int(len(excluded)),
        "excluded_race_count": int(excluded["race_id"].nunique()) if not excluded.empty else 0,
        "replaced_combo_count": int(len(replacement_keys)),
        "bet_count_diff": int(len(cand_bets) - len(base_bets)),
        "stake_diff_yen": cand_stake - base_stake,
        "hit_diff": cand_hits - base_hits,
        "payout_diff_yen": cand_payout - base_payout,
        "baseline_bets": int(len(base_bets)), "candidate_bets": int(len(cand_bets)),
        "excluded_combos": _combo_stats(excluded),
    }


def replacement_analysis(frame: pd.DataFrame, *, ev_ceiling: float) -> dict[str, object]:
    """要件12: REFILLでtop5に新しく入った代替候補だけの成績（「高EVを切った効果」と「1.00〜1.20帯を
    買った効果」を分離するため）。"""
    base = select_with_ceiling(frame, ev_ceiling=None, mode=REFILL)
    cand = select_with_ceiling(frame, ev_ceiling=ev_ceiling, mode=REFILL)
    if cand.empty:
        return {"bets": 0}
    base_keys = set(map(tuple, base[_KEY_COLUMNS].to_numpy())) if not base.empty else set()
    cand_index = pd.MultiIndex.from_frame(cand[_KEY_COLUMNS])
    is_new = np.array([tuple(k) not in base_keys for k in cand_index])
    replacements = cand[is_new]
    kept = cand[~is_new]
    return {"replacement_combos": _combo_stats(replacements), "kept_combos": _combo_stats(kept)}


# ---------------------------------------------------------------------------------------------------------
# 要件13: EV帯別 honesty（このbinを維持） / 要件14: 高EV過大評価の原因分解
# ---------------------------------------------------------------------------------------------------------


def ev_bin_honesty(frame: pd.DataFrame) -> list[dict[str, object]]:
    """要件13: baseline A（上限なし）の購入対象を5binへ分解して honesty を見る。"""
    selected = select_with_ceiling(frame, ev_ceiling=None, mode=REFILL)
    if selected.empty:
        return []
    band = pd.cut(selected["ev_projected"], EV_BIN_EDGES, labels=EV_BIN_LABELS, include_lowest=True, right=False)
    total_payout = float((selected["hit"] * selected["odds_final"].fillna(0)).sum())
    rows = []
    for label in EV_BIN_LABELS:
        part = selected[band == label]
        if part.empty:
            rows.append({"bin": label, "bets": 0})
            continue
        realized = part["hit"] * part["odds_final"].fillna(0)
        ev_mean = float(part["ev_projected"].mean())
        pay = float(realized.sum())
        rows.append({"bin": label, "bets": int(len(part)), "hits": int(part["hit"].sum()),
                     "predicted_ev_mean": ev_mean, "actual_return_per_yen": float(realized.mean()),
                     "actual_over_predicted_ev": (float(realized.mean()) / ev_mean) if ev_mean > 0 else None,
                     "roi_pct": float(realized.mean() * 100),
                     "payout_share_pct": float(pay / total_payout * 100) if total_payout > 0 else None})
    return rows


def ev_bin_honesty_by_year(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...]) -> dict[str, list[dict]]:
    return {str(y): ev_bin_honesty(frames_by_year[y]) for y in years if y in frames_by_year}


def high_ev_cause(frame: pd.DataFrame) -> dict[str, object]:
    """要件14: EV 1.00-1.05 と EV>=1.20 の比較（確率・市場・オッズ誤差）。既存 high_ev_breakdown を再利用し、
    A/B/C/D の判定を明示する。"""
    block = high_ev_breakdown(frame, PRIMARY_ODDS_CAP, PRIMARY_EV_THRESHOLD)
    high, low = block.get("high_ev_1.20+", {}), block.get("low_ev_1.00-1.05", {})
    verdict = "D_variance_only"
    if high.get("n") and low.get("n"):
        diagnosis = block.get("diagnosis", {})
        prob_bad = bool(diagnosis.get("probability_overestimation"))
        odds_bad = bool(diagnosis.get("odds_overprediction"))
        verdict = ("C_both" if prob_bad and odds_bad else "A_pair_probability" if prob_bad
                   else "B_final_odds_prediction" if odds_bad else "D_variance_only")
    return {**block, "verdict": verdict,
            "verdict_legend": {"A_pair_probability": "pair_probability過大", "B_final_odds_prediction": "predicted_final_odds過大",
                               "C_both": "両方", "D_variance_only": "どちらも明確でない＝高分散の可能性"}}


# ---------------------------------------------------------------------------------------------------------
# 要件15: odds帯とのinteraction / 要件16: rankとのinteraction
# ---------------------------------------------------------------------------------------------------------


def _high_low_split(part: pd.DataFrame) -> dict[str, object]:
    high = part[part["ev_projected"] >= HIGH_EV_FLOOR]
    low = part[part["ev_projected"] < HIGH_EV_FLOOR]
    return {"high_ev_1.20plus": _combo_stats(high), "low_ev_below_1.20": _combo_stats(low)}


def odds_bucket_interaction(frame: pd.DataFrame) -> dict[str, object]:
    """要件15: 高EVの不調が predicted_final_odds帯で変わるか（粗い3バケットだけ）。"""
    selected = select_with_ceiling(frame, ev_ceiling=None, mode=REFILL)
    if selected.empty:
        return {}
    band = pd.cut(selected["predicted_final_odds"], ODDS_BUCKET_EDGES, labels=ODDS_BUCKET_LABELS, include_lowest=True)
    return {label: _high_low_split(selected[band == label]) for label in ODDS_BUCKET_LABELS}


def rank_interaction(frame: pd.DataFrame) -> dict[str, object]:
    """要件16: EV rank 1〜5位ごとに、高EV(>=1.20)と低EVの実績を比べる（rank別購入ルールは作らない）。"""
    selected = select_with_ceiling(frame, ev_ceiling=None, mode=REFILL)
    if selected.empty:
        return {}
    return {str(rank): _high_low_split(selected[selected["ev_rank"] == rank]) for rank in range(1, MAX_POINTS + 1)}


# ---------------------------------------------------------------------------------------------------------
# 要件17: ceilingで除外される組の確率の質（確率モデルが悪いのかEVだけ悪いのか）
# ---------------------------------------------------------------------------------------------------------


def _subset_probability_quality(part: pd.DataFrame) -> dict[str, object]:
    """組レベル（レース単位ではない）の Brier・calibration・市場との差。除外組は散在した部分集合なので
    race単位の指標は使えない。"""
    if part.empty:
        return {"n": 0}
    p = part["pair_probability"].to_numpy(dtype=float)
    q = part["q_um"].to_numpy(dtype=float)
    hit = part["hit"].to_numpy(dtype=float)
    return {"n": int(len(part)), "brier_model": float(np.mean((p - hit) ** 2)), "brier_market": float(np.mean((q - hit) ** 2)),
            "brier_model_minus_market": float(np.mean((p - hit) ** 2) - np.mean((q - hit) ** 2)),
            "predicted_probability_mean": float(p.mean()), "market_probability_mean": float(q.mean()),
            "actual_hit_rate": float(hit.mean()),
            "calibration_gap_model": float(p.mean() - hit.mean()), "calibration_gap_market": float(q.mean() - hit.mean()),
            "calibration_error_model": calibration_error(p, hit, bins=min(20, max(2, len(part) // 25))),
            "log_edge_vs_market_mean": float(np.log(np.clip(p, 1e-12, 1) / np.clip(q, 1e-12, 1)).mean())}


def probability_quality_of_excluded(frame: pd.DataFrame, *, ev_ceiling: float) -> dict[str, object]:
    """要件17: 「確率モデルは正しいがEVだけ悪い」のか「確率自体も怪しい」のかを分離する。"""
    base = select_with_ceiling(frame, ev_ceiling=None, mode=REFILL)
    if base.empty:
        return {}
    excluded = base[base["ev_projected"] > ev_ceiling]
    survived = base[base["ev_projected"] <= ev_ceiling]
    out = {"excluded_by_ceiling": _subset_probability_quality(excluded), "survived_ceiling": _subset_probability_quality(survived)}
    exc, sur = out["excluded_by_ceiling"], out["survived_ceiling"]
    if exc.get("n") and sur.get("n"):
        out["interpretation"] = {
            "probability_itself_suspect": bool(exc["brier_model_minus_market"] > sur["brier_model_minus_market"] + 1e-4),
            "note": "brier_model_minus_market が除外組で悪化していれば確率自体も怪しい。悪化していなければ"
                    "『確率は市場より悪くないのにEVだけ外している』＝オッズ予測か分散の問題",
        }
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件18: 外れ値依存 / 要件20: coverage
# ---------------------------------------------------------------------------------------------------------


def outlier_robustness(frame: pd.DataFrame, *, ev_ceiling: float | None, mode: str = REFILL) -> dict[str, object]:
    bets = bets_from_selection(select_with_ceiling(frame, ev_ceiling=ev_ceiling, mode=mode))
    return outlier_dependence(bets)


def coverage_block(evaluations: dict[str, dict[str, object]]) -> dict[str, object]:
    """要件20: ceilingで購入機会がどれだけ減るか（baseline A比）。"""
    base = evaluations[BASELINE_KEY]
    out = {}
    for key, cell in evaluations.items():
        out[key] = {
            "total_bets": cell["total_bets"], "purchase_races": cell["purchase_races"],
            "total_stake_yen": cell["total_stake_yen"], "avg_bets_per_purchase_race": cell["avg_bets_per_purchase_race"],
            "bets_vs_baseline_pct": (float(cell["total_bets"] / base["total_bets"] * 100) if base["total_bets"] else None),
            "bets_reduction_pct": (float((1 - cell["total_bets"] / base["total_bets"]) * 100) if base["total_bets"] else None),
            "purchase_races_reduction_pct": (float((1 - cell["purchase_races"] / base["purchase_races"]) * 100)
                                             if base["purchase_races"] else None),
            "stake_reduction_pct": (float((1 - cell["total_stake_yen"] / base["total_stake_yen"]) * 100)
                                    if base["total_stake_yen"] else None),
        }
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件22/23: 採用優先順位（ROIは最後）。要件24: 曖昧ならNO-CEILING維持
# ---------------------------------------------------------------------------------------------------------


def priority_flags(dev: dict[str, dict], dev_yearly: dict[str, dict], reference: dict[str, dict],
                   paired_dev: dict[str, dict], coverage: dict[str, dict]) -> dict[str, dict]:
    """要件22の順序で機械判定する（1が最優先、8のpooled ROIは最後）。"""
    base, base_year = dev[BASELINE_KEY], dev_yearly[BASELINE_KEY]
    flags: dict[str, dict] = {}
    for key in CANDIDATES:
        if key == BASELINE_KEY:
            continue
        cell, cell_year = dev[key], dev_yearly[key]
        improved_years = sum(1 for y, row in cell_year["by_year"].items()
                             if row["roi_pct"] is not None and base_year["by_year"][y]["roi_pct"] is not None
                             and row["roi_pct"] > base_year["by_year"][y]["roi_pct"])
        pair = paired_dev.get(key, {})
        flags[key] = {
            "1_dev_years_improved_count": improved_years,
            "1_dev_multi_year_improvement": bool(improved_years >= 2),
            "2_worst_year_roi_not_worse": bool((cell_year["worst_year_roi_pct"] or -np.inf) >= (base_year["worst_year_roi_pct"] or -np.inf)),
            "3_paired_bootstrap_ci_lower_positive": bool((pair.get("ci95_lower_pt") or -np.inf) > 0),
            "4_drawdown_not_worse": bool((cell["max_drawdown_yen"] or np.inf) <= (base["max_drawdown_yen"] or np.inf)),
            "4_losing_streak_not_worse": bool((cell["max_losing_streak_races"] or 10**9) <= (base["max_losing_streak_races"] or 10**9)),
            "5_outlier_dependence_not_worse": bool((cell["outlier_dependence"].get("top5_share_of_payout_pct") or 100.0)
                                                   <= (base["outlier_dependence"].get("top5_share_of_payout_pct") or 100.0)),
            "6_reference_direction_maintained": bool((reference[key]["roi_pct"] or -np.inf) >= (reference[BASELINE_KEY]["roi_pct"] or -np.inf)),
            "7_coverage_kept": bool((coverage[key]["bets_vs_baseline_pct"] or 0.0) >= MIN_COVERAGE_RATIO_VS_BASELINE * 100),
            "8_pooled_roi_diff_pt": (float(cell["roi_pct"] - base["roi_pct"]) if cell["roi_pct"] is not None and base["roi_pct"] is not None else None),
        }
        checks = [flags[key][k] for k in ("1_dev_multi_year_improvement", "2_worst_year_roi_not_worse",
                                          "3_paired_bootstrap_ci_lower_positive", "4_drawdown_not_worse",
                                          "4_losing_streak_not_worse", "5_outlier_dependence_not_worse",
                                          "6_reference_direction_maintained", "7_coverage_kept")]
        flags[key]["passed_checks"] = int(sum(bool(c) for c in checks))
        flags[key]["all_checks_pass"] = bool(all(checks))
    return flags


def choose_forward_candidate(flags: dict[str, dict]) -> dict[str, object]:
    """要件23〜25: 複数項目で現行を上回る候補が無ければ NO-CEILING を維持する（pooled ROIだけの改善では変えない）。"""
    passing = [key for key, f in flags.items() if f["all_checks_pass"]]
    if not passing:
        best = max(flags.items(), key=lambda kv: kv[1]["passed_checks"], default=(None, {}))
        return {"forward_candidate": BASELINE_KEY, "changed": False,
                "reason": "要件22の優先条件をすべて満たす候補が無いため、現行のNO-CEILING（30倍/EV>=1.00/上限なし/最大5点/"
                          "100円均等）を維持する（要件24）。"
                          + (f" 最も条件を満たしたのは {best[0]}（{best[1].get('passed_checks')}/8）。" if best[0] else "")}
    # 2つ以上通った場合は、より緩いceiling（1.50）を優先（購入機会を失いにくい方）
    chosen = sorted(passing, key=lambda k: -(CANDIDATES[k] or np.inf))[0]
    return {"forward_candidate": chosen, "changed": True,
            "reason": f"{chosen} が要件22の優先条件をすべて満たした（複数候補が満たした場合は購入機会を失いにくい"
                      f"緩いceilingを選ぶ）。実際のforward rule変更は人間の承認後（要件26）。"}


def build_freeze_manifest(candidate_key: str, *, pair_model: str = "umaren-pl-v8adj-g080-lam065-m3-v1") -> dict[str, object]:
    """要件26: freezeできる形（**適用はしない**。人間の承認後に別途適用する）。"""
    return {
        "candidate": candidate_key, "pair_model": pair_model, "projection": "PROJECTED-V3（現行。変更なし）",
        "odds_cap": PRIMARY_ODDS_CAP, "ev_minimum": PRIMARY_EV_THRESHOLD, "ev_maximum": CANDIDATES[candidate_key],
        "max_bets": MAX_POINTS, "flat_stake_yen": float(BET_YEN), "selection_order": "odds_cap → ev_minimum → ev_maximum → EV降順 → 最大5点（REFILL）",
        "race_filter": None, "kelly": False,
        "applied": False,
        "note": "forward candidate（『真の最適値』ではない）。実際のforward rule変更は、結果報告後に人間が承認してから行う。",
    }


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl",
            out_path: str = "models/lgbm/evaluations/umaren_v3_ev_ceiling_research.json") -> dict[str, object]:
    started = datetime.now()
    log(f"forward holdout cutoff = {FORWARD_HOLDOUT_CUTOFF}（この日付以降は candidate選択に一切使わない）")
    pairs = load_pairs_holdout_safe(pairs_cache)       # 要件7: ここだけでロードする（guardを必ず通す）
    pairs = pairs[pairs["odds_final"].notna()].reset_index(drop=True)
    frames_by_year = build_frames_by_year(pairs, ALL_YEARS)
    dev_pool = pooled(frames_by_year, DEV_YEARS)
    ref_pool = pooled(frames_by_year, REFERENCE_YEARS)

    log("要件8: development pooled の基本評価（REFILL / NO-REFILL）")
    dev_refill = {key: evaluate_candidate(dev_pool, ev_ceiling=c, mode=REFILL) for key, c in CANDIDATES.items()}
    dev_no_refill = {key: evaluate_candidate(dev_pool, ev_ceiling=c, mode=NO_REFILL) for key, c in CANDIDATES.items()}
    ref_refill = {key: evaluate_candidate(ref_pool, ev_ceiling=c, mode=REFILL) for key, c in CANDIDATES.items()}

    log("要件9: 年別評価")
    yearly_refill = {key: yearly_evaluation(frames_by_year, ALL_YEARS, ev_ceiling=c, mode=REFILL) for key, c in CANDIDATES.items()}
    yearly_dev_only = {key: yearly_evaluation(frames_by_year, DEV_YEARS, ev_ceiling=c, mode=REFILL) for key, c in CANDIDATES.items()}

    log(f"要件10: race-level paired bootstrap（{PAIRED_BOOTSTRAP_DRAWS}回）")
    pairs_to_compare = (("B_minus_A", CANDIDATES["B_CEILING_1.50"], None),
                        ("C_minus_A", CANDIDATES["C_CEILING_1.20"], None),
                        ("C_minus_B", CANDIDATES["C_CEILING_1.20"], CANDIDATES["B_CEILING_1.50"]))
    paired_dev = {name: paired_bootstrap_ceiling(dev_pool, ceiling_a=a, ceiling_b=b) for name, a, b in pairs_to_compare}
    paired_ref = {name: paired_bootstrap_ceiling(ref_pool, ceiling_a=a, ceiling_b=b) for name, a, b in pairs_to_compare}
    paired_dev_by_candidate = {"B_CEILING_1.50": paired_dev["B_minus_A"], "C_CEILING_1.20": paired_dev["C_minus_A"]}

    log("要件11/12: 除外comboと置換combo")
    exclusion = {key: exclusion_analysis(dev_pool, ev_ceiling=CANDIDATES[key], mode=REFILL)
                 for key in ("B_CEILING_1.50", "C_CEILING_1.20")}
    exclusion_no_refill = {key: exclusion_analysis(dev_pool, ev_ceiling=CANDIDATES[key], mode=NO_REFILL)
                           for key in ("B_CEILING_1.50", "C_CEILING_1.20")}
    replacement = {key: replacement_analysis(dev_pool, ev_ceiling=CANDIDATES[key])
                   for key in ("B_CEILING_1.50", "C_CEILING_1.20")}

    log("要件13/14: EV帯honestyと原因分解")
    honesty_dev = ev_bin_honesty(dev_pool)
    honesty_ref = ev_bin_honesty(ref_pool)
    honesty_by_year = ev_bin_honesty_by_year(frames_by_year, ALL_YEARS)
    cause_dev = high_ev_cause(dev_pool)
    cause_ref = high_ev_cause(ref_pool)

    log("要件15/16/17: odds帯・rank・確率の質")
    odds_inter_dev = odds_bucket_interaction(dev_pool)
    odds_inter_ref = odds_bucket_interaction(ref_pool)
    rank_inter_dev = rank_interaction(dev_pool)
    prob_quality = {key: probability_quality_of_excluded(dev_pool, ev_ceiling=CANDIDATES[key])
                    for key in ("B_CEILING_1.50", "C_CEILING_1.20")}

    log("要件18〜22: 外れ値依存・分散・coverage・優先順位")
    coverage = coverage_block(dev_refill)
    coverage_ref = coverage_block(ref_refill)
    flags = priority_flags(dev_refill, yearly_dev_only, ref_refill, paired_dev_by_candidate, coverage)
    decision = choose_forward_candidate(flags)
    manifest = build_freeze_manifest(decision["forward_candidate"])

    result: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "forward_holdout_cutoff": FORWARD_HOLDOUT_CUTOFF,
        "forward_holdout_guarantee": "evaluation_date < 2026-09-25（enforce_no_forward_holdoutで保証。以後どの関数にも渡らない）",
        "fixed_specification": {"snapshot": "5分前", "pair_probability": "現行V8→PL（無変更）", "projection": "PROJECTED-V3（無変更）",
                                "odds_cap": PRIMARY_ODDS_CAP, "ev_minimum": PRIMARY_EV_THRESHOLD, "max_points": MAX_POINTS,
                                "stake_per_bet_yen": float(BET_YEN), "race_filter": None, "kelly": False,
                                "changed_in_this_study": "EV_projectedの上限（ceiling）だけ"},
        "candidate_definitions": {key: {"ev_minimum": PRIMARY_EV_THRESHOLD, "ev_maximum": c,
                                        "description": ("上限なし（現行baseline）" if c is None else f"1.00 <= EV_projected <= {c:.2f}")}
                                  for key, c in CANDIDATES.items()},
        "candidate_count": len(CANDIDATES),
        "dev_years": DEV_YEARS, "reference_years": REFERENCE_YEARS,
        "refill_primary": {"development_pooled": dev_refill, "reference_pooled": ref_refill},
        "no_refill_diagnostic": {"development_pooled": dev_no_refill,
                                 "note": "要件5: メカニズム確認のみ。新しいforward candidateとしては最適化しない。"},
        "yearly_all_years": yearly_refill, "yearly_development_only": yearly_dev_only,
        "paired_bootstrap_development": paired_dev, "paired_bootstrap_reference": paired_ref,
        "exclusion_analysis_refill": exclusion, "exclusion_analysis_no_refill": exclusion_no_refill,
        "replacement_analysis": replacement,
        "ev_bin_honesty_development": honesty_dev, "ev_bin_honesty_reference": honesty_ref,
        "ev_bin_honesty_by_year": honesty_by_year,
        "high_ev_cause_development": cause_dev, "high_ev_cause_reference": cause_ref,
        "odds_bucket_interaction_development": odds_inter_dev, "odds_bucket_interaction_reference": odds_inter_ref,
        "rank_interaction_development": rank_inter_dev,
        "probability_quality_of_excluded": prob_quality,
        "coverage_development": coverage, "coverage_reference": coverage_ref,
        "priority_flags": flags, "priority_order": [
            "1 複数年で改善方向", "2 worst-year ROI", "3 paired bootstrap CI", "4 max drawdown / losing streak",
            "5 外れ値依存", "6 reference 2025-2026で崩れない", "7 coverageを失いすぎない", "8 pooled ROI（最後）"],
        "decision": decision, "freeze_manifest_prepared_not_applied": manifest,
        "elapsed_min": round((datetime.now() - started).total_seconds() / 60, 2),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(f"保存: {out}（{result['elapsed_min']}分）")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="馬連V3 EV ceiling研究（historical research のみ）")
    parser.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    parser.add_argument("--out", default="models/lgbm/evaluations/umaren_v3_ev_ceiling_research.json")
    args = parser.parse_args(argv)
    result = run_all(args.cache, args.out)
    print(f"forward candidate: {result['decision']['forward_candidate']}（changed={result['decision']['changed']}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
