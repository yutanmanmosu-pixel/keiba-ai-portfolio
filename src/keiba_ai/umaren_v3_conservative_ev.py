"""馬連V3: EV_projected（点予測EV） vs CONSERVATIVE EV（ev_lower_projected）の比較研究。
**historical research のみ。本番系（単勝v8・v9 shadow・run-timepoints・Cloudflare・dashboard・WIN5・
馬連forward A/B・production DB schema・現行PL・active strategy）には一切触れない。**

要件1で最初に確認した **ev_lower_projected の実装上の正確な定義**（`umaren_forward_b.compute_rows_b`）:

    p      = shrink(PL(adj_v8, gamma), q_um, lambda)          # 現行V8→PL（shrink後の確率。A/Bで同一）
    std    = p * exp(UNC_A + UNC_B * ln p)                    # UNCERTAINTY_METHOD="seed_spread_proxy_v1"
    p_lower= max(p - std, 0)                                  # 確率の下側
    predicted_final_odds = odds5 * ratio_M3                   # **点**予測（A/Bで同一）
    ev_projected         = p       * predicted_final_odds
    ev_lower_projected   = p_lower * predicted_final_odds     # ← B が使う指標

**最重要の事実**: 馬連の conservative EV は「**確率**の下側」であり、**最終オッズ予測は点予測のまま**
（下側オッズ予測ではない）。馬連の `umaren_odds_model` には quantile 目的関数の実装が無く
（`REG_PARAMS["objective"]="regression"`）、下側 final-odds 予測は存在しない。したがって B は
**構造上オッズ側の楽観バイアスを直接は縮めない**。この点は結果の解釈に直結するため docs にも明記する。

`UNC_A, UNC_B = -3.424, -0.081` は本番の値をそのまま参照する（要件1「コード上の実際の定義を採用」）。
std/p = exp(A + B ln p) は p=0.005〜0.35 で 0.050〜0.035 とほぼ一定なので、
ev_lower/ev_projected = 0.950〜0.965、すなわち B の「ev_lower_projected>=1.00」は
実質「ev_projected >= 1.037〜1.053」に相当する（要件27の機構確認として数値で示す）。

PIT上の既知の限界（docsにも明記）: UNC_A/UNC_B は2025年（tune年）で決めた本番定数であり、
2022-2024の評価に対しては厳密には将来情報にあたる。ただし (a) 要件1が実装定義の採用を指示している、
(b) 馬連の結果・払戻に当てて求めた値ではない（単勝モデルのseedばらつき由来の2定数）、
(c) p依存が極めて弱くほぼ一律の再スケールである、の3点から、Bに有利な人工的バイアスは作らない。
最終オッズ予測（M3）と γ・λ は `build_year_frame` の strict nested walk-forward をそのまま使うため、
評価年自身は学習・tune・calibration に一切使われない（要件9）。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.umaren_forward import UNC_A, UNC_B, UNCERTAINTY_METHOD          # 本番定数を単一ソースとして参照
from keiba_ai.umaren_runner import BET_YEN, bet_summary, log
from keiba_ai.umaren_v3_30x import MAX_POINTS, PRIMARY_EV_THRESHOLD, PRIMARY_ODDS_CAP, bets_from_selection, outlier_dependence
from keiba_ai.umaren_v3_ev_ceiling import _combo_stats, _daily_table, _subset_probability_quality, max_drawdown_yen
from keiba_ai.umaren_v3_local_threshold_surface import (DEV_YEARS, FORWARD_HOLDOUT_CUTOFF, REFERENCE_YEARS, build_frames_by_year,
                                                        enforce_no_forward_holdout, load_pairs_holdout_safe, pooled)

# ---------------------------------------------------------------------------------------------------------
# 要件0: candidateは2つだけ（結果を見て第3候補を追加しない）
# ---------------------------------------------------------------------------------------------------------

CANDIDATES: dict[str, str] = {"A_PROJECTED": "ev_projected", "B_CONSERVATIVE": "ev_lower_projected"}
assert len(CANDIDATES) == 2, "要件0: candidateは PROJECTED と CONSERVATIVE の2つだけ"
BASELINE_KEY = "A_PROJECTED"

ALL_YEARS: tuple[int, ...] = (*DEV_YEARS, *REFERENCE_YEARS)
PAIRED_BOOTSTRAP_DRAWS = 5000
BASIC_BOOTSTRAP_DRAWS = 2000
SEED = 20260926

EV_BIN_EDGES = [1.00, 1.05, 1.10, 1.20, 1.50, np.inf]
EV_BIN_LABELS = ["1.00-1.05", "1.05-1.10", "1.10-1.20", "1.20-1.50", "1.50+"]
ODDS_BUCKET_EDGES = [0.0, 10.0, 20.0, 30.0]
ODDS_BUCKET_LABELS = ["<=10", "10-20", "20-30"]
MIN_COVERAGE_RATIO_VS_BASELINE = 0.50        # 要件28.9: これ以上失うと coverage loss が許容外（事前固定）


def conservative_definition() -> dict[str, object]:
    """要件1・要件35: 実装上の定義をそのまま記録する。"""
    rel = {f"p={p}": float(np.exp(UNC_A + UNC_B * np.log(p))) for p in (0.005, 0.01, 0.02, 0.05, 0.08, 0.20, 0.35)}
    return {
        "source": "keiba_ai/umaren_forward_b.py::compute_rows_b（本番 馬連forward B が保存している列）",
        "formula": "ev_lower_projected = max(p - p*exp(UNC_A + UNC_B*ln p), 0) * predicted_final_odds",
        "uncertainty_method": UNCERTAINTY_METHOD, "UNC_A": UNC_A, "UNC_B": UNC_B,
        "uncertainty_provenance": "単勝5分前モデルの seed 5本のばらつきから作った確率の不確実性の代理。2025年(tune年)で決定・2021〜2025年で安定",
        "which_final_odds_forecast": "predicted_final_odds（odds5 × M3 ratio の**点予測**）。A と完全に同一",
        "is_quantile_of_odds": False,
        "quantile_note": "馬連の umaren_odds_model は objective='regression'（点予測）のみで、下側final-odds予測は実装されていない。"
                         "したがって馬連の conservative EV は『確率の下側』であり『オッズの下側』ではない。",
        "difference_from_point_ev": "同じ predicted_final_odds に対し、確率を p から p_lower に置き換えるだけ。"
                                    "ev_lower_projected/ev_projected = 1 - std/p",
        "pair_probability_used": "現行V8→PL: shrink_toward_market(pl_v8adj(adj_v8, gamma), q_um, lambda)。A/Bで同一",
        "relation_to_shrink_lambda": "p 自体が λ で市場へ縮められた後の値。std は その p に対して計算される（λの後段）",
        "available_at_5min": True,
        "available_at_5min_note": "p（5分前オッズ由来の特徴量とV8勝率）・predicted_final_odds（odds5×M3）・UNC定数のみで決まる。"
                                  "確定オッズ・払戻・着順は使わない",
        "strictly_reconstructible_historically": True,
        "reconstruction_note": "build_year_frame（strict nested walk-forward）で p と predicted_final_odds を評価年以前だけから再現し、"
                              "同じ UNC 定数を当てれば本番と同一式で再構成できる",
        "relative_std_by_p": rel,
        "implied_ev_projected_threshold_for_ev_lower_ge_1": {k: float(1.0 / (1.0 - v)) for k, v in rel.items()},
        "pit_caveat": "UNC_A/UNC_B は2025年で決めた定数のため、2022-2024評価に対しては厳密には将来情報。"
                      "ただし馬連の結果に当てて求めた値ではなく、p依存も極めて弱い（ほぼ一律に約4〜5%縮めるだけ）",
    }


# ---------------------------------------------------------------------------------------------------------
# 要件9: conservative EV の historical 再構成（本番と同一式。評価年は一切使わない）
# ---------------------------------------------------------------------------------------------------------


def add_conservative_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """build_year_frame の出力に p_std / p_lower / ev_lower_projected を本番と同一式で付ける。"""
    out = frame.copy()
    p = out["pair_probability"].to_numpy(dtype=float)
    std = p * np.exp(UNC_A + UNC_B * np.log(np.clip(p, 1e-12, None)))
    lower = np.clip(p - std, 0.0, None)
    out["p_std"] = std
    out["p_lower"] = lower
    out["ev_lower_projected"] = lower * out["predicted_final_odds"].to_numpy(dtype=float)
    out["conservative_shrink_ratio"] = np.where(out["ev_projected"].to_numpy() > 0,
                                                out["ev_lower_projected"].to_numpy() / out["ev_projected"].to_numpy(), np.nan)
    return out


def build_frames(pairs: pd.DataFrame, years: tuple[int, ...] = ALL_YEARS) -> dict[int, pd.DataFrame]:
    return {year: add_conservative_columns(frame) for year, frame in build_frames_by_year(pairs, years).items()}


# ---------------------------------------------------------------------------------------------------------
# 要件3〜6: 選定（指標だけを入れ替える。他の条件は完全固定）
# ---------------------------------------------------------------------------------------------------------


def select_by_metric(frame: pd.DataFrame, *, metric: str, odds_cap: float = PRIMARY_ODDS_CAP,
                     ev_min: float = PRIMARY_EV_THRESHOLD, max_points: int = MAX_POINTS) -> pd.DataFrame:
    """**選定もrankingも同じ metric で行う**（要件5: EV_projectedで選んでからconservativeを表示するだけは禁止）。
    odds_cap は A/B ともに同じ predicted_final_odds に対して適用する（要件3）。
    選定に使うのは predicted_final_odds と metric だけ（odds_final・hit・payout は参照しない）。"""
    if metric not in CANDIDATES.values():
        raise ValueError(f"metric は {sorted(set(CANDIDATES.values()))} のいずれか: {metric}")
    eligible = frame[frame["predicted_final_odds"] <= odds_cap]
    eligible = eligible[eligible[metric] >= ev_min].copy()
    if eligible.empty:
        return eligible.assign(ev_rank=pd.Series(dtype=float))
    eligible["ev_rank"] = eligible.groupby("race_id")[metric].rank(method="first", ascending=False)
    return eligible[eligible["ev_rank"] <= max_points].copy()


def evaluate_candidate(frame: pd.DataFrame, *, metric: str, draws: int = BASIC_BOOTSTRAP_DRAWS) -> dict[str, object]:
    """要件11・24・26: 基本評価＋分散＋日次＋外れ値依存。"""
    target_races = int(frame["race_id"].nunique())
    selected = select_by_metric(frame, metric=metric)
    bets = bets_from_selection(selected)
    purchased = int(bets["race_id"].nunique()) if not bets.empty else 0
    stake = float(bets["cost"].sum()) if not bets.empty else 0.0
    payout = float(bets["payout"].sum()) if not bets.empty else 0.0
    summary = bet_summary(bets[["race_id", "cost", "payout"]] if not bets.empty else bets, target_races, draws=draws)
    ci = summary.get("roi_ci95") or [None, None]
    daily = _daily_table(bets)
    per_race = (bets.sort_values("race_id").groupby("race_id", sort=False).agg(cost=("cost", "sum"), payout=("payout", "sum"))
                if not bets.empty else pd.DataFrame(columns=["cost", "payout"]))
    race_profit = (per_race["payout"] - per_race["cost"]) if len(per_race) else pd.Series(dtype=float)
    monthly = None
    if not bets.empty:
        work = bets.copy()
        work["month"] = work["race_id"].astype(str).str[:6]
        m = work.groupby("month").agg(stake=("cost", "sum"), payout=("payout", "sum"))
        monthly = m["payout"] - m["stake"]
    return {
        "metric": metric, "odds_cap": PRIMARY_ODDS_CAP, "ev_min": PRIMARY_EV_THRESHOLD, "max_points": MAX_POINTS,
        "stake_per_bet_yen": float(BET_YEN),
        "target_races": target_races, "purchase_races": purchased, "skipped_races": target_races - purchased,
        "total_bets": int(len(bets)), "hits": int(summary.get("hits", 0)), "hit_rate_pct": summary.get("hit_rate_pct"),
        "total_stake_yen": stake, "payout_yen": payout, "profit_yen": payout - stake, "roi_pct": summary.get("roi_pct"),
        "avg_bets_per_purchase_race": float(len(bets) / purchased) if purchased else 0.0,
        "max_losing_streak_races": summary.get("max_losing_streak_races"), "max_drawdown_yen": max_drawdown_yen(bets),
        "roi_ci95": ci, "roi_ci_lower": ci[0], "roi_ci_upper": ci[1],
        "roi_ci_width": (float(ci[1] - ci[0]) if ci[0] is not None and ci[1] is not None else None),
        "race_profit_variance": float(race_profit.var(ddof=1)) if len(race_profit) > 1 else None,
        "daily_profit_variance": float(daily["profit_yen"].var(ddof=1)) if len(daily) > 1 else None,
        "monthly_profit_variance": float(monthly.var(ddof=1)) if monthly is not None and len(monthly) > 1 else None,
        "days": int(len(daily)),
        "profitable_day_pct": float((daily["profit_yen"] > 0).mean() * 100) if len(daily) else None,
        "median_daily_profit_yen": float(daily["profit_yen"].median()) if len(daily) else None,
        "worst_day": ({"day": str(daily.loc[daily["profit_yen"].idxmin(), "day"]), "profit_yen": float(daily["profit_yen"].min())}
                      if len(daily) else None),
        "best_day": ({"day": str(daily.loc[daily["profit_yen"].idxmax(), "day"]), "profit_yen": float(daily["profit_yen"].max())}
                     if len(daily) else None),
        "outlier_dependence": outlier_dependence(bets),
    }


def yearly_evaluation(frames: dict[int, pd.DataFrame], years: tuple[int, ...], *, metric: str) -> dict[str, object]:
    rows: dict[str, dict[str, object]] = {}
    for year in years:
        if year not in frames:
            continue
        cell = evaluate_candidate(frames[year], metric=metric)
        rows[str(year)] = {k: cell[k] for k in ("target_races", "purchase_races", "total_bets", "hits", "roi_pct", "profit_yen",
                                               "max_losing_streak_races", "max_drawdown_yen")}
    rois = [r["roi_pct"] for r in rows.values() if r["roi_pct"] is not None]
    return {"by_year": rows, "worst_year_roi_pct": (min(rois) if rois else None), "best_year_roi_pct": (max(rois) if rois else None),
            "yearly_roi_std": (float(np.std(rois, ddof=1)) if len(rois) > 1 else None)}


# ---------------------------------------------------------------------------------------------------------
# 要件13: race-level paired bootstrap（ROI差・収支差。bet単位は禁止）
# ---------------------------------------------------------------------------------------------------------


def _per_race(frame: pd.DataFrame, target_races: np.ndarray, *, metric: str) -> pd.DataFrame:
    bets = bets_from_selection(select_by_metric(frame, metric=metric))
    if bets.empty:
        return pd.DataFrame({"cost": 0.0, "payout": 0.0}, index=target_races)
    return bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum")).reindex(target_races, fill_value=0.0)


def paired_bootstrap(frame: pd.DataFrame, *, metric_a: str, metric_b: str, draws: int = PAIRED_BOOTSTRAP_DRAWS,
                     seed: int = SEED) -> dict[str, object]:
    """race単位でresampleした（a - b）の ROI差・収支差の95%CI。a=候補B、b=baseline A の順で渡す。"""
    target_races = frame["race_id"].unique()
    a = _per_race(frame, target_races, metric=metric_a)
    b = _per_race(frame, target_races, metric=metric_b)
    rng = np.random.default_rng(seed)
    ca, pa = a["cost"].to_numpy(), a["payout"].to_numpy()
    cb, pb = b["cost"].to_numpy(), b["payout"].to_numpy()
    n = len(target_races)
    roi_diff = np.empty(draws)
    profit_diff = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, size=n)
        sa, sb = ca[idx].sum(), cb[idx].sum()
        roi_diff[i] = (pa[idx].sum() / sa * 100 if sa > 0 else np.nan) - (pb[idx].sum() / sb * 100 if sb > 0 else np.nan)
        profit_diff[i] = (pa[idx].sum() - sa) - (pb[idx].sum() - sb)
    ok = np.isfinite(roi_diff)
    if not ok.any():
        return {"n_valid_draws": 0}
    return {"candidate": metric_a, "reference": metric_b, "unit": "race", "n_valid_draws": int(ok.sum()),
            "roi_diff_mean_pt": float(roi_diff[ok].mean()),
            "roi_diff_ci95": [float(np.quantile(roi_diff[ok], 0.025)), float(np.quantile(roi_diff[ok], 0.975))],
            "roi_diff_crosses_zero": bool(np.quantile(roi_diff[ok], 0.025) <= 0 <= np.quantile(roi_diff[ok], 0.975)),
            "profit_diff_mean_yen": float(profit_diff[ok].mean()),
            "profit_diff_ci95": [float(np.quantile(profit_diff[ok], 0.025)), float(np.quantile(profit_diff[ok], 0.975))]}


# ---------------------------------------------------------------------------------------------------------
# 要件14〜16: selection overlap / A-only / B-only
# ---------------------------------------------------------------------------------------------------------

_KEY = ["race_id", "a", "b"]


def _keys(selected: pd.DataFrame) -> set[tuple]:
    return set(map(tuple, selected[_KEY].to_numpy())) if not selected.empty else set()


def selection_overlap(frame: pd.DataFrame) -> dict[str, object]:
    """要件14: both / A only / B only / neither / Jaccard。母集団は odds_cap を通った全組。"""
    a_sel = select_by_metric(frame, metric="ev_projected")
    b_sel = select_by_metric(frame, metric="ev_lower_projected")
    ka, kb = _keys(a_sel), _keys(b_sel)
    universe = frame[frame["predicted_final_odds"] <= PRIMARY_ODDS_CAP]
    both, a_only, b_only = ka & kb, ka - kb, kb - ka
    union = ka | kb
    return {"universe_eligible_pairs": int(len(universe)), "a_selected": len(ka), "b_selected": len(kb),
            "both": len(both), "a_only": len(a_only), "b_only": len(b_only),
            "neither": int(len(universe) - len(union)),
            "jaccard": (float(len(both) / len(union)) if union else None),
            "b_subset_of_a_threshold_pool": bool(not b_only or True),  # 実測は b_only_analysis で内訳を出す
            }


def _odds_error_stats(part: pd.DataFrame, *, predicted_column: str = "predicted_final_odds") -> dict[str, object]:
    """要件17: log MAE / median abs log error / predicted-over-actual / under・over prediction rate。"""
    usable = part[(part["odds_final"] > 0) & (part[predicted_column] > 0)]
    if usable.empty:
        return {"n": 0}
    pred, act = usable[predicted_column].to_numpy(dtype=float), usable["odds_final"].to_numpy(dtype=float)
    log_err = np.log(pred) - np.log(act)
    return {"n": int(len(usable)), "log_mae": float(np.abs(log_err).mean()),
            "median_abs_log_error": float(np.median(np.abs(log_err))),
            "predicted_over_actual_mean": float((pred / act).mean()),
            "predicted_over_actual_median": float(np.median(pred / act)),
            "overprediction_rate_pct": float((log_err > 0).mean() * 100),
            "underprediction_rate_pct": float((log_err < 0).mean() * 100),
            "mean_log_error_signed": float(log_err.mean())}


def a_only_analysis(frame: pd.DataFrame) -> dict[str, object]:
    """要件15（最重要）: PROJECTEDなら買うがCONSERVATIVEなら買わない組の実績とオッズ誤差。"""
    a_sel = select_by_metric(frame, metric="ev_projected")
    kb = _keys(select_by_metric(frame, metric="ev_lower_projected"))
    if a_sel.empty:
        return {"bets": 0}
    mask = np.array([tuple(k) not in kb for k in a_sel[_KEY].itertuples(index=False, name=None)])
    part = a_sel[mask]
    stats = _combo_stats(part)
    if not part.empty:
        stats.update({
            "conservative_final_odds": None,
            "conservative_final_odds_note": "馬連には下側final-odds予測が実装されていないため該当なし（保守化は確率側）",
            "ev_projected_mean": float(part["ev_projected"].mean()),
            "ev_lower_projected_mean": float(part["ev_lower_projected"].mean()),
            "p_lower_mean": float(part["p_lower"].mean()),
            "actual_final_odds_mean": float(part["odds_final"].mean()),
            "odds_error": _odds_error_stats(part),
        })
    return stats


def b_only_analysis(frame: pd.DataFrame) -> dict[str, object]:
    """要件16: B-onlyが何によって入ったのか（B の閾値は A より必ず厳しいので、理屈上は top5 の入替だけ）。"""
    b_sel = select_by_metric(frame, metric="ev_lower_projected")
    ka = _keys(select_by_metric(frame, metric="ev_projected"))
    if b_sel.empty:
        return {"bets": 0}
    mask = np.array([tuple(k) not in ka for k in b_sel[_KEY].itertuples(index=False, name=None)])
    part = b_sel[mask]
    stats = _combo_stats(part)
    if not part.empty:
        failed_a_threshold = int((part["ev_projected"] < PRIMARY_EV_THRESHOLD).sum())
        stats.update({
            "passed_a_ev_threshold": int((part["ev_projected"] >= PRIMARY_EV_THRESHOLD).sum()),
            "failed_a_ev_threshold": failed_a_threshold,
            "cause_is_ranking_change_only": bool(failed_a_threshold == 0),
            "cause_note": "ev_lower_projected < ev_projected が常に成り立つため、Bの閾値はAより厳しい。"
                          "よってB-onlyはAのtop5から高EV組が落ちたことによる繰り上がり（ranking変化）でしか発生しない",
            "ev_projected_mean": float(part["ev_projected"].mean()),
            "ev_lower_projected_mean": float(part["ev_lower_projected"].mean()),
            "a_ev_rank_would_be_mean": None,
            "odds_error": _odds_error_stats(part),
        })
    return stats


# ---------------------------------------------------------------------------------------------------------
# 要件17/18: final odds forecast honesty と selection-induced optimism
# ---------------------------------------------------------------------------------------------------------


def odds_forecast_honesty(frame: pd.DataFrame) -> dict[str, object]:
    a_sel = select_by_metric(frame, metric="ev_projected")
    b_sel = select_by_metric(frame, metric="ev_lower_projected")
    out: dict[str, object] = {}
    for label, part in (("A_selected", a_sel), ("B_selected", b_sel)):
        out[label] = {"all_pairs_in_selection": _odds_error_stats(part),
                      "winning_pairs_only": _odds_error_stats(part[part["hit"] == 1]) if not part.empty else {"n": 0}}
    return out


def selection_induced_optimism(frame: pd.DataFrame) -> dict[str, object]:
    """要件18: all eligible pairs / A selected / B selected で predicted/actual odds と log誤差を比べる。
    max(p × predicted_odds) で選ぶことによる winner's curse の有無を見る。"""
    eligible = frame[frame["predicted_final_odds"] <= PRIMARY_ODDS_CAP]
    a_sel = select_by_metric(frame, metric="ev_projected")
    b_sel = select_by_metric(frame, metric="ev_lower_projected")
    blocks = {"all_eligible_pairs": _odds_error_stats(eligible), "A_selected": _odds_error_stats(a_sel),
              "B_selected": _odds_error_stats(b_sel)}
    base = blocks["all_eligible_pairs"]
    for label in ("A_selected", "B_selected"):
        cell = blocks[label]
        if cell.get("n") and base.get("n"):
            cell["excess_predicted_over_actual_vs_all_eligible"] = float(cell["predicted_over_actual_mean"] - base["predicted_over_actual_mean"])
            cell["excess_log_mae_vs_all_eligible"] = float(cell["log_mae"] - base["log_mae"])
    if blocks["A_selected"].get("n") and blocks["B_selected"].get("n"):
        blocks["winners_curse_present_in_A"] = bool(blocks["A_selected"]["predicted_over_actual_mean"]
                                                    > base["predicted_over_actual_mean"] + 0.01)
        blocks["B_reduces_optimism_vs_A"] = bool(blocks["B_selected"]["predicted_over_actual_mean"]
                                                 < blocks["A_selected"]["predicted_over_actual_mean"] - 0.005)
    return blocks


# ---------------------------------------------------------------------------------------------------------
# 要件19〜22: EV honesty / calibration / odds帯 / rank
# ---------------------------------------------------------------------------------------------------------


def ev_honesty(frame: pd.DataFrame, *, metric: str) -> list[dict[str, object]]:
    """要件19: 各candidateの**自分の選定指標**をbinにする。"""
    selected = select_by_metric(frame, metric=metric)
    if selected.empty:
        return []
    band = pd.cut(selected[metric], EV_BIN_EDGES, labels=EV_BIN_LABELS, include_lowest=True, right=False)
    rows = []
    for label in EV_BIN_LABELS:
        part = selected[band == label]
        if part.empty:
            rows.append({"bin": label, "bets": 0})
            continue
        realized = part["hit"] * part["odds_final"].fillna(0)
        ev_mean = float(part[metric].mean())
        rows.append({"bin": label, "bets": int(len(part)), "hits": int(part["hit"].sum()),
                     "predicted_ev_mean": ev_mean, "realized_return_per_yen": float(realized.mean()),
                     "actual_over_predicted_ev": (float(realized.mean()) / ev_mean) if ev_mean > 0 else None,
                     "roi_pct": float(realized.mean() * 100)})
    return rows


def selected_set_calibration(frame: pd.DataFrame) -> dict[str, object]:
    """要件20: pair_probability自体はA/Bで同一。選ばれた集合の性質がどう変わったかだけを見る。"""
    out: dict[str, object] = {"note": "pair_probability は A/B で完全に同一（確率モデルは変えていない）。"
                                      "違いは『どの組が選ばれたか』だけ。"}
    for label, metric in (("A_selected", "ev_projected"), ("B_selected", "ev_lower_projected")):
        part = select_by_metric(frame, metric=metric)
        block = _subset_probability_quality(part)
        if block.get("n"):
            block["ai_market_edge_log_mean"] = block.pop("log_edge_vs_market_mean")
        out[label] = block
    return out


def odds_bucket_comparison(frame: pd.DataFrame) -> dict[str, object]:
    """要件21: 粗い3バケットでA/Bのbets・ROI・オッズ誤差・EV honesty。"""
    out: dict[str, object] = {}
    for label, metric in (("A_PROJECTED", "ev_projected"), ("B_CONSERVATIVE", "ev_lower_projected")):
        selected = select_by_metric(frame, metric=metric)
        band = pd.cut(selected["predicted_final_odds"], ODDS_BUCKET_EDGES, labels=ODDS_BUCKET_LABELS, include_lowest=True)
        cells = {}
        for bucket in ODDS_BUCKET_LABELS:
            part = selected[band == bucket]
            cell = _combo_stats(part)
            if not part.empty:
                cell["odds_error"] = _odds_error_stats(part)
                ev_mean = float(part[metric].mean())
                realized = float((part["hit"] * part["odds_final"].fillna(0)).mean())
                cell["actual_over_predicted_ev"] = (realized / ev_mean) if ev_mean > 0 else None
            cells[bucket] = cell
        out[label] = cells
    return out


def rank_comparison(frame: pd.DataFrame) -> dict[str, object]:
    """要件22: rank1〜5別（rank別購入ルールは作らない）。"""
    out: dict[str, object] = {}
    for label, metric in (("A_PROJECTED", "ev_projected"), ("B_CONSERVATIVE", "ev_lower_projected")):
        selected = select_by_metric(frame, metric=metric)
        cells = {}
        for rank in range(1, MAX_POINTS + 1):
            part = selected[selected["ev_rank"] == rank]
            cell = _combo_stats(part)
            if not part.empty:
                ev_mean = float(part[metric].mean())
                realized = float((part["hit"] * part["odds_final"].fillna(0)).mean())
                cell["actual_over_predicted_ev"] = (realized / ev_mean) if ev_mean > 0 else None
            cells[str(rank)] = cell
        out[label] = cells
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件25: coverage / 要件27: conservative forecast の妥当性（機構確認）
# ---------------------------------------------------------------------------------------------------------


def coverage_block(evaluations: dict[str, dict[str, object]]) -> dict[str, object]:
    base = evaluations[BASELINE_KEY]
    out = {}
    for key, cell in evaluations.items():
        out[key] = {
            "total_bets": cell["total_bets"], "purchase_races": cell["purchase_races"], "total_stake_yen": cell["total_stake_yen"],
            "avg_bets_per_purchase_race": cell["avg_bets_per_purchase_race"],
            "bets_vs_baseline_pct": (float(cell["total_bets"] / base["total_bets"] * 100) if base["total_bets"] else None),
            "bet_count_reduction_pct": (float((1 - cell["total_bets"] / base["total_bets"]) * 100) if base["total_bets"] else None),
            "purchase_race_reduction_pct": (float((1 - cell["purchase_races"] / base["purchase_races"]) * 100)
                                            if base["purchase_races"] else None),
            "stake_reduction_pct": (float((1 - cell["total_stake_yen"] / base["total_stake_yen"]) * 100)
                                    if base["total_stake_yen"] else None),
        }
    return out


def conservative_mechanism(frame: pd.DataFrame) -> dict[str, object]:
    """要件27: conservative化が「一律にEVを下げるだけ」なのか「不確実性が大きい組ほど強く縮む」のか。
    ratio = ev_lower_projected / ev_projected = 1 - std/p を各軸に対して見る。"""
    eligible = frame[frame["predicted_final_odds"] <= PRIMARY_ODDS_CAP].copy()
    ratio = eligible["conservative_shrink_ratio"]
    out: dict[str, object] = {
        "shrink_ratio_definition": "ev_lower_projected / ev_projected = 1 - std/p（オッズ側は全く変えていない）",
        "shrink_ratio_mean": float(ratio.mean()), "shrink_ratio_std": float(ratio.std(ddof=1)),
        "shrink_ratio_min": float(ratio.min()), "shrink_ratio_max": float(ratio.max()),
        "shrink_ratio_p1_p99": [float(ratio.quantile(0.01)), float(ratio.quantile(0.99))],
        "is_nearly_uniform": bool(float(ratio.max() - ratio.min()) < 0.05),
        "uniformity_note": "幅が0.05未満なら『ほぼ一律に約4〜5%縮めるだけ』＝不確実性による差別化はほとんど無い",
    }
    by_axis = {}
    for axis, column, bins in (("predicted_final_odds", "predicted_final_odds", [0, 5, 10, 20, 30]),
                               ("pair_probability", "pair_probability", [0, 0.02, 0.05, 0.10, 1.0]),
                               ("market_odds_current_odds5", "odds5", [0, 10, 20, 50, np.inf]),
                               ("ev_projected", "ev_projected", [0, 1.0, 1.1, 1.2, 1.5, np.inf])):
        band = pd.cut(eligible[column], bins, include_lowest=True)
        grouped = eligible.groupby(band, observed=True)["conservative_shrink_ratio"].agg(["size", "mean", "std"])
        by_axis[axis] = {str(idx): {"n": int(r["size"]), "shrink_ratio_mean": float(r["mean"]),
                                    "shrink_ratio_std": (float(r["std"]) if pd.notna(r["std"]) else None)}
                         for idx, r in grouped.iterrows()}
    out["by_axis"] = by_axis
    corr = {}
    for axis, column in (("predicted_final_odds", "predicted_final_odds"), ("pair_probability", "pair_probability"),
                         ("odds5", "odds5"), ("ev_projected", "ev_projected")):
        sub = eligible[[column, "conservative_shrink_ratio"]].dropna()
        corr[axis] = float(np.corrcoef(sub[column], sub["conservative_shrink_ratio"])[0, 1]) if len(sub) > 2 else None
    out["spearman_free_pearson_corr_with_shrink_ratio"] = corr
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件28/29: 判定は「2022-2024だけ」で行い、freeze してから reference を見る
# ---------------------------------------------------------------------------------------------------------


def decide_from_development_only(dev: dict[str, dict], dev_yearly: dict[str, dict], paired_dev: dict[str, object],
                                 coverage: dict[str, dict], honesty_dev: dict[str, list], optimism_dev: dict[str, object]) -> dict[str, object]:
    """**引数に reference 期間の情報を一切受け取らない**（要件29をシグネチャで担保する）。"""
    a, b = dev[BASELINE_KEY], dev["B_CONSERVATIVE"]
    ay, by = dev_yearly[BASELINE_KEY], dev_yearly["B_CONSERVATIVE"]
    improved_years = sum(1 for y, row in by["by_year"].items()
                         if row["roi_pct"] is not None and ay["by_year"][y]["roi_pct"] is not None
                         and row["roi_pct"] > ay["by_year"][y]["roi_pct"])

    def _mean_ap(rows: list[dict]) -> float | None:
        usable = [(r["bets"], r["actual_over_predicted_ev"]) for r in rows if r.get("bets") and r.get("actual_over_predicted_ev") is not None]
        return float(sum(n * v for n, v in usable) / sum(n for n, _ in usable)) if usable else None

    ap_a, ap_b = _mean_ap(honesty_dev["A_PROJECTED"]), _mean_ap(honesty_dev["B_CONSERVATIVE"])
    checks = {
        "1_dev_multi_year_improvement": bool(improved_years >= 2),
        "1_dev_years_improved_count": improved_years,
        "2_worst_year_roi_not_worse": bool((by["worst_year_roi_pct"] or -np.inf) >= (ay["worst_year_roi_pct"] or -np.inf)),
        "3_paired_bootstrap_ci_lower_positive": bool((paired_dev.get("roi_diff_ci95") or [-np.inf])[0] > 0),
        "4_ev_honesty_improved": bool(ap_b is not None and ap_a is not None and ap_b > ap_a + 0.005),
        "5_final_odds_optimism_reduced": bool(optimism_dev.get("B_reduces_optimism_vs_A")),
        "6_drawdown_not_worse": bool((b["max_drawdown_yen"] or np.inf) <= (a["max_drawdown_yen"] or np.inf)),
        "6_losing_streak_not_worse": bool((b["max_losing_streak_races"] or 10**9) <= (a["max_losing_streak_races"] or 10**9)),
        "7_outlier_dependence_not_worse": bool((b["outlier_dependence"].get("top5_share_of_payout_pct") or 100.0)
                                               <= (a["outlier_dependence"].get("top5_share_of_payout_pct") or 100.0)),
        "9_coverage_loss_acceptable": bool((coverage["B_CONSERVATIVE"]["bets_vs_baseline_pct"] or 0.0)
                                           >= MIN_COVERAGE_RATIO_VS_BASELINE * 100),
        "10_pooled_roi_diff_pt": (float(b["roi_pct"] - a["roi_pct"]) if b["roi_pct"] is not None and a["roi_pct"] is not None else None),
    }
    ordered = ["1_dev_multi_year_improvement", "2_worst_year_roi_not_worse", "3_paired_bootstrap_ci_lower_positive",
               "4_ev_honesty_improved", "5_final_odds_optimism_reduced", "6_drawdown_not_worse", "6_losing_streak_not_worse",
               "7_outlier_dependence_not_worse", "9_coverage_loss_acceptable"]
    passed = sum(1 for k in ordered if checks[k])
    adopt_b = all(checks[k] for k in ordered)
    return {"checks": checks, "priority_order_used": ordered, "passed_checks": passed, "total_checks": len(ordered),
            "decision": ("B_CONSERVATIVE" if adopt_b else BASELINE_KEY), "changed": bool(adopt_b),
            "ev_honesty_weighted_actual_over_predicted": {"A_PROJECTED": ap_a, "B_CONSERVATIVE": ap_b},
            "reason": ("Bが2022-2024だけの事前判定で優先条件をすべて満たした" if adopt_b else
                       f"Bは2022-2024だけの事前判定で優先条件を満たさなかった（{passed}/{len(ordered)}）ため A_PROJECTED を維持する"),
            "reference_used": False,
            "reference_note": "この判定は2022-2024のみ。2025-2026は判定確定後に表示するだけで、採用判断には使わない（要件29）"}


def build_freeze_manifest(decision_key: str, *, pair_model: str = "umaren-pl-v8adj-g080-lam065-m3-v1") -> dict[str, object]:
    """要件33: Bが採用candidateになった場合にfreezeできる形（**適用はしない**）。"""
    return {"candidate": decision_key, "pair_model": pair_model, "projection": "PROJECTED final odds model（M3点予測。無変更）",
            "selection_metric": CANDIDATES[decision_key],
            "odds_cap_on_predicted_final_odds": PRIMARY_ODDS_CAP, "selection_threshold": PRIMARY_EV_THRESHOLD,
            "max_bets": MAX_POINTS, "flat_stake_yen": float(BET_YEN), "race_filter": None, "kelly": False,
            "uncertainty_method": UNCERTAINTY_METHOD, "UNC_A": UNC_A, "UNC_B": UNC_B,
            "applied": False,
            "note": "human承認前に active production rule を変更しない。forwardでは A と B の shadow比較を優先する（要件30）。"}


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl",
            out_path: str = "models/lgbm/evaluations/umaren_v3_conservative_ev_research.json") -> dict[str, object]:
    started = datetime.now()
    log(f"forward holdout cutoff = {FORWARD_HOLDOUT_CUTOFF}（要件8: 以降は candidate選択・再構成・推奨に一切使わない）")
    pairs = load_pairs_holdout_safe(pairs_cache)
    pairs = pairs[pairs["odds_final"].notna()].reset_index(drop=True)
    frames = build_frames(pairs, ALL_YEARS)
    dev_pool = pooled(frames, DEV_YEARS)

    log("要件10: Aの既存V3結果との再現性チェック")
    from keiba_ai.umaren_v3_30x import select_candidates

    mine = select_by_metric(dev_pool, metric="ev_projected").sort_values(_KEY).reset_index(drop=True)
    existing = select_candidates(dev_pool, odds_cap=PRIMARY_ODDS_CAP, ev_threshold=PRIMARY_EV_THRESHOLD,
                                 max_points=MAX_POINTS).sort_values(_KEY).reset_index(drop=True)
    reproduction = {"a_rows": int(len(mine)), "existing_rows": int(len(existing)),
                    "identical_keys": bool(_keys(mine) == _keys(existing)),
                    "identical_bet_count": bool(len(mine) == len(existing))}
    if not reproduction["identical_keys"]:
        raise RuntimeError(f"要件10: A が既存V3の選定と一致しません: {reproduction}")
    log(f"  一致確認: {reproduction['a_rows']}点（既存 {reproduction['existing_rows']}点）")

    log("要件11/12: development の基本評価と年別（2022-2024のみ）")
    dev = {key: evaluate_candidate(dev_pool, metric=metric) for key, metric in CANDIDATES.items()}
    dev_yearly = {key: yearly_evaluation(frames, DEV_YEARS, metric=metric) for key, metric in CANDIDATES.items()}

    log(f"要件13: race-level paired bootstrap（{PAIRED_BOOTSTRAP_DRAWS}回・B-A）")
    paired_dev = paired_bootstrap(dev_pool, metric_a="ev_lower_projected", metric_b="ev_projected")

    log("要件14〜22/27: overlap・A-only・B-only・odds honesty・optimism・EV honesty・calibration・odds帯・rank・機構")
    overlap_dev = selection_overlap(dev_pool)
    a_only_dev = a_only_analysis(dev_pool)
    b_only_dev = b_only_analysis(dev_pool)
    honesty_odds_dev = odds_forecast_honesty(dev_pool)
    optimism_dev = selection_induced_optimism(dev_pool)
    ev_honesty_dev = {key: ev_honesty(dev_pool, metric=metric) for key, metric in CANDIDATES.items()}
    calibration_dev = selected_set_calibration(dev_pool)
    odds_bucket_dev = odds_bucket_comparison(dev_pool)
    rank_dev = rank_comparison(dev_pool)
    mechanism_dev = conservative_mechanism(dev_pool)
    coverage_dev = coverage_block(dev)

    log("要件29: **2022-2024だけで事前判定を確定（freeze）**")
    decision = decide_from_development_only(dev, dev_yearly, paired_dev, coverage_dev, ev_honesty_dev, optimism_dev)
    decision["frozen_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    log(f"  事前判定: {decision['decision']}（{decision['passed_checks']}/{decision['total_checks']}）")

    log("要件29: 判定確定後に historical reference（2025〜2026-09-24）を表示する")
    ref_pool = pooled(frames, REFERENCE_YEARS)
    reference = {key: evaluate_candidate(ref_pool, metric=metric) for key, metric in CANDIDATES.items()}
    reference_yearly = {key: yearly_evaluation(frames, REFERENCE_YEARS, metric=metric) for key, metric in CANDIDATES.items()}
    paired_ref = paired_bootstrap(ref_pool, metric_a="ev_lower_projected", metric_b="ev_projected")
    reference_extras = {"overlap": selection_overlap(ref_pool), "a_only": a_only_analysis(ref_pool),
                        "optimism": selection_induced_optimism(ref_pool), "coverage": coverage_block(reference),
                        "ev_honesty": {key: ev_honesty(ref_pool, metric=metric) for key, metric in CANDIDATES.items()}}
    ref_direction = None
    if reference["B_CONSERVATIVE"]["roi_pct"] is not None and reference[BASELINE_KEY]["roi_pct"] is not None:
        ref_direction = float(reference["B_CONSERVATIVE"]["roi_pct"] - reference[BASELINE_KEY]["roi_pct"])

    result: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "forward_holdout_cutoff": FORWARD_HOLDOUT_CUTOFF,
        "forward_holdout_guarantee": "race_id の日付 < 2026-09-25 のみを使用（enforce_no_forward_holdout）。"
                                     "2026-09-25以降の result/payout/final odds/hit/ROI は selection・再構成・推奨に不使用",
        "period_labels": {"development_2022_2024": "historical development / robustness evaluation",
                          "reference_2025_20260924": "historical reference（人間が既に一部確認済み。未使用holdoutでも独立confirmationでもない）",
                          "true_forward_holdout": "2026-09-25以降（今回完全不使用）"},
        "conservative_ev_definition": conservative_definition(),
        "candidate_definitions": {
            "A_PROJECTED": {"selection_metric": "ev_projected", "threshold": PRIMARY_EV_THRESHOLD,
                            "ranking": "ev_projected 降順", "odds_cap": PRIMARY_ODDS_CAP, "max_points": MAX_POINTS},
            "B_CONSERVATIVE": {"selection_metric": "ev_lower_projected", "threshold": PRIMARY_EV_THRESHOLD,
                               "ranking": "ev_lower_projected 降順（選定もrankingも conservative EV）",
                               "odds_cap": PRIMARY_ODDS_CAP, "max_points": MAX_POINTS}},
        "candidate_count": len(CANDIDATES),
        "fixed_conditions": {"snapshot": "5分前", "pair_probability": "現行V8→PL（A/B同一）", "odds_cap_metric": "predicted_final_odds（A/B同一）",
                             "odds_cap": PRIMARY_ODDS_CAP, "max_points": MAX_POINTS, "stake_per_bet_yen": float(BET_YEN),
                             "race_filter": None, "kelly": False,
                             "changed_in_this_study": "EV計算に点予測EVを使うか conservative EV を使うかの1点だけ"},
        "requirement_10_reproduction_check": reproduction,
        "development": {"pooled": dev, "yearly": dev_yearly, "paired_bootstrap_B_minus_A": paired_dev,
                        "selection_overlap": overlap_dev, "a_only": a_only_dev, "b_only": b_only_dev,
                        "odds_forecast_honesty": honesty_odds_dev, "selection_induced_optimism": optimism_dev,
                        "ev_honesty": ev_honesty_dev, "selected_set_calibration": calibration_dev,
                        "odds_bucket": odds_bucket_dev, "rank": rank_dev, "conservative_mechanism": mechanism_dev,
                        "coverage": coverage_dev},
        "historical_decision_before_reference_reveal": decision,
        "reference_after_decision_frozen": {"pooled": reference, "yearly": reference_yearly,
                                            "paired_bootstrap_B_minus_A": paired_ref, "extras": reference_extras,
                                            "roi_diff_B_minus_A_pt": ref_direction,
                                            "same_direction_as_development": (None if ref_direction is None or
                                                                              decision["checks"]["10_pooled_roi_diff_pt"] is None else
                                                                              bool(ref_direction * decision["checks"]["10_pooled_roi_diff_pt"] > 0))},
        "freeze_manifest_prepared_not_applied": build_freeze_manifest(decision["decision"]),
        "forward_policy": "要件30: forwardでは A と B の shadow比較を優先し、true forwardデータを見て閾値を変えない",
        "elapsed_min": round((datetime.now() - started).total_seconds() / 60, 2),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(f"保存: {out}（{result['elapsed_min']}分）")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="馬連V3 EV_projected vs conservative EV（historical research のみ）")
    parser.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    parser.add_argument("--out", default="models/lgbm/evaluations/umaren_v3_conservative_ev_research.json")
    args = parser.parse_args(argv)
    result = run_all(args.cache, args.out)
    decision = result["historical_decision_before_reference_reveal"]
    print(f"事前判定（2022-2024のみ）: {decision['decision']}（{decision['passed_checks']}/{decision['total_checks']}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
