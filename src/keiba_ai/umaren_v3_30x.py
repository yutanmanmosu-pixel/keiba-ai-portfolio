"""馬連の新しい戦略候補「UMAREN-V3-30X-EV」の研究。**historical research のみ。本番購入ルールにはしない。**

既存の馬連Bモデル（`umaren-pl-v8adj-g080-lam065-m3-v1`。λ補正＋M3型の確定オッズ予測）を**再学習せずそのまま
利用する**。モデル自体を作り直すのではなく、既存モデルの出力（pair_probability・predicted_final_odds・
EV_projected）を土台に、購入対象の選び方（点数選択ロジック）だけを新しく検証する。

**primary rule（事前に固定。結果を見てから選び直さない）**: 「UMAREN-V3-30X-EV」
- 条件1: predicted_final_odds <= 30.0（**予測**最終オッズ。実際の確定オッズでも5分前現在オッズでもない）
- 条件2: EV_projected >= 1.00
- 両方満たす組を EV_projected 降順に並べ、候補1組→1点・2組→2点・…・5組以上→上位5点（最大5点）
- 候補0組のレースは見送り（無理に最低1点買わない）
- 1点100円・均等買い（Kelly・EV比例配分はしない）

**PIT/リーク厳守**: 購入対象の選定は `pair_probability` / `predicted_final_odds` / `EV_projected`
（すべて5分前までの情報から作られる）だけで決める。実際の確定オッズ・払戻・着順・発走後情報は選定に一切使わず、
選定を固定した後にだけ結果を結合する（`build_year_frame` が結果列(`odds_final`/`hit`)を保持するのは
「後から評価するため」であり、`select_candidates` はそれらの列を一切参照しない。`docs/umaren_v3_30x_strategy.md`
§PITテスト・`tests/test_umaren_v3_30x.py` で確認する）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.umaren_odds_model import LIVE_DRIFT_FEATURES, fit_lambda, pl_v8adj, predict_ratios, shrink_toward_market
from keiba_ai.umaren_runner import (BET_YEN, EVAL_YEARS, FLOOR, REFERENCE_YEARS, bet_summary, calibration_error, compare_to_market,
                                    fit_gamma, log, probability_metrics, race_log_loss)

MODEL_VERSION_B = "umaren-pl-v8adj-g080-lam065-m3-v1"
PRIMARY_ODDS_CAP = 30.0
PRIMARY_EV_THRESHOLD = 1.00
MAX_POINTS = 5
EV_THRESHOLD_GRID: tuple[float, ...] = (1.00, 1.05, 1.10, 1.15, 1.20)  # 要件9。primaryのEV閾値のまわりだけ（grid searchはしない）
ODDS_CAP_GRID: tuple[float | None, ...] = (20.0, 30.0, 40.0, None)     # 要件9。primaryのオッズ上限のまわりだけ
ODDS_BAND_EDGES = [0, 10, 20, 30, 50, 100, np.inf]
ODDS_BAND_LABELS = ["0-10", "10-20", "20-30", "30-50", "50-100", "100+"]
EV_HONESTY_BINS = [1.00, 1.05, 1.10, 1.20, 1.40, np.inf]
EV_HONESTY_LABELS = ["1.00-1.05", "1.05-1.10", "1.10-1.20", "1.20-1.40", "1.40+"]
BASELINE_DEFINITIONS: dict[str, dict[str, object]] = {
    "A_traditional_no_cap": {"odds_cap": None, "ev_threshold": 1.00, "max_points": 5},
    "B_primary_30x": {"odds_cap": 30.0, "ev_threshold": 1.00, "max_points": 5},
    "C_30x_top1": {"odds_cap": 30.0, "ev_threshold": 1.00, "max_points": 1},
    "D_30x_top3": {"odds_cap": 30.0, "ev_threshold": 1.00, "max_points": 3},
    "E_30x_top5": {"odds_cap": 30.0, "ev_threshold": 1.00, "max_points": 5},
}


# ---------------------------------------------------------------------------------------------------------
# 既存Bモデルの出力を年ごとに再現する（再学習ではなく、既存の strict nested walk-forward をそのまま使う）
# ---------------------------------------------------------------------------------------------------------


def build_year_frame(pairs: pd.DataFrame, year: int) -> pd.DataFrame:
    """評価年 year の各組に、既存Bモデル（λ補正＋M3）と数学的に同じ pair_probability・predicted_final_odds・
    EV_projected を付与して返す（`umaren_forward_b.compute_rows_b` と同じ式。`umaren_odds_model.run()` の
    strict nested walk-forward をそのまま踏襲。year自身のデータは学習・γ・λのどれにも使わない）。"""
    fit = predict_ratios(pairs, year, features=LIVE_DRIFT_FEATURES)
    test, tune, ratios = fit["test"], fit["tune"], fit["ratios"]
    gamma = fit_gamma(tune, "adj_v8_a", "adj_v8_b")
    p_a = pl_v8adj(test, gamma)
    lam = fit_lambda(tune, pl_v8adj(tune, gamma))
    p_s = shrink_toward_market(p_a, test["q_um"].to_numpy(), test["race_id"].to_numpy(), lam)
    predicted_final_odds = test["odds5"].to_numpy() * ratios["M3"]
    out = test.copy()
    out["year_eval"] = year
    out["pair_probability"] = p_s
    out["predicted_final_odds"] = predicted_final_odds
    out["ev_projected"] = p_s * predicted_final_odds
    out["ev_current"] = p_s * test["odds5"].to_numpy()
    out["gamma"], out["shrink_lambda"] = gamma, lam
    out["a_str"] = out["a"].astype(int).map(lambda v: f"{v:02d}")
    out["b_str"] = out["b"].astype(int).map(lambda v: f"{v:02d}")
    return out


def build_pooled_frame(pairs_cache: str = "data/umaren/pairs_cache.pkl",
                       years: tuple[int, ...] = (*EVAL_YEARS, *REFERENCE_YEARS)) -> pd.DataFrame:
    pairs, _ = pd.read_pickle(pairs_cache)
    pairs = pairs[pairs["odds_final"].notna()].reset_index(drop=True)
    frames = []
    for year in years:
        log(f"B相当の再現（既存モデルの再学習ではなく、strict nested walk-forwardの再現）: {year}年…")
        frames.append(build_year_frame(pairs, year))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------
# 要件2/4: primary rule（predicted_final_odds上限×EV閾値×EV降順×最大点数）の選定
# ---------------------------------------------------------------------------------------------------------


def select_candidates(frame: pd.DataFrame, *, odds_cap: float | None, ev_threshold: float, max_points: int = MAX_POINTS) -> pd.DataFrame:
    """**選定に使うのは predicted_final_odds と ev_projected だけ**（要件17。odds_final・hit は一切参照しない）。
    条件を満たす組が0のレースはそもそも出てこない（見送り。無理に1点買わない）。"""
    eligible = frame if odds_cap is None else frame[frame["predicted_final_odds"] <= odds_cap]
    eligible = eligible[eligible["ev_projected"] >= ev_threshold].copy()
    if eligible.empty:
        return eligible.assign(ev_rank=pd.Series(dtype=float))
    eligible["ev_rank"] = eligible.groupby("race_id")["ev_projected"].rank(method="first", ascending=False)
    return eligible[eligible["ev_rank"] <= max_points].copy()


def bets_from_selection(selected: pd.DataFrame) -> pd.DataFrame:
    """1行=1点。cost=100円固定（均等買い。Kelly・EV比例配分はしない）。payoutは選定後に結合した結果列から作る。
    ev_current（=pair_probability×odds5）も併せて持つ（CURRENT-V3系の分析で使う。選定ロジック自体には使わない）。"""
    if selected.empty:
        return pd.DataFrame(columns=["race_id", "a", "b", "ev_rank", "points_in_race", "predicted_final_odds", "ev_projected",
                                     "ev_current", "pair_probability", "odds5", "odds_final", "hit", "cost", "payout"])
    bets = selected[["race_id", "a", "b", "ev_rank", "predicted_final_odds", "ev_projected", "ev_current", "pair_probability", "odds5",
                     "odds_final", "hit"]].copy()
    bets["cost"] = float(BET_YEN)
    bets["payout"] = bets["hit"].to_numpy() * bets["odds_final"].fillna(0).to_numpy() * BET_YEN
    bets["points_in_race"] = bets.groupby("race_id")["race_id"].transform("size")
    return bets


def evaluate_strategy(frame: pd.DataFrame, *, odds_cap: float | None, ev_threshold: float, max_points: int = MAX_POINTS,
                      bootstrap_draws: int = 2000) -> dict[str, object]:
    """要件6相当の1本ぶんの集計（bet_summaryを再利用。cost/payout/収支は追加で計算する）。"""
    target_races = int(frame["race_id"].nunique())
    selected = select_candidates(frame, odds_cap=odds_cap, ev_threshold=ev_threshold, max_points=max_points)
    bets = bets_from_selection(selected)
    purchased_races = int(bets["race_id"].nunique()) if not bets.empty else 0
    points_per_race = bets.groupby("race_id").size() if not bets.empty else pd.Series(dtype=int)
    cost_total = float(bets["cost"].sum()) if not bets.empty else 0.0
    payout_total = float(bets["payout"].sum()) if not bets.empty else 0.0
    summary = bet_summary(bets[["race_id", "cost", "payout"]] if not bets.empty else bets, target_races, draws=bootstrap_draws)
    return {"odds_cap": odds_cap, "ev_threshold": ev_threshold, "max_points": max_points, "target_races": target_races,
           "purchased_races": purchased_races, "skipped_races": target_races - purchased_races,
           "total_points": int(len(bets)), "avg_points_per_purchased_race": float(len(bets) / purchased_races) if purchased_races else 0.0,
           "races_by_point_count": {str(n): int((points_per_race == n).sum()) for n in range(1, max_points + 1)},
           "stake_yen": cost_total, "payout_yen": payout_total, "profit_yen": payout_total - cost_total, **summary}


# ---------------------------------------------------------------------------------------------------------
# 要件5: predicted_final_odds帯別の記述統計（購入戦略とは独立。オッズ上限そのものの効果を先に見る）
# ---------------------------------------------------------------------------------------------------------


def odds_band_table(frame: pd.DataFrame) -> list[dict[str, object]]:
    band = pd.cut(frame["predicted_final_odds"], ODDS_BAND_EDGES, labels=ODDS_BAND_LABELS)
    rows = []
    for label in ODDS_BAND_LABELS:
        sub = frame[band == label]
        if sub.empty:
            continue
        ai_mean = float(sub["pair_probability"].mean())
        hit_rate = float(sub["hit"].mean())
        ev_mean = float(sub["ev_projected"].mean())
        realized = float((sub["hit"] * sub["odds_final"].fillna(0)).mean())
        rows.append({"band": label, "n": int(len(sub)), "hits": int(sub["hit"].sum()), "ai_probability_mean": ai_mean,
                    "actual_hit_rate": hit_rate, "actual_over_ai": (hit_rate / ai_mean) if ai_mean > 0 else None,
                    "ev_projected_mean": ev_mean, "actual_return_over_predicted_ev": (realized / ev_mean) if ev_mean > 0 else None})
    return rows


# ---------------------------------------------------------------------------------------------------------
# 要件7: 購入点数別（1〜5点） / 要件8: レース内EV順位別（1〜5位）
# ---------------------------------------------------------------------------------------------------------


def points_breakdown(bets: pd.DataFrame, max_points: int = MAX_POINTS) -> dict[str, object]:
    out: dict[str, object] = {}
    for n in range(1, max_points + 1):
        sub = bets[bets["points_in_race"] == n]
        if sub.empty:
            out[str(n)] = {"races": 0}
            continue
        out[str(n)] = {"races": int(sub["race_id"].nunique()), "hits": int(sub["hit"].sum()),
                       "roi_pct": float(sub["payout"].sum() / sub["cost"].sum() * 100),
                       "avg_ev_projected": float(sub["ev_projected"].mean()), "avg_predicted_final_odds": float(sub["predicted_final_odds"].mean()),
                       "avg_actual_final_odds": float(sub["odds_final"].mean())}
    return out


def rank_breakdown(bets: pd.DataFrame, max_points: int = MAX_POINTS) -> dict[str, object]:
    out: dict[str, object] = {}
    for rank in range(1, max_points + 1):
        sub = bets[bets["ev_rank"] == rank]
        if sub.empty:
            out[str(rank)] = {"bets": 0}
            continue
        realized = (sub["hit"] * sub["odds_final"].fillna(0))
        cal_bins = max(1, min(20, len(sub) // 20))  # データが少ないrank（rank5等）でも空binによるNaNを避ける
        out[str(rank)] = {"bets": int(len(sub)), "hits": int(sub["hit"].sum()), "roi_pct": float(sub["payout"].sum() / sub["cost"].sum() * 100),
                          "avg_predicted_ev": float(sub["ev_projected"].mean()), "actual_return_mean": float(realized.mean()),
                          "actual_return_over_predicted_ev": float(realized.mean() / sub["ev_projected"].mean()),
                          "calibration_error_vs_hit": calibration_error(sub["pair_probability"].to_numpy(), sub["hit"].to_numpy(dtype=float),
                                                                        bins=cal_bins)}
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件14: EV_projected帯の正直さ（EVが高いほどactual returnも高いか）
# ---------------------------------------------------------------------------------------------------------


def ev_honesty_table(frame: pd.DataFrame, *, odds_cap: float = PRIMARY_ODDS_CAP) -> list[dict[str, object]]:
    sub = frame[(frame["predicted_final_odds"] <= odds_cap) & (frame["ev_projected"] >= EV_HONESTY_BINS[0])]
    band = pd.cut(sub["ev_projected"], EV_HONESTY_BINS, labels=EV_HONESTY_LABELS, include_lowest=True)
    rows = []
    for label in EV_HONESTY_LABELS:
        part = sub[band == label]
        if len(part) < 20:
            continue
        realized = float((part["hit"] * part["odds_final"].fillna(0)).mean())
        ev_mean = float(part["ev_projected"].mean())
        rows.append({"bin": label, "n": int(len(part)), "ev_projected_mean": ev_mean, "actual_return_mean": realized,
                    "actual_over_predicted": (realized / ev_mean) if ev_mean > 0 else None})
    return rows


# ---------------------------------------------------------------------------------------------------------
# 要件15: predicted_final_odds<=30 に限定した確率calibration
# ---------------------------------------------------------------------------------------------------------


def probability_calibration_capped(frame: pd.DataFrame, *, odds_cap: float = PRIMARY_ODDS_CAP) -> dict[str, object]:
    sub = frame[frame["predicted_final_odds"] <= odds_cap]
    p = sub["pair_probability"].to_numpy()
    return {"n": int(len(sub)), **probability_metrics(sub, p), "vs_market": compare_to_market(sub, p, sub["q_um"].to_numpy())}


# ---------------------------------------------------------------------------------------------------------
# 要件16: predicted_final_odds<=30 と >30 での予測最終オッズ誤差
# ---------------------------------------------------------------------------------------------------------


def _odds_error_block(sub: pd.DataFrame) -> dict[str, object]:
    actual, pred = sub["odds_final"].to_numpy(), sub["predicted_final_odds"].to_numpy()
    mask = np.isfinite(actual) & (actual > 0) & np.isfinite(pred) & (pred > 0)
    if not mask.any():
        return {"n": 0}
    log_err = np.abs(np.log(pred[mask]) - np.log(actual[mask]))
    abs_err = np.abs(pred[mask] - actual[mask])
    winners = sub[sub["hit"] == 1]
    wa, wp = winners["odds_final"].to_numpy(), winners["predicted_final_odds"].to_numpy()
    wmask = np.isfinite(wa) & (wa > 0) & np.isfinite(wp) & (wp > 0)
    return {"n": int(mask.sum()), "log_mae": float(log_err.mean()), "mae": float(abs_err.mean()),
           "predicted_over_actual_mean": float((pred[mask] / actual[mask]).mean()),
           "winner_combination_only": {"n": int(wmask.sum()), "log_mae": float(np.abs(np.log(wp[wmask]) - np.log(wa[wmask])).mean())
                                       if wmask.any() else None}}


def final_odds_error_by_cap(frame: pd.DataFrame, *, odds_cap: float = PRIMARY_ODDS_CAP) -> dict[str, object]:
    return {"predicted_final_odds_le_cap": _odds_error_block(frame[frame["predicted_final_odds"] <= odds_cap]),
           "predicted_final_odds_gt_cap": _odds_error_block(frame[frame["predicted_final_odds"] > odds_cap])}


# ---------------------------------------------------------------------------------------------------------
# 要件9: sensitivity（事前固定した少数の値だけ。grid searchはしない） / 要件10: baseline比較
# ---------------------------------------------------------------------------------------------------------


def ev_threshold_sensitivity(frame: pd.DataFrame, *, odds_cap: float = PRIMARY_ODDS_CAP, max_points: int = MAX_POINTS) -> dict[str, object]:
    return {str(t): evaluate_strategy(frame, odds_cap=odds_cap, ev_threshold=t, max_points=max_points) for t in EV_THRESHOLD_GRID}


def odds_cap_sensitivity(frame: pd.DataFrame, *, ev_threshold: float = PRIMARY_EV_THRESHOLD, max_points: int = MAX_POINTS) -> dict[str, object]:
    return {("none" if c is None else str(c)): evaluate_strategy(frame, odds_cap=c, ev_threshold=ev_threshold, max_points=max_points)
           for c in ODDS_CAP_GRID}


def baseline_comparison(frame: pd.DataFrame) -> dict[str, object]:
    return {name: evaluate_strategy(frame, **params) for name, params in BASELINE_DEFINITIONS.items()}


# ---------------------------------------------------------------------------------------------------------
# 要件12: 高配当依存性（top1/5/10除外・top1/5/10が総利益に占める割合）
# ---------------------------------------------------------------------------------------------------------


def outlier_dependence(bets: pd.DataFrame) -> dict[str, object]:
    """要件12: 最大払戻1件・top3・top5・top10を除いたROI、および総payout（払戻総額）のうちtop1/3/5/10的中が
    占める割合。「総利益」ではなく総payoutを分母にする（純利益は0近辺・マイナスにもなり得て分母として不安定なため、
    outlier依存の大きさはpayoutベースの方が頑健に測れる）。"""
    if bets.empty:
        return {"bets": 0}
    ranked = bets.sort_values("payout", ascending=False)
    total_payout = float(bets["payout"].sum())
    total_cost = float(bets["cost"].sum())
    out: dict[str, object] = {"total_payout_yen": total_payout, "total_cost_yen": total_cost, "total_profit_yen": total_payout - total_cost}
    for n in (1, 3, 5, 10):
        topn_payout = float(ranked["payout"].head(n).sum())
        remaining_cost = total_cost  # 除外するのは払戻だけ（点数・投資額は変えない。roi_dropの定義と揃える）
        out[f"top{n}_share_of_payout_pct"] = float(topn_payout / total_payout * 100) if total_payout > 0 else None
        out[f"roi_excluding_top{n}_pct"] = float((total_payout - topn_payout) / remaining_cost * 100) if remaining_cost > 0 else None
    return out


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def run_year_block(frame_year: pd.DataFrame) -> dict[str, object]:
    primary = evaluate_strategy(frame_year, odds_cap=PRIMARY_ODDS_CAP, ev_threshold=PRIMARY_EV_THRESHOLD, max_points=MAX_POINTS)
    selected = select_candidates(frame_year, odds_cap=PRIMARY_ODDS_CAP, ev_threshold=PRIMARY_EV_THRESHOLD, max_points=MAX_POINTS)
    bets = bets_from_selection(selected)
    return {"primary": primary, "points_breakdown": points_breakdown(bets), "rank_breakdown": rank_breakdown(bets),
           "outlier_dependence": outlier_dependence(bets), "odds_band_table": odds_band_table(frame_year),
           "ev_honesty_table": ev_honesty_table(frame_year), "probability_calibration_capped": probability_calibration_capped(frame_year),
           "final_odds_error_by_cap": final_odds_error_by_cap(frame_year)}


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl", out_path: str = "models/lgbm/evaluations/umaren_v3_30x_strategy.json") -> dict:
    started = time.perf_counter()
    pooled = build_pooled_frame(pairs_cache)
    result: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                 "primary_rule": {"model": MODEL_VERSION_B, "odds_cap": PRIMARY_ODDS_CAP, "ev_threshold": PRIMARY_EV_THRESHOLD,
                                                 "max_points": MAX_POINTS, "bet_yen_per_point": BET_YEN, "rank_by": "ev_projected_desc",
                                                 "zero_candidates": "race skipped (no forced minimum bet)"},
                                 "years": {}, "formal_2022_2024": {}, "reference_2025_2026": {}}
    for year in (*EVAL_YEARS, *REFERENCE_YEARS):
        log(f"=== UMAREN-V3-30X-EV {year}年 ===")
        result["years"][str(year)] = run_year_block(pooled[pooled["year_eval"] == year])
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    formal = pooled[pooled["year_eval"].isin(EVAL_YEARS)]
    reference = pooled[pooled["year_eval"].isin(REFERENCE_YEARS)]
    result["formal_2022_2024"] = run_year_block(formal)
    result["formal_2022_2024"]["ev_threshold_sensitivity"] = ev_threshold_sensitivity(formal)
    result["formal_2022_2024"]["odds_cap_sensitivity"] = odds_cap_sensitivity(formal)
    result["formal_2022_2024"]["baseline_comparison"] = baseline_comparison(formal)
    result["reference_2025_2026"] = run_year_block(reference)
    result["reference_2025_2026"]["baseline_comparison"] = baseline_comparison(reference)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    result["elapsed_min"] = round((time.perf_counter() - started) / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分。{out_path} に保存しました。")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連 UMAREN-V3-30X-EV 戦略候補の historical research（購入ルールにはしない）")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren_v3_30x_strategy.json")
    args = p.parse_args(argv)
    run_all(args.cache, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
