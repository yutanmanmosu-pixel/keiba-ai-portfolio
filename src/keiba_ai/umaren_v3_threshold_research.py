"""馬連V3（UMAREN-V3-30X-EV）の、オッズ上限・EV閾値の感度分析。forward候補として固定する閾値を研究する。
**historical researchのみ。馬連forward・dashboard・単勝v8・v9 shadow・Cloudflare・WIN5・馬連V3 forwardは
変更しない（今回もまだ開始しない）。**

**事前に固定した8戦略だけを比較する（grid searchはしない。結果を見て候補を追加しない）**:
  odds_cap ∈ {20, 30, 40, 50} × ev_threshold ∈ {1.00, 1.05}

他のルールは `umaren_v3_30x` の primary と完全固定（5分前snapshot・Bモデル（再学習しない）・
predicted_final_odds で上限判定・EV_projected で購入判定・EV降順・最大5点・各100円均等・候補0なら見送り）。

**threshold selectionとevaluationの分離**: 2019・2020年は本番Bモデルの strict nested walk-forward が技術的に
組めない（`predict_ratios` の学習データ=2019〜year-2 が year=2020 で空集合になる。実際に検証済み）。
2021年だけは技術的に計算可能（学習=2019のみ・tune=2020）なので、これを唯一の真に独立した development年として
使う。2022年以降の閾値選択は、対象年より前の年（2021、および必要ならそれより前の formal 年。使う場合は
`reused_formal_years` として明示）だけを使った nested walk-forward で検証する（`nested_threshold_validation`）。
評価年自身の結果は閾値選択に使わない。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.umaren_runner import EVAL_YEARS, REFERENCE_YEARS, log
from keiba_ai.umaren_v3_30x import (MAX_POINTS, _odds_error_block, bets_from_selection, build_year_frame, ev_honesty_table,
                                    evaluate_strategy, outlier_dependence, probability_calibration_capped, rank_breakdown,
                                    select_candidates)

DEVELOPMENT_YEAR = 2021   # 唯一、技術的に独立して計算できる pre-formal 年（2019/2020はstrict predictionが組めない）
ODDS_CAP_GRID: tuple[float, ...] = (20.0, 30.0, 40.0, 50.0)
EV_THRESHOLD_GRID: tuple[float, ...] = (1.00, 1.05)
GRID: tuple[dict[str, float], ...] = tuple({"odds_cap": c, "ev_threshold": e} for c in ODDS_CAP_GRID for e in EV_THRESHOLD_GRID)
PRIMARY = {"odds_cap": 30.0, "ev_threshold": 1.00}   # 現行primary（umaren_v3_30x）
COLLAPSE_FLOOR_ROI_PCT = 70.0  # 「大崩れ」の目安（結果を見る前に決める。以後この値は変えない）
BOOTSTRAP_DRAWS_FORMAL = 5000
BOOTSTRAP_DRAWS_NESTED = 2000   # nested検証は8戦略×3年ぶん回すため、計算量を抑える（primary評価だけ5000を使う）


def strategy_label(params: dict[str, float]) -> str:
    return f"{int(params['odds_cap'])}x_ev{params['ev_threshold']:.2f}"


# ---------------------------------------------------------------------------------------------------------
# データ（既存Bモデルを再学習せず、年ごとの strict nested walk-forward 出力を再現する）
# ---------------------------------------------------------------------------------------------------------


def build_frames_by_year(pairs_cache: str = "data/umaren/pairs_cache.pkl",
                         years: tuple[int, ...] = (DEVELOPMENT_YEAR, *EVAL_YEARS, *REFERENCE_YEARS)) -> dict[int, pd.DataFrame]:
    pairs, _ = pd.read_pickle(pairs_cache)
    pairs = pairs[pairs["odds_final"].notna()].reset_index(drop=True)
    out = {}
    for year in years:
        log(f"B相当の再現（再学習ではない）: {year}年…")
        out[year] = build_year_frame(pairs, year)
    return out


def pooled(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...]) -> pd.DataFrame:
    return pd.concat([frames_by_year[y] for y in years if y in frames_by_year], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------
# paired bootstrap（2戦略のROI差。要件11）
# ---------------------------------------------------------------------------------------------------------


def _per_race_cost_payout(frame: pd.DataFrame, target_races: np.ndarray, **select_kwargs: object) -> pd.DataFrame:
    selected = select_candidates(frame, max_points=MAX_POINTS, **select_kwargs)
    bets = bets_from_selection(selected)
    if bets.empty:
        return pd.DataFrame({"cost": 0.0, "payout": 0.0}, index=target_races)
    per_race = bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum"))
    return per_race.reindex(target_races, fill_value=0.0)


def paired_strategy_bootstrap(frame: pd.DataFrame, params_a: dict[str, float], params_b: dict[str, float],
                              draws: int = BOOTSTRAP_DRAWS_FORMAL, seed: int = 20260926) -> dict[str, object]:
    """「a の ROI − b の ROI」の race-level paired bootstrap 95%CI（対象レース全体で共通のレースを resample する）。"""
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
    return {"a": strategy_label(params_a), "b": strategy_label(params_b), "n_valid_draws": int(len(diff)),
           "mean": float(diff.mean()), "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975))}


# ---------------------------------------------------------------------------------------------------------
# 戦略ごとのまとめ（複数年・pooledを一括で持つ）
# ---------------------------------------------------------------------------------------------------------


def strategy_summary(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...], params: dict[str, float], *,
                     bootstrap_draws: int = BOOTSTRAP_DRAWS_FORMAL) -> dict[str, object]:
    frame_pooled = pooled(frames_by_year, years)
    pooled_result = evaluate_strategy(frame_pooled, bootstrap_draws=bootstrap_draws, **params)
    per_year = {}
    for y in years:
        if y not in frames_by_year:
            continue
        per_year[str(y)] = evaluate_strategy(frames_by_year[y], bootstrap_draws=bootstrap_draws, **params)
    roi_by_year = {y: v["roi_pct"] for y, v in per_year.items() if v.get("total_points", 0) > 0}
    selected = select_candidates(frame_pooled, max_points=MAX_POINTS, **params)
    bets = bets_from_selection(selected)
    return {"params": params, "pooled": pooled_result, "per_year": per_year,
           "worst_year_roi": min(roi_by_year.values()) if roi_by_year else None,
           "best_year_roi": max(roi_by_year.values()) if roi_by_year else None,
           "outlier_dependence": outlier_dependence(bets)}


def all_strategy_summaries(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...], *,
                           bootstrap_draws: int = BOOTSTRAP_DRAWS_FORMAL) -> dict[str, dict[str, object]]:
    return {strategy_label(p): strategy_summary(frames_by_year, years, p, bootstrap_draws=bootstrap_draws) for p in GRID}


# ---------------------------------------------------------------------------------------------------------
# 「良い閾値」の選定（要件5・15。最高ROIだけで選ばない。事前固定した優先順位を機械的に適用する）
# ---------------------------------------------------------------------------------------------------------


def select_best_strategy(summaries: dict[str, dict[str, object]], *, collapse_floor: float = COLLAPSE_FLOOR_ROI_PCT) -> dict[str, object]:
    """優先順位（結果を見て変えない）: 1.大崩れしない(ゲート) 2.worst-year ROI 3.CI下限 4.外れ値依存(top10payout比率)
    5.pooled ROI（最後の決め手）。"""
    with_worst = {k: v for k, v in summaries.items() if v["worst_year_roi"] is not None}
    passing = {k: v for k, v in with_worst.items() if v["worst_year_roi"] >= collapse_floor}
    pool, gate_applied = (passing, True) if passing else (with_worst, False)

    def sort_key(item: tuple[str, dict]) -> tuple:
        _, s = item
        outlier = s["outlier_dependence"].get("top10_share_of_payout_pct")
        return (-s["worst_year_roi"], -s["pooled"]["roi_ci95"][0], outlier if outlier is not None else 1e9, -s["pooled"]["roi_pct"])

    ranked = sorted(pool.items(), key=sort_key)
    return {"selected": ranked[0][0], "ranking_order": [k for k, _ in ranked], "gate_floor_pct": collapse_floor,
           "gate_applied": gate_applied, "n_passed_gate": len(passing),
           "note": "大崩れゲートを通過した戦略が無かったため、ゲート無しで比較した" if not gate_applied else ""}


# ---------------------------------------------------------------------------------------------------------
# 要件4: nested walk-forwardでの閾値選択の妥当性検証（最重要）
# ---------------------------------------------------------------------------------------------------------


def nested_threshold_validation(frames_by_year: dict[int, pd.DataFrame]) -> dict[str, object]:
    """formal各年について、その年より前の年だけを使って「良い閾値」を選び、選ばれた戦略が実際にその年で
    どう機能したかを見る（=評価年自身の結果で閾値を選んでいないことの直接的な検証）。"""
    results: dict[str, object] = {}
    for target_year in EVAL_YEARS:
        available = tuple(y for y in (DEVELOPMENT_YEAR, *EVAL_YEARS) if y < target_year)
        reused_formal = tuple(y for y in available if y in EVAL_YEARS)
        summaries = all_strategy_summaries(frames_by_year, available, bootstrap_draws=BOOTSTRAP_DRAWS_NESTED)
        pick = select_best_strategy(summaries)
        chosen_params = next(p for p in GRID if strategy_label(p) == pick["selected"])
        held_out = evaluate_strategy(frames_by_year[target_year], bootstrap_draws=BOOTSTRAP_DRAWS_NESTED, **chosen_params)
        primary_held_out = evaluate_strategy(frames_by_year[target_year], bootstrap_draws=BOOTSTRAP_DRAWS_NESTED, **PRIMARY)
        results[str(target_year)] = {"development_years_used": list(available), "reused_formal_years_labeled": list(reused_formal),
                                     "selection": pick, "held_out_year_result_for_selected": held_out,
                                     "held_out_year_result_for_current_primary": primary_held_out}
    return results


# ---------------------------------------------------------------------------------------------------------
# 要件8: オッズ上限の感度（EV閾値固定。上限を上げると追加される組の帯別分析）
# ---------------------------------------------------------------------------------------------------------


def _describe_band(band: pd.DataFrame) -> dict[str, object]:
    if band.empty:
        return {"n": 0}
    ev_mean = float(band["ev_projected"].mean())
    realized = float((band["hit"] * band["odds_final"].fillna(0)).mean())
    return {"n": int(len(band)), "hits": int(band["hit"].sum()), "actual_hit_rate": float(band["hit"].mean()),
           "ev_projected_mean": ev_mean, "actual_return_over_predicted_ev": (realized / ev_mean) if ev_mean > 0 else None,
           "avg_predicted_final_odds": float(band["predicted_final_odds"].mean()), "final_odds_error": _odds_error_block(band)}


def odds_cap_marginal_analysis(frame: pd.DataFrame, *, ev_threshold: float) -> dict[str, object]:
    eligible = frame[frame["ev_projected"] >= ev_threshold]
    out: dict[str, object] = {}
    prev = 0.0
    for cap in ODDS_CAP_GRID:
        band = eligible[(eligible["predicted_final_odds"] > prev) & (eligible["predicted_final_odds"] <= cap)]
        out[f"{prev:.0f}-{cap:.0f}"] = _describe_band(band)
        prev = cap
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件9: EV>=1.00 vs EV>=1.05（オッズ上限ごとにpaired比較）
# ---------------------------------------------------------------------------------------------------------


def ev_threshold_paired_comparison(frame: pd.DataFrame, *, odds_cap: float) -> dict[str, object]:
    low = evaluate_strategy(frame, odds_cap=odds_cap, ev_threshold=1.00, bootstrap_draws=BOOTSTRAP_DRAWS_FORMAL)
    high = evaluate_strategy(frame, odds_cap=odds_cap, ev_threshold=1.05, bootstrap_draws=BOOTSTRAP_DRAWS_FORMAL)
    diff = paired_strategy_bootstrap(frame, {"odds_cap": odds_cap, "ev_threshold": 1.05},
                                     {"odds_cap": odds_cap, "ev_threshold": 1.00}, draws=BOOTSTRAP_DRAWS_FORMAL)
    return {"ev_ge_1.00": low, "ev_ge_1.05": high,
           "excluded_by_raising_to_1.05": {"points": low["total_points"] - high["total_points"], "hits": low["hits"] - high["hits"],
                                           "profit_yen_change": high["profit_yen"] - low["profit_yen"]},
           "roi_diff_1.05_minus_1.00_bootstrap": diff}


# ---------------------------------------------------------------------------------------------------------
# 要件13: predicted_final_oddsの誤差（上限別）
# ---------------------------------------------------------------------------------------------------------


def final_odds_quality_by_cap(frame: pd.DataFrame) -> dict[str, object]:
    return {f"<={cap:.0f}": _odds_error_block(frame[frame["predicted_final_odds"] <= cap]) for cap in ODDS_CAP_GRID}


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl",
           out_path: str = "models/lgbm/evaluations/umaren_v3_threshold_research.json") -> dict[str, object]:
    started = time.perf_counter()
    frames = build_frames_by_year(pairs_cache)
    formal_years = EVAL_YEARS
    all_years = (DEVELOPMENT_YEAR, *EVAL_YEARS, *REFERENCE_YEARS)

    result: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                 "fixed_grid": [strategy_label(p) for p in GRID], "development_year": DEVELOPMENT_YEAR,
                                 "note_2019_2020": "predict_ratiosのstep1(学習=2019〜year-2)がyear=2020で空集合になり、"
                                                   "2019/2020は独立development年として計算できない（実際にAssertionErrorを確認）。"
                                                   "2021のみ計算可能（学習=2019・tune=2020）。"}

    log("=== 8戦略サマリー（formal 2022-2024プール） ===")
    formal_summaries = all_strategy_summaries(frames, formal_years, bootstrap_draws=BOOTSTRAP_DRAWS_FORMAL)
    result["formal_2022_2024"] = {"summaries": formal_summaries, "selection": select_best_strategy(formal_summaries)}
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("=== 8戦略サマリー（development 2021のみ / reference 2025-2026プール） ===")
    result["development_2021"] = all_strategy_summaries(frames, (DEVELOPMENT_YEAR,), bootstrap_draws=BOOTSTRAP_DRAWS_FORMAL)
    result["reference_2025_2026"] = all_strategy_summaries(frames, REFERENCE_YEARS, bootstrap_draws=BOOTSTRAP_DRAWS_FORMAL)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("=== nested threshold validation（最重要） ===")
    result["nested_threshold_validation"] = nested_threshold_validation(frames)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("=== EV順位別（formal, 8戦略） ===")
    result["rank_breakdown_by_strategy"] = {}
    for params in GRID:
        selected = select_candidates(pooled(frames, formal_years), max_points=MAX_POINTS, **params)
        bets = bets_from_selection(selected)
        result["rank_breakdown_by_strategy"][strategy_label(params)] = rank_breakdown(bets)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("=== オッズ上限の感度（要件8） ===")
    formal_pool = pooled(frames, formal_years)
    result["odds_cap_marginal_analysis"] = {f"ev>={t:.2f}": odds_cap_marginal_analysis(formal_pool, ev_threshold=t)
                                            for t in EV_THRESHOLD_GRID}

    log("=== EV 1.00 vs 1.05（要件9） ===")
    result["ev_threshold_paired_comparison"] = {f"{int(c)}x": ev_threshold_paired_comparison(formal_pool, odds_cap=c)
                                                for c in ODDS_CAP_GRID}

    log("=== final odds誤差・calibration・EV honesty（要件13・14） ===")
    result["final_odds_quality_by_cap"] = final_odds_quality_by_cap(formal_pool)
    result["probability_calibration_by_cap"] = {f"<={c:.0f}": probability_calibration_capped(formal_pool, odds_cap=c)
                                                for c in ODDS_CAP_GRID}
    result["ev_honesty_by_cap"] = {f"<={c:.0f}": ev_honesty_table(formal_pool, odds_cap=c) for c in ODDS_CAP_GRID}

    log("=== primaryとの paired bootstrap（要件11） ===")
    result["paired_bootstrap_vs_primary"] = {strategy_label(p): paired_strategy_bootstrap(formal_pool, p, PRIMARY)
                                             for p in GRID if strategy_label(p) != strategy_label(PRIMARY)}

    result["elapsed_min"] = round((time.perf_counter() - started) / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分。{out_path} に保存しました。")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連V3のオッズ上限・EV閾値 感度分析（8戦略固定・historical researchのみ）")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren_v3_threshold_research.json")
    args = p.parse_args(argv)
    run_all(args.cache, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
