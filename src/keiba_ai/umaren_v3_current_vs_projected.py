"""馬連V3: 「予測最終オッズを使う戦略」と「5分前現在オッズをそのまま使う戦略」の厳密比較。
**historical researchのみ。本番・馬連forward・V3 forwardには一切変更を加えない。**

- **A. PROJECTED-V3**（既存primary。`umaren_v3_30x.PRIMARY`と同じ）:
  odds cap判定 = `predicted_final_odds <= 30` / EV = `EV_projected = pair_probability × predicted_final_odds`
- **B. CURRENT-V3**（新規）:
  odds cap判定 = `5分前現在オッズ(odds5) <= 30` / EV = `EV_current = pair_probability × odds5`

`pair_probability`（既存Bモデル `umaren-pl-v8adj-g080-lam065-m3-v1`。再学習しない）はA/Bで完全に同一。
**Bのselectionはpredicted_final_odds・EV_projectedを一切参照しない**（`select_candidates_current` のソースに
一度も登場しない。`actual final odds`（`odds_final`）は評価専用で、A・Bどちらのselectionにも一切使わない）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.umaren_runner import EVAL_YEARS, REFERENCE_YEARS, calibration_error, log
from keiba_ai.umaren_v3_30x import (MAX_POINTS, PRIMARY_EV_THRESHOLD, PRIMARY_ODDS_CAP, bets_from_selection, build_year_frame,
                                    evaluate_strategy, outlier_dependence, select_candidates)

ODDS_CAP = PRIMARY_ODDS_CAP    # umaren_v3_30x の現行primaryと同じ値（30.0）をそのまま使う
EV_THRESHOLD = PRIMARY_EV_THRESHOLD  # 同上（1.00）
PRIMARY = {"odds_cap": PRIMARY_ODDS_CAP, "ev_threshold": PRIMARY_EV_THRESHOLD}
KEY_COLS = ("race_id", "a", "b")
EV_HONESTY_BINS = [1.00, 1.05, 1.10, 1.20, np.inf]
EV_HONESTY_LABELS = ["1.00-1.05", "1.05-1.10", "1.10-1.20", "1.20+"]


# ---------------------------------------------------------------------------------------------------------
# B. CURRENT-V3 の選定（predicted_final_odds・EV_projectedを一切参照しない）
# ---------------------------------------------------------------------------------------------------------


def select_candidates_current(frame: pd.DataFrame, *, odds_cap: float | None = ODDS_CAP, ev_threshold: float = EV_THRESHOLD,
                              max_points: int = MAX_POINTS) -> pd.DataFrame:
    """CURRENT-V3: 5分前現在オッズ(odds5)とEV_current(=pair_probability×odds5)だけで選定する。
    odds5は「発走5分前時点で取得可能だった最新の馬連オッズ」（既存Bモデル研究の5分前snapshotそのもの。
    actual final oddsではない）。候補0のレースは見送り（無理に1点買わない）。"""
    eligible = frame if odds_cap is None else frame[frame["odds5"] <= odds_cap]
    eligible = eligible[eligible["ev_current"] >= ev_threshold].copy()
    if eligible.empty:
        return eligible.assign(ev_rank=pd.Series(dtype=float))
    eligible["ev_rank"] = eligible.groupby("race_id")["ev_current"].rank(method="first", ascending=False)
    return eligible[eligible["ev_rank"] <= max_points].copy()


def select_candidates_projected(frame: pd.DataFrame, *, odds_cap: float | None = ODDS_CAP, ev_threshold: float = EV_THRESHOLD,
                                max_points: int = MAX_POINTS) -> pd.DataFrame:
    """A. PROJECTED-V3（既存primaryと同じ選定。umaren_v3_30x.select_candidatesをそのまま呼ぶだけ）。"""
    return select_candidates(frame, odds_cap=odds_cap, ev_threshold=ev_threshold, max_points=max_points)


def evaluate_current_strategy(frame: pd.DataFrame, *, odds_cap: float | None = ODDS_CAP, ev_threshold: float = EV_THRESHOLD,
                              max_points: int = MAX_POINTS, bootstrap_draws: int = 5000) -> dict[str, object]:
    """要件6・7相当。evaluate_strategy と同じ形の集計だが、CURRENT-V3の選定を使う。"""
    from keiba_ai.umaren_runner import bet_summary

    target_races = int(frame["race_id"].nunique())
    selected = select_candidates_current(frame, odds_cap=odds_cap, ev_threshold=ev_threshold, max_points=max_points)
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
# 要件9/17: selectionの重なり（both / A only / B only）とJaccard overlap
# ---------------------------------------------------------------------------------------------------------


def _describe_group(rows: pd.DataFrame) -> dict[str, object]:
    if rows.empty:
        return {"n": 0}
    ratio = (rows["odds_final"] / rows["odds5"]).replace([np.inf, -np.inf], np.nan)
    return {"n": int(len(rows)), "hits": int(rows["hit"].sum()), "actual_hit_rate": float(rows["hit"].mean()),
           "roi_pct": float((rows["hit"] * rows["odds_final"].fillna(0)).mean() * 100),
           "avg_pair_probability": float(rows["pair_probability"].mean()), "avg_odds5": float(rows["odds5"].mean()),
           "avg_predicted_final_odds": float(rows["predicted_final_odds"].mean()),
           "avg_actual_final_odds": float(rows["odds_final"].mean()),
           "avg_final_over_5m_ratio": float(ratio.mean()) if ratio.notna().any() else None}


def selection_overlap(frame: pd.DataFrame, *, odds_cap: float = ODDS_CAP, ev_threshold: float = EV_THRESHOLD) -> dict[str, object]:
    key = list(KEY_COLS)
    selected_a = select_candidates_projected(frame, odds_cap=odds_cap, ev_threshold=ev_threshold)
    selected_b = select_candidates_current(frame, odds_cap=odds_cap, ev_threshold=ev_threshold)
    a_keys = selected_a[key].drop_duplicates()
    b_keys = selected_b[key].drop_duplicates()
    merged = a_keys.merge(b_keys, on=key, how="outer", indicator=True)
    groups = {"both_a_and_b": merged[merged["_merge"] == "both"][key], "a_only_projected": merged[merged["_merge"] == "left_only"][key],
             "b_only_current": merged[merged["_merge"] == "right_only"][key]}
    out: dict[str, object] = {}
    for name, keys_df in groups.items():
        rows = frame.merge(keys_df, on=key, how="inner")
        out[name] = _describe_group(rows)
    union_n = len(merged)
    both_n = len(merged[merged["_merge"] == "both"])
    out["jaccard_overlap"] = float(both_n / union_n) if union_n > 0 else None
    out["a_total_points"] = len(selected_a)
    out["b_total_points"] = len(selected_b)
    out["a_avg_points_per_purchased_race"] = float(len(selected_a) / selected_a["race_id"].nunique()) if len(selected_a) else 0.0
    out["b_avg_points_per_purchased_race"] = float(len(selected_b) / selected_b["race_id"].nunique()) if len(selected_b) else 0.0
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件10: CURRENT-V3で選ばれた組の 5分前→確定 オッズドリフト
# ---------------------------------------------------------------------------------------------------------


def current_v3_odds_drift(frame: pd.DataFrame, *, odds_cap: float = ODDS_CAP, ev_threshold: float = EV_THRESHOLD) -> dict[str, object]:
    selected = select_candidates_current(frame, odds_cap=odds_cap, ev_threshold=ev_threshold)
    if selected.empty:
        return {"n": 0}
    ratio = (selected["odds_final"] / selected["odds5"]).replace([np.inf, -np.inf], np.nan)
    winners = selected[selected["hit"] == 1]
    winner_ratio = (winners["odds_final"] / winners["odds5"]).replace([np.inf, -np.inf], np.nan)
    effective_ev_actual = selected["pair_probability"] * selected["odds_final"].fillna(0)
    return {"n": int(len(selected)), "odds5_mean": float(selected["odds5"].mean()), "actual_final_odds_mean": float(selected["odds_final"].mean()),
           "final_over_5m_ratio_mean": float(ratio.mean()) if ratio.notna().any() else None,
           "final_over_5m_ratio_median": float(ratio.median()) if ratio.notna().any() else None,
           "winner_only": {"n": int(len(winners)), "final_over_5m_ratio_mean": float(winner_ratio.mean()) if winner_ratio.notna().any() else None},
           "share_ev_current_ge_1_but_effective_ev_actual_lt_1": float((effective_ev_actual < 1.0).mean())}


# ---------------------------------------------------------------------------------------------------------
# 要件14: 30倍分類（predicted_final_odds基準とodds5基準のずれ）
# ---------------------------------------------------------------------------------------------------------


def cap_classification(frame: pd.DataFrame, *, cap: float = ODDS_CAP) -> dict[str, object]:
    both = frame[(frame["odds5"] <= cap) & (frame["predicted_final_odds"] <= cap)]
    current_le_predicted_gt = frame[(frame["odds5"] <= cap) & (frame["predicted_final_odds"] > cap)]
    current_gt_predicted_le = frame[(frame["odds5"] > cap) & (frame["predicted_final_odds"] <= cap)]
    return {"both_le_cap": _describe_group(both), "current_le_but_predicted_gt": _describe_group(current_le_predicted_gt),
           "current_gt_but_predicted_le": _describe_group(current_gt_predicted_le)}


# ---------------------------------------------------------------------------------------------------------
# 要件11/12: EV honesty・EV順位別（A/B共通の実装。ev列名だけ切り替える）
# ---------------------------------------------------------------------------------------------------------


def ev_honesty_table_for(frame: pd.DataFrame, *, ev_col: str, odds_col: str, odds_cap: float = ODDS_CAP) -> list[dict[str, object]]:
    sub = frame[(frame[odds_col] <= odds_cap) & (frame[ev_col] >= EV_HONESTY_BINS[0])]
    band = pd.cut(sub[ev_col], EV_HONESTY_BINS, labels=EV_HONESTY_LABELS, include_lowest=True)
    rows = []
    for label in EV_HONESTY_LABELS:
        part = sub[band == label]
        if len(part) < 20:
            continue
        realized = float((part["hit"] * part["odds_final"].fillna(0)).mean())
        ev_mean = float(part[ev_col].mean())
        rows.append({"bin": label, "n": int(len(part)), "ev_mean": ev_mean, "actual_return_mean": realized,
                    "actual_over_predicted": (realized / ev_mean) if ev_mean > 0 else None})
    return rows


def rank_breakdown_for(bets: pd.DataFrame, *, ev_col: str, max_points: int = MAX_POINTS) -> dict[str, object]:
    out: dict[str, object] = {}
    for rank in range(1, max_points + 1):
        sub = bets[bets["ev_rank"] == rank]
        if sub.empty:
            out[str(rank)] = {"bets": 0}
            continue
        realized = sub["hit"] * sub["odds_final"].fillna(0)
        cal_bins = max(1, min(20, len(sub) // 20))
        out[str(rank)] = {"bets": int(len(sub)), "hits": int(sub["hit"].sum()), "roi_pct": float(sub["payout"].sum() / sub["cost"].sum() * 100),
                          "avg_ev": float(sub[ev_col].mean()), "actual_return_mean": float(realized.mean()),
                          "actual_return_over_predicted_ev": float(realized.mean() / sub[ev_col].mean()),
                          "calibration_error_vs_hit": calibration_error(sub["pair_probability"].to_numpy(), sub["hit"].to_numpy(dtype=float),
                                                                        bins=cal_bins)}
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件16: oracle（参考専用。actual final oddsを使う。本番候補には絶対に使わない）
# ---------------------------------------------------------------------------------------------------------


def oracle_reference_only(frame: pd.DataFrame, *, odds_cap: float = ODDS_CAP, ev_threshold: float = EV_THRESHOLD,
                          max_points: int = MAX_POINTS, bootstrap_draws: int = 5000) -> dict[str, object]:
    """**研究・参考専用。actual final odds（未来情報）を選定に使う。本番候補には絶対に使わない設計。**
    PROJECTED/CURRENTがfinal odds予測の改善余地をどれだけ残しているかを見るための上限（oracle）としてだけ使う。
    このモジュールの他のどの本番寄りの関数（select_candidates_current/select_candidates_projected/
    evaluate_current_strategy）からも呼ばれない。"""
    from keiba_ai.umaren_runner import bet_summary

    tmp = frame.copy()
    tmp["oracle_ev"] = tmp["pair_probability"] * tmp["odds_final"].fillna(0)
    target_races = int(tmp["race_id"].nunique())
    eligible = tmp if odds_cap is None else tmp[tmp["odds_final"] <= odds_cap]
    eligible = eligible[eligible["oracle_ev"] >= ev_threshold].copy()
    if eligible.empty:
        return {"target_races": target_races, "purchased_races": 0, "total_points": 0, "bets": 0,
               "note": "研究・参考専用。actual final oddsを使うため本番候補には絶対に使わない。"}
    eligible["ev_rank"] = eligible.groupby("race_id")["oracle_ev"].rank(method="first", ascending=False)
    selected = eligible[eligible["ev_rank"] <= max_points]
    bets = bets_from_selection(selected)
    summary = bet_summary(bets[["race_id", "cost", "payout"]], target_races, draws=bootstrap_draws)
    return {"target_races": target_races, "purchased_races": int(bets["race_id"].nunique()), "total_points": int(len(bets)), **summary,
           "note": "研究・参考専用。actual final oddsを使うため本番候補には絶対に使わない。"}


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def build_pooled(frames_by_year: dict[int, pd.DataFrame], years: tuple[int, ...]) -> pd.DataFrame:
    return pd.concat([frames_by_year[y] for y in years if y in frames_by_year], ignore_index=True)


def build_frames_by_year(pairs_cache: str = "data/umaren/pairs_cache.pkl",
                         years: tuple[int, ...] = (*EVAL_YEARS, *REFERENCE_YEARS)) -> dict[int, pd.DataFrame]:
    pairs, _ = pd.read_pickle(pairs_cache)
    pairs = pairs[pairs["odds_final"].notna()].reset_index(drop=True)
    out = {}
    for year in years:
        log(f"B相当の再現（再学習ではない）: {year}年…")
        out[year] = build_year_frame(pairs, year)
    return out


def compare_ab_block(frame: pd.DataFrame) -> dict[str, object]:
    a = evaluate_strategy(frame, odds_cap=ODDS_CAP, ev_threshold=EV_THRESHOLD, max_points=MAX_POINTS, bootstrap_draws=5000)
    b = evaluate_current_strategy(frame, odds_cap=ODDS_CAP, ev_threshold=EV_THRESHOLD, max_points=MAX_POINTS, bootstrap_draws=5000)
    current_minus_projected = _paired_current_vs_projected(frame, draws=5000)
    selected_a = select_candidates_projected(frame)
    selected_b = select_candidates_current(frame)
    bets_a, bets_b = bets_from_selection(selected_a), bets_from_selection(selected_b)
    return {"A_PROJECTED_V3": a, "B_CURRENT_V3": b, "roi_diff_current_minus_projected_bootstrap": current_minus_projected,
           "overlap": selection_overlap(frame), "current_v3_odds_drift": current_v3_odds_drift(frame),
           "cap_classification": cap_classification(frame),
           "ev_honesty_A_projected": ev_honesty_table_for(frame, ev_col="ev_projected", odds_col="predicted_final_odds"),
           "ev_honesty_B_current": ev_honesty_table_for(frame, ev_col="ev_current", odds_col="odds5"),
           "rank_breakdown_A_projected": rank_breakdown_for(bets_a, ev_col="ev_projected"),
           "rank_breakdown_B_current": rank_breakdown_for(bets_b, ev_col="ev_current"),
           "outlier_dependence_A": outlier_dependence(bets_a), "outlier_dependence_B": outlier_dependence(bets_b),
           "oracle_reference_only": oracle_reference_only(frame)}


def _paired_current_vs_projected(frame: pd.DataFrame, *, draws: int = 5000, seed: int = 20260927) -> dict[str, object]:
    """CURRENT-V3 − PROJECTED-V3 の race-level paired bootstrap（同一レース集合。要件8）。"""
    target_races = frame["race_id"].unique()

    def per_race(select_fn):
        selected = select_fn(frame, odds_cap=ODDS_CAP, ev_threshold=EV_THRESHOLD, max_points=MAX_POINTS)
        bets = bets_from_selection(selected)
        if bets.empty:
            return pd.DataFrame({"cost": 0.0, "payout": 0.0}, index=target_races)
        per = bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum"))
        return per.reindex(target_races, fill_value=0.0)

    a, b = per_race(select_candidates_projected), per_race(select_candidates_current)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(target_races), size=(draws, len(target_races)))
    ca, pa = a["cost"].to_numpy()[idx], a["payout"].to_numpy()[idx]
    cb, pb = b["cost"].to_numpy()[idx], b["payout"].to_numpy()[idx]
    sum_ca, sum_cb = ca.sum(axis=1), cb.sum(axis=1)
    roi_a = np.where(sum_ca > 0, pa.sum(axis=1) / np.where(sum_ca == 0, np.nan, sum_ca) * 100, np.nan)
    roi_b = np.where(sum_cb > 0, pb.sum(axis=1) / np.where(sum_cb == 0, np.nan, sum_cb) * 100, np.nan)
    diff = roi_b - roi_a  # CURRENT - PROJECTED
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return {"n_valid_draws": 0}
    return {"direction": "current_minus_projected", "n_valid_draws": int(len(diff)), "mean": float(diff.mean()),
           "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975)),
           "reverse_direction_projected_minus_current": {"mean": float(-diff.mean()), "lo": float(-np.quantile(diff, 0.975)),
                                                          "hi": float(-np.quantile(diff, 0.025))}}


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl",
           out_path: str = "models/lgbm/evaluations/umaren_v3_current_vs_projected.json") -> dict[str, object]:
    started = time.perf_counter()
    frames = build_frames_by_year(pairs_cache)
    result: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                 "strategy_A_PROJECTED_V3": {"odds_cap_col": "predicted_final_odds", "ev_col": "ev_projected", **PRIMARY},
                                 "strategy_B_CURRENT_V3": {"odds_cap_col": "odds5(5分前現在オッズ)", "ev_col": "ev_current",
                                                          "odds_cap": ODDS_CAP, "ev_threshold": EV_THRESHOLD},
                                 "years": {}}
    for year in (*EVAL_YEARS, *REFERENCE_YEARS):
        log(f"=== A vs B {year}年 ===")
        result["years"][str(year)] = {"A_PROJECTED_V3": evaluate_strategy(frames[year], odds_cap=ODDS_CAP, ev_threshold=EV_THRESHOLD,
                                                                          bootstrap_draws=2000),
                                      "B_CURRENT_V3": evaluate_current_strategy(frames[year], bootstrap_draws=2000)}
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("=== formal 2022-2024 pooled ===")
    formal = build_pooled(frames, EVAL_YEARS)
    result["formal_2022_2024"] = compare_ab_block(formal)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("=== reference 2025-2026 pooled ===")
    reference = build_pooled(frames, REFERENCE_YEARS)
    result["reference_2025_2026"] = compare_ab_block(reference)

    result["elapsed_min"] = round((time.perf_counter() - started) / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分。{out_path} に保存しました。")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連V3: PROJECTED-V3 vs CURRENT-V3 の厳密比較（historical researchのみ）")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren_v3_current_vs_projected.json")
    args = p.parse_args(argv)
    run_all(args.cache, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
