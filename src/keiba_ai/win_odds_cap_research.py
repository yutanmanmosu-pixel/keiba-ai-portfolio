"""単勝v8 EV戦略のオッズ上限（odds cap）粗探索（2026-09-26）。

目的: 極端な大穴を除外することで ROI・calibration・EV honesty・CI・drawdown・最大連敗 が改善するか、
5条件だけで粗く確認する。**オッズ上限とEV thresholdの同時最適化はしない**（EV thresholdは固定）。

**重要な注記**: `timepoint_predictions`（本番のライブ運用テーブル）は2026-09-20〜09-26の直近1週間分しか
無く（v8本番稼働が2026-09-21のため）、2022〜2024年のdevelopment期間データがこのテーブルには存在しない。
そのため 2026-09-26 実施の実際の研究は、このモジュールではなく `v8_market_runner.py`（既存のstrict
nested walk-forward評価パイプラインに `odds_cap_rows`/`odds_band_diagnostic_rows` を追加）＋
`scripts/run_win_odds_cap_v8_market.py`＋`scripts/aggregate_win_odds_cap_report.py` で行った
（結果は `docs/win_odds_cap_research.md` / `models/lgbm/evaluations/win_odds_cap_research.json`）。
このモジュールは `timepoint_predictions` に十分な期間のライブ実績が蓄積された将来に、本番運用実績
そのものでの検証に使う想定で残している（設計・テストは完了・現時点では出力を採用していない）。

固定した前提:
- active v8モデル自体は一切変更しない（`timepoint_predictions` に保存済みの予測を読むだけ）。
- オッズは、現在のEV_projected戦略が正式に使っている `timepoint_predictions.predicted_final_odds`
  （10分前時点。db.py に「予測最終単勝オッズ（10分前時点。運用で使う）」と明記されている列）をそのまま使う。
  確定オッズ（`actual_final_odds`）は事後の参考比較にだけ使い、購入判断には使わない。
- EV threshold は **1.00（EV_projected > 1.00、損益分岐点）に固定**する。
  根拠と限界: config/primary_ev.json は「どのEV定義を主に使うか（EV_projected）」を決めているだけで、
  predicted_final_odds 基準のEV_projectedに対する数値しきい値を決めた別の設定ファイル・metadataは
  現時点でどこにも見当たらなかった（config/、models/lgbm/candidates/*/metadata.json、
  production_eval.py の EV_THRESHOLD_CANDIDATES はいずれも「確定オッズでの事後評価」用で別物）。
  そのため「現在採用中の値」として最も自然な既定値（損益分岐点=1.00）を固定値として採用した。
  これは決定ではなく前提であることを明記する。
- 候補は5つだけ（オッズ上限のみを動かす。すべてEV_projected > 1.00 は共通）:
    A: 上限なし / B: <=20倍 / C: <=30倍 / D: <=40倍 / E: <=50倍
- 期間区分: 2022〜2024=development、2025〜2026-09-24=reference、2026-09-25以降=true forward holdout
  （閾値・候補選定には一切使わない。記述統計だけ別掲する）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from keiba_ai.eligibility import is_model_target_row, win_target
from keiba_ai.metrics import probability_metrics

FORWARD_HOLDOUT_CUTOFF = "2026-09-25"  # race_date（YYYY-MM-DD）はこの日付未満だけを候補選定に使う
DEV_YEARS: tuple[int, ...] = (2022, 2023, 2024)
REFERENCE_YEARS: tuple[int, ...] = (2025, 2026)
SLOT = "10"  # predicted_final_odds が「運用で使う」10分前時点
EV_THRESHOLD_FIXED = 1.00
ODDS_CAP_CANDIDATES: dict[str, float | None] = {
    "A_no_cap": None, "B_le20x": 20.0, "C_le30x": 30.0, "D_le40x": 40.0, "E_le50x": 50.0,
}
ODDS_BANDS: tuple[tuple[str, float, float], ...] = (
    ("<=20", 0.0, 20.0), ("20-30", 20.0, 30.0), ("30-40", 30.0, 40.0), ("40-50", 40.0, 50.0), (">50", 50.0, math.inf),
)
STAKE_YEN = 100
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20260926
MIN_SAMPLE_FOR_YEAR = 30  # この件数未満の年は「サンプル不足」として重視しない


# ---- フレーム構築 -----------------------------------------------------------------------------------------


def load_frame(conn) -> pd.DataFrame:  # noqa: ANN001
    """slot='10' の保存済み予測に、確定結果・確定オッズ・単勝払戻を結合した1頭1行の表を作る（読取り専用）。"""
    query = (
        "SELECT race_id, race_date, horse_number, win_probability, predicted_final_odds, ev_projected,"
        " actual_finish_position, actual_abnormal_code, actual_final_odds, actual_win_payout_yen, result_settled"
        " FROM timepoint_results WHERE slot = ?"
    )
    frame = pd.read_sql_query(query, conn, params=(SLOT,))
    frame = frame[frame["result_settled"].astype(bool) & frame["predicted_final_odds"].notna()].copy()
    eligible = frame.apply(lambda r: is_model_target_row(r["actual_abnormal_code"], r["actual_finish_position"]), axis=1)
    frame = frame[eligible].copy()
    frame["target"] = frame.apply(lambda r: win_target(r["actual_abnormal_code"], r["actual_finish_position"]), axis=1)
    frame["has_payout"] = frame["actual_win_payout_yen"].notna()
    frame["year"] = frame["race_date"].str.slice(0, 4).astype(int)
    return frame.reset_index(drop=True)


def enforce_no_forward_holdout(frame: pd.DataFrame) -> pd.DataFrame:
    """2026-09-25以降を候補選定から除外する（真の forward holdout。除外した件数をログに出す）。"""
    kept = frame[frame["race_date"] < FORWARD_HOLDOUT_CUTOFF].copy()
    dropped = len(frame) - len(kept)
    if dropped:
        print(f"  forward holdout除外: {dropped}行（{FORWARD_HOLDOUT_CUTOFF}以降。候補選定には使わない）")
    return kept


def forward_holdout_only(frame: pd.DataFrame) -> pd.DataFrame:
    """記述統計だけに使う、2026-09-25以降の行（候補選定・判定には一切使わない）。"""
    return frame[frame["race_date"] >= FORWARD_HOLDOUT_CUTOFF].copy()


# ---- 購入・精算 --------------------------------------------------------------------------------------------


def select_top_ev_per_race(frame: pd.DataFrame, *, odds_cap: float | None, ev_threshold: float) -> pd.DataFrame:
    """レースごとに、オッズ上限以下でEV_projectedが最も高い馬を1頭選ぶ。閾値未満なら見送り。"""
    odds = frame["predicted_final_odds"]
    eligible = (odds > 0) & (True if odds_cap is None else odds <= odds_cap)
    candidates = frame[eligible]
    if candidates.empty:
        return candidates.assign(rank=pd.Series(dtype=int))
    ordered = candidates.sort_values(["race_id", "ev_projected", "win_probability", "horse_number"],
                                     ascending=[True, False, False, True], kind="stable")
    top = ordered.groupby("race_id", sort=False).head(1)
    return top[top["ev_projected"] >= ev_threshold - 1e-12]


def top_pick_per_race(frame: pd.DataFrame) -> pd.DataFrame:
    """オッズ上限・閾値に関係なく、各レースでEV_projectedが最も高い馬（odds帯診断用。無条件の1頭）。"""
    ordered = frame.sort_values(["race_id", "ev_projected", "win_probability", "horse_number"],
                                ascending=[True, False, False, True], kind="stable")
    return ordered.groupby("race_id", sort=False).head(1)


def _max_drawdown(profit: np.ndarray) -> float:
    cumulative = np.concatenate(([0.0], np.cumsum(profit)))
    return float((np.maximum.accumulate(cumulative) - cumulative).max())


def _max_losing_streak(hit: np.ndarray) -> int:
    longest = current = 0
    for h in hit:
        current = 0 if h else current + 1
        longest = max(longest, current)
    return int(longest)


def settle(picks: pd.DataFrame) -> dict[str, object]:
    """単勝100円ずつの精算（実払戻ベース）。picks は race_date→race_id 順に並んでいる必要は無い（ここで並べる）。"""
    ordered = picks.sort_values(["race_date", "race_id"], kind="stable")
    payout = ordered["actual_win_payout_yen"].fillna(0.0).to_numpy(dtype=float)
    hit = payout > 0
    bets = len(ordered)
    stake = STAKE_YEN * bets
    total = float(payout.sum())
    sorted_payout = np.sort(payout)[::-1]
    predicted_ev = ordered["ev_projected"].to_numpy(dtype=float)
    actual_return_per_yen = payout / STAKE_YEN
    return {
        "bets": bets,
        "hits": int(hit.sum()),
        "hit_rate_pct": float(hit.mean() * 100) if bets else None,
        "stake_yen": stake,
        "payout_yen": total,
        "profit_yen": total - stake,
        "roi_pct": total / stake * 100 if stake else None,
        "roi_excl_top1_pct": (total - sorted_payout[0]) / (stake - STAKE_YEN) * 100 if bets > 1 else None,
        "roi_excl_top3_pct": ((total - sorted_payout[:3].sum()) / (stake - 3 * STAKE_YEN) * 100) if bets > 3 else None,
        "roi_excl_top5_pct": ((total - sorted_payout[:5].sum()) / (stake - 5 * STAKE_YEN) * 100) if bets > 5 else None,
        "roi_excl_top10_pct": ((total - sorted_payout[:10].sum()) / (stake - 10 * STAKE_YEN) * 100) if bets > 10 else None,
        "top5_payout_share": float(sorted_payout[:5].sum() / total) if total else None,
        "max_payout_yen": float(sorted_payout[0]) if bets else None,
        "max_drawdown_yen": _max_drawdown(payout - STAKE_YEN) if bets else 0.0,
        "max_losing_streak_races": _max_losing_streak(hit) if bets else 0,
        "mean_predicted_ev": float(np.mean(predicted_ev)) if bets else None,
        "mean_actual_return_per_yen": float(np.mean(actual_return_per_yen)) if bets else None,
        "actual_over_predicted_ev": (float(np.mean(actual_return_per_yen)) / float(np.mean(predicted_ev)))
        if bets and np.mean(predicted_ev) else None,
        "calibration": probability_metrics(ordered["target"].to_numpy(), ordered["win_probability"].to_numpy()) if bets else None,
        "winner_odds_log_mae": _winner_odds_log_mae(ordered),
    }


def _winner_odds_log_mae(picks: pd.DataFrame) -> float | None:
    """的中したレースだけ：予測最終オッズ vs 確定オッズの対数誤差（|log(predicted) - log(actual)| の平均）。"""
    hits = picks[(picks["actual_win_payout_yen"].fillna(0) > 0) & (picks["actual_final_odds"] > 0)
                & (picks["predicted_final_odds"] > 0)]
    if hits.empty:
        return None
    error = (np.log(hits["predicted_final_odds"]) - np.log(hits["actual_final_odds"])).abs()
    return float(error.mean())


def settle_by_year(picks: pd.DataFrame, years: tuple[int, ...]) -> dict[str, dict[str, object]]:
    return {str(year): settle(picks[picks["year"] == year]) for year in years if (picks["year"] == year).any()}


def bootstrap_roi_ci(picks: pd.DataFrame, *, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> list[float] | None:
    """race単位（1race=1件、単勝なので実質bet単位と同じ）でリサンプルしたROIの95%区間。"""
    if picks.empty:
        return None
    payout = picks["actual_win_payout_yen"].fillna(0.0).to_numpy(dtype=float)
    n = len(payout)
    rng = np.random.default_rng(seed)
    rois = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, size=n)
        rois[i] = payout[idx].sum() / (STAKE_YEN * n) * 100
    return [float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))]


# ---- 条件ごとの評価 ---------------------------------------------------------------------------------------


def evaluate_condition(frame_dev: pd.DataFrame, frame_reference: pd.DataFrame, *, odds_cap: float | None,
                       ev_threshold: float = EV_THRESHOLD_FIXED) -> dict[str, object]:
    picks_dev = select_top_ev_per_race(frame_dev, odds_cap=odds_cap, ev_threshold=ev_threshold)
    picks_reference = select_top_ev_per_race(frame_reference, odds_cap=odds_cap, ev_threshold=ev_threshold)
    dev_by_year = settle_by_year(picks_dev, DEV_YEARS)
    reference_by_year = settle_by_year(picks_reference, REFERENCE_YEARS)
    dev_year_rois = [v["roi_pct"] for v in dev_by_year.values() if v["roi_pct"] is not None]
    return {
        "odds_cap": odds_cap,
        "ev_threshold": ev_threshold,
        "development": {"pooled": settle(picks_dev), "by_year": dev_by_year,
                        "roi_ci95": bootstrap_roi_ci(picks_dev),
                        "worst_year_roi_pct": min(dev_year_rois) if dev_year_rois else None},
        "reference": {"pooled": settle(picks_reference), "by_year": reference_by_year,
                      "roi_ci95": bootstrap_roi_ci(picks_reference)},
    }


def run_grid(frame_dev: pd.DataFrame, frame_reference: pd.DataFrame) -> dict[str, dict[str, object]]:
    return {key: evaluate_condition(frame_dev, frame_reference, odds_cap=cap) for key, cap in ODDS_CAP_CANDIDATES.items()}


# ---- オッズ帯診断（predicted odds帯。AIの各レース1位を無条件にbetした場合） --------------------------------------


def odds_band_diagnostic(frame: pd.DataFrame) -> list[dict[str, object]]:
    """各レースのEV_projected 1位（無条件）を predicted_final_odds帯で分けた診断。"""
    top = top_pick_per_race(frame)
    odds = top["predicted_final_odds"]
    rows = []
    for label, lo, hi in ODDS_BANDS:
        part = top[(odds > lo) & (odds <= hi)]
        row: dict[str, object] = {"band": label, "bets": int(len(part))}
        if len(part):
            s = settle(part)
            market_prob = np.where(part["actual_final_odds"] > 0, 1.0 / part["actual_final_odds"], np.nan)
            row.update({
                "wins": s["hits"], "roi_pct": s["roi_pct"],
                "ai_win_probability_mean": float(part["win_probability"].mean()),
                "actual_win_rate": float(part["target"].mean()),
                "calibration": s["calibration"],
                "ev_predicted_mean": s["mean_predicted_ev"],
                "realized_return_per_yen": s["mean_actual_return_per_yen"],
                "actual_over_predicted_ev": s["actual_over_predicted_ev"],
                "final_odds_prediction_log_mae": _odds_log_mae_all(part),
                "winner_odds_error": s["winner_odds_log_mae"],
                "payout_dependence_top5_share": s["top5_payout_share"],
                "market_probability_mean": float(np.nanmean(market_prob)) if len(market_prob) else None,
                "ai_vs_market_ratio": (float(part["win_probability"].mean()) / float(np.nanmean(market_prob)))
                if len(market_prob) and np.nanmean(market_prob) else None,
            })
        rows.append(row)
    return rows


def _odds_log_mae_all(part: pd.DataFrame) -> float | None:
    """全購入（的中に限らない）での予測最終オッズ vs 確定オッズの対数誤差。"""
    usable = part[(part["actual_final_odds"] > 0) & (part["predicted_final_odds"] > 0)]
    if usable.empty:
        return None
    error = (np.log(usable["predicted_final_odds"]) - np.log(usable["actual_final_odds"])).abs()
    return float(error.mean())


def odds_band_diagnostic_by_period(frame_dev: pd.DataFrame, frame_reference: pd.DataFrame,
                                   frame_forward_holdout: pd.DataFrame) -> dict[str, object]:
    return {
        "development": odds_band_diagnostic(frame_dev),
        "reference": odds_band_diagnostic(frame_reference),
        "forward_holdout_descriptive_only": odds_band_diagnostic(frame_forward_holdout),
    }


# ---- 採用判断（ROIだけで選ばない） -------------------------------------------------------------------------


@dataclass(frozen=True)
class AdoptionCheck:
    key: str
    worst_year_roi_not_worse: bool
    ci_lower_not_worse: bool
    drawdown_not_worse: bool
    losing_streak_not_worse: bool
    payout_dependence_not_worse: bool
    calibration_not_worse: bool
    ev_honesty_not_worse: bool
    sufficient_sample: bool

    @property
    def all_pass(self) -> bool:
        return all([self.worst_year_roi_not_worse, self.ci_lower_not_worse, self.drawdown_not_worse,
                    self.losing_streak_not_worse, self.payout_dependence_not_worse, self.calibration_not_worse,
                    self.ev_honesty_not_worse, self.sufficient_sample])


def compare_to_baseline(grid: dict[str, dict[str, object]], baseline_key: str = "A_no_cap") -> dict[str, AdoptionCheck]:
    base = grid[baseline_key]
    base_dev = base["development"]
    checks: dict[str, AdoptionCheck] = {}
    for key, cell in grid.items():
        if key == baseline_key:
            continue
        dev = cell["development"]
        worst_ok = (dev["worst_year_roi_pct"] or -math.inf) >= (base_dev["worst_year_roi_pct"] or -math.inf) - 1e-9
        ci_ok = (dev["roi_ci95"][0] if dev["roi_ci95"] else -math.inf) >= (
            base_dev["roi_ci95"][0] if base_dev["roi_ci95"] else -math.inf) - 1e-9
        drawdown_ok = (dev["pooled"]["max_drawdown_yen"] or math.inf) <= (base_dev["pooled"]["max_drawdown_yen"] or math.inf) + 1e-9
        streak_ok = (dev["pooled"]["max_losing_streak_races"] or 10**9) <= (
            base_dev["pooled"]["max_losing_streak_races"] or 10**9)
        payout_ok = (dev["pooled"]["top5_payout_share"] or 1.0) <= (base_dev["pooled"]["top5_payout_share"] or 1.0) + 1e-9
        cal_a = dev["pooled"]["calibration"] or {}
        cal_b = base_dev["pooled"]["calibration"] or {}
        cal_ok = (cal_a.get("log_loss") or math.inf) <= (cal_b.get("log_loss") or math.inf) + 1e-9
        honesty_ok = (dev["pooled"]["actual_over_predicted_ev"] or 0.0) >= (base_dev["pooled"]["actual_over_predicted_ev"] or 0.0) - 1e-9
        sample_ok = all((v["bets"] if v else 0) >= MIN_SAMPLE_FOR_YEAR for v in dev["by_year"].values()) and bool(dev["by_year"])
        checks[key] = AdoptionCheck(key, worst_ok, ci_ok, drawdown_ok, streak_ok, payout_ok, cal_ok, honesty_ok, sample_ok)
    return checks


# ---- 30倍仮説の構造だけを見る（今回はlocal sweepを実施しない） ---------------------------------------------


def summarize_30x_hypothesis(grid: dict[str, dict[str, object]]) -> dict[str, object]:
    """「30倍が良い」を前提にせず、A〜Eのdevelopment ROIの並びだけを見る。複数年で明確な改善・安定が
    見えた場合だけ、次研究として24/27/30/33/36のlocal sweepを提案する（このrunでは実施しない）。"""
    rois = {key: cell["development"]["pooled"]["roi_pct"] for key, cell in grid.items()}
    worst_years = {key: cell["development"]["worst_year_roi_pct"] for key, cell in grid.items()}
    best_key = max(rois, key=lambda k: rois[k] if rois[k] is not None else -math.inf)
    return {
        "development_roi_by_condition": rois,
        "development_worst_year_roi_by_condition": worst_years,
        "best_pooled_roi_condition": best_key,
        "note": "最高ROIの条件を機械的に太字にしているだけで、採用可否は compare_to_baseline の多指標判定で決める。",
    }


# ---- 実行 ------------------------------------------------------------------------------------------------


def run_all(db_path: str | None = None, out_path: str = "models/lgbm/evaluations/win_odds_cap_research.json") -> dict[str, object]:
    import json
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from keiba_ai import db

    started = time.monotonic()
    resolved_db = db_path if db_path is not None else str(db.DEFAULT_DB_PATH)
    with db.connect(resolved_db) as conn:
        frame_all = load_frame(conn)
    frame_selectable = enforce_no_forward_holdout(frame_all)
    frame_dev = frame_selectable[frame_selectable["year"].isin(DEV_YEARS)]
    frame_reference = frame_selectable[frame_selectable["year"].isin(REFERENCE_YEARS)]
    frame_forward_holdout = forward_holdout_only(frame_all)

    grid = run_grid(frame_dev, frame_reference)
    checks = compare_to_baseline(grid)
    result = {
        "created_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds"),
        "forward_holdout_cutoff": FORWARD_HOLDOUT_CUTOFF,
        "ev_threshold_fixed": EV_THRESHOLD_FIXED,
        "ev_threshold_assumption_note": "predicted_final_odds基準のEV_projectedに対する別建ての採用済み数値"
                                       "しきい値は見当たらなかったため、損益分岐点(1.00)を前提として固定した。",
        "slot": SLOT,
        "dev_years": DEV_YEARS,
        "reference_years": REFERENCE_YEARS,
        "grid": grid,
        "adoption_checks": {k: v.__dict__ for k, v in checks.items()},
        "adoption_checks_all_pass": {k: v.all_pass for k, v in checks.items()},
        "odds_band_diagnostic": odds_band_diagnostic_by_period(frame_dev, frame_reference, frame_forward_holdout),
        "hypothesis_30x_structure_only": summarize_30x_hypothesis(grid),
        "forward_holdout_row_count_excluded_from_selection": int(len(frame_all) - len(frame_selectable)),
        "elapsed_min": round((time.monotonic() - started) / 60, 2),
    }
    from pathlib import Path

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return result


def main() -> int:
    result = run_all()
    print(f"完了（{result['elapsed_min']}分）。{result['forward_holdout_row_count_excluded_from_selection']}行を"
          f"forward holdoutとして候補選定から除外。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
