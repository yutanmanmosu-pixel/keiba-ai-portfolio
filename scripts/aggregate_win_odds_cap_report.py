"""v8-market-odds-cap-*.json（v8_market_runner.run() の生ログ）から、単勝オッズ上限研究の最終レポート
（models/lgbm/evaluations/win_odds_cap_research.json）を組み立てる（重い再学習はしない。集計だけ）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from keiba_ai.win_odds_cap_research import _max_drawdown, _max_losing_streak  # noqa: E402

SOURCE = Path("models/lgbm/evaluations/v8-market-odds-cap-20260926-150628.json")
OUT = Path("models/lgbm/evaluations/win_odds_cap_research.json")
DEV_YEARS = ("2022", "2023", "2024")
REFERENCE_YEARS = ("2025", "2026")
ARM_SLOT = "v8_10min"
BOOTSTRAP_DRAWS = 5000
SEED = 20260926


def _combine_payouts(by_year: dict, years: tuple[str, ...], key: str) -> tuple[list[float], list[bool], list[str]]:
    """複数年の1点ずつの購入を、日付順につなげる（連敗・drawdownは年をまたいで通しで数える）。"""
    all_order: list[str] = []
    all_hits: list[bool] = []
    all_payouts: list[float] = []
    for year in years:
        cell = by_year[year][ARM_SLOT]["odds_cap_conditions"][key]
        pairs = sorted(zip(cell["_order"], cell["_hits"], cell["_payouts"], strict=True))
        for date, hit, payout in pairs:
            all_order.append(date)
            all_hits.append(bool(hit))
            all_payouts.append(float(payout))
    return all_payouts, all_hits, all_order


def _bootstrap_ci(payouts: list[float], draws: int = BOOTSTRAP_DRAWS, seed: int = SEED) -> list[float] | None:
    if not payouts:
        return None
    arr = np.array(payouts, dtype=float)
    n = len(arr)
    rng = np.random.default_rng(seed)
    rois = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, size=n)
        rois[i] = arr[idx].sum() / (100.0 * n) * 100
    return [float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))]


def _period_summary(by_year: dict, years: tuple[str, ...], key: str) -> dict[str, object]:
    payouts, hits, _order = _combine_payouts(by_year, years, key)
    bets = len(payouts)
    stake = 100.0 * bets
    total = float(sum(payouts))
    sorted_payouts = sorted(payouts, reverse=True)
    yearly = {}
    for year in years:
        cell = by_year[year][ARM_SLOT]["odds_cap_conditions"][key]
        yearly[year] = {"bets": cell["bets"], "hits": cell["hits"], "recovery_rate_pct": cell["recovery_rate_pct"],
                        "profit_yen": cell["profit_yen"], "max_losing_streak_within_year": cell["max_losing_streak"]}
    year_rois = [v["recovery_rate_pct"] for v in yearly.values() if v["recovery_rate_pct"] is not None]
    return {
        "bets": bets, "hits": int(sum(hits)), "stake_yen": stake, "payout_yen": total, "profit_yen": total - stake,
        "roi_pct": (total / stake * 100) if stake else None,
        "worst_year_roi_pct": min(year_rois) if year_rois else None,
        "best_year_roi_pct": max(year_rois) if year_rois else None,
        "roi_ci95": _bootstrap_ci(payouts),
        "max_drawdown_yen": _max_drawdown(np.array(payouts) - 100.0) if bets else 0.0,
        "max_losing_streak_races_combined": _max_losing_streak(np.array(hits, dtype=bool)) if bets else 0,
        "top1_payout_share": (sorted_payouts[0] / total) if total and bets >= 1 else None,
        "top5_payout_share": (sum(sorted_payouts[:5]) / total) if total and bets >= 5 else None,
        "top10_payout_share": (sum(sorted_payouts[:10]) / total) if total and bets >= 10 else None,
        "roi_excl_top1_pct": ((total - sorted_payouts[0]) / (stake - 100.0) * 100) if bets > 1 else None,
        "roi_excl_top5_pct": ((total - sum(sorted_payouts[:5])) / (stake - 500.0) * 100) if bets > 5 else None,
        "roi_excl_top10_pct": ((total - sum(sorted_payouts[:10])) / (stake - 1000.0) * 100) if bets > 10 else None,
        "by_year": yearly,
    }


def _odds_band_period(by_year: dict, years: tuple[str, ...]) -> dict[str, list[dict[str, object]]]:
    return {year: by_year[year][ARM_SLOT]["odds_band_diagnostic"] for year in years}


def main() -> int:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    by_year = source["by_year"]
    cap_keys = list(by_year["2022"][ARM_SLOT]["odds_cap_conditions"])
    grid_development = {key: _period_summary(by_year, DEV_YEARS, key) for key in cap_keys}
    grid_reference = {key: _period_summary(by_year, REFERENCE_YEARS, key) for key in cap_keys}
    result = {
        "source_evaluation": str(SOURCE),
        "ev_threshold_fixed": 1.00,
        "ev_threshold_assumption_note": ("predicted_final_odds基準のEV_projectedに対する別建ての採用済み数値"
                                        "しきい値は見当たらなかったため、損益分岐点(1.00)を前提として固定した。"),
        "arm_slot": ARM_SLOT,
        "dev_years": DEV_YEARS,
        "reference_years": REFERENCE_YEARS,
        "note_2026_reference_partial": "reference期間の2026年データは frame cache（v8_plus_frame.pkl）の作成時点"
                                       "（2026-09-13まで）に限られる。2026-09-25以降のtrue forward holdoutは元々含まれていない。",
        "strict_nested_walk_forward": source.get("strict"), "strict_note": source.get("strict_note"),
        "grid_development": grid_development,
        "grid_reference": grid_reference,
        "odds_band_diagnostic_development": _odds_band_period(by_year, DEV_YEARS),
        "odds_band_diagnostic_reference": _odds_band_period(by_year, REFERENCE_YEARS),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"保存: {OUT}")
    for key in cap_keys:
        d, r = grid_development[key], grid_reference[key]
        print(f"{key}: dev ROI={d['roi_pct']:.2f}% (worst-year {d['worst_year_roi_pct']:.2f}%)"
              f"  ref ROI={r['roi_pct']:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
