"""馬連 v2 研究の実行係。既存データだけを使う（新規 backfill・JV-Link 操作なし）。

比較:
  A. v1 PL（v8・5分前市場補正）
  B. A + λ補正（市場へ寄せる）
  C. A + 残差ブースティング（時系列オッズ抜き）
  D. C + 馬連オッズの時系列（30/20/10分前・変化率・人気順位変化）
  E. D + final odds v2（確定/5分前オッズの予測に時系列を使う）
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai import db
from keiba_ai.umaren_data import RESEARCH_DB_PATH
from keiba_ai.umaren_odds_model import fit_lambda, pl_v8adj, shrink_toward_market
from keiba_ai.umaren_runner import (EVAL_YEARS, REFERENCE_YEARS, bet_summary, compare_to_market, edge_table, log,
                                    probability_metrics, race_log_loss, strategies)
from keiba_ai.umaren_v2 import (FINAL_ODDS_5MIN_ONLY, FINAL_ODDS_WITH_TS, RESID_FEATURES_NO_TS, RESID_FEATURES_WITH_TS,
                                build_pairs_v2, fit_final_odds_v2, fit_residual_model, pl_baseline)


def _metrics(test: pd.DataFrame, p: np.ndarray, market: np.ndarray) -> dict[str, object]:
    return {**probability_metrics(test, p), "vs_market": compare_to_market(test, p, market)}


def _vs_pl(test: pd.DataFrame, p: np.ndarray, p_pl: np.ndarray) -> dict[str, object]:
    race, hit = test["race_id"].to_numpy(), test["hit"].to_numpy(dtype=float)
    d_ll = race_log_loss(race, p, hit) - race_log_loss(race, p_pl, hit)
    from keiba_ai.umaren_runner import paired_bootstrap

    return paired_bootstrap(d_ll)


def run_year(pairs: pd.DataFrame, year: int) -> dict[str, object]:
    log(f"=== {year} ===")
    base = pl_baseline(pairs, year)
    test, p_pl, gamma = base["test"], base["p"], base["gamma"]
    market = test["q_um"].to_numpy()

    lam = fit_lambda(pairs[pairs["year"] == year - 1], pl_v8adj(pairs[pairs["year"] == year - 1], gamma))
    p_b = shrink_toward_market(p_pl, market, test["race_id"].to_numpy(), lam)

    resid_c = fit_residual_model(pairs, year, RESID_FEATURES_NO_TS)
    resid_d = fit_residual_model(pairs, year, RESID_FEATURES_WITH_TS)

    entry: dict[str, object] = {"gamma": gamma, "lambda": lam, "resid_c_rounds": resid_c["rounds"], "resid_c_alpha": resid_c["alpha"],
                                "resid_d_rounds": resid_d["rounds"], "resid_d_alpha": resid_d["alpha"],
                                "resid_c_top_gain": resid_c["top_gain"], "resid_d_top_gain": resid_d["top_gain"]}
    probs = {"A_PL": p_pl, "B_PL_lambda": p_b, "C_PL_residual": resid_c["p"], "D_PL_residual_timeseries": resid_d["p"]}
    entry["probability"] = {name: _metrics(test, p, market) for name, p in probs.items()}
    entry["vs_pl_baseline"] = {name: _vs_pl(test, p, p_pl) for name, p in probs.items() if name != "A_PL"}
    entry["edge_bins"] = {name: edge_table(test, p) for name, p in probs.items()}
    entry["sum_check_max_dev"] = {name: float(np.abs(pd.Series(p).groupby(test["race_id"].to_numpy()).sum() - 1).max())
                                  for name, p in probs.items()}

    # final odds v2: D の確率 × (5分前だけ vs 時系列込み) の予測最終オッズ
    fo_5 = fit_final_odds_v2(pairs, year, FINAL_ODDS_5MIN_ONLY)
    fo_ts = fit_final_odds_v2(pairs, year, FINAL_ODDS_WITH_TS)
    entry["final_odds_v2"] = {"5min_only": {k: v for k, v in fo_5.items() if k != "test" and k != "ratio"},
                              "with_timeseries": {k: v for k, v in fo_ts.items() if k != "test" and k != "ratio"}}
    ev_e = resid_d["p"] * test["odds5"].to_numpy() * fo_ts["ratio"]
    ev_e_current = resid_d["p"] * test["odds5"].to_numpy()
    races_n = int(test["race_id"].nunique())
    lower_d = np.clip(resid_d["p"] - resid_d["p_std"], 0, None)
    entry["strategies"] = {
        "A_PL": strategies(test, p_pl, None, races_n),
        "B_PL_lambda": strategies(test, p_b, None, races_n),
        "D_PL_residual_ts": strategies(test, resid_d["p"], lower_d, races_n),
        "E_final_odds_v2_ev_current": strategies(test, resid_d["p"], lower_d, races_n, ev_values=ev_e_current),
        "E_final_odds_v2_ev_projected": strategies(test, resid_d["p"], lower_d, races_n, ev_values=ev_e, ev_lower_values=lower_d * fo_ts["ratio"]),
    }
    return entry


def run_all(prod_db: str, data_path: str, pred_path: str, research_path: str, out_path: str, cache_path: str) -> dict[str, object]:
    started = time.perf_counter()
    if Path(cache_path).is_file():
        log(f"v2 のペア表をキャッシュから読む: {cache_path}")
        pairs = pd.read_pickle(cache_path)
    else:
        pairs = build_pairs_v2(prod_db, data_path, pred_path, research_path)
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        pairs.to_pickle(cache_path)
    result: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "years": {}}
    for year in (*EVAL_YEARS, *REFERENCE_YEARS):
        result["years"][str(year)] = run_year(pairs, year)
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    result["elapsed_min"] = round((time.perf_counter() - started) / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連v2研究（既存データのみ・strict nested walk-forward）")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    p.add_argument("--predictions", default="data/snapshots/market_edge_predictions.pkl")
    p.add_argument("--research-db", default=str(RESEARCH_DB_PATH))
    p.add_argument("--out", default=f"models/lgbm/evaluations/umaren-v2-{datetime.now():%Y%m%d-%H%M%S}.json")
    p.add_argument("--cache", default="data/umaren/pairs_cache_v2.pkl")
    args = p.parse_args(argv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    run_all(db.DEFAULT_DB_PATH, args.data, args.predictions, args.research_db, args.out, args.cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
