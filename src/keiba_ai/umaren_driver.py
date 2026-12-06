"""馬連AI研究の実行係（umaren_runner の部品を、決めた順に流す）。単勝の本番には触れない。

流れ: 単勝側の表と馬連オッズを読む → 発表時刻の監査 → 組合せ表 → 年ごとに strict nested で評価
      → リーク対策の対照実験（偽薬・陽性対照）→ JSON に保存。
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai import db
from keiba_ai.umaren_data import RESEARCH_DB_PATH
from keiba_ai.umaren_runner import (EVAL_YEARS, FLOOR, PAIR_CORE, PAIR_EXTENDED, REFERENCE_YEARS, SEEDS, add_pair_features,
                                    audit_snapshot_times, build_pairs, build_top2_horses, compare_to_market, edge_table, load_finish,
                                    load_horses, load_snapshots, log, probability_metrics, race_log_loss, run_year, strategies)


def size_group(n: float) -> str:
    return "<=10頭" if n <= 10 else ("11-14頭" if n <= 14 else "15-18頭")


def summarize_arm(test: pd.DataFrame, p: np.ndarray, market: np.ndarray) -> dict[str, object]:
    return {**probability_metrics(test, p), "vs_market": compare_to_market(test, p, market)}


def combination_analysis(test: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    """組合せ数と歪み。頭数が増えると、AIと市場の差（edge）やその当たりやすさはどう変わるか。"""
    market = test["q_um"].to_numpy()
    frame = pd.DataFrame({"race_id": test["race_id"].to_numpy(), "n": test["n_horses"].round().astype(int).to_numpy(),
                          "edge": np.log(np.clip(p, FLOOR, 1) / market), "ev": p * test["odds5"].to_numpy(),
                          "hit": test["hit"].to_numpy(), "q": market, "p": p})
    frame["group"] = frame["n"].map(size_group)
    out = {}
    for group, part in frame.groupby("group"):
        race, hit = part["race_id"].to_numpy(), part["hit"].to_numpy(dtype=float)
        top = part[part["edge"] > 0.2]
        races = part["race_id"].nunique()
        out[group] = {"races": int(races), "pairs_per_race": float(len(part) / races),
                      "edge_abs_mean": float(part["edge"].abs().mean()), "edge_std": float(part["edge"].std()),
                      "ev_gt1_pairs_per_race": float((part["ev"] > 1).sum() / races),
                      "delta_race_logloss_vs_market": float(race_log_loss(race, part["p"].to_numpy(), hit).mean()
                                                           - race_log_loss(race, part["q"].to_numpy(), hit).mean()),
                      "edge_gt_0.2_pairs": int(len(top)),
                      "edge_gt_0.2_realized_over_market": float(top["hit"].mean() / top["q"].mean()) if len(top) else None}
    return out


def odds_drift(test: pd.DataFrame) -> dict[str, object]:
    """5分前から確定までのオッズ変動。EV は5分前のオッズで計算し、払戻は確定オッズなので、ここが EV と実現のずれの元になる。"""
    bands = [0, 5, 10, 20, 50, 100, 300, np.inf]
    ratio = (test["odds_final"] / test["odds5"]).to_numpy()
    band = pd.cut(test["odds5"], bands)
    frame = pd.DataFrame({"band": band, "ratio": ratio, "hit": test["hit"].to_numpy()})
    rows = {}
    for label, part in frame.groupby("band", observed=True):
        hits = part[part["hit"] == 1]
        rows[str(label)] = {"n": int(len(part)), "final_over_5min_mean": float(part["ratio"].mean()),
                            "final_over_5min_median": float(part["ratio"].median()),
                            "hit_pairs_final_over_5min_mean": float(hits["ratio"].mean()) if len(hits) else None}
    return rows


def win_vs_pair(test: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    """単勝では市場との差が小さいのに、馬連の組合せでは大きな edge がある組を取り出し、実現を見る。"""
    market = test["q_um"].to_numpy()
    pair_edge = np.log(np.clip(p, FLOOR, 1) / market)
    win_edge = np.maximum(np.abs(np.log(test["base_p_v8_a"] / test["p_mkt_a"])), np.abs(np.log(test["base_p_v8_b"] / test["p_mkt_b"]))).to_numpy()
    small = win_edge < 0.15
    result: dict[str, object] = {"pairs": int(len(test))}
    for label, mask in (("win_edge_small__pair_edge_pos(>0.3)", small & (pair_edge > 0.3)),
                        ("win_edge_small__pair_edge_neg(<-0.3)", small & (pair_edge < -0.3)),
                        ("win_edge_large(>=0.3)__pair_edge_pos(>0.3)", (win_edge >= 0.3) & (pair_edge > 0.3))):
        part = test[mask]
        result[label] = {"n": int(mask.sum()),
                         "realized_over_market": float(part["hit"].mean() / part["q_um"].mean()) if mask.sum() else None,
                         "realized_over_ai": float(part["hit"].mean() / p[mask].mean()) if mask.sum() else None}
    return result


def run_all(prod_db: str, data_path: str, pred_path: str, research_path: str, out_path: str, cache_path: str) -> dict[str, object]:
    started = time.perf_counter()
    conn = sqlite3.connect(f"file:{Path(prod_db).as_posix()}?mode=ro", uri=True)
    log("単勝側の表（監査済みの基本勝率）を読む")
    horses = load_horses(data_path, pred_path)
    finish = load_finish(conn)
    conn.close()
    log("馬連の時点オッズを読む")
    snaps = load_snapshots(research_path)
    audit = audit_snapshot_times(snaps.pop("_times"), prod_db)
    log(f"発表時刻の監査（未来のオッズの混入）: {audit}")
    assert all(v == 0 for k, v in audit.items() if k.startswith("violations_")), audit

    if Path(cache_path).is_file():
        log("組合せの表をキャッシュから読む")
        pairs, reasons = pd.read_pickle(cache_path)
    else:
        log("馬連の全組合せの表をつくる")
        pairs, reasons = build_pairs(horses, finish, snaps)
        pairs = add_pair_features(pairs, horses)
        no_hit = pairs.groupby("race_id")["hit"].sum()
        bad = no_hit[no_hit == 0].index
        reasons["dropped_no_hit_pair"] = int(len(bad))
        pairs = pairs[~pairs["race_id"].isin(bad)].reset_index(drop=True)
        pairs["race_code"] = pd.factorize(pairs["race_id"])[0]
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle((pairs, reasons), cache_path)
    log(f"組合せ {len(pairs):,}行 / {pairs['race_id'].nunique():,}レース  除外の内訳: {reasons}")
    horses_top2 = build_top2_horses(horses, finish)
    horses_top2 = horses_top2[horses_top2["race_id"].isin(pairs["race_id"].unique())]

    result: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                 "audit_snapshot_times": audit, "race_exclusions": reasons, "years": {}}
    for year in (*EVAL_YEARS, *REFERENCE_YEARS):
        log(f"=== {year} ===")
        core = run_year(pairs, horses_top2, year, features=PAIR_CORE)
        ext = run_year(pairs, horses_top2, year, features=PAIR_EXTENDED)
        test = core["test"]
        probs = dict(core["probs"])
        probs["C_pair_ext"] = ext["probs"]["C_pair_mean"]
        market = probs["MKT_umaren"]
        arms = {name: summarize_arm(test, p, market) for name, p in probs.items() if not name.endswith("_std")}
        p_c = probs["C_pair_mean"]
        lower = np.clip(p_c - probs["C_pair_std"], 0, 1)
        races_n = int(test["race_id"].nunique())
        a_adj = probs.get("A_pl_v8adj")
        a_lower = np.clip(a_adj - probs["A_pl_v8adj_std"], 0, 1) if a_adj is not None else None
        result["years"][str(year)] = {
            "odds_drift": odds_drift(test),
            "info": core["info"], "info_ext": {k: v for k, v in ext["info"].items() if k.startswith("C_")}, "arms": arms,
            "edge_bins_C": edge_table(test, p_c),
            "edge_bins_A_pl_v8adj": edge_table(test, a_adj) if a_adj is not None else None,
            "strategies": {"C_pair": strategies(test, p_c, lower, races_n), "B_top2": strategies(test, probs["B_top2"], None, races_n),
                           "A_pl_v8adj": strategies(test, a_adj, a_lower, races_n) if a_adj is not None else None,
                           "A_pl_v8adj_flat1000": strategies(test, a_adj, a_lower, races_n, flat_per_race=1000.0) if a_adj is not None else None,
                           "MKT_umaren": strategies(test, market, None, races_n, rank_by_probability=True, include_all_pairs=True),
                           "C_pair_flat1000": strategies(test, p_c, lower, races_n, flat_per_race=1000.0)},
            "combination": combination_analysis(test, p_c), "win_vs_pair": win_vs_pair(test, p_c),
            "sum_check_max_dev": {name: float(np.abs(pd.Series(p).groupby(test["race_id"].to_numpy()).sum() - 1).max())
                                  for name, p in probs.items() if not name.endswith("_std")}}
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        log(f"{year}: C Race LL {arms['C_pair_mean']['race_logloss']:.4f} / 市場 {arms['MKT_umaren']['race_logloss']:.4f} / "
            f"Δ {arms['C_pair_mean']['vs_market']['delta_race_logloss']['mean']:+.4f}")

    log("=== リーク対策の対照実験（2023年）===")
    placebo = run_year(pairs, horses_top2, 2023, features=PAIR_CORE, placebo=True, seeds=SEEDS[:2])
    leak = run_year(pairs, horses_top2, 2023, features=PAIR_CORE, extra_feature="LEAK_log_final_um", seeds=SEEDS[:2])
    result["leak_controls"] = {
        "placebo_label_shuffle_delta_vs_market": compare_to_market(placebo["test"], placebo["probs"]["C_pair_mean"], placebo["probs"]["MKT_umaren"])["delta_race_logloss"]["mean"],
        "positive_control_final_odds_delta_vs_market": compare_to_market(leak["test"], leak["probs"]["C_pair_mean"], leak["probs"]["MKT_umaren"])["delta_race_logloss"]["mean"],
        "actual_2023_delta_vs_market": result["years"]["2023"]["arms"]["C_pair_mean"]["vs_market"]["delta_race_logloss"]["mean"],
        "reading": "偽薬は市場より悪い（Δ>0）、陽性対照は大幅に良い（Δ<<0）、実際は両者の間になるはず"}
    result["elapsed_min"] = round((time.perf_counter() - started) / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分 / 対照実験 {json.dumps(result['leak_controls'], ensure_ascii=False)}")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連AI研究（strict nested walk-forward）。単勝の本番には触れない")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    p.add_argument("--predictions", default="data/snapshots/market_edge_predictions.pkl")
    p.add_argument("--research-db", default=str(RESEARCH_DB_PATH))
    p.add_argument("--out", default=f"models/lgbm/evaluations/umaren-{datetime.now():%Y%m%d-%H%M%S}.json")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    args = p.parse_args(argv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    run_all(db.DEFAULT_DB_PATH, args.data, args.predictions, args.research_db, args.out, args.cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
