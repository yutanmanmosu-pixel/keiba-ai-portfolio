"""馬連の前向き記録の比較: A（現行 umaren-pl-v8adj-g080-v1）と B（λ補正＋M3）。**購入ルールは作らない。**

同一レース・同一 timestamp・同一の5分前オッズ・同一の確定オッズと払戻で、モデルだけが異なる状態で比べる:
- 両方の版が保存され、精算済みで、組が完全（complete=1）で、凍結後の取消（refunded）が無いレースだけを使う。
- 比べるもの: Race LogLoss と Brier・市場との差・A に対する B の差（対応のある bootstrap）・edge 帯ごとの校正・
  EV の正直さ（EV の平均と実現の平均）・事前に固定した戦略の ROI と外れ値依存（上位1/5/10件除外・最大連敗・bootstrap 95%CI）。
- 「EV」は各モデルの主 EV: A = ev_current、B = ev_projected。B の ev_current も並べる（λ 補正だけの効果を分けて見るため）。
- 結果は umaren_prediction_results（後から結合した確定オッズ・払戻）だけを使う。予測の行は読むだけ。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai import db
from keiba_ai.umaren_forward import MODEL_VERSION
from keiba_ai.umaren_forward_b import MODEL_VERSION_B

EDGE_BINS = [-np.inf, -0.5, -0.2, 0.0, 0.2, 0.5, np.inf]
EDGE_LABELS = ["<-0.5", "-0.5~-0.2", "-0.2~0", "0~0.2", "0.2~0.5", ">0.5"]
CAP = 5                      # 1レース最大点数（事前固定。研究と同じ）
FLOOR = 1e-12


def load_comparable(conn: sqlite3.Connection, date_from: str, date_to: str, *, include_incomplete: bool = False,
                    include_refunded: bool = False) -> tuple[pd.DataFrame, dict[str, int]]:
    """A と B の両方があり、精算済みで、条件を満たすレースの行。返す2つ目は除外の内訳。"""
    frame = pd.read_sql_query("SELECT * FROM umaren_prediction_results WHERE race_date BETWEEN ? AND ? AND hit IS NOT NULL",
                              conn, params=(date_from, date_to))
    info = {"settled_races": int(frame["race_id"].nunique())}
    both = frame.groupby("race_id")["model_version"].nunique()
    keep = set(both[both == 2].index)
    info["dropped_only_one_model"] = info["settled_races"] - len(keep)
    if not include_incomplete:
        incomplete = set(frame.loc[frame["complete"] == 0, "race_id"])
        info["dropped_incomplete"] = len(keep & incomplete)
        keep -= incomplete
    if not include_refunded:
        refunded = set(frame.loc[frame["refunded"] == 1, "race_id"])
        info["dropped_refunded(凍結後の取消)"] = len(keep & refunded)
        keep -= refunded
    info["compared_races"] = len(keep)
    return frame[frame["race_id"].isin(keep)].copy(), info


def _race_ll(frame: pd.DataFrame, column: str) -> pd.Series:
    mass = (frame[column] * frame["hit"]).groupby(frame["race_id"]).sum()
    return -np.log(mass.clip(lower=FLOOR, upper=1.0))


def _race_brier(frame: pd.DataFrame, column: str) -> pd.Series:
    return ((frame[column] - frame["hit"]) ** 2).groupby(frame["race_id"]).sum()


def _boot(diff: np.ndarray, draws: int = 2000, seed: int = 20260922) -> dict[str, float]:
    if len(diff) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(draws, len(diff)))].mean(axis=1)
    return {"mean": float(diff.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975))}


def calibration_by_edge(part: pd.DataFrame) -> list[dict[str, object]]:
    edge = np.log(np.clip(part["pair_probability"], FLOOR, 1) / part["market_probability"])
    band = pd.cut(edge, EDGE_BINS, labels=EDGE_LABELS)
    rows = []
    for label in EDGE_LABELS:
        sub = part[band == label]
        if len(sub):
            rows.append({"bin": label, "n": int(len(sub)), "ai_mean_p": float(sub["pair_probability"].mean()),
                         "market_mean_p": float(sub["market_probability"].mean()), "realized_rate": float(sub["hit"].mean()),
                         "realized_over_ai": float(sub["hit"].mean() / sub["pair_probability"].mean()),
                         "realized_over_market": float(sub["hit"].mean() / sub["market_probability"].mean())})
    return rows


def ev_honesty(part: pd.DataFrame, ev: pd.Series, threshold: float = 1.0) -> dict[str, float]:
    """EV >= threshold の組で、EV の平均と実現した払戻倍率（=払戻÷100）の平均。1に近い（実現÷EV）ほど EV が正直。"""
    realized = part["payout_yen"] / 100.0
    mask = ev >= threshold
    if not mask.any():
        return {"n": 0}
    return {"n": int(mask.sum()), "ev_mean": float(ev[mask].mean()), "realized_mean": float(realized[mask].mean()),
            "realized_over_ev": float(realized[mask].mean() / ev[mask].mean())}


def strategies(part: pd.DataFrame, ev: pd.Series, ev_lower: pd.Series | None) -> dict[str, dict[str, object]]:
    from keiba_ai.umaren_runner import bet_summary

    frame = pd.DataFrame({"race_id": part["race_id"].to_numpy(), "ev": ev.to_numpy(), "payout": part["payout_yen"].to_numpy(dtype=float)})
    frame["rank"] = frame.groupby("race_id")["ev"].rank(method="first", ascending=False)
    defs = {"top1": frame["rank"] <= 1, "top3": frame["rank"] <= 3, "top5": frame["rank"] <= 5,
            "EV>=1.00": (frame["ev"] >= 1.00) & (frame["rank"] <= CAP), "EV>=1.05": (frame["ev"] >= 1.05) & (frame["rank"] <= CAP),
            "EV>=1.10": (frame["ev"] >= 1.10) & (frame["rank"] <= CAP)}
    if ev_lower is not None:
        frame["lower"] = ev_lower.to_numpy()
        frame["rank_lower"] = frame.groupby("race_id")["lower"].rank(method="first", ascending=False)
        defs["EV_lower>=1.00"] = (frame["lower"] >= 1.00) & (frame["rank_lower"] <= CAP)
    races = frame["race_id"].nunique()
    out = {}
    for name, mask in defs.items():
        bets = frame[mask][["race_id", "payout"]].copy()
        bets["cost"] = 100.0
        out[name] = bet_summary(bets, races)
    return out


def compare(conn: sqlite3.Connection, date_from: str, date_to: str, **filters) -> dict[str, object]:
    frame, info = load_comparable(conn, date_from, date_to, **filters)
    result: dict[str, object] = {"period": [date_from, date_to], "filters": info, "models": {}}
    if frame.empty:
        result["note"] = "比較できるレースがまだありません"
        return result
    a = frame[frame["model_version"] == MODEL_VERSION].sort_values(["race_id", "horse_a", "horse_b"]).reset_index(drop=True)
    b = frame[frame["model_version"] == MODEL_VERSION_B].sort_values(["race_id", "horse_a", "horse_b"]).reset_index(drop=True)
    # 同一 race・同一 timestamp・同一オッズ・同一組であることを確認（モデルだけが違う）
    same_keys = ["race_id", "horse_a", "horse_b", "prediction_timestamp", "odds_announced_at", "current_umaren_odds", "market_probability",
                 "final_umaren_odds", "payout_yen", "post_time"]
    identical = a[same_keys].equals(b[same_keys])
    result["same_snapshot_check"] = {"identical_rows_except_model": bool(identical), "pairs": int(len(a))}
    ll_m = _race_ll(a, "market_probability")
    ll_a, ll_b = _race_ll(a, "pair_probability"), _race_ll(b, "pair_probability")
    br_a, br_b, br_m = _race_brier(a, "pair_probability"), _race_brier(b, "pair_probability"), _race_brier(a, "market_probability")
    result["head_to_head"] = {"races": int(len(ll_a)), "delta_race_logloss_B_minus_A": _boot((ll_b - ll_a).to_numpy()),
                              "delta_race_brier_B_minus_A": _boot((br_b - br_a).to_numpy()), "B_better_race_share": float((ll_b < ll_a).mean())}
    arms = {"A": (a, a["ev_current"], a["ev_lower"], "ev_current"),
            "B": (b, b["ev_projected"], b["ev_lower_projected"], "ev_projected"),
            "B_ev_current": (b, b["ev_current"], b["ev_lower"], "ev_current")}
    for name, (part, ev, lower, ev_name) in arms.items():
        base = "A" if name == "A" else "B"
        ll, br = (ll_a, br_a) if base == "A" else (ll_b, br_b)
        entry: dict[str, object] = {"model_version": MODEL_VERSION if base == "A" else MODEL_VERSION_B, "ev_used": ev_name}
        if name != "B_ev_current":
            entry["probability"] = {"race_logloss": float(ll.mean()), "race_brier": float(br.mean()), "market_race_logloss": float(ll_m.mean()),
                                    "delta_logloss_vs_market": _boot((ll - ll_m).to_numpy()), "delta_brier_vs_market": _boot((br - br_m).to_numpy()),
                                    "calibration_by_edge": calibration_by_edge(part)}
        entry["ev_honesty_ge_1.00"] = ev_honesty(part, ev, 1.0)
        entry["ev_honesty_ge_1.05"] = ev_honesty(part, ev, 1.05)
        entry["strategies"] = strategies(part, ev, lower)
        result["models"][name] = entry
    return result


def format_report(result: dict[str, object]) -> str:
    lines = [f"期間 {result['period'][0]} 〜 {result['period'][1]} / 比較に使えたレース: {result['filters'].get('compared_races', 0)}  内訳 {result['filters']}"]
    if "note" in result:
        return "\n".join(lines + [result["note"]])
    lines.append(f"同一スナップショット確認: {result['same_snapshot_check']}")
    h = result["head_to_head"]
    d = h["delta_race_logloss_B_minus_A"]
    lines.append(f"B − A（負ならBが良い）: Race LL {d['mean']:+.4f} [{d['lo']:+.4f},{d['hi']:+.4f}] / Brier {h['delta_race_brier_B_minus_A']['mean']:+.5f} / Bが良かったレース比率 {h['B_better_race_share']:.3f}")
    for name, m in result["models"].items():
        lines.append(f"-- {name}（{m['model_version']} / EV={m['ev_used']}）")
        if "probability" in m:
            p = m["probability"]
            dm = p["delta_logloss_vs_market"]
            lines.append(f"   Race LL {p['race_logloss']:.4f}（市場 {p['market_race_logloss']:.4f}, 差 {dm['mean']:+.4f} [{dm['lo']:+.4f},{dm['hi']:+.4f}]） Brier {p['race_brier']:.4f}")
            top = [r for r in p["calibration_by_edge"] if r["bin"] in (">0.5", "0.2~0.5")]
            lines.append("   最上位edge帯 " + " / ".join(f"[{r['bin']}] n{r['n']} 実現÷AI {r['realized_over_ai']:.2f} 実現÷市場 {r['realized_over_market']:.2f}" for r in top))
        for key in ("ev_honesty_ge_1.00", "ev_honesty_ge_1.05"):
            e = m[key]
            lines.append(f"   {key}: " + (f"n{e['n']} EV{e['ev_mean']:.3f} → 実現{e['realized_mean']:.3f}（比 {e['realized_over_ev']:.2f}）" if e.get("n") else "該当なし"))
        for sname, s in m["strategies"].items():
            if s.get("bets"):
                lines.append(f"   {sname:15s} 点{s['bets']:>5} 的中{s['hit_rate_pct']:4.1f}% ROI{s['roi_pct']:6.1f}% 除1{s['roi_drop_top1']:6.1f} 除5{s['roi_drop_top5']:6.1f} 除10{s['roi_drop_top10']:6.1f} 連敗{s['max_losing_streak_races']} CI[{s['roi_ci95'][0]:.0f},{s['roi_ci95'][1]:.0f}]")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="馬連の前向き記録の比較（A: 現行 / B: λ補正＋M3）。購入ルールは作らない")
    parser.add_argument("--db", default=str(db.DEFAULT_DB_PATH))
    parser.add_argument("--from-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--to-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--include-incomplete", action="store_true")
    parser.add_argument("--include-refunded", action="store_true")
    parser.add_argument("--json", help="結果を JSON で保存するパス")
    args = parser.parse_args(argv)
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    result = compare(conn, args.from_date, args.to_date, include_incomplete=args.include_incomplete, include_refunded=args.include_refunded)
    print(format_report(result))
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
