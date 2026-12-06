"""本番用勝率モデルの評価: 確率の精度、比較対象、単勝100円購入の精算（HR の実払戻）、期待値購入ルールの候補比較。

確率の列:
- q               : モデルの生の確率（馬ごと）
- p_uncalibrated  : q をレース内で合計1にしたもの（q_i/Σq_j）
- p               : 補正後の表示用勝率（q_i^α/Σq_j^α。α=1 なら p_uncalibrated と同じ）。購入判断にはこれを使う

精算の契約（history_schema.py と同じ）:
- 的中・払戻は jv_payouts（HR）の単勝払戻金で決める。最終公式着順（target）では決めない。
- 出走取消・除外（1〜3）の馬は評価表に入っていないため購入候補にならない。返還額は0円で、回収率 = 払戻 ÷ 購入額。
- 1着同着のレースは評価表から除外済み（限定集計）。

確定オッズ・確定人気を使う比較（1番人気、オッズ逆数、オッズ帯、期待値ルール）は締切後の値を使った事後比較で、
締切前に同じ判断ができたことを意味しない。オッズはモデルの説明変数には入れない。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from keiba_ai.metrics import calibration_table, normalize_within_race, probability_metrics
from keiba_ai.production_calibration import power_normalize

STAKE_YEN = 100
EV_THRESHOLD_CANDIDATES: tuple[float, ...] = (1.00, 1.05, 1.10, 1.15, 1.20)  # 2024年の評価より前に固定
ODDS_CAP_CANDIDATES: tuple[float | None, ...] = (None, 30.0, 50.0, 100.0)  # None = 上限なし
MIN_BETS = 300
ODDS_BANDS: tuple[tuple[str, float, float], ...] = (
    ("30倍以下", 0.0, 30.0), ("30〜50倍", 30.0, 50.0), ("50〜100倍", 50.0, 100.0), ("100倍超", 100.0, math.inf),
)
POST_RACE_NOTICE = "確定オッズ・確定人気は締切後の値です。これを使う比較は事後比較で、締切前の判断の成績ではありません。"
TOP_PICK_NOTICE = "推定勝率1位を各レース100円購入した場合の成績は、モデルの順位付けの参考評価です。採用済みの購入戦略ではありません。"
RULE_DEFINITION = (
    "各レースで、確定単勝オッズが上限以下の馬のうち期待払戻倍率（補正後勝率p×確定単勝オッズ）が最も高い馬"
    "（同率は p の高い順→馬番の小さい順）が閾値以上なら単勝100円。候補は閾値 1.00/1.05/1.10/1.15/1.20 × "
    "オッズ上限 なし/30/50/100倍 の20通りで、2024年だけで比較する。"
)
RULE_ADOPTION_CRITERIA = (
    "次をすべて満たす候補だけを妥当とする（2024年の結果を見る前に固定）: "
    "(1) 購入300件以上 (2) 回収率100%以上 (3) 払戻の上位5件を除いても回収率100%以上 "
    "(4) 前半（1〜6月）・後半（7〜12月）の回収率がどちらも100%以上。"
    "妥当な候補が複数あれば、上位5件を除いた回収率が最も高いもの（同率は閾値の小さい順→上限の厳しい順）。"
    "妥当な候補がなければ期待値購入ルールは不採用（見送り）とし、勝率モデルの評価は続ける。"
)


def add_probabilities(frame: pd.DataFrame, q: np.ndarray, alpha: float = 1.0) -> pd.DataFrame:
    """生の確率 q、レース内正規化 p_uncalibrated、補正後の表示用勝率 p を付ける（どちらもレース内合計1）。"""
    scored = frame.copy()
    scored["q"] = q
    scored["p_uncalibrated"] = normalize_within_race(scored["race_id"], q)
    scored["p"] = scored["p_uncalibrated"] if alpha == 1.0 else power_normalize(scored["race_id"], q, alpha)
    return scored


# ---- 購入と精算 --------------------------------------------------------------------------------------------


def pick_model_top(frame: pd.DataFrame) -> pd.DataFrame:
    """各レースの推定勝率1位。同率なら馬番の小さい方。"""
    ordered = frame.sort_values(["race_id", "p", "horse_number"], ascending=[True, False, True], kind="stable")
    return ordered.groupby("race_id", sort=False).head(1)


def pick_favorite(frame: pd.DataFrame) -> pd.DataFrame:
    """単勝1番人気（確定人気。事後比較）。人気が無ければ確定オッズの低い順、同じなら馬番の小さい方。"""
    ordered = frame.sort_values(
        ["race_id", "final_popularity", "final_win_odds", "horse_number"], ascending=True, na_position="last", kind="stable"
    )
    return ordered.groupby("race_id", sort=False).head(1)


def pick_uniform(frame: pd.DataFrame) -> pd.DataFrame:
    """全馬一律1/頭数では全頭が同率のため、規則どおり馬番の最も小さい馬。"""
    return frame.sort_values(["race_id", "horse_number"], kind="stable").groupby("race_id", sort=False).head(1)


def pick_expected_value(frame: pd.DataFrame, threshold: float, odds_cap: float | None = None) -> pd.DataFrame:
    """オッズ上限以下の馬のうち期待払戻倍率1位（p×確定単勝オッズ）が閾値以上のレースだけ購入する。"""
    odds = frame["final_win_odds"]
    eligible = (odds > 0) & (True if odds_cap is None else odds <= odds_cap)
    candidates = frame[eligible].assign(ev=lambda f: f["p"] * f["final_win_odds"])
    ordered = candidates.sort_values(["race_id", "ev", "p", "horse_number"], ascending=[True, False, False, True], kind="stable")
    top = ordered.groupby("race_id", sort=False).head(1)
    return top[top["ev"] >= threshold - 1e-12]


def _max_drawdown(profit: np.ndarray) -> float:
    cumulative = np.concatenate(([0.0], np.cumsum(profit)))
    return float((np.maximum.accumulate(cumulative) - cumulative).max())


def settle(picks: pd.DataFrame) -> dict[str, object]:
    """単勝100円ずつの精算。払戻は HR の実払戻金（100円あたり）。"""
    ordered = picks.sort_values(["race_date", "race_id"], kind="stable")
    payout = ordered["win_payout_yen"].fillna(0.0).to_numpy(dtype=float)
    bets = len(ordered)
    stake = STAKE_YEN * bets
    total = float(payout.sum())
    hits = np.sort(payout[payout > 0])[::-1]
    top_decile = max(1, math.ceil(len(hits) * 0.10)) if len(hits) else 0
    top5 = float(hits[:5].sum())
    return {
        "bets": bets,
        "hits": int(len(hits)),
        "hit_rate": len(hits) / bets if bets else None,
        "stake_yen": stake,
        "payout_yen": total,
        "refund_yen": 0,
        "recovery_rate_pct": total / stake * 100 if stake else None,
        "recovery_excluding_top5_pct": (total - top5) / stake * 100 if stake else None,
        "profit_yen": total - stake,
        "max_drawdown_yen": _max_drawdown(payout - STAKE_YEN) if bets else 0.0,
        "top5_payout_share": top5 / total if total else None,
        "top10pct_hits_payout_share": float(hits[:top_decile].sum() / total) if total else None,
        "max_payout_yen": float(hits[0]) if len(hits) else None,
        "bets_in_races_without_payout_data": int((~ordered["has_payout"].astype(bool)).sum()),
    }


def cumulative_profit(picks: pd.DataFrame) -> list[dict[str, object]]:
    """月末ごとの累積損益（購入順は開催日→レースID）。"""
    ordered = picks.sort_values(["race_date", "race_id"], kind="stable")
    profit = ordered["win_payout_yen"].fillna(0.0) - STAKE_YEN
    monthly = profit.groupby(ordered["race_date"].str.slice(0, 7)).sum().cumsum()
    return [{"month": m, "cumulative_profit_yen": float(v)} for m, v in monthly.items()]


def settle_by(picks: pd.DataFrame, key: pd.Series) -> dict[str, dict[str, object]]:
    return {str(k): settle(group) for k, group in picks.groupby(key.loc[picks.index], sort=True)}


def _half(race_dates: pd.Series) -> pd.Series:
    return race_dates.str.slice(5, 7).astype(int).map(lambda m: "前半（1〜6月）" if m <= 6 else "後半（7〜12月）")


# ---- 確率の精度 ------------------------------------------------------------------------------------------


def _market_probabilities(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """確定オッズ逆数をレース内で合計1に正規化（事後比較）。全頭のオッズがあるレースだけ。"""
    odds = frame["final_win_odds"]
    complete = odds.gt(0).groupby(frame["race_id"]).transform("all")
    inverse = (1.0 / odds).where(complete)
    return inverse / inverse.groupby(frame["race_id"]).transform("sum"), complete


def _prob_summary(y: np.ndarray, p: np.ndarray) -> dict[str, object]:
    return {**probability_metrics(y, p), "mean_predicted": float(np.mean(p)), "actual_win_rate": float(np.mean(y))}


def probability_report(frame: pd.DataFrame) -> dict[str, object]:
    y = frame["target"].to_numpy()
    uniform = 1.0 / frame["field_rows"].to_numpy(dtype=float)
    market, complete = _market_probabilities(frame)
    subset = complete.to_numpy()
    q_sums = frame.groupby("race_id")["q"].sum()
    p_sums = frame.groupby("race_id")["p"].sum()
    return {
        "rows": int(len(frame)),
        "races": int(frame["race_id"].nunique()),
        "raw_q": _prob_summary(y, frame["q"].to_numpy()),
        "normalized_uncalibrated_p": _prob_summary(y, frame["p_uncalibrated"].to_numpy()),
        "normalized_p": _prob_summary(y, frame["p"].to_numpy()),
        "uniform_1_over_n": _prob_summary(y, uniform),
        "market_subset": {
            "races": int(frame.loc[subset, "race_id"].nunique()),
            "note": "確定オッズ逆数のレース内正規化（事後比較）。全頭の確定オッズがあるレースだけで、同じレースのモデルpと比べる。",
            "market_implied": _prob_summary(y[subset], market[subset].to_numpy()) if subset.any() else None,
            "model_p_same_races": _prob_summary(y[subset], frame.loc[subset, "p"].to_numpy()) if subset.any() else None,
        },
        "calibration_p": calibration_table(y, frame["p"].to_numpy()),
        "calibration_p_uncalibrated": calibration_table(y, frame["p_uncalibrated"].to_numpy()),
        "calibration_q": calibration_table(y, frame["q"].to_numpy()),
        "race_probability_sums": {
            "q": {"mean": float(q_sums.mean()), "min": float(q_sums.min()), "median": float(q_sums.median()),
                  "max": float(q_sums.max())},
            "p": {"min": float(p_sums.min()), "max": float(p_sums.max())},
        },
        "top_pick_win_rate": {
            "model_p": float(pick_model_top(frame)["target"].mean()),
            "favorite_post_race": float(pick_favorite(frame)["target"].mean()),
            "uniform_lowest_number": float(pick_uniform(frame)["target"].mean()),
        },
    }


def odds_band_report(frame: pd.DataFrame, columns: tuple[str, ...] = ("q", "p_uncalibrated", "p")) -> list[dict[str, object]]:
    """確定オッズ帯ごとの件数・平均予測・実勝率・Log Loss・Brier（オッズは分析にだけ使う。事後比較）。"""
    odds = frame["final_win_odds"]
    rows = []
    bands = [(label, (odds > lo) & (odds <= hi)) for label, lo, hi in ODDS_BANDS] + [("確定オッズなし", ~(odds > 0))]
    for label, mask in bands:
        part = frame[mask]
        row: dict[str, object] = {"band": label, "rows": int(len(part)), "wins": int(part["target"].sum()),
                                  "actual_win_rate": float(part["target"].mean()) if len(part) else None}
        for column in columns:
            if len(part):
                metrics = probability_metrics(part["target"].to_numpy(), part[column].to_numpy())
                row[column] = {"mean_predicted": float(part[column].mean()), "log_loss": metrics["log_loss"],
                               "brier_score": metrics["brier_score"]}
            else:
                row[column] = None
        rows.append(row)
    return rows


def segment_report(frame: pd.DataFrame, key: pd.Series) -> dict[str, dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    for value, group in frame.groupby(key, sort=True):
        y = group["target"].to_numpy()
        top = pick_model_top(group)
        metrics = probability_metrics(y, group["p"].to_numpy())
        rows[str(value)] = {
            "rows": int(len(group)),
            "races": int(group["race_id"].nunique()),
            "log_loss_p": metrics["log_loss"],
            "brier_p": metrics["brier_score"],
            "top_pick_win_rate": float(top["target"].mean()),
            "top_pick_betting": settle(top),
        }
    return rows


# ---- 期待値購入ルールの候補 ---------------------------------------------------------------------------------


def rule_label(threshold: float, odds_cap: float | None) -> str:
    return f"閾値{threshold:.2f}・上限{'なし' if odds_cap is None else f'{odds_cap:.0f}倍'}"


def rule_detail(frame: pd.DataFrame, threshold: float, odds_cap: float | None) -> dict[str, object]:
    picks = pick_expected_value(frame, threshold, odds_cap)
    total = settle(picks)
    halves = settle_by(picks, _half(frame["race_date"])) if len(picks) else {}
    monthly = settle_by(picks, frame["race_date"].str.slice(0, 7)) if len(picks) else {}
    return {
        "threshold": threshold,
        "odds_cap": odds_cap,
        "label": rule_label(threshold, odds_cap),
        **total,
        "halves": halves,
        "by_month": {m: {k: s[k] for k in ("bets", "hits", "payout_yen", "recovery_rate_pct", "profit_yen")}
                     for m, s in monthly.items()},
        "median_odds_bought": float(picks["final_win_odds"].median()) if len(picks) else None,
    }


def rule_table(
    frame: pd.DataFrame,
    thresholds: tuple[float, ...] = EV_THRESHOLD_CANDIDATES,
    odds_caps: tuple[float | None, ...] = ODDS_CAP_CANDIDATES,
) -> list[dict[str, object]]:
    return [rule_detail(frame, t, cap) for cap in odds_caps for t in thresholds]


def rule_checks(row: dict[str, object], min_bets: int = MIN_BETS) -> dict[str, bool]:
    halves = row["halves"]
    assert isinstance(halves, dict)
    half_rates = [h["recovery_rate_pct"] for h in halves.values()]
    return {
        "購入300件以上": int(row["bets"]) >= min_bets,  # type: ignore[call-overload]
        "回収率100%以上": (row["recovery_rate_pct"] or 0) >= 100,  # type: ignore[operator]
        "上位5件除外でも100%以上": (row["recovery_excluding_top5_pct"] or 0) >= 100,  # type: ignore[operator]
        "前半・後半とも100%以上": len(half_rates) == 2 and all((r or 0) >= 100 for r in half_rates),
    }


def select_rule(table: list[dict[str, object]], min_bets: int = MIN_BETS) -> dict[str, object]:
    """RULE_ADOPTION_CRITERIA に従って採用候補を決める。妥当な候補がなければ不採用。"""
    valid = [row for row in table if all(rule_checks(row, min_bets).values())]
    if not valid:
        near = [row for row in table if int(row["bets"]) >= min_bets]  # type: ignore[call-overload]
        best = max(near, key=lambda r: float(r["recovery_rate_pct"] or 0), default=None)  # type: ignore[arg-type]
        return {
            "status": "不採用（見送り）",
            "adopted": None,
            "reason": "妥当性の条件をすべて満たす候補がありませんでした。"
            + (f" 購入300件以上で回収率が最も高い候補でも {best['label']} の {float(best['recovery_rate_pct']):.1f}%"  # type: ignore[arg-type]
               f"（上位5件除外 {float(best['recovery_excluding_top5_pct']):.1f}%）です。" if best else ""),  # type: ignore[arg-type]
        }
    cap_order = {None: 0, 100.0: 1, 50.0: 2, 30.0: 3}
    best = max(valid, key=lambda r: (round(float(r["recovery_excluding_top5_pct"]), 6), -float(r["threshold"]),  # type: ignore[arg-type]
                                     cap_order.get(r["odds_cap"], 0)))  # type: ignore[arg-type]
    return {"status": "採用", "adopted": {"threshold": best["threshold"], "odds_cap": best["odds_cap"]},
            "reason": f"{best['label']} が条件をすべて満たし、上位5件を除いた回収率が最も高い候補でした。"}


# ---- 期間の評価 ------------------------------------------------------------------------------------------


def evaluate_period(frame: pd.DataFrame, *, rule: dict[str, object] | None, include_rule_table: bool) -> dict[str, object]:
    """q・p を付けた評価表から、精度・比較対象・購入成績・内訳をまとめる。"""
    year = frame["race_date"].str.slice(0, 4)
    month = frame["race_date"].str.slice(0, 7)
    top = pick_model_top(frame)
    report: dict[str, object] = {
        "period": {"from": str(frame["race_date"].min()), "to": str(frame["race_date"].max())},
        "probability": probability_report(frame),
        "odds_bands": {"notice": POST_RACE_NOTICE, "rows": odds_band_report(frame)},
        "betting_top_pick": {
            "rule": "各レースの推定勝率p 1位に単勝100円（同率は馬番の小さい方）。払戻は HR の実払戻。",
            "notice": TOP_PICK_NOTICE,
            "total": settle(top),
            "by_year": settle_by(top, year),
            "by_month": settle_by(top, month),
            "by_surface": settle_by(top, frame["surface_label"]),
            "cumulative_profit_by_month": cumulative_profit(top),
        },
        "comparison_betting": {
            "notice": POST_RACE_NOTICE,
            "favorite_post_race": settle(pick_favorite(frame)),
            "uniform_lowest_number": settle(pick_uniform(frame)),
        },
        "segments": {"by_year": segment_report(frame, year), "by_month": segment_report(frame, month),
                     "by_surface": segment_report(frame, frame["surface_label"])},
        "limited_scope_note": "1着同着のレース、取消・除外の馬、予測対象外のレースを除いた限定集計です。",
    }
    if rule is not None:
        threshold, cap = float(rule["threshold"]), rule.get("odds_cap")  # type: ignore[arg-type]
        picks = pick_expected_value(frame, threshold, cap)  # type: ignore[arg-type]
        report["betting_adopted_rule"] = {
            "rule": rule_label(threshold, cap),  # type: ignore[arg-type]
            "notice": POST_RACE_NOTICE,
            "detail": rule_detail(frame, threshold, cap),  # type: ignore[arg-type]
            "by_surface": settle_by(picks, frame["surface_label"]),
            "cumulative_profit_by_month": cumulative_profit(picks),
        }
    if include_rule_table:
        report["rule_table"] = rule_table(frame)
    return report


# ---- 表示 ------------------------------------------------------------------------------------------------


def _f(value: object, digits: int = 4) -> str:
    return "―" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"  # type: ignore[str-format]


def _pct(value: object) -> str:
    return "―" if value is None else f"{float(value) * 100:.1f}%"  # type: ignore[arg-type]


def format_settlement(label: str, s: dict[str, object]) -> str:
    return (
        f"{label}: 購入{s['bets']}件 的中{s['hits']}件（{_pct(s['hit_rate'])}） 購入額{int(s['stake_yen']):,}円 "  # type: ignore[call-overload]
        f"払戻{float(s['payout_yen']):,.0f}円 回収率{_f(s['recovery_rate_pct'], 1)}% 収支{float(s['profit_yen']):+,.0f}円 "  # type: ignore[arg-type]
        f"最大DD{float(s['max_drawdown_yen']):,.0f}円"  # type: ignore[arg-type]
    )


def format_odds_bands(rows: list[dict[str, object]], columns: tuple[tuple[str, str], ...]) -> list[str]:
    lines = []
    for row in rows:
        if not row["rows"]:
            continue
        parts = [f"{row['band']:<8} {int(row['rows']):>6}件 実勝率 {_pct(row['actual_win_rate']):>6}"]  # type: ignore[call-overload]
        for key, label in columns:
            m = row[key]
            assert isinstance(m, dict)
            parts.append(f"{label} 平均{_pct(m['mean_predicted']):>6} LL {_f(m['log_loss'])} Brier {_f(m['brier_score'])}")
        lines.append("    " + " ｜ ".join(parts))
    return lines


def format_rule_table(table: list[dict[str, object]], *, monthly: bool = False) -> list[str]:
    lines = []
    for row in table:
        checks = rule_checks(row)
        halves = row["halves"]
        assert isinstance(halves, dict)
        half_text = " / ".join(f"{k[:2]}{_f(v['recovery_rate_pct'], 0)}%" for k, v in halves.items()) or "―"
        lines.append(
            f"    {row['label']:<16} 購入{int(row['bets']):>5} 的中{int(row['hits']):>4} 回収率{_f(row['recovery_rate_pct'], 1):>6}%"  # type: ignore[call-overload]
            f" 上位5件除外{_f(row['recovery_excluding_top5_pct'], 1):>6}% 上位5件寄与{_pct(row['top5_payout_share']):>6}"
            f" 最大DD{float(row['max_drawdown_yen']):>8,.0f}円 {half_text} 買い目オッズ中央値{_f(row['median_odds_bought'], 1)}"  # type: ignore[arg-type]
            f" {'○妥当' if all(checks.values()) else '×'}"
        )
        if monthly:
            by_month = row["by_month"]
            assert isinstance(by_month, dict)
            lines.append("      月別 購入/回収率: " + "  ".join(
                f"{m[5:]}月 {v['bets']}/{_f(v['recovery_rate_pct'], 0)}%" for m, v in by_month.items()))
    return lines


def format_period_report(title: str, report: dict[str, object]) -> str:
    prob = report["probability"]
    assert isinstance(prob, dict)
    lines = [f"[{title}] {report['period']['from']} 〜 {report['period']['to']}  {prob['rows']}行 / {prob['races']}レース"]  # type: ignore[index]
    lines.append(f"  ※{report['limited_scope_note']}")
    lines.append("  確率の精度（小さいほど良い: Log Loss・Brier / 大きいほど良い: ROC-AUC）")
    for key, label in (("normalized_p", "補正後の表示用勝率p"), ("normalized_uncalibrated_p", "補正前 q/Σq"),
                       ("raw_q", "生の確率q"), ("uniform_1_over_n", "比較: 全馬一律1/頭数")):
        m = prob[key]
        lines.append(f"    {label:<20} LogLoss {_f(m['log_loss'])}  Brier {_f(m['brier_score'])}  ROC-AUC {_f(m['roc_auc'])}")
    market = prob["market_subset"]
    if market["market_implied"]:
        lines.append(f"    比較: 確定オッズ逆数（事後比較・{market['races']}レース）"
                     f" LogLoss {_f(market['market_implied']['log_loss'])}  Brier {_f(market['market_implied']['brier_score'])}"
                     f"  ROC-AUC {_f(market['market_implied']['roc_auc'])}  ／同じレースのモデルp LogLoss {_f(market['model_p_same_races']['log_loss'])}")
    sums = prob["race_probability_sums"]
    lines.append(f"  レース内確率合計: q 平均{_f(sums['q']['mean'], 3)}（最小{_f(sums['q']['min'], 3)}〜最大{_f(sums['q']['max'], 3)}）"
                 f" / p 最小{_f(sums['p']['min'], 6)}〜最大{_f(sums['p']['max'], 6)}")
    top = prob["top_pick_win_rate"]
    lines.append(f"  1位の勝率: モデルp {_pct(top['model_p'])} ／ 1番人気（事後） {_pct(top['favorite_post_race'])}"
                 f" ／ 馬番最小（一律1/頭数） {_pct(top['uniform_lowest_number'])}")
    lines.append("  確率帯別の予測勝率と実勝率（補正前 q/Σq の帯 ／ 補正後 p の帯）:")
    for before, after in zip(prob["calibration_p_uncalibrated"], prob["calibration_p"]):
        left = f"{before['count']:>6}件 予測 {before['mean_predicted']:.3f} 実 {before['actual_win_rate']:.3f}" if before["count"] else f"{0:>6}件"
        right = f"{after['count']:>6}件 予測 {after['mean_predicted']:.3f} 実 {after['actual_win_rate']:.3f}" if after["count"] else f"{0:>6}件"
        lines.append(f"    {before['range']}: {left} ／ {right}")
    lines.append(f"  確定オッズ帯別（{POST_RACE_NOTICE}）:")
    lines += format_odds_bands(report["odds_bands"]["rows"], (("q", "q"), ("p_uncalibrated", "補正前"), ("p", "補正後")))  # type: ignore[index]
    betting = report["betting_top_pick"]
    assert isinstance(betting, dict)
    lines.append("  推定勝率1位を各レース100円（HR の実払戻で精算）")
    lines.append(f"    ※{TOP_PICK_NOTICE}")
    lines.append("    " + format_settlement("合計", betting["total"]))
    total = betting["total"]
    lines.append(f"    高額払戻の偏り: 上位5件が払戻総額の{_pct(total['top5_payout_share'])}、的中上位10%が{_pct(total['top10pct_hits_payout_share'])}"
                 f"（最高 {_f(total['max_payout_yen'], 0)}円）")
    for name, label in (("by_year", "年"), ("by_surface", "芝ダート")):
        for key, s in betting[name].items():
            lines.append("    " + format_settlement(f"{label} {key}", s))
    for key, s in betting["by_month"].items():
        lines.append("    " + format_settlement(f"月 {key}", s))
    comparison = report["comparison_betting"]
    assert isinstance(comparison, dict)
    lines.append(f"  比較（{comparison['notice']}）")
    lines.append("    " + format_settlement("単勝1番人気（事後比較）", comparison["favorite_post_race"]))
    lines.append("    " + format_settlement("馬番最小（一律1/頭数では全頭同率のため）", comparison["uniform_lowest_number"]))
    lines.append("  年・月・芝ダート別の精度（補正後p）と推定勝率1位の勝率:")
    for group in ("by_year", "by_month", "by_surface"):
        for key, seg in report["segments"][group].items():  # type: ignore[index]
            lines.append(f"    {key}: {seg['races']}レース LogLoss {_f(seg['log_loss_p'])} Brier {_f(seg['brier_p'])} 1位勝率 {_pct(seg['top_pick_win_rate'])}")
    if "rule_table" in report:
        lines.append(f"  期待値購入ルールの候補（{POST_RACE_NOTICE}）")
        lines.append(f"    規則: {RULE_DEFINITION}")
        lines += format_rule_table(report["rule_table"])  # type: ignore[arg-type]
    if "betting_adopted_rule" in report:
        adopted = report["betting_adopted_rule"]
        assert isinstance(adopted, dict)
        detail = adopted["detail"]
        lines.append(f"  採用した期待値購入ルール {adopted['rule']}（事後比較）:")
        lines.append("    " + format_settlement("合計", detail))
        for key, s in detail["halves"].items():
            lines.append("    " + format_settlement(key, s))
        for key, s in adopted["by_surface"].items():
            lines.append("    " + format_settlement(f"芝ダート {key}", s))
    return "\n".join(lines)
