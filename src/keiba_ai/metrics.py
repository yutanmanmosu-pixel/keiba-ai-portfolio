"""評価指標: Log Loss、Brier score、ROC-AUC、キャリブレーション、単勝回収率。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from keiba_ai.eligibility import is_refund_target

CALIBRATION_BINS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0)


def normalize_within_race(race_ids: pd.Series, q: np.ndarray) -> np.ndarray:
    """表示用推定勝率 p_i = q_i / Σq_j（同じレース内で合計1）。"""
    q_series = pd.Series(q, index=race_ids.index)
    return (q_series / q_series.groupby(race_ids).transform("sum")).to_numpy()


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "roc_auc": auc,
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: tuple[float, ...] = CALIBRATION_BINS) -> list[dict[str, object]]:
    """確率帯ごとの 件数・平均予測勝率・実際の勝率。"""
    table = pd.DataFrame({"y": y, "p": p})
    table["bin"] = pd.cut(table["p"], bins=list(bins), include_lowest=True, labels=False)
    rows = []
    for i, (left, right) in enumerate(zip(bins[:-1], bins[1:])):
        group = table[table["bin"] == i]
        rows.append({
            "range": f"{left:.2f}-{right:.2f}",
            "count": int(len(group)),
            "mean_predicted": float(group["p"].mean()) if len(group) else None,
            "actual_win_rate": float(group["y"].mean()) if len(group) else None,
        })
    return rows


def top_pick_win_recovery(frame: pd.DataFrame, probability_column: str) -> dict[str, float | int | None]:
    """各レースで推定勝率1位（同率なら馬番の小さい方）に単勝100円を買った場合の回収率。

    出走取消・発走除外・競走除外（返還対象）の馬は購入候補にせず、購入件数・購入額に含めない。
    そのため返還額は0円で、回収率 = 払戻額 ÷ 購入額 × 100%。
    払戻は確定単勝オッズ×100円で近似した参考値（公式払戻ではない）。
    """
    refund_rows = (
        frame["abnormal_code_raw"].map(is_refund_target)
        if "abnormal_code_raw" in frame.columns
        else pd.Series(False, index=frame.index)
    )
    candidates = frame[~refund_rows]
    ordered = candidates.sort_values(["race_id", probability_column, "horse_number"], ascending=[True, False, True])
    picks = ordered.groupby("race_id", sort=False).head(1)
    hits = picks[picks["target"] == 1]
    missing_odds = int(hits["win_odds_final"].isna().sum())
    stake = 100 * len(picks)
    payout = float((hits["win_odds_final"].fillna(0) * 100).sum())
    return {
        "bets": int(len(picks)),
        "hits": int(len(hits)),
        "stake_yen": int(stake),
        "payout_yen": payout,
        "recovery_rate_pct": payout / stake * 100 if stake else None,
        "hit_rate": len(hits) / len(picks) if len(picks) else None,
        "hits_missing_odds": missing_odds,
        "refund_rows_excluded": int(refund_rows.sum()),
        "refund_yen": 0,
    }
