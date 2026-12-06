"""馬単市場データの評価コード（事前実装）。**馬単オッズ・払戻はまだ本番では取得していない**ため、
このモジュールは合成データでのみ動作確認済みで、実データでの結果はまだ無い。取得後すぐ使えるように
先に用意しておく（要件7〜11）。

比較する3本（同じレース集合・同じ実現値で）:
- A. market: 馬単市場のimplied probability（overroundで正規化。合計1）
- B. Ordered PL: `umatan_data.ordered_pl_pair_probabilities`（v8ロジット起点。要件2の既存馬連PLと同じ考え方）
- C. direction residual v1: `umatan_driver.fit_direction_residual` の予測（要件のD。研究で一貫した追加価値を確認済み）

購入ルールは決めない。EV・ROIは参考評価のみで、確率品質（LogLoss/Brier/calibration/AUC）を優先する。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from keiba_ai.odds_momentum_driver import bootstrap_ci, calibration_error

FLOOR = 1e-12


# ---------------------------------------------------------------------------------------------------------
# 要件7: 市場確率（n×(n-1)のoverround正規化）
# ---------------------------------------------------------------------------------------------------------


def market_implied_probabilities(odds: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    """馬単オッズ（順序つき・n×(n-1)組）→ implied probability。1/オッズをレース内合計1に正規化する
    （overroundをそのまま除去する、最も単純な正規化。的中率が組ごとに大きく異なる馬単では、単勝のような
    より精密な正規化法が別途要るかもしれない点は今後の課題として明記する）。"""
    inv = {pair: 1.0 / o for pair, o in odds.items() if o is not None and o > 0}
    total = sum(inv.values())
    if total <= 0:
        return {}
    return {pair: v / total for pair, v in inv.items()}


def assert_market_probabilities_sum_to_one(odds: dict[tuple[str, str], float], atol: float = 1e-9) -> None:
    total = sum(market_implied_probabilities(odds).values())
    if abs(total - 1.0) > atol:
        raise AssertionError(f"市場確率の合計が1になっていません: {total}")


# ---------------------------------------------------------------------------------------------------------
# 要件11の評価指標（race-level。実現したordered pairに割り当てた確率で評価する。全arm共通）
# ---------------------------------------------------------------------------------------------------------


def race_log_loss_for_realized_outcome(predicted_prob_of_actual: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(predicted_prob_of_actual, FLOOR, 1.0))


def race_brier_for_realized_outcome(predicted_prob_of_actual: np.ndarray) -> np.ndarray:
    return (1.0 - predicted_prob_of_actual) ** 2


@dataclass(frozen=True)
class ArmMetrics:
    races: int
    race_logloss: float
    race_brier: float
    calibration_error: float
    auc_reference: float | None
    delta_vs_market: dict[str, float] | None


def arm_metrics(p_actual: np.ndarray, p_market: np.ndarray | None = None,
                calibration_labels: np.ndarray | None = None, calibration_probs: np.ndarray | None = None) -> ArmMetrics:
    """1本（market/Ordered PL/direction residual のいずれか）ぶんの評価。calibration_labels/probsを渡すと
    （実現ペアに限らない）二値calibrationも計算する（AI-market edge calibrationに使う。要件7）。"""
    ll = race_log_loss_for_realized_outcome(p_actual)
    br = race_brier_for_realized_outcome(p_actual)
    cal = calibration_error(calibration_probs, calibration_labels) if calibration_probs is not None else float("nan")
    auc = float(roc_auc_score(calibration_labels, calibration_probs)) if (
        calibration_labels is not None and len(np.unique(calibration_labels)) > 1) else None
    delta = bootstrap_ci(ll - race_log_loss_for_realized_outcome(p_market)) if p_market is not None else None
    return ArmMetrics(int(len(p_actual)), float(ll.mean()), float(br.mean()), cal, auc, delta)


def compare_arms(frame: pd.DataFrame, *, market_col: str, ordered_pl_col: str, direction_residual_col: str) -> dict[str, object]:
    """要件7・8: market/Ordered PL/direction residual を同じレース集合で比較する。frameは1行=1レース
    （実現したordered pairに割り当てた各armの確率列を持つ）。"""
    out = {}
    market = frame[market_col].to_numpy()
    for name, col in (("A_market", market_col), ("B_ordered_pl", ordered_pl_col), ("C_direction_residual", direction_residual_col)):
        p = frame[col].to_numpy()
        out[name] = arm_metrics(p, p_market=market if col != market_col else None)
    # 要件8: direction residualがOrdered PLに対して改善した組は、市場に対しても過小評価されていたか
    ll_pl = race_log_loss_for_realized_outcome(frame[ordered_pl_col].to_numpy())
    ll_resid = race_log_loss_for_realized_outcome(frame[direction_residual_col].to_numpy())
    improved = ll_resid < ll_pl  # 残差モデルの方が実現ペアに高い確率を割り当てていた
    market_underpriced = frame[direction_residual_col].to_numpy() > market  # 残差モデルの確率が市場より高い
    out["improved_by_residual_and_underpriced_by_market"] = {
        "n_improved": int(improved.sum()), "n_improved_and_underpriced": int((improved & market_underpriced).sum()),
        "share": float((improved & market_underpriced).sum() / max(improved.sum(), 1)),
        "reading": "残差モデルがOrdered PLより実現ペアに高い確率を割り当てた組のうち、市場もそのペアを"
                  "過小評価していた（＝市場にもまだ無い情報を残差モデルが持っている）割合。1に近いほど、"
                  "残差モデルの改善が市場に対しても追加情報であることを支持する。",
    }
    return out


# ---------------------------------------------------------------------------------------------------------
# 要件9: 予測最終オッズ（時系列オッズが取得できてから使う。候補特徴量・評価指標を先に用意しておく）
# ---------------------------------------------------------------------------------------------------------

FINAL_ODDS_CANDIDATE_FEATURES: tuple[str, ...] = (
    "current_exacta_log_odds", "exacta_market_rank", "exacta_momentum_30_to_20", "exacta_momentum_20_to_10",
    "exacta_momentum_10_to_5", "exacta_momentum_30_to_5",  # 馬単自身の時系列モメンタム（要件9）
    "win_momentum_a", "win_momentum_b",                    # A/Bの単勝モメンタム（既存odds_momentum.pyの定義を流用）
    "win_ai_market_edge_a", "win_ai_market_edge_b",         # A/Bの単勝AI-market edge
    "direction_residual",                                  # umatan_driverのdirection残差予測
)


def final_odds_log_mae(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(predicted) & np.isfinite(actual) & (actual > 0) & (predicted > 0)
    log_err = np.abs(np.log(predicted[mask]) - np.log(actual[mask]))
    abs_err = np.abs(predicted[mask] - actual[mask])
    return {"n": int(mask.sum()), "log_mae": float(log_err.mean()) if mask.any() else float("nan"),
           "mae": float(abs_err.mean()) if mask.any() else float("nan"),
           "median_ae": float(np.median(abs_err)) if mask.any() else float("nan")}


def final_odds_metrics(frame: pd.DataFrame, *, predicted_col: str, actual_col: str, is_winner_col: str) -> dict[str, object]:
    """要件9: log MAE・MAE・median AE・勝ち組合せ限定・オッズ帯別。時系列オッズが実際に取得できてから使う。"""
    predicted, actual = frame[predicted_col].to_numpy(), frame[actual_col].to_numpy()
    overall = final_odds_log_mae(predicted, actual)
    winners = frame[frame[is_winner_col] == 1]
    winner_block = final_odds_log_mae(winners[predicted_col].to_numpy(), winners[actual_col].to_numpy())
    mask = np.isfinite(actual) & (actual > 0)
    bands = pd.cut(actual[mask], [0, 10, 30, 100, 300, 1000, 1000000], labels=["~10", "10-30", "30-100", "100-300", "300-1000", "1000+"])
    band_table = (pd.DataFrame({"band": bands, "log_err": np.abs(np.log(np.clip(predicted[mask], 1e-9, None)) - np.log(actual[mask]))})
                 .groupby("band", observed=True).agg(n=("log_err", "size"), mean_log_mae=("log_err", "mean")))
    return {"overall": overall, "winner_combination_only": winner_block, "odds_band": {str(k): v for k, v in band_table.to_dict("index").items()}}


# ---------------------------------------------------------------------------------------------------------
# 要件10: EV定義（EV_current / EV_projected を明確に分ける。購入閾値は決めない）
# ---------------------------------------------------------------------------------------------------------


def ev_current(probability: np.ndarray, current_odds: np.ndarray) -> np.ndarray:
    return probability * current_odds


def ev_projected(probability: np.ndarray, predicted_final_odds: np.ndarray) -> np.ndarray:
    return probability * predicted_final_odds


# ---------------------------------------------------------------------------------------------------------
# 要件11: ROI評価（払戻取得後だけ使う。参考評価のみ。モデル選択には使わない）
# ---------------------------------------------------------------------------------------------------------


def _max_losing_streak(hits: np.ndarray) -> int:
    longest = current = 0
    for h in hits:
        current = 0 if h else current + 1
        longest = max(longest, current)
    return longest


def roi_summary(stake_per_bet: np.ndarray, hit: np.ndarray, payout_yen: np.ndarray, *, year: np.ndarray | None = None,
               exclude_top_n: tuple[int, ...] = (1, 5, 10)) -> dict[str, object]:
    """要件11: bets/hits/ROI/race-level bootstrap 95%CI/最大払戻1件・top5・top10除外/最大連敗/年別。
    購入ルールの根拠にはしない（参考評価のみ。モデル選択にROIだけを使わない）。"""
    returns = np.where(hit, payout_yen, 0.0) - stake_per_bet

    def block(mask: np.ndarray) -> dict[str, object]:
        r = returns[mask]
        s = stake_per_bet[mask]
        if len(r) == 0 or s.sum() == 0:
            return {"bets": 0}
        return {"bets": int(mask.sum()), "hits": int(hit[mask].sum()), "roi": float(r.sum() / s.sum()),
               "race_level_bootstrap_ci": bootstrap_ci(r / np.where(s == 0, 1, s)), "max_losing_streak": _max_losing_streak(hit[mask])}

    all_mask = np.ones(len(returns), dtype=bool)
    out: dict[str, object] = {"all": block(all_mask)}
    order = np.argsort(-payout_yen)  # 払戻の大きい順
    for n in exclude_top_n:
        excluded = np.ones(len(returns), dtype=bool)
        excluded[order[:n]] = False
        out[f"exclude_top_{n}_payout"] = block(excluded)
    if year is not None:
        out["by_year"] = {str(y): block(year == y) for y in sorted(pd.unique(year))}
    out["note"] = "参考評価のみ。ROIだけでモデル選択しない。probability qualityを優先する。"
    return out
