"""勝率の確率補正（1パラメータの power scaling）と、補正器を学習するための時系列 out-of-fold 予測。

補正式: p_i = q_i^α / Σ_j q_j^α （j は同じレースの対象馬。レース内の合計は常に1。α=1 は補正なしの正規化 q_i/Σq_j）
- α>1 は確率の高い馬へ寄せ、低い馬（大穴）の確率を下げる。α は1つだけで、レース内の順位は変えない。
- α は、2018〜2023年の時系列 out-of-fold 予測だけで、勝ち馬の補正後確率の対数尤度が最大になるように選ぶ
  （レース単位の多項ロジット尤度。isotonic など自由度の高い補正は使わない）。
- out-of-fold: 予測する年より前の年だけで学習したモデルの予測。補正器は、どのモデルについても
  「そのモデル自身の学習に使った行」への予測を使わない。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from keiba_ai.errors import InsufficientDataError

CALIBRATION_FORMULA = "p_i = q_i^α / Σ_j q_j^α（j は同じレースの対象馬。レース内合計1。α=1 は補正なし）"
CALIBRATION_OBJECTIVE = "時系列 out-of-fold 予測で、各レースの勝ち馬の補正後確率 p の対数尤度の合計を最大化（α の探索範囲 0.2〜5）"
ALPHA_BOUNDS = (0.2, 5.0)
Q_FLOOR = 1e-15


def power_normalize(race_ids: pd.Series | np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    """レース内で p_i = q_i^α / Σ q_j^α（対数空間で計算し、桁あふれを避ける）。"""
    codes = pd.factorize(np.asarray(race_ids))[0]
    scaled = alpha * np.log(np.clip(np.asarray(q, dtype=float), Q_FLOOR, 1.0))
    top = pd.Series(scaled).groupby(codes).transform("max").to_numpy()
    total = pd.Series(np.exp(scaled - top)).groupby(codes).transform("sum").to_numpy()
    return np.exp(scaled - top - np.log(total))


def race_negative_log_likelihood(race_ids: pd.Series | np.ndarray, q: np.ndarray, target: np.ndarray, alpha: float) -> float:
    """1レースあたりの勝ち馬の負の対数尤度（各レースの勝ち馬は1頭）。"""
    p = power_normalize(race_ids, q, alpha)
    winners = np.asarray(target) == 1
    return float(-np.log(np.clip(p[winners], Q_FLOOR, 1.0)).mean())


@dataclass
class PowerCalibration:
    alpha: float
    nll_per_race_uncalibrated: float  # α=1
    nll_per_race_calibrated: float
    rows: int
    races: int
    folds: list[dict[str, object]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "formula": CALIBRATION_FORMULA,
            "objective": CALIBRATION_OBJECTIVE,
            "alpha": self.alpha,
            "oof_rows": self.rows,
            "oof_races": self.races,
            "oof_nll_per_race_alpha_1": self.nll_per_race_uncalibrated,
            "oof_nll_per_race_selected_alpha": self.nll_per_race_calibrated,
            "folds": self.folds,
        }


def fit_power_calibration(oof: pd.DataFrame) -> PowerCalibration:
    race_ids, q, target = oof["race_id"].to_numpy(), oof["q"].to_numpy(), oof["target"].to_numpy()
    result = minimize_scalar(
        lambda a: race_negative_log_likelihood(race_ids, q, target, a), bounds=ALPHA_BOUNDS, method="bounded",
        options={"xatol": 1e-4},
    )
    alpha = round(float(result.x), 4)
    return PowerCalibration(
        alpha=alpha,
        nll_per_race_uncalibrated=race_negative_log_likelihood(race_ids, q, target, 1.0),
        nll_per_race_calibrated=race_negative_log_likelihood(race_ids, q, target, alpha),
        rows=int(len(oof)),
        races=int(oof["race_id"].nunique()),
    )


def temporal_out_of_fold(
    train: pd.DataFrame, *, fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray], first_year: int, last_year: int
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """年ごとの拡大窓: 予測年 Y について、first_year〜Y-1 年だけで学習したモデルで Y 年を予測する。

    first_year は予測しない（学習に使える前年が無い）。fit_predict(学習行, 予測行) は予測行の q を返す。
    戻り値は (out-of-fold 予測の表, fold の記録)。
    """
    year = train["race_date"].str.slice(0, 4).astype(int)
    parts: list[pd.DataFrame] = []
    folds: list[dict[str, object]] = []
    for predict_year in range(first_year + 1, last_year + 1):
        fit_rows = train[(year >= first_year) & (year < predict_year)]
        predict_rows = train[year == predict_year]
        if predict_rows.empty or fit_rows["target"].nunique() < 2:
            raise InsufficientDataError(f"時系列 out-of-fold の {predict_year}年 を作れません（学習データ不足）。")
        if fit_rows["race_date"].max() >= predict_rows["race_date"].min():
            raise InsufficientDataError("時系列 out-of-fold の学習期間と予測期間が重なっています。")
        parts.append(predict_rows.assign(q=fit_predict(fit_rows, predict_rows), fold_predict_year=predict_year))
        folds.append({
            "fit_years": f"{first_year}〜{predict_year - 1}",
            "predict_year": predict_year,
            "fit_rows": int(len(fit_rows)),
            "predict_rows": int(len(predict_rows)),
            "fit_max_race_date": str(fit_rows["race_date"].max()),
            "predict_min_race_date": str(predict_rows["race_date"].min()),
        })
    return pd.concat(parts, ignore_index=True), folds
