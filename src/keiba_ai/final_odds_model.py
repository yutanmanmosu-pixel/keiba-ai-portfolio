"""最終単勝オッズの予測モデル（発走10分前時点）: 30/20/10分前のオッズ推移 → 最終オッズ。

- 入力は各時点のオッズ・変化・対数・時点のオッズ順位・レース内支持率（1/オッズの正規化）と、その変化、出走頭数だけ。
  すべて発走10分前までに発表されたオッズから作る（確定オッズ・払戻・着順は入力に入れない。ALLOWED_INPUTS で検査）。
- 正解ラベル（final_odds）は jv_final_win_odds の確定単勝オッズ。学習・評価のラベルとしてだけ使う。
- 目的変数は raw（オッズそのもの）と log（log 最終オッズ）を比べ、検証期間（2024年）の log-MAE が小さい方を採用する
  （同程度なら log）。予測は log のときは exp で倍率に戻す。
- 分割: 学習 2021〜2023年 / 検証（目的変数と木の本数の選択）2024年 / 参考評価 2025年・2026年。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SLOT_COLUMNS = ("odds_30", "odds_20", "odds_10")
ALLOWED_INPUTS: tuple[str, ...] = (
    "odds_30min", "odds_20min", "odds_10min",
    "odds_change_30_to_20_abs", "odds_change_20_to_10_abs", "odds_change_30_to_10_abs",
    "odds_change_30_to_20_ratio", "odds_change_20_to_10_ratio", "odds_change_30_to_10_ratio",
    "log_odds_30min", "log_odds_20min", "log_odds_10min", "log_ratio_30_to_20", "log_ratio_20_to_10", "log_ratio_30_to_10",
    "rank_30min", "rank_20min", "rank_10min",
    "market_share_30min", "market_share_20min", "market_share_10min",
    "market_share_change_30_to_20", "market_share_change_20_to_10", "market_share_change_30_to_10",
    "field_size_at_10min",
)
FORBIDDEN_WORDS = ("final", "payout", "finish", "target", "popularity")
ODDS_BANDS: tuple[tuple[float, float, str], ...] = (
    (0, 3, "3倍未満"), (3, 5, "3〜5倍"), (5, 10, "5〜10倍"), (10, 20, "10〜20倍"), (20, 50, "20〜50倍"), (50, np.inf, "50倍以上"))
PARAMS = {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 200, "reg_lambda": 10.0, "subsample": 0.8,
          "subsample_freq": 1, "colsample_bytree": 0.9, "random_state": 20260920, "deterministic": True, "force_row_wise": True,
          "verbose": -1}
MAX_TREES = 3000


def market_features(frame: pd.DataFrame) -> pd.DataFrame:
    """frame: race_id, odds_30, odds_20, odds_10（各時点の単勝オッズ。欠損は NaN）→ 10分前までの市場特徴量。"""
    out = pd.DataFrame(index=frame.index)
    race = frame["race_id"]
    for slot in ("30", "20", "10"):
        odds = frame[f"odds_{slot}"].astype(float)
        out[f"odds_{slot}min"] = odds
        out[f"log_odds_{slot}min"] = np.log(odds)
        out[f"rank_{slot}min"] = odds.groupby(race).rank(method="min")
        inverse = 1.0 / odds
        out[f"market_share_{slot}min"] = inverse / inverse.groupby(race).transform("sum")
    for a, b in (("30", "20"), ("20", "10"), ("30", "10")):
        out[f"odds_change_{a}_to_{b}_abs"] = out[f"odds_{b}min"] - out[f"odds_{a}min"]
        out[f"odds_change_{a}_to_{b}_ratio"] = out[f"odds_{b}min"] / out[f"odds_{a}min"]
        out[f"log_ratio_{a}_to_{b}"] = out[f"log_odds_{b}min"] - out[f"log_odds_{a}min"]
        out[f"market_share_change_{a}_to_{b}"] = out[f"market_share_{b}min"] - out[f"market_share_{a}min"]
    out["field_size_at_10min"] = frame["odds_10"].notna().groupby(race).transform("sum").astype(float)
    return out.loc[:, list(ALLOWED_INPUTS)]


def assert_inputs(columns: list[str]) -> None:
    for column in columns:
        if column not in ALLOWED_INPUTS or any(word in column for word in FORBIDDEN_WORDS):
            raise ValueError(f"最終オッズモデルに使えない入力です: {column}")


def odds_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    ratio = predicted / actual
    return {
        "rows": int(len(actual)), "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
        "log_mae": float(np.mean(np.abs(np.log(predicted) - np.log(actual)))),
        "median_absolute_error": float(np.median(np.abs(error))),
        "mean_error_rate": float(np.mean(np.abs(error) / actual)),
        "mean_signed_error_rate": float(np.mean(error / actual)),
        "ratio_quantiles": {q: float(np.quantile(ratio, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
    }


def band_metrics(actual: np.ndarray, predicted: np.ndarray, reference: np.ndarray | None = None) -> list[dict[str, object]]:
    """実際の最終オッズの帯ごと。reference（10分前オッズ）があれば「10分前オッズをそのまま使った場合」の MAE も並べる。"""
    rows = []
    for lo, hi, label in ODDS_BANDS:
        mask = (actual >= lo) & (actual < hi)
        if not mask.any():
            continue
        a, p = actual[mask], predicted[mask]
        row = {"band": label, "rows": int(mask.sum()), "mean_predicted": float(p.mean()), "mean_actual": float(a.mean()),
               "mae": float(np.mean(np.abs(p - a))), "mean_error_rate": float(np.mean(np.abs(p - a) / a)),
               "mean_signed_error_rate": float(np.mean((p - a) / a))}
        if reference is not None:
            r = reference[mask]
            row["mae_if_10min_odds_used"] = float(np.mean(np.abs(r - a)))
            row["mean_error_rate_if_10min_odds_used"] = float(np.mean(np.abs(r - a) / a))
        rows.append(row)
    return rows


@dataclass
class FinalOddsModel:
    """target: raw（オッズ）/ log（log 最終オッズ）/ log_ratio（log(最終 ÷ 10分前)）/ ratio（最終 ÷ 10分前）。

    log_ratio・ratio は「10分前から最終までの変化」だけを予測し、10分前オッズに掛けて最終オッズに戻す。
    quantile が None なら点予測（二乗誤差）、数値なら分位点（例 0.25 = 保守的な下側）。
    """

    target: str
    model: object
    trees: int
    features: tuple[str, ...]
    quantile: float | None = None

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = market_features(frame).loc[:, list(self.features)]
        raw = self.model.predict(x, num_iteration=self.trees)  # type: ignore[attr-defined]
        base = frame["odds_10"].to_numpy(dtype=float) if self.target in ("log_ratio", "ratio") else None
        if self.target == "log":
            predicted = np.exp(raw)
        elif self.target == "log_ratio":
            predicted = base * np.exp(raw)  # type: ignore[operator]
        elif self.target == "ratio":
            predicted = base * raw  # type: ignore[operator]
        else:
            predicted = raw
        return np.clip(predicted, 1.0, 9999.9)  # 単勝オッズは1.0倍以上


def target_values(frame: pd.DataFrame, target: str) -> np.ndarray:
    final = frame["final_odds"].to_numpy(dtype=float)
    odds10 = frame["odds_10"].to_numpy(dtype=float)
    return {"raw": final, "log": np.log(final), "log_ratio": np.log(final / odds10), "ratio": final / odds10}[target]


def fit_final_odds_v5(train: pd.DataFrame, valid: pd.DataFrame, target: str, quantile: float | None = None) -> tuple[FinalOddsModel, float]:
    """v5: 目的変数（log / log_ratio / ratio）と分位点を選べる版。点予測は2024年の log-MAE、分位点は pinball 損失で木の本数を選ぶ。"""
    import lightgbm as lgb
    from lightgbm import LGBMRegressor

    features = list(ALLOWED_INPUTS)
    assert_inputs(features)
    objective = {"objective": "quantile", "alpha": quantile} if quantile is not None else {"objective": "regression"}
    model = LGBMRegressor(n_estimators=MAX_TREES, **objective, **PARAMS)
    y_train, y_valid = target_values(train, target), target_values(valid, target)
    model.fit(market_features(train)[features], y_train, eval_X=(market_features(valid)[features],), eval_y=(y_valid,),
              eval_metric="quantile" if quantile is not None else "l1", callbacks=[lgb.early_stopping(200, verbose=False)])
    trained = int(model.booster_.current_iteration())
    actual = valid["final_odds"].to_numpy(dtype=float)
    best = (np.inf, trained)
    x_valid = market_features(valid)[features]
    for k in sorted({*range(50, trained + 1, 50), trained}):
        if quantile is None:
            loss = odds_metrics(actual, FinalOddsModel(target, model, k, tuple(features)).predict(valid))["log_mae"]
        else:
            residual = y_valid - model.predict(x_valid, num_iteration=k)
            loss = float(np.mean(np.maximum(quantile * residual, (quantile - 1) * residual)))
        if loss < best[0] - 1e-12:
            best = (loss, k)
    return FinalOddsModel(target, model, best[1], tuple(features), quantile), best[0]


def fit_final_odds(train: pd.DataFrame, valid: pd.DataFrame, target: str) -> tuple[FinalOddsModel, float]:
    """1つの目的変数で学習し、検証（2024年）の log-MAE が最小の木の本数を選ぶ。返り値: (モデル, 検証 log-MAE)。"""
    import lightgbm as lgb
    from lightgbm import LGBMRegressor

    features = list(ALLOWED_INPUTS)
    assert_inputs(features)
    y_train = train["final_odds"].to_numpy(dtype=float)
    y_valid = valid["final_odds"].to_numpy(dtype=float)
    transform = np.log if target == "log" else (lambda v: v)
    model = LGBMRegressor(objective="regression", n_estimators=MAX_TREES, **PARAMS)
    model.fit(market_features(train)[features], transform(y_train), eval_X=(market_features(valid)[features],),
              eval_y=(transform(y_valid),), eval_metric="l1", callbacks=[lgb.early_stopping(200, verbose=False)])
    trained = int(model.booster_.current_iteration())
    best = (np.inf, trained)
    x_valid = market_features(valid)[features]
    for k in sorted({*range(50, trained + 1, 50), trained}):
        wrapped = FinalOddsModel(target, model, k, tuple(features))
        loss = odds_metrics(y_valid, wrapped.predict(valid))["log_mae"]
        if loss < best[0] - 1e-12:
            best = (loss, k)
    _ = x_valid
    return FinalOddsModel(target, model, best[1], tuple(features)), best[0]


def choose_target(train: pd.DataFrame, valid: pd.DataFrame) -> dict[str, object]:
    """raw と log を学習し、2024年の log-MAE で選ぶ（差が 0.001 以下なら log）。"""
    results = {}
    models = {}
    for target in ("raw", "log"):
        model, loss = fit_final_odds(train, valid, target)
        models[target] = model
        y = valid["final_odds"].to_numpy(dtype=float)
        results[target] = {"valid_log_mae": loss, "trees": model.trees, "valid": odds_metrics(y, model.predict(valid))}
    chosen = "log" if results["log"]["valid_log_mae"] <= results["raw"]["valid_log_mae"] + 1e-3 else "raw"
    return {"chosen": chosen, "results": results, "model": models[chosen],
            "rule": "2024年（検証）の log-MAE が小さい方。差が0.001以下なら log（大穴の歪みに強い）を採用。"}


def save_final_odds_model(model: FinalOddsModel, directory: Path, metadata: dict[str, object]) -> Path:
    import hashlib

    import joblib

    directory.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, directory / "model.joblib")
    sha = hashlib.sha256((directory / "model.joblib").read_bytes()).hexdigest()
    (directory / "metadata.json").write_text(json.dumps({**metadata, "target": model.target, "trees": model.trees,
                                                         "features": list(model.features), "model_sha256": sha},
                                                        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return directory
