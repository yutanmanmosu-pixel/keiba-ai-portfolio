"""予測勝率の後段校正（post-hoc calibration）。**モデルの学習とは別に、確率の目盛りだけを直す。**

なぜ必要か:
- 順位（AUC）や LogLoss が良くなっても、確率そのものがずれていると期待値（確率 × オッズ）が狂う。
- v8（v7 ＋ 血統 ＋ 調教）は LogLoss・Brier・AUC で v7 を上回るが、calibration error はわずかに悪化した。

競馬ならではの約束:
- **同じレースの勝率の合計は必ず 1 にする。** 馬ごとに独立に補正して終わりにしない。
  どの方式も「馬ごとの変換 → レース内で正規化」の2段で、正規化まで含めて1つの方式として扱う。
- 正規化には2つの形があり、両方を候補にする:
  - `softmax`   : p_i = exp(z_i / T) ÷ Σ exp(z_j / T)   （多クラスの温度スケーリングと同じ形）
  - `share`     : p_i = f(q_i) ÷ Σ f(q_j)              （本番の `normalize` と同じ「合計で割る」形）
- 当てはめは**レース単位の負の対数尤度**（= Race LogLoss）を最小にする。実際に見る指標を直接下げる。

未来情報の防止:
- 校正パラメータも「検証年より前のデータ」だけで決める。検証年の結果は当てはめに使わない。
- 当てはめに使う予測は、その年を学習に含まないモデルの出力（out-of-sample）にする。
  `v8_calibration_runner` が入れ子の walk-forward でこれを組む。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

EPS = 1e-12
PROBABILITY_FLOOR = 1e-9


def _logit(q: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(q, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -50.0, 50.0)))


def _race_sums(race_id: np.ndarray, values: np.ndarray) -> np.ndarray:
    """レースごとの合計を、各行に配った配列。"""
    series = pd.Series(values, dtype=float)
    return series.groupby(pd.Series(race_id).to_numpy()).transform("sum").to_numpy()


def normalize_within_race(race_id: np.ndarray, values: np.ndarray) -> np.ndarray:
    """レース内で合計が1になるようにそろえる（本番の normalize と同じ「合計で割る」形）。"""
    positive = np.clip(np.asarray(values, dtype=float), PROBABILITY_FLOOR, None)
    return np.clip(positive / np.maximum(_race_sums(race_id, positive), EPS), PROBABILITY_FLOOR, 1.0)


def softmax_within_race(race_id: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """レース内の softmax（スコアの定数ずれには影響されない）。"""
    frame = pd.DataFrame({"race": pd.Series(race_id).to_numpy(), "z": np.asarray(scores, dtype=float)})
    top = frame.groupby("race")["z"].transform("max")
    weight = np.exp(np.clip(frame["z"].to_numpy() - top.to_numpy(), -50.0, 50.0))
    return np.clip(weight / np.maximum(_race_sums(frame["race"].to_numpy(), weight), EPS), PROBABILITY_FLOOR, 1.0)


def race_nll(race_id: np.ndarray, target: np.ndarray, p: np.ndarray) -> float:
    """レース単位の負の対数尤度（1着馬の確率の対数の平均にマイナスを付けたもの）= Race LogLoss。"""
    winners = np.asarray(target, dtype=float) == 1
    if not winners.any():
        return float("nan")
    return float(-np.mean(np.log(np.clip(np.asarray(p, dtype=float)[winners], 1e-15, 1.0))))


# ---- 校正方式 --------------------------------------------------------------------------------------------


@dataclass
class Calibrator:
    """馬ごとの変換 ＋ レース内正規化。`apply` の戻り値はレース内の合計が1になる勝率。"""

    name: str
    label: str
    kind: str                      # "softmax"（スコアを softmax）か "share"（確率を合計で割る）
    params: dict[str, float] = field(default_factory=dict)
    transform: Callable[[np.ndarray], np.ndarray] | None = None  # 学習後に入る

    def apply(self, race_id: np.ndarray, q: np.ndarray) -> np.ndarray:
        if self.transform is None:
            raise ValueError(f"{self.name}: まだ当てはめていません")
        values = self.transform(np.asarray(q, dtype=float))
        if self.kind == "softmax":
            return softmax_within_race(race_id, values)
        return normalize_within_race(race_id, values)

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "label": self.label, "kind": self.kind,
                "params": {k: float(v) for k, v in self.params.items()}}


def _fit_scalar(objective: Callable[[float], float], grid: np.ndarray) -> float:
    """1変数の粗い探索 ＋ 近傍の細かい探索（scipy に頼らず、結果を再現しやすくする）。"""
    values = np.array([objective(float(x)) for x in grid], dtype=float)
    best = int(np.nanargmin(values))
    lo = grid[max(0, best - 1)]
    hi = grid[min(len(grid) - 1, best + 1)]
    fine = np.linspace(lo, hi, 41)
    fine_values = np.array([objective(float(x)) for x in fine], dtype=float)
    return float(fine[int(np.nanargmin(fine_values))])


def fit_none() -> Calibrator:
    return Calibrator("none", "無調整（合計で割るだけ）", "share", {}, lambda q: np.asarray(q, dtype=float))


def fit_temperature_softmax(race_id: np.ndarray, target: np.ndarray, q: np.ndarray) -> Calibrator:
    """レース単位の温度スケーリング（softmax 形）。順位は変えず、確率の散らばりだけを調整する。"""
    z = _logit(q)

    def objective(temperature: float) -> float:
        if temperature <= 0:
            return float("inf")
        return race_nll(race_id, target, softmax_within_race(race_id, z / temperature))

    temperature = _fit_scalar(objective, np.linspace(0.3, 3.0, 55))
    return Calibrator("temperature_softmax", "温度スケーリング（レース内 softmax）", "softmax",
                      {"temperature": temperature}, lambda x, t=temperature: _logit(x) / t)


def fit_temperature_share(race_id: np.ndarray, target: np.ndarray, q: np.ndarray) -> Calibrator:
    """温度スケーリング（本番と同じ「合計で割る」形）。"""
    z = _logit(q)

    def objective(temperature: float) -> float:
        if temperature <= 0:
            return float("inf")
        return race_nll(race_id, target, normalize_within_race(race_id, _sigmoid(z / temperature)))

    temperature = _fit_scalar(objective, np.linspace(0.3, 3.0, 55))
    return Calibrator("temperature_share", "温度スケーリング（合計で割る）", "share",
                      {"temperature": temperature}, lambda x, t=temperature: _sigmoid(_logit(x) / t))


def fit_platt(race_id: np.ndarray, target: np.ndarray, q: np.ndarray) -> Calibrator:
    """Platt（ロジスティック）校正。σ(a·logit(q) + b) にしてから合計で割る。

    a・b は「馬ごとの当たり外れ」の対数尤度で当てはめる（Platt の本来の形）。
    合計で割る形では b が消えないので、温度スケーリングとは別の方式になる。
    """
    from sklearn.linear_model import LogisticRegression

    z = _logit(q).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(z, np.asarray(target, dtype=int))
    a = float(model.coef_[0][0])
    b = float(model.intercept_[0])
    return Calibrator("platt", "Platt（ロジスティック）", "share", {"a": a, "b": b},
                      lambda x, a=a, b=b: _sigmoid(a * _logit(x) + b))


def fit_isotonic(race_id: np.ndarray, target: np.ndarray, q: np.ndarray) -> Calibrator:
    """単調回帰（isotonic）。単調なので順位は保つが、同じ値に潰れることがある。"""
    from sklearn.isotonic import IsotonicRegression

    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(np.asarray(q, dtype=float), np.asarray(target, dtype=float))
    calibrator = Calibrator("isotonic", "単調回帰（isotonic）", "share", {"knots": float(len(model.X_thresholds_))},
                            lambda x, m=model: np.clip(m.predict(np.asarray(x, dtype=float)), PROBABILITY_FLOOR, 1.0))
    return calibrator


def fit_beta(race_id: np.ndarray, target: np.ndarray, q: np.ndarray) -> Calibrator:
    """beta 校正（Kull ら）。σ(a·ln q − b·ln(1−q) + c) にしてから合計で割る。"""
    from sklearn.linear_model import LogisticRegression

    clipped = np.clip(np.asarray(q, dtype=float), 1e-9, 1 - 1e-9)
    design = np.column_stack([np.log(clipped), -np.log(1.0 - clipped)])
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(design, np.asarray(target, dtype=int))
    a, b = (float(v) for v in model.coef_[0])
    c = float(model.intercept_[0])

    def transform(x: np.ndarray, a: float = a, b: float = b, c: float = c) -> np.ndarray:
        v = np.clip(np.asarray(x, dtype=float), 1e-9, 1 - 1e-9)
        return _sigmoid(a * np.log(v) - b * np.log(1.0 - v) + c)

    return Calibrator("beta", "beta 校正", "share", {"a": a, "b": b, "c": c}, transform)


def fit_power(race_id: np.ndarray, target: np.ndarray, q: np.ndarray) -> Calibrator:
    """べき乗正規化 p_i = q_i^α ÷ Σ q_j^α。**いまの本番（v5〜v7）が使っている方式**なので比較に入れる。

    対数空間で見ると「log q に対する温度スケーリング」で、順位は変えない。
    """
    log_q = np.log(np.clip(np.asarray(q, dtype=float), 1e-12, 1.0))

    def objective(alpha: float) -> float:
        if alpha <= 0:
            return float("inf")
        return race_nll(race_id, target, softmax_within_race(race_id, alpha * log_q))

    alpha = _fit_scalar(objective, np.linspace(0.2, 3.0, 57))
    return Calibrator("power", "べき乗正規化（本番と同じ形）", "softmax", {"alpha": alpha},
                      lambda x, a=alpha: a * np.log(np.clip(np.asarray(x, dtype=float), 1e-12, 1.0)))


METHODS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], Calibrator]] = {
    "power": fit_power,
    "temperature_softmax": fit_temperature_softmax,
    "temperature_share": fit_temperature_share,
    "platt": fit_platt,
    "isotonic": fit_isotonic,
    "beta": fit_beta,
}
METHOD_ORDER: tuple[str, ...] = ("none", "power", "temperature_softmax", "temperature_share",
                                 "platt", "isotonic", "beta")


def fit_all(race_id: np.ndarray, target: np.ndarray, q: np.ndarray) -> dict[str, Calibrator]:
    """使える方式をすべて当てはめる。失敗した方式は結果に入れない（比較から外れるだけ）。"""
    calibrators: dict[str, Calibrator] = {"none": fit_none()}
    for name, fit in METHODS.items():
        try:
            calibrators[name] = fit(race_id, target, q)
        except Exception as error:  # noqa: BLE001  その方式だけ使えないときは比較から外す
            print(f"  校正 {name} は当てはめられませんでした: {type(error).__name__}: {error}", flush=True)
    return calibrators


# ---- 確率帯ごとの点検 ------------------------------------------------------------------------------------

# 依頼どおりの確率帯（0〜2% / 2〜5% / 5〜10% / 10〜20% / 20〜30% / 30%以上）
PROBABILITY_BANDS: tuple[tuple[float, float, str], ...] = (
    (0.00, 0.02, "0〜2%"), (0.02, 0.05, "2〜5%"), (0.05, 0.10, "5〜10%"),
    (0.10, 0.20, "10〜20%"), (0.20, 0.30, "20〜30%"), (0.30, 1.01, "30%以上"),
)


def band_table(target: np.ndarray, p: np.ndarray) -> list[dict[str, object]]:
    """確率帯ごとの 件数・平均予測勝率・実勝率・差（＝信頼性曲線の表）。"""
    y = np.asarray(target, dtype=float)
    probability = np.asarray(p, dtype=float)
    rows: list[dict[str, object]] = []
    for low, high, label in PROBABILITY_BANDS:
        mask = (probability >= low) & (probability < high)
        count = int(mask.sum())
        mean_predicted = float(probability[mask].mean()) if count else None
        actual = float(y[mask].mean()) if count else None
        rows.append({
            "band": label, "count": count, "mean_predicted": mean_predicted, "actual_win_rate": actual,
            "difference": (None if mean_predicted is None or actual is None else float(mean_predicted - actual)),
        })
    return rows


def expected_calibration_error(target: np.ndarray, p: np.ndarray) -> float:
    """確率帯ごとの |予測 − 実績| を件数で重み付けした平均（既存の calibration_error と同じ考え方）。"""
    rows = band_table(target, p)
    total = sum(int(r["count"]) for r in rows)  # type: ignore[arg-type]
    if not total:
        return float("nan")
    gaps = [abs(float(r["difference"])) * int(r["count"]) for r in rows if r["difference"] is not None]  # type: ignore[arg-type]
    return float(sum(gaps) / total)
