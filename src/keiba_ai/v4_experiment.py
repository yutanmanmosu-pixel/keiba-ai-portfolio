"""v4 候補の総合評価: 特徴量アブレーション・市場補正型の勝率モデル・最終オッズ予測・EV1位＋見送り閾値の比較。

期間（2025年は選択に使わない。2026年は新しい完全な未使用期間）:
- 基本モデル（馬の能力。オッズを使わない）: アブレーションは 2018〜2023年で学習・2024年で検証。
  運用・評価用の基本の勝率は時系列 out-of-fold（各年を前年までで学習）: 2021〜2024年 = その年より前で学習、
  2025・2026年 = 2024年まで学習（2018〜2024年）。
- 時点オッズを使うモデル（勝率・最終オッズ）: 学習 2021〜2023年 / 検証（方式・木の本数・α の選択）2024年 /
  参考評価 2025年・2026年（2026-01-01〜確定成績のある最終日）。
- EV 閾値の年別安定性（採否の判断）は、2022・2023・2024年のウォークフォワード（各年を前年までで学習したモデル）だけで行う。
バックテストは10分前の EV で買う馬を決め、払戻は HR の実払戻金。EV_actual_final（実際の最終オッズ）は答え合わせ専用。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from keiba_ai.feature_sets import KEY_COLUMNS, FeatureSet, get_feature_set
from keiba_ai.final_odds_model import FinalOddsModel, band_metrics, choose_target, fit_final_odds, market_features, odds_metrics
from keiba_ai.metrics import calibration_table, probability_metrics
from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_features_v4 import FEATURE_SPECS_V4, NEW_GROUPS
from keiba_ai.production_model_lgbm import fit_lgbm  # noqa: F401（v4_runner から ex.fit_lgbm として使う）
from keiba_ai.production_model_v2 import predict_q

YEARS = {"train": ("2021-01-01", "2023-12-31"), "valid": ("2024-01-01", "2024-12-31"), "test2025": ("2025-01-01", "2025-12-31"),
         "test2026": ("2026-01-01", "2026-12-31")}
THRESHOLDS: tuple[float | None, ...] = (None, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30)
SMALL_SAMPLE = 100  # 購入数がこれ未満なら「サンプル不足」
PROB_BANDS = ((0, .01, "0〜1%"), (.01, .02, "1〜2%"), (.02, .05, "2〜5%"), (.05, .10, "5〜10%"), (.10, .15, "10〜15%"),
              (.15, .20, "15〜20%"), (.20, .30, "20〜30%"), (.30, 1.01, "30%以上"))
ODDS_BANDS = ((0, 5, "5倍未満"), (5, 10, "5〜10倍"), (10, 20, "10〜20倍"), (20, 50, "20〜50倍"), (50, 100, "50〜100倍"),
              (100, np.inf, "100倍以上"))
POP_BANDS = ((1, 3, "1〜3番人気"), (4, 6, "4〜6番人気"), (7, 9, "7〜9番人気"), (10, 99, "10番人気以下"))
MARKET_COLUMNS: dict[str, tuple[str, ...]] = {
    "30": ("odds_30min", "log_odds_30min", "rank_30min", "market_share_30min"),
    "20": ("odds_30min", "log_odds_30min", "rank_30min", "market_share_30min", "odds_20min", "log_odds_20min", "rank_20min",
           "market_share_20min", "log_ratio_30_to_20", "market_share_change_30_to_20"),
    "10": ("odds_30min", "log_odds_30min", "rank_30min", "market_share_30min", "odds_20min", "log_odds_20min", "rank_20min",
           "market_share_20min", "odds_10min", "log_odds_10min", "rank_10min", "market_share_10min", "log_ratio_30_to_20",
           "log_ratio_20_to_10", "log_ratio_30_to_10", "market_share_change_30_to_20", "market_share_change_20_to_10",
           "market_share_change_30_to_10"),
}
WIN_PARAMS = {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 500, "reg_lambda": 10.0, "subsample": 0.8,
              "subsample_freq": 1, "colsample_bytree": 0.8, "random_state": 20260920, "deterministic": True, "force_row_wise": True,
              "verbose": -1}


def between(frame: pd.DataFrame, key: str) -> pd.Series:
    lo, hi = YEARS[key]
    return frame["race_date"].between(lo, hi)


def race_log_loss(race: pd.Series, y: np.ndarray, p: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[y == 1], 1e-15, 1))))


def normalize(race: pd.Series, q: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(q, dtype=float), index=race.index)
    return (s / s.groupby(race).transform("sum")).to_numpy()


def prob_report(frame: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    y = frame["target"].to_numpy()
    m = probability_metrics(y, p)
    table = calibration_table(y, p)
    gaps = [abs(r["mean_predicted"] - r["actual_win_rate"]) * r["count"] for r in table if r["count"]]
    return {"races": int(frame["race_id"].nunique()), "rows": int(len(frame)), "race_log_loss": race_log_loss(frame["race_id"], y, p),
            "log_loss": m["log_loss"], "brier_score": m["brier_score"], "roc_auc": m["roc_auc"],
            "calibration_error": float(sum(gaps) / len(y)), "calibration": table}


def subset_feature_set(names: list[str], version: str) -> FeatureSet:
    specs = {s.name: s for s in FEATURE_SPECS_V4}
    full = get_feature_set("jv-features-v4")
    return replace(full, version=version, feature_names=tuple(names),
                   numeric=tuple(n for n in names if specs[n].kind == "numeric"),
                   categorical=tuple(n for n in names if specs[n].kind == "categorical"))


# ---- 1. 基本モデルのアブレーション（2018〜2023年で学習・2024年で検証） ---------------------------------------------


def ablation(frame: pd.DataFrame, params: dict[str, float]) -> dict[str, object]:
    v3 = list(get_feature_set("jv-features-v3").feature_names)
    groups = {g: [s.name for s in FEATURE_SPECS_V4 if s.group == g] for g in NEW_GROUPS}
    fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] <= "2023-12-31")].reset_index(drop=True)
    valid = frame[between(frame, "valid")].reset_index(drop=True)
    variants = {"v3": v3, **{f"v3+{g}": v3 + names for g, names in groups.items()}, "v3+all": v3 + [n for g in groups.values() for n in g]}
    results = {}
    for name, names in variants.items():
        started = time.perf_counter()
        fs = subset_feature_set(names, name)
        q = predict_q(fit_lgbm(fs, params, fit), fs, valid)
        results[name] = {**prob_report(valid, normalize(valid["race_id"], q)), "features": len(names),
                         "seconds": round(time.perf_counter() - started, 1)}
        results[name].pop("calibration")
    base = results["v3"]
    kept = [g for g in groups if results[f"v3+{g}"]["race_log_loss"] < base["race_log_loss"]
            and results[f"v3+{g}"]["brier_score"] <= base["brier_score"] + 1e-6]
    selected = v3 + [n for g in kept for n in groups[g]]
    if kept and set(kept) != set(groups):
        fs = subset_feature_set(selected, "v3+selected")
        q = predict_q(fit_lgbm(fs, params, fit), fs, valid)
        results["v3+selected"] = {**prob_report(valid, normalize(valid["race_id"], q)), "features": len(selected)}
        results["v3+selected"].pop("calibration")
    return {"rule": "2024年で、v3 に1グループ足してレース LogLoss が下がり Brier が悪化しないグループだけ採用（2025年は使わない）",
            "results": results, "kept_groups": kept, "selected_features": selected}


def base_oof(frame: pd.DataFrame, fs: FeatureSet, params: dict[str, float]) -> np.ndarray:
    """各年の基本の勝率（q）: 2021〜2024年はその年より前（2018年〜）で学習、2025年以降は 2018〜2024年で学習したモデル。"""
    q = np.full(len(frame), np.nan)
    for year in (2021, 2022, 2023, 2024, 2025):
        fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame["race_date"] >= f"{year}-01-01" if year == 2025 else frame["race_date"].str.startswith(str(year))
        if not rows.any():
            continue
        q[rows.to_numpy()] = predict_q(fit_lgbm(fs, params, fit), fs, frame[rows])
    return q


# ---- 2. 市場補正型の勝率モデル ---------------------------------------------------------------------------------


@dataclass
class WinModel:
    method: str  # market / stage / direct / residual
    slot: str
    features: tuple[str, ...]
    model: object | None
    trees: int
    alpha: float
    market_alpha: float
    categorical: tuple[str, ...] = ()

    def design(self, frame: pd.DataFrame) -> pd.DataFrame:
        return _encode(frame.loc[:, list(self.features)], self.categorical)

    def offset(self, frame: pd.DataFrame) -> np.ndarray:
        share = frame[f"market_share_{self.slot}min"].to_numpy(dtype=float)
        p = power_normalize(frame["race_id"], share, self.market_alpha)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.method == "market":
            q = frame[f"market_share_{self.slot}min"].to_numpy(dtype=float)
        elif self.method == "residual":
            raw = self.model.predict(self.design(frame), raw_score=True, num_iteration=self.trees)  # type: ignore[attr-defined]
            q = 1 / (1 + np.exp(-(raw + self.offset(frame))))
        else:
            q = self.model.predict_proba(self.design(frame), num_iteration=self.trees)[:, 1]  # type: ignore[attr-defined]
        return power_normalize(frame["race_id"], q, self.alpha)


def _encode(frame: pd.DataFrame, categorical: tuple[str, ...]) -> pd.DataFrame:
    from keiba_ai.production_model_lgbm import _CATEGORIES

    out = frame.copy()
    for name in categorical:
        out[name] = pd.Categorical(out[name].astype(object).where(out[name].isin(_CATEGORIES[name]), None),
                                   categories=list(_CATEGORIES[name]))
    return out


def fit_win_model(method: str, slot: str, train: pd.DataFrame, valid: pd.DataFrame, horse_features: list[str],
                  categorical: tuple[str, ...], trees: int | None = None, base_column: str = "base_logit",
                  seed: int | None = None) -> tuple[WinModel, float]:
    """方式ごとに学習し、2024年のレース LogLoss で木の本数を選ぶ（trees を渡したら固定）。α も2024年で決める。"""
    import lightgbm as lgb
    from lightgbm import LGBMClassifier

    y_train, y_valid = train["target"].to_numpy(), valid["target"].to_numpy()
    share_train = train[f"market_share_{slot}min"].to_numpy(dtype=float)
    market_alpha = fit_power_calibration(pd.DataFrame({"race_id": train["race_id"], "q": share_train, "target": y_train})).alpha
    if method == "market":
        model = WinModel("market", slot, (), None, 0, 1.0, market_alpha)
        model.alpha = market_alpha
        return model, race_log_loss(valid["race_id"], y_valid, model.predict(valid))
    market = list(MARKET_COLUMNS[slot])
    if method == "stage":
        features = [base_column, *market]
    elif method == "direct":
        features = [*horse_features, base_column, *market]
    else:  # residual: 市場の勝率を出発点（offset）にして、馬・騎手・コースの特徴とオッズの動きで上下に補正する
        features = [*horse_features, base_column, *[c for c in market if "ratio" in c or "change" in c or "rank" in c]]
    cats = tuple(c for c in categorical if c in features)
    wm = WinModel(method, slot, tuple(features), None, 0, 1.0, market_alpha, cats)
    x_train, x_valid = wm.design(train), wm.design(valid)
    # seed を渡すと乱数の種だけ変える（同じ設定で複数回学習して、予測のばらつきを測るため）
    win_params = WIN_PARAMS if seed is None else {**WIN_PARAMS, "random_state": int(seed)}
    model = LGBMClassifier(objective="binary", n_estimators=trees or 3000, **win_params)
    fit_kwargs: dict[str, object] = {"categorical_feature": list(cats) or "auto"}
    if method == "residual":
        fit_kwargs["init_score"] = wm.offset(train)
    if trees is None:
        fit_kwargs.update(eval_X=(x_valid,), eval_y=(y_valid,), eval_metric="binary_logloss",
                          callbacks=[lgb.early_stopping(150, verbose=False)])
        if method == "residual":
            fit_kwargs["eval_init_score"] = [wm.offset(valid)]
    model.fit(x_train, y_train, **fit_kwargs)
    wm.model = model
    trained = int(model.booster_.current_iteration())
    if trees is None:
        best = (np.inf, trained)
        for k in sorted({*range(25, trained + 1, 25), trained}):
            wm.trees = k
            loss = race_log_loss(valid["race_id"], y_valid, _raw_prob(wm, valid))
            if loss < best[0] - 1e-12:
                best = (loss, k)
        wm.trees = best[1]
    else:
        wm.trees = trees
    q_valid = _raw_q(wm, valid)
    wm.alpha = fit_power_calibration(pd.DataFrame({"race_id": valid["race_id"], "q": q_valid, "target": y_valid})).alpha
    return wm, race_log_loss(valid["race_id"], y_valid, wm.predict(valid))


def _raw_q(wm: WinModel, frame: pd.DataFrame) -> np.ndarray:
    if wm.method == "residual":
        raw = wm.model.predict(wm.design(frame), raw_score=True, num_iteration=wm.trees)  # type: ignore[attr-defined]
        return 1 / (1 + np.exp(-(raw + wm.offset(frame))))
    return wm.model.predict_proba(wm.design(frame), num_iteration=wm.trees)[:, 1]  # type: ignore[attr-defined]


def _raw_prob(wm: WinModel, frame: pd.DataFrame) -> np.ndarray:
    return normalize(frame["race_id"], _raw_q(wm, frame))


def market_copy_check(frame: pd.DataFrame, p_model: np.ndarray, p_market: np.ndarray) -> dict[str, float]:
    """市場のコピーになっていないか: 市場の勝率との相関、平均絶対差、市場より2倍以上/半分以下に評価した馬の割合。"""
    lm, lk = np.log(np.clip(p_model, 1e-6, 1)), np.log(np.clip(p_market, 1e-6, 1))
    ratio = p_model / np.clip(p_market, 1e-9, 1)
    return {"corr_log_probability": float(np.corrcoef(lm, lk)[0, 1]), "mean_abs_diff_pt": float(np.mean(np.abs(p_model - p_market)) * 100),
            "share_rows_ratio_over_1_5": float(np.mean(ratio > 1.5)), "share_rows_ratio_under_0_67": float(np.mean(ratio < 1 / 1.5))}


# ---- 3. EV とバックテスト ---------------------------------------------------------------------------------------


def _streak(hits: np.ndarray) -> int:
    run = worst = 0
    for hit in hits:
        run = 0 if hit else run + 1
        worst = max(worst, run)
    return worst


def ev_top1(frame: pd.DataFrame, p: np.ndarray, odds_column: str) -> pd.DataFrame:
    """各レースの EV 1位（EV = p × odds_column。同値は勝率が高い方 → 馬番が小さい方）を1頭。"""
    table = frame.assign(p=p, ev=p * frame[odds_column].astype(float))
    table = table[table["ev"].notna()]
    table = table.sort_values(["race_id", "ev", "p", "horse_number"], ascending=[True, False, False, True])
    return table.groupby("race_id", sort=False).head(1)


def strategy_table(frame: pd.DataFrame, p: np.ndarray, odds_column: str) -> list[dict[str, object]]:
    """EV1位＋見送り閾値。1レース最大1頭。閾値なし = 全レースEV1位（baseline）。"""
    top = ev_top1(frame, p, odds_column).sort_values(["post_time", "race_id"])
    races = int(frame["race_id"].nunique())
    rows = []
    baseline_roi = None
    for threshold in THRESHOLDS:
        bets = top if threshold is None else top[top["ev"] >= threshold]
        hits = bets["target"].to_numpy() == 1
        stake = 100 * len(bets)
        payout = float(bets.loc[hits, "win_payout_yen"].fillna(0).sum())
        roi = payout / stake * 100 if stake else None
        if threshold is None:
            baseline_roi = roi
        rows.append({
            "strategy": "全レースEV1位" if threshold is None else f"EV1位 >= {threshold:.2f}",
            "races": races, "bet_races": int(len(bets)), "skipped_races": races - int(len(bets)),
            "bet_rate": len(bets) / races if races else None, "hits": int(hits.sum()),
            "hit_rate": float(hits.mean()) if len(bets) else None, "stake_yen": stake, "payout_yen": payout,
            "profit_yen": payout - stake, "profit_per_race_yen": (payout - stake) / races if races else None,
            "recovery_rate_pct": roi, "vs_baseline_pt": (roi - baseline_roi) if roi is not None and baseline_roi is not None else None,
            "mean_ev": float(bets["ev"].mean()) if len(bets) else None,
            "mean_odds_at_bet": float(bets["odds_10"].mean()) if len(bets) else None,
            "mean_final_odds": float(bets["final_odds"].mean()) if len(bets) else None,
            "max_losing_streak": _streak(hits), "small_sample": len(bets) < SMALL_SAMPLE,
        })
    return rows


def band_report(frame: pd.DataFrame, p: np.ndarray, ev: np.ndarray) -> dict[str, list[dict[str, object]]]:
    y = frame["target"].to_numpy(dtype=float)
    odds = frame["odds_10"].to_numpy(dtype=float)
    pop = frame.groupby("race_id")["odds_10"].rank(method="min").to_numpy()

    def row(mask: np.ndarray, label: str) -> dict[str, object]:
        if not mask.any():
            return {"band": label, "rows": 0}
        stake = 100 * mask.sum()
        payout = float(frame.loc[mask & (y == 1), "win_payout_yen"].fillna(0).sum())
        return {"band": label, "rows": int(mask.sum()), "mean_probability": float(p[mask].mean()), "actual_win_rate": float(y[mask].mean()),
                "calibration_gap": float(p[mask].mean() - y[mask].mean()), "mean_ev": float(np.nanmean(ev[mask])),
                "recovery_rate_pct": payout / stake * 100}

    return {
        "probability": [row((p >= lo) & (p < hi), label) for lo, hi, label in PROB_BANDS],
        "odds_10min": [row((odds >= lo) & (odds < hi), label) for lo, hi, label in ODDS_BANDS],
        "popularity_10min": [row((pop >= lo) & (pop <= hi), label) for lo, hi, label in POP_BANDS],
        "longshots": [row(odds >= 20, "20倍以上"), row(odds >= 50, "50倍以上"), row(odds >= 100, "100倍以上"),
                      row(pop >= 7, "7番人気以下"), row(pop >= 10, "10番人気以下")],
    }


def importance(model: object, features: tuple[str, ...], frame: pd.DataFrame, design, sample: int = 30000) -> list[dict[str, object]]:  # noqa: ANN001
    booster = model.booster_  # type: ignore[attr-defined]
    rows = frame.sample(min(sample, len(frame)), random_state=20260920)
    contrib = booster.predict(design(rows), pred_contrib=True)[:, :-1]
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    shap = np.abs(contrib).mean(axis=0)
    table = pd.DataFrame({"feature": list(features), "gain": gain, "split": split, "mean_abs_shap": shap})
    table["gain_share"] = table["gain"] / table["gain"].sum()
    table["shap_share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    return table.sort_values("gain", ascending=False).to_dict(orient="records")


__all__ = ["FinalOddsModel", "band_metrics", "choose_target", "fit_final_odds", "market_features", "odds_metrics", "KEY_COLUMNS"]
