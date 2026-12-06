"""v7 候補（v6 ＋ 発走5分前の市場情報）の評価（evaluate-v7）。**v5 本番・v6 候補は変更しない。**

v7 = v6 の基本勝率 ＋ 5分前オッズ・5分前市場支持率・10分→5分の変化 ＋ 5分前の市場補正型勝率 ＋ 5分前起点の最終オッズ予測。

時点は 30 / 20 / 10 / 5 分前の4つ。5分前が completed なら 5分前 = 最終予測、5分前が failed・missed・データ不足なら 10分前が最終予測
（fallback）。この評価では「5分前のオッズが揃っているレース」と「10分前まででの予測」を同じレース集合で比べる。

必要なデータ: odds_snapshots に5分前時点の発表が入っていること。
  取り込み: `python -m keiba_ai backfill-timeseries-odds --from-date … --to-date … --minutes 5 --redo`
  （本番の run-timepoints が JV-Link を使っていない時間に実行する）

2025・2026年は方式の選択に使わない（参考のみ）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import final_odds_model as fom
from keiba_ai import v4_experiment as ex
from keiba_ai import v6_market_runner as v6m
from keiba_ai.timepoint_odds_model import reconstruct_slot_odds

VALIDATION_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
SLOTS_V7 = ("30", "20", "10", "5")
DRIFT_BANDS_10_TO_5 = ((0, .8, "0.80未満"), (.8, .9, "0.80〜0.90"), (.9, 1.0, "0.90〜1.00"), (1.0, 1.1, "1.00〜1.10"),
                       (1.1, 1.2, "1.10〜1.20"), (1.2, np.inf, "1.20以上"))
ODDS_BANDS = ((1, 3, "1〜3倍"), (3, 5, "3〜5倍"), (5, 10, "5〜10倍"), (10, 20, "10〜20倍"), (20, 50, "20〜50倍"), (50, np.inf, "50倍以上"))
# 5分前の市場列（10分前までの列に、5分前と 10→5 の変化を足したもの）
MARKET_COLUMNS_5: tuple[str, ...] = (
    *ex.MARKET_COLUMNS["10"],
    "odds_5min", "log_odds_5min", "rank_5min", "market_share_5min",
    "log_ratio_10_to_5", "log_ratio_30_to_5", "market_share_change_10_to_5", "popularity_change_10_to_5",
)
FINAL_ODDS_PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 200, "reg_lambda": 5.0,
                     "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "random_state": 20260920,
                     "deterministic": True, "force_row_wise": True, "verbose": -1}


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def market_features_5(frame: pd.DataFrame) -> pd.DataFrame:
    """30/20/10分前の市場特徴量（既存）に、5分前と 10→5分の変化を足す。当該レースの結果は使わない。"""
    out = fom.market_features(frame).copy()
    race = frame["race_id"]
    odds5 = frame["odds_5"].astype(float)
    out["odds_5min"] = odds5
    out["log_odds_5min"] = np.log(odds5)
    out["rank_5min"] = odds5.groupby(race).rank(method="min")
    inverse = 1.0 / odds5
    out["market_share_5min"] = inverse / inverse.groupby(race).transform("sum")
    out["odds_change_10_to_5_abs"] = out["odds_5min"] - out["odds_10min"]
    out["odds_change_10_to_5_ratio"] = out["odds_5min"] / out["odds_10min"]
    out["log_ratio_10_to_5"] = out["log_odds_5min"] - out["log_odds_10min"]
    out["log_ratio_30_to_5"] = out["log_odds_5min"] - out["log_odds_30min"]
    out["market_share_change_10_to_5"] = out["market_share_5min"] - out["market_share_10min"]
    out["popularity_change_10_to_5"] = out["rank_10min"] - out["rank_5min"]  # 正なら人気が上がった
    out["market_momentum_10_to_5"] = out["log_ratio_10_to_5"] - out["log_ratio_20_to_10"]
    return out


@dataclass
class FinalOdds5:
    """5分前オッズを起点に log(最終 ÷ 5分前) を予測するモデル（10分前起点の v5・v6 と同じ考え方）。"""

    model: object
    trees: int
    features: tuple[str, ...]
    quantile: float | None = None

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = market_features_5(frame).loc[:, list(self.features)]
        raw = self.model.predict(x, num_iteration=self.trees)  # type: ignore[attr-defined]
        return np.clip(frame["odds_5"].to_numpy(dtype=float) * np.exp(raw), 1.0, None)


def fit_final_odds_5(train: pd.DataFrame, valid: pd.DataFrame, quantile: float | None = None) -> tuple[FinalOdds5, float]:
    import lightgbm as lgb
    from lightgbm import LGBMRegressor

    features = tuple(c for c in market_features_5(train).columns)
    objective = {"objective": "quantile", "alpha": quantile} if quantile is not None else {"objective": "regression"}
    model = LGBMRegressor(n_estimators=3000, **objective, **FINAL_ODDS_PARAMS)
    x_train, x_valid = market_features_5(train)[list(features)], market_features_5(valid)[list(features)]
    y_train = np.log(train["final_odds"].to_numpy(float) / train["odds_5"].to_numpy(float))
    y_valid = np.log(valid["final_odds"].to_numpy(float) / valid["odds_5"].to_numpy(float))
    model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], callbacks=[lgb.early_stopping(100, verbose=False)])
    trees = int(model.booster_.current_iteration())
    fitted = FinalOdds5(model, trees, features, quantile)
    predicted = fitted.predict(valid)
    return fitted, float(np.mean(np.abs(np.log(predicted / valid["final_odds"].to_numpy(float)))))


def _odds_band_rows(actual: np.ndarray, predicted: np.ndarray, base: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for lo, hi, label in ODDS_BANDS:
        mask = (base >= lo) & (base < hi)
        if mask.any():
            rows.append({"band": label, "rows": int(mask.sum()),
                         **fom.odds_metrics(actual[mask], predicted[mask])})
    return rows


def _strategy_rows(sub: pd.DataFrame, p: np.ndarray, current_column: str) -> dict[str, object]:
    """EV1位＋閾値（1.00 / 1.05）の成績。EV_current はその時点の実オッズを使う。"""
    kinds = (("EV_current", current_column), ("EV_projected", "predicted_final_odds"),
             ("EV_conservative", "predicted_final_odds_conservative"))
    races = int(sub["race_id"].nunique())
    out: dict[str, object] = {}
    for kind, column in kinds:
        rows = {}
        for threshold in (1.00, 1.05):
            bets = v6m._bets(sub, p, column, threshold)
            rows[f"{threshold:.2f}"] = v6m._summary(bets, races)
        out[kind] = rows
    return out


def run(conn, *, params: dict[str, float], v6_meta: dict[str, object]) -> dict[str, object]:  # noqa: ANN001, C901
    started = time.perf_counter()
    to_date = str(conn.execute("SELECT MAX(ra.race_date) FROM jv_runner_results re JOIN jv_races ra ON ra.race_id = re.race_id").fetchone()[0])
    names = list(v6_meta["base_feature_names"])  # type: ignore[index]
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "data_to": to_date,
        "v6_candidate": v6_meta.get("version"), "validation_years": VALIDATION_YEARS, "reference_years": REFERENCE_YEARS,
        "notes": ["2025・2026年は選択に使わない（参考のみ）", "本番は v5 のまま。v7 は候補",
                  "5分前のオッズが揃っているレースだけで、v6（10分前）と v7（5分前）を同じ集合で比べる"],
    }
    ex.MARKET_COLUMNS.setdefault("5", MARKET_COLUMNS_5)  # この処理の中だけ5分前の列を使えるようにする

    # 重い特徴量作成の前に、5分前の発表が取り込まれているかを安く確かめる
    # （一括取り込みは1レース3回＝30/20/10分前だけ保存しているので、4回以上あれば5分前も入っている）
    announcements = conn.execute(
        """SELECT COUNT(*) FROM (SELECT o.race_id, COUNT(DISTINCT o.official_timestamp) AS n FROM odds_snapshots o
                                  JOIN jv_races r ON r.race_id = o.race_id
                                  WHERE o.bet_type = 'win' AND o.source = 'jvlink:0B41' AND r.race_date >= '2022-01-01'
                                  GROUP BY o.race_id HAVING n >= 4)""").fetchone()[0]
    report["races_with_extra_announcements"] = int(announcements)
    if announcements < 100:
        return {**report, "status": "5分前のオッズが取り込まれていません"
                          "（backfill-timeseries-odds --minutes 5 --redo を、本番が JV-Link を使っていない時間に実行してください）",
                "seconds": round(time.perf_counter() - started, 1)}

    frame, fs, alpha = v6m.prepare_frame(conn, params=params, names=names, to_date=to_date, log_fn=log)
    report["base_alpha"] = alpha

    log("時点オッズの復元（30/20/10/5分前）")
    part = frame[frame["race_date"] >= "2018-01-01"].copy()
    odds = reconstruct_slot_odds(conn, sorted(part["race_id"].unique().tolist()), slots=SLOTS_V7)
    if "odds_5" not in odds.columns or odds["odds_5"].notna().sum() == 0:
        return {**report, "status": "5分前のオッズが取り込まれていません（backfill-timeseries-odds --minutes 5 --redo を先に実行してください）",
                "seconds": round(time.perf_counter() - started, 1)}
    odds["horse_number"] = odds["horse_number"].astype(str).str.zfill(2)
    part = part.merge(odds, on=["race_id", "horse_number"], how="left")
    complete = part[["odds_30", "odds_20", "odds_10", "odds_5"]].notna().all(axis=1).groupby(part["race_id"]).transform("all")
    part = part[complete & (part["final_odds"] > 0).groupby(part["race_id"]).transform("all") & part["base_p_v6"].notna()].reset_index(drop=True)
    market = market_features_5(part)
    data = v5_add_momentum(pd.concat([part, market.drop(columns=[c for c in market.columns if c in part.columns])], axis=1))
    report["races_with_5min_odds"] = {y: int(n) for y, n in
                                      data.drop_duplicates("race_id")["race_date"].str[:4].value_counts().sort_index().items()}
    log(f"5分前まで揃ったレース {data['race_id'].nunique():,}")

    odds_from = "2019-01-01" if report["races_with_5min_odds"].get("2019", 0) > 2000 else "2021-01-01"
    train = data[data["race_date"].between(odds_from, "2023-12-31")].reset_index(drop=True)
    valid = data[data["race_date"].between("2024-01-01", "2024-12-31")].reset_index(drop=True)
    cats = fs.categorical

    log("最終オッズ: 10分前起点 vs 5分前起点")
    median_10, mae_10 = fom.fit_final_odds_v5(train, valid, "log_ratio")
    q25_10, _ = fom.fit_final_odds_v5(train, valid, "log_ratio", 0.25)
    median_5, mae_5 = fit_final_odds_5(train, valid)
    q25_5, _ = fit_final_odds_5(train, valid, 0.25)
    actual = valid["final_odds"].to_numpy(float)
    report["final_odds"] = {
        "valid2024": {
            "from_10min": {**fom.odds_metrics(actual, median_10.predict(valid)),
                           "bands": _odds_band_rows(actual, median_10.predict(valid), valid["odds_10"].to_numpy(float))},
            "from_5min": {**fom.odds_metrics(actual, median_5.predict(valid)),
                          "bands": _odds_band_rows(actual, median_5.predict(valid), valid["odds_5"].to_numpy(float))},
            "naive_10min": fom.odds_metrics(actual, valid["odds_10"].to_numpy(float)),
            "naive_5min": fom.odds_metrics(actual, valid["odds_5"].to_numpy(float)),
        },
        "log_mae": {"from_10min": mae_10, "from_5min": mae_5},
    }
    log(f"  log-MAE 10分前起点 {mae_10:.4f} → 5分前起点 {mae_5:.4f}")

    log("市場補正型の勝率: 10分前（v6）と 5分前（v7）")
    win_10, loss_10 = ex.fit_win_model("residual", "10", train, valid, names, cats, base_column="base_logit_v6")
    win_5, loss_5 = ex.fit_win_model("residual", "5", train, valid, names, cats, base_column="base_logit_v6")
    market_10, market_loss_10 = ex.fit_win_model("market", "10", train, valid, [], ())
    market_5, market_loss_5 = ex.fit_win_model("market", "5", train, valid, [], ())
    report["win_models"] = {
        "v6_10min": {"valid2024_race_log_loss": loss_10, "trees": win_10.trees,
                     "probability": {k: v for k, v in ex.prob_report(valid, win_10.predict(valid)).items() if k != "calibration"}},
        "v7_5min": {"valid2024_race_log_loss": loss_5, "trees": win_5.trees,
                    "probability": {k: v for k, v in ex.prob_report(valid, win_5.predict(valid)).items() if k != "calibration"}},
        "market_only_10min": {"valid2024_race_log_loss": market_loss_10},
        "market_only_5min": {"valid2024_race_log_loss": market_loss_5},
        "market_copy_check_5min": ex.market_copy_check(valid, win_5.predict(valid), market_5.predict(valid)),
        "calibration_v7_5min": ex.prob_report(valid, win_5.predict(valid))["calibration"],
    }
    log(f"  レースLogLoss 10分前 {loss_10:.4f}（市場のみ {market_loss_10:.4f}） / 5分前 {loss_5:.4f}（市場のみ {market_loss_5:.4f}）")

    log("年ごとの比較（2022〜2024年の検証＋2025・2026年の参考）")
    by_year: dict[str, object] = {}
    for year in (*VALIDATION_YEARS, *REFERENCE_YEARS):
        sub = data[data["race_date"].str.startswith(str(year))].reset_index(drop=True)
        fit_part = data[(data["race_date"] >= odds_from) & (data["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        if sub.empty or fit_part["race_id"].nunique() < 500:
            continue
        wm10, _ = ex.fit_win_model("residual", "10", fit_part, sub, names, cats, trees=win_10.trees, base_column="base_logit_v6")
        wm10.alpha = win_10.alpha
        wm5, _ = ex.fit_win_model("residual", "5", fit_part, sub, names, cats, trees=win_5.trees, base_column="base_logit_v6")
        wm5.alpha = win_5.alpha
        fm10 = _refit(fit_part, median_10)
        fq10 = _refit(fit_part, q25_10)
        fm5, _ = fit_final_odds_5(fit_part, sub)
        fq5, _ = fit_final_odds_5(fit_part, sub, 0.25)
        p10, p5 = wm10.predict(sub), wm5.predict(sub)

        sub10 = sub.copy()
        sub10["predicted_final_odds"] = fm10.predict(sub10)
        sub10["predicted_final_odds_conservative"] = np.minimum(fq10.predict(sub10), sub10["predicted_final_odds"])
        sub5 = sub.copy()
        sub5["predicted_final_odds"] = fm5.predict(sub5)
        sub5["predicted_final_odds_conservative"] = np.minimum(fq5.predict(sub5), sub5["predicted_final_odds"])

        drift = sub["odds_5"].to_numpy(float) / sub["odds_10"].to_numpy(float)
        y = sub["target"].to_numpy(float)
        payout = sub["win_payout_yen"].fillna(0).to_numpy(float)
        drift_rows = []
        for lo, hi, label in DRIFT_BANDS_10_TO_5:
            mask = (drift >= lo) & (drift < hi)
            if mask.any():
                drift_rows.append({"band": label, "rows": int(mask.sum()), "mean_ai_p_10min": float(p10[mask].mean()),
                                   "mean_ai_p_5min": float(p5[mask].mean()), "actual_win_rate": float(y[mask].mean()),
                                   "recovery_rate_pct": float(payout[mask][y[mask] == 1].sum() / (100 * mask.sum()) * 100)})
        by_year[str(year)] = {
            "races": int(sub["race_id"].nunique()), "rows": int(len(sub)),
            "probability_v6_10min": {k: v for k, v in ex.prob_report(sub, p10).items() if k != "calibration"},
            "probability_v7_5min": {k: v for k, v in ex.prob_report(sub, p5).items() if k != "calibration"},
            "strategies_v6_10min": _strategy_rows(sub10, p10, "odds_10"),
            "strategies_v7_5min": _strategy_rows(sub5, p5, "odds_5"),
            "drift_10_to_5": drift_rows,
            "final_odds_log_mae": {"from_10min": fom.odds_metrics(sub["final_odds"].to_numpy(float), sub10["predicted_final_odds"].to_numpy(float))["log_mae"],
                                   "from_5min": fom.odds_metrics(sub["final_odds"].to_numpy(float), sub5["predicted_final_odds"].to_numpy(float))["log_mae"]},
        }
        log(f"  {year}年 完了")
    report["by_year"] = by_year
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["_artifacts"] = {"win_models": {"10": win_10, "5": win_5}, "final_odds_5": median_5, "final_odds_5_conservative": q25_5,
                            "base_alpha": alpha, "base_features": names}
    return report


def _refit(fit_part: pd.DataFrame, reference: fom.FinalOddsModel) -> fom.FinalOddsModel:
    from keiba_ai.v5_runner import refit_final

    return refit_final(fit_part, reference)


def v5_add_momentum(frame: pd.DataFrame) -> pd.DataFrame:
    from keiba_ai.v5_runner import add_momentum

    return add_momentum(frame)
