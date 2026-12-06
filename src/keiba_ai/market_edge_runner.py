"""市場に対する超過価値（edge）を直接さがす研究（market-edge）。**本番は v7 のまま。候補の研究。**

目的は「勝率モデルの精度を上げること」ではなく、
**市場が取りこぼしている情報を、本当にこちらが持っているのか**を確かめること。

作りは2段になっている。

1. `build_predictions()` … 重い。strict nested walk-forward で、1行ごとの予測を作って保存する。
   保存するのは v7 / v8 / 市場の勝率、各時点のオッズ、予測最終オッズ、そして**種ちがいで学習した
   モデルの予測（seed アンサンブル）**。不確実性はここから測る。
2. `analyse()` … 軽い。保存した表の上だけで、市場との差の分析・blend・見送り・EV帯評価を行う。

こう分けると、分析の条件を変えるたびにモデルを学習し直さずに済む。
**同じデータを何度も見て条件を足していくと、いつのまにかバックテストに合わせ込んでしまう**ので、
学習は1回で固定し、分析は「あらかじめ決めた形」で出す。

リーク対策（昨夜の監査 L1〜L3 を再発させないため）:
- 木の本数・べき乗α・blend の重み・stacking の係数は、**すべて評価年の1年前（tune 年）だけ**で決める。
- 評価年のデータは、学習にも調整にも一切使わない。
- 5分前のモデルは5分前までの市場情報しか使わない（`MARKET_COLUMNS_5`）。
- 2025・2026年は選択に使わず、最後に参考として見るだけ。
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai import final_odds_model as fom
from keiba_ai import v4_experiment as ex
from keiba_ai import v7_runner as v7
from keiba_ai import v8_market_runner as v8m
from keiba_ai.production_calibration import power_normalize

VALIDATION_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
# tune 年として使うため、評価年より1年前から予測を作る
PREDICTION_YEARS = (2021, *VALIDATION_YEARS, *REFERENCE_YEARS)
SLOT = "5"                      # 研究の主対象は5分前（本番の最終予測と同じ時点）
SEEDS: tuple[int, ...] = (20260921, 20260922, 20260923, 20260924, 20260925)
MIN_TRAIN_RACES = 500


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -50, 50)))


# ---- 第1段: 1行ごとの予測を作る（重い。1回だけ） -----------------------------------------------------------


def build_predictions(conn, *, params: dict[str, float], frame: pd.DataFrame,  # noqa: ANN001
                      v7_names: list[str], v8_names: list[str], seeds: tuple[int, ...] = SEEDS,
                      out_path: str | None = None, data_cache: str | None = None) -> pd.DataFrame:
    """strict nested walk-forward で、各年の1行ごとの予測を作る。

    返す表の1行 = 1頭。列は以下（すべてその時点までの情報だけで作る）:
      キー: race_id / race_date / horse_number / target / win_payout_yen
      市場: odds_30 / odds_20 / odds_10 / odds_5 / final_odds / p_market
      予測: p_v7 / p_v8 / p_resid（市場残差モデル）と、それぞれの seed ごとの予測
      オッズ予測: predicted_final_odds / predicted_final_odds_conservative
    """
    started = time.perf_counter()
    ex.MARKET_COLUMNS.setdefault("5", v7.MARKET_COLUMNS_5)

    # 基本勝率づくり（約15分）は毎回やり直すと無駄なので、作った表を取っておく
    if data_cache and Path(data_cache).is_file():
        log(f"市場つきの表をキャッシュから読みます: {data_cache}")
        data = pd.read_pickle(data_cache)
    else:
        log("発走時刻・確定オッズを付ける")
        frame = v8m.attach_race_times(frame, conn)
        log("基本勝率（v7）を年ごとの out-of-fold で作る")
        v8m.add_base_probability(frame, v7_names, params, "v7")
        log("基本勝率（v8: v7＋血統＋調教）")
        v8m.add_base_probability(frame, v8_names, params, "v8")

        log("時点オッズの復元（30/20/10/5分前）")
        data = v8m.build_market_frame(frame, conn)
        data = data[data["base_p_v7"].notna() & data["base_p_v8"].notna()].reset_index(drop=True)
        del frame
        if data_cache:
            Path(data_cache).parent.mkdir(parents=True, exist_ok=True)
            data.to_pickle(data_cache)
    log(f"4時点そろった行 {len(data):,} / {data['race_id'].nunique():,}レース")

    odds_from = "2019-01-01"
    fs = v8m.feature_set_of(v8_names, "tmp-v8")
    cats = fs.categorical
    # 市場残差モデルの説明変数。市場の動き（ratio / change / rank）は fit_win_model が
    # MARKET_COLUMNS_5 から自動で足すので、ここでは**足さない**（足すと同じ列が二重になる）。
    # ここで渡すのは「市場が持っていない情報」＝両方の基本勝率だけ。
    resid_features = ["base_logit_v7", "base_logit_v8"]

    parts: list[pd.DataFrame] = []
    for year in PREDICTION_YEARS:
        sub = data[data["race_date"].str.startswith(str(year))].reset_index(drop=True)
        fit_part = data[(data["race_date"] >= odds_from) & (data["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        tune = data[data["race_date"].str.startswith(str(year - 1))].reset_index(drop=True)
        pre_tune = data[(data["race_date"] >= odds_from) & (data["race_date"] < f"{year - 1}-01-01")].reset_index(drop=True)
        if sub.empty or fit_part["race_id"].nunique() < MIN_TRAIN_RACES or tune.empty \
                or pre_tune["race_id"].nunique() < MIN_TRAIN_RACES:
            log(f"{year}年: 学習または調整に使える年が足りないので飛ばします")
            continue
        assert fit_part["race_date"].max() < sub["race_date"].min(), "学習期間が評価期間に食い込んでいます"
        assert tune["race_date"].max() < sub["race_date"].min(), "調整年が評価年に食い込んでいます"

        out = pd.DataFrame({
            "race_id": sub["race_id"].to_numpy(), "race_date": sub["race_date"].to_numpy(),
            "horse_number": sub["horse_number"].to_numpy(), "target": sub["target"].to_numpy(),
            "win_payout_yen": sub["win_payout_yen"].fillna(0).to_numpy(float),
            "final_odds": sub["final_odds"].to_numpy(float),
            **{f"odds_{s}": sub[f"odds_{s}"].to_numpy(float) for s in ("30", "20", "10", "5")},
        })

        # 最終オッズ予測（本数は tune 年で決め、評価年より前の全データで学習し直す）
        ref_m5, _ = v7.fit_final_odds_5(pre_tune, tune)
        ref_q5, _ = v7.fit_final_odds_5(pre_tune, tune, 0.25)
        fm5, fq5 = v8m.refit_final_5(fit_part, ref_m5), v8m.refit_final_5(fit_part, ref_q5)
        out["predicted_final_odds"] = fm5.predict(sub)
        out["predicted_final_odds_conservative"] = np.minimum(fq5.predict(sub), out["predicted_final_odds"])

        # 市場そのものの勝率（べき乗αは学習期間で決まる）
        market_model, _ = ex.fit_win_model("market", SLOT, fit_part, tune, [], ())
        out["p_market"] = market_model.predict(sub)

        for arm, names, base_column, features in (
                ("v7", v7_names, "base_logit_v7", v7_names),
                ("v8", v8_names, "base_logit_v8", v8_names),
                ("resid", resid_features, "market_logit", resid_features)):
            if arm == "resid":
                # 市場を出発点にして、その上の残差を学習する
                for part in (pre_tune, tune, fit_part, sub):
                    share = part[f"market_share_{SLOT}min"].to_numpy(float)
                    part["market_logit"] = _logit(power_normalize(part["race_id"], share, market_model.market_alpha))
                arm_cats: tuple[str, ...] = ()
            else:
                arm_cats = cats
            design = [*features, base_column, *[c for c in v7.MARKET_COLUMNS_5
                                               if "ratio" in c or "change" in c or "rank" in c]]
            duplicated = sorted({c for c in design if design.count(c) > 1})
            if duplicated:  # LightGBM の分かりにくいエラーになる前に気づく
                raise ValueError(f"{arm}: 説明変数が重複しています: {duplicated}")
            tuned, _ = ex.fit_win_model("residual", SLOT, pre_tune, tune, list(features), arm_cats,
                                        base_column=base_column)
            members = []
            for seed in seeds:
                model, _ = ex.fit_win_model("residual", SLOT, fit_part, tune, list(features), arm_cats,
                                            trees=tuned.trees, base_column=base_column, seed=seed)
                model.alpha = tuned.alpha           # 校正も tune 年だけで決める
                members.append(model.predict(sub))
            stacked = np.vstack(members)
            out[f"p_{arm}"] = stacked.mean(axis=0)
            for i, values in enumerate(members):
                out[f"p_{arm}_seed{i}"] = values
            log(f"  {year}年 {arm}: 木 {tuned.trees} / α {tuned.alpha:.4f} / seed {len(seeds)}本")

        parts.append(out)
        log(f"{year}年 完了（{len(out):,}行）")
        if out_path:  # 途中で止まっても、そこまでの分は残す
            pd.concat(parts, ignore_index=True).to_pickle(out_path)

    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if out_path and len(result):
        result.to_pickle(out_path)
    log(f"予測表を作りました: {len(result):,}行 / {time.perf_counter() - started:.0f}秒")
    return result


# ---- 第2段: 分析（軽い。保存した表の上だけで動く） ---------------------------------------------------------

# 市場との差の区切り（あらかじめ決めておく。結果を見てから動かさない）
EDGE_PROB_BINS = (-1.0, -0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.10, 1.0)
EDGE_RATIO_BINS = (0.0, 0.5, 0.8, 0.95, 1.05, 1.25, 1.6, 2.5, 1e9)
EV_BINS = ((1.00, 1.05), (1.05, 1.10), (1.10, 1.20), (1.20, 1.30), (1.30, np.inf))
LOWER_QUANTILE = 10.0   # seed アンサンブルの下側。保守的な勝率に使う


def edge_columns(rows: pd.DataFrame, arm: str = "v7") -> pd.DataFrame:
    """市場との差（確率差・logit差・比）を足す。"""
    out = rows.copy()
    p, m = out[f"p_{arm}"].to_numpy(float), out["p_market"].to_numpy(float)
    out["edge_prob"] = p - m
    out["edge_logit"] = _logit(p) - _logit(m)
    out["edge_ratio"] = p / np.clip(m, 1e-9, None)
    return out


def _bucket_stats(part: pd.DataFrame, arm: str, label: str) -> dict[str, object]:
    """1つの区切りの中身。件数・AI/市場の平均勝率・実勝率・回収率（参考）。"""
    if part.empty:
        return {"band": label, "count": 0}
    y = part["target"].to_numpy(float)
    stake = 100.0 * len(part)
    payout = float(part.loc[y == 1, "win_payout_yen"].sum())
    return {
        "band": label, "count": int(len(part)),
        "mean_ai": float(part[f"p_{arm}"].mean()), "mean_market": float(part["p_market"].mean()),
        "actual_win_rate": float(y.mean()),
        "ai_minus_actual": float(part[f"p_{arm}"].mean() - y.mean()),
        "market_minus_actual": float(part["p_market"].mean() - y.mean()),
        "recovery_rate_pct": float(payout / stake * 100) if stake else None,
    }


def edge_table(rows: pd.DataFrame, arm: str = "v7") -> dict[str, object]:
    """「AIが市場より高く評価した馬ほど、本当に勝率が上がるか」を見る表。"""
    frame = edge_columns(rows, arm)
    tables: dict[str, object] = {}
    for key, bins in (("edge_prob", EDGE_PROB_BINS), ("edge_ratio", EDGE_RATIO_BINS)):
        values = frame[key].to_numpy(float)
        table = []
        for low, high in zip(bins[:-1], bins[1:], strict=True):
            mask = (values >= low) & (values < high)
            table.append(_bucket_stats(frame[mask], arm, f"{low:g}〜{high:g}"))
        tables[key] = table
    return tables


def market_delta(rows: pd.DataFrame, arm: str) -> dict[str, object]:
    """市場だけのモデルと比べて、どれだけ良くなったか（年別に見るための素材）。"""
    base = ex.prob_report(rows, rows["p_market"].to_numpy(float))
    model = ex.prob_report(rows, rows[f"p_{arm}"].to_numpy(float))
    for report in (base, model):
        report.pop("calibration", None)
    return {"model": model, "market": base,
            "delta_race_log_loss": model["race_log_loss"] - base["race_log_loss"],
            "delta_brier": model["brier_score"] - base["brier_score"],
            "delta_roc_auc": model["roc_auc"] - base["roc_auc"]}


def uncertainty(rows: pd.DataFrame, arm: str, seeds: int = len(SEEDS)) -> pd.DataFrame:
    """seed アンサンブルから、勝率の中央・下側・上側を出す。"""
    columns = [f"p_{arm}_seed{i}" for i in range(seeds) if f"p_{arm}_seed{i}" in rows]
    out = rows.copy()
    if len(columns) < 2:
        out[f"p_{arm}_lower"] = out[f"p_{arm}"]
        out[f"p_{arm}_upper"] = out[f"p_{arm}"]
        out[f"p_{arm}_sd"] = 0.0
        return out
    values = out[columns].to_numpy(float)
    out[f"p_{arm}_lower"] = np.percentile(values, LOWER_QUANTILE, axis=1)
    out[f"p_{arm}_upper"] = np.percentile(values, 100 - LOWER_QUANTILE, axis=1)
    out[f"p_{arm}_sd"] = values.std(axis=1)
    return out


def blend_weight(tune: pd.DataFrame, arm: str, grid: np.ndarray | None = None) -> float:
    """AI と市場をどの割合で混ぜるか。**tune 年だけ**で決める（評価年は見ない）。

    logit 空間で w·AI + (1−w)·市場 とし、レース単位の負の対数尤度が最小になる w を選ぶ。
    """
    grid = np.linspace(0.0, 1.0, 21) if grid is None else grid
    ai, market = _logit(tune[f"p_{arm}"].to_numpy(float)), _logit(tune["p_market"].to_numpy(float))
    race, y = tune["race_id"], tune["target"].to_numpy()
    best = (np.inf, 0.0)
    for w in grid:
        p = ex.normalize(race, _sigmoid(w * ai + (1 - w) * market))
        loss = ex.race_log_loss(race, y, p)
        if loss < best[0] - 1e-12:
            best = (loss, float(w))
    return best[1]


def apply_blend(rows: pd.DataFrame, arm: str, weight: float) -> np.ndarray:
    ai, market = _logit(rows[f"p_{arm}"].to_numpy(float)), _logit(rows["p_market"].to_numpy(float))
    return ex.normalize(rows["race_id"], _sigmoid(weight * ai + (1 - weight) * market))


def stack_weights(tune: pd.DataFrame) -> dict[str, float]:
    """v7 / v8 / 市場の logit を足し合わせる係数を、**tune 年だけ**のロジスティック回帰で決める。"""
    from sklearn.linear_model import LogisticRegression

    design = np.column_stack([_logit(tune[f"p_{a}"].to_numpy(float)) for a in ("v7", "v8", "market")])
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(design, tune["target"].to_numpy(int))
    a, b, c = (float(v) for v in model.coef_[0])
    return {"v7": a, "v8": b, "market": c, "intercept": float(model.intercept_[0])}


def apply_stack(rows: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    z = (weights["v7"] * _logit(rows["p_v7"].to_numpy(float))
         + weights["v8"] * _logit(rows["p_v8"].to_numpy(float))
         + weights["market"] * _logit(rows["p_market"].to_numpy(float)) + weights["intercept"])
    return ex.normalize(rows["race_id"], _sigmoid(z))


def bet_summary(bets: pd.DataFrame, races: int) -> dict[str, object]:
    """購入結果のまとめ。回収率だけでなく、外れ値を除いた場合と最大連敗も一緒に出す。"""
    if bets.empty:
        return {"races": races, "bets": 0, "bet_rate": 0.0, "hits": 0, "hit_rate": None,
                "recovery_rate_pct": None, "max_losing_streak": 0}
    hits = bets["target"].to_numpy() == 1
    payouts = np.where(hits, bets["win_payout_yen"].to_numpy(float), 0.0)
    stake = 100.0 * len(bets)
    ordered = np.sort(payouts)[::-1]
    def drop(n: int) -> float | None:
        kept = ordered[n:]
        return float(kept.sum() / (100.0 * len(kept)) * 100) if len(kept) else None
    return {
        "races": races, "bets": int(len(bets)), "bet_rate": float(len(bets) / races) if races else None,
        "hits": int(hits.sum()), "hit_rate": float(hits.mean()),
        "recovery_rate_pct": float(payouts.sum() / stake * 100),
        "max_payout": float(ordered[0]) if len(ordered) else None,
        "drop_top1": drop(1), "drop_top5": drop(5), "drop_top10": drop(10),
        "max_losing_streak": ex._streak(hits),
        "mean_ev": float(bets["ev"].mean()) if "ev" in bets else None,
        "_payouts": [float(v) for v in payouts],
    }


def top1_bets(rows: pd.DataFrame, probability: np.ndarray, odds_column: str, threshold: float,
              keep: np.ndarray | None = None) -> pd.DataFrame:
    """各レースで期待値1位の馬を1頭選び、閾値以上なら購入（1レース最大1頭）。

    keep は「買ってよい馬」の印（agreement フィルタなど）。印のない馬は選ばない。
    """
    frame = rows.assign(p=probability, ev=probability * rows[odds_column].to_numpy(float))
    if keep is not None:
        frame = frame[keep]
    if frame.empty:
        return frame
    best = frame.sort_values(["ev", "p", "horse_number"], ascending=[False, False, True]).groupby("race_id").head(1)
    return best[best["ev"] >= threshold]


def ev_band_table(rows: pd.DataFrame, probability: np.ndarray, odds_column: str) -> list[dict[str, object]]:
    """EV の帯ごとに、件数・的中率・予測勝率・実勝率・回収率を出す（単調性の確認）。"""
    frame = rows.assign(p=probability, ev=probability * rows[odds_column].to_numpy(float))
    best = frame.sort_values(["ev", "p", "horse_number"], ascending=[False, False, True]).groupby("race_id").head(1)
    table = []
    for low, high in EV_BINS:
        part = best[(best["ev"] >= low) & (best["ev"] < high)]
        label = f"{low:.2f}〜{high:.2f}" if np.isfinite(high) else f"{low:.2f}以上"
        if part.empty:
            table.append({"band": label, "count": 0})
            continue
        y = part["target"].to_numpy(float)
        payout = float(part.loc[y == 1, "win_payout_yen"].sum())
        table.append({
            "band": label, "count": int(len(part)), "hits": int(y.sum()), "hit_rate": float(y.mean()),
            "mean_predicted": float(part["p"].mean()), "actual_win_rate": float(y.mean()),
            "calibration_gap": float(part["p"].mean() - y.mean()),
            "recovery_rate_pct": float(payout / (100.0 * len(part)) * 100),
        })
    return table


def bootstrap_recovery(payouts: list[float], draws: int = 2000, seed: int = 20260921) -> dict[str, object]:
    """レース単位の bootstrap で回収率の95%区間を出す。"""
    values = np.asarray(payouts, dtype=float)
    if not len(values):
        return {}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(draws, len(values)))
    rates = values[picks].mean(axis=1)
    return {"recovery_rate_pct": float(values.mean()), "bets": int(len(values)),
            "ci95": [float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))],
            "above_100_share": float(np.mean(rates > 100.0))}


def analyse(predictions: pd.DataFrame, *, seeds: int = len(SEEDS)) -> dict[str, object]:
    """保存した予測表の上で、市場超過性能・blend・不確実性・EV・見送りをまとめて出す。

    **すべての「選ぶ」作業は tune 年（評価年の1年前）だけで行う。** 評価年は見ない。
    """
    started = time.perf_counter()
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "validation_years": VALIDATION_YEARS, "reference_years": REFERENCE_YEARS,
        "slot": SLOT, "seeds": seeds, "rows": int(len(predictions)),
        "years_available": sorted(set(predictions["race_date"].str[:4])),
        "rule": ("blend の重み・stacking の係数・木の本数・αは、すべて評価年の1年前だけで決める。"
                 "2025・2026年は選択に使わず参考のみ。回収率は最後の参考指標"),
    }
    for arm in ("v7", "v8", "resid"):
        predictions = uncertainty(predictions, arm, seeds)

    by_year: dict[str, object] = {}
    for year in (*VALIDATION_YEARS, *REFERENCE_YEARS):
        rows = predictions[predictions["race_date"].str.startswith(str(year))].reset_index(drop=True)
        tune = predictions[predictions["race_date"].str.startswith(str(year - 1))].reset_index(drop=True)
        if rows.empty or tune.empty:
            continue
        races = int(rows["race_id"].nunique())
        entry: dict[str, object] = {"races": races, "rows": int(len(rows))}

        probabilities: dict[str, np.ndarray] = {
            "A_v7": rows["p_v7"].to_numpy(float),
            "B_v8": rows["p_v8"].to_numpy(float),
            "C_market": rows["p_market"].to_numpy(float),
            "F_market_residual": rows["p_resid"].to_numpy(float),
        }
        weights: dict[str, object] = {}
        for arm, name in (("v7", "D_blend_v7_market"), ("v8", "E_blend_v8_market")):
            w = blend_weight(tune, arm)
            weights[name] = w
            probabilities[name] = apply_blend(rows, arm, w)
        stack = stack_weights(tune)
        weights["G_stack"] = stack
        probabilities["G_stack"] = apply_stack(rows, stack)
        entry["weights_from_tune_year"] = {"tune_year": year - 1, **weights}

        market_base = ex.prob_report(rows, probabilities["C_market"])
        market_base.pop("calibration", None)
        methods: dict[str, object] = {}
        for name, p in probabilities.items():
            quality = ex.prob_report(rows, p)
            quality.pop("calibration", None)
            methods[name] = {
                **quality,
                "delta_race_log_loss_vs_market": quality["race_log_loss"] - market_base["race_log_loss"],
                "delta_brier_vs_market": quality["brier_score"] - market_base["brier_score"],
                "delta_roc_auc_vs_market": quality["roc_auc"] - market_base["roc_auc"],
            }
        entry["methods"] = methods
        entry["edge_tables"] = {arm: edge_table(rows, arm) for arm in ("v7", "v8")}
        entry["strategies"] = strategy_block(rows, probabilities, races)
        by_year[str(year)] = entry
        log(f"{year}年 分析完了")

    report["by_year"] = by_year
    report["validation"] = combine(by_year, VALIDATION_YEARS)
    report["reference"] = combine(by_year, REFERENCE_YEARS)
    report["seconds"] = round(time.perf_counter() - started, 1)
    return report


def strategy_block(rows: pd.DataFrame, probabilities: dict[str, np.ndarray], races: int) -> dict[str, object]:
    """EV_projected / EV_lower / agreement / 見送り をまとめて評価する（閾値は固定）。"""
    out: dict[str, object] = {}
    edge_v7 = rows["p_v7"].to_numpy(float) > rows["p_market"].to_numpy(float)
    edge_v8 = rows["p_v8"].to_numpy(float) > rows["p_market"].to_numpy(float)
    edge_resid = rows["p_resid"].to_numpy(float) > rows["p_market"].to_numpy(float)
    filters: dict[str, np.ndarray | None] = {
        "none": None,
        "agree_v7_v8": edge_v7 & edge_v8,
        "agree_all_three": edge_v7 & edge_v8 & edge_resid,
    }
    for name, p in probabilities.items():
        arm = {"A_v7": "v7", "B_v8": "v8", "F_market_residual": "resid"}.get(name)
        block: dict[str, object] = {"ev_bands": ev_band_table(rows, p, "predicted_final_odds")}
        for filter_name, keep in filters.items():
            for threshold in (1.00, 1.05, 1.10):
                bets = top1_bets(rows, p, "predicted_final_odds", threshold, keep)
                block[f"EV_projected_{filter_name}_{threshold:.2f}"] = bet_summary(bets, races)
        if arm is not None:
            lower = rows[f"p_{arm}_lower"].to_numpy(float)
            block["ev_lower_bands"] = ev_band_table(rows, lower, "predicted_final_odds_conservative")
            for threshold in (1.00, 1.05, 1.10):
                bets = top1_bets(rows, lower, "predicted_final_odds_conservative", threshold)
                block[f"EV_lower_none_{threshold:.2f}"] = bet_summary(bets, races)
            block["uncertainty"] = {
                "mean_sd": float(rows[f"p_{arm}_sd"].mean()),
                "mean_width": float((rows[f"p_{arm}_upper"] - rows[f"p_{arm}_lower"]).mean()),
            }
        out[name] = block
    out["skip_filters"] = skip_filters(rows, probabilities["A_v7"], races)
    return out


def skip_filters(rows: pd.DataFrame, probability: np.ndarray, races: int) -> dict[str, object]:
    """「このレースは買わない」を試す。区切りは中央値で決め打ち（結果を見て動かさない）。"""
    frame = rows.assign(p=probability, ev=probability * rows["predicted_final_odds"].to_numpy(float))
    gap = (frame["p_v7"] - frame["p_market"]).abs().groupby(frame["race_id"]).max()
    sd = frame.groupby("race_id")["p_v7_sd"].mean()
    out: dict[str, object] = {}
    for name, series, keep_high in (("市場との差が小さいレースを見送る", gap, True),
                                    ("予測のばらつきが大きいレースを見送る", sd, False)):
        cut = float(series.median())
        chosen = series.index[series >= cut] if keep_high else series.index[series <= cut]
        keep_races = set(chosen)
        mask = frame["race_id"].isin(keep_races).to_numpy()
        bets = top1_bets(frame, probability, "predicted_final_odds", 1.05, mask)
        out[name] = {"cut": cut, "kept_races": len(keep_races), **bet_summary(bets, len(keep_races))}
    return out


def combine(by_year: dict[str, object], wanted: tuple[int, ...]) -> dict[str, object]:
    """年をまたいでまとめる。回収率は「払戻合計 ÷ 購入合計」で足し上げ、bootstrap も付ける。"""
    keys = [str(y) for y in wanted if str(y) in by_year]
    if not keys:
        return {}
    out: dict[str, object] = {"years": keys}
    names = list(by_year[keys[0]]["methods"])
    quality: dict[str, object] = {}
    for name in names:
        values = [by_year[k]["methods"][name] for k in keys]
        quality[name] = {
            "mean_race_log_loss": float(np.mean([v["race_log_loss"] for v in values])),
            "mean_brier_score": float(np.mean([v["brier_score"] for v in values])),
            "mean_roc_auc": float(np.mean([v["roc_auc"] for v in values])),
            "mean_calibration_error": float(np.mean([v["calibration_error"] for v in values])),
            "mean_delta_race_log_loss_vs_market": float(np.mean([v["delta_race_log_loss_vs_market"] for v in values])),
            "mean_delta_brier_vs_market": float(np.mean([v["delta_brier_vs_market"] for v in values])),
            "better_than_market_every_year": all(v["delta_race_log_loss_vs_market"] < 0 for v in values),
        }
    out["quality"] = quality

    strategies: dict[str, object] = {}
    for name in names:
        blocks = [by_year[k]["strategies"][name] for k in keys]
        per_strategy: dict[str, object] = {}
        for key in blocks[0]:
            if not key.startswith("EV_"):
                continue
            rows = [b[key] for b in blocks if key in b]
            payouts = [v for r in rows for v in r.get("_payouts", [])]
            bets = int(sum(int(r["bets"]) for r in rows))
            hits = int(sum(int(r["hits"]) for r in rows))
            entry: dict[str, object] = {"bets": bets, "hits": hits,
                                        "hit_rate": (hits / bets if bets else None)}
            if payouts:
                ordered = np.sort(np.asarray(payouts, dtype=float))[::-1]
                entry["recovery_rate_pct"] = float(ordered.mean())
                for n in (1, 5, 10):
                    kept = ordered[n:]
                    entry[f"drop_top{n}"] = float(kept.mean()) if len(kept) else None
                entry["max_payout"] = float(ordered[0])
                entry["bootstrap"] = bootstrap_recovery(payouts)
            per_strategy[key] = entry
        strategies[name] = per_strategy
    out["strategies"] = strategies
    return out
