"""v5 候補の総合評価（evaluate-v5）。v3・v4 は変更しない。比較の基準は models/lgbm/baselines/v4-baseline.json の v4。

期間（2025・2026年は選択に使わない）:
- 基本モデル: 年ごとの検証（2022・2023・2024年。各年を 2018年〜前年で学習）と、アブレーション（2018〜2023年で学習・2024年で検証）。
- 市場補正型の勝率・最終オッズ: 学習は時系列オッズのある年（ODDS_TRAIN_FROM〜2023年）・2024年で方式と木の本数・α を選ぶ。
  年ごとの検証（2022〜2024年）は、各年を前年までで学習し直す。
- 採否の規則（結果を見る前に固定）:
  * 特徴量: 候補の組み合わせ（v4s＋採用グループ / v4s＋新グループ全部 / 7グループ＋新グループ全部）のうち、2022〜2024年の年別
    レース LogLoss の平均が最も小さいもの。単独追加の採否は「2024年でレース LogLoss が下がり Brier が悪化しない」。
  * 最終オッズ: 2024年の log-MAE が最小の目的変数（log / log_ratio。ratio は参考）。
  * 戦略（EV閾値・市場乖離・複合）: 2022・2023・2024年のすべてで回収率が「全レースEV1位」を上回り、3年合計の購入が300以上。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import final_odds_model as fom
from keiba_ai import v4_experiment as ex
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_features import HISTORY_START, prepare_model_dataset
from keiba_ai.production_features_v3 import build_features_v3
from keiba_ai.production_features_v4 import FEATURE_SPECS_V4, build_features_v4
from keiba_ai.production_features_v5 import FEATURE_SPECS_V5, NEW_GROUPS_V5, build_features_v5
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q
from keiba_ai.production_service_v2 import load_feature_source_v2
from keiba_ai.timepoint_odds_model import reconstruct_slot_odds

VALIDATION_YEARS = (2022, 2023, 2024)
EV_THRESHOLDS = (None, 1.00, 1.05, 1.10, 1.15, 1.20)
RATIO_THRESHOLDS = (1.05, 1.10, 1.20)
COMPOSITE_EV = (1.00, 1.05, 1.10)
RATIO_BANDS = ((0, .7, "0.7未満"), (.7, .8, "0.7〜0.8"), (.8, .9, "0.8〜0.9"), (.9, 1.0, "0.9〜1.0"), (1.0, 1.05, "1.0〜1.05"),
               (1.05, 1.10, "1.05〜1.10"), (1.10, 1.20, "1.10〜1.20"), (1.20, 1.30, "1.20〜1.30"), (1.30, np.inf, "1.30以上"))
DIFF_BANDS = ((-np.inf, -3, "−3pt以下"), (-3, -2, "−3〜−2pt"), (-2, -1, "−2〜−1pt"), (-1, -.5, "−1〜−0.5pt"), (-.5, 0, "−0.5〜0pt"),
              (0, .5, "+0〜0.5pt"), (.5, 1, "+0.5〜1pt"), (1, 2, "+1〜2pt"), (2, 3, "+2〜3pt"), (3, np.inf, "+3pt以上"))
DRIFT_BANDS = ((0, .8, "0.8未満"), (.8, .9, "0.8〜0.9"), (.9, 1.0, "0.9〜1.0"), (1.0, 1.1, "1.0〜1.1"), (1.1, 1.2, "1.1〜1.2"),
               (1.2, np.inf, "1.2以上"))
FINAL_BANDS = ((1.0, 1.5, "1.0〜1.5倍"), (1.5, 2, "1.5〜2倍"), (2, 3, "2〜3倍"), (3, 5, "3〜5倍"), (5, 10, "5〜10倍"), (10, 20, "10〜20倍"),
               (20, 50, "20〜50倍"), (50, np.inf, "50倍以上"))
MOMENTUM = ("odds_momentum", "support_momentum", "acceleration_of_support")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def feature_set_of(names: list[str], version: str):  # noqa: ANN201
    specs = {s.name: s for s in FEATURE_SPECS_V5}
    full = get_feature_set("jv-features-v5")  # 作成は build_features_v5（v4・v3 の列も含む）
    from dataclasses import replace

    return replace(full, version=version, feature_names=tuple(names), numeric=tuple(n for n in names if specs[n].kind == "numeric"),
                   categorical=tuple(n for n in names if specs[n].kind == "categorical"))


def normalize(race: pd.Series, q: np.ndarray) -> np.ndarray:
    return ex.normalize(race, q)


def fit_eval(frame: pd.DataFrame, names: list[str], params: dict[str, float], fit_to_year: int, eval_year: int) -> dict[str, object]:
    fs = feature_set_of(names, "tmp")
    fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{fit_to_year + 1}-01-01")].reset_index(drop=True)
    rows = frame[frame["race_date"].str.startswith(str(eval_year))].reset_index(drop=True)
    q = predict_q(fit_lgbm(fs, params, fit), fs, rows)
    report = ex.prob_report(rows, normalize(rows["race_id"], q))
    report.pop("calibration")
    return report


def walk_forward(frame: pd.DataFrame, names: list[str], params: dict[str, float]) -> dict[str, object]:
    years = {str(y): fit_eval(frame, names, params, y - 1, y) for y in VALIDATION_YEARS}
    return {"years": years, "mean_race_log_loss": float(np.mean([v["race_log_loss"] for v in years.values()]))}


def add_momentum(frame: pd.DataFrame) -> pd.DataFrame:
    frame["odds_momentum"] = frame["log_ratio_20_to_10"] - frame["log_ratio_30_to_20"]
    frame["support_momentum"] = frame["market_share_change_20_to_10"]
    frame["acceleration_of_support"] = frame["market_share_change_20_to_10"] - frame["market_share_change_30_to_20"]
    return frame


def final_bands(part: pd.DataFrame, predicted: np.ndarray) -> list[dict[str, object]]:
    actual, odds10 = part["final_odds"].to_numpy(float), part["odds_10"].to_numpy(float)
    rows = []
    for lo, hi, label in FINAL_BANDS:
        m = (actual >= lo) & (actual < hi)
        if m.any():
            rows.append({"band": label, "rows": int(m.sum()), "mean_odds_10": float(odds10[m].mean()), "mean_predicted": float(predicted[m].mean()),
                         "mean_actual": float(actual[m].mean()), "mae": float(np.mean(np.abs(predicted[m] - actual[m]))),
                         "mean_pred_over_actual": float(np.mean(predicted[m] / actual[m])),
                         "mean_odds10_over_actual": float(np.mean(odds10[m] / actual[m]))})
    return rows


def _bet_rows(bets: pd.DataFrame, races: int, baseline: float | None) -> dict[str, object]:
    bets = bets.sort_values(["post_time", "race_id"])
    hits = bets["target"].to_numpy() == 1
    stake = 100 * len(bets)
    payout = float(bets.loc[hits, "win_payout_yen"].fillna(0).sum())
    roi = payout / stake * 100 if stake else None
    return {"races": races, "bet_races": int(len(bets)), "skipped_races": races - int(len(bets)), "bet_rate": len(bets) / races if races else None,
            "hits": int(hits.sum()), "hit_rate": float(hits.mean()) if len(bets) else None, "stake_yen": stake, "payout_yen": payout,
            "profit_yen": payout - stake, "recovery_rate_pct": roi, "vs_baseline_pt": (roi - baseline) if roi is not None and baseline is not None else None,
            "mean_odds_at_bet": float(bets["odds_10"].mean()) if len(bets) else None, "max_losing_streak": ex._streak(hits),
            "small_sample": len(bets) < ex.SMALL_SAMPLE}


def strategies(part: pd.DataFrame, p: np.ndarray, p_market: np.ndarray) -> dict[str, list[dict[str, object]]]:
    """EV1位＋見送り閾値（3種類の EV）、市場乖離のみ、EV＋市場乖離。すべて1レース最大1頭。"""
    table = part.assign(p=p, pm=p_market, ratio=p / np.clip(p_market, 1e-9, 1))
    races = int(table["race_id"].nunique())
    out: dict[str, list[dict[str, object]]] = {}
    for kind, column in (("EV_current", "odds_10"), ("EV_projected", "predicted_final_odds"), ("EV_conservative", "predicted_final_odds_conservative"),
                         ("EV_actual_final", "final_odds")):
        top = ex.ev_top1(table, p, column)
        base_roi = _bet_rows(top, races, None)["recovery_rate_pct"]
        rows = []
        for t in EV_THRESHOLDS:
            bets = top if t is None else top[top["ev"] >= t]
            rows.append({"strategy": "全レースEV1位" if t is None else f"EV1位 >= {t:.2f}", **_bet_rows(bets, races, base_roi)})
        out[kind] = rows
    # 市場乖離のみ: 各レースで AI/市場 比が最大の馬（オッズがある馬）を、比が閾値以上なら1頭
    ranked = table[table["odds_10"].notna()].sort_values(["race_id", "ratio", "p", "horse_number"], ascending=[True, False, False, True])
    top_ratio = ranked.groupby("race_id", sort=False).head(1)
    base_roi = out["EV_projected"][0]["recovery_rate_pct"]
    out["ratio_only"] = [{"strategy": f"AI/市場比1位 >= {r:.2f}", **_bet_rows(top_ratio[top_ratio["ratio"] >= r], races, base_roi)}
                         for r in RATIO_THRESHOLDS]
    # EV＋市場乖離: EV_projected 1位の馬が EV >= t かつ AI/市場比 >= r のときだけ
    top_ev = ex.ev_top1(table, p, "predicted_final_odds")
    out["ev_plus_ratio"] = [{"strategy": f"EV_projected1位 >= {t:.2f} かつ AI/市場比 >= {r:.2f}",
                             **_bet_rows(top_ev[(top_ev["ev"] >= t) & (top_ev["ratio"] >= r)], races, base_roi)}
                            for t in COMPOSITE_EV for r in RATIO_THRESHOLDS]
    return out


def divergence(part: pd.DataFrame, p: np.ndarray, p_market: np.ndarray) -> dict[str, list[dict[str, object]]]:
    y = part["target"].to_numpy(float)
    ratio = p / np.clip(p_market, 1e-9, 1)
    diff = (p - p_market) * 100
    odds = part["odds_10"].to_numpy(float)

    def row(mask: np.ndarray, label: str) -> dict[str, object]:
        if not mask.any():
            return {"band": label, "rows": 0}
        payout = float(part.loc[mask & (y == 1), "win_payout_yen"].fillna(0).sum())
        return {"band": label, "rows": int(mask.sum()), "mean_market_p": float(p_market[mask].mean()), "mean_ai_p": float(p[mask].mean()),
                "actual_win_rate": float(y[mask].mean()), "gap_ai_minus_actual": float(p[mask].mean() - y[mask].mean()),
                "mean_odds_10": float(np.nanmean(odds[mask])), "recovery_rate_pct": payout / (100 * mask.sum()) * 100}

    return {"ratio": [row((ratio >= lo) & (ratio < hi), label) for lo, hi, label in RATIO_BANDS],
            "diff_pt": [row((diff >= lo) & (diff < hi), label) for lo, hi, label in DIFF_BANDS]}


def drift(part: pd.DataFrame, p: np.ndarray) -> list[dict[str, object]]:
    y = part["target"].to_numpy(float)
    r = part["final_odds"].to_numpy(float) / part["odds_10"].to_numpy(float)
    rows = []
    for lo, hi, label in DRIFT_BANDS:
        m = (r >= lo) & (r < hi)
        if m.any():
            payout = float(part.loc[m & (y == 1), "win_payout_yen"].fillna(0).sum())
            rows.append({"band": label, "rows": int(m.sum()), "mean_ai_p": float(p[m].mean()), "actual_win_rate": float(y[m].mean()),
                         "recovery_rate_pct": payout / (100 * m.sum()) * 100, "mean_odds_10": float(part["odds_10"].to_numpy(float)[m].mean())})
    return rows


def interaction_proxy(contrib: np.ndarray, x: pd.DataFrame, a: str, b: str, bins: int = 5) -> float | None:
    """a の SHAP が、b の値によってどれだけ変わるか（a の値の分位ごとに、b の分位別の SHAP 平均のばらつきを平均）。0 に近いほど相互作用が弱い。"""
    if a not in x.columns or b not in x.columns:
        return None
    col = list(x.columns).index(a)
    frame = pd.DataFrame({"s": contrib[:, col], "a": pd.to_numeric(x[a], errors="coerce"), "b": pd.to_numeric(x[b], errors="coerce")}).dropna()
    if frame.empty:
        return None
    frame["qa"] = pd.qcut(frame["a"].rank(method="first"), bins, labels=False)
    frame["qb"] = pd.qcut(frame["b"].rank(method="first"), bins, labels=False)
    spread = frame.groupby(["qa", "qb"])["s"].mean().groupby(level=0).std()
    return float(spread.mean())


# ---- 本体 ------------------------------------------------------------------------------------------------------


def run(conn, *, params: dict[str, float], v4_meta: dict[str, object]) -> dict[str, object]:  # noqa: ANN001, C901
    started = time.perf_counter()
    to_date = str(conn.execute("SELECT MAX(ra.race_date) FROM jv_runner_results re JOIN jv_races ra ON ra.race_id = re.race_id").fetchone()[0])
    report: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "data_to": to_date,
                                 "baseline": "models/lgbm/baselines/v4-baseline.json", "validation_years": VALIDATION_YEARS,
                                 "notes": ["2025・2026年は参考評価だけ（選択に使わない）", "払戻は HR の実払戻金", "EV_actual_final は答え合わせ専用"]}
    log("材料と特徴量（v3 → v4 → v5）")
    source = load_feature_source_v2(conn, HISTORY_START, to_date)
    v4 = build_features_v4(source, v3=build_features_v3(source))
    v5 = build_features_v5(source, v4=v4)
    frame = prepare_model_dataset(source, v5, "2018-01-01", to_date).frame
    starts = pd.read_sql_query("SELECT race_id, start_time FROM jv_races WHERE race_date >= '2018-01-01'", conn, dtype="object")
    frame = frame.merge(starts, on="race_id", how="left")
    frame["post_time"] = frame["race_date"] + "T" + frame["start_time"].fillna("0000").str.zfill(4)
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
    frame["final_odds"] = pd.to_numeric(frame["final_win_odds"], errors="coerce")
    log(f"評価行 {len(frame):,}")

    v4s = list(get_feature_set("jv-features-v4s").feature_names)
    v4all = [s.name for s in FEATURE_SPECS_V4]
    groups = {g: [s.name for s in FEATURE_SPECS_V5 if s.group == g] for g in NEW_GROUPS_V5}

    # 1. 4グループ vs 7グループ（年ごと）
    log("4グループ版 vs 7グループ版（2022〜2024年）")
    report["v4_4groups_vs_7groups"] = {"4groups_v4s": walk_forward(frame, v4s, params), "7groups_v4all": walk_forward(frame, v4all, params)}

    # 2. v5 グループのアブレーション（2024年。2018〜2023年で学習）
    log("アブレーション（2024年）")
    abl = {"A_v4s": fit_eval(frame, v4s, params, 2023, 2024)}
    for g, names in groups.items():
        abl[f"+{g}"] = fit_eval(frame, v4s + names, params, 2023, 2024)
    abl["I_7groups"] = fit_eval(frame, v4all, params, 2023, 2024)
    base = abl["A_v4s"]
    kept = [g for g in groups if abl[f"+{g}"]["race_log_loss"] < base["race_log_loss"] and abl[f"+{g}"]["brier_score"] <= base["brier_score"] + 1e-6]
    new_all = [n for g in groups.values() for n in g]
    candidates = {"v4s+selected": v4s + [n for g in kept for n in groups[g]], "v4s+all_new": v4s + new_all, "7groups+all_new": v4all + new_all}
    wf = {name: walk_forward(frame, names, params) for name, names in candidates.items()}
    chosen_name = min(wf, key=lambda k: wf[k]["mean_race_log_loss"])
    report["ablation"] = {"rule": "単独追加は2024年でレース LogLoss が下がり Brier が悪化しないもの。最終の組み合わせは2022〜2024年の平均が最小のもの",
                          "results_2024": abl, "kept_groups": kept, "candidates_walk_forward": wf, "chosen": chosen_name}
    base_names = candidates[chosen_name]
    report["v4_vs_v5_base_walk_forward"] = {"v4_base_v4s": report["v4_4groups_vs_7groups"]["4groups_v4s"], "v5_base": wf[chosen_name]}
    log(f"基本の特徴量: {chosen_name}（{len(base_names)}個）")

    # 3. 基本の勝率（時系列 out-of-fold。2018年までは無し）: v4s と v5
    base_fs = {"v4": feature_set_of(v4s, "v4s"), "v5": feature_set_of(base_names, "v5")}
    alphas = {}
    for name, fs in base_fs.items():
        q = np.full(len(frame), np.nan)
        for year in range(2019, 2026):
            fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
            rows = frame["race_date"] >= f"{year}-01-01" if year == 2025 else frame["race_date"].str.startswith(str(year))
            q[rows.to_numpy()] = predict_q(fit_lgbm(fs, params, fit), fs, frame[rows])
        tr = frame["race_date"].between("2019-01-01", "2023-12-31").to_numpy()
        alphas[name] = fit_power_calibration(pd.DataFrame({"race_id": frame.loc[tr, "race_id"], "q": q[tr], "target": frame.loc[tr, "target"]})).alpha
        ok = ~np.isnan(q)
        p = np.full(len(q), np.nan)
        p[ok] = power_normalize(frame.loc[ok, "race_id"], q[ok], alphas[name])
        pp = np.clip(p, 1e-6, 1 - 1e-6)
        frame[f"base_logit_{name}"] = np.log(pp / (1 - pp))
        frame[f"base_p_{name}"] = p
        log(f"基本の勝率 {name} 完了")

    # 4. 市場の情報（時系列オッズのある年）
    part = frame[frame["race_date"] >= "2018-01-01"].copy()
    odds = reconstruct_slot_odds(conn, sorted(part["race_id"].unique().tolist()))
    odds["horse_number"] = odds["horse_number"].astype(str).str.zfill(2)
    part = part.merge(odds, on=["race_id", "horse_number"], how="left")
    complete = part[["odds_30", "odds_20", "odds_10"]].notna().all(axis=1).groupby(part["race_id"]).transform("all")
    part = part[complete & (part["final_odds"] > 0).groupby(part["race_id"]).transform("all") & part["base_p_v4"].notna()].reset_index(drop=True)
    market = fom.market_features(part)
    data = add_momentum(pd.concat([part, market.drop(columns=[c for c in market.columns if c in part.columns])], axis=1))
    report["races_with_slot_odds"] = {y: int(n) for y, n in data.drop_duplicates("race_id")["race_date"].str[:4].value_counts().sort_index().items()}
    odds_from = "2019-01-01" if report["races_with_slot_odds"].get("2019", 0) > 2000 else "2021-01-01"
    report["odds_train_from"] = odds_from
    train = data[data["race_date"].between(odds_from, "2023-12-31")].reset_index(drop=True)
    train_short = data[data["race_date"].between("2021-01-01", "2023-12-31")].reset_index(drop=True)
    valid = data[data["race_date"].between("2024-01-01", "2024-12-31")].reset_index(drop=True)
    tests = {"test2025": data[data["race_date"].str.startswith("2025")].reset_index(drop=True),
             "test2026": data[data["race_date"].str.startswith("2026")].reset_index(drop=True)}

    # 5. 最終オッズ（A log / B log_ratio / C ratio ＋ 分位点）
    log("最終オッズ（log / log_ratio / ratio / 分位点）")
    fo_models, fo_report = {}, {}
    for target in ("log", "log_ratio", "ratio"):
        model, loss = fom.fit_final_odds_v5(train, valid, target)
        fo_models[target] = model
        fo_report[target] = {"valid2024_log_mae": loss, "trees": model.trees}
    chosen_target = min(("log", "log_ratio"), key=lambda t: fo_report[t]["valid2024_log_mae"])
    median_model = fo_models[chosen_target]
    q50, _ = fom.fit_final_odds_v5(train, valid, "log_ratio", 0.5)
    q25, _ = fom.fit_final_odds_v5(train, valid, "log_ratio", 0.25)
    fo_report["chosen_point"] = chosen_target
    evaluation = {}
    for key, sub in {"valid2024": valid, **tests}.items():
        actual = sub["final_odds"].to_numpy(float)
        evaluation[key] = {
            **{t: {"metrics": fom.odds_metrics(actual, m.predict(sub)), "bands": final_bands(sub, m.predict(sub))} for t, m in fo_models.items()},
            "v4_log_baseline": None,
            "quantile50": {"metrics": fom.odds_metrics(actual, q50.predict(sub)), "bands": final_bands(sub, q50.predict(sub))},
            "quantile25_conservative": {"metrics": fom.odds_metrics(actual, q25.predict(sub)),
                                        "coverage_actual_ge_pred": float(np.mean(actual >= q25.predict(sub)))},
            "naive_10min": {"metrics": fom.odds_metrics(actual, sub["odds_10"].to_numpy(float)), "bands": final_bands(sub, sub["odds_10"].to_numpy(float))},
            "residual_log_ratio_quantiles": {str(q): float(np.quantile(np.log(actual / median_model.predict(sub)), q)) for q in (.05, .25, .5, .75, .95)},
        }
    fo_report["evaluation"] = evaluation
    report["final_odds"] = fo_report
    for sub in (train, train_short, valid, *tests.values()):
        sub["predicted_final_odds"] = median_model.predict(sub)
        sub["predicted_final_odds_conservative"] = np.minimum(q25.predict(sub), sub["predicted_final_odds"])

    # 6. 市場補正型の勝率（v4 方式 = v4s＋方式B、v5 = v5 基本＋方式B＋モメンタム）
    log("市場補正型の勝率（v4 方式 / v5）")
    v4_cats = base_fs["v4"].categorical
    v5_cats = base_fs["v5"].categorical
    win_v4, loss_v4 = ex.fit_win_model("residual", "10", train_short, valid, v4s, v4_cats, base_column="base_logit_v4")
    win_v5, loss_v5 = ex.fit_win_model("residual", "10", train, valid, base_names + list(MOMENTUM), v5_cats, base_column="base_logit_v5")
    win_v5_short, loss_v5_short = ex.fit_win_model("residual", "10", train_short, valid, base_names + list(MOMENTUM), v5_cats,
                                                   base_column="base_logit_v5")
    market_model, _ = ex.fit_win_model("market", "10", train, valid, [], ())
    report["win_models"] = {"v4_recipe_valid2024_race_log_loss": loss_v4, "v5_valid2024_race_log_loss": loss_v5,
                            "v5_short_train_valid2024_race_log_loss": loss_v5_short, "v5_trees": win_v5.trees, "v4_trees": win_v4.trees}
    win_eval = {}
    for key, sub in {"valid2024": valid, **tests}.items():
        pm = market_model.predict(sub)
        win_eval[key] = {name: {k: v for k, v in ex.prob_report(sub, m.predict(sub)).items() if k != "calibration"} | {"calibration": ex.prob_report(sub, m.predict(sub))["calibration"]}
                         for name, m in (("market", market_model), ("v4", win_v4), ("v5", win_v5))}
        win_eval[key]["base_v5_only"] = {k: v for k, v in ex.prob_report(sub, normalize(sub["race_id"], sub["base_p_v5"].to_numpy(float))).items()
                                         if k != "calibration"}
    report["win_eval"] = win_eval

    # 7. 年ごとの検証（各年を前年までで学習し直す）: 勝率・市場乖離・EV・複合戦略・2022年分析
    log("年ごとの検証（2022〜2024年）")
    walk: dict[str, object] = {}
    for year in VALIDATION_YEARS:
        ev_part = data[data["race_date"].str.startswith(str(year))].reset_index(drop=True)
        results = {}
        for label, start in (("long", odds_from), ("short", "2021-01-01")):
            fit_part = data[(data["race_date"] >= start) & (data["race_date"] < f"{year}-01-01")].reset_index(drop=True)
            if fit_part["race_id"].nunique() < 500:
                continue
            wm, _ = ex.fit_win_model("residual", "10", fit_part, ev_part, base_names + list(MOMENTUM), v5_cats, trees=win_v5.trees,
                                     base_column="base_logit_v5")
            wm.alpha = win_v5.alpha
            mm, _ = ex.fit_win_model("market", "10", fit_part, ev_part, [], ())
            y = fit_part["final_odds"]
            fm = refit_final(fit_part, median_model)
            fq = refit_final(fit_part, q25)
            sub = ev_part.copy()
            sub["predicted_final_odds"] = fm.predict(sub)
            sub["predicted_final_odds_conservative"] = np.minimum(fq.predict(sub), sub["predicted_final_odds"])
            p, pm = wm.predict(sub), mm.predict(sub)
            prob = ex.prob_report(sub, p)
            results[label] = {
                "train_races": int(fit_part["race_id"].nunique()), "train_rows": int(len(y)),
                "probability": {k: v for k, v in prob.items() if k != "calibration"},
                "market_only": {k: v for k, v in ex.prob_report(sub, pm).items() if k != "calibration"},
                "final_odds_log_mae": fom.odds_metrics(sub["final_odds"].to_numpy(float), sub["predicted_final_odds"].to_numpy(float))["log_mae"],
                "strategies": strategies(sub, p, pm), "divergence": divergence(sub, p, pm), "drift": drift(sub, p),
                "profile": {"mean_odds_10": float(sub["odds_10"].mean()), "share_favorite_under3": float((sub["odds_10"] < 3).mean()),
                            "mean_abs_log_drift": float(np.mean(np.abs(np.log(sub["final_odds"] / sub["odds_10"])))),
                            "field_size": float(sub.groupby("race_id").size().mean()),
                            "ev1_projected_mean_odds": float(ex.ev_top1(sub, p, "predicted_final_odds")["odds_10"].mean()),
                            "ev1_projected_share_20x": float((ex.ev_top1(sub, p, "predicted_final_odds")["odds_10"] >= 20).mean()),
                            "share_ev_projected_ge_1": float((p * sub["predicted_final_odds"] >= 1).mean())},
            }
        walk[str(year)] = results
    report["walk_forward"] = walk
    report["strategy_decision"] = decide(walk)

    # 8. 参考（2025・2026年）: 同じ分析（採否には使わない）
    log("参考評価（2025・2026年）")
    reference = {}
    for key, sub in tests.items():
        p, pm = win_v5.predict(sub), market_model.predict(sub)
        p4 = win_v4.predict(sub)
        reference[key] = {"strategies_v5": strategies(sub, p, pm), "strategies_v4": strategies(sub, p4, pm),
                          "divergence_v5": divergence(sub, p, pm), "drift_v5": drift(sub, p)}
    report["reference"] = reference

    # 9. 重要度・相互作用（v5 基本モデル・v5 勝率モデル）
    log("Feature Importance / SHAP / 相互作用")
    fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] <= "2024-12-31")].reset_index(drop=True)
    base_model = fit_lgbm(base_fs["v5"], params, fit)
    sample = frame[frame["race_date"].str.startswith("2024")].sample(30000, random_state=20260920)
    from keiba_ai.production_model_v2 import model_input

    x_base = base_model.named_steps["preprocess"].transform(model_input(sample, base_fs["v5"]))
    booster = base_model.named_steps["model"].booster_
    contrib = booster.predict(x_base, pred_contrib=True)[:, :-1]
    names = list(x_base.columns)
    imp = pd.DataFrame({"feature": names, "gain": booster.feature_importance("gain"), "split": booster.feature_importance("split"),
                        "mean_abs_shap": np.abs(contrib).mean(axis=0)})
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp["shap_share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    report["importance_base_v5"] = imp.sort_values("gain", ascending=False).to_dict(orient="records")
    pairs = [("early_speed_style_score", "pace_pressure"), ("horse_pace_fit", "early_speed_style_score"), ("style_front_share", "course_front_bias"),
             ("frame_number", "course_frame_win_bias"), ("carried_weight_change", "distance_m"), ("body_weight_change", "days_since_prev"),
             ("last5_speed_index_mean", "current_race_class"), ("horse_style_course_fit", "pace_pressure")]
    report["interaction_proxy_base_v5"] = {f"{a} × {b}": interaction_proxy(contrib, x_base, a, b) for a, b in pairs}
    report["importance_win_v5"] = ex.importance(win_v5.model, win_v5.features, valid, win_v5.design)[:50]
    xw = win_v5.design(valid.sample(min(30000, len(valid)), random_state=1))
    cw = win_v5.model.booster_.predict(xw, pred_contrib=True)[:, :-1]
    xw_market = xw.copy()
    report["interaction_proxy_win_v5"] = {"base_logit_v5 × rank_10min": interaction_proxy(cw, xw_market, "base_logit_v5", "rank_10min"),
                                          "base_logit_v5 × odds_momentum": interaction_proxy(cw, xw_market, "base_logit_v5", "odds_momentum")}
    # 運用用: 30分前・20分前（モメンタムは10分前のオッズを使うので入れない）
    win_models = {"10": win_v5}
    for slot in ("30", "20"):
        win_models[slot], loss = ex.fit_win_model("residual", slot, train, valid, base_names, v5_cats, base_column="base_logit_v5")
        report["win_models"][f"slot{slot}_valid2024_race_log_loss"] = loss
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["_artifacts"] = {"base_model": base_model, "base_alpha": alphas["v5"], "base_features": base_names, "win_models": win_models,
                            "final_odds_model": median_model, "final_odds_conservative": q25, "market_model": market_model,
                            "train": train, "valid": valid, "v5_cats": v5_cats}
    return report


def refit_final(fit_part: pd.DataFrame, reference: fom.FinalOddsModel) -> fom.FinalOddsModel:
    from lightgbm import LGBMRegressor

    objective = {"objective": "quantile", "alpha": reference.quantile} if reference.quantile is not None else {"objective": "regression"}
    model = LGBMRegressor(n_estimators=reference.trees, **objective, **fom.PARAMS)
    model.fit(fom.market_features(fit_part)[list(reference.features)], fom.target_values(fit_part, reference.target))
    return fom.FinalOddsModel(reference.target, model, reference.trees, reference.features, reference.quantile)


def decide(walk: dict[str, object]) -> dict[str, object]:
    """採否（事前に固定）: 3年すべてで回収率が「全レースEV1位（EV_projected）」を上回り、3年合計の購入が300以上。"""
    decision: dict[str, object] = {"rule": "2022・2023・2024年のすべてで基準（全レースEV1位）を上回り、3年合計の購入数が300以上（学習期間の長い版で判定）"}
    label = "long" if all("long" in walk[str(y)] for y in VALIDATION_YEARS) else "short"  # type: ignore[operator]
    for kind in ("EV_current", "EV_projected", "EV_conservative", "ratio_only", "ev_plus_ratio"):
        passed = []
        first = walk[str(VALIDATION_YEARS[0])][label]["strategies"][kind]  # type: ignore[index]
        for i, row in enumerate(first):
            if row["strategy"] == "全レースEV1位":
                continue
            per_year = [walk[str(y)][label]["strategies"][kind][i] for y in VALIDATION_YEARS]  # type: ignore[index]
            if all(r["vs_baseline_pt"] is not None and r["vs_baseline_pt"] > 0 for r in per_year) and sum(r["bet_races"] for r in per_year) >= 300:
                passed.append(row["strategy"])
        decision[kind] = passed or "採用できる条件なし"
    decision["judged_on"] = label
    return decision
