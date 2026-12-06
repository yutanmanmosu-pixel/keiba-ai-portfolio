"""v4 候補の総合評価をまとめて実行する（evaluate-v4 コマンドから呼ぶ）。結果は読み取り専用の JSON に保存する。

実装順序（依頼の 2〜14）: baseline 固定 → 最終オッズ → 新特徴量 → アブレーション → 市場補正型勝率 → EV_current / EV_projected
→ EV1位＋見送り閾値 → 年別（ウォークフォワード）→ 参考（2025・2026年）。2025年・2026年の結果で何も選ばない。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai.feature_sets import KEY_COLUMNS, get_feature_set
from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_features import HISTORY_START, prepare_model_dataset
from keiba_ai.production_features_v3 import build_features_v3
from keiba_ai.production_features_v4 import build_features_v4
from keiba_ai.production_service_v2 import load_feature_source_v2
from keiba_ai.timepoint_odds_model import reconstruct_slot_odds
from keiba_ai import final_odds_model as fom
from keiba_ai import v4_experiment as ex

METHODS = ("market", "stage", "direct", "residual")
VALIDATION_YEARS = (2022, 2023, 2024)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def build_frame(conn, to_date: str) -> pd.DataFrame:  # noqa: ANN001
    source = load_feature_source_v2(conn, HISTORY_START, to_date)
    v3 = build_features_v3(source)
    v4 = build_features_v4(source, v3=v3)
    frame = prepare_model_dataset(source, v4, "2018-01-01", to_date).frame
    starts = pd.read_sql_query("SELECT race_id, start_time FROM jv_races WHERE race_date >= '2018-01-01'", conn, dtype="object")
    frame = frame.merge(starts, on="race_id", how="left")
    frame["post_time"] = frame["race_date"] + "T" + frame["start_time"].fillna("0000").str.zfill(4)
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
    frame["final_odds"] = pd.to_numeric(frame["final_win_odds"], errors="coerce")
    return frame.reset_index(drop=True)


def attach_market(frame: pd.DataFrame, conn) -> pd.DataFrame:  # noqa: ANN001
    """2021年以降の30/20/10分前オッズ（その時刻までに発表された最新）と、市場の特徴量。3時点すべてそろったレースだけ。"""
    part = frame[frame["race_date"] >= "2021-01-01"].copy()
    odds = reconstruct_slot_odds(conn, sorted(part["race_id"].unique().tolist()))
    odds["horse_number"] = odds["horse_number"].astype(str).str.zfill(2)
    part = part.merge(odds, on=["race_id", "horse_number"], how="left")
    complete = part[["odds_30", "odds_20", "odds_10"]].notna().all(axis=1).groupby(part["race_id"]).transform("all")
    part = part[complete & (part["final_odds"] > 0).groupby(part["race_id"]).transform("all")].reset_index(drop=True)
    market = fom.market_features(part)
    return pd.concat([part, market.drop(columns=[c for c in market.columns if c in part.columns])], axis=1)


def run(conn, *, v3_params: dict[str, float]) -> dict[str, object]:  # noqa: ANN001
    started = time.perf_counter()
    to_date = str(conn.execute("SELECT MAX(ra.race_date) FROM jv_runner_results re JOIN jv_races ra ON ra.race_id = re.race_id").fetchone()[0])
    report: dict[str, object] = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "data_to": to_date,
                                 "periods": ex.YEARS, "validation_years_for_thresholds": VALIDATION_YEARS,
                                 "notes": ["2025年・2026年は参考評価だけ（特徴量・パラメータ・方式・閾値の選択に使わない）",
                                           "払戻は HR の実払戻金。EV_actual_final は答え合わせ専用（運用では使えない）"]}
    log("材料と特徴量（v3・v4）を作成")
    frame = build_frame(conn, to_date)
    log(f"評価行 {len(frame):,}（{frame['race_date'].min()}〜{frame['race_date'].max()}）")

    # 1. 基本モデルのアブレーション（2024年で検証）
    log("アブレーション（2018〜2023年で学習 → 2024年）")
    abl = ex.ablation(frame, v3_params)
    report["ablation_base"] = abl
    selected = abl["selected_features"]
    base_sets = {"v3": ex.subset_feature_set(list(get_feature_set("jv-features-v3").feature_names), "v3")}
    if abl["kept_groups"]:
        base_sets["v4"] = ex.subset_feature_set(selected, "v4-selected")

    # 2. 基本の勝率（時系列 out-of-fold）。α は 2021〜2023年で決める
    base_alphas: dict[str, float] = {}
    for name, fs in base_sets.items():
        log(f"基本の勝率（{name}）の時系列 out-of-fold")
        q = ex.base_oof(frame, fs, v3_params)
        train_rows = frame["race_date"].between("2021-01-01", "2023-12-31").to_numpy()
        alpha = fit_power_calibration(pd.DataFrame({"race_id": frame.loc[train_rows, "race_id"], "q": q[train_rows],
                                                    "target": frame.loc[train_rows, "target"]})).alpha
        ok = ~np.isnan(q)
        p = np.full(len(q), np.nan)
        p[ok] = power_normalize(frame.loc[ok, "race_id"], q[ok], alpha)
        frame[f"base_p_{name}"] = p
        base_alphas[name] = alpha
    base_name = "v4" if "v4" in base_sets else "v3"
    report["base_choice"] = base_name

    # 3. 市場の情報（2021年〜）
    log("30/20/10分前オッズと市場の特徴量")
    data = attach_market(frame, conn)
    for name in base_sets:
        pp = np.clip(data[f"base_p_{name}"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        data[f"base_logit_{name}"] = np.log(pp / (1 - pp))
    report["races_with_slot_odds_and_final_odds"] = {y: int(n) for y, n in data.drop_duplicates("race_id")["race_date"].str[:4].value_counts().sort_index().items()}
    train, valid = data[ex.between(data, "train")].reset_index(drop=True), data[ex.between(data, "valid")].reset_index(drop=True)
    tests = {k: data[ex.between(data, k)].reset_index(drop=True) for k in ("test2025", "test2026")}

    # 4. 最終オッズ予測（raw と log を2024年で比べる）
    log("最終オッズ予測（raw / log）")
    choice = fom.choose_target(train, valid)
    final_model: fom.FinalOddsModel = choice.pop("model")  # type: ignore[assignment]
    fo_report: dict[str, object] = {**choice, "evaluation": {}}
    for key, part in {"valid2024": valid, **tests}.items():
        actual, pred, ref = part["final_odds"].to_numpy(float), final_model.predict(part), part["odds_10"].to_numpy(float)
        fo_report["evaluation"][key] = {"model": fom.odds_metrics(actual, pred), "naive_10min_odds": fom.odds_metrics(actual, ref),
                                        "bands": fom.band_metrics(actual, pred, ref)}
    report["final_odds_model"] = fo_report
    for part in (train, valid, *tests.values()):
        part["predicted_final_odds"] = final_model.predict(part)

    # 5. 勝率モデル（方式の比較。2024年で選ぶ）
    horse = list(base_sets[base_name].feature_names)
    categorical = base_sets[base_name].categorical
    win: dict[str, object] = {}
    models: dict[str, ex.WinModel] = {}
    for method in METHODS:
        for bname in (("v3", base_name) if base_name != "v3" and method == "stage" else (base_name,)):
            tag = f"{method}" if bname == base_name else f"{method}_v3base"
            log(f"勝率モデル {tag}")
            model, loss = ex.fit_win_model(method, "10", train, valid, horse, categorical, base_column=f"base_logit_{bname}")
            models[tag] = model
            win[tag] = {"valid2024_race_log_loss": loss, "trees": model.trees, "alpha": model.alpha,
                        "features": list(model.features)}
    candidates = [m for m in win if m != "market"]
    best = min(candidates, key=lambda m: win[m]["valid2024_race_log_loss"])
    win["chosen"] = best
    win["rule"] = "2024年（検証）のレース LogLoss が最小の方式（市場のみは比較用）"
    evaluation = {}
    for key, part in {"valid2024": valid, **tests}.items():
        p_market = models["market"].predict(part)
        rows = {}
        for tag, model in models.items():
            p = model.predict(part)
            rows[tag] = {**ex.prob_report(part, p), "market_copy_check": ex.market_copy_check(part, p, p_market)}
        p_base = part[f"base_p_{base_name}"].to_numpy(float)
        rows["base_only"] = ex.prob_report(part, normalize_base(part, p_base))
        evaluation[key] = rows
    win["evaluation"] = evaluation
    report["win_models_slot10"] = win
    chosen = models[best]

    # 6. EV（current / projected / actual_final）と EV1位＋見送り閾値
    log("EV と見送り閾値（2024・2025・2026）")
    ev_report: dict[str, object] = {}
    for key, part in {"valid2024": valid, **tests}.items():
        p = chosen.predict(part)
        part["ai_p"] = p
        ev_report[key] = {kind: ex.strategy_table(part, p, column) for kind, column in
                          (("EV_current", "odds_10"), ("EV_projected", "predicted_final_odds"), ("EV_actual_final", "final_odds"))}
        ev_report[key]["base_only_EV_current"] = ex.strategy_table(part, normalize_base(part, part[f"base_p_{base_name}"].to_numpy(float)), "odds_10")
        ev_report[key]["bands"] = {"chosen": ex.band_report(part, p, p * part["predicted_final_odds"].to_numpy(float)),
                                   "base_only": ex.band_report(part, normalize_base(part, part[f"base_p_{base_name}"].to_numpy(float)),
                                                               part[f"base_p_{base_name}"].to_numpy(float) * part["odds_10"].to_numpy(float))}
    report["ev_strategies"] = ev_report

    # 7. 年別（ウォークフォワード。各年を前年までで学習）— 閾値の採否はここだけで判断
    log("ウォークフォワード（2022・2023・2024）")
    walk: dict[str, object] = {}
    for year in VALIDATION_YEARS:
        fit_part = data[(data["race_date"] >= "2021-01-01") & (data["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        eval_part = data[data["race_date"].str.startswith(str(year))].reset_index(drop=True)
        wm, _ = ex.fit_win_model(chosen.method, "10", fit_part, eval_part, horse, categorical, trees=chosen.trees,
                                 base_column=f"base_logit_{base_name}" if "stage_v3base" not in best else "base_logit_v3")
        wm.alpha = chosen.alpha  # α は検証年の結果で合わせない（2024年に決めた値を使う）
        fm = _refit_final(fit_part, final_model)
        eval_part["predicted_final_odds"] = fm.predict(eval_part)
        p = wm.predict(eval_part)
        walk[str(year)] = {kind: ex.strategy_table(eval_part, p, column) for kind, column in
                           (("EV_current", "odds_10"), ("EV_projected", "predicted_final_odds"))}
        walk[str(year)]["probability"] = {k: v for k, v in ex.prob_report(eval_part, p).items() if k != "calibration"}
    report["walk_forward"] = walk
    report["threshold_decision"] = threshold_decision(walk)

    # 8. Feature Importance（採用した勝率モデル・基本モデル）
    log("Feature Importance / SHAP")
    report["importance_chosen_win_model"] = ex.importance(chosen.model, chosen.features, tests["test2026"] if len(tests["test2026"]) else valid,
                                                          chosen.design)[:40]
    # 9. 運用用: 基本モデル（2018〜2024年で学習。2025・2026年の評価と同じモデル）と、30分前・20分前の同じ方式の勝率モデル
    log("運用用のモデル（基本・30/20/10分前）")
    base_version = "jv-features-v4s" if base_name == "v4" else "jv-features-v3"
    base_fs = get_feature_set(base_version)
    base_fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] <= "2024-12-31")].reset_index(drop=True)
    base_model = ex.fit_lgbm(base_fs, v3_params, base_fit)
    win_models = {"10": chosen}
    for slot in ("30", "20"):
        win_models[slot], loss = ex.fit_win_model(chosen.method, slot, train, valid, horse, categorical,
                                                  base_column=f"base_logit_{base_name}")
        report["win_models_slot10"][f"slot{slot}_valid2024_race_log_loss"] = loss
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["_artifacts"] = {"final_odds_model": final_model, "win_models": win_models, "base_model": base_model,
                            "base_alpha": base_alphas[base_name], "base_feature_set": base_version, "base_params": v3_params,
                            "base_column": f"base_logit_{base_name}"}
    return report


def normalize_base(part: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    return ex.normalize(part["race_id"], p)


def _refit_final(fit_part: pd.DataFrame, reference: fom.FinalOddsModel) -> fom.FinalOddsModel:
    """ウォークフォワード用: 採用した目的変数・木の本数のまま、前年までのデータで学習し直す。"""
    from lightgbm import LGBMRegressor

    y = fit_part["final_odds"].to_numpy(float)
    model = LGBMRegressor(objective="regression", n_estimators=reference.trees, **fom.PARAMS)
    model.fit(fom.market_features(fit_part)[list(reference.features)], np.log(y) if reference.target == "log" else y)
    return fom.FinalOddsModel(reference.target, model, reference.trees, reference.features)


def threshold_decision(walk: dict[str, object]) -> dict[str, object]:
    """採否の規則（結果を見る前に固定）: 3つの検証年すべてで回収率が全レースEV1位を上回り、3年合計の購入が300以上の閾値だけ候補。"""
    decision: dict[str, object] = {"rule": "2022・2023・2024年のすべてで回収率が「全レースEV1位」を上回り、3年合計の購入数が300以上"}
    for kind in ("EV_current", "EV_projected"):
        passed = []
        for i, row in enumerate(walk[str(VALIDATION_YEARS[0])][kind]):  # type: ignore[index]
            if row["strategy"] == "全レースEV1位":
                continue
            per_year = [walk[str(y)][kind][i] for y in VALIDATION_YEARS]  # type: ignore[index]
            beats = all(r["recovery_rate_pct"] is not None and r["vs_baseline_pt"] is not None and r["vs_baseline_pt"] > 0 for r in per_year)
            if beats and sum(r["bet_races"] for r in per_year) >= 300:
                passed.append(row["strategy"])
        decision[kind] = passed or "採用できる閾値なし"
    return decision


__all__ = ["run", "KEY_COLUMNS"]
