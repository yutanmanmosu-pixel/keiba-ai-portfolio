"""時点別オッズモデルの学習・特徴量選択（2024年）と、2025年の最終テスト・単勝バックテスト。

時系列の分割（2025年は学習・特徴量選択・パラメータ選択・閾値選択に使わない）:
- 基本 LightGBM（v3）: 2018〜2022年で学習・2023年で設定を選択（学習済み）。2025年の予測は 2024年まで学習した運用モデル。
- 時点オッズの2段目: 学習 2021〜2023年 / 検証（特徴量・パラメータ・補正 α の選択）2024年 / 最終テスト 2025年。
  0B41 の時系列オッズは 2021年以降を取り込んだため、学習の開始は 2021年。
- 学習行の基本の勝率は、その行の年を学習に使っていない基本モデルの値（時系列 out-of-fold）:
  2021〜2023年 = その年より前（2018年〜前年）で学習した基本モデル、2024年 = 2023年まで学習した開発モデル、
  2025年 = 2024年まで学習した運用モデル。
- 時点オッズは「発走 − 30/20/10分 以前に発表された発走前の最新」だけ（確定オッズ・発走後の値は使わない）。

バックテスト: 10分前の予測（AI勝率 × 10分前オッズ = 期待値）で買う馬を決め、払戻は HR の実払戻金（jv_payouts）で精算する
（確定オッズから払戻を再計算しない）。1点100円。取消・除外（返還）の馬は予測の行に含まれない（出走予定馬だけ）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q

SPLIT = {"train_from": "2021-01-01", "train_to": "2023-12-31", "valid_from": "2024-01-01", "valid_to": "2024-12-31",
         "test_from": "2025-01-01", "test_to": "2025-12-31"}
STAKE = 100
EV_THRESHOLDS = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
PROBABILITY_BANDS = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0000001)
ODDS_BANDS = (1.0, 10.0, 20.0, 50.0, np.inf)

# 候補の特徴量（時点ごと）。基本の勝率とその時点のオッズは必須、それ以外は2024年の検証で外すかを決める。
REQUIRED: dict[str, tuple[str, ...]] = {
    "30": ("base_logit", "log_odds_30", "support_30"),
    "20": ("base_logit", "log_odds_20", "support_20"),
    "10": ("base_logit", "log_odds_10", "support_10"),
}
OPTIONAL_GROUPS: dict[str, dict[str, tuple[str, ...]]] = {
    "30": {},
    "20": {"odds_30": ("log_odds_30", "support_30"), "change_30_20": ("log_ratio_30_20", "abs_change_30_20")},
    "10": {"odds_30": ("log_odds_30", "support_30"), "odds_20": ("log_odds_20", "support_20"),
           "change_30_20": ("log_ratio_30_20", "abs_change_30_20"), "change_20_10": ("log_ratio_20_10", "abs_change_20_10"),
           "change_30_10": ("log_ratio_30_10", "abs_change_30_10")},
}
STAGE_PARAMS = {"num_leaves": 7, "min_child_samples": 500, "reg_lambda": 10.0, "learning_rate": 0.03}
STAGE_MAX_TREES = 1500
DROP_TOLERANCE = 1e-5  # 外しても2024年のレース Log Loss の悪化がこれ以下なら外す（単純な方を優先）


def slot_order(slot: str) -> tuple[str, ...]:
    return ("30", "20", "10")[: ("30", "20", "10").index(slot) + 1]


def stage_matrix(frame: pd.DataFrame, slot: str) -> pd.DataFrame:
    """frame: race_id, base_p, odds_30/20/10 → その時点までに使える全候補の特徴量（後の時点の列は作らない）。"""
    out = pd.DataFrame(index=frame.index)
    p = np.clip(frame["base_p"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    out["base_logit"] = np.log(p / (1 - p))
    available = slot_order(slot)
    for s in available:
        odds = frame[f"odds_{s}"].astype(float)
        out[f"log_odds_{s}"] = np.log(odds)
        inverse = 1 / odds
        out[f"support_{s}"] = inverse / inverse.groupby(frame["race_id"]).transform("sum")
    for a, b in (("30", "20"), ("20", "10"), ("30", "10")):
        if a in available and b in available:
            out[f"log_ratio_{a}_{b}"] = np.log(frame[f"odds_{b}"].astype(float) / frame[f"odds_{a}"].astype(float))
            out[f"abs_change_{a}_{b}"] = frame[f"odds_{b}"].astype(float) - frame[f"odds_{a}"].astype(float)
    return out


def _race_log_loss(race_ids: pd.Series, y: np.ndarray, p: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[y == 1], 1e-15, 1))))


def fit_stage(train: pd.DataFrame, valid: pd.DataFrame, slot: str, features: list[str]) -> tuple[object, int, float, float]:
    """LightGBM（小さい木）を学習し、2024年のレース Log Loss（q/Σq）で木の本数を選ぶ。返り値: (モデル, 本数, 2024年の損失, α)。"""
    import lightgbm as lgb
    from lightgbm import LGBMClassifier

    x_train, x_valid = stage_matrix(train, slot)[features], stage_matrix(valid, slot)[features]
    model = LGBMClassifier(objective="binary", n_estimators=STAGE_MAX_TREES, subsample=0.8, subsample_freq=1, random_state=20260919,
                           deterministic=True, force_row_wise=True, verbose=-1, **STAGE_PARAMS)
    y_valid = valid["target"].to_numpy()
    model.fit(x_train, train["target"].to_numpy(), eval_X=(x_valid,), eval_y=(y_valid,), eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    trained = int(model.booster_.current_iteration())
    best_k, best_loss = trained, np.inf
    for k in sorted({*range(25, trained + 1, 25), trained}):
        q = model.predict_proba(x_valid, num_iteration=k)[:, 1]
        loss = _race_log_loss(valid["race_id"], y_valid, q / pd.Series(q).groupby(valid["race_id"].to_numpy()).transform("sum").to_numpy())
        if loss < best_loss - 1e-12:
            best_k, best_loss = k, loss
    model.set_params(n_estimators=best_k)
    model.fit(x_train, train["target"].to_numpy())
    q_valid = model.predict_proba(x_valid)[:, 1]
    alpha = fit_power_calibration(pd.DataFrame({"race_id": valid["race_id"].to_numpy(), "q": q_valid,
                                                "target": y_valid})).alpha  # α は2024年で決める
    return model, best_k, best_loss, alpha


def select_stage_features(train: pd.DataFrame, valid: pd.DataFrame, slot: str) -> dict[str, object]:
    """全候補から始め、外しても2024年のレース Log Loss が悪化しない（DROP_TOLERANCE 以下）グループを1つずつ外す。"""
    groups = dict(OPTIONAL_GROUPS[slot])
    kept = list(groups)
    history = []

    def features_of(names: list[str]) -> list[str]:
        return [*REQUIRED[slot], *[f for g in names for f in groups[g]]]

    _, _, current, _ = fit_stage(train, valid, slot, features_of(kept))
    history.append({"features": features_of(kept), "valid_race_log_loss": current})
    improved = True
    while improved and kept:
        improved = False
        trials = []
        for group in kept:
            names = [g for g in kept if g != group]
            _, _, loss, _ = fit_stage(train, valid, slot, features_of(names))
            trials.append((loss, group))
        loss, group = min(trials)
        history.append({"tried_drops": [{"group": g, "valid_race_log_loss": v} for v, g in trials]})
        if loss <= current + DROP_TOLERANCE:
            kept.remove(group)
            current = min(current, loss)
            history.append({"dropped": group, "valid_race_log_loss": loss})
            improved = True
    return {"kept_groups": kept, "features": features_of(kept), "valid_race_log_loss": current, "history": history,
            "rule": f"全候補から始め、外しても2024年のレース Log Loss の悪化が {DROP_TOLERANCE} 以下のグループを1つずつ外す（2025年は使わない）"}


def predict_stage(model: object, alpha: float, frame: pd.DataFrame, slot: str, features: list[str]) -> np.ndarray:
    q = model.predict_proba(stage_matrix(frame, slot)[features])[:, 1]  # type: ignore[attr-defined]
    return power_normalize(frame["race_id"], q, alpha)


# ---- 基本モデルの時系列 out-of-fold の勝率 -------------------------------------------------------------------------


def base_oof_probabilities(frame: pd.DataFrame, params: dict[str, float], alpha: float, years: tuple[int, ...]) -> pd.Series:
    """各年を「2018年〜前年」で学習した基本モデルで予測した p（α は開発モデルの値）。frame は v3 特徴量と target を含む。"""
    from keiba_ai.feature_sets import get_feature_set

    feature_set = get_feature_set("jv-features-v3")
    result = pd.Series(np.nan, index=frame.index)
    for year in years:
        fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")]
        rows = frame[frame["race_date"].str.startswith(str(year))]
        if rows.empty:
            continue
        model = fit_lgbm(feature_set, params, fit.reset_index(drop=True))
        q = predict_q(model, feature_set, rows)
        result.loc[rows.index] = power_normalize(rows["race_id"], q, alpha)
    return result


# ---- バックテスト ---------------------------------------------------------------------------------------------


def _max_losing_streak(hits: np.ndarray) -> int:
    streak = worst = 0
    for hit in hits:
        streak = 0 if hit else streak + 1
        worst = max(worst, streak)
    return worst


def bet_summary(bets: pd.DataFrame) -> dict[str, object]:
    """bets: 1行1点（post_time 順に並べて連敗を数える）。払戻は win_payout_yen（100円あたりの実払戻）。"""
    bets = bets.sort_values(["post_time", "race_id", "horse_number"])
    hits = bets["target"].to_numpy() == 1
    stake = STAKE * len(bets)
    payout = float(bets.loc[hits, "win_payout_yen"].fillna(0).sum()) * STAKE / 100
    return {
        "bets": int(len(bets)), "hits": int(hits.sum()), "hit_rate": float(hits.mean()) if len(bets) else None,
        "stake_yen": int(stake), "payout_yen": payout, "recovery_rate_pct": payout / stake * 100 if stake else None,
        "mean_odds_at_bet": float(bets["odds_10"].mean()) if len(bets) else None,
        "max_losing_streak": _max_losing_streak(hits),
    }


def ev_table(frame: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    table = frame.assign(p=p, ev=p * frame["odds_10"].astype(float))
    table = table.sort_values(["race_id", "ev", "p", "horse_number"], ascending=[True, False, False, True])
    table["ev_rank"] = table.groupby("race_id").cumcount() + 1
    table.loc[table["odds_10"].isna(), ["ev", "ev_rank"]] = np.nan
    return table


def backtest(frame: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    table = ev_table(frame, p)
    usable = table[table["ev"].notna()]
    return {
        "by_ev_rank": {str(k): bet_summary(usable[usable["ev_rank"] == k]) for k in (1, 2, 3)},
        "by_ev_threshold": {f">{t:.1f}": bet_summary(usable[usable["ev"] > t]) for t in EV_THRESHOLDS},
    }


def calibration_bands(frame: pd.DataFrame, p: np.ndarray) -> list[dict[str, object]]:
    y = frame["target"].to_numpy(dtype=float)
    rows = []
    labels = ["0〜2%", "2〜5%", "5〜10%", "10〜15%", "15〜20%", "20〜30%", "30〜50%", "50%以上"]
    band = np.digitize(p, PROBABILITY_BANDS[1:-1], right=False)
    for i, label in enumerate(labels):
        mask = band == i
        if not mask.any():
            rows.append({"band": label, "rows": 0})
            continue
        mean_p, actual = float(p[mask].mean()), float(y[mask].mean())
        rows.append({"band": label, "rows": int(mask.sum()), "mean_ai_probability": mean_p, "actual_win_rate": actual,
                     "calibration_gap": mean_p - actual})
    return rows


def market_bands(frame: pd.DataFrame, p: np.ndarray) -> dict[str, list[dict[str, object]]]:
    """10分前オッズの人気順・オッズ帯ごとの 平均AI勝率・実勝率・回収率（その帯の全馬を1点ずつ買った場合）・平均期待値。"""
    table = ev_table(frame, p)
    table = table[table["odds_10"].notna()].copy()
    table["popularity_10"] = table.groupby("race_id")["odds_10"].rank(method="min")

    def summary(mask: pd.Series, label: str) -> dict[str, object]:
        part = table[mask]
        bets = bet_summary(part)
        return {"band": label, "rows": int(len(part)), "mean_ai_probability": float(part["p"].mean()),
                "actual_win_rate": float(part["target"].mean()), "recovery_rate_pct": bets["recovery_rate_pct"],
                "mean_ev": float(part["ev"].mean()), "mean_implied_probability_1_over_odds": float((1 / part["odds_10"]).mean())}

    popularity = [summary(table["popularity_10"] <= 3, "1〜3番人気"),
                  summary((table["popularity_10"] >= 4) & (table["popularity_10"] <= 6), "4〜6番人気"),
                  summary(table["popularity_10"] >= 7, "7番人気以下")]
    odds = [summary((table["odds_10"] >= lo) & (table["odds_10"] < hi), label) for lo, hi, label in
            ((0, 10, "10倍未満"), (10, 20, "10〜20倍"), (20, 50, "20〜50倍"), (50, np.inf, "50倍以上"))]
    return {"popularity": popularity, "odds": odds}


@dataclass
class SlotData:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


# ---- まとめて実行 ---------------------------------------------------------------------------------------------


def _prob_report(frame: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    from keiba_ai.lgbm_evaluation import model_report

    return model_report(frame.reset_index(drop=True), np.asarray(p, dtype=float))


def feature_group(name: str) -> str:
    if name.startswith("jockey") or name in ("apprentice_code", "flag_jockey_no_history"):
        return "騎手"
    if name.startswith(("track", "prev_track", "same_track", "heavy_track", "flag_track", "flag_no_track")):
        return "馬場"
    if name == "frame_number":
        return "枠"
    if name in ("distance_m", "prev_distance_diff"):
        return "距離"
    if name in ("career_starts", "prev_finish_ratio", "last3_finish_ratio_mean", "last3_valid_count", "days_since_prev",
                "prev_surface_changed", "prev_last3f_rank_ratio", "same_cond_starts", "same_cond_win_rate", "flag_no_history",
                "flag_prev_not_finished", "flag_prev_last3f_missing"):
        return "過去成績"
    if name.startswith(("log_odds", "support", "log_ratio", "abs_change")):
        return "オッズ"
    return "レース条件・馬の属性"


def feature_importance(bundle, frame: pd.DataFrame, *, sample: int = 30000, seed: int = 20260919) -> dict[str, object]:  # noqa: ANN001
    """基本 LightGBM の gain / split importance と、2025年の行での平均|SHAP|（LightGBM の pred_contrib）。"""
    from keiba_ai.production_model_v2 import model_input

    booster = bundle.model.named_steps["model"].booster_
    names = list(bundle.feature_set.categorical) + list(bundle.feature_set.numeric)
    rows = frame.sample(min(sample, len(frame)), random_state=seed)
    x = bundle.model.named_steps["preprocess"].transform(model_input(rows, bundle.feature_set))
    contrib = booster.predict(x, pred_contrib=True)[:, :-1]
    table = pd.DataFrame({"feature": names, "gain": booster.feature_importance(importance_type="gain"),
                          "split": booster.feature_importance(importance_type="split"),
                          "mean_abs_shap": np.abs(contrib).mean(axis=0)})
    table["gain_share"] = table["gain"] / table["gain"].sum()
    table["shap_share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    table["group"] = table["feature"].map(feature_group)
    grouped = table.groupby("group")[["gain_share", "shap_share"]].sum().sort_values("gain_share", ascending=False)
    return {
        "top30_gain": table.sort_values("gain", ascending=False).head(30).to_dict(orient="records"),
        "top30_split": table.sort_values("split", ascending=False).head(30).to_dict(orient="records"),
        "by_group": grouped.reset_index().to_dict(orient="records"),
        "shap_rows": int(len(rows)), "all": table.to_dict(orient="records"),
    }


def run_all(conn, *, dev_bundle, final_bundle) -> dict[str, object]:  # noqa: ANN001
    """学習（2021〜2023年）→ 検証（2024年）→ 最終テスト（2025年）。2025年は評価にだけ使う。"""
    from keiba_ai.lgbm_evaluation import build_evaluation_data, model_probabilities
    from keiba_ai.timepoint_odds_model import reconstruct_slot_odds

    data = build_evaluation_data(conn, to_date=SPLIT["test_to"])  # 2026年は読み込まない
    frame = data.frame[(data.frame["race_date"] >= SPLIT["train_from"]) & (data.frame["race_date"] <= SPLIT["test_to"])]
    frame = frame.reset_index(drop=True)
    starts = pd.read_sql_query("SELECT race_id, start_time FROM jv_races WHERE race_date BETWEEN ? AND ?", conn,
                               params=(SPLIT["train_from"], SPLIT["test_to"]), dtype="object")
    frame = frame.merge(starts, on="race_id", how="left")
    frame["post_time"] = frame["race_date"] + "T" + frame["start_time"].fillna("0000").str.zfill(4)
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)

    # 基本の勝率（その年を学習に使っていないモデル）。2021〜2023年は時系列 out-of-fold、2024年は開発モデル、2025年は運用モデル
    full = data.frame.reset_index(drop=True)
    params = dict(dev_bundle.metadata["params"])
    oof = base_oof_probabilities(full[full["race_date"] <= SPLIT["train_to"]].reset_index(drop=True), params,
                                 float(dev_bundle.calibration_alpha), (2021, 2022, 2023))
    oof_frame = full[full["race_date"] <= SPLIT["train_to"]].reset_index(drop=True).assign(base_p=oof.to_numpy())
    frame = frame.merge(oof_frame.loc[:, ["race_id", "horse_id", "base_p"]], on=["race_id", "horse_id"], how="left")
    valid_rows = frame["race_date"].between(SPLIT["valid_from"], SPLIT["valid_to"]).to_numpy()
    test_rows = frame["race_date"].between(SPLIT["test_from"], SPLIT["test_to"]).to_numpy()
    frame.loc[valid_rows, "base_p"] = model_probabilities(dev_bundle, frame[valid_rows])
    frame.loc[test_rows, "base_p"] = model_probabilities(final_bundle, frame[test_rows])

    odds = reconstruct_slot_odds(conn, sorted(frame["race_id"].unique().tolist()))
    odds["horse_number"] = odds["horse_number"].astype(str).str.zfill(2)
    frame = frame.merge(odds, on=["race_id", "horse_number"], how="left")
    report: dict[str, object] = {"split": SPLIT, "base_models": {"dev": dev_bundle.version, "final": final_bundle.version},
                                 "payout_note": "10分前の期待値で購入し、払戻は HR の実払戻金（jv_payouts）。1点100円。"}

    races = frame.drop_duplicates("race_id").set_index("race_id")["race_date"].str[:4]
    report["races_total"] = {y: int(n) for y, n in races.value_counts().sort_index().items()}
    coverage: dict[str, dict[str, int]] = {}
    for slot in ("30", "20", "10"):
        complete = frame.groupby("race_id")[f"odds_{slot}"].apply(lambda s: bool(s.notna().all()))
        coverage[slot] = {y: int(complete[races.index[races == y]].sum()) for y in sorted(races.unique())}
    report["races_with_complete_slot_odds"] = coverage

    test_all = frame[test_rows].reset_index(drop=True)
    report["base_2025_all_races"] = _prob_report(test_all, test_all["base_p"].to_numpy())

    stages: dict[str, object] = {}
    for slot in ("30", "20", "10"):
        needed = [f"odds_{s}" for s in slot_order(slot)]
        ok_race = frame[needed].notna().all(axis=1).groupby(frame["race_id"]).transform("all")
        part = frame[ok_race.to_numpy()]
        train = part[part["race_date"].between(SPLIT["train_from"], SPLIT["train_to"])].reset_index(drop=True)
        valid = part[part["race_date"].between(SPLIT["valid_from"], SPLIT["valid_to"])].reset_index(drop=True)
        test = part[part["race_date"].between(SPLIT["test_from"], SPLIT["test_to"])].reset_index(drop=True)
        selection = select_stage_features(train, valid, slot)
        features = list(selection["features"])  # type: ignore[arg-type]
        model, trees, valid_loss, alpha = fit_stage(train, valid, slot, features)
        p_stage = predict_stage(model, alpha, test, slot, features)
        p_base = test["base_p"].to_numpy(dtype=float)
        stages[slot] = {
            "races": {"train": int(train["race_id"].nunique()), "valid": int(valid["race_id"].nunique()),
                      "test": int(test["race_id"].nunique())},
            "selection": selection, "trees": trees, "alpha_from_2024": alpha,
            "valid_2024_race_log_loss_base": _race_log_loss(valid["race_id"], valid["target"].to_numpy(), valid["base_p"].to_numpy()),
            "valid_2024_race_log_loss_stage": valid_loss,
            "test_2025": {"A_base": _prob_report(test, p_base), "B_odds": _prob_report(test, p_stage)},
            "importance_gain": dict(zip(features, model.booster_.feature_importance(importance_type="gain").tolist(), strict=True)),  # type: ignore[attr-defined]
        }
        if slot == "10":
            stages[slot]["backtest_2025"] = {"A_base": backtest(test, p_base), "B_odds": backtest(test, p_stage)}
            stages[slot]["calibration_bands_2025"] = {"A_base": calibration_bands(test, p_base), "B_odds": calibration_bands(test, p_stage)}
            stages[slot]["market_bands_2025"] = {"A_base": market_bands(test, p_base), "B_odds": market_bands(test, p_stage)}
    report["stages"] = stages
    report["feature_importance_base_final"] = feature_importance(final_bundle, test_all)
    return report
