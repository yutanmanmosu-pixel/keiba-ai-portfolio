"""v6 の市場補正型勝率・最終オッズモデルと、EV方式（current / projected / conservative）の比較（evaluate-v6-market）。

**v5 の本番コード・本番モデル・保存済みの前向き予測は変更しない。** v6 は候補のまま。

作り方（v5 と同じ手順。基本の勝率だけ v6 の特徴量に差し替える）:
- 基本の勝率: v6 の採用特徴量で、年ごとの時系列 out-of-fold（各年をその年より前で学習）→ power 正規化。
- 市場補正型の勝率: 30分前・20分前・10分前それぞれについて「方式B（residual）」で学習し直す（v5 用モデルは流用しない）。
- 最終オッズ: 10分前を起点に log(最終 ÷ 10分前) を学習（v5 と同じ方式を v6 の材料で学習し直す）。

Primary EV の判定規則（**結果を見る前に固定**。2022〜2024年だけで決める）:
  EV1位＋閾値1.00 と EV1位＋閾値1.05 の両方について、次をすべて満たす方式を Primary にする。
  (a) 2022〜2024年の加重回収率（総払戻 ÷ 総投資）が相手より高い
  (b) 3年のうち2年以上で相手より回収率が高い
  (c) 3年合計の購入数が300以上
  (d) 最大連敗が相手の1.2倍を超えて悪化していない
  (e) 加重回収率の差が bootstrap の95%区間で0をまたがない（＝ノイズ範囲ではない）
  どちらの方式もこれを満たさないときは、現状維持（EV_projected を Primary のまま）とする。
  2025・2026年は決定に使わず、「決めた方式が未知の期間で崩れていないか」の確認だけに使う。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import final_odds_model as fom
from keiba_ai import v4_experiment as ex
from keiba_ai import v5_runner as v5r
from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_features import HISTORY_START, prepare_model_dataset
from keiba_ai.production_features_v6 import build_features_v6, load_feature_source_v6
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q
from keiba_ai.timepoint_odds_model import reconstruct_slot_odds

VALIDATION_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
EV_KINDS = (("EV_current", "odds_10"), ("EV_projected", "predicted_final_odds"), ("EV_conservative", "predicted_final_odds_conservative"))
THRESHOLDS = (1.00, 1.05)
SLOTS = ("30", "20", "10")
EV_BANDS = ((0, .8, "0.80未満"), (.8, .9, "0.80〜0.90"), (.9, 1.0, "0.90〜1.00"), (1.0, 1.05, "1.00〜1.05"),
            (1.05, 1.10, "1.05〜1.10"), (1.10, 1.20, "1.10〜1.20"), (1.20, np.inf, "1.20以上"))
BOOTSTRAP_SAMPLES = 2000
MIN_BETS_TOTAL = 300
MAX_STREAK_TOLERANCE = 1.2


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _bets(part: pd.DataFrame, p: np.ndarray, odds_column: str, threshold: float | None) -> pd.DataFrame:
    """各レースで EV1位の馬を選び、閾値以上のときだけ購入する（1レース最大1頭）。"""
    top = ex.ev_top1(part.assign(p=p), p, odds_column)
    return top if threshold is None else top[top["ev"] >= threshold]


def _summary(bets: pd.DataFrame, races: int) -> dict[str, object]:
    hits = bets["target"].to_numpy() == 1 if len(bets) else np.array([], dtype=bool)
    stake = 100 * len(bets)
    payout = float(bets.loc[hits, "win_payout_yen"].fillna(0).sum()) if len(bets) else 0.0
    return {"races": races, "bets": int(len(bets)), "skipped": races - int(len(bets)),
            "bet_rate": len(bets) / races if races else None, "hits": int(hits.sum()),
            "hit_rate": float(hits.mean()) if len(bets) else None, "stake_yen": stake, "payout_yen": payout,
            "profit_yen": payout - stake, "recovery_rate_pct": payout / stake * 100 if stake else None,
            "mean_odds_at_bet": float(bets["odds_10"].mean()) if len(bets) else None,
            "mean_ev": float(bets["ev"].mean()) if len(bets) else None,
            "max_losing_streak": ex._streak(hits) if len(bets) else 0}


def _weighted(rows: list[dict[str, object]]) -> dict[str, object]:
    """加重成績（総払戻 ÷ 総投資）。年別ROIの単純平均は使わない。"""
    stake = float(sum(r["stake_yen"] for r in rows))
    payout = float(sum(r["payout_yen"] for r in rows))
    bets = int(sum(r["bets"] for r in rows))
    hits = int(sum(r["hits"] for r in rows))
    return {"bets": bets, "hits": hits, "hit_rate": hits / bets if bets else None, "stake_yen": stake, "payout_yen": payout,
            "recovery_rate_pct": payout / stake * 100 if stake else None,
            "max_losing_streak": max((int(r["max_losing_streak"]) for r in rows), default=0)}


def _ev_bands(part: pd.DataFrame, p: np.ndarray, odds_column: str) -> list[dict[str, object]]:
    """EV の帯ごとの件数・平均予測EV・実現ROI・的中率（1頭ずつ買った場合）。"""
    ev = p * part[odds_column].to_numpy(float)
    y = part["target"].to_numpy()
    payout = part["win_payout_yen"].fillna(0).to_numpy(float)
    rows = []
    for lo, hi, label in EV_BANDS:
        mask = (ev >= lo) & (ev < hi) & ~np.isnan(ev)
        if mask.any():
            rows.append({"band": label, "rows": int(mask.sum()), "mean_predicted_ev": float(ev[mask].mean()),
                         "hit_rate": float((y[mask] == 1).mean()),
                         "recovery_rate_pct": float(payout[mask][y[mask] == 1].sum() / (100 * mask.sum()) * 100)})
    return rows


def _rank_rows(part: pd.DataFrame, p: np.ndarray, odds_column: str) -> list[dict[str, object]]:
    """EV順位1・2・3位の実現ROI（買い戦略は1位だけ。順位に情報があるかの確認用）。"""
    table = part.assign(p=p, ev=p * part[odds_column].to_numpy(float))
    table = table[table["ev"].notna()].sort_values(["race_id", "ev", "p"], ascending=[True, False, False])
    table["ev_rank"] = table.groupby("race_id").cumcount() + 1
    rows = []
    for rank in (1, 2, 3):
        sub = table[table["ev_rank"] == rank]
        if not sub.empty:
            hits = sub["target"].to_numpy() == 1
            payout = float(sub.loc[hits, "win_payout_yen"].fillna(0).sum())
            rows.append({"ev_rank": rank, "bets": int(len(sub)), "hit_rate": float(hits.mean()),
                         "recovery_rate_pct": payout / (100 * len(sub)) * 100, "mean_ev": float(sub["ev"].mean())})
    return rows


def _bootstrap_difference(a: pd.DataFrame, b: pd.DataFrame, samples: int = BOOTSTRAP_SAMPLES) -> dict[str, float] | None:
    """加重回収率の差（a − b）の bootstrap 95%区間。レース単位で再抽出する。"""
    if a.empty or b.empty:
        return None
    rng = np.random.default_rng(20260920)
    races = sorted(set(a["race_id"]) | set(b["race_id"]))
    index = {race: i for i, race in enumerate(races)}

    def stakes_payouts(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        stake = np.zeros(len(races))
        payout = np.zeros(len(races))
        for race, target, pay in zip(table["race_id"], table["target"], table["win_payout_yen"].fillna(0), strict=True):
            i = index[race]
            stake[i] += 100
            payout[i] += float(pay) if target == 1 else 0.0
        return stake, payout

    sa, pa = stakes_payouts(a)
    sb, pb = stakes_payouts(b)
    differences = []
    for _ in range(samples):
        pick = rng.integers(0, len(races), len(races))
        roi_a = pa[pick].sum() / sa[pick].sum() * 100 if sa[pick].sum() else np.nan
        roi_b = pb[pick].sum() / sb[pick].sum() * 100 if sb[pick].sum() else np.nan
        differences.append(roi_a - roi_b)
    values = np.array([d for d in differences if not np.isnan(d)])
    if values.size == 0:
        return None
    return {"mean_pt": float(values.mean()), "low_pt": float(np.quantile(values, 0.025)), "high_pt": float(np.quantile(values, 0.975)),
            "share_positive": float((values > 0).mean())}


def decide_primary(validation: dict[str, object], bets: dict[str, dict[str, pd.DataFrame]]) -> dict[str, object]:  # noqa: D401
    """2022〜2024年だけで Primary EV を決める（規則はモジュールの説明のとおり、結果を見る前に固定）。"""
    current, projected = "EV_current", "EV_projected"
    checks: dict[str, object] = {}
    passed = True
    for threshold in THRESHOLDS:
        key = f"{threshold:.2f}"
        rows_c = [validation[current][key]["years"][str(y)] for y in VALIDATION_YEARS]  # type: ignore[index]
        rows_p = [validation[projected][key]["years"][str(y)] for y in VALIDATION_YEARS]  # type: ignore[index]
        weighted_c, weighted_p = _weighted(rows_c), _weighted(rows_p)
        better_years = sum(1 for c, p in zip(rows_c, rows_p, strict=True)
                           if (c["recovery_rate_pct"] or 0) > (p["recovery_rate_pct"] or 0))
        boot = _bootstrap_difference(bets[current][key], bets[projected][key])
        streak_ok = weighted_c["max_losing_streak"] <= weighted_p["max_losing_streak"] * MAX_STREAK_TOLERANCE
        conditions = {
            "weighted_recovery_better": (weighted_c["recovery_rate_pct"] or 0) > (weighted_p["recovery_rate_pct"] or 0),
            "better_in_2_of_3_years": better_years >= 2,
            "enough_bets": weighted_c["bets"] >= MIN_BETS_TOTAL,
            "max_streak_not_worse": bool(streak_ok),
            "bootstrap_excludes_zero": bool(boot and boot["low_pt"] > 0),
        }
        checks[key] = {"current": weighted_c, "projected": weighted_p, "better_years_for_current": better_years,
                       "bootstrap_current_minus_projected": boot, "conditions": conditions}
        passed = passed and all(conditions.values())
    return {"rule": "2022〜2024年だけで判定（規則は実行前に固定）。両方の閾値で条件をすべて満たしたときだけ EV_current に変更する",
            "checks": checks, "primary": current if passed else projected,
            "changed_from_default": passed,
            "note": "2025・2026年は判定に使っていない"}


def prepare_frame(conn, *, params: dict[str, float], names: list[str], to_date: str, log_fn=log):  # noqa: ANN001, ANN201
    """v6 の特徴量を作り、年ごとの時系列 out-of-fold で基本の勝率（base_p_v6 / base_logit_v6）を入れた表を返す。

    v7（5分前）の評価でも同じ基本勝率を使うため、ここに切り出している。
    """
    from keiba_ai.v6_runner import feature_set_of as v6_feature_set_of

    log_fn("材料と特徴量（v6）")
    source = load_feature_source_v6(conn, HISTORY_START, to_date)
    features = build_features_v6(source)
    frame = prepare_model_dataset(source, features, "2018-01-01", to_date).frame
    starts = pd.read_sql_query("SELECT race_id, start_time FROM jv_races WHERE race_date >= '2018-01-01'", conn, dtype="object")
    frame = frame.merge(starts, on="race_id", how="left")
    frame["post_time"] = frame["race_date"] + "T" + frame["start_time"].fillna("0000").str.zfill(4)
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
    frame["final_odds"] = pd.to_numeric(frame["final_win_odds"], errors="coerce")
    fs = v6_feature_set_of(names, "jv-features-v6")
    log_fn(f"評価行 {len(frame):,}")
    log_fn("基本の勝率（年ごとの時系列 out-of-fold）")
    q = np.full(len(frame), np.nan)
    for year in range(2019, int(to_date[:4]) + 1):
        fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame["race_date"].str.startswith(str(year)).to_numpy()
        if not rows.any() or fit.empty:
            continue
        q[rows] = predict_q(fit_lgbm(fs, params, fit), fs, frame[rows])
        log_fn(f"  {year}年 完了")
    ok = ~np.isnan(q)
    train_mask = ok & frame["race_date"].between("2019-01-01", "2021-12-31").to_numpy()
    alpha = fit_power_calibration(pd.DataFrame({"race_id": frame.loc[train_mask, "race_id"], "q": q[train_mask],
                                                "target": frame.loc[train_mask, "target"]})).alpha
    p = np.full(len(frame), np.nan)
    p[ok] = power_normalize(frame.loc[ok, "race_id"], q[ok], alpha)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    frame["base_p_v6"] = p
    frame["base_logit_v6"] = np.log(clipped / (1 - clipped))
    return frame, fs, float(alpha)


def run(conn, *, params: dict[str, float], v6_meta: dict[str, object]) -> dict[str, object]:  # noqa: ANN001, C901
    started = time.perf_counter()
    to_date = str(conn.execute("SELECT MAX(ra.race_date) FROM jv_runner_results re JOIN jv_races ra ON ra.race_id = re.race_id").fetchone()[0])
    names = list(v6_meta["base_feature_names"])  # type: ignore[index]
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "data_to": to_date,
        "v6_candidate": v6_meta.get("version"), "base_feature_count": len(names),
        "validation_years": VALIDATION_YEARS, "reference_years": REFERENCE_YEARS,
        "primary_ev_rule": __doc__.split("Primary EV の判定規則")[1].strip() if __doc__ else "",
        "notes": ["2025・2026年は Primary EV の決定に使わない（参考のみ）", "本番は v5 のまま。v6 は候補",
                  "買い戦略は「EV順位1位」かつ「閾値以上」のときだけ1レース1頭100円"],
    }
    frame, fs, alpha = prepare_frame(conn, params=params, names=names, to_date=to_date)
    report["base_alpha"] = alpha

    log("時点オッズの復元と市場特徴量")
    part = frame[frame["race_date"] >= "2018-01-01"].copy()
    odds = reconstruct_slot_odds(conn, sorted(part["race_id"].unique().tolist()))
    odds["horse_number"] = odds["horse_number"].astype(str).str.zfill(2)
    part = part.merge(odds, on=["race_id", "horse_number"], how="left")
    complete = part[["odds_30", "odds_20", "odds_10"]].notna().all(axis=1).groupby(part["race_id"]).transform("all")
    part = part[complete & (part["final_odds"] > 0).groupby(part["race_id"]).transform("all") & part["base_p_v6"].notna()].reset_index(drop=True)
    market = fom.market_features(part)
    data = v5r.add_momentum(pd.concat([part, market.drop(columns=[c for c in market.columns if c in part.columns])], axis=1))
    report["races_with_slot_odds"] = {y: int(n) for y, n in data.drop_duplicates("race_id")["race_date"].str[:4].value_counts().sort_index().items()}
    odds_from = "2019-01-01" if report["races_with_slot_odds"].get("2019", 0) > 2000 else "2021-01-01"
    train = data[data["race_date"].between(odds_from, "2023-12-31")].reset_index(drop=True)
    valid = data[data["race_date"].between("2024-01-01", "2024-12-31")].reset_index(drop=True)
    tests = {str(year): data[data["race_date"].str.startswith(str(year))].reset_index(drop=True) for year in REFERENCE_YEARS}
    cats = fs.categorical

    log("最終オッズモデル（10分前起点。log / log_ratio / ratio）")
    fo_models, fo_report = {}, {}
    for target in ("log", "log_ratio", "ratio"):
        model, loss = fom.fit_final_odds_v5(train, valid, target)
        fo_models[target] = model
        fo_report[target] = {"valid2024_log_mae": loss, "trees": model.trees}
    chosen_target = min(("log", "log_ratio"), key=lambda t: fo_report[t]["valid2024_log_mae"])
    median_model = fo_models[chosen_target]
    q25, _ = fom.fit_final_odds_v5(train, valid, "log_ratio", 0.25)
    fo_report["chosen_point"] = chosen_target
    fo_report["valid2024"] = {name: fom.odds_metrics(valid["final_odds"].to_numpy(float), model.predict(valid))
                              for name, model in (("median", median_model), ("conservative_q25", q25))}
    fo_report["valid2024"]["naive_10min"] = fom.odds_metrics(valid["final_odds"].to_numpy(float), valid["odds_10"].to_numpy(float))
    report["final_odds"] = fo_report

    log("市場補正型の勝率（30分前・20分前・10分前。v6 の基本勝率を出発点に学習し直す）")
    win_models: dict[str, object] = {}
    win_report: dict[str, object] = {}
    for slot in SLOTS:
        model, loss = ex.fit_win_model("residual", slot, train, valid, names, cats, base_column="base_logit_v6")
        market_only, market_loss = ex.fit_win_model("market", slot, train, valid, [], ())
        win_models[slot] = model
        win_report[slot] = {"valid2024_race_log_loss": loss, "market_only_valid2024_race_log_loss": market_loss,
                            "trees": model.trees, "alpha": model.alpha,
                            "probability": {k: v for k, v in ex.prob_report(valid, model.predict(valid)).items() if k != "calibration"},
                            "market_copy_check": ex.market_copy_check(valid, model.predict(valid), market_only.predict(valid))}
        log(f"  {slot}分前 レースLogLoss {loss:.4f}（市場のみ {market_loss:.4f}）")
    report["win_models"] = win_report

    log("年ごとの検証（2022〜2024年）と参考（2025・2026年）")
    validation: dict[str, dict[str, object]] = {kind: {f"{t:.2f}": {"years": {}} for t in THRESHOLDS} for kind, _ in EV_KINDS}
    bets_by_kind: dict[str, dict[str, list[pd.DataFrame]]] = {kind: {f"{t:.2f}": [] for t in THRESHOLDS} for kind, _ in EV_KINDS}
    details: dict[str, object] = {}
    for year in (*VALIDATION_YEARS, *REFERENCE_YEARS):
        sub = data[data["race_date"].str.startswith(str(year))].reset_index(drop=True)
        if sub.empty:
            continue
        fit_part = data[(data["race_date"] >= odds_from) & (data["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        if fit_part["race_id"].nunique() < 500:
            continue
        wm, _ = ex.fit_win_model("residual", "10", fit_part, sub, names, cats, trees=win_models["10"].trees, base_column="base_logit_v6")
        wm.alpha = win_models["10"].alpha
        fm = v5r.refit_final(fit_part, median_model)
        fq = v5r.refit_final(fit_part, q25)
        sub["predicted_final_odds"] = fm.predict(sub)
        sub["predicted_final_odds_conservative"] = np.minimum(fq.predict(sub), sub["predicted_final_odds"])
        probability = wm.predict(sub)
        races = int(sub["race_id"].nunique())
        for kind, column in EV_KINDS:
            for threshold in THRESHOLDS:
                key = f"{threshold:.2f}"
                chosen = _bets(sub, probability, column, threshold)
                validation[kind][key]["years"][str(year)] = {"year": year, **_summary(chosen, races)}  # type: ignore[index]
                if year in VALIDATION_YEARS:
                    bets_by_kind[kind][key].append(chosen)
                else:
                    bets_by_kind[kind].setdefault(f"reference_{key}", []).append(chosen)
        details[str(year)] = {
            "races": races, "rows": int(len(sub)),
            "probability": {k: v for k, v in ex.prob_report(sub, probability).items() if k != "calibration"},
            "ev_bands_current": _ev_bands(sub, probability, "odds_10"),
            "ev_bands_projected": _ev_bands(sub, probability, "predicted_final_odds"),
            "ev_ranks_current": _rank_rows(sub, probability, "odds_10"),
            "ev_ranks_projected": _rank_rows(sub, probability, "predicted_final_odds"),
            "final_odds_log_mae": fom.odds_metrics(sub["final_odds"].to_numpy(float), sub["predicted_final_odds"].to_numpy(float))["log_mae"],
        }
        log(f"  {year}年 完了")
    report["by_year"] = details

    for kind, _column in EV_KINDS:
        for threshold in THRESHOLDS:
            key = f"{threshold:.2f}"
            years = validation[kind][key]["years"]  # type: ignore[index]
            rows_validation = [years[str(y)] for y in VALIDATION_YEARS if str(y) in years]
            rows_reference = [years[str(y)] for y in REFERENCE_YEARS if str(y) in years]
            validation[kind][key]["weighted_2022_2024"] = _weighted(rows_validation)  # type: ignore[index]
            validation[kind][key]["weighted_2025_2026"] = _weighted(rows_reference)  # type: ignore[index]
            validation[kind][key]["weighted_2022_2026"] = _weighted(rows_validation + rows_reference)  # type: ignore[index]
    report["ev_strategies"] = validation

    bets_for_decision = {kind: {f"{t:.2f}": pd.concat(bets_by_kind[kind][f"{t:.2f}"], ignore_index=True)
                                if bets_by_kind[kind][f"{t:.2f}"] else pd.DataFrame(columns=["race_id", "target", "win_payout_yen"])
                                for t in THRESHOLDS} for kind, _ in EV_KINDS}
    report["primary_ev"] = decide_primary(validation, bets_for_decision)
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["_artifacts"] = {"win_models": win_models, "final_odds_median": median_model, "final_odds_conservative": q25,
                            "base_alpha": float(alpha), "base_features": names, "chosen_final_target": chosen_target}
    return report
