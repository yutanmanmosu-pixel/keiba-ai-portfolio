"""v8（v7 ＋ 血統 ＋ 調教）の市場補正モデルを新しく学習して、v7 と比べる（evaluate-v8-market）。

**本番は v7 のまま。このコマンドはモデルを差し替えない。候補を作るだけ。**

やること:
1. v8 の基本勝率（base_p_v8 / base_logit_v8）を、年ごとの時系列 out-of-fold ＋ べき乗正規化で作る。
   比較のため、v7（187特徴量）の基本勝率も**同じ行・同じ手順で作り直す**（v7 の既存モデルは流用しない）。
2. 30/20/10/5分前の市場補正型（residual）勝率モデルを、v7・v8 それぞれで新しく学習する。
3. 最終オッズ予測（10分前起点・5分前起点、中央値と下側25%）も v8 用に学習する。
4. EV_current / EV_projected / EV_conservative を計算し、「EV1位 かつ EV ≥ 1.00 / 1.05」で比べる。
5. 2022〜2024年が判断の材料。2025・2026年は参考としてのみ出す。

未来情報の防止:
- 基本勝率はその年を学習に含まないモデルの出力（時系列 out-of-fold）。
- 各時点のオッズは「その時刻までに発表された最新」だけ（reconstruct_slot_odds）。
- 年ごとの評価では、その年より前だけで学習し直す。
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai import final_odds_model as fom
from keiba_ai import v4_experiment as ex
from keiba_ai import v6_market_runner as v6m
from keiba_ai import v7_runner as v7
from keiba_ai.metrics import probability_metrics
from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q
from keiba_ai.timepoint_odds_model import reconstruct_slot_odds
from keiba_ai.v8_pedigree_runner import feature_set_of

VALIDATION_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
SLOTS = ("30", "20", "10", "5")
# 年ごとに学習し直して EV まで見る時点（10分前と5分前。30/20分前は EV_current しか無いので主要な比較に使わない）
EV_SLOTS = ("10", "5")
# EV_projected の閾値の比較（買い方は同じ。閾値だけ変える）
EV_THRESHOLDS: tuple[float, ...] = (1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30)
CALIBRATION_YEARS = ("2019-01-01", "2021-12-31")  # 基本勝率のべき乗αを当てはめる期間（検証年より前）

# ---- 単勝オッズ上限（odds cap）粗探索（2026-09-26）: EV thresholdは固定し、オッズ上限だけを動かす -------------
WIN_ODDS_CAP_EV_THRESHOLD_FIXED = 1.00  # 現在の単勝EV戦略が使う数値しきい値として、損益分岐点を前提に固定（同時最適化はしない）
WIN_ODDS_CAP_CANDIDATES: dict[str, float | None] = {
    "A_no_cap": None, "B_le20x": 20.0, "C_le30x": 30.0, "D_le40x": 40.0, "E_le50x": 50.0,
}
WIN_ODDS_BANDS: tuple[tuple[str, float, float], ...] = (
    ("<=20", 0.0, 20.0), ("20-30", 20.0, 30.0), ("30-40", 30.0, 40.0), ("40-50", 40.0, 50.0), (">50", 50.0, float("inf")),
)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def add_base_probability(frame: pd.DataFrame, names: list[str], params: dict[str, float], suffix: str,
                         *, first_year: int = 2019) -> float:
    """年ごとの時系列 out-of-fold で基本勝率を入れる（base_p_{suffix} / base_logit_{suffix}）。α を返す。

    v6_market_runner.prepare_frame と同じ手順。違うのは特徴量の並びだけ。
    """
    fs = feature_set_of(names, f"tmp-{suffix}")
    last_year = int(str(frame["race_date"].max())[:4])
    q = np.full(len(frame), np.nan)
    for year in range(first_year, last_year + 1):
        fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame["race_date"].str.startswith(str(year)).to_numpy()
        if not rows.any() or fit.empty:
            continue
        q[rows] = predict_q(fit_lgbm(fs, params, fit), fs, frame[rows])
        log(f"  [{suffix}] {year}年 完了")
    ok = ~np.isnan(q)
    train_mask = ok & frame["race_date"].between(*CALIBRATION_YEARS).to_numpy()
    alpha = fit_power_calibration(pd.DataFrame({"race_id": frame.loc[train_mask, "race_id"], "q": q[train_mask],
                                                "target": frame.loc[train_mask, "target"]})).alpha
    p = np.full(len(frame), np.nan)
    p[ok] = power_normalize(frame.loc[ok, "race_id"], q[ok], alpha)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    frame[f"base_p_{suffix}"] = p
    frame[f"base_logit_{suffix}"] = np.log(clipped / (1 - clipped))
    return float(alpha)


def attach_race_times(frame: pd.DataFrame, conn) -> pd.DataFrame:  # noqa: ANN001
    """発走時刻と確定オッズの列を足す（キャッシュした表には入っていないため）。"""
    starts = pd.read_sql_query("SELECT race_id, start_time FROM jv_races WHERE race_date >= '2018-01-01'",
                               conn, dtype="object")
    out = frame.merge(starts, on="race_id", how="left")
    out["post_time"] = out["race_date"] + "T" + out["start_time"].fillna("0000").str.zfill(4)
    out["horse_number"] = out["horse_number"].astype(str).str.zfill(2)
    out["final_odds"] = pd.to_numeric(out["final_win_odds"], errors="coerce")
    return out


def build_market_frame(frame: pd.DataFrame, conn) -> pd.DataFrame:  # noqa: ANN001
    """30/20/10/5分前のオッズがすべて揃っているレースだけに絞り、市場特徴量を付けた表を返す。"""
    odds = reconstruct_slot_odds(conn, sorted(frame["race_id"].unique().tolist()), slots=SLOTS)
    if "odds_5" not in odds.columns or odds["odds_5"].notna().sum() == 0:
        raise ValueError("5分前のオッズが取り込まれていません（backfill-timeseries-odds --minutes 5 を先に実行してください）")
    odds["horse_number"] = odds["horse_number"].astype(str).str.zfill(2)
    part = frame.merge(odds, on=["race_id", "horse_number"], how="left")
    complete = part[[f"odds_{s}" for s in SLOTS]].notna().all(axis=1).groupby(part["race_id"]).transform("all")
    usable = complete & (part["final_odds"] > 0).groupby(part["race_id"]).transform("all")
    part = part[usable].reset_index(drop=True)
    market = v7.market_features_5(part)
    return v7.v5_add_momentum(pd.concat([part, market.drop(columns=[c for c in market.columns if c in part.columns])],
                                        axis=1))


def threshold_rows(sub: pd.DataFrame, p: np.ndarray, odds_column: str,
                   thresholds: tuple[float, ...] = EV_THRESHOLDS) -> dict[str, object]:
    """EV_projected の閾値を変えたときの成績（買い方は従来どおり）。

    各レースで EV_projected 1位の馬だけを見て、EV が閾値以上なら1点買い、未満なら見送る（1レース最大1頭）。
    的中の並び（hits）も返す。年をまたいだ最大連敗を後でつなげて数えるため。
    """
    races = int(sub["race_id"].nunique())
    out: dict[str, object] = {}
    for threshold in thresholds:
        bets = v6m._bets(sub, p, odds_column, threshold)
        summary = v6m._summary(bets, races)
        hits = (bets["target"].to_numpy() == 1) if len(bets) else np.array([], dtype=bool)
        order = bets["race_date"].to_numpy() if len(bets) and "race_date" in bets else np.array([])
        # 1点ごとの払戻（外れなら0）。外れ値依存の確認とレース単位 bootstrap に使う
        payouts = (np.where(hits, bets["win_payout_yen"].fillna(0).to_numpy(float), 0.0)
                   if len(bets) else np.array([], dtype=float))
        out[f"{threshold:.2f}"] = {**summary, "_hits": hits.tolist(), "_order": [str(d) for d in order],
                                   "_payouts": [float(v) for v in payouts]}
    return out


def odds_cap_rows(sub: pd.DataFrame, p: np.ndarray, odds_column: str,
                  caps: dict[str, float | None] = WIN_ODDS_CAP_CANDIDATES,
                  ev_threshold: float = WIN_ODDS_CAP_EV_THRESHOLD_FIXED) -> dict[str, object]:
    """単勝オッズ上限（odds cap）の粗探索（2026-09-26）: EV threshold は固定し、上限だけを動かす。

    各条件で、上限以下（かつオッズ>0）の馬に絞ってから、従来どおり EV1位・閾値以上だけ1点買いする
    （`_bets`/`ev_top1` 自体は変更しない。上限は「候補を絞ってから渡す」ことで実現する）。
    """
    races = int(sub["race_id"].nunique())
    out: dict[str, object] = {}
    for key, cap in caps.items():
        odds = sub[odds_column]
        eligible = (odds > 0) & (True if cap is None else odds <= cap)
        part = sub[eligible]
        p_part = p[eligible.to_numpy()]
        bets = v6m._bets(part, p_part, odds_column, ev_threshold)
        summary = v6m._summary(bets, races)
        hits = (bets["target"].to_numpy() == 1) if len(bets) else np.array([], dtype=bool)
        order = bets["race_date"].to_numpy() if len(bets) and "race_date" in bets else np.array([])
        payouts = (np.where(hits, bets["win_payout_yen"].fillna(0).to_numpy(float), 0.0)
                   if len(bets) else np.array([], dtype=float))
        out[key] = {"odds_cap": cap, "ev_threshold": ev_threshold, **summary, "_hits": hits.tolist(),
                   "_order": [str(d) for d in order], "_payouts": [float(v) for v in payouts]}
    return out


def odds_band_diagnostic_rows(sub: pd.DataFrame, p: np.ndarray, odds_column: str,
                              bands: tuple[tuple[str, float, float], ...] = WIN_ODDS_BANDS) -> list[dict[str, object]]:
    """predicted_final_odds帯ごとの診断（無条件のEV1位＝各レース1頭）。

    30倍超で何が起きているか（ROIだけの悪化か・calibration自体の崩れか・最終オッズ予測誤差の増加か）を
    切り分けるための材料をまとめて出す。"""
    top = ex.ev_top1(sub, p, odds_column)
    odds = top[odds_column].to_numpy(float)
    rows: list[dict[str, object]] = []
    for label, lo, hi in bands:
        mask = (odds > lo) & (odds <= hi)
        part = top[mask]
        row: dict[str, object] = {"band": label, "bets": int(len(part))}
        if len(part):
            y = part["target"].to_numpy()
            payout = part["win_payout_yen"].fillna(0).to_numpy(float)
            predicted_ev = part["ev"].to_numpy(float)
            realized_return = payout / 100.0
            metrics = probability_metrics(y, part["p"].to_numpy(float))
            has_final = part["final_odds"] > 0
            market_p = np.where(has_final, 1.0 / part["final_odds"], np.nan)
            log_mae_all = (np.log(part.loc[has_final, odds_column]) - np.log(part.loc[has_final, "final_odds"])).abs()
            hit_mask = y == 1
            winner_odds_error = (np.log(part.loc[hit_mask & has_final, odds_column])
                                 - np.log(part.loc[hit_mask & has_final, "final_odds"])).abs()
            row.update({
                "wins": int(y.sum()), "roi_pct": float(payout.sum() / (100 * len(part)) * 100),
                "ai_predicted_probability_mean": float(part["p"].mean()),
                "actual_win_rate": float(y.mean()),
                "calibration": {"log_loss": metrics["log_loss"], "brier_score": metrics["brier_score"]},
                "market_probability_mean": float(np.nanmean(market_p)) if has_final.any() else None,
                "probability_minus_market": (float(part["p"].mean()) - float(np.nanmean(market_p)))
                if has_final.any() else None,
                "ev_predicted_mean": float(predicted_ev.mean()),
                "realized_return_per_yen": float(realized_return.mean()),
                "actual_over_predicted_ev": (float(realized_return.mean()) / float(predicted_ev.mean()))
                if predicted_ev.mean() else None,
                "final_odds_prediction_log_mae": float(log_mae_all.mean()) if has_final.any() else None,
                "winner_only_odds_error_log_mae": float(winner_odds_error.mean()) if hit_mask.any() and has_final.any() else None,
            })
        rows.append(row)
    return rows


def outlier_sensitivity(payouts: list[float], drops: tuple[int, ...] = (1, 5, 10)) -> dict[str, object]:
    """高配当を上から何件か除いたときの回収率。少数の大穴に支えられていないかを見る。"""
    values = np.sort(np.asarray(payouts, dtype=float))[::-1]
    bets = len(values)
    stake = 100.0 * bets
    if not bets:
        return {}
    result: dict[str, object] = {
        "bets": bets, "recovery_rate_pct": float(values.sum() / stake * 100),
        "top10_payouts": [float(v) for v in values[:10] if v > 0],
    }
    for drop in drops:
        kept = values[drop:]
        kept_stake = 100.0 * len(kept)
        result[f"drop_top{drop}"] = (float(kept.sum() / kept_stake * 100) if kept_stake else None)
    return result


def bootstrap_difference(a_payouts: list[float], b_payouts: list[float], *, draws: int = 2000,
                         seed: int = 20260921) -> dict[str, object]:
    """レース単位の bootstrap で回収率と、その差の95%区間を出す。

    購入したレースは構成が違うので、それぞれの購入列を別々に再抽出する（対応のない比較）。
    購入数が少ない閾値ほど区間が広くなるので、幅も一緒に見る。
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(a_payouts, dtype=float)
    b = np.asarray(b_payouts, dtype=float)
    if not len(a) or not len(b):
        return {}

    def rates(values: np.ndarray) -> np.ndarray:
        picks = rng.integers(0, len(values), size=(draws, len(values)))
        return values[picks].mean(axis=1) / 100.0 * 100.0

    ra, rb = rates(a), rates(b)
    diff = ra - rb
    def ci(x: np.ndarray) -> list[float]:
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"a_bets": int(len(a)), "b_bets": int(len(b)),
            "a_recovery_pct": float(a.mean()), "a_ci": ci(ra),
            "b_recovery_pct": float(b.mean()), "b_ci": ci(rb),
            "diff_pct": float(a.mean() - b.mean()), "diff_ci": ci(diff),
            "diff_crosses_zero": bool(np.percentile(diff, 2.5) <= 0 <= np.percentile(diff, 97.5))}


def _combined(entries: list[dict[str, object]]) -> dict[str, object]:
    """複数年をまとめた成績。回収率は「払戻合計 ÷ 購入合計」、連敗は日付順につなげて数える。"""
    stake = float(sum(float(e["stake_yen"]) for e in entries))
    payout = float(sum(float(e["payout_yen"]) for e in entries))
    bets = int(sum(int(e["bets"]) for e in entries))
    hits = int(sum(int(e["hits"]) for e in entries))
    sequence: list[bool] = []
    for entry in entries:  # entries は年の古い順に渡す
        pairs = sorted(zip(entry.get("_order", []), entry.get("_hits", []), strict=True))  # type: ignore[arg-type]
        sequence.extend(bool(h) for _, h in pairs)
    return {"bets": bets, "hits": hits, "stake_yen": stake, "payout_yen": payout,
            "hit_rate": (hits / bets if bets else None),
            "recovery_rate_pct": (payout / stake * 100 if stake else None),
            "max_losing_streak": ex._streak(np.array(sequence, dtype=bool)) if sequence else 0}


def refit_final_5(fit_part: pd.DataFrame, reference: v7.FinalOdds5) -> v7.FinalOdds5:
    """5分前起点の最終オッズ予測を、木の本数を固定して学習し直す（早期打ち切りを使わない）。

    早期打ち切りには検証用データが要るが、それに**評価する年**を渡すと、その年の確定オッズが
    木の本数の決定に漏れる。本数は評価年より前の年で決め、ここでは固定して学習するだけにする。
    """
    from lightgbm import LGBMRegressor

    objective = ({"objective": "quantile", "alpha": reference.quantile} if reference.quantile is not None
                 else {"objective": "regression"})
    model = LGBMRegressor(n_estimators=reference.trees, **objective, **v7.FINAL_ODDS_PARAMS)
    x = v7.market_features_5(fit_part)[list(reference.features)]
    y = np.log(fit_part["final_odds"].to_numpy(float) / fit_part["odds_5"].to_numpy(float))
    model.fit(x, y)
    return v7.FinalOdds5(model, reference.trees, reference.features, reference.quantile)


def _ev_frame(sub: pd.DataFrame, median, conservative) -> pd.DataFrame:  # noqa: ANN001
    """予測最終オッズ（中央値・保守的）を入れた表。"""
    out = sub.copy()
    out["predicted_final_odds"] = median.predict(out)
    out["predicted_final_odds_conservative"] = np.minimum(conservative.predict(out), out["predicted_final_odds"])
    return out


def run(conn, *, params: dict[str, float], frame: pd.DataFrame, v7_names: list[str],  # noqa: ANN001, C901
        v8_names: list[str], ev_slots: tuple[str, ...] = EV_SLOTS,
        strict: bool = False) -> dict[str, object]:
    started = time.perf_counter()
    ex.MARKET_COLUMNS.setdefault("5", v7.MARKET_COLUMNS_5)  # この処理の中だけ5分前の市場列を使えるようにする
    report: dict[str, object] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "validation_years": VALIDATION_YEARS, "reference_years": REFERENCE_YEARS, "slots": list(SLOTS),
        "ev_slots": list(ev_slots), "v7_feature_count": len(v7_names), "v8_feature_count": len(v8_names),
        "notes": ["本番は v7 のまま。これは候補の研究",
                  "v7 の市場補正モデルは流用せず、同じ行・同じ手順で学習し直して比べる",
                  "2025・2026年は選択に使わない（参考のみ）",
                  "基本勝率はべき乗正規化つき（本番と同じ校正）"],
        "strict": strict,
        "strict_note": ("厳密版: 木の本数・べき乗αは評価年の1年前（tune年）だけで決め、評価年は学習にも調整にも使わない" if strict else
                        "従来版: 木の本数・αを2024年の検証で決め、各年の再学習でそれを流用している（2024年の評価には自年の情報が入る）"),
    }

    log("発走時刻・確定オッズを付ける")
    frame = attach_race_times(frame, conn)

    log("基本勝率（v7）")
    alpha7 = add_base_probability(frame, v7_names, params, "v7")
    log("基本勝率（v8: v7＋血統＋調教）")
    alpha8 = add_base_probability(frame, v8_names, params, "v8")
    report["base_alpha"] = {"v7": alpha7, "v8": alpha8}

    log("時点オッズの復元（30/20/10/5分前）")
    data = build_market_frame(frame, conn)
    data = data[data["base_p_v7"].notna() & data["base_p_v8"].notna()].reset_index(drop=True)
    report["races_with_all_slots"] = {y: int(n) for y, n in
                                      data.drop_duplicates("race_id")["race_date"].str[:4].value_counts().sort_index().items()}
    log(f"4時点そろったレース {data['race_id'].nunique():,} / 行 {len(data):,}")

    odds_from = "2019-01-01" if report["races_with_all_slots"].get("2019", 0) > 2000 else "2021-01-01"
    train = data[data["race_date"].between(odds_from, "2023-12-31")].reset_index(drop=True)
    valid = data[data["race_date"].between("2024-01-01", "2024-12-31")].reset_index(drop=True)
    report["fit_period"] = {"train_from": odds_from, "train_to": "2023-12-31", "valid": "2024"}
    fs8 = feature_set_of(v8_names, "tmp-v8")
    cats = fs8.categorical

    log("最終オッズ予測（v8 の行で学習: 10分前起点・5分前起点）")
    median_10, mae_10 = fom.fit_final_odds_v5(train, valid, "log_ratio")
    q25_10, _ = fom.fit_final_odds_v5(train, valid, "log_ratio", 0.25)
    median_5, mae_5 = v7.fit_final_odds_5(train, valid)
    q25_5, _ = v7.fit_final_odds_5(train, valid, 0.25)
    report["final_odds_log_mae_valid2024"] = {"from_10min": mae_10, "from_5min": mae_5}
    log(f"  log-MAE 10分前起点 {mae_10:.4f} / 5分前起点 {mae_5:.4f}")

    log("市場補正型の勝率モデル（v7・v8 × 30/20/10/5分前）を新しく学習")
    models: dict[str, dict[str, object]] = {"v7": {}, "v8": {}}
    win_summary: dict[str, object] = {}
    for arm, names, base_column in (("v7", v7_names, "base_logit_v7"), ("v8", v8_names, "base_logit_v8")):
        for slot in SLOTS:
            model, loss = ex.fit_win_model("residual", slot, train, valid, names, cats, base_column=base_column)
            models[arm][slot] = model
            probability = {k: v for k, v in ex.prob_report(valid, model.predict(valid)).items() if k != "calibration"}
            win_summary[f"{arm}_{slot}min"] = {"valid2024_race_log_loss": loss, "trees": model.trees,
                                               "alpha": model.alpha, "probability": probability}
            log(f"  {arm} {slot}分前: レースLogLoss {loss:.4f}（木 {model.trees}）")
    market_only = {slot: ex.fit_win_model("market", slot, train, valid, [], ())[1] for slot in SLOTS}
    win_summary["market_only"] = market_only
    win_summary["market_copy_check_v8_5min"] = ex.market_copy_check(
        valid, models["v8"]["5"].predict(valid), ex.fit_win_model("market", "5", train, valid, [], ())[0].predict(valid))
    report["win_models_valid2024"] = win_summary

    log("年ごとの比較（2022〜2024年の検証 ＋ 2025・2026年の参考）")
    by_year: dict[str, object] = {}
    for year in (*VALIDATION_YEARS, *REFERENCE_YEARS):
        sub = data[data["race_date"].str.startswith(str(year))].reset_index(drop=True)
        fit_part = data[(data["race_date"] >= odds_from) & (data["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        if sub.empty or fit_part["race_id"].nunique() < 500:
            continue
        year_report: dict[str, object] = {"races": int(sub["race_id"].nunique()), "rows": int(len(sub))}
        # 厳密版: 木の本数・べき乗αなどの「選ぶ」作業は、評価する年より前の年（tune）だけで行う。
        # 評価年のデータは学習にも調整にも一切使わない。
        tune_year = year - 1
        tune = data[data["race_date"].str.startswith(str(tune_year))].reset_index(drop=True) if strict else sub
        pre_tune = data[(data["race_date"] >= odds_from) & (data["race_date"] < f"{tune_year}-01-01")].reset_index(drop=True)
        if strict and (tune.empty or pre_tune["race_id"].nunique() < 500):
            log(f"  {year}年: 調整用の{tune_year}年が足りないので飛ばします")
            continue
        year_report["periods"] = {
            "train_from": odds_from, "train_to": f"{year - 1}-12-31",
            "tune_year": tune_year if strict else None,
            "validation_from": f"{year}-01-01", "validation_to": f"{year}-12-31",
            "train_races": int(fit_part["race_id"].nunique()), "train_rows": int(len(fit_part)),
            "validation_races": int(sub["race_id"].nunique()), "validation_rows": int(len(sub)),
        }
        assert fit_part["race_date"].max() < sub["race_date"].min(), "学習期間が評価期間に食い込んでいます"

        if strict:
            # 最終オッズ予測: 本数は tune 年で決め、評価年より前の全データで本数固定のまま学習し直す
            ref_m10, _ = fom.fit_final_odds_v5(pre_tune, tune, "log_ratio")
            ref_q10, _ = fom.fit_final_odds_v5(pre_tune, tune, "log_ratio", 0.25)
            ref_m5, _ = v7.fit_final_odds_5(pre_tune, tune)
            ref_q5, _ = v7.fit_final_odds_5(pre_tune, tune, 0.25)
            fm10, fq10 = v7._refit(fit_part, ref_m10), v7._refit(fit_part, ref_q10)
            fm5, fq5 = refit_final_5(fit_part, ref_m5), refit_final_5(fit_part, ref_q5)
        else:
            fm10 = v7._refit(fit_part, median_10)
            fq10 = v7._refit(fit_part, q25_10)
            fm5, _ = v7.fit_final_odds_5(fit_part, sub)
            fq5, _ = v7.fit_final_odds_5(fit_part, sub, 0.25)
        odds_models = {"10": (fm10, fq10, "odds_10min"), "5": (fm5, fq5, "odds_5min")}
        for arm, names, base_column in (("v7", v7_names, "base_logit_v7"), ("v8", v8_names, "base_logit_v8")):
            for slot in ev_slots:
                if strict:
                    # 本数と α を tune 年だけで決めてから、評価年より前の全データで学習し直す
                    tuned, _ = ex.fit_win_model("residual", slot, pre_tune, tune, names, cats, base_column=base_column)
                    model, _ = ex.fit_win_model("residual", slot, fit_part, tune, names, cats,
                                                trees=tuned.trees, base_column=base_column)
                    model.alpha = tuned.alpha
                else:
                    reference = models[arm][slot]
                    model, _ = ex.fit_win_model("residual", slot, fit_part, sub, names, cats,
                                                trees=reference.trees, base_column=base_column)
                    model.alpha = reference.alpha
                p = model.predict(sub)
                median_model, conservative_model, current_column = odds_models[slot]
                rows = _ev_frame(sub, median_model, conservative_model)
                year_report[f"{arm}_{slot}min"] = {
                    "probability": {k: v for k, v in ex.prob_report(sub, p).items() if k != "calibration"},
                    "strategies": v7._strategy_rows(rows, p, current_column),
                    # EV_projected の閾値を変えたときの成績（予測最終オッズで買う場合）
                    "ev_projected_thresholds": threshold_rows(rows, p, "predicted_final_odds"),
                    # オッズ上限（odds cap）の粗探索（2026-09-26）: EV thresholdは固定、上限だけ動かす
                    "odds_cap_conditions": odds_cap_rows(rows, p, "predicted_final_odds"),
                    "odds_band_diagnostic": odds_band_diagnostic_rows(rows, p, "predicted_final_odds"),
                }
        year_report["final_odds_log_mae"] = {
            "from_10min": fom.odds_metrics(sub["final_odds"].to_numpy(float), fm10.predict(sub))["log_mae"],
            "from_5min": fom.odds_metrics(sub["final_odds"].to_numpy(float), fm5.predict(sub))["log_mae"]}
        by_year[str(year)] = year_report
        log(f"  {year}年 完了")
    report["by_year"] = by_year
    report["validation_summary"] = summarize(by_year, VALIDATION_YEARS, ev_slots)
    report["reference_summary"] = summarize(by_year, REFERENCE_YEARS, ev_slots)
    report["ev_threshold_summary"] = {
        "thresholds": [f"{t:.2f}" for t in EV_THRESHOLDS],
        "validation": threshold_summary(by_year, VALIDATION_YEARS, ev_slots),
        "reference": threshold_summary(by_year, REFERENCE_YEARS, ev_slots),
        "note": "閾値の選択は 2022〜2024年だけで行う。2025・2026年は参考",
    }
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["_artifacts"] = {"win_models_v8": models["v8"], "final_odds_5": median_5,
                            "final_odds_5_conservative": q25_5, "final_odds_10": median_10,
                            "final_odds_10_conservative": q25_10, "base_alpha_v8": alpha8}
    return report


def threshold_summary(by_year: dict[str, object], wanted: tuple[int, ...],
                      ev_slots: tuple[str, ...]) -> dict[str, object]:
    """EV_projected の閾値ごとに、年をまたいでまとめた成績。"""
    keys = [str(y) for y in wanted if str(y) in by_year]
    out: dict[str, object] = {}
    for arm in ("v7", "v8"):
        for slot in ev_slots:
            name = f"{arm}_{slot}min"
            entries = [by_year[k][name] for k in keys if name in by_year[k]]  # type: ignore[index]
            if not entries:
                continue
            per_threshold: dict[str, object] = {}
            for threshold in EV_THRESHOLDS:
                label = f"{threshold:.2f}"
                rows = [e["ev_projected_thresholds"][label] for e in entries]  # type: ignore[index]
                payouts = [v for e in rows for v in e.get("_payouts", [])]  # type: ignore[union-attr]
                per_threshold[label] = {**_combined(rows), "outliers": outlier_sensitivity(payouts)}
            out[name] = per_threshold

    # v7 と v8 の差を、レース単位 bootstrap で確かめる（閾値ごと）
    bootstrap: dict[str, object] = {}
    for slot in ev_slots:
        for threshold in EV_THRESHOLDS:
            label = f"{threshold:.2f}"
            def payouts_of(arm: str, slot: str = slot, label: str = label) -> list[float]:
                name = f"{arm}_{slot}min"
                return [v for k in keys if name in by_year[k]  # type: ignore[operator]
                        for v in by_year[k][name]["ev_projected_thresholds"][label].get("_payouts", [])]  # type: ignore[index]
            v7p, v8p = payouts_of("v7"), payouts_of("v8")
            if v7p and v8p:
                bootstrap[f"{slot}min_{label}"] = bootstrap_difference(v7p, v8p)
    out["bootstrap_v7_minus_v8"] = bootstrap
    return out


def summarize(by_year: dict[str, object], wanted: tuple[int, ...], ev_slots: tuple[str, ...]) -> dict[str, object]:
    """検証年（または参考年）をまとめる。回収率は「払戻合計 ÷ 購入合計」で足し上げる（年ごとの平均にしない）。"""
    keys = [str(y) for y in wanted if str(y) in by_year]
    if not keys:
        return {}
    out: dict[str, object] = {"years": keys}
    for arm in ("v7", "v8"):
        for slot in ev_slots:
            name = f"{arm}_{slot}min"
            values = [by_year[k][name] for k in keys if name in by_year[k]]  # type: ignore[index]
            if not values:
                continue
            entry: dict[str, object] = {
                "mean_race_log_loss": float(np.mean([v["probability"]["race_log_loss"] for v in values])),
                "mean_brier_score": float(np.mean([v["probability"]["brier_score"] for v in values])),
                "mean_roc_auc": float(np.mean([v["probability"]["roc_auc"] for v in values])),
                "mean_calibration_error": float(np.mean([v["probability"]["calibration_error"] for v in values])),
            }
            for kind in ("EV_current", "EV_projected", "EV_conservative"):
                for threshold in ("1.00", "1.05"):
                    rows = [v["strategies"][kind][threshold] for v in values]
                    stake = sum(float(r.get("stake_yen") or 0) for r in rows)
                    payout = sum(float(r.get("payout_yen") or 0) for r in rows)
                    entry[f"{kind}_{threshold}"] = {
                        "bets": int(sum(int(r.get("bets") or 0) for r in rows)),
                        "hits": int(sum(int(r.get("hits") or 0) for r in rows)),
                        "stake_yen": stake, "payout_yen": payout,
                        "recovery_rate_pct": (float(payout / stake * 100) if stake else None),
                    }
            out[name] = entry
    return out
