"""v9 shadow の forward 評価（読み取り専用）。**このモジュールは何も書き込まない**
（v9_shadow_predictions / v9_shadow_forward_runs / timepoint_* のいずれへも一切書かない）。

読むのは view `v9_shadow_prediction_results`（settle済み=結果が判明した行だけ）。5分前/10分前を必ず分けて比較する
（要件10）。モメンタム効果そのもの（steamed/unchanged/eased・2-3番人気帯）も別途確認できるようにするが、
**このモジュールの出力だけを根拠に本番の挙動を変えることは一切しない**（要件11・15。promotionの判断は別途）。

指標は研究（odds_momentum_driver）と同じ定義をそのまま再利用する（race_log_loss / race_brier /
calibration_error / bootstrap_ci）。ROI は参考値のみで、購入ルールではない。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from keiba_ai import db
from keiba_ai.odds_momentum_driver import bootstrap_ci, calibration_error, race_brier, race_log_loss

# steamed/unchanged/eased の閾値（固定。log_odds比で約±5%のオッズ変化に相当する、四捨五入した値。
# shadowデータを見てから決めたものではない。参照時点 - 30分前の水準（momentum_log_ratio_ref）に対して適用）
STEAM_THRESHOLD = 0.05


def load_settled(conn, *, slot: str | None = None, shadow_model_version: str | None = None) -> pd.DataFrame:  # noqa: ANN001
    """結果が判明した（precatual_win が NULL でない）shadow予測行だけを読む。"""
    sql = "SELECT * FROM v9_shadow_prediction_results WHERE actual_win IS NOT NULL"
    params: list[str] = []
    if slot is not None:
        sql += " AND slot = ?"
        params.append(slot)
    if shadow_model_version is not None:
        sql += " AND shadow_model_version = ?"
        params.append(shadow_model_version)
    return pd.read_sql_query(sql, conn, params=params)


def _market_probability(frame: pd.DataFrame) -> np.ndarray:
    inv = 1.0 / frame["current_odds"].to_numpy()
    share = pd.Series(inv).groupby(frame["race_id"].to_numpy()).transform(lambda s: s / s.sum())
    return share.to_numpy()


def win_probability_metrics(frame: pd.DataFrame) -> dict[str, object]:
    """要件10: Race LogLoss・Brier・calibration・AUC・市場比/v8比のΔ。"""
    race = frame["race_id"].to_numpy()
    target = frame["actual_win"].to_numpy(dtype=float)
    market = _market_probability(frame)

    # calibration_error の既定bins=20は、forward記録の初期（settle済みが数十行程度）だと空binだらけでNaNになる。
    # 1binあたり最低20行は入るように、データ量に応じてbinsを落とす（データが十分に増えれば自然に20へ戻る）。
    cal_bins = max(1, min(20, len(frame) // 20))

    def block(p: np.ndarray) -> dict[str, object]:
        ll, br = race_log_loss(race, p, target), race_brier(race, p, target)
        return {"races": int(frame["race_id"].nunique()), "rows": int(len(frame)), "race_logloss": float(ll.mean()),
               "race_brier": float(br.mean()), "calibration_error": calibration_error(p, target, bins=cal_bins),
               "auc": float(roc_auc_score(target, p)) if len(np.unique(target)) > 1 else None,
               "delta_vs_market": bootstrap_ci(ll - race_log_loss(race, market, target))}
        # delta_vs_v8 は呼び出し側（win_probability_metrics）で v8/v9 両方そろえてから付け足す

    v8_block, v9_block = block(frame["v8_probability"].to_numpy()), block(frame["v9_probability"].to_numpy())
    ll_v8 = race_log_loss(race, frame["v8_probability"].to_numpy(), target)
    ll_v9 = race_log_loss(race, frame["v9_probability"].to_numpy(), target)
    v9_block["delta_vs_v8"] = bootstrap_ci(ll_v9 - ll_v8)
    return {"v8": v8_block, "v9": v9_block}


def final_odds_metrics(frame: pd.DataFrame) -> dict[str, object]:
    """要件5/10: 予測最終オッズ（v8側=水準のみ・v9側=モメンタム対応）のlog MAE・MAE・オッズ帯別誤差・勝ち馬限定。"""
    actual = frame["actual_final_odds"].to_numpy(dtype=float)
    usable = np.isfinite(actual) & (actual > 0)
    out: dict[str, object] = {}
    for label, col in (("v8_baseline", "predicted_final_odds_v8"), ("v9_momentum", "predicted_final_odds_v9")):
        pred = frame[col].to_numpy(dtype=float)
        mask = usable & np.isfinite(pred)
        log_err = np.abs(np.log(pred[mask]) - np.log(actual[mask]))
        abs_err = np.abs(pred[mask] - actual[mask])
        bands = pd.cut(actual[mask], [0, 3, 6, 10, 20, 50, 10000], labels=["~3", "3-6", "6-10", "10-20", "20-50", "50+"])
        band_table = (pd.DataFrame({"band": bands, "log_err": log_err, "abs_err": abs_err})
                      .groupby("band", observed=True).agg(n=("log_err", "size"), mean_log_mae=("log_err", "mean"),
                                                           mean_abs_mae=("abs_err", "mean")))
        winners = frame.loc[mask & (frame["actual_win"] == 1)]
        out[label] = {"n": int(mask.sum()), "log_mae": float(log_err.mean()), "mae": float(abs_err.mean()),
                     "odds_band": {str(k): v for k, v in band_table.to_dict("index").items()},
                     "winners_only": {"n": int(len(winners)), "mean_actual_odds": float(winners["actual_final_odds"].mean()) if len(winners) else None,
                                     "mean_predicted_odds": float(winners[col].mean()) if len(winners) else None}}
    return out


def momentum_bucket_table(frame: pd.DataFrame) -> dict[str, object]:
    """要件11: steamed(売れた)/unchanged/eased(売れ残った)の3群でv8予測・v9予測・実勝率・市場確率を比較。
    2-3番人気帯は別途集計するが、**この結果だけで本番の挙動を変えることは現時点では一切しない**。"""
    market = _market_probability(frame)
    ratio = frame["momentum_log_ratio_ref"].to_numpy()
    bucket = np.where(ratio <= -STEAM_THRESHOLD, "steamed(売れた)", np.where(ratio >= STEAM_THRESHOLD, "eased(売れ残った)", "unchanged"))
    popularity_rank = frame.groupby("race_id")["current_odds"].rank(method="first").to_numpy()

    def table(mask: np.ndarray) -> list[dict[str, object]]:
        rows = []
        for label in ("steamed(売れた)", "unchanged", "eased(売れ残った)"):
            sub = mask & (bucket == label)
            n = int(sub.sum())
            if n == 0:
                rows.append({"bucket": label, "n": 0})
                continue
            rows.append({"bucket": label, "n": n, "actual_win_rate": float(frame.loc[sub, "actual_win"].mean()),
                        "mean_market_probability": float(market[sub].mean()), "mean_v8_probability": float(frame.loc[sub, "v8_probability"].mean()),
                        "mean_v9_probability": float(frame.loc[sub, "v9_probability"].mean())})
        return rows

    all_mask = np.ones(len(frame), dtype=bool)
    favorite_2_3_mask = (popularity_rank >= 2) & (popularity_rank <= 3)
    return {"all_runners": table(all_mask),
           "favorite_rank_2_to_3_only": {"note": "研究で効果が最も強かった帯。参考集計のみ。後からこの帯だけを本番採用することは現時点ではしない（要件11・15）。",
                                        "rows": table(favorite_2_3_mask)}}


def reference_roi(frame: pd.DataFrame) -> dict[str, object]:
    """参考値のみ。購入ルールではない（自動購入は一切ない）。レースごとの最上位1点（フラット買い）を、
    v8予測順で選んだ場合とv9予測順で選んだ場合とで比べる。"""
    out = {}
    for label, col in (("top_pick_by_v8", "v8_probability"), ("top_pick_by_v9", "v9_probability")):
        idx = frame.groupby("race_id")[col].idxmax()
        picks = frame.loc[idx]
        usable = picks["actual_final_odds"].notna()
        picks = picks[usable]
        if picks.empty:
            out[label] = {"n": 0}
            continue
        returns = picks["actual_win"].to_numpy() * picks["actual_final_odds"].to_numpy()
        out[label] = {"n": int(len(picks)), "hit_rate": float(picks["actual_win"].mean()),
                     "roi": float(returns.mean() - 1.0), "note": "参考値のみ。購入ルールではない。"}
    return out


def evaluate_slot(conn, slot: str) -> dict[str, object] | None:  # noqa: ANN001
    frame = load_settled(conn, slot=slot)
    if frame.empty:
        return None
    out: dict[str, object] = {"slot": slot, "shadow_model_versions": sorted(frame["shadow_model_version"].unique().tolist())}
    for version, sub in frame.groupby("shadow_model_version"):
        out[version] = {"win_probability": win_probability_metrics(sub), "final_odds": final_odds_metrics(sub),
                        "momentum_bucket": momentum_bucket_table(sub), "reference_roi_not_a_purchase_rule": reference_roi(sub)}
    return out


def run_report(conn, out_path: str | None = None) -> dict[str, object]:  # noqa: ANN001
    result = {slot: evaluate_slot(conn, slot) for slot in ("10", "5")}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v9 shadow のforward評価（読み取り専用・v8/v9比較。5分前/10分前は必ず分ける）")
    parser.add_argument("--db", default=str(db.DEFAULT_DB_PATH))
    parser.add_argument("--out", default="models/lgbm/evaluations/v9_shadow_forward_report.json")
    args = parser.parse_args(argv)
    with db.connect(args.db) as conn:
        result = run_report(conn, args.out)
    for slot, block in result.items():
        if block is None:
            print(f"{slot}分前: まだ結果が判明したshadow予測がありません。")
        else:
            print(f"{slot}分前: {block['shadow_model_versions']}")
    print(f"詳細: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
