"""過去の WIN5 の検証（evaluate-win5）: 8〜100点の各上限で、推定的中確率・実際の的中・平均点数を出す。

やり方:
- 対象は DB に入っている WIN5 の開催（jv_win5_races。WF レコードから取り込んだもの）。
- 予測は「その年より前のデータだけで学習した早期モデル」で行う（年ごとの walk-forward。未来のデータは使わない）。
- 特徴量は過去走だけから作る（当該レースの結果は使わない）ので、レース当日の情報は入らない。
- 買い目は win5.build_plan（AI勝率の上位から採用し、上限点数以内で推定的中確率が最大になる配分）。
- **買い目を評価するだけで、購入はしない。**
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_features import prepare_model_dataset
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q
from keiba_ai.production_service_v2 import load_feature_source_v2
from keiba_ai.win5 import LEGS, POINT_CHOICES, build_plan, confidence_inputs, fit_confidence
from keiba_ai.win5_model import early_feature_names, early_feature_set
from keiba_ai.win5_ev import SCORE_METHODS, LegMarket, build_ev_plan

CALIBRATION_YEARS = ("2019-01-01", "2021-12-31")
SELECTION_YEARS = ("2022", "2023", "2024")  # スコア方式の選択に使う年（2025・2026年は確認だけ）
COMPARE_POINTS = (8, 16, 32, 64, 100)  # モード比較で必ず出す点数


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def load_events(conn, from_date: str, to_date: str) -> pd.DataFrame:  # noqa: ANN001
    return pd.read_sql_query(
        "SELECT w.win5_id, w.leg, w.race_id, ra.race_date FROM jv_win5_races w JOIN jv_races ra ON ra.race_id = w.race_id"
        " WHERE ra.race_date BETWEEN ? AND ? ORDER BY ra.race_date, w.leg", conn, params=[from_date, to_date], dtype="object")


def run(conn, *, params: dict[str, float], from_date: str, to_date: str,  # noqa: ANN001
        methods: tuple[str, ...] = tuple(SCORE_METHODS), min_coverage: float = 0.30,
        hit_floor_ratio: float = 0.70) -> dict[str, object]:
    events = load_events(conn, from_date, to_date)
    if events.empty:
        return {"events": 0, "note": "DB に WIN5 の対象レースがありません（fetch-win5 / backfill-win5 で取り込んでください）。"}
    complete = events.groupby("win5_id")["leg"].nunique() == LEGS
    events = events[events["win5_id"].isin(complete[complete].index)].reset_index(drop=True)
    years = sorted({str(d)[:4] for d in events["race_date"]})
    log(f"WIN5 {events['win5_id'].nunique()}開催（{years[0]}〜{years[-1]}年）")

    log("材料と特徴量（v5 から馬体重を除いた早期モデル用）")
    source = load_feature_source_v2(conn, "2017-01-01", to_date)
    from keiba_ai.feature_sets import get_feature_set

    features = get_feature_set("jv-features-v5").build(source)
    frame = prepare_model_dataset(source, features, "2018-01-01", to_date).frame
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
    feature_set = early_feature_set(early_feature_names())

    probabilities: dict[str, pd.DataFrame] = {}
    for year in years:
        fit = frame[(frame["race_date"] >= "2018-01-01") & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame[frame["race_date"].str.startswith(year)].reset_index(drop=True)
        if len(fit) < 50000 or rows.empty:
            log(f"{year}年: 学習データ不足のため飛ばす（{len(fit)}行）")
            continue
        log(f"{year}年を {year}年より前のデータで予測（学習 {len(fit):,}行）")
        model = fit_lgbm(feature_set, params, fit)
        q = predict_q(model, feature_set, rows)
        calibration = fit_power_calibration(pd.DataFrame({
            "race_id": fit.loc[fit["race_date"].between(*CALIBRATION_YEARS), "race_id"],
            "q": predict_q(model, feature_set, fit[fit["race_date"].between(*CALIBRATION_YEARS)]),
            "target": fit.loc[fit["race_date"].between(*CALIBRATION_YEARS), "target"]}))
        rows["p"] = power_normalize(rows["race_id"], q, calibration.alpha)
        probabilities[year] = rows[["race_id", "horse_number", "p", "target"]]

    if not probabilities:
        return {"events": int(events["win5_id"].nunique()), "note": "学習に使える年がありませんでした。"}
    predicted = pd.concat(probabilities.values(), ignore_index=True)

    log("10分前の時点オッズを復元（期待値重視モードの「現在オッズ」の代わり）")
    from keiba_ai.timepoint_odds_model import reconstruct_slot_odds

    slot_odds = reconstruct_slot_odds(conn, sorted(events["race_id"].astype(str).unique().tolist()))
    if not slot_odds.empty:
        slot_odds["horse_number"] = slot_odds["horse_number"].astype(str).str.zfill(2)
    odds_lookup = {(str(r.race_id), str(r.horse_number)): float(r.odds_10)
                   for r in slot_odds.itertuples(index=False)} if not slot_odds.empty else {}

    # 開催ごとに、5レースの勝率と勝ち馬をそろえる
    plans: dict[int, list[dict[str, object]]] = {points: [] for points in POINT_CHOICES}
    confidence_rows: list[tuple[np.ndarray, int]] = []
    mode_rows: list[dict[str, object]] = []
    skipped = 0
    for win5_id, part in events.groupby("win5_id", sort=True):
        race_ids = part.sort_values("leg")["race_id"].astype(str).tolist()
        leg_probabilities, leg_numbers, winners = [], [], []
        ok = True
        for race_id in race_ids:
            rows = predicted[predicted["race_id"].astype(str) == race_id]
            if rows.empty or rows["p"].isna().any():
                ok = False
                break
            leg_probabilities.append(rows["p"].to_numpy(float))
            leg_numbers.append(rows["horse_number"].tolist())
            won = rows.loc[rows["target"] == 1, "horse_number"].tolist()
            winners.append(won[0] if won else None)
        if not ok or any(w is None for w in winners):
            skipped += 1
            continue
        for probabilities_, winner in zip(leg_probabilities, winners, strict=True):
            pass
        for probabilities_, numbers, winner in zip(leg_probabilities, leg_numbers, winners, strict=True):
            confidence_rows.append((probabilities_, int(numbers[int(np.argmax(probabilities_))] == winner)))
        for points in POINT_CHOICES:
            plan = build_plan(leg_probabilities, leg_numbers, points)
            hit_legs = sum(1 for leg, winner in zip(plan.legs, winners, strict=True) if winner in leg.horse_numbers)
            plans[points].append({"win5_id": win5_id, "used_points": plan.total_points, "hit_probability": plan.hit_probability,
                                  "hit_legs": hit_legs, "hit": int(hit_legs == LEGS),
                                  "mean_horses": float(np.mean(plan.counts))})

        # 期待値重視モード（その開催の10分前オッズを「現在オッズ」として使う）
        markets = []
        for index, (race_id, probabilities_, numbers) in enumerate(zip(race_ids, leg_probabilities, leg_numbers, strict=True), start=1):
            values = np.array([odds_lookup.get((race_id, number), np.nan) for number in numbers], dtype=float)
            markets.append(LegMarket(index, race_id, list(numbers), probabilities_, values, [], None))
        if all(market.has_odds for market in markets):
            year = str(part["race_date"].iloc[0])[:4]
            for method in methods:
                for points in COMPARE_POINTS:
                    try:
                        ev_plan = build_ev_plan(markets, points, method=method, min_coverage=min_coverage,
                                                hit_floor_ratio=hit_floor_ratio)
                    except ValueError:
                        continue
                    hit_legs_ev = sum(1 for leg, winner in zip(ev_plan["legs"], winners, strict=True)
                                      if winner in leg["horse_numbers"])
                    mode_rows.append({"win5_id": win5_id, "year": year, "method": method, "max_points": points,
                                      "used_points": ev_plan["total_points"], "hit_probability": ev_plan["hit_probability"],
                                      "hit_legs": hit_legs_ev, "hit": int(hit_legs_ev == LEGS),
                                      "mean_coverage": float(np.mean([leg["coverage"] for leg in ev_plan["legs"]])),
                                      "mean_ai_market_ratio": ev_plan["mean_ai_market_ratio"],
                                      "mean_ev_current": ev_plan["mean_ev_current"],
                                      "met_floor": bool(ev_plan["met_floor"])})

    rows_out = []
    for points in POINT_CHOICES:
        table = pd.DataFrame(plans[points])
        if table.empty:
            continue
        rows_out.append({"max_points": points, "events": int(len(table)), "mean_used_points": float(table["used_points"].mean()),
                         "hits": int(table["hit"].sum()), "actual_hit_rate": float(table["hit"].mean()),
                         "estimated_hit_rate": float(table["hit_probability"].mean()),
                         "mean_horses_per_leg": float(table["mean_horses"].mean()),
                         "mean_hit_legs": float(table["hit_legs"].mean())})

    confidence_report: dict[str, object] = {}
    if len(confidence_rows) >= 100:
        races = [row[0] for row in confidence_rows]
        won = np.array([row[1] for row in confidence_rows])
        model = fit_confidence(races, won, years=tuple(years))
        scores = np.array([model.score(p) for p in races])
        bands = []
        for lo, hi, label in ((0, 40, "0〜39（混戦）"), (40, 70, "40〜69（2頭中心）"), (70, 101, "70〜100（1強）")):
            mask = (scores >= lo) & (scores < hi)
            if mask.any():
                bands.append({"band": label, "legs": int(mask.sum()), "ai_top1_win_rate": float(won[mask].mean()),
                              "mean_entropy": float(np.mean([confidence_inputs(p)["entropy"] for p, m in zip(races, mask, strict=True) if m]))})
        confidence_report = {"legs": len(confidence_rows), "bands": bands,
                             "note": "WIN5 対象レースだけで見た自信度の校正（別に学習した本番の自信度とは分けて表示）"}

    mode_table = pd.DataFrame(mode_rows)
    mode_report: dict[str, object] = {}
    if not mode_table.empty:
        for scope, mask in (("selection_2022_2024", mode_table["year"].isin(SELECTION_YEARS)),
                            ("reference_2025_2026", ~mode_table["year"].isin(SELECTION_YEARS))):
            part_table = mode_table[mask]
            if part_table.empty:
                continue
            grouped = part_table.groupby(["method", "max_points"], sort=True)
            mode_report[scope] = [
                {"method": method, "max_points": int(points), "events": int(len(group)),
                 "mean_used_points": float(group["used_points"].mean()), "hits": int(group["hit"].sum()),
                 "actual_hit_rate": float(group["hit"].mean()), "estimated_hit_rate": float(group["hit_probability"].mean()),
                 "mean_coverage": float(group["mean_coverage"].mean()),
                 "mean_ai_market_ratio": float(group["mean_ai_market_ratio"].mean()),
                 "mean_ev_current": float(group["mean_ev_current"].mean()),
                 "met_floor_share": float(group["met_floor"].mean()), "mean_hit_legs": float(group["hit_legs"].mean())}
                for (method, points), group in grouped]
    return {"events": int(events["win5_id"].nunique()), "evaluated_events": int(len(plans[POINT_CHOICES[0]])), "skipped_events": skipped,
            "years": years, "point_plans": rows_out, "confidence": confidence_report,
            "mode_comparison": mode_report,
            "mode_comparison_note": "期待値重視は、その開催の10分前オッズを「現在オッズ」として使った再現。方式の選択は2022〜2024年だけで行う",
            "notes": ["各年は「その年より前」のデータだけで学習した早期モデルで予測（未来のデータを使っていない）",
                      "買い目の評価だけで、購入はしていない"]}
