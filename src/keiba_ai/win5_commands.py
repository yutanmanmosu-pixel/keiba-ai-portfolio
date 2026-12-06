"""WIN5 のコマンド: 早期モデルの学習（train-win5-early）・当日の買い目（predict-win5）・過去の検証（evaluate-win5）。

**自動投票・自動購入は実装していない。買い目を表示して保存するだけ。**
v5 の単勝運用（run-timepoints / forward-report）とは別の保存先で、v5 の本番コード・本番モデルは変更しない。
"""

from __future__ import annotations

import argparse
import json
import stat
from datetime import datetime
from pathlib import Path

from keiba_ai import db
from keiba_ai.errors import KeibaAIError
from keiba_ai.win5 import LEGS, POINT_CHOICES, ConfidenceModel, build_plan, check_points, compare_point_plans, plan_from_selection

WIN5_MODELS_DIR = Path("models") / "win5"


def _now() -> datetime:
    return datetime.now().astimezone()


def _date(text: str) -> str:
    if len(text) != 8 or not text.isdigit():
        raise KeibaAIError(f"日付は YYYYMMDD で指定してください（指定: {text}）")
    return f"{text[:4]}-{text[4:6]}-{text[6:]}"


def _write_read_only(path: Path, payload: object) -> None:
    if path.exists():
        raise KeibaAIError(f"すでにあります（上書きしません）: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    path.chmod(stat.S_IREAD)


def latest_model_dir(models_dir: Path) -> Path:
    candidates = sorted(p for p in models_dir.glob("win5-early-*") if (p / "metadata.json").is_file())
    if not candidates:
        raise KeibaAIError(f"WIN5 の早期モデルがありません。先に train-win5-early を実行してください（{models_dir}）。")
    return candidates[-1]


def load_model(models_dir: Path, version: str | None = None):  # noqa: ANN201
    import hashlib

    import joblib

    from keiba_ai.win5_model import win5_bundle

    directory = models_dir / version if version else latest_model_dir(models_dir)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    path = directory / "base_model.joblib"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != meta["sha256"]["base_model.joblib"]:
        raise KeibaAIError(f"WIN5 モデルのファイルが保存時と違います: {path}")
    bundle = win5_bundle(directory, meta, joblib.load(path))
    confidence = ConfidenceModel.from_json((directory / "confidence.json").read_text(encoding="utf-8"))
    return bundle, confidence, meta


# ---- 学習 ------------------------------------------------------------------------------------------------------


def cmd_train_win5_early(args: argparse.Namespace) -> int:
    import hashlib

    import joblib

    from keiba_ai.win5_model import train_early_model

    models_dir = Path(args.models_dir)
    baseline = json.loads((Path(args.lgbm_models_dir) / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        result = train_early_model(conn, params=baseline["base_params"])
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    directory = models_dir / f"win5-early-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    joblib.dump(result["model"], directory / "base_model.joblib")
    shas = {"base_model.joblib": hashlib.sha256((directory / "base_model.joblib").read_bytes()).hexdigest()}
    (directory / "confidence.json").write_text(result["confidence"].to_json(), encoding="utf-8")
    meta = {"version": f"win5-early-{stamp}", "created_at": _now().isoformat(timespec="seconds"),
            "feature_set_version": "jv-features-v5", "feature_names": result["feature_names"],
            "excluded_groups": ["body_weight"], "alpha": result["alpha"], "base_params": baseline["base_params"],
            "sha256": shas, "train_rows": result["train_rows"],
            "confidence_trained_races": result["confidence_races"],
            "note": "WIN5 早期予想用。馬体重・オッズを使わない。単勝の本番モデル（v5）とは別"}
    (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report = {"created_at": meta["created_at"], "model": meta["version"], "alpha": result["alpha"],
              "train_rows": result["train_rows"], "feature_count": len(result["feature_names"]),
              "metrics_by_year": result["metrics_by_year"], "confidence_bands": result["confidence_bands"],
              "notes": ["馬体重（当日発表）とオッズは使っていない", "2025・2026年は学習にも選択にも使っていない"]}
    _write_read_only(models_dir / "evaluations" / f"win5-early-{stamp}.json", report)
    print(f"保存: {directory}")
    for year, metrics in result["metrics_by_year"].items():
        print(f"  {year}年 レースLogLoss {metrics['race_log_loss']:.4f}  Brier {metrics['brier_score']:.5f}  AUC {metrics['roc_auc']:.4f}")
    print("  自信度の帯ごとのAI1位の実勝率:")
    for band in result["confidence_bands"]:
        print(f"    {band['band']:<7} {band['races']:>5}レース  実勝率 {band['ai_top1_win_rate']:.3f}  予測平均 {band['mean_ai_top1_probability']:.3f}")
    return 0


# ---- 当日の買い目 ------------------------------------------------------------------------------------------------


def win5_legs(conn, race_date: str) -> list[dict[str, object]]:  # noqa: ANN001
    """その日の WIN5 対象5レース（WF レコードから取り込んだもの）。"""
    rows = conn.execute(
        "SELECT w.leg, w.race_id, ra.place_name, ra.race_number, ra.race_name, ra.start_time"
        " FROM jv_win5_races w JOIN jv_races ra ON ra.race_id = w.race_id"
        " WHERE w.win5_id = ? ORDER BY w.leg", (race_date.replace("-", ""),)).fetchall()
    return [{"leg": r[0], "race_id": r[1], "place_name": r[2], "race_number": r[3], "race_name": r[4], "post_time": r[5]} for r in rows]


def _early_odds(conn, race_ids: list[str], as_of: str) -> dict[tuple[str, str], tuple[float, int | None]]:  # noqa: ANN001
    """予測時刻までに発表・取得されていた単勝オッズ（あれば表示に使う。予測には使わない）。"""
    if not race_ids:
        return {}
    placeholders = ",".join("?" for _ in race_ids)
    rows = conn.execute(
        f"SELECT race_id, horse_number, odds, popularity FROM odds_snapshots o WHERE bet_type = 'win' AND race_id IN ({placeholders})"
        "   AND official_timestamp <= ? AND fetched_at <= ? AND odds IS NOT NULL"
        "   AND official_timestamp = (SELECT MAX(official_timestamp) FROM odds_snapshots s WHERE s.race_id = o.race_id"
        "        AND s.bet_type = 'win' AND s.official_timestamp <= ? AND s.fetched_at <= ?)",
        [*race_ids, as_of, as_of, as_of, as_of]).fetchall()
    return {(str(r[0]), str(r[1])): (float(r[2]), r[3]) for r in rows}


def build_win5_view(conn, *, race_date: str, points: int, models_dir: Path, predicted_at: str | None = None,  # noqa: ANN001
                    race_ids: list[str] | None = None, selection: list[list[str]] | None = None) -> dict[str, object]:
    """WIN5 の買い目を作る（保存はしない）。勝率が主で、期待値は補助表示。"""
    import numpy as np

    from keiba_ai.win5_model import predict_legs

    check_points(points)
    stamp = predicted_at or db.now_iso()
    bundle, confidence, meta = load_model(models_dir)
    legs = win5_legs(conn, race_date)
    if race_ids:
        legs = [{"leg": i + 1, "race_id": r, "place_name": None, "race_number": None, "race_name": None, "post_time": None}
                for i, r in enumerate(race_ids)]
    if len(legs) != LEGS:
        raise KeibaAIError(f"{race_date} の WIN5 対象5レースが DB にありません（見つかったのは {len(legs)}レース）。"
                           " fetch-win5 で取り込むか、--races でレースIDを5つ指定してください。")
    table = predict_legs(conn, bundle, [str(leg["race_id"]) for leg in legs], stamp)
    if table.empty:
        raise KeibaAIError("対象レースの予測ができませんでした（出馬表が未取得か、馬番が未確定の可能性）。")
    odds = _early_odds(conn, [str(leg["race_id"]) for leg in legs], stamp)

    leg_probabilities, leg_numbers, leg_rows = [], [], []
    for leg in legs:
        part = table[table["race_id"].astype(str) == str(leg["race_id"])].sort_values("p", ascending=False).reset_index(drop=True)
        if part.empty:
            raise KeibaAIError(f"{leg['race_id']} の予測がありません。")
        probabilities = part["p"].to_numpy(float)
        numbers = [str(h).zfill(2) for h in part["horse_number"]]
        leg_probabilities.append(probabilities)
        leg_numbers.append(numbers)
        market_total = sum(1 / o[0] for key, o in odds.items() if key[0] == str(leg["race_id"]) and o[0] > 0)
        horses = []
        for rank, (number, probability, name) in enumerate(zip(numbers, probabilities, part["horse_name"], strict=True), start=1):
            value = odds.get((str(leg["race_id"]), number))
            market = (1 / value[0]) / market_total if value and value[0] > 0 and market_total > 0 else None
            horses.append({"horse_number": number, "horse_name": name, "win_probability": float(probability), "probability_rank": rank,
                           "early_odds": value[0] if value else None, "early_popularity": value[1] if value else None,
                           "market_probability": market, "ai_market_ratio": (float(probability) / market) if market else None,
                           "expected_value": float(probability) * value[0] if value else None})
        leg_rows.append({**leg, "runners": len(part), "horses": horses,
                         "confidence": confidence.score(probabilities), "confidence_label": confidence.label(probabilities),
                         "top1_probability": float(np.max(probabilities))})

    plan = (plan_from_selection(leg_probabilities, leg_numbers, selection, points) if selection
            else build_plan(leg_probabilities, leg_numbers, points))
    for leg_row, leg_plan in zip(leg_rows, plan.legs, strict=True):
        chosen = set(leg_plan.horse_numbers)
        for horse in leg_row["horses"]:  # type: ignore[union-attr]
            horse["selected"] = int(horse["horse_number"] in chosen)
        leg_row["coverage"] = leg_plan.coverage
        leg_row["selected_count"] = len(leg_plan.horse_numbers)
    return {"win5_id": race_date.replace("-", ""), "race_date": race_date, "predicted_at": stamp, "model": meta,
            "legs": leg_rows, "plan": plan, "plan_source": "manual" if selection else "auto",
            "point_plans": compare_point_plans(leg_probabilities, leg_numbers)}


def save_win5_prediction(conn, view: dict[str, object]) -> int:  # noqa: ANN001
    """買い目のスナップショットを保存する（追記のみ。発走後も書き換えない）。"""
    plan = view["plan"]
    meta = view["model"]
    with conn:
        cursor = conn.execute(
            "INSERT INTO win5_predictions (win5_id, race_date, predicted_at, model_version, model_sha256, feature_set_version,"
            " confidence_model, max_points, total_points, hit_probability, plan_source, history_through, note)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (view["win5_id"], view["race_date"], view["predicted_at"], meta["version"], meta["sha256"]["base_model.joblib"],
             meta["feature_set_version"], json.dumps({"trained_races": meta.get("confidence_trained_races")}, ensure_ascii=False),
             plan.max_points, plan.total_points, plan.hit_probability, view["plan_source"], view.get("history_through"),
             "WIN5 早期予想（馬体重・オッズを使わない）"))
        prediction_id = int(cursor.lastrowid)
        for leg in view["legs"]:  # type: ignore[union-attr]
            conn.execute(
                "INSERT INTO win5_prediction_legs (win5_prediction_id, leg, race_id, place_name, race_number, race_name, post_time,"
                " runners, confidence, confidence_label, top1_probability, coverage, selected_count)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (prediction_id, leg["leg"], leg["race_id"], leg.get("place_name"), leg.get("race_number"), leg.get("race_name"),
                 leg.get("post_time"), leg["runners"], leg["confidence"], leg["confidence_label"], leg["top1_probability"],
                 leg["coverage"], leg["selected_count"]))
            for horse in leg["horses"]:
                conn.execute(
                    "INSERT INTO win5_prediction_horses (win5_prediction_id, leg, race_id, horse_number, horse_name, win_probability,"
                    " probability_rank, selected, early_odds, early_popularity, market_probability, ai_market_ratio, expected_value)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (prediction_id, leg["leg"], leg["race_id"], horse["horse_number"], horse["horse_name"], horse["win_probability"],
                     horse["probability_rank"], horse["selected"], horse["early_odds"], horse["early_popularity"],
                     horse["market_probability"], horse["ai_market_ratio"], horse["expected_value"]))
    return prediction_id


def cmd_predict_win5(args: argparse.Namespace) -> int:
    race_date = _date(args.date)
    selection = None
    if args.select:
        selection = [[n.strip().zfill(2) for n in part.split(",") if n.strip()] for part in args.select.split("/")]
        if len(selection) != LEGS:
            raise KeibaAIError("--select は「1レース目/2レース目/…」を「/」で5つ、馬番は「,」で区切って指定してください。")
    with db.connect(args.db) as conn:
        view = build_win5_view(conn, race_date=race_date, points=args.points, models_dir=Path(args.models_dir),
                               race_ids=args.races.split(",") if args.races else None, selection=selection)
        plan = view["plan"]
        print(f"WIN5 {race_date}  {plan.max_points}点プラン（モデル {view['model']['version']}・予測時刻 {view['predicted_at']}）")
        for leg in view["legs"]:  # type: ignore[union-attr]
            head = f"Leg{leg['leg']} {leg.get('place_name') or ''}{leg.get('race_number') or ''}R {leg.get('race_name') or ''}".strip()
            print(f"\n{head}  発走 {leg.get('post_time') or '-'}")
            print(f"  自信度 {leg['confidence']}/100（{leg['confidence_label']}）  採用 {leg['selected_count']}頭"
                  f"  カバー率 {leg['coverage'] * 100:.1f}%")
            for horse in leg["horses"][:6]:
                mark = "◎" if horse["selected"] and horse["probability_rank"] == 1 else ("○" if horse["selected"] else "  ")
                odds = f"  早期オッズ {horse['early_odds']:.1f}" if horse["early_odds"] else ""
                ev = f"  単勝EV {horse['expected_value']:.2f}" if horse["expected_value"] else ""
                print(f"   {mark} {horse['horse_number']}番 {horse['horse_name']}  AI勝率 {horse['win_probability'] * 100:.1f}%{odds}{ev}")
        print(f"\n合計 {plan.total_points}点（上限 {plan.max_points}点）  推定的中確率 {plan.hit_probability * 100:.2f}%")
        print("  " + " / ".join(f"Leg{leg.leg}: {','.join(leg.horse_numbers)}" for leg in plan.legs))
        if args.compare:
            print("\n点数ごとの推定的中確率:")
            for row in view["point_plans"]:  # type: ignore[union-attr]
                gain = "" if row["gain_vs_previous"] is None else f"  （+{row['gain_vs_previous'] * 100:.2f}pt）"
                print(f"  上限{row['max_points']:>4}点: 実際 {row['used_points']:>3}点  推定的中確率 {row['hit_probability'] * 100:.2f}%{gain}")
        if args.save:
            prediction_id = save_win5_prediction(conn, view)
            print(f"\n保存しました（win5_predictions.win5_prediction_id = {prediction_id}）。発走後も書き換えません。")
        else:
            print("\n（保存していません。保存するには --save を付けてください。自動購入は行いません。）")
    return 0


def cmd_show_win5_plan(args: argparse.Namespace) -> int:
    import pandas as pd

    with db.connect(args.db) as conn:
        where, params = ("WHERE race_date = ?", [_date(args.date)]) if args.date else ("", [])
        rows = pd.read_sql_query(
            f"SELECT win5_prediction_id, race_date, predicted_at, model_version, max_points, total_points, hit_probability,"
            f" plan_source, settled_legs, hit_legs, win5_payout_yen FROM win5_prediction_results {where}"
            " ORDER BY race_date DESC, predicted_at DESC", conn, params=params)
        if rows.empty:
            print("保存された WIN5 の買い目がありません。")
            return 0
        for row in rows.itertuples(index=False):
            print(f"{row.race_date}  {row.max_points}点上限 → {row.total_points}点  推定的中確率 {row.hit_probability * 100:.2f}%"
                  f"  {row.plan_source}  予測 {row.predicted_at}")
            if row.settled_legs:
                print(f"    確定 {row.settled_legs}/5レース  的中 {row.hit_legs}/5レース"
                      f"{'  ★5レース的中' if row.hit_legs == LEGS else ''}"
                      f"{'' if row.win5_payout_yen is None else f'  WIN5払戻 {int(row.win5_payout_yen):,}円'}")
            legs = pd.read_sql_query(
                "SELECT leg, place_name, race_number, confidence, confidence_label, selected_count, coverage FROM win5_prediction_legs"
                " WHERE win5_prediction_id = ? ORDER BY leg", conn, params=[row.win5_prediction_id])
            for leg in legs.itertuples(index=False):
                chosen = pd.read_sql_query(
                    "SELECT horse_number FROM win5_prediction_horses WHERE win5_prediction_id = ? AND leg = ? AND selected = 1"
                    " ORDER BY probability_rank", conn, params=[row.win5_prediction_id, leg.leg])
                print(f"    Leg{leg.leg} {leg.place_name or ''}{leg.race_number or ''}R  自信度 {leg.confidence}/100"
                      f"（{leg.confidence_label}）  {','.join(chosen['horse_number'])}  カバー率 {leg.coverage * 100:.1f}%")
    return 0


def cmd_evaluate_win5(args: argparse.Namespace) -> int:
    """過去の WIN5 を、点数の上限ごとに検証する（評価だけ。購入はしない）。"""
    from keiba_ai import win5_backtest

    baseline = json.loads((Path(args.lgbm_models_dir) / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    with db.connect(args.db) as conn:
        report = win5_backtest.run(conn, params=baseline["base_params"], from_date=_date(args.from_date), to_date=_date(args.to_date))
    if not report.get("point_plans"):
        print(report.get("note", "検証できる WIN5 の開催がありませんでした。"))
        return 0
    print(f"WIN5 の検証: {report['evaluated_events']}開催（{report['years'][0]}〜{report['years'][-1]}年）"
          f"  対象外 {report['skipped_events']}開催")
    print("  上限  平均点数  平均採用頭数  5レース的中  実的中率  推定的中率")
    for row in report["point_plans"]:
        print(f"  {row['max_points']:>4}点  {row['mean_used_points']:>7.1f}  {row['mean_horses_per_leg']:>11.2f}"
              f"  {row['hits']:>10}  {row['actual_hit_rate'] * 100:>7.3f}%  {row['estimated_hit_rate'] * 100:>8.3f}%")
    for band in report.get("confidence", {}).get("bands", []):
        print(f"  自信度 {band['band']:<16} {band['legs']:>5}レース  AI1位の実勝率 {band['ai_top1_win_rate']:.3f}")
    stamp = f"{_now():%Y%m%d-%H%M%S}"
    _write_read_only(Path(args.models_dir) / "evaluations" / f"win5-backtest-{stamp}.json", report)
    print(f"保存（読み取り専用）: {Path(args.models_dir) / 'evaluations' / f'win5-backtest-{stamp}.json'}")
    return 0


# ---- 期待値重視モード（派生プラン。朝のスナップショットは読むだけ） ----------------------------------------------


def load_saved_legs(conn, race_date: str):  # noqa: ANN001, ANN201
    """その日の保存済み WIN5 予想（最新の1件）と、各レースの馬（朝のAI勝率つき）を読む。書き込みはしない。"""
    row = conn.execute(
        "SELECT win5_prediction_id, win5_id, race_date, predicted_at, model_version, max_points, total_points, hit_probability"
        " FROM win5_predictions WHERE race_date = ? ORDER BY predicted_at DESC, win5_prediction_id DESC LIMIT 1",
        (race_date,)).fetchone()
    if row is None:
        return None, []
    keys = ("win5_prediction_id", "win5_id", "race_date", "predicted_at", "model_version", "max_points", "total_points",
            "hit_probability")
    prediction = dict(zip(keys, row, strict=True))
    legs = []
    for leg_row in conn.execute(
            "SELECT leg, race_id, place_name, race_number, race_name, post_time, confidence, confidence_label"
            " FROM win5_prediction_legs WHERE win5_prediction_id = ? ORDER BY leg", (prediction["win5_prediction_id"],)):
        leg = dict(zip(("leg", "race_id", "place_name", "race_number", "race_name", "post_time", "confidence",
                        "confidence_label"), leg_row, strict=True))
        leg["horses"] = [dict(zip(("horse_number", "horse_name", "win_probability", "probability_rank", "selected"),
                                  horse, strict=True))
                         for horse in conn.execute(
                             "SELECT horse_number, horse_name, win_probability, probability_rank, selected"
                             " FROM win5_prediction_horses WHERE win5_prediction_id = ? AND leg = ? ORDER BY probability_rank",
                             (prediction["win5_prediction_id"], leg["leg"]))]
        legs.append(leg)
    return prediction, legs


def cmd_win5_ev(args: argparse.Namespace) -> int:
    """勝率重視（朝のまま）と期待値重視（現在オッズ）の買い目を並べて表示する。保存済み予想は変更しない。"""
    import numpy as np

    from keiba_ai import win5_ev

    race_date = _date(args.date)
    check_points(args.points)
    settings = win5_ev.load_settings()
    method = args.method or settings["method"]
    min_coverage = settings["min_coverage"] if args.min_coverage is None else args.min_coverage
    hit_floor = settings["hit_floor_ratio"] if args.hit_floor is None else args.hit_floor
    with db.connect(args.db) as conn:
        prediction, legs = load_saved_legs(conn, race_date)
        if prediction is None:
            print(f"{race_date} の保存済み WIN5 予想がありません（先に predict-win5 --save を実行してください）。")
            return 0
        odds = win5_ev.load_current_odds(conn, [str(leg["race_id"]) for leg in legs], as_of=args.as_of)
    markets = win5_ev.leg_markets(legs, odds)
    missing = [market.leg for market in markets if not market.has_odds]
    print(f"WIN5 {race_date}  {args.points}点  モデル {prediction['model_version']}  朝の予測 {prediction['predicted_at']}")
    baseline = build_plan([m.win_probabilities for m in markets], [m.horse_numbers for m in markets], args.points)
    print(f"\n■ {win5_ev.PROBABILITY_MODE_LABEL}")
    print("  " + " / ".join(f"Leg{leg.leg}: {','.join(str(int(n)) for n in leg.horse_numbers)}" for leg in baseline.legs))
    print(f"  合計 {baseline.total_points}点  推定的中確率 {baseline.hit_probability * 100:.2f}%")
    if missing:
        print(f"\n■ {win5_ev.EV_MODE_LABEL}: {win5_ev.NO_ODDS_MESSAGE}（現在オッズが無いLeg {missing}）")
        return 0
    comparison = win5_ev.compare_modes(markets, args.points, method=method, min_coverage=min_coverage, hit_floor_ratio=hit_floor)
    plan = comparison["ev_mode"]
    print(f"\n■ {win5_ev.EV_MODE_LABEL}  方式 {plan['method']}"
          f"（coverage下限 {plan['min_coverage']:.0%}・的中確率の下限 勝率重視の{plan['hit_floor_ratio']:.0%}）")
    print("  " + " / ".join(f"Leg{leg['leg']}: {','.join(str(int(n)) for n in leg['horse_numbers'])}" for leg in plan["legs"]))
    print(f"  合計 {plan['total_points']}点  推定的中確率 {plan['hit_probability'] * 100:.2f}%"
          f"（勝率重視 {plan['baseline_hit_probability'] * 100:.2f}%  差 {plan['hit_probability_difference_pt']:+.2f}pt）")
    print(f"  採用馬の平均AI/市場比 {plan['mean_ai_market_ratio']:.2f}  平均EV(単勝市場基準) {plan['mean_ev_current']:.2f}"
          f"  市場より高く評価した馬 {plan['horses_above_market']}頭")
    if comparison["changed_legs"]:
        print("  買い目が変わったLeg: " + " / ".join(
            f"Leg{c['leg']} {','.join(str(int(n)) for n in c['probability_mode'])}"
            f" → {','.join(str(int(n)) for n in c['ev_mode'])}" for c in comparison["changed_legs"]))
    else:
        print("  買い目が変わったLegはありません。")
    for market, leg, leg_plan in zip(markets, legs, plan["legs"], strict=True):
        chosen = set(leg_plan["horse_numbers"])
        head = f"Leg{market.leg} {leg.get('place_name') or ''}{leg.get('race_number') or ''}R {leg.get('race_name') or ''}".strip()
        print(f"\n{head}  自信度 {leg['confidence']}/100（{leg['confidence_label']}）  オッズ {leg_plan['odds_as_of'] or '-'} 時点")
        scores = market.scores(method)
        order = list(np.argsort(-scores))
        names = {str(h["horse_number"]).zfill(2): h["horse_name"] for h in leg["horses"]}
        for index in order[:6]:
            number = market.horse_numbers[index]
            mark = "◎" if number in chosen and index == order[0] else ("○" if number in chosen else "  ")
            popularity = market.current_popularity[index] if market.current_popularity else None
            labels = "・".join(win5_ev.horse_labels(market, index))
            print(f"   {mark} {int(number)}番 {names.get(number, '')}"
                  f"  AI勝率 {market.win_probabilities[index] * 100:.1f}%"
                  f"  現在 {popularity or '--'}番人気 / {market.current_odds[index]:.1f}倍"
                  f"  市場勝率 {market.market_probability[index] * 100:.1f}%"
                  f"  AI/市場 {market.ai_market_ratio[index]:.2f}  EV {market.ev_current[index]:.2f}"
                  f"{'  ' + labels if labels else ''}")
    print("\n（EV は単勝オッズ基準の参考値です。WIN5 そのものの期待値ではありません。自動購入は行いません。）")
    return 0


def add_win5_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("train-win5-early", help="WIN5 の早期予想モデル（馬体重・オッズを使わない）を学習して保存する")
    p.add_argument("--models-dir", default=str(WIN5_MODELS_DIR))
    p.add_argument("--lgbm-models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_train_win5_early)
    p = sub.add_parser("predict-win5", help="WIN5 の買い目を作る（勝率重視。期待値は補助。自動購入はしない）")
    p.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    p.add_argument("--points", type=int, default=32, help=f"買い目の上限点数（{POINT_CHOICES[0]}〜{POINT_CHOICES[-1]}の4点刻み）")
    p.add_argument("--races", help="WIN5 対象レースが DB に無いときに、レースIDを5つカンマ区切りで指定する")
    p.add_argument("--select", help="手で選んだ買い目（例 03/02,05/01,04/06,08/02,07）。指定すると点数と推定的中確率を計算し直す")
    p.add_argument("--compare", action="store_true", help="8〜100点の各上限での推定的中確率を並べる")
    p.add_argument("--save", action="store_true", help="スナップショットとして保存する（発走後も書き換えない）")
    p.add_argument("--models-dir", default=str(WIN5_MODELS_DIR))
    p.set_defaults(func=cmd_predict_win5)
    p = sub.add_parser("show-win5-plan", help="保存済みの WIN5 の買い目と、確定後の的中状況を表示する")
    p.add_argument("--date", help="開催日 YYYYMMDD（省略すると全部）")
    p.set_defaults(func=cmd_show_win5_plan)
    p = sub.add_parser("win5-ev", help="勝率重視（朝のまま）と期待値重視（現在オッズ）の買い目を並べて表示する（保存済み予想は変更しない）")
    p.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    p.add_argument("--points", type=int, default=32)
    p.add_argument("--method", default=None, help="スコア方式（既定は config/win5_ev.json）")
    p.add_argument("--min-coverage", type=float, default=None, help="各レースの coverage の下限")
    p.add_argument("--hit-floor", type=float, default=None, help="勝率重視の推定的中確率に対する下限（0.7 = 70パーセント）")
    p.add_argument("--as-of", help="この時刻までに発表・取得されたオッズだけを使う（過去の再現用）")
    p.set_defaults(func=cmd_win5_ev)
    p = sub.add_parser("evaluate-win5", help="過去の WIN5 を8〜100点の上限ごとに検証する（各年はその年より前のデータだけで学習）")
    p.add_argument("--from-date", default="20180101", help="開始日 YYYYMMDD")
    p.add_argument("--to-date", default="20241231", help="終了日 YYYYMMDD")
    p.add_argument("--models-dir", default=str(WIN5_MODELS_DIR))
    p.add_argument("--lgbm-models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_win5)
