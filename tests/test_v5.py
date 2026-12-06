"""v5 候補（タイム指数・ペース・上がり＋位置取り・クラス・馬体重・調教師・変化率オッズ・保守的EV・市場乖離・キャッシュ）のテスト。
値はすべて架空。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from production_fakes import race_rows

from keiba_ai.production_features_v5 import build_features_v5, race_class, run_time_seconds

HORSE = "2019000001"
DATES = ["2020-01-05", "2020-02-02", "2020-03-01", "2020-04-05", "2020-05-03", "2020-06-07"]


def _race(date: str, target: tuple[str, str, int, str], *, race_no: int = 1, others: int = 2, **kwargs: object) -> list[dict[str, object]]:
    horses = [target] + [(f"20199900{i:02d}", f"0900{i}", i + 2, "0") for i in range(others)]
    rows = race_rows(race_date=date, race_no=race_no, horses=horses)
    for i, row in enumerate(rows):
        row.update({"trainer_code": "01001" if i == 0 else f"0200{i}", "turf_condition_code": "1", "dirt_condition_code": "0",
                    "apprentice_code": "0", "blinker": "0", "track_code": "11", "corner_1_raw": "00", "corner_2_raw": "00",
                    "corner_3_raw": f"{i + 1:02d}", "corner_4_raw": f"{i + 1:02d}", "running_style": "2",
                    "run_time_raw": f"1{350 + 5 * i:03d}", "body_weight_raw": "480", "weight_change_sign": "+", "weight_change_raw": "002"})
    rows[0].update(kwargs)
    return rows


def _frame(races: list[list[dict[str, object]]]) -> pd.DataFrame:
    return pd.DataFrame([row for race in races for row in race])


def _row(features: pd.DataFrame, source: pd.DataFrame, date: str, horse: str = HORSE) -> pd.Series:
    return features.loc[source[(source["race_date"] == date) & (source["horse_id"] == horse)].index[0]]


# 5・6・10: タイム指数・ペース・調教師に、予測日以降（当日を含む）の結果が混ざらない
def test_v5_features_do_not_use_results_from_the_target_day_or_later() -> None:
    races = [_race(d, (HORSE, "01001", 1 + i % 3, "0"), race_no=1 + i % 2) for i, d in enumerate(DATES)]
    source = _frame(races)
    target = DATES[3]
    f = build_features_v5(source)
    changed = source.copy()
    later = changed["race_date"] >= target
    changed.loc[later, "finish_position"] = changed.loc[later, "finish_position"].map(lambda p: 4 - p if p else p)
    changed.loc[later, "run_time_raw"] = "1299"
    changed.loc[later, "last_3f_raw"] = "330"
    changed.loc[later, ["corner_3_raw", "corner_4_raw", "running_style"]] = ["01", "01", "1"]
    g = build_features_v5(changed)
    rows = source[source["race_date"] == target].index
    names = [c for c in f.columns if c.startswith(("prev_speed", "last3_speed", "last5_speed", "speed_index", "same_course_speed",
                                                   "same_distance_speed", "num_", "front_runner", "expected_", "pace_", "horse_pace",
                                                   "early_speed_rank", "position_gain", "last3f_vs", "strong_closer", "front_hold",
                                                   "previous_race", "field_strength", "horse_vs_field", "trainer_"))]
    assert len(names) > 30
    pd.testing.assert_frame_equal(f.loc[rows, names].astype(float), g.loc[rows, names].astype(float))


def test_speed_index_uses_standard_from_earlier_days_only() -> None:
    assert run_time_seconds(pd.Series(["1397", "0000", "", "2012"])).tolist()[0] == pytest.approx(99.7)
    assert np.isnan(run_time_seconds(pd.Series(["0000"]))[0])
    # 標準タイムは、その過去走の日より前の同じコースの完走が20以上あるときだけ（各日6頭）
    races = [_race(d, (HORSE, "01001", 1, "0"), others=5) for d in DATES]
    source = _frame(races)
    f = build_features_v5(source)
    # 6日目の前走（5日目）の標準 = 1〜4日目の24頭 → 計算できる。5日目の前走（4日目）の標準 = 1〜3日目の18頭 → 欠損
    assert not np.isnan(_row(f, source, DATES[5])["prev_speed_index"])
    assert f.loc[source["race_date"] < DATES[5], "prev_speed_index"].isna().all()


# 7: 脚質×ペース
def test_pace_features_and_pace_fit() -> None:
    styles = {HORSE: "4", "2019990000": "1", "2019990001": "1"}  # 対象馬は追込、他の2頭は逃げ
    races = []
    for d in DATES:
        race = _race(d, (HORSE, "01001", 3, "0"))
        for row in race:
            row["running_style"] = styles.get(str(row["horse_id"]), "2")
        races.append(race)
    source = _frame(races)
    f = build_features_v5(source)
    last = _row(f, source, DATES[-1])
    assert last["num_escape_candidates"] == 2 and last["num_closers"] == 1
    assert last["pace_pressure"] == pytest.approx(2.0)  # 逃げ割合1.0 × 2頭
    assert last["horse_pace_fit"] == pytest.approx((1.0 - 0.0) * 2.0)  # (差し＋追込 − 逃げ＋先行) × ペース圧
    assert last["pace_style_interaction"] == pytest.approx(last["early_speed_style_score"] * 2.0)


# 8: クラス昇降
def test_class_change() -> None:
    assert race_class(pd.Series(["703", "005", "010", "999", "999"]), pd.Series(["", "", "", "L", "A"])).tolist() == [1, 2, 3, 5.5, 8]
    first = _race(DATES[0], (HORSE, "01001", 1, "0"))
    second = race_rows(race_date=DATES[1], horses=[(HORSE, "01001", 2, "0"), ("2019990000", "09000", 1, "0")], condition="010")
    source = _frame([first, _race(DATES[1], (HORSE, "01001", 1, "0"))])
    source.loc[source["race_date"] == DATES[1], ["condition_code_youngest", "condition_code_5up"]] = "010"
    f = build_features_v5(source)
    row = _row(f, source, DATES[1])
    assert row["previous_race_class"] == 2 and row["current_race_class"] == 3 and row["class_change"] == 1
    assert row["class_up_flag"] == 1 and row["class_down_flag"] == 0 and row["same_class_flag"] == 0
    assert second  # 架空のレース（未使用）


# 9: 馬体重が未発表なら欠損（後から補完しない）
def test_body_weight_missing_is_not_filled() -> None:
    races = [_race(d, (HORSE, "01001", 2, "0")) for d in DATES[:3]]
    source = _frame(races)
    idx = source[(source["race_date"] == DATES[2]) & (source["horse_id"] == HORSE)].index[0]
    source.loc[idx, ["body_weight_raw", "weight_change_sign", "weight_change_raw"]] = ["000", " ", "   "]
    f = build_features_v5(source)
    row = f.loc[idx]
    assert np.isnan(row["body_weight"]) and np.isnan(row["body_weight_change"]) and np.isnan(row["carried_weight_body_weight_ratio"])
    assert _row(f, source, DATES[1])["body_weight"] == 480 and _row(f, source, DATES[1])["body_weight_change"] == 2


# 1・2・3: 最終オッズ変化率モデル
def _odds_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n):
        base = rng.uniform(1.2, 80, 8)
        for h in range(8):
            o10 = base[h] * rng.uniform(0.9, 1.1)
            rows.append({"race_id": f"r{seed}-{r}", "odds_30": base[h], "odds_20": base[h], "odds_10": o10,
                         "final_odds": max(1.0, o10 * rng.uniform(0.85, 1.1))})
    return pd.DataFrame(rows)


def test_log_ratio_model_restores_final_odds_from_ten_minute_odds_without_future_inputs() -> None:
    pytest.importorskip("lightgbm")
    from keiba_ai import final_odds_model as fom

    train, valid = _odds_frame(250, 1), _odds_frame(80, 2)
    model, _ = fom.fit_final_odds_v5(train, valid, "log_ratio")
    pred = model.predict(valid)
    assert np.allclose(model.predict(valid.assign(final_odds=np.nan)), pred)  # 正解ラベルは入力にしない
    raw = model.model.predict(fom.market_features(valid)[list(model.features)], num_iteration=model.trees)
    assert np.allclose(pred, np.clip(valid["odds_10"].to_numpy() * np.exp(raw), 1.0, 9999.9))  # 10分前 × exp(予測)
    q25, _ = fom.fit_final_odds_v5(train, valid, "log_ratio", 0.25)
    assert (q25.predict(valid) <= pred * 1.05).mean() > 0.8  # 下側（保守的）はおおむね中央より低い


def test_final_odds_bands_report_favorite_bias() -> None:
    from keiba_ai.v5_runner import final_bands

    part = pd.DataFrame({"final_odds": [1.2, 1.4, 2.5, 60.0], "odds_10": [1.3, 1.5, 2.6, 55.0]})
    bands = {b["band"]: b for b in final_bands(part, np.array([1.36, 1.5, 2.5, 50.0]))}
    assert bands["1.0〜1.5倍"]["rows"] == 2
    assert bands["1.0〜1.5倍"]["mean_pred_over_actual"] == pytest.approx(np.mean([1.36 / 1.2, 1.5 / 1.4]))
    assert bands["1.0〜1.5倍"]["mean_odds_10"] == pytest.approx(1.4)


# 4・11・12・13: EV_conservative・AI/市場比・市場乖離・複合条件
def _strategy_frame() -> pd.DataFrame:
    rows = []
    for r in range(3):
        for h, (o10, pf, pc, win) in enumerate([(2.0, 2.2, 2.0, r == 0), (5.0, 5.5, 4.5, r == 1), (10.0, 12.0, 9.0, r == 2)]):
            rows.append({"race_id": f"r{r}", "post_time": f"2024-01-0{r + 1}T1500", "horse_number": f"0{h + 1}", "target": int(win),
                         "odds_10": o10, "predicted_final_odds": pf, "predicted_final_odds_conservative": pc, "final_odds": o10,
                         "win_payout_yen": o10 * 100 if win else None})
    return pd.DataFrame(rows)


def test_conservative_ev_ratio_and_composite_strategies() -> None:
    from keiba_ai.v5_runner import divergence, strategies

    frame = _strategy_frame()
    p = np.tile([0.45, 0.25, 0.12], 3)
    pm = np.tile([0.50, 0.20, 0.095], 3)  # AI/市場比: 0.9 / 1.25 / 1.263、差: −5 / +5 / +2.5pt
    result = strategies(frame, p, pm)
    conservative = {r["strategy"]: r for r in result["EV_conservative"]}
    # EV_conservative: 0.45×2.0=0.90 / 0.25×4.5=1.125 / 0.12×9.0=1.08 → 各レース02（1.125）
    assert conservative["全レースEV1位"]["bet_races"] == 3 and conservative["EV1位 >= 1.10"]["bet_races"] == 3
    assert conservative["EV1位 >= 1.15"]["bet_races"] == 0 and conservative["EV1位 >= 1.15"]["skipped_races"] == 3
    ratio_only = {r["strategy"]: r for r in result["ratio_only"]}
    assert ratio_only["AI/市場比1位 >= 1.20"]["bet_races"] == 3 and ratio_only["AI/市場比1位 >= 1.20"]["hits"] == 1  # 各レース02
    composite = {r["strategy"]: r for r in result["ev_plus_ratio"]}
    # EV_projected: 0.99 / 1.375 / 1.44 → 1位は03（比1.263）。EV>=1.10 かつ 比>=1.20 → 3レース（03が勝つのは r2 だけ）
    assert composite["EV_projected1位 >= 1.10 かつ AI/市場比 >= 1.20"]["bet_races"] == 3
    assert composite["EV_projected1位 >= 1.10 かつ AI/市場比 >= 1.10"]["hits"] == 1
    bands = {b["band"]: b for b in divergence(frame, p, pm)["ratio"]}
    assert bands["0.9〜1.0"]["rows"] == 3 and bands["1.20〜1.30"]["rows"] == 6
    assert bands["1.20〜1.30"]["recovery_rate_pct"] == pytest.approx((500 + 1000) / 600 * 100)
    diff = {b["band"]: b for b in divergence(frame, p, pm)["diff_pt"]}
    assert diff["−3pt以下"]["rows"] == 3 and diff["+3pt以上"]["rows"] == 3 and diff["+2〜3pt"]["rows"] == 3


def test_snapshot_saves_market_ratio_and_conservative_ev(tmp_path: Path) -> None:
    from test_timepoints import MODEL, POST, RACE_DATE, SLOT_ODDS, Clock, _fetcher, _insert_card, _predict, _saved

    from keiba_ai import db
    from keiba_ai.timepoints import run_due_slots

    with db.connect(tmp_path / "v5.db") as conn:
        _insert_card(conn)
        clock = Clock(POST)

        def stage(slot, table):  # noqa: ANN001, ANN202
            return table["p"].to_numpy(float), "win", {"market_probability": np.array([0.5, 0.25, 0.15, 0.10])}

        def final(table):  # noqa: ANN001, ANN202
            odds = table["odds_10min"].astype(float).to_numpy()
            return odds * 1.1, "fo", odds * 0.9

        from datetime import timedelta

        for slot, minutes in (("30", 30), ("20", 20), ("10", 10)):
            clock.moment = POST - timedelta(minutes=minutes) + timedelta(seconds=20)
            run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, slot), predict=_predict, model=MODEL,
                          odds_stage=stage, final_odds=final)
        rows = _saved(conn, "10").set_index("horse_number")
        assert rows.loc["01", "ai_market_ratio"] == pytest.approx(0.4 / 0.5)
        assert rows.loc["02", "predicted_final_odds_conservative"] == pytest.approx(SLOT_ODDS["10"]["02"] * 0.9)
        assert rows.loc["02", "ev_conservative"] == pytest.approx(0.3 * SLOT_ODDS["10"]["02"] * 0.9)
        assert rows.loc["02", "ev_projected"] == pytest.approx(0.3 * SLOT_ODDS["10"]["02"] * 1.1)


# 14: 2025・2026年は選択に使わない（採否は2022〜2024年だけ）
def test_strategy_decision_uses_only_validation_years() -> None:
    from keiba_ai.v5_runner import VALIDATION_YEARS, decide

    assert VALIDATION_YEARS == (2022, 2023, 2024)

    def rows(vs: float, bets: int) -> list[dict[str, object]]:
        return [{"strategy": "全レースEV1位", "vs_baseline_pt": 0.0, "bet_races": 3000},
                {"strategy": "EV1位 >= 1.10", "vs_baseline_pt": vs, "bet_races": bets}]

    def year(vs: float, bets: int) -> dict[str, object]:
        kinds = {k: rows(vs, bets) for k in ("EV_current", "EV_projected", "EV_conservative")}
        kinds["ratio_only"] = rows(vs, bets)[1:]
        kinds["ev_plus_ratio"] = rows(vs, bets)[1:]
        return {"long": {"strategies": kinds}}

    walk = {"2022": year(5, 150), "2023": year(3, 150), "2024": year(1, 150), "2025": year(-50, 150)}
    assert decide(walk)["EV_projected"] == ["EV1位 >= 1.10"]  # 2025年が悪くても判定に使わない
    walk["2023"] = year(-1, 150)
    assert decide(walk)["EV_projected"] == "採用できる条件なし"


# 15: v4 へ戻せる
def test_activate_candidate_and_revert(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    import argparse

    import joblib

    from keiba_ai.feature_sets import get_feature_set
    from keiba_ai.timepoint_commands import active_candidate, cmd_activate_timepoint_model

    models = tmp_path / "lgbm"
    for name in ("timepoint-v4-test", "timepoint-v5-test"):
        directory = models / "candidates" / name
        directory.mkdir(parents=True)
        shas = {}
        for file in ("base_model.joblib", "final_odds_model.joblib", "win_model_30.joblib", "win_model_20.joblib", "win_model_10.joblib"):
            joblib.dump({"dummy": file}, directory / file)
            shas[file] = hashlib.sha256((directory / file).read_bytes()).hexdigest()
        (directory / "metadata.json").write_text(json.dumps({
            "version": name, "base_feature_set_version": "jv-features-v4s",
            "base_feature_definition_sha256": get_feature_set("jv-features-v4s").definition_sha256(), "base_alpha": 1.0,
            "base_column": "base_logit_v4", "sha256": shas}), encoding="utf-8")
    registry = models / "timepoint_registry.json"
    cmd_activate_timepoint_model(argparse.Namespace(models_dir=str(models), candidate="timepoint-v5-test", v3=False))
    assert active_candidate(registry).version == "timepoint-v5-test"
    cmd_activate_timepoint_model(argparse.Namespace(models_dir=str(models), candidate="timepoint-v4-test", v3=False))
    assert active_candidate(registry).version == "timepoint-v4-test"  # v4 へ戻せる
    cmd_activate_timepoint_model(argparse.Namespace(models_dir=str(models), candidate=None, v3=True))
    assert active_candidate(registry) is None
    joblib.dump({"tampered": True}, models / "candidates" / "timepoint-v4-test" / "base_model.joblib")
    from keiba_ai.errors import KeibaAIError

    with pytest.raises(KeibaAIError, match="SHA-256"):
        cmd_activate_timepoint_model(argparse.Namespace(models_dir=str(models), candidate="timepoint-v4-test", v3=False))


# 16: キャッシュの前後で予測値が一致し、変わらないレースは再計算しない
def test_base_prediction_cache_reuses_unchanged_races(monkeypatch: pytest.MonkeyPatch) -> None:
    from keiba_ai import production_service_v2
    from keiba_ai.timepoint_commands import BasePredictionCache, make_predictor

    calls: list[list[str]] = []
    state = {"weight": "480"}

    class Outcome:
        def __init__(self, races: pd.DataFrame) -> None:
            ids = races["race_id"].astype(str).tolist()
            calls.append(ids)
            self.table = pd.DataFrame({"race_id": np.repeat(ids, 2), "horse_number": ["01", "02"] * len(ids),
                                       "p": [0.6 if state["weight"] == "480" else 0.55, 0.4 if state["weight"] == "480" else 0.45] * len(ids)})
            self.features = self.table[["race_id", "horse_number"]].assign(x=1.0)
            self.latest_result_date = "2026-09-13"
            self.track_conditions = {}
            self.skipped_races = {}

    monkeypatch.setattr(production_service_v2, "predict_and_save_v2", lambda conn, bundle, races, **kw: Outcome(races))
    cache = BasePredictionCache()
    monkeypatch.setattr(cache, "signature", lambda conn, races, stamp: {str(r): state["weight"] for r in races["race_id"]})
    races = pd.DataFrame({"race_id": ["r1", "r2"], "race_key": ["k1", "k2"], "race_date": ["2026-09-26"] * 2})
    cached = make_predictor(None, None, cache=cache)
    direct = make_predictor(None, None)
    first = cached(races, "t1")
    again = cached(races, "t2")
    assert calls == [["r1", "r2"], ]  # 2回目は再計算しない
    pd.testing.assert_frame_equal(first.table, again.table)
    pd.testing.assert_frame_equal(again.table, direct(races, "t2").table)  # キャッシュ無しの再計算と一致
    state["weight"] = "490"  # 出馬表が変わったら計算し直す
    changed = cached(races.iloc[:1], "t3")
    assert calls[-1] == ["r1"] and changed.table["p"].tolist() == [0.55, 0.45]
    assert cache.computed == 3 and cache.reused == 2
