"""v4 候補（新特徴量・最終オッズ予測・EV1位＋見送り閾値）のテスト。値はすべて架空。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from production_fakes import race_rows

from keiba_ai.production_features_v4 import build_features_v4, course_key, jockey_strength_asof


def _add_columns(rows: list[dict[str, object]], *, track: str = "11", blinker: str = "0", corners: tuple[str, ...] | None = None,
                 style: str = "3", weight: float = 55.0) -> list[dict[str, object]]:
    for i, row in enumerate(rows):
        row.update({"trainer_code": "01001", "turf_condition_code": "1", "dirt_condition_code": "0", "apprentice_code": "0",
                    "blinker": blinker, "track_code": track, "carried_weight": weight,
                    "corner_1_raw": "00", "corner_2_raw": "00", "corner_3_raw": f"{i + 1:02d}", "corner_4_raw": f"{i + 1:02d}",
                    "running_style": style})
        if corners is not None:
            row["corner_3_raw"], row["corner_4_raw"] = corners
    return rows


def _race(date: str, target: tuple[str, str, int, str], *, race_no: int = 1, **kwargs: object) -> list[dict[str, object]]:
    """対象馬 target=(馬ID, 騎手, 着順, 異常区分) ＋ 相手2頭のレース。kwargs は対象馬だけの列の上書き。"""
    horses = [target, ("2019990001", "09001", 2 if target[2] != 2 else 1, "0"), ("2019990002", "09002", 3, "0")]
    rows = race_rows(race_date=date, race_no=race_no, horses=horses)
    rows = _add_columns(rows)
    rows[0].update(kwargs)
    return rows


def _frame(races: list[list[dict[str, object]]]) -> pd.DataFrame:
    return pd.DataFrame([row for race in races for row in race])


def _row(features: pd.DataFrame, source: pd.DataFrame, date: str, horse: str = "2019000001") -> pd.Series:
    index = source[(source["race_date"] == date) & (source["horse_id"] == horse)].index[0]
    return features.loc[index]


HORSE = "2019000001"
DATES = ["2020-01-05", "2020-02-02", "2020-03-01", "2020-04-05", "2020-05-03", "2020-06-07"]


# 5. 初ブリンカー・外した・再装着
def test_blinker_events() -> None:
    blinkers = ["0", "0", "1", "1", "0", "1"]
    source = _frame([_race(d, (HORSE, "01001", 4, "0"), blinker=b) for d, b in zip(DATES, blinkers, strict=True)])
    f = build_features_v4(source)
    third, fourth, fifth, sixth = (_row(f, source, d) for d in DATES[2:])
    assert third["first_time_blinkers"] == 1 and third["blinkers_prev"] == 0
    assert fourth["first_time_blinkers"] == 0 and fourth["blinkers_reapplied"] == 0
    assert fifth["blinkers_removed"] == 1 and fifth["blinkers_now"] == 0
    assert sixth["blinkers_reapplied"] == 1 and sixth["first_time_blinkers"] == 0
    assert np.isnan(_row(f, source, DATES[0])["blinkers_prev"])  # 前走なしは欠損


# 6・7. 乗り替わり前の騎手・騎手能力差・連続騎乗
def test_jockey_change_previous_jockey_and_strength_delta() -> None:
    jockeys = ["01001", "01001", "01002", "01002", "01001", "01001"]
    source = _frame([_race(d, (HORSE, j, 4, "0")) for d, j in zip(DATES, jockeys, strict=True)])
    f = build_features_v4(source)
    second, third, fourth = (_row(f, source, d) for d in DATES[1:4])
    assert second["jockey_changed"] == 0 and second["consecutive_rides_by_current_jockey"] == 1
    assert third["jockey_changed"] == 1 and third["consecutive_rides_by_current_jockey"] == 0 and third["first_ride_by_current_jockey"] == 1
    assert fourth["jockey_changed"] == 0 and fourth["consecutive_rides_by_current_jockey"] == 1
    # 前走騎手の能力は、今回の予測日時点の経験ベイズ勝率（前走騎手 01001）。差 = 今回 − 前走
    index = source[(source["race_date"] == DATES[2]) & (source["horse_id"] == HORSE)].index[0]
    from keiba_ai.production_features import _day_numbers, row_status

    status = row_status(source)
    day = _day_numbers(source["race_date"])
    jockey = source["jockey_code"].to_numpy(dtype=object)
    expected_prev = jockey_strength_asof(np.array(["01001"] * len(source), dtype=object), day, jockey, status.started.to_numpy(),
                                         status.win.to_numpy().astype(float))[index]
    assert third["previous_jockey_strength"] == pytest.approx(expected_prev)
    assert third["jockey_strength_delta"] == pytest.approx(f.loc[index, "jockey_eb_win_rate_365d"] - expected_prev)


# 8. 脚質がコーナー通過順から生成される（直近5走）
def test_style_from_corner_positions() -> None:
    races = [_race(d, (HORSE, "01001", 1, "0"), corner_3_raw="01", corner_4_raw="01", running_style="1") for d in DATES[:5]]
    races.append(_race(DATES[5], (HORSE, "01001", 3, "0"), corner_3_raw="03", corner_4_raw="03", running_style="4"))
    source = _frame(races)
    f = build_features_v4(source)
    last = _row(f, source, DATES[5])
    assert last["early_position_ratio"] == 0.0 and last["corner4_position_ratio"] == 0.0  # 3頭中1番手 → 0
    assert last["style_escape_share"] == 1.0 and last["horse_style_main"] == "逃げ" and last["style_history_count"] == 5
    first = _row(f, source, DATES[0])
    assert np.isnan(first["early_position_ratio"]) and first["horse_style_main"] == "(欠損)"


# 3・9・10. 予測日以降の結果を変えても、コース脚質バイアス・枠バイアス・全特徴量が変わらない
def test_course_and_frame_bias_use_only_past_results() -> None:
    races = [_race(d, (HORSE, "01001", 1 + i % 3, "0"), race_no=1 + i % 2) for i, d in enumerate(DATES)]
    source = _frame(races)
    target = DATES[3]
    f = build_features_v4(source)
    changed = source.copy()
    later = changed["race_date"] >= target
    changed.loc[later, "finish_position"] = changed.loc[later, "finish_position"].map(lambda p: 4 - p if p else p)
    changed.loc[later, "running_style"] = "1"
    changed.loc[later, ["corner_3_raw", "corner_4_raw"]] = "01"
    g = build_features_v4(changed)
    rows = source[source["race_date"] == target].index
    numeric = [c for c in f.columns if c not in ("race_id", "race_date", "horse_id", "horse_number", "sex", "place", "surface",
                                                  "race_class", "age_condition", "track_condition", "prev_track_condition",
                                                  "apprentice_code", "course_layout", "horse_style_main")]
    pd.testing.assert_frame_equal(f.loc[rows, numeric].astype(float), g.loc[rows, numeric].astype(float))
    assert {"course_escape_bias", "course_frame_win_bias", "horse_style_course_fit"} <= set(numeric)


# 11. 内回り・外回り
def test_inner_and_outer_courses_are_different_courses() -> None:
    source = _frame([_race(DATES[0], (HORSE, "01001", 1, "0"), track_code="12"), _race(DATES[1], (HORSE, "01001", 1, "0"), race_no=2)])
    source.loc[source["race_date"] == DATES[0], "track_code"] = "12"
    f = build_features_v4(source)
    outer, inner = _row(f, source, DATES[0]), _row(f, source, DATES[1])
    assert outer["course_layout"] == "外回り" and outer["outer_course"] == 1 and outer["inner_course"] == 0
    assert inner["course_layout"] == "内・単一" and inner["inner_course"] == 1
    keys = course_key(source)
    assert keys[source["race_date"] == DATES[0]].iloc[0] != keys[source["race_date"] == DATES[1]].iloc[0]


# 12. 斤量増減
def test_carried_weight_change() -> None:
    weights = [55.0, 57.0, 54.0]
    source = _frame([_race(d, (HORSE, "01001", 4, "0"), carried_weight=w) for d, w in zip(DATES[:3], weights, strict=True)])
    f = build_features_v4(source)
    second, third = _row(f, source, DATES[1]), _row(f, source, DATES[2])
    assert second["previous_carried_weight"] == 55 and second["carried_weight_change"] == 2 and second["weight_increase_2kg"] == 1
    assert third["carried_weight_change"] == -3 and third["carried_weight_change_abs"] == 3 and third["weight_decrease_2kg"] == 1
    assert np.isnan(_row(f, source, DATES[0])["carried_weight_change"])


# 1〜4. 最終オッズモデル
def _odds_frame(n_races: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        base = rng.uniform(1.5, 120, 10)
        for h in range(10):
            o30 = base[h]
            o20 = o30 * rng.uniform(0.85, 1.15)
            o10 = o20 * rng.uniform(0.85, 1.15)
            rows.append({"race_id": f"r{seed}-{r}", "horse_number": f"{h + 1:02d}", "odds_30": o30, "odds_20": o20, "odds_10": o10,
                         "final_odds": o10 * rng.uniform(0.8, 1.2)})
    return pd.DataFrame(rows)


def test_final_odds_model_trains_compares_raw_and_log_and_uses_only_pre_race_inputs() -> None:
    pytest.importorskip("lightgbm")
    from keiba_ai import final_odds_model as fom

    train, valid = _odds_frame(300, 1), _odds_frame(100, 2)
    result = fom.choose_target(train, valid)
    assert result["chosen"] in ("raw", "log") and set(result["results"]) == {"raw", "log"}
    model = result["model"]
    assert set(model.features) <= set(fom.ALLOWED_INPUTS)
    assert not any(w in f for f in model.features for w in ("final", "payout", "finish", "popularity"))
    before = model.predict(valid)
    assert (before >= 1.0).all() and np.isfinite(before).all()
    blank = valid.assign(final_odds=np.nan)  # 正解ラベルを消しても予測は同じ（入力に使っていない）
    assert np.allclose(model.predict(blank), before)
    with pytest.raises(ValueError):
        fom.assert_inputs(["odds_10min", "final_odds"])


def test_market_features_use_only_slots_up_to_ten_minutes() -> None:
    from keiba_ai.final_odds_model import market_features

    frame = pd.DataFrame({"race_id": ["r"] * 3, "odds_30": [2.0, 4.0, 8.0], "odds_20": [2.5, 4.0, 6.0], "odds_10": [3.0, 3.5, 5.0]})
    f = market_features(frame)
    assert f["rank_10min"].tolist() == [1, 2, 3] and f["market_share_10min"].sum() == pytest.approx(1.0)
    assert f["odds_change_30_to_10_abs"].tolist() == pytest.approx([1.0, -0.5, -3.0])
    assert f["log_ratio_20_to_10"].tolist() == pytest.approx(np.log([3.0 / 2.5, 3.5 / 4.0, 5.0 / 6.0]).tolist())


# 13〜22. EV とEV1位＋見送り閾値
def _ev_frame() -> pd.DataFrame:
    rows = []
    # 4レース × 3頭。p は各レース [0.5, 0.3, 0.2]
    setups = [([1.5, 5.0, 4.0], 2), ([2.0, 3.0, 6.0], 3), ([1.8, 3.5, 5.2], 1), ([2.2, 3.4, 5.4], 2)]
    for r, (odds, winner) in enumerate(setups):
        for h in range(3):
            rows.append({"race_id": f"r{r}", "post_time": f"2024-01-0{r + 1}T1500", "horse_number": f"0{h + 1}", "target": int(h + 1 == winner),
                         "odds_10": odds[h], "predicted_final_odds": odds[h] * 1.1, "final_odds": odds[h] * 1.2,
                         "win_payout_yen": odds[h] * 1.2 * 100 if h + 1 == winner else None})
    return pd.DataFrame(rows)


def test_ev_current_and_projected_and_threshold_strategies() -> None:
    from keiba_ai.v4_experiment import THRESHOLDS, ev_top1, strategy_table

    frame = _ev_frame()
    p = np.tile([0.5, 0.3, 0.2], 4)
    top_current = ev_top1(frame, p, "odds_10")
    assert len(top_current) == 4 and top_current["race_id"].is_unique  # 1レース1頭
    # r0: EV 0.75/1.50/0.80 → 02(1.50)、r1: 1.00/0.90/1.20 → 03、r2: 0.90/1.05/1.04 → 02、r3: 1.10/1.02/1.08 → 01
    assert top_current.sort_values("race_id")["horse_number"].tolist() == ["02", "03", "02", "01"]
    assert top_current.sort_values("race_id")["ev"].tolist() == pytest.approx([1.5, 1.2, 1.05, 1.1])
    top_projected = ev_top1(frame, p, "predicted_final_odds")
    assert top_projected["ev"].tolist() == pytest.approx((top_projected["p"] * top_projected["predicted_final_odds"]).tolist())
    table = {row["strategy"]: row for row in strategy_table(frame, p, "odds_10")}
    base = table["全レースEV1位"]
    assert base["bet_races"] == 4 and base["skipped_races"] == 0 and base["bet_rate"] == 1.0
    assert table["EV1位 >= 1.00"]["bet_races"] == 4
    assert table["EV1位 >= 1.10"]["bet_races"] == 3 and table["EV1位 >= 1.10"]["skipped_races"] == 1  # 1.05 は見送り
    assert table["EV1位 >= 1.20"]["bet_races"] == 2 and table["EV1位 >= 1.20"]["bet_rate"] == 0.5
    assert table["EV1位 >= 1.30"]["bet_races"] == 1
    # 的中: r0 02 勝ち（5.0×1.2×100=600円）、r1 03 勝ち（720円）、r2 は01勝ち、r3 は02勝ち
    assert base["hits"] == 2 and base["payout_yen"] == pytest.approx(600 + 720) and base["stake_yen"] == 400
    assert base["recovery_rate_pct"] == pytest.approx(1320 / 400 * 100) and base["profit_yen"] == pytest.approx(920)
    ge120 = table["EV1位 >= 1.20"]
    assert ge120["recovery_rate_pct"] == pytest.approx(1320 / 200 * 100)
    assert ge120["vs_baseline_pt"] == pytest.approx(ge120["recovery_rate_pct"] - base["recovery_rate_pct"])
    assert all(row["small_sample"] for row in table.values()) and len(table) == len(THRESHOLDS)
