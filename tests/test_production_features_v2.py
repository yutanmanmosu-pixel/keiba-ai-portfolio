"""jv-features-v2: 馬場状態の変換・芝ダートの取り違え防止・許可リスト・未来情報（同日を含めない）・騎手集計（架空データ）。"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from production_fakes_v2 import race_rows_v2, synthetic_source_v2

from keiba_ai.errors import LeakageError
from keiba_ai.production_features import SHRINK_PRIOR_STARTS
from keiba_ai.production_features_v2 import (
    CURRENT_RACE_RESULT_ALLOWLIST,
    FEATURE_NAMES_V2,
    FEATURE_SPECS_V2,
    FIXED_CATEGORIES,
    TRACK_CONDITION_LABELS,
    TRACK_CURRENT_DEPENDENT,
    FeatureSpecV2,
    assert_model_columns_v2,
    build_features_v2,
    class_bucket,
    distance_band,
    normalize_track_code,
    resolve_track_condition_codes,
    track_label,
    validate_feature_specs_v2,
)
from keiba_ai.production_service_v2 import _SOURCE_SQL_V2

K = SHRINK_PRIOR_STARTS


# ---- 変換 ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("raw", "code", "label"), [
    ("1", "1", "良"), ("2", "2", "稍重"), ("3", "3", "重"), ("4", "4", "不良"), ("01", "1", "良"), (" 3 ", "3", "重"),
    ("0", "", "欠損"), ("", "", "欠損"), (None, "", "欠損"), (float("nan"), "", "欠損"), ("9", "", "欠損"), ("A", "", "欠損"),
])
def test_track_condition_code_conversion(raw: object, code: str, label: str) -> None:
    assert normalize_track_code(raw) == code
    assert track_label(raw) == label  # type: ignore[arg-type]


def test_track_condition_labels_match_the_shared_contract() -> None:
    assert TRACK_CONDITION_LABELS == {"1": "良", "2": "稍重", "3": "重", "4": "不良"}
    assert FIXED_CATEGORIES["track_condition"] == ("良", "稍重", "重", "不良", "欠損")


def test_turf_and_dirt_conditions_are_never_swapped() -> None:
    surface = pd.Series(["芝", "ダート", "障害", "芝", "ダート"])
    turf = pd.Series(["1", "1", "3", "0", "2"], dtype=object)
    dirt = pd.Series(["4", "4", "3", "3", None], dtype=object)
    assert resolve_track_condition_codes(surface, turf, dirt).tolist() == ["1", "4", "", "", ""]

    rows = race_rows_v2(race_date="2018-01-06", race_no=1, horses=[("A", "J1", 1, "0"), ("B", "J2", 2, "0")])
    rows += race_rows_v2(race_date="2018-01-06", race_no=2, track_code="24", surface="ダート",
                         horses=[("C", "J1", 1, "0"), ("D", "J2", 2, "0")])
    frame = pd.DataFrame(rows)
    frame["turf_condition_code"] = "1"  # 芝は良
    frame["dirt_condition_code"] = "4"  # ダートは不良
    features = build_features_v2(frame)
    assert features.loc[frame["surface"] == "芝", "track_condition"].unique().tolist() == ["良"]
    assert features.loc[frame["surface"] == "ダート", "track_condition"].unique().tolist() == ["不良"]
    assert features.loc[frame["surface"] == "ダート", "track_is_heavy"].unique().tolist() == [1.0]


def test_distance_bands_and_class_buckets_are_fixed() -> None:
    distances = pd.Series([1000, 1300, 1301, 1899, 1900, 2100, 2101, 2700, 2701, 3600, None])
    assert distance_band(distances).tolist() == ["〜1300", "〜1300", "1301〜1899", "1301〜1899", "1900〜2100", "1900〜2100",
                                                 "2101〜2700", "2101〜2700", "2701〜", "2701〜", ""]
    conditions = pd.Series(["701", "703", "005", "010", "016", "999", "999", "999", "000"])
    grades = pd.Series(["", "", "", "E", "", "L", "A", "", "C"])
    assert class_bucket(conditions, grades).tolist() == [
        "新馬・未出走・未勝利", "新馬・未出走・未勝利", "1勝クラス", "2勝クラス", "3勝クラス", "オープン", "重賞", "オープン", "重賞"]


# ---- 判明時点・許可リスト ------------------------------------------------------------------------------


def test_v2_specs_pass_and_allowlist_has_only_two_track_columns() -> None:
    validate_feature_specs_v2()
    assert CURRENT_RACE_RESULT_ALLOWLIST == {"jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code"}
    used = {s for spec in FEATURE_SPECS_V2 for s in spec.current_sources if s.startswith("jv_race_results.")}
    assert used == CURRENT_RACE_RESULT_ALLOWLIST
    assert not any("weather" in s for spec in FEATURE_SPECS_V2 for s in (*spec.current_sources, *spec.history_sources))


@pytest.mark.parametrize(("current", "history"), [
    (("jv_race_results.weather_code",), ()),
    (("jv_race_results.starters_count",), ()),
    (("jv_race_results.finishers_count",), ()),
    (("jv_runner_results.finish_position",), ()),
    (("jv_races.starters_count",), ()),
    (("jv_horse_weights.weight_kg",), ()),
    (("jv_final_win_odds.win_odds",), ()),
    ((), ("jv_final_win_odds.win_odds",)),
    ((), ("jv_payouts.payout_yen",)),
    ((), ("jv_track_condition_announcements.condition_code",)),  # 未登録の表
])
def test_current_race_result_columns_outside_allowlist_raise(current: tuple[str, ...], history: tuple[str, ...]) -> None:
    spec = FeatureSpecV2("my_candidate_feature", "numeric", "track", current, history, "検査用")
    with pytest.raises(LeakageError):
        validate_feature_specs_v2((*FEATURE_SPECS_V2, spec))


def test_source_sql_reads_only_track_condition_columns_from_race_results() -> None:
    """jv_race_results から読むのは、馬場状態の2列と、過去走の集計にだけ使うラップ（v6）だけ。天候・頭数は読まない。"""
    from keiba_ai.production_service_v2 import POST_RACE_SOURCE_COLUMNS_V2

    laps = {"lap_times_raw", "lap_count", "first_3f_seconds", "last_3f_seconds"}
    assert set(re.findall(r"\brr\.(\w+)", _SOURCE_SQL_V2)) == {"race_id", "turf_condition_code", "dirt_condition_code", *laps}
    for column in ("lap_times_raw", "lap_count", "race_first_3f_seconds", "race_last_3f_seconds"):
        assert column in POST_RACE_SOURCE_COLUMNS_V2  # 当該レースでは空にする（過去走の集計にだけ使う）
    assert "weather" not in _SOURCE_SQL_V2 and "finishers" not in _SOURCE_SQL_V2 and "starters_count" not in _SOURCE_SQL_V2
    with pytest.raises(LeakageError):
        assert_model_columns_v2([*FEATURE_NAMES_V2, "weather_code"], FEATURE_NAMES_V2)
    with pytest.raises(LeakageError):
        assert_model_columns_v2([*FEATURE_NAMES_V2, "turf_condition_code"], FEATURE_NAMES_V2)


def test_other_race_result_columns_never_change_features() -> None:
    """RA の天候・出走頭数・入線頭数、オッズ・払戻を変えても特徴量は変わらない（摂動テスト）。"""
    source = synthetic_source_v2(years=range(2017, 2019), dates_per_year=4)
    rng = np.random.default_rng(3)
    changed = source.assign(
        weather_code=rng.choice(["1", "2", "3", "4", "5", "6"], len(source)), starters_count=rng.integers(1, 19, len(source)),
        finishers_count=rng.integers(1, 19, len(source)), final_win_odds=1.5, final_popularity=1, win_payout_yen=150.0,
    )
    pd.testing.assert_frame_equal(build_features_v2(source), build_features_v2(changed))


# ---- 未来情報（前日まで・同日を含めない） ------------------------------------------------------------------


def test_results_and_track_conditions_after_the_target_date_do_not_change_features() -> None:
    source = synthetic_source_v2(years=range(2017, 2020), dates_per_year=6)
    dates = sorted(source["race_date"].unique())
    target = dates[len(dates) // 2]
    before = build_features_v2(source)
    rng = np.random.default_rng(7)

    changed = source.copy()
    later = changed["race_date"] >= target  # 当日（同日の先行レースを含む）以降の結果
    changed.loc[later, "finish_position"] = rng.integers(1, 9, later.sum())
    changed.loc[later, "result_abnormal_code"] = rng.choice(["0", "1", "4", "5", "7"], later.sum())
    changed.loc[later, "last_3f_raw"] = "999"
    after_day = changed["race_date"] > target  # 翌日以降の馬場状態
    changed.loc[after_day, "turf_condition_code"] = rng.choice(["1", "2", "3", "4", "0"], after_day.sum())
    changed.loc[after_day, "dirt_condition_code"] = rng.choice(["1", "2", "3", "4", "0"], after_day.sum())
    until = source["race_date"] <= target
    pd.testing.assert_frame_equal(before[until], build_features_v2(changed)[until])

    # 当日の馬場状態を変えると、当日の行は「当該レースの馬場状態に依存する特徴量」だけが変わり、過去走・騎手は変わらない
    same_day = source.copy()
    on_day = same_day["race_date"] == target
    same_day.loc[on_day, "turf_condition_code"] = "0"
    same_day.loc[on_day, "dirt_condition_code"] = "0"
    perturbed = build_features_v2(same_day)
    pd.testing.assert_frame_equal(before[source["race_date"] < target], perturbed[source["race_date"] < target])
    others = [n for n in FEATURE_NAMES_V2 if n not in TRACK_CURRENT_DEPENDENT]
    pd.testing.assert_frame_equal(before.loc[on_day, others], perturbed.loc[on_day, others])
    assert (perturbed.loc[on_day, "track_condition"] == "欠損").all()
    assert not before.loc[on_day, "track_condition"].eq("欠損").all()


def _hand_history() -> pd.DataFrame:
    rows = []
    rows += race_rows_v2(race_date="2018-01-06", place="05", race_no=1, track="1",
                         horses=[("H", "J1", 1, "0"), ("A", "J2", 2, "0")])  # 芝・良
    rows += race_rows_v2(race_date="2018-02-03", place="06", race_no=1, track_code="24", surface="ダート", track="3",
                         horses=[("H", "J1", 2, "0"), ("B", "J2", 1, "0")])  # ダート・重
    rows += race_rows_v2(race_date="2018-02-03", place="06", race_no=12, track="2",
                         horses=[("X", "J1", 1, "0"), ("Y", "J2", 2, "0")])  # 同日の後のレース（芝・稍重）
    rows += race_rows_v2(race_date="2018-03-03", place="05", race_no=1, track="3",
                         horses=[("H", "J1", 1, "0"), ("Z", "J9", 2, "0")])  # 対象（芝・重）
    return pd.DataFrame(rows)


def test_track_and_jockey_features_match_hand_calculation() -> None:
    frame = _hand_history()
    features = build_features_v2(frame)

    def row(date: str, horse: str) -> pd.Series:
        return features[(frame["race_date"] == date) & (frame["horse_id"] == horse)].iloc[0]

    h = row("2018-03-03", "H")
    assert h["track_condition"] == "重" and h["track_is_heavy"] == 1 and h["track_is_good"] == 0
    assert h["prev_track_condition"] == "重"  # 前走 2/3 ダート・重
    assert h["track_same_as_prev"] == 1 and h["track_goodness_changed"] == 0
    assert h["same_track_starts"] == 0  # 芝・重は初
    assert h["same_track_win_rate"] == pytest.approx(0.5)  # 芝の365日基準勝率（2頭立て2レース → 0.5）
    assert np.isnan(h["same_track_finish_ratio_mean"])
    assert h["heavy_track_starts"] == 1
    base = 3 / 6  # 3/3 より前の全出走6頭のうち勝ち3
    assert h["heavy_track_win_rate"] == pytest.approx((0 + K * base) / (1 + K))
    assert h["flag_no_track_history"] == 0
    jockey_rate = (2 + K * base) / (3 + K)  # J1: 1/6 勝ち、2/3 1R 2着、2/3 12R 勝ち
    assert h["jockey_place_starts_365d"] == 1  # 東京(05) は 1/6 だけ
    assert h["jockey_place_win_rate_365d"] == pytest.approx((1 + K * jockey_rate) / (1 + K))
    assert h["jockey_surface_starts_365d"] == 2  # 芝: 1/6 と 2/3 12R
    assert h["jockey_surface_win_rate_365d"] == pytest.approx((2 + K * jockey_rate) / (2 + K))
    assert h["jockey_distance_starts_365d"] == 3 and h["jockey_class_starts_365d"] == 3
    assert h["jockey_horse_starts"] == 2
    assert h["jockey_horse_win_rate"] == pytest.approx((1 + K * jockey_rate) / (2 + K))
    assert h["jockey_trainer_starts"] == 3
    assert h["jockey_trainer_win_rate"] == pytest.approx((2 + K * jockey_rate) / (3 + K))

    # 2/3 の12R: 同日の1Rの結果は騎手の集計に入らない
    x = row("2018-02-03", "X")
    base_0203 = 1 / 2
    jockey_rate_0203 = (1 + K * base_0203) / (1 + K)
    assert x["jockey_place_starts_365d"] == 0 and x["jockey_place_win_rate_365d"] == pytest.approx(jockey_rate_0203)
    assert x["jockey_surface_starts_365d"] == 1 and x["jockey_trainer_starts"] == 1
    assert x["flag_no_track_history"] == 1 and x["prev_track_condition"] == "欠損" and np.isnan(x["track_same_as_prev"])

    # 2/3 の1R の H: 前走は芝・良 → 今回ダート・重（良→道悪の変化）
    h_feb = row("2018-02-03", "H")
    assert h_feb["prev_track_condition"] == "良" and h_feb["track_same_as_prev"] == 0 and h_feb["track_goodness_changed"] == 1
    assert h_feb["heavy_track_starts"] == 0 and h_feb["same_track_starts"] == 0

    # 対象日の他のレースの結果・馬場状態を変えても（同日）、H の過去走・騎手の値は変わらない
    extra = pd.DataFrame(race_rows_v2(race_date="2018-03-03", place="05", race_no=2, track="4",
                                      horses=[("W", "J1", 1, "0"), ("V", "J2", 2, "0")]))
    with_same_day = build_features_v2(pd.concat([frame, extra], ignore_index=True))
    pd.testing.assert_series_equal(with_same_day.iloc[6], features.iloc[6])


def test_jockey_combination_window_is_365_days_and_excludes_same_day() -> None:
    rows = race_rows_v2(race_date="2018-01-01", horses=[("A", "J1", 1, "0"), ("B", "J2", 2, "0")])
    rows += race_rows_v2(race_date="2019-01-01", horses=[("C", "J1", 1, "0"), ("D", "J2", 2, "0")])  # 365日後
    rows += race_rows_v2(race_date="2019-01-01", race_no=2, horses=[("A", "J1", 2, "0"), ("E", "J2", 1, "0")])  # 同日
    rows += race_rows_v2(race_date="2019-01-02", horses=[("A", "J1", 1, "0"), ("F", "J2", 2, "0")])  # 366日後
    frame = pd.DataFrame(rows)
    features = build_features_v2(frame)
    c = features[(frame["horse_id"] == "C")].iloc[0]
    assert c["jockey_place_starts_365d"] == 1 and c["jockey_surface_starts_365d"] == 1  # 2018-01-01 を含む
    a_same_day = features[(frame["horse_id"] == "A") & (frame["race_date"] == "2019-01-01")].iloc[0]
    assert a_same_day["jockey_place_starts_365d"] == 1  # 同日の1R（C）は含めない
    assert a_same_day["jockey_horse_starts"] == 1  # 2018-01-01 の A×J1
    a_last = features[(frame["horse_id"] == "A") & (frame["race_date"] == "2019-01-02")].iloc[0]
    assert a_last["jockey_place_starts_365d"] == 2  # 2019-01-01 の2回だけ（2018-01-01 は366日前で窓の外）
    assert a_last["jockey_horse_starts"] == 2  # 対象馬との組み合わせは2017年以降の累計（窓なし）


def test_missing_track_condition_and_unknown_jockey_or_trainer() -> None:
    rows = race_rows_v2(race_date="2018-01-06", track="1", horses=[("A", "J1", 1, "0"), ("B", "J2", 2, "0")])
    rows += race_rows_v2(race_date="2018-02-03", track="0", trainer="00000",
                         horses=[("A", "J1", 1, "0"), ("B", "00000", 2, "0")])
    frame = pd.DataFrame(rows)
    features = build_features_v2(frame)
    a = features[(frame["horse_id"] == "A") & (frame["race_date"] == "2018-02-03")].iloc[0]
    assert a["track_condition"] == "欠損" and a["flag_track_condition_missing"] == 1
    assert a["track_is_good"] == 0 and a["track_is_heavy"] == 0
    assert np.isnan(a["track_same_as_prev"]) and np.isnan(a["track_goodness_changed"])
    assert a["same_track_starts"] == 0 and a["prev_track_condition"] == "良"
    assert a["jockey_trainer_starts"] == 0 and not np.isnan(a["jockey_trainer_win_rate"])  # 調教師不明 → 騎手全体の率
    b = features[(frame["horse_id"] == "B") & (frame["race_date"] == "2018-02-03")].iloc[0]
    assert b["jockey_place_starts_365d"] == 0 and np.isnan(b["jockey_place_win_rate_365d"])  # 騎手不明
