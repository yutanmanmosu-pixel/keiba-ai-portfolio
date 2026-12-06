"""本番モデルの特徴量: 未来情報の混入防止、手計算との一致、異常コード・同着・事後失格の扱い（すべて架空データ）。"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from production_fakes import race_rows, synthetic_source

from keiba_ai.eligibility import is_model_target_row, is_refund_target, is_valid_finish_for_history
from keiba_ai.errors import LeakageError
from keiba_ai.history_schema import TABLE_TIMING, column_timing
from keiba_ai.production_features import (
    _SOURCE_SQL,
    FEATURE_NAMES,
    FEATURE_SPECS,
    FeatureSpec,
    SHRINK_PRIOR_STARTS,
    assert_model_columns,
    build_production_features,
    prepare_model_dataset,
    row_status,
    validate_feature_specs,
)
from keiba_ai.production_service import POST_RACE_SOURCE_COLUMNS


def test_current_race_features_use_only_pre_race_columns() -> None:
    validate_feature_specs()
    for spec in FEATURE_SPECS:
        for source in spec.sources:
            table, column = source.split(".")
            timing = column_timing(table, column)
            assert timing in ({"pre_race"} if spec.origin == "current_race" else {"pre_race", "historical_result"}), spec.name
            # jv-features-v1 は市場（オッズ・人気）・払戻・モデル出力・当日発表・管理情報の表を参照しない
            assert TABLE_TIMING[table] not in {"market", "settlement", "model_output", "race_day", "operational"}, spec.name
    assert not any(word in name for name in FEATURE_NAMES for word in ("odds", "popularity", "payout", "weight_change"))


@pytest.mark.parametrize(
    ("origin", "source", "message"),
    [
        ("history", "jv_final_win_odds.win_odds", "market"),
        ("history", "odds_snapshots.odds", "market"),
        ("history", "jv_payouts.payout_yen", "settlement"),
        ("history", "win_predictions.win_probability", "model_output"),
        ("history", "jv_horse_weights.weight_kg", "race_day"),
        ("history", "results.win_odds_final", "market"),
        ("current_race", "jv_runner_results.finish_position", "historical_result"),
        ("current_race", "jv_races.starters_count", "historical_result"),
        ("current_race", "jv_runners.body_weight_raw", "race_day"),
        ("history", "my_new_table.value", "登録されていません"),
    ],
)
def test_feature_specs_reject_market_settlement_model_output_and_unregistered(origin: str, source: str, message: str) -> None:
    spec = FeatureSpec("my_candidate_feature", "numeric", origin, (source,), "検査用")  # type: ignore[arg-type]
    with pytest.raises(LeakageError, match=message):
        validate_feature_specs((*FEATURE_SPECS, spec))


def test_feature_source_sql_reads_only_registered_tables_and_hides_market_columns() -> None:
    tables = set(re.findall(r"(?:FROM|JOIN)\s+(\w+)", _SOURCE_SQL))
    assert tables <= set(TABLE_TIMING)
    # 市場・払戻の表から読む列は、説明変数に使えない名前（禁止名）でだけ出てくる
    for column in ("final_win_odds", "final_popularity", "win_payout_yen", "has_payout", "result_abnormal_code"):
        with pytest.raises(LeakageError):
            assert_model_columns([*FEATURE_NAMES, column])


@pytest.mark.parametrize("column", ["final_win_odds", "finish_position", "result_abnormal_code", "win_payout_yen",
                                    "final_popularity", "last_3f_raw", "my_new_feature"])
def test_model_columns_reject_post_race_market_and_unregistered(column: str) -> None:
    with pytest.raises(LeakageError):
        assert_model_columns([*FEATURE_NAMES, column])


def test_vectorized_status_matches_eligibility_rules() -> None:
    codes = ["0", "1", "2", "3", "4", "5", "6", "7", "8", None]
    positions = [None, 0, 1, 2]
    frame = pd.DataFrame([(c, p) for c in codes for p in positions], columns=["result_abnormal_code", "finish_position"])
    status = row_status(frame)
    for i, (code, position) in enumerate(zip(frame["result_abnormal_code"], frame["finish_position"])):
        if code is None:
            assert not status.started[i] and not status.has_result[i]
            continue
        assert status.started[i] == is_model_target_row(code, position)
        assert status.valid_finish[i] == is_valid_finish_for_history(code, position)
        assert status.refund[i] == is_refund_target(code)


def test_results_on_or_after_target_date_do_not_change_features() -> None:
    source = synthetic_source(years=range(2017, 2020), dates_per_year=6)
    dates = sorted(source["race_date"].unique())
    target = dates[len(dates) // 2]
    before = build_production_features(source)

    changed = source.copy()
    later = changed["race_date"] >= target  # 当日（同日の先行レースを含む）以降
    rng = np.random.default_rng(7)
    changed.loc[later, "finish_position"] = rng.integers(1, 9, later.sum())
    changed.loc[later, "result_abnormal_code"] = rng.choice(["0", "1", "4", "5", "7"], later.sum())
    changed.loc[later, "last_3f_raw"] = "999"
    changed.loc[later, "final_win_odds"] = 1.0
    changed.loc[later, "win_payout_yen"] = 99999
    after = build_production_features(changed)

    until = source["race_date"] <= target
    pd.testing.assert_frame_equal(before[until], after[until])


def test_odds_popularity_and_payouts_never_change_features() -> None:
    source = synthetic_source(years=range(2017, 2019), dates_per_year=4)
    changed = source.assign(final_win_odds=1.5, final_popularity=1, win_payout_yen=150.0, has_payout=0)
    pd.testing.assert_frame_equal(build_production_features(source), build_production_features(changed))


def test_race_card_without_results_gets_the_same_features_as_training() -> None:
    """予測（結果のない出馬表）と学習（結果あり）で、同じ関数から同じ特徴量になる。"""
    source = synthetic_source(years=range(2017, 2019), dates_per_year=6)
    last_date = source["race_date"].max()
    card = source.copy()
    on_last = card["race_date"] == last_date
    card.loc[on_last, list(POST_RACE_SOURCE_COLUMNS)] = None
    training = build_production_features(source)[on_last]
    prediction = build_production_features(pd.concat([card[~on_last], card[on_last]]))[on_last]
    pd.testing.assert_frame_equal(training, prediction)


def _history() -> pd.DataFrame:
    rows = []
    # 1日目: H は5頭中2着（上がり2位タイ）。J1 騎乗
    rows += race_rows(race_date="2018-01-06", race_no=1, distance=1600, horses=[
        ("A", "J2", 1, "0"), ("H", "J1", 2, "0"), ("B", "J3", 3, "0"), ("C", "J3", 4, "0"), ("D", "J3", 5, "0")])
    # 2日目の1R: H が競走中止（出走数には数えるが完走着順にはしない）。同日の12Rは同日の先行結果を使わない
    rows += race_rows(race_date="2018-02-03", race_no=1, distance=1800, horses=[
        ("H", "J1", None, "4"), ("A", "J1", 1, "0"), ("B", "J2", 2, "0")])
    rows += race_rows(race_date="2018-02-03", race_no=12, distance=1800, horses=[
        ("X", "J1", 1, "0"), ("Y", "J2", 2, "0")])
    # 出走取消（数えない）
    rows += race_rows(race_date="2018-02-10", race_no=1, horses=[("H", "J1", None, "1"), ("A", "J2", 1, "0"),
                                                                 ("B", "J3", 2, "0")])
    # 対象: 3日目、ダート2000m、J1
    rows += race_rows(race_date="2018-03-03", race_no=1, track_code="24", surface="ダート", distance=2000,
                      horses=[("H", "J1", 1, "0"), ("Z", "J9", 2, "0")])
    frame = pd.DataFrame(rows)
    frame.loc[(frame["race_date"] == "2018-01-06") & (frame["horse_id"] == "H"), "last_3f_raw"] = "343"  # A(341)の次
    frame.loc[(frame["race_date"] == "2018-01-06") & (frame["horse_id"] == "B"), "last_3f_raw"] = "343"  # H と同タイム
    return frame


def test_history_features_match_hand_calculation() -> None:
    frame = _history()
    features = build_production_features(frame)
    h = features[(frame["race_date"] == "2018-03-03") & (frame["horse_id"] == "H")].iloc[0]
    assert h["career_starts"] == 2  # 1/6 完走と 2/3 競走中止。2/10 の取消は数えない
    assert h["flag_no_history"] == 0
    assert h["flag_prev_not_finished"] == 1  # 前走（2/3）は競走中止
    assert np.isnan(h["prev_finish_ratio"])
    assert h["days_since_prev"] == 28
    assert h["prev_distance_diff"] == 200
    assert h["prev_surface_changed"] == 1
    assert np.isnan(h["prev_last3f_rank_ratio"]) and h["flag_prev_last3f_missing"] == 1
    assert h["last3_valid_count"] == 1
    assert h["last3_finish_ratio_mean"] == pytest.approx((2 - 1) / (5 - 1))
    assert h["same_cond_starts"] == 0  # ダートは初

    # 2/3 の12R（同日の後のレース）: 同日の1Rの結果は騎手成績に入らない
    x = features[(frame["race_date"] == "2018-02-03") & (frame["horse_id"] == "X")].iloc[0]
    assert x["jockey_starts_365d"] == 1  # J1 は 1/6 の1回だけ（2/3 の1Rは同日なので数えない）
    base = 1 / 5  # 1/6 の全出走5頭のうち勝ち1
    assert x["jockey_win_rate_365d"] == pytest.approx((0 + SHRINK_PRIOR_STARTS * base) / (1 + SHRINK_PRIOR_STARTS))

    # 2/3 の H: 前走 1/6 の上がり順位は 341(A)=1位、343(H,B)=2.5位 → (2.5-1)/(5-1)
    h_feb = features[(frame["race_date"] == "2018-02-03") & (frame["horse_id"] == "H")].iloc[0]
    assert h_feb["prev_last3f_rank_ratio"] == pytest.approx(1.5 / 4)
    assert h_feb["prev_finish_ratio"] == pytest.approx(0.25)
    assert h_feb["same_cond_starts"] == 1  # 芝1600 → 芝1800（差200m以内）
    assert h_feb["same_cond_win_rate"] == pytest.approx((0 + SHRINK_PRIOR_STARTS * base) / (1 + SHRINK_PRIOR_STARTS))


def test_jockey_window_includes_365_days_and_excludes_older() -> None:
    rows = race_rows(race_date="2018-01-01", horses=[("A", "J1", 1, "0"), ("B", "J2", 2, "0")])
    rows += race_rows(race_date="2019-01-01", horses=[("C", "J1", 1, "0"), ("D", "J2", 2, "0")])  # 365日後
    rows += race_rows(race_date="2019-01-02", horses=[("E", "J1", 1, "0"), ("F", "J2", 2, "0")])  # 366日後
    frame = pd.DataFrame(rows)
    features = build_production_features(frame)
    assert features.loc[frame["horse_id"] == "C", "jockey_starts_365d"].item() == 1
    assert features.loc[frame["horse_id"] == "E", "jockey_starts_365d"].item() == 1  # 2019-01-01 の1回だけ
    assert features.loc[frame["horse_id"] == "A", "flag_jockey_no_history"].item() == 1


def test_dataset_rules_for_codes_dead_heat_newcomer_and_disqualification_payout() -> None:
    rows = []
    rows += race_rows(race_date="2018-05-05", race_no=1, horses=[
        ("S1", "J1", None, "1"), ("S2", "J1", 1, "0"), ("S3", "J2", 2, "0"), ("S4", "J3", None, "4"), ("S5", "J3", None, "5")])
    rows += race_rows(race_date="2018-05-05", race_no=2, horses=[("T1", "J1", 1, "0"), ("T2", "J2", 1, "0"), ("T3", "J3", 3, "0")])
    rows += race_rows(race_date="2018-05-05", race_no=3, condition="701", horses=[("N1", "J1", 1, "0"), ("N2", "J2", 2, "0")])
    rows += race_rows(race_date="2018-05-05", race_no=4, track_code="54", surface="障害", horses=[("O1", "J1", 1, "0"), ("O2", "J2", 2, "0")])
    # 事後失格: 入線1着の D1 が失格(5)、公式1着は D2。単勝払戻は D1 に付いたまま
    dq = race_rows(race_date="2018-05-05", race_no=5, horses=[("D1", "J1", None, "5"), ("D2", "J2", 1, "0"), ("D3", "J3", 2, "0")])
    dq[0]["win_payout_yen"], dq[1]["win_payout_yen"] = 170.0, None
    rows += dq
    rows += race_rows(race_date="2018-05-05", race_no=6, data_kubun="9", horses=[("C1", "J1", None, "0"), ("C2", "J2", None, "0")])
    source = pd.DataFrame(rows)
    dataset = prepare_model_dataset(source, build_production_features(source), "2018-01-01", "2018-12-31")
    frame = dataset.frame.set_index("horse_id")

    assert set(frame.index) == {"S2", "S3", "S4", "S5", "D1", "D2", "D3"}
    assert frame.loc[["S4", "S5"], "target"].tolist() == [0, 0]  # 競走中止・失格は負けとして残す
    assert dataset.rows_by_code == {"1": 1}
    assert dataset.kept_abnormal_rows == {"4": 1, "5": 2}
    assert dataset.races_by_reason == {"1着同着・1着なし": 1, "新馬戦": 1, "障害": 1, "レース中止": 1}
    assert frame.loc["D2", "target"] == 1 and frame.loc["D1", "target"] == 0  # ラベルは最終公式着順
    assert frame.loc["D1", "win_payout_yen"] == 170.0 and np.isnan(frame.loc["D2", "win_payout_yen"])  # 払戻は HR のまま
    assert (dataset.frame.groupby("race_id")["target"].sum() == 1).all()
