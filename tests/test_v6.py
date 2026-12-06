"""jv-features-v6（候補）のテスト: 着差の取り出し方、未来情報が入らないこと、v5 を壊していないこと。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from production_fakes import synthetic_source
from production_fakes_v2 import add_v2_columns

from keiba_ai.feature_sets import get_feature_set
from keiba_ai.production_features import MISSING_CATEGORY
from keiba_ai.production_features_v4 import build_features_v4
from keiba_ai.production_features_v5 import FEATURE_NAMES_V5, build_features_v5
from keiba_ai.production_features_v5 import definition_sha256 as v5_definition_sha256
from keiba_ai.production_features_v6 import (
    CAREER_BANDS,
    FEATURE_NAMES_V6,
    NEW_GROUPS_V6,
    NEW_SPECS_V6,
    POST_RACE_SOURCE_COLUMNS_V6,
    SOURCE_COLUMNS_V6_EXTRA,
    build_features_v6,
    career_band_index,
    career_band_labels,
    margin_to_winner,
    time_diff_seconds,
    validate_v6,
)


def add_v6_columns(source: pd.DataFrame) -> pd.DataFrame:
    """合成データに v5・v6 で使う列（走破タイム・脚質・コーナー・馬体重・着差）を足す。値はすべて架空。"""
    from keiba_ai.production_features import row_status
    from keiba_ai.production_features_v4 import _num
    from keiba_ai.production_features_v5 import run_time_seconds

    out = add_v2_columns(source).copy().reset_index(drop=True)
    numbers = _num(out["horse_number"])
    out["apprentice_code"] = "0"
    out["blinker"] = "0"
    for corner in ("corner_1_raw", "corner_2_raw", "corner_3_raw", "corner_4_raw"):
        out[corner] = [f"{int(n):02d}" if not np.isnan(n) else "00" for n in numbers]
    out["running_style"] = [str(1 + int(n) % 4) if not np.isnan(n) else "0" for n in numbers]
    position = _num(out["finish_position"])
    base = np.where(np.isnan(position), 0.0, position)
    out["run_time_raw"] = [f"1{350 + int(3 * b):03d}" for b in base]
    out["body_weight_raw"] = "480"
    out["weight_change_sign"] = "+"
    out["weight_change_raw"] = "002"

    status = row_status(out)
    seconds = run_time_seconds(out["run_time_raw"])
    winner = pd.Series(np.where(status.valid_finish.to_numpy() & (position == 1), seconds, np.nan)).groupby(
        out["race_id"].astype(str)).transform("min").to_numpy(float)
    margin = np.where(np.isnan(seconds) | np.isnan(winner), np.nan, np.maximum(seconds - winner, 0.0))
    tenths = np.where(np.isnan(margin), np.nan, np.round(margin * 10))
    out["time_diff_raw"] = ["" if np.isnan(t) else f"+{int(t):03d}" for t in tenths]
    out["margin_code"] = ["   " if np.isnan(t) or t == 0 else "K  " for t in tenths]
    return out


def _source() -> pd.DataFrame:
    return add_v6_columns(synthetic_source(years=range(2017, 2020), dates_per_year=6))


def test_time_diff_raw_is_read_as_seconds_and_winner_is_zero() -> None:
    raw = pd.Series(["+006", "-000", "+022", "-003", "", "xxxx"])
    values = time_diff_seconds(raw)
    assert values[0] == pytest.approx(0.6)
    assert values[1] == pytest.approx(0.0)  # 1着馬（2着馬との差なので負）は0にする
    assert values[2] == pytest.approx(2.2)
    assert values[3] == pytest.approx(0.0)
    assert np.isnan(values[4]) and np.isnan(values[5])


def test_margin_is_the_gap_to_the_winner_and_falls_back_to_the_raw_field() -> None:
    src = pd.DataFrame({
        "race_id": ["R1"] * 3, "run_time_raw": ["1397", "1400", ""], "finish_position": [1, 2, 3],
        "time_diff_raw": ["-000", "+003", "+015"], "abnormal_code": ["0", "0", "0"], "result_abnormal_code": ["0", "0", "0"],
        "card_abnormal_code": ["0", "0", "0"],
    })
    valid = np.array([True, True, True])
    margin = margin_to_winner(src, valid, np.array([1.0, 2.0, 3.0]))
    assert margin[0] == pytest.approx(0.0)
    assert margin[1] == pytest.approx(0.3)  # 走破タイムから計算
    assert margin[2] == pytest.approx(1.5)  # タイムが無いのでタイム差原値で補う


def test_career_bands_cover_every_start_count() -> None:
    starts = np.array([0, 1, 2, 3, 5, 6, 40, np.nan])
    labels = career_band_labels(starts)
    assert list(labels[:7]) == ["0戦", "1〜2戦", "1〜2戦", "3〜5戦", "3〜5戦", "6戦以上", "6戦以上"]
    index = career_band_index(starts)
    assert list(index[:7]) == [0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    assert np.isnan(index[7]) and labels[7] == MISSING_CATEGORY
    assert [label for _, _, label in CAREER_BANDS] == ["0戦", "1〜2戦", "3〜5戦", "6戦以上"]


def test_v6_keeps_v5_features_unchanged() -> None:
    """v6 の表の v5 部分は v5 の関数の出力と同じ（v5 は壊れていない）。"""
    source = _source()
    v5 = build_features_v5(source, v4=build_features_v4(source))
    v6 = build_features_v6(source, v5=v5)
    assert FEATURE_NAMES_V6[: len(FEATURE_NAMES_V5)] == FEATURE_NAMES_V5
    pd.testing.assert_frame_equal(v6.loc[:, list(FEATURE_NAMES_V5)], v5.loc[:, list(FEATURE_NAMES_V5)])
    assert get_feature_set("jv-features-v5").definition_sha256() == v5_definition_sha256()


def test_v6_specs_are_leak_checked_and_grouped() -> None:
    validate_v6()  # 元列の判明時点の検査（着差は過去走の集計にだけ使う）
    assert set(NEW_GROUPS_V6) == {s.group for s in NEW_SPECS_V6}
    assert SOURCE_COLUMNS_V6_EXTRA == ("time_diff_raw", "margin_code") == POST_RACE_SOURCE_COLUMNS_V6
    # 着差を使う特徴量は、当該レースの列を1つも使っていない
    for spec in NEW_SPECS_V6:
        if spec.group in ("margin", "performance", "trip"):
            assert spec.current_sources == ()
    assert not any(word in name for name in FEATURE_NAMES_V6 for word in ("weather", "odds", "popularity", "payout"))


def test_v6_features_do_not_use_the_result_of_the_target_day() -> None:
    """対象日の結果・着差を空にしても、その日の行の特徴量が変わらないこと（未来情報が入っていない）。"""
    from keiba_ai.production_service_v2 import POST_RACE_SOURCE_COLUMNS_V2

    source = _source()
    full = build_features_v6(source)
    last_day = str(source["race_date"].max())
    cut = source.copy()
    on_date = cut["race_date"] == last_day
    assert on_date.any()
    blank = list(dict.fromkeys(c for c in (*POST_RACE_SOURCE_COLUMNS_V2, *POST_RACE_SOURCE_COLUMNS_V6) if c in cut.columns))
    cut.loc[on_date, blank] = None
    partial = build_features_v6(cut)
    index = on_date[on_date].index
    feature_set = get_feature_set("jv-features-v6")
    mismatched: dict[str, int] = {}
    for name in FEATURE_NAMES_V6:
        left, right = full.loc[index, name], partial.loc[index, name]
        if name in feature_set.categorical:
            count = int((left.astype(str).to_numpy() != right.astype(str).to_numpy()).sum())
        else:
            count = int((~np.isclose(left.to_numpy(dtype=float), right.to_numpy(dtype=float), equal_nan=True)).sum())
        if count:
            mismatched[name] = count
    assert mismatched == {}


def test_margin_features_only_look_at_earlier_races() -> None:
    """馬ごとに、前走の着差が「その日より前の最後の出走」の値になっていること。"""
    source = _source()
    features = build_features_v6(source)
    from keiba_ai.production_features import row_status
    from keiba_ai.production_features_v4 import _num

    status = row_status(source)
    margin = margin_to_winner(source.reset_index(drop=True), status.valid_finish.to_numpy(), _num(source["finish_position"]))
    table = pd.DataFrame({"horse_id": source["horse_id"].to_numpy(), "race_date": source["race_date"].to_numpy(),
                          "started": status.started.to_numpy(), "margin": margin,
                          "prev": features["prev_margin_seconds"].to_numpy(float)}).sort_values(["horse_id", "race_date"])
    checked = 0
    for _, rows in table.groupby("horse_id"):
        started = rows[rows["started"]]
        # 同じ日に2回出走した馬はその日の最後の走りを「前走」とみなす（_cumulative_before と同じ規則）
        by_day = started.groupby("race_date").last()
        previous = None
        for day, row in by_day.iterrows():
            if previous is not None and not np.isnan(previous):
                assert row["prev"] == pytest.approx(previous), f"{day}"
                checked += 1
            previous = row["margin"]
    assert checked > 50


def test_v6_feature_set_is_registered_and_v5_stays_registered() -> None:
    v5, v6 = get_feature_set("jv-features-v5"), get_feature_set("jv-features-v6")
    assert v6.version == "jv-features-v6" and set(v5.feature_names) < set(v6.feature_names)
    assert v5.definition_sha256() != v6.definition_sha256()
    assert set(v6.numeric) | set(v6.categorical) == set(v6.feature_names)
    # v6 で増えたのは数値だけ（v5 の学習コードをそのまま使うため）
    assert set(v6.categorical) == set(v5.categorical)


def test_lap_statistics_reads_raw_laps_and_ignores_unset() -> None:
    from keiba_ai.production_features_v6 import lap_statistics

    std, mid = lap_statistics(pd.Series(["123,110,118,120,119,121,124", "", None, "0,0,0", "120,130"]))
    assert std[0] == pytest.approx(np.std(np.array([12.3, 11.0, 11.8, 12.0, 11.9, 12.1, 12.4])))
    assert mid[0] == pytest.approx(np.mean([11.8, 12.0, 11.9]))  # 最初と最後の2本を除いた中盤
    assert np.isnan(std[1]) and np.isnan(std[2]) and np.isnan(std[3])  # 未設定・0は欠損
    assert np.isnan(std[4])  # 3本未満は使わない


def _with_laps(source: pd.DataFrame) -> pd.DataFrame:
    """レースごとに前3F・後3F・ラップ原値を付ける（前傾・後傾が交互になるようにする）。"""
    out = source.copy().reset_index(drop=True)
    races = sorted(out["race_id"].unique())
    shape = {race: (0.9 if i % 2 == 0 else -0.9) for i, race in enumerate(races)}  # 正なら前傾
    first = out["race_id"].map(lambda r: 34.0 + shape[r] / 2)
    last = out["race_id"].map(lambda r: 34.0 - shape[r] / 2)
    out["race_first_3f_seconds"] = first.to_numpy(float)
    out["race_last_3f_seconds"] = last.to_numpy(float)
    out["lap_times_raw"] = out["race_id"].map(lambda r: "120,118,119,121,120,122" if shape[r] > 0 else "126,120,118,117,116,115")
    return out


def test_lap_features_use_only_earlier_races_and_read_the_pace_shape() -> None:
    source = _with_laps(_source())
    features = build_features_v6(source)
    from keiba_ai.production_features import row_status

    status = row_status(source)
    shape = (source["race_first_3f_seconds"] - source["race_last_3f_seconds"]).to_numpy(float)
    table = pd.DataFrame({"horse_id": source["horse_id"].to_numpy(), "race_date": source["race_date"].to_numpy(),
                          "started": status.started.to_numpy(), "shape": shape,
                          "prev": features["prev_race_pace_shape"].to_numpy(float)}).sort_values(["horse_id", "race_date"])
    checked = 0
    for _, rows in table.groupby("horse_id"):
        by_day = rows[rows["started"]].groupby("race_date").last()
        previous = None
        for day, row in by_day.iterrows():
            if previous is not None and not np.isnan(previous):
                assert row["prev"] == pytest.approx(previous), f"{day}"
                checked += 1
            previous = row["shape"]
    assert checked > 50
    # 前傾・後傾の適性が作られている（ラップが入っていれば欠損ではなくなる）
    assert features["fast_pace_fit"].notna().any() and features["slow_pace_fit"].notna().any()
    assert features["last5_lap_variation_mean"].notna().any()
    assert features["lap_fit_gap"].equals(features["fast_pace_fit"] - features["slow_pace_fit"])


def test_lap_features_are_missing_when_laps_are_not_imported() -> None:
    """ラップ未取り込みでも例外にならず、ラップの特徴量だけが欠損になる。"""
    source = _source()  # ラップ列なし
    features = build_features_v6(source)
    lap_names = [s.name for s in NEW_SPECS_V6 if s.group == "lap"]
    assert lap_names and features[lap_names].isna().all().all()
    assert features["prev_margin_seconds"].notna().any()  # 着差などは作られている
