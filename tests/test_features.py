"""未来情報が説明変数に混入しないことを確認するテスト。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_frame

from keiba_ai.errors import LeakageError
from keiba_ai.features import (
    FEATURE_NAMES,
    FEATURE_SPECS,
    FORBIDDEN_FEATURE_NAMES,
    assert_no_leakage,
    build_features,
    validate_feature_specs,
)
from keiba_ai.target_columns import SPEC_BY_NAME, Timing


def test_feature_specs_are_valid() -> None:
    validate_feature_specs()


def test_post_race_values_and_odds_are_not_features() -> None:
    blocked = {
        "finish_position", "finish_position_raw", "arrival_position", "margin_time", "run_time", "last_3f",
        "last_3f_raw", "corner_1", "corner_4", "prize", "popularity", "win_odds_final", "win_odds_final_raw",
        "pci", "abnormal_code_raw",
    }
    assert blocked <= FORBIDDEN_FEATURE_NAMES
    assert not blocked & set(FEATURE_NAMES)
    assert not any("odds" in name for name in FEATURE_NAMES)


def test_current_race_features_use_only_pre_race_columns() -> None:
    for spec in FEATURE_SPECS:
        if spec.origin == "current_race":
            assert all(SPEC_BY_NAME[s].timing is Timing.PRE_RACE for s in spec.source_columns), spec.name


@pytest.mark.parametrize("column", ["win_odds_final", "finish_position", "popularity", "last_3f_raw", "pci"])
def test_assert_no_leakage_rejects_forbidden_columns(column: str) -> None:
    with pytest.raises(LeakageError):
        assert_no_leakage([*FEATURE_NAMES, column])


def test_assert_no_leakage_rejects_unregistered_columns() -> None:
    with pytest.raises(LeakageError, match="登録されていない"):
        assert_no_leakage([*FEATURE_NAMES, "my_new_feature"])


def test_changing_results_on_or_after_target_date_does_not_change_features() -> None:
    frame = synthetic_frame(n_dates=6)
    target_date = sorted(frame["race_date"].unique())[3]
    before = build_features(frame)

    changed = frame.copy()
    later = changed["race_date"] >= target_date  # 当日（同日の先行レースを含む）以降の結果を改変
    rng = np.random.default_rng(99)
    changed.loc[later, "finish_position"] = rng.integers(1, 9, later.sum())
    changed.loc[later, "abnormal_code_raw"] = "4"
    changed.loc[later, "last_3f_raw"] = "99.9"
    changed.loc[later, "win_odds_final"] = 999.9
    after = build_features(changed)

    on_date = frame["race_date"] <= target_date
    pd.testing.assert_frame_equal(before[on_date], after[on_date])


def test_changing_odds_does_not_change_any_feature() -> None:
    frame = synthetic_frame(n_dates=4)
    changed = frame.assign(win_odds_final=1.0, win_odds_final_raw="1.0")
    pd.testing.assert_frame_equal(build_features(frame), build_features(changed))


def _history_frame() -> pd.DataFrame:
    base = {
        "place_code": "05", "race_name": "架空", "class_code": "23", "sex": "牡", "age": 3,
        "carried_weight": 56.0, "abnormal_code_raw": "0", "win_odds_final_raw": "2.0", "win_odds_final": 2.0,
    }
    rows = [
        # 1走目: 3頭中2着、上がり最速
        ("R1", "2017-01-05", "01", "H", "J1", "ダ", 1600, 3, 2, "35.0"),
        ("R1", "2017-01-05", "02", "X", "J2", "ダ", 1600, 3, 1, "36.0"),
        ("R1", "2017-01-05", "03", "Y", "J3", "ダ", 1600, 3, 3, "37.0"),
        # 2走目: 14日後、芝1800
        ("R2", "2017-01-19", "01", "H", "J2", "芝", 1800, 2, 1, "34.0"),
        ("R2", "2017-01-19", "02", "Z", "J1", "芝", 1800, 2, 2, "35.0"),
    ]
    return pd.DataFrame([
        base | {
            "race_id": r, "race_date": d, "horse_number": n, "horse_id": h, "jockey_id": j, "surface": s,
            "distance_m": dist, "field_size": fs, "finish_position": pos, "finish_position_raw": str(pos),
            "last_3f_raw": l3f,
        }
        for r, d, n, h, j, s, dist, fs, pos, l3f in rows
    ])


def test_race_stopped_run_is_a_start_but_not_a_finish_history() -> None:
    frame = _history_frame()
    stopped = frame["horse_id"] == "H"
    first_run = stopped & (frame["race_id"] == "R1")
    frame.loc[first_run, ["finish_position", "finish_position_raw", "abnormal_code_raw", "last_3f_raw"]] = [0, "0", "4", "0"]
    frame.loc[(frame["race_id"] == "R1") & (frame["horse_id"] == "Y"), "finish_position"] = 2
    frame.loc[first_run, "surface"] = "芝"
    frame.loc[first_run, "distance_m"] = 1800

    features = build_features(frame)
    second = features.iloc[3]
    assert second["hist_starts"] == 0  # 完走着順のある過去走は無い
    assert second["flag_no_history"] == 1
    assert np.isnan(second["prev_finish_ratio"])
    assert second["same_cond_starts"] == 1  # 出走数には数える（競走中止は負け）
    # R1の着順比率は完走2頭で計算される（Yは(2-1)/(2-1)=1.0）
    y_next = build_features(pd.concat([frame, frame[frame["horse_id"] == "Y"].assign(
        race_id="R3", race_date="2017-01-26", finish_position=1, finish_position_raw="1")], ignore_index=True))
    assert y_next.iloc[-1]["prev_finish_ratio"] == pytest.approx(1.0)


def test_history_features_are_computed_from_previous_race() -> None:
    features = build_features(_history_frame())
    first = features.iloc[0]
    assert first["hist_starts"] == 0
    assert first["flag_no_history"] == 1
    assert np.isnan(first["prev_finish_ratio"])

    second = features.iloc[3]
    assert second["hist_starts"] == 1
    assert second["prev_finish_ratio"] == pytest.approx(0.5)  # (2-1)/(3-1)
    assert second["days_since_prev"] == 14
    assert second["prev_distance_diff"] == 200
    assert second["prev_surface_changed"] == 1
    assert second["prev_last3f_rank_ratio"] == pytest.approx(0.0)
    assert second["same_cond_starts"] == 0  # 芝ダートが違う
    # 騎手J2は前走日に1戦1勝。基準勝率は前日までの全体 1/3
    assert second["jockey_starts_365d"] == 1
    assert second["jockey_win_rate_365d"] == pytest.approx((1 + 20 / 3) / (1 + 20))
