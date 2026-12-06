from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_frame

from keiba_ai.errors import InsufficientDataError
from keiba_ai.metrics import normalize_within_race, top_pick_win_recovery
from keiba_ai.train import data_period_days, ensure_training_period, prepare_training_data, run_baseline


def test_short_period_is_blocked_without_flag() -> None:
    dates = ["2017-01-05", "2017-01-29"]
    assert data_period_days(dates) == 25
    with pytest.raises(InsufficientDataError, match="365日"):
        ensure_training_period(dates, allow_smoke_test=False)
    assert ensure_training_period(dates, allow_smoke_test=True) is True


def test_long_period_is_not_smoke_test() -> None:
    assert ensure_training_period(["2017-01-01", "2017-12-31"], allow_smoke_test=False) is False


def test_prepare_excludes_abnormal_rows_and_non_target_races() -> None:
    frame = synthetic_frame(n_dates=3)
    first_race = frame["race_id"].iloc[0]
    second_race = frame["race_id"].unique()[1]
    frame.loc[frame["race_id"] == first_race, "race_name"] = "新馬"
    frame.loc[(frame["race_id"] == second_race) & (frame["horse_number"] == "03"), ["finish_position", "abnormal_code_raw"]] = [0, "1"]
    third_race = frame["race_id"].unique()[2]
    frame.loc[(frame["race_id"] == third_race) & (frame["finish_position"] == 2), "finish_position"] = 1  # 同着

    prepared = prepare_training_data(frame)
    data = prepared.dataset
    assert first_race not in set(data["race_id"])
    assert third_race not in set(data["race_id"])
    assert not ((data["race_id"] == second_race) & (data["horse_number"] == "03")).any()
    assert prepared.excluded_rows_by_abnormal_code == {"1": 1}
    assert prepared.excluded_races_by_reason == {"予測対象外（新馬戦）": 1, "1着が1頭ではない（同着など）": 1}
    assert (data.groupby("race_id")["target"].sum() == 1).all()


def _set_code(frame: pd.DataFrame, race_id: str, horse_number: str, code: str, finish: int = 0) -> None:
    rows = (frame["race_id"] == race_id) & (frame["horse_number"] == horse_number)
    frame.loc[rows, ["finish_position", "finish_position_raw", "abnormal_code_raw"]] = [finish, str(finish), code]


def _loser(frame: pd.DataFrame, race_id: str) -> str:
    rows = frame[(frame["race_id"] == race_id) & (frame["finish_position"] != 1)]
    return str(rows["horse_number"].iloc[0])


def test_race_stopped_horse_stays_as_target_zero() -> None:
    frame = synthetic_frame(n_dates=3)
    race_id, other = frame["race_id"].unique()[:2]
    stopped_no, disqualified_no = _loser(frame, race_id), _loser(frame, other)
    _set_code(frame, race_id, stopped_no, "4")  # 競走中止
    _set_code(frame, other, disqualified_no, "5")  # 失格

    prepared = prepare_training_data(frame)
    data = prepared.dataset
    stopped = data[(data["race_id"] == race_id) & (data["horse_number"] == stopped_no)]
    assert len(stopped) == 1
    assert stopped["target"].iloc[0] == 0
    assert stopped["abnormal_code_raw"].iloc[0] == "4"
    disqualified = data[(data["race_id"] == other) & (data["horse_number"] == disqualified_no)]
    assert disqualified["target"].tolist() == [0]
    assert (data["race_id"] == race_id).sum() == 8  # 中止の馬を含めて全頭残る
    assert prepared.included_abnormal_rows_by_code == {"4": 1, "5": 1}
    assert prepared.excluded_rows_by_abnormal_code == {}
    assert race_id in set(data["race_id"])


@pytest.mark.parametrize("code", ["1", "2", "3"])
def test_scratched_and_excluded_horses_are_removed(code: str) -> None:
    frame = synthetic_frame(n_dates=3)
    race_id = frame["race_id"].iloc[0]
    loser = _loser(frame, race_id)
    _set_code(frame, race_id, loser, code)

    prepared = prepare_training_data(frame)
    data = prepared.dataset
    assert not ((data["race_id"] == race_id) & (data["horse_number"] == loser)).any()
    assert (data["race_id"] == race_id).sum() == 7  # レース自体は残る
    assert prepared.excluded_rows_by_abnormal_code == {code: 1}


def test_recovery_does_not_buy_refund_target_horses() -> None:
    frame = pd.DataFrame({
        "race_id": ["A", "A", "A"],
        "horse_number": ["01", "02", "03"],
        "p": [0.9, 0.05, 0.05],
        "target": [0, 1, 0],
        "abnormal_code_raw": ["1", "0", "4"],  # 推定勝率1位は出走取消
        "win_odds_final": [None, 8.0, 20.0],
    })
    result = top_pick_win_recovery(frame, "p")
    assert result["bets"] == 1
    assert result["stake_yen"] == 100
    assert result["hits"] == 1  # 次点（同率なら馬番の小さい02）を購入
    assert result["payout_yen"] == pytest.approx(800)
    assert result["refund_rows_excluded"] == 1
    assert result["refund_yen"] == 0


def test_normalized_probabilities_sum_to_one_per_race() -> None:
    race_ids = pd.Series(["A", "A", "A", "B", "B"])
    p = normalize_within_race(race_ids, np.array([0.1, 0.2, 0.3, 0.05, 0.15]))
    assert p[:3].sum() == pytest.approx(1.0)
    assert p[3:].sum() == pytest.approx(1.0)


def test_top_pick_recovery_breaks_ties_by_horse_number() -> None:
    frame = pd.DataFrame({
        "race_id": ["A", "A", "B", "B"],
        "horse_number": ["02", "01", "01", "02"],
        "p": [0.5, 0.5, 0.4, 0.6],
        "target": [0, 1, 1, 0],
        "win_odds_final": [3.0, 4.5, 2.0, 1.5],
    })
    result = top_pick_win_recovery(frame, "p")
    assert result["bets"] == 2
    assert result["hits"] == 1  # Aは馬番01（的中）、Bは馬番02（不的中）
    assert result["payout_yen"] == pytest.approx(450)
    assert result["recovery_rate_pct"] == pytest.approx(225.0)


def test_smoke_training_runs_and_is_labeled(tmp_path: Path) -> None:
    frame = synthetic_frame(n_dates=12)
    report = run_baseline(frame, allow_smoke_test=True, models_dir=tmp_path)
    assert report.is_smoke_test
    assert report.model_path.is_file()
    saved = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert saved["is_smoke_test"] is True
    assert "動作確認用" in saved["notice"]
    assert saved["selected_c"] in (0.01, 0.1, 1.0, 10.0)
    assert max(saved["split"]["train_dates"]) < min(saved["split"]["valid_dates"])
    assert max(saved["split"]["valid_dates"]) < min(saved["split"]["test_dates"])
    assert not any("odds" in f for f in saved["features"])
