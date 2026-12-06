from __future__ import annotations

import pytest
from conftest import synthetic_frame

from keiba_ai.errors import InsufficientDataError
from keiba_ai.split import split_by_date


def test_split_is_chronological_and_disjoint() -> None:
    dates = [f"2017-01-{d:02d}" for d in (29, 5, 7, 8, 14, 15, 16, 17, 21, 22, 28)]  # 並びは不同
    split = split_by_date(dates)
    assert split.train_dates == ("2017-01-05", "2017-01-07", "2017-01-08", "2017-01-14", "2017-01-15", "2017-01-16", "2017-01-17")
    assert split.valid_dates == ("2017-01-21", "2017-01-22")
    assert split.test_dates == ("2017-01-28", "2017-01-29")
    assert max(split.train_dates) < min(split.valid_dates)
    assert max(split.valid_dates) < min(split.test_dates)


def test_split_is_deterministic_and_never_divides_a_race() -> None:
    frame = synthetic_frame(n_dates=10)
    split = split_by_date(frame["race_date"])
    assert split == split_by_date(frame["race_date"].sample(frac=1, random_state=1))
    labels = frame.assign(part=frame["race_date"].map(split.label))
    assert (labels.groupby("race_id")["part"].nunique() == 1).all()


def test_split_needs_at_least_three_dates() -> None:
    with pytest.raises(InsufficientDataError):
        split_by_date(["2017-01-05", "2017-01-06"])
