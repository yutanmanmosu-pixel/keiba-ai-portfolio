"""日付順のデータ分割。ランダム分割は使わない。

分割は開催日単位で行うため、同じレースの馬が別の期間に分かれることはない。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from keiba_ai.errors import InsufficientDataError


@dataclass(frozen=True)
class DateSplit:
    train_dates: tuple[str, ...]
    valid_dates: tuple[str, ...]
    test_dates: tuple[str, ...]

    def label(self, race_date: str) -> str:
        if race_date in self.train_dates:
            return "train"
        if race_date in self.valid_dates:
            return "valid"
        if race_date in self.test_dates:
            return "test"
        raise KeyError(race_date)


def split_by_date(
    race_dates: Iterable[str], valid_fraction: float = 0.2, test_fraction: float = 0.2
) -> DateSplit:
    """古い順に 学習 → 検証 → テスト へ開催日を割り当てる。日付は YYYY-MM-DD 文字列。"""
    dates = sorted(set(race_dates))
    n_test = max(1, round(len(dates) * test_fraction))
    n_valid = max(1, round(len(dates) * valid_fraction))
    n_train = len(dates) - n_valid - n_test
    if n_train < 1:
        raise InsufficientDataError(
            f"開催日が{len(dates)}日しかなく、学習・検証・テストの3期間に分けられません。",
            "もっと長い期間のデータを取り込んでください。",
        )
    return DateSplit(
        train_dates=tuple(dates[:n_train]),
        valid_dates=tuple(dates[n_train : n_train + n_valid]),
        test_dates=tuple(dates[n_train + n_valid :]),
    )
