from __future__ import annotations

import pytest

from keiba_ai.errors import SourceFormatError
from keiba_ai.ids import build_race_id, expand_two_digit_year, parse_target_row_id


def test_expand_two_digit_year() -> None:
    assert expand_two_digit_year("17") == 2017
    assert expand_two_digit_year("05") == 2005
    assert expand_two_digit_year("86") == 1986
    with pytest.raises(SourceFormatError):
        expand_two_digit_year("2017")


def test_build_race_id_keeps_zero_padding() -> None:
    assert build_race_id(2017, 1, 5, "06", 1, 1, 2) == "2017010506010102"
    with pytest.raises(SourceFormatError):
        build_race_id(2017, 13, 5, "06", 1, 1, 2)
    with pytest.raises(SourceFormatError):
        build_race_id(2017, 1, 5, "6", 1, 1, 2)


def test_parse_target_row_id() -> None:
    row_id = parse_target_row_id("0517121215")
    assert row_id.place_code == "05"
    assert row_id.year_yy == "17"
    assert row_id.kai == "1"
    assert row_id.nichi == "2"
    assert row_id.race_number == "12"
    assert row_id.horse_number == "15"
    assert row_id.race_key == "05171212"


@pytest.mark.parametrize("raw", ["517121215", "05171212150", "05171212AB", ""])
def test_parse_target_row_id_rejects_broken_ids(raw: str) -> None:
    with pytest.raises(SourceFormatError):
        parse_target_row_id(raw)
