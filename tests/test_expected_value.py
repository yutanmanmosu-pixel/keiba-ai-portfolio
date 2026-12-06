from __future__ import annotations

import pandas as pd
import pytest

from datetime import datetime

from keiba_ai.expected_value import expected_payout_ratio, rank_by_expected_value, ranking_problems
from keiba_ai.providers import JvLinkProvider


def test_expected_payout_ratio_example_from_spec() -> None:
    assert expected_payout_ratio(0.20, 6.0) == pytest.approx(1.20)


@pytest.mark.parametrize(("p", "odds"), [(-0.1, 2.0), (1.1, 2.0), (0.2, 0.0), (0.2, -5.0)])
def test_expected_payout_ratio_rejects_invalid_input(p: float, odds: float) -> None:
    with pytest.raises(ValueError):
        expected_payout_ratio(p, odds)


def test_rank_by_expected_value_tie_breaks() -> None:
    race = pd.DataFrame({
        "horse_number": ["03", "01", "02", "04"],
        # 期待払戻倍率はすべて1.0（2進数で誤差が出ない値を使用）
        "win_probability": [0.50, 0.25, 0.50, 0.25],
        "win_odds": [2.0, 4.0, 2.0, -5.0],
    })
    ranked = rank_by_expected_value(race)
    assert ranked["horse_number"].tolist() == ["02", "03", "01", "04"]
    assert ranked["expected_value_rank"].tolist()[:3] == [1, 2, 3]
    assert pd.isna(ranked["expected_value_rank"].iloc[3])  # オッズが不正な馬は順位なし


def test_jvlink_provider_does_not_mix_into_training_tables_yet() -> None:
    with pytest.raises(NotImplementedError, match="jv_races"):
        JvLinkProvider().load()


def _problems(**overrides: object) -> list[str]:
    values: dict[str, object] = {
        "now": datetime.fromisoformat("2026-09-20T15:00:00+09:00"), "race_date": "2026-09-20", "start_time": "1545",
        "odds_data_kubun": "1", "odds_checked_at": "2026-09-20T14:55:00+09:00",
        "last_attempt": ("ok", "2026-09-20T14:55:00+09:00"), "last_ok_at": "2026-09-20T14:55:00+09:00",
        "history_through": "2026-09-14", "usable_odds": 16,
    }
    return ranking_problems(**(values | overrides))  # type: ignore[arg-type]


def test_ranking_is_valid_only_with_fresh_pre_race_odds() -> None:
    assert _problems() == []
    assert "オッズが古い" in _problems(odds_checked_at="2026-09-20T14:49:00+09:00")[0]
    assert "発走時刻" in _problems(now=datetime.fromisoformat("2026-09-20T15:45:00+09:00"), odds_checked_at="2026-09-20T15:44:00+09:00")[0]
    assert "確定オッズ" in _problems(odds_data_kubun="4")[0]
    assert "取得に失敗" in _problems(last_attempt=("error", "2026-09-20T14:58:00+09:00"))[0]
    assert _problems(last_attempt=("error", "2026-09-20T14:50:00+09:00")) == []  # 失敗の後に成功していれば有効
    assert "過去結果" in _problems(history_through="2026-08-31")[0]
    assert "数値の単勝オッズがありません" in _problems(usable_odds=0)[0]
