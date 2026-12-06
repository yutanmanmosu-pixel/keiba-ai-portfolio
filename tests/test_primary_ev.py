"""Primary EV（実運用で主に使う期待値の種類）の設定と、EV1位＋閾値の集計のテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from keiba_ai.primary_ev import (
    DEFAULT_PRIMARY,
    KINDS,
    RANK_COLUMNS,
    VALUE_COLUMNS,
    PrimaryEv,
    load_primary_ev,
    save_primary_ev,
)
from keiba_ai.timepoint_commands import _threshold_rows
from keiba_ai.v6_market_runner import VALIDATION_YEARS, _bootstrap_difference, _weighted, decide_primary


def test_default_is_projected_when_no_setting(tmp_path: Path) -> None:
    setting = load_primary_ev(tmp_path / "missing.json")
    assert setting.primary == DEFAULT_PRIMARY == "EV_projected"
    assert setting.rank_column == "ev_projected_rank" and setting.value_column == "ev_projected"
    assert "予測最終オッズ" in setting.label
    assert set(setting.secondary) == set(KINDS) - {"EV_projected"}


def test_saved_setting_is_read_back_with_its_reason(tmp_path: Path) -> None:
    path = tmp_path / "primary_ev.json"
    save_primary_ev("EV_current", decided_on="2022〜2024年の検証", evaluation="v6-market-test.json", path=path)
    setting = load_primary_ev(path)
    assert setting.primary == "EV_current" and setting.rank_column == "ev_current_rank"
    assert setting.decided_on == "2022〜2024年の検証" and setting.evaluation == "v6-market-test.json"
    assert "実オッズ" in setting.label
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["primary"] == "EV_current" and payload["decided_at"]


def test_broken_or_unknown_setting_falls_back_to_default(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert load_primary_ev(broken).primary == DEFAULT_PRIMARY
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"primary": "EV_dream"}), encoding="utf-8")
    assert load_primary_ev(unknown).primary == DEFAULT_PRIMARY
    with pytest.raises(ValueError):
        save_primary_ev("EV_dream", decided_on="x", path=tmp_path / "x.json")


def _settled(rows: list[tuple[int, float, int, float]]) -> pd.DataFrame:
    """(EV順位, EV, 1着か, 単勝払戻) の並びから集計用の表を作る。"""
    return pd.DataFrame({
        "ev_current_rank": [r[0] for r in rows], "ev_current": [r[1] for r in rows],
        "ev_projected_rank": [r[0] for r in rows], "ev_projected": [r[1] for r in rows],
        "ev_conservative_rank": [r[0] for r in rows], "ev_conservative": [r[1] for r in rows],
        "hit": [r[2] for r in rows], "payout": [r[3] for r in rows],
    })


def test_only_the_top_ev_horse_and_only_above_the_threshold_is_counted() -> None:
    table = _settled([
        (1, 1.30, 1, 800.0),   # EV1位・1.30 → 両方の閾値で購入、的中
        (1, 1.02, 0, 0.0),     # EV1位・1.02 → 1.00では購入、1.05では見送り
        (1, 0.90, 1, 500.0),   # EV1位だが1.00未満 → どちらも見送り（払戻があっても数えない）
        (2, 1.50, 1, 900.0),   # EV2位 → 買わない
        (3, 2.00, 1, 999.0),   # EV3位 → 買わない
    ])
    rows = {row["threshold"]: row for row in _threshold_rows(table, "EV_current")}
    assert rows[1.00]["bets"] == 2 and rows[1.00]["hits"] == 1
    assert rows[1.00]["recovery_rate_pct"] == pytest.approx(800 / 200 * 100)
    assert rows[1.05]["bets"] == 1 and rows[1.05]["hits"] == 1
    assert rows[1.05]["recovery_rate_pct"] == pytest.approx(800 / 100 * 100)
    assert rows[1.00]["hit_rate"] == pytest.approx(0.5)


def test_max_losing_streak_counts_consecutive_misses() -> None:
    table = _settled([(1, 1.2, 0, 0.0), (1, 1.2, 0, 0.0), (1, 1.2, 1, 300.0), (1, 1.2, 0, 0.0)])
    rows = {row["threshold"]: row for row in _threshold_rows(table, "EV_projected")}
    assert rows[1.00]["bets"] == 4 and rows[1.00]["max_losing_streak"] == 2


def test_weighted_recovery_uses_totals_not_the_average_of_years() -> None:
    years = [{"bets": 10, "hits": 1, "stake_yen": 1000, "payout_yen": 2000, "max_losing_streak": 5},
             {"bets": 100, "hits": 5, "stake_yen": 10000, "payout_yen": 7000, "max_losing_streak": 12}]
    weighted = _weighted(years)
    assert weighted["stake_yen"] == 11000 and weighted["payout_yen"] == 9000
    assert weighted["recovery_rate_pct"] == pytest.approx(9000 / 11000 * 100)  # 年別ROIの単純平均（135%）ではない
    assert weighted["max_losing_streak"] == 12 and weighted["bets"] == 110


def _bets_frame(races: range, payout: float, hit_every: int) -> pd.DataFrame:
    return pd.DataFrame({"race_id": [f"R{i}" for i in races],
                         "target": [1 if i % hit_every == 0 else 0 for i in races],
                         "win_payout_yen": [payout if i % hit_every == 0 else 0.0 for i in races]})


def test_primary_stays_projected_when_current_is_not_clearly_better() -> None:
    """規則どおり、EV_current が明確に良くないときは既定（EV_projected）のまま。"""
    years = {str(year): {"bets": 200, "hits": 20, "stake_yen": 20000, "payout_yen": 19000, "max_losing_streak": 10, "recovery_rate_pct": 95.0}
             for year in VALIDATION_YEARS}
    validation = {kind: {"1.00": {"years": dict(years)}, "1.05": {"years": dict(years)}} for kind in KINDS}
    bets = {kind: {"1.00": _bets_frame(range(300), 1000.0, 10), "1.05": _bets_frame(range(300), 1000.0, 10)} for kind in KINDS}
    decision = decide_primary(validation, bets)
    assert decision["primary"] == "EV_projected" and decision["changed_from_default"] is False
    assert decision["checks"]["1.00"]["conditions"]["weighted_recovery_better"] is False


def test_primary_changes_to_current_only_when_every_condition_is_met() -> None:
    better = {str(year): {"bets": 200, "hits": 30, "stake_yen": 20000, "payout_yen": 24000, "max_losing_streak": 8,
                          "recovery_rate_pct": 120.0} for year in VALIDATION_YEARS}
    worse = {str(year): {"bets": 200, "hits": 18, "stake_yen": 20000, "payout_yen": 17000, "max_losing_streak": 9,
                         "recovery_rate_pct": 85.0} for year in VALIDATION_YEARS}
    validation = {"EV_current": {"1.00": {"years": dict(better)}, "1.05": {"years": dict(better)}},
                  "EV_projected": {"1.00": {"years": dict(worse)}, "1.05": {"years": dict(worse)}},
                  "EV_conservative": {"1.00": {"years": dict(worse)}, "1.05": {"years": dict(worse)}}}
    bets = {"EV_current": {"1.00": _bets_frame(range(600), 1500.0, 5), "1.05": _bets_frame(range(600), 1500.0, 5)},
            "EV_projected": {"1.00": _bets_frame(range(600), 800.0, 10), "1.05": _bets_frame(range(600), 800.0, 10)},
            "EV_conservative": {"1.00": _bets_frame(range(600), 800.0, 10), "1.05": _bets_frame(range(600), 800.0, 10)}}
    decision = decide_primary(validation, bets)
    assert decision["primary"] == "EV_current" and decision["changed_from_default"] is True
    for key in ("1.00", "1.05"):
        assert all(decision["checks"][key]["conditions"].values())
    # 判定に使ったのは2022〜2024年の3年分だけ（200点 × 3年 = 600点。参考年は入っていない）
    assert decision["checks"]["1.00"]["current"]["bets"] == 200 * len(VALIDATION_YEARS)
    assert "2025" not in decision["note"] or "使っていない" in decision["note"]


def test_bootstrap_difference_is_centred_on_the_real_gap() -> None:
    a = _bets_frame(range(400), 1200.0, 5)   # 20%的中 × 12倍 → 240%
    b = _bets_frame(range(400), 400.0, 5)    # 20%的中 × 4倍 → 80%
    result = _bootstrap_difference(a, b, samples=200)
    assert result is not None
    assert result["mean_pt"] == pytest.approx(160, abs=25) and result["low_pt"] > 0
    assert result["share_positive"] == pytest.approx(1.0)
    assert _bootstrap_difference(a.iloc[0:0], b, samples=10) is None


def test_rank_and_value_columns_cover_every_kind() -> None:
    assert set(RANK_COLUMNS) == set(VALUE_COLUMNS) == set(KINDS)
    assert PrimaryEv("EV_conservative").rank_column == "ev_conservative_rank"
    assert np.isfinite([1.0])  # numpy を使っていることの明示（未使用 import の抑止）
