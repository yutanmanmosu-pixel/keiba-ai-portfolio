"""WIN5「期待値重視」モード（派生プラン）のテスト。朝のスナップショットを壊さないことを確かめる。"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from keiba_ai import db
from keiba_ai.win5 import build_plan
from keiba_ai.win5_ev import (
    EV_CAP,
    MIN_COVERAGE,
    NO_ODDS_MESSAGE,
    SCORE_METHODS,
    LegMarket,
    build_ev_plan,
    compare_modes,
    horse_labels,
    leg_markets,
    load_current_odds,
    load_settings,
    plan_text,
    save_settings,
)

# 朝のAI勝率（合計1）と、現在オッズ。Leg3 だけ「AIが高く評価している人気薄」を置く
PROBABILITIES = [
    np.array([0.50, 0.20, 0.15, 0.10, 0.05]),
    np.array([0.30, 0.25, 0.20, 0.15, 0.10]),
    np.array([0.28, 0.24, 0.20, 0.18, 0.10]),
    np.array([0.32, 0.26, 0.20, 0.14, 0.08]),
    np.array([0.40, 0.25, 0.18, 0.12, 0.05]),
]
ODDS = [
    np.array([2.0, 5.0, 7.0, 12.0, 30.0]),
    np.array([3.0, 4.0, 6.0, 9.0, 20.0]),
    np.array([3.5, 4.5, 6.0, 8.0, 40.0]),   # 5番目: AI 10% × 40倍 = EV 4.0 の大穴
    np.array([3.0, 4.0, 6.0, 10.0, 25.0]),
    np.array([2.5, 4.5, 7.0, 11.0, 35.0]),
]
NUMBERS = [[f"{i + 1:02d}" for i in range(5)] for _ in range(5)]


def _markets(odds: list[np.ndarray] | None = None) -> list[LegMarket]:
    values = odds or ODDS
    return [LegMarket(leg + 1, f"R{leg + 1}", NUMBERS[leg], PROBABILITIES[leg], values[leg],
                      [i + 1 for i in range(5)], "2026-09-20T15:00:00+09:00") for leg in range(5)]


def test_market_probability_is_normalised_and_ratio_matches() -> None:
    market = _markets()[0]
    probabilities = market.market_probability
    assert probabilities.sum() == pytest.approx(1.0)
    # 1/2.0 = 0.5 が最大。正規化後も1位
    assert probabilities[0] == pytest.approx((1 / 2.0) / sum(1 / o for o in ODDS[0]))
    assert market.ai_market_ratio[0] == pytest.approx(PROBABILITIES[0][0] / probabilities[0])
    assert market.ev_current[0] == pytest.approx(0.50 * 2.0)
    assert market.ev_current[4] == pytest.approx(0.05 * 30.0)


def test_every_score_method_is_available_and_keeps_probability_in_it() -> None:
    market = _markets()[2]
    assert set(SCORE_METHODS) == {"A_probability", "B_p_times_ev", "C_p_times_sqrt_ev", "D_p_times_log_ev",
                                  "E_p_times_shrunk_ratio", "F_p_times_capped_ev"}
    assert market.scores("A_probability").tolist() == market.win_probabilities.tolist()
    # B は EV をそのまま掛けるので大穴が1位になりうる。C・F は抑えられる
    assert int(np.argmax(market.scores("B_p_times_ev"))) == 4
    assert int(np.argmax(market.scores("C_p_times_sqrt_ev"))) != 4
    capped = market.scores("F_p_times_capped_ev")
    assert capped[4] == pytest.approx(market.win_probabilities[4] * EV_CAP)  # EV=4.0 は上限3.0で止まる


def test_ev_plan_never_exceeds_the_points_and_keeps_a_minimum_coverage() -> None:
    markets = _markets()
    for points in (8, 16, 32, 64, 100):
        plan = build_ev_plan(markets, points, method="C_p_times_sqrt_ev")
        assert plan["total_points"] <= points
        assert plan["total_points"] == int(np.prod([len(leg["horse_numbers"]) for leg in plan["legs"]]))
        for leg in plan["legs"]:
            assert leg["coverage"] >= MIN_COVERAGE - 1e-9


def test_hit_probability_does_not_fall_below_the_floor() -> None:
    markets = _markets()
    plan = build_ev_plan(markets, 32, method="B_p_times_ev", hit_floor_ratio=0.8)
    assert plan["met_floor"] is True
    assert plan["hit_probability"] >= plan["baseline_hit_probability"] * 0.8 - 1e-12
    assert plan["hit_probability_difference_pt"] == pytest.approx(
        (plan["hit_probability"] - plan["baseline_hit_probability"]) * 100)


def test_longshot_is_not_picked_just_because_its_ev_is_big() -> None:
    """EV 4.0 の大穴（AI勝率10%）が、下限つきの既定方式で最優先にはならない。"""
    markets = _markets()
    plan = build_ev_plan(markets, 32, method="C_p_times_sqrt_ev")
    leg3 = next(leg for leg in plan["legs"] if leg["leg"] == 3)
    assert leg3["horse_numbers"][0] != "05"  # 40倍の馬が筆頭にはならない
    assert leg3["coverage"] >= MIN_COVERAGE


def test_probability_mode_is_unchanged_by_current_odds_but_ev_mode_moves() -> None:
    markets = _markets()
    # 1番人気が売れて（オッズ半分）、2番手が大きく売れ残った場合（オッズ4倍）
    shifted = _markets([odds * np.array([0.5, 4.0, 1.0, 1.0, 1.0]) for odds in ODDS])
    base_a = build_plan([m.win_probabilities for m in markets], [m.horse_numbers for m in markets], 32)
    base_b = build_plan([m.win_probabilities for m in shifted], [m.horse_numbers for m in shifted], 32)
    assert [list(leg.horse_numbers) for leg in base_a.legs] == [list(leg.horse_numbers) for leg in base_b.legs]
    assert base_a.hit_probability == pytest.approx(base_b.hit_probability)  # 勝率重視はオッズで変わらない
    ev_a = build_ev_plan(markets, 32, method="C_p_times_sqrt_ev")
    ev_b = build_ev_plan(shifted, 32, method="C_p_times_sqrt_ev")
    assert [leg["horse_numbers"] for leg in ev_a["legs"]] != [leg["horse_numbers"] for leg in ev_b["legs"]]


def test_switching_modes_restores_the_morning_plan() -> None:
    markets = _markets()
    comparison = compare_modes(markets, 32, method="C_p_times_sqrt_ev")
    morning = build_plan([m.win_probabilities for m in markets], [m.horse_numbers for m in markets], 32)
    assert [list(leg.horse_numbers) for leg in comparison["probability_mode"].legs] == \
           [list(leg.horse_numbers) for leg in morning.legs]
    assert comparison["probability_mode"].hit_probability == pytest.approx(morning.hit_probability)
    assert all(set(c["probability_mode"]) != set(c["ev_mode"]) for c in comparison["changed_legs"])


def test_ev_mode_stops_when_there_are_no_current_odds() -> None:
    markets = _markets()
    markets[2] = LegMarket(3, "R3", NUMBERS[2], PROBABILITIES[2], np.full(5, np.nan), [], None)
    assert markets[2].has_odds is False
    with pytest.raises(ValueError, match=NO_ODDS_MESSAGE):
        build_ev_plan(markets, 32)


def test_labels_are_descriptive_and_not_assertive() -> None:
    market = _markets()[2]
    labels = horse_labels(market, 4)  # AI 10% ・40倍・EV 4.0 → 市場より高い評価
    assert "市場より割安" in labels and all("必ず" not in label and "確実" not in label for label in labels)
    assert "高勝率" in horse_labels(market, 0)
    # 勝率が低くEVだけ大きい馬には「穴候補」を付ける（買い目の決定には使わないラベル）
    longshot = LegMarket(9, "R9", ["01", "02"], np.array([0.95, 0.05]), np.array([1.05, 40.0]), [1, 2], None)
    assert "穴候補" in horse_labels(longshot, 1)


def test_settings_are_read_and_written(tmp_path: Path) -> None:
    path = tmp_path / "win5_ev.json"
    assert load_settings(str(path))["method"] in SCORE_METHODS  # 無ければ既定
    save_settings("F_p_times_capped_ev", min_coverage=0.35, hit_floor_ratio=0.75,
                  decided_on="2022〜2024年のWIN5開催", evaluation="win5-ev-test.json", path=str(path))
    settings = load_settings(str(path))
    assert settings["method"] == "F_p_times_capped_ev" and settings["min_coverage"] == 0.35
    assert settings["hit_floor_ratio"] == 0.75 and settings["decided_on"].startswith("2022")
    with pytest.raises(ValueError):
        save_settings("Z_unknown", min_coverage=0.3, hit_floor_ratio=0.7, decided_on="x", path=str(path))
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert load_settings(str(broken))["method"] in SCORE_METHODS


def test_plan_text_lists_every_leg_and_both_probabilities() -> None:
    plan = build_ev_plan(_markets(), 32, method="C_p_times_sqrt_ev")
    text = plan_text("2026-09-20", plan)
    assert "期待値重視" in text and text.count("Leg") == 5
    assert "勝率重視" in text and "%" in text


# ---- DB を使う確認（朝のスナップショットが変わらないこと） --------------------------------------------------------


def _insert_snapshot(conn: sqlite3.Connection) -> int:
    with conn:
        cursor = conn.execute(
            "INSERT INTO win5_predictions (win5_id, race_date, predicted_at, model_version, model_sha256, feature_set_version,"
            " max_points, total_points, hit_probability, plan_source) VALUES ('20260920', '2026-09-20',"
            " '2026-09-20T11:14:00+09:00', 'win5-early-test', ?, 'jv-features-v5', 32, 32, 0.0182, 'auto')", ("0" * 64,))
        prediction_id = int(cursor.lastrowid)
        for leg in range(1, 6):
            race_id = f"202609200601{leg:02d}00"[:16]
            conn.execute(
                "INSERT INTO win5_prediction_legs (win5_prediction_id, leg, race_id, place_name, race_number, race_name,"
                " post_time, runners, confidence, confidence_label, top1_probability, coverage, selected_count)"
                " VALUES (?, ?, ?, '中山', ?, 'テスト', '1400', 5, 60, '2頭中心', ?, ?, 2)",
                (prediction_id, leg, race_id, f"{leg:02d}", float(PROBABILITIES[leg - 1][0]),
                 float(PROBABILITIES[leg - 1][:2].sum())))
            for index, probability in enumerate(PROBABILITIES[leg - 1]):
                conn.execute(
                    "INSERT INTO win5_prediction_horses (win5_prediction_id, leg, race_id, horse_number, horse_name,"
                    " win_probability, probability_rank, selected) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (prediction_id, leg, race_id, f"{index + 1:02d}", f"カクウ{leg}{index}", float(probability),
                     index + 1, int(index < 2)))
            for index, odds in enumerate(ODDS[leg - 1]):
                conn.execute(
                    "INSERT INTO odds_snapshots (race_id, bet_type, horse_number, odds, odds_raw, popularity, odds_status,"
                    " data_kubun, official_timestamp, fetched_at, source, content_hash) VALUES (?, 'win', ?, ?, ?, ?, 'ok',"
                    " '3', '2026-09-20T15:00:00+09:00', '2026-09-20T15:00:30+09:00', 'jvlink:0B31', ?)",
                    (race_id, f"{index + 1:02d}", float(odds), f"{int(odds * 10):04d}", index + 1,
                     f"{race_id}|{index}"))
    return prediction_id


def _snapshot_digest(conn: sqlite3.Connection, prediction_id: int) -> str:
    rows = conn.execute(
        "SELECT leg, horse_number, win_probability, probability_rank, selected FROM win5_prediction_horses"
        " WHERE win5_prediction_id = ? ORDER BY leg, horse_number", (prediction_id,)).fetchall()
    return hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()


def test_ev_mode_reads_the_snapshot_without_changing_it(tmp_path: Path) -> None:
    with db.connect(tmp_path / "win5ev.db") as conn:
        prediction_id = _insert_snapshot(conn)
        before = _snapshot_digest(conn, prediction_id)
        from keiba_ai.win5_commands import load_saved_legs

        prediction, legs = load_saved_legs(conn, "2026-09-20")
        assert prediction is not None and len(legs) == 5
        odds = load_current_odds(conn, [str(leg["race_id"]) for leg in legs])
        assert len(odds) == 5 and all(o.as_of for o in odds.values())
        markets = leg_markets(legs, odds)
        assert all(market.has_odds for market in markets)
        comparison = compare_modes(markets, 32, method="C_p_times_sqrt_ev")
        assert comparison["ev_mode"]["total_points"] <= 32
        after = _snapshot_digest(conn, prediction_id)
        assert after == before  # 朝のAI勝率・買い目は1行も変わらない
        saved = conn.execute("SELECT total_points, hit_probability FROM win5_predictions WHERE win5_prediction_id = ?",
                             (prediction_id,)).fetchone()
        assert saved == (32, 0.0182)


def test_current_odds_can_be_limited_to_a_moment(tmp_path: Path) -> None:
    with db.connect(tmp_path / "win5ev2.db") as conn:
        _insert_snapshot(conn)
        race_ids = [row[0] for row in conn.execute("SELECT DISTINCT race_id FROM odds_snapshots")]
        assert load_current_odds(conn, race_ids, as_of="2026-09-20T14:00:00+09:00") == {}  # まだ発表前
        assert len(load_current_odds(conn, race_ids, as_of="2026-09-20T15:30:00+09:00")) == len(race_ids)
