"""WIN5 の保存（スナップショット）と結果の紐づけ、早期モデルの入力のテスト。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from keiba_ai import db
from keiba_ai.win5 import build_plan
from keiba_ai.win5_commands import save_win5_prediction, win5_legs
from keiba_ai.win5_model import EXCLUDED_GROUPS, early_feature_names, early_feature_set

RACE_DATE = "2026-09-13"
WIN5_ID = "20260913"
LEG_PROBABILITIES = [
    np.array([0.50, 0.20, 0.15, 0.15]),
    np.array([0.30, 0.28, 0.22, 0.20]),
    np.array([0.26, 0.26, 0.24, 0.24]),
    np.array([0.30, 0.25, 0.25, 0.20]),
    np.array([0.40, 0.25, 0.20, 0.15]),
]
NUMBERS = [[f"{i + 1:02d}" for i in range(4)] for _ in range(5)]


def _insert_cards(conn: sqlite3.Connection) -> list[str]:
    race_ids = []
    with conn:
        for leg in range(1, 6):
            race_id = f"{WIN5_ID}06010{leg}{leg:02d}"[:16]
            race_ids.append(race_id)
            conn.execute(
                "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, race_number, race_name, track_code,"
                " surface, distance_m, start_time, data_kubun, record_created_date, fetched_at, source, condition_code_youngest,"
                " condition_code_5up) VALUES (?, ?, ?, '06', '中山', ?, ?, '11', '芝', 1600, ?, '2', '20260911',"
                " '2026-09-11T12:00:00+09:00', 'test', '005', '005')",
                (race_id, race_id[:12], RACE_DATE, f"{8 + leg:02d}", f"テスト{leg}", f"{13 + leg:02d}00"))
            conn.execute("INSERT INTO jv_win5_races (win5_id, leg, race_id, place_code, race_number) VALUES (?, ?, ?, '06', ?)",
                         (WIN5_ID, leg, race_id, f"{8 + leg:02d}"))
            for number in range(1, 5):
                conn.execute(
                    "INSERT INTO jv_runners (race_id, horse_id, horse_number, horse_name, jockey_code, data_kubun,"
                    " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, '01001', '2', '20260911',"
                    " '2026-09-11T12:00:00+09:00', 'test')",
                    (race_id, f"2020{leg}0000{number}", f"{number:02d}", f"カクウ{leg}{number}"))
    return race_ids


def _view(race_ids: list[str], points: int = 32) -> dict[str, object]:
    plan = build_plan(LEG_PROBABILITIES, NUMBERS, points)
    legs = []
    for index, (race_id, probabilities, numbers, leg_plan) in enumerate(
            zip(race_ids, LEG_PROBABILITIES, NUMBERS, plan.legs, strict=True), start=1):
        chosen = set(leg_plan.horse_numbers)
        horses = [{"horse_number": number, "horse_name": f"カクウ{index}{i + 1}", "win_probability": float(probability),
                   "probability_rank": int(np.argsort(-probabilities).tolist().index(i) + 1),
                   "selected": int(number in chosen), "early_odds": None, "early_popularity": None,
                   "market_probability": None, "ai_market_ratio": None, "expected_value": None}
                  for i, (number, probability) in enumerate(zip(numbers, probabilities, strict=True))]
        legs.append({"leg": index, "race_id": race_id, "place_name": "中山", "race_number": f"{8 + index:02d}",
                     "race_name": f"テスト{index}", "post_time": f"{13 + index:02d}00", "runners": len(numbers),
                     "confidence": 80 if index == 1 else 40, "confidence_label": "1強" if index == 1 else "混戦",
                     "top1_probability": float(max(probabilities)), "coverage": leg_plan.coverage,
                     "selected_count": len(leg_plan.horse_numbers), "horses": horses})
    return {"win5_id": WIN5_ID, "race_date": RACE_DATE, "predicted_at": "2026-09-13T09:30:00+09:00",
            "model": {"version": "win5-early-test", "sha256": {"base_model.joblib": "0" * 64},
                      "feature_set_version": "jv-features-v5", "confidence_trained_races": 9000},
            "legs": legs, "plan": plan, "plan_source": "auto"}


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "win5.db") as connection:
        yield connection


def test_win5_target_races_are_read_from_the_wf_records(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    legs = win5_legs(conn, RACE_DATE)
    assert [leg["leg"] for leg in legs] == [1, 2, 3, 4, 5]
    assert [leg["race_id"] for leg in legs] == race_ids
    assert legs[0]["place_name"] == "中山" and legs[0]["post_time"] == "1400"
    assert win5_legs(conn, "2026-09-14") == []  # 対象レースが無い日は空


def test_snapshot_keeps_points_probability_and_every_horse(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    view = _view(race_ids)
    prediction_id = save_win5_prediction(conn, view)
    row = conn.execute("SELECT max_points, total_points, hit_probability, plan_source, model_version FROM win5_predictions"
                       " WHERE win5_prediction_id = ?", (prediction_id,)).fetchone()
    plan = view["plan"]
    assert row[0] == 32 and row[1] == plan.total_points and row[2] == pytest.approx(plan.hit_probability)
    assert row[3] == "auto" and row[4] == "win5-early-test"
    counts = [r[0] for r in conn.execute("SELECT selected_count FROM win5_prediction_legs WHERE win5_prediction_id = ? ORDER BY leg",
                                         (prediction_id,))]
    assert int(np.prod(counts)) == row[1]  # 総点数 = 各レースの採用頭数の積
    horses = conn.execute("SELECT COUNT(*), SUM(selected) FROM win5_prediction_horses WHERE win5_prediction_id = ?",
                          (prediction_id,)).fetchone()
    assert horses[0] == 20 and horses[1] == sum(counts)  # 全馬を保存し、採用馬に印を付ける
    probabilities = conn.execute("SELECT leg, SUM(win_probability) FROM win5_prediction_horses WHERE win5_prediction_id = ?"
                                 " GROUP BY leg", (prediction_id,)).fetchall()
    for _, total in probabilities:
        assert total == pytest.approx(1.0)  # 各レースのAI勝率の合計は1


def test_snapshot_is_not_rewritten_after_the_races(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    prediction_id = save_win5_prediction(conn, _view(race_ids))
    for statement, params in (
        ("UPDATE win5_predictions SET hit_probability = 0.9 WHERE win5_prediction_id = ?", (prediction_id,)),
        ("DELETE FROM win5_predictions WHERE win5_prediction_id = ?", (prediction_id,)),
        ("UPDATE win5_prediction_horses SET selected = 1 WHERE win5_prediction_id = ?", (prediction_id,)),
        ("UPDATE win5_prediction_legs SET confidence = 100 WHERE win5_prediction_id = ?", (prediction_id,)),
    ):
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"), conn:
            conn.execute(statement, params)


def test_results_are_linked_after_the_races_without_changing_the_snapshot(conn: sqlite3.Connection) -> None:
    race_ids = _insert_cards(conn)
    prediction_id = save_win5_prediction(conn, _view(race_ids))
    before = conn.execute("SELECT * FROM win5_prediction_horses WHERE win5_prediction_id = ? ORDER BY leg, horse_number",
                          (prediction_id,)).fetchall()
    with conn:  # 1〜4レース目はAI1位が勝ち、5レース目は4番（選んでいない馬）が勝つ
        for leg, race_id in enumerate(race_ids, start=1):
            winner = "04" if leg == 5 else "01"
            conn.execute("INSERT INTO jv_runner_results (race_id, horse_id, horse_number, abnormal_code, finish_position,"
                         " data_kubun, record_created_date, fetched_at, source) VALUES (?, ?, ?, '0', 1, '7', '20260914',"
                         " '2026-09-14T14:00:00+09:00', 'test')", (race_id, f"2020{leg}0000{int(winner)}", winner))
        conn.execute("INSERT INTO jv_win5_payouts (win5_id, combination, payout_yen, hit_votes) VALUES (?, '0101010104', 123456, 7)",
                     (WIN5_ID,))
    legs = conn.execute("SELECT leg, winning_horse_number, winner_selected FROM win5_leg_results WHERE win5_prediction_id = ?"
                        " ORDER BY leg", (prediction_id,)).fetchall()
    assert [row[1] for row in legs] == ["01", "01", "01", "01", "04"]
    assert [row[2] for row in legs] == [1, 1, 1, 1, 0]
    summary = conn.execute("SELECT settled_legs, hit_legs, win5_payout_yen FROM win5_prediction_results WHERE win5_prediction_id = ?",
                           (prediction_id,)).fetchone()
    assert summary == (5, 4, 123456)
    after = conn.execute("SELECT * FROM win5_prediction_horses WHERE win5_prediction_id = ? ORDER BY leg, horse_number",
                         (prediction_id,)).fetchall()
    assert after == before  # 予想のスナップショットは変わらない


def test_early_model_does_not_use_body_weight_or_odds() -> None:
    names = early_feature_names()
    assert EXCLUDED_GROUPS == ("body_weight",)
    from keiba_ai.production_features_v5 import FEATURE_SPECS_V5

    body_weight = [s.name for s in FEATURE_SPECS_V5 if s.group == "body_weight"]
    assert body_weight and not set(body_weight) & set(names)
    assert not any(word in name for name in names for word in ("odds", "popularity", "payout", "weight_zscore"))
    feature_set = early_feature_set(names)
    assert set(feature_set.feature_names) == set(names)
    assert set(feature_set.numeric) | set(feature_set.categorical) == set(names)
    # v5 の特徴量セットは変わらない（本番は v5 のまま）
    from keiba_ai.feature_sets import get_feature_set

    assert len(get_feature_set("jv-features-v5").feature_names) > len(names)
