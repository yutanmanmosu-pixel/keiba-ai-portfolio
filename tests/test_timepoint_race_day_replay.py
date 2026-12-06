"""2026-09-27 の実際の発走時刻だけを使って、時点処理の1日ぶんを時計シミュレーションで再生する。

実データ（オッズ・特徴量・JV-Link）は取り直さない。スロットのタイミングと「重い処理にかかる秒数」だけを
人工的に与えて、**本番のスロットを取り逃さないこと**を確かめる。

2026-09-27 に実際に起きたこと（再発防止の対象）:
  16:00:03 中山12R(16:30) の30分前スロット開始 → features_and_base 271.0秒 → 16:04:34 完了
  その間に 阪神12R(16:05) の5分前の枠（〜16:04:30）が終わり、最終予測が missed になった。
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from keiba_ai import db
from keiba_ai.expected_value import JST
from keiba_ai.timepoints import BasePrediction, ModelInfo, SlotPerformance, run_due_slots
from keiba_ai.timepoints import FOUR_SLOTS as PLAN

RACE_DATE = "2026-09-27"
MODEL = ModelInfo("win-lgbm-v3-final-test", "win-lgbm-v3-final-test/model.joblib", "0" * 64, "jv-features-v3", "jv-history-test")
PROBS = {"01": 0.4, "02": 0.3, "03": 0.2, "04": 0.1}
POLL_SECONDS = 15.0

# 2026-09-27 の実データ（data/processed/keiba.db の jv_races）から取った発走時刻。予測対象の19レース。
# 除外された5レース（阪神1R 0945 / 中山4R 1135 / 阪神5R 1210 / 中山5R 1225 / 阪神6R 1240）は入れていない。
SCHEDULE: tuple[tuple[str, str, str, str], ...] = (
    ("2026092706040901", "202609270601", "1000", "06"),
    ("2026092709040902", "202609270902", "1020", "09"),
    ("2026092706040902", "202609270602", "1035", "06"),
    ("2026092709040903", "202609270903", "1050", "09"),
    ("2026092706040903", "202609270603", "1105", "06"),
    ("2026092709040904", "202609270904", "1120", "09"),
    ("2026092706040906", "202609270606", "1255", "06"),
    ("2026092709040907", "202609270907", "1310", "09"),
    ("2026092706040907", "202609270607", "1325", "06"),
    ("2026092709040908", "202609270908", "1340", "09"),
    ("2026092706040908", "202609270608", "1355", "06"),
    ("2026092709040909", "202609270909", "1410", "09"),
    ("2026092706040909", "202609270609", "1425", "06"),
    ("2026092709040910", "202609270910", "1445", "09"),
    ("2026092706040910", "202609270610", "1501", "06"),
    ("2026092709040911", "202609270911", "1520", "09"),
    ("2026092706040911", "202609270611", "1540", "06"),
    ("2026092709040912", "202609270912", "1605", "09"),
    ("2026092706040912", "202609270612", "1630", "06"),
)
SLOW_RACES = {          # 実ログ（logs/run_timepoints_20260927_auto.out）で features_and_base が5秒を超えた
    "2026092706040901": 208.6,   # 11件。いずれも**30分前スロットだけ**（同じレースの20/10/5分前は 0.0秒）
    "2026092706040902": 206.2,
    "2026092706040903": 206.1,
    "2026092706040906": 207.0,
    "2026092706040907": 269.0,
    "2026092706040908": 267.9,
    "2026092706040909": 263.2,
    "2026092706040910": 264.7,
    "2026092709040911": 264.9,
    "2026092709040912": 262.4,
    "2026092706040912": 271.0,   # これが 阪神12R の5分前を潰した1件（16:00:03〜16:04:34）
}


def _insert(conn: sqlite3.Connection, race_id: str, race_key: str, start_time: str, place: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, race_number, track_code, surface,"
            " distance_m, start_time, data_kubun, record_created_date, fetched_at, source, condition_code_youngest,"
            " condition_code_5up) VALUES (?, ?, ?, ?, ?, ?, '11', '芝', 1600, ?, '2', '20260926',"
            " '2026-09-26T12:00:00+09:00', 'test', '005', '005')",
            (race_id, race_key, RACE_DATE, place, "中山" if place == "06" else "阪神", race_key[-2:], start_time))
        for number in PROBS:
            conn.execute(
                "INSERT INTO jv_runners (race_id, horse_id, horse_number, horse_name, jockey_code, data_kubun,"
                " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, '01001', '2', '20260926',"
                " '2026-09-26T12:00:00+09:00', 'test')",
                (race_id, f"{race_id[-4:]}0000{number}", number, f"カクウ{number}"))


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "t.db") as connection:
        for row in SCHEDULE:
            _insert(connection, *row)
        yield connection


class Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, seconds: float) -> None:
        self.moment += timedelta(seconds=seconds)


def _replay(conn: sqlite3.Connection, *, slow: dict[str, float], start: datetime, until: datetime,
            order_by_deadline=None) -> tuple[dict[tuple[str, str], str], list[tuple[str, str, float]]]:
    """時計を POLL_SECONDS ずつ進めながら run_due_slots を回す。重いレースでは時計をその秒数だけ進める。"""
    import keiba_ai.timepoints as tp

    clock = Clock(start)
    computed: set[str] = set()   # 出馬表が確定して一度作り直したレース（2回目以降はキャッシュ再利用で速い）
    heavy: list[tuple[str, str, float]] = []

    def predict(races: pd.DataFrame, stamp: str) -> BasePrediction:
        race_id = str(races["race_id"].iloc[0])
        seconds = slow.get(race_id, 0.1) if race_id not in computed else 0.1
        computed.add(race_id)
        if seconds > 1.0:
            heavy.append((race_id, stamp, seconds))
        clock.advance(seconds)
        table = pd.DataFrame({"race_id": race_id, "horse_number": list(PROBS),
                              "horse_id": [f"{race_id[-4:]}0000{n}" for n in PROBS],
                              "horse_name": [f"カクウ{n}" for n in PROBS], "q": list(PROBS.values()),
                              "p": list(PROBS.values())})
        return BasePrediction(table=table, history_through="2026-09-26", track={race_id: ("1", "timed_announcement")})

    def fetch(race: pd.Series) -> None:
        race_id = str(race["race_id"])
        with conn:
            for number, value in zip(PROBS, (2.0, 4.0, 6.0, 20.0), strict=True):
                conn.execute(
                    "INSERT INTO odds_snapshots (race_id, bet_type, horse_number, odds, odds_raw, popularity, odds_status,"
                    " data_kubun, official_timestamp, fetched_at, source, content_hash)"
                    " VALUES (?, 'win', ?, ?, ?, 1, 'ok', '1', ?, ?, 'jvlink:0B31', ?)",
                    (race_id, number, value, f"{int(value * 10):04d}",
                     (clock() - timedelta(minutes=1)).isoformat(), clock().isoformat(),
                     f"{race_id}|{clock().isoformat()}|{number}"))

    original = tp.order_by_deadline
    if order_by_deadline is not None:
        tp.order_by_deadline = order_by_deadline
    perf = SlotPerformance()
    try:
        while clock() <= until:
            run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=fetch, predict=predict, model=MODEL,
                          plan=PLAN, perf=perf)
            clock.advance(POLL_SECONDS)
    finally:
        tp.order_by_deadline = original
    status = {(str(r[0]), str(r[1])): str(r[2]) for r in conn.execute("SELECT race_id, slot, status FROM timepoint_runs")}
    return status, heavy


# ---- 1. 修正後: 1日ぶんを再生しても最終予測を1つも落とさない -----------------------------------------


def test_replay_of_the_whole_day_loses_no_final_prediction(conn: sqlite3.Connection) -> None:
    status, heavy = _replay(conn, slow=SLOW_RACES, start=datetime(2026, 9, 27, 9, 25, tzinfo=JST),
                            until=datetime(2026, 9, 27, 16, 35, tzinfo=JST))
    finals = {race_id: status.get((race_id, "5")) for race_id, *_rest in SCHEDULE}
    assert all(state == "completed" for state in finals.values()), \
        {k: v for k, v in finals.items() if v != "completed"}
    assert len(heavy) == len(SLOW_RACES)  # 重い計算は実ログと同じ回数だけ起きた
    assert sum(1 for state in status.values() if state == "missed") == 0, \
        {k: v for k, v in status.items() if v == "missed"}


def test_replay_reproduces_the_incident_with_the_old_race_order(conn: sqlite3.Connection) -> None:
    """旧仕様（race_id 順）で同じ日を再生すると、実機と同じく最終予測が落ちることを示す。"""
    status, _heavy = _replay(conn, slow=SLOW_RACES, start=datetime(2026, 9, 27, 9, 25, tzinfo=JST),
                             until=datetime(2026, 9, 27, 16, 35, tzinfo=JST),
                             order_by_deadline=lambda items: list(items))
    missed_finals = [race_id for race_id, *_r in SCHEDULE if status.get((race_id, "5")) == "missed"]
    assert missed_finals, status  # 旧仕様では最終予測が落ちる
    assert "2026092709040912" in missed_finals  # 実機で落ちた阪神12R がここでも落ちる


# ---- 2. 事件そのものの区間（16:00 前後）だけを切り出した再生 -----------------------------------------


def test_replay_of_the_incident_window_keeps_hanshin_twelfth_final_prediction(conn: sqlite3.Connection) -> None:
    """16:00:03 に中山12R の30分前が271秒かかっても、阪神12R(16:05) の5分前は取れる。"""
    status, heavy = _replay(conn, slow={"2026092706040912": 271.0},
                            start=datetime(2026, 9, 27, 15, 59, 48, tzinfo=JST),
                            until=datetime(2026, 9, 27, 16, 6, tzinfo=JST))
    assert status[("2026092709040912", "5")] == "completed"      # 実機では missed だったスロット
    assert status[("2026092706040912", "30")] == "completed"      # 重い30分前も枠内（〜16:10）に収まる
    assert heavy and heavy[0][0] == "2026092706040912"


def test_replay_with_a_three_hundred_second_slow_slot(conn: sqlite3.Connection) -> None:
    """人工的に300秒にしても、5分前が先に処理されるので落ちない（要求どおりの合成テスト）。"""
    status, _heavy = _replay(conn, slow={"2026092706040912": 300.0},
                             start=datetime(2026, 9, 27, 15, 59, 48, tzinfo=JST),
                             until=datetime(2026, 9, 27, 16, 12, tzinfo=JST))
    assert status[("2026092709040912", "5")] == "completed"
    assert status[("2026092706040912", "30")] == "completed"
