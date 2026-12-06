"""JV-Link の排他ロックを、実際の JV-Link I/O の区間だけに縮める（2026-09-27 の飢餓の再発防止）。

2026-09-27 は `with open_session(...)` が run_due_slots 全体を包んでいたため、271秒の特徴量計算の間ずっと
`Global\\KeibaAI_JVLink_ExclusiveAccess` を保持し、馬連forwardが17回連続で取得に失敗した（本番は無影響だが
研究側は飢餓）。ロックはセッションの寿命（JVInit〜JVClose）と同じなので、**セッションを短くする**ことで縮める。
"""
from __future__ import annotations

import contextlib
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from keiba_ai import db
from keiba_ai.expected_value import JST
from keiba_ai.timepoint_commands import (
    PREWARM_FIRST_ESTIMATE_SECONDS,
    make_card_refresher,
    make_odds_fetcher,
    prewarm_base_predictions,
    seconds_to_next_window,
)
from keiba_ai.timepoints import BasePrediction, ModelInfo, SlotPerformance, run_due_slots
from keiba_ai.timepoints import FOUR_SLOTS as PLAN

RACE_DATE = "2026-09-27"
RACE_ID, RACE_KEY = "2026092706040912", "202609270612"
OTHER_ID, OTHER_KEY = "2026092709040912", "202609270912"
MODEL = ModelInfo("win-lgbm-v3-final-test", "win-lgbm-v3-final-test/model.joblib", "0" * 64, "jv-features-v3", "jv-history-test")
PROBS = {"01": 0.5, "02": 0.3, "03": 0.2}


def _insert_race(conn: sqlite3.Connection, race_id: str, race_key: str, start_time: str, place: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, race_number, track_code, surface,"
            " distance_m, start_time, data_kubun, record_created_date, fetched_at, source, condition_code_youngest,"
            " condition_code_5up) VALUES (?, ?, ?, ?, 'テスト', ?, '11', '芝', 1600, ?, '2', '20260926',"
            " '2026-09-26T12:00:00+09:00', 'test', '005', '005')",
            (race_id, race_key, RACE_DATE, place, race_key[-2:], start_time))
        for number in PROBS:
            conn.execute(
                "INSERT INTO jv_runners (race_id, horse_id, horse_number, horse_name, jockey_code, data_kubun,"
                " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, '01001', '2', '20260926',"
                " '2026-09-26T12:00:00+09:00', 'test')",
                (race_id, f"{race_id[-4:]}0000{number}", number, f"カクウ{number}"))


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "t.db") as connection:
        _insert_race(connection, RACE_ID, RACE_KEY, "1630", "06")
        _insert_race(connection, OTHER_ID, OTHER_KEY, "1605", "09")
        yield connection


class FakeJvLink:
    """セッションの開閉と、その間に何が起きたかを記録する偽の JV-Link。"""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.open_depth = 0
        self.max_depth = 0
        self.labels: list[str] = []
        self.timeouts: list[float] = []

    @contextlib.contextmanager
    def open_session(self, *, lock_timeout_seconds: float, lock_label: str = ""):  # noqa: ANN201
        self.labels.append(lock_label)
        self.timeouts.append(lock_timeout_seconds)
        self.events.append(f"open:{lock_label}")
        self.open_depth += 1
        self.max_depth = max(self.max_depth, self.open_depth)
        try:
            yield object()
        finally:
            self.open_depth -= 1
            self.events.append(f"close:{lock_label}")

    def note(self, what: str) -> None:
        self.events.append(f"{what}{'(locked)' if self.open_depth else ''}")


def _insert_odds(conn: sqlite3.Connection, race_id: str, *, announced: datetime, fetched: datetime) -> None:
    with conn:
        for number, value in zip(PROBS, (2.0, 4.0, 8.0), strict=True):
            conn.execute(
                "INSERT INTO odds_snapshots (race_id, bet_type, horse_number, odds, odds_raw, popularity, odds_status,"
                " data_kubun, official_timestamp, fetched_at, source, content_hash)"
                " VALUES (?, 'win', ?, ?, ?, 1, 'ok', '1', ?, ?, 'jvlink:0B31', ?)",
                (race_id, number, value, f"{int(value * 10):04d}", announced.isoformat(), fetched.isoformat(),
                 f"{race_id}|{announced.isoformat()}|{number}"))


# ---- 1. 取得1回ごとに短いセッション ------------------------------------------------------------------


def test_odds_fetcher_opens_and_closes_one_session_per_fetch(conn: sqlite3.Connection) -> None:
    jv = FakeJvLink()
    seen: list[tuple[str, str]] = []

    def fetch_win_odds(session, connection, race_key, dataspec) -> None:  # noqa: ANN001
        jv.note("fetch_win_odds")
        seen.append((race_key, dataspec))

    fetch = make_odds_fetcher(conn, open_session=jv.open_session, fetch_win_odds=fetch_win_odds,
                             lock_timeout_seconds=120.0)
    extra = fetch(pd.Series({"race_key": RACE_KEY}))
    assert seen == [(RACE_KEY, "0B31")]
    assert jv.events == ["open:run-timepoints.odds", "fetch_win_odds(locked)", "close:run-timepoints.odds"]
    assert jv.max_depth == 1 and jv.open_depth == 0
    assert jv.timeouts == [120.0]                     # 本番は長めに待つ（研究系の10秒とは別）
    assert extra["jvlink_wait"] >= 0.0                 # ロック待ち＋JVInit を所要時間に載せる


def test_card_refresher_uses_its_own_short_session(conn: sqlite3.Connection) -> None:
    jv = FakeJvLink()
    dates: list[str] = []

    def fetch_race_card(session, connection, yyyymmdd) -> None:  # noqa: ANN001
        jv.note("fetch_race_card")
        dates.append(yyyymmdd)

    refresh = make_card_refresher(conn, RACE_DATE, open_session=jv.open_session, fetch_race_card=fetch_race_card,
                                 lock_timeout_seconds=120.0)
    refresh()
    assert dates == ["20260927"]
    assert jv.events == ["open:run-timepoints.card", "fetch_race_card(locked)", "close:run-timepoints.card"]
    assert jv.open_depth == 0


# ---- 2. 重い処理はロックの外 -------------------------------------------------------------------------


def test_feature_building_and_inference_run_outside_the_jvlink_lock(conn: sqlite3.Connection) -> None:
    """特徴量づくり・推論・保存の間はセッションが開いていない（=Mutexを持っていない）。"""
    jv = FakeJvLink()
    clock_moment = datetime(2026, 9, 27, 16, 26, 0, tzinfo=JST)  # 中山12R(16:30) の5分前の枠

    def fetch_win_odds(session, connection, race_key, dataspec) -> None:  # noqa: ANN001
        jv.note("fetch_win_odds")
        _insert_odds(connection, RACE_ID if race_key == RACE_KEY else OTHER_ID,
                     announced=clock_moment - timedelta(minutes=1), fetched=clock_moment)

    def predict(races: pd.DataFrame, stamp: str) -> BasePrediction:
        jv.note("build_features_and_predict")
        race_id = str(races["race_id"].iloc[0])
        table = pd.DataFrame({"race_id": race_id, "horse_number": list(PROBS),
                              "horse_id": [f"{race_id[-4:]}0000{n}" for n in PROBS],
                              "horse_name": [f"カクウ{n}" for n in PROBS], "q": list(PROBS.values()),
                              "p": list(PROBS.values())})
        return BasePrediction(table=table, history_through="2026-09-26", track={race_id: ("1", "timed_announcement")})

    fetch = make_odds_fetcher(conn, open_session=jv.open_session, fetch_win_odds=fetch_win_odds, lock_timeout_seconds=120.0)
    results = run_due_slots(conn, race_date=RACE_DATE, clock=lambda: clock_moment, fetch_odds=fetch, predict=predict,
                            model=MODEL, plan=PLAN)
    assert [r.status for r in results if r.slot == "5" and r.race_key == RACE_KEY] == ["completed"], results
    assert "build_features_and_predict" in jv.events                       # 重い処理は動いた
    assert "build_features_and_predict(locked)" not in jv.events           # しかしロックの外だった
    assert jv.events.count("open:run-timepoints.odds") == 1                # オッズ取得の1回だけ開いた
    assert jv.events.index("close:run-timepoints.odds") < jv.events.index("build_features_and_predict")


# ---- 3. 枠の外での事前計算 ---------------------------------------------------------------------------


def test_seconds_to_next_window_finds_the_nearest_window_start(conn: sqlite3.Connection) -> None:
    from keiba_ai.timepoints import target_races

    races = target_races(conn, RACE_DATE)
    now = datetime(2026, 9, 27, 15, 0, 0, tzinfo=JST)
    # 最初に始まる枠は 阪神12R(16:05) の30分前 = 15:35 → 2100秒後
    assert seconds_to_next_window(races, now, PLAN) == pytest.approx(2100.0)
    assert seconds_to_next_window(races, datetime(2026, 9, 27, 23, 0, tzinfo=JST), PLAN) is None


def test_prewarm_runs_when_there_is_time_and_records_the_measurement(conn: sqlite3.Connection) -> None:
    from keiba_ai.timepoints import target_races

    races = target_races(conn, RACE_DATE)
    perf = SlotPerformance()
    calls: list[int] = []

    def predict(frame: pd.DataFrame, stamp: str) -> BasePrediction:
        calls.append(len(frame))
        return BasePrediction(table=pd.DataFrame())

    reason = prewarm_base_predictions(conn, race_date=RACE_DATE, races=races,
                                      now=datetime(2026, 9, 27, 9, 0, tzinfo=JST), plan=PLAN,
                                      predict=predict, perf=perf)
    assert reason is None and calls == [2]  # 2レースまとめて事前計算した


def test_prewarm_is_skipped_when_the_next_window_is_too_close(conn: sqlite3.Connection) -> None:
    from keiba_ai.timepoints import target_races

    races = target_races(conn, RACE_DATE)
    perf = SlotPerformance()
    perf.observe(271.0)
    calls: list[int] = []

    def predict(frame: pd.DataFrame, stamp: str) -> BasePrediction:
        calls.append(len(frame))
        return BasePrediction(table=pd.DataFrame())

    # 15:33 → 次の枠（15:35）まで120秒。271秒＋余裕90秒には収まらないので行わない
    reason = prewarm_base_predictions(conn, race_date=RACE_DATE, races=races,
                                      now=datetime(2026, 9, 27, 15, 33, tzinfo=JST), plan=PLAN,
                                      predict=predict, perf=perf)
    assert reason == "not_enough_time" and calls == []


def test_prewarm_uses_a_conservative_first_estimate(conn: sqlite3.Connection) -> None:
    """まだ実測が無いときも、300秒かかる前提で判断する（初回に枠へ食い込ませない）。"""
    from keiba_ai.timepoints import target_races

    races = target_races(conn, RACE_DATE)
    calls: list[int] = []

    def predict(frame: pd.DataFrame, stamp: str) -> BasePrediction:
        calls.append(len(frame))
        return BasePrediction(table=pd.DataFrame())

    assert PREWARM_FIRST_ESTIMATE_SECONDS == 300.0
    # 15:29 → 次の枠まで360秒。300+90=390秒には収まらない
    reason = prewarm_base_predictions(conn, race_date=RACE_DATE, races=races,
                                      now=datetime(2026, 9, 27, 15, 29, tzinfo=JST), plan=PLAN,
                                      predict=predict, perf=SlotPerformance())
    assert reason == "not_enough_time" and calls == []


def test_prewarm_failure_does_not_stop_production(conn: sqlite3.Connection) -> None:
    from keiba_ai.timepoints import target_races

    races = target_races(conn, RACE_DATE)
    logged: list[str] = []

    def predict(frame: pd.DataFrame, stamp: str) -> BasePrediction:
        raise RuntimeError("事前計算だけ失敗（テスト）")

    reason = prewarm_base_predictions(conn, race_date=RACE_DATE, races=races,
                                      now=datetime(2026, 9, 27, 9, 0, tzinfo=JST), plan=PLAN,
                                      predict=predict, perf=SlotPerformance(), log=logged.append)
    assert reason == "failed" and any("事前計算に失敗" in m for m in logged)


def test_prewarm_skips_races_whose_windows_are_over(conn: sqlite3.Connection) -> None:
    from keiba_ai.timepoints import target_races

    races = target_races(conn, RACE_DATE)
    assert prewarm_base_predictions(conn, race_date=RACE_DATE, races=races,
                                    now=datetime(2026, 9, 27, 22, 0, tzinfo=JST), plan=PLAN,
                                    predict=lambda f, s: BasePrediction(table=pd.DataFrame()),
                                    perf=SlotPerformance()) == "no_upcoming_races"
