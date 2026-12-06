"""締切が近いスロットを先に処理する（2026-09-27 の missed の再発防止）。

2026-09-27 の実機で起きたこと:
  16:00:03  中山12R の 30分前スロットを開始 → 特徴量計算 271.0秒
  16:04:34  完了。その間に 阪神12R の 5分前の枠（〜16:04:30）が終わり、最終予測が missed になった。
同レースの 20/10/5分前はほぼ0秒で、271秒級は 30分前スロットだけに出る（出馬表が変わって作り直すため）。

ここでは実データを取らず、時計と「重い predict」だけを人工的に作って、
**重い30分前の裏で別レースの5分前が先に処理され、missed にならない**ことを確かめる。
"""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from keiba_ai import db
from keiba_ai.expected_value import JST
from keiba_ai.timepoints import (
    BasePrediction,
    ModelInfo,
    SlotPerformance,
    order_by_deadline,
    run_due_slots,
    slot_windows,
    warn_slow_slot,
)
from keiba_ai.timepoints import FOUR_SLOTS as PLAN

RACE_DATE = "2026-09-27"
MODEL = ModelInfo("win-lgbm-v3-final-test", "win-lgbm-v3-final-test/model.joblib", "0" * 64, "jv-features-v3", "jv-history-test")
PROBS = {"01": 0.40, "02": 0.30, "03": 0.20, "04": 0.10}

# 2026-09-27 の当該2レース（中山12R 16:30発走 / 阪神12R 16:05発走）を、時刻だけ同じにして再現する
NAKAYAMA = ("2026092706040912", "202609270612", "1630", "06", "中山")
HANSHIN = ("2026092709040912", "202609270912", "1605", "09", "阪神")


def _insert_race(conn: sqlite3.Connection, race_id: str, race_key: str, start_time: str, place: str, place_name: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, race_number, track_code, surface,"
            " distance_m, start_time, data_kubun, record_created_date, fetched_at, source, condition_code_youngest,"
            " condition_code_5up) VALUES (?, ?, ?, ?, ?, ?, '11', '芝', 1600, ?, '2', '20260926',"
            " '2026-09-26T12:00:00+09:00', 'test', '005', '005')",
            (race_id, race_key, RACE_DATE, place, place_name, race_key[-2:], start_time))
        for number in PROBS:
            conn.execute(
                "INSERT INTO jv_runners (race_id, horse_id, horse_number, horse_name, jockey_code, data_kubun,"
                " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, '01001', '2', '20260926',"
                " '2026-09-26T12:00:00+09:00', 'test')",
                (race_id, f"{race_id[-2:]}20000{number}", number, f"カクウ{race_id[-2:]}{number}"))


def _insert_odds(conn: sqlite3.Connection, race_id: str, *, announced: datetime, fetched: datetime) -> None:
    with conn:
        for number, value in zip(PROBS, (3.0, 4.0, 6.0, 20.0), strict=True):
            conn.execute(
                "INSERT INTO odds_snapshots (race_id, bet_type, horse_number, odds, odds_raw, popularity, odds_status,"
                " data_kubun, official_timestamp, fetched_at, source, content_hash)"
                " VALUES (?, 'win', ?, ?, ?, 1, 'ok', '1', ?, ?, 'jvlink:0B31', ?)",
                (race_id, number, value, f"{int(value * 10):04d}", announced.isoformat(), fetched.isoformat(),
                 f"{race_id}|{announced.isoformat()}|{number}"))


def post_of(start_time: str) -> datetime:
    return datetime(2026, 9, 27, int(start_time[:2]), int(start_time[2:]), tzinfo=JST)


class Clock:
    """呼ばれるたびに現在時刻を返す時計。重い処理の分だけ手で進める。"""

    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, seconds: float) -> None:
        self.moment += timedelta(seconds=seconds)


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "t.db") as connection:
        for race in (NAKAYAMA, HANSHIN):
            _insert_race(connection, *race)
        yield connection


def _slow_predict(clock: Clock, slow_for: dict[str, float], log: list[tuple[str, str]]):  # noqa: ANN202
    """race_id ごとに「かかる秒数」を決めて、時計をその分進める人工の predict。"""

    def predict(races: pd.DataFrame, stamp: str) -> BasePrediction:
        race_id = str(races["race_id"].iloc[0])
        seconds = slow_for.get(race_id, 0.1)
        log.append(("predict", race_id))
        clock.advance(seconds)
        table = pd.DataFrame({"race_id": race_id, "horse_number": list(PROBS),
                              "horse_id": [f"{race_id[-2:]}20000{n}" for n in PROBS],
                              "horse_name": [f"カクウ{race_id[-2:]}{n}" for n in PROBS],
                              "q": list(PROBS.values()), "p": list(PROBS.values())})
        return BasePrediction(table=table, history_through="2026-09-26", track={race_id: ("1", "timed_announcement")})

    return predict


def _fetcher(conn: sqlite3.Connection, clock: Clock, log: list[tuple[str, str]]):  # noqa: ANN202
    def fetch(race: pd.Series) -> None:
        log.append(("fetch", str(race["race_id"])))
        _insert_odds(conn, str(race["race_id"]), announced=clock() - timedelta(minutes=1), fetched=clock())
    return fetch


def _status(conn: sqlite3.Connection) -> dict[tuple[str, str], str]:
    """(race_id, slot) → 状態。2レースは race_id の末尾が同じ（…0912）なので全体をキーにする。"""
    return {(str(r[0]), str(r[1])): str(r[2])
            for r in conn.execute("SELECT race_id, slot, status FROM timepoint_runs")}


# ---- 1. 並べ替えそのもの -------------------------------------------------------------------------------


def test_order_by_deadline_puts_the_nearest_deadline_first() -> None:
    nakayama = pd.Series({"race_id": NAKAYAMA[0], "race_key": NAKAYAMA[1]})
    hanshin = pd.Series({"race_id": HANSHIN[0], "race_key": HANSHIN[1]})
    n30 = [w for w in slot_windows(post_of("1630"), PLAN) if w.slot == "30"][0]
    h5 = [w for w in slot_windows(post_of("1605"), PLAN) if w.slot == "5"][0]
    ordered = order_by_deadline([(nakayama, n30, post_of("1630")), (hanshin, h5, post_of("1605"))])
    assert [w.slot for _r, w, _p in ordered] == ["5", "30"]
    assert str(ordered[0][0]["race_key"]) == HANSHIN[1]


def test_order_by_deadline_prefers_the_slot_closest_to_post() -> None:
    """5分前 → 10分前 → 20分前 → 30分前 の優先順位。

    同じレースの中では 30分前の枠の終わり（発走20分前）のほうが絶対時刻としては早いので、
    絶対時刻だけで並べると最終予測が後回しになる。失う価値が大きい最終予測を先に処理する。
    """
    race = pd.Series({"race_id": "x", "race_key": "x"})
    post = post_of("1500")
    windows = {w.slot: w for w in slot_windows(post, PLAN)}
    items = [(race, windows[s], post) for s in ("30", "10", "20", "5")]
    assert [w.slot for _r, w, _p in order_by_deadline(items)] == ["5", "10", "20", "30"]


def test_order_by_deadline_breaks_ties_by_nearest_deadline_then_race_id() -> None:
    early = pd.Series({"race_id": "2026092706040911", "race_key": "202609270611"})
    late = pd.Series({"race_id": "2026092709040911", "race_key": "202609270911"})
    same = pd.Series({"race_id": "2026092706040910", "race_key": "202609270610"})
    w_early = [w for w in slot_windows(post_of("1605"), PLAN) if w.slot == "5"][0]
    w_late = [w for w in slot_windows(post_of("1630"), PLAN) if w.slot == "5"][0]
    w_same = [w for w in slot_windows(post_of("1605"), PLAN) if w.slot == "5"][0]
    ordered = order_by_deadline([(late, w_late, post_of("1630")), (early, w_early, post_of("1605")),
                                 (same, w_same, post_of("1605"))])
    assert [str(r["race_key"]) for r, _w, _p in ordered] == ["202609270610", "202609270611", "202609270911"]


# ---- 2. 人工的な300秒の重い30分前 ---------------------------------------------------------------------


def test_slow_thirty_minute_slot_does_not_make_another_race_miss_its_five_minute_slot(conn: sqlite3.Connection) -> None:
    """中山12R 30分前の特徴量計算に300秒かかっても、阪神12R の5分前は missed にならない。"""
    # 16:00:03 = 中山12R(16:30) の30分前の枠が開いた直後、かつ 阪神12R(16:05) の5分前の枠の中
    clock = Clock(datetime(2026, 9, 27, 16, 0, 3, tzinfo=JST))
    log: list[tuple[str, str]] = []
    results = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, log),
                            predict=_slow_predict(clock, {NAKAYAMA[0]: 300.0}, log), model=MODEL, plan=PLAN)

    done = {(r.race_key, r.slot): r.status for r in results}
    assert done[(HANSHIN[1], "5")] == "completed", results       # 締切が近い5分前が先に処理された
    assert done[(NAKAYAMA[1], "30")] == "completed", results      # 重い30分前もそのあと完了した
    assert [race_id for kind, race_id in log if kind == "predict"][0] == HANSHIN[0]  # 順番も5分前が先
    status = _status(conn)
    assert status[(HANSHIN[0], "5")] == "completed"
    assert status[(NAKAYAMA[0], "30")] == "completed"
    assert conn.execute("SELECT COUNT(*) FROM timepoint_predictions WHERE race_id = ? AND slot = '5'",
                        (HANSHIN[0],)).fetchone()[0] == len(PROBS)
    # 16:00 に起動したので 阪神12R の 30/20/10分前はもともと枠切れ。それ以外に missed は作らない
    assert {slot for (race_id, slot), state in status.items() if state == "missed"} == {"30", "20", "10"}
    assert {race_id for (race_id, _slot), state in status.items() if state == "missed"} == {HANSHIN[0]}


def test_old_race_order_would_have_missed_it(conn: sqlite3.Connection) -> None:
    """旧仕様（race_id 順）なら同じ条件で 阪神12R の5分前が missed になることを示す（回帰の基準）。"""
    clock = Clock(datetime(2026, 9, 27, 16, 0, 3, tzinfo=JST))
    log: list[tuple[str, str]] = []
    import keiba_ai.timepoints as tp

    original = tp.order_by_deadline
    try:
        tp.order_by_deadline = lambda items: list(items)  # race_id 順（中山 → 阪神）に戻す
        first = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, log),
                              predict=_slow_predict(clock, {NAKAYAMA[0]: 300.0}, log), model=MODEL, plan=PLAN)
        assert {(r.race_key, r.slot): r.status for r in first}[(NAKAYAMA[1], "30")] == "completed"
        assert (HANSHIN[1], "5") not in {(r.race_key, r.slot) for r in first}  # 枠が終わっていて実行されない
        second = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, log),
                               predict=_slow_predict(clock, {}, log), model=MODEL, plan=PLAN)
        assert ("5", "missed") in {(r.slot, r.status) for r in second}, second
    finally:
        tp.order_by_deadline = original


def test_slot_whose_window_ends_during_a_slow_slot_is_not_recorded_afterwards(conn: sqlite3.Connection) -> None:
    """重い処理の裏で枠が終わったスロットは、後から値を埋めない（missed のまま）。"""
    clock = Clock(datetime(2026, 9, 27, 16, 3, 0, tzinfo=JST))  # 阪神12R の5分前の枠は 16:04:00 まで
    log: list[tuple[str, str]] = []
    # 阪神の5分前を先に処理するが、その処理自体が300秒かかる → 中山30分前は枠内なので実行、阪神は保存中止
    results = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, log),
                            predict=_slow_predict(clock, {HANSHIN[0]: 300.0}, log), model=MODEL, plan=PLAN)
    statuses = {(r.race_key, r.slot): r.status for r in results}
    assert statuses[(HANSHIN[1], "5")] == "failed"  # 発走が近いため保存しない（推測で埋めない）
    assert conn.execute("SELECT COUNT(*) FROM timepoint_predictions WHERE race_id = ? AND slot = '5'",
                        (HANSHIN[0],)).fetchone()[0] == 0


# ---- 3. performance guard / watchdog -----------------------------------------------------------------


def test_warns_when_the_estimate_does_not_fit_in_the_remaining_deadline(conn: sqlite3.Connection) -> None:
    clock = Clock(datetime(2026, 9, 27, 16, 3, 0, tzinfo=JST))
    warnings: list[str] = []
    perf = SlotPerformance()
    perf.observe(271.0)  # 直近に271秒かかったことを覚えている
    run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, []),
                  predict=_slow_predict(clock, {}, []), model=MODEL, plan=PLAN,
                  on_warning=warnings.append, perf=perf)
    assert any("estimated processing time > remaining deadline" in w for w in warnings), warnings


def test_slow_slot_watchdog_thresholds() -> None:
    """60秒以上は warning、180秒以上は critical（強制停止はしない）。"""
    seen: list[str] = []
    warn_slow_slot(seen.append, "202609270612", "30", {"total": 271.1, "features_and_base": 271.0})
    warn_slow_slot(seen.append, "202609270912", "5", {"total": 65.0, "features_and_base": 64.0})
    warn_slow_slot(seen.append, "202609270912", "5", {"total": 0.2, "features_and_base": 0.1})
    assert seen[0].startswith("CRITICAL SLOW SLOT") and "271秒" in seen[0]
    assert seen[1].startswith("WARNING SLOW SLOT")
    assert len(seen) == 2  # 速いスロットでは何も残さない


def test_slow_slot_watchdog_is_wired_into_run_due_slots(conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    """実測時間で判定するので、しきい値を下げて実際に sleep させて配線を確かめる。"""
    import keiba_ai.timepoints as tp

    monkeypatch.setattr(tp, "SLOW_SLOT_WARNING_SECONDS", 0.05)
    monkeypatch.setattr(tp, "SLOW_SLOT_CRITICAL_SECONDS", 0.20)
    clock = Clock(datetime(2026, 9, 27, 16, 0, 3, tzinfo=JST))
    warnings: list[str] = []
    perf = SlotPerformance()
    sleeps = {NAKAYAMA[0]: 0.30, HANSHIN[0]: 0.08}

    def predict(races: pd.DataFrame, stamp: str) -> BasePrediction:
        race_id = str(races["race_id"].iloc[0])
        time.sleep(sleeps[race_id])
        table = pd.DataFrame({"race_id": race_id, "horse_number": list(PROBS),
                              "horse_id": [f"{race_id[-4:]}0000{n}" for n in PROBS],
                              "horse_name": [f"カクウ{n}" for n in PROBS], "q": list(PROBS.values()),
                              "p": list(PROBS.values())})
        return BasePrediction(table=table, history_through="2026-09-26", track={race_id: ("1", "timed_announcement")})

    run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, []),
                  predict=predict, model=MODEL, plan=PLAN, on_warning=warnings.append, perf=perf)
    assert any(w.startswith("CRITICAL SLOW SLOT") and NAKAYAMA[1] in w for w in warnings), warnings
    assert any(w.startswith("WARNING SLOW SLOT") and HANSHIN[1] in w for w in warnings), warnings
    assert perf.estimate_seconds() is not None and perf.estimate_seconds() >= 0.30  # 次の見積もりに使われる


def test_timings_include_queue_wait_and_deadline_left(conn: sqlite3.Connection) -> None:
    clock = Clock(datetime(2026, 9, 27, 16, 1, 0, tzinfo=JST))
    seen: dict[tuple[str, str], dict[str, float]] = {}

    def fetch(race: pd.Series) -> dict[str, float]:
        _insert_odds(conn, str(race["race_id"]), announced=clock() - timedelta(minutes=1), fetched=clock())
        return {"jvlink_wait": 0.25}

    run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=fetch,
                  predict=_slow_predict(clock, {}, []), model=MODEL, plan=PLAN,
                  on_timing=lambda key, slot, t: seen.__setitem__((key, slot), dict(t)))
    hanshin = seen[(HANSHIN[1], "5")]
    assert hanshin["queue_wait"] == pytest.approx(60.0, abs=1.0)        # 16:00 の枠を 16:01 に処理した
    assert hanshin["deadline_left"] == pytest.approx(180.0, abs=1.0)     # 枠の終わり 16:04 まで
    assert hanshin["jvlink_wait"] == 0.25                                # 取得側が返した待ち時間が載る
    assert {"odds_fetch", "features_and_base", "save", "total"} <= set(hanshin)


# ---- 4. 既存の約束が壊れていないこと -----------------------------------------------------------------


def test_missed_is_recorded_before_any_heavy_work(conn: sqlite3.Connection) -> None:
    """枠切れの記録は重い処理より前に行う（重い処理の完了を待たずに missed が残る）。"""
    clock = Clock(datetime(2026, 9, 27, 16, 0, 3, tzinfo=JST))
    order: list[str] = []

    def fetch(race: pd.Series) -> None:
        order.append("fetch")
        _insert_odds(conn, str(race["race_id"]), announced=clock() - timedelta(minutes=1), fetched=clock())

    def predict(races: pd.DataFrame, stamp: str) -> BasePrediction:
        order.append("predict")
        race_id = str(races["race_id"].iloc[0])
        table = pd.DataFrame({"race_id": race_id, "horse_number": list(PROBS),
                              "horse_id": [f"{race_id[-2:]}20000{n}" for n in PROBS],
                              "horse_name": [f"カクウ{n}" for n in PROBS], "q": list(PROBS.values()),
                              "p": list(PROBS.values())})
        return BasePrediction(table=table, history_through="2026-09-26", track={race_id: ("1", "timed_announcement")})

    results = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=fetch, predict=predict, model=MODEL, plan=PLAN)
    # 阪神12R は 30/20/10分前の枠をすべて過ぎている（16:00 時点）ので missed
    assert [(r.slot, r.status) for r in results if r.race_key == HANSHIN[1] and r.status == "missed"] == [
        ("30", "missed"), ("20", "missed"), ("10", "missed")]
    assert results[0].status == "missed"  # 重い処理の結果より前に並ぶ


def test_backfill_is_still_forbidden_for_missed_slots(conn: sqlite3.Connection) -> None:
    """missed になったスロットは、後から実行して埋めない。"""
    clock = Clock(datetime(2026, 9, 27, 16, 4, 45, tzinfo=JST))  # 阪神12R の5分前の枠（〜16:04）が終わった直後
    first = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, []),
                          predict=_slow_predict(clock, {}, []), model=MODEL, plan=PLAN)
    assert ("5", "missed") in {(r.slot, r.status) for r in first if r.race_key == HANSHIN[1]}
    clock.advance(5)
    again = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, []),
                          predict=_slow_predict(clock, {}, []), model=MODEL, plan=PLAN)
    assert [r for r in again if r.race_key == HANSHIN[1]] == []
    assert conn.execute("SELECT COUNT(*) FROM timepoint_predictions WHERE race_id = ? AND slot = '5'",
                        (HANSHIN[0],)).fetchone()[0] == 0
