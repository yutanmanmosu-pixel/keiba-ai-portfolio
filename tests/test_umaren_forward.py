"""馬連の前向き記録（umaren_forward）のテスト。購入対象ではなく、5分前の予測を凍結して保存する仕組み。"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pytest

from keiba_ai import db, umaren_forward as uf
from keiba_ai.expected_value import JST
from keiba_ai.umaren_data import OddsQuinella, QuinellaOdds
from portfolio_fakes import encode_o2, fake_parse_o2, use_fake_o2_parser  # noqa: F401（autouse fixture）

RACE_ID = "2026092209010101"
RACE_KEY = "202609220901"
POST = datetime(2026, 9, 22, 10, 5, tzinfo=JST)
RACE = {"race_id": RACE_ID, "race_key": RACE_KEY, "race_date": "2026-09-22", "start_time": "1005"}


def o2_bytes(pairs, kubun="1", mdhm="09220955"):
    return encode_o2(RACE_ID, pairs, kubun=kubun, mdhm=mdhm)


def record(pairs, kubun="1", mdhm="09220955"):
    return fake_parse_o2(o2_bytes(pairs, kubun, mdhm))


WIN = {"01": 0.4, "02": 0.3, "03": 0.2, "04": 0.1}
ALL_PAIRS = [(a, b, 100 + 37 * (a * 5 + b)) for a in range(1, 5) for b in range(a + 1, 5)]


@pytest.fixture()
def conn(tmp_path):
    with db.connect(tmp_path / "t.db") as c:
        uf.ensure_schema(c)
        yield c


def add_win_five(c, probs=WIN, status="completed", model="timepoint-v8-live-x/base"):
    c.execute("INSERT INTO timepoint_runs (race_id, slot, status, post_time, planned_at, window_end, odds_announced_at, model_version)"
              " VALUES (?,?,?,?,?,?,?,?)", (RACE_ID, "5", status, POST.isoformat(), "x", "y", "2026-09-22T09:59:00+09:00", model))
    for n, p in probs.items():
        c.execute("INSERT INTO timepoint_predictions (race_id, race_key, race_date, place_code, race_number, post_time, slot, is_final,"
                  " horse_number, win_probability, predicted_at, prediction_method, model_version, model_sha256, feature_set_version)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (RACE_ID, RACE_KEY, "2026-09-22", "09", "01", POST.isoformat(), "5", 1, n, p, "2026-09-22T10:00:10+09:00", "m", model, "s", "f"))
    c.commit()


# ---- 計算 ---------------------------------------------------------------------------------------------


def test_rows_sum_to_one_and_edge_ev_rank_are_consistent():
    rows, reason = uf.compute_race_rows(WIN, record(ALL_PAIRS))
    assert reason is None and len(rows) == 6
    assert sum(r["pair_probability"] for r in rows) == pytest.approx(1.0)
    assert sum(r["market_probability"] for r in rows) == pytest.approx(1.0)
    for r in rows:
        assert r["horse_a"] < r["horse_b"]
        assert r["edge"] == pytest.approx(np.log(r["pair_probability"] / r["market_probability"]))
        assert r["ev_current"] == pytest.approx(r["pair_probability"] * r["current_umaren_odds"])
        assert r["p_lower"] <= r["pair_probability"] and r["ev_lower"] == pytest.approx(r["p_lower"] * r["current_umaren_odds"])
        assert r["complete"] == 1
    assert sorted(r["ev_rank"] for r in rows) == list(range(1, 7))


def test_cancelled_before_freeze_pairs_are_excluded_and_marked_incomplete():
    pairs = [(a, b, o if 3 not in (a, b) else -1) for a, b, o in ALL_PAIRS]      # 3番の組は取消（特殊値）
    rows, _ = uf.compute_race_rows(WIN, record(pairs))
    assert len(rows) == 3 and all("03" not in (r["horse_a"], r["horse_b"]) for r in rows)
    assert all(r["complete"] == 0 for r in rows)
    assert sum(r["pair_probability"] for r in rows) == pytest.approx(1.0)
    assert sum(r["market_probability"] for r in rows) == pytest.approx(1.0)


def test_horse_missing_from_win_prediction_is_excluded():
    rows, _ = uf.compute_race_rows({"01": 0.5, "02": 0.3, "03": 0.2}, record(ALL_PAIRS))     # 4番の単勝予測が無い
    assert all("04" not in (r["horse_a"], r["horse_b"]) for r in rows)


# ---- 追記のみ・保存 -------------------------------------------------------------------------------------


def test_freeze_writes_once_and_rows_are_append_only(conn):
    add_win_five(conn)
    now = POST - timedelta(minutes=4, seconds=30)
    assert uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=now) == "recorded"
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions").fetchone()[0] == 6
    assert uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=now + timedelta(seconds=10)) == "skipped:already_recorded"
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions").fetchone()[0] == 6         # 重複しない
    for sql in ("UPDATE umaren_predictions SET edge = 0", "DELETE FROM umaren_predictions",
                "UPDATE umaren_forward_runs SET status = 'x'", "DELETE FROM umaren_forward_runs"):
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            conn.execute(sql)


def test_result_tables_are_append_only_too(conn):
    conn.execute("INSERT INTO umaren_final_odds VALUES ('r','01','02',10.0,1,'t','t')")
    conn.execute("INSERT INTO umaren_payouts VALUES ('r','0102',1000,1,'t')")
    conn.execute("INSERT INTO umaren_settlements VALUES ('r','t',1,1,NULL,'1')")
    for table in ("umaren_final_odds", "umaren_payouts", "umaren_settlements"):
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            conn.execute(f"DELETE FROM {table}")
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            conn.execute(f"UPDATE {table} SET race_id = 'z'")


def test_prediction_uses_only_odds_announced_at_or_before_post_minus_5(conn):
    add_win_five(conn)
    early = record([(a, b, 200) for a, b, _ in ALL_PAIRS], mdhm="09220959")              # 09:59 = 発走6分前（使える）
    late = record([(a, b, 9999) for a, b, _ in ALL_PAIRS], mdhm="09221001")              # 10:01 = 発走4分前（未来なので使えない）
    after = record([(a, b, 7777) for a, b, _ in ALL_PAIRS], kubun="4", mdhm="09221012")  # 確定（発走後）
    assert uf.freeze_race(conn, RACE, [early, late, after], now=POST - timedelta(minutes=3)) == "recorded"
    odds = {r[0] for r in conn.execute("SELECT current_umaren_odds FROM umaren_predictions")}
    assert odds == {20.0}
    announced = {r[0] for r in conn.execute("SELECT odds_announced_at FROM umaren_predictions")}
    assert all(datetime.fromisoformat(a) <= POST - timedelta(minutes=5) for a in announced)


def test_nothing_is_saved_at_or_after_the_deadline(conn):
    add_win_five(conn)
    result = uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(seconds=10))
    assert result == "skipped:too_late"
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions").fetchone()[0] == 0
    assert conn.execute("SELECT reason FROM umaren_forward_runs").fetchone()[0].startswith("too_late")


def test_prediction_timestamp_is_before_post_time(conn):
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4))
    stamp, post = conn.execute("SELECT prediction_timestamp, post_time FROM umaren_predictions LIMIT 1").fetchone()
    assert datetime.fromisoformat(stamp) < datetime.fromisoformat(post)


def test_waits_when_the_win_five_minute_prediction_is_not_saved_yet(conn):
    assert uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4)) == "waiting:win_prediction"
    add_win_five(conn, status="running")
    assert uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4)) == "waiting:win_prediction"
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions").fetchone()[0] == 0


def test_recorder_never_writes_to_win_tables(conn):
    add_win_five(conn)
    before = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("timepoint_runs", "timepoint_predictions", "timepoint_odds")}
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4))
    after = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in before}
    assert before == after


# ---- 結果側（後から結合） -----------------------------------------------------------------------------------


def test_results_are_joined_later_by_view_and_prediction_rows_are_untouched(conn):
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4))
    snapshot = conn.execute("SELECT * FROM umaren_predictions ORDER BY prediction_id").fetchall()
    unsettled = conn.execute("SELECT hit, payout_yen, refunded FROM umaren_prediction_results").fetchall()
    assert set(unsettled) == {(None, None, None)}                                      # 精算前は結果が空

    final = record([(a, b, 300) for a, b, _ in ALL_PAIRS], kubun="4", mdhm="09221010")
    flags = "0" * 3 + "1" + "0" * 24                                                    # 4番が発売後取消（返還）
    assert uf.settle_race(conn, RACE_ID, final, [("0102", 12340, 5)], flags, "1", POST + timedelta(minutes=10)) == "settled"
    rows = {(r[0], r[1]): r[2:] for r in conn.execute("SELECT horse_a, horse_b, hit, payout_yen, refunded, returned_yen, final_umaren_odds"
                                                     " FROM umaren_prediction_results")}
    assert rows[("01", "02")] == (1, 12340, 0, 12340, 30.0)                              # 的中
    assert rows[("01", "03")] == (0, 0, 0, 0, 30.0)                                      # 外れ
    assert rows[("01", "04")][2:4] == (1, 100)                                           # 凍結後の取消 = 返還
    assert conn.execute("SELECT * FROM umaren_predictions ORDER BY prediction_id").fetchall() == snapshot   # 予測は不変


def test_settlement_waits_when_hr_is_not_available(conn):
    assert uf.settle_race(conn, RACE_ID, None, [], None, None, POST) == "pending:hr_not_available"
    assert conn.execute("SELECT COUNT(*) FROM umaren_settlements").fetchone()[0] == 0


# ---- 記録ループ（別プロセスの動き） -------------------------------------------------------------------------


class FakeSession:
    def __init__(self, payloads):
        self.payloads, self.opened, self.key = payloads, 0, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def rt_open(self, spec, key):
        assert spec == "0B42"
        self.opened += 1
        self.key = key
        return True

    def records(self, types):
        assert types == ("O2",)
        yield from self.payloads

    def close(self):
        return None


def test_record_loop_records_at_five_minutes_and_stops(conn, monkeypatch):
    import pandas as pd

    import keiba_ai.timepoints as tp

    monkeypatch.setattr(tp, "target_races", lambda c, d: pd.DataFrame([RACE]))
    add_win_five(conn)
    clock_values = iter([POST - timedelta(minutes=6), POST - timedelta(minutes=4, seconds=50), POST - timedelta(minutes=4, seconds=45),
                         POST - timedelta(minutes=4, seconds=44), POST - timedelta(minutes=4, seconds=43), POST - timedelta(minutes=4, seconds=42)])
    last = [POST - timedelta(minutes=6)]

    def clock():
        try:
            last[0] = next(clock_values)
        except StopIteration:
            pass
        return last[0]

    sessions = []

    def open_session():
        s = FakeSession([o2_bytes(ALL_PAIRS, mdhm="09220959")])
        sessions.append(s)
        return s

    counts = uf.record_loop(conn, "2026-09-22", clock=clock, open_session_fn=open_session, sleep=lambda s: None, max_cycles=10, log=lambda *a: None)
    assert counts == {"recorded": 1}
    assert conn.execute("SELECT COUNT(DISTINCT race_id) FROM umaren_predictions").fetchone()[0] == 1
    assert len(sessions) == 1                                   # 準備できた周期だけ JV-Link を開く（5分より前の周期では開かない）


def test_record_loop_does_not_open_jvlink_before_five_minutes(conn, monkeypatch):
    import pandas as pd

    import keiba_ai.timepoints as tp

    monkeypatch.setattr(tp, "target_races", lambda c, d: pd.DataFrame([RACE]))
    add_win_five(conn)
    opened = []
    uf.record_loop(conn, "2026-09-22", clock=lambda: POST - timedelta(minutes=8), open_session_fn=lambda: opened.append(1),
                   sleep=lambda s: None, max_cycles=3, log=lambda *a: None)
    assert opened == [] and conn.execute("SELECT COUNT(*) FROM umaren_predictions").fetchone()[0] == 0
