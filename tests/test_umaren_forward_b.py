"""馬連の前向き記録: A（現行）と B（λ補正＋M3）の並行記録のテスト。"""
from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from keiba_ai import db, umaren_forward as uf
from keiba_ai import umaren_forward_b as ufb
from keiba_ai.expected_value import JST
from keiba_ai.umaren_data import OddsQuinella, QuinellaOdds
from portfolio_fakes import encode_o2, fake_parse_o2, use_fake_o2_parser  # noqa: F401（autouse fixture）

RACE_ID = "2026092209010101"
RACE_KEY = "202609220901"
POST = datetime(2026, 9, 22, 10, 5, tzinfo=JST)
RACE = {"race_id": RACE_ID, "race_key": RACE_KEY, "race_date": "2026-09-22", "start_time": "1005"}
WIN = {"01": 0.4, "02": 0.3, "03": 0.2, "04": 0.1}
ALL_PAIRS = [(a, b, 100 + 37 * (a * 5 + b)) for a in range(1, 5) for b in range(a + 1, 5)]


def o2_bytes(pairs, kubun="1", mdhm="09220955"):
    return encode_o2(RACE_ID, pairs, kubun=kubun, mdhm=mdhm)


def record(pairs, kubun="1", mdhm="09220955"):
    return fake_parse_o2(o2_bytes(pairs, kubun, mdhm))


class FakeSession:
    def __init__(self, payloads):
        self.payloads = payloads

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def rt_open(self, spec, key):
        return True

    def records(self, types):
        yield from self.payloads

    def close(self):
        return None


class StubModel:
    shrink_lambda = 0.65
    odds_model_version = "stub-drift"

    def predict_ratio(self, x):
        assert x.shape[1] == len(ufb.FEATURES)
        return np.full(len(x), 0.95)


class BrokenModel(StubModel):
    def predict_ratio(self, x):
        raise RuntimeError("boom")


@pytest.fixture()
def conn(tmp_path):
    with db.connect(tmp_path / "t.db") as c:
        uf.ensure_schema(c)
        yield c


def add_win_five(c):
    c.execute("INSERT INTO timepoint_runs (race_id, slot, status, post_time, planned_at, window_end, odds_announced_at, model_version)"
              " VALUES (?,?,?,?,?,?,?,?)", (RACE_ID, "5", "completed", POST.isoformat(), "x", "y", "2026-09-22T09:59:00+09:00", "m"))
    for n, p in WIN.items():
        c.execute("INSERT INTO timepoint_predictions (race_id, race_key, race_date, place_code, race_number, post_time, slot, is_final,"
                  " horse_number, win_probability, predicted_at, prediction_method, model_version, model_sha256, feature_set_version)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (RACE_ID, RACE_KEY, "2026-09-22", "09", "01", POST.isoformat(), "5", 1, n, p, "2026-09-22T10:00:10+09:00", "m", "win-model", "s", "f"))
    for n, o in {"01": 2.5, "02": 3.3, "03": 5.0, "04": 10.0}.items():
        c.execute("INSERT INTO timepoint_odds (race_id, slot, horse_number, odds, odds_status, acquired_at, source) VALUES (?,?,?,?,?,?,?)",
                  (RACE_ID, "5", n, o, "ok", "2026-09-22T10:00:00+09:00", "jvlink:0B31"))
    c.commit()


def a_rows(c):
    cols = ", ".join(uf.INSERT_COLUMNS[:-len(uf.NEW_COLUMNS)])
    return c.execute(f"SELECT {cols} FROM umaren_predictions WHERE model_version=? ORDER BY horse_a, horse_b", (uf.MODEL_VERSION,)).fetchall()


def test_a_rows_are_identical_with_or_without_b(tmp_path):
    outputs = []
    for with_b in (False, True):
        with db.connect(tmp_path / f"{with_b}.db") as c:
            uf.ensure_schema(c)
            add_win_five(c)
            uf.freeze_race(c, RACE, [record(ALL_PAIRS, mdhm="09220950"), record(ALL_PAIRS, mdhm="09220959")], now=POST - timedelta(minutes=4),
                           variant_b=StubModel() if with_b else None)
            outputs.append(a_rows(c))
    assert outputs[0] == outputs[1] and len(outputs[0]) == 6


def test_a_and_b_share_race_timestamp_snapshot_and_odds_and_differ_only_in_the_model(conn):
    add_win_five(conn)
    assert uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4), variant_b=StubModel()) == "recorded"
    rows = conn.execute("SELECT model_version, horse_a, horse_b, prediction_timestamp, odds_announced_at, current_umaren_odds, market_probability,"
                        " win_model_version, win_predicted_at, post_time, pair_probability, predicted_final_odds, ev_projected, shrink_lambda,"
                        " odds_model_version FROM umaren_predictions").fetchall()
    a = {(r[1], r[2]): r for r in rows if r[0] == uf.MODEL_VERSION}
    b = {(r[1], r[2]): r for r in rows if r[0] == ufb.MODEL_VERSION_B}
    assert set(a) == set(b) and len(a) == 6 and uf.MODEL_VERSION != ufb.MODEL_VERSION_B
    for key in a:
        assert a[key][3:10] == b[key][3:10]                                          # 時刻・スナップショット・オッズ・市場確率・単勝入力が同一
        assert a[key][11:] == (None, None, None, None) and b[key][11] is not None     # A は新しい列が NULL のまま
    assert a[("01", "02")][10] != b[("01", "02")][10]                                # 確率だけが違う
    sums = conn.execute("SELECT model_version, SUM(pair_probability), SUM(market_probability) FROM umaren_predictions GROUP BY model_version").fetchall()
    assert all(s[1] == pytest.approx(1.0) and s[2] == pytest.approx(1.0) for s in sums)


def test_b_expected_value_columns_follow_their_definitions(conn):
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4), variant_b=StubModel())
    n = 0
    for p, odds, final, ev_p, ev_c, lower, ev_l, ev_lp in conn.execute(
            "SELECT pair_probability, current_umaren_odds, predicted_final_odds, ev_projected, ev_current, p_lower, ev_lower, ev_lower_projected"
            " FROM umaren_predictions WHERE model_version=?", (ufb.MODEL_VERSION_B,)):
        n += 1
        assert final == pytest.approx(odds * 0.95)
        assert ev_p == pytest.approx(p * final) and ev_c == pytest.approx(p * odds)
        assert ev_l == pytest.approx(lower * odds) and ev_lp == pytest.approx(lower * final)
    assert n == 6


def test_b_failure_never_blocks_a(conn):
    add_win_five(conn)
    assert uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4), variant_b=BrokenModel()) == "recorded"
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions WHERE model_version=?", (uf.MODEL_VERSION,)).fetchone()[0] == 6
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions WHERE model_version=?", (ufb.MODEL_VERSION_B,)).fetchone()[0] == 0
    reason = conn.execute("SELECT reason FROM umaren_forward_runs WHERE status='failed' AND model_version=?", (ufb.MODEL_VERSION_B,)).fetchone()[0]
    assert reason.startswith("variant_b_error")


def test_b_is_not_added_later_to_a_race_a_already_froze(conn):
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4))                    # A だけ（B 導入前）
    before = a_rows(conn)
    result = uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=2), variant_b=StubModel())
    assert result == "skipped:already_recorded"
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions WHERE model_version=?", (ufb.MODEL_VERSION_B,)).fetchone()[0] == 0
    assert a_rows(conn) == before                                                                        # A の行は不変


def test_schema_migration_is_idempotent_and_keeps_existing_rows(conn):
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4))
    before = conn.execute("SELECT * FROM umaren_predictions ORDER BY prediction_id").fetchall()
    uf.ensure_schema(conn)
    uf.ensure_schema(conn)
    assert conn.execute("SELECT * FROM umaren_predictions ORDER BY prediction_id").fetchall() == before
    assert set(uf.NEW_COLUMNS) <= {r[1] for r in conn.execute("PRAGMA table_info(umaren_predictions)")}
    view_cols = {r[1] for r in conn.execute("PRAGMA table_info(umaren_prediction_results)")}
    assert {"ev_projected", "predicted_final_odds", "hit", "payout_yen", "final_umaren_odds"} <= view_cols


def test_b_rows_are_append_only_and_joined_to_the_same_results(conn):
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4), variant_b=StubModel())
    with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
        conn.execute("UPDATE umaren_predictions SET ev_projected = 0")
    final = record([(a, b, 300) for a, b, _ in ALL_PAIRS], kubun="4", mdhm="09221010")
    uf.settle_race(conn, RACE_ID, final, [("0102", 12340, 5)], "0" * 28, "1", POST + timedelta(minutes=10))
    got = conn.execute("SELECT model_version, hit, payout_yen, final_umaren_odds FROM umaren_prediction_results WHERE horse_a='01' AND horse_b='02'").fetchall()
    assert sorted(got) == sorted([(uf.MODEL_VERSION, 1, 12340, 30.0), (ufb.MODEL_VERSION_B, 1, 12340, 30.0)])   # 同じ確定オッズ・払戻


def _patch_races(monkeypatch):
    import pandas as pd

    import keiba_ai.timepoints as tp

    monkeypatch.setattr(tp, "target_races", lambda c, d: pd.DataFrame([RACE]))


def test_recorder_pauses_under_low_memory_without_opening_jvlink_and_keeps_the_process_alive(conn, monkeypatch, tmp_path):
    """メモリが厳しい間は新規のJV-Link取得・記録をしないが、プロセスは終了せず周期を続ける（単勝run-timepointsを優先しつつ自己回復する）。"""
    _patch_races(monkeypatch)
    add_win_five(conn)
    opened, logs = [], []
    metrics = tmp_path / "metrics.jsonl"
    counts = uf.record_loop(conn, "2026-09-22", clock=lambda: POST - timedelta(minutes=4), open_session_fn=lambda: opened.append(1),
                            sleep=lambda s: None, max_cycles=5, log=logs.append, variant_b=None, metrics_path=str(metrics),
                            min_available_mb=2500, memory_probe=lambda: (900.0, 16000.0))
    assert counts.get("paused_low_memory_cycles") == 5 and opened == []          # 5周期とも一時停止（プロセスは止まらず max_cycles まで続いた）
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions").fetchone()[0] == 0
    events = [json.loads(line)["event"] for line in metrics.read_text(encoding="utf-8").splitlines()]
    assert events == ["paused_low_memory"]                                       # 一時停止は最初の1回だけ記録する（毎周期スパムしない）


def test_recorder_resumes_and_records_once_memory_recovers(conn, monkeypatch, tmp_path):
    """メモリが回復したら、同じプロセス・同じ周期の中で自動的に記録を再開する（再起動なしで復帰できること）。"""
    _patch_races(monkeypatch)
    add_win_five(conn)
    metrics = tmp_path / "metrics.jsonl"
    memory_values = iter([(900.0, 16000.0), (900.0, 16000.0), (8000.0, 16000.0), (8000.0, 16000.0)])
    counts = uf.record_loop(conn, "2026-09-22", clock=lambda: POST - timedelta(minutes=4),
                            open_session_fn=lambda: FakeSession([o2_bytes(ALL_PAIRS, mdhm="09220959")]), sleep=lambda s: None,
                            max_cycles=4, log=lambda *a: None, variant_b=None, metrics_path=str(metrics), min_available_mb=2500,
                            memory_probe=lambda: next(memory_values))
    assert counts.get("recorded") == 1 and counts.get("paused_low_memory_cycles") == 2
    assert conn.execute("SELECT COUNT(*) FROM umaren_predictions WHERE model_version=?", (uf.MODEL_VERSION,)).fetchone()[0] == 6
    events = [json.loads(line)["event"] for line in metrics.read_text(encoding="utf-8").splitlines() if "event" in line]
    assert events == ["paused_low_memory", "resumed_after_low_memory"]


def test_deadline_marking_keeps_working_while_paused_for_low_memory(conn, monkeypatch, tmp_path):
    """メモリが厳しい間も、発走時刻の期限判定（missed化）だけは止めない（見逃し防止）。JV-Linkは開かない。"""
    _patch_races(monkeypatch)
    add_win_five(conn)
    opened = []
    counts = uf.record_loop(conn, "2026-09-22", clock=lambda: POST - timedelta(seconds=10), open_session_fn=lambda: opened.append(1),
                            sleep=lambda s: None, max_cycles=1, log=lambda *a: None, variant_b=None, min_available_mb=2500,
                            memory_probe=lambda: (900.0, 16000.0))
    assert counts.get("expired") == 1 and opened == []
    assert conn.execute("SELECT reason FROM umaren_forward_runs WHERE race_id=?", (RACE_ID,)).fetchone()[0] == "deadline_passed_without_record"


def test_record_loop_writes_timing_and_memory_metrics(conn, monkeypatch, tmp_path):
    _patch_races(monkeypatch)
    add_win_five(conn)
    metrics = tmp_path / "m.jsonl"
    uf.record_loop(conn, "2026-09-22", clock=lambda: POST - timedelta(minutes=4),
                   open_session_fn=lambda: FakeSession([o2_bytes(ALL_PAIRS, mdhm="09220959")]), sleep=lambda s: None, max_cycles=3,
                   log=lambda *a: None, variant_b=StubModel(), metrics_path=str(metrics), memory_probe=lambda: (8000.0, 16000.0))
    event = json.loads(metrics.read_text(encoding="utf-8").splitlines()[0])
    assert event["result"] == "recorded" and event["variant_b"] is True
    assert {"fetch_s", "compute_a_s", "compute_b_s", "write_s", "total_s", "avail_mb"} <= set(event)


def test_drift_model_rejects_a_tampered_model_file(tmp_path):
    pytest.importorskip("lightgbm")
    source = Path("models/umaren/drift-m3-v1")
    if not source.is_dir():
        pytest.skip("モデルファイルが無い環境")
    target = tmp_path / "m"
    shutil.copytree(source, target)
    ufb.DriftModel.load(target)                                            # 正しいファイルは読める
    (target / "model_seed0.txt").write_text((target / "model_seed0.txt").read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        ufb.DriftModel.load(target)


def test_live_features_match_the_research_definition():
    cache, research = Path("data/umaren/pairs_cache.pkl"), Path("data/umaren/umaren_research.db")
    if not (cache.is_file() and research.is_file()):
        pytest.skip("研究データが無い環境")
    import pandas as pd

    pairs, _ = pd.read_pickle(cache)
    conn2 = sqlite3.connect(f"file:{research.as_posix()}?mode=ro", uri=True)
    checked = 0
    for race_id in pairs.loc[pairs["year"] == 2024, "race_id"].drop_duplicates().sample(6, random_state=3):
        part = pairs[pairs["race_id"] == race_id].sort_values(["a", "b"])
        slots = {}
        for slot in (30, 20, 10, 5):
            data = json.loads(conn2.execute("SELECT payload FROM quinella_snapshots WHERE race_id=? AND slot=?", (race_id, str(slot))).fetchone()[0])
            slots[slot] = OddsQuinella(race_id, "1", "", "x", "", "7", tuple(
                QuinellaOdds(int(a), int(b), o, "ok", int(pop) if pop is not None else None) for a, b, o, pop in data))
        win = {}
        for r in part.itertuples():
            win[f"{r.a:02d}"], win[f"{r.b:02d}"] = r.p_mkt_a, r.p_mkt_b
        rows, reason = uf.compute_race_rows({k: 1.0 / len(win) for k in win}, slots[5])
        assert reason is None
        rows = sorted(rows, key=lambda r: (r["horse_a"], r["horse_b"]))
        x = ufb.live_drift_features(rows, slots[5], slots, win)
        np.testing.assert_allclose(x, part[ufb.FEATURES].to_numpy(dtype=float), rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=race_id)
        checked += 1
    assert checked == 6


# ---- 比較ツール（umaren_compare）-----------------------------------------------------------------------------------

from keiba_ai import umaren_compare as cmp  # noqa: E402


def _settle(c, hit_kumi="0102", refund_flags="0" * 28):
    final = record([(a, b, 300) for a, b, _ in ALL_PAIRS], kubun="4", mdhm="09221010")
    uf.settle_race(c, RACE_ID, final, [(hit_kumi, 12340, 5)], refund_flags, "1", POST + timedelta(minutes=10))


def test_compare_uses_same_rows_for_both_models_and_reports_all_metrics(conn):
    pytest.importorskip("lightgbm")   # 比較ツールは研究用の集計（umaren_runner）を使う
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4), variant_b=StubModel())
    _settle(conn)
    result = cmp.compare(conn, "2026-09-22", "2026-09-22")
    assert result["filters"]["compared_races"] == 1
    assert result["same_snapshot_check"]["identical_rows_except_model"] is True and result["same_snapshot_check"]["pairs"] == 6
    assert set(result["models"]) == {"A", "B", "B_ev_current"}
    assert result["models"]["A"]["ev_used"] == "ev_current" and result["models"]["B"]["ev_used"] == "ev_projected"
    assert {"delta_race_logloss_B_minus_A", "delta_race_brier_B_minus_A"} <= set(result["head_to_head"])
    assert "top5" in result["models"]["B"]["strategies"] and "calibration_by_edge" in result["models"]["A"]["probability"]
    assert "比較に使えたレース" in cmp.format_report(result)


def test_compare_excludes_unsettled_one_model_and_refunded_races(conn):
    pytest.importorskip("lightgbm")   # 比較ツールは研究用の集計（umaren_runner）を使う
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4), variant_b=StubModel())
    assert cmp.compare(conn, "2026-09-22", "2026-09-22")["filters"]["compared_races"] == 0        # 未精算は比較しない
    _settle(conn, refund_flags="0" * 3 + "1" + "0" * 24)                                            # 4番が凍結後に取消（返還）
    result = cmp.compare(conn, "2026-09-22", "2026-09-22")
    assert result["filters"]["compared_races"] == 0 and result["filters"]["dropped_refunded(凍結後の取消)"] == 1
    assert cmp.compare(conn, "2026-09-22", "2026-09-22", include_refunded=True)["filters"]["compared_races"] == 1


def test_compare_drops_races_where_only_one_model_was_recorded(conn):
    pytest.importorskip("lightgbm")   # 比較ツールは研究用の集計（umaren_runner）を使う
    add_win_five(conn)
    uf.freeze_race(conn, RACE, [record(ALL_PAIRS)], now=POST - timedelta(minutes=4))                 # A だけ
    _settle(conn)
    result = cmp.compare(conn, "2026-09-22", "2026-09-22")
    assert result["filters"]["dropped_only_one_model"] == 1 and result["filters"]["compared_races"] == 0
