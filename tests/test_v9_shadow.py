"""v9 shadow candidate（v9_momentum / v9_shadow_builder / v9_shadow_record）のテスト。

購入対象ではなく forward shadow 記録専用。v8本番・run-timepoints・管理UI・公開ページ・馬連forward には
一切書き込まない。10分前candidateと5分前candidateの完全分離・締切後の非バックフィル・追記のみ・
placebo/positive controlが本番コードから呼ばれないこと、を中心に確認する。
"""
from __future__ import annotations

import inspect
import json
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
import lightgbm as lgb  # noqa: E402

from keiba_ai import db  # noqa: E402
from keiba_ai import v9_momentum as vm  # noqa: E402
from keiba_ai import v9_shadow_builder as vb  # noqa: E402
from keiba_ai import v9_shadow_evaluate as ve  # noqa: E402
from keiba_ai import v9_shadow_record as vr  # noqa: E402
from keiba_ai.expected_value import JST  # noqa: E402

RACE_ID = "2026092209010101"
RACE_KEY = "202609220901"
POST = datetime(2026, 9, 22, 10, 5, tzinfo=JST)
RACE = {"race_id": RACE_ID, "race_date": "2026-09-22", "start_time": "1005"}

ODDS30 = {"01": 10.0, "02": 5.0, "03": 20.0, "04": 3.0}
ODDS20 = {"01": 9.0, "02": 5.2, "03": 18.0, "04": 2.8}
ODDS10 = {"01": 7.5, "02": 5.5, "03": 15.0, "04": 2.5}
ODDS5 = {"01": 6.0, "02": 6.0, "03": 12.0, "04": 2.2}
V8 = {"01": 0.15, "02": 0.30, "03": 0.10, "04": 0.45}


@pytest.fixture()
def conn(tmp_path):
    with db.connect(tmp_path / "t.db") as c:
        vr.ensure_schema(c)
        yield c


def add_v8(c, slot, probs, status="completed", model="timepoint-v8-live-x/base", at="2026-09-22T09:50:10+09:00"):
    c.execute("INSERT INTO timepoint_runs (race_id, slot, status, post_time, planned_at, window_end, odds_announced_at, model_version)"
              " VALUES (?,?,?,?,?,?,?,?)", (RACE_ID, slot, status, POST.isoformat(), "x", "y", at, model))
    for n, p in probs.items():
        c.execute("INSERT INTO timepoint_predictions (race_id, race_key, race_date, place_code, race_number, post_time, slot, is_final,"
                  " horse_number, win_probability, predicted_at, prediction_method, model_version, model_sha256, feature_set_version)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (RACE_ID, RACE_KEY, "2026-09-22", "09", "01", POST.isoformat(), slot, 1, n, p, at, "m", model, "s", "f"))
    c.commit()


def add_odds(c, slot, odds_map, announced="2026-09-22T09:50:00+09:00", status="ok"):
    for n, o in odds_map.items():
        c.execute("INSERT INTO timepoint_odds (race_id, slot, horse_number, odds, odds_status, announced_at, acquired_at, source)"
                  " VALUES (?,?,?,?,?,?,?,?)", (RACE_ID, slot, n, o, status, announced, announced, "test"))
    c.commit()


def seed_all_slots(c, v8_slots=("10", "5")):
    for slot in v8_slots:
        add_v8(c, slot, V8)
    add_odds(c, "30", ODDS30)
    add_odds(c, "20", ODDS20)
    add_odds(c, "10", ODDS10)
    add_odds(c, "5", ODDS5)


def _tiny_booster(feats, seed=1, rows=60):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(rows, len(feats))), columns=list(feats))
    y = rng.normal(size=rows)
    return lgb.train({"objective": "regression", "verbose": -1, "min_data_in_leaf": 1, "num_leaves": 3}, lgb.Dataset(x, y), 3)


def _fake_shadow_model(horizon: str, variant: str, version: str = "v9-test-fake") -> vr.ShadowModel:
    """DBやファイルI/Oを介さない、記録ロジック（締切・追記のみ・冪等性）だけを検証するための軽量モデル。
    予測の値そのものはでたらめでよい（数値の妥当性は build_candidate の実データテストで別に確認する）。"""
    win_feats = vm.FEATURE_COLUMNS[(horizon, variant)]
    base_feats = ("log_odds_ref", "rank_ref", "market_share_ref")
    return vr.ShadowModel(version, horizon, variant, [_tiny_booster(win_feats)], 1.0, win_feats,
                          [_tiny_booster(base_feats)], 1.0, base_feats, [_tiny_booster(win_feats)], 1.0, win_feats)


# ---------------------------------------------------------------------------------------------------------
# 定義（事前固定）: horizon分離・特徴量が研究定義とずれていないこと
# ---------------------------------------------------------------------------------------------------------


def test_slots_for_horizon_10_structurally_excludes_five_minute_slot():
    assert vm.SLOTS_FOR_HORIZON["10"] == ("30", "20", "10")
    assert vm.SLOTS_FOR_HORIZON["5"] == ("30", "20", "10", "5")
    assert "5" not in vm.SLOTS_FOR_HORIZON["10"]


def test_ten_minute_variants_never_reference_five_minute_only_columns():
    forbidden = ("log_ratio_10_to_5", "log_ratio_30_to_5", "market_share_change_10_to_5",
                "market_share_change_30_to_5", "popularity_change_10_to_5")
    for (horizon, _variant), cols in vm.FEATURE_COLUMNS.items():
        if horizon != "10":
            continue
        assert not any(c in forbidden for c in cols), cols


def test_shadow_candidates_are_exactly_the_pre_registered_selection():
    """docs/v9_shadow_selection_rule.md の結論どおり: 10分前はB・C両方、5分前はCのみ。"""
    assert set(vm.FEATURE_COLUMNS) == {("10", "b_simple"), ("10", "c_relative"), ("5", "c_relative")}
    assert vb.SELECTION == {"10": ("b_simple", "c_relative"), "5": ("c_relative",)}


def test_feature_columns_match_research_definition_exactly():
    vb._assert_no_feature_drift_from_research()  # 例外が出ないこと（importでも呼ばれるが明示）


def test_feature_drift_check_actually_catches_a_mismatch(monkeypatch):
    monkeypatch.setitem(vm.FEATURE_COLUMNS, ("10", "b_simple"), ("log_odds_ref",))  # 列を減らして壊す
    with pytest.raises(AssertionError):
        vb._assert_no_feature_drift_from_research()


# ---------------------------------------------------------------------------------------------------------
# build_live_columns / build_live_features（本番DBを読むだけ。PITの直接確認）
# ---------------------------------------------------------------------------------------------------------


def test_build_live_columns_none_when_v8_not_completed(conn):
    add_odds(conn, "30", ODDS30)
    add_odds(conn, "20", ODDS20)
    add_odds(conn, "10", ODDS10)
    assert vm.build_live_columns(conn, RACE_ID, "10") is None
    add_v8(conn, "10", V8, status="running")
    assert vm.build_live_columns(conn, RACE_ID, "10") is None


def test_build_live_columns_excludes_horses_with_bad_odds_status_at_reference_slot(conn):
    add_v8(conn, "10", V8)
    add_odds(conn, "30", ODDS30)
    add_odds(conn, "20", ODDS20)
    for n, o in ODDS10.items():
        conn.execute("INSERT INTO timepoint_odds (race_id, slot, horse_number, odds, odds_status, announced_at, acquired_at, source)"
                    " VALUES (?,?,?,?,?,?,?,?)", (RACE_ID, "10", n, o, "cancelled" if n == "01" else "ok", "t", "t", "test"))
    conn.commit()
    live = vm.build_live_columns(conn, RACE_ID, "10")
    assert live is not None and "01" not in live.horse_numbers and "02" in live.horse_numbers


def test_build_live_features_x_shape_matches_declared_feature_columns(conn):
    seed_all_slots(conn)
    for (horizon, variant), feats in vm.FEATURE_COLUMNS.items():
        live = vm.build_live_features(conn, RACE_ID, horizon, variant)
        assert live is not None
        assert live.x.shape == (len(live.horse_numbers), len(feats))
        assert len(live.horse_numbers) == 4


def test_v9_probability_and_v8_probability_both_sum_to_one_per_race(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "c_relative")
    live = vm.build_live_columns(conn, RACE_ID, "10")
    predicted = model.predict(live)
    assert predicted["v8_probability"].sum() == pytest.approx(1.0)
    assert predicted["v9_probability"].sum() == pytest.approx(1.0, abs=1e-8)


def test_horizon_10_is_structurally_unaffected_by_presence_of_five_minute_odds(tmp_path):
    """10分前candidateの出力は、5分前オッズが存在するかどうか・どんな値かに一切左右されない
    （load_timepoint_odds がSQLで30/20/10しか読まないため。要件13の中心）。"""

    def build(with_five: bool, five_map=None):
        with db.connect(tmp_path / f"pit_{with_five}_{id(five_map)}.db") as c:
            vr.ensure_schema(c)
            add_v8(c, "10", V8)
            add_odds(c, "30", ODDS30)
            add_odds(c, "20", ODDS20)
            add_odds(c, "10", ODDS10)
            if with_five:
                add_odds(c, "5", five_map)
            out = {}
            for variant in ("b_simple", "c_relative"):
                out[variant] = vm.build_live_features(c, RACE_ID, "10", variant)
            return out

    without = build(False)
    with_normal = build(True, ODDS5)
    with_garbage = build(True, {"01": 999.0, "02": 0.01, "03": 500.0, "04": 1.0})
    for variant in ("b_simple", "c_relative"):
        np.testing.assert_allclose(without[variant].x, with_normal[variant].x)
        np.testing.assert_allclose(without[variant].x, with_garbage[variant].x)
        np.testing.assert_allclose(without[variant].v8_probability, with_garbage[variant].v8_probability)


def test_horizon_5_output_changes_when_five_minute_odds_change(tmp_path):
    """上のPITテストが意味を持つことの確認（要件13が非自明であること）: 5分前candidateは5分前オッズを
    変えると出力が変わる（10分前candidateとの対比。10分前は上のテストのとおり一切変わらない）。"""
    def build(five_map):
        with db.connect(tmp_path / f"nv_{tuple(five_map.values())}.db") as c:
            vr.ensure_schema(c)
            add_v8(c, "5", V8)
            add_odds(c, "30", ODDS30)
            add_odds(c, "20", ODDS20)
            add_odds(c, "10", ODDS10)
            add_odds(c, "5", five_map)
            return vm.build_live_features(c, RACE_ID, "5", "c_relative")

    base = build(ODDS5)
    changed = build({"01": 1.5, "02": 40.0, "03": 12.0, "04": 2.2})
    assert not np.allclose(base.x, changed.x)


def test_v9_momentum_module_never_references_result_or_settlement_tables():
    """5分前candidateも、将来の確定オッズ・着順・払戻には一切触れない（要件13の(b)(c)）。build_live_columns/
    build_live_features のソースに、結果・精算系のテーブル/列名が一度も出てこないことを直接確認する。
    （"final_odds_baseline"/"final_odds_momentum" はモデル群の名前としてdocstringに出てくるだけなので対象外。
    実際のテーブル/列参照は "jv_final_win_odds"（確定単勝オッズ）・"finish_position"（着順）で判定する）。"""
    source = inspect.getsource(vm)
    forbidden = ("jv_runner_results", "jv_final_win_odds", "jv_payout", "jv_race_results", "finish_position")
    hits = [w for w in forbidden if w in source]
    assert not hits, f"v9_momentum.py が結果・確定オッズ・払戻に触れています: {hits}"


def test_record_one_and_predict_never_reference_result_tables():
    forbidden = ("jv_runner_results", "jv_final_win_odds", "jv_payout", "jv_race_results")
    for fn in (vr.record_one, vr.ShadowModel.predict):
        source = inspect.getsource(fn)
        hits = [w for w in forbidden if w in source]
        assert not hits, f"{fn.__qualname__} が結果・確定オッズ・払戻のテーブルに触れています: {hits}"


# ---------------------------------------------------------------------------------------------------------
# placebo / positive control は研究専用（要件14: 本番candidateからは絶対に呼ばれない）
# ---------------------------------------------------------------------------------------------------------


def test_positive_control_and_placebo_are_not_reachable_from_production_v9_modules():
    forbidden = ("fit_positive_control", "placebo", "LEAK_final_log_odds", "shuffle_race", "shuffle_year")
    for module in (vm, vb, vr):
        source = inspect.getsource(module)
        hits = [w for w in forbidden if w in source]
        assert not hits, f"{module.__name__} が研究専用のplacebo/positive control機構を参照しています: {hits}"


# ---------------------------------------------------------------------------------------------------------
# record_one: 締切・追記のみ・冪等性・v8テーブル不可侵
# ---------------------------------------------------------------------------------------------------------


def test_record_one_writes_once_and_never_backfills_after_deadline(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    ok_time = POST - timedelta(minutes=8)
    assert vr.record_one(conn, RACE, model, now=ok_time, feature_set_version="v1") == "recorded"
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions").fetchone()[0] == 4

    too_late = POST - timedelta(seconds=10)
    fresh_model = _fake_shadow_model("5", "c_relative", version="v9-test-fake-5m")
    assert vr.record_one(conn, RACE, fresh_model, now=too_late, feature_set_version="v1") == "skipped:too_late"
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions WHERE shadow_model_version=?",
                        (fresh_model.version,)).fetchone()[0] == 0
    # 発走からずっと後（結果が出た後）にもう一度呼んでも、絶対に書かれない（バックフィル禁止）
    assert vr.record_one(conn, RACE, fresh_model, now=POST + timedelta(hours=3), feature_set_version="v1") == "skipped:too_late"
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions WHERE shadow_model_version=?",
                        (fresh_model.version,)).fetchone()[0] == 0
    assert conn.execute("SELECT reason FROM v9_shadow_forward_runs WHERE status='skipped' AND shadow_model_version=?",
                        (fresh_model.version,)).fetchone()[0].startswith("too_late")


def test_record_one_does_not_duplicate_when_called_again(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    now = POST - timedelta(minutes=8)
    assert vr.record_one(conn, RACE, model, now=now, feature_set_version="v1") == "recorded"
    n = conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions").fetchone()[0]
    assert vr.record_one(conn, RACE, model, now=now, feature_set_version="v1") == "skipped:already_recorded"
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions").fetchone()[0] == n


def test_record_one_waits_when_v8_slot_prediction_not_ready(conn):
    add_odds(conn, "30", ODDS30)
    add_odds(conn, "20", ODDS20)
    add_odds(conn, "10", ODDS10)
    model = _fake_shadow_model("10", "b_simple")
    assert vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1") == "waiting:v8_prediction_or_odds"
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions").fetchone()[0] == 0


def test_recorder_never_writes_to_v8_or_odds_tables(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    tables = ("timepoint_runs", "timepoint_predictions", "timepoint_odds")
    before = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1")
    after = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    assert before == after


def test_v9_shadow_tables_are_append_only(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1")
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions").fetchone()[0] > 0
    for sql in ("UPDATE v9_shadow_predictions SET v9_probability = 0.5", "DELETE FROM v9_shadow_predictions",
               "UPDATE v9_shadow_forward_runs SET status = 'x'", "DELETE FROM v9_shadow_forward_runs"):
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            conn.execute(sql)


def test_unique_constraint_prevents_duplicate_rows_at_db_level(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1")
    row = conn.execute(f"SELECT {', '.join(vr.INSERT_COLUMNS)} FROM v9_shadow_predictions LIMIT 1").fetchone()
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(f"INSERT INTO v9_shadow_predictions ({', '.join(vr.INSERT_COLUMNS)})"
                    f" VALUES ({', '.join('?' * len(vr.INSERT_COLUMNS))})", row)


def test_slot_check_constraint_rejects_values_other_than_10_or_5(conn):
    cols = ", ".join(vr.INSERT_COLUMNS)
    values = {"race_id": "r", "race_date": "2026-09-22", "post_time": "t", "horse_number": "01", "slot": "30",
             "shadow_candidate": "b_simple", "v8_model_version": "m", "v8_predicted_at": "t", "v8_probability": 0.1,
             "v9_probability": 0.1, "probability_delta": 0.0, "current_odds": 5.0, "momentum_log_ratio_ref": 0.0,
             "momentum_rank_in_race": 1.0, "predicted_final_odds_v8": 5.0, "predicted_final_odds_v9": 5.0,
             "ev_projected_v8": 0.5, "ev_projected_v9": 0.5, "shadow_model_version": "v", "feature_set_version": "f",
             "prediction_timestamp": "t"}
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(f"INSERT INTO v9_shadow_predictions ({cols}) VALUES ({', '.join('?' * len(vr.INSERT_COLUMNS))})",
                    tuple(values[c] for c in vr.INSERT_COLUMNS))


def test_results_are_joined_later_by_view_and_prediction_rows_stay_untouched(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1")
    snapshot = conn.execute("SELECT * FROM v9_shadow_predictions ORDER BY prediction_id").fetchall()
    before = conn.execute("SELECT actual_win, actual_final_odds FROM v9_shadow_prediction_results").fetchall()
    assert all(a is None and b is None for a, b in before)

    conn.execute("INSERT INTO jv_runner_results (race_id, horse_id, horse_number, abnormal_code, finish_position, data_kubun,"
                " record_created_date, fetched_at, source) VALUES (?,?,?,?,?,?,?,?,?)",
                (RACE_ID, "h04", "04", "0", 1, "7", "t", "t", "test"))
    conn.execute("INSERT INTO jv_final_win_odds (race_id, horse_id, horse_number, win_odds, data_kubun, record_created_date,"
                " fetched_at, source) VALUES (?,?,?,?,?,?,?,?)", (RACE_ID, "h04", "04", 2.1, "7", "t", "t", "test"))
    conn.commit()
    after = {r[0]: r[1:] for r in conn.execute("SELECT horse_number, actual_win, actual_final_odds"
                                               " FROM v9_shadow_prediction_results WHERE horse_number='04'")}
    assert after["04"] == (1, 2.1)
    assert conn.execute("SELECT * FROM v9_shadow_predictions ORDER BY prediction_id").fetchall() == snapshot


# ---------------------------------------------------------------------------------------------------------
# record_loop: 優先度最下位・メモリガード・締切一掃
# ---------------------------------------------------------------------------------------------------------


def test_record_loop_pauses_new_work_under_low_memory_but_still_checks_deadline(conn, monkeypatch):
    import keiba_ai.timepoints as tp

    monkeypatch.setattr(tp, "target_races", lambda c, d: pd.DataFrame([RACE]))
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    counts = vr.record_loop(conn, "2026-09-22", [model], clock=lambda: POST - timedelta(minutes=15), sleep=lambda s: None,
                            max_cycles=3, log=lambda *a: None, memory_probe=lambda: (100.0, 8000.0))
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions").fetchone()[0] == 0
    assert counts.get("paused_low_memory_cycles", 0) == 3


def test_record_loop_resumes_and_records_once_memory_recovers(conn, monkeypatch):
    import keiba_ai.timepoints as tp

    monkeypatch.setattr(tp, "target_races", lambda c, d: pd.DataFrame([RACE]))
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    probes = iter([(100.0, 8000.0), (100.0, 8000.0), (5000.0, 8000.0), (5000.0, 8000.0)])
    counts = vr.record_loop(conn, "2026-09-22", [model], clock=lambda: POST - timedelta(minutes=15), sleep=lambda s: None,
                            max_cycles=4, log=lambda *a: None, memory_probe=lambda: next(probes))
    assert counts.get("recorded", 0) == 1
    assert conn.execute("SELECT COUNT(DISTINCT race_id) FROM v9_shadow_predictions").fetchone()[0] == 1


def test_record_loop_marks_missed_at_deadline_without_ever_writing(conn, monkeypatch):
    import keiba_ai.timepoints as tp

    monkeypatch.setattr(tp, "target_races", lambda c, d: pd.DataFrame([RACE]))
    # v8予測は最後まで来ない（間に合わなかった想定） -> 欠測のまま、他は一切遅延させない
    add_odds(conn, "30", ODDS30)
    add_odds(conn, "20", ODDS20)
    add_odds(conn, "10", ODDS10)
    model = _fake_shadow_model("10", "b_simple")
    counts = vr.record_loop(conn, "2026-09-22", [model], clock=lambda: POST + timedelta(seconds=5), sleep=lambda s: None,
                            max_cycles=2, log=lambda *a: None, memory_probe=lambda: (8000.0, 8000.0))
    assert counts == {"expired": 1}
    assert conn.execute("SELECT COUNT(*) FROM v9_shadow_predictions").fetchone()[0] == 0
    reason = conn.execute("SELECT reason FROM v9_shadow_forward_runs").fetchone()[0]
    assert "deadline_passed" in reason


def test_record_loop_never_opens_jvlink_it_has_no_such_parameter():
    """v9_shadow_record.record_loop は JV-Link セッションを一切扱わない設計であること（シグネチャに存在しない）。"""
    params = set(inspect.signature(vr.record_loop).parameters)
    assert "open_session_fn" not in params


# ---------------------------------------------------------------------------------------------------------
# モデル発見・ロード（SHA-256照合・特徴量整合）
# ---------------------------------------------------------------------------------------------------------


def _write_fake_candidate(base, name: str, horizon: str, candidate: str) -> None:  # noqa: ANN001
    d = base / name
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"shadow_model_version": name, "horizon": horizon, "candidate": candidate}),
                                     encoding="utf-8")


def test_freeze_forward_candidates_locks_in_exact_versions_and_refuses_silent_overwrite(tmp_path):
    base = tmp_path / "candidates"
    _write_fake_candidate(base, "v9-10m-shadow-b-20260101-000000", "10", "b_simple")
    _write_fake_candidate(base, "v9-5m-shadow-c-20260101-000000", "5", "c_relative")
    manifest_path = tmp_path / "frozen.json"

    path = vr.freeze_forward_candidates(base_dir=base, manifest_path=manifest_path)
    assert path == manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["shadow_model_versions"]) == {"v9-10m-shadow-b-20260101-000000", "v9-5m-shadow-c-20260101-000000"}

    # あとから改善版を勝手に作っても、freeze済みマニフェストは自動的にはすり替わらない（要件2）
    _write_fake_candidate(base, "v9-10m-shadow-b-20260201-000000", "10", "b_simple")
    with pytest.raises(FileExistsError):
        vr.freeze_forward_candidates(base_dir=base, manifest_path=manifest_path)
    unchanged = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert unchanged == manifest   # 上書きされていない

    dirs = vr.load_frozen_candidate_dirs(manifest_path=manifest_path, base_dir=base)
    assert {d.name for d in dirs} == {"v9-10m-shadow-b-20260101-000000", "v9-5m-shadow-c-20260101-000000"}  # 新しい方は使われない


def test_freeze_forward_candidates_can_be_force_replaced_explicitly(tmp_path):
    base = tmp_path / "candidates"
    _write_fake_candidate(base, "v9-10m-shadow-b-20260101-000000", "10", "b_simple")
    manifest_path = tmp_path / "frozen.json"
    vr.freeze_forward_candidates(base_dir=base, manifest_path=manifest_path)
    _write_fake_candidate(base, "v9-10m-shadow-b-20260201-000000", "10", "b_simple")
    vr.freeze_forward_candidates(base_dir=base, manifest_path=manifest_path, force=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["shadow_model_versions"] == ["v9-10m-shadow-b-20260201-000000"]  # 明示的forceなら更新される


def test_load_frozen_candidate_dirs_fails_clearly_when_not_yet_frozen(tmp_path):
    with pytest.raises(FileNotFoundError, match="freeze"):
        vr.load_frozen_candidate_dirs(manifest_path=tmp_path / "missing.json", base_dir=tmp_path)


def test_cli_record_refuses_to_run_before_freeze(tmp_path):
    db_path = str(tmp_path / "cli2.db")
    empty_candidates_dir = str(tmp_path / "no_candidates")
    assert vr.main(["--db", db_path, "--candidates-dir", empty_candidates_dir, "init"]) == 0
    assert vr.main(["--db", db_path, "--candidates-dir", empty_candidates_dir, "record", "--date", "20260922"]) == 1


def test_cli_freeze_then_record_smoke(tmp_path):
    db_path = str(tmp_path / "cli3.db")
    candidates_dir = tmp_path / "candidates"
    _write_fake_candidate(candidates_dir, "v9-10m-shadow-b-20260101-000000", "10", "b_simple")
    assert vr.main(["--db", db_path, "--candidates-dir", str(candidates_dir), "init"]) == 0
    # フェイクcandidateはモデルファイル一式が無いので freeze 自体は通るが、record は読み込みで失敗する
    # （= freezeの有無だけを試験するテストなので、ロード失敗そのものはここでは範囲外。CLIが例外を投げず
    #   終了コード1で明確に伝えることだけを確認する）
    assert vr.main(["--db", db_path, "--candidates-dir", str(candidates_dir), "freeze"]) == 0
    assert vr.main(["--db", db_path, "--candidates-dir", str(candidates_dir), "record", "--date", "20260922"]) == 1


def test_discover_latest_candidates_picks_newest_per_horizon_and_candidate(tmp_path):
    base = tmp_path / "candidates"
    for name, horizon, candidate in [("v9-10m-shadow-b-20260101-000000", "10", "b_simple"),
                                     ("v9-10m-shadow-b-20260201-000000", "10", "b_simple"),
                                     ("v9-10m-shadow-c-20260101-000000", "10", "c_relative"),
                                     ("v9-5m-shadow-c-20260101-000000", "5", "c_relative")]:
        d = base / name
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps({"horizon": horizon, "candidate": candidate}), encoding="utf-8")
    names = {p.name for p in vr.discover_latest_candidates(base)}
    assert names == {"v9-10m-shadow-b-20260201-000000", "v9-10m-shadow-c-20260101-000000", "v9-5m-shadow-c-20260101-000000"}


def test_shadow_model_load_verifies_sha256_and_feature_order(tmp_path):
    import hashlib

    directory = tmp_path / "cand"
    directory.mkdir()
    win_feats = list(vm.FEATURE_COLUMNS[("10", "b_simple")])
    booster = _tiny_booster(win_feats)
    booster.save_model(str(directory / "win_residual_seed0.txt"))
    base_booster = _tiny_booster(("log_odds_ref", "rank_ref", "market_share_ref"))
    base_booster.save_model(str(directory / "final_odds_baseline_seed0.txt"))
    mom_booster = _tiny_booster(win_feats)
    mom_booster.save_model(str(directory / "final_odds_momentum_seed0.txt"))

    def sha(name):
        return hashlib.sha256((directory / name).read_bytes()).hexdigest()

    metadata = {"shadow_model_version": "v9-10m-shadow-b-test", "horizon": "10", "candidate": "b_simple",
               "win_residual": {"features": win_feats, "alpha": 1.1, "files_sha256": {"win_residual_seed0.txt": sha("win_residual_seed0.txt")}},
               "final_odds_baseline": {"features": ["log_odds_ref", "rank_ref", "market_share_ref"], "smear": 1.0,
                                      "files_sha256": {"final_odds_baseline_seed0.txt": sha("final_odds_baseline_seed0.txt")}},
               "final_odds_momentum": {"features": win_feats, "smear": 1.0,
                                      "files_sha256": {"final_odds_momentum_seed0.txt": sha("final_odds_momentum_seed0.txt")}}}
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    model = vr.ShadowModel.load(directory)
    assert model.version == "v9-10m-shadow-b-test" and model.win_alpha == pytest.approx(1.1)

    (directory / "win_residual_seed0.txt").write_bytes((directory / "win_residual_seed0.txt").read_bytes() + b"\n# tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        vr.ShadowModel.load(directory)


def test_shadow_model_load_rejects_feature_mismatch_with_current_v9_momentum_definition(tmp_path):
    import hashlib

    directory = tmp_path / "cand"
    directory.mkdir()
    wrong_feats = ["log_odds_ref"]   # v9_momentum.FEATURE_COLUMNS[("10","b_simple")] とは一致しない
    booster = _tiny_booster(wrong_feats)
    booster.save_model(str(directory / "win_residual_seed0.txt"))
    digest = hashlib.sha256((directory / "win_residual_seed0.txt").read_bytes()).hexdigest()
    metadata = {"shadow_model_version": "v9-10m-shadow-b-bad", "horizon": "10", "candidate": "b_simple",
               "win_residual": {"features": wrong_feats, "alpha": 1.0, "files_sha256": {"win_residual_seed0.txt": digest}},
               "final_odds_baseline": {"features": [], "smear": 1.0, "files_sha256": {}},
               "final_odds_momentum": {"features": [], "smear": 1.0, "files_sha256": {}}}
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="features"):
        vr.ShadowModel.load(directory)


# ---------------------------------------------------------------------------------------------------------
# CLI（init / status）のスモークテスト
# ---------------------------------------------------------------------------------------------------------


def test_cli_init_and_status_do_not_crash(tmp_path):
    db_path = str(tmp_path / "cli.db")
    assert vr.main(["--db", db_path, "init"]) == 0
    assert vr.main(["--db", db_path, "status", "--date", "20260922"]) == 0


# ---------------------------------------------------------------------------------------------------------
# v9_shadow_evaluate（読み取り専用。forward評価）
# ---------------------------------------------------------------------------------------------------------


def _settle(c, winner="04"):
    for n in ("01", "02", "03", "04"):
        c.execute("INSERT INTO jv_runner_results (race_id, horse_id, horse_number, abnormal_code, finish_position, data_kubun,"
                 " record_created_date, fetched_at, source) VALUES (?,?,?,?,?,?,?,?,?)",
                 (RACE_ID, f"h{n}", n, "0", 1 if n == winner else 2, "7", "t", "t", "test"))
        c.execute("INSERT INTO jv_final_win_odds (race_id, horse_id, horse_number, win_odds, data_kubun, record_created_date,"
                 " fetched_at, source) VALUES (?,?,?,?,?,?,?,?)", (RACE_ID, f"h{n}", n, ODDS5[n] * 0.95, "7", "t", "t", "test"))
    c.commit()


def test_load_settled_excludes_unsettled_rows(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1")
    assert ve.load_settled(conn, slot="10").empty     # 結果がまだ無い
    _settle(conn)
    settled = ve.load_settled(conn, slot="10")
    assert len(settled) == 4 and settled["actual_win"].sum() == 1


def test_evaluate_slot_returns_none_when_nothing_settled_yet(conn):
    """本番DBにまだ結果付きのshadow予測が無い現状でも、評価ツールは例外を出さない。"""
    assert ve.evaluate_slot(conn, "10") is None
    assert ve.evaluate_slot(conn, "5") is None


def test_evaluate_slot_produces_sane_metrics_once_settled(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1")
    _settle(conn)
    block = ve.evaluate_slot(conn, "10")
    assert block is not None
    by_version = block[model.version]
    wp = by_version["win_probability"]
    assert wp["v8"]["races"] == 1 and wp["v9"]["rows"] == 4
    assert 0.0 <= wp["v8"]["race_logloss"]
    fo = by_version["final_odds"]
    assert fo["v8_baseline"]["n"] == 4 and fo["v9_momentum"]["n"] == 4
    assert fo["v8_baseline"]["log_mae"] >= 0.0
    bucket = by_version["momentum_bucket"]
    assert {r["bucket"] for r in bucket["all_runners"]} == {"steamed(売れた)", "unchanged", "eased(売れ残った)"}
    assert "本番採用" in bucket["favorite_rank_2_to_3_only"]["note"]   # 要件11・15: 今は本番の挙動に使わない旨の明記
    roi = by_version["reference_roi_not_a_purchase_rule"]
    assert roi["top_pick_by_v8"]["note"] == "参考値のみ。購入ルールではない。"


def test_evaluate_never_writes_anything(conn):
    seed_all_slots(conn)
    model = _fake_shadow_model("10", "b_simple")
    vr.record_one(conn, RACE, model, now=POST - timedelta(minutes=8), feature_set_version="v1")
    _settle(conn)
    tables = ("v9_shadow_predictions", "v9_shadow_forward_runs", "timepoint_runs", "timepoint_predictions",
             "timepoint_odds", "jv_runner_results", "jv_final_win_odds")
    before = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    ve.run_report(conn)
    after = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    assert before == after
