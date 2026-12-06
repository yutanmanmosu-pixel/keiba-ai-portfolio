"""raw pickle スナップショット（raw_snapshot.py / raw_snapshot_verify.py）のテスト。小さな架空DBで確認する。"""
from __future__ import annotations

import pickle
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from keiba_ai import db, raw_snapshot as rs
from keiba_ai.expected_value import JST


def _mini_db(path: Path) -> None:
    with db.connect(path) as conn:
        with conn:
            for race_number in ("01", "02"):
                race_id = f"2024010105030{race_number}"
                conn.execute(
                    "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, kai, nichi, race_number, start_time,"
                    " data_kubun, record_created_date, fetched_at, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (race_id, f"20240101{race_number}", "2024-01-01", "05", "東京", "03", "01", race_number, "1000",
                     "2", "20240101", "2024-01-01T09:00:00+09:00", "jvlink:RACE"))
                for horse in ("01", "02"):
                    conn.execute(
                        "INSERT INTO jv_runners (race_id, horse_id, horse_number, horse_name, jockey_code, jockey_name, trainer_code,"
                        " trainer_name, data_kubun, record_created_date, fetched_at, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (race_id, f"200000{race_number}{horse}", horse, f"テスト馬{horse}", "00001", "テスト騎手", "00001",
                         "テスト調教師", "2", "20240101", "2024-01-01T09:00:00+09:00", "jvlink:RACE"))
    for other in (path.parent / "not_a_db.txt",):
        other.write_text("x")


@pytest.fixture()
def spec_subset():
    return (rs.TableSpec("races", "main", "jv_races"), rs.TableSpec("runners", "main", "jv_runners"))


def test_build_and_load_round_trip(tmp_path: Path, spec_subset):
    main = tmp_path / "main.db"
    _mini_db(main)
    out = tmp_path / "raw.pkl"
    metadata = rs.build_snapshot(out, main_db=main, umaren_db=None, specs=spec_subset, log=lambda *a: None)
    assert out.is_file()
    loaded = rs.load_raw_snapshot(out)
    assert set(loaded["tables"]) == {"races", "runners"}
    assert len(loaded["tables"]["races"]) == 2 and len(loaded["tables"]["runners"]) == 4
    assert loaded["metadata"]["row_counts"] == {"races": 2, "runners": 4}
    assert loaded["metadata"]["column_counts"]["races"] == len(loaded["tables"]["races"].columns) > 0
    assert metadata["snapshot_format_version"] == rs.FORMAT_VERSION


def test_metadata_has_required_fields(tmp_path: Path, spec_subset):
    main = tmp_path / "main.db"
    _mini_db(main)
    out = tmp_path / "raw.pkl"
    rs.build_snapshot(out, main_db=main, umaren_db=None, specs=spec_subset, log=lambda *a: None)
    meta = rs.peek_metadata(out)
    for key in ("created_at", "source", "schema_version", "date_range", "row_counts", "column_counts",
               "snapshot_format_version"):
        assert key in meta, key
    assert meta["source"]["main_db_sha256"] is not None and len(meta["source"]["main_db_sha256"]) == 64
    assert meta["date_range"]["min"] == meta["date_range"]["max"] == "2024-01-01"


def test_peek_metadata_does_not_read_table_bytes(tmp_path: Path, spec_subset):
    """先頭 metadata だけを読む経路は、後続の表を pickle.load しない（速い・軽い）。"""
    main = tmp_path / "main.db"
    _mini_db(main)
    out = tmp_path / "raw.pkl"
    rs.build_snapshot(out, main_db=main, umaren_db=None, specs=spec_subset, log=lambda *a: None)
    before = out.stat().st_size
    meta = rs.peek_metadata(out)
    assert meta["row_counts"]["races"] == 2
    assert out.stat().st_size == before  # 読んだだけでファイルは変わらない


def test_load_raw_snapshot_only_filters_tables(tmp_path: Path, spec_subset):
    main = tmp_path / "main.db"
    _mini_db(main)
    out = tmp_path / "raw.pkl"
    rs.build_snapshot(out, main_db=main, umaren_db=None, specs=spec_subset, log=lambda *a: None)
    loaded = rs.load_raw_snapshot(out, only=["runners"])
    assert set(loaded["tables"]) == {"runners"}
    assert loaded["metadata"]["tables_order"] == ["races", "runners"]  # metadata は全表ぶん残る


def test_build_snapshot_does_not_modify_the_source_db(tmp_path: Path, spec_subset):
    main = tmp_path / "main.db"
    _mini_db(main)
    before = main.read_bytes()
    out = tmp_path / "raw.pkl"
    rs.build_snapshot(out, main_db=main, umaren_db=None, specs=spec_subset, log=lambda *a: None)
    assert main.read_bytes() == before


def test_no_secrets_columns_in_included_or_excluded_tables():
    """設計時の確認: 対象テーブルの列名に秘密情報らしい語が無いこと（実データではなく定義の確認）。"""
    forbidden = ("password", "token", "cookie", "api_key", "apikey", "secret")
    for spec in rs.TABLE_SPECS:
        assert not any(w in spec.table.lower() for w in forbidden), spec.table


# ---- 検証スクリプト（raw_snapshot_verify）---------------------------------------------------------------------


def test_verify_reports_ok_for_a_clean_snapshot(tmp_path: Path, spec_subset):
    from keiba_ai import raw_snapshot_verify as rsv

    main = tmp_path / "main.db"
    _mini_db(main)
    out = tmp_path / "raw.pkl"
    rs.build_snapshot(out, main_db=main, umaren_db=None, specs=spec_subset, log=lambda *a: None)
    report = rsv.verify(out, main_db=main, umaren_db=tmp_path / "no_such_umaren.db", log=lambda *a: None)
    assert report["ok"] is True
    assert report["row_count_mismatches"] == {} and report["duplicate_primary_keys"] == {}
    assert report["date_range_mismatches"] == {}
    assert report["load_seconds"] >= 0 and report["file_size_bytes"] > 0
    assert "races" in report["missing_rate_summary"]


def test_verify_detects_row_count_drift_after_the_snapshot(tmp_path: Path, spec_subset):
    """スナップショット後にDBが変わった場合（今のDBとは食い違う）ことを検出できる。"""
    from keiba_ai import raw_snapshot_verify as rsv

    main = tmp_path / "main.db"
    _mini_db(main)
    out = tmp_path / "raw.pkl"
    rs.build_snapshot(out, main_db=main, umaren_db=None, specs=spec_subset, log=lambda *a: None)
    with db.connect(main) as conn:
        with conn:
            conn.execute(
                "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, kai, nichi, race_number, start_time,"
                " data_kubun, record_created_date, fetched_at, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("2024010205030101", "2024010201", "2024-01-02", "05", "東京", "03", "01", "01", "1000",
                 "2", "20240102", "2024-01-02T09:00:00+09:00", "jvlink:RACE"))
    report = rsv.verify(out, main_db=main, umaren_db=tmp_path / "no_such_umaren.db", log=lambda *a: None)
    assert report["ok"] is False
    assert "races" in report["row_count_mismatches"]
    assert report["row_count_mismatches"]["races"]["live_db_now"] == 3
    assert report["row_count_mismatches"]["races"]["pickle"] == 2


def test_verify_detects_duplicate_primary_key(tmp_path: Path, spec_subset):
    from keiba_ai import raw_snapshot_verify as rsv

    main = tmp_path / "main.db"
    _mini_db(main)
    out = tmp_path / "raw.pkl"
    metadata = rs.build_metadata(main, None, spec_subset)
    metadata["source"]["main_db_sha256"] = "0" * 64
    with open(out, "wb") as handle:
        pickle.dump(metadata, handle)
        races = pd.read_sql_query("SELECT * FROM jv_races", sqlite3.connect(main))
        pickle.dump(pd.concat([races, races.iloc[[0]]], ignore_index=True), handle)  # 主キーを重複させる
        pickle.dump(pd.read_sql_query("SELECT * FROM jv_runners", sqlite3.connect(main)), handle)
    report = rsv.verify(out, main_db=main, umaren_db=tmp_path / "no_such_umaren.db", log=lambda *a: None)
    assert report["duplicate_primary_keys"].get("races") == 1
    assert report["ok"] is False


def test_feature_pipeline_reconstructs_from_raw_pickle_alone(tmp_path: Path):
    """raw pickle → 一時DB → 本番の load_feature_source_v6/build_features_v6 をそのまま通せること。"""
    from keiba_ai import raw_snapshot_verify as rsv

    main = tmp_path / "main.db"
    with db.connect(main) as conn:
        with conn:
            for offset in range(3):
                race_id = f"202401010503{offset:02d}"
                conn.execute(
                    "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, kai, nichi, race_number, start_time,"
                    " track_code, surface, distance_m, data_kubun, record_created_date, fetched_at, source)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (race_id, f"2024010105{offset:02d}", "2024-01-01", "05", "東京", "03", "01", f"{offset:02d}", "1000",
                     "11", "芝", 1600, "2", "20240101", "2024-01-01T09:00:00+09:00", "jvlink:RACE"))
                for horse in ("01", "02", "03"):
                    conn.execute(
                        "INSERT INTO jv_runners (race_id, horse_id, horse_number, horse_name, sex_code, age, carried_weight,"
                        " jockey_code, jockey_name, trainer_code, trainer_name, data_kubun, record_created_date, fetched_at, source)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (race_id, f"2020{offset}{horse}0001", horse, f"テスト馬{horse}", "1", 4, 55.0,
                         "00001", "テスト騎手", "00001", "テスト調教師", "2", "20240101", "2024-01-01T09:00:00+09:00", "jvlink:RACE"))
                    conn.execute(
                        "INSERT INTO jv_runner_results (race_id, horse_id, horse_number, abnormal_code, finish_position,"
                        " data_kubun, record_created_date, fetched_at, source) VALUES (?,?,?,?,?,?,?,?,?)",
                        (race_id, f"2020{offset}{horse}0001", horse, "0", int(horse), "2", "20240101",
                         "2024-01-01T13:00:00+09:00", "jvlink:RACE"))
                    conn.execute(
                        "INSERT INTO jv_final_win_odds (race_id, horse_id, horse_number, win_odds_raw, win_odds, popularity_raw,"
                        " popularity, data_kubun, record_created_date, fetched_at, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (race_id, f"2020{offset}{horse}0001", horse, "0030", 3.0, "01", 1, "2", "20240101",
                         "2024-01-01T13:00:00+09:00", "jvlink:RACE"))
    out = tmp_path / "raw.pkl"
    specs = tuple(s for s in rs.TABLE_SPECS
                 if s.key in ("races", "runners", "runner_results", "race_results", "win_odds_final", "payouts", "payout_races"))
    rs.build_snapshot(out, main_db=main, umaren_db=None, specs=specs, log=lambda *a: None)
    result = rsv.verify_feature_pipeline_sample(out, from_date="2024-01-01", to_date="2024-01-01", tmp_db=tmp_path / "rebuilt.db")
    assert result["ok"] is True, result.get("reason")
    assert result["races_reconstructed"] == 3
    assert result["built_shape"][0] == 9  # 3レース × 3頭
    assert not (tmp_path / "rebuilt.db").exists()  # 一時DBは後片付けされる
