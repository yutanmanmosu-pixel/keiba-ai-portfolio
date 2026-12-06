from __future__ import annotations

import hashlib
import json
from pathlib import Path

from keiba_ai import db
from keiba_ai.target_csv import TargetCsvProvider


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_reimport_does_not_duplicate(small_csv: Path, tmp_path: Path) -> None:
    db_path = tmp_path / "keiba.db"
    before_hash = _sha(small_csv)
    with db.connect(db_path) as conn:
        db.save_batch(conn, TargetCsvProvider(small_csv).load())
        first = db.table_counts(conn)
        db.save_batch(conn, TargetCsvProvider(small_csv).load())
        second = db.table_counts(conn)
    assert first["races"] == second["races"] == 2
    assert first["runners"] == second["runners"] == 5
    assert first["results"] == second["results"] == 5
    assert second["import_runs"] == 2
    assert _sha(small_csv) == before_hash  # 元のCSVは変更しない


def test_ids_keep_leading_zeros_and_raw_values_are_traceable(small_csv: Path, tmp_path: Path) -> None:
    with db.connect(tmp_path / "keiba.db") as conn:
        run_id = db.save_batch(conn, TargetCsvProvider(small_csv).load())
        row = conn.execute(
            "SELECT ru.horse_number, ru.horse_id, ru.jockey_id, ru.source_row_id, ru.raw_values_json,"
            " ir.source_sha256, ir.status FROM runners ru JOIN import_runs ir USING (import_run_id)"
            " WHERE ru.race_id = '2017010505010101' AND ru.horse_number = '01'"
        ).fetchone()
        frame = db.load_model_frame(conn)
    assert run_id == 1
    horse_number, horse_id, jockey_id, source_row_id, raw_json, sha, status = row
    assert (horse_number, horse_id, jockey_id, source_row_id) == ("01", "01100001", "00660", "0517110101")
    assert len(json.loads(raw_json)) == 52
    assert sha == _sha(small_csv)
    assert status == "success"
    assert frame["horse_number"].tolist()[:3] == ["01", "02", "03"]


def test_final_odds_are_not_stored_as_snapshots(small_csv: Path, tmp_path: Path) -> None:
    with db.connect(tmp_path / "keiba.db") as conn:
        db.save_batch(conn, TargetCsvProvider(small_csv).load())
        assert db.table_counts(conn)["odds_snapshots"] == 0
        stored = conn.execute(
            "SELECT win_odds_final_raw, win_odds_final FROM results WHERE abnormal_code_raw = '1'"
        ).fetchone()
    assert stored == ("  -5.0", None)
