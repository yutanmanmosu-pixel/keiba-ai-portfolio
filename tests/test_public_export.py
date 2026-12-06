"""外部公開用の書き出しのテスト（公開してよい項目だけか・10分前が最終か・DBを書き換えないか）。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from keiba_ai import db
from keiba_ai.errors import KeibaAIError
from keiba_ai.expected_value import JST
from keiba_ai.public_export import (
    ALLOWED_HORSE_KEYS,
    ALLOWED_RACE_KEYS,
    ALLOWED_TOP_KEYS,
    assert_public_safe,
    build_public_payload,
    export_public,
    render_page,
)

RACE_DATE = "2026-09-21"
RACE_ID = "2026092106040811"
# (horse_number, name, win_probability, predicted_final_odds, ev_projected, ev_rank, probability_rank)
DEFAULT_HORSES = [("01", "カクウイチ", 0.31, 4.2, 1.30, 1, 1), ("02", "カクウニ", 0.18, 6.0, 1.08, 2, 2),
                  ("03", "カクウサン", 0.11, 7.5, 0.83, 3, 3)]
# EV順位とAI勝率順位が入れ替わる例（本命=勝率1位・馬番03、大穴=EV1位・馬番01）
DIVERGENT_HORSES = [("01", "オオアナ", 0.05, 30.0, 1.50, 1, 3), ("02", "チュウケン", 0.20, 5.0, 1.00, 2, 2),
                    ("03", "ホンメイ", 0.40, 2.4, 0.96, 3, 1)]


def _insert(conn: sqlite3.Connection, slot: str, *, race_id: str = RACE_ID, is_final: int = 0,
           horses: list[tuple] = DEFAULT_HORSES) -> None:
    with conn:
        for number, name, probability, final_odds, ev, ev_rank, prob_rank in horses:
            conn.execute(
                "INSERT INTO timepoint_predictions (race_id, race_key, race_date, place_code, place_name, race_number,"
                " post_time, slot, is_final, horse_number, horse_name, win_probability, predicted_final_odds, ev_projected,"
                " ev_projected_rank, expected_value, expected_value_rank, probability_rank, predicted_at, prediction_method,"
                " model_version, model_sha256, feature_set_version)"
                " VALUES (?, '202609210611', ?, '06', '中山', '11', '2026-09-21T15:45:00+09:00', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,"
                " ?, '2026-09-21T15:40:00+09:00', 'base_lgbm', 'timepoint-v7-live-test', ?, 'jv-features-v6')",
                (race_id, RACE_DATE, slot, is_final, number, name, probability, final_odds, ev, ev_rank, ev, ev_rank,
                 prob_rank, "0" * 64))


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "public.db") as connection:
        yield connection


def test_payload_has_only_the_allowed_fields(conn: sqlite3.Connection) -> None:
    _insert(conn, "10", is_final=1)
    payload = build_public_payload(conn, RACE_DATE, now=datetime(2026, 9, 21, 15, 41, tzinfo=JST))
    assert set(payload) <= set(ALLOWED_TOP_KEYS)
    race = payload["races"][0]  # type: ignore[index]
    assert set(race) <= set(ALLOWED_RACE_KEYS)
    assert race["place"] == "中山" and race["race_number"] == "11" and race["post_time"] == "15:45"
    assert race["final_slot"] == "10分前"
    horse = race["horses"][0]
    assert set(horse) <= set(ALLOWED_HORSE_KEYS)
    assert horse == {"rank": 1, "number": "1", "name": "カクウイチ", "win_probability": 31.0, "win_probability_rank": 1,
                     "predicted_final_odds": 4.2, "expected_value": 1.3}
    # 内部情報は1つも出ていない
    text = json.dumps(payload, ensure_ascii=False)
    for word in (RACE_ID, "timepoint-v7", "jv-features", "0" * 64, "base_lgbm", "model", "sha"):
        assert word not in text


def test_public_final_slot_is_ten_minutes_with_fallback_to_twenty_then_thirty(conn: sqlite3.Connection) -> None:
    """一般公開の最終予測は10分前。10分前が無ければ20分前→30分前。自分用管理UIの5分前最終とは別ルール。"""
    _insert(conn, "30")
    assert build_public_payload(conn, RACE_DATE)["races"][0]["final_slot"] == "30分前"  # type: ignore[index]
    _insert(conn, "20")
    assert build_public_payload(conn, RACE_DATE)["races"][0]["final_slot"] == "20分前"  # type: ignore[index]
    _insert(conn, "10")
    payload = build_public_payload(conn, RACE_DATE)
    assert payload["races"][0]["final_slot"] == "10分前"  # type: ignore[index]
    assert len(payload["races"][0]["horses"]) == 3  # type: ignore[index]  # 時点が混ざらない


def test_five_minute_prediction_is_never_used_even_though_it_is_saved(conn: sqlite3.Connection) -> None:
    """5分前が保存されていても、一般公開には絶対に使わない（10分前のままであること）。"""
    _insert(conn, "10")
    _insert(conn, "5", is_final=1, horses=DIVERGENT_HORSES)  # 5分前だけ別の値（もし混ざれば必ず気づく）
    payload = build_public_payload(conn, RACE_DATE)
    race = payload["races"][0]  # type: ignore[index]
    assert race["final_slot"] == "10分前"
    numbers = [h["number"] for h in race["horses"]]
    assert numbers == ["1", "2", "3"]  # DEFAULT_HORSES のまま（DIVERGENT_HORSES の並びに変わっていない）
    assert race["horses"][0]["win_probability"] == 31.0  # 5分前の値（オオアナ 5.0%）に置き換わっていない


def test_race_with_only_a_five_minute_prediction_is_not_published(conn: sqlite3.Connection) -> None:
    """10/20/30分前が1つも無く、5分前しか保存されていないレースは、一般公開には出さない（5分前へは絶対に降りない）。"""
    _insert(conn, "5", is_final=1)
    payload = build_public_payload(conn, RACE_DATE)
    assert payload["races"] == []


def test_win_probability_ranking_and_ev_ranking_come_from_the_same_snapshot_but_can_differ(conn: sqlite3.Connection) -> None:
    """期待値ランキングとAI勝率ランキングは同じ10分前snapshotから作るが、順位そのものは独立に入れ替わってよい。"""
    _insert(conn, "10", horses=DIVERGENT_HORSES)
    payload = build_public_payload(conn, RACE_DATE)
    horses = {h["number"]: h for h in payload["races"][0]["horses"]}  # type: ignore[index]
    assert horses["1"]["rank"] == 1 and horses["1"]["win_probability_rank"] == 3   # EV1位（大穴）は勝率では3位
    assert horses["3"]["rank"] == 3 and horses["3"]["win_probability_rank"] == 1   # 勝率1位（本命）はEVでは3位
    assert horses["1"]["expected_value"] == 1.5 and horses["3"]["win_probability"] == 40.0


def test_export_writes_json_and_page_without_touching_the_database(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _insert(conn, "10")
    database = Path(conn.execute("PRAGMA database_list").fetchone()[2])
    before = database.stat().st_mtime_ns, database.stat().st_size
    template = tmp_path / "template.html"
    template.write_text("<title>t</title><script>const DATA = /*__PREDICTIONS__*/null;</script>", encoding="utf-8")
    out = tmp_path / "build"
    result = export_public(database, RACE_DATE, out, template_path=template)
    assert result["races"] == 1 and result["horses"] == 3
    payload = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
    assert payload["races"][0]["place"] == "中山"
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "カクウイチ" in page and "/*__PREDICTIONS__*/null" not in page
    assert database.stat().st_mtime_ns == before[0] and database.stat().st_size == before[1]  # DBは変わらない


def test_refuses_to_publish_internal_information() -> None:
    for payload in (
        {"race_date": "2026-09-21", "races": [], "model_version": "timepoint-v7"},                      # 許可外の項目
        {"race_date": "2026-09-21", "races": [{"place": "中山", "race_number": "11", "post_time": "15:45",
                                               "final_slot": "10分前", "horses": [], "race_id": "x"}]},  # レースに許可外
        {"race_date": "2026-09-21", "races": [], "note": "C:\\\\Users\\\\SAMPLE_USER\\\\keiba.db"},          # パス・DB
        {"race_date": "2026-09-21", "races": [], "note": "api_key=abc"},                                 # 秘密情報
    ):
        with pytest.raises(KeibaAIError):
            assert_public_safe(payload)


def test_template_must_have_a_data_slot() -> None:
    with pytest.raises(KeibaAIError):
        render_page("<title>t</title>", {"race_date": "2026-09-21", "races": []})


def test_shipped_template_is_read_only_and_has_no_admin_links() -> None:
    template = Path("public_site/template.html").read_text(encoding="utf-8")
    for word in ("fetch(", "XMLHttpRequest", "<form", "WebSocket", "console.log", "localhost", "127.0.0.1",
                 "sqlite", ".db", "run-timepoints", "dashboard", "jvlink", "window.claude"):
        assert word not in template, word
    assert "try {" in template and "catch" in template  # エラー時も内部情報を出さない


def test_shipped_template_has_a_client_side_ranking_toggle_that_needs_no_reload_or_network(tmp_path: Path) -> None:
    """期待値順／勝率順の切替は静的HTML内だけで完結する（再読み込み・通信をしない）ことを、実データで確認する。"""
    template = Path("public_site/template.html").read_text(encoding="utf-8")
    assert 'id="btnEv"' in template and 'id="btnProb"' in template
    for forbidden in ("fetch(", "location.reload", "XMLHttpRequest", "window.location ="):
        assert forbidden not in template

    with db.connect(tmp_path / "public.db") as connection:
        _insert(connection, "10", horses=DIVERGENT_HORSES)
        database = Path(connection.execute("PRAGMA database_list").fetchone()[2])
        result = export_public(database, RACE_DATE, tmp_path / "build")
    page = (tmp_path / "build" / "index.html").read_text(encoding="utf-8")
    assert '"win_probability_rank": 1' in page or '"win_probability_rank":1' in page
    assert result["races"] == 1
