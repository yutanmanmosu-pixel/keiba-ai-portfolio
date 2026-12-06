"""JV-Link から取得したデータの SQLite 保存と読出し（表定義は db.py）。

- 出馬表（RA/SE）: データ作成年月日が同じか新しいときだけ上書きする（JV-Data仕様書: 収録順序に仕様は無く、
  キー項目とデータ作成日で反映する）。データ区分0（該当レコード削除）は削除する。
  - 内容（取得の記録以外の列）が同じ再取得では source・fetched_at・fetch_id を上書きしない（別経路で同じ記録を
    受け取っても、内容を最後に変えた経路のまま）。受け取った経路はすべて jv_record_sources に残す。
- オッズ: odds_snapshots へ追記のみ。同じ内容（値・発表時刻・データ区分・発売フラグ）は重複登録しない。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass

import pandas as pd

from keiba_ai import db
from keiba_ai.expected_value import rank_by_expected_value
from keiba_ai.jvdata import (
    HorseWeightRecord,
    OddsWinPlaceBracket,
    RaceDetail,
    RunnerDetail,
    place_name,
)
from keiba_ai.records import OddsSnapshotRecord

# ---- 取得履歴 -------------------------------------------------------------------------------------------


def start_fetch(conn: sqlite3.Connection, api: str, dataspec: str, request_key: str) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO jv_fetch_log (api, dataspec, request_key, started_at, status) VALUES (?, ?, ?, ?, 'running')",
            (api, dataspec, request_key, db.now_iso()),
        )
    return int(cur.lastrowid or 0)


def finish_fetch(
    conn: sqlite3.Connection,
    fetch_id: int,
    *,
    status: str,
    return_code: int | None,
    record_count: int = 0,
    saved_count: int = 0,
    message: str = "",
) -> None:
    with conn:
        conn.execute(
            "UPDATE jv_fetch_log SET finished_at = ?, status = ?, return_code = ?, record_count = ?, saved_count = ?,"
            " message = ? WHERE fetch_id = ?",
            (db.now_iso(), status, return_code, record_count, saved_count, message, fetch_id),
        )


def last_successful_fetch(conn: sqlite3.Connection, dataspec: str, request_key: str) -> str | None:
    row = conn.execute(
        "SELECT MAX(finished_at) FROM jv_fetch_log WHERE dataspec = ? AND request_key = ? AND status = 'ok'",
        (dataspec, request_key),
    ).fetchone()
    return row[0] if row else None


def latest_fetch_attempt(conn: sqlite3.Connection, dataspec: str, request_key: str) -> tuple[str, str] | None:
    """同じデータ種別・キーの最新の取得記録 (status, started_at)。成功・該当なし・エラーを問わない。"""
    row = conn.execute(
        "SELECT status, started_at FROM jv_fetch_log WHERE dataspec = ? AND request_key = ? ORDER BY fetch_id DESC LIMIT 1",
        (dataspec, request_key),
    ).fetchone()
    return (str(row[0]), str(row[1])) if row else None


# ---- 出馬表（RA / SE） ---------------------------------------------------------------------------------


# 取得の記録の列（公式レコードの内容ではない）。データ作成年月日は内容の比較から外し、別に扱う。
FETCH_METADATA_COLUMNS: tuple[str, ...] = ("fetched_at", "source", "fetch_id")


def upsert_newer_many(
    conn: sqlite3.Connection, table: str, rows: list[dict[str, object]], keys: tuple[str, ...]
) -> int:
    """データ作成年月日が既存行と同じか新しい行だけを反映する（開発ガイド 3.3.5）。本体の表の変更行数を返す。

    - 内容（キー・取得の記録・データ作成年月日以外の列）が変わるときだけ、内容と source・fetched_at・fetch_id を更新する。
    - 内容が同じなら取得の記録は上書きしない。データ作成年月日が新しいときだけ、その日付を進める
      （以後、より古い記録で内容を戻されないようにするため）。
    - 受け取った経路は、反映したかどうかにかかわらず jv_record_sources に記録する。
    """
    if not rows:
        return 0
    columns = list(rows[0])
    metadata = [c for c in FETCH_METADATA_COLUMNS if c in columns]
    content = [c for c in columns if c not in keys and c not in metadata and c != "record_created_date"]
    changed = " OR ".join(f"excluded.{c} IS NOT {table}.{c}" for c in content) or "0"
    updates = [f"{c} = excluded.{c}" for c in content]
    updates += [f"{c} = CASE WHEN ({changed}) THEN excluded.{c} ELSE {table}.{c} END" for c in metadata]
    updates.append(f"record_created_date = MAX(excluded.record_created_date, {table}.record_created_date)")
    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)}) "
        f"ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {', '.join(updates)} "
        f"WHERE excluded.record_created_date >= {table}.record_created_date "
        f"AND (({changed}) OR excluded.record_created_date > {table}.record_created_date)"
    )
    before = conn.total_changes
    conn.executemany(sql, [tuple(r[c] for c in columns) for r in rows])
    result = conn.total_changes - before
    if "source" in columns:
        record_sources(conn, table, rows, keys)
    return result


def record_sources(
    conn: sqlite3.Connection, table: str, rows: list[dict[str, object]], keys: tuple[str, ...]
) -> None:
    """公式レコードを受け取った経路を jv_record_sources に残す（同じ経路・同じ作成日なら回数と最終取得時刻を更新）。"""
    conn.executemany(
        "INSERT INTO jv_record_sources (table_name, row_key, source, record_created_date, data_kubun,"
        " first_fetched_at, last_fetched_at, last_fetch_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (table_name, row_key, source, record_created_date) DO UPDATE SET"
        " data_kubun = excluded.data_kubun, last_fetched_at = excluded.last_fetched_at,"
        " last_fetch_id = excluded.last_fetch_id, times_received = jv_record_sources.times_received + 1",
        [
            (
                table, "|".join(str(r[k]) for k in keys), r["source"], r["record_created_date"], r.get("data_kubun"),
                r["fetched_at"], r["fetched_at"], r.get("fetch_id"),
            )
            for r in rows
        ],
    )


def delete_not_newer(conn: sqlite3.Connection, table: str, where: dict[str, object], created: str) -> int:
    """データ区分0（該当レコード削除）: 既存行のデータ作成年月日が同じか古ければ削除する。"""
    clause = " AND ".join(f"{c} = ?" for c in where)
    before = conn.total_changes
    conn.execute(f"DELETE FROM {table} WHERE {clause} AND record_created_date <= ?", (*where.values(), created))
    return conn.total_changes - before


def race_card_row(race: RaceDetail, *, fetched_at: str, source: str, fetch_id: int | None) -> dict[str, object]:
    """jv_races の1行（出走前に分かる項目）。"""
    h = race.header
    codes = race.condition_codes or ("", "", "", "", race.condition_code_youngest)
    return {
        "race_id": h.race_id,
        "race_key": h.race_key,
        "race_date": h.race_date_iso,
        "place_code": h.place_code,
        "place_name": place_name(h.place_code),
        "kai": h.kai,
        "nichi": h.nichi,
        "race_number": h.race_number,
        "race_name": race.race_name,
        "race_name_short10": race.race_name_short10,
        "grade_code": race.grade_code,
        "race_type_code": race.race_type_code,
        "race_symbol_code": race.race_symbol_code,
        "weight_type_code": race.weight_type_code,
        "condition_code_2yo": codes[0],
        "condition_code_3yo": codes[1],
        "condition_code_4yo": codes[2],
        "condition_code_5up": codes[3],
        "condition_code_youngest": race.condition_code_youngest,
        "distance_m": race.distance_m,
        "track_code": race.track_code,
        "surface": race.surface,
        "course_kubun": race.course_kubun,
        "start_time": race.start_time,
        "registered_count": race.registered_count,
        "starters_count": race.starters_count,
        "data_kubun": h.data_kubun,
        "record_created_date": h.created_date,
        "fetched_at": fetched_at,
        "source": source,
        "fetch_id": fetch_id,
    }


def runner_card_row(r: RunnerDetail, *, fetched_at: str, source: str, fetch_id: int | None) -> dict[str, object]:
    """jv_runners の1行（出走前に分かる項目。abnormal_code / finish_position_raw は Phase 2 の表示用に残す列）。"""
    h = r.header
    return {
        "race_id": h.race_id,
        "horse_id": r.horse_id,
        "horse_number": r.horse_number,
        "frame_number": r.frame_number,
        "horse_name": r.horse_name,
        "horse_symbol_code": r.horse_symbol_code,
        "sex_code": r.sex_code,
        "sex": r.sex,
        "breed_code": r.breed_code,
        "coat_color_code": r.coat_color_code,
        "age": r.age,
        "affiliation_code": r.affiliation_code,
        "trainer_code": r.trainer_code,
        "trainer_name": r.trainer_name,
        "carried_weight": r.carried_weight,
        "blinker": r.blinker,
        "jockey_code": r.jockey_code,
        "jockey_code_before": r.jockey_code_before,
        "jockey_name": r.jockey_name,
        "apprentice_code": r.apprentice_code,
        "body_weight_raw": r.body_weight_raw,
        "weight_change_sign": r.weight_change_sign,
        "weight_change_raw": r.weight_change_raw,
        "abnormal_code": r.abnormal_code,
        "finish_position_raw": r.finish_position_raw,
        "data_kubun": h.data_kubun,
        "record_created_date": h.created_date,
        "fetched_at": fetched_at,
        "source": source,
        "fetch_id": fetch_id,
    }


def save_race_details(
    conn: sqlite3.Connection, races: list[RaceDetail], *, fetched_at: str, source: str, fetch_id: int | None
) -> int:
    changed = 0
    with conn:
        for race in races:
            h = race.header
            if h.data_kubun == "0":
                changed += delete_not_newer(conn, "jv_races", {"race_id": h.race_id}, h.created_date)
                continue
            row = race_card_row(race, fetched_at=fetched_at, source=source, fetch_id=fetch_id)
            changed += upsert_newer_many(conn, "jv_races", [row], ("race_id",))
    return changed


def save_runner_details(
    conn: sqlite3.Connection, runners: list[RunnerDetail], *, fetched_at: str, source: str, fetch_id: int | None
) -> int:
    changed = 0
    with conn:
        for r in runners:
            h = r.header
            if h.data_kubun == "0":
                changed += delete_not_newer(
                    conn, "jv_runners", {"race_id": h.race_id, "horse_id": r.horse_id}, h.created_date
                )
                continue
            row = runner_card_row(r, fetched_at=fetched_at, source=source, fetch_id=fetch_id)
            changed += upsert_newer_many(conn, "jv_runners", [row], ("race_id", "horse_id"))
    return changed


def save_horse_weights(
    conn: sqlite3.Connection, records: list[HorseWeightRecord], *, fetched_at: str, source: str, fetch_id: int | None
) -> int:
    before = conn.total_changes
    with conn:
        for record in records:
            for w in record.weights:
                conn.execute(
                    "INSERT OR IGNORE INTO jv_horse_weights (race_id, horse_number, horse_name, weight_raw, weight_kg,"
                    " change_sign, change_raw, change_kg, weight_status, official_timestamp, official_timestamp_raw,"
                    " fetched_at, source, fetch_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.header.race_id, w.horse_number, w.horse_name, w.weight_raw, w.weight_kg,
                        w.change_sign, w.change_raw, w.change_kg, w.status, record.announced_at,
                        record.announced_raw, fetched_at, source, fetch_id,
                    ),
                )
    return conn.total_changes - before


# ---- 単勝オッズ -------------------------------------------------------------------------------------------


def win_odds_content_hash(record: OddsWinPlaceBracket) -> str:
    """レース1回分の単勝オッズの内容を表す値。値・発表時刻・データ区分・発売フラグのどれかが変われば変わる。"""
    content = {
        "race_id": record.header.race_id,
        "data_kubun": record.header.data_kubun,
        "announced": record.announced_raw,
        "win_sale_flag": record.win_sale_flag,
        "odds": [(o.horse_number, o.odds_raw, o.popularity_raw) for o in record.win_odds],
    }
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode("utf-8")).hexdigest()


def win_snapshot_records(record: OddsWinPlaceBracket, fetched_at: str) -> list[OddsSnapshotRecord]:
    content_hash = win_odds_content_hash(record)
    return [
        OddsSnapshotRecord(
            race_id=record.header.race_id,
            bet_type="win",
            horse_number=o.horse_number,
            selection_2="",
            selection_3="",
            odds=o.odds,
            odds_low=None,
            odds_high=None,
            odds_raw=o.odds_raw,
            popularity=o.popularity,
            odds_status=o.status,
            data_kubun=record.header.data_kubun,
            official_timestamp=record.announced_at,
            official_timestamp_raw=record.announced_raw,
            fetched_at=fetched_at,
            content_hash=content_hash,
        )
        for o in record.win_odds
    ]


@dataclass(frozen=True)
class SnapshotSaveResult:
    is_new: bool  # 新しい内容として保存したか（False は既存と同じ内容）
    rows_saved: int


def save_win_odds(
    conn: sqlite3.Connection, record: OddsWinPlaceBracket, *, fetched_at: str, source: str, fetch_id: int | None
) -> SnapshotSaveResult:
    rows = [
        asdict(s) | {"source": source, "fetch_id": fetch_id}
        for s in win_snapshot_records(record, fetched_at)
    ]
    with conn:
        saved = db.insert_odds_snapshots(conn, rows)
    return SnapshotSaveResult(is_new=saved > 0, rows_saved=saved)


# ---- 読出し ---------------------------------------------------------------------------------------------


def find_race(conn: sqlite3.Connection, race_key: str) -> dict[str, object] | None:
    """YYYYMMDDJJRR から保存済みのレース情報を探す。"""
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM jv_races WHERE race_key = ?", (race_key,)).fetchone()
    finally:
        conn.row_factory = None
    return dict(row) if row else None


def races_on_date(conn: sqlite3.Connection, race_date_iso: str) -> list[dict[str, object]]:
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM jv_races WHERE race_date = ? ORDER BY place_code, race_number", (race_date_iso,)
        ).fetchall()
    finally:
        conn.row_factory = None
    return [dict(r) for r in rows]


def runners_for_race(conn: sqlite3.Connection, race_id: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT ru.*, (SELECT w.weight_raw FROM jv_horse_weights w WHERE w.race_id = ru.race_id"
        "   AND w.horse_number = ru.horse_number ORDER BY w.official_timestamp_raw DESC, w.rowid DESC LIMIT 1)"
        "   AS latest_weight_raw,"
        " (SELECT w.change_kg FROM jv_horse_weights w WHERE w.race_id = ru.race_id"
        "   AND w.horse_number = ru.horse_number ORDER BY w.official_timestamp_raw DESC, w.rowid DESC LIMIT 1)"
        "   AS latest_weight_change_kg"
        " FROM jv_runners ru WHERE ru.race_id = ? ORDER BY ru.horse_number, ru.horse_id",
        conn,
        params=(race_id,),
        dtype={"horse_number": "object", "horse_id": "object"},
    )


def latest_win_snapshot(conn: sqlite3.Connection, race_key: str, source: str | None = None) -> pd.DataFrame:
    """指定レースの最新の単勝オッズ（1スナップショット分）。馬名・異常区分を出馬表から結合する。

    最新 = 提供元の発表時刻が新しいもの（発表時刻が無いものは取得時刻の順）。取得時刻で発表時刻を埋めることはしない。
    """
    params: list[object] = [race_key]
    source_clause = ""
    if source:
        source_clause = " AND source = ?"
        params.append(source)
    head = conn.execute(
        "SELECT race_id, content_hash, source FROM odds_snapshots"
        " WHERE bet_type = 'win' AND substr(race_id, 1, 10) || substr(race_id, 15, 2) = ?" + source_clause +
        # 発表時刻が同じなら速報（0B31）を優先する
        " ORDER BY COALESCE(official_timestamp, fetched_at) DESC, source = 'jvlink:0B31' DESC, snapshot_id DESC LIMIT 1",
        params,
    ).fetchone()
    if head is None:
        return pd.DataFrame()
    race_id, content_hash, chosen_source = head
    return pd.read_sql_query(
        "SELECT o.race_id, o.horse_number, ru.horse_name, ru.abnormal_code, o.odds, o.odds_raw, o.popularity,"
        " o.odds_status, o.data_kubun, o.official_timestamp, o.official_timestamp_raw, o.fetched_at, o.source,"
        " o.content_hash"
        " FROM odds_snapshots o"
        " LEFT JOIN jv_runners ru ON ru.race_id = o.race_id AND ru.horse_number = o.horse_number"
        " WHERE o.race_id = ? AND o.bet_type = 'win' AND o.content_hash = ? AND o.source = ?"
        " ORDER BY o.horse_number",
        conn,
        params=(race_id, content_hash, chosen_source),
        dtype={"horse_number": "object", "abnormal_code": "object", "odds_raw": "object"},
    )


def latest_data_kubun(conn: sqlite3.Connection, race_id: str, source: str) -> str | None:
    row = conn.execute(
        "SELECT data_kubun FROM odds_snapshots WHERE race_id = ? AND bet_type = 'win' AND source = ?"
        " ORDER BY COALESCE(official_timestamp, fetched_at) DESC, snapshot_id DESC LIMIT 1",
        (race_id, source),
    ).fetchone()
    return row[0] if row else None


def snapshot_count(conn: sqlite3.Connection, race_id: str, source: str) -> int:
    row = conn.execute(
        "SELECT COUNT(DISTINCT content_hash) FROM odds_snapshots WHERE race_id = ? AND bet_type = 'win' AND source = ?",
        (race_id, source),
    ).fetchone()
    return int(row[0])


# ---- 予測勝率と期待値 ------------------------------------------------------------------------------------


PREDICTION_OPTIONAL_COLUMNS = (
    "raw_win_probability", "horse_id", "ev_threshold", "ev_odds_cap", "input_snapshot_at", "history_through",
    "model_sha256",
)


def save_win_predictions(conn: sqlite3.Connection, rows: list[dict[str, object]]) -> int:
    """rows: race_id, horse_number, win_probability（表示用p）, model_version, predicted_at
    ＋任意で raw_win_probability（生の確率q）, horse_id, ev_threshold, ev_odds_cap, input_snapshot_at, history_through。
    win_probability は補正後の表示用勝率（レース内合計1）。追記のみ（上書きしない）。"""
    if any(not str(row.get("model_version") or "").strip() for row in rows):
        raise ValueError("予測にはモデル版（model_version）が必要です")
    before = conn.total_changes
    with conn:
        conn.executemany(
            "INSERT OR IGNORE INTO win_predictions (race_id, horse_number, win_probability, model_version, predicted_at,"
            " raw_win_probability, horse_id, ev_threshold, ev_odds_cap, input_snapshot_at, history_through, model_sha256)"
            " VALUES (:race_id, :horse_number, :win_probability, :model_version, :predicted_at,"
            " :raw_win_probability, :horse_id, :ev_threshold, :ev_odds_cap, :input_snapshot_at, :history_through,"
            " :model_sha256)",
            [{c: None for c in PREDICTION_OPTIONAL_COLUMNS} | row for row in rows],
        )
    return conn.total_changes - before


def prediction_versions(conn: sqlite3.Connection, race_id: str) -> list[tuple[str, str, int]]:
    """そのレースに予測を保存しているモデル版の一覧 (版, 最新の予測時刻, 行数)。"""
    return [
        (str(v), str(t), int(n))
        for v, t, n in conn.execute(
            "SELECT model_version, MAX(predicted_at), COUNT(*) FROM win_predictions WHERE race_id = ?"
            " GROUP BY model_version ORDER BY model_version",
            (race_id,),
        )
    ]


def expected_value_table(
    conn: sqlite3.Connection, race_key: str, *, model_version: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """指定したモデル版の最新予測勝率 × 最新単勝オッズ。戻り値は (期待値順の表, 使ったオッズ)。

    予測は model_version で絞ってから、その版の中で最新の予測時刻のスナップショットだけを使う。
    別のモデルの予測時刻が新しくても混ぜない・切り替えない。その版の予測が無ければ表は空。
    予測はオッズを使わずに作られたものを前提にし、ここでは結合して掛け算するだけ（仕様 9章）。
    取消・無投票などオッズが数値でない馬は期待値を計算しない。
    """
    if not model_version:
        raise ValueError("model_version を指定してください")
    odds = latest_win_snapshot(conn, race_key)
    if odds.empty:
        return pd.DataFrame(), odds
    race_id = str(odds["race_id"].iloc[0])
    predictions = pd.read_sql_query(
        "SELECT horse_number, win_probability, raw_win_probability, ev_threshold, ev_odds_cap, history_through,"
        " model_version, model_sha256, predicted_at"
        " FROM win_predictions"
        " WHERE race_id = ? AND model_version = ?"
        "   AND predicted_at = (SELECT MAX(predicted_at) FROM win_predictions WHERE race_id = ? AND model_version = ?)",
        conn,
        params=(race_id, model_version, race_id, model_version),
        dtype={"horse_number": "object"},
    )
    if predictions.empty:
        return pd.DataFrame(), odds
    table = predictions.merge(
        odds[["horse_number", "horse_name", "odds", "odds_status", "popularity"]], on="horse_number", how="left"
    )
    table["win_odds"] = table["odds"].where(table["odds_status"] == "ok")
    return rank_by_expected_value(table), odds
