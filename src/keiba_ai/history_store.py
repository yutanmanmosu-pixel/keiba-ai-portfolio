"""過去データ（蓄積系 RACE / BLOD / SLOP / WOOD）の一括保存。

レコードをためすぎず、呼出し側のトランザクション単位で書き込む。

保存先と判明時点（history_schema.TABLE_TIMING も参照）:
- 出走前: jv_races / jv_runners
- 確定結果: jv_race_results（レース単位。馬場状態・ラップ関連）/ jv_runner_results（馬単位）
- 確定市場: jv_final_win_odds
- 精算: jv_payout_races / jv_payouts
- WIN5（重勝式・WF）: jv_win5_events / jv_win5_races（対象5レース。発表時点で分かる）/ jv_win5_payouts（精算）
- 血統（不変・BLOD）: jv_horse_pedigree（SK）/ jv_breeding_horses（HN）/ jv_bloodlines（BT）/ jv_breeders（BR）
- 調教（SLOP / WOOD）: jv_training_hanro（HC）/ jv_training_wood（WC）

更新規則は JRA-VAN Data Lab. 開発ガイド 3.3.5 に従い、データ作成年月日が既存行と同じか新しいときだけ反映する。
データ区分0（該当レコード削除）は、既存行が同じか古ければ削除する。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field

from keiba_ai import jv_store
from keiba_ai.jvdata import (
    PEDIGREE_ANCESTOR_COLUMNS,
    Bloodline,
    Breeder,
    BreedingHorse,
    HanroTraining,
    HorsePedigree,
    PayoutRecord,
    RaceDetail,
    RunnerDetail,
    Win5Record,
    WoodTraining,
    parse_br,
    parse_bt,
    parse_hc,
    parse_hn,
    parse_hr,
    parse_ra,
    parse_se,
    parse_sk,
    parse_wc,
    parse_wf,
    record_type_of,
)

# 確定結果を持つデータ区分（JV-Data仕様書 2.レース詳細 / 3.馬毎レース情報 の設定表）
# 3〜6: 速報成績、7: 成績(月曜)、9: レース中止、A: 地方競馬、B: 海外国際レース
RESULT_DATA_KUBUN = frozenset({"3", "4", "5", "6", "7", "9", "A", "B"})
# 単勝オッズ・人気を持つデータ区分（SE 項番52・53 の設定表で 3〜7 のみ）
FINAL_ODDS_DATA_KUBUN = frozenset({"3", "4", "5", "6", "7"})


def race_result_row(race: RaceDetail, common: dict[str, object]) -> dict[str, object]:
    h = race.header
    return {
        "race_id": h.race_id,
        "starters_count": race.starters_count,
        "finishers_count": race.finishers_count,
        "weather_code": race.weather_code,
        "turf_condition_code": race.turf_condition_code,
        "dirt_condition_code": race.dirt_condition_code,
        # ラップ関連（RA 項番52〜57）。レース単位の結果なので同じ RA から同じ表へ入れる（理由は db.py の ADDED_COLUMNS）
        "lap_times_raw": race.lap_times_text,
        "lap_count": len(race.lap_times),
        "first_3f_raw": race.first_3f_raw,
        "first_3f_seconds": race.first_3f_seconds,
        "first_4f_raw": race.first_4f_raw,
        "first_4f_seconds": race.first_4f_seconds,
        "last_3f_raw": race.last_3f_raw,
        "last_3f_seconds": race.last_3f_seconds,
        "last_4f_raw": race.last_4f_raw,
        "last_4f_seconds": race.last_4f_seconds,
        "jump_mile_time_raw": race.jump_mile_time_raw,
        "data_kubun": h.data_kubun,
        "record_created_date": h.created_date,
        **common,
    }


def _positive_int(raw: str) -> int | None:
    value = raw.strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def runner_result_row(r: RunnerDetail, common: dict[str, object]) -> dict[str, object]:
    h = r.header
    corners = r.corner_positions_raw or ("", "", "", "")
    return {
        "race_id": h.race_id,
        "horse_id": r.horse_id,
        "horse_number": r.horse_number,
        "abnormal_code": r.abnormal_code,
        "arrival_position_raw": r.arrival_position_raw,
        "finish_position_raw": r.finish_position_raw,
        "finish_position": _positive_int(r.finish_position_raw),
        "dead_heat_kubun": r.dead_heat_kubun,
        "dead_heat_count": r.dead_heat_count,
        "run_time_raw": r.run_time_raw,
        "margin_code": r.margin_code,
        "corner_1_raw": corners[0],
        "corner_2_raw": corners[1],
        "corner_3_raw": corners[2],
        "corner_4_raw": corners[3],
        "last_4f_raw": r.last_4f_raw,
        "last_3f_raw": r.last_3f_raw,
        "time_diff_raw": r.time_diff_raw,
        "prize_main_raw": r.prize_main_raw,
        "running_style": r.running_style,
        "data_kubun": h.data_kubun,
        "record_created_date": h.created_date,
        **common,
    }


def final_win_odds_row(r: RunnerDetail, common: dict[str, object]) -> dict[str, object]:
    h = r.header
    odds_int = _positive_int(r.win_odds_raw)
    return {
        "race_id": h.race_id,
        "horse_id": r.horse_id,
        "horse_number": r.horse_number,
        "win_odds_raw": r.win_odds_raw,
        "win_odds": odds_int / 10 if odds_int is not None else None,  # 999.9倍で設定（仕様書 SE 項番52）
        "popularity_raw": r.popularity_raw,
        "popularity": _positive_int(r.popularity_raw),
        "data_kubun": h.data_kubun,
        "record_created_date": h.created_date,
        **common,
    }


def save_payout(conn: sqlite3.Connection, record: PayoutRecord, common: dict[str, object]) -> int:
    """HR 1件を反映する。既存より古いデータ作成年月日なら何もしない。変更行数を返す。"""
    h = record.header
    before = conn.total_changes
    existing = conn.execute(
        "SELECT record_created_date FROM jv_payout_races WHERE race_id = ?", (h.race_id,)
    ).fetchone()
    if existing is not None and existing[0] > h.created_date:
        return 0
    if h.data_kubun == "0":
        conn.execute("DELETE FROM jv_payouts WHERE race_id = ?", (h.race_id,))
        conn.execute("DELETE FROM jv_payout_races WHERE race_id = ?", (h.race_id,))
        return conn.total_changes - before
    race_values = (
        h.race_id, record.registered_count, record.starters_count,
        json.dumps(record.not_established_flags), json.dumps(record.special_payment_flags),
        json.dumps(record.refund_flags), record.refund_horse_flags_raw, record.refund_frame_flags_raw,
        record.refund_same_frame_flags_raw, h.data_kubun,
    )
    win_values = sorted((h.race_id, p.horse_number, p.payout_raw, p.payout_yen, p.popularity) for p in record.win_payouts)
    unchanged = False
    if existing is not None:
        stored = conn.execute(
            "SELECT race_id, registered_count, starters_count, not_established_flags_json, special_payment_flags_json,"
            " refund_flags_json, refund_horse_flags_raw, refund_frame_flags_raw, refund_same_frame_flags_raw, data_kubun"
            " FROM jv_payout_races WHERE race_id = ?", (h.race_id,),
        ).fetchone()
        stored_wins = sorted(tuple(row) for row in conn.execute(
            "SELECT race_id, selection, payout_raw, payout_yen, popularity FROM jv_payouts"
            " WHERE race_id = ? AND bet_type = 'win'", (h.race_id,),
        ).fetchall())
        unchanged = tuple(stored) == race_values and stored_wins == win_values
    if unchanged:  # 内容が同じ再取得: 取得の記録は残す。作成日が新しければ日付だけ進める
        if h.created_date > existing[0]:
            conn.execute("UPDATE jv_payout_races SET record_created_date = ? WHERE race_id = ?", (h.created_date, h.race_id))
        changed = conn.total_changes - before
    else:
        changed = _replace_payout(conn, record, common, race_values)
    route = {"race_id": h.race_id, "source": common["source"], "record_created_date": h.created_date,
             "data_kubun": h.data_kubun, "fetched_at": common["fetched_at"], "fetch_id": common["fetch_id"]}
    jv_store.record_sources(conn, "jv_payout_races", [route], ("race_id",))
    return changed


def _replace_payout(
    conn: sqlite3.Connection, record: PayoutRecord, common: dict[str, object], race_values: tuple[object, ...]
) -> int:
    h = record.header
    before = conn.total_changes
    conn.execute(
        "INSERT OR REPLACE INTO jv_payout_races (race_id, registered_count, starters_count,"
        " not_established_flags_json, special_payment_flags_json, refund_flags_json, refund_horse_flags_raw,"
        " refund_frame_flags_raw, refund_same_frame_flags_raw, data_kubun, record_created_date, fetched_at, source,"
        " fetch_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (*race_values, h.created_date, common["fetched_at"], common["source"], common["fetch_id"]),
    )
    conn.execute("DELETE FROM jv_payouts WHERE race_id = ? AND bet_type = 'win'", (h.race_id,))
    conn.executemany(
        "INSERT OR REPLACE INTO jv_payouts (race_id, bet_type, selection, payout_raw, payout_yen, popularity)"
        " VALUES (?, 'win', ?, ?, ?, ?)",
        [(h.race_id, p.horse_number, p.payout_raw, p.payout_yen, p.popularity) for p in record.win_payouts],
    )
    return conn.total_changes - before


# ---- 30.重勝式(WIN5)（WF） -------------------------------------------------------------------------------

# WF のデータ区分1（重勝式詳細発表時）。対象5レースとキャリーオーバー初期額だけが設定され、払戻はまだ無い
WIN5_DETAIL_KUBUN = "1"


def win5_event_row(record: Win5Record, common: dict[str, object]) -> dict[str, object]:
    """jv_win5_events の1行。キーは開催年月日8桁（WF のキー項目は開催年・開催月日だけ）。"""
    return {
        "win5_id": record.win5_id,
        "race_date": record.race_date_iso,
        "sold_votes_raw": record.sold_votes_raw,
        "valid_votes_json": json.dumps(list(record.valid_votes_raw)),
        "refund_flag": record.refund_flag,
        "not_established_flag": record.not_established_flag,
        "no_hit_flag": record.no_hit_flag,
        "carryover_initial_yen": record.carryover_initial_yen,
        "carryover_balance_yen": record.carryover_balance_yen,
        "data_kubun": record.data_kubun,
        "record_created_date": record.created_date,
        **common,
    }


def _win5_race_values(record: Win5Record) -> list[tuple[object, ...]]:
    return sorted(
        (record.win5_id, t.leg, t.race_id, t.place_code, t.kai, t.nichi, t.race_number) for t in record.targets
    )


def _win5_payout_values(record: Win5Record) -> list[tuple[object, ...]]:
    return sorted((record.win5_id, p.combination, p.payout_yen, p.hit_votes) for p in record.payouts)


def save_win5(conn: sqlite3.Connection, record: Win5Record, common: dict[str, object]) -> int:
    """WF 1件を反映する。既存より古いデータ作成年月日なら何もしない。変更行数を返す。

    データ区分1（重勝式詳細発表時）では払戻がまだ無く、対象5レースとキャリーオーバー初期額だけが入る。
    後から来る区分3・7（払戻発表・成績）が、同じ開催年月日の行を更新する（開発ガイド 3.3.5 と同じ規則）。
    """
    win5_id = record.win5_id
    before = conn.total_changes
    existing = conn.execute(
        "SELECT record_created_date FROM jv_win5_events WHERE win5_id = ?", (win5_id,)
    ).fetchone()
    if existing is not None and existing[0] > record.created_date:
        return 0
    if record.data_kubun == "0":  # 該当レコード削除
        for table in ("jv_win5_payouts", "jv_win5_races"):
            conn.execute(f"DELETE FROM {table} WHERE win5_id = ?", (win5_id,))
        conn.execute("DELETE FROM jv_win5_events WHERE win5_id = ?", (win5_id,))
        return conn.total_changes - before
    changed = jv_store.upsert_newer_many(conn, "jv_win5_events", [win5_event_row(record, common)], ("win5_id",))
    changed += _replace_win5_children(conn, record)
    return changed


def _replace_win5_children(conn: sqlite3.Connection, record: Win5Record) -> int:
    """対象5レースと払戻を入れ直す（内容が同じなら何も書かない＝取得の記録だけが残る）。"""
    win5_id = record.win5_id
    before = conn.total_changes
    race_values = _win5_race_values(record)
    stored_races = sorted(tuple(row) for row in conn.execute(
        "SELECT win5_id, leg, race_id, place_code, kai, nichi, race_number FROM jv_win5_races WHERE win5_id = ?",
        (win5_id,),
    ).fetchall())
    if stored_races != race_values:
        conn.execute("DELETE FROM jv_win5_races WHERE win5_id = ?", (win5_id,))
        conn.executemany(
            "INSERT OR REPLACE INTO jv_win5_races (win5_id, leg, race_id, place_code, kai, nichi, race_number)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            race_values,
        )
    if record.data_kubun == WIN5_DETAIL_KUBUN:
        # 区分1（重勝式詳細発表時）は払戻が初期値のまま（仕様書 30. の設定表で「−」）。既存の払戻は消さない
        return conn.total_changes - before
    payout_values = _win5_payout_values(record)
    stored_payouts = sorted(tuple(row) for row in conn.execute(
        "SELECT win5_id, combination, payout_yen, hit_votes FROM jv_win5_payouts WHERE win5_id = ?", (win5_id,)
    ).fetchall())
    if stored_payouts != payout_values:
        conn.execute("DELETE FROM jv_win5_payouts WHERE win5_id = ?", (win5_id,))
        conn.executemany(
            "INSERT OR REPLACE INTO jv_win5_payouts (win5_id, combination, payout_yen, hit_votes) VALUES (?, ?, ?, ?)",
            payout_values,
        )
    return conn.total_changes - before


# ---- 血統（BLOD: SK / HN / BT / BR） ---------------------------------------------------------------------


def _save_master_rows(
    conn: sqlite3.Connection,
    table: str,
    keys: tuple[str, ...],
    rows: list[dict[str, object]],
    deletions: list[dict[str, object]],
) -> int:
    """マスタ系1表分の反映（既存の RA/SE と同じ更新規則）。deletions はデータ区分0（該当レコード削除）。"""
    changed = 0
    for deletion in deletions:
        where = {k: deletion[k] for k in keys}
        changed += jv_store.delete_not_newer(conn, table, where, str(deletion["record_created_date"]))
    changed += jv_store.upsert_newer_many(conn, table, rows, keys)
    return changed


def pedigree_row(record: HorsePedigree, common: dict[str, object]) -> dict[str, object]:
    """jv_horse_pedigree の1行（19.産駒マスタ）。3代血統14頭は列に展開する（JOIN・GROUP BY で使うため）。

    実データのレコードは仕様書のレコード長より短く、3代血統が14頭そろわないことがある。
    入っていない世代は None にして、どのレコードでも列の並びが同じになるようにする。
    """
    ancestors: dict[str, object] = dict.fromkeys(PEDIGREE_ANCESTOR_COLUMNS)
    ancestors.update(record.ancestors)
    return {
        "horse_id": record.horse_id,
        "birth_date": record.birth_date,
        "sex_code": record.sex_code,
        "breed_code": record.breed_code,
        "coat_color_code": record.coat_color_code,
        "import_kubun": record.import_kubun,
        "import_year": record.import_year,
        "breeder_code": record.breeder_code,
        "birthplace_name": record.birthplace_name,
        **ancestors,
        "data_kubun": record.header.data_kubun,
        "record_created_date": record.header.created_date,
        **common,
    }


def save_pedigree(conn: sqlite3.Connection, records: list[HorsePedigree], common: dict[str, object]) -> int:
    """SK（産駒マスタ）を jv_horse_pedigree に反映する。変更行数を返す。"""
    rows = [pedigree_row(r, common) for r in records if r.header.data_kubun != "0"]
    deletions = [
        {"horse_id": r.horse_id, "record_created_date": r.header.created_date}
        for r in records if r.header.data_kubun == "0"
    ]
    return _save_master_rows(conn, "jv_horse_pedigree", ("horse_id",), rows, deletions)


def breeding_horse_row(record: BreedingHorse, common: dict[str, object]) -> dict[str, object]:
    """jv_breeding_horses の1行（18.繁殖馬マスタ）。"""
    return {
        "breeding_id": record.breeding_id,
        "horse_id": record.horse_id,
        "name": record.name,
        "name_kana": record.name_kana,
        "name_en": record.name_en,
        "birth_year": record.birth_year,
        "sex_code": record.sex_code,
        "breed_code": record.breed_code,
        "coat_color_code": record.coat_color_code,
        "import_kubun": record.import_kubun,
        "import_year": record.import_year,
        "birthplace_name": record.birthplace_name,
        "sire_breeding_id": record.sire_breeding_id,
        "dam_breeding_id": record.dam_breeding_id,
        "data_kubun": record.header.data_kubun,
        "record_created_date": record.header.created_date,
        **common,
    }


def save_breeding_horse(conn: sqlite3.Connection, records: list[BreedingHorse], common: dict[str, object]) -> int:
    """HN（繁殖馬マスタ）を jv_breeding_horses に反映する。変更行数を返す。"""
    rows = [breeding_horse_row(r, common) for r in records if r.header.data_kubun != "0"]
    deletions = [
        {"breeding_id": r.breeding_id, "record_created_date": r.header.created_date}
        for r in records if r.header.data_kubun == "0"
    ]
    return _save_master_rows(conn, "jv_breeding_horses", ("breeding_id",), rows, deletions)


def bloodline_row(record: Bloodline, common: dict[str, object]) -> dict[str, object]:
    """jv_bloodlines の1行（26.系統情報）。系統説明は保存しない。"""
    return {
        "breeding_id": record.breeding_id,
        "lineage_id": record.lineage_id,
        "lineage_name": record.lineage_name,
        "data_kubun": record.header.data_kubun,
        "record_created_date": record.header.created_date,
        **common,
    }


def save_bloodline(conn: sqlite3.Connection, records: list[Bloodline], common: dict[str, object]) -> int:
    """BT（系統情報）を jv_bloodlines に反映する。変更行数を返す。"""
    rows = [bloodline_row(r, common) for r in records if r.header.data_kubun != "0"]
    deletions = [
        {"breeding_id": r.breeding_id, "record_created_date": r.header.created_date}
        for r in records if r.header.data_kubun == "0"
    ]
    return _save_master_rows(conn, "jv_bloodlines", ("breeding_id",), rows, deletions)


def breeder_row(record: Breeder, common: dict[str, object]) -> dict[str, object]:
    """jv_breeders の1行（16.生産者マスタ）。本年・累計成績情報は保存しない（書き換わる値のため）。"""
    return {
        "breeder_code": record.breeder_code,
        "name": record.name,
        "name_no_corp": record.name_no_corp,
        "name_en": record.name_en,
        "address_pref_name": record.address_pref_name,
        "data_kubun": record.header.data_kubun,
        "record_created_date": record.header.created_date,
        **common,
    }


def save_breeder(conn: sqlite3.Connection, records: list[Breeder], common: dict[str, object]) -> int:
    """BR（生産者マスタ）を jv_breeders に反映する。変更行数を返す。"""
    rows = [breeder_row(r, common) for r in records if r.header.data_kubun != "0"]
    deletions = [
        {"breeder_code": r.breeder_code, "record_created_date": r.header.created_date}
        for r in records if r.header.data_kubun == "0"
    ]
    return _save_master_rows(conn, "jv_breeders", ("breeder_code",), rows, deletions)


# ---- 調教（SLOP: HC 坂路 / WOOD: WC ウッドチップ） --------------------------------------------------------

TRAINING_KEYS: tuple[str, ...] = ("horse_id", "training_date", "training_time")


def training_hanro_row(record: HanroTraining, common: dict[str, object]) -> dict[str, object]:
    """jv_training_hanro の1行（22.坂路調教）。

    short_course は美浦の600m計測期間（2004年11月29日以前）の目印。時計はそのまま残し、
    4ハロンの比較から外せるようにフラグだけを立てる（原値を捨てない既存の流儀に合わせる）。
    """
    return {
        "horse_id": record.horse_id,
        "training_date": record.training_date_iso,
        "training_time": record.training_time,
        "training_center": record.center_code,
        "total_4f_seconds": record.total_4f_seconds,
        "lap_4f_to_3f_seconds": record.lap_4f_to_3f_seconds,
        "total_3f_seconds": record.total_3f_seconds,
        "lap_3f_to_2f_seconds": record.lap_3f_to_2f_seconds,
        "total_2f_seconds": record.total_2f_seconds,
        "lap_2f_to_1f_seconds": record.lap_2f_to_1f_seconds,
        "total_1f_seconds": record.total_1f_seconds,
        "short_course": 1 if record.short_course else 0,
        "data_kubun": record.header.data_kubun,
        "record_created_date": record.header.created_date,
        **common,
    }


def save_training_hanro(conn: sqlite3.Connection, records: list[HanroTraining], common: dict[str, object]) -> int:
    """HC（坂路調教）を jv_training_hanro に反映する。変更行数を返す。"""
    rows = [training_hanro_row(r, common) for r in records if r.header.data_kubun != "0"]
    deletions = [
        {"horse_id": r.horse_id, "training_date": r.training_date_iso, "training_time": r.training_time,
         "record_created_date": r.header.created_date}
        for r in records if r.header.data_kubun == "0"
    ]
    return _save_master_rows(conn, "jv_training_hanro", TRAINING_KEYS, rows, deletions)


def training_wood_row(record: WoodTraining, common: dict[str, object]) -> dict[str, object]:
    """jv_training_wood の1行（32.ウッドチップ調教）。コース・馬場周りは公式コードの意味に直して保存する。"""
    return {
        "horse_id": record.horse_id,
        "training_date": record.training_date_iso,
        "training_time": record.training_time,
        "training_center": record.center_code,
        "course": record.course,
        "direction": record.direction,
        "total_4f_seconds": record.total_4f_seconds,
        "total_3f_seconds": record.total_3f_seconds,
        "total_2f_seconds": record.total_2f_seconds,
        "total_1f_seconds": record.total_1f_seconds,
        "data_kubun": record.header.data_kubun,
        "record_created_date": record.header.created_date,
        **common,
    }


def save_training_wood(conn: sqlite3.Connection, records: list[WoodTraining], common: dict[str, object]) -> int:
    """WC（ウッドチップ調教）を jv_training_wood に反映する。変更行数を返す。"""
    rows = [training_wood_row(r, common) for r in records if r.header.data_kubun != "0"]
    deletions = [
        {"horse_id": r.horse_id, "training_date": r.training_date_iso, "training_time": r.training_time,
         "record_created_date": r.header.created_date}
        for r in records if r.header.data_kubun == "0"
    ]
    return _save_master_rows(conn, "jv_training_wood", TRAINING_KEYS, rows, deletions)


@dataclass
class HistoryBatch:
    """RA / SE / HR / WF / SK / HN / BT / BR / HC / WC を解析してためておき、flush() でまとめて書き込む。

    トランザクションは呼出し側が持つ。
    """

    fetched_at: str
    source: str
    fetch_id: int | None = None
    races: list[RaceDetail] = field(default_factory=list)
    runners: list[RunnerDetail] = field(default_factory=list)
    payouts: list[PayoutRecord] = field(default_factory=list)
    win5: list[Win5Record] = field(default_factory=list)
    pedigrees: list[HorsePedigree] = field(default_factory=list)
    breeding_horses: list[BreedingHorse] = field(default_factory=list)
    bloodlines: list[Bloodline] = field(default_factory=list)
    breeders: list[Breeder] = field(default_factory=list)
    hanro: list[HanroTraining] = field(default_factory=list)
    wood: list[WoodTraining] = field(default_factory=list)

    @property
    def pending(self) -> int:
        return (
            len(self.races) + len(self.runners) + len(self.payouts) + len(self.win5)
            + len(self.pedigrees) + len(self.breeding_horses) + len(self.bloodlines) + len(self.breeders)
            + len(self.hanro) + len(self.wood)
        )

    def add(self, data: bytes) -> bool:
        """対象のレコードなら解析してためる（形式が仕様と違えば JvDataFormatError）。対象外なら False。"""
        kind = record_type_of(data)
        if kind == "RA":
            self.races.append(parse_ra(data))
        elif kind == "SE":
            self.runners.append(parse_se(data))
        elif kind == "HR":
            self.payouts.append(parse_hr(data))
        elif kind == "WF":
            self.win5.append(parse_wf(data))
        elif kind == "SK":
            self.pedigrees.append(parse_sk(data))
        elif kind == "HN":
            self.breeding_horses.append(parse_hn(data))
        elif kind == "BT":
            self.bloodlines.append(parse_bt(data))
        elif kind == "BR":
            self.breeders.append(parse_br(data))
        elif kind == "HC":
            self.hanro.append(parse_hc(data))
        elif kind == "WC":
            self.wood.append(parse_wc(data))
        else:
            return False
        return True

    def flush(self, conn: sqlite3.Connection) -> int:
        common = {"fetched_at": self.fetched_at, "source": self.source, "fetch_id": self.fetch_id}
        changed = 0
        race_cards, race_results = [], []
        for race in self.races:
            h = race.header
            if h.data_kubun == "0":
                for table in ("jv_races", "jv_race_results"):
                    changed += jv_store.delete_not_newer(conn, table, {"race_id": h.race_id}, h.created_date)
                continue
            race_cards.append(jv_store.race_card_row(race, **common))  # type: ignore[arg-type]
            if h.data_kubun in RESULT_DATA_KUBUN:
                race_results.append(race_result_row(race, common))
        runner_cards, runner_results, final_odds = [], [], []
        for r in self.runners:
            h = r.header
            if h.data_kubun == "0":
                key = {"race_id": h.race_id, "horse_id": r.horse_id}
                for table in ("jv_runners", "jv_runner_results", "jv_final_win_odds"):
                    changed += jv_store.delete_not_newer(conn, table, key, h.created_date)
                continue
            runner_cards.append(jv_store.runner_card_row(r, **common))  # type: ignore[arg-type]
            if h.data_kubun in RESULT_DATA_KUBUN:
                runner_results.append(runner_result_row(r, common))
            if h.data_kubun in FINAL_ODDS_DATA_KUBUN:
                final_odds.append(final_win_odds_row(r, common))
        changed += jv_store.upsert_newer_many(conn, "jv_races", race_cards, ("race_id",))
        changed += jv_store.upsert_newer_many(conn, "jv_race_results", race_results, ("race_id",))
        changed += jv_store.upsert_newer_many(conn, "jv_runners", runner_cards, ("race_id", "horse_id"))
        changed += jv_store.upsert_newer_many(conn, "jv_runner_results", runner_results, ("race_id", "horse_id"))
        changed += jv_store.upsert_newer_many(conn, "jv_final_win_odds", final_odds, ("race_id", "horse_id"))
        for payout in self.payouts:
            changed += save_payout(conn, payout, common)
        for record in self.win5:
            changed += save_win5(conn, record, common)
        # 血統（BLOD）と調教（SLOP / WOOD）。レースIDを持たないので表ごとのキーで反映する
        changed += save_pedigree(conn, self.pedigrees, common)
        changed += save_breeding_horse(conn, self.breeding_horses, common)
        changed += save_bloodline(conn, self.bloodlines, common)
        changed += save_breeder(conn, self.breeders, common)
        changed += save_training_hanro(conn, self.hanro, common)
        changed += save_training_wood(conn, self.wood, common)
        self.races.clear()
        self.runners.clear()
        self.payouts.clear()
        self.win5.clear()
        self.pedigrees.clear()
        self.breeding_horses.clear()
        self.bloodlines.clear()
        self.breeders.clear()
        self.hanro.clear()
        self.wood.clear()
        return changed
