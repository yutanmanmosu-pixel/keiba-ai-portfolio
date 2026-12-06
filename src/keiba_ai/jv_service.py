"""JV-Link 取得の手順（取得要求 → 解析 → 保存 → 取得履歴）。表示はCLI側で行う。"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from keiba_ai import db, jv_store
from keiba_ai.history_store import save_win5
from keiba_ai.jvdata import (
    HorseWeightRecord,
    OddsWinPlaceBracket,
    RaceDetail,
    RunnerDetail,
    Win5Record,
    parse_o1,
    parse_ra,
    parse_se,
    parse_wf,
    parse_wh,
    record_type_of,
)
from keiba_ai.jvlink_client import JvLinkSession
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_specs import JVOPEN_OPTION_THIS_WEEK, get_spec


@dataclass
class FetchOutcome:
    dataspec: str
    key: str
    status: str  # ok / no_data
    fetched_at: str
    fetch_id: int
    record_count: int = 0
    saved_count: int = 0

    @property
    def source(self) -> str:
        return f"jvlink:{self.dataspec}"


def _read_realtime(session: JvLinkSession, conn: sqlite3.Connection, dataspec: str, key: str) -> tuple[FetchOutcome, list[bytes]]:
    spec = get_spec(dataspec)
    fetch_id = jv_store.start_fetch(conn, "JVRTOpen", dataspec, key)
    fetched_at = db.now_iso()
    try:
        opened = session.rt_open(dataspec, key)
        records = list(session.records(spec.record_types)) if opened else []
    except JvLinkError as exc:
        jv_store.finish_fetch(conn, fetch_id, status="error", return_code=exc.code, message=exc.message)
        raise
    finally:
        session.close()
    if not opened:
        jv_store.finish_fetch(conn, fetch_id, status="no_data", return_code=-1, message="該当データ無し")
        return FetchOutcome(dataspec, key, "no_data", fetched_at, fetch_id), []
    return FetchOutcome(dataspec, key, "ok", fetched_at, fetch_id, record_count=len(records)), records


def _finish(conn: sqlite3.Connection, outcome: FetchOutcome) -> None:
    if outcome.status == "ok":
        jv_store.finish_fetch(
            conn, outcome.fetch_id, status="ok", return_code=0,
            record_count=outcome.record_count, saved_count=outcome.saved_count,
        )


def _fail_parse(conn: sqlite3.Connection, outcome: FetchOutcome, exc: Exception) -> None:
    jv_store.finish_fetch(
        conn, outcome.fetch_id, status="error", return_code=0, record_count=outcome.record_count, message=str(exc)
    )


# ---- 出馬表（0B15） ------------------------------------------------------------------------------------


@dataclass
class RaceCardResult:
    outcome: FetchOutcome
    races: list[RaceDetail] = field(default_factory=list)
    runners: list[RunnerDetail] = field(default_factory=list)
    other_record_count: int = 0  # HR（払戻）など今回保存しないレコード


def fetch_race_card(session: JvLinkSession, conn: sqlite3.Connection, key: str) -> RaceCardResult:
    """0B15 速報レース情報（出走馬名表～）。key はレース毎 YYYYMMDDJJRR か開催日単位 YYYYMMDD。"""
    outcome, records = _read_realtime(session, conn, "0B15", key)
    result = RaceCardResult(outcome)
    if outcome.status != "ok":
        return result
    try:
        for data in records:
            kind = record_type_of(data)
            if kind == "RA":
                result.races.append(parse_ra(data))
            elif kind == "SE":
                result.runners.append(parse_se(data))
            else:
                result.other_record_count += 1
        common = {"fetched_at": outcome.fetched_at, "source": outcome.source, "fetch_id": outcome.fetch_id}
        outcome.saved_count = jv_store.save_race_details(conn, result.races, **common) + jv_store.save_runner_details(
            conn, result.runners, **common
        )
    except Exception as exc:
        _fail_parse(conn, outcome, exc)
        raise
    _finish(conn, outcome)
    return result


# ---- 馬体重（0B11） ------------------------------------------------------------------------------------


@dataclass
class HorseWeightResult:
    outcome: FetchOutcome
    records: list[HorseWeightRecord] = field(default_factory=list)


def fetch_horse_weights(session: JvLinkSession, conn: sqlite3.Connection, key: str) -> HorseWeightResult:
    outcome, records = _read_realtime(session, conn, "0B11", key)
    result = HorseWeightResult(outcome)
    if outcome.status != "ok":
        return result
    try:
        result.records = [parse_wh(data) for data in records]
        outcome.saved_count = jv_store.save_horse_weights(
            conn, result.records, fetched_at=outcome.fetched_at, source=outcome.source, fetch_id=outcome.fetch_id
        )
    except Exception as exc:
        _fail_parse(conn, outcome, exc)
        raise
    _finish(conn, outcome)
    return result


# ---- WIN5・重勝式（0B51） --------------------------------------------------------------------------------


@dataclass
class Win5Result:
    outcome: FetchOutcome
    records: list[Win5Record] = field(default_factory=list)

    @property
    def latest(self) -> Win5Record | None:
        """同じ開催日の中で最も新しい発表（データ作成年月日が同じなら後から来たもの）。"""
        if not self.records:
            return None
        return max(enumerate(self.records), key=lambda item: (item[1].created_date, item[0]))[1]


def fetch_win5(session: JvLinkSession, conn: sqlite3.Connection, key: str) -> Win5Result:
    """0B51 速報重勝式(WIN5)。key は開催日単位 YYYYMMDD（WF のキー項目は開催年月日だけ）。

    対象5レースは最も早いデータ区分1（重勝式詳細発表時）から設定されるので、当日を待たずに取得できる。
    """
    outcome, records = _read_realtime(session, conn, "0B51", key)
    result = Win5Result(outcome)
    if outcome.status != "ok":
        return result
    try:
        result.records = [parse_wf(data) for data in records]
        common = {"fetched_at": outcome.fetched_at, "source": outcome.source, "fetch_id": outcome.fetch_id}
        with conn:
            for record in result.records:
                outcome.saved_count += save_win5(conn, record, common)
    except Exception as exc:
        _fail_parse(conn, outcome, exc)
        raise
    _finish(conn, outcome)
    return result


# ---- 単勝オッズ（0B31 / 0B41） ----------------------------------------------------------------------------


@dataclass
class WinOddsResult:
    outcome: FetchOutcome
    records: list[OddsWinPlaceBracket] = field(default_factory=list)
    new_snapshots: int = 0

    @property
    def latest(self) -> OddsWinPlaceBracket | None:
        if not self.records:
            return None
        return max(self.records, key=lambda r: (r.announced_at or "", r.header.created_date))


def fetch_win_odds(
    session: JvLinkSession, conn: sqlite3.Connection, race_key: str, dataspec: str = "0B31"
) -> WinOddsResult:
    """0B31（速報）または 0B41（時系列）の O1 から単勝オッズを保存する。同じ内容は保存しない。"""
    if get_spec(dataspec).bet_type != "win":
        raise ValueError(f"{dataspec} は単勝オッズのデータ種別ではありません")
    outcome, records = _read_realtime(session, conn, dataspec, race_key)
    result = WinOddsResult(outcome)
    if outcome.status != "ok":
        return result
    try:
        result.records = [parse_o1(data) for data in records]
        for record in result.records:
            saved = jv_store.save_win_odds(
                conn, record, fetched_at=outcome.fetched_at, source=outcome.source, fetch_id=outcome.fetch_id
            )
            outcome.saved_count += saved.rows_saved
            result.new_snapshots += int(saved.is_new)
    except Exception as exc:
        _fail_parse(conn, outcome, exc)
        raise
    _finish(conn, outcome)
    return result


TIMEPOINT_MINUTES: tuple[int, ...] = (30, 20, 10)
PRE_RACE_ODDS_KUBUN = frozenset({"1", "2", "3"})  # O1: 1中間 2前日売最終 3最終（発走前）


def select_timepoint_records(records: list[OddsWinPlaceBracket], post: datetime,
                             minutes: tuple[int, ...] = TIMEPOINT_MINUTES) -> list[OddsWinPlaceBracket]:
    """時系列オッズから「発走 − N分 以前に発表された、発走前の最新の1回分」だけを選ぶ（N = 30/20/10。重複は1回）。"""
    usable = [(datetime.fromisoformat(r.announced_at), r) for r in records
              if r.announced_at and r.header.data_kubun in PRE_RACE_ODDS_KUBUN]
    chosen: dict[str, OddsWinPlaceBracket] = {}
    for minute in minutes:
        limit = post - timedelta(minutes=minute)
        candidates = [(moment, r) for moment, r in usable if moment <= limit]
        if candidates:
            moment, record = max(candidates, key=lambda item: (item[0], item[1].header.created_date))
            chosen[f"{moment.isoformat()}|{record.header.created_date}"] = record
    return list(chosen.values())


def fetch_timepoint_odds(
    session: JvLinkSession, conn: sqlite3.Connection, race_key: str, post: datetime,
    minutes: tuple[int, ...] = TIMEPOINT_MINUTES,
) -> WinOddsResult:
    """0B41（時系列オッズ）を読み、指定した各時点（既定は30/20/10分前）に利用可能だった最新の発表だけを保存する（学習データ用）。

    1分ごと・5分ごとの全発表は保存しない。確定オッズ（データ区分4・5）と発走後の発表は選ばない。
    minutes に 5 を足すと、5分前時点の発表も保存する（v7 候補の検証用。既定の動作は変わらない）。
    """
    outcome, records = _read_realtime(session, conn, "0B41", race_key)
    result = WinOddsResult(outcome)
    if outcome.status != "ok":
        return result
    try:
        parsed = [parse_o1(data) for data in records]
        result.records = select_timepoint_records(parsed, post, minutes)
        for record in result.records:
            saved = jv_store.save_win_odds(conn, record, fetched_at=outcome.fetched_at, source=outcome.source,
                                           fetch_id=outcome.fetch_id)
            outcome.saved_count += saved.rows_saved
            result.new_snapshots += int(saved.is_new)
    except Exception as exc:
        _fail_parse(conn, outcome, exc)
        raise
    _finish(conn, outcome)
    return result


# ---- 今週の出馬表（蓄積系 JVOpen RACE, option=2） --------------------------------------------------------


@dataclass
class ThisWeekResult:
    status: str  # ok / no_data
    fetch_id: int
    read_count: int = 0
    races: list[RaceDetail] = field(default_factory=list)
    runners: list[RunnerDetail] = field(default_factory=list)
    saved_count: int = 0


def fetch_this_week(session: JvLinkSession, conn: sqlite3.Connection, from_date: date) -> ThisWeekResult:
    fromtime = f"{from_date:%Y%m%d}000000"
    fetch_id = jv_store.start_fetch(conn, "JVOpen", "RACE", fromtime)
    fetched_at = db.now_iso()
    try:
        opened = session.open_stored("RACE", fromtime, JVOPEN_OPTION_THIS_WEEK)
        records = list(session.records(("RA", "SE"))) if opened else []
    except JvLinkError as exc:
        jv_store.finish_fetch(conn, fetch_id, status="error", return_code=exc.code, message=exc.message)
        raise
    finally:
        session.close()
    if opened is None:
        jv_store.finish_fetch(conn, fetch_id, status="no_data", return_code=-1, message="該当データ無し")
        return ThisWeekResult("no_data", fetch_id)
    result = ThisWeekResult("ok", fetch_id, read_count=opened.read_count)
    try:
        for data in records:
            if record_type_of(data) == "RA":
                result.races.append(parse_ra(data))
            else:
                result.runners.append(parse_se(data))
        common = {"fetched_at": fetched_at, "source": "jvlink:RACE", "fetch_id": fetch_id}
        result.saved_count = jv_store.save_race_details(conn, result.races, **common) + jv_store.save_runner_details(
            conn, result.runners, **common
        )
    except Exception as exc:
        jv_store.finish_fetch(conn, fetch_id, status="error", return_code=0, record_count=len(records), message=str(exc))
        raise
    jv_store.finish_fetch(
        conn, fetch_id, status="ok", return_code=0, record_count=len(records), saved_count=result.saved_count
    )
    return result
