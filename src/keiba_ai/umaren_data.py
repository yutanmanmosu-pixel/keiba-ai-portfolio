"""馬連（O2 / HR）のデータ取り込み。研究用で、本番DB（keiba.db）には書かない。

- 0B42（馬連の時系列オッズ, O2）を、単勝の 0B41 と同じ規則で「発走 − N分 以前に発表された最新の1回分」だけ保存する。
  N = 30/20/10/5。確定（データ区分4）は評価時の払戻の根拠としてだけ保存し、予測の入力には使わない。
- 保存先は別ファイルの SQLite（data/umaren/umaren_research.db）。本番の run-timepoints と書き込みを競合させず、
  スキーマも変えない。読み取りだけ本番DBを使う（レース一覧・発走時刻）。
- 馬連の組番は「小さい馬番 + 大きい馬番」（4桁）。順不同なので (A,B) と (B,A) は同じ組。
"""
from __future__ import annotations

from keiba_ai.portfolio_redaction import RedactedInPortfolio  # noqa: F401

import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from keiba_ai.jvdata import _field, _header, _int_or_none, check_record, official_timestamp

RESEARCH_DB_PATH = Path("data") / "umaren" / "umaren_research.db"
SLOTS: tuple[int, ...] = (30, 20, 10, 5)
PRE_RACE_KUBUN = frozenset({"1", "2", "3"})  # O2: 1中間 2前日売最終 3最終（発走前）  4確定
FINAL_KUBUN = "4"
PAIR_COUNT_MAX = 153  # 18頭立ての組合せ数（O2 の繰返し回数）
ODDS_SPECIAL = {"999999": "over_limit", "000000": "no_votes", "------": "cancelled_before_sale", "******": "cancelled_after_sale"}


@dataclass(frozen=True)
class QuinellaOdds:
    a: int
    b: int
    odds: float | None  # 倍。特殊値（無投票・取消・999.9倍以上）は None
    status: str
    popularity: int | None


@dataclass(frozen=True)
class OddsQuinella:
    race_id: str
    data_kubun: str
    created_date: str
    announced_at: str | None
    announced_raw: str
    sale_flag: str
    pairs: tuple[QuinellaOdds, ...]


def parse_o2(data: bytes) -> OddsQuinella:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("umaren_data.parse_o2")


def parse_hr_quinella(data: bytes) -> list[tuple[str, int | None, int | None]]:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("umaren_data.parse_hr_quinella")


def select_slot_records(records: list[OddsQuinella], post: datetime,
                        minutes: tuple[int, ...] = SLOTS) -> dict[int, OddsQuinella]:
    """各時点 N について「発走 − N分 以前に発表された、発走前（区分1〜3）の最新の1回分」を選ぶ。未来の発表は選ばない。"""
    usable = [(datetime.fromisoformat(r.announced_at), r) for r in records
              if r.announced_at and r.data_kubun in PRE_RACE_KUBUN and r.pairs]
    chosen: dict[int, OddsQuinella] = {}
    for minute in minutes:
        limit = post - timedelta(minutes=minute)
        candidates = [(m, r) for m, r in usable if m <= limit]
        if candidates:
            chosen[minute] = max(candidates, key=lambda item: (item[0], item[1].created_date))[1]
    return chosen


def select_final_record(records: list[OddsQuinella]) -> OddsQuinella | None:
    """確定（区分4）。払戻の評価にだけ使う。"""
    finals = [r for r in records if r.data_kubun == FINAL_KUBUN and r.pairs]
    return max(finals, key=lambda r: r.created_date) if finals else None


SCHEMA = """
CREATE TABLE IF NOT EXISTS quinella_snapshots (
    race_id      TEXT NOT NULL,
    slot         TEXT NOT NULL,          -- 30 / 20 / 10 / 5 / final（確定。評価専用）
    announced_at TEXT,
    data_kubun   TEXT NOT NULL,
    pair_count   INTEGER NOT NULL,
    payload      TEXT NOT NULL,          -- JSON: [[a, b, odds|null, popularity|null], ...]
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (race_id, slot)
);
CREATE TABLE IF NOT EXISTS quinella_progress (
    race_id    TEXT PRIMARY KEY,
    status     TEXT NOT NULL,            -- ok / no_data
    slots      TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quinella_payouts (
    race_id    TEXT NOT NULL,
    kumi       TEXT NOT NULL,
    payout_yen INTEGER,
    popularity INTEGER,
    source     TEXT NOT NULL,            -- hr / final_odds
    PRIMARY KEY (race_id, kumi)
);
"""


def connect_research(path: str | Path = RESEARCH_DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.executescript(SCHEMA)
    return conn


def save_race(conn: sqlite3.Connection, race_id: str, chosen: dict[int, OddsQuinella], final: OddsQuinella | None,
              fetched_at: str) -> None:
    def payload(record: OddsQuinella) -> str:
        return json.dumps([[p.a, p.b, p.odds, p.popularity] for p in record.pairs], separators=(",", ":"))

    for minute, record in chosen.items():
        conn.execute("INSERT OR REPLACE INTO quinella_snapshots VALUES (?,?,?,?,?,?,?)",
                     (race_id, str(minute), record.announced_at, record.data_kubun, len(record.pairs), payload(record), fetched_at))
    if final is not None:
        conn.execute("INSERT OR REPLACE INTO quinella_snapshots VALUES (?,?,?,?,?,?,?)",
                     (race_id, "final", final.announced_at, final.data_kubun, len(final.pairs), payload(final), fetched_at))
    slots = ",".join([str(m) for m in sorted(chosen, reverse=True)] + (["final"] if final else []))
    conn.execute("INSERT OR REPLACE INTO quinella_progress VALUES (?,?,?,?)",
                 (race_id, "ok" if chosen or final else "no_data", slots, fetched_at))


def backfill(prod_db: str | Path, from_date: str, to_date: str, *, research_path: str | Path = RESEARCH_DB_PATH,
             stop_at: datetime | None = None, max_races: int | None = None, pause_seconds: float = 0.05,
             log=print) -> dict:
    """過去のレースの 0B42 を取り込む。取り込み済みは読み飛ばす（再開できる）。本番DBは読み取り専用。"""
    from keiba_ai.history_schema import race_exclusion_reason
    from keiba_ai.jv_commands import open_session
    from keiba_ai.jvlink_errors import JvLinkError
    from keiba_ai.prediction_timing import race_start

    prod = sqlite3.connect(f"file:{Path(prod_db).as_posix()}?mode=ro", uri=True)
    prod.execute("PRAGMA query_only = ON")
    rows = prod.execute(
        """SELECT race_id, race_key, race_date, start_time, place_code, data_kubun, track_code, condition_code_2yo,
                  condition_code_3yo, condition_code_4yo, condition_code_5up, condition_code_youngest
           FROM jv_races WHERE race_date BETWEEN ? AND ? ORDER BY race_id""", (from_date, to_date)).fetchall()
    prod.close()
    research = connect_research(research_path)
    done_ids = {r[0] for r in research.execute("SELECT race_id FROM quinella_progress")}
    targets = []
    for r in rows:
        if r[0] in done_ids:
            continue
        if race_exclusion_reason(place_code=str(r[4]), data_kubun=str(r[5]), track_code=str(r[6] or ""),
                                 condition_codes=tuple(r[7:12])):
            continue
        post = race_start(str(r[2]), r[3])
        if post is not None:
            targets.append((str(r[0]), str(r[1]), post))
    if max_races:
        targets = targets[:max_races]
    log(f"0B42（馬連）を取り込むレース: {len(targets)}件（取り込み済みは読み飛ばし。止めても続きから再開できます）")
    counts = {"ok": 0, "no_data": 0, "comm_error": 0, "stopped_early": False}
    started = time.perf_counter()
    with open_session() as session:
        for index, (race_id, key, post) in enumerate(targets, 1):
            if stop_at is not None and datetime.now().astimezone() >= stop_at:
                counts["stopped_early"] = True
                log(f"  指定の停止時刻になったので止めます（{index - 1}件処理。再実行で続きから）")
                break
            try:
                opened = session.rt_open("0B42", key)
                records = [parse_o2(data) for data in session.records(("O2",))] if opened else []
            except JvLinkError as exc:
                if not exc.is_communication_error:
                    raise
                counts["comm_error"] += 1
                log(f"  {key}: 通信エラー（次回に再取得します）")
                continue
            finally:
                session.close()
            chosen = select_slot_records(records, post)
            final = select_final_record(records)
            save_race(research, race_id, chosen, final, datetime.now().astimezone().isoformat(timespec="seconds"))
            research.commit()
            counts["ok" if chosen or final else "no_data"] += 1
            if index % 200 == 0 or index == len(targets):
                rate = (time.perf_counter() - started) / index
                log(f"  {index}/{len(targets)} 件（該当なし {counts['no_data']}）  残り約{(len(targets) - index) * rate / 60:.0f}分")
            time.sleep(pause_seconds)
    research.close()
    return counts


def main(argv: list[str] | None = None) -> int:
    import argparse

    from keiba_ai import db

    p = argparse.ArgumentParser(description="馬連 0B42 の過去分を研究用DBへ取り込む（本番DBは読み取りだけ）")
    p.add_argument("--from-date", required=True, help="YYYY-MM-DD")
    p.add_argument("--to-date", required=True, help="YYYY-MM-DD")
    p.add_argument("--max-races", type=int)
    p.add_argument("--stop-at", help="この時刻（ISO 8601、日本時間）を過ぎたら止める。翌朝の run-timepoints と競合させないため")
    p.add_argument("--pause-seconds", type=float, default=0.05)
    args = p.parse_args(argv)
    stop_at = datetime.fromisoformat(args.stop_at) if args.stop_at else None
    counts = backfill(db.DEFAULT_DB_PATH, args.from_date, args.to_date, stop_at=stop_at, max_races=args.max_races,
                      pause_seconds=args.pause_seconds)
    print(f"結果: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
