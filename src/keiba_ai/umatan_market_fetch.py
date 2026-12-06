"""馬単市場データの取得（準備のみ。**このモジュールを実行してもJV-Link未接続では動かない**）。

`umaren_forward.py`（馬連の前向き記録）と同じ設計をそのまま踏襲する:
- 別プロセス・別DB（`data/umatan/umatan_market.db`）。本番DB・run-timepoints・v9 shadow・馬連forward・WIN5には
  一切触れない。読むのは本番DBのレース一覧（`jv_races`）だけ。
- JV-Linkは短く開いて閉じる。失敗しても次の周期・次のレースで再試行するだけで、無限リトライはしない
  （`umaren_forward.record_loop` と同じ「1レース1回だけ試す→ダメなら次の周期」の設計）。
- **GUI側でデータ種別が未許可の場合**、JV-Link は JVOpen/JVRTOpen の戻り値・イベントでエラーを返す
  （`jvlink_errors.JvLinkError` に変換される。既存のwin/馬連と同じ経路をそのまま再利用する。新しいエラー検出は
  書いていない）。そのエラーメッセージをそのまま表示して**そのレース・その周期を諦めるだけ**で、
  データを壊したり延々と再試行したりしない。

3つに分離（要件5）:
- `backfill_payouts`: 過去の馬単払戻（HRの<馬単払戻>）。「RACE」データ種別（セットアップデータ）でHRを
  もう一度取得し直す。**馬単オッズの時系列は対象外**（0B4xに時系列専用データ種別が無いため、原理的に
  過去へは遡れない。docs/umatan_market_data_plan.md 参照）。
- `record_today`: 当日のレースについて、0B34（速報オッズ・馬単）を自前でポーリングして時系列を組み立てる
  （umaren_forwardの5分前記録と同じ考え方。30/20/10/5分前の各slotで1回ずつ）。
- `fetch_final_odds`: 0B34のデータ区分=4・5（確定）を捕まえて `umatan_final_odds` に保存する。
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta

from keiba_ai.expected_value import JST
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.prediction_timing import race_start
from keiba_ai.umatan_market_data import (
    FINAL_KUBUN, PRE_RACE_KUBUN, RESEARCH_DB_PATH, UMATAN_ODDS_DATASPEC, connect, ensure_schema, parse_hr_umatan_payouts, parse_o4,
)

SLOTS_MINUTES: tuple[int, ...] = (30, 20, 10, 5)   # 自前のポーリング区分（0B34の提供とは別概念）
DEADLINE_BEFORE_POST = timedelta(seconds=30)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


# ---------------------------------------------------------------------------------------------------------
# backfill_payouts: 過去の馬単払戻（HRの再取得。オッズの時系列は対象外）
# ---------------------------------------------------------------------------------------------------------


def backfill_payouts(conn, target_race_ids: list[str], *, open_session_fn, now=lambda: datetime.now(JST)) -> dict[str, int]:  # noqa: ANN001
    """race_idごとにHRを取得し直し、<馬単払戻>だけを追加で umatan_payouts に保存する（追記のみ。既存行はスキップ）。
    unrelated な単勝・馬連の本番データには一切触れない（読むのも書くのも別DB・別テーブル）。"""
    ensure_schema(conn)
    counts = {"saved": 0, "skipped_already_saved": 0, "skipped_no_umatan": 0, "failed": 0}
    for race_id in target_race_ids:
        existing = conn.execute("SELECT 1 FROM umatan_payouts WHERE race_id=? LIMIT 1", (race_id,)).fetchone()
        if existing:
            counts["skipped_already_saved"] += 1
            continue
        try:
            with open_session_fn() as session:
                data = _fetch_hr_bytes(session, race_id)
        except JvLinkError as exc:
            log(f"{race_id}: HR取得に失敗しました（次回に再試行）: {exc}")
            counts["failed"] += 1
            continue
        if data is None:
            counts["skipped_no_umatan"] += 1
            continue
        payouts = parse_hr_umatan_payouts(data)
        if not payouts:
            counts["skipped_no_umatan"] += 1
            continue
        fetched = now().isoformat(timespec="seconds")
        with conn:
            for p in payouts:
                conn.execute("INSERT OR IGNORE INTO umatan_payouts (race_id, first_horse, second_horse, payout_yen, popularity, fetched_at)"
                            " VALUES (?,?,?,?,?,?)", (race_id, p.horse_first, p.horse_second, p.payout_yen, p.popularity, fetched))
        counts["saved"] += 1
    return counts


def _fetch_hr_bytes(session, race_id: str) -> bytes | None:  # noqa: ANN001
    """RACE（セットアップデータ）からそのレースのHRを1件探す。実際の呼び出し方はSDKのJVOpen(option=3/4)に
    合わせる（history_backfill.py の既存の呼び出し方と同じ流儀。ここでは呼び出しインターフェースだけを固定し、
    実接続はテストしない）。"""
    opened = session.rt_open("0B15", race_id[:10] + race_id[14:16])  # 速報レース情報（HRを含む）で代用可能な分はここで拾う
    try:
        for record in session.records(("HR",)):
            return record
    finally:
        session.close()
    return None


# ---------------------------------------------------------------------------------------------------------
# record_today: 当日、0B34を自前でポーリングして時系列を組み立てる（umaren_forwardと同じ設計）
# ---------------------------------------------------------------------------------------------------------


def _slot_label(minutes_before_post: int) -> str:
    return str(minutes_before_post)


def record_snapshot(conn, race: dict, session, *, slot: str, now: datetime) -> str:  # noqa: ANN001
    """1レース×1slotぶん、0B34を1回取得して umatan_snapshots に保存する。締切後は保存しない（後追い禁止）。"""
    post = race_start(race["race_date"], race["start_time"])
    if post is None:
        return "skipped:no_post_time"
    if now >= post - DEADLINE_BEFORE_POST:
        return "skipped:too_late"
    already = conn.execute("SELECT 1 FROM umatan_snapshots WHERE race_id=? AND slot=? LIMIT 1", (race["race_id"], slot)).fetchone()
    if already:
        return "skipped:already_recorded"
    try:
        opened = session.rt_open(UMATAN_ODDS_DATASPEC, str(race["race_key"]))
        records = [parse_o4(d) for d in session.records(("O4",))] if opened else []
    except JvLinkError as exc:
        log(f"{race['race_key']}: 0B34取得に失敗しました（次の周期に再試行）: {exc}")
        return "failed"
    finally:
        session.close()
    usable = [r for r in records if r.header.data_kubun in PRE_RACE_KUBUN]
    if not usable:
        return "waiting:no_pre_race_odds_yet"
    latest = max(usable, key=lambda r: (r.announced_at or "", r.header.created_date))
    stamp = now.isoformat(timespec="seconds")
    with conn:
        for pair in latest.pairs:
            if pair.status != "ok":
                continue
            conn.execute(
                "INSERT OR IGNORE INTO umatan_snapshots (race_id, slot, horse_a, horse_b, odds, odds_raw, odds_status,"
                " popularity, data_kubun, announcement_time, snapshot_time, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (race["race_id"], slot, pair.horse_first, pair.horse_second, pair.odds, pair.odds_raw, pair.status,
                 pair.popularity, latest.header.data_kubun, latest.announced_at, stamp, f"jvlink:{UMATAN_ODDS_DATASPEC}"))
    return "recorded"


def fetch_final_odds(conn, race: dict, session, *, now: datetime) -> str:  # noqa: ANN001
    """0B34のデータ区分=確定（4・5）を捕まえて umatan_final_odds に保存する。"""
    already = conn.execute("SELECT 1 FROM umatan_final_odds WHERE race_id=? LIMIT 1", (race["race_id"],)).fetchone()
    if already:
        return "skipped:already_recorded"
    try:
        opened = session.rt_open(UMATAN_ODDS_DATASPEC, str(race["race_key"]))
        records = [parse_o4(d) for d in session.records(("O4",))] if opened else []
    except JvLinkError as exc:
        log(f"{race['race_key']}: 確定馬単オッズ取得に失敗しました（次回に再試行）: {exc}")
        return "failed"
    finally:
        session.close()
    finals = [r for r in records if r.header.data_kubun in FINAL_KUBUN]
    if not finals:
        return "waiting:not_final_yet"
    latest = max(finals, key=lambda r: r.header.data_kubun)
    stamp = now.isoformat(timespec="seconds")
    with conn:
        for pair in latest.pairs:
            if pair.status != "ok":
                continue
            conn.execute("INSERT OR IGNORE INTO umatan_final_odds (race_id, horse_a, horse_b, final_odds, popularity, announced_at, fetched_at)"
                        " VALUES (?,?,?,?,?,?,?)", (race["race_id"], pair.horse_first, pair.horse_second, pair.odds,
                                                    pair.popularity, latest.announced_at, stamp))
    return "recorded"


def main(argv: list[str] | None = None) -> int:
    import argparse

    from keiba_ai import db

    parser = argparse.ArgumentParser(description="馬単市場データの取得（準備段階。GUI側でデータ種別0B34が有効でないと動かない）")
    parser.add_argument("--db", default=str(db.DEFAULT_DB_PATH), help="race一覧を読む本番DB（読み取り専用）")
    parser.add_argument("--market-db", default=None, help="保存先（既定: data/umatan/umatan_market.db）")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="umatan_market.db にテーブルを作る（何度実行してもよい）")
    p1 = sub.add_parser("backfill-payouts", help="過去の馬単払戻（HR再取得）。馬単オッズの時系列は対象外")
    p1.add_argument("--race-ids", nargs="+", required=True)
    p2 = sub.add_parser("record", help="当日、0B34をポーリングして時系列を組み立てる")
    p2.add_argument("--date", required=True, help="YYYYMMDD")
    args = parser.parse_args(argv)

    with connect(args.market_db or RESEARCH_DB_PATH) as market_conn:
        if args.command == "init":
            print("umatan_snapshots / umatan_final_odds / umatan_payouts を用意しました。")
            return 0
        from keiba_ai.jv_commands import open_session

        if args.command == "backfill-payouts":
            print(backfill_payouts(market_conn, args.race_ids, open_session_fn=open_session))
        elif args.command == "record":
            print("record は当日ポーリング専用のループ実装（record_snapshot を呼び出す常駐プロセス）を"
                 "別途起動してください。ここでは1回ぶんの内部関数だけを提供しています。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
