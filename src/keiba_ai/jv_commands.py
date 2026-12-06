"""JV-Link 関連のコマンド（表示と、取得処理の呼出し）。"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
import unicodedata
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from keiba_ai import db, jv_store
from keiba_ai.eligibility import REFUND_CODES, code_label
from keiba_ai.errors import KeibaAIError
from keiba_ai.expected_value import EV_REFERENCE_LABEL, ranking_problems
from keiba_ai.jv_service import WinOddsResult, fetch_horse_weights, fetch_race_card, fetch_this_week, fetch_win_odds
from keiba_ai.jvdata import (
    ODDS_DATA_KUBUN_LABELS,
    ODDS_STATUS_LABELS,
    RACE_DATA_KUBUN_LABELS,
    SALE_FLAG_LABELS,
    WF_DATA_KUBUN_LABELS,
)
from keiba_ai.ids import JRA_PLACE_CODES
from keiba_ai.jvlink_client import PROG_ID, JvLinkSession, python_bits
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_specs import RaceKey, parse_date_key, parse_race_key

# 取得間隔の下限（秒）。提供元に負荷をかけないため（仕様 9章の最短案30秒）。
MIN_WATCH_INTERVAL_SECONDS = 30
# 監視中に出馬表（取消・除外の反映）と馬体重を取り直す間隔（分）
DEFAULT_CARD_REFRESH_MINUTES = 10
# 確定・中止になったらそのレースのオッズ取得をやめる（O1 データ区分 4:確定 5:確定(月曜) 9:レース中止）
FINISHED_ODDS_KUBUN = frozenset({"4", "5", "9"})


def open_session(**options: object) -> JvLinkSession:
    """テストで差し替えられるように関数にしている。options は JvLinkSession のキーワード引数。"""
    return JvLinkSession(**options)  # type: ignore[arg-type]


# ---- 表示の補助 -----------------------------------------------------------------------------------------


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int, align: str) -> str:
    space = " " * max(0, width - _display_width(text))
    return space + text if align == "r" else text + space


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], aligns: str) -> str:
    widths = [max([_display_width(h)] + [_display_width(r[i]) for r in rows]) for i, h in enumerate(headers)]
    lines = ["  ".join(_pad(h, widths[i], aligns[i]) for i, h in enumerate(headers))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(_pad(cell, widths[i], aligns[i]) for i, cell in enumerate(row)) for row in rows]
    return "\n".join("    " + line for line in lines)


def _short_time(iso: object) -> str:
    if iso is None or (isinstance(iso, float) and pd.isna(iso)) or str(iso) == "":
        return "（提供元の時刻なし）"
    try:
        return datetime.fromisoformat(str(iso)).strftime("%m/%d %H:%M")
    except ValueError:
        return str(iso)


def _local_time(iso: object) -> str:
    try:
        return datetime.fromisoformat(str(iso)).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return str(iso)


def _num(value: object) -> str:
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)


def _race_label(race: dict[str, object] | None, key: RaceKey) -> str:
    if not race:
        return key.label
    name = str(race.get("race_name") or "")
    start = str(race.get("start_time") or "")
    start_text = f" 発走{start[:2]}:{start[2:]}" if len(start) == 4 and start != "0000" else ""
    course = f" {race.get('surface') or ''}{race.get('distance_m') or ''}m" if race.get("distance_m") else ""
    return " ".join(part for part in (key.label, name, course.strip(), start_text.strip()) if part)


def _print_jv_error(exc: JvLinkError, prefix: str = "") -> None:
    print(f"{prefix}[{exc.category_label}] {exc.message}")
    if exc.hint:
        print(f"{prefix}    対処: {exc.hint}")


# ---- jvlink-check ------------------------------------------------------------------------------------------


def _registry_status() -> list[str]:
    """JVDTLab.JVLink のCOM登録を64bit・32bitそれぞれのレジストリビューで確認する。"""
    if sys.platform != "win32":
        return ["Windows以外のためレジストリを確認できません。"]
    import winreg

    lines = []
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"{PROG_ID}\CLSID") as key:
            clsid = winreg.QueryValue(key, None)
    except OSError:
        return [f"ProgID {PROG_ID} が登録されていません（JV-Linkが未インストールの可能性）。"]
    lines.append(f"ProgID {PROG_ID} → CLSID {clsid}")
    for label, flag in (("64bit", winreg.KEY_WOW64_64KEY), ("32bit", winreg.KEY_WOW64_32KEY)):
        try:
            with winreg.OpenKey(
                winreg.HKEY_CLASSES_ROOT, rf"CLSID\{clsid}\InprocServer32", 0, winreg.KEY_READ | flag
            ) as key:
                path = winreg.QueryValue(key, None)
            lines.append(f"{label}版の登録: あり（{path}）")
        except OSError:
            lines.append(f"{label}版の登録: なし")
    return lines


def cmd_jvlink_check(args: argparse.Namespace) -> int:
    ok = True
    bits = python_bits()
    print("[1] Python")
    print(f"    バージョン: {sys.version.split()[0]}  bit数: {bits}bit")
    print(f"    実行ファイル: {sys.executable}")
    if bits != 64:
        ok = False
        print("    NG: 64bit版Pythonではありません。64bit版JV-Linkを使うには64bit版Pythonが必要です。")

    print("[2] pywin32")
    try:
        import pythoncom  # type: ignore[import-not-found]  # noqa: F401
        import win32com.client  # type: ignore[import-not-found]  # noqa: F401

        try:
            pywin32_version = version("pywin32")
        except PackageNotFoundError:
            pywin32_version = "不明"
        print(f"    OK: pywin32 {pywin32_version}")
    except ImportError:
        ok = False
        print('    NG: pywin32 がありません。 .\\.venv\\Scripts\\python.exe -m pip install -e ".[dev]" を実行してください。')

    print("[3] JV-Link のCOM登録（レジストリ）")
    for line in _registry_status():
        print(f"    {line}")

    print("[4] COMオブジェクト生成・JVInit・バージョン")
    try:
        with open_session() as session:
            print(f"    OK: {PROG_ID} を生成し、JVInit(\"UNKNOWN\") が 0（正常）を返しました。")
            jv_version = session.version
            print(f"    JV-Linkバージョン（m_JVLinkVersion）: {jv_version}")
            if jv_version.isdigit() and int(jv_version) < 500:
                ok = False
                print("    NG: 64bit版はJV-Link Ver.5.0.0以降です。JV-Linkを更新してください。")
            if args.online:
                today = date.today().strftime("%Y%m%d")
                print(f"[5] サーバー接続（JVRTOpen 0B15 key={today}）")
                opened = session.rt_open("0B15", today)
                session.close()
                print("    OK: JVClose まで完了しました。", "データあり（戻り値0）" if opened else "該当データなし（戻り値-1。負のエラーコードは返っていません）")
    except JvLinkError as exc:
        ok = False
        _print_jv_error(exc, "    NG: ")
    print()
    print("結果: " + ("OK（JV-Linkを使えます）" if ok else "NG（上の対処を確認してください）"))
    if not args.online:
        print("サーバーとの通信・利用キーの確認は --online を付けて実行してください（JVInitは通信しません）。")
    return 0 if ok else 1


# ---- fetch-race ------------------------------------------------------------------------------------------


def _runner_rows(runners: pd.DataFrame) -> list[list[str]]:
    rows = []
    for r in runners.itertuples(index=False):
        weight_raw = r.latest_weight_raw if isinstance(r.latest_weight_raw, str) else r.body_weight_raw
        weight = ""
        if isinstance(weight_raw, str) and weight_raw.isdigit() and weight_raw not in ("000", "999"):
            weight = str(int(weight_raw))
            change = r.latest_weight_change_kg
            if change is not None and not pd.isna(change):
                weight += f"({int(change):+d})"
        elif weight_raw == "999":
            weight = "計量不能"
        abnormal = str(r.abnormal_code or "0")
        status = "" if abnormal in ("0", "") else code_label(abnormal)
        rows.append([
            "" if r.horse_number == "00" else str(int(r.horse_number)),
            "" if str(r.frame_number) in ("0", "") else str(r.frame_number),
            str(r.horse_name or ""),
            f"{r.sex or ''}{_num(r.age)}",
            "" if pd.isna(r.carried_weight) else f"{r.carried_weight:.1f}",
            str(r.jockey_name or ""),
            weight,
            status,
        ])
    return rows


def cmd_fetch_race(args: argparse.Namespace) -> int:
    key = parse_race_key(args.race_key)
    with db.connect(args.db) as conn, open_session() as session:
        card = fetch_race_card(session, conn, key.raw)
        if card.outcome.status == "no_data":
            print(f"{key.label}: 該当データなし（JVRTOpen 0B15 の戻り値 -1）。")
            print("    出走馬名表の発表前（通常は木曜）、提供期間（1週間）外、またはその日・場・レースの開催がありません。")
            return 0
        weights = fetch_horse_weights(session, conn, key.raw)
        race = jv_store.find_race(conn, key.raw)
        print(_race_label(race, key))
        if race:
            print(
                f"    データ区分: {RACE_DATA_KUBUN_LABELS.get(str(race['data_kubun']), '未定義')}"
                f"  登録頭数: {_num(race['registered_count'])}  出走頭数: {_num(race['starters_count'])}"
            )
        print(f"    取得時刻: {_local_time(card.outcome.fetched_at)}（このPC）")
        if weights.outcome.status == "no_data":
            print("    馬体重: 未発表（0B11 該当データなし。発走約1時間前に発表）")
        elif weights.records:
            print(f"    馬体重の発表時刻: {_short_time(weights.records[-1].announced_at)}")
        runners = jv_store.runners_for_race(conn, race["race_id"]) if race else pd.DataFrame()
    if runners.empty:
        print("    出走馬のデータがありません。")
        return 0
    print(format_table(
        ["馬番", "枠", "馬名", "性齢", "斤量", "騎手", "馬体重", "状態"], _runner_rows(runners), "rrllrlrl"
    ))
    print(f"保存先: {args.db}（jv_races / jv_runners / jv_horse_weights）")
    return 0


# ---- fetch-odds / fetch-timeseries-odds -------------------------------------------------------------------


def _odds_rows(snapshot: pd.DataFrame) -> list[list[str]]:
    rows = []
    for r in snapshot.itertuples(index=False):
        if r.odds_status == "ok":
            odds_text = f"{r.odds:.1f}"
        else:
            odds_text = ODDS_STATUS_LABELS.get(r.odds_status, r.odds_status)
        status = ""
        abnormal = "" if r.abnormal_code is None or pd.isna(r.abnormal_code) else str(r.abnormal_code)
        if abnormal in REFUND_CODES:
            status = code_label(abnormal)
        elif r.odds_status in ("cancelled_before_sale", "cancelled_after_sale"):
            status = "取消"
        rows.append([
            str(int(r.horse_number)),
            "" if r.horse_name is None or pd.isna(r.horse_name) else str(r.horse_name),
            odds_text,
            "" if r.popularity is None or pd.isna(r.popularity) else str(int(r.popularity)),
            _short_time(r.official_timestamp),
            _local_time(r.fetched_at),
            status,
        ])
    return rows


def _print_odds_snapshot(snapshot: pd.DataFrame) -> None:
    print(format_table(
        ["馬番", "馬名", "単勝", "人気", "発表時刻(提供元)", "初回保存(PC)", "状態"], _odds_rows(snapshot), "rlrrlll"
    ))


def _ensure_race_card(session: JvLinkSession, conn: sqlite3.Connection, key: RaceKey) -> dict[str, object] | None:
    """馬名・発売前判定のため出馬表を使う。未保存なら 0B15 をレース単位で1回だけ取得する。"""
    race = jv_store.find_race(conn, key.raw)
    if race is None:
        fetch_race_card(session, conn, key.raw)
        race = jv_store.find_race(conn, key.raw)
    return race


def _no_odds_message(race: dict[str, object] | None, dataspec: str) -> str:
    if race is None:
        return "該当データなし（出馬表もオッズもありません。開催日・競馬場・レース番号、提供期間を確認してください）"
    kubun = str(race.get("data_kubun"))
    if kubun == "9":
        return "レース中止"
    if kubun in ("1", "2"):
        return "発売前（出馬表は発表済み・オッズ未提供。発売開始後に提供されます）"
    period = "1年間" if dataspec == "0B41" else "1週間"
    return f"オッズの提供なし（レース終了後で提供期間（{period}）外の可能性があります）"


def _print_odds_header(result: WinOddsResult, snapshot: pd.DataFrame) -> None:
    latest = result.latest
    if latest is None:
        return
    print(
        f"    データ区分: {ODDS_DATA_KUBUN_LABELS.get(latest.header.data_kubun, '未定義')}"
        f"  単勝発売: {SALE_FLAG_LABELS.get(latest.win_sale_flag, '未定義')}"
        f"  登録頭数: {_num(latest.registered_count)}  出走頭数: {_num(latest.starters_count)}"
    )
    if latest.header.data_kubun == "9":
        print("    注意: レース中止です。")
    if latest.win_sale_flag in ("0", "1", "3"):
        print(f"    注意: 単勝は{SALE_FLAG_LABELS[latest.win_sale_flag]}です。")
    if not snapshot.empty:
        print(f"    最新オッズの発表時刻（提供元）: {_short_time(snapshot['official_timestamp'].iloc[0])}"
              f"  取得時刻（このPC）: {_local_time(result.outcome.fetched_at)}")


def cmd_fetch_odds(args: argparse.Namespace) -> int:
    key = parse_race_key(args.race_key)
    with db.connect(args.db) as conn, open_session() as session:
        result = fetch_win_odds(session, conn, key.raw, "0B31")
        race = _ensure_race_card(session, conn, key)
        print(_race_label(race, key))
        if result.outcome.status == "no_data":
            print(f"    単勝オッズ: {_no_odds_message(race, '0B31')}（JVRTOpen 0B31 の戻り値 -1）")
            return 0
        snapshot = jv_store.latest_win_snapshot(conn, key.raw, source="jvlink:0B31")
        _print_odds_header(result, snapshot)
        print("    保存: " + ("新しいスナップショットを保存しました" if result.new_snapshots else "前回と同じ内容のため保存しませんでした（重複なし）"))
    _print_odds_snapshot(snapshot)
    return 0


def cmd_fetch_timeseries_odds(args: argparse.Namespace) -> int:
    key = parse_race_key(args.race_key)
    with db.connect(args.db) as conn, open_session() as session:
        result = fetch_win_odds(session, conn, key.raw, "0B41")
        race = _ensure_race_card(session, conn, key)
        print(_race_label(race, key))
        if result.outcome.status == "no_data":
            print(f"    時系列オッズ: {_no_odds_message(race, '0B41')}（JVRTOpen 0B41 の戻り値 -1）")
            return 0
        times = sorted(r.announced_at for r in result.records if r.announced_at)
        print(f"    時系列オッズ（0B41）: {len(result.records)}件"
              + (f"（発表時刻 {_short_time(times[0])} 〜 {_short_time(times[-1])}）" if times else ""))
        print(f"    今回新しく保存: {result.new_snapshots}件（既に保存済みの時点は重複登録しません）"
              f"  保存済み合計: {jv_store.snapshot_count(conn, result.records[0].header.race_id, 'jvlink:0B41') if result.records else 0}件")
        snapshot = jv_store.latest_win_snapshot(conn, key.raw, source="jvlink:0B41")
    if not snapshot.empty:
        print("    最後の時点:")
        _print_odds_snapshot(snapshot)
    return 0


# ---- watch-odds ---------------------------------------------------------------------------------------------


def _interruptible_sleep(seconds: float, sleep: Callable[[float], None]) -> None:
    remaining = seconds
    while remaining > 0:
        step = min(1.0, remaining)
        sleep(step)
        remaining -= step


def cmd_watch_odds(args: argparse.Namespace, sleep: Callable[[float], None] | None = None) -> int:
    sleep = sleep or time.sleep  # 呼出し時に解決する（テストで time.sleep を差し替えられるように）
    day = parse_date_key(args.date)
    if args.interval_seconds < MIN_WATCH_INTERVAL_SECONDS:
        raise KeibaAIError(
            f"取得間隔 {args.interval_seconds}秒は短すぎます（{MIN_WATCH_INTERVAL_SECONDS}秒以上）。",
            "提供元に負荷をかけないため、--interval-seconds 60 などを指定してください。",
        )
    if args.place and args.place not in JRA_PLACE_CODES:
        raise KeibaAIError(f"--place「{args.place}」は中央競馬の競馬場コード2桁（01〜10。例: 06=中山）で指定してください。")
    date_key = day.strftime("%Y%m%d")
    refresh = timedelta(minutes=args.card_refresh_minutes)
    print(f"{day:%Y-%m-%d} の単勝オッズを {args.interval_seconds}秒間隔で取得します。終了は Ctrl+C。")
    cycle = 0
    card_loaded_at: datetime | None = None
    races: list[dict[str, object]] = []
    finished: set[str] = set()
    try:
        with db.connect(args.db) as conn, open_session() as session:
            try:
                while True:
                    cycle += 1
                    now = datetime.now()
                    print(f"\n[{now:%H:%M:%S}] {cycle}回目")
                    if card_loaded_at is None or now - card_loaded_at >= refresh:
                        card_loaded_at = now
                        try:
                            card = fetch_race_card(session, conn, date_key)
                            fetch_horse_weights(session, conn, date_key)
                            if card.outcome.status == "no_data":
                                print("    出馬表: 該当データなし（開催なし、または出走馬名表の発表前）")
                        except JvLinkError as exc:
                            if not exc.is_communication_error:
                                raise
                            _print_jv_error(exc, "    出馬表の取得失敗: ")
                        races = [
                            r for r in jv_store.races_on_date(conn, day.isoformat())
                            if not args.place or r["place_code"] == args.place
                        ]
                    targets = [r for r in races if str(r["race_id"]) not in finished]
                    if not races:
                        print("    対象レースがありません。次の取得まで待ちます。")
                    for race in targets:
                        race_key = RaceKey(
                            raw=str(race["race_key"]), race_date=day,
                            place_code=str(race["place_code"]), race_number=str(race["race_number"]),
                        )
                        label = f"{race['place_name']}{int(str(race['race_number'])):>2}R"
                        if str(race["data_kubun"]) == "9":
                            print(f"    {label}: レース中止")
                            finished.add(str(race["race_id"]))
                            continue
                        try:
                            result = fetch_win_odds(session, conn, race_key.raw, "0B31")
                        except JvLinkError as exc:
                            if not exc.is_communication_error:
                                raise
                            _print_jv_error(exc, f"    {label}: 取得失敗 ")
                            continue
                        except KeibaAIError as exc:  # レコード形式の異常は他のレースの取得を止めない
                            print(f"    {label}: データ形式エラー {exc.message}")
                            continue
                        if result.outcome.status == "no_data":
                            print(f"    {label}: {_no_odds_message(race, '0B31')}")
                            continue
                        latest = result.latest
                        assert latest is not None
                        cancelled = sum(o.status in ("cancelled_before_sale", "cancelled_after_sale") for o in latest.win_odds)
                        state = "更新あり・保存" if result.new_snapshots else "変更なし"
                        print(
                            f"    {label}: {state}  発表{_short_time(latest.announced_at)}"
                            f"（{ODDS_DATA_KUBUN_LABELS.get(latest.header.data_kubun, '未定義')}）"
                            f"  {len(latest.win_odds)}頭" + (f"  取消{cancelled}頭" if cancelled else "")
                        )
                        if latest.header.data_kubun in FINISHED_ODDS_KUBUN:
                            finished.add(str(race["race_id"]))
                    if races and all(str(r["race_id"]) in finished for r in races):
                        print("    全レースのオッズが確定しました。監視を終了します。")
                        break
                    if args.max_cycles and cycle >= args.max_cycles:
                        break
                    _interruptible_sleep(args.interval_seconds, sleep)
            except KeyboardInterrupt:
                print("\nCtrl+C を受け付けました。JVClose と COM の解放をしてから終了します。")
    except KeyboardInterrupt:  # 開始・終了処理中の Ctrl+C
        print("\n中断しました。")
        return 130
    print("終了しました（JVClose・COM解放済み）。")
    return 0


# ---- fetch-week -----------------------------------------------------------------------------------------------


def cmd_fetch_week(args: argparse.Namespace) -> int:
    from_date = parse_date_key(args.from_date) if args.from_date else date.today() - timedelta(days=6)
    print(f"今週データ（JVOpen RACE option=2、fromtime={from_date:%Y%m%d}000000）を取得します。")
    with db.connect(args.db) as conn, open_session() as session:
        result = fetch_this_week(session, conn, from_date)
        if result.status == "no_data":
            print("    該当データなし（JVOpen の戻り値 -1）。")
            return 0
        summary: dict[tuple[str, str, str], list[int]] = {}
        for race in result.races:
            h = race.header
            item = summary.setdefault((h.race_date_iso, h.place_code, race.data_kubun_label), [0, 0])
            item[0] += 1
        for runner in result.runners:
            h = runner.header
            key = (h.race_date_iso, h.place_code, RACE_DATA_KUBUN_LABELS.get(h.data_kubun, "未定義"))
            summary.setdefault(key, [0, 0])[1] += 1
    rows = [
        [d, f"{p} {JRA_PLACE_CODES.get(p, p)}", k, str(c[0]), str(c[1])]
        for (d, p, k), c in sorted(summary.items())
    ]
    print(format_table(["開催日", "競馬場", "データ区分", "レース", "出走馬"], rows, "lllrr"))
    print(f"    読込ファイル数: {result.read_count}  保存・更新: {result.saved_count}件（jv_races / jv_runners）")
    return 0


# ---- fetch-track-conditions / show-track-conditions（作業A: 発走前の公式馬場状態） -------------------------------


def _print_track_snapshots(conn: sqlite3.Connection, race_date: str, as_of: str) -> None:
    from keiba_ai.track_conditions import (
        SURFACES,
        announcements_on,
        latest_track_condition,
        latest_track_condition_with_initial_state,
    )

    announcements = announcements_on(conn, race_date)
    places = sorted({str(a["place_code"]) for a in announcements} | {
        str(r["place_code"]) for r in jv_store.races_on_date(conn, race_date)
    })
    if not places:
        print("    この開催日のレース・馬場状態は保存されていません。")
        return
    rows = []
    for place in places:
        for surface in SURFACES:
            key = {"race_date": race_date, "place_code": place, "surface": surface, "as_of": as_of}
            snap = latest_track_condition(conn, **key)
            with_initial = latest_track_condition_with_initial_state(conn, **key)
            rows.append([
                f"{place} {JRA_PLACE_CODES.get(place, place)}", surface,
                snap.condition_label if snap else "未発表",
                _short_time(snap.official_timestamp) if snap else "",
                _local_time(snap.fetched_at) if snap else "",
                with_initial.condition_label if with_initial else "未発表",
            ])
    print(format_table(["競馬場", "芝ダ", "馬場状態", "発表時刻(提供元)", "初回取得(PC)", "前日の初期状態を含む"], rows, "llllll"))
    print("    ※「馬場状態」は発表時刻と取得時刻が指定時刻以前の発表だけ。右端の列（v2 の予測で使う値）は、発表時刻の無い"
          "初期状態（変更識別1）も、このPCの取得時刻が指定時刻以前なら使います（発表時刻付きの状態があればそちらを優先）。")
    if announcements:
        print(f"    保存済みの発表（追記のみ・{len(announcements)}行）:")
        history = [
            [f"{a['place_code']} {JRA_PLACE_CODES.get(str(a['place_code']), a['place_code'])}", str(a["surface"]),
             str(a["condition_label"]), _short_time(a["official_timestamp"]), _local_time(a["fetched_at"]),
             {"1": "初期状態", "3": "馬場状態変更"}.get(str(a["change_kind"]), str(a["change_kind"]))]
            for a in announcements
        ]
        print(format_table(["競馬場", "芝ダ", "馬場状態", "発表時刻(提供元)", "初回取得(PC)", "変更識別"], history, "llllll"))


def cmd_fetch_track_conditions(args: argparse.Namespace) -> int:
    """0B14（速報開催情報・一括）から WE の芝・ダートの馬場状態だけを保存する。天候は保存しない。"""
    from keiba_ai.track_conditions import fetch_track_conditions

    day = parse_date_key(args.date)
    with db.connect(args.db) as conn, open_session() as session:
        result = fetch_track_conditions(session, conn, day)
        print(f"{day:%Y-%m-%d} の馬場状態（JVRTOpen 0B14 key={day:%Y%m%d}）  取得時刻: {_local_time(result.fetched_at)}（このPC）")
        if result.status == "no_data":
            print("    該当データなし（JVRTOpen 0B14 の戻り値 -1）。発表前、提供期間（1週間）外、または開催がありません。")
            print("    ※この取得より後に予測する場合、この時点で有効な発表は無いものとして扱います。")
        else:
            print(f"    WE {result.we_records}件（ほかの開催情報 {result.other_records}件は読み飛ばし）"
                  f"  新しく追記 {result.new_rows}行  保存済み {result.existing_rows}行（重複登録しません）")
            for reason, count in sorted(result.skipped.items()):
                print(f"    保存しなかった WE: {reason} {count}件")
            print("    ※天候は保存していません。")
        _print_track_snapshots(conn, day.isoformat(), result.fetched_at)
    print(f"保存先: {args.db}（jv_track_condition_announcements / jv_track_condition_fetches / jv_track_condition_observations）")
    return 0


def cmd_show_track_conditions(args: argparse.Namespace) -> int:
    day = parse_date_key(args.date)
    if not Path(args.db).is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    as_of = args.as_of or _now().isoformat(timespec="seconds")
    try:
        moment = datetime.fromisoformat(as_of)
    except ValueError:
        raise KeibaAIError(f"--as-of「{as_of}」が ISO 8601 の日時ではありません。", "例: 2026-09-13T15:00:00+09:00") from None
    if moment.tzinfo is None:
        raise KeibaAIError(f"--as-of「{as_of}」にタイムゾーンがありません。", "例: 2026-09-13T15:00:00+09:00")
    with db.connect(args.db) as conn:
        print(f"{day:%Y-%m-%d} の馬場状態（{as_of} 以前に発表され、かつ取得済みの最新の発表）")
        _print_track_snapshots(conn, day.isoformat(), as_of)
    return 0


# ---- fetch-win5 / show-win5（WIN5・重勝式。WF レコード） -------------------------------------------------------


def _win5_flag(value: object, yes: str, no: str) -> str:
    return {"0": no, "1": yes}.get(str(value or ""), "未設定")


def _print_win5(conn: sqlite3.Connection, day: date) -> None:
    """保存済みの WIN5（対象5レース・払戻）を表示する。JV-Link は開かない。"""
    win5_id = f"{day:%Y%m%d}"
    conn.row_factory = sqlite3.Row
    try:
        event = conn.execute("SELECT * FROM jv_win5_events WHERE win5_id = ?", (win5_id,)).fetchone()
        races = conn.execute(
            "SELECT w.leg, w.place_code, w.race_number, w.race_id, ra.race_name, ra.start_time, ra.grade_code,"
            " ra.surface, ra.distance_m, ra.registered_count"
            " FROM jv_win5_races w LEFT JOIN jv_races ra ON ra.race_id = w.race_id"
            " WHERE w.win5_id = ? ORDER BY w.leg",
            (win5_id,),
        ).fetchall()
        payouts = conn.execute(
            "SELECT combination, payout_yen, hit_votes FROM jv_win5_payouts WHERE win5_id = ?"
            " ORDER BY payout_yen DESC, combination",
            (win5_id,),
        ).fetchall()
    finally:
        conn.row_factory = None
    if event is None and not races:
        print("    この開催日の WIN5（WF レコード）は保存されていません。")
        print("    当日分は python -m keiba_ai fetch-win5 --date "
              f"{win5_id}（JVRTOpen 0B51）、過去分は python -m keiba_ai backfill-win5 で取り込みます。")
        return
    if event is not None:
        print(f"    データ区分: {WF_DATA_KUBUN_LABELS.get(str(event['data_kubun']), '未定義')}"
              f"（{event['data_kubun']}）  データ作成年月日 {event['record_created_date']}"
              f"  取得 {_local_time(event['fetched_at'])}  経路 {event['source']}")
        print(f"    キャリーオーバー: 初期 {_yen(event['carryover_initial_yen'])} / "
              f"残高 {_yen(event['carryover_balance_yen'])}  発売票数 {str(event['sold_votes_raw'] or '').strip() or '未設定'}")
        print(f"    返還 {_win5_flag(event['refund_flag'], '有', '無')}  "
              f"不成立 {_win5_flag(event['not_established_flag'], '有', '無')}  "
              f"的中無 {_win5_flag(event['no_hit_flag'], '有', '無')}")
    rows = [
        [str(r["leg"]), f"{r['place_code']} {JRA_PLACE_CODES.get(str(r['place_code']), r['place_code'])}",
         f"{int(r['race_number'])}R", str(r["race_id"]), str(r["race_name"] or "（出馬表が未保存）"),
         _start_time_text(r["start_time"]),
         f"{r['surface'] or ''}{r['distance_m'] or ''}" + ("m" if r["distance_m"] else ""),
         _num(r["registered_count"])]
        for r in races
    ]
    print("    [対象5レース]")
    if rows:
        print(format_table(["何R目", "競馬場", "R", "レースID", "レース名", "発走", "コース", "登録"], rows, "llllllll"))
    else:
        print("      対象レースは保存されていません（データ区分9 の重勝式中止など）。")
    print("    [払戻]")
    if payouts:
        print(format_table(
            ["組番（5レースの馬番）", "払戻金", "的中票数"],
            [[str(p["combination"]), _yen(p["payout_yen"]), _num(p["hit_votes"])] for p in payouts],
            "lrr",
        ))
    else:
        print("      払戻はまだ発表されていません（データ区分1・2 では払戻は設定されません）。")


def _yen(value: object) -> str:
    return "" if value is None else f"{int(value):,}円"


def _start_time_text(value: object) -> str:
    text = str(value or "")
    return f"{text[:2]}:{text[2:]}" if len(text) == 4 and text != "0000" else ""


def cmd_fetch_win5(args: argparse.Namespace) -> int:
    """速報重勝式(WIN5)（0B51 の WF）を取得して保存・表示する。"""
    from keiba_ai.jv_service import fetch_win5

    day = parse_date_key(args.date)
    with db.connect(args.db) as conn, open_session() as session:
        result = fetch_win5(session, conn, f"{day:%Y%m%d}")
        print(f"{day:%Y-%m-%d} の WIN5（JVRTOpen 0B51 key={day:%Y%m%d}）"
              f"  取得時刻: {_local_time(result.outcome.fetched_at)}（このPC）")
        if result.outcome.status == "no_data":
            print("    該当データなし（JVRTOpen 0B51 の戻り値 -1）。重勝式詳細発表前、提供期間（1週間）外、"
                  "またはこの日に WIN5 がありません。")
        else:
            print(f"    WF {len(result.records)}件  保存・更新 {result.outcome.saved_count}行")
        _print_win5(conn, day)
    print(f"保存先: {args.db}（jv_win5_events / jv_win5_races / jv_win5_payouts）")
    return 0


def cmd_show_win5(args: argparse.Namespace) -> int:
    """保存済みの WIN5 を表示する（JV-Link は開かない）。"""
    day = parse_date_key(args.date)
    if not Path(args.db).is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    with db.connect(args.db) as conn:
        print(f"{day:%Y-%m-%d} の WIN5（データベースに保存済みのもの）")
        _print_win5(conn, day)
    return 0


# ---- expected-value --------------------------------------------------------------------------------------------


def _production_model_version(model_version: str | None, config_path: Path) -> str:
    """予測を選ぶモデル版。--model-version が無ければ本番モデル設定のモデル（存在と SHA-256 も照合）。決められなければ止める。"""
    from keiba_ai.production_selection import production_model_version

    return production_model_version(model_version=model_version, config_path=config_path)


def _now() -> datetime:
    """現在時刻（日本時間を含むローカル時刻）。テストで差し替える。"""
    return datetime.now().astimezone()


def cmd_expected_value(args: argparse.Namespace) -> int:
    """期待値ランキング（補正後の推定勝率 × 最新単勝オッズ）。購入推奨とは区別して表示する。

    オッズが古い・取得失敗・確定後（締切後）・発走時刻後・予測の履歴が古い場合は、ランキングを有効な情報として表示しない。
    """
    key = parse_race_key(args.race_key)
    if not Path(args.db).is_file():
        raise KeibaAIError(f"データベースが見つかりません: {args.db}")
    model_version = _production_model_version(args.model_version, Path(args.production_config))
    with db.connect(args.db) as conn:
        table, odds = jv_store.expected_value_table(conn, key.raw, model_version=model_version)
        race = jv_store.find_race(conn, key.raw)
        versions = jv_store.prediction_versions(conn, str(odds["race_id"].iloc[0])) if not odds.empty else []
        dataspec = str(odds["source"].iloc[0]).split(":")[-1] if not odds.empty else "0B31"
        last_ok = jv_store.last_successful_fetch(conn, dataspec, key.raw)
        last_attempt = jv_store.latest_fetch_attempt(conn, dataspec, key.raw)
    print(_race_label(race, key))
    if odds.empty:
        raise KeibaAIError(
            "このレースの単勝オッズが保存されていません。",
            f"先に python -m keiba_ai fetch-odds --race-key {key.raw} を実行してください。",
        )
    snapshot_fetched = str(odds["fetched_at"].iloc[0])
    checked_at = max((t for t in (snapshot_fetched, last_ok) if t), key=lambda t: datetime.fromisoformat(t))
    now = _now()
    age_minutes = (now - datetime.fromisoformat(checked_at)).total_seconds() / 60
    print(f"    オッズ: 発表 {_short_time(odds['official_timestamp'].iloc[0])}  取得 {_local_time(snapshot_fetched)}"
          f"  最終確認 {_local_time(checked_at)}（{age_minutes:.0f}分前）  データ区分 {ODDS_DATA_KUBUN_LABELS.get(str(odds['data_kubun'].iloc[0]), '不明')}"
          f"  （{odds['source'].iloc[0]}）")
    print("    ※発走前のオッズは最終オッズではありません。")
    if table.empty:
        others = [v for v in versions if v[0] != model_version]
        raise KeibaAIError(
            f"このレースにモデル {model_version} の予測勝率が保存されていません。期待値は計算しません。"
            + ("（別のモデルの予測 " + "、".join(f"{v}（{t}、{n}行）" for v, t, n in others)
               + " はありますが、黙って切り替えません）" if others else ""),
            f"python -m keiba_ai predict-win --race-key {key.raw} で予測してください。別のモデルを使う場合は --model-version で指定してください。",
        )
    print(f"    予測: モデル {table['model_version'].iloc[0]}  予測時刻 {table['predicted_at'].iloc[0]}  推定勝率は保存時の表示用勝率（レース内合計1。現行モデルでは補正後）")
    history = table["history_through"].dropna()
    problems = ranking_problems(
        now=now,
        race_date=str(race["race_date"]) if race else None,
        start_time=str(race.get("start_time") or "") if race else None,
        odds_data_kubun=str(odds["data_kubun"].iloc[0]),
        odds_checked_at=checked_at,
        last_attempt=last_attempt,
        last_ok_at=last_ok,
        history_through=str(history.iloc[0]) if not history.empty else None,
        usable_odds=int(table["expected_payout_ratio"].notna().sum()),
    )
    if problems:
        print("\n    *** 期待値ランキングは有効な情報として表示しません ***")
        for problem in problems:
            print(f"      - {problem}")
        print(f"    対処: 発走前に fetch-odds --race-key {key.raw} で最新オッズを取得し、必要なら predict-win で予測し直してください。")
        return 0

    threshold = table["ev_threshold"].dropna()
    ev_threshold = float(threshold.iloc[0]) if not threshold.empty else None
    caps = table["ev_odds_cap"].dropna()
    odds_cap = float(caps.iloc[0]) if not caps.empty else None
    # 規則がある場合の候補: オッズ上限以下の馬のうち期待払戻倍率1位（表は期待値→勝率→馬番の順に並んでいる）
    within_cap = table["expected_payout_ratio"].notna() & (True if odds_cap is None else table["win_odds"] <= odds_cap)
    candidate = table[within_cap].index[0] if within_cap.any() else None
    print("\n    【期待値ランキング】全馬を期待払戻倍率（推定勝率×単勝オッズ）の高い順に表示します。ランキングは購入推奨ではありません。")
    rows = []
    for index, r in table.iterrows():
        rank = "" if pd.isna(r.expected_value_rank) else str(int(r.expected_value_rank))
        rows.append([
            rank,
            "期待値1位" if rank == "1" else "",
            str(int(r.horse_number)),
            "" if pd.isna(r.horse_name) else str(r.horse_name),
            f"{r.win_probability:.3f}",
            f"{r.win_odds:.1f}" if not pd.isna(r.win_odds) else ODDS_STATUS_LABELS.get(str(r.odds_status), "なし"),
            "" if pd.isna(r.expected_payout_ratio) else f"{r.expected_payout_ratio:.2f}",
            _ev_judgement(r.expected_payout_ratio, r.win_odds, index == candidate, ev_threshold, odds_cap),
        ])
    print(format_table(["順位", "印", "馬番", "馬名", "推定勝率", "単勝", "期待払戻倍率", "判定"], rows, "rllrrrrl"))
    if ev_threshold is None:
        print("    ※期待値購入ルールは2024年の検証で採用していません。判定はすべて参考で、購入推奨ではありません。自動投票は行いません。")
    else:
        cap_text = "なし" if odds_cap is None else f"{odds_cap:.0f}倍"
        print(f"    ※購入ルール（閾値{ev_threshold:.2f}・オッズ上限{cap_text}・上限以下の期待値1位だけ）は2024年の確定オッズで選んだ規則です。"
              "発走前のオッズは変動し、成績は保証されません。自動投票は行いません。")
    return 0


def _ev_judgement(ratio: object, odds: object, is_candidate: bool, threshold: float | None, odds_cap: float | None) -> str:
    if ratio is None or pd.isna(ratio):  # type: ignore[arg-type]
        return "（オッズなし）"
    if threshold is None:
        return EV_REFERENCE_LABEL
    value = float(ratio)  # type: ignore[arg-type]
    if value < 1:
        return "見送り（1.00未満）"
    if odds_cap is not None and float(odds) > odds_cap:  # type: ignore[arg-type]
        return f"見送り（オッズ{odds_cap:.0f}倍超）"
    if value < threshold:
        return f"見送り（閾値{threshold:.2f}未満）"
    return "購入候補（規則）" if is_candidate else "閾値以上（候補外）"


def add_jvlink_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("jvlink-check", help="Pythonのbit数・COM生成・JVInit・JV-Linkバージョンを確認する")
    p.add_argument("--online", action="store_true", help="JVRTOpenでサーバー接続・利用キーも確認する")
    p.set_defaults(func=cmd_jvlink_check)

    p = sub.add_parser("fetch-race", help="出馬表（0B15）と馬体重（0B11）を取得して保存・表示する")
    p.add_argument("--race-key", required=True, help="YYYYMMDDJJRR（例: 202609130611）")
    p.set_defaults(func=cmd_fetch_race)

    p = sub.add_parser("fetch-odds", help="単勝の速報オッズ（0B31）を取得して保存・表示する")
    p.add_argument("--race-key", required=True, help="YYYYMMDDJJRR")
    p.set_defaults(func=cmd_fetch_odds)

    p = sub.add_parser("fetch-timeseries-odds", help="単勝の時系列オッズ（0B41）を取得して保存する")
    p.add_argument("--race-key", required=True, help="YYYYMMDDJJRR")
    p.set_defaults(func=cmd_fetch_timeseries_odds)

    p = sub.add_parser("watch-odds", help="指定日の単勝オッズを一定間隔で取得し、変化した時点だけ保存する")
    p.add_argument("--date", required=True, help="YYYYMMDD")
    p.add_argument("--interval-seconds", type=int, default=60, help=f"取得間隔（{MIN_WATCH_INTERVAL_SECONDS}秒以上。既定: %(default)s）")
    p.add_argument("--place", help="競馬場コード2桁で絞り込む（例: 06=中山）")
    p.add_argument("--card-refresh-minutes", type=int, default=DEFAULT_CARD_REFRESH_MINUTES, help="出馬表・馬体重を取り直す間隔（分）")
    p.add_argument("--max-cycles", type=int, default=0, help="指定回数で終了（0=Ctrl+Cまで）")
    p.set_defaults(func=cmd_watch_odds)

    p = sub.add_parser("fetch-week", help="今週の出馬表を蓄積系（JVOpen RACE・今週データ）で取得して保存する")
    p.add_argument("--from-date", help="この日付以降に提供されたデータ（YYYYMMDD。既定: 6日前）")
    p.set_defaults(func=cmd_fetch_week)

    p = sub.add_parser("fetch-track-conditions", help="発表済みの公式馬場状態（0B14 の WE。芝・ダートだけ、天候は保存しない）を取得して追記する")
    p.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    p.set_defaults(func=cmd_fetch_track_conditions)

    p = sub.add_parser("show-track-conditions", help="指定時刻以前に発表・取得済みの最新の馬場状態を表示する")
    p.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    p.add_argument("--as-of", help="基準時刻（タイムゾーン付き ISO 8601。既定: 現在）")
    p.set_defaults(func=cmd_show_track_conditions)

    p = sub.add_parser("fetch-win5", help="WIN5（重勝式）の対象5レース・払戻（0B51 の WF）を取得して保存・表示する")
    p.add_argument("--date", required=True, help="開催日 YYYYMMDD（WF のキーは開催年月日だけ）")
    p.set_defaults(func=cmd_fetch_win5)

    p = sub.add_parser("show-win5", help="保存済みの WIN5 の対象5レースと払戻を表示する（JV-Link を開かない）")
    p.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    p.set_defaults(func=cmd_show_win5)

    p = sub.add_parser("expected-value", help="保存済みの予測勝率×最新単勝オッズで期待値ランキングを表示する（参考）")
    p.add_argument("--race-key", required=True, help="YYYYMMDDJJRR")
    p.add_argument("--model-version", help="予測を使うモデル版（既定: 本番モデル設定ファイルが指すモデル）")
    p.add_argument("--production-config", default=str(Path("config") / "production_model.json"),
                   help="本番モデル設定ファイル（既定: %(default)s）")
    p.set_defaults(func=cmd_expected_value)

