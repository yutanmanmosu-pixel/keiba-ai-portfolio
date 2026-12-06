"""発走前の公式馬場状態（JV-Data 102.天候馬場状態 WE の芝・ダートの馬場状態だけ）の解析・保存・時点指定の読出し。

公式資料で確認した事項（JRA-VAN Data Lab. SDK Ver5.0.0）:
- JV-Data仕様書 第4.9.0.1版「データ種別一覧（2）速報系データ」: 0B14 速報開催情報（一括）/ 0B16 速報開催情報（指定）に
  102.天候馬場状態（WE）が含まれる（ほかに AV / JC / TC / CC）。
- 同「データ提供タイミング・提供単位（2）速報系データ」: 0B14 は金土日に随時、開催情報が発生・変更する毎に
  レコード追加・更新・削除。提供単位は開催日単位（同一開催日の全開催場）、提供期間1週間。
  ※1「速報開催情報は提供後に稀に取り消す場合がある。取得する度に前回取得の情報を破棄し、データ取得時点で
  含まれている情報のみを利用する」→ latest_track_condition は、as_of 以前で最新の 0B14 取得に含まれていた発表だけを使う。
- JV-Linkインターフェース仕様書 JVRTOpen: 開催日単位のキーは "YYYYMMDD"。
- フォーマット 102.天候馬場状態（WE）のバイト位置・レコード長は、ポートフォリオ版では非公開。
  変更識別: 1:天候馬場初期状態（天候・馬場とも有効値）、2:天候変更（天候のみ有効値。馬場は初期値）、
  3:馬場状態変更（馬場のみ有効値。天候は初期値）。
- コード表 2010.馬場状態コード: 0:未設定・未整備時の初期値 / 1:良 / 2:稍重 / 3:重 / 4:不良。

このモジュールの判断:
- 天候は値として読まない・保存しない。内容確認用のハッシュも天候の位置を '*' に置き換えてから計算する。
- 変更識別2（天候変更）は馬場が初期値で、馬場状態の情報を持たないため保存しない（件数だけ数える）。
- 変更識別3で、ある面（芝・ダート）の現在・変更前の両方が初期値なら、その面はこの変更に含まれないとみなし保存しない。
- データ区分が「1」以外・変更識別が1〜3以外のレコードは、仕様書で意味を確認できないため保存しない（件数だけ数える）。
- 馬場状態の表示: 1〜4 はコード表どおり、初期値（"0"）・空白は「未発表」、それ以外の値は「不明」。
- 発表月日時分が初期値・実在しない日時なら official_timestamp は None とし、取得時刻で代用しない。
  そのような発表は、as_of 以前の発表か確認できないため latest_track_condition では返さない。
- 実機（2026-09-17 に 0B14 で 2026-09-12・13 を取得）では、変更識別1（初期状態）の発表月日時分はすべて 00000000、
  データ作成年月日は開催前日だった。変更識別3（馬場状態変更）には発表時刻があり、芝・ダートの両方に有効値が入っていた。
  作成年月日の翌日 00:00 を上限として初期状態を使う版を latest_track_condition_with_initial_state として別に用意した。
"""

from __future__ import annotations

from keiba_ai.portfolio_redaction import RedactedInPortfolio  # noqa: F401

import hashlib
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime

from keiba_ai import db, jv_store
from keiba_ai.jvdata import JST, JvDataFormatError, official_timestamp
from keiba_ai.jvlink_client import JvLinkSession
from keiba_ai.jvlink_errors import JvLinkError
from keiba_ai.jvlink_specs import get_spec

TRACK_CONDITION_LABELS: dict[str, str] = {"1": "良", "2": "稍重", "3": "重", "4": "不良"}
NOT_ANNOUNCED_LABEL = "未発表"
UNKNOWN_LABEL = "不明"
# コード表2010 の「未設定・未整備時の初期値」。空白は初期値が設定されていない状態として同じ扱いにする。
NOT_ANNOUNCED_CODES: frozenset[str] = frozenset({"0", "", " "})

SURFACES: tuple[str, ...] = ("芝", "ダート")  # jv_races.surface と同じ表記
WE_DATA_KUBUN_VALID = frozenset({"1"})  # 仕様書 102 項番2「1:初期値」
CHANGE_KIND_LABELS: dict[str, str] = {"1": "天候馬場初期状態", "2": "天候変更", "3": "馬場状態変更"}
TRACK_CONDITION_DATASPEC = "0B14"


# ---- 作業B と約束したインターフェース（名前・引数・戻り値を変えない） --------------------------------------


@dataclass(frozen=True)
class TrackConditionSnapshot:
    race_date: str  # YYYY-MM-DD
    place_code: str  # "01"〜"10"
    surface: str  # "芝" または "ダート"（jv_races.surface と同じ表記）
    condition_code: str  # "1"〜"4"、未発表は ""、不明は原値
    condition_label: str  # 良 / 稍重 / 重 / 不良 / 未発表 / 不明
    official_timestamp: str | None  # JRA-VAN の発表時刻（ISO 8601、+09:00）。無ければ None
    fetched_at: str  # このPCの取得時刻（ISO 8601）
    data_kubun: str
    source: str  # 例: jvlink:0B14


def condition_from_code(raw: str) -> tuple[str, str]:
    """馬場状態コードの原値 → (condition_code, condition_label)。コード表2010。"""
    if raw in TRACK_CONDITION_LABELS:
        return raw, TRACK_CONDITION_LABELS[raw]
    if raw.strip() == "" or raw in NOT_ANNOUNCED_CODES:
        return "", NOT_ANNOUNCED_LABEL
    return raw, UNKNOWN_LABEL


def _parse_as_of(as_of: str) -> datetime:
    try:
        moment = datetime.fromisoformat(as_of)
    except (TypeError, ValueError):
        raise ValueError(f"as_of「{as_of}」は ISO 8601 の日時ではありません") from None
    if moment.tzinfo is None:
        raise ValueError(f"as_of「{as_of}」にタイムゾーンがありません（例: 2026-09-13T15:00:00+09:00）")
    return moment


def latest_track_condition(
    conn: sqlite3.Connection, *, race_date: str, place_code: str, surface: str, as_of: str
) -> TrackConditionSnapshot | None:
    """as_of 以前に発表され、かつ as_of 以前に取得された発表のうち最新の馬場状態。無ければ None（呼出し側は未発表として扱う）。

    - 0B14 は取得のたびに前回分を破棄する仕様のため、as_of 以前で最新の取得（成功・該当データなし）に含まれていた発表だけを
      候補にする。その取得が「該当データなし」なら None。as_of より後の取得は見ない。
    - 発表時刻（official_timestamp）が無い発表は、as_of 以前と確認できないので返さない。
      実機（2026-09-12・13 の 0B14）では、変更識別1（前日に作成される初期状態）の発表月日時分が初期値 00000000 だったため、
      初期状態はこの関数では返らない（当日の馬場状態変更の発表からだけ返る）。作成年月日で判定する版は
      latest_track_condition_with_initial_state を参照。
    - 同じ発表時刻が複数あるときは、変更識別の大きい方（馬場状態変更）→ 後に保存した方を新しいとみなす。
    """
    return _select_track_condition(
        conn, race_date=race_date, place_code=place_code, surface=surface, as_of=as_of, include_initial_state=False
    )


def latest_track_condition_with_initial_state(
    conn: sqlite3.Connection, *, race_date: str, place_code: str, surface: str, as_of: str
) -> TrackConditionSnapshot | None:
    """本番予測で使う版。latest_track_condition に加えて、発表時刻の無い初期状態（変更識別1）も使う（2026-09-17 決定）。

    発表時刻が空の初期状態は、次をすべて満たすときだけ使う:
    - 対象開催日・競馬場・芝ダートが一致する（その開催日をキーにした取得に含まれていた記録）
    - このPCでの取得時刻が as_of 以前（取得時刻を「利用可能になった時刻」とみなす。後から取得した初期状態を過去の予測へ遡って使わない）
    - as_of 以前に発表・取得された発表時刻付きの馬場状態が無い（発表時刻付きの状態があれば、常にそちらを優先する）
    発表時刻付きの状態は、発表時刻と取得時刻の両方が as_of 以前のものだけを使う。対象の記録が無ければ None（欠損）。
    返す official_timestamp は初期状態では None のまま（作成日などで代用しない）。
    """
    return _select_track_condition(
        conn, race_date=race_date, place_code=place_code, surface=surface, as_of=as_of, include_initial_state=True
    )


def _select_track_condition(
    conn: sqlite3.Connection, *, race_date: str, place_code: str, surface: str, as_of: str, include_initial_state: bool
) -> TrackConditionSnapshot | None:
    if surface not in SURFACES:
        raise ValueError(f"surface は「芝」または「ダート」を指定してください（指定値: {surface!r}）")
    moment = _parse_as_of(as_of)
    try:
        valid_date = isinstance(race_date, str) and len(race_date) == 10 and date.fromisoformat(race_date).isoformat() == race_date
    except ValueError:
        valid_date = False
    if not valid_date:
        raise ValueError(f"race_date「{race_date}」は YYYY-MM-DD ではありません")

    fetches = conn.execute(
        "SELECT fetch_id, status, fetched_at FROM jv_track_condition_fetches WHERE race_date = ? AND dataspec = ?",
        (race_date, TRACK_CONDITION_DATASPEC),
    ).fetchall()
    usable = [(datetime.fromisoformat(t), fid, status) for fid, status, t in fetches if datetime.fromisoformat(t) <= moment]
    if not usable:
        return None
    _, fetch_id, status = max(usable, key=lambda item: (item[0], item[1]))
    if status != "ok":
        return None
    rows = conn.execute(
        "SELECT a.announcement_id, a.condition_code, a.condition_label, a.official_timestamp, a.fetched_at, a.data_kubun,"
        " a.source, a.change_kind, a.record_created_date"
        " FROM jv_track_condition_observations o"
        " JOIN jv_track_condition_announcements a ON a.announcement_id = o.announcement_id"
        " WHERE o.fetch_id = ? AND a.race_date = ? AND a.place_code = ? AND a.surface = ?",
        (fetch_id, race_date, place_code, surface),
    ).fetchall()
    candidates = []
    for announcement_id, code, label, official, fetched_at, kubun, source, change_kind, created in rows:
        if datetime.fromisoformat(fetched_at) > moment:
            continue
        if official is not None:
            if datetime.fromisoformat(official) > moment:
                continue
            order: tuple[int, datetime] = (1, datetime.fromisoformat(official))
        else:
            if not include_initial_state or change_kind != "1":
                continue  # 発表時刻の無い変更（変更識別3など）は使わない
            # 初期状態は取得時刻（上で as_of 以前を確認済み）から利用可能。発表時刻付きの状態が1つでもあればそちらを優先する
            order = (0, datetime.fromisoformat(fetched_at))
        candidates.append((order, change_kind, announcement_id, code, label, official, fetched_at, kubun, source))
    if not candidates:
        return None
    _, _, _, code, label, official, fetched_at, kubun, source = max(candidates, key=lambda c: (c[0], c[1], c[2]))
    return TrackConditionSnapshot(
        race_date=race_date,
        place_code=place_code,
        surface=surface,
        condition_code=code,
        condition_label=label,
        official_timestamp=official,
        fetched_at=fetched_at,
        data_kubun=kubun,
        source=source,
    )


# ---- WE レコードの解析（天候は読まない） ------------------------------------------------------------------


@dataclass(frozen=True)
class SurfaceCondition:
    surface: str
    code_raw: str
    previous_code_raw: str

    @property
    def code(self) -> str:
        return condition_from_code(self.code_raw)[0]

    @property
    def label(self) -> str:
        return condition_from_code(self.code_raw)[1]


@dataclass(frozen=True)
class TrackConditionRecord:
    """WE 1件のうち馬場状態に関する項目。天候は持たない。"""

    data_kubun: str
    created_date: str
    race_date: str  # YYYY-MM-DD
    place_code: str
    kai: str
    nichi: str
    announced_raw: str  # MMDDhhmm
    announced_at: str | None
    change_kind: str
    surfaces: tuple[SurfaceCondition, ...]  # 芝, ダート の順
    record_sha256: str  # 天候の位置を '*' に置き換えた生レコード全体の SHA-256

    def storable_surfaces(self) -> tuple[SurfaceCondition, ...]:
        """保存する面。変更識別2（天候変更）と仕様外のレコードは空。変更識別3は現在・変更前とも初期値の面を除く。"""
        if self.data_kubun not in WE_DATA_KUBUN_VALID or self.change_kind not in ("1", "3"):
            return ()
        if self.change_kind == "1":
            return self.surfaces
        return tuple(
            s for s in self.surfaces
            if not (s.code_raw.strip() in ("", "0") and s.previous_code_raw.strip() in ("", "0"))
        )


def _we_field(data: bytes, start: int, length: int, name: str) -> str:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("track_conditions._we_field")


def weather_masked_sha256(data: bytes) -> str:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("track_conditions.weather_masked_sha256")


def parse_we(data: bytes) -> TrackConditionRecord:
    """ポートフォリオ版では非公開（JRA-VAN の仕様書・SDK に基づく実装のため）。"""
    raise RedactedInPortfolio("track_conditions.parse_we")


# ---- 取得と保存 -------------------------------------------------------------------------------------------


@dataclass
class TrackConditionFetchResult:
    race_date: str
    status: str  # ok / no_data
    fetch_id: int
    fetched_at: str
    we_records: int = 0
    other_records: int = 0  # AV / JC / TC / CC など（読み飛ばし）
    new_rows: int = 0  # 新しく追記した発表（面ごと）
    existing_rows: int = 0  # 既に保存済みだった発表（面ごと）
    skipped: Counter[str] = field(default_factory=Counter)  # 保存しなかった WE の理由 → 件数
    records: list[TrackConditionRecord] = field(default_factory=list)


def save_track_condition_fetch(
    conn: sqlite3.Connection,
    records: list[TrackConditionRecord],
    *,
    fetch_id: int,
    race_date: str,
    fetched_at: str,
    source: str,
    status: str = "ok",
) -> tuple[int, int, Counter[str]]:
    """取得1回分を1トランザクションで保存する。戻り値は (追記した行, 既存だった行, 保存しなかった理由)。"""
    new_rows = existing_rows = 0
    skipped: Counter[str] = Counter()
    with conn:
        conn.execute(
            "INSERT INTO jv_track_condition_fetches (fetch_id, dataspec, race_date, status, fetched_at, we_records)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (fetch_id, source.split(":")[-1], race_date, status, fetched_at, len(records)),
        )
        for record in records:
            surfaces = record.storable_surfaces()
            if not surfaces:
                if record.data_kubun not in WE_DATA_KUBUN_VALID:
                    skipped[f"仕様外のデータ区分（{record.data_kubun}）"] += 1
                elif record.change_kind == "2":
                    skipped["天候変更（馬場状態の情報なし）"] += 1
                elif record.change_kind not in CHANGE_KIND_LABELS:
                    skipped[f"仕様外の変更識別（{record.change_kind}）"] += 1
                else:
                    skipped["馬場状態の変更を含まない"] += 1
                continue
            for s in surfaces:
                key = (record.race_date, record.place_code, record.kai, record.nichi, s.surface, record.announced_raw,
                       record.change_kind, record.data_kubun, s.code_raw)
                before = conn.total_changes
                conn.execute(
                    "INSERT OR IGNORE INTO jv_track_condition_announcements (race_date, place_code, kai, nichi, surface,"
                    " condition_code, condition_label, condition_code_raw, previous_condition_code_raw, change_kind,"
                    " official_timestamp, official_timestamp_raw, fetched_at, data_kubun, record_created_date,"
                    " record_sha256, source, fetch_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (record.race_date, record.place_code, record.kai, record.nichi, s.surface, s.code, s.label, s.code_raw,
                     s.previous_code_raw, record.change_kind, record.announced_at, record.announced_raw, fetched_at,
                     record.data_kubun, record.created_date, record.record_sha256, source, fetch_id),
                )
                if conn.total_changes > before:
                    new_rows += 1
                else:
                    existing_rows += 1
                announcement_id = conn.execute(
                    "SELECT announcement_id FROM jv_track_condition_announcements WHERE race_date = ? AND place_code = ?"
                    " AND kai = ? AND nichi = ? AND surface = ? AND official_timestamp_raw = ? AND change_kind = ?"
                    " AND data_kubun = ? AND condition_code_raw = ?",
                    key,
                ).fetchone()[0]
                conn.execute(
                    "INSERT OR IGNORE INTO jv_track_condition_observations (fetch_id, announcement_id) VALUES (?, ?)",
                    (fetch_id, announcement_id),
                )
    return new_rows, existing_rows, skipped


def fetch_track_conditions(
    session: JvLinkSession, conn: sqlite3.Connection, race_date: date, dataspec: str = TRACK_CONDITION_DATASPEC
) -> TrackConditionFetchResult:
    """0B14（開催日単位）を取得し、WE の馬場状態だけを保存する。取得時刻は受信を終えた時点で記録する。"""
    spec = get_spec(dataspec)
    if "WE" not in spec.record_types or "date" not in spec.key_units:
        raise ValueError(f"{dataspec} は開催日単位の天候馬場状態のデータ種別ではありません")
    key = f"{race_date:%Y%m%d}"
    source = f"jvlink:{dataspec}"
    fetch_id = jv_store.start_fetch(conn, "JVRTOpen", dataspec, key)
    other = 0
    raw_records: list[bytes] = []
    try:
        opened = session.rt_open(dataspec, key)
        if opened:
            for data in session.records():
                if data[:2] == b"WE":
                    raw_records.append(data)
                else:
                    other += 1
    except JvLinkError as exc:
        jv_store.finish_fetch(conn, fetch_id, status="error", return_code=exc.code, message=exc.message)
        raise
    finally:
        session.close()
    fetched_at = db.now_iso()  # 受信を終えた時刻（これより前に取得したとはみなさない）
    result = TrackConditionFetchResult(race_date.isoformat(), "ok" if opened else "no_data", fetch_id, fetched_at)
    result.other_records = other
    try:
        result.records = [parse_we(data) for data in raw_records]
        result.we_records = len(result.records)
        result.new_rows, result.existing_rows, result.skipped = save_track_condition_fetch(
            conn, result.records, fetch_id=fetch_id, race_date=race_date.isoformat(), fetched_at=fetched_at,
            source=source, status=result.status,
        )
    except Exception as exc:
        jv_store.finish_fetch(conn, fetch_id, status="error", return_code=0, record_count=len(raw_records), message=str(exc))
        raise
    if opened:
        jv_store.finish_fetch(conn, fetch_id, status="ok", return_code=0, record_count=len(raw_records) + other,
                              saved_count=result.new_rows)
    else:
        jv_store.finish_fetch(conn, fetch_id, status="no_data", return_code=-1, message="該当データ無し")
    return result


def announcements_on(conn: sqlite3.Connection, race_date: str) -> list[dict[str, object]]:
    """その開催日に保存済みの発表（追記順）。表示用。"""
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM jv_track_condition_announcements WHERE race_date = ?"
            " ORDER BY place_code, surface DESC, official_timestamp_raw, change_kind, announcement_id",
            (race_date,),
        ).fetchall()
    finally:
        conn.row_factory = None
    return [dict(r) for r in rows]
