"""自分専用ダッシュボードのモバイル優先UI（白背景・カード型・横スクロールなし）と撮影モード。

**このモジュールは表示の組み立てだけを行う（DBは読むが書かない・予測もJV-Link取得もしない）。**

設計方針（2026-09-26 実戦版）:
- スマートフォン縦画面を primary。白背景・カード型・過度なグラデーションなし・色は状態表示にだけ使う。
- 重要な数字（AI評価・期待値・参考オッズ）を大きく、詳細は折りたたみへ。
- 横スクロールを作らない（固定幅のtable・pre・長い1行を置かない）。
- **撮影モード**: YouTube撮影時に内部情報（パス・ユーザー名・ハッシュ・モデル版・詳細エラー・
  研究用の数値）を一切映さない。出すのは競馬情報・AI予測・確率・オッズ・EV・更新時刻・戦略名称だけ。
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

from keiba_ai.production_features import GRADE_LABELS

FILMING_STATE_KEY = "filming_mode"
STALE_AFTER_MINUTES = 12          # これより古い更新は「更新待ち」として出す（開催中の時点予測は5分刻み）
STATUS_OK, STATUS_WAIT, STATUS_STOP = "正常", "更新待ち", "停止"
GRADE_BADGE_ORDER = ("G1", "J・G1", "G2", "J・G2", "G3", "J・G3", "重賞", "リステッド")
FILMING_HELP = "撮影モード: ファイルパス・ユーザー名・モデル版・内部ハッシュ・詳細エラーを隠します"
FILMING_ON_NOTE = "撮影モード（内部情報を隠しています）"
# 撮影モードで隠す値のパターン（表示直前に必ず通す）
_WINDOWS_PATH = re.compile(r"[A-Za-z]:\\[^\s\"'<>]+")
_POSIX_PATH = re.compile(r"(?:/[\w.\-]+){2,}")
_LONG_HEX = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_USER_DIR = re.compile(r"(?:Users|home)[\\/][^\\/\s]+", re.IGNORECASE)
_SECRETISH = re.compile(r"(?i)\b(?:api[_-]?key|token|secret|cookie|password|bearer)\b\s*[:=]?\s*\S*")
_MODEL_STAMP = re.compile(r"\b[\w-]*v\d+[\w-]*-\d{8}-\d{6}\b")
REDACTED = "（非表示）"

CSS = """
<style>
/* ---- 全体（白背景・スマホ縦画面を primary・横スクロール禁止） ---- */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: #ffffff !important; color: #111827;
}
/* Streamlit のヘッダーは position:absolute; top:0; height:theme.sizes.headerHeight で本文に**重なる**。
   ここに背景色を付けると白帯になり、本文の先頭（タイトル）がその下に隠れて「切れた」ように見える。
   個人用の閲覧画面ではツールバーを使わないので、重なり自体を無くす（畳む）。 */
[data-testid="stHeader"], [data-testid="stToolbar"] {display: none !important;}
.stApp, html, body {overflow-x: hidden !important;}
html {scroll-padding-top: .5rem;}
/* ヘッダーを畳んだ分、アドレスバー直下から約20px（ノッチ端末は safe-area を加算）だけ空ける */
.block-container {padding: calc(1.25rem + env(safe-area-inset-top, 0px)) .75rem 3.2rem !important; max-width: 580px;}
* {overflow-wrap: anywhere; word-break: normal;}
[data-testid="stAppViewContainer"] * {max-width: 100%;}
h1, h2, h3 {letter-spacing: -.01em;}
hr {margin: .6rem 0;}
/* ---- ヘッダー ---- */
.kbx-head {display: flex; align-items: baseline; justify-content: space-between; gap: .5rem; margin: 0 0 .15rem;}
.kbx-title {font-size: 1.12rem; font-weight: 800; margin: 0;}
.kbx-clock {font-size: 1.28rem; font-weight: 800; font-variant-numeric: tabular-nums;}
.kbx-sub {font-size: .76rem; color: #6b7280;}
.kbx-venues {font-size: .82rem; color: #374151; font-weight: 600;}
/* ---- 状態ピル ---- */
.kbx-pill {display: inline-block; font-size: .72rem; font-weight: 700; border-radius: 999px;
  padding: .06rem .5rem; border: 1px solid transparent; white-space: nowrap;}
.kbx-ok {background: #ecfdf5; color: #047857; border-color: #a7f3d0;}
.kbx-wait {background: #fffbeb; color: #b45309; border-color: #fde68a;}
.kbx-stop {background: #f3f4f6; color: #4b5563; border-color: #e5e7eb;}
.kbx-pills {display: flex; flex-wrap: wrap; gap: .3rem; margin: .3rem 0 .1rem;}
/* ---- カード ---- */
.kbx-card {border: 1px solid #e5e7eb; border-radius: 12px; padding: .65rem .75rem; margin: .45rem 0;
  background: #fff; box-shadow: 0 1px 2px rgba(0,0,0,.04);}
.kbx-card.kbx-top {border: 2px solid #1d4ed8;}
.kbx-card.kbx-dim {opacity: .62;}
.kbx-rowtop {display: flex; align-items: center; gap: .4rem; flex-wrap: wrap;}
.kbx-r {font-size: 1.02rem; font-weight: 800;}
.kbx-time {font-size: 1.02rem; font-weight: 800; font-variant-numeric: tabular-nums;}
.kbx-rname {font-size: .94rem; font-weight: 700; margin-top: .1rem;}
.kbx-facts {display: flex; flex-wrap: wrap; gap: .1rem .7rem; font-size: .8rem; color: #4b5563; margin-top: .15rem;}
/* ---- グレード badge ---- */
.kbx-badge {display: inline-block; font-size: .72rem; font-weight: 800; border-radius: 6px; padding: .04rem .42rem;
  border: 1px solid #e5e7eb; background: #f9fafb; color: #374151;}
.kbx-badge.kbx-g1 {background: #b91c1c; color: #fff; border-color: #b91c1c;}
.kbx-badge.kbx-g2 {background: #c2410c; color: #fff; border-color: #c2410c;}
.kbx-badge.kbx-g3 {background: #1d4ed8; color: #fff; border-color: #1d4ed8;}
/* ---- 予測カード（大きい数字） ---- */
.kbx-pick {display: flex; gap: .6rem; align-items: flex-start;}
.kbx-rank {font-size: .78rem; font-weight: 800; color: #6b7280; min-width: 1.5rem; padding-top: .2rem;}
.kbx-no {display: inline-flex; align-items: center; justify-content: center; min-width: 2rem; height: 2rem;
  border: 2px solid #111827; border-radius: 8px; font-weight: 800; font-size: 1.05rem;}
.kbx-hname {font-size: 1rem; font-weight: 700;}
.kbx-nums {display: flex; flex-wrap: wrap; gap: .35rem .9rem; margin-top: .3rem;}
.kbx-num {min-width: 4.4rem;}
.kbx-nlab {display: block; font-size: .68rem; color: #6b7280; font-weight: 600;}
.kbx-nval {font-size: 1.24rem; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1.15;}
.kbx-nval.kbx-mid {font-size: 1.05rem;}
.kbx-drift {font-size: .8rem; font-weight: 700; font-variant-numeric: tabular-nums;}
.kbx-down {color: #b91c1c;}
.kbx-up {color: #047857;}
.kbx-note {font-size: .76rem; color: #6b7280; margin: .2rem 0;}
.kbx-strong {font-size: .86rem; font-weight: 700; color: #111827;}
/* ---- 大きい合計（WIN5 tickets 等） ---- */
.kbx-total {display: flex; gap: 1.2rem; align-items: baseline; flex-wrap: wrap; margin: .2rem 0 .1rem;}
.kbx-total .kbx-nval {font-size: 1.85rem;}
/* ---- 時点（どの時点の予測か）を必ず目立たせる ---- */
.kbx-slot {display: inline-block; font-size: .84rem; font-weight: 800; color: #1d4ed8;
  background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: .12rem .5rem;}
.kbx-slotline {display: flex; flex-wrap: wrap; gap: .3rem .5rem; align-items: center; margin: .25rem 0;}
.kbx-slotdot {font-size: .7rem; color: #6b7280; border: 1px solid #e5e7eb; border-radius: 6px; padding: 0 .3rem;}
/* ---- 見出し ---- */
.kbx-h {font-size: .96rem; font-weight: 800; margin: .7rem 0 .1rem; padding-bottom: .15rem; border-bottom: 2px solid #e5e7eb;}
/* ---- 待機・注意 ---- */
.kbx-banner {border-radius: 10px; padding: .6rem .75rem; margin: .4rem 0; font-size: .9rem; font-weight: 700;}
.kbx-banner.kbx-waitb {background: #f9fafb; color: #374151; border: 1px solid #e5e7eb;}
.kbx-banner.kbx-noticeb {background: #fffbeb; color: #92400e; border: 1px solid #fde68a;}
.kbx-banner.kbx-errorb {background: #fef2f2; color: #991b1b; border: 1px solid #fecaca;}
/* ---- タブ（上部固定のセグメント） ---- */
div[data-testid="stRadio"]:first-of-type > div[role="radiogroup"] {
  display: flex; gap: .3rem; background: #f3f4f6; border-radius: 10px; padding: .2rem;}
div[data-testid="stRadio"]:first-of-type > div[role="radiogroup"] > label {
  flex: 1 1 0; justify-content: center; margin: 0 !important; padding: .3rem .1rem; border-radius: 8px;
  font-weight: 700; font-size: .92rem;}
div[data-testid="stRadio"]:first-of-type > div[role="radiogroup"] > label:has(input:checked) {
  background: #ffffff; box-shadow: 0 1px 2px rgba(0,0,0,.08);}
div[data-testid="stRadio"]:first-of-type > div[role="radiogroup"] > label > div:first-child {display: none;}
/* ---- ボタン（レース選択のグリッド） ---- */
.stButton > button {width: 100%; border-radius: 9px; font-weight: 700; padding: .25rem .1rem; font-size: .86rem;
  min-height: 2.4rem; line-height: 1.15; border: 1px solid #e5e7eb; background: #fff; color: #111827;}
.stButton > button:hover {border-color: #1d4ed8; color: #1d4ed8;}
/* 横並び（st.columns）をスマホ幅でも縦積みにしない。1行4個のチップが収まるようにし、横スクロールは作らない */
[data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: .35rem !important;}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width: 0 !important; flex: 1 1 0 !important;}
[data-testid="stColumn"] [data-testid="stVerticalBlock"] {gap: .25rem !important;}
/* ショートカットから飛んだレースカードが上端で隠れないように（過剰な空白は作らない） */
.kbx-card, .kb-card {scroll-margin-top: .5rem;}
/* ---- 折りたたみ ---- */
[data-testid="stExpander"] {border: 1px solid #e5e7eb; border-radius: 10px; margin: .4rem 0;}
[data-testid="stExpander"] summary p {font-size: .84rem; font-weight: 700; color: #374151;}
/* ---- 撮影モードでは文字を少し大きく（スマホ画面録画で読めるように） ---- */
.kbx-film .kbx-nval {font-size: 1.36rem;}
.kbx-film .kbx-hname {font-size: 1.06rem;}
.kbx-film .kbx-note, .kbx-film .kbx-sub {font-size: .8rem;}
/* ---- OSダークモードでも白背景を保つ（撮影の見栄えを固定する） ---- */
@media (prefers-color-scheme: dark) {
  html, body, .stApp, [data-testid="stAppViewContainer"] {background: #ffffff !important; color: #111827 !important;}
  .kbx-card, .stButton > button {background: #fff !important; color: #111827 !important;}
}
</style>
"""


# ---------------------------------------------------------------------------------------------------------
# 撮影モード（内部情報の非表示）
# ---------------------------------------------------------------------------------------------------------


def is_filming(state: object) -> bool:
    """session_state 互換のオブジェクトから撮影モードを読む。"""
    try:
        return bool(state.get(FILMING_STATE_KEY, False))          # type: ignore[union-attr]
    except AttributeError:
        return False


def redact(text: object, *, filming: bool) -> str:
    """撮影モードのとき、パス・ユーザー名・長いハッシュ・鍵らしき文字列・モデル版スタンプを消す。"""
    value = "" if text is None else str(text)
    if not filming:
        return value
    for pattern in (_SECRETISH, _WINDOWS_PATH, _USER_DIR, _POSIX_PATH, _LONG_HEX, _MODEL_STAMP):
        value = pattern.sub(REDACTED, value)
    return value


def error_message(message: object, *, filming: bool) -> str:
    """撮影モードでは詳細エラーを出さない（内部例外・パスが映らないようにする）。"""
    if filming:
        return "データの読み込みに失敗しました（自動で再試行します）"
    return str(message)


def model_label(version: object, *, filming: bool, friendly: str) -> str:
    """撮影モードではモデル版の内部名を出さず、わかりやすい戦略名称だけを出す。"""
    if filming or not version:
        return friendly
    return f"{friendly}（{version}）"


# ---------------------------------------------------------------------------------------------------------
# グレード badge / データ鮮度
# ---------------------------------------------------------------------------------------------------------


def grade_label(grade_code: object) -> str:
    return GRADE_LABELS.get(str(grade_code or "").strip().upper(), "")


def grade_badge_html(grade_code: object) -> str:
    label = grade_label(grade_code)
    if not label:
        return ""
    css = "kbx-g1" if label in ("G1", "J・G1") else "kbx-g2" if label in ("G2", "J・G2") else "kbx-g3" if label in ("G3", "J・G3") else ""
    return f'<span class="kbx-badge {css}">{label}</span>'


@dataclass(frozen=True)
class Freshness:
    label: str          # 例: "12:42:18"
    state: str          # STATUS_OK / STATUS_WAIT / STATUS_STOP
    stale: bool

    @property
    def text(self) -> str:
        if self.state == STATUS_STOP:
            return "最終更新: まだありません"
        suffix = "（更新待ち）" if self.stale else ""
        return f"最終更新: {self.label}{suffix}"


def _parse(value: object) -> datetime | None:
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment


def freshness(last_update: object, now: datetime, *, stale_after_minutes: int = STALE_AFTER_MINUTES) -> Freshness:
    """古いデータを最新のように見せないための鮮度判定。"""
    moment = _parse(last_update)
    if moment is None:
        return Freshness("—", STATUS_STOP, True)
    if moment.tzinfo is None and now.tzinfo is not None:
        moment = moment.replace(tzinfo=now.tzinfo)
    stale = (now - moment) > timedelta(minutes=stale_after_minutes)
    return Freshness(f"{moment:%H:%M:%S}", STATUS_WAIT if stale else STATUS_OK, stale)


def pill_html(label: str, state: str) -> str:
    css = {STATUS_OK: "kbx-ok", STATUS_WAIT: "kbx-wait", STATUS_STOP: "kbx-stop"}.get(state, "kbx-stop")
    return f'<span class="kbx-pill {css}">{label}</span>'


# ---------------------------------------------------------------------------------------------------------
# システム状態（正常 / 更新待ち / 停止 だけ。例外や内部情報は出さない）
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StatusRow:
    name: str
    state: str
    detail: str = ""        # 撮影モードでも安全な短い説明（時刻など）だけ


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?", (name,)).fetchone() is not None


def _latest(conn: sqlite3.Connection, sql: str, params: tuple[object, ...] = ()) -> object:
    try:
        row = conn.execute(sql, params).fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def system_status(conn: sqlite3.Connection, race_date: str, now: datetime) -> list[StatusRow]:
    """WIN v8 / JV-Link / 馬連 / WIN5 の簡単な状態。古いDB（表が無い）でも落ちない。"""
    rows: list[StatusRow] = []

    # 単勝v8: その日の時点予測の最新保存時刻と、残っている枠
    win_state, win_detail = STATUS_STOP, "本日の保存なし"
    if _has_table(conn, "timepoint_predictions"):
        latest = _latest(conn, "SELECT MAX(predicted_at) FROM timepoint_predictions WHERE race_date = ?", (race_date,))
        pending = 0
        if _has_table(conn, "timepoint_runs"):
            pending = int(_latest(conn, "SELECT COUNT(*) FROM timepoint_runs r JOIN jv_races j ON j.race_id = r.race_id"
                                        " WHERE j.race_date = ? AND r.status NOT IN ('completed','missed')", (race_date,)) or 0)
        fresh = freshness(latest, now)
        if latest is None:
            win_state, win_detail = STATUS_STOP, "本日の保存なし"
        elif pending > 0:
            win_state, win_detail = STATUS_OK, f"処理中 {pending}枠 ・ {fresh.label}"
        else:
            win_state = STATUS_WAIT if fresh.stale else STATUS_OK
            win_detail = fresh.label
    rows.append(StatusRow("単勝 v8", win_state, win_detail))

    # JV-Link: 取得ログの最新（成功/該当なしは正常、errorは更新待ち扱いで詳細は出さない）
    jv_state, jv_detail = STATUS_STOP, "本日の取得なし"
    if _has_table(conn, "jv_fetch_log"):
        row = None
        try:
            row = conn.execute("SELECT status, started_at FROM jv_fetch_log ORDER BY fetch_id DESC LIMIT 1").fetchone()
        except sqlite3.Error:
            row = None
        if row:
            status, started = str(row[0] or ""), row[1]
            fresh = freshness(started, now, stale_after_minutes=30)
            if status == "error":
                jv_state, jv_detail = STATUS_WAIT, f"再試行待ち ・ {fresh.label}"
            elif fresh.state == STATUS_STOP:
                jv_state, jv_detail = STATUS_STOP, "本日の取得なし"
            else:
                jv_state, jv_detail = (STATUS_WAIT if fresh.stale else STATUS_OK), fresh.label
    rows.append(StatusRow("JV-Link", jv_state, jv_detail))

    # 馬連: その日の5分前記録
    um_state, um_detail = STATUS_STOP, "本日の記録なし"
    if _has_table(conn, "umaren_predictions"):
        latest = _latest(conn, "SELECT MAX(prediction_timestamp) FROM umaren_predictions WHERE race_date = ?", (race_date,))
        fresh = freshness(latest, now, stale_after_minutes=30)
        if fresh.state != STATUS_STOP:
            um_state, um_detail = (STATUS_WAIT if fresh.stale else STATUS_OK), fresh.label
    rows.append(StatusRow("馬連", um_state, um_detail))

    # WIN5: 朝の予測と11時スナップショット
    w5_state, w5_detail = STATUS_STOP, "本日は対象外"
    if _has_table(conn, "win5_predictions"):
        morning = _latest(conn, "SELECT MAX(predicted_at) FROM win5_predictions WHERE race_date = ?", (race_date,))
        snapshot = None
        if _has_table(conn, "win5_ev_auto_snapshots"):
            snapshot = _latest(conn, "SELECT MAX(decision_confirmed_at) FROM win5_ev_auto_snapshots WHERE race_date = ?", (race_date,))
        if morning and snapshot:
            w5_state, w5_detail = STATUS_OK, f"11時snapshot {freshness(snapshot, now, stale_after_minutes=24 * 60).label}"
        elif morning:
            w5_state, w5_detail = STATUS_WAIT, f"朝の予測のみ {freshness(morning, now, stale_after_minutes=24 * 60).label}"
    rows.append(StatusRow("WIN5", w5_state, w5_detail))
    return rows


def status_pills_html(rows: list[StatusRow]) -> str:
    return '<div class="kbx-pills">' + "".join(pill_html(f"{r.name} {r.state}", r.state) for r in rows) + "</div>"


# ---------------------------------------------------------------------------------------------------------
# ヘッダー・レースカード
# ---------------------------------------------------------------------------------------------------------


def home_header_html(*, race_date: str, venues: list[str], now: datetime, data_freshness: Freshness, fixed_clock: bool) -> str:
    weekday = "月火水木金土日"[datetime.fromisoformat(race_date).weekday()]
    clock = f"{now:%H:%M}" + ("（固定）" if fixed_clock else "")
    venue_text = " / ".join(venues) if venues else "開催情報の取得待ち"
    return (f'<div class="kbx-head"><div><div class="kbx-title">{race_date}（{weekday}）</div>'
            f'<div class="kbx-venues">{venue_text}</div></div>'
            f'<div class="kbx-clock">{clock}</div></div>'
            f'<div class="kbx-sub">{data_freshness.text}</div>')


RACE_JUMP_COLUMNS = 4       # スマホで自然に収まる列数（1行4個 × 3行で12R）


def race_jump_rows(races: list, columns: int = RACE_JUMP_COLUMNS) -> list[list]:
    """レースショートカットの並び。**race_number の整数昇順**に並べ、**行優先**で列数ごとに切る。

    列優先で並べると、スマホで列が縦積みになったときに 1R,7R,2R,8R… の順に見えてしまう。
    行優先にしておけば、段組みが崩れても読み順は 1R→12R のままになる。
    """
    ordered = sorted(races, key=lambda r: int(r.race_number))
    return [ordered[start:start + columns] for start in range(0, len(ordered), columns)]


def race_state(*, start_time: str, race_date: str, now: datetime, is_last: bool) -> str:
    """発走済 / 次走 / 最終 の視覚状態を決めるための素の状態（呼び出し側が「次走」を1つだけ付ける）。"""
    has_started = started(race_date, start_time, now)
    if has_started:
        return "発走済"
    return "最終" if is_last else "発走前"


def started(race_date: str, start_time: str, now: datetime) -> bool:
    text = (start_time or "").replace(":", "")
    if len(text) < 4 or not text[:4].isdigit():
        return False
    try:
        post = datetime.fromisoformat(f"{race_date}T{text[:2]}:{text[2:4]}:00").replace(tzinfo=now.tzinfo)
    except ValueError:
        return False
    return now >= post


def race_card_html(*, place_name: str, race_number: int, start_time: str, race_name: str, grade_code: object,
                   surface: str, distance_m: object, runners: object, state: str, next_up: bool,
                   extra_facts: list[str] | None = None) -> str:
    """HOME の今日のレースカード（競馬場・R・発走時刻・レース名・グレード・芝ダ・距離・頭数）。"""
    badge = grade_badge_html(grade_code)
    marks = []
    if next_up:
        marks.append('<span class="kbx-pill kbx-ok">次走</span>')
    if state == "発走済":
        marks.append('<span class="kbx-pill kbx-stop">発走済</span>')
    elif state == "最終":
        marks.append('<span class="kbx-pill kbx-wait">最終</span>')
    course = f"{surface}{int(distance_m)}m" if distance_m not in (None, "") and str(distance_m).isdigit() else (surface or "—")
    facts = [course, f"{runners}頭" if runners not in (None, "") else "頭数未確定", *(extra_facts or [])]
    dim = " kbx-dim" if state == "発走済" else ""
    return (f'<div class="kbx-card{dim}"><div class="kbx-rowtop"><span class="kbx-r">{place_name}{race_number}R</span>'
            f'<span class="kbx-time">{start_time}</span>{badge}{"".join(marks)}</div>'
            f'<div class="kbx-rname">{race_name}</div>'
            f'<div class="kbx-facts">' + "".join(f"<span>{f}</span>" for f in facts) + "</div></div>")


def odds_drift_html(current: object, projected: object) -> str:
    """例: 8.9 → 8.2 （-7.9%）。どちらか無ければ空文字。"""
    try:
        now_value, later = float(current), float(projected)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    if now_value <= 0 or later <= 0:
        return ""
    change = (later - now_value) / now_value * 100
    css = "kbx-down" if change < -0.05 else "kbx-up" if change > 0.05 else ""
    return (f'<span class="kbx-drift">{now_value:.1f} → {later:.1f} '
            f'<span class="{css}">{change:+.1f}%</span></span>')


def number_html(label: str, value: str, *, mid: bool = False) -> str:
    size = " kbx-mid" if mid else ""
    return f'<div class="kbx-num"><span class="kbx-nlab">{label}</span><span class="kbx-nval{size}">{value}</span></div>'
