"""スマホ閲覧画面（Streamlit・日本語・読取り専用）。

画面に出すのは LightGBM の時点予測（発走30分前・20分前・10分前・5分前に保存したスナップショット）だけ。
5分前が最終予測。5分前が保存されていないレースは、発走に最も近い保存済みの時点を最終予測として出す（保存値は変えない）。
旧モデル（v1 ロジスティック回帰・v2 HGB）の予測・比較は画面から外した。コード・モデルファイル・
過去の評価（production_*・forward_*・models/）は消していない（画面に出さないだけ）。

起動は python -m keiba_ai.dashboard.server start（127.0.0.1:8501 だけで待ち受ける）。この画面からは
DB の更新・削除、予測の実行、JV-Link の取得を一切しない。

設定（環境変数。無ければ既定）:
- KEIBA_DASHBOARD_DB: 読むDB（既定: <プロジェクト>/data/processed/keiba.db）
- KEIBA_DASHBOARD_PRODUCTION_CONFIG: 本番モデル設定（既定: <プロジェクト>/config/production_model.json）
- KEIBA_DASHBOARD_NOW: 表示の基準時刻を固定する（テスト・デモ用。画面に固定中と表示する）
- KEIBA_DASHBOARD_REFRESH_SECONDS: 自動更新の間隔（既定 30 秒）
- KEIBA_DASHBOARD_FORWARD_DIR: 旧モデルの登録の場所（読取り処理が使うだけで、画面には出さない）
"""

from __future__ import annotations

import html
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import streamlit as st

from keiba_ai.dashboard import ev_view, mobile_ui, umaren_view, views, win5_generate, win5_view
from keiba_ai.dashboard.demo import DEMO_TABLE
from keiba_ai.dashboard.readonly_db import DatabaseNotFound, is_lock_error, read_with_retry
from keiba_ai.expected_value import JST
from keiba_ai.primary_ev import PrimaryEv
from keiba_ai import win5_ev
from keiba_ai.win5 import POINT_CHOICES, Win5Plan

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LIST = "__list__"
DEFAULT_REFRESH_SECONDS = 30
TAB_WIN = "単勝予測"
TAB_WIN5 = "WIN5"
TAB_UMAREN = "馬連（研究）"
TABS: tuple[str, ...] = (TAB_WIN, TAB_WIN5, TAB_UMAREN)
MARKS: tuple[str, ...] = ("◎", "○", "▲", "△")
WIN5_PROBABILITY_MODE = "勝率重視"
WIN5_EV_MODE = "期待値重視"
WIN5_MODES: tuple[str, ...] = (WIN5_PROBABILITY_MODE, WIN5_EV_MODE)
WIN5_EV_NOTE = ("「期待値」は単勝オッズ基準の参考値です（WIN5 そのものの期待値ではありません）。"
                "朝のAI勝率はそのままに、現在の単勝オッズを合わせて買い目を組み替えたものです。")

MODEL_BANNER = "LightGBM・発走30分前/20分前/10分前/5分前の時点予測"
EV_DEFINITION = ("EV_current = AI勝率 × その時点の単勝オッズ・EV_projected = AI勝率 × 予測最終オッズ。"
                 "※発走前のオッズは最終オッズではありません。この画面から投票はできません。")
TRACK_NOTE = "上の欄は現在までに取得した発表です。レースごとの馬場は一覧の「馬場」に出します。"
CARD_TITLE = "出馬表（馬番・枠・騎手・単勝オッズ）"

CSS = """
<style>
.block-container {padding-top: 1.2rem; padding-left: 1rem; padding-right: 1rem; max-width: 760px;}
.kb-title {font-size: 1.35rem; font-weight: 700; margin: 0 0 .2rem 0;}
.kb-sub {font-size: .8rem; color: #666; overflow-wrap: anywhere;}
.kb-banner {border-radius: .5rem; padding: .6rem .8rem; margin: .4rem 0; font-weight: 700; overflow-wrap: anywhere;}
.kb-demo {background: #fff3cd; color: #664d03; border: 2px solid #ffb300; font-size: 1.1rem;}
.kb-clock {background: #e7f1ff; color: #084298; border: 1px solid #9ec5fe;}
.kb-wait {background: #f1f3f5; color: #343a40; border: 2px solid #adb5bd; font-size: 1.3rem; text-align: center;}
.kb-notice {background: #fff8e1; color: #5f4b00; border: 1px solid #ffe082; font-size: 1rem;}
.kb-error {background: #fdecea; color: #842029; border: 1px solid #f5c2c7; font-weight: 600;}
.kb-course {font-size: 1.1rem; font-weight: 700; margin: .8rem 0 .2rem 0; border-bottom: 2px solid #ccc;}
.kb-card {border: 1px solid #ddd; border-radius: .5rem; padding: .45rem .6rem; margin: .3rem 0; overflow-wrap: anywhere;}
.kb-row1 {font-size: 1rem; font-weight: 700;}
.kb-meta {font-size: .88rem; line-height: 1.5; display: flex; flex-wrap: wrap; gap: .1rem .8rem;}
.kb-status {display: inline-block; font-size: .8rem; padding: 0 .4rem; border-radius: .3rem; background: #e9ecef; margin-left: .3rem;}
.kb-horse {border: 1px solid #ddd; border-radius: .5rem; padding: .45rem .6rem; margin: .3rem 0; overflow-wrap: anywhere;}
.kb-scr {opacity: .6;}
.kb-num {display: inline-block; min-width: 1.8rem; text-align: center; font-weight: 700; font-size: 1.1rem; border: 1px solid #333; border-radius: .3rem; margin-right: .3rem;}
.kb-name {font-weight: 700; font-size: 1rem;}
.kb-badge {display: inline-block; font-size: .8rem; font-weight: 700; color: #fff; background: #d9480f; border-radius: .3rem; padding: 0 .4rem; margin-left: .3rem;}
.kb-values {font-size: .95rem; display: flex; flex-wrap: wrap; gap: .1rem .9rem; margin-top: .15rem;}
.kb-values b {font-size: 1.05rem;}
.kb-small {font-size: .78rem; color: #666;}
.kb-track {font-size: .9rem; line-height: 1.5; overflow-wrap: anywhere;}
.kb-model {background: #ede7f6; color: #4527a0; border: 2px solid #7e57c2; font-size: 1.15rem; text-align: center;}
.kb-tp {font-weight: 700; color: #1565c0;}
.kb-tpbox {border: 2px solid #1565c0; border-radius: .6rem; padding: .5rem .7rem; margin: .5rem 0; overflow-wrap: anywhere;}
.kb-tptitle {font-size: 1.05rem; font-weight: 700; color: #0d47a1;}
.kb-tpcard {border: 1px solid #90caf9; border-radius: .5rem; padding: .4rem .6rem; margin: .25rem 0; overflow-wrap: anywhere;}
.kb-tptop {border: 3px solid #1565c0; background: #e3f2fd;}
@media (prefers-color-scheme: dark) {
  .kb-card, .kb-horse {border-color: #555;}
  .kb-status {background: #333;}
  .kb-sub, .kb-small {color: #aaa;}
  .kb-tptop {background: #0d2744;}
  .kb-tptitle {color: #90caf9;}
  .kb-model {background: #2a1f4a; color: #d1c4e9;}
}
</style>
"""


@dataclass(frozen=True)
class Settings:
    db_path: Path
    config_path: Path
    fixed_now: datetime | None
    refresh_seconds: int
    forward_dir: Path


def load_settings() -> Settings:
    env = os.environ
    fixed = env.get("KEIBA_DASHBOARD_NOW")
    moment = datetime.fromisoformat(fixed) if fixed else None
    if moment is not None and moment.tzinfo is None:
        moment = moment.replace(tzinfo=JST)
    return Settings(
        db_path=Path(env.get("KEIBA_DASHBOARD_DB") or PROJECT_ROOT / "data" / "processed" / "keiba.db"),
        config_path=Path(env.get("KEIBA_DASHBOARD_PRODUCTION_CONFIG") or PROJECT_ROOT / "config" / "production_model.json"),
        fixed_now=moment,
        refresh_seconds=int(env.get("KEIBA_DASHBOARD_REFRESH_SECONDS") or DEFAULT_REFRESH_SECONDS),
        forward_dir=Path(env.get("KEIBA_DASHBOARD_FORWARD_DIR") or PROJECT_ROOT / "models" / "v2" / "forward-2026"),
    )


@dataclass
class Loaded:
    day: views.DayView
    detail: views.RaceDetail | None
    is_demo: bool
    now: datetime
    timepoint: views.TimepointView | None = None  # 詳細画面のレースの v5 時点予測（保存済み）
    win5: win5_view.Win5View | None = None  # その日の WIN5 の買い目（保存済みスナップショット）
    win5_races: list[win5_view.Win5Race] = field(default_factory=list)  # その日の WIN5 対象5レース（発走前かの判定用）
    primary: PrimaryEv | None = None  # 主に使う期待値の設定（config/primary_ev.json）
    win5_odds: dict[str, win5_ev.CurrentOdds] = field(default_factory=dict)  # WIN5 対象レースの最新単勝オッズ（保存済み）
    win5_ev_snapshot: win5_view.Win5EvSnapshot | None = None  # 11時前後に確定した期待値重視スナップショット（後から上書きしない）


def e(value: object) -> str:
    return html.escape("" if value is None else str(value))


def load(settings: Settings, race_date: str | None, race_key: str | None) -> Loaded:
    now = settings.fixed_now or datetime.now(JST)
    # 旧モデルの識別子は views の読取り処理が受け取る決まりなので読むだけ。画面には一切出さない。
    model = views.display_model(settings.forward_dir)
    comparison = views.production_model(settings.config_path)

    def reader(conn: sqlite3.Connection) -> Loaded:
        is_demo = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (DEMO_TABLE,)).fetchone() is not None
        day = views.day_view(conn, race_date=race_date, now=now, model=model, comparison=comparison)
        keys = {r.race_key for c in day.courses for r in c.races}
        detail = views.race_detail(conn, race_key=race_key, now=now, model=model, comparison=comparison) if race_key in keys else None
        timepoint = None
        if detail is not None and detail.race is not None:
            timepoint = views.timepoint_view(conn, detail.race.race_id, race_date=detail.race.race_date,
                                             start_time=detail.race.start_time.replace(":", ""), now=now)
        win5 = win5_view.win5_view(conn, day.race_date)
        return Loaded(day, detail, is_demo, now, timepoint, win5, win5_view.win5_races(conn, day.race_date),
                      ev_view.current(), win5_view.current_odds(conn, win5), win5_view.ev_auto_snapshot(conn, day.race_date))

    return read_with_retry(settings.db_path, reader)


def open_race(race_key: str) -> None:
    st.session_state["race"] = race_key


def show_list() -> None:
    st.session_state["race"] = LIST


def failure_message(error: BaseException) -> str:
    if isinstance(error, DatabaseNotFound):
        return f"データベースが見つかりません（{error}）"
    if is_lock_error(error):
        return "データベースが取込み中で使用中でした（少し待って再試行しましたが読めませんでした）"
    return f"データベースを読めませんでした（{type(error).__name__}: {error}）"


def main() -> None:
    st.set_page_config(page_title="競馬AI 勝率ビューア", page_icon="🏇", layout="centered", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(mobile_ui.CSS.strip(), unsafe_allow_html=True)
    settings = load_settings()
    st.markdown('<div class="kb-title">競馬AI 勝率ビューア（閲覧専用）</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="kb-banner kb-model">{e(MODEL_BANNER)}</div>', unsafe_allow_html=True)

    @st.fragment(run_every=settings.refresh_seconds)
    def live() -> None:
        render_live(settings)

    live()


def render_live(settings: Settings) -> None:
    state = st.session_state
    selection = (state.get("date"), state.get("race", LIST))
    left, right = st.columns([1, 1])
    with left:
        st.button("今すぐ更新", key="refresh", help="DBを読み直します（取得や予測はしません）")
    with right:
        st.toggle("撮影モード", key=mobile_ui.FILMING_STATE_KEY, help=mobile_ui.FILMING_HELP)
    wall = datetime.now(JST)
    loaded: Loaded | None = None
    try:
        race = selection[1] if selection[1] != LIST else None
        loaded = load(settings, selection[0], race)
        state["last_ok"] = {"selection": selection, "data": loaded, "at": wall}
        state["last_error"] = None
    except Exception as error:  # 失敗しても例外画面にせず、前回の表示を続ける
        state["last_error"] = {"at": wall, "message": failure_message(error)}
        previous = state.get("last_ok")
        if previous and previous["selection"][1] == selection[1] and selection[0] in (None, previous["data"].day.race_date):
            loaded = previous["data"]
    render_status(settings.refresh_seconds, kept=loaded is not None)
    if loaded is None:
        return
    render_home_header(loaded, settings)
    render_system_status(settings, loaded)
    render_banners(loaded, settings)
    render_controls(loaded)
    if state.get("tab", TAB_WIN) == TAB_WIN5:
        render_win5(loaded)
    elif state.get("tab", TAB_WIN) == TAB_UMAREN:
        render_umaren(settings, loaded)
    elif loaded.detail is not None and state.get("race", LIST) != LIST:
        render_detail(loaded)
    else:
        render_day(loaded)


def render_umaren(settings: Settings, loaded: Loaded) -> None:
    """馬連タブ（研究表示のみ）。保存済みの umaren_predictions を読むだけ。単勝・WIN5 の表示・処理には関わらない。"""
    state = st.session_state
    st.markdown(umaren_view.CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="kb-umbanner">{e(umaren_view.NOTICE)}</div>', unsafe_allow_html=True)
    day = loaded.day.race_date
    try:
        view = read_with_retry(settings.db_path, lambda conn: umaren_view.umaren_view(conn, day))
    except Exception as error:  # 馬連の読み込みに失敗しても、単勝など他の画面には影響させない
        st.markdown(f'<div class="kb-banner kb-error">馬連の表示を読めませんでした: {e(failure_message(error))}</div>', unsafe_allow_html=True)
        return
    if view.empty:
        st.markdown(f'<div class="kb-banner kb-wait">{e(umaren_view.EMPTY_MESSAGE)}</div>', unsafe_allow_html=True)
        st.markdown('<div class="kb-umnote">5分前の予測が保存されたレースから表示されます（開催日の朝に馬連の記録を開始してください）。</div>',
                    unsafe_allow_html=True)
        return
    render_umaren_primary(view)
    if state.get("umaren_model") not in view.versions:
        state["umaren_model"] = view.versions[0]              # 初期表示は B（無ければ A）
    if state.get("umaren_rank_mode") not in umaren_view.RANK_MODES:
        state["umaren_rank_mode"] = umaren_view.RANK_EV        # 初期表示は期待値順
    research = st.expander("詳細（研究用・版の比較。実戦の買い目は上の PROJECTED-V3 です）")
    with research:
        st.radio("版", view.versions, key="umaren_model", horizontal=True, format_func=lambda v: umaren_view.LABELS[v])
    version = state["umaren_model"]
    # 「期待値順」の意味は版で違う（Bは予測EV降順・Aは現在EV降順の研究比較）。混同しないよう、選択肢の文言も版に合わせて変える
    with research:
        st.radio("並び順", umaren_view.RANK_MODES, key="umaren_rank_mode", horizontal=True,
                 format_func=lambda m: umaren_view.rank_mode_label(m, version))
        top_n = int(st.selectbox("上位の組数", umaren_view.TOP_CHOICES, key="umaren_top", index=1,
                                 format_func=lambda n: f"上位{n}組"))
    mode = state["umaren_rank_mode"]
    with research:
        version_note = "" if mobile_ui.is_filming(st.session_state) else f" ・ 保存名 {e(version)}"
        st.markdown(f'<div class="kb-umnote">{e(umaren_view.DESCRIPTIONS[version])}{version_note} ・ '
                    f'並び順: {e(umaren_view.rank_mode_label(mode, version))}</div>', unsafe_allow_html=True)
        st.markdown('<div class="kb-umnote"><b>主軸</b>＝AI的中確率 × 予測最終オッズ ＋ 予測EV（EV_projected = AI的中確率 × 予測最終オッズ）。'
                    '<b>参考</b>＝5分前現在オッズ・現在EV（EV_current = AI的中確率 × 5分前オッズ）・市場確率・edge。'
                    'A には predicted_final_odds・EV_projected が無いため、予測最終オッズ・予測EV は必ず「--」になります'
                    '（現在オッズへは自動で置き換えません）。発走前のオッズは確定オッズではありません。</div>', unsafe_allow_html=True)
        shown = 0
        for race in view.races:
            pairs = race.pairs.get(version)
            if not pairs:
                continue
            shown += 1
            st.markdown(umaren_view.race_heading(race), unsafe_allow_html=True)
            for pair in umaren_view.select_top(pairs, mode, top_n):
                st.markdown(umaren_view.pair_card(pair, mode), unsafe_allow_html=True)
        if not shown:
            st.markdown(f'<div class="kb-umnote">この版（{e(umaren_view.LABELS[version])}）の記録があるレースはまだありません。</div>',
                        unsafe_allow_html=True)


def render_umaren_primary(view: umaren_view.UmarenView) -> None:
    """明日の実戦で使う馬連 primary（PROJECTED-V3。2026-09-26に freeze）だけを大きく出す。

    研究で不採用になった仕組み（Kelly・chaos filter・preset・EV ceiling・脚質補正・Top2 residual）は
    選択肢としても出さない。
    """
    st.markdown(f'<div class="kbx-h">実戦の買い目（{e(umaren_view.PRIMARY_STRATEGY_NAME)}）</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="kbx-note">{e(umaren_view.PRIMARY_SUMMARY)}</div>', unsafe_allow_html=True)
    any_race = False
    for race in view.races:
        pairs = race.pairs.get(umaren_view.PRIMARY_MODEL)
        if not pairs:
            continue
        any_race = True
        selected = umaren_view.select_primary(pairs)
        st.markdown(umaren_view.race_heading(race), unsafe_allow_html=True)
        if not selected:
            st.markdown(f'<div class="kbx-banner kbx-waitb">{e(umaren_view.PRIMARY_EMPTY)}</div>', unsafe_allow_html=True)
            continue
        for rank, pair in enumerate(selected, start=1):
            st.markdown(umaren_view.primary_card(pair, rank), unsafe_allow_html=True)
        st.markdown(umaren_view.primary_tickets(selected), unsafe_allow_html=True)
    if not any_race:
        st.markdown(f'<div class="kbx-banner kbx-waitb">{e(umaren_view.PRIMARY_WAITING)}</div>', unsafe_allow_html=True)


def render_status(refresh_seconds: int, *, kept: bool) -> None:
    filming = mobile_ui.is_filming(st.session_state)
    ok = st.session_state.get("last_ok")
    error = st.session_state.get("last_error")
    parts = [f"最終更新（成功）: {ok['at']:%H:%M:%S}" if ok else "最終更新（成功）: まだありません"]
    st.markdown(f'<div class="kb-sub">{e(" ・ ".join(parts))} ・ {refresh_seconds}秒ごとに自動で読み直します</div>', unsafe_allow_html=True)
    if error:
        keep = "前回の表示を続けています。" if kept else ""
        st.markdown(
            f'<div class="kb-banner kb-error">更新に失敗しました（{error["at"]:%H:%M:%S}）: '
            f'{e(mobile_ui.error_message(error["message"], filming=filming))} {keep}</div>',
            unsafe_allow_html=True,
        )


def render_home_header(loaded: Loaded, settings: Settings) -> None:
    """最初に見る情報（日付・開催場・現在時刻・データ最終更新）。"""
    day = loaded.day
    venues = [c.place_name for c in day.courses]
    fresh = mobile_ui.freshness(day.last_data_update, loaded.now)
    st.markdown(mobile_ui.home_header_html(race_date=day.race_date, venues=venues, now=loaded.now,
                                           data_freshness=fresh, fixed_clock=settings.fixed_now is not None),
                unsafe_allow_html=True)


def render_system_status(settings: Settings, loaded: Loaded) -> None:
    """単勝v8 / JV-Link / 馬連 / WIN5 の状態を「正常・更新待ち・停止」だけで出す（内部エラーは出さない）。"""
    day = loaded.day.race_date
    try:
        rows = read_with_retry(settings.db_path, lambda conn: mobile_ui.system_status(conn, day, loaded.now))
    except Exception:  # 状態表示が読めなくても本体の表示は続ける
        return
    st.markdown(mobile_ui.status_pills_html(rows), unsafe_allow_html=True)
    if not mobile_ui.is_filming(st.session_state):
        with st.expander("システム状態の詳細"):
            for row in rows:
                st.markdown(f'<div class="kbx-note">{e(row.name)}: {e(row.state)}'
                            f'{("・" + e(row.detail)) if row.detail else ""}</div>', unsafe_allow_html=True)


def render_banners(loaded: Loaded, settings: Settings) -> None:
    if loaded.is_demo:
        st.markdown('<div class="kb-banner kb-demo">デモ用の架空データです（実在のレース・馬・オッズではありません）</div>', unsafe_allow_html=True)
    if settings.fixed_now is not None:
        st.markdown(
            f'<div class="kb-banner kb-clock">表示の基準時刻を固定しています（テスト・デモ用）: {settings.fixed_now:%Y-%m-%d %H:%M}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="kb-sub">データの最終取得: {e(views.time_label(loaded.day.last_data_update))}</div>', unsafe_allow_html=True)


def render_controls(loaded: Loaded) -> None:
    state = st.session_state
    day = loaded.day
    if state.get("date") not in day.dates:
        state["date"] = day.race_date
    st.radio("表示", TABS, key="tab", horizontal=True, label_visibility="collapsed")
    st.selectbox("対象日", day.dates, key="date", format_func=_date_label, on_change=show_list)


def _date_label(value: str) -> str:
    moment = datetime.fromisoformat(value)
    return f"{moment:%Y-%m-%d}（{'月火水木金土日'[moment.weekday()]}）"


def render_day(loaded: Loaded) -> None:
    day = loaded.day
    if day.waiting:
        st.markdown(f'<div class="kb-banner kb-wait">{e(day.waiting)}</div>', unsafe_allow_html=True)
        st.markdown('<div class="kb-small">この日の出馬表はまだ保存されていません。出馬表の取得（fetch-week など）はPCのコマンドで行います。</div>',
                    unsafe_allow_html=True)
        return
    next_key = _next_race_key(day, loaded.now)
    for course in day.courses:
        st.markdown(f'<div class="kb-course kbx-h">{e(course.place_name)}</div>', unsafe_allow_html=True)
        render_race_jump(course, next_key, loaded.now)
        for r in course.races:
            distance = f"{r.surface}{r.distance_m}m" if r.distance_m else r.surface
            scratched = f'<div class="kb-meta">取消・除外: {e("、".join(r.scratched))}</div>' if r.scratched else ""
            exclusion = f'<span>予測 対象外（{e(r.exclusion)}）</span>' if r.exclusion else ""
            timepoint = (f'<div class="kb-meta"><span class="kb-tp">{e(r.timepoint)}</span>'
                         f'{f"<span>{e(r.timepoint_top)}</span>" if r.timepoint_top else ""}</div>') if r.timepoint else ""
            badge = mobile_ui.grade_badge_html(r.grade_code)
            last_number = max(x.race_number for x in course.races)
            state = mobile_ui.race_state(start_time=r.start_time, race_date=r.race_date, now=loaded.now,
                                         is_last=(r.race_number == last_number))
            marks = ('<span class="kbx-pill kbx-ok">次走</span>' if r.race_key == next_key else "") + (
                '<span class="kbx-pill kbx-stop">発走済</span>' if state == "発走済"
                else '<span class="kbx-pill kbx-wait">最終</span>' if state == "最終" else "")
            st.markdown(
                f'<div class="kb-card kbx-card{" kbx-dim" if state == "発走済" else ""}">'
                f'<div class="kb-row1 kbx-rowtop">{r.race_number}R {e(r.start_time)} {e(distance)} {e(r.race_name)}'
                f'{badge}{marks}<span class="kb-status">{e(r.status)}</span></div>'
                f'<div class="kb-meta"><span>頭数 {e(r.runners_label)}</span>'
                f'<span>オッズ {e(r.odds_label)}</span><span>馬場 {e(r.track_label)}</span>'
                f'<span>更新 {e(views.time_label(r.updated_at, base_date=r.race_date))}</span>{exclusion}</div>'
                f'{scratched}{timepoint}</div>',
                unsafe_allow_html=True,
            )
            st.button(f"{course.place_name}{r.race_number}R の予測を見る", key=f"open-{r.race_key}",
                      on_click=open_race, args=(r.race_key,))
    render_track(day.track, day.race_date)
    if not mobile_ui.is_filming(st.session_state):     # 撮影モードでは研究用のバックテスト表示を出さない
        render_strategies()


def _next_race_key(day: views.DayView, now: datetime) -> str | None:
    """まだ発走していない最初のレース（次走）の race_key。"""
    upcoming = sorted((r.start_time, r.race_key) for c in day.courses for r in c.races
                      if r.start_time != "未定" and not mobile_ui.started(r.race_date, r.start_time, now))
    return upcoming[0][1] if upcoming else None


def render_race_jump(course: views.CourseView, next_key: str | None, now: datetime) -> None:
    """開催場ごとに 1R〜12R をコンパクトなチップで並べる（発走済は印を変える・次走に矢印）。

    並び順は `mobile_ui.race_jump_rows`（race_number の整数昇順・行優先）に任せる。
    状態の印・help・遷移先はすべて同じ RaceSummary から作るので、並べ替えで race と status がずれない。
    """
    for row in mobile_ui.race_jump_rows(course.races):
        columns = st.columns(mobile_ui.RACE_JUMP_COLUMNS)
        for column, r in zip(columns, row, strict=False):      # 端数の行は余った列を空けておく
            started = mobile_ui.started(r.race_date, r.start_time, now)
            label = f"{r.race_number}R" + ("・" if started else "▶" if r.race_key == next_key else "")
            with column:
                st.button(label, key=f"jump-{r.race_key}", on_click=open_race, args=(r.race_key,),
                          help=f"{course.place_name}{r.race_number}R {r.start_time}")


STRATEGY_PERIODS = (("valid2024", "2024年（検証）"), ("test2025", "2025年（参考）"), ("test2026", "2026年（参考・未使用期間）"))
STRATEGY_KINDS = (("EV_projected", "最終期待値（予測最終オッズ）"), ("EV_current", "10分前オッズ基準"))


def render_strategies() -> None:
    """evaluate-v5（無ければ v4）のバックテストの成績。参考表示で、購入ルールではない。"""
    v5 = views.v5_evaluation_summary(PROJECT_ROOT / "models" / "lgbm" / "evaluations")
    if v5:
        render_v5_evaluation(v5)
        return
    summary = views.strategy_summary(PROJECT_ROOT / "models" / "lgbm" / "evaluations")
    if not summary:
        return
    with st.expander("戦略別の成績（バックテスト・参考。購入ルールではありません）"):
        st.markdown(f'<div class="kb-small">EV1位を1頭だけ、EVが閾値以上のレースだけ購入（1点100円・実払戻）。'
                    f'閾値の採否は2022〜2024年の検証だけで判断します。{e(summary["file"])}</div>', unsafe_allow_html=True)
        strategies = summary["ev_strategies"]
        for period, period_label in STRATEGY_PERIODS:
            for kind, kind_label in STRATEGY_KINDS:
                rows = (strategies.get(period) or {}).get(kind) or []
                if not rows:
                    continue
                lines = "".join(
                    f'<div>{e(r["strategy"])}: 購入 {r["bet_races"]:,}/{r["races"]:,}（{(r["bet_rate"] or 0) * 100:.0f}%）・'
                    f'的中率 {(r["hit_rate"] or 0) * 100:.1f}%・回収率 {(r["recovery_rate_pct"] or 0):.1f}%'
                    f'{"・サンプル不足" if r.get("small_sample") else ""}</div>' for r in rows)
                st.markdown(f'<div class="kb-tpcard"><div class="kb-name">{e(period_label)}・{e(kind_label)}</div>'
                            f'<div class="kb-small">{lines}</div></div>', unsafe_allow_html=True)


V5_KINDS = (("EV_current", "EV_current（10分前オッズ）"), ("EV_projected", "EV_projected（予測最終オッズ）"),
            ("EV_conservative", "EV_conservative（保守的な予測）"), ("ratio_only", "AI・市場比のみ"), ("ev_plus_ratio", "EV＋AI・市場比"))


def render_v5_evaluation(summary: dict[str, object]) -> None:
    """v5 の評価（2022〜2024年は年ごとの検証、2025・2026年は参考）。戦略・AI・市場比の帯ごとの成績。"""
    years = summary["years"]  # type: ignore[index]
    with st.expander("評価（バックテスト。購入ルールではありません）"):
        st.markdown(f'<div class="kb-small">1レース最大1頭・1点100円・実払戻。数値は 2022 / 2023 / 2024年（検証）の回収率と購入数。'
                    f'採否は3年すべてで基準を上回り3年で300点以上のときだけ: {e(summary["decision"])}。{e(summary["file"])}</div>',
                    unsafe_allow_html=True)
        for kind, label in V5_KINDS:
            rows = years[0]["strategies"].get(kind) or []  # type: ignore[index]
            lines = []
            for i, row in enumerate(rows):
                per_year = [y["strategies"][kind][i] for y in years]  # type: ignore[index]
                cells = " / ".join(f'{(r["recovery_rate_pct"] or 0):.0f}%（{r["bet_races"]}）' for r in per_year)
                lines.append(f'<div>{e(row["strategy"])}: {e(cells)}</div>')
            st.markdown(f'<div class="kb-tpcard"><div class="kb-name">{e(label)}</div><div class="kb-small">{"".join(lines)}</div></div>',
                        unsafe_allow_html=True)
        bands = years[-1]["divergence"]["ratio"]  # type: ignore[index]
        lines = "".join(
            f'<div>{e(b["band"])}: {b["rows"]:,}頭・AI {b.get("mean_ai_p", 0) * 100:.1f}%・市場 {b.get("mean_market_p", 0) * 100:.1f}%・'
            f'実際 {b.get("actual_win_rate", 0) * 100:.1f}%・回収率 {b.get("recovery_rate_pct", 0):.0f}%</div>' for b in bands if b["rows"])
        st.markdown(f'<div class="kb-tpcard"><div class="kb-name">AI・市場比の帯（2024年・検証）</div><div class="kb-small">{lines}</div></div>',
                    unsafe_allow_html=True)


# ---- WIN5（保存済みの買い目。上限点数を変えたらAI勝率から計算し直す。投票はできない） ---------------------------------


def _post_time(value: str) -> str:
    """保存されている発走時刻（HHMM または ISO 8601）を「HH:MM」にする。"""
    text = "" if value is None else str(value)
    return views.start_time_label(text) if len(text) == 4 and text.isdigit() else views.time_label(text)


def render_win5(loaded: Loaded) -> None:
    view = loaded.win5
    race_date = loaded.day.race_date
    st.markdown(f'<div class="kb-course">WIN5 {e(race_date)}</div>', unsafe_allow_html=True)
    if st.session_state.get("win5_points") not in POINT_CHOICES:
        st.session_state["win5_points"] = win5_view.DEFAULT_POINTS  # 既定は32点（保存時の上限ではない）
    snapshot = loaded.win5_ev_snapshot
    if snapshot is not None:        # 11時前後に確定した自動スナップショットが primary
        render_win5_snapshot_primary(snapshot, race_date)
    points = int(st.selectbox("買い目上限（点）", POINT_CHOICES, key="win5_points", format_func=lambda n: f"{n}点"))
    saved = view is not None and view.available
    if saved:
        assert view is not None
        info = [f"予想作成時刻 {e(views.time_label(view.predicted_at, base_date=view.race_date))}",
                e(mobile_ui.model_label(view.model_version, filming=mobile_ui.is_filming(st.session_state),
                                        friendly="モデル WIN5 Early")),
                f"保存時 上限{e(view.saved_max_points)}点・{e(view.saved_total_points)}点"]
        st.markdown('<div class="kb-meta">' + "".join(f"<span>{i}</span>" for i in info) + "</div>", unsafe_allow_html=True)
    render_win5_generate(loaded, points, saved=saved)
    if not saved:
        st.markdown(f'<div class="kb-banner kb-wait">{e(win5_view.WAITING_WIN5)}</div>', unsafe_allow_html=True)
        message = (view.message if view is not None else None) or ""
        targets = "／".join(f"Leg{r.leg} {r.place_name}{r.race_number}R {_post_time(r.post_time)}" for r in loaded.win5_races)
        st.markdown(f'<div class="kb-small">{e(message)}</div>'
                    + (f'<div class="kb-small">対象レース: {e(targets)}</div>' if targets else ""), unsafe_allow_html=True)
        return
    assert view is not None
    if st.session_state.get("win5_mode") not in WIN5_MODES:
        # 11時スナップショットができている（＝現在オッズが揃った）日は、既定を期待値重視にする
        st.session_state["win5_mode"] = WIN5_EV_MODE if loaded.win5_ev_snapshot is not None else WIN5_PROBABILITY_MODE
    mode = st.radio("モード", WIN5_MODES, key="win5_mode", horizontal=True,
                    help="勝率重視は朝の予測のまま。期待値重視は現在の単勝オッズを合わせて組み替えます。")
    render_win5_result(view)
    if mode == WIN5_EV_MODE:
        render_win5_ev(loaded, view, points)
        return
    st.markdown(f'<div class="kb-small">{e(win5_view.PLAN_NOTE)}</div>', unsafe_allow_html=True)
    auto = win5_view.auto_plan(view, points)
    recommended = {leg.leg: list(leg.horse_numbers) for leg in auto.legs}
    selection: list[list[str]] = []
    for leg in view.legs:
        key = f"win5-{view.prediction_id}-{points}-{leg.leg}"
        render_win5_leg(leg, list(st.session_state.get(key, recommended[leg.leg])))
        labels = {h.horse_number: f"{h.horse_number} {h.horse_name}（AI勝率 {h.win_probability * 100:.1f}%）" for h in leg.horses}
        selection.append(st.multiselect(f"{leg.title} の買い目を選び直す", [h.horse_number for h in leg.horses],
                                        default=recommended[leg.leg], key=key,
                                        format_func=lambda number, labels=labels: labels.get(number, number)))
    render_win5_total(view, selection, points, auto)
    render_win5_points(view)


def render_win5_snapshot_primary(snapshot: win5_view.Win5EvSnapshot, race_date: str) -> None:
    """11時前後に自動確定した期待値重視スナップショット（後から上書きしない）。

    AI予測時刻・オッズ取得時刻・WIN5判断確定時刻を**別々に**出す（要件11）。点数と100円換算金額は大きく出す。
    """
    st.markdown('<div class="kbx-h">11時スナップショット（期待値重視・確定）</div>', unsafe_allow_html=True)
    times = [("AI予測", snapshot.ai_predicted_at), ("オッズ", snapshot.odds_acquired_at),
             ("判断snapshot", snapshot.decision_confirmed_at)]
    cells = "".join(f'<div class="kbx-num"><span class="kbx-nlab">{e(label)}</span>'
                    f'<span class="kbx-nval kbx-mid">{e(views.time_label(value, base_date=race_date))}</span></div>'
                    for label, value in times)
    st.markdown(f'<div class="kbx-card"><div class="kbx-nums">{cells}</div>'
                f'<div class="kbx-total">'
                f'<div class="kbx-num"><span class="kbx-nlab">点数</span>'
                f'<span class="kbx-nval">{snapshot.total_points}点</span></div>'
                f'<div class="kbx-num"><span class="kbx-nlab">金額（1点100円）</span>'
                f'<span class="kbx-nval">{snapshot.total_points * 100:,}円</span></div></div>'
                f'<div class="kbx-note">推定的中確率 {snapshot.hit_probability * 100:.2f}%'
                f'（勝率重視 {snapshot.baseline_hit_probability * 100:.2f}%）</div>'
                + "".join(f'<div class="kbx-facts"><span>Leg{leg["leg"]}</span>'
                          f'<span><b>{e(",".join(win5_view.plain_number(n) for n in leg["horse_numbers"]))}</b></span></div>'
                          for leg in snapshot.legs)
                + "</div>", unsafe_allow_html=True)


def render_win5_ev_snapshot(loaded: Loaded, view: win5_view.Win5View) -> None:
    """11時前後に自動確定したスナップショット（後から取得したオッズで上書きしない・固定表示）。

    AI予測時刻・オッズ取得時刻・WIN5判断確定時刻の3つを分けて表示する（2026-09-26 導入）。
    下の「表示のたびに計算し直す」ライブの期待値重視モードとは別物。"""
    snapshot = loaded.win5_ev_snapshot
    if snapshot is None:
        st.markdown('<div class="kb-small">この日の11時前後の自動スナップショットはまだありません'
                    '（当日11時頃の自動処理を待つか、まだ対象外の日です）。</div>', unsafe_allow_html=True)
        return
    st.markdown(f'<div class="kb-meta"><span>AI予測時刻 {e(views.time_label(snapshot.ai_predicted_at, base_date=view.race_date))}</span>'
                f'<span>オッズ取得時刻 {e(views.time_label(snapshot.odds_acquired_at, base_date=view.race_date))}</span>'
                f'<span>WIN5判断確定時刻 {e(views.time_label(snapshot.decision_confirmed_at, base_date=view.race_date))}</span>'
                '</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="kb-small">確定{snapshot.max_points}点プラン（{e(snapshot.method)}方式）　'
                f'推定的中確率 {snapshot.hit_probability * 100:.2f}%（勝率重視 {snapshot.baseline_hit_probability * 100:.2f}%）'
                '</div>', unsafe_allow_html=True)
    numbers = "".join(f'<span>Leg{leg["leg"]}: <b>{e(",".join(win5_view.plain_number(n) for n in leg["horse_numbers"]))}</b></span>'
                      for leg in snapshot.legs)
    st.markdown(f'<div class="kb-meta">{numbers}</div>', unsafe_allow_html=True)


def render_win5_ev(loaded: Loaded, view: win5_view.Win5View, points: int) -> None:
    """期待値重視モード（朝のAI勝率＋現在の単勝オッズ）。表示のたびに計算し直し、DBには書かない。"""
    render_win5_ev_snapshot(loaded, view)
    markets = win5_ev.leg_markets(win5_view.market_legs(view), loaded.win5_odds)
    stamps = [m.odds_as_of for m in markets if m.odds_as_of]
    as_of = max(stamps) if stamps else None
    st.markdown(f'<div class="kb-meta"><span>AI予測 {e(views.time_label(view.predicted_at, base_date=view.race_date))}時点</span>'
                f'<span>現在オッズ {e(views.time_label(as_of, base_date=view.race_date))}時点</span></div>',
                unsafe_allow_html=True)
    missing = [m.leg for m in markets if not m.has_odds]
    if missing:
        legs = "・".join(f"Leg{leg}" for leg in missing)
        st.markdown(f'<div class="kb-banner kb-notice">{e(win5_ev.NO_ODDS_MESSAGE)}（{e(legs)} の現在オッズがまだありません）。'
                    f'勝率重視モードはそのまま使えます。</div>', unsafe_allow_html=True)
        return
    settings = win5_view.ev_settings()
    try:
        compared = win5_ev.compare_modes(markets, points, method=str(settings["method"]),
                                         min_coverage=float(settings["min_coverage"]),  # type: ignore[arg-type]
                                         hit_floor_ratio=float(settings["hit_floor_ratio"]))  # type: ignore[arg-type]
    except ValueError as error:  # 現在オッズが足りないなど（例外画面にしない）
        st.markdown(f'<div class="kb-banner kb-notice">{e(error)}</div>', unsafe_allow_html=True)
        return
    plan = compared["ev_mode"]
    st.markdown(f'<div class="kb-small">{e(WIN5_EV_NOTE)}</div>', unsafe_allow_html=True)
    changed = {int(c["leg"]) for c in compared["changed_legs"]}  # type: ignore[index,union-attr]
    for market, leg, saved_leg in zip(markets, plan["legs"], view.legs, strict=True):  # type: ignore[index]
        render_win5_ev_leg(saved_leg, market, leg, race_date=view.race_date, changed=saved_leg.leg in changed)
    render_win5_ev_total(view, plan, points)


def render_win5_ev_leg(saved: win5_view.Win5Leg, market: win5_ev.LegMarket, leg: dict[str, object], *,
                       race_date: str, changed: bool) -> None:
    """1レース分のカード（AI勝率は朝の保存値、人気・オッズ・市場勝率・AI・市場比・EV は現在の単勝オッズから）。"""
    names = {h.horse_number: h.horse_name for h in saved.horses}
    lines = []
    for position, index in enumerate(leg["selected_indexes"]):  # type: ignore[index]
        mark = MARKS[position] if position < len(MARKS) else MARKS[-1]
        number = market.horse_numbers[index]
        popularity = market.current_popularity[index] if market.current_popularity else None
        labels = win5_ev.horse_labels(market, index)
        tags = "".join(f'<span class="kb-status">{e(label)}</span>' for label in labels)
        lines.append(
            f'<div class="kb-values"><span>{mark} <span class="kb-num">{e(number)}</span>'
            f'<span class="kb-name">{e(names.get(number, ""))}</span>{tags}</span>'
            f'<span>AI勝率 <b>{e(_num(market.win_probabilities[index] * 100, ".1f"))}%</b></span>'
            f'<span>現在 {e(_num(popularity, ".0f"))}番人気</span>'
            f'<span>現在オッズ <b>{e(_num(market.current_odds[index], ".1f"))}</b>倍</span>'
            f'<span>市場勝率 {e(_num(market.market_probability[index] * 100, ".1f"))}%</span>'
            f'<span>AI・市場比 <b>{e(_num(market.ai_market_ratio[index], ".2f"))}</b></span>'
            f'<span>EV（単勝オッズ基準） <b>{e(_num(market.ev_current[index], ".2f"))}</b></span></div>')
    badge = '<span class="kb-status">勝率重視から変更</span>' if changed else ""
    st.markdown(
        f'<div class="kb-tpcard"><div><span class="kb-name">{e(saved.title)}</span>'
        f'<span class="kb-badge">推奨 {len(lines)}頭</span>{badge}</div>'
        f'<div class="kb-small">自信度 {saved.confidence}/100（{e(saved.confidence_label)}）・出走 {saved.runners}頭'
        f'・{e(saved.race_name)}・発走 {e(_post_time(saved.post_time))}'
        f'・オッズ {e(views.time_label(leg["odds_as_of"], base_date=race_date))}時点</div>'
        f'{"".join(lines)}<div class="kb-small">選んだ馬のAI勝率の合計 {e(_num(float(leg["coverage"]) * 100, ".1f"))}%</div></div>',
        unsafe_allow_html=True,
    )


def render_win5_ev_total(view: win5_view.Win5View, plan: dict[str, object], points: int) -> None:
    """合計点数・推定的中確率（勝率重視との差つき）・参考指標とコピー用テキスト。"""
    numbers = "".join(f'<span>Leg{leg["leg"]}: <b>{e(",".join(win5_view.plain_number(n) for n in leg["horse_numbers"]))}</b></span>'
                      for leg in plan["legs"])  # type: ignore[index,union-attr]
    hit = float(plan["hit_probability"]) * 100  # type: ignore[arg-type]
    baseline = float(plan["baseline_hit_probability"]) * 100  # type: ignore[arg-type]
    difference = float(plan["hit_probability_difference_pt"])  # type: ignore[arg-type]
    difference = 0.0 if abs(difference) < 0.005 else difference  # ほぼ同じときに -0.00pt と出さない
    ratio = plan["mean_ai_market_ratio"]
    st.markdown(
        f'<div class="kb-tpbox"><div class="kb-tptitle">推奨WIN5買い目（期待値重視・{points}点プラン）</div>'
        f'<div class="kb-small">{e(win5_ev.EV_MODE_LABEL)}</div>'
        f'<div class="kb-meta">{numbers}</div>'
        f'<div class="kb-values"><span>合計 {plan["total_points"]}点（上限 {points}点）</span>'
        f'<span>推定的中確率 <b>{hit:.2f}%</b>（勝率重視 {baseline:.2f}%／差 {difference:+.2f}pt）</span></div>'
        f'<div class="kb-values"><span>採用馬の平均AI・市場比 <b>{e(_num(ratio, ".2f"))}</b></span>'
        f'<span>市場より高く評価した馬 <b>{plan["horses_above_market"]}</b>頭</span></div></div>',
        unsafe_allow_html=True,
    )
    if not plan["met_floor"]:
        st.markdown('<div class="kb-banner kb-notice">推定的中確率の下限を満たす組み合わせが無かったため、'
                    '的中確率がいちばん高い買い目にしています。</div>', unsafe_allow_html=True)
    st.code(win5_ev.plan_text(view.race_date, plan), language=None)
    st.markdown('<div class="kb-small">上の枠の右上のボタンで、買い目をそのままコピーできます。</div>', unsafe_allow_html=True)


def render_win5_generate(loaded: Loaded, points: int, *, saved: bool) -> None:
    """予想を作る（別プロセスで既存のコマンドを動かす）。発走後の予想は作らない。"""
    state = st.session_state
    race_date = loaded.day.race_date
    started = [r.leg for r in loaded.win5_races if _race_started(race_date, r.post_time, loaded.now)]
    if not loaded.win5_races:
        if not saved:
            st.markdown(f'<div class="kb-small">{e(win5_view.NO_TARGET_RACES)}</div>', unsafe_allow_html=True)
    elif started:
        legs = "・".join(f"Leg{leg}" for leg in started)
        st.markdown(f'<div class="kb-banner kb-notice">{e(legs)} は予測生成前に発走済みです。'
                    f'発走後に予想は作成しません。</div>', unsafe_allow_html=True)
    else:
        busy = win5_generate.locked(race_date)
        if busy:
            st.markdown(f'<div class="kb-banner kb-notice">{e(win5_generate.BUSY_MESSAGE)}</div>', unsafe_allow_html=True)
        label = "WIN5予想を再生成" if saved else "WIN5予想を作成"
        if st.button(label, key="win5-generate", disabled=busy or bool(state.get("win5_running")),
                     help=f"{race_date} の買い目を上限{points}点で作り直します（1〜3分かかります）"):
            state["win5_running"] = True
            try:
                with st.spinner(win5_generate.SPINNER):
                    result = win5_generate.generate(race_date, points)
            finally:
                state["win5_running"] = False
            state["win5_result"] = {"ok": result.ok, "message": result.message}
            if result.ok:
                st.rerun()
    done = state.get("win5_result")
    if done:
        style = "kb-notice" if done["ok"] else "kb-error"
        st.markdown(f'<div class="kb-banner {style}">{e(done["message"])}</div>', unsafe_allow_html=True)


def _race_started(race_date: str, post_time: str, now: datetime) -> bool:
    start = views.start_moment(race_date, post_time)
    return start is not None and now >= start


def render_win5_result(view: win5_view.Win5View) -> None:
    """結果が確定していれば、的中レース数と WIN5 の払戻を出す（この画面から投票はできない）。"""
    if view.settled_legs <= 0:
        return
    payout = f"・WIN5 の払戻（1口） {view.payout_yen:,}円" if view.payout_yen else ""
    if view.hit:
        text = f"5レースすべて的中しました（{view.hit_legs}/5）{payout}"
    else:
        text = f"的中 {view.hit_legs}/5 レース（確定 {view.settled_legs}/5）{payout}"
    st.markdown(f'<div class="kb-banner kb-notice">結果: {e(text)}</div>', unsafe_allow_html=True)


def render_win5_leg(leg: win5_view.Win5Leg, picked: list[str]) -> None:
    by_number = {h.horse_number: h for h in leg.horses}
    rows = sorted((by_number[n] for n in picked if n in by_number), key=lambda h: (h.probability_rank, h.horse_number))
    coverage = sum(h.win_probability for h in rows)
    lines = []
    for index, h in enumerate(rows):
        mark = MARKS[index] if index < len(MARKS) else MARKS[-1]
        extra = []
        if h.early_odds is not None:
            popularity = f"（{h.early_popularity}番人気）" if h.early_popularity else ""
            extra.append(f"早期オッズ {h.early_odds:.1f}{popularity}")
        if h.market_probability is not None:
            extra.append(f"市場勝率 {h.market_probability * 100:.1f}%")
        if h.ai_market_ratio is not None:
            extra.append(f"AI・市場比 {h.ai_market_ratio:.2f}")
        if h.expected_value is not None:
            extra.append(f"単勝EV {h.expected_value:.2f}")
        note = f'<span class="kb-small">{e("・".join(extra))}（参考）</span>' if extra else ""
        lines.append(f'<div class="kb-values"><span>{mark} <span class="kb-num">{e(h.horse_number)}</span>'
                     f'<span class="kb-name">{e(h.horse_name)}</span></span>'
                     f'<span>AI勝率 <b>{h.win_probability * 100:.1f}%</b></span>{note}</div>')
    result = ""
    if leg.settled:
        rank = f"（AI勝率 {leg.winner_ai_rank}位）" if leg.winner_ai_rank else ""
        result = (f'<div class="kb-values"><span>1着 <span class="kb-num">{e(leg.winning_horse_number)}</span>{e(rank)}</span>'
                  f'<span>{"的中" if leg.winner_selected else "不的中"}</span></div>')
    classes = "kb-tpcard" + (" kb-tptop" if leg.winner_selected else "")
    st.markdown(
        f'<div class="{classes}"><div><span class="kb-name">{e(leg.title)}</span>'
        f'<span class="kb-badge">推奨 {len(rows)}頭</span></div>'
        f'<div class="kb-small">自信度 {leg.confidence}/100（{e(leg.confidence_label)}）・出走 {leg.runners}頭'
        f'・{e(leg.race_name)}・発走 {e(_post_time(leg.post_time))}</div>'
        f'{"".join(lines)}<div class="kb-small">選んだ馬のAI勝率の合計 {coverage * 100:.1f}%</div>{result}</div>',
        unsafe_allow_html=True,
    )


def render_win5_total(view: win5_view.Win5View, selection: list[list[str]], points: int, auto: Win5Plan) -> None:
    """合計点数・推定的中確率・各レースの推奨馬番（手で足し引きしたときも即時に計算し直す）。"""
    empty = [index for index, picks in enumerate(selection, start=1) if not picks]
    if empty:
        st.markdown(f'<div class="kb-banner kb-notice">Leg{e("・".join(str(i) for i in empty))} の馬が選ばれていません。'
                    f'自動の買い目で合計を出しています。</div>', unsafe_allow_html=True)
        plan = auto
    else:
        plan = win5_view.selected_plan(view, selection, points)
    edited = {leg.leg: sorted(leg.horse_numbers) for leg in plan.legs} != {leg.leg: sorted(leg.horse_numbers) for leg in auto.legs}
    numbers = "".join(f'<span>Leg{leg}: <b>{e(",".join(picks))}</b></span>' for leg, picks in win5_view.leg_numbers(plan))
    st.markdown(
        f'<div class="kb-tpbox"><div class="kb-tptitle">推奨WIN5買い目（{points}点プラン）</div>'
        f'<div class="kb-meta">{numbers}</div>'
        f'<div class="kb-values"><span>合計 {plan.total_points}点（上限 {points}点）</span>'
        f'<span>推定WIN5的中確率 <b>{plan.hit_probability * 100:.2f}%</b></span>'
        f'<span>買い目 <b>{"手で変更" if edited else "自動"}</b></span></div></div>',
        unsafe_allow_html=True,
    )
    st.code(win5_view.plan_text(view.race_date, plan), language=None)
    st.markdown('<div class="kb-small">上の枠の右上のボタンで、買い目をそのままコピーできます。</div>', unsafe_allow_html=True)
    if plan.total_points > points:
        st.markdown(f'<div class="kb-banner kb-notice">合計が上限（{points}点）を超えています。</div>', unsafe_allow_html=True)


def render_win5_points(view: win5_view.Win5View) -> None:
    with st.expander("点数ごとの推定的中確率（増やしたときの改善幅）"):
        st.markdown('<div class="kb-small">上限ごとに、保存済みのAI勝率から買い目を作り直した場合の推定的中確率です。</div>',
                    unsafe_allow_html=True)
        for row in win5_view.point_comparison(view):
            gain = row["gain_vs_previous"]
            gain_text = "—" if gain is None else f"+{float(gain) * 100:.3f}pt"  # type: ignore[arg-type]
            st.markdown(
                f'<div class="kb-tpcard"><div class="kb-values"><span>上限 <b>{row["max_points"]}点</b></span>'
                f'<span>使う点数 <b>{row["used_points"]}</b></span>'
                f'<span>推定的中確率 <b>{float(row["hit_probability"]) * 100:.2f}%</b></span>'  # type: ignore[arg-type]
                f'<span class="kb-small">前の上限から {e(gain_text)}</span></div></div>',
                unsafe_allow_html=True,
            )


def render_detail(loaded: Loaded) -> None:
    detail = loaded.detail
    assert detail is not None and detail.race is not None
    r = detail.race
    st.button("← レース一覧へ", key="back", on_click=show_list)
    distance = f"{r.surface}{r.distance_m}m" if r.distance_m else r.surface
    st.markdown(f'<div class="kb-course">{e(r.place_name)} {r.race_number}R {e(r.start_time)} {e(distance)}</div>'
                f'<div class="kb-row1">{e(r.race_name)}<span class="kb-status">{e(r.status)}</span></div>', unsafe_allow_html=True)
    meta = [f"頭数 {e(r.runners_label)}", f"オッズ {e(r.odds_label)}", f"馬場 {e(r.track_label)}"]
    if r.scratched:
        meta.append(f'取消・除外 {e("、".join(r.scratched))}')
    st.markdown('<div class="kb-meta">' + "".join(f"<span>{m}</span>" for m in meta) + "</div>", unsafe_allow_html=True)
    if r.exclusion:
        st.markdown(f'<div class="kb-banner kb-wait">予測対象外（{e(r.exclusion)}）</div>', unsafe_allow_html=True)

    primary = loaded.primary or ev_view.current()
    st.markdown(f'<div class="kb-banner kb-notice">{e(views.EV_NOTICE)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="kb-small">{e(EV_DEFINITION)}</div>'
                f'<div class="kb-small">{e(ev_view.definition(primary))}'
                f'参考に{e("・".join(primary.secondary))}も小さく表示します。</div>', unsafe_allow_html=True)
    if loaded.timepoint is not None:
        render_timepoint(loaded.timepoint, r.race_date, primary)

    odds_line = (f"単勝オッズ 発表 {e(views.time_label(detail.odds_official_at, base_date=r.race_date))}"
                 f"・取得 {e(views.time_label(detail.odds_fetched_at, base_date=r.race_date))}"
                 f"・最終確認 {e(views.time_label(detail.odds_checked_at, base_date=r.race_date))}"
                 + (f"（{e(detail.odds_kind)}）" if detail.odds_kind else ""))
    st.markdown(f'<div class="kb-meta"><span>{odds_line}</span></div>', unsafe_allow_html=True)
    render_card(detail, r.race_date)
    render_track([t for t in loaded.day.track if t.place_code == r.place_code], r.race_date)


def render_card(detail: views.RaceDetail, race_date: str) -> None:
    """出馬表（馬番・枠・馬名・騎手・単勝オッズ）。予測の値は時点予測のカードにだけ出す。"""
    if detail.waiting in (views.WAITING_CARD, views.WAITING_NUMBERS):
        st.markdown(f'<div class="kb-banner kb-wait">{e(detail.waiting)}</div>', unsafe_allow_html=True)
    if not detail.horses:
        return
    fetched = views.time_label(detail.odds_fetched_at, base_date=race_date)
    with st.expander(CARD_TITLE):
        for h in sorted(detail.horses, key=lambda horse: horse.number):
            number = h.horse_number if h.horse_number != "00" else "未定"
            classes = "kb-horse" + (" kb-scr" if h.scratched else "")
            st.markdown(
                f'<div class="{classes}"><div><span class="kb-num">{e(number)}</span>'
                f'<span class="kb-small">枠{e(h.frame_number or "—")}</span> <span class="kb-name">{e(h.horse_name)}</span>'
                f'<span class="kb-status">{e(h.status)}</span></div>'
                f'<div class="kb-small">騎手 {e(h.jockey_name or "—")}</div>'
                f'<div class="kb-values"><span>単勝 <b>{e(h.odds_label)}</b> '
                f'<span class="kb-small">取得 {e(fetched)}</span></span></div></div>',
                unsafe_allow_html=True,
            )


def _num(value: object, fmt: str) -> str:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    return "—" if number != number else format(number, fmt)


def _value(row: object, column: str) -> object:
    value = getattr(row, column, None)
    return None if value is None or value != value else value


def _primary_ev_span(row: object, primary: PrimaryEv, rank: int | None) -> str:
    """主EVを大きく出す（どの基準かを明示する）。保存されていなければ古い予測の期待値、それも無ければ「--」。"""
    place = f"（{rank}位）" if rank is not None else ""
    value = ev_view.value_of(row, primary.primary)
    if value is not None:
        return f'<span>{e(primary.label)} <b>{value:.2f}</b>{e(place)}</span>'
    legacy = ev_view.legacy_value(row)
    if legacy is not None:  # EV の種類が保存されていない古い予測
        return f'<span>{e(ev_view.LEGACY_LABEL)} <b>{legacy:.2f}</b>{e(place)}</span>'
    return f'<span>{e(primary.label)} <b>{ev_view.MISSING}</b></span>'


def _secondary_ev_span(row: object, primary: PrimaryEv) -> str:
    """主でない期待値を小さく参考表示する（値が無いところは「--」）。"""
    parts = []
    for kind in primary.secondary:
        value = ev_view.value_of(row, kind)
        parts.append(f"{ev_view.label(kind)} {ev_view.MISSING if value is None else f'{value:.2f}'}")
    return f'<span class="kb-small">参考 {e("・".join(parts))}</span>'


def _slot_odds(row: object, slot: str) -> object:
    """その時点の単勝オッズ（odds_used が空なら odds_5min などの列、無ければ10分前）。"""
    for column in ("odds_used", f"odds_{slot}min", "odds_10min"):
        value = _value(row, column)
        if value is not None:
            return value
    return None


def _timepoint_heading(view: views.TimepointView) -> str:
    """見出し。保存済みの is_final を優先し、時点（slot）をそのまま出す（例: 最終予測：5分前）。

    5分前が missed/failed で保存されていないレースは、発走後に「発走に最も近い保存済みの時点」を
    表示上の最終予測として出す（保存済みの行は書き換えない）。
    """
    if view.slot is None or view.rows.empty:
        return view.label
    final = str(view.slot) == views.TIMEPOINT_SLOTS[-1]
    if "is_final" in view.rows.columns:
        try:
            final = bool(int(view.rows["is_final"].iloc[0]))
        except (TypeError, ValueError):
            final = False
    if view.started:  # 発走後はこれ以上の時点が増えないので、保存済みの最後の時点が最終予測
        base = f"最終予測：{view.slot}分前"
        return f"{base}（保存済み）" if final else f"{base}（{views.TIMEPOINT_SLOTS[-1]}分前の予測なし）"
    return f"最終予測：{view.slot}分前" if final else f"{view.slot}分前予測"


def _slot_status_line(view: views.TimepointView) -> str:
    """表示中の時点を目立たせ、30/20/10/5分前それぞれの取得状態を小さく並べる（個人用の判断材料）。"""
    shown = f'<span class="kbx-slot">表示中: {view.slot}分前</span>' if view.slot else '<span class="kbx-slot">予測待ち</span>'
    dots = []
    for slot in views.TIMEPOINT_SLOTS:
        run = view.runs.get(slot) or {}
        status = str(run.get("status") or "未実行")
        dots.append(f'<span class="kbx-slotdot">{slot}分前 {status}</span>')
    return f'<div class="kbx-slotline">{shown}{"".join(dots)}</div>'


def render_timepoint(view: views.TimepointView, race_date: str, primary: PrimaryEv) -> None:
    """保存済みの時点予測。並び順と主EVは Primary EV の設定に従う（保存値は再計算しない）。"""
    st.markdown(f'<div class="kb-tpbox kbx-card"><div class="kb-tptitle">{e(_timepoint_heading(view))}</div>'
                f'{_slot_status_line(view)}'
                f'<div class="kb-small">{e(views.TIMEPOINT_NOTE)}</div></div>', unsafe_allow_html=True)
    if view.rows.empty:
        runs = "・".join(f"{s}分前 {e(view.runs[s]['status'])}" for s in views.TIMEPOINT_SLOTS if s in view.runs)
        if runs:
            st.markdown(f'<div class="kb-small">実行状態: {runs}</div>', unsafe_allow_html=True)
        return
    first = view.rows.iloc[0]
    slot = str(view.slot)
    st.markdown(
        f'<div class="kb-small">予測 {e(views.time_label(first["predicted_at"], base_date=race_date))}・オッズ取得 '
        f'{e(views.time_label(first["odds_acquired_at"], base_date=race_date))}・発表 '
        f'{e(views.time_label(first["odds_announced_at"], base_date=race_date))}・'
        f'{e(mobile_ui.model_label(first["model_version"], filming=mobile_ui.is_filming(st.session_state), friendly="モデル 単勝AI v8"))}</div>',
        unsafe_allow_html=True)
    odds_label = f"{slot}分前オッズ"
    projected = "predicted_final_odds" in view.rows.columns and view.rows["predicted_final_odds"].notna().any()
    st.markdown(f'<div class="kb-small">EV順位は{e(primary.label)}の順です。</div>', unsafe_allow_html=True)
    for r in ev_view.order_rows(view.rows, primary).itertuples(index=False):
        rank = ev_view.rank_of(r, primary)
        badge = f'<span class="kb-badge">EV順位 {rank}位</span>' if rank is not None else ""
        values = [f'<span>AI勝率 <b>{e(_num(r.win_probability * 100, ".1f"))}%</b></span>']
        market = _value(r, "market_probability")
        if market is not None:
            values.append(f'<span>市場勝率 <b>{e(_num(market * 100, ".1f"))}%</b></span>'
                          f'<span>AI・市場比 <b>{e(_num(_value(r, "ai_market_ratio"), ".2f"))}</b></span>')
        values.append(f'<span>{e(odds_label)} <b>{e(_num(_slot_odds(r, slot), ".1f"))}</b></span>')
        if projected:
            values.append(f'<span>予測最終オッズ <b>{e(_num(_value(r, "predicted_final_odds"), ".1f"))}</b></span>')
            drift = mobile_ui.odds_drift_html(_slot_odds(r, slot), _value(r, "predicted_final_odds"))
            if drift:
                values.append(f"<span>{drift}</span>")
        values.append(_primary_ev_span(r, primary, rank))
        values.append(_secondary_ev_span(r, primary))
        conservative = _value(r, "predicted_final_odds_conservative")
        if conservative is not None:
            values.append(f'<span class="kb-small">保守的な予測最終オッズ {e(_num(conservative, ".1f"))}</span>')
        classes = "kb-tpcard" + (" kb-tptop" if rank == 1 else "")
        st.markdown(
            f'<div class="{classes}"><div><span class="kb-num">{e(r.horse_number)}</span>'
            f'<span class="kb-name">{e(r.horse_name or "")}</span>{badge}</div>'
            f'<div class="kb-values">{"".join(values)}</div></div>',
            unsafe_allow_html=True,
        )
    if not view.comparison.empty:
        slots = [s for s in views.TIMEPOINT_SLOTS if f"win_probability_{s}" in view.comparison.columns]

        def line(r: object, s: str) -> str:
            probability = r.get(f"win_probability_{s}")  # type: ignore[attr-defined]
            percent = _num(None if probability is None else float(probability) * 100, ".1f")
            text = (f'<span>{s}分前: AI勝率 {e(percent)}%・オッズ {e(_num(r.get(f"odds_used_{s}"), ".1f"))}'  # type: ignore[attr-defined]
                    f'・期待値 {e(_num(r.get(f"expected_value_{s}"), ".2f"))}')  # type: ignore[attr-defined]
            final = r.get(f"predicted_final_odds_{s}")  # type: ignore[attr-defined]
            if final is not None and final == final:
                text += (f'（予測最終オッズ {e(_num(final, ".1f"))}・EV_current {e(_num(r.get(f"ev_current_{s}"), ".2f"))}'  # type: ignore[attr-defined]
                         f'・EV_projected {e(_num(r.get(f"ev_projected_{s}"), ".2f"))}）')  # type: ignore[attr-defined]
            return text + "</span>"

        with st.expander("30分前・20分前・10分前の比較"):
            for _, r in view.comparison.iterrows():
                st.markdown(f'<div class="kb-tpcard"><div><span class="kb-num">{e(r["horse_number"])}</span>'
                            f'<span class="kb-name">{e(r["horse_name"] or "")}</span></div>'
                            f'<div class="kb-meta">{"".join(line(r, s) for s in slots)}</div></div>', unsafe_allow_html=True)


def render_track(rows: list[views.TrackConditionRow], race_date: str) -> None:
    st.markdown('<div class="kb-course">馬場状態（現在までの発表）</div>', unsafe_allow_html=True)
    if not rows:
        st.markdown('<div class="kb-track">この日の馬場状態はありません。</div>', unsafe_allow_html=True)
    for t in rows:
        if t.source == views.SOURCE_MISSING:
            detail = f"取得 {views.time_label(t.fetched_at, base_date=race_date)}（この競馬場・コースの発表なし）" if t.fetched_at else "まだ取得していません"
        else:
            detail = (f"発表 {views.time_label(t.announced_at, base_date=race_date)}・取得 {views.time_label(t.fetched_at, base_date=race_date)}"
                      f"・初期状態の使用 {'あり' if t.initial_used else 'なし'}")
        st.markdown(
            f'<div class="kb-track"><b>{e(t.place_name)} {e(t.surface)}: {e(t.label)}</b>（{e(t.source)}）'
            f'<br><span class="kb-small">{e(detail)}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="kb-small">{e(TRACK_NOTE)}</div>', unsafe_allow_html=True)


main()
