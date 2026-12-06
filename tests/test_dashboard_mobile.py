"""自分専用ダッシュボード実戦版（2026-09-27 G1で使用）のUIテスト。

観点（要件24）: モバイル幅 / 横スクロールなし / 空状態 / 古いデータ表示 / オッズなし / 予測なし /
WIN5 11時スナップショット / 撮影モード / 秘密情報の非表示 / 3タブすべて / 古いDBとの互換。
"""
from __future__ import annotations

import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dashboard import (  # noqa: E402  fixtures とヘルパーを共有する
    DAY,
    NOW,
    UMAREN_TAB,
    _app,
    _insert_timepoints,
    _insert_umaren,
    _insert_win5,
    _insert_win5_ev_snapshot,
    _insert_win5_races,
    _text,
    app_env,
    demo_db,
    forward_dir,
    key,
    no_generation,
    production,
)

from keiba_ai.dashboard import mobile_ui, umaren_view  # noqa: E402
from keiba_ai.expected_value import JST  # noqa: E402

TABS = ("単勝予測", "WIN5", UMAREN_TAB)
# 画面に絶対に出してはいけない内部情報（撮影モードで確認する）
# 実行中のWindowsユーザー名は**実行時に取得する**（リポジトリへ個人情報を書かないため）
CURRENT_USER = Path.home().name
SECRET_MARKERS = ("C:\\Users", "/home/", CURRENT_USER, "api_key", "token=", "secret", "cookie",
                  "sha256", "Traceback", ".joblib", ".pkl", "keiba.db")


def _run(app_env, db_path: Path, *, filming: bool = False, tab: str | None = None):  # noqa: ANN001, ANN202
    app_env.setenv("KEIBA_DASHBOARD_DB", str(db_path))
    at = _app().run()
    if filming:
        at.toggle(key=mobile_ui.FILMING_STATE_KEY).set_value(True).run()
    if tab:
        at.radio(key="tab").set_value(tab).run()
    return at


# ---------------------------------------------------------------------------------------------------------
# レイアウト（モバイル幅・横スクロールなし）
# ---------------------------------------------------------------------------------------------------------


def test_mobile_css_sets_narrow_container_and_blocks_horizontal_scroll() -> None:
    css = mobile_ui.CSS
    assert "max-width: 580px" in css                    # スマホ縦画面を primary
    assert "overflow-x: hidden" in css
    assert "overflow-wrap: anywhere" in css
    assert "background: #ffffff" in css                 # 白背景


# ---------------------------------------------------------------------------------------------------------
# 上部の白帯とタイトル切れ（2026-09-27 の UI hotfix）
# ---------------------------------------------------------------------------------------------------------


def test_streamlit_header_is_collapsed_so_it_cannot_overlap_the_title() -> None:
    """Streamlit のヘッダーは position:absolute; top:0 で本文に重なる。背景色を付けると白帯になり
    タイトルが隠れるため、(a) 背景色を付けない (b) 重なりを畳む、の両方を満たすこと。"""
    css = mobile_ui.CSS
    assert '[data-testid="stHeader"], [data-testid="stToolbar"] {display: none !important;}' in css
    # 白背景の指定対象に stHeader を含めない（含めると白帯になる）
    background_rule = css.split("html, body, .stApp,")[1].split("}")[0]
    assert "stHeader" not in background_rule


def test_top_padding_is_about_20px_and_respects_safe_area() -> None:
    css = mobile_ui.CSS
    assert "padding: calc(1.25rem + env(safe-area-inset-top, 0px)) .75rem 3.2rem !important" in css
    assert ".55rem .75rem 3.2rem" not in css            # ヘッダー高さ未満の上余白には戻さない


def test_scroll_offsets_are_small_and_not_excessive() -> None:
    """要件6: sticky/absolute ヘッダー対策の scroll オフセットは小さく、過剰な空白を作らない。"""
    css = mobile_ui.CSS
    assert "scroll-padding-top: .5rem;" in css
    assert "scroll-margin-top: .5rem;" in css
    assert "position: sticky" not in css and "position: fixed" not in css   # 自前のsticky headerは作らない


@pytest.mark.parametrize("filming", [False, True])
def test_title_is_rendered_as_the_first_block_in_both_filming_modes(app_env, demo_db: Path, filming: bool) -> None:
    """撮影モードON/OFFのどちらでも、タイトルが本文の先頭に出る（隠れない・切れない）。"""
    at = _run(app_env, demo_db, filming=filming)
    assert not at.exception
    blocks = [m.value for m in at.markdown if not m.value.strip().startswith("<style>")]
    assert "競馬AI 勝率ビューア（閲覧専用）" in blocks[0]
    assert 'class="kb-title"' in blocks[0]


def test_app_emits_mobile_css_and_keeps_title_and_banner_first(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db)
    assert not at.exception
    styles = [m.value for m in at.markdown if m.value.strip().startswith("<style>")]
    assert any("max-width: 580px" in s for s in styles)
    top = [m.value for m in at.markdown if not m.value.strip().startswith("<style>")]
    assert "競馬AI" in top[0]                            # 従来の並び（タイトル→モデル説明）を壊していない


def test_no_fixed_width_elements_that_would_scroll_sideways(app_env, demo_db: Path) -> None:
    """横スクロールの原因になる固定幅・表・pre を本文に出していない。"""
    at = _run(app_env, demo_db)
    body = _text(at)
    assert "<table" not in body and "<pre" not in body
    assert "width:" not in body.replace("min-width", "")       # min-width 以外の固定幅指定を本文に持たない
    assert not at.dataframe


# ---------------------------------------------------------------------------------------------------------
# HOME（日付・開催場・現在時刻・データ最終更新）とレースカード
# ---------------------------------------------------------------------------------------------------------


def test_home_header_shows_date_venues_clock_and_freshness(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db)
    body = _text(at)
    assert f'{DAY}（' in body                                  # 日付＋曜日
    assert "kbx-clock" in body and "最終更新" in body
    assert "東京" in body and "京都" in body                     # 開催場


def test_race_cards_show_grade_badge_and_next_and_started_marks(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db)
    body = _text(at)
    assert "kbx-card" in body
    assert 'class="kbx-pill kbx-stop">発走済' in body or 'class="kbx-pill kbx-ok">次走' in body


def test_grade_badge_html_marks_g1() -> None:
    assert 'kbx-g1">G1<' in mobile_ui.grade_badge_html("A")
    assert 'kbx-g2">G2<' in mobile_ui.grade_badge_html("B")
    assert mobile_ui.grade_badge_html("") == "" and mobile_ui.grade_badge_html(None) == ""


def test_race_jump_buttons_exist_for_quick_selection(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db)
    jumps = [b for b in at.button if b.key and b.key.startswith("jump-")]
    assert len(jumps) >= 3
    jumps[0].click().run()
    assert not at.exception                                    # レース詳細へ遷移できる


# ---------------------------------------------------------------------------------------------------------
# レースショートカットの並び（2026-09-27 の UI hotfix。列優先だと 1R,7R,2R,8R… に見えてしまった）
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _JumpRace:
    """並び替えの検査に必要な最小の形（RaceSummary の一部と同じ属性名）。"""

    race_number: int
    race_key: str
    place_name: str = "中山"


def test_race_jump_rows_are_numeric_and_row_major() -> None:
    shuffled = [_JumpRace(n, f"k{n}") for n in (3, 11, 1, 7, 12, 2, 10, 4, 9, 5, 8, 6)]
    rows = mobile_ui.race_jump_rows(shuffled)
    assert [[r.race_number for r in row] for row in rows] == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    flat = [r.race_number for row in rows for r in row]
    assert flat == list(range(1, 13))                       # 読み順が 1R→12R
    assert flat.index(2) < flat.index(10)                   # 文字列sortなら "10" < "2" になるところを整数で比べている
    assert flat.index(9) < flat.index(11)


def test_race_jump_rows_sort_numerically_even_for_string_race_numbers() -> None:
    rows = mobile_ui.race_jump_rows([_JumpRace("10", "k10"), _JumpRace("2", "k2"), _JumpRace("1", "k1")])
    assert [r.race_number for row in rows for r in row] == ["1", "2", "10"]


def test_race_jump_rows_are_compact_three_or_four_columns() -> None:
    assert mobile_ui.RACE_JUMP_COLUMNS in (3, 4)            # 要件3: 3〜4列
    rows = mobile_ui.race_jump_rows([_JumpRace(n, f"k{n}") for n in range(1, 13)])
    assert len(rows) == 12 // mobile_ui.RACE_JUMP_COLUMNS   # 12R が 3行に収まる（縦に12個並べない）
    assert all(len(row) <= mobile_ui.RACE_JUMP_COLUMNS for row in rows)


def test_race_jump_rows_keep_partial_last_row() -> None:
    rows = mobile_ui.race_jump_rows([_JumpRace(n, f"k{n}") for n in range(1, 11)])
    assert [len(row) for row in rows] == [4, 4, 2]
    assert [r.race_number for row in rows for r in row] == list(range(1, 11))


@pytest.mark.parametrize("place", ["中山", "阪神"])
def test_race_jump_order_for_nakayama_and_hanshin(place: str) -> None:
    """要件5: 中山・阪神の両方で 1R〜12R が数値順（開催場ごとに独立して並べる）。"""
    races = [_JumpRace(n, f"{place}-{n}", place) for n in (12, 5, 1, 9, 2, 10, 3, 11, 4, 6, 7, 8)]
    flat = [r for row in mobile_ui.race_jump_rows(races) for r in row]
    assert [r.race_number for r in flat] == list(range(1, 13))
    assert {r.place_name for r in flat} == {place}


def test_race_jump_buttons_appear_in_numeric_order_in_the_app(app_env, demo_db: Path) -> None:
    """画面に出るボタンの並び（ドキュメント順）が race_number の昇順になっている。"""
    at = _run(app_env, demo_db)
    labels = [b.label for b in at.button if b.key and b.key.startswith("jump-")]
    numbers = [int(label.rstrip("R・▶").split("R")[0]) for label in labels]
    per_course: list[list[int]] = []
    for number in numbers:
        if not per_course or number < per_course[-1][-1]:
            per_course.append([number])                     # 開催場が変わったら新しいまとまり
        else:
            per_course[-1].append(number)
    assert per_course, labels
    for group in per_course:
        assert group == sorted(group), group                # 各開催場の中で昇順


def test_race_jump_status_marks_stay_with_their_own_race(app_env, demo_db: Path) -> None:
    """要件4: 並べ替えても status と race がずれない（race_key で紐づく）。"""
    at = _run(app_env, demo_db)
    jumps = {b.key: b.label for b in at.button if b.key and b.key.startswith("jump-")}
    assert jumps
    for key, label in jumps.items():
        number = key.rsplit("-", 1)[-1][-2:].lstrip("0") or "0"      # race_key 末尾2桁がレース番号
        assert label.startswith(f"{int(number)}R"), (key, label)
    started = [k for k, v in jumps.items() if v.endswith("・")]
    next_up = [k for k, v in jumps.items() if v.endswith("▶")]
    assert len(next_up) <= 1                                          # 「次走」は全体で1つだけ
    assert not (set(started) & set(next_up))                          # 発走済と次走が同じレースに付かない


# ---------------------------------------------------------------------------------------------------------
# 3タブすべて
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tab", TABS)
def test_all_three_tabs_render_without_exception(app_env, demo_db: Path, tab: str, no_generation) -> None:
    at = _run(app_env, demo_db, tab=tab)
    assert not at.exception
    assert list(at.radio(key="tab").options) == list(TABS)


@pytest.mark.parametrize("tab", TABS)
def test_all_three_tabs_render_in_filming_mode(app_env, demo_db: Path, tab: str, no_generation) -> None:
    at = _run(app_env, demo_db, filming=True, tab=tab)
    assert not at.exception


# ---------------------------------------------------------------------------------------------------------
# システム状態（正常・更新待ち・停止 だけ。内部例外は出さない）
# ---------------------------------------------------------------------------------------------------------


def test_system_status_pills_are_shown(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db)
    body = _text(at)
    for name in ("単勝 v8", "JV-Link", "馬連", "WIN5"):
        assert name in body, name
    assert any(state in body for state in (mobile_ui.STATUS_OK, mobile_ui.STATUS_WAIT, mobile_ui.STATUS_STOP))


def test_system_status_tolerates_old_db_without_new_tables(tmp_path: Path) -> None:
    """古いDB（timepoint_runs / umaren_predictions / win5_ev_auto_snapshots が無い）でも落ちない。"""
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE jv_races (race_id TEXT, race_date TEXT)")
    conn.commit()
    rows = mobile_ui.system_status(conn, DAY, NOW)
    conn.close()
    assert [r.name for r in rows] == ["単勝 v8", "JV-Link", "馬連", "WIN5"]
    assert all(r.state == mobile_ui.STATUS_STOP for r in rows)


# ---------------------------------------------------------------------------------------------------------
# データ鮮度（古いデータを最新のように見せない）
# ---------------------------------------------------------------------------------------------------------


def test_freshness_marks_stale_data_as_waiting() -> None:
    fresh = mobile_ui.freshness((NOW - timedelta(minutes=1)).isoformat(), NOW)
    stale = mobile_ui.freshness((NOW - timedelta(minutes=45)).isoformat(), NOW)
    missing = mobile_ui.freshness(None, NOW)
    assert fresh.state == mobile_ui.STATUS_OK and not fresh.stale and "更新待ち" not in fresh.text
    assert stale.state == mobile_ui.STATUS_WAIT and stale.stale and "更新待ち" in stale.text
    assert missing.state == mobile_ui.STATUS_STOP and "まだありません" in missing.text


def test_freshness_handles_naive_timestamps() -> None:
    naive = (NOW - timedelta(minutes=2)).replace(tzinfo=None).isoformat()
    assert mobile_ui.freshness(naive, NOW).state == mobile_ui.STATUS_OK


# ---------------------------------------------------------------------------------------------------------
# 空状態 / 予測なし / オッズなし
# ---------------------------------------------------------------------------------------------------------


def test_empty_database_shows_waiting_without_exception(app_env, tmp_path: Path) -> None:
    """出馬表が1件も無いDBでも、例外画面にせず「待ち」を出す（空状態）。"""
    from keiba_ai import db

    path = tmp_path / "empty.db"
    with db.connect(path):
        pass                                                     # スキーマだけ作る（データなし）
    at = _run(app_env, path)
    assert not at.exception
    assert "待ち" in _text(at)


def test_missing_prediction_shows_waiting_state(app_env, demo_db: Path) -> None:
    """時点予測がまだ無いレースでも、例外にならず状態を出す。"""
    at = _run(app_env, demo_db)
    at.button(key=f"open-{key(3)}").click().run()               # 予測が無いレース
    assert not at.exception
    assert "待ち" in _text(at) or "予測" in _text(at)


def test_missing_odds_race_is_rendered(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db)
    assert "オッズ待ち" in _text(at) and not at.exception


def test_umaren_tab_empty_state(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db, tab=UMAREN_TAB)                 # 馬連の記録が無い日
    assert not at.exception
    assert umaren_view.EMPTY_MESSAGE in _text(at)


# ---------------------------------------------------------------------------------------------------------
# 馬連: 実戦primary（PROJECTED-V3）だけを主表示し、研究用は折りたたみ
# ---------------------------------------------------------------------------------------------------------


def test_umaren_primary_strategy_is_frozen_projected_v3() -> None:
    assert umaren_view.PRIMARY_STRATEGY_NAME == "PROJECTED-V3"
    assert umaren_view.PRIMARY_MODEL == umaren_view.MODEL_B
    assert umaren_view.PRIMARY_ODDS_CAP == 30.0
    assert umaren_view.PRIMARY_EV_MINIMUM == 1.00
    assert umaren_view.PRIMARY_MAX_POINTS == 5
    assert umaren_view.PRIMARY_STAKE_YEN == 100
    assert umaren_view.PRIMARY_EV_LABEL == "予測EV"             # CONSERVATIVE 不採用なので「保守EV」は使わない


def test_umaren_primary_selection_applies_the_frozen_rule() -> None:
    def pair(a: str, b: str, *, odds: float, ev: float, model: str = umaren_view.MODEL_B) -> umaren_view.UmarenPair:
        return umaren_view.UmarenPair(a, b, f"馬{a}", f"馬{b}", 0.08, 0.05, 0.4, 10.0, 0.8, odds, ev, 1, 1, model)

    pairs = [
        pair("01", "02", odds=20.0, ev=1.40),      # 採用
        pair("01", "03", odds=35.0, ev=2.00),      # 30倍超なので除外
        pair("01", "04", odds=10.0, ev=0.99),      # EV1.00未満なので除外
        pair("01", "05", odds=25.0, ev=1.20),      # 採用
        pair("01", "06", odds=12.0, ev=1.05),      # 採用
        pair("01", "07", odds=12.0, ev=1.04),      # 採用
        pair("01", "08", odds=12.0, ev=1.03),      # 採用（ここで5点）
        pair("01", "09", odds=12.0, ev=1.02),      # 6点目は切る
        pair("02", "03", odds=12.0, ev=9.99, model=umaren_view.MODEL_A),   # A版は使わない
    ]
    selected = umaren_view.select_primary(pairs)
    assert [(p.horse_a, p.horse_b) for p in selected] == [("01", "02"), ("01", "05"), ("01", "06"), ("01", "07"), ("01", "08")]
    assert len(selected) == umaren_view.PRIMARY_MAX_POINTS
    assert all(p.predicted_final_odds <= 30.0 and p.ev_projected >= 1.00 for p in selected)
    assert umaren_view.primary_tickets(selected).count("5点") == 1 and "500円" in umaren_view.primary_tickets(selected)


def test_umaren_tab_shows_primary_first_and_research_is_collapsed(app_env, demo_db: Path) -> None:
    _insert_umaren(demo_db, key(1))
    at = _run(app_env, demo_db, tab=UMAREN_TAB)
    assert not at.exception
    body = _text(at)
    assert umaren_view.PRIMARY_STRATEGY_NAME in body and umaren_view.PRIMARY_SUMMARY in body
    assert "点数" in body and "金額" in body
    # 研究用の版切替は残すが、折りたたみの中（primary の説明より後ろ）に置く
    assert body.index(umaren_view.PRIMARY_SUMMARY) < body.index("主軸")
    assert at.radio(key="umaren_model") is not None


def test_umaren_ui_does_not_offer_rejected_research_options(app_env, demo_db: Path) -> None:
    """不採用（Kelly・chaos filter・preset・EV ceiling・脚質補正・Top2 residual）を選択肢として出さない。"""
    _insert_umaren(demo_db, key(1))
    at = _run(app_env, demo_db, tab=UMAREN_TAB)
    body = _text(at)
    labels = [w.label for w in list(at.radio) + list(at.selectbox) + list(at.multiselect)]
    for forbidden in ("Kelly", "kelly", "chaos", "カオス", "VOLATILE", "HARD", "ceiling", "上限EV", "保守EV", "脚質", "Top2"):
        assert forbidden not in body, forbidden
        assert all(forbidden not in (label or "") for label in labels), forbidden


# ---------------------------------------------------------------------------------------------------------
# 単勝: どの時点の予測か・取得状態・オッズ変化
# ---------------------------------------------------------------------------------------------------------


def test_win_tab_shows_which_timepoint_and_slot_status(app_env, demo_db: Path) -> None:
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    at = _run(app_env, demo_db)
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    body = _text(at)
    assert "kbx-slot" in body and "表示中:" in body
    for slot in ("30分前", "20分前", "10分前", "5分前"):
        assert slot in body, slot


def test_win_tab_shows_odds_drift_from_current_to_projected(app_env, demo_db: Path) -> None:
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    at = _run(app_env, demo_db)
    at.button(key=f"open-{key(1)}").click().run()
    body = _text(at)
    assert "kbx-drift" in body and "→" in body


def test_odds_drift_html_formats_change() -> None:
    assert mobile_ui.odds_drift_html(8.9, 8.2) == (
        '<span class="kbx-drift">8.9 → 8.2 <span class="kbx-down">-7.9%</span></span>')
    assert "kbx-up" in mobile_ui.odds_drift_html(8.0, 9.0)
    assert mobile_ui.odds_drift_html(None, 8.0) == "" and mobile_ui.odds_drift_html(0, 8.0) == ""


def test_no_assertive_purchase_wording_anywhere(app_env, demo_db: Path) -> None:
    """「買い」「絶対」「鉄板」などの断定表現を出さない（要件7）。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    at = _run(app_env, demo_db)
    at.button(key=f"open-{key(1)}").click().run()
    body = _text(at).replace("買い目", "")
    for forbidden in ("絶対", "鉄板", "確実", "必ず当", "勝負"):
        assert forbidden not in body, forbidden


# ---------------------------------------------------------------------------------------------------------
# WIN5: 11時スナップショットが primary・3つの時刻を別々に
# ---------------------------------------------------------------------------------------------------------


def test_win5_snapshot_is_primary_with_three_separate_timestamps(app_env, demo_db: Path, no_generation) -> None:
    prediction_id = _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    _insert_win5_ev_snapshot(demo_db, prediction_id, ai_predicted_at="2026-09-19T10:54:00+09:00",
                             odds_acquired_at="2026-09-19T11:05:00+09:00",
                             decision_confirmed_at="2026-09-19T11:05:30+09:00")
    at = _run(app_env, demo_db, tab="WIN5")
    assert not at.exception
    body = _text(at)
    assert "11時スナップショット" in body
    for label in ("AI予測", "オッズ", "判断snapshot"):
        assert label in body, label
    assert "10:54" in body and "11:05" in body
    assert "点数" in body and "金額" in body


def test_win5_defaults_to_ev_mode_when_snapshot_exists(app_env, demo_db: Path, no_generation) -> None:
    """11時スナップショットができている日は、既定が期待値重視になり「オッズ取得待ち」が出ない。"""
    prediction_id = _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    _insert_win5_ev_snapshot(demo_db, prediction_id, ai_predicted_at="2026-09-19T10:54:00+09:00",
                             odds_acquired_at="2026-09-19T11:05:00+09:00",
                             decision_confirmed_at="2026-09-19T11:05:30+09:00")
    at = _run(app_env, demo_db, tab="WIN5")
    assert at.radio(key="win5_mode").value == "期待値重視"
    assert "現在オッズ取得後に利用できます" not in _text(at)


def test_win5_without_snapshot_keeps_probability_mode(app_env, demo_db: Path, no_generation) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _run(app_env, demo_db, tab="WIN5")
    assert not at.exception
    assert at.radio(key="win5_mode").value == "勝率重視"
    assert "11時スナップショット" not in _text(at)


def test_win5_empty_state(app_env, demo_db: Path, no_generation) -> None:
    _insert_win5_races(demo_db)
    at = _run(app_env, demo_db, tab="WIN5")
    assert not at.exception and "まだ WIN5 の買い目がありません" in _text(at)


# ---------------------------------------------------------------------------------------------------------
# 撮影モード（内部情報を映さない）
# ---------------------------------------------------------------------------------------------------------


def test_filming_toggle_exists_and_defaults_off(app_env, demo_db: Path) -> None:
    at = _run(app_env, demo_db)
    toggle = at.toggle(key=mobile_ui.FILMING_STATE_KEY)
    assert toggle.value is False


def test_redact_hides_paths_users_hashes_and_secrets() -> None:
    filming_text = mobile_ui.redact(
        r"C:\Users\SAMPLE_USER\Documents\keiba-ai\data\processed\keiba.db api_key=abcd1234 "
        "0123456789abcdef0123 /home/someone/models/base_model.joblib timepoint-v8-live-20260921-201904",
        filming=True)
    for secret in ("SAMPLE_USER", "keiba.db", "api_key=abcd1234", "0123456789abcdef0123",
                   "/home/someone", "timepoint-v8-live-20260921-201904"):
        assert secret not in filming_text, secret
    assert mobile_ui.REDACTED in filming_text
    # 撮影モードOFFでは何も変えない
    assert mobile_ui.redact("C:\\Users\\SAMPLE_USER", filming=False) == "C:\\Users\\SAMPLE_USER"


def test_error_message_is_generic_in_filming_mode() -> None:
    detailed = "データベースが見つかりません（C:\\Users\\SAMPLE_USER\\keiba.db）"
    assert mobile_ui.error_message(detailed, filming=False) == detailed
    generic = mobile_ui.error_message(detailed, filming=True)
    assert "SAMPLE_USER" not in generic and "keiba.db" not in generic and "失敗" in generic


def test_model_label_hides_internal_version_in_filming_mode() -> None:
    assert mobile_ui.model_label("timepoint-v8-live-20260921-201904", filming=False, friendly="モデル 単勝AI v8") == (
        "モデル 単勝AI v8（timepoint-v8-live-20260921-201904）")
    assert mobile_ui.model_label("timepoint-v8-live-20260921-201904", filming=True, friendly="モデル 単勝AI v8") == "モデル 単勝AI v8"


@pytest.mark.parametrize("tab", TABS)
def test_filming_mode_hides_secrets_on_every_tab(app_env, demo_db: Path, tab: str, no_generation) -> None:
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    _insert_umaren(demo_db, key(1))
    prediction_id = _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    _insert_win5_ev_snapshot(demo_db, prediction_id, ai_predicted_at="2026-09-19T10:54:00+09:00",
                             odds_acquired_at="2026-09-19T11:05:00+09:00",
                             decision_confirmed_at="2026-09-19T11:05:30+09:00")
    at = _run(app_env, demo_db, filming=True, tab=tab)
    assert not at.exception
    body = _text(at)
    for marker in SECRET_MARKERS:
        assert marker not in body, marker


def test_filming_mode_hides_model_versions_and_research_backtests(app_env, demo_db: Path) -> None:
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    at = _run(app_env, demo_db, filming=True)
    body = _text(at)
    assert "モデル 単勝AI v8" not in body or "timepoint-v" not in body      # 版の内部名は出さない
    assert "バックテスト" not in body                                        # 研究用の成績は出さない
    at.button(key=f"open-{key(1)}").click().run()
    detail = _text(at)
    assert "timepoint-v" not in detail and "win-hgb" not in detail


def test_filming_mode_still_shows_racing_information(app_env, demo_db: Path) -> None:
    """撮影モードでも競馬情報・AI予測・オッズ・EV・更新時刻は出る（隠しすぎない）。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    at = _run(app_env, demo_db, filming=True)
    at.button(key=f"open-{key(1)}").click().run()
    body = _text(at)
    for required in ("AI勝率", "オッズ", "最終更新", "東京"):
        assert required in body, required


# ---------------------------------------------------------------------------------------------------------
# 自動更新（DBを読むだけ・取得や予測はしない）
# ---------------------------------------------------------------------------------------------------------


def test_auto_refresh_is_read_only_and_does_not_modify_db(app_env, demo_db: Path) -> None:
    import hashlib

    before = hashlib.sha256(demo_db.read_bytes()).hexdigest()
    at = _run(app_env, demo_db)
    at.button(key="refresh").click().run()
    at.radio(key="tab").set_value(UMAREN_TAB).run()
    assert not at.exception
    assert hashlib.sha256(demo_db.read_bytes()).hexdigest() == before
