"""馬連タブ（研究表示のみ）の読取り処理。保存済みの umaren_predictions を読むだけで、DB には一切書かない。

- 対象は「5分前の馬連予測が保存済みのレース」だけ。
- 版は A（現行）と B（λ補正＋EV_projected）の2つ。保存済みの行をそのまま並べ、値は再計算しない。
- 表は umaren_predictions（と、馬名・レース名を引く jv_races / timepoint_predictions）だけを SELECT する。
  テーブルや列が無い古い DB でも例外にしない（「まだ記録されていません」の表示になる）。
- 研究中の表示で、購入ルールは採用していない。画面から投票はできない。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

MODEL_A = "umaren-pl-v8adj-g080-v1"
MODEL_B = "umaren-pl-v8adj-g080-lam065-m3-v1"
# 表示上の主軸: Bは「予測最終オッズ ＋ EV_projected」。Aは予測最終オッズを持たないため「現在オッズのみ」参考表示。
# A/Bという文字だけでなく、何が違うのかを常に併記する（要件8）
LABELS: dict[str, str] = {MODEL_B: "B（予測最終オッズ対応）", MODEL_A: "A（現在オッズのみ）"}
DESCRIPTIONS: dict[str, str] = {
    MODEL_B: "B: λ補正＋予測最終オッズ。主軸は予測最終オッズ＋EV_projected（5分前現在オッズ＋EV_currentは参考）",
    MODEL_A: "A: 現行。predicted_final_odds・EV_projected は無く、現在オッズ＋EV_current だけの参考表示",
}
ORDER: tuple[str, ...] = (MODEL_B, MODEL_A)      # 初期表示は B（予測最終オッズ対応）
MISSING = "--"           # predicted_final_odds / EV_projected が欠損・非対応のときの表示。EV_current へは絶対にフォールバックしない
TOP_CHOICES: tuple[int, ...] = (3, 5, 10)
EMPTY_MESSAGE = "馬連予測はまだ記録されていません"
NOTICE = "研究中・購入ルール未採用（参考表示です。この画面から投票はできません）"
RANK_EV = "ev"
RANK_PROB = "prob"
RANK_MODES: tuple[str, ...] = (RANK_EV, RANK_PROB)     # 初期表示は期待値順
# 「期待値順」は B では EV_projected 降順（保存済みの ev_rank がそのままそれを表す）。
# A には EV_projected が無いため、同じ並びを「現在EV順（研究比較）」と別名にし、B の期待値ランキングとは混同させない（要件7）
RANK_MODE_LABELS_BY_MODEL: dict[tuple[str, str], str] = {
    (RANK_EV, MODEL_B): "期待値順（予測EV）", (RANK_EV, MODEL_A): "現在EV順（研究比較）",
    (RANK_PROB, MODEL_B): "AI的中確率順", (RANK_PROB, MODEL_A): "AI的中確率順",
}
RANK_LABELS_BY_MODEL: dict[tuple[str, str], str] = {
    (RANK_EV, MODEL_B): "予測EV順位", (RANK_EV, MODEL_A): "現在EV順位",
    (RANK_PROB, MODEL_B): "AI的中確率順位", (RANK_PROB, MODEL_A): "AI的中確率順位",
}


def rank_mode_label(mode: str, version: str) -> str:
    return RANK_MODE_LABELS_BY_MODEL.get((mode, version), RANK_MODE_LABELS_BY_MODEL[(mode, MODEL_B)])


def rank_label(mode: str, version: str) -> str:
    return RANK_LABELS_BY_MODEL.get((mode, version), RANK_LABELS_BY_MODEL[(mode, MODEL_B)])


@dataclass(frozen=True)
class UmarenPair:
    horse_a: str
    horse_b: str
    name_a: str
    name_b: str
    pair_probability: float
    market_probability: float
    edge: float
    odds: float
    ev_current: float
    predicted_final_odds: float | None
    ev_projected: float | None
    ev_rank: int
    probability_rank: int              # AI的中確率（pair_probability）の降順順位。保存済みの列ではなく、その場で並べ替えて付ける
    model_version: str

    def rank(self, mode: str) -> int:
        return self.ev_rank if mode == RANK_EV else self.probability_rank


@dataclass
class UmarenRace:
    race_key: str
    race_id: str
    place_name: str
    race_number: str
    race_name: str
    post_time: str                     # HH:MM
    frozen_at: str                     # 予測を凍結した時刻 HH:MM:SS
    odds_announced_at: str             # 馬連オッズの発表 HH:MM
    n_horses: int
    complete: bool
    pairs: dict[str, list[UmarenPair]] = field(default_factory=dict)   # model_version → 全組（EV順位の昇順）。表示側で並べ替えて上位を切り出す
    pair_counts: dict[str, int] = field(default_factory=dict)          # model_version → その版の全組数


@dataclass
class UmarenView:
    race_date: str
    races: list[UmarenRace]
    versions: tuple[str, ...]          # この日に記録がある版

    @property
    def empty(self) -> bool:
        return not self.races


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def _hhmm(value: object, *, seconds: bool = False) -> str:
    text = "" if value is None else str(value)
    if "T" not in text:
        return MISSING
    clock = text.split("T", 1)[1]
    return clock[:8] if seconds else clock[:5]


def _names(conn: sqlite3.Connection, race_id: str) -> dict[str, str]:
    """馬番 → 馬名。5分前の単勝予測に入っている名前を優先し、無ければ出馬表（jv_runners）から。"""
    names: dict[str, str] = {}
    try:
        if "horse_name" in _table_columns(conn, "jv_runners"):
            for number, name in conn.execute("SELECT horse_number, horse_name FROM jv_runners WHERE race_id = ?", (race_id,)):
                if name:
                    names[str(number).zfill(2)] = str(name)
    except sqlite3.Error:
        pass
    try:
        for number, name in conn.execute("SELECT horse_number, horse_name FROM timepoint_predictions WHERE race_id = ? AND slot = '5'", (race_id,)):
            if name:
                names[str(number).zfill(2)] = str(name)
    except sqlite3.Error:
        pass
    return names


def umaren_view(conn: sqlite3.Connection, race_date: str) -> UmarenView:
    """race_date の、5分前の馬連予測が保存済みのレースを、発走時刻順に返す。DB は読むだけ。

    各レース・各版の組は**全件**返す（上位だけに絞らない）。EV順位・AI的中確率順位は、どちらも記録時に保存済みの
    ev_rank / probability_rank をそのまま使う（並べ替え直しも再計算もしない）。
    表示側（app.py）が、選んだ順位モードと件数（3/5/10）で上位を切り出す。
    """
    empty = UmarenView(race_date, [], ())
    try:
        columns = _table_columns(conn, "umaren_predictions")
    except sqlite3.Error:
        return empty
    if not columns:
        return empty
    optional = {name: (name if name in columns else "NULL") for name in ("predicted_final_odds", "ev_projected")}
    rows = conn.execute(
        f"""SELECT race_id, post_time, prediction_timestamp, odds_announced_at, n_horses, complete, model_version, horse_a, horse_b,
                   pair_probability, market_probability, edge, current_umaren_odds, ev_current, {optional['predicted_final_odds']},
                   {optional['ev_projected']}, ev_rank, probability_rank
            FROM umaren_predictions WHERE race_date = ? AND slot = '5' AND model_version IN (?, ?)
            ORDER BY race_id, model_version, ev_rank""", (race_date, MODEL_A, MODEL_B)).fetchall()
    if not rows:
        return empty
    meta: dict[str, tuple[str, str, str, int, bool]] = {}
    grouped: dict[str, dict[str, list[tuple]]] = {}
    for row in rows:
        race_id, post_time, stamp, announced, n_horses, complete, version = row[:7]
        meta.setdefault(race_id, (post_time, stamp, announced, int(n_horses), bool(complete)))
        grouped.setdefault(race_id, {}).setdefault(version, []).append(row[7:])
    races: list[UmarenRace] = []
    for race_id, by_version in grouped.items():
        post_time, stamp, announced, n_horses, complete = meta[race_id]
        info = conn.execute("SELECT race_key, place_name, race_number, COALESCE(race_name_short10, race_name, '') FROM jv_races WHERE race_id = ?",
                            (race_id,)).fetchone()
        key, place, number, name = info if info else (race_id, "", race_id[-2:], "")
        names = _names(conn, race_id)
        race = UmarenRace(str(key), race_id, str(place or ""), str(number or ""), str(name or ""), _hhmm(post_time), _hhmm(stamp, seconds=True),
                          _hhmm(announced), n_horses, complete)
        for version, items in by_version.items():
            race.pair_counts[version] = len(items)
            race.pairs[version] = [
                UmarenPair(a, b, names.get(a, MISSING), names.get(b, MISSING), float(p), float(q), float(edge), float(odds), float(evc),
                           None if pf is None else float(pf), None if evp is None else float(evp), int(ev_rank), int(prob_rank), version)
                for a, b, p, q, edge, odds, evc, pf, evp, ev_rank, prob_rank in items]
        races.append(race)
    races.sort(key=lambda r: (r.post_time, r.race_key))
    versions = tuple(v for v in ORDER if any(v in r.pairs for r in races))
    return UmarenView(race_date, races, versions)


def select_top(pairs: list[UmarenPair], mode: str, top_n: int) -> list[UmarenPair]:
    """選んだ順位モード（期待値順／AI的中確率順）で並べ替え、上位 top_n 件を切り出す。保存済みの値を並べ替えるだけ。"""
    return sorted(pairs, key=lambda pair: pair.rank(mode))[:top_n]


# ---- 表示用の文字列（HTML。Streamlit に依存しない） ------------------------------------------------------------------

CSS = """
<style>
.kb-umbanner {background: #fff3e0; color: #7a3e00; border: 2px solid #ff9800; border-radius: .5rem; padding: .5rem .7rem; margin: .4rem 0;
  font-weight: 700; overflow-wrap: anywhere;}
.kb-umnote {font-size: .8rem; color: #666; line-height: 1.5; overflow-wrap: anywhere; margin: .2rem 0;}
.kb-umrace {font-size: 1.05rem; font-weight: 700; margin: .9rem 0 .1rem 0; border-bottom: 2px solid #ccc; overflow-wrap: anywhere;}
.kb-umcard {border: 1px solid #ffcc80; border-radius: .5rem; padding: .4rem .6rem; margin: .3rem 0; overflow-wrap: anywhere; max-width: 100%;}
.kb-umtop {border: 3px solid #ff9800; background: #fff8e1;}
.kb-umvals {font-size: .93rem; display: flex; flex-wrap: wrap; gap: .1rem .8rem; margin-top: .1rem;}
.kb-umvals b {font-size: 1.02rem;}
.kb-umnum {display: inline-block; min-width: 1.7rem; text-align: center; font-weight: 700; border: 1px solid #333; border-radius: .3rem; margin-right: .2rem;}
.kb-umrank {display: inline-block; font-size: .8rem; font-weight: 700; color: #fff; background: #ef6c00; border-radius: .3rem; padding: 0 .4rem; margin-right: .4rem;}
.kb-umver {display: inline-block; font-size: .78rem; font-weight: 700; padding: 0 .35rem; border-radius: .3rem; border: 1px solid #999; margin-left: .3rem;}
.kb-umnames {margin-top: .15rem;}
/* 主軸（AI的中確率・予測最終オッズ・予測EV）を、参考情報より視覚的に強くする。数値の主従関係を表すだけで、特定の選択を勧める強調ではない */
.kb-umprimary {display: flex; flex-wrap: wrap; gap: .2rem 1rem; margin-top: .3rem; padding: .3rem .1rem; border-top: 1px dashed #ffcc80;}
.kb-umprow {display: flex; flex-direction: column;}
.kb-umplabel {font-size: .75rem; color: #7a3e00;}
.kb-umpval {font-size: 1.15rem; font-weight: 800; color: #1a1d23;}
.kb-umchange {font-size: .82rem; color: #7a3e00; margin-top: .1rem; overflow-wrap: anywhere;}
.kb-umsecondary {font-size: .8rem; color: #777; display: flex; flex-wrap: wrap; gap: .1rem .7rem; margin-top: .35rem; padding-top: .25rem; border-top: 1px solid #eee;}
.kb-umsecondary b {font-size: .85rem; font-weight: 600; color: #555;}
.kb-umsecondary .kb-umslabel {color: #999;}
@media (prefers-color-scheme: dark) {
  .kb-umbanner {background: #3b2a12; color: #ffcc80;}
  .kb-umtop {background: #3a2c10;}
  .kb-umnote {color: #aaa;}
  .kb-umplabel {color: #ffcc80;}
  .kb-umpval {color: #e9ebef;}
  .kb-umchange {color: #ffcc80;}
  .kb-umsecondary {color: #999; border-top-color: #333;}
  .kb-umsecondary b {color: #bbb;}
}
</style>
"""


def _esc(value: object) -> str:
    import html

    return html.escape("" if value is None else str(value))


def _num(value: float | None, fmt: str) -> str:
    return MISSING if value is None else format(value, fmt)


def _odds_change_line(pair: UmarenPair) -> str:
    """5分前現在オッズ → 予測最終オッズ の変化（predicted_final_odds / odds - 1）。B かつ両方の値がある組だけ出す。煽らない表現。"""
    if pair.predicted_final_odds is None or pair.odds is None or pair.odds <= 0:
        return ""
    pct = (pair.predicted_final_odds / pair.odds - 1) * 100
    return (f'<div class="kb-umchange">5分前 {pair.odds:.1f}倍 → 予測最終 {pair.predicted_final_odds:.1f}倍予想'
            f'（{pct:+.1f}%）</div>')


def pair_card(pair: UmarenPair, mode: str = RANK_EV) -> str:
    """1組分のカード。スマホ幅で折り返し、横スクロールしない。

    主軸（上段・太字）は常に AI的中確率・予測最終オッズ・予測EV（EV_projected）。B に無ければ必ず「--」で、
    5分前現在オッズ・EV_current へ勝手にフォールバックしない。5分前現在オッズ・EV_current・市場確率・edge は
    参考情報として下段に小さく出す。mode で見出しの順位表記（予測EV順位／現在EV順位／AI的中確率順位）が変わる。
    """
    label = LABELS.get(pair.model_version, "?")
    rank = pair.rank(mode)
    top = " kb-umtop" if rank == 1 else ""
    edge = MISSING if pair.edge is None else f"{pair.edge:+.2f}"
    is_b = pair.model_version == MODEL_B
    final_odds_text = _num(pair.predicted_final_odds, ".1f") + ("倍" if pair.predicted_final_odds is not None else "")
    ev_projected_text = _num(pair.ev_projected, ".2f")
    change_line = _odds_change_line(pair) if is_b else ""
    return (
        f'<div class="kb-umcard{top}">'
        f'<div><span class="kb-umrank">{rank_label(mode, pair.model_version)} {rank}位</span>'
        f'<span class="kb-umnum">{_esc(pair.horse_a)}</span>-<span class="kb-umnum">{_esc(pair.horse_b)}</span>'
        f'<span class="kb-umver" title="{_esc(pair.model_version)}">{label}</span></div>'
        f'<div class="kb-umnames"><b>{_esc(pair.name_a)}</b> － <b>{_esc(pair.name_b)}</b></div>'
        f'<div class="kb-umprimary">'
        f'<div class="kb-umprow"><span class="kb-umplabel">AI的中確率</span><span class="kb-umpval">{pair.pair_probability * 100:.2f}%</span></div>'
        f'<div class="kb-umprow"><span class="kb-umplabel">予測最終オッズ</span><span class="kb-umpval">{final_odds_text}</span></div>'
        f'<div class="kb-umprow"><span class="kb-umplabel">予測EV</span><span class="kb-umpval">{ev_projected_text}</span></div>'
        f'</div>{change_line}'
        f'<div class="kb-umsecondary">'
        f'<span><span class="kb-umslabel">5分前オッズ</span> <b>{_num(pair.odds, ".1f")}</b>倍</span>'
        f'<span><span class="kb-umslabel">現在EV</span> <b>{_num(pair.ev_current, ".2f")}</b></span>'
        f'<span><span class="kb-umslabel">市場確率</span> <b>{pair.market_probability * 100:.2f}%</b></span>'
        f'<span><span class="kb-umslabel">edge</span> <b>{edge}</b></span>'
        f'</div>'
        f'</div>'
    )


def race_heading(race: UmarenRace) -> str:
    place = f"{race.place_name} " if race.place_name else ""
    number = race.race_number.lstrip("0") or race.race_number
    title = f"{place}{number}R {race.post_time} {race.race_name}".strip()
    warn = "" if race.complete else "（組が不完全: 取消などで一部の組は対象外）"
    return (f'<div class="kb-umrace">{_esc(title)}</div>'
            f'<div class="kb-umnote">予測を凍結 {_esc(race.frozen_at)} ・ 馬連オッズ発表 {_esc(race.odds_announced_at)} ・ 頭数 {race.n_horses}頭{_esc(warn)}</div>')

# ---------------------------------------------------------------------------------------------------------
# 明日の実戦 primary（2026-09-26 freeze。研究では A PROJECTED 維持と決まった仕様をそのまま表示する）
# ---------------------------------------------------------------------------------------------------------

PRIMARY_STRATEGY_NAME = "PROJECTED-V3"
PRIMARY_MODEL = MODEL_B                  # 現行V8→PL（λ補正＋M3の予測最終オッズ）
PRIMARY_ODDS_CAP = 30.0                  # predicted_final_odds <= 30.0
PRIMARY_EV_MINIMUM = 1.00                # EV_projected >= 1.00
PRIMARY_MAX_POINTS = 5                   # 最大5点
PRIMARY_STAKE_YEN = 100                  # 1点100円均等
PRIMARY_EV_LABEL = "予測EV"              # PROJECTED を採用したので「予測EV」（保守EVは使わない）
PRIMARY_SUMMARY = (f"{PRIMARY_STRATEGY_NAME}：予測最終オッズ{PRIMARY_ODDS_CAP:.0f}倍以下・"
                   f"{PRIMARY_EV_LABEL}{PRIMARY_EV_MINIMUM:.2f}以上・最大{PRIMARY_MAX_POINTS}点・1点{PRIMARY_STAKE_YEN}円均等")
PRIMARY_EMPTY = "この条件に合う組はありません（見送り）"
PRIMARY_WAITING = "PROJECTED-V3の記録待ち（5分前の予測が保存されると出ます）"


def select_primary(pairs: list[UmarenPair]) -> list[UmarenPair]:
    """凍結した選定ルールをそのまま適用する（予測最終オッズ30倍以下・予測EV1.00以上・予測EV降順・最大5点）。

    研究で不採用になった仕組み（Kelly・chaos filter・preset・EV ceiling・脚質補正・Top2 residual）は一切使わない。
    """
    eligible = [
        p for p in pairs
        if p.model_version == PRIMARY_MODEL and p.predicted_final_odds is not None and p.ev_projected is not None
        and p.predicted_final_odds <= PRIMARY_ODDS_CAP and p.ev_projected >= PRIMARY_EV_MINIMUM
    ]
    ordered = sorted(eligible, key=lambda p: (-p.ev_projected, p.horse_a, p.horse_b))
    return ordered[:PRIMARY_MAX_POINTS]


def primary_card(pair: UmarenPair, rank: int) -> str:
    """実戦用の1組カード（順位・馬番ペア・馬名ペア・AI的中確率・市場確率・5分前オッズ・予測最終オッズ・予測EV・選定方式）。"""
    top = " kbx-top" if rank == 1 else ""
    change = ""
    if pair.predicted_final_odds is not None and pair.odds:
        pct = (pair.predicted_final_odds / pair.odds - 1) * 100
        css = "kbx-down" if pct < -0.05 else "kbx-up" if pct > 0.05 else ""
        change = (f'<div class="kbx-drift">{pair.odds:.1f} → {pair.predicted_final_odds:.1f} '
                  f'<span class="{css}">{pct:+.1f}%</span></div>')
    return (
        f'<div class="kbx-card{top}">'
        f'<div class="kbx-rowtop"><span class="kbx-rank">{rank}位</span>'
        f'<span class="kbx-no">{_esc(pair.horse_a)}</span><span class="kbx-no">{_esc(pair.horse_b)}</span>'
        f'<span class="kbx-badge">{_esc(PRIMARY_STRATEGY_NAME)}</span></div>'
        f'<div class="kbx-hname">{_esc(pair.name_a)} － {_esc(pair.name_b)}</div>'
        f'<div class="kbx-nums">'
        f'<div class="kbx-num"><span class="kbx-nlab">AI的中確率</span>'
        f'<span class="kbx-nval">{pair.pair_probability * 100:.2f}%</span></div>'
        f'<div class="kbx-num"><span class="kbx-nlab">{_esc(PRIMARY_EV_LABEL)}</span>'
        f'<span class="kbx-nval">{_num(pair.ev_projected, ".2f")}</span></div>'
        f'<div class="kbx-num"><span class="kbx-nlab">予測最終オッズ</span>'
        f'<span class="kbx-nval kbx-mid">{_num(pair.predicted_final_odds, ".1f")}</span></div>'
        f'<div class="kbx-num"><span class="kbx-nlab">5分前オッズ</span>'
        f'<span class="kbx-nval kbx-mid">{_num(pair.odds, ".1f")}</span></div>'
        f'<div class="kbx-num"><span class="kbx-nlab">市場確率</span>'
        f'<span class="kbx-nval kbx-mid">{pair.market_probability * 100:.2f}%</span></div>'
        f'</div>{change}</div>'
    )


def primary_tickets(selected: list[UmarenPair]) -> str:
    """点数と100円換算金額を大きく出す。"""
    points = len(selected)
    return ('<div class="kbx-total">'
            f'<div class="kbx-num"><span class="kbx-nlab">点数</span><span class="kbx-nval">{points}点</span></div>'
            f'<div class="kbx-num"><span class="kbx-nlab">金額（1点{PRIMARY_STAKE_YEN}円）</span>'
            f'<span class="kbx-nval">{points * PRIMARY_STAKE_YEN:,}円</span></div></div>')
