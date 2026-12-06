"""v9 shadow の特徴量ビルダー（本番推論用）。**v8本番・run-timepointsには一切書き込まない。読むだけ。**

研究（`odds_momentum.py`）と同じ定義を、本番で実際に使える形で再実装する。研究は `market_edge_data.pkl`
（オフラインのキャッシュ）から作ったが、本番はキャッシュを持たないので、**保存済みの `timepoint_odds`**
（run-timepoints が各時点で保存した、発表時刻<=発走-N分の公式オッズ。既に PIT 安全）から直接組み立てる。
新しい JV-Link 取得はしない（読むのは自分の DB だけ）。

- horizon="10": 30/20/10分前の timepoint_odds だけを使う。5分前の行は**クエリの時点で除外**する。
- horizon="5": 30/20/10/5分前を使う。

v8 のロジットは、run-timepoints が保存した `timepoint_predictions`（参照時点・完了済み）の `win_probability` から作る
（v8本体の232特徴量ぶんの情報を、その1つの確率値として引き継ぐ。v9 はこれを起点にした残差補正）。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

FLOOR = 1e-12
SLOTS_FOR_HORIZON: dict[str, tuple[str, ...]] = {"10": ("30", "20", "10"), "5": ("30", "20", "10", "5")}
# feature_columns() が返す列は、この関数が計算する列名と1対1で一致させる（研究 odds_momentum.py の命名を踏襲）
FEATURE_COLUMNS: dict[tuple[str, str], tuple[str, ...]] = {
    ("10", "b_simple"): ("log_odds_ref", "rank_ref", "market_share_ref", "log_ratio_30_to_20", "log_ratio_20_to_10",
                        "log_ratio_30_to_10", "market_share_change_30_to_20", "market_share_change_20_to_10",
                        "market_share_change_30_to_10"),
    ("10", "c_relative"): ("log_odds_ref", "rank_ref", "market_share_ref", "momentum_rank_in_race", "momentum_dev_from_race_mean",
                          "momentum_x_prior_rank", "momentum_x_prior_level"),
    ("5", "c_relative"): ("log_odds_ref", "rank_ref", "market_share_ref", "momentum_rank_in_race", "momentum_dev_from_race_mean",
                         "momentum_x_prior_rank", "momentum_x_prior_level"),
}


@dataclass(frozen=True)
class LiveColumns:
    """1レースぶんの、計算済みの全列（水準・モメンタム）。recorder はこれを1回だけ作り、win_residual /
    final_odds_baseline / final_odds_momentum の3モデルそれぞれの特徴量を matrix() で切り出す（DBへは1回しか問い合わせない）。"""

    race_id: str
    horse_numbers: list[str]
    columns: dict[str, np.ndarray]
    v8_probability: np.ndarray       # (n_horses,)
    current_odds: np.ndarray         # 参照時点のオッズ（n_horses,）
    momentum_log_ratio_ref: np.ndarray   # 監査用: 30→参照時点の log 比
    momentum_rank_in_race: np.ndarray    # 監査用: レース内の相対モメンタム順位
    win_model_version: str
    win_predicted_at: str
    odds_announced_at: dict[str, str]    # slot -> 発表時刻（最新）

    def matrix(self, feats: tuple[str, ...] | list[str]) -> np.ndarray:
        """指定した列名の並びで特徴量行列を組み立てる。学習時に保存した features の並びをそのまま渡すこと。"""
        return np.column_stack([self.columns[name] for name in feats])


@dataclass(frozen=True)
class LiveFeatures:
    race_id: str
    horse_numbers: list[str]
    x: np.ndarray                    # (n_horses, n_features)
    v8_probability: np.ndarray       # (n_horses,)
    current_odds: np.ndarray         # 参照時点のオッズ（n_horses,）
    momentum_log_ratio_ref: np.ndarray   # 監査用: 30→参照時点の log 比
    momentum_rank_in_race: np.ndarray    # 監査用: レース内の相対モメンタム順位
    win_model_version: str
    win_predicted_at: str
    odds_announced_at: dict[str, str]    # slot -> 発表時刻（最新）


def load_win_v8(conn: sqlite3.Connection, race_id: str, horizon: str) -> tuple[dict[str, float], str, str] | None:
    """参照時点（horizon）のv8予測（完了済みのものだけ）。(馬番→勝率, model_version, predicted_at)。"""
    run = conn.execute("SELECT status FROM timepoint_runs WHERE race_id=? AND slot=?", (race_id, horizon)).fetchone()
    if run is None or run[0] != "completed":
        return None
    rows = conn.execute("SELECT horse_number, win_probability, model_version, predicted_at FROM timepoint_predictions"
                        " WHERE race_id=? AND slot=? ORDER BY prediction_id", (race_id, horizon)).fetchall()
    if not rows:
        return None
    latest_version = rows[-1][2]
    picked = [r for r in rows if r[2] == latest_version]
    return {str(r[0]).zfill(2): float(r[1]) for r in picked}, latest_version, picked[-1][3]


def load_timepoint_odds(conn: sqlite3.Connection, race_id: str, horizon: str) -> dict[str, pd.DataFrame]:
    """race_id の対象slot（horizonに応じて30/20/10または30/20/10/5）ぶんの timepoint_odds を読む。5分前候補でも、
    このクエリ自体は slot IN (...) で絞るので、10分前候補が誤って5分前の行を読むことは無い（呼び出し側が渡す
    slots で決まる。10分前候補には '5' を渡さない）。
    """
    slots = SLOTS_FOR_HORIZON[horizon]
    marks = ",".join("?" for _ in slots)
    rows = pd.read_sql_query(
        f"SELECT slot, horse_number, odds, odds_status, announced_at FROM timepoint_odds WHERE race_id=? AND slot IN ({marks})",
        conn, params=(race_id, *slots))
    return {slot: rows[rows["slot"] == slot].set_index("horse_number") for slot in slots}


def build_live_columns(conn: sqlite3.Connection, race_id: str, horizon: str) -> LiveColumns | None:
    """1レースぶんの、計算済みの全列。必要な入力（v8予測・全時点のオッズ）が揃っていなければ None。
    horizon="10" では by_slot は30/20/10しか持たない（load_timepoint_odds がSQLで絞る）ので、5分前の値は
    そもそもこの関数の中に一度も存在しない（構造的に混入できない）。"""
    win = load_win_v8(conn, race_id, horizon)
    if win is None:
        return None
    win_probs, win_version, win_at = win
    by_slot = load_timepoint_odds(conn, race_id, horizon)
    ref = SLOTS_FOR_HORIZON[horizon][-1]
    common_numbers = sorted(set(win_probs) & set(by_slot[ref].index))
    if len(common_numbers) < 2:
        return None
    for slot, frame in by_slot.items():
        ok = frame.loc[frame.index.isin(common_numbers), "odds_status"]
        usable = set(ok[ok == "ok"].index)
        common_numbers = sorted(set(common_numbers) & usable) if slot == ref else common_numbers
    if len(common_numbers) < 2:
        return None

    def odds_of(slot: str) -> np.ndarray:
        frame = by_slot[slot]
        return np.array([float(frame.loc[n, "odds"]) if n in frame.index and frame.loc[n, "odds_status"] == "ok" else np.nan
                         for n in common_numbers])

    odds = {slot: odds_of(slot) for slot in SLOTS_FOR_HORIZON[horizon]}
    log_odds = {slot: np.log(odds[slot]) for slot in odds}
    inv = {slot: 1.0 / odds[slot] for slot in odds}
    share = {slot: inv[slot] / np.nansum(inv[slot]) for slot in inv}
    rank = {slot: pd.Series(odds[slot]).rank(method="first").to_numpy() for slot in odds}

    def log_ratio(a: str, b: str) -> np.ndarray:
        return log_odds[b] - log_odds[a]

    momentum_ref = log_ratio("30", ref)
    order = pd.Series(momentum_ref).rank(method="first").to_numpy()
    dev = momentum_ref - np.nanmean(momentum_ref)
    prior_rank, prior_level = rank["30"], log_odds["30"]

    columns: dict[str, np.ndarray] = {
        "log_odds_ref": log_odds[ref], "rank_ref": rank[ref], "market_share_ref": share[ref],
        "momentum_rank_in_race": order, "momentum_dev_from_race_mean": dev,
        "momentum_x_prior_rank": momentum_ref * prior_rank, "momentum_x_prior_level": momentum_ref * prior_level,
    }
    if "20" in odds:
        columns["log_ratio_30_to_20"] = log_ratio("30", "20")
        columns["market_share_change_30_to_20"] = share["20"] - share["30"]
    if "10" in odds:
        columns["log_ratio_20_to_10"] = log_ratio("20", "10")
        columns["log_ratio_30_to_10"] = log_ratio("30", "10")
        columns["market_share_change_20_to_10"] = share["10"] - share["20"]
        columns["market_share_change_30_to_10"] = share["10"] - share["30"]

    v8p = np.array([win_probs[n] for n in common_numbers])
    announced = {slot: str(by_slot[slot].loc[common_numbers[0], "announced_at"]) if common_numbers[0] in by_slot[slot].index else ""
                for slot in by_slot}
    return LiveColumns(race_id, common_numbers, columns, v8p, odds[ref], momentum_ref, order, win_version, win_at, announced)


def build_live_features(conn: sqlite3.Connection, race_id: str, horizon: str, variant: str) -> LiveFeatures | None:
    """1レースぶんの推論用特徴量（1つのvariant分だけ）。必要な入力が揃っていなければ None。"""
    live = build_live_columns(conn, race_id, horizon)
    if live is None:
        return None
    x = live.matrix(FEATURE_COLUMNS[(horizon, variant)])
    return LiveFeatures(live.race_id, live.horse_numbers, x, live.v8_probability, live.current_odds,
                        live.momentum_log_ratio_ref, live.momentum_rank_in_race, live.win_model_version,
                        live.win_predicted_at, live.odds_announced_at)
