"""発走の決まった時点（30/20/10分前、v7 では5分前も）だけオッズを取得して予測を更新し、スナップショットとして保存する。

- 時点の枠: 30分前枠 = [発走−30分, 発走−20分)、20分前枠 = [発走−20分, 発走−10分)、10分前枠 = [発走−10分, 発走−1分)。
  枠に入った最初の機会に1回だけ実行する（実取得時刻を記録する）。枠の時間内に実行できなければ missed として記録し、
  値を推測で埋めない。発走後に取得したオッズを10分前として保存しない（枠の終わりは発走の1分前）。
- 使うオッズ: 実行時刻（as_of）までに発表かつ取得された、発走時刻より前に発表された発走前のオッズ（O1 データ区分 1〜3）だけ。
  確定オッズ（4・5）・中止（9）・削除（0）は使わない。
- 状態管理（timepoint_runs）: completed の時点は二度と実行しない。failed・途中で止まった running は、枠の時間内なら再実行できる。
  オッズ・予測・状態の保存は1つのトランザクション（途中で止まっても半端な保存が残らない）。
- 保存（timepoint_odds / timepoint_predictions）は追記のみで、更新・削除は DB のトリガーで禁止。10分前の予測が最終予測（is_final=1）。
  発走後に予測・期待値を再計算しない（画面は保存済みの値をそのまま表示する）。
- 期待値 = AI勝率 × その時点の単勝オッズ（expected_value.rank_by_expected_value と同じ定義・同じ並び順）。
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from keiba_ai.expected_value import JST, rank_by_expected_value
from keiba_ai.history_schema import race_exclusion_reason
from keiba_ai.prediction_timing import race_start

SLOT_MINUTES: dict[str, int] = {"30": 30, "20": 20, "10": 10, "5": 5}
LAST_MARGIN_BEFORE_POST = timedelta(minutes=1)  # 最後の枠の終わり（発走の1分前）


@dataclass(frozen=True)
class SlotPlan:
    """使う時点の並び（発走から遠い順）と、どれを最終予測にするか。

    v5・v6 は 30/20/10 の3時点で10分前が最終、v7 は 30/20/10/5 の4時点で5分前が最終。
    5分前が取れなかったときは、保存済みの10分前を「表示上の最終予測」として使う（行は書き換えない）。
    """

    slots: tuple[str, ...]
    final_slot: str

    def label(self, slot: str) -> str:
        return "最終予測" if slot == self.final_slot else f"{slot}分前予測"

    def windows(self, post: datetime) -> list[SlotWindow]:
        windows = []
        for index, slot in enumerate(self.slots):
            planned = post - timedelta(minutes=SLOT_MINUTES[slot])
            following = self.slots[index + 1] if index + 1 < len(self.slots) else None
            end = post - timedelta(minutes=SLOT_MINUTES[following]) if following else post - LAST_MARGIN_BEFORE_POST
            windows.append(SlotWindow(slot, planned, end))
        return windows


THREE_SLOTS = SlotPlan(("30", "20", "10"), "10")          # v5・v6（10分前が最終予測）
FOUR_SLOTS = SlotPlan(("30", "20", "10", "5"), "5")       # v7（5分前が最終予測。10分前も履歴として残す）
DEFAULT_PLAN = THREE_SLOTS
SLOTS: tuple[str, ...] = THREE_SLOTS.slots                 # 後方互換（既存の呼び出し用）
SLOT_LABELS: dict[str, str] = {"30": "30分前予測", "20": "20分前予測", "10": "最終予測", "5": "最終予測"}
FINAL_SLOT = THREE_SLOTS.final_slot


def plan_for(slots: tuple[str, ...] | None = None, final_slot: str | None = None) -> SlotPlan:
    """候補のメタ情報から時点の並びを作る（未指定なら3時点）。"""
    if not slots:
        return DEFAULT_PLAN
    ordered = tuple(sorted((str(s) for s in slots), key=lambda s: -SLOT_MINUTES[str(s)]))
    return SlotPlan(ordered, str(final_slot or ordered[-1]))
STALE_RUNNING = timedelta(minutes=3)  # running のまま止まった実行は、この時間を過ぎたら再実行してよい
MAX_ATTEMPTS = 5
PRE_RACE_ODDS_KUBUN = frozenset({"1", "2", "3"})  # O1: 1中間 2前日売最終 3最終（締切時点の発走前オッズ）
ODDS_SOURCES = ("jvlink:0B31", "jvlink:0B41")


@dataclass(frozen=True)
class SlotWindow:
    slot: str
    planned_at: datetime
    window_end: datetime


def slot_windows(post: datetime, plan: SlotPlan = DEFAULT_PLAN) -> list[SlotWindow]:
    return plan.windows(post)


def due_window(post: datetime, now: datetime, plan: SlotPlan = DEFAULT_PLAN) -> SlotWindow | None:
    for window in slot_windows(post, plan):
        if window.planned_at <= now < window.window_end:
            return window
    return None


def odds_change(before: float | None, after: float | None) -> tuple[float | None, float | None]:
    """(差 = 後 − 前, 比 = 後 ÷ 前)。どちらかが無ければ (None, None)。比が1未満ならオッズが下がった（人気が上がった）。"""
    if before is None or after is None or not np.isfinite(before) or not np.isfinite(after) or before <= 0:
        return None, None
    return float(after - before), float(after / before)


def _ev_rank(table: pd.DataFrame, column: str) -> pd.Series:
    """EV の高い順（同値は勝率の高い順 → 馬番の小さい順）。EV が無い馬は順位を付けない（expected_value と同じ規則）。"""
    order = table.sort_values([column, "win_probability", "horse_number"], ascending=[False, False, True], na_position="last")
    ranks = pd.Series(range(1, len(order) + 1), index=order.index).where(order[column].notna())
    return ranks.reindex(table.index)


def _iso(moment: datetime) -> str:
    return moment.astimezone(JST).isoformat(timespec="seconds")


def _parse(value: object) -> datetime | None:
    if value is None or value == "":
        return None
    moment = datetime.fromisoformat(str(value))
    return moment if moment.tzinfo else moment.replace(tzinfo=JST)


# ---- 時点のオッズ ------------------------------------------------------------------------------------------


def select_slot_odds(conn: sqlite3.Connection, race_id: str, *, as_of: datetime, post: datetime) -> pd.DataFrame | None:
    """as_of までに発表・取得された、発走前に発表された発走前オッズのうち最新の1回分（1頭1行）。無ければ None。"""
    placeholders = ",".join("?" for _ in ODDS_SOURCES)
    rows = pd.read_sql_query(
        f"""SELECT horse_number, odds, odds_raw, odds_status, popularity, data_kubun, official_timestamp, fetched_at, source,
                   content_hash
            FROM odds_snapshots
            WHERE race_id = ? AND bet_type = 'win' AND source IN ({placeholders}) AND official_timestamp IS NOT NULL""",
        conn, params=[race_id, *ODDS_SOURCES], dtype={"horse_number": "object", "data_kubun": "object"},
    )
    if rows.empty:
        return None
    announced = rows["official_timestamp"].map(_parse)
    fetched = rows["fetched_at"].map(_parse)
    usable = (announced <= as_of) & (announced < post) & (fetched <= as_of) & rows["data_kubun"].isin(PRE_RACE_ODDS_KUBUN)
    rows = rows[usable].assign(_announced=announced[usable], _fetched=fetched[usable])
    if rows.empty:
        return None
    groups = rows.groupby("content_hash").agg(announced=("_announced", "max"), fetched=("_fetched", "min"),
                                              source=("source", "first"))
    groups["prefer"] = (groups["source"] == "jvlink:0B31").astype(int)
    best = groups.sort_values(["announced", "prefer", "fetched"], ascending=[False, False, False]).index[0]
    chosen = rows[rows["content_hash"] == best].drop(columns=["_announced", "_fetched"]).copy()
    chosen["horse_number"] = chosen["horse_number"].astype(str).str.zfill(2)
    return chosen.drop_duplicates("horse_number").reset_index(drop=True)


def saved_slot_odds(conn: sqlite3.Connection, race_id: str) -> dict[str, dict[str, float | None]]:
    """保存済みの時点オッズ {slot: {馬番: オッズ}}（その時点で数値が無い馬は None）。"""
    result: dict[str, dict[str, float | None]] = {}
    for slot, number, odds in conn.execute("SELECT slot, horse_number, odds FROM timepoint_odds WHERE race_id = ?", (race_id,)):
        result.setdefault(str(slot), {})[str(number)] = None if odds is None else float(odds)
    return result


# ---- 予測スナップショットの組み立て ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelInfo:
    model_version: str
    model_file: str
    model_sha256: str
    feature_set_version: str
    training_data_version: str | None


@dataclass
class BasePrediction:
    """オッズを使わない勝率（base_lgbm）。table: race_id, horse_number, horse_id, horse_name, q, p（レース内合計1）。"""

    table: pd.DataFrame
    history_through: str | None = None
    track: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)  # race_id → (馬場コード, 情報源)
    skipped: dict[str, str] = field(default_factory=dict)  # race_key → 理由


OddsStage = Callable[[str, pd.DataFrame], tuple[np.ndarray, str]]  # (slot, 行) → (p, 版)
FinalOddsPredictor = Callable[[pd.DataFrame], tuple[np.ndarray, str]]  # 10分前の行 → (予測最終オッズ, 版)

SLOW_SLOT_WARNING_SECONDS = 60.0     # 1スロットの処理がこれを超えたら warning（強制停止はしない）
SLOW_SLOT_CRITICAL_SECONDS = 180.0   # これを超えたら critical slow slot として残す


@dataclass
class SlotPerformance:
    """観測した「重い工程」の時間を覚えて、次のスロットが締切に間に合うかを事前に見積もる。

    2026-09-27 の実機で、30分前スロットの特徴量計算が271秒かかり、その間に別レースの5分前の枠が終わって
    missed になった。処理順は締切が近い順に変えた（order_by_deadline）が、それでも間に合わない見込みのときに
    気づけるよう、直近に観測した最大時間を見積もりに使う（見積もりで処理を飛ばすことはしない）。
    """

    feature_seconds: list[float] = field(default_factory=list)
    keep: int = 20

    def observe(self, seconds: float | None) -> None:
        if seconds is None:
            return
        self.feature_seconds.append(float(seconds))
        del self.feature_seconds[: -self.keep]

    def estimate_seconds(self) -> float | None:
        """まだ何も観測していなければ None（推測で警告を出さない）。"""
        return max(self.feature_seconds) if self.feature_seconds else None


def race_id_of(race: pd.Series) -> str:
    return str(race["race_id"])


def warn_slow_slot(on_warning: Callable[[str], None] | None, race_key: str, slot: str, timings: dict[str, float]) -> None:
    """遅いスロットを warning / critical として残す（処理途中で強制停止はしない）。"""
    if on_warning is None:
        return
    total = float(timings.get("total", 0.0))
    feature = float(timings.get("features_and_base", 0.0))
    if total >= SLOW_SLOT_CRITICAL_SECONDS:
        on_warning(f"CRITICAL SLOW SLOT: {race_key} {slot}分前の処理に {total:.0f}秒（特徴量 {feature:.0f}秒）かかりました。")
    elif total >= SLOW_SLOT_WARNING_SECONDS:
        on_warning(f"WARNING SLOW SLOT: {race_key} {slot}分前の処理に {total:.0f}秒（特徴量 {feature:.0f}秒）かかりました。")


def order_by_deadline(items: list[tuple[pd.Series, SlotWindow, datetime]]) -> list[tuple[pd.Series, SlotWindow, datetime]]:
    """発走に近いスロットを先に、同じスロットなら締切（枠の終わり）が近い順に並べる。

    優先順位は 5分前 → 10分前 → 20分前 → 30分前。同じスロットどうしでは、枠の終わりが早いレースを先に処理する
    （同時刻なら race_id 順で決める）。

    なぜスロット優先を先にするか: 1スロットの特徴量計算が数分かかることがあるため、処理順を誤ると別レースの枠が
    終わってしまう（2026-09-27 に、重い30分前の裏で別レースの5分前が missed になった）。失う価値が大きいのは
    **最終予測（5分前）** で、30分前は途中経過のスナップショットなので、取りこぼすなら後者を選ぶ。
    絶対時刻だけで並べると、あと数秒で終わる30分前の枠が5分前より先になり、最終予測を落としうる。
    """
    return sorted(items, key=lambda item: (SLOT_MINUTES[item[1].slot], item[1].window_end, str(item[0]["race_id"])))


def build_snapshot(
    race: pd.Series, slot: str, base: pd.DataFrame, odds: pd.DataFrame, previous: dict[str, dict[str, float | None]],
    *, predicted_at: str, acquired_at: str, model: ModelInfo, history_through: str | None,
    track: tuple[str | None, str | None] = (None, None), odds_stage: OddsStage | None = None,
    final_odds: FinalOddsPredictor | None = None, plan: SlotPlan = DEFAULT_PLAN,
    final_odds_by_slot: dict[str, FinalOddsPredictor] | None = None,
) -> pd.DataFrame:
    """1レース1時点の保存行（1頭1行）。オッズ変化は保存済みの前の時点との差・比。期待値 = AI勝率 × この時点のオッズ。"""
    table = base.copy()
    table["horse_number"] = table["horse_number"].astype(str).str.zfill(2)
    by_number = odds.set_index("horse_number")
    now_odds = {n: (float(v) if pd.notna(v) and s == "ok" else None)
                for n, v, s in zip(by_number.index, by_number["odds"], by_number["odds_status"], strict=True)}
    slot_odds = {**previous, slot: now_odds}
    for s in plan.slots:
        table[f"odds_{s}min"] = [slot_odds.get(s, {}).get(n) if plan.slots.index(s) <= plan.slots.index(slot) else None
                                 for n in table["horse_number"]]
    changes = [("30", "20"), ("20", "10"), ("30", "10")]
    if "5" in plan.slots:  # v7: 10分前 → 5分前の動きも保存する
        changes.append(("10", "5"))
    for before, after in changes:
        pairs = [odds_change(b, a) for b, a in zip(table[f"odds_{before}min"], table[f"odds_{after}min"], strict=True)]
        table[f"odds_change_{before}_to_{after}_abs"] = [p[0] for p in pairs]
        table[f"odds_change_{before}_to_{after}_ratio"] = [p[1] for p in pairs]
    table["odds_used"] = table[f"odds_{slot}min"]
    method, odds_model_version = "base_lgbm", None
    table["market_probability"] = np.nan
    if odds_stage is not None:
        staged = odds_stage(slot, table)  # (p, 版) または (p, 版, {"market_probability": …})
        p, odds_model_version = staged[0], staged[1]
        extras = staged[2] if len(staged) > 2 else {}
        if "market_probability" in extras:
            table["market_probability"] = np.asarray(extras["market_probability"], dtype=float)
        table["p"] = p
        method = "odds_stage"
    table["win_probability"] = table["p"].astype(float)
    # 10分前: 予測最終オッズ（30/20/10分前のオッズ推移から）。EV_current = 勝率 × 10分前オッズ、EV_projected = 勝率 × 予測最終オッズ
    table["predicted_final_odds"] = np.nan
    table["predicted_final_odds_conservative"] = np.nan
    final_odds_version = None
    predictor = (final_odds_by_slot or {}).get(slot)
    if predictor is None and slot == plan.final_slot:
        predictor = final_odds
    if predictor is not None and table["odds_used"].notna().any():
        projected = predictor(table)  # (中央予測, 版) または (中央予測, 版, 保守的予測)
        predicted, final_odds_version = projected[0], projected[1]
        table["predicted_final_odds"] = np.where(table["odds_used"].notna(), predicted, np.nan)
        if len(projected) > 2:
            table["predicted_final_odds_conservative"] = np.where(table["odds_used"].notna(), projected[2], np.nan)
    table["ev_current"] = table["win_probability"] * pd.to_numeric(table["odds_used"], errors="coerce")
    table["ev_projected"] = table["win_probability"] * pd.to_numeric(table["predicted_final_odds"], errors="coerce")
    table["ev_conservative"] = table["win_probability"] * pd.to_numeric(table["predicted_final_odds_conservative"], errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        table["ai_market_ratio"] = table["win_probability"] / table["market_probability"]
    main_odds = "predicted_final_odds" if table["predicted_final_odds"].notna().any() else "odds_used"  # メインは EV_projected
    ranked = rank_by_expected_value(table, probability_column="win_probability", odds_column=main_odds)
    for column, name in (("ev_current", "ev_current_rank"), ("ev_projected", "ev_projected_rank"), ("ev_conservative", "ev_conservative_rank")):
        ranked[name] = _ev_rank(ranked, column)
    ranked["probability_rank"] = ranked["win_probability"].rank(method="first", ascending=False).astype(int)
    order = ranked.sort_values(["win_probability", "horse_number"], ascending=[False, True]).index
    ranked.loc[order, "probability_rank"] = range(1, len(order) + 1)
    post = race_start(str(race["race_date"]), race["start_time"])
    assert post is not None
    out = pd.DataFrame({
        "race_id": str(race["race_id"]), "race_key": str(race["race_key"]), "race_date": str(race["race_date"]),
        "place_code": str(race["place_code"]), "place_name": race.get("place_name"), "race_number": str(race["race_number"]),
        "post_time": _iso(post), "slot": slot, "is_final": int(slot == plan.final_slot),
        "horse_number": ranked["horse_number"], "horse_id": ranked["horse_id"], "horse_name": ranked["horse_name"],
        "win_probability": ranked["win_probability"], "raw_win_probability": ranked.get("q"),
        "probability_rank": ranked["probability_rank"],
        **{c: ranked[c] for c in ("odds_30min", "odds_20min", "odds_10min", "odds_used",
                                   "odds_change_30_to_20_abs", "odds_change_30_to_20_ratio", "odds_change_20_to_10_abs",
                                   "odds_change_20_to_10_ratio", "odds_change_30_to_10_abs", "odds_change_30_to_10_ratio")},
        **({c: ranked[c] for c in ("odds_5min", "odds_change_10_to_5_abs", "odds_change_10_to_5_ratio")}
           if "5" in plan.slots else {}),
        "expected_value": ranked["expected_payout_ratio"], "expected_value_rank": ranked["expected_value_rank"],
        "predicted_final_odds": ranked["predicted_final_odds"], "ev_current": ranked["ev_current"],
        "ev_projected": ranked["ev_projected"], "final_odds_model_version": final_odds_version,
        "win_model_version": odds_model_version,
        "ev_current_rank": ranked["ev_current_rank"], "ev_projected_rank": ranked["ev_projected_rank"],
        "ev_conservative_rank": ranked["ev_conservative_rank"],
        "market_probability": ranked["market_probability"], "ai_market_ratio": ranked["ai_market_ratio"],
        "predicted_final_odds_conservative": ranked["predicted_final_odds_conservative"], "ev_conservative": ranked["ev_conservative"],
        "predicted_at": predicted_at, "odds_acquired_at": acquired_at,
        "odds_announced_at": str(odds["official_timestamp"].max()) if len(odds) else None,
        "prediction_method": method, "model_version": model.model_version, "model_file": model.model_file,
        "model_sha256": model.model_sha256, "feature_set_version": model.feature_set_version,
        "training_data_version": model.training_data_version, "odds_model_version": odds_model_version,
        "history_through": history_through, "track_condition_code": track[0], "track_condition_source": track[1],
    }).reset_index(drop=True)
    total = float(out["win_probability"].sum())
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"AI勝率の合計が1ではありません（{total}）")
    return out


# ---- 状態管理 ------------------------------------------------------------------------------------------------


def run_status(conn: sqlite3.Connection, race_id: str, slot: str) -> tuple[str, int, str | None] | None:
    row = conn.execute("SELECT status, attempts, started_at FROM timepoint_runs WHERE race_id = ? AND slot = ?",
                       (race_id, slot)).fetchone()
    return None if row is None else (str(row[0]), int(row[1]), row[2])


def claim_slot(conn: sqlite3.Connection, race_id: str, window: SlotWindow, post: datetime, now: datetime) -> bool:
    """この時点を実行してよければ running にして True。completed・missed・実行中・再試行の上限なら False。"""
    with conn:
        current = run_status(conn, race_id, window.slot)
        if current is None:
            conn.execute(
                "INSERT INTO timepoint_runs (race_id, slot, status, post_time, planned_at, window_end, attempts, started_at)"
                " VALUES (?, ?, 'running', ?, ?, ?, 1, ?)",
                (race_id, window.slot, _iso(post), _iso(window.planned_at), _iso(window.window_end), _iso(now)),
            )
            return True
        status, attempts, started_at = current
        stale = status == "running" and started_at is not None and now - _parse(started_at) >= STALE_RUNNING  # type: ignore[operator]
        if status in ("completed", "missed") or attempts >= MAX_ATTEMPTS or (status == "running" and not stale):
            return False
        updated = conn.execute(
            "UPDATE timepoint_runs SET status = 'running', attempts = attempts + 1, started_at = ?, message = NULL"
            " WHERE race_id = ? AND slot = ? AND status IN ('failed', 'running')",
            (_iso(now), race_id, window.slot),
        ).rowcount
        return updated == 1


def mark_failed(conn: sqlite3.Connection, race_id: str, slot: str, message: str, now: datetime) -> None:
    with conn:
        conn.execute("UPDATE timepoint_runs SET status = 'failed', finished_at = ?, message = ? WHERE race_id = ? AND slot = ?"
                     " AND status = 'running'", (_iso(now), message[:300], race_id, slot))


def mark_missed(conn: sqlite3.Connection, race_id: str, post: datetime, now: datetime,
                plan: SlotPlan = DEFAULT_PLAN) -> list[str]:
    """枠の時間を過ぎても completed でない時点を missed にする（値は埋めない）。"""
    missed = []
    with conn:
        for window in slot_windows(post, plan):
            if now < window.window_end:
                continue
            current = run_status(conn, race_id, window.slot)
            if current is None:
                conn.execute(
                    "INSERT INTO timepoint_runs (race_id, slot, status, post_time, planned_at, window_end, attempts, message)"
                    " VALUES (?, ?, 'missed', ?, ?, ?, 0, ?)",
                    (race_id, window.slot, _iso(post), _iso(window.planned_at), _iso(window.window_end), "枠の時間内に実行されませんでした"),
                )
                missed.append(window.slot)
            elif current[0] in ("failed", "running"):
                conn.execute("UPDATE timepoint_runs SET status = 'missed', message = COALESCE(message, '') || '（枠の時間切れ）'"
                             " WHERE race_id = ? AND slot = ?", (race_id, window.slot))
                missed.append(window.slot)
    return missed


def save_snapshot(conn: sqlite3.Connection, snapshot: pd.DataFrame, odds: pd.DataFrame, *, race_id: str, slot: str,
                  acquired_at: str, finished_at: datetime) -> int:
    """時点オッズ・予測・完了状態を1つのトランザクションで保存する。"""
    odds_rows = [
        {"race_id": race_id, "slot": slot, "horse_number": r.horse_number,
         "odds": None if pd.isna(r.odds) else float(r.odds), "odds_raw": r.odds_raw, "odds_status": r.odds_status,
         "popularity": None if pd.isna(r.popularity) else int(r.popularity), "data_kubun": r.data_kubun,
         "acquired_at": acquired_at, "announced_at": r.official_timestamp, "source": r.source}
        for r in odds.itertuples(index=False)
    ]
    rows = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}
            for row in snapshot.to_dict(orient="records")]
    for row in rows:
        for key in ("probability_rank", "expected_value_rank", "is_final", "ev_current_rank", "ev_projected_rank", "ev_conservative_rank"):
            if row.get(key) is not None:
                row[key] = int(row[key])
    columns = list(snapshot.columns)
    with conn:
        conn.executemany(
            "INSERT INTO timepoint_odds (race_id, slot, horse_number, odds, odds_raw, odds_status, popularity, data_kubun,"
            " acquired_at, announced_at, source) VALUES (:race_id, :slot, :horse_number, :odds, :odds_raw, :odds_status,"
            " :popularity, :data_kubun, :acquired_at, :announced_at, :source)", odds_rows)
        conn.executemany(f"INSERT INTO timepoint_predictions ({', '.join(columns)}) VALUES ({', '.join(':' + c for c in columns)})",
                         rows)
        updated = conn.execute(
            "UPDATE timepoint_runs SET status = 'completed', finished_at = ?, odds_acquired_at = ?, odds_announced_at = ?,"
            " predicted_at = ?, model_version = ?, message = NULL WHERE race_id = ? AND slot = ? AND status = 'running'",
            (_iso(finished_at), acquired_at, snapshot["odds_announced_at"].iloc[0], snapshot["predicted_at"].iloc[0],
             snapshot["model_version"].iloc[0], race_id, slot),
        ).rowcount
        if updated != 1:
            raise RuntimeError("実行状態が running ではありません（別の実行と重なった可能性）。保存を取り消しました。")
    return len(rows)


# ---- 1回分の処理 ------------------------------------------------------------------------------------------------


@dataclass
class SlotResult:
    race_key: str
    slot: str
    status: str  # completed / failed / skipped / missed
    message: str = ""
    rows: int = 0


def target_races(conn: sqlite3.Connection, race_date: str) -> pd.DataFrame:
    races = pd.read_sql_query("SELECT * FROM jv_races WHERE race_date = ? ORDER BY race_id", conn, params=(race_date,), dtype="object")
    keep = [race_exclusion_reason(place_code=str(r.place_code), data_kubun=str(r.data_kubun), track_code=str(r.track_code or ""),
                                  condition_codes=(r.condition_code_2yo, r.condition_code_3yo, r.condition_code_4yo,
                                                   r.condition_code_5up, r.condition_code_youngest)) is None
            for r in races.itertuples(index=False)]
    return races[keep].reset_index(drop=True)


def run_due_slots(
    conn: sqlite3.Connection, *, race_date: str, clock: Callable[[], datetime],
    fetch_odds: Callable[[pd.Series], None], predict: Callable[[pd.DataFrame, str], BasePrediction], model: ModelInfo,
    odds_stage: OddsStage | None = None, final_odds: FinalOddsPredictor | None = None,
    plan: SlotPlan = DEFAULT_PLAN, on_timing: Callable[[str, str, dict[str, float]], None] | None = None,
    final_odds_by_slot: dict[str, FinalOddsPredictor] | None = None,
    on_warning: Callable[[str], None] | None = None, perf: SlotPerformance | None = None,
) -> list[SlotResult]:
    """いま枠に入っている時点を、レースごとに1回だけ実行する（予測対象外のレースは扱わない）。

    処理順は**発走に近いスロット優先・同じスロットなら締切が近い順**（order_by_deadline）。1スロットの
    特徴量計算が数分かかることがあるため、レース順に処理すると、重い30分前の計算の裏で別レースの5分前の枠が
    終わってしまう（2026-09-27 に発生）。枠切れ（missed）の記録は重い処理より前に全レースまとめて行う。
    """
    results: list[SlotResult] = []
    pending: list[tuple[pd.Series, SlotWindow, datetime]] = []
    now = clock()
    # 第1段（軽い）: 全レースの枠切れを記録し、いま実行すべきスロットを集める
    for _, race in target_races(conn, race_date).iterrows():
        post = race_start(str(race["race_date"]), race["start_time"])
        if post is None:
            continue
        for slot in mark_missed(conn, race_id_of(race), post, now, plan):
            results.append(SlotResult(str(race["race_key"]), slot, "missed", "枠の時間内に取得できませんでした"))
        window = due_window(post, now, plan)
        if window is not None:
            pending.append((race, window, post))
    # 第2段（重い）: 締切が近い順に1件ずつ処理する
    for race, window, post in order_by_deadline(pending):
        race_id, race_key = race_id_of(race), str(race["race_key"])
        now = clock()
        if now >= window.window_end:
            continue  # 前のスロットの処理中にこの枠が終わった（missed は次の周期の第1段で記録する）
        remaining = (window.window_end - now).total_seconds()
        estimate = perf.estimate_seconds() if perf is not None else None
        if on_warning is not None and estimate is not None and estimate > remaining:
            on_warning(f"WARNING: estimated processing time > remaining deadline "
                       f"（{race_key} {window.slot}分前: 残り {remaining:.0f}秒 < 直近の重い処理 最大 {estimate:.0f}秒）")
        if not claim_slot(conn, race_id, window, post, now):
            continue
        try:
            timings: dict[str, float] = {"queue_wait": round((now - window.planned_at).total_seconds(), 2),
                                         "deadline_left": round(remaining, 2)}
            started = time.perf_counter()
            extra = fetch_odds(race)
            acquired = clock()
            timings["odds_fetch"] = round(time.perf_counter() - started, 2)
            if isinstance(extra, dict):  # 取得側が JV-Link の待ち時間などを返したら、そのまま所要時間に載せる
                timings.update({str(k): round(float(v), 2) for k, v in extra.items()})
            if acquired >= window.window_end:
                raise RuntimeError("オッズの取得が枠の時間を過ぎました")
            step = time.perf_counter()
            odds = select_slot_odds(conn, race_id, as_of=acquired, post=post)
            if odds is None:
                raise RuntimeError("この時点までに発表された発走前の単勝オッズがありません")
            timings["odds_select"] = round(time.perf_counter() - step, 2)
            stamp = _iso(acquired)
            step = time.perf_counter()
            base = predict(race.to_frame().T.reset_index(drop=True), stamp)
            timings["features_and_base"] = round(time.perf_counter() - step, 2)
            if race_key in base.skipped:
                raise RuntimeError(f"予測できません: {base.skipped[race_key]}")
            table = base.table[base.table["race_id"].astype(str) == race_id]
            if table.empty:
                raise RuntimeError("予測の行がありません")
            step = time.perf_counter()
            snapshot = build_snapshot(race, window.slot, table, odds, saved_slot_odds(conn, race_id), predicted_at=stamp,
                                      acquired_at=stamp, model=model, history_through=base.history_through,
                                      track=base.track.get(race_id, (None, None)), odds_stage=odds_stage, final_odds=final_odds,
                                      plan=plan, final_odds_by_slot=final_odds_by_slot)
            timings["inference_and_final_odds"] = round(time.perf_counter() - step, 2)
            # 発走が近づいたら保存しない（発走後の情報で予測を完成させない）
            if clock() >= post - LAST_MARGIN_BEFORE_POST:
                raise RuntimeError("発走が近いため、この時点の保存を中止しました")
            step = time.perf_counter()
            rows = save_snapshot(conn, snapshot, odds, race_id=race_id, slot=window.slot, acquired_at=stamp, finished_at=clock())
            timings["save"] = round(time.perf_counter() - step, 2)
            timings["total"] = round(time.perf_counter() - started, 2)
            if perf is not None:
                perf.observe(timings.get("features_and_base"))
            if on_timing is not None:
                on_timing(race_key, window.slot, timings)
            warn_slow_slot(on_warning, race_key, window.slot, timings)
            results.append(SlotResult(race_key, window.slot, "completed", plan.label(window.slot), rows))
        except Exception as error:  # noqa: BLE001 - 失敗は記録して、枠の時間内なら次の周期で再実行する
            mark_failed(conn, race_id, window.slot, f"{type(error).__name__}: {error}", clock())
            results.append(SlotResult(race_key, window.slot, "failed", str(error)))
    return results


# ---- 読み出し（画面・検証用） ---------------------------------------------------------------------------------


def latest_completed_slot(conn: sqlite3.Connection, race_id: str, *, as_of: datetime | None = None) -> str | None:
    """保存済みのうち、発走に最も近い completed の時点（5分前が無ければ10分前、という表示側のフォールバックに使う）。"""
    rows = conn.execute("SELECT DISTINCT slot, predicted_at FROM timepoint_predictions WHERE race_id = ?", (race_id,)).fetchall()
    usable = [str(s) for s, at in rows if as_of is None or (_parse(at) is not None and _parse(at) <= as_of)]  # type: ignore[operator]
    return min(usable, key=lambda s: SLOT_MINUTES[s]) if usable else None


def snapshot_rows(conn: sqlite3.Connection, race_id: str, slot: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM timepoint_predictions WHERE race_id = ? AND slot = ? ORDER BY expected_value_rank IS NULL,"
        " expected_value_rank, probability_rank", conn, params=(race_id, slot), dtype={"horse_number": "object"})
