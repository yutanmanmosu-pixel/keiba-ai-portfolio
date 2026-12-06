"""WIN5 画面に出す内容を DB から組み立てる（Streamlit に依存しない。読取りだけ）。

- 出すのは保存済みのスナップショット（win5_predictions / win5_prediction_legs / win5_prediction_horses）だけ。
  この画面からは書き込まない（保存は PC のコマンド predict-win5 で行う）。
- 買い目は保存済みの馬ごとのAI勝率から keiba_ai.win5 で計算し直す（モデルは読み込まない）。
  上限点数を変えたときは build_plan、手で足し引きしたときは plan_from_selection を使う。
- 期待値・早期オッズは補助表示。買い目の組み立てには使わない（勝率だけで決まる）。
- 結果が確定したら win5_prediction_results / win5_leg_results から的中状況と払戻を読む。
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from keiba_ai import win5_ev
from keiba_ai.win5 import LEGS, POINT_CHOICES, Win5Plan, build_plan, compare_point_plans, plan_from_selection

PROJECT_ROOT = Path(__file__).resolve().parents[3]

WAITING_WIN5 = "まだ WIN5 の買い目がありません"
PLAN_NOTE = "買い目はAI勝率だけで決めています（推定的中確率が上限点数の中で最大になる組み合わせ）。オッズ・期待値は参考表示です。"
DEFAULT_POINTS = 32 if 32 in POINT_CHOICES else POINT_CHOICES[0]  # 画面の初期値（保存時の上限ではなくこちらを使う）
NO_TARGET_RACES = "この日の WIN5 対象5レースがまだ取り込まれていません。"

_PREDICTION_COLUMNS = ("win5_prediction_id", "win5_id", "race_date", "predicted_at", "model_version", "max_points",
                       "total_points", "hit_probability", "plan_source", "settled_legs", "hit_legs", "win5_payout_yen")
_LEG_COLUMNS = ("leg", "race_id", "place_name", "race_number", "race_name", "post_time", "runners", "confidence",
                "confidence_label", "top1_probability", "coverage", "selected_count")
_HORSE_COLUMNS = ("leg", "horse_number", "horse_name", "win_probability", "probability_rank", "selected", "early_odds",
                  "early_popularity", "market_probability", "ai_market_ratio", "expected_value")
_RESULT_COLUMNS = ("leg", "winning_horse_number", "winner_selected", "winner_ai_rank")


@dataclass(frozen=True)
class Win5Horse:
    horse_number: str
    horse_name: str
    win_probability: float
    probability_rank: int
    saved_selected: bool  # 保存した買い目に入っていたか（画面の選び直しとは別）
    early_odds: float | None
    early_popularity: int | None
    market_probability: float | None
    ai_market_ratio: float | None
    expected_value: float | None


@dataclass(frozen=True)
class Win5Leg:
    leg: int
    race_id: str
    place_name: str
    race_number: str
    race_name: str
    post_time: str
    runners: int
    confidence: int
    confidence_label: str
    top1_probability: float | None
    saved_coverage: float
    saved_selected_count: int
    horses: tuple[Win5Horse, ...]
    winning_horse_number: str | None = None  # 確定後だけ入る
    winner_selected: bool | None = None
    winner_ai_rank: int | None = None

    @property
    def title(self) -> str:
        place = self.place_name or ""
        number = f"{int(self.race_number)}R" if str(self.race_number).isdigit() else str(self.race_number or "")
        return f"Leg{self.leg} {place}{number}".strip()

    @property
    def settled(self) -> bool:
        return self.winning_horse_number is not None


@dataclass
class Win5View:
    race_date: str
    legs: list[Win5Leg] = field(default_factory=list)
    prediction_id: int | None = None
    win5_id: str | None = None
    predicted_at: str | None = None
    model_version: str | None = None
    saved_max_points: int | None = None
    saved_total_points: int | None = None
    saved_hit_probability: float | None = None
    plan_source: str | None = None
    settled_legs: int = 0
    hit_legs: int = 0
    payout_yen: int | None = None
    message: str | None = None  # 買い目が無いときの説明

    @property
    def available(self) -> bool:
        return len(self.legs) == LEGS and all(leg.horses for leg in self.legs)

    @property
    def settled(self) -> bool:
        return self.settled_legs >= LEGS

    @property
    def hit(self) -> bool:
        return self.settled and self.hit_legs >= LEGS


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?", (name,)).fetchone() is not None


def _rows(conn: sqlite3.Connection, sql: str, params: tuple[object, ...], columns: tuple[str, ...]) -> list[dict[str, object]]:
    return [dict(zip(columns, row, strict=True)) for row in conn.execute(sql, params)]


def _number(value: object) -> str:
    return "" if value is None else str(value)


def win5_view(conn: sqlite3.Connection, race_date: str) -> Win5View:
    """その日の最新の WIN5 スナップショット（同じ日に複数あれば予測時刻が最新のもの）。無ければ理由を message に入れる。"""
    view = Win5View(race_date)
    if not all(_has_table(conn, name) for name in ("win5_predictions", "win5_prediction_legs", "win5_prediction_horses")):
        view.message = "この DB には WIN5 の予想表がまだありません。"
        return view
    results = _has_table(conn, "win5_prediction_results")
    source = "win5_prediction_results" if results else "win5_predictions"
    extra = "settled_legs, hit_legs, win5_payout_yen" if results else "0 AS settled_legs, 0 AS hit_legs, NULL AS win5_payout_yen"
    head = _rows(
        conn,
        f"SELECT win5_prediction_id, win5_id, race_date, predicted_at, model_version, max_points, total_points,"
        f" hit_probability, plan_source, {extra} FROM {source} WHERE race_date = ?"
        " ORDER BY predicted_at DESC, win5_prediction_id DESC LIMIT 1",
        (race_date,), _PREDICTION_COLUMNS,
    )
    if not head:
        view.message = f"{race_date} の買い目はまだ保存されていません。"
        return view
    row = head[0]
    prediction_id = int(row["win5_prediction_id"])  # type: ignore[arg-type]
    view.prediction_id = prediction_id
    view.win5_id = _number(row["win5_id"])
    view.predicted_at = _number(row["predicted_at"]) or None
    view.model_version = _number(row["model_version"]) or None
    view.saved_max_points = None if row["max_points"] is None else int(row["max_points"])  # type: ignore[arg-type]
    view.saved_total_points = None if row["total_points"] is None else int(row["total_points"])  # type: ignore[arg-type]
    view.saved_hit_probability = None if row["hit_probability"] is None else float(row["hit_probability"])  # type: ignore[arg-type]
    view.plan_source = _number(row["plan_source"]) or None
    view.settled_legs = int(row["settled_legs"] or 0)  # type: ignore[arg-type]
    view.hit_legs = int(row["hit_legs"] or 0)  # type: ignore[arg-type]
    view.payout_yen = None if row["win5_payout_yen"] is None else int(row["win5_payout_yen"])  # type: ignore[arg-type]

    horses: dict[int, list[Win5Horse]] = {}
    for h in _rows(conn, f"SELECT {', '.join(_HORSE_COLUMNS)} FROM win5_prediction_horses WHERE win5_prediction_id = ?"
                         " ORDER BY leg, probability_rank", (prediction_id,), _HORSE_COLUMNS):
        horses.setdefault(int(h["leg"]), []).append(Win5Horse(  # type: ignore[arg-type]
            horse_number=_number(h["horse_number"]),
            horse_name=_number(h["horse_name"]),
            win_probability=float(h["win_probability"]),  # type: ignore[arg-type]
            probability_rank=int(h["probability_rank"]),  # type: ignore[arg-type]
            saved_selected=bool(h["selected"]),
            early_odds=None if h["early_odds"] is None else float(h["early_odds"]),  # type: ignore[arg-type]
            early_popularity=None if h["early_popularity"] is None else int(h["early_popularity"]),  # type: ignore[arg-type]
            market_probability=None if h["market_probability"] is None else float(h["market_probability"]),  # type: ignore[arg-type]
            ai_market_ratio=None if h["ai_market_ratio"] is None else float(h["ai_market_ratio"]),  # type: ignore[arg-type]
            expected_value=None if h["expected_value"] is None else float(h["expected_value"]),  # type: ignore[arg-type]
        ))
    settled = {}
    if _has_table(conn, "win5_leg_results"):
        settled = {int(r["leg"]): r for r in _rows(  # type: ignore[arg-type]
            conn, f"SELECT {', '.join(_RESULT_COLUMNS)} FROM win5_leg_results WHERE win5_prediction_id = ?",
            (prediction_id,), _RESULT_COLUMNS)}
    for leg_row in _rows(conn, f"SELECT {', '.join(_LEG_COLUMNS)} FROM win5_prediction_legs WHERE win5_prediction_id = ?"
                               " ORDER BY leg", (prediction_id,), _LEG_COLUMNS):
        leg = int(leg_row["leg"])  # type: ignore[arg-type]
        result = settled.get(leg, {})
        winner = _number(result.get("winning_horse_number")) or None
        view.legs.append(Win5Leg(
            leg=leg,
            race_id=_number(leg_row["race_id"]),
            place_name=_number(leg_row["place_name"]),
            race_number=_number(leg_row["race_number"]),
            race_name=_number(leg_row["race_name"]),
            post_time=_number(leg_row["post_time"]),
            runners=int(leg_row["runners"] or 0),  # type: ignore[arg-type]
            confidence=int(leg_row["confidence"] or 0),  # type: ignore[arg-type]
            confidence_label=_number(leg_row["confidence_label"]),
            top1_probability=None if leg_row["top1_probability"] is None else float(leg_row["top1_probability"]),  # type: ignore[arg-type]
            saved_coverage=float(leg_row["coverage"] or 0.0),  # type: ignore[arg-type]
            saved_selected_count=int(leg_row["selected_count"] or 0),  # type: ignore[arg-type]
            horses=tuple(horses.get(leg, ())),
            winning_horse_number=winner,
            winner_selected=None if winner is None else bool(result.get("winner_selected")),
            winner_ai_rank=None if result.get("winner_ai_rank") is None else int(result["winner_ai_rank"]),  # type: ignore[arg-type]
        ))
    if not view.available:
        view.message = "保存されている買い目が5レース分そろっていません。"
    return view


@dataclass(frozen=True)
class Win5Race:
    """その日の WIN5 対象レース（jv_win5_races。予想がまだ無くても読める）。"""

    leg: int
    race_id: str
    place_name: str
    race_number: str
    race_name: str
    post_time: str  # 発走時刻（HHMM）


def win5_races(conn: sqlite3.Connection, race_date: str) -> list[Win5Race]:
    """取り込み済みの WIN5 対象5レース（無ければ空）。発走済みかどうかの判定に使う。"""
    if not _has_table(conn, "jv_win5_races"):
        return []
    rows = conn.execute(
        "SELECT w.leg, w.race_id, ra.place_name, ra.race_number, ra.race_name, ra.start_time"
        " FROM jv_win5_races w LEFT JOIN jv_races ra ON ra.race_id = w.race_id WHERE w.win5_id = ? ORDER BY w.leg",
        (race_date.replace("-", ""),)).fetchall()
    return [Win5Race(int(r[0]), _number(r[1]), _number(r[2]), _number(r[3]), _number(r[4]), _number(r[5])) for r in rows]


def plain_number(horse_number: str) -> str:
    """馬番の先頭の0を取る（コピー用のテキストと買い目の一覧に使う）。"""
    text = str(horse_number)
    return str(int(text)) if text.isdigit() else text


def leg_numbers(plan: Win5Plan) -> list[tuple[int, list[str]]]:
    """レースごとの買い目の馬番（馬番の小さい順）。"""
    return [(leg.leg, [plain_number(n) for n in sorted(leg.horse_numbers, key=lambda x: (len(x), x))])
            for leg in plan.legs]


def plan_text(race_date: str, plan: Win5Plan) -> str:
    """コピー用のテキスト（日付・各レースの買い目・合計点数・推定的中確率）。"""
    lines = [f"WIN5 {race_date} {plan.max_points}点プラン"]
    lines += [f"Leg{leg}: {','.join(numbers)}" for leg, numbers in leg_numbers(plan)]
    lines.append(f"合計 {plan.total_points}点")
    lines.append(f"推定的中確率 {plan.hit_probability * 100:.2f}%")
    return "\n".join(lines)


# ---- 期待値重視モード（現在オッズを足した派生プラン。保存はしない） ------------------------------------------------


def current_odds(conn: sqlite3.Connection, view: Win5View) -> dict[str, win5_ev.CurrentOdds]:
    """保存済みの最新の単勝オッズ（新しい取得はしない）。買い目が無ければ空。"""
    if not view.available:
        return {}
    return win5_ev.load_current_odds(conn, [leg.race_id for leg in view.legs])


def market_legs(view: Win5View) -> list[dict[str, object]]:
    """win5_ev.leg_markets に渡す形（朝のAI勝率はそのまま。並びは保存済みの順）。"""
    return [{"leg": leg.leg, "race_id": leg.race_id,
             "horses": [{"horse_number": h.horse_number, "win_probability": h.win_probability} for h in leg.horses]}
            for leg in view.legs]


def ev_settings() -> dict[str, object]:
    """期待値重視のスコア方式・下限（config/win5_ev.json。無ければ既定）。"""
    return win5_ev.load_settings(os.environ.get("KEIBA_DASHBOARD_WIN5_EV") or str(PROJECT_ROOT / "config" / "win5_ev.json"))


def plan_inputs(view: Win5View) -> tuple[list[np.ndarray], list[list[str]]]:
    """build_plan / plan_from_selection に渡す、レースごとのAI勝率と馬番（保存済みの値）。"""
    probabilities = [np.array([h.win_probability for h in leg.horses], dtype=float) for leg in view.legs]
    numbers = [[h.horse_number for h in leg.horses] for leg in view.legs]
    return probabilities, numbers


def auto_plan(view: Win5View, max_points: int) -> Win5Plan:
    """上限点数の中で推定的中確率が最大になる買い目（保存済みの勝率から計算し直す）。"""
    probabilities, numbers = plan_inputs(view)
    return build_plan(probabilities, numbers, max_points)


def selected_plan(view: Win5View, selection: list[list[str]], max_points: int | None = None) -> Win5Plan:
    """手で足し引きした買い目の合計点数と推定的中確率（DBには書き込まない）。"""
    probabilities, numbers = plan_inputs(view)
    return plan_from_selection(probabilities, numbers, selection, max_points)


def point_comparison(view: Win5View) -> list[dict[str, object]]:
    """点数ごとの推定的中確率（増やしたときの改善幅つき）。"""
    probabilities, numbers = plan_inputs(view)
    return compare_point_plans(probabilities, numbers)


# ---- 11時前後の自動スナップショット（期待値重視・2026-09-26導入） ---------------------------------------------


@dataclass(frozen=True)
class Win5EvSnapshot:
    """win5_ev_auto_snapshots の1件。AI予測時刻・オッズ取得時刻・確定時刻を分けて持つ（表示専用・上書きしない）。"""

    ai_predicted_at: str
    odds_acquired_at: str
    decision_confirmed_at: str
    method: str
    max_points: int
    total_points: int
    hit_probability: float
    baseline_hit_probability: float
    legs: tuple[dict[str, object], ...]
    note: str | None


def ev_auto_snapshot(conn: sqlite3.Connection, race_date: str) -> Win5EvSnapshot | None:
    """その日の11時前後スナップショット（無ければ None）。まだ保存されていなければ「未生成」を意味する。"""
    import json

    if not _has_table(conn, "win5_ev_auto_snapshots"):
        return None
    row = conn.execute(
        "SELECT ai_predicted_at, odds_acquired_at, decision_confirmed_at, method, max_points, total_points,"
        " hit_probability, baseline_hit_probability, legs_json, note FROM win5_ev_auto_snapshots"
        " WHERE race_date = ? ORDER BY win5_ev_snapshot_id DESC LIMIT 1", (race_date,)).fetchone()
    if row is None:
        return None
    return Win5EvSnapshot(
        ai_predicted_at=row[0], odds_acquired_at=row[1], decision_confirmed_at=row[2], method=row[3],
        max_points=int(row[4]), total_points=int(row[5]), hit_probability=float(row[6]),
        baseline_hit_probability=float(row[7]), legs=tuple(json.loads(row[8])), note=row[9])


