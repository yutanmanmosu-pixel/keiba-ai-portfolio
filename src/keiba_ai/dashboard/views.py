"""閲覧画面に出す内容を DB から組み立てる（Streamlit に依存しない。読取りだけ）。

画面（app.py）が出すのは v7 LightGBM の時点予測（timepoint_view）だけ。旧モデル（v1 ロジスティック回帰・
v2 HGB）の読取りは下に残してあるが、画面には出さない（コード・モデル・過去評価は消さないという方針のため）。

旧モデルの読取り（画面では未使用。race_detail / day_view が返すだけ）:
- v2 の予測は、登録と同じ版・SHA-256 で、発走時刻より前に保存された最新のスナップショットだけを使う。
- 次の場合は v2 の勝率・期待値順位を使えるとしない: v2 の予測なし / 発走時刻以降の予測しかない /
  SHA-256 が登録と違う / 出馬表と馬が一致しない / 確率合計が不正 / 登録を確認できない。
- 期待値順位は次の場合も出さない（従来の規則）: オッズなし・古い・取得失敗 / 発走時刻後 / 取消・除外あり / 過去結果が14日より古い。
  判定の一部（オッズの鮮度・取得失敗・確定オッズ・発走時刻・過去結果）は expected-value コマンドと同じ ranking_problems を使う。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from keiba_ai import jv_store
from keiba_ai.eligibility import ABNORMAL_CODE_LABELS, REFUND_CODES
from keiba_ai.expected_value import JST, ranking_problems, rank_by_expected_value
from keiba_ai.history_schema import race_exclusion_reason
from keiba_ai.jvdata import ODDS_DATA_KUBUN_LABELS, ODDS_STATUS_LABELS, place_name
from keiba_ai.track_conditions import SURFACES, latest_track_condition_with_initial_state

EV_NOTICE = "期待値順位は参考表示です。検証済みの購入ルールではありません。"
OTHER_MODELS_NOTE = "登録した実験モデルと比較用のモデル以外の予測は、この画面では使いません。"
PROBABILITY_SUM_TOLERANCE = 1e-3
DATE_LOOKBACK_DAYS = 7
DATE_LOOKAHEAD_DAYS = 14
DISPLAY_LABEL = "v2 HGB"
COMPARISON_LABEL = "v1（比較用）"

WAITING_CARD = "出馬表の提供待ち"
WAITING_NUMBERS = "出馬表の提供待ち（馬番の確定待ち）"
WAITING_PREDICTION = "予測待ち"
WAITING_ODDS = "オッズ待ち"

SOURCE_TIMED = "時刻付き発表"
SOURCE_INITIAL = "前日初期状態"
SOURCE_MISSING = "未取得"
TRACK_SOURCE_LABELS = {"timed_announcement": SOURCE_TIMED, "initial_undated": SOURCE_INITIAL, "missing": "馬場欠損"}
TRACK_CODE_LABELS = {"1": "良", "2": "稍重", "3": "重", "4": "不良"}

SORT_EV = "期待値順"
SORT_PROBABILITY = "勝率順"
SORT_NUMBER = "馬番順"
SORT_KEYS: tuple[str, ...] = (SORT_EV, SORT_PROBABILITY, SORT_NUMBER)

# v2 の勝率そのものを信頼できないゲート（本命・勝率・期待値をすべて隠す）
PROBABILITY_BLOCKING_GATES = frozenset({"display_model", "prediction", "prestart", "model", "horses", "probability_sum"})
# 本命を出さないゲート（勝率を隠すゲート＋出馬表・対象外）
FAVORITE_BLOCKING_GATES = PROBABILITY_BLOCKING_GATES | {"card", "excluded_race"}


# ---- モデル（表示用 v2・比較用 v1） ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ProductionModel:
    version: str | None
    sha256: str | None
    feature_set_version: str | None
    error: str | None = None


def production_model(config_path: Path) -> ProductionModel:
    """本番モデル設定を検証して読む（存在・版・特徴量版・model.joblib の SHA-256）。読めなければ error に理由。"""
    from keiba_ai.production_selection import resolve_production_model

    try:
        _, config = resolve_production_model(config_path)
    except Exception as error:  # 設定の不備は画面に理由を出す（例外画面にしない）
        hint = getattr(error, "hint", "")
        return ProductionModel(None, None, None, f"{error}{(' ' + hint) if hint else ''}")
    return ProductionModel(config.model_version, config.model_sha256, config.feature_set_version)


# ---- 時刻の表示 --------------------------------------------------------------------------------------------


def parse_time(value: object) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return None
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=JST)


def time_label(value: object, *, base_date: str | None = None) -> str:
    """ISO 8601 → 日本時間の「HH:MM」（base_date と日付が違えば「M/D HH:MM」）。無ければ「—」。"""
    moment = parse_time(value)
    if moment is None:
        return "—"
    local = moment.astimezone(JST)
    if base_date and local.date().isoformat() == base_date:
        return f"{local:%H:%M}"
    return f"{local.month}/{local.day} {local:%H:%M}"


def start_time_label(start_time: object) -> str:
    text = "" if start_time is None else str(start_time)
    if len(text) == 4 and text.isdigit() and text != "0000":
        return f"{text[:2]}:{text[2:]}"
    return "未定"


def start_moment(race_date: str, start_time: object) -> datetime | None:
    text = "" if start_time is None else str(start_time)
    if not (len(text) == 4 and text.isdigit() and text != "0000"):
        return None
    return datetime.combine(date.fromisoformat(race_date), datetime.min.time(), JST).replace(
        hour=int(text[:2]), minute=int(text[2:])
    )


def _latest(values: list[object]) -> str | None:
    moments = [(parse_time(v), str(v)) for v in values if parse_time(v) is not None]
    return max(moments)[1] if moments else None


def _code(value: object) -> str:
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value).strip()


def scratch_label(abnormal_code: object) -> str | None:
    code = _code(abnormal_code)
    return ABNORMAL_CODE_LABELS.get(code, code) if code in REFUND_CODES else None


# ---- 対象日 ------------------------------------------------------------------------------------------------


def candidate_dates(conn: sqlite3.Connection, today: date) -> tuple[list[str], str]:
    """選べる開催日（今日の前後で出馬表がある日＋今日）と、既定の日（今日以降で最初に出馬表がある日、無ければ今日）。"""
    start = (today - timedelta(days=DATE_LOOKBACK_DAYS)).strftime("%Y%m%d")
    end = (today + timedelta(days=DATE_LOOKAHEAD_DAYS + 1)).strftime("%Y%m%d")
    rows = conn.execute(
        "SELECT DISTINCT race_date FROM jv_races WHERE race_key >= ? AND race_key < ? ORDER BY race_date", (start, end)
    ).fetchall()
    dates = sorted({str(r[0]) for r in rows} | {today.isoformat()} | set(timepoint_dates(conn)))  # 時点予測のある過去日も選べる
    upcoming = [d for d in dates if d >= today.isoformat() and d in {str(r[0]) for r in rows}]
    return dates, (upcoming[0] if upcoming else today.isoformat())


# ---- 馬場状態 ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackConditionRow:
    place_code: str
    place_name: str
    surface: str
    label: str  # 良 / 稍重 / 重 / 不良 / 未発表（不明のときは不明）
    source: str  # 時刻付き発表 / 前日初期状態 / 未取得
    announced_at: str | None
    fetched_at: str | None
    initial_used: bool


def track_conditions(conn: sqlite3.Connection, race_date: str, place_codes: list[str], now: datetime) -> list[TrackConditionRow]:
    rows: list[TrackConditionRow] = []
    last_fetch = conn.execute(
        "SELECT MAX(fetched_at) FROM jv_track_condition_fetches WHERE race_date = ? AND fetched_at <= ?",
        (race_date, now.isoformat()),
    ).fetchone()[0]
    for place_code in place_codes:
        for surface in SURFACES:
            snap = latest_track_condition_with_initial_state(
                conn, race_date=race_date, place_code=place_code, surface=surface, as_of=now.isoformat()
            )
            if snap is None:
                rows.append(TrackConditionRow(place_code, place_name(place_code), surface, "未発表", SOURCE_MISSING, None, last_fetch, False))
                continue
            initial = snap.official_timestamp is None
            rows.append(TrackConditionRow(
                place_code, place_name(place_code), surface, snap.condition_label,
                SOURCE_INITIAL if initial else SOURCE_TIMED, snap.official_timestamp, snap.fetched_at, initial,
            ))
    return rows


# ---- 表示用 v2 HGB（登録済みの実験モデル） --------------------------------------------------------------------------


@dataclass(frozen=True)
class DisplayModel:
    """画面の既定表示に使う v2 HGB。error があれば本命・勝率・期待値を出さない（v1 へは切り替えない）。"""

    version: str | None
    sha256: str | None
    feature_set_version: str | None
    registered_at: str | None = None
    error: str | None = None
    demo: bool = False


def display_model(forward_dir: Path) -> DisplayModel:
    """forward_registration.json を読み、登録ファイル・計画・model.joblib などの SHA-256 を照合する（デモの登録は照合しない）。"""
    path = forward_dir / "forward_registration.json"
    if not path.is_file():
        return DisplayModel(None, None, None, error=f"{DISPLAY_LABEL} の実験モデルが登録されていません（{path.name} がありません）。")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        v2 = raw["v2"]
        version, sha, feature_set = str(v2["model_version"]), str(v2["model_sha256"]), str(v2["feature_set_version"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return DisplayModel(None, None, None, error=f"{DISPLAY_LABEL} の登録ファイルを読めません（{type(error).__name__}）。")
    if "demo" in raw:
        return DisplayModel(version, sha, feature_set, str(raw.get("registered_at") or ""), demo=True)
    try:
        from keiba_ai.forward_v2 import read_registration

        registration = read_registration(forward_dir, verify_files=True)
    except Exception as error:  # 照合に失敗したら理由を出す（例外画面にしない）
        message = getattr(error, "message", None) or str(error)
        return DisplayModel(version, sha, feature_set, error=f"{DISPLAY_LABEL} の登録を確認できません: {message}")
    return DisplayModel(registration.model_version, registration.model_sha256, feature_set, registration.registered_at)


# ---- 予測スナップショット -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gate:
    code: str
    message: str


@dataclass
class Snapshot:
    frame: pd.DataFrame
    predicted_at: str | None
    gates: list[Gate]

    @property
    def usable(self) -> bool:
        return self.predicted_at is not None and not self.gates


_PREDICTION_COLUMNS = (
    "horse_number", "horse_id", "win_probability", "model_version", "model_sha256", "feature_set_version", "predicted_at",
    "history_through", "track_condition_code", "track_condition_source", "track_condition_announced_at",
    "track_condition_fetched_at", "track_condition_available_at", "track_condition_as_of",
)


def select_snapshot(
    conn: sqlite3.Connection, race_id: str, *, version: str | None, sha256: str | None, feature_set_version: str | None,
    start: datetime | None, label: str,
) -> Snapshot:
    """指定した版の、発走時刻より前に保存された最新の予測。SHA-256・特徴量版・確率合計も検査する。"""
    empty = pd.DataFrame(columns=list(_PREDICTION_COLUMNS))
    if not version:
        return Snapshot(empty, None, [Gate("display_model", f"{label}のモデルを確認できません")])
    rows = pd.read_sql_query(
        f"SELECT {', '.join(_PREDICTION_COLUMNS)} FROM win_predictions WHERE race_id = ? AND model_version = ?",
        conn, params=(race_id, version), dtype={c: "object" for c in _PREDICTION_COLUMNS if c != "win_probability"},
    )
    if rows.empty:
        return Snapshot(empty, None, [Gate("prediction", f"{label}の予測がまだ保存されていません（予測待ち）")])
    stamps = rows["predicted_at"].map(parse_time)
    candidates = rows[stamps.notna() & ((stamps < start) if start is not None else True)]
    if candidates.empty:
        return Snapshot(empty, None, [Gate("prestart", f"{label}の予測は発走時刻以降に保存されたものしかありません（発走前の予測がありません）")])
    latest = max(candidates["predicted_at"], key=parse_time)
    chosen = candidates[candidates["predicted_at"] == latest].reset_index(drop=True)
    gates: list[Gate] = []
    shas = {str(s) for s in chosen["model_sha256"].dropna()}
    features = {str(s) for s in chosen["feature_set_version"].dropna()}
    if shas != {sha256} or (features and feature_set_version and features != {feature_set_version}):
        gates.append(Gate("model", f"{label}の予測に使ったモデルの SHA-256（または特徴量版）が、登録と一致しません"))
    total = float(chosen["win_probability"].sum())
    if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
        gates.append(Gate("probability_sum", f"{label}のレース内の勝率の合計が {total:.4f} で、1から外れています"))
    return Snapshot(chosen, str(latest), gates)


def horse_mismatch_gate(card: pd.DataFrame, predictions: pd.DataFrame, label: str) -> Gate | None:
    """取消・除外を除いた出馬表の馬と、予測した馬（馬番と血統登録番号）が一致しなければ Gate。"""
    active = card[card["abnormal_code"].map(lambda c: scratch_label(c) is None)]
    card_ids = dict(zip(active["horse_number"].astype(str), active["horse_id"], strict=True))
    predicted_ids = dict(zip(predictions["horse_number"].astype(str), predictions["horse_id"], strict=True))
    only_card = sorted(set(card_ids) - set(predicted_ids))
    only_prediction = sorted(set(predicted_ids) - set(card_ids))
    different = sorted(n for n in set(card_ids) & set(predicted_ids)
                       if _code(predicted_ids[n]) and _code(predicted_ids[n]) != _code(card_ids[n]))
    if not (only_card or only_prediction or different):
        return None
    parts = []
    if only_card:
        parts.append("出馬表だけにいる馬番 " + "・".join(only_card))
    if only_prediction:
        parts.append("予測だけにある馬番 " + "・".join(only_prediction))
    if different:
        parts.append("馬が入れ替わった馬番 " + "・".join(different))
    return Gate("horses", f"出馬表と{label}の予測の馬が一致しません（" + "、".join(parts) + "）。予測し直しが必要です")


def probability_ranks(predictions: pd.DataFrame) -> dict[str, int]:
    ordered = predictions.sort_values(["win_probability", "horse_number"], ascending=[False, True], kind="stable")
    return {str(n): i for i, n in enumerate(ordered["horse_number"], start=1)}


@dataclass(frozen=True)
class TrackUsed:
    """旧モデルが予測に使った馬場状態（予測行に保存した値。画面には出さない）。"""

    label: str
    source: str
    announced_at: str | None
    fetched_at: str | None
    available_at: str | None
    predicted_at: str | None


def track_used(snapshot: Snapshot) -> TrackUsed | None:
    if snapshot.predicted_at is None or snapshot.frame.empty:
        return None
    first = snapshot.frame.iloc[0]

    def text(column: str) -> str | None:
        value = first[column]
        return None if value is None or pd.isna(value) or str(value) == "" else str(value)

    return TrackUsed(
        label=TRACK_CODE_LABELS.get(_code(first["track_condition_code"]), "馬場欠損"),
        source=TRACK_SOURCE_LABELS.get(_code(first["track_condition_source"]), "記録なし"),
        announced_at=text("track_condition_announced_at"), fetched_at=text("track_condition_fetched_at"),
        available_at=text("track_condition_available_at"), predicted_at=snapshot.predicted_at,
    )


# ---- レース一覧 --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Favorite:
    horse_number: str
    horse_name: str
    win_probability: float


@dataclass(frozen=True)
class RaceSummary:
    race_id: str
    race_key: str
    race_date: str
    place_code: str
    place_name: str
    race_number: int
    race_name: str
    grade_code: str
    surface: str
    distance_m: int | None
    start_time: str
    runners: int  # 出走予定（取消・除外を除く）
    registered: int
    scratched: tuple[str, ...]  # 例: "03 出走取消"
    numbers_fixed: bool
    exclusion: str | None  # 予測対象外の理由
    predicted_at: str | None  # v2 の発走前の最新予測
    odds_fetched_at: str | None
    track_label: str
    updated_at: str | None
    status: str  # 発走前 / 発走時刻を過ぎています / レース中止 / 出馬表の提供待ち
    favorite: Favorite | None = None
    favorite_reason: str | None = None  # 本命を出さない理由
    timepoint: str = ""  # v7 LightGBM の時点予測の段階（オッズ更新前 / 30分前予測 / 20分前予測 / 最終予測）
    timepoint_top: str = ""  # その時点の期待値1位（保存済み）

    @property
    def prediction_label(self) -> str:
        if self.exclusion:
            return f"対象外（{self.exclusion}）"
        return f"保存済み {time_label(self.predicted_at, base_date=self.race_date)}" if self.predicted_at else WAITING_PREDICTION

    @property
    def odds_label(self) -> str:
        return f"取得 {time_label(self.odds_fetched_at, base_date=self.race_date)}" if self.odds_fetched_at else WAITING_ODDS

    @property
    def runners_label(self) -> str:
        if not self.numbers_fixed:
            return f"登録{self.registered}頭（馬番未確定）"
        extra = f"（取消・除外{len(self.scratched)}）" if self.scratched else ""
        return f"{self.runners}頭{extra}"


@dataclass
class CourseView:
    place_code: str
    place_name: str
    races: list[RaceSummary]


@dataclass
class DayView:
    race_date: str
    dates: list[str]
    default_date: str
    courses: list[CourseView]
    track: list[TrackConditionRow]
    last_data_update: str | None
    model: DisplayModel
    comparison: ProductionModel

    @property
    def waiting(self) -> str | None:
        return WAITING_CARD if not self.courses else None


def _race_status(race: pd.Series, numbers_fixed: bool, now: datetime) -> str:
    if _code(race["data_kubun"]) == "9":
        return "レース中止"
    start = start_moment(str(race["race_date"]), race["start_time"])
    if start is not None and now >= start:
        return "発走時刻を過ぎています"
    if not numbers_fixed:
        return WAITING_NUMBERS
    return "発走前"


def _in_clause(values: list[str]) -> str:
    return ", ".join("?" for _ in values)


def _favorite(card: pd.DataFrame, snapshot: Snapshot, blocking: list[Gate]) -> tuple[Favorite | None, str | None]:
    if blocking:
        return None, blocking[0].message
    top = snapshot.frame.sort_values(["win_probability", "horse_number"], ascending=[False, True], kind="stable").iloc[0]
    names = dict(zip(card["horse_number"].astype(str), card["horse_name"], strict=True))
    return Favorite(str(top["horse_number"]), _code(names.get(str(top["horse_number"]))), float(top["win_probability"])), None


def _race_gates(
    conn: sqlite3.Connection, race: pd.Series, card: pd.DataFrame, *, model: DisplayModel, numbers_fixed: bool, exclusion: str | None,
) -> tuple[Snapshot, list[Gate]]:
    """v2 の本命・勝率を出してよいかのゲート（出馬表・対象外・登録・予測・SHA-256・合計・馬の一致）。"""
    gates: list[Gate] = []
    if card.empty:
        gates.append(Gate("card", "出馬表がまだありません"))
    elif not numbers_fixed:
        gates.append(Gate("card", "出馬表の馬番がまだ確定していません"))
    if exclusion:
        gates.append(Gate("excluded_race", f"このレースは予測対象外です（{exclusion}）"))
    if model.error:
        gates.append(Gate("display_model", model.error))
        return Snapshot(pd.DataFrame(), None, []), gates
    start = start_moment(str(race["race_date"]), race["start_time"])
    snapshot = select_snapshot(conn, str(race["race_id"]), version=model.version, sha256=model.sha256,
                               feature_set_version=model.feature_set_version, start=start, label=DISPLAY_LABEL)
    if exclusion and any(g.code == "prediction" for g in snapshot.gates):
        return snapshot, gates  # 対象外のレースに予測が無いのは正常
    gates.extend(snapshot.gates)
    if snapshot.predicted_at is not None and not card.empty and numbers_fixed:
        mismatch = horse_mismatch_gate(card, snapshot.frame, DISPLAY_LABEL)
        if mismatch:
            gates.append(mismatch)
    return snapshot, gates


def day_view(
    conn: sqlite3.Connection, *, race_date: str | None, now: datetime, model: DisplayModel, comparison: ProductionModel,
) -> DayView:
    dates, default_date = candidate_dates(conn, now.astimezone(JST).date())
    target = race_date or default_date
    races = pd.read_sql_query(
        "SELECT * FROM jv_races WHERE race_date = ? ORDER BY place_code, CAST(race_number AS INTEGER)",
        conn, params=(target,), dtype="object",
    )
    last_update = conn.execute("SELECT MAX(finished_at) FROM jv_fetch_log WHERE status = 'ok'").fetchone()[0]
    if races.empty:
        return DayView(target, dates, default_date, [], [], last_update, model, comparison)
    ids = races["race_id"].astype(str).tolist()
    runners = pd.read_sql_query(
        f"SELECT race_id, horse_id, horse_number, horse_name, abnormal_code, fetched_at FROM jv_runners WHERE race_id IN ({_in_clause(ids)})",
        conn, params=ids, dtype="object",
    )
    odds = pd.read_sql_query(
        f"SELECT race_id, MAX(fetched_at) AS fetched_at FROM odds_snapshots WHERE bet_type = 'win'"
        f" AND race_id IN ({_in_clause(ids)}) GROUP BY race_id",
        conn, params=ids, dtype="object",
    )
    odds_at = dict(zip(odds["race_id"], odds["fetched_at"], strict=True))
    places = list(dict.fromkeys(races["place_code"].astype(str)))
    track = track_conditions(conn, target, places, now)
    track_by = {(t.place_code, t.surface): t.label for t in track}

    courses: dict[str, CourseView] = {}
    for _, race in races.iterrows():
        race_id = str(race["race_id"])
        card = runners[runners["race_id"] == race_id]
        numbers_fixed = not card.empty and not (card["horse_number"].fillna("00") == "00").any()
        scratched = tuple(
            f"{r.horse_number} {scratch_label(r.abnormal_code)}"
            for r in card.sort_values("horse_number").itertuples() if scratch_label(r.abnormal_code)
        )
        exclusion = race_exclusion_reason(
            place_code=str(race["place_code"]), data_kubun=_code(race["data_kubun"]), track_code=_code(race["track_code"]),
            condition_codes=tuple(race.get(c) for c in (
                "condition_code_2yo", "condition_code_3yo", "condition_code_4yo", "condition_code_5up", "condition_code_youngest")),
        )
        snapshot, gates = _race_gates(conn, race, card, model=model, numbers_fixed=numbers_fixed, exclusion=exclusion)
        blocking = [g for g in gates if g.code in FAVORITE_BLOCKING_GATES]
        favorite, reason = _favorite(card, snapshot, blocking) if (snapshot.predicted_at or blocking) else (None, None)
        surface = _code(race["surface"])
        distance = pd.to_numeric(race["distance_m"], errors="coerce")
        registered = pd.to_numeric(race["registered_count"], errors="coerce")
        current_track = track_by.get((str(race["place_code"]), surface), "—（障害）" if surface == "障害" else "—")
        summary = RaceSummary(
            race_id=race_id,
            race_key=str(race["race_key"]),
            race_date=target,
            place_code=str(race["place_code"]),
            place_name=_code(race["place_name"]) or place_name(str(race["place_code"])),
            race_number=int(str(race["race_number"])),
            race_name=_code(race["race_name"]) or _code(race["race_name_short10"]),
            grade_code=_code(race.get("grade_code")),
            surface=surface,
            distance_m=None if pd.isna(distance) else int(distance),
            start_time=start_time_label(race["start_time"]),
            runners=int(len(card) - len(scratched)),
            registered=int(len(card)) if pd.isna(registered) else int(registered),
            scratched=scratched,
            numbers_fixed=numbers_fixed,
            exclusion=exclusion,
            predicted_at=snapshot.predicted_at,
            odds_fetched_at=odds_at.get(race_id),
            track_label=f"{current_track}（発表）" if current_track not in ("—", "—（障害）") else current_track,
            updated_at=_latest([race["fetched_at"], *card["fetched_at"].tolist(), snapshot.predicted_at, odds_at.get(race_id)]),
            status=_race_status(race, numbers_fixed, now),
            favorite=favorite,
            favorite_reason=reason,
            **_timepoint_summary(conn, race_id, target, race["start_time"], now, exclusion),
        )
        courses.setdefault(summary.place_code, CourseView(summary.place_code, summary.place_name, [])).races.append(summary)
    return DayView(target, dates, default_date, list(courses.values()), track, last_update, model, comparison)


def _timepoint_summary(conn: sqlite3.Connection, race_id: str, race_date: str, start_time: object, now: datetime,
                       exclusion: str | None) -> dict[str, str]:
    if exclusion:
        return {"timepoint": "", "timepoint_top": ""}
    from keiba_ai.dashboard import ev_view  # 主に使う期待値（Primary EV）の設定を読むだけ

    view = timepoint_view(conn, race_id, race_date=race_date, start_time=start_time, now=now)
    primary = ev_view.current()
    rows = ev_view.order_rows(view.rows, primary)
    top = ""
    if not rows.empty:
        first = rows.iloc[0]
        rank = ev_view.rank_of(first, primary)
        value = ev_view.value_of(first, primary.primary)
        value = ev_view.legacy_value(first) if value is None else value
        if rank is not None and value is not None:
            top = f"期待値1位 {first['horse_number']} {first['horse_name'] or ''}（{value:.2f}）"
    return {"timepoint": view.label, "timepoint_top": top}


# ---- レース詳細 --------------------------------------------------------------------------------------------


@dataclass
class HorseRow:
    horse_number: str
    frame_number: str
    horse_name: str
    jockey_name: str
    status: str  # 出走予定 / 出走取消 / 発走除外 / 競走除外
    scratched: bool
    win_probability: float | None  # v2
    probability_rank: int | None  # v2
    win_odds: float | None
    odds_label: str
    expected_value: float | None  # v2 × 単勝オッズ
    ev_rank: int | None
    v1_probability: float | None = None  # 比較用
    v1_rank: int | None = None

    @property
    def number(self) -> int:
        return int(self.horse_number) if self.horse_number.isdigit() else 99

    @property
    def difference(self) -> float | None:
        """v2 − v1（勝率の差）。"""
        return None if self.win_probability is None or self.v1_probability is None else self.win_probability - self.v1_probability


@dataclass
class RaceDetail:
    race: RaceSummary | None
    horses: list[HorseRow]
    gates: list[Gate]
    waiting: str | None
    model: DisplayModel
    comparison: ProductionModel | None = None
    model_version: str | None = None
    predicted_at: str | None = None
    history_through: str | None = None
    odds_official_at: str | None = None
    odds_fetched_at: str | None = None
    odds_checked_at: str | None = None
    odds_kind: str | None = None
    track: TrackUsed | None = None
    v1_predicted_at: str | None = None
    v1_messages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def show_ev(self) -> bool:
        return not self.gates

    @property
    def show_probability(self) -> bool:
        return self.predicted_at is not None and not any(g.code in PROBABILITY_BLOCKING_GATES for g in self.gates)

    @property
    def show_favorite(self) -> bool:
        return self.show_probability and not any(g.code in FAVORITE_BLOCKING_GATES for g in self.gates)

    @property
    def favorite(self) -> HorseRow | None:
        if not self.show_favorite:
            return None
        return next((h for h in self.horses if h.probability_rank == 1), None)

    @property
    def favorite_reasons(self) -> list[str]:
        return [g.message for g in self.gates if g.code in FAVORITE_BLOCKING_GATES]

    def sorted_horses(self, sort_key: str) -> tuple[list[HorseRow], str]:
        """指定の並び順（期待値順→勝率順→馬番順の順で、表示できるものに落とす）。同順位は勝率→馬番で安定させる。"""
        key = sort_key
        if key == SORT_EV and not self.show_ev:
            key = SORT_PROBABILITY
        if key == SORT_PROBABILITY and not self.show_probability:
            key = SORT_NUMBER
        if key == SORT_EV:
            ordered = sorted(self.horses, key=lambda h: (h.ev_rank is None, h.ev_rank or 0, h.number))
        elif key == SORT_PROBABILITY:
            ordered = sorted(self.horses, key=lambda h: (h.probability_rank is None, h.probability_rank or 0, h.number))
        else:
            ordered = sorted(self.horses, key=lambda h: h.number)
        return ordered, key


def race_detail(
    conn: sqlite3.Connection, *, race_key: str, now: datetime, model: DisplayModel, comparison: ProductionModel,
) -> RaceDetail:
    race_row = pd.read_sql_query("SELECT * FROM jv_races WHERE race_key = ?", conn, params=(race_key,), dtype="object")
    detail = RaceDetail(race=None, horses=[], gates=[], waiting=None, model=model, comparison=comparison)
    gates = detail.gates
    if race_row.empty:
        detail.waiting = WAITING_CARD
        gates.append(Gate("card", "出馬表がまだありません（出馬表の提供待ち）"))
        return detail
    view = day_view(conn, race_date=str(race_row["race_date"].iloc[0]), now=now, model=model, comparison=comparison)
    summary = next((r for c in view.courses for r in c.races if r.race_key == race_key), None)
    detail.race = summary
    if summary is None:
        detail.waiting = WAITING_CARD
        gates.append(Gate("card", "出馬表がまだありません（出馬表の提供待ち）"))
        return detail
    race = race_row.iloc[0]
    card = jv_store.runners_for_race(conn, summary.race_id)
    snapshot, race_gates = _race_gates(conn, race, card, model=model, numbers_fixed=summary.numbers_fixed, exclusion=summary.exclusion)
    gates.extend(race_gates)
    if any(g.code == "card" for g in gates):
        detail.waiting = WAITING_CARD if card.empty else WAITING_NUMBERS
    if any(g.code == "prediction" for g in gates):
        detail.waiting = detail.waiting or WAITING_PREDICTION
    others = {v for v, _, _ in jv_store.prediction_versions(conn, summary.race_id)} - {model.version, comparison.version}
    if others:
        detail.notes.append(OTHER_MODELS_NOTE)

    predictions = snapshot.frame if snapshot.predicted_at is not None else pd.DataFrame()
    if snapshot.predicted_at is not None:
        detail.model_version = model.version
        detail.predicted_at = snapshot.predicted_at
        history = predictions["history_through"].dropna()
        detail.history_through = str(history.iloc[0]) if not history.empty else None
        detail.track = track_used(snapshot)
        if detail.history_through is None:
            gates.append(Gate("history", f"{DISPLAY_LABEL}の予測に使った過去結果の最終日が記録されていません"))

    # 取消・除外（従来の規則: 1頭でもいれば期待値順位を出さない）
    if summary.scratched:
        gates.append(Gate("scratched", "取消・除外の馬がいます（" + "、".join(f"馬番{s}" for s in summary.scratched) + "）"))

    # オッズ（最新スナップショット）と、expected-value コマンドと同じ判定
    odds = jv_store.latest_win_snapshot(conn, summary.race_key)
    checked_at: str | None = None
    if not odds.empty:
        dataspec = str(odds["source"].iloc[0]).split(":")[-1]
        last_ok = jv_store.last_successful_fetch(conn, dataspec, summary.race_key)
        last_attempt = jv_store.latest_fetch_attempt(conn, dataspec, summary.race_key)
        snapshot_fetched = str(odds["fetched_at"].iloc[0])
        checked_at = max((t for t in (snapshot_fetched, last_ok) if t), key=lambda t: datetime.fromisoformat(t))
        detail.odds_fetched_at = snapshot_fetched
        detail.odds_checked_at = checked_at
        official = odds["official_timestamp"].iloc[0]
        detail.odds_official_at = None if pd.isna(official) else str(official)
        detail.odds_kind = ODDS_DATA_KUBUN_LABELS.get(_code(odds["data_kubun"].iloc[0]), "不明")
    else:
        last_attempt = jv_store.latest_fetch_attempt(conn, "0B31", summary.race_key)
        last_ok = jv_store.last_successful_fetch(conn, "0B31", summary.race_key)
        detail.waiting = detail.waiting or WAITING_ODDS
        gates.append(Gate("odds", "単勝オッズがまだ取得されていません（オッズ待ち）"))

    ranked = pd.DataFrame()
    if not predictions.empty:
        table = predictions.copy()
        if not odds.empty:
            table = table.merge(odds[["horse_number", "odds", "odds_status"]], on="horse_number", how="left")
            table["win_odds"] = table["odds"].where(table["odds_status"] == "ok")
        else:
            table["win_odds"] = float("nan")
        ranked = rank_by_expected_value(table)  # 期待値 = v2 の補正後勝率 × 単勝オッズ
    usable = int(ranked["expected_payout_ratio"].notna().sum()) if not ranked.empty else 0
    problems = ranking_problems(
        now=now,
        race_date=summary.race_date,
        start_time=summary.start_time.replace(":", "") if summary.start_time != "未定" else None,
        odds_data_kubun=_code(odds["data_kubun"].iloc[0]) if not odds.empty else None,
        # オッズが無いときは「オッズ待ち」を上で出しているので、鮮度と数値オッズの判定はここでは重ねない
        odds_checked_at=checked_at if not odds.empty else now.isoformat(),
        last_attempt=last_attempt,
        last_ok_at=last_ok,
        history_through=detail.history_through,
        usable_odds=usable if not odds.empty and not predictions.empty else 1,
    )
    gates.extend(Gate("ranking", p) for p in problems)

    # 比較用 v1（v2 の代わりには使わない）
    v1 = pd.DataFrame()
    if comparison.error or not comparison.version:
        detail.v1_messages.append(f"{COMPARISON_LABEL}のモデルを確認できません。{comparison.error or ''}")
    else:
        start = start_moment(summary.race_date, race["start_time"])
        v1_snapshot = select_snapshot(conn, summary.race_id, version=comparison.version, sha256=comparison.sha256,
                                      feature_set_version=None, start=start, label=COMPARISON_LABEL)
        mismatch = horse_mismatch_gate(card, v1_snapshot.frame, COMPARISON_LABEL) if v1_snapshot.predicted_at and not card.empty else None
        messages = [g.message for g in v1_snapshot.gates] + ([mismatch.message] if mismatch else [])
        if v1_snapshot.predicted_at:
            detail.v1_predicted_at = v1_snapshot.predicted_at
        if messages:
            detail.v1_messages.extend(messages)
        elif v1_snapshot.predicted_at:
            v1 = v1_snapshot.frame
    v1_p = dict(zip(v1["horse_number"].astype(str), v1["win_probability"], strict=True)) if not v1.empty else {}
    v1_ranks = probability_ranks(v1) if not v1.empty else {}

    # 馬ごとの行
    by_number = ranked.set_index("horse_number") if not ranked.empty else pd.DataFrame()
    ranks = probability_ranks(predictions) if not predictions.empty else {}
    odds_by = odds.set_index("horse_number") if not odds.empty else pd.DataFrame()
    for r in card.itertuples(index=False):
        number = str(r.horse_number)
        scratch = scratch_label(r.abnormal_code)
        p = ev = rank = odds_value = None
        if number in by_number.index:
            row = by_number.loc[number]
            p = float(row["win_probability"])
            ev = None if pd.isna(row["expected_payout_ratio"]) else float(row["expected_payout_ratio"])
            rank = None if pd.isna(row["expected_value_rank"]) else int(row["expected_value_rank"])
        odds_label = "—"
        if number in odds_by.index:
            o = odds_by.loc[number]
            if _code(o["odds_status"]) == "ok" and not pd.isna(o["odds"]):
                odds_value = float(o["odds"])
                odds_label = f"{odds_value:.1f}"
            else:
                odds_label = ODDS_STATUS_LABELS.get(_code(o["odds_status"]), "—") or "—"
        detail.horses.append(HorseRow(
            horse_number=number,
            frame_number=_code(r.frame_number),
            horse_name=_code(r.horse_name),
            jockey_name=_code(r.jockey_name),
            status=scratch or "出走予定",
            scratched=scratch is not None,
            win_probability=p,
            probability_rank=ranks.get(number),
            win_odds=odds_value,
            odds_label=odds_label,
            expected_value=ev,
            ev_rank=rank,
            v1_probability=None if v1_p.get(number) is None else float(v1_p[number]),
            v1_rank=v1_ranks.get(number),
        ))
    # 表示してはいけない値は、画面に渡す前に消しておく（画面側の表示漏れがあっても出ないように）
    for horse in detail.horses:
        if not detail.show_ev:
            horse.expected_value = horse.ev_rank = None
        if not detail.show_probability:
            horse.win_probability = horse.probability_rank = None
    return detail


# ---- v7 LightGBM の発走30/20/10/5分前スナップショット（保存済みの値をそのまま表示。再計算しない） ------------------------------

TIMEPOINT_SLOTS: tuple[str, ...] = ("30", "20", "10", "5")  # 発走までの分（小さいほど発走に近い）
# 5分前が最終予測（v7）。5分前が保存されていないときは、発走に最も近い10分前を表示上の最終予測として扱う
TIMEPOINT_LABELS: dict[str, str] = {"30": "30分前予測", "20": "20分前予測", "10": "最終予測", "5": "最終予測"}
FINAL_LABEL = "最終予測"
TIMEPOINT_BEFORE = "オッズ更新前（30分前予測の前）"
TIMEPOINT_NOTE = ("LightGBM の発走30分前・20分前・10分前・5分前の予測。5分前が最終予測（保存されていなければ発走に最も近い時点）。"
                  "表示は保存時の値そのもので、発走後に再計算しません"
                  "（EV_current = その時点のAI勝率 × その時点の単勝オッズ。予測最終オッズがあれば EV_projected も表示）。")


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?", (name,)).fetchone() is not None


def timepoint_dates(conn: sqlite3.Connection) -> list[str]:
    """時点別予測が保存されている開催日（過去の開催日を選べるようにする）。"""
    if not _has_table(conn, "timepoint_predictions"):
        return []
    return [str(r[0]) for r in conn.execute("SELECT DISTINCT race_date FROM timepoint_predictions ORDER BY race_date")]


@dataclass
class TimepointView:
    race_id: str
    slot: str | None  # 表示する時点（now までに保存された最新の時点）
    label: str
    rows: pd.DataFrame  # 表示する時点の行（期待値順位 → 勝率順位）
    comparison: pd.DataFrame  # 馬番ごとの 30/20/10分前 のオッズ・AI勝率・期待値
    runs: dict[str, dict[str, object]]  # 時点 → 状態・取得時刻など
    started: bool


def timepoint_label(slot: str | None, *, started: bool) -> str:
    """一覧に出す段階の見出し。10分前・5分前はどちらも「最終予測」（5分前が無い日のフォールバックを含む）。"""
    if slot is None:
        return "最終予測なし（発走前に保存された時点予測がありません）" if started else TIMEPOINT_BEFORE
    label = TIMEPOINT_LABELS.get(slot, f"{slot}分前予測")
    if started:
        return f"{label}（保存済み）" if label == FINAL_LABEL else f"{label}（最終予測なし）"
    return label


def timepoint_view(conn: sqlite3.Connection, race_id: str, *, race_date: str, start_time: object, now: datetime) -> TimepointView:
    """now までに保存された最新の時点のスナップショット。予測時刻が発走時刻より後の行は使わない（保存時にも防いでいる）。"""
    start = start_moment(race_date, start_time)
    started = start is not None and now >= start
    empty = TimepointView(race_id, None, timepoint_label(None, started=started), pd.DataFrame(), pd.DataFrame(), {}, started)
    if not _has_table(conn, "timepoint_predictions"):
        return empty
    frame = pd.read_sql_query("SELECT * FROM timepoint_predictions WHERE race_id = ?", conn, params=(race_id,),
                              dtype={"horse_number": "object", "slot": "object"})
    runs = {str(r[0]): {"status": r[1], "odds_acquired_at": r[2], "odds_announced_at": r[3], "message": r[4]}
            for r in conn.execute("SELECT slot, status, odds_acquired_at, odds_announced_at, message FROM timepoint_runs"
                                  " WHERE race_id = ?", (race_id,))}
    if frame.empty:
        empty.runs = runs
        return empty
    moments = frame["predicted_at"].map(parse_time)
    visible = moments.map(lambda m: m is not None and m <= now and (start is None or m < start))
    frame = frame[visible.astype(bool)]
    if frame.empty:
        empty.runs = runs
        return empty
    slot = min(frame["slot"].unique(), key=lambda s: int(s))  # 30 → 20 → 10 の順に新しい
    rows = frame[frame["slot"] == slot].copy()
    rows["_ev_missing"] = rows["expected_value_rank"].isna()
    rows = rows.sort_values(["_ev_missing", "expected_value_rank", "probability_rank"]).drop(columns="_ev_missing")
    values = ["win_probability", "odds_used", "expected_value",
              *[c for c in ("predicted_final_odds", "ev_current", "ev_projected") if c in frame.columns and frame[c].notna().any()]]
    comparison = frame.pivot_table(index=["horse_number", "horse_name"], columns="slot", values=values, aggfunc="first")
    comparison.columns = [f"{name}_{slot_}" for name, slot_ in comparison.columns]
    comparison = comparison.reset_index().sort_values("horse_number")
    return TimepointView(race_id, slot, timepoint_label(slot, started=started), rows.reset_index(drop=True),
                         comparison.reset_index(drop=True), runs, started)


# ---- 戦略別の成績（evaluate-v4 のバックテスト結果。参考表示） -------------------------------------------------------


def strategy_summary(evaluations_dir: Path) -> dict[str, object] | None:
    """最新の v4 評価結果から「EV1位＋見送り閾値」の成績を読む（無ければ None）。2024年が検証、2025・2026年は参考。"""
    try:
        files = sorted(evaluations_dir.glob("v4-evaluation-*.json"))
        if not files:
            return None
        raw = json.loads(files[-1].read_text(encoding="utf-8"))
        return {"file": files[-1].name, "ev_strategies": raw.get("ev_strategies", {}), "threshold_decision": raw.get("threshold_decision")}
    except (OSError, ValueError):
        return None


def v5_evaluation_summary(evaluations_dir: Path) -> dict[str, object] | None:
    """最新の v5 評価から、2022〜2024年（年ごとの検証）の戦略・市場乖離を読む（無ければ None）。"""
    try:
        files = sorted(evaluations_dir.glob("v5-evaluation-*.json"))
        if not files:
            return None
        raw = json.loads(files[-1].read_text(encoding="utf-8"))
        decision = raw.get("strategy_decision", {})
        label = decision.get("judged_on", "long")
        years = [raw["walk_forward"][str(y)][label] for y in raw.get("validation_years", (2022, 2023, 2024))]
        text = "・".join(f"{k}: {v if isinstance(v, str) else '、'.join(v)}" for k, v in decision.items() if k not in ("rule", "judged_on"))
        return {"file": files[-1].name, "years": years, "decision": text}
    except (OSError, ValueError, KeyError, TypeError):
        return None
