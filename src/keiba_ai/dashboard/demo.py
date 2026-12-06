"""デモ・テスト用の架空データの DB を作る（本番DBには書かない）。

- 表の作りは本番と同じ（keiba_ai.db.connect）。馬名・騎手名などはすべて架空。
- 表 dashboard_demo を作り、画面は「デモ用の架空データ」と大きく表示する。
- 本番DB（data/processed/keiba.db）や、dashboard_demo の無い既存の DB には書かない（止める）。

  python -m keiba_ai.dashboard.demo --out data/demo/dashboard_demo.db
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from keiba_ai import db, jv_store
from keiba_ai.expected_value import JST
from keiba_ai.track_conditions import SurfaceCondition, TrackConditionRecord, save_track_condition_fetch

DEMO_TABLE = "dashboard_demo"
DEMO_OTHER_MODEL = "win-hgb-demo-other"
DEMO_EXPERIMENT = ("win-hgb-v2-demo-experiment", "e" * 64, "jv-features-v2")  # デモ用の表示モデル v2 HGB（架空）
DEMO_FORWARD_DIR = Path("data") / "demo" / "forward-demo"
PRODUCTION_DB_NAME = Path("data") / "processed" / "keiba.db"
DEMO_PLACE = "05"  # 東京
DEMO_PLACE_2 = "08"  # 京都（馬場状態は未取得）
DEMO_KAI, DEMO_NICHI = "04", "03"


@dataclass(frozen=True)
class DemoModel:
    version: str
    sha256: str
    feature_set_version: str = "jv-features-v1"


@dataclass(frozen=True)
class Scenario:
    race_number: int
    name: str
    probabilities: tuple[float, ...]
    odds: tuple[float | None, ...] | None  # None=オッズ未取得
    start_offset_minutes: int = 60
    odds_age_minutes: float = 1
    history_days_before: int = 6
    predicted: bool = True
    scratched: dict[int, str] | None = None  # 馬番 -> 異常区分コード
    numbers_fixed: bool = True
    track_code: str = "11"  # 芝
    other_model_newer: bool = False
    extra_card_horse: bool = False
    place_code: str = DEMO_PLACE
    wrong_sha: bool = False  # v2 の予測の SHA-256 が登録と違う
    bad_sum: bool = False  # v2 のレース内確率合計が 1 でない
    after_start_only: bool = False  # v2 の予測が発走時刻以降にしか保存されていない


# probabilities は表示用 v2 HGB の勝率（期待値 = v2 勝率 × オッズ）。比較用 v1 は少しずらした値を作る。
# R2 は 2・4・5番の期待値が同じ 0.8（勝率の高い順→馬番の小さい順に並ぶことの確認用）
SCENARIOS: tuple[Scenario, ...] = (
    Scenario(1, "正常（期待値順位を表示）", (0.30, 0.25, 0.20, 0.15, 0.10), (2.8, 4.6, 5.5, 6.2, 12.0)),
    Scenario(2, "期待値が同じ馬（馬番の小さい順）", (0.30, 0.20, 0.20, 0.20, 0.10), (3.0, 4.0, 5.0, 4.0, 8.0)),
    Scenario(3, "オッズが古い", (0.40, 0.30, 0.20, 0.10), (2.2, 3.5, 5.0, 9.0), odds_age_minutes=30),
    Scenario(4, "過去結果が古い", (0.35, 0.35, 0.30), (2.5, 3.0, 3.8), history_days_before=30),
    Scenario(5, "取消あり", (0.40, 0.35, 0.25), (2.0, 3.1, 4.4, None), scratched={4: "1"}),
    Scenario(6, "予測待ち", (0.25, 0.25, 0.25, 0.25), (3.0, 4.0, 5.0, 6.0), predicted=False),
    Scenario(7, "オッズ待ち", (0.50, 0.30, 0.20), None, track_code="23"),
    Scenario(8, "発走時刻を過ぎた", (0.50, 0.30, 0.20), (1.8, 3.4, 6.0), start_offset_minutes=-5),
    Scenario(9, "別モデルの新しい予測あり（混ぜない）", (0.45, 0.35, 0.20), (2.1, 3.0, 5.2), other_model_newer=True),
    Scenario(10, "馬番の確定待ち", (0.5, 0.5), None, predicted=False, numbers_fixed=False),
    Scenario(11, "出馬表と予測の馬が一致しない", (0.5, 0.3, 0.2), (2.0, 3.0, 4.0), extra_card_horse=True, track_code="24"),
    Scenario(12, "障害（予測対象外）", (0.5, 0.5), (2.0, 2.0), predicted=False, track_code="51"),
    Scenario(1, "京都の正常レース", (0.6, 0.4), (1.5, 2.6), place_code=DEMO_PLACE_2, track_code="24"),
    Scenario(2, "v2 の SHA-256 が登録と違う", (0.5, 0.3, 0.2), (2.0, 3.0, 5.0), place_code=DEMO_PLACE_2, track_code="24", wrong_sha=True),
    Scenario(3, "v2 の確率合計が不正", (0.5, 0.3, 0.2), (2.0, 3.0, 5.0), place_code=DEMO_PLACE_2, track_code="24", bad_sum=True),
    Scenario(4, "発走時刻以降の v2 予測しかない", (0.5, 0.3, 0.2), (2.0, 3.0, 5.0), place_code=DEMO_PLACE_2, track_code="24",
             start_offset_minutes=-10, after_start_only=True),
)

JOCKEYS = ("架空 一郎", "試験 二郎", "見本 三郎", "仮名 四郎", "例示 五郎", "模擬 六郎")


def race_date_of(now: datetime) -> str:
    return now.astimezone(JST).date().isoformat()


def race_id_of(race_date: str, place_code: str, race_number: int) -> str:
    return f"{race_date.replace('-', '')}{place_code}{DEMO_KAI}{DEMO_NICHI}{race_number:02d}"


def horse_id_of(s: Scenario, number: int) -> str:
    return f"2023{s.place_code}{s.race_number:02d}{number:02d}"


def race_key_of(race_date: str, place_code: str, race_number: int) -> str:
    return f"{race_date.replace('-', '')}{place_code}{race_number:02d}"


def _check_target(path: Path) -> None:
    resolved = path.resolve()
    if resolved.name == PRODUCTION_DB_NAME.name and resolved.parent.name == "processed":
        raise SystemExit(f"本番DBと同じ場所（{resolved}）にはデモ用データを作りません。")
    if resolved.exists():
        conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
        try:
            marked = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (DEMO_TABLE,)).fetchone()
        finally:
            conn.close()
        if not marked:
            raise SystemExit(f"{resolved} はデモ用DBではありません（{DEMO_TABLE} がありません）。上書きしません。")
        resolved.unlink()


def build_demo_db(
    path: Path, *, now: datetime, model: DemoModel, comparison: DemoModel | None = None,
    scenarios: tuple[Scenario, ...] = SCENARIOS,
) -> Path:
    """架空データの DB を作る。model は表示用 v2 HGB（馬場状態の記録つき）、comparison は比較用 v1。
    時刻はすべて now を基準にする（画面側も同じ now で表示すると状態がそろう）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    _check_target(path)
    now = now.astimezone(JST)
    race_date = race_date_of(now)
    card_time = (now - timedelta(hours=20)).isoformat(timespec="seconds")
    with db.connect(path) as conn:
        with conn:
            conn.execute(f"CREATE TABLE {DEMO_TABLE} (note TEXT NOT NULL, created_at TEXT NOT NULL)")
            conn.execute(f"INSERT INTO {DEMO_TABLE} VALUES (?, ?)", ("デモ用の架空データ。実在の馬・騎手・オッズではありません。", now.isoformat()))
        for s in scenarios:
            _add_race(conn, s, race_date=race_date, now=now, card_time=card_time, model=model, comparison=comparison)
        _add_track_conditions(conn, race_date=race_date, now=now)
    return path


def _add_race(
    conn: sqlite3.Connection, s: Scenario, *, race_date: str, now: datetime, card_time: str, model: DemoModel,
    comparison: DemoModel | None = None,
) -> None:
    race_id = race_id_of(race_date, s.place_code, s.race_number)
    race_key = race_key_of(race_date, s.place_code, s.race_number)
    stagger = (s.race_number - 1) * 5 if s.start_offset_minutes > 0 else 0
    start = now + timedelta(minutes=s.start_offset_minutes + stagger)
    count = len(s.odds) if s.odds is not None else len(s.probabilities)
    count = max(count, len(s.probabilities) + (1 if s.extra_card_horse else 0) + len(s.scratched or {}))
    surface = "障害" if s.track_code.startswith("5") else ("芝" if s.track_code < "20" else "ダート")
    common = {"fetched_at": card_time, "source": "demo", "fetch_id": None}
    with conn:
        conn.execute(
            "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, kai, nichi, race_number, race_name,"
            " race_name_short10, grade_code, race_type_code, condition_code_youngest, distance_m, track_code, surface,"
            " course_kubun, start_time, registered_count, starters_count, data_kubun, record_created_date, fetched_at, source,"
            " condition_code_2yo, condition_code_3yo, condition_code_4yo, condition_code_5up)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '13', '005', ?, ?, ?, '', ?, ?, ?, '2', ?, ?, ?, '', '005', '', '')",
            (race_id, race_key, race_date, s.place_code, {"05": "東京", "08": "京都"}[s.place_code], DEMO_KAI, DEMO_NICHI,
             f"{s.race_number:02d}", f"【デモ】{s.name}", f"デモ{s.race_number}R", 1600, s.track_code, surface,
             f"{start:%H%M}", count, count, race_date.replace("-", ""), common["fetched_at"], common["source"]),
        )
        for number in range(1, count + 1):
            code = (s.scratched or {}).get(number, "0")
            conn.execute(
                "INSERT INTO jv_runners (race_id, horse_id, horse_number, frame_number, horse_name, sex_code, sex, age,"
                " jockey_code, jockey_name, carried_weight, abnormal_code, data_kubun, record_created_date, fetched_at, source)"
                " VALUES (?, ?, ?, ?, ?, '1', '牡', 3, ?, ?, 56.0, ?, '2', ?, ?, ?)",
                (race_id, horse_id_of(s, number),
                 f"{number:02d}" if s.numbers_fixed else "00", f"{(number + 1) // 2}" if s.numbers_fixed else "0",
                 f"デモホース{s.race_number}-{number}", f"0{number:04d}", JOCKEYS[(number - 1) % len(JOCKEYS)], code,
                 race_date.replace("-", ""), common["fetched_at"], common["source"]),
            )
    if s.predicted:
        from keiba_ai.production_service_v2 import save_win_predictions_v2

        predicted_at = ((now - timedelta(minutes=5)) if s.after_start_only else (now - timedelta(minutes=40))).isoformat(timespec="seconds")
        history = (datetime.fromisoformat(race_date) - timedelta(days=s.history_days_before)).date().isoformat()
        active = [n for n in range(1, count + 1) if n not in (s.scratched or {})]
        if s.extra_card_horse:
            active = active[:-1]
        scale = 0.8 if s.bad_sum else 1.0
        base = [
            {"race_id": race_id, "horse_number": f"{n:02d}", "win_probability": p * scale, "raw_win_probability": p * scale,
             "predicted_at": predicted_at, "history_through": history, "horse_id": horse_id_of(s, n), "input_snapshot_at": card_time}
            for n, p in zip(active, s.probabilities, strict=True)
        ]
        track = _track_fields(now=now, surface=surface, place_code=s.place_code, race_date=race_date, as_of=predicted_at)
        save_win_predictions_v2(conn, [
            {**row, "model_version": model.version, "model_sha256": "b" * 64 if s.wrong_sha else model.sha256,
             "feature_set_version": model.feature_set_version, **track}
            for row in base
        ])
        if comparison is not None:
            weights = [float(r["win_probability"]) * (1.0 + 0.35 * (((i + 1) % 3) - 1)) for i, r in enumerate(base)]
            total = sum(weights)
            jv_store.save_win_predictions(conn, [
                {**row, "win_probability": w / total, "raw_win_probability": w / total, "model_version": comparison.version,
                 "model_sha256": comparison.sha256, "predicted_at": (now - timedelta(minutes=45)).isoformat(timespec="seconds")}
                for row, w in zip(base, weights, strict=True)
            ])
        if s.other_model_newer:
            other_at = (now - timedelta(minutes=5)).isoformat(timespec="seconds")
            jv_store.save_win_predictions(conn, [
                {**row, "model_version": DEMO_OTHER_MODEL, "predicted_at": other_at, "win_probability": 1 / len(base),
                 "model_sha256": "0" * 64}
                for row in base
            ])
    if s.odds is not None:
        fetched = now - timedelta(minutes=s.odds_age_minutes)
        fetch_id = jv_store.start_fetch(conn, "JVRTOpen", "0B31", race_key)
        rows = []
        for number, value in enumerate(s.odds, start=1):
            code = (s.scratched or {}).get(number)
            status = "cancelled_before_sale" if code or value is None else "ok"
            raw = "----" if status != "ok" else f"{round(value * 10):04d}"
            rows.append({
                "race_id": race_id, "bet_type": "win", "horse_number": f"{number:02d}",
                "odds": value if status == "ok" else None, "odds_raw": raw, "popularity": None, "odds_status": status,
                "data_kubun": "1", "official_timestamp": fetched.replace(second=0, microsecond=0).isoformat(),
                "official_timestamp_raw": f"{fetched:%m%d%H%M}", "fetched_at": fetched.isoformat(timespec="seconds"),
                "source": "jvlink:0B31", "content_hash": hashlib.sha256(f"{race_id}{s.odds}".encode()).hexdigest(),
                "fetch_id": fetch_id,
            })
        with conn:
            db.insert_odds_snapshots(conn, rows)
            conn.execute(
                "UPDATE jv_fetch_log SET started_at = ?, finished_at = ?, status = 'ok', return_code = 0 WHERE fetch_id = ?",
                (fetched.isoformat(timespec="seconds"), fetched.isoformat(timespec="seconds"), fetch_id),
            )


def _track_fields(*, now: datetime, surface: str, place_code: str, race_date: str, as_of: str) -> dict[str, object]:
    """v2 の予測行に保存する馬場状態（デモの発表と同じ: 東京芝は時刻付き発表、東京ダートは前日初期状態、京都は欠損）。"""
    day = datetime.fromisoformat(race_date).replace(tzinfo=JST)
    if place_code == DEMO_PLACE and surface == "芝":
        fetched = (now - timedelta(minutes=45)).isoformat(timespec="seconds")
        return {"track_condition_code": "2", "track_condition_status": "announced", "track_condition_source": "timed_announcement",
                "track_condition_announced_at": (now - timedelta(minutes=50)).replace(second=0, microsecond=0).isoformat(),
                "track_condition_fetched_at": fetched, "track_condition_available_at": fetched,
                "track_condition_as_of": as_of, "track_condition_initial_used": 0}
    if place_code == DEMO_PLACE and surface == "ダート":
        fetched = (day - timedelta(hours=3)).isoformat(timespec="seconds")
        return {"track_condition_code": "1", "track_condition_status": "announced", "track_condition_source": "initial_undated",
                "track_condition_announced_at": None, "track_condition_fetched_at": fetched,
                "track_condition_available_at": fetched, "track_condition_as_of": as_of, "track_condition_initial_used": 1}
    return {"track_condition_code": None, "track_condition_status": "not_announced", "track_condition_source": "missing",
            "track_condition_announced_at": None, "track_condition_fetched_at": None, "track_condition_available_at": None,
            "track_condition_as_of": as_of, "track_condition_initial_used": 0}


def write_demo_registration(forward_dir: Path, experiment: DemoModel, *, now: datetime) -> Path:
    """デモ用の v2 HGB の登録ファイル（架空。画面の表示確認だけに使う。SHA-256 の照合はしない）。"""
    import json

    forward_dir.mkdir(parents=True, exist_ok=True)
    path = forward_dir / "forward_registration.json"
    path.write_text(json.dumps({
        "demo": "デモ用の架空の登録。実在のモデルではありません。",
        "registered_at": now.isoformat(timespec="seconds"),
        "v2": {"model_version": experiment.version, "model_sha256": experiment.sha256, "feature_set_version": experiment.feature_set_version},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _add_track_conditions(conn: sqlite3.Connection, *, race_date: str, now: datetime) -> None:
    """東京: 芝は時刻付き発表（稍重）、ダートは前日初期状態（良）。京都は取得に含まれない（未取得）。"""
    day = datetime.fromisoformat(race_date).replace(tzinfo=JST)
    evening = (day - timedelta(hours=3)).isoformat(timespec="seconds")  # 前日 21:00
    announced = (now - timedelta(minutes=50)).replace(second=0, microsecond=0)
    fetched = (now - timedelta(minutes=45)).isoformat(timespec="seconds")

    def record(change_kind: str, raw: str, at: str | None, turf: str, dirt: str, before: tuple[str, str]) -> TrackConditionRecord:
        return TrackConditionRecord(
            data_kubun="1", created_date=race_date.replace("-", ""), race_date=race_date, place_code=DEMO_PLACE,
            kai=DEMO_KAI, nichi=DEMO_NICHI, announced_raw=raw, announced_at=at, change_kind=change_kind,
            surfaces=(SurfaceCondition("芝", turf, before[0]), SurfaceCondition("ダート", dirt, before[1])),
            record_sha256=hashlib.sha256(f"{change_kind}{raw}{turf}{dirt}".encode()).hexdigest(),
        )

    initial = record("1", "00000000", None, "1", "1", ("0", "0"))
    change = record("3", f"{announced:%m%d%H%M}", announced.isoformat(), "2", "0", ("1", "0"))
    for fetched_at, records in ((evening, [initial]), (fetched, [initial, change])):
        fetch_id = jv_store.start_fetch(conn, "JVRTOpen", "0B14", race_date.replace("-", ""))
        save_track_condition_fetch(conn, records, fetch_id=fetch_id, race_date=race_date, fetched_at=fetched_at,
                                   source="jvlink:0B14", status="ok")
        jv_store.finish_fetch(conn, fetch_id, status="ok", return_code=0, record_count=len(records))


def main(argv: list[str] | None = None) -> int:
    from keiba_ai.dashboard.views import production_model

    parser = argparse.ArgumentParser(description="スマホ閲覧画面のデモ用DB（架空データ）を作る")
    parser.add_argument("--out", default=str(Path("data") / "demo" / "dashboard_demo.db"))
    parser.add_argument("--production-config", default=str(Path("config") / "production_model.json"))
    parser.add_argument("--now", help="基準時刻（ISO 8601。既定: 現在）")
    args = parser.parse_args(argv)
    identity = production_model(Path(args.production_config))
    if identity.error or not identity.version or not identity.sha256:
        raise SystemExit(f"本番モデル設定を読めません: {identity.error}")
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(JST)
    experiment = DemoModel(*DEMO_EXPERIMENT)
    path = build_demo_db(Path(args.out), now=now, model=experiment, comparison=DemoModel(identity.version, identity.sha256))
    write_demo_registration(Path(args.out).parent / "forward-demo", experiment, now=now)
    print(f"デモ用DBを作りました: {path}（基準時刻 {now.isoformat(timespec='seconds')}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
