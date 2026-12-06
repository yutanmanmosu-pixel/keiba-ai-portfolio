"""発走30/20/10分前のオッズ取得・予測スナップショット・最終予測の保存と、v3 の騎手特徴量のテスト（値はすべて架空）。"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from keiba_ai import db
from keiba_ai.expected_value import JST
from keiba_ai.timepoints import (
    BasePrediction,
    ModelInfo,
    odds_change,
    run_due_slots,
    select_slot_odds,
    slot_windows,
)

RACE_DATE = "2026-09-26"
POST = datetime(2026, 9, 26, 15, 0, tzinfo=JST)
RACE_ID = "2026092606040801"
RACE_KEY = "202609260601"
PROBS = {"01": 0.40, "02": 0.30, "03": 0.20, "04": 0.10}
MODEL = ModelInfo("win-lgbm-v3-final-test", "win-lgbm-v3-final-test/model.joblib", "0" * 64, "jv-features-v3", "jv-history-test")


def _insert_card(conn: sqlite3.Connection, race_id: str = RACE_ID, race_key: str = RACE_KEY, start_time: str = "1500",
                 race_date: str = RACE_DATE) -> None:
    with conn:
        conn.execute(
            "INSERT INTO jv_races (race_id, race_key, race_date, place_code, place_name, race_number, track_code, surface,"
            " distance_m, start_time, data_kubun, record_created_date, fetched_at, source, condition_code_youngest,"
            " condition_code_5up) VALUES (?, ?, ?, '06', '中山', ?, '11', '芝', 1600, ?, '2', '20260925',"
            " '2026-09-25T12:00:00+09:00', 'test', '005', '005')",
            (race_id, race_key, race_date, race_key[-2:], start_time))
        for number in PROBS:
            conn.execute(
                "INSERT INTO jv_runners (race_id, horse_id, horse_number, horse_name, jockey_code, data_kubun,"
                " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, '01001', '2', '20260925',"
                " '2026-09-25T12:00:00+09:00', 'test')",
                (race_id, f"20200000{number}", number, f"カクウ{number}"))


def _insert_odds(conn: sqlite3.Connection, odds: dict[str, float | None], *, announced: datetime, fetched: datetime,
                 kubun: str = "1", race_id: str = RACE_ID, source: str = "jvlink:0B31") -> None:
    tag = f"{announced.isoformat()}|{kubun}|{sorted(odds.items())}"
    with conn:
        for number, value in odds.items():
            conn.execute(
                "INSERT INTO odds_snapshots (race_id, bet_type, horse_number, odds, odds_raw, popularity, odds_status,"
                " data_kubun, official_timestamp, fetched_at, source, content_hash) VALUES (?, 'win', ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)",
                (race_id, number, value, "0000" if value is None else f"{int(value * 10):04d}",
                 "ok" if value is not None else "cancelled_before_sale", kubun, announced.isoformat(), fetched.isoformat(),
                 source, tag))


class Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment


def _predict(races: pd.DataFrame, stamp: str) -> BasePrediction:
    race_id = str(races["race_id"].iloc[0])
    table = pd.DataFrame({"race_id": race_id, "horse_number": list(PROBS), "horse_id": [f"20200000{n}" for n in PROBS],
                          "horse_name": [f"カクウ{n}" for n in PROBS], "q": list(PROBS.values()), "p": list(PROBS.values())})
    return BasePrediction(table=table, history_through="2026-09-21", track={race_id: ("1", "timed_announcement")})


SLOT_ODDS = {
    "30": {"01": 3.0, "02": 4.0, "03": 6.0, "04": 20.0},
    "20": {"01": 2.5, "02": 4.5, "03": 6.0, "04": 12.0},
    "10": {"01": 2.0, "02": 5.0, "03": 7.5, "04": 8.0},
}


def _fetcher(conn: sqlite3.Connection, clock: Clock, slot: str):  # noqa: ANN202
    def fetch(race: pd.Series) -> None:
        _insert_odds(conn, SLOT_ODDS[slot], announced=clock() - timedelta(minutes=1), fetched=clock())
    return fetch


@pytest.fixture
def conn(tmp_path: Path):  # noqa: ANN201
    with db.connect(tmp_path / "t.db") as connection:
        _insert_card(connection)
        yield connection


def _run(conn: sqlite3.Connection, clock: Clock, slot: str, **kwargs: object):  # noqa: ANN202
    return run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, slot), predict=_predict,
                         model=MODEL, **kwargs)  # type: ignore[arg-type]


def _all_slots(conn: sqlite3.Connection) -> Clock:
    clock = Clock(POST - timedelta(minutes=30))
    for slot, minutes in (("30", 30), ("20", 20), ("10", 10)):
        clock.moment = POST - timedelta(minutes=minutes) + timedelta(seconds=20)
        results = _run(conn, clock, slot)
        assert [r.status for r in results] == ["completed"], results
    return clock


def _saved(conn: sqlite3.Connection, slot: str) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM timepoint_predictions WHERE slot = ? ORDER BY horse_number", conn, params=(slot,))


# 1〜6: 各時点のオッズ・予測・最終予測の保存
def test_each_slot_saves_odds_with_acquired_time_and_predictions(conn: sqlite3.Connection) -> None:
    _all_slots(conn)
    odds = pd.read_sql_query("SELECT * FROM timepoint_odds ORDER BY slot, horse_number", conn)
    for slot in ("30", "20", "10"):
        part = odds[odds["slot"] == slot]
        assert part["odds"].tolist() == list(SLOT_ODDS[slot].values())
        acquired = datetime.fromisoformat(part["acquired_at"].iloc[0])
        assert POST - timedelta(minutes=int(slot)) <= acquired < POST
        assert part["announced_at"].notna().all()
    wide = pd.read_sql_query("SELECT * FROM timepoint_odds_wide ORDER BY horse_number", conn)
    assert wide["odds_30min"].tolist() == [3.0, 4.0, 6.0, 20.0] and wide["odds_10min_acquired_at"].notna().all()
    for slot in ("30", "20", "10"):
        rows = _saved(conn, slot)
        assert len(rows) == 4 and rows["is_final"].eq(int(slot == "10")).all()
        assert rows["win_probability"].sum() == pytest.approx(1.0)
        assert rows["model_version"].eq(MODEL.model_version).all() and rows["feature_set_version"].eq("jv-features-v3").all()
        assert rows["training_data_version"].eq("jv-history-test").all() and rows["model_file"].notna().all()
    runs = dict(conn.execute("SELECT slot, status FROM timepoint_runs").fetchall())
    assert runs == {"30": "completed", "20": "completed", "10": "completed"}
    final = _saved(conn, "10")
    for column in ("race_date", "place_code", "race_number", "race_id", "post_time", "horse_name", "odds_30min", "odds_20min",
                   "odds_10min", "expected_value", "expected_value_rank", "predicted_at"):
        assert final[column].notna().all(), column


# 7: 期待値ランキング
def test_expected_value_ranking_order(conn: sqlite3.Connection) -> None:
    _all_slots(conn)
    final = _saved(conn, "10").sort_values("expected_value_rank")
    # 10分前: 01 0.4×2.0=0.80, 02 0.3×5.0=1.50, 03 0.2×7.5=1.50, 04 0.1×8.0=0.80 → 同値は勝率が高い方が上
    assert final["horse_number"].tolist() == ["02", "03", "01", "04"]
    assert final["expected_value"].tolist() == pytest.approx([1.5, 1.5, 0.8, 0.8])
    assert final["expected_value"].tolist() == pytest.approx((final["win_probability"] * final["odds_10min"]).tolist())


# 8〜10: オッズ変化
def test_odds_changes_between_slots(conn: sqlite3.Connection) -> None:
    _all_slots(conn)
    final = _saved(conn, "10").set_index("horse_number")
    assert final.loc["04", "odds_change_30_to_20_abs"] == pytest.approx(-8.0)
    assert final.loc["04", "odds_change_30_to_20_ratio"] == pytest.approx(0.6)
    assert final.loc["02", "odds_change_20_to_10_abs"] == pytest.approx(0.5)
    assert final.loc["02", "odds_change_20_to_10_ratio"] == pytest.approx(5.0 / 4.5)
    assert final.loc["01", "odds_change_30_to_10_abs"] == pytest.approx(-1.0)
    assert final.loc["01", "odds_change_30_to_10_ratio"] == pytest.approx(2.0 / 3.0)
    thirty = _saved(conn, "30")
    assert thirty["odds_20min"].isna().all() and thirty["odds_change_30_to_20_abs"].isna().all()  # 30分前には後の値が無い
    assert odds_change(None, 3.0) == (None, None) and odds_change(0.0, 3.0) == (None, None)


# 11・12・13: 発走後も残る・再計算しない・再起動後も残る
def test_final_prediction_is_kept_after_post_and_never_recalculated(tmp_path: Path) -> None:
    path = tmp_path / "keep.db"
    with db.connect(path) as conn:
        _insert_card(conn)
        _all_slots(conn)
        before = _saved(conn, "10")
        # 発走後に新しいオッズ（確定オッズを含む）が入っても、処理をもう一度回しても、最終予測は変わらない
        _insert_odds(conn, {"01": 1.5, "02": 9.0, "03": 9.0, "04": 30.0}, announced=POST + timedelta(minutes=5),
                     fetched=POST + timedelta(minutes=6), kubun="4")
        after_post = Clock(POST + timedelta(minutes=10))
        assert _run(conn, after_post, "10") == []
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            with conn:
                conn.execute("UPDATE timepoint_predictions SET expected_value = 9 WHERE slot = '10'")
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            with conn:
                conn.execute("DELETE FROM timepoint_predictions")
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            with conn:
                conn.execute("UPDATE timepoint_odds SET odds = 1.0")
    with db.connect(path) as reopened:  # アプリの再起動に相当
        pd.testing.assert_frame_equal(_saved(reopened, "10"), before)


# 14: 過去日の閲覧（画面の日付の候補と、発走後の表示）
def test_past_date_is_selectable_and_shows_saved_final(conn: sqlite3.Connection) -> None:
    from keiba_ai.dashboard import views

    _all_slots(conn)
    dates, _ = views.candidate_dates(conn, (POST + timedelta(days=60)).date())
    assert RACE_DATE in dates  # 表示の前後の範囲より古い日も選べる
    later = POST + timedelta(days=60)
    view = views.timepoint_view(conn, RACE_ID, race_date=RACE_DATE, start_time="1500", now=later)
    assert view.slot == "10" and view.label == "最終予測（保存済み）" and view.started
    assert view.rows["horse_number"].tolist() == ["02", "03", "01", "04"]
    pd.testing.assert_series_equal(view.rows["expected_value"].reset_index(drop=True),
                                   _saved(conn, "10").sort_values("expected_value_rank")["expected_value"].reset_index(drop=True))
    assert {"win_probability_30", "odds_used_20", "expected_value_10"} <= set(view.comparison.columns)
    # 当日の段階表示: 20分前の時点では「20分前予測」、30分前より前は「オッズ更新前」
    mid = views.timepoint_view(conn, RACE_ID, race_date=RACE_DATE, start_time="1500", now=POST - timedelta(minutes=15))
    assert mid.slot == "20" and mid.label == "20分前予測"
    early = views.timepoint_view(conn, RACE_ID, race_date=RACE_DATE, start_time="1500", now=POST - timedelta(minutes=45))
    assert early.slot is None and early.label == views.TIMEPOINT_BEFORE


# 15: 未来情報（オッズの時刻）
def test_slot_odds_use_only_information_available_at_prediction_time(conn: sqlite3.Connection) -> None:
    as_of = POST - timedelta(minutes=20)
    _insert_odds(conn, {"01": 3.0, "02": 4.0, "03": 6.0, "04": 20.0}, announced=as_of - timedelta(minutes=5),
                 fetched=as_of - timedelta(minutes=4))
    _insert_odds(conn, {"01": 2.0, "02": 4.0, "03": 6.0, "04": 20.0}, announced=as_of + timedelta(minutes=1),
                 fetched=as_of + timedelta(minutes=2))  # 予測時刻より後の発表
    _insert_odds(conn, {"01": 1.1, "02": 4.0, "03": 6.0, "04": 20.0}, announced=as_of - timedelta(minutes=2),
                 fetched=as_of + timedelta(minutes=30), source="jvlink:0B41")  # 後から取得した時系列（予測時点では手元に無い）
    _insert_odds(conn, {"01": 1.2, "02": 4.0, "03": 6.0, "04": 20.0}, announced=as_of - timedelta(minutes=1),
                 fetched=as_of - timedelta(seconds=30), kubun="4")  # 確定オッズ
    chosen = select_slot_odds(conn, RACE_ID, as_of=as_of, post=POST)
    assert chosen is not None and chosen.set_index("horse_number").loc["01", "odds"] == 3.0
    assert select_slot_odds(conn, RACE_ID, as_of=as_of - timedelta(minutes=10), post=POST) is None


def test_odds_stage_features_do_not_use_later_slots() -> None:
    from keiba_ai.timepoint_odds_model import SLOT_FEATURES, stage_features

    frame = pd.DataFrame({"race_id": ["r"] * 3, "base_p": [0.5, 0.3, 0.2], "odds_30": [2.0, 3.0, 5.0],
                          "odds_20": [1.8, 3.5, 5.0], "odds_10": [1.5, 4.0, 6.0]})
    thirty = stage_features(frame, "30")
    assert list(thirty.columns) == list(SLOT_FEATURES["30"]) and not any("20" in c or "10" in c for c in thirty.columns)
    twenty = stage_features(frame, "20")
    assert not any(c.endswith("10") for c in twenty.columns)
    ten = stage_features(frame, "10")
    assert ten["log_ratio_30_10"].tolist() == pytest.approx(np.log([0.75, 4 / 3, 1.2]).tolist())
    assert thirty["support_30"].sum() == pytest.approx(1.0)


def test_odds_stage_refuses_to_train_without_enough_races() -> None:
    from keiba_ai.errors import InsufficientDataError
    from keiba_ai.timepoint_odds_model import train_stage

    frame = pd.DataFrame({"race_id": ["r1"] * 3, "race_date": ["2026-01-01"] * 3, "target": [1, 0, 0], "base_p": [0.5, 0.3, 0.2],
                          "odds_30": [2.0, 3.0, 5.0], "odds_20": [2.0, 3.0, 5.0], "odds_10": [2.0, 3.0, 5.0]})
    with pytest.raises(InsufficientDataError, match="足りません"):
        train_stage(frame, "10")


def test_v3_features_ignore_results_of_the_target_day() -> None:
    from production_fakes_v2 import synthetic_source_v2

    from keiba_ai.lgbm_evaluation import leak_check_v3

    source = synthetic_source_v2(years=range(2017, 2020))
    source["apprentice_code"] = "0"
    day = str(sorted(source["race_date"].unique())[-2])
    assert leak_check_v3(source, day)["mismatched_after_removing_results"] == {}


# 16: 新人騎手の少数サンプル
def test_rookie_small_sample_rate_is_not_extreme() -> None:
    from keiba_ai.production_features_v3 import EB_PRIOR_STARTS, eb_rate

    three_one = eb_rate(np.array([1.0]), np.array([3.0]), np.array([0.062]), EB_PRIOR_STARTS["win"])[0]
    assert 0.07 < three_one < 0.10  # 生の勝率 33% ではなく、経験帯の平均 6.2% 付近
    old = (1 + 20 * 0.083) / (3 + 20)  # v1・v2 の方式（全体平均へ20騎乗分）
    assert three_one < old
    assert eb_rate(np.array([0.0]), np.array([0.0]), np.array([0.05]), 33.0)[0] == pytest.approx(0.05)


def test_v3_features_shrink_new_jockey_towards_experience_band() -> None:
    from production_fakes_v2 import synthetic_source_v2

    from keiba_ai.production_features_v3 import build_features_v3

    source = synthetic_source_v2(years=range(2017, 2019))
    source["apprentice_code"] = "0"
    last = source["race_date"].max()
    target_race = source[source["race_date"] == last]["race_id"].iloc[0]
    rookie = source["race_id"].isin(source[source["race_date"] < last]["race_id"].drop_duplicates().iloc[-3:])
    # 新人騎手 "09999" が直前の3レースで1回勝ち、対象レースにも騎乗する
    idx = source[rookie].groupby("race_id").head(1).index
    source.loc[idx, "jockey_code"] = "09999"
    source.loc[idx, "finish_position"] = [1, 5, 6][: len(idx)]
    target_idx = source[source["race_id"] == target_race].index[0]
    source.loc[target_idx, "jockey_code"] = "09999"
    source.loc[target_idx, "apprentice_code"] = "3"
    features = build_features_v3(source)
    row = features.loc[target_idx]
    assert row["jockey_career_starts"] == 3
    assert row["jockey_eb_win_rate_365d"] < 0.2  # 生の勝率 1/3 をそのまま使わない
    assert row["apprentice_code"] == "3"
    assert "jockey_code" not in features.columns and "jockey_win_rate_365d" not in features.columns


# 17: 重複実行の防止・失敗時の再実行・枠を逃した時点
def test_slots_are_not_run_twice_and_failures_can_retry(tmp_path: Path) -> None:
    path = tmp_path / "dup.db"
    clock = Clock(POST - timedelta(minutes=30) + timedelta(seconds=5))
    with db.connect(path) as conn:
        _insert_card(conn)
        calls = {"n": 0}

        def flaky(race: pd.Series) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("通信エラー（テスト）")
            _insert_odds(conn, SLOT_ODDS["30"], announced=clock() - timedelta(minutes=1), fetched=clock())

        first = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=flaky, predict=_predict, model=MODEL)
        assert [r.status for r in first] == ["failed"]
        clock.moment += timedelta(seconds=30)
        second = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=flaky, predict=_predict, model=MODEL)
        assert [r.status for r in second] == ["completed"]
        clock.moment += timedelta(seconds=30)
        assert run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=flaky, predict=_predict, model=MODEL) == []
    with db.connect(path) as reopened:  # 再起動しても同じ時点を二度保存しない
        clock.moment += timedelta(seconds=30)
        assert run_due_slots(reopened, race_date=RACE_DATE, clock=clock, fetch_odds=flaky, predict=_predict, model=MODEL) == []
        assert reopened.execute("SELECT COUNT(*) FROM timepoint_predictions WHERE slot = '30'").fetchone()[0] == 4
        assert reopened.execute("SELECT attempts FROM timepoint_runs WHERE slot = '30'").fetchone()[0] == 2


def test_missed_slots_are_recorded_without_filling_values(conn: sqlite3.Connection) -> None:
    clock = Clock(POST - timedelta(minutes=9))  # 30分前・20分前の枠を過ぎてから起動（10分前の枠の中）
    results = _run(conn, clock, "10")
    assert sorted((r.slot, r.status) for r in results) == [("10", "completed"), ("20", "missed"), ("30", "missed")]
    assert conn.execute("SELECT COUNT(*) FROM timepoint_predictions WHERE slot != '10'").fetchone()[0] == 0
    final = _saved(conn, "10")
    assert final["odds_30min"].isna().all() and final["odds_20min"].isna().all()  # 無い値を推測で埋めない
    assert final["odds_change_30_to_10_abs"].isna().all() and final["odds_10min"].notna().all()
    assert dict(conn.execute("SELECT slot, status FROM timepoint_runs").fetchall()) == {"30": "missed", "20": "missed", "10": "completed"}


def test_late_start_takes_twenty_minute_slot_once(conn: sqlite3.Connection) -> None:
    clock = Clock(POST - timedelta(minutes=12))  # 20分前の枠の途中で起動 → 20分前として1回だけ（30分前は missed）
    results = _run(conn, clock, "20")
    assert sorted((r.slot, r.status) for r in results) == [("20", "completed"), ("30", "missed")]
    acquired = conn.execute("SELECT odds_acquired_at FROM timepoint_runs WHERE slot = '20'").fetchone()[0]
    assert datetime.fromisoformat(acquired) == clock.moment  # 予定時刻ではなく実取得時刻を記録


def test_no_ten_minute_odds_after_post(conn: sqlite3.Connection) -> None:
    windows = slot_windows(POST)
    assert windows[-1].window_end == POST - timedelta(minutes=1)
    clock = Clock(POST)  # 発走時刻ちょうど
    assert _run(conn, clock, "10") == [] or all(r.status == "missed" for r in _run(conn, clock, "10"))
    assert conn.execute("SELECT COUNT(*) FROM timepoint_odds").fetchone()[0] == 0


def test_timepoint_tables_are_registered_with_timing() -> None:
    from keiba_ai.history_schema import TABLE_TIMING

    assert TABLE_TIMING["timepoint_odds"] == "market" and TABLE_TIMING["timepoint_predictions"] == "model_output"


# v4: 予測最終オッズ・EV_current / EV_projected・実際の最終オッズ（評価専用）
def test_final_prediction_saves_projected_odds_and_both_evs(tmp_path: Path) -> None:
    path = tmp_path / "v4.db"
    with db.connect(path) as conn:
        _insert_card(conn)
        clock = Clock(POST - timedelta(minutes=30))
        calls: list[str] = []

        def stage(slot: str, table: pd.DataFrame):  # noqa: ANN202
            calls.append(slot)
            return table["p"].to_numpy(dtype=float), f"win-{slot}"

        def final(table: pd.DataFrame):  # noqa: ANN202
            return table["odds_10min"].astype(float).to_numpy() * np.array([1.5, 1.0, 1.0, 1.0]), "final-odds-test"

        for slot, minutes in (("30", 30), ("20", 20), ("10", 10)):
            clock.moment = POST - timedelta(minutes=minutes) + timedelta(seconds=20)
            results = run_due_slots(conn, race_date=RACE_DATE, clock=clock, fetch_odds=_fetcher(conn, clock, slot), predict=_predict,
                                    model=MODEL, odds_stage=stage, final_odds=final)
            assert [r.status for r in results] == ["completed"]
        assert calls == ["30", "20", "10"]
        final_rows = _saved(conn, "10").set_index("horse_number")
        # EV_current = 勝率 × 10分前オッズ、EV_projected = 勝率 × 予測最終オッズ（01 だけ最終オッズを1.5倍と予測）
        assert final_rows.loc["01", "ev_current"] == pytest.approx(0.4 * 2.0)
        assert final_rows.loc["01", "predicted_final_odds"] == pytest.approx(3.0)
        assert final_rows.loc["01", "ev_projected"] == pytest.approx(0.4 * 3.0)
        assert final_rows.loc["02", "ev_projected"] == pytest.approx(0.3 * 5.0)
        # メインの期待値・順位は EV_projected: 02 1.50 → 03 1.50（同値は勝率） → 01 1.20 → 04 0.80
        assert final_rows["expected_value"].to_dict() == pytest.approx(final_rows["ev_projected"].to_dict())
        assert final_rows.sort_values("expected_value_rank").index.tolist() == ["02", "03", "01", "04"]
        assert final_rows["final_odds_model_version"].eq("final-odds-test").all() and final_rows["win_model_version"].eq("win-10").all()
        assert _saved(conn, "30")["predicted_final_odds"].isna().all()  # 最終オッズの予測は10分前だけ
        before = _saved(conn, "10")
        # レース後に確定オッズが入っても、予測の行は変わらず、評価用ビューにだけ実際の最終オッズが出る
        with conn:
            for number, odds in (("01", 2.4), ("02", 6.1), ("03", 7.0), ("04", 9.9)):
                conn.execute("INSERT INTO jv_final_win_odds (race_id, horse_id, horse_number, win_odds_raw, win_odds, data_kubun,"
                             " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, ?, '7', '20260928', '2026-09-28T14:00:00+09:00', 'test')",
                             (RACE_ID, f"20200000{number}", number, f"{int(odds * 10):04d}", odds))
        with pytest.raises(sqlite3.DatabaseError, match="追記のみ"):
            with conn:
                conn.execute("UPDATE timepoint_predictions SET predicted_final_odds = 2.4, ev_projected = 0.96 WHERE horse_number = '01'")
    with db.connect(path) as reopened:
        pd.testing.assert_frame_equal(_saved(reopened, "10"), before)
        view = pd.read_sql_query("SELECT horse_number, predicted_final_odds, actual_final_odds FROM timepoint_prediction_results"
                                 " WHERE slot = '10' ORDER BY horse_number", reopened)
        assert view["actual_final_odds"].tolist() == [2.4, 6.1, 7.0, 9.9]
        assert view["predicted_final_odds"].tolist() == pytest.approx([3.0, 5.0, 7.5, 8.0])


# 前向き検証: 各EVの順位を保存し、確定後の着順・確定オッズ・単勝払戻を別テーブルから結合する
def test_forward_validation_saves_ev_ranks_and_links_results(tmp_path: Path) -> None:
    path = tmp_path / "forward.db"
    with db.connect(path) as conn:
        _insert_card(conn)
        clock = Clock(POST - timedelta(minutes=30))

        def stage(slot: str, table: pd.DataFrame):  # noqa: ANN202
            return table["p"].to_numpy(dtype=float), f"win-{slot}"

        def final(table: pd.DataFrame):  # noqa: ANN202
            odds = table["odds_10min"].astype(float).to_numpy()
            return odds * np.array([1.5, 1.0, 1.0, 1.0]), "final-odds-test", odds * np.array([1.2, 0.8, 0.9, 0.8])

        for slot, minutes in (("30", 30), ("20", 20), ("10", 10)):
            clock.moment = POST - timedelta(minutes=minutes) + timedelta(seconds=20)
            assert [r.status for r in _run(conn, clock, slot, odds_stage=stage, final_odds=final)] == ["completed"]

        rows = _saved(conn, "10").set_index("horse_number")
        # EV_current = 勝率 × 10分前オッズ: 02 1.50 → 03 1.50（同値は勝率の高い順） → 01 0.80 → 04 0.80（同値は勝率の高い順）
        assert rows["ev_current_rank"].to_dict() == {"01": 3, "02": 1, "03": 2, "04": 4}
        # EV_projected: 02 1.50 → 03 1.50 → 01 1.20 → 04 0.80
        assert rows["ev_projected_rank"].to_dict() == {"01": 3, "02": 1, "03": 2, "04": 4}
        # EV_conservative（保守的オッズ 2.4 / 4.0 / 6.75 / 6.4）: 03 1.35 → 02 1.20 → 01 0.96 → 04 0.64
        assert rows["ev_conservative_rank"].to_dict() == {"01": 3, "02": 2, "03": 1, "04": 4}
        assert _saved(conn, "30")["ev_projected_rank"].isna().all()  # 最終オッズの予測は10分前だけ

        before = _saved(conn, "10")
        with conn:  # レース確定後の取り込み（着順・確定単勝オッズ・単勝払戻）
            for number, finish, odds in (("01", 3, 2.4), ("02", 1, 6.1), ("03", 2, 7.0), ("04", 4, 9.9)):
                conn.execute("INSERT INTO jv_runner_results (race_id, horse_id, horse_number, abnormal_code, finish_position,"
                             " data_kubun, record_created_date, fetched_at, source) VALUES (?, ?, ?, '0', ?, '7', '20260928',"
                             " '2026-09-28T14:00:00+09:00', 'test')", (RACE_ID, f"20200000{number}", number, finish))
                conn.execute("INSERT INTO jv_final_win_odds (race_id, horse_id, horse_number, win_odds_raw, win_odds, data_kubun,"
                             " record_created_date, fetched_at, source) VALUES (?, ?, ?, ?, ?, '7', '20260928',"
                             " '2026-09-28T14:00:00+09:00', 'test')", (RACE_ID, f"20200000{number}", number, f"{int(odds * 10):04d}", odds))
            conn.execute("INSERT INTO jv_payouts (race_id, bet_type, selection, payout_raw, payout_yen, popularity)"
                         " VALUES (?, 'win', '02', '0000610', 610, 3)", (RACE_ID,))
            conn.execute("INSERT INTO jv_payout_races (race_id, not_established_flags_json, special_payment_flags_json,"
                         " refund_flags_json, refund_horse_flags_raw, refund_frame_flags_raw, refund_same_frame_flags_raw,"
                         " data_kubun, record_created_date, fetched_at, source) VALUES (?, '{}', '{}', '{}', '', '', '', '7',"
                         " '20260928', '2026-09-28T14:00:00+09:00', 'test')", (RACE_ID,))
        pd.testing.assert_frame_equal(_saved(conn, "10"), before)  # 予測スナップショットは確定後も変わらない

        view = pd.read_sql_query("SELECT horse_number, ev_projected_rank, actual_finish_position, actual_final_odds,"
                                 " actual_win_payout_yen, result_settled FROM timepoint_results WHERE slot = '10'"
                                 " ORDER BY horse_number", conn)
        assert view["actual_finish_position"].tolist() == [3, 1, 2, 4]
        assert view["actual_final_odds"].tolist() == [2.4, 6.1, 7.0, 9.9]
        assert view["actual_win_payout_yen"].fillna(0).tolist() == [0, 610, 0, 0]  # 単勝払戻は勝った馬だけ
        assert view["result_settled"].tolist() == [1, 1, 1, 1]


# v7: 30/20/10/5分前の4時点（5分前が最終予測。5分前が無ければ10分前が表示上の最終）
def test_four_slot_plan_windows_and_final_slot() -> None:
    from keiba_ai.timepoints import FOUR_SLOTS, THREE_SLOTS, plan_for, slot_windows

    assert THREE_SLOTS.slots == ("30", "20", "10") and THREE_SLOTS.final_slot == "10"
    assert FOUR_SLOTS.slots == ("30", "20", "10", "5") and FOUR_SLOTS.final_slot == "5"
    assert plan_for(("10", "30", "5", "20"), "5") == FOUR_SLOTS  # 並びは発走から遠い順にそろえる
    assert plan_for() == THREE_SLOTS
    windows = {w.slot: (w.planned_at, w.window_end) for w in slot_windows(POST, FOUR_SLOTS)}
    assert windows["30"] == (POST - timedelta(minutes=30), POST - timedelta(minutes=20))
    assert windows["10"] == (POST - timedelta(minutes=10), POST - timedelta(minutes=5))  # 10分前枠は5分前枠の直前まで
    assert windows["5"] == (POST - timedelta(minutes=5), POST - timedelta(minutes=1))    # 最後の枠は発走1分前まで
    assert FOUR_SLOTS.label("5") == "最終予測" and FOUR_SLOTS.label("10") == "10分前予測"


def test_five_minute_slot_is_saved_as_the_final_prediction(tmp_path: Path) -> None:
    from keiba_ai.timepoints import FOUR_SLOTS, latest_completed_slot

    path = tmp_path / "v7.db"
    with db.connect(path) as conn:
        _insert_card(conn)
        clock = Clock(POST - timedelta(minutes=30))

        def stage(slot: str, table: pd.DataFrame):  # noqa: ANN202
            return table["p"].to_numpy(dtype=float), f"win-{slot}"

        def final_10(table: pd.DataFrame):  # noqa: ANN202
            return table["odds_10min"].astype(float).to_numpy() * 1.1, "final-odds-10"

        def final_5(table: pd.DataFrame):  # noqa: ANN202
            return table["odds_5min"].astype(float).to_numpy() * 1.05, "final-odds-5"

        for slot in FOUR_SLOTS.slots:
            clock.moment = POST - timedelta(minutes=int(slot)) + timedelta(seconds=20)
            results = run_due_slots(conn, race_date=RACE_DATE, clock=clock,
                                    fetch_odds=_fetcher(conn, clock, "10" if slot == "5" else slot),
                                    predict=_predict, model=MODEL, odds_stage=stage, plan=FOUR_SLOTS,
                                    final_odds_by_slot={"10": final_10, "5": final_5})
            assert "completed" in [r.status for r in results], (slot, results)  # 枠を過ぎた時点は missed になる
        saved = pd.read_sql_query("SELECT slot, is_final, COUNT(*) AS rows, SUM(predicted_final_odds IS NOT NULL) AS with_final"
                                  " FROM timepoint_predictions GROUP BY slot, is_final", conn)
        by_slot = saved.set_index("slot")
        assert by_slot.loc["5", "is_final"] == 1  # 5分前だけが最終予測
        assert by_slot.loc["10", "is_final"] == 0 and by_slot.loc["30", "is_final"] == 0
        assert by_slot.loc["5", "with_final"] == 4 and by_slot.loc["10", "with_final"] == 4  # 10分前も予測最終オッズを持つ
        assert by_slot.loc["20", "with_final"] == 0
        assert latest_completed_slot(conn, RACE_ID) == "5"  # 発走に最も近い保存済みの時点
        # 10分前の予測は消えずに残る（履歴）
        assert int(pd.read_sql_query("SELECT COUNT(*) AS n FROM timepoint_predictions WHERE slot = '10'", conn)["n"].iloc[0]) == 4


def test_falls_back_to_the_ten_minute_prediction_when_five_is_missing(tmp_path: Path) -> None:
    from keiba_ai.timepoints import FOUR_SLOTS, latest_completed_slot, mark_missed

    path = tmp_path / "fallback.db"
    with db.connect(path) as conn:
        _insert_card(conn)
        clock = Clock(POST - timedelta(minutes=10) + timedelta(seconds=20))
        assert "completed" in [r.status for r in _run(conn, clock, "10", plan=FOUR_SLOTS)]
        clock.moment = POST + timedelta(minutes=1)  # 5分前の枠を逃したまま発走した
        assert mark_missed(conn, RACE_ID, POST, clock(), FOUR_SLOTS) == ["5"]
        assert latest_completed_slot(conn, RACE_ID) == "10"  # 表示上の最終予測は10分前
        rows = pd.read_sql_query("SELECT slot, is_final FROM timepoint_predictions", conn)
        assert rows["slot"].tolist() == ["10"] * 4 and rows["is_final"].sum() == 0  # 保存済みの行は書き換えない
        runs = pd.read_sql_query("SELECT slot, status FROM timepoint_runs ORDER BY slot", conn)
        assert dict(zip(runs["slot"], runs["status"], strict=True))["5"] == "missed"


def test_slot_five_rows_are_append_only(tmp_path: Path) -> None:
    from keiba_ai.timepoints import FOUR_SLOTS

    path = tmp_path / "append.db"
    with db.connect(path) as conn:
        _insert_card(conn)
        clock = Clock(POST - timedelta(minutes=5) + timedelta(seconds=20))
        assert "completed" in [r.status for r in _run(conn, clock, "10", plan=FOUR_SLOTS)]
        assert int(conn.execute("SELECT COUNT(*) FROM timepoint_predictions WHERE slot = '5'").fetchone()[0]) == 4
        for statement in ("UPDATE timepoint_predictions SET win_probability = 0.9 WHERE slot = '5'",
                          "DELETE FROM timepoint_predictions WHERE slot = '5'",
                          "UPDATE timepoint_odds SET odds = 1.0 WHERE slot = '5'"):
            with pytest.raises(sqlite3.DatabaseError, match="追記のみ"), conn:
                conn.execute(statement)
