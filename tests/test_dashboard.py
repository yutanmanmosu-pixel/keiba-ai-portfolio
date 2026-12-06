"""スマホ閲覧画面（読取り専用）のテスト。

画面に出すのは v7 LightGBM の時点予測だけで、旧モデル（v1 ロジスティック回帰・v2 HGB）の予測・比較は出さない。
views の旧モデルの読取り（登録の照合・ゲート・比較用 v1）は残っているので、そこは従来どおり確認する。
すべて一時フォルダの架空データの DB・架空の登録を使い、本番DB・本番モデルは読まない。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from keiba_ai import db
from keiba_ai.dashboard import demo, ev_view, readonly_db, views, win5_generate, win5_view
from keiba_ai.dashboard.demo import DemoModel, Scenario, build_demo_db, race_key_of
from keiba_ai import win5_ev
from keiba_ai.expected_value import JST
from keiba_ai.production_selection import ProductionModelConfig, write_production_config

NOW = datetime(2026, 9, 19, 12, 0, tzinfo=JST)
DAY = "2026-09-19"
V1_VERSION = "win-logreg-20990101-000000"
V2 = DemoModel("win-hgb-v2-2018to2024-20990101-000000", "e" * 64, "jv-features-v2")
APP = Path(__file__).resolve().parents[1] / "src" / "keiba_ai" / "dashboard" / "app.py"
FORBIDDEN_WORDS = ("買い", "購入推奨", "推奨購入", "採用済み", "必勝", "おすすめ", "オススメ")
KYOTO = demo.DEMO_PLACE_2
BANNER = "LightGBM・発走30分前/20分前/10分前/5分前の時点予測"
# 画面に出してはいけない旧モデルの表記（V1 ロジスティック回帰・V2 HGB の予測・比較）
OLD_MODEL_WORDS = ("HGB", "hgb", "ロジスティック", "logreg", "本命", "比較用")
# v1 / v2 の版の表記（EV1位 のような別の語に含まれる V1 は除く）
OLD_MODEL_VERSION = re.compile(r"(?<![0-9A-Za-z])[vV][12](?![0-9])")
# 旧モデルの表記が混ざらない架空のレース（デモの既定シナリオ名には v2 の説明が入っているため、この3つを使う）
CLEAN_SCENARIOS = (
    Scenario(1, "正常", (0.30, 0.25, 0.20, 0.15, 0.10), (2.8, 4.6, 5.5, 6.2, 12.0)),
    Scenario(2, "オッズ待ち", (0.50, 0.30, 0.20), None),
    Scenario(3, "予測待ち", (0.40, 0.30, 0.30), (2.0, 3.0, 4.0), predicted=False),
)


def key(race_number: int, place: str = demo.DEMO_PLACE) -> str:
    return race_key_of(DAY, place, race_number)


@pytest.fixture
def production(tmp_path: Path) -> tuple[Path, DemoModel]:
    """比較用 v1: 架空の本番モデル（metadata.json と中身が架空の model.joblib）と、それを指す本番モデル設定。"""
    root = tmp_path / "project"
    model_dir = root / "models" / "production" / V1_VERSION
    model_dir.mkdir(parents=True)
    sha = hashlib.sha256(b"not a real model").hexdigest()
    (model_dir / "metadata.json").write_text(json.dumps({"version": V1_VERSION, "feature_set_version": "jv-features-v1",
                                                         "model_family": "win-logreg", "model_sha256": sha}), encoding="utf-8")
    (model_dir / "model.joblib").write_bytes(b"not a real model")
    config = root / "config" / "production_model.json"
    write_production_config(config, ProductionModelConfig(
        schema_version=1, model_version=V1_VERSION, model_family="win-logreg", feature_set_version="jv-features-v1",
        model_dir=f"models/production/{V1_VERSION}", model_sha256=sha, selected_at="2099-01-01T00:00:00+09:00",
    ))
    return config, DemoModel(V1_VERSION, sha)


@pytest.fixture
def forward_dir(tmp_path: Path) -> Path:
    """表示用 v2 HGB の架空の登録（デモ形式）。"""
    return demo.write_demo_registration(tmp_path / "forward", V2, now=NOW).parent


@pytest.fixture
def demo_db(tmp_path: Path, production: tuple[Path, DemoModel]) -> Path:
    return build_demo_db(tmp_path / "demo" / "dashboard_demo.db", now=NOW, model=V2, comparison=production[1])


def _models(production: tuple[Path, DemoModel], forward: Path) -> tuple[views.DisplayModel, views.ProductionModel]:
    return views.display_model(forward), views.production_model(production[0])


def _detail(path: Path, production: tuple[Path, DemoModel], forward: Path, race_key: str, now: datetime = NOW) -> views.RaceDetail:
    model, comparison = _models(production, forward)
    return readonly_db.read_with_retry(path, lambda conn: views.race_detail(conn, race_key=race_key, now=now, model=model, comparison=comparison))


def _day(path: Path, production: tuple[Path, DemoModel], forward: Path, now: datetime = NOW) -> views.DayView:
    model, comparison = _models(production, forward)
    return readonly_db.read_with_retry(path, lambda conn: views.day_view(conn, race_date=None, now=now, model=model, comparison=comparison))


def _summary(day: views.DayView, race_key: str) -> views.RaceSummary:
    return next(r for c in day.courses for r in c.races if r.race_key == race_key)


def _codes(detail: views.RaceDetail) -> set[str]:
    return {g.code for g in detail.gates}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _forbidden(text: str) -> list[str]:
    """出してはいけない言い方が無いか（「買い目」は WIN5 の組み合わせを指す普通の語なので除く）。"""
    cleaned = text.replace("買い目", "")
    return [w for w in FORBIDDEN_WORDS if w in cleaned]


def _v1_expected(probabilities: tuple[float, ...]) -> list[float]:
    """デモの比較用 v1 の勝率（demo._add_race と同じずらし方）。"""
    weights = [p * (1.0 + 0.35 * (((i + 1) % 3) - 1)) for i, p in enumerate(probabilities)]
    return [w / sum(weights) for w in weights]


# ---- データが無い状態 --------------------------------------------------------------------------------------


def test_no_card_shows_waiting_for_card(tmp_path: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    path = tmp_path / "empty.db"
    with db.connect(path):
        pass
    day = _day(path, production, forward_dir)
    assert day.waiting == views.WAITING_CARD and day.courses == [] and day.race_date == DAY
    detail = _detail(path, production, forward_dir, key(1))
    assert detail.waiting == views.WAITING_CARD and not detail.show_ev and detail.horses == [] and detail.favorite is None


def test_numbers_not_fixed_is_still_waiting_for_card(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(10))
    assert detail.waiting == views.WAITING_NUMBERS and "card" in _codes(detail) and not detail.show_ev and detail.favorite is None
    assert _summary(_day(demo_db, production, forward_dir), key(10)).favorite is None


def test_no_v2_prediction_shows_reason_and_no_favorite(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(6))
    assert detail.waiting == views.WAITING_PREDICTION and "prediction" in _codes(detail)
    assert "v2 HGBの予測がまだ保存されていません" in detail.favorite_reasons[0]
    assert not detail.show_ev and not detail.show_probability and detail.favorite is None
    assert all(h.win_probability is None and h.ev_rank is None and h.v1_probability is None for h in detail.horses)
    summary = _summary(_day(demo_db, production, forward_dir), key(6))
    assert summary.prediction_label == views.WAITING_PREDICTION and summary.favorite is None
    assert "v2 HGBの予測がまだ保存されていません" in str(summary.favorite_reason)


def test_no_odds_keeps_favorite_but_hides_expected_value(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(7))
    assert detail.waiting == views.WAITING_ODDS and _codes(detail) == {"odds"}
    assert detail.show_probability and not detail.show_ev
    assert detail.favorite is not None and detail.favorite.horse_number == "01"
    assert [h.odds_label for h in detail.horses] == ["—", "—", "—"]
    assert all(h.expected_value is None and h.ev_rank is None for h in detail.horses)


# ---- v2 の本命・勝率・期待値 ------------------------------------------------------------------------------------


def test_normal_race_uses_v2_for_favorite_probability_and_expected_value(
    demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path,
) -> None:
    detail = _detail(demo_db, production, forward_dir, key(1))
    assert detail.gates == [] and detail.waiting is None and detail.show_ev and detail.show_favorite
    assert detail.model_version == V2.version and detail.model.version == V2.version
    assert detail.predicted_at == (NOW - timedelta(minutes=40)).isoformat(timespec="seconds")
    favorite = detail.favorite
    assert favorite is not None and (favorite.horse_number, favorite.horse_name, favorite.win_probability) == ("01", "デモホース1-1", 0.30)
    horses, used = detail.sorted_horses(views.SORT_EV)
    assert used == views.SORT_EV
    assert [(h.horse_number, h.ev_rank) for h in horses] == [("05", 1), ("02", 2), ("03", 3), ("04", 4), ("01", 5)]
    assert [round(h.expected_value or 0, 3) for h in horses] == [1.2, 1.15, 1.1, 0.93, 0.84]  # v2 勝率 × 単勝オッズ
    assert {h.horse_number: h.probability_rank for h in horses} == {"01": 1, "02": 2, "03": 3, "04": 4, "05": 5}
    assert detail.history_through == "2026-09-13"
    assert detail.odds_fetched_at == (NOW - timedelta(minutes=1)).isoformat(timespec="seconds")

    # 比較用 v1（勝率・順位・差）。v1 の勝率は期待値に使わない
    v1 = dict(zip(("01", "02", "03", "04", "05"), _v1_expected((0.30, 0.25, 0.20, 0.15, 0.10)), strict=True))
    by_number = {h.horse_number: h for h in detail.horses}
    assert {n: round(h.v1_probability or 0, 6) for n, h in by_number.items()} == {n: round(p, 6) for n, p in v1.items()}
    assert [n for n, _ in sorted(v1.items(), key=lambda kv: (-kv[1], kv[0]))] == sorted(by_number, key=lambda n: by_number[n].v1_rank or 0)
    assert by_number["01"].difference == pytest.approx(0.30 - v1["01"])
    assert by_number["05"].expected_value == pytest.approx(0.10 * 12.0)
    assert detail.v1_predicted_at == (NOW - timedelta(minutes=45)).isoformat(timespec="seconds") and detail.v1_messages == []

    summary = _summary(_day(demo_db, production, forward_dir), key(1))
    assert summary.favorite == views.Favorite("01", "デモホース1-1", 0.30) and summary.favorite_reason is None
    assert summary.predicted_at == detail.predicted_at


def test_expected_value_ties_have_a_stable_order(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(2))
    for _ in range(3):  # 何度並べても同じ（期待値→勝率→馬番）
        horses, _used = detail.sorted_horses(views.SORT_EV)
        assert [h.horse_number for h in horses] == ["03", "01", "02", "04", "05"]
        assert [h.ev_rank for h in horses] == [1, 2, 3, 4, 5]
    by_probability, _ = detail.sorted_horses(views.SORT_PROBABILITY)
    assert [h.horse_number for h in by_probability] == ["01", "02", "03", "04", "05"]
    assert detail.favorite is not None and detail.favorite.horse_number == "01"
    by_number, _ = detail.sorted_horses(views.SORT_NUMBER)
    assert [h.horse_number for h in by_number] == ["01", "02", "03", "04", "05"]


@pytest.mark.parametrize(("race_number", "fragment"), [
    (3, "オッズが古い"),
    (4, "過去結果が 2026-08-20 まで（30日前）で古い"),
    (8, "発走時刻（2026-09-19 11:55）を過ぎています"),
    (5, "取消・除外の馬がいます（馬番04 出走取消）"),
])
def test_existing_rules_hide_expected_value_rank(
    demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path, race_number: int, fragment: str,
) -> None:
    detail = _detail(demo_db, production, forward_dir, key(race_number))
    assert any(fragment in g.message for g in detail.gates), [g.message for g in detail.gates]
    assert not detail.show_ev
    assert all(h.expected_value is None and h.ev_rank is None for h in detail.horses)
    _horses, used = detail.sorted_horses(views.SORT_EV)
    assert used == views.SORT_PROBABILITY  # 期待値順は使えないので v2 の勝率順に落とす
    assert detail.show_probability and detail.favorite is not None  # 本命（v2 勝率1位）は出す


def test_scratched_horse_is_marked(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(5))
    scratched = [h for h in detail.horses if h.scratched]
    assert [(h.horse_number, h.status, h.odds_label, h.win_probability) for h in scratched] == [("04", "出走取消", "発売前取消", None)]
    summary = _summary(_day(demo_db, production, forward_dir), key(5))
    assert summary.runners_label == "3頭（取消・除外1）" and summary.scratched == ("04 出走取消",)


def test_odds_fetch_failure_hides_rank(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    with sqlite3.connect(demo_db) as conn:  # テスト用DBにだけ書く
        conn.execute(
            "INSERT INTO jv_fetch_log (api, dataspec, request_key, started_at, finished_at, status) VALUES (?, ?, ?, ?, ?, 'error')",
            ("JVRTOpen", "0B31", key(1), (NOW - timedelta(seconds=30)).isoformat(), (NOW - timedelta(seconds=29)).isoformat()),
        )
    detail = _detail(demo_db, production, forward_dir, key(1))
    assert any("最新のオッズ取得に失敗しています" in g.message for g in detail.gates) and not detail.show_ev


# ---- v2 の本命・期待値順位を出さない場合（v1 へ黙って切り替えない） ------------------------------------------------------------


def _blocked(detail: views.RaceDetail, code: str, fragment: str) -> None:
    assert code in _codes(detail), [g.message for g in detail.gates]
    assert any(fragment in m for m in detail.favorite_reasons), detail.favorite_reasons
    assert detail.favorite is None and not detail.show_favorite and not detail.show_probability and not detail.show_ev
    assert all(h.win_probability is None and h.probability_rank is None and h.ev_rank is None for h in detail.horses)


def test_horse_mismatch_blocks_v2(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(11))
    _blocked(detail, "horses", "出馬表とv2 HGBの予測の馬が一致しません（出馬表だけにいる馬番 04）")
    assert _summary(_day(demo_db, production, forward_dir), key(11)).favorite is None


def test_sha_mismatch_blocks_v2_without_switching_to_v1(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(2, KYOTO))
    _blocked(detail, "model", "v2 HGBの予測に使ったモデルの SHA-256")
    assert [round(h.v1_probability or 0, 6) for h in detail.horses] == [round(p, 6) for p in _v1_expected((0.5, 0.3, 0.2))]
    summary = _summary(_day(demo_db, production, forward_dir), key(2, KYOTO))
    assert summary.favorite is None and "SHA-256" in str(summary.favorite_reason)


def test_probability_sum_blocks_v2(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(3, KYOTO))
    _blocked(detail, "probability_sum", "v2 HGBのレース内の勝率の合計が 0.8000 で、1から外れています")


def test_prediction_only_after_post_time_blocks_v2(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(4, KYOTO))
    _blocked(detail, "prestart", "v2 HGBの予測は発走時刻以降に保存されたものしかありません")
    assert detail.predicted_at is None
    assert detail.v1_messages == []  # v1（比較用）は発走前の予測があるので比較には出す


def test_latest_pre_start_snapshot_is_used_even_if_a_later_one_exists(
    demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path,
) -> None:
    with sqlite3.connect(demo_db) as conn:  # 発走後に保存された行（勝率を入れ替えたもの）を足す
        race_id = conn.execute("SELECT race_id, start_time FROM jv_races WHERE race_key = ?", (key(1),)).fetchone()[0]
        rows = conn.execute("SELECT horse_number, horse_id, win_probability FROM win_predictions WHERE race_id = ? AND model_version = ?",
                            (race_id, V2.version)).fetchall()
        for number, horse_id, p in rows:
            conn.execute("INSERT INTO win_predictions (race_id, horse_number, horse_id, win_probability, model_version, predicted_at,"
                         " model_sha256, feature_set_version, history_through) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '2026-09-13')",
                         (race_id, number, horse_id, 0.4 - p, V2.version, "2026-09-19T13:30:00+09:00", V2.sha256, V2.feature_set_version))
    detail = _detail(demo_db, production, forward_dir, key(1))
    assert detail.predicted_at == (NOW - timedelta(minutes=40)).isoformat(timespec="seconds")
    assert detail.favorite is not None and detail.favorite.horse_number == "01"


def test_other_unregistered_model_is_not_mixed(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    detail = _detail(demo_db, production, forward_dir, key(9))
    assert detail.gates == [] and detail.model_version == V2.version
    assert sorted((h.horse_number, h.win_probability) for h in detail.horses) == [("01", 0.45), ("02", 0.35), ("03", 0.2)]
    assert detail.notes == [views.OTHER_MODELS_NOTE] and not any(demo.DEMO_OTHER_MODEL in n for n in detail.notes)
    assert _summary(_day(demo_db, production, forward_dir), key(9)).predicted_at == (NOW - timedelta(minutes=40)).isoformat(timespec="seconds")


def test_missing_registration_blocks_v2_everywhere_and_does_not_use_v1(
    demo_db: Path, production: tuple[Path, DemoModel], tmp_path: Path,
) -> None:
    missing = tmp_path / "no-forward"
    model = views.display_model(missing)
    assert model.error and "登録されていません" in model.error and model.version is None
    day = _day(demo_db, production, missing)
    races = [r for c in day.courses for r in c.races]
    assert all(r.favorite is None for r in races)
    assert all("登録されていません" in str(r.favorite_reason) for r in races if not r.exclusion and r.numbers_fixed)
    detail = _detail(demo_db, production, missing, key(1))
    _blocked(detail, "display_model", "登録されていません")
    assert detail.horses[0].v1_probability is not None  # v1 は比較用の行にだけ出る


def test_real_registration_is_verified_and_tampering_blocks_v2(tmp_path: Path, demo_db: Path, production: tuple[Path, DemoModel]) -> None:
    """デモ以外の登録は forward_v2.read_registration で計画・登録・model.joblib などの SHA-256 を照合する。"""
    forward = tmp_path / "forward-2026"
    model_dir = forward / V2.version
    model_dir.mkdir(parents=True)
    files = {"model.joblib": b"model", "metadata.json": b"{}", "selection.json": b"{}"}
    for name, data in files.items():
        (model_dir / name).write_bytes(data)
    (forward / "forward_plan.json").write_bytes(b"{\"plan\": 1}")
    registration = {
        "registered_at": "2026-09-17T14:59:38+09:00", "forward_plan_sha256": _sha(forward / "forward_plan.json"),
        "v2": {"model_version": V2.version, "model_dir": V2.version, "model_sha256": hashlib.sha256(b"model").hexdigest(),
               "metadata_sha256": hashlib.sha256(b"{}").hexdigest(), "selection_sha256": hashlib.sha256(b"{}").hexdigest(),
               "feature_set_version": "jv-features-v2", "feature_definition_sha256": "x", "calibration_alpha": 1.0},
        "v1": {"model_version": V1_VERSION, "model_sha256": production[1].sha256},
    }
    data = json.dumps(registration).encode("utf-8")
    (forward / "forward_registration.json").write_bytes(data)
    (forward / "forward_log.jsonl").write_text(json.dumps({"event": "register", "sha256": hashlib.sha256(data).hexdigest()}) + "\n",
                                               encoding="utf-8")
    model = views.display_model(forward)
    assert model.error is None and not model.demo and model.sha256 == hashlib.sha256(b"model").hexdigest()
    (model_dir / "model.joblib").write_bytes(b"tampered")
    tampered = views.display_model(forward)
    assert tampered.error and "登録時から変更されています" in tampered.error


def test_unreadable_v1_config_only_affects_comparison(demo_db: Path, forward_dir: Path, tmp_path: Path) -> None:
    comparison = views.production_model(tmp_path / "missing" / "production_model.json")
    model = views.display_model(forward_dir)
    detail = readonly_db.read_with_retry(demo_db, lambda conn: views.race_detail(conn, race_key=key(1), now=NOW, model=model, comparison=comparison))
    assert detail.gates == [] and detail.favorite is not None and detail.show_ev
    assert detail.v1_messages and all(h.v1_probability is None for h in detail.horses)


# ---- 馬場状態 ----------------------------------------------------------------------------------------------


def test_track_used_by_v2_is_shown_with_source_and_times(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    turf = _detail(demo_db, production, forward_dir, key(1)).track
    assert turf == views.TrackUsed("稍重", views.SOURCE_TIMED, "2026-09-19T11:10:00+09:00", "2026-09-19T11:15:00+09:00",
                                   "2026-09-19T11:15:00+09:00", "2026-09-19T11:20:00+09:00")
    dirt = _detail(demo_db, production, forward_dir, key(7)).track
    assert dirt is not None and (dirt.label, dirt.source, dirt.announced_at, dirt.fetched_at) == ("良", views.SOURCE_INITIAL, None, "2026-09-18T21:00:00+09:00")
    kyoto = _detail(demo_db, production, forward_dir, key(1, KYOTO)).track
    assert kyoto is not None and (kyoto.label, kyoto.source, kyoto.fetched_at) == ("馬場欠損", "馬場欠損", None)
    day = _day(demo_db, production, forward_dir)  # 一覧の馬場は発表された馬場（予測が使った馬場は画面に出さない）
    assert _summary(day, key(1)).track_label == "稍重（発表）" and _summary(day, key(6)).track_label == "稍重（発表）"


def test_track_conditions_timed_initial_and_missing(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    rows = {(t.place_name, t.surface): t for t in _day(demo_db, production, forward_dir).track}
    turf, dirt = rows[("東京", "芝")], rows[("東京", "ダート")]
    assert (turf.label, turf.source, turf.initial_used) == ("稍重", views.SOURCE_TIMED, False)
    assert turf.announced_at == "2026-09-19T11:10:00+09:00" and turf.fetched_at == "2026-09-19T11:15:00+09:00"
    assert (dirt.label, dirt.source, dirt.initial_used, dirt.announced_at) == ("良", views.SOURCE_INITIAL, True, None)
    for surface in ("芝", "ダート"):
        kyoto = rows[("京都", surface)]
        assert (kyoto.label, kyoto.source, kyoto.initial_used) == ("未発表", views.SOURCE_MISSING, False)


def test_track_conditions_before_any_fetch_are_not_fetched(demo_db: Path) -> None:
    early = datetime(2026, 9, 18, 20, 0, tzinfo=JST)  # 前日 21:00 の取得より前
    rows = readonly_db.read_with_retry(demo_db, lambda conn: views.track_conditions(conn, DAY, ["05"], early))
    assert [(t.label, t.source, t.fetched_at) for t in rows] == [("未発表", views.SOURCE_MISSING, None)] * 2


# ---- 読取り専用・ロック・設定を変えないこと ----------------------------------------------------------------------------


def test_connection_is_read_only_and_leaves_files_unchanged(
    demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path,
) -> None:
    before = _sha(demo_db)
    config_before = _sha(production[0])
    registration_before = _sha(forward_dir / "forward_registration.json")
    with readonly_db.connect_readonly(demo_db) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        for statement in ("DELETE FROM win_predictions", "CREATE TABLE x (a)", "INSERT INTO dashboard_demo VALUES ('x', 'y')"):
            with pytest.raises(sqlite3.OperationalError):
                conn.execute(statement)
    _day(demo_db, production, forward_dir)
    for race_key in [key(n) for n in range(1, 13)] + [key(n, KYOTO) for n in range(1, 5)]:
        _detail(demo_db, production, forward_dir, race_key)
    assert _sha(demo_db) == before and _sha(production[0]) == config_before
    assert _sha(forward_dir / "forward_registration.json") == registration_before
    assert sorted(p.name for p in demo_db.parent.iterdir()) == ["dashboard_demo.db"]  # ジャーナル等も作らない


def test_missing_database_is_not_created(tmp_path: Path) -> None:
    path = tmp_path / "nothing.db"
    with pytest.raises(readonly_db.DatabaseNotFound):
        readonly_db.read_with_retry(path, lambda conn: conn.execute("SELECT 1").fetchone())
    assert not path.exists()


def test_lock_is_retried_after_a_short_wait(demo_db: Path) -> None:
    writer = sqlite3.connect(demo_db, isolation_level=None)
    writer.execute("BEGIN EXCLUSIVE")
    waits: list[float] = []

    def release(seconds: float) -> None:
        waits.append(seconds)
        writer.execute("COMMIT")

    try:
        count = readonly_db.read_with_retry(demo_db, lambda conn: conn.execute("SELECT COUNT(*) FROM jv_races").fetchone()[0],
                                            timeout=0.05, sleep=release)
    finally:
        if writer.in_transaction:
            writer.execute("ROLLBACK")
        writer.close()
    assert count == 16 and waits == [readonly_db.RETRY_WAIT_SECONDS]


def test_lock_that_does_not_clear_raises_after_retries(demo_db: Path) -> None:
    writer = sqlite3.connect(demo_db, isolation_level=None)
    writer.execute("BEGIN EXCLUSIVE")
    waits: list[float] = []
    try:
        with pytest.raises(sqlite3.OperationalError) as error:
            readonly_db.read_with_retry(demo_db, lambda conn: conn.execute("SELECT 1 FROM jv_races").fetchone(),
                                        timeout=0.05, sleep=waits.append)
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert readonly_db.is_lock_error(error.value) and len(waits) == readonly_db.RETRY_ATTEMPTS - 1


def test_demo_builder_refuses_production_db_and_non_demo_files(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_demo_db(tmp_path / "data" / "processed" / "keiba.db", now=NOW, model=V2)
    other = tmp_path / "real.db"
    with db.connect(other):
        pass
    before = _sha(other)
    with pytest.raises(SystemExit):
        build_demo_db(other, now=NOW, model=V2)
    assert _sha(other) == before


def test_other_model_only_db_is_waiting_for_v2(tmp_path: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    other = DemoModel("win-hgb-20990101-000000", "0" * 64, "jv-features-v2")
    path = build_demo_db(tmp_path / "other.db", now=NOW, model=other, comparison=production[1],
                         scenarios=(Scenario(1, "別モデルだけ", (0.6, 0.4), (1.5, 2.6)),))
    detail = _detail(path, production, forward_dir, key(1))
    assert detail.waiting == views.WAITING_PREDICTION and "prediction" in _codes(detail) and detail.favorite is None
    assert all(h.win_probability is None for h in detail.horses)


def test_no_forbidden_wording_in_dashboard_sources() -> None:
    for path in (APP.parent).glob("*.py"):
        assert not _forbidden(path.read_text(encoding="utf-8")), path.name
    assert views.EV_NOTICE == "期待値順位は参考表示です。検証済みの購入ルールではありません。"
    assert f'MODEL_BANNER = "{BANNER}"' in APP.read_text(encoding="utf-8")


def test_server_binds_to_localhost_only() -> None:
    from keiba_ai.dashboard import server

    argv = server.streamlit_argv()
    assert argv[argv.index("--server.address") + 1] == "127.0.0.1"
    assert argv[argv.index("--server.port") + 1] == "8501"
    assert "0.0.0.0" not in " ".join(argv)
    assert argv[argv.index("--browser.gatherUsageStats") + 1] == "false"


# ---- HTML 文書（翻訳で React の DOM が書き換えられないように） ----------------------------------------------------------


def test_server_runs_the_entry_with_japanese_document_middleware() -> None:
    pytest.importorskip("streamlit")
    from streamlit.web.server.app_discovery import discover_asgi_app

    from keiba_ai.dashboard import server

    entry = Path(server.streamlit_argv()[2])
    assert entry.name == "asgi_app.py" and entry.parent == APP.parent
    found = discover_asgi_app(entry)  # streamlit run が st.App として起動する（コードは実行しない判定）
    assert found.is_asgi_app and found.import_string == "asgi_app:app"
    source = entry.read_text(encoding="utf-8")
    assert "JapaneseDocumentMiddleware" in source and 'with_name("app.py")' in source


def test_sigterm_after_uvicorn_shutdown_ends_run_normally() -> None:
    """uvicorn が安全停止の後に出し直す SIGTERM を、プロセスの強制終了ではなく通常の終了にする（片付けを動かす）。"""
    from keiba_ai.dashboard import server

    with pytest.raises(SystemExit) as exit_:
        server._exit_after_server_stop(15, None)
    assert exit_.value.code == 0
    assert "signal.signal(signal.SIGTERM, _exit_after_server_stop)" in Path(server.__file__).read_text(encoding="utf-8")


def test_installed_streamlit_index_html_is_localized() -> None:
    pytest.importorskip("streamlit")
    from streamlit import file_util

    from keiba_ai.dashboard.html_document import HEAD_META, localize_document

    original = (Path(file_util.get_static_dir()) / "index.html").read_text(encoding="utf-8")
    localized = localize_document(original)
    assert '<html lang="ja" translate="no">' in localized and 'lang="en"' not in localized
    assert localized.count('<meta name="google" content="notranslate" />') == 1
    assert 'content="telephone=no, date=no, email=no, address=no"' in localized
    assert localized.index(HEAD_META) < localized.index("<script")  # <head> の先頭（読込みの早い段階）に入る
    assert localize_document(localized) == localized  # 何度適用しても同じ
    assert localized.replace(HEAD_META, "").replace('<html lang="ja" translate="no">', '<html lang="en">') == original


def test_localize_document_keeps_other_attributes_and_rejects_unknown_shape() -> None:
    from keiba_ai.dashboard.html_document import DocumentFormatError, localize_document

    out = localize_document("<!DOCTYPE html><HTML class='x' LANG='en' translate=yes><head><title>t</title></head></HTML>")
    assert out.startswith('<!DOCTYPE html><html lang="ja" translate="no" class=\'x\'><head><meta name="google"')
    with pytest.raises(DocumentFormatError):
        localize_document("<div>no document</div>")


@pytest.mark.parametrize(("path", "expected"), [
    ("/", True), ("", True), ("/some/page", True), ("/index.html", True),
    ("/static/js/index.CcFifQPt.js", False), ("/_stcore/health", False), ("/_stcore/stream", False),
    ("/media/abc.png", False), ("/component/x/index.html", False), ("/app/static/a.txt", False), ("/favicon.png", False),
])
def test_is_document_path(path: str, expected: bool) -> None:
    from keiba_ai.dashboard.html_document import is_document_path

    assert is_document_path(path) is expected


def _call_asgi(app, scope: dict) -> tuple[dict, bytes]:
    import asyncio

    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert len(starts) == 1
    return starts[0], b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


def _fake_static_app(seen: list[dict], *, content_type: bytes = b"text/html; charset=utf-8", status: int = 200):
    page = '<!DOCTYPE html>\n<html lang="en">\n  <head>\n    <meta charset="UTF-8" />\n  </head>\n  <body>日本語</body>\n</html>\n'.encode()

    async def app(scope, receive, send) -> None:
        seen.append(scope)
        headers = [(b"content-type", content_type), (b"content-length", str(len(page)).encode()),
                   (b"etag", b'"orig"'), (b"last-modified", b"Thu, 17 Sep 2026 05:06:40 GMT"), (b"cache-control", b"no-cache")]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": page[:20], "more_body": True})  # 分割して送る
        await send({"type": "http.response.body", "body": page[20:], "more_body": False})

    return app, page


def _scope(path: str, method: str = "GET", headers: list[tuple[bytes, bytes]] | None = None) -> dict:
    return {"type": "http", "method": method, "path": path, "headers": headers or []}


def test_middleware_serves_japanese_non_translatable_document_even_to_stale_caches() -> None:
    from keiba_ai.dashboard.html_document import JapaneseDocumentMiddleware

    seen: list[dict] = []
    inner, _ = _fake_static_app(seen)
    request_headers = [(b"if-none-match", b'"orig"'), (b"if-modified-since", b"x"), (b"accept-encoding", b"gzip"), (b"user-agent", b"phone")]
    start, body = _call_asgi(JapaneseDocumentMiddleware(inner), _scope("/", headers=request_headers))
    assert seen[0]["headers"] == [(b"user-agent", b"phone")]  # 古いキャッシュに 304 を返さない・圧縮しない
    text = body.decode()
    assert '<html lang="ja" translate="no">' in text and 'content="notranslate"' in text and "日本語" in text
    headers = dict(start["headers"])
    assert start["status"] == 200 and headers[b"content-length"] == str(len(body)).encode()
    assert b"etag" not in headers and b"last-modified" not in headers and headers[b"cache-control"] == b"no-cache"


@pytest.mark.parametrize(("path", "method", "content_type", "status"), [
    ("/static/js/index.js", "GET", b"text/html", 200),  # 静的ファイル
    ("/", "HEAD", b"text/html", 200),  # GET 以外
    ("/", "GET", b"application/json", 200),  # HTML 以外
    ("/", "GET", b"text/html", 404),  # 200 以外
])
def test_middleware_passes_other_responses_through_unchanged(path: str, method: str, content_type: bytes, status: int) -> None:
    from keiba_ai.dashboard.html_document import JapaneseDocumentMiddleware

    seen: list[dict] = []
    inner, page = _fake_static_app(seen, content_type=content_type, status=status)
    request_headers = [(b"if-none-match", b'"orig"')]
    start, body = _call_asgi(JapaneseDocumentMiddleware(inner), _scope(path, method, request_headers))
    assert body == page and start["status"] == status and dict(start["headers"])[b"etag"] == b'"orig"'
    if not (path == "/" and method == "GET"):
        assert seen[0]["headers"] == request_headers  # 文書の GET 以外は要求もそのまま


def test_middleware_passes_websocket_through() -> None:
    import asyncio

    from keiba_ai.dashboard.html_document import JapaneseDocumentMiddleware

    seen: list[dict] = []

    async def inner(scope, receive, send) -> None:
        seen.append(scope)

    scope = {"type": "websocket", "path": "/_stcore/stream", "headers": [(b"if-none-match", b"x")]}
    asyncio.run(JapaneseDocumentMiddleware(inner)(scope, None, None))
    assert seen == [scope]


# ---- Streamlit AppTest ----------------------------------------------------------------------------------------


@pytest.fixture
def app_env(monkeypatch: pytest.MonkeyPatch, production: tuple[Path, DemoModel], forward_dir: Path, tmp_path: Path):
    pytest.importorskip("streamlit")
    monkeypatch.setenv("KEIBA_DASHBOARD_PRODUCTION_CONFIG", str(production[0]))
    monkeypatch.setenv("KEIBA_DASHBOARD_FORWARD_DIR", str(forward_dir))
    monkeypatch.setenv("KEIBA_DASHBOARD_NOW", NOW.isoformat())
    monkeypatch.setenv("KEIBA_DASHBOARD_PRIMARY_EV", str(tmp_path / "no-primary-ev.json"))  # 既定（EV_projected）
    return monkeypatch


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=60)


def _text(at) -> str:
    """画面の本文（先頭の CSS は除く）。"""
    return "\n".join(m.value for m in at.markdown if not m.value.startswith("<style>"))


def _cards(at, css: str = 'class="kb-horse') -> list[str]:
    return [m.value for m in at.markdown if css in m.value]


def _tp_cards(at) -> list[str]:
    """時点予測の1頭分のカード（評価の一覧や 30/20/10分前の比較のカードは除く）。"""
    return [m.value for m in at.markdown if 'class="kb-tpcard' in m.value and 'class="kb-values"' in m.value]


def test_app_production_like_empty_db_shows_waiting_for_card(app_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "empty.db"
    with db.connect(path):
        pass
    before = _sha(path)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(path))
    at = _app().run()
    assert not at.exception
    text = _text(at)
    assert BANNER in text and "出馬表の提供待ち" in text and "デモ用の架空データ" not in text
    assert "最終更新（成功）" in text and "30秒ごとに自動で読み直します" in text
    assert at.button(key="refresh").label == "今すぐ更新"
    at.button(key="refresh").click().run()
    assert not at.exception and "出馬表の提供待ち" in _text(at)
    assert _sha(path) == before


def test_app_list_shows_races_without_old_model_predictions(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """一覧は v5 の段階と期待値1位だけを出す（旧モデルの本命・予測時刻は出さない）。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40))
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    assert not at.exception
    text = _text(at)
    top = [m.value for m in at.markdown if not m.value.startswith("<style>")]
    assert "競馬AI 勝率ビューア" in top[0] and BANNER in top[1] and 'kb-banner kb-model' in top[1]  # タイトルの直後
    for expected in ("東京", "京都", "1R 13:00", "頭数 5頭", "オッズ 取得 11:59", "馬場 稍重（発表）",
                     "オッズ待ち", "取消・除外: 04 出走取消", "発走時刻を過ぎています", "対象外（障害）",
                     "最終予測", "期待値1位 01", "東京 芝: 稍重</b>（時刻付き発表）", "京都 芝: 未発表</b>（未取得）"):
        assert expected in text, expected
    assert "予測 保存済み" not in text and "本命" not in text and "勝率 <b>30.0%</b>" not in text
    assert not _forbidden(text)


def test_app_detail_shows_card_without_old_model_values(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """詳細の出馬表は馬番・枠・騎手・単勝オッズだけ（旧モデルの勝率・期待値・比較は出さない）。"""
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    text = _text(at)
    assert "東京 1R 13:00 芝1600m" in text and "頭数 5頭" in text and views.EV_NOTICE in text
    assert "単勝オッズ 発表" in text and "取得 11:59" in text
    cards = _cards(at)
    assert [re.search(r'kb-num">(\d+)<', c).group(1) for c in cards] == ["01", "02", "03", "04", "05"]
    assert "デモホース1-1" in cards[0] and "騎手" in cards[0] and "単勝 <b>2.8</b>" in cards[0]
    assert not any("勝率" in c or "期待値" in c or "差" in c for c in cards)
    at.button(key="back").click().run()
    assert not at.exception and "【デモ】正常" in _text(at) and not any("レース一覧へ" in b.label for b in at.button)


def test_app_has_no_old_model_wording_anywhere(app_env: pytest.MonkeyPatch, tmp_path: Path, production: tuple[Path, DemoModel]) -> None:
    """一覧・詳細のどこにも V1／V2 の表記を出さない（DB には旧モデルの予測が入っている状態で確認する）。"""
    path = build_demo_db(tmp_path / "clean" / "dashboard_demo.db", now=NOW, model=V2, comparison=production[1],
                         scenarios=CLEAN_SCENARIOS)
    _insert_timepoints(path, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(path))
    at = _app().run()
    assert not at.exception
    seen = _text(at)
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    seen += "\n" + _text(at)
    at.button(key="back").click().run()
    at.button(key=f"open-{key(3)}").click().run()  # 予測が無いレース
    assert not at.exception
    seen += "\n" + _text(at)
    for word in OLD_MODEL_WORDS:
        assert word not in seen, word
    assert not OLD_MODEL_VERSION.findall(seen), OLD_MODEL_VERSION.findall(seen)
    assert V2.version not in seen and V1_VERSION not in seen


def test_v1_and_v2_code_and_model_assets_are_kept() -> None:
    """画面から消しただけで、V1／V2 のコード・特徴量セット・登録の照合は残っている。"""
    import importlib

    for module in ("keiba_ai.production_features", "keiba_ai.production_features_v2", "keiba_ai.forward_v2",
                   "keiba_ai.production_selection"):
        assert importlib.import_module(module) is not None
    from keiba_ai.feature_sets import FEATURE_SETS

    assert "jv-features-v1" in FEATURE_SETS and "jv-features-v2" in FEATURE_SETS
    assert callable(views.display_model) and callable(views.production_model)  # 旧モデルの読取りも残す


def test_app_keeps_previous_display_when_refresh_fails(app_env: pytest.MonkeyPatch, demo_db: Path, tmp_path: Path) -> None:
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    assert "【デモ】正常" in _text(at)
    success = re.search(r"最終更新（成功）: (\d\d:\d\d:\d\d)", _text(at)).group(1)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(tmp_path / "gone.db"))  # 読めなくなった
    at.button(key="refresh").click().run()
    assert not at.exception
    text = _text(at)
    assert re.search(r"更新に失敗しました（\d\d:\d\d:\d\d）: データベースが見つかりません", text)
    assert "前回の表示を続けています" in text and "【デモ】正常" in text
    assert f"最終更新（成功）: {success}" in text
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))  # 戻れば失敗表示は消える
    at.button(key="refresh").click().run()
    assert "更新に失敗しました" not in _text(at)


def test_app_database_locked_keeps_display(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    writer = sqlite3.connect(demo_db, isolation_level=None)
    writer.execute("BEGIN EXCLUSIVE")
    app_env.setattr(readonly_db, "BUSY_TIMEOUT_SECONDS", 0.05)
    app_env.setattr(readonly_db, "RETRY_WAIT_SECONDS", 0.01)
    try:
        at.button(key="refresh").click().run()
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    text = _text(at)
    assert not at.exception and "データベースが取込み中で使用中でした" in text and "【デモ】正常" in text


def test_app_layout_is_readable_at_phone_width(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """スマホ幅（390px）: 固定幅の要素を置かず折り返す。1頭分の主要項目が1枚のカードにまとまっている。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    css = at.markdown[0].value
    assert "<style>" in css and "flex-wrap: wrap" in css and "overflow-wrap: anywhere" in css
    widths = [int(w) for w in re.findall(r"(?<!max-)width:\s*(\d+)px", css)]
    assert all(w <= 360 for w in widths)
    assert "white-space: nowrap" not in css
    at.button(key=f"open-{key(1)}").click().run()
    for card in _tp_cards(at):  # v5 の1頭分
        for item in ("kb-num", "kb-name", "AI勝率", "市場勝率", "AI・市場比", "10分前オッズ", "予測最終オッズ",
                     "EV（予測最終オッズ基準）", "参考 EV（その時点の実オッズ基準）"):
            assert item in card, item
    for card in _cards(at):  # 出馬表の1頭分
        for item in ("kb-num", "枠", "kb-name", "騎手", "単勝", "取得"):
            assert item in card, item
    assert "table" not in "".join(m.value for m in at.markdown)  # 横に長い表は使わない
    assert not at.dataframe


def test_app_refreshes_only_the_db_fragment_every_30_seconds() -> None:
    source = APP.read_text(encoding="utf-8")
    assert "@st.fragment(run_every=settings.refresh_seconds)" in source
    assert "DEFAULT_REFRESH_SECONDS = 30" in source
    for banned in ("jvlink", "JvLink", "predict_and_save", "save_win_predictions", "db.connect", "INSERT ", "UPDATE ", "DELETE ",
                   "set_production_model", "promote_model", "write_production_config"):
        assert banned not in source, banned
    views_source = (APP.parent / "views.py").read_text(encoding="utf-8")
    for banned in ("promote_model", "write_production_config", "set-production-model", "evaluate_forward"):
        assert banned not in views_source, banned


def test_registration_file_is_not_written_by_dashboard(forward_dir: Path) -> None:
    path = forward_dir / "forward_registration.json"
    os.chmod(path, stat.S_IREAD)
    try:
        model = views.display_model(forward_dir)
    finally:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    assert model.error is None and model.demo and model.version == V2.version


# ---- v7 LightGBM の時点予測（保存済みスナップショットの表示） -------------------------------------------------------


def _insert_timepoints(db_path: Path, race_key: str, *, predicted_at: datetime, slots: tuple[str, ...] = ("30", "20", "10"),
                       v5: bool = False, reverse_current: bool = False, omit: tuple[str, ...] = (),
                       final_slot: str | None = None) -> str:
    """架空の時点予測を入れる（v5=True で市場勝率・予測最終オッズ・EV_current/EV_projected も入れる）。

    reverse_current=True で EV_current の順位を EV_projected の逆にする（主EVの違いを見るため）。
    omit に列名を渡すとその列を保存しない（古い予測のように NULL になる）。
    final_slot は is_final=1 にする時点（既定は slots の最後。v7 で5分前が保存されなかった状況も作れる）。"""
    conn = sqlite3.connect(db_path)
    try:
        race = conn.execute("SELECT race_id, race_date, place_code, race_number, start_time FROM jv_races WHERE race_key = ?",
                            (race_key,)).fetchone()
        runners = conn.execute("SELECT horse_number, horse_id, horse_name FROM jv_runners WHERE race_id = ? ORDER BY horse_number",
                               (race[0],)).fetchall()
        probabilities = [0.4, 0.3, 0.15, 0.1, 0.05][: len(runners)]
        total = sum(probabilities)
        columns = {r[1] for r in conn.execute("PRAGMA table_info(timepoint_predictions)")}
        final = slots[-1] if final_slot is None else final_slot
        with conn:
            for offset, slot in enumerate(slots):
                stamp = (predicted_at + timedelta(minutes=10 * offset)).isoformat()
                for rank, ((number, horse_id, name), weight) in enumerate(zip(runners, probabilities, strict=False), start=1):
                    odds = 2.0 + rank * (1 + offset)
                    p = weight / total
                    row: dict[str, object] = {
                        "race_id": race[0], "race_key": race_key, "race_date": race[1], "place_code": race[2],
                        "race_number": race[3], "post_time": f"{race[1]}T{race[4][:2]}:{race[4][2:]}:00+09:00",
                        "slot": slot, "is_final": int(slot == final), "horse_number": number, "horse_id": horse_id,
                        "horse_name": name, "win_probability": p, "probability_rank": rank, "odds_used": odds,
                        "expected_value": p * odds, "expected_value_rank": rank,
                        "predicted_at": stamp, "odds_acquired_at": stamp, "prediction_method": "base_lgbm",
                        "model_version": "win-lgbm-v5-final-demo", "model_sha256": "0" * 64,
                        "feature_set_version": "jv-features-v5",
                    }
                    if v5:
                        market, final_odds, safe_odds = 0.8 / odds, round(odds * 0.9, 1), round(odds * 0.8, 1)
                        current = 0.5 + 0.2 * rank if reverse_current else p * odds  # 逆順にするときは馬番が後ろほど高い
                        row |= {"market_probability": market, "ai_market_ratio": p / market, "predicted_final_odds": final_odds,
                                "predicted_final_odds_conservative": safe_odds, "ev_current": current,
                                "ev_projected": p * final_odds, "ev_conservative": p * safe_odds,
                                "ev_current_rank": len(runners) + 1 - rank if reverse_current else rank,
                                "ev_projected_rank": rank}
                    if f"odds_{slot}min" in columns:  # odds_5min はまだ無い DB もある
                        row[f"odds_{slot}min"] = odds
                    for column in omit:
                        row.pop(column, None)
                    conn.execute(f"INSERT INTO timepoint_predictions ({', '.join(row)})"
                                 f" VALUES ({', '.join(':' + c for c in row)})", row)
        return str(race[0])
    finally:
        conn.close()


def test_app_detail_shows_saved_timepoint_snapshot(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40))
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    assert not at.exception
    assert "最終予測" in _text(at)  # 一覧の段階表示
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    text = "\n".join(m.value for m in at.markdown)
    assert "最終予測" in text and "win-lgbm-v5-final-demo" in text and "<table" not in text
    cards = _tp_cards(at)
    assert "EV順位 1位" in cards[0] and "AI勝率 <b>40.0%</b>" in cards[0] and "10分前オッズ <b>5.0</b>" in cards[0]
    assert "期待値（保存値） <b>2.00</b>（1位）" in cards[0]  # EV の種類が保存されていない古い予測
    assert f"EV（その時点の実オッズ基準） {ev_view.MISSING}" in cards[0]  # 参考EVは値が無ければ --
    assert all(item in cards[0] for item in ("kb-num", "kb-name", "AI勝率", "10分前オッズ"))


def test_app_detail_shows_v5_values_and_ev_ranks(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """通常の単勝予測画面: AI勝率・市場勝率・AI・市場比・10分前オッズ・予測最終オッズ・EV_current・EV_projected・EV順位。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    cards = _tp_cards(at)
    assert "kb-tptop" in cards[0] and "EV順位 1位" in cards[0]
    for fragment in ("AI勝率 <b>40.0%</b>", "市場勝率 <b>16.0%</b>", "AI・市場比 <b>2.50</b>", "10分前オッズ <b>5.0</b>",
                     "予測最終オッズ <b>4.5</b>", "EV（予測最終オッズ基準） <b>1.80</b>（1位）",
                     "参考 EV（その時点の実オッズ基準） 2.00・EV（保守的な予測最終オッズ基準） 1.60"):
        assert fragment in cards[0], fragment
    text = _text(at)
    assert "EV順位はEV（予測最終オッズ基準）の順です。" in text
    assert "主EV: EV（予測最終オッズ基準）＝EV_projected。EV は「AI勝率 × 予測最終オッズ」です。" in text
    assert "EV_current = AI勝率 × その時点の単勝オッズ・EV_projected = AI勝率 × 予測最終オッズ" in text
    assert "<table" not in "".join(m.value for m in at.markdown) and not at.dataframe


def test_timepoint_before_first_slot_and_excluded_label(demo_db: Path, production: tuple[Path, DemoModel], forward_dir: Path) -> None:
    day = _day(demo_db, production, forward_dir)
    labels = {r.race_key: r.timepoint for c in day.courses for r in c.races}
    assert any(label == views.TIMEPOINT_BEFORE for label in labels.values() if label)


# ---- Primary EV（主に使う期待値の設定に従った並び順・表示） ---------------------------------------------------


def _primary_ev_config(tmp_path: Path, primary: str) -> Path:
    path = tmp_path / "primary_ev.json"
    path.write_text(json.dumps({"primary": primary, "decided_on": "2022-2024", "evaluation": "テスト用"},
                               ensure_ascii=False), encoding="utf-8")
    return path


def test_ev_view_orders_rows_by_the_primary_ev_setting(tmp_path: Path) -> None:
    """並び順は主EVの順位。順位が保存されていない行は、従来の期待値順位→勝率順位に落とす。"""
    import pandas as pd

    from keiba_ai.primary_ev import load_primary_ev

    rows = pd.DataFrame({
        "horse_number": ["01", "02", "03"],
        "ev_projected_rank": [1, 2, 3],
        "ev_current_rank": [3, 1, 2],
        "expected_value_rank": [1, 2, 3],
        "probability_rank": [1, 2, 3],
    })
    projected = load_primary_ev(tmp_path / "missing.json")  # 設定が無ければ既定（EV_projected）
    assert projected.primary == "EV_projected" and projected.rank_column == "ev_projected_rank"
    assert list(ev_view.order_rows(rows, projected)["horse_number"]) == ["01", "02", "03"]
    current = load_primary_ev(_primary_ev_config(tmp_path, "EV_current"))
    assert list(ev_view.order_rows(rows, current)["horse_number"]) == ["02", "03", "01"]
    missing = rows.assign(ev_projected_rank=[None, None, None])  # 古い予測（主EVの順位が無い）
    assert list(ev_view.order_rows(missing, projected)["horse_number"]) == ["01", "02", "03"]
    assert ev_view.order_rows(rows.iloc[:0], projected).empty


def test_ev_view_definition_and_missing_values(tmp_path: Path) -> None:
    from keiba_ai.primary_ev import load_primary_ev

    current = load_primary_ev(_primary_ev_config(tmp_path, "EV_current"))
    assert "AI勝率 × その時点の実オッズ" in ev_view.definition(current) and "EV_current" in ev_view.definition(current)
    assert current.secondary == ("EV_projected", "EV_conservative")
    assert ev_view.MISSING == "--"


def test_app_detail_uses_primary_ev_projected_by_default(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """既定（EV_projected）では、EV_current の順位が逆でも従来どおり EV_projected の順に並ぶ。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True, reverse_current=True)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    cards = _tp_cards(at)
    assert [re.search(r'kb-num">(\d+)<', c).group(1) for c in cards] == ["01", "02", "03", "04", "05"]
    assert "EV順位 1位" in cards[0] and "EV（予測最終オッズ基準） <b>1.80</b>（1位）" in cards[0]
    assert "参考 EV（その時点の実オッズ基準） 0.70" in cards[0]  # 主でないEVは小さく参考表示


def test_app_detail_follows_primary_ev_current_setting(app_env: pytest.MonkeyPatch, demo_db: Path, tmp_path: Path) -> None:
    """設定を EV_current にすると、並び順も見出しもその時点の実オッズ基準になる。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True, reverse_current=True)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    app_env.setenv("KEIBA_DASHBOARD_PRIMARY_EV", str(_primary_ev_config(tmp_path, "EV_current")))
    at = _app().run()
    assert "期待値1位 05" in _text(at)  # 一覧の1位も主EVで決まる
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    cards = _tp_cards(at)
    assert [re.search(r'kb-num">(\d+)<', c).group(1) for c in cards] == ["05", "04", "03", "02", "01"]
    assert "EV順位 1位" in cards[0] and "EV（その時点の実オッズ基準） <b>1.50</b>（1位）" in cards[0]
    assert "参考 EV（予測最終オッズ基準） 0.77・EV（保守的な予測最終オッズ基準） 0.68" in cards[0]
    text = _text(at)
    assert "EV順位はEV（その時点の実オッズ基準）の順です。" in text
    assert "主EV: EV（その時点の実オッズ基準）＝EV_current。EV は「AI勝率 × その時点の実オッズ」です。" in text
    assert "<table" not in "".join(m.value for m in at.markdown) and not _forbidden(text)


def test_app_detail_falls_back_when_primary_rank_is_missing(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """主EVの順位が保存されていない古い予測でも落ちない（従来の期待値順位に落とす）。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True,
                       omit=("ev_projected_rank", "ev_projected"))
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    cards = _tp_cards(at)
    assert [re.search(r'kb-num">(\d+)<', c).group(1) for c in cards] == ["01", "02", "03", "04", "05"]
    assert "EV順位 1位" in cards[0] and "期待値（保存値） <b>2.00</b>（1位）" in cards[0]
    assert "参考 EV（その時点の実オッズ基準） 2.00" in cards[0]


def test_app_detail_heading_uses_saved_final_flag_with_slot(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """最終予測の見出しは保存済みの is_final を使い、時点（slot）をそのまま出す。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), v5=True)
    _insert_timepoints(demo_db, key(2), predicted_at=NOW - timedelta(minutes=40), slots=("30", "20"),
                       final_slot="10")  # 最終の時点はまだ保存されていない
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception and "最終予測：10分前" in _text(at)
    at.button(key="back").click().run()
    at.button(key=f"open-{key(2)}").click().run()
    assert not at.exception and "20分前予測" in _text(at) and "最終予測：" not in _text(at)


# ---- WIN5（保存済みの買い目の表示。計算し直すだけで、DBには書き込まない） ------------------------------------------

WIN5_RACES: tuple[str, ...] = (key(1), key(2), key(3), key(4), key(1, KYOTO))
WIN5_CONFIDENCE = ((84, "1強"), (55, "2頭中心"), (30, "混戦"), (72, "1強"), (45, "2頭中心"))
WIN5_WEIGHTS = (0.50, 0.25, 0.15, 0.07, 0.03)


def _win5_legs(conn: sqlite3.Connection, races: tuple[str, ...] = WIN5_RACES) -> list[dict[str, object]]:
    """架空の WIN5 対象5レース（デモDBのレースを使い、AI勝率は上位から降順に作る）。"""
    legs: list[dict[str, object]] = []
    for leg, race_key in enumerate(races, start=1):
        race = conn.execute("SELECT race_id, place_name, race_number, race_name, start_time FROM jv_races WHERE race_key = ?",
                            (race_key,)).fetchone()
        runners = conn.execute("SELECT horse_number, horse_id, horse_name FROM jv_runners WHERE race_id = ?"
                               " ORDER BY horse_number", (race[0],)).fetchall()
        weights = list(WIN5_WEIGHTS[: len(runners)])
        total = sum(weights)
        horses = [{"horse_number": str(r[0]), "horse_id": str(r[1]), "horse_name": str(r[2]),
                   "win_probability": w / total, "probability_rank": rank}
                  for rank, (r, w) in enumerate(zip(runners, weights, strict=True), start=1)]
        legs.append({"leg": leg, "race_id": str(race[0]), "place_name": str(race[1]), "race_number": str(race[2]),
                     "race_name": str(race[3]), "post_time": str(race[4]), "horses": horses,
                     "confidence": WIN5_CONFIDENCE[leg - 1][0], "confidence_label": WIN5_CONFIDENCE[leg - 1][1]})
    return legs


def _insert_win5(db_path: Path, *, predicted_at: datetime, max_points: int = 12, settled: bool = False,
                 races: tuple[str, ...] = WIN5_RACES) -> int:
    """架空の WIN5 買い目スナップショットを入れる（settled=True で1着と払戻も入れる）。"""
    import numpy as np

    from keiba_ai.win5 import build_plan

    conn = sqlite3.connect(db_path)
    try:
        legs = _win5_legs(conn, races)
        probabilities = [np.array([h["win_probability"] for h in leg["horses"]], dtype=float) for leg in legs]
        numbers = [[str(h["horse_number"]) for h in leg["horses"]] for leg in legs]
        plan = build_plan(probabilities, numbers, max_points)
        with conn:
            cursor = conn.execute(
                "INSERT INTO win5_predictions (win5_id, race_date, predicted_at, model_version, model_sha256,"
                " feature_set_version, max_points, total_points, hit_probability, plan_source, note)"
                " VALUES (?, ?, ?, 'win5-early-demo', ?, 'jv-features-v5-early', ?, ?, ?, 'auto', 'デモ')",
                (DAY.replace("-", ""), DAY, predicted_at.isoformat(), "0" * 64, max_points, plan.total_points,
                 plan.hit_probability))
            prediction_id = int(cursor.lastrowid)
            for leg, leg_plan in zip(legs, plan.legs, strict=True):
                chosen = set(leg_plan.horse_numbers)
                conn.execute(
                    "INSERT INTO win5_prediction_legs (win5_prediction_id, leg, race_id, place_name, race_number, race_name,"
                    " post_time, runners, confidence, confidence_label, top1_probability, coverage, selected_count)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (prediction_id, leg["leg"], leg["race_id"], leg["place_name"], leg["race_number"], leg["race_name"],
                     leg["post_time"], len(leg["horses"]), leg["confidence"], leg["confidence_label"],
                     leg["horses"][0]["win_probability"], leg_plan.coverage, len(leg_plan.horse_numbers)))
                for rank, horse in enumerate(leg["horses"], start=1):
                    odds = round(1.0 / float(horse["win_probability"]) * 0.8, 1)
                    market = 0.8 / odds
                    conn.execute(
                        "INSERT INTO win5_prediction_horses (win5_prediction_id, leg, race_id, horse_number, horse_name,"
                        " win_probability, probability_rank, selected, early_odds, early_popularity, market_probability,"
                        " ai_market_ratio, expected_value) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (prediction_id, leg["leg"], leg["race_id"], horse["horse_number"], horse["horse_name"],
                         horse["win_probability"], horse["probability_rank"],
                         int(str(horse["horse_number"]) in chosen), odds, rank, market,
                         float(horse["win_probability"]) / market, float(horse["win_probability"]) * odds))
            if settled:
                for leg in legs:  # 1着は各レースのAI1位（=買い目に入っている）にする
                    winner = leg["horses"][0]
                    conn.execute(
                        "INSERT INTO jv_runner_results (race_id, horse_id, horse_number, abnormal_code, finish_position,"
                        " data_kubun, record_created_date, fetched_at, source) VALUES (?, ?, ?, '0', 1, '7', ?, ?, 'demo')",
                        (leg["race_id"], winner["horse_id"], winner["horse_number"], DAY.replace("-", ""),
                         predicted_at.isoformat()))
                conn.execute("INSERT INTO jv_win5_payouts (win5_id, combination, payout_yen, hit_votes)"
                             " VALUES (?, '0101010101', 1234560, 7)", (DAY.replace("-", ""),))
        return prediction_id
    finally:
        conn.close()


def _insert_win5_ev_snapshot(db_path: Path, prediction_id: int, *, ai_predicted_at: str, odds_acquired_at: str,
                             decision_confirmed_at: str, races: tuple[str, ...] = WIN5_RACES) -> int:
    """11時前後の自動スナップショット（win5_ev_auto_snapshots）を1件入れる（表示のテスト用）。"""
    conn = sqlite3.connect(db_path)
    try:
        legs = [{"leg": leg, "race_id": race_id, "horse_numbers": ["01", "02"], "coverage": 0.5}
                for leg, race_id in enumerate((r[0] for r in conn.execute(
                    "SELECT race_id FROM win5_prediction_legs WHERE win5_prediction_id = ? ORDER BY leg", (prediction_id,))),
                    start=1)]
        with conn:
            cursor = conn.execute(
                "INSERT INTO win5_ev_auto_snapshots (win5_id, race_date, based_on_prediction_id, ai_predicted_at,"
                " odds_acquired_at, decision_confirmed_at, method, min_coverage, hit_floor_ratio, max_points,"
                " total_points, hit_probability, baseline_hit_probability, legs_json, note)"
                " VALUES (?, ?, ?, ?, ?, ?, 'B_p_times_ev', 0.3, 0.7, 32, 32, 0.05, 0.06, ?, 'テスト')",
                (DAY.replace("-", ""), DAY, prediction_id, ai_predicted_at, odds_acquired_at, decision_confirmed_at,
                 json.dumps(legs, ensure_ascii=False)))
            return int(cursor.lastrowid)
    finally:
        conn.close()


def test_win5_view_reads_saved_snapshot_and_recalculates(demo_db: Path) -> None:
    """保存済みのAI勝率から買い目を作り直せる（モデルは読まない。DBにも書かない）。"""
    from keiba_ai.dashboard import win5_view
    from keiba_ai.win5 import POINT_CHOICES

    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=12)
    before = _sha(demo_db)
    view = readonly_db.read_with_retry(demo_db, lambda conn: win5_view.win5_view(conn, DAY))
    assert view.available and len(view.legs) == 5 and view.message is None
    assert view.saved_max_points == 12 and view.model_version == "win5-early-demo"
    assert [leg.leg for leg in view.legs] == [1, 2, 3, 4, 5]
    assert view.legs[0].confidence == 84 and view.legs[0].confidence_label == "1強"
    assert all(leg.horses and leg.runners == len(leg.horses) for leg in view.legs)
    small, large = win5_view.auto_plan(view, 12), win5_view.auto_plan(view, POINT_CHOICES[-1])
    assert small.total_points <= 12 < large.total_points
    assert large.hit_probability > small.hit_probability
    assert small.total_points == math.prod(len(leg.horse_numbers) for leg in small.legs)
    manual = win5_view.selected_plan(view, [[h.horse_number for h in leg.horses[:2]] for leg in view.legs], 12)
    assert manual.total_points == 2 ** 5 and manual.hit_probability > 0
    rows = win5_view.point_comparison(view)
    assert len(rows) == len(POINT_CHOICES) and rows[0]["gain_vs_previous"] is None
    assert all(r["gain_vs_previous"] >= -1e-12 for r in rows[1:])  # 点数を増やすと下がらない
    assert _sha(demo_db) == before


def test_win5_view_without_snapshot_explains(demo_db: Path) -> None:
    view = readonly_db.read_with_retry(demo_db, lambda conn: win5_view.win5_view(conn, DAY))
    assert not view.available and view.legs == [] and view.message is not None
    assert "保存されていません" in view.message


def _win5_app(app_env: pytest.MonkeyPatch, path: Path):  # noqa: ANN202
    app_env.setenv("KEIBA_DASHBOARD_DB", str(path))
    at = _app().run()
    at.radio(key="tab").set_value("WIN5").run()
    return at


def test_app_navigation_has_win5_tab(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    assert not at.exception
    assert list(at.radio(key="tab").options) == ["単勝予測", "WIN5", "馬連（研究）"] and at.radio(key="tab").value == "単勝予測"   # 既存の2つの並びと初期表示は不変
    at.radio(key="tab").set_value("WIN5").run()
    assert not at.exception and "WIN5" in _text(at)


def test_app_win5_shows_legs_confidence_and_plan(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=12)
    at = _win5_app(app_env, demo_db)
    assert not at.exception
    text = _text(at)
    cards = [c for c in _cards(at, 'class="kb-tpcard') if "Leg" in c]
    assert len(cards) == 5 and all(f"Leg{leg}" in cards[leg - 1] for leg in range(1, 6))
    assert "自信度 84/100（1強）" in cards[0] and "自信度 30/100（混戦）" in cards[2]
    assert "◎" in cards[0] and "AI勝率" in cards[0] and "推奨 " in cards[0]
    assert "早期オッズ" in cards[0] and "単勝EV" in cards[0] and "（参考）" in cards[0]
    assert win5_view.PLAN_NOTE in text and "合計 " in text and "推定WIN5的中確率" in text
    assert "Leg1: " in text and "予想作成時刻" in text
    assert "<table" not in "".join(m.value for m in at.markdown) and not at.dataframe
    assert not _forbidden(text)


def test_app_win5_total_points_match_product_of_leg_counts(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=12)
    at = _win5_app(app_env, demo_db)
    text = _text(at)
    counts = [int(m) for m in re.findall(r"推奨 (\d+)頭", text)]
    total, limit = (int(n) for n in re.search(r"合計 (\d+)点（上限 (\d+)点）", text).groups())
    assert len(counts) == 5 and total == math.prod(counts) and total <= limit == 32
    probability = float(re.search(r"推定WIN5的中確率 <b>([\d.]+)%", text).group(1))
    assert 0 < probability < 100


def test_app_win5_point_limit_changes_plan(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    from keiba_ai.win5 import POINT_CHOICES

    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=12)
    at = _win5_app(app_env, demo_db)
    assert list(at.selectbox(key="win5_points").options) == [f"{n}点" for n in POINT_CHOICES]
    first = re.search(r"合計 (\d+)点（上限 (\d+)点）", _text(at))
    probability = float(re.search(r"推定WIN5的中確率 <b>([\d.]+)%", _text(at)).group(1))
    at.selectbox(key="win5_points").set_value(POINT_CHOICES[-1]).run()
    assert not at.exception
    text = _text(at)
    later = re.search(r"合計 (\d+)点（上限 (\d+)点）", text)
    assert int(later.group(2)) == POINT_CHOICES[-1] and int(later.group(1)) > int(first.group(1))
    assert float(re.search(r"推定WIN5的中確率 <b>([\d.]+)%", text).group(1)) > probability
    counts = [int(m) for m in re.findall(r"推奨 (\d+)頭", text)]
    assert math.prod(counts) == int(later.group(1)) <= POINT_CHOICES[-1]


def test_app_win5_without_snapshot_shows_waiting_message(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    at = _win5_app(app_env, demo_db)
    assert not at.exception
    text = _text(at)
    assert win5_view.WAITING_WIN5 in text and "保存されていません" in text
    assert "合計 " not in text and not at.dataframe


def test_app_win5_shows_result_after_settlement(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=12, settled=True)
    at = _win5_app(app_env, demo_db)
    assert not at.exception
    text = _text(at)
    assert "5レースすべて的中しました（5/5）" in text and "WIN5 の払戻（1口） 1,234,560円" in text
    cards = [c for c in _cards(at, 'class="kb-tpcard') if "Leg" in c]
    assert all("1着" in c and "的中" in c for c in cards)


def test_app_win5_selection_can_be_changed_without_writing(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """馬を足すと合計点数と推定的中確率が即座に変わる（DBは変わらない）。"""
    prediction_id = _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=12)
    before = _sha(demo_db)
    at = _win5_app(app_env, demo_db)
    key_name = f"win5-{prediction_id}-32-1"
    picked = list(at.multiselect(key=key_name).value)  # 実際の馬番（表示用の文字列ではない）
    total = int(re.search(r"合計 (\d+)点", _text(at)).group(1))
    extra = next(f"{n:02d}" for n in range(1, 6) if f"{n:02d}" not in picked)
    at.multiselect(key=key_name).set_value([*picked, extra]).run()
    assert not at.exception
    text = _text(at)
    assert int(re.search(r"合計 (\d+)点", text).group(1)) > total and "買い目 <b>手で変更</b>" in text
    assert _sha(demo_db) == before


# ---- WIN5 の予想を画面から作る（別プロセスで既存のコマンドを動かすだけ） -------------------------------------------


def _insert_win5_races(db_path: Path, races: tuple[str, ...] = WIN5_RACES) -> None:
    """その日の WIN5 対象5レース（jv_win5_races）。予想がまだ無くても発走前かを判定するために読む。"""
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            for leg, race_key in enumerate(races, start=1):
                race = conn.execute("SELECT race_id, place_code, race_number FROM jv_races WHERE race_key = ?",
                                    (race_key,)).fetchone()
                conn.execute("INSERT INTO jv_win5_races (win5_id, leg, race_id, place_code, kai, nichi, race_number)"
                             " VALUES (?, ?, ?, ?, '04', '03', ?)",
                             (DAY.replace("-", ""), leg, race[0], race[1], race[2]))
    finally:
        conn.close()


@pytest.fixture
def no_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[str]]:
    """生成の呼び出しを差し替える（実際の別プロセスは動かさない）。ロックも一時フォルダに置く。"""
    calls: list[list[str]] = []

    def fail(args: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(list(args))
        raise AssertionError("予想の生成を呼んではいけない場面です")

    monkeypatch.setattr(win5_generate, "LOCK_DIR", tmp_path / "win5-lock")
    monkeypatch.setattr(win5_generate, "run_command", fail)
    return calls


def test_win5_generate_command_uses_project_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """コマンドは .venv の python で predict-win5 --save を動かす（画面側では予測しない）。"""
    args = win5_generate.command("2026-09-20", 32)
    assert args[0].endswith(str(Path(".venv") / "Scripts" / "python.exe"))
    assert args[1:] == ["-m", "keiba_ai", "predict-win5", "--date", "20260920", "--points", "32", "--save"]
    monkeypatch.setattr(win5_generate, "LOCK_DIR", tmp_path / "lock")
    seen: list[list[str]] = []

    def ok(command: list[str]) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        assert win5_generate.lock_path("2026-09-20").is_file()  # 動いている間はロックがある
        return subprocess.CompletedProcess(command, 0, "作成しました", "")

    monkeypatch.setattr(win5_generate, "run_command", ok)
    result = win5_generate.generate("2026-09-20", 32)
    assert result.ok and "32点" in result.message and seen == [args]
    assert not win5_generate.lock_path("2026-09-20").exists()  # 終わったらロックを消す


def test_win5_generate_reports_failure_summary_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(win5_generate, "LOCK_DIR", tmp_path / "lock")
    monkeypatch.setattr(win5_generate, "run_command", lambda command: subprocess.CompletedProcess(
        command, 2, "標準出力は画面に出さない", "Traceback...\nkeiba_ai.errors.KeibaAIError: 出馬表がありません"))
    result = win5_generate.generate("2026-09-20", 32)
    assert not result.ok and "終了コード 2" in result.message
    assert "出馬表がありません" in result.message and "標準出力は画面に出さない" not in result.message


def test_win5_generate_refuses_while_another_run_is_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(win5_generate, "LOCK_DIR", tmp_path / "lock")
    lock = win5_generate.lock_path("2026-09-20")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("running", encoding="utf-8")
    monkeypatch.setattr(win5_generate, "run_command", lambda command: pytest.fail("同時に動かしてはいけない"))
    assert win5_generate.locked("2026-09-20")
    result = win5_generate.generate("2026-09-20", 32)
    assert not result.ok and result.message == win5_generate.BUSY_MESSAGE
    old = datetime.now() - win5_generate.LOCK_STALE - timedelta(minutes=1)
    os.utime(lock, (old.timestamp(), old.timestamp()))
    assert not win5_generate.locked("2026-09-20")  # 古いロックは無視する


def test_app_win5_offers_generate_button_when_nothing_is_saved(
    app_env: pytest.MonkeyPatch, demo_db: Path, no_generation: list[list[str]],
) -> None:
    _insert_win5_races(demo_db)
    at = _win5_app(app_env, demo_db)
    assert not at.exception
    text = _text(at)
    assert "WIN5予想を作成" in [b.label for b in at.button] and win5_view.WAITING_WIN5 in text
    assert "PCのコマンド" not in text and "コマンドで行います" not in text
    assert not no_generation  # ボタンを押すまで生成しない


def test_app_win5_saved_plan_is_shown_without_regenerating(
    app_env: pytest.MonkeyPatch, demo_db: Path, no_generation: list[list[str]],
) -> None:
    _insert_win5_races(demo_db)
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _win5_app(app_env, demo_db)
    assert not at.exception
    text = _text(at)
    assert "推奨WIN5買い目" in text and "予想作成時刻" in text and "モデル WIN5 Early（win5-early-demo）" in text
    assert "WIN5予想を再生成" in [b.label for b in at.button] and "WIN5予想を作成" not in [b.label for b in at.button]
    assert not no_generation  # 保存済みがあるときは自動で作り直さない


def test_app_win5_generate_button_runs_command_and_shows_saved_plan(
    app_env: pytest.MonkeyPatch, demo_db: Path, tmp_path: Path,
) -> None:
    """ボタン→別プロセス（差し替え）→保存済みスナップショットの表示まで。"""
    _insert_win5_races(demo_db)
    calls: list[list[str]] = []

    def fake(command: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        _insert_win5(demo_db, predicted_at=NOW - timedelta(minutes=5), max_points=32)  # コマンドが保存したことにする
        return subprocess.CompletedProcess(command, 0, "保存しました", "")

    app_env.setattr(win5_generate, "LOCK_DIR", tmp_path / "win5-lock")
    app_env.setattr(win5_generate, "run_command", fake)
    at = _win5_app(app_env, demo_db)
    assert "WIN5予想を作成" in [b.label for b in at.button]
    at.button(key="win5-generate").click().run()
    assert not at.exception
    assert len(calls) == 1 and calls[0][3:] == ["predict-win5", "--date", DAY.replace("-", ""), "--points", "32", "--save"]
    text = _text(at)
    assert "WIN5 予想を作成しました（上限 32点）。" in text and "推奨WIN5買い目" in text
    assert "合計 32点（上限 32点）" in text and win5_view.WAITING_WIN5 not in text
    assert not win5_generate.lock_path(DAY).exists()


def test_app_win5_does_not_generate_after_a_leg_has_started(
    app_env: pytest.MonkeyPatch, demo_db: Path, no_generation: list[list[str]],
) -> None:
    """発走済みのレースがある日に、後から予想を作らない。"""
    _insert_win5_races(demo_db, (key(1), key(2), key(3), key(8), key(1, KYOTO)))  # 8R は発走済み
    at = _win5_app(app_env, demo_db)
    assert not at.exception
    text = _text(at)
    assert "Leg4 は予測生成前に発走済みです" in text and "発走後に予想は作成しません" in text
    assert "WIN5予想を作成" not in [b.label for b in at.button] and not no_generation


def test_app_win5_default_limit_is_32_points(app_env: pytest.MonkeyPatch, demo_db: Path,
                                             no_generation: list[list[str]]) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=12)  # 保存時の上限は12点
    at = _win5_app(app_env, demo_db)
    assert at.selectbox(key="win5_points").value == 32  # 画面の初期値は32点
    assert "合計 32点（上限 32点）" in _text(at)


def test_app_win5_copy_text_has_every_leg_and_totals(app_env: pytest.MonkeyPatch, demo_db: Path,
                                                     no_generation: list[list[str]]) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _win5_app(app_env, demo_db)
    copied = [c.value for c in at.code]
    assert len(copied) == 1
    lines = copied[0].splitlines()
    assert lines[0] == f"WIN5 {DAY} 32点プラン"
    assert [line.split(":")[0] for line in lines[1:6]] == [f"Leg{n}" for n in range(1, 6)]
    assert all(re.fullmatch(r"Leg\d: \d+(,\d+)*", line) for line in lines[1:6])
    total = math.prod(len(line.split(": ")[1].split(",")) for line in lines[1:6])
    assert lines[6] == f"合計 {total}点" and re.fullmatch(r"推定的中確率 \d+\.\d\d%", lines[7])
    numbers = [n for line in lines[1:6] for n in line.split(": ")[1].split(",")]
    assert all(not n.startswith("0") for n in numbers)  # 馬番は 1,2 の形（先頭の0を付けない）


# ---- WIN5 の「勝率重視／期待値重視」モード切替（期待値重視は表示のたびに計算。DBには書かない） ------------------


def _win5_plan_lines(at) -> list[str]:  # noqa: ANN001
    return [c.value for c in at.code]


def test_app_win5_mode_switch_defaults_to_probability(app_env: pytest.MonkeyPatch, demo_db: Path,
                                                      no_generation: list[list[str]]) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _win5_app(app_env, demo_db)
    assert not at.exception
    assert list(at.radio(key="win5_mode").options) == ["勝率重視", "期待値重視"]
    assert at.radio(key="win5_mode").value == "勝率重視"
    assert "推奨WIN5買い目（32点プラン）" in _text(at)  # 既定は朝の買い目


def test_app_win5_probability_mode_ignores_current_odds(app_env: pytest.MonkeyPatch, demo_db: Path,
                                                        no_generation: list[list[str]]) -> None:
    """勝率重視は現在オッズがあっても朝の保存値だけで決まる（モードを往復しても戻る）。"""
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _win5_app(app_env, demo_db)

    def shown() -> str:  # 最終更新の時刻（秒）は毎回変わるので伏せて比べる
        return re.sub(r"\d\d:\d\d:\d\d", "--:--:--", _text(at))

    before, before_copy = shown(), _win5_plan_lines(at)
    assert win5_ev.load_current_odds  # 現在オッズはデモDBに入っている
    at.radio(key="win5_mode").set_value("期待値重視").run()
    assert not at.exception and "推奨WIN5買い目（期待値重視" in _text(at)
    at.radio(key="win5_mode").set_value("勝率重視").run()
    assert not at.exception
    assert shown() == before and _win5_plan_lines(at) == before_copy  # 朝の買い目に戻る


def test_app_win5_ev_mode_shows_market_values(app_env: pytest.MonkeyPatch, demo_db: Path,
                                              no_generation: list[list[str]]) -> None:
    """期待値重視では、朝のAI勝率に現在の人気・オッズ・市場勝率・AI/市場比・EV を並べる。"""
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _win5_app(app_env, demo_db)
    at.radio(key="win5_mode").set_value("期待値重視").run()
    assert not at.exception
    text = _text(at)
    cards = [c for c in _cards(at, 'class="kb-tpcard') if "Leg" in c]
    assert len(cards) == 5
    for item in ("AI勝率", "番人気", "現在オッズ", "市場勝率", "AI・市場比", "EV（単勝オッズ基準）"):
        assert item in cards[0], item
    assert "AI予測" in text and "現在オッズ" in text and "時点" in text  # 予測時刻とオッズ時刻を分けて出す
    assert "単勝オッズ基準の参考値" in text and "WIN5 そのものの期待値ではありません" in text
    assert "採用馬の平均AI・市場比" in text and "市場より高く評価した馬" in text
    assert "<table" not in "".join(m.value for m in at.markdown) and not at.dataframe
    assert not _forbidden(text)


def test_app_win5_ev_mode_total_points_and_difference(app_env: pytest.MonkeyPatch, demo_db: Path,
                                                      no_generation: list[list[str]]) -> None:
    """合計点数は上限以下で各Legの採用頭数の積。推定的中確率は勝率重視との差つきで出す。"""
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _win5_app(app_env, demo_db)
    at.radio(key="win5_mode").set_value("期待値重視").run()
    text = _text(at)
    counts = [int(m) for m in re.findall(r"推奨 (\d+)頭", text)]
    total, limit = (int(n) for n in re.search(r"合計 (\d+)点（上限 (\d+)点）", text).groups())
    assert len(counts) == 5 and total == math.prod(counts) and total <= limit == 32
    found = re.search(r"推定的中確率 <b>([\d.]+)%</b>（勝率重視 ([\d.]+)%／差 ([+-][\d.]+)pt）", text)
    assert found and float(found.group(1)) > 0
    assert round(float(found.group(1)) - float(found.group(2)), 2) == round(float(found.group(3)), 2)
    copied = _win5_plan_lines(at)[0]
    assert copied.startswith(f"WIN5 {DAY} 32点プラン（期待値重視）") and "勝率重視" in copied
    assert [line.split(":")[0] for line in copied.splitlines()[1:6]] == [f"Leg{n}" for n in range(1, 6)]


def test_win5_view_ev_auto_snapshot_reads_the_three_timestamps_separately(demo_db: Path) -> None:
    """win5_ev_auto_snapshots の AI予測時刻・オッズ取得時刻・確定時刻が別々に読めることの単体確認。"""
    from keiba_ai.dashboard import win5_view

    prediction_id = _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    _insert_win5_ev_snapshot(demo_db, prediction_id, ai_predicted_at="2026-09-13T07:30:00+09:00",
                             odds_acquired_at="2026-09-13T11:03:00+09:00", decision_confirmed_at="2026-09-13T11:03:05+09:00")
    snapshot = readonly_db.read_with_retry(demo_db, lambda conn: win5_view.ev_auto_snapshot(conn, DAY))
    assert snapshot is not None
    assert (snapshot.ai_predicted_at, snapshot.odds_acquired_at, snapshot.decision_confirmed_at) == (
        "2026-09-13T07:30:00+09:00", "2026-09-13T11:03:00+09:00", "2026-09-13T11:03:05+09:00")
    assert len(snapshot.legs) == 5


def test_win5_view_ev_auto_snapshot_is_none_when_not_yet_saved(demo_db: Path) -> None:
    from keiba_ai.dashboard import win5_view

    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    snapshot = readonly_db.read_with_retry(demo_db, lambda conn: win5_view.ev_auto_snapshot(conn, DAY))
    assert snapshot is None


def test_app_win5_ev_mode_shows_snapshot_three_timestamps(app_env: pytest.MonkeyPatch, demo_db: Path,
                                                          no_generation: list[list[str]]) -> None:
    """期待値重視モードで、11時前後に確定したスナップショットのAI予測・オッズ取得・確定の3時刻を別々に表示する。"""
    prediction_id = _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    _insert_win5_ev_snapshot(demo_db, prediction_id, ai_predicted_at="2026-09-13T07:30:00+09:00",
                             odds_acquired_at="2026-09-13T11:03:00+09:00", decision_confirmed_at="2026-09-13T11:03:05+09:00")
    at = _win5_app(app_env, demo_db)
    at.radio(key="win5_mode").set_value("期待値重視").run()
    assert not at.exception
    text = _text(at)
    assert "AI予測時刻" in text and "オッズ取得時刻" in text and "WIN5判断確定時刻" in text
    assert not _forbidden(text)


def test_app_win5_ev_mode_without_snapshot_explains_it_is_missing(app_env: pytest.MonkeyPatch, demo_db: Path,
                                                                  no_generation: list[list[str]]) -> None:
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32)
    at = _win5_app(app_env, demo_db)
    at.radio(key="win5_mode").set_value("期待値重視").run()
    assert not at.exception
    assert "自動スナップショットはまだありません" in _text(at)


def test_app_win5_ev_mode_needs_current_odds(app_env: pytest.MonkeyPatch, demo_db: Path,
                                             no_generation: list[list[str]]) -> None:
    """現在オッズが1レースでも無ければ、期待値重視は計算しないで案内を出す（勝率重視は使える）。"""
    races = (key(1), key(2), key(3), key(7), key(1, KYOTO))  # 7R はオッズ未取得
    _insert_win5(demo_db, predicted_at=NOW - timedelta(hours=3), max_points=32, races=races)
    at = _win5_app(app_env, demo_db)
    at.radio(key="win5_mode").set_value("期待値重視").run()
    assert not at.exception
    text = _text(at)
    assert win5_ev.NO_ODDS_MESSAGE in text and "Leg4" in text and "勝率重視モードはそのまま使えます" in text
    assert "推奨WIN5買い目（期待値重視" not in text and not at.code
    at.radio(key="win5_mode").set_value("勝率重視").run()
    assert not at.exception and "推奨WIN5買い目（32点プラン）" in _text(at)


# ---- v7（5分前が最終予測。無ければ発走に最も近い時点にフォールバック） -------------------------------------------

V7_SLOTS: tuple[str, ...] = ("30", "20", "10", "5")


def test_app_detail_shows_five_minute_final_prediction(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """5分前（is_final=1）があれば「最終予測：5分前」。5分前オッズ・予測最終オッズ・主EV・順位・参考EVを出す。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), slots=V7_SLOTS, v5=True)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    assert not at.exception and "最終予測" in _text(at)  # 一覧の段階表示
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    text = _text(at)
    assert "最終予測：5分前" in text and "最終予測：10分前" not in text
    cards = _tp_cards(at)
    assert len(cards) == 5 and "EV順位 1位" in cards[0]
    for fragment in ("AI勝率 <b>40.0%</b>", "市場勝率", "AI・市場比", "5分前オッズ <b>6.0</b>", "予測最終オッズ <b>5.4</b>",
                     "EV（予測最終オッズ基準） <b>2.16</b>（1位）", "参考 EV（その時点の実オッズ基準）"):
        assert fragment in cards[0], fragment
    comparison = [c for c in _cards(at, 'class="kb-tpcard') if "30分前:" in c]
    assert comparison and "5分前:" in comparison[0]  # 時点の比較にも5分前が入る
    assert "<table" not in "".join(m.value for m in at.markdown) and not at.dataframe
    assert not _forbidden(text)


def test_app_detail_falls_back_to_ten_minutes_when_five_is_missing(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """5分前が保存されていない発走後のレースは、発走に最も近い10分前を最終予測として出す（保存値は変えない）。"""
    race = key(8)  # 発走済み（NOW の5分前に発走）
    _insert_timepoints(demo_db, race, predicted_at=NOW - timedelta(minutes=40), slots=("30", "20", "10"),
                       final_slot="5", v5=True)
    before = _sha(demo_db)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    at.button(key=f"open-{race}").click().run()
    assert not at.exception
    text = _text(at)
    assert "最終予測：10分前" in text and "5分前の予測なし" in text
    assert "10分前オッズ" in _tp_cards(at)[0]
    with sqlite3.connect(demo_db) as conn:  # 保存済みの行は書き換えない
        saved = conn.execute("SELECT slot, is_final FROM timepoint_predictions WHERE race_key = ? GROUP BY slot, is_final",
                             (race,)).fetchall()
    assert sorted(saved) == [("10", 0), ("20", 0), ("30", 0)] and _sha(demo_db) == before


def test_app_detail_with_only_early_slots_does_not_break(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """当日の進行中（30分前だけ保存済み）でも落ちない。"""
    _insert_timepoints(demo_db, key(1), predicted_at=NOW - timedelta(minutes=40), slots=("30",), final_slot="5", v5=True)
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    at = _app().run()
    assert not at.exception and "30分前予測" in _text(at)
    at.button(key=f"open-{key(1)}").click().run()
    assert not at.exception
    text = _text(at)
    assert "30分前予測" in text and "最終予測：" not in text
    assert "30分前オッズ" in _tp_cards(at)[0] and "EV順位 1位" in _tp_cards(at)[0]


def test_timepoint_labels_cover_the_five_minute_slot() -> None:
    """一覧のラベル: 10分前・5分前はどちらも「最終予測」。30/20分前はそのまま。"""
    assert views.TIMEPOINT_SLOTS == ("30", "20", "10", "5")
    assert views.timepoint_label("5", started=False) == "最終予測"
    assert views.timepoint_label("5", started=True) == "最終予測（保存済み）"
    assert views.timepoint_label("10", started=True) == "最終予測（保存済み）"  # 5分前が無い日のフォールバック
    assert views.timepoint_label("20", started=False) == "20分前予測"
    assert views.timepoint_label("20", started=True) == "20分前予測（最終予測なし）"
    assert views.timepoint_label(None, started=False) == views.TIMEPOINT_BEFORE


# ---- 馬連タブ（研究表示のみ。保存済みの umaren_predictions を読むだけ）-------------------------------------------------

from itertools import combinations  # noqa: E402

from keiba_ai.dashboard import umaren_view  # noqa: E402

UMAREN_TAB = "馬連（研究）"


def _insert_umaren(db_path: Path, race_key: str, *, versions: tuple[str, ...] = ("A", "B"), complete: int = 1, slot: str = "5") -> None:
    """架空の馬連予測（1〜4番の6組）を、デモ DB のコピーに入れる。A は EV_current 順、B は EV_projected 順。"""
    from keiba_ai import umaren_forward as uf

    conn = sqlite3.connect(db_path)
    try:
        uf.ensure_schema(conn)
        race = conn.execute("SELECT race_id, race_date, start_time FROM jv_races WHERE race_key = ?", (race_key,)).fetchone()
        post = f"{race[1]}T{race[2][:2]}:{race[2][2:]}:00+09:00"
        pairs = list(combinations(["01", "02", "03", "04"], 2))
        with conn:
            for label in versions:
                version = umaren_view.MODEL_A if label == "A" else umaren_view.MODEL_B
                for rank, (a, b) in enumerate(pairs, start=1):
                    p = 0.30 - 0.04 * rank
                    row = {"race_id": race[0], "race_date": race[1], "post_time": post, "slot": slot, "horse_a": a, "horse_b": b,
                           "pair_probability": p, "market_probability": p * 0.8, "edge": 0.223, "current_umaren_odds": 10.0 * rank,
                           "ev_current": p * 10.0 * rank, "p_std": 0.01, "p_lower": p - 0.01, "ev_lower": 1.0,
                           "uncertainty_method": "x", "ev_rank": rank, "probability_rank": rank, "n_horses": 4, "n_pairs": 6,
                           "complete": complete, "pl_gamma": 0.8, "win_model_version": "w", "win_predicted_at": post,
                           "odds_announced_at": (datetime.fromisoformat(post) - timedelta(minutes=6)).isoformat(),
                           "odds_source": "jvlink:0B42", "prediction_timestamp": (datetime.fromisoformat(post) - timedelta(minutes=4)).isoformat(),
                           "model_version": version, "data_version": "d"}
                    if label == "B":
                        row |= {"predicted_final_odds": 9.5 * rank, "ev_projected": p * 9.5 * rank, "ev_lower_projected": 1.0,
                                "shrink_lambda": 0.65, "odds_model_version": "m3"}
                    cols = list(row)
                    conn.execute(f"INSERT INTO umaren_predictions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", tuple(row.values()))
    finally:
        conn.close()


def _umaren(path: Path, race_date: str | None = None) -> umaren_view.UmarenView:
    day = race_date or DAY
    return readonly_db.read_with_retry(path, lambda conn: umaren_view.umaren_view(conn, day))


def test_umaren_model_constants_match_the_recorder() -> None:
    from keiba_ai import umaren_forward as uf
    from keiba_ai import umaren_forward_b as ufb

    assert umaren_view.MODEL_A == uf.MODEL_VERSION == "umaren-pl-v8adj-g080-v1"
    assert umaren_view.MODEL_B == ufb.MODEL_VERSION_B == "umaren-pl-v8adj-g080-lam065-m3-v1"


def test_umaren_view_is_empty_without_table_or_rows(demo_db: Path) -> None:
    assert _umaren(demo_db).empty                                            # umaren_predictions が無い DB でも例外にしない
    _insert_umaren(demo_db, key(1), versions=())                               # テーブルはあるが0件
    assert _umaren(demo_db).empty and _umaren(demo_db).versions == ()


def test_umaren_view_returns_all_pairs_in_ev_rank_order_and_names_horses(demo_db: Path) -> None:
    """umaren_view() は全組を返す（上位への絞り込みは select_top() が表示側で行う）。"""
    _insert_umaren(demo_db, key(1))
    view = _umaren(demo_db)
    assert view.versions == (umaren_view.MODEL_B, umaren_view.MODEL_A)         # 初期表示は B
    (race,) = view.races
    for version in (umaren_view.MODEL_A, umaren_view.MODEL_B):
        assert [p.ev_rank for p in race.pairs[version]] == [1, 2, 3, 4, 5, 6] and race.pair_counts[version] == 6
    first = race.pairs[umaren_view.MODEL_B][0]
    assert (first.horse_a, first.horse_b) == ("01", "02") and first.name_a.startswith("デモホース") and first.predicted_final_odds == 9.5
    assert race.pairs[umaren_view.MODEL_A][0].predicted_final_odds is None and race.pairs[umaren_view.MODEL_A][0].ev_projected is None
    assert race.post_time == "13:00" and race.frozen_at == "12:56:00" and race.odds_announced_at == "12:54" and race.complete


def test_umaren_view_top3_5_10_via_select_top_matches_ev_rank(demo_db: Path) -> None:
    """3/5/10件の切替は select_top() で行い、EV順の既存挙動（保存済み ev_rank の昇順）を壊さない。"""
    _insert_umaren(demo_db, key(1))
    pairs = _umaren(demo_db).races[0].pairs[umaren_view.MODEL_B]
    assert [p.ev_rank for p in umaren_view.select_top(pairs, umaren_view.RANK_EV, 3)] == [1, 2, 3]
    assert [p.ev_rank for p in umaren_view.select_top(pairs, umaren_view.RANK_EV, 5)] == [1, 2, 3, 4, 5]
    assert [p.ev_rank for p in umaren_view.select_top(pairs, umaren_view.RANK_EV, 10)] == [1, 2, 3, 4, 5, 6]  # 全6組しか無い


def _insert_umaren_divergent(db_path: Path, race_key: str) -> None:
    """EV順位とAI的中確率順位が一致しない架空データ（EV1位が確率最下位になるように仕込む）。"""
    from keiba_ai import umaren_forward as uf

    conn = sqlite3.connect(db_path)
    try:
        uf.ensure_schema(conn)
        race = conn.execute("SELECT race_id, race_date, start_time FROM jv_races WHERE race_key = ?", (race_key,)).fetchone()
        post = f"{race[1]}T{race[2][:2]}:{race[2][2:]}:00+09:00"
        pairs = list(combinations(["01", "02", "03", "04"], 2))
        probabilities = [0.05, 0.10, 0.15, 0.20, 0.22, 0.28]  # ev_rank=1 の組が最も低確率、ev_rank=6 が最も高確率（完全に逆順）
        ev_projected_by_rank = [3.00, 2.50, 2.00, 1.50, 1.00, 0.50]  # ev_rank通りに単調減少（Bの「期待値順」の土台）
        with conn:
            for version in (umaren_view.MODEL_A, umaren_view.MODEL_B):
                for ev_rank, ((a, b), p) in enumerate(zip(pairs, probabilities), start=1):
                    prob_rank = len(pairs) + 1 - ev_rank  # 確率が高いほど小さい順位番号
                    ev_current = p * 8.0 * (7 - ev_rank)   # ev_rank順には単調にならない値（EV_current順とは別であることを示す）
                    row = {"race_id": race[0], "race_date": race[1], "post_time": post, "slot": "5", "horse_a": a, "horse_b": b,
                           "pair_probability": p, "market_probability": p * 0.8, "edge": 0.1, "current_umaren_odds": 8.0,
                           "ev_current": ev_current, "p_std": 0.01, "p_lower": p - 0.01, "ev_lower": 1.0,
                           "uncertainty_method": "x", "ev_rank": ev_rank, "probability_rank": prob_rank, "n_horses": 4, "n_pairs": 6,
                           "complete": 1, "pl_gamma": 0.8, "win_model_version": "w", "win_predicted_at": post,
                           "odds_announced_at": (datetime.fromisoformat(post) - timedelta(minutes=6)).isoformat(),
                           "odds_source": "jvlink:0B42", "prediction_timestamp": (datetime.fromisoformat(post) - timedelta(minutes=4)).isoformat(),
                           "model_version": version, "data_version": "d"}
                    if version == umaren_view.MODEL_B:
                        ev_projected = ev_projected_by_rank[ev_rank - 1]
                        row |= {"predicted_final_odds": ev_projected / p, "ev_projected": ev_projected, "ev_lower_projected": 1.0,
                                "shrink_lambda": 0.65, "odds_model_version": "m3"}
                    cols = list(row)
                    conn.execute(f"INSERT INTO umaren_predictions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", tuple(row.values()))
    finally:
        conn.close()


def test_umaren_rank_mode_label_distinguishes_a_and_b_so_ev_definitions_are_not_confused() -> None:
    """「期待値順」の意味はBが予測EV・Aが現在EVで、混同しないよう文言そのものを分ける。"""
    assert umaren_view.rank_mode_label(umaren_view.RANK_EV, umaren_view.MODEL_B) != \
        umaren_view.rank_mode_label(umaren_view.RANK_EV, umaren_view.MODEL_A)
    assert "予測EV" in umaren_view.rank_mode_label(umaren_view.RANK_EV, umaren_view.MODEL_B)
    assert "現在EV" in umaren_view.rank_mode_label(umaren_view.RANK_EV, umaren_view.MODEL_A)
    assert umaren_view.rank_label(umaren_view.RANK_EV, umaren_view.MODEL_B) == "予測EV順位"
    assert umaren_view.rank_label(umaren_view.RANK_EV, umaren_view.MODEL_A) == "現在EV順位"
    # AI的中確率順は版によらず同じ意味
    assert umaren_view.rank_mode_label(umaren_view.RANK_PROB, umaren_view.MODEL_B) == \
        umaren_view.rank_mode_label(umaren_view.RANK_PROB, umaren_view.MODEL_A)


def test_umaren_b_ev_order_follows_ev_projected_value_not_ev_current(demo_db: Path) -> None:
    """Bの「期待値順」で並べた列は、EV_projected が非増加（＝EV_projected降順）であること。EV_currentの順ではない。"""
    _insert_umaren_divergent(demo_db, key(1))
    pairs = _umaren(demo_db).races[0].pairs[umaren_view.MODEL_B]
    ordered = umaren_view.select_top(pairs, umaren_view.RANK_EV, 10)
    projected = [p.ev_projected for p in ordered]
    assert projected == sorted(projected, reverse=True)                     # EV_projected 降順
    current = [p.ev_current for p in ordered]
    assert current != sorted(current, reverse=True)                        # EV_current の降順ではない（このデータでは一致しない）


def test_umaren_primary_and_secondary_fields_are_visually_separated(demo_db: Path) -> None:
    """主軸（AI的中確率・予測最終オッズ・予測EV）と参考（5分前オッズ・現在EV・市場確率・edge）が別のCSSクラスで分かれている。"""
    _insert_umaren(demo_db, key(1))
    b = _umaren(demo_db).races[0].pairs[umaren_view.MODEL_B][0]
    html = umaren_view.pair_card(b)
    primary = html.split('class="kb-umprimary"')[1].split('class="kb-umsecondary"')[0]
    secondary = html.split('class="kb-umsecondary"')[1]
    for field in ("AI的中確率", "予測最終オッズ", "予測EV"):
        assert field in primary and field not in secondary
    for field in ("5分前オッズ", "現在EV", "市場確率", "edge"):
        assert field in secondary and field not in primary
    assert "kb-umpval" in primary and "kb-umpval" not in secondary          # 主軸だけ強調用クラス


def test_umaren_view_is_empty_and_produces_no_html_for_zero_rows(demo_db: Path) -> None:
    """0件のとき例外にならず、カードのHTMLも一切作られない。"""
    view = _umaren(demo_db)
    assert view.empty and view.races == [] and view.versions == ()


def test_umaren_probability_rank_is_read_as_is_and_can_diverge_from_ev_rank(demo_db: Path) -> None:
    """AI的中確率順は保存済み probability_rank をそのまま使う（再計算しない）。EV順と食い違ってよい。"""
    _insert_umaren_divergent(demo_db, key(1))
    pairs = _umaren(demo_db).races[0].pairs[umaren_view.MODEL_B]
    by_ev = umaren_view.select_top(pairs, umaren_view.RANK_EV, 10)
    by_prob = umaren_view.select_top(pairs, umaren_view.RANK_PROB, 10)
    assert [p.pair_probability for p in by_prob] == sorted((p.pair_probability for p in pairs), reverse=True)  # 確率の降順
    assert [(p.horse_a, p.horse_b) for p in by_ev] != [(p.horse_a, p.horse_b) for p in by_prob]  # 並びが違う
    assert by_ev[0].ev_rank == 1 and by_prob[0].probability_rank == 1
    assert by_ev[0].pair_probability == 0.05 and by_prob[0].pair_probability == 0.28  # EV1位は確率最下位・確率1位はEV最下位


def test_umaren_model_switch_keeps_the_correct_order_within_each_model(demo_db: Path) -> None:
    """A/B切替後も、それぞれのモデル内で正しい順（EV順・確率順とも）に並ぶ。"""
    _insert_umaren_divergent(demo_db, key(1))
    view = _umaren(demo_db)
    for version in (umaren_view.MODEL_A, umaren_view.MODEL_B):
        pairs = view.races[0].pairs[version]
        by_ev = umaren_view.select_top(pairs, umaren_view.RANK_EV, 6)
        by_prob = umaren_view.select_top(pairs, umaren_view.RANK_PROB, 6)
        assert [p.ev_rank for p in by_ev] == [1, 2, 3, 4, 5, 6]
        assert [p.probability_rank for p in by_prob] == [1, 2, 3, 4, 5, 6]


def test_umaren_view_only_lists_races_with_a_five_minute_snapshot(demo_db: Path) -> None:
    _insert_umaren(demo_db, key(1))
    assert [r.race_key for r in _umaren(demo_db).races] == [key(1)]


def test_umaren_view_works_with_the_old_schema_and_never_writes(demo_db: Path) -> None:
    _insert_umaren(demo_db, key(1), versions=("A",))
    conn = sqlite3.connect(demo_db)
    conn.execute("DROP VIEW IF EXISTS umaren_prediction_results")
    for column in ("predicted_final_odds", "ev_projected", "ev_lower_projected", "shrink_lambda", "odds_model_version"):
        conn.execute(f"ALTER TABLE umaren_predictions DROP COLUMN {column}")
    conn.commit()
    conn.close()
    before = _sha(demo_db)
    view = _umaren(demo_db)
    assert view.versions == (umaren_view.MODEL_A,) and view.races[0].pairs[umaren_view.MODEL_A][0].ev_projected is None
    assert _sha(demo_db) == before


def test_umaren_card_shows_all_requested_fields_and_dashes_for_a(demo_db: Path) -> None:
    _insert_umaren(demo_db, key(1))
    race = _umaren(demo_db).races[0]
    b, a = race.pairs[umaren_view.MODEL_B][0], race.pairs[umaren_view.MODEL_A][0]
    html_b, html_a = umaren_view.pair_card(b), umaren_view.pair_card(a)
    # B: 主軸（AI的中確率・予測最終オッズ・予測EV）が上段、参考（5分前オッズ・現在EV・市場確率・edge）が下段
    for expected in ("予測EV順位 1位", ">01<", ">02<", "デモホース", ">B（予測最終オッズ対応）<",
                     '<span class="kb-umplabel">AI的中確率</span><span class="kb-umpval">',
                     '<span class="kb-umplabel">予測最終オッズ</span><span class="kb-umpval">9.5倍</span>',
                     '<span class="kb-umplabel">予測EV</span><span class="kb-umpval">',
                     "5分前 10.0倍 → 予測最終 9.5倍予想",                     # オッズ変化の見える化
                     "5分前オッズ</span> <b>10.0</b>倍", "現在EV</span> <b>", "市場確率</span> <b>", "edge</span> <b>+0.22"):
        assert expected in html_b, expected
    # A: 予測最終オッズ・予測EVは必ず「--」（現在オッズへフォールバックしない）。EV順位モードでは「現在EV順位」と表示
    html_a_current = umaren_view.pair_card(a, umaren_view.RANK_EV)
    assert '<span class="kb-umplabel">予測最終オッズ</span><span class="kb-umpval">--</span>' in html_a_current
    assert '<span class="kb-umplabel">予測EV</span><span class="kb-umpval">--</span>' in html_a_current
    assert "現在EV順位 1位" in html_a_current and ">A（現在オッズのみ）<" in html_a_current
    assert "→ 予測最終" not in html_a_current                                                  # Aはオッズ変化を出さない（predicted_final_odds が無い）
    assert "勝率" not in html_b and "勝率" not in html_a                                       # 「勝率」ではなく「AI的中確率」
    html_prob = umaren_view.pair_card(b, umaren_view.RANK_PROB)
    assert "AI的中確率順位" in html_prob and f"{b.probability_rank}位" in html_prob
    assert "overflow-wrap" in umaren_view.CSS and "flex-wrap: wrap" in umaren_view.CSS                    # 折り返し（横スクロールなし）
    assert not _forbidden(umaren_view.NOTICE + umaren_view.EMPTY_MESSAGE + html_b + html_a_current + html_prob)


def test_umaren_b_predicted_fields_never_fall_back_to_current_when_missing(demo_db: Path) -> None:
    """Bでpredicted_final_odds・EV_projectedが欠損しても、現在オッズ・EV_currentへ絶対にフォールバックしない。"""
    _insert_umaren(demo_db, key(1))
    race = _umaren(demo_db).races[0]
    b = race.pairs[umaren_view.MODEL_B][0]
    missing = umaren_view.UmarenPair(b.horse_a, b.horse_b, b.name_a, b.name_b, b.pair_probability, b.market_probability,
                                     b.edge, b.odds, b.ev_current, None, None, b.ev_rank, b.probability_rank, b.model_version)
    html = umaren_view.pair_card(missing)
    assert '<span class="kb-umplabel">予測最終オッズ</span><span class="kb-umpval">--</span>' in html
    assert '<span class="kb-umplabel">予測EV</span><span class="kb-umpval">--</span>' in html
    assert "→ 予測最終" not in html                                                            # 予測が無ければ変化表示も出さない


def test_app_umaren_tab_shows_not_recorded_yet_when_empty(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    before = _sha(demo_db)
    at = _app().run()
    assert UMAREN_TAB in at.radio(key="tab").options and at.radio(key="tab").options[0] == "単勝予測"     # 既存の並びは変えない
    at.radio(key="tab").set_value(UMAREN_TAB).run()
    assert not at.exception
    text = _text(at)
    assert "馬連予測はまだ記録されていません" in text and "研究中・購入ルール未採用" in text
    assert not _cards(at, 'class="kb-umcard') and not _forbidden(text)
    assert _sha(demo_db) == before                                                     # DB は書き換わらない


def test_app_umaren_tab_shows_b_first_and_switches_to_a(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    _insert_umaren(demo_db, key(1))
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    before = _sha(demo_db)
    at = _app().run()
    at.radio(key="tab").set_value(UMAREN_TAB).run()
    assert not at.exception
    assert at.radio(key="umaren_model").value == umaren_view.MODEL_B                    # 初期表示は B
    text = _text(at)
    assert "研究中・購入ルール未採用" in text and "東京 1R 13:00" in text and "予測を凍結 12:56:00" in text
    cards = _cards(at, 'class="kb-umcard')
    assert (len(cards) == 5 and "予測EV順位 1位" in cards[0]
           and '<span class="kb-umplabel">予測最終オッズ</span><span class="kb-umpval">9.5倍</span>' in cards[0]
           and ">B（予測最終オッズ対応）<" in cards[0])
    at.radio(key="umaren_model").set_value(umaren_view.MODEL_A).run()
    assert not at.exception
    cards = _cards(at, 'class="kb-umcard')
    assert (len(cards) == 5 and ">A（現在オッズのみ）<" in cards[0]
           and '<span class="kb-umplabel">予測最終オッズ</span><span class="kb-umpval">--</span>' in cards[0])
    at.selectbox(key="umaren_top").set_value(3).run()
    assert len(_cards(at, 'class="kb-umcard')) == 3 and not at.exception
    assert _sha(demo_db) == before
    at.radio(key="tab").set_value("単勝予測").run()                                       # 単勝タブは従来どおり（馬連の表示が混ざらない）
    # 馬連の買い目・研究表示が単勝タブへ混ざらないこと（タブ名とシステム状態ピルの「馬連 正常/更新待ち/停止」は別物なので除く）
    win_text = _text(at)
    assert not at.exception and "kb-umcard" not in win_text
    for forbidden in ("研究中・購入ルール未採用", "予測EV順位", "kb-umplabel", "B（予測最終オッズ対応）"):
        assert forbidden not in win_text, forbidden


def test_app_umaren_tab_switches_between_ev_order_and_probability_order(app_env: pytest.MonkeyPatch, demo_db: Path) -> None:
    """期待値順／AI的中確率順の切替（初期表示は期待値順）。DBは書き換わらない。"""
    _insert_umaren_divergent(demo_db, key(1))
    app_env.setenv("KEIBA_DASHBOARD_DB", str(demo_db))
    before = _sha(demo_db)
    at = _app().run()
    at.radio(key="tab").set_value(UMAREN_TAB).run()
    assert at.radio(key="umaren_rank_mode").value == umaren_view.RANK_EV        # 初期表示は期待値順
    cards = _cards(at, 'class="kb-umcard')
    # 初期モデルはB（予測最終オッズ対応）なので、期待値順は「予測EV順位」（EV_projected降順）
    assert "予測EV順位 1位" in cards[0] and '<span class="kb-umplabel">AI的中確率</span><span class="kb-umpval">5.00%</span>' in cards[0]
    at.radio(key="umaren_rank_mode").set_value(umaren_view.RANK_PROB).run()
    assert not at.exception
    cards = _cards(at, 'class="kb-umcard')
    assert ("AI的中確率順位 1位" in cards[0]
           and '<span class="kb-umplabel">AI的中確率</span><span class="kb-umpval">28.00%</span>' in cards[0])  # 確率1位はEVでは最下位だった組
    at.selectbox(key="umaren_top").set_value(10).run()
    assert len(_cards(at, 'class="kb-umcard')) == 6 and not at.exception          # 全6組しか無いので10件指定でも6件
    assert _sha(demo_db) == before


def test_umaren_ui_has_no_fixed_widths_tables_or_nowrap_so_it_fits_a_phone(demo_db: Path) -> None:
    """スマホ幅で横スクロールしない作り: 固定幅・表・折り返し禁止を使わず、折り返し指定（overflow-wrap / flex-wrap）だけで組む。"""
    _insert_umaren(demo_db, key(1))
    race = _umaren(demo_db).races[0]
    markup = umaren_view.CSS + umaren_view.race_heading(race) + "".join(umaren_view.pair_card(p) for p in race.pairs[umaren_view.MODEL_B])
    for bad in ("<table", "nowrap", "<pre", "overflow-x: scroll", "overflow-x:scroll", "min-width: 4", "width: 5", "width: 6", "width: 7", "width: 8", "width: 9"):
        assert bad not in markup, bad
    assert "overflow-wrap: anywhere" in markup and "flex-wrap: wrap" in markup and "max-width: 100%" in markup
