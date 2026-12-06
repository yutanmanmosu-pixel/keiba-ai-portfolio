"""v8 本番化の検査: 特徴量セットの作り方・調教の読み込み・1日ぶんをまとめる予測。

大事なのは次の3つ:
- 調教は「対象馬の分だけ・レース日より前だけ」読んでも、全部読んだときと同じ値になる（速さのための工夫で値を変えない）
- 1日ぶんをまとめて計算しても、レースごとの署名が変わったときだけ作り直す（古い・未来の情報を混ぜない）
- まとめ計算が失敗しても、今回のレースの予測は止めない
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from keiba_ai.production_features_training import (
    TRAINING_FEATURE_NAMES,
    build_training_features,
    load_training_for_horses,
)

# ---- 調教: 対象馬だけ読む・対象行だけ計算する（値は変えない） -------------------------------------------------


def _workouts_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    for table in ("jv_training_hanro", "jv_training_wood"):
        short = ", short_course INTEGER" if table == "jv_training_hanro" else ""
        conn.execute(f"CREATE TABLE {table} (horse_id TEXT, training_date TEXT, training_time TEXT, "
                     f"total_4f_seconds REAL, total_3f_seconds REAL, total_1f_seconds REAL{short})")
    rows = []
    for horse in ("H1", "H2", "H3"):
        for offset in range(1, 40):  # 5月1日から順に1日1本（H3 は対象外の馬）
            day = f"2024-05-{offset:02d}" if offset <= 31 else f"2024-06-{offset - 31:02d}"
            rows.append((horse, day, "0700", 56.0 + offset * 0.01, 41.0, 12.5 + (offset % 3) * 0.1, 0))
    conn.executemany("INSERT INTO jv_training_hanro VALUES (?,?,?,?,?,?,?)", rows)
    conn.execute("INSERT INTO jv_training_wood VALUES ('H1','2024-05-09','0630',70.0,52.0,12.0)")
    return conn


def test_training_loader_reads_only_the_target_horses_and_only_dates_before_the_race() -> None:
    conn = _workouts_db()
    out = load_training_for_horses(conn, ["H1", "H2"], before_date="2024-05-10")
    hanro = out["hanro"]
    assert set(hanro["horse_id"]) == {"H1", "H2"}                 # 対象外の馬は読まない
    assert hanro["training_date"].max() == "2024-05-09"           # レース当日（5/10）以降は読まない
    assert (hanro["training_date"] < "2024-05-10").all()
    assert "training_time" in hanro.columns                       # 同じ日の並びを決める調教時刻も読む
    assert set(out["wood"]["horse_id"]) == {"H1"}


def test_training_loader_handles_more_horses_than_the_sqlite_variable_limit() -> None:
    conn = _workouts_db()
    horses = [f"X{i}" for i in range(1200)] + ["H1"]              # 500件ずつ分けて読むので上限を超えない
    out = load_training_for_horses(conn, horses, before_date="2024-06-30")
    assert set(out["hanro"]["horse_id"]) == {"H1"}


def _source(rows: int = 6) -> pd.DataFrame:
    """対象レースの行が2つ（H1・H2）。過去走の行が4つ。"""
    frame = pd.DataFrame({
        "race_id": [f"R{i}" for i in range(rows)],
        "race_date": ["2024-03-01", "2024-03-20", "2024-04-05", "2024-04-20", "2024-05-10", "2024-05-10"][:rows],
        "horse_id": ["H1", "H2", "H1", "H2", "H1", "H2"][:rows],
        "horse_number": ["01"] * rows,
        "result_abnormal_code": ["0"] * (rows - 2) + [None, None],
        "finish_position": [3, 5, 1, 2] + [None, None],
    })
    return frame


def test_computing_only_the_target_rows_gives_the_same_values_as_computing_everything() -> None:
    """対象行だけ計算しても、その行の値は全行を計算したときと同じ（過去走の行は使わないので省ける）。"""
    conn = _workouts_db()
    source = _source()
    workouts_all = load_training_for_horses(conn, ["H1", "H2", "H3"], before_date=None)
    everything = build_training_features(source, workouts_all)
    workouts_target = load_training_for_horses(conn, ["H1", "H2"], before_date="2024-05-10")
    only_target = build_training_features(source, workouts_target, rows=np.array([4, 5]))
    for name in TRAINING_FEATURE_NAMES:
        a, b = everything[name].to_numpy(float)[[4, 5]], only_target[name].to_numpy(float)[[4, 5]]
        assert np.allclose(a, b, equal_nan=True), name
    # 計算していない行は欠損のまま
    assert only_target[list(TRAINING_FEATURE_NAMES)].iloc[:4].isna().all().all()


def test_target_row_features_do_not_use_the_race_day_workout() -> None:
    """レース当日の調教が DB にあっても、その行の値には入らない（読み込みでも計算でも除く）。"""
    conn = _workouts_db()
    conn.execute("INSERT INTO jv_training_hanro VALUES ('H1','2024-05-10','0500',40.0,30.0,9.0,0)")  # 当日・とても速い
    source = _source()
    workouts = load_training_for_horses(conn, ["H1", "H2"], before_date="2024-05-10")
    features = build_training_features(source, workouts, rows=np.array([4, 5]))
    assert features["final_workout_1f"].iloc[4] > 11.0            # 当日の 9.0 秒は入っていない
    assert features["days_since_last_workout"].iloc[4] == 1.0     # 直近は前日（5/9）


# ---- 1日ぶんをまとめる予測 ---------------------------------------------------------------------------------


class _Cache:
    """署名を自由に決められるキャッシュ（本物の署名は DB の出馬表から作るので、ここでは差し替える）。"""

    def __init__(self) -> None:
        from keiba_ai.timepoint_commands import BasePredictionCache

        self.inner = BasePredictionCache()
        self.versions: dict[str, int] = {}

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)

    def signature(self, conn: object, races: pd.DataFrame, stamp: str) -> dict[str, object]:
        return {str(r): ("sig", self.versions.get(str(r), 0)) for r in races["race_id"]}


def _races(ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"race_id": ids, "race_key": [f"K{i}" for i in ids], "race_date": ["2026-09-22"] * len(ids)})


def _predictor(monkeypatch: pytest.MonkeyPatch, all_races: object, cache: _Cache) -> tuple[object, list[list[str]]]:
    from keiba_ai import production_service_v2 as service
    from keiba_ai.timepoint_commands import make_predictor

    computed: list[list[str]] = []

    def fake_predict(conn: object, bundle: object, races: pd.DataFrame, *, save: bool, predicted_at: str) -> SimpleNamespace:
        ids = [str(r) for r in races["race_id"]]
        computed.append(ids)
        table = pd.DataFrame({"race_id": ids, "race_key": [f"K{i}" for i in ids], "horse_number": ["01"] * len(ids),
                              "p": [1.0] * len(ids)})
        return SimpleNamespace(table=table, features=pd.DataFrame({"race_id": ids}), latest_result_date="2026-09-21",
                               track_conditions={}, skipped_races={})

    monkeypatch.setattr(service, "predict_and_save_v2", fake_predict)
    return make_predictor(object(), object(), None, cache, all_races=all_races), computed


def test_one_race_needing_a_calculation_computes_the_whole_day_once(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = _Cache()
    predict, computed = _predictor(monkeypatch, lambda: _races(["A", "B", "C"]), cache)
    predict(_races(["A"]), "2026-09-22T09:30:00+09:00")
    assert len(computed) == 1 and sorted(computed[0]) == ["A", "B", "C"]   # 1回の計算で3レースぶん
    predict(_races(["B"]), "2026-09-22T10:00:00+09:00")
    predict(_races(["C"]), "2026-09-22T10:30:00+09:00")
    assert len(computed) == 1                                            # 以降は署名が同じなので再計算しない


def test_only_the_race_whose_signature_changed_is_recomputed(monkeypatch: pytest.MonkeyPatch) -> None:
    """出馬表や馬場が変わったレースだけ作り直す。変わっていないレースの古い結果は使い続ける（同じ入力だから）。"""
    cache = _Cache()
    predict, computed = _predictor(monkeypatch, lambda: _races(["A", "B", "C"]), cache)
    predict(_races(["A"]), "t1")
    cache.versions["C"] = 1                                              # C の馬場・出馬表が変わった
    predict(_races(["B"]), "t2")                                         # B は変わっていない → 再計算なし
    assert len(computed) == 1
    predict(_races(["C"]), "t3")                                         # C は変わった → C だけ作り直す
    assert computed[-1] == ["C"]


def test_a_stale_race_pulls_in_other_stale_races_in_the_same_calculation(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = _Cache()
    predict, computed = _predictor(monkeypatch, lambda: _races(["A", "B", "C"]), cache)
    predict(_races(["A"]), "t1")
    cache.versions.update({"A": 1, "B": 1})                              # 雨で A と B の馬場が変わった
    predict(_races(["A"]), "t2")
    assert len(computed) == 2 and sorted(computed[1]) == ["A", "B"]      # B もまとめて（C は変わっていないので含めない）


def test_a_failing_batch_lookup_falls_back_to_the_single_race(monkeypatch: pytest.MonkeyPatch) -> None:
    """まとめ計算の準備が失敗しても、今回のレースの予測は止めない。"""
    def broken() -> pd.DataFrame:
        raise RuntimeError("その日のレース一覧を読めない想定")

    cache = _Cache()
    predict, computed = _predictor(monkeypatch, broken, cache)
    result = predict(_races(["A"]), "t1")
    assert computed == [["A"]]
    assert len(result.table) == 1


def test_without_all_races_the_behaviour_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """all_races を渡さない候補（v7）は、これまでどおり今回のレースだけを計算する。"""
    cache = _Cache()
    predict, computed = _predictor(monkeypatch, None, cache)
    predict(_races(["A"]), "t1")
    predict(_races(["B"]), "t2")
    assert computed == [["A"], ["B"]]


# ---- v8 の特徴量に「全期間の統計」が混ざっていないこと（本番との突き合わせで見つかったリークの再発防止） ----------


def _v8_source() -> pd.DataFrame:
    """v8 の特徴量に必要な列（着差・ラップ）まで揃えた合成データ。値はすべて架空。"""
    from test_v6 import add_v6_columns

    from production_fakes import synthetic_source

    source = add_v6_columns(synthetic_source(years=range(2017, 2020), dates_per_year=8)).reset_index(drop=True)
    source["lap_times_raw"] = "".join(f"{120 + i:03d}" for i in range(10))
    source["race_first_3f_seconds"] = 35.5
    source["race_last_3f_seconds"] = 34.5
    return source


def test_v8_features_of_past_rows_do_not_change_when_future_rows_are_added() -> None:
    """未来のレースを材料に足しても、過去の行の v8 特徴量は変わらない。

    以前は出走間隔の縮小推定の寄せ先が「材料全体の平均」（np.nanmean）で、評価対象より未来の間隔が平均に入っていた。
    本番（前日までの材料）とオフライン評価（全期間の材料）で値が食い違い、`interval_minus_mean` など4特徴量が
    不一致になって見つかった。この検査は、同じ種類の全期間統計が v8 に入り込んだら落ちる。
    """
    from keiba_ai.production_features_v8 import FEATURE_NAMES_V8, build_features_v8

    source = _v8_source()
    cutoff = "2018-06-30"
    early = source[source["race_date"] <= cutoff].reset_index(drop=True)
    assert len(early) < len(source) and early["race_date"].max() <= cutoff
    full_features = build_features_v8(source)
    early_features = build_features_v8(early)
    kept = full_features[full_features["race_date"] <= cutoff].reset_index(drop=True)
    assert len(kept) == len(early_features)
    interval_names = ("horse_mean_race_interval", "interval_minus_mean", "interval_zscore", "interval_ratio_to_mean")
    assert set(interval_names) <= set(FEATURE_NAMES_V8)
    for name in FEATURE_NAMES_V8:
        assert np.allclose(kept[name].to_numpy(float), early_features[name].to_numpy(float), equal_nan=True), \
            f"{name}: 未来の行を足しただけで過去の行の値が変わった（全期間の統計が混ざっている）"


def test_v8_interval_prior_uses_only_intervals_seen_before_the_race() -> None:
    """馬の履歴が無い行の寄せ先（全馬の平均間隔）は、その日より前に観測された間隔だけの平均になる。"""
    from keiba_ai.production_features_v8 import build_features_v8

    source = _v8_source()
    features = build_features_v8(source)
    # 最初の開催日の行は、まだ間隔が1つも観測されていないので、寄せ先が作れず欠損になる
    first_day = features[features["race_date"] == features["race_date"].min()]
    assert first_day["horse_mean_race_interval"].isna().all()
