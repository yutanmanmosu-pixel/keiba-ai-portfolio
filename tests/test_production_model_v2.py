"""v2 の比較モデル: HGB の設定と再現性、候補の学習（2023年で選択・OOF で α）、計画の固定、2024年の開発用比較（1回だけ）、
2025年を読まないこと、v1 と v2 の保存物が混ざらないこと（すべて架空データ）。"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from production_fakes import synthetic_source
from production_fakes_v2 import synthetic_source_v2
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from keiba_ai import db, production_model_v2, production_service_v2
from keiba_ai.errors import KeibaAIError
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.production_comparison_v2 import (
    COMPARISON_PAIRS,
    build_plan,
    evaluate_development_2024,
    paired_bootstrap,
    verify_plan,
    write_plan,
)
from keiba_ai.production_features import build_production_features, prepare_model_dataset
from keiba_ai.production_features_v2 import FIXED_CATEGORIES, build_features_v2
from keiba_ai.production_model import SelectionPolicy, load_bundle, train_production
from keiba_ai.production_model_v2 import (
    CANDIDATES,
    HGB_FIXED_PARAMS,
    HGB_PARAM_GRID,
    ComparisonPeriods,
    fit_candidate,
    get_candidate,
    hgb_grid,
    load_bundle_v2,
    make_hgb,
    make_logreg,
    model_input,
    predict_frame_v2,
    select_hgb,
)

V2 = get_feature_set("jv-features-v2")


@pytest.fixture(scope="module")
def dataset_v2() -> pd.DataFrame:
    source = synthetic_source_v2(years=range(2017, 2025), dates_per_year=8, races_per_day=3)
    return prepare_model_dataset(source, build_features_v2(source), "2018-01-01", "2024-12-31").frame


@pytest.fixture(scope="module")
def small_hgb() -> Iterator[None]:
    """テストでは HGB の反復上限と候補数だけを小さくする（実データの比較では計画どおりの値を使う）。"""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(HGB_FIXED_PARAMS, "max_iter", 25)
        mp.setitem(HGB_PARAM_GRID, "max_leaf_nodes", (7,))
        mp.setitem(HGB_PARAM_GRID, "min_samples_leaf", (20, 50))
        mp.setitem(HGB_PARAM_GRID, "l2_regularization", (1.0,))
        yield


# ---- HGB の設定 ------------------------------------------------------------------------------------------


def test_hgb_candidates_are_fixed_before_results() -> None:
    assert HGB_PARAM_GRID == {"max_leaf_nodes": (15, 31), "min_samples_leaf": (200, 1000), "l2_regularization": (1.0, 10.0)}
    assert HGB_FIXED_PARAMS["learning_rate"] == 0.05 and HGB_FIXED_PARAMS["max_iter"] == 1500
    assert HGB_FIXED_PARAMS["early_stopping"] is False and HGB_FIXED_PARAMS["class_weight"] is None
    grid = hgb_grid()
    assert len(grid) == 8 and grid[0] == {"max_leaf_nodes": 15, "min_samples_leaf": 1000, "l2_regularization": 10.0}
    assert [c.name for c in CANDIDATES] == ["logreg-v1", "logreg-v2", "hgb-v2", "logreg-v2notrack", "hgb-v2notrack"]


def test_hgb_pipeline_uses_explicit_categories_without_one_hot() -> None:
    pipeline = make_hgb(V2, hgb_grid()[0], 1500)
    model = pipeline.named_steps["model"]
    assert model.early_stopping is False and model.random_state == HGB_FIXED_PARAMS["random_state"]
    assert model.class_weight is None and model.learning_rate == 0.05 and model.max_iter == 1500
    assert list(model.categorical_features) == list(V2.categorical)
    transformers = pipeline.named_steps["preprocess"].transformers
    encoder = transformers[0][1]
    assert isinstance(encoder, OrdinalEncoder) and transformers[0][2] == list(V2.categorical)
    assert [list(c) for c in encoder.categories] == [list(FIXED_CATEGORIES[n]) for n in V2.categorical]
    assert transformers[1][1] == "passthrough"  # 数値は欠損を NaN のまま渡す（補完しない）
    assert not any(isinstance(t[1], OneHotEncoder) for t in transformers)
    assert all(len(FIXED_CATEGORIES[n]) <= 255 for n in V2.categorical)
    for raw_id in ("horse_id", "jockey_code", "trainer_code", "jockey", "trainer"):
        assert raw_id not in V2.feature_names  # 高カテゴリ数の生IDは入力しない


def test_hgb_is_reproducible_and_handles_missing_values(dataset_v2: pd.DataFrame) -> None:
    train = dataset_v2[dataset_v2["race_date"] <= "2022-12-31"]
    rows = dataset_v2[dataset_v2["race_date"].str.startswith("2023")].reset_index(drop=True)
    params = {"max_leaf_nodes": 7, "min_samples_leaf": 20, "l2_regularization": 1.0}
    first = make_hgb(V2, params, 30).fit(model_input(train, V2), train["target"])
    second = make_hgb(V2, params, 30).fit(model_input(train, V2), train["target"])
    assert np.array_equal(first.predict_proba(model_input(rows, V2)), second.predict_proba(model_input(rows, V2)))

    odd = rows.head(5).copy()
    odd["prev_finish_ratio"] = np.nan
    odd["track_condition"] = "欠損"  # 学習に無いカテゴリ
    odd["race_class"] = "見たことのないクラス"  # 一覧に無い値 → 欠損扱い
    proba = first.predict_proba(model_input(odd, V2))[:, 1]
    assert np.isfinite(proba).all() and ((proba > 0) & (proba < 1)).all()


def test_logreg_v2_mirrors_v1_and_v1_uses_the_v1_pipeline() -> None:
    from keiba_ai.production_model import make_pipeline

    v1 = get_feature_set("jv-features-v1")
    assert repr(make_logreg(v1, 0.1)) == repr(make_pipeline(0.1))
    pipeline = make_logreg(V2, 1.0)
    assert pipeline.named_steps["model"].class_weight is None and pipeline.named_steps["model"].C == 1.0
    assert pipeline.named_steps["preprocess"].transformers[1][2] == list(V2.categorical)


def test_select_hgb_picks_iterations_from_staged_2023_losses(dataset_v2: pd.DataFrame, small_hgb: None) -> None:
    fit_rows = dataset_v2[dataset_v2["race_date"] <= "2022-12-31"].reset_index(drop=True)
    select_rows = dataset_v2[dataset_v2["race_date"].str.startswith("2023")].reset_index(drop=True)
    result = select_hgb(V2, fit_rows, select_rows)
    assert len(result["candidates"]) == 2
    for row in result["candidates"]:
        assert row["trained_iterations"] == 25 and 1 <= row["best_iterations"] <= 25
        assert row["best_select_log_loss_p"] <= row["select_log_loss_p_at_max_iter"] + 1e-12
    selected = result["selected_params"]
    assert set(selected) == {"max_leaf_nodes", "min_samples_leaf", "l2_regularization", "max_iter"}
    assert 1 <= selected["max_iter"] <= 25


# ---- 候補の学習・計画・2024年の比較 ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def comparison(tmp_path_factory: pytest.TempPathFactory, dataset_v2: pd.DataFrame, small_hgb: None) -> dict[str, object]:
    models_dir = tmp_path_factory.mktemp("models_v2")
    run_dir = models_dir / "run1"
    plan = build_plan(run_id="run1", dataset=dataset_v2, data_info={"cache_key": "test"}, periods=ComparisonPeriods())
    plan_path, plan_sha = write_plan(run_dir, models_dir, plan)
    through_2023 = dataset_v2[dataset_v2["race_date"] <= "2023-12-31"].reset_index(drop=True)
    results = {c.name: fit_candidate(through_2023, c, run_dir=run_dir, run_id="run1", plan_sha256=plan_sha)
               for c in CANDIDATES}
    return {"models_dir": models_dir, "run_dir": run_dir, "plan_path": plan_path, "plan_sha": plan_sha, "results": results}


def test_candidate_training_refuses_2024_rows(tmp_path: Path, dataset_v2: pd.DataFrame) -> None:
    with pytest.raises(KeibaAIError, match="2024年は比較で1回だけ"):
        fit_candidate(dataset_v2, get_candidate("logreg-v2"), run_dir=tmp_path, run_id="x", plan_sha256="x")


def test_plan_is_read_only_and_records_settings_before_results(comparison: dict[str, object]) -> None:
    plan_path = comparison["plan_path"]
    assert isinstance(plan_path, Path)
    assert not os.access(plan_path, os.W_OK)
    plan, sha = verify_plan(comparison["run_dir"], comparison["models_dir"])  # type: ignore[arg-type]
    assert sha == comparison["plan_sha"]
    assert plan["data_query"]["to"] == "2024-12-31" and "2025年" in plan["status"]
    assert [c["name"] for c in plan["candidates"]] == [c.name for c in CANDIDATES]
    assert plan["feature_sets"]["jv-features-v2"]["definition_sha256"] == V2.definition_sha256()
    assert plan["bootstrap"]["replicates"] == 2000 and plan["bootstrap"]["seed"] == 20240101
    assert {"left": "hgb-v2", "right": "hgb-v2notrack"} in plan["comparison_pairs"]
    assert "発走10分前" in plan["track_condition_provenance"]["training_and_development_source"]
    assert "WE" in plan["track_condition_provenance"]["prediction_source"]
    assert "未使用ホールドアウトではない" in plan["status"]


def test_candidates_are_saved_with_family_feature_set_and_calibration(comparison: dict[str, object]) -> None:
    results = comparison["results"]
    assert isinstance(results, dict)
    patterns = {"logreg-v1": r"win-logreg-v1-\d{8}-\d{6}", "logreg-v2": r"win-logreg-v2-\d{8}-\d{6}",
                "hgb-v2": r"win-hgb-v2-\d{8}-\d{6}", "logreg-v2notrack": r"win-logreg-v2notrack-\d{8}-\d{6}",
                "hgb-v2notrack": r"win-hgb-v2notrack-\d{8}-\d{6}"}
    for name, result in results.items():
        m = result.metadata
        assert re.fullmatch(patterns[name], result.version)
        assert m["model_family"] == get_candidate(name).family and m["feature_set_version"] == get_candidate(name).feature_set_version
        assert m["data"]["max_race_date_used"] <= "2023-12-31"
        assert 0.2 <= m["calibration"]["alpha"] <= 5.0
        selection = json.loads((result.model_dir / "selection.json").read_text(encoding="utf-8"))
        assert [f["predict_year"] for f in selection["calibration"]["folds"]] == [2019, 2020, 2021, 2022, 2023]
        assert all(f["fit_max_race_date"] < f["predict_min_race_date"] for f in selection["calibration"]["folds"])
        bundle = load_bundle_v2(result.model_dir)
        assert bundle.feature_set.version == m["feature_set_version"]
    assert results["hgb-v2"].metadata["hgb_fixed_params"]["early_stopping"] is False
    assert "発走10分前" in results["hgb-v2"].metadata["track_condition_provenance"]["training_and_development_source"]


def test_development_comparison_runs_once_and_reports_required_items(
    comparison: dict[str, object], dataset_v2: pd.DataFrame
) -> None:
    run_dir, models_dir = comparison["run_dir"], comparison["models_dir"]
    assert isinstance(run_dir, Path) and isinstance(models_dir, Path)
    with pytest.raises(KeibaAIError, match="2025年"):
        evaluate_development_2024(pd.concat([dataset_v2, dataset_v2.tail(3).assign(race_date="2025-01-05")]),
                                  run_dir=run_dir, models_dir=models_dir)
    changed = dataset_v2.copy()
    changed.loc[changed["race_date"].str.startswith("2024"), "age"] += 1
    with pytest.raises(KeibaAIError, match="計画時と一致しません"):
        evaluate_development_2024(changed, run_dir=run_dir, models_dir=models_dir)

    report = evaluate_development_2024(dataset_v2, run_dir=run_dir, models_dir=models_dir)
    assert report["period"]["from"] >= "2024-01-01" and report["data_max_race_date"] <= "2024-12-31"
    for name, m in report["models"].items():
        sums = m["probability"]["race_probability_sums"]["p"]
        assert sums["min"] == pytest.approx(1.0) and sums["max"] == pytest.approx(1.0), name  # 補正後もレース内合計1
        assert [s["segment"] for s in m["track_condition_segments"]] == ["良", "稍重", "重", "不良", "欠損"]
        assert [s["segment"] for s in m["good_vs_heavy"]] == ["良", "道悪（稍重・重・不良）", "欠損"]
        assert [r["band"] for r in m["odds_bands_post_race"]][:4] == ["30倍以下", "30〜50倍", "50〜100倍", "100倍超"]
        for key in ("normalized_uncalibrated_p", "normalized_p", "raw_q"):
            assert {"log_loss", "brier_score", "roc_auc"} <= set(m["probability"][key])
    pairs = report["bootstrap"]["pairs"]
    assert [(p["left"], p["right"]) for p in pairs] == list(COMPARISON_PAIRS)
    assert all(p["log_loss_p"]["ci95_low"] <= p["log_loss_p"]["difference"] <= p["log_loss_p"]["ci95_high"] for p in pairs)
    assert "本番モデルには昇格しない" in report["decision"]["promotion"]
    for suffix in (".json", ".txt"):
        assert not os.access(run_dir / f"comparison_report_2024{suffix}", os.W_OK)
    with pytest.raises(KeibaAIError, match="実行済み"):
        evaluate_development_2024(dataset_v2, run_dir=run_dir, models_dir=models_dir)


def test_calibrated_v2_predictions_sum_to_one(comparison: dict[str, object], dataset_v2: pd.DataFrame) -> None:
    results = comparison["results"]
    assert isinstance(results, dict)
    rows = dataset_v2[dataset_v2["race_date"].str.startswith("2023")]
    for name in ("hgb-v2", "logreg-v2"):
        result = predict_frame_v2(load_bundle_v2(results[name].model_dir), rows)
        assert np.allclose(result.groupby("race_id")["p"].sum(), 1.0)


def test_paired_bootstrap_is_seeded_and_zero_for_identical_models() -> None:
    frame = pd.DataFrame({"race_id": np.repeat(["a", "b", "c", "d"], 3), "target": [1, 0, 0] * 4})
    p = np.tile([0.5, 0.3, 0.2], 4)
    same = paired_bootstrap(frame, p, p, replicates=200, seed=1)
    assert same["log_loss_p"]["difference"] == 0 and same["log_loss_p"]["ci95_high"] == 0
    better = np.tile([0.7, 0.2, 0.1], 4)
    first = paired_bootstrap(frame, better, p, replicates=200, seed=1)
    assert first == paired_bootstrap(frame, better, p, replicates=200, seed=1)
    assert first["log_loss_p"]["ci95_high"] < 0


def test_plan_tampering_is_detected(tmp_path: Path, dataset_v2: pd.DataFrame) -> None:
    models_dir = tmp_path / "v2"
    plan = build_plan(run_id="r", dataset=dataset_v2, data_info={}, periods=ComparisonPeriods())
    path, _ = write_plan(models_dir / "r", models_dir, plan)
    with pytest.raises(KeibaAIError, match="既にあります"):
        write_plan(models_dir / "r", models_dir, plan)
    os.chmod(path, 0o666)
    path.write_bytes(path.read_bytes().replace(b'"run_id": "r"', b'"run_id": "R"'))
    with pytest.raises(KeibaAIError, match="SHA-256"):
        verify_plan(models_dir / "r", models_dir)


# ---- 2025年を読まない ---------------------------------------------------------------------------------------


def test_plan_and_ranges_refuse_2025(dataset_v2: pd.DataFrame) -> None:
    with pytest.raises(KeibaAIError, match="2025年"):
        build_plan(run_id="x", dataset=pd.concat([dataset_v2, dataset_v2.tail(2).assign(race_date="2025-03-01")]),
                   data_info={}, periods=ComparisonPeriods())
    with pytest.raises(KeibaAIError, match="2025年は読み込みません"):
        production_service_v2.require_development_range("2025-12-31")
    with pytest.raises(KeibaAIError, match="2025年は読み込みません"):
        production_service_v2.load_development_source(None, to_date="2025-01-01")  # type: ignore[arg-type]
    assert production_model_v2.DEV_DATA_TO == "2024-12-31" and ComparisonPeriods().dev_eval_to == "2024-12-31"


def _insert_race(conn: sqlite3.Connection, race_id: str, race_date: str) -> None:
    common = ("7", race_date.replace("-", ""), "2026-09-17T00:00:00+09:00", "test")
    conn.execute("INSERT INTO jv_races (race_id, race_key, race_date, place_code, track_code, surface, distance_m,"
                 " registered_count, condition_code_youngest, grade_code, race_type_code, data_kubun, record_created_date,"
                 " fetched_at, source) VALUES (?, ?, ?, '05', '11', '芝', 1600, 2, '005', '', '13', ?, ?, ?, ?)",
                 (race_id, race_id[:10] + race_id[14:], race_date, *common))
    conn.execute("INSERT INTO jv_race_results (race_id, weather_code, turf_condition_code, dirt_condition_code, data_kubun,"
                 " record_created_date, fetched_at, source) VALUES (?, '1', '2', '0', ?, ?, ?, ?)", (race_id, *common))
    for number, horse in (("01", "2020100001"), ("02", "2020100002")):
        conn.execute("INSERT INTO jv_runners (race_id, horse_id, horse_number, jockey_code, trainer_code, data_kubun,"
                     " record_created_date, fetched_at, source) VALUES (?, ?, ?, '01001', '02001', ?, ?, ?, ?)",
                     (race_id, horse, number, *common))


def test_development_source_sql_stops_at_2024_even_if_database_has_2025(tmp_path: Path) -> None:
    path = tmp_path / "k.db"
    with db.connect(path) as conn:
        with conn:
            _insert_race(conn, "2024122805050801", "2024-12-28")
            _insert_race(conn, "2025010505010101", "2025-01-05")
    with production_service_v2.connect_read_only(path) as conn:
        source = production_service_v2.load_development_source(conn)
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE should_fail (x)")  # 読み取り専用
    assert source["race_date"].max() == "2024-12-28" and set(source["turf_condition_code"]) == {"2"}
    assert "weather_code" not in source.columns


def test_build_dataset_v2_reads_sql_only_through_2024_and_uses_its_own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = synthetic_source_v2(years=range(2017, 2026), dates_per_year=4)
    calls: list[tuple[str, str]] = []

    def fake_load(conn: object, from_date: str, to_date: str, race_ids: object = None) -> pd.DataFrame:
        calls.append((from_date, to_date))
        return source[(source["race_date"] >= from_date) & (source["race_date"] <= to_date)].reset_index(drop=True)

    monkeypatch.setattr(production_service_v2, "load_feature_source_v2", fake_load)
    monkeypatch.setattr(production_service_v2, "source_fingerprint_v2", lambda conn, a, b: {"range": [a, b]})
    build = production_service_v2.build_or_load_dataset_v2(None, tmp_path, to_date="2024-12-31")  # type: ignore[arg-type]
    assert calls == [("2017-01-01", "2024-12-31")]
    assert build.manifest["source_max_race_date"] <= "2024-12-31" and build.dataset.frame["race_date"].max() <= "2024-12-31"
    assert build.manifest["feature_set_version"] == "jv-features-v2"
    assert str(build.manifest["file"]).startswith("jv-features-v2_dataset_")
    assert "発走10分前" in build.manifest["track_condition_provenance"]["training_and_development_source"]
    with pytest.raises(KeibaAIError, match="2025年は読み込みません"):
        production_service_v2.build_or_load_dataset_v2(None, tmp_path, to_date="2025-12-31")  # type: ignore[arg-type]
    assert production_service_v2.default_cache_dir_v2("data/processed/keiba.db") == Path("data/processed/features_v2")


# ---- v1 と v2 が混ざらない ---------------------------------------------------------------------------------


def test_v1_and_v2_model_loaders_reject_each_other(tmp_path: Path, comparison: dict[str, object]) -> None:
    results = comparison["results"]
    assert isinstance(results, dict)
    with pytest.raises(KeibaAIError, match="特徴量一覧"):
        load_bundle(results["hgb-v2"].model_dir)  # v1 の読込は v2 の HGB を受け付けない
    source = synthetic_source(years=range(2017, 2025), dates_per_year=6)
    frame = prepare_model_dataset(source, build_production_features(source), "2018-01-01", "2024-12-31").frame
    v1 = train_production(frame, models_dir=tmp_path / "production", policy=SelectionPolicy(min_bets=10**9))
    with pytest.raises(KeibaAIError, match="v2 のモデルではありません"):
        load_bundle_v2(v1.model_dir)

    tampered = tmp_path / "tampered"
    tampered.mkdir()
    source_dir = results["logreg-v2notrack"].model_dir
    for item in source_dir.iterdir():
        (tampered / item.name).write_bytes(item.read_bytes())
    metadata = json.loads((tampered / "metadata.json").read_text(encoding="utf-8"))
    metadata["feature_set_version"] = "jv-features-v2"  # 除外版を v2 と偽る
    (tampered / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(KeibaAIError, match="特徴量一覧"):
        load_bundle_v2(tampered)
