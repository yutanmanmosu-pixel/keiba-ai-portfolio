"""本番モデルの学習・期間分割・確率補正・購入ルール・設定の固定・最終テストのガード・精算（すべて架空データ）。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from production_fakes import synthetic_source

from keiba_ai import cli, production_service
from keiba_ai.errors import KeibaAIError
from keiba_ai.metrics import normalize_within_race
from keiba_ai.production_calibration import fit_power_calibration, power_normalize, temporal_out_of_fold
from keiba_ai.production_eval import (
    EV_THRESHOLD_CANDIDATES,
    ODDS_CAP_CANDIDATES,
    add_probabilities,
    pick_expected_value,
    pick_favorite,
    pick_model_top,
    rule_checks,
    rule_detail,
    select_rule,
    settle,
)
from keiba_ai.production_features import ModelDataset, build_production_features, prepare_model_dataset
from keiba_ai.production_model import (
    Periods,
    SelectionPolicy,
    final_test_log,
    load_bundle,
    load_final_test_report,
    make_pipeline,
    run_final_test,
    train_production,
)

POLICY = SelectionPolicy(min_bets=1)


@pytest.fixture(scope="module")
def synthetic_dataset() -> pd.DataFrame:
    source = synthetic_source(years=range(2017, 2026), dates_per_year=8, races_per_day=3)
    return prepare_model_dataset(source, build_production_features(source), "2018-01-01", "2025-12-31").frame


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory, synthetic_dataset: pd.DataFrame) -> tuple[Path, Path]:
    models_dir = tmp_path_factory.mktemp("models")
    through_2024 = synthetic_dataset[synthetic_dataset["race_date"] <= "2024-12-31"]
    result = train_production(through_2024, models_dir=models_dir, policy=POLICY, data_info={"feature_cache_key": "test"})
    return models_dir, result.model_dir


def _bets(rows: list[tuple[str, str, str, float, int, float | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["race_id", "race_date", "horse_number", "p", "target", "win_payout_yen"]).assign(
        final_win_odds=5.0, final_popularity=1.0, has_payout=True, surface_label="芝"
    )


# ---- 精算・購入 -----------------------------------------------------------------------------------------


def test_settlement_uses_hr_payout_not_official_label() -> None:
    """事後失格で公式には負け（target 0）でも、HR で払い戻された馬番の払戻を的中として数える。"""
    picks = _bets([
        ("R1", "2024-01-06", "03", 0.4, 0, 170.0),  # 1着入線後に失格。払戻は残る
        ("R2", "2024-01-06", "01", 0.3, 0, None),
        ("R3", "2024-01-07", "05", 0.3, 0, None),
        ("R4", "2024-01-08", "02", 0.3, 1, 420.0),
    ])
    s = settle(picks)
    assert (s["bets"], s["hits"], s["stake_yen"], s["payout_yen"]) == (4, 2, 400, 590.0)
    assert s["recovery_rate_pct"] == pytest.approx(147.5)
    assert s["recovery_excluding_top5_pct"] == pytest.approx(0.0)
    assert s["max_drawdown_yen"] == pytest.approx(200.0)  # +70 → -30 → -130（ピーク70から200）
    assert s["top5_payout_share"] == pytest.approx(1.0)
    assert s["refund_yen"] == 0


def test_pick_rules_break_ties_by_probability_then_horse_number() -> None:
    frame = _bets([("R1", "2024-01-06", "02", 0.5, 0, None), ("R1", "2024-01-06", "01", 0.5, 1, 300.0)])
    assert pick_model_top(frame)["horse_number"].tolist() == ["01"]
    frame["final_popularity"] = [1.0, 1.0]
    assert pick_favorite(frame)["horse_number"].tolist() == ["01"]
    frame["final_win_odds"] = [2.2, 2.2]  # 期待値も p も同じ → 馬番の小さい方。1.10 以上なら購入
    assert pick_expected_value(frame, 1.10)["horse_number"].tolist() == ["01"]
    assert pick_expected_value(frame, 1.15).empty
    frame["p"] = [0.55, 0.5]
    frame["final_win_odds"] = [2.0, 2.2]  # 期待値 1.10 で同じ → p の高い 02
    assert pick_expected_value(frame, 1.0)["horse_number"].tolist() == ["02"]


def test_odds_cap_picks_best_expected_value_under_the_cap() -> None:
    frame = _bets([("R1", "2024-01-06", "01", 0.05, 0, None), ("R1", "2024-01-06", "02", 0.30, 1, 400.0)])
    frame["final_win_odds"] = [150.0, 4.0]  # 期待値 7.5（大穴） / 1.2
    assert pick_expected_value(frame, 1.0)["horse_number"].tolist() == ["01"]
    assert pick_expected_value(frame, 1.0, odds_cap=100.0)["horse_number"].tolist() == ["02"]
    assert pick_expected_value(frame, 1.25, odds_cap=100.0).empty  # 上限以下の1位が閾値未満なら買わない


def _rule_frame(payouts: list[float | None], months: list[str]) -> pd.DataFrame:
    rows = [(f"R{i}", f"2024-{m}-01", "01", 0.5, int(bool(p)), p) for i, (p, m) in enumerate(zip(payouts, months))]
    frame = _bets(rows)
    frame["final_win_odds"] = 3.0
    return frame


def test_rule_selection_rejects_dependence_on_few_large_payouts() -> None:
    months = ["01"] * 10 + ["08"] * 10
    steady = rule_detail(_rule_frame([400.0, None] * 10, months), 1.0, None)  # 回収率200%、上位5件を除いても100%
    lucky = rule_detail(_rule_frame([5000.0] + [None] * 19, months), 1.0, None)  # 1件の高額払戻だけで250%
    assert all(rule_checks(steady, min_bets=10).values())
    assert rule_checks(lucky, min_bets=10) == {"購入300件以上": True, "回収率100%以上": True,
                                               "上位5件除外でも100%以上": False, "前半・後半とも100%以上": False}
    decision = select_rule([lucky], min_bets=10)
    assert decision["status"] == "不採用（見送り）" and decision["adopted"] is None
    assert select_rule([lucky, steady], min_bets=10)["adopted"] == {"threshold": 1.0, "odds_cap": None}
    assert select_rule([steady], min_bets=21)["adopted"] is None  # 購入数の下限


# ---- 確率補正 ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.7, 3.0])
def test_power_scaling_keeps_race_sum_one_and_order(alpha: float) -> None:
    rng = np.random.default_rng(1)
    race_ids = pd.Series(np.repeat(["A", "B", "C"], [5, 9, 2]))
    q = rng.uniform(0.001, 0.4, len(race_ids))
    p = power_normalize(race_ids, q, alpha)
    sums = pd.Series(p).groupby(race_ids).sum()
    assert np.allclose(sums, 1.0)
    for race in ("A", "B", "C"):
        idx = np.flatnonzero(race_ids == race)
        assert (np.argsort(-q[idx], kind="stable") == np.argsort(-p[idx], kind="stable")).all()  # 順位は変わらない
    if alpha == 1.0:
        assert np.allclose(p, normalize_within_race(race_ids, q))


def test_power_calibration_recovers_known_alpha() -> None:
    rng = np.random.default_rng(3)
    races, horses, true_alpha = 3000, 10, 1.8
    race_ids = np.repeat(np.arange(races), horses)
    q = rng.uniform(0.01, 0.5, races * horses)
    truth = power_normalize(race_ids, q, true_alpha).reshape(races, horses)
    winners = np.array([rng.choice(horses, p=row) for row in truth])
    target = np.zeros(races * horses, dtype=int)
    target[np.arange(races) * horses + winners] = 1
    fitted = fit_power_calibration(pd.DataFrame({"race_id": race_ids, "q": q, "target": target}))
    assert fitted.alpha == pytest.approx(true_alpha, abs=0.15)
    assert fitted.nll_per_race_calibrated <= fitted.nll_per_race_uncalibrated


def test_temporal_out_of_fold_never_predicts_rows_it_was_fitted_on(synthetic_dataset: pd.DataFrame) -> None:
    train = synthetic_dataset[synthetic_dataset["race_date"] <= "2023-12-31"]
    calls: list[tuple[set[str], set[str]]] = []

    def fit_predict(fit_rows: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
        calls.append((set(fit_rows["race_id"]), set(rows["race_id"])))
        assert fit_rows["race_date"].max() < rows["race_date"].min()
        return np.full(len(rows), 0.1)

    oof, folds = temporal_out_of_fold(train, fit_predict=fit_predict, first_year=2018, last_year=2023)
    assert [f["predict_year"] for f in folds] == [2019, 2020, 2021, 2022, 2023]
    assert all(not (fit & predicted) for fit, predicted in calls)
    assert oof["race_date"].min() >= "2019-01-01" and oof["race_date"].max() <= "2023-12-31"
    assert len(oof) == int((train["race_date"] >= "2019-01-01").sum())  # 2019〜2023年の各行を1回ずつ


# ---- 学習と設定の保存 ------------------------------------------------------------------------------------


def test_pipeline_has_no_class_weight_and_one_step_preprocessing() -> None:
    pipeline = make_pipeline(0.1)
    assert list(pipeline.named_steps) == ["preprocess", "model"]
    assert pipeline.named_steps["model"].class_weight is None
    assert pipeline.named_steps["model"].C == 0.1


def test_training_refuses_final_test_rows(tmp_path: Path, synthetic_dataset: pd.DataFrame) -> None:
    with pytest.raises(KeibaAIError, match="最終テスト期間"):
        train_production(synthetic_dataset, models_dir=tmp_path, policy=POLICY)


def test_training_saves_calibration_rules_and_frozen_settings(trained: tuple[Path, Path]) -> None:
    _, model_dir = trained
    selection = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    assert selection["c_selection"]["selected_c"] in (0.01, 0.1, 1.0, 10.0)
    calibration = selection["calibration"]
    assert calibration["formula"].startswith("p_i = q_i^α")
    assert 0.2 <= calibration["alpha"] <= 5.0
    assert [f["predict_year"] for f in calibration["folds"]] == [2019, 2020, 2021, 2022, 2023]
    assert all(f["fit_max_race_date"] < f["predict_min_race_date"] for f in calibration["folds"])
    rules = selection["rule_selection"]
    assert [(r["threshold"], r["odds_cap"]) for r in rules["table_2024"]] == [
        (t, cap) for cap in ODDS_CAP_CANDIDATES for t in EV_THRESHOLD_CANDIDATES
    ]
    assert rules["status"] in ("採用", "不採用（見送り）") and rules["reason"]
    assert all({"halves", "by_month", "top5_payout_share", "recovery_excluding_top5_pct", "max_drawdown_yen"} <= set(r)
               for r in rules["table_2024"])
    assert metadata["calibration"]["alpha"] == calibration["alpha"]
    assert metadata["ev_rule"] == rules["adopted"] and metadata["ev_rule_status"] == rules["status"]
    assert metadata["data"]["max_race_date_used"] <= "2024-12-31"
    assert metadata["final_test"] == {"status": "未実行"}
    validation = json.loads((model_dir / "validation_report.json").read_text(encoding="utf-8"))
    assert "2024-01-01" <= validation["period"]["from"] and validation["period"]["to"] <= "2024-12-31"
    sums = validation["probability"]["race_probability_sums"]["p"]
    assert sums["min"] == pytest.approx(1.0) and sums["max"] == pytest.approx(1.0)  # 補正後もレース内合計1
    assert [b["band"] for b in validation["odds_bands"]["rows"]][:4] == ["30倍以下", "30〜50倍", "50〜100倍", "100倍超"]


def test_calibrated_predictions_sum_to_one_per_race(trained: tuple[Path, Path], synthetic_dataset: pd.DataFrame) -> None:
    _, model_dir = trained
    bundle = load_bundle(model_dir)
    rows = synthetic_dataset[synthetic_dataset["race_date"] <= "2024-12-31"]
    from keiba_ai.production_model import predict_frame

    result = predict_frame(bundle, rows)
    assert np.allclose(result.groupby("race_id")["p"].sum(), 1.0)
    scored = add_probabilities(rows, result["q"].to_numpy(), bundle.calibration_alpha)
    assert np.allclose(scored["p"], result["p"])


def test_train_command_reads_database_only_through_2024(tmp_path: Path, synthetic_dataset: pd.DataFrame,
                                                         monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    requested: list[str] = []
    through_2024 = synthetic_dataset[synthetic_dataset["race_date"] <= "2024-12-31"].reset_index(drop=True)

    def fake_build(conn: object, cache_dir: Path, *, to_date: str, **kwargs: object) -> production_service.DatasetBuild:
        requested.append(to_date)
        manifest = {"cache_key": "k", "source_fingerprint": {}, "source_query": {"from": "2017-01-01", "to": to_date},
                    "source_max_race_date": "2024-12-28", "races_excluded_by_reason": {}}
        return production_service.DatasetBuild(ModelDataset(frame=through_2024), manifest, from_cache=True)

    monkeypatch.setattr(production_service, "build_or_load_dataset", fake_build)
    db_path = tmp_path / "k.db"
    db_path.write_bytes(b"")
    config = tmp_path / "config" / "production_model.json"
    assert cli.main(["--db", str(db_path), "train-production", "--models-dir", str(tmp_path / "models"),
                     "--production-config", str(config)]) == 0
    assert requested == ["2024-12-31"]
    assert not config.exists()  # 学習しても本番モデルへ自動で登録しない
    out = capsys.readouterr().out
    assert "2025年は読み込んでいません" in out and "[期待値購入ルールの候補" in out and "[決定]" in out


def test_build_dataset_sql_range_stops_at_to_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = synthetic_source(years=range(2017, 2026), dates_per_year=4)
    calls: list[tuple[str, str]] = []

    def fake_load(conn: object, from_date: str, to_date: str, race_ids: object = None) -> pd.DataFrame:
        calls.append((from_date, to_date))
        return source[(source["race_date"] >= from_date) & (source["race_date"] <= to_date)].reset_index(drop=True)

    monkeypatch.setattr(production_service, "load_feature_source", fake_load)
    monkeypatch.setattr(production_service, "source_fingerprint", lambda conn, a, b: {"range": [a, b]})
    build = production_service.build_or_load_dataset(None, tmp_path, to_date="2024-12-31")  # type: ignore[arg-type]
    assert calls == [("2017-01-01", "2024-12-31")]
    assert build.manifest["source_max_race_date"] <= "2024-12-31"
    assert build.dataset.frame["race_date"].max() <= "2024-12-31"


# ---- 最終テスト --------------------------------------------------------------------------------------------


def test_final_test_runs_once_and_verifies_hashes(trained: tuple[Path, Path], synthetic_dataset: pd.DataFrame) -> None:
    models_dir, model_dir = trained
    bundle = load_bundle(model_dir)
    assert load_final_test_report(bundle) is None

    # 2024年までの評価表が学習時と違えば（特徴量・除外条件の変更など）、2025年を評価せずに止まる
    changed = synthetic_dataset.copy()
    changed.loc[changed["race_date"] <= "2024-12-31", "age"] += 1
    with pytest.raises(KeibaAIError, match="学習時と一致しません"):
        run_final_test(bundle, changed, models_dir=models_dir, allow_rerun=False, holdout_note="テスト用")
    assert final_test_log(models_dir) == []

    report = run_final_test(bundle, synthetic_dataset, models_dir=models_dir, allow_rerun=False, holdout_note="テスト用")
    ft = report["final_test"]
    assert ft["is_rerun"] is False and ft["holdout_status"] == "テスト用"
    assert ft["calibration_alpha"] == bundle.calibration_alpha and ft["ev_rule"] == bundle.ev_rule
    assert report["period"]["from"] >= "2025-01-01"
    assert "rule_table" not in report  # 閾値・オッズ上限の候補は最終評価で比べない
    assert "by_month" in report["segments"] and "モデルの順位付けの参考評価" in report["betting_top_pick"]["notice"]
    plan = json.loads((model_dir / "final_test_plan.json").read_text(encoding="utf-8"))
    assert plan["fixed_settings"]["model_sha256"] == bundle.metadata["model_sha256"]
    assert plan["fixed_settings"]["calibration"]["alpha"] == bundle.calibration_alpha
    assert plan["data_query"]["to"] == "2025-12-31" and [f["name"] for f in plan["features"]]
    for name in ("final_test_plan.json", "final_test_report.json", "final_test_report.txt"):
        assert not os.access(model_dir / name, os.W_OK)  # 読み取り専用
    assert "テスト用" in (model_dir / "final_test_report.txt").read_text(encoding="utf-8")
    log = final_test_log(models_dir)
    assert len(log) == 1 and log[0]["plan_sha256"] == ft["plan_sha256"]
    with pytest.raises(KeibaAIError, match="実行済み"):
        run_final_test(bundle, synthetic_dataset, models_dir=models_dir, allow_rerun=False)
    rerun = run_final_test(bundle, synthetic_dataset, models_dir=models_dir, allow_rerun=True, holdout_note="テスト用")
    assert rerun["final_test"]["is_rerun"] is True and "未確認のホールドアウトの結果ではありません" in rerun["final_test"]["status"]
    assert load_final_test_report(bundle)["final_test"]["is_rerun"] is False  # 初回の結果は上書きしない

    # 設定ファイルを書き換えたモデルは読み込めない
    selection = model_dir / "selection.json"
    original = selection.read_bytes()
    selection.write_bytes(original.replace(b'"status"', b'"status_changed"'))
    try:
        with pytest.raises(KeibaAIError, match="変更されています"):
            load_bundle(model_dir)
    finally:
        selection.write_bytes(original)


def test_default_periods_are_fixed() -> None:
    p = Periods()
    assert (p.history_start, p.train_from, p.train_to) == ("2017-01-01", "2018-01-01", "2023-12-31")
    assert (p.valid_from, p.valid_to, p.test_from, p.test_to) == ("2024-01-01", "2024-12-31", "2025-01-01", "2025-12-31")
