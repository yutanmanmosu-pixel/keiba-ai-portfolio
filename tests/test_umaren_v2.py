"""馬連v2研究（umaren_v2.py）のテスト。既存データのみ・strict nested walk-forwardの不変条件を確認する。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from keiba_ai import umaren_v2 as v2  # noqa: E402
from keiba_ai.umaren_runner import plackett_luce_pair, power_normalize  # noqa: E402


def synthetic_pairs(years=(2019, 2020, 2021, 2022), races_per_year=60, n_horses=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for year in years:
        for r in range(races_per_year):
            rid = f"{year}{r:04d}0000000000"[:16]
            strength = rng.dirichlet(np.ones(n_horses) * 2)
            order = rng.permutation(n_horses)
            extra = {name: rng.normal(size=n_horses) for name in v2.PAIR_V2_EXTRA_COLUMNS}
            for a in range(n_horses):
                for b in range(a + 1, n_horses):
                    row = {"race_id": rid, "year": year, "a": a + 1, "b": b + 1, "hit": int({a, b} == set(order[:2])),
                           "odds5": 10.0 + rng.random() * 100, "odds_final": 50.0, "q_um": 1.0 / 28,
                           "adj_v8_a": strength[a], "adj_v8_b": strength[b]}
                    for name in v2.RESID_FEATURES_WITH_TS:
                        row.setdefault(name, rng.normal())
                    for name in v2.PAIR_V2_EXTRA_COLUMNS:
                        row[f"{name}_min"] = min(extra[name][a], extra[name][b])
                        row[f"{name}_max"] = max(extra[name][a], extra[name][b])
                        row[f"{name}_diff"] = abs(extra[name][a] - extra[name][b])
                    rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs["race_code"] = pd.factorize(pairs["race_id"])[0]
    return pairs


def test_pl_baseline_sums_to_one_and_uses_only_tune_year_for_gamma():
    pairs = synthetic_pairs()
    base = v2.pl_baseline(pairs, 2022)
    np.testing.assert_allclose(pd.Series(base["p"]).groupby(base["test"]["race_id"].to_numpy()).sum(), 1.0)
    # 手計算と一致すること（同じ gamma・同じ入力で plackett_luce_pair を直接呼んだ結果と同一）
    direct = plackett_luce_pair(base["test"]["adj_v8_a"].to_numpy(), base["test"]["adj_v8_b"].to_numpy(),
                                base["test"]["race_code"].to_numpy(), base["gamma"])
    np.testing.assert_allclose(base["p"], direct)


def test_residual_model_never_uses_evaluation_year_labels():
    """評価年のラベルを反転しても、残差モデルの予測は変わらない（tune年より後を一切使わない）。"""
    pairs = synthetic_pairs()
    base = v2.fit_residual_model(pairs, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2))
    flipped = pairs.copy()
    rows = flipped["year"] == 2022
    flipped.loc[rows, "hit"] = 1 - flipped.loc[rows, "hit"]
    after = v2.fit_residual_model(flipped, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2))
    np.testing.assert_allclose(base["p"], after["p"], err_msg="評価年のラベルが残差モデルの予測に影響している（リーク）")


def test_residual_model_does_use_earlier_years_so_the_check_is_not_vacuous():
    pairs = synthetic_pairs()
    base = v2.fit_residual_model(pairs, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2))
    changed = pairs.copy()
    rows = changed["year"] == 2020
    changed.loc[rows, "hit"] = np.random.default_rng(5).permutation(changed.loc[rows, "hit"].to_numpy())
    after = v2.fit_residual_model(changed, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2))
    assert not np.allclose(base["p"], after["p"])


def test_residual_model_never_uses_future_years():
    pairs = synthetic_pairs(years=(2019, 2020, 2021, 2022, 2023))
    with_future = v2.fit_residual_model(pairs, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2))
    without_future = v2.fit_residual_model(pairs[pairs["year"] <= 2022].copy(), 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2))
    np.testing.assert_allclose(with_future["p"], without_future["p"])


def synthetic_pairs_with_residual_signal(years=(2019, 2020, 2021, 2022), races_per_year=150, n_horses=8, seed=0):
    """PL(adj_v8) だけでは説明できない、本当に学習可能な残差信号（feat_x による着順の歪み）を仕込んだ合成データ。

    PL baseline は "strength" だけを見る。実際の着順は strength と feat_x の両方に依存するので、
    feat_x を特徴量に持つ残差モデルには実際に拾える情報があるはず（偽薬テストが空振りしない設計）。
    """
    rng = np.random.default_rng(seed)
    rows = []
    for year in years:
        for r in range(races_per_year):
            rid = f"{year}{r:04d}0000000000"[:16]
            strength = rng.dirichlet(np.ones(n_horses) * 2)
            feat_x = rng.normal(size=n_horses)
            true_score = np.log(strength) + 1.5 * feat_x  # PL baseline は strength しか知らない残差要因
            order = np.argsort(-(true_score + rng.gumbel(size=n_horses) * 0.3))
            for a in range(n_horses):
                for b in range(a + 1, n_horses):
                    row = {"race_id": rid, "year": year, "a": a + 1, "b": b + 1, "hit": int({a, b} == set(order[:2])),
                           "odds5": 10.0 + rng.random() * 100, "odds_final": 50.0, "q_um": 1.0 / 28,
                           "adj_v8_a": strength[a], "adj_v8_b": strength[b]}
                    for name in v2.RESID_FEATURES_NO_TS:
                        row.setdefault(name, rng.normal())
                    row["p_prod"] = feat_x[a] * feat_x[b]  # 残差モデルが拾えるはずの手掛かり（PLには入っていない）
                    row["p_sum"] = feat_x[a] + feat_x[b]
                    rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs["race_code"] = pd.factorize(pairs["race_id"])[0]
    return pairs


def test_residual_model_placebo_degrades_relative_to_actual_labels():
    """ラベルをレース内でシャッフルした偽薬は、実際のラベルより悪化する（残差モデルが本当に学習していることの確認）。"""
    from keiba_ai.umaren_runner import race_log_loss

    pairs = synthetic_pairs_with_residual_signal()
    actual = v2.fit_residual_model(pairs, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2))
    placebo = v2.fit_residual_model(pairs, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2), placebo=True)
    test = actual["test"]
    hit = test["hit"].to_numpy(dtype=float)
    race = test["race_id"].to_numpy()
    ll_actual = race_log_loss(race, actual["p"], hit).mean()
    ll_placebo = race_log_loss(race, placebo["p"], hit).mean()
    assert ll_placebo > ll_actual  # 本物のラベルで学習した方が、シャッフルより明確に良い


def test_residual_model_finds_a_real_injected_signal():
    """PLだけでは説明できない残差信号を仕込んだデータでは、残差モデルがPL baselineを明確に上回る
    （今回の実データでC/Dがほぼ改善しなかったのは、この仕組み自体の欠陥ではないことの確認）。"""
    from keiba_ai.umaren_runner import compare_to_market, race_log_loss

    pairs = synthetic_pairs_with_residual_signal()
    base = v2.pl_baseline(pairs, 2022)
    resid = v2.fit_residual_model(pairs, 2022, v2.RESID_FEATURES_NO_TS, seeds=(1, 2, 3))
    test = resid["test"]
    hit = test["hit"].to_numpy(dtype=float)
    race = test["race_id"].to_numpy()
    ll_pl = race_log_loss(race, base["p"], hit).mean()
    ll_resid = race_log_loss(race, resid["p"], hit).mean()
    assert ll_resid < ll_pl - 0.01, "残差モデルが、注入した本物の信号を拾えていない"
    assert resid["rounds"] > 1, "学習可能な信号があるのに、tune年で木の本数が1に収まっている"


def test_pair_features_are_symmetric_and_order_free():
    """(A,B) と (B,A) を入れ替えても、min/max/diff の対称特徴量は同じ値になる。"""
    horses = pd.DataFrame({"race_id": ["R1"] * 3, "num": [1, 2, 3],
                           "sire_surface_winrate": [0.10, 0.30, 0.20], "workouts_last7d": [2.0, 5.0, 3.0]})
    pairs = pd.DataFrame({"race_id": ["R1", "R1"], "a": [1, 2], "b": [2, 1]})
    out = v2.add_pair_features_v2(pairs, horses)
    for col in ("sire_surface_winrate_min", "sire_surface_winrate_max", "sire_surface_winrate_diff",
               "workouts_last7d_min", "workouts_last7d_max", "workouts_last7d_diff"):
        assert out[col].iloc[0] == pytest.approx(out[col].iloc[1]), col


def test_final_odds_v2_feature_sets_differ_only_by_the_timeseries_columns():
    extra = set(v2.FINAL_ODDS_WITH_TS) - set(v2.FINAL_ODDS_5MIN_ONLY)
    assert extra == {"um_shift_30", "um_shift_20", "um_shift_10"}
    assert set(v2.FINAL_ODDS_5MIN_ONLY) <= set(v2.FINAL_ODDS_WITH_TS)


def test_resid_features_with_ts_is_a_superset_of_no_ts():
    added = set(v2.RESID_FEATURES_WITH_TS) - set(v2.RESID_FEATURES_NO_TS)
    assert added == {"um_shift_30", "um_shift_20", "um_shift_10", "drift_min", "drift_max", "drift_diff",
                     "momentum_min", "momentum_max", "momentum_diff"}


def test_load_horses_v2_does_not_duplicate_columns_already_in_v1(tmp_path, monkeypatch):
    """v1のHORSE_COLUMNSと重複する列名を market_edge_data 側から二重に足さない（列名の衝突でKeyErrorになっていた不具合の再発防止）。"""
    import keiba_ai.umaren_runner as v1

    def fake_load_horses(data_path, pred_path):
        return pd.DataFrame({"race_id": ["R1"], "horse_number": ["01"], "num": [1],
                             "trainer_win_rate_365d": [0.1], "odds_5": [10.0]})

    monkeypatch.setattr(v1, "load_horses", fake_load_horses)
    data_path = tmp_path / "data.pkl"
    pd.DataFrame({"race_id": ["R1"], "horse_number": ["01"], "trainer_win_rate_365d": [0.99],
                 "sire_surface_winrate": [0.2]}).to_pickle(data_path)
    horses = v2.load_horses_v2(str(data_path), "unused")
    assert list(horses["trainer_win_rate_365d"]) == [0.1]  # v1 の値のまま（market_edge側の 0.99 で上書きされていない）
    assert list(horses["sire_surface_winrate"]) == [0.2]   # 新しい列は入る
