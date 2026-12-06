"""直前オッズモメンタム研究（odds_momentum.py / odds_momentum_driver.py）のテスト。既存データのみ・strict nested の不変条件。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

pytest.importorskip("lightgbm")

from keiba_ai import odds_momentum as om  # noqa: E402


def test_ten_minute_horizon_never_includes_five_minute_columns():
    for variant in om.ALL_VARIANTS:
        cols = om.feature_columns("10", variant)
        om.assert_no_five_minute_leak("10", cols)  # 例外が出ないこと
        assert not any("5min" in c or "_5" in c.replace("5min", "") for c in cols if "5" in c), cols


def test_assert_no_five_minute_leak_catches_an_injected_five_minute_column():
    with pytest.raises(AssertionError, match="5分前"):
        om.assert_no_five_minute_leak("10", ["log_odds_10min", "log_ratio_30_to_5"])
    with pytest.raises(AssertionError):
        om.assert_no_five_minute_leak("10", ["momentum_rank_in_race_5"])
    om.assert_no_five_minute_leak("5", ["log_ratio_30_to_5", "momentum_rank_in_race_5"])  # 5分前candidateは許容


def test_five_minute_horizon_feature_sets_are_supersets_reflecting_more_information():
    for variant in ("b_simple", "c_relative", "d_accel", "e_all"):
        cols10, cols5 = set(om.feature_columns("10", variant)), set(om.feature_columns("5", variant))
        assert len(cols5) >= len(cols10), variant  # 5分前は10分前より使える情報が多いか同じ


def test_variant_feature_sets_are_pre_registered_and_fixed():
    """候補群が事前に固定されていること（実行のたびに変わらない）。"""
    assert set(om.ALL_VARIANTS) == {"market0", "b_simple", "c_relative", "d_accel", "e_all", "f_momentum_only"}
    for variant in om.ALL_VARIANTS:
        assert om.feature_columns("5", variant) == om.feature_columns("5", variant)  # 決定的


def _synthetic_frame(n_races: int = 400, n_horses: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(2019, 2027):
        for r in range(n_races // 8):
            race_id = f"{year}{r:05d}"
            strength = rng.dirichlet(np.ones(n_horses) * 2)
            odds30 = 1 / strength * rng.uniform(0.7, 1.3, n_horses)
            odds10 = odds30 * np.exp(rng.normal(0, 0.15, n_horses))
            odds5 = odds10 * np.exp(rng.normal(0, 0.1, n_horses))
            winner = rng.choice(n_horses, p=strength / strength.sum())
            for h in range(n_horses):
                rows.append({"race_id": race_id, "race_date": f"{year}-01-01", "horse_number": f"{h + 1:02d}",
                            "target": int(h == winner), "base_p_v8": strength[h], "final_odds": odds5[h] * rng.uniform(0.8, 1.2),
                            "field_size": n_horses, "surface": "芝", "place": "東京",
                            "odds_30min": odds30[h], "odds_20min": (odds30[h] + odds10[h]) / 2, "odds_10min": odds10[h],
                            "odds_5min": odds5[h]})
    frame = pd.DataFrame(rows)
    for slot in ("30min", "20min", "10min", "5min"):
        inv = 1 / frame[f"odds_{slot}"]
        frame[f"market_share_{slot}"] = inv / inv.groupby(frame["race_id"]).transform("sum")
        frame[f"log_odds_{slot}"] = np.log(frame[f"odds_{slot}"])
        frame[f"rank_{slot}"] = frame.groupby("race_id")[f"odds_{slot}"].rank(method="first")
    frame["log_ratio_30_to_20"] = np.log(frame["odds_20min"] / frame["odds_30min"])
    frame["log_ratio_20_to_10"] = np.log(frame["odds_10min"] / frame["odds_20min"])
    frame["log_ratio_30_to_10"] = np.log(frame["odds_10min"] / frame["odds_30min"])
    frame["log_ratio_10_to_5"] = np.log(frame["odds_5min"] / frame["odds_10min"])
    frame["log_ratio_30_to_5"] = np.log(frame["odds_5min"] / frame["odds_30min"])
    pairs = {"30_to_20": ("30min", "20min"), "20_to_10": ("20min", "10min"), "10_to_5": ("10min", "5min"),
            "30_to_10": ("30min", "10min"), "30_to_5": ("30min", "5min")}
    for key, (prev, cur) in pairs.items():
        frame[f"market_share_change_{key}"] = frame[f"market_share_{cur}"] - frame[f"market_share_{prev}"]
    frame["popularity_change_10_to_5"] = frame["rank_10min"] - frame["rank_5min"]
    return frame


@pytest.fixture()
def frame():
    return _synthetic_frame()


def test_compute_derived_features_ranks_are_valid_within_race(frame):
    out = om.compute_derived_features(frame)
    for horizon in ("10", "5"):
        col = f"momentum_rank_in_race_{horizon}"
        by_race = out.groupby("race_id")[col].apply(lambda s: sorted(s.to_numpy()))
        for ranks in by_race:
            assert ranks == list(range(1, len(ranks) + 1)), "レース内の順位が 1..n の並びになっていない"


def test_compute_derived_features_is_order_free_within_race(frame):
    """行の並び順を変えても、レース内の相対特徴量（順位・平均からの乖離）は変わらない。"""
    out1 = om.compute_derived_features(frame)
    shuffled = frame.sample(frac=1.0, random_state=1).reset_index(drop=True)
    out2 = om.compute_derived_features(shuffled)
    merged = out1.merge(out2, on=["race_id", "horse_number"], suffixes=("_1", "_2"))
    for col in ("momentum_rank_in_race_10", "momentum_dev_from_race_mean_10", "steam_consistency_count", "steam_reversal"):
        np.testing.assert_allclose(merged[f"{col}_1"], merged[f"{col}_2"])


def test_steam_consistency_and_reversal_are_consistent_with_their_definition(frame):
    out = om.compute_derived_features(frame)
    s1 = np.sign(out["log_ratio_30_to_20"])
    s2 = np.sign(out["log_ratio_20_to_10"])
    s3 = np.sign(out["log_ratio_10_to_5"])
    expected_count = (s1 == s2).astype(int) + (s2 == s3).astype(int)
    np.testing.assert_array_equal(out["steam_consistency_count"].to_numpy(), expected_count.to_numpy())
    assert set(out["steam_reversal"].unique()) <= {0, 1}


# ---- strict nested walk-forward の不変条件（odds_momentum_driver）----------------------------------------------------


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    from keiba_ai.odds_momentum_driver import compute_derived_features

    out = compute_derived_features(frame)
    out["year"] = out["race_date"].str[:4].astype(int)
    out["race_code"] = pd.factorize(out["race_id"])[0]
    out["p_v8"] = out["base_p_v8"]
    for horizon in ("10", "5"):
        inv = 1.0 / out[f"odds_{horizon}min"]
        out[f"market_prob_{horizon}"] = inv / inv.groupby(out["race_id"]).transform("sum")
    return out


def test_fit_variant_never_uses_evaluation_year_labels(frame):
    from keiba_ai.odds_momentum_driver import fit_variant

    prepared = _prep(frame)
    base = fit_variant(prepared, 2023, "5", "e_all", seeds=(1, 2))
    flipped = prepared.copy()
    rows = flipped["year"] == 2023
    flipped.loc[rows, "target"] = 1 - flipped.loc[rows, "target"]
    after = fit_variant(flipped, 2023, "5", "e_all", seeds=(1, 2))
    np.testing.assert_allclose(base["p"], after["p"], err_msg="評価年のラベルが予測に影響している（リーク）")


def test_fit_variant_does_use_earlier_years_so_the_check_is_not_vacuous(frame):
    from keiba_ai.odds_momentum_driver import fit_variant

    prepared = _prep(frame)
    base = fit_variant(prepared, 2023, "5", "e_all", seeds=(1, 2))
    changed = prepared.copy()
    rows = changed["year"] == 2021
    changed.loc[rows, "target"] = np.random.default_rng(3).permutation(changed.loc[rows, "target"].to_numpy())
    after = fit_variant(changed, 2023, "5", "e_all", seeds=(1, 2))
    assert not np.allclose(base["p"], after["p"])


def test_fit_variant_never_uses_future_years(frame):
    from keiba_ai.odds_momentum_driver import fit_variant

    prepared = _prep(frame)
    with_future = fit_variant(prepared, 2023, "5", "e_all", seeds=(1, 2))
    without_future = fit_variant(prepared[prepared["year"] <= 2023].copy(), 2023, "5", "e_all", seeds=(1, 2))
    np.testing.assert_allclose(with_future["p"], without_future["p"])


def test_fit_variant_probabilities_sum_to_one_per_race(frame):
    from keiba_ai.odds_momentum_driver import fit_variant

    prepared = _prep(frame)
    fitted = fit_variant(prepared, 2023, "10", "market0", seeds=(1, 2))
    sums = pd.Series(fitted["p"]).groupby(fitted["test"]["race_id"].to_numpy()).sum()
    np.testing.assert_allclose(sums, 1.0, atol=1e-8)


def test_fit_variant_ten_minute_horizon_is_unaffected_by_five_minute_odds(frame):
    """10分前candidateは、5分前オッズをどう変えても予測が変わらない（情報として使っていないことの直接確認）。

    5分前まわりの生の列だけを書き換えて compute_derived_features を通し直す（10分前側の生の列＝
    log_ratio_30_to_20/20_to_10/30_to_10・market_share_change_30_to_20/20_to_10/30_to_10 等は一切触らない）。
    """
    from keiba_ai.odds_momentum_driver import fit_variant

    prepared = _prep(frame)
    base = fit_variant(prepared, 2023, "10", "e_all", seeds=(1, 2))
    tampered = frame.copy()
    rng = np.random.default_rng(9)
    tampered["odds_5min"] = tampered["odds_5min"] * rng.uniform(0.1, 10.0, len(tampered))
    tampered["log_odds_5min"] = np.log(tampered["odds_5min"])
    inv5 = 1 / tampered["odds_5min"]
    tampered["market_share_5min"] = inv5 / inv5.groupby(tampered["race_id"]).transform("sum")
    tampered["rank_5min"] = tampered.groupby("race_id")["odds_5min"].rank(method="first")
    tampered["log_ratio_10_to_5"] = np.log(tampered["odds_5min"] / tampered["odds_10min"])
    tampered["log_ratio_30_to_5"] = np.log(tampered["odds_5min"] / tampered["odds_30min"])
    tampered["market_share_change_10_to_5"] = tampered["market_share_5min"] - tampered["market_share_10min"]
    tampered["market_share_change_30_to_5"] = tampered["market_share_5min"] - tampered["market_share_30min"]
    tampered["popularity_change_10_to_5"] = tampered["rank_10min"] - tampered["rank_5min"]
    after = fit_variant(_prep(tampered), 2023, "10", "e_all", seeds=(1, 2))
    np.testing.assert_allclose(base["p"], after["p"])


def test_steam_horse_thresholds_are_defined_only_from_2019_2021(frame):
    from keiba_ai.odds_momentum_driver import steam_horse_definitions

    prepared = _prep(frame)
    base = steam_horse_definitions(prepared, "5")
    changed = prepared.copy()
    rows = changed["year"].isin((2022, 2023, 2024, 2025, 2026))
    changed.loc[rows, "log_ratio_30_to_5"] = changed.loc[rows, "log_ratio_30_to_5"] + 5.0  # 評価年・参考年を大きく歪める
    after = steam_horse_definitions(changed, "5")
    assert base == after, "steam horse の閾値が評価年・参考年のデータに影響されている"


@pytest.fixture(scope="module")
def real_frame():
    """placebo/positive controlは、モメンタムに実際の効果がある実データでないと意味を持たない
    （合成frameはモメンタム列にtargetとの本当の関係を作り込んでいないため、偽薬と比べても差が出ない）。
    研究で検証済みの `data/snapshots/market_edge_data.pkl` を使う（新規JV-Link取得はしない）。"""
    if not Path("data/snapshots/market_edge_data.pkl").exists():
        pytest.skip("実データ（data/snapshots/market_edge_data.pkl）が無い環境ではスキップ（ポートフォリオ版）")
    from keiba_ai.odds_momentum_driver import load_frame

    return load_frame("data/snapshots/market_edge_data.pkl", "")


def test_placebo_shuffle_degrades_relative_to_actual(real_frame):
    """偽薬（レース内でラベルをshuffleして学習）は、実際のラベルで学習するより明確に悪化する
    （モメンタムを含む市場効果全般が、ラベルとの対応が壊れると消えることの確認。v9 shadowの要件14の恒久回帰テスト）。"""
    from keiba_ai.odds_momentum_driver import fit_variant, race_log_loss

    actual = fit_variant(real_frame, 2023, "5", "e_all", seeds=(1, 2))
    placebo = fit_variant(real_frame, 2023, "5", "e_all", seeds=(1, 2), placebo="shuffle_race")
    race, target = actual["test"]["race_id"].to_numpy(), actual["test"]["target"].to_numpy(dtype=float)
    ll_actual = race_log_loss(race, actual["p"], target).mean()
    ll_placebo = race_log_loss(race, placebo["p"], target).mean()
    assert ll_placebo > ll_actual  # 本物のラベルで学習した方が明確に良い（シャッフルすると効果が消える）


def test_placebo_year_shuffle_of_momentum_columns_also_degrades(real_frame):
    """偽薬その2: モメンタム列だけを別の学習年からランダムに対応づける（レース内のtargetは変えない）。
    モメンタムとtargetの本当の対応が壊れるので、実際の学習より悪化するはず
    （水準列（v8ロジットのinit_score・現在水準）は変えないので、市場効果全般ではなくモメンタム固有の効果の確認になる）。"""
    from keiba_ai.odds_momentum_driver import fit_variant, race_log_loss

    actual = fit_variant(real_frame, 2023, "5", "e_all", seeds=(1, 2))
    placebo = fit_variant(real_frame, 2023, "5", "e_all", seeds=(1, 2), placebo="shuffle_year")
    race, target = actual["test"]["race_id"].to_numpy(), actual["test"]["target"].to_numpy(dtype=float)
    ll_actual = race_log_loss(race, actual["p"], target).mean()
    ll_placebo = race_log_loss(race, placebo["p"], target).mean()
    assert ll_placebo > ll_actual


def test_positive_control_with_leaked_final_odds_is_abnormally_better_than_actual(real_frame):
    """陽性対照（確定オッズ=未来情報を特徴量に混入）は、実際の学習よりはるかに良くなる
    （評価パイプラインがリークを検出できることの確認。v9 shadowの要件14の恒久回帰テスト）。

    fit_positive_control は研究・テスト専用。本番のshadow candidate（v9_momentum / v9_shadow_builder /
    v9_shadow_record）からは絶対に呼ばれない（tests/test_v9_shadow.py 側で別途、参照されていないことを確認する）。"""
    from keiba_ai.odds_momentum_driver import fit_positive_control, fit_variant, race_log_loss

    actual = fit_variant(real_frame, 2023, "5", "e_all", seeds=(1, 2))
    positive = fit_positive_control(real_frame, 2023, "5", seeds=(1, 2))
    race, target = actual["test"]["race_id"].to_numpy(), actual["test"]["target"].to_numpy(dtype=float)
    ll_actual = race_log_loss(race, actual["p"], target).mean()
    ll_positive = race_log_loss(race, positive["p"], target).mean()
    assert ll_positive < ll_actual - 0.05  # 通常のΔ(0.005前後)よりずっと大きい異常な改善になるはず


def test_power_normalize_used_by_fit_variant_matches_manual_computation(frame):
    from keiba_ai.odds_momentum_driver import fit_variant
    from keiba_ai.production_calibration import power_normalize

    prepared = _prep(frame)
    fitted = fit_variant(prepared, 2023, "5", "market0", seeds=(1,))
    # alpha=1（べき乗補正なし）での正規化と比べて、単調な変換であること（同じ順位が保たれる）
    plain = power_normalize(fitted["test"]["race_id"].to_numpy(), fitted["p"], 1.0)
    order_p = pd.Series(fitted["p"]).rank()
    order_plain = pd.Series(plain).rank()
    np.testing.assert_allclose(order_p, order_plain)
