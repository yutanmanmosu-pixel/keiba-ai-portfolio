"""umaren_style_pair.py のテスト。合成データに既知の効果をわざと仕込み、記述分析・回帰・bootstrapが
それを正しく検出できることを確認する（この診断コード自体の陽性対照）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")   # umaren_style_pair -> umaren_runner が lightgbm を要求する（.venv-dashboardには無い）
pytest.importorskip("sklearn")

from keiba_ai import umaren_style_pair as sp  # noqa: E402
from keiba_ai.umaren_runner import race_log_loss  # noqa: E402
from keiba_ai.umaren_style_data import STYLE_LABELS  # noqa: E402

YEARS = (2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026)
RACES_PER_YEAR = 80
HORSES_PER_RACE = 8


def _synthetic_style_pairs(seed: int = 99, inject: bool = True, boost: float = 5.0):
    """slowペース×逃げ×逃げ に、意図的に強い効果を仕込む（それ以外は無相関）。"""
    rng = np.random.default_rng(seed)
    pair_rows, style_rows = [], []
    race_no = 0
    for year in YEARS:
        for _ in range(RACES_PER_YEAR):
            race_no += 1
            race_id = f"r{race_no}"
            n = HORSES_PER_RACE
            styles = rng.choice(list(STYLE_LABELS), n)
            strength = rng.lognormal(0, 0.5, n)
            p_horse = strength / strength.sum()
            pace_score = rng.uniform(0.5, 1.0)
            nums = np.arange(1, n + 1)
            for i in range(n):
                style_rows.append({"race_id": race_id, "num": int(nums[i]), "horse_style_main": styles[i]})

            combo_idx = [(i, j) for i in range(n) for j in range(i + 1, n)]
            raw = np.array([p_horse[i] * p_horse[j] for i, j in combo_idx])
            raw = raw / raw.sum()
            weights = raw.copy()
            if inject:
                for k, (i, j) in enumerate(combo_idx):
                    if pace_score < 0.7 and styles[i] == "逃げ" and styles[j] == "逃げ":
                        weights[k] *= boost
            weights = weights / weights.sum()
            hit_k = rng.choice(len(combo_idx), p=weights)
            for k, (i, j) in enumerate(combo_idx):
                pair_rows.append({"race_id": race_id, "a": int(nums[i]), "b": int(nums[j]), "year": year,
                                  "pair_probability": float(raw[k]), "q_um": float(raw[k]),
                                  "hit": int(k == hit_k), "race_expected_pace_score": float(pace_score)})
    return pd.DataFrame(pair_rows), pd.DataFrame(style_rows)


@pytest.fixture(scope="module")
def injected():
    pairs, style_lookup = _synthetic_style_pairs(inject=True)
    ws = sp.add_style_pair_features(pairs, style_lookup)
    return ws


@pytest.fixture(scope="module")
def clean():
    pairs, style_lookup = _synthetic_style_pairs(inject=False)
    ws = sp.add_style_pair_features(pairs, style_lookup)
    return ws


# ---------------------------------------------------------------------------------------------------------
# add_style_pair_features: 基本的な整合性
# ---------------------------------------------------------------------------------------------------------


def test_style_pair_is_symmetric_and_covers_all_pairs(injected):
    assert injected["style_pair"].isna().sum() == 0
    assert set(injected["style_pair"].unique()) <= set(sp.all_style_pair_labels()) | {"(欠損)を含む"}


def test_pace_bucket_edges_are_fixed_from_dev_years_only(injected, clean):
    # 2つの合成データセット(injected/clean)は乱数seedが違うだけでdev年(2019-2021)の分布はほぼ同じはずなので、
    # 境界もほぼ同じになる（本質的には fit_pace_bucket_edges 自体は既に test_umaren_style_data.py で確認済み。
    # ここでは add_style_pair_features 経由でも使われていることだけ確認する）。
    assert "pace_edges" in injected.attrs
    lo, hi = injected.attrs["pace_edges"]
    assert lo < hi


def test_same_style_count_matches_race_composition():
    """race_style_counts を独立に数え直し、add_style_pair_features の same_style_count と突き合わせる。"""
    style_lookup = pd.DataFrame({
        "race_id": ["r1"] * 5, "num": [1, 2, 3, 4, 5],
        "horse_style_main": ["逃げ", "逃げ", "逃げ", "先行", "差し"],
    })
    pairs = pd.DataFrame([
        {"race_id": "r1", "a": 1, "b": 2, "year": 2022, "pair_probability": 0.1, "q_um": 0.1, "hit": 0,
         "race_expected_pace_score": 0.8},
        {"race_id": "r1", "a": 1, "b": 4, "year": 2022, "pair_probability": 0.1, "q_um": 0.1, "hit": 0,
         "race_expected_pace_score": 0.8},
    ])
    ws = sp.add_style_pair_features(pairs, style_lookup, pace_edges=(0.5, 0.9))
    same_row = ws[(ws["a"] == 1) & (ws["b"] == 2)].iloc[0]
    assert same_row["style_pair"] == "逃げ×逃げ"
    assert same_row["same_style_count"] == 3   # r1に逃げは3頭
    mixed_row = ws[(ws["a"] == 1) & (ws["b"] == 4)].iloc[0]
    assert mixed_row["style_pair"] == "逃げ×先行"
    assert mixed_row["same_style_count"] == 3 + 1   # 逃げ3頭 + 先行1頭


def test_style_distance_zero_for_same_style_and_positive_for_different(injected):
    same = injected[injected["style_a"] == injected["style_b"]]
    diff = injected[(injected["style_a"] != injected["style_b"]) & injected["style_a"].isin(["逃げ", "先行", "差し", "追込"])
                    & injected["style_b"].isin(["逃げ", "先行", "差し", "追込"])]
    assert (same["style_distance"] == 0).all()
    assert (diff["style_distance"] > 0).all()


# ---------------------------------------------------------------------------------------------------------
# Part 1/2: 記述分析が、仕込んだ効果を検出できること
# ---------------------------------------------------------------------------------------------------------


def test_descriptive_by_style_pair_runs_for_all_ten_combos(injected):
    out = sp.descriptive_by_style_pair(injected)
    assert set(out.keys()) == set(sp.all_style_pair_labels())
    assert all(v.get("n", 0) > 0 for v in out.values())


def test_highlighted_table_detects_injected_slow_nige_nige_effect(injected, clean):
    """仕込んだ効果(slow×逃げ×逃げ)は、actual_over_expected が明確に1より大きくなるはず。
    仕込んでいないcleanデータでは、そこまで極端にはならないはず（完全に1になるとは限らないが、桁が違う）。"""
    hi = sp.highlighted_pace_style_table(injected)
    lo = sp.highlighted_pace_style_table(clean)
    key = "slow__逃げ×逃げ"
    assert hi[key]["n"] > 0
    assert hi[key]["actual_over_expected"] > 1.5, f"仕込んだ効果を検出できていない: {hi[key]}"
    # 仕込んでいない側は、極端な値にはならないはず(目安として2.0未満)
    assert lo[key]["actual_over_expected"] < 2.0


def test_highlighted_table_other_combos_not_inflated(injected):
    """仕込んでいない組合せ(例: high×差し×差し)は、極端なactual_over_expectedにならないはず。"""
    hi = sp.highlighted_pace_style_table(injected)
    other = hi["high__差し×差し"]
    if other["n"] > 0 and other["expected_hits"] > 0:
        assert other["actual_over_expected"] < 2.5


# ---------------------------------------------------------------------------------------------------------
# Part 3: 同脚質頭数
# ---------------------------------------------------------------------------------------------------------


def test_same_style_count_table_has_both_buckets(injected):
    out = sp.same_style_count_table(injected)
    assert "逃げ×逃げ__2-3頭" in out and "逃げ×逃げ__4頭以上" in out


# ---------------------------------------------------------------------------------------------------------
# Part 4: 強さを統制した回帰
# ---------------------------------------------------------------------------------------------------------


def test_strength_controlled_regression_flags_the_injected_combo(injected):
    """統制後も、仕込んだ slow×逃げ×逃げ のフラグ係数がプラスで、尤度比検定が有意になるはず。"""
    out = sp.strength_controlled_regression(injected)
    assert out["n"] > 0
    assert out["flag_coefficients"]["flag_slow__逃げ×逃げ"] > 0
    assert out["p_value"] < 0.05, f"仕込んだ効果が統制後の回帰で有意にならなかった: {out}"


def test_strength_controlled_regression_runs_on_clean_data_without_crashing(clean):
    out = sp.strength_controlled_regression(clean)
    assert out["n"] > 0
    assert 0.0 <= out["p_value"] <= 1.0


# ---------------------------------------------------------------------------------------------------------
# Part 6: レース単位bootstrap
# ---------------------------------------------------------------------------------------------------------


def test_race_level_bootstrap_gap_ci_excludes_zero_for_injected_effect(injected):
    subset = injected[(injected["pace_bucket"] == "slow") & (injected["style_pair"] == "逃げ×逃げ")]
    out = sp.race_level_bootstrap_gap(subset, draws=1000)
    assert out["n_races"] > 0
    assert out["gap_point"] > 0
    assert out["gap_ci95"][0] > 0, f"仕込んだ効果のCIが0を含んでしまっている: {out}"


def test_race_level_bootstrap_gap_handles_empty_subset():
    empty = pd.DataFrame(columns=["race_id", "hit", "pair_probability"])
    out = sp.race_level_bootstrap_gap(empty)
    assert out["n_races"] == 0


# ---------------------------------------------------------------------------------------------------------
# Part 5: 年別一貫性の一次判定
# ---------------------------------------------------------------------------------------------------------


def test_year_by_year_and_consistency_verdict_flags_injected_combo_as_consistent(injected):
    table = sp.year_by_year_highlighted(injected, sp.FORMAL_YEARS, draws=500)
    verdict = sp.consistency_verdict(table, sp.FORMAL_YEARS)
    key = "slow__逃げ×逃げ"
    assert verdict[key]["consistent_sign"]
    assert verdict[key]["years_with_enough_data"] == len(sp.FORMAL_YEARS)


# ---------------------------------------------------------------------------------------------------------
# Part 7/8/9: 候補E（pair相関残差）
# ---------------------------------------------------------------------------------------------------------


def test_fit_style_pair_correction_sums_to_one_per_race(injected):
    fit = sp.fit_style_pair_correction(injected, 2024, first_year=2022)
    totals = pd.Series(fit["p"]).groupby(fit["test"]["race_id"].to_numpy()).sum()
    np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-6)


def test_fit_style_pair_correction_improves_logloss_on_injected_effect(injected):
    """仕込んだ効果がある年(2024)なら、候補Eはbaseline(A=pair_probabilityそのまま)よりRace LogLossが
    良くなるはず。学習窓が2年(2022-2023, 160レース)だけで、テスト年80レース中わずか数レースしか該当しない
    薄いシナリオなので、改善幅は小さい（大きな改善を求めない。符号と方向だけを確認する）。"""
    fit = sp.fit_style_pair_correction(injected, 2024, first_year=2022)
    test = fit["test"]
    race, hit = test["race_id"].to_numpy(), test["hit"].to_numpy(dtype=float)
    ll_c = race_log_loss(race, fit["p"], hit).mean()
    ll_a = race_log_loss(race, test["pair_probability"].to_numpy(), hit).mean()
    assert ll_c < ll_a, f"候補Eが素のpair_probabilityより良くなっていない: C={ll_c:.4f} A={ll_a:.4f}"
    assert fit["beta"]["flag_slow__逃げ×逃げ"] > 0


def test_fit_style_pair_correction_raises_when_training_window_empty(injected):
    with pytest.raises(ValueError, match="学習データが空"):
        sp.fit_style_pair_correction(injected, 2022, first_year=2022)   # train=[2022,2021] は空


def test_compare_a_b_c_runs_and_prefers_c_when_effect_is_real(injected):
    fit = sp.fit_style_pair_correction(injected, 2024, first_year=2022)
    p_a = injected["pair_probability"].to_numpy()
    p_b = injected["pair_probability"].to_numpy()   # このテストではB=Aとして配管だけ確認する
    out = sp.compare_a_b_c(injected, p_a, p_b, fit)
    assert out["C_minus_A"]["mean"] < 0, f"仕込んだ効果があるのにC-Aが改善方向になっていない: {out['C_minus_A']}"


def test_consistency_verdict_does_not_flag_uninjected_combo_as_always_favorable(clean):
    table = sp.year_by_year_highlighted(clean, sp.FORMAL_YEARS, draws=500)
    verdict = sp.consistency_verdict(table, sp.FORMAL_YEARS)
    # 仕込みなしデータでは、6組合せすべてが「全formal年でCIが0を除く有利な方向」にはならないはず
    favorable_all = sum(1 for v in verdict.values() if v["years_ci_excludes_zero_favorable"] == len(sp.FORMAL_YEARS))
    assert favorable_all < len(verdict)
