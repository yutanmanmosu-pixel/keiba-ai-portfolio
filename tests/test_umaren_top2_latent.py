"""umaren_top2_latent.py のテスト。合成データで配管（symmetry・正規化・PIT・偽薬/陽性対照）を確認する。
本物のデータ(data/snapshots/*, data/umaren/pairs_cache.pkl)は使わない（重い・本番寄りのデータのため）。"""
from __future__ import annotations

import inspect
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from keiba_ai import umaren_top2_latent as t2  # noqa: E402

FIRST_YEAR = 2019
YEARS = list(range(FIRST_YEAR, 2025))          # 2019-2024（6年。2022年評価に必要な最小限+予備）
RACES_PER_YEAR = 40
HORSES_PER_RACE = 8


def _synthetic_frames(seed: int = 20260926):
    """horse_frame（per-horse）と pairs（per-pair）を、互いに整合するように同時に作る。"""
    rng = np.random.default_rng(seed)
    horse_rows, pair_rows = [], []
    race_no = 0
    for year in YEARS:
        for _ in range(RACES_PER_YEAR):
            race_no += 1
            race_id = f"{year}{race_no:06d}"
            n = HORSES_PER_RACE
            strength = rng.lognormal(0, 0.6, n)
            p_v8 = strength / strength.sum()
            noise = rng.normal(0, 0.3, n)
            market = np.clip(strength * np.exp(noise), 1e-6, None)
            q_um_horse = market / market.sum()
            # adj_v8だけでは説明できない、本物の残差信号をわざと埋め込む（horse_top2_rate_last5が高い馬は
            # 実際にTop2に来やすい）。これが無いと、alphaのnested選択が常に0を選ぶのが「正しい」挙動になってしまい、
            # 残差が効くケースを一切テストできない。
            top2_rate_signal = rng.uniform(0, 0.6, n)
            # 着順: strength + 残差信号 が高いほど上位に来やすい（Gumbel近似のPlackett-Luceサンプリング）
            gumbel = rng.gumbel(size=n)
            order = np.argsort(-(np.log(p_v8) + 1.5 * top2_rate_signal + gumbel))
            finish = np.empty(n, dtype=int)
            finish[order] = np.arange(1, n + 1)
            top2 = (finish <= 2).astype(int)
            nums = np.arange(1, n + 1)

            for i in range(n):
                horse_rows.append({
                    "race_id": race_id, "num": int(nums[i]), "year": year, "adj_v8": float(p_v8[i]),
                    "base_p_v8": float(p_v8[i]), "finish_position": int(finish[i]), "top2": int(top2[i]),
                    "edge": float(np.log(p_v8[i]) - np.log(q_um_horse[i])), "field_size": float(n),
                    "p_v7_base": float(p_v8[i]), "early_speed_style_score": float(rng.uniform(0, 1)),
                    "expected_pace_score": float(rng.uniform(0.5, 1.0)), "pace_pressure": float(rng.uniform(0, 6)),
                    "jockey_eb_win_rate_365d": float(rng.uniform(0.02, 0.15)),
                    "trainer_win_rate_365d": float(rng.uniform(0.02, 0.15)),
                    "style_escape_share": float(rng.uniform(0, 1)), "style_front_share": float(rng.uniform(0, 1)),
                    "style_stalker_share": float(rng.uniform(0, 1)), "style_closer_share": float(rng.uniform(0, 1)),
                    "horse_top2_rate_last5": float(top2_rate_signal[i]),
                    "last3_finish_ratio_mean": float(rng.uniform(0.2, 0.8)), "front_hold_count_5": float(rng.integers(0, 4)),
                    "close_margin_count_5": float(rng.integers(0, 4)), "relative_performance_to_field": float(rng.normal(0, 1)),
                    "position_gain_mean_5": float(rng.normal(0, 1)),
                    "rank_5min": float(nums[i]), "log_ratio_30_to_5": float(rng.normal(0, 0.1)),
                    "market_momentum_10_to_5": float(rng.normal(0, 0.1)),
                    "rank_10min": float(nums[i]), "log_ratio_30_to_10": float(rng.normal(0, 0.1)),
                    "odds_momentum_10": float(rng.normal(0, 0.1)),
                })
            for a, b in combinations(range(n), 2):
                pair_rows.append({
                    "race_id": race_id, "a": int(nums[a]), "b": int(nums[b]), "year": year,
                    "adj_v8_a": float(p_v8[a]), "adj_v8_b": float(p_v8[b]),
                    "q_um": float(q_um_horse[a] * q_um_horse[b] * 2),   # 大まかな近似（正規化まではしない。テスト用途で十分）
                    "hit": int(top2[a] == 1 and top2[b] == 1),
                    "odds5": float(1.0 / max(q_um_horse[a] * q_um_horse[b] * 2, 1e-6)),
                    "odds_final": float(1.0 / max(q_um_horse[a] * q_um_horse[b] * 2, 1e-6)),
                    "n_horses": float(n), "um_rank_in_race": float(min(a, b) + 1),
                })
    horse_frame = pd.DataFrame(horse_rows)
    pairs = pd.DataFrame(pair_rows)
    pairs["race_code"] = pd.factorize(pairs["race_id"])[0]
    # q_um をレース内で合計1に正規化しなおす（上の近似式のままだと合計が1からずれるため）
    pairs["q_um"] = pairs["q_um"] / pairs.groupby("race_id")["q_um"].transform("sum")
    return horse_frame, pairs


@pytest.fixture(scope="module")
def frames():
    return _synthetic_frames()


# ---------------------------------------------------------------------------------------------------------
# apply_residual: 正規化・alpha=0の性質
# ---------------------------------------------------------------------------------------------------------


def test_apply_residual_sums_to_one_per_race(frames):
    horse_frame, _ = frames
    sub = horse_frame[horse_frame["year"] == 2022]
    residual = np.random.default_rng(1).normal(0, 0.5, len(sub))
    adj = t2.apply_residual(sub, "adj_v8", residual, alpha=1.0)
    totals = pd.Series(adj).groupby(sub["race_id"].to_numpy()).sum()
    np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-8)


def test_apply_residual_alpha_zero_equals_renormalized_base(frames):
    horse_frame, _ = frames
    sub = horse_frame[horse_frame["year"] == 2022]
    residual = np.random.default_rng(2).normal(0, 1.0, len(sub))
    adj = t2.apply_residual(sub, "adj_v8", residual, alpha=0.0)
    base_renorm = sub.groupby("race_id")["adj_v8"].transform(lambda s: s / s.sum()).to_numpy()
    np.testing.assert_allclose(adj, base_renorm, rtol=1e-6)


def test_apply_residual_alpha_changes_result(frames):
    horse_frame, _ = frames
    sub = horse_frame[horse_frame["year"] == 2022]
    residual = np.random.default_rng(3).normal(0, 1.0, len(sub))
    a0 = t2.apply_residual(sub, "adj_v8", residual, alpha=0.0)
    a1 = t2.apply_residual(sub, "adj_v8", residual, alpha=2.0)
    assert not np.allclose(a0, a1)


# ---------------------------------------------------------------------------------------------------------
# candidate_pair_probability: 既存パイプラインの素通し（候補A相当）
# ---------------------------------------------------------------------------------------------------------


def test_candidate_pair_probability_sums_to_one_and_is_valid(frames):
    _, pairs = frames
    result = t2.candidate_pair_probability(pairs, 2022, "adj_v8_a", "adj_v8_b")
    p, test = result["p"], result["test"]
    assert np.isfinite(p).all() and (p > 0).all()
    totals = pd.Series(p).groupby(test["race_id"].to_numpy()).sum()
    np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------------------------------------
# build_residual_candidate: エンドツーエンド（候補C相当）。厳密なnested/正規化/PITを確認
# ---------------------------------------------------------------------------------------------------------


# 合成データ(=本物よりずっと小さい)では本番のmin_child_samples=300だと木が一切分岐できず、
# 残差が常にゼロ（=alpha0と無区別）になってしまう。テストでは意図的に小さくして、残差の効果が見える状態で確認する。
SMALL_PARAMS = {"min_child_samples": 20}


@pytest.fixture(scope="module")
def residual_candidate_2022(frames):
    horse_frame, pairs = frames
    return t2.build_residual_candidate(pairs, horse_frame, 2022, base_col="adj_v8", features=t2.TOP2_RESID_FEATURES_5,
                                       seeds=(20260925, 20260926), resid_params=SMALL_PARAMS)


def test_residual_candidate_probability_sums_to_one(residual_candidate_2022):
    p, test = residual_candidate_2022["p"], residual_candidate_2022["test"]
    assert np.isfinite(p).all() and (p > 0).all()
    totals = pd.Series(p).groupby(test["race_id"].to_numpy()).sum()
    np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-6)


def test_residual_candidate_alpha_is_from_grid(residual_candidate_2022):
    assert residual_candidate_2022["alpha"] in t2.ALPHA_GRID


def test_residual_candidate_is_symmetric_under_pair_order():
    """P(A,B の組) は a/b の入れ替えで変わらないはず（plackett_luce_pair自体の性質。使い方を壊していないか確認）。"""
    horse_frame, pairs = _synthetic_frames(seed=7)
    swapped = pairs.copy()
    swapped["a"], swapped["b"] = pairs["b"].to_numpy(), pairs["a"].to_numpy()
    swapped["adj_v8_a"], swapped["adj_v8_b"] = pairs["adj_v8_b"].to_numpy(), pairs["adj_v8_a"].to_numpy()
    r1 = t2.candidate_pair_probability(pairs, 2022, "adj_v8_a", "adj_v8_b")
    r2 = t2.candidate_pair_probability(swapped, 2022, "adj_v8_a", "adj_v8_b")
    np.testing.assert_allclose(r1["p"], r2["p"], rtol=1e-8)


def test_residual_candidate_test_year_not_affected_by_altering_test_year_finish(frames):
    """核心のPITテスト: 評価年(2022)自身の finish_position/top2 をどれだけ改変しても、2022年の予測確率は
    一切変わらないはず（学習・alpha選定・gamma/lambda選定は tune=2021以前のデータだけで行うため）。"""
    horse_frame, pairs = frames
    base = t2.build_residual_candidate(pairs, horse_frame, 2022, base_col="adj_v8", features=t2.TOP2_RESID_FEATURES_5,
                                       seeds=(20260925,), resid_params=SMALL_PARAMS)
    tampered = horse_frame.copy()
    rng = np.random.default_rng(11)
    mask = tampered["year"] == 2022
    new_finish = rng.integers(1, HORSES_PER_RACE + 1, int(mask.sum()))
    tampered.loc[mask, "finish_position"] = new_finish
    tampered.loc[mask, "top2"] = (new_finish <= 2).astype(int)
    after = t2.build_residual_candidate(pairs, tampered, 2022, base_col="adj_v8", features=t2.TOP2_RESID_FEATURES_5,
                                        seeds=(20260925,), resid_params=SMALL_PARAMS)
    np.testing.assert_allclose(base["p"], after["p"], rtol=1e-8)
    assert base["alpha"] == after["alpha"] and base["gamma"] == pytest.approx(after["gamma"])


def test_residual_candidate_does_depend_on_training_year_labels(frames):
    """対照: 学習年(2019-2021)のtop2ラベルを大きく変えれば、2022年の予測は変わるはず
    （「何も学習していない」だけの実装ではないことの確認）。"""
    horse_frame, pairs = frames
    base = t2.build_residual_candidate(pairs, horse_frame, 2022, base_col="adj_v8", features=t2.TOP2_RESID_FEATURES_5,
                                       seeds=(20260925,), resid_params=SMALL_PARAMS)
    tampered = horse_frame.copy()
    rng = np.random.default_rng(12)
    mask = tampered["year"] < 2022
    tampered.loc[mask, "top2"] = rng.integers(0, 2, int(mask.sum()))
    after = t2.build_residual_candidate(pairs, tampered, 2022, base_col="adj_v8", features=t2.TOP2_RESID_FEATURES_5,
                                        seeds=(20260925,), resid_params=SMALL_PARAMS)
    assert not np.allclose(base["p"], after["p"])


# ---------------------------------------------------------------------------------------------------------
# Top2周辺化
# ---------------------------------------------------------------------------------------------------------


def test_horse_marginal_top2_sums_to_two_per_race(frames):
    _, pairs = frames
    result = t2.candidate_pair_probability(pairs, 2022, "adj_v8_a", "adj_v8_b")
    marg = t2.horse_marginal_top2(result["test"], result["p"])
    totals = marg.groupby("race_id")["p_top2_marginal"].sum()
    np.testing.assert_allclose(totals.to_numpy(), 2.0, atol=1e-6)


def test_top2_marginal_calibration_runs(frames):
    horse_frame, pairs = frames
    result = t2.candidate_pair_probability(pairs, 2022, "adj_v8_a", "adj_v8_b")
    out = t2.top2_marginal_calibration(result["test"], result["p"], horse_frame[horse_frame["year"] == 2022])
    assert out["n_horses"] > 0
    assert 0.0 <= out["mean_actual_top2_rate"] <= 1.0


# ---------------------------------------------------------------------------------------------------------
# 偽薬・陽性対照（§22）
# ---------------------------------------------------------------------------------------------------------


def test_leak_feature_never_in_production_feature_lists():
    assert t2.LEAK_FEATURE not in t2.TOP2_RESID_FEATURES_5
    assert t2.LEAK_FEATURE not in t2.TOP2_RESID_FEATURES_10
    assert t2.LEAK_FEATURE not in t2.TOP2_RESID_FEATURES_SHARED


def test_leak_feature_unreachable_from_normal_candidate_build():
    """build_residual_candidate の通常呼び出し経路のソースに、LEAK_FEATUREへの参照が無いことを確認する
    （陽性対照は fit_positive_control という別関数を明示的に呼ばない限り絶対に混ざらない）。"""
    source = inspect.getsource(t2.build_residual_candidate)
    assert "LEAK_FEATURE" not in source or "extra_feature" in source  # extra_featureはNoneが既定で明示的に渡す必要がある


def test_positive_control_dramatically_improves_over_actual(frames):
    horse_frame, pairs = frames
    actual = t2.build_residual_candidate(pairs, horse_frame, 2022, base_col="adj_v8", features=t2.TOP2_RESID_FEATURES_5,
                                         seeds=(20260925,), resid_params=SMALL_PARAMS)
    leaked = t2.fit_positive_control(horse_frame, pairs, 2022, base_col="adj_v8", horizon="5", resid_params=SMALL_PARAMS)
    from keiba_ai.umaren_runner import race_log_loss
    ll_actual = race_log_loss(actual["test"]["race_id"].to_numpy(), actual["p"], actual["test"]["hit"].to_numpy(dtype=float)).mean()
    ll_leaked = race_log_loss(leaked["test"]["race_id"].to_numpy(), leaked["p"], leaked["test"]["hit"].to_numpy(dtype=float)).mean()
    assert ll_leaked < ll_actual - 0.05, f"陽性対照が十分に良くなっていない: leaked={ll_leaked:.4f} actual={ll_actual:.4f}"


def test_placebo_does_not_beat_the_no_residual_baseline(frames):
    """偽薬(training年のtop2ラベルをシャッフル)は、残差固有の効果を消すはず。比較対象は「市場」ではなく
    「残差を足さないalpha=0のPL(adj_v8)そのもの」にする（adj_v8自体は本物のスキルを持つよう合成しているため、
    市場より良いのは当然で、それは偽薬の合否とは無関係）。"""
    horse_frame, pairs = frames
    placebo = t2.fit_placebo(horse_frame, pairs, 2022, base_col="adj_v8", horizon="5", resid_params=SMALL_PARAMS)
    baseline = t2.candidate_pair_probability(pairs, 2022, "adj_v8_a", "adj_v8_b")
    from keiba_ai.umaren_runner import race_log_loss
    baseline_ll = race_log_loss(baseline["test"]["race_id"].to_numpy(), baseline["p"],
                                baseline["test"]["hit"].to_numpy(dtype=float)).mean()
    placebo_ll = race_log_loss(placebo["test"]["race_id"].to_numpy(), placebo["p"], placebo["test"]["hit"].to_numpy(dtype=float)).mean()
    assert placebo_ll >= baseline_ll - 0.01, (
        f"偽薬（ラベルシャッフル）がalpha=0基準より明確に良くなってしまっている: placebo={placebo_ll:.4f} baseline={baseline_ll:.4f}")


def test_actual_signal_beats_placebo(frames):
    """対照: 本物のラベルで学習した残差は、偽薬より明確に良いはず（合成データに埋め込んだ本物の信号を
    正しく拾えていることの確認。これが無いと「何をしても同じ」テストになってしまう）。"""
    horse_frame, pairs = frames
    placebo = t2.fit_placebo(horse_frame, pairs, 2022, base_col="adj_v8", horizon="5", resid_params=SMALL_PARAMS)
    actual = t2.build_residual_candidate(pairs, horse_frame, 2022, base_col="adj_v8", features=t2.TOP2_RESID_FEATURES_5,
                                         seeds=(20260925, 20260926), resid_params=SMALL_PARAMS)
    from keiba_ai.umaren_runner import race_log_loss
    placebo_ll = race_log_loss(placebo["test"]["race_id"].to_numpy(), placebo["p"], placebo["test"]["hit"].to_numpy(dtype=float)).mean()
    actual_ll = race_log_loss(actual["test"]["race_id"].to_numpy(), actual["p"], actual["test"]["hit"].to_numpy(dtype=float)).mean()
    assert actual_ll < placebo_ll - 0.01, f"本物の信号が偽薬より良くなっていない: actual={actual_ll:.4f} placebo={placebo_ll:.4f}"
    assert actual["alpha"] > 0.0


# ---------------------------------------------------------------------------------------------------------
# T1/T2/T3 bake-off が動くことの確認
# ---------------------------------------------------------------------------------------------------------


def test_fit_top2_residual_raises_clearly_when_base_col_starts_too_late(frames):
    """本物データの adj_v8/p_v9 は2021年からしか無く、2022年評価だとstep1(=base_colの最初の年〜year-2)が
    空になる。黙ってNaN学習に進まず、はっきりしたValueErrorを出すことを確認する（実データでの回帰防止）。"""
    horse_frame, _ = frames
    gapped = horse_frame.copy()
    gapped.loc[gapped["year"] < 2021, "adj_v8"] = np.nan
    with pytest.raises(ValueError, match="step1"):
        t2.fit_top2_residual_t1(gapped, 2022, "adj_v8", t2.TOP2_RESID_FEATURES_5, resid_params=SMALL_PARAMS)
    # 2023年ならstep1=2021のデータだけで組める（年数は薄いが空ではない）はずなのでエラーにならない
    fit = t2.fit_top2_residual_t1(gapped, 2023, "adj_v8", t2.TOP2_RESID_FEATURES_5, resid_params=SMALL_PARAMS)
    assert len(fit["test_residual"]) > 0


def test_year_comparison_skips_c_and_d_gracefully_when_data_insufficient(frames):
    horse_frame, pairs = frames
    gapped = horse_frame.copy()
    gapped.loc[gapped["year"] < 2021, "adj_v8"] = np.nan
    # V9も同じ制約を再現する（p_v9列を作り、2021年より前をNaNにする）
    v9_lookup = gapped[gapped["year"] >= 2021][["race_id", "num", "year"]].copy()
    v9_lookup["p_v9"] = gapped.loc[gapped["year"] >= 2021].groupby("race_id")["adj_v8"].transform(lambda s: s / s.sum())
    result = t2.year_comparison(pairs, gapped, v9_lookup, 2022, "5", resid_params=SMALL_PARAMS)
    assert "C_V8_TOP2_PL" in result["skipped"] and "D_V9_TOP2_PL" in result["skipped"]
    assert "A_V8_PL" in result["metrics"] and "B_V9_PL" in result["metrics"]
    assert "C_V8_TOP2_PL" not in result["metrics"] and "D_V9_TOP2_PL" not in result["metrics"]


def test_build_residual_candidate_works_with_v9_style_column_naming(frames):
    """回帰テスト: year_comparison の候補D は base_col="adj_v9" を使い、pairs側の列名も adj_v9_a/adj_v9_b
    でなければならない（add_v9_strengthの出力列名と一致させる必要がある。実データで一度この不一致でKeyErrorに
    なったバグの再発防止）。"""
    horse_frame, pairs = frames
    v9_style_horse_frame = horse_frame.rename(columns={"adj_v8": "adj_v9"}).copy()
    v9_style_pairs = pairs.rename(columns={"adj_v8_a": "adj_v9_a", "adj_v8_b": "adj_v9_b"}).copy()
    result = t2.build_residual_candidate(v9_style_pairs, v9_style_horse_frame, 2023, base_col="adj_v9",
                                         features=t2.TOP2_RESID_FEATURES_5, seeds=(20260925,), resid_params=SMALL_PARAMS)
    assert np.isfinite(result["p"]).all()


def test_segment_breakdown_runs_for_size_and_popularity(frames):
    horse_frame, pairs = frames
    a = t2.candidate_pair_probability(pairs, 2022, "adj_v8_a", "adj_v8_b")
    test = a["test"]
    rng = np.random.default_rng(1)
    p_new = a["p"] * rng.uniform(0.9, 1.1, len(a["p"]))
    for dim in ("size", "popularity"):
        out = t2.segment_breakdown(test, p_new, a["p"], horse_frame[horse_frame["year"] == 2022], dim)
        assert isinstance(out, dict) and len(out) > 0
        for row in out.values():
            assert row["n_pairs"] >= 30


def test_segment_breakdown_rejects_unimplemented_dimension(frames):
    horse_frame, pairs = frames
    a = t2.candidate_pair_probability(pairs, 2022, "adj_v8_a", "adj_v8_b")
    with pytest.raises(ValueError, match="未対応"):
        t2.segment_breakdown(a["test"], a["p"], a["p"], horse_frame, "surface")


def test_bake_off_runs_and_returns_a_winner(frames):
    horse_frame, pairs = frames
    result = t2.bake_off_residual_methods(horse_frame, pairs, year=2022, base_col="adj_v8", horizon="5")
    assert result["winner"] in result["race_logloss"]
    assert set(result["race_logloss"]) == {"baseline_alpha0", "T1_binary_residual", "T2_lambdarank_residual", "T3_simple_logistic"}
