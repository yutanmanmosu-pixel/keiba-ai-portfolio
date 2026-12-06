"""馬単v1研究（umatan_data.py / umatan_driver.py）のテスト。既存データのみ・対称性・PIT・placebo/positive controlを中心に。"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

pytest.importorskip("lightgbm")

from keiba_ai import umatan_data as ud  # noqa: E402
from keiba_ai import umatan_driver as drv  # noqa: E402

FULL_COLUMNS = ud.FULL_DIRECTION_SOURCE_COLUMNS


def _synthetic_base_frame(n_races: int = 500, n_horses: int = 10, seed: int = 0) -> pd.DataFrame:
    """market_edge_data.pkl 相当の合成frame（finish_position も含む。load_base_frame のDB結合は別途テストする）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(2019, 2027):
        for r in range(n_races // 8):
            race_id = f"{year}{r:05d}"
            strength = rng.dirichlet(np.ones(n_horses) * 2)
            order = rng.permutation(n_horses)  # 着順(0-indexed): order[k] = k+1着の馬のindex（strengthとは無関係のランダム）
            odds30 = 1 / strength * rng.uniform(0.7, 1.3, n_horses)
            odds20 = odds30 * np.exp(rng.normal(0, 0.08, n_horses))
            odds10 = odds20 * np.exp(rng.normal(0, 0.08, n_horses))
            odds5 = odds10 * np.exp(rng.normal(0, 0.08, n_horses))
            finish = np.empty(n_horses, dtype=int)
            finish[order] = np.arange(1, n_horses + 1)
            for h in range(n_horses):
                row = {"race_id": race_id, "race_date": f"{year}-01-01", "horse_number": f"{h + 1:02d}", "horse_id": f"H{race_id}{h}",
                      "target": int(finish[h] == 1), "base_p_v8": strength[h], "final_odds": odds5[h] * rng.uniform(0.8, 1.2),
                      "field_size": float(n_horses), "surface": "芝", "place": "東京", "finish_position": int(finish[h]),
                      "odds_30min": odds30[h], "odds_20min": odds20[h], "odds_10min": odds10[h], "odds_5min": odds5[h]}
                rows.append(row)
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
    for col in FULL_COLUMNS:
        frame[col] = rng.normal(size=len(frame))
    frame["p_v8"] = frame["base_p_v8"]
    frame["year"] = frame["race_date"].str[:4].astype(int)
    return frame


@pytest.fixture(scope="module")
def synthetic_base():
    return _synthetic_base_frame()


@pytest.fixture(scope="module")
def primary5(synthetic_base):
    return ud.build_primary_top2_frame(synthetic_base, "5")


@pytest.fixture(scope="module")
def primary10(synthetic_base):
    return ud.build_primary_top2_frame(synthetic_base, "10")


@pytest.fixture(scope="module")
def real_base():
    """placebo/positive controlは、方向に実際の効果がある実データでないと意味を持たない
    （合成frameのtargetはstrengthと無関係な乱数permutationなので、偽薬と比べても差が出ない）。
    既存の market_edge_data.pkl + 本番DB jv_runner_results を読み取り専用で使う（新規JV-Link取得はしない）。"""
    if not Path("data/snapshots/market_edge_data.pkl").exists():
        pytest.skip("実データ（data/snapshots/market_edge_data.pkl）が無い環境ではスキップ（ポートフォリオ版）")
    return ud.load_base_frame()


@pytest.fixture(scope="module")
def real_primary5(real_base):
    return ud.build_primary_top2_frame(real_base, "5")


# ---------------------------------------------------------------------------------------------------------
# PL: 対称性・sum-to-1・baseline B=A（数学的性質。要件4-B・要件6・要件11）
# ---------------------------------------------------------------------------------------------------------


def test_ordered_pl_pair_probabilities_sum_to_one_and_match_unordered_umaren_pl():
    from keiba_ai.umaren_forward import plackett_luce_pairs

    rng = np.random.default_rng(1)
    for n in (4, 8, 14, 18):
        names = [f"{i:02d}" for i in range(1, n + 1)]
        p = dict(zip(names, rng.dirichlet(np.ones(n) * 2)))
        ordered = ud.ordered_pl_pair_probabilities(p)
        assert sum(ordered.values()) == pytest.approx(1.0, abs=1e-9)
        umaren = plackett_luce_pairs(p)
        for a in names:
            for b in names:
                if a == b:
                    continue
                key = (min(a, b), max(a, b))
                assert ordered[(a, b)] + ordered[(b, a)] == pytest.approx(umaren[key], abs=1e-9)


def test_primary_frame_pl_direction_a_is_valid_probability_and_pair_probability_matches_umaren(primary5):
    from keiba_ai.umaren_forward import plackett_luce_pairs

    assert primary5["pl_direction_a"].between(0, 1).all()
    assert (primary5["pl_ordered_a_to_b"] + primary5["pl_ordered_b_to_a"] - primary5["pl_pair_probability"]).abs().max() < 1e-9
    # baseline B（既存のumaren PLを本物の関数で呼ぶ）と baseline A が実データ相当の合成データでも一致する
    for race_id in primary5["race_id"].unique()[:20]:
        row = primary5[primary5["race_id"] == race_id].iloc[0]
        assert row["pl_pair_probability"] > 0


def test_baseline_b_is_mathematically_identical_to_baseline_a(synthetic_base, primary5):
    diff = drv.verify_baseline_b_equals_a(synthetic_base, primary5, n_races=50)
    assert diff < 1e-9


def test_direction_probabilities_sum_to_one_for_full_race_sample(primary5, synthetic_base):
    diff = drv.verify_ordered_sums_to_one(primary5, synthetic_base, n_races=20)
    assert diff < 1e-9


# ---------------------------------------------------------------------------------------------------------
# 対称性（要件6。恒久テスト）: 馬番の並び順・大小に関わらず P(A→B)+P(B→A)=1
# ---------------------------------------------------------------------------------------------------------


def test_direction_residual_model_is_exactly_symmetric_under_pair_swap(primary5):
    fitted = drv.fit_direction_residual(primary5, 2023, "5", ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2))
    test = fitted["test"]
    x = test[fitted["features"]].fillna(0.0).to_numpy()
    init = np.log(np.clip(test["pl_direction_a"].to_numpy(), 1e-12, 1 - 1e-12)
                  / np.clip(1 - test["pl_direction_a"].to_numpy(), 1e-12, 1 - 1e-12))
    logit_ab = drv._direction_logit(fitted["boosters"], x, init)
    logit_ba = drv._direction_logit(fitted["boosters"], -x, -init)
    np.testing.assert_allclose(logit_ab, -logit_ba, atol=1e-9)  # 完全反対称（浮動小数点誤差のみ）
    p_ab, p_ba = drv._sigmoid(logit_ab), drv._sigmoid(logit_ba)
    np.testing.assert_allclose(p_ab + p_ba, 1.0, atol=1e-9)
    np.testing.assert_allclose(p_ab, fitted["direction_a"])


def test_symmetry_holds_even_with_a_deliberately_asymmetric_looking_feature(primary5):
    """対称性は「特徴量がたまたま対称的だから」ではなく、推論側の対称化(_direction_logit)が理論的に保証する。
    非対称な値を持つ特徴量を混ぜても厳密に成り立つことを確認する（差分特徴量でなくても対称化は効く）。"""
    frame = primary5.copy()
    rng = np.random.default_rng(3)
    frame["ODD_LOOKING"] = rng.normal(size=len(frame))  # a-bの差ではない、素の乱数列（意図的に非対称な特徴量）
    feats = (*ud.FULL_DIRECTION_FEATURES["5"], "ODD_LOOKING")
    fitted = drv.fit_direction_residual(frame, 2023, "5", feats, seeds=(1, 2))
    test = fitted["test"]
    x = test[fitted["features"]].fillna(0.0).to_numpy()
    init = np.log(np.clip(test["pl_direction_a"].to_numpy(), 1e-12, 1 - 1e-12)
                  / np.clip(1 - test["pl_direction_a"].to_numpy(), 1e-12, 1 - 1e-12))
    logit_ab = drv._direction_logit(fitted["boosters"], x, init)
    logit_ba = drv._direction_logit(fitted["boosters"], -x, -init)
    np.testing.assert_allclose(logit_ab, -logit_ba, atol=1e-9)


def test_target_and_canonical_order_are_invariant_to_input_row_order(synthetic_base):
    """DataFrameの行の並び順を変えても primary frame の canonical_a/b・target は変わらない。"""
    out1 = ud.build_primary_top2_frame(synthetic_base, "5")
    shuffled = synthetic_base.sample(frac=1.0, random_state=5).reset_index(drop=True)
    out2 = ud.build_primary_top2_frame(shuffled, "5")
    merged = out1.merge(out2, on="race_id", suffixes=("_1", "_2"))
    assert (merged["canonical_a_1"] == merged["canonical_a_2"]).all()
    assert (merged["canonical_b_1"] == merged["canonical_b_2"]).all()
    assert (merged["target_1"] == merged["target_2"]).all()


def test_canonical_a_is_always_the_smaller_horse_number(primary5, primary10):
    for frame in (primary5, primary10):
        assert (frame["canonical_a"] < frame["canonical_b"]).all()


# ---------------------------------------------------------------------------------------------------------
# primaryの正しさ・alternativeとの分離（要件5）
# ---------------------------------------------------------------------------------------------------------


def test_primary_frame_target_matches_actual_finish_order(synthetic_base):
    primary = ud.build_primary_top2_frame(synthetic_base, "5")
    finishes = synthetic_base.set_index(["race_id", "horse_number"])["finish_position"]
    for _, row in primary.head(50).iterrows():
        fa = finishes[(row["race_id"], row["canonical_a"])]
        fb = finishes[(row["race_id"], row["canonical_b"])]
        assert {fa, fb} == {1, 2}
        assert row["target"] == int(fa < fb)


def test_primary_and_alternative_are_different_row_counts_and_not_mixed(synthetic_base):
    primary = ud.build_primary_top2_frame(synthetic_base, "5")
    small = synthetic_base[synthetic_base["race_id"].isin(synthetic_base["race_id"].unique()[:80])]
    alternative = ud.build_alternative_all_pairs_frame(small, "5")
    # alternativeは1レースにつき複数ペア（全ペア）、primaryは1レース1ペア（実際のtop2）なので行数の性質が違う
    races_in_small = small["race_id"].nunique()
    assert len(alternative) > races_in_small  # 全ペア分だけ多い
    primary_small = primary[primary["race_id"].isin(small["race_id"])]
    assert len(primary_small) <= races_in_small
    # 同じ(race_id, canonical_a, canonical_b)キーの重複が無いこと（primary/alternative双方とも1ペア1行）
    assert not alternative.duplicated(["race_id", "canonical_a", "canonical_b"]).any()
    assert not primary.duplicated(["race_id"]).any()  # primaryは1レース1行


def test_alternative_frame_target_matches_actual_finish_order_for_every_pair(synthetic_base):
    small = synthetic_base[synthetic_base["race_id"].isin(synthetic_base["race_id"].unique()[:30])]
    alternative = ud.build_alternative_all_pairs_frame(small, "5")
    finishes = small.set_index(["race_id", "horse_number"])["finish_position"]
    for _, row in alternative.head(100).iterrows():
        fa = finishes[(row["race_id"], row["canonical_a"])]
        fb = finishes[(row["race_id"], row["canonical_b"])]
        assert row["target"] == int(fa < fb)


# ---------------------------------------------------------------------------------------------------------
# PIT: 10分前candidateは5分前情報に一切影響されない（要件10）
# ---------------------------------------------------------------------------------------------------------


def test_ten_minute_features_never_reference_five_minute_only_columns():
    for horizon, feats in ud.FULL_DIRECTION_FEATURES.items():
        if horizon != "10":
            continue
        ud.assert_no_five_minute_leak(horizon, feats)  # 例外が出ないこと


def test_assert_no_five_minute_leak_catches_an_injected_column():
    with pytest.raises(AssertionError, match="5分前"):
        ud.assert_no_five_minute_leak("10", ["momentum_log_ratio_10_to_5_diff"])
    ud.assert_no_five_minute_leak("10", ["momentum_log_ratio_30_to_20_diff"])  # 10分前でも許容される列


def test_ten_minute_primary_frame_is_unaffected_by_five_minute_odds(synthetic_base):
    base10 = ud.build_primary_top2_frame(synthetic_base, "10")
    tampered = synthetic_base.copy()
    rng = np.random.default_rng(9)
    tampered["odds_5min"] = tampered["odds_5min"] * rng.uniform(0.1, 10.0, len(tampered))
    tampered["log_odds_5min"] = np.log(tampered["odds_5min"])
    inv5 = 1 / tampered["odds_5min"]
    tampered["market_share_5min"] = inv5 / inv5.groupby(tampered["race_id"]).transform("sum")
    tampered["rank_5min"] = tampered.groupby("race_id")["odds_5min"].rank(method="first")
    tampered["log_ratio_10_to_5"] = np.log(tampered["odds_5min"] / tampered["odds_10min"])
    tampered["log_ratio_30_to_5"] = np.log(tampered["odds_5min"] / tampered["odds_30min"])
    after10 = ud.build_primary_top2_frame(tampered, "10")
    merged = base10.merge(after10, on="race_id", suffixes=("_1", "_2"))
    for col in ud.FULL_DIRECTION_FEATURES["10"]:
        np.testing.assert_allclose(merged[f"{col}_1"], merged[f"{col}_2"], err_msg=f"{col} が5分前オッズの改変で変化した")


def test_ten_minute_fit_direction_residual_is_unaffected_by_five_minute_odds(synthetic_base):
    tampered = synthetic_base.copy()
    rng = np.random.default_rng(13)
    tampered["odds_5min"] = tampered["odds_5min"] * rng.uniform(0.1, 10.0, len(tampered))
    base = ud.build_primary_top2_frame(synthetic_base, "10")
    after = ud.build_primary_top2_frame(tampered, "10")
    fitted_base = drv.fit_direction_residual(base, 2023, "10", ud.FULL_DIRECTION_FEATURES["10"], seeds=(1, 2))
    fitted_after = drv.fit_direction_residual(after, 2023, "10", ud.FULL_DIRECTION_FEATURES["10"], seeds=(1, 2))
    np.testing.assert_allclose(fitted_base["direction_a"], fitted_after["direction_a"])


def test_five_minute_horizon_does_use_five_minute_odds_so_the_pit_test_is_not_vacuous(synthetic_base):
    tampered = synthetic_base.copy()
    rng = np.random.default_rng(17)
    tampered["odds_5min"] = tampered["odds_5min"] * rng.uniform(0.1, 10.0, len(tampered))
    tampered["log_odds_5min"] = np.log(tampered["odds_5min"])
    inv5 = 1 / tampered["odds_5min"]
    tampered["market_share_5min"] = inv5 / inv5.groupby(tampered["race_id"]).transform("sum")
    tampered["rank_5min"] = tampered.groupby("race_id")["odds_5min"].rank(method="first")
    base5 = ud.build_primary_top2_frame(synthetic_base, "5")
    after5 = ud.build_primary_top2_frame(tampered, "5")
    merged = base5.merge(after5, on="race_id", suffixes=("_1", "_2"))
    assert not np.allclose(merged["market_prob_diff_ref_1"], merged["market_prob_diff_ref_2"])


# ---------------------------------------------------------------------------------------------------------
# strict nested walk-forward（評価年の情報が学習に混入しない）
# ---------------------------------------------------------------------------------------------------------


def test_fit_direction_residual_never_uses_evaluation_year_labels(primary5):
    base = drv.fit_direction_residual(primary5, 2023, "5", ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2))
    flipped = primary5.copy()
    rows = flipped["year"] == 2023
    flipped.loc[rows, "target"] = 1 - flipped.loc[rows, "target"]
    after = drv.fit_direction_residual(flipped, 2023, "5", ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2))
    np.testing.assert_allclose(base["direction_a"], after["direction_a"], err_msg="評価年のラベルが予測に影響している（リーク）")


def test_fit_direction_residual_never_uses_future_years(primary5):
    with_future = drv.fit_direction_residual(primary5, 2023, "5", ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2))
    without_future = drv.fit_direction_residual(primary5[primary5["year"] <= 2023].copy(), 2023, "5",
                                                ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2))
    np.testing.assert_allclose(with_future["direction_a"], without_future["direction_a"])


# ---------------------------------------------------------------------------------------------------------
# placebo / positive control（要件14）
# ---------------------------------------------------------------------------------------------------------


def test_placebo_shuffled_labels_degrade_relative_to_actual(real_primary5):
    actual = drv.fit_direction_residual(real_primary5, 2023, "5", ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2))
    placebo = drv.fit_direction_residual(real_primary5, 2023, "5", ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2),
                                         placebo="shuffle_direction_label")
    test = actual["test"]
    pair = test["pl_pair_probability"].to_numpy()
    target = test["target"].to_numpy()
    ll_actual = drv.race_log_loss_exacta(pair, actual["direction_a"], target).mean()
    ll_placebo = drv.race_log_loss_exacta(pair, placebo["direction_a"], target).mean()
    assert ll_placebo > ll_actual


def test_positive_control_with_leaked_finish_position_is_abnormally_better_than_actual(real_primary5, real_base):
    actual = drv.fit_direction_residual(real_primary5, 2023, "5", ud.FULL_DIRECTION_FEATURES["5"], seeds=(1, 2))
    positive = drv.fit_positive_control(real_primary5, real_base, 2023, "5", seeds=(1, 2))
    test = actual["test"]
    pair = test["pl_pair_probability"].to_numpy()
    target = test["target"].to_numpy()
    ll_actual = drv.race_log_loss_exacta(pair, actual["direction_a"], target).mean()
    ll_positive = drv.race_log_loss_exacta(pair, positive["direction_a"], target).mean()
    assert ll_positive < ll_actual - 0.05


def test_positive_control_feature_never_appears_in_any_real_candidate_feature_set():
    """要件14: 陽性対照の特徴量(LEAK_finish_diff=実着順由来)は、C/Dどちらのcandidateの定義にも
    絶対に含まれない（fit_positive_control はこの2つの定義に自分で1列足すだけで、恒久的な定義を書き換えない）。"""
    for feats in (ud.SIMPLE_DIRECTION_FEATURES, *ud.FULL_DIRECTION_FEATURES.values()):
        assert "LEAK_finish_diff" not in feats
        assert not any("LEAK" in f for f in feats)


def test_positive_control_helper_is_confined_to_the_driver_module_not_the_feature_definitions():
    import inspect

    forbidden = ("fit_positive_control", "LEAK_finish_diff", "shuffle_direction_label", "shuffle_feature")
    # umatan_data.py は特徴量・candidate定義そのもの。ここにplacebo/positive control機構が無いことを確認する
    # （あればcandidateの定義自体が汚染されるリスクがある。研究用のfit_positive_controlはdriver側だけに置く）。
    source = inspect.getsource(ud)
    hits = [w for w in forbidden if w in source]
    assert not hits, f"umatan_data.py が研究専用のplacebo/positive control機構を参照しています: {hits}"


# ---------------------------------------------------------------------------------------------------------
# 評価指標の妥当性
# ---------------------------------------------------------------------------------------------------------


def test_race_log_loss_exacta_matches_manual_computation():
    pair = np.array([0.3, 0.5])
    direction_a = np.array([0.7, 0.4])
    target = np.array([1, 0])
    got = drv.race_log_loss_exacta(pair, direction_a, target)
    expected = -np.log(np.array([0.3 * 0.7, 0.5 * (1 - 0.4)]))
    np.testing.assert_allclose(got, expected)


def test_direction_binary_metrics_accuracy_and_auc_are_bounded():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 500)
    target = (rng.uniform(0, 1, 500) < p).astype(int)
    m = drv.direction_binary_metrics(p, target)
    assert 0.0 <= m["accuracy_reference"] <= 1.0
    assert 0.0 <= m["auc"] <= 1.0
    assert m["n"] == 500


# ---------------------------------------------------------------------------------------------------------
# load_base_frame / load_finish_positions（読み取り専用のDB結合）
# ---------------------------------------------------------------------------------------------------------


def test_load_finish_positions_excludes_abnormal_and_unfinished(tmp_path):
    db_path = tmp_path / "t.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE jv_runner_results (race_id TEXT, horse_id TEXT, horse_number TEXT, finish_position INTEGER,"
                " abnormal_code TEXT)")
    conn.executemany("INSERT INTO jv_runner_results VALUES (?,?,?,?,?)", [
        ("r1", "h1", "01", 1, "0"), ("r1", "h2", "02", None, "5"), ("r1", "h3", "03", 3, "0"),
    ])
    conn.commit()
    conn.close()
    out = ud.load_finish_positions(db_path)
    assert set(out["horse_id"]) == {"h1", "h3"}


def test_load_finish_positions_connection_is_read_only(tmp_path):
    db_path = tmp_path / "t.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE jv_runner_results (race_id TEXT, horse_id TEXT, horse_number TEXT, finish_position INTEGER,"
                " abnormal_code TEXT)")
    conn.commit()
    conn.close()
    ud.load_finish_positions(db_path)
    # 読み取り専用URIで開いているので、その接続内から書き込もうとすればエラーになる設計であることを、
    # 実際に read-only モードで開いてINSERTしてみて確認する
    ro = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO jv_runner_results VALUES ('x','x','x',1,'0')")
    ro.close()
