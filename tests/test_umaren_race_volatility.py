"""umaren_race_volatility.py のテスト。合成データで、条件定義・レース単位指標・PIT（chaos score / preset が評価年自身の
結果を使わない）・GLOBAL vs PRESET の配管を確認する。本物のデータは使わない。"""
from __future__ import annotations

import inspect
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")   # umaren_v3_30x -> umaren_odds_model が lightgbm を要求する
pytest.importorskip("sklearn")

from keiba_ai import umaren_race_volatility as rv  # noqa: E402

TRACK_CODES = list(rv.JRA_PLACE_CODES.keys())


def _synthetic_world(seed: int = 5, years=(2019, 2020, 2021, 2022, 2023, 2024, 2025), races_per_year: int = 720,
                     inject: bool = True):
    """pairs / horses / finish の3表を整合するように作る。inject=True なら 小倉(10)×SHORT で払戻を大きくする。"""
    rng = np.random.default_rng(seed)
    pair_rows, horse_rows, finish_rows = [], [], []
    race_no = 0
    for year in years:
        for i in range(races_per_year):
            race_no += 1
            month = 1 + (i * 12) // races_per_year
            day = 1 + (i % 27)
            race_date = f"{year}-{month:02d}-{day:02d}"
            race_id = f"{race_date.replace('-', '')}{race_no:06d}"
            place = TRACK_CODES[i % len(TRACK_CODES)]
            distance = int(rng.choice([1200, 1400, 1600, 1800, 2000, 2400]))
            surface = "芝" if rng.uniform() < 0.5 else "ダート"
            race_class = str(rng.choice(["未勝利", "1勝クラス", "2勝クラス", "オープン/G3"]))
            n = int(rng.choice([8, 12, 16]))
            strength = rng.lognormal(0, 0.7, n)
            p = strength / strength.sum()
            rank = (-p).argsort().argsort() + 1   # 5分前人気（強い順）
            volatile = inject and place == "10" and distance <= 1400
            noise_scale = 3.0 if volatile else 0.5
            order = np.argsort(-(np.log(p) + rng.gumbel(size=n) * noise_scale))
            finish = np.empty(n, dtype=int)
            finish[order] = np.arange(1, n + 1)
            nums = np.arange(1, n + 1)
            for k in range(n):
                horse_rows.append({"race_id": race_id, "race_date": race_date, "place_code": place, "distance_m": distance,
                                   "surface": surface, "race_class": race_class, "horse_number": f"{nums[k]:02d}", "rank_5min": float(rank[k])})
                finish_rows.append({"race_id": race_id, "num": int(nums[k]), "finish_position": int(finish[k])})
            combos = list(combinations(range(n), 2))
            q = np.array([p[a] * p[b] for a, b in combos])
            q = q / q.sum()
            um_rank = (-q).argsort().argsort() + 1
            top2 = set(np.where(finish <= 2)[0].tolist())
            for j, (a, b) in enumerate(combos):
                hit = int(a in top2 and b in top2)
                odds_final = float(0.775 / q[j])
                pair_rows.append({"race_id": race_id, "a": int(nums[a]), "b": int(nums[b]), "year": year, "hit": hit,
                                  "odds_final": odds_final, "odds5": odds_final, "um_rank_in_race": float(um_rank[j]), "pop5": float(um_rank[j]),
                                  "q_um": float(q[j]), "field_size_real": len(combos), "n_horses": float(n)})
    return pd.DataFrame(pair_rows), pd.DataFrame(horse_rows), pd.DataFrame(finish_rows)


@pytest.fixture(scope="module")
def world():
    pairs, horses, finish = _synthetic_world()
    return pairs, horses, finish, rv.build_race_frame(pairs, horses, finish)


# ---------------------------------------------------------------------------------------------------------
# 条件定義（事前固定）
# ---------------------------------------------------------------------------------------------------------


def test_distance_buckets_are_fixed_boundaries():
    assert [rv.distance_bucket(d) for d in (1000, 1400, 1500, 1800, 1900, 2200, 2300, 3600)] == \
        ["SHORT", "SHORT", "MILE", "MILE", "MIDDLE", "MIDDLE", "LONG", "LONG"]


def test_summer_window_is_last_saturday_of_june_to_sunday_after_last_saturday_of_august():
    assert rv.summer_window(2024) == (rv.date(2024, 6, 29), rv.date(2024, 9, 1))
    assert rv.summer_window(2023) == (rv.date(2023, 6, 24), rv.date(2023, 8, 27))
    assert rv.is_summer("2024-06-29") and not rv.is_summer("2024-06-28")
    assert rv.is_summer("2024-09-01") and not rv.is_summer("2024-09-02")


def test_season_bucket_is_coarse_and_summer_overrides_month():
    assert rv.season_bucket("2024-07-15") == "SUMMER"
    assert rv.season_bucket("2024-06-20") == "Mar-Jun"
    assert {rv.season_bucket(d) for d in ("2024-01-05", "2024-04-01", "2024-10-10", "2024-12-28")} == {"Jan-Feb", "Mar-Jun", "Sep-Nov", "Dec"}


def test_class_group_collapses_to_six_groups():
    assert {rv.class_group(c) for c in ("未勝利", "1勝クラス", "3勝クラス", "オープン", "オープン/リステッド", "オープン/G3",
                                        "オープン/G2", "オープン/G1")} <= set(rv.CLASS_GROUPS)


def test_preset_caps_and_interactions_are_prefixed():
    assert rv.PRESET_CAPS == {"HARD": 24.0, "NORMAL": 30.0, "VOLATILE": 36.0}
    assert len(rv.PRESET_CAPS) <= 3
    assert len(rv.NAMED_INTERACTIONS) == 5


# ---------------------------------------------------------------------------------------------------------
# レース単位フレーム
# ---------------------------------------------------------------------------------------------------------


def test_race_frame_one_row_per_race_with_expected_columns(world):
    pairs, _, _, race = world
    assert race["race_id"].is_unique
    assert len(race) == pairs["race_id"].nunique()
    for col in ("track", "distance_bucket", "size_bucket", "class_group", "summer", "season", "payout_yen", "log_payout",
                "fav1_win", "fav1_top2", "top2pop_in_top2", "top3_only_pair", "hit_pair_pop_sum", "hit_pair_market_rank",
                "entropy", "top1_concentration", "top3_concentration", "high_5000", "high_10000", "high_30000"):
        assert col in race.columns
    assert set(race["track"].unique()) <= set(rv.TRACKS)


def test_favorite_metrics_on_hand_made_race():
    g = pd.DataFrame({"rank_5min": [1.0, 2.0, 3.0, 4.0], "finish_position": [2, 5, 1, 3]})
    m = rv._favorite_metrics(g)
    assert m["fav1_win"] == 0.0 and m["fav1_top2"] == 1.0
    assert m["top2pop_in_top2"] == 1.0            # 1番人気が2着
    assert m["top3_only_pair"] == 1.0             # 的中pair = 人気1,3 -> {1,2,3}内
    assert m["winner_pop"] == 3.0 and m["second_pop"] == 1.0 and m["hit_pair_pop_sum"] == 4.0


def test_payout_matches_hit_pair_final_odds(world):
    pairs, _, _, race = world
    hit = pairs[pairs["hit"] == 1].groupby("race_id")["odds_final"].mean() * 100
    merged = race.set_index("race_id")["payout_yen"]
    np.testing.assert_allclose(merged.loc[hit.index].to_numpy(), hit.to_numpy())


# ---------------------------------------------------------------------------------------------------------
# STAGE 1: 仕込んだ効果を検出できる / 仕込みが無ければ検出しない
# ---------------------------------------------------------------------------------------------------------


def test_year_consistency_detects_injected_kokura_short_effect(world, monkeypatch):
    _, _, _, race = world
    monkeypatch.setattr(rv, "MIN_RACES_PER_YEAR", 15)   # 合成データは本物より薄い（本物は小倉SHORTだけで年80件前後）
    res = rv.year_consistency(race, rv.interaction_masks(race), (2022, 2023, 2024), draws=300)
    key = "SHORT×小倉"
    assert res[key]["consistent_sign_all_years"] and res[key]["direction"] == "荒れる"
    assert res[key]["pooled_ci_excludes_zero"]


def test_year_consistency_finds_nothing_without_injection():
    pairs, horses, finish = _synthetic_world(seed=9, inject=False)
    race = rv.build_race_frame(pairs, horses, finish)
    res = rv.year_consistency(race, rv.interaction_masks(race), (2022, 2023, 2024), draws=300)
    flagged = [k for k, v in res.items() if v["consistent_sign_all_years"] and v["pooled_ci_excludes_zero"]]
    assert len(flagged) <= 1     # 偶然の1件までは許容（5組合せ×3年の多重比較）


def test_regression_coefficient_for_injected_interaction_is_positive(world):
    _, _, _, race = world
    fit = rv.fit_volatility_regression(race[race["year"].isin((2022, 2023, 2024))])
    assert fit["coef"]["int:SHORT×小倉"] > 0.2


def test_design_matrix_never_uses_result_columns():
    source = inspect.getsource(rv.design_matrix)
    for forbidden in ("payout", "finish", "fav1", "hit_pair", "entropy", "log_payout"):
        assert forbidden not in source, forbidden


# ---------------------------------------------------------------------------------------------------------
# chaos score / preset の PIT
# ---------------------------------------------------------------------------------------------------------


def test_chaos_score_for_year_unaffected_by_that_years_results(world):
    _, _, _, race = world
    base = rv.chaos_score_walk_forward(race, (2023,))
    tampered = race.copy()
    mask = tampered["year"] == 2023
    rng = np.random.default_rng(3)
    tampered.loc[mask, "payout_yen"] = rng.uniform(200, 200000, int(mask.sum()))
    tampered.loc[mask, "log_payout"] = np.log(tampered.loc[mask, "payout_yen"])
    tampered.loc[mask, "fav1_win"] = rng.integers(0, 2, int(mask.sum()))
    after = rv.chaos_score_walk_forward(tampered, (2023,))
    np.testing.assert_allclose(base["chaos_score"].to_numpy(), after["chaos_score"].to_numpy())
    assert base["preset"].tolist() == after["preset"].tolist()
    assert base["chaos_cut_lo"].iloc[0] == after["chaos_cut_lo"].iloc[0]


def test_chaos_score_does_depend_on_prior_years(world):
    _, _, _, race = world
    base = rv.chaos_score_walk_forward(race, (2023,))
    tampered = race.copy()
    mask = tampered["year"] < 2023
    tampered.loc[mask, "log_payout"] = np.random.default_rng(4).normal(8, 1, int(mask.sum()))
    after = rv.chaos_score_walk_forward(tampered, (2023,))
    assert not np.allclose(base["chaos_score"].to_numpy(), after["chaos_score"].to_numpy())


def test_chaos_score_oos_ranks_injected_cell_as_volatile(world):
    _, _, _, race = world
    scored = rv.chaos_score_walk_forward(race, (2022, 2023, 2024))
    cell = scored[(scored["track"] == "小倉") & (scored["distance_bucket"] == "SHORT")]
    # 合成データでは頭数(8/12/16)が払戻を強く動かすため、セル内が全部VOLATILEにはならない。
    # 「セルがVOLATILEに濃縮されている」（全体の1/3よりはっきり多い）ことを確認する。
    share = (cell["preset"] == "VOLATILE").mean()
    assert share > 0.5 and share > (scored["preset"] == "VOLATILE").mean() + 0.2
    oos = rv.chaos_score_oos_evaluation(scored, (2022, 2023, 2024))
    assert all(oos[str(y)]["by_preset"]["VOLATILE"]["races"] > 0 for y in (2022, 2023, 2024))


def test_chaos_score_walk_forward_refuses_empty_training():
    pairs, horses, finish = _synthetic_world(seed=1, years=(2019, 2020))
    race = rv.build_race_frame(pairs, horses, finish)
    with pytest.raises(AssertionError):
        rv.chaos_score_walk_forward(race, (2019,))


# ---------------------------------------------------------------------------------------------------------
# STAGE 1 gate の機械判定
# ---------------------------------------------------------------------------------------------------------


def _fake_gate_inputs(passing: bool):
    cons = {"track=小倉": {"consistent_sign_all_years": passing, "pooled_ci_excludes_zero": passing}}
    reg_c = {"track=小倉": {"consistent_sign": passing}}
    reg_b = {"track=小倉": {"lo": 0.1 if passing else -0.1, "hi": 0.3}}
    oos = {str(y): {"monotonic_log_payout_HARD_lt_NORMAL_lt_VOLATILE": passing} for y in (2022, 2023, 2024)}
    return cons, reg_c, reg_b, oos


def test_stage1_gate_passes_only_when_all_conditions_hold():
    assert rv.stage1_gate(*_fake_gate_inputs(True))["proceed_to_stage2"]
    assert not rv.stage1_gate(*_fake_gate_inputs(False))["proceed_to_stage2"]
    cons, reg_c, reg_b, oos = _fake_gate_inputs(True)
    oos["2024"]["monotonic_log_payout_HARD_lt_NORMAL_lt_VOLATILE"] = False   # 1年でも単調でなければ進まない
    assert not rv.stage1_gate(cons, reg_c, reg_b, oos)["proceed_to_stage2"]


# ---------------------------------------------------------------------------------------------------------
# STAGE 2: preset選定・指標・paired bootstrap
# ---------------------------------------------------------------------------------------------------------


def _toy_v3_frame(seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(120):
        race_id = f"2023{r:06d}"
        for k in range(6):
            odds = float(rng.uniform(5, 60))
            p = float(rng.uniform(0.01, 0.12))
            rows.append({"race_id": race_id, "a": k + 1, "b": k + 2, "predicted_final_odds": odds, "ev_projected": p * odds,
                         "ev_current": p * odds, "pair_probability": p, "odds5": odds, "odds_final": odds * rng.uniform(0.7, 1.3),
                         "hit": int(k == r % 6 and rng.uniform() < 0.3), "year_eval": 2023})
    return pd.DataFrame(rows)


def test_select_with_presets_applies_cap_per_race_and_ignores_results():
    frame = _toy_v3_frame()
    races = frame["race_id"].unique()
    preset = pd.Series(np.where(np.arange(len(races)) % 3 == 0, "HARD", np.where(np.arange(len(races)) % 3 == 1, "NORMAL", "VOLATILE")), index=races)
    sel = rv.select_with_presets(frame, preset)
    cap_of = sel["race_id"].map(preset).map(rv.PRESET_CAPS)
    assert (sel["predicted_final_odds"] <= cap_of).all()
    assert (sel["ev_projected"] >= 1.0).all()
    assert sel.groupby("race_id").size().max() <= rv.MAX_POINTS
    tampered = frame.copy()
    tampered["hit"] = 1 - tampered["hit"]
    tampered["odds_final"] = tampered["odds_final"] * 7
    sel2 = rv.select_with_presets(tampered, preset)
    pd.testing.assert_frame_equal(sel[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True), sel2[["race_id", "a", "b", "ev_rank"]].reset_index(drop=True))


def test_select_with_presets_all_normal_equals_global():
    frame = _toy_v3_frame()
    races = frame["race_id"].unique()
    preset = pd.Series("NORMAL", index=races)
    sel = rv.select_with_presets(frame, preset).sort_values(["race_id", "a", "b"]).reset_index(drop=True)
    glob = rv.select_candidates(frame, **rv.GLOBAL_PARAMS).sort_values(["race_id", "a", "b"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(sel[["race_id", "a", "b"]], glob[["race_id", "a", "b"]])


def test_strategy_metrics_internal_consistency():
    frame = _toy_v3_frame()
    bets = rv.bets_from_selection(rv.select_candidates(frame, **rv.GLOBAL_PARAMS))
    race_year = frame.drop_duplicates("race_id").set_index("race_id")["year_eval"]
    m = rv.strategy_metrics(bets, frame["race_id"].unique(), race_year, draws=200)
    assert m["profit_yen"] == pytest.approx(m["stake_yen"] * (m["roi_pct"] / 100) - m["stake_yen"])
    assert 0 <= m["top1_payout_share"] <= m["top5_payout_share"] <= m["top10_payout_share"] <= 1.0 + 1e-9
    assert m["max_drawdown_yen"] >= 0 and m["roi_ci95"][0] <= m["roi_pct"] <= m["roi_ci95"][1]
    assert m["worst_year_roi_pct"] == pytest.approx(m["roi_pct"])   # 1年だけなので


def test_paired_roi_bootstrap_of_identical_bets_is_zero():
    frame = _toy_v3_frame()
    bets = rv.bets_from_selection(rv.select_candidates(frame, **rv.GLOBAL_PARAMS))
    d = rv.paired_roi_bootstrap(bets, bets, frame["race_id"].unique(), draws=300)
    assert d["mean"] == pytest.approx(0.0) and d["lo"] == pytest.approx(0.0) and d["hi"] == pytest.approx(0.0)


def test_compare_global_vs_preset_runs_and_reports_by_preset():
    frame = _toy_v3_frame()
    races = frame["race_id"].unique()
    scored = pd.DataFrame({"race_id": races, "preset": np.where(np.arange(len(races)) % 2 == 0, "HARD", "VOLATILE")})
    res = rv.compare_global_vs_preset({2023: frame}, scored, (2023,), draws=200, paired_draws=200)
    assert set(res["by_preset"]) == set(rv.PRESET_CAPS)
    assert res["GLOBAL"]["races"] == res["PRESET"]["races"] == len(races)
    assert res["races_without_preset_treated_as_NORMAL"] == 0
