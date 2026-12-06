"""馬連（O2 / HR）の解析と、馬連研究のリーク防止の中核をテストする。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")   # 画面用の環境（.venv-dashboard）には入っていない
pytest.importorskip("sklearn")

from keiba_ai.umaren_data import (OddsQuinella, QuinellaOdds, select_final_record,
                                  select_slot_records)
from keiba_ai.umaren_runner import (calibration_error, plackett_luce_pair, power_normalize, race_log_loss)

JST = timezone(timedelta(hours=9))
RACE_ID = "2022060405030102"










def record_at(hhmm: str, kubun: str = "1") -> OddsQuinella:
    announced = datetime.fromisoformat(f"2022-06-04T{hhmm}:00+09:00")
    return OddsQuinella(RACE_ID, kubun, "20220604", announced.isoformat(), "", "7", (QuinellaOdds(1, 2, 10.0, "ok", 1),))


def test_slot_selection_never_uses_announcements_after_the_slot():
    post = datetime(2022, 6, 4, 10, 35, tzinfo=JST)
    records = [record_at("09:50"), record_at("10:04"), record_at("10:06"), record_at("10:16"), record_at("10:26"),
               record_at("10:31"), record_at("10:36"), record_at("10:47", "4")]
    chosen = select_slot_records(records, post)
    for minute, record in chosen.items():
        assert datetime.fromisoformat(record.announced_at) <= post - timedelta(minutes=minute)
    assert chosen[5].announced_at.startswith("2022-06-04T10:26")     # 10:31 は発走5分前(10:30)より後、10:36（発走後）・確定も選ばれない
    assert chosen[30].announced_at.startswith("2022-06-04T10:04")
    assert all(r.data_kubun != "4" for r in chosen.values())
    assert select_final_record(records).data_kubun == "4"


def make_pairs(n_horses: int = 8, races: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(races):
        p = rng.dirichlet(np.ones(n_horses) * 2)
        for a in range(n_horses):
            for b in range(a + 1, n_horses):
                rows.append((f"R{r}", a + 1, b + 1, p[a], p[b]))
    return pd.DataFrame(rows, columns=["race_id", "a", "b", "pa", "pb"])


def test_plackett_luce_pair_probabilities_sum_to_one_and_are_order_free():
    pairs = make_pairs()
    race = pairs["race_id"].to_numpy()
    forward = plackett_luce_pair(pairs["pa"].to_numpy(), pairs["pb"].to_numpy(), race)
    swapped = plackett_luce_pair(pairs["pb"].to_numpy(), pairs["pa"].to_numpy(), race)
    np.testing.assert_allclose(forward, swapped)                       # (A,B) と (B,A) は同じ確率
    np.testing.assert_allclose(pd.Series(forward).groupby(race).sum(), 1.0)
    for gamma in (0.7, 1.2):
        tempered = plackett_luce_pair(pairs["pa"].to_numpy(), pairs["pb"].to_numpy(), race, gamma)
        np.testing.assert_allclose(pd.Series(tempered).groupby(race).sum(), 1.0)


def test_plackett_luce_matches_direct_enumeration():
    p = np.array([0.5, 0.3, 0.2])
    frame = pd.DataFrame({"race": ["x"] * 3, "a": [0, 0, 1], "b": [1, 2, 2]})
    got = plackett_luce_pair(p[frame["a"]], p[frame["b"]], frame["race"].to_numpy())
    expect_01 = 0.5 * 0.3 / 0.5 + 0.3 * 0.5 / 0.7            # P(0→1)+P(1→0)
    assert got[0] == pytest.approx(expect_01)


def test_power_normalize_sums_to_one_and_log_loss_of_uniform_is_log_pairs():
    pairs = make_pairs(6, 2)
    race = pairs["race_id"].to_numpy()
    p = power_normalize(race, np.random.default_rng(1).random(len(pairs)) + 0.1, 1.3)
    np.testing.assert_allclose(pd.Series(p).groupby(race).sum(), 1.0)
    hit = np.zeros(len(pairs))
    hit[[0, 15]] = 1                                                    # 各レース1組（15組ずつ）
    uniform = np.full(len(pairs), 1 / 15)
    np.testing.assert_allclose(race_log_loss(race, uniform, hit), np.log(15))


def test_calibration_error_zero_for_perfectly_calibrated_bins():
    p = np.repeat([0.1, 0.5], 100)
    hit = np.concatenate([np.r_[np.ones(10), np.zeros(90)], np.r_[np.ones(50), np.zeros(50)]])
    assert calibration_error(p, hit, bins=2) == pytest.approx(0.0)


# ---- strict nested walk-forward の不変条件（評価年のラベルは予測に影響してはいけない） ----------------------------------

from keiba_ai import umaren_runner as ur  # noqa: E402


def synthetic_study(years=(2019, 2020, 2021, 2022), races_per_year=70, n_horses=8, seed=0):
    rng = np.random.default_rng(seed)
    pair_rows, horse_rows = [], []
    for year in years:
        for r in range(races_per_year):
            rid = f"{year}{r:04d}0000000000"[:16]
            strength = rng.dirichlet(np.ones(n_horses) * 2)
            order = rng.permutation(n_horses)                       # 0 番目が1着、1 番目が2着
            for h in range(n_horses):
                horse_rows.append({"race_id": rid, "num": h + 1, "year": year, "top2": int(h in order[:2]), "lw": np.log(strength[h]),
                                   "lm": np.log(strength[h]), "edge": 0.0, "rank_5min": float(h), "field_size": n_horses,
                                   "p_v7_base": strength[h], "log_ratio_30_to_5": 0.0, "market_momentum_10_to_5": 0.0,
                                   "early_speed_style_score": 0.0, "expected_pace_score": 0.0, "pace_pressure": 0.0,
                                   "jockey_eb_win_rate_365d": 0.0, "trainer_win_rate_365d": 0.0})
            for a in range(n_horses):
                for b in range(a + 1, n_horses):
                    row = {"race_id": rid, "year": year, "a": a + 1, "b": b + 1, "hit": int({a, b} == set(order[:2])),
                           "odds5": 10.0 + rng.random() * 100, "odds_final": 50.0, "q_um": 1.0 / 28,
                           "base_p_v8_a": strength[a], "base_p_v8_b": strength[b], "p_mkt_a": strength[a], "p_mkt_b": strength[b],
                           "adj_v8_a": strength[a], "adj_v8_b": strength[b], "adj_v7_a": strength[a], "adj_v7_b": strength[b],
                           **{f"adj_seed{i}_{s}": strength[k] for i in range(5) for s, k in (("a", a), ("b", b))}}
                    for name in ur.PAIR_CORE + ur.PAIR_EXTENDED:
                        row.setdefault(name, rng.normal())
                    pair_rows.append(row)
    pairs = pd.DataFrame(pair_rows)
    pairs["race_code"] = pd.factorize(pairs["race_id"])[0]
    return pairs, pd.DataFrame(horse_rows)


def _predictions(pairs, horses, year):
    result = ur.run_year(pairs, horses, year, features=ur.PAIR_CORE, seeds=(1, 2))
    return result["probs"]


def test_evaluation_year_labels_never_change_the_predictions():
    pairs, horses = synthetic_study()
    base = _predictions(pairs, horses, 2022)
    flipped, flipped_horses = pairs.copy(), horses.copy()
    test_rows = flipped["year"] == 2022
    flipped.loc[test_rows, "hit"] = 1 - flipped.loc[test_rows, "hit"]
    flipped_horses.loc[flipped_horses["year"] == 2022, "top2"] = 1 - flipped_horses.loc[flipped_horses["year"] == 2022, "top2"]
    after = _predictions(flipped, flipped_horses, 2022)
    for name in ("C_pair_mean", "B_top2", "A_pl_v8adj"):
        np.testing.assert_allclose(base[name], after[name], err_msg=f"{name}: 評価年のラベルが予測に影響している（リーク）")


def test_earlier_years_labels_do_change_the_predictions_so_the_check_is_not_vacuous():
    pairs, horses = synthetic_study()
    base = _predictions(pairs, horses, 2022)
    changed, changed_horses = pairs.copy(), horses.copy()
    rows = changed["year"] == 2020
    changed.loc[rows, "hit"] = np.random.default_rng(5).permutation(changed.loc[rows, "hit"].to_numpy())
    changed_horses.loc[changed_horses["year"] == 2020, "top2"] = np.random.default_rng(6).permutation(
        changed_horses.loc[changed_horses["year"] == 2020, "top2"].to_numpy())
    after = _predictions(changed, changed_horses, 2022)
    assert not np.allclose(base["C_pair_mean"], after["C_pair_mean"])
    assert not np.allclose(base["B_top2"], after["B_top2"])


def test_later_years_never_change_the_predictions():
    pairs, horses = synthetic_study(years=(2019, 2020, 2021, 2022, 2023))
    with_future = _predictions(pairs, horses, 2022)
    without_future = _predictions(pairs[pairs["year"] <= 2022].copy(), horses[horses["year"] <= 2022].copy(), 2022)
    for name in ("C_pair_mean", "B_top2"):
        np.testing.assert_allclose(with_future[name], without_future[name])


def test_market_baseline_strategy_ranks_by_probability_not_by_constant_ev():
    pairs, _ = synthetic_study(years=(2022,), races_per_year=5)
    p = pairs["q_um"].to_numpy() * np.random.default_rng(3).uniform(0.5, 1.5, len(pairs))
    rank = ur.strategies(pairs, p, None, 5, rank_by_probability=True)
    assert "D_ev>=1.00" not in rank and rank["A_top1"]["bets"] == pairs["race_id"].nunique()
    everything = ur.strategies(pairs, p, None, 5, rank_by_probability=True, include_all_pairs=True)
    assert everything["Z_all_pairs(参考)"]["bets"] == len(pairs)


# ---- 5分前→確定オッズ予測（umaren_odds_model）の不変条件 -----------------------------------------------------------

from keiba_ai import umaren_odds_model as om  # noqa: E402


def drift_study(seed=0):
    pairs, _ = synthetic_study(years=(2019, 2020, 2021, 2022), races_per_year=80, seed=seed)
    rng = np.random.default_rng(seed + 1)
    pairs["odds_final"] = pairs["odds5"] * np.exp(rng.normal(0.0, 0.1, len(pairs)) + 0.05 * pairs["log_um"])
    return pairs


def test_odds_model_never_uses_evaluation_year_final_odds():
    pairs = drift_study()
    base = om.predict_ratios(pairs, 2022, seeds=(1,))["ratios"]
    changed = pairs.copy()
    rows = changed["year"] == 2022
    changed.loc[rows, "odds_final"] = changed.loc[rows, "odds_final"] * 3.0            # 評価年の確定オッズ（=答え）を大きく変える
    changed.loc[rows, "hit"] = 1 - changed.loc[rows, "hit"]
    after = om.predict_ratios(changed, 2022, seeds=(1,))["ratios"]
    for name in ("M0", "M1", "M2", "M3"):
        np.testing.assert_allclose(base[name], after[name], err_msg=f"{name}: 評価年の確定オッズ／的中が予測に影響している（リーク）")


def test_odds_model_does_use_earlier_years_so_the_check_is_not_vacuous():
    pairs = drift_study()
    base = om.predict_ratios(pairs, 2022, seeds=(1,))["ratios"]
    changed = pairs.copy()
    rows = changed["year"] == 2020
    changed.loc[rows, "odds_final"] = changed.loc[rows, "odds_final"] * 2.0
    after = om.predict_ratios(changed, 2022, seeds=(1,))["ratios"]
    assert not np.allclose(base["M2"], after["M2"]) and not np.allclose(base["M1"], after["M1"])


def test_shrink_toward_market_endpoints_and_sums():
    pairs, _ = synthetic_study(years=(2022,), races_per_year=6)
    race = pairs["race_id"].to_numpy()
    rng = np.random.default_rng(2)
    q = pd.Series(rng.random(len(pairs)) + 0.1).groupby(race).transform(lambda s: s / s.sum()).to_numpy()
    p = pd.Series(rng.random(len(pairs)) + 0.1).groupby(race).transform(lambda s: s / s.sum()).to_numpy()
    np.testing.assert_allclose(om.shrink_toward_market(p, q, race, 1.0), p)
    np.testing.assert_allclose(om.shrink_toward_market(p, q, race, 0.0), q)
    mid = om.shrink_toward_market(p, q, race, 0.6)
    np.testing.assert_allclose(pd.Series(mid).groupby(race).sum(), 1.0)
