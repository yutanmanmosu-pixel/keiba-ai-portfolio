"""umaren_style_data.py のテスト。脚質ペアの順不同性・ペース区分・新規特徴量(horse_top2_rate_last5)のPITを中心に。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from keiba_ai import umaren_style_data as sd


# ---------------------------------------------------------------------------------------------------------
# classify_style_pair: 順不同性
# ---------------------------------------------------------------------------------------------------------


def test_classify_style_pair_is_order_independent():
    a = pd.Series(["逃げ", "先行", "差し", "追込", "逃げ"])
    b = pd.Series(["先行", "逃げ", "追込", "差し", "逃げ"])
    forward = sd.classify_style_pair(a, b)
    backward = sd.classify_style_pair(b, a)
    assert list(forward) == list(backward)
    assert forward.iloc[0] == "逃げ×先行"
    assert forward.iloc[4] == "逃げ×逃げ"


def test_classify_style_pair_handles_missing():
    out = sd.classify_style_pair(pd.Series(["逃げ", "(欠損)"]), pd.Series(["先行", "先行"]))
    assert out.iloc[1] == "(欠損)を含む"


def test_all_style_pair_labels_has_exactly_ten_unique_combinations():
    labels = sd.all_style_pair_labels()
    assert len(labels) == 10 == len(set(labels))
    for label in ("逃げ×逃げ", "逃げ×先行", "逃げ×差し", "逃げ×追込", "先行×先行", "先行×差し", "先行×追込",
                 "差し×差し", "差し×追込", "追込×追込"):
        assert label in labels


# ---------------------------------------------------------------------------------------------------------
# pace bucket: 開発年だけで境界を決める（評価年のデータを一切使わない）
# ---------------------------------------------------------------------------------------------------------


def _toy_pace_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    race_no = 0
    for year in (2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026):
        for _ in range(30):
            race_no += 1
            score = rng.uniform(0.5, 1.0)
            rows.append({"race_id": f"race{race_no}", "year": year, "race_expected_pace_score": score})
    return pd.DataFrame(rows)


def test_fit_pace_bucket_edges_uses_only_dev_years():
    frame = _toy_pace_frame()
    edges = sd.fit_pace_bucket_edges(frame)
    # 2022年以降のデータをどれだけ変えても、境界は変わらないはず（開発年=2019-2021だけで決めているため）
    tampered = frame.copy()
    mask = tampered["year"] >= 2022
    tampered.loc[mask, "race_expected_pace_score"] = tampered.loc[mask, "race_expected_pace_score"] * 0 + 999.0
    edges_after = sd.fit_pace_bucket_edges(tampered)
    assert edges == edges_after


def test_bucket_pace_produces_three_ordered_labels():
    edges = (0.7, 0.85)
    out = sd.bucket_pace(pd.Series([0.5, 0.75, 0.95]), edges)
    assert list(out) == ["slow", "mid", "high"]


# ---------------------------------------------------------------------------------------------------------
# load_horse_top2_rate: PIT安全性（未来の着順が混入しないこと）
# ---------------------------------------------------------------------------------------------------------


def _toy_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    """1頭の馬(horse_id=H1)が5走、もう1頭(H2)が2走。race_idの昇順=時系列昇順とする。"""
    style = pd.DataFrame({
        "race_id": ["r1", "r2", "r3", "r4", "r5", "r1", "r6"],
        "horse_number": [1, 1, 1, 1, 1, 2, 2],
        "horse_id": ["H1", "H1", "H1", "H1", "H1", "H2", "H2"],
        "race_date": ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01", "2020-01-01", "2020-06-01"],
    })
    finish = pd.DataFrame({
        "race_id": ["r1", "r2", "r3", "r4", "r5", "r1", "r6"],
        "num": [1, 1, 1, 1, 1, 2, 2],
        "finish_position": [1, 5, 2, 8, 1, 3, 1],
    })
    return style, finish


def test_horse_top2_rate_last5_first_start_is_nan():
    style, finish = _toy_history()
    out = sd.load_horse_top2_rate(finish, style)
    first = out[(out["race_id"] == "r1") & (out["num"] == 1)].iloc[0]
    assert np.isnan(first["horse_top2_rate_last5"])
    assert first["horse_starts_last5"] == 0


def test_horse_top2_rate_last5_only_uses_strictly_prior_races():
    style, finish = _toy_history()
    out = sd.load_horse_top2_rate(finish, style)
    # H1のr3時点(3走目)では、過去2走(r1=1着=Top2, r2=5着=Top2でない)だけを見るはず -> rate = 0.5
    r3 = out[(out["race_id"] == "r3") & (out["num"] == 1)].iloc[0]
    assert r3["horse_starts_last5"] == 2
    assert r3["horse_top2_rate_last5"] == pytest.approx(0.5)
    # r5時点(5走目)では過去4走(1,5,2,8着 -> top2 in {1,2}着 = 2/4)
    r5 = out[(out["race_id"] == "r5") & (out["num"] == 1)].iloc[0]
    assert r5["horse_starts_last5"] == 4
    assert r5["horse_top2_rate_last5"] == pytest.approx(2 / 4)


def test_horse_top2_rate_last5_not_affected_by_changing_own_or_future_finish():
    """核心のPITテスト: ある走(r3)自身、あるいはそれより後(r4, r5)の着順をどう変えても、
    r3自身の horse_top2_rate_last5 は変わらない（r1, r2 だけに依存するため）。"""
    style, finish = _toy_history()
    base = sd.load_horse_top2_rate(finish, style)
    base_r3 = base[(base["race_id"] == "r3") & (base["num"] == 1)]["horse_top2_rate_last5"].iloc[0]

    tampered = finish.copy()
    rng = np.random.default_rng(3)
    is_r3_or_later = tampered["race_id"].isin(["r3", "r4", "r5"]) & (tampered["num"] == 1)
    tampered.loc[is_r3_or_later, "finish_position"] = rng.integers(1, 18, int(is_r3_or_later.sum()))
    after = sd.load_horse_top2_rate(tampered, style)
    after_r3 = after[(after["race_id"] == "r3") & (after["num"] == 1)]["horse_top2_rate_last5"].iloc[0]
    assert after_r3 == pytest.approx(base_r3)


def test_horse_top2_rate_last5_does_depend_on_earlier_races_changing():
    """対照: r1・r2 の着順を変えれば、r3時点の horse_top2_rate_last5 は変わるはず
    （「何も見ていない」だけの実装ではないことの確認）。"""
    style, finish = _toy_history()
    base = sd.load_horse_top2_rate(finish, style)
    base_r3 = base[(base["race_id"] == "r3") & (base["num"] == 1)]["horse_top2_rate_last5"].iloc[0]

    tampered = finish.copy()
    is_r1_or_r2 = tampered["race_id"].isin(["r1", "r2"]) & (tampered["num"] == 1)
    tampered.loc[is_r1_or_r2, "finish_position"] = 1  # 両方1着にする -> rate は 1.0 になるはず
    after = sd.load_horse_top2_rate(tampered, style)
    after_r3 = after[(after["race_id"] == "r3") & (after["num"] == 1)]["horse_top2_rate_last5"].iloc[0]
    assert after_r3 == pytest.approx(1.0)
    assert after_r3 != pytest.approx(base_r3)


def test_horse_top2_rate_last5_is_isolated_per_horse():
    """H1のレースをどう変えても、H2の値には影響しない。"""
    style, finish = _toy_history()
    base = sd.load_horse_top2_rate(finish, style)
    base_h2 = base[base["num"] == 2].set_index("race_id")["horse_top2_rate_last5"]

    tampered = finish.copy()
    tampered.loc[tampered["num"] == 1, "finish_position"] = 1
    after = sd.load_horse_top2_rate(tampered, style)
    after_h2 = after[after["num"] == 2].set_index("race_id")["horse_top2_rate_last5"]
    pd.testing.assert_series_equal(base_h2, after_h2)


def test_horse_top2_rate_last5_window_caps_at_5():
    """6走目以降は直近5走だけを見る（それより前は忘れる）。"""
    style = pd.DataFrame({
        "race_id": [f"r{i}" for i in range(1, 8)],
        "horse_number": [1] * 7,
        "horse_id": ["H1"] * 7,
        "race_date": [f"2020-0{i}-01" if i < 10 else f"2020-{i}-01" for i in range(1, 8)],
    })
    # 最初の2走は1着(top2)、続く5走は全部圏外(top2でない)
    finish = pd.DataFrame({"race_id": [f"r{i}" for i in range(1, 8)], "num": [1] * 7,
                           "finish_position": [1, 1, 9, 9, 9, 9, 9]})
    out = sd.load_horse_top2_rate(finish, style)
    r7 = out[out["race_id"] == "r7"].iloc[0]
    # r7時点の直近5走 = r2..r6 = [1着, 9着, 9着, 9着, 9着] -> top2率 = 1/5
    assert r7["horse_starts_last5"] == 5
    assert r7["horse_top2_rate_last5"] == pytest.approx(1 / 5)
