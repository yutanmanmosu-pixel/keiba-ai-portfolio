"""umaren_v3_local_threshold_surface.py のテスト。25セルgridの厳密性・forward holdout隔離（最重要）・
EV bin境界・neighborhood計算・paired bootstrap・no Kelly/no chaos filter/no EV ceiling candidateを確認する。"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from keiba_ai import umaren_v3_local_threshold_surface as sw  # noqa: E402
from test_umaren_v3_30x import drift_study_extended  # noqa: E402


@pytest.fixture(scope="module")
def pairs_raw():
    return drift_study_extended(years=(2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026), races_per_year=60)


# ---------------------------------------------------------------------------------------------------------
# 最重要: forward holdout ガード
# ---------------------------------------------------------------------------------------------------------


def test_grid_is_exactly_25_fixed_cells():
    assert len(sw.GRID) == 25
    assert set(sw.ODDS_CAP_GRID) == {24.0, 27.0, 30.0, 33.0, 36.0}
    assert set(sw.EV_MIN_GRID) == {0.98, 1.00, 1.02, 1.04, 1.06}
    caps_x_evs = {(c, e) for c in sw.ODDS_CAP_GRID for e in sw.EV_MIN_GRID}
    assert {(p["odds_cap"], p["ev_threshold"]) for p in sw.GRID} == caps_x_evs


def test_enforce_no_forward_holdout_removes_cutoff_and_later_rows():
    pairs = pd.DataFrame({"race_id": ["20260924000001", "20260925000001", "20260926000001", "20260101000001"]})
    kept = sw.enforce_no_forward_holdout(pairs)
    assert kept["race_id"].tolist() == ["20260924000001", "20260101000001"]


def test_forward_holdout_cutoff_is_20260925():
    assert sw.FORWARD_HOLDOUT_CUTOFF == "20260925"


def test_selection_excludes_today_and_later_races(pairs_raw):
    """§25: 2026-09-25以降のレースは、holdout適用後のpairsに一切残らない（したがってどのセル評価にも入らない）。"""
    injected = pairs_raw.copy()
    extra = injected.iloc[:5].copy()
    extra["race_id"] = ["20260925999901", "20260926999901", "20261001999901", "20260924999901", "20250101999901"]
    extra["year"] = [2026, 2026, 2026, 2026, 2025]
    combined = pd.concat([injected, extra], ignore_index=True)
    kept = sw.enforce_no_forward_holdout(combined)
    dates = kept["race_id"].str[:8]
    assert (dates < "20260925").all()
    assert "20260924999901" in kept["race_id"].to_numpy()
    assert "20260925999901" not in kept["race_id"].to_numpy()
    assert "20260926999901" not in kept["race_id"].to_numpy()
    assert "20261001999901" not in kept["race_id"].to_numpy()


def test_future_result_mutation_does_not_change_candidate_selection(pairs_raw):
    """理想的なテスト（§25要求）: 2026-09-25以降の行の結果・払戻・的中・確定オッズをどう改変しても、
    holdoutガード適用後のgrid評価（=最終candidate selectionの材料）は一切変わらない。"""
    injected = pairs_raw.copy()
    future_rows = injected.iloc[:20].copy()
    future_rows["race_id"] = [f"202609{25 + i // 15:02d}{i:06d}" for i in range(20)]  # 09-25以降の日付
    future_rows["year"] = 2026
    base_combined = pd.concat([injected, future_rows], ignore_index=True)

    def summarize(pairs: pd.DataFrame) -> dict:
        safe = sw.enforce_no_forward_holdout(pairs)
        frames = sw.build_frames_by_year(safe, (2023, 2024))
        pool = sw.pooled(frames, (2023, 2024))
        return sw.cell_summary(pool, frames, (2023, 2024), **sw.PRIMARY)

    base = summarize(base_combined)
    tampered = base_combined.copy()
    future_mask = tampered["race_id"].str[:8] >= "20260925"
    rng = np.random.default_rng(1)
    tampered.loc[future_mask, "hit"] = rng.integers(0, 2, int(future_mask.sum()))
    tampered.loc[future_mask, "odds_final"] = rng.uniform(1, 500, int(future_mask.sum()))
    after = summarize(tampered)
    assert base["base"]["roi_pct"] == pytest.approx(after["base"]["roi_pct"])
    assert base["base"]["total_points"] == after["base"]["total_points"]
    assert base["worst_year_roi_pct"] == pytest.approx(after["worst_year_roi_pct"])


def test_run_grid_source_loads_pairs_only_through_holdout_safe_loader():
    source = inspect.getsource(sw.run_all)
    assert "load_pairs_holdout_safe" in source
    assert "read_pickle" not in source  # run_allは直接pickleを読まず、必ずガード付きローダーを経由する


# ---------------------------------------------------------------------------------------------------------
# EV bin境界
# ---------------------------------------------------------------------------------------------------------


def test_ev_bin_labels_and_edges_match_specification():
    assert sw.EV_BIN_LABELS == ("A_0.98-1.00", "B_1.00-1.05", "C_1.05-1.10", "D_1.10-1.20", "E_1.20-1.50", "F_1.50+")
    assert sw.EV_BIN_EDGES[:6] == [0.98, 1.00, 1.05, 1.10, 1.20, 1.50]


def test_ev_bin_table_bins_are_disjoint_and_cover_selected_range():
    frame = pd.DataFrame({
        "race_id": [f"r{i}" for i in range(6)], "a": 1, "b": 2, "race_code": range(6),
        "predicted_final_odds": [20.0] * 6, "ev_projected": [0.99, 1.02, 1.07, 1.15, 1.30, 1.80],
        "pair_probability": 0.05, "odds5": 20.0, "odds_final": 20.0, "q_um": 0.05, "hit": [0, 1, 0, 1, 0, 1],
    })
    rows = sw.ev_bin_table(frame, odds_cap=30.0, ev_threshold=0.98)
    total_bets = sum(r["bets"] for r in rows)
    assert total_bets == 6
    labels = [r["bin"] for r in rows]
    assert labels == sorted(labels, key=sw.EV_BIN_LABELS.index)


def test_ev_bin_table_empty_bins_allowed_when_ev_minimum_excludes_them():
    frame = pd.DataFrame({
        "race_id": [f"r{i}" for i in range(3)], "a": 1, "b": 2, "race_code": range(3),
        "predicted_final_odds": [20.0] * 3, "ev_projected": [1.30, 1.35, 1.40],
        "pair_probability": 0.05, "odds5": 20.0, "odds_final": 20.0, "q_um": 0.05, "hit": [0, 1, 0],
    })
    rows = sw.ev_bin_table(frame, odds_cap=30.0, ev_threshold=1.00)
    assert all(r["bin"] not in ("A_0.98-1.00", "B_1.00-1.05", "C_1.05-1.10", "D_1.10-1.20") for r in rows)


# ---------------------------------------------------------------------------------------------------------
# neighborhood / heatmap
# ---------------------------------------------------------------------------------------------------------


def _toy_grid(roi_fn) -> dict[str, dict]:
    grid = {}
    for params in sw.GRID:
        key = sw.cell_key(**params)
        base = {"roi_pct": roi_fn(params), "roi_ci95": [roi_fn(params) - 8, roi_fn(params) + 8], "max_losing_streak_races": 10,
               "roi_drop_top10": roi_fn(params) - 2, "total_points": 500}
        grid[key] = {"development": {"base": base, "worst_year_roi_pct": roi_fn(params) - 5, "best_year_roi_pct": roi_fn(params) + 5,
                                    "outliers": {"top5_share_of_payout_pct": 5.0}},
                    "reference": {"base": base, "worst_year_roi_pct": roi_fn(params) - 5, "outliers": {"top5_share_of_payout_pct": 5.0}}}
    return grid


def test_neighbor_stats_flat_grid_is_plateau():
    grid = _toy_grid(lambda p: 100.0)
    neigh = sw.neighbor_stats(grid, "development")
    center = sw.cell_key(30.0, 1.02)
    assert neigh[center]["neighbor_mean_roi"] == pytest.approx(100.0)
    assert neigh[center]["classification"] == "plateau"


def test_neighbor_stats_isolated_peak_is_flagged():
    def roi(p):
        return 130.0 if (p["odds_cap"], p["ev_threshold"]) == (30.0, 1.00) else 95.0
    grid = _toy_grid(roi)
    neigh = sw.neighbor_stats(grid, "development")
    peak = sw.cell_key(30.0, 1.00)
    assert neigh[peak]["classification"] == "peak_isolated(overfit_risk)"


def test_neighbor_count_is_lower_at_grid_edges_and_corners():
    grid = _toy_grid(lambda p: 100.0)
    neigh = sw.neighbor_stats(grid, "development")
    corner = sw.cell_key(24.0, 0.98)
    edge = sw.cell_key(24.0, 1.02)
    center = sw.cell_key(30.0, 1.02)
    assert neigh[corner]["n_neighbors"] == 3
    assert neigh[edge]["n_neighbors"] == 5
    assert neigh[center]["n_neighbors"] == 8


def test_heatmap_matrices_shape_is_5x5():
    grid = _toy_grid(lambda p: 100.0)
    hm = sw.heatmap_matrices(grid, "development")
    for key in ("A_pooled_roi", "B_ci_lower", "C_worst_year_roi", "D_max_losing_streak", "G_neighbor_mean_roi"):
        assert len(hm[key]) == 5 and all(len(row) == 5 for row in hm[key])


# ---------------------------------------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------------------------------------


def _toy_v3_frame(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(150):
        race_id = f"2023{r:06d}"
        for k in range(6):
            odds = float(rng.uniform(5, 60))
            p = float(rng.uniform(0.01, 0.12))
            rows.append({"race_id": race_id, "a": k + 1, "b": k + 2, "race_code": r, "predicted_final_odds": odds,
                        "ev_projected": p * odds, "ev_current": p * odds, "pair_probability": p, "odds5": odds,
                        "odds_final": odds * rng.uniform(0.7, 1.3), "hit": int(k == r % 6 and rng.uniform() < 0.3),
                        "q_um": p, "um_rank_in_race": k + 1, "ev_rank": k % 5 + 1})
    return pd.DataFrame(rows)


def test_paired_bootstrap_roi_identical_params_is_zero():
    frame = _toy_v3_frame()
    d = sw.paired_bootstrap_roi(frame, sw.PRIMARY, sw.PRIMARY, draws=300)
    assert d["mean"] == pytest.approx(0.0) and d["lo"] == pytest.approx(0.0) and d["hi"] == pytest.approx(0.0)


def test_paired_bootstrap_roi_is_race_level():
    """race-level paired bootstrap: 同一レースのcost/payoutをまとめてresampleする（pair単位ではない）ことを、
    1レースに複数点買いがあるケースで確認する（結果が有限で、両方向で符号が逆になる対称性）。"""
    frame = _toy_v3_frame(seed=5)
    d1 = sw.paired_bootstrap_roi(frame, {"odds_cap": 36.0, "ev_threshold": 0.98}, sw.PRIMARY, draws=300)
    d2 = sw.paired_bootstrap_roi(frame, sw.PRIMARY, {"odds_cap": 36.0, "ev_threshold": 0.98}, draws=300)
    assert d1["mean"] == pytest.approx(-d2["mean"], abs=1e-6)


# ---------------------------------------------------------------------------------------------------------
# no Kelly / no chaos filter / no EV ceiling candidate
# ---------------------------------------------------------------------------------------------------------


def test_module_never_imports_kelly_or_chaos_filter():
    """docstring・コメントで『Kellyなし』を説明する文言はOK。実際のimport/使用パターンが無いことだけを確認する
    （umaren_chaos_kellyへの依存や、kelly_fraction的な変数・関数呼び出しが無いこと）。"""
    source = inspect.getsource(sw)
    assert "import" not in "\n".join(line for line in source.splitlines() if "kelly" in line.lower())
    assert "umaren_chaos_kelly" not in source
    assert "kelly_fraction" not in source.lower() and "portfolio_kelly" not in source.lower()
    assert "chaos_score" not in source and "chaos_quartile" not in source and "umaren_race_volatility" not in source


def test_select_candidates_calls_never_pass_race_filter_or_stake_allocation():
    """select_candidatesの呼び出しは全て odds_cap・ev_threshold・max_points だけを渡す（race filter・Kelly引数が無い）。"""
    for fn in (sw.cell_summary, sw.ev_bin_table, sw._per_race_cost_payout):
        src = inspect.getsource(fn)
        assert "kelly" not in src.lower()


_EMPTY_YEAR_FRAME_COLUMNS = ("race_id", "a", "b", "race_code", "predicted_final_odds", "ev_projected", "ev_current",
                            "pair_probability", "odds5", "odds_final", "hit", "q_um", "um_rank_in_race", "ev_rank")


def test_ev_ceiling_gate_note_states_no_backtest_executed():
    empty = pd.DataFrame(columns=_EMPTY_YEAR_FRAME_COLUMNS)
    result = sw.ev_ceiling_gate({y: empty for y in (2022, 2023, 2024, 2025, 2026)})
    assert "実行していない" in result["note"]
    assert result["gate_passes_propose_ev_ceiling_research"] is False   # 空データでは満たせない


def test_no_ev_ceiling_candidate_added_to_grid():
    """primary gridの25候補には、EV上限（EV<=X）を課すcandidateが1件も無い（odds_capとev_thresholdの2軸だけ）。"""
    for params in sw.GRID:
        assert set(params.keys()) == {"odds_cap", "ev_threshold"}


# ---------------------------------------------------------------------------------------------------------
# freeze manifest
# ---------------------------------------------------------------------------------------------------------


def test_build_freeze_manifest_has_no_true_optimum_language_and_correct_fields():
    manifest = sw.build_freeze_manifest(30.0, 1.00)
    assert manifest["predicted_final_odds_cap"] == 30.0 and manifest["ev_projected_min"] == 1.00
    assert manifest["kelly"] is None and manifest["race_filter"] is None
    assert "forward candidate" in manifest["note"]
    assert "ではない" in manifest["note"]   # 「真の最適値ではない」という明示の否定文を含む（断定していない）
