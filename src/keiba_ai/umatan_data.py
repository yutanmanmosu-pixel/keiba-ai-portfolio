"""馬単v1研究のデータ組み立て。**既存データのみ**（`market_edge_data.pkl` + 本番DBの `jv_runner_results`
を読むだけ。新規JV-Link取得は一切しない。本番DBへは一切書き込まない）。

設計判断（`docs/umatan_research.md` 参照）:
- 「2頭がtop2を占めるか」は既存の馬連PL（研究で強く検証済み・`umaren_forward.plackett_luce_pairs` と同じ
  gamma=0.80）をそのまま再利用する。今回の新規研究対象は「2頭がtop2だった場合、どちらが先着するか」（direction）。
- primary学習データ: 各レース1組（実際の1着・2着ペア）。全馬の全ペアを使う方式は alternative として別に扱う
  （primaryとは混ぜない。`build_alternative_all_pairs_frame`）。
- 対称性: 馬番の小さい方を canonical_a、大きい方を canonical_b に固定する。特徴量は常に
  `f(canonical_a) - f(canonical_b)` で作り、モデルは「canonical_a が canonical_b より先着する確率」だけを学習・
  予測する。任意の (X, Y) について P(X→Y) を知りたいときは、X が canonical_a なら q、canonical_b なら 1-q を返す
  （`umatan_driver.direction_probability`）。これにより P(X→Y) + P(Y→X) = 1 が並び順・馬番の大小に関わらず
  構造的に保証される。
- PLの方向確率（pl_ordered_a_to_b 等）は、**そのレースの出走馬全員のv8確率**から計算する
  （a・bの2頭だけの周辺確率比ではない。Plackett-Luceの `total - g_i` の項がフィールド全体に依存するため）。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai import db

FLOOR = 1e-12
UMAREN_PL_GAMMA = 0.80  # umaren_forward.PL_GAMMA と同じ値をそのまま再利用（新しく調整し直さない）
NORMAL_ABNORMAL_CODE = "0"  # 異常区分コード表2101: 0=正常。以外は取消・除外・中止・失格等

# horizon別の単純モメンタム列（odds_momentum.py の定義をそのまま踏襲。10分前は5分前由来の列を一切使わない）
MOMENTUM_COLUMNS_FOR_HORIZON: dict[str, tuple[str, ...]] = {
    "10": ("log_ratio_30_to_20", "log_ratio_20_to_10", "log_ratio_30_to_10"),
    "5": ("log_ratio_30_to_20", "log_ratio_20_to_10", "log_ratio_10_to_5", "log_ratio_30_to_5"),
}
LEVEL_COLUMNS_FOR_HORIZON: dict[str, tuple[str, str, str]] = {
    "10": ("log_odds_10min", "rank_10min", "market_share_10min"),
    "5": ("log_odds_5min", "rank_5min", "market_share_5min"),
}

# direction「C: 簡易」特徴量（最優先。市場・v8由来のみ）。すべて canonical_a - canonical_b の差、または比。
SIMPLE_DIRECTION_COLUMNS: tuple[str, ...] = (
    "v8_logit_diff", "v8_log_prob_ratio", "market_rank_diff_ref", "market_prob_diff_ref", "ai_market_edge_diff_ref",
)
# direction「D: 全部」特徴量 = 簡易 + 能力・展開・人・血統・調教から事前に厳選した差分（データを見てから選ばない）。
CAPABILITY_SOURCE_COLUMNS: tuple[str, ...] = (
    "speed_index_best_5", "last5_speed_index_mean", "prev_speed_index", "class_adjusted_margin", "performance_score",
    "margin_speed_score", "closing_performance",
)
PACE_SOURCE_COLUMNS: tuple[str, ...] = (
    "early_speed_style_score", "front_runner_ratio", "style_front_share", "style_closer_share", "expected_pace_score",
)
WEIGHT_ROTATION_SOURCE_COLUMNS: tuple[str, ...] = (
    "carried_weight", "body_weight", "body_weight_change", "days_since_prev", "interval_zscore",
)
PEOPLE_SOURCE_COLUMNS: tuple[str, ...] = (
    "jockey_eb_win_rate_365d", "jockey_class_eb_win_rate_365d", "trainer_win_rate_365d",
)
PEDIGREE_SOURCE_COLUMNS: tuple[str, ...] = ("sire_distance_winrate", "sire_surface_winrate", "broodmare_sire_distance_winrate")
WORKOUT_SOURCE_COLUMNS: tuple[str, ...] = ("final_workout_vs_horse_baseline", "workout_speed_trend")
FULL_DIRECTION_SOURCE_COLUMNS: tuple[str, ...] = (
    CAPABILITY_SOURCE_COLUMNS + PACE_SOURCE_COLUMNS + WEIGHT_ROTATION_SOURCE_COLUMNS + PEOPLE_SOURCE_COLUMNS
    + PEDIGREE_SOURCE_COLUMNS + WORKOUT_SOURCE_COLUMNS
)

SIMPLE_DIRECTION_FEATURES: tuple[str, ...] = SIMPLE_DIRECTION_COLUMNS
FULL_DIRECTION_FEATURES: dict[str, tuple[str, ...]] = {
    horizon: SIMPLE_DIRECTION_COLUMNS + tuple(f"{c}_diff" for c in FULL_DIRECTION_SOURCE_COLUMNS)
            + tuple(f"momentum_{c}_diff" for c in MOMENTUM_COLUMNS_FOR_HORIZON[horizon])
    for horizon in ("10", "5")
}


def ordered_pl_pair_probabilities(p: dict[str, float], gamma: float = UMAREN_PL_GAMMA) -> dict[tuple[str, str], float]:
    """P(A→B)（Aが1着・Bが2着）を全orderedペアについて返す（Henery型PL。umaren_forward.plackett_luce_pairs と
    同じ式だが、A→B・B→Aを合算せず順序ごとに分ける。合算すると plackett_luce_pairs と一致することをテストで確認する）。
    """
    names = sorted(p)
    q = np.array([p[n] for n in names], dtype=float)
    q = q / q.sum()
    g = q ** gamma
    total = g.sum()
    out: dict[tuple[str, str], float] = {}
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            out[(names[i], names[j])] = q[i] * g[j] / max(total - g[i], FLOOR)
    return out


def load_finish_positions(db_path: str | Path = db.DEFAULT_DB_PATH) -> pd.DataFrame:
    """本番DB（読み取り専用）から確定着順を読む。正常完走（abnormal_code='0'・finish_position>=1）だけを対象にする。"""
    conn = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    try:
        frame = pd.read_sql_query(
            "SELECT race_id, horse_id, horse_number, finish_position, abnormal_code FROM jv_runner_results"
            " WHERE abnormal_code = ? AND finish_position >= 1", conn, params=(NORMAL_ABNORMAL_CODE,))
    finally:
        conn.close()
    frame["horse_number"] = frame["horse_number"].astype(str).str.zfill(2)
    return frame


def load_base_frame(data_path: str = "data/snapshots/market_edge_data.pkl", db_path: str | Path = db.DEFAULT_DB_PATH) -> pd.DataFrame:
    """market_edge_data.pkl（v8確率・市場列・能力/展開/人/血統/調教の232特徴量）に、本番DBの確定着順を
    読み取り専用で結合する。書き込みは一切しない。"""
    frame = pd.read_pickle(data_path)
    frame["p_v8"] = frame["base_p_v8"]
    frame["year"] = frame["race_date"].str[:4].astype(int)
    finishes = load_finish_positions(db_path)
    merged = frame.merge(finishes[["race_id", "horse_id", "finish_position"]], on=["race_id", "horse_id"], how="left")
    return merged


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, FLOOR, 1 - FLOOR) / np.clip(1 - p, FLOOR, 1 - FLOOR))


def _race_relative_features(p_v8_race: dict[str, float], a_num: str, b_num: str, gamma: float) -> dict[str, float]:
    """そのレース全体のv8確率から、baseline A（Ordered PL）と baseline C/D の起点になる方向PL確率を作る。"""
    ordered = ordered_pl_pair_probabilities(p_v8_race, gamma)
    ab, ba = ordered[(a_num, b_num)], ordered[(b_num, a_num)]
    pair_prob = ab + ba
    return {"pl_ordered_a_to_b": ab, "pl_ordered_b_to_a": ba, "pl_pair_probability": pair_prob,
           "pl_direction_a": ab / max(pair_prob, FLOOR)}


def _pair_features(a: pd.Series, b: pd.Series, horizon: str) -> dict[str, float]:
    ref_odds_col = f"odds_{horizon}min"
    _log_odds_col, rank_col, share_col = LEVEL_COLUMNS_FOR_HORIZON[horizon]
    p_a, p_b = float(a["p_v8"]), float(b["p_v8"])
    out = {
        "v8_logit_diff": float(_logit(np.array([p_a]))[0] - _logit(np.array([p_b]))[0]),
        "v8_log_prob_ratio": float(np.log(max(p_a, FLOOR) / max(p_b, FLOOR))),
        "v8_probability_a": p_a, "v8_probability_b": p_b,
        "market_rank_diff_ref": float(a[rank_col]) - float(b[rank_col]),
        "market_prob_diff_ref": float(a[share_col]) - float(b[share_col]),
        "ai_market_edge_diff_ref": (p_a - float(a[share_col])) - (p_b - float(b[share_col])),
        "current_odds_a": float(a[ref_odds_col]), "current_odds_b": float(b[ref_odds_col]),
    }
    for col in FULL_DIRECTION_SOURCE_COLUMNS:
        va, vb = a.get(col), b.get(col)
        out[f"{col}_diff"] = (float(va) - float(vb)) if (pd.notna(va) and pd.notna(vb)) else np.nan
    for col in MOMENTUM_COLUMNS_FOR_HORIZON[horizon]:
        va, vb = a.get(col), b.get(col)
        out[f"momentum_{col}_diff"] = (float(va) - float(vb)) if (pd.notna(va) and pd.notna(vb)) else np.nan
    return out


def build_primary_top2_frame(frame: pd.DataFrame, horizon: str, gamma: float = UMAREN_PL_GAMMA) -> pd.DataFrame:
    """primary学習データ: 各レース1組（実際に1着・2着だった2頭）。canonical_a=馬番の小さい方。
    target=1 は canonical_a が canonical_b より先着（=1着）だったことを意味する。"""
    usable = frame[frame["finish_position"].notna()].copy()
    usable["finish_position"] = usable["finish_position"].astype(int)
    ref_odds_col = f"odds_{horizon}min"
    rows: list[dict[str, object]] = []
    for race_id, race in usable.groupby("race_id"):
        top2 = race[race["finish_position"].isin((1, 2))]
        if len(top2) != 2:
            continue  # 同着・データ欠損等で1着/2着が2頭に定まらないレースは除外（想像で補完しない）
        by_number = top2.sort_values("horse_number")
        a, b = by_number.iloc[0], by_number.iloc[1]
        if pd.isna(a[ref_odds_col]) or pd.isna(b[ref_odds_col]):
            continue
        p_v8_race = {str(n): float(p) for n, p in zip(race["horse_number"], race["p_v8"], strict=True) if pd.notna(p)}
        a_num, b_num = str(a["horse_number"]), str(b["horse_number"])
        if a_num not in p_v8_race or b_num not in p_v8_race:
            continue
        target = 1 if a["finish_position"] == 1 else 0
        row: dict[str, object] = {"race_id": race_id, "race_date": a["race_date"], "year": a["year"],
                                  "canonical_a": a_num, "canonical_b": b_num, "target": target,
                                  "field_size": a["field_size"], "surface": a.get("surface"), "place": a.get("place")}
        row.update(_race_relative_features(p_v8_race, a_num, b_num, gamma))
        row.update(_pair_features(a, b, horizon))
        rows.append(row)
    return pd.DataFrame(rows)


def build_alternative_all_pairs_frame(frame: pd.DataFrame, horizon: str, *, max_races: int | None = None,
                                      gamma: float = UMAREN_PL_GAMMA) -> pd.DataFrame:
    """alternative（primaryとは別問題。混ぜない）: 全出走馬の全ペアについて、先着/後着を学習する版。
    「top2条件付き方向確率」ではなく「無条件の2頭の先着関係」を学習するため、direction単体の解釈が primary と異なる。
    """
    usable = frame[frame["finish_position"].notna()].copy()
    usable["finish_position"] = usable["finish_position"].astype(int)
    ref_odds_col = f"odds_{horizon}min"
    rows: list[dict[str, object]] = []
    races = usable["race_id"].unique()
    if max_races is not None:
        races = races[:max_races]
    for race_id in races:
        race = usable[usable["race_id"] == race_id].sort_values("horse_number")
        race = race[race[ref_odds_col].notna()]
        p_v8_race = {str(n): float(p) for n, p in zip(race["horse_number"], race["p_v8"], strict=True) if pd.notna(p)}
        numbers = [str(n) for n in race["horse_number"] if str(n) in p_v8_race]
        by_number = {str(n): row for n, row in zip(race["horse_number"], race.to_dict("records"), strict=True)}
        for i in range(len(numbers)):
            for j in range(i + 1, len(numbers)):
                a, b = pd.Series(by_number[numbers[i]]), pd.Series(by_number[numbers[j]])
                target = 1 if a["finish_position"] < b["finish_position"] else 0
                row: dict[str, object] = {"race_id": race_id, "year": a["year"], "canonical_a": numbers[i],
                                          "canonical_b": numbers[j], "target": target, "field_size": a["field_size"]}
                row.update(_race_relative_features(p_v8_race, numbers[i], numbers[j], gamma))
                row.update(_pair_features(a, b, horizon))
                rows.append(row)
    return pd.DataFrame(rows)


def assert_no_five_minute_leak(horizon: str, columns: list[str] | tuple[str, ...]) -> None:
    """10分前candidateに5分前の情報が一切入っていないことを検査する（odds_momentum.assert_no_five_minute_leakと同じ考え方）。"""
    if horizon != "10":
        return
    forbidden = ("10_to_5", "30_to_5", "log_odds_5min", "rank_5min", "market_share_5min", "odds_5min")
    leaked = [c for c in columns if any(bad in c for bad in forbidden)]
    if leaked:
        raise AssertionError(f"10分前candidateに5分前由来の列が混入しています: {leaked}")
