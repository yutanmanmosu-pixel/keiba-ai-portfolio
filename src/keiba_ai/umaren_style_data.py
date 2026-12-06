"""馬連の「脚質・ペース」関連データを一箇所にまとめる共通モジュール。**研究のみ。本番には一切触れない。**

`umaren_top2_latent.py`（Top2 残差研究）と `umaren_style_pair.py`（脚質ペア相関の診断）の両方から使う。
すべて `data/snapshots/market_edge_data.pkl`（既存の v8 特徴量キャッシュ。分析対象レースより前の走のみで作られている
ことは v8 本番のリーク監査で確認済み）と、確定着順（結果の判定にしか使わない）だけを入力にする。

脚質（`horse_style_main`）・ペース関連特徴（`expected_pace_score` など）は、いずれも
`production_features_v4.py` / `production_features_v5.py` で「直近5走」から作られる列であることを確認済み
（このモジュール自身は特徴量を作らない。既存の点検済み列を読むだけ）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STYLE_LABELS: tuple[str, ...] = ("逃げ", "先行", "差し", "追込")
# 脚質同士の優先順位（ペアのラベルを順不同にそろえるための固定順）
_STYLE_ORDER = {label: i for i, label in enumerate(STYLE_LABELS)}

STYLE_SHARE_COLUMNS: tuple[str, ...] = ("style_escape_share", "style_front_share", "style_stalker_share", "style_closer_share")
STYLE_COUNT_COLUMNS: tuple[str, ...] = ("num_escape_candidates", "num_front_runners", "num_stalkers", "num_closers")
# 注意: early_speed_style_score / expected_pace_score / pace_pressure はここに含めない。
# umaren_runner.HORSE_COLUMNS（＝umaren_top2_latent.load_horses_wide が読む列）に同名の列が既にあり、
# ここにも入れると merge 時に "_x"/"_y" サフィックスが付いて元の特徴量名が消えてしまう（実データで実際に発生した
# バグ）。umaren_style_pair.py はこれらの列を style_lookup 経由では使わない（pairs側の race_expected_pace_score
# を使う）ため、ここから外しても支障が無い。
STYLE_COLUMNS: tuple[str, ...] = ("horse_style_main", *STYLE_SHARE_COLUMNS, "style_history_count",
                                  *STYLE_COUNT_COLUMNS, "front_runner_ratio", "horse_pace_fit", "expected_position_advantage")
# Top2残差の特徴量として再利用する、既に監査済みの「安定性・粘り強さ」列（新規に作らない）
EXISTING_STABILITY_COLUMNS: tuple[str, ...] = ("last3_finish_ratio_mean", "front_hold_count_5", "close_margin_count_5",
                                               "relative_performance_to_field", "position_gain_mean_5")


def load_style_lookup(data_path: str | Path = "data/snapshots/market_edge_data.pkl") -> pd.DataFrame:
    """(race_id, num) 単位で脚質・ペース・安定性の列を返す。market_edge_data.pkl をそのまま読むだけ
    （新規のバックフィル・JV-Link接続は一切しない）。"""
    frame = pd.read_pickle(data_path)
    keep = ["race_id", "horse_number", *STYLE_COLUMNS, *EXISTING_STABILITY_COLUMNS]
    keep = [c for c in keep if c in frame.columns]
    out = frame[keep].copy()
    out["num"] = out["horse_number"].astype(int)
    return out.drop(columns=["horse_number"])


def classify_style_pair(style_a: pd.Series | np.ndarray, style_b: pd.Series | np.ndarray) -> pd.Series:
    """2頭の脚質ラベルから、順不同のペアラベル（例: "逃げ×先行"）を作る。(A,B) と (B,A) は必ず同じ文字列になる。
    どちらかが欠損 / 未知ラベルなら "(欠損)を含む" とする（記述分析からは除外できるように明示的に分ける）。"""
    a = pd.Series(style_a).astype(object).to_numpy()
    b = pd.Series(style_b).astype(object).to_numpy()
    out = np.empty(len(a), dtype=object)
    for i, (sa, sb) in enumerate(zip(a, b)):
        if sa not in _STYLE_ORDER or sb not in _STYLE_ORDER:
            out[i] = "(欠損)を含む"
            continue
        lo, hi = (sa, sb) if _STYLE_ORDER[sa] <= _STYLE_ORDER[sb] else (sb, sa)
        out[i] = f"{lo}×{hi}"
    return pd.Series(out)


def all_style_pair_labels() -> list[str]:
    """順不同の脚質ペアラベルを固定順で列挙する（逃げ×逃げ, 逃げ×先行, ..., 追込×追込 の10通り）。"""
    labels = []
    for i, a in enumerate(STYLE_LABELS):
        for b in STYLE_LABELS[i:]:
            labels.append(f"{a}×{b}")
    return labels


def fit_pace_bucket_edges(pairs_or_horses: pd.DataFrame, dev_years: tuple[int, ...] = (2019, 2020, 2021),
                          pace_col: str = "race_expected_pace_score") -> tuple[float, float]:
    """スロー/ミドル/ハイの境界値を、開発年（2019〜2021。以後のformal/reference評価年からは絶対に決めない）の
    3分位（tercile）から決める。返り値は (下位33%点, 上位67%点)。列名は「レース単位で1つの値」を想定
    （`race_expected_pace_score` はレース内で同一値。1レース1行になるよう先頭行だけを使う）。"""
    frame = pairs_or_horses
    dev = frame[frame["year"].isin(dev_years)]
    per_race = dev.drop_duplicates("race_id")[pace_col].dropna()
    if len(per_race) == 0:
        raise ValueError("開発年のデータが空です（pace bucket の境界を決められません）")
    lo, hi = float(per_race.quantile(1 / 3)), float(per_race.quantile(2 / 3))
    return lo, hi


def bucket_pace(score: pd.Series | np.ndarray, edges: tuple[float, float]) -> pd.Series:
    lo, hi = edges
    score = pd.Series(score)
    return pd.cut(score, [-np.inf, lo, hi, np.inf], labels=["slow", "mid", "high"])


def load_horse_top2_rate(finish: pd.DataFrame, style_source_frame: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """新規の安定性特徴量（§8で要求された「過去N走のTop2率」）。唯一の新規エンジニアリング特徴量。

    finish: umaren_runner.load_finish() の出力（race_id, num, finish_position）。
    style_source_frame: race_id, horse_number, horse_id, race_date を含むフレーム（market_edge_data.pkl 由来）。
    厳密に「現在のレースより前の最大 window 走」だけを使う（shift(1) してから rolling。当該レース自身の着順は
    絶対に混ぜない）。デビュー戦などで過去走が無い場合は NaN のままにする（LightGBM はNaNをそのまま扱える）。
    """
    base = style_source_frame[["race_id", "horse_number", "horse_id", "race_date"]].copy()
    base["num"] = base["horse_number"].astype(int)
    merged = base.merge(finish, on=["race_id", "num"], how="left")
    merged = merged.sort_values(["horse_id", "race_date", "race_id"]).reset_index(drop=True)
    top2 = (merged["finish_position"] <= 2).astype(float)
    top2[merged["finish_position"].isna()] = np.nan
    grp = top2.groupby(merged["horse_id"])
    merged["horse_top2_rate_last5"] = grp.transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    merged["horse_starts_last5"] = grp.transform(lambda s: s.shift(1).rolling(window, min_periods=1).count())
    return merged[["race_id", "num", "horse_top2_rate_last5", "horse_starts_last5"]]
