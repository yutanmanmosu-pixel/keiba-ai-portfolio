"""直前オッズモメンタム研究。**単勝v8本番は一切変更しない。完全に別の研究candidate。**

問い: 「発走直前に強く売れてオッズが下がっている馬は、現在オッズ・v8勝率だけでは説明できない追加の勝率情報を持つか」。
「AI普及が原因か」は主張しない。検証するのは「追加的な予測力があるか」だけ。

**材料は既存データのみ**（`data/snapshots/market_edge_data.pkl` の 30/20/10/5分前オッズ・順位・市場シェア列。
これは `timepoint_odds_model.reconstruct_slot_odds`（発表時刻 <= 発走-N分・データ区分1〜3だけを使う。確定オッズは
混ざらない）で作られた、既に PIT 監査済みの列。新規 JV-Link 取得はしない）。

**現在オッズを必ず統制する**設計（要件3）: どの候補も土台は「MARKET0 = v8ロジット + 参照時点そのものの水準
（log_odds・順位・市場シェア）だけ」。これに対して、モメンタム系特徴量を足したときにどれだけ改善するかを見る。
MARKET0 には過去時点の水準は**あえて入れない**（木がそこから差分を暗黙に学習してしまうのを避けるため）。

10分前candidateと5分前candidateは特徴量の集合から完全に分離する（`horizon="10"` は5分前の情報を一切使わない）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FLOOR = 1e-12
EVAL_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
FIRST_YEAR = 2019

# ---------------------------------------------------------------------------------------------------------
# 特徴量の定義（事前に固定。あとから都合のよいものだけ選ばない）
# ---------------------------------------------------------------------------------------------------------

# 参照時点そのものの水準（MARKET0）。horizon="10" なら10分前、"5" なら5分前が参照時点。
#
# 重要な設計判断（要件3の「v8 AI勝率を統制する」を、情報量を落とさずに満たす方法）:
# v8 のロジットを「他の十数列と並ぶ1つの特徴量」として小さいモデルに混ぜて一から学習すると、その小さいモデルは
# v8本体（232特徴量）の精度に及ばず、v8単体にすら負けてしまう（統制になっていない）。そこで全candidate共通で、
# **v8のロジットを init_score（出発点）にした残差ブースティング**にする（下の fit_variant）。v8 の情報は丸ごと
# 保たれ、木は「市場・モメンタムから見て v8 の予測をどちらへどれだけ直すべきか」という残差だけを学習する。
# そのため、ここに並べる列は市場・モメンタムの列だけでよい（v8のロジットは特徴量としては重複させない）。
_LEVEL_COLUMNS = {"10": ("log_odds_10min", "rank_10min", "market_share_10min"),
                  "5": ("log_odds_5min", "rank_5min", "market_share_5min")}
# B: 単純モメンタム（=production の市場ブレンド特徴量と同じ列。log比・シェア変化）
_SIMPLE_MOMENTUM_COLUMNS = {"10": ("log_ratio_30_to_20", "log_ratio_20_to_10", "log_ratio_30_to_10",
                                  "market_share_change_30_to_20", "market_share_change_20_to_10", "market_share_change_30_to_10"),
                           "5": ("log_ratio_30_to_20", "log_ratio_20_to_10", "log_ratio_10_to_5", "log_ratio_30_to_5",
                                "market_share_change_30_to_20", "market_share_change_20_to_10", "market_share_change_10_to_5",
                                "popularity_change_10_to_5")}
# D: 加速度・連続性（新規に計算する列名）
_ACCEL_COLUMNS = {"10": ("odds_momentum",), "5": ("odds_momentum", "odds_momentum_10_5", "steam_consistency_count", "steam_reversal")}
# C: レース内の相対モメンタム（新規に計算する列名）
_RELATIVE_COLUMNS = {"10": ("momentum_rank_in_race_10", "momentum_dev_from_race_mean_10", "momentum_x_prior_rank_10",
                            "momentum_x_prior_level_10"),
                     "5": ("momentum_rank_in_race_5", "momentum_dev_from_race_mean_5", "momentum_x_prior_rank_5",
                          "momentum_x_prior_level_5")}


def compute_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    """C・Dで使う「レース内相対」「加速度」「連続性・反転」の新規列を作る。すべて対象時点までの情報だけを使う。"""
    out = frame.copy()
    race = out["race_id"].to_numpy()
    # 10分前までの主モメンタム: 30→10（全期間で使える）
    momentum_10 = out["log_ratio_30_to_10"].to_numpy()
    out["momentum_rank_in_race_10"] = pd.Series(momentum_10).groupby(race).rank(method="first").to_numpy()  # 小さいほど強く売れた
    race_mean_10 = pd.Series(momentum_10).groupby(race).transform("mean").to_numpy()
    out["momentum_dev_from_race_mean_10"] = momentum_10 - race_mean_10
    out["momentum_x_prior_rank_10"] = momentum_10 * out["rank_30min"].to_numpy()          # 元人気薄×急落 or 元人気×さらに売れ、を連続値で表す
    out["momentum_x_prior_level_10"] = momentum_10 * out["log_odds_30min"].to_numpy()

    # 5分前までの主モメンタム: 30→5
    momentum_5 = out["log_ratio_30_to_5"].to_numpy()
    out["momentum_rank_in_race_5"] = pd.Series(momentum_5).groupby(race).rank(method="first").to_numpy()
    race_mean_5 = pd.Series(momentum_5).groupby(race).transform("mean").to_numpy()
    out["momentum_dev_from_race_mean_5"] = momentum_5 - race_mean_5
    out["momentum_x_prior_rank_5"] = momentum_5 * out["rank_30min"].to_numpy()
    out["momentum_x_prior_level_5"] = momentum_5 * out["log_odds_30min"].to_numpy()

    # 加速度（10分前まで）: 20→10 の傾きが 30→20 より急か（odds_momentum は v5_runner の既存定義と同じ式）
    out["odds_momentum"] = out["log_ratio_20_to_10"] - out["log_ratio_30_to_20"]
    # 加速度（5分前まで）: 10→5 の傾きが 20→10 より急か
    out["odds_momentum_10_5"] = out["log_ratio_10_to_5"] - out["log_ratio_20_to_10"]
    # 連続して同じ向きに売れているか（30→20, 20→10, 10→5 の符号が何回一致するか。0〜2）
    s1, s2, s3 = np.sign(out["log_ratio_30_to_20"]), np.sign(out["log_ratio_20_to_10"]), np.sign(out["log_ratio_10_to_5"])
    out["steam_consistency_count"] = (s1 == s2).astype(int) + (s2 == s3).astype(int)
    # 一度戻してから再度動いたか（途中で符号が変わったか）
    out["steam_reversal"] = ((s1 != s2) | (s2 != s3)).astype(int)
    return out


def feature_columns(horizon: str, variant: str) -> list[str]:
    """variant: market0 / b_simple / c_relative / d_accel / e_all / f_momentum_only（現在水準を含まない）。

    どの variant も v8 のロジットを init_score にした残差ブースティングで使う（fit_variant 側）。
    ここが返すのは市場・モメンタムの列だけ（v8 のロジット自体は含まない。二重に足さないため）。
    """
    level = list(_LEVEL_COLUMNS[horizon])
    simple = list(_SIMPLE_MOMENTUM_COLUMNS[horizon])
    accel = list(_ACCEL_COLUMNS[horizon])
    relative = list(_RELATIVE_COLUMNS[horizon])
    if variant == "market0":
        return level
    if variant == "b_simple":
        return level + simple
    if variant == "c_relative":
        return level + relative
    if variant == "d_accel":
        return level + accel
    if variant == "e_all":
        return level + simple + relative + accel
    if variant == "f_momentum_only":
        return simple + relative + accel  # 現在水準（レベル）はあえて入れない。v8ロジットへの純粋な残差を見る
    raise ValueError(f"unknown variant: {variant}")


def assert_no_five_minute_leak(horizon: str, columns: list[str]) -> None:
    """10分前candidateに5分前の情報が一切入っていないことを検査する（要件7）。"""
    if horizon != "10":
        return
    forbidden = ("5min", "_10_to_5", "_30_to_5", "odds_momentum_10_5", "_rank_in_race_5", "_dev_from_race_mean_5",
                "_x_prior_rank_5", "_x_prior_level_5", "popularity_change_10_to_5")
    leaked = [c for c in columns if any(bad in c for bad in forbidden)]
    if leaked:
        raise AssertionError(f"10分前candidateに5分前由来の列が混入しています: {leaked}")


ALL_VARIANTS = ("market0", "b_simple", "c_relative", "d_accel", "e_all", "f_momentum_only")
