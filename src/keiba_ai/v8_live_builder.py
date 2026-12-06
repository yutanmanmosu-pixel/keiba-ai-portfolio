"""v8 の本番候補（timepoint-v8-live-*）を、ゼロから学習して作る（build-v8-live）。

**この作業は本番を切り替えない。** 候補のディレクトリを作るだけで、有効化は activate-timepoint-model を
明示的に実行したときだけ行われる。

v7 との関係:
- **v7 のモデルファイル・市場補正モデルは1つも流用しない。** 基本モデル・30/20/10/5分前の市場補正モデル・
  最終オッズ予測（10分前起点・5分前起点、中央値と下側25%）を、すべて v8 の特徴量で学習し直す。
- 学習の期間・手順は v7-live と同じにしてある（比較を公平にするため）:
    基本モデル                 2018-01-01〜2024-12-31 で学習（材料は2017年から）
    市場補正・最終オッズ予測   2019-01-01〜2023-12-31 で学習、2024年で木の本数・べき乗αなどの設定を選ぶ
  ここで「2024年で設定を選ぶ」のは、本番モデルを作る通常の手順であって、評価の主張には使わない
  （評価は strict nested walk-forward で別に行い、評価年を調整に使っていない）。

特徴量（232個）: v7 の基本187 ＋ v8 の追加26 ＋ 血統8 ＋ 調教11。オフライン評価で使ったものと同じ並び。
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from keiba_ai import final_odds_model as fom
from keiba_ai import v4_experiment as ex
from keiba_ai import v7_runner as v7
from keiba_ai import v8_market_runner as v8m
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.production_calibration import fit_power_calibration, power_normalize
from keiba_ai.production_features_v8p import FEATURE_SET_VERSION
from keiba_ai.production_model_lgbm import fit_lgbm
from keiba_ai.production_model_v2 import predict_q
from keiba_ai.v8_pedigree_runner import feature_set_of

BASE_TRAIN_FROM, BASE_TRAIN_TO = "2018-01-01", "2024-12-31"
MARKET_TRAIN_FROM, MARKET_TRAIN_TO = "2019-01-01", "2023-12-31"
MARKET_VALID = ("2024-01-01", "2024-12-31")
CALIBRATION_FROM, CALIBRATION_TO = "2019-01-01", "2021-12-31"   # べき乗αを当てはめる期間（v7 と同じ）
SLOTS = ("30", "20", "10", "5")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_base_alpha(frame: pd.DataFrame, names: list[str], params: dict[str, float]) -> tuple[float, np.ndarray, pd.DataFrame]:
    """基本勝率のべき乗α。2019〜2021年の out-of-fold（各年をその年より前で学習）で当てはめる（v7 と同じ手順）。

    返す値は (α, その期間の out-of-fold の q, その期間の行)。市場補正モデルの土台（base_logit_v8）との
    整合を後で確かめるのに使う。
    """
    fs = feature_set_of(names, "alpha-oof")
    qs, parts = [], []
    for year in (2019, 2020, 2021):
        fit = frame[(frame["race_date"] >= BASE_TRAIN_FROM) & (frame["race_date"] < f"{year}-01-01")].reset_index(drop=True)
        rows = frame[frame["race_date"].str.startswith(str(year))].reset_index(drop=True)
        qs.append(predict_q(fit_lgbm(fs, params, fit), fs, rows))
        parts.append(rows)
        log(f"  α用の out-of-fold: {year}年")
    rows = pd.concat(parts, ignore_index=True)
    q = np.concatenate(qs)
    alpha = fit_power_calibration(pd.DataFrame({"race_id": rows["race_id"], "q": q, "target": rows["target"]})).alpha
    return float(alpha), q, rows


def build_v8_live(conn, *, params: dict[str, float], frame: pd.DataFrame, names: list[str],  # noqa: ANN001, C901
                  market_data: pd.DataFrame, models_dir: Path, evaluations: dict[str, str]) -> Path:
    """v8 の本番候補を作って保存する。返すのは候補のディレクトリ。"""
    started = time.perf_counter()
    ex.MARKET_COLUMNS.setdefault("5", v7.MARKET_COLUMNS_5)
    feature_set = feature_set_of(names, "v8-live")
    cats = feature_set.categorical
    if len(names) != len(set(names)):
        raise ValueError("特徴量の名前が重複しています")
    registered = get_feature_set(FEATURE_SET_VERSION)
    unknown = [n for n in names if n not in set(registered.feature_names)]
    if unknown:  # 本番の特徴量作成が作れない列を学習に使っていないか
        raise ValueError(f"本番の特徴量セットに無い列が含まれています: {unknown}")

    stamp = f"{datetime.now().astimezone():%Y%m%d-%H%M%S}"
    directory = models_dir / "candidates" / f"timepoint-v8-live-{stamp}"
    directory.mkdir(parents=True, exist_ok=False)

    # ---- 1. 基本モデル（2018〜2024年）とべき乗α ----
    fit = frame[(frame["race_date"] >= BASE_TRAIN_FROM) & (frame["race_date"] <= BASE_TRAIN_TO)].reset_index(drop=True)
    assert fit["race_date"].max() <= BASE_TRAIN_TO, "基本モデルの学習に2025年以降が入っています"
    log(f"基本モデルを学習: {len(fit):,}行 / {fit['race_id'].nunique():,}レース / {len(names)}特徴量")
    base_model = fit_lgbm(feature_set, params, fit)
    alpha, oof_q, oof_rows = fit_base_alpha(frame[frame["race_date"] <= "2021-12-31"], names, params)
    log(f"基本勝率のべき乗α = {alpha:.4f}")

    # 市場補正モデルの土台（base_logit_v8）が、この α と整合しているかを確かめる
    check = market_data[market_data["race_date"].between("2021-01-01", "2021-12-31")]
    if len(check) and "base_p_v8" in check:
        rebuilt = oof_rows[oof_rows["race_date"].str.startswith("2021")].copy()
        rebuilt["p"] = power_normalize(rebuilt["race_id"], oof_q[-len(rebuilt):], alpha)
        merged = check[["race_id", "horse_number", "base_p_v8"]].merge(
            rebuilt.assign(horse_number=rebuilt["horse_number"].astype(str).str.zfill(2))[["race_id", "horse_number", "p"]],
            on=["race_id", "horse_number"])
        gap = float(np.max(np.abs(merged["base_p_v8"] - merged["p"]))) if len(merged) else float("nan")
        log(f"  市場補正の土台と α の整合: {len(merged):,}行で最大差 {gap:.2e}")
        if not gap < 1e-6:
            raise ValueError(f"市場補正モデルの土台の勝率が α と整合しません（最大差 {gap}）。作り直してください。")

    # ---- 2. 市場補正モデル（30/20/10/5分前）と最終オッズ予測 ----
    data = market_data
    train = data[data["race_date"].between(MARKET_TRAIN_FROM, MARKET_TRAIN_TO)].reset_index(drop=True)
    valid = data[data["race_date"].between(*MARKET_VALID)].reset_index(drop=True)
    assert train["race_date"].max() < valid["race_date"].min(), "学習期間が設定選択の期間に食い込んでいます"
    log(f"市場補正・最終オッズ予測: 学習 {train['race_id'].nunique():,}レース / 設定選択 {valid['race_id'].nunique():,}レース")

    objects: dict[str, object] = {"base_model.joblib": base_model}
    win_summary: dict[str, object] = {}
    for slot in SLOTS:
        model, loss = ex.fit_win_model("residual", slot, train, valid, list(names), cats, base_column="base_logit_v8")
        objects[f"win_model_{slot}.joblib"] = model
        win_summary[slot] = {"valid2024_race_log_loss": float(loss), "trees": int(model.trees), "alpha": float(model.alpha)}
        log(f"  {slot}分前の勝率モデル: レースLogLoss {loss:.4f}（木 {model.trees}）")
    median_10, mae_10 = fom.fit_final_odds_v5(train, valid, "log_ratio")
    conservative_10, _ = fom.fit_final_odds_v5(train, valid, "log_ratio", 0.25)
    median_5, mae_5 = v7.fit_final_odds_5(train, valid)
    conservative_5, _ = v7.fit_final_odds_5(train, valid, 0.25)
    objects.update({"final_odds_model.joblib": median_10, "final_odds_conservative.joblib": conservative_10,
                    "final_odds_model_5.joblib": median_5, "final_odds_conservative_5.joblib": conservative_5})
    log(f"最終オッズ予測 log-MAE: 10分前起点 {mae_10:.4f} / 5分前起点 {mae_5:.4f}")

    # ---- 3. 保存 ----
    shas: dict[str, str] = {}
    for filename, obj in objects.items():
        joblib.dump(obj, directory / filename)
        shas[filename] = _sha256(directory / filename)

    meta = {
        "version": f"timepoint-v8-live-{stamp}", "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "候補（有効化していない。本番は v7）",
        "base_feature_set_version": FEATURE_SET_VERSION,
        "base_feature_definition_sha256": registered.definition_sha256(),
        "base_feature_names": list(names),
        "feature_groups": {"v7_base": 187, "v8_added": 26, "pedigree": 8, "training": 11},
        "base_alpha": alpha, "base_params": params, "base_column": "base_logit_v8",
        "slots": list(SLOTS), "final_slot": "5", "fallback_slot": "10",
        "final_odds_target": {"10": "log(最終 ÷ 10分前)", "5": "log(最終 ÷ 5分前)"},
        "primary_ev": "EV_projected",
        # 本番の run-timepoints が、1日ぶんの基本勝率を最初にまとめて作る（血統・調教が加わって1回が重いため）。
        # 作った結果は、出馬表と馬場が同じときだけ再利用する（違えば作り直す）ので、未来情報は入らない
        "prewarm_day_features": True,
        "sha256": shas,
        "training_period": {"base_model": f"{BASE_TRAIN_FROM}〜{BASE_TRAIN_TO}（材料は2017年から）",
                            "market_and_final_odds": f"{MARKET_TRAIN_FROM}〜{MARKET_TRAIN_TO}で学習・"
                                                     f"{MARKET_VALID[0][:4]}年で設定を選択"},
        "validation_period": {"selection": "2022〜2024年（strict nested walk-forward）", "reference_only": "2025〜2026年"},
        "valid2024": {"win_models": win_summary, "final_odds_log_mae": {"from_10min": float(mae_10), "from_5min": float(mae_5)}},
        "evaluations": evaluations,
        "rollback": "python -m keiba_ai activate-timepoint-model --candidate timepoint-v7-live-20260920-195723",
        "note": ("昇格理由は回収率ではない。strict 評価で市場baselineより一貫して良く、v7 より Race LogLoss / Brier が"
                 "僅かに良いこと、血統・調教を本番で使うこと。差は小さい"),
    }
    (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(f"候補を保存しました: {directory.name}（{time.perf_counter() - started:.0f}秒。有効化はしていません）")
    return directory
