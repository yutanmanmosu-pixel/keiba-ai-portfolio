"""v9 shadow candidate の学習（本番アーティファクトの保存）。**v8本番には一切触れない。研究データのみ使用。**

選定ルール（`docs/v9_shadow_selection_rule.md` で実装前に固定・機械的に適用）:
  - v9-10m-shadow: B（単純log比）・C（レース内相対モメンタム）を**両方**保存（差が判断できなかったため）
  - v9-5m-shadow : C のみ採用（有意年数・平均Δとも一貫してCが優位、特徴量数も少ない）

学習手順（v8_live_builder と同じ考え方: tune年で木の本数を決め、2024年まで（2025・2026は使わない）で最終学習）:
  step1 = 2019〜2022 / tune = 2023（木の本数を決める）→ final = 2019〜2024 で学習（seed 3本）。

勝率の残差モデルと、確定/参照時点オッズ比の予測モデルは**別モデル・別学習**（要件4。情報を混ぜない）。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from keiba_ai.odds_momentum import FLOOR, feature_columns
from keiba_ai.odds_momentum_driver import PARAMS, load_frame, log
from keiba_ai.production_calibration import race_negative_log_likelihood
from keiba_ai.v9_momentum import FEATURE_COLUMNS

STEP1_YEARS = (2019, 2022)     # (最初の年, 最後の年)
TUNE_YEAR = 2023
FINAL_THROUGH_YEAR = 2024      # 2025・2026 は参考のみ・学習に一切使わない
SEEDS = (20260924, 20260925, 20260926)
MAX_ROUNDS = 600
CANDIDATES_DIR = Path("models") / "lgbm" / "candidates"
SELECTION: dict[str, tuple[str, ...]] = {"10": ("b_simple", "c_relative"), "5": ("c_relative",)}


def _canonical_research_columns(horizon: str, variant: str) -> set[str]:
    """研究側 feature_columns() の列名を、本番側（v9_momentum.FEATURE_COLUMNS）の命名に正規化する
    （水準列は log_odds_ref 等へ、相対モメンタム列は末尾の _10/_5 を外す）。ずれの検出専用。"""
    strip = len(horizon) + 1  # "_10" or "_5" の文字数
    out: set[str] = set()
    for name in feature_columns(horizon, variant):
        if name == f"log_odds_{horizon}min":
            out.add("log_odds_ref")
        elif name == f"rank_{horizon}min":
            out.add("rank_ref")
        elif name == f"market_share_{horizon}min":
            out.add("market_share_ref")
        elif name.startswith("momentum_") and name.endswith(f"_{horizon}"):
            out.add(name[:-strip])
        else:
            out.add(name)
    return out


def _assert_no_feature_drift_from_research() -> None:
    """v9_momentum.FEATURE_COLUMNS が、研究(odds_momentum.feature_columns)で検証済みの定義から
    ずれていないかを起動時に必ず確認する（あとから片方だけ変更して気づかない、を防ぐ）。"""
    for horizon, variant in FEATURE_COLUMNS:
        research = _canonical_research_columns(horizon, variant)
        live = set(FEATURE_COLUMNS[(horizon, variant)])
        if research != live:
            raise AssertionError(
                f"v9_momentum.FEATURE_COLUMNS[{horizon!r}, {variant!r}] が研究定義とずれています: "
                f"研究のみ={sorted(research - live)} / 本番のみ={sorted(live - research)}")


_assert_no_feature_drift_from_research()


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, FLOOR, 1 - FLOOR) / np.clip(1 - p, FLOOR, 1 - FLOOR))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def _live_feature_frame(frame: pd.DataFrame, horizon: str) -> pd.DataFrame:
    """odds_momentum の research 列名を、v9_momentum.FEATURE_COLUMNS の本番列名（*_ref 等）に揃え直す。"""
    out = frame.copy()
    ref = "10min" if horizon == "10" else "5min"
    out["log_odds_ref"] = out[f"log_odds_{ref}"]
    out["rank_ref"] = out[f"rank_{ref}"]
    out["market_share_ref"] = out[f"market_share_{ref}"]
    out["momentum_rank_in_race"] = out[f"momentum_rank_in_race_{horizon}"]
    out["momentum_dev_from_race_mean"] = out[f"momentum_dev_from_race_mean_{horizon}"]
    out["momentum_x_prior_rank"] = out[f"momentum_x_prior_rank_{horizon}"]
    out["momentum_x_prior_level"] = out[f"momentum_x_prior_level_{horizon}"]
    return out


def train_win_residual(frame: pd.DataFrame, horizon: str, variant: str, seeds: tuple[int, ...] = SEEDS) -> dict[str, object]:
    """v8ロジット起点の残差ブースティング（研究 fit_variant と同じ設計）。tune=2023・final=2019〜2024。"""
    prepared = _live_feature_frame(frame, horizon)
    feats = list(FEATURE_COLUMNS[(horizon, variant)])
    y_of = prepared["year"].to_numpy()
    step1 = prepared[(y_of >= STEP1_YEARS[0]) & (y_of <= STEP1_YEARS[1])]
    tune = prepared[y_of == TUNE_YEAR]
    final = prepared[(y_of >= STEP1_YEARS[0]) & (y_of <= FINAL_THROUGH_YEAR)]
    assert step1["year"].max() < tune["year"].min() <= tune["year"].max() < FINAL_THROUGH_YEAR < 2025
    assert final["year"].max() == FINAL_THROUGH_YEAR

    step1_init, tune_init, final_init = (_logit(part["p_v8"].to_numpy()) for part in (step1, tune, final))
    model1 = lgb.train({**PARAMS, "seed": seeds[0]}, lgb.Dataset(step1[feats], step1["target"], init_score=step1_init), MAX_ROUNDS,
                       valid_sets=[lgb.Dataset(tune[feats], tune["target"], init_score=tune_init)],
                       callbacks=[lgb.early_stopping(40, verbose=False)])
    rounds = max(int(model1.best_iteration), 1)
    tune_q = _sigmoid(model1.predict(tune[feats], raw_score=True) + tune_init)
    alpha = minimize_scalar(lambda a: race_negative_log_likelihood(tune["race_id"].to_numpy(), tune_q, tune["target"].to_numpy(), a),
                            bounds=(0.3, 3.0), method="bounded").x
    boosters = []
    for seed in seeds:
        boosters.append(lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(final[feats], final["target"], init_score=final_init), rounds))
    return {"boosters": boosters, "rounds": rounds, "alpha": float(alpha), "features": feats,
           "train_races": int(final["race_id"].nunique()), "tune_races": int(tune["race_id"].nunique())}


FINAL_ODDS_PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 500,
                     "lambda_l2": 10.0, "verbose": -1, "num_threads": 4}


def _final_odds_features(horizon: str, *, use_momentum: bool) -> list[str]:
    """水準のみ（baseline / 要件5の「v8側」）か、水準+モメンタム（momentum / 「v9モメンタム側」）かの特徴量リスト。
    momentum側は、この horizon で実際にshadow採用したwin-candidate（SELECTION[horizon]）が使うモメンタム列の
    **和集合**のみを使う（研究のe_all全部ではない。build_live_featuresが計算しない列・未選定のD加速度系は
    本番のどこにも登場させない）。"""
    level = ["log_odds_ref", "rank_ref", "market_share_ref"]
    if not use_momentum:
        return level
    momentum: list[str] = []
    for variant in SELECTION[horizon]:
        for col in FEATURE_COLUMNS[(horizon, variant)]:
            if col not in level and col not in momentum:
                momentum.append(col)
    return level + momentum


def _train_final_odds(frame: pd.DataFrame, horizon: str, feats: list[str], seeds: tuple[int, ...] = SEEDS) -> dict[str, object]:
    """log(確定オッズ / 参照時点オッズ) を予測する回帰。当たり組に限らず全馬で学習（v9はEV_projected用に
    全馬の予測最終オッズが要るため）。"""
    prepared = _live_feature_frame(frame, horizon)
    ref_odds_col = f"odds_{horizon}min"
    target_all = np.log(pd.to_numeric(prepared["final_odds"], errors="coerce") / prepared[ref_odds_col])
    usable = prepared[target_all.notna() & np.isfinite(target_all)].copy()
    usable["_target"] = target_all.loc[usable.index]
    y_of = usable["year"].to_numpy()
    step1 = usable[(y_of >= STEP1_YEARS[0]) & (y_of <= STEP1_YEARS[1])]
    tune = usable[y_of == TUNE_YEAR]
    final = usable[(y_of >= STEP1_YEARS[0]) & (y_of <= FINAL_THROUGH_YEAR)]
    model1 = lgb.train({**FINAL_ODDS_PARAMS, "seed": seeds[0]}, lgb.Dataset(step1[feats], step1["_target"]), MAX_ROUNDS,
                       valid_sets=[lgb.Dataset(tune[feats], tune["_target"])], callbacks=[lgb.early_stopping(40, verbose=False)])
    rounds = max(int(model1.best_iteration), 1)
    smear = float(np.mean(np.exp(tune["_target"].to_numpy() - model1.predict(tune[feats]))))
    boosters = [lgb.train({**FINAL_ODDS_PARAMS, "seed": seed}, lgb.Dataset(final[feats], final["_target"]), rounds) for seed in seeds]
    return {"boosters": boosters, "rounds": rounds, "smear": smear, "features": feats, "train_rows": int(len(final))}


def train_final_odds_baseline(frame: pd.DataFrame, horizon: str, seeds: tuple[int, ...] = SEEDS) -> dict[str, object]:
    """要件5の「v8側」予測最終オッズ: 水準のみ・モメンタムなし（勝率モデルとは完全に別学習）。"""
    return _train_final_odds(frame, horizon, _final_odds_features(horizon, use_momentum=False), seeds)


def train_final_odds_momentum(frame: pd.DataFrame, horizon: str, seeds: tuple[int, ...] = SEEDS) -> dict[str, object]:
    """要件5の「v9モメンタム側」予測最終オッズ: 水準+モメンタム（勝率モデルとは完全に別学習）。"""
    return _train_final_odds(frame, horizon, _final_odds_features(horizon, use_momentum=True), seeds)


def _save_boosters(directory: Path, prefix: str, boosters: list) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    shas = {}
    for i, model in enumerate(boosters):
        name = f"{prefix}_seed{i}.txt"
        model.save_model(str(directory / name))
        shas[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    return shas


def build_candidate(frame: pd.DataFrame, horizon: str, variant: str, *, out_dir: Path | None = None) -> Path:
    """1つのshadow candidate（horizon×variant）につき、独立した3モデルを学習・保存する:
    win_residual（v8ロジットinit_scoreの残差ブースティング）、final_odds_baseline（水準のみ）、
    final_odds_momentum（水準+モメンタム）。勝率モデルと最終オッズモデルは要件4により完全に別学習・別ファイル。"""
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    version = f"v9-{horizon}m-shadow-{'b' if variant == 'b_simple' else 'c'}-{stamp}"
    directory = (out_dir or CANDIDATES_DIR) / version
    log(f"学習: {version}（horizon={horizon}分前 / candidate={variant}）")
    win = train_win_residual(frame, horizon, variant)
    odds_base = train_final_odds_baseline(frame, horizon)
    odds_mom = train_final_odds_momentum(frame, horizon)
    win_shas = _save_boosters(directory, "win_residual", win["boosters"])
    base_shas = _save_boosters(directory, "final_odds_baseline", odds_base["boosters"])
    mom_shas = _save_boosters(directory, "final_odds_momentum", odds_mom["boosters"])
    metadata = {
        "shadow_model_version": version, "horizon": horizon, "candidate": variant, "base_model_version": "timepoint-v8-live-20260921-201904",
        "feature_set_version": "v9-momentum-v1", "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "selection_rule_doc": "docs/v9_shadow_selection_rule.md",
        "win_residual": {"features": win["features"], "rounds": win["rounds"], "alpha": win["alpha"], "seeds": list(SEEDS),
                        "files_sha256": win_shas, "train_races": win["train_races"], "tune_races": win["tune_races"]},
        "final_odds_baseline": {"features": odds_base["features"], "rounds": odds_base["rounds"], "smear": odds_base["smear"],
                               "seeds": list(SEEDS), "files_sha256": base_shas, "train_rows": odds_base["train_rows"]},
        "final_odds_momentum": {"features": odds_mom["features"], "rounds": odds_mom["rounds"], "smear": odds_mom["smear"],
                               "seeds": list(SEEDS), "files_sha256": mom_shas, "train_rows": odds_mom["train_rows"]},
        "train_years": f"{STEP1_YEARS[0]}-{FINAL_THROUGH_YEAR}", "tune_year": TUNE_YEAR,
        "reference_years_not_used": [2025, 2026],
        "note": "forward shadow専用。active timepoint model（v8）には一切影響しない。activeへは昇格しない。",
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"保存: {directory}")
    return directory


def build_all(data_path: str = "data/snapshots/market_edge_data.pkl", pred_path: str = "") -> list[Path]:
    frame = load_frame(data_path, pred_path)
    paths = []
    for horizon, variants in SELECTION.items():
        for variant in variants:
            paths.append(build_candidate(frame, horizon, variant))
    return paths


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="v9 shadow candidate を学習して保存する（active v8には触れない）")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    args = p.parse_args(argv)
    for path in build_all(args.data):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
