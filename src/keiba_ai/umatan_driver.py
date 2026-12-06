"""馬単v1研究の実行係。既存データのみ（新規 JV-Link 取得なし）。strict nested walk-forward。

単勝v8本番・v9 shadow・run-timepoints・管理UI・公開ページ・馬連forward・WIN5 には一切触れない。読むのは
`data/snapshots/market_edge_data.pkl` と本番DBの `jv_runner_results`（読み取り専用）だけ。

**対称性の理論保証**（要件6）: 方向残差モデル（C/D）の最終ロジットは
`logit(pl_direction_a) + 0.5*(tree(features) - tree(-features))` として合成する。
`g(x) = 0.5*(f(x)-f(-x))` はどんな関数 f についても厳密に奇関数（g(-x) = -g(x)）になるため、
木モデルの中身に関わらず P(A→B) + P(B→A) = 1 が浮動小数点誤差の範囲で厳密に成り立つ
（データ拡張だけに頼った近似的対称性ではない。加えて学習データ自体も鏡像行を足して拡張する）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from keiba_ai import umatan_data as ud
from keiba_ai.odds_momentum_driver import bootstrap_ci, calibration_error

FLOOR = ud.FLOOR
FIRST_YEAR = 2019
EVAL_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
SEEDS = (20260925, 20260926, 20260927)
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 300, "feature_fraction": 0.85,
         "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "num_threads": 4}
MAX_ROUNDS = 600


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, FLOOR, 1 - FLOOR) / np.clip(1 - p, FLOOR, 1 - FLOOR))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


# ---------------------------------------------------------------------------------------------------------
# 評価指標
# ---------------------------------------------------------------------------------------------------------


def race_log_loss_exacta(pair_probability: np.ndarray, direction_a: np.ndarray, target: np.ndarray) -> np.ndarray:
    """要件11: -log(P(実際に起きた1着→2着の順序))。pair_probability=2頭が(順不同で)top2を占める確率
    （既存の馬連PLをそのまま再利用。C/Dはこれを一切再学習しない）、direction_a=canonical_aが先着する条件付き確率。"""
    p_actual = pair_probability * np.where(target == 1, direction_a, 1 - direction_a)
    return -np.log(np.clip(p_actual, FLOOR, 1.0))


def race_brier_exacta(pair_probability: np.ndarray, direction_a: np.ndarray, target: np.ndarray) -> np.ndarray:
    p_actual = pair_probability * np.where(target == 1, direction_a, 1 - direction_a)
    return (1.0 - p_actual) ** 2


def direction_binary_metrics(direction_a: np.ndarray, target: np.ndarray) -> dict[str, object]:
    """要件12: 実際のtop2ペアに限定した、direction単体の評価（binary LogLoss/Brier/AUC/calibration/accuracy）。"""
    p = np.clip(direction_a, FLOOR, 1 - FLOOR)
    ll = -(target * np.log(p) + (1 - target) * np.log(1 - p))
    br = (p - target) ** 2
    pred_label = (p >= 0.5).astype(int)
    return {"n": int(len(target)), "logloss": float(ll.mean()), "brier": float(br.mean()),
           "calibration_error": calibration_error(p, target.astype(float)),
           "auc": float(roc_auc_score(target, p)) if len(np.unique(target)) > 1 else None,
           "accuracy_reference": float((pred_label == target).mean())}


def verify_ordered_sums_to_one(primary_frame: pd.DataFrame, base_frame: pd.DataFrame, n_races: int = 30,
                                gamma: float = ud.UMAREN_PL_GAMMA) -> float:
    """要件11: n×(n-1)個のordered pair確率の合計が1になることをサンプルレースで直接確認する（PL baseline）。"""
    max_diff = 0.0
    for race_id in primary_frame["race_id"].unique()[:n_races]:
        race = base_frame[(base_frame["race_id"] == race_id) & base_frame["finish_position"].notna()]
        p_v8 = {str(n): float(p) for n, p in zip(race["horse_number"], race["p_v8"], strict=True) if pd.notna(p)}
        ordered = ud.ordered_pl_pair_probabilities(p_v8, gamma)
        max_diff = max(max_diff, abs(sum(ordered.values()) - 1.0))
    return max_diff


# ---------------------------------------------------------------------------------------------------------
# direction残差モデル（C: 簡易 / D: 全部。同じ仕組みで feature_set だけ違う）
# ---------------------------------------------------------------------------------------------------------


def _augmented(x: pd.DataFrame, y: np.ndarray, init_logit: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """鏡像行（特徴量を反転・targetを反転・init_scoreを反転）を足して学習データを2倍にする。
    対称性の理論保証は推論側の対称化（_direction_logit）が担うので、これは主に精度のための補助。"""
    x_mirror = -x
    x_all = pd.concat([x, x_mirror], ignore_index=True)
    y_all = np.concatenate([y, 1 - y])
    init_all = np.concatenate([init_logit, -init_logit])
    return x_all, y_all, init_all


def _direction_logit(boosters: list, x: np.ndarray, base_logit: np.ndarray) -> np.ndarray:
    """対称化した方向ロジット。tree(x)-tree(-x) の半分を足すことで、木の中身に関わらず
    P(A→B)+P(B→A)=1 を厳密に満たす（モジュールdocstring参照）。"""
    forward = np.mean([b.predict(x, raw_score=True) for b in boosters], axis=0)
    backward = np.mean([b.predict(-x, raw_score=True) for b in boosters], axis=0)
    return base_logit + 0.5 * (forward - backward)


def fit_direction_residual(frame: pd.DataFrame, year: int, horizon: str, feature_set: tuple[str, ...],
                           seeds: tuple[int, ...] = SEEDS, placebo: str | None = None) -> dict[str, object]:
    """C・D共通。PLの方向ロジット（pl_direction_a）をinit_scoreにした残差ブースティング＋対称化。

    placebo: None（通常） / "shuffle_direction_label"（target shuffle） / "shuffle_horse_identity"
      （レース内で馬番の対応をランダムに入れ替えてから特徴量を作り直す＝馬の識別情報を壊す）/
      "shuffle_feature"（学習年の特徴量だけを行間でシャッフルし、targetとの対応を壊す）。
    """
    ud.assert_no_five_minute_leak(horizon, feature_set)
    feats = list(feature_set)
    y_of = frame["year"].to_numpy()
    step1 = frame[(y_of >= FIRST_YEAR) & (y_of <= year - 2)].copy()
    tune = frame[y_of == year - 1].copy()
    final = frame[(y_of >= FIRST_YEAR) & (y_of <= year - 1)].copy()
    test = frame[y_of == year].copy()
    assert step1["year"].max() < tune["year"].min() <= tune["year"].max() < test["year"].min()
    assert final["year"].max() < test["year"].min()

    def target_of(part: pd.DataFrame) -> np.ndarray:
        y = part["target"].to_numpy().astype(float).copy()
        if placebo == "shuffle_direction_label":
            rng = np.random.default_rng(7)
            y = rng.permutation(y)
        return y

    def x_of(part: pd.DataFrame) -> pd.DataFrame:
        x = part[feats].copy()
        if placebo == "shuffle_feature":
            rng = np.random.default_rng(11)
            for col in feats:
                x[col] = rng.permutation(x[col].to_numpy())
        return x.fillna(0.0)

    step1_init, tune_init, final_init, test_init = (_logit(part["pl_direction_a"].to_numpy()) for part in (step1, tune, final, test))
    x_step1, y_step1, init_step1 = _augmented(x_of(step1), target_of(step1), step1_init)
    x_tune, y_tune, init_tune = _augmented(x_of(tune), target_of(tune), tune_init)
    model1 = lgb.train({**PARAMS, "seed": seeds[0]}, lgb.Dataset(x_step1, y_step1, init_score=init_step1), MAX_ROUNDS,
                       valid_sets=[lgb.Dataset(x_tune, y_tune, init_score=init_tune)], callbacks=[lgb.early_stopping(40, verbose=False)])
    rounds = max(int(model1.best_iteration), 1)

    x_final, y_final, init_final = _augmented(x_of(final), target_of(final), final_init)
    boosters = [lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(x_final, y_final, init_score=init_final), rounds) for seed in seeds]

    direction_a = _sigmoid(_direction_logit(boosters, x_of(test).to_numpy(), test_init))
    return {"direction_a": direction_a, "test": test, "rounds": rounds, "n_features": len(feats), "boosters": boosters,
           "features": feats}


def fit_positive_control(frame: pd.DataFrame, base_frame: pd.DataFrame, year: int, horizon: str,
                         seeds: tuple[int, ...] = SEEDS) -> dict[str, object]:
    """研究・テスト専用。実着順から作った未来情報（1着とのタイム差）を特徴量に混ぜて、異常に強い改善が
    出ることを確認する。本番candidateのfeature_setには絶対に含めない（テストで到達不能性を確認する）。"""
    leaked = frame.copy()
    finish_lookup = base_frame.set_index(["race_id", "horse_number"])["finish_position"]
    leaked["LEAK_finish_diff"] = [
        float(finish_lookup.get((r, a), np.nan)) - float(finish_lookup.get((r, b), np.nan))
        for r, a, b in zip(leaked["race_id"], leaked["canonical_a"], leaked["canonical_b"], strict=True)
    ]
    feats = list(ud.SIMPLE_DIRECTION_FEATURES) + ["LEAK_finish_diff"]
    return fit_direction_residual(leaked, year, horizon, tuple(feats), seeds)


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def metrics_block(test: pd.DataFrame, direction_a: np.ndarray) -> dict[str, object]:
    target = test["target"].to_numpy()
    pair_prob = test["pl_pair_probability"].to_numpy()
    ll = race_log_loss_exacta(pair_prob, direction_a, target)
    br = race_brier_exacta(pair_prob, direction_a, target)
    ll_a = race_log_loss_exacta(pair_prob, test["pl_direction_a"].to_numpy(), target)
    return {"races": int(len(test)), "race_logloss": float(ll.mean()), "race_brier": float(br.mean()),
           "delta_vs_ordered_pl": bootstrap_ci(ll - ll_a), "direction": direction_binary_metrics(direction_a, target)}


def segment_tables(test: pd.DataFrame, direction_a: np.ndarray) -> dict[str, object]:
    """要件13: 条件付き分析（記述のみ。本番ルールの後付けには使わない）。"""
    part = test.copy()
    part["direction_a"] = direction_a
    part["abs_v8_logit_diff"] = part["v8_logit_diff"].abs()
    part["capability_gap_bucket"] = pd.cut(part["abs_v8_logit_diff"], [0, 0.5, 1.5, np.inf], labels=["small", "medium", "large"])
    part["abs_market_rank_diff"] = part["market_rank_diff_ref"].abs()
    part["field_size_band"] = pd.cut(part["field_size"], [0, 10, 14, 18], labels=["~10", "11-14", "15-18"])

    def table(group_col: str) -> list[dict[str, object]]:
        rows = []
        for key, sub in part.groupby(group_col, observed=True):
            if len(sub) < 20:
                continue
            ll = race_log_loss_exacta(sub["pl_pair_probability"].to_numpy(), sub["direction_a"].to_numpy(), sub["target"].to_numpy())
            ll_a = race_log_loss_exacta(sub["pl_pair_probability"].to_numpy(), sub["pl_direction_a"].to_numpy(), sub["target"].to_numpy())
            rows.append({"group": str(key), "n": int(len(sub)), "delta_vs_ordered_pl": float((ll - ll_a).mean())})
        return rows

    return {"capability_gap": table("capability_gap_bucket"), "field_size_band": table("field_size_band"),
           "surface": table("surface") if "surface" in part else [], "place": table("place") if "place" in part else []}


def verify_baseline_b_equals_a(base_frame: pd.DataFrame, primary_frame: pd.DataFrame, n_races: int = 100) -> float:
    """要件4-B: 「馬連PL×PL由来方向確率」(B)は、既存の umaren_forward.plackett_luce_pairs をレース全体の
    v8確率でそのまま呼んでも、Ordered PL baseline(A)（このレースの canonical_a/b の pl_pair_probability）と
    数理的に厳密に一致することを、本物の既存関数を呼んで確認する（tests/test_umatan.py で恒久テスト化）。"""
    from keiba_ai.umaren_forward import plackett_luce_pairs

    max_diff = 0.0
    for race_id in primary_frame["race_id"].unique()[:n_races]:
        race = base_frame[(base_frame["race_id"] == race_id) & base_frame["finish_position"].notna()]
        p_v8 = {str(n): float(p) for n, p in zip(race["horse_number"], race["p_v8"], strict=True) if pd.notna(p)}
        umaren_pairs = plackett_luce_pairs(p_v8)  # 既存の馬連PL(B の「既存の馬連pair probability」部分)をそのまま呼ぶ
        row = primary_frame[primary_frame["race_id"] == race_id].iloc[0]
        key = (min(row["canonical_a"], row["canonical_b"]), max(row["canonical_a"], row["canonical_b"]))
        max_diff = max(max_diff, abs(umaren_pairs[key] - row["pl_pair_probability"]))
    return max_diff


def run_horizon(base_frame: pd.DataFrame, horizon: str, out_path: str) -> dict[str, object]:
    log(f"===== 馬単v1 horizon={horizon}分前 =====")
    primary = ud.build_primary_top2_frame(base_frame, horizon)
    log(f"primary frame: {len(primary):,} レース")
    result: dict[str, object] = {"horizon": horizon, "primary_rows": int(len(primary)),
                                 "sum_to_one_max_abs_error_sample": verify_ordered_sums_to_one(primary, base_frame),
                                 "baseline_B_equals_A_max_abs_diff": verify_baseline_b_equals_a(base_frame, primary),
                                 "note_baseline_B": "馬連PL×PL由来方向確率(B)は、既存のumaren_forward.plackett_luce_pairsを"
                                                    "呼んでも数理的にOrdered PL baseline(A)と厳密に一致する(上のbaseline_B_equals_A_"
                                                    "max_abs_diffは浮動小数点誤差の範囲=事実上0)。そのためA/Bを別々に学習・報告する"
                                                    "意味は無く、Aの数値をBとしてもそのまま使える。", "years": {}}
    feature_sets = {"C_simple": ud.SIMPLE_DIRECTION_FEATURES, "D_full": ud.FULL_DIRECTION_FEATURES[horizon]}
    for year in (*EVAL_YEARS, *REFERENCE_YEARS):
        log(f"--- {horizon}分前 {year}年 ---")
        entry: dict[str, object] = {}
        y_of = primary["year"].to_numpy()
        test = primary[y_of == year]
        entry["A_ordered_pl"] = metrics_block(test, test["pl_direction_a"].to_numpy())
        for name, feats in feature_sets.items():
            fitted = fit_direction_residual(primary, year, horizon, feats)
            entry[name] = {**metrics_block(fitted["test"], fitted["direction_a"]), "rounds": fitted["rounds"], "n_features": fitted["n_features"]}
            if name == "D_full":
                entry["segments_D_full"] = segment_tables(fitted["test"], fitted["direction_a"])
            log(f"  {name:10s} raceLL {entry[name]['race_logloss']:.4f}  ΔordPL {entry[name]['delta_vs_ordered_pl']['mean']:+.5f}"
                f"  [{entry[name]['delta_vs_ordered_pl']['lo']:+.5f},{entry[name]['delta_vs_ordered_pl']['hi']:+.5f}]")
        result["years"][str(year)] = entry
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    log("placebo・positive control（2023年）…")
    actual = fit_direction_residual(primary, 2023, horizon, ud.FULL_DIRECTION_FEATURES[horizon], seeds=SEEDS[:2])
    placebo_label = fit_direction_residual(primary, 2023, horizon, ud.FULL_DIRECTION_FEATURES[horizon], seeds=SEEDS[:2],
                                           placebo="shuffle_direction_label")
    placebo_feat = fit_direction_residual(primary, 2023, horizon, ud.FULL_DIRECTION_FEATURES[horizon], seeds=SEEDS[:2],
                                          placebo="shuffle_feature")
    positive = fit_positive_control(primary, base_frame, 2023, horizon, seeds=SEEDS[:2])

    def delta_vs_a(fitted: dict) -> float:
        t = fitted["test"]
        ll = race_log_loss_exacta(t["pl_pair_probability"].to_numpy(), fitted["direction_a"], t["target"].to_numpy())
        ll_a = race_log_loss_exacta(t["pl_pair_probability"].to_numpy(), t["pl_direction_a"].to_numpy(), t["target"].to_numpy())
        return float((ll - ll_a).mean())

    result["placebo_and_positive_control_2023"] = {
        "actual_D_full_delta_vs_ordered_pl": delta_vs_a(actual),
        "placebo_shuffle_direction_label_delta": delta_vs_a(placebo_label),
        "placebo_shuffle_feature_delta": delta_vs_a(placebo_feat),
        "positive_control_uses_finish_position_delta": delta_vs_a(positive),
        "reading": "偽薬(ラベル/特徴量シャッフル)はactualより悪化(Δが実際より大きい)、陽性対照(実着順を特徴量に混入)は"
                  "actualよりはるかに良く(Δが大きく負に)なるはず。actualはこの2つの間に収まるはず。"}
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"{horizon}分前 完了")
    return result


def run_all(data_path: str, db_path: str, out_dir: str) -> None:
    started = time.perf_counter()
    log("材料を読みます（market_edge_data.pkl + 本番DB jv_runner_results を読み取り専用で結合。JV-Linkは使いません）…")
    base_frame = ud.load_base_frame(data_path, db_path)
    log(f"行数 {len(base_frame):,} / レース {base_frame['race_id'].nunique():,}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for horizon in ("5", "10"):  # 5分前をprimaryとして先に実施（要件9）
        run_horizon(base_frame, horizon, str(Path(out_dir) / f"umatan_v1_{horizon}min.json"))
    log(f"全体完了 {(time.perf_counter() - started) / 60:.1f}分")


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬単v1研究（既存データのみ・strict nested walk-forward）")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    p.add_argument("--db", default="data/processed/keiba.db")
    p.add_argument("--out-dir", default="models/lgbm/evaluations")
    args = p.parse_args(argv)
    run_all(args.data, args.db, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
