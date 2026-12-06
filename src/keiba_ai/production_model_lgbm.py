"""v3 勝率モデル（win-lgbm）: jv-features-v3 ＋ LightGBM（LGBMClassifier）＋ レース内 power scaling。

v1（win-logreg）・v2（win-hgb）と同じ時系列の手順・同じ保存形式（metadata.json・selection.json・model.joblib と SHA-256）で、
production_model_v2 の ModelBundleV2 / load_bundle_v2 / predict_frame_v2 と production_service_v2.predict_and_save_v2 から
そのまま読み込み・予測できる（オッズ・着順・払戻は入力に入らない: model_input で検査）。

手順（結果を見る前に固定。ランダム分割はしない）:
- 2017年           : 履歴準備（過去走・騎手成績の集計だけ）
- 開発評価用モデル : 2018〜2022年で学習 → 2023年のレース内正規化 Log Loss で設定と木の本数を選ぶ
                     → 2019〜2023年の時系列 out-of-fold で α → 2018〜2023年で学習（2024年の開発用比較で v1・v2 と比べる）
- 運用モデル       : 選んだ設定のまま 2018〜2024年で学習し、α は 2019〜2024年の時系列 out-of-fold で決め直す
                     （v2 の前向きモデル・v1 の本番モデルと同じ 2024年までの学習。2025年以降は評価にだけ使う）
保存先は models/lgbm/<版>/（models/production と models/v2 は使わない。本番モデル設定は変更しない）。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from keiba_ai.errors import InsufficientDataError, KeibaAIError
from keiba_ai.feature_sets import KEY_COLUMNS, FeatureSet, get_feature_set
from keiba_ai.production_calibration import CALIBRATION_FORMULA, fit_power_calibration, temporal_out_of_fold
from keiba_ai.production_features import frame_hash
from keiba_ai.production_features_v3 import EB_PRIOR_NOTE, FEATURE_SET_VERSION as V3_VERSION
from keiba_ai.production_features_v3 import FIXED_CATEGORIES_V3, spec_records
from keiba_ai.production_features_v4 import FIXED_CATEGORIES_V4
from keiba_ai.production_model import _json_default, package_versions
from keiba_ai.production_model_v2 import model_input, predict_q, race_normalized_log_loss

MODEL_FAMILY_LGBM = "win-lgbm"
_CATEGORIES: dict[str, tuple[str, ...]] = {**FIXED_CATEGORIES_V3, **FIXED_CATEGORIES_V4}  # v3 の値は変えない
DEFAULT_MODELS_DIR_LGBM = Path("models") / "lgbm"
MAX_CATEGORY_LEVELS = 255
CHECKPOINT_EVERY = 25  # 2023年の Log Loss を何本ごとに計算するか
SELECTION_TIE_TOLERANCE = 1e-4

LGBM_FIXED_PARAMS: dict[str, object] = {
    "objective": "binary",
    "learning_rate": 0.03,
    "n_estimators": 3000,  # 上限。実際の本数は2023年の成績で選ぶ
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "min_split_gain": 0.0,
    "random_state": 20260919,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 4,
    "verbose": -1,
    "max_cat_to_onehot": 8,
    "cat_smooth": 20.0,
}
LGBM_PARAM_GRID: dict[str, tuple[float, ...]] = {
    "num_leaves": (15, 31),
    "min_child_samples": (1000, 200),
    "reg_lambda": (10.0, 1.0),
}
EARLY_STOPPING_ROUNDS = 200


@dataclass(frozen=True)
class LgbmPeriods:
    history_start: str = "2017-01-01"
    fit_from: str = "2018-01-01"
    select_fit_to: str = "2022-12-31"
    select_from: str = "2023-01-01"
    select_to: str = "2023-12-31"
    oof_first_year: int = 2018
    dev_fit_to: str = "2023-12-31"  # 開発評価用モデルの学習の終わり（2024年で v1・v2 と比べる）
    dev_eval_from: str = "2024-01-01"
    dev_eval_to: str = "2024-12-31"
    final_fit_to: str = "2024-12-31"  # 運用モデルの学習の終わり


def lgbm_grid() -> list[dict[str, float]]:
    """設定の候補（単純な順: 葉が少ない → 葉の最小件数が多い → L2 が強い）。"""
    return [
        {"num_leaves": leaves, "min_child_samples": min_child, "reg_lambda": l2}
        for leaves in LGBM_PARAM_GRID["num_leaves"]
        for min_child in LGBM_PARAM_GRID["min_child_samples"]
        for l2 in LGBM_PARAM_GRID["reg_lambda"]
    ]


def make_lgbm(feature_set: FeatureSet, params: dict[str, float], n_estimators: int) -> Pipeline:
    """カテゴリは固定一覧の OrdinalEncoder（一覧に無い値は欠損）→ LightGBM のカテゴリ特徴量として渡す。

    騎手・調教師・馬の生のIDは入力に含めない（カテゴリ数はすべて255以下）。数値の欠損は NaN のまま渡す。
    """
    from lightgbm import LGBMClassifier

    for name in feature_set.categorical:
        if len(_CATEGORIES[name]) > MAX_CATEGORY_LEVELS:
            raise KeibaAIError(f"カテゴリ「{name}」の種類が{MAX_CATEGORY_LEVELS}を超えています。")
    encoder = OrdinalEncoder(
        categories=[list(_CATEGORIES[name]) for name in feature_set.categorical],
        handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan, dtype=np.float64,
    )
    preprocess = ColumnTransformer(
        [("categorical", encoder, list(feature_set.categorical)), ("numeric", "passthrough", list(feature_set.numeric))],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    settings = {**LGBM_FIXED_PARAMS, **params, "n_estimators": int(n_estimators)}
    return Pipeline([("preprocess", preprocess), ("model", LGBMClassifier(**settings))])


def _fit_kwargs(feature_set: FeatureSet) -> dict[str, object]:
    return {"model__categorical_feature": list(feature_set.categorical)}


def fit_lgbm(feature_set: FeatureSet, params: dict[str, float], rows: pd.DataFrame) -> Pipeline:
    model = make_lgbm(feature_set, {k: params[k] for k in LGBM_PARAM_GRID}, int(params["n_estimators"]))
    return model.fit(model_input(rows, feature_set), rows["target"].to_numpy(), **_fit_kwargs(feature_set))


def _period(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return frame[(frame["race_date"] >= start) & (frame["race_date"] <= end)].reset_index(drop=True)


def _require(part: pd.DataFrame, label: str) -> None:
    if part.empty or part["target"].nunique() < 2:
        raise InsufficientDataError(f"{label}のデータが足りません（勝ち馬と負け馬の両方が必要です）。")


def select_lgbm(feature_set: FeatureSet, fit_rows: pd.DataFrame, select_rows: pd.DataFrame) -> dict[str, object]:
    """各設定を1回学習し（2023年の行単位 Log Loss で打ち切り）、25本ごとの2023年レース内正規化 Log Loss で本数を選ぶ。"""
    import lightgbm as lgb

    codes = pd.factorize(select_rows["race_id"])[0]
    y = select_rows["target"].to_numpy()
    x_fit = model_input(fit_rows, feature_set)
    x_select = model_input(select_rows, feature_set)
    results = []
    for order, params in enumerate(lgbm_grid()):
        started = time.perf_counter()
        model = make_lgbm(feature_set, params, int(LGBM_FIXED_PARAMS["n_estimators"]))  # type: ignore[call-overload]
        preprocess = model.named_steps["preprocess"].fit(x_fit)
        xt_fit, xt_select = preprocess.transform(x_fit), preprocess.transform(x_select)
        booster = model.named_steps["model"]
        booster.fit(xt_fit, fit_rows["target"].to_numpy(), eval_X=(xt_select,), eval_y=(y,), eval_metric="binary_logloss",
                    categorical_feature=list(feature_set.categorical),
                    callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        trained = int(booster.booster_.current_iteration())
        checkpoints = sorted({*range(CHECKPOINT_EVERY, trained + 1, CHECKPOINT_EVERY), trained})
        losses = [(k, race_normalized_log_loss(codes, y, booster.predict_proba(xt_select, num_iteration=k)[:, 1])) for k in checkpoints]
        best_k, best_loss = min(losses, key=lambda item: (item[1], item[0]))
        results.append({
            "order": order, "params": params, "best_n_estimators": int(best_k), "best_select_log_loss_p": float(best_loss),
            "trained_iterations": trained, "curve": [{"n_estimators": k, "log_loss_p": float(v)} for k, v in losses[::4]],
            "seconds": round(time.perf_counter() - started, 1),
        })
    best = min(float(r["best_select_log_loss_p"]) for r in results)
    chosen = min((r for r in results if float(r["best_select_log_loss_p"]) <= best + SELECTION_TIE_TOLERANCE),
                 key=lambda r: int(r["order"]))
    return {
        "rule": ("各設定の木の本数は2023年のレース内正規化 q/Σq（補正前）の Log Loss が最小になる本数（25本刻み）。設定はその最小値が"
                 f"最も小さいもの。差が{SELECTION_TIE_TOLERANCE}以下なら単純な設定（葉が少ない→葉の最小件数が多い→L2が強い）を優先。"),
        "candidates": results,
        "selected_params": {**chosen["params"], "n_estimators": int(chosen["best_n_estimators"])},  # type: ignore[dict-item]
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> str:
    data = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@dataclass
class LgbmResult:
    model_dir: Path
    version: str
    metadata: dict[str, object]


def save_lgbm_model(
    dataset: pd.DataFrame, *, models_dir: Path, role: str, fit_to: str, selection: dict[str, object],
    periods: LgbmPeriods = LgbmPeriods(), data_info: dict[str, object] | None = None, now: datetime | None = None,
) -> LgbmResult:
    """選んだ設定で fit_from〜fit_to を学習して保存する。α は 2019年〜fit_to の年の時系列 out-of-fold で決める。

    role: "dev"（2023年まで学習。2024年の開発用比較）/ "final"（2024年まで学習。運用・2025年以降の評価）。
    fit_to より後の行を渡すと止める。
    """
    if (dataset["race_date"] > fit_to).any():
        raise KeibaAIError(f"学習には {fit_to} までの行だけを渡してください。")
    feature_set = get_feature_set(V3_VERSION)
    train = _period(dataset, periods.fit_from, fit_to)
    _require(train, "学習期間")
    params: dict[str, float] = selection["selected_params"]  # type: ignore[assignment]
    created = (now or datetime.now()).astimezone()
    short = "dev" if role == "dev" else "final"
    version = f"{MODEL_FAMILY_LGBM}-v3-{short}-to{fit_to[:4]}-{created:%Y%m%d-%H%M%S}"
    model_dir = models_dir / version
    model_dir.mkdir(parents=True, exist_ok=False)

    started = time.perf_counter()
    oof, folds = temporal_out_of_fold(
        train, fit_predict=lambda fit, rows: predict_q(fit_lgbm(feature_set, params, fit), feature_set, rows),
        first_year=periods.oof_first_year, last_year=int(fit_to[:4]),
    )
    calibration = fit_power_calibration(oof)
    calibration.folds = folds
    calibration_seconds = time.perf_counter() - started
    selection_payload = {
        "created_at": created.isoformat(timespec="seconds"),
        "role": role,
        "periods": asdict(periods),
        "feature_set_version": feature_set.version,
        "feature_definition_sha256": feature_set.definition_sha256(),
        "features": list(feature_set.feature_names),
        "parameter_selection": selection,
        "calibration": {**calibration.as_dict(),
                        "fit_data_note": f"α は {periods.oof_first_year + 1}〜{fit_to[:4]}年の時系列 out-of-fold 予測だけで決める。"},
        "oof_sha256": frame_hash(oof[["race_id", "horse_number", "q", "fold_predict_year"]]),
    }
    selection_sha256 = _write_json(model_dir / "selection.json", selection_payload)

    fit_started = time.perf_counter()
    model = fit_lgbm(feature_set, params, train)
    fit_seconds = time.perf_counter() - fit_started
    joblib.dump(model, model_dir / "model.joblib")
    booster = model.named_steps["model"]
    importance = sorted(zip(feature_set.categorical + feature_set.numeric,
                            booster.booster_.feature_importance(importance_type="gain").tolist(), strict=True),
                        key=lambda item: -item[1])
    import lightgbm

    metadata: dict[str, object] = {
        "version": version,
        "model_family": MODEL_FAMILY_LGBM,
        "feature_set_version": feature_set.version,
        "feature_definition_sha256": feature_set.definition_sha256(),
        "role": role,
        "created_at": created.isoformat(timespec="seconds"),
        "status": "v3 LightGBM（本番モデル設定 config/production_model.json は変更していない）",
        "model": "scikit-learn Pipeline（固定一覧の OrdinalEncoder / LightGBM LGBMClassifier）＋レース内 power scaling",
        "features": spec_records(),
        "numeric_features": list(feature_set.numeric),
        "categorical_features": list(feature_set.categorical),
        "params": params,
        "lgbm_fixed_params": LGBM_FIXED_PARAMS,
        "jockey_empirical_bayes": EB_PRIOR_NOTE,
        "training_period": {"from": periods.fit_from, "to": fit_to},
        "training_data_version": f"jv-history-{periods.history_start}-to-{fit_to}",
        "periods": asdict(periods),
        "calibration": {"formula": CALIBRATION_FORMULA, "alpha": calibration.alpha},
        "ev_rule": None,
        "ev_rule_status": "未選択（期待値 = 補正後勝率 × 単勝オッズ の参考表示）",
        "selection_file": "selection.json",
        "selection_sha256": selection_sha256,
        "model_file": "model.joblib",
        "model_sha256": _sha256_file(model_dir / "model.joblib"),
        "train_sha256": frame_hash(train.loc[:, [*KEY_COLUMNS, *feature_set.feature_names, "target"]]),
        "feature_importance_gain_top20": importance[:20],
        "data": {**(data_info or {}), "train_rows": int(len(train)), "train_races": int(train["race_id"].nunique()),
                 "max_race_date_used": str(train["race_date"].max())},
        "timing_seconds": {"calibration_oof": round(calibration_seconds, 1), "final_fit": round(fit_seconds, 1)},
        "versions": {**package_versions(), "lightgbm": lightgbm.__version__},
    }
    _write_json(model_dir / "metadata.json", metadata)
    return LgbmResult(model_dir=model_dir, version=version, metadata=metadata)
