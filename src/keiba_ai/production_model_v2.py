"""jv-features-v2 の比較用モデル（ロジスティック回帰 / HistGradientBoosting）の学習・保存・読込・予測（開発中・本番未昇格）。

保存先は models/v2/<実行ID>/<版>/（メインの models/production は使わない）。版名は方式と特徴量版を含む:
win-logreg-v1-<日時> / win-logreg-v2-<日時> / win-hgb-v2-<日時>（比較専用の除外版は ...-v2notrack-<日時>）。
metadata.json には model_family と feature_set_version を必ず記録する（production_selection の照合形式）。

期間（結果を見る前に固定。ランダム分割はしない。2025年は読まない）:
- 2017年          : 履歴準備（過去走・騎手成績の集計だけ）
- 2018〜2022年で学習 → 2023年で比較: ロジスティック回帰の C、HGB のハイパーパラメータと反復回数を選ぶ
- 2019〜2023年の時系列 out-of-fold（各年を前年までで学習したモデルで予測）だけで power scaling の α を決める
- 2018〜2023年で学習したモデルを保存し、2024年の開発用比較（production_comparison_v2）で1回だけ評価する
  （2024年は選択にも補正にも使わない。2024年は開発用の検証で、未使用ホールドアウトではない）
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from keiba_ai.errors import InsufficientDataError, KeibaAIError
from keiba_ai.feature_sets import KEY_COLUMNS, FeatureSet, get_feature_set
from keiba_ai.production_calibration import (
    CALIBRATION_FORMULA,
    fit_power_calibration,
    power_normalize,
    temporal_out_of_fold,
)
from keiba_ai.production_features import frame_hash
from keiba_ai.production_features_v2 import (
    FEATURE_SPECS_V2,
    FIXED_CATEGORIES,
    TRACK_CONDITION_PROVENANCE,
    assert_model_columns_v2,
)
from keiba_ai.production_features import FEATURE_SET_VERSION as V1_VERSION
from keiba_ai.production_model import C_CANDIDATES, C_TIE_TOLERANCE, MAX_ITER, _json_default, make_pipeline, package_versions

MODEL_FAMILY_LOGREG = "win-logreg"
MODEL_FAMILY_HGB = "win-hgb"
DEFAULT_MODELS_DIR_V2 = Path("models") / "v2"
DEV_DATA_TO = "2024-12-31"  # 比較・学習で読み込む最終開催日（2025年は読まない）

HGB_FIXED_PARAMS: dict[str, object] = {
    "loss": "log_loss",
    "learning_rate": 0.05,
    "max_iter": 1500,  # 反復回数の上限。実際の反復回数は2023年の時系列検証で選ぶ
    "early_stopping": False,  # 内部のランダム検証分割を使わない
    "random_state": 20240101,  # ビン境界のサブサンプルなどの乱数を固定
    "max_bins": 255,
    "class_weight": None,
}
HGB_PARAM_GRID: dict[str, tuple[float, ...]] = {
    "max_leaf_nodes": (15, 31),
    "min_samples_leaf": (200, 1000),
    "l2_regularization": (1.0, 10.0),
}
SELECTION_TIE_TOLERANCE = C_TIE_TOLERANCE  # 2023年の Log Loss の差がこれ以下なら単純な設定を優先
SELECTION_METRIC = "2023年のレース内正規化 q/Σq（補正前）の Log Loss"
MAX_CATEGORY_LEVELS = 255


@dataclass(frozen=True)
class ComparisonPeriods:
    history_start: str = "2017-01-01"
    fit_from: str = "2018-01-01"
    select_fit_to: str = "2022-12-31"
    select_from: str = "2023-01-01"
    select_to: str = "2023-12-31"
    oof_first_year: int = 2018  # 2019〜2023年を予測
    final_fit_to: str = "2023-12-31"
    dev_eval_from: str = "2024-01-01"
    dev_eval_to: str = DEV_DATA_TO


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    family: str
    feature_set_version: str
    role: str  # "candidate"（比較する3候補）/ "ablation"（馬場特徴量の追加効果を見る除外版）
    short: str  # 版名に入れる特徴量版

    def version_name(self, created: datetime) -> str:
        return f"{self.family}-{self.short}-{created:%Y%m%d-%H%M%S}"


CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec("logreg-v1", MODEL_FAMILY_LOGREG, V1_VERSION, "candidate", "v1"),
    CandidateSpec("logreg-v2", MODEL_FAMILY_LOGREG, "jv-features-v2", "candidate", "v2"),
    CandidateSpec("hgb-v2", MODEL_FAMILY_HGB, "jv-features-v2", "candidate", "v2"),
    CandidateSpec("logreg-v2notrack", MODEL_FAMILY_LOGREG, "jv-features-v2-notrack", "ablation", "v2notrack"),
    CandidateSpec("hgb-v2notrack", MODEL_FAMILY_HGB, "jv-features-v2-notrack", "ablation", "v2notrack"),
)


def get_candidate(name: str) -> CandidateSpec:
    for candidate in CANDIDATES:
        if candidate.name == name:
            return candidate
    raise KeibaAIError(f"登録されていない候補です: {name}（登録済み: {', '.join(c.name for c in CANDIDATES)}）")


def hgb_grid() -> list[dict[str, float]]:
    """ハイパーパラメータ候補（単純な順: 葉の数が少ない→葉の最小件数が多い→L2 が強い）。"""
    rows = [
        {"max_leaf_nodes": leaves, "min_samples_leaf": min_leaf, "l2_regularization": l2}
        for leaves in sorted(HGB_PARAM_GRID["max_leaf_nodes"])
        for min_leaf in sorted(HGB_PARAM_GRID["min_samples_leaf"], reverse=True)
        for l2 in sorted(HGB_PARAM_GRID["l2_regularization"], reverse=True)
    ]
    return rows


# ---- パイプライン ----------------------------------------------------------------------------------------


def make_logreg(feature_set: FeatureSet, c: float) -> Pipeline:
    """v1 と同じ構成（欠損補完・標準化 / OneHot / L2 ロジスティック回帰）。v1 の特徴量セットは v1 の make_pipeline そのもの。"""
    if feature_set.version == V1_VERSION:
        return make_pipeline(c)
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                              ("scale", StandardScaler())]), list(feature_set.numeric)),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(feature_set.categorical)),
    ])
    return Pipeline([("preprocess", preprocess), ("model", LogisticRegression(C=c, max_iter=MAX_ITER))])


def make_hgb(feature_set: FeatureSet, params: dict[str, float], max_iter: int) -> Pipeline:
    """カテゴリは固定一覧の OrdinalEncoder（一覧に無い値は欠損）で整数化し、categorical_features に名前で明示する。

    One-Hot は使わない。数値の欠損は NaN のまま HGB に渡す。early_stopping=False、random_state 固定、class_weight なし。
    騎手・調教師・馬の生のIDは入力に含めない（カテゴリ数はすべて255以下）。
    """
    for name in feature_set.categorical:
        if len(FIXED_CATEGORIES[name]) > MAX_CATEGORY_LEVELS:
            raise KeibaAIError(f"カテゴリ「{name}」の種類が{MAX_CATEGORY_LEVELS}を超えています。")
    encoder = OrdinalEncoder(
        categories=[list(FIXED_CATEGORIES[name]) for name in feature_set.categorical],
        handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan, dtype=np.float64,
    )
    preprocess = ColumnTransformer(
        [("categorical", encoder, list(feature_set.categorical)), ("numeric", "passthrough", list(feature_set.numeric))],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    settings = {**HGB_FIXED_PARAMS, **params, "max_iter": int(max_iter)}
    model = HistGradientBoostingClassifier(**settings, categorical_features=list(feature_set.categorical))  # type: ignore[arg-type]
    return Pipeline([("preprocess", preprocess), ("model", model)])


def model_input(frame: pd.DataFrame, feature_set: FeatureSet) -> pd.DataFrame:
    x = frame.loc[:, list(feature_set.feature_names)]
    assert_model_columns_v2(list(x.columns), feature_set.feature_names)  # 着順・オッズ・払戻などが入っていないこと
    return x


def predict_q(model: Pipeline, feature_set: FeatureSet, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(model_input(frame, feature_set))[:, 1]


def _fit(family: str, feature_set: FeatureSet, params: dict[str, float], rows: pd.DataFrame) -> Pipeline:
    if family == MODEL_FAMILY_LOGREG:
        model = make_logreg(feature_set, float(params["C"]))
    else:
        grid_params = {k: params[k] for k in HGB_PARAM_GRID}
        model = make_hgb(feature_set, grid_params, int(params["max_iter"]))
    return model.fit(model_input(rows, feature_set), rows["target"].to_numpy())


# ---- 選択（2018〜2022年で学習 → 2023年） ---------------------------------------------------------------------


def race_normalized_log_loss(race_codes: np.ndarray, y: np.ndarray, q: np.ndarray) -> float:
    totals = np.bincount(race_codes, weights=q)
    p = np.clip(q / totals[race_codes], 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _period(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return frame[(frame["race_date"] >= start) & (frame["race_date"] <= end)].reset_index(drop=True)


def _require(part: pd.DataFrame, label: str) -> None:
    if part.empty or part["target"].nunique() < 2:
        raise InsufficientDataError(f"{label}のデータが足りません（勝ち馬と負け馬の両方が必要です）。")


def select_logreg(feature_set: FeatureSet, fit_rows: pd.DataFrame, select_rows: pd.DataFrame) -> dict[str, object]:
    codes = pd.factorize(select_rows["race_id"])[0]
    y = select_rows["target"].to_numpy()
    scores = []
    for c in C_CANDIDATES:
        started = time.perf_counter()
        model = make_logreg(feature_set, c).fit(model_input(fit_rows, feature_set), fit_rows["target"].to_numpy())
        q = predict_q(model, feature_set, select_rows)
        scores.append({"C": c, "select_log_loss_p": race_normalized_log_loss(codes, y, q),
                       "iterations": int(model.named_steps["model"].n_iter_[0]),
                       "fit_seconds": round(time.perf_counter() - started, 1)})
    best = min(float(s["select_log_loss_p"]) for s in scores)
    selected = min(float(s["C"]) for s in scores if float(s["select_log_loss_p"]) <= best + SELECTION_TIE_TOLERANCE)
    return {"rule": f"{SELECTION_METRIC}が最小の C。差が{SELECTION_TIE_TOLERANCE}以下なら小さい C。",
            "candidates": scores, "selected_params": {"C": selected}}


def select_hgb(feature_set: FeatureSet, fit_rows: pd.DataFrame, select_rows: pd.DataFrame) -> dict[str, object]:
    """各設定を上限1500回で1回だけ学習し、staged_predict_proba で反復ごとの2023年 Log Loss を計算して反復回数を選ぶ。"""
    codes = pd.factorize(select_rows["race_id"])[0]
    y = select_rows["target"].to_numpy()
    x_select = model_input(select_rows, feature_set)
    results = []
    for order, params in enumerate(hgb_grid()):
        started = time.perf_counter()
        model = make_hgb(feature_set, params, int(HGB_FIXED_PARAMS["max_iter"]))  # type: ignore[call-overload]
        model.fit(model_input(fit_rows, feature_set), fit_rows["target"].to_numpy())
        fit_seconds = time.perf_counter() - started
        transformed = model[:-1].transform(x_select)
        losses = np.array([race_normalized_log_loss(codes, y, proba[:, 1])
                           for proba in model.named_steps["model"].staged_predict_proba(transformed)])
        best_index = int(np.argmin(losses))  # 同じ値なら最初（反復回数の少ない方）
        results.append({
            "order": order, "params": params, "best_iterations": best_index + 1, "best_select_log_loss_p": float(losses[best_index]),
            "select_log_loss_p_at_max_iter": float(losses[-1]), "trained_iterations": int(model.named_steps["model"].n_iter_),
            "loss_curve_every_50": [{"iterations": i + 1, "log_loss_p": float(losses[i])} for i in range(49, len(losses), 50)],
            "fit_seconds": round(fit_seconds, 1), "total_seconds": round(time.perf_counter() - started, 1),
        })
    best = min(float(r["best_select_log_loss_p"]) for r in results)
    chosen = min((r for r in results if float(r["best_select_log_loss_p"]) <= best + SELECTION_TIE_TOLERANCE),
                 key=lambda r: int(r["order"]))
    return {
        "rule": (f"各設定の反復回数は{SELECTION_METRIC}が最小になる反復（同値は少ない方）。設定は、その最小値が最も小さいもの。"
                 f"差が{SELECTION_TIE_TOLERANCE}以下なら単純な設定（葉の数が少ない→葉の最小件数が多い→L2が強い）を優先。"),
        "candidates": results,
        "selected_params": {**chosen["params"], "max_iter": int(chosen["best_iterations"])},  # type: ignore[dict-item]
    }


# ---- 学習と保存 ------------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> str:
    data = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def feature_records(feature_set: FeatureSet) -> list[dict[str, object]]:
    specs = {s.name: asdict(s) for s in FEATURE_SPECS_V2}
    return [specs[name] for name in feature_set.feature_names]


def training_columns(feature_set: FeatureSet) -> list[str]:
    return [*KEY_COLUMNS, *feature_set.feature_names, "target"]


@dataclass
class CandidateResult:
    model_dir: Path
    version: str
    metadata: dict[str, object]


def fit_candidate(
    dataset: pd.DataFrame, candidate: CandidateSpec, *, run_dir: Path, run_id: str, plan_sha256: str,
    periods: ComparisonPeriods = ComparisonPeriods(), data_info: dict[str, object] | None = None,
    now: datetime | None = None,
) -> CandidateResult:
    """1候補について、2023年でのパラメータ選択 → 時系列 out-of-fold で α → 2018〜2023年で学習・保存。

    2024年以降の行を渡すと止める（2024年は開発用比較で1回だけ使う。候補の学習・選択・補正には使わない）。
    """
    if (dataset["race_date"] > periods.final_fit_to).any():
        raise KeibaAIError(f"候補の学習には {periods.final_fit_to} までの行だけを渡してください（2024年は比較で1回だけ使います）。")
    feature_set = get_feature_set(candidate.feature_set_version)
    started = time.perf_counter()
    fit_rows = _period(dataset, periods.fit_from, periods.select_fit_to)
    select_rows = _period(dataset, periods.select_from, periods.select_to)
    train = _period(dataset, periods.fit_from, periods.final_fit_to)
    _require(fit_rows, "選択用の学習期間")
    _require(select_rows, "選択用の比較期間（2023年）")
    created = (now or datetime.now()).astimezone()
    version = candidate.version_name(created)
    model_dir = run_dir / version
    model_dir.mkdir(parents=True, exist_ok=False)

    if candidate.family == MODEL_FAMILY_LOGREG:
        selection = select_logreg(feature_set, fit_rows, select_rows)
    else:
        selection = select_hgb(feature_set, fit_rows, select_rows)
    params: dict[str, float] = selection["selected_params"]  # type: ignore[assignment]
    selection_seconds = time.perf_counter() - started

    calibration_started = time.perf_counter()
    oof, folds = temporal_out_of_fold(
        train, fit_predict=lambda fit, rows: predict_q(_fit(candidate.family, feature_set, params, fit), feature_set, rows),
        first_year=periods.oof_first_year, last_year=int(periods.final_fit_to[:4]),
    )
    calibration = fit_power_calibration(oof)
    calibration.folds = folds
    calibration_seconds = time.perf_counter() - calibration_started

    selection_payload = {
        "run_id": run_id,
        "candidate": asdict(candidate),
        "created_at": created.isoformat(timespec="seconds"),
        "note": "2024年の開発用比較より前に保存した設定。2024年は選択・補正に使っていない。",
        "periods": asdict(periods),
        "feature_set_version": feature_set.version,
        "feature_definition_sha256": feature_set.definition_sha256(),
        "features": list(feature_set.feature_names),
        "parameter_selection": selection,
        "calibration": {**calibration.as_dict(),
                        "fit_data_note": "α は2019〜2023年の時系列 out-of-fold 予測だけで決める（2024年は使わない）。"},
        "oof_sha256": frame_hash(oof[["race_id", "horse_number", "q", "fold_predict_year"]]),
    }
    selection_sha256 = _write_json(model_dir / "selection.json", selection_payload)

    final_started = time.perf_counter()
    model = _fit(candidate.family, feature_set, params, train)
    final_seconds = time.perf_counter() - final_started
    joblib.dump(model, model_dir / "model.joblib")
    metadata: dict[str, object] = {
        "version": version,
        "model_family": candidate.family,
        "feature_set_version": feature_set.version,
        "feature_definition_sha256": feature_set.definition_sha256(),
        "candidate": candidate.name,
        "role": candidate.role,
        "run_id": run_id,
        "comparison_plan_sha256": plan_sha256,
        "created_at": created.isoformat(timespec="seconds"),
        "status": "開発中・本番未昇格（set-production-model は実行しない）",
        "model": ("scikit-learn Pipeline（SimpleImputer+StandardScaler / OneHotEncoder / LogisticRegression L2）＋レース内 power scaling"
                  if candidate.family == MODEL_FAMILY_LOGREG else
                  "scikit-learn Pipeline（固定一覧の OrdinalEncoder / HistGradientBoostingClassifier）＋レース内 power scaling"),
        "features": feature_records(feature_set),  # v1 の metadata と同じ形式（name・kind などの辞書の一覧）
        "numeric_features": list(feature_set.numeric),
        "categorical_features": list(feature_set.categorical),
        "params": params,
        "hgb_fixed_params": HGB_FIXED_PARAMS if candidate.family == MODEL_FAMILY_HGB else None,
        "training_period": {"from": periods.fit_from, "to": periods.final_fit_to,
                            "note": "パラメータは2018〜2022年で学習したモデルの2023年成績で選択。α は2019〜2023年の時系列 out-of-fold 予測で決定。"
                                    "保存したモデルは2018〜2023年で学習（2024年の開発用比較に使う）。"},
        "periods": asdict(periods),
        "calibration": {"formula": CALIBRATION_FORMULA, "alpha": calibration.alpha},
        "ev_rule": None,
        "ev_rule_status": "未選択（v2 の比較では期待値購入ルールを再選択しない）",
        "track_condition_provenance": TRACK_CONDITION_PROVENANCE if feature_set.version != V1_VERSION else None,
        "selection_file": "selection.json",
        "selection_sha256": selection_sha256,
        "model_file": "model.joblib",
        "model_sha256": _sha256_file(model_dir / "model.joblib"),
        "train_sha256": frame_hash(train.loc[:, training_columns(feature_set)]),
        "data": {**(data_info or {}), "train_rows": int(len(train)), "train_races": int(train["race_id"].nunique()),
                 "max_race_date_used": str(dataset["race_date"].max()),
                 "dev_2024_status": "2024年は開発用の検証（未使用ホールドアウトではない）。2025年は読み込んでいない。"},
        "timing_seconds": {"selection": round(selection_seconds, 1), "calibration_oof": round(calibration_seconds, 1),
                           "final_fit": round(final_seconds, 1)},
        "versions": package_versions(),
    }
    if candidate.family == MODEL_FAMILY_LOGREG:
        metadata["final_model_iterations"] = int(model.named_steps["model"].n_iter_[0])
    else:
        metadata["final_model_iterations"] = int(model.named_steps["model"].n_iter_)
    _write_json(model_dir / "metadata.json", metadata)
    return CandidateResult(model_dir=model_dir, version=version, metadata=metadata)


# ---- 読込・予測 ------------------------------------------------------------------------------------------


@dataclass
class ModelBundleV2:
    model_dir: Path
    metadata: dict[str, object]
    model: Pipeline

    @property
    def version(self) -> str:
        return str(self.metadata["version"])

    @property
    def feature_set(self) -> FeatureSet:
        return get_feature_set(str(self.metadata["feature_set_version"]))

    @property
    def calibration_alpha(self) -> float:
        return float(self.metadata["calibration"]["alpha"])  # type: ignore[index]


def verify_artifacts_v2(model_dir: Path, metadata: dict[str, object]) -> None:
    for file_key, hash_key in (("selection_file", "selection_sha256"), ("model_file", "model_sha256")):
        path = model_dir / str(metadata[file_key])
        if _sha256_file(path) != metadata[hash_key]:
            raise KeibaAIError(f"{path.name} が学習時から変更されています（SHA-256 不一致）。")
    for key in ("model_family", "feature_set_version", "feature_definition_sha256"):
        if not metadata.get(key):
            raise KeibaAIError(f"v2 のモデルではありません（metadata に {key} がありません）: {model_dir}")
    feature_set = get_feature_set(str(metadata["feature_set_version"]))
    if [f["name"] for f in metadata["features"]] != list(feature_set.feature_names):  # type: ignore[attr-defined, index]
        raise KeibaAIError("保存済みモデルの特徴量一覧が、特徴量セットの登録と一致しません。")
    if metadata["feature_definition_sha256"] != feature_set.definition_sha256():
        raise KeibaAIError("保存済みモデルの特徴量定義ハッシュが、現在のコードと一致しません。")


def load_bundle_v2(model_dir: Path, *, verify: bool = True) -> ModelBundleV2:
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if verify:
        verify_artifacts_v2(model_dir, metadata)
    return ModelBundleV2(model_dir=model_dir, metadata=metadata, model=joblib.load(model_dir / "model.joblib"))


def find_model_dir_v2(models_dir: Path, version: str) -> Path:
    """models/v2/<実行ID>/<版>/ または models/v2/<版>/ から版を探す（1件だけ見つかったときだけ返す）。"""
    matches = [p for p in (models_dir / version, *models_dir.glob(f"*/{version}"))
               if (p / "metadata.json").is_file() and (p / "model.joblib").is_file()]
    unique = sorted({p.resolve() for p in matches})
    if len(unique) != 1:
        raise KeibaAIError(f"モデル {version} が {models_dir} に{'ありません' if not unique else '複数あります'}。")
    return unique[0]


def predict_frame_v2(bundle: ModelBundleV2, features: pd.DataFrame) -> pd.DataFrame:
    q = predict_q(bundle.model, bundle.feature_set, features)
    result = features.loc[:, list(KEY_COLUMNS)].copy()
    result["q"] = q
    result["p"] = power_normalize(result["race_id"], q, bundle.calibration_alpha)
    return result
