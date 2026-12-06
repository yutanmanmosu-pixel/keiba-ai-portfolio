"""本番用勝率モデル（正則化付き二値ロジスティック回帰）の学習・保存・最終テスト・予測。

期間（仕様 8章。ランダム分割はしない）:
- 2017年      : 履歴準備（学習対象にしない。過去走の集計にだけ使う）
- 2018〜2023年: 学習
- 2024年      : 検証。C・確率補正の比較・期待値購入ルールをここだけで選び、選択結果とハッシュを保存する
- 2025年      : 最終テスト。設定を固定した後に1回だけ実行する（再実行は明示的なオプションが必要）

手順（train_production。2024年までのデータだけを受け取り、2025年の行があれば止まる）:
1. C を選ぶ: 2018〜2023年で学習し、2024年の Log Loss（補正前 q/Σq）で比べる
2. 確率補正: 2019〜2023年の時系列 out-of-fold 予測（各年をその前年までで学習したモデルで予測）だけで α を決める
3. 補正前後を2024年で比べ、期待値購入ルールの候補（閾値×オッズ上限）を2024年だけで比較して採否を決める
4. 設定（selection.json）を保存してから、2018〜2024年で最終モデルを学習して保存する
run_final_test は保存済みの設定のハッシュを確かめてから2025年を評価する。
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from keiba_ai.errors import InsufficientDataError, KeibaAIError
from keiba_ai.metrics import normalize_within_race, probability_metrics
from keiba_ai.production_calibration import fit_power_calibration, power_normalize, temporal_out_of_fold
from keiba_ai.production_eval import (
    EV_THRESHOLD_CANDIDATES,
    MIN_BETS,
    ODDS_CAP_CANDIDATES,
    RULE_ADOPTION_CRITERIA,
    RULE_DEFINITION,
    add_probabilities,
    evaluate_period,
    format_period_report,
    odds_band_report,
    probability_report,
    select_rule,
)
from keiba_ai.production_features import (
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    FEATURE_SET_VERSION,
    FEATURE_SPECS,
    NUMERIC_FEATURES,
    assert_model_columns,
    frame_hash,
)

MODEL_FAMILY = "win-logreg"
C_CANDIDATES: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
C_TIE_TOLERANCE = 1e-4  # 2024年の Log Loss（補正前 q/Σq）の差がこれ以下なら小さい C を優先
MAX_ITER = 2000
DEFAULT_MODELS_DIR = Path("models") / "production"
FINAL_TEST_LOG = "final_test_log.jsonl"


@dataclass(frozen=True)
class Periods:
    history_start: str = "2017-01-01"
    train_from: str = "2018-01-01"
    train_to: str = "2023-12-31"
    valid_from: str = "2024-01-01"
    valid_to: str = "2024-12-31"
    test_from: str = "2025-01-01"
    test_to: str = "2025-12-31"


@dataclass(frozen=True)
class SelectionPolicy:
    c_candidates: tuple[float, ...] = C_CANDIDATES
    thresholds: tuple[float, ...] = EV_THRESHOLD_CANDIDATES
    odds_caps: tuple[float | None, ...] = ODDS_CAP_CANDIDATES
    min_bets: int = MIN_BETS


def make_pipeline(c: float) -> Pipeline:
    """欠損補完・標準化（数値）、OneHot（カテゴリ。未知の値は無視）、ロジスティック回帰を1つの Pipeline にする。

    前処理は fit したデータ（学習期間）だけから決まる。class_weight やオーバーサンプリングは使わない。
    """
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                              ("scale", StandardScaler())]), list(NUMERIC_FEATURES)),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
    ])
    return Pipeline([("preprocess", preprocess), ("model", LogisticRegression(C=c, max_iter=MAX_ITER))])


def model_input(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.loc[:, list(FEATURE_NAMES)]
    assert_model_columns(list(x.columns))  # 着順・オッズ・払戻などが入っていないことを学習・予測の直前に確認
    return x


def predict_q(model: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(model_input(frame))[:, 1]


def _period(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return frame[(frame["race_date"] >= start) & (frame["race_date"] <= end)].reset_index(drop=True)


def _require(part: pd.DataFrame, label: str) -> None:
    if part.empty or part["target"].nunique() < 2:
        raise InsufficientDataError(f"{label}のデータが足りません（勝ち馬と負け馬の両方が必要です）。",
                                    "backfill-history で対象期間を取得してから build-features を実行してください。")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> str:
    data = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    path.write_bytes(data)  # 改行を変換させず、ファイルの中身とハッシュを一致させる
    return hashlib.sha256(data).hexdigest()


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value))


def package_versions() -> dict[str, str]:
    return {"python": sys.version.split()[0], **{p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "joblib")}}


def coefficients(model: Pipeline) -> list[dict[str, object]]:
    names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = model.named_steps["model"].coef_[0]
    rows = [{"input": str(n), "coefficient": float(c)} for n, c in zip(names, coefs)]
    return sorted(rows, key=lambda r: -abs(float(r["coefficient"])))  # type: ignore[arg-type]


def contributions(model: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    """各馬の入力寄与 = 係数 × 変換後の入力（標準化後の数値、OneHot）。モデル内部の判断材料で、因果関係ではない。"""
    transformed = model.named_steps["preprocess"].transform(model_input(frame))
    matrix = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    names = model.named_steps["preprocess"].get_feature_names_out()
    return pd.DataFrame(matrix * model.named_steps["model"].coef_[0], columns=[str(n) for n in names], index=frame.index)


# ---- 学習（2024年までのデータだけを使う） --------------------------------------------------------------


@dataclass
class TrainingResult:
    model_dir: Path
    version: str
    metadata: dict[str, object]
    validation_report: dict[str, object]


def train_production(
    dataset: pd.DataFrame,
    *,
    models_dir: Path,
    periods: Periods = Periods(),
    policy: SelectionPolicy = SelectionPolicy(),
    data_info: dict[str, object] | None = None,
    now: datetime | None = None,
) -> TrainingResult:
    """C・確率補正・期待値購入ルールを2024年までで決め、設定を保存してから2018〜2024年で最終モデルを学習・保存する。"""
    if (dataset["race_date"] > periods.valid_to).any():
        raise KeibaAIError(
            f"学習には {periods.valid_to} までのデータだけを渡してください（最終テスト期間の結果を読まないため）。"
        )
    started = time.perf_counter()
    train = _period(dataset, periods.train_from, periods.train_to)
    valid = _period(dataset, periods.valid_from, periods.valid_to)
    _require(train, f"学習期間（{periods.train_from}〜{periods.train_to}）")
    _require(valid, f"検証期間（{periods.valid_from}〜{periods.valid_to}）")
    created = (now or datetime.now()).astimezone()
    version_name = f"{MODEL_FAMILY}-{created:%Y%m%d-%H%M%S}"
    model_dir = models_dir / version_name
    model_dir.mkdir(parents=True, exist_ok=False)

    # 1. C の選択（補正前の q/Σq で比べる。補正は C を決めた後に行う）
    c_scores: list[dict[str, object]] = []
    fitted: dict[float, Pipeline] = {}
    y_valid = valid["target"].to_numpy()
    for c in policy.c_candidates:
        fit_started = time.perf_counter()
        model = make_pipeline(c).fit(model_input(train), train["target"])
        q = predict_q(model, valid)
        p = normalize_within_race(valid["race_id"], q)
        fitted[c] = model
        c_scores.append({
            "C": c,
            "valid_log_loss_p": probability_metrics(y_valid, p)["log_loss"],
            "valid_log_loss_q": probability_metrics(y_valid, q)["log_loss"],
            "iterations": int(model.named_steps["model"].n_iter_[0]),
            "fit_seconds": round(time.perf_counter() - fit_started, 2),
        })
    best = min(float(s["valid_log_loss_p"]) for s in c_scores)  # type: ignore[arg-type]
    selected_c = min(float(s["C"]) for s in c_scores if float(s["valid_log_loss_p"]) <= best + C_TIE_TOLERANCE)  # type: ignore[arg-type]

    # 2. 確率補正: 2018〜2023年の時系列 out-of-fold 予測だけで α を決める（2024年は使わない）
    calibration_started = time.perf_counter()

    def fit_predict(fit_rows: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
        return predict_q(make_pipeline(selected_c).fit(model_input(fit_rows), fit_rows["target"]), rows)

    oof, folds = temporal_out_of_fold(
        train, fit_predict=fit_predict, first_year=int(periods.train_from[:4]), last_year=int(periods.train_to[:4])
    )
    calibration = fit_power_calibration(oof)
    calibration.folds = folds
    oof_before = add_probabilities(oof, oof["q"].to_numpy(), 1.0)
    oof_after = add_probabilities(oof, oof["q"].to_numpy(), calibration.alpha)
    calibration_seconds = time.perf_counter() - calibration_started

    # 3. 2024年: 補正前後の比較と、期待値購入ルールの候補比較（補正後 p）
    q_valid = predict_q(fitted[selected_c], valid)
    scored_before = add_probabilities(valid, q_valid, 1.0)
    scored_after = add_probabilities(valid, q_valid, calibration.alpha)
    validation_report = evaluate_period(scored_after, rule=None, include_rule_table=True)
    decision = select_rule(validation_report["rule_table"], policy.min_bets)  # type: ignore[arg-type]
    if decision["adopted"] is not None:
        validation_report = evaluate_period(scored_after, rule=decision["adopted"], include_rule_table=True)  # type: ignore[arg-type]
    before_report = evaluate_period(scored_before, rule=None, include_rule_table=True)
    oof_before_report = probability_report(oof_before)
    oof_after_report = probability_report(oof_after)

    data_hashes = {
        "train_sha256": frame_hash(train),
        "valid_sha256": frame_hash(valid),
        "oof_sha256": frame_hash(oof[["race_id", "horse_number", "q", "fold_predict_year"]]),
        "train_rows": int(len(train)), "valid_rows": int(len(valid)),
        "train_races": int(train["race_id"].nunique()), "valid_races": int(valid["race_id"].nunique()),
        "max_race_date_used": str(dataset["race_date"].max()),
    }
    selection = {
        "created_at": created.isoformat(timespec="seconds"),
        "note": "2025年（最終テスト）の評価より前に保存した設定。2025年の結果を見て変更しない。",
        "periods": asdict(periods),
        "feature_set_version": FEATURE_SET_VERSION,
        "features": list(FEATURE_NAMES),
        "c_selection": {
            "rule": f"2018〜2023年で学習し、2024年の補正前 q/Σq の Log Loss が最小の C。差が{C_TIE_TOLERANCE}以下なら小さい C。",
            "candidates": c_scores,
            "selected_c": selected_c,
        },
        "calibration": {
            **calibration.as_dict(),
            "fit_data_note": "補正器の学習には時系列 out-of-fold 予測だけを使う（どのモデルについても、自身の学習行への予測は使わない）。"
                             "2024年は補正器の学習に使わず、補正前後の比較にだけ使う。",
            "oof_comparison": {
                "before": {k: oof_before_report[k] for k in ("normalized_uncalibrated_p", "raw_q", "calibration_p")},
                "after": {k: oof_after_report[k] for k in ("normalized_p", "calibration_p")},
                "odds_bands": odds_band_report(oof_after),
            },
            "valid_2024_comparison": {
                "before": {k: before_report["probability"][k]  # type: ignore[index]
                           for k in ("normalized_p", "raw_q", "calibration_p", "calibration_q", "top_pick_win_rate",
                                     "market_subset")},
                "after": {k: validation_report["probability"][k]  # type: ignore[index]
                          for k in ("normalized_p", "calibration_p", "top_pick_win_rate", "market_subset")},
                "odds_bands": validation_report["odds_bands"],
                "rule_table_before_calibration": before_report["rule_table"],
            },
        },
        "rule_selection": {
            "definition": RULE_DEFINITION,
            "adoption_criteria": RULE_ADOPTION_CRITERIA,
            "thresholds": list(policy.thresholds),
            "odds_caps": list(policy.odds_caps),
            "min_bets": policy.min_bets,
            "table_2024": validation_report["rule_table"],
            **decision,
        },
        "data": {**(data_info or {}), **data_hashes},
    }
    selection_sha256 = _write_json(model_dir / "selection.json", selection)
    _write_json(model_dir / "validation_report.json", validation_report)

    # 4. 設定を保存した後に、2018〜2024年で最終モデルを学習する（α と購入ルールは上で固定したものを使う）
    final_started = time.perf_counter()
    train_valid = pd.concat([train, valid], ignore_index=True)
    final_model = make_pipeline(selected_c).fit(model_input(train_valid), train_valid["target"])
    final_fit_seconds = time.perf_counter() - final_started
    joblib.dump(final_model, model_dir / "model.joblib")

    metadata = {
        "version": version_name,
        "created_at": created.isoformat(timespec="seconds"),
        "model": "scikit-learn Pipeline（SimpleImputer+StandardScaler / OneHotEncoder / LogisticRegression L2）＋レース内 power scaling",
        "feature_set_version": FEATURE_SET_VERSION,
        "features": [asdict(s) for s in FEATURE_SPECS],
        "training_period": {"from": periods.train_from, "to": periods.valid_to,
                            "note": "C・購入ルールは2018〜2023年で学習したモデルの2024年成績で選択。α は2019〜2023年の時系列 out-of-fold 予測で決定。"
                                    "最終モデルは2018〜2024年で再学習。"},
        "periods": asdict(periods),
        "selected_c": selected_c,
        "calibration": {"formula": selection["calibration"]["formula"], "alpha": calibration.alpha},  # type: ignore[index]
        "ev_rule": decision["adopted"],
        "ev_rule_status": decision["status"],
        "ev_rule_note": "確定オッズを使った2024年の事後比較で決めた規則。当日の締切前オッズでの成績を保証しない。",
        "selection_file": "selection.json",
        "selection_sha256": selection_sha256,
        "model_file": "model.joblib",
        "model_sha256": _sha256_file(model_dir / "model.joblib"),
        "train_valid_sha256": frame_hash(train_valid),
        "data": selection["data"],
        "final_model_iterations": int(final_model.named_steps["model"].n_iter_[0]),
        "timing_seconds": {"c_selection": round(calibration_started - started, 1),
                           "calibration_oof": round(calibration_seconds, 1),
                           "final_fit": round(final_fit_seconds, 1)},
        "versions": package_versions(),
        "final_test": {"status": "未実行"},
    }
    _write_json(model_dir / "metadata.json", metadata)
    return TrainingResult(model_dir=model_dir, version=version_name, metadata=metadata, validation_report=validation_report)


# ---- 保存済みモデル ------------------------------------------------------------------------------------


@dataclass
class ModelBundle:
    model_dir: Path
    metadata: dict[str, object]
    model: Pipeline

    @property
    def version(self) -> str:
        return str(self.metadata["version"])

    @property
    def calibration_alpha(self) -> float:
        calibration = self.metadata.get("calibration")
        return float(calibration["alpha"]) if isinstance(calibration, dict) else 1.0

    @property
    def ev_rule(self) -> dict[str, object] | None:
        """採用した期待値購入ルール（threshold, odds_cap）。不採用・未確定なら None。"""
        if "ev_rule" in self.metadata:
            rule = self.metadata["ev_rule"]
            return dict(rule) if isinstance(rule, dict) else None
        threshold = self.metadata.get("ev_threshold")  # 補正導入前の版
        return None if threshold is None else {"threshold": float(threshold), "odds_cap": None}  # type: ignore[arg-type]

    @property
    def ev_threshold(self) -> float | None:
        rule = self.ev_rule
        return None if rule is None else float(rule["threshold"])  # type: ignore[arg-type]

    @property
    def ev_odds_cap(self) -> float | None:
        rule = self.ev_rule
        return None if rule is None or rule.get("odds_cap") is None else float(rule["odds_cap"])  # type: ignore[arg-type]


def model_dirs(models_dir: Path) -> list[Path]:
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.iterdir() if (p / "metadata.json").is_file() and (p / "model.joblib").is_file())


def resolve_model_dir(models_dir: Path, version_name: str | None) -> Path:
    """使うモデルを決める。版の指定が無ければ、保存済みの本番モデルがちょうど1件のときだけそれを使う。

    複数あるときは「最新」などで黙って選ばず、--model-version での指定を求めて止める。
    """
    dirs = model_dirs(models_dir)
    if version_name:
        matches = [d for d in dirs if d.name == version_name]
        if not matches:
            raise KeibaAIError(f"モデル {version_name} が {models_dir} にありません。", "python -m keiba_ai model-info で一覧を確認してください。")
        return matches[0]
    if not dirs:
        raise KeibaAIError(f"保存済みの本番モデルがありません（{models_dir}）。", "先に python -m keiba_ai train-production を実行してください。")
    if len(dirs) > 1:
        raise KeibaAIError(
            f"本番モデルが {len(dirs)}件あり（{', '.join(d.name for d in dirs)}）、現在の本番モデルを一意に決められません。",
            "--model-version で使うモデルを指定してください。",
        )
    return dirs[0]


def load_bundle(model_dir: Path, *, verify: bool = True) -> ModelBundle:
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if verify:
        verify_artifacts(model_dir, metadata)
    return ModelBundle(model_dir=model_dir, metadata=metadata, model=joblib.load(model_dir / "model.joblib"))


def verify_artifacts(model_dir: Path, metadata: dict[str, object]) -> None:
    """保存後に設定ファイル・モデルファイルが変わっていないことを SHA-256 で確かめる。"""
    for file_key, hash_key in (("selection_file", "selection_sha256"), ("model_file", "model_sha256")):
        path = model_dir / str(metadata[file_key])
        if _sha256_file(path) != metadata[hash_key]:
            raise KeibaAIError(f"{path.name} が学習時から変更されています（SHA-256 不一致）。",
                               "設定を変えた場合は train-production で新しいバージョンを作ってください。")
    if [f["name"] for f in metadata["features"]] != list(FEATURE_NAMES):  # type: ignore[attr-defined]
        raise KeibaAIError("保存済みモデルの特徴量一覧が現在のコードと一致しません。", "train-production で学習し直してください。")


# ---- 最終テスト（2025年。1回だけ） --------------------------------------------------------------------


def final_test_log(models_dir: Path) -> list[dict[str, object]]:
    path = models_dir / FINAL_TEST_LOG
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


FINAL_TEST_PLAN = "final_test_plan.json"
FINAL_TEST_METRICS = (
    "補正前後の Log Loss・Brier・ROC-AUC", "確率帯別の予測勝率と実勝率", "確定オッズ帯別の予測勝率と実勝率（事後比較）",
    "レース内確率合計", "推定勝率1位の勝率", "推定勝率1位を各レース100円購入した場合の購入数・的中数・払戻・回収率・最大ドローダウン（参考評価）",
    "一律1/頭数・確定オッズ逆数・単勝1番人気との比較（確定オッズ・人気は事後比較）", "年全体と月別", "高額払戻上位の寄与",
)
EXCLUSION_RULES = (
    "予測対象外レース（新馬・障害・地方・海外・レース中止。公式コードで判定）を除く",
    "異常区分1〜3（取消・除外）と未定義コードの行を除く。4・5（競走中止・失格）は負けとして残す。6・7は確定着順",
    "1着同着（または1着なし）のレースと、対象馬2頭未満のレースを除く",
    "学習ラベルは最終公式着順、払戻は HR の実払戻",
)


def _make_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def _write_read_only(path: Path, data: bytes) -> str:
    if path.exists():
        raise KeibaAIError(f"{path.name} は既にあります。保存済みの評価ファイルは上書きしません。")
    path.write_bytes(data)
    _make_read_only(path)
    return hashlib.sha256(data).hexdigest()


def feature_definition_sha256() -> str:
    payload = {"feature_set_version": FEATURE_SET_VERSION, "features": [asdict(s) for s in FEATURE_SPECS]}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def write_final_test_plan(bundle: ModelBundle, *, holdout_note: str, now: datetime | None = None) -> tuple[Path, str]:
    """2025年を読む前に、固定した設定・ハッシュ・特徴量定義・データ期間・評価項目を読み取り専用で保存する。

    既に計画ファイルがあれば、固定した設定が一致することだけを確かめて、そのまま使う（書き換えない）。
    """
    periods = Periods(**bundle.metadata["periods"])  # type: ignore[arg-type]
    fixed = {
        "model_version": bundle.version,
        "selected_c": bundle.metadata["selected_c"],
        "calibration": bundle.metadata.get("calibration"),
        "ev_rule": bundle.ev_rule,
        "ev_rule_status": bundle.metadata.get("ev_rule_status"),
        "model_sha256": bundle.metadata["model_sha256"],
        "selection_sha256": bundle.metadata["selection_sha256"],
        "train_valid_sha256": bundle.metadata["train_valid_sha256"],
        "feature_set_version": FEATURE_SET_VERSION,
        "feature_definition_sha256": feature_definition_sha256(),
    }
    path = bundle.model_dir / FINAL_TEST_PLAN
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing["fixed_settings"] != json.loads(json.dumps(fixed, default=_json_default)):
            raise KeibaAIError("保存済みの最終評価計画と、現在のモデル設定が一致しません。", "設定を変えずに実行してください。")
        return path, _sha256_file(path)
    plan = {
        "created_at": (now or datetime.now()).astimezone().isoformat(timespec="seconds"),
        "purpose": "2025年の最終評価を1回だけ行う前に、変更しない設定を固定する。",
        "holdout_status": holdout_note,
        "fixed_settings": fixed,
        "features": [asdict(s) for s in FEATURE_SPECS],
        "exclusion_rules": list(EXCLUSION_RULES),
        "periods": asdict(periods),
        "model_fit_on": {"from": periods.train_from, "to": periods.valid_to},
        "evaluation_period": {"from": periods.test_from, "to": periods.test_to},
        "data_query": {"from": periods.history_start, "to": periods.test_to,
                       "note": "2017年〜2025年を読み、2025年の行だけを評価する。2024年までの行は学習時と一致することを照合する。"},
        "metrics": list(FINAL_TEST_METRICS),
        "not_evaluated": "期待値閾値・オッズ上限の候補は2025年で評価しない（期待値購入ルールは不採用・見送りのまま）。",
        "commitments": "2025年の結果を見て、再学習・再補正・特徴量変更・閾値変更をしない。",
    }
    data = json.dumps(plan, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    return path, _write_read_only(path, data)


def ensure_final_test_allowed(models_dir: Path, allow_rerun: bool) -> list[dict[str, object]]:
    """最終テストが実行済みなら、明示的な再実行の指定がない限り止める（2025年のデータを読む前に呼ぶ）。"""
    previous = final_test_log(models_dir)
    if previous and not allow_rerun:
        last = previous[-1]
        raise KeibaAIError(
            f"最終テストは実行済みです（{last['run_at']}、モデル {last['version']}）。2025年の結果指標は確認済みで、再実行してもホールドアウトの結果にはなりません。",
            "保存済みの結果は python -m keiba_ai final-test-report で表示できます。"
            "どうしても再実行する場合だけ --allow-rerun を付けてください（結果は「再実行」と記録されます）。",
        )
    return previous


def run_final_test(
    bundle: ModelBundle, test_dataset: pd.DataFrame, *, models_dir: Path, allow_rerun: bool, holdout_note: str = "",
    now: datetime | None = None,
) -> dict[str, object]:
    periods = Periods(**bundle.metadata["periods"])  # type: ignore[arg-type]
    previous = ensure_final_test_allowed(models_dir, allow_rerun)
    verify_artifacts(bundle.model_dir, bundle.metadata)
    plan_path, plan_sha256 = write_final_test_plan(bundle, holdout_note=holdout_note, now=now)
    # 2024年までの行（特徴量・除外条件・ラベル）が学習時と同じであることを確かめてから2025年を評価する
    train_valid = pd.concat([_period(test_dataset, periods.train_from, periods.train_to),
                             _period(test_dataset, periods.valid_from, periods.valid_to)], ignore_index=True)
    if frame_hash(train_valid) != bundle.metadata["train_valid_sha256"]:
        raise KeibaAIError(
            "2024年までの評価表が学習時と一致しません（特徴量・除外条件・データのいずれかが変わっています）。最終評価を中止しました。",
            "設定やデータを変えずに実行してください。",
        )
    test = _period(test_dataset, periods.test_from, periods.test_to)
    _require(test, f"最終テスト期間（{periods.test_from}〜{periods.test_to}）")
    started = time.perf_counter()
    scored = add_probabilities(test, predict_q(bundle.model, test), bundle.calibration_alpha)
    report = evaluate_period(scored, rule=bundle.ev_rule, include_rule_table=False)
    run_at = (now or datetime.now()).astimezone().isoformat(timespec="seconds")
    report["final_test"] = {
        "run_at": run_at,
        "version": bundle.version,
        "is_rerun": bool(previous),
        "status": "再実行（2025年の結果は既に確認済みのため、未確認のホールドアウトの結果ではありません）" if previous else "初回実行",
        "holdout_status": holdout_note,
        "plan_file": plan_path.name,
        "plan_sha256": plan_sha256,
        "train_valid_sha256_verified": bundle.metadata["train_valid_sha256"],
        "model_fit_on": f"{periods.train_from}〜{periods.valid_to}",
        "selected_c": bundle.metadata["selected_c"],
        "calibration_alpha": bundle.calibration_alpha,
        "ev_rule": bundle.ev_rule,
        "selection_sha256_verified": bundle.metadata["selection_sha256"],
        "model_sha256_verified": bundle.metadata["model_sha256"],
        "test_sha256": frame_hash(test),
        "seconds": round(time.perf_counter() - started, 1),
    }
    stem = "final_test_report" if not previous else f"final_test_report_rerun_{datetime.now():%Y%m%d-%H%M%S}"
    # 評価結果は読み取り専用の別ファイルに保存し、上書きしない（JSON と表示用テキスト）
    report_sha = _write_read_only(
        bundle.model_dir / f"{stem}.json", json.dumps(report, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    )
    text_sha = _write_read_only(
        bundle.model_dir / f"{stem}.txt", format_final_test_text(report).encode("utf-8")
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    with (models_dir / FINAL_TEST_LOG).open("a", encoding="utf-8") as log:
        log.write(json.dumps({"run_at": run_at, "version": bundle.version, "report": f"{stem}.json", "report_sha256": report_sha,
                              "text": f"{stem}.txt", "text_sha256": text_sha, "plan": plan_path.name,
                              "plan_sha256": plan_sha256, "is_rerun": bool(previous)}, ensure_ascii=False) + "\n")
    return report


def format_final_test_text(report: dict[str, object]) -> str:
    ft = report["final_test"]
    assert isinstance(ft, dict)
    header = [
        f"2025年 最終評価  モデル {ft['version']}  実行 {ft['run_at']}  {ft['status']}",
        f"テスト期間の位置づけ: {ft['holdout_status']}",
        f"固定した設定: C={ft['selected_c']}  α={ft['calibration_alpha']}  期待値購入ルール={'不採用・見送り' if ft['ev_rule'] is None else ft['ev_rule']}",
        f"照合: selection SHA-256 {ft['selection_sha256_verified']} / model SHA-256 {ft['model_sha256_verified']}"
        f" / 2018〜2024年の評価表 SHA-256 {ft['train_valid_sha256_verified']} / 評価計画 {ft['plan_file']} SHA-256 {ft['plan_sha256']}",
        f"2025年の評価表 SHA-256 {ft['test_sha256']}",
        "",
    ]
    return "\n".join(header) + format_period_report("2025年 最終評価（2018〜2024年で学習・補正後p）", report) + "\n"


def load_final_test_report(bundle: ModelBundle) -> dict[str, object] | None:
    path = bundle.model_dir / "final_test_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---- 予測 -----------------------------------------------------------------------------------------------


def predict_frame(bundle: ModelBundle, features: pd.DataFrame) -> pd.DataFrame:
    """対象行の説明変数から q と、補正後にレース内で合計1の p（q^α/Σq^α）を計算する。"""
    q = predict_q(bundle.model, features)
    result = features.loc[:, ["race_id", "race_date", "horse_id", "horse_number"]].copy()
    result["q"] = q
    result["p"] = power_normalize(result["race_id"], q, bundle.calibration_alpha)
    return result


def top_contributions(bundle: ModelBundle, features: pd.DataFrame, n: int = 3) -> list[str]:
    contrib = contributions(bundle.model, features)
    texts = []
    for _, row in contrib.iterrows():
        top = row[row.abs() > 1e-9].sort_values(key=np.abs, ascending=False).head(n)
        texts.append("、".join(f"{name.split('__', 1)[-1]}({value:+.2f})" for name, value in top.items()))
    return texts
