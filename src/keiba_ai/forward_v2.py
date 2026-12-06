"""v2 HGB を 2026年の前向き評価用の実験モデルとして完成させる（本番未昇格）。

順番（結果を見る前に固定する）:
1. 計画 forward_plan.json を読み取り専用で保存（候補・特徴量定義・HGB 設定・期間・評価方法・判断規則）
2. 2017年を履歴準備、2018〜2024年を学習期間として、固定済みの HGB 設定で学習（SQL の上限 2024-12-31）
   - 補正 α は 2019〜2024年の時系列 out-of-fold（各年を前年までで学習したモデルで予測）だけで決める
3. forward_registration.json を読み取り専用で保存（計画・モデル・metadata・selection の SHA-256 と v1 本番モデル）

保存先は models/v2/forward-2026/（models/production は使わない）。本番モデル設定（config/production_model.json）は
読むだけで変更しない。2025年以降（2025年最終評価の期間を含む）と2026年の結果は、学習・補正・特徴量選択・
モデル選択・閾値選択に使わない。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.feature_sets import get_feature_set
from keiba_ai.production_calibration import CALIBRATION_FORMULA, fit_power_calibration, temporal_out_of_fold
from keiba_ai.production_features import frame_hash, prepare_model_dataset
from keiba_ai.production_features_v2 import FEATURE_SPECS_V2, TRACK_CONDITION_PROVENANCE, build_features_v2, specs_payload
from keiba_ai.production_model import _json_default, package_versions
from keiba_ai.production_model_v2 import (
    HGB_FIXED_PARAMS,
    MODEL_FAMILY_HGB,
    ModelBundleV2,
    feature_records,
    load_bundle_v2,
    make_hgb,
    model_input,
    predict_q,
    training_columns,
)

FORWARD_ID = "forward-2026"
DEFAULT_FORWARD_DIR = Path("models") / "v2" / FORWARD_ID
PLAN_FILE = "forward_plan.json"
REGISTRATION_FILE = "forward_registration.json"
LOG_FILE = "forward_log.jsonl"
FEATURE_SET_V2 = "jv-features-v2"

HISTORY_FROM = "2017-01-01"
TRAIN_FROM = "2018-01-01"
TRAIN_TO = "2024-12-31"  # 学習で読み込む最終開催日（SQL の上限）。2025年以降は読まない
FORBIDDEN_FROM = "2025-01-01"
OOF_FIRST_YEAR = 2018  # 2019〜2024年を予測
OOF_LAST_YEAR = 2024

# 2024年の開発用比較（v2cmp-20260917）で 2023年の成績から選ばれ、比較の前に保存された HGB の設定。ここで変更しない。
FIXED_HGB_GRID_PARAMS: dict[str, float] = {"max_leaf_nodes": 15, "min_samples_leaf": 1000, "l2_regularization": 10.0}
FIXED_HGB_MAX_ITER = 482
COMPARISON_SOURCE: dict[str, str] = {
    "run_id": "v2cmp-20260917",
    "candidate": "hgb-v2",
    "model_version": "win-hgb-v2-20260917-123712",
    "selection_sha256": "58f106869af75b3c31256a2c8607f7dbb55fd95c2a82dde78a61c59e989dae03",
    "comparison_plan_sha256": "f8ecf679260ace1d0824697a52d762f4b275a7a153ac24ae1029732cdc742ed0",
    "comparison_report_2024_sha256": "518f61f9316635545c5f84c1d8e3f02cb491255590408e7d47f8f11cd9282971",
    "archive": "Git 管理外の保存先（keiba-ai-archive/v2-comparison-2024/v2cmp-20260917）",
}

MIN_RACES_FOR_DECISION = 1000
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260919
ODDS_BANDS: tuple[tuple[str, float, float], ...] = (
    ("30倍以下", 0.0, 30.0), ("30〜50倍", 30.0, 50.0), ("50〜100倍", 50.0, 100.0), ("100倍超", 100.0, float("inf")),
)
PROBABILITY_BINS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.30, 1.0000001)
PROBABILITY_SUM_TOLERANCE = 1e-6


def model_version_name(created: datetime) -> str:
    """方式（win-hgb）・特徴量版（v2）・学習期間が分かる版名。"""
    return f"{MODEL_FAMILY_HGB}-v2-2018to2024-{created:%Y%m%d-%H%M%S}"


def hgb_settings() -> dict[str, object]:
    return {**HGB_FIXED_PARAMS, **FIXED_HGB_GRID_PARAMS, "max_iter": FIXED_HGB_MAX_ITER}


# ---- 読み取り専用で書く・記録 ------------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _dumps(payload: object) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")


def write_read_only(path: Path, data: bytes) -> str:
    if path.exists():
        raise KeibaAIError(f"{path} は既にあります。事前登録したファイルは上書きしません。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.chmod(path, stat.S_IREAD)
    return _sha256_bytes(data)


def append_log(forward_dir: Path, entry: dict[str, object]) -> None:
    forward_dir.mkdir(parents=True, exist_ok=True)
    with (forward_dir / LOG_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": datetime.now().astimezone().isoformat(timespec="seconds"), **entry}, ensure_ascii=False) + "\n")


def read_log(forward_dir: Path) -> list[dict[str, object]]:
    path = forward_dir / LOG_FILE
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _require_not_production_dir(path: Path) -> None:
    if "production" in {part.lower() for part in path.resolve().parts}:
        raise KeibaAIError(f"v2 の実験モデルは models/production に保存しません: {path}")


# ---- 1. 計画 ------------------------------------------------------------------------------------------------


def production_reference(config_path: Path) -> dict[str, object]:
    """本番モデル設定を読むだけ（検証つき）。v1 の比較対象として計画・登録に記録する。"""
    from keiba_ai.production_selection import resolve_production_model

    model_dir, config = resolve_production_model(config_path)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return {
        "model_version": config.model_version,
        "model_family": config.model_family,
        "feature_set_version": config.feature_set_version,
        "feature_definition_sha256": get_feature_set(config.feature_set_version).definition_sha256(),
        "model_sha256": config.model_sha256,
        "production_config_sha256": sha256_file(config_path),
        "calibration_alpha": float(metadata["calibration"]["alpha"]),
    }


def build_forward_plan(*, v1: dict[str, object], now: datetime | None = None) -> dict[str, object]:
    feature_set = get_feature_set(FEATURE_SET_V2)
    created = (now or datetime.now()).astimezone()
    return {
        "plan_id": FORWARD_ID,
        "created_at": created.isoformat(timespec="seconds"),
        "purpose": "v1 ロジスティック回帰（本番）と v2 HGB（実験）を、2026年に発走前に保存した予測で前向きに比較する。",
        "status": "実験。v2 は本番未昇格。v2 が良くても自動で昇格しない。本番昇格には別途ユーザーの判断が必要。",
        "candidates": [
            {"name": "v1", "role": "本番（対照）", **v1,
             "note": "本番モデル設定（config/production_model.json）が指すモデル。この計画では変更しない。"},
            {"name": "v2-hgb", "role": "実験（本番未採用）", "model_family": MODEL_FAMILY_HGB,
             "feature_set_version": FEATURE_SET_V2, "feature_definition_sha256": feature_set.definition_sha256(),
             "model_version": "学習後に forward_registration.json へ記録（この計画の SHA-256 を metadata に保存）",
             "hgb_settings": hgb_settings(),
             "hgb_settings_source": {**COMPARISON_SOURCE,
                                     "note": "2018〜2022年で学習したモデルの2023年成績で選んだ設定（2024年の開発用比較の前に保存）。"
                                             "2024年の結果を見た後に変更していない。"},
             "calibration": {"formula": CALIBRATION_FORMULA,
                             "fit_data": f"{OOF_FIRST_YEAR + 1}〜{OOF_LAST_YEAR}年の時系列 out-of-fold 予測（各年を{OOF_FIRST_YEAR}年〜前年で学習、固定した HGB 設定）だけ",
                             "reference_only": "2019〜2023年の fold だけで求めた α も参考として記録する（使わない）"}},
        ],
        "feature_definition_v2": specs_payload(FEATURE_SET_V2, FEATURE_SPECS_V2),
        "data_periods": {
            "history_preparation": {"from": HISTORY_FROM, "to": "2017-12-31", "note": "過去走・騎手成績などの集計だけ"},
            "training": {"from": TRAIN_FROM, "to": TRAIN_TO},
            "sql_upper_bound": TRAIN_TO,
            "forbidden": f"{FORBIDDEN_FROM} 以降（2025年最終評価の期間を含む）は、学習・補正・特徴量選択・モデル選択・閾値選択に使わない。学習の SQL で読み込まない",
            "results_2026": "2026年の結果は、再学習・再補正・特徴量変更・設定変更に使わない（前向き評価だけに使う）",
        },
        "track_condition_provenance": TRACK_CONDITION_PROVENANCE,
        "inputs_not_used": ["単勝オッズ・人気（確定・締切前とも）", "払戻", "天候", "血統", "当該レースの結果・着順"],
        "inputs_used_in_v2_only": ["馬場状態（学習は RA の記録、予測は発走前の WE）", "騎手の詳細な成績（騎手×条件の組み合わせ成績）"],
        "prediction_protocol": {
            "order": ["fetch-week", "import-current-results", "fetch-track-conditions --date YYYYMMDD",
                      "predict-forward --date YYYYMMDD（v1 → v2 の順に同じ予測時刻で保存）", "watch-odds または fetch-odds",
                      "スマホ画面で確認", "馬場状態が変わったら fetch-track-conditions の後に predict-forward --only v2 --only-if-track-changed",
                      "発走時刻以後は予測を新規保存しない"],
            "track_condition_provider": "keiba_ai.track_conditions.latest_track_condition_with_initial_state（2026-09-17 決定の規則）",
            "track_condition": "予測時刻以前に発表・取得された時刻付き発表を優先。無ければ予測前に取得した前日初期状態。どちらも無ければ馬場欠損。後から取得した馬場状態を過去の予測へ遡って使わない",
            "recorded": "使用した馬場状態・情報源・発表時刻・取得時刻・採用時刻・予測時刻を win_predictions に保存。取得できなかった特徴量は欠損のまま",
            "snapshots": "馬場状態が変わったら新しい予測時刻の行を追加する（過去の予測を上書きしない）",
            "immutability": "予測保存後にモデルを変更しない。予測のたびに forward_registration.json と model.joblib の SHA-256 を照合する",
        },
        "evaluation": {
            "population": "v1 と v2 の両方が発走前（予測時刻 < 発走時刻）に保存した予測がある、同一レース・同一出走馬。"
                          "登録（forward_registration.json）より前の予測と、登録と SHA-256 が違うモデルの予測は含めない。"
                          "後からモデルを再実行した予測は発走時刻以後になるため含まれない",
            "snapshots": {"primary": "latest（発走時刻より前の最新の予測）", "secondary": "first（最初の発走前予測）"},
            "primary_metric": "レース単位 Log Loss = 各レースの1着馬の補正後勝率 p の負の対数の平均",
            "secondary_metrics": ["Brier（馬単位の平均）", "ROC-AUC（馬単位）",
                                  f"キャリブレーション（予測勝率帯 {list(PROBABILITY_BINS[:-1])} ごとの予測平均と実勝率）",
                                  "推定勝率1位の馬の勝率", "馬単位の2値 Log Loss（参考）"],
            "paired_difference": {"definition": "v2 − v1（負なら v2 が良い）",
                                  "interval": f"レース単位のペアブートストラップ {BOOTSTRAP_REPLICATES}回・seed {BOOTSTRAP_SEED}・パーセンタイル法95%"},
            "segments": {
                "track_condition": "良 / 道悪（稍重・重・不良）/ 馬場欠損（v2 が予測時に使った馬場状態で分ける）",
                "odds_bands_post_hoc": f"確定単勝オッズ {[b[0] for b in ODDS_BANDS]}（締切後の値による事後診断だけ。採否判断に使わない）",
                "longshot_overestimation": "100倍超の予測勝率の平均 ÷ 実勝率（大穴の過大評価）",
                "probability_sum": f"保存済み予測のレース内合計が 1 ± {PROBABILITY_SUM_TOLERANCE}",
                "month": "月別", "cumulative": "累計（月ごとの積み上げ）",
                "scratched_after_prediction": "予測後に出走取消・除外が出たレースは主集計から除き、別に集計する",
            },
            "sample_size": f"性能判断は原則として同一レース {MIN_RACES_FOR_DECISION:,}件以上、または約3か月経過後。{MIN_RACES_FOR_DECISION:,}件未満は「性能判断には不足」と表示する",
            "operational_check": "最初の3開催週は運用確認（保存の順序・時刻・馬場状態の記録・画面表示）で、性能の採否判断には使わない",
            "decision": "評価結果を見ても、自動で再学習・特徴量変更・補正変更・本番昇格をしない。本番昇格には別途ユーザーの判断が必要",
        },
        "not_done": ["2025年の読込・評価", "2026年の結果による再学習・再補正", "期待値購入ルールの選択", "本番モデルへの昇格"],
        "versions": package_versions(),
    }


def write_forward_plan(forward_dir: Path, plan: dict[str, object]) -> tuple[Path, str]:
    _require_not_production_dir(forward_dir)
    path = forward_dir / PLAN_FILE
    sha = write_read_only(path, _dumps(plan))
    append_log(forward_dir, {"event": "plan", "file": PLAN_FILE, "sha256": sha})
    return path, sha


def verify_forward_plan(forward_dir: Path) -> tuple[dict[str, object], str]:
    path = forward_dir / PLAN_FILE
    if not path.is_file():
        raise KeibaAIError(f"前向き評価の計画がありません: {path}", "先に plan-forward-v2 で計画を保存してください。")
    sha = sha256_file(path)
    logged = [e for e in read_log(forward_dir) if e.get("event") == "plan"]
    if not logged or logged[0].get("sha256") != sha:
        raise KeibaAIError("前向き評価の計画ファイルが保存時から変更されています（SHA-256 がログと一致しません）。")
    plan = json.loads(path.read_text(encoding="utf-8"))
    v2 = next(c for c in plan["candidates"] if c["name"] == "v2-hgb")
    if v2["feature_definition_sha256"] != get_feature_set(FEATURE_SET_V2).definition_sha256():
        raise KeibaAIError("計画の v2 特徴量定義ハッシュが、現在のコードと一致しません。")
    if v2["hgb_settings"] != json.loads(json.dumps(hgb_settings())):
        raise KeibaAIError("計画の HGB 設定が、固定した設定と一致しません。")
    return plan, sha


# ---- 2. 学習データ（2024-12-31 まで） ---------------------------------------------------------------------------

_DATE_LITERAL = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")


@dataclass
class TrainingSource:
    source: pd.DataFrame
    audit: dict[str, object]


def _year_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in frame["race_date"].str.slice(0, 4).value_counts().sort_index().items()}


def audit_statements(statements: list[str]) -> list[str]:
    """実行した SQL に出てくる日付の値がすべて 2024-12-31 以前であることを確かめる（パラメータは展開済み）。"""
    late = sorted({m.group(0) for s in statements for m in _DATE_LITERAL.finditer(s) if m.group(0) > TRAIN_TO})
    if late:
        raise KeibaAIError(f"学習の読込で {TRAIN_TO} より後の日付を指定した SQL がありました: {', '.join(late)}（2025年以降は読み込みません）")
    return [s for s in statements if "race_date" in s]


def load_training_source(conn: sqlite3.Connection) -> TrainingSource:
    """2017-01-01〜2024-12-31 の材料。実行した SQL・読み込んだ年ごとの行数・2025/2026年の行が0件であることを記録する。"""
    from keiba_ai.production_service_v2 import load_development_source

    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        source = load_development_source(conn, from_date=HISTORY_FROM, to_date=TRAIN_TO)
    finally:
        conn.set_trace_callback(None)
    queries = audit_statements(statements)
    counts = _year_counts(source) if len(source) else {}
    rows_2025, rows_2026 = counts.get("2025", 0), counts.get("2026", 0)
    later = {y: n for y, n in counts.items() if y >= FORBIDDEN_FROM[:4]}
    if later or (len(source) and str(source["race_date"].max()) > TRAIN_TO):
        raise KeibaAIError(f"学習の材料に {FORBIDDEN_FROM} 以降の行があります: {later}")
    audit = {
        "sql_from": HISTORY_FROM,
        "sql_to": TRAIN_TO,
        "sql_statements": queries,
        "rows_by_year": counts,
        "rows_2025": rows_2025,
        "rows_2026": rows_2026,
        "rows_total": int(len(source)),
        "max_race_date_loaded": str(source["race_date"].max()) if len(source) else None,
    }
    return TrainingSource(source, audit)


def build_training_dataset(training: TrainingSource) -> tuple[pd.DataFrame, dict[str, object]]:
    features = build_features_v2(training.source)
    dataset = prepare_model_dataset(training.source, features, TRAIN_FROM, TRAIN_TO)
    frame = dataset.frame
    info = {
        "dataset_rows_by_year": _year_counts(frame),
        "dataset_rows": int(len(frame)),
        "dataset_races": int(frame["race_id"].nunique()),
        "races_excluded_by_reason": dataset.races_by_reason,
        "rows_excluded_by_abnormal_code": dataset.rows_by_code,
    }
    return frame, info


# ---- 2. 学習（固定した HGB 設定） ------------------------------------------------------------------------------


@dataclass
class ForwardTrainingResult:
    model_dir: Path
    version: str
    metadata: dict[str, object]


def _fit_hgb(rows: pd.DataFrame):  # type: ignore[no-untyped-def]
    feature_set = get_feature_set(FEATURE_SET_V2)
    model = make_hgb(feature_set, dict(FIXED_HGB_GRID_PARAMS), FIXED_HGB_MAX_ITER)
    return model.fit(model_input(rows, feature_set), rows["target"].to_numpy())


def train_forward_model(
    dataset: pd.DataFrame, *, forward_dir: Path, plan_sha256: str, source_audit: dict[str, object],
    dataset_info: dict[str, object], now: datetime | None = None,
) -> ForwardTrainingResult:
    """固定した HGB 設定で、2019〜2024年の時系列 OOF から α を決め、2018〜2024年で学習して保存する。"""
    _require_not_production_dir(forward_dir)
    if dataset.empty:
        raise KeibaAIError("学習データがありません。")
    if str(dataset["race_date"].max()) > TRAIN_TO or str(dataset["race_date"].min()) < TRAIN_FROM:
        raise KeibaAIError(f"学習データは {TRAIN_FROM}〜{TRAIN_TO} の行だけにしてください（2025年以降は使いません）。")
    feature_set = get_feature_set(FEATURE_SET_V2)
    created = (now or datetime.now()).astimezone()
    version = model_version_name(created)
    model_dir = forward_dir / version
    model_dir.mkdir(parents=True, exist_ok=False)

    started = time.perf_counter()
    oof, folds = temporal_out_of_fold(
        dataset, fit_predict=lambda fit, rows: predict_q(_fit_hgb(fit), feature_set, rows),
        first_year=OOF_FIRST_YEAR, last_year=OOF_LAST_YEAR,
    )
    calibration = fit_power_calibration(oof)
    calibration.folds = folds
    reference = oof[oof["fold_predict_year"] <= 2023]
    reference_alpha = fit_power_calibration(reference).alpha if reference["fold_predict_year"].nunique() >= 1 else None
    oof_seconds = time.perf_counter() - started

    selection_payload = {
        "plan_id": FORWARD_ID,
        "forward_plan_sha256": plan_sha256,
        "created_at": created.isoformat(timespec="seconds"),
        "hgb_settings": hgb_settings(),
        "hgb_settings_source": COMPARISON_SOURCE,
        "note": "ハイパーパラメータは選び直していない（2024年の開発用比較の前に固定した設定）。",
        "calibration": {**calibration.as_dict(),
                        "fit_data_note": f"α は {OOF_FIRST_YEAR + 1}〜{OOF_LAST_YEAR}年の時系列 out-of-fold 予測だけで決める。2025年以降は使わない。",
                        "reference_alpha_2019_2023_folds": reference_alpha,
                        "reference_note": "2019〜2023年の fold だけの α（参考。使わない）"},
        "oof_sha256": frame_hash(oof[["race_id", "horse_number", "q", "fold_predict_year"]]),
    }
    selection_sha = write_read_only(model_dir / "selection.json", _dumps(selection_payload))

    fit_started = time.perf_counter()
    model = _fit_hgb(dataset)
    fit_seconds = time.perf_counter() - fit_started
    joblib.dump(model, model_dir / "model.joblib")
    os.chmod(model_dir / "model.joblib", stat.S_IREAD)
    model_sha = sha256_file(model_dir / "model.joblib")
    metadata: dict[str, object] = {
        "version": version,
        "model_family": MODEL_FAMILY_HGB,
        "feature_set_version": FEATURE_SET_V2,
        "feature_definition_sha256": feature_set.definition_sha256(),
        "candidate": "hgb-v2",
        "role": "forward_experiment",
        "plan_id": FORWARD_ID,
        "forward_plan_sha256": plan_sha256,
        "created_at": created.isoformat(timespec="seconds"),
        "status": "実験モデル・本番未採用（2026年の前向き評価用。set-production-model は実行しない）",
        "model": "scikit-learn Pipeline（固定一覧の OrdinalEncoder / HistGradientBoostingClassifier）＋レース内 power scaling",
        "features": feature_records(feature_set),
        "numeric_features": list(feature_set.numeric),
        "categorical_features": list(feature_set.categorical),
        "params": {**FIXED_HGB_GRID_PARAMS, "max_iter": FIXED_HGB_MAX_ITER},
        "hgb_fixed_params": HGB_FIXED_PARAMS,
        "hgb_settings": hgb_settings(),
        "hgb_settings_source": COMPARISON_SOURCE,
        "training_period": {"history_from": HISTORY_FROM, "from": TRAIN_FROM, "to": TRAIN_TO,
                            "max_race_date_used": str(dataset["race_date"].max()),
                            "note": "2017年は履歴準備。2018〜2024年で学習。2025年以降は読み込んでいない。"},
        "calibration": {"formula": CALIBRATION_FORMULA, "alpha": calibration.alpha,
                        "oof_years": f"{OOF_FIRST_YEAR + 1}〜{OOF_LAST_YEAR}", "folds": folds,
                        "reference_alpha_2019_2023_folds": reference_alpha},
        "ev_rule": None,
        "ev_rule_status": "未選択（前向き評価では期待値購入ルールを選ばない）",
        "track_condition_provenance": TRACK_CONDITION_PROVENANCE,
        "selection_file": "selection.json",
        "selection_sha256": selection_sha,
        "model_file": "model.joblib",
        "model_sha256": model_sha,
        "train_sha256": frame_hash(dataset.loc[:, training_columns(feature_set)]),
        "data": {**dataset_info, "source_audit": source_audit,
                 "train_rows": int(len(dataset)), "train_races": int(dataset["race_id"].nunique())},
        "final_model_iterations": int(model.named_steps["model"].n_iter_),
        "timing_seconds": {"calibration_oof": round(oof_seconds, 1), "final_fit": round(fit_seconds, 1)},
        "versions": package_versions(),
    }
    write_read_only(model_dir / "metadata.json", _dumps(metadata))
    append_log(forward_dir, {"event": "train", "model_version": version, "model_sha256": model_sha,
                             "metadata_sha256": sha256_file(model_dir / "metadata.json"), "selection_sha256": selection_sha,
                             "forward_plan_sha256": plan_sha256})
    return ForwardTrainingResult(model_dir, version, metadata)


# ---- 3. 登録 ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ForwardRegistration:
    forward_dir: Path
    model_version: str
    model_dir: Path
    model_sha256: str
    metadata_sha256: str
    selection_sha256: str
    feature_definition_sha256: str
    calibration_alpha: float
    forward_plan_sha256: str
    registered_at: str
    v1: dict[str, object]
    raw: dict[str, object]


def register_forward_model(forward_dir: Path, model_dir: Path, *, v1: dict[str, object], now: datetime | None = None) -> tuple[Path, str]:
    """学習した v2 を前向き評価の実験モデルとして登録する（読み取り専用。上書きしない。本番モデル設定には登録しない）。"""
    _require_not_production_dir(model_dir)
    plan, plan_sha = verify_forward_plan(forward_dir)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    load_bundle_v2(model_dir)  # selection・model の SHA-256 と特徴量定義を照合
    if metadata.get("forward_plan_sha256") != plan_sha:
        raise KeibaAIError("モデルの metadata に記録した計画の SHA-256 が、現在の計画と一致しません。")
    if model_dir.resolve().parent != forward_dir.resolve():
        raise KeibaAIError(f"登録できるのは {forward_dir} の直下のモデルだけです。")
    payload = {
        "plan_id": FORWARD_ID,
        "registered_at": (now or datetime.now()).astimezone().isoformat(timespec="seconds"),
        "status": "実験モデル・本番未採用。本番モデル設定（config/production_model.json）には登録していない。",
        "forward_plan_file": PLAN_FILE,
        "forward_plan_sha256": plan_sha,
        "v2": {
            "model_version": metadata["version"],
            "model_dir": model_dir.name,
            "model_family": metadata["model_family"],
            "feature_set_version": metadata["feature_set_version"],
            "feature_definition_sha256": metadata["feature_definition_sha256"],
            "hgb_settings": metadata["hgb_settings"],
            "calibration_alpha": metadata["calibration"]["alpha"],
            "model_sha256": metadata["model_sha256"],
            "metadata_sha256": sha256_file(model_dir / "metadata.json"),
            "selection_sha256": metadata["selection_sha256"],
            "training_period": metadata["training_period"],
        },
        "v1": v1,
    }
    if plan["candidates"][0]["model_version"] != v1["model_version"]:  # type: ignore[index]
        raise KeibaAIError("計画に記録した v1（本番モデル）と、現在の本番モデル設定が一致しません。")
    path = forward_dir / REGISTRATION_FILE
    sha = write_read_only(path, _dumps(payload))
    append_log(forward_dir, {"event": "register", "file": REGISTRATION_FILE, "sha256": sha,
                             "model_version": metadata["version"], "model_sha256": metadata["model_sha256"]})
    return path, sha


def read_registration(forward_dir: Path, *, verify_files: bool = True) -> ForwardRegistration:
    path = forward_dir / REGISTRATION_FILE
    if not path.is_file():
        raise KeibaAIError(f"v2 の実験モデルが登録されていません: {path}", "train-forward-v2 で学習・登録してください。")
    raw = json.loads(path.read_text(encoding="utf-8"))
    v2 = raw["v2"]
    model_dir = forward_dir / str(v2["model_dir"])
    if verify_files:
        logged = [e for e in read_log(forward_dir) if e.get("event") == "register"]
        if not logged or logged[0].get("sha256") != sha256_file(path):
            raise KeibaAIError("forward_registration.json が登録時から変更されています（SHA-256 がログと一致しません）。")
        if sha256_file(forward_dir / PLAN_FILE) != raw["forward_plan_sha256"]:
            raise KeibaAIError("前向き評価の計画ファイルが登録時から変更されています。")
        for name, key in (("model.joblib", "model_sha256"), ("metadata.json", "metadata_sha256"), ("selection.json", "selection_sha256")):
            if sha256_file(model_dir / name) != v2[key]:
                raise KeibaAIError(f"v2 実験モデルの {name} が登録時から変更されています（SHA-256 不一致）。予測を保存しません。")
    return ForwardRegistration(
        forward_dir=forward_dir, model_version=str(v2["model_version"]), model_dir=model_dir,
        model_sha256=str(v2["model_sha256"]), metadata_sha256=str(v2["metadata_sha256"]),
        selection_sha256=str(v2["selection_sha256"]), feature_definition_sha256=str(v2["feature_definition_sha256"]),
        calibration_alpha=float(v2["calibration_alpha"]), forward_plan_sha256=str(raw["forward_plan_sha256"]),
        registered_at=str(raw["registered_at"]), v1=dict(raw["v1"]), raw=raw,
    )


def load_forward_bundle(forward_dir: Path) -> tuple[ForwardRegistration, ModelBundleV2]:
    registration = read_registration(forward_dir)
    bundle = load_bundle_v2(registration.model_dir)
    if bundle.version != registration.model_version or bundle.metadata["model_sha256"] != registration.model_sha256:
        raise KeibaAIError("登録した v2 実験モデルと、読み込んだモデルが一致しません。")
    return registration, bundle


def summary_text(registration: ForwardRegistration) -> str:
    v2 = registration.raw["v2"]
    lines = [
        f"v2 実験モデル（本番未採用）: {registration.model_version}",
        f"  特徴量 {v2['feature_set_version']}（定義 SHA-256 {v2['feature_definition_sha256']}）",
        f"  HGB 設定 {v2['hgb_settings']}",
        f"  補正 α {registration.calibration_alpha}  学習期間 {v2['training_period']['from']}〜{v2['training_period']['to']}"
        f"（使った最終開催日 {v2['training_period']['max_race_date_used']}）",
        f"  model.joblib {registration.model_sha256}",
        f"  metadata.json {registration.metadata_sha256}",
        f"  selection.json {registration.selection_sha256}",
        f"  計画 {PLAN_FILE} {registration.forward_plan_sha256}",
        f"  登録 {registration.registered_at}",
        f"v1 本番（対照）: {registration.v1['model_version']}  model.joblib {registration.v1['model_sha256']}",
    ]
    return "\n".join(lines)


def asdict_registration(registration: ForwardRegistration) -> dict[str, object]:
    data = asdict(registration)
    data["forward_dir"] = str(registration.forward_dir)
    data["model_dir"] = str(registration.model_dir)
    return data
