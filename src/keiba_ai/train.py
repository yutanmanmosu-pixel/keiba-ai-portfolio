"""ベースライン勝率モデル（正則化付きロジスティック回帰）の学習と評価。"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from keiba_ai.eligibility import code_label, is_model_target_row, normalize_code, race_exclusion_reason, win_target
from keiba_ai.errors import InsufficientDataError
from keiba_ai.features import CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES, assert_no_leakage, build_features
from keiba_ai.metrics import calibration_table, normalize_within_race, probability_metrics, top_pick_win_recovery
from keiba_ai.split import DateSplit, split_by_date

MIN_PRODUCTION_PERIOD_DAYS = 365
C_CANDIDATES: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
C_TIE_TOLERANCE = 1e-4  # 検証Log lossの差がこれ以下なら小さいCを優先
RANDOM_STATE = 0


def data_period_days(race_dates: pd.Series | list[str]) -> int:
    dates = sorted({date.fromisoformat(str(d)) for d in race_dates})
    if not dates:
        return 0
    return (dates[-1] - dates[0]).days + 1


def ensure_training_period(race_dates: pd.Series | list[str], allow_smoke_test: bool) -> bool:
    """期間が足りなければ止める。動作確認用として続行する場合は True を返す。"""
    days = data_period_days(race_dates)
    if days == 0:
        raise InsufficientDataError(
            "データベースにレースがありません。",
            "先に python -m keiba_ai import-target <CSVファイル> を実行してください。",
        )
    if days >= MIN_PRODUCTION_PERIOD_DAYS:
        return False
    if allow_smoke_test:
        return True
    raise InsufficientDataError(
        f"データ期間が{days}日しかありません（必要: {MIN_PRODUCTION_PERIOD_DAYS}日以上）。"
        "季節・開催・クラスの偏りが大きく、勝率モデルの学習・評価に使える量ではないため中止しました。",
        "複数年分のデータを取り込んでから実行してください。"
        "プログラムの動作確認だけをしたい場合は --allow-smoke-test を付けて実行できます（結果は予想に使えません）。",
    )


@dataclass
class PreparedData:
    dataset: pd.DataFrame  # キー + 説明変数 + target + abnormal_code_raw + win_odds_final
    total_rows: int
    total_races: int
    excluded_rows_by_abnormal_code: Counter[str] = field(default_factory=Counter)
    included_abnormal_rows_by_code: Counter[str] = field(default_factory=Counter)  # 0以外で学習に残した行
    excluded_races_by_reason: Counter[str] = field(default_factory=Counter)


def prepare_training_data(frame: pd.DataFrame) -> PreparedData:
    features = build_features(frame)  # 新馬・障害を含む全レースを履歴に使う
    prepared = PreparedData(dataset=pd.DataFrame(), total_rows=len(frame), total_races=int(frame["race_id"].nunique()))

    pairs = list(zip(frame["abnormal_code_raw"], frame["finish_position"]))
    row_ok = pd.Series([is_model_target_row(a, f) for a, f in pairs], index=frame.index)
    target = pd.Series([win_target(a, f) if ok else 0 for (a, f), ok in zip(pairs, row_ok)], index=frame.index)
    codes = frame["abnormal_code_raw"].map(normalize_code)
    prepared.excluded_rows_by_abnormal_code = Counter(codes[~row_ok])
    prepared.included_abnormal_rows_by_code = Counter(codes[row_ok & (codes != "0")])

    race_reason: dict[str, str] = {}
    for race_id, race_name in frame.groupby("race_id")["race_name"].first().items():
        reason = race_exclusion_reason(race_name)
        if reason:
            race_reason[str(race_id)] = f"予測対象外（{reason}）"
    kept = frame[row_ok]
    winners = target[row_ok].groupby(kept["race_id"]).sum()
    runners = kept.groupby("race_id").size()
    for race_id in runners.index:
        if str(race_id) in race_reason:
            continue
        if runners[race_id] < 2:
            race_reason[str(race_id)] = "対象馬が2頭未満"
        elif winners[race_id] != 1:
            race_reason[str(race_id)] = "1着が1頭ではない（同着など）"
    prepared.excluded_races_by_reason = Counter(race_reason.values())

    mask = row_ok & ~frame["race_id"].astype(str).isin(race_reason)
    dataset = features[mask].copy()
    dataset["target"] = target[mask].astype(int)
    dataset["abnormal_code_raw"] = codes[mask]  # 返還対象の判定用（説明変数には入らない）
    dataset["win_odds_final"] = frame.loc[mask, "win_odds_final"].astype(float)  # 回収率の参考計算専用
    prepared.dataset = dataset.reset_index(drop=True)
    return prepared


def make_pipeline(c: float) -> Pipeline:
    preprocess = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]),
            list(NUMERIC_FEATURES),
        ),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(C=c, max_iter=5000, random_state=RANDOM_STATE)),
    ])


def _model_input(part: pd.DataFrame) -> pd.DataFrame:
    x = part.loc[:, list(FEATURE_NAMES)]
    assert_no_leakage(list(x.columns))  # オッズ・着順などが混入していないことを学習直前にも確認
    return x


def _check_part(part: pd.DataFrame, label: str) -> None:
    if part.empty or part["target"].nunique() < 2:
        raise InsufficientDataError(
            f"{label}期間のデータが足りません（勝ち馬と負け馬の両方が必要です）。",
            "取り込むデータの期間を長くしてください。",
        )


def evaluate(model: Pipeline, part: pd.DataFrame) -> dict[str, object]:
    q = model.predict_proba(_model_input(part))[:, 1]
    p = normalize_within_race(part["race_id"], q)
    y = part["target"].to_numpy()
    uniform = 1.0 / part.groupby("race_id")["race_id"].transform("size").to_numpy()
    scored = part.assign(p=p)
    return {
        "rows": int(len(part)),
        "races": int(part["race_id"].nunique()),
        "raw_q": probability_metrics(y, q),
        "normalized_p": probability_metrics(y, p),
        "uniform_baseline": probability_metrics(y, uniform),
        "calibration_p": calibration_table(y, p),
        "win_recovery_reference": top_pick_win_recovery(scored, "p"),
    }


def _data_hash(dataset: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(dataset, index=False).to_numpy().tobytes()).hexdigest()


@dataclass
class TrainingReport:
    is_smoke_test: bool
    period_days: int
    split: DateSplit
    prepared: PreparedData
    c_scores: dict[float, float]
    selected_c: float
    valid_metrics: dict[str, object]
    test_metrics: dict[str, object]
    top_coefficients: list[tuple[str, float]]
    model_path: Path
    report_path: Path


def run_baseline(frame: pd.DataFrame, allow_smoke_test: bool, models_dir: Path) -> TrainingReport:
    is_smoke = ensure_training_period(frame["race_date"], allow_smoke_test)
    prepared = prepare_training_data(frame)
    data = prepared.dataset
    split = split_by_date(data["race_date"])
    part_label = data["race_date"].map(split.label)
    train, valid, test = (data[part_label == name] for name in ("train", "valid", "test"))
    for part, label in ((train, "学習"), (valid, "検証"), (test, "テスト")):
        _check_part(part, label)

    c_scores: dict[float, float] = {}
    for c in C_CANDIDATES:
        model = make_pipeline(c).fit(_model_input(train), train["target"])
        c_scores[c] = probability_metrics(valid["target"].to_numpy(), model.predict_proba(_model_input(valid))[:, 1])["log_loss"]  # type: ignore[assignment]
    best = min(c_scores.values())
    selected_c = min(c for c, score in c_scores.items() if score <= best + C_TIE_TOLERANCE)

    selection_model = make_pipeline(selected_c).fit(_model_input(train), train["target"])
    valid_metrics = evaluate(selection_model, valid)

    # 最終モデル: 学習＋検証期間で再学習し、テスト期間で1回だけ評価する
    train_valid = pd.concat([train, valid])
    final_model = make_pipeline(selected_c).fit(_model_input(train_valid), train_valid["target"])
    test_metrics = evaluate(final_model, test)

    names = final_model.named_steps["preprocess"].get_feature_names_out()
    coefs = final_model.named_steps["model"].coef_[0]
    top = sorted(zip(names, coefs), key=lambda kv: -abs(kv[1]))[:10]

    models_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"baseline_{'smoke_' if is_smoke else ''}{stamp}"
    model_path = models_dir / f"{stem}.joblib"
    report_path = models_dir / f"{stem}_report.json"
    joblib.dump(final_model, model_path)

    report = TrainingReport(
        is_smoke_test=is_smoke,
        period_days=data_period_days(frame["race_date"]),
        split=split,
        prepared=prepared,
        c_scores=c_scores,
        selected_c=selected_c,
        valid_metrics=valid_metrics,
        test_metrics=test_metrics,
        top_coefficients=[(str(n), float(v)) for n, v in top],
        model_path=model_path,
        report_path=report_path,
    )
    report_path.write_text(json.dumps(_report_json(report, data), ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _report_json(report: TrainingReport, data: pd.DataFrame) -> dict[str, object]:
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "is_smoke_test": report.is_smoke_test,
        "notice": "動作確認用。本番の予想には使えません。" if report.is_smoke_test else "",
        "model": "LogisticRegression (L2)",
        "model_file": report.model_path.name,
        "selected_c": report.selected_c,
        "c_candidates_valid_log_loss": {str(c): s for c, s in report.c_scores.items()},
        "features": list(FEATURE_NAMES),
        "data_period_days": report.period_days,
        "data_hash_sha256": _data_hash(data),
        "split": {
            "train_dates": list(report.split.train_dates),
            "valid_dates": list(report.split.valid_dates),
            "test_dates": list(report.split.test_dates),
            "final_model_fit_on": "train+valid",
        },
        "exclusions": {
            "total_rows": report.prepared.total_rows,
            "total_races": report.prepared.total_races,
            "rows_by_abnormal_code": dict(report.prepared.excluded_rows_by_abnormal_code),
            "included_abnormal_rows_by_code": dict(report.prepared.included_abnormal_rows_by_code),
            "races_by_reason": dict(report.prepared.excluded_races_by_reason),
        },
        "valid_metrics_selected_c": report.valid_metrics,
        "test_metrics": report.test_metrics,
        "top_coefficients": report.top_coefficients,
        "win_recovery_note": "確定単勝オッズ×100円による参考値。公式払戻・返還・締切前オッズではない。",
        "versions": {
            "python": sys.version.split()[0],
            **{pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn", "joblib")},
        },
    }


def _fmt(value: object, digits: int = 4) -> str:
    return "計算不可" if value is None else f"{value:.{digits}f}"  # type: ignore[str-format]


def format_training_report(report: TrainingReport) -> str:
    lines: list[str] = []
    if report.is_smoke_test:
        lines += [
            "*" * 60,
            "【動作確認用】データ期間が365日未満のため、本番モデルではありません。",
            "この結果の精度・回収率は偶然の影響が大きく、予想には使えません。",
            "*" * 60,
            "",
        ]
    p = report.prepared
    lines.append(f"データ期間: {report.period_days}日 / 全{p.total_races}レース・{p.total_rows}行")
    def by_code(counter: Counter[str]) -> str:
        return "、".join(f"コード{k}（{code_label(k)}）: {v}行" for k, v in sorted(counter.items())) or "なし"

    lines.append(f"学習・評価・購入から除外した行（未出走・返還対象など）: {by_code(p.excluded_rows_by_abnormal_code)}")
    lines.append(
        "出走したため学習に残した異常コードの行（中止・失格は負け、再騎乗・降着は確定着順）: "
        f"{by_code(p.included_abnormal_rows_by_code)}"
    )
    races = "、".join(f"{k}: {v}レース" for k, v in sorted(p.excluded_races_by_reason.items())) or "なし"
    lines.append(f"除外したレース: {races}")
    lines.append("※評価は上記を除いた限定集計です。")
    lines.append("")
    s = report.split
    lines.append(f"学習  : {s.train_dates[0]} 〜 {s.train_dates[-1]}（{len(s.train_dates)}日）")
    lines.append(f"検証  : {s.valid_dates[0]} 〜 {s.valid_dates[-1]}（{len(s.valid_dates)}日）")
    lines.append(f"テスト: {s.test_dates[0]} 〜 {s.test_dates[-1]}（{len(s.test_dates)}日）")
    lines.append("")
    scores = "、".join(f"C={c}: {_fmt(v)}" for c, v in report.c_scores.items())
    lines.append(f"正則化C の検証Log loss: {scores}")
    lines.append(f"選んだC: {report.selected_c}（最終モデルは学習＋検証期間で再学習）")
    lines.append("")
    for title, metrics in (("検証期間", report.valid_metrics), ("テスト期間", report.test_metrics)):
        lines.append(f"[{title}] {metrics['rows']}行 / {metrics['races']}レース")
        for key, label in (("normalized_p", "表示用勝率p"), ("raw_q", "正規化前q"), ("uniform_baseline", "全馬一律1/頭数")):
            m = metrics[key]
            assert isinstance(m, dict)
            lines.append(
                f"  {label:<14} Log loss {_fmt(m['log_loss'])} / Brier {_fmt(m['brier_score'])} / ROC-AUC {_fmt(m['roc_auc'])}"
            )
        lines.append("  キャリブレーション（表示用勝率p の帯 → 件数・平均予測・実勝率）:")
        for row in metrics["calibration_p"]:  # type: ignore[attr-defined]
            if row["count"]:
                lines.append(
                    f"    {row['range']}: {row['count']:>5}件  予測 {row['mean_predicted']:.3f}  実際 {row['actual_win_rate']:.3f}"
                )
        rec = metrics["win_recovery_reference"]
        assert isinstance(rec, dict)
        lines.append(
            f"  単勝回収率（参考）: {_fmt(rec['recovery_rate_pct'], 1)}%  "
            f"購入{rec['bets']}件・的中{rec['hits']}件・購入額{rec['stake_yen']}円・払戻{rec['payout_yen']:.0f}円"
        )
        lines.append(
            "    ※各レースの推定勝率1位に100円（出走取消・発走除外・競走除外の馬は購入対象外）。"
            "払戻は確定オッズ×100円の参考値で、公式払戻・締切前オッズではありません。"
        )
        lines.append("")
    lines.append("係数の大きい入力（上位10。モデル内部の判断材料で、因果関係ではありません）:")
    for name, value in report.top_coefficients:
        lines.append(f"    {value:+.3f}  {name}")
    lines.append("")
    lines.append(f"モデル保存先: {report.model_path}")
    lines.append(f"レポート保存先: {report.report_path}")
    return "\n".join(lines)
