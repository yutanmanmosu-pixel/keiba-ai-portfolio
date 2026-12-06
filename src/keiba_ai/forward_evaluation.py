"""前向き評価: 発走前に保存した v1（本番）と v2 HGB（実験）の予測だけを、確定結果と照合する（モデルは実行しない）。

- 使う予測: 登録（forward_registration.json）以後に保存され、発走時刻より前の予測時刻で、モデル版と SHA-256 が
  登録と一致するもの。後からモデルを再実行した予測は発走時刻以後になるため含まれない。
- v1 と v2 の両方に発走前の予測があり、予測した馬と実際の出走馬（取消・除外を除く）が一致するレースだけを主集計にする。
  予測後に取消・除外が出たレースは別集計。
- 最初の発走前予測（first）と、発走時刻より前の最新の予測（latest。主）を分けて評価する。
- 評価結果を見ても、再学習・特徴量変更・補正変更・本番昇格は自動では行わない。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from keiba_ai.eligibility import REFUND_CODES
from keiba_ai.forward_v2 import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    MIN_RACES_FOR_DECISION,
    ODDS_BANDS,
    PROBABILITY_BINS,
    PROBABILITY_SUM_TOLERANCE,
    ForwardRegistration,
)
from keiba_ai.prediction_timing import race_start
from keiba_ai.production_features import row_status

SNAPSHOT_KINDS: tuple[str, ...] = ("latest", "first")
SNAPSHOT_LABELS = {"latest": "発走時刻より前の最新の予測（主）", "first": "最初の発走前予測"}
INSUFFICIENT_LABEL = "性能判断には不足"
P_FLOOR = 1e-15


def _parse(value: object) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value) == "":
        return None
    moment = datetime.fromisoformat(str(value))
    return moment if moment.tzinfo else moment.astimezone()


def _in(values: list[str]) -> str:
    return ",".join("?" for _ in values)


@dataclass
class EvaluationInput:
    predictions: pd.DataFrame  # 採用した予測（model: v1 / v2）
    excluded_predictions: dict[str, int]
    races: pd.DataFrame
    results: pd.DataFrame
    odds: pd.DataFrame


def load_inputs(conn: sqlite3.Connection, registration: ForwardRegistration) -> EvaluationInput:
    versions = {"v1": (str(registration.v1["model_version"]), str(registration.v1["model_sha256"])),
                "v2": (registration.model_version, registration.model_sha256)}
    frames = []
    for label, (version, _sha) in versions.items():
        part = pd.read_sql_query(
            "SELECT race_id, horse_number, horse_id, win_probability, model_version, model_sha256, predicted_at,"
            " track_condition_code, track_condition_source FROM win_predictions WHERE model_version = ?",
            conn, params=(version,), dtype={"horse_number": "object", "horse_id": "object", "model_sha256": "object",
                                            "track_condition_code": "object", "track_condition_source": "object",
                                            "predicted_at": "object", "race_id": "object"},
        )
        frames.append(part.assign(model=label))
    predictions = pd.concat(frames, ignore_index=True)
    race_ids = sorted(predictions["race_id"].unique().tolist())
    races = pd.read_sql_query(f"SELECT race_id, race_key, race_date, start_time FROM jv_races WHERE race_id IN ({_in(race_ids)})",
                              conn, params=race_ids, dtype="object") if race_ids else pd.DataFrame(columns=["race_id", "race_key", "race_date", "start_time"])
    results = pd.read_sql_query(
        f"SELECT race_id, horse_number, abnormal_code AS result_abnormal_code, finish_position FROM jv_runner_results WHERE race_id IN ({_in(race_ids)})",
        conn, params=race_ids, dtype={"race_id": "object", "horse_number": "object", "result_abnormal_code": "object"},
    ) if race_ids else pd.DataFrame(columns=["race_id", "horse_number", "result_abnormal_code", "finish_position"])
    odds = pd.read_sql_query(
        f"SELECT race_id, horse_number, win_odds FROM jv_final_win_odds WHERE race_id IN ({_in(race_ids)})",
        conn, params=race_ids, dtype={"race_id": "object", "horse_number": "object"},
    ) if race_ids else pd.DataFrame(columns=["race_id", "horse_number", "win_odds"])

    registered = _parse(registration.registered_at)
    starts = {str(r.race_id): race_start(r.race_date, r.start_time) for r in races.itertuples(index=False)}
    excluded: dict[str, int] = {}
    keep = []
    for r in predictions.itertuples(index=False):
        label = r.model
        reason = None
        if str(r.model_sha256 or "") != versions[label][1]:
            reason = "モデルの SHA-256 が登録と違う予測"
        else:
            predicted = _parse(r.predicted_at)
            start = starts.get(str(r.race_id))
            if predicted is None or (registered is not None and predicted < registered):
                reason = "登録より前の予測"
            elif start is None:
                reason = "発走時刻が不明なレースの予測"
            elif predicted >= start:
                reason = "発走時刻以後に保存された予測"
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
        keep.append(reason is None)
    return EvaluationInput(predictions.loc[pd.Series(keep, index=predictions.index, dtype=bool)].reset_index(drop=True), excluded, races, results, odds)


# ---- 指標 ------------------------------------------------------------------------------------------------


def race_log_losses(frame: pd.DataFrame, column: str) -> pd.Series:
    """レースごとの −log(1着馬の p)。"""
    winners = frame[frame["y"] == 1]
    return -np.log(np.clip(winners.set_index("race_id")[column].astype(float), P_FLOOR, 1.0))


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def model_metrics(frame: pd.DataFrame, column: str) -> dict[str, object]:
    y, p = frame["y"].to_numpy(dtype=float), frame[column].to_numpy(dtype=float)
    clipped = np.clip(p, P_FLOOR, 1 - P_FLOOR)
    ordered = frame.sort_values(["race_id", column, "horse_number"], ascending=[True, False, True])
    top = ordered.drop_duplicates("race_id")
    bins = pd.cut(frame[column], PROBABILITY_BINS, right=False)
    calibration = [
        {"bin": f"{interval.left:.2f}〜{min(interval.right, 1.0):.2f}", "rows": int(len(part)),
         "mean_predicted": float(part[column].mean()) if len(part) else None, "actual_win_rate": float(part["y"].mean()) if len(part) else None}
        for interval, part in frame.groupby(bins, observed=False)
    ]
    return {
        "race_log_loss": float(race_log_losses(frame, column).mean()) if len(frame) else None,
        "brier": float(np.mean((p - y) ** 2)) if len(frame) else None,
        "row_log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))) if len(frame) else None,
        "roc_auc": _auc(y, p),
        "top1_win_rate": float(top["y"].mean()) if len(top) else None,
        "calibration": calibration,
    }


def paired_race_bootstrap(frame: pd.DataFrame, *, replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED) -> dict[str, object]:
    """v2 − v1 のレース単位 Log Loss と Brier の差、レース単位のペアブートストラップ95%区間。"""
    ll = pd.DataFrame({"v1": race_log_losses(frame, "p_v1"), "v2": race_log_losses(frame, "p_v2")})
    squares = frame.assign(b1=(frame["p_v1"] - frame["y"]) ** 2, b2=(frame["p_v2"] - frame["y"]) ** 2)
    brier = squares.groupby("race_id").agg(b1=("b1", "sum"), b2=("b2", "sum"), n=("y", "size")).loc[ll.index]
    n = len(ll)
    if n == 0:
        return {"races": 0, "race_log_loss_diff": None, "brier_diff": None}
    diff_ll = ll["v2"].to_numpy() - ll["v1"].to_numpy()
    b1, b2, rows = brier["b1"].to_numpy(), brier["b2"].to_numpy(), brier["n"].to_numpy()
    rng = np.random.default_rng(seed)
    samples_ll, samples_b = np.empty(replicates), np.empty(replicates)
    for i in range(replicates):
        idx = rng.integers(0, n, n)
        samples_ll[i] = diff_ll[idx].mean()
        samples_b[i] = (b2[idx].sum() - b1[idx].sum()) / rows[idx].sum()
    return {
        "races": n,
        "race_log_loss_diff": {"difference": float(diff_ll.mean()), "ci95_low": float(np.percentile(samples_ll, 2.5)),
                               "ci95_high": float(np.percentile(samples_ll, 97.5)), "share_v2_better": float((samples_ll < 0).mean())},
        "brier_diff": {"difference": float((b2.sum() - b1.sum()) / rows.sum()), "ci95_low": float(np.percentile(samples_b, 2.5)),
                       "ci95_high": float(np.percentile(samples_b, 97.5))},
    }


def track_group(code: object) -> str:
    text = "" if code is None or (isinstance(code, float) and pd.isna(code)) else str(code).strip()
    if text == "1":
        return "良"
    if text in ("2", "3", "4"):
        return "道悪"
    return "馬場欠損"


def odds_band(odds: object) -> str | None:
    if odds is None or pd.isna(odds) or float(odds) <= 0:  # type: ignore[arg-type]
        return None
    for label, low, high in ODDS_BANDS:
        if (low == 0.0 and float(odds) <= high) or (low < float(odds) <= high):  # type: ignore[arg-type]
            return label
    return None


# ---- 対象の組立て ------------------------------------------------------------------------------------------


def _snapshot(predictions: pd.DataFrame, model: str, kind: str) -> pd.DataFrame:
    part = predictions[predictions["model"] == model]
    if part.empty:
        return part
    stamps = part.groupby("race_id")["predicted_at"].agg(lambda s: sorted(s, key=_parse)[-1 if kind == "latest" else 0])
    chosen = part[part["predicted_at"] == part["race_id"].map(stamps)]
    return chosen


def assemble(inputs: EvaluationInput, kind: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], dict[str, object]]:
    """(主集計の馬ごとの表, 予測後取消・除外レースの表, 除外したレースの理由別件数, 確率合計の検査)。"""
    v1, v2 = _snapshot(inputs.predictions, "v1", kind), _snapshot(inputs.predictions, "v2", kind)
    sums = pd.concat([v1.assign(model="v1"), v2.assign(model="v2")]).groupby(["model", "race_id"])["win_probability"].sum()
    probability_sum = {"snapshots": int(len(sums)), "max_abs_deviation": float((sums - 1).abs().max()) if len(sums) else None,
                       "outside_tolerance": int(((sums - 1).abs() > PROBABILITY_SUM_TOLERANCE).sum())}
    results = inputs.results.copy()
    status = row_status(results) if len(results) else None
    if status is not None:
        results["started"], results["refund"], results["win"] = status.started.to_numpy(), status.refund.to_numpy(), status.win.to_numpy()
    race_dates = inputs.races.set_index("race_id")["race_date"].to_dict()
    odds = inputs.odds.set_index(["race_id", "horse_number"])["win_odds"].to_dict() if len(inputs.odds) else {}
    excluded: dict[str, int] = {}
    main_rows, scratched_rows = [], []
    for race_id in sorted(set(v1["race_id"]) | set(v2["race_id"])):
        h1 = v1[v1["race_id"] == race_id]
        h2 = v2[v2["race_id"] == race_id]
        if h1.empty or h2.empty:
            reason = "v1 と v2 の片方だけに発走前の予測がある"
        else:
            reason = None
        res = results[results["race_id"] == race_id] if len(results) else results
        if reason is None and (res.empty or int(res["win"].sum()) != 1):
            reason = "結果が未確定、または1着同着・1着なし"
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        started = set(res.loc[res["started"], "horse_number"])
        refund = set(res.loc[res["refund"], "horse_number"])
        winners = set(res.loc[res["win"], "horse_number"])
        set1, set2 = set(h1["horse_number"]), set(h2["horse_number"])
        p2 = h2.set_index("horse_number")
        track = track_group(h2["track_condition_code"].iloc[0])
        if (set1 | set2) & refund:
            target = scratched_rows
        elif set1 == started and set2 == started:
            target = main_rows
        else:
            excluded["予測した馬と実際の出走馬が一致しない"] = excluded.get("予測した馬と実際の出走馬が一致しない", 0) + 1
            continue
        p1 = h1.set_index("horse_number")
        for number in sorted(started & set1 & set2):
            target.append({
                "race_id": race_id, "race_date": race_dates.get(race_id), "horse_number": number,
                "y": int(number in winners), "p_v1": float(p1.loc[number, "win_probability"]),
                "p_v2": float(p2.loc[number, "win_probability"]), "track": track,
                "final_odds": odds.get((race_id, number)),
                "predicted_at_v1": str(h1["predicted_at"].iloc[0]), "predicted_at_v2": str(h2["predicted_at"].iloc[0]),
            })
    columns = ["race_id", "race_date", "horse_number", "y", "p_v1", "p_v2", "track", "final_odds", "predicted_at_v1", "predicted_at_v2"]
    return pd.DataFrame(main_rows, columns=columns), pd.DataFrame(scratched_rows, columns=columns), excluded, probability_sum


def _renormalize(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in ("p_v1", "p_v2"):
        result[column] = result[column] / result.groupby("race_id")[column].transform("sum")
    return result


def _pair_summary(frame: pd.DataFrame, *, bootstrap: bool = True) -> dict[str, object]:
    if frame.empty:
        return {"races": 0}
    ll1, ll2 = race_log_losses(frame, "p_v1"), race_log_losses(frame, "p_v2")
    summary: dict[str, object] = {"races": int(frame["race_id"].nunique()), "rows": int(len(frame)),
                                  "race_log_loss_v1": float(ll1.mean()), "race_log_loss_v2": float(ll2.mean()),
                                  "race_log_loss_diff_v2_minus_v1": float(ll2.mean() - ll1.mean())}
    if bootstrap:
        summary["paired_bootstrap"] = paired_race_bootstrap(frame)
    return summary


def evaluate_snapshot(inputs: EvaluationInput, kind: str) -> dict[str, object]:
    main, scratched, excluded, probability_sum = assemble(inputs, kind)
    races = int(main["race_id"].nunique()) if len(main) else 0
    report: dict[str, object] = {
        "snapshot": kind, "label": SNAPSHOT_LABELS[kind], "races": races, "rows": int(len(main)),
        "excluded_races": excluded, "probability_sum": probability_sum,
        "sufficient_for_decision": races >= MIN_RACES_FOR_DECISION,
    }
    if races == 0:
        report["scratched_after_prediction"] = _pair_summary(_renormalize(scratched), bootstrap=False) if len(scratched) else {"races": 0}
        return report
    report["models"] = {"v1": model_metrics(main, "p_v1"), "v2": model_metrics(main, "p_v2")}
    report["paired"] = paired_race_bootstrap(main)
    report["by_track_condition"] = {g: _pair_summary(main[main["track"] == g]) for g in ("良", "道悪", "馬場欠損")}
    bands = main["final_odds"].map(odds_band)
    report["odds_bands_post_hoc"] = {
        label: {"rows": int((bands == label).sum()),
                "actual_win_rate": float(main.loc[bands == label, "y"].mean()) if (bands == label).any() else None,
                "mean_p_v1": float(main.loc[bands == label, "p_v1"].mean()) if (bands == label).any() else None,
                "mean_p_v2": float(main.loc[bands == label, "p_v2"].mean()) if (bands == label).any() else None}
        for label, _low, _high in ODDS_BANDS
    }
    longshot = report["odds_bands_post_hoc"]["100倍超"]  # type: ignore[index]
    rate = longshot["actual_win_rate"]
    report["longshot_overestimation"] = {
        "rows": longshot["rows"],
        "ratio_v1": (longshot["mean_p_v1"] / rate) if rate else None,
        "ratio_v2": (longshot["mean_p_v2"] / rate) if rate else None,
        "note": "予測勝率の平均 ÷ 実勝率（1より大きいほど過大評価）。実勝率0のときは比を出さない。確定オッズによる事後診断。",
    }
    months = main["race_date"].str.slice(0, 7)
    report["by_month"] = {month: _pair_summary(main[months == month], bootstrap=False) for month in sorted(months.unique())}
    cumulative = {}
    for month in sorted(months.unique()):
        cumulative[month] = _pair_summary(main[months <= month], bootstrap=False)
    report["cumulative"] = cumulative
    report["scratched_after_prediction"] = _pair_summary(_renormalize(scratched), bootstrap=False) if len(scratched) else {"races": 0}
    return report


def evaluate_forward(conn: sqlite3.Connection, registration: ForwardRegistration, *, now: datetime | None = None) -> dict[str, object]:
    inputs = load_inputs(conn, registration)
    return {
        "evaluated_at": (now or datetime.now()).astimezone().isoformat(timespec="seconds"),
        "status": "保存済みの発走前予測だけの評価。結果を見ても、再学習・特徴量変更・補正変更・本番昇格は自動では行わない。",
        "v1": {"model_version": registration.v1["model_version"], "model_sha256": registration.v1["model_sha256"]},
        "v2": {"model_version": registration.model_version, "model_sha256": registration.model_sha256, "status": "実験モデル・本番未採用"},
        "registered_at": registration.registered_at,
        "min_races_for_decision": MIN_RACES_FOR_DECISION,
        "excluded_predictions": inputs.excluded_predictions,
        "snapshots": {kind: evaluate_snapshot(inputs, kind) for kind in SNAPSHOT_KINDS},
        "post_race_notice": "オッズ帯別は確定オッズ（締切後の値）による事後診断で、採否判断には使わない。",
    }


# ---- 表示 ------------------------------------------------------------------------------------------------


def _f(value: object, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"  # type: ignore[arg-type]


def format_evaluation(report: dict[str, object]) -> str:
    lines = [
        "前向き評価（保存済みの発走前予測だけ。モデルは再実行していません）",
        f"  v1 本番: {report['v1']['model_version']}  /  v2 実験（本番未採用）: {report['v2']['model_version']}",  # type: ignore[index]
        f"  登録 {report['registered_at']}  評価 {report['evaluated_at']}",
    ]
    if report["excluded_predictions"]:
        lines.append("  使わなかった予測の行: " + "、".join(f"{k} {v}" for k, v in report["excluded_predictions"].items()))  # type: ignore[union-attr]
    for kind, snap in report["snapshots"].items():  # type: ignore[union-attr]
        lines.append(f"\n[{snap['label']}] 対象 {snap['races']:,}レース / {snap['rows']:,}頭")
        if not snap["sufficient_for_decision"]:
            lines.append(f"  *** {INSUFFICIENT_LABEL}（対象 {snap['races']:,}レース。原則 {MIN_RACES_FOR_DECISION:,}レース以上、または約3か月経過後に判断） ***")
        if snap["excluded_races"]:
            lines.append("  除外したレース: " + "、".join(f"{k} {v}" for k, v in snap["excluded_races"].items()))
        ps = snap["probability_sum"]
        lines.append(f"  レース内確率合計: {ps['snapshots']}件、最大のずれ {_f(ps['max_abs_deviation'], 8)}、許容外 {ps['outside_tolerance']}件")
        if not snap["races"]:
            continue
        m1, m2 = snap["models"]["v1"], snap["models"]["v2"]
        lines.append("  指標            v1        v2")
        for key, label in (("race_log_loss", "レース単位LogLoss"), ("brier", "Brier"), ("roc_auc", "ROC-AUC"),
                           ("top1_win_rate", "勝率1位の勝率"), ("row_log_loss", "馬単位LogLoss")):
            lines.append(f"  {label:<14} {_f(m1[key])}  {_f(m2[key])}")
        pair = snap["paired"]["race_log_loss_diff"]
        lines.append(f"  v2 − v1 のレース単位LogLoss差 {_f(pair['difference'], 5)}（95%区間 {_f(pair['ci95_low'], 5)}〜{_f(pair['ci95_high'], 5)}）")
        for group, summary in snap["by_track_condition"].items():
            if summary["races"]:
                ci = summary["paired_bootstrap"]["race_log_loss_diff"]
                lines.append(f"  馬場 {group}: {summary['races']}レース  差 {_f(summary['race_log_loss_diff_v2_minus_v1'], 5)}"
                             f"（95%区間 {_f(ci['ci95_low'], 5)}〜{_f(ci['ci95_high'], 5)}）")
            else:
                lines.append(f"  馬場 {group}: 0レース")
        lines.append("  オッズ帯別（事後診断・確定オッズ）:")
        for label, band in snap["odds_bands_post_hoc"].items():
            lines.append(f"    {label}: {band['rows']}頭  実勝率 {_f(band['actual_win_rate'])}  予測平均 v1 {_f(band['mean_p_v1'])} / v2 {_f(band['mean_p_v2'])}")
        lo = snap["longshot_overestimation"]
        lines.append(f"  大穴（100倍超）の過大評価 予測÷実勝率: v1 {_f(lo['ratio_v1'], 2)} / v2 {_f(lo['ratio_v2'], 2)}")
        for month, summary in snap["by_month"].items():
            cum = snap["cumulative"][month]
            lines.append(f"  {month}: {summary['races']}レース 差 {_f(summary['race_log_loss_diff_v2_minus_v1'], 5)}  累計 {cum['races']}レース 差 {_f(cum['race_log_loss_diff_v2_minus_v1'], 5)}")
        scratched = snap["scratched_after_prediction"]
        lines.append(f"  予測後の取消・除外があったレース（別集計・出走馬で再正規化）: {scratched['races']}レース"
                     + (f"  v1 {_f(scratched['race_log_loss_v1'])} / v2 {_f(scratched['race_log_loss_v2'])}" if scratched["races"] else ""))
    lines.append(f"\n※{report['post_race_notice']}")
    lines.append("※評価結果による再学習・特徴量変更・補正変更・本番昇格は自動では行いません（本番昇格はユーザーの判断が必要）。")
    return "\n".join(lines)
