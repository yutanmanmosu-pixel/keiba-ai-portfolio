"""v9 shadow の前向き記録（forward record）。**購入対象ではない。v8本番・run-timepoints・管理UI・公開ページ・
馬連forward・WIN5 には一切触れない。**

作りの約束（ユーザー要件の運用優先順位: 1.v8予測 2.v8DB保存 3.10分前Cloudflare公開 4.馬連forward 5.v9 shadow）:
- 別プロセスで動く。読むのは本番DBの timepoint_runs / timepoint_predictions / timepoint_odds だけ（v9_momentum
  経由）。新しい JV-Link 取得はしない（run-timepoints が既に保存した時点オッズを読むだけなので、他プロセスの
  JV-Link 呼び出しと競合しない）。書くのは v9_shadow_predictions / v9_shadow_forward_runs だけ。
- 追記のみ。予測テーブルは UPDATE / DELETE をトリガーで禁止する。結果（着順・確定オッズ）は別テーブルに後から入れ、
  view `v9_shadow_prediction_results` で結合する。予測の行には結果を書かない。
- 優先度を下げ（BELOW_NORMAL）、空きメモリが基準を下回ったら**v9側だけ**新規処理を止める（umaren_forward と
  同じ仕組みをそのまま再利用）。締切判定（欠測にするかどうか）だけは、メモリ状況に関係なく毎周期行う。
- 締切: 発走 - DEADLINE_BEFORE_POST を過ぎたら、その race×slot×shadow_model_version は「欠測」のまま記録しない。
  確定オッズ・結果・将来のスナップショットを使って後から再構成することは絶対にしない。
- モデルは forward記録の間、完全に固定する。起動時に candidates ディレクトリを1回だけ読み込み、以後は
  プロセスを再起動しない限り変えない。特徴量・ハイパラ・ブレンド・calibration を変える場合は新しい
  shadow_model_version（新しい候補ディレクトリ）を作ること。同一評価で新旧のバージョンを混在させない。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from keiba_ai import db
from keiba_ai import v9_momentum
from keiba_ai.expected_value import JST
from keiba_ai.prediction_timing import race_start
from keiba_ai.production_calibration import power_normalize
from keiba_ai.umaren_forward import lower_process_priority, process_memory_mb, system_memory_mb, write_metric

DEADLINE_BEFORE_POST = timedelta(seconds=30)   # umaren_forward と同じ基準。これを過ぎたら記録しない（欠測のまま）
POLL_SECONDS = 5.0
MIN_AVAILABLE_MB = 2500        # 空きメモリがこれを下回ったらv9側だけ新規処理を止める（v8・馬連forwardを最優先）
CANDIDATES_DIR = Path("models") / "lgbm" / "candidates"
FROZEN_MANIFEST_PATH = CANDIDATES_DIR / "v9_shadow_forward_frozen.json"
FREEZE_NOTE = ("開発終了（v8/v9最終比較。docs/v9_final_decision_rule.md）まで、特徴量・residual model・"
              "hyperparameter・calibration・blend・B/C選択を一切変更しない。改善案を思いついても現行のforward"
              "対象は書き換えず、別candidateとして扱う（このマニフェストは freeze --force を明示しない限り上書きしない）。")

SCHEMA = """
-- v9 shadow の予測（forward記録専用。凍結。追記のみ。購入対象ではない。promotion判断には使わない）
CREATE TABLE IF NOT EXISTS v9_shadow_predictions (
    prediction_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id                 TEXT NOT NULL,
    race_date                TEXT NOT NULL,
    post_time                TEXT NOT NULL,
    horse_number              TEXT NOT NULL,
    slot                      TEXT NOT NULL CHECK (slot IN ('10', '5')),
    shadow_candidate           TEXT NOT NULL CHECK (shadow_candidate IN ('b_simple', 'c_relative')),
    v8_model_version            TEXT NOT NULL,     -- 入力にしたv8予測のモデル
    v8_predicted_at              TEXT NOT NULL,
    v8_probability                REAL NOT NULL CHECK (v8_probability >= 0 AND v8_probability <= 1),
    v9_probability                REAL NOT NULL CHECK (v9_probability >= 0 AND v9_probability <= 1),
    probability_delta              REAL NOT NULL,    -- v9 - v8
    current_odds                    REAL NOT NULL,    -- 参照時点(slot)のオッズ
    momentum_log_ratio_ref            REAL NOT NULL,   -- 監査用: 30分前→参照時点のlog比
    momentum_rank_in_race              REAL NOT NULL,  -- 監査用: レース内相対モメンタム順位
    predicted_final_odds_v8             REAL NOT NULL, -- 要件5「v8側」= 水準のみ・モメンタム未使用の回帰
    predicted_final_odds_v9              REAL NOT NULL,-- 要件5「v9モメンタム側」= 水準+モメンタムの回帰
    ev_projected_v8                       REAL NOT NULL,-- v8_probability * predicted_final_odds_v8
    ev_projected_v9                        REAL NOT NULL,-- v9_probability * predicted_final_odds_v9
    shadow_model_version                    TEXT NOT NULL, -- v9-10m-shadow-b-... 等（models/lgbm/candidates 配下のディレクトリ名）
    feature_set_version                      TEXT NOT NULL,
    prediction_timestamp                      TEXT NOT NULL, -- v9側で計算した時刻（このPC）。発走より前でなければ保存しない
    UNIQUE (race_id, slot, horse_number, shadow_model_version)
);
CREATE INDEX IF NOT EXISTS idx_v9_shadow_predictions_date ON v9_shadow_predictions(race_date, race_id);
CREATE TRIGGER IF NOT EXISTS v9_shadow_predictions_no_update BEFORE UPDATE ON v9_shadow_predictions
BEGIN SELECT RAISE(ABORT, 'v9_shadow_predictions は追記のみです（保存済みの予測は変更できません）'); END;
CREATE TRIGGER IF NOT EXISTS v9_shadow_predictions_no_delete BEFORE DELETE ON v9_shadow_predictions
BEGIN SELECT RAISE(ABORT, 'v9_shadow_predictions は追記のみです（保存済みの予測は削除できません）'); END;

-- 記録の試行ログ（成功・見送り・失敗の理由）。追記のみ
CREATE TABLE IF NOT EXISTS v9_shadow_forward_runs (
    run_id                INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id               TEXT NOT NULL,
    slot                  TEXT NOT NULL,
    shadow_model_version  TEXT NOT NULL,
    attempted_at          TEXT NOT NULL,
    status                TEXT NOT NULL,      -- recorded / skipped / failed
    reason                TEXT
);
CREATE INDEX IF NOT EXISTS idx_v9_shadow_runs_race ON v9_shadow_forward_runs(race_id, slot, status);
CREATE TRIGGER IF NOT EXISTS v9_shadow_forward_runs_no_update BEFORE UPDATE ON v9_shadow_forward_runs
BEGIN SELECT RAISE(ABORT, 'v9_shadow_forward_runs は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS v9_shadow_forward_runs_no_delete BEFORE DELETE ON v9_shadow_forward_runs
BEGIN SELECT RAISE(ABORT, 'v9_shadow_forward_runs は追記のみです'); END;

-- 答え合わせ用（評価専用）。保存済みのshadow予測に、後から確定した結果を結合する。予測の行は書き換えない。
DROP VIEW IF EXISTS v9_shadow_prediction_results;
CREATE VIEW v9_shadow_prediction_results AS
SELECT p.*,
       rr.finish_position AS actual_finish_position,
       CASE WHEN rr.finish_position = 1 THEN 1 WHEN rr.finish_position IS NOT NULL THEN 0 ELSE NULL END AS actual_win,
       fo.win_odds AS actual_final_odds
FROM v9_shadow_predictions p
LEFT JOIN jv_runner_results rr ON rr.race_id = p.race_id AND rr.horse_number = p.horse_number
LEFT JOIN jv_final_win_odds fo ON fo.race_id = p.race_id AND fo.horse_number = p.horse_number;
"""


def ensure_schema(conn) -> None:  # noqa: ANN001
    conn.executescript(SCHEMA)


# ---------------------------------------------------------------------------------------------------------
# モデル（forward記録の間は完全固定。SHA-256照合で読む）
# ---------------------------------------------------------------------------------------------------------


def _load_group(directory: Path, config: dict, name: str) -> tuple[list, dict]:
    block = config[name]
    boosters = []
    for fname, digest in block["files_sha256"].items():
        data = (directory / fname).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{directory / fname} の SHA-256 が一致しません（モデルファイルが変更されています）")
        boosters.append(lgb.Booster(model_str=data.decode("utf-8")))
    return boosters, block


@dataclass(frozen=True)
class ShadowModel:
    version: str
    horizon: str
    candidate: str
    win_boosters: list
    win_alpha: float
    win_features: tuple[str, ...]
    base_boosters: list
    base_smear: float
    base_features: tuple[str, ...]
    mom_boosters: list
    mom_smear: float
    mom_features: tuple[str, ...]

    @classmethod
    def load(cls, directory: str | Path) -> ShadowModel:
        directory = Path(directory)
        config = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        horizon, candidate = str(config["horizon"]), str(config["candidate"])
        expected = list(v9_momentum.FEATURE_COLUMNS[(horizon, candidate)])
        win_boosters, win_block = _load_group(directory, config, "win_residual")
        if list(win_block["features"]) != expected:
            raise ValueError(f"{directory}: win_residual の features が v9_momentum.FEATURE_COLUMNS と一致しません"
                             f"（保存時={win_block['features']!r} / 現在の定義={expected!r}）。特徴量を変えたら新しい"
                             "shadow_model_versionを作ってください。")
        base_boosters, base_block = _load_group(directory, config, "final_odds_baseline")
        mom_boosters, mom_block = _load_group(directory, config, "final_odds_momentum")
        return cls(str(config["shadow_model_version"]), horizon, candidate, win_boosters, float(win_block["alpha"]),
                   tuple(win_block["features"]), base_boosters, float(base_block["smear"]), tuple(base_block["features"]),
                   mom_boosters, float(mom_block["smear"]), tuple(mom_block["features"]))

    def predict(self, live: v9_momentum.LiveColumns) -> pd.DataFrame:
        """1レースぶんのshadow予測（結果は含まない）。行の並びは live.horse_numbers と同じ。"""
        v8_logit = np.log(np.clip(live.v8_probability, 1e-12, 1 - 1e-12) / np.clip(1 - live.v8_probability, 1e-12, 1 - 1e-12))
        x_win = live.matrix(self.win_features)
        raw = np.mean([b.predict(x_win, raw_score=True, num_threads=1) for b in self.win_boosters], axis=0) + v8_logit
        q = 1.0 / (1.0 + np.exp(-np.clip(raw, -50, 50)))
        race_ids = np.full(len(live.horse_numbers), live.race_id)
        v9_probability = power_normalize(race_ids, q, self.win_alpha)

        x_base = live.matrix(self.base_features)
        ratio_base = np.mean([np.exp(b.predict(x_base, num_threads=1)) for b in self.base_boosters], axis=0) * self.base_smear
        x_mom = live.matrix(self.mom_features)
        ratio_mom = np.mean([np.exp(b.predict(x_mom, num_threads=1)) for b in self.mom_boosters], axis=0) * self.mom_smear
        predicted_final_odds_v8 = live.current_odds * ratio_base
        predicted_final_odds_v9 = live.current_odds * ratio_mom

        return pd.DataFrame({
            "horse_number": live.horse_numbers, "v8_probability": live.v8_probability, "v9_probability": v9_probability,
            "probability_delta": v9_probability - live.v8_probability, "current_odds": live.current_odds,
            "momentum_log_ratio_ref": live.momentum_log_ratio_ref, "momentum_rank_in_race": live.momentum_rank_in_race,
            "predicted_final_odds_v8": predicted_final_odds_v8, "predicted_final_odds_v9": predicted_final_odds_v9,
            "ev_projected_v8": live.v8_probability * predicted_final_odds_v8,
            "ev_projected_v9": v9_probability * predicted_final_odds_v9,
        })


def load_frozen_models(directories: list[str | Path]) -> list[ShadowModel]:
    """forward記録の開始時に1回だけ呼ぶ。以後、プロセスを再起動しない限りこのリストのモデルで固定する。"""
    return [ShadowModel.load(d) for d in directories]


def freeze_forward_candidates(directories: list[Path] | None = None, *, manifest_path: Path = FROZEN_MANIFEST_PATH,
                              base_dir: str | Path = CANDIDATES_DIR, force: bool = False) -> Path:
    """forward記録で使うshadow candidateを、開発終了（最終比較）まで固定する。要件2「forward開始後は変更しない」を
    コードレベルで強制する（discover_latest_candidatesは名前のtimestampで"最新"を選ぶだけなので、あとから
    誰かが再学習すると自動的にすり替わってしまう。freezeしたら record はこのマニフェストのバージョンだけを使う）。

    既にfreeze済みなら、force=True を明示しない限り上書きしない（誤って別モデルに差し替わるのを防ぐ）。
    """
    manifest_path = Path(manifest_path)
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} は既にfreeze済みです。意図的な再freezeなら force=True を指定してください。"
                              f" 現在の内容: {manifest_path.read_text(encoding='utf-8')}")
    dirs = list(directories) if directories is not None else discover_latest_candidates(base_dir)
    if not dirs:
        raise ValueError("candidatesが見つかりません。先に v9_shadow_builder で学習してください。")
    versions = [str(json.loads((Path(d) / "metadata.json").read_text(encoding="utf-8"))["shadow_model_version"]) for d in dirs]
    manifest = {"frozen_at": datetime.now(JST).isoformat(timespec="seconds"), "shadow_model_versions": versions,
               "directories": [Path(d).name for d in dirs], "note": FREEZE_NOTE}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest_path


def load_frozen_candidate_dirs(*, manifest_path: Path = FROZEN_MANIFEST_PATH, base_dir: str | Path = CANDIDATES_DIR) -> list[Path]:
    """freeze済みのshadow candidateディレクトリ一覧を読む（record はこれだけを使う。未freezeなら明示的に止まる）。"""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} がありません。先に `python -m keiba_ai.v9_shadow_record freeze` で"
                                "forward記録の対象を固定してください（開発終了まで変更しない前提のため、freezeなしでは記録しません）。")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [Path(base_dir) / name for name in manifest["directories"]]


def discover_latest_candidates(base_dir: str | Path = CANDIDATES_DIR) -> list[Path]:
    """models/lgbm/candidates/ から v9-*-shadow-* のうち、(horizon, candidate) ごとに最新（ディレクトリ名の
    タイムスタンプが最大）のものだけを選ぶ。複数バージョンが残っていても、記録には1本だけを使う。"""
    base = Path(base_dir)
    if not base.exists():
        return []
    latest: dict[tuple[str, str], Path] = {}
    for directory in sorted(base.glob("v9-*m-shadow-*")):
        meta_path = directory / "metadata.json"
        if not meta_path.exists():
            continue
        config = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (str(config["horizon"]), str(config["candidate"]))
        prior = latest.get(key)
        if prior is None or directory.name > prior.name:
            latest[key] = directory
    return [latest[k] for k in sorted(latest)]


# ---------------------------------------------------------------------------------------------------------
# 保存（追記のみ）
# ---------------------------------------------------------------------------------------------------------

INSERT_COLUMNS = ("race_id", "race_date", "post_time", "horse_number", "slot", "shadow_candidate", "v8_model_version",
                  "v8_predicted_at", "v8_probability", "v9_probability", "probability_delta", "current_odds",
                  "momentum_log_ratio_ref", "momentum_rank_in_race", "predicted_final_odds_v8", "predicted_final_odds_v9",
                  "ev_projected_v8", "ev_projected_v9", "shadow_model_version", "feature_set_version", "prediction_timestamp")


def _log_run(conn, race_id: str, slot: str, version: str, status: str, reason: str | None, now: datetime) -> None:  # noqa: ANN001
    conn.execute("INSERT INTO v9_shadow_forward_runs (race_id, slot, shadow_model_version, attempted_at, status, reason) VALUES (?,?,?,?,?,?)",
                (race_id, slot, version, now.isoformat(timespec="seconds"), status, reason))
    conn.commit()


def already_recorded(conn, race_id: str, slot: str, version: str) -> bool:  # noqa: ANN001
    return conn.execute("SELECT 1 FROM v9_shadow_predictions WHERE race_id=? AND slot=? AND shadow_model_version=? LIMIT 1",
                        (race_id, slot, version)).fetchone() is not None


def record_one(conn, race: dict, model: ShadowModel, *, now: datetime, feature_set_version: str) -> str:  # noqa: ANN001
    """1レース×1候補モデルぶんを記録する。v8予測がまだ・締切超過・記録済みなら書かず、理由を返す。
    v8の予測・保存や10分前公開を遅らせないよう、ここでは何も待たない（呼び出し側がポーリングする）。"""
    race_id, slot = race["race_id"], model.horizon
    post = race_start(race["race_date"], race["start_time"])
    if post is None:
        _log_run(conn, race_id, slot, model.version, "skipped", "no_post_time", now)
        return "skipped:no_post_time"
    if now >= post - DEADLINE_BEFORE_POST:
        _log_run(conn, race_id, slot, model.version, "skipped", "too_late(発走前の期限を過ぎた・欠測のまま)", now)
        return "skipped:too_late"
    if already_recorded(conn, race_id, slot, model.version):
        return "skipped:already_recorded"
    live = v9_momentum.build_live_columns(conn, race_id, slot)
    if live is None:
        return "waiting:v8_prediction_or_odds"
    predicted = model.predict(live)
    meta = {"race_id": race_id, "race_date": race["race_date"], "post_time": post.isoformat(), "slot": slot,
            "shadow_candidate": model.candidate, "v8_model_version": live.win_model_version, "v8_predicted_at": live.win_predicted_at,
            "shadow_model_version": model.version, "feature_set_version": feature_set_version,
            "prediction_timestamp": now.isoformat(timespec="seconds")}
    rows = [{**meta, **row} for row in predicted.to_dict("records")]
    sql = f"INSERT INTO v9_shadow_predictions ({', '.join(INSERT_COLUMNS)}) VALUES ({', '.join('?' * len(INSERT_COLUMNS))})"
    try:
        with conn:
            conn.executemany(sql, [tuple(r[name] for name in INSERT_COLUMNS) for r in rows])
    except Exception as exc:  # noqa: BLE001  sqlite3.IntegrityError 等。v8側には一切影響させない
        _log_run(conn, race_id, slot, model.version, "failed", f"{type(exc).__name__}: {exc}", now)
        return f"failed:{type(exc).__name__}"
    _log_run(conn, race_id, slot, model.version, "recorded", None, now)
    return "recorded"


# ---------------------------------------------------------------------------------------------------------
# 記録ループ（優先度最下位。JV-Linkは一切開かない。DBを読むだけ）
# ---------------------------------------------------------------------------------------------------------


def record_loop(conn, race_date: str, models: list[ShadowModel], *, clock=lambda: datetime.now(JST), sleep=time.sleep,
                max_cycles: int | None = None, log=print, metrics_path=None, min_available_mb: float = MIN_AVAILABLE_MB,
                memory_probe=system_memory_mb, feature_set_version: str = "v9-momentum-v1") -> dict[str, int]:  # noqa: ANN001
    """race_date の全対象レース × 渡された全モデルを、v8のslot予測が完了し次第それぞれ1回ずつ記録する。

    v8・10分前公開・馬連forwardより後（優先度最下位）: JV-Linkは一切開かないため、他プロセスのJV-Link呼び出しとは
    そもそも競合しない。空きメモリが厳しいときは新規処理だけ止め、締切判定は止めない（欠測を見逃さないため）。
    """
    from keiba_ai.timepoints import target_races

    lower_process_priority()
    races = target_races(conn, race_date).to_dict("records")
    pending: set[tuple[str, str]] = {(r["race_id"], m.version) for r in races for m in models}
    done: dict[tuple[str, str], str] = {}
    cycles = 0
    paused_cycles = 0
    low_memory_since: datetime | None = None
    while True:
        cycles += 1
        now = clock()
        memory = memory_probe()
        low_memory = memory is not None and memory[0] < min_available_mb
        if low_memory and low_memory_since is None:
            low_memory_since = now
            log(f"[{now:%H:%M:%S}] 空きメモリが {memory[0]:.0f}MB（基準 {min_available_mb:.0f}MB 未満）のため、"
                "v8・馬連forwardを優先し、v9 shadowの新規記録を一時停止します（締切判定は止めません）。")
            write_metric(metrics_path, {"at": now.isoformat(timespec="seconds"), "event": "paused_low_memory", "avail_mb": round(memory[0])})
        elif not low_memory and low_memory_since is not None:
            paused_seconds = (now - low_memory_since).total_seconds()
            log(f"[{now:%H:%M:%S}] 空きメモリが {memory[0]:.0f}MB に回復したので、v9 shadowの記録を再開します（{paused_seconds:.0f}秒停止）。")
            write_metric(metrics_path, {"at": now.isoformat(timespec="seconds"), "event": "resumed_after_low_memory",
                                        "avail_mb": round(memory[0]), "paused_seconds": round(paused_seconds)})
            low_memory_since = None
        if low_memory:
            paused_cycles += 1
        for race in races:
            for model in models:
                key = (race["race_id"], model.version)
                if key in done:
                    continue
                post = race_start(race["race_date"], race["start_time"])
                if post is None or now >= post - DEADLINE_BEFORE_POST:
                    if post is not None and not already_recorded(conn, race["race_id"], model.horizon, model.version):
                        _log_run(conn, race["race_id"], model.horizon, model.version, "skipped", "deadline_passed_without_record(欠測)", now)
                    done[key] = "expired"
                    continue
                if low_memory:
                    continue    # メモリが厳しい間は新規記録をしない（次の周期以降に再検討する。締切超過は上で別途判定済み）
                began = time.perf_counter()
                result = record_one(conn, race, model, now=now, feature_set_version=feature_set_version)
                total = time.perf_counter() - began
                if result == "recorded" or result.startswith("skipped"):
                    done[key] = result
                    proc = process_memory_mb()
                    write_metric(metrics_path, {"at": now.isoformat(timespec="seconds"), "race_id": race["race_id"],
                                                "shadow_model_version": model.version, "result": result, "total_s": round(total, 3),
                                                "rss_now_mb": round(proc[1]) if proc else None})
                    log(f"[{now:%H:%M:%S}] {race['race_id']} {model.version}: {result}（{total:.2f}秒）")
        if len(done) == len(pending) or (max_cycles and cycles >= max_cycles):
            break
        sleep(POLL_SECONDS)
    counts: dict[str, int] = {}
    for value in done.values():
        counts[value.split(":")[0]] = counts.get(value.split(":")[0], 0) + 1
    if paused_cycles:
        counts["paused_low_memory_cycles"] = paused_cycles
    return counts


def status(conn, race_date: str) -> dict[str, object]:  # noqa: ANN001
    per_model = conn.execute("SELECT shadow_model_version, COUNT(DISTINCT race_id), COUNT(*) FROM v9_shadow_predictions"
                             " WHERE race_date=? GROUP BY shadow_model_version", (race_date,)).fetchall()
    skipped = conn.execute("SELECT reason, COUNT(*) FROM v9_shadow_forward_runs r JOIN jv_races j ON j.race_id = r.race_id"
                           " WHERE j.race_date=? AND r.status != 'recorded' GROUP BY reason", (race_date,)).fetchall()
    return {"by_shadow_model_version": {v: {"races": r, "rows": n} for v, r, n in per_model}, "skipped": dict(skipped)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v9 shadow の前向き記録（購入対象ではない・追記のみ・v8本番とは別プロセス）")
    parser.add_argument("--db", default=str(db.DEFAULT_DB_PATH))
    parser.add_argument("--candidates-dir", default=str(CANDIDATES_DIR))
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("init", "テーブルとviewを作る（何度実行してもよい）"),
                       ("freeze", "forward記録で使うshadow candidateを、開発終了まで固定する（最初に1回だけ実行）"),
                       ("record", "v8の各時点予測が完了し次第、freeze済みのv9 shadowを記録する"), ("status", "記録の状況")):
        p = sub.add_parser(name, help=text)
        if name == "status":
            p.add_argument("--date", required=True, help="YYYYMMDD")
        if name == "record":
            p.add_argument("--date", required=True, help="YYYYMMDD")
            p.add_argument("--metrics-log", default="logs/v9_shadow_record_metrics.jsonl", help="処理時間・メモリの計測ログ（JSON Lines）")
            p.add_argument("--min-available-mb", type=float, default=MIN_AVAILABLE_MB, help="空きメモリがこれを下回ったらv9側だけ止める")
        if name == "freeze":
            p.add_argument("--force", action="store_true", help="既にfreeze済みでも上書きする（意図的な再freezeのときだけ使う）")
    args = parser.parse_args(argv)
    with db.connect(args.db) as conn:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_schema(conn)
        if args.command == "init":
            print("v9_shadow_predictions / v9_shadow_forward_runs / view v9_shadow_prediction_results を用意しました。")
            return 0
        manifest_path = Path(args.candidates_dir) / FROZEN_MANIFEST_PATH.name   # --candidates-dir に対応させる（既定値固定にしない）
        if args.command == "freeze":
            try:
                path = freeze_forward_candidates(base_dir=args.candidates_dir, manifest_path=manifest_path, force=args.force)
            except (FileExistsError, ValueError) as exc:
                print(str(exc))
                return 1
            manifest = json.loads(path.read_text(encoding="utf-8"))
            print(f"固定しました: {manifest['shadow_model_versions']}（{path}）。開発終了まで変更しません。")
            return 0
        day = f"{args.date[:4]}-{args.date[4:6]}-{args.date[6:]}"
        if args.command == "record":
            try:
                candidate_dirs = load_frozen_candidate_dirs(manifest_path=manifest_path, base_dir=args.candidates_dir)
                models = load_frozen_models(candidate_dirs)
            except (FileNotFoundError, KeyError, ValueError) as exc:
                print(f"固定済みモデルを読み込めませんでした（{type(exc).__name__}: {exc}）。"
                     " models/lgbm/candidates の中身と v9_shadow_forward_frozen.json を確認してください。")
                return 1
            print(f"v9 shadow の前向き記録を開始します（{day}）。購入対象ではありません。固定モデル: "
                 f"{[m.version for m in models]}。Ctrl+C で止められます。")
            print("結果:", record_loop(conn, day, models, metrics_path=args.metrics_log, min_available_mb=args.min_available_mb))
        else:
            print(status(conn, day))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
