"""学習・評価に使ったデータセットを pickle で保存する（再学習・再現用のスナップショット）。

正本は SQLite（data/processed/keiba.db）で、ここで作る pickle はその写しです。毎回 DB から特徴量を作り直さなくても、
同じ行・同じ列で学習や再評価をやり直せるようにするためのものです。**DB もモデルも一切変更しません**（読取り専用で開く）。

中身（1つの dict）:
    train / validation / reference : 特徴量つきの DataFrame（race_id・race_date・horse_number・target を必ず含む）
    feature_names                  : v7 の運用モデルが実際に使う特徴量名（候補の metadata.json の base_feature_names）
    model_version / feature_version / feature_definition_sha256 : どのモデル・どの特徴量定義で作ったか
    periods / created_at / source_db / note                     : 期間・作成日時・元の DB・注意書き

期間（models/lgbm/candidates/timepoint-v7-live-… の training_period / validation_period に合わせる）:
    train      2018-01-01〜2024-12-31（材料の集計は 2017-01-01 から）
    validation 2022-01-01〜2024-12-31（walk-forward の検証対象年。train と同じ作り方で race_date で切り出したもの）
    reference  2025-01-01〜データ最終日（選択には使わない参考期間）

特徴量は v6（jv-features-v6）の作り方をそのまま使うので、**未来情報は入りません**。当該レースの結果から作った列は無く、
過去走の集計だけで作られています（着差・タイム指数・コース形状などは、そのレースの日より前の走・レースだけを使う）。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd

from keiba_ai.errors import KeibaAIError

# 本番で稼働中の v7 候補（特徴量名・特徴量定義の SHA-256 はここから読む）
DEFAULT_CANDIDATE = Path("models") / "lgbm" / "candidates" / "timepoint-v7-live-20260920-195723"
DEFAULT_SNAPSHOT_DIR = Path("data") / "snapshots"

HISTORY_FROM = "2017-01-01"  # 過去走の集計を始める日（これより前の走は数えない）
TRAIN_FROM = "2018-01-01"
TRAIN_TO = "2024-12-31"
VALIDATION_FROM = "2022-01-01"
VALIDATION_TO = "2024-12-31"
REFERENCE_FROM = "2025-01-01"

SPLITS: tuple[str, ...] = ("train", "validation", "reference")
KEY_COLUMNS: tuple[str, ...] = ("race_id", "race_date", "horse_number", "target")
NOTE = (
    "未来情報を含まない。特徴量は過去走の集計だけで作られている"
    "（当該レースの結果・着差・確定オッズから作った特徴量は無い）。"
    "target は最終公式着順で1着なら1。正本は SQLite で、この pickle は再学習・再現用のスナップショット。"
)


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """SQLite を読取り専用（mode=ro）で開く。db.connect は表の作成・列の追加を行うため使わない。"""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise KeibaAIError(f"データベースが見つかりません: {path}")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def latest_result_date(conn: sqlite3.Connection) -> str:
    """確定結果が入っている最終開催日。"""
    row = conn.execute(
        "SELECT MAX(ra.race_date) FROM jv_runner_results re JOIN jv_races ra ON ra.race_id = re.race_id"
    ).fetchone()
    if not row or not row[0]:
        raise KeibaAIError("確定結果が1件もありません（先に成績を取り込んでください）。")
    return str(row[0])


def load_candidate_metadata(candidate_dir: str | Path = DEFAULT_CANDIDATE) -> dict[str, object]:
    """運用モデル候補の metadata.json を読む（特徴量名・版・特徴量定義の SHA-256 を取る）。"""
    path = Path(candidate_dir) / "metadata.json"
    if not path.is_file():
        raise KeibaAIError(f"候補の metadata.json がありません: {path}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    for key in ("version", "base_feature_names", "base_feature_set_version", "base_feature_definition_sha256"):
        if key not in meta:
            raise KeibaAIError(f"{path} に {key} がありません。")
    return meta


def build_dataset_frame(conn: sqlite3.Connection, to_date: str, *, log: Callable[[str], None] | None = _log) -> pd.DataFrame:
    """今回の v6/v7 の評価と同じ経路で、2018-01-01〜to_date の特徴量つきデータセットを作る（10分ほどかかる）。"""
    from keiba_ai.production_features import prepare_model_dataset
    from keiba_ai.production_features_v6 import build_features_v6, load_feature_source_v6

    say = log or (lambda _message: None)
    say(f"材料の読込み（{HISTORY_FROM}〜{to_date}）")
    source = load_feature_source_v6(conn, HISTORY_FROM, to_date)
    say(f"材料 {len(source):,}行 → 特徴量の作成（jv-features-v6）")
    features = build_features_v6(source)
    say(f"学習・評価に使う行の選別（{TRAIN_FROM}〜{to_date}）")
    frame = prepare_model_dataset(source, features, TRAIN_FROM, to_date).frame
    say(f"データセット {len(frame):,}行 × {len(frame.columns)}列")
    return frame


def split_frames(frame: pd.DataFrame, to_date: str) -> dict[str, pd.DataFrame]:
    """race_date で train / validation / reference に切り出す（validation は train の一部と重なる）。"""
    date = frame["race_date"].astype(str)
    return {
        "train": frame[date.between(TRAIN_FROM, TRAIN_TO)].reset_index(drop=True),
        "validation": frame[date.between(VALIDATION_FROM, VALIDATION_TO)].reset_index(drop=True),
        "reference": frame[date.between(REFERENCE_FROM, to_date)].reset_index(drop=True),
    }


def period_of(frame: pd.DataFrame) -> dict[str, object]:
    """DataFrame の期間（最小・最大の race_date）と大きさ。"""
    if frame.empty:
        return {"from": None, "to": None, "rows": 0, "columns": int(len(frame.columns)), "races": 0}
    date = frame["race_date"].astype(str)
    return {
        "from": str(date.min()), "to": str(date.max()),
        "rows": int(len(frame)), "columns": int(len(frame.columns)),
        "races": int(frame["race_id"].nunique()),
    }


def _check_columns(frames: dict[str, pd.DataFrame], feature_names: list[str], where: str) -> None:
    for split, frame in frames.items():
        missing_keys = [c for c in KEY_COLUMNS if c not in frame.columns]
        if missing_keys:
            raise KeibaAIError(f"{where}: {split} に必要な列がありません: {', '.join(missing_keys)}")
        missing = [name for name in feature_names if name not in frame.columns]
        if missing:
            head = "、".join(missing[:5]) + ("ほか" if len(missing) > 5 else "")
            raise KeibaAIError(f"{where}: {split} に feature_names の列が {len(missing)}個ありません: {head}")


def build_payload(
    frames: dict[str, pd.DataFrame],
    *,
    feature_names: list[str],
    model_version: str,
    feature_version: str,
    feature_definition_sha256: str,
    source_db: str,
    created_at: str | None = None,
) -> dict[str, object]:
    """保存する dict を組み立てる（DataFrame とメタ情報）。列の検査もここで行う。"""
    missing_splits = [s for s in SPLITS if s not in frames]
    if missing_splits:
        raise KeibaAIError(f"スナップショットに {', '.join(missing_splits)} がありません。")
    names = list(feature_names)
    _check_columns(frames, names, "保存前の検査")
    return {
        **{split: frames[split] for split in SPLITS},
        "feature_names": names,
        "model_version": model_version,
        "feature_version": feature_version,
        "feature_definition_sha256": feature_definition_sha256,
        "key_columns": list(KEY_COLUMNS),
        "periods": {split: period_of(frames[split]) for split in SPLITS},
        "created_at": created_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_db": source_db,
        "note": NOTE,
    }


def write_snapshot(payload: dict[str, object], path: str | Path) -> Path:
    """dict を pickle で保存する（拡張子が .gz などなら pandas が圧縮する）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(payload, out)
    return out


def save_snapshot(
    conn: sqlite3.Connection,
    *,
    path: str | Path,
    candidate_dir: str | Path = DEFAULT_CANDIDATE,
    to_date: str | None = None,
    source_db: str | None = None,
    log: Callable[[str], None] | None = _log,
) -> dict[str, object]:
    """DB（読取り専用）から特徴量を作り直し、train / validation / reference を1つの pickle に保存する。

    戻り値は DataFrame を含まない要約（期間・行数・版）。実データでは作成に10分ほどかかる。
    """
    say = log or (lambda _message: None)
    meta = load_candidate_metadata(candidate_dir)
    final_date = to_date or latest_result_date(conn)
    say(f"モデル {meta['version']}（{meta['base_feature_set_version']}） / データ最終日 {final_date}")
    frame = build_dataset_frame(conn, final_date, log=log)
    frames = split_frames(frame, final_date)
    payload = build_payload(
        frames,
        feature_names=list(meta["base_feature_names"]),  # type: ignore[arg-type]
        model_version=str(meta["version"]),
        feature_version=str(meta["base_feature_set_version"]),
        feature_definition_sha256=str(meta["base_feature_definition_sha256"]),
        source_db=source_db or "data/processed/keiba.db",
    )
    out = write_snapshot(payload, path)
    say(f"保存しました: {out}（{out.stat().st_size / 1024 / 1024:.1f} MB）")
    return summarize(payload, out)


def load_snapshot(path: str | Path) -> dict[str, object]:
    """保存した dict を読み戻す。feature_names と必須の列がすべて揃っているかを確かめる。"""
    source = Path(path)
    if not source.is_file():
        raise KeibaAIError(f"スナップショットがありません: {source}")
    payload = pd.read_pickle(source)
    if not isinstance(payload, dict):
        raise KeibaAIError(f"スナップショットの形式が違います（dict ではありません）: {source}")
    missing_splits = [s for s in SPLITS if s not in payload]
    if missing_splits:
        raise KeibaAIError(f"スナップショットに {', '.join(missing_splits)} がありません: {source}")
    if "feature_names" not in payload:
        raise KeibaAIError(f"スナップショットに feature_names がありません: {source}")
    frames = {split: payload[split] for split in SPLITS}
    for split, frame in frames.items():
        if not isinstance(frame, pd.DataFrame):
            raise KeibaAIError(f"{split} が DataFrame ではありません: {source}")
    _check_columns(frames, list(payload["feature_names"]), f"読込みの検査（{source.name}）")
    return payload


def summarize(payload: dict[str, object], path: str | Path | None = None) -> dict[str, object]:
    """画面に出すための要約（DataFrame は含めない）。"""
    summary: dict[str, object] = {
        "model_version": payload.get("model_version"),
        "feature_version": payload.get("feature_version"),
        "feature_definition_sha256": payload.get("feature_definition_sha256"),
        "feature_count": len(list(payload.get("feature_names", []))),
        "created_at": payload.get("created_at"),
        "source_db": payload.get("source_db"),
        "periods": payload.get("periods"),
    }
    if path is not None:
        out = Path(path)
        summary["path"] = str(out)
        if out.is_file():
            summary["size_mb"] = round(out.stat().st_size / 1024 / 1024, 1)
    return summary


def format_summary(summary: dict[str, object]) -> str:
    """要約を日本語で表示する。"""
    lines = [f"スナップショット: {summary.get('path')}"]
    if "size_mb" in summary:
        lines.append(f"    ファイルサイズ: {summary['size_mb']} MB")
    lines.append(f"    モデル: {summary.get('model_version')} / 特徴量: {summary.get('feature_version')}"
                 f"（{summary.get('feature_count')}個）")
    lines.append(f"    特徴量定義 SHA-256: {summary.get('feature_definition_sha256')}")
    lines.append(f"    作成日時: {summary.get('created_at')} / 元データ: {summary.get('source_db')}")
    periods = summary.get("periods") or {}
    for split in SPLITS:
        info = periods.get(split) if isinstance(periods, dict) else None
        if not info:
            continue
        lines.append(f"    {split:<11}: {info['rows']:>7,}行 × {info['columns']}列"
                     f"  {info['from']}〜{info['to']}  レース{info['races']:,}件")
    return "\n".join(lines)


# ---- コマンド ----------------------------------------------------------------------------------------------


def cmd_save_dataset_snapshot(args) -> int:  # noqa: ANN001
    """save-dataset-snapshot: 今回の v6/v7 の学習・評価に使ったデータセットを pickle で保存する。"""
    out = Path(args.out) if args.out else DEFAULT_SNAPSHOT_DIR / f"v7_features_{datetime.now():%Y%m%d}.pkl"
    conn = connect_readonly(args.db)
    try:
        summary = save_snapshot(conn, path=out, candidate_dir=Path(args.candidate_dir), to_date=args.to_date,
                                source_db=str(Path(args.db)).replace("\\", "/"))
    finally:
        conn.close()
    print()
    print(format_summary(summary))
    if not args.skip_verify:
        started = datetime.now()
        payload = load_snapshot(out)
        seconds = (datetime.now() - started).total_seconds()
        print(f"    読込み確認: 成功（{seconds:.1f}秒 / train {len(payload['train']):,}行）")
    return 0


def add_dataset_snapshot_commands(sub) -> None:  # noqa: ANN001
    p = sub.add_parser("save-dataset-snapshot",
                       help="v6/v7 の学習・評価に使ったデータセット（train/validation/reference）を pickle で保存する")
    p.add_argument("--out", default=None,
                   help=f"保存先（既定: {DEFAULT_SNAPSHOT_DIR.as_posix()}/v7_features_YYYYMMDD.pkl）")
    p.add_argument("--candidate-dir", default=str(DEFAULT_CANDIDATE), help="特徴量名・版を読む候補ディレクトリ（既定: %(default)s）")
    p.add_argument("--to-date", default=None, help="データ最終日 YYYY-MM-DD（既定: 確定結果がある最終日）")
    p.add_argument("--skip-verify", action="store_true", help="保存後の読込み確認を行わない")
    p.set_defaults(func=cmd_save_dataset_snapshot)
