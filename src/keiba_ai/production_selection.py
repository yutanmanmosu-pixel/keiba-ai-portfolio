"""現在の本番モデルの選択（Git で管理する設定ファイル config/production_model.json）。

- 既定で使うモデルは、この設定ファイルが指すモデルだけ。保存先に複数のモデルがあっても「最新」などで選ばない。
- --model-version を指定したときだけ、明示されたモデルを使う。
- 設定ファイルが無い・内容が不正・対象モデルが無い・model.joblib の SHA-256 が一致しない場合は、
  別のモデルへ切り替えずに止める。
- 学習・評価（train-production や将来の v2）は設定ファイルを書き換えない。本番モデルの変更は
  set-production-model --confirm という専用の操作だけで行い、一時ファイルから置き換えて書き込む。
- 設定ファイルには秘密情報や絶対パスを書かない（保存先はプロジェクトのルートからの相対パス）。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from keiba_ai.errors import KeibaAIError

DEFAULT_CONFIG_PATH = Path("config") / "production_model.json"
SCHEMA_VERSION = 1
REQUIRED_KEYS = ("schema_version", "model_version", "model_family", "feature_set_version", "model_dir", "model_sha256",
                 "selected_at")


@dataclass(frozen=True)
class ProductionModelConfig:
    schema_version: int
    model_version: str
    model_family: str
    feature_set_version: str
    model_dir: str  # プロジェクトのルート（設定ファイルの2つ上）からの相対パス。区切りは "/"
    model_sha256: str
    selected_at: str
    note: str = ""


def project_root(config_path: Path) -> Path:
    """設定ファイル config/production_model.json から見たプロジェクトのルート。"""
    return config_path.resolve().parent.parent


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_relative(model_dir: str) -> None:
    posix = PurePosixPath(model_dir)
    if not model_dir or posix.is_absolute() or ":" in model_dir or "\\" in model_dir or ".." in posix.parts:
        raise KeibaAIError(
            f"本番モデル設定の model_dir「{model_dir}」は、プロジェクト内の相対パス（/ 区切り、.. なし）にしてください。"
        )


def load_production_config(config_path: Path = DEFAULT_CONFIG_PATH) -> ProductionModelConfig:
    if not config_path.is_file():
        raise KeibaAIError(
            f"本番モデル設定ファイルがありません: {config_path}",
            "python -m keiba_ai set-production-model --model-version <版> --confirm で本番モデルを登録してください。"
            "別のモデルへ自動では切り替えません。",
        )
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KeibaAIError(f"本番モデル設定ファイルを読めません: {config_path}（{exc}）") from exc
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise KeibaAIError(f"本番モデル設定ファイルに必要な項目がありません: {', '.join(missing)}（{config_path}）")
    if raw["schema_version"] != SCHEMA_VERSION:
        raise KeibaAIError(f"本番モデル設定ファイルの形式（schema_version={raw['schema_version']}）に対応していません。")
    _check_relative(str(raw["model_dir"]))
    return ProductionModelConfig(**{k: raw[k] for k in (*REQUIRED_KEYS, "note") if k in raw})


def _model_identity(model_dir: Path) -> dict[str, str]:
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.is_file() or not (model_dir / "model.joblib").is_file():
        raise KeibaAIError(f"モデルのファイル（metadata.json・model.joblib）がありません: {model_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    version = str(metadata["version"])
    return {
        "model_version": version,
        # 旧形式の metadata には model_family が無いため、版名（<方式>-<日時>）から取る
        "model_family": str(metadata.get("model_family") or version.rsplit("-", 2)[0]),
        "feature_set_version": str(metadata["feature_set_version"]),
        "model_sha256": str(metadata["model_sha256"]),
    }


def resolve_production_model(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, ProductionModelConfig]:
    """設定ファイルが指す本番モデルのディレクトリ。存在・版・方式・特徴量版・SHA-256 がすべて一致したときだけ返す。"""
    config = load_production_config(config_path)
    model_dir = project_root(config_path) / PurePosixPath(config.model_dir)
    stop_hint = "別のモデルへ自動では切り替えません。set-production-model で登録し直すか、--model-version で明示してください。"
    if not model_dir.is_dir():
        raise KeibaAIError(f"本番モデル設定が指すモデル {config.model_version} がありません: {config.model_dir}", stop_hint)
    identity = _model_identity(model_dir)
    for key in ("model_version", "model_family", "feature_set_version"):
        if identity[key] != getattr(config, key):
            raise KeibaAIError(
                f"本番モデル設定の {key}（{getattr(config, key)}）が、モデルの内容（{identity[key]}）と一致しません。", stop_hint
            )
    actual = _sha256_file(model_dir / "model.joblib")
    if actual != config.model_sha256:
        raise KeibaAIError(
            f"本番モデル {config.model_version} の model.joblib の SHA-256 が設定と一致しません（設定 {config.model_sha256[:12]}… / 実際 {actual[:12]}…）。",
            stop_hint,
        )
    return model_dir, config


def select_model_dir(*, model_version: str | None, models_dir: Path, config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """コマンドが使うモデル。--model-version の指定があればそのモデル、無ければ本番モデル設定が指すモデル。"""
    if model_version:
        from keiba_ai.production_model import resolve_model_dir  # 明示された版を保存先から探す

        return resolve_model_dir(models_dir, model_version)
    return resolve_production_model(config_path)[0]


def production_model_version(*, model_version: str | None, config_path: Path = DEFAULT_CONFIG_PATH) -> str:
    """予測を選ぶためのモデル版（明示があればそれ、無ければ本番モデル設定の版。設定の検証も行う）。"""
    if model_version:
        return model_version
    return resolve_production_model(config_path)[1].model_version


def write_production_config(config_path: Path, config: ProductionModelConfig) -> None:
    """一時ファイルに書いてから置き換える（書き込み途中の壊れた設定を残さない）。"""
    _check_relative(config.model_dir)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=".production_model.", suffix=".tmp", dir=config_path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, config_path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def promote_model(
    *, model_dir: Path, config_path: Path = DEFAULT_CONFIG_PATH, note: str = "", now: datetime | None = None
) -> tuple[ProductionModelConfig, ProductionModelConfig | None]:
    """明示的な操作として、model_dir のモデルを本番モデルに登録する。戻り値は (新しい設定, 以前の設定)。"""
    root = project_root(config_path)
    try:
        relative = model_dir.resolve().relative_to(root)
    except ValueError as exc:
        raise KeibaAIError(f"モデルはプロジェクト内に置いてください: {model_dir}") from exc
    identity = _model_identity(model_dir)
    actual = _sha256_file(model_dir / "model.joblib")
    if actual != identity["model_sha256"]:
        raise KeibaAIError(f"model.joblib の SHA-256 が metadata.json と一致しません: {model_dir}")
    previous = load_production_config(config_path) if config_path.is_file() else None
    config = ProductionModelConfig(
        schema_version=SCHEMA_VERSION,
        model_version=identity["model_version"],
        model_family=identity["model_family"],
        feature_set_version=identity["feature_set_version"],
        model_dir=relative.as_posix(),
        model_sha256=actual,
        selected_at=(now or datetime.now()).astimezone().isoformat(timespec="seconds"),
        note=note,
    )
    write_production_config(config_path, config)
    return config, previous
