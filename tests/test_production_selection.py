"""本番モデル設定（config/production_model.json）による選択。モデルが複数あっても設定が指すモデルだけを既定で使う。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest
from production_fakes import synthetic_source

from keiba_ai import cli
from keiba_ai.errors import KeibaAIError
from keiba_ai.production_features import build_production_features, prepare_model_dataset
from keiba_ai.production_model import SelectionPolicy, train_production
from keiba_ai.production_selection import (
    DEFAULT_CONFIG_PATH,
    ProductionModelConfig,
    load_production_config,
    production_model_version,
    promote_model,
    resolve_production_model,
    select_model_dir,
    write_production_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str, str]:
    """一時プロジェクトに、同じ保存先へ2つのモデル（古い版・新しい版）を学習する。"""
    root = tmp_path_factory.mktemp("project")
    models_dir = root / "models" / "production"
    source = synthetic_source(years=range(2017, 2025), dates_per_year=6)
    frame = prepare_model_dataset(source, build_production_features(source), "2018-01-01", "2024-12-31").frame
    policy = SelectionPolicy(min_bets=10**9)
    old = train_production(frame, models_dir=models_dir, policy=policy, now=datetime(2026, 9, 1, 10, 0, 0),
                           data_info={"feature_cache_key": "test"})
    new = train_production(frame, models_dir=models_dir, policy=policy, now=datetime(2026, 9, 2, 10, 0, 0),
                           data_info={"feature_cache_key": "test"})
    return root, models_dir, old.version, new.version


def _config(root: Path, name: str) -> Path:
    return root / name / "config" / "production_model.json"


def test_config_points_to_older_model_even_if_newer_exists(project: tuple[Path, Path, str, str], tmp_path: Path) -> None:
    root, models_dir, old, new = project
    config = root / "config" / "production_model.json"
    written, previous = promote_model(model_dir=models_dir / old, config_path=config, note="テスト")
    assert previous is None
    raw = json.loads(config.read_text(encoding="utf-8"))
    assert raw["model_dir"] == f"models/production/{old}" and not Path(raw["model_dir"]).is_absolute()
    assert raw["model_family"] == "win-logreg" and raw["feature_set_version"] == "jv-features-v1"
    assert set(raw) == {"schema_version", "model_version", "model_family", "feature_set_version", "model_dir",
                        "model_sha256", "selected_at", "note"}
    assert sorted(p.name for p in models_dir.iterdir()) == [old, new]  # 保存先には2件ある

    assert select_model_dir(model_version=None, models_dir=models_dir, config_path=config).name == old  # 新しい版を選ばない
    assert select_model_dir(model_version=new, models_dir=models_dir, config_path=config).name == new  # 明示したときだけ
    assert production_model_version(model_version=None, config_path=config) == old
    assert production_model_version(model_version=new, config_path=config) == new


def test_cli_uses_configured_model_and_explicit_version_only_when_given(
    project: tuple[Path, Path, str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    root, models_dir, old, new = project
    config = root / "config" / "production_model.json"
    promote_model(model_dir=models_dir / old, config_path=config)
    common = ["--models-dir", str(models_dir), "--production-config", str(config), "--top", "1"]
    assert cli.main(["--db", str(root / "k.db"), "model-info", *common]) == 0
    out = capsys.readouterr().out
    assert f"モデル: {old}（本番モデル設定のモデル" in out and "保存済み 2件" in out
    assert cli.main(["--db", str(root / "k.db"), "model-info", *common, "--model-version", new]) == 0
    assert f"モデル: {new}（明示したモデル（本番モデルは {old}）" in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["missing_config", "missing_model", "sha_mismatch", "version_mismatch", "absolute_path", "parent_path"])
def test_invalid_configuration_stops_without_switching(project: tuple[Path, Path, str, str], problem: str) -> None:
    root, models_dir, old, new = project
    config = _config(root, f"case_{problem}")
    config.parent.mkdir(parents=True, exist_ok=True)
    # ルートを一時プロジェクトに合わせるため、設定ファイルを root/case_x/config に置き、model_dir は case_x からの相対にする
    case_root = config.parent.parent
    (case_root / "models").mkdir(exist_ok=True)
    target = case_root / "models" / old
    if not target.exists():
        _copy_model(models_dir / old, target)
    promote_model(model_dir=target, config_path=config)
    raw = json.loads(config.read_text(encoding="utf-8"))
    if problem == "missing_config":
        config.unlink()
        match = "設定ファイルがありません"
    elif problem == "missing_model":
        raw["model_dir"] = "models/win-logreg-20990101-000000"
        raw["model_version"] = "win-logreg-20990101-000000"
        config.write_text(json.dumps(raw), encoding="utf-8")
        match = "がありません"
    elif problem == "sha_mismatch":
        raw["model_sha256"] = "0" * 64
        config.write_text(json.dumps(raw), encoding="utf-8")
        match = "SHA-256 が設定と一致しません"
    elif problem == "version_mismatch":
        raw["feature_set_version"] = "jv-features-v2"
        config.write_text(json.dumps(raw), encoding="utf-8")
        match = "feature_set_version"
    elif problem == "absolute_path":
        raw["model_dir"] = str(target.resolve())
        config.write_text(json.dumps(raw), encoding="utf-8")
        match = "相対パス"
    else:
        raw["model_dir"] = f"../models/{old}"
        config.write_text(json.dumps(raw), encoding="utf-8")
        match = "相対パス"
    with pytest.raises(KeibaAIError, match=match):
        resolve_production_model(config)
    with pytest.raises(KeibaAIError):
        select_model_dir(model_version=None, models_dir=models_dir, config_path=config)  # 保存先に別のモデルがあっても選ばない


def _copy_model(source: Path, target: Path) -> None:
    target.mkdir(parents=True)
    for item in source.iterdir():
        (target / item.name).write_bytes(item.read_bytes())


def test_set_production_model_requires_confirm_and_replaces_safely(
    project: tuple[Path, Path, str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, models_dir, old, new = project
    config = root / "config" / "production_model.json"
    promote_model(model_dir=models_dir / old, config_path=config)
    before = config.read_bytes()
    base = ["--db", str(root / "k.db"), "set-production-model", "--models-dir", str(models_dir),
            "--production-config", str(config), "--model-version", new]
    assert cli.main(base) == 1  # --confirm が無ければ書き換えない
    assert config.read_bytes() == before and "変更していません" in capsys.readouterr().out

    # 置き換えに失敗しても、元の設定は壊れず、一時ファイルも残らない
    def broken_replace(src: str, dst: str) -> None:
        raise OSError("テスト用の失敗")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError):
        cli.main([*base, "--confirm"])
    monkeypatch.undo()
    assert config.read_bytes() == before
    assert [p.name for p in config.parent.iterdir()] == ["production_model.json"]

    assert cli.main([*base, "--confirm", "--note", "テストで切替"]) == 0
    assert f"以前: {old}" in capsys.readouterr().out
    assert load_production_config(config).model_version == new
    assert resolve_production_model(config)[0].name == new


def test_training_never_changes_the_production_config(project: tuple[Path, Path, str, str]) -> None:
    root, models_dir, old, new = project
    config = root / "config" / "production_model.json"
    promote_model(model_dir=models_dir / old, config_path=config)
    before = config.read_bytes()
    source = synthetic_source(years=range(2017, 2025), dates_per_year=6)
    frame = prepare_model_dataset(source, build_production_features(source), "2018-01-01", "2024-12-31").frame
    train_production(frame, models_dir=models_dir, policy=SelectionPolicy(min_bets=10**9), now=datetime(2026, 9, 3, 10, 0, 0))
    assert config.read_bytes() == before
    assert resolve_production_model(config)[0].name == old


def test_write_rejects_absolute_model_dir(tmp_path: Path) -> None:
    config = tmp_path / "config" / "production_model.json"
    with pytest.raises(KeibaAIError, match="相対パス"):
        write_production_config(config, ProductionModelConfig(1, "v", "win-logreg", "jv-features-v1", "C:/abs/model", "0" * 64, "t"))
    assert not config.exists()


def test_repository_config_is_relative_and_has_no_secrets() -> None:
    """Git で管理する本番モデル設定は、相対パスで、秘密情報や個人の絶対パスを含まない。"""
    path = PROJECT_ROOT / DEFAULT_CONFIG_PATH
    config = load_production_config(path)
    text = path.read_text(encoding="utf-8")
    assert config.model_dir.startswith("models/") and ":" not in config.model_dir and "\\\\" not in text
    assert config.feature_set_version == "jv-features-v1" and config.model_family == "win-logreg"
    assert len(config.model_sha256) == 64
    for word in ("Users", "password", "key", "token", "@"):
        assert word not in text


@pytest.mark.parametrize("command", ["predict-win", "model-info", "run-final-test", "final-test-report", "expected-value"])
def test_model_version_help_names_production_config_not_latest(command: str) -> None:
    """--model-version を省略したときは本番モデル設定を使う。ヘルプに「最新」を既定と書かない。"""
    import argparse

    from keiba_ai.cli import build_parser

    parser = build_parser()
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    action = next(a for a in subparsers.choices[command]._actions if "--model-version" in a.option_strings)
    assert "本番モデル設定" in (action.help or "")
    assert "既定: 最新" not in (action.help or "")
