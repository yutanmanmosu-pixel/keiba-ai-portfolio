"""データセットのスナップショット保存・読み戻しのテスト（値はすべて架空。DBは使わない）。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from keiba_ai.dataset_snapshot import (
    KEY_COLUMNS,
    SPLITS,
    build_payload,
    load_snapshot,
    period_of,
    split_frames,
    summarize,
    write_snapshot,
)
from keiba_ai.errors import KeibaAIError

FEATURE_NAMES = ["age", "carried_weight", "surface"]


def _frame(dates: list[str], *, extra: bool = True) -> pd.DataFrame:
    n = len(dates)
    data = {
        "race_id": [f"R{i:04d}" for i in range(n)],
        "race_date": dates,
        "horse_number": [f"{i % 12 + 1:02d}" for i in range(n)],
        "age": [3 + i % 4 for i in range(n)],
        "carried_weight": [54.0 + i % 3 for i in range(n)],
        "surface": ["芝" if i % 2 else "ダート" for i in range(n)],
        "target": [1 if i % 5 == 0 else 0 for i in range(n)],
    }
    if extra:  # feature_names に無い列（回収率の精算などに使う列）が混ざっていてもよい
        data["final_win_odds"] = [2.5 + i for i in range(n)]
        data["win_payout_yen"] = [250 + 10 * i for i in range(n)]
    return pd.DataFrame(data)


def _frames() -> dict[str, pd.DataFrame]:
    return {
        "train": _frame(["2018-01-06", "2020-05-10", "2024-12-28"]),
        "validation": _frame(["2022-02-05", "2024-11-03"]),
        "reference": _frame(["2025-03-01", "2026-09-13"]),
    }


def _payload(frames: dict[str, pd.DataFrame] | None = None) -> dict[str, object]:
    return build_payload(
        frames or _frames(),
        feature_names=FEATURE_NAMES,
        model_version="timepoint-v7-live-test",
        feature_version="jv-features-v6",
        feature_definition_sha256="0" * 64,
        source_db="data/processed/keiba.db",
        created_at="2026-09-20T20:00:00+09:00",
    )


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    """保存 → 読み戻しで DataFrame・列・メタ情報が一致する。"""
    frames = _frames()
    path = write_snapshot(_payload(frames), tmp_path / "snapshot.pkl")
    assert path.is_file()

    loaded = load_snapshot(path)
    for split in SPLITS:
        pd.testing.assert_frame_equal(loaded[split], frames[split])
        assert list(loaded[split].columns) == list(frames[split].columns)
    assert loaded["feature_names"] == FEATURE_NAMES
    assert loaded["model_version"] == "timepoint-v7-live-test"
    assert loaded["feature_version"] == "jv-features-v6"
    assert loaded["feature_definition_sha256"] == "0" * 64
    assert loaded["created_at"] == "2026-09-20T20:00:00+09:00"
    assert loaded["source_db"] == "data/processed/keiba.db"
    assert "未来情報を含まない" in str(loaded["note"])


def test_periods_cover_each_frame(tmp_path: Path) -> None:
    """periods に各 DataFrame の最小・最大の race_date が入る。"""
    loaded = load_snapshot(write_snapshot(_payload(), tmp_path / "s.pkl"))
    periods = loaded["periods"]
    assert periods["train"] == {"from": "2018-01-06", "to": "2024-12-28", "rows": 3, "columns": 9, "races": 3}
    assert periods["validation"]["from"] == "2022-02-05"
    assert periods["reference"]["to"] == "2026-09-13"


def test_key_columns_present(tmp_path: Path) -> None:
    """target・race_id・horse_number・race_date がどの DataFrame にも含まれる。"""
    loaded = load_snapshot(write_snapshot(_payload(), tmp_path / "s.pkl"))
    for split in SPLITS:
        for column in KEY_COLUMNS:
            assert column in loaded[split].columns
        assert set(loaded[split]["target"].unique()) <= {0, 1}


def test_extra_columns_are_allowed(tmp_path: Path) -> None:
    """feature_names に無い列が混ざっていても読み戻しの検証は通る。"""
    loaded = load_snapshot(write_snapshot(_payload(), tmp_path / "s.pkl"))
    assert "final_win_odds" in loaded["train"].columns
    assert "final_win_odds" not in loaded["feature_names"]


def test_missing_feature_column_raises_on_load(tmp_path: Path) -> None:
    """feature_names の列が欠けていたら読み戻しで例外になる。"""
    payload = _payload()
    payload["validation"] = payload["validation"].drop(columns=["carried_weight"])  # type: ignore[union-attr]
    path = write_snapshot(payload, tmp_path / "broken.pkl")  # 検査を通さずに壊れた状態を作る
    with pytest.raises(KeibaAIError) as error:
        load_snapshot(path)
    assert "carried_weight" in error.value.message
    assert "validation" in error.value.message


def test_missing_key_column_raises_on_save() -> None:
    """target が無い DataFrame は保存前の検査で弾く。"""
    frames = _frames()
    frames["train"] = frames["train"].drop(columns=["target"])
    with pytest.raises(KeibaAIError) as error:
        _payload(frames)
    assert "target" in error.value.message


def test_missing_split_raises(tmp_path: Path) -> None:
    """reference が無いスナップショットは読み戻しで例外になる。"""
    payload = _payload()
    payload.pop("reference")
    path = write_snapshot(payload, tmp_path / "no_reference.pkl")
    with pytest.raises(KeibaAIError) as error:
        load_snapshot(path)
    assert "reference" in error.value.message


def test_split_frames_by_race_date() -> None:
    """race_date で train / validation / reference に切り出す（validation は train と重なる）。"""
    frame = _frame(["2017-12-31", "2018-01-06", "2022-02-05", "2024-12-28", "2025-03-01", "2026-09-13"])
    parts = split_frames(frame, "2026-09-13")
    assert parts["train"]["race_date"].tolist() == ["2018-01-06", "2022-02-05", "2024-12-28"]
    assert parts["validation"]["race_date"].tolist() == ["2022-02-05", "2024-12-28"]
    assert parts["reference"]["race_date"].tolist() == ["2025-03-01", "2026-09-13"]
    assert "2017-12-31" not in parts["train"]["race_date"].tolist()


def test_period_of_empty_frame() -> None:
    """空の DataFrame でも期間の取得で落ちない。"""
    assert period_of(_frame([]).iloc[:0]) == {"from": None, "to": None, "rows": 0, "columns": 9, "races": 0}


def test_summarize_has_no_dataframes(tmp_path: Path) -> None:
    """要約には DataFrame を入れない（画面表示用）。"""
    path = write_snapshot(_payload(), tmp_path / "s.pkl")
    summary = summarize(load_snapshot(path), path)
    assert summary["feature_count"] == len(FEATURE_NAMES)
    assert summary["size_mb"] >= 0
    assert not any(isinstance(value, pd.DataFrame) for value in summary.values())
