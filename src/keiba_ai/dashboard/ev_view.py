"""単勝予測画面の期待値の並び順と表示（Primary EV の設定に従う。保存済みの値は変えない）。

- どの期待値を主に使うかは config/primary_ev.json（keiba_ai.primary_ev）で決まる。画面は読むだけ。
- 並び順は主EVの順位。主EVの順位が保存されていない古い予測は、従来どおり
  expected_value_rank → probability_rank の順に落とす（並べ替えだけで、保存値は書き換えない）。
- 主でない2つの期待値は参考表示。値が無いところは「--」にする（0倍・0位のようには出さない）。

設定（環境変数。無ければ既定）:
- KEIBA_DASHBOARD_PRIMARY_EV: Primary EV の設定ファイル（既定: <プロジェクト>/config/primary_ev.json）
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from keiba_ai.primary_ev import LABELS, VALUE_COLUMNS, PrimaryEv, load_primary_ev

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MISSING = "--"
LEGACY_LABEL = "期待値（保存値）"  # EV の種類が保存されていない古い予測
FALLBACK_RANKS: tuple[str, ...] = ("expected_value_rank", "probability_rank")
DEFINITIONS: dict[str, str] = {
    "EV_current": "EV は「AI勝率 × その時点の実オッズ」です。",
    "EV_projected": "EV は「AI勝率 × 予測最終オッズ」です。",
    "EV_conservative": "EV は「AI勝率 × 保守的な予測最終オッズ」です。",
}


def config_path() -> Path:
    return Path(os.environ.get("KEIBA_DASHBOARD_PRIMARY_EV") or PROJECT_ROOT / "config" / "primary_ev.json")


def current() -> PrimaryEv:
    """いまの Primary EV（設定が無い・壊れているときは既定の EV_projected）。"""
    return load_primary_ev(config_path())


def label(kind: str) -> str:
    return LABELS[kind]


def definition(primary: PrimaryEv) -> str:
    """主EVの決め方を1行で（画面に出す説明）。"""
    return f"主EV: {primary.label}＝{primary.primary}。{DEFINITIONS[primary.primary]}"


def _clean(value: object) -> object:
    if value is None or (isinstance(value, float) and value != value):
        return None
    return value


def get(row: object, column: str) -> object:
    """1行（pandas の Series でも itertuples の行でも）から値を取る。無ければ None。"""
    value = row.get(column) if isinstance(row, pd.Series) else getattr(row, column, None)
    return _clean(value)


def value_of(row: object, kind: str) -> float | None:
    value = get(row, VALUE_COLUMNS[kind])
    return None if value is None else float(value)  # type: ignore[arg-type]


def legacy_value(row: object) -> float | None:
    """EV の種類が保存されていない古い予測の期待値（AI勝率 × その時点のオッズ）。"""
    value = get(row, "expected_value")
    return None if value is None else float(value)  # type: ignore[arg-type]


def rank_of(row: object, primary: PrimaryEv) -> int | None:
    """主EVの順位（無ければ従来の期待値順位）。どちらも無ければ None。"""
    for column in (primary.rank_column, *FALLBACK_RANKS[:1]):
        value = get(row, column)
        if value is not None:
            return int(value)  # type: ignore[arg-type]
    return None


def order_rows(rows: pd.DataFrame, primary: PrimaryEv) -> pd.DataFrame:
    """主EVの順位で並べ替える（順位が無い行は後ろに回し、従来の期待値順位→勝率順位で並べる）。"""
    if rows.empty:
        return rows
    frame = rows.copy()
    keys: list[str] = []
    for column in (primary.rank_column, *FALLBACK_RANKS):
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        frame[f"_missing_{column}"], frame[f"_order_{column}"] = values.isna(), values
        keys += [f"_missing_{column}", f"_order_{column}"]
    if not keys:
        return rows
    ordered = frame.sort_values(keys, kind="stable")
    return ordered.drop(columns=[c for c in ordered.columns if c.startswith(("_missing_", "_order_"))]).reset_index(drop=True)
