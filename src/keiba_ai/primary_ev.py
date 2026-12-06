"""実運用で「主」に使う期待値の種類（Primary EV）の設定。

画面の既定の並び順と、前向き検証の集計の主指標をここで決める。**予測の保存値は変えない**（EV は3種類とも保存し続ける）。

- EV_current … AI勝率 × その時点の実オッズ（10分前の予測なら10分前オッズ）
- EV_projected … AI勝率 × 予測最終オッズ
- EV_conservative … AI勝率 × 保守的な予測最終オッズ（参考）

既定は EV_projected。変更は 2022〜2024年の検証だけで決めること（2025・2026年は確認用で、決定に使わない）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path("config") / "primary_ev.json"
DEFAULT_PRIMARY = "EV_projected"
KINDS: tuple[str, ...] = ("EV_current", "EV_projected", "EV_conservative")
RANK_COLUMNS: dict[str, str] = {"EV_current": "ev_current_rank", "EV_projected": "ev_projected_rank",
                                "EV_conservative": "ev_conservative_rank"}
VALUE_COLUMNS: dict[str, str] = {"EV_current": "ev_current", "EV_projected": "ev_projected", "EV_conservative": "ev_conservative"}
LABELS: dict[str, str] = {"EV_current": "EV（その時点の実オッズ基準）", "EV_projected": "EV（予測最終オッズ基準）",
                          "EV_conservative": "EV（保守的な予測最終オッズ基準）"}
SHORT_LABELS: dict[str, str] = {"EV_current": "現在オッズ基準", "EV_projected": "予測最終オッズ基準", "EV_conservative": "保守的予測基準"}


@dataclass(frozen=True)
class PrimaryEv:
    primary: str
    decided_at: str | None = None
    decided_on: str | None = None
    evaluation: str | None = None
    note: str | None = None

    @property
    def rank_column(self) -> str:
        return RANK_COLUMNS[self.primary]

    @property
    def value_column(self) -> str:
        return VALUE_COLUMNS[self.primary]

    @property
    def label(self) -> str:
        return LABELS[self.primary]

    @property
    def secondary(self) -> tuple[str, ...]:
        return tuple(kind for kind in KINDS if kind != self.primary)


def load_primary_ev(path: Path | str = DEFAULT_PATH) -> PrimaryEv:
    """設定が無い・壊れている場合は既定（EV_projected）を返す。"""
    file = Path(path)
    if not file.is_file():
        return PrimaryEv(DEFAULT_PRIMARY, note="設定ファイルが無いため既定（予測最終オッズ基準）")
    try:
        payload = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return PrimaryEv(DEFAULT_PRIMARY, note="設定ファイルを読めないため既定（予測最終オッズ基準）")
    primary = str(payload.get("primary", DEFAULT_PRIMARY))
    if primary not in KINDS:
        return PrimaryEv(DEFAULT_PRIMARY, note=f"設定の値が不正（{primary}）のため既定")
    return PrimaryEv(primary, decided_at=payload.get("decided_at"), decided_on=payload.get("decided_on"),
                     evaluation=payload.get("evaluation"), note=payload.get("note"))


def save_primary_ev(primary: str, *, decided_on: str, evaluation: str | None = None, note: str | None = None,
                    path: Path | str = DEFAULT_PATH, now: str | None = None) -> Path:
    """Primary EV を保存する（決定の根拠も一緒に残す）。"""
    from datetime import datetime

    if primary not in KINDS:
        raise ValueError(f"Primary EV に使えない値です: {primary}")
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"primary": primary, "decided_at": now or datetime.now().astimezone().isoformat(timespec="seconds"),
               "decided_on": decided_on, "evaluation": evaluation, "note": note}
    file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return file
