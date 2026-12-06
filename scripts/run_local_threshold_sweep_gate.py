"""17:00 JST以降に、馬連V3 local threshold sweep研究（umaren_v3_local_threshold_surface）を一度だけ自動実行する
ゲート・スクリプト。Windows Task Scheduler から `/sc once /st 17:00 /ri 5 /du 0300`（5分おき・最大3時間再試行）で
繰り返し起動される想定。安全条件を満たすまでは何もせず終了する（exit 0）。二重実行はロックファイルで防ぐ。

**本番系（単勝v8・v9 shadow・run-timepoints・Cloudflare・dashboard・馬連forward・WIN5・production prediction）
には一切触れない。** 安全条件を確認するために DB を読むだけ（書き込みは自分のロック/完了マーカーだけ）。
"""
from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

from keiba_ai import db

JST = ZoneInfo("Asia/Tokyo")
TARGET_DATE = "2026-09-26"
SAFE_START_TIME = dtime(17, 0)
LOCK_PATH = Path("logs") / "umaren_v3_local_threshold_sweep.lock"
DONE_PATH = Path("logs") / "umaren_v3_local_threshold_sweep.done"
FAILED_PATH = Path("logs") / "umaren_v3_local_threshold_sweep.failed"
GATE_LOG = Path("logs") / "umaren_v3_local_threshold_sweep_gate.log"
MIN_AVAILABLE_MB = 1500.0


def _log(message: str) -> None:
    line = f"[{datetime.now(JST):%Y-%m-%d %H:%M:%S%z}] {message}"
    print(line, flush=True)
    GATE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with GATE_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def is_past_safe_time(now: datetime | None = None) -> bool:
    now = now or datetime.now(JST)
    return now.time() >= SAFE_START_TIME


def win_v8_idle_for_today(db_path: str | Path | None = None, race_date: str = TARGET_DATE) -> bool:
    """本番win v8（run-timepoints）が今日ぶん『これ以上やることが無い』状態か。timepoint_runsの全行が
    completed/missedのどちらかであれば、今後追加で処理すべき枠は残っていない（pending/in_progress状態の行が
    無い）とみなす。1件も無ければ（fetch-weekすら未実行）安全側に倒してFalseにする（何かがおかしい可能性）。

    読み取り専用（`file:...?mode=ro`）で開く。`keiba_ai.db.connect` は本番スキーマの作成・移行まで行うため、
    診断だけのこのスクリプトでは使わない（誤って本番DBのスキーマを書き換えるリスクを避ける）。
    db_path は呼び出し時に db.DEFAULT_DB_PATH を読む（デフォルト引数に束縛すると、テストでの monkeypatch が
    効かなくなるため）。"""
    db_path = db_path if db_path is not None else db.DEFAULT_DB_PATH
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT r.status, COUNT(*) FROM timepoint_runs r JOIN jv_races j ON j.race_id = r.race_id "
            "WHERE j.race_date = ? GROUP BY r.status", (race_date,)).fetchall()
    finally:
        conn.close()
    if not rows:
        return False
    statuses = {status for status, _ in rows}
    return statuses <= {"completed", "missed"}


def available_memory_mb() -> float:
    """空き物理メモリ(MB)。取得できなければ、安全側に倒して0（＝メモリ不足として扱い、実行しない）を返す。"""
    from keiba_ai.umaren_forward import system_memory_mb

    status = system_memory_mb()
    return status[0] if status is not None else 0.0


def check_safe(now: datetime | None = None) -> tuple[bool, str]:
    if not is_past_safe_time(now):
        return False, "17:00 JSTより前"
    if LOCK_PATH.exists():
        return False, "ロック済み（既に開始済みか完了済み）"
    if not win_v8_idle_for_today():
        return False, "win v8本番（run-timepoints）が今日ぶんまだ処理中（pending枠が残っている）"
    mem = available_memory_mb()
    if mem < MIN_AVAILABLE_MB:
        return False, f"空きメモリ不足（{mem:.0f}MB < {MIN_AVAILABLE_MB:.0f}MB）"
    return True, "安全条件を満たした"


def main() -> int:
    ok, reason = check_safe()
    _log(f"安全条件チェック: {ok}（{reason}）")
    if not ok:
        return 0
    try:
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOCK_PATH.open("x", encoding="utf-8") as f:   # 'x' = 既に存在すれば例外（二重起動防止。原子的）
            f.write(f"locked_at={datetime.now(JST).isoformat()}\n")
    except FileExistsError:
        _log("ロック取得に失敗（他のトリガーが先に取得した）。何もせず終了。")
        return 0

    _log("馬連V3 local threshold sweep を開始します。")
    try:
        from keiba_ai.umaren_v3_local_threshold_surface import run_all

        result = run_all()
        DONE_PATH.write_text(f"completed_at={datetime.now(JST).isoformat()}\nelapsed_min={result.get('elapsed_min')}\n",
                             encoding="utf-8")
        _log(f"完了（{result.get('elapsed_min')}分）。docs/umaren_v3_local_threshold_surface.md をこの後で作成してください。")
        return 0
    except Exception as exc:  # noqa: BLE001  失敗を記録して終了する（本番には一切影響しない）
        FAILED_PATH.write_text(f"failed_at={datetime.now(JST).isoformat()}\nerror={type(exc).__name__}: {exc}\n",
                               encoding="utf-8")
        _log(f"失敗しました: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
