"""WIN5 朝のゲート: 対象5レース確定（fetch-win5）＋ AI予測保存（predict-win5相当）。日次のタスクスケジューラから毎朝繰り返し呼ばれる想定。

冪等: 既にその日ぶんが完了していれば何もしない。WIN5開催日でなければ「開催日ではない」で完了扱いにする
（毎日空振りが続くのは正常な動作）。JV-Linkへのアクセスは jvlink_exclusive 経由（研究系のtimeout）で、
取れなければ例外を出さず次回に回す。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _win5_gate_common import log, now_jst, run_once_per_day, today_str  # noqa: E402

NAME = "win5_morning_gate"


def _run(race_date: str) -> str | None:
    from keiba_ai import db, win5_auto_ev
    from keiba_ai.jv_commands import open_session
    from keiba_ai.jvlink_lock import RESEARCH_TIMEOUT_SECONDS

    with db.connect(str(db.DEFAULT_DB_PATH)) as conn:
        with open_session(lock_timeout_seconds=RESEARCH_TIMEOUT_SECONDS, lock_label=NAME) as session:
            win5_day = win5_auto_ev.fetch_win5_card(session, conn, race_date)
        if not win5_day:
            return f"{race_date} はWIN5開催日ではありません（fetch-win5 が該当データ無し）。"
        result = win5_auto_ev.morning_predict_if_needed(conn, race_date)
        if result is None:
            # fetch-win5 直後で win5_day=True なのに対象5レースが見えないのは異常（部分取り込み等）。
            # 例外にして .failed へ残し、次回リトライさせる。
            raise RuntimeError(f"{race_date}: WIN5開催日と判定したが対象5レースがDBに見つかりません（再試行します）")
        kind = "新規保存" if result["created"] else "既存を再確認"
        return f"{race_date}: 朝のAI予測を{kind}しました（win5_prediction_id={result['prediction_id']}, predicted_at={result['predicted_at']}）。"


def main() -> int:
    race_date = today_str()
    log(NAME, f"開始 {race_date} {now_jst().isoformat(timespec='seconds')}")
    return run_once_per_day(NAME, race_date, lambda: _run(race_date))


if __name__ == "__main__":
    raise SystemExit(main())
