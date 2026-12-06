"""WIN5 11時前後のゲート: 対象5レースの現在単勝オッズを能動取得し、揃った最初の時点で期待値重視プランを
自動生成・DB保存する。日次のタスクスケジューラから 11:00 前後に数分間隔で繰り返し呼ばれる想定
（例: 11:00開始・5分おき・1時間）。

冪等・上書きなし: 一度保存したスナップショット（win5_ev_auto_snapshots）は変更しない。まだ5レース
揃っていなければ .done を書かずに戻り、次回の呼び出しに委ねる。朝の予測（win5_predictions）が
まだ無ければ、朝のゲートがまだ終わっていないだけの可能性があるので、これも次回に委ねる
（WIN5開催日でない日は朝のゲートが「開催日ではない」で完了しているので、その場合はここも完了扱いで空振りする）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _win5_gate_common import log, now_jst, run_once_per_day, today_str  # noqa: E402

NAME = "win5_1100_gate"


def _run(race_date: str) -> str | None:
    from keiba_ai import db, win5_auto_ev

    with db.connect(str(db.DEFAULT_DB_PATH)) as conn:
        if not win5_auto_ev.is_win5_day(conn, race_date):
            return f"{race_date} はWIN5開催日ではありません。"
        existing = win5_auto_ev.existing_snapshot(conn, race_date)
        if existing is not None:
            return f"{race_date}: 既にスナップショット保存済みです（id={existing['win5_ev_snapshot_id']}）。"
        prediction, _legs = win5_auto_ev.load_saved_legs(conn, race_date)
        if prediction is None:
            log(NAME, f"{race_date}: 朝のAI予測がまだありません（朝のゲート未完了の可能性）。次回に回します。")
            return None
        attempt = win5_auto_ev.try_fetch_current_odds(conn, race_date)
        if attempt.get("busy"):
            log(NAME, f"{race_date}: JV-Linkが他プロセス使用中のため今回は取得できませんでした。次回に回します。")
            return None
        if not attempt.get("ready"):
            log(NAME, f"{race_date}: まだ5レース分の現在オッズが揃っていません（{attempt.get('statuses')}）。次回に回します。")
            return None
        result = win5_auto_ev.build_and_save_ev_snapshot(conn, race_date)
        if not result.get("created"):
            return f"{race_date}: {result.get('reason')}（保存済みid={result.get('win5_ev_snapshot_id')}）。"
        return (f"{race_date}: 期待値重視スナップショットを保存しました（id={result['win5_ev_snapshot_id']}）。"
               f" AI予測時刻={result['ai_predicted_at']} オッズ取得時刻={result['odds_acquired_at']}"
               f" 確定時刻={result['decision_confirmed_at']}")


def main() -> int:
    race_date = today_str()
    log(NAME, f"開始 {race_date} {now_jst().isoformat(timespec='seconds')}")
    return run_once_per_day(NAME, race_date, lambda: _run(race_date))


if __name__ == "__main__":
    raise SystemExit(main())
