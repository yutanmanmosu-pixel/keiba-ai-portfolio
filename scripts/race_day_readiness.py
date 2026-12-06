"""明日の実戦（G1開催日）に向けた readiness チェックと、実戦versionの freeze manifest 作成。

`python scripts/race_day_readiness.py [--date YYYY-MM-DD] [--manifest]`

**読み取りと検査だけ。** 予測もJV-Link取得もせず、production DBへ書き込まない（manifestだけ書く）。
要件23の14項目を確認し、最後に「明日実戦可能か YES / NO」と残っている blocker を出す。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

JST = ZoneInfo("Asia/Tokyo")
MANIFEST_PATH = REPO_ROOT / "config" / "race_day_manifest.json"
EXPECTED_TASKS = ("keiba-win5-morning-gate", "keiba-run-timepoints-gate", "keiba-win5-1100-gate")
# 実戦versionを識別するために指紋を取るファイル（本番予測とダッシュボードの中核）
FINGERPRINT_FILES = (
    "src/keiba_ai/timepoint_commands.py", "src/keiba_ai/jvlink_lock.py", "src/keiba_ai/jvlink_client.py",
    "src/keiba_ai/win5_auto_ev.py", "src/keiba_ai/umaren_forward.py", "src/keiba_ai/umaren_forward_b.py",
    "src/keiba_ai/dashboard/app.py", "src/keiba_ai/dashboard/mobile_ui.py", "src/keiba_ai/dashboard/umaren_view.py",
    "src/keiba_ai/dashboard/win5_view.py", "src/keiba_ai/dashboard/views.py",
    "scripts/run_timepoints_gate.py", "scripts/run_win5_morning_gate.py", "scripts/run_win5_1100_gate.py",
)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, ok, detail))

    @property
    def blockers(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    @property
    def ready(self) -> bool:
        return not self.blockers


def _ro_conn(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def _tasks() -> dict[str, str]:
    """登録済みタスク名 → 次回実行時刻。"""
    out: dict[str, str] = {}
    try:
        result = subprocess.run(["schtasks", "/query", "/fo", "CSV", "/v"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return out
    for line in (result.stdout or "").splitlines():
        cells = [c.strip('"') for c in line.split('","')]
        if len(cells) > 2 and cells[1].lstrip("\\").startswith("keiba-"):
            out[cells[1].lstrip("\\")] = cells[2]
    return out


def run_checks(race_date: str) -> Report:
    from keiba_ai import db
    from keiba_ai.dashboard import mobile_ui, umaren_view

    report = Report()
    db_path = Path(db.DEFAULT_DB_PATH)

    # 1) DB とその日のデータ
    report.add("DB 読み取り", db_path.is_file(), str(db_path.name))
    races = runners = 0
    if db_path.is_file():
        conn = _ro_conn(db_path)
        try:
            races = conn.execute("SELECT COUNT(*) FROM jv_races WHERE race_date = ?", (race_date,)).fetchone()[0]
            runners = conn.execute("SELECT COUNT(*) FROM jv_runners r JOIN jv_races j ON j.race_id = r.race_id"
                                   " WHERE j.race_date = ?", (race_date,)).fetchone()[0]
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            conn.close()
        report.add("当日 race 取得", races > 0, f"{races}レース / {runners}頭")
        report.add("WIN5 11時snapshot表", "win5_ev_auto_snapshots" in tables, "win5_ev_auto_snapshots")
        report.add("DB 書き込み可能", os.access(db_path, os.W_OK), "本番プロセスが保存できる")
    else:
        report.add("当日 race 取得", False, "DBが無い")
        report.add("WIN5 11時snapshot表", False, "DBが無い")
        report.add("DB 書き込み可能", False, "DBが無い")

    # 2) 単勝の active model（v9 shadow を primary にしていないこと）
    registry = REPO_ROOT / "models" / "lgbm" / "timepoint_registry.json"
    active = ""
    if registry.is_file():
        active = str(json.loads(registry.read_text(encoding="utf-8")).get("active", ""))
    report.add("単勝 active model", active.endswith("timepoint-v8-live-20260921-201904"), active or "未設定")

    # 3) 馬連 primary が freeze した PROJECTED-V3 のまま
    frozen = (umaren_view.PRIMARY_STRATEGY_NAME == "PROJECTED-V3" and umaren_view.PRIMARY_MODEL == umaren_view.MODEL_B
              and umaren_view.PRIMARY_ODDS_CAP == 30.0 and umaren_view.PRIMARY_EV_MINIMUM == 1.00
              and umaren_view.PRIMARY_MAX_POINTS == 5 and umaren_view.PRIMARY_STAKE_YEN == 100
              and umaren_view.PRIMARY_EV_LABEL == "予測EV")
    report.add("馬連 primary freeze", frozen, umaren_view.PRIMARY_SUMMARY)

    # 4) JV-Link 排他ロック
    try:
        from keiba_ai.jvlink_lock import PRODUCTION_TIMEOUT_SECONDS, RESEARCH_TIMEOUT_SECONDS, JvLinkBusyError
        from keiba_ai.jvlink_errors import JvLinkError

        mutex_ok = (PRODUCTION_TIMEOUT_SECONDS > RESEARCH_TIMEOUT_SECONDS and issubclass(JvLinkBusyError, JvLinkError))
        detail = f"本番{PRODUCTION_TIMEOUT_SECONDS:.0f}秒 / 研究{RESEARCH_TIMEOUT_SECONDS:.0f}秒"
    except Exception as error:  # noqa: BLE001
        mutex_ok, detail = False, f"読み込み失敗: {type(error).__name__}"
    report.add("JV-Link 排他ロック", mutex_ok, detail)

    # 5) dashboard（モバイルUI・撮影モード・自動更新・stale表示）
    css = mobile_ui.CSS
    report.add("mobile layout", "max-width: 580px" in css and "overflow-x: hidden" in css, "白背景・横スクロール禁止")
    report.add("撮影モード", bool(mobile_ui.FILMING_STATE_KEY) and "SAMPLE_USER" not in mobile_ui.redact(
        r"C:\Users\SAMPLE_USER\x", filming=True), "内部情報を隠す")
    report.add("stale 表示", mobile_ui.freshness((datetime.now(JST) - timedelta(hours=2)).isoformat(),
                                                datetime.now(JST)).stale, "古いデータを更新待ちと出す")
    refresh = int(os.environ.get("KEIBA_DASHBOARD_REFRESH_SECONDS") or 30)
    report.add("auto refresh", refresh > 0, f"{refresh}秒ごとにDBを読み直す（取得・予測はしない）")

    # 6) dashboard が起動しているか
    state = REPO_ROOT / "logs" / "dashboard" / "run.json"
    running = False
    if state.is_file():
        try:
            running = bool(json.loads(state.read_text(encoding="utf-8")).get("pid"))
        except (OSError, json.JSONDecodeError):
            running = False
    if not running:                          # run.json が別の場所のこともあるので health も見る
        try:
            import urllib.request

            with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as res:
                running = res.status == 200
        except Exception:  # noqa: BLE001
            running = False
    report.add("dashboard 起動", running, "http://127.0.0.1:8501")

    # 7) タスクスケジューラ（明日の自動起動）
    tasks = _tasks()
    for name in EXPECTED_TASKS:
        report.add(f"自動起動 {name}", name in tasks, tasks.get(name, "未登録"))
    research_task = "keiba-umaren-v3-local-threshold-sweep-20260926"
    next_run = tasks.get(research_task, "")
    report.add("研究タスクが明日動かない", research_task not in tasks or next_run in ("N/A", ""), next_run or "未登録")

    # 8) public publish の設定（明示指定を使う）
    gate = (REPO_ROOT / "scripts" / "run_timepoints_gate.py").read_text(encoding="utf-8")
    report.add("public publish 設定", "--publish-project" in gate and "example-public" in gate,
               "run-timepoints へ明示的に渡す（環境変数に依存しない）")
    return report


def fingerprint() -> dict[str, str]:
    """中核ファイルの指紋。**改行（CRLF/LF）を正規化してから hash する**ので、git の autocrlf による
    変換やチェックアウト環境の違いでも同じ値になる（コミット済み blob と作業ツリーの両方と一致する）。"""
    out = {}
    normalize = bytes([13, 10])          # CRLF
    newline = bytes([10])                # LF
    for relative in FINGERPRINT_FILES:
        path = REPO_ROOT / relative
        if path.is_file():
            data = path.read_bytes().replace(normalize, newline)
            out[relative] = hashlib.sha256(data).hexdigest()[:16]
    return out


def git_state() -> dict[str, object]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, cwd=str(REPO_ROOT),
                                  timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    changed = [line for line in run("status", "--porcelain").splitlines() if line.strip()]
    return {"head": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_file_count": len(changed)}


def write_manifest(race_date: str, report: Report) -> Path:
    from keiba_ai.dashboard import umaren_view

    registry = REPO_ROOT / "models" / "lgbm" / "timepoint_registry.json"
    active = json.loads(registry.read_text(encoding="utf-8")).get("active", "") if registry.is_file() else ""
    payload = {
        "manifest": "race_day_version",
        "created_at": datetime.now(JST).isoformat(timespec="seconds"),
        "race_date": race_date,
        "note": "この manifest が明日の実戦version。研究変更は入れない（2026-09-26 freeze）。",
        "win_single": {"active_model": active, "primary_ev": "EV_projected", "slots": ["30", "20", "10", "5"],
                       "personal_final": "5分前（無ければ10→20→30分前の最新）", "public_final": "10分前"},
        "umaren": {"strategy": umaren_view.PRIMARY_STRATEGY_NAME, "pair_model": umaren_view.PRIMARY_MODEL,
                   "odds_cap": umaren_view.PRIMARY_ODDS_CAP, "ev_minimum": umaren_view.PRIMARY_EV_MINIMUM,
                   "ev_maximum": None, "max_points": umaren_view.PRIMARY_MAX_POINTS,
                   "stake_yen": umaren_view.PRIMARY_STAKE_YEN, "race_filter": None, "kelly": False,
                   "conservative_ev_used": False,
                   "decided_by": "docs/umaren_v3_conservative_ev_research.md（A PROJECTED 維持）"},
        "win5": {"morning": "fetch-win5 + predict-win5（07:00ゲート）",
                 "primary": "11時前後の期待値重視スナップショット（win5_ev_auto_snapshots・上書きしない）",
                 "timestamps_shown": ["ai_predicted_at", "odds_acquired_at", "decision_confirmed_at"]},
        "jvlink": {"exclusive_lock": "Global\\KeibaAI_JVLink_ExclusiveAccess",
                   "priority": ["win v8", "win DB save", "public publish", "umaren forward", "v9 shadow / research"]},
        "public_publish": {"project": "example-public", "passed_explicitly": True},
        "scheduled_tasks": list(EXPECTED_TASKS),
        "git": git_state(),
        "fingerprint_sha256_16": fingerprint(),
        "readiness": {"ready": report.ready, "blockers": [c.name for c in report.blockers]},
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return MANIFEST_PATH


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="実戦日の readiness チェックと freeze manifest")
    parser.add_argument("--date", default=(date.today() + timedelta(days=1)).isoformat())
    parser.add_argument("--manifest", action="store_true", help="freeze manifest を書き出す")
    args = parser.parse_args(argv)

    report = run_checks(args.date)
    print(f"=== 実戦 readiness チェック（対象日 {args.date}） ===")
    for check in report.checks:
        print(f"  [{'OK' if check.ok else 'NG'}] {check.name}" + (f" / {check.detail}" if check.detail else ""))
    print(f"\n明日の実戦に使える状態か: {'YES' if report.ready else 'NO'}")
    if report.blockers:
        print("残っている blocker:")
        for check in report.blockers:
            print(f"  - {check.name}: {check.detail}")
    if args.manifest:
        print(f"freeze manifest: {write_manifest(args.date, report)}")
    return 0 if report.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
