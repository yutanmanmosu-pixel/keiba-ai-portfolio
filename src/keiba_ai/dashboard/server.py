"""スマホ閲覧画面の起動・安全停止・状態確認。Streamlit は 127.0.0.1:8501 だけで待ち受ける（外部には公開しない）。

  .venv-dashboard\\Scripts\\python -m keiba_ai.dashboard.server start          本番DBを読む画面を起動
  .venv-dashboard\\Scripts\\python -m keiba_ai.dashboard.server start --demo   デモ用の架空データで起動
  .venv-dashboard\\Scripts\\python -m keiba_ai.dashboard.server status
  .venv-dashboard\\Scripts\\python -m keiba_ai.dashboard.server stop

- 起動した画面は、このウインドウを閉じても動き続ける（止めるときは stop）。
- stop は停止要求ファイルを置き、画面のプロセスが自分で Streamlit を終了する（安全停止）。
  止まらないときだけ stop --force でプロセスを終了する。画面は読取り専用なので、DB が壊れることはない。
- ログ: logs/dashboard/dashboard-YYYYMMDD.log、実行中の情報: logs/dashboard/dashboard.json（どちらも Git に入れない）
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8501
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# 画面は app.py。起動は asgi_app.py（st.App に HTML 文書を「日本語・翻訳しない」と宣言するミドルウェアを付けたもの）
ENTRY_PATH = Path(__file__).resolve().with_name("asgi_app.py")
RUN_DIR = PROJECT_ROOT / "logs" / "dashboard"
STATE_FILE = RUN_DIR / "dashboard.json"
STOP_FILE = RUN_DIR / "stop.request"
DEMO_DB = PROJECT_ROOT / "data" / "demo" / "dashboard_demo.db"
START_TIMEOUT_SECONDS = 60
STOP_TIMEOUT_SECONDS = 20


def streamlit_argv(port: int = PORT) -> list[str]:
    """Streamlit の起動引数。待受けは 127.0.0.1 だけ。ファイル監視・利用統計の送信はしない。"""
    return [
        "streamlit", "run", str(ENTRY_PATH),
        "--server.address", HOST,
        "--server.port", str(port),
        "--server.headless", "true",
        "--server.fileWatcherType", "none",
        "--server.runOnSave", "false",
        "--browser.gatherUsageStats", "false",
        "--browser.serverAddress", HOST,
        "--global.developmentMode", "false",
        "--client.toolbarMode", "minimal",
    ]


# ---- プロセスの確認（Windows は ctypes、それ以外は os.kill） ---------------------------------------------------


def process_start_time(pid: int) -> int | None:
    """動いていればプロセスの作成時刻（比較用の整数）、動いていなければ None。PID の再利用を見分けるために使う。"""
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return 0
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
            return None
        creation, exit_, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel32.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return (creation.dwHighDateTime << 32) | creation.dwLowDateTime
    finally:
        kernel32.CloseHandle(handle)


@dataclass(frozen=True)
class RunState:
    pid: int
    created: int | None
    started_at: str
    url: str
    db: str
    log: str
    demo: bool


def read_state() -> RunState | None:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return RunState(**data)
    except (OSError, ValueError, TypeError):
        return None


def is_running(state: RunState | None) -> bool:
    if state is None:
        return False
    created = process_start_time(state.pid)
    return created is not None and (state.created is None or created == state.created)


def health_ok(port: int = PORT, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/_stcore/health", timeout=timeout) as response:  # noqa: S310
            return response.status == 200
    except OSError:
        return False


def port_in_use(port: int = PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((HOST, port)) == 0


def listening_addresses(port: int = PORT) -> list[str]:
    """この port で待ち受けているローカルアドレス（netstat の結果）。127.0.0.1 だけであることの確認用。"""
    try:
        output = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=20, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "TCP" and parts[1].endswith(f":{port}") and parts[3] == "LISTENING":
            found.append(parts[1])
    try:
        output6 = subprocess.run(["netstat", "-ano", "-p", "TCPv6"], capture_output=True, text=True, timeout=20, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        output6 = ""
    for line in output6.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "TCP" and parts[1].endswith(f":{port}") and parts[3] == "LISTENING":
            found.append(parts[1])
    return sorted(set(found))


# ---- コマンド ----------------------------------------------------------------------------------------------


def cmd_start(args: argparse.Namespace) -> int:
    state = read_state()
    if is_running(state):
        assert state is not None
        print(f"すでに起動しています: {state.url}（PID {state.pid}）")
        return 0
    if port_in_use():
        print(f"ポート {PORT} は別のプログラムが使っています。画面を起動できません。")
        print("  python -m keiba_ai.dashboard.server status で確認するか、そのプログラムを終了してください。")
        return 1
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FILE.unlink(missing_ok=True)
    env = os.environ.copy()
    env.pop("KEIBA_DASHBOARD_NOW", None)
    env.pop("KEIBA_DASHBOARD_FORWARD_DIR", None)
    if args.demo:
        from keiba_ai.dashboard.demo import DEMO_EXPERIMENT, DEMO_FORWARD_DIR, DemoModel, build_demo_db, write_demo_registration
        from keiba_ai.dashboard.views import production_model
        from keiba_ai.expected_value import JST

        identity = production_model(PROJECT_ROOT / "config" / "production_model.json")
        if identity.error or not identity.version or not identity.sha256:
            print(f"本番モデル設定を読めないため、デモ用DBを作れません: {identity.error}")
            return 1
        now = datetime.now(JST).replace(microsecond=0)
        experiment = DemoModel(*DEMO_EXPERIMENT)
        build_demo_db(DEMO_DB, now=now, model=experiment, comparison=DemoModel(identity.version, identity.sha256))
        write_demo_registration(PROJECT_ROOT / DEMO_FORWARD_DIR, experiment, now=now)
        env["KEIBA_DASHBOARD_FORWARD_DIR"] = str(PROJECT_ROOT / DEMO_FORWARD_DIR)
        env["KEIBA_DASHBOARD_DB"] = str(DEMO_DB)
        env["KEIBA_DASHBOARD_NOW"] = now.isoformat()  # デモの時刻がずれてオッズが古くならないよう固定（画面に表示される）
    elif args.db:
        env["KEIBA_DASHBOARD_DB"] = str(Path(args.db).resolve())
    db_path = env.get("KEIBA_DASHBOARD_DB") or str(PROJECT_ROOT / "data" / "processed" / "keiba.db")
    log_path = RUN_DIR / f"dashboard-{datetime.now():%Y%m%d}.log"
    env["KEIBA_DASHBOARD_LOG"] = str(log_path)
    env["KEIBA_DASHBOARD_DEMO"] = "1" if args.demo else "0"
    env["PYTHONIOENCODING"] = "utf-8"
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    with log_path.open("ab") as log:
        log.write(f"\n==== {datetime.now().astimezone().isoformat(timespec='seconds')} start (db={db_path}) ====\n".encode())
        log.flush()
        popen_args = dict(stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT, env=env, close_fds=True)
        try:
            process = subprocess.Popen([sys.executable, "-m", "keiba_ai.dashboard.server", "run"],
                                       creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0), **popen_args)
        except OSError:  # ジョブから切り離せない環境
            process = subprocess.Popen([sys.executable, "-m", "keiba_ai.dashboard.server", "run"], creationflags=flags, **popen_args)
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            print(f"画面の起動に失敗しました（終了コード {process.returncode}）。ログを確認してください: {log_path}")
            return 1
        if health_ok():
            running = read_state()
            print(f"起動しました: http://{HOST}:{PORT}  （PID {running.pid if running else process.pid}）")
            print(f"  読むDB: {db_path}{'（デモ用の架空データ）' if args.demo else ''}")
            print(f"  ログ: {log_path}")
            print("  止めるとき: python -m keiba_ai.dashboard.server stop")
            return 0
        time.sleep(1)
    print(f"{START_TIMEOUT_SECONDS}秒待っても画面が応答しません。ログを確認してください: {log_path}")
    return 1


def _watch_stop_request() -> None:
    while not STOP_FILE.exists():
        time.sleep(1)
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} 停止要求を受け取りました。Streamlit を終了します。", flush=True)
    signal.raise_signal(signal.SIGTERM)  # Streamlit の終了処理（Server.stop）を呼ぶ


def _exit_after_server_stop(signum: int, frame: object) -> None:
    raise SystemExit(0)


def cmd_run(args: argparse.Namespace) -> int:
    """（start から呼ばれる）Streamlit をこのプロセスで動かす。"""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    state = RunState(
        pid=os.getpid(), created=process_start_time(os.getpid()),
        started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        url=f"http://{HOST}:{PORT}",
        db=os.environ.get("KEIBA_DASHBOARD_DB") or str(PROJECT_ROOT / "data" / "processed" / "keiba.db"),
        log=os.environ.get("KEIBA_DASHBOARD_LOG", ""),
        demo=os.environ.get("KEIBA_DASHBOARD_DEMO") == "1",
    )
    STATE_FILE.write_text(json.dumps(state.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
    # st.App（uvicorn）は SIGTERM で安全に止めた後、元のハンドラに戻して SIGTERM を出し直す。既定のままだとそこで
    # プロセスが終わり下の finally（実行中の情報の片付け）が動かないので、通常の終了（SystemExit）にする。
    signal.signal(signal.SIGTERM, _exit_after_server_stop)
    threading.Thread(target=_watch_stop_request, name="stop-request", daemon=True).start()
    from streamlit.web import cli

    sys.argv = streamlit_argv()
    code = 0
    try:
        cli.main()
    except SystemExit as exit_:
        code = int(exit_.code or 0) if isinstance(exit_.code, int) or exit_.code is None else 1
    finally:
        current = read_state()
        if current is not None and current.pid == os.getpid():
            STATE_FILE.unlink(missing_ok=True)
        STOP_FILE.unlink(missing_ok=True)
        print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} 停止しました。", flush=True)
    return code


def cmd_stop(args: argparse.Namespace) -> int:
    state = read_state()
    if not is_running(state):
        STATE_FILE.unlink(missing_ok=True)
        STOP_FILE.unlink(missing_ok=True)
        print("画面は起動していません。")
        if port_in_use():
            print(f"  ただしポート {PORT} を別のプログラムが使っています（この仕組みで起動したものではないため止めません）。")
        return 0
    assert state is not None
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FILE.write_text(datetime.now().astimezone().isoformat(timespec="seconds"), encoding="utf-8")
    print(f"停止を要求しました（PID {state.pid}）。終了を待っています…")
    deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if not is_running(state):
            STATE_FILE.unlink(missing_ok=True)
            STOP_FILE.unlink(missing_ok=True)
            print("停止しました。")
            return 0
        time.sleep(0.5)
    if not args.force:
        print(f"{STOP_TIMEOUT_SECONDS}秒以内に止まりませんでした。もう一度 stop を試すか、stop --force で終了してください。")
        return 1
    print("強制終了します（画面は読取り専用なので、DBには影響しません）。")
    subprocess.run(["taskkill", "/PID", str(state.pid), "/T", "/F"], check=False)
    time.sleep(1)
    if is_running(state):
        print("強制終了できませんでした。タスクマネージャーで python.exe を確認してください。")
        return 1
    STATE_FILE.unlink(missing_ok=True)
    STOP_FILE.unlink(missing_ok=True)
    print("停止しました。")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = read_state()
    running = is_running(state)
    healthy = health_ok()
    addresses = listening_addresses()
    if running and state is not None:
        print(f"起動中: {state.url}（PID {state.pid}、{state.started_at} から）")
        print(f"  読むDB: {state.db}{'（デモ用の架空データ）' if state.demo else ''}")
        print(f"  ログ: {state.log}")
    else:
        print("停止中（この仕組みで起動した画面はありません）")
    print(f"  応答: {'正常' if healthy else '応答なし'}（http://{HOST}:{PORT}/_stcore/health）")
    print(f"  ポート {PORT} の待受け: {', '.join(addresses) if addresses else 'なし'}")
    outside = [a for a in addresses if not a.startswith(f"{HOST}:")]
    if outside:
        print(f"  注意: 127.0.0.1 以外で待ち受けています（{', '.join(outside)}）。stop で止めて設定を確認してください。")
        return 2
    return 0 if running and healthy else 3 if running else 1


def main(argv: list[str] | None = None) -> int:
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="python -m keiba_ai.dashboard.server", description="スマホ閲覧画面の起動・停止・状態確認")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("start", help="画面を起動する（127.0.0.1:8501）")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="デモ用の架空データ（data/demo/dashboard_demo.db）で起動する")
    group.add_argument("--db", help="読むDB（既定: data/processed/keiba.db）")
    p.set_defaults(func=cmd_start)
    p = sub.add_parser("stop", help="画面を安全に停止する")
    p.add_argument("--force", action="store_true", help="安全停止できないときにプロセスを終了する")
    p.set_defaults(func=cmd_stop)
    sub.add_parser("status", help="起動状態・待受けアドレスを表示する").set_defaults(func=cmd_status)
    sub.add_parser("run", help=argparse.SUPPRESS).set_defaults(func=cmd_run)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
