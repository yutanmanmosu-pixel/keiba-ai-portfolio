"""WIN5 の予想を画面から作らせる（予測そのものは既存のコマンドに任せる）。

- 画面は読取り専用のまま。予測は別プロセスで動かす:
  .venv\\Scripts\\python.exe -m keiba_ai predict-win5 --date YYYYMMDD --points N --save
  （LightGBM は .venv にしか入っていないので、画面を動かす環境の python は使わない。）
- 同時に2つ動かさないよう logs/win5/.generating-YYYYMMDD.lock を置く（古いロックは無視する）。
- 画面に出すのは終了コードと標準エラーの要約だけ（標準出力はそのまま貼らない）。
- 発走後の予想は作らない（発走済みかどうかの判定は画面側で行う）。
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
LOCK_DIR = PROJECT_ROOT / "logs" / "win5"
LOCK_STALE = timedelta(minutes=30)  # これより古いロックは、前の実行が落ちたものとみなして無視する
TIMEOUT_SECONDS = 900  # 生成は1〜3分かかる。それでも終わらなければ打ち切る
SPINNER = "WIN5予想を生成中…（1〜3分かかります）"
BUSY_MESSAGE = "ほかの画面で WIN5 予想を生成中です。終わるまで待ってください。"
ERROR_HEAD = "WIN5 予想の生成に失敗しました"
SUMMARY_LIMIT = 200


@dataclass(frozen=True)
class GenerationResult:
    ok: bool
    message: str


def command(race_date: str, points: int) -> list[str]:
    """別プロセスで動かすコマンド（保存まで行う既存のコマンド）。"""
    return [str(PYTHON), "-m", "keiba_ai", "predict-win5", "--date", race_date.replace("-", ""),
            "--points", str(points), "--save"]


def lock_path(race_date: str) -> Path:
    return LOCK_DIR / f".generating-{race_date.replace('-', '')}.lock"


def locked(race_date: str, *, now: datetime | None = None) -> bool:
    """その日の生成が動いているか（古いロックは無視する）。"""
    try:
        stamp = datetime.fromtimestamp(lock_path(race_date).stat().st_mtime)
    except OSError:
        return False
    return (now or datetime.now()) - stamp < LOCK_STALE


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    """実際に別プロセスを動かす（テストではここを差し替える）。"""
    return subprocess.run(args, cwd=str(PROJECT_ROOT), capture_output=True, text=True,  # noqa: S603
                          timeout=TIMEOUT_SECONDS, check=False)


def _summary(text: str | None) -> str:
    """標準エラーの最後の1行だけを短くして返す（そのまま全部は画面に出さない）。"""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:SUMMARY_LIMIT] if lines else ""


def generate(race_date: str, points: int, *, now: datetime | None = None) -> GenerationResult:
    """予想を作って保存する（別プロセス）。終わるまで待ち、結果の要約を返す。"""
    if locked(race_date, now=now):
        return GenerationResult(False, BUSY_MESSAGE)
    path = lock_path(race_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(datetime.now().astimezone().isoformat(timespec="seconds"), encoding="utf-8")
    try:
        completed = run_command(command(race_date, points))
    except subprocess.TimeoutExpired:
        return GenerationResult(False, f"{ERROR_HEAD}（時間がかかりすぎたため打ち切りました）。")
    except OSError as error:
        return GenerationResult(False, f"{ERROR_HEAD}（{type(error).__name__}）。")
    finally:
        path.unlink(missing_ok=True)
    if completed.returncode == 0:
        return GenerationResult(True, f"WIN5 予想を作成しました（上限 {points}点）。")
    return GenerationResult(False, f"{ERROR_HEAD}（終了コード {completed.returncode}）: {_summary(completed.stderr)}")
