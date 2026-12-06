"""公開ページを Cloudflare Pages へ出す（publish-public）と、5分前予測のあとの自動公開。

考え方（既存の安全設計をそのまま延長する）:

    ローカルの SQLite（読むだけ）
      ↓ export-public（公開してよい項目だけを書き出す）
      ↓ 公開前の検査（秘密情報の混入・想定外のファイル）
      ↓ Cloudflare Pages へアップロード（静的ファイルだけ）
    公開URL

**データの流れは一方向だけ。** 公開側からローカルPCへ届く経路は作らない。
公開するのは `public_site/build` の中の、許可した静的ファイルだけ。

本番を止めないための決まり:
- 公開処理は `run-timepoints` とは**別のプロセス**で動かす（`subprocess`）。
- 公開が失敗しても、5分前予測・DB保存・次のレースの処理には**一切影響させない**。失敗はログに残すだけ。
- 公開の完了を待って `run-timepoints` を止めない。

撮影（YouTube）のための決まり:
- 認証情報（APIトークン・Cookie・パスワード）は画面にもログにも出さない。
- wrangler の出力はそのまま流さず、必要な行（公開URL）だけを取り出して表示する。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from keiba_ai.errors import KeibaAIError

# Cloudflare Pages へ送ってよいファイル（これ以外があれば公開を止める）
ALLOWED_BUILD_FILES: frozenset[str] = frozenset({"index.html", "predictions.json", "_headers"})
# 中身を検査するファイルの拡張子（画像などは対象外）
SCANNED_SUFFIXES: frozenset[str] = frozenset({".html", ".json", ".js", ".css", ".txt", ""})

# 公開ファイルに入っていてはいけないもの。見つかったら公開しない
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("APIキー・トークン・パスワード・Cookie", re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token|bearer|cookie)\b")),
    (".env の内容", re.compile(r"(?i)\.env\b")),
    ("SQLite・DBファイル", re.compile(r"(?i)\.sqlite\b|\.db\b|sqlite3")),
    ("file:// のURL", re.compile(r"(?i)file://")),
    ("ローカルホスト", re.compile(r"(?i)localhost|127\.0\.0\.1|0\.0\.0\.0|::1")),
    # ドライブ文字は前が英字でないときだけ（https:// のような URL に当たらないようにする）
    ("Windows の絶対パス", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]{1,2}[A-Za-z0-9_.]")),
    ("UNIX の絶対パス", re.compile(r"(?<![A-Za-z0-9])/(?:home|Users|var|etc|opt|tmp)/")),
    ("管理用のURL・画面", re.compile(r"(?i)/admin|/dashboard|run-timepoints|export-public|publish-public")),
    ("エラーの内部情報（stack trace）", re.compile(r"(?i)Traceback \(most recent call last\)|File \"[^\"]+\", line \d+")),
    ("モデル・スナップショットの内部パス", re.compile(r"(?i)models[\\/]|snapshots?[\\/]|\.joblib|\.pkl\b|\.pickle\b")),
    ("JV-Link の内部情報", re.compile(r"(?i)jvlink|jv-?data|JVOpen|JVGets|\.jvd\b")),
    ("長い16進（SHAなど）", re.compile(r"\b[0-9a-f]{32,}\b")),
    ("モデル名・特徴量セット名", re.compile(r"(?i)timepoint-v\d|jv-features|base_logit|win_model")),
)

# 公開ページの書き換え防止（read-only の確認）。これらがあれば公開しない
WRITE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("フォーム", re.compile(r"(?i)<form\b")),
    ("送信・更新の通信", re.compile(r"(?i)\bfetch\s*\(|XMLHttpRequest|navigator\.sendBeacon")),
    ("WebSocket", re.compile(r"(?i)new\s+WebSocket|wss?://")),
    ("POST / PUT / DELETE", re.compile(r"(?i)method\s*[:=]\s*[\"']?(POST|PUT|DELETE|PATCH)")),
)

DEFAULT_PROJECT_ENV = "KEIBA_PUBLIC_PAGES_PROJECT"   # Pages のプロジェクト名（認証情報ではない）
DEFAULT_URL_ENV = "KEIBA_PUBLIC_PAGES_URL"           # 公開URL（確認に使う）
DEBOUNCE_SECONDS = 20.0                              # 5分前予測が続けて終わったときにまとめる待ち時間
PUBLISH_TIMEOUT_SECONDS = 180.0
VERIFY_ATTEMPTS = 6
VERIFY_INTERVAL_SECONDS = 3.0
# 反映確認のときに名乗る名前。既定の Python-urllib のままだと Cloudflare に 403 で弾かれる
VERIFY_USER_AGENT = "Mozilla/5.0 (compatible; keiba-ai-publish-check/1.0)"

# Cloudflare Pages のキャッシュ設定。予測が数分古いまま見えないように、HTML と JSON は毎回確かめさせる
HEADERS_FILE = """/*
  X-Frame-Options: DENY
  X-Content-Type-Options: nosniff
  Referrer-Policy: no-referrer

/index.html
  Cache-Control: no-cache, must-revalidate

/predictions.json
  Cache-Control: no-cache, must-revalidate

/
  Cache-Control: no-cache, must-revalidate
"""


# ---- 公開前の検査 ------------------------------------------------------------------------------------------


@dataclass
class ScanResult:
    files: list[str]
    bytes_total: int
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def scan_build(build_dir: str | Path) -> ScanResult:
    """公開するディレクトリを調べる。許可したファイルだけか、秘密情報が混ざっていないか。"""
    directory = Path(build_dir)
    if not directory.is_dir():
        raise KeibaAIError(f"公開するディレクトリがありません: {directory}")
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    names = [str(p.relative_to(directory)).replace("\\", "/") for p in files]
    result = ScanResult(files=names, bytes_total=sum(p.stat().st_size for p in files))
    if not files:
        result.problems.append("公開するファイルがありません")
    for name in names:
        if name not in ALLOWED_BUILD_FILES:
            result.problems.append(f"許可していないファイルがあります: {name}")
    for path, name in zip(files, names, strict=True):
        if path.suffix.lower() not in SCANNED_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            result.problems.append(f"文字として読めないファイルがあります: {name}")
            continue
        for label, pattern in SECRET_PATTERNS:
            found = pattern.search(text)
            if found:
                # 見つかった中身は出さない（撮影中に映さないため）。どのファイルの何行目かだけ知らせる
                line = text.count("\n", 0, found.start()) + 1
                result.problems.append(f"{name}:{line} に「{label}」に当たるものがあります")
        if path.suffix.lower() in {".html", ".js"}:
            for label, pattern in WRITE_PATTERNS:
                found = pattern.search(text)
                if found:
                    line = text.count("\n", 0, found.start()) + 1
                    result.problems.append(f"{name}:{line} に「{label}」があります（公開ページは読むだけにします）")
    return result


def assert_build_safe(build_dir: str | Path) -> ScanResult:
    result = scan_build(build_dir)
    if not result.ok:
        raise KeibaAIError("公開前の検査で問題が見つかりました（公開を中止しました）:\n  - "
                           + "\n  - ".join(result.problems))
    return result


# ---- Cloudflare Pages へのアップロード ----------------------------------------------------------------------


_URL_PATTERN = re.compile(r"https://[0-9a-z-]+\.[0-9a-z-]+\.pages\.dev|https://[0-9a-z-]+\.pages\.dev")


def _safe_lines(text: str) -> list[str]:
    """wrangler の出力から、画面に出してよい行だけを取り出す（認証情報を映さないため）。"""
    keep = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(word in stripped.lower() for word in ("token", "secret", "password", "cookie", "authorization", "api key")):
            continue
        if _URL_PATTERN.search(stripped) or "Uploading" in stripped or "files" in stripped.lower() or "Success" in stripped:
            keep.append(stripped)
    return keep[-6:]


def deploy_pages(build_dir: str | Path, project: str, *, branch: str = "main",
                 timeout: float = PUBLISH_TIMEOUT_SECONDS) -> dict[str, object]:
    """`wrangler pages deploy` で静的ファイルだけを上げる。認証は wrangler 側の正規の仕組みに任せる。

    このコマンドはトークンを引数で渡さない（`wrangler login` か環境変数を wrangler 自身が読む）。
    """
    command = ["npx", "--yes", "wrangler@4", "pages", "deploy", str(build_dir),
               f"--project-name={project}", f"--branch={branch}", "--commit-dirty=true"]
    started = time.perf_counter()
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout,  # noqa: S603
                                   encoding="utf-8", errors="replace", shell=os.name == "nt")
    except FileNotFoundError as error:
        raise KeibaAIError("npx が見つかりません（Node.js が必要です）。") from error
    except subprocess.TimeoutExpired as error:
        raise KeibaAIError(f"Cloudflare への公開が {timeout:.0f} 秒で終わりませんでした。") from error
    seconds = time.perf_counter() - started
    output = f"{completed.stdout}\n{completed.stderr}"
    if completed.returncode != 0:
        raise KeibaAIError("Cloudflare への公開に失敗しました。\n  " + "\n  ".join(_safe_lines(output) or ["（出力なし）"]))
    match = _URL_PATTERN.search(output)
    return {"seconds": round(seconds, 2), "url": match.group(0) if match else None,
            "lines": _safe_lines(output)}


def _fetch(url: str, *, timeout: float = 15.0) -> tuple[int, str]:
    """公開URLを GET して (ステータス, 本文) を返す。

    **User-Agent を付けないと Cloudflare に 403 で弾かれる**（`Python-urllib/x.y` のままだとボット扱い）。
    本文は「目印が入っているか」を見るためだけに使い、ログには出さない。
    """
    request = Request(url, method="GET", headers={
        "User-Agent": VERIFY_USER_AGENT,
        "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
        "Cache-Control": "no-cache",
    })
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310  公開URLの確認だけ
            return int(response.status), response.read().decode("utf-8", errors="replace")
    except HTTPError as error:  # 4xx・5xx はステータスだけ持ち帰る（本文は読まない）
        return int(error.code), ""


def verify_published(url: str, marker: str, *, attempts: int = VERIFY_ATTEMPTS,
                     interval: float = VERIFY_INTERVAL_SECONDS) -> dict[str, object]:
    """公開URLを実際に読みに行き、新しい内容になっているかを確かめる。

    ページ（index.html）と predictions.json の**両方**に、今回の更新時刻（marker）が
    入っていることを確かめる。初回の公開直後は 404 が一時的に返ることがあるので、少し待って何度か試す。
    確認できなくても公開そのものは失敗扱いにしない（判断は呼び出し側）。

    失敗したときに残すのは**ステータスコードと短い理由だけ**で、応答の中身はログに出さない。
    """
    started = time.perf_counter()
    page_url = url.rstrip("/") or url
    data_url = f"{page_url}/predictions.json"
    last = ""
    statuses: dict[str, int] = {}
    for attempt in range(1, attempts + 1):
        try:
            page_status, page_body = _fetch(page_url)
            data_status, data_body = _fetch(data_url)
            statuses = {"page": page_status, "predictions_json": data_status}
            if page_status == 200 and data_status == 200:
                if marker and marker in page_body and marker in data_body:
                    return {"ok": True, "attempts": attempt, "statuses": statuses,
                            "seconds": round(time.perf_counter() - started, 2)}
                last = "まだ前の内容が返っています（反映待ち）"
            else:
                last = f"ステータス ページ={page_status} / predictions.json={data_status}"
        except Exception as error:  # noqa: BLE001  確認の失敗で本番を止めない
            last = f"{type(error).__name__}（通信できませんでした）"
        if attempt < attempts:
            time.sleep(interval)
    return {"ok": False, "attempts": attempts, "statuses": statuses,
            "seconds": round(time.perf_counter() - started, 2), "reason": last}


# ---- まとめて公開 ------------------------------------------------------------------------------------------


def write_headers_file(build_dir: str | Path) -> None:
    """Cloudflare Pages のキャッシュ設定（_headers）を置く。"""
    (Path(build_dir) / "_headers").write_text(HEADERS_FILE, encoding="utf-8")


def publish(db_path: str | Path, race_date: str, *, build_dir: str | Path, project: str,
            template_path: str | Path | None = None, url: str | None = None,
            skip_deploy: bool = False, now: datetime | None = None) -> dict[str, object]:
    """書き出し → 検査 → 公開 → 確認。かかった時間も返す。"""
    from keiba_ai.public_export import export_public

    timings: dict[str, float] = {}
    started = time.perf_counter()

    mark = time.perf_counter()
    exported = export_public(db_path, race_date, build_dir, template_path=template_path, now=now)
    write_headers_file(build_dir)
    timings["export"] = round(time.perf_counter() - mark, 2)

    mark = time.perf_counter()
    scan = assert_build_safe(build_dir)
    timings["scan"] = round(time.perf_counter() - mark, 2)

    payload = json.loads((Path(build_dir) / "predictions.json").read_text(encoding="utf-8"))
    marker = str(payload.get("generated_at", ""))
    result: dict[str, object] = {"race_date": race_date, "races": exported["races"], "horses": exported["horses"],
                                 "files": scan.files, "bytes": scan.bytes_total, "generated_at": marker}
    if skip_deploy:
        timings["total"] = round(time.perf_counter() - started, 2)
        result["timings"] = timings
        result["deployed"] = False
        return result

    mark = time.perf_counter()
    deployed = deploy_pages(build_dir, project)
    timings["deploy"] = round(time.perf_counter() - mark, 2)
    result["deployed"] = True
    result["deploy_lines"] = deployed["lines"]

    target = url or str(deployed["url"] or "")
    if target:
        mark = time.perf_counter()
        result["verify"] = verify_published(target, marker)
        timings["verify"] = round(time.perf_counter() - mark, 2)
        result["url"] = target
    timings["total"] = round(time.perf_counter() - started, 2)
    result["timings"] = timings
    return result


# ---- 10分前予測のあとの自動公開 -----------------------------------------------------------------------------
# 一般公開の最終予測は10分前（自分用の管理UIは5分前が最終のまま）。5分前が保存できても、ここでは公開し直さない
# （公開側の最終時点は public_export.SLOT_ORDER = ("10","20","30") で、5分前の行自体を読まない）。


@dataclass
class PublishScheduler:
    """10分前の予測が終わったら、少し待ってから**別プロセスで**公開する。

    公開の最終予測は10分前（一般公開をぎりぎりの時点にしないため）。5分前の完了では公開しない。

    - `run-timepoints` は `notify()` を呼ぶだけで、すぐ本来の処理に戻る（待たない）。
    - 短い間に何本も終わったときは、最後の1回にまとめる（debounce）。
    - 同じレースの同じ時点で二度呼ばれても、公開は増やさない。
    - 公開に失敗しても例外を外に出さない。ログに残すだけ。
    """

    race_date: str
    db_path: str
    log_path: Path | None = None
    debounce_seconds: float = DEBOUNCE_SECONDS
    enabled: bool = True
    project: str | None = None   # Cloudflare Pages のプロジェクト名（環境変数が無いときに使う）
    url: str | None = None       # 公開URL（反映確認に使う）
    _seen: set[tuple[str, str]] = field(default_factory=set)
    _timer: threading.Timer | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _runs: int = 0

    def notify(self, race_key: str, slot: str, status: str) -> bool:
        """10分前が終わったことを知らせる。公開を予約したら True。**呼び出し側は待たない。**

        5分前（slot == "5"）の完了では公開しない（一般公開の最終予測は10分前のため）。
        """
        if not self.enabled or slot != "10" or status != "completed":
            return False
        key = (str(race_key), str(slot))
        with self._lock:
            if key in self._seen:
                return False          # 同じレースの同じ時点では公開し直さない
            self._seen.add(key)
            if self._timer is not None:
                self._timer.cancel()  # まとめる（最後の1回だけ動かす）
            self._timer = threading.Timer(self.debounce_seconds, self._run)
            self._timer.daemon = True
            self._timer.start()
        return True

    def _run(self) -> None:
        with self._lock:
            self._timer = None
            self._runs += 1
        try:
            self._spawn()
        except Exception as error:  # noqa: BLE001  公開の失敗を本番へ波及させない
            self._log(f"公開処理を起動できませんでした（本番は続きます）: {type(error).__name__}")

    def _spawn(self) -> None:
        # --db は全体の引数なので、サブコマンドより**前**に置く（後ろだと unrecognized arguments で落ちる）
        command = [sys.executable, "-m", "keiba_ai", "--db", self.db_path,
                   "publish-public", "--date", self.race_date.replace("-", ""), "--quiet"]
        if self.project:
            command += ["--project", self.project]
        if self.url:
            command += ["--url", self.url]
        handle = None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.log_path.open("a", encoding="utf-8")
            handle.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] 公開処理を開始します（{self.race_date}）\n")
            handle.flush()
        subprocess.Popen(command, stdout=handle or subprocess.DEVNULL,  # noqa: S603
                         stderr=subprocess.STDOUT, close_fds=True)
        self._log("公開処理を別プロセスで開始しました（本番はこのまま続きます）")

    def _log(self, message: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)

    def cancel(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    @property
    def runs(self) -> int:
        return self._runs
