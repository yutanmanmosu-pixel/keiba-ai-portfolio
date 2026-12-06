"""公開処理（publish-public）と自動公開の検査。

大事なのは次の3つ:
- 公開してよいファイル・内容だけが Cloudflare へ行く（秘密情報や想定外のファイルがあれば止める）
- 公開ページは読むだけ（フォーム・送信・WebSocket が無い）
- 公開が失敗しても本番（run-timepoints）は止まらない
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from keiba_ai.errors import KeibaAIError
from keiba_ai.public_publish import (
    ALLOWED_BUILD_FILES,
    PublishScheduler,
    assert_build_safe,
    scan_build,
    write_headers_file,
)

SAFE_PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><title>今日の単勝予測</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Zen+Kaku+Gothic+New">
</head><body><div id="app"></div>
<script>const DATA = {"race_date":"2026-09-21","generated_at":"2026-09-21 09:45:00","races":[]};</script>
</body></html>
"""
SAFE_JSON = json.dumps({"race_date": "2026-09-21", "generated_at": "2026-09-21 09:45:00",
                        "races": [], "note": "AIの予測です。"}, ensure_ascii=False)


def _build(tmp_path: Path, *, page: str = SAFE_PAGE, data: str = SAFE_JSON) -> Path:
    build = tmp_path / "build"
    build.mkdir()
    (build / "index.html").write_text(page, encoding="utf-8")
    (build / "predictions.json").write_text(data, encoding="utf-8")
    write_headers_file(build)
    return build


def test_a_safe_build_passes_the_scan(tmp_path: Path) -> None:
    result = assert_build_safe(_build(tmp_path))
    assert sorted(result.files) == ["_headers", "index.html", "predictions.json"]
    assert set(result.files) <= ALLOWED_BUILD_FILES
    assert result.ok


@pytest.mark.parametrize(("name", "content"), [
    ("APIキー", '<script>const API_KEY = "x";</script>'),
    ("トークン", "<p>token: abc</p>"),
    ("パスワード", "<p>password</p>"),
    ("Cookie", "<script>document.cookie</script>"),
    (".env", "<!-- .env -->"),
    ("SQLite", "<p>keiba.sqlite</p>"),
    ("DBファイル", "<p>data/processed/keiba.db</p>"),
    ("file://", '<a href="file:///C">x</a>'),
    ("localhost", "<p>http://localhost:8501</p>"),
    ("127.0.0.1", "<p>127.0.0.1</p>"),
    ("Windows絶対パス", "<p>C:\\Users\\SAMPLE_USER\\keiba</p>"),
    ("UNIX絶対パス", "<p>/home/user/keiba</p>"),
    ("管理用URL", '<a href="/admin">x</a>'),
    ("stack trace", "<pre>Traceback (most recent call last)</pre>"),
    ("モデル内部パス", "<p>models/lgbm/base_model.joblib</p>"),
    ("snapshot", "<p>data/snapshots/v7_features.pkl</p>"),
    ("JV-Link", "<p>JVOpen したデータ</p>"),
    ("SHA", "<p>" + "a" * 40 + "</p>"),
    ("モデル名", "<p>timepoint-v7-live</p>"),
])
def test_secrets_and_internal_paths_stop_the_deploy(tmp_path: Path, name: str, content: str) -> None:
    build = _build(tmp_path, page=SAFE_PAGE.replace('<div id="app"></div>', content))
    with pytest.raises(KeibaAIError, match="公開を中止"):
        assert_build_safe(build)
    assert any(name_part in p for p in scan_build(build).problems for name_part in ("index.html",)), name


@pytest.mark.parametrize("content", [
    '<form action="/x"><input></form>',
    "<script>fetch('/api')</script>",
    "<script>new WebSocket('wss://x')</script>",
    "<script>const o = {method: 'POST'}</script>",
])
def test_a_page_that_could_write_is_rejected(tmp_path: Path, content: str) -> None:
    build = _build(tmp_path, page=SAFE_PAGE.replace('<div id="app"></div>', content))
    with pytest.raises(KeibaAIError, match="公開を中止"):
        assert_build_safe(build)


def test_an_unexpected_file_stops_the_deploy(tmp_path: Path) -> None:
    build = _build(tmp_path)
    (build / "keiba.db").write_bytes(b"SQLite format 3\x00")
    problems = scan_build(build).problems
    assert any("許可していないファイル" in p for p in problems)
    with pytest.raises(KeibaAIError, match="公開を中止"):
        assert_build_safe(build)


def test_an_empty_build_stops_the_deploy(tmp_path: Path) -> None:
    empty = tmp_path / "build"
    empty.mkdir()
    with pytest.raises(KeibaAIError, match="公開を中止"):
        assert_build_safe(empty)


def test_headers_file_disables_caching_for_the_page_and_data(tmp_path: Path) -> None:
    build = _build(tmp_path)
    text = (build / "_headers").read_text(encoding="utf-8")
    assert "/index.html" in text and "/predictions.json" in text
    assert text.count("no-cache") >= 3


# ---- 自動公開（debounce・重複防止・失敗しても止まらない） ---------------------------------------------------


class _Recorder(PublishScheduler):
    """実際にプロセスを起動せず、呼ばれた回数だけ数える。"""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.calls = 0
        self.done = threading.Event()

    def _spawn(self) -> None:
        self.calls += 1
        self.done.set()


def _scheduler(**kwargs: object) -> _Recorder:
    return _Recorder(race_date="2026-09-21", db_path="x.db", debounce_seconds=0.15, **kwargs)  # type: ignore[arg-type]


def test_only_the_ten_minute_slot_triggers_a_publish() -> None:
    """一般公開の最終予測は10分前。5分前が完了しても公開しない（自分用の管理UIは5分前が最終のまま別扱い）。"""
    scheduler = _scheduler()
    assert scheduler.notify("2609210601", "30", "completed") is False
    assert scheduler.notify("2609210601", "20", "completed") is False
    assert scheduler.notify("2609210601", "10", "missed") is False
    assert scheduler.notify("2609210601", "5", "completed") is False   # 5分前は一般公開のトリガーにしない
    assert scheduler.notify("2609210601", "10", "completed") is True
    scheduler.cancel()


def test_the_same_race_and_slot_does_not_publish_twice() -> None:
    scheduler = _scheduler()
    assert scheduler.notify("2609210601", "10", "completed") is True
    assert scheduler.notify("2609210601", "10", "completed") is False  # 同じレースの同じ時点
    assert scheduler.notify("2609210602", "10", "completed") is True   # 別のレースは反映する
    scheduler.cancel()


def test_several_races_finishing_close_together_publish_once() -> None:
    """短い間に何本も終わったら、最後の1回にまとめる（deploy を連発しない）。"""
    scheduler = _scheduler()
    for number in range(5):
        scheduler.notify(f"260921060{number}", "10", "completed")
        time.sleep(0.02)
    assert scheduler.done.wait(2.0)
    time.sleep(0.2)
    assert scheduler.calls == 1


def test_a_failing_publish_does_not_raise_into_the_caller() -> None:
    """公開処理が失敗しても、呼び出し側（run-timepoints）へ例外を出さない。"""

    class Broken(_Recorder):
        def _spawn(self) -> None:
            raise RuntimeError("Cloudflare が落ちている想定")

    scheduler = Broken(race_date="2026-09-21", db_path="x.db", debounce_seconds=0.05)
    assert scheduler.notify("2609210601", "10", "completed") is True
    time.sleep(0.4)  # 予約した公開が動いて、失敗しても例外が外に出ないこと
    assert scheduler.runs == 1


def test_publishing_can_be_turned_off() -> None:
    scheduler = _scheduler(enabled=False)
    assert scheduler.notify("2609210601", "10", "completed") is False


# ---- 反映確認（User-Agent と ステータスコード） -------------------------------------------------------------


def test_verification_sends_a_user_agent_and_checks_both_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cloudflare は User-Agent の無い要求を 403 で弾くので、必ず名乗る。

    確認はページと predictions.json の両方で行い、どちらにも今回の更新時刻が入っていることを見る。
    """
    from keiba_ai import public_publish as pp

    asked: list[tuple[str, str]] = []

    def fake_fetch(url: str, *, timeout: float = 15.0) -> tuple[int, str]:
        asked.append((url, pp.VERIFY_USER_AGENT))
        return 200, "…generated_at: 2026-09-21 09:45:00 …"

    monkeypatch.setattr(pp, "_fetch", fake_fetch)
    result = pp.verify_published("https://example.pages.dev/", "2026-09-21 09:45:00", attempts=1)
    assert result["ok"] is True
    assert result["statuses"] == {"page": 200, "predictions_json": 200}
    assert [u for u, _ in asked] == ["https://example.pages.dev", "https://example.pages.dev/predictions.json"]
    assert all("Mozilla" in ua for _, ua in asked)  # 既定の Python-urllib のままにしない


def test_verification_reports_the_status_code_when_it_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """失敗したときは、種類だけでなく**ステータスコード**が分かるようにする（403 と 404 を見分ける）。"""
    from keiba_ai import public_publish as pp

    monkeypatch.setattr(pp, "_fetch", lambda url, timeout=15.0: (403, ""))
    result = pp.verify_published("https://example.pages.dev", "x", attempts=1)
    assert result["ok"] is False
    assert "403" in str(result["reason"])
    assert result["statuses"] == {"page": 403, "predictions_json": 403}


def test_verification_retries_a_transient_404_right_after_the_first_deploy(monkeypatch: pytest.MonkeyPatch) -> None:
    """公開した直後は 404 が返ることがあるので、少し待って試し直す。"""
    from keiba_ai import public_publish as pp

    calls = {"n": 0}

    def flaky(url: str, *, timeout: float = 15.0) -> tuple[int, str]:
        calls["n"] += 1
        if calls["n"] <= 2:  # 1回目（ページと JSON）は 404
            return 404, ""
        return 200, "marker-2026"

    monkeypatch.setattr(pp, "_fetch", flaky)
    result = pp.verify_published("https://example.pages.dev", "marker-2026", attempts=3, interval=0.01)
    assert result["ok"] is True
    assert result["attempts"] == 2


def test_verification_fails_when_the_page_still_has_the_old_content(monkeypatch: pytest.MonkeyPatch) -> None:
    from keiba_ai import public_publish as pp

    monkeypatch.setattr(pp, "_fetch", lambda url, timeout=15.0: (200, "古い内容"))
    result = pp.verify_published("https://example.pages.dev", "新しい更新時刻", attempts=1)
    assert result["ok"] is False
    assert "反映待ち" in str(result["reason"])


def test_verification_never_raises_even_when_the_network_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """反映確認が失敗しても例外にしない（本番へ波及させないため）。"""
    from keiba_ai import public_publish as pp

    def broken(url: str, *, timeout: float = 15.0) -> tuple[int, str]:
        raise OSError("ネットワーク断の想定")

    monkeypatch.setattr(pp, "_fetch", broken)
    result = pp.verify_published("https://example.pages.dev", "x", attempts=1)
    assert result["ok"] is False
    assert "OSError" in str(result["reason"])


def test_the_publish_command_gets_the_project_and_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """環境変数が無くても、run-timepoints から渡したプロジェクト名・URLが公開処理へ届く。"""
    from keiba_ai import public_publish as pp

    captured: list[list[str]] = []
    monkeypatch.setattr(pp.subprocess, "Popen", lambda cmd, **kw: captured.append(cmd))
    scheduler = pp.PublishScheduler(race_date="2026-09-21", db_path="x.db", debounce_seconds=0.02,
                                    project="example-public", url="https://example-public.pages.dev")
    scheduler.notify("2609210901", "10", "completed")
    time.sleep(0.3)
    assert captured, "公開処理が起動していない"
    command = captured[0]
    assert "publish-public" in command and "--date" in command and "20260921" in command
    # --db は全体の引数なので、サブコマンドより前に無いと argparse が受け付けない
    assert command.index("--db") < command.index("publish-public"), command
    assert command[command.index("--project") + 1] == "example-public"
    assert command[command.index("--url") + 1] == "https://example-public.pages.dev"
