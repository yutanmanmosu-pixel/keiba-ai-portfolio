"""画面の HTML 文書（Streamlit の index.html）を「日本語・翻訳しない」と宣言して配信する ASGI ミドルウェア。

Streamlit の index.html は <html lang="en"> で、翻訳を止める指定も無い。画面は日本語だけなので、スマホのブラウザが
「英語のページ」として翻訳（常に翻訳の設定は記憶される）や電話番号などの自動リンク化をすると、React が管理する
テキストノードが <font> などに置き換えられる。その後の再描画（レース詳細へ移る・一覧に戻る・自動更新）で React が
元のノードを外そうとして「NotFoundError: Failed to execute 'removeChild' on 'Node'」になる。

ここでは文書そのものを lang="ja"・translate="no" にし、翻訳と自動リンク化を止める meta を加えて、ブラウザが
React の DOM を書き換えないようにする（エラーを握りつぶすのではなく、DOM の不整合が起きないようにする）。
対象は HTML 文書の取得（GET）だけで、静的ファイル（JS・CSS・画像）や WebSocket・API には触れない。
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

DOCUMENT_LANG = "ja"
HEAD_META = (
    '<meta name="google" content="notranslate" />'
    '<meta name="format-detection" content="telephone=no, date=no, email=no, address=no" />'
)
# HTML 文書ではないパス（Streamlit の静的ファイル・内部 API・メディア・コンポーネント）
_NON_DOCUMENT_SEGMENTS = ("static", "_stcore", "media", "component", "app")
# 条件付き取得の見出し（古い index.html のキャッシュに 304 を返さないよう外す）と圧縮の要求（書き換えのため外す。7KB 程度）
_DROPPED_REQUEST_HEADERS = frozenset({b"if-none-match", b"if-modified-since", b"accept-encoding"})
# 書き換えで内容が変わるので、元のファイルの検証子・長さは付けない（長さは付け直す）
_DROPPED_RESPONSE_HEADERS = frozenset({b"content-length", b"etag", b"last-modified", b"content-encoding"})

_HTML_TAG = re.compile(r"<html\b[^>]*>", re.IGNORECASE)
_LANG_OR_TRANSLATE_ATTR = re.compile(r"""\s(?:lang|translate)\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE)
_HEAD_TAG = re.compile(r"<head\b[^>]*>", re.IGNORECASE)


class DocumentFormatError(ValueError):
    """index.html に <html> または <head> が見つからない（Streamlit の更新で形が変わった）。"""


def localize_document(document: str) -> str:
    """<html> を lang="ja" translate="no" にし、<head> の直後に翻訳・自動リンク化を止める meta を入れる。何度適用しても同じ。"""
    html_tag = _HTML_TAG.search(document)
    head_tag = _HEAD_TAG.search(document)
    if html_tag is None or head_tag is None:
        raise DocumentFormatError("HTML 文書に <html> または <head> がありません。")
    attrs = _LANG_OR_TRANSLATE_ATTR.sub("", html_tag.group(0)[len("<html"):-1])
    new_html_tag = f'<html lang="{DOCUMENT_LANG}" translate="no"{attrs}>'
    head_end = head_tag.end()
    if document[head_end:].lstrip().startswith(HEAD_META):  # 適用済み
        return document[: html_tag.start()] + new_html_tag + document[html_tag.end():]
    return (document[: html_tag.start()] + new_html_tag + document[html_tag.end(): head_end]
            + HEAD_META + document[head_end:])


def is_document_path(path: str) -> bool:
    """HTML 文書（index.html と、その SPA フォールバック）を返しうるパスか。"""
    segments = [s for s in path.split("/") if s]
    if (segments and segments[0] in _NON_DOCUMENT_SEGMENTS) or "_stcore" in segments:
        return False
    last = segments[-1] if segments else ""
    return "." not in last or last.lower().endswith(".html")


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> bytes:
    return next((v for k, v in headers if k.lower() == name), b"")


class JapaneseDocumentMiddleware:
    """HTML 文書の GET 応答だけを localize_document で書き換える。それ以外の要求・応答はそのまま通す。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "GET" or not is_document_path(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        scope = dict(scope)
        scope["headers"] = [(k, v) for k, v in scope.get("headers", []) if k.lower() not in _DROPPED_REQUEST_HEADERS]
        start: Message | None = None
        chunks: list[bytes] = []

        async def capture(message: Message) -> None:
            nonlocal start
            if message["type"] == "http.response.start":
                start = message
                return
            if message["type"] != "http.response.body":
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body", False):
                return
            assert start is not None
            await self._send_response(send, start, b"".join(chunks))

        await self.app(scope, receive, capture)

    @staticmethod
    async def _send_response(send: Send, start: Message, body: bytes) -> None:
        headers = list(start.get("headers", []))
        content_type = _header(headers, b"content-type").decode("latin-1").lower()
        encoding = _header(headers, b"content-encoding")
        if start.get("status") != 200 or not content_type.startswith("text/html") or encoding not in (b"", b"identity"):
            await send(start)  # HTML 文書以外（リダイレクト・エラーなど）は元の応答のまま
            await send({"type": "http.response.body", "body": body, "more_body": False})
            return
        localized = localize_document(body.decode("utf-8")).encode("utf-8")
        headers = [(k, v) for k, v in headers if k.lower() not in _DROPPED_RESPONSE_HEADERS]
        headers.append((b"content-length", str(len(localized)).encode("latin-1")))
        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": localized, "more_body": False})
