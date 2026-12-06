"""スマホ閲覧画面の起動入口（server.py の streamlit run が読む）。

画面の中身は app.py のまま。Streamlit の公開 API st.App に、HTML 文書を「日本語・翻訳しない」と宣言して配信する
ミドルウェア（html_document.py）を付けるだけ。streamlit run は st.App を見つけると同じ設定（127.0.0.1:8501 など）で
uvicorn から起動する。
"""

from pathlib import Path

import streamlit as st
from starlette.middleware import Middleware
from streamlit import file_util

from keiba_ai.dashboard.html_document import JapaneseDocumentMiddleware, localize_document

APP_PATH = Path(__file__).resolve().with_name("app.py")

# Streamlit の更新で index.html の形が変わり書き換えられなくなったら、起動時に止める（翻訳対策が外れたまま動かさない）
localize_document((Path(file_util.get_static_dir()) / "index.html").read_text(encoding="utf-8"))

app = st.App(APP_PATH, middleware=[Middleware(JapaneseDocumentMiddleware)])
