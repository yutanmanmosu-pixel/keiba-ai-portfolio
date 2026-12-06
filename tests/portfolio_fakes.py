"""ポートフォリオ版のテスト用の偽物。

JV-Data の固定長レコード（O2 = 馬連オッズ）の解析は公開版では非公開にしているため、
テストでは JV-Data とは無関係の架空の符号化（JSON）で同じ内容の OddsQuinella を作る。
値の意味（0.1倍単位のオッズ、負の値は発売後取消、人気順は並び順、発表時刻は MMDDhhmm）は元のテストと同じ。
"""

from __future__ import annotations

import json

import pytest

from keiba_ai import umaren_forward
from keiba_ai.jvdata import official_timestamp
from keiba_ai.umaren_data import OddsQuinella, QuinellaOdds


def encode_o2(race_id: str, pairs, *, kubun: str = "1", mdhm: str = "09220955") -> bytes:
    payload = {"race_id": race_id, "kubun": kubun, "mdhm": mdhm, "pairs": [list(p) for p in pairs]}
    return json.dumps(payload).encode("utf-8")


def fake_parse_o2(data: bytes) -> OddsQuinella:
    payload = json.loads(data)
    pairs = []
    for i, (a, b, odds10) in enumerate(payload["pairs"]):
        odds, status = (odds10 / 10.0, "ok") if odds10 >= 0 else (None, "cancelled_after_sale")
        pairs.append(QuinellaOdds(a, b, odds, status, i + 1))
    race_id = payload["race_id"]
    return OddsQuinella(
        race_id=race_id, data_kubun=payload["kubun"], created_date=race_id[:8],
        announced_at=official_timestamp(payload["mdhm"], race_id), announced_raw=payload["mdhm"],
        sale_flag="7", pairs=tuple(pairs),
    )


@pytest.fixture(autouse=True)
def use_fake_o2_parser(monkeypatch):
    """記録処理（umaren_forward）が JV-Link から受け取ったバイト列を、架空の符号化として読むようにする。"""
    monkeypatch.setattr(umaren_forward, "parse_o2", fake_parse_o2)
