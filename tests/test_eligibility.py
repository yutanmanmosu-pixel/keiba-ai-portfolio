"""異常区分コード（JRA-VANコード表2101）の扱いを固定するテスト。"""

from __future__ import annotations

import pytest

from keiba_ai.eligibility import (
    code_label,
    is_model_target_row,
    is_refund_target,
    is_valid_finish_for_history,
    race_exclusion_reason,
    win_target,
)


@pytest.mark.parametrize(
    ("code", "finish", "model_target", "target", "history", "refund"),
    [
        ("0", 1, True, 1, True, False),  # 異常なし・1着
        ("0", 5, True, 0, True, False),  # 異常なし・5着
        ("1", 0, False, None, False, True),  # 出走取消
        ("2", 0, False, None, False, True),  # 発走除外
        ("3", 0, False, None, False, True),  # 競走除外
        ("4", 0, True, 0, False, False),  # 競走中止: 負けとして残す、着順履歴には使わない
        ("5", 0, True, 0, False, False),  # 失格: 同上
        ("6", 3, True, 0, True, False),  # 落馬再騎乗: 確定着順を使う
        ("6", 1, True, 1, True, False),
        ("7", 4, True, 0, True, False),  # 降着: 確定着順を使う
        ("6", 0, False, None, False, False),  # 確定着順が無効なら使わない
        ("0", 0, False, None, False, False),
        ("9", 1, False, None, False, False),  # 未定義のコード
        ("", 1, False, None, False, False),
    ],
)
def test_abnormal_code_rules(
    code: str, finish: int, model_target: bool, target: int | None, history: bool, refund: bool
) -> None:
    assert is_model_target_row(code, finish) is model_target
    assert is_valid_finish_for_history(code, finish) is history
    assert is_refund_target(code) is refund
    if target is None:
        with pytest.raises(ValueError):
            win_target(code, finish)
    else:
        assert win_target(code, finish) == target


def test_codes_are_read_from_raw_text() -> None:
    assert is_refund_target(" 1 ")
    assert is_model_target_row(" 4", "0")
    assert is_valid_finish_for_history("0", "3")
    assert not is_valid_finish_for_history("0", "abc")


def test_code_labels() -> None:
    assert [code_label(str(c)) for c in range(8)] == [
        "異常なし", "出走取消", "発走除外", "競走除外", "競走中止", "失格", "落馬再騎乗", "降着",
    ]
    assert code_label("9") == "未定義のコード"


def test_race_exclusion_reason() -> None:
    assert race_exclusion_reason("新馬・牝") == "新馬戦"
    assert race_exclusion_reason("障害未勝利") == "障害戦"
    assert race_exclusion_reason("500万下") is None
