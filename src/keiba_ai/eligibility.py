"""学習・評価・馬券精算で使う行／レースの判定。

異常区分コードは JRA-VAN 公式コード表「2101 異常区分コード」に基づく。
次の3つの判定は目的が違うため、別々の関数にしている。
- is_model_target_row          : 勝率モデルの目的変数（1着=1、それ以外=0）に使えるか
- is_valid_finish_for_history  : 着順比率など「有効な完走着順」が必要な履歴計算に使えるか
- is_refund_target             : 馬券が返還対象（未出走）か
"""

from __future__ import annotations

ABNORMAL_CODE_LABELS: dict[str, str] = {
    "0": "異常なし",
    "1": "出走取消",
    "2": "発走除外",
    "3": "競走除外",
    "4": "競走中止",
    "5": "失格",
    "6": "落馬再騎乗",
    "7": "降着",
}

# 未出走・返還対象。学習・評価・購入件数から除外する。
REFUND_CODES: frozenset[str] = frozenset({"1", "2", "3"})
# 出走したが完走着順が無い。目的変数では負け（0）として残す。
STARTED_WITHOUT_FINISH_CODES: frozenset[str] = frozenset({"4", "5"})
# 確定着順が有効ならその着順を使う。
FINISH_POSITION_CODES: frozenset[str] = frozenset({"0", "6", "7"})

# 仕様 2章: 新馬戦・障害戦は予測対象外（履歴としては使う）。
# TARGETのクラスコード等の正式な意味が未確認のため、暫定的にレース名の文字列で判定する。
EXCLUDED_RACE_NAME_KEYWORDS: dict[str, str] = {
    "新馬": "新馬戦",
    "障害": "障害戦",
}


def normalize_code(abnormal_code_raw: object) -> str:
    return "" if abnormal_code_raw is None else str(abnormal_code_raw).strip()


def code_label(abnormal_code_raw: object) -> str:
    code = normalize_code(abnormal_code_raw)
    return ABNORMAL_CODE_LABELS.get(code, "未定義のコード")


def _finish_position(finish_position: object) -> int | None:
    try:
        return int(finish_position)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None


def _has_valid_finish(code: str, finish_position: object) -> bool:
    position = _finish_position(finish_position)
    return code in FINISH_POSITION_CODES and position is not None and position >= 1


def is_refund_target(abnormal_code_raw: object) -> bool:
    """馬券の返還対象（出走取消・発走除外・競走除外）か。"""
    return normalize_code(abnormal_code_raw) in REFUND_CODES


def is_model_target_row(abnormal_code_raw: object, finish_position: object) -> bool:
    """勝率モデルの学習・評価に使う行か。

    - コード0・6・7: 確定着順が1以上なら使う
    - コード4・5   : 実際に出走しているため使う（目的変数は0）
    - コード1・2・3: 未出走のため使わない
    - 未定義のコード: 意味が分からないため使わない
    """
    code = normalize_code(abnormal_code_raw)
    if code in STARTED_WITHOUT_FINISH_CODES:
        return True
    return _has_valid_finish(code, finish_position)


def win_target(abnormal_code_raw: object, finish_position: object) -> int:
    """目的変数: 1着なら1、それ以外は0。is_model_target_row が True の行にだけ使う。

    finish_position には最終公式着順（失格・降着の反映後）を渡す。入線順位や払戻の有無では決めない。
    回収率の精算はこの値ではなく実払戻（HR）で行う（history_schema の契約を参照）。
    """
    if not is_model_target_row(abnormal_code_raw, finish_position):
        raise ValueError(
            f"異常コード「{normalize_code(abnormal_code_raw)}」・確定着順「{finish_position}」の行は目的変数に使えません"
        )
    code = normalize_code(abnormal_code_raw)
    return int(_has_valid_finish(code, finish_position) and _finish_position(finish_position) == 1)


def is_valid_finish_for_history(abnormal_code_raw: object, finish_position: object) -> bool:
    """着順比率・上がり順位など、有効な完走着順が必要な履歴計算に使えるか（コード0・6・7で着順1以上）。"""
    return _has_valid_finish(normalize_code(abnormal_code_raw), finish_position)


def race_exclusion_reason(race_name: object) -> str | None:
    """予測対象外のレースなら理由を返す。対象なら None。"""
    name = "" if race_name is None else str(race_name)
    for keyword, reason in EXCLUDED_RACE_NAME_KEYWORDS.items():
        if keyword in name:
            return reason
    return None
