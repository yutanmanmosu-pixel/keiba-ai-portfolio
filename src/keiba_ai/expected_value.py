"""期待値の計算。オッズはここでだけ使い、勝率モデルには入れない。"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd

# 予測に使った過去結果の最終開催日が、対象レースからこの日数より古ければ、予測を参考にしない（購入候補を出さない）
STALE_HISTORY_DAYS = 14
# オッズの最終確認（保存時刻または取得成功時刻の新しい方）からこの分数を過ぎたら、期待値ランキングを有効として表示しない
ODDS_MAX_AGE_MINUTES = 10
EV_REFERENCE_LABEL = "参考（購入ルール未採用）"
JST = timezone(timedelta(hours=9))
# O1 データ区分のうち、発走前の判断に使えないもの
NOT_PRE_RACE_ODDS_KUBUN: dict[str, str] = {
    "4": "オッズが確定オッズ（締切後の値）です",
    "5": "オッズが確定オッズ（締切後の値）です",
    "9": "レース中止のデータです",
    "0": "オッズのレコードが削除されています",
}


def ranking_problems(
    *,
    now: datetime,
    race_date: str | None,
    start_time: str | None,
    odds_data_kubun: str | None,
    odds_checked_at: str | None,
    last_attempt: tuple[str, str] | None,
    last_ok_at: str | None,
    history_through: str | None,
    usable_odds: int,
) -> list[str]:
    """期待値ランキングを有効な情報として表示できない理由（空なら表示してよい。仕様 9章）。

    last_attempt: 同じデータ種別・レースの最新の取得記録 (status, started_at)。
    """
    problems: list[str] = []
    if last_attempt is not None:
        status, started_at = last_attempt
        if status != "ok" and (last_ok_at is None or datetime.fromisoformat(started_at) >= datetime.fromisoformat(last_ok_at)):
            label = {"no_data": "該当データなし", "error": "エラー", "running": "取得中のまま終了"}.get(status, status)
            problems.append(f"最新のオッズ取得に失敗しています（{label}、{started_at}）")
    if odds_data_kubun in NOT_PRE_RACE_ODDS_KUBUN:
        problems.append(NOT_PRE_RACE_ODDS_KUBUN[odds_data_kubun])
    if race_date and start_time and len(start_time) == 4 and start_time.isdigit() and start_time != "0000":
        start = datetime.combine(date.fromisoformat(race_date), datetime.min.time(), JST).replace(
            hour=int(start_time[:2]), minute=int(start_time[2:])
        )
        if now >= start:
            problems.append(f"発走時刻（{race_date} {start_time[:2]}:{start_time[2:]}）を過ぎています")
    if odds_checked_at is None:
        problems.append("オッズの取得時刻が分かりません")
    else:
        age = (now - datetime.fromisoformat(odds_checked_at)).total_seconds() / 60
        if age > ODDS_MAX_AGE_MINUTES:
            problems.append(f"オッズが古い（最終確認から{age:.0f}分。{ODDS_MAX_AGE_MINUTES}分以内が必要）")
    if history_through and race_date:
        gap = (date.fromisoformat(race_date) - date.fromisoformat(history_through)).days
        if gap > STALE_HISTORY_DAYS:
            problems.append(f"予測に使った過去結果が {history_through} まで（{gap}日前）で古い。backfill-history / import-current-results の後に predict-win で予測し直してください")
    if usable_odds == 0:
        problems.append("数値の単勝オッズがありません（発売前・取消など）")
    return problems


def expected_payout_ratio(win_probability: float, win_odds: float) -> float:
    """期待払戻倍率 = 推定勝率 × 単勝オッズ。1.00未満は理論上不利。"""
    if not 0.0 <= win_probability <= 1.0:
        raise ValueError(f"勝率は0〜1の範囲で指定してください（指定値: {win_probability}）")
    if not win_odds > 0:
        raise ValueError(f"単勝オッズは正の数で指定してください（指定値: {win_odds}）")
    return win_probability * win_odds


def rank_by_expected_value(
    race: pd.DataFrame, probability_column: str = "win_probability", odds_column: str = "win_odds"
) -> pd.DataFrame:
    """1レース分の表に期待払戻倍率と順位を付ける。

    並び順: 期待払戻倍率の高い順 → 推定勝率の高い順 → 馬番の小さい順（仕様 9章）。
    オッズが無い・0以下の馬は期待値を計算せず、順位も付けない。
    """
    table = race.copy()
    odds = pd.to_numeric(table[odds_column], errors="coerce")
    valid = odds > 0
    table["expected_payout_ratio"] = (table[probability_column] * odds).where(valid)
    table["expected_return"] = table["expected_payout_ratio"] - 1.0
    table = table.sort_values(
        ["expected_payout_ratio", probability_column, "horse_number"],
        ascending=[False, False, True],
        na_position="last",
    )
    table["expected_value_rank"] = pd.Series(range(1, len(table) + 1), index=table.index).where(
        table["expected_payout_ratio"].notna()
    )
    return table
