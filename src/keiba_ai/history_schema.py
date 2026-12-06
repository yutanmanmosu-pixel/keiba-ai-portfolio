"""データの「判明時点」の分類と、予測対象の判定（公式コードに基づく）。

判明時点（仕様 7章「未来情報の混入防止」）。TIMING_CATEGORIES の分類で、データベースのすべての表を登録する
（tests/test_history_audit.py で SCHEMA の表と TABLE_TIMING が一致することを検査。未登録の表があると失敗する）:
- pre_race          : 出馬表の時点で分かる。当該レースの説明変数に使ってよい（COLUMN_TIMING で別分類にした列を除く）。
- race_day          : 当日発表（馬体重・馬場状態・天候）。現行モデルの説明変数には使わない。
- historical_result : レース後の確定結果。対象レースより前の過去走の集計にだけ使う（当該レースには使わない）。
- market            : オッズ・人気（締切前のスナップショット、確定オッズ）。説明変数に使わない（期待値・事後比較だけ）。
- settlement        : 払戻・返還。回収率の精算用。説明変数に使わない。
- model_output      : モデルが出力した予測。説明変数に使わない。
- static_master     : 生まれた時点で決まるマスタ（将来の血統など）。現在該当する表は無い。
- operational       : 取得・取込の管理情報。説明変数に使わない。

勝ち負けと払戻の契約:
- 学習ラベル（1着か）は、jv_runner_results の最終公式着順（finish_position）と異常区分で決める
  （eligibility.win_target）。失格・降着で変わった後の着順を正とする。
- 回収率の精算は、jv_payouts（HR）の実払戻金で行う。確定着順や確定オッズから払戻を再計算しない。
- 払戻確定後に1着入線馬が失格・降着になると、両者の1着馬は食い違う（公式1着馬に単勝払戻がなく、
  入線1着馬に払戻が残る）。これはデータ欠損ではなく、history_audit が「公式結果と実払戻の相違」として表示する。
"""

from __future__ import annotations

import sqlite3

import pandas as pd

from keiba_ai.ids import JRA_PLACE_CODES

TIMING_CATEGORIES: dict[str, str] = {
    "pre_race": "出馬表の時点で分かる（当該レースの説明変数に使える）",
    "race_day": "当日発表（馬体重・馬場状態・天候）",
    "historical_result": "レース後の確定結果（前日までの過去走の集計にだけ使う）",
    "market": "オッズ・人気（説明変数に使わない）",
    "settlement": "払戻・返還（説明変数に使わない）",
    "model_output": "モデルの予測（説明変数に使わない）",
    "static_master": "生まれた時点で決まるマスタ",
    "operational": "取得・取込の管理情報",
}
# 当該レースの説明変数に使える分類 / 過去走（対象レースの前日まで）の集計に使える分類
CURRENT_RACE_FEATURE_TIMINGS: frozenset[str] = frozenset({"pre_race", "static_master"})
HISTORY_FEATURE_TIMINGS: frozenset[str] = frozenset({"pre_race", "historical_result", "static_master"})

TABLE_TIMING: dict[str, str] = {
    # JV-Link（Phase 2 / 3A）
    "jv_races": "pre_race",
    "jv_runners": "pre_race",
    "jv_race_results": "historical_result",  # 出走頭数・入線頭数・天候・馬場（最終状態）
    "jv_runner_results": "historical_result",
    "jv_final_win_odds": "market",  # 確定単勝オッズ・人気
    "jv_payout_races": "settlement",
    "jv_payouts": "settlement",
    "jv_horse_weights": "race_day",
    "odds_snapshots": "market",  # 締切前の速報・時系列オッズ
    "win_predictions": "model_output",
    "history_backfill_chunks": "operational",
    "history_backfill_files": "operational",
    "history_record_errors": "operational",
    "jv_fetch_log": "operational",
    # 作業A: 当月の結果取込みの進捗と、発走前の公式馬場状態（WE。天候は保存しない）
    "current_results_imports": "operational",
    "current_results_files": "operational",
    "current_results_unconfirmed": "operational",
    "current_results_record_errors": "operational",
    "jv_track_condition_announcements": "race_day",
    "jv_track_condition_fetches": "operational",
    "jv_track_condition_observations": "operational",
    # Phase 4: 公式レコードの取得経路の履歴
    "jv_record_sources": "operational",
    # 発走30/20/10分前の時点別オッズ・予測（timepoints.py）。時点オッズは、その時点までに発表・取得されたものだけで、
    # 同じ時点以降の予測の説明変数（時点オッズの2段目モデル）と期待値に使う（timepoint_features で時刻を検査）
    "timepoint_runs": "operational",
    "timepoint_odds": "market",
    "timepoint_predictions": "model_output",
    # 血統（不変。BLOD）と生産者。レース日に関係なく決まるので、当該レースの説明変数に使ってよい
    "jv_horse_pedigree": "static_master",
    "jv_breeding_horses": "static_master",
    "jv_bloodlines": "static_master",
    "jv_breeders": "static_master",
    # 調教（HC / WC）。調教年月日が分かる時点の情報。レース前の調教だけを使う（特徴量側で日付を検査する）
    "jv_training_hanro": "pre_race",
    "jv_training_wood": "pre_race",
    # WIN5（重勝式。WF レコード）。対象5レースは発表時点で分かる情報、払戻はレース後の精算
    "jv_win5_events": "settlement",
    "jv_win5_races": "pre_race",
    "jv_win5_payouts": "settlement",
    "win5_predictions": "model_output",
    "win5_prediction_legs": "model_output",
    "win5_prediction_horses": "model_output",
    "win5_ev_auto_snapshots": "model_output",  # 11時前後の期待値重視モード自動スナップショット（2026-09-26導入）
    # TARGET CSV（Phase 1）
    "races": "pre_race",
    "runners": "pre_race",
    "results": "historical_result",  # 着順・タイムなど。確定オッズ・人気の列は COLUMN_TIMING で market
    "import_runs": "operational",
}

# 表の分類と違う判明時点の列（表の分類より優先する）
COLUMN_TIMING: dict[str, dict[str, str]] = {
    "jv_races": {"starters_count": "historical_result"},  # 出走頭数は確定後に設定される（仕様書 RA 項番47）
    # ラップ関連（RA 項番52〜57）は表の分類と同じ historical_result。当該レースの説明変数に使わないことを明示するため登録する
    "jv_race_results": {
        "lap_times_raw": "historical_result", "lap_count": "historical_result",
        "first_3f_raw": "historical_result", "first_3f_seconds": "historical_result",
        "first_4f_raw": "historical_result", "first_4f_seconds": "historical_result",
        "last_3f_raw": "historical_result", "last_3f_seconds": "historical_result",
        "last_4f_raw": "historical_result", "last_4f_seconds": "historical_result",
        "jump_mile_time_raw": "historical_result",
    },
    "jv_runners": {
        "abnormal_code": "historical_result", "finish_position_raw": "historical_result",  # Phase 2 の表示用に残した列
        "body_weight_raw": "race_day", "weight_change_sign": "race_day", "weight_change_raw": "race_day",  # 当日発表
    },
    "races": {"track_condition": "race_day"},
    "runners": {"body_weight_raw": "race_day", "raw_values_json": "historical_result"},  # 52列の原値には成績も入る
    "results": {"win_odds_final": "market", "win_odds_final_raw": "market", "popularity_raw": "market"},
}

# pre_race の表の中で、当該レースの説明変数に使えない列（COLUMN_TIMING から作る。互換のために残す名前）
PRE_RACE_TABLE_EXCEPTIONS: dict[str, frozenset[str]] = {
    table: frozenset(columns) for table, columns in COLUMN_TIMING.items() if TABLE_TIMING.get(table) == "pre_race"
}


def column_timing(table: str, column: str) -> str | None:
    """表.列 の判明時点。未登録の表なら None（呼び出し側で未登録として扱う）。"""
    if table not in TABLE_TIMING:
        return None
    return COLUMN_TIMING.get(table, {}).get(column, TABLE_TIMING[table])


# 除外理由（仕様 2章: 新馬戦・障害・地方・海外は予測対象外。新馬戦の結果は履歴として使う）
NEWCOMER_CONDITION_CODE = "701"  # コード表2007 競走条件コード「新馬」


def race_exclusion_reason(
    *, place_code: str, data_kubun: str, track_code: str, condition_codes: tuple[str | None, ...]
) -> str | None:
    """予測対象外なら理由を返す。判定はすべて JV-Data の公式コード（コード表2001/2009/2007、データ区分）。

    データ区分9（レース中止）は、JV-Data仕様書「開催中止時の運用」で出馬表の後に提供される。
    代替開催は別の開催日目のレースとして提供されるため、中止分は学習・評価に使わない。
    """
    if data_kubun == "9":
        return "レース中止"
    if data_kubun == "B":
        return "海外国際レース"
    if data_kubun == "A" or place_code not in JRA_PLACE_CODES:
        return "地方競馬"
    code = int(track_code) if track_code and track_code.isdigit() else -1
    if 51 <= code <= 59:
        return "障害"
    if not (10 <= code <= 26 or code == 29):
        return "芝・ダート以外（トラックコード不明等）"
    if NEWCOMER_CONDITION_CODE in {c for c in condition_codes if c}:
        return "新馬戦"
    return None


_HISTORY_FRAME_SQL = """
SELECT
    ra.race_id, ra.race_date, ra.place_code, ra.race_name, ra.data_kubun AS race_data_kubun,
    ra.condition_code_youngest AS class_code, ra.surface, ra.track_code, ra.distance_m,
    ra.registered_count AS field_size,
    ra.condition_code_2yo, ra.condition_code_3yo, ra.condition_code_4yo, ra.condition_code_5up,
    ru.horse_number, ru.horse_id, ru.sex, ru.age, ru.carried_weight, ru.jockey_code AS jockey_id,
    re.finish_position, re.finish_position_raw, re.abnormal_code AS abnormal_code_raw, re.last_3f_raw,
    fo.win_odds_raw AS win_odds_final_raw, fo.win_odds AS win_odds_final
FROM jv_runners ru
JOIN jv_races ra ON ra.race_id = ru.race_id
LEFT JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id
LEFT JOIN jv_final_win_odds fo ON fo.race_id = ru.race_id AND fo.horse_id = ru.horse_id
WHERE ra.race_date BETWEEN ? AND ?
ORDER BY ra.race_date, ra.race_id, ru.horse_number
"""

_TEXT_COLUMNS = (
    "race_id", "race_date", "place_code", "class_code", "surface", "track_code", "horse_number", "horse_id",
    "sex", "jockey_id", "finish_position_raw", "abnormal_code_raw", "last_3f_raw", "win_odds_final_raw",
)


def load_history_frame(conn: sqlite3.Connection, from_date: str, to_date: str) -> pd.DataFrame:
    """JV-Link データだけで作る学習用の1行1頭の表（db.load_model_frame と同じ列名 + 判定用の列）。

    TARGET CSV の races / runners とは結合しない（馬IDの体系が公式に対応づけられていないため）。
    確定結果・確定オッズの列も含むので、説明変数への投入は features.py の制限を必ず通す。
    finish_position は最終公式着順で、学習ラベルに使う。回収率の精算にはこの表ではなく jv_payouts を使う。
    """
    frame = pd.read_sql_query(_HISTORY_FRAME_SQL, conn, params=(from_date, to_date), dtype={c: "object" for c in _TEXT_COLUMNS})
    frame["exclusion_reason"] = [
        race_exclusion_reason(
            place_code=str(r.place_code), data_kubun=str(r.race_data_kubun), track_code=str(r.track_code or ""),
            condition_codes=(r.condition_code_2yo, r.condition_code_3yo, r.condition_code_4yo, r.condition_code_5up, r.class_code),
        )
        for r in frame.itertuples(index=False)
    ]
    return frame
