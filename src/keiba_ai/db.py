"""SQLiteへの保存と読出し。

同じデータを再投入しても重複しないよう、主キーで上書き（UPSERT）する。
取込のたびに import_runs へ履歴を1行追加する。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import pandas as pd

from keiba_ai.records import RunnerRecord, SourceBatch

DEFAULT_DB_PATH = Path("data/processed/keiba.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS import_runs (
    import_run_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type    TEXT NOT NULL,
    source_file    TEXT NOT NULL,
    source_sha256  TEXT NOT NULL,
    header_json    TEXT,
    row_count      INTEGER,
    race_count     INTEGER,
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    status         TEXT NOT NULL,   -- running / success / failed
    message        TEXT
);

CREATE TABLE IF NOT EXISTS races (
    race_id          TEXT PRIMARY KEY,
    race_date        TEXT NOT NULL,
    place_code       TEXT NOT NULL,
    place_name       TEXT,
    kai              TEXT,
    nichi            TEXT,
    race_number      TEXT,
    race_name        TEXT,
    class_code       TEXT,
    surface          TEXT,
    course_code      TEXT,
    distance_m       INTEGER,
    track_condition  TEXT,
    field_size       INTEGER,
    source_race_key  TEXT,
    source_type      TEXT NOT NULL,
    import_run_id    INTEGER NOT NULL REFERENCES import_runs(import_run_id)
);

CREATE TABLE IF NOT EXISTS runners (
    race_id             TEXT NOT NULL REFERENCES races(race_id),
    horse_number        TEXT NOT NULL,
    horse_id            TEXT NOT NULL,
    horse_name          TEXT,
    sex                 TEXT,
    age                 INTEGER,
    carried_weight      REAL,
    jockey_id           TEXT,
    jockey_name         TEXT,
    trainer_id          TEXT,
    trainer_name        TEXT,
    affiliation         TEXT,
    body_weight_raw     TEXT,
    source_row_id       TEXT,
    source_line_number  INTEGER,
    raw_values_json     TEXT,
    source_type         TEXT NOT NULL,
    import_run_id       INTEGER NOT NULL REFERENCES import_runs(import_run_id),
    PRIMARY KEY (race_id, horse_number),
    UNIQUE (race_id, horse_id)
);

CREATE TABLE IF NOT EXISTS results (
    race_id               TEXT NOT NULL,
    horse_number          TEXT NOT NULL,
    finish_position       INTEGER,
    finish_position_raw   TEXT,
    arrival_position_raw  TEXT,
    abnormal_code_raw     TEXT,
    margin_time_raw       TEXT,
    popularity_raw        TEXT,
    run_time_raw          TEXT,
    run_clock_raw         TEXT,
    corner_1_raw          TEXT,
    corner_2_raw          TEXT,
    corner_3_raw          TEXT,
    corner_4_raw          TEXT,
    last_3f_raw           TEXT,
    prize_raw             TEXT,
    win_odds_final_raw    TEXT,
    win_odds_final        REAL,
    pci_raw               TEXT,
    source_type           TEXT NOT NULL,
    import_run_id         INTEGER NOT NULL REFERENCES import_runs(import_run_id),
    PRIMARY KEY (race_id, horse_number),
    FOREIGN KEY (race_id, horse_number) REFERENCES runners(race_id, horse_number)
);

-- 発売中オッズの時点記録（確定オッズは results に保存し、ここには入れない）。追記のみ。
CREATE TABLE IF NOT EXISTS odds_snapshots (
    snapshot_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id                 TEXT NOT NULL,
    bet_type                TEXT NOT NULL,              -- win（単勝）。将来 quinella（馬連）等
    horse_number            TEXT NOT NULL,              -- 単勝は馬番。組合せ式別では1頭目
    selection_2             TEXT NOT NULL DEFAULT '',
    selection_3             TEXT NOT NULL DEFAULT '',
    odds                    REAL,                       -- 数値として使えるオッズ。無投票・取消等は NULL
    odds_low                REAL,
    odds_high               REAL,
    odds_raw                TEXT,                       -- 提供元の原値
    popularity              INTEGER,
    odds_status             TEXT NOT NULL,              -- ok / over_limit / no_votes / cancelled_before_sale / cancelled_after_sale / unknown
    data_kubun              TEXT,                       -- 提供元のデータ区分（O1: 1中間 2前日売最終 3最終 4確定 …）
    official_timestamp      TEXT,                       -- 提供元の発表時刻。無ければNULL（取得時刻で代用しない）
    official_timestamp_raw  TEXT,
    fetched_at              TEXT NOT NULL,              -- このPCで取得した時刻
    source                  TEXT NOT NULL,              -- 例: jvlink:0B31 / jvlink:0B41
    content_hash            TEXT NOT NULL,              -- 同じ内容のスナップショットを重複登録しないための値
    fetch_id                INTEGER REFERENCES jv_fetch_log(fetch_id),
    import_run_id           INTEGER REFERENCES import_runs(import_run_id),
    UNIQUE (race_id, bet_type, horse_number, selection_2, selection_3, source, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_odds_latest ON odds_snapshots(race_id, bet_type, source, fetched_at);

-- JV-Link の取得履歴（成功・該当データなし・エラーを含む）。利用キーは記録しない。
CREATE TABLE IF NOT EXISTS jv_fetch_log (
    fetch_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    api           TEXT NOT NULL,     -- JVRTOpen / JVOpen
    dataspec      TEXT NOT NULL,
    request_key   TEXT NOT NULL,     -- JVRTOpen の key、JVOpen は fromtime
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    return_code   INTEGER,
    status        TEXT NOT NULL,     -- running / ok / no_data / error
    record_count  INTEGER NOT NULL DEFAULT 0,
    saved_count   INTEGER NOT NULL DEFAULT 0,
    message       TEXT
);

-- JV-Data 2.レース詳細（RA）。TARGET CSV 由来の races とは項目の体系が違うため別表にする。
CREATE TABLE IF NOT EXISTS jv_races (
    race_id                  TEXT PRIMARY KEY,   -- 16桁（JV-Data 競走識別情報と同じ並び）
    race_key                 TEXT NOT NULL,      -- JVRTOpen 用 YYYYMMDDJJRR
    race_date                TEXT NOT NULL,
    place_code               TEXT NOT NULL,
    place_name               TEXT,
    kai                      TEXT,
    nichi                    TEXT,
    race_number              TEXT,
    race_name                TEXT,
    race_name_short10        TEXT,
    grade_code               TEXT,
    race_type_code           TEXT,
    condition_code_youngest  TEXT,
    distance_m               INTEGER,
    track_code               TEXT,
    surface                  TEXT,
    course_kubun             TEXT,
    start_time               TEXT,
    registered_count         INTEGER,
    starters_count           INTEGER,
    data_kubun               TEXT NOT NULL,
    record_created_date      TEXT NOT NULL,
    fetched_at               TEXT NOT NULL,
    source                   TEXT NOT NULL,
    fetch_id                 INTEGER REFERENCES jv_fetch_log(fetch_id)
);
CREATE INDEX IF NOT EXISTS idx_jv_races_key ON jv_races(race_key);

-- JV-Data 3.馬毎レース情報（SE）。出走馬名表の時点では馬番が "00" のため血統登録番号をキーにする。
CREATE TABLE IF NOT EXISTS jv_runners (
    race_id              TEXT NOT NULL,
    horse_id             TEXT NOT NULL,      -- 血統登録番号（10桁）
    horse_number         TEXT NOT NULL,
    frame_number         TEXT,
    horse_name           TEXT,
    sex_code             TEXT,
    sex                  TEXT,
    age                  INTEGER,
    affiliation_code     TEXT,
    trainer_code         TEXT,
    trainer_name         TEXT,
    carried_weight       REAL,
    jockey_code          TEXT,
    jockey_name          TEXT,
    body_weight_raw      TEXT,
    weight_change_sign   TEXT,
    weight_change_raw    TEXT,
    abnormal_code        TEXT,
    finish_position_raw  TEXT,
    data_kubun           TEXT NOT NULL,
    record_created_date  TEXT NOT NULL,
    fetched_at           TEXT NOT NULL,
    source               TEXT NOT NULL,
    fetch_id             INTEGER REFERENCES jv_fetch_log(fetch_id),
    PRIMARY KEY (race_id, horse_id)
);
CREATE INDEX IF NOT EXISTS idx_jv_runners_number ON jv_runners(race_id, horse_number);

-- JV-Data 101.馬体重（WH）。発表のたびに追記する。
CREATE TABLE IF NOT EXISTS jv_horse_weights (
    race_id                 TEXT NOT NULL,
    horse_number            TEXT NOT NULL,
    horse_name              TEXT,
    weight_raw              TEXT,
    weight_kg               INTEGER,
    change_sign             TEXT,
    change_raw              TEXT,
    change_kg               INTEGER,
    weight_status           TEXT NOT NULL,
    official_timestamp      TEXT,
    official_timestamp_raw  TEXT NOT NULL,
    fetched_at              TEXT NOT NULL,
    source                  TEXT NOT NULL,
    fetch_id                INTEGER REFERENCES jv_fetch_log(fetch_id),
    UNIQUE (race_id, horse_number, official_timestamp_raw, weight_raw, change_sign, change_raw)
);

-- 保存済みのモデル予測勝率。期待値計算でオッズと結合する（オッズは勝率モデルの入力に使わない）。
CREATE TABLE IF NOT EXISTS win_predictions (
    prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id          TEXT NOT NULL,
    horse_number     TEXT NOT NULL,
    win_probability  REAL NOT NULL CHECK (win_probability >= 0 AND win_probability <= 1),
    model_version    TEXT NOT NULL,
    predicted_at     TEXT NOT NULL,
    UNIQUE (race_id, horse_number, model_version, predicted_at)
);

-- ===== Phase 3A: 過去データ（蓄積系 RACE のセットアップデータ） =====================================
-- 列の判明時点: jv_races / jv_runners は出走前（出馬表）。以下の jv_race_results / jv_runner_results は
-- レース後の確定結果、jv_final_win_odds は確定市場、jv_payout_* は精算。いずれも当該レースの説明変数に使わない
-- （history_schema.py の TABLE_TIMING / COLUMN_TIMING と tests/test_history_audit.py で固定）。

CREATE TABLE IF NOT EXISTS jv_race_results (
    race_id               TEXT PRIMARY KEY,
    starters_count        INTEGER,   -- 出走頭数（取消・除外を除く）
    finishers_count       INTEGER,   -- 入線頭数
    weather_code          TEXT,      -- 天候コード（コード表2011）
    turf_condition_code   TEXT,      -- 芝馬場状態コード（コード表2010）
    dirt_condition_code   TEXT,
    data_kubun            TEXT NOT NULL,
    record_created_date   TEXT NOT NULL,
    fetched_at            TEXT NOT NULL,
    source                TEXT NOT NULL,
    fetch_id              INTEGER
);

CREATE TABLE IF NOT EXISTS jv_runner_results (
    race_id               TEXT NOT NULL,
    horse_id              TEXT NOT NULL,   -- 血統登録番号10桁（文字列）
    horse_number          TEXT NOT NULL,
    abnormal_code         TEXT NOT NULL,   -- 異常区分コード（コード表2101）原値
    arrival_position_raw  TEXT,
    finish_position_raw   TEXT,
    finish_position       INTEGER,         -- 確定着順が1以上のときだけ
    dead_heat_kubun       TEXT,
    dead_heat_count       TEXT,
    run_time_raw          TEXT,
    margin_code           TEXT,
    corner_1_raw          TEXT,
    corner_2_raw          TEXT,
    corner_3_raw          TEXT,
    corner_4_raw          TEXT,
    last_4f_raw           TEXT,
    last_3f_raw           TEXT,
    time_diff_raw         TEXT,
    prize_main_raw        TEXT,
    running_style         TEXT,
    data_kubun            TEXT NOT NULL,
    record_created_date   TEXT NOT NULL,
    fetched_at            TEXT NOT NULL,
    source                TEXT NOT NULL,
    fetch_id              INTEGER,
    PRIMARY KEY (race_id, horse_id)
);
CREATE INDEX IF NOT EXISTS idx_jv_runner_results_number ON jv_runner_results(race_id, horse_number);
CREATE INDEX IF NOT EXISTS idx_jv_runner_results_horse ON jv_runner_results(horse_id);

-- 確定単勝オッズ・人気（SE 項番52・53）。事後比較・精算用で、説明変数ではない。
CREATE TABLE IF NOT EXISTS jv_final_win_odds (
    race_id               TEXT NOT NULL,
    horse_id              TEXT NOT NULL,
    horse_number          TEXT NOT NULL,
    win_odds_raw          TEXT,
    win_odds              REAL,            -- 正の値のときだけ（取消等の初期値 0000 は NULL）
    popularity_raw        TEXT,
    popularity            INTEGER,
    data_kubun            TEXT NOT NULL,
    record_created_date   TEXT NOT NULL,
    fetched_at            TEXT NOT NULL,
    source                TEXT NOT NULL,
    fetch_id              INTEGER,
    PRIMARY KEY (race_id, horse_id)
);

-- 払戻（HR）のレース単位情報。不成立・特払・返還フラグと返還馬番情報を原値で持つ。
CREATE TABLE IF NOT EXISTS jv_payout_races (
    race_id                      TEXT PRIMARY KEY,
    registered_count             INTEGER,
    starters_count               INTEGER,
    not_established_flags_json   TEXT NOT NULL,
    special_payment_flags_json   TEXT NOT NULL,
    refund_flags_json            TEXT NOT NULL,
    refund_horse_flags_raw       TEXT NOT NULL,   -- 馬番01〜28。"1"=発売後取消で返還対象
    refund_frame_flags_raw       TEXT NOT NULL,
    refund_same_frame_flags_raw  TEXT NOT NULL,
    data_kubun                   TEXT NOT NULL,
    record_created_date          TEXT NOT NULL,
    fetched_at                   TEXT NOT NULL,
    source                       TEXT NOT NULL,
    fetch_id                     INTEGER
);

-- 払戻金（100円あたりの金額として提供される値の原値と数値）。今回は単勝（bet_type = win）だけを保存する。
CREATE TABLE IF NOT EXISTS jv_payouts (
    race_id       TEXT NOT NULL,
    bet_type      TEXT NOT NULL,
    selection     TEXT NOT NULL,   -- 単勝は馬番（00: 発売なし・特払・不成立）
    payout_raw    TEXT NOT NULL,
    payout_yen    INTEGER,
    popularity    INTEGER,
    PRIMARY KEY (race_id, bet_type, selection)
);

-- 過去データ取得の進捗（再開地点）。1行 = JVOpen 1回分（開催日の期間）。
CREATE TABLE IF NOT EXISTS history_backfill_chunks (
    chunk_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    dataspec             TEXT NOT NULL,
    option               INTEGER NOT NULL,
    from_date            TEXT NOT NULL,   -- 対象開催日（含む）YYYY-MM-DD
    to_date              TEXT NOT NULL,
    fromtime             TEXT NOT NULL,   -- JVOpen に渡した fromtime（開始-終了）
    status               TEXT NOT NULL,   -- pending / running / interrupted / failed / done
    read_count           INTEGER,
    download_count       INTEGER,
    total_read_kb        INTEGER,
    last_file_timestamp  TEXT,
    files_done           INTEGER NOT NULL DEFAULT 0,
    records_read         INTEGER NOT NULL DEFAULT 0,
    records_saved        INTEGER NOT NULL DEFAULT 0,
    record_errors        INTEGER NOT NULL DEFAULT 0,
    elapsed_seconds      REAL NOT NULL DEFAULT 0,
    started_at           TEXT,
    updated_at           TEXT,
    finished_at          TEXT,
    message              TEXT,
    UNIQUE (dataspec, option, from_date, to_date)
);

-- 読み終えたファイル（再開時に JVSkip する）
CREATE TABLE IF NOT EXISTS history_backfill_files (
    chunk_id       INTEGER NOT NULL REFERENCES history_backfill_chunks(chunk_id),
    filename       TEXT NOT NULL,
    record_type    TEXT,
    records_read   INTEGER NOT NULL,
    records_saved  INTEGER NOT NULL,
    skipped        INTEGER NOT NULL DEFAULT 0,   -- 1: 不要な種別として JVSkip した
    completed_at   TEXT NOT NULL,
    PRIMARY KEY (chunk_id, filename)
);

-- 仕様と合わず保存しなかったレコード（件数と理由。生レコードは保存しない）
CREATE TABLE IF NOT EXISTS history_record_errors (
    error_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id     INTEGER,
    filename     TEXT,
    record_type  TEXT,
    race_id_raw  TEXT,
    message      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jv_races_date ON jv_races(race_date);

CREATE INDEX IF NOT EXISTS idx_races_date ON races(race_date);
CREATE INDEX IF NOT EXISTS idx_runners_horse ON runners(horse_id);

-- ===== 作業A: 当月の結果取込み（蓄積系 RACE 通常データ）と発走前の公式馬場状態（速報 WE） ==============
-- 結果は Phase 3A と同じ jv_race_results 等へ保存する。以下は取込みの進捗（operational）と馬場状態（race_day）。

-- 当月の結果取込み。1行 = 対象月1つ分の JVOpen（RACE option=1、fromtime = 対象月1日000000）。
CREATE TABLE IF NOT EXISTS current_results_imports (
    import_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dataspec             TEXT NOT NULL,
    option               INTEGER NOT NULL,
    month                TEXT NOT NULL,   -- 対象月 YYYY-MM
    fromtime             TEXT NOT NULL,
    status               TEXT NOT NULL,   -- pending / running / interrupted / failed / done
    read_count           INTEGER,
    download_count       INTEGER,
    last_file_timestamp  TEXT,
    files_done           INTEGER NOT NULL DEFAULT 0,
    records_read         INTEGER NOT NULL DEFAULT 0,
    records_saved        INTEGER NOT NULL DEFAULT 0,
    record_errors        INTEGER NOT NULL DEFAULT 0,
    started_at           TEXT,
    updated_at           TEXT,
    finished_at          TEXT,
    message              TEXT,
    UNIQUE (dataspec, option, month)
);

-- 読み終えたファイル（再実行時に JVSkip する）
CREATE TABLE IF NOT EXISTS current_results_files (
    import_id            INTEGER NOT NULL REFERENCES current_results_imports(import_id),
    filename             TEXT NOT NULL,
    record_type          TEXT,
    records_read         INTEGER NOT NULL,
    records_saved        INTEGER NOT NULL,
    unconfirmed_records  INTEGER NOT NULL DEFAULT 0,
    skipped              INTEGER NOT NULL DEFAULT 0,   -- 1: 不要な種別として JVSkip した
    completed_at         TEXT NOT NULL,
    PRIMARY KEY (import_id, filename)
);

-- 確定前のため結果の表に保存しなかったレコード（レース・種別・データ区分ごとの件数。生レコードは保存しない）
CREATE TABLE IF NOT EXISTS current_results_unconfirmed (
    import_id    INTEGER NOT NULL REFERENCES current_results_imports(import_id),
    record_type  TEXT NOT NULL,
    race_id      TEXT NOT NULL,
    data_kubun   TEXT NOT NULL,
    records      INTEGER NOT NULL,
    PRIMARY KEY (import_id, record_type, race_id, data_kubun)
);

-- 仕様と合わず保存しなかったレコード（件数と理由。生レコードは保存しない）
CREATE TABLE IF NOT EXISTS current_results_record_errors (
    error_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    import_id    INTEGER,
    filename     TEXT,
    record_type  TEXT,
    race_id_raw  TEXT,
    message      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

-- JV-Data 102.天候馬場状態（WE）の馬場状態だけ。追記のみ（同じ発表は重複させず、変わったら新しい行）。
-- 天候コードは保存しない。record_sha256 は天候コードの位置（35・38）を '*' に置き換えた生レコード全体の SHA-256。
CREATE TABLE IF NOT EXISTS jv_track_condition_announcements (
    announcement_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    race_date                    TEXT NOT NULL,   -- 開催日 YYYY-MM-DD
    place_code                   TEXT NOT NULL,
    kai                          TEXT NOT NULL,
    nichi                        TEXT NOT NULL,
    surface                      TEXT NOT NULL CHECK (surface IN ('芝', 'ダート')),
    condition_code               TEXT NOT NULL,   -- 1〜4。未発表は ''、不明は原値
    condition_label              TEXT NOT NULL,   -- 良 / 稍重 / 重 / 不良 / 未発表 / 不明
    condition_code_raw           TEXT NOT NULL,
    previous_condition_code_raw  TEXT NOT NULL,   -- 変更前状態情報の馬場状態（原値）
    change_kind                  TEXT NOT NULL,   -- 変更識別 1:天候馬場初期状態 3:馬場状態変更（2:天候変更は保存しない）
    official_timestamp           TEXT,            -- 発表月日時分の ISO 8601（+09:00）。無効なら NULL（取得時刻で代用しない）
    official_timestamp_raw       TEXT NOT NULL,   -- MMDDhhmm
    fetched_at                   TEXT NOT NULL,   -- この発表を初めて受信した時刻（このPC）
    data_kubun                   TEXT NOT NULL,
    record_created_date          TEXT NOT NULL,   -- WE のデータ作成年月日（初めて受信したレコードの値）
    record_sha256                TEXT NOT NULL,
    source                       TEXT NOT NULL,   -- jvlink:0B14
    fetch_id                     INTEGER REFERENCES jv_fetch_log(fetch_id),
    UNIQUE (race_date, place_code, kai, nichi, surface, official_timestamp_raw, change_kind, data_kubun, condition_code_raw)
);
CREATE INDEX IF NOT EXISTS idx_jv_track_condition_lookup
    ON jv_track_condition_announcements(race_date, place_code, surface);

-- 馬場状態の取得1回分（0B14 は取得のたびに前回分を破棄して、その時点に含まれる情報だけを使う仕様のため）
CREATE TABLE IF NOT EXISTS jv_track_condition_fetches (
    fetch_id      INTEGER PRIMARY KEY REFERENCES jv_fetch_log(fetch_id),
    dataspec      TEXT NOT NULL,
    race_date     TEXT NOT NULL,   -- 要求キーの開催日 YYYY-MM-DD
    status        TEXT NOT NULL,   -- ok / no_data
    fetched_at    TEXT NOT NULL,   -- 受信を終えた時刻（このPC）
    we_records    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_jv_track_condition_fetches_date ON jv_track_condition_fetches(race_date);

-- 取得1回に含まれていた発表
CREATE TABLE IF NOT EXISTS jv_track_condition_observations (
    fetch_id         INTEGER NOT NULL REFERENCES jv_track_condition_fetches(fetch_id),
    announcement_id  INTEGER NOT NULL REFERENCES jv_track_condition_announcements(announcement_id),
    PRIMARY KEY (fetch_id, announcement_id)
);

-- Phase 4: 公式レコードをどの取得経路で受け取ったかの履歴（本体の表の source は、内容を変えた経路だけを残す）
-- 本体の表で内容が同じ再取得は source・fetched_at・fetch_id を上書きせず、ここへ経路ごとに記録する。
CREATE TABLE IF NOT EXISTS jv_record_sources (
    table_name           TEXT NOT NULL,     -- jv_races / jv_runners / jv_race_results / jv_runner_results / jv_final_win_odds / jv_payout_races
    row_key              TEXT NOT NULL,     -- 主キーの値を "|" で連結（例: race_id|horse_id）
    source               TEXT NOT NULL,     -- 例: jvlink:RACE:normal / jvlink:RACE
    record_created_date  TEXT NOT NULL,     -- 受け取った公式レコードのデータ作成年月日
    data_kubun           TEXT,
    first_fetched_at     TEXT NOT NULL,
    last_fetched_at      TEXT NOT NULL,
    last_fetch_id        INTEGER,
    times_received       INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (table_name, row_key, source, record_created_date)
);

-- 発走30分前・20分前・10分前の3回だけのオッズ取得と予測（timepoints.py）。10分前の予測を最終予測とする。
-- 実行状態（1レース×1時点で1行）。completed なら同じ時点は二度と実行しない。failed は枠の時間内なら再実行できる。
CREATE TABLE IF NOT EXISTS timepoint_runs (
    race_id            TEXT NOT NULL,
    slot               TEXT NOT NULL CHECK (slot IN ('30', '20', '10', '5')),
    status             TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'missed')),
    post_time          TEXT NOT NULL,     -- 発走予定時刻（JST ISO 8601）
    planned_at         TEXT NOT NULL,     -- 予定時刻（発走の30/20/10分前）
    window_end         TEXT NOT NULL,     -- この枠として取得してよい最後の時刻（次の枠の開始。最後の枠は発走の1分前）
    attempts           INTEGER NOT NULL DEFAULT 0,
    started_at         TEXT,
    finished_at        TEXT,
    odds_acquired_at   TEXT,              -- 実際にオッズを取得した時刻（このPC）
    odds_announced_at  TEXT,              -- 使ったオッズの発表時刻（提供元）
    predicted_at       TEXT,
    model_version      TEXT,
    message            TEXT,
    PRIMARY KEY (race_id, slot)
);

-- 各時点で取得して予測に使った単勝オッズ（1頭1行。追記のみで、更新・削除はトリガーで禁止）
CREATE TABLE IF NOT EXISTS timepoint_odds (
    race_id          TEXT NOT NULL,
    slot             TEXT NOT NULL CHECK (slot IN ('30', '20', '10', '5')),
    horse_number     TEXT NOT NULL,
    odds             REAL,                -- 数値のオッズ（発売前・取消などは NULL。推測で埋めない）
    odds_raw         TEXT,
    odds_status      TEXT NOT NULL,
    popularity       INTEGER,
    data_kubun       TEXT,
    acquired_at      TEXT NOT NULL,       -- 実取得時刻（このPC）
    announced_at     TEXT,                -- 発表時刻（提供元）
    source           TEXT NOT NULL,
    PRIMARY KEY (race_id, slot, horse_number)
);
CREATE TRIGGER IF NOT EXISTS timepoint_odds_no_update BEFORE UPDATE ON timepoint_odds
BEGIN SELECT RAISE(ABORT, 'timepoint_odds は追記のみです（保存済みの時点オッズは変更できません）'); END;
CREATE TRIGGER IF NOT EXISTS timepoint_odds_no_delete BEFORE DELETE ON timepoint_odds
BEGIN SELECT RAISE(ABORT, 'timepoint_odds は追記のみです（保存済みの時点オッズは削除できません）'); END;

-- 各時点の予測スナップショット（画面に出した期待値ランキングそのもの）。slot=10 が最終予測。
-- 追記のみで、更新・削除はトリガーで禁止（発走後に再計算・上書きしない）。
CREATE TABLE IF NOT EXISTS timepoint_predictions (
    prediction_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id                    TEXT NOT NULL,
    race_key                   TEXT NOT NULL,
    race_date                  TEXT NOT NULL,
    place_code                 TEXT NOT NULL,
    place_name                 TEXT,
    race_number                TEXT NOT NULL,
    post_time                  TEXT NOT NULL,
    slot                       TEXT NOT NULL CHECK (slot IN ('30', '20', '10', '5')),
    is_final                   INTEGER NOT NULL CHECK (is_final IN (0, 1)),
    horse_number               TEXT NOT NULL,
    horse_id                   TEXT,
    horse_name                 TEXT,
    win_probability            REAL NOT NULL CHECK (win_probability >= 0 AND win_probability <= 1),  -- AI勝率（レース内合計1）
    raw_win_probability        REAL,
    probability_rank           INTEGER,
    odds_30min                 REAL,
    odds_20min                 REAL,
    odds_10min                 REAL,
    odds_used                  REAL,      -- この時点の期待値に使ったオッズ（= この時点のオッズ）
    odds_change_30_to_20_abs   REAL,
    odds_change_30_to_20_ratio REAL,
    odds_change_20_to_10_abs   REAL,
    odds_change_20_to_10_ratio REAL,
    odds_change_30_to_10_abs   REAL,
    odds_change_30_to_10_ratio REAL,
    expected_value             REAL,      -- AI勝率 × この時点の単勝オッズ（オッズが無ければ NULL）
    expected_value_rank        INTEGER,
    predicted_at               TEXT NOT NULL,
    odds_acquired_at           TEXT,
    odds_announced_at          TEXT,
    prediction_method          TEXT NOT NULL,  -- base_lgbm（オッズを使わない勝率）/ odds_stage（オッズ特徴量の2段目モデル）
    model_version              TEXT NOT NULL,
    model_file                 TEXT,
    model_sha256               TEXT NOT NULL,
    feature_set_version        TEXT NOT NULL,
    training_data_version      TEXT,
    odds_model_version         TEXT,
    history_through            TEXT,
    track_condition_code       TEXT,
    track_condition_source     TEXT,
    UNIQUE (race_id, slot, horse_number)
);
CREATE INDEX IF NOT EXISTS idx_timepoint_predictions_date ON timepoint_predictions(race_date, race_id, slot);
CREATE TRIGGER IF NOT EXISTS timepoint_predictions_no_update BEFORE UPDATE ON timepoint_predictions
BEGIN SELECT RAISE(ABORT, 'timepoint_predictions は追記のみです（保存済みの予測は変更できません）'); END;
CREATE TRIGGER IF NOT EXISTS timepoint_predictions_no_delete BEFORE DELETE ON timepoint_predictions
BEGIN SELECT RAISE(ABORT, 'timepoint_predictions は追記のみです（保存済みの予測は削除できません）'); END;

-- 答え合わせ用（評価専用）: 保存済みの予測に、後から確定した最終オッズと着順を結合する。予測の行は書き換えない
CREATE VIEW IF NOT EXISTS timepoint_prediction_results AS
SELECT tp.*, fo.win_odds AS actual_final_odds, re.finish_position AS actual_finish_position
FROM timepoint_predictions tp
LEFT JOIN jv_runners ru ON ru.race_id = tp.race_id AND ru.horse_number = tp.horse_number
LEFT JOIN jv_final_win_odds fo ON fo.race_id = ru.race_id AND fo.horse_id = ru.horse_id
LEFT JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id;

-- ---- 血統（不変情報。BLOD: SK 産駒マスタ / HN 繁殖馬マスタ / BT 系統情報 / BR 生産者マスタ） ----------------
-- 競走馬マスタ（UM）は賞金・着回数などが書き換わる可変マスタなので**使わない**（過去レースに使うと未来情報になる）
CREATE TABLE IF NOT EXISTS jv_horse_pedigree (
    horse_id             TEXT PRIMARY KEY,  -- 血統登録番号（jv_runners.horse_id と同じ）
    birth_date           TEXT,
    sex_code             TEXT,
    breed_code           TEXT,
    coat_color_code      TEXT,
    import_kubun         TEXT,
    import_year          TEXT,
    breeder_code         TEXT,
    birthplace_name      TEXT,
    sire_id              TEXT,   -- 父（繁殖登録番号）
    dam_id               TEXT,   -- 母
    sire_sire_id         TEXT,
    sire_dam_id          TEXT,
    dam_sire_id          TEXT,   -- 母父（BMS）
    dam_dam_id           TEXT,
    sire_sire_sire_id    TEXT,
    sire_sire_dam_id     TEXT,
    sire_dam_sire_id     TEXT,
    sire_dam_dam_id      TEXT,
    dam_sire_sire_id     TEXT,
    dam_sire_dam_id      TEXT,
    dam_dam_sire_id      TEXT,
    dam_dam_dam_id       TEXT,
    data_kubun           TEXT NOT NULL,
    record_created_date  TEXT NOT NULL,
    fetched_at           TEXT NOT NULL,
    source               TEXT NOT NULL,
    fetch_id             INTEGER REFERENCES jv_fetch_log(fetch_id)
);
CREATE INDEX IF NOT EXISTS idx_jv_horse_pedigree_sire ON jv_horse_pedigree(sire_id);
CREATE INDEX IF NOT EXISTS idx_jv_horse_pedigree_dam_sire ON jv_horse_pedigree(dam_sire_id);

CREATE TABLE IF NOT EXISTS jv_breeding_horses (
    breeding_id          TEXT PRIMARY KEY,  -- 繁殖登録番号
    horse_id             TEXT,              -- 血統登録番号（外国繁殖馬は初期値）
    name                 TEXT,
    name_kana            TEXT,
    name_en              TEXT,
    birth_year           TEXT,
    sex_code             TEXT,
    breed_code           TEXT,
    coat_color_code      TEXT,
    import_kubun         TEXT,
    import_year          TEXT,
    birthplace_name      TEXT,
    sire_breeding_id     TEXT,
    dam_breeding_id      TEXT,
    data_kubun           TEXT NOT NULL,
    record_created_date  TEXT NOT NULL,
    fetched_at           TEXT NOT NULL,
    source               TEXT NOT NULL,
    fetch_id             INTEGER REFERENCES jv_fetch_log(fetch_id)
);
CREATE INDEX IF NOT EXISTS idx_jv_breeding_horses_horse ON jv_breeding_horses(horse_id);

CREATE TABLE IF NOT EXISTS jv_bloodlines (
    breeding_id          TEXT PRIMARY KEY,
    lineage_id           TEXT,              -- 系統ID（2桁ごとに親系統をたどれる）
    lineage_name         TEXT,
    data_kubun           TEXT NOT NULL,
    record_created_date  TEXT NOT NULL,
    fetched_at           TEXT NOT NULL,
    source               TEXT NOT NULL,
    fetch_id             INTEGER REFERENCES jv_fetch_log(fetch_id)
);
CREATE INDEX IF NOT EXISTS idx_jv_bloodlines_lineage ON jv_bloodlines(lineage_id);

CREATE TABLE IF NOT EXISTS jv_breeders (
    breeder_code         TEXT PRIMARY KEY,
    name                 TEXT,
    name_no_corp         TEXT,
    name_en              TEXT,
    address_pref_name    TEXT,
    data_kubun           TEXT NOT NULL,
    record_created_date  TEXT NOT NULL,
    fetched_at           TEXT NOT NULL,
    source               TEXT NOT NULL,
    fetch_id             INTEGER REFERENCES jv_fetch_log(fetch_id)
);

-- ---- 調教（HC 坂路 / WC ウッドチップ）。レースIDを持たないので「馬ID × 調教年月日」がキー --------------------
CREATE TABLE IF NOT EXISTS jv_training_hanro (
    horse_id             TEXT NOT NULL,
    training_date        TEXT NOT NULL,     -- YYYY-MM-DD
    training_time        TEXT NOT NULL,     -- HHMM（同じ日に複数本ある）
    training_center      TEXT,              -- 0:美浦 1:栗東
    total_4f_seconds     REAL,              -- 4ハロン総合タイム（秒）。未設定は NULL
    lap_4f_to_3f_seconds REAL,              -- 4F→3F のラップ
    total_3f_seconds     REAL,
    lap_3f_to_2f_seconds REAL,
    total_2f_seconds     REAL,
    lap_2f_to_1f_seconds REAL,
    total_1f_seconds     REAL,
    short_course         INTEGER,           -- 1: 美浦の600m計測期間（2004-11-29以前）。4F比較に使わない
    data_kubun           TEXT NOT NULL,
    record_created_date  TEXT NOT NULL,
    fetched_at           TEXT NOT NULL,
    source               TEXT NOT NULL,
    fetch_id             INTEGER REFERENCES jv_fetch_log(fetch_id),
    PRIMARY KEY (horse_id, training_date, training_time)
);
CREATE INDEX IF NOT EXISTS idx_jv_training_hanro_date ON jv_training_hanro(training_date);

CREATE TABLE IF NOT EXISTS jv_training_wood (
    horse_id             TEXT NOT NULL,
    training_date        TEXT NOT NULL,
    training_time        TEXT NOT NULL,
    training_center      TEXT,              -- 0:美浦（2000m計測） 1:栗東（1800m計測）
    course               TEXT,              -- コース（A〜E など）
    direction            TEXT,              -- 馬場周り（右・左）
    total_4f_seconds     REAL,
    total_3f_seconds     REAL,
    total_2f_seconds     REAL,
    total_1f_seconds     REAL,
    data_kubun           TEXT NOT NULL,
    record_created_date  TEXT NOT NULL,
    fetched_at           TEXT NOT NULL,
    source               TEXT NOT NULL,
    fetch_id             INTEGER REFERENCES jv_fetch_log(fetch_id),
    PRIMARY KEY (horse_id, training_date, training_time)
);
CREATE INDEX IF NOT EXISTS idx_jv_training_wood_date ON jv_training_wood(training_date);

-- ---- WIN5（重勝式） --------------------------------------------------------------------------------------
-- JV-Data の WF レコード（30.重勝式）から取り込む。対象5レースは発表された時点で分かり、払戻はレース後に入る
CREATE TABLE IF NOT EXISTS jv_win5_events (
    win5_id                TEXT PRIMARY KEY,   -- 開催年月日8桁（WF のキー）
    race_date              TEXT NOT NULL,
    sold_votes_raw         TEXT,               -- 重勝式発売票数
    valid_votes_json       TEXT,               -- 有効票数（5レース分）
    refund_flag            TEXT,
    not_established_flag   TEXT,
    no_hit_flag            TEXT,
    carryover_initial_yen  INTEGER,
    carryover_balance_yen  INTEGER,
    data_kubun             TEXT NOT NULL,
    record_created_date    TEXT NOT NULL,
    fetched_at             TEXT NOT NULL,
    source                 TEXT NOT NULL,
    fetch_id               INTEGER
);
CREATE TABLE IF NOT EXISTS jv_win5_races (
    win5_id      TEXT NOT NULL,
    leg          INTEGER NOT NULL CHECK (leg BETWEEN 1 AND 5),
    race_id      TEXT NOT NULL,
    place_code   TEXT NOT NULL,
    kai          TEXT,
    nichi        TEXT,
    race_number  TEXT NOT NULL,
    PRIMARY KEY (win5_id, leg)
);
CREATE INDEX IF NOT EXISTS idx_jv_win5_races_race ON jv_win5_races(race_id);
CREATE TABLE IF NOT EXISTS jv_win5_payouts (
    win5_id      TEXT NOT NULL,
    combination  TEXT NOT NULL,   -- 組番（5レースの馬番）
    payout_yen   INTEGER,
    hit_votes    INTEGER,
    PRIMARY KEY (win5_id, combination)
);

-- WIN5 の早期予想スナップショット（発走後に書き換えない。追記のみ）
CREATE TABLE IF NOT EXISTS win5_predictions (
    win5_prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    win5_id               TEXT NOT NULL,
    race_date             TEXT NOT NULL,
    predicted_at          TEXT NOT NULL,
    model_version         TEXT NOT NULL,
    model_sha256          TEXT NOT NULL,
    feature_set_version   TEXT NOT NULL,
    confidence_model      TEXT,              -- 自信度の校正（学習年など）
    max_points            INTEGER NOT NULL,  -- 指定した上限点数（8〜100の4点刻み）
    total_points          INTEGER NOT NULL,  -- 実際の点数（各レース採用頭数の積）
    hit_probability       REAL NOT NULL,     -- 推定WIN5的中確率（coverage の積）
    plan_source           TEXT NOT NULL CHECK (plan_source IN ('auto', 'manual')),
    history_through       TEXT,
    note                  TEXT,
    UNIQUE (win5_id, predicted_at, plan_source, max_points)
);
CREATE TABLE IF NOT EXISTS win5_prediction_legs (
    win5_prediction_id  INTEGER NOT NULL REFERENCES win5_predictions(win5_prediction_id),
    leg                 INTEGER NOT NULL CHECK (leg BETWEEN 1 AND 5),
    race_id             TEXT NOT NULL,
    place_name          TEXT,
    race_number         TEXT,
    race_name           TEXT,
    post_time           TEXT,
    runners             INTEGER,
    confidence          INTEGER NOT NULL CHECK (confidence BETWEEN 0 AND 100),
    confidence_label    TEXT NOT NULL,
    top1_probability    REAL,
    coverage            REAL NOT NULL,
    selected_count      INTEGER NOT NULL,
    PRIMARY KEY (win5_prediction_id, leg)
);
CREATE TABLE IF NOT EXISTS win5_prediction_horses (
    win5_prediction_id  INTEGER NOT NULL REFERENCES win5_predictions(win5_prediction_id),
    leg                 INTEGER NOT NULL,
    race_id             TEXT NOT NULL,
    horse_number        TEXT NOT NULL,
    horse_name          TEXT,
    win_probability     REAL NOT NULL,
    probability_rank    INTEGER NOT NULL,
    selected            INTEGER NOT NULL CHECK (selected IN (0, 1)),
    early_odds          REAL,       -- 予測時刻までに取得できていた単勝オッズ（無ければ NULL）
    early_popularity    INTEGER,
    market_probability  REAL,
    ai_market_ratio     REAL,
    expected_value      REAL,       -- 補助表示（買い目の組み立てには使わない）
    PRIMARY KEY (win5_prediction_id, leg, horse_number)
);
CREATE TRIGGER IF NOT EXISTS win5_predictions_no_update BEFORE UPDATE ON win5_predictions
BEGIN SELECT RAISE(ABORT, 'win5_predictions は追記のみです（保存済みの予想は変更できません）'); END;
CREATE TRIGGER IF NOT EXISTS win5_predictions_no_delete BEFORE DELETE ON win5_predictions
BEGIN SELECT RAISE(ABORT, 'win5_predictions は追記のみです（保存済みの予想は削除できません）'); END;
CREATE TRIGGER IF NOT EXISTS win5_prediction_legs_no_update BEFORE UPDATE ON win5_prediction_legs
BEGIN SELECT RAISE(ABORT, 'win5_prediction_legs は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS win5_prediction_legs_no_delete BEFORE DELETE ON win5_prediction_legs
BEGIN SELECT RAISE(ABORT, 'win5_prediction_legs は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS win5_prediction_horses_no_update BEFORE UPDATE ON win5_prediction_horses
BEGIN SELECT RAISE(ABORT, 'win5_prediction_horses は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS win5_prediction_horses_no_delete BEFORE DELETE ON win5_prediction_horses
BEGIN SELECT RAISE(ABORT, 'win5_prediction_horses は追記のみです'); END;

-- WIN5 期待値重視モードの11時前後スナップショット（2026-09-26導入。朝の win5_predictions は変えず、
-- 現在オッズが5レース分揃った時点の買い目を別記録として残す。後から取得したオッズで上書きしない＝追記のみ）
CREATE TABLE IF NOT EXISTS win5_ev_auto_snapshots (
    win5_ev_snapshot_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    win5_id                 TEXT NOT NULL,
    race_date               TEXT NOT NULL,
    based_on_prediction_id  INTEGER NOT NULL REFERENCES win5_predictions(win5_prediction_id),
    ai_predicted_at         TEXT NOT NULL,   -- AI予測時刻（based_on_prediction_id の predicted_at をそのまま複製・表示用）
    odds_acquired_at        TEXT NOT NULL,   -- 5レース全ての現在オッズが揃ったと確認した時刻（11時前後snapshotとして固定）
    decision_confirmed_at   TEXT NOT NULL,   -- このスナップショットを確定・保存した時刻
    method                  TEXT NOT NULL,
    min_coverage            REAL NOT NULL,
    hit_floor_ratio         REAL NOT NULL,
    max_points              INTEGER NOT NULL,
    total_points            INTEGER NOT NULL,
    hit_probability         REAL NOT NULL,
    baseline_hit_probability REAL NOT NULL,
    legs_json               TEXT NOT NULL,   -- [{"leg":1,"race_id":...,"horse_numbers":["03","07"],"coverage":...}, ...]
    note                    TEXT,
    UNIQUE (win5_id, odds_acquired_at)
);
CREATE TRIGGER IF NOT EXISTS win5_ev_auto_snapshots_no_update BEFORE UPDATE ON win5_ev_auto_snapshots
BEGIN SELECT RAISE(ABORT, 'win5_ev_auto_snapshots は追記のみです（11時前後で確定したスナップショットは変更できません）'); END;
CREATE TRIGGER IF NOT EXISTS win5_ev_auto_snapshots_no_delete BEFORE DELETE ON win5_ev_auto_snapshots
BEGIN SELECT RAISE(ABORT, 'win5_ev_auto_snapshots は追記のみです'); END;

-- WIN5 の答え合わせ（評価専用）: 予想の行は変えず、各レースの1着馬と払戻を後から結合する
CREATE VIEW IF NOT EXISTS win5_leg_results AS
SELECT pl.win5_prediction_id, pl.leg, pl.race_id, pl.confidence, pl.confidence_label, pl.coverage, pl.selected_count,
       re.horse_number AS winning_horse_number,
       (SELECT COUNT(*) FROM win5_prediction_horses h
         WHERE h.win5_prediction_id = pl.win5_prediction_id AND h.leg = pl.leg AND h.selected = 1
           AND h.horse_number = re.horse_number) AS winner_selected,
       (SELECT h.probability_rank FROM win5_prediction_horses h
         WHERE h.win5_prediction_id = pl.win5_prediction_id AND h.leg = pl.leg
           AND h.horse_number = re.horse_number) AS winner_ai_rank
FROM win5_prediction_legs pl
LEFT JOIN jv_runner_results re ON re.race_id = pl.race_id AND re.finish_position = 1;

CREATE VIEW IF NOT EXISTS win5_prediction_results AS
SELECT p.*, (SELECT COUNT(*) FROM win5_leg_results r WHERE r.win5_prediction_id = p.win5_prediction_id
              AND r.winning_horse_number IS NOT NULL) AS settled_legs,
       (SELECT COUNT(*) FROM win5_leg_results r WHERE r.win5_prediction_id = p.win5_prediction_id
              AND r.winner_selected = 1) AS hit_legs,
       (SELECT MAX(pw.payout_yen) FROM jv_win5_payouts pw WHERE pw.win5_id = p.win5_id) AS win5_payout_yen
FROM win5_predictions p;

-- 前向き検証用（評価専用）: 保存済みの予測に、後から確定した着順・確定単勝オッズ・単勝払戻を結合する。予測の行は書き換えない
CREATE VIEW IF NOT EXISTS timepoint_results AS
SELECT tp.*, re.finish_position AS actual_finish_position, re.abnormal_code AS actual_abnormal_code,
       fo.win_odds AS actual_final_odds, fo.popularity AS actual_final_popularity,
       pw.payout_yen AS actual_win_payout_yen, (pr.race_id IS NOT NULL) AS result_settled
FROM timepoint_predictions tp
LEFT JOIN jv_runners ru ON ru.race_id = tp.race_id AND ru.horse_number = tp.horse_number
LEFT JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id
LEFT JOIN jv_final_win_odds fo ON fo.race_id = ru.race_id AND fo.horse_id = ru.horse_id
LEFT JOIN jv_payouts pw ON pw.race_id = tp.race_id AND pw.bet_type = 'win' AND pw.selection = tp.horse_number
LEFT JOIN jv_payout_races pr ON pr.race_id = tp.race_id;

-- 時点オッズの横持ち（odds_30min / odds_30min_acquired_at など）
CREATE VIEW IF NOT EXISTS timepoint_odds_wide AS
SELECT race_id, horse_number,
    MAX(CASE WHEN slot = '30' THEN odds END) AS odds_30min,
    MAX(CASE WHEN slot = '30' THEN acquired_at END) AS odds_30min_acquired_at,
    MAX(CASE WHEN slot = '30' THEN announced_at END) AS odds_30min_announced_at,
    MAX(CASE WHEN slot = '20' THEN odds END) AS odds_20min,
    MAX(CASE WHEN slot = '20' THEN acquired_at END) AS odds_20min_acquired_at,
    MAX(CASE WHEN slot = '20' THEN announced_at END) AS odds_20min_announced_at,
    MAX(CASE WHEN slot = '10' THEN odds END) AS odds_10min,
    MAX(CASE WHEN slot = '10' THEN acquired_at END) AS odds_10min_acquired_at,
    MAX(CASE WHEN slot = '10' THEN announced_at END) AS odds_10min_announced_at
FROM timepoint_odds GROUP BY race_id, horse_number;
"""

# 既存の表へ後から追加した列（古いDBには ALTER TABLE ADD COLUMN で足す。既存行は NULL のまま）
ADDED_COLUMNS: dict[str, tuple[tuple[str, str], ...]] = {
    "jv_races": (
        ("race_symbol_code", "TEXT"),
        ("weight_type_code", "TEXT"),
        ("condition_code_2yo", "TEXT"),
        ("condition_code_3yo", "TEXT"),
        ("condition_code_4yo", "TEXT"),
        ("condition_code_5up", "TEXT"),
    ),
    # RA（レース詳細）のラップ関連項目（仕様書 2.レース詳細 項番52〜57）。
    # jv_race_results に足す理由: ラップは馬ごとではなくレース単位の値で、出どころも保存契機も既存の
    # 出走頭数・入線頭数・馬場状態と同じ1本の RA レコード（成績のデータ区分）。別表にすると同じ RA から
    # 2つの表へ書くことになり、重複判定（データ作成年月日の比較）と jv_record_sources の記録も二重になる。
    # jv_races（出馬表＝pre_race）には置かない。ラップは発走後にしか埋まらない結果で、判明時点が違うため。
    "jv_race_results": (
        ("lap_times_raw", "TEXT"),        # 設定されている分のラップタイム原値をカンマ区切り（単位0.1秒）
        ("lap_count", "INTEGER"),         # 上のラップの本数（0 = 設定なし。障害競走・未確定など）
        ("first_3f_raw", "TEXT"),         # 前3ハロンタイム（項番54）原値
        ("first_3f_seconds", "REAL"),     # 同・秒
        ("first_4f_raw", "TEXT"),
        ("first_4f_seconds", "REAL"),
        ("last_3f_raw", "TEXT"),          # 後3ハロンタイム（項番56）＝先頭馬のラップ後半3F合計。SE の馬ごとの上がりとは別
        ("last_3f_seconds", "REAL"),
        ("last_4f_raw", "TEXT"),
        ("last_4f_seconds", "REAL"),
        ("jump_mile_time_raw", "TEXT"),   # 障害マイルタイム（項番53）原値。障害競走のみ設定
    ),
    "jv_runners": (
        ("horse_symbol_code", "TEXT"),
        ("breed_code", "TEXT"),
        ("coat_color_code", "TEXT"),
        ("blinker", "TEXT"),
        ("apprentice_code", "TEXT"),
        ("jockey_code_before", "TEXT"),
    ),
    # Phase 3B: win_probability は表示用勝率p（レース内合計1）。生の確率q・閾値・入力の取得時刻も残す
    "win_predictions": (
        ("raw_win_probability", "REAL"),
        ("horse_id", "TEXT"),
        ("ev_threshold", "REAL"),
        ("input_snapshot_at", "TEXT"),
        ("history_through", "TEXT"),  # 予測に使った過去結果の最終開催日
        ("ev_odds_cap", "REAL"),  # 期待値購入ルールの単勝オッズ上限（上限なし・不採用は NULL）
        ("model_sha256", "TEXT"),  # 予測に使った model.joblib の SHA-256（model_version と合わせてモデルを識別）
        # jv-features-v2（開発中）: 特徴量版と、予測に使った発走前の馬場状態（未発表・未統合は欠損として状態を残す）
        ("feature_set_version", "TEXT"),
        ("track_condition_code", "TEXT"),
        ("track_condition_status", "TEXT"),
        ("track_condition_announced_at", "TEXT"),
        # 馬場状態の情報源と時刻（timed_announcement / initial_undated / missing。初期状態は取得時刻から利用可能）
        ("track_condition_source", "TEXT"),
        ("track_condition_fetched_at", "TEXT"),
        ("track_condition_available_at", "TEXT"),
        ("track_condition_as_of", "TEXT"),
        ("track_condition_initial_used", "INTEGER"),
    ),
    # v4 候補: 10分前の最終オッズ予測と2種類の期待値（既存の行は NULL のまま。スナップショットは追記のみ）
    "timepoint_predictions": (
        ("predicted_final_odds", "REAL"),  # 予測最終単勝オッズ（10分前時点。運用で使う）
        ("ev_current", "REAL"),            # AI勝率 × その時点の単勝オッズ
        ("ev_projected", "REAL"),          # AI勝率 × 予測最終オッズ（あればこれがメインの期待値・順位）
        ("final_odds_model_version", "TEXT"),
        ("win_model_version", "TEXT"),     # 市場補正型の勝率モデル（無ければ NULL = 基本モデルの勝率）
        # v5 候補: 市場の勝率・AI/市場比・保守的な予測最終オッズ（分位点25%）と、それを使った期待値
        ("market_probability", "REAL"),
        ("ai_market_ratio", "REAL"),
        ("predicted_final_odds_conservative", "REAL"),
        ("ev_conservative", "REAL"),
        # v7: 5分前の時点（4時点運用）。10→5分の変化も保存する
        ("odds_5min", "REAL"),
        ("odds_change_10_to_5_abs", "REAL"),
        ("odds_change_10_to_5_ratio", "REAL"),
        # 前向き検証用: EV の種類ごとの順位（保存済みの EV から一意に決まる値。発走後も変えない）
        ("ev_current_rank", "INTEGER"),
        ("ev_projected_rank", "INTEGER"),
        ("ev_conservative_rank", "INTEGER"),
    ),
}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def connect(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        _migrate_phase1_odds_snapshots(conn)
        _migrate_timepoint_slot_five(conn)
        conn.executescript(SCHEMA)
        _add_missing_columns(conn)
        yield conn
    finally:
        conn.close()



# 発走5分前の枠（v7）を保存できるようにする移行。古いDBは slot の CHECK 制約が 30/20/10 のままなので、
# 中身をそのまま移し替えて作り直す（行は1行も変えない。索引・トリガー・UNIQUE 制約も作り直す）。
_SLOT_FIVE_TABLES = ("timepoint_runs", "timepoint_odds", "timepoint_predictions")


def _needs_slot_five(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
    return bool(row) and "'30', '20', '10'" in str(row[0]) and "'5'" not in str(row[0])


def _migrate_timepoint_slot_five(conn: sqlite3.Connection) -> None:
    """slot の CHECK 制約に '5' を足す（既存データはそのまま移す）。"""
    targets = [t for t in _SLOT_FIVE_TABLES if _needs_slot_five(conn, t)]
    if not targets:
        return
    statements = {name: sql for name, sql in conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name IN (?, ?, ?)", _SLOT_FIVE_TABLES)}
    extras = conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE type IN ('index', 'trigger')"
        "   AND tbl_name IN (?, ?, ?) AND sql IS NOT NULL", _SLOT_FIVE_TABLES).fetchall()
    views = conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'view'").fetchall()
    before = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in targets}
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        with conn:
            for name, _sql in views:  # ビューは表を作り直す前に外す（SCHEMA で作り直される）
                conn.execute(f"DROP VIEW IF EXISTS {name}")
            for table in targets:
                columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
                new_sql = statements[table].replace(f"TABLE {table}", f"TABLE {table}__slot5", 1) \
                    .replace("IF NOT EXISTS ", "").replace("'30', '20', '10'", "'30', '20', '10', '5'")
                conn.execute(new_sql)
                names = ", ".join(columns)
                conn.execute(f"INSERT INTO {table}__slot5 ({names}) SELECT {names} FROM {table}")
                conn.execute(f"DROP TABLE {table}")
                conn.execute(f"ALTER TABLE {table}__slot5 RENAME TO {table}")
            for kind, name, tbl_name, sql in extras:  # 索引・トリガーを作り直す
                if tbl_name in targets:
                    conn.execute(f"DROP {kind.upper()} IF EXISTS {name}")
                    conn.execute(sql)
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    after = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in targets}
    if after != before:
        raise RuntimeError(f"5分前の枠への移行で行数が変わりました: {before} → {after}")

# Phase 1 の odds_snapshots の列 → Phase 2 の列（Phase 1 では常に空だったが、行があっても移す）
_PHASE1_ODDS_COLUMN_MAP = (
    ("snapshot_id", "snapshot_id"),
    ("race_id", "race_id"),
    ("bet_type", "bet_type"),
    ("horse_number", "selection_1"),
    ("selection_2", "selection_2"),
    ("selection_3", "selection_3"),
    ("odds", "odds"),
    ("odds_low", "odds_low"),
    ("odds_high", "odds_high"),
    ("odds_status", "COALESCE(source_status, 'unknown')"),
    ("official_timestamp", "observed_at"),
    ("fetched_at", "received_at"),
    ("source", "source_type"),
    ("content_hash", "'phase1:' || snapshot_id"),
    ("import_run_id", "import_run_id"),
)


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, columns in ADDED_COLUMNS.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        missing = [(name, kind) for name, kind in columns if name not in existing]
        if missing:
            with conn:
                for name, kind in missing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")


def _migrate_phase1_odds_snapshots(conn: sqlite3.Connection) -> None:
    """Phase 1 形式（observed_at / received_at / source_type）の odds_snapshots を Phase 2 形式に移す。"""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(odds_snapshots)")}
    if not columns or "official_timestamp" in columns:
        return
    targets = ", ".join(t for t, _ in _PHASE1_ODDS_COLUMN_MAP)
    sources = ", ".join(s for _, s in _PHASE1_ODDS_COLUMN_MAP)
    script = (
        "BEGIN;\nALTER TABLE odds_snapshots RENAME TO odds_snapshots_phase1;\n"
        + SCHEMA
        + f"\nINSERT INTO odds_snapshots ({targets}) SELECT {sources} FROM odds_snapshots_phase1;"
        + "\nDROP TABLE odds_snapshots_phase1;\nCOMMIT;"
    )
    try:
        conn.executescript(script)  # 1トランザクション。途中で失敗したら元に戻す
    except sqlite3.Error:
        conn.rollback()
        raise


def _upsert(conn: sqlite3.Connection, table: str, rows: list[dict[str, object]], keys: tuple[str, ...]) -> None:
    if not rows:
        return
    columns = list(rows[0])
    updates = ", ".join(f"{c} = excluded.{c}" for c in columns if c not in keys)
    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)}) "
        f"ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {updates}"
    )
    conn.executemany(sql, [tuple(r[c] for c in columns) for r in rows])


def save_batch(conn: sqlite3.Connection, batch: SourceBatch) -> int:
    """取込結果を1トランザクションで保存し、import_run_id を返す。失敗時は何も残さない。"""
    started_at = now_iso()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO import_runs (source_type, source_file, source_sha256, header_json, row_count,"
                " race_count, started_at, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'running')",
                (
                    batch.source_type,
                    batch.source_name,
                    batch.source_sha256,
                    json.dumps(batch.header, ensure_ascii=False),
                    len(batch.runners),
                    len(batch.races),
                    started_at,
                ),
            )
            run_id = int(cur.lastrowid or 0)
            common = {"source_type": batch.source_type, "import_run_id": run_id}
            _upsert(conn, "races", [asdict(r) | common for r in batch.races], ("race_id",))
            runner_rows = []
            for r in batch.runners:
                row = {f.name: getattr(r, f.name) for f in fields(RunnerRecord) if f.name != "raw_values"}
                row["raw_values_json"] = json.dumps(r.raw_values, ensure_ascii=False)
                runner_rows.append(row | common)
            _upsert(conn, "runners", runner_rows, ("race_id", "horse_number"))
            _upsert(conn, "results", [asdict(r) | common for r in batch.results], ("race_id", "horse_number"))
            if batch.odds_snapshots:
                snapshot_rows = [asdict(s) | {"source": batch.source_type, "import_run_id": run_id} for s in batch.odds_snapshots]
                insert_odds_snapshots(conn, snapshot_rows)
            conn.execute(
                "UPDATE import_runs SET status = 'success', finished_at = ? WHERE import_run_id = ?",
                (now_iso(), run_id),
            )
        return run_id
    except sqlite3.Error as exc:
        with conn:
            conn.execute(
                "INSERT INTO import_runs (source_type, source_file, source_sha256, started_at, finished_at,"
                " status, message) VALUES (?, ?, ?, ?, ?, 'failed', ?)",
                (batch.source_type, batch.source_name, batch.source_sha256, started_at, now_iso(), str(exc)),
            )
        raise


def insert_odds_snapshots(conn: sqlite3.Connection, rows: list[dict[str, object]]) -> int:
    """odds_snapshots へ追記する。同じ内容（UNIQUE制約）は無視する。追加した行数を返す。"""
    if not rows:
        return 0
    columns = list(rows[0])
    before = conn.total_changes
    conn.executemany(
        f"INSERT OR IGNORE INTO odds_snapshots ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
        [tuple(r[c] for c in columns) for r in rows],
    )
    return conn.total_changes - before


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in ("races", "runners", "results", "odds_snapshots", "import_runs")
    }


# 学習・検査で使う列。results の事後情報も含むため、説明変数への投入は features.py が制限する。
_MODEL_FRAME_SQL = """
SELECT
    ra.race_id, ra.race_date, ra.place_code, ra.race_name, ra.class_code, ra.surface,
    ra.distance_m, ra.field_size,
    ru.horse_number, ru.horse_id, ru.sex, ru.age, ru.carried_weight, ru.jockey_id,
    re.finish_position, re.finish_position_raw, re.abnormal_code_raw, re.last_3f_raw,
    re.win_odds_final_raw, re.win_odds_final
FROM runners ru
JOIN races ra ON ra.race_id = ru.race_id
LEFT JOIN results re ON re.race_id = ru.race_id AND re.horse_number = ru.horse_number
ORDER BY ra.race_date, ra.race_id, ru.horse_number
"""

_TEXT_COLUMNS = (
    "race_id", "race_date", "place_code", "race_name", "class_code", "surface", "horse_number",
    "horse_id", "sex", "jockey_id", "finish_position_raw", "abnormal_code_raw", "last_3f_raw",
    "win_odds_final_raw",
)


def load_model_frame(conn: sqlite3.Connection) -> pd.DataFrame:
    frame = pd.read_sql_query(_MODEL_FRAME_SQL, conn)
    for column in _TEXT_COLUMNS:
        frame[column] = frame[column].astype("object")
    return frame
