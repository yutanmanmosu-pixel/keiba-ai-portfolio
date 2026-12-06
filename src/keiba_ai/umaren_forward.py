"""馬連の前向き記録（forward test）。**購入対象ではない。5分前時点の予測を凍結して保存するだけ。**

作りの約束:
- 単勝の本番（run-timepoints・v8・公開UI・WIN5）には触れない。別プロセスで動き、読むのは本番DBの
  timepoint_runs / timepoint_predictions（5分前の単勝予測）だけ。書くのは新しい umaren_* テーブルだけ。
- 追記のみ。umaren_* の予測・結果テーブルは UPDATE / DELETE をトリガーで禁止する。保存済みの行は書き換えない。
- 結果（的中・確定オッズ・払戻）は別テーブル（umaren_final_odds / umaren_payouts / umaren_settlements）に後から入れ、
  view `umaren_prediction_results` で結合する。予測の行には結果を入れない。
- 予測の入力は「発走5分前まで」の情報だけ: 5分前の単勝予測（run-timepoints が保存したもの）と、
  発表時刻 <= 発走 - 5分 の馬連オッズ（0B42 の時系列から選ぶ。取得が数十秒遅れても未来のオッズは選ばない）。
  さらに、発走時刻を過ぎていたら保存しない（prediction_timestamp < 発走 を強制）。
- JV-Link: 予測が必要なレースがあるときだけ短く開いて閉じる（run-timepoints と同じやり方）。3プロセス同時読みで
  エラー 0 を確認済み。失敗しても再試行するだけで、run-timepoints には影響しない。

取消の扱い（明示）:
- 凍結前の取消: 5分前の単勝予測に居ない馬、または馬連オッズが特殊値（取消・無投票）の組は、対象の組から外す。
  市場確率は残った組で正規化する。組が完全（頭数の組合せ数と一致）でなければ complete = 0 と記録する。
- 凍結後の取消（発売後取消）: 保存済みの行は書き換えない。結果側の払戻レコード（HR）の返還馬番から、view で
  refunded = 1 になり、returned_yen は 100（返還）になる。確率の再正規化は行に入れない（後から解析する側で、
  refunded を含むレースを除外するか別扱いにする。研究では同様のレースを除外している）。
"""
from __future__ import annotations

import argparse
import math
import sqlite3
import time
from datetime import datetime, timedelta
from itertools import combinations

import numpy as np
import pandas as pd

from keiba_ai import db
from keiba_ai.expected_value import JST
from keiba_ai.prediction_timing import race_start
from keiba_ai.umaren_data import OddsQuinella, parse_hr_quinella, parse_o2, select_final_record, select_slot_records
from keiba_ai.umaren_forward_b import MODEL_VERSION_B, compute_rows_b, load_win_market

SLOT = "5"
MODEL_VERSION = "umaren-pl-v8adj-g080-v1"
DATA_VERSION = "umaren-o2-0B42-v1"
PL_GAMMA = 0.80  # 2025年（tune 年）の単勝5分前補正勝率で決めた値。研究の2026年評価と同じ
UNCERTAINTY_METHOD = "seed_spread_proxy_v1"
# 単勝5分前モデルの seed 5本のばらつきから作った、確率の不確実性の代理: std/p = exp(A + B ln p)（2025年で決定。2021〜2025年で安定）
UNC_A, UNC_B = -3.424, -0.081
START_BEFORE_POST = timedelta(minutes=5)     # この時刻から準備を始める
DEADLINE_BEFORE_POST = timedelta(seconds=30)  # これを過ぎたら保存しない（発走の30秒前）
POLL_SECONDS = 5.0
MIN_AVAILABLE_MB = 2500        # 空きメモリがこれを下回ったら馬連側を止める（単勝 v8 の run-timepoints を最優先）
SLOW_RACE_SECONDS = 20.0       # 1レースの記録がこれより遅いときは警告を残す
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000   # Windows の BELOW_NORMAL_PRIORITY_CLASS
NEW_COLUMNS = {"predicted_final_odds": "REAL", "ev_projected": "REAL", "ev_lower_projected": "REAL",
               "shrink_lambda": "REAL", "odds_model_version": "TEXT"}   # B（λ補正＋M3）だけが入れる。A の行は NULL のまま

SCHEMA = """
-- 馬連の5分前予測（凍結）。1行 = 1組。追記のみ。購入対象ではない。
CREATE TABLE IF NOT EXISTS umaren_predictions (
    prediction_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id               TEXT NOT NULL,
    race_date             TEXT NOT NULL,
    post_time             TEXT NOT NULL,
    slot                  TEXT NOT NULL CHECK (slot IN ('5')),
    horse_a               TEXT NOT NULL,          -- 馬番（2桁）。horse_a < horse_b（順不同なので小さい方を先に）
    horse_b               TEXT NOT NULL CHECK (horse_a < horse_b),
    pair_probability      REAL NOT NULL CHECK (pair_probability > 0 AND pair_probability <= 1),   -- レース内の合計は1
    market_probability    REAL NOT NULL CHECK (market_probability > 0 AND market_probability <= 1),-- 1/オッズをレース内で正規化
    edge                  REAL NOT NULL,          -- ln(pair_probability / market_probability)
    current_umaren_odds   REAL NOT NULL,          -- 発表時刻 <= 発走 - 5分 の馬連オッズ
    ev_current            REAL NOT NULL,          -- pair_probability × current_umaren_odds
    p_std                 REAL,                   -- 不確実性の代理（seed のばらつき由来。モデル誤差は含まない）
    p_lower               REAL,                   -- max(p - p_std, 0)
    ev_lower              REAL,                   -- p_lower × current_umaren_odds
    uncertainty_method    TEXT,
    ev_rank               INTEGER NOT NULL,       -- レース内の ev_current の順位（1が最大）
    probability_rank      INTEGER NOT NULL,
    n_horses              INTEGER NOT NULL,
    n_pairs               INTEGER NOT NULL,
    complete              INTEGER NOT NULL CHECK (complete IN (0, 1)),   -- 組の数が頭数の組合せ数と一致したか
    pl_gamma              REAL NOT NULL,
    win_model_version     TEXT NOT NULL,          -- 入力にした単勝5分前予測のモデル
    win_predicted_at      TEXT NOT NULL,
    odds_announced_at     TEXT NOT NULL,          -- 馬連オッズの発表時刻（提供元）
    odds_source           TEXT NOT NULL,          -- jvlink:0B42
    prediction_timestamp  TEXT NOT NULL,          -- この行を計算した時刻（このPC）。発走より前でなければ保存しない
    model_version         TEXT NOT NULL,
    data_version          TEXT NOT NULL,
    UNIQUE (race_id, slot, model_version, horse_a, horse_b)
);
CREATE INDEX IF NOT EXISTS idx_umaren_predictions_date ON umaren_predictions(race_date, race_id);
CREATE TRIGGER IF NOT EXISTS umaren_predictions_no_update BEFORE UPDATE ON umaren_predictions
BEGIN SELECT RAISE(ABORT, 'umaren_predictions は追記のみです（保存済みの予測は変更できません）'); END;
CREATE TRIGGER IF NOT EXISTS umaren_predictions_no_delete BEFORE DELETE ON umaren_predictions
BEGIN SELECT RAISE(ABORT, 'umaren_predictions は追記のみです（保存済みの予測は削除できません）'); END;

-- 記録の試行ログ（成功・見送り・失敗の理由）。追記のみ
CREATE TABLE IF NOT EXISTS umaren_forward_runs (
    run_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id           TEXT NOT NULL,
    slot              TEXT NOT NULL,
    attempted_at      TEXT NOT NULL,
    status            TEXT NOT NULL,      -- recorded / skipped / failed
    reason            TEXT,
    n_pairs           INTEGER,
    complete          INTEGER,
    odds_announced_at TEXT,
    model_version     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_umaren_runs_race ON umaren_forward_runs(race_id, slot, status);
CREATE TRIGGER IF NOT EXISTS umaren_forward_runs_no_update BEFORE UPDATE ON umaren_forward_runs
BEGIN SELECT RAISE(ABORT, 'umaren_forward_runs は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umaren_forward_runs_no_delete BEFORE DELETE ON umaren_forward_runs
BEGIN SELECT RAISE(ABORT, 'umaren_forward_runs は追記のみです'); END;

-- 結果側（予測とは別。後から入れる）: 確定馬連オッズ（全組）・払戻（的中組）・精算済みの印
CREATE TABLE IF NOT EXISTS umaren_final_odds (
    race_id      TEXT NOT NULL,
    horse_a      TEXT NOT NULL,
    horse_b      TEXT NOT NULL,
    final_odds   REAL,
    popularity   INTEGER,
    announced_at TEXT,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (race_id, horse_a, horse_b)
);
CREATE TABLE IF NOT EXISTS umaren_payouts (
    race_id      TEXT NOT NULL,
    kumi         TEXT NOT NULL,           -- 馬番2桁+馬番2桁
    payout_yen   INTEGER,                 -- 100円あたり
    popularity   INTEGER,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (race_id, kumi)
);
CREATE TABLE IF NOT EXISTS umaren_settlements (
    race_id                TEXT PRIMARY KEY,
    settled_at             TEXT NOT NULL,
    payout_rows            INTEGER NOT NULL,
    final_odds_rows        INTEGER NOT NULL,
    refund_horse_flags_raw TEXT,          -- 払戻レコードの返還馬番情報（馬番01〜28。"1"=発売後取消で返還）
    hr_data_kubun          TEXT
);
CREATE TRIGGER IF NOT EXISTS umaren_final_odds_no_update BEFORE UPDATE ON umaren_final_odds
BEGIN SELECT RAISE(ABORT, 'umaren_final_odds は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umaren_final_odds_no_delete BEFORE DELETE ON umaren_final_odds
BEGIN SELECT RAISE(ABORT, 'umaren_final_odds は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umaren_payouts_no_update BEFORE UPDATE ON umaren_payouts
BEGIN SELECT RAISE(ABORT, 'umaren_payouts は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umaren_payouts_no_delete BEFORE DELETE ON umaren_payouts
BEGIN SELECT RAISE(ABORT, 'umaren_payouts は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umaren_settlements_no_update BEFORE UPDATE ON umaren_settlements
BEGIN SELECT RAISE(ABORT, 'umaren_settlements は追記のみです'); END;
CREATE TRIGGER IF NOT EXISTS umaren_settlements_no_delete BEFORE DELETE ON umaren_settlements
BEGIN SELECT RAISE(ABORT, 'umaren_settlements は追記のみです'); END;

-- 答え合わせ用（評価専用）: 保存済みの予測に、後から確定した結果を結合する。予測の行は書き換えない。
-- hit / payout_yen は精算済みのレースだけ値が入る（未精算は NULL）。refunded = 凍結後の取消（返還）
DROP VIEW IF EXISTS umaren_prediction_results;
CREATE VIEW umaren_prediction_results AS
SELECT p.*,
       fo.final_odds AS final_umaren_odds,
       fo.popularity AS final_popularity,
       st.settled_at,
       CASE WHEN st.race_id IS NULL THEN NULL WHEN pay.kumi IS NOT NULL THEN 1 ELSE 0 END AS hit,
       CASE WHEN st.race_id IS NULL THEN NULL WHEN pay.kumi IS NOT NULL THEN pay.payout_yen ELSE 0 END AS payout_yen,
       CASE WHEN st.race_id IS NULL THEN NULL
            WHEN substr(COALESCE(st.refund_horse_flags_raw, ''), CAST(p.horse_a AS INTEGER), 1) = '1'
              OR substr(COALESCE(st.refund_horse_flags_raw, ''), CAST(p.horse_b AS INTEGER), 1) = '1' THEN 1 ELSE 0 END AS refunded,
       CASE WHEN st.race_id IS NULL THEN NULL
            WHEN substr(COALESCE(st.refund_horse_flags_raw, ''), CAST(p.horse_a AS INTEGER), 1) = '1'
              OR substr(COALESCE(st.refund_horse_flags_raw, ''), CAST(p.horse_b AS INTEGER), 1) = '1' THEN 100
            WHEN pay.kumi IS NOT NULL THEN pay.payout_yen ELSE 0 END AS returned_yen
FROM umaren_predictions p
LEFT JOIN umaren_settlements st ON st.race_id = p.race_id
LEFT JOIN umaren_payouts pay ON pay.race_id = p.race_id AND pay.kumi = p.horse_a || p.horse_b
LEFT JOIN umaren_final_odds fo ON fo.race_id = p.race_id AND fo.horse_a = p.horse_a AND fo.horse_b = p.horse_b;
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    """テーブル・トリガー・view を作る。B（λ補正＋M3）用の列は、あとから NULL 可で足す（既存の行は変わらない）。"""
    conn.executescript(SCHEMA)
    have = {row[1] for row in conn.execute("PRAGMA table_info(umaren_predictions)")}
    for name, kind in NEW_COLUMNS.items():
        if name not in have:
            conn.execute(f"ALTER TABLE umaren_predictions ADD COLUMN {name} {kind}")
    conn.executescript(SCHEMA[SCHEMA.index("DROP VIEW IF EXISTS"):])      # view を作り直す（p.* に新しい列を含める）


# ---------------------------------------------------------------------------------------------------------
# 予測（純粋な計算。DB にも JV-Link にも触れない）
# ---------------------------------------------------------------------------------------------------------


def plackett_luce_pairs(p: dict[str, float], gamma: float = PL_GAMMA) -> dict[tuple[str, str], float]:
    """P(A→B)+P(B→A)。2着以降の選ばれやすさを p^γ にする（Henery型）。全組の合計は1。"""
    names = sorted(p)
    q = np.array([p[n] for n in names], dtype=float)
    q = q / q.sum()
    g = q ** gamma
    total = g.sum()
    out: dict[tuple[str, str], float] = {}
    for i, j in combinations(range(len(names)), 2):
        out[(names[i], names[j])] = q[i] * g[j] / max(total - g[i], 1e-12) + q[j] * g[i] / max(total - g[j], 1e-12)
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def compute_race_rows(win_probs: dict[str, float], record: OddsQuinella) -> tuple[list[dict], str | None]:
    """5分前の単勝勝率 + 馬連オッズ（1回分）→ 組ごとの行。作れなければ (空, 理由)。"""
    if len(win_probs) < 2:
        return [], "win_horses_lt_2"
    probs = plackett_luce_pairs(win_probs)
    valid = {}
    for pair in record.pairs:
        key = (f"{pair.a:02d}", f"{pair.b:02d}")
        if pair.odds is None or pair.odds <= 0 or key not in probs:
            continue                                    # 取消・無投票・単勝予測に居ない馬の組は対象外
        valid[key] = pair.odds
    if not valid:
        return [], "no_valid_pairs"
    n_horses = len(win_probs)
    complete = int(len(valid) == n_horses * (n_horses - 1) // 2)
    p_sub = np.array([probs[k] for k in valid])
    p_sub = p_sub / p_sub.sum()                         # 対象の組の中で合計1にそろえる
    inv = np.array([1.0 / valid[k] for k in valid])
    q = inv / inv.sum()
    odds = np.array([valid[k] for k in valid])
    std = p_sub * np.exp(UNC_A + UNC_B * np.log(p_sub))
    lower = np.clip(p_sub - std, 0.0, None)
    ev = p_sub * odds
    ev_rank = pd.Series(ev).rank(method="first", ascending=False).astype(int).to_numpy()
    p_rank = pd.Series(p_sub).rank(method="first", ascending=False).astype(int).to_numpy()
    rows = []
    for i, (a, b) in enumerate(valid):
        rows.append({"horse_a": a, "horse_b": b, "pair_probability": float(p_sub[i]), "market_probability": float(q[i]),
                     "edge": float(math.log(p_sub[i] / q[i])), "current_umaren_odds": float(odds[i]), "ev_current": float(ev[i]),
                     "p_std": float(std[i]), "p_lower": float(lower[i]), "ev_lower": float(lower[i] * odds[i]),
                     "ev_rank": int(ev_rank[i]), "probability_rank": int(p_rank[i]), "n_horses": n_horses,
                     "n_pairs": len(valid), "complete": complete})
    return rows, None


# ---------------------------------------------------------------------------------------------------------
# 保存（追記のみ）
# ---------------------------------------------------------------------------------------------------------


def _log_run(conn: sqlite3.Connection, race_id: str, status: str, reason: str | None, now: datetime, *, n_pairs: int | None = None,
             complete: int | None = None, announced: str | None = None, model_version: str = MODEL_VERSION) -> None:
    conn.execute("INSERT INTO umaren_forward_runs (race_id, slot, attempted_at, status, reason, n_pairs, complete, odds_announced_at, model_version)"
                 " VALUES (?,?,?,?,?,?,?,?,?)", (race_id, SLOT, now.isoformat(timespec="seconds"), status, reason, n_pairs, complete, announced, model_version))
    conn.commit()


def already_recorded(conn: sqlite3.Connection, race_id: str, model_version: str = MODEL_VERSION) -> bool:
    return conn.execute("SELECT 1 FROM umaren_predictions WHERE race_id=? AND slot=? AND model_version=? LIMIT 1",
                        (race_id, SLOT, model_version)).fetchone() is not None


def load_win_five(conn: sqlite3.Connection, race_id: str) -> tuple[dict[str, float], str, str, str] | None:
    """run-timepoints が保存した5分前の単勝予測（完了したものだけ）。(馬番→勝率, model_version, predicted_at, odds_announced_at)"""
    run = conn.execute("SELECT status, odds_announced_at FROM timepoint_runs WHERE race_id=? AND slot=?", (race_id, SLOT)).fetchone()
    if run is None or run[0] != "completed":
        return None
    rows = conn.execute("SELECT horse_number, win_probability, model_version, predicted_at FROM timepoint_predictions"
                        " WHERE race_id=? AND slot=? ORDER BY prediction_id", (race_id, SLOT)).fetchall()
    if not rows:
        return None
    latest = rows[-1][2]
    picked = [r for r in rows if r[2] == latest]
    return {str(r[0]).zfill(2): float(r[1]) for r in picked}, latest, picked[-1][3], str(run[1] or "")


INSERT_COLUMNS = ("race_id", "race_date", "post_time", "slot", "horse_a", "horse_b", "pair_probability", "market_probability", "edge",
                  "current_umaren_odds", "ev_current", "p_std", "p_lower", "ev_lower", "uncertainty_method", "ev_rank", "probability_rank",
                  "n_horses", "n_pairs", "complete", "pl_gamma", "win_model_version", "win_predicted_at", "odds_announced_at", "odds_source",
                  "prediction_timestamp", "model_version", "data_version", *NEW_COLUMNS)


def _insert_rows(conn: sqlite3.Connection, rows: list[dict], meta: dict) -> None:
    sql = f"INSERT INTO umaren_predictions ({', '.join(INSERT_COLUMNS)}) VALUES ({', '.join('?' * len(INSERT_COLUMNS))})"
    conn.executemany(sql, [tuple({**meta, **r}.get(name) for name in INSERT_COLUMNS) for r in rows])


def freeze_race(conn: sqlite3.Connection, race: dict, records: list[OddsQuinella], *, now: datetime, source: str = "jvlink:0B42",
                variant_b=None, timings: dict | None = None) -> str:  # noqa: ANN001
    """1レースを凍結保存する。返すのは結果（recorded / skipped:理由）。発走以降・既に保存済みなら保存しない。

    variant_b（B: λ補正＋M3）を渡すと、**同じスナップショット・同じ時刻**から A と B を同じトランザクションで保存する。
    A の計算・行は variant_b の有無に関係なく同一。B の計算が失敗しても A は保存する（B の失敗は試行ログに残る）。
    A が凍結済みで B が未記録のレースは、B を後から作らない（同一時刻の比較にならないため）。
    """
    timings = timings if timings is not None else {}
    race_id = race["race_id"]
    post = race_start(race["race_date"], race["start_time"])
    if post is None:
        _log_run(conn, race_id, "skipped", "no_post_time", now)
        return "skipped:no_post_time"
    if now >= post - DEADLINE_BEFORE_POST:
        _log_run(conn, race_id, "skipped", "too_late(発走前の期限を過ぎた)", now)
        return "skipped:too_late"
    a_done = already_recorded(conn, race_id)
    b_done = variant_b is not None and already_recorded(conn, race_id, MODEL_VERSION_B)
    if a_done and (variant_b is None or b_done):
        return "skipped:already_recorded"
    if a_done:
        _log_run(conn, race_id, "skipped", "b_not_added_after_a_was_frozen", now, model_version=MODEL_VERSION_B)
        return "skipped:already_recorded"
    win = load_win_five(conn, race_id)
    if win is None:
        return "waiting:win_prediction"
    win_probs, win_model, win_at, _ = win
    started = time.perf_counter()
    slot_records = select_slot_records(records, post, (30, 20, 10, 5))
    chosen = slot_records.get(5)
    if chosen is None:
        _log_run(conn, race_id, "skipped", "no_odds_announced_before_post_minus_5", now)
        return "skipped:no_odds"
    rows, reason = compute_race_rows(win_probs, chosen)
    timings["compute_a_s"] = round(time.perf_counter() - started, 3)
    if reason:
        _log_run(conn, race_id, "skipped", reason, now)
        return f"skipped:{reason}"
    rows_b = None
    if variant_b is not None and not b_done:
        step = time.perf_counter()
        try:
            rows_b = compute_rows_b(rows, chosen, slot_records, load_win_market(conn, race_id), variant_b)
        except Exception as exc:  # noqa: BLE001  B の失敗で A の記録を止めない
            _log_run(conn, race_id, "failed", f"variant_b_error:{type(exc).__name__}", now, model_version=MODEL_VERSION_B)
        timings["compute_b_s"] = round(time.perf_counter() - step, 3)
    stamp = now.isoformat(timespec="seconds")
    meta = {"race_id": race_id, "race_date": race["race_date"], "post_time": post.isoformat(), "slot": SLOT, "uncertainty_method": UNCERTAINTY_METHOD,
            "pl_gamma": PL_GAMMA, "win_model_version": win_model, "win_predicted_at": win_at, "odds_announced_at": chosen.announced_at,
            "odds_source": source, "prediction_timestamp": stamp, "data_version": DATA_VERSION}
    step = time.perf_counter()
    try:
        with conn:
            _insert_rows(conn, rows, {**meta, "model_version": MODEL_VERSION})
            if rows_b is not None:
                _insert_rows(conn, rows_b, {**meta, "model_version": MODEL_VERSION_B})
    except sqlite3.IntegrityError:
        return "skipped:already_recorded"
    timings["write_s"] = round(time.perf_counter() - step, 3)
    _log_run(conn, race_id, "recorded", None, now, n_pairs=len(rows), complete=rows[0]["complete"], announced=chosen.announced_at)
    if rows_b is not None:
        _log_run(conn, race_id, "recorded", None, now, n_pairs=len(rows_b), complete=rows_b[0]["complete"], announced=chosen.announced_at,
                 model_version=MODEL_VERSION_B)
    return "recorded"


# ---------------------------------------------------------------------------------------------------------
# 計測とメモリガード（単勝 v8 の run-timepoints を最優先にする）
# ---------------------------------------------------------------------------------------------------------


def system_memory_mb() -> tuple[float, float] | None:
    """(空きの物理メモリ MB, 全体 MB)。取れなければ None（ガードは働かない）。"""
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = Status()
        status.dwLength = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullAvailPhys / 1024 / 1024, status.ullTotalPhys / 1024 / 1024
    except Exception:  # noqa: BLE001
        return None


def process_memory_mb() -> tuple[float, float] | None:
    """(このプロセスのピーク MB, いま MB)。"""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters.PeakWorkingSetSize / 1024 / 1024, counters.WorkingSetSize / 1024 / 1024
    except Exception:  # noqa: BLE001
        return None


def lower_process_priority() -> bool:
    """馬連の記録は優先度を下げる（単勝の run-timepoints に CPU を譲る）。成功したら True。

    `argtypes`/`restype` を宣言しないと、`GetCurrentProcess()` が返す擬似ハンドル -1 が 32bit に切り詰められて
    `HANDLE` として渡らず、`SetPriorityClass` が ERROR_INVALID_HANDLE(6) で**黙って失敗する**
    （2026-09-27 の実機で確認。本番が BELOW_NORMAL、馬連が NORMAL という優先度の逆転が起きていた）。
    そのため型を明示し、失敗したかどうかを戻り値で分かるようにする。run-timepoints 自身には使わない
    （本番をこれ以上下げない）。
    """
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        return bool(kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS))
    except Exception:  # noqa: BLE001  Windows以外・権限不足でも記録は続ける
        return False


def write_metric(path, event: dict) -> None:  # noqa: ANN001
    if not path:
        return
    import json
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------------------
# JV-Link（短く開いて閉じる）
# ---------------------------------------------------------------------------------------------------------


def fetch_o2(session, race_key: str, dataspec: str = "0B42") -> list[OddsQuinella]:  # noqa: ANN001
    try:
        opened = session.rt_open(dataspec, race_key)
        return [parse_o2(d) for d in session.records(("O2",))] if opened else []
    finally:
        session.close()


def record_loop(conn: sqlite3.Connection, race_date: str, *, clock=lambda: datetime.now(JST), open_session_fn=None,
                sleep=time.sleep, max_cycles: int | None = None, log=print, variant_b="auto", metrics_path=None,
                min_available_mb: float = MIN_AVAILABLE_MB, memory_probe=system_memory_mb) -> dict[str, int]:  # noqa: ANN001
    """race_date の全対象レースを、発走5分前ごろに1回ずつ凍結する（A と B を同じスナップショットから）。

    run-timepoints とは独立に動き、優先度を下げ、空きメモリが min_available_mb を下回ったら**馬連側だけ**を止める。
    """
    from keiba_ai.timepoints import target_races

    if open_session_fn is None:
        from keiba_ai.jv_commands import open_session as _real_open_session
        from keiba_ai.jvlink_lock import RESEARCH_TIMEOUT_SECONDS

        def open_session_fn() -> object:  # noqa: ANN202  研究系は短いtimeoutで、取れなければ本番を待たせず次周期へ
            return _real_open_session(lock_timeout_seconds=RESEARCH_TIMEOUT_SECONDS, lock_label="umaren_forward")
    from keiba_ai.jvlink_errors import JvLinkError

    if variant_b == "auto":
        try:
            from keiba_ai.umaren_forward_b import DriftModel

            variant_b = DriftModel.load()
        except Exception as exc:  # noqa: BLE001  B のモデルが読めなくても A は記録する
            log(f"B（λ補正＋M3）のモデルを読めませんでした。A だけ記録します: {type(exc).__name__}: {exc}")
            variant_b = None
    lower_process_priority()
    races = [r for r in target_races(conn, race_date).to_dict("records")]
    done: dict[str, str] = {}
    cycles = 0
    paused_cycles = 0
    low_memory_since: datetime | None = None
    while True:
        cycles += 1
        now = clock()
        memory = memory_probe()
        low_memory = memory is not None and memory[0] < min_available_mb
        if low_memory and low_memory_since is None:
            low_memory_since = now
            log(f"[{now:%H:%M:%S}] 空きメモリが {memory[0]:.0f}MB（基準 {min_available_mb:.0f}MB 未満）のため、単勝の run-timepoints を優先し、馬連の新規取得を一時停止します"
                "（発走時刻の期限判定は止めません。メモリが戻れば自動で再開します）。")
            write_metric(metrics_path, {"at": now.isoformat(timespec="seconds"), "event": "paused_low_memory", "avail_mb": round(memory[0])})
        elif not low_memory and low_memory_since is not None:
            paused_seconds = (now - low_memory_since).total_seconds()
            log(f"[{now:%H:%M:%S}] 空きメモリが {memory[0]:.0f}MB に回復したので、馬連の記録を再開します（{paused_seconds:.0f}秒停止していました）。")
            write_metric(metrics_path, {"at": now.isoformat(timespec="seconds"), "event": "resumed_after_low_memory",
                                        "avail_mb": round(memory[0]), "paused_seconds": round(paused_seconds)})
            low_memory_since = None
        if low_memory:
            paused_cycles += 1
        # 発走時刻の期限判定はメモリ状況に関係なく毎周期行う（期限を過ぎたレースを見逃さないため。JV-Linkは開かない）
        pending = []
        for race in races:
            if race["race_id"] in done:
                continue
            post = race_start(race["race_date"], race["start_time"])
            if post is None or now >= post - DEADLINE_BEFORE_POST:
                if post is not None and not already_recorded(conn, race["race_id"]):
                    _log_run(conn, race["race_id"], "skipped", "deadline_passed_without_record", now)
                done[race["race_id"]] = "expired"
                continue
            if low_memory:
                continue  # メモリが厳しい間は新規のJV-Link取得・記録をしない（このレースは次の周期以降に再検討する）
            if now >= post - START_BEFORE_POST and not already_recorded(conn, race["race_id"]) and load_win_five(conn, race["race_id"]):
                pending.append(race)
        if pending:
            try:
                with open_session_fn() as session:
                    for race in pending:
                        began = time.perf_counter()
                        try:
                            records = fetch_o2(session, str(race["race_key"]))
                        except JvLinkError as exc:
                            log(f"[{clock():%H:%M:%S}] {race['race_key']}: JV-Link エラー（次の周期で再試行）: {exc}")
                            continue
                        fetched = time.perf_counter()
                        timings: dict = {}
                        result = freeze_race(conn, race, records, now=clock(), variant_b=variant_b, timings=timings)
                        total = time.perf_counter() - began
                        mem, proc = memory_probe(), process_memory_mb()
                        event = {"at": clock().isoformat(timespec="seconds"), "race_key": race["race_key"], "result": result,
                                 "fetch_s": round(fetched - began, 3), **timings, "total_s": round(total, 3),
                                 "rss_peak_mb": round(proc[0]) if proc else None, "rss_now_mb": round(proc[1]) if proc else None,
                                 "avail_mb": round(mem[0]) if mem else None, "variant_b": variant_b is not None}
                        if total > SLOW_RACE_SECONDS:
                            event["warning"] = "slow"
                        write_metric(metrics_path, event)
                        log(f"[{clock():%H:%M:%S}] {race['race_key']} 5分前の馬連予測: {result}（{total:.2f}秒）")
                        if result == "recorded" or result.startswith("skipped"):
                            done[race["race_id"]] = result
            except JvLinkError as exc:                    # セッションを開けない等。run-timepoints には影響せず、次の周期で再試行
                log(f"[{clock():%H:%M:%S}] JV-Link を開けませんでした（次の周期で再試行）: {exc}")
        if all(r["race_id"] in done for r in races) or (max_cycles and cycles >= max_cycles):
            break
        sleep(POLL_SECONDS)
    counts: dict[str, int] = {}
    for value in done.values():
        counts[value.split(":")[0]] = counts.get(value.split(":")[0], 0) + 1
    if paused_cycles:
        counts["paused_low_memory_cycles"] = paused_cycles
    return counts


# ---------------------------------------------------------------------------------------------------------
# 結果側（後から）
# ---------------------------------------------------------------------------------------------------------


def settle_race(conn: sqlite3.Connection, race_id: str, final_record: OddsQuinella | None, hr_kumi: list[tuple[str, int | None, int | None]],
                refund_flags: str | None, hr_kubun: str | None, now: datetime) -> str:
    """確定オッズ（区分4）と払戻を結果テーブルへ追記する。払戻（HR）が無ければ精算しない（pending）。"""
    if not hr_kumi:
        return "pending:hr_not_available"
    fetched = now.isoformat(timespec="seconds")
    with conn:
        n_final = 0
        if final_record is not None:
            for p in final_record.pairs:
                cur = conn.execute("INSERT OR IGNORE INTO umaren_final_odds VALUES (?,?,?,?,?,?,?)",
                                   (race_id, f"{p.a:02d}", f"{p.b:02d}", p.odds, p.popularity, final_record.announced_at, fetched))
                n_final += cur.rowcount
        n_pay = 0
        for kumi, yen, pop in hr_kumi:
            cur = conn.execute("INSERT OR IGNORE INTO umaren_payouts VALUES (?,?,?,?,?)", (race_id, kumi, yen, pop, fetched))
            n_pay += cur.rowcount
        conn.execute("INSERT OR IGNORE INTO umaren_settlements VALUES (?,?,?,?,?,?)", (race_id, fetched, n_pay, n_final, refund_flags, hr_kubun))
    return "settled"


def settle_date(conn: sqlite3.Connection, race_date: str, *, clock=lambda: datetime.now(JST), open_session_fn=None, log=print) -> dict[str, int]:
    """race_date に予測を保存したレースのうち、未精算のものを精算する（発走後・払戻確定後に実行する）。"""
    from keiba_ai.jvdata import parse_hr
    from keiba_ai.jvlink_errors import JvLinkError

    if open_session_fn is None:
        from keiba_ai.jv_commands import open_session as _real_open_session
        from keiba_ai.jvlink_lock import RESEARCH_TIMEOUT_SECONDS

        def open_session_fn() -> object:  # noqa: ANN202
            return _real_open_session(lock_timeout_seconds=RESEARCH_TIMEOUT_SECONDS, lock_label="umaren_forward.settle")
    rows = conn.execute("SELECT DISTINCT p.race_id, r.race_key FROM umaren_predictions p JOIN jv_races r ON r.race_id = p.race_id"
                        " WHERE p.race_date = ? AND p.race_id NOT IN (SELECT race_id FROM umaren_settlements)", (race_date,)).fetchall()
    counts = {"settled": 0, "pending": 0}
    if not rows:
        return counts
    with open_session_fn() as session:
        for race_id, race_key in rows:
            try:
                final = select_final_record(fetch_o2(session, str(race_key)))
                try:
                    opened = session.rt_open("0B15", str(race_key))
                    hr_records = [d for d in session.records(("HR",))] if opened else []
                finally:
                    session.close()
            except JvLinkError as exc:
                log(f"{race_key}: JV-Link エラー（あとで再試行）: {exc}")
                counts["pending"] += 1
                continue
            kumi, flags, kubun = [], None, None
            if hr_records:
                last = hr_records[-1]
                kumi = parse_hr_quinella(last)
                head = parse_hr(last)
                flags, kubun = head.refund_horse_flags_raw, head.header.data_kubun
            result = settle_race(conn, race_id, final, kumi, flags, kubun, clock())
            counts["settled" if result == "settled" else "pending"] += 1
            log(f"{race_key}: {result}")
    return counts


def status(conn: sqlite3.Connection, race_date: str) -> dict[str, object]:
    recorded = conn.execute("SELECT COUNT(DISTINCT race_id), COUNT(*) FROM umaren_predictions WHERE race_date=?", (race_date,)).fetchone()
    settled = conn.execute("SELECT COUNT(*) FROM umaren_settlements s JOIN umaren_predictions p ON p.race_id = s.race_id"
                           " WHERE p.race_date=? GROUP BY s.race_id", (race_date,)).fetchall()
    skipped = conn.execute("SELECT reason, COUNT(*) FROM umaren_forward_runs r JOIN jv_races j ON j.race_id = r.race_id"
                           " WHERE j.race_date=? AND r.status != 'recorded' GROUP BY reason", (race_date,)).fetchall()
    per_model = conn.execute("SELECT model_version, COUNT(DISTINCT race_id), COUNT(*) FROM umaren_predictions WHERE race_date=? GROUP BY model_version",
                             (race_date,)).fetchall()
    return {"races_recorded": recorded[0], "pair_rows": recorded[1], "races_settled": len(settled), "skipped": dict(skipped),
            "by_model_version": {m: {"races": r, "rows": n} for m, r, n in per_model}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="馬連の前向き記録（購入対象ではない・追記のみ・run-timepoints とは別プロセス）")
    parser.add_argument("--db", default=str(db.DEFAULT_DB_PATH))
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("init", "テーブルとviewを作る（何度実行してもよい）"), ("record", "5分前の予測を凍結保存する（開催日の朝から動かす）"),
                       ("settle", "発走後・払戻確定後に、確定オッズと払戻を結果テーブルへ追記する"), ("status", "記録の状況")):
        p = sub.add_parser(name, help=text)
        if name != "init":
            p.add_argument("--date", required=True, help="YYYYMMDD")
        if name == "record":
            p.add_argument("--no-b", action="store_true", help="B（λ補正＋M3）を記録せず、A だけ記録する")
            p.add_argument("--metrics-log", default="logs/umaren_record_metrics.jsonl", help="処理時間・メモリの計測ログ（JSON Lines）")
            p.add_argument("--min-available-mb", type=float, default=MIN_AVAILABLE_MB, help="空きメモリがこれを下回ったら馬連側を止める")
    args = parser.parse_args(argv)
    with db.connect(args.db) as conn:
        conn.execute("PRAGMA busy_timeout = 30000")
        ensure_schema(conn)
        if args.command == "init":
            print("umaren_predictions / umaren_forward_runs / umaren_final_odds / umaren_payouts / umaren_settlements / view umaren_prediction_results を用意しました。")
            return 0
        day = f"{args.date[:4]}-{args.date[4:6]}-{args.date[6:]}"
        if args.command == "record":
            print(f"馬連の前向き記録を開始します（{day}）。購入対象ではありません。Ctrl+C で止められます。")
            print("結果:", record_loop(conn, day, variant_b=None if args.no_b else "auto", metrics_path=args.metrics_log,
                                        min_available_mb=args.min_available_mb))
        elif args.command == "settle":
            print("結果:", settle_date(conn, day))
        else:
            print(status(conn, day))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
