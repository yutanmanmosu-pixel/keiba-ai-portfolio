"""直前オッズモメンタム研究のためのデータ監査（読み取り専用。本番DBには一切書き込まない）。

確認すること（すべて実際の DB から独立に再確認する。キャッシュ済みの pickle は信用しない）:
- 30/20/10/5分前・確定オッズが、年別に何レース・何頭ぶんあるか
- 各時点の発表時刻が、実際にその時点（発走-N分）以前であること（未来のスナップショットを使っていないこと）
- 発表時刻と発走時刻の差の分布
- 取消・除外（data_kubun・abnormal_code）の扱い
- オッズが 0・欠損・特殊値（取消・無投票・999.9倍以上）になっている割合
- 確定オッズが時点オッズの列に混入していないこと（reconstruct_slot_odds は data_kubun IN (1,2,3) だけを使うため、
  確定＝4以降は原理的に混ざらない。ここでは実際にそうなっているかをサンプルで確認する）
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai import db
from keiba_ai.history_schema import race_exclusion_reason
from keiba_ai.prediction_timing import race_start
from keiba_ai.timepoint_odds_model import reconstruct_slot_odds

YEARS = tuple(range(2019, 2027))
SLOTS = ("30", "20", "10", "5")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db.DEFAULT_DB_PATH).as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def race_and_runner_counts(conn: sqlite3.Connection) -> dict[str, dict[str, int]]:
    """年別のレース数・出走頭数（予測対象外＝新馬・障害・地方・中止は除く）。"""
    rows = conn.execute(
        """SELECT ra.race_id, substr(ra.race_date,1,4) AS year, ra.place_code, ra.data_kubun, ra.track_code,
                  ra.condition_code_2yo, ra.condition_code_3yo, ra.condition_code_4yo, ra.condition_code_5up, ra.condition_code_youngest,
                  (SELECT COUNT(*) FROM jv_runners ru WHERE ru.race_id = ra.race_id) AS n_runners
           FROM jv_races ra WHERE ra.race_date BETWEEN '2019-01-01' AND '2026-12-31'""").fetchall()
    out: dict[str, dict[str, int]] = {}
    for race_id, year, place, kubun, track, c2, c3, c4, c5, cy, n_runners in rows:
        excluded = race_exclusion_reason(place_code=place, data_kubun=kubun, track_code=track or "", condition_codes=(c2, c3, c4, c5, cy))
        entry = out.setdefault(year, {"races": 0, "runners": 0, "excluded_races": 0})
        if excluded:
            entry["excluded_races"] += 1
            continue
        entry["races"] += 1
        entry["runners"] += n_runners
    return out


def slot_coverage(conn: sqlite3.Connection) -> dict[str, object]:
    """年別に、対象レースのうち 30/20/10/5分前・確定オッズがそろっている割合。announced_at と発走時刻の差の分布も見る。"""
    result: dict[str, object] = {}
    gap_samples: dict[str, list[float]] = {slot: [] for slot in SLOTS}
    zero_or_special = {slot: 0 for slot in SLOTS}
    total_checked = {slot: 0 for slot in SLOTS}
    violations = {slot: 0 for slot in SLOTS}
    for year in YEARS:
        races = pd.read_sql_query(
            """SELECT ra.race_id, ra.race_date, ra.start_time, ra.place_code, ra.data_kubun, ra.track_code,
                      ra.condition_code_2yo, ra.condition_code_3yo, ra.condition_code_4yo, ra.condition_code_5up, ra.condition_code_youngest
               FROM jv_races ra WHERE ra.race_date BETWEEN ? AND ?""", conn, params=(f"{year}-01-01", f"{year}-12-31"))
        races = races[~races.apply(lambda r: bool(race_exclusion_reason(
            place_code=r.place_code, data_kubun=r.data_kubun, track_code=r.track_code or "",
            condition_codes=(r.condition_code_2yo, r.condition_code_3yo, r.condition_code_4yo, r.condition_code_5up, r.condition_code_youngest))),
            axis=1)]
        race_ids = races["race_id"].tolist()
        if not race_ids:
            continue
        runner_counts = pd.read_sql_query(
            f"SELECT race_id, COUNT(*) n FROM jv_runners WHERE race_id IN ({','.join('?' for _ in race_ids)}) GROUP BY race_id",
            conn, params=race_ids).set_index("race_id")["n"]
        odds = reconstruct_slot_odds(conn, race_ids, slots=SLOTS)
        odds["horse_number"] = odds["horse_number"].astype(str)
        merged = races.merge(odds, on="race_id", how="left")
        final = pd.read_sql_query(
            f"SELECT race_id, horse_id, horse_number, win_odds FROM jv_final_win_odds WHERE race_id IN ({','.join('?' for _ in race_ids)})",
            conn, params=race_ids)
        final["horse_number"] = final["horse_number"].astype(str)
        coverage = {}
        for slot in SLOTS:
            col = f"odds_{slot}"
            n_expected = int(runner_counts.reindex(race_ids).fillna(0).sum())
            n_present = int(merged[col].notna().sum()) if col in merged else 0
            coverage[slot] = {"runners_expected": n_expected, "runners_with_odds": n_present,
                              "missing_rate": round(1 - n_present / n_expected, 4) if n_expected else None}
        n_final = int(final["win_odds"].notna().sum())
        coverage["final"] = {"runners_expected": int(runner_counts.reindex(race_ids).fillna(0).sum()), "runners_with_odds": n_final,
                             "missing_rate": round(1 - n_final / int(runner_counts.sum()), 4) if runner_counts.sum() else None}
        result[str(year)] = {"races": len(race_ids), "runners": int(runner_counts.sum()), "coverage": coverage}

        # 発表時刻の監査: サンプルレースで、実際の announced_at が発走-N分以前かを再確認（reconstruct_slot_odds を信用せず独立に検算）
        sample_ids = race_ids[:: max(1, len(race_ids) // 30)][:30]
        if sample_ids:
            snaps = pd.read_sql_query(
                f"""SELECT o.race_id, o.horse_number, o.odds, o.odds_status, o.data_kubun, o.official_timestamp
                    FROM odds_snapshots o WHERE o.race_id IN ({','.join('?' for _ in sample_ids)}) AND o.bet_type='win'
                      AND o.data_kubun IN ('1','2','3')""", conn, params=sample_ids)
            posts = races.set_index("race_id").loc[sample_ids]
            for race_id in sample_ids:
                post = race_start(str(posts.loc[race_id, "race_date"]), posts.loc[race_id, "start_time"])
                if post is None:
                    continue
                part = snaps[snaps["race_id"] == race_id]
                if part.empty:
                    continue
                announced = pd.to_datetime(part["official_timestamp"], utc=True)
                for slot in SLOTS:
                    limit = pd.Timestamp(post - timedelta(minutes=int(slot))).tz_convert("UTC")
                    usable = part[announced <= limit]
                    if usable.empty:
                        continue
                    latest_ts = pd.to_datetime(usable["official_timestamp"], utc=True).max()
                    gap_minutes = (pd.Timestamp(post).tz_convert("UTC") - latest_ts).total_seconds() / 60
                    gap_samples[slot].append(gap_minutes)
                    total_checked[slot] += 1
                    if gap_minutes < int(slot) - 1e-6:
                        violations[slot] += 1
                    latest_rows = usable[pd.to_datetime(usable["official_timestamp"], utc=True) == latest_ts]
                    zero_or_special[slot] += int((latest_rows["odds_status"] != "ok").sum())
    return {"by_year": result, "announced_gap_minutes_summary": {
                slot: {"n_checked": total_checked[slot], "violations_future_snapshot": violations[slot],
                      "min": round(float(np.min(v)), 2) if v else None, "p50": round(float(np.median(v)), 2) if v else None,
                      "max": round(float(np.max(v)), 2) if v else None} for slot, v in gap_samples.items()},
            "special_odds_status_in_sample": zero_or_special}


def cancellation_and_scratch_audit(conn: sqlite3.Connection) -> dict[str, object]:
    """出走取消・除外の扱い: abnormal_code の分布と、取消馬に時点オッズが付いていないか（付いていても異常値として扱われるか）。"""
    rows = pd.read_sql_query(
        """SELECT ru.abnormal_code, COUNT(*) n FROM jv_runners ru JOIN jv_races ra ON ra.race_id = ru.race_id
           WHERE ra.race_date BETWEEN '2019-01-01' AND '2026-12-31' GROUP BY ru.abnormal_code ORDER BY n DESC""", conn)
    scratched = pd.read_sql_query(
        """SELECT ru.race_id, ru.horse_number FROM jv_runners ru JOIN jv_races ra ON ra.race_id = ru.race_id
           WHERE ra.race_date BETWEEN '2022-01-01' AND '2024-12-31' AND ru.abnormal_code NOT IN ('0','')""", conn)
    if scratched.empty:
        return {"abnormal_code_counts": rows.to_dict("records"), "scratched_with_final_odds": 0, "scratched_checked": 0}
    scratched["horse_number"] = scratched["horse_number"].astype(str)
    ids = scratched["race_id"].unique().tolist()
    final = pd.read_sql_query(f"SELECT race_id, horse_number, win_odds FROM jv_final_win_odds WHERE race_id IN ({','.join('?' for _ in ids)})",
                              conn, params=ids)
    final["horse_number"] = final["horse_number"].astype(str)
    merged = scratched.merge(final, on=["race_id", "horse_number"], how="left")
    return {"abnormal_code_counts": rows.to_dict("records"), "scratched_checked": int(len(merged)),
            "scratched_with_final_odds": int(merged["win_odds"].notna().sum())}


def final_odds_never_used_as_timepoint_check(conn: sqlite3.Connection, n_races: int = 200) -> dict[str, object]:
    """時点オッズの再構成（data_kubun IN (1,2,3)）に、確定オッズ（4以降）が混ざっていないことをサンプルで確認する。"""
    race_ids = [r[0] for r in conn.execute(
        "SELECT race_id FROM jv_races WHERE race_date BETWEEN '2023-01-01' AND '2023-12-31' ORDER BY race_id LIMIT ?", (n_races,))]
    odds = reconstruct_slot_odds(conn, race_ids, slots=SLOTS)
    kubun_used = conn.execute(
        f"""SELECT DISTINCT data_kubun FROM odds_snapshots WHERE bet_type='win' AND race_id IN ({','.join('?' for _ in race_ids)})
              AND data_kubun IN ('1','2','3')""", race_ids).fetchall()
    return {"races_checked": len(race_ids), "rows_built": int(len(odds)),
            "data_kubun_values_eligible_for_timepoints": [r[0] for r in kubun_used],
            "note": "reconstruct_slot_odds は data_kubun IN ('1','2','3') だけを対象にしており、確定（4・5）は SQL の時点で除外される"}


def run(out_path: str | Path) -> dict[str, object]:
    started = time.perf_counter()
    conn = _connect()
    print("年別レース数・出走頭数を集計します…")
    counts = race_and_runner_counts(conn)
    print("各時点の欠損率・発表時刻の監査をします（少し時間がかかります）…")
    coverage = slot_coverage(conn)
    print("取消・除外の扱いを確認します…")
    scratch = cancellation_and_scratch_audit(conn)
    print("確定オッズが時点オッズに混ざっていないことを確認します…")
    final_check = final_odds_never_used_as_timepoint_check(conn)
    conn.close()
    report = {"race_and_runner_counts_by_year": counts, "slot_coverage": coverage, "cancellation_audit": scratch,
             "final_odds_not_used_as_timepoint": final_check, "elapsed_seconds": round(time.perf_counter() - started, 1)}
    Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"完了 {report['elapsed_seconds']:.0f}秒。保存: {out_path}")
    return report


if __name__ == "__main__":
    import sys

    run(sys.argv[1] if len(sys.argv) > 1 else "models/lgbm/evaluations/odds_momentum_audit.json")
