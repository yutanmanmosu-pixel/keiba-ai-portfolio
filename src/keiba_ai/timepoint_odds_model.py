"""時点オッズを使う2段目モデル（案C）: 基本モデル（v3 LightGBM。オッズを使わない）の勝率に、その時点までのオッズとオッズ変化を加える。

構成（時点ごとに別モデル。使える情報が時点で違うため）:
- 30分前: logit(基本の勝率), log(30分前オッズ), 30分前オッズのレース内支持率（1/オッズの正規化）
- 20分前: 上記 ＋ log(20分前オッズ), 20分前の支持率, log(20分前 ÷ 30分前)
- 10分前: 上記 ＋ log(10分前オッズ), 10分前の支持率, log(10分前 ÷ 20分前), log(10分前 ÷ 30分前)
出力 q はレース内で合計1に正規化する。

未来情報の防止:
- 時点オッズは「発走時刻 − 30/20/10分 以前に発表された、発走前（データ区分1〜3）の最新のオッズ」だけ（学習では 0B41 の発表時刻で判定。
  運用では発表時刻と取得時刻の両方が予測時刻以前）。確定オッズ・発走後のオッズ・着順・払戻は入力にしない。
- 基本モデルの勝率は、基本モデルの学習期間（〜2024年）より後のレースだけを使う（学習に使った行の勝率は楽観的なため）。

学習できる条件: 時点オッズと確定結果がそろったレースが MIN_RACES 以上。足りなければ学習しない（無理に作らない）。
0B41 の過去分は backfill-timeseries-odds で取り込む（提供期間1年）。2026-09-19 時点では約25レース分しか無く、学習していない。
採用: 日付順の後ろ 20% のレースで、基本モデルよりレース Log Loss が小さい場合だけ register する（そうでなければ保存だけ）。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.errors import InsufficientDataError
from keiba_ai.prediction_timing import race_start

MIN_RACES = 1000
SLOT_FEATURES: dict[str, tuple[str, ...]] = {
    "30": ("base_logit", "log_odds_30", "support_30"),
    "20": ("base_logit", "log_odds_30", "support_30", "log_odds_20", "support_20", "log_ratio_30_20"),
    "10": ("base_logit", "log_odds_30", "support_30", "log_odds_20", "support_20", "log_ratio_30_20",
           "log_odds_10", "support_10", "log_ratio_20_10", "log_ratio_30_10"),
}
PRE_RACE_KUBUN = ("1", "2", "3")


def reconstruct_slot_odds(conn: sqlite3.Connection, race_ids: list[str],
                          slots: tuple[str, ...] = ("30", "20", "10")) -> pd.DataFrame:
    """保存済みの時系列オッズから、各時点（既定は30/20/10分前）のオッズ（その時刻までに発表された最新）を作る（1頭1行）。

    slots に "5" を足すと5分前も作る（v7 候補の検証用。既定の動作は変わらない）。
    """
    if not race_ids:
        return pd.DataFrame(columns=["race_id", "horse_number", *[f"odds_{s}" for s in slots]])
    marks = ",".join("?" for _ in race_ids)
    snaps = pd.read_sql_query(
        f"""SELECT o.race_id, o.horse_number, o.odds, o.odds_status, o.data_kubun, o.official_timestamp, r.race_date, r.start_time
            FROM odds_snapshots o JOIN jv_races r ON r.race_id = o.race_id
            WHERE o.race_id IN ({marks}) AND o.bet_type = 'win' AND o.official_timestamp IS NOT NULL
              AND o.data_kubun IN ('1', '2', '3')""", conn, params=race_ids, dtype={"horse_number": "object"})
    rows = []
    for race_id, part in snaps.groupby("race_id"):
        post = race_start(str(part["race_date"].iloc[0]), part["start_time"].iloc[0])
        if post is None:
            continue
        announced = pd.to_datetime(part["official_timestamp"], utc=True)
        values: dict[str, dict[str, float]] = {}
        for slot in slots:
            limit = pd.Timestamp(post - timedelta(minutes=int(slot))).tz_convert("UTC")
            usable = part[announced <= limit]
            if usable.empty:
                continue
            latest = usable[pd.to_datetime(usable["official_timestamp"], utc=True) == pd.to_datetime(usable["official_timestamp"], utc=True).max()]
            for r in latest.itertuples(index=False):
                values.setdefault(str(r.horse_number), {})[slot] = float(r.odds) if r.odds_status == "ok" and pd.notna(r.odds) else np.nan
        for number, by_slot in values.items():
            rows.append({"race_id": race_id, "horse_number": number,
                         **{f"odds_{s}": by_slot.get(s, np.nan) for s in slots}})
    return pd.DataFrame(rows)


def stage_features(frame: pd.DataFrame, slot: str) -> pd.DataFrame:
    """frame: race_id, base_p, odds_30/odds_20/odds_10（その時点より後の列は使わない）→ 時点の特徴量。"""
    out = pd.DataFrame(index=frame.index)
    p = np.clip(frame["base_p"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    out["base_logit"] = np.log(p / (1 - p))
    available = ("30", "20", "10")[: ("30", "20", "10").index(slot) + 1]
    for s in available:
        odds = frame[f"odds_{s}"].astype(float)
        out[f"log_odds_{s}"] = np.log(odds)
        inverse = 1 / odds
        out[f"support_{s}"] = inverse / inverse.groupby(frame["race_id"]).transform("sum")
    for a, b in (("30", "20"), ("20", "10"), ("30", "10")):
        if a in available and b in available:
            out[f"log_ratio_{a}_{b}"] = np.log(frame[f"odds_{b}"].astype(float) / frame[f"odds_{a}"].astype(float))
    return out.loc[:, list(SLOT_FEATURES[slot])]


def _normalize(race_ids: pd.Series, q: np.ndarray) -> np.ndarray:
    s = pd.Series(q, index=race_ids.index)
    return (s / s.groupby(race_ids).transform("sum")).to_numpy()


def _race_log_loss(frame: pd.DataFrame, p: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[frame["target"].to_numpy() == 1], 1e-15, 1))))


def train_stage(frame: pd.DataFrame, slot: str, *, out_dir: Path | None = None, min_races: int = MIN_RACES) -> dict[str, object]:
    """frame: race_id, race_date, target, base_p, odds_30/20/10。日付順に前80%で学習・後20%で基本モデルと比較する。"""
    usable = frame.dropna(subset=[f"odds_{s}" for s in ("30", "20", "10")[: ("30", "20", "10").index(slot) + 1]])
    races = usable.drop_duplicates("race_id").sort_values(["race_date", "race_id"])
    if len(races) < min_races:
        raise InsufficientDataError(f"{slot}分前のオッズがそろったレースが {len(races)} 件で、学習に必要な {min_races} 件に足りません。"
                                    " backfill-timeseries-odds で0B41を取り込むか、run-timepoints の運用でデータがたまるのを待ってください。")
    from lightgbm import LGBMClassifier  # データが足りるときだけ読み込む

    cut = races["race_id"].iloc[int(len(races) * 0.8)]
    cut_date = str(races.set_index("race_id").loc[cut, "race_date"])
    train, test = usable[usable["race_date"] < cut_date], usable[usable["race_date"] >= cut_date]
    model = LGBMClassifier(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=7, min_child_samples=200,
                           reg_lambda=10.0, random_state=20260919, deterministic=True, force_row_wise=True, verbose=-1)
    model.fit(stage_features(train, slot), train["target"].to_numpy())
    q = model.predict_proba(stage_features(test, slot))[:, 1]
    p = _normalize(test["race_id"], q)
    result = {"slot": slot, "train_races": int(train["race_id"].nunique()), "test_races": int(test["race_id"].nunique()),
              "test_race_log_loss_stage": _race_log_loss(test, p),
              "test_race_log_loss_base": _race_log_loss(test, test["base_p"].to_numpy(dtype=float)),
              "features": list(SLOT_FEATURES[slot])}
    result["adopted"] = result["test_race_log_loss_stage"] < result["test_race_log_loss_base"]
    if out_dir is not None:
        import joblib

        out_dir.mkdir(parents=True, exist_ok=False)
        joblib.dump(model, out_dir / "model.joblib")
        (out_dir / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["model"] = model
    return result


def apply_stage(model, slot: str, table: pd.DataFrame) -> np.ndarray:  # noqa: ANN001
    """運用時: table（race_id, p, odds_30min…）→ 2段目の勝率（レース内合計1）。時点オッズが欠けた馬がいれば基本の勝率のまま。"""
    frame = pd.DataFrame({"race_id": table["race_id"], "base_p": table["p"],
                          **{f"odds_{s}": table[f"odds_{s}min"] for s in ("30", "20", "10")}})
    needed = [f"odds_{s}" for s in ("30", "20", "10")[: ("30", "20", "10").index(slot) + 1]]
    if frame[needed].isna().any().any():
        return table["p"].to_numpy(dtype=float)
    q = model.predict_proba(stage_features(frame, slot))[:, 1]
    return _normalize(frame["race_id"], q)
