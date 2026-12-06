"""馬連の前向き記録: モデル B（λ補正 ＋ M3 型の確定オッズ予測）。

現行モデル A（umaren-pl-v8adj-g080-v1）と**同じ5分前スナップショット**（同じレース・同じ時刻・同じ馬連オッズ・同じ
単勝5分前予測）から作り、モデルだけが異なる状態で並行して保存する。A の計算・保存内容は変えない。

B = A の確率を市場へ寄せ（p' ∝ q^(1-λ) p^λ、λ=0.65。2025年=tune 年で決定）、当たったときの確定/5分前オッズ比の予測（M3。
当たり組だけで学習・ライブで作れる特徴量のみ）で predicted_final_umaren_odds を作り、EV_projected = p' × predicted_final を保存する。
購入ルールは作らない。
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from keiba_ai.umaren_data import OddsQuinella

MODEL_VERSION_B = "umaren-pl-v8adj-g080-lam065-m3-v1"
MODEL_DIR = Path("models") / "umaren" / "drift-m3-v1"
FEATURES = ["log_um", "um_shift_30", "um_shift_20", "um_shift_10", "log_odds5", "pop5", "um_rank_in_race", "lm_min", "lm_max",
            "pmkt_sum", "n_horses"]
UNC_A, UNC_B = -3.424, -0.081  # A と同じ不確実性の代理（umaren_forward と同じ値）


class DriftModel:
    """確定/5分前 の比率の予測（当たり条件付き）。モデルファイルは SHA-256 を照合して読む。"""

    def __init__(self, boosters: list, smear: float, config: dict) -> None:
        self.boosters, self.smear, self.config = boosters, smear, config
        self.shrink_lambda = float(config["shrink_lambda"])
        self.odds_model_version = str(config["odds_model_version"])
        assert list(config["features"]) == FEATURES, "特徴量の定義が記録側と一致しません"

    @classmethod
    def load(cls, directory: str | Path = MODEL_DIR) -> DriftModel:
        import lightgbm as lgb

        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        boosters = []
        for name, digest in config["files_sha256"].items():
            data = (directory / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{name} の SHA-256 が一致しません（モデルファイルが変更されています）")
            boosters.append(lgb.Booster(model_str=data.decode("utf-8")))
        return cls(boosters, float(config["smear"]), config)

    def predict_ratio(self, x: np.ndarray) -> np.ndarray:
        raw = np.mean([np.exp(b.predict(x, num_threads=1)) for b in self.boosters], axis=0)
        return raw * self.smear


def load_win_market(conn: sqlite3.Connection, race_id: str) -> dict[str, float]:
    """5分前の単勝オッズ（run-timepoints が保存したもの）から、馬ごとの市場確率（1/オッズを正規化）。"""
    rows = conn.execute("SELECT horse_number, odds FROM timepoint_odds WHERE race_id=? AND slot='5'", (race_id,)).fetchall()
    inv = {str(h).zfill(2): 1.0 / float(o) for h, o in rows if o is not None and float(o) > 0}
    total = sum(inv.values())
    return {h: v / total for h, v in inv.items()} if total > 0 else {}


def live_drift_features(rows: list[dict], chosen: OddsQuinella, slot_records: dict[int, OddsQuinella],
                        win_market: dict[str, float]) -> np.ndarray:
    """組ごとの特徴量（列の順は FEATURES）。研究の `umaren_runner.add_pair_features` と同じ定義で、5分前までの情報だけ。

    rows は horse_a, horse_b の昇順（研究の組合せ表と同じ並び）であること。
    """
    n = len(rows)
    keys = [(r["horse_a"], r["horse_b"]) for r in rows]
    q = np.array([r["market_probability"] for r in rows])
    odds5 = np.array([r["current_umaren_odds"] for r in rows])
    log_um = np.log(q)
    shifts = {}
    for slot in (30, 20, 10):
        record = slot_records.get(slot)
        if record is None:
            shifts[slot] = np.full(n, np.nan)
            continue
        odds_map = {(f"{p.a:02d}", f"{p.b:02d}"): p.odds for p in record.pairs if p.odds}
        inv = np.array([1.0 / odds_map[k] if k in odds_map else np.nan for k in keys])
        share = inv / np.nansum(inv)
        shifts[slot] = log_um - np.log(share)
    popularity = {(f"{p.a:02d}", f"{p.b:02d}"): p.popularity for p in chosen.pairs}
    pop5 = np.array([float(popularity[k]) if popularity.get(k) is not None else np.nan for k in keys])
    ma = np.array([math.log(win_market[a]) if a in win_market else np.nan for a, _ in keys])
    mb = np.array([math.log(win_market[b]) if b in win_market else np.nan for _, b in keys])
    pa = np.array([win_market.get(a, np.nan) for a, _ in keys])
    pb = np.array([win_market.get(b, np.nan) for _, b in keys])
    columns = {"log_um": log_um, "um_shift_30": shifts[30], "um_shift_20": shifts[20], "um_shift_10": shifts[10],
               "log_odds5": np.log(odds5), "pop5": pop5,
               "um_rank_in_race": pd.Series(odds5).rank(method="first").to_numpy(),
               "lm_min": np.fmin(ma, mb), "lm_max": np.fmax(ma, mb), "pmkt_sum": pa + pb,
               "n_horses": np.full(n, float(rows[0]["n_horses"]))}
    return np.column_stack([columns[name] for name in FEATURES])


def shrink(p: np.ndarray, q: np.ndarray, lam: float) -> np.ndarray:
    """p' ∝ q^(1-λ) p^λ（レース内で合計1）。研究の shrink_toward_market と同じ。"""
    z = (1 - lam) * np.log(np.clip(q, 1e-12, 1)) + lam * np.log(np.clip(p, 1e-12, 1))
    w = np.exp(z - z.max())
    return w / w.sum()


def compute_rows_b(rows_a: list[dict], chosen: OddsQuinella, slot_records: dict[int, OddsQuinella], win_market: dict[str, float],
                   model: DriftModel) -> list[dict]:
    """A の行（同じスナップショット）から B の行を作る。組・市場確率・オッズは A と同一で、確率と EV だけが異なる。"""
    rows_a = sorted(rows_a, key=lambda r: (r["horse_a"], r["horse_b"]))
    q = np.array([r["market_probability"] for r in rows_a])
    odds = np.array([r["current_umaren_odds"] for r in rows_a])
    p = shrink(np.array([r["pair_probability"] for r in rows_a]), q, model.shrink_lambda)
    ratio = model.predict_ratio(live_drift_features(rows_a, chosen, slot_records, win_market))
    predicted_final = odds * ratio
    std = p * np.exp(UNC_A + UNC_B * np.log(p))
    lower = np.clip(p - std, 0.0, None)
    ev_projected = p * predicted_final
    ev_rank = pd.Series(ev_projected).rank(method="first", ascending=False).astype(int).to_numpy()
    p_rank = pd.Series(p).rank(method="first", ascending=False).astype(int).to_numpy()
    out = []
    for i, base in enumerate(rows_a):
        out.append({**base, "pair_probability": float(p[i]), "edge": float(math.log(p[i] / q[i])), "ev_current": float(p[i] * odds[i]),
                    "p_std": float(std[i]), "p_lower": float(lower[i]), "ev_lower": float(lower[i] * odds[i]),
                    "ev_rank": int(ev_rank[i]), "probability_rank": int(p_rank[i]),
                    "predicted_final_odds": float(predicted_final[i]), "ev_projected": float(ev_projected[i]),
                    "ev_lower_projected": float(lower[i] * predicted_final[i]), "shrink_lambda": model.shrink_lambda,
                    "odds_model_version": model.odds_model_version})
    return out
