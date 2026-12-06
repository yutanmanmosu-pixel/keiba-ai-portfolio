"""馬連AI（研究）。**単勝の本番（v8）には一切触れない。完全に別の研究候補。**

問い: 馬連の組合せ確率を正しく推定できるか。馬連市場より情報優位があるか。それはEVに変換できるか。

リーク対策（単勝研究で見つけた L1〜L3 / B1〜B3 / 全期間平均の混入を再発させない）:
- strict nested walk-forward。評価年 Y について
    step1: 学習 = 2019〜Y-2 / tune = Y-1   → 木の本数（early stopping）・温度（べき乗α）・γ を決める
    step2: 学習 = 2019〜Y-1（固定の木の本数で）→ Y を予測
  評価年 Y のデータは、学習・early stopping・校正・パラメータ選択・閾値・点数のどれにも使わない。
- 2025・2026 は reference only。設計を決める材料にしない。
- 入力の勝率は、単勝研究で監査済みの「年ごとの out-of-fold の基本勝率（base_p_v8）」と、5分前の単勝オッズだけ。
  馬連オッズは「発走5分前までに発表された最新の1回分」（取り込み時に発表時刻 <= 発走 − 5分 を強制。下の audit で再確認）。
- 確定オッズ（払戻）は、評価の結果判定にだけ使う。予測の入力には使わない。
- 陽性対照（確定オッズを特徴量に入れると「良すぎる結果」になること）と、偽薬（ラベルをレース内でシャッフル）で、
  評価の仕組み自体がリークを検出できること・情報が無ければ優位が出ないことを確かめる。
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from keiba_ai import db
from keiba_ai.umaren_data import RESEARCH_DB_PATH

EVAL_YEARS = (2022, 2023, 2024)
REFERENCE_YEARS = (2025, 2026)
FIRST_YEAR = 2019
SEEDS = (20260922, 20260923, 20260924, 20260925, 20260926)
FLOOR = 1e-12
STRATEGY_CAP = 5           # 点数可変の戦略の1レース最大点数（事前固定）
BET_YEN = 100
HORSE_COLUMNS = ["race_id", "race_date", "horse_number", "frame_number", "field_size", "base_p_v7", "base_p_v8",
                 "odds_30", "odds_20", "odds_10", "odds_5", "rank_5min", "early_speed_style_score",
                 "expected_pace_score", "pace_pressure", "jockey_eb_win_rate_365d", "trainer_win_rate_365d",
                 "log_ratio_30_to_5", "market_momentum_10_to_5"]


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


# ---------------------------------------------------------------------------------------------------------
# データ作り
# ---------------------------------------------------------------------------------------------------------


def load_horses(data_path: str, pred_path: str) -> pd.DataFrame:
    data = pd.read_pickle(data_path)
    keep = [c for c in HORSE_COLUMNS if c in data.columns]
    horses = data[keep].copy()
    seed_cols = [f"p_v8_seed{i}" for i in range(5)]
    pred = pd.read_pickle(pred_path)[["race_id", "horse_number", "p_v8", "p_v7", "p_resid", *seed_cols]]
    horses = horses.merge(pred.rename(columns={"p_v8": "adj_v8", "p_v7": "adj_v7", "p_resid": "adj_resid",
                                               **{c: f"adj_seed{i}" for i, c in enumerate(seed_cols)}}),
                          on=["race_id", "horse_number"], how="left")
    horses["num"] = horses["horse_number"].astype(int)
    inv = 1.0 / horses["odds_5"].astype(float)
    horses["p_mkt"] = inv / inv.groupby(horses["race_id"]).transform("sum")
    horses["year"] = horses["race_date"].str[:4].astype(int)
    return horses.sort_values(["race_id", "num"]).reset_index(drop=True)


def load_finish(conn: sqlite3.Connection) -> pd.DataFrame:
    rows = pd.read_sql("SELECT race_id, horse_number, finish_position FROM jv_runner_results WHERE finish_position IS NOT NULL", conn)
    rows["num"] = rows["horse_number"].astype(int)
    return rows[["race_id", "num", "finish_position"]]


def load_snapshots(research_path: str | Path) -> dict[str, pd.DataFrame]:
    """スロットごとの (race_id, a, b, odds, popularity)。"""
    conn = sqlite3.connect(f"file:{Path(research_path).as_posix()}?mode=ro", uri=True)
    out: dict[str, list[pd.DataFrame]] = {}
    for race_id, slot, payload in conn.execute("SELECT race_id, slot, payload FROM quinella_snapshots"):
        arr = np.asarray(json.loads(payload), dtype=float)
        if arr.size == 0:
            continue
        frame = pd.DataFrame({"a": arr[:, 0].astype(int), "b": arr[:, 1].astype(int), "odds": arr[:, 2], "pop": arr[:, 3]})
        frame.insert(0, "race_id", race_id)
        out.setdefault(slot, []).append(frame)
    times = pd.read_sql("SELECT race_id, slot, announced_at FROM quinella_snapshots", conn)
    conn.close()
    result = {slot: pd.concat(parts, ignore_index=True) for slot, parts in out.items()}
    result["_times"] = times
    return result


def audit_snapshot_times(times: pd.DataFrame, prod_db: str) -> dict[str, int]:
    """各時点の馬連オッズの発表時刻が「発走 − N分」以前であること（未来のオッズを使っていないこと）。"""
    from keiba_ai.prediction_timing import race_start

    conn = sqlite3.connect(f"file:{Path(prod_db).as_posix()}?mode=ro", uri=True)
    starts = dict(conn.execute("SELECT race_id, race_date || '|' || start_time FROM jv_races WHERE race_date >= '2019-01-01'").fetchall())
    conn.close()
    violations = {"5": 0, "10": 0, "20": 0, "30": 0}
    checked = {"5": 0, "10": 0, "20": 0, "30": 0}
    cache: dict[str, datetime | None] = {}
    for race_id, slot, announced in times.itertuples(index=False):
        if slot not in violations or announced is None:
            continue
        if race_id not in cache:
            day, _, hhmm = str(starts.get(race_id, "|")).partition("|")
            cache[race_id] = race_start(day, hhmm)
        post = cache[race_id]
        if post is None:
            continue
        checked[slot] += 1
        if datetime.fromisoformat(announced) > post - pd.Timedelta(minutes=int(slot)):
            violations[slot] += 1
    return {**{f"checked_{k}": v for k, v in checked.items()}, **{f"violations_{k}": v for k, v in violations.items()}}


def build_pairs(horses: pd.DataFrame, finish: pd.DataFrame, snaps: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, int]]:
    """馬連の全組合せ（1行 = 1組）。レースの馬と組合せが完全に一致するレースだけを使う（一致しない理由も数える）。"""
    five = snaps["5"]
    reasons = {"no_snapshot": 0, "pair_mismatch": 0, "odds_missing": 0, "ok": 0}
    finish_map = {r: g.set_index("num")["finish_position"] for r, g in finish.groupby("race_id")}
    horse_groups = {r: g for r, g in horses.groupby("race_id")}
    five_groups = {r: g for r, g in five.groupby("race_id")}
    pieces = []
    for race_id, hg in horse_groups.items():
        sg = five_groups.get(race_id)
        if sg is None:
            reasons["no_snapshot"] += 1
            continue
        numbers = hg["num"].to_numpy()
        expected = {(min(a, b), max(a, b)) for a, b in combinations(numbers.tolist(), 2)}
        got = set(zip(sg["a"].astype(int), sg["b"].astype(int)))
        if expected != got:
            reasons["pair_mismatch"] += 1
            continue
        if sg["odds"].isna().any():
            reasons["odds_missing"] += 1
            continue
        reasons["ok"] += 1
        pieces.append(sg)
    pairs = pd.concat(pieces, ignore_index=True).rename(columns={"odds": "odds5", "pop": "pop5"})
    for slot, name in (("30", "odds30"), ("20", "odds20"), ("10", "odds10"), ("final", "odds_final")):
        part = snaps.get(slot)
        if part is None:
            pairs[name] = np.nan
            continue
        pairs = pairs.merge(part[["race_id", "a", "b", "odds"]].rename(columns={"odds": name}), on=["race_id", "a", "b"], how="left")
    pairs = pairs.sort_values(["race_id", "a", "b"]).reset_index(drop=True)

    # 正解: 1着が複数（同着）ならその中の組、1着が1頭なら 1着×2着（2着同着なら複数組）
    hit = np.zeros(len(pairs), dtype=np.int8)
    index = {(r, a, b): i for i, (r, a, b) in enumerate(zip(pairs["race_id"], pairs["a"], pairs["b"]))}
    for race_id in pairs["race_id"].unique():
        fp = finish_map.get(race_id)
        if fp is None:
            continue
        winners = fp.index[fp == 1].tolist()
        if len(winners) >= 2:
            combos = list(combinations(sorted(winners), 2))
        elif len(winners) == 1:
            combos = [tuple(sorted((winners[0], s))) for s in fp.index[fp == 2].tolist()]
        else:
            combos = []
        for a, b in combos:
            i = index.get((race_id, a, b))
            if i is not None:
                hit[i] = 1
    pairs["hit"] = hit
    return pairs, reasons


def _horse_lookup(horses: pd.DataFrame) -> pd.DataFrame:
    return horses.set_index(["race_id", "num"])


def add_pair_features(pairs: pd.DataFrame, horses: pd.DataFrame) -> pd.DataFrame:
    """馬A・馬Bの特徴量を、順不同（min / max / 和 / 差の絶対値）でならべる。(A,B) と (B,A) で同じ値になる。"""
    lookup = _horse_lookup(horses)
    keys_a = pd.MultiIndex.from_arrays([pairs["race_id"], pairs["a"]])
    keys_b = pd.MultiIndex.from_arrays([pairs["race_id"], pairs["b"]])

    def col(name: str, keys: pd.MultiIndex) -> np.ndarray:
        return lookup[name].reindex(keys).to_numpy(dtype=float)

    out = pairs.copy()
    for name in ("base_p_v8", "base_p_v7", "p_mkt", "adj_v8", "adj_v7", "adj_resid", *[f"adj_seed{i}" for i in range(5)]):
        out[f"{name}_a"], out[f"{name}_b"] = col(name, keys_a), col(name, keys_b)
    out["field_size_real"] = out.groupby("race_id")["a"].transform("size")
    out["n_horses"] = (1 + np.sqrt(1 + 8 * out["field_size_real"])) / 2
    race_codes = pd.factorize(out["race_id"])[0]
    out["race_code"] = race_codes

    # 市場（馬連）
    inv = 1.0 / out["odds5"]
    out["q_um"] = inv / inv.groupby(out["race_code"]).transform("sum")
    out["log_um"] = np.log(out["q_um"])
    for slot in ("30", "20", "10"):
        inv_s = 1.0 / out[f"odds{slot}"]
        share = inv_s / inv_s.groupby(out["race_code"]).transform("sum")
        out[f"um_shift_{slot}"] = out["log_um"] - np.log(share)     # 馬連の市場シェアが、その時点から5分前までにどう動いたか
    out["log_odds5"] = np.log(out["odds5"])
    out["pop5"] = out["pop5"].astype(float)

    # 順位モデル（Plackett-Luce）
    for name in ("base_p_v8", "base_p_v7", "p_mkt"):
        out[f"pl_{name}"] = plackett_luce_pair(out[f"{name}_a"].to_numpy(), out[f"{name}_b"].to_numpy(), out["race_code"].to_numpy())
    out["log_pl_v8_vs_um"] = np.log(out["pl_base_p_v8"]) - out["log_um"]
    out["log_pl_mkt_vs_um"] = np.log(out["pl_p_mkt"]) - out["log_um"]      # 単勝市場から見た馬連の割高・割安
    out["log_pl_v8_vs_plmkt"] = np.log(out["pl_base_p_v8"]) - np.log(out["pl_p_mkt"])

    la, lb = np.log(out["base_p_v8_a"]), np.log(out["base_p_v8_b"])
    ma, mb = np.log(out["p_mkt_a"]), np.log(out["p_mkt_b"])
    ea, eb = la - ma, lb - mb
    out["lw_min"], out["lw_max"] = np.minimum(la, lb), np.maximum(la, lb)
    out["lm_min"], out["lm_max"] = np.minimum(ma, mb), np.maximum(ma, mb)
    out["edge_sum"], out["edge_min"], out["edge_max"] = ea + eb, np.minimum(ea, eb), np.maximum(ea, eb)
    out["p_sum"] = out["base_p_v8_a"] + out["base_p_v8_b"]
    out["p_prod"] = out["base_p_v8_a"] * out["base_p_v8_b"]
    out["p_ratio_abs"] = np.abs(la - lb)
    out["pmkt_sum"] = out["p_mkt_a"] + out["p_mkt_b"]

    for name, tag in (("rank_5min", "rank"), ("frame_number", "frame"), ("early_speed_style_score", "style"),
                      ("jockey_eb_win_rate_365d", "jockey"), ("trainer_win_rate_365d", "trainer"),
                      ("log_ratio_30_to_5", "drift"), ("market_momentum_10_to_5", "momentum")):
        va, vb = col(name, keys_a), col(name, keys_b)
        out[f"{tag}_min"], out[f"{tag}_max"] = np.fmin(va, vb), np.fmax(va, vb)
        out[f"{tag}_diff"] = np.abs(va - vb)
    for name in ("expected_pace_score", "pace_pressure"):
        out[f"race_{name}"] = col(name, keys_a)          # レース共通の値（片方の馬の行から取る）
    out["um_rank_in_race"] = out.groupby("race_code")["odds5"].rank(method="first")
    out["pl_rank_in_race"] = out.groupby("race_code")["pl_base_p_v8"].rank(method="first", ascending=False)
    out["year"] = out["race_id"].str[:4].astype(int)
    final_inv = 1.0 / out["odds_final"]
    # 陽性対照専用: 確定オッズ（=未来の情報）。通常の特徴量には入れない
    out["LEAK_log_final_um"] = np.log(final_inv / final_inv.groupby(out["race_code"]).transform("sum"))
    return out


def plackett_luce_pair(pa: np.ndarray, pb: np.ndarray, race: np.ndarray, gamma: float = 1.0,
                       horse_p: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """P(A→B) + P(B→A)。gamma != 1 なら2着以降の選ばれやすさを p^γ にする（Henery型）。レース内の合計は1にそろえる。"""
    pa, pb = np.asarray(pa, dtype=float), np.asarray(pb, dtype=float)
    if gamma == 1.0:
        value = pa * pb * (1.0 / np.maximum(1.0 - pa, 1e-9) + 1.0 / np.maximum(1.0 - pb, 1e-9))
    else:
        ga, gb = pa ** gamma, pb ** gamma
        # 全馬の p^γ の合計はペア表からは復元できないので、race ごとに「馬ごとの p^γ」を組合せ表から集計する
        frame = pd.DataFrame({"race": race, "ga": ga, "gb": gb})
        # 各馬は n-1 組に出てくるので、a側の合計 + b側の合計 を (n-1) で割れば Σ p^γ になる
        n_pairs = frame.groupby("race")["ga"].transform("size").to_numpy()
        n_horses = (1 + np.sqrt(1 + 8 * n_pairs)) / 2
        total = (frame.groupby("race")["ga"].transform("sum") + frame.groupby("race")["gb"].transform("sum")).to_numpy() / (n_horses - 1)
        value = pa * gb / np.maximum(total - ga, 1e-12) + pb * ga / np.maximum(total - gb, 1e-12)
    value = np.clip(value, FLOOR, None)
    return value / pd.Series(value).groupby(race).transform("sum").to_numpy()


def power_normalize(race: np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    scaled = alpha * np.log(np.clip(np.asarray(q, dtype=float), FLOOR, 1.0))
    top = pd.Series(scaled).groupby(race).transform("max").to_numpy()
    weight = np.exp(scaled - top)
    return weight / pd.Series(weight).groupby(race).transform("sum").to_numpy()


# ---------------------------------------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------------------------------------


def race_log_loss(race: np.ndarray, p: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """レースごとの負の対数尤度（当たり組の確率の合計。同着で当たり組が複数でも1レース1値）。"""
    codes = pd.factorize(race)[0]
    hit_mass = np.bincount(codes, weights=p * hit, minlength=codes.max() + 1)
    return -np.log(np.clip(hit_mass, FLOOR, 1.0))


def race_brier(race: np.ndarray, p: np.ndarray, hit: np.ndarray) -> np.ndarray:
    codes = pd.factorize(race)[0]
    return np.bincount(codes, weights=(p - hit) ** 2, minlength=codes.max() + 1)


def calibration_error(p: np.ndarray, hit: np.ndarray, bins: int = 20) -> float:
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        total += len(chunk) * abs(p[chunk].mean() - hit[chunk].mean())
    return float(total / len(p))


def probability_metrics(pairs: pd.DataFrame, p: np.ndarray) -> dict[str, float]:
    race = pairs["race_id"].to_numpy()
    hit = pairs["hit"].to_numpy(dtype=float)
    ll = race_log_loss(race, p, hit)
    codes = pd.factorize(race)[0]
    top = pd.Series(p).groupby(codes).transform("max").to_numpy() == p
    return {"races": int(len(ll)), "race_logloss": float(ll.mean()), "race_brier": float(race_brier(race, p, hit).mean()),
            "auc": float(roc_auc_score(hit, p)), "calibration_error": calibration_error(p, hit),
            "top1_hit_rate": float(np.bincount(codes, weights=top * hit).clip(0, 1).mean())}


def paired_bootstrap(diff: np.ndarray, draws: int = 2000, seed: int = 20260922) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(draws, len(diff)))].mean(axis=1)
    return {"mean": float(diff.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975))}


def compare_to_market(pairs: pd.DataFrame, p: np.ndarray, market: np.ndarray) -> dict[str, object]:
    race = pairs["race_id"].to_numpy()
    hit = pairs["hit"].to_numpy(dtype=float)
    d_ll = race_log_loss(race, p, hit) - race_log_loss(race, market, hit)
    d_br = race_brier(race, p, hit) - race_brier(race, market, hit)
    return {"delta_race_logloss": paired_bootstrap(d_ll), "delta_race_brier": paired_bootstrap(d_br),
            "races_better_share": float((d_ll < 0).mean())}


# ---------------------------------------------------------------------------------------------------------
# モデル
# ---------------------------------------------------------------------------------------------------------

PAIR_CORE = ["log_um", "um_shift_30", "um_shift_20", "um_shift_10", "log_odds5", "pop5", "um_rank_in_race", "pl_rank_in_race",
             "log_pl_v8_vs_um", "log_pl_mkt_vs_um", "log_pl_v8_vs_plmkt", "lw_min", "lw_max", "lm_min", "lm_max",
             "edge_sum", "edge_min", "edge_max", "p_sum", "p_prod", "p_ratio_abs", "pmkt_sum", "n_horses"]
PAIR_EXTENDED = PAIR_CORE + ["rank_min", "rank_max", "rank_diff", "frame_min", "frame_max", "frame_diff", "style_min", "style_max",
                             "style_diff", "jockey_min", "jockey_max", "jockey_diff", "trainer_min", "trainer_max",
                             "trainer_diff", "drift_min", "drift_max", "momentum_min", "momentum_max",
                             "race_expected_pace_score", "race_pace_pressure"]
LGB_PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 300, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "num_threads": 4}
MAX_ROUNDS = 800


def _fit(train_x, train_y, rounds=None, valid=None, seed=0, params=None):
    p = {**LGB_PARAMS, **(params or {}), "seed": seed}
    dtrain = lgb.Dataset(train_x, train_y)
    if valid is not None:
        model = lgb.train(p, dtrain, MAX_ROUNDS, valid_sets=[lgb.Dataset(*valid)],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
        return model, int(model.best_iteration)
    return lgb.train(p, dtrain, rounds), rounds


def fit_alpha(race: np.ndarray, q: np.ndarray, hit: np.ndarray) -> float:
    """tune 年で、べき乗正規化の α を Race LogLoss 最小で決める。"""
    result = minimize_scalar(lambda a: race_log_loss(race, power_normalize(race, q, a), hit).mean(), bounds=(0.3, 2.5), method="bounded")
    return float(result.x)


def fit_gamma(pairs: pd.DataFrame, a_col: str, b_col: str) -> float:
    race, hit = pairs["race_id"].to_numpy(), pairs["hit"].to_numpy(dtype=float)
    grid = np.round(np.arange(0.5, 1.51, 0.05), 2)
    scores = [race_log_loss(race, plackett_luce_pair(pairs[a_col].to_numpy(), pairs[b_col].to_numpy(), pairs["race_code"].to_numpy(), g), hit).mean()
              for g in grid]
    return float(grid[int(np.argmin(scores))])


def run_year(pairs: pd.DataFrame, horses_top2: pd.DataFrame, year: int, *, features: list[str], seeds=SEEDS, placebo: bool = False,
             extra_feature: str | None = None) -> dict[str, object]:
    """1つの評価年を strict nested で評価する。返すのは各方式の（評価年の）確率。"""
    tune_year = year - 1
    y_of = pairs["year"].to_numpy()
    step1_train = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 2)]
    tune = pairs[y_of == tune_year]
    final_train = pairs[(y_of >= FIRST_YEAR) & (y_of <= year - 1)]
    test = pairs[y_of == year]
    assert step1_train["year"].max() < tune["year"].min() <= tune["year"].max() < test["year"].min()
    assert final_train["year"].max() < test["year"].min()
    feats = features + ([extra_feature] if extra_feature else [])
    info: dict[str, object] = {"train_years": f"{FIRST_YEAR}-{year - 2}", "tune_year": tune_year, "final_train_years": f"{FIRST_YEAR}-{year - 1}",
                               "test_year": year, "train_races": int(final_train["race_id"].nunique()), "test_races": int(test["race_id"].nunique())}
    out: dict[str, np.ndarray] = {}

    def maybe_shuffle(frame: pd.DataFrame) -> np.ndarray:
        y = frame["hit"].to_numpy().copy()
        if placebo:                 # 偽薬: 正解の組をレース内でシャッフル（特徴量と正解の関係を壊す）
            rng = np.random.default_rng(1)
            for _, idx in frame.groupby("race_id").indices.items():
                y[idx] = rng.permutation(y[idx])
        return y

    # ---- A: Plackett-Luce（学習なし。γ だけ tune 年で決める）--------------------------------------------
    for name, a_col, b_col in (("A_pl_v8base", "base_p_v8_a", "base_p_v8_b"), ("A_pl_v8adj", "adj_v8_a", "adj_v8_b"),
                               ("A_pl_v7adj", "adj_v7_a", "adj_v7_b"), ("A_pl_market", "p_mkt_a", "p_mkt_b")):
        if tune[a_col].isna().any() or test[a_col].isna().any():
            continue
        gamma = fit_gamma(tune, a_col, b_col)
        out[name] = plackett_luce_pair(test[a_col].to_numpy(), test[b_col].to_numpy(), test["race_code"].to_numpy(), gamma)
        info[f"{name}_gamma"] = gamma
        if name == "A_pl_v8adj":
            # 単勝側の seed ごとの勝率から、同じ γ で馬連確率を作り、seed 間のばらつき（不確実性）を測る
            per_seed = np.vstack([plackett_luce_pair(test[f"adj_seed{i}_a"].to_numpy(), test[f"adj_seed{i}_b"].to_numpy(),
                                                     test["race_code"].to_numpy(), gamma) for i in range(5)])
            out["A_pl_v8adj_std"] = per_seed.std(axis=0)

    # ---- B: 2着内確率 → ペア --------------------------------------------------------------------------
    h1 = horses_top2[(horses_top2["year"] >= FIRST_YEAR) & (horses_top2["year"] <= year - 2)]
    h_tune = horses_top2[horses_top2["year"] == tune_year]
    h_final = horses_top2[(horses_top2["year"] >= FIRST_YEAR) & (horses_top2["year"] <= year - 1)]
    h_test = horses_top2[horses_top2["year"] == year]
    hf = TOP2_FEATURES
    m1, rounds_b = _fit(h1[hf], _shuffle_horse(h1, placebo), valid=(h_tune[hf], h_tune["top2"]), seed=SEEDS[0])
    t_tune = _top2_normalize(h_tune, m1.predict(h_tune[hf]))
    q_tune = _pair_from_top2(tune, h_tune, t_tune)
    alpha_b = fit_alpha(tune["race_id"].to_numpy(), q_tune, tune["hit"].to_numpy(dtype=float))
    t_test = np.zeros(len(h_test))
    for seed in seeds:
        model, _ = _fit(h_final[hf], _shuffle_horse(h_final, placebo), rounds=rounds_b, seed=seed)
        t_test += _top2_normalize(h_test, model.predict(h_test[hf])) / len(seeds)
    out["B_top2"] = power_normalize(test["race_id"].to_numpy(), _pair_from_top2(test, h_test, t_test), alpha_b)
    info["B_rounds"], info["B_alpha"] = rounds_b, alpha_b

    # ---- C: ペア分類 -----------------------------------------------------------------------------------
    y1 = maybe_shuffle(step1_train)
    m1c, rounds_c = _fit(step1_train[feats], y1, valid=(tune[feats], tune["hit"]), seed=SEEDS[0])
    q_tune_c = m1c.predict(tune[feats])
    alpha_c = fit_alpha(tune["race_id"].to_numpy(), q_tune_c, tune["hit"].to_numpy(dtype=float))
    raw = np.zeros((len(seeds), len(test)))
    yf = maybe_shuffle(final_train)
    for i, seed in enumerate(seeds):
        model, _ = _fit(final_train[feats], yf, rounds=rounds_c, seed=seed)
        raw[i] = power_normalize(test["race_id"].to_numpy(), model.predict(test[feats]), alpha_c)
    out["C_pair_mean"] = raw.mean(axis=0)
    out["C_pair_std"] = raw.std(axis=0)
    info["C_rounds"], info["C_alpha"] = rounds_c, alpha_c
    if not placebo and extra_feature is None:
        gain = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
        info["C_top_gain"] = {k: round(float(v / gain.sum()), 4) for k, v in gain.head(8).items()}
    # 市場そのもの
    out["MKT_umaren"] = test["q_um"].to_numpy()
    return {"probs": out, "info": info, "test": test}


TOP2_FEATURES = ["lw", "lm", "edge", "rank_5min", "field_size", "p_v7_base", "log_ratio_30_to_5", "market_momentum_10_to_5",
                 "early_speed_style_score", "expected_pace_score", "pace_pressure", "jockey_eb_win_rate_365d", "trainer_win_rate_365d"]


def build_top2_horses(horses: pd.DataFrame, finish: pd.DataFrame) -> pd.DataFrame:
    h = horses.merge(finish, on=["race_id", "num"], how="left")
    h["top2"] = (h["finish_position"].fillna(99) <= 2).astype(int)
    h["lw"], h["lm"] = np.log(h["base_p_v8"]), np.log(h["p_mkt"])
    h["edge"] = h["lw"] - h["lm"]
    h["p_v7_base"] = h["base_p_v7"]
    return h


def _shuffle_horse(frame: pd.DataFrame, placebo: bool) -> np.ndarray:
    y = frame["top2"].to_numpy().copy()
    if placebo:
        rng = np.random.default_rng(2)
        for _, idx in frame.groupby("race_id").indices.items():
            y[idx] = rng.permutation(y[idx])
    return y


def _top2_normalize(frame: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    total = pd.Series(t).groupby(frame["race_id"].to_numpy()).transform("sum").to_numpy()
    return np.clip(t * 2.0 / np.maximum(total, 1e-9), 1e-6, 0.999)


def _pair_from_top2(pairs: pd.DataFrame, horses: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    lookup = pd.Series(t, index=pd.MultiIndex.from_arrays([horses["race_id"], horses["num"]]))
    ta = lookup.reindex(pd.MultiIndex.from_arrays([pairs["race_id"], pairs["a"]])).to_numpy()
    tb = lookup.reindex(pd.MultiIndex.from_arrays([pairs["race_id"], pairs["b"]])).to_numpy()
    value = ta * tb
    return value / pd.Series(value).groupby(pairs["race_id"].to_numpy()).transform("sum").to_numpy()


# ---------------------------------------------------------------------------------------------------------
# 購入戦略・外れ値・edge
# ---------------------------------------------------------------------------------------------------------


def bet_summary(bets: pd.DataFrame, races: int, seed: int = 20260922, draws: int = 2000) -> dict[str, object]:
    """bets: 1行 = 1点。列 race_id / cost / payout。回収率は少数の高配当で決まるので、外れ値依存の指標を必ず併記する。
    draws: race-level bootstrapの回数（既定2000。より多い回数が要る研究では引数で指定する。既定値は既存呼び出し元と互換）。"""
    if bets.empty:
        return {"bets": 0}
    cost, payout = float(bets["cost"].sum()), float(bets["payout"].sum())
    ranked = np.sort(bets["payout"].to_numpy())[::-1]

    def drop(n: int) -> float:
        return float((payout - ranked[:n].sum()) / cost * 100)

    per_race = bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum")).sort_index()
    streak = best = 0
    for won in (per_race["payout"] > 0).to_numpy():
        streak = 0 if won else streak + 1
        best = max(best, streak)
    rng = np.random.default_rng(seed)
    c, pz = per_race["cost"].to_numpy(), per_race["payout"].to_numpy()
    idx = rng.integers(0, len(c), size=(draws, len(c)))
    boot = pz[idx].sum(axis=1) / c[idx].sum(axis=1) * 100
    return {"bets": int(len(bets)), "races_bet": int(len(per_race)), "hits": int((bets["payout"] > 0).sum()),
            "hit_rate_pct": float((bets["payout"] > 0).mean() * 100), "roi_pct": float(payout / cost * 100),
            "max_payout_yen": float(ranked[0]), "roi_drop_top1": drop(1), "roi_drop_top5": drop(5), "roi_drop_top10": drop(10),
            "max_losing_streak_races": int(best), "roi_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}


def strategies(test: pd.DataFrame, p: np.ndarray, p_lower: np.ndarray | None, races: int, *, flat_per_race: float | None = None,
               rank_by_probability: bool = False, include_all_pairs: bool = False, ev_values: np.ndarray | None = None,
               ev_lower_values: np.ndarray | None = None) -> dict[str, object]:
    """事前に固定した戦略だけ。EV = 確率 × 5分前の馬連オッズ（EV_current）。払戻は確定オッズ（結果）で判定する。

    rank_by_probability: 市場そのものを基準にするとき、EV は全組で同じ値（払戻率 約0.775）になり順位が付かないので、
    確率の高い組から買う形にする（EV の閾値戦略は作らない）。
    include_all_pairs: 全組合せを買った場合の参考値（払戻率どおり約77.5% になるはず。ラベルと払戻の整合性の検査にも使う）。
    """
    frame = pd.DataFrame({"race_id": test["race_id"].to_numpy(),
                          "ev": ev_values if ev_values is not None else p * test["odds5"].to_numpy(),
                          "payout": test["hit"].to_numpy() * test["odds_final"].fillna(0).to_numpy() * BET_YEN})
    if p_lower is not None:
        frame["ev_lower"] = ev_lower_values if ev_lower_values is not None else p_lower * test["odds5"].to_numpy()
    score = pd.Series(p if rank_by_probability else frame["ev"].to_numpy(), index=frame.index)
    frame["rank"] = score.groupby(frame["race_id"]).rank(method="first", ascending=False)
    ok_final = test.groupby("race_id").apply(lambda g: bool(((g["hit"] == 0) | g["odds_final"].notna()).all()), include_groups=False)
    frame = frame[frame["race_id"].isin(ok_final[ok_final].index)]
    definitions = {"A_top1": frame["rank"] <= 1, "B_top3": frame["rank"] <= 3, "C_top5": frame["rank"] <= 5}
    if not rank_by_probability:
        definitions.update({"D_ev>=1.00": (frame["ev"] >= 1.00) & (frame["rank"] <= STRATEGY_CAP),
                            "E_ev>=1.05": (frame["ev"] >= 1.05) & (frame["rank"] <= STRATEGY_CAP),
                            "F_ev>=1.10": (frame["ev"] >= 1.10) & (frame["rank"] <= STRATEGY_CAP)})
    if include_all_pairs:
        definitions["Z_all_pairs(参考)"] = frame["rank"] >= 1
    if p_lower is not None:
        frame["rank_lower"] = frame.groupby("race_id")["ev_lower"].rank(method="first", ascending=False)
        definitions["G_evlower>=1.00"] = (frame["ev_lower"] >= 1.00) & (frame["rank_lower"] <= STRATEGY_CAP)
    result = {}
    n_races = frame["race_id"].nunique()
    for name, mask in definitions.items():
        bets = frame[mask][["race_id", "payout"]].copy()
        if flat_per_race:
            counts = bets.groupby("race_id")["payout"].transform("size")
            bets["cost"] = flat_per_race / counts
            bets["payout"] = bets["payout"] / BET_YEN * bets["cost"]
        else:
            bets["cost"] = float(BET_YEN)
        result[name] = bet_summary(bets, n_races)
    result["_races_evaluated"] = int(n_races)
    return result


EDGE_BINS = [-np.inf, -0.5, -0.2, 0.0, 0.2, 0.5, np.inf]      # log(AI確率 / 市場確率)。事前に固定
EDGE_LABELS = ["<-0.5", "-0.5~-0.2", "-0.2~0", "0~0.2", "0.2~0.5", ">0.5"]


def edge_table(test: pd.DataFrame, p: np.ndarray) -> dict[str, object]:
    edge = np.log(np.clip(p, FLOOR, 1) / test["q_um"].to_numpy())
    cut = pd.cut(edge, EDGE_BINS, labels=EDGE_LABELS)
    frame = pd.DataFrame({"bin": cut, "p": p, "q": test["q_um"].to_numpy(), "hit": test["hit"].to_numpy(),
                          "payout": test["hit"].to_numpy() * test["odds_final"].fillna(0).to_numpy() * BET_YEN})
    rows = []
    for label in EDGE_LABELS:
        part = frame[frame["bin"] == label]
        if part.empty:
            continue
        rows.append({"bin": label, "n": int(len(part)), "ai_mean_p": float(part["p"].mean()), "market_mean_p": float(part["q"].mean()),
                     "realized_rate": float(part["hit"].mean()), "realized_over_market": float(part["hit"].mean() / part["q"].mean()),
                     "calibration_gap": float(part["hit"].mean() - part["p"].mean()), "roi_ref_pct": float(part["payout"].sum() / (BET_YEN * len(part)) * 100)})
    ratios = [r["realized_over_market"] for r in rows]
    from scipy.stats import spearmanr
    rho = float(spearmanr(range(len(ratios)), ratios).statistic) if len(ratios) > 2 else float("nan")
    return {"bins": rows, "monotonic_spearman_realized_over_market": rho}
