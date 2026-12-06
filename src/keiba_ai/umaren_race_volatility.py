"""馬連V3: レース条件（競馬場・距離・時期）による「荒れやすさ」と、条件別threshold presetの研究。
**historical research のみ。本番（単勝v8・v9 shadow・run-timepoints・Cloudflare・dashboard・馬連forward・WIN5・
production prediction・現行馬連PL・PROJECTED-V3）には一切触れない。**

2段階に完全分離する:
  STAGE 1: 競馬場・距離・時期で荒れやすさが本当に異なるか（購入閾値は一切最適化しない）。
  STAGE 2: STAGE 1 で複数年再現する差が確認できた場合だけ、荒れやすさ→preset（HARD/NORMAL/VOLATILE、最大3種類）
           のmappingを研究する。再現性が無ければ現行 GLOBAL 30倍 / EV1.00 を維持する。

PIT: 荒れやすさscore（chaos score）は、そのレース自身の結果・払戻を一切使わず、評価年より前の年のレースだけで
fitした回帰（ridge。競馬場・距離帯・surface・夏・頭数帯・クラス＋事前固定の少数interaction）から作る。
preset mapping も評価年以前のデータだけで決める（expanding walk-forward）。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge

from keiba_ai import db
from keiba_ai.ids import JRA_PLACE_CODES
from keiba_ai.umaren_driver import size_group
from keiba_ai.umaren_runner import BET_YEN, EVAL_YEARS, FIRST_YEAR, REFERENCE_YEARS, bet_summary, load_finish, log
from keiba_ai.umaren_v3_30x import (MAX_POINTS, PRIMARY_EV_THRESHOLD, PRIMARY_ODDS_CAP, bets_from_selection, build_year_frame,
                                    select_candidates)

# ---------------------------------------------------------------------------------------------------------
# 事前固定（結果を見てから変えない）
# ---------------------------------------------------------------------------------------------------------

TRACKS: tuple[str, ...] = tuple(JRA_PLACE_CODES.values())        # 札幌 函館 福島 新潟 東京 中山 中京 京都 阪神 小倉
DISTANCE_BUCKETS: tuple[str, ...] = ("SHORT", "MILE", "MIDDLE", "LONG")   # <=1400 / 1500-1800 / 1900-2200 / >=2300
SIZE_BUCKETS: tuple[str, ...] = ("<=10頭", "11-14頭", "15-18頭")
CLASS_GROUPS: tuple[str, ...] = ("未勝利", "1-3勝", "OP/L", "G3", "G2", "G1")
SEASON_BUCKETS: tuple[str, ...] = ("Jan-Feb", "Mar-Jun", "SUMMER", "Sep-Nov", "Dec")
HIGH_PAYOUT_THRESHOLDS: tuple[int, ...] = (5000, 10000, 30000)
# §10: 事前に確認するinteractionだけ（全組合せ探索はしない）
NAMED_INTERACTIONS: tuple[tuple[str, str], ...] = (("SUMMER", "SHORT"), ("SUMMER", "小倉"), ("SUMMER", "中山"),
                                                   ("SHORT", "小倉"), ("SHORT", "中山"))
MIN_RACES_TRACK_DISTANCE = 300     # 競馬場×距離帯セルを表に出す最小レース数（pool）
MIN_RACES_PER_YEAR = 60            # 年別の方向判定に使う最小レース数
# 回帰の参照カテゴリ（最大級のものを基準にする。結果を見てから変えない）
REF_TRACK, REF_DISTANCE, REF_SURFACE, REF_SIZE, REF_CLASS = "東京", "MILE", "芝", "11-14頭", "1-3勝"
RIDGE_ALPHA = 1.0
HIGH_PAYOUT_FOR_LOGIT = 10000
# STAGE 2 preset（§15: まずオッズ上限だけ。EVは全て1.00固定）
PRESET_CAPS: dict[str, float] = {"HARD": 24.0, "NORMAL": 30.0, "VOLATILE": 36.0}
PRESET_EV_CANDIDATES: tuple[float, ...] = (0.98, 1.00, 1.02)     # §16: cap presetで再現性ある改善が出た場合のみ
GLOBAL_PARAMS = {"odds_cap": PRIMARY_ODDS_CAP, "ev_threshold": PRIMARY_EV_THRESHOLD}
BOOTSTRAP_DRAWS = 2000
PAIRED_DRAWS = 5000


# ---------------------------------------------------------------------------------------------------------
# 条件の定義
# ---------------------------------------------------------------------------------------------------------


def distance_bucket(distance_m: float) -> str:
    if distance_m <= 1400:
        return "SHORT"
    if distance_m <= 1800:
        return "MILE"
    if distance_m <= 2200:
        return "MIDDLE"
    return "LONG"


def class_group(race_class: str) -> str:
    if race_class in ("新馬", "未勝利"):
        return "未勝利"
    if race_class in ("1勝クラス", "2勝クラス", "3勝クラス"):
        return "1-3勝"
    if race_class in ("オープン", "オープン/リステッド"):
        return "OP/L"
    if race_class == "オープン/G3":
        return "G3"
    if race_class == "オープン/G2":
        return "G2"
    if race_class == "オープン/G1":
        return "G1"
    return "G3" if "重賞" in str(race_class) else "OP/L"


def summer_window(year: int) -> tuple[date, date]:
    """primary定義: 6月最終週の開催開始（6月最後の土曜）〜 8月最終週の開催終了（8月最後の土曜の翌日曜。9/1になり得る）。"""
    june30 = date(year, 6, 30)
    start = june30 - timedelta(days=(june30.weekday() - 5) % 7)
    aug31 = date(year, 8, 31)
    end = aug31 - timedelta(days=(aug31.weekday() - 5) % 7) + timedelta(days=1)
    return start, end


def is_summer(race_date: str) -> bool:
    d = date.fromisoformat(race_date)
    start, end = summer_window(d.year)
    return start <= d <= end


def season_bucket(race_date: str) -> str:
    if is_summer(race_date):
        return "SUMMER"
    month = int(race_date[5:7])
    if month <= 2:
        return "Jan-Feb"
    if month <= 6:
        return "Mar-Jun"
    if month == 12:
        return "Dec"
    return "Sep-Nov"     # 7〜11月のうちSUMMER外（夏前の7月頭・夏明けの8月末〜9月頭を含む）


# ---------------------------------------------------------------------------------------------------------
# レース単位フレーム（荒れやすさの記述指標。§2 A〜D）
# ---------------------------------------------------------------------------------------------------------


def _entropy(q: np.ndarray) -> float:
    q = np.clip(np.asarray(q, dtype=float), 1e-12, 1.0)
    q = q / q.sum()
    return float(-(q * np.log(q)).sum())


def build_race_frame(pairs: pd.DataFrame, horses: pd.DataFrame, finish: pd.DataFrame) -> pd.DataFrame:
    """1行=1レース。pairs（馬連組合せ表。払戻・市場pair確率）と horses（market_edge_data。競馬場・距離・surface・
    クラス・日付・5分前人気）と finish（着順。結果指標にだけ使う）から作る。"""
    # --- 払戻・的中pairの市場順位・市場の不確実性（pairs）
    hit = pairs[pairs["hit"] == 1]
    per_hit = hit.groupby("race_id").agg(payout_yen=("odds_final", lambda s: float(s.mean()) * BET_YEN),
                                        hit_pair_market_rank=("um_rank_in_race", "min"), hit_pair_pop5=("pop5", "min"))
    grp = pairs.groupby("race_id")
    market = pd.DataFrame({"entropy": grp["q_um"].apply(lambda s: _entropy(s.to_numpy())),
                           "top1_concentration": grp["q_um"].max(),
                           "top3_concentration": grp["q_um"].apply(lambda s: float(np.sort(s.to_numpy())[-3:].sum())),
                           "field_size_real": grp["field_size_real"].first(), "n_horses": grp["n_horses"].first().round().astype(int),
                           "year": grp["year"].first()})
    race = market.join(per_hit, how="inner")

    # --- 条件（horses）。レース内で共通の値
    h = horses[["race_id", "race_date", "place_code", "distance_m", "surface", "race_class", "horse_number", "rank_5min"]].copy()
    meta = h.groupby("race_id").agg(race_date=("race_date", "first"), place_code=("place_code", "first"),
                                    distance_m=("distance_m", "first"), surface=("surface", "first"), race_class=("race_class", "first"))
    race = race.join(meta, how="inner")

    # --- 人気馬の信頼性（着順は結果。指標の計算にだけ使う）
    h["num"] = h["horse_number"].astype(int)
    hf = h.merge(finish, on=["race_id", "num"], how="left")
    hf = hf[hf["race_id"].isin(race.index)]
    fav = hf.groupby("race_id").apply(_favorite_metrics, include_groups=False)
    race = race.join(fav, how="inner")

    race = race.reset_index()
    race["track"] = race["place_code"].map(JRA_PLACE_CODES)
    race["distance_bucket"] = race["distance_m"].map(distance_bucket)
    race["size_bucket"] = race["n_horses"].map(size_group)
    race["class_group"] = race["race_class"].map(class_group)
    race["summer"] = race["race_date"].map(is_summer)
    race["season"] = race["race_date"].map(season_bucket)
    race["log_payout"] = np.log(race["payout_yen"])
    for thr in HIGH_PAYOUT_THRESHOLDS:
        race[f"high_{thr}"] = (race["payout_yen"] >= thr).astype(int)
    return race.sort_values("race_id").reset_index(drop=True)


def _favorite_metrics(g: pd.DataFrame) -> pd.Series:
    fp = g["finish_position"]
    rank = g["rank_5min"]
    first = g[fp == 1]
    second = g[fp == 2]
    fav1 = g[rank == 1]
    top2_set = set(g[fp <= 2]["rank_5min"].dropna().astype(int).tolist())
    fav1_win = float((first["rank_5min"] == 1).any()) if len(first) else np.nan
    fav1_top2 = float((fav1["finish_position"] <= 2).any()) if len(fav1) else np.nan
    return pd.Series({
        "fav1_win": fav1_win, "fav1_top2": fav1_top2,
        "top2pop_in_top2": float(len(top2_set & {1, 2}) > 0),
        "top3_only_pair": float(len(top2_set) >= 2 and top2_set <= {1, 2, 3}),
        "winner_pop": float(first["rank_5min"].min()) if len(first) else np.nan,
        "second_pop": float(second["rank_5min"].min()) if len(second) else np.nan,
        "hit_pair_pop_sum": float(sum(sorted(top2_set)[:2])) if len(top2_set) >= 2 else np.nan,
    })


def load_race_frame(pairs_cache: str = "data/umaren/pairs_cache.pkl", data_path: str = "data/snapshots/market_edge_data.pkl",
                    db_path: str | Path = db.DEFAULT_DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs, _ = pd.read_pickle(pairs_cache)
    horses = pd.read_pickle(data_path)
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        finish = load_finish(conn)
    finally:
        conn.close()
    return build_race_frame(pairs, horses, finish), pairs


# ---------------------------------------------------------------------------------------------------------
# STAGE 1: 記述統計・統制・年別・bootstrap
# ---------------------------------------------------------------------------------------------------------

METRIC_COLUMNS = ("fav1_win", "fav1_top2", "top2pop_in_top2", "top3_only_pair", "winner_pop", "second_pop", "hit_pair_pop_sum",
                  "hit_pair_market_rank", "entropy", "top1_concentration", "top3_concentration")


def describe_group(part: pd.DataFrame) -> dict[str, object]:
    if len(part) == 0:
        return {"races": 0}
    pay = part["payout_yen"].to_numpy(dtype=float)
    out: dict[str, object] = {"races": int(len(part)), "payout_median": float(np.median(pay)), "log_payout_mean": float(np.log(pay).mean()),
                              "payout_p75": float(np.quantile(pay, 0.75)), "payout_p90": float(np.quantile(pay, 0.90)),
                              "payout_p95": float(np.quantile(pay, 0.95))}
    for thr in HIGH_PAYOUT_THRESHOLDS:
        out[f"high_{thr}_rate"] = float(part[f"high_{thr}"].mean())
    for col in METRIC_COLUMNS:
        out[f"{col}_mean"] = float(part[col].mean())
    return out


def group_table(race: pd.DataFrame, by: str | list[str], years: tuple[int, ...] | None = None) -> dict[str, dict]:
    part = race if years is None else race[race["year"].isin(years)]
    keys = [by] if isinstance(by, str) else list(by)
    out = {}
    for label, sub in part.groupby(keys, observed=True):
        name = label if isinstance(label, str) else "×".join(str(x) for x in label)
        out[str(name)] = describe_group(sub)
    return out


def year_by_year_table(race: pd.DataFrame, by: str | list[str], years: tuple[int, ...]) -> dict[str, dict[str, dict]]:
    return {str(year): group_table(race, by, (year,)) for year in years}


def bootstrap_group_vs_rest(race: pd.DataFrame, mask: np.ndarray, metric: str = "log_payout", draws: int = BOOTSTRAP_DRAWS,
                            seed: int = 20260927) -> dict[str, object]:
    """group（mask）と rest の metric平均の差を、レース単位bootstrapで見る（§11/§13）。"""
    a = race.loc[mask, metric].dropna().to_numpy(dtype=float)
    b = race.loc[~mask, metric].dropna().to_numpy(dtype=float)
    if len(a) == 0 or len(b) == 0:
        return {"n_group": int(len(a)), "n_rest": int(len(b))}
    rng = np.random.default_rng(seed)
    ma = a[rng.integers(0, len(a), size=(draws, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), size=(draws, len(b)))].mean(axis=1)
    diff = ma - mb
    return {"n_group": int(len(a)), "n_rest": int(len(b)), "group_mean": float(a.mean()), "rest_mean": float(b.mean()),
            "diff": float(a.mean() - b.mean()), "diff_ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}


def factor_masks(race: pd.DataFrame) -> dict[str, np.ndarray]:
    """年別方向一致・bootstrapで追う主要因子（事前固定）: 各競馬場（vs他場）、各距離帯（vs他）、SUMMER（vs非SUMMER）。"""
    masks: dict[str, np.ndarray] = {}
    for track in TRACKS:
        masks[f"track={track}"] = (race["track"] == track).to_numpy()
    for bucket in DISTANCE_BUCKETS:
        masks[f"distance={bucket}"] = (race["distance_bucket"] == bucket).to_numpy()
    masks["summer=True"] = race["summer"].to_numpy(dtype=bool)
    return masks


def interaction_masks(race: pd.DataFrame) -> dict[str, np.ndarray]:
    def one(term: str) -> np.ndarray:
        if term == "SUMMER":
            return race["summer"].to_numpy(dtype=bool)
        if term in DISTANCE_BUCKETS:
            return (race["distance_bucket"] == term).to_numpy()
        return (race["track"] == term).to_numpy()

    return {f"{a}×{b}": one(a) & one(b) for a, b in NAMED_INTERACTIONS}


def year_consistency(race: pd.DataFrame, masks: dict[str, np.ndarray], years: tuple[int, ...] = EVAL_YEARS,
                     metric: str = "log_payout", draws: int = 500) -> dict[str, dict]:
    """各因子について、年ごとの group−rest 差（bootstrap CI付き）と、符号の一致・pooled CIをまとめる（§11・§13）。"""
    out = {}
    year_arr = race["year"].to_numpy()
    for name, mask in masks.items():
        per_year = {}
        signs = []
        for year in years:
            ymask = year_arr == year
            sub = race[ymask]
            res = bootstrap_group_vs_rest(sub, mask[ymask], metric, draws=draws)
            per_year[str(year)] = res
            if res.get("n_group", 0) >= MIN_RACES_PER_YEAR and "diff" in res:
                signs.append(np.sign(res["diff"]))
        pooled_mask = np.isin(year_arr, years)
        pooled = bootstrap_group_vs_rest(race[pooled_mask], mask[pooled_mask], metric, draws=draws)
        consistent = len(signs) == len(years) and len(set(signs)) == 1 and signs[0] != 0
        ci = pooled.get("diff_ci95")
        out[name] = {"per_year": per_year, "pooled": pooled, "years_with_enough_data": len(signs),
                     "consistent_sign_all_years": bool(consistent),
                     "pooled_ci_excludes_zero": bool(ci is not None and (ci[0] > 0 or ci[1] < 0)),
                     "direction": ("荒れる" if pooled.get("diff", 0) > 0 else "堅い")}
    return out


# ---------------------------------------------------------------------------------------------------------
# STAGE 1: 回帰（ridge / logistic。統制つき。§12）と chaos score（§3・§23）
# ---------------------------------------------------------------------------------------------------------


def design_matrix(race: pd.DataFrame) -> pd.DataFrame:
    """one-hot（参照カテゴリ落とし）＋事前固定の5 interaction。列の集合は固定（fit/predictで揃える）。"""
    x = pd.DataFrame(index=race.index)
    for track in TRACKS:
        if track != REF_TRACK:
            x[f"track={track}"] = (race["track"] == track).astype(float)
    for bucket in DISTANCE_BUCKETS:
        if bucket != REF_DISTANCE:
            x[f"distance={bucket}"] = (race["distance_bucket"] == bucket).astype(float)
    x["surface=ダート"] = (race["surface"] != REF_SURFACE).astype(float)
    x["summer"] = race["summer"].astype(float)
    for size in SIZE_BUCKETS:
        if size != REF_SIZE:
            x[f"size={size}"] = (race["size_bucket"] == size).astype(float)
    for cls in CLASS_GROUPS:
        if cls != REF_CLASS:
            x[f"class={cls}"] = (race["class_group"] == cls).astype(float)
    for name, mask in interaction_masks(race).items():
        x[f"int:{name}"] = mask.astype(float)
    return x


def fit_volatility_regression(race: pd.DataFrame, target: str = "log_payout") -> dict[str, object]:
    x = design_matrix(race)
    if target == "high_payout":
        y = (race["payout_yen"] >= HIGH_PAYOUT_FOR_LOGIT).astype(int).to_numpy()
        model = LogisticRegression(C=1.0, max_iter=1000).fit(x.to_numpy(), y)
        coef = dict(zip(x.columns, model.coef_[0].tolist()))
        intercept = float(model.intercept_[0])
    else:
        y = race[target].to_numpy(dtype=float)
        model = Ridge(alpha=RIDGE_ALPHA).fit(x.to_numpy(), y)
        coef = dict(zip(x.columns, model.coef_.tolist()))
        intercept = float(model.intercept_)
    return {"model": model, "columns": list(x.columns), "coef": coef, "intercept": intercept, "n": int(len(race)), "target": target}


def bootstrap_regression_coefs(race: pd.DataFrame, target: str = "log_payout", draws: int = 300,
                               seed: int = 20260927) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    x = design_matrix(race).to_numpy()
    y = race[target].to_numpy(dtype=float) if target != "high_payout" else (race["payout_yen"] >= HIGH_PAYOUT_FOR_LOGIT).astype(int).to_numpy()
    cols = list(design_matrix(race).columns)
    coefs = np.zeros((draws, x.shape[1]))
    for i in range(draws):
        idx = rng.integers(0, len(race), len(race))
        if target == "high_payout":
            if len(np.unique(y[idx])) < 2:
                continue
            coefs[i] = LogisticRegression(C=1.0, max_iter=1000).fit(x[idx], y[idx]).coef_[0]
        else:
            coefs[i] = Ridge(alpha=RIDGE_ALPHA).fit(x[idx], y[idx]).coef_
    return {c: {"mean": float(coefs[:, j].mean()), "lo": float(np.quantile(coefs[:, j], 0.025)),
                "hi": float(np.quantile(coefs[:, j], 0.975))} for j, c in enumerate(cols)}


def regression_year_consistency(race: pd.DataFrame, years: tuple[int, ...] = EVAL_YEARS, target: str = "log_payout") -> dict[str, dict]:
    """年ごとに単独で回帰し、係数の符号が年で揃うか（統制後の再現性。§11・§12）。"""
    fits = {str(year): fit_volatility_regression(race[race["year"] == year], target)["coef"] for year in years}
    cols = list(next(iter(fits.values())).keys())
    out = {}
    for c in cols:
        vals = [fits[str(y)][c] for y in years]
        signs = {int(np.sign(v)) for v in vals}
        out[c] = {"per_year": {str(y): float(v) for y, v in zip(years, vals)}, "consistent_sign": len(signs) == 1 and 0 not in signs}
    return out


def chaos_score_walk_forward(race: pd.DataFrame, years: tuple[int, ...]) -> pd.DataFrame:
    """評価年 Y の各レースに、FIRST_YEAR〜Y-1 のレースだけでfitしたridge（log払戻）の予測値を chaos_score として付ける。
    tercile境界も学習年の予測値から決める（評価年のデータは境界にも使わない）。§3・§18。"""
    parts = []
    for year in years:
        train = race[(race["year"] >= FIRST_YEAR) & (race["year"] <= year - 1)]
        test = race[race["year"] == year].copy()
        assert len(train) > 0 and train["year"].max() < year
        fit = fit_volatility_regression(train, "log_payout")
        cols = fit["columns"]
        train_pred = fit["model"].predict(design_matrix(train)[cols].to_numpy())
        lo, hi = float(np.quantile(train_pred, 1 / 3)), float(np.quantile(train_pred, 2 / 3))
        test["chaos_score"] = fit["model"].predict(design_matrix(test)[cols].to_numpy())
        test["preset"] = np.where(test["chaos_score"] < lo, "HARD", np.where(test["chaos_score"] > hi, "VOLATILE", "NORMAL"))
        test["chaos_cut_lo"], test["chaos_cut_hi"] = lo, hi
        test["chaos_train_years"] = f"{FIRST_YEAR}-{year - 1}"
        parts.append(test)
    return pd.concat(parts, ignore_index=True)


def chaos_score_oos_evaluation(scored: pd.DataFrame, years: tuple[int, ...]) -> dict[str, object]:
    """§23: chaos scoreの上位群ほど実際に荒れているか（out-of-sample）。tercile別の実現指標と単調性。"""
    out: dict[str, object] = {}
    for year in years:
        sub = scored[scored["year"] == year]
        rows = {}
        for preset in ("HARD", "NORMAL", "VOLATILE"):
            part = sub[sub["preset"] == preset]
            rows[preset] = describe_group(part)
        rho = spearmanr(sub["chaos_score"], sub["log_payout"]).statistic if len(sub) > 10 else None
        rho_fav = spearmanr(sub["chaos_score"], sub["fav1_win"].fillna(0)).statistic if len(sub) > 10 else None
        means = [rows[p].get("log_payout_mean") for p in ("HARD", "NORMAL", "VOLATILE")]
        monotonic = all(rows[p]["races"] > 0 for p in rows) and means[0] < means[1] < means[2]
        out[str(year)] = {"by_preset": rows, "spearman_score_vs_log_payout": float(rho) if rho is not None else None,
                          "spearman_score_vs_fav1_win": float(rho_fav) if rho_fav is not None else None,
                          "monotonic_log_payout_HARD_lt_NORMAL_lt_VOLATILE": bool(monotonic)}
    return out


# ---------------------------------------------------------------------------------------------------------
# STAGE 1 成功条件（§13）を機械的に判定する
# ---------------------------------------------------------------------------------------------------------


def stage1_gate(consistency: dict[str, dict], reg_consistency: dict[str, dict], reg_boot: dict[str, dict],
                oos: dict[str, object], years: tuple[int, ...] = EVAL_YEARS) -> dict[str, object]:
    """preset研究へ進む条件: 競馬場/距離/時期のうち少なくとも1因子が
      (a) 単純集計で formal全年の方向が一致し pooled bootstrap CI が0を除く、
      (b) 統制つき回帰でも年別符号が一致し pooled回帰係数のbootstrap CIが0を除く、
      (c) chaos score が formal全年で out-of-sample に単調（HARD<NORMAL<VOLATILE）。"""
    factors = {}
    for name, res in consistency.items():
        reg_name = name.replace("summer=True", "summer")
        reg = reg_consistency.get(reg_name, {})
        boot = reg_boot.get(reg_name, {})
        reg_ci_ok = bool(boot and (boot["lo"] > 0 or boot["hi"] < 0))
        factors[name] = {"simple_consistent": res["consistent_sign_all_years"], "simple_pooled_ci_excludes_zero": res["pooled_ci_excludes_zero"],
                         "regression_consistent": bool(reg.get("consistent_sign", False)), "regression_ci_excludes_zero": reg_ci_ok,
                         "passes": bool(res["consistent_sign_all_years"] and res["pooled_ci_excludes_zero"]
                                        and reg.get("consistent_sign", False) and reg_ci_ok)}
    oos_ok = all(oos[str(y)]["monotonic_log_payout_HARD_lt_NORMAL_lt_VOLATILE"] for y in years)
    passing = [k for k, v in factors.items() if v["passes"]]
    return {"factors": factors, "factors_passing": passing, "chaos_oos_monotonic_all_formal_years": oos_ok,
            "proceed_to_stage2": bool(passing) and oos_ok}


# ---------------------------------------------------------------------------------------------------------
# STAGE 2: preset戦略（GLOBAL vs PRESET）。同一pair_probability・同一PROJECTED-V3、違いはthreshold presetだけ
# ---------------------------------------------------------------------------------------------------------


def select_with_presets(frame: pd.DataFrame, preset_by_race: pd.Series, caps: dict[str, float] = PRESET_CAPS,
                        ev_by_preset: dict[str, float] | None = None, max_points: int = MAX_POINTS) -> pd.DataFrame:
    """レースごとに preset（発走前に決まった HARD/NORMAL/VOLATILE）に応じたオッズ上限で select_candidates を回す。
    選定は predicted_final_odds / ev_projected だけ（odds_final・hit は参照しない。select_candidates と同じ）。"""
    ev_by_preset = ev_by_preset or {k: PRIMARY_EV_THRESHOLD for k in caps}
    preset = frame["race_id"].map(preset_by_race)
    parts = []
    for name, cap in caps.items():
        sub = frame[preset == name]
        if sub.empty:
            continue
        parts.append(select_candidates(sub, odds_cap=cap, ev_threshold=ev_by_preset[name], max_points=max_points))
    if not parts:
        return frame.iloc[0:0].assign(ev_rank=pd.Series(dtype=float))
    return pd.concat(parts, ignore_index=True)


def strategy_metrics(bets: pd.DataFrame, target_races: pd.Series | np.ndarray, race_year: pd.Series,
                     draws: int = BOOTSTRAP_DRAWS) -> dict[str, object]:
    """§20〜§22 の指標一式。bets: 1行=1点（race_id/cost/payout）。target_races: 対象レース全体（見送り含む）。
    race_year: race_id -> 年 のSeries（年別ROI・worst-year用）。"""
    target = pd.Index(pd.unique(target_races))
    n_races = int(len(target))
    if bets.empty:
        return {"races": n_races, "bets": 0}
    summary = bet_summary(bets[["race_id", "cost", "payout"]], n_races, draws=draws)
    cost, payout = float(bets["cost"].sum()), float(bets["payout"].sum())
    per_race = bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum")).reindex(target, fill_value=0.0).sort_index()
    profit = (per_race["payout"] - per_race["cost"]).to_numpy()
    cum = np.cumsum(profit)      # race_idは日付から始まるので時系列順
    drawdown = float((np.maximum.accumulate(cum) - cum).max()) if len(cum) else 0.0
    ranked = np.sort(bets["payout"].to_numpy())[::-1]
    share = {f"top{n}_payout_share": float(ranked[:n].sum() / payout) if payout > 0 else None for n in (1, 5, 10)}
    yr = bets["race_id"].map(race_year)
    by_year = {}
    for y, part in bets.groupby(yr):
        by_year[str(int(y))] = {"bets": int(len(part)), "roi_pct": float(part["payout"].sum() / part["cost"].sum() * 100),
                                "profit_yen": float(part["payout"].sum() - part["cost"].sum())}
    rng = np.random.default_rng(20260927)
    c, pz = per_race["cost"].to_numpy(), per_race["payout"].to_numpy()
    idx = rng.integers(0, len(c), size=(draws, len(c)))
    sum_c = c[idx].sum(axis=1)
    boot_roi = pz[idx].sum(axis=1) / np.where(sum_c == 0, np.nan, sum_c) * 100
    boot_roi = boot_roi[np.isfinite(boot_roi)]
    return {"races": n_races, "purchased_races": int(len(per_race[per_race["cost"] > 0])), "bets": int(len(bets)),
            "hits": int((bets["payout"] > 0).sum()), "hit_rate_pct": summary["hit_rate_pct"], "roi_pct": summary["roi_pct"],
            "profit_yen": payout - cost, "stake_yen": cost, "avg_bets_per_race": float(len(bets) / n_races),
            "avg_bets_per_purchased_race": float(len(bets) / max(1, int((per_race["cost"] > 0).sum()))),
            "max_losing_streak_races": summary["max_losing_streak_races"], "roi_ci95": summary["roi_ci95"],
            "roi_ci95_width": float(summary["roi_ci95"][1] - summary["roi_ci95"][0]), "roi_bootstrap_std": float(boot_roi.std()),
            "profit_per_race_std": float(profit.std()), "max_drawdown_yen": drawdown,
            "roi_drop_top1": summary["roi_drop_top1"], "roi_drop_top5": summary["roi_drop_top5"], "roi_drop_top10": summary["roi_drop_top10"],
            "max_payout_yen": summary["max_payout_yen"], **share, "by_year": by_year,
            "worst_year_roi_pct": min((v["roi_pct"] for v in by_year.values()), default=None)}


def paired_roi_bootstrap(bets_a: pd.DataFrame, bets_b: pd.DataFrame, target_races: np.ndarray, draws: int = PAIRED_DRAWS,
                         seed: int = 20260927) -> dict[str, float]:
    target = pd.Index(pd.unique(target_races))

    def per_race(bets: pd.DataFrame) -> pd.DataFrame:
        if bets.empty:
            return pd.DataFrame({"cost": 0.0, "payout": 0.0}, index=target)
        return bets.groupby("race_id").agg(cost=("cost", "sum"), payout=("payout", "sum")).reindex(target, fill_value=0.0)

    a, b = per_race(bets_a), per_race(bets_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(target), size=(draws, len(target)))
    ca, pa, cb, pb = a["cost"].to_numpy()[idx], a["payout"].to_numpy()[idx], b["cost"].to_numpy()[idx], b["payout"].to_numpy()[idx]
    sa, sb = ca.sum(axis=1), cb.sum(axis=1)
    roi_a = pa.sum(axis=1) / np.where(sa == 0, np.nan, sa) * 100
    roi_b = pb.sum(axis=1) / np.where(sb == 0, np.nan, sb) * 100
    diff = roi_a - roi_b
    diff = diff[np.isfinite(diff)]
    return {"mean": float(diff.mean()), "lo": float(np.quantile(diff, 0.025)), "hi": float(np.quantile(diff, 0.975)), "draws": int(len(diff))}


def build_v3_frames(pairs: pd.DataFrame, years: tuple[int, ...]) -> dict[int, pd.DataFrame]:
    """既存Bモデル（PROJECTED-V3）の年別再現。umaren_v3_30x.build_year_frame をそのまま使う（再学習・変更なし）。"""
    return {year: build_year_frame(pairs, year) for year in years}


def compare_global_vs_preset(frames: dict[int, pd.DataFrame], scored: pd.DataFrame, years: tuple[int, ...],
                             caps: dict[str, float] = PRESET_CAPS, ev_by_preset: dict[str, float] | None = None,
                             draws: int = BOOTSTRAP_DRAWS, paired_draws: int = PAIRED_DRAWS) -> dict[str, object]:
    """§19〜§22: A. GLOBAL（30倍/EV1.00）vs B. PRESET（HARD/NORMAL/VOLATILE）。同一frame・同一対象レース。"""
    frame = pd.concat([frames[y] for y in years], ignore_index=True)
    target = frame["race_id"].unique()
    # レース単位フレーム側で落ちたレース（結合で欠けた少数）は preset 未定義になる。GLOBALと同じ NORMAL（30倍）扱いにして
    # 「PRESET側だけ見送る」不公平を作らない。件数はJSONに残す。
    preset_by_race = scored.set_index("race_id")["preset"].reindex(target)
    missing = int(preset_by_race.isna().sum())
    preset_by_race = preset_by_race.fillna("NORMAL")
    race_year = frame.drop_duplicates("race_id").set_index("race_id")["year_eval"]
    bets_global = bets_from_selection(select_candidates(frame, **GLOBAL_PARAMS))
    bets_preset = bets_from_selection(select_with_presets(frame, preset_by_race, caps, ev_by_preset))
    result: dict[str, object] = {"years": list(years), "caps": caps, "ev_by_preset": ev_by_preset or {k: PRIMARY_EV_THRESHOLD for k in caps},
                                 "races_without_preset_treated_as_NORMAL": missing,
                                 "GLOBAL": strategy_metrics(bets_global, target, race_year, draws),
                                 "PRESET": strategy_metrics(bets_preset, target, race_year, draws),
                                 "paired_roi_diff_preset_minus_global": paired_roi_bootstrap(bets_preset, bets_global, target, paired_draws)}
    per_preset = {}
    preset_of_race = pd.Series(target, index=target).map(preset_by_race)
    for name in caps:
        races_in = preset_of_race[preset_of_race == name].index.to_numpy()
        sub_bets = bets_preset[bets_preset["race_id"].isin(races_in)]
        sub_global = bets_global[bets_global["race_id"].isin(races_in)]
        per_preset[name] = {"PRESET": strategy_metrics(sub_bets, races_in, race_year, draws),
                            "GLOBAL_same_races": strategy_metrics(sub_global, races_in, race_year, draws),
                            "paired_roi_diff": paired_roi_bootstrap(sub_bets, sub_global, races_in, paired_draws) if len(races_in) else None}
    result["by_preset"] = per_preset
    return result


def ev_second_stage(frames: dict[int, pd.DataFrame], scored: pd.DataFrame, years: tuple[int, ...], base_ev: float = PRIMARY_EV_THRESHOLD,
                    draws: int = 1000) -> dict[str, object]:
    """§16: cap presetで改善が出た場合だけ。presetごとにEV閾値を 0.98/1.00/1.02 の3候補で比べる（自由な閾値は持たせない）。"""
    out = {}
    for name in PRESET_CAPS:
        rows = {}
        for ev in PRESET_EV_CANDIDATES:
            ev_map = {k: base_ev for k in PRESET_CAPS}
            ev_map[name] = ev
            res = compare_global_vs_preset(frames, scored, years, PRESET_CAPS, ev_map, draws=draws, paired_draws=draws)
            rows[str(ev)] = {"roi_pct": res["PRESET"]["roi_pct"], "roi_ci95": res["PRESET"]["roi_ci95"], "bets": res["PRESET"]["bets"],
                             "paired_vs_global": res["paired_roi_diff_preset_minus_global"]}
        out[name] = rows
    return out


# ---------------------------------------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------------------------------------


def run_stage1(race: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    formal = EVAL_YEARS
    all_years = (*EVAL_YEARS, *REFERENCE_YEARS)
    result: dict[str, object] = {"definitions": {
        "distance_buckets": "SHORT<=1400 / MILE 1500-1800 / MIDDLE 1900-2200 / LONG>=2300",
        "summer": "6月最後の土曜〜8月最後の土曜の翌日曜（各年）", "summer_windows": {str(y): [str(d) for d in summer_window(y)] for y in all_years},
        "size_buckets": list(SIZE_BUCKETS), "class_groups": list(CLASS_GROUPS), "high_payout_thresholds": list(HIGH_PAYOUT_THRESHOLDS),
        "popularity": "5分前単勝人気(rank_5min)", "payout": "的中馬連の確定オッズ×100円（同着は平均）"}}
    result["races_by_year"] = {int(k): int(v) for k, v in race.groupby("year").size().items()}
    result["track"] = {"pooled_formal": group_table(race, "track", formal), "by_year": year_by_year_table(race, "track", all_years),
                       "by_surface_formal": group_table(race, ["track", "surface"], formal),
                       "by_size_formal": group_table(race, ["track", "size_bucket"], formal)}
    result["distance"] = {"pooled_formal": group_table(race, "distance_bucket", formal), "by_year": year_by_year_table(race, "distance_bucket", all_years),
                          "by_surface_formal": group_table(race, ["distance_bucket", "surface"], formal),
                          "by_size_formal": group_table(race, ["distance_bucket", "size_bucket"], formal)}
    result["summer"] = {"pooled_formal": group_table(race, "summer", formal), "by_year": year_by_year_table(race, "summer", all_years),
                        "by_surface_formal": group_table(race, ["summer", "surface"], formal),
                        "by_size_formal": group_table(race, ["summer", "size_bucket"], formal),
                        "season_buckets_formal": group_table(race, "season", formal)}
    result["surface"] = group_table(race, "surface", formal)
    result["size"] = group_table(race, "size_bucket", formal)
    result["class"] = {"pooled_formal": group_table(race, "class_group", formal), "by_year": year_by_year_table(race, "class_group", all_years)}
    inter = interaction_masks(race)
    result["interactions"] = {name: {"pooled_formal": describe_group(race[mask & race["year"].isin(formal).to_numpy()]),
                                     "by_year": {str(y): describe_group(race[mask & (race["year"] == y).to_numpy()]) for y in all_years}}
                              for name, mask in inter.items()}
    td = group_table(race, ["track", "distance_bucket"], formal)
    result["track_x_distance_formal"] = {k: v for k, v in td.items() if v.get("races", 0) >= MIN_RACES_TRACK_DISTANCE}
    result["year_consistency_simple"] = year_consistency(race, factor_masks(race), formal)
    result["year_consistency_interactions"] = year_consistency(race, inter, formal)
    pooled_formal = race[race["year"].isin(formal)]
    result["regression"] = {
        "log_payout_pooled_formal": {k: v for k, v in fit_volatility_regression(pooled_formal, "log_payout").items() if k != "model"},
        "high_payout_pooled_formal": {k: v for k, v in fit_volatility_regression(pooled_formal, "high_payout").items() if k != "model"},
        "log_payout_bootstrap_ci": bootstrap_regression_coefs(pooled_formal, "log_payout"),
        "log_payout_year_consistency": regression_year_consistency(race, formal, "log_payout"),
        "high_payout_year_consistency": regression_year_consistency(race, formal, "high_payout")}
    scored = chaos_score_walk_forward(race, all_years)
    result["chaos_score_oos"] = chaos_score_oos_evaluation(scored, all_years)
    result["chaos_cutoffs"] = {str(y): {"lo": float(scored[scored["year"] == y]["chaos_cut_lo"].iloc[0]),
                                        "hi": float(scored[scored["year"] == y]["chaos_cut_hi"].iloc[0]),
                                        "preset_counts": scored[scored["year"] == y]["preset"].value_counts().to_dict()} for y in all_years}
    result["stage1_gate"] = stage1_gate(result["year_consistency_simple"], result["regression"]["log_payout_year_consistency"],
                                        result["regression"]["log_payout_bootstrap_ci"], result["chaos_score_oos"], formal)
    return result, scored


def run_all(pairs_cache: str = "data/umaren/pairs_cache.pkl", data_path: str = "data/snapshots/market_edge_data.pkl",
            out_path: str = "models/lgbm/evaluations/umaren_race_volatility_research.json", *, force_stage2: bool = False) -> dict[str, object]:
    started = datetime.now()
    log("レース単位フレームを作る")
    race, pairs = load_race_frame(pairs_cache, data_path)
    log(f"レース数 {len(race):,} / 年 {race['year'].min()}-{race['year'].max()}")
    log("STAGE 1")
    stage1, scored = run_stage1(race)
    result: dict[str, object] = {"created_at": started.astimezone().isoformat(timespec="seconds"), "stage1": stage1}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    gate = stage1["stage1_gate"]
    log(f"STAGE 1 gate: proceed={gate['proceed_to_stage2']} passing={gate['factors_passing']} oos_monotonic={gate['chaos_oos_monotonic_all_formal_years']}")
    if gate["proceed_to_stage2"] or force_stage2:
        log("STAGE 2: GLOBAL vs PRESET")
        frames = build_v3_frames(pairs, (*EVAL_YEARS, *REFERENCE_YEARS))
        stage2 = {"formal": compare_global_vs_preset(frames, scored, EVAL_YEARS),
                  "reference": compare_global_vs_preset(frames, scored, REFERENCE_YEARS),
                  "forced_despite_gate": bool(force_stage2 and not gate["proceed_to_stage2"])}
        diff = stage2["formal"]["paired_roi_diff_preset_minus_global"]
        cap_ok = diff["lo"] > 0 and stage2["reference"]["paired_roi_diff_preset_minus_global"]["mean"] > 0
        stage2["cap_preset_reproducible_improvement"] = bool(cap_ok)
        if cap_ok:
            stage2["ev_second_stage_formal"] = ev_second_stage(frames, scored, EVAL_YEARS)
        result["stage2"] = stage2
    else:
        result["stage2"] = {"skipped": True, "reason": "STAGE 1 の成功条件を満たさないため preset 研究へ進まない（GLOBAL 30倍/EV1.00 を維持）"}
    result["elapsed_min"] = round((datetime.now() - started).total_seconds() / 60, 1)
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    log(f"完了 {result['elapsed_min']}分")
    return result


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    return str(o)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="馬連V3 荒れやすさ・条件別preset研究（historical research のみ）")
    p.add_argument("--cache", default="data/umaren/pairs_cache.pkl")
    p.add_argument("--data", default="data/snapshots/market_edge_data.pkl")
    p.add_argument("--out", default="models/lgbm/evaluations/umaren_race_volatility_research.json")
    p.add_argument("--force-stage2", action="store_true", help="研究上の参考としてgateに関わらずSTAGE 2を回す（採用判断には使わない）")
    args = p.parse_args(argv)
    run_all(args.cache, args.data, args.out, force_stage2=args.force_stage2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
