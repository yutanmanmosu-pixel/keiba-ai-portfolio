"""血統の特徴量（v8 候補の追加グループ）。**v7 の本番コード・本番モデルは変更しない。**

作るもの（すべて「対象レースの日より前」の成績だけで集計する）:
- sire_surface_winrate / sire_distance_winrate / sire_going_winrate / sire_course_winrate
- broodmare_sire_surface_winrate / broodmare_sire_distance_winrate
- bloodline_age_performance（系統 × 馬齢）
- bloodline_newcomer_performance（系統 × キャリアの浅い馬）

判明時点:
- 血統そのもの（父・母父・系統）は生まれた時点で決まる不変情報（`static_master`）なので、当該レースの説明変数に使ってよい。
- 勝率の集計対象は過去のレース結果（`historical_result`）で、**その馬のレース日より前**のものだけを使う
  （`_keyed_before` は merge_asof(allow_exact_matches=False) なので同じ日のレースは入らない）。
- 出走回数の少ない種牡馬・系統は、全体の勝率へ縮小推定する（経験ベイズ。v3 の騎手と同じ考え方）。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from keiba_ai.production_features import _text, row_status
from keiba_ai.production_features_v2 import FeatureSpecV2, _join, _keyed_before, distance_band, resolve_track_condition_codes
from keiba_ai.production_features_v2 import specs_payload, validate_feature_specs_v2
from keiba_ai.production_features_v4 import _num, course_key
from keiba_ai.production_features import _day_numbers

FEATURE_SET_VERSION = "jv-features-pedigree"
PRIOR_STARTS = 200.0          # 種牡馬の勝率の縮小（仮想出走数）。産駒が少ない種牡馬は全体平均へ寄せる
LINEAGE_PRIOR_STARTS = 400.0  # 系統はさらに大きい単位なので強めに縮小
LOW_CAREER_STARTS = 3         # 「キャリアの浅い馬」の定義（3戦未満）

_PEDIGREE = ("jv_horse_pedigree.sire_id", "jv_horse_pedigree.dam_sire_id", "jv_bloodlines.lineage_id")
_RES = ("jv_runner_results.finish_position", "jv_runner_results.abnormal_code")
_COURSE = ("jv_races.place_code", "jv_races.surface", "jv_races.distance_m", "jv_races.track_code")
_GOING = ("jv_race_results.turf_condition_code", "jv_race_results.dirt_condition_code", "jv_races.surface")


def _s(name: str, current: tuple[str, ...], history: tuple[str, ...], description: str) -> FeatureSpecV2:
    return FeatureSpecV2(name, "numeric", "pedigree", current, history, description)


PEDIGREE_SPECS: tuple[FeatureSpecV2, ...] = (
    _s("sire_surface_winrate", (*_PEDIGREE, "jv_races.surface"), (*_PEDIGREE, "jv_races.surface", *_RES),
       "父の産駒の、同じ芝ダートでの勝率（その日より前・縮小推定）"),
    _s("sire_distance_winrate", (*_PEDIGREE, "jv_races.distance_m"), (*_PEDIGREE, "jv_races.distance_m", *_RES),
       "父の産駒の、同じ距離帯での勝率"),
    _s("sire_going_winrate", (*_PEDIGREE, *_GOING), (*_PEDIGREE, *_GOING, *_RES),
       "父の産駒の、同じ馬場状態（良・道悪）での勝率"),
    _s("sire_course_winrate", (*_PEDIGREE, *_COURSE), (*_PEDIGREE, *_COURSE, *_RES),
       "父の産駒の、同じコース（競馬場×芝ダ×距離×形態）での勝率"),
    _s("broodmare_sire_surface_winrate", (*_PEDIGREE, "jv_races.surface"), (*_PEDIGREE, "jv_races.surface", *_RES),
       "母父の産駒の、同じ芝ダートでの勝率"),
    _s("broodmare_sire_distance_winrate", (*_PEDIGREE, "jv_races.distance_m"), (*_PEDIGREE, "jv_races.distance_m", *_RES),
       "母父の産駒の、同じ距離帯での勝率"),
    _s("bloodline_age_performance", (*_PEDIGREE, "jv_runners.age"), (*_PEDIGREE, "jv_runners.age", *_RES),
       "系統 × 馬齢の勝率（その系統がその年齢でどれだけ走るか）"),
    _s("bloodline_newcomer_performance", _PEDIGREE, (*_PEDIGREE, *_RES),
       "系統の、キャリア3戦未満の馬での勝率（新馬・若駒での出方）"),
)
PEDIGREE_FEATURE_NAMES: tuple[str, ...] = tuple(s.name for s in PEDIGREE_SPECS)
PEDIGREE_SOURCE_COLUMNS: tuple[str, ...] = ("sire_id", "dam_sire_id", "sire_lineage_id")


def validate_pedigree() -> None:
    validate_feature_specs_v2(PEDIGREE_SPECS)


def definition_sha256() -> str:
    payload = {**specs_payload(FEATURE_SET_VERSION, PEDIGREE_SPECS), "prior": PRIOR_STARTS,
               "lineage_prior": LINEAGE_PRIOR_STARTS, "low_career": LOW_CAREER_STARTS}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


MAX_SIRE_LINE_DEPTH = 40  # 父系をさかのぼる上限（輪になっているデータで止まらなくならないように）


def lineage_by_breeding_id(conn: sqlite3.Connection) -> dict[str, str]:
    """繁殖登録番号 → 系統ID。父系をさかのぼって、いちばん近い「系統の始祖」の系統を割り当てる。

    系統情報（BT）は系統ごとに1行（始祖の繁殖登録番号がキー）しか無いので、
    種牡馬をそのまま突き合わせても大半が当たらない。繁殖馬マスタ（HN）の父馬繁殖登録番号で
    父 → 父の父 → … とたどり、最初に見つかった系統をその馬の系統とする。
    どちらも生まれた時点で決まる不変情報なので、レース日に関係なく使ってよい。
    """
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "jv_bloodlines" not in tables or "jv_breeding_horses" not in tables:
        return {}
    founders = {str(breeding_id): str(lineage_id) for breeding_id, lineage_id in conn.execute(
        "SELECT breeding_id, lineage_id FROM jv_bloodlines WHERE lineage_id IS NOT NULL AND lineage_id <> ''")}
    sire_of = {str(breeding_id): str(sire) for breeding_id, sire in conn.execute(
        "SELECT breeding_id, sire_breeding_id FROM jv_breeding_horses"
        " WHERE sire_breeding_id IS NOT NULL AND sire_breeding_id <> ''")}
    resolved: dict[str, str] = dict(founders)
    for start in sire_of:
        if start in resolved:
            continue
        chain: list[str] = []
        current: str | None = start
        found: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_SIRE_LINE_DEPTH):
            if current is None or current in seen:
                break
            seen.add(current)
            if current in resolved:
                found = resolved[current]
                break
            chain.append(current)
            current = sire_of.get(current)
        if found is not None:
            for breeding_id in chain:
                resolved[breeding_id] = found
    return resolved


def load_pedigree(conn: sqlite3.Connection, horse_ids: list[str] | None = None) -> pd.DataFrame:
    """血統（父・母父・父の系統）を読む。取り込み前なら空の表を返す。"""
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "jv_horse_pedigree" not in tables:
        return pd.DataFrame(columns=["horse_id", *PEDIGREE_SOURCE_COLUMNS])
    frame = pd.read_sql_query(
        "SELECT horse_id, sire_id, dam_sire_id FROM jv_horse_pedigree", conn, dtype="object")
    if horse_ids is not None and not frame.empty:
        frame = frame[frame["horse_id"].isin(set(horse_ids))]
    lineage = lineage_by_breeding_id(conn)
    frame["sire_lineage_id"] = frame["sire_id"].map(lineage) if lineage else None
    return frame


def attach_pedigree(source: pd.DataFrame, pedigree: pd.DataFrame) -> pd.DataFrame:
    """材料に血統の列（父・母父・系統）を足す。無い馬は欠損のまま。"""
    if pedigree.empty:
        out = source.copy()
        for column in PEDIGREE_SOURCE_COLUMNS:
            out[column] = None
        return out
    merged = source.merge(pedigree.drop_duplicates("horse_id"), on="horse_id", how="left")
    merged.index = source.index
    return merged


def _rate(keys: np.ndarray, day: np.ndarray, events: np.ndarray, win: np.ndarray, prior: np.ndarray,
          strength: float, known: np.ndarray | None = None) -> np.ndarray:
    """キーごとの、その日より前の勝率（経験ベイズ縮小）。キーが欠損の行は欠損のまま。

    `known` には「血統が分かっている行」を渡す。渡さないと、父が不明な馬どうしが
    `"|芝"` のような同じキーにまとまり、欠損にならずに1つの集団として扱われてしまう
    （`_join` は要素が空でも区切り文字が残るため、結合後の文字列は空にならない）。
    """
    if known is None:
        known = pd.notna(pd.Series(keys)).to_numpy() & (pd.Series(keys).astype(str) != "").to_numpy()
    usable = events & known
    counts = _keyed_before(keys, day, keys[usable], day[usable],
                           {"n": np.ones(int(usable.sum())), "w": win[usable]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = (counts["w"] + strength * prior) / (counts["n"] + strength)
    return np.where(known, rate, np.nan)


def _field_size_prior(src: pd.DataFrame) -> float:
    """集計がまだ無いときの勝率の寄せ先。1 ÷ そのレースの出走頭数の平均。

    過去の勝敗を見ずに決まる値なので、未来情報にならない（母集団の最初の日の行だけで使う）。
    """
    sizes = src.groupby("race_id")["horse_number"].transform("size").to_numpy(float)
    return float(np.mean(1.0 / np.clip(sizes, 1.0, None)))


def _missing_key(values: pd.Series | np.ndarray) -> np.ndarray:
    """キーが未設定（空・欠損・ゼロ埋め）かどうか。"""
    text = pd.Series(values).astype(str).str.strip()
    return (text.isin(["", "None", "nan"]) | text.str.fullmatch(r"0+")).to_numpy()


def _career_starts_before(src: pd.DataFrame, day: np.ndarray, started: np.ndarray) -> np.ndarray:
    """その馬の「そのレースの日より前」の出走回数（v5 の career_starts と同じ数え方）。

    材料に career_starts 列が無いとき（v6 の読み込みをそのまま使うとき）に自前で数える。
    """
    horse = _text(src["horse_id"]).to_numpy(dtype=object)
    counts = _keyed_before(horse, day, horse[started], day[started],
                           {"n": np.ones(int(started.sum()))}, None)
    return np.nan_to_num(np.asarray(counts["n"], dtype=float), nan=0.0)


def build_pedigree_features(source: pd.DataFrame) -> pd.DataFrame:
    """血統の特徴量（キー列 + 8個）。source には attach_pedigree 済みの列が必要。"""
    validate_pedigree()
    missing = [c for c in PEDIGREE_SOURCE_COLUMNS if c not in source]
    if missing:
        raise ValueError(f"血統の特徴量に必要な列がありません: {', '.join(missing)}")
    src = source.reset_index(drop=True)
    day = _day_numbers(src["race_date"])
    status = row_status(src)
    started = status.started.to_numpy()
    win = status.win.to_numpy().astype(float)
    sire = _text(src["sire_id"]).to_numpy(dtype=object)
    bms = _text(src["dam_sire_id"]).to_numpy(dtype=object)
    lineage = _text(src["sire_lineage_id"]).to_numpy(dtype=object)

    # 全体の勝率（その日より前）。縮小推定の寄せ先にする
    everything = np.full(len(src), "all", dtype=object)
    overall = _keyed_before(everything, day, everything[started], day[started],
                            {"n": np.ones(int(started.sum())), "w": win[started]}, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        prior = np.where(overall["n"] > 0, overall["w"] / overall["n"], np.nan)
    # 集計対象がまだ1件も無い行（母集団のいちばん最初の日）の寄せ先。
    # ここで全期間の平均勝率を使うと未来を見ることになるので、頭数から決まる定数（1÷平均出走頭数）を使う。
    prior = np.where(np.isnan(prior), _field_size_prior(src), prior)

    surface = _text(src["surface"])
    band = pd.Series(distance_band(src["distance_m"]), dtype=object)
    track = resolve_track_condition_codes(src["surface"], src["turf_condition_code"], src["dirt_condition_code"])
    going = pd.Series(np.where(track.isin(["2", "3", "4"]).to_numpy(), "道悪",
                               np.where((track == "1").to_numpy(), "良", "不明")), dtype=object)
    course = course_key(src)
    age = _num(src["age"])
    career = (pd.to_numeric(src["career_starts"], errors="coerce").to_numpy(float) if "career_starts" in src
              else _career_starts_before(src, day, started))

    # 血統が分かっている行だけを集計・出力の対象にする（父不明どうしを1つの集団にしない）
    has_sire = ~_missing_key(sire)
    has_bms = ~_missing_key(bms)
    has_lineage = ~_missing_key(lineage)

    out: dict[str, np.ndarray] = {}
    out["sire_surface_winrate"] = _rate(_join(pd.Series(sire), surface), day, started, win, prior, PRIOR_STARTS, has_sire)
    out["sire_distance_winrate"] = _rate(_join(pd.Series(sire), band), day, started, win, prior, PRIOR_STARTS, has_sire)
    out["sire_going_winrate"] = _rate(_join(pd.Series(sire), surface, going), day, started, win, prior, PRIOR_STARTS, has_sire)
    out["sire_course_winrate"] = _rate(_join(pd.Series(sire), course), day, started, win, prior, PRIOR_STARTS, has_sire)
    out["broodmare_sire_surface_winrate"] = _rate(_join(pd.Series(bms), surface), day, started, win, prior,
                                                  PRIOR_STARTS, has_bms)
    out["broodmare_sire_distance_winrate"] = _rate(_join(pd.Series(bms), band), day, started, win, prior,
                                                   PRIOR_STARTS, has_bms)
    age_text = pd.Series(np.where(np.isnan(age), "", age.astype(int).astype(str)), dtype=object)
    out["bloodline_age_performance"] = _rate(_join(pd.Series(lineage), age_text), day, started, win, prior,
                                             LINEAGE_PRIOR_STARTS, has_lineage & ~np.isnan(age))
    newcomer = started & (np.nan_to_num(career, nan=0.0) < LOW_CAREER_STARTS)
    out["bloodline_newcomer_performance"] = _rate(pd.Series(lineage).to_numpy(dtype=object), day, newcomer, win,
                                                  prior, LINEAGE_PRIOR_STARTS, has_lineage)

    keys = pd.DataFrame({"race_id": src["race_id"].to_numpy(), "race_date": src["race_date"].to_numpy(),
                         "horse_id": src["horse_id"].to_numpy(), "horse_number": src["horse_number"].to_numpy()})
    extra = pd.DataFrame({name: np.asarray(out[name], dtype=float) for name in PEDIGREE_FEATURE_NAMES})
    result = pd.concat([keys, extra], axis=1)
    result.index = source.index
    return result
