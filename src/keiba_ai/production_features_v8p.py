"""v8 の本番用の特徴量セット（jv-features-v8p）。v6（187）＋ v8 の追加（26）＋ 血統（8）＋ 調教（11）= 232。

これまでの特徴量セットは「材料（source）だけ」から作れたが、血統と調教はレース前に DB を読む必要がある。
そこで FeatureSet に「DB 接続も受け取る作り方（db_builder）」を足し、本番の `predict_and_save_v2` から接続を渡す。
既存の特徴量セット（v1〜v6）の作り方・値は変えない。

**未来情報を入れないための決まり（監査済みの仕様どおり）**
- 血統: 父・母父・系統は不変情報。勝率の集計は `_keyed_before`（merge_asof の allow_exact_matches=False）で
  「そのレースの日より前」だけ。父が分からない馬は欠損のまま（誤ってまとめない）。
- 調教: 馬ID × 調教日 < レース日 だけを結びつける（当日の追い切りは使わない）。
  同じ日に複数本あるときは調教時刻の順に並べ、安定ソートで「最終追い切り」を決める。
- 材料の中の対象レース（出馬表）は、着順・タイム・オッズ・払戻を空にしてある（本番の材料づくりで保証）。

**速さのための決まり（キャッシュ以外の工夫。値は変えない）**
- 調教は、対象レースの馬の分だけ DB から読む（全体は約580万本あり、全部読むと遅く重い）。
  調教の特徴量は馬ごとの履歴だけで決まるので、対象馬の分だけで値は同じになる（tests で全数計算と一致を確認）。
- 調教の特徴量は、対象レースの行だけ計算する（過去走の行は使わないので計算しない）。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time

import numpy as np
import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.production_features_pedigree import (
    PEDIGREE_FEATURE_NAMES,
    attach_pedigree,
    build_pedigree_features,
    load_pedigree,
)
from keiba_ai.production_features_training import (
    TRAINING_FEATURE_NAMES,
    build_training_features,
    load_training_for_horses,
)
from keiba_ai.production_features_v5 import build_features_v5
from keiba_ai.production_features_v6 import FEATURE_SPECS_V6, build_features_v6
from keiba_ai.production_features_v8 import FEATURE_NAMES_V8, build_features_v8

FEATURE_SET_VERSION = "jv-features-v8p"

V6_NAMES: tuple[str, ...] = tuple(s.name for s in FEATURE_SPECS_V6)
# 並びは学習に使った順（v6 → v8 → 血統 → 調教）。モデルは列の名前で読むが、並びも同じにしておく
FEATURE_NAMES_V8P: tuple[str, ...] = (*V6_NAMES, *FEATURE_NAMES_V8, *PEDIGREE_FEATURE_NAMES, *TRAINING_FEATURE_NAMES)


def definition_sha256() -> str:
    """4つの部品の定義ハッシュを束ねた値。どれか1つでも変わると変わる（保存済みモデルとの照合に使う）。"""
    from keiba_ai.production_features_pedigree import definition_sha256 as pedigree_sha
    from keiba_ai.production_features_training import definition_sha256 as training_sha
    from keiba_ai.production_features_v6 import definition_sha256 as v6_sha
    from keiba_ai.production_features_v8 import definition_sha256 as v8_sha

    payload = {"version": FEATURE_SET_VERSION, "v6": v6_sha(), "v8": v8_sha(), "pedigree": pedigree_sha(),
               "training": training_sha(), "names": list(FEATURE_NAMES_V8P)}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def build_without_database(source: pd.DataFrame) -> pd.DataFrame:
    """DB が無いと作れない特徴量セットなので、接続なしで呼ばれたら分かりやすく止める。"""
    raise KeibaAIError(
        f"{FEATURE_SET_VERSION} は血統・調教を DB から読むため、DB 接続なしでは特徴量を作れません。",
        "predict_and_save_v2 など、接続を渡せる経路から呼んでください。")


def _same_rows(reference: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    """部品ごとの表が、同じ行の並びで返っていることを確かめる（並びがずれると別の馬の値が入ってしまう）。"""
    if len(reference) != len(other):
        raise KeibaAIError(f"{name} の行数が材料と合いません: {len(other)} / {len(reference)}")
    for key in ("race_id", "horse_number"):
        if not np.array_equal(reference[key].to_numpy(), other[key].to_numpy()):
            raise KeibaAIError(f"{name} の行の並びが材料と違います（{key}）。")


def build_features_v8p(source: pd.DataFrame, conn: sqlite3.Connection, *, target_from: int | None = None,
                       timings: dict[str, float] | None = None) -> pd.DataFrame:
    """v8 の全特徴量（232個）を作る。source は「過去走 ＋ 対象レースの出馬表」の順に並べた材料。

    target_from を渡すと、そこから後ろの行だけを「対象レース」として扱い、調教の特徴量をその行だけ計算する
    （本番の予測用。過去走の行の調教特徴量は使わない）。省略すると全行を計算する（学習・検証用）。
    """
    from keiba_ai.feature_sets import KEY_COLUMNS  # 循環インポートを避けるため、ここで読む

    clock = time.perf_counter
    marks: dict[str, float] = timings if timings is not None else {}
    src = source.reset_index(drop=True)
    mark = clock()
    v5 = build_features_v5(src)
    marks["v5"] = clock() - mark
    mark = clock()
    v6 = build_features_v6(src, v5=v5).reset_index(drop=True)
    marks["v6"] = clock() - mark
    mark = clock()
    v8 = build_features_v8(src).reset_index(drop=True)
    marks["v8"] = clock() - mark
    _same_rows(v6, v8, "v8 の特徴量")

    mark = clock()
    pedigree = load_pedigree(conn)
    marks["pedigree_load"] = clock() - mark
    mark = clock()
    pedigree_features = build_pedigree_features(attach_pedigree(src, pedigree)).reset_index(drop=True)
    marks["pedigree_build"] = clock() - mark
    _same_rows(v6, pedigree_features, "血統の特徴量")

    if target_from is None:
        rows = None
        horse_ids = src["horse_id"].astype(str).unique().tolist()
        before = None
    else:
        rows = np.arange(target_from, len(src))
        horse_ids = src.iloc[target_from:]["horse_id"].astype(str).unique().tolist()
        before = str(src.iloc[target_from:]["race_date"].max())  # これより前の調教だけ読む
    mark = clock()
    workouts = load_training_for_horses(conn, horse_ids, before_date=before)
    marks["training_load"] = clock() - mark
    mark = clock()
    training_features = build_training_features(src, workouts, rows=rows).reset_index(drop=True)
    marks["training_build"] = clock() - mark
    _same_rows(v6, training_features, "調教の特徴量")

    out = v6.loc[:, [*KEY_COLUMNS, *V6_NAMES]].copy()
    for frame, names in ((v8, FEATURE_NAMES_V8), (pedigree_features, PEDIGREE_FEATURE_NAMES),
                         (training_features, TRAINING_FEATURE_NAMES)):
        for name in names:
            out[name] = frame[name].to_numpy()
    out.index = source.index
    return out
