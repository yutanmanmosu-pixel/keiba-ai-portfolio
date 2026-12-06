"""特徴量セットの登録表（jv-features-v1 / jv-features-v2 / 比較専用の jv-features-v2-notrack）。

- jv-features-v1: 現行の本番モデルの特徴量（production_features.py。変更しない）。
- jv-features-v2: v1 ＋ 馬場状態 ＋ 騎手の組み合わせ成績（production_features_v2.py。開発中・本番未昇格）。
- jv-features-v2-notrack: v2 から馬場の特徴量だけを除いた版。馬場特徴量の追加効果を見るための比較専用（事前登録）。
- jv-features-v3: v2 の騎手成績を経験ベイズ推定に置き換えた版（production_features_v3.py。v3 LightGBM 用）。

モデルの保存物（metadata.json）には feature_set_version と definition_sha256 を記録し、読み込むときに
この登録表と照合する。v1 と v2 の特徴量・キャッシュ・モデル・予測が混ざらないようにするための入口。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from keiba_ai.errors import KeibaAIError
from keiba_ai.production_features import CATEGORICAL_FEATURES as V1_CATEGORICAL
from keiba_ai.production_features import FEATURE_NAMES as V1_NAMES
from keiba_ai.production_features import FEATURE_SET_VERSION as V1_VERSION
from keiba_ai.production_features import NUMERIC_FEATURES as V1_NUMERIC
from keiba_ai.production_features import build_production_features
from keiba_ai.production_features_v2 import (
    FEATURE_SET_VERSION as V2_VERSION,
)
from keiba_ai.production_features_v2 import (
    FEATURE_SPECS_V2,
    FEATURE_SPECS_V2_NOTRACK,
    NO_TRACK_FEATURE_SET_VERSION,
    FeatureSpecV2,
    build_features_v2,
    definition_sha256,
)

from keiba_ai.production_features_v3 import FEATURE_SET_VERSION as V3_VERSION
from keiba_ai.production_features_v3 import FEATURE_SPECS_V3, build_features_v3
from keiba_ai.production_features_v3 import definition_sha256 as v3_definition_sha256
from keiba_ai.production_features_v4 import FEATURE_SET_VERSION as V4_VERSION
from keiba_ai.production_features_v4 import FEATURE_SPECS_V4, build_features_v4
from keiba_ai.production_features_v4 import definition_sha256 as v4_definition_sha256
from keiba_ai.production_features_v4 import FEATURE_SPECS_V4S, SELECTED_FEATURE_SET_VERSION, selected_definition_sha256
from keiba_ai.production_features_v5 import FEATURE_SET_VERSION as V5_VERSION
from keiba_ai.production_features_v5 import FEATURE_SPECS_V5, build_features_v5
from keiba_ai.production_features_v5 import definition_sha256 as v5_definition_sha256
from keiba_ai.production_features_v6 import FEATURE_SET_VERSION as V6_VERSION
from keiba_ai.production_features_v6 import FEATURE_SPECS_V6, build_features_v6
from keiba_ai.production_features_v6 import definition_sha256 as v6_definition_sha256
from keiba_ai.production_features_v8p import (
    FEATURE_NAMES_V8P,
    build_features_v8p,
    build_without_database,
)
from keiba_ai.production_features_v8p import FEATURE_SET_VERSION as V8P_VERSION
from keiba_ai.production_features_v8p import definition_sha256 as v8p_definition_sha256

KEY_COLUMNS: tuple[str, ...] = ("race_id", "race_date", "horse_id", "horse_number")


@dataclass(frozen=True)
class FeatureSet:
    version: str
    feature_names: tuple[str, ...]
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    description: str
    comparison_only: bool
    builder: Callable[[pd.DataFrame], pd.DataFrame]  # 材料 → キー列＋特徴量（v2 系は v2 の全列を作ってから選ぶ）
    definition_sha: Callable[[], str]
    # 血統・調教のように DB を読む特徴量セットだけが持つ「DB 接続も受け取る作り方」。
    # 既存の特徴量セット（v1〜v6）は None のまま（作り方・値は変わらない）
    db_builder: Callable[..., pd.DataFrame] | None = None

    def definition_sha256(self) -> str:
        return self.definition_sha()

    @property
    def needs_database(self) -> bool:
        return self.db_builder is not None

    def build(self, source: pd.DataFrame, conn: object | None = None, *, target_from: int | None = None) -> pd.DataFrame:
        """特徴量を作る。DB を読む特徴量セットは conn が必須（無ければ分かりやすく止める）。

        target_from は「ここから後ろが対象レースの行」という位置（DB を読む特徴量セットの高速化にだけ使う）。
        """
        if self.db_builder is not None:
            if conn is None:
                raise KeibaAIError(f"{self.version} は DB から血統・調教を読むため、DB 接続が必要です。")
            frame = self.db_builder(source, conn, target_from=target_from)
        else:
            frame = self.builder(source)
        return frame.loc[:, [*KEY_COLUMNS, *self.feature_names]]


def _v1_definition() -> str:
    from keiba_ai.production_model import feature_definition_sha256  # v1 の定義ハッシュ（v1 のまま）

    return feature_definition_sha256()


def _from_specs(version: str, specs: tuple[FeatureSpecV2, ...], description: str, comparison_only: bool) -> FeatureSet:
    return FeatureSet(
        version=version,
        feature_names=tuple(s.name for s in specs),
        numeric=tuple(s.name for s in specs if s.kind == "numeric"),
        categorical=tuple(s.name for s in specs if s.kind == "categorical"),
        description=description,
        comparison_only=comparison_only,
        builder=build_features_v2,
        definition_sha=lambda: definition_sha256(version, specs),
    )


FEATURE_SETS: dict[str, FeatureSet] = {
    V1_VERSION: FeatureSet(
        version=V1_VERSION, feature_names=V1_NAMES, numeric=V1_NUMERIC, categorical=V1_CATEGORICAL,
        description="現行の本番モデルの特徴量（26個）", comparison_only=False, builder=build_production_features,
        definition_sha=_v1_definition,
    ),
    V2_VERSION: _from_specs(V2_VERSION, FEATURE_SPECS_V2, "v1 ＋ 馬場状態 ＋ 騎手の組み合わせ成績（開発中・本番未昇格）", False),
    NO_TRACK_FEATURE_SET_VERSION: _from_specs(
        NO_TRACK_FEATURE_SET_VERSION, FEATURE_SPECS_V2_NOTRACK, "v2 から馬場の特徴量だけを除いた比較専用の版", True
    ),
    V3_VERSION: FeatureSet(
        version=V3_VERSION,
        feature_names=tuple(s.name for s in FEATURE_SPECS_V3),
        numeric=tuple(s.name for s in FEATURE_SPECS_V3 if s.kind == "numeric"),
        categorical=tuple(s.name for s in FEATURE_SPECS_V3 if s.kind == "categorical"),
        description="v2 の騎手成績を経験帯の平均へ縮小する経験ベイズ推定に置き換えた版（v3 LightGBM 用）",
        comparison_only=False,
        builder=build_features_v3,
        definition_sha=v3_definition_sha256,
    ),
    V4_VERSION: FeatureSet(
        version=V4_VERSION,
        feature_names=tuple(s.name for s in FEATURE_SPECS_V4),
        numeric=tuple(s.name for s in FEATURE_SPECS_V4 if s.kind == "numeric"),
        categorical=tuple(s.name for s in FEATURE_SPECS_V4 if s.kind == "categorical"),
        description="v3 ＋ ブリンカー・乗り替わり・脚質・コース脚質/枠バイアス・内外回り・斤量増減（候補）",
        comparison_only=False,
        builder=lambda source: build_features_v4(source),
        definition_sha=v4_definition_sha256,
    ),
    SELECTED_FEATURE_SET_VERSION: FeatureSet(
        version=SELECTED_FEATURE_SET_VERSION,
        feature_names=tuple(s.name for s in FEATURE_SPECS_V4S),
        numeric=tuple(s.name for s in FEATURE_SPECS_V4S if s.kind == "numeric"),
        categorical=tuple(s.name for s in FEATURE_SPECS_V4S if s.kind == "categorical"),
        description="v3 ＋ ブリンカー・脚質・コース脚質バイアス・斤量増減（2024年の検証で採用したグループだけ）",
        comparison_only=False,
        builder=lambda source: build_features_v4(source),
        definition_sha=selected_definition_sha256,
    ),
    V5_VERSION: FeatureSet(
        version=V5_VERSION,
        feature_names=tuple(s.name for s in FEATURE_SPECS_V5),
        numeric=tuple(s.name for s in FEATURE_SPECS_V5 if s.kind == "numeric"),
        categorical=tuple(s.name for s in FEATURE_SPECS_V5 if s.kind == "categorical"),
        description="v4（7グループ）＋ タイム指数・ペース・上がり＋位置取り・クラス・前走レベル・馬体重・調教師・ローテーション（候補）",
        comparison_only=False,
        builder=lambda source: build_features_v5(source),
        definition_sha=v5_definition_sha256,
    ),
    V6_VERSION: FeatureSet(
        version=V6_VERSION,
        feature_names=tuple(s.name for s in FEATURE_SPECS_V6),
        numeric=tuple(s.name for s in FEATURE_SPECS_V6 if s.kind == "numeric"),
        categorical=tuple(s.name for s in FEATURE_SPECS_V6 if s.kind == "categorical"),
        description="v5 ＋ 着差・着差×タイム指数・トリップ・コース形状・キャリア帯（研究中の候補。本番は v5）",
        comparison_only=False,
        builder=lambda source: build_features_v6(source),
        definition_sha=v6_definition_sha256,
    ),
}


# v8（v6 ＋ v8 の追加 ＋ 血統 ＋ 調教）。血統・調教は DB から読むので、db_builder で作る。
# どの特徴量が「そのまま数値」で、どれが「分類」かは v6 の登録に従う（v8 の追加・血統・調教はすべて数値）
_V6_SET = FEATURE_SETS[V6_VERSION]
FEATURE_SETS[V8P_VERSION] = FeatureSet(
    version=V8P_VERSION,
    feature_names=FEATURE_NAMES_V8P,
    numeric=tuple(n for n in FEATURE_NAMES_V8P if n not in _V6_SET.categorical),
    categorical=_V6_SET.categorical,
    description="v6 ＋ v8 の追加 ＋ 血統 ＋ 調教（232個。血統・調教は DB から読む）",
    comparison_only=False,
    builder=build_without_database,
    definition_sha=v8p_definition_sha256,
    db_builder=build_features_v8p,
)


def get_feature_set(version: str) -> FeatureSet:
    if version not in FEATURE_SETS:
        raise KeibaAIError(f"登録されていない特徴量セットです: {version}（登録済み: {', '.join(FEATURE_SETS)}）")
    return FEATURE_SETS[version]
