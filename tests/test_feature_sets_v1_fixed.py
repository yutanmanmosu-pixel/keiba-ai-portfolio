"""jv-features-v1 の固定テスト（v2 を追加しても v1 の特徴量・定義・パイプライン・出力が変わらないこと）と特徴量セットの登録表。

期待値は、v2 を追加する前の v1 コード（コミット 5e13c5f）で計算した値。
"""

from __future__ import annotations

from production_fakes import synthetic_source
from production_fakes_v2 import add_v2_columns

from keiba_ai.feature_sets import FEATURE_SETS, get_feature_set
from keiba_ai.production_features import FEATURE_NAMES, FEATURE_SET_VERSION, build_production_features, frame_hash, prepare_model_dataset
from keiba_ai.production_features_v2 import FEATURE_NAMES_V2, TRACK_FEATURE_NAMES, build_features_v2
from keiba_ai.production_model import feature_definition_sha256, make_pipeline

V1_FEATURE_NAMES = (
    "age", "sex", "carried_weight", "frame_number", "field_size", "place", "surface", "distance_m", "race_class",
    "age_condition", "career_starts", "prev_finish_ratio", "last3_finish_ratio_mean", "last3_valid_count",
    "days_since_prev", "prev_distance_diff", "prev_surface_changed", "prev_last3f_rank_ratio", "same_cond_starts",
    "same_cond_win_rate", "jockey_starts_365d", "jockey_win_rate_365d", "flag_no_history", "flag_prev_not_finished",
    "flag_prev_last3f_missing", "flag_jockey_no_history",
)
V1_DEFINITION_SHA256 = "62fbf46186f8cce41741b6f805745d555e5bc75548f715ee81d5972f4d235fa4"
V1_FEATURES_FRAME_SHA256 = "1ec0309511f149928c06a313f372c0b09ab61cc0698217b5ae9cdd4ab499f465"
V1_DATASET_FRAME_SHA256 = "e22b3b488bb5063337afd90e57b5a6bace9b018b0433f986edcbc1615a10bfd1"


def _source():  # type: ignore[no-untyped-def]
    return synthetic_source(years=range(2017, 2019), dates_per_year=4)


def test_v1_feature_names_and_definition_hash_are_unchanged() -> None:
    assert FEATURE_SET_VERSION == "jv-features-v1"
    assert FEATURE_NAMES == V1_FEATURE_NAMES
    assert feature_definition_sha256() == V1_DEFINITION_SHA256


def test_v1_pipeline_configuration_is_unchanged() -> None:
    pipeline = make_pipeline(0.1)
    assert list(pipeline.named_steps) == ["preprocess", "model"]
    transformers = pipeline.named_steps["preprocess"].transformers
    assert [t[0] for t in transformers] == ["numeric", "categorical"]
    numeric, categorical = transformers[0], transformers[1]
    assert list(numeric[1].named_steps) == ["impute", "scale"]
    assert numeric[1].named_steps["impute"].strategy == "median" and numeric[1].named_steps["impute"].keep_empty_features
    assert numeric[2] == [n for n in V1_FEATURE_NAMES if n not in ("sex", "place", "surface", "race_class", "age_condition")]
    assert categorical[2] == ["sex", "place", "surface", "race_class", "age_condition"]
    assert categorical[1].handle_unknown == "ignore"
    model = pipeline.named_steps["model"]
    assert (model.C, model.max_iter, model.class_weight) == (0.1, 2000, None)


def test_v1_features_output_hash_is_unchanged() -> None:
    source = _source()
    features = build_production_features(source)
    assert frame_hash(features) == V1_FEATURES_FRAME_SHA256
    assert frame_hash(prepare_model_dataset(source, features, "2018-01-01", "2018-12-31").frame) == V1_DATASET_FRAME_SHA256


def test_v1_features_inside_v2_are_identical_to_v1() -> None:
    """v2 の表の v1 部分は v1 の関数の出力と同じ（v2 用の列を材料に足しても v1 の値は変わらない）。"""
    source = add_v2_columns(_source())
    v2 = build_features_v2(source)
    assert frame_hash(build_production_features(source)) == V1_FEATURES_FRAME_SHA256
    assert frame_hash(v2.loc[:, ["race_id", "race_date", "horse_id", "horse_number", *V1_FEATURE_NAMES]]) == V1_FEATURES_FRAME_SHA256


def test_feature_set_registry_keeps_versions_separate() -> None:
    assert set(FEATURE_SETS) == {"jv-features-v1", "jv-features-v2", "jv-features-v2-notrack", "jv-features-v3", "jv-features-v4",
                                 "jv-features-v4s", "jv-features-v5", "jv-features-v6", "jv-features-v8p"}
    v5, v6 = get_feature_set("jv-features-v5"), get_feature_set("jv-features-v6")
    # v6（研究中の候補）は v5 をそのまま含み、v5 の定義は変わらない
    assert set(v5.feature_names) < set(v6.feature_names) and v6.feature_names[: len(v5.feature_names)] == v5.feature_names
    assert v5.definition_sha256() != v6.definition_sha256()
    assert not any(word in name for name in v6.feature_names for word in ("weather", "odds", "popularity", "payout"))
    assert set(get_feature_set("jv-features-v4").feature_names) < set(v5.feature_names)
    assert not any(word in name for name in v5.feature_names for word in ("weather", "odds", "popularity", "payout"))
    v4, v4s = get_feature_set("jv-features-v4"), get_feature_set("jv-features-v4s")
    assert set(v4s.feature_names) < set(v4.feature_names) and set(get_feature_set("jv-features-v3").feature_names) < set(v4s.feature_names)
    assert len({v4.definition_sha256(), v4s.definition_sha256()}) == 2
    assert not any(word in name for name in v4.feature_names for word in ("weather", "odds", "popularity", "payout"))
    v1, v2, notrack = (get_feature_set(v) for v in ("jv-features-v1", "jv-features-v2", "jv-features-v2-notrack"))
    v3 = get_feature_set("jv-features-v3")
    assert v3.definition_sha256() not in {v1.definition_sha256(), v2.definition_sha256(), notrack.definition_sha256()}
    assert not any(word in name for name in v3.feature_names for word in ("weather", "odds", "popularity", "payout"))
    assert v1.feature_names == V1_FEATURE_NAMES and v1.definition_sha256() == V1_DEFINITION_SHA256
    assert v2.feature_names == FEATURE_NAMES_V2 and v2.feature_names[: len(V1_FEATURE_NAMES)] == V1_FEATURE_NAMES
    assert set(notrack.feature_names) == set(v2.feature_names) - set(TRACK_FEATURE_NAMES)
    assert notrack.comparison_only and not v2.comparison_only
    assert len({v1.definition_sha256(), v2.definition_sha256(), notrack.definition_sha256()}) == 3
    for fs in (v1, v2, notrack):
        assert set(fs.numeric) | set(fs.categorical) == set(fs.feature_names)
    # 天候・オッズ・人気・払戻は v2 の説明変数にない
    assert not any(word in name for name in v2.feature_names for word in ("weather", "odds", "popularity", "payout"))


def test_v8p_contains_v6_and_needs_a_database() -> None:
    """v8p は v6 をそのまま含み、血統・調教のために DB 接続が必要。ほかの特徴量セットは DB を要らない。"""
    import pandas as pd
    import pytest

    from keiba_ai.errors import KeibaAIError

    v6, v8p = get_feature_set("jv-features-v6"), get_feature_set("jv-features-v8p")
    assert v8p.feature_names[: len(v6.feature_names)] == v6.feature_names
    assert v8p.needs_database and not v6.needs_database
    assert v6.definition_sha256() != v8p.definition_sha256()
    assert len(v8p.feature_names) == len(v6.feature_names) + 26 + 8 + 11
    # 接続なしで作ろうとしたら、黙って欠損の列を返さずに止まる（血統・調教が無いまま予測してしまうのを防ぐ）
    with pytest.raises(KeibaAIError, match="DB"):
        v8p.build(pd.DataFrame({"race_id": []}))
    banned = ("weather", "odds", "popularity", "payout", "final_win")
    assert not any(word in name for name in v8p.feature_names for word in banned)

