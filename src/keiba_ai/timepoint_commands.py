"""発走30/20/10分前の予測のコマンド。

- run-timepoints        : 開催日の各レースについて、30/20/10分前の枠に入った時点だけオッズを取得して予測を保存する（常駐）
- show-timepoints       : 保存済みの時点別スナップショット（10分前 = 最終予測）を表示する
- evaluate-timepoints   : 確定結果が入ったレースについて、30/20/10分前の予測の LogLoss・Brier・AUC を時点ごとに集計する
- backfill-timeseries-odds : 0B41（時系列オッズ。提供は1年間）を過去のレースについて取り込む（2段目モデルの学習データ用。再開可能）

JV-Link は、いずれかの時点を実行するときだけ開く（watch-odds のように常に占有しない）。予測前に出馬表（0B15）も読み直して、
取消・除外を反映する。モデルは models/lgbm の運用モデル（win-lgbm-v3-final-…）を SHA-256 を照合して読む。
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

from keiba_ai import db
from keiba_ai.errors import KeibaAIError

DEFAULT_POLL_SECONDS = 15
CARD_REFRESH = timedelta(minutes=5)


def _now() -> datetime:
    return datetime.now().astimezone()


def _date(text: str) -> str:
    if len(text) != 8 or not text.isdigit():
        raise KeibaAIError(f"日付は YYYYMMDD で指定してください（指定: {text}）")
    return f"{text[:4]}-{text[4:6]}-{text[6:]}"


def resolve_lgbm_model(models_dir: Path, version: str | None) -> Path:
    if version:
        path = models_dir / version
    else:
        matches = sorted(p for p in models_dir.glob("win-lgbm-v3-final-*") if (p / "metadata.json").is_file())
        if not matches:
            raise KeibaAIError(f"LightGBM の運用モデルが {models_dir} にありません（train-lgbm を実行してください）。")
        path = matches[-1]
    if not (path / "metadata.json").is_file():
        raise KeibaAIError(f"モデルがありません: {path}")
    return path


REGISTRY_FILE = Path("models") / "lgbm" / "timepoint_registry.json"


class TimepointCandidate:
    """有効にした候補（v4: 基本 v4s / v5: 基本 v5 の一部の列）。30/20/10分前の市場補正型勝率・最終オッズ（中央・保守的）。

    読込時に全ファイルの SHA-256 と特徴量定義を照合する。
    """

    def __init__(self, directory: Path) -> None:
        import hashlib
        import json

        import joblib

        from keiba_ai.feature_sets import get_feature_set

        self.directory = directory
        self.meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        for name, sha in self.meta["sha256"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != sha:
                raise KeibaAIError(f"{directory.name}/{name} が保存時から変更されています（SHA-256 不一致）。")
        if get_feature_set(self.meta["base_feature_set_version"]).definition_sha256() != self.meta["base_feature_definition_sha256"]:
            raise KeibaAIError("候補の特徴量定義が現在のコードと一致しません。")
        self.version = str(self.meta["version"])
        self.bundle = _candidate_bundle(directory, self.meta, joblib.load(directory / "base_model.joblib"))
        self.slots: tuple[str, ...] = tuple(str(s) for s in self.meta.get("slots", ("30", "20", "10")))
        self.final_slot = str(self.meta.get("final_slot", "10"))
        self.win_models = {slot: joblib.load(directory / f"win_model_{slot}.joblib") for slot in self.slots}
        self.final_odds = joblib.load(directory / "final_odds_model.joblib")
        conservative = directory / "final_odds_conservative.joblib"
        self.final_odds_conservative = joblib.load(conservative) if conservative.is_file() else None
        # 5分前起点の最終オッズ予測（v7）。あれば5分前の枠で使う
        five = directory / "final_odds_model_5.joblib"
        self.final_odds_5 = joblib.load(five) if five.is_file() else None
        five_conservative = directory / "final_odds_conservative_5.joblib"
        self.final_odds_conservative_5 = joblib.load(five_conservative) if five_conservative.is_file() else None
        self.features: dict[str, object] = {}  # race_id → 出馬表の特徴量（直近の予測）

    def odds_stage(self, slot: str, table):  # noqa: ANN001, ANN201
        """基本の勝率 p と、その時点までのオッズ・馬の特徴量から市場補正型の勝率（レース内合計1）と市場の勝率。"""
        import numpy as np
        import pandas as pd

        from keiba_ai.final_odds_model import market_features
        from keiba_ai.production_calibration import power_normalize

        frame = pd.DataFrame({"race_id": table["race_id"].to_numpy(), "horse_number": table["horse_number"].to_numpy(),
                              **{f"odds_{s}": pd.to_numeric(table[f"odds_{s}min"], errors="coerce").to_numpy()
                                 for s in self.slots if f"odds_{s}min" in table}})
        if "5" in self.slots and "odds_5" in frame:
            from keiba_ai.v7_runner import market_features_5

            frame = pd.concat([frame, market_features_5(frame)], axis=1)
        else:
            frame = pd.concat([frame, market_features(frame)], axis=1)
        frame["odds_momentum"] = frame["log_ratio_20_to_10"] - frame["log_ratio_30_to_20"]
        frame["support_momentum"] = frame["market_share_change_20_to_10"]
        frame["acceleration_of_support"] = frame["market_share_change_20_to_10"] - frame["market_share_change_30_to_20"]
        features = self.features[str(frame["race_id"].iloc[0])]
        features = features.assign(horse_number=features["horse_number"].astype(str).str.zfill(2))  # type: ignore[attr-defined]
        frame = frame.merge(features.drop(columns=["race_id"]), on="horse_number", how="left")
        p = np.clip(pd.to_numeric(table["p"], errors="coerce").to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        frame[self.meta["base_column"]] = np.log(p / (1 - p))
        model = self.win_models[slot]
        market = power_normalize(frame["race_id"], frame[f"market_share_{slot}min"].to_numpy(dtype=float), model.market_alpha)
        return model.predict(frame), f"{self.version}/win_{slot}", {"market_probability": market}

    def _odds_frame(self, table, slots):  # noqa: ANN001, ANN202
        import pandas as pd

        return pd.DataFrame({"race_id": table["race_id"].to_numpy(),
                             **{f"odds_{s}": pd.to_numeric(table[f"odds_{s}min"], errors="coerce").to_numpy()
                                for s in slots if f"odds_{s}min" in table}})

    def final_odds_predictor(self, table):  # noqa: ANN001, ANN201
        """10分前を起点にした最終オッズの予測（中央・保守的）。"""
        import numpy as np

        frame = self._odds_frame(table, ("30", "20", "10"))
        median = self.final_odds.predict(frame)
        if self.final_odds_conservative is None:
            return median, f"{self.version}/final_odds"
        return median, f"{self.version}/final_odds", np.minimum(self.final_odds_conservative.predict(frame), median)

    def final_odds_predictor_5(self, table):  # noqa: ANN001, ANN201
        """5分前を起点にした最終オッズの予測（v7。log(最終 ÷ 5分前) を戻す）。"""
        import numpy as np

        frame = self._odds_frame(table, self.slots)
        median = self.final_odds_5.predict(frame)  # type: ignore[union-attr]
        if self.final_odds_conservative_5 is None:
            return median, f"{self.version}/final_odds_5"
        return median, f"{self.version}/final_odds_5", np.minimum(self.final_odds_conservative_5.predict(frame), median)

    def final_odds_by_slot(self):  # noqa: ANN201
        """時点ごとの最終オッズ予測（10分前と、あれば5分前）。"""
        predictors = {"10": self.final_odds_predictor}
        if self.final_odds_5 is not None and "5" in self.slots:
            predictors["5"] = self.final_odds_predictor_5
        return predictors


def _candidate_bundle(directory: Path, meta: dict[str, object], model: object):  # noqa: ANN202
    """候補の基本モデル。v5 は特徴量セットの一部の列だけを使うので、その列の FeatureSet を返す。"""
    from dataclasses import replace

    from keiba_ai.feature_sets import get_feature_set
    from keiba_ai.production_model_v2 import ModelBundleV2

    full = get_feature_set(str(meta["base_feature_set_version"]))
    names = meta.get("base_feature_names")
    feature_set = full
    if names:
        feature_set = replace(full, feature_names=tuple(names), numeric=tuple(n for n in names if n in full.numeric),  # type: ignore[arg-type]
                              categorical=tuple(n for n in names if n in full.categorical))  # type: ignore[arg-type]

    class CandidateBundle(ModelBundleV2):
        @property
        def feature_set(self):  # noqa: ANN202
            return feature_set

    return CandidateBundle(model_dir=directory, model=model, metadata={
        "version": f"{meta['version']}/base", "feature_set_version": meta["base_feature_set_version"],
        "calibration": {"alpha": meta["base_alpha"]}, "model_sha256": meta["sha256"]["base_model.joblib"],  # type: ignore[index]
        "model_file": "base_model.joblib", "training_data_version": "jv-history-2017-01-01-to-2024-12-31"})


def active_candidate(registry: Path = REGISTRY_FILE) -> TimepointCandidate | None:
    import json

    if not registry.is_file():
        return None
    active = json.loads(registry.read_text(encoding="utf-8")).get("active")
    return TimepointCandidate(registry.parent / active) if active else None


CARD_SIGNATURE_COLUMNS = ("horse_id", "horse_number", "frame_number", "card_abnormal_code", "jockey_code", "carried_weight", "blinker",
                          "body_weight_raw", "weight_change_sign", "weight_change_raw", "apprentice_code", "trainer_code")


class BasePredictionCache:
    """同じ開催日の基本の勝率（オッズを使わない）のキャッシュ。

    基本の勝率は、そのレースの出馬表（馬・馬番・枠・取消・騎手・斤量・ブリンカー・馬体重など）と、予測時刻で選ばれる馬場状態
    （コード・情報源・発表時刻）と、前日までの履歴だけで決まる（同じ日の他のレースや予測時刻そのものには依存しない）。
    レースごとに、その署名が前回と同じなら前回の結果を使い、変わったレースだけをまとめて計算し直す。
    """

    def __init__(self) -> None:
        self.signatures: dict[str, object] = {}
        self.results: dict[str, dict[str, object]] = {}
        self.computed = 0
        self.reused = 0

    def signature(self, conn, races, stamp: str) -> dict[str, object]:  # noqa: ANN001
        from keiba_ai.production_service_v2 import default_track_condition_provider, load_feature_source_v2, lookup_track_conditions

        race_date = str(races["race_date"].iloc[0])
        ids = [str(r) for r in races["race_id"]]
        card = load_feature_source_v2(conn, race_date, race_date, race_ids=ids)
        provider, _ = default_track_condition_provider()
        tracks = lookup_track_conditions(conn, card, as_of=stamp, provider=provider) if len(card) else {}
        result: dict[str, object] = {}
        for race_id in ids:
            rows = card[card["race_id"] == race_id]
            cols = [c for c in CARD_SIGNATURE_COLUMNS if c in rows.columns]
            used = tracks.get(race_id)
            result[race_id] = (tuple(map(tuple, rows.loc[:, cols].astype(str).sort_values(cols).to_numpy())),
                               None if used is None else (used.code, used.selection_source, used.official_timestamp))
        return result


def make_predictor(conn, bundle, candidate: TimepointCandidate | None = None,  # noqa: ANN001, ANN201
                   cache: BasePredictionCache | None = None, all_races=None):  # noqa: ANN001
    """基本の勝率（オッズを使わない）を予測時刻 stamp で計算する関数。保存はしない（時点スナップショットだけに保存）。

    cache を渡すと、出馬表と馬場状態が前回と同じレースは前回の結果を使う（結果は再計算と同じ。tests/test_v5.py で確認）。

    all_races を渡すと（その日のまだ終わっていない対象レースを返す関数）、1レースの計算が必要になったときに、
    **同じ日の他のレースの分もまとめて計算する**。特徴量づくりは1回が重く（過去9年分の全履歴を処理する）、
    時間の大半は「履歴を処理すること」で、レース数にはほとんど比例しない。まとめて作れば、複数会場で
    発走が重なっても1回分の時間で済み、30分前の枠（10分間）を逃さない。
    まとめて作った結果も、レースごとの署名（出馬表・馬場）が同じときだけ再利用する。違えば作り直すので、
    古い情報や未来の情報が混ざることはない。
    """
    import pandas as pd

    from keiba_ai.production_service_v2 import predict_and_save_v2
    from keiba_ai.timepoints import BasePrediction

    def compute(races, stamp: str) -> dict[str, dict[str, object]]:  # noqa: ANN001
        outcome = predict_and_save_v2(conn, bundle, races, save=False, predicted_at=stamp)
        per_race: dict[str, dict[str, object]] = {}
        for race_id, race_key in zip(races["race_id"].astype(str), races["race_key"].astype(str), strict=True):
            table = outcome.table[outcome.table["race_id"].astype(str) == race_id] if len(outcome.table) else outcome.table
            features = outcome.features[outcome.features["race_id"].astype(str) == race_id] if outcome.features is not None else None
            used = outcome.track_conditions.get(race_id)
            per_race[race_id] = {"table": table, "features": features, "history_through": outcome.latest_result_date,
                                 "track": {} if used is None else {race_id: (used.code or None, used.selection_source)},
                                 "skipped": {race_key: outcome.skipped_races[race_key]} if race_key in outcome.skipped_races else {}}
        return per_race

    def predict(races, stamp: str) -> BasePrediction:  # noqa: ANN001
        ids = [str(r) for r in races["race_id"]]
        if cache is None:
            results = compute(races, stamp)
        else:
            signatures = cache.signature(conn, races, stamp)
            stale = [r for r in ids if cache.signatures.get(r) != signatures[r] or r not in cache.results]
            if stale:
                pool, pool_signatures = races, signatures
                if all_races is not None:
                    # 今回のレースの計算が必要なら、同じ日の他の（古い or 未計算の）レースもまとめて計算する。
                    # 失敗しても、これまでどおり今回のレースだけを計算する（まとめ計算は付け足し）
                    try:
                        others = all_races()
                        others = others[~others["race_id"].astype(str).isin(ids)].reset_index(drop=True)
                        if len(others):
                            other_signatures = cache.signature(conn, others, stamp)
                            other_stale = [str(r) for r in others["race_id"] if
                                           cache.signatures.get(str(r)) != other_signatures[str(r)]
                                           or str(r) not in cache.results]
                            if other_stale:
                                extra = others[others["race_id"].astype(str).isin(other_stale)]
                                pool = pd.concat([races, extra], ignore_index=True)
                                pool_signatures = {**signatures, **{r: other_signatures[r] for r in other_stale}}
                    except Exception:  # noqa: BLE001  まとめ計算の失敗で、今回のレースの予測を止めない
                        pool, pool_signatures = races, signatures
                pool_stale = stale + [str(r) for r in pool["race_id"] if str(r) not in ids]
                fresh = compute(pool[pool["race_id"].astype(str).isin(pool_stale)].reset_index(drop=True), stamp)
                for race_id in pool_stale:
                    cache.results[race_id], cache.signatures[race_id] = fresh[race_id], pool_signatures[race_id]
                cache.computed += len(pool_stale)
            cache.reused += len(ids) - len(stale)
            results = {r: cache.results[r] for r in ids}
        tables = [v["table"] for v in results.values() if len(v["table"])]  # type: ignore[arg-type]
        table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        if candidate is not None:
            for race_id, value in results.items():
                if value["features"] is not None and len(value["features"]):  # type: ignore[arg-type]
                    candidate.features[race_id] = value["features"]
        history = next((v["history_through"] for v in results.values() if v["history_through"]), None)
        track = {k: v for value in results.values() for k, v in value["track"].items()}  # type: ignore[union-attr]
        skipped = {k: v for value in results.values() for k, v in value["skipped"].items()}  # type: ignore[union-attr]
        return BasePrediction(table=table, history_through=history, track=track, skipped=skipped)  # type: ignore[arg-type]

    return predict


def model_info(bundle):  # noqa: ANN001, ANN201
    from keiba_ai.timepoints import ModelInfo

    meta = bundle.metadata
    return ModelInfo(model_version=bundle.version, model_file=f"{bundle.model_dir.name}/{meta['model_file']}",
                     model_sha256=str(meta["model_sha256"]), feature_set_version=str(meta["feature_set_version"]),
                     training_data_version=meta.get("training_data_version"))


PREWARM_MARGIN_SECONDS = 90.0      # 見積もりに上乗せする安全余裕（次の枠が始まる前に終わらせる）
PREWARM_FIRST_ESTIMATE_SECONDS = 300.0  # まだ実測が無いときに使う見積もり（2026-09-27 の実測は約260秒）
WIN_ODDS_DATASPEC = "0B31"


def make_odds_fetcher(conn, *, open_session, fetch_win_odds, lock_timeout_seconds: float,  # noqa: ANN001, ANN201
                      lock_label: str = "run-timepoints.odds", dataspec: str = WIN_ODDS_DATASPEC, clock=time.perf_counter):  # noqa: ANN001
    """オッズ取得**1回ごと**に JV-Link セッションを開いて閉じる取得関数を作る。

    JV-Link の排他ロックはセッションの寿命（JVInit〜JVClose）と同じなので、ロックを短くするにはセッションを
    短くするしかない。特徴量づくり・LightGBM 推論・DB 集計は JV-Link を使わないため、この関数の外＝ロックの
    外で動く（2026-09-27 に、271秒の特徴量計算の間ずっとロックを保持して研究プロセスを飢餓させた）。

    戻り値の dict は所要時間に載る（jvlink_wait = ロック待ち＋JVInit の実測）。
    """

    def fetch_odds(race) -> dict[str, float]:  # noqa: ANN001
        began = clock()
        with open_session(lock_timeout_seconds=lock_timeout_seconds, lock_label=lock_label) as session:
            opened = clock()
            fetch_win_odds(session, conn, str(race["race_key"]), dataspec)
        return {"jvlink_wait": opened - began}

    return fetch_odds


def make_card_refresher(conn, race_date: str, *, open_session, fetch_race_card,  # noqa: ANN001, ANN201
                        lock_timeout_seconds: float, lock_label: str = "run-timepoints.card"):
    """出馬表の更新（取消・除外・馬体重）だけを短いセッションで行う関数を作る。"""

    def refresh_card() -> None:
        with open_session(lock_timeout_seconds=lock_timeout_seconds, lock_label=lock_label) as session:
            fetch_race_card(session, conn, race_date.replace("-", ""))

    return refresh_card


def seconds_to_next_window(races, now: datetime, plan) -> float | None:  # noqa: ANN001
    """次にどれかのレースの枠が始まるまでの秒数（もう無ければ None）。"""
    from keiba_ai.prediction_timing import race_start
    from keiba_ai.timepoints import slot_windows

    starts = []
    for r in races.itertuples(index=False):
        post = race_start(str(r.race_date), r.start_time)
        if post is None:
            continue
        starts += [(w.planned_at - now).total_seconds() for w in slot_windows(post, plan) if w.planned_at > now]
    return min(starts) if starts else None


def prewarm_base_predictions(conn, *, race_date: str, races, now: datetime, plan, predict, perf,  # noqa: ANN001
                             log=None, margin_seconds: float = PREWARM_MARGIN_SECONDS) -> str | None:
    """枠の外の空き時間に、基本勝率（オッズを使わない）をあらかじめ作っておく。

    2026-09-27 の実機で、出馬表（馬体重など）が更新されたレースの特徴量計算に約260秒かかり、それが
    30分前の枠の中で走ったため、別レースの5分前の枠が終わって missed になった。計算そのものは枠の外でも
    まったく同じ値になる（`BasePredictionCache` の署名が同じなら再利用、違えば作り直す）ので、空いている
    うちに済ませておけば枠の中で数分待つ必要がなくなる。**次の枠が始まるまでに終わる見込みのときだけ**行う。

    戻り値は行わなかった理由（行ったときは None）。DB への保存はしない（予測は枠の中でだけ保存する）。
    """
    from keiba_ai.prediction_timing import race_start
    from keiba_ai.timepoints import slot_windows

    if len(races) == 0:
        return "no_races"
    upcoming = [r for r in range(len(races))
                if (post := race_start(str(races.iloc[r]["race_date"]), races.iloc[r]["start_time"])) is not None
                and now < slot_windows(post, plan)[-1].window_end]
    if not upcoming:
        return "no_upcoming_races"
    targets = races.iloc[upcoming].reset_index(drop=True)
    estimate = (perf.estimate_seconds() if perf is not None else None) or PREWARM_FIRST_ESTIMATE_SECONDS
    left = seconds_to_next_window(targets, now, plan)
    if left is not None and left < estimate + margin_seconds:
        return "not_enough_time"
    stamp = now.astimezone().isoformat(timespec="seconds")
    began = time.perf_counter()
    try:
        predict(targets, stamp)
    except Exception as exc:  # noqa: BLE001  事前計算の失敗で本番を止めない（枠の中でもう一度作る）
        if log is not None:
            log(f"基本勝率の事前計算に失敗しました（本番は続きます）: {type(exc).__name__}: {exc}")
        return "failed"
    took = time.perf_counter() - began
    if perf is not None and took >= 1.0:
        perf.observe(took)
    if log is not None and took >= 1.0:
        log(f"基本勝率を枠の外で先に計算しました（{took:.0f}秒・{len(targets)}レース分。枠の中では再利用されます）")
    return None


def cmd_run_timepoints(args: argparse.Namespace) -> int:
    from keiba_ai.jv_commands import open_session
    from keiba_ai.jv_service import fetch_race_card, fetch_win_odds
    from keiba_ai.jvlink_errors import JvLinkError
    from keiba_ai.jvlink_lock import JvLinkBusyError, PRODUCTION_TIMEOUT_SECONDS
    from keiba_ai.production_model_v2 import load_bundle_v2
    from keiba_ai.timepoints import ModelInfo, SlotPerformance, plan_for, run_due_slots, slot_windows, target_races
    from keiba_ai.prediction_timing import race_start

    race_date = _date(args.date)
    candidate = None if args.v3 else active_candidate(Path(args.models_dir) / "timepoint_registry.json")
    if candidate is not None:
        bundle = candidate.bundle
        info = ModelInfo(model_version=bundle.version, model_file=f"{candidate.directory.name}/base_model.joblib",
                         model_sha256=str(bundle.metadata["model_sha256"]), feature_set_version=str(bundle.metadata["feature_set_version"]),
                         training_data_version="jv-history-2017-01-01-to-2024-12-31")
        print(f"有効な候補: {candidate.version}（基本 {info.feature_set_version}・市場補正型勝率・最終オッズ予測）")
    else:
        bundle = load_bundle_v2(resolve_lgbm_model(Path(args.models_dir), args.model_version))  # SHA-256 を照合
        info = model_info(bundle)
    stage = candidate.odds_stage if candidate is not None else None
    final = candidate.final_odds_predictor if candidate is not None else None
    final_by_slot = candidate.final_odds_by_slot() if candidate is not None else None
    plan = plan_for(candidate.slots, candidate.final_slot) if candidate is not None else plan_for()
    slot_text = "/".join(plan.slots)
    print(f"{race_date} の発走{slot_text}分前予測を開始します（モデル {info.model_version}。"
          f"最終予測は{plan.final_slot}分前。{args.poll_seconds}秒ごとに確認。終了は Ctrl+C）。")

    def log_timing(race_key: str, slot: str, timings: dict[str, float]) -> None:
        parts = " ".join(f"{name} {value:.1f}s" for name, value in timings.items())
        print(f"    所要時間 {race_key} {slot}分前: {parts}")

    def log_warning(message: str) -> None:
        print(f"  [{_now():%H:%M:%S}] {message}")

    # 公開ページの自動更新。**既定では動かさない**（--auto-publish を付けたときだけ）。
    # 公開は別プロセスで動き、失敗しても本番の予測・DB保存・次のレースには影響しない
    publisher = None
    if getattr(args, "auto_publish", False):
        from keiba_ai.public_publish import PublishScheduler

        publisher = PublishScheduler(race_date=race_date, db_path=str(args.db),
                                     log_path=Path(args.publish_log) if args.publish_log else None,
                                     debounce_seconds=float(args.publish_debounce),
                                     project=args.publish_project or None, url=args.publish_url or None)
        print(f"  公開ページの自動更新: 有効（**10分前**が保存できたら {args.publish_debounce:.0f} 秒まとめて、別プロセスで公開します。"
              "一般公開の最終予測は10分前・自分用の管理UIは5分前のまま）")
    card_loaded: datetime | None = None
    cycles = 0
    try:
        with db.connect(args.db) as conn:
            # v8 のように1回の特徴量づくりが重い候補は、同じ日の他のレースもまとめて作る（v7 は従来どおり）
            batch = None
            if candidate is not None and candidate.meta.get("prewarm_day_features"):
                from keiba_ai.timepoints import target_races as _target_races

                def batch() -> object:  # noqa: ANN202
                    return _target_races(conn, race_date)

                print("  基本勝率は、同じ日のレースをまとめて計算します（複数会場で発走が重なっても30分前の枠を逃さないため）。")
            predict = make_predictor(conn, bundle, candidate, BasePredictionCache(), all_races=batch)
            perf = SlotPerformance()

            # JV-Link の排他ロックは**セッションの寿命と同じ**（JVInit〜JVClose）なので、ロックを短くするには
            # セッションを短くするしかない。実I/O（出馬表・オッズ）ごとに短いセッションを開いて閉じる。
            refresh_card = make_card_refresher(conn, race_date, open_session=open_session, fetch_race_card=fetch_race_card,
                                              lock_timeout_seconds=PRODUCTION_TIMEOUT_SECONDS)
            fetch_odds = make_odds_fetcher(conn, open_session=open_session, fetch_win_odds=fetch_win_odds,
                                           lock_timeout_seconds=PRODUCTION_TIMEOUT_SECONDS)

            while True:
                cycles += 1
                now = _now()
                races = target_races(conn, race_date)
                posts = [race_start(str(r.race_date), r.start_time) for r in races.itertuples(index=False)]
                pending = [p for p in posts if p is not None and now < slot_windows(p, plan)[-1].window_end]
                due = [p for p in pending if any(w.planned_at <= now < w.window_end for w in slot_windows(p, plan))]
                if card_loaded is None or now - card_loaded >= CARD_REFRESH:
                    try:
                        refresh_card()
                        card_loaded = now
                    except JvLinkBusyError as exc:
                        print(f"  出馬表の更新を見送りました（次の周期で再試行）: {exc}")
                    except JvLinkError as exc:
                        print(f"  出馬表の更新に失敗（続行します）: {exc}")
                if not due:
                    # 枠の外の空き時間に、出馬表が変わったレースの基本勝率を先に作っておく（値は枠の中で作るのと同じ。
                    # キャッシュの署名も同じなので、変われば作り直す）。次の枠が始まるまでに終わる見込みのときだけ行う。
                    prewarm_base_predictions(conn, race_date=race_date, races=races, now=now, plan=plan,
                                             predict=predict, perf=perf, log=log_warning)
                try:
                    results = run_due_slots(conn, race_date=race_date, clock=_now, fetch_odds=fetch_odds, predict=predict,
                                            model=info, odds_stage=stage, final_odds=final, plan=plan,
                                            final_odds_by_slot=final_by_slot, on_timing=log_timing,
                                            on_warning=log_warning, perf=perf)
                except JvLinkBusyError as exc:
                    # 他プロセス（研究系）がJV-Linkを使用中。本番は最優先なので長めに待った上でこれでも
                    # 取れなければ、クラッシュさせず今回の周期をあきらめて次のpollへ回す（枠に間に合えば次回成功する）。
                    print(f"  {exc}")
                    results = []
                for r in results:
                    label = plan.label(r.slot)
                    print(f"[{_now():%H:%M:%S}] {r.race_key} {label}: {r.status} {r.message} {f'{r.rows}頭' if r.rows else ''}")
                    # 10分前が保存できたら公開を予約する（一般公開の最終予測は10分前）。**別プロセスで動くので、ここでは待たない。**
                    # 公開が失敗しても本番の予測・DB保存・次のレースには影響させない（例外は外に出さない）
                    if publisher is not None:
                        try:
                            publisher.notify(str(r.race_key), str(r.slot), str(r.status))
                        except Exception as exc:  # noqa: BLE001  公開の都合で本番を止めない
                            print(f"  公開の予約に失敗しました（本番は続きます）: {type(exc).__name__}")
                if not pending or (args.max_cycles and cycles >= args.max_cycles):
                    print("この日の全レースの時点処理が終わりました。" if not pending else "指定の回数で終了します。")
                    break
                time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("\n中断しました（保存済みの予測はそのまま残ります。再開すると未完了の時点から続けます）。")
        return 130
    return 0


def cmd_show_timepoints(args: argparse.Namespace) -> int:
    from keiba_ai.timepoints import SLOT_LABELS, SLOTS, snapshot_rows

    with db.connect(args.db) as conn:
        row = conn.execute("SELECT race_id FROM jv_races WHERE race_key = ?", (args.race_key,)).fetchone()
        if row is None:
            raise KeibaAIError(f"レースがありません: {args.race_key}")
        runs = {s: r for s, *r in conn.execute(
            "SELECT slot, status, odds_acquired_at, predicted_at, message FROM timepoint_runs WHERE race_id = ?", (row[0],))}
        for slot in SLOTS:
            run = runs.get(slot)
            print(f"\n[{SLOT_LABELS[slot]}] 状態: {run[0] if run else '未実行'}  取得 {run[1] if run else '—'}  {run[3] or '' if run else ''}")
            table = snapshot_rows(conn, row[0], slot)
            for r in table.itertuples(index=False):
                ev = "—" if r.expected_value is None or r.expected_value != r.expected_value else f"{r.expected_value:.2f}"
                odds = "—" if r.odds_used is None or r.odds_used != r.odds_used else f"{r.odds_used:.1f}"
                rank = "—" if r.expected_value_rank is None or r.expected_value_rank != r.expected_value_rank else int(r.expected_value_rank)
                print(f"  {rank!s:>3} {r.horse_number} {r.horse_name or '':12s} AI勝率 {r.win_probability * 100:5.1f}%  オッズ {odds:>6}  期待値 {ev}")
    return 0


def cmd_evaluate_timepoints(args: argparse.Namespace) -> int:
    import numpy as np
    import pandas as pd

    from keiba_ai.lgbm_evaluation import race_log_loss
    from keiba_ai.metrics import calibration_table, probability_metrics

    with db.connect(args.db) as conn:
        frame = pd.read_sql_query(
            """SELECT tp.race_id, tp.slot, tp.horse_number, tp.win_probability, tp.expected_value, re.finish_position,
                      re.abnormal_code
               FROM timepoint_predictions tp
               JOIN jv_runners ru ON ru.race_id = tp.race_id AND ru.horse_number = tp.horse_number
               JOIN jv_runner_results re ON re.race_id = ru.race_id AND re.horse_id = ru.horse_id""", conn)
    if frame.empty:
        print("確定結果が入った時点別予測がまだありません（成績は開催の翌週月曜に import-current-results で取り込みます）。")
        return 0
    frame["target"] = (pd.to_numeric(frame["finish_position"], errors="coerce") == 1).astype(int)
    for slot in ("30", "20", "10"):
        part = frame[frame["slot"] == slot].reset_index(drop=True)
        if part.empty or part["target"].nunique() < 2:
            print(f"{slot}分前: データなし")
            continue
        p = part["win_probability"].to_numpy(dtype=float)
        m = probability_metrics(part["target"].to_numpy(), p)
        print(f"{slot}分前: {part['race_id'].nunique()}レース  race-LogLoss {race_log_loss(part, p):.4f}  LogLoss {m['log_loss']:.5f}"
              f"  Brier {m['brier_score']:.5f}  AUC {m['roc_auc']:.4f}")
        for row in calibration_table(part["target"].to_numpy(), p):
            if row["count"]:
                print(f"    {row['range']}: {row['count']:>5}頭  予測平均 {row['mean_predicted']:.3f}  実勝率 {row['actual_win_rate']:.3f}")
    _ = np
    return 0


# 前向き検証の集計で使う帯（v5 の検証で使ったものと同じ区切り）
FORWARD_RATIO_EDGES = (0.7, 0.8, 0.9, 1.0, 1.05, 1.10, 1.20, 1.30)
FORWARD_RATIO_LABELS = ("0.7未満", "0.7〜0.8", "0.8〜0.9", "0.9〜1.0", "1.0〜1.05", "1.05〜1.10", "1.10〜1.20", "1.20〜1.30", "1.30以上")
FORWARD_ODDS_EDGES = (2.0, 4.0, 7.0, 10.0, 20.0, 50.0)
FORWARD_ODDS_LABELS = ("2倍未満", "2〜4倍", "4〜7倍", "7〜10倍", "10〜20倍", "20〜50倍", "50倍以上")


def _forward_band(values, edges, labels):  # type: ignore[no-untyped-def]
    import numpy as np
    import pandas as pd

    return pd.Categorical.from_codes(np.digitize(values.to_numpy(dtype=float), edges, right=False), categories=list(labels), ordered=True)


def _forward_bet_summary(part) -> str:  # type: ignore[no-untyped-def]
    """1点100円で買ったと仮定した場合の集計（購入はしません。評価のための計算だけです）。"""
    bets = len(part)
    if not bets:
        return "     0点"
    hits = int(part["hit"].sum())
    roi = float(part["payout"].sum()) / (bets * 100.0) * 100.0
    return f"{bets:>6}点  的中 {hits:>4}  的中率 {hits / bets * 100:>5.1f}%  回収率 {roi:>6.1f}%"


RANK_COLUMN_FOR = {"EV_current": "ev_current_rank", "EV_projected": "ev_projected_rank",
                   "EV_conservative": "ev_conservative_rank"}
VALUE_COLUMN_FOR = {"EV_current": "ev_current", "EV_projected": "ev_projected", "EV_conservative": "ev_conservative"}


def _threshold_rows(settled, kind: str, thresholds=(1.00, 1.05)):  # type: ignore[no-untyped-def] # noqa: ANN001, ANN202
    """EV順位1位かつ閾値以上のときだけ1レース1頭買ったと仮定した集計（購入はしない）。"""
    import numpy as np
    import pandas as pd

    from keiba_ai.primary_ev import RANK_COLUMNS, VALUE_COLUMNS

    rank_column, value_column = RANK_COLUMNS[kind], VALUE_COLUMNS[kind]
    top = settled[pd.to_numeric(settled[rank_column], errors="coerce") == 1]
    rows = []
    for threshold in thresholds:
        bets = top[pd.to_numeric(top[value_column], errors="coerce") >= threshold]
        hits = bets["hit"].to_numpy() if len(bets) else np.array([], dtype=int)
        streak = best = 0
        for hit in hits:
            streak = 0 if hit else streak + 1
            best = max(best, streak)
        rows.append({"kind": kind, "threshold": threshold, "bets": int(len(bets)), "hits": int(bets["hit"].sum()) if len(bets) else 0,
                     "hit_rate": float(bets["hit"].mean()) if len(bets) else None,
                     "recovery_rate_pct": float(bets["payout"].sum()) / (len(bets) * 100) * 100 if len(bets) else None,
                     "max_losing_streak": int(best)})
    return rows


def cmd_forward_report(args: argparse.Namespace) -> int:
    """有効化以降の最終予測（前向き検証）を累積集計する。予測・結果の行は読むだけで書き換えない。"""
    import pandas as pd

    from keiba_ai.primary_ev import SHORT_LABELS, load_primary_ev

    primary = load_primary_ev()
    since = _date(args.since) if args.since else None
    # 既定は「各レースで発走に最も近い保存済みの時点」（5分前が無ければ10分前…のフォールバック）
    where = "WHERE slot = ?" if args.slot else (
        "WHERE (race_id, CAST(slot AS INTEGER)) IN"
        " (SELECT race_id, MIN(CAST(slot AS INTEGER)) FROM timepoint_predictions GROUP BY race_id)")
    params = [args.slot] if args.slot else []
    with db.connect(args.db) as conn:
        frame = pd.read_sql_query(
            f"""SELECT race_id, race_date, place_name, race_number, horse_number, horse_name, model_version, feature_set_version,
                      slot, is_final, predicted_at, win_probability, market_probability, ai_market_ratio, odds_30min, odds_20min,
                      odds_10min, predicted_final_odds, predicted_final_odds_conservative, ev_current, ev_projected, ev_conservative,
                      ev_current_rank, ev_projected_rank, ev_conservative_rank, actual_finish_position, actual_final_odds,
                      actual_win_payout_yen, result_settled
               FROM timepoint_results {where}""", conn, params=params)
    if since:
        frame = frame[frame["race_date"] >= since]
    if args.model:
        frame = frame[frame["model_version"] == args.model]
    if frame.empty:
        print("対象の最終予測がまだありません。")
        return 0

    settled = frame[frame["result_settled"] == 1].copy()
    pending = frame.loc[frame["result_settled"] != 1, "race_id"].nunique()
    period = f"{frame['race_date'].min()}〜{frame['race_date'].max()}"
    slots = sorted(frame["slot"].unique())
    print(f"前向き検証（最終予測。時点 {'/'.join(f'{x}分前' for x in slots)}）  期間 {period}  モデル {sorted(frame['model_version'].unique())}")
    print(f"  主に見る期待値（Primary EV）: {primary.primary}（{SHORT_LABELS[primary.primary]}）"
          f"{'' if not primary.decided_on else f'  判定: {primary.decided_on}'}")
    print(f"  予測済み {frame['race_id'].nunique()}レース / {len(frame)}頭   結果確定 {settled['race_id'].nunique()}レース   結果待ち {pending}レース")
    versions = sorted(frame["model_version"].unique())
    if len(versions) > 1:  # モデルを切り替えたあとは、切替点が分かるように版ごとの期間・件数を出す
        print("  モデル版ごと（モデルを切り替えたため、成績は版ごとに見るのが公平です。--model で絞れます）:")
        for version in versions:
            part = frame[frame["model_version"] == version]
            print(f"    {version}: {part['race_date'].min()}〜{part['race_date'].max()}  "
                  f"{part['race_id'].nunique()}レース / 結果確定 {part[part['result_settled'] == 1]['race_id'].nunique()}レース")
    if settled.empty:
        print("  確定した結果がまだないため、的中率・回収率はまだ集計できません（成績は開催の翌週月曜に import-current-results で取り込みます）。")
        return 0

    settled["hit"] = (pd.to_numeric(settled["actual_finish_position"], errors="coerce") == 1).astype(int)
    settled["payout"] = pd.to_numeric(settled["actual_win_payout_yen"], errors="coerce").fillna(0.0) * settled["hit"]
    print("\n■ 各EVの1位を1レース1点買いした場合（購入はしていません。評価のための計算です）")
    from keiba_ai.primary_ev import RANK_COLUMNS

    order = (primary.primary, *primary.secondary)
    for kind in order:
        mark = "主" if kind == primary.primary else "参考"
        top = settled[settled[RANK_COLUMNS[kind]] == 1]
        print(f"  [{mark}] {kind:<17} 1位  {_forward_bet_summary(top)}")

    print("\n■ EV1位かつ閾値以上のときだけ買った場合（1レース最大1頭）")
    for kind in order:
        mark = "主" if kind == primary.primary else "参考"
        for row in _threshold_rows(settled, kind):
            if row["bets"]:
                print(f"  [{mark}] {kind} >= {row['threshold']:.2f}  {row['bets']:>5}点  的中 {row['hits']:>4}"
                      f"  的中率 {row['hit_rate'] * 100:>5.1f}%  回収率 {row['recovery_rate_pct']:>6.1f}%"
                      f"  最大連敗 {row['max_losing_streak']}")
            else:
                print(f"  [{mark}] {kind} >= {row['threshold']:.2f}      0点（該当なし）")

    for column, label in (("ev_current_rank", "EV_current 順位別"), ("ev_projected_rank", "EV_projected 順位別")):
        print(f"\n■ {label}")
        ranks = pd.to_numeric(settled[column], errors="coerce")
        for rank in (1, 2, 3, 4, 5):
            print(f"  {rank}位       {_forward_bet_summary(settled[ranks == rank])}")
        print(f"  6位以下   {_forward_bet_summary(settled[ranks >= 6])}")

    print("\n■ AI勝率 ÷ 市場勝率（AI・市場比）の帯別")
    usable = settled[settled["ai_market_ratio"].notna()].copy()
    if usable.empty:
        print("  市場勝率が保存された予測がありません。")
    else:
        usable["band"] = _forward_band(usable["ai_market_ratio"], FORWARD_RATIO_EDGES, FORWARD_RATIO_LABELS)
        for band, part in usable.groupby("band", observed=True):
            print(f"  {str(band):<10} n {len(part):>5}  AI勝率 {part['win_probability'].mean():.3f}  市場勝率 {part['market_probability'].mean():.3f}"
                  f"  実勝率 {part['hit'].mean():.3f}  回収率 {part['payout'].sum() / (len(part) * 100.0) * 100:>6.1f}%")

    print("\n■ 10分前オッズ帯別の当たり具合（キャリブレーション）")
    usable = settled[settled["odds_10min"].notna()].copy()
    if usable.empty:
        print("  10分前オッズが保存された予測がありません。")
    else:
        usable["band"] = _forward_band(usable["odds_10min"], FORWARD_ODDS_EDGES, FORWARD_ODDS_LABELS)
        for band, part in usable.groupby("band", observed=True):
            print(f"  {str(band):<9} n {len(part):>5}  AI勝率 {part['win_probability'].mean():.4f}  実勝率 {part['hit'].mean():.4f}"
                  f"  実単勝回収率 {part['payout'].sum() / (len(part) * 100.0) * 100:>6.1f}%")
    if not args.slot:
        _compare_slots(conn_path=args.db, since=since, model=args.model, primary=primary)
    print("\n（この集計は評価専用です。自動購入は行いません。）")
    return 0


def _compare_slots(*, conn_path: str, since: str | None, model: str | None, primary) -> None:  # noqa: ANN001
    """10分前と5分前の最終予測を、同じ条件で並べて比べる（どちらも保存済みの値だけを使う）。"""
    import pandas as pd

    from keiba_ai.primary_ev import SHORT_LABELS

    with db.connect(conn_path) as conn:
        frame = pd.read_sql_query(
            """SELECT race_id, race_date, slot, model_version, win_probability, odds_10min, odds_5min, ev_current, ev_projected,
                      ev_conservative, ev_current_rank, ev_projected_rank, ev_conservative_rank, actual_finish_position,
                      actual_win_payout_yen, result_settled
               FROM timepoint_results WHERE slot IN ('10', '5')""", conn)
    if since:
        frame = frame[frame["race_date"] >= since]
    if model:
        frame = frame[frame["model_version"] == model]
    settled = frame[frame["result_settled"] == 1].copy()
    if settled.empty:
        return
    settled["hit"] = (pd.to_numeric(settled["actual_finish_position"], errors="coerce") == 1).astype(int)
    settled["payout"] = pd.to_numeric(settled["actual_win_payout_yen"], errors="coerce").fillna(0.0) * settled["hit"]
    slots = [s for s in ("10", "5") if (settled["slot"] == s).any()]
    if len(slots) < 2:
        return
    print(f"\n■ 10分前 と 5分前 の比較（{primary.primary}＝{SHORT_LABELS[primary.primary]}）")
    print("  時点   条件        購入   的中  的中率   回収率  最大連敗  平均EV  平均オッズ")
    for slot in slots:
        part = settled[settled["slot"] == slot]
        odds_column = "odds_5min" if slot == "5" else "odds_10min"
        for row in _threshold_rows(part, primary.primary):
            top = part[pd.to_numeric(part[RANK_COLUMN_FOR[primary.primary]], errors="coerce") == 1]
            bets = top[pd.to_numeric(top[VALUE_COLUMN_FOR[primary.primary]], errors="coerce") >= row["threshold"]]
            mean_ev = float(pd.to_numeric(bets[VALUE_COLUMN_FOR[primary.primary]], errors="coerce").mean()) if len(bets) else 0.0
            mean_odds = float(pd.to_numeric(bets[odds_column], errors="coerce").mean()) if len(bets) else 0.0
            recovery = f"{row['recovery_rate_pct']:>6.1f}%" if row["recovery_rate_pct"] is not None else "    --"
            rate = f"{row['hit_rate'] * 100:>5.1f}%" if row["hit_rate"] is not None else "   --"
            print(f"  {slot:>2}分前 EV>={row['threshold']:.2f}  {row['bets']:>5}  {row['hits']:>5}  {rate}  {recovery}"
                  f"  {row['max_losing_streak']:>7}  {mean_ev:>6.2f}  {mean_odds:>9.1f}")


def cmd_backfill_timeseries_odds(args: argparse.Namespace) -> int:
    """0B41 を過去のレースについて取り込む。既定では30/20/10分前に利用可能だった最新の発表だけを保存する（--all-announcements で全発表）。

    予測対象外のレース（新馬・障害など）は既定で取り込まない。取り込み済み（0B41 の行がある）レースは読み飛ばすので再開できる。
    """
    from keiba_ai.history_schema import race_exclusion_reason
    from keiba_ai.jv_commands import open_session
    from keiba_ai.jv_service import fetch_timepoint_odds, fetch_win_odds
    from keiba_ai.jvlink_errors import JvLinkError
    from keiba_ai.prediction_timing import race_start

    start, end = _date(args.from_date), _date(args.to_date)
    with db.connect(args.db) as conn:
        # --redo を付けたときは、取り込み済みのレースも読み直す（例: 5分前の発表を後から足す）
        skip_done = "" if args.redo else \
            "AND NOT EXISTS (SELECT 1 FROM odds_snapshots o WHERE o.race_id = ra.race_id AND o.source = 'jvlink:0B41')"
        rows = conn.execute(
            f"""SELECT ra.race_key, ra.race_date, ra.start_time, ra.place_code, ra.data_kubun, ra.track_code, ra.condition_code_2yo,
                      ra.condition_code_3yo, ra.condition_code_4yo, ra.condition_code_5up, ra.condition_code_youngest
               FROM jv_races ra WHERE ra.race_date BETWEEN ? AND ?
               {skip_done}
               ORDER BY ra.race_id""", (start, end)).fetchall()
        targets = []
        for r in rows:
            if not args.include_excluded and race_exclusion_reason(
                    place_code=str(r[3]), data_kubun=str(r[4]), track_code=str(r[5] or ""), condition_codes=tuple(r[6:11])):
                continue
            post = race_start(str(r[1]), r[2])
            if post is not None:
                targets.append((str(r[0]), post))
        if args.max_races:
            targets = targets[: args.max_races]
        minutes = tuple(int(m) for m in str(args.minutes).split(",") if m.strip())
        mode = "全発表" if args.all_announcements else f"{'/'.join(str(m) for m in minutes)}分前に利用可能だった最新の発表だけ"
        print(f"0B41 を取り込むレース: {len(targets)}件（{mode}。取り込み済みは読み飛ばします。Ctrl+C で止めても続きから再開できます）")
        done = no_data = 0
        started = time.perf_counter()
        try:
            with open_session() as session:
                for key, post in targets:
                    try:
                        result = (fetch_win_odds(session, conn, key, "0B41") if args.all_announcements
                                  else fetch_timepoint_odds(session, conn, key, post, minutes))
                        done += 1
                        no_data += int(result.outcome.status != "ok")
                        if done % 200 == 0 or done == len(targets):
                            rate = (time.perf_counter() - started) / done
                            print(f"  {done}/{len(targets)} 件（該当データなし {no_data}件）  残り約{(len(targets) - done) * rate / 60:.0f}分", flush=True)
                    except JvLinkError as exc:
                        if not exc.is_communication_error:
                            raise
                        print(f"  {key}: 通信エラー（次回の実行で再取得します）", flush=True)
                    time.sleep(args.pause_seconds)
        except KeyboardInterrupt:
            print(f"\n中断しました（{done}件取り込み済み。再実行で続きから）。")
            return 130
    print(f"完了: {done}件（該当データなし {no_data}件）")
    return 0


def cmd_train_odds_stage(args: argparse.Namespace) -> int:
    """2段目モデル（時点オッズ）を学習する。基本モデルの学習期間（〜2024年）より後で、時点オッズと結果がそろったレースだけを使う。"""
    from keiba_ai.errors import InsufficientDataError
    from keiba_ai.lgbm_evaluation import build_evaluation_data, model_probabilities
    from keiba_ai.production_model_v2 import load_bundle_v2
    from keiba_ai.timepoint_odds_model import reconstruct_slot_odds, train_stage

    bundle = load_bundle_v2(resolve_lgbm_model(Path(args.models_dir), args.model_version))
    fit_to = str(bundle.metadata["training_period"]["to"])  # type: ignore[index]
    with db.connect(args.db) as conn:
        latest = str(conn.execute("SELECT MAX(ra.race_date) FROM jv_runner_results re JOIN jv_races ra ON ra.race_id = re.race_id").fetchone()[0])
        data = build_evaluation_data(conn, to_date=latest)
        frame = data.frame[data.frame["race_date"] > fit_to].reset_index(drop=True)
        frame["base_p"] = model_probabilities(bundle, frame)
        odds = reconstruct_slot_odds(conn, sorted(frame["race_id"].unique().tolist()))
    merged = frame.loc[:, ["race_id", "race_date", "horse_number", "target", "base_p"]].merge(odds, on=["race_id", "horse_number"], how="inner")
    status = 0
    for slot in args.slots:
        out = Path(args.models_dir) / "odds_stage" / f"slot{slot}-{_now():%Y%m%d-%H%M%S}"
        try:
            result = train_stage(merged, slot, out_dir=out)
        except InsufficientDataError as exc:
            print(f"{slot}分前: 学習しません — {exc}")
            status = 1
            continue
        print(f"{slot}分前: 学習 {result['train_races']}レース / 検証 {result['test_races']}レース  race-LogLoss 2段目 "
              f"{result['test_race_log_loss_stage']:.4f} / 基本 {result['test_race_log_loss_base']:.4f}  採用 {result['adopted']}  保存 {out}")
    return status


def cmd_evaluate_timepoint_models(args: argparse.Namespace) -> int:
    """時点オッズの2段目モデル: 2021〜2023年で学習・2024年で選択・2025年で最終テスト（2025年は選択に使わない）。"""
    import json
    import stat

    from keiba_ai.lgbm_commands import _find
    from keiba_ai.production_model_v2 import load_bundle_v2
    from keiba_ai.timepoint_backtest import run_all

    models_dir = Path(args.models_dir)
    dev, final = load_bundle_v2(_find(models_dir, "dev", None)), load_bundle_v2(_find(models_dir, "final", None))
    started = time.perf_counter()
    with db.connect(args.db) as conn:
        report = run_all(conn, dev_bundle=dev, final_bundle=final)
    out = models_dir / "evaluations" / f"timepoint-backtest-{_now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    out.chmod(stat.S_IREAD)
    print(f"保存（読み取り専用）: {out}  所要 {time.perf_counter() - started:.0f}秒")
    return 0


def cmd_activate_timepoint_model(args: argparse.Namespace) -> int:
    """run-timepoints が使う候補を切り替える（--candidate 名で有効化、--v3 で v3 の運用モデルだけに戻す）。"""
    import json

    registry = Path(args.models_dir) / "timepoint_registry.json"
    if args.v3:
        payload = {"active": None, "note": "v3 の運用モデル（win-lgbm-v3-final）だけで予測する", "changed_at": _now().isoformat(timespec="seconds")}
    else:
        TimepointCandidate(Path(args.models_dir) / "candidates" / args.candidate)  # SHA-256 と特徴量定義を照合してから有効にする
        payload = {"active": f"candidates/{args.candidate}", "changed_at": _now().isoformat(timespec="seconds")}
    registry.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"run-timepoints の候補: {payload['active'] or 'v3（候補なし）'}")
    return 0


def add_timepoint_commands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser("run-timepoints", help="発走30/20/10分前の3回だけオッズを取得して予測を保存する（10分前 = 最終予測）")
    p.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    p.add_argument("--poll-seconds", type=int, default=DEFAULT_POLL_SECONDS)
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.add_argument("--model-version", default=None)
    p.add_argument("--max-cycles", type=int, default=0)
    p.add_argument("--v3", action="store_true", help="有効な候補を使わず v3 の運用モデルだけで予測する")
    p.add_argument("--auto-publish", action="store_true",
                   help="5分前の予測が保存できたら、公開ページを別プロセスで更新する（失敗しても本番は止まらない）")
    p.add_argument("--publish-debounce", type=float, default=20.0,
                   help="5分前が続けて終わったときに公開をまとめる秒数（既定: %(default)s）")
    p.add_argument("--publish-log", default=str(Path("logs") / "publish.log"), help="公開処理のログ（既定: %(default)s）")
    p.add_argument("--publish-project", default=None, help="Cloudflare Pages のプロジェクト名（環境変数が無いとき）")
    p.add_argument("--publish-url", default=None, help="公開URL（反映確認に使う）")
    p.set_defaults(func=cmd_run_timepoints)
    p = sub.add_parser("activate-timepoint-model", help="run-timepoints が使う v4 候補を有効にする（--v3 で v3 に戻す）")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidate", help="models/lgbm/candidates/ の候補名（例: timepoint-v4-YYYYMMDD-HHMMSS）")
    group.add_argument("--v3", action="store_true")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_activate_timepoint_model)
    p = sub.add_parser("show-timepoints", help="保存済みの30/20/10分前の予測スナップショットを表示する")
    p.add_argument("--race-key", required=True, help="YYYYMMDDJJRR")
    p.set_defaults(func=cmd_show_timepoints)
    p = sub.add_parser("forward-report", help="有効化以降の10分前予測を前向き検証として累積集計する（評価専用。購入はしない）")
    p.add_argument("--since", help="この日以降の予測だけを集計する（例: 20260920）")
    p.add_argument("--model", help="このモデル版の予測だけを集計する")
    p.add_argument("--slot", choices=("30", "20", "10", "5"), help="この時点の予測だけを集計する（既定は各レースの最終予測）")
    p.set_defaults(func=cmd_forward_report)
    p = sub.add_parser("evaluate-timepoints", help="30/20/10分前の予測の LogLoss・Brier・AUC を時点ごとに集計する")
    p.set_defaults(func=cmd_evaluate_timepoints)
    p = sub.add_parser("evaluate-timepoint-models", help="時点オッズモデルを2021〜2023年で学習・2024年で選択し、2025年で最終テストする")
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.set_defaults(func=cmd_evaluate_timepoint_models)
    p = sub.add_parser("train-odds-stage", help="時点オッズの2段目モデルを学習する（データが足りなければ学習しない）")
    p.add_argument("--slots", nargs="*", default=["30", "20", "10"])
    p.add_argument("--models-dir", default=str(Path("models") / "lgbm"))
    p.add_argument("--model-version", default=None)
    p.set_defaults(func=cmd_train_odds_stage)
    p = sub.add_parser("backfill-timeseries-odds", help="過去のレースの0B41時系列オッズを取り込む（2段目モデルの学習データ用）")
    p.add_argument("--from-date", required=True)
    p.add_argument("--to-date", required=True)
    p.add_argument("--max-races", type=int, default=0)
    p.add_argument("--pause-seconds", type=float, default=0.2)
    p.add_argument("--all-announcements", action="store_true", help="全発表を保存する（既定は30/20/10分前の最新だけ）")
    p.add_argument("--include-excluded", action="store_true", help="予測対象外のレース（新馬・障害など）も取り込む")
    p.add_argument("--minutes", default="30,20,10", help="保存する時点（分前）。例: 5 だけを足すときは --minutes 5 --redo")
    p.add_argument("--redo", action="store_true", help="取り込み済みのレースも読み直す（時点を後から足すとき）")
    p.set_defaults(func=cmd_backfill_timeseries_odds)
