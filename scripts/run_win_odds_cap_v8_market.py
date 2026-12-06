"""単勝v8 EV戦略のオッズ上限（odds cap）粗探索の実行スクリプト（2026-09-26）。

v8_market_runner.run() を strict=True（厳密なnested walk-forward。評価年自身を学習・調整・閾値選択に
使わない）で実行し、追加済みの odds_cap_conditions / odds_band_diagnostic を含む評価結果を保存する。
**active v8モデル・本番DB・dashboardには一切触れない（評価専用の別経路）。**
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from keiba_ai import db
from keiba_ai import v8_market_runner
from keiba_ai.lgbm_commands import _v8_names_from

JST = ZoneInfo("Asia/Tokyo")
MODELS_DIR = Path("models") / "lgbm"
FRAME_CACHE = Path("data") / "snapshots" / "v8_plus_frame.pkl"
V8_EVALUATION = MODELS_DIR / "evaluations" / "v8-evaluation-20260920-212331.json"
OUT = MODELS_DIR / "evaluations" / f"v8-market-odds-cap-{datetime.now(JST):%Y%m%d-%H%M%S}.json"


def main() -> int:
    baseline = json.loads((MODELS_DIR / "baselines" / "v5-baseline.json").read_text(encoding="utf-8"))
    print(f"[{datetime.now(JST):%H:%M:%S}] frame cache読み込み: {FRAME_CACHE}")
    payload = pd.read_pickle(FRAME_CACHE)
    frame, base_names, pedigree_names, training_names = (
        payload["frame"], list(payload["base_names"]), list(payload["pedigree"]), list(payload["training"]))
    v8_names = _v8_names_from(str(V8_EVALUATION))
    names = [*base_names, *v8_names, *pedigree_names, *training_names]
    print(f"[{datetime.now(JST):%H:%M:%S}] v7: {len(base_names)}特徴量 / v8: {len(names)}特徴量 / {len(frame):,}行")
    with db.connect(str(db.DEFAULT_DB_PATH)) as conn:
        report = v8_market_runner.run(conn, params=baseline["base_params"], frame=frame,
                                      v7_names=list(base_names), v8_names=names, strict=True)
    report.pop("_artifacts", None)  # モデル本体は保存しない（評価専用。候補として登録もしない）
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[{datetime.now(JST):%H:%M:%S}] 完了（{report.get('seconds')}秒）。保存: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
