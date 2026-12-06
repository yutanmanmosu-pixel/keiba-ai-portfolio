"""WIN5「期待値重視」モード（派生プラン）: 朝に保存した AI勝率はそのままに、**現在の単勝オッズだけ**を足して買い目を組み替える。

大事な分け方:
- AI勝率 … 朝の固定スナップショット（win5_prediction_horses）。ここでは読むだけで、絶対に上書きしない。
- 市場の情報 … 現在の単勝オッズ（odds_snapshots の最新）。表示のたびに計算し直してよい。

指標（すべて1レース内で完結）:
- market_probability … 1 ÷ 現在オッズ をレース内で正規化した市場の勝率
- ai_market_ratio … AI勝率 ÷ 市場勝率（1.0 より大きいほど市場より高く評価している）
- ev_current … AI勝率 × 現在の単勝オッズ（**単勝市場基準の期待値**。WIN5 そのものの期待値ではない）

買い目の選び方（暴走を抑える）:
- EV が大きいだけの大穴を自動的に優先しない。スコアは必ず AI勝率を掛け合わせた形にし、EV は上限・平方根・log・縮小で抑える。
- 各レースの coverage（選んだ馬のAI勝率の合計）に下限を設け、5レース突破の推定確率が「勝率重視」から落ちすぎないよう下限を置く。
- どのスコアを使うかは過去の WIN5 開催で決める（2022〜2024年だけで選び、2025・2026年は確認だけ）。
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field

import numpy as np

from keiba_ai.win5 import LEGS, Win5Plan, build_plan, check_points, normalize_probabilities

EV_CAP = 3.0            # EV の上限（F 方式・暴走防止の既定値）
LOG_EV_WEIGHT = 0.5     # D 方式: 1 + 重み × log(EV)
RATIO_SHRINK = 0.5      # E 方式: 1 + 縮小 × (AI/市場比 − 1)
MIN_COVERAGE = 0.30     # 各レースの coverage の下限（検証で見直す）
HIT_FLOOR_RATIO = 0.70  # 勝率重視の推定的中確率に対する下限（0.70 = 70%まで許容）
EV_MODE_LABEL = "期待値重視（単勝市場基準EV）"
PROBABILITY_MODE_LABEL = "勝率重視（朝の予測のまま）"
NO_ODDS_MESSAGE = "現在オッズ取得後に利用できます"


SETTINGS_PATH = "config/win5_ev.json"


def load_settings(path: str = SETTINGS_PATH) -> dict[str, object]:
    """スコア方式と制約の設定（過去の検証で決める）。設定が無ければ既定値。"""
    import json
    from pathlib import Path

    defaults = {"method": DEFAULT_METHOD, "min_coverage": MIN_COVERAGE, "hit_floor_ratio": HIT_FLOOR_RATIO,
                "decided_on": None, "evaluation": None,
                "note": "設定ファイルが無いため既定値（過去のWIN5開催で選び直す）"}
    file = Path(path)
    if not file.is_file():
        return defaults
    try:
        payload = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return defaults
    method = str(payload.get("method", DEFAULT_METHOD))
    if method not in SCORE_METHODS:
        return defaults
    return {**defaults, **payload, "method": method}


def save_settings(method: str, *, min_coverage: float, hit_floor_ratio: float, decided_on: str,
                  evaluation: str | None = None, note: str | None = None, path: str = SETTINGS_PATH) -> str:
    import json
    from datetime import datetime
    from pathlib import Path

    if method not in SCORE_METHODS:
        raise ValueError(f"使えないスコア方式です: {method}")
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"method": method, "min_coverage": min_coverage, "hit_floor_ratio": hit_floor_ratio,
                                "decided_on": decided_on, "evaluation": evaluation, "note": note,
                                "decided_at": datetime.now().astimezone().isoformat(timespec="seconds")},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    return str(file)


@dataclass(frozen=True)
class CurrentOdds:
    """1レース分の現在オッズ（発表時刻つき）。"""

    race_id: str
    odds: dict[str, float]
    popularity: dict[str, int]
    as_of: str | None

    @property
    def market_probability(self) -> dict[str, float]:
        inverse = {number: 1.0 / value for number, value in self.odds.items() if value and value > 0}
        total = sum(inverse.values())
        return {number: value / total for number, value in inverse.items()} if total > 0 else {}


def load_current_odds(conn: sqlite3.Connection, race_ids: list[str], as_of: str | None = None) -> dict[str, CurrentOdds]:
    """保存済みの単勝オッズから、各レースの最新の発表を読む（新しい取得はしない）。

    as_of を渡すと、その時刻までに発表・取得されたものだけを使う（過去の再現用）。
    """
    if not race_ids:
        return {}
    marks = ",".join("?" for _ in race_ids)
    limit = " AND o.official_timestamp <= ? AND o.fetched_at <= ?" if as_of else ""
    params: list[object] = list(race_ids)
    if as_of:
        params += [as_of, as_of]
    rows = conn.execute(
        f"""SELECT o.race_id, o.horse_number, o.odds, o.popularity, o.official_timestamp
            FROM odds_snapshots o
            WHERE o.race_id IN ({marks}) AND o.bet_type = 'win' AND o.odds IS NOT NULL
              AND o.odds_status = 'ok' AND o.data_kubun IN ('1', '2', '3'){limit}
              AND o.official_timestamp = (
                  SELECT MAX(s.official_timestamp) FROM odds_snapshots s
                  WHERE s.race_id = o.race_id AND s.bet_type = 'win' AND s.data_kubun IN ('1', '2', '3')
                    AND s.odds IS NOT NULL{limit.replace('o.', 's.')})""",
        params + (params[len(race_ids):] if as_of else []))
    by_race: dict[str, dict[str, object]] = {}
    for race_id, number, odds, popularity, announced in rows:
        entry = by_race.setdefault(str(race_id), {"odds": {}, "popularity": {}, "as_of": announced})
        entry["odds"][str(number).zfill(2)] = float(odds)  # type: ignore[index]
        if popularity:
            entry["popularity"][str(number).zfill(2)] = int(popularity)  # type: ignore[index]
    result: dict[str, CurrentOdds] = {}
    for race_id, entry in by_race.items():
        odds = entry["odds"]  # type: ignore[assignment]
        popularity = entry["popularity"] or _popularity_from_odds(odds)  # type: ignore[arg-type]
        result[race_id] = CurrentOdds(race_id, odds, popularity, entry["as_of"])  # type: ignore[arg-type]
    return result


def _popularity_from_odds(odds: dict[str, float]) -> dict[str, int]:
    """オッズの安い順に1番人気から。同じオッズは馬番の小さいほうを上にする（既存の並べ方と同じ）。"""
    order = sorted(odds, key=lambda number: (odds[number], number))
    return {number: rank for rank, number in enumerate(order, start=1)}


# ---- スコア方式（A〜F） ----------------------------------------------------------------------------------------


def score_probability(p: np.ndarray, ev: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """A: AI勝率のみ（勝率重視モードと同じ並び）。"""
    return p


def score_p_times_ev(p: np.ndarray, ev: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """B: AI勝率 × EV（EV をそのまま掛ける。比較用で、大穴に寄りやすい）。"""
    return p * np.nan_to_num(ev, nan=0.0)


def score_p_times_sqrt_ev(p: np.ndarray, ev: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """C: AI勝率 × √EV。"""
    return p * np.sqrt(np.clip(np.nan_to_num(ev, nan=0.0), 0.0, None))


def score_p_times_log_ev(p: np.ndarray, ev: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """D: AI勝率 × (1 + 重み × log EV)。log なので EV が大きくなっても効き方が鈍る。"""
    safe = np.clip(np.nan_to_num(ev, nan=1.0), 1e-6, None)
    return p * np.clip(1.0 + LOG_EV_WEIGHT * np.log(safe), 0.0, None)


def score_p_times_shrunk_ratio(p: np.ndarray, ev: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """E: AI勝率 × (1 + 縮小 × (AI/市場比 − 1))。市場より高く評価している馬を少しだけ持ち上げる。"""
    safe = np.nan_to_num(ratio, nan=1.0)
    return p * np.clip(1.0 + RATIO_SHRINK * (safe - 1.0), 0.0, None)


def score_p_times_capped_ev(p: np.ndarray, ev: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """F: AI勝率 × min(EV, 上限)。EV の上限で大穴の暴走を止める。"""
    return p * np.clip(np.nan_to_num(ev, nan=0.0), 0.0, EV_CAP)


SCORE_METHODS: dict[str, object] = {
    "A_probability": score_probability,
    "B_p_times_ev": score_p_times_ev,
    "C_p_times_sqrt_ev": score_p_times_sqrt_ev,
    "D_p_times_log_ev": score_p_times_log_ev,
    "E_p_times_shrunk_ratio": score_p_times_shrunk_ratio,
    "F_p_times_capped_ev": score_p_times_capped_ev,
}
DEFAULT_METHOD = "C_p_times_sqrt_ev"  # 検証で選び直す（config/win5_ev.json）


@dataclass
class LegMarket:
    """1レース分の、朝のAI勝率と現在の市場の情報。"""

    leg: int
    race_id: str
    horse_numbers: list[str]
    win_probabilities: np.ndarray          # 朝の保存値（合計1）
    current_odds: np.ndarray               # 現在の単勝オッズ（無ければ NaN）
    current_popularity: list[int | None] = field(default_factory=list)
    odds_as_of: str | None = None

    @property
    def has_odds(self) -> bool:
        return bool(np.isfinite(self.current_odds).any())

    @property
    def market_probability(self) -> np.ndarray:
        inverse = np.where(np.isfinite(self.current_odds) & (self.current_odds > 0), 1.0 / self.current_odds, np.nan)
        total = np.nansum(inverse)
        return inverse / total if total > 0 else np.full(len(self.win_probabilities), np.nan)

    @property
    def ev_current(self) -> np.ndarray:
        return self.win_probabilities * self.current_odds

    @property
    def ai_market_ratio(self) -> np.ndarray:
        market = self.market_probability
        return np.where(np.isfinite(market) & (market > 0), self.win_probabilities / market, np.nan)

    def scores(self, method: str) -> np.ndarray:
        function = SCORE_METHODS[method]
        return np.asarray(function(self.win_probabilities, self.ev_current, self.ai_market_ratio), dtype=float)  # type: ignore[operator]


def leg_markets(view_legs: list[dict[str, object]], odds: dict[str, CurrentOdds]) -> list[LegMarket]:
    """保存済みの各レースの馬（AI勝率つき）に、現在オッズを突き合わせる。"""
    markets = []
    for leg in view_legs:
        numbers = [str(h["horse_number"]).zfill(2) for h in leg["horses"]]  # type: ignore[index]
        probabilities = normalize_probabilities(np.array([float(h["win_probability"]) for h in leg["horses"]]))  # type: ignore[index]
        current = odds.get(str(leg["race_id"]))
        values = np.array([current.odds.get(number, np.nan) if current else np.nan for number in numbers], dtype=float)
        popularity = [current.popularity.get(number) if current else None for number in numbers]
        markets.append(LegMarket(int(leg["leg"]), str(leg["race_id"]), numbers, probabilities, values, popularity,
                                 current.as_of if current else None))
    return markets


def _pick(market: LegMarket, count: int, method: str, min_coverage: float) -> tuple[list[int], float, float]:
    """スコアの高い順に count 頭選ぶ。coverage が下限に届かなければ、勝率の高い馬と入れ替えて満たす。"""
    scores = market.scores(method)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], -market.win_probabilities[i], market.horse_numbers[i]))
    chosen = order[:count]
    coverage = float(market.win_probabilities[chosen].sum())
    if coverage < min_coverage:
        by_probability = sorted(range(len(scores)), key=lambda i: (-market.win_probabilities[i], market.horse_numbers[i]))
        for candidate in by_probability:
            if coverage >= min_coverage:
                break
            if candidate in chosen:
                continue
            # 最もスコアの低い採用馬と入れ替える（勝率の下限を満たすための最小限の修正）
            worst = min(chosen, key=lambda i: (scores[i], market.win_probabilities[i]))
            if market.win_probabilities[candidate] <= market.win_probabilities[worst]:
                continue
            chosen = [candidate if i == worst else i for i in chosen]
            coverage = float(market.win_probabilities[chosen].sum())
    score_mass = float(scores[chosen].sum())
    return chosen, coverage, score_mass


def build_ev_plan(markets: list[LegMarket], max_points: int, *, method: str = DEFAULT_METHOD,
                  min_coverage: float = MIN_COVERAGE, hit_floor_ratio: float = HIT_FLOOR_RATIO) -> dict[str, object]:
    """指定点数以内で「市場より割安と判断した馬」を優先しつつ、推定的中確率が落ちすぎない買い目を作る。

    手順:
      1. 勝率重視モードの買い目（build_plan）を作り、その推定的中確率を基準（下限の計算に使う）にする。
      2. 各レースの頭数の組み合わせを全探索し、スコアの高い順に選ぶ（coverage の下限は入れ替えで満たす）。
      3. 「推定的中確率 ≥ 基準 × hit_floor_ratio」を満たす組み合わせの中で、スコアの合計（対数和）が最大のものを選ぶ。
      4. 条件を満たす組み合わせが無ければ、推定的中確率が最大のものを選ぶ（勝率重視に寄せる）。
    """
    check_points(max_points)
    if len(markets) != LEGS:
        raise ValueError(f"WIN5 は{LEGS}レースです（指定: {len(markets)}）。")
    if not all(market.has_odds for market in markets):
        raise ValueError(NO_ODDS_MESSAGE)
    baseline = build_plan([m.win_probabilities for m in markets], [m.horse_numbers for m in markets], max_points)
    floor = baseline.hit_probability * hit_floor_ratio

    sizes = [len(m.horse_numbers) for m in markets]
    cache: dict[tuple[int, int], tuple[list[int], float, float]] = {}
    for index, market in enumerate(markets):
        for count in range(1, sizes[index] + 1):
            cache[(index, count)] = _pick(market, count, method, min_coverage)

    best: tuple[float, float, tuple[int, ...]] | None = None   # (スコア対数和, 推定的中確率, 頭数)
    fallback: tuple[float, tuple[int, ...]] | None = None       # (推定的中確率, 頭数)
    stack: list[int] = []

    def walk(index: int, points: int, hit: float, mass_log: float) -> None:
        nonlocal best, fallback
        if index == LEGS:
            counts = tuple(stack)
            if fallback is None or hit > fallback[0] + 1e-15:
                fallback = (hit, counts)
            if hit >= floor and (best is None or mass_log > best[0] + 1e-12
                                 or (abs(mass_log - best[0]) <= 1e-12 and hit > best[1])):
                best = (mass_log, hit, counts)
            return
        for count in range(1, sizes[index] + 1):
            if points * count > max_points:
                break
            _, coverage, mass = cache[(index, count)]
            if mass <= 0:
                continue
            stack.append(count)
            walk(index + 1, points * count, hit * coverage, mass_log + math.log(mass))
            stack.pop()

    walk(0, 1, 1.0, 0.0)
    counts = best[2] if best is not None else (fallback[1] if fallback is not None else tuple(1 for _ in range(LEGS)))
    legs = []
    hit_probability = 1.0
    total_points = 1
    for index, market in enumerate(markets):
        chosen, coverage, _mass = cache[(index, counts[index])]
        order = sorted(chosen, key=lambda i: (-market.scores(method)[i], -market.win_probabilities[i]))
        hit_probability *= coverage
        total_points *= len(chosen)
        legs.append({
            "leg": market.leg, "race_id": market.race_id, "coverage": coverage,
            "horse_numbers": [market.horse_numbers[i] for i in order],
            "selected_indexes": order,
            "odds_as_of": market.odds_as_of,
        })
    selected_ratio = [float(markets[i].ai_market_ratio[j]) for i, leg in enumerate(legs) for j in leg["selected_indexes"]]  # type: ignore[index]
    selected_ev = [float(markets[i].ev_current[j]) for i, leg in enumerate(legs) for j in leg["selected_indexes"]]  # type: ignore[index]
    return {
        "method": method, "max_points": max_points, "total_points": total_points, "hit_probability": hit_probability,
        "baseline_hit_probability": baseline.hit_probability,
        "hit_probability_difference_pt": (hit_probability - baseline.hit_probability) * 100,
        "min_coverage": min_coverage, "hit_floor_ratio": hit_floor_ratio,
        "met_floor": best is not None,
        "legs": legs,
        "mean_ai_market_ratio": float(np.nanmean(selected_ratio)) if selected_ratio else None,
        "mean_ev_current": float(np.nanmean(selected_ev)) if selected_ev else None,
        "horses_above_market": int(sum(1 for r in selected_ratio if r and r > 1.0)),
        "baseline_plan": baseline,
    }


def horse_labels(market: LegMarket, index: int) -> list[str]:
    """推奨理由の短いラベル（断定は避ける）。"""
    labels = []
    probability = market.win_probabilities[index]
    ratio = market.ai_market_ratio[index]
    ev = market.ev_current[index]
    popularity = market.current_popularity[index] if market.current_popularity else None
    if probability >= 0.25:
        labels.append("高勝率")
    if np.isfinite(ratio) and ratio >= 1.3:
        labels.append("市場より割安")
    if popularity and popularity >= 6 and probability >= 0.08:
        labels.append("人気以上に評価")
    if np.isfinite(ev) and ev >= 1.5 and probability < 0.08:
        labels.append("穴候補")
    if not labels and probability >= 0.15:
        labels.append("AI高評価")
    return labels


def plan_text(race_date: str, plan: dict[str, object]) -> str:
    """コピー用のテキスト（期待値重視）。"""
    lines = [f"WIN5 {race_date} {plan['max_points']}点プラン（期待値重視）"]
    for leg in plan["legs"]:  # type: ignore[union-attr]
        numbers = ",".join(str(int(n)) for n in leg["horse_numbers"])
        lines.append(f"Leg{leg['leg']}: {numbers}")
    lines.append(f"合計 {plan['total_points']}点")
    lines.append(f"推定的中確率 {float(plan['hit_probability']) * 100:.2f}%"
                 f"（勝率重視 {float(plan['baseline_hit_probability']) * 100:.2f}%）")
    return "\n".join(lines)


def compare_modes(markets: list[LegMarket], max_points: int, *, method: str = DEFAULT_METHOD,
                  min_coverage: float = MIN_COVERAGE, hit_floor_ratio: float = HIT_FLOOR_RATIO) -> dict[str, object]:
    """勝率重視（朝のまま）と期待値重視（現在オッズ）の比較。どのレースで買い目が変わったかも返す。"""
    probability_plan: Win5Plan = build_plan([m.win_probabilities for m in markets], [m.horse_numbers for m in markets], max_points)
    ev_plan = build_ev_plan(markets, max_points, method=method, min_coverage=min_coverage, hit_floor_ratio=hit_floor_ratio)
    changed = []
    for leg_plan, leg in zip(probability_plan.legs, ev_plan["legs"], strict=True):  # type: ignore[arg-type]
        if set(leg_plan.horse_numbers) != set(leg["horse_numbers"]):
            changed.append({"leg": leg_plan.leg, "probability_mode": list(leg_plan.horse_numbers),
                            "ev_mode": list(leg["horse_numbers"])})
    return {"probability_mode": probability_plan, "ev_mode": ev_plan, "changed_legs": changed}
