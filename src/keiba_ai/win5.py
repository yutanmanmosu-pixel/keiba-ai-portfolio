"""WIN5（重勝式）の早期予想の中身: 自信度・買い目の点数配分・推定的中確率。

考え方（単勝の期待値運用とは目的が違う）:
- 目的は「指定された点数以内で、5レースすべて当てる推定確率（WIN5_hit_probability）を最大にする」こと。
  単勝の期待値（EV）は補助表示で、買い目の組み立てには使わない（勝率で選ぶ）。
- 各レースで選んだ馬のAI勝率の合計を coverage とし、5レースの積を推定的中確率とする（各レース独立とみなす近似）。
- 自信度は「そのレースのAI1位が勝つ確率」を過去データで校正し、その分布の中での位置（0〜100）で表す。
  自信度が高いレースほど、AI1位の実際の勝率が高くなる（fit_confidence の校正で保証し、評価で確認する）。

**自動投票・自動購入は実装しない。買い目を出して保存するだけ。**
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

LEGS = 5
MIN_POINTS = 8
MAX_POINTS = 100
POINT_STEP = 4
POINT_CHOICES: tuple[int, ...] = tuple(range(MIN_POINTS, MAX_POINTS + 1, POINT_STEP))
CONFIDENCE_FEATURES: tuple[str, ...] = ("p1", "p1_minus_p2", "p1_minus_p3", "p1_plus_p2", "p1_plus_p2_plus_p3", "entropy")
# 自信度の見出し（0〜100 の自信度から決める。境目は過去データの分布を見て決めた）
CONFIDENCE_LABELS: tuple[tuple[int, str], ...] = ((70, "1強"), (40, "2頭中心"), (0, "混戦"))


def check_points(points: int) -> int:
    """買い目の上限点数は 8〜100 の4の倍数だけ受け付ける。"""
    if points not in POINT_CHOICES:
        raise ValueError(f"買い目の上限は {MIN_POINTS}〜{MAX_POINTS} の{POINT_STEP}点刻みで指定してください（指定: {points}）")
    return points


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """レース内の勝率の合計を1にする（負の値は0にしてから）。"""
    values = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    total = float(values.sum())
    if total <= 0:
        raise ValueError("レースの勝率がすべて0です。")
    return values / total


def race_entropy(probabilities: np.ndarray) -> float:
    """勝率分布のエントロピー（大きいほど混戦）。"""
    p = normalize_probabilities(probabilities)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def confidence_inputs(probabilities: np.ndarray) -> dict[str, float]:
    """自信度の材料（上位の勝率・差・合計・エントロピー）。"""
    p = np.sort(normalize_probabilities(probabilities))[::-1]
    padded = np.concatenate([p, np.zeros(3)])
    p1, p2, p3 = float(padded[0]), float(padded[1]), float(padded[2])
    return {"p1": p1, "p1_minus_p2": p1 - p2, "p1_minus_p3": p1 - p3, "p1_plus_p2": p1 + p2,
            "p1_plus_p2_plus_p3": p1 + p2 + p3, "entropy": race_entropy(probabilities)}


@dataclass(frozen=True)
class ConfidenceModel:
    """AI1位が勝つ確率を当てるロジスティック回帰と、自信度（0〜100）に直すための基準分布。"""

    coefficients: dict[str, float]
    intercept: float
    reference_scores: tuple[float, ...]  # 学習期間のレースの推定勝率（昇順）
    trained_races: int
    trained_years: tuple[str, ...] = ()

    def probability(self, probabilities: np.ndarray) -> float:
        x = confidence_inputs(probabilities)
        z = self.intercept + sum(self.coefficients[name] * x[name] for name in self.coefficients)
        return float(1 / (1 + math.exp(-max(min(z, 50.0), -50.0))))

    def score(self, probabilities: np.ndarray) -> int:
        """自信度 0〜100（学習期間のレースの中での位置。高いほどAI1位が勝ちやすい）。"""
        value = self.probability(probabilities)
        reference = np.asarray(self.reference_scores, dtype=float)
        if reference.size == 0:
            return int(round(100 * value))
        return int(round(100 * float(np.searchsorted(reference, value, side="right")) / reference.size))

    def label(self, probabilities: np.ndarray) -> str:
        score = self.score(probabilities)
        for threshold, label in CONFIDENCE_LABELS:
            if score >= threshold:
                return label
        return CONFIDENCE_LABELS[-1][1]

    def to_json(self) -> str:
        return json.dumps({"coefficients": self.coefficients, "intercept": self.intercept,
                           "reference_scores": list(self.reference_scores), "trained_races": self.trained_races,
                           "trained_years": list(self.trained_years)}, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> ConfidenceModel:
        payload = json.loads(text)
        return cls(coefficients=payload["coefficients"], intercept=payload["intercept"],
                   reference_scores=tuple(payload["reference_scores"]), trained_races=payload["trained_races"],
                   trained_years=tuple(payload.get("trained_years", ())))


def fit_confidence(races: list[np.ndarray], top1_won: np.ndarray, *, years: tuple[str, ...] = (),
                   reference_size: int = 2000) -> ConfidenceModel:
    """過去のレースの勝率分布と「AI1位が勝ったか」から、自信度の校正を学習する。"""
    from sklearn.linear_model import LogisticRegression

    if len(races) != len(top1_won):
        raise ValueError("レース数と結果の数が違います。")
    if len(races) < 100:
        raise ValueError(f"自信度の校正には100レース以上が必要です（指定: {len(races)}）。")
    x = np.array([[confidence_inputs(p)[name] for name in CONFIDENCE_FEATURES] for p in races], dtype=float)
    y = np.asarray(top1_won, dtype=int)
    model = LogisticRegression(max_iter=1000)
    model.fit(x, y)
    scores = 1 / (1 + np.exp(-(model.decision_function(x))))
    if scores.size > reference_size:  # 基準分布は等間隔に間引いて持つ（保存を小さくするため）
        scores = np.quantile(scores, np.linspace(0, 1, reference_size))
    return ConfidenceModel(coefficients={name: float(c) for name, c in zip(CONFIDENCE_FEATURES, model.coef_[0], strict=True)},
                           intercept=float(model.intercept_[0]), reference_scores=tuple(np.sort(scores).tolist()),
                           trained_races=len(races), trained_years=years)


@dataclass(frozen=True)
class LegPlan:
    leg: int
    horse_numbers: tuple[str, ...]
    probabilities: tuple[float, ...]
    coverage: float


@dataclass(frozen=True)
class Win5Plan:
    max_points: int
    legs: tuple[LegPlan, ...]
    total_points: int
    hit_probability: float
    counts: tuple[int, ...] = field(default=())

    def as_dict(self) -> dict[str, object]:
        return {"max_points": self.max_points, "total_points": self.total_points, "hit_probability": self.hit_probability,
                "counts": list(self.counts),
                "legs": [{"leg": leg.leg, "horse_numbers": list(leg.horse_numbers), "coverage": leg.coverage,
                          "probabilities": list(leg.probabilities)} for leg in self.legs]}


def coverage_of(probabilities: np.ndarray, count: int) -> float:
    """AI勝率の上位 count 頭を選んだときの coverage（選んだ馬の勝率の合計）。"""
    p = np.sort(normalize_probabilities(probabilities))[::-1]
    return float(p[:count].sum())


def best_counts(leg_probabilities: list[np.ndarray], max_points: int) -> tuple[tuple[int, ...], float]:
    """上限点数以内で推定的中確率が最大になる各レースの頭数（全探索。同点なら点数が少ないほう）。"""
    check_points(max_points)
    if len(leg_probabilities) != LEGS:
        raise ValueError(f"WIN5 は{LEGS}レースです（指定: {len(leg_probabilities)}）。")
    coverages = [[coverage_of(p, n) for n in range(0, len(p) + 1)] for p in leg_probabilities]
    sizes = [len(p) for p in leg_probabilities]
    best: tuple[int, ...] = tuple(1 for _ in range(LEGS))
    best_value, best_points = -1.0, None
    stack: list[tuple[int, ...]] = []

    def walk(leg: int, points: int, value: float) -> None:
        nonlocal best, best_value, best_points
        if leg == LEGS:
            if value > best_value + 1e-12 or (abs(value - best_value) <= 1e-12 and (best_points is None or points < best_points)):
                best, best_value, best_points = tuple(stack), value, points
            return
        for n in range(1, sizes[leg] + 1):
            if points * n > max_points:
                break
            stack.append(n)
            walk(leg + 1, points * n, value * coverages[leg][n])
            stack.pop()

    walk(0, 1, 1.0)
    return best, best_value


def build_plan(leg_probabilities: list[np.ndarray], horse_numbers: list[list[str]], max_points: int) -> Win5Plan:
    """上限点数以内で推定的中確率が最大になる買い目を作る（各レースはAI勝率の上位から採用）。"""
    counts, value = best_counts(leg_probabilities, max_points)
    legs = []
    total = 1
    for index, (probabilities, numbers, count) in enumerate(zip(leg_probabilities, horse_numbers, counts, strict=True), start=1):
        p = normalize_probabilities(probabilities)
        order = np.argsort(-p, kind="stable")[:count]
        chosen = [numbers[i] for i in order]
        legs.append(LegPlan(index, tuple(chosen), tuple(float(p[i]) for i in order), float(p[order].sum())))
        total *= count
    return Win5Plan(max_points=max_points, legs=tuple(legs), total_points=total, hit_probability=float(value), counts=tuple(counts))


def plan_from_selection(leg_probabilities: list[np.ndarray], horse_numbers: list[list[str]],
                        selected: list[list[str]], max_points: int | None = None) -> Win5Plan:
    """手で足し引きした買い目の、合計点数と推定的中確率を計算し直す（点数の上限は超えていてもそのまま返す）。"""
    legs, total, value = [], 1, 1.0
    for index, (probabilities, numbers, picks) in enumerate(zip(leg_probabilities, horse_numbers, selected, strict=True), start=1):
        p = normalize_probabilities(probabilities)
        index_of = {number: i for i, number in enumerate(numbers)}
        unknown = [number for number in picks if number not in index_of]
        if unknown:
            raise ValueError(f"{index}レース目に出走していない馬番があります: {', '.join(unknown)}")
        picked = list(dict.fromkeys(picks))  # 同じ馬番の重複は1つに
        if not picked:
            raise ValueError(f"{index}レース目の馬が選ばれていません。")
        chosen = sorted(picked, key=lambda number: (-p[index_of[number]], number))
        coverage = float(sum(p[index_of[number]] for number in chosen))
        legs.append(LegPlan(index, tuple(chosen), tuple(float(p[index_of[number]]) for number in chosen), coverage))
        total *= len(chosen)
        value *= coverage
    return Win5Plan(max_points=max_points or total, legs=tuple(legs), total_points=total, hit_probability=float(value),
                    counts=tuple(len(leg.horse_numbers) for leg in legs))


def compare_point_plans(leg_probabilities: list[np.ndarray], horse_numbers: list[list[str]],
                        choices: tuple[int, ...] = POINT_CHOICES) -> list[dict[str, object]]:
    """8〜100点の各上限について、推定的中確率と実際に使う点数を並べる（点数を増やす価値を見るため）。"""
    rows: list[dict[str, object]] = []
    previous: float | None = None
    for points in choices:
        plan = build_plan(leg_probabilities, horse_numbers, points)
        rows.append({"max_points": points, "used_points": plan.total_points, "hit_probability": plan.hit_probability,
                     "counts": list(plan.counts),
                     "gain_vs_previous": None if previous is None else plan.hit_probability - previous})
        previous = plan.hit_probability
    return rows
