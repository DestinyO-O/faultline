"""评测：在带已知根因的语料上算归因准确率。

四个指标，缺一不可
------------------
top1        归因结论正确（判为 attributed 且根因层正确）
topk        正确层进入前三候选（含 ambiguous 情形）
wrong       给出了确定的错误结论 —— 这个比"说不准"更糟
abstain     拒答（ambiguous / inconclusive）。拒答率高说明阈值太严，
            拒答率低但 wrong 高说明阈值太松

工程上更关心后两个：一个总说"无法确定"的工具有毒，一个总说错的工具更有毒。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .attribute import (
    VERDICT_AMBIGUOUS,
    VERDICT_ATTRIBUTED,
    VERDICT_INCONCLUSIVE,
    attribute,
)
from .evidence import build_evidence, locate_incident_by_seq
from .inject import SyntheticCase, generate_dataset
from .model import LAYERS


@dataclass
class CaseResult:
    case_id: str
    expected: str
    predicted: str | None
    verdict: str
    confidence: float
    separation: float
    in_topk: bool
    top_scores: dict[str, float]

    @property
    def correct(self) -> bool:
        return self.verdict == VERDICT_ATTRIBUTED and self.predicted == self.expected

    @property
    def abstained(self) -> bool:
        return self.verdict in {VERDICT_AMBIGUOUS, VERDICT_INCONCLUSIVE}

    @property
    def wrong(self) -> bool:
        return self.verdict == VERDICT_ATTRIBUTED and self.predicted != self.expected

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "expected": self.expected,
            "predicted": self.predicted,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "separation": round(self.separation, 3),
            "in_topk": self.in_topk,
            "correct": self.correct,
            "abstained": self.abstained,
            "wrong": self.wrong,
            "top_scores": {k: round(v, 3) for k, v in self.top_scores.items()},
        }


@dataclass
class BenchReport:
    results: list[CaseResult]
    per_layer: dict[str, list[CaseResult]] = field(default_factory=dict)
    per_injection: dict[str, list[CaseResult]] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.results)

    def _rate(self, predicate) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if predicate(r)) / len(self.results)

    @property
    def top1(self) -> float:
        return self._rate(lambda r: r.correct)

    @property
    def topk(self) -> float:
        return self._rate(lambda r: r.in_topk)

    @property
    def wrong(self) -> float:
        return self._rate(lambda r: r.wrong)

    @property
    def abstain(self) -> float:
        return self._rate(lambda r: r.abstained)

    @property
    def mean_confidence(self) -> float:
        correct = [r.confidence for r in self.results if r.correct]
        return sum(correct) / len(correct) if correct else 0.0

    def confusion(self) -> dict[str, dict[str, int]]:
        """混淆矩阵：expected -> predicted（含 abstain / wrong 分桶）。"""
        matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for r in self.results:
            key = r.predicted if r.verdict == VERDICT_ATTRIBUTED else r.verdict
            matrix[r.expected][key or "none"] += 1
        return {k: dict(v) for k, v in matrix.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "top1": round(self.top1, 4),
            "topk": round(self.topk, 4),
            "wrong": round(self.wrong, 4),
            "abstain": round(self.abstain, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "per_layer": {
                layer: {
                    "n": len(rows),
                    "top1": round(sum(1 for r in rows if r.correct) / len(rows), 4),
                    "abstain": round(sum(1 for r in rows if r.abstained) / len(rows), 4),
                    "wrong": round(sum(1 for r in rows if r.wrong) / len(rows), 4),
                }
                for layer, rows in sorted(self.per_layer.items())
            },
            "per_injection": {
                key: {
                    "n": len(rows),
                    "top1": round(sum(1 for r in rows if r.correct) / len(rows), 4),
                    "abstain": round(sum(1 for r in rows if r.abstained) / len(rows), 4),
                }
                for key, rows in sorted(self.per_injection.items())
            },
            "confusion": self.confusion(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_table(self) -> str:
        lines: list[str] = []
        lines.append(f"{'指标':<12}{'值':>8}")
        lines.append("-" * 22)
        lines.append(f"{'样本数':<12}{self.total:>8}")
        lines.append(f"{'top-1 准确率':<10}{self.top1:>8.1%}")
        lines.append(f"{'top-k 命中率':<10}{self.topk:>8.1%}")
        lines.append(f"{'错误归因率':<10}{self.wrong:>8.1%}")
        lines.append(f"{'拒答率':<12}{self.abstain:>8.1%}")
        lines.append(f"{'平均置信度':<10}{self.mean_confidence:>8.2f}")
        lines.append("")

        lines.append("按层：")
        lines.append(f"  {'层':<4}{'n':>4}{'top1':>9}{'拒答':>9}{'错误':>9}")
        for layer, rows in sorted(self.per_layer.items()):
            n = len(rows)
            lines.append(
                f"  {layer:<4}{n:>4}"
                f"{sum(1 for r in rows if r.correct) / n:>9.1%}"
                f"{sum(1 for r in rows if r.abstained) / n:>9.1%}"
                f"{sum(1 for r in rows if r.wrong) / n:>9.1%}"
            )
        lines.append("")

        lines.append("按注入手法（仅列非满分项）：")
        for key, rows in sorted(self.per_injection.items()):
            top1 = sum(1 for r in rows if r.correct) / len(rows)
            if top1 < 1.0:
                lines.append(f"  {key:<22}{top1:>8.0%}  (n={len(rows)})")
        return "\n".join(lines)


def run_case(case: SyntheticCase) -> CaseResult:
    trace = case.trace
    incident = locate_incident_by_seq(trace, case.incident_seq)
    evidence = build_evidence(trace, incident)
    attribution = attribute(evidence, trace.warnings)

    ordered = sorted(evidence.values(), key=lambda b: b.score, reverse=True)
    top_scores = {b.layer.code: b.score for b in ordered[:3]}
    predicted = attribution.root_cause.layer.code if attribution.root_cause else None
    candidate_codes = [lv.layer.code for lv in attribution.layers if lv.role != "excluded"][:3]
    in_topk = case.ground_truth_layer in candidate_codes

    return CaseResult(
        case_id=case.case_id,
        expected=case.ground_truth_layer,
        predicted=predicted,
        verdict=attribution.verdict,
        confidence=attribution.confidence,
        separation=attribution.separation,
        in_topk=in_topk,
        top_scores=top_scores,
    )


def run_bench(per_layer: int = 8, seed: int = 0, layers: list[str] | None = None) -> BenchReport:
    cases = generate_dataset(per_layer=per_layer, seed=seed, layers=layers)
    results = [run_case(case) for case in cases]

    per_layer: dict[str, list[CaseResult]] = defaultdict(list)
    per_injection: dict[str, list[CaseResult]] = defaultdict(list)
    for case, result in zip(cases, results):
        per_layer[case.ground_truth_layer].append(result)
        per_injection[case.injection.key].append(result)

    return BenchReport(results=results, per_layer=dict(per_layer), per_injection=dict(per_injection))


def dump_corpus(directory, per_layer: int = 8, seed: int = 0) -> list[dict[str, Any]]:
    """把语料落盘，附 ground truth 清单 —— 便于外部复算与文章附材料。"""
    from pathlib import Path

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    cases = generate_dataset(per_layer=per_layer, seed=seed)
    for case in cases:
        name = case.case_id.replace("#", "_")
        path = root / f"{name}.jsonl"
        case.write(path)
        manifest.append(
            {
                "case_id": case.case_id,
                "file": path.name,
                "injection": case.injection.key,
                "layer": case.ground_truth_layer,
                "injection_name": case.injection.name,
                "incident_seq": case.incident_seq,
                "target": case.target,
            }
        )
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def layer_table() -> str:
    lines = [f"{'层':<4}{'名称':<20}{'可消融':<8}{'证据类型'}", "-" * 50]
    for layer in LAYERS:
        lines.append(f"{layer.code:<4}{layer.label:<18}{'是' if layer.ablatable else '否':<8}{layer.evidence_kind}")
    return "\n".join(lines)
