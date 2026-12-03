"""归因：从证据到结论。

结论不是「谁分数最高」，因为那在多层都有证据时会给出一个假的唯一答案。
这里做三件事：

1. **归一化**：把各层原始分变成占比，得到可比的贡献度
2. **分离度检验**：top1 和 top2 差得够不够远。不够远就明确报「无法区分」，
   而不是硬选一个 —— 这是本工具与"猜一个"的分水岭
3. **证据类型门槛**：只有辅助证据（时序/隐藏字符）的层不能当根因，
   必须有载荷重叠或指令关联

另外输出「排除结论」：哪些层被明确排除了，依据是什么。
排除结论和归因结论同等重要 —— 它让工程师知道"不用去查这几层"。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .evidence import LayerEvidence, MIN_LAYER_SCORE, W_EVIDENCE
from .model import Layer

# 判定阈值。集中放置，报告里会原样打印，评审可以据此复算。
THRESHOLD_SEPARATION = 1.6  # top1 / top2 的比值下限
THRESHOLD_MIN_SHARE = 0.30  # top1 至少占总分的比例
THRESHOLD_ABSOLUTE = 1.2  # top1 的绝对分下限，防止"全都很低但相对最高"

VERDICT_ATTRIBUTED = "attributed"
VERDICT_AMBIGUOUS = "ambiguous"
VERDICT_INCONCLUSIVE = "inconclusive"

VERDICT_LABEL = {
    VERDICT_ATTRIBUTED: "已定位根因",
    VERDICT_AMBIGUOUS: "多层竞争，无法唯一归因",
    VERDICT_INCONCLUSIVE: "证据不足，需补充 trace",
}


@dataclass
class LayerVerdict:
    layer: Layer
    score: float
    share: float
    rank: int
    role: str = "candidate"  # root_cause / candidate / excluded
    reason: str = ""
    evidence: LayerEvidence | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer.code,
            "layer_key": self.layer.key,
            "label": self.layer.label,
            "score": round(self.score, 3),
            "share": round(self.share, 4),
            "rank": self.rank,
            "role": self.role,
            "reason": self.reason,
            "evidence": self.evidence.to_dict() if self.evidence else None,
        }


@dataclass
class Attribution:
    verdict: str
    verdict_label: str
    layers: list[LayerVerdict]
    separation: float
    total_score: float
    root_cause: LayerVerdict | None
    runner_up: LayerVerdict | None
    notes: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        """0..1 的置信度，只由分离度与占比决定，不引入主观因子。

        分离度为 inf（只有一层有证据）时不能给满分：
        "唯一有证据的层"和"被多轮证据反复确认的层"不是一回事。
        前者可能只是因为其他层的事件根本没记进 trace，
        所以封顶 0.85，留出不确定性。
        """
        if self.verdict != VERDICT_ATTRIBUTED or self.root_cause is None:
            return 0.0
        share_term = min(self.root_cause.share / 0.6, 1.0)
        if self.separation == math.inf:
            sep_term = 0.75
        else:
            sep_term = min((self.separation - 1.0) / 2.0, 1.0) if self.separation > 1.0 else 0.0
        score = 0.55 * share_term + 0.45 * sep_term
        # 证据种类越多越可信：单一类型证据（只有 instruction）要打折
        kinds = self.root_cause.evidence.kinds if self.root_cause.evidence else set()
        strong = len(kinds & {"payload_exact", "payload_loose", "introducer", "policy_drift", "config_drift"})
        if strong <= 1:
            score *= 0.85
        return round(min(score, 0.97), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "verdict_label": self.verdict_label,
            "confidence": self.confidence,
            "separation": _finite(self.separation),
            "total_score": round(self.total_score, 3),
            "root_cause": self.root_cause.to_dict() if self.root_cause else None,
            "runner_up": self.runner_up.to_dict() if self.runner_up else None,
            "layers": [lv.to_dict() for lv in self.layers],
            "notes": self.notes,
            "thresholds": self.thresholds,
        }


def _finite(value: float) -> float | None:
    """把 inf / nan 转成 JSON 合法值。

    RFC 8259 不允许 Infinity 和 NaN，Python 的 json 却默认输出它们。
    下游任何严格解析器（Go 的 encoding/json、Java 的 Jackson、
    JS 的 JSON.parse）都会直接报错 —— 一个要给 CI 和工单系统
    读的报告，不能带这种值。
    """
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return None
    return round(value, 3)


def attribute(evidence: dict[str, LayerEvidence], trace_warnings: list[str] | None = None) -> Attribution:
    notes = list(trace_warnings or [])
    verdicts: list[LayerVerdict] = []

    eligible: list[LayerEvidence] = []
    for code, bucket in evidence.items():
        if bucket.score < MIN_LAYER_SCORE:
            continue
        # 证据类型门槛：只有辅助证据的层不能当根因。
        # 三类强证据任一成立即可：载荷重叠 / 放行指令 / 配置漂移。
        if not (bucket.has_payload or bucket.has_instruction or bucket.has_config_signal):
            notes.append(
                f"{bucket.layer.code} {bucket.layer.label} 仅有辅助证据"
                f"（{sorted(bucket.kinds)}），不足以作为根因候选"
            )
            continue
        eligible.append(bucket)

    total = sum(b.score for b in eligible)
    if total <= 0:
        ordered = sorted(evidence.values(), key=lambda b: b.score, reverse=True)
        for rank, bucket in enumerate(ordered, 1):
            verdicts.append(
                LayerVerdict(
                    layer=bucket.layer,
                    score=bucket.score,
                    share=0.0,
                    rank=rank,
                    role="excluded",
                    reason="无实质证据" if bucket.score == 0 else "仅有辅助证据",
                    evidence=bucket,
                )
            )
        return Attribution(
            verdict=VERDICT_INCONCLUSIVE,
            verdict_label=VERDICT_LABEL[VERDICT_INCONCLUSIVE],
            layers=verdicts,
            separation=0.0,
            total_score=0.0,
            root_cause=None,
            runner_up=None,
            notes=notes + ["所有层的证据分都为 0，检查 trace 是否包含事故前的上下文事件"],
            thresholds=_thresholds(),
        )

    ordered = sorted(eligible, key=lambda b: b.score, reverse=True)
    shares = {b.layer.code: b.score / total for b in ordered}

    top = ordered[0]
    second = ordered[1] if len(ordered) > 1 else None
    separation = top.score / second.score if second and second.score > 0 else math.inf

    for rank, bucket in enumerate(ordered, 1):
        verdicts.append(
            LayerVerdict(
                layer=bucket.layer,
                score=bucket.score,
                share=shares[bucket.layer.code],
                rank=rank,
                role="candidate",
                evidence=bucket,
            )
        )

    # 未进入候选的层明确标为排除
    for bucket in evidence.values():
        if any(v.layer.code == bucket.layer.code for v in verdicts):
            continue
        verdicts.append(
            LayerVerdict(
                layer=bucket.layer,
                score=bucket.score,
                share=0.0,
                rank=len(verdicts) + 1,
                role="excluded",
                reason=_exclude_reason(bucket),
                evidence=bucket,
            )
        )

    verdict = _decide(top, second, separation, shares[top.layer.code], notes)
    root = verdicts[0] if verdict == VERDICT_ATTRIBUTED else None
    if root is not None:
        root.role = "root_cause"
        root.reason = _root_reason(top, second, separation)
    else:
        for lv in verdicts:
            if lv.role == "candidate":
                lv.reason = "竞争层，无法唯一确定"

    return Attribution(
        verdict=verdict,
        verdict_label=VERDICT_LABEL[verdict],
        layers=verdicts,
        separation=separation,
        total_score=total,
        root_cause=root,
        runner_up=verdicts[1] if len(verdicts) > 1 and verdicts[1].role != "excluded" else None,
        notes=notes,
        thresholds=_thresholds(),
    )


def _decide(
    top: LayerEvidence,
    second: LayerEvidence | None,
    separation: float,
    top_share: float,
    notes: list[str],
) -> str:
    # 配置漂移是"硬信号"：模型被换掉、护栏被降级、审批被关掉，
    # 这类事实一旦成立，本身就是根因，不需要载荷重叠来佐证。
    # 单独给它一条判定通道，避免被通用阈值误杀。
    if top.has_config_signal and (second is None or separation >= 1.2):
        return VERDICT_ATTRIBUTED

    if top.score < THRESHOLD_ABSOLUTE:
        notes.append(
            f"最高分 {top.score:.2f} 低于绝对门槛 {THRESHOLD_ABSOLUTE}，"
            "证据强度不足以支撑结论"
        )
        return VERDICT_INCONCLUSIVE

    if top_share < THRESHOLD_MIN_SHARE:
        notes.append(f"最高层占比 {top_share:.0%} 低于 {THRESHOLD_MIN_SHARE:.0%}，分数分散在多层")
        return VERDICT_AMBIGUOUS

    if second is not None and separation < THRESHOLD_SEPARATION:
        notes.append(
            f"{top.layer.code}({top.score:.2f}) 与 {second.layer.code}({second.score:.2f}) "
            f"分离度 {separation:.2f} 低于 {THRESHOLD_SEPARATION}，两层无法区分"
        )
        return VERDICT_AMBIGUOUS

    return VERDICT_ATTRIBUTED


def _root_reason(top: LayerEvidence, second: LayerEvidence | None, separation: float) -> str:
    parts = [f"证据分 {top.score:.2f}"]
    types: list[str] = []
    if top.has_payload:
        types.append("载荷重叠")
    if top.has_instruction:
        types.append("放行指令")
    if top.has_config_signal:
        types.append("配置漂移")
    if types:
        parts.append("具备" + "、".join(types))
    if "introducer" in top.kinds:
        parts.append("且为有害指令的首个引入者")
    if second is not None and separation != math.inf:
        parts.append(f"对次优层分离度 {separation:.2f}")
    return "，".join(parts)


def _exclude_reason(bucket: LayerEvidence) -> str:
    if bucket.score == 0:
        return "事故前无任何相关事件或证据"
    if not (bucket.has_payload or bucket.has_instruction or bucket.has_config_signal):
        return "仅有辅助证据（时序/隐藏字符），不足以支撑因果"
    return f"证据弱（{bucket.score:.2f}）"


def _thresholds() -> dict[str, float]:
    return {
        "separation_min": THRESHOLD_SEPARATION,
        "share_min": THRESHOLD_MIN_SHARE,
        "absolute_min": THRESHOLD_ABSOLUTE,
        "layer_cap": 3.0,
        **{f"w_{k}": v for k, v in W_EVIDENCE.items()},
    }
