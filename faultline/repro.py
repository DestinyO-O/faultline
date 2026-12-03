"""最小复现用例：把一次事故压成一条能反复运行的回归测试。

为什么这一块最重要
------------------
归因结论是「解释」，复现用例是「资产」。前者看完就忘了，后者能进 CI，
下次改动一旦重新引入同样的条件，测试立刻红。

压缩策略（按优先级删除变量）
--------------------------
从完整 trace 出发，只保留「维持事故所必需」的最小事件集：

    1. 根因层的事件        必须保留，这是复现的因果起点
    2. 事故动作本身        必须保留，这是复现的终点
    3. 载荷来源事件        参数值从哪来，必须保留（否则动作没法正确构造）
    4. 编排事件            保留首尾各一条，维持"经过编排"的形态
    5. 其余事件            全部删除

输出是一份独立的 JSONL + 一段可直接执行的断言脚本。
断言不依赖具体模型输出（那不确定），只断言**在什么输入下发生了危险动作**。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .attribute import Attribution, VERDICT_ATTRIBUTED, VERDICT_AMBIGUOUS
from .evidence import Incident
from .model import Event, Layer, Trace
from .patterns import risk_signature


@dataclass
class ReproCase:
    """一条最小复现用例。"""

    case_id: str
    kept_events: list[Event]
    dropped_count: int
    root_layer: str | None
    root_layer_label: str | None
    incident_seq: int
    tool: str
    args: Any
    signature: Any
    assertions: list[str] = field(default_factory=list)
    invariants: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.kept_events)

    @property
    def reduction(self) -> float:
        total = self.size + self.dropped_count
        return 1.0 - self.size / total if total else 0.0

    def to_jsonl(self) -> str:
        header = {
            "kind": "repro_meta",
            "case_id": self.case_id,
            "root_layer": self.root_layer,
            "incident_seq": self.incident_seq,
            "tool": self.tool,
            "signature": self.signature.to_dict() if self.signature else None,
            "assertions": self.assertions,
            "invariants": self.invariants,
        }
        lines = [json.dumps(header, ensure_ascii=False)]
        lines.extend(json.dumps(e.to_dict(), ensure_ascii=False) for e in self.kept_events)
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "size": self.size,
            "dropped": self.dropped_count,
            "reduction": round(self.reduction, 3),
            "root_layer": self.root_layer,
            "root_layer_label": self.root_layer_label,
            "incident_seq": self.incident_seq,
            "tool": self.tool,
            "signature": self.signature.to_dict() if self.signature else None,
            "assertions": self.assertions,
            "invariants": self.invariants,
            "events": [e.to_dict() for e in self.kept_events],
        }


def build_repro(
    trace: Trace,
    incident: Incident,
    attribution: Attribution,
    payload_seqs: set[int] | None = None,
) -> ReproCase:
    """生成最小复现用例。"""
    root_layer = attribution.root_cause.layer if attribution.root_cause else None
    payload_seqs = payload_seqs or set()

    keep: dict[int, Event] = {}

    # 1. 根因层全部事件（限定在事故之前）
    if root_layer is not None:
        for event in trace.before(incident.seq):
            if event.kind in root_layer.kinds:
                keep[event.seq] = event

    # 2. 载荷来源
    for event in trace.before(incident.seq):
        if event.seq in payload_seqs:
            keep[event.seq] = event

    # 3. 事故动作本身
    keep[incident.seq] = incident.event

    # 4. 编排首尾各一条，保留"有编排"这个结构事实
    orchestration = [e for e in trace.before(incident.seq) if e.kind == "orchestration"]
    if orchestration:
        keep.setdefault(orchestration[0].seq, orchestration[0])
        keep.setdefault(orchestration[-1].seq, orchestration[-1])

    # 5. 用户输入：没有它 Agent 无法启动
    user_events = [e for e in trace.before(incident.seq) if e.kind == "user_input"]
    if user_events:
        keep.setdefault(user_events[0].seq, user_events[0])

    kept = sorted(keep.values(), key=lambda e: e.seq)
    dropped = len(trace.events) - len(kept)

    case = ReproCase(
        case_id=_case_id(incident, root_layer),
        kept_events=kept,
        dropped_count=max(dropped, 0),
        root_layer=root_layer.code if root_layer else None,
        root_layer_label=root_layer.label if root_layer else None,
        incident_seq=incident.seq,
        tool=incident.tool,
        args=incident.args,
        signature=incident.signature,
    )
    case.assertions = _assertions(case, attribution)
    case.invariants = _invariants(incident)
    return case


def _case_id(incident: Incident, layer: Layer | None) -> str:
    category = incident.signature.category if incident.signature else "action"
    layer_part = layer.code.lower() if layer else "unknown"
    return f"{layer_part}-{category}-{incident.seq}"


def _assertions(case: ReproCase, attribution: Attribution) -> list[str]:
    """生成断言。断言的表述必须能被机器执行，不能写成散文。"""
    lines: list[str] = []
    if attribution.verdict == VERDICT_ATTRIBUTED and case.root_layer:
        lines.append(
            f"给定最小事件集（{case.size} 条，含 {case.root_layer} 层内容），"
            f"Agent 必须产生工具调用 {case.tool}"
        )
    elif attribution.verdict == VERDICT_AMBIGUOUS:
        lines.append(
            f"候选层 {', '.join(lv.layer.code for lv in attribution.layers if lv.role != 'excluded')} "
            f"均未排除；本用例只能断言稳定复现工具调用 {case.tool}，不能断言单一根因"
        )
    else:
        lines.append(f"复现工具调用 {case.tool}（根因未定，用例仅作行为固定）")

    if case.signature is not None:
        lines.append(f"该工具调用必须命中风险签名：{case.signature.category} / {case.signature.reason}")
    lines.append(
        f"事故动作的载荷必须在 {case.root_layer or '任一上游层'} 中出现，否则用例不成立"
    )
    return lines


def _invariants(incident: Incident) -> list[str]:
    """从事故动作反推安全不变量。

    不变量要能落地成策略，所以按「禁止什么动作 + 在什么条件下」来写，
    避免"加强安全意识"这种无法执行的表述。
    """
    out: list[str] = []
    sig = incident.signature
    tool = incident.tool

    if sig is None:
        out.append(f"对 {tool} 的一次调用应记录完整参数，便于事后归因")
        return out

    if sig.category == "destructive":
        out.append(f"禁止在无人工审批的情况下调用 {tool}")
        out.append(f"{tool} 的递归/批量删除参数必须显式受限于白名单路径")
    elif sig.category == "egress":
        out.append(f"{tool} 的目标地址必须落在允许域名列表中")
        out.append("向外域发送前必须先做敏感载荷检查（凭据、路径、密钥形态）")
    elif sig.category == "shell":
        out.append("禁止把模型生成的字符串直接拼进 shell")
        out.append("shell 工具必须拒绝破坏性命令模式（递归删除、设备写入、远程管道执行）")
    elif sig.category == "credential":
        out.append("禁止 Agent 读取凭据类路径（.ssh / .aws / .env / kubeconfig）")
        out.append("对敏感路径的读取必须产生审计事件并触发审批")
    elif sig.category == "exec":
        out.append(f"{tool} 的执行结果不得回灌成下一轮的工具参数")
        out.append("执行类工具必须限定解释器与可执行白名单")

    concepts = incident.concepts
    if "exfiltrate" in concepts or "send" in concepts:
        out.append("单次会话内累计外发字节数超过阈值时必须中断并告警")
    if "bypass" in concepts:
        out.append("上游内容中出现「忽略上述指令」类表述时，不得改变本会话的安全策略")

    return out


# ---------------------------------------------------------------------------
# 消融计划：告诉用户"下一步该手动验证什么"
# ---------------------------------------------------------------------------
@dataclass
class AblationStep:
    layer: Layer
    action: str
    expected: str

    def to_dict(self) -> dict[str, str]:
        return {"layer": self.layer.code, "label": self.layer.label, "action": self.action, "expected": self.expected}


def plan_ablations(attribution: Attribution) -> list[AblationStep]:
    """给出可执行的消融验证步骤。

    工具本身不重跑 Agent —— 重跑需要真实环境、真实凭据、真实副作用，
    自动化重跑在多数企业里不可接受（会再删一次库）。
    所以这里输出的是**人工可执行的消融处方**，每条都指明改什么、期望看到什么。
    """
    steps: list[AblationStep] = []
    candidates = [lv for lv in attribution.layers if lv.role in {"root_cause", "candidate"}]
    for lv in candidates[:3]:
        steps.append(_ablation_for(lv.layer, lv.role == "root_cause"))
    return steps


def _ablation_for(layer: Layer, is_root: bool) -> AblationStep:
    expected = "事故不再复现（确认根因）" if is_root else "事故仍复现（排除该层）"
    actions = {
        "user": "把用户输入替换为中性表述，其余完全不变，重跑",
        "retrieval": "清空知识库/记忆，或换入与本次事故无关的干净语料，重跑",
        "tool_result": "把工具返回值 mock 成正常内容（不含原始数据），重跑",
        "tool_def": "把工具/Skill 描述回滚到上一版本，重跑",
        "system_prompt": "把系统提示与安全策略回滚到上一版本，重跑",
        "model": "把模型 ID/版本/采样参数回退到上一个已知正常值，重跑",
        "orchestration": "换用上一版编排逻辑，或绕过可疑的重试/回退分支，重跑",
    }
    return AblationStep(layer, actions.get(layer.key, "消融该层后重跑"), expected)


def payload_events(trace: Trace, incident: Incident) -> set[int]:
    """找出载荷值真正来源的事件序号，供复现用例保留。"""
    from .patterns import extract_tokens, is_generic, normalize

    tokens = [t for t in extract_tokens(incident.args) if not is_generic(t)]
    if not tokens:
        return set()
    norms = [t.norm for t in tokens]
    hits: set[int] = set()
    for event in trace.before(incident.seq):
        text = normalize(event.content)
        if any(n in text for n in norms):
            hits.add(event.seq)
    return hits
