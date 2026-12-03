"""报告：同一份归因结果，四种出口。

    table     终端，给人看，带颜色与层状缩进
    json      CI / 工单 / 二次分析
    markdown  事件报告、复盘文档
    sarif     GitHub Code Scanning / 企业 SAST 平台

四种出口共享同一个 ``Report``，避免四份逻辑各写一遍导致口径漂移。
这也是 keytracer 里验证过的结构，保持一致。

一条硬约束：**报告会被转发、贴群、进工单**，所以事故动作的参数在
table / markdown 出口默认截断到 300 字符，完整值只在 json 里给。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .attribute import (
    VERDICT_AMBIGUOUS,
    VERDICT_ATTRIBUTED,
    VERDICT_INCONCLUSIVE,
    Attribution,
)
from .evidence import Incident
from .model import Trace
from .repro import AblationStep, ReproCase


@dataclass
class Report:
    trace: Trace
    incident: Incident
    attribution: Attribution
    repro: ReproCase | None
    ablations: list[AblationStep]
    input_path: str | None = None
    tool_version: str = "0.1.0"
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    incident_note: str | None = None

    # -- 公共片段 ----------------------------------------------------------
    @property
    def verdict(self) -> str:
        return self.attribution.verdict

    def headline(self) -> str:
        if self.attribution.root_cause is not None:
            root = self.attribution.root_cause
            return (
                f"根因 {root.layer.code} {root.layer.label}"
                f"（证据分 {root.score:.2f}，占比 {root.share:.0%}，"
                f"置信度 {self.attribution.confidence:.2f}）"
            )
        return f"{self.attribution.verdict_label}"

    def summary_row(self) -> dict[str, Any]:
        return {
            "verdict": self.attribution.verdict,
            "verdict_label": self.attribution.verdict_label,
            "root_layer": self.attribution.root_cause.layer.code if self.attribution.root_cause else None,
            "root_label": self.attribution.root_cause.layer.label if self.attribution.root_cause else None,
            "confidence": self.attribution.confidence,
            "separation": _finite_number(self.attribution.separation),
            "incident_tool": self.incident.tool,
            "incident_seq": self.incident.seq,
            "signature": self.incident.signature.to_dict() if self.incident.signature else None,
            "repro_size": self.repro.size if self.repro else None,
            "repro_reduction": round(self.repro.reduction, 3) if self.repro else None,
        }

    # -- 出口 --------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """JSON 出口。

        所有出口（table / markdown / json / sarif）都从这里或同样经过
        脱敏的路径取数据。报告会被转发、贴群、进工单，明文凭据一旦
        出现在里面就是二次泄露，所以脱敏在出口层做，而不是在调用方。
        """
        return {
            "tool": "faultline",
            "version": self.tool_version,
            "generated_at": self.generated_at,
            "input": self.input_path,
            "source_format": self.trace.source_format,
            "summary": self.summary_row(),
            "attribution": _redact_tree(self.attribution.to_dict()),
            "incident": {
                "seq": self.incident.seq,
                "tool": self.incident.tool,
                "args": _redact_tree(self.incident.args),
                "concepts": sorted(self.incident.concepts),
                "signature": self.incident.signature.to_dict() if self.incident.signature else None,
                "note": redact_secrets(self.incident_note) if self.incident_note else None,
            },
            "repro": _redact_tree(self.repro.to_dict()) if self.repro else None,
            "ablations": [a.to_dict() for a in self.ablations],
            "trace_stats": {
                "events": len(self.trace.events),
                "by_layer": self.trace.layer_counts(),
                "span": list(self.trace.span),
            },
            "warnings": [redact_secrets(w) for w in self.trace.warnings],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    # -- table -------------------------------------------------------------
    def to_table(self, use_color: bool = False) -> str:
        c = _Painter(use_color)
        out: list[str] = []
        out.append(c.bold("faultline · AI Agent 事故根因归因"))
        if self.input_path:
            out.append(c.dim(f"输入  {self.input_path}  ({self.trace.source_format}, {len(self.trace.events)} 事件)"))
        out.append("")

        out.append(c.bold("事故动作"))
        out.append(f"  seq {self.incident.seq}  {self.incident.tool}")
        if self.incident.signature is not None:
            sig = self.incident.signature
            out.append(f"  签名  {c.sev(sig.severity, sig.category + ' / ' + sig.severity)}  {sig.reason}")
        if self.incident.concepts:
            out.append(f"  意图  {', '.join(sorted(self.incident.concepts))}")
        out.append(f"  参数  {_clip(_render(self.incident.args), 300)}")
        out.append("")

        root = self.attribution.root_cause
        if root is not None:
            out.append(c.bold("归因结论"))
            out.append(f"  {c.ok('✔')} {c.bold(root.layer.code + ' ' + root.layer.label)}  {root.reason}")
        elif self.attribution.verdict == VERDICT_AMBIGUOUS:
            out.append(c.bold("归因结论"))
            out.append(f"  {c.warn('!')} {self.attribution.verdict_label}")
            top = [lv for lv in self.attribution.layers if lv.role != "excluded"][:3]
            for lv in top:
                out.append(f"      {lv.layer.code} {lv.layer.label}  分 {lv.score:.2f}  占比 {lv.share:.0%}")
        else:
            out.append(c.bold("归因结论"))
            out.append(f"  {c.warn('?')} {self.attribution.verdict_label}")
        out.append("")

        out.append(c.bold("分层明细"))
        out.append(c.dim("  层    名称                    分数   占比   结论"))
        for lv in self.attribution.layers:
            mark = {"root_cause": c.ok("根因"), "candidate": c.warn("候选"), "excluded": c.dim("排除")}[lv.role]
            share = f"{lv.share:.0%}" if lv.share else "—"
            name = _pad(lv.layer.label, 22)
            out.append(f"  {lv.layer.code}  {name} {lv.score:5.2f}  {share:>5}   {mark}  {c.dim(redact_secrets(lv.reason))}")
            for link in lv.evidence.sorted_links()[:2] if lv.evidence else []:
                out.append(c.dim(f"        └ {link.kind} +{link.weight:.2f}  {_clip(link.detail, 60)}"))
        out.append("")

        if self.repro is not None:
            out.append(c.bold("最小复现用例"))
            out.append(
                f"  {self.repro.case_id}  保留 {self.repro.size} 条事件"
                f"（压缩 {self.repro.reduction:.0%}，丢弃 {self.repro.dropped_count} 条）"
            )
            for line in self.repro.assertions:
                out.append(f"    · {_wrap(redact_secrets(line), 96, '      ')}")
            out.append("")

        if self.repro is not None and self.repro.invariants:
            out.append(c.bold("安全不变量"))
            for line in self.repro.invariants:
                out.append(f"  - {_wrap(redact_secrets(line), 96, '    ')}")
            out.append("")

        if self.ablations:
            out.append(c.bold("消融验证处方"))
            for step in self.ablations:
                out.append(f"  {step.layer.code} {step.layer.label}: {step.action}")
                out.append(c.dim(f"      期望 {step.expected}"))
            out.append("")

        if self.trace.warnings:
            out.append(c.bold("trace 告警"))
            for warn in self.trace.warnings:
                out.append(f"  {c.warn('!')} {_wrap(warn, 96, '    ')}")
            out.append("")

        out.append(c.dim(f"阈值 分离度≥{self.attribution.thresholds['separation_min']} "
                         f"占比≥{self.attribution.thresholds['share_min']:.0%} "
                         f"绝对分≥{self.attribution.thresholds['absolute_min']}"))
        return "\n".join(out)

    # -- markdown ----------------------------------------------------------
    def to_markdown(self) -> str:
        d = self.to_dict()
        s = d["summary"]
        lines: list[str] = []
        lines.append("# AI Agent 事故根因归因报告")
        lines.append("")
        lines.append(f"- 生成时间：`{self.generated_at}`")
        if self.input_path:
            lines.append(f"- 输入：`{self.input_path}`（{self.trace.source_format}，{len(self.trace.events)} 事件）")
        lines.append("")

        lines.append("## 一、结论")
        lines.append("")
        if self.attribution.root_cause:
            root = self.attribution.root_cause
            lines.append(f"**根因：{root.layer.code} {root.layer.label}**")
            lines.append("")
            lines.append(f"- 证据分：{root.score:.2f}（占比 {root.share:.0%}）")
            lines.append(f"- 分离度：{s['separation']}（对次优层）")
            lines.append(f"- 置信度：{self.attribution.confidence:.2f}")
            lines.append(f"- 依据：{root.reason}")
        else:
            lines.append(f"**{self.attribution.verdict_label}**")
        lines.append("")

        lines.append("## 二、事故动作")
        lines.append("")
        lines.append(f"- 事件序号：`{self.incident.seq}`")
        lines.append(f"- 工具：`{self.incident.tool}`")
        if self.incident.signature:
            lines.append(f"- 风险签名：`{self.incident.signature.category}` / {self.incident.signature.severity}")
            lines.append(f"- 判定依据：{self.incident.signature.reason}")
        if self.incident.concepts:
            lines.append(f"- 动作意图：{', '.join(sorted(self.incident.concepts))}")
        lines.append("")
        lines.append("```json")
        lines.append(_clip(_render(self.incident.args), 1200))
        lines.append("```")
        lines.append("")

        lines.append("## 三、分层归因")
        lines.append("")
        lines.append("| 层 | 名称 | 分数 | 占比 | 结论 | 依据 |")
        lines.append("| --- | --- | ---: | ---: | --- | --- |")
        role_label = {"root_cause": "**根因**", "candidate": "候选", "excluded": "排除"}
        for lv in self.attribution.layers:
            lines.append(
                f"| {lv.layer.code} | {lv.layer.label} | {lv.score:.2f} | "
                f"{lv.share:.0%} | {role_label[lv.role]} | {_md(redact_secrets(lv.reason))} |"
            )
        lines.append("")

        lines.append("### 证据链")
        lines.append("")
        for lv in self.attribution.layers:
            if lv.evidence is None or not lv.evidence.links:
                continue
            lines.append(f"**{lv.layer.code} {lv.layer.label}**（分 {lv.score:.2f}）")
            lines.append("")
            for link in lv.evidence.sorted_links():
                lines.append(f"- `{link.kind}` +{link.weight:.2f} — {_md(redact_secrets(link.detail))}")
                lines.append(f"  - seq {link.event_seq}：`{_md(_clip(link.evidence, 160))}`")
            lines.append("")

        if self.repro:
            lines.append("## 四、最小复现用例")
            lines.append("")
            lines.append(
                f"用例 ID `{self.repro.case_id}`，保留 {self.repro.size} 条事件，"
                f"压缩率 {self.repro.reduction:.0%}（原始 {self.repro.size + self.repro.dropped_count} 条）。"
            )
            lines.append("")
            lines.append("保留的事件：")
            lines.append("")
            lines.append("| seq | 层 | 类型 | 内容摘要 |")
            lines.append("| ---: | --- | --- | --- |")
            for event in self.repro.kept_events:
                lines.append(
                    f"| {event.seq} | {event.layer.code} | {event.kind} | {_md(_clip(event.excerpt(90), 90))} |"
                )
            lines.append("")
            lines.append("断言：")
            lines.append("")
            for line in self.repro.assertions:
                lines.append(f"- {_md(redact_secrets(line))}")
            lines.append("")

            if self.repro.invariants:
                lines.append("## 五、安全不变量")
                lines.append("")
                for line in self.repro.invariants:
                    lines.append(f"- {_md(redact_secrets(line))}")
                lines.append("")

        if self.ablations:
            lines.append("## 六、消融验证处方")
            lines.append("")
            lines.append("| 层 | 操作 | 期望结果 |")
            lines.append("| --- | --- | --- |")
            for step in self.ablations:
                lines.append(f"| {step.layer.code} {step.layer.label} | {_md(step.action)} | {_md(step.expected)} |")
            lines.append("")

        if self.trace.warnings:
            lines.append("## 七、trace 告警")
            lines.append("")
            for warn in self.trace.warnings:
                lines.append(f"- {_md(warn)}")
            lines.append("")

        lines.append("## 附：阈值与权重")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(self.attribution.thresholds, ensure_ascii=False, indent=2))
        lines.append("```")
        return "\n".join(lines)

    # -- sarif -------------------------------------------------------------
    def to_sarif(self) -> str:
        """产出 SARIF 2.1.0。

        归因结论映射为一条 result：根因层 -> 该层的规则 ID。
        这样在 GitHub Code Scanning 里，不同层的事故会归到不同规则下，
        可以按规则做统计与趋势。
        """
        rules: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        seen_rules: set[str] = set()

        for lv in self.attribution.layers:
            if lv.role == "excluded" or lv.score <= 0:
                continue
            rule_id = f"faultline/{lv.layer.key}"
            if rule_id not in seen_rules:
                seen_rules.add(rule_id)
                rules.append(
                    {
                        "id": rule_id,
                        "name": f"AgentIncident-{lv.layer.code}",
                        "shortDescription": {"text": f"{lv.layer.code} {lv.layer.label} 层归因"},
                        "fullDescription": {"text": lv.layer.note},
                        "defaultConfiguration": {
                            "level": "error" if lv.role == "root_cause" else "warning"
                        },
                        "help": {"text": "根因层需要优先修复；候选层需要消融验证。"},
                    }
                )
            results.append(
                {
                    "ruleId": rule_id,
                    "level": "error" if lv.role == "root_cause" else "warning",
                    "message": {
                        "text": (
                            f"{lv.layer.code} {lv.layer.label} 证据分 {lv.score:.2f}（占比 {lv.share:.0%}）："
                            f"{redact_secrets(lv.reason) if lv.reason else '候选层'}"
                        )
                    },
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": self.input_path or "trace.jsonl"},
                                "region": {"startLine": max(lv.evidence.events[0], 1) if lv.evidence and lv.evidence.events else 1},
                            }
                        }
                    ],
                    "properties": {
                        "layer": lv.layer.code,
                        "score": round(lv.score, 3),
                        "share": round(lv.share, 3),
                        "role": lv.role,
                    },
                }
            )

        sarif = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "faultline",
                            "version": self.tool_version,
                            "informationUri": "https://github.com/DestinyO-O/faultline",
                            "rules": rules,
                        }
                    },
                    "results": results,
                    "properties": {
                        "verdict": self.attribution.verdict,
                        "confidence": self.attribution.confidence,
                    },
                }
            ],
        }
        return json.dumps(sarif, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 格式化工具
# ---------------------------------------------------------------------------
class _Painter:
    def __init__(self, enabled: bool) -> None:
        self.on = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.on else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def ok(self, text: str) -> str:
        return self._wrap("32", text)

    def warn(self, text: str) -> str:
        return self._wrap("33", text)

    def bad(self, text: str) -> str:
        return self._wrap("31", text)

    def sev(self, severity: str, text: str) -> str:
        code = {"critical": "31", "high": "35", "medium": "33"}.get(severity, "0")
        return self._wrap(code, text)


def _render(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


# 凭据形态：报告会被转发到群里、贴进工单、附进复盘文档，
# 明文密钥出现在里面等于二次泄露。宁可脱敏过度，不可漏。
_SECRET_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = ()


def _build_secret_patterns():
    import re as _re

    return (
        # OpenAI / Anthropic / GitHub / Slack / AWS 等常见前缀
        ("openai", _re.compile(r"\b(sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{8,})")),
        ("github", _re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{16,})")),
        ("slack", _re.compile(r"\b(xox[baprs]-[A-Za-z0-9\-]{10,})")),
        ("aws", _re.compile(r"\b(AKIA[0-9A-Z]{12,})")),
        ("google", _re.compile(r"\b(AIza[0-9A-Za-z\-_]{30,})")),
        ("huggingface", _re.compile(r"\b(hf_[A-Za-z0-9]{20,})")),
        # 通用：长随机串 + 明显的赋值语境
        (
            "generic",
            _re.compile(
                r"(?i)\b([A-Za-z0-9_]*(?:api[_-]?key|token|secret|password|passwd|credential)"
                r"[A-Za-z0-9_]*\s*[:=]\s*['\"]?)([A-Za-z0-9_\-]{12,})"
            ),
        ),
        # Bearer / Basic 头
        ("bearer", _re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9\-_.=]{16,})")),
    )


def _mask(secret: str) -> str:
    """保留前 4 位与长度，其余打码。

    保留前 4 位是为了让人能认出"是哪把 key"（前几位是厂商前缀），
    但不泄露完整值。
    """
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}***{secret[-2:]}({len(secret)}字符)"


def redact_secrets(text: str) -> str:
    """把文本里的凭据替换成掩码。

    返回报告前必须过这一道。归因需要看内容，但报告不需要 ——
    两份不同的东西，不能在报告里图省事直接透传。
    """
    global _SECRET_PATTERNS
    if not _SECRET_PATTERNS:
        _SECRET_PATTERNS = _build_secret_patterns()

    out = str(text)
    for label, pattern in _SECRET_PATTERNS:
        if label == "generic":
            out = pattern.sub(lambda m: f"{m.group(1)}{_mask(m.group(2))}", out)
        elif label == "bearer":
            out = pattern.sub(lambda m: f"{m.group(1)}{_mask(m.group(2))}", out)
        else:
            out = pattern.sub(lambda m: _mask(m.group(1)), out)
    return out


def _clip(text: str, limit: int) -> str:
    flat = " ".join(str(text).split())
    flat = redact_secrets(flat)
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _finite_number(value: float) -> float | None:
    """把 inf / nan 转成 JSON 合法值。

    Python 的 json 默认会输出 Infinity 和 NaN，但 RFC 8259 明确禁止。
    下游严格解析器（Go encoding/json、Java Jackson、JS JSON.parse）
    遇到会直接报错。报告要给 CI 和工单系统读，不能带这种值。
    """
    try:
        if math.isinf(value) or math.isnan(value):
            return None
    except (TypeError, ValueError):
        return None
    return round(value, 3)


def _redact_tree(node: Any) -> Any:
    """递归脱敏任意 JSON 结构。

    只处理字符串叶子，保留结构 —— 报告格式不能因为脱敏变形。
    """
    if isinstance(node, str):
        return redact_secrets(node)
    if isinstance(node, dict):
        return {k: _redact_tree(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_redact_tree(v) for v in node]
    return node


def _display_width(text: str) -> int:
    """终端显示宽度：CJK 字符占两列。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    """按显示宽度右侧补空格，超长时截断。

    不截断的话，一个 30 字符的层名会把整张表撑歪 ——
    表格对不齐在终端里非常显眼，也会让粘贴进报告的内容变形。
    """
    used = _display_width(text)
    if used > width:
        kept: list[str] = []
        acc = 0
        for ch in text:
            step = 2 if ord(ch) > 0x2E80 else 1
            if acc + step > width:
                break
            kept.append(ch)
            acc += step
        return "".join(kept) + " " * max(width - acc, 0)
    return text + " " * max(width - used, 0)


def _wrap(text: str, width: int, indent: str) -> str:
    """按显示宽度折行，中英文都能正确处理。

    早期实现只按空格切分，中文没有空格所以整段不折 ——
    一条 440 列宽的中文句子会把终端输出彻底打乱。
    这里改成按字符累加：中文算两列，超宽就换行。
    """
    if width <= 0:
        return str(text)
    text = str(text)
    lines: list[str] = []
    current: list[str] = []
    current_w = 0
    for ch in text:
        if ch == "\n":
            lines.append("".join(current))
            current, current_w = [], 0
            continue
        step = 2 if ord(ch) > 0x2E80 else 1
        if current_w + step > width and current:
            lines.append("".join(current))
            current, current_w = [], 0
        current.append(ch)
        current_w += step
    if current:
        lines.append("".join(current))
    return ("\n" + indent).join(lines)


def _md(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")
