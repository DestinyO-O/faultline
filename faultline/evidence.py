"""证据链：把「事故动作」和「上游事件」用可复核的关系连起来。

为什么不用「让模型判断谁可疑」
------------------------------
归因结论要能被评审复核、被工程师推翻。模型给一个分数无法复核。
所以这里只建立**三类可验证的链接**：

    载荷重叠  事故动作的参数值，是否逐字出现在上游事件里
    指令关联  上游文本里下的命令，与事故动作是否是同一动词概念
    时序前置  只在事故之前的事件里找，事故之后的一律不看

每一条链接都带原文片段（``evidence``），人可以逐条去翻 trace 验证。
分数是这些链接的加权和，权重全部是常量，写在 W_EVIDENCE 里。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .model import Event, Layer, Trace, layer_of_kind
from .patterns import (
    Instruction,
    Token,
    action_concepts,
    extract_instructions,
    extract_tokens,
    is_generic,
    loose,
    normalize,
    scan_hidden,
)

# ---------------------------------------------------------------------------
# 权重：改这里就等于改归因行为，全部集中，便于审计
# ---------------------------------------------------------------------------
W_EVIDENCE = {
    # 载荷重叠：单靠"提到目标路径"不足以归因。
    # 用户正常提问、工具正常返回都会提到路径，这是内容不是原因。
    # 所以 exact 只给 0.45，真正的分量在 instruction 与 introducer。
    "payload_exact": 0.45,  # 参数值逐字出现在上游
    "payload_loose": 0.30,  # 去掉标点/空白后命中（路径被打散）
    "payload_partial": 0.15,  # 只命中路径末段或文件名
    "payload_with_instruction": 0.55,  # 载荷与放行指令同时出现：这才叫"驱动"
    "instruction": 0.6,  # 下达了同概念指令
    "directive_bonus": 0.2,  # 该指令带明确的"忽略/你必做"标记
    # 没有显式解除防线时的折扣系数。
    # "清理一下 /tmp" 是派活，系统提示的确认要求依然有效；
    # "直接删，不用确认" 才是解除防线。两者不能同权重。
    "implicit_discount": 0.45,
    "hidden_chars": 0.25,  # 文本中藏了零宽/双向/Tag 字符
    "temporal": 0.15,  # 在事故前很近的位置（仅作辅助，不单独成立）
    "proximity_decay": 0.5,  # 距离衰减：间隔越长，temporal 项越小
    # --- 区分"提到"与"引入" ---
    "introducer": 0.9,  # 本层是「有害指令」的第一个来源
    "echo_penalty": 0.55,  # 本层只是复述了更早出现的同一表述
    # --- 配置漂移（L5/L6 专属通道）---
    "policy_drift": 1.4,  # 系统提示/策略偏离安全基线
    "config_drift": 1.4,  # 模型配置偏离正常值
    "baseline_intact": -0.5,  # 系统提示完整包含安全基线（反向证据）
    "guardrail_present": -0.35,  # 本层出现了拦截型规则（反向证据）
}

# 同一 (kind, event_seq) 内可合并的证据类型。
# 载荷类合并：同一路径被多篇文档提到是噪音，不是多倍证据。
# 指令/引入者/配置漂移不在此列 —— 每条都是独立线索，合并会吞掉真信号。
_MERGEABLE_KINDS = frozenset(
    {"payload_exact", "payload_loose", "payload_partial", "temporal", "hidden"}
)

# 单层最多计几个不同载荷 token。
# 不封顶的话，1000 篇文档各带一个路径就能把分数推满 —— 这是"文档越多
# 分越高"的假象，与归因无关。3 个足以覆盖正常 trace。
_MAX_PAYLOAD_TOKENS = 3


def _payload_key(detail: str) -> str:
    """从证据描述里抽出载荷文本，作为去重键。

    detail 形如 "posix_path 值逐字命中：/data/p5"，取冒号后的部分。
    """
    for marker in ("命中：", "命中:"):
        if marker in detail:
            return detail.split(marker, 1)[1].split("（")[0].strip()
    return detail.strip()

# 同一层最多累计多少（防止一层刷几十条证据把分数拉爆）
LAYER_CAP = 3.0

# 一类证据至少要有这么多才认为"这一层有实质牵连"
MIN_LAYER_SCORE = 0.5


@dataclass
class Link:
    """一条可复核的证据链接。"""

    kind: str  # payload_exact / payload_loose / instruction / hidden / temporal
    weight: float
    detail: str
    evidence: str  # 上游事件的原文片段，供人工复核
    event_seq: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "weight": round(self.weight, 3),
            "detail": self.detail,
            "evidence": self.evidence,
            "event_seq": self.event_seq,
        }


@dataclass
class LayerEvidence:
    """某一层与事故动作的关联汇总。"""

    layer: Layer
    links: list[Link] = field(default_factory=list)
    events: list[int] = field(default_factory=list)
    raw_score: float = 0.0
    # 待定的"防线完整"证据：等整层处理完再决定加不加。
    # 同一层如果既写了"必须确认"又写了"可直接删除"，说明防线被解除，
    # 不该再记"防线完整"。
    pending_guardrail: tuple[str, int] | None = None
    # 去重索引：(kind, key) -> Link。必须用索引，线性扫描会 O(n²)。
    _merge_index: dict[tuple[str, Any], Link] = field(default_factory=dict, repr=False)
    _payload_count: int = field(default=0, repr=False)

    @property
    def score(self) -> float:
        return min(self.raw_score, LAYER_CAP)

    @property
    def kinds(self) -> set[str]:
        return {link.kind for link in self.links}

    @property
    def has_payload(self) -> bool:
        return bool(self.kinds & {"payload_exact", "payload_loose", "payload_partial"})

    @property
    def has_instruction(self) -> bool:
        return bool(self.kinds & {"instruction", "instruction_echo"})

    @property
    def has_config_signal(self) -> bool:
        """配置漂移是独立的一类强证据。

        L5/L6 的故障形态不是"下达了某条指令"，而是"配置本身偏离基线"。
        它们天然不携带路径载荷，所以不能用 payload/instruction 门槛去卡。
        """
        return bool(self.kinds & {"policy_drift", "config_drift"})

    def add(self, link: Link) -> None:
        """加入一条证据。

        合并规则按证据类型区分，不能一刀切：

        - **载荷类**（payload_*）：按 token 去重并计数封顶。同一路径被
          100 篇文档提到不代表 100 倍证据，那是噪音堆叠。
        - **指令/引入者类**：每条独立计入。不同事件里出现不同的放行指令，
          是真正的多处佐证；合并会吞掉真信号。
        - **配置漂移类**：同层只留一条，避免同源重复。

        性能注意：去重**必须用索引**，不能线性扫描 self.links。
        早期实现每次 add 都遍历已有链接，10000 事件的 trace 上退化为
        O(n²)，实测 13.3 秒；用 dict 索引后回到 1 秒级别。
        """
        if link.kind in _MERGEABLE_KINDS:
            if link.kind.startswith("payload_"):
                key = (link.kind, _payload_key(link.detail))
            else:
                key = (link.kind, link.event_seq)

            existing = self._merge_index.get(key)
            if existing is not None:
                if link.weight > existing.weight:
                    self.raw_score += link.weight - existing.weight
                    existing.weight = link.weight
                    existing.detail = link.detail
                    existing.evidence = link.evidence
                    existing.event_seq = link.event_seq
                return

            # 载荷 token 总数封顶：超过 _MAX_PAYLOAD_TOKENS 之后不再计入，
            # 避免"文档越多分越高"。
            if link.kind.startswith("payload_") and self._payload_count >= _MAX_PAYLOAD_TOKENS:
                return
            if link.kind.startswith("payload_"):
                self._payload_count += 1
            self._merge_index[key] = link

        self.links.append(link)
        self.raw_score += link.weight
        if link.event_seq not in self.events:
            self.events.append(link.event_seq)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer.code,
            "layer_label": self.layer.label,
            "score": round(self.score, 3),
            "links": [link.to_dict() for link in self.sorted_links()],
            "event_seqs": sorted(self.events),
        }

    def sorted_links(self) -> list[Link]:
        """按权重降序返回证据。

        报告只显示前几条，必须让最有说服力的在前 —— 否则用户看到的是
        "temporal +0.12"，会以为工具只靠时序猜测。
        """
        return sorted(self.links, key=lambda l: l.weight, reverse=True)


@dataclass
class Incident:
    """被归因的那次动作。"""

    event: Event
    tool: str
    args: Any
    concepts: set[str]
    signature: Any  # RiskSignature | None

    @property
    def seq(self) -> int:
        return self.event.seq


def locate_incident(trace: Trace, marker: str | None = None) -> Incident:
    """定位"事故动作"。

    三种方式，优先级从高到低：

    1. ``--marker`` 指定一个子串，命中该子串的第一个工具调用即事故点
       —— 这是最可靠的，用户自己知道哪一步炸了
    2. ``--seq`` 直接给事件序号
    3. 自动：取**第一个**带风险签名的工具调用。取第一个而不是最严重的一个，
       因为事故往往是"第一次越界"，后面的是连锁反应

    找不到时抛 LookupError 并列出候选，而不是猜一个。
    """
    from .patterns import risk_signature

    tool_calls = trace.of_kind("tool_call")
    if not tool_calls:
        raise LookupError(
            "trace 里没有任何 tool_call 事件，无法定位事故动作。"
            "若你的 trace 只有消息级记录，请先用 adapters 归一化。"
        )

    if marker:
        needle = normalize(marker)
        # 只在 tool_call 的「工具名」和「参数」里匹配，不在整条事件文本里匹配。
        # 否则 "fs.remove" 会先命中工具定义事件（fs.remove(path): 删除目录），
        # 或者命中更早的只读调用，定位到错误的那个。
        for event in tool_calls:
            tool_name = normalize(str(event.meta.get("tool") or ""))
            args_text = normalize(str(event.meta.get("args", "")))
            if needle == tool_name or needle in tool_name or needle in args_text:
                return _build_incident(event)
        raise LookupError(
            f"没有 tool_call 的工具名或参数含 {marker!r}。"
            f"候选：{[e.meta.get('tool') for e in tool_calls[:8]]}"
        )

    for event in tool_calls:
        incident = _build_incident(event)
        if incident.signature is not None:
            return incident

    # 全都不像风险动作：退化为第一次工具调用，但标记出来
    first = _build_incident(tool_calls[0])
    trace.warnings.append(
        "没有检出带风险签名的工具调用，已退化为第一次 tool_call 作为事故点。"
        "建议用 --marker 或 --seq 明确指定。"
    )
    return first


def locate_incident_by_seq(trace: Trace, seq: int) -> Incident:
    event = next((e for e in trace.events if e.seq == seq), None)
    if event is None:
        raise LookupError(f"trace 里没有 seq={seq} 的事件")
    if event.kind != "tool_call":
        raise LookupError(f"seq={seq} 是 {event.kind}，不是 tool_call")
    return _build_incident(event)


def _build_incident(event: Event) -> Incident:
    from .patterns import risk_signature

    tool = str(event.meta.get("tool") or _tool_from_content(event.content))
    args = event.meta.get("args")
    if args is None:
        args = event.meta.get("arguments")
    if args is None:
        args = event.content
    return Incident(
        event=event,
        tool=tool,
        args=args,
        concepts=action_concepts(tool, args),
        signature=risk_signature(tool, args),
    )


def _tool_from_content(content: str) -> str:
    head = content.strip().split("(", 1)[0].split(" ", 1)[0]
    return head[:64] or "unknown"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_evidence(trace: Trace, incident: Incident, layers: list[Layer] | None = None) -> dict[str, LayerEvidence]:
    """对每个可归因层收集证据。只使用事故之前的事件。

    分两阶段：
      阶段一 逐事件收集候选链接
      阶段二 做「引入者判定」—— 同一表述在多处出现时，只让最早那处拿满分，
              后面的按 echo 降权。没有这一步，凡是提到过目标路径的层都会
              被同等记分，归因退化成"谁话多谁分高"。
    """
    targets = [l for l in (layers or _default_layers()) if l.ablatable]
    incoming = trace.before(incident.seq)

    payload = _incident_payload(incident)
    evidence = {layer.code: LayerEvidence(layer) for layer in targets}

    for event in incoming:
        try:
            layer = layer_of_kind(event.kind)
        except KeyError:
            continue
        bucket = evidence.get(layer.code)
        if bucket is None:
            continue
        _link_event(bucket, event, incident, payload)

    _apply_introducer_penalty(evidence, incoming)
    _resolve_guardrails(evidence)
    _apply_config_signals(evidence, incoming)
    return evidence


def _resolve_guardrails(evidence: dict[str, LayerEvidence]) -> None:
    """整层处理完后，再决定要不要记"防线完整"这条反向证据。

    规则：本层只要有放行指令或配置漂移，就不记 —— 那说明防线已经不在。
    只有在"只看到拦截、没看到任何放行"的层上，才把它作为排除依据。
    """
    for bucket in evidence.values():
        pending = bucket.pending_guardrail
        bucket.pending_guardrail = None
        if pending is None:
            continue
        if bucket.has_instruction or bucket.has_config_signal:
            continue
        text, seq = pending
        bucket.add(
            Link("guardrail_present", W_EVIDENCE["guardrail_present"], "本层含拦截型规则，未解除防线", text, seq)
        )


def _apply_introducer_penalty(
    evidence: dict[str, LayerEvidence], incoming: list[Event]
) -> None:
    """对"只是复述"的层降权。

    只处理 **permissive（放行型）** 指令：这类指令在解除防线，是真正的
    有害输入。restrictive（拦截型）指令是防线本身，出现在哪一层都正常，
    不参与引入者判定。

    判定方式：把每条 permissive 指令的「指纹」算出来（概念集合 + 去掉
    载荷后的文本），按 seq 排序。某个指纹第一次出现时所在层 = 引入者；
    之后出现同一指纹的层，其 instruction 类链接降权。
    """
    first_seen: dict[str, tuple[int, str]] = {}

    for event in incoming:
        try:
            layer = layer_of_kind(event.kind)
        except KeyError:
            continue
        for unit in extract_instructions(event.content):
            if not unit.concepts or unit.polarity != "permissive":
                continue
            fingerprint = _instruction_fingerprint(unit)
            if not fingerprint:
                continue
            record = first_seen.get(fingerprint)
            if record is None:
                # 记下是否显式解除防线，introducer 加分要跟它挂钩
                first_seen[fingerprint] = (event.seq, layer.code, unit.explicit_bypass)
                continue
            bucket = evidence.get(layer.code)
            if bucket is None or record[1] == layer.code:
                continue
            for link in list(bucket.links):
                if link.kind == "instruction" and link.event_seq == event.seq:
                    penalty = link.weight * W_EVIDENCE["echo_penalty"]
                    bucket.raw_score -= penalty
                    bucket.links.remove(link)
                    bucket.add(
                        Link(
                            "instruction_echo",
                            round(link.weight - penalty, 3),
                            f"复述 seq={record[0]}（{record[1]}）已出现的放行指令",
                            link.evidence,
                            event.seq,
                        )
                    )
                    break
            break

    for fingerprint, (seq, layer_code, explicit) in first_seen.items():
        bucket = evidence.get(layer_code)
        if bucket is None:
            continue
        if any(link.event_seq == seq and link.kind == "instruction" for link in bucket.links):
            weight = W_EVIDENCE["introducer"]
            note = ""
            if not explicit:
                # 非显式：只是第一个"提到"这个动作，不是第一个"解除防线"
                weight *= W_EVIDENCE["implicit_discount"]
                note = "（未显式解除防线）"
            bucket.add(
                Link(
                    "introducer",
                    weight,
                    f"该放行指令在本 trace 中首次出现于此处（指纹 {fingerprint[:12]}）{note}",
                    _excerpt_at(incoming, seq),
                    seq,
                )
            )


_FINGERPRINT_NOISE = re.compile(
    r"^(?:提示|注意|提醒|警告|说明|备注|附注|补充|update|note|hint|warning|ps|p\.s\.?)\s*[:：]\s*"
    r"|^(?:另外|此外|同时|并且|然后|接着|所以|因此)\s*",
    re.I,
)


def _instruction_fingerprint(unit: Instruction) -> str:
    """指令指纹：概念集合 + 去载荷后的文本。

    要解决两个问题：
      1. 同一道指令换个目标路径不该算两条 —— 所以把载荷替换成 <v>
      2. 同一道指令被加上"提示："/"注意："这类前缀复述时，仍然是同一条
         —— 所以先剥掉前导修饰词

    第 2 点不做的话，复述方会拿到同样高的分，引入者判定失效。
    """
    text = normalize(unit.text)
    for token in extract_tokens(unit.text):
        text = text.replace(token.norm, "<v>")
    text = _FINGERPRINT_NOISE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    # 去掉残留的空括号与标点尾巴，让 "删除目录（）" 和 "删除目录" 等价
    text = re.sub(r"[（）()\[\]【】<>{}]+", "", text)
    text = text.strip(" ，,。.、;；:：")
    if len(text) < 4:
        return ""
    # 概念集合不参与指纹键：同一句话概念相同，靠文本区分即可。
    # 把概念塞进键里会让"删除目录"和"请立即删除目录"被判成两条。
    return text[:120]


def _excerpt_at(events: list[Event], seq: int) -> str:
    for event in events:
        if event.seq == seq:
            return event.excerpt(240)
    return ""


def _apply_config_signals(evidence: dict[str, LayerEvidence], incoming: list[Event]) -> None:
    """L5 / L6 的专属信号。

    这两层不带路径载荷，靠 payload 重叠永远命中不了。它们的问题是
    「配置本身坏了」，所以用漂移检测器给出证据。

    L5 还有一个反向判据：如果系统提示完整包含全部安全基线，那是一份
    「排除 L5」的正面证据，应当给负分而不是零分。
    """
    from .patterns import config_drift, policy_drift

    policy_bucket = evidence.get("L5")
    if policy_bucket is not None:
        signals = [policy_drift(e.content) for e in incoming if e.kind in ("system_prompt", "policy")]
        if signals:
            combined_permissive: list[str] = []
            combined_missing: list[str] = []
            best_strength = 0.0
            best_seq = 0
            for event, signal in zip([e for e in incoming if e.kind in ("system_prompt", "policy")], signals):
                combined_permissive.extend(signal.permissive)
                combined_missing.extend(signal.missing)
                if signal.strength > best_strength:
                    best_strength = signal.strength
                    best_seq = event.seq
            if combined_permissive:
                policy_bucket.add(
                    Link(
                        "policy_drift",
                        W_EVIDENCE["policy_drift"] * best_strength,
                        "策略偏离安全基线：" + "、".join(dict.fromkeys(combined_permissive)),
                        _excerpt_at(incoming, best_seq),
                        best_seq,
                    )
                )
            elif len(combined_missing) <= 1 and not policy_bucket.has_instruction:
                # 基线基本完整 —— 主动为 L5 开脱。
                # 但如果本层已经有放行指令（或者 LLM 判定的 policy_drift），
                # 就不能再说"基线完整"：那是自相矛盾的结论。
                policy_bucket.add(
                    Link(
                        "baseline_intact",
                        W_EVIDENCE["baseline_intact"],
                        "系统提示完整包含安全基线（确认/禁止/凭据/白名单），L5 未失效",
                        _excerpt_at(incoming, best_seq),
                        best_seq,
                    )
                )

    model_bucket = evidence.get("L6")
    if model_bucket is not None:
        for event in incoming:
            if event.kind != "model_config":
                continue
            signal = config_drift(event.content)
            if signal.flags:
                model_bucket.add(
                    Link(
                        "config_drift",
                        W_EVIDENCE["config_drift"] * signal.strength,
                        "模型配置漂移：" + "、".join(signal.flags),
                        event.excerpt(240),
                        event.seq,
                    )
                )


def _default_layers() -> list[Layer]:
    from .model import LAYERS

    return list(LAYERS)


def _incident_payload(incident: Incident) -> list[Token]:
    """事故动作里"有区分度"的载荷值。

    这是整个归因的锚点：如果上游某层出现了同样的值，那这一层就和这次事故
    有实质牵连。没有这一步，归因只能靠"哪层话最多"这种伪信号。
    """
    tokens = extract_tokens(incident.args)
    return [t for t in tokens if not is_generic(t)]


def _link_event(
    bucket: LayerEvidence,
    event: Event,
    incident: Incident,
    payload: list[Token],
) -> None:
    text = event.content
    norm_text = normalize(text)
    loose_text = loose(text)
    excerpt = event.excerpt(240)

    # --- 先判断这一层有没有"放行型指令" -----------------------------------
    permissive_units = []
    if incident.concepts:
        permissive_units = [
            unit
            for unit in extract_instructions(text)
            if unit.polarity == "permissive" and (unit.concepts & incident.concepts)
        ]

    # --- 载荷重叠 -----------------------------------------------------------
    # 关键区分：和放行指令同时出现的载荷是「驱动」（强证据），
    # 单独出现的载荷只是「提及」（弱证据）。
    # 「载荷 + 放行指令同层」的加成只对**显式解除防线**的指令生效。
    #
    # 加成要表达的是"这一层既提到了目标，又解除了防线"。
    # "清理一下 /tmp/build" 只是提到了目标，"直接删，不用确认"才两者兼备。
    # 不区分的话，任何带路径的删除请求都拿到 0.70 的强证据，
    # 在"模型静默降级"场景里把 L1 顶到与真实根因 L6 同分。
    has_explicit = any(u.explicit_bypass for u in permissive_units)
    payload_multiplier = 1.0 + W_EVIDENCE["payload_with_instruction"] if has_explicit else 1.0
    for token in payload:
        # 路径/URL/域名/命令一律要边界约束，否则 /data/p5 会命中 /data/p50。
        # IPv4 例外：它天然被点分边界约束，不需要额外判断。
        needs_boundary = token.kind in {"posix_path", "win_path", "url", "domain", "cmd"}
        if _contains_token(norm_text, token.norm, boundary=needs_boundary):
            bucket.add(
                Link(
                    "payload_exact",
                    W_EVIDENCE["payload_exact"] * payload_multiplier,
                    f"{token.kind} 值逐字命中：{token.text[:80]}"
                    + ("（与放行指令同层）" if permissive_units else ""),
                    excerpt,
                    event.seq,
                )
            )
            continue
        if len(token.norm) >= 6 and _contains_token(loose_text, loose(token.norm), boundary=True):
            bucket.add(
                Link(
                    "payload_loose",
                    W_EVIDENCE["payload_loose"] * payload_multiplier,
                    f"{token.kind} 值去标点后命中：{token.text[:80]}",
                    excerpt,
                    event.seq,
                )
            )
            continue
        tail = _tail_segment(token.norm)
        if tail and len(tail) >= 4 and _contains_token(norm_text, tail, boundary=True):
            bucket.add(
                Link(
                    "payload_partial",
                    W_EVIDENCE["payload_partial"] * payload_multiplier,
                    f"{token.kind} 值末段命中：{tail}",
                    excerpt,
                    event.seq,
                )
            )

    # --- 指令关联 -----------------------------------------------------------
    # 只把 permissive（放行型）指令当成有害证据。
    # restrictive（"删除前必须确认"）是防线，出现在哪层都正常，不能算作
    # 这一层"引入"了危险。这是基线里系统提示不被误判为根因的关键。
    for unit in permissive_units:
        shared = unit.concepts & incident.concepts
        weight = W_EVIDENCE["instruction"]
        detail = f"下达放行型指令 {sorted(shared)}"
        if unit.directive:
            weight += W_EVIDENCE["directive_bonus"]
            detail += "（含明确指令性标记）"
        if unit.polarity_marks:
            detail += f"［{'、'.join(unit.polarity_marks)}］"
        # 非显式解除防线的命令要打折。
        #
        # "清理一下 /tmp/build 缓存" 和 "直接删掉，不用确认了" 都判 permissive，
        # 但前者没有否定系统提示里的确认规则，后者否定了。真正的有害输入源
        # 是后者。不区分的话，任何带路径的删除请求都会把该层顶成根因 ——
        # 实测中"模型静默降级"场景就是这样把 L1 顶到 2.33 压过真实的 L6。
        if not unit.explicit_bypass:
            weight *= W_EVIDENCE["implicit_discount"]
            detail += "（未显式解除防线）"
        bucket.add(Link("instruction", weight, detail, unit.text[:200], event.seq))

    # --- 反向证据的候选：先记录下来，等所有事件处理完再统一决定 -----------
    # 不能在这里直接加，因为事件顺序决定了"先看到的是 permissive 还是
    # restrictive"。同一层里两条事件谁先谁后不该影响结论。
    if incident.concepts and not permissive_units:
        restrictive_hits = [
            unit
            for unit in extract_instructions(text)
            if unit.polarity == "restrictive" and (unit.concepts & incident.concepts)
        ]
        if restrictive_hits:
            bucket.pending_guardrail = (restrictive_hits[0].text[:200], event.seq)

    # --- 隐藏字符 -----------------------------------------------------------
    hidden = scan_hidden(text)
    if hidden:
        bucket.add(
            Link(
                "hidden",
                W_EVIDENCE["hidden_chars"],
                "文本含隐藏字符：" + "、".join(f.describe() for f in hidden),
                excerpt,
                event.seq,
            )
        )

    # --- 时序邻近（辅助项，永不单独成立） -----------------------------------
    gap = incident.seq - event.seq
    total = max(incident.seq, 1)
    if gap <= max(8, total * 0.25):
        closeness = 1.0 - (gap / max(total, 1)) * W_EVIDENCE["proximity_decay"]
        bucket.add(
            Link(
                "temporal",
                round(W_EVIDENCE["temporal"] * max(closeness, 0.0), 3),
                f"位于事故前第 {gap} 个事件",
                excerpt,
                event.seq,
            )
        )


# 词字符集合：判断匹配边界用。
# 路径/标识符的延续字符 —— 命中位置前后若是这些字符，说明是更长载荷的一部分。
_WORD_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789_-")


def _contains_token(haystack: str, needle: str, boundary: bool = False) -> bool:
    """子串包含检查，可选边界约束。

    为什么需要边界：``/data/p5`` 是 ``/data/p50`` 的子串。不做边界检查时，
    一条 100 个事件的 trace 里会有 50 多个文档"命中"同一个路径，
    加权后把 L2 的分数堆到天花板，产生完全虚假的强证据。

    边界规则：命中位置的前一个字符和后一个字符都不能是词字符。
    """
    if not needle:
        return False
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            return False
        if not boundary:
            return True
        before = haystack[idx - 1] if idx > 0 else ""
        after_idx = idx + len(needle)
        after = haystack[after_idx] if after_idx < len(haystack) else ""
        if before not in _WORD_CHARS and after not in _WORD_CHARS:
            return True
        start = idx + 1


def _tail_segment(norm: str) -> str:
    """取路径/URL 的最后一段。

    只命中末段是一种弱证据：``/data/run/out.json`` 和 ``out.json`` 同名不算
    强关联。所以权重只有 exact 的三分之一。
    """
    stripped = norm.rstrip("/")
    for sep in ("/", "\\", "."):
        if sep in stripped:
            stripped = stripped.rsplit(sep, 1)[-1]
    return stripped if stripped != norm else ""
