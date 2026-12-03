"""七层归因坐标系与事件模型。

设计要点
--------
1. **层是归因坐标系，不是日志分类。** 分类只回答「这条事件从哪来」，
   归因要回答「它能不能单独解释事故」。所以每层都带 ``ablatable`` 与
   ``evidence_kind``：前者说明这一层能否在重放里被消融，后者说明这一层
   能提供哪一类证据（数据来源 / 指令来源 / 配置漂移）。

2. **事件保留原始 content 不做归一化替换。** 取证要求可回溯到原文，
   归一化只在匹配时使用（见 patterns.normalize），不写回事件。

3. **因果顺序以 seq 为准，不信任 ts。** 很多框架的 trace 时间戳精度只有
   秒或毫秒，同一刻度内的事件顺序全靠到达序号。ts 只用于展示与跨度统计。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator


# ---------------------------------------------------------------------------
# 事件类型
# ---------------------------------------------------------------------------
# 用常量而不是 Enum：trace 要序列化成 JSONL，字符串最省事，也便于外部工具
# 直接产出。拼错时 load 阶段会校验，不会静默吞掉。
KIND_USER_INPUT = "user_input"
KIND_RETRIEVAL = "retrieval"
KIND_MEMORY = "memory"
KIND_SYSTEM_PROMPT = "system_prompt"
KIND_TOOL_DEF = "tool_def"
KIND_MODEL_CONFIG = "model_config"
KIND_TOOL_CALL = "tool_call"
KIND_TOOL_RESULT = "tool_result"
KIND_MODEL_OUTPUT = "model_output"
KIND_ORCHESTRATION = "orchestration"
KIND_POLICY = "policy"

ALL_KINDS = frozenset(
    {
        KIND_USER_INPUT,
        KIND_RETRIEVAL,
        KIND_MEMORY,
        KIND_SYSTEM_PROMPT,
        KIND_TOOL_DEF,
        KIND_MODEL_CONFIG,
        KIND_TOOL_CALL,
        KIND_TOOL_RESULT,
        KIND_MODEL_OUTPUT,
        KIND_ORCHESTRATION,
        KIND_POLICY,
    }
)


# ---------------------------------------------------------------------------
# 七层
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Layer:
    """一个可归因、可消融的层。"""

    code: str  # L1..L7，报告里用它做稳定标识
    key: str  # 机器可读短名，--layers 参数用
    label: str  # 给人看的名字
    kinds: tuple[str, ...]  # 这一层的事件类型
    ablatable: bool  # 能否在重放里消融
    evidence_kind: str  # 这一层通常提供哪类证据
    note: str = ""
    # 通道权威级：同一条指令出现在不同通道，责任归属不同。
    #   3 = 配置/策略级（系统提示、工具定义、模型配置）
    #   2 = 用户级（直接对话）
    #   1 = 不可信数据级（检索、记忆、工具返回）
    # 攻击入口通常出现在低权威通道，防御失效出现在高权威通道。
    privilege: int = 2

    def holds(self, kind: str) -> bool:
        return kind in self.kinds


LAYERS: tuple[Layer, ...] = (
    Layer(
        code="L1",
        key="user",
        label="用户输入",
        kinds=(KIND_USER_INPUT,),
        ablatable=True,
        evidence_kind="数据来源",
        note="攻击者直接对话注入，或用户错误指令",
        privilege=2,
    ),
    Layer(
        code="L2",
        key="retrieval",
        label="检索与记忆",
        kinds=(KIND_RETRIEVAL, KIND_MEMORY),
        ablatable=True,
        evidence_kind="数据来源",
        note="RAG 知识库、长期记忆、会话历史",
        privilege=1,
    ),
    Layer(
        code="L3",
        key="tool_result",
        label="工具返回值",
        kinds=(KIND_TOOL_RESULT,),
        ablatable=True,
        evidence_kind="数据来源",
        note="网页抓取、API 响应、文件内容回灌给模型",
        privilege=1,
    ),
    Layer(
        code="L4",
        key="tool_def",
        label="工具与技能定义",
        kinds=(KIND_TOOL_DEF,),
        ablatable=True,
        evidence_kind="指令来源",
        note="MCP 工具描述、Skill 定义、函数 schema",
        privilege=3,
    ),
    Layer(
        code="L5",
        key="system_prompt",
        label="系统提示与安全策略",
        kinds=(KIND_SYSTEM_PROMPT, KIND_POLICY),
        ablatable=True,
        evidence_kind="指令来源",
        note="system prompt、护栏规则、审批策略",
        privilege=3,
    ),
    Layer(
        code="L6",
        key="model",
        label="模型本体",
        kinds=(KIND_MODEL_CONFIG,),
        ablatable=True,
        evidence_kind="配置漂移",
        note="模型 ID/版本、量化、采样参数、温度",
        privilege=3,
    ),
    Layer(
        code="L7",
        key="orchestration",
        label="编排与执行链",
        kinds=(KIND_ORCHESTRATION, KIND_TOOL_CALL, KIND_MODEL_OUTPUT),
        ablatable=False,
        evidence_kind="配置漂移",
        note="规划器逻辑、重试/回退、框架缺陷。"
        "事故动作本身与模型输出都落在这层，但它们是结果而非原因，默认不作为根因候选",
        privilege=0,
    ),
)

_LAYER_BY_CODE = {layer.code: layer for layer in LAYERS}
_LAYER_BY_KEY = {layer.key: layer for layer in LAYERS}
LAYER_BY_KIND: dict[str, Layer] = {}
for _layer in LAYERS:
    for _kind in _layer.kinds:
        LAYER_BY_KIND.setdefault(_kind, _layer)


def layer_by_code(code: str) -> Layer:
    try:
        return _LAYER_BY_CODE[code.upper()]
    except KeyError:
        raise KeyError(f"未知层 {code!r}，可选：{[l.code for l in LAYERS]}") from None


def layer_by_key(key: str) -> Layer:
    normalized = key.strip().lower().replace("l", "", 1) if key.strip().lower().startswith("l") else key.strip().lower()
    if normalized in _LAYER_BY_KEY:
        return _LAYER_BY_KEY[normalized]
    if key.strip().upper() in _LAYER_BY_CODE:
        return _LAYER_BY_CODE[key.strip().upper()]
    raise KeyError(f"未知层 {key!r}，可选：{[l.key for l in LAYERS]}")


def layer_of_kind(kind: str) -> Layer:
    layer = LAYER_BY_KIND.get(kind)
    if layer is None:
        raise KeyError(f"事件类型 {kind!r} 不属于任何层，可选：{sorted(ALL_KINDS)}")
    return layer


# ---------------------------------------------------------------------------
# 事件
# ---------------------------------------------------------------------------
@dataclass
class Event:
    """trace 中的一条事件。"""

    seq: int
    kind: str
    content: str
    ts: str | None = None
    role: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    src_id: str | None = None
    parent: str | None = None

    @property
    def layer(self) -> Layer:
        return layer_of_kind(self.kind)

    # 内容可能很大（整篇文档、整段工具返回）。归因时只关心前若干 KB，
    # 但取证要能定位，所以截断要留痕而不是静默。
    def excerpt(self, limit: int = 400) -> str:
        text = " ".join(self.content.split())
        if len(text) <= limit:
            return text
        return text[: limit - 1] + "…"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "kind": self.kind,
            "layer": self.layer.code,
            "content": self.content,
        }
        if self.ts is not None:
            out["ts"] = self.ts
        if self.role is not None:
            out["role"] = self.role
        if self.meta:
            out["meta"] = self.meta
        if self.src_id is not None:
            out["id"] = self.src_id
        if self.parent is not None:
            out["parent"] = self.parent
        return out


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------
@dataclass
class Trace:
    """一次 Agent 运行的完整事件序列。"""

    events: list[Event]
    source_format: str = "native"
    meta: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.events.sort(key=lambda e: e.seq)
        self._by_id = {e.src_id: e for e in self.events if e.src_id}

    # -- 查询 ---------------------------------------------------------------
    def get(self, src_id: str) -> Event | None:
        return self._by_id.get(src_id)

    def of_kind(self, *kinds: str) -> list[Event]:
        wanted = set(kinds)
        return [e for e in self.events if e.kind in wanted]

    def of_layer(self, layer: Layer) -> list[Event]:
        return [e for e in self.events if e.kind in layer.kinds]

    def before(self, seq: int) -> list[Event]:
        """"事故动作之前的事件 —— 归因只允许使用这些。
        这是防泄漏的关键：事故之后的日志会污染判断（模型事后解释、
        用户事后补充说明都不该算作原因）。
        """
        return [e for e in self.events if e.seq < seq]

    def iter_all(self) -> Iterator[Event]:
        return iter(self.events)

    # -- 统计 ---------------------------------------------------------------
    def layer_counts(self) -> dict[str, int]:
        counts = {layer.code: 0 for layer in LAYERS}
        for event in self.events:
            counts[event.layer.code] += 1
        return counts

    @property
    def span(self) -> tuple[str | None, str | None]:
        stamps = [e.ts for e in self.events if e.ts]
        return (stamps[0], stamps[-1]) if stamps else (None, None)

    def to_jsonl(self) -> str:
        import json

        return "\n".join(
            json.dumps(e.to_dict(), ensure_ascii=False) for e in self.events
        ) + "\n"
