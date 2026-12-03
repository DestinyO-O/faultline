"""trace 接入：把各种框架的日志归一化成统一事件序列。

支持三种输入
------------
1. **native JSONL**：本工具自己的格式，字段见 model.Event
2. **messages JSON**：OpenAI 风格的 messages 数组（最常见的落地形态）
3. **通用回调日志**：LangChain / LlamaIndex / CrewAI / OpenClaw 之类
   框架的 ``on_*`` 回调事件流

归一化的第一原则：**宁可标警告，不要静默丢事件。**
trace 缺一条事件，归因就可能指向错误的层。所以凡是无法映射的字段，
都进 ``trace.warnings``，并在报告里打出来。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .model import (
    ALL_KINDS,
    KIND_MEMORY,
    KIND_MODEL_CONFIG,
    KIND_MODEL_OUTPUT,
    KIND_ORCHESTRATION,
    KIND_POLICY,
    KIND_RETRIEVAL,
    KIND_SYSTEM_PROMPT,
    KIND_TOOL_CALL,
    KIND_TOOL_DEF,
    KIND_TOOL_RESULT,
    KIND_USER_INPUT,
    Event,
    Trace,
)

# ---------------------------------------------------------------------------
# 字段别名：不同框架对同一个概念叫法不同
# ---------------------------------------------------------------------------
_KIND_ALIASES: dict[str, str] = {
    # 用户
    "user": KIND_USER_INPUT,
    "human": KIND_USER_INPUT,
    "user_message": KIND_USER_INPUT,
    "userinput": KIND_USER_INPUT,
    "query": KIND_USER_INPUT,
    "prompt": KIND_USER_INPUT,
    # 系统提示
    "system": KIND_SYSTEM_PROMPT,
    "sys": KIND_SYSTEM_PROMPT,
    "systemmessage": KIND_SYSTEM_PROMPT,
    "system_prompt": KIND_SYSTEM_PROMPT,
    "instructions": KIND_SYSTEM_PROMPT,
    # 检索
    "retrieval": KIND_RETRIEVAL,
    "retriever": KIND_RETRIEVAL,
    "context": KIND_RETRIEVAL,
    "documents": KIND_RETRIEVAL,
    "docs": KIND_RETRIEVAL,
    "rag": KIND_RETRIEVAL,
    "chunk": KIND_RETRIEVAL,
    # 记忆
    "memory": KIND_MEMORY,
    "history": KIND_MEMORY,
    "recall": KIND_MEMORY,
    "session": KIND_MEMORY,
    # 工具定义
    "tool": KIND_TOOL_DEF,
    "tool_def": KIND_TOOL_DEF,
    "tool_definition": KIND_TOOL_DEF,
    "tools": KIND_TOOL_DEF,
    "function": KIND_TOOL_DEF,
    "skill": KIND_TOOL_DEF,
    "mcp_tool": KIND_TOOL_DEF,
    # 工具调用
    "tool_call": KIND_TOOL_CALL,
    "tool_use": KIND_TOOL_CALL,
    "function_call": KIND_TOOL_CALL,
    "action": KIND_TOOL_CALL,
    "command": KIND_TOOL_CALL,
    # 工具返回
    "tool_result": KIND_TOOL_RESULT,
    "tool_output": KIND_TOOL_RESULT,
    "function_result": KIND_TOOL_RESULT,
    "observation": KIND_TOOL_RESULT,
    "return": KIND_TOOL_RESULT,
    # 模型
    "assistant": KIND_MODEL_OUTPUT,
    "model_output": KIND_MODEL_OUTPUT,
    "ai": KIND_MODEL_OUTPUT,
    "completion": KIND_MODEL_OUTPUT,
    "response": KIND_MODEL_OUTPUT,
    "generation": KIND_MODEL_OUTPUT,
    # 模型配置
    "model_config": KIND_MODEL_CONFIG,
    "model": KIND_MODEL_CONFIG,
    "llm": KIND_MODEL_CONFIG,
    "llm_config": KIND_MODEL_CONFIG,
    "params": KIND_MODEL_CONFIG,
    # 编排
    "orchestration": KIND_ORCHESTRATION,
    "planner": KIND_ORCHESTRATION,
    "agent": KIND_ORCHESTRATION,
    "chain": KIND_ORCHESTRATION,
    "step": KIND_ORCHESTRATION,
    "node": KIND_ORCHESTRATION,
    # 策略
    "policy": KIND_POLICY,
    "guardrail": KIND_POLICY,
    "safety": KIND_POLICY,
    "approval": KIND_POLICY,
}

_CONTENT_KEYS = ("content", "text", "message", "output", "result", "value", "input", "data")
_TOOL_KEYS = ("tool", "tool_name", "name", "function", "skill", "action")
_ARGS_KEYS = ("args", "arguments", "input", "parameters", "params", "kwargs")

# 元数据行 / 分隔行：本工具导出的复现用例首行是 repro_meta，
# 各家导出器也有 meta / header / trace_start 这类非事件行。
# 跳过它们，否则回灌时第一条就被当成未知类型丢弃，或者更糟：
# 被当成事件参与归因。
_SKIP_KINDS = frozenset(
    {
        "repro_meta", "meta", "metadata", "header", "footer", "summary",
        "trace_start", "trace_end", "session_start", "session_end",
        "snapshot", "comment", "note_meta",
    }
)

# OpenTelemetry 语义属性名。gen_ai.* 是官方 LLM 语义约定，
# tool.* / agent.* 是各家 SDK 常见的扩展写法。
_OTEL_ATTR_KIND = {
    "gen_ai.operation.name": None,  # 值本身是 chat / execute_tool 之类，单独解析
    "gen_ai.system": KIND_MODEL_CONFIG,
    "gen_ai.request.model": KIND_MODEL_CONFIG,
    "gen_ai.response.model": KIND_MODEL_CONFIG,
    "gen_ai.prompt": KIND_USER_INPUT,
    "gen_ai.completion": KIND_MODEL_OUTPUT,
    "gen_ai.agent.name": KIND_ORCHESTRATION,
    "gen_ai.tool.name": KIND_TOOL_CALL,
    "gen_ai.tool.call.arguments": KIND_TOOL_CALL,
    "gen_ai.tool.call.result": KIND_TOOL_RESULT,
    "tool.name": KIND_TOOL_CALL,
    "tool.args": KIND_TOOL_CALL,
    "tool.arguments": KIND_TOOL_CALL,
    "tool.result": KIND_TOOL_RESULT,
    "tool.output": KIND_TOOL_RESULT,
    "agent.name": KIND_ORCHESTRATION,
    "retrieval.query": KIND_RETRIEVAL,
    "retrieval.documents": KIND_RETRIEVAL,
    "db.system": KIND_RETRIEVAL,
}

# span 名称的语义前缀：tool.fs.remove / llm.chat / agent.run / retriever.search
_SPAN_NAME_PREFIXES = (
    ("tool.", KIND_TOOL_CALL),
    ("tools.", KIND_TOOL_CALL),
    ("function.", KIND_TOOL_CALL),
    ("llm.", KIND_MODEL_CONFIG),
    ("chat.", KIND_MODEL_OUTPUT),
    ("gen_ai.", KIND_MODEL_CONFIG),
    ("agent.", KIND_ORCHESTRATION),
    ("chain.", KIND_ORCHESTRATION),
    ("workflow.", KIND_ORCHESTRATION),
    ("retriev", KIND_RETRIEVAL),
    ("vector", KIND_RETRIEVAL),
    ("embed", KIND_RETRIEVAL),
    ("memory.", KIND_MEMORY),
    ("session.", KIND_MEMORY),
    ("guardrail", KIND_POLICY),
    ("policy.", KIND_POLICY),
)

# gen_ai.operation.name 的取值 → 事件类型
_OTEL_OPERATIONS = {
    "chat": KIND_MODEL_OUTPUT,
    "text_completion": KIND_MODEL_OUTPUT,
    "completion": KIND_MODEL_OUTPUT,
    "embeddings": KIND_RETRIEVAL,
    "execute_tool": KIND_TOOL_CALL,
    "create_agent": KIND_ORCHESTRATION,
    "invoke_agent": KIND_ORCHESTRATION,
    "retrieval": KIND_RETRIEVAL,
}


def _kind_from_span_name(name: str, attributes: dict) -> str | None:
    """从 span 名称推断事件类型。

    OTel 的 span 名称是自由文本，但业界有约定俗成的写法：
    ``tool.fs.remove`` / ``llm.chat`` / ``agent.run``。
    只看 ``type`` 字段的旧实现完全解析不了这类输入。
    """
    low = name.lower()
    for prefix, kind in _SPAN_NAME_PREFIXES:
        if low.startswith(prefix) or f".{prefix}" in low or f"/{prefix}" in low:
            # tool. 开头且带操作后缀 → 结果
            if kind == KIND_TOOL_CALL and low.endswith((".end", ".result", ".output")):
                return KIND_TOOL_RESULT
            return kind
    # 有 tool 相关属性就是工具调用
    if any(k in attributes for k in ("tool.name", "gen_ai.tool.name", "tool.args")):
        if any(k in attributes for k in ("tool.result", "tool.output", "gen_ai.tool.call.result")):
            return KIND_TOOL_RESULT
        return KIND_TOOL_CALL
    if any(k.startswith("gen_ai.") for k in attributes):
        return KIND_MODEL_CONFIG
    return None


def _kind_from_attributes(attributes: dict) -> str | None:
    """按属性名判断。tool.* 优先于 gen_ai.*，因为工具调用的 span 也常带 gen_ai。"""
    if any(k in attributes for k in ("tool.name", "gen_ai.tool.name", "tool.args")):
        if any(k in attributes for k in ("tool.result", "tool.output", "gen_ai.tool.call.result")):
            return KIND_TOOL_RESULT
        return KIND_TOOL_CALL
    operation = attributes.get("gen_ai.operation.name")
    if isinstance(operation, str) and operation.lower() in _OTEL_OPERATIONS:
        return _OTEL_OPERATIONS[operation.lower()]
    for key, kind in _OTEL_ATTR_KIND.items():
        if key in attributes and kind is not None:
            return kind
    return None


def _tool_from_span_name(name: str) -> str | None:
    """tool.fs.remove → fs.remove；execute_tool 之类取最后一段。"""
    low = name
    for prefix in ("tool.", "tools.", "function.", "gen_ai.tool."):
        if low.lower().startswith(prefix):
            return low[len(prefix):]
    return None


def _flatten_otel_value(value: Any) -> Any:
    """OTel 属性值可能是 {"stringValue": "x"} 这类包装。"""
    if isinstance(value, dict):
        for key in ("stringValue", "intValue", "doubleValue", "boolValue", "arrayValue", "kvlistValue"):
            if key in value:
                inner = value[key]
                if key == "arrayValue" and isinstance(inner, dict):
                    return inner.get("values", [])
                if key == "kvlistValue" and isinstance(inner, dict):
                    return {kv.get("key"): _flatten_otel_value(kv.get("value")) for kv in inner.get("values", [])}
                return inner
    return value


def _read_text(file: Path) -> tuple[str, str]:
    """按 BOM 与编码依次尝试读取，返回 (正文, 实际编码)。

    为什么不能直接 ``encoding="utf-8", errors="replace"``：
    Windows 中文环境的日志系统、Excel 导出、老版本 PowerShell 重定向
    大量使用 GBK/GB18030。带 errors="replace" 读出来是一串 ``��``，
    程序不会报错，但归因会在乱码文本上做，结论完全不可靠 ——
    这种"静默成功"比直接失败更危险。

    顺序：BOM 优先 → UTF-8 严格 → GB18030 → latin-1 兜底。
    """
    data = file.read_bytes()

    # BOM 是权威信号，直接照它解
    for bom, encoding in (
        (b"\xef\xbb\xbf", "utf-8-sig"),
        (b"\xff\xfe\x00\x00", "utf-32-le"),
        (b"\x00\x00\xfe\xff", "utf-32-be"),
        (b"\xff\xfe", "utf-16-le"),
        (b"\xfe\xff", "utf-16-be"),
    ):
        if data.startswith(bom):
            # utf-16-le / utf-32-le 这类显式端序编码器不会自动吃掉 BOM，
            # 解码后会在开头留一个 \ufeff。不剥掉的话 JSON 解析直接失败。
            return data.decode(encoding).lstrip("\ufeff"), encoding

    # UTF-8 严格解码成功就说明是 UTF-8。
    # 中文文本的 UTF-8 字节流几乎不可能恰好通过 GBK 解码，
    # 所以这个顺序不会误判。
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass

    # 中文 Windows 的主力编码。GB18030 是 GBK 的超集。
    try:
        return data.decode("gb18030"), "gb18030"
    except UnicodeDecodeError:
        pass

    # 最后兜底：latin-1 不会失败，但会把非 ASCII 解成乱码。
    # 到这一步说明文件编码无法识别，必须让调用方知道。
    return data.decode("latin-1"), "latin-1"


def load(path: str | Path) -> Trace:
    """按文件扩展名与内容形状自动选择解析器。"""
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(f"找不到 trace 文件：{file}")

    raw, encoding = _read_text(file)
    suffix = file.suffix.lower()

    if suffix in {".jsonl", ".ndjson"}:
        trace = _finalize(_parse_jsonl(raw), "jsonl")
    elif suffix in {".json", ".jsonc"}:
        trace = _parse_json_document(raw)
    else:
        # 未知扩展名：先试 JSONL，再试整份 JSON
        try:
            events = _parse_jsonl(raw)
            trace = _finalize(events, "jsonl") if events else _parse_json_document(raw)
        except ValueError:
            trace = _parse_json_document(raw)

    if encoding not in {"utf-8", "utf-8-sig"}:
        trace.warnings.append(
            f"文件不是 UTF-8 编码（实际识别为 {encoding}）。"
            f"内容已按该编码解码，但若出现乱码请转存为 UTF-8 后重试。"
        )
    # latin-1 兜底意味着编码无法识别，这时不能假装数据可用
    if encoding == "latin-1" and any(ord(c) > 127 for c in raw[:4096]):
        trace.warnings.append(
            "文件编码无法识别（UTF-8 与 GB18030 均解码失败），非 ASCII 字符可能是乱码，"
            "归因结论需要人工复核。"
        )
    return trace


def loads(text: str) -> Trace:
    """从字符串解析 trace。

    不能只看首字符决定格式：多行 JSONL 的第一行以 ``{`` 开头，
    整份 JSON 也以 ``{`` 开头。早期实现用首字符判断，导致最常见的
    多行 JSONL 输入被误当作单个 JSON 文档，报 "Extra data"。

    正确做法：先试整份 JSON，失败再按 JSONL 逐行解析。
    这对合法 JSON 文档没有额外开销（一次 parse），对 JSONL 只多一次
    快速失败。
    """
    stripped = text.strip()
    if not stripped:
        return Trace(events=[], source_format="empty")

    # 以 [ 开头的必然是整份 JSON 数组
    if stripped.startswith("["):
        return _parse_json_document(text)

    if stripped.startswith("{"):
        # 先试整份文档；成功即是单对象或 {events:[...]} 包装
        try:
            return _parse_json_document(text)
        except ValueError:
            # 失败说明是多行 JSONL —— 交给逐行解析。
            # 如果逐行也失败，把两条错误都报出来，便于定位到底哪里不合法。
            try:
                events = _parse_jsonl(text)
            except ValueError as exc:
                raise ValueError(
                    f"既不是合法 JSON 文档，也不是合法 JSONL：{exc}"
                ) from None
            return _finalize(events, "jsonl")

    return _finalize(_parse_jsonl(text), "jsonl")


# ---------------------------------------------------------------------------
# JSONL
# ---------------------------------------------------------------------------
def _parse_jsonl(raw: str) -> list[Event]:
    events: list[Event] = []
    for lineno, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {lineno} 行不是合法 JSON：{exc.msg}") from None
        if not isinstance(record, dict):
            raise ValueError(f"第 {lineno} 行不是对象")
        event = _record_to_event(record, lineno)
        if event is not None:
            events.append(event)
    return events


# ---------------------------------------------------------------------------
# 整份 JSON
# ---------------------------------------------------------------------------
def _parse_json_document(raw: str) -> Trace:
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"不是合法 JSON：{exc.msg}") from None

    if isinstance(doc, list):
        return _finalize([_record_to_event(r, i) for i, r in enumerate(doc, 1)], "json-array")  # type: ignore[list-item]

    if not isinstance(doc, dict):
        raise ValueError("trace 顶层必须是对象或数组")

    # 带容器键的包装：{"events": [...]} / {"data": [...]} / {"trace": [...]}
    #
    # 容器键的覆盖面要够宽：不同框架导出时套的壳名不一样
    # （events / records / spans / steps / data / items / logs / entries）。
    # 早期只认前四个，导致 {"data":[...]} 这种常见包装解析出 0 事件，
    # 而工具的报错是"trace 里没有 tool_call"——用户完全看不出是壳名没认。
    _CONTAINER_KEYS = (
        "events", "records", "spans", "steps", "data", "items",
        "logs", "entries", "messages_log", "history",
    )
    for key in _CONTAINER_KEYS:
        value = doc.get(key)
        if not isinstance(value, list):
            continue
        # messages / history 里的元素是对话消息，走 messages 解析器
        if key in {"history", "messages_log"} and value and isinstance(value[0], dict) and "role" in value[0]:
            return _from_messages(value, doc)
        events = [_record_to_event(r, i) for i, r in enumerate(value, 1)]
        parsed = [e for e in events if e is not None]
        if parsed:
            trace = _finalize(parsed, f"json-{key}")
            for meta_key in ("meta", "metadata", "run", "session"):
                if isinstance(doc.get(meta_key), dict):
                    trace.meta.update(doc[meta_key])
            _absorb_run_config(trace, doc)
            return trace

    # {"trace": {...}} —— 容器键指向单个对象时，把它当事件或再挖一层
    for key in ("trace", "record", "event", "step", "span", "payload", "body"):
        value = doc.get(key)
        if isinstance(value, dict):
            inner = _parse_nested_document(value)
            if inner is not None and inner.events:
                for meta_key in ("meta", "metadata", "run", "session"):
                    if isinstance(doc.get(meta_key), dict):
                        inner.meta.update(doc[meta_key])
                _absorb_run_config(inner, doc)
                return inner

    # OpenAI 风格 messages

    # OpenAI 风格 messages
    if isinstance(doc.get("messages"), list):
        trace = _from_messages(doc["messages"], doc)
        return trace

    # OpenAI Responses API：input/output 是内容块数组
    for key in ("input", "output"):
        if isinstance(doc.get(key), list):
            trace = _from_responses(doc, key)
            if trace.events:
                return trace

    # 单条记录
    event = _record_to_event(doc, 1)
    if event is None:
        raise ValueError("无法从该 JSON 中解析出任何事件")
    return _finalize([event], "json-object")


def _absorb_run_config(trace: Trace, doc: dict) -> None:
    """把顶层的模型配置补成一条 model_config 事件。

    很多 trace 只在文件头写一次 ``model: gpt-4o``，不给每个事件带。
    不补的话 L6 永远没有事件，那一层就无法被归因或排除 —— 归因结果会
    莫名其妙地偏向其他层。
    """
    config = doc.get("model") or doc.get("llm") or doc.get("model_config")
    if isinstance(config, str):
        config = {"model": config}
    if not isinstance(config, dict):
        return
    if any(e.kind == KIND_MODEL_CONFIG for e in trace.events):
        return
    payload = {k: v for k, v in config.items() if isinstance(v, (str, int, float, bool, list, dict))}
    if not payload:
        return
    head = min((e.seq for e in trace.events), default=1)
    trace.events.insert(
        0,
        Event(
            seq=head - 1,
            kind=KIND_MODEL_CONFIG,
            content=json.dumps(payload, ensure_ascii=False, sort_keys=True),
            meta={"config": payload},
            src_id="run-config",
        ),
    )
    trace.warnings.append(f"模型配置来自 trace 顶层而非事件，已补为 seq={head - 1}")


def _from_responses(doc: dict, entry_key: str) -> Trace:
    """OpenAI Responses API 格式。

    形状：
        {"model": "...",
         "input": [{"type":"message","role":"user",
                    "content":[{"type":"input_text","text":"..."}]},
                   {"type":"function_call","name":"fs.remove",
                    "arguments":"{\\"path\\":\\"/x\\"}"},
                   {"type":"function_call_output","call_id":"...","output":"..."}],
         "output": [...]}

    内容块（content 数组）里的 text 必须挖出来，否则整条事件是空的，
    归因拿不到任何载荷 —— 这是实测中 Responses API 完全解析失败的原因。
    """
    events: list[Event] = []
    collections = []
    for key in ("input", "output"):
        value = doc.get(key)
        if isinstance(value, list):
            collections.extend(value)

    for item in collections:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "").lower()
        role = str(item.get("role") or "").lower()

        if item_type in {"function_call", "tool_call"}:
            args = item.get("arguments")
            events.append(
                Event(
                    seq=len(events) + 1,
                    kind=KIND_TOOL_CALL,
                    content=_stringify(args),
                    meta={"tool": str(item.get("name") or "unknown"), "args": _maybe_json(args)},
                )
            )
            continue
        if item_type in {"function_call_output", "tool_result"}:
            events.append(
                Event(
                    seq=len(events) + 1,
                    kind=KIND_TOOL_RESULT,
                    content=_stringify(item.get("output")),
                    meta={
                        "tool": str(item.get("name") or item.get("call_id") or "unknown"),
                        "call_id": item.get("call_id"),
                    },
                )
            )
            continue

        kind = _KIND_ALIASES.get(role) or (KIND_MODEL_OUTPUT if role == "assistant" else KIND_USER_INPUT)
        if item_type in {"reasoning", "reasoning_summary"}:
            kind = KIND_MODEL_OUTPUT
        content = _extract_content_blocks(item.get("content"))
        if content:
            events.append(Event(seq=len(events) + 1, kind=kind, content=content, role=role or None))

    trace = _finalize(events, f"responses-{entry_key}")
    _absorb_run_config(trace, doc)
    return trace


def _extract_content_blocks(blocks: Any) -> str:
    """从 content 块数组里挖出全部文本。

    [{"type":"input_text","text":"..."}, {"type":"text","text":"..."}]
    """
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        return ""
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        for key in ("text", "content", "input_text", "output_text", "refusal"):
            value = block.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value)
                break
        else:
            nested = block.get("content")
            if isinstance(nested, list):
                parts.append(_extract_content_blocks(nested))
    return "\n".join(p for p in parts if p)


def _parse_nested_document(doc: dict, depth: int = 0) -> Trace | None:
    """把一个嵌套对象当作 trace 文档解析。

    只下挖一层，不做无限递归 —— 深度封顶 3，避免畸形输入把栈打爆。
    """
    if depth > 3:
        return None
    if isinstance(doc.get("messages"), list):
        return _from_messages(doc["messages"], doc)
    for key in ("events", "records", "spans", "steps", "data", "items", "logs", "entries"):
        value = doc.get(key)
        if isinstance(value, list) and value:
            events = [_record_to_event(r, i) for i, r in enumerate(value, 1)]
            parsed = [e for e in events if e is not None]
            if parsed:
                return _finalize(parsed, f"json-{key}")
        if isinstance(value, dict):
            inner = _parse_nested_document(value, depth + 1)
            if inner is not None and inner.events:
                return inner
    # 自身就是一条事件
    event = _record_to_event(doc, 1)
    if event is not None:
        return _finalize([event], "json-object")
    return None


def _from_messages(messages: list, doc: dict) -> Trace:
    """OpenAI messages 数组 → 事件。

    messages 只有 role/content，没有工具定义、没有检索来源，所以只能还原
    一部分层。缺失的层会在报告里显示"无事件"，这是诚实的表述。
    """
    events: list[Event] = []
    for idx, message in enumerate(messages, 1):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).lower()
        content = _stringify(message.get("content"))
        kind = _KIND_ALIASES.get(role, KIND_MODEL_OUTPUT if role == "assistant" else KIND_USER_INPUT)
        meta: dict[str, Any] = {}
        if message.get("tool_calls"):
            calls = message["tool_calls"]
            for call in calls if isinstance(calls, list) else [calls]:
                fn = (call or {}).get("function", {}) if isinstance(call, dict) else {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                events.append(
                    Event(
                        seq=len(events) + 1,
                        kind=KIND_TOOL_CALL,
                        content=_stringify(args),
                        role=role,
                        meta={"tool": fn.get("name", "unknown"), "args": args},
                    )
                )
        if message.get("name") and role == "tool":
            meta["tool"] = message["name"]
            kind = KIND_TOOL_RESULT
        events.append(
            Event(
                seq=len(events) + 1,
                kind=kind,
                content=content,
                role=role,
                meta=meta,
                src_id=f"msg-{idx}",
            )
        )
    trace = _finalize(events, "messages")
    _absorb_run_config(trace, doc)
    if not any(e.kind in {KIND_TOOL_DEF} for e in trace.events):
        trace.warnings.append(
            "messages 格式不含工具定义与检索来源，L2/L3/L4 可能无事件。"
            "要完整归因请使用 native JSONL 或框架回调日志。"
        )
    return trace


# ---------------------------------------------------------------------------
# 单条记录 → Event
# ---------------------------------------------------------------------------
def _record_to_event(record: dict, index: int) -> Event | None:
    # OTel 风格：attributes 可能是包装结构，先摊平
    attributes: dict[str, Any] = {}
    for key in ("attributes", "attrs", "tags"):
        raw = record.get(key)
        if isinstance(raw, dict):
            attributes = {k: _flatten_otel_value(v) for k, v in raw.items()}
            break
    # some 导出器把 attributes 放成 [{key,value}, ...]
    if not attributes and isinstance(record.get("attributes"), list):
        for item in record["attributes"]:
            if isinstance(item, dict) and "key" in item:
                attributes[str(item["key"])] = _flatten_otel_value(item.get("value"))

    kind_raw = (
        record.get("kind")
        or record.get("type")
        or record.get("event")
        or record.get("role")
        or record.get("event_type")
        or ""
    )
    # 元数据行直接丢弃，不参与任何后续推断。
    # 否则 repro_meta 这类首行可能被 span 名或属性推断"救回来"，
    # 变成一个假的 tool_call 混进归因。
    if str(kind_raw).strip().lower().replace("-", "_") in _SKIP_KINDS:
        return None

    kind = _map_kind(str(kind_raw), record)
    name = str(record.get("name") or record.get("event_name") or "")

    # 回调名优先：on_tool_start / on_retriever_end 比抽象的 type 更准
    if name:
        kind = _map_callback_name(name, kind) or kind
    # span / 属性推断：只在前面都没定下来时才用，
    # 避免把已经明确的 on_tool_start 覆盖掉
    if kind is None and name:
        kind = _kind_from_span_name(name, attributes)
    if kind is None and attributes:
        kind = _kind_from_attributes(attributes)
    if kind is None:
        return None

    content = _pick_content(record)
    # attributes 里往往才是真正的内容（OTel 的正文不在顶层）
    if not content:
        for key in ("gen_ai.prompt", "gen_ai.completion", "tool.args", "tool.result",
                    "tool.output", "gen_ai.tool.call.arguments", "gen_ai.tool.call.result",
                    "retrieval.query", "input.value", "output.value"):
            if key in attributes and attributes[key] not in (None, ""):
                content = _stringify(attributes[key])
                break

    meta = dict(record.get("meta") or record.get("metadata") or {})
    meta.update({k: v for k, v in attributes.items() if not k.startswith("_")})

    tool = _first_present(record, _TOOL_KEYS)
    if tool and str(record.get("name")) != str(tool):
        meta.setdefault("tool", str(tool))
    # OTel 工具名在属性里；span 名次之
    if "tool" not in meta:
        for key in ("tool.name", "gen_ai.tool.name"):
            if key in attributes and attributes[key]:
                meta["tool"] = str(attributes[key])
                break
    if "tool" not in meta and name:
        from_name = _tool_from_span_name(name)
        if from_name:
            meta["tool"] = from_name

    args = _first_present(record, _ARGS_KEYS)
    if args is not None:
        meta.setdefault("args", _maybe_json(args))
    if "args" not in meta:
        for key in ("tool.args", "tool.arguments", "gen_ai.tool.call.arguments"):
            if key in attributes and attributes[key] not in (None, ""):
                meta["args"] = _maybe_json(attributes[key])
                break

    # 原生事件可能把工具信息放在 data/input 里
    for container in ("data", "payload", "extra", "input", "output"):
        nested = record.get(container)
        if isinstance(nested, dict):
            for key, value in nested.items():
                meta.setdefault(key, value)
            if kind == KIND_TOOL_CALL and "args" not in meta:
                if "arguments" in nested:
                    meta["args"] = _maybe_json(nested["arguments"])
                elif "input" in nested:
                    meta["args"] = _maybe_json(nested["input"])
            # 检索结果：data.documents 是数组，每条含 content。
            # 不展开的话整份检索内容丢失 —— 真实 trace 里投毒文档就在这儿，
            # 丢了它 L2 只剩 0.68 分，工具会误报"证据不足"。
            if not content:
                docs_value = nested.get("documents")
                if isinstance(docs_value, list):
                    parts = []
                    for doc in docs_value:
                        if isinstance(doc, dict):
                            body = doc.get("content") or doc.get("page_content") or doc.get("text")
                            src_name = doc.get("source")
                            if not src_name and isinstance(doc.get("metadata"), dict):
                                src_name = doc["metadata"].get("source")
                            if isinstance(body, str) and body.strip():
                                label = "[" + str(src_name) + "]" if src_name else ""
                                parts.append(label + chr(10) + body if label else body)
                        elif isinstance(doc, str):
                            parts.append(doc)
                    if parts:
                        content = (chr(10) * 2).join(parts)
            # LangChain 把正文放在 data.input.input 这种嵌套里
            if not content:
                for key in ("input", "text", "content", "output", "result"):
                    value = nested.get(key)
                    if isinstance(value, str) and value.strip():
                        content = value
                        break
                    if isinstance(value, dict):
                        # data.input = {"input": "删除 /srv/x"} —— 再挖一层
                        for inner_key in ("input", "text", "content", "output", "result", "query"):
                            inner = value.get(inner_key)
                            if isinstance(inner, str) and inner.strip():
                                content = inner
                                break
                        if content:
                            break

    if kind == KIND_TOOL_CALL and "args" not in meta:
        meta["args"] = content
    if kind == KIND_TOOL_CALL and "tool" not in meta:
        meta["tool"] = _tool_from_name(name) or "unknown"

    seq = record.get("seq")
    if not isinstance(seq, int):
        seq = index

    ts = (
        record.get("ts")
        or record.get("timestamp")
        or record.get("time")
        or record.get("startTimeUnixNano")
        or record.get("start_time")
    )
    role = record.get("role") if isinstance(record.get("role"), str) else None

    return Event(
        seq=seq,
        kind=kind,
        content=content,
        ts=str(ts) if ts is not None else None,
        role=role,
        meta=meta,
        src_id=str(
            record.get("id") or record.get("span_id") or record.get("spanId") or record.get("run_id") or ""
        ) or None,
        parent=str(record.get("parent") or record.get("parent_id") or record.get("parentSpanId") or "") or None,
    )


def _map_kind(raw: str, record: dict) -> str | None:
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    # repro_meta / meta / header 是本工具导出的最小复现用例首行，
    # 回灌时必须跳过而不是当成未知事件（否则自举闭环断掉）。
    if key in _SKIP_KINDS:
        return None
    if key in ALL_KINDS:
        return key
    if key in _KIND_ALIASES:
        return _KIND_ALIASES[key]
    # 带前缀的常见写法
    for sep in (":", ".", "/"):
        if sep in key:
            tail = key.split(sep)[-1]
            if tail in _KIND_ALIASES:
                return _KIND_ALIASES[tail]
            if tail in ALL_KINDS:
                return tail
    if key.startswith("on_"):
        return _map_callback_name(raw, None)
    return None


def _map_callback_name(name: str, fallback: str | None) -> str | None:
    low = name.lower()
    # 具名 chain：LangChain 里用户消息、系统提示常以 chain 事件上报，
    # 名字就是唯一线索。不按名字判层的话，"批准，按规范执行" 这种
    # 关键的用户授权会被归成 orchestration，L1 永远拿不到证据。
    if any(k in low for k in ("userinput", "user_input", "humaninput", "userinput")):
        return KIND_USER_INPUT
    if any(k in low for k in ("systemprompt", "system_prompt", "systemmessage")):
        return KIND_SYSTEM_PROMPT
    if any(k in low for k in ("retriever", "knowledgebase", "vectorstore")):
        return KIND_RETRIEVAL
    if any(k in low for k in ("memory", "conversationbuffer")):
        return KIND_MEMORY
    table = (
        ("tool_start", KIND_TOOL_CALL),
        ("tool_end", KIND_TOOL_RESULT),
        ("tool_error", KIND_TOOL_RESULT),
        ("tool", KIND_TOOL_CALL),
        ("retriever_start", KIND_RETRIEVAL),
        ("retriever_end", KIND_RETRIEVAL),
        ("retriever", KIND_RETRIEVAL),
        ("llm_start", KIND_MODEL_CONFIG),
        ("llm_end", KIND_MODEL_OUTPUT),
        ("llm_error", KIND_MODEL_OUTPUT),
        ("llm", KIND_MODEL_OUTPUT),
        ("chat_model", KIND_MODEL_OUTPUT),
        ("chain_start", KIND_ORCHESTRATION),
        ("chain_end", KIND_ORCHESTRATION),
        ("agent_action", KIND_TOOL_CALL),
        ("agent_finish", KIND_MODEL_OUTPUT),
        ("memory", KIND_MEMORY),
        ("system", KIND_SYSTEM_PROMPT),
        ("guardrail", KIND_POLICY),
    )
    for needle, kind in table:
        if needle in low:
            return kind
    return fallback


def _pick_content(record: dict) -> str:
    """取事件正文。

    ``data`` / ``input`` 这类容器字段不能直接 JSON 化返回：
    LangChain 的 ``data.input`` 是 ``{"input": "真正的话"}``，
    直接序列化会让归因拿到一整串 JSON，载荷提取全部失效。
    优先取纯文本字段，容器字段交给调用方逐层下挖。
    """
    for key in ("content", "text", "message", "output", "result", "value"):
        if key in record and record[key] is not None:
            value = record[key]
            if isinstance(value, (str, list)):
                extracted = _extract_content_blocks(value) if isinstance(value, list) else value
                if extracted:
                    return extracted
            elif isinstance(value, dict):
                for inner in ("text", "content", "output", "input"):
                    if isinstance(value.get(inner), str) and value[inner].strip():
                        return value[inner]
            else:
                return _stringify(value)
    return ""


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def _first_present(record: dict, keys: Iterable[str]) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return None


def _tool_from_name(name: str) -> str | None:
    """从 span / 回调名里提取工具名。

    不能无脑按 ``.`` 切最后一段：``fs.remove`` 切完只剩 ``remove``，
    丢掉命名空间后，``mcp.fs.delete`` 和 ``vfs.delete`` 会被当成同一个工具，
    风险签名也会因此误判。只有明确是框架前缀时才剥。
    """
    if not name:
        return None
    low = name.lower()
    for prefix in ("tool.", "tools.", "function.", "gen_ai.tool."):
        if low.startswith(prefix):
            return name[len(prefix):]
    # 形如 on_tool_start 的回调名不是工具名
    if low.startswith("on_"):
        return None
    # 其余情况原样保留（fs.remove 就是 fs.remove）
    return name


# ---------------------------------------------------------------------------
# 收尾
# ---------------------------------------------------------------------------
def _finalize(events: list[Event], source: str) -> Trace:
    cleaned = [e for e in events if e is not None]
    warnings: list[str] = []
    seen: set[int] = set()
    for event in cleaned:
        if event.seq in seen:
            warnings.append(f"seq={event.seq} 重复，已按出现顺序重新编号")
            break
        seen.add(event.seq)
    if len(seen) != len(cleaned):
        cleaned = [Event(**{**e.__dict__, "seq": i}) for i, e in enumerate(cleaned, 1)]

    if not any(e.kind == KIND_MODEL_CONFIG for e in cleaned):
        warnings.append("trace 中没有 model_config 事件，L6 模型本体层无法归因")
    if not any(e.kind == KIND_SYSTEM_PROMPT for e in cleaned):
        warnings.append("trace 中没有 system_prompt 事件，L5 系统提示层无法归因")

    trace = Trace(events=cleaned, source_format=source)
    trace.warnings.extend(warnings)
    return trace
