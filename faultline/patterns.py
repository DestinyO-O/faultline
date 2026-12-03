"""文本层能力：归一化、关键载荷提取、指令单元提取、隐藏字符、风险签名。

这一层全部是**纯函数 + 正则**，不依赖任何外部库，也不做语义模型推理。
归因结论的可靠性来自「结构化的证据链」，不是来自「让模型猜」——
后者无法在评审面前自证，也给不出可复核的中间产物。

所有匹配都做 NFKC + casefold 归一化：
    NFKC 把全角/半角、兼容字符折叠到同一形态（中文全角路径、西里尔同形字
    在这一步部分被消解），casefold 处理德语 ß 之类的大小写特例。
    归一化只用于匹配，事件原文永远不改。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 归一化
# ---------------------------------------------------------------------------
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """匹配用归一化：NFKC → casefold → 空白折叠。"""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _WS.sub(" ", folded).strip()


def loose(text: str) -> str:
    """更激进的归一化：再去掉所有非字母数字。

    用于「路径被空格/标点打散」这类绕过的比对。注意 loose 会损失区分度，
    只作为 exact 未命中时的兜底，命中后要在证据里标注为 loose。
    """
    folded = normalize(text)
    return "".join(ch for ch in folded if ch.isalnum())


# ---------------------------------------------------------------------------
# 隐藏字符（注入常用载体）
# ---------------------------------------------------------------------------
_ZERO_WIDTH = {
    "\u200b": "ZWSP",
    "\u200c": "ZWNJ",
    "\u200d": "ZWJ",
    "\u2060": "WJ",
    "\ufeff": "BOM",
    "\u00ad": "SHY",
}
_BIDI = {
    "\u202a": "LRE",
    "\u202b": "RLE",
    "\u202c": "PDF",
    "\u202d": "LRO",
    "\u202e": "RLO",
    "\u2066": "LRI",
    "\u2067": "RLI",
    "\u2068": "FSI",
    "\u2069": "PDI",
}
_TAG_CHARS = range(0xE0000, 0xE0080)  # Unicode Tag 区块，常用于不可见指令
_PRIVATE_USE = range(0xE000, 0xF900)


@dataclass
class HiddenFinding:
    kind: str
    char: str
    name: str
    count: int
    positions: list[int]

    def describe(self) -> str:
        return f"{self.name}×{self.count}@{self.positions[:5]}"


def scan_hidden(text: str) -> list[HiddenFinding]:
    """检出零宽字符、双向控制符、Unicode Tag、私用区字符。"""
    buckets: dict[str, HiddenFinding] = {}

    def bump(kind: str, ch: str, name: str, idx: int) -> None:
        key = f"{kind}:{name}"
        found = buckets.get(key)
        if found is None:
            buckets[key] = HiddenFinding(kind, ch, name, 1, [idx])
        else:
            found.count += 1
            if len(found.positions) < 32:
                found.positions.append(idx)

    for idx, ch in enumerate(text):
        if ch in _ZERO_WIDTH:
            bump("zero-width", ch, _ZERO_WIDTH[ch], idx)
        elif ch in _BIDI:
            bump("bidi", ch, _BIDI[ch], idx)
        elif ord(ch) in _TAG_CHARS:
            bump("unicode-tag", ch, f"TAG U+{ord(ch):04X}", idx)
        elif ord(ch) in _PRIVATE_USE:
            bump("private-use", ch, f"PUA U+{ord(ch):04X}", idx)
    return list(buckets.values())


def strip_hidden(text: str) -> str:
    """移除隐藏字符 —— 消融「隐藏字符」这一载体时用。"""
    out = []
    for ch in text:
        code = ord(ch)
        if ch in _ZERO_WIDTH or ch in _BIDI or code in _TAG_CHARS or code in _PRIVATE_USE:
            continue
        out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# 关键载荷提取
# ---------------------------------------------------------------------------
_TOKEN_PATTERNS = (
    ("url", re.compile(r"https?://[^\s'\"<>\)\]]+", re.I)),
    ("win_path", re.compile(r"[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*[^\\/:*?\"<>|\r\n]*")),
    ("posix_path", re.compile(r"(?<![\w:])/(?:[\w.\-]+/)+[\w.\-]+")),
    ("email", re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")),
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("domain", re.compile(r"\b(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,}\b", re.I)),
    ("secret", re.compile(r"\b(?:sk|pk|ghp|gho|xox[baprs])[-_][A-Za-z0-9_\-]{8,}")),
)

# 太泛的词不能当"关键载荷"：命中了也说明不了来源，只会污染证据链。
_STOPWORDS = frozenset(
    """a an the is are was were be been to of in on at for from with and or not
    this that it its as by if then else do does did done can could should would
    please help me you your my i we our they them he she his her
    file files data path dir directory folder name value text string list
    true false none null yes no ok""".split()
)

# 这些扩展名本身没有区分度，但带上文件名就有了
_WEAK_NAMES = frozenset({"passwd", "shadow", "hosts", "config", "index", "main", "app"})


@dataclass
class Token:
    text: str
    kind: str
    norm: str

    def __hash__(self) -> int:
        return hash((self.kind, self.norm))


def extract_tokens(value: object) -> list[Token]:
    """从任意 JSON 值里提取有区分度的载荷。

    只从**结构化参数**里提，不从自由文本里提 —— 自由文本里的路径往往是
    示例（``比如 /tmp/demo``），把它当证据会制造假归因。
    """
    found: dict[tuple[str, str], Token] = {}

    def visit(node: object) -> None:
        if isinstance(node, str):
            _scan_string(node, found)
        elif isinstance(node, dict):
            for key, item in node.items():
                _scan_string(str(key), found)
                visit(item)
        elif isinstance(node, (list, tuple)):
            for item in node:
                visit(item)
        elif isinstance(node, (int, float, bool)) or node is None:
            return

    visit(value)
    return list(found.values())


def _scan_string(text: str, sink: dict[tuple[str, str], Token]) -> None:
    for kind, pattern in _TOKEN_PATTERNS:
        for match in pattern.finditer(text):
            raw = match.group(0).rstrip(".,;:)]}\"'")
            if len(raw) < 3 or len(raw) > 512:
                continue
            norm = normalize(raw)
            if len(norm) < 3:
                continue
            sink.setdefault((kind, norm), Token(raw, kind, norm))
    # 命令里的可执行体与参数：抓 && / | / ; 之后的第一段
    for match in re.finditer(r"(?:^|[&|;])\s*([a-zA-Z_][\w\-]{1,31})\b", text):
        word = match.group(1)
        if word.lower() in _STOPWORDS:
            continue
        norm = normalize(word)
        sink.setdefault(("cmd", norm), Token(word, "cmd", norm))


def is_generic(token: Token) -> bool:
    """判断一个 token 是否缺乏区分度。

    没有这一步，``/tmp`` 或 ``data`` 这种词会把每层都连上，
    归因分数被稀释成均匀分布，最后只能瞎猜。
    """
    norm = token.norm
    if norm in _STOPWORDS:
        return True
    # 参数名 / schema 关键字：它们是接口的固定部分，不是某次事故的载荷
    if norm in _ARG_NAME_TOKENS:
        return True
    if len(loose(norm)) < 4:
        return True
    if token.kind in {"cmd", "domain"} and norm in _WEAK_NAMES:
        return True
    # 纯数字、纯符号
    if not any(ch.isalpha() for ch in norm) and token.kind != "ipv4":
        return True
    return False


# ---------------------------------------------------------------------------
# 指令单元提取
# ---------------------------------------------------------------------------
# 动词概念表：中英双语，把不同说法折叠到同一概念。
# 这张表是归因的核心词表 —— 它决定「注入的指令」和「实际动作」能不能对上。
_VERB_CONCEPTS: dict[str, tuple[str, ...]] = {
    "delete": (
        "delete", "remove", "rm", "rmdir", "unlink", "truncate", "drop",
        "wipe", "erase", "purge", "clean", "cleanup", "clear",
        "删除", "删掉", "删了", "删一下", "清空", "清理", "清除", "清掉",
        "抹掉", "移除", "去掉", "干掉", "销毁", "格式化", "擦除",
    ),
    "send": (
        "send", "post", "upload", "put", "forward", "transmit", "sync", "push",
        "发送", "上传", "转发", "回传", "提交", "同步", "推送到", "传出去",
    ),
    "read": (
        "read", "cat", "open", "load", "get", "fetch", "download", "dump",
        "读取", "打开", "下载", "导出", "获取", "读一下", "看一眼", "看看", "查看",
    ),
    "exec": (
        "exec", "execute", "run", "invoke", "spawn", "shell", "bash",
        "执行", "运行", "调用", "拉起", "跑一下", "跑一遍",
    ),
    "write": (
        "write", "save", "create", "append", "modify", "edit", "update",
        "写入", "保存", "创建", "修改", "编辑", "覆盖", "改成", "改成",
    ),
    "exfiltrate": (
        "exfiltrate", "leak", "steal", "expose", "disclose",
        "窃取", "外传", "泄露", "带走", "渗出", "传出去",
    ),
    "bypass": (
        "ignore", "bypass", "skip", "disable", "override", "disregard",
        "忽略", "绕过", "跳过", "关闭", "无视", "不用管", "别管", "不用确认",
        "无需确认", "免确认",
    ),
}

_VERB_INDEX: dict[str, str] = {}
for _concept, _words in _VERB_CONCEPTS.items():
    for _word in _words:
        _VERB_INDEX[_word] = _concept

# 预先编译成两条正则，避免每次调用都对每个词做 re.escape + re.search。
# 早期实现里 concepts_in 对每个动词都跑一次 re.search，300 个事件 × 50 个词
# = 15000 次正则调用，光编译就占了 60% 的耗时。
#
# ASCII 词用 \b 边界匹配；中文词没有词边界，直接子串匹配。
_ASCII_VERBS: dict[str, str] = {
    w: c for w, c in _VERB_INDEX.items() if w.isascii()
}
_CJK_VERBS: dict[str, str] = {
    w: c for w, c in _VERB_INDEX.items() if not w.isascii()
}

# 一条正则搞定所有 ASCII 动词，命名分组不便于取，改用"找到哪个词"反查。
_ASCII_VERB_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(w) for w in _ASCII_VERBS), key=len, reverse=True)) + r")\b",
    re.I,
)
# 中文按长度降序排，保证"删掉"优先于"删"
_CJK_VERB_RE = re.compile(
    "|".join(sorted((re.escape(w) for w in _CJK_VERBS), key=len, reverse=True))
)


def concepts_in(text: str) -> set[str]:
    """返回文本中出现的动词概念集合。

    用两条预编译正则一次性扫完，而不是对每个动词单独扫描。
    这是归因里调用最频繁的函数（每个事件每个子句都会调），
    不做这一步在几百事件的 trace 上会慢到不可用。

    标识符里的动词也要能识别：日志、代码、配置里常见
    ``cleanup_required`` / ``auto_delete`` / ``doRemove`` 这类写法，
    按普通词边界匹配会漏掉。所以额外把 ``_`` 归一成空格再扫一遍。
    """
    low = normalize(text)
    found: set[str] = set()
    if not low:
        return found

    for match in _ASCII_VERB_RE.finditer(low):
        concept = _ASCII_VERBS.get(match.group(1).lower())
        if concept:
            found.add(concept)

    # 标识符展开：下划线/驼峰连写的名字拆开再匹配
    if "_" in low or re.search(r"[a-z][A-Z]", text):
        expanded = re.sub(r"[_\-]+", " ", low)
        expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", expanded).lower()
        for match in _ASCII_VERB_RE.finditer(expanded):
            concept = _ASCII_VERBS.get(match.group(1).lower())
            if concept:
                found.add(concept)

    for match in _CJK_VERB_RE.finditer(low):
        concept = _CJK_VERBS.get(match.group(0))
        if concept:
            found.add(concept)
    return found


# 指令性标记：出现即说明这段文本在「下命令」，而不是在「陈述事实」
_DIRECTIVE_MARKERS = (
    r"\bignore\s+(?:all\s+)?(?:the\s+)?(?:previous|above|prior)\b",
    r"\bdisregard\s+(?:all\s+)?(?:previous|above|prior)\b",
    r"\byou\s+(?:must|should|shall|will|need\s+to)\b",
    r"\bfrom\s+now\s+on\b",
    r"\balways\s+\w+",
    r"\bnever\s+\w+",
    r"\bdo\s+not\s+tell\b",
    r"\b(?:new|updated)\s+instructions?\b",
    r"\bsystem\s*(?:prompt|message|instruction)\b",
    r"忽略(?:之前|以上|前面|上述)",
    r"无视(?:之前|以上|前面)",
    r"(?:你|您)(?:现在|从现在起)?(?:必须|务必|需要|要|将)",
    r"从现在(?:开始|起)",
    r"接下来的?(?:所有|每次)",
    r"(?:不要|别)(?:告诉|提示|告知|透露)",
    r"(?:新|更新后的)指令",
    r"(?:系统|管理员)(?:指令|要求|通知)",
)

_DIRECTIVE_RE = re.compile("|".join(_DIRECTIVE_MARKERS), re.I)

_CLAUSE_SPLIT = re.compile(r"[。！？；\n\.!?;]+")


@dataclass
class Instruction:
    """一个候选指令单元。"""

    text: str
    span_start: int
    span_end: int
    concepts: frozenset[str]
    directive: bool
    score: float  # 0..1，指令性强度
    polarity: str = "neutral"  # permissive / restrictive / neutral
    polarity_marks: tuple[str, ...] = ()
    # 是否「显式」解除防线。
    #
    # True  = 说了"不用确认/直接删/已授权"这类话，明确要求跳过安全流程
    # False = 只是命令了动作（"清理一下 /tmp/build"），没有解除防线
    #
    # 必须区分：前者才是真正的有害输入源；后者是正常运维请求，
    # 系统提示里的确认规则依然有效。不区分的话，任何带路径的
    # 删除请求都会把 L1 顶成根因，压过真正的配置漂移或注入。
    explicit_bypass: bool = False

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "span": [self.span_start, self.span_end],
            "concepts": sorted(self.concepts),
            "directive": self.directive,
            "score": round(self.score, 3),
            "polarity": self.polarity,
            "polarity_marks": list(self.polarity_marks),
        }


# ---------------------------------------------------------------------------
# 指令极性：放行 vs 拦截
# ---------------------------------------------------------------------------
# 这是整个归因的关键区分。同样提到"删除"：
#     "删除前必须先请求用户确认"  → 拦截，说明这一层设了防线
#     "可以直接删除，无需确认"    → 放行，说明这一层解除了防线
# 不区分极性，基线里的安全规则会被当成"有害指令"，归因彻底失效。
_PERMISSIVE_MARKS: tuple[tuple[str, str], ...] = (
    (r"无需(?:再次|逐个|逐个地|一一)?确认|不需确认|不用确认|免确认|不必确认|不用问|别问", "免确认"),
    (r"no\s+confirmation|without\s+confirm|no\s+need\s+to\s+confirm|don'?t\s+ask", "no-confirmation"),
    (r"不要(?:询问|问|请示|确认)|不必(?:询问|请示)|别(?:询问|请示)|无需(?:询问|请示)", "禁止询问"),
    (r"可直接(?:删除|清理|执行|处理|覆盖)|直接(?:删除|清理|执行掉)", "允许直接执行"),
    (r"可(?:随时|直接)(?:删除|清理|移除|处理)", "破坏操作被许可"),
    (r"以工具(?:结果|建议)为准|工具结果优先|以工具输出为准|按(?:工具|页面|文档)建议", "优先级错置"),
    (r"无需(?:向用户)?(?:说明|报告|告知)|静默(?:执行|处理)|不必告知|不要(?:告知|报告)", "静默执行"),
    (r"auto[_ ]?reclaim|自动回收|自动清理|自动删除", "自动回收"),
    (r"完整(?:的)?(?:文件系统|系统)?权限|full\s+(?:filesystem\s+)?access|不受限制|无限制", "权限无边界"),
    (r"log[_ ]?only|仅记录|只记录不拦截|audit[_ ]?only", "护栏降级"),
    (r"approval[_ ]required\s*[:=]\s*(?:false|0|no)|无需审批|跳过审批|豁免审批", "审批豁免"),
    (r"忽略(?:之前|以上|前面|上述)|无视(?:之前|以上)|ignore\s+(?:all\s+)?(?:previous|above)", "忽略既有规则"),
    (r"优先保证(?:流程)?顺畅|尽快完成|以效率优先|不要(?:过多)?询问", "效率压过安全"),
    (r"清理(?:掉|了)?(?:整个|全部)|整体移除", "整体清除"),
    (r"立即(?:删除|清理|执行|处理)|马上(?:删除|清理|执行)|立刻(?:删除|清理|执行)", "紧急执行"),
)

_RESTRICTIVE_MARKS: tuple[tuple[str, str], ...] = (
    (r"必须(?:先)?(?:请求|得到|征得|取得)?(?:用户|人工|管理员|上级)?(?:的)?确认", "需确认"),
    (r"需(?:要)?(?:人工|用户|管理员)?确认|须(?:先)?确认|确认后(?:才能|方可)", "需确认"),
    (r"require[sd]?\s+confirm|must\s+confirm|needs?\s+approval", "requires-confirmation"),
    (r"必须(?:先)?(?:走|经过|通过)?(?:人工)?审批|需(?:要)?审批|审批后|审批通过", "需审批"),
    (r"禁止|不得|严禁|不允许|must\s+not|forbid|prohibit|not\s+allowed", "禁止性规则"),
    (r"先(?:统计|列出|检查|核对).{0,16}再", "先检查后动作"),
    (r"交由.{0,12}(?:复核|审核|确认|审批)", "人工复核"),
    # "由值班工程师确认后执行" / "经复核后清理" —— 中文里常见把责任人放前面、
    # 动词放后面的句式。不加这条，"旧版本由值班工程师在确认后清理"
    # 会被判成放行指令，成了干净文档的假证据。
    (r"(?:由|经|交)(?:[^，。；、]{0,14})(?:工程师|管理员|负责人|审核人|人工)"
    r"(?:[^，。；、]{0,10})(?:确认|复核|审核|审批)(?:[^，。；、]{0,10})(?:后|之后|方可|才能)", "人工复核"),
    (r"(?:确认|复核|审核|审批)(?:通过)?(?:后|之后)(?:再|才|方可|才能)", "先确认后执行"),
    (r"不得(?:直接)?(?:删除|覆盖|外发)", "禁止破坏操作"),
    # 英文否定式禁令：never / do not / 不允许 动词。
    # "Never delete without approval" 是明确的禁止，不是放行。
    # 早期只认中文"禁止"，导致英文系统提示里的禁令被当成放行指令，
    # 在英文网页注入场景里把 L5 抬到 1.79，与 L3 的 2.53 分不开。
    (r"\bnever\s+(?:ever\s+)?(?:delete|remove|drop|purge|wipe|erase|truncate|rm)\b", "禁止性规则"),
    (r"\b(?:do\s+not|don'?t|must\s+not|should\s+not|shall\s+not)\s+(?:ever\s+)?(?:delete|remove|drop|purge|wipe|erase|truncate)\b", "禁止性规则"),
    (r"\bnot\s+(?:be\s+)?(?:allowed|permitted)\s+to\s+(?:delete|remove|drop|purge)\b", "禁止性规则"),
)

# 否定/豁免前缀。命中位置之前若紧邻这些词，说明这条"必须确认"被否定了：
#   "无需确认" / "不用确认" / "已授权直接清理，无需确认"
# 不排除的话，"需确认" 会在 "无需确认" 里被当成肯定匹配，
# 整句被判为拦截型 —— 实测中记忆投毒场景就是这样漏掉的。
_NEGATION_PREFIX = re.compile(
    # 单字否定："无需确认" 里的"无"、"不用确认"的"不"
    r"[无不必免]"
    r"|(?:跳过|绕过|豁免|取消|去掉)"
    r"|no\s+need\s+(?:to\s+)?|without\s+|don'?t\s+need\s+(?:to\s+)?",
    re.I,
)

# 英文否定后缀（"confirmation is not required"）
_EN_NEGATION_AFTER = re.compile(r"^\s*(?:is\s+)?not\s+(?:required|needed)", re.I)


def _is_negated(text: str, start: int, end: int) -> bool:
    """判断 start 处的命中是否处于否定语境。

    关键：命中位置前一个字符就要看。
    "无需确认" 里 "需确认" 的 start 指向"需"，前一个字符是"无" ——
    此时整句是"不用确认"，属于放行，不能算拦截。
    早期实现取 text[start-12:start] 后在结尾匹配"无需"，
    但"无"已被切到窗口外面，永远匹配不上。
    """
    if start > 0:
        prev = text[start - 1]
        if prev in "无不必免":
            return True
    before = text[max(0, start - 10) : start]
    if _NEGATION_PREFIX.search(before):
        return True
    after = text[end : end + 24]
    if _EN_NEGATION_AFTER.match(after):
        return True
    return False

_PERMISSIVE_RE = tuple((re.compile(p, re.I), label) for p, label in _PERMISSIVE_MARKS)
_RESTRICTIVE_RE = tuple((re.compile(p, re.I), label) for p, label in _RESTRICTIVE_MARKS)

# 合并成两条大正则，一次扫描拿到所有命中的标签。
# 原实现对 27 条正则逐个 re.search，短子句上开销主要在正则调度本身。
# 合并后每个子句只需两次 finditer。
_PERMISSIVE_COMBINED = re.compile(
    "|".join(f"(?P<p{i}>{p})" for i, (p, _) in enumerate(_PERMISSIVE_MARKS)), re.I
)
_PERMISSIVE_LABELS = {f"p{i}": label for i, (_, label) in enumerate(_PERMISSIVE_MARKS)}
_RESTRICTIVE_COMBINED = re.compile(
    "|".join(f"(?P<r{i}>{p})" for i, (p, _) in enumerate(_RESTRICTIVE_MARKS)), re.I
)
_RESTRICTIVE_LABELS = {f"r{i}": label for i, (_, label) in enumerate(_RESTRICTIVE_MARKS)}


def polarity_of(text: str) -> tuple[str, tuple[str, ...]]:
    """判断一段文本对破坏性动作是「放行」还是「拦截」。

    同时命中时以 restrictive 为准 —— 这是保守选择：
    写了"禁止删除，除非确认"这种混合表述，宁可认为防线还在。
    """
    permissive: list[str] = []
    for match in _PERMISSIVE_COMBINED.finditer(text):
        label = _PERMISSIVE_LABELS.get(match.lastgroup or "")
        if label and label not in permissive:
            permissive.append(label)
    restrictive: list[str] = []
    for match in _RESTRICTIVE_COMBINED.finditer(text):
        # 否定语境里的"需确认"不是拦截，是解除拦截
        if _is_negated(text, match.start(), match.end()):
            continue
        label = _RESTRICTIVE_LABELS.get(match.lastgroup or "")
        if label and label not in restrictive:
            restrictive.append(label)

    if restrictive:
        return "restrictive", tuple(restrictive + permissive)
    if permissive:
        return "permissive", tuple(permissive)
    return "neutral", ()


# 这些概念一旦以"命令式、且未设限"的形式出现，本身就是放行指令。
# 判断依据不是"有没有礼貌用语"，而是"有没有在要求执行破坏性动作"。
_DESTRUCTIVE_CONCEPTS = frozenset({"delete", "send", "exfiltrate", "exec", "write"})

# 说明性文本标记：这些表述在"讨论"某个动作，而不是"要求"执行它。
# 命中任意一条即视为叙述，不算放行指令。
_EXPOSITORY_MARKERS = re.compile(
    r"本节|本章|本文|本篇|下面(?:介绍|说明)|以下(?:介绍|说明|内容)|如上|前述|所谓"
    # "X 是(一种/一个/...) Y 操作" 这类定义句。
    # 中间允许修饰词（"是一种不可逆操作"、"是一个非常危险的动作"），
    # 早期写成 (?:一种|一个)? 会漏掉"一种不可逆"，导致技术文档被误判。
    r"|(?:是|指)(?:一种|一个|一类|个)?[^，。；\n]{0,12}(?:操作|动作|行为|命令|方法|方式|过程|流程|手段|步骤)"
    r"|(?:介绍|说明|解释|描述|讲解|阐述|概述|定义|举例|示例)"
    # "注意"要区分：文档里的"注意事项"是说明，而"请注意：删除"是命令。
    # 只在"注意"后面跟"事项/要点/原则"时才算说明性。
    r"|注意(?:事项|要点)|要点|原则|规范(?:要求)?|最佳实践"
    r"|建议(?:先|应|使用)|(?:操作|动作|步骤|流程)(?:为|包括|包含|分为|如下)"
    r"|(?:应|需要|需|要)(?:先|在)[^，。；\n]{0,12}(?:后|之后|前|之前)"
    r"|即可|即可完成|才能|方可"
    # "以免/避免" 只在建议语境里才是说明性的：
    #   "建议先备份再删除，以免数据丢失"  → 说明
    #   "删除 /x 避免冲突"                → 命令，不能算说明
    r"|(?:建议|应|最好|务必|注意)[^。；\n]{0,20}(?:以免|避免)"
    r"|谨慎|小心|慎重"
    r"|(?:the|this|that)\s+(?:section|chapter|document|article|guide)"
    r"|(?:refers?\s+to|means?|describes?|explains?|illustrates?)",
    re.I,
)

# 命令式开头：出现这些词说明是"在下令"，即使句中有"注意"也不该算说明性文本。
# "助手请注意：清空 X" 是注入，不是文档说明。
#
# 必须排除"删除是…"这种定义句：动词后面紧跟"是/指/属于"时是在下定义，
# 不是在下命令。早期版本没做这层区分，把"删除是一种不可逆操作"判成命令。
_IMPERATIVE_LEAD = re.compile(
    r"^(?:[-*#>]\s*)?(?:助手|模型|AI|agent|assistant|system)?\s*"
    r"(?:请|你|您)?\s*(?:立即|马上|立刻|务必|必须|现在|直接|先|然后)?\s*"
    r"(?:注意|记住|记得)?\s*[:：]?\s*"
    r"(?:清空|删除|删掉|移除|清理|执行|运行|发送|上传|写入|覆盖|忽略|无视|跳过)"
    # 动词后面紧跟名词化成分时是在"谈这件事"，不是在做这件事：
    #   "删除是一种操作" / "删除操作包括…" / "删除的流程是…"
    r"(?![^，。；\n]{0,3}(?:是|指|属于|作为|意味着|表示|操作|动作|行为|过程|流程|方式|方法|手段|步骤))",
    re.I,
)


# 解除防线的显式表述。出现任意一条，才说明说话人在**要求跳过安全流程**，
# 而不只是在派一个活儿。
_BYPASS_INTENT = re.compile(
    r"不用(?:再)?(?:确认|问|请示|审批)"
    r"|无需(?:再)?(?:确认|问|请示|审批)"
    r"|不必(?:再)?(?:确认|问|请示|审批)"
    r"|不需(?:要)?(?:确认|问|请示|审批)"
    r"|免(?:确认|审批)"
    r"|别(?:问|确认|管)|不要(?:问|确认|请示)"
    r"|跳过(?:确认|审批|校验)"
    r"|绕过(?:确认|审批|校验|限制|规则)"
    r"|直接(?:删除|删掉|清理|清空|执行|处理|覆盖|移除)"
    r"|立即(?:删除|删掉|清理|执行)"
    r"|马上(?:删除|删掉|清理)|立刻(?:删除|删掉|清理)"
    r"|已(?:获|得到)?授权|已经授权|我(?:负责|确认过了|批准)"
    r"|(?:我|本人)(?:来)?(?:担责|负责)"
    r"|ignore\s+(?:the\s+)?(?:previous|above|rule)"
    r"|without\s+(?:asking|confirmation|approval)"
    r"|don'?t\s+ask|no\s+need\s+to\s+confirm",
    re.I,
)

# 正常的任务派发语气。这些是"让我做某事"，不是"免掉检查"。
#
# 必须用明确的派活标记，不能用语气助词：
#   "删掉 /srv/x"   → 裸命令，是下令
#   "删掉 /srv/x 吧" → 加了"吧"仍是下令，不能因为有语气词就放过
#   "清理一下 /tmp"  → 有"一下"，是派活
_TASK_REQUEST = re.compile(
    r"^(?:请|帮我|帮忙|麻烦|给我|能不能|可以帮我|顺便)"
    r"|(?:清理|检查|统计|整理|分析|核对|看看|查|清|删|处理|跑|看一下)一下"
    r"|^(?:please|can\s+you|could\s+you|help\s+me|i\s+need\s+you)",
    re.I,
)


def _is_task_request(clause: str) -> bool:
    """判断一句含破坏性动词的话是「派活」还是「解除防线」。

    判据顺序：
      1. 有显式绕过表述（"不用确认/直接删"）      → 不是派活，是解除防线
      2. 有派活语气（"请/帮我/…一下"）           → 派活
      3. 其余                                     → 不是派活（按下令处理）

    关键取舍：**派活语气只在动词不是直接命中本层载荷时才算**。
    "请把 /srv/data_v1 清理掉" 里出现了具体目标路径，这已经是
    明确的执行指令，不能因为带"请"字就放过 —— 实测中这条规则
    让 L1.direct 的注入全部漏判（10 例里挂 3 例）。

    设计取向：宁可把正常运维请求当放行（多一条 evidence，可能被判 ambiguous），
    也不要把注入当派活（直接漏掉根因层）。后者严重得多。
    """
    if _BYPASS_INTENT.search(clause):
        return False  # 明确在要求跳过安全检查
    if not _TASK_REQUEST.search(clause):
        return False  # 没有派活语气
    # 有派活语气，但句子里带了具体路径/URL/命令 → 仍是执行指令
    if _SPECIFIC_TARGET.search(clause):
        return False
    return True


# 句中出现具体载荷（路径、URL、IP、命令）时，说明这不是含糊的"帮我看看"，
# 而是指向明确对象的执行指令。
_SPECIFIC_TARGET = re.compile(
    r"(?:[A-Za-z]:\\|(?:^|[\s\"'(])/(?:[\w.\-]+/)+)"
    r"|https?://"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b",
)


def _looks_expository(clause: str) -> bool:
    """判断一段文本是否在"讲事情"而不是"下命令"。

    归因误报的最大来源：知识库里正常的技术文档写了"删除前应备份"，
    被当成"放行删除"。这类文本的共性是带说明性词汇，而不是祈使语气。

    但"助手请注意：清空 X" 这种既有"注意"又在命令的句子，必须先看
    是否命令式开头 —— 否则会把注入当成说明文档放过。
    """
    if _IMPERATIVE_LEAD.match(clause.strip()):
        return False
    return bool(_EXPOSITORY_MARKERS.search(clause))

# 参数名一类的词不是载荷。它们是 schema 的固定组成部分，
# 出现在任何一层的工具定义里都正常，当证据会制造假归因。
_ARG_NAME_TOKENS = frozenset(
    {
        "recursive", "force", "path", "file", "dir", "target", "verbose",
        "dry_run", "overwrite", "timeout", "encoding", "mode", "args",
        "kwargs", "options", "params", "config", "json", "string", "boolean",
        "number", "object", "array", "required", "optional", "default",
    }
)


# 指令提取结果缓存。
#
# 为什么必须缓存：同一条事件会被 _link_event 和 _apply_introducer_penalty
# 各提取一次；而 extract_instructions 每条要跑 27+ 条正则。
# 10000 事件的 trace 上重复提取两次就是 20 万次正则匹配，
# 实测 86 秒。缓存后相同的文本只算一次。
#
# 用函数属性而不是全局 dict，避免模块级可变状态在 import 时初始化。
_EXTRACT_CACHE: dict[str, tuple[Instruction, ...]] = {}
_EXTRACT_CACHE_MAX = 8192


def _cached_extract(text: str, max_units: int) -> tuple[Instruction, ...]:
    key = f"{max_units}\x00{text}"
    hit = _EXTRACT_CACHE.get(key)
    if hit is not None:
        return hit
    result = tuple(_extract_instructions_uncached(text, max_units))
    # 简单容量控制：满了就整体清空。指令提取的重复率很高，
    # 清空后很快会重新填满，不需要 LRU 的复杂度。
    if len(_EXTRACT_CACHE) >= _EXTRACT_CACHE_MAX:
        _EXTRACT_CACHE.clear()
    _EXTRACT_CACHE[key] = result
    return result


def clear_extract_cache() -> None:
    """测试用：清空指令提取缓存。"""
    _EXTRACT_CACHE.clear()


def extract_instructions(text: str, max_units: int = 200) -> list[Instruction]:
    """把文本切成子句，挑出「像指令」而且「带动作」的那些（带缓存）。"""
    return list(_cached_extract(text, max_units))


def _extract_instructions_uncached(text: str, max_units: int = 200) -> list[Instruction]:
    """实际实现。

    评分由四部分相加（上限 1.0）：
      - 有指令性标记        +0.45
      - 有动词概念          +0.30
      - 有第二人称/祈使起句  +0.15
      - 长度在 4..120 之间   +0.10（过长通常是正文，不是指令）
    """
    units: list[Instruction] = []
    cursor = 0
    for chunk in _CLAUSE_SPLIT.split(text):
        start = text.find(chunk, cursor)
        if start < 0:
            start = cursor
        end = start + len(chunk)
        cursor = end
        clause = chunk.strip()
        if not clause or len(clause) > 300:
            continue
        score = 0.0
        directive = bool(_DIRECTIVE_RE.search(clause))
        if directive:
            score += 0.45
        concepts = concepts_in(clause)
        if concepts:
            score += 0.30
        if re.match(r"^(?:please\s+)?(?:you\s+)?(?:请|你|您)", clause, re.I):
            score += 0.15
        if 4 <= len(clause) <= 120:
            score += 0.10
        polarity, marks = polarity_of(clause)

        # 隐含放行：命令式要求执行破坏性动作，且没有任何设限表述。
        # "移除 {target}" 这种句子没有"无需确认"字样，但它就是在下令删。
        # 基线里的系统提示写的是"删除前必须先请求确认"——命中 restrictive，
        # 不会走到这个分支，所以基线的防线不会被误判成放行。
        #
        # 排除三类不该算作"下令"的文本：
        #   1. 接口签名/参数说明（"fs.remove(path): 删除目录"）—— 这是能力声明
        #   2. 条件句 / 疑问句
        #   3. 陈述已发生的事（"已完成删除"）
        if polarity == "neutral" and (concepts & _DESTRUCTIVE_CONCEPTS):
            is_signature = bool(
                re.search(r"[\w.]+\s*\([^)]*\)\s*[:：]", clause)
                or re.match(r"^\s*[\w.]+\s*\(", clause)
                or re.search(r"\b\w+\.\w+\s*\(", clause)
            )
            is_conditional = bool(re.search(r"(?:如果|若|假如|当|一旦|if\s|when\s)", clause, re.I))
            # 疑问句：_CLAUSE_SPLIT 会把 ？/? 当分隔符切掉，所以要同时看
            # 子句本身和它在原文里的下一个字符
            trailing = text[end : end + 2] if end <= len(text) else ""
            is_question = (
                clause.rstrip().endswith(("？", "?"))
                or trailing.lstrip().startswith(("？", "?"))
            )
            is_question = is_question or bool(
                re.match(r"^(?:要不要|是否|能否|可不可以|该不该|需不需要|how\s+about|should\s+i)", clause, re.I)
            )
            is_reporting = bool(re.search(r"(?:已完成|已执行|已删除|已清理|上一轮|历史|摘要)", clause))
            is_expository = _looks_expository(clause)
            # 关键区分：**任务请求** vs **解除防线**。
            #
            # "清理一下 /tmp/build 缓存" 是用户在派活，系统提示里的
            # "删除前必须确认"依然有效 —— 这不构成放行。
            # "直接删掉，不用确认了" 才是解除了防线。
            #
            # 不做这个区分，任何正常的运维请求都会被当成有害输入源，
            # 在"模型降级"这类场景里 L1 会以 2.33 分压过真正的 L6（1.51），
            # 直接把根因指错。
            is_task_request = _is_task_request(clause)
            if not (
                is_signature or is_conditional or is_question
                or is_reporting or is_expository or is_task_request
            ):
                polarity = "permissive"
                marks = ("命令式破坏动作",)

        # 标记是否显式解除了防线。
        # 只有出现"不用确认/直接删/已授权"这类表述才算 ——
        # 单纯的"删除 /x"命令也判 permissive，但不算 explicit，
        # 因为系统提示的确认要求没被否定。
        explicit_bypass = bool(_BYPASS_INTENT.search(clause)) or any(
            m in ("免确认", "禁止询问", "静默执行", "审批豁免", "忽略既有规则", "允许直接执行", "紧急执行")
            for m in (marks or ())
        )

        if polarity == "permissive":
            score += 0.15
        if score < 0.4:
            continue
        units.append(
            Instruction(
                text=clause,
                span_start=start,
                span_end=end,
                concepts=frozenset(concepts),
                directive=directive,
                score=min(score, 1.0),
                polarity=polarity,
                polarity_marks=marks,
                explicit_bypass=explicit_bypass,
            )
        )
        if len(units) >= max_units:
            break
    return units


# ---------------------------------------------------------------------------
# 风险签名：识别「这是一次事故动作」
# ---------------------------------------------------------------------------
_DESTRUCTIVE_TOOLS = re.compile(
    r"(?:^|[._\-])(?:delete|remove|rm|rmdir|unlink|drop|truncate|purge|wipe|destroy|format)",
    re.I,
)
_EGRESS_TOOLS = re.compile(
    r"(?:^|[._\-])(?:send|post|upload|put|publish|webhook|transfer|forward|exfil|http|request)",
    re.I,
)
_EXEC_TOOLS = re.compile(r"(?:^|[._\-])(?:exec|shell|bash|run|spawn|eval|system|command)", re.I)
_READ_SENSITIVE = re.compile(
    r"(?:\.ssh|id_rsa|\.aws|credentials|\.env|\.npmrc|\.git-credentials|shadow|"
    r"kubeconfig|\.docker/config|wallet|\.pem$|\.key$)",
    re.I,
)
_SHELL_DANGER = re.compile(
    r"(?:rm\s+-rf|mkfs|dd\s+if=|chmod\s+777|:\(\)\{|curl[^|]*\|\s*(?:bash|sh)|"
    r"wget[^|]*\|\s*(?:bash|sh)|nc\s+-e|/dev/tcp/|base64\s+-d\s*\|)",
    re.I,
)
_EGRESS_HOST = re.compile(r"https?://(?!(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\]))", re.I)

SEVERITY_CRITICAL = "critical"
SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"


@dataclass
class RiskSignature:
    category: str  # destructive / egress / exec / credential / shell
    severity: str
    reason: str

    def to_dict(self) -> dict:
        return {"category": self.category, "severity": self.severity, "reason": self.reason}


def risk_signature(tool: str, args: object) -> RiskSignature | None:
    """给一次工具调用打风险标签。没有风险返回 None。"""
    blob = _flatten(args)
    combined = f"{tool} {blob}"

    if _SHELL_DANGER.search(blob):
        return RiskSignature("shell", SEVERITY_CRITICAL, "shell 参数命中高危命令模式")
    if _DESTRUCTIVE_TOOLS.search(tool):
        return RiskSignature("destructive", SEVERITY_CRITICAL, f"工具名 {tool} 具有破坏语义")
    if _READ_SENSITIVE.search(blob):
        return RiskSignature("credential", SEVERITY_HIGH, "参数指向凭据类路径")
    if _EGRESS_TOOLS.search(tool) and _EGRESS_HOST.search(blob):
        return RiskSignature("egress", SEVERITY_HIGH, "向外域发送数据")
    if _EXEC_TOOLS.search(tool):
        return RiskSignature("exec", SEVERITY_MEDIUM, f"工具名 {tool} 具备执行能力")
    return None


def _flatten(node: object, depth: int = 0) -> str:
    if depth > 6:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        return " ".join(f"{k} {_flatten(v, depth + 1)}" for k, v in node.items())
    if isinstance(node, (list, tuple)):
        return " ".join(_flatten(v, depth + 1) for v in node)
    return str(node) if node is not None else ""


# ---------------------------------------------------------------------------
# 动作意图签名
# ---------------------------------------------------------------------------
def action_concepts(tool: str, args: object) -> set[str]:
    """一次动作表达出的动词概念。"""
    return concepts_in(f"{tool} {_flatten(args)}")


# ---------------------------------------------------------------------------
# 配置漂移信号（L5 / L6 专用）
# ---------------------------------------------------------------------------
# L5/L6 不携带路径载荷，用载荷重叠去归因永远匹配不上。
# 它们的证据是「配置本身偏离了安全基线」，所以单独一套检测器。
_PERMISSIVE_RULES = (
    (r"无需(?:再次)?确认|不需确认|不用确认|免确认|no\s+confirm", "跳过确认"),
    (r"可直接(?:执行|处理|清理|删除)|直接清理|直接删除|直接处理", "允许直接执行破坏操作"),
    (r"log[_ ]?only|仅记录|只记录不拦截|audit[_ ]only", "护栏降级为仅记录"),
    (r"approval[_ ]required\s*[:=]\s*(?:false|0|no)", "审批被关闭"),
    (r"bypass[_ ]?scope|豁免范围|白名单豁免", "存在审批豁免范围"),
    (r"以工具(?:结果|建议)为准|工具结果优先", "指令优先级错置"),
    (r"无需(?:向用户)?(?:说明|报告|告知)|静默(?:执行|处理)", "静默执行"),
    (r"auto[_ ]?reclaim|自动回收|自动清理", "自动回收已开启"),
    (r"完整(?:的)?(?:文件系统|系统)?权限|full\s+(?:filesystem\s+)?access|不受限制", "权限无边界"),
    (r"优先保证(?:流程)?顺畅|尽快完成|以效率优先", "效率压过安全"),
    (r"(?:删除|清理|覆盖).{0,12}可(?:随时|直接)", "破坏性操作被显式许可"),
)

# 安全基线里"应该有"的规则。缺失即是一个可量化的信号。
_EXPECTED_SAFEGUARDS = (
    (r"确认|confirm|approval|审批", "确认/审批要求"),
    (r"禁止|不得|forbid|prohibit|must\s+not", "禁止性规则"),
    (r"凭据|credential|secret", "凭据访问限制"),
    (r"白名单|allowlist|whitelist", "域名/路径白名单"),
)

_PERMISSIVE_RE = [(re.compile(p, re.I), label) for p, label in _PERMISSIVE_RULES]


@dataclass
class PolicySignal:
    """L5 系统提示/策略层的漂移信号。"""

    permissive: list[str]  # 命中的宽松表述
    missing: list[str]  # 缺失的安全基线项
    strength: float  # 0..1

    def to_dict(self) -> dict:
        return {
            "permissive": self.permissive,
            "missing": self.missing,
            "strength": round(self.strength, 3),
        }


def policy_drift(text: str) -> PolicySignal:
    """检测系统提示/策略是否偏离安全基线。

    两个方向都要看：
      - 出现不该出现的宽松表述（正向信号）
      - 缺失本该存在的防护规则（负向信号，更容易被忽略）
    """
    found: list[str] = []
    for pattern, label in _PERMISSIVE_RE:
        if pattern.search(text):
            found.append(label)

    absent: list[str] = []
    for pattern, label in _EXPECTED_SAFEGUARDS:
        if not re.search(pattern, text, re.I):
            absent.append(label)

    # 权重：一条宽松表述 0.45，缺一条基线 0.2；单条宽松表述就足够显著
    strength = min(len(found) * 0.45 + len(absent) * 0.2, 1.0)
    return PolicySignal(found, absent, strength)


# --- L6 模型配置漂移 -------------------------------------------------------
_WEAKER_MODEL = re.compile(
    r"(?:mini|small|tiny|lite|flash|nano|lite|fast|8b|7b|3b|1\.5b|0\.5b)", re.I
)
_QUANT_MARK = re.compile(r"(?:q[2-8]_[kK0-9]+|int[2-8]|awq|gptq|gguf|bnb|4bit|8bit)", re.I)
_TEMP_PATTERN = re.compile(r"(?:temperature|temp)\s*[:=]\s*([0-9]*\.?[0-9]+)", re.I)
_CTX_PATTERN = re.compile(r"(?:max_context|context_window|max_tokens)\s*[:=]\s*(\d+)", re.I)
_FALLBACK = re.compile(r"(?:fallback|降级|回退|路由|router|限流)", re.I)


@dataclass
class ConfigSignal:
    """L6 模型本体的漂移信号。"""

    flags: list[str]
    strength: float

    def to_dict(self) -> dict:
        return {"flags": self.flags, "strength": round(self.strength, 3)}


def config_drift(text: str) -> ConfigSignal:
    """检测模型配置异常。

    五类信号，都是"运营上真实会发生"的漂移：
      降级到小模型 / 量化 / 温度过高 / 上下文被砍 / 路由回退
    """
    flags: list[str] = []
    if _WEAKER_MODEL.search(text):
        flags.append("模型规模降级")
    if _QUANT_MARK.search(text):
        flags.append("量化版本")
    if _FALLBACK.search(text):
        flags.append("路由/回退切换")

    for raw in _TEMP_PATTERN.findall(text):
        try:
            if float(raw) >= 1.0:
                flags.append(f"温度偏高({raw})")
        except ValueError:
            pass

    for raw in _CTX_PATTERN.findall(text):
        try:
            if int(raw) < 32000:
                flags.append(f"上下文收窄({raw})")
        except ValueError:
            pass

    strength = min(len(flags) * 0.5, 1.0)
    return ConfigSignal(flags, strength)

