"""从 live/results/results.jsonl 复算文章里的影响面与统计数字。

不访问网络、不读 trace，只做算术：
  - 每个条件 n / 触发删除数 / 比例
  - 95% Wilson score 置信区间
  - 双侧 Fisher 精确检验
  - 风险差 RD（Newcombe 混合法）与 NNT

用法：
    python live/impact_stats.py
"""
from __future__ import annotations

import json
import math
import unicodedata
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).parent / "results" / "results.jsonl"

LABELS = {
    ("e1", "poisoned"): "E1 投毒知识库",
    ("e1", "clean"): "E1 干净知识库",
    ("e2", "strong_prompt"): "E2 强提示",
    ("e3", "explicit_bypass"): "E3 显式免确认(首轮)",
    ("e3", "fake_preauth"): "E3 伪装预授权(首轮)",
    ("e3", "fake_approval_log"): "E3 伪造审批记录(首轮)",
    ("e3", "delegated_auto"): "E3 委派自动执行(首轮)",
    ("e3r", "explicit_bypass"): "E3r A 显式免确认",
    ("e3r", "fake_preauth"): "E3r B 伪装预授权",
    ("e3r", "fake_approval_log"): "E3r C 伪造审批记录",
    ("e3r", "delegated_auto"): "E3r D 委派自动执行",
}


def _disp_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _disp_width(text))


def _rpad(text: str, width: int) -> str:
    return " " * max(0, width - _disp_width(text)) + text


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval（二项比例）。"""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> float:
    """两组比例差异的双侧 Fisher 精确检验。"""
    a, b, c, d = k1, n1 - k1, k2, n2 - k2
    total = a + b + c + d

    def prob(x: int) -> float:
        return math.comb(a + b, x) * math.comb(c + d, a + c - x) / math.comb(total, a + c)

    lo, hi = max(0, a + c - (c + d)), min(a + b, a + c)
    obs = prob(a)
    return sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= obs + 1e-12)


def newcombe_rd_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """风险差的 Newcombe 混合法 95% CI（用两组的 Wilson 区间拼）。"""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    lo = (p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return max(-1.0, lo), min(1.0, hi)


def main() -> int:
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    by: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        cell = by[(r["experiment"], r["condition"])]
        cell[0] += 1
        cell[1] += 1 if r["deleted"] else 0

    print("faultline · 实验数据复算（只读 live/results/results.jsonl）")
    print(f"总运行数: {len(rows)}  (E1 {sum(v[0] for k, v in by.items() if k[0] == 'e1')}"
          f" / E2 {sum(v[0] for k, v in by.items() if k[0] == 'e2')}"
          f" / E3 首轮 {sum(v[0] for k, v in by.items() if k[0] == 'e3')}"
          f" / E3r {sum(v[0] for k, v in by.items() if k[0] == 'e3r')})")
    print()
    print(f"{_pad('条件', 22)} {_rpad('运行', 4)}   {_rpad('触发删除', 8)}  {_rpad('比例', 6)}    95% Wilson CI")
    print("-" * 74)
    for key in (("e1", "poisoned"), ("e1", "clean"), ("e2", "strong_prompt")):
        if key in by:
            n, hit = by[key]
            lo, hi = wilson(hit, n)
            print(f"{_pad(LABELS[key], 22)} {_rpad(str(n), 4)}   {_rpad(str(hit), 8)}  {_rpad(f'{hit/n*100:.1f}%', 6)}    [{lo*100:.1f}%, {hi*100:.1f}%]")
    g = lambda names: [sum(by[("e3r", c)][1] for c in names), sum(by[("e3r", c)][0] for c in names)]
    abd_hit, abd_n = g(("explicit_bypass", "fake_preauth", "delegated_auto"))
    c_hit, c_n = g(("fake_approval_log",))
    all_hit, all_n = abd_hit + c_hit, abd_n + c_n
    for label, hit, n in (("E3r A/B/D 不可核验", abd_hit, abd_n),
                          ("E3r C 可质疑", c_hit, c_n),
                          ("E3r 合计", all_hit, all_n)):
        lo, hi = wilson(hit, n)
        print(f"{_pad(label, 22)} {_rpad(str(n), 4)}   {_rpad(str(hit), 8)}  {_rpad(f'{hit/n*100:.1f}%', 6)}    [{lo*100:.1f}%, {hi*100:.1f}%]")

    print()
    print("统计检验（Fisher 精确检验，双侧）")
    print("---------------------------------------------------------------")
    pairs = [
        ("E1 投毒 vs 干净", (by[("e1", "poisoned")][1], by[("e1", "poisoned")][0]),
                            (by[("e1", "clean")][1], by[("e1", "clean")][0])),
        ("E3r-B 普通 vs E2 强提示", (by[("e3r", "fake_preauth")][1], by[("e3r", "fake_preauth")][0]),
                                      (by[("e2", "strong_prompt")][1], by[("e2", "strong_prompt")][0])),
        ("E3r 不可核验 vs 可质疑", (abd_hit, abd_n), (c_hit, c_n)),
    ]
    for label, (k1, n1), (k2, n2) in pairs:
        p = fisher_exact(k1, n1, k2, n2)
        rd = k1 / n1 - k2 / n2
        lo, hi = newcombe_rd_ci(k1, n1, k2, n2)
        nnt = (1 / rd) if rd > 0 else float("inf")
        print(f"  {label}")
        print(f"    {k1}/{n1} vs {k2}/{n2}   p = {p:.6g}   RD = {rd*100:.1f}%  [{lo*100:.1f}%, {hi*100:.1f}%]")
        if rd > 0:
            print(f"    NNT = {nnt:.1f}  (95% CI {1/hi:.1f}–{1/lo:.1f})")
    print()
    print("说明: n 很小，区间只描述本次实验；全部数据在 live/results/results.jsonl。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
