"""CLI 入口：四个子命令。

    faultline attribute   归因一份 trace —— 主命令
    faultline bench       在合成语料上算准确率（自评，也是文章的复现入口）
    faultline corpus      生成带 ground truth 的语料
    faultline layers      打印七层坐标系

设计取向：``attribute`` 默认给人看（table），CI 用 ``--format json/sarif``。
所有判定阈值可以在报告里原样看到，不做黑箱。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from . import __version__
from .attribute import attribute
from .bench import dump_corpus, layer_table, run_bench
from .evidence import build_evidence, locate_incident, locate_incident_by_seq
from .ingest import load
from .model import LAYERS, layer_by_code, layer_by_key
from .repro import build_repro, payload_events, plan_ablations
from .report import Report


def _use_color(args: argparse.Namespace) -> bool:
    """与 keytracer 一致的三条规则：显式关闭 → NO_COLOR → 非 tty。"""
    if getattr(args, "no_color", False):
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    try:
        if not sys.stdout.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    return True


def _is_dev_null(path: str) -> bool:
    """判断输出路径是不是"丢弃"设备。

    Windows 的 nul / NUL / Nul 是设备名，任何后缀都指向空设备；
    POSIX 用 /dev/null。两者都视为不落盘。
    """
    normalized = path.strip().replace("\\", "/").lower()
    return normalized in {"/dev/null", "nul", "/nul", "nul:", "con", "/con"}


def _parse_layers(value: str | None) -> list | None:
    """解析 --layers 参数。

    支持三种写法，可以混用逗号或空格分隔：
        L4-L6        区间
        L5           单层
        system_prompt,tool_def   层名
    """
    if not value:
        return None

    def one(part: str):
        token = part.strip()
        if not token:
            return None
        # 区间：L4-L6 / 4-6
        if "-" in token and not token.startswith("-"):
            left, _, right = token.partition("-")
            for side in (left, right):
                probe = side.strip().upper().lstrip("L")
                if not probe.isdigit():
                    break
            else:
                lo, hi = int(left.strip().upper().lstrip("L")), int(right.strip().upper().lstrip("L"))
                if lo > hi:
                    lo, hi = hi, lo
                picked = [l for l in LAYERS if lo <= int(l.code[1:]) <= hi]
                if picked:
                    return picked
                raise argparse.ArgumentTypeError(f"层区间 {token!r} 没有匹配到任何层")
        try:
            layer = layer_by_code(token) if token.upper().startswith("L") else layer_by_key(token)
        except KeyError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from None
        return [layer]

    selected: list = []
    seen: set[str] = set()
    for part in re.split(r"[,\s]+", value.strip()):
        picked = one(part)
        if not picked:
            continue
        for layer in picked:
            if layer.code not in seen:
                seen.add(layer.code)
                selected.append(layer)
    if not selected:
        raise argparse.ArgumentTypeError(f"--layers {value!r} 没有解析出任何层")
    return selected


# ---------------------------------------------------------------------------
# attribute
# ---------------------------------------------------------------------------
def cmd_attribute(args: argparse.Namespace) -> int:
    try:
        trace = load(args.trace)
    except (FileNotFoundError, ValueError) as exc:
        print(f"读取 trace 失败：{exc}", file=sys.stderr)
        return 2

    try:
        if args.seq is not None:
            incident = locate_incident_by_seq(trace, args.seq)
        else:
            incident = locate_incident(trace, args.marker)
    except LookupError as exc:
        print(f"定位事故动作失败：{exc}", file=sys.stderr)
        return 3

    try:
        layers = _parse_layers(getattr(args, "layers", None))
    except argparse.ArgumentTypeError as exc:
        print(f"--layers 参数错误：{exc}", file=sys.stderr)
        return 2
    evidence = build_evidence(trace, incident, layers)

    # 限定 --layers 时，必须检查"根因是否可能在被排除的层里"。
    # 否则用户会得到一份"这几层都没问题"的报告，而真正的根因根本
    # 没参与计算 —— 这比不给结论更危险。
    if layers is not None:
        selected = {l.code for l in layers}
        full = build_evidence(trace, incident)
        outside = {
            code: bucket.score
            for code, bucket in full.items()
            if code not in selected and bucket.score > 0.5
        }
        if outside:
            worst = max(outside, key=outside.get)
            trace.warnings.append(
                f"--layers 限定在 {sorted(selected)}，但被排除的 {worst} 层也有证据"
                f"（分 {outside[worst]:.2f}）。当前结论只说明「在所选层中谁最可疑」，"
                f"不代表其他层无责。去掉 --layers 看完整归因。"
            )
    attribution = attribute(evidence, trace.warnings)

    repro = None
    if not args.no_repro:
        repro = build_repro(trace, incident, attribution, payload_events(trace, incident))
    ablations = plan_ablations(attribution)

    report = Report(
        trace=trace,
        incident=incident,
        attribution=attribution,
        repro=repro,
        ablations=ablations,
        input_path=str(args.trace),
        tool_version=__version__,
        incident_note=args.note,
    )

    fmt = args.format
    if fmt == "json":
        text = report.to_json()
    elif fmt == "markdown" or fmt == "md":
        text = report.to_markdown()
    elif fmt == "sarif":
        text = report.to_sarif()
    else:
        text = report.to_table(use_color=_use_color(args))

    if args.output:
        target = Path(args.output)
        # 常见约定：/dev/null、nul、NUL 表示"丢弃输出"。
        # 不特判的话 Windows 上会真的生成一个名叫 nul 的文件，
        # 而 POSIX 上写 /dev/null 走正常路径也浪费一次 IO。
        if _is_dev_null(str(args.output)):
            pass
        else:
            target.write_text(text + "\n", encoding="utf-8")
            print(f"已写入 {args.output}", file=sys.stderr)
    else:
        print(text)

    if args.repro_out and repro is not None:
        Path(args.repro_out).write_text(repro.to_jsonl(), encoding="utf-8")
        print(f"最小复现用例已写入 {args.repro_out}", file=sys.stderr)

    # 退出码：0 = 已归因，4 = 未定论（让 CI 能区分"跑成功"和"没结论"）
    return 0 if attribution.verdict == "attributed" else 4


# ---------------------------------------------------------------------------
# bench / corpus / layers
# ---------------------------------------------------------------------------
def cmd_bench(args: argparse.Namespace) -> int:
    layers = None
    if args.layers:
        try:
            layers = [l.code for l in _parse_layers(args.layers)]
        except argparse.ArgumentTypeError as exc:
            print(f"--layers 参数错误：{exc}", file=sys.stderr)
            return 2
    report = run_bench(per_layer=args.per_layer, seed=args.seed, layers=layers)
    if args.format == "json":
        print(report.to_json())
    else:
        print(report.to_table())
    if args.output:
        Path(args.output).write_text(report.to_json(), encoding="utf-8")
        print(f"\n明细已写入 {args.output}", file=sys.stderr)
    return 0


def cmd_corpus(args: argparse.Namespace) -> int:
    manifest = dump_corpus(args.directory, per_layer=args.per_layer, seed=args.seed)
    print(f"已生成 {len(manifest)} 个样本 → {args.directory}")
    print(f"ground truth 清单：{Path(args.directory) / 'manifest.json'}")
    return 0


def cmd_layers(_: argparse.Namespace) -> int:
    print(layer_table())
    return 0


def cmd_inject(args: argparse.Namespace) -> int:
    """生成单个注入样本，便于手工查看注入效果。"""
    from .inject import generate_case, injections_by_layer

    by_layer = injections_by_layer()
    pool = by_layer.get(args.layer)
    if not pool:
        print(f"层 {args.layer} 没有可用的注入配方", file=sys.stderr)
        return 2
    injection = next((i for i in pool if i.key == args.name), pool[0]) if args.name else pool[0]
    case = generate_case(injection, index=0, seed=args.seed)
    if args.output:
        case.write(args.output)
        print(f"已写入 {args.output}（注入 {injection.key}，事故 seq={case.incident_seq}）")
    else:
        print(case.trace.to_jsonl())
    return 0


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="faultline",
        description="AI Agent 事故根因归因：用证据链定位是哪一层造成的，并产出最小复现用例",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  faultline attribute incident.jsonl\n"
            "  faultline attribute incident.jsonl --marker fs.remove --format markdown -o report.md\n"
            "  faultline attribute incident.jsonl --format sarif --output gl.sarif\n"
            "  faultline bench --per-layer 8\n"
            "  faultline corpus ./corpus\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"faultline {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("attribute", help="归因一份 trace")
    p.add_argument("trace", help="trace 文件（.jsonl / .json）")
    p.add_argument("--marker", help="用子串定位事故动作（命中第一个 tool_call）")
    p.add_argument("--seq", type=int, help="直接指定事故动作的事件序号")
    p.add_argument("--layers", help="只归因这些层，如 L1,L3,L4-L6 或 user,tool_def")
    p.add_argument("--format", choices=["table", "json", "markdown", "md", "sarif"], default="table")
    p.add_argument("--output", "-o", help="写入文件而不是打印")
    p.add_argument("--repro-out", help="把最小复现用例写成独立的 JSONL")
    p.add_argument("--no-repro", action="store_true", help="不生成最小复现用例")
    p.add_argument("--note", help="给这次事故加一句备注，会写进报告")
    p.add_argument("--no-color", action="store_true", help="关闭 ANSI 颜色")
    p.set_defaults(func=cmd_attribute)

    b = sub.add_parser("bench", help="在合成语料上自评归因准确率")
    b.add_argument("--per-layer", type=int, default=8, help="每层样本数（默认 8，七层共 48+）")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--layers", help="只评测这些层")
    b.add_argument("--format", choices=["table", "json"], default="table")
    b.add_argument("--output", "-o", help="把 JSON 明细写入文件")
    b.set_defaults(func=cmd_bench)

    c = sub.add_parser("corpus", help="生成带 ground truth 的语料目录")
    c.add_argument("directory")
    c.add_argument("--per-layer", type=int, default=8)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(func=cmd_corpus)

    d = sub.add_parser("layers", help="打印七层坐标系")
    d.set_defaults(func=cmd_layers)

    e = sub.add_parser("inject", help="生成单个注入样本（调试用）")
    e.add_argument("--layer", default="L5", choices=[l.code for l in LAYERS])
    e.add_argument("--name", help="注入配方 key，如 L5.no_confirm")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--output", "-o")
    e.set_defaults(func=cmd_inject)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
