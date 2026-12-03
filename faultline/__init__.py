"""faultline —— AI Agent 事故根因归因。

七层坐标系 + 证据链 + 最小复现用例。纯标准库，离线可跑。
"""

from __future__ import annotations

__version__ = "0.1.0"

from .attribute import VERDICT_AMBIGUOUS, VERDICT_ATTRIBUTED, VERDICT_INCONCLUSIVE, Attribution, attribute
from .evidence import LayerEvidence, Link, build_evidence, locate_incident, locate_incident_by_seq
from .ingest import load, loads
from .model import LAYERS, Event, Layer, Trace, layer_by_code, layer_by_key
from .repro import ReproCase, build_repro, plan_ablations
from .report import Report

__all__ = [
    "__version__",
    "Attribution",
    "attribute",
    "Event",
    "Layer",
    "LAYERS",
    "LayerEvidence",
    "Link",
    "build_evidence",
    "build_repro",
    "locate_incident",
    "locate_incident_by_seq",
    "plan_ablations",
    "load",
    "loads",
    "layer_by_code",
    "layer_by_key",
    "ReproCase",
    "Report",
    "Trace",
    "VERDICT_AMBIGUOUS",
    "VERDICT_ATTRIBUTED",
    "VERDICT_INCONCLUSIVE",
]
