#!/usr/bin/env python3
"""Trace Module Analyzer — Correlation-based GPU kernel classification.

Uses nn.Module hierarchy from PyTorch traces to automatically classify GPU
kernels by module, eliminating the need for hardcoded regex patterns.

Supports two trace modes:
  - Full mode: kernel events present (diffusion traces) — correlates via cuda_runtime
  - CPU-only mode: no kernel events (LLM traces) — uses cpu_op time containment

Pipeline:
  ModuleTreeBuilder     — Parse python_function events into an nn.Module hierarchy tree.
  KernelCorrelator      — Map GPU kernels to modules via cuda_runtime correlation IDs.
  CudaGraphCorrelator   — Handle CUDA-graph-replayed kernels by mapping them to
                           synthetic layer modules.
  CpuOpCorrelator       — Map cpu_ops to modules via timestamp containment (CPU-only mode).
  ModuleAggregator      — Roll up per-module statistics (time, counts, breakdowns).
  PhaseDetector         — Detect prefill vs decode phases in LLM traces.
  ReportGenerator       — Produce console summaries and Excel reports.
  TraceModuleAnalyzer   — Top-level orchestrator that chains all the above.

PhaseDetector (prefill vs decode):
  Three-tier approach — use explicit function-call markers when available,
  fall back to CUDA graph replay detection, then to keyword heuristics.

  1. Phase markers: During trace loading, scan python_function events for
     SGLang's ModelRunner dispatch functions:
       - "model_runner.py(...): forward_extend"  → prefill (duration span)
       - "model_runner.py(...): forward_decode"  → decode  (duration span)
     Each marker records (start_ts, end_ts, phase, tid, pid).

     NOTE: We do NOT use forward_batch_info "is_extend"/"is_decode" events.
     Those are boolean property checks on ForwardMode that fire during both
     prefill and decode paths (e.g. inside init_new, attention backend init),
     making them unreliable as phase indicators.

  2. Tagging modules: For each module node, check whether it falls within
     any forward_extend or forward_decode time span. Children inherit their
     parent's phase since a single forward pass is entirely prefill or decode.

  3. CUDA graph replay: CudaGraphReplay roots are always decode (hardcoded
     at construction time in CudaGraphReplayHandler).

  4. Fallback (no markers): If the trace has no model_runner markers
     (e.g. non-SGLang traces), scan each module's cpu_op event names and
     majority-vote on "prefill"/"extend" vs "decode" keywords.

  5. Propagation: _propagate_phase pushes assigned phases down to any untagged
     child nodes, ensuring every node in the tree has a phase label.

Agent mode (no nn.Module, SGLang speculative decode / AgentX):
  gpu_user_annotation spans named
    draft → step[TARGET_VERIFY bs=N] → draft_extend
  become synthetic roots Draft / TargetVerify / DraftExtend / Extend.
  Auto-detected when those annotations exist and nn.Module events are missing,
  or forced with --mode agent.  Isolate the target model with
    --phase-index target_verify
  Isolate long-context extend (step[EXTEND toks=N]) with
    --phase-index extend
"""

import argparse
import bisect
import csv
import gzip
import json
import logging
import math
import operator
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

try:
    from fix_rocm_trace_flow import fix_trace as _rocm_fix_trace
    _HAS_ROCM_FIX = True
except ImportError:
    _HAS_ROCM_FIX = False

# Maximum data rows per Excel tab (excluding header).  Keeps file size
# manageable for large traces (e.g. DeepSeek with 24K+ decoder instances).
MAX_ROWS_PER_TAB = 1000

# SGLang speculative-decoding GPU annotations.  One decode step is typically
#   draft → step[TARGET_VERIFY bs=N] → draft_extend
# Mixed AgentX windows also emit step[EXTEND bs=N toks=Q] (long-context
# extend / chunked prefill) and occasional sglang.vlm.language_model_prefill.
# Those spans overlap the tail of the next draft_extend; kernels must be
# assigned by kind priority so fmha_fwd_hd256 stays on EXTEND.
AGENT_CYCLE_KINDS = ("draft", "target_verify", "draft_extend")
AGENT_PASS_KINDS = AGENT_CYCLE_KINDS + ("extend", "prefill")
_AGENT_KIND_ALIASES = {
    "draft": "draft",
    "target_verify": "target_verify",
    "targetverify": "target_verify",
    "target": "target_verify",
    "verify": "target_verify",
    "draft_extend": "draft_extend",
    "draftextend": "draft_extend",
    "step_extend": "extend",
    "stepextend": "extend",
}
_AGENT_ROOT_TYPES = {
    "draft": "Draft",
    "target_verify": "TargetVerify",
    "draft_extend": "DraftExtend",
    "extend": "Extend",
    "prefill": "Prefill",
}
_AGENT_PHASE_LABEL = {
    "draft": "decode",
    "target_verify": "decode",
    "draft_extend": "extend",
    "extend": "extend",
    "prefill": "prefill",
}
# Higher wins when a kernel sits in overlapping spans.  draft_extend is last
# so an EXTEND tail that shares a timestamp with draft_extend keeps its kernels.
_AGENT_KERNEL_PRIORITY = {
    "extend": 50,
    "prefill": 45,
    "target_verify": 40,
    "draft": 30,
    "draft_extend": 10,
}
_AGENT_TOKS_RE = re.compile(r"toks?\s*=\s*(\d+)", re.I)


def parse_agent_phase_name(name: str) -> Optional[str]:
    """Map a gpu_user_annotation name to an agent pass kind, or None."""
    n = (name or "").strip()
    if n == "draft_extend":
        return "draft_extend"
    if n == "draft":
        return "draft"
    lower = n.lower()
    if lower.startswith("step["):
        if re.search(r"TARGET[_\s-]*VERIFY", n, re.I):
            return "target_verify"
        if re.search(r"\bEXTEND\b", n, re.I):
            return "extend"
        if re.search(r"\bPREFILL\b", n, re.I):
            return "prefill"
    if "language_model_prefill" in lower:
        return "prefill"
    return None


def parse_agent_span_q(name: str) -> int:
    """Query-token count from `toks=N` in a step[EXTEND ...] annotation."""
    m = _AGENT_TOKS_RE.search(name or "")
    return int(m.group(1)) if m else 0


def _dedupe_nested_agent_spans(
        spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop same-kind spans fully contained in a longer sibling.

    SGLang emits both an outer ``step[EXTEND toks=990]`` (~100ms, all layers)
    and an inner copy (~6ms, last layer) on the same stream.  Keeping both
    would double-count; the outer span is the real forward.
    """
    by_kind: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sp in spans:
        by_kind[sp["kind"]].append(sp)
    kept: List[Dict[str, Any]] = []
    for _kind, group in by_kind.items():
        group = sorted(group, key=lambda s: -(s["end"] - s["ts"]))
        chosen: List[Dict[str, Any]] = []
        for sp in group:
            sp_dur = max(sp["end"] - sp["ts"], 1e-9)
            if any(
                (min(c["end"], sp["end"]) - max(c["ts"], sp["ts"]))
                >= 0.9 * sp_dur
                for c in chosen
            ):
                continue
            chosen.append(sp)
        kept.extend(chosen)
    return sorted(kept, key=lambda s: s["ts"])


def _merge_adjacent_agent_spans(
        spans: List[Dict[str, Any]], gap_us: float = 2000.0) -> List[Dict[str, Any]]:
    """Join same-kind, same-toks EXTEND/prefill spans that abut.

    Must group by kind first: a draft_extend often sits between the outer
    EXTEND and its last-layer copy, which would block a global consecutive merge.
    """
    by_kind: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sp in spans:
        by_kind[sp["kind"]].append(sp)
    kept: List[Dict[str, Any]] = []
    for kind, group in by_kind.items():
        group = sorted(group, key=lambda s: s["ts"])
        out: List[Dict[str, Any]] = []
        mergeable = kind in ("extend", "prefill")
        for sp in group:
            if (mergeable and out
                    and parse_agent_span_q(out[-1]["name"])
                    == parse_agent_span_q(sp["name"])
                    and sp["ts"] <= out[-1]["end"] + gap_us):
                out[-1]["end"] = max(out[-1]["end"], sp["end"])
                out[-1]["dur"] = out[-1]["end"] - out[-1]["ts"]
                continue
            out.append(dict(sp))
        kept.extend(out)
    return sorted(kept, key=lambda s: s["ts"])


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ModuleNode:
    """Tree node representing an nn.Module invocation."""
    name: str           # e.g. "WanTransformerBlock_5"
    module_type: str    # e.g. "WanTransformerBlock"
    instance_id: int    # e.g. 5
    ts: float           # start timestamp (us)
    end: float          # ts + dur
    tid: int
    pid: int
    children: List["ModuleNode"] = field(default_factory=list)
    kernels: List[Dict] = field(default_factory=list)
    cpu_ops: List[Dict] = field(default_factory=list)


class KernelDetail:
    """Individual kernel/op record for detail reporting.

    Uses __slots__ for fast instantiation (critical when creating millions
    of instances for large traces).
    """
    __slots__ = ("name", "duration", "category", "module_path",
                 "ts", "phase", "input_dims", "source_path")

    def __init__(self, name: str, duration: float, category: str,
                 module_path: str, ts: float = 0.0, phase: str = "",
                 input_dims: str = "", source_path: str = ""):
        self.name = name
        self.duration = duration
        self.category = category
        self.module_path = module_path
        self.ts = ts
        self.phase = phase
        self.input_dims = input_dims
        self.source_path = source_path


@dataclass
class ModuleStats:
    """Aggregated statistics for a module node."""
    name: str
    module_type: str
    instance_id: int
    depth: int
    ts: float = 0.0     # source ModuleNode span start / end (us)
    end: float = 0.0
    total_kernel_time: float = 0.0
    total_cpu_op_time: float = 0.0
    self_kernel_time: float = 0.0
    self_cpu_op_time: float = 0.0
    kernel_count: int = 0
    cpu_op_count: int = 0
    kernel_breakdown: Dict[str, Tuple[float, int]] = field(default_factory=dict)  # category -> (dur, count)
    kernel_details: List[KernelDetail] = field(default_factory=list)  # all kernels/ops in time order
    children_stats: List["ModuleStats"] = field(default_factory=list)
    phase: str = ""  # "prefill" / "decode" / ""
    # Set on forward-pass roots by PassClassifier: "prefill" / "extend" /
    # "decode" / "" (unknown), plus the seqlens it was derived from.
    pass_kind: str = ""
    pass_q: int = 0
    pass_kv: int = 0
    attn_kernels: Dict[str, Tuple[int, float]] = field(default_factory=dict)
    # Ancestor path from nn.Module root to this node's parent ("" at roots).
    parent_tree_path: str = ""


# ---------------------------------------------------------------------------
# Module tree builder
# ---------------------------------------------------------------------------

class ModuleTreeBuilder:
    """Build nn.Module hierarchy tree from python_function events."""

    MODULE_PREFIX = "nn.Module: "

    def build(self, events: List[Dict]) -> List[ModuleNode]:
        """Build forest from all events (filters for nn.Module internally)."""
        module_events = [
            e for e in events
            if e.get("cat") == "python_function"
            and str(e.get("name", "")).startswith(self.MODULE_PREFIX)
            and e.get("dur") is not None
        ]
        return self.build_from_module_events(module_events)

    def build_from_module_events(self, module_events: List[Dict]) -> List[ModuleNode]:
        """Build forest from pre-filtered nn.Module events (faster for large traces)."""
        if not module_events:
            return []

        # Group by (pid, tid)
        by_thread: Dict[Tuple[int, int], List[Dict]] = defaultdict(list)
        for e in module_events:
            by_thread[(e["pid"], e["tid"])].append(e)

        roots = []
        for (pid, tid), thread_events in by_thread.items():
            thread_events.sort(key=lambda x: (x["ts"], -x.get("dur", 0)))
            thread_roots = self._build_thread(thread_events, pid, tid)
            roots.extend(thread_roots)

        return roots

    def _build_thread(self, events: List[Dict], pid: int, tid: int) -> List[ModuleNode]:
        """Stack-based nesting for events on a single thread."""
        roots = []
        stack: List[ModuleNode] = []

        for e in events:
            ts = e["ts"]
            dur = e.get("dur", 0)
            end = ts + dur
            raw_name = e["name"][len(self.MODULE_PREFIX):]
            module_type, instance_id = self._parse_name(raw_name)

            node = ModuleNode(
                name=raw_name,
                module_type=module_type,
                instance_id=instance_id,
                ts=ts, end=end,
                tid=tid, pid=pid,
            )

            # Pop finished ancestors
            while stack and stack[-1].end <= ts:
                stack.pop()

            if stack:
                stack[-1].children.append(node)
            else:
                roots.append(node)

            stack.append(node)

        return roots

    @staticmethod
    def _parse_name(raw_name: str) -> Tuple[str, int]:
        m = re.match(r"^(.+?)_(\d+)$", raw_name)
        if m:
            return m.group(1), int(m.group(2))
        return raw_name, 0


# ---------------------------------------------------------------------------
# Kernel correlator (full mode: kernel → cuda_runtime → module)
# ---------------------------------------------------------------------------

class _IntervalIndex:
    """Shared interval index for O(log n) module lookup by timestamp."""

    def __init__(self, roots: List[ModuleNode]):
        self._intervals: Dict[Tuple[int, int], List[Tuple[float, float, ModuleNode]]] = defaultdict(list)
        self._starts_cache: Dict[Tuple[int, int], List[float]] = {}
        self._collect_all_nodes(roots)
        for key in self._intervals:
            self._intervals[key].sort(key=lambda x: (x[0], -x[1]))
            self._starts_cache[key] = [iv[0] for iv in self._intervals[key]]

    def _collect_all_nodes(self, nodes: List[ModuleNode]):
        for node in nodes:
            self._intervals[(node.pid, node.tid)].append((node.ts, node.end, node))
            self._collect_all_nodes(node.children)

    def find_deepest(self, ts: float, pid: int, tid: int) -> Optional[ModuleNode]:
        key = (pid, tid)
        intervals = self._intervals.get(key)
        if not intervals:
            return None
        starts = self._starts_cache[key]
        idx = bisect.bisect_right(starts, ts) - 1
        best: Optional[ModuleNode] = None
        best_span = float("inf")
        for i in range(max(0, idx - 20), min(len(intervals), idx + 20)):
            s, e, node = intervals[i]
            if s <= ts <= e:
                span = e - s
                if span < best_span:
                    best_span = span
                    best = node
            elif s > ts:
                break
        return best


class CpuOpShapeIndex:
    """Map correlation IDs to cpu_op tensor shapes via timestamp containment.

    For each cuda_runtime/cuda_driver launch event, finds the enclosing cpu_op
    on the same thread and extracts its ``Input Dims`` argument.
    """

    def __init__(self, cpu_ops: List[Dict], runtime_events: List[Dict],
                 driver_events: Optional[List[Dict]] = None):
        # Build interval index of cpu_ops that carry Input Dims
        shaped_ops: Dict[Tuple[int, int], List[Tuple[float, float, str]]] = defaultdict(list)
        for op in cpu_ops:
            dims = op.get("args", {}).get("Input Dims")
            if not dims:
                continue
            ts = op["ts"]
            dur = op.get("dur", 0)
            tid = op["tid"]
            pid = op.get("pid", tid)
            dims_str = self._format_dims(dims)
            if dims_str:
                shaped_ops[(pid, tid)].append((ts, ts + dur, dims_str))

        for key in shaped_ops:
            shaped_ops[key].sort(key=lambda x: (x[0], -x[1]))
        self._shaped_ops = shaped_ops
        self._starts_cache: Dict[Tuple[int, int], List[float]] = {
            k: [iv[0] for iv in v] for k, v in shaped_ops.items()
        }

        # Build correlation → shape mapping
        self._corr_to_shape: Dict[int, str] = {}
        all_launches = list(runtime_events)
        if driver_events:
            all_launches.extend(driver_events)
        for e in all_launches:
            corr = e.get("args", {}).get("correlation")
            if corr is None or corr in self._corr_to_shape:
                continue
            ts = e["ts"]
            tid = e["tid"]
            pid = e.get("pid", tid)
            shape = self._find_shape(ts, pid, tid)
            if shape:
                self._corr_to_shape[corr] = shape

    def get_shape(self, correlation_id: int) -> str:
        """Return Input Dims string for a kernel's correlation ID, or ''."""
        return self._corr_to_shape.get(correlation_id, "")

    def _find_shape(self, ts: float, pid: int, tid: int) -> str:
        key = (pid, tid)
        intervals = self._shaped_ops.get(key)
        if not intervals:
            return ""
        starts = self._starts_cache[key]
        idx = bisect.bisect_right(starts, ts) - 1
        # Search nearby intervals for the deepest (narrowest) enclosing cpu_op
        best = ""
        best_span = float("inf")
        for i in range(max(0, idx - 5), min(len(intervals), idx + 5)):
            s, e, dims_str = intervals[i]
            if s <= ts <= e:
                span = e - s
                if span < best_span:
                    best_span = span
                    best = dims_str
            elif s > ts + 100:
                break
        return best

    @staticmethod
    def _format_dims(dims) -> str:
        """Format Input Dims into a concise string, omitting empty entries."""
        if not isinstance(dims, list):
            return ""
        non_empty = [d for d in dims if isinstance(d, list) and len(d) > 0]
        if not non_empty:
            return ""
        return str(non_empty)


class PythonSourceIndex:
    """Map correlation IDs to the Python source location of each kernel launch.

    For each cuda_runtime/cuda_driver launch event, finds the narrowest
    enclosing python_function event whose name contains a ``.py(`` source
    reference (e.g. ``sglang/srt/layers/attention/fla/chunk.py(26):
    chunk_gated_delta_rule_fwd``).

    Falls back to a cleaned-up ``<built-in method NAME ...>`` if no ``.py``
    source is found in the enclosing stack.
    """

    _BUILTIN_RE = re.compile(
        r"<built-in (?:method|function) (\S+)")
    _FRAMEWORK_PREFIXES = (
        "torch/", "threading.py", "multiprocessing/",
        "<string>", "tqdm/", "importlib/", "contextlib.py",
    )
    _WRAPPER_RE = re.compile(
        r":\s*(?:wrapper|custom_wrapper|outer_wrapper|wrapper_custom"
        r"|__call__|_call_impl|<lambda>|<module>|<genexpr>"
        r"|decorate_context|decorate_fwd|run)\s*$"
    )

    def __init__(self, pyfunc_events: List[Dict], runtime_events: List[Dict],
                 driver_events: Optional[List[Dict]] = None):
        pf_intervals: Dict[Tuple[int, int], List[Tuple[float, float, str]]] = defaultdict(list)
        for e in pyfunc_events:
            dur = e.get("dur")
            if dur is None or dur < 1.0:
                continue
            ts = e["ts"]
            tid = e["tid"]
            pid = e.get("pid", tid)
            pf_intervals[(pid, tid)].append((ts, ts + dur, e.get("name", "")))

        for key in pf_intervals:
            pf_intervals[key].sort(key=lambda x: (x[0], -x[1]))
        self._intervals = pf_intervals
        self._starts_cache: Dict[Tuple[int, int], List[float]] = {
            k: [iv[0] for iv in v] for k, v in pf_intervals.items()
        }

        self._corr_to_source: Dict[int, str] = {}
        all_launches = list(runtime_events)
        if driver_events:
            all_launches.extend(driver_events)
        for e in all_launches:
            corr = e.get("args", {}).get("correlation")
            if corr is None or corr in self._corr_to_source:
                continue
            ts = e["ts"]
            tid = e["tid"]
            pid = e.get("pid", tid)
            src = self._find_source(ts, pid, tid)
            if src:
                self._corr_to_source[corr] = src

    def get_source(self, correlation_id: int) -> str:
        return self._corr_to_source.get(correlation_id, "")

    def _find_source(self, ts: float, pid: int, tid: int) -> str:
        """Find the best Python source location enclosing *ts*.

        Four-tier preference (narrowest wins within each tier):
          1. App-level ``.py(`` frames — not framework, not wrapper/dispatch
          2. App-level ``.py(`` frames — not framework (wrapper allowed)
          3. Any ``.py(`` frame (including framework internals)
          4. ``<built-in method/function NAME ...>`` with pybind11 noise stripped
        """
        key = (pid, tid)
        intervals = self._intervals.get(key)
        if not intervals:
            return ""
        starts = self._starts_cache[key]
        idx = bisect.bisect_right(starts, ts) - 1

        best_app = ""
        best_app_span = float("inf")
        best_app_wrap = ""
        best_app_wrap_span = float("inf")
        best_any_py = ""
        best_any_py_span = float("inf")
        best_fallback = ""
        best_fb_span = float("inf")

        fw_prefixes = self._FRAMEWORK_PREFIXES
        wrapper_re = self._WRAPPER_RE

        lo = max(0, idx - 80)
        hi = min(len(intervals), idx + 10)
        for i in range(lo, hi):
            s, e, name = intervals[i]
            if s <= ts <= e:
                span = e - s
                if ".py(" in name:
                    is_framework = name.startswith(fw_prefixes)
                    is_wrapper = bool(wrapper_re.search(name))
                    if not is_framework:
                        if not is_wrapper and span < best_app_span:
                            best_app_span = span
                            best_app = name
                        if span < best_app_wrap_span:
                            best_app_wrap_span = span
                            best_app_wrap = name
                    if span < best_any_py_span:
                        best_any_py_span = span
                        best_any_py = name
                elif span < best_fb_span:
                    best_fb_span = span
                    best_fallback = name
            elif s > ts + 100:
                break

        if best_app:
            return best_app
        if best_app_wrap:
            return best_app_wrap
        if best_any_py:
            return best_any_py
        if best_fallback:
            m = self._BUILTIN_RE.match(best_fallback)
            if m:
                return f"<built-in {m.group(1)}>"
            return best_fallback
        return ""


class KernelCorrelator:
    """Map GPU kernels to modules via correlation ID chain."""

    def __init__(self, runtime_events: List[Dict], roots: List[ModuleNode],
                 driver_events: Optional[List[Dict]] = None):
        # Build correlation → launch event mapping from both cuda_runtime
        # and cuda_driver events.  On B200, many kernels are launched via
        # cuLaunchKernelEx (cuda_driver) instead of cuda_runtime, so both
        # sources are needed for complete correlation coverage.
        self._corr_to_rt: Dict[int, Dict] = {}
        for e in runtime_events:
            corr = e.get("args", {}).get("correlation")
            if corr is not None:
                self._corr_to_rt[corr] = e
        if driver_events:
            for e in driver_events:
                corr = e.get("args", {}).get("correlation")
                if corr is not None and corr not in self._corr_to_rt:
                    self._corr_to_rt[corr] = e

        self._index = _IntervalIndex(roots)

    def correlate(self, kernel_events: List[Dict], roots: List[ModuleNode],
                  shape_index: Optional["CpuOpShapeIndex"] = None,
                  source_index: Optional["PythonSourceIndex"] = None) -> int:
        """Assign each kernel to its deepest enclosing module. Returns count matched."""
        matched = 0
        for k in kernel_events:
            corr = k.get("args", {}).get("correlation")
            if corr is None:
                continue
            rt = self._corr_to_rt.get(corr)
            if rt is None:
                continue
            cpu_ts = rt["ts"]
            cpu_tid = rt["tid"]
            cpu_pid = rt.get("pid", cpu_tid)
            module = self._index.find_deepest(cpu_ts, cpu_pid, cpu_tid)
            if module is not None:
                if shape_index is not None:
                    k["_input_dims"] = shape_index.get_shape(corr)
                if source_index is not None:
                    k["_source_path"] = source_index.get_source(corr)
                k["_matched"] = True
                module.kernels.append(k)
                matched += 1
        return matched


# ---------------------------------------------------------------------------
# Learned kernel → module map (eager attribution transferred to graph replay)
# ---------------------------------------------------------------------------

class LearnedKernelModuleMap:
    """kernel name → module type, learned from correlation-matched eager kernels.

    Eager (non-graph) iterations attach kernels to their nn.Module precisely
    via correlation IDs.  This map transfers that attribution to CUDA-graph-
    replayed kernels of the same name, giving decode sub-layer module grouping
    without kernel-name regexes.  A majority vote with a confidence threshold
    guards against kernel names that legitimately appear under many module
    types (e.g. generic elementwise kernels).
    """

    MIN_CONFIDENCE = 0.8

    def __init__(self):
        self._map: Dict[str, str] = {}
        self.ambiguous = 0

    @classmethod
    def build(cls, roots: List[ModuleNode]) -> "LearnedKernelModuleMap":
        counts: Dict[str, Counter] = defaultdict(Counter)
        stack = list(roots)
        while stack:
            node = stack.pop()
            stack.extend(node.children)
            for k in node.kernels:
                kname = k.get("name", "")
                if kname:
                    counts[kname][node.module_type] += 1
        m = cls()
        for kname, ctr in counts.items():
            mtype, cnt = ctr.most_common(1)[0]
            if cnt / sum(ctr.values()) >= cls.MIN_CONFIDENCE:
                m._map[kname] = mtype
            else:
                m.ambiguous += 1
        return m

    def get(self, kernel_name: str) -> Optional[str]:
        return self._map.get(kernel_name)

    def __len__(self):
        return len(self._map)


# ---------------------------------------------------------------------------
# CUDA graph replay correlator
# ---------------------------------------------------------------------------

class CudaGraphCorrelator:
    """Correlate CUDA-graph-replayed kernels to synthetic layer modules."""

    _COMM_RE = re.compile(
        r"all_reduce|allreduce|cross_device_reduce|nccl|rccl|allgather"
        r"|reduce_scatter|quickreduce|all_to_all", re.IGNORECASE)
    _ATTN_RE = re.compile(
        r"aiter::mla_|mla_a8w8|decode_attention|flash_attn|attention|softmax"
        r"|fmha|mla_reduce|kv_cache|paged_attention|chunk_gated_delta_rule"
        r"|fused_gdn|kn_get_mla_metadata|kn_mla_reduce|gating_delta_rule"
        r"|_fwd_grouped_kernel|_fwd_kernel_stage|store_kvcache"
        r"|reshape_and_cache|reduce_segments",
        re.IGNORECASE)
    _MOE_RE = re.compile(
        r"fused_moe|moe_align|topk|expert|MoeFlatmm|MoeSorting|kernel_moe_gemm"
        r"|kernel_moe_mxgemm|shared_experts|grouped_topk|fused_append_shared_experts",
        re.IGNORECASE)

    def __init__(self, runtime_events):
        self._graph_corrs = set()
        for e in runtime_events:
            name = e.get("name", "")
            if "hipGraphLaunch" in name or "cudaGraphLaunch" in name:
                corr = e.get("args", {}).get("correlation")
                if corr is not None:
                    self._graph_corrs.add(corr)

    @property
    def has_graph_replays(self):
        return bool(self._graph_corrs)

    def correlate(self, gpu_events, capture_roots, learned_map=None):
        """Split graph-replayed events into synthetic layer modules.

        When ``learned_map`` (LearnedKernelModuleMap) is given, kernels inside
        each layer segment are further grouped into sub-module child nodes
        based on the module attribution learned from eager iterations.

        Returns (new_roots, matched_count).
        """
        # 1. Partition: graph-replay events grouped by correlation ID
        corr_to_events = defaultdict(list)
        for e in gpu_events:
            corr = e.get("args", {}).get("correlation")
            if corr in self._graph_corrs:
                corr_to_events[corr].append(e)

        if not corr_to_events:
            return [], 0

        # Sort each group by timestamp
        for corr in corr_to_events:
            corr_to_events[corr].sort(key=lambda e: e.get("ts", 0))

        # 2. Extract capture-iteration layer names for naming (needed before
        # template detection so we can skip half-layer merging when the
        # capture iteration already has distinct half-layer module types).
        capture_layer_names = self._extract_layer_names(capture_roots)
        has_distinct_half_layers = self._has_distinct_half_layer_types(
            capture_layer_names)

        # 3. Deduplicate into templates by kernel count (signature)
        templates = {}  # sig_len -> layer boundaries [(start, end, label), ...]
        for corr, evts in corr_to_events.items():
            sig_len = len(evts)
            if sig_len not in templates:
                names = [e.get("name", "") for e in evts]
                templates[sig_len] = self._detect_layers(
                    names, skip_merge=has_distinct_half_layers)

        # 3b. Classify each template as "target" or "draft" based on layer count.
        # The target model's CUDA graph has many layers (e.g. 61 for DeepSeek V3);
        # the MTP draft model's graph has very few (e.g. 1).
        max_layers = max(len(b) for b in templates.values()) if templates else 0
        template_is_target = {}
        for sig_len, bounds in templates.items():
            template_is_target[sig_len] = len(bounds) >= max(max_layers // 2, 2)

        has_both = (any(template_is_target.values())
                    and not all(template_is_target.values()))

        # 4. Build synthetic module trees for each replay
        new_roots = []
        matched = 0
        attributed = 0
        target_idx = 0
        draft_idx = 0
        for corr in sorted(corr_to_events,
                           key=lambda c: corr_to_events[c][0].get("ts", 0)):
            evts = corr_to_events[corr]
            sig_len = len(evts)
            layer_bounds = templates.get(sig_len, [(0, sig_len, "unknown")])
            is_target = template_is_target.get(sig_len, True)

            if has_both:
                if is_target:
                    root_name = f"CudaGraphReplay_Target_{target_idx}"
                    root_type = "CudaGraphReplay_Target"
                    root_id = target_idx
                    target_idx += 1
                else:
                    root_name = f"CudaGraphReplay_Draft_{draft_idx}"
                    root_type = "CudaGraphReplay_Draft"
                    root_id = draft_idx
                    draft_idx += 1
            else:
                root_name = f"CudaGraphReplay_{target_idx + draft_idx}"
                root_type = "CudaGraphReplay"
                root_id = target_idx + draft_idx
                target_idx += 1

            root = ModuleNode(
                name=root_name,
                module_type=root_type,
                instance_id=root_id,
                ts=evts[0].get("ts", 0),
                end=evts[-1].get("ts", 0) + evts[-1].get("dur", 0),
                tid=evts[0].get("tid", 0),
                pid=evts[0].get("pid", 0),
            )
            root._phase = "decode"

            for layer_i, (start, end, label) in enumerate(layer_bounds):
                if is_target and layer_i < len(capture_layer_names):
                    layer_name = capture_layer_names[layer_i]
                else:
                    layer_name = f"Layer_{layer_i}"
                mod_type, inst_id = ModuleTreeBuilder._parse_name(layer_name)

                layer_evts = evts[start:end]
                if not layer_evts:
                    continue

                layer_node = ModuleNode(
                    name=layer_name,
                    module_type=mod_type,
                    instance_id=inst_id,
                    ts=layer_evts[0].get("ts", 0),
                    end=layer_evts[-1].get("ts", 0) + layer_evts[-1].get("dur", 0),
                    tid=root.tid,
                    pid=root.pid,
                )
                layer_node._phase = "decode"
                if learned_map is not None:
                    attributed += self._attach_learned_submodules(
                        layer_node, layer_evts, learned_map)
                else:
                    layer_node.kernels = layer_evts
                matched += len(layer_evts)
                root.children.append(layer_node)

            new_roots.append(root)

        if has_both:
            print(f"  CUDA graph sub-types: {target_idx} target, {draft_idx} draft")
        if learned_map is not None and matched:
            print(f"  Learned module attribution: {attributed:,}/{matched:,} "
                  f"graph kernels grouped into sub-modules")

        return new_roots, matched

    @staticmethod
    def _attach_learned_submodules(layer_node, layer_evts, learned_map):
        """Group consecutive same-module kernels into child nodes of the layer.

        Kernels whose name has no learned attribution stay attached to the
        layer node itself.  An unattributed kernel does NOT close the current
        group — decode-only helper kernels frequently interleave with a
        module's main kernels, and the surrounding module identity still
        holds.  Returns the number of kernels attributed to a sub-module.
        """
        groups = []  # (module_type, [events]) in execution order
        cur_type = None
        cur_evts = None
        for e in layer_evts:
            mtype = learned_map.get(e.get("name", ""))
            if mtype is None:
                layer_node.kernels.append(e)
                continue
            if mtype != cur_type:
                cur_type = mtype
                cur_evts = []
                groups.append((mtype, cur_evts))
            cur_evts.append(e)

        type_counts: Dict[str, int] = defaultdict(int)
        attributed = 0
        for mtype, evts in groups:
            inst = type_counts[mtype]
            type_counts[mtype] += 1
            child = ModuleNode(
                name=f"{mtype}_{inst}",
                module_type=mtype,
                instance_id=inst,
                ts=evts[0].get("ts", 0),
                end=evts[-1].get("ts", 0) + evts[-1].get("dur", 0),
                tid=layer_node.tid,
                pid=layer_node.pid,
            )
            child._phase = "decode"
            child.kernels = evts
            layer_node.children.append(child)
            attributed += len(evts)
        return attributed

    def _detect_layers(self, names, skip_merge=False):
        """COMM-based segmentation + half-layer merging.

        Returns [(start_idx, end_idx, type_label), ...].

        skip_merge: when True, never merge half-layers.  Used when the
        capture iteration already has distinct module types for each half
        (e.g. Qwen3_5AttentionDecoderLayer + Qwen3_5LinearDecoderLayer).
        """
        cats = [self._quick_cat(n) for n in names]
        comm_pos = [i for i, c in enumerate(cats) if c == "COMM"]

        if len(comm_pos) < 2:
            return [(0, len(names), "unknown")]

        # Build segments ending at each COMM
        segments = []
        prev = 0
        for cp in comm_pos:
            seg = cats[prev:cp + 1]
            segments.append((prev, cp + 1, "ATTN" in seg, "MOE" in seg))
            prev = cp + 1
        if prev < len(cats):
            seg = cats[prev:]
            segments.append((prev, len(cats), "ATTN" in seg, "MOE" in seg))

        if skip_merge:
            return [(s[0], s[1], self._seg_label(s[2], s[3])) for s in segments]

        # Decide: half-layer vs full-layer model
        attn_only = sum(1 for s in segments if s[2] and not s[3])
        full_layer = sum(1 for s in segments if s[2] and s[3])

        if attn_only >= full_layer:
            return self._merge_half_layers(segments)
        else:
            return [(s[0], s[1], self._seg_label(s[2], s[3])) for s in segments]

    @staticmethod
    def _merge_half_layers(segments):
        """Merge adjacent ATTN-only + non-ATTN pairs into full layers."""
        layers = []
        i = 0
        while i < len(segments):
            start, end, has_attn, has_moe = segments[i]
            if has_attn and not has_moe and i + 1 < len(segments):
                _, next_end, _, next_moe = segments[i + 1]
                layers.append((start, next_end, "MoE" if next_moe else "FC"))
                i += 2
            else:
                layers.append((start, end,
                               CudaGraphCorrelator._seg_label(has_attn, has_moe)))
                i += 1
        return layers

    @staticmethod
    def _seg_label(has_attn, has_moe):
        if has_attn and has_moe:
            return "MoE"
        if has_attn:
            return "Attn"
        if has_moe:
            return "MoE"
        return "other"

    def _quick_cat(self, name):
        if self._COMM_RE.search(name):
            return "COMM"
        if self._ATTN_RE.search(name):
            return "ATTN"
        if self._MOE_RE.search(name):
            return "MOE"
        return "X"

    @staticmethod
    def _extract_layer_names(roots):
        """Extract decoder layer names from capture-iteration module tree."""
        names = []
        for root in roots:
            for child in root.children:
                if ("DecoderLayer" in child.module_type
                        or "TransformerBlock" in child.module_type):
                    names.append(child.name)
        return names

    @staticmethod
    def _has_distinct_half_layer_types(layer_names):
        """Check if capture layer names contain multiple distinct DecoderLayer types.

        Models like Qwen3.5 split each transformer layer into two separate
        nn.Module types (AttentionDecoderLayer + LinearDecoderLayer).  When
        this is the case, the CUDA graph segmentation should NOT merge
        adjacent half-layers, because each half already has its own module
        identity from the capture iteration.
        """
        types = set()
        for name in layer_names:
            m = re.match(r"^(.+?)_(\d+)$", name)
            types.add(m.group(1) if m else name)
        return len(types) > 1


# ---------------------------------------------------------------------------
# CPU-op correlator (CPU-only mode: cpu_op → module via time containment)
# ---------------------------------------------------------------------------

class CpuOpCorrelator:
    """Map cpu_ops to modules via time containment on the same thread."""

    def __init__(self, roots: List[ModuleNode]):
        self._index = _IntervalIndex(roots)

    def correlate(self, cpu_ops: List[Dict], roots: List[ModuleNode]) -> int:
        """Assign cpu_ops to deepest enclosing module. Returns count matched."""
        matched = 0
        find = self._index.find_deepest  # avoid attribute lookup in hot loop
        for op in cpu_ops:
            dur = op.get("dur", 0)
            if dur < 1.0:  # skip trivial ops under 1 us
                continue
            ts = op["ts"]
            tid = op["tid"]
            pid = op.get("pid", tid)
            module = find(ts, pid, tid)
            if module is not None:
                module.cpu_ops.append(op)
                matched += 1
        return matched


# ---------------------------------------------------------------------------
# Module aggregator
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Kernel category classification — loaded from kernel_categories.csv
# ---------------------------------------------------------------------------

_DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_categories.csv")


def _load_kernel_categories(csv_path: str = _DEFAULT_CSV) -> List[Tuple[str, re.Pattern]]:
    """Load (category, compiled_regex) list from a CSV file.

    The CSV must have columns: category, pattern
    Each pattern is a regex alternation (e.g. "nccl|rccl|all_reduce").
    Rows are matched top-to-bottom; first match wins.
    """
    if not os.path.isfile(csv_path):
        logger.warning("kernel_categories.csv not found at %s, no categories loaded", csv_path)
        return []
    categories = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat = row["category"].strip()
            pat = row["pattern"].strip()
            categories.append((cat, re.compile(pat, re.IGNORECASE)))
    return categories


_KERNEL_CATEGORIES = _load_kernel_categories()


_categorize_cache: Dict[str, str] = {}


def _categorize_kernel(name: str) -> str:
    """Categorize a kernel name into a high-level category."""
    cached = _categorize_cache.get(name)
    if cached is not None:
        return cached
    for cat, pat in _KERNEL_CATEGORIES:
        if pat.search(name):
            _categorize_cache[name] = cat
            return cat
    _categorize_cache[name] = "other"
    return "other"


def _categorize_cpu_op(name: str) -> str:
    """Categorize a cpu_op name into a high-level category."""
    cached = _categorize_cache.get(name)
    if cached is not None:
        return cached
    for cat, pat in _KERNEL_CATEGORIES:
        if pat.search(name):
            _categorize_cache[name] = cat
            return cat
    _categorize_cache[name] = "other"
    return "other"


# Module-type → category fallback, applied only when the kernel-name regex
# yields "other".  Fragments must be specific nn.Module class-name pieces —
# never the coarse synthetic layer labels ("MoE"/"Attn"/"FC") — so a kernel
# is only upgraded when its enclosing module identity is unambiguous.
_MODULE_CATEGORY_RULES: List[Tuple[str, str]] = [
    ("RMSNorm", "normalization"),
    ("LayerNorm", "normalization"),
    ("Rotary", "embedding"),
    ("Embedding", "embedding"),
    ("FusedMoE", "moe"),
    ("MoEGate", "moe"),
    ("MoeGate", "moe"),
    ("TopK", "moe"),
    ("Attention", "attention"),
    ("MQA", "attention"),
    ("MLA", "attention"),
    ("SiluAndMul", "elementwise"),
]


def _module_type_category(module_type: str) -> Optional[str]:
    """Category implied by an nn.Module class name, or None if inconclusive."""
    for frag, cat in _MODULE_CATEGORY_RULES:
        if frag in module_type:
            return cat
    return None


def _parse_dims_literal(dims_str: str):
    """Parse Input Dims string from trace (list-of-lists repr) for FLOP heuristics."""
    if not dims_str or not isinstance(dims_str, str):
        return None
    s = dims_str.strip()
    if not s.startswith("["):
        return None
    try:
        import ast
        return ast.literal_eval(s)
    except Exception:
        pass
    try:
        return json.loads(s)
    except Exception:
        return None


def _try_gemm_flops(a: list, b: list) -> float:
    """Try to compute 2*M*K*N from a pair of 2D or 3D tensor shapes.

    Handles both row-major [M,K]@[K,N] and column-major weight [M,K]@[N,K]
    (transposed), as well as batched variants [B,M,K]@[B,K,N] / [B,M,K]@[B,N,K].
    Returns NaN if shapes don't look like a matmul pair.
    """
    try:
        if len(a) == 2 and len(b) == 2:
            M, K = float(a[0]), float(a[1])
            if a[1] == b[0]:        # [M,K] @ [K,N]
                return 2.0 * M * K * float(b[1])
            if a[1] == b[1]:        # [M,K] @ [N,K]  (weight transposed)
                return 2.0 * M * K * float(b[0])
        if len(a) == 3 and len(b) == 3 and a[0] == b[0]:
            B, M, K = float(a[0]), float(a[1]), float(a[2])
            if a[2] == b[1]:        # [B,M,K] @ [B,K,N]
                return 2.0 * B * M * K * float(b[2])
            if a[2] == b[2]:        # [B,M,K] @ [B,N,K]  (weight transposed)
                return 2.0 * B * M * K * float(b[1])
    except (TypeError, ValueError, IndexError):
        pass
    return float("nan")


_ATTN_SKIP_RE = re.compile(
    r"mla_reduce|kn_mla_reduce|softmax|kv_cache|set_mla_kv|"
    r"kn_get_mla_metadata|paged_attention|PagedKVCache|radix", re.IGNORECASE)

_MLA_QH_VH_RE = re.compile(r"qh(\d+)_vh(\d+)", re.IGNORECASE)
_ATTN_HD_RE = re.compile(r"hd(\d+)", re.IGNORECASE)


def _try_attention_flops(dims: list, kernel_name: str = "") -> float:
    """Estimate FLOPs for attention compute kernels from Q/K/V tensor shapes.

    Skips non-compute attention sub-kernels (reduce, softmax, kv_cache, etc.).

    For MLA kernels whose name encodes head dims (e.g. ``mla_pfl_qh192_vh128``),
    d_qk and d_v are parsed from the name so chunked/split input dims don't
    mislead.  Otherwise head dims are inferred from the 3-D tensor shapes.

    Prefill (self-attention):
        FLOPs = 2 * S^2 * H * d_qk  +  2 * S^2 * H * d_v
    Decode (Q against KV cache, S_q << S_kv):
        FLOPs = 2 * S_q * S_kv * H * d_qk  +  2 * S_q * S_kv * H * d_v

    Returns NaN when shapes can't be interpreted as attention.

    Verified examples:
        # MLA prefill, self-attn S=75600, qh192_vh128
        #   dims=[[75600,40,192],[75600,40,192],[75600,40,128],...]
        #   kernel="aiter::mla_pfl_qh192_vh128_..."
        #   -> 2*75600^2*40*192 + 2*75600^2*40*128 = 146.313 TFLOP

        # MLA reduce (skipped — non-compute sub-kernel)
        #   kernel="...kn_mla_reduce_v1_ps..."  -> NaN

        # MLA prefill USP split, Q=75600 KV=512, qh192_vh128
        #   dims=[[75600,40,192],[512,40,192],[512,40,128],...]
        #   -> 2*75600*512*40*192 + 2*75600*512*40*128 = 0.991 TFLOP

        # Standard flash_attn, S=4096, hd128
        #   dims=[[4096,32,128],[4096,32,128],[4096,32,128]]
        #   -> 2*4096^2*32*128 * 2 = 0.275 TFLOP

        # Unknown attn kernel (shape-only inference), S=2048, d=64
        #   dims=[[2048,16,64],[2048,16,64],[2048,16,64]]
        #   -> 2*2048^2*16*64 * 2 = 0.017 TFLOP
    """
    if _ATTN_SKIP_RE.search(kernel_name):
        return float("nan")

    if dims is None or not isinstance(dims, list):
        return float("nan")

    tensors_3d = [d for d in dims if isinstance(d, list) and len(d) == 3]
    if len(tensors_3d) < 2:
        return float("nan")

    try:
        # --- Extract head dims from kernel name if available ---
        name_d_qk = name_d_v = None
        m = _MLA_QH_VH_RE.search(kernel_name)
        if m:
            name_d_qk, name_d_v = int(m.group(1)), int(m.group(2))
        else:
            m = _ATTN_HD_RE.search(kernel_name)
            if m:
                name_d_qk = name_d_v = int(m.group(1))

        # --- Group 3-D tensors by head count (dim[1]) ---
        by_heads: Dict[int, list] = defaultdict(list)
        for t in tensors_3d:
            by_heads[t[1]].append(t)

        for H_val, group in sorted(by_heads.items(), key=lambda x: -len(x[1])):
            if len(group) < 2:
                continue
            H = float(H_val)

            if name_d_qk is not None:
                d_qk, d_v = float(name_d_qk), float(name_d_v or name_d_qk)
                qk = [t for t in group if t[2] == name_d_qk]
                if len(qk) < 2:
                    continue
                qk_seqs = sorted(set(t[0] for t in qk))
                S_q = float(qk_seqs[-1])
                S_kv = float(qk_seqs[0])
                return 2.0 * S_q * S_kv * H * d_qk + 2.0 * S_q * S_kv * H * d_v

            by_seq: Dict[int, list] = defaultdict(list)
            for t in group:
                by_seq[t[0]].append(t)
            seq_vals = sorted(by_seq.keys())

            # --- Prefill: >=2 tensors share the largest S ---
            S_max = seq_vals[-1]
            same_s = by_seq[S_max]
            if len(same_s) >= 2:
                S = float(S_max)
                head_dims = sorted(set(t[2] for t in same_s), reverse=True)
                if len(head_dims) == 1:
                    d = float(head_dims[0])
                    return 2.0 * S * S * H * d + 2.0 * S * S * H * d
                if len(head_dims) >= 2:
                    d_qk, d_v = float(head_dims[0]), float(head_dims[1])
                    return 2.0 * S * S * H * d_qk + 2.0 * S * S * H * d_v

            # --- Decode: Q=[B,H,d] small B, KV=[S,H,d] large S ---
            if len(seq_vals) >= 2:
                B_val, S_val = seq_vals[0], seq_vals[-1]
                if B_val < S_val:
                    B, S = float(B_val), float(S_val)
                    head_dims = sorted(set(t[2] for t in group), reverse=True)
                    if len(head_dims) == 1:
                        d = float(head_dims[0])
                        return 2.0 * B * S * H * d + 2.0 * B * S * H * d
                    if len(head_dims) >= 2:
                        d_qk, d_v = float(head_dims[0]), float(head_dims[1])
                        return 2.0 * B * S * H * d_qk + 2.0 * B * S * H * d_v
    except (TypeError, ValueError, IndexError):
        pass
    return float("nan")


def _estimate_flops_from_parsed(dims: Any, category: str = "",
                                kernel_name: str = "") -> float:
    """Heuristic FLOP count from parsed Input Dims; NaN if unknown.

    For attention kernels, uses 2*S^2*H*(d_qk+d_v) based on Q/K/V shapes.
    For gemm/moe, scans all pairs of 2D/3D tensors to find the best matmul match
    (handles multi-input ops where activation+weight aren't always the first two).
    """
    if dims is None:
        return float("nan")
    if not isinstance(dims, list) or len(dims) < 2:
        return float("nan")

    if category.lower() == "attention":
        return _try_attention_flops(dims, kernel_name=kernel_name)

    matrices = [(i, d) for i, d in enumerate(dims)
                if isinstance(d, list) and len(d) in (2, 3)]
    for i in range(len(matrices)):
        for j in range(i + 1, len(matrices)):
            flops = _try_gemm_flops(matrices[i][1], matrices[j][1])
            if flops == flops:  # not NaN
                return flops
    return float("nan")


def _detail_flops_and_tflop_metrics(d: KernelDetail) -> Tuple[float, Optional[float], Optional[float], str]:
    """Return (raw FLOPs, TFLOP total, TFLOP/s, formula_label) for a detail row.

    Only computes for gemm, attention, or moe categories with non-empty Input Dims.
    formula_label is one of "2*M*K*N", "2*Sq*Skv*H*(dqk+dv)", or "".
    """
    cat = (d.category or "").lower()
    if cat not in ("gemm", "attention", "moe"):
        return float("nan"), None, None, ""
    if not d.input_dims or not d.input_dims.strip():
        return float("nan"), None, None, ""
    parsed = _parse_dims_literal(d.input_dims)
    flops = _estimate_flops_from_parsed(parsed, category=cat,
                                        kernel_name=d.name)
    if flops != flops:  # NaN
        return flops, None, None, ""
    formula = "2*Sq*Skv*H*(dqk+dv)" if cat == "attention" else "2*M*K*N"
    tflop = flops / 1e12
    dur = d.duration
    if dur and dur > 0:
        tflops = tflop / (dur / 1e6)
    else:
        tflops = None
    return flops, tflop, tflops, formula


class ModuleAggregator:
    """Compute per-module statistics with hierarchical breakdown."""

    def aggregate(self, roots: List[ModuleNode], mode: str) -> List[ModuleStats]:
        """Recursively aggregate stats for all root nodes."""
        return [self._aggregate_node(r, 0, mode, "") for r in roots]

    def _aggregate_node(self, node: ModuleNode, depth: int, mode: str,
                        parent_path: str) -> ModuleStats:
        path = f"{parent_path}/{node.name}" if parent_path else node.name
        node_phase = getattr(node, "_phase", "")
        stats = ModuleStats(
            name=node.name,
            module_type=node.module_type,
            instance_id=node.instance_id,
            depth=depth,
            ts=node.ts,
            end=node.end,
        )
        stats.parent_tree_path = parent_path
        pass_info = getattr(node, "_pass_info", None)
        if pass_info:
            stats.pass_kind = pass_info["kind"]
            stats.pass_q = pass_info["q"]
            stats.pass_kv = pass_info["kv"]
            stats.attn_kernels = pass_info["attn_kernels"]

        # Direct kernel stats
        for k in node.kernels:
            dur = k.get("dur", 0)
            kname = k.get("name", "")
            stats.self_kernel_time += dur
            stats.kernel_count += 1
            cat = _categorize_kernel(kname)
            if cat == "other":
                cat = _module_type_category(node.module_type) or "other"
            prev_dur, prev_cnt = stats.kernel_breakdown.get(cat, (0.0, 0))
            stats.kernel_breakdown[cat] = (prev_dur + dur, prev_cnt + 1)
            stats.kernel_details.append(KernelDetail(
                name=kname, duration=dur, category=cat,
                module_path=path, ts=k.get("ts", 0), phase=node_phase,
                input_dims=k.get("_input_dims", ""),
                source_path=k.get("_source_path", "")))

        # Direct cpu_op stats
        for op in node.cpu_ops:
            dur = op.get("dur", 0)
            opname = op.get("name", "")
            stats.self_cpu_op_time += dur
            stats.cpu_op_count += 1
            cat = _categorize_cpu_op(opname)
            prev_dur, prev_cnt = stats.kernel_breakdown.get(cat, (0.0, 0))
            stats.kernel_breakdown[cat] = (prev_dur + dur, prev_cnt + 1)
            dims = op.get("args", {}).get("Input Dims", "")
            if dims:
                dims = CpuOpShapeIndex._format_dims(dims)
            stats.kernel_details.append(KernelDetail(
                name=opname, duration=dur, category=cat,
                module_path=path, ts=op.get("ts", 0), phase=node_phase,
                input_dims=dims if dims else ""))

        # Sort own details by timestamp
        stats.kernel_details.sort(key=operator.attrgetter("ts"))

        # Recurse children
        stats.total_kernel_time = stats.self_kernel_time
        stats.total_cpu_op_time = stats.self_cpu_op_time
        for child in node.children:
            child_stats = self._aggregate_node(child, depth + 1, mode, path)
            stats.children_stats.append(child_stats)
            stats.total_kernel_time += child_stats.total_kernel_time
            stats.total_cpu_op_time += child_stats.total_cpu_op_time
            stats.kernel_count += child_stats.kernel_count
            stats.cpu_op_count += child_stats.cpu_op_count
            # Merge child breakdown into parent's total
            for cat, (dur, cnt) in child_stats.kernel_breakdown.items():
                prev_dur, prev_cnt = stats.kernel_breakdown.get(cat, (0.0, 0))
                stats.kernel_breakdown[cat] = (prev_dur + dur, prev_cnt + cnt)

        return stats


# ---------------------------------------------------------------------------
# Forward-pass classifier (prefill vs extend vs decode)
# ---------------------------------------------------------------------------

class PassClassifier:
    """Label each forward-pass root prefill / extend / decode.

    A chunked prefill emits one eager forward pass per chunk, all sharing the
    same root name.  Chunk 0 has no prefix in the KV cache; chunks 1..N do.
    That -- the presence of a prefix -- *is* the definition of extend, and it
    is what this reads: the attention op records ``max_seqlen_q`` and
    ``max_seqlen_k`` among its own arguments, so

        max_seqlen_k > max_seqlen_q  <=>  the batch carries a prefix

    holds no matter which kernel the backend then dispatched to.  Classifying
    by kernel name instead would be circular: the whole point of the split is
    usually to check *whether* extend got routed to the kernel you expect, and
    a mis-routed extend pass must still be labelled extend.

    Attention ops are picked out of the whole cpu_op stream by shape (see
    ``_find_attention_calls``) and then assigned to whichever forward-pass root
    span contains their timestamp; the root takes the largest ``max_seqlen_k``
    seen inside it.  Matching on shape rather than on op name means
    ``aiter::fmha_v3_varlen_fwd``, ``aiter::mha_batch_prefill`` and their
    equivalents on other backends are all caught without a name list.

    This mirrors what SGLang itself branches on -- aiter_backend's chunked
    prefill path tests ``any(forward_batch.extend_prefix_lens_cpu)`` -- but from
    the recorded seqlens rather than the branch taken.  The one gap: both are
    batch-wide reductions, so a mixed batch where the longest-q request has no
    prefix and a short-q request does (max_q == max_k, yet some prefix exists)
    reads as prefill here.  The q/kv columns of --list-passes make that visible.
    """

    ATTN_MODULE = "RadixAttention"

    def classify(self, roots: List[ModuleNode], cpu_ops: List[Dict]) -> None:
        calls = self._find_attention_calls(cpu_ops)
        calls.sort(key=operator.itemgetter(0))
        call_ts = [c[0] for c in calls]
        for root in roots:
            existing = getattr(root, "_pass_info", None)
            if isinstance(existing, dict) and existing.get("kind"):
                if not existing.get("attn_kernels"):
                    self._collect_kernels(root, existing)
                continue
            root._pass_info = self._classify_root(  # type: ignore[attr-defined]
                root, calls, call_ts)

    def _classify_root(self, root: ModuleNode, calls, call_ts) -> Dict[str, Any]:
        info: Dict[str, Any] = {"kind": "", "q": 0, "kv": 0,
                                "attn_kernels": {}}
        if root.module_type.startswith("CudaGraphReplay"):
            info["kind"] = "decode"
            return info
        self._collect_kernels(root, info)
        lo = bisect.bisect_left(call_ts, root.ts)
        hi = bisect.bisect_right(call_ts, root.end)
        for _, q, kv in calls[lo:hi]:
            if kv > info["kv"]:
                info["q"], info["kv"] = q, kv
        if info["kv"]:
            info["kind"] = "extend" if info["kv"] > info["q"] else "prefill"
        return info

    def _collect_kernels(self, node: ModuleNode, info: Dict[str, Any]) -> None:
        if self.ATTN_MODULE in node.module_type and "Linear" not in node.module_type:
            for k in node.kernels:
                cnt, dur = info["attn_kernels"].get(k.get("name", ""), (0, 0.0))
                info["attn_kernels"][k.get("name", "")] = (
                    cnt + 1, dur + k.get("dur", 0))
        for child in node.children:
            self._collect_kernels(child, info)

    @classmethod
    def _find_attention_calls(cls, cpu_ops: List[Dict]) -> List[Tuple[float, int, int]]:
        """Pick out attention entry-point ops and read their (q, kv) seqlens.

        Matched structurally rather than by name so this survives a backend
        swap: q/k/v are the first three inputs, k and v share a shape, q and k
        share a head_dim, q has at least as many heads as k, and two adjacent
        Concrete Inputs are the max seqlens.
        """
        out = []
        for op in cpu_ops:
            name = str(op.get("name", ""))
            if name.startswith("aten::") or "::" not in name:
                continue
            args = op.get("args") or {}
            dims = args.get("Input Dims") or []
            if len(dims) < 3:
                continue
            d_q, d_k, d_v = dims[0], dims[1], dims[2]
            if len(d_q) != 3 or len(d_k) != 3 or d_k != d_v:
                continue
            if d_q[2] != d_k[2] or d_q[1] < d_k[1]:
                continue
            ci = args.get("Concrete Inputs") or []
            for i in range(len(ci) - 1):
                a, b = str(ci[i]).strip(), str(ci[i + 1]).strip()
                if not (a.isdigit() and b.isdigit()):
                    continue
                q, kv = int(a), int(b)
                if 1 <= q <= d_q[0] and kv >= q:
                    out.append((op.get("ts", 0.0), q, kv))
                break
        return out


# ---------------------------------------------------------------------------
# Phase detector (prefill vs decode for LLM traces)
# ---------------------------------------------------------------------------

class PhaseDetector:
    """Detect prefill vs decode phase using ModelRunner dispatch function spans.

    Uses forward_extend / forward_decode time ranges from model_runner.py
    python_function events. Each marker is (start_ts, end_ts, phase, tid, pid).
    A module whose start time falls within a marker's [start, end] range is
    assigned that phase. CUDA graph replays are always decode (set elsewhere).
    """

    def detect_from_markers(self, roots: List[ModuleNode], phase_markers: List[Tuple]):
        """Tag modules using pre-extracted phase markers (start, end, phase, tid, pid)."""
        if not phase_markers:
            self._detect_from_cpu_ops(roots)
            return
        phase_markers_sorted = sorted(phase_markers, key=lambda m: m[0])
        self._tag_nodes_from_phases(roots, phase_markers_sorted)

    def _tag_nodes_from_phases(self, nodes: List[ModuleNode], phases: List[Tuple],
                               parent_phase: Optional[str] = None,
                               is_root: bool = True,
                               _phase_starts: Optional[List[float]] = None):
        if _phase_starts is None:
            _phase_starts = [p[0] for p in phases]
        for node in nodes:
            if parent_phase:
                node._phase = parent_phase  # type: ignore[attr-defined]
            elif not is_root:
                phase = self._find_enclosing_phase(node.ts, phases, _phase_starts)
                if phase:
                    node._phase = phase  # type: ignore[attr-defined]
            child_phase = getattr(node, "_phase", None) if not is_root else None
            self._tag_nodes_from_phases(
                node.children, phases,
                parent_phase=child_phase,
                is_root=False,
                _phase_starts=_phase_starts)

    @staticmethod
    def _find_enclosing_phase(ts: float, phases: List[Tuple],
                              phase_starts: List[float]) -> Optional[str]:
        """Find the phase marker whose [start, end] range contains *ts*."""
        idx = bisect.bisect_right(phase_starts, ts) - 1
        if idx < 0:
            return None
        start, end, phase, _, _ = phases[idx]
        if start <= ts <= end:
            return phase
        return None

    def _detect_from_cpu_ops(self, nodes: List[ModuleNode]):
        """Fall back to checking cpu_op names for prefill/decode keywords."""
        for node in nodes:
            prefill_count = sum(1 for op in node.cpu_ops if "prefill" in op.get("name", "").lower() or "extend" in op.get("name", "").lower())
            decode_count = sum(1 for op in node.cpu_ops if "decode" in op.get("name", "").lower())
            if prefill_count > decode_count:
                node._phase = "prefill"  # type: ignore[attr-defined]
            elif decode_count > prefill_count:
                node._phase = "decode"  # type: ignore[attr-defined]
            self._detect_from_cpu_ops(node.children)


# ---------------------------------------------------------------------------
# Model info text generator (from trace module roots, no re-load)
# ---------------------------------------------------------------------------

def _generate_model_info_html(xlsx_path: str,
                              output_html: Optional[str] = None,
                              serve: bool = False,
                              port: int = 8765
                              ) -> Optional[str]:
    """Generate interactive module tree HTML from an analysis.xlsx using visualize_module_tree.py.

    Returns the output HTML path on success, or None on failure.
    If serve=True, starts an HTTP server after generating the HTML.
    """
    if not xlsx_path or not os.path.isfile(xlsx_path):
        return None

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from visualize_module_tree import main as visualize_main
    except ImportError as e:
        logger.warning("visualize_module_tree not available: %s", e)
        return None

    if output_html is None:
        output_html = os.path.join(
            os.path.dirname(os.path.abspath(xlsx_path)) or ".",
            "module_tree.html")

    try:
        visualize_main(xlsx_path, output_html, serve=serve, port=port)
        if os.path.isfile(output_html):
            return output_html
    except Exception as e:
        logger.warning("Failed to generate module tree HTML: %s", e)

    return None


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

class ReportGenerator:
    """Generate console and Excel reports from module stats."""

    def print_layer_detail(self, stats_list: List[ModuleStats], mode: str,
                           detail_module: str, module_index: Optional[int] = None):
        """Print kernel-by-kernel detail for a specific module type (one representative instance).

        Shows the full sequence of kernels in time order — the repetitive pattern within a layer.
        """
        # Find matching module instances
        matches: List[ModuleStats] = []
        self._find_modules(stats_list, detail_module, matches)

        if not matches:
            print(f"\nNo modules matching '{detail_module}' found.")
            return

        # Pick the instance to show
        if module_index is not None:
            target = [m for m in matches if m.instance_id == module_index]
            if not target:
                print(f"\nInstance {module_index} not found for '{detail_module}'. "
                      f"Available: {sorted(set(m.instance_id for m in matches))}")
                return
            selected = self._pick_detail_instance(target, mode, module_index)
            if len(target) > 1:
                n_stub = sum(1 for s in target
                             if self._is_graph_comm_stub(s, mode))
                pick_reason = (f"user-specified id={module_index}, "
                               f"best of {len(target)} variants"
                               + (f" ({n_stub} stub(s) skipped)" if n_stub else ""))
            else:
                pick_reason = "user-specified"
        else:
            # Pick instance closest to median (most representative)
            selected, pick_reason = self._pick_median_instance(matches, mode)

        # Collect all kernel details from this module and its descendants, in time order
        all_details = self._collect_all_details(selected)
        all_details.sort(key=lambda d: d.ts)

        time_val = selected.total_kernel_time if mode == "full" else selected.total_cpu_op_time

        # Compute stats across all instances for context
        all_times = [(m.total_kernel_time if mode == "full" else m.total_cpu_op_time)
                     for m in matches]
        mean_t, std_t, min_t, max_t, _ = ReportGenerator._time_stats(all_times)

        # Compute wall time (last end - first start) vs sum of durations
        sum_dur = sum(d.duration for d in all_details)
        if all_details:
            wall_start = min(d.ts for d in all_details)
            wall_end = max(d.ts + d.duration for d in all_details)
            wall_time = wall_end - wall_start
        else:
            wall_time = 0

        print(f"\n{'='*100}")
        print(f"  Layer Detail: {selected.name}  [{len(all_details)} items]")
        print(f"  Kernel sum: {sum_dur:,.0f} us  |  Wall time: {wall_time:,.0f} us  "
              f"(overlap: {sum_dur - wall_time:,.0f} us)")
        print(f"  Selected: {pick_reason}  |  "
              f"All {len(matches)} instances: mean={mean_t:,.0f} std={std_t:,.0f} "
              f"min={min_t:,.0f} max={max_t:,.0f}")
        phase = getattr(selected, 'phase', '')
        if phase:
            print(f"  Phase: {phase}")
        print(f"{'='*100}")
        has_dims = any(d.input_dims for d in all_details)
        if has_dims:
            print(f"  {'#':>4s}  {'Duration (us)':>13s}  {'% wall time':>6s}  {'Category':>15s}  {'Module':30s}  {'Kernel Name':50s}  Input Dims")
            print(f"  {'-'*4}  {'-'*13}  {'-'*6}  {'-'*15}  {'-'*30}  {'-'*50}  {'-'*40}")
        else:
            print(f"  {'#':>4s}  {'Duration (us)':>13s}  {'% wall time':>6s}  {'Category':>15s}  {'Module':30s}  Kernel Name")
            print(f"  {'-'*4}  {'-'*13}  {'-'*6}  {'-'*15}  {'-'*30}  {'-'*50}")

        for i, d in enumerate(all_details, 1):
            pct = d.duration / wall_time * 100 if wall_time > 0 else 0
            leaf = d.module_path.rsplit("/", 1)[-1] if "/" in d.module_path else d.module_path
            kname = d.name[:80]
            if has_dims:
                dims = d.input_dims[:60] if d.input_dims else ""
                print(f"  {i:4d}  {d.duration:13,.1f}  {pct:5.1f}%  {d.category:>15s}  {leaf:30s}  {kname:50s}  {dims}")
            else:
                print(f"  {i:4d}  {d.duration:13,.1f}  {pct:5.1f}%  {d.category:>15s}  {leaf:30s}  {kname}")

    def _pick_median_instance(self, matches: List[ModuleStats],
                              mode: str) -> Tuple[ModuleStats, str]:
        """Pick the instance at the median position by total time.

        Deduplicates by instance_id first so median reflects unique layers,
        not repeated forward passes.
        """
        deduped = self._dedup_by_instance_id(matches, mode)
        if len(deduped) == 1:
            return deduped[0], f"only instance (id={deduped[0].instance_id})"
        mid = len(deduped) // 2
        pick = deduped[mid]
        t = pick.total_kernel_time if mode == "full" else pick.total_cpu_op_time
        return pick, (f"median position (id={pick.instance_id}, "
                      f"{t:,.0f} us, pos {mid+1}/{len(deduped)})")

    def _find_modules(self, stats_list: List[ModuleStats], module_type: str,
                      out: List[ModuleStats]):
        for s in stats_list:
            if s.module_type == module_type:
                out.append(s)
            self._find_modules(s.children_stats, module_type, out)

    def _collect_all_details(self, stats: ModuleStats) -> List[KernelDetail]:
        """Collect kernel details from this node and all descendants."""
        result = list(stats.kernel_details)
        for child in stats.children_stats:
            result.extend(self._collect_all_details(child))
        return result

    def print_type_summary(self, stats_list: List[ModuleStats], mode: str,
                           max_detail_modules: int = 3,
                           detail_modules: Optional[List[str]] = None,
                           stable_detail_sheet_names: bool = False):
        """Print summary matching the Summary tab: metrics, categories, detail tabs."""
        grand_total = sum(
            (s.total_kernel_time if mode == "full" else s.total_cpu_op_time)
            for s in stats_list)

        # Build wrapper chains and type totals for hierarchy display
        wrapper_types: set = set()
        type_children_map: Dict[str, set] = {}
        top_type_names: set = set()
        root_chains: Dict[str, List[str]] = {}
        type_totals: Dict[str, float] = defaultdict(float)
        if not detail_modules:
            top_type_names, root_chains, type_totals, wrapper_types, type_children_map = \
                self._select_max_detail_modules(stats_list, mode, max_detail_modules)
        else:
            top_type_names = set(detail_modules)

        _, variant_aggregates = self._compute_variant_aggregates(stats_list, mode)

        def _lookup_variants(mtype: str, phase: str):
            info = variant_aggregates.get((mtype, phase))
            if info is not None:
                return info, phase
            info = variant_aggregates.get((mtype, ""))
            if info is not None:
                return info, ""
            return None, phase

        def _print_variant_rows(parent_indent: str, mtype: str, phase: str):
            if mtype not in top_type_names:
                return
            info, phase_used = _lookup_variants(mtype, phase)
            if not info:
                return
            variants = info["variants"]
            total_time = info["total_time"]
            total_count = info["total_count"]
            labeled_time = sum(vt for (_l, _s, vt, _c) in variants)
            labeled_count = sum(vc for (_l, _s, _t, vc) in variants)
            residual_time = max(0.0, total_time - labeled_time)
            residual_count = max(0, total_count - labeled_count)
            show_other = (residual_count > 0
                          and total_time > 0
                          and residual_time >= total_time * 0.01)
            total_rows = len(variants) + (1 if show_other else 0)
            for i, (vlabel, _sig, vtime, vcount) in enumerate(variants):
                connector = "└── " if i == total_rows - 1 else "├── "
                vpct = vtime / grand_total * 100 if grand_total > 0 else 0
                tab = self._format_detail_sheet_name(
                    mtype, phase_used, vlabel,
                    stable_detail_sheet_names=stable_detail_sheet_names)
                label = f"{parent_indent}    {connector}({vlabel}) {vcount}x"
                print(f"  {label:<45s} {vtime:>14,.1f} {vpct:>6.1f}%  {tab}")
            if show_other:
                vpct = residual_time / grand_total * 100 if grand_total > 0 else 0
                label = f"{parent_indent}    └── (other) {residual_count}x"
                print(f"  {label:<45s} {residual_time:>14,.1f} {vpct:>6.1f}%")

        # --- Section 1: Kernel Time Summary (with hierarchy) ---
        print("\n" + "=" * 90)
        print("  Kernel Time Summary")
        print("=" * 90)
        print(f"  {'Metric':<45s} {'Value (us)':>14s} {'%':>7s}  {'Detail Tab'}")
        print("  " + "-" * 85)
        print(f"  {'Total Kernel Time':<45s} {grand_total:>14,.1f} {'100.0%':>7s}")

        root_by_type: Dict[str, List[ModuleStats]] = defaultdict(list)
        for s in stats_list:
            root_by_type[s.module_type].append(s)
        sorted_root_types = sorted(
            root_by_type.items(),
            key=lambda x: -sum(
                (s.total_kernel_time if mode == "full" else s.total_cpu_op_time)
                for s in x[1]))
        for rtype, rlist in sorted_root_types:
            rtype_total = sum(
                (s.total_kernel_time if mode == "full" else s.total_cpu_op_time)
                for s in rlist)
            pct = rtype_total / grand_total * 100 if grand_total > 0 else 0
            chain = root_chains.get(rtype, [rtype])
            root_phase = self._infer_root_phase(rlist)
            root_tab = ""
            if rtype in top_type_names and len(chain) == 1:
                root_info, root_phase_used = _lookup_variants(rtype, root_phase)
                if root_info:
                    root_tab = self._format_detail_sheet_name(
                        rtype, root_phase_used, root_info["variants"][0][0],
                        stable_detail_sheet_names=stable_detail_sheet_names)
                else:
                    root_tab = self._format_detail_sheet_name(
                        rtype, root_phase, "",
                        stable_detail_sheet_names=stable_detail_sheet_names)
            print(f"  {rtype:<45s} {rtype_total:>14,.1f} {pct:>6.1f}%  {root_tab}")
            if len(chain) == 1:
                _print_variant_rows("", rtype, root_phase)
                continue
            scoped_totals: Dict[str, float] = defaultdict(float)
            self._collect_by_type_total(rlist, scoped_totals, mode)
            children = chain[1:]
            for i, ctype in enumerate(children):
                is_last = (i == len(children) - 1)
                connector = "└── " if is_last else "├── "
                ct = scoped_totals.get(ctype, 0)
                ct_pct = ct / grand_total * 100 if grand_total > 0 else 0
                label = f"    {connector}{ctype}"
                tab = ""
                if ctype in top_type_names:
                    child_info, child_phase_used = _lookup_variants(
                        ctype, root_phase)
                    if child_info:
                        tab = self._format_detail_sheet_name(
                            ctype, child_phase_used, child_info["variants"][0][0],
                            stable_detail_sheet_names=stable_detail_sheet_names)
                    else:
                        tab = self._format_detail_sheet_name(
                            ctype, root_phase, "",
                            stable_detail_sheet_names=stable_detail_sheet_names)
                print(f"  {label:<45s} {ct:>14,.1f} {ct_pct:>6.1f}%  {tab}")
                _print_variant_rows("    ", ctype, root_phase)

        # --- Section 2: Category breakdown ---
        global_cat_agg: Dict[str, List] = {}
        self._collect_global_category_agg(stats_list, global_cat_agg, mode)
        sorted_cats = sorted(global_cat_agg.items(), key=lambda x: -x[1][0])

        print("\n" + "=" * 90)
        print("  Kernel Category Breakdown")
        print("=" * 90)
        print(f"  {'Category':<20s} {'Count':>8s} {'Total (us)':>14s} {'Avg (us)':>12s} {'%':>8s}")
        print("  " + "-" * 64)
        for cat, (dur, cnt) in sorted_cats:
            pct = dur / grand_total * 100 if grand_total > 0 else 0
            avg = dur / cnt if cnt > 0 else 0
            print(f"  {cat:<20s} {cnt:>8,d} {dur:>14,.1f} {avg:>12,.1f} {pct:>7.1f}%")
        print()

    def _select_max_detail_modules(self, stats_list: List[ModuleStats], mode: str,
                             max_detail_modules: int) -> Tuple[set, Dict[str, List[str]],
                                                         Dict[str, float], set,
                                                         Dict[str, set]]:
        """Select detail tab types, prioritizing root chain leaves.

        Returns (top_type_names, root_chains, type_totals,
                 wrapper_types, type_children_map).
        """
        type_agg_flat: Dict[str, List[float]] = defaultdict(list)
        self._collect_by_type(stats_list, type_agg_flat, mode)
        sorted_types_flat = sorted(type_agg_flat.items(), key=lambda x: -sum(x[1]))
        wrapper_types = self._find_wrapper_types(stats_list, mode)
        type_children_map = self._build_type_children(stats_list)
        type_totals = {mtype: sum(times) for mtype, times in sorted_types_flat}

        # Build wrapper chains for each root module type
        root_types = {s.module_type for s in stats_list}
        root_chains: Dict[str, List[str]] = {}
        for rtype in root_types:
            chain = self._trace_wrapper_chain_full(
                rtype, wrapper_types, type_children_map, stats_list, mode)
            root_chains[rtype] = chain

        # Step 1: Reserve slots for each root chain's leaves.
        # A chain may have multiple leaves when a wrapper has several
        # significant child types (e.g. LinearDecoderLayer + AttentionDecoderLayer).
        # Chain leaves are the last element(s) — they get detail tabs even if
        # they are technically wrappers themselves.
        top_type_names: set = set()
        skip_types: set = set(wrapper_types)
        for rtype in root_types:
            chain = root_chains[rtype]
            if len(chain) <= 1:
                continue
            # All chain elements after the root are candidate leaves
            leaves = chain[1:]
            for leaf in leaves:
                if leaf not in top_type_names:
                    top_type_names.add(leaf)
                    skip_types.discard(leaf)
                    desc = self._all_descendant_types(leaf, type_children_map)
                    skip_types.update(desc)

        # Step 2: Fill remaining slots from sorted list
        for mtype, _ in sorted_types_flat:
            if len(top_type_names) >= max_detail_modules:
                break
            if mtype in skip_types:
                continue
            top_type_names.add(mtype)
            desc = self._all_descendant_types(mtype, type_children_map)
            skip_types.update(desc)

        return top_type_names, root_chains, type_totals, wrapper_types, type_children_map

    def _collect_by_type(self, stats_list: List[ModuleStats],
                         agg: Dict[str, List[float]], mode: str):
        for s in stats_list:
            time_val = s.total_kernel_time if mode == "full" else s.total_cpu_op_time
            agg[s.module_type].append(time_val)
            self._collect_by_type(s.children_stats, agg, mode)

    def _collect_by_type_total(self, stats_list: List[ModuleStats],
                               agg: Dict[str, float], mode: str):
        """Collect total time per module type (summed, not list)."""
        for s in stats_list:
            time_val = s.total_kernel_time if mode == "full" else s.total_cpu_op_time
            agg[s.module_type] += time_val
            self._collect_by_type_total(s.children_stats, agg, mode)

    @staticmethod
    def _infer_root_phase(rlist: List[ModuleStats]) -> str:
        """Return the dominant phase for a group of root-level stats.

        Checks the root stats first; if they have no phase (common for
        wrapper modules like DeepseekV2Model), falls back to the majority
        phase of their immediate children.
        """
        for s in rlist:
            p = getattr(s, "phase", "")
            if p:
                return p
        from collections import Counter
        child_phases = Counter()
        for s in rlist:
            for c in s.children_stats:
                p = getattr(c, "phase", "")
                if p:
                    child_phases[p] += 1
        if child_phases:
            return child_phases.most_common(1)[0][0]
        return ""

    def export_excel(self, stats_list: List[ModuleStats], mode: str,
                     output_path: str, max_detail_modules: int = 3,
                     detail_modules: Optional[List[str]] = None,
                     detail_instances: Optional[List[int]] = None,
                     stable_detail_sheet_names: bool = False,
):
        """Export analysis to Excel workbook."""
        try:
            import openpyxl
            import openpyxl.worksheet.properties
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill
        except ImportError:
            logger.error("openpyxl not installed. Run: pip install openpyxl")
            return

        self.max_detail_modules = max_detail_modules

        if detail_instances and detail_modules:
            _dmods = list(detail_modules)
            if len(_dmods) > 1 and len(_dmods) != len(detail_instances):
                msg = (
                    "With more than one --detail-module name, --detail-instance "
                    "must list the same number of integers (one per tab, in order). "
                    "Example: --detail-module Qwen3_5LinearDecoderLayer "
                    "Qwen3_5AttentionDecoderLayer Qwen3_5AttentionDecoderLayer "
                    "--detail-instance 1 3 4. "
                    "For one module type with several instances, use a single "
                    "--detail-module: --detail-module Qwen3_5AttentionDecoderLayer "
                    "--detail-instance 1 3 4 5. "
                    "Repeat a module name on --detail-module to open multiple tabs "
                    "for that type (paired with matching --detail-instance lengths)."
                )
                logger.error(msg)
                print(f"ERROR: {msg}", file=sys.stderr)
                return

        wb = Workbook()
        header_font = Font(bold=True)
        header_fill = PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid")
        title_font = Font(bold=True, size=12)

        # Pre-compute grand total and category breakdown (used by Summary + Overview)
        grand_total = sum(
            (s.total_kernel_time if mode == "full" else s.total_cpu_op_time)
            for s in stats_list)
        total_kernel_count = sum(
            s.kernel_count if mode == "full" else s.cpu_op_count
            for s in stats_list)
        # Aggregate kernel categories across entire tree
        global_cat_agg: Dict[str, List] = {}
        self._collect_global_category_agg(stats_list, global_cat_agg, mode)

        # Pre-compute detail tab selection (needed by Summary tab and detail sheets)
        if detail_modules:
            detail_module_order = list(detail_modules)
            top_type_names = set(detail_module_order)
        else:
            detail_module_order = None
            top_type_names, _, _, _, _ = \
                self._select_max_detail_modules(stats_list, mode, max_detail_modules)

        # Pre-compute A/B/C structural variants per (module_type, phase). These
        # drive both the Summary tab's variant rows and the per-variant detail
        # sheets so that labels stay consistent.
        variant_labels, variant_aggregates = self._compute_variant_aggregates(
            stats_list, mode)

        # --- Summary tab (written after detail_sheet_names is built) ---
        ws_summary = wb.active
        ws_summary.title = "Summary"

        # --- Overview sheet (hierarchical type tree, with % of Parent + stats) ---
        ws_ov = wb.create_sheet(title="Overview")
        type_headers = ["Module Type", "Depth", "Count",
                        "Mean (us)", "Std (us)", "Min (us)", "Max (us)",
                        "Total (us)", "% of Parent", "Top Kernel"]
        for col, h in enumerate(type_headers, 1):
            cell = ws_ov.cell(row=1, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill

        # Build hierarchical type summary
        root_by_type: Dict[str, List[ModuleStats]] = defaultdict(list)
        for s in stats_list:
            root_by_type[s.module_type].append(s)
        sorted_root_types = sorted(
            root_by_type.items(),
            key=lambda x: -sum(
                (s.total_kernel_time if mode == "full" else s.total_cpu_op_time)
                for s in x[1]))
        type_row = 2
        for rtype, rlist in sorted_root_types:
            # Detect structural variants among root instances
            _sig_groups: Dict[frozenset, List[ModuleStats]] = defaultdict(list)
            for s in rlist:
                _sig_groups[self._children_signature(s)].append(s)
            # Filter to significant variants (>= 10% of total instances)
            min_count = max(1, len(rlist) // 10)
            sig_variants = {k: v for k, v in _sig_groups.items()
                            if len(v) >= min_count}
            if not sig_variants:
                sig_variants = _sig_groups
            if len(sig_variants) <= 1:
                root_times = [(s.total_kernel_time if mode == "full"
                               else s.total_cpu_op_time) for s in rlist]
                rep = next((s for s in rlist if s.instance_id == 1), rlist[0])
                rep_time = (rep.total_kernel_time if mode == "full"
                            else rep.total_cpu_op_time)
                root_rep_kernel = self._get_rep_kernel(rep, mode)
                self._write_type_row(ws_ov, type_row, rtype, 0, len(rlist),
                                     root_times, grand_total, bold=True,
                                     rep_kernel=root_rep_kernel)
                type_row += 1
                if rep.children_stats:
                    type_row, _ = self._write_children_hierarchy(
                        ws_ov, rep, mode, type_row, rep_time, rlist)
            else:
                sorted_variants = sorted(
                    sig_variants.values(), key=lambda g: -len(g))
                for vi, vlist in enumerate(sorted_variants):
                    vlabel = chr(ord('A') + vi)
                    vtimes = [(s.total_kernel_time if mode == "full"
                               else s.total_cpu_op_time) for s in vlist]
                    deduped_v = self._dedup_by_instance_id(vlist, mode)
                    vrep = deduped_v[len(deduped_v) // 2]
                    vrep_time = (vrep.total_kernel_time if mode == "full"
                                 else vrep.total_cpu_op_time)
                    vrep_kernel = self._get_rep_kernel(vrep, mode)
                    vlbl = f"{rtype} ({vlabel}: {vrep.name})"
                    self._write_type_row(
                        ws_ov, type_row, vlbl, 0, len(vlist),
                        vtimes, grand_total, bold=True,
                        rep_kernel=vrep_kernel)
                    type_row += 1
                    if vrep.children_stats:
                        type_row, _ = self._write_children_hierarchy(
                            ws_ov, vrep, mode, type_row, vrep_time, vlist)
        ws_ov.column_dimensions["A"].width = 40
        ws_ov.column_dimensions["J"].width = 80

        # --- Module Tree tab (full tree with collapsible outline groups) ---
        ws_tree = wb.create_sheet(title="Module Tree")
        # Outline settings: collapse buttons at top of group (summaryBelow=False)
        ws_tree.sheet_properties.outlinePr = openpyxl.worksheet.properties.Outline(
            summaryBelow=False, summaryRight=False)
        tree_headers = ["Module", "Total Time (us)", "Kernels/Ops",
                        "Breakdown", "Phase"]
        for col, h in enumerate(tree_headers, 1):
            cell = ws_tree.cell(row=1, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill
        tree_row = 2
        seen_tree_roots: set = set()
        tree_root_stats: List[ModuleStats] = []
        for s in stats_list:
            key = (s.module_type, s.instance_id)
            if key in seen_tree_roots:
                continue
            seen_tree_roots.add(key)
            tree_root_stats.append(s)
            tree_row = self._write_tree_rows(ws_tree, s, mode, tree_row, 0)
        ws_tree.column_dimensions["A"].width = 50
        ws_tree.column_dimensions["D"].width = 60

        # --- GPU Kernels sheet: global kernel name aggregation ---
        ws3 = wb.create_sheet(title="GPU Kernels")
        bd_headers = ["Kernel Name", "Category", "Total Duration (us)",
                       "Count", "Avg (us)", "% of Total", "Module Types"]
        for col, h in enumerate(bd_headers, 1):
            cell = ws3.cell(row=1, column=col, value=h)
            cell.font = header_font
            cell.fill = header_fill
        bd_row = 2
        bd_row = self._write_kernel_name_breakdown(ws3, stats_list, mode, bd_row,
                                                   grand_total)
        ws3.column_dimensions["A"].width = 80
        ws3.column_dimensions["G"].width = 50

        # --- Per-module-type detail sheets ---
        type_agg_flat: Dict[str, List[float]] = defaultdict(list)
        self._collect_by_type(stats_list, type_agg_flat, mode)
        type_total_time = {mtype: sum(times) for mtype, times in type_agg_flat.items()}
        # Seed detail-sheet representatives from the Module Tree instances so
        # that the detail tab numbers match the tree.  _find_median_instance
        # only fills types not already present.
        seen_types: Dict[Tuple[str, str, frozenset], ModuleStats] = {}
        seen_tree_types = set()
        root_module_types = {s.module_type for s in stats_list}
        for s in stats_list:
            if (s.module_type, s.instance_id) in seen_tree_roots:
                self._collect_tree_instances(s, seen_types,
                                            skip_types=root_module_types)
                seen_tree_types.add(s.module_type)
        self._find_median_instance_per_type(stats_list, seen_types, mode,
                                            force_types=top_type_names)
        # Drop rare variants (those not in variant_labels for (mtype, phase)
        # groups that have >= 2 significant variants) so they don't get their
        # own detail sheet.
        _grouped_sigs: Dict[Tuple[str, str], List[frozenset]] = defaultdict(list)
        for mtype, phase, sig in seen_types:
            _grouped_sigs[(mtype, phase)].append(sig)
        _rare_keys: List[Tuple[str, str, frozenset]] = []
        for (mtype, phase), sigs in _grouped_sigs.items():
            if (mtype, phase) not in variant_aggregates:
                continue  # group has 0 or 1 significant variants — keep all
            significant_sigs = {v[1] for v in
                                variant_aggregates[(mtype, phase)]["variants"]}
            for sg in sigs:
                if sg not in significant_sigs:
                    _rare_keys.append((mtype, phase, sg))
        for key in _rare_keys:
            seen_types.pop(key, None)
        # When --detail-instance is specified, collect those specific instances
        # and skip the normal variant-based sheets for their types.
        instance_override_types: set = set()
        instance_detail_list: List[Tuple[ModuleStats, str]] = []
        if detail_instances:
            all_by_type_for_inst: Dict[str, List[ModuleStats]] = defaultdict(list)
            # Search the full filtered stats tree (not just Module Tree roots)
            # so --detail-instance finds every CUDA graph variant.
            self._collect_instances_by_type(stats_list, all_by_type_for_inst)
            inst_ids = list(detail_instances)
            used_sheet_titles: set = set()

            def _append_instance_sheet(s: ModuleStats) -> None:
                phase = getattr(s, "phase", "")
                if stable_detail_sheet_names:
                    base = f"{s.name}"
                else:
                    phase_suffix = f" ({phase[:3]})" if phase else ""
                    base = f"{s.name}{phase_suffix}"
                sname = self._ensure_unique_excel_sheet_name(base[:31], used_sheet_titles)
                instance_detail_list.append((s, sname))

            if detail_module_order is not None:
                instance_override_types = set(detail_module_order)
                n_m, n_i = len(detail_module_order), len(inst_ids)
                if n_m == n_i:
                    occ: Dict[Tuple[str, int], int] = defaultdict(int)
                    for mtype, iid in zip(detail_module_order, inst_ids):
                        cands = [s for s in all_by_type_for_inst.get(mtype, [])
                                 if s.instance_id == iid]
                        if not cands:
                            print(f"  WARNING: no module {mtype!r} instance_id={iid} "
                                  f"(skipped tab)")
                            continue
                        k = occ[(mtype, iid)]
                        occ[(mtype, iid)] += 1
                        s = self._pick_detail_instance(cands, mode, iid, k)
                        _append_instance_sheet(s)
                else:
                    mtype = detail_module_order[0]
                    requested = set(inst_ids)
                    matches = [s for s in all_by_type_for_inst.get(mtype, [])
                               if s.instance_id in requested]
                    if matches:
                        by_id: Dict[int, List[ModuleStats]] = defaultdict(list)
                        for s in matches:
                            by_id[s.instance_id].append(s)
                        for iid in inst_ids:
                            cands = by_id.get(iid)
                            if cands:
                                _append_instance_sheet(
                                    self._pick_detail_instance(cands, mode, iid))
                            else:
                                print(f"  WARNING: instance ID {iid} not found for "
                                      f"{mtype!r}")
            else:
                requested = set(inst_ids)
                for mtype in top_type_names:
                    matches = [s for s in all_by_type_for_inst.get(mtype, [])
                               if s.instance_id in requested]
                    if matches:
                        instance_override_types.add(mtype)
                        by_id: Dict[int, List[ModuleStats]] = defaultdict(list)
                        for s in matches:
                            by_id[s.instance_id].append(s)
                        for iid in sorted(by_id):
                            _append_instance_sheet(
                                self._pick_detail_instance(by_id[iid], mode, iid))
                not_found = requested - {s.instance_id for s, _ in instance_detail_list}
                if not_found:
                    print(f"  WARNING: instance IDs not found: {sorted(not_found)}")

        # Build detail_sheet_names lookup: (mtype, phase, vlabel) -> sheet name
        # with instance_id embedded so tab names match the Module Tree.
        detail_sheet_names: Dict[Tuple[str, str, str], str] = {}
        for (mtype, phase, sig), rep_stats in seen_types.items():
            vlabel = variant_labels.get((mtype, phase, sig), "")
            sname = self._format_detail_sheet_name(
                mtype, phase, vlabel, instance_id=rep_stats.instance_id,
                stable_detail_sheet_names=stable_detail_sheet_names)
            detail_sheet_names[(mtype, phase, vlabel)] = sname

        # Now write the Summary tab (deferred so detail_sheet_names is available)
        summary_last_row = self._write_summary_tab(
            ws_summary, stats_list, mode, grand_total,
            total_kernel_count, global_cat_agg,
            header_font, header_fill, title_font,
            top_type_names, variant_aggregates,
            detail_sheet_names=detail_sheet_names,
            stable_detail_sheet_names=stable_detail_sheet_names)

        # Sort detail tabs by total kernel time descending (highest % first)
        sorted_detail_items = sorted(
            seen_types.items(),
            key=lambda item: -type_total_time.get(item[0][0], 0))
        # Append user-specified instance sheets
        for inst_stats, sname in instance_detail_list:
            sorted_detail_items.append(
                ((inst_stats.module_type, getattr(inst_stats, "phase", ""),
                  frozenset()), inst_stats))
        for (mtype, phase, sig), rep_stats in sorted_detail_items:
            if mtype not in top_type_names:
                continue
            # Skip variant-based sheets for types with user-specified instances
            if mtype in instance_override_types and sig != frozenset():
                continue
            if mtype in instance_override_types:
                sheet_name = [sn for s, sn in instance_detail_list
                              if s is rep_stats][0]
            else:
                vlabel = variant_labels.get((mtype, phase, sig), "")
                sheet_name = detail_sheet_names.get(
                    (mtype, phase, vlabel),
                    self._format_detail_sheet_name(
                        mtype, phase, vlabel,
                        instance_id=rep_stats.instance_id,
                        stable_detail_sheet_names=stable_detail_sheet_names))
            ws_det = wb.create_sheet(title=sheet_name)
            all_details = self._collect_all_details(rep_stats)
            all_details.sort(key=lambda d: d.ts)

            # Compute wall time and sum of durations
            sum_dur = sum(d.duration for d in all_details)
            if all_details:
                wall_start = min(d.ts for d in all_details)
                wall_end = max(d.ts + d.duration for d in all_details)
                wall_time = wall_end - wall_start
            else:
                wall_time = 0

            # Row 1: module / kernel count / parent path (Module Tree alignment)
            phase_label = f" [{phase}]" if phase else ""
            parent_path = getattr(rep_stats, "parent_tree_path", "") or ""
            ws_det.cell(row=1, column=1,
                        value=f"{rep_stats.name}{phase_label}").font = Font(
                            bold=True, size=12)
            ws_det.cell(row=1, column=2, value=len(all_details)).font = Font(
                bold=True, size=12)
            ws_det.cell(row=1, column=3, value=parent_path if parent_path else "(root)")
            ws_det.cell(row=2, column=1,
                        value=f"Kernel sum: {sum_dur:,.0f} us  |  "
                              f"Wall time: {wall_time:,.0f} us  |  "
                              f"Overlap: {sum_dur - wall_time:,.0f} us  "
                              f"(% uses wall time)")
            _formula_font = Font(italic=True, color="666666")
            ws_det.cell(row=3, column=1,
                        value="gemm / moe:").font = _formula_font
            ws_det.cell(row=3, column=2,
                        value="TFLOP = 2*M*K*N / 1e12").font = _formula_font
            ws_det.cell(row=4, column=1,
                        value="attention:").font = _formula_font
            ws_det.cell(row=4, column=2,
                        value="TFLOP = 2*Sq*Skv*H*(dqk+dv) / 1e12").font = _formula_font
            ws_det.cell(row=5, column=1,
                        value="throughput:").font = _formula_font
            ws_det.cell(row=5, column=2,
                        value="TFLOPs = TFLOP / (Duration_us / 1e6)").font = _formula_font

            # Category summary table (rows 7+)
            cat_agg: Dict[str, float] = defaultdict(float)
            for d in all_details:
                cat_agg[d.category] += d.duration
            sorted_cats = sorted(cat_agg.items(), key=lambda x: -x[1])
            cat_total = sum(cat_agg.values())

            cur_row = 7
            for lbl, col_idx in [("Category", 1), ("Percentage (%)", 2),
                                 ("Total Duration (us)", 3)]:
                cell = ws_det.cell(row=cur_row, column=col_idx, value=lbl)
                cell.font = header_font
                cell.fill = header_fill
            cur_row += 1
            for cat, dur in sorted_cats:
                pct_cat = dur / cat_total * 100 if cat_total > 0 else 0
                ws_det.cell(row=cur_row, column=1, value=cat)
                ws_det.cell(row=cur_row, column=2, value=f"{pct_cat:.0f}%")
                ws_det.cell(row=cur_row, column=3, value=round(dur, 1))
                cur_row += 1
            ws_det.cell(row=cur_row, column=1, value="Total").font = Font(bold=True)
            ws_det.cell(row=cur_row, column=2, value="100%").font = Font(bold=True)
            ws_det.cell(row=cur_row, column=3, value=round(cat_total, 1)).font = Font(bold=True)
            cur_row += 2  # blank row before kernel list

            # Kernel detail headers
            det_headers = [
                "Module", "Input Dims", "Kernel Name",
                "Duration (us)", "% of wall time", "Category",
                "Formula", "TFLOP", "TFLOPs", "Source",
            ]
            for col, h in enumerate(det_headers, 1):
                cell = ws_det.cell(row=cur_row, column=col, value=h)
                cell.font = header_font
                cell.fill = header_fill
            cur_row += 1
            detail_truncated = len(all_details) > MAX_ROWS_PER_TAB
            for i, d in enumerate(all_details[:MAX_ROWS_PER_TAB], 1):
                pct = d.duration / wall_time * 100 if wall_time > 0 else 0
                leaf = d.module_path.rsplit("/", 1)[-1] if "/" in d.module_path else d.module_path
                _, tflop, tflops, formula = _detail_flops_and_tflop_metrics(d)
                ws_det.cell(row=cur_row, column=1, value=leaf)
                ws_det.cell(row=cur_row, column=2, value=d.input_dims)
                ws_det.cell(row=cur_row, column=3, value=d.name)
                ws_det.cell(row=cur_row, column=4, value=round(d.duration, 1))
                ws_det.cell(row=cur_row, column=5, value=round(pct, 1))
                ws_det.cell(row=cur_row, column=6, value=d.category)
                if formula:
                    ws_det.cell(row=cur_row, column=7, value=formula)
                if tflop is not None:
                    ws_det.cell(row=cur_row, column=8, value=round(tflop, 6))
                if tflops is not None:
                    ws_det.cell(row=cur_row, column=9, value=round(tflops, 3))
                ws_det.cell(row=cur_row, column=10, value=d.source_path)
                cur_row += 1
            if detail_truncated:
                ws_det.cell(row=cur_row, column=1,
                            value=f"... truncated at {MAX_ROWS_PER_TAB} rows")
            ws_det.column_dimensions["A"].width = 35
            ws_det.column_dimensions["B"].width = 60
            ws_det.column_dimensions["C"].width = 80
            ws_det.column_dimensions["G"].width = 24
            ws_det.column_dimensions["J"].width = 70

        wb.save(output_path)
        print(f"\nExcel report saved to: {output_path}")

    @staticmethod
    def _time_stats(times: List[float]) -> Tuple[float, float, float, float, float]:
        """Compute mean, std, min, max, total from a list of times."""
        n = len(times)
        total = sum(times)
        if n == 0:
            return 0, 0, 0, 0, 0
        mean = total / n
        if n > 1:
            variance = sum((t - mean) ** 2 for t in times) / (n - 1)
            std = math.sqrt(variance)
        else:
            std = 0
        return mean, std, min(times), max(times), total

    @staticmethod
    def _top_kernel_name(stats: ModuleStats) -> Tuple[str, float]:
        """Find the kernel name with the highest total duration from self kernels.

        Returns (kernel_name, total_duration).  Aggregates across all instances
        of the same kernel name within this module's own kernel_details.
        """
        if not stats.kernel_details:
            return "", 0.0
        by_name: Dict[str, float] = {}
        for d in stats.kernel_details:
            by_name[d.name] = by_name.get(d.name, 0.0) + d.duration
        if not by_name:
            return "", 0.0
        best_name = max(by_name, key=by_name.get)  # type: ignore[arg-type]
        return best_name, by_name[best_name]

    def _collect_global_category_agg(self, stats_list: List[ModuleStats],
                                     agg: Dict[str, List], mode: str):
        """Aggregate kernel categories globally: cat -> [total_dur, count]."""
        for s in stats_list:
            for d in s.kernel_details:
                entry = agg.get(d.category)
                if entry:
                    entry[0] += d.duration
                    entry[1] += 1
                else:
                    agg[d.category] = [d.duration, 1]
            self._collect_global_category_agg(s.children_stats, agg, mode)

    def _write_summary_tab(self, ws, stats_list: List[ModuleStats], mode: str,
                           grand_total: float, total_kernel_count: int,
                           global_cat_agg: Dict[str, List],
                           header_font, header_fill, title_font,
                           top_type_names: set,
                           variant_aggregates: Optional[Dict] = None,
                           detail_sheet_names: Optional[Dict] = None,
                           stable_detail_sheet_names: bool = False):
        """Write the Summary tab: kernel time summary with detail tabs, category breakdown.

        When a (module_type, phase) group has multiple A/B/C structural
        variants (computed in `_compute_variant_aggregates`), this tab expands
        the matching row into one sub-row per variant pointing at its
        dedicated detail sheet.
        """
        from openpyxl.styles import Font, PatternFill

        variant_aggregates = variant_aggregates or {}
        _dsn = detail_sheet_names or {}

        def _detail_name(mtype, phase, vlabel):
            return _dsn.get((mtype, phase, vlabel),
                            self._format_detail_sheet_name(
                                mtype, phase, vlabel,
                                stable_detail_sheet_names=stable_detail_sheet_names))

        # Build wrapper chains
        root_chains: Dict[str, List[str]] = {}
        wrapper_types = self._find_wrapper_types(stats_list, mode)
        type_children_map = self._build_type_children(stats_list)
        root_types = {s.module_type for s in stats_list}
        for rtype in root_types:
            chain = self._trace_wrapper_chain_full(
                rtype, wrapper_types, type_children_map, stats_list, mode)
            root_chains[rtype] = chain
        top_type_set = top_type_names

        def _lookup_variants(mtype: str, phase: str):
            """Look up variants for (mtype, phase) with fallback to empty phase.

            Root-level instances often have empty `phase` (the PhaseDetector
            only tags children), so variant_aggregates may be keyed under
            (mtype, "") while Summary's `_infer_root_phase` returns
            "prefill"/"decode" from the children.  Return (info, phase_used)
            where info is the aggregate dict and phase_used is what should be
            passed to `_format_detail_sheet_name` so the referenced sheet name
            matches what the detail-sheet loop actually creates.
            """
            info = variant_aggregates.get((mtype, phase))
            if info is not None:
                return info, phase
            info = variant_aggregates.get((mtype, ""))
            if info is not None:
                return info, ""
            return None, phase

        def _write_variant_rows(parent_indent: str, mtype: str, phase: str):
            """Emit one indented sub-row per A/B/C variant under a parent row.

            When the labeled variants don't cover the full (mtype, phase)
            group (rare signatures were filtered), emit a trailing "(other)"
            row so the children visibly account for the parent total.
            """
            nonlocal row
            if mtype not in top_type_set:
                return
            info, phase_used = _lookup_variants(mtype, phase)
            if not info:
                return
            variants = info["variants"]
            total_time = info["total_time"]
            total_count = info["total_count"]
            child_indent = parent_indent + "    "
            labeled_time = sum(vt for (_l, _s, vt, _c) in variants)
            labeled_count = sum(vc for (_l, _s, _t, vc) in variants)
            residual_time = max(0.0, total_time - labeled_time)
            residual_count = max(0, total_count - labeled_count)
            show_other = (residual_count > 0
                          and total_time > 0
                          and residual_time >= total_time * 0.01)
            total_rows = len(variants) + (1 if show_other else 0)
            for i, (label, _sig, vtime, vcount) in enumerate(variants):
                is_last = (i == total_rows - 1)
                connector = "└── " if is_last else "├── "
                vpct = vtime / grand_total * 100 if grand_total > 0 else 0
                detail_ref = _detail_name(mtype, phase_used, label)
                ws.cell(row=row, column=1,
                        value=f"{child_indent}{connector}({label}) {vcount}x")
                ws.cell(row=row, column=2, value=round(vtime, 1))
                ws.cell(row=row, column=3, value=f"{vpct:.1f}%")
                ws.cell(row=row, column=4, value=detail_ref)
                for c in range(1, 5):
                    ws.cell(row=row, column=c).font = Font(
                        italic=True, color="555555")
                row += 1
            if show_other:
                ws.cell(row=row, column=1,
                        value=f"{child_indent}└── (other) {residual_count}x")
                ws.cell(row=row, column=2, value=round(residual_time, 1))
                ws.cell(row=row, column=3,
                        value=f"{residual_time / grand_total * 100:.1f}%"
                              if grand_total > 0 else "")
                for c in range(1, 5):
                    ws.cell(row=row, column=c).font = Font(
                        italic=True, color="888888")
                row += 1

        row = 1

        # --- Section 1: Kernel Time Summary ---
        ws.cell(row=row, column=1, value="Metric").font = header_font
        ws.cell(row=row, column=2, value="Value (us)").font = header_font
        ws.cell(row=row, column=3, value="Percentage").font = header_font
        ws.cell(row=row, column=4, value="Detail Tab").font = header_font
        for c in range(1, 5):
            ws.cell(row=row, column=c).fill = header_fill
        row += 1

        ws.cell(row=row, column=1, value="Total Kernel Time")
        ws.cell(row=row, column=2, value=round(grand_total, 1))
        ws.cell(row=row, column=3, value="100.0%")
        ws.cell(row=row, column=1).font = Font(bold=True)
        row += 1

        root_by_type: Dict[str, List[ModuleStats]] = defaultdict(list)
        for s in stats_list:
            root_by_type[s.module_type].append(s)
        sorted_root_types = sorted(
            root_by_type.items(),
            key=lambda x: -sum(
                (s.total_kernel_time if mode == "full" else s.total_cpu_op_time)
                for s in x[1]))
        for rtype, rlist in sorted_root_types:
            rtype_total = sum(
                (s.total_kernel_time if mode == "full" else s.total_cpu_op_time)
                for s in rlist)
            pct = rtype_total / grand_total * 100 if grand_total > 0 else 0
            chain = root_chains.get(rtype, [rtype])
            root_phase = self._infer_root_phase(rlist)
            ws.cell(row=row, column=1, value=rtype)
            ws.cell(row=row, column=2, value=round(rtype_total, 1))
            ws.cell(row=row, column=3, value=f"{pct:.1f}%")
            # Reference detail tab when the root itself has a detail sheet AND
            # has no further wrapper-chain children to expand.
            if rtype in top_type_set and len(chain) == 1:
                root_info, root_phase_used = _lookup_variants(rtype, root_phase)
                if root_info:
                    first_label = root_info["variants"][0][0]
                    ws.cell(row=row, column=4,
                            value=_detail_name(
                                rtype, root_phase_used, first_label))
                else:
                    ws.cell(row=row, column=4,
                            value=_detail_name(
                                rtype, root_phase, ""))
            row += 1
            # Expand variants for root types with no chain (e.g. extend
            # DeepseekV4DecoderLayer → variants A/B).
            if len(chain) == 1:
                _write_variant_rows("", rtype, root_phase)
            else:
                scoped_totals: Dict[str, float] = defaultdict(float)
                self._collect_by_type_total(rlist, scoped_totals, mode)
                children = chain[1:]
                for i, ctype in enumerate(children):
                    is_last = (i == len(children) - 1)
                    connector = "└── " if is_last else "├── "
                    ct = scoped_totals.get(ctype, 0)
                    ct_pct = ct / grand_total * 100 if grand_total > 0 else 0
                    ws.cell(row=row, column=1, value=f"    {connector}{ctype}")
                    ws.cell(row=row, column=2, value=round(ct, 1))
                    ws.cell(row=row, column=3, value=f"{ct_pct:.1f}%")
                    if ctype in top_type_set:
                        # If the chain leaf has variants, point at the first
                        # variant tab; per-variant rows are emitted below.
                        child_info, child_phase_used = _lookup_variants(
                            ctype, root_phase)
                        if child_info:
                            first_label = child_info["variants"][0][0]
                            detail_ref = _detail_name(
                                ctype, child_phase_used, first_label)
                        else:
                            detail_ref = _detail_name(
                                ctype, root_phase, "")
                        ws.cell(row=row, column=4, value=detail_ref)
                        for c in range(1, 5):
                            ws.cell(row=row, column=c).font = Font(bold=True)
                    row += 1
                    # Indent variant rows under this chain child.
                    _write_variant_rows("    ", ctype, root_phase)

        row += 1  # blank row

        # --- Section 2: Category breakdown ---
        ws.cell(row=row, column=1, value="Category").font = header_font
        ws.cell(row=row, column=2, value="Count").font = header_font
        ws.cell(row=row, column=3, value="Total (us)").font = header_font
        ws.cell(row=row, column=4, value="Avg (us)").font = header_font
        ws.cell(row=row, column=5, value="Percentage").font = header_font
        for c in range(1, 6):
            ws.cell(row=row, column=c).fill = header_fill
        row += 1

        sorted_cats = sorted(global_cat_agg.items(), key=lambda x: -x[1][0])
        for cat, (dur, cnt) in sorted_cats:
            pct = dur / grand_total * 100 if grand_total > 0 else 0
            avg = dur / cnt if cnt > 0 else 0
            ws.cell(row=row, column=1, value=cat)
            ws.cell(row=row, column=2, value=cnt)
            ws.cell(row=row, column=3, value=round(dur, 1))
            ws.cell(row=row, column=4, value=round(avg, 1))
            ws.cell(row=row, column=5, value=f"{pct:.1f}%")
            row += 1

        # Column widths
        ws.column_dimensions["A"].width = 30
        ws.column_dimensions["B"].width = 18
        ws.column_dimensions["C"].width = 18
        ws.column_dimensions["D"].width = 25
        ws.column_dimensions["E"].width = 15

        return row

    def _write_type_row(self, ws, row: int, label: str, depth: int, count: int,
                        times: List[float], parent_time: float,
                        bold: bool = False, pct_total: Optional[float] = None,
                        rep_kernel: str = ""):
        """Write one row of the Overview hierarchy with stats columns.

        pct_total: if given, use this as the numerator for % of Parent
                   (for children: sum within one parent, not global total).
        rep_kernel: representative kernel name for this row.
        """
        from openpyxl.styles import Font
        mean, std, tmin, tmax, total = self._time_stats(times)
        pct_num = pct_total if pct_total is not None else total
        pct = pct_num / parent_time * 100 if parent_time > 0 else 0
        ws.cell(row=row, column=1, value=label)
        ws.cell(row=row, column=2, value=depth)
        ws.cell(row=row, column=3, value=count)
        ws.cell(row=row, column=4, value=round(mean, 1))
        ws.cell(row=row, column=5, value=round(std, 1))
        ws.cell(row=row, column=6, value=round(tmin, 1))
        ws.cell(row=row, column=7, value=round(tmax, 1))
        ws.cell(row=row, column=8, value=round(total, 1))
        ws.cell(row=row, column=9, value=round(pct, 1))
        ws.cell(row=row, column=10, value=rep_kernel)
        if bold:
            for c in range(1, 11):
                ws.cell(row=row, column=c).font = Font(bold=True)

    def _collect_all_of_type(self, stats_list: List[ModuleStats],
                            module_type: str) -> List[ModuleStats]:
        """Collect ALL instances of a module type across the entire tree."""
        result = []
        for s in stats_list:
            if s.module_type == module_type:
                result.append(s)
            result.extend(self._collect_all_of_type(s.children_stats, module_type))
        return result

    def _write_children_hierarchy(self, ws, rep: ModuleStats, mode: str,
                                  row: int, parent_time: float,
                                  all_stats: List[ModuleStats],
                                  max_depth: int = 5) -> Tuple[int, str]:
        """Recursively write children rows up to max_depth, with cross-instance stats.

        Returns (next_row, rep_kernel) where rep_kernel is the representative
        kernel name from the highest-time child (bubbled up for parent rows).
        """
        if not rep.children_stats:
            kname, _ = self._top_kernel_name(rep)
            return row, kname

        child_by_type: Dict[str, List[ModuleStats]] = defaultdict(list)
        for child in rep.children_stats:
            child_by_type[child.module_type].append(child)

        sorted_children = sorted(
            child_by_type.items(),
            key=lambda x: -sum(
                (c.total_kernel_time if mode == "full" else c.total_cpu_op_time)
                for c in x[1]))

        rep_self_time = (rep.self_kernel_time if mode == "full"
                         else rep.self_cpu_op_time)
        child_depth = rep.depth + 1

        # Track the highest-time child's representative kernel for bubbling up
        best_child_kernel = ""
        best_child_time = -1.0

        for ctype, clist_in_rep in sorted_children:
            cdepth = clist_in_rep[0].depth
            if cdepth > max_depth:
                continue
            all_of_type = self._collect_all_of_type(all_stats, ctype)
            if all_of_type:
                child_times = [(c.total_kernel_time if mode == "full" else c.total_cpu_op_time)
                               for c in all_of_type]
            else:
                child_times = [(c.total_kernel_time if mode == "full" else c.total_cpu_op_time)
                               for c in clist_in_rep]
            child_indent = "    " * cdepth + "├── "
            rep_child_total = sum(
                (c.total_kernel_time if mode == "full" else c.total_cpu_op_time)
                for c in clist_in_rep)

            # Recurse first to get child's rep_kernel before writing this row
            child_rep = next((c for c in clist_in_rep if c.instance_id == 1), clist_in_rep[0])
            child_rep_time = child_rep.total_kernel_time if mode == "full" else child_rep.total_cpu_op_time

            # For leaf children (no sub-children), use their own top kernel
            # For parent children, recurse to get bubbled-up kernel
            if not child_rep.children_stats:
                child_kernel, _ = self._top_kernel_name(child_rep)
            else:
                # Peek: the recursion below will write sub-rows and return the kernel
                # We need to write THIS row first, then recurse.
                # So compute the kernel from the highest-time grandchild.
                child_kernel = self._get_rep_kernel(child_rep, mode)

            self._write_type_row(ws, row, f"{child_indent}{ctype}",
                                 cdepth, len(child_times), child_times,
                                 parent_time, pct_total=rep_child_total,
                                 rep_kernel=child_kernel)
            row += 1

            row, _ = self._write_children_hierarchy(
                ws, child_rep, mode, row, child_rep_time, all_stats, max_depth)

            if rep_child_total > best_child_time:
                best_child_time = rep_child_total
                best_child_kernel = child_kernel

        # Add "(self)" row if self_time is significant (>0.5% of parent)
        if rep_self_time > 0 and parent_time > 0:
            self_pct = rep_self_time / parent_time * 100
            if self_pct >= 0.5:
                self_indent = "    " * child_depth + "└── "
                from openpyxl.styles import Font
                self_kernel, _ = self._top_kernel_name(rep)
                self._write_type_row(
                    ws, row, f"{self_indent}(self)", child_depth, 1,
                    [rep_self_time], parent_time, pct_total=rep_self_time,
                    rep_kernel=self_kernel)
                for c in range(1, 11):
                    ws.cell(row=row, column=c).font = Font(italic=True, color="888888")
                row += 1
                if rep_self_time > best_child_time:
                    best_child_kernel = self_kernel

        return row, best_child_kernel

    def _get_rep_kernel(self, stats: ModuleStats, mode: str) -> str:
        """Get representative kernel name by following the highest-time child type
        down the tree until a leaf is reached.

        Groups children by module_type (matching the Summary sheet's grouping)
        so that e.g. 4 WanUpBlock instances are summed together before comparing
        against self_time.
        """
        if not stats.children_stats:
            kname, _ = self._top_kernel_name(stats)
            return kname

        # Group children by type and sum their times
        child_by_type: Dict[str, List[ModuleStats]] = defaultdict(list)
        for c in stats.children_stats:
            child_by_type[c.module_type].append(c)

        best_type = ""
        best_type_time = 0.0
        best_type_rep: Optional[ModuleStats] = None
        for ctype, clist in child_by_type.items():
            type_total = sum(
                c.total_kernel_time if mode == "full" else c.total_cpu_op_time
                for c in clist)
            if type_total > best_type_time:
                best_type_time = type_total
                best_type = ctype
                best_type_rep = next(
                    (c for c in clist if c.instance_id == 1), clist[0])

        self_time = stats.self_kernel_time if mode == "full" else stats.self_cpu_op_time

        if self_time > best_type_time or best_type_rep is None:
            kname, _ = self._top_kernel_name(stats)
            return kname

        return self._get_rep_kernel(best_type_rep, mode)

    _TREE_MAX_ROWS = 5000

    def _write_tree_rows(self, ws, stats: ModuleStats, mode: str,
                         row: int, depth: int, max_depth: int = 3) -> int:
        """Write tree-structured rows with Excel outline grouping for collapse/expand."""
        if depth > max_depth:
            return row
        if row > self._TREE_MAX_ROWS + 1:
            ws.cell(row=row, column=1, value=f"... truncated at {self._TREE_MAX_ROWS} rows")
            return row + 1
        time_val = stats.total_kernel_time if mode == "full" else stats.total_cpu_op_time
        count = stats.kernel_count if mode == "full" else stats.cpu_op_count
        phase = getattr(stats, "phase", "")

        indent = ("    " * depth + "├── ") if depth > 0 else ""
        ws.cell(row=row, column=1, value=f"{indent}{stats.name}")
        ws.cell(row=row, column=2, value=round(time_val, 1))
        ws.cell(row=row, column=3, value=count)

        # Build breakdown string
        if time_val > 0 and stats.kernel_breakdown:
            parts = []
            sorted_cats = sorted(stats.kernel_breakdown.items(), key=lambda x: -x[1][0])
            for cat, (dur, cnt) in sorted_cats:
                if dur <= 0:
                    continue
                pct = dur / time_val * 100
                parts.append(f"{cat}: {dur:,.0f} us ({pct:.1f}%)")
            ws.cell(row=row, column=4, value=", ".join(parts))

        ws.cell(row=row, column=5, value=phase)

        # Set outline level for collapsible grouping (depth > 0 can be collapsed)
        if depth > 0:
            ws.row_dimensions[row].outline_level = min(depth, 8)  # Excel max = 8

        row += 1

        for child in stats.children_stats:
            row = self._write_tree_rows(ws, child, mode, row, depth + 1)

        return row

    @staticmethod
    def _find_wrapper_types(stats_list: List[ModuleStats], mode: str,
                            threshold: float = 0.8) -> set:
        """Find module types that are thin wrappers around a dominant child.

        A type is a wrapper if, in its representative instance, a single child
        type accounts for >threshold of its total time.  These are skipped in
        auto-selection to prefer the smaller repetitive unit.
        Applies transitively: if A wraps B wraps C, both A and B are skipped.

        Also treats a type as a wrapper if it has very few instances (<=2) and
        its children collectively account for >threshold of its time with at
        least one child type having multiple instances (the repetitive unit).
        This handles models like Qwen3_5MoeForCausalLM which has two child
        decoder layer types (Linear + Attention) that together account for
        nearly all the time.
        """
        # Collect one representative per type (first instance seen)
        reps: Dict[str, ModuleStats] = {}
        ReportGenerator._collect_first_instance(stats_list, reps)

        # Count instances per type across the tree
        type_counts: Dict[str, int] = defaultdict(int)
        ReportGenerator._count_instances(stats_list, type_counts)

        skip: set = set()
        for mtype, rep in reps.items():
            parent_time = (rep.total_kernel_time if mode == "full"
                           else rep.total_cpu_op_time)
            if parent_time <= 0 or not rep.children_stats:
                continue
            # Group children by type within this one instance
            child_by_type: Dict[str, float] = defaultdict(float)
            for c in rep.children_stats:
                ct = c.total_kernel_time if mode == "full" else c.total_cpu_op_time
                child_by_type[c.module_type] += ct

            # Original check: single dominant child
            for ctype, ctime in child_by_type.items():
                if ctime / parent_time > threshold:
                    skip.add(mtype)
                    break

            if mtype in skip:
                continue

            # Additional check: non-repetitive parent (<=2 instances) whose
            # children collectively dominate and include repetitive types.
            if type_counts.get(mtype, 0) <= 2:
                total_child_time = sum(child_by_type.values())
                has_repetitive_child = any(
                    type_counts.get(ct, 0) > 2 for ct in child_by_type)
                if (total_child_time / parent_time > threshold
                        and has_repetitive_child):
                    skip.add(mtype)

        return skip

    @staticmethod
    def _collect_first_instance(stats_list: List[ModuleStats],
                                out: Dict[str, ModuleStats]):
        """Collect first instance of each module type from the tree."""
        for s in stats_list:
            if s.module_type not in out:
                out[s.module_type] = s
            ReportGenerator._collect_first_instance(s.children_stats, out)

    @staticmethod
    def _count_instances(stats_list: List[ModuleStats],
                         out: Dict[str, int]):
        """Count total instances of each module type across the tree."""
        for s in stats_list:
            out[s.module_type] += 1
            ReportGenerator._count_instances(s.children_stats, out)

    @staticmethod
    def _build_type_children(stats_list: List[ModuleStats]) -> Dict[str, set]:
        """Build parent_type -> set of direct child types from the stats tree."""
        result: Dict[str, set] = defaultdict(set)
        for s in stats_list:
            for child in s.children_stats:
                result[s.module_type].add(child.module_type)
            child_map = ReportGenerator._build_type_children(s.children_stats)
            for ptype, ctypes in child_map.items():
                result[ptype].update(ctypes)
        return result

    @staticmethod
    def _all_descendant_types(mtype: str, type_children: Dict[str, set]) -> set:
        """Get all transitive descendant types of a given module type."""
        result: set = set()
        stack = list(type_children.get(mtype, set()))
        while stack:
            ct = stack.pop()
            if ct not in result:
                result.add(ct)
                stack.extend(type_children.get(ct, set()))
        return result

    @staticmethod
    def _trace_wrapper_chain(mtype: str, wrapper_types: set,
                             type_children: Dict[str, set],
                             stats_list: List[ModuleStats],
                             mode: str) -> str:
        """Follow wrapper chain from mtype to the first non-wrapper descendant."""
        chain = ReportGenerator._trace_wrapper_chain_full(
            mtype, wrapper_types, type_children, stats_list, mode)
        return chain[-1] if chain else mtype

    @staticmethod
    def _trace_wrapper_chain_full(mtype: str, wrapper_types: set,
                                  type_children: Dict[str, set],
                                  stats_list: List[ModuleStats],
                                  mode: str) -> List[str]:
        """Follow wrapper chain, returning the full list [mtype, child, ..., leaf].

        When a wrapper has multiple significant child types (e.g.
        Qwen3_5MoeForCausalLM with LinearDecoderLayer + AttentionDecoderLayer),
        all significant children are included in the chain.
        """
        reps: Dict[str, ModuleStats] = {}
        ReportGenerator._collect_first_instance(stats_list, reps)
        chain = [mtype]
        current = mtype
        visited: set = set()
        while current in wrapper_types and current not in visited:
            visited.add(current)
            rep = reps.get(current)
            if not rep or not rep.children_stats:
                break
            child_by_type: Dict[str, float] = defaultdict(float)
            for c in rep.children_stats:
                ct = c.total_kernel_time if mode == "full" else c.total_cpu_op_time
                child_by_type[c.module_type] += ct
            parent_time = (rep.total_kernel_time if mode == "full"
                           else rep.total_cpu_op_time)
            # Include all child types that account for >10% of parent time
            significant = sorted(
                ((ct, cname) for cname, ct in child_by_type.items()
                 if parent_time > 0 and ct / parent_time > 0.10),
                reverse=True)
            if not significant:
                break
            if len(significant) > 1:
                for _, cname in significant:
                    chain.append(cname)
                break  # multi-child wrapper: don't recurse further
            chain.append(significant[0][1])
            current = significant[0][1]
        return chain

    @staticmethod
    def _children_signature(stats: ModuleStats, depth: int = 2) -> frozenset:
        """Structural fingerprint from children module types (recursive to *depth*).

        Depth=2 captures grandchildren, so e.g. DeepseekV4DecoderLayer
        instances whose MQALayer children differ (C4Indexer vs Compressor)
        produce different signatures.

        For leaf modules (no children_stats) we fall back to the kernel
        category breakdown (category + count) so that synthetic CUDA-graph
        decode layers — which are named "Layer_X" and carry kernels
        directly — can be split into structural variants even when two
        variants share the same set of categories but differ in kernel
        counts (e.g. 27-kernel vs 43-kernel layers in DeepSeek-V4).
        """
        if depth <= 0:
            return frozenset()
        if not stats.children_stats:
            if stats.kernel_breakdown:
                return frozenset(
                    ("__kc__", cat, count)
                    for cat, (_dur, count) in stats.kernel_breakdown.items())
            return frozenset()
        from collections import Counter
        child_sigs = Counter()
        for c in stats.children_stats:
            sub = ReportGenerator._children_signature(c, depth - 1)
            child_sigs[(c.module_type, sub)] += 1
        return frozenset(child_sigs.items())

    @staticmethod
    def _collect_tree_instances(root_stats: ModuleStats,
                                out: Dict[Tuple[str, str, frozenset], ModuleStats],
                                skip_types: Optional[set] = None):
        """Collect first instance of each (module_type, phase, signature) from a tree.

        Walks the same tree that _write_tree_rows renders in the Module Tree
        tab, recording the first instance per (type, phase, structure) triple.
        These are used to seed the detail-sheet representatives so that detail
        tabs show the exact same instances visible in the tree.

        skip_types: module types to skip seeding (let median selection handle
        them instead — used for root-level types with many instances).

        Skips children of CudaGraphReplay nodes — those are synthetic layers
        where ordering is arbitrary; median selection picks better reps.
        """
        if not (skip_types and root_stats.module_type in skip_types):
            sig = ReportGenerator._children_signature(root_stats)
            key = (root_stats.module_type, getattr(root_stats, "phase", ""), sig)
            if key not in out and root_stats.kernel_count > 0:
                out[key] = root_stats
        if root_stats.module_type.startswith("CudaGraphReplay"):
            return
        for child in root_stats.children_stats:
            ReportGenerator._collect_tree_instances(child, out, skip_types)

    @staticmethod
    def _instance_time(stats: ModuleStats, mode: str) -> float:
        return stats.total_kernel_time if mode == "full" else stats.total_cpu_op_time

    @staticmethod
    def _is_graph_comm_stub(stats: ModuleStats, mode: str) -> bool:
        """True for CUDA graph allreduce/RMSNorm stub captures (~1 kernel, ~100% comm)."""
        if stats.kernel_count != 1:
            return False
        bd = stats.kernel_breakdown or {}
        comm = bd.get("communication", (0, 0))[0]
        t = ReportGenerator._instance_time(stats, mode)
        return t > 0 and comm >= t * 0.9

    @staticmethod
    def _moe_fraction(stats: ModuleStats, mode: str) -> float:
        bd = stats.kernel_breakdown or {}
        moe = bd.get("moe", (0, 0))[0]
        t = ReportGenerator._instance_time(stats, mode)
        return moe / t if t > 0 else 0.0

    @classmethod
    def _pick_detail_instance(cls, candidates: List[ModuleStats], mode: str,
                              instance_id: int, occurrence: int = 0) -> ModuleStats:
        """Pick one module among CUDA graph variants sharing an instance_id."""
        if len(candidates) == 1:
            return candidates[0]
        ranked = cls._rank_instances_by_time(candidates, mode)
        non_stub = [s for s in ranked if not cls._is_graph_comm_stub(s, mode)]
        pool = non_stub if non_stub else ranked
        moe_cands = [s for s in pool if cls._moe_fraction(s, mode) >= 0.4]
        linear_cands = [s for s in pool if cls._moe_fraction(s, mode) < 0.4]
        if moe_cands and linear_cands:
            # Hybrid models (e.g. Qwen3.5): odd layers MoE, even layers GDN/Linear.
            if instance_id % 2 == 1:
                profile_pool = sorted(
                    moe_cands, key=lambda s: -cls._instance_time(s, mode))
            else:
                profile_pool = sorted(
                    linear_cands, key=lambda s: -cls._instance_time(s, mode))
        else:
            profile_pool = pool
        return profile_pool[min(occurrence, len(profile_pool) - 1)]

    @staticmethod
    def _rank_instances_by_time(instances: List[ModuleStats],
                                mode: str) -> List[ModuleStats]:
        """Order duplicate instance_id matches: fullest variant first.

        Sort by total time, then kernel count, so CUDA graph stub captures
        (1 kernel, ~6 us allreduce) lose to full MoE/GDN paths (~200 us).
        """
        return sorted(
            instances,
            key=lambda s: (-ReportGenerator._instance_time(s, mode),
                           -s.kernel_count,
                           s.name))

    @staticmethod
    def _dedup_by_instance_id(instances: List[ModuleStats],
                              mode: str) -> List[ModuleStats]:
        """Keep one instance per unique instance_id (the one with most kernel time)."""
        best: Dict[int, ModuleStats] = {}
        for s in instances:
            prev = best.get(s.instance_id)
            if prev is None:
                best[s.instance_id] = s
            else:
                if ReportGenerator._instance_time(s, mode) > ReportGenerator._instance_time(prev, mode):
                    best[s.instance_id] = s
        return sorted(best.values(), key=lambda s: s.instance_id)

    def _find_median_instance_per_type(self, stats_list: List[ModuleStats],
                                       seen: Dict[Tuple[str, str, frozenset], ModuleStats],
                                       mode: str,
                                       force_types: Optional[set] = None):
        """Find median instance of each (module_type, phase, signature) triple.

        Groups by (module_type, phase) then sub-groups by structural signature
        so that structurally different instances (e.g. layers with C4Indexer vs
        Compressor) get separate representative instances and detail sheets.

        Within each group, deduplicates by instance_id (keeping the instance
        with the most kernels) so that median position reflects unique layers
        rather than repeated forward passes.

        Skips triples already present in *seen* (e.g. seeded from Module Tree).

        force_types: if given, always include these types even if they are leaf modules.
        """
        all_by_type: Dict[str, List[ModuleStats]] = defaultdict(list)
        self._collect_instances_by_type(stats_list, all_by_type)
        for mtype, instances in all_by_type.items():
            if not any(s.children_stats for s in instances):
                if not (force_types and mtype in force_types):
                    continue
            by_phase: Dict[str, List[ModuleStats]] = defaultdict(list)
            for s in instances:
                by_phase[getattr(s, "phase", "")].append(s)
            for phase, phase_instances in by_phase.items():
                by_sig: Dict[frozenset, List[ModuleStats]] = defaultdict(list)
                for s in phase_instances:
                    sig = ReportGenerator._children_signature(s)
                    by_sig[sig].append(s)
                for sig, sig_instances in by_sig.items():
                    key = (mtype, phase, sig)
                    if key in seen:
                        continue
                    deduped = self._dedup_by_instance_id(sig_instances, mode)
                    mid = len(deduped) // 2
                    seen[key] = deduped[mid]

    def _collect_instances_by_type(self, stats_list: List[ModuleStats],
                                   out: Dict[str, List[ModuleStats]]):
        for s in stats_list:
            if s.kernel_count > 0:
                out[s.module_type].append(s)
            self._collect_instances_by_type(s.children_stats, out)

    def _compute_variant_aggregates(self, stats_list: List[ModuleStats],
                                    mode: str):
        """Detect A/B/C structural variants per (module_type, phase) group.

        A group has multiple variants when its instances produce more than one
        distinct `_children_signature` (which falls back to the kernel-category
        set for leaf modules — e.g. the synthetic decode "Layer_X" nodes).

        A signature is considered "significant" when it covers >= 10% of the
        group's instance count OR >= 10% of the group's total time.  The
        time-based check is important for traces where a few instances (e.g.
        warmup / CUDA-graph capture iterations) dominate runtime even though
        they are count-rare; without it, A+B would only account for a small
        slice of the parent total in the Summary tab.

        Returns:
          labels:     dict (mtype, phase, sig) -> 'A' | 'B' | ...
          aggregates: dict (mtype, phase) -> [(label, sig, total_time, count), ...]
                      ordered A, B, C ... (most frequent variant first).
                      Only populated for (mtype, phase) with >= 2 significant
                      variants.
        """
        def _time_of(s):
            return s.total_kernel_time if mode == "full" else s.total_cpu_op_time

        all_by_type: Dict[str, List[ModuleStats]] = defaultdict(list)
        self._collect_instances_by_type(stats_list, all_by_type)
        labels: Dict[Tuple[str, str, frozenset], str] = {}
        aggregates: Dict[Tuple[str, str], Dict] = {}
        for mtype, instances in all_by_type.items():
            by_phase: Dict[str, List[ModuleStats]] = defaultdict(list)
            for s in instances:
                by_phase[getattr(s, "phase", "")].append(s)
            for phase, phase_instances in by_phase.items():
                sig_groups: Dict[frozenset, List[ModuleStats]] = defaultdict(list)
                for s in phase_instances:
                    sig_groups[ReportGenerator._children_signature(s)].append(s)
                if len(sig_groups) <= 1:
                    continue
                total_count = len(phase_instances)
                total_time = sum(_time_of(s) for s in phase_instances)
                min_count = max(1, total_count // 10)
                min_time = total_time * 0.1
                significant = []
                for sg, group in sig_groups.items():
                    gtime = sum(_time_of(s) for s in group)
                    if len(group) >= min_count or gtime >= min_time:
                        significant.append((sg, group, gtime))
                if len(significant) <= 1:
                    continue
                significant.sort(key=lambda x: -len(x[1]))
                variants = []
                for i, (sg, group, gtime) in enumerate(significant):
                    label = chr(ord('A') + i)
                    labels[(mtype, phase, sg)] = label
                    variants.append((label, sg, gtime, len(group)))
                aggregates[(mtype, phase)] = {
                    "variants": variants,
                    "total_count": total_count,
                    "total_time": total_time,
                }
        return labels, aggregates

    @staticmethod
    def _ensure_unique_excel_sheet_name(desired_base: str, used: set) -> str:
        """Excel sheet names are max 31 chars and must be unique in *used*."""
        base = desired_base[:31]
        if base not in used:
            used.add(base)
            return base
        for k in range(2, 10000):
            suffix = f"~{k}"
            cand = (desired_base[: 31 - len(suffix)] + suffix)[:31]
            if cand not in used:
                used.add(cand)
                return cand
        fallback = f"tab{len(used)}"
        used.add(fallback)
        return fallback[:31]

    @staticmethod
    def _format_detail_sheet_name(mtype: str, phase: str, vlabel: str,
                                   instance_id: Optional[int] = None,
                                   stable_detail_sheet_names: bool = False) -> str:
        """Build the per-(type, phase, variant) detail-sheet name.

        Excel limits sheet names to 31 chars; we truncate `mtype` to leave
        room for the "#N" instance tag and " (pre)" / " (dec,A)" suffix.

        When ``stable_detail_sheet_names`` is True, phase is omitted from the
        suffix so cross-machine traces (different phase tagging) still produce
        the same tab titles; structural variant labels (A/B/C) are kept when
        present to avoid collisions between variant detail sheets.
        """
        suffixes = []
        if phase and not stable_detail_sheet_names:
            suffixes.append(phase[:3])
        if vlabel:
            suffixes.append(vlabel)
        id_tag = f"#{instance_id}" if instance_id is not None else ""
        if suffixes:
            suffix = f" ({','.join(suffixes)})"
            budget = 31 - len(suffix) - len(id_tag)
            return f"{mtype[:budget]}{id_tag}{suffix}"
        budget = 31 - len(id_tag)
        return f"{mtype[:budget]}{id_tag}"

    def _write_kernel_name_breakdown(self, ws, stats_list: List[ModuleStats],
                                     mode: str, row: int,
                                     grand_total: float) -> int:
        """Write kernel name breakdown aggregated globally (one row per unique kernel name)."""
        # Aggregate across entire tree: kernel_name -> (total_dur, count, category, module_types)
        global_agg: Dict[str, List] = {}  # name -> [dur, count, category, set(module_types)]
        self._collect_global_kernel_agg(stats_list, global_agg)

        sorted_kernels = sorted(global_agg.items(), key=lambda x: -x[1][0])
        truncated = len(sorted_kernels) > MAX_ROWS_PER_TAB
        sorted_kernels = sorted_kernels[:MAX_ROWS_PER_TAB]
        for kname, (dur, cnt, cat, mtypes) in sorted_kernels:
            pct = dur / grand_total * 100 if grand_total > 0 else 0
            ws.cell(row=row, column=1, value=kname)
            ws.cell(row=row, column=2, value=cat)
            ws.cell(row=row, column=3, value=round(dur, 1))
            ws.cell(row=row, column=4, value=cnt)
            ws.cell(row=row, column=5, value=round(dur / cnt, 1) if cnt > 0 else 0)
            ws.cell(row=row, column=6, value=round(pct, 1))
            ws.cell(row=row, column=7, value=", ".join(sorted(mtypes)))
            row += 1
        if truncated:
            ws.cell(row=row, column=1, value=f"... truncated at {MAX_ROWS_PER_TAB} rows")
            row += 1
        return row

    def _collect_global_kernel_agg(self, stats_list: List[ModuleStats],
                                   agg: Dict[str, List]):
        """Recursively aggregate kernel durations globally by kernel name."""
        for s in stats_list:
            for d in s.kernel_details:
                entry = agg.get(d.name)
                if entry:
                    entry[0] += d.duration
                    entry[1] += 1
                    entry[3].add(s.module_type)
                else:
                    agg[d.name] = [d.duration, 1, d.category, {s.module_type}]
            self._collect_global_kernel_agg(s.children_stats, agg)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

class TraceModuleAnalyzer:
    """Main orchestrator: load trace, build module tree, correlate, aggregate, report."""

    def __init__(self, trace_path: str,
                 output_path: Optional[str] = None,
                 detail_modules: Optional[List[str]] = None,
                 module_index: Optional[int] = None,
                 detail_instances: Optional[List[int]] = None,
                 phase_index=None,
                 list_passes: bool = False,
                 max_detail_modules: int = 3,
                 auto_fix_rocm: bool = True,
                 model_info: bool = False,
                 port: int = 8765,
                 stable_detail_sheet_names: bool = False,
                 mode: str = "auto"):
        self.trace_path = trace_path
        self.output_path = output_path
        self.detail_modules = detail_modules or []
        self.module_index = module_index
        self.detail_instances = detail_instances
        self.phase_index = phase_index
        self.list_passes = list_passes
        self.max_detail_modules = max_detail_modules
        self.auto_fix_rocm = auto_fix_rocm
        self.model_info = model_info
        self.port = port
        self.stable_detail_sheet_names = stable_detail_sheet_names
        self.mode = mode or "auto"

    def run(self):
        import time as _time
        _t0 = _time.monotonic()
        def _elapsed():
            return f"[{_time.monotonic() - _t0:.1f}s]"

        # Step 1: Load trace with single-pass categorization
        print(f"Loading trace: {self.trace_path}")
        data = self._load_trace(self.trace_path)
        events = data.get("traceEvents", [])
        print(f"  Total events: {len(events):,}")

        # Auto-detect and fix ROCm traces (missing hipGraphLaunch flow events)
        if self.auto_fix_rocm and _HAS_ROCM_FIX:
            data, n_launches, n_injected = _rocm_fix_trace(data)
            events = data.get("traceEvents", [])
            if n_launches > 0:
                print(f"  ROCm trace detected: {n_launches:,} hipGraphLaunch events, "
                      f"{n_injected:,} flow events injected")
        elif self.auto_fix_rocm and not _HAS_ROCM_FIX:
            logger.debug("fix_rocm_trace_flow not available — skipping ROCm auto-fix")

        # Single-pass categorization: extract everything we need
        kernel_events = []
        runtime_events = []
        driver_events = []
        cpu_ops = []
        module_events = []  # pre-filtered nn.Module events
        pyfunc_events = []  # non-module python_function events (for source path)
        gpu_memcpy = []
        gpu_memset = []
        phase_markers = []  # (ts, phase, tid, pid) for prefill/decode detection

        gpu_user_annotations = []  # ATOM-style GPU-side phase markers

        MODULE_PREFIX = "nn.Module: "
        for e in events:
            cat = e.get("cat", "")
            if cat == "kernel":
                kernel_events.append(e)
            elif cat == "cuda_runtime":
                runtime_events.append(e)
            elif cat == "cuda_driver":
                driver_events.append(e)
            elif cat == "cpu_op":
                cpu_ops.append(e)
            elif cat == "gpu_memcpy":
                gpu_memcpy.append(e)
            elif cat == "gpu_memset":
                gpu_memset.append(e)
            elif cat == "gpu_user_annotation":
                if e.get("dur") is not None:
                    gpu_user_annotations.append(e)
            elif cat == "python_function":
                name = e.get("name", "")
                if name.startswith(MODULE_PREFIX) and e.get("dur") is not None:
                    module_events.append(e)
                else:
                    if e.get("dur") is not None:
                        pyfunc_events.append(e)
                    if "model_runner" in name and e.get("dur") is not None:
                        if ": forward_extend" in name:
                            phase_markers.append((e["ts"], e["ts"] + e["dur"],
                                                  "prefill", e["tid"], e.get("pid")))
                        elif ": forward_decode" in name:
                            phase_markers.append((e["ts"], e["ts"] + e["dur"],
                                                  "decode", e["tid"], e.get("pid")))

        # Free the raw events list — we no longer need it
        del events
        del data

        # Detect mode
        mode = "full" if kernel_events else "cpu_only"
        print(f"  kernel events: {len(kernel_events):,}")
        print(f"  cuda_runtime events: {len(runtime_events):,}")
        print(f"  cuda_driver events: {len(driver_events):,}")
        print(f"  cpu_op events: {len(cpu_ops):,}")
        print(f"  nn.Module events: {len(module_events):,}")
        print(f"  python_function events: {len(pyfunc_events):,}")
        print(f"  gpu_memcpy events: {len(gpu_memcpy):,}")
        print(f"  gpu_memset events: {len(gpu_memset):,}")
        print(f"  gpu_user_annotation events: {len(gpu_user_annotations):,}")
        print(f"  phase markers: {len(phase_markers):,}")
        print(f"  Mode: {mode}")

        # Step 2: Build module hierarchy tree
        print(f"  {_elapsed()} event categorization done")
        agent_phases = [e for e in gpu_user_annotations
                        if parse_agent_phase_name(e.get("name", ""))]
        atom_phases = [e for e in gpu_user_annotations
                       if e.get("name", "").startswith(("prefill[", "decode["))]
        all_gpu_events = kernel_events + gpu_memcpy + gpu_memset
        use_agent = (
            self.mode == "agent"
            or (self.mode == "auto" and not module_events
                and agent_phases and kernel_events)
        )
        if use_agent:
            if not agent_phases:
                print("ERROR: --mode agent requires gpu_user_annotation spans "
                      "named draft / step[TARGET_VERIFY ...] / draft_extend "
                      "or step[EXTEND ...].")
                return
            print("\nNo nn.Module events used. Detected SGLang agent / "
                  f"speculative-decode annotations: {len(agent_phases)} spans.")
            print("Building synthetic hierarchy from draft / "
                  "TARGET_VERIFY / draft_extend / EXTEND GPU annotations...")
            roots = self._build_agent_module_tree(agent_phases, all_gpu_events)
            del gpu_user_annotations
            if roots:
                print(f"  {_elapsed()} agent module hierarchy built")
                self._emit_from_roots(roots, cpu_ops, mode, _elapsed,
                                      cycle_summary=True)
                return
            print("WARNING: Agent annotations found but no GPU kernels fell "
                  "inside those spans.")
            if self.mode == "agent":
                return
        if not module_events:
            # Try ATOM-style traces: gpu_user_annotation with prefill/decode spans
            if atom_phases and kernel_events:
                print("\nNo nn.Module events found. Detected ATOM-style trace with "
                      f"{len(atom_phases)} gpu_user_annotation phase spans.")
                print("Building synthetic module hierarchy from GPU phase annotations...")
                roots = self._build_atom_module_tree(atom_phases, all_gpu_events)
                del gpu_user_annotations
                if roots:
                    print(f"  {_elapsed()} ATOM module hierarchy built")
                    self._emit_from_roots(roots, cpu_ops, mode, _elapsed)
                    return
            print("\nWARNING: No nn.Module events found. Trace may not have been captured "
                  "with `with_modules=True`.")
            print("Falling back to basic kernel-only analysis.")
            self._fallback_kernel_only(all_gpu_events)
            return

        print("\nBuilding module hierarchy...")
        builder = ModuleTreeBuilder()
        roots = builder.build_from_module_events(module_events)
        del module_events  # free memory
        print(f"  Root modules: {len(roots)}")
        if not roots:
            print("ERROR: Failed to build module tree.")
            return

        # Print root module names
        for r in roots[:10]:
            print(f"    {r.name} (tid={r.tid}, {r.end - r.ts:,.0f} us)")
        if len(roots) > 10:
            print(f"    ... and {len(roots) - 10} more")

        # Step 3: Correlate compute events → modules
        print(f"  {_elapsed()} module hierarchy built")
        if mode == "full":
            print("\nBuilding cpu_op shape index for Input Dims...")
            shape_index = CpuOpShapeIndex(cpu_ops, runtime_events, driver_events)
            print(f"  Indexed {len(shape_index._corr_to_shape):,} correlation→shape mappings")

            print("Building python source index for kernel source paths...")
            source_index = PythonSourceIndex(pyfunc_events, runtime_events, driver_events)
            print(f"  Indexed {len(source_index._corr_to_source):,} correlation→source mappings")
            del pyfunc_events  # free memory

            print("Correlating kernels to modules via cuda_runtime + cuda_driver...")
            all_gpu_events = kernel_events + gpu_memcpy + gpu_memset
            correlator = KernelCorrelator(runtime_events, roots,
                                          driver_events=driver_events)
            graph_correlator = CudaGraphCorrelator(runtime_events)
            del runtime_events, driver_events  # free memory
            matched = correlator.correlate(all_gpu_events, roots,
                                           shape_index=shape_index,
                                           source_index=source_index)
            del shape_index, source_index  # free memory
            print(f"  Matched {matched:,} / {len(all_gpu_events):,} GPU events to modules")

            # Step 3b: CUDA graph replay correlation
            if graph_correlator.has_graph_replays:
                unmatched = [e for e in all_gpu_events if not e.get("_matched")]
                learned_map = LearnedKernelModuleMap.build(roots)
                print(f"  Learned kernel→module map from eager iterations: "
                      f"{len(learned_map)} kernel names "
                      f"({learned_map.ambiguous} ambiguous skipped)")
                graph_roots, graph_matched = graph_correlator.correlate(
                    unmatched, roots, learned_map=learned_map)
                if graph_roots:
                    roots.extend(graph_roots)
                    matched += graph_matched
                    print(f"  CUDA graph: {graph_matched:,} kernels in "
                          f"{len(graph_roots)} replay(s)")
                    print(f"  Total matched: {matched:,} / "
                          f"{len(all_gpu_events):,} GPU events")
        else:
            print("\nCorrelating cpu_ops to modules via time containment...")
            del runtime_events, driver_events, pyfunc_events
            correlator = CpuOpCorrelator(roots)
            matched = correlator.correlate(cpu_ops, roots)
            print(f"  Matched {matched:,} / {len(cpu_ops):,} cpu_ops to modules")

        print(f"  {_elapsed()} correlation done")
        # Step 4: Detect prefill vs decode phase
        phase_detector = PhaseDetector()
        phase_detector.detect_from_markers(roots, phase_markers)
        self._propagate_phase(roots)
        PassClassifier().classify(roots, cpu_ops)

        # Step 5: Aggregate stats
        print(f"  {_elapsed()} phase detection done")
        print("\nAggregating module statistics...")
        aggregator = ModuleAggregator()
        stats_list = aggregator.aggregate(roots, mode)
        # Propagate phase from nodes
        self._copy_phase_to_stats(roots, stats_list)
        if self.list_passes:
            self._print_pass_table(stats_list)
            return
        stats_list = self._filter_by_phase_index(stats_list)

        print(f"  {_elapsed()} aggregation done")
        # Step 6: Output
        reporter = ReportGenerator()
        reporter.print_type_summary(
            stats_list, mode,
            max_detail_modules=self.max_detail_modules,
            detail_modules=self.detail_modules,
            stable_detail_sheet_names=self.stable_detail_sheet_names)

        self._print_detail_modules(reporter, stats_list, mode)

        print(f"  {_elapsed()} console output done")

        # Determine xlsx path: explicit -o, or auto-generate for --model-info
        xlsx_path = self.output_path
        tmp_xlsx = None
        if not xlsx_path and self.model_info:
            # Generate a temporary xlsx so visualize_module_tree can read it
            trace_dir = os.path.dirname(os.path.abspath(self.trace_path))
            trace_base = os.path.splitext(os.path.basename(self.trace_path))[0]
            if trace_base.endswith(".json"):
                trace_base = trace_base[:-5]
            xlsx_path = os.path.join(trace_dir, f"{trace_base}_analysis.xlsx")
            tmp_xlsx = xlsx_path

        if xlsx_path:
            reporter.export_excel(
                stats_list, mode, xlsx_path,
                max_detail_modules=self.max_detail_modules,
                detail_modules=self.detail_modules,
                detail_instances=self.detail_instances,
                stable_detail_sheet_names=self.stable_detail_sheet_names)
            print(f"  {_elapsed()} excel export done")

        if self.model_info and xlsx_path:
            html_path = os.path.splitext(xlsx_path)[0] + "_module_tree.html"
            result = _generate_model_info_html(xlsx_path, html_path,
                                               serve=True, port=self.port)
            if result:
                print(f"\n  Module tree visualization: {result}")
            else:
                print("\n  WARNING: Could not generate module tree visualization")

            # Clean up temporary xlsx if we created one
            if tmp_xlsx and os.path.isfile(tmp_xlsx):
                try:
                    os.unlink(tmp_xlsx)
                except OSError:
                    pass


    def _print_detail_modules(self, reporter: "ReportGenerator",
                              stats_list: List[ModuleStats], mode: str):
        """Print console layer detail for --detail-module / --detail-instance."""
        if not self.detail_modules:
            return
        if self.detail_instances:
            dmods = list(self.detail_modules)
            dinsts = list(self.detail_instances)
            if len(dmods) == len(dinsts):
                for dm, di in zip(dmods, dinsts):
                    reporter.print_layer_detail(stats_list, mode, dm, di)
                return
            if len(dmods) == 1:
                for di in dinsts:
                    reporter.print_layer_detail(stats_list, mode, dmods[0], di)
                return
        for dm in self.detail_modules:
            reporter.print_layer_detail(stats_list, mode, dm, self.module_index)

    def _propagate_phase(self, nodes: List[ModuleNode]):
        """Propagate phase from parent to children if not set."""
        for node in nodes:
            phase = getattr(node, "_phase", None)
            if phase:
                self._set_phase_recursive(node.children, phase)
            self._propagate_phase(node.children)

    def _set_phase_recursive(self, nodes: List[ModuleNode], phase: str):
        for node in nodes:
            if not getattr(node, "_phase", None):
                node._phase = phase  # type: ignore[attr-defined]
            self._set_phase_recursive(node.children, phase)

    def _copy_phase_to_stats(self, nodes: List[ModuleNode], stats_list: List[ModuleStats]):
        for node, stats in zip(nodes, stats_list):
            stats.phase = getattr(node, "_phase", "")
            self._copy_phase_to_stats(node.children, stats.children_stats)

    @staticmethod
    def _stats_has_kernel(stats: ModuleStats, needle: str) -> bool:
        """True if any kernel in this root's subtree matches `needle`."""
        stack = [stats]
        while stack:
            s = stack.pop()
            for kd in s.kernel_details:
                if needle in kd.name:
                    return True
            stack.extend(s.children_stats)
        return False

    @staticmethod
    def _parse_occurrences(spec: str) -> Optional[Set[int]]:
        """Parse the '#...' part of Name#3, Name#3,5 or Name#3-7."""
        out: Set[int] = set()
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part.lstrip("-"):
                lo, _, hi = part.partition("-")
                try:
                    out.update(range(int(lo), int(hi) + 1))
                except ValueError:
                    return None
            else:
                try:
                    out.add(int(part))
                except ValueError:
                    return None
        return out or None

    @staticmethod
    def _print_pass_table(stats_list: List[ModuleStats]) -> None:
        """Show every forward pass with the facts needed to pick one.

        `kind` comes from the attention op's seqlens (prefix present or not);
        `attention kernels` is what actually ran.  Reading them side by side is
        how you spot an extend pass that never got re-routed.
        """
        rows = sorted((s for s in stats_list if s.pass_kind),
                      key=operator.attrgetter("ts"))
        if not rows:
            print("\n  No forward-pass roots found (no full-attention module "
                  "with recorded seqlens).")
            return
        t0 = rows[0].ts
        print(f"\n{'=' * 106}\n  Forward passes\n{'=' * 106}")
        print(f"  {'idx':>4}  {'root':<26} {'rel_ts(ms)':>11} {'kind':<14} "
              f"{'q':>7} {'kv':>8} {'prefix':>8}  attention kernels")
        print(f"  {'-' * 102}")
        by_name: Dict[str, int] = defaultdict(int)
        run: List[ModuleStats] = []

        extra_kinds = {"extend", "prefill"}
        extra_rows = [s for s in rows if s.pass_kind in extra_kinds]
        cycle_rows = [s for s in rows if s.pass_kind in AGENT_CYCLE_KINDS]
        if extra_rows and cycle_rows:
            for i, s in enumerate(extra_rows):
                attn = ", ".join(
                    f"{n[:46]} x{c} ({d / 1000:.0f}ms)"
                    for n, (c, d) in sorted(
                        s.attn_kernels.items(), key=lambda kv: -kv[1][1])[:2]
                ) or "-"
                print(f"  {i:>4}  {s.name[:24]:<24} "
                      f"{(s.ts - t0) / 1000:>10.1f} {s.pass_kind:<14} "
                      f"{s.pass_q:>7} {s.pass_kv:>8} {'':>8}  {attn}")
            print(f"  {'':>4}  {'... MTP cycle':<26} "
                  f"{(cycle_rows[0].ts - t0) / 1000:>10.1f} {'cycle':<14} "
                  f"{'':>7} {'':>8} {'':>8}  "
                  f"{len(cycle_rows)} roots  "
                  + ", ".join(
                      f"{k} x{c}" for k, c in
                      Counter(s.pass_kind for s in cycle_rows).most_common()))
        elif rows and all(s.pass_kind in AGENT_CYCLE_KINDS for s in rows):
            # Alternating draft / TARGET_VERIFY / draft_extend — collapsing
            # consecutive same-kind rows would print 300 "x1" lines.  Show the
            # first two cycles, then the per-kind totals below.
            cycles_shown = 0
            last_kind = None
            for i, s in enumerate(rows):
                if last_kind == "draft_extend" and s.pass_kind == "draft":
                    cycles_shown += 1
                    if cycles_shown >= 2:
                        rest = len(rows) - i
                        n_cycles = max(1, len(rows) // 3)
                        print(f"  {'':>4}  {'...':<26} "
                              f"{(s.ts - t0) / 1000:>10.1f} {'':<14} "
                              f"{'':>7} {'':>8} {'':>8}  "
                              f"{rest} more roots ({n_cycles} cycles total)")
                        break
                last_kind = s.pass_kind
                attn = ", ".join(
                    f"{n[:46]} x{c} ({d / 1000:.0f}ms)"
                    for n, (c, d) in sorted(
                        s.attn_kernels.items(), key=lambda kv: -kv[1][1])[:1]
                ) or "-"
                print(f"  {i:>4}  {s.name[:24]:<24} "
                      f"{(s.ts - t0) / 1000:>10.1f} {s.pass_kind:<14} "
                      f"{s.pass_q:>7} {s.pass_kv:>8} {'':>8}  {attn}")
        else:
            collapse_kinds = {"decode", *AGENT_CYCLE_KINDS}

            def flush_run():
                if not run:
                    return
                kind = run[0].pass_kind or "decode"
                names = Counter(s.name.rsplit("_", 1)[0] for s in run)
                total = sum(s.total_kernel_time for s in run)
                label = f"... {kind} x{len(run)}"
                print(f"  {'':>4}  {label:<27} "
                      f"{(run[0].ts - t0) / 1000:>10.1f} {kind:<14} "
                      f"{'':>7} {'':>8} {'':>8}  "
                      f"{', '.join(f'{n} x{c}' for n, c in names.most_common())} "
                      f"({total / 1000:.0f}ms)")
                run.clear()

            for i, s in enumerate(rows):
                if s.pass_kind in collapse_kinds:
                    if run and run[0].pass_kind != s.pass_kind:
                        flush_run()
                    run.append(s)
                    continue
                flush_run()
                occ = by_name[s.name]
                by_name[s.name] += 1
                kernels = ", ".join(
                    f"{n[:46]} x{c} ({d/1000:.0f}ms)"
                    for n, (c, d) in sorted(s.attn_kernels.items(),
                                            key=lambda kv: -kv[1][1])[:2]) or "-"
                prefix = s.pass_kv - s.pass_q if s.pass_kv else 0
                print(f"  {i:>4}  {s.name[:24]:<24}#{occ:<2} "
                      f"{(s.ts - t0) / 1000:>10.1f} {s.pass_kind:<8} "
                      f"{s.pass_q:>7} {s.pass_kv:>8} {prefix:>8}  {kernels}")
            flush_run()
        print()
        # One iteration yields several roots on a speculative-decoding run (the
        # target model and the draft head are separate nn.Modules), so break the
        # count down by root rather than printing a single misleading total.
        seen_kinds = []
        for kind in ("prefill", "extend", "decode") + AGENT_PASS_KINDS:
            if kind in seen_kinds:
                continue
            seen_kinds.append(kind)
            group = [s for s in rows if s.pass_kind == kind]
            if not group:
                continue
            names = Counter(s.module_type for s in group)
            print(f"  {kind:<8} {len(group):>5} roots  "
                  + ", ".join(f"{n} x{c}" for n, c in names.most_common()))
        print("\n  Select with --phase-index prefill | extend | decode | "
              "target_verify | draft | draft_extend | step_extend, "
              "or <root>#<n> using the # column above.")

    @staticmethod
    def _with_iteration_companions(stats_list: List[ModuleStats],
                                   picked: List[ModuleStats],
                                   same_named: List[ModuleStats]
                                   ) -> List[ModuleStats]:
        """Add the other roots belonging to the picked forward passes.

        On an MTP/EAGLE run the target model is one root and the draft head is
        a *separate* root that starts after the target span (the CPU blocks on
        the sampler sync in between), so picking the model root alone loses the
        draft head's layer.  A pass therefore owns every non-matching root that
        starts before the next same-named root.
        """
        if not picked:
            return []
        starts = [s.ts for s in same_named]
        chosen_ids = {id(s) for s in picked}
        out = list(picked)
        for s in stats_list:
            if id(s) in chosen_ids:
                continue
            if s.module_type.startswith("CudaGraphReplay"):
                # decode replays that happened while this pass waited on the
                # sampler sync are a different iteration, not a companion
                continue
            if s.module_type in _AGENT_ROOT_TYPES.values():
                # Agent synthetic roots (Draft / EXTEND / draft_extend) overlap
                # in time; pulling them as companions re-mixes phases.
                continue
            nxt = bisect.bisect_right(starts, s.ts) - 1
            if nxt < 0:
                continue
            owner = same_named[nxt]
            if id(owner) in chosen_ids and s.ts < (
                    starts[nxt + 1] if nxt + 1 < len(starts) else float("inf")):
                out.append(s)
        return sorted(out, key=operator.attrgetter("ts"))

    def _filter_by_phase_index(self, stats_list: List[ModuleStats]) -> List[ModuleStats]:
        if self.phase_index is None:
            return stats_list
        val = self.phase_index
        if isinstance(val, int):
            filtered = [s for s in stats_list if s.instance_id == val]
        elif isinstance(val, str) and val.lower().replace("-", "_") in _AGENT_KIND_ALIASES:
            # Isolate one speculative sub-step.  Do not pull draft /
            # draft_extend companions — that is the whole point of agent mode.
            kind = _AGENT_KIND_ALIASES[val.lower().replace("-", "_")]
            filtered = [s for s in stats_list if s.pass_kind == kind]
        elif val in ("prefill", "extend", "decode"):
            # Semantic selection: PassClassifier derived this from the
            # attention op's own max_seqlen_q / max_seqlen_k, not from which
            # kernel ran, so a mis-routed extend pass still lands in "extend".
            anchors = sorted((s for s in stats_list if s.pass_kind),
                             key=operator.attrgetter("ts"))
            picked = [s for s in anchors if s.pass_kind == val]
            filtered = self._with_iteration_companions(
                stats_list, picked, anchors)
        elif val.startswith("kernel:"):
            # Chunked prefill emits one root *per forward pass*, all with the
            # same name, so a name/index filter cannot separate the first
            # (plain prefill) chunk from the later extend chunks.  Selecting by
            # the attention kernel each root launched can: this also keeps the
            # MTP/draft-head root of the same iteration, which is a separate
            # root carrying the last layer's attention kernel.
            needle = val[len("kernel:"):]
            filtered = [s for s in stats_list
                        if self._stats_has_kernel(s, needle)]
        elif "#" in val:
            name, _, occ_spec = val.rpartition("#")
            occurrences = self._parse_occurrences(occ_spec)
            same = sorted((s for s in stats_list if s.name == name),
                          key=operator.attrgetter("ts"))
            if occurrences is None:
                filtered = []
            else:
                picked = [s for i, s in enumerate(same) if i in occurrences]
                filtered = self._with_iteration_companions(
                    stats_list, picked, same)
        else:
            filtered = [s for s in stats_list if s.name == val]
        dropped = len(stats_list) - len(filtered)
        if filtered:
            by_name = Counter(s.name for s in filtered)
            if len(filtered) <= 8:
                kept = ", ".join(f"{n} x{c}" if c > 1 else n
                                 for n, c in by_name.most_common())
            else:
                sample = next(iter(by_name))
                kept = (f"{sample} … ({len(filtered)} roots, "
                        f"{len(by_name)} distinct names)")
            print(f"  --phase-index {val}: kept {len(filtered)} root(s) "
                  f"[{kept}] (dropped {dropped} other roots)")
        else:
            avail = Counter(s.name for s in stats_list)
            print(f"  WARNING: --phase-index {val} matched no roots. "
                  f"Available: "
                  f"{', '.join(f'{n} x{c}' for n, c in avail.most_common())}")
        return filtered

    def _emit_from_roots(self, roots: List[ModuleNode], cpu_ops: List[Dict],
                         mode: str, elapsed_fn, cycle_summary: bool = False):
        """Aggregate a pre-built (synthetic) module tree and emit reports."""
        self._propagate_phase(roots)
        PassClassifier().classify(roots, cpu_ops)

        print(f"  {elapsed_fn()} phase detection done")
        print("\nAggregating module statistics...")
        aggregator = ModuleAggregator()
        stats_list = aggregator.aggregate(roots, mode)
        self._copy_phase_to_stats(roots, stats_list)
        if cycle_summary:
            self._print_agent_cycle_summary(stats_list)
        if self.list_passes:
            self._print_pass_table(stats_list)
            return
        stats_list = self._filter_by_phase_index(stats_list)

        print(f"  {elapsed_fn()} aggregation done")
        reporter = ReportGenerator()
        reporter.print_type_summary(
            stats_list, mode,
            max_detail_modules=self.max_detail_modules,
            detail_modules=self.detail_modules,
            stable_detail_sheet_names=self.stable_detail_sheet_names)
        self._print_detail_modules(reporter, stats_list, mode)
        print(f"  {elapsed_fn()} console output done")

        xlsx_path = self.output_path
        if xlsx_path:
            reporter.export_excel(
                stats_list, mode, xlsx_path,
                max_detail_modules=self.max_detail_modules,
                detail_modules=self.detail_modules,
                detail_instances=self.detail_instances,
                stable_detail_sheet_names=self.stable_detail_sheet_names)
            print(f"  {elapsed_fn()} excel export done")

    @staticmethod
    def _print_agent_cycle_summary(stats_list: List[ModuleStats]) -> None:
        groups: Dict[str, List[ModuleStats]] = defaultdict(list)
        for s in stats_list:
            if s.pass_kind in AGENT_PASS_KINDS:
                groups[s.pass_kind].append(s)
        if not any(groups.values()):
            return
        grand = sum(s.total_kernel_time for s in stats_list) or 1.0
        print(f"\n{'=' * 78}")
        print("  Agent speculative cycle")
        print(f"{'=' * 78}")
        print(f"  {'phase':<16} {'count':>6} {'median wall us':>15} "
              f"{'median GPU us':>14} {'GPU share':>10}")
        print("  " + "-" * 63)
        for kind in AGENT_CYCLE_KINDS:
            rows = groups.get(kind) or []
            if not rows:
                print(f"  {kind:<16} {0:>6}")
                continue
            walls = sorted(max(0.0, s.end - s.ts) for s in rows)
            gpus = sorted(s.total_kernel_time for s in rows)
            mid = len(rows) // 2
            gpu_sum = sum(gpus)
            print(f"  {kind:<16} {len(rows):>6} {walls[mid]:>15,.0f} "
                  f"{gpus[mid]:>14,.0f} {100 * gpu_sum / grand:>9.1f}%")
        extra = [k for k in ("extend", "prefill") if groups.get(k)]
        if extra:
            print("  --- mixed long-context (not part of the MTP cycle) ---")
            for kind in extra:
                rows = groups[kind]
                walls = sorted(max(0.0, s.end - s.ts) for s in rows)
                gpus = sorted(s.total_kernel_time for s in rows)
                mid = len(rows) // 2
                qs = sorted({s.pass_q for s in rows if s.pass_q})
                qnote = f"  toks={qs}" if qs else ""
                print(f"  {kind:<16} {len(rows):>6} {walls[mid]:>15,.0f} "
                      f"{gpus[mid]:>14,.0f} "
                      f"{100 * sum(gpus) / grand:>9.1f}%{qnote}")
        print("  Use --phase-index target_verify  (aliases: target, verify)")
        print("       --phase-index extend | step_extend | draft | draft_extend")
        print("       --detail-module Layer --detail-instance 15 16 17")

    def _build_agent_module_tree(self, gpu_phase_events: List[Dict],
                                 all_gpu_events: List[Dict]) -> List[ModuleNode]:
        """Synthetic roots from SGLang agent GPU annotations.

        Recognizes draft / TARGET_VERIFY / draft_extend plus step[EXTEND toks=N]
        and language_model_prefill.  Nested same-kind spans are deduped to the
        outer copy.  Overlapping kinds share kernels by priority (EXTEND beats
        draft_extend) so long-context fmha_fwd is not billed to MTP extend.
        """
        stream_dur: Dict[int, float] = defaultdict(float)
        for e in gpu_phase_events:
            stream_dur[e.get("tid", 0)] += float(e.get("dur", 0) or 0)
        primary_tid = max(stream_dur, key=stream_dur.get)  # type: ignore[arg-type]
        raw = []
        for e in gpu_phase_events:
            if e.get("tid", 0) != primary_tid:
                continue
            kind = parse_agent_phase_name(e.get("name", ""))
            if not kind:
                continue
            ts = e["ts"]
            dur = float(e.get("dur", 0) or 0)
            raw.append({
                "kind": kind, "ts": ts, "end": ts + dur, "dur": dur,
                "tid": e.get("tid", 0), "pid": e.get("pid", 0),
                "name": e.get("name", ""),
            })
        spans = _merge_adjacent_agent_spans(_dedupe_nested_agent_spans(raw))
        dropped = len(raw) - len(spans)
        print(f"  Primary GPU stream tid={primary_tid} "
              f"({len(spans)} of {len(gpu_phase_events)} spans"
              + (f", dropped {dropped} nested duplicates" if dropped else "")
              + ")")

        gpu_events_sorted = sorted(all_gpu_events, key=lambda e: e.get("ts", 0))
        assigned: List[List[Dict]] = [[] for _ in spans]
        for k in gpu_events_sorted:
            kts = k.get("ts", 0)
            kend = kts + k.get("dur", 0)
            best_i = None
            best_key = None
            for i, sp in enumerate(spans):
                if sp["ts"] <= kts and kend <= sp["end"] + 1e-3:
                    key = (_AGENT_KERNEL_PRIORITY.get(sp["kind"], 0),
                           sp["end"] - sp["ts"])
                    if best_key is None or key > best_key:
                        best_key = key
                        best_i = i
            if best_i is not None:
                assigned[best_i].append(k)

        graph_correlator = CudaGraphCorrelator.__new__(CudaGraphCorrelator)
        graph_correlator._graph_corrs = set()

        roots: List[ModuleNode] = []
        kind_idx: Dict[str, int] = defaultdict(int)
        kind_matched: Dict[str, int] = defaultdict(int)
        total_matched = 0

        for sp, span_kernels in zip(spans, assigned):
            if not span_kernels:
                continue
            kind = sp["kind"]
            root_id = kind_idx[kind]
            kind_idx[kind] += 1
            root_type = _AGENT_ROOT_TYPES[kind]
            root = ModuleNode(
                name=f"{root_type}_{root_id}",
                module_type=root_type,
                instance_id=root_id,
                ts=sp["ts"], end=sp["end"],
                tid=sp["tid"], pid=sp["pid"],
            )
            root._phase = _AGENT_PHASE_LABEL[kind]  # type: ignore[attr-defined]
            attn: Dict[str, Tuple[int, float]] = {}
            for k in span_kernels:
                if _categorize_kernel(k.get("name", "")) == "attention":
                    kn = k.get("name", "")
                    cnt, adur = attn.get(kn, (0, 0.0))
                    attn[kn] = (cnt + 1, adur + k.get("dur", 0))
            root._pass_info = {  # type: ignore[attr-defined]
                "kind": kind,
                "q": parse_agent_span_q(sp["name"]),
                "kv": 0,
                "attn_kernels": attn,
            }

            kernel_names = [k.get("name", "") for k in span_kernels]
            layer_bounds = graph_correlator._detect_layers(kernel_names)
            for layer_i, (start, end_idx, _label) in enumerate(layer_bounds):
                layer_kernels = span_kernels[start:end_idx]
                if not layer_kernels:
                    continue
                layer_node = ModuleNode(
                    name=f"Layer_{layer_i}",
                    module_type="Layer",
                    instance_id=layer_i,
                    ts=layer_kernels[0].get("ts", 0),
                    end=layer_kernels[-1].get("ts", 0)
                    + layer_kernels[-1].get("dur", 0),
                    tid=sp["tid"], pid=sp["pid"],
                )
                layer_node._phase = root._phase  # type: ignore[attr-defined]
                layer_node.kernels = layer_kernels
                total_matched += len(layer_kernels)
                kind_matched[kind] += len(layer_kernels)
                root.children.append(layer_node)
            roots.append(root)

        counts = ", ".join(
            f"{_AGENT_ROOT_TYPES[k]} x{kind_idx[k]}" for k in AGENT_PASS_KINDS
            if kind_idx[k])
        print(f"  Built {len(roots)} iteration roots ({counts})")
        print(f"  Matched {total_matched:,} / {len(all_gpu_events):,} GPU events"
              + ("" if not kind_matched else "  [" + ", ".join(
                  f"{k}={kind_matched[k]:,}" for k in AGENT_PASS_KINDS
                  if kind_matched[k]) + "]"))
        return roots

    def _build_atom_module_tree(self, gpu_phase_events: List[Dict],
                                all_gpu_events: List[Dict]) -> List[ModuleNode]:
        """Build synthetic module hierarchy from ATOM gpu_user_annotation spans.

        ATOM traces lack nn.Module events but have gpu_user_annotation spans
        like "prefill[bs=1 tok=7112 ctx=7112]" and "decode[bs=4 tok=4 d=4]"
        that contain GPU kernels by timestamp.  Within each span, COMM-based
        segmentation splits kernels into layer-like groups.

        Multi-stream dedup: the same iteration may have spans on multiple GPU
        streams.  We pick the stream with the most spans (the "main" compute
        stream) and ignore duplicates on other streams.
        """
        # Pick the stream with the most phase spans as the primary stream
        stream_counts: Dict[int, int] = defaultdict(int)
        for e in gpu_phase_events:
            stream_counts[e.get("tid", 0)] += 1
        primary_tid = max(stream_counts, key=stream_counts.get)  # type: ignore[arg-type]
        phase_events = sorted(
            [e for e in gpu_phase_events if e.get("tid", 0) == primary_tid],
            key=lambda e: e.get("ts", 0))
        print(f"  Primary GPU stream tid={primary_tid} "
              f"({len(phase_events)} of {len(gpu_phase_events)} spans)")

        gpu_events_sorted = sorted(all_gpu_events, key=lambda e: e.get("ts", 0))
        gpu_ts = [e.get("ts", 0) for e in gpu_events_sorted]

        graph_correlator = CudaGraphCorrelator.__new__(CudaGraphCorrelator)
        graph_correlator._graph_corrs = set()

        roots = []
        prefill_idx = 0
        decode_idx = 0
        total_matched = 0

        for pe in phase_events:
            name = pe.get("name", "")
            ts = pe["ts"]
            dur = pe["dur"]
            end = ts + dur
            tid = pe.get("tid", 0)
            pid = pe.get("pid", 0)

            is_prefill = name.startswith("prefill[")
            phase = "prefill" if is_prefill else "decode"

            if is_prefill:
                root_type = "Prefill"
                root_id = prefill_idx
                prefill_idx += 1
            else:
                root_type = "Decode"
                root_id = decode_idx
                decode_idx += 1

            lo = bisect.bisect_left(gpu_ts, ts)
            hi = bisect.bisect_right(gpu_ts, end)
            span_kernels = [gpu_events_sorted[i] for i in range(lo, hi)
                            if gpu_events_sorted[i].get("ts", 0) + gpu_events_sorted[i].get("dur", 0) <= end]

            if not span_kernels:
                continue

            root_name = f"{root_type}_{root_id}"
            root = ModuleNode(
                name=root_name,
                module_type=root_type,
                instance_id=root_id,
                ts=ts, end=end,
                tid=tid, pid=pid,
            )
            root._phase = phase

            kernel_names = [k.get("name", "") for k in span_kernels]
            layer_bounds = graph_correlator._detect_layers(kernel_names)

            for layer_i, (start, end_idx, label) in enumerate(layer_bounds):
                layer_name = f"Layer_{layer_i}"
                layer_kernels = span_kernels[start:end_idx]
                if not layer_kernels:
                    continue
                layer_node = ModuleNode(
                    name=layer_name,
                    module_type="Layer",
                    instance_id=layer_i,
                    ts=layer_kernels[0].get("ts", 0),
                    end=layer_kernels[-1].get("ts", 0) + layer_kernels[-1].get("dur", 0),
                    tid=tid, pid=pid,
                )
                layer_node._phase = phase
                layer_node.kernels = layer_kernels
                total_matched += len(layer_kernels)
                root.children.append(layer_node)

            roots.append(root)

        print(f"  Built {len(roots)} iteration roots "
              f"({prefill_idx} prefill, {decode_idx} decode)")
        print(f"  Matched {total_matched:,} / {len(all_gpu_events):,} GPU events")
        return roots

    def _fallback_kernel_only(self, kernel_events: List[Dict]):
        """Basic kernel-only analysis when no module events are present."""
        if not kernel_events:
            print("No kernel events found either. Nothing to analyze.")
            return

        total_dur = sum(k.get("dur", 0) for k in kernel_events)
        breakdown: Dict[str, Tuple[float, int]] = {}
        for k in kernel_events:
            cat = _categorize_kernel(k.get("name", ""))
            dur = k.get("dur", 0)
            prev_dur, prev_cnt = breakdown.get(cat, (0.0, 0))
            breakdown[cat] = (prev_dur + dur, prev_cnt + 1)

        print(f"\n{'='*70}")
        print("  Kernel-Only Analysis (no module hierarchy)")
        print(f"{'='*70}")
        print(f"  Total kernels: {len(kernel_events):,}")
        print(f"  Total duration: {total_dur:,.0f} us ({total_dur/1000:,.1f} ms)")
        print(f"\n  {'Category':<20s} {'Duration (us)':>14s} {'Count':>8s} {'%':>7s}")
        print("  " + "-" * 51)
        for cat, (dur, cnt) in sorted(breakdown.items(), key=lambda x: -x[1][0]):
            pct = dur / total_dur * 100 if total_dur > 0 else 0
            print(f"  {cat:<20s} {dur:>14,.0f} {cnt:>8,d} {pct:>6.1f}%")

    @staticmethod
    def _load_trace(path: str) -> Dict[str, Any]:
        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        else:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)


# ---------------------------------------------------------------------------
# Recategorize existing Excel
# ---------------------------------------------------------------------------

def recategorize_excel(xlsx_path: str, output_path: Optional[str] = None):
    """Re-apply kernel_categories.csv to an existing analysis Excel file.

    Updates Category columns and summary tables in-place (or to a new file).
    No trace file is needed.  In detail sheets, rows whose name-regex result
    is "other" fall back to the Module column via _module_type_category, so
    module-derived categories from the original analysis are preserved.
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill
    except ImportError:
        print("ERROR: openpyxl not installed. Run: pip install openpyxl",
              file=sys.stderr)
        sys.exit(1)

    categories = _load_kernel_categories()
    if not categories:
        print("ERROR: kernel_categories.csv not found or empty", file=sys.stderr)
        sys.exit(1)

    def classify(name: str) -> str:
        for cat, pat in categories:
            if pat.search(name):
                return cat
        return "other"

    wb = openpyxl.load_workbook(xlsx_path)
    skip_sheets = {"Summary", "Overview", "Module Tree", "GPU Kernels"}
    changes = 0

    # --- Detail sheets: update kernel Category (col 6) + category summary ---
    for sname in wb.sheetnames:
        if sname in skip_sheets:
            continue
        ws = wb[sname]
        # Find kernel detail header row (has "Kernel Name" in some column)
        header_row = None
        name_col = cat_col = dur_col = None
        for r in range(1, min(ws.max_row + 1, 40)):
            for c in range(1, ws.max_column + 1):
                if ws.cell(r, c).value == "Kernel Name":
                    header_row = r
                    name_col = c
                    break
            if header_row:
                break
        if not header_row or not name_col:
            continue
        # Find Category, Duration and Module columns
        mod_col = None
        for c in range(1, ws.max_column + 1):
            val = ws.cell(header_row, c).value
            if val == "Category":
                cat_col = c
            elif val == "Duration (us)":
                dur_col = c
            elif val == "Module":
                mod_col = c
        if not cat_col:
            continue

        # Update each kernel row
        cat_dur: Dict[str, float] = defaultdict(float)
        for r in range(header_row + 1, ws.max_row + 1):
            kname = ws.cell(r, name_col).value
            if not kname or "truncated" in str(kname):
                break
            old_cat = ws.cell(r, cat_col).value or ""
            new_cat = classify(str(kname))
            if new_cat == "other" and mod_col:
                mod_val = ws.cell(r, mod_col).value
                if mod_val:
                    new_cat = _module_type_category(str(mod_val)) or "other"
            if old_cat != new_cat:
                ws.cell(r, cat_col).value = new_cat
                changes += 1
            dur = ws.cell(r, dur_col).value if dur_col else 0
            cat_dur[new_cat] += float(dur or 0)

        # Find and rewrite the category summary table (rows 7+)
        cat_header_row = None
        for r in range(1, header_row):
            if ws.cell(r, 1).value == "Category":
                cat_header_row = r
                break
        if cat_header_row:
            sorted_cats = sorted(cat_dur.items(), key=lambda x: -x[1])
            cat_total = sum(cat_dur.values())
            # Clear old summary rows (between header and kernel detail header)
            cr = cat_header_row + 1
            while cr < header_row - 1:
                for c in range(1, 4):
                    ws.cell(cr, c).value = None
                    ws.cell(cr, c).font = Font()
                cr += 1
            # Write new summary
            cr = cat_header_row + 1
            for cat, dur in sorted_cats:
                pct = dur / cat_total * 100 if cat_total > 0 else 0
                ws.cell(cr, 1).value = cat
                ws.cell(cr, 2).value = f"{pct:.0f}%"
                ws.cell(cr, 3).value = round(dur, 1)
                cr += 1
            ws.cell(cr, 1).value = "Total"
            ws.cell(cr, 1).font = Font(bold=True)
            ws.cell(cr, 2).value = "100%"
            ws.cell(cr, 2).font = Font(bold=True)
            ws.cell(cr, 3).value = round(cat_total, 1)
            ws.cell(cr, 3).font = Font(bold=True)

        print(f"  {sname}: {len(cat_dur)} categories, "
              f"{sum(1 for _ in range(header_row+1, ws.max_row+1) if ws.cell(_, name_col).value and 'truncated' not in str(ws.cell(_, name_col).value or ''))} kernels")

    # --- GPU Kernels sheet: update Category (col 2) ---
    if "GPU Kernels" in wb.sheetnames:
        ws_gk = wb["GPU Kernels"]
        gk_changes = 0
        for r in range(2, ws_gk.max_row + 1):
            kname = ws_gk.cell(r, 1).value
            if not kname:
                break
            old_cat = ws_gk.cell(r, 2).value or ""
            new_cat = classify(str(kname))
            if old_cat != new_cat:
                ws_gk.cell(r, 2).value = new_cat
                gk_changes += 1
        if gk_changes:
            print(f"  GPU Kernels: {gk_changes} categories updated")

    # --- Summary sheet: update category breakdown table ---
    if "Summary" in wb.sheetnames:
        ws_sum = wb["Summary"]
        # Find "Category" header row
        cat_row = None
        for r in range(1, ws_sum.max_row + 1):
            if ws_sum.cell(r, 1).value == "Category":
                cat_row = r
                break
        if cat_row:
            # Re-aggregate from GPU Kernels sheet (most accurate global source)
            global_cat: Dict[str, Tuple[int, float]] = defaultdict(
                lambda: (0, 0.0))
            if "GPU Kernels" in wb.sheetnames:
                ws_gk = wb["GPU Kernels"]
                for r in range(2, ws_gk.max_row + 1):
                    kname = ws_gk.cell(r, 1).value
                    if not kname:
                        break
                    cat = ws_gk.cell(r, 2).value or "other"
                    count = ws_gk.cell(r, 4).value or 0
                    dur = ws_gk.cell(r, 3).value or 0
                    prev = global_cat[cat]
                    global_cat[cat] = (prev[0] + int(count),
                                       prev[1] + float(dur))
            sorted_global = sorted(global_cat.items(), key=lambda x: -x[1][1])
            # Clear old rows after category header
            cr = cat_row + 1
            while cr <= ws_sum.max_row:
                v = ws_sum.cell(cr, 1).value
                if v is None or v == "":
                    break
                for c in range(1, 5):
                    ws_sum.cell(cr, c).value = None
                cr += 1
            # Write new category rows
            cr = cat_row + 1
            for cat, (count, dur) in sorted_global:
                ws_sum.cell(cr, 1).value = cat
                ws_sum.cell(cr, 2).value = count
                ws_sum.cell(cr, 3).value = round(dur, 1)
                cr += 1
            print(f"  Summary: {len(sorted_global)} categories updated")

    # --- Module Tree sheet: update Breakdown strings (col 4) ---
    if "Module Tree" in wb.sheetnames:
        ws_tree = wb["Module Tree"]
        tree_changes = 0
        for r in range(2, ws_tree.max_row + 1):
            bd = ws_tree.cell(r, 4).value
            if not bd or not isinstance(bd, str):
                continue
            # Breakdown format: "cat: dur us (pct%), cat: dur us (pct%), ..."
            # We can't fully recompute this without the original kernel data,
            # so skip Module Tree recategorization (it requires re-running
            # the full trace analysis).
            pass

    save_path = output_path or xlsx_path
    wb.save(save_path)
    print(f"\nRecategorized Excel saved to: {save_path}")
    if changes:
        print(f"  {changes} kernel category assignments changed in detail sheets")
    else:
        print("  No category changes detected (Excel already up-to-date)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Trace Module Analyzer — correlation-based GPU kernel classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Generate an Excel report
  python trace_module_analyzer.py trace.json.gz -o report.xlsx

  # Include detail sheets for up to 10 module types
  python trace_module_analyzer.py trace.json.gz -o report.xlsx --max-detail-modules 10

  # Show kernel-by-kernel detail for a specific module type
  python trace_module_analyzer.py trace.json.gz --detail-module WanTransformerBlock

  # Pick the 5th occurrence instead of the median
  python trace_module_analyzer.py trace.json.gz --detail-module WanTransformerBlock --module-index 5

  # Generate interactive module tree HTML and serve it (auto-generates xlsx if no -o)
  python trace_module_analyzer.py trace.json.gz --model-info
  python trace_module_analyzer.py trace.json.gz -o report.xlsx --model-info --port 9000

  # Restrict to a specific forward pass (ATOM traces with multiple passes)
  python trace_module_analyzer.py trace.json.gz -o report.xlsx --phase-index Prefill_0
  python trace_module_analyzer.py trace.json.gz -o report.xlsx --phase-index Prefill_0 --detail-instance 16 17 18 19
  python trace_module_analyzer.py trace.json.gz -o report.xlsx --phase-index 0  # keeps Prefill_0 + Decode_0

  # AgentX / speculative-decode traces with no nn.Module events
  python trace_module_analyzer.py trace.json.gz -o analysis_agent.xlsx --mode agent
  python trace_module_analyzer.py trace.json.gz -o analysis_verify.xlsx --mode agent --phase-index target_verify
  python trace_module_analyzer.py trace.json.gz -o analysis_extend.xlsx --mode agent --phase-index extend
  python trace_module_analyzer.py trace.json.gz --mode agent --phase-index target_verify --detail-module Layer --detail-instance 15 16 17

  # Re-apply kernel_categories.csv to existing Excel(s) (no trace needed)
  python trace_module_analyzer.py --recategorize report.xlsx
  python trace_module_analyzer.py --recategorize b200.xlsx mi355.xlsx
""",
    )
    parser.add_argument("trace_file", nargs="?", default=None,
                        help="Path to trace file (.json.gz or .json)")
    parser.add_argument("-o", "--output", dest="output", default=None,
                        help="Output Excel report path (.xlsx)")
    parser.add_argument("--recategorize", nargs="+", metavar="XLSX",
                        help="Re-apply kernel_categories.csv to one or more existing "
                             "Excel files (no trace file needed)")
    parser.add_argument("--max-detail-modules", type=int, default=3,
                        help="Number of module types to generate detail sheets for "
                             "(default: 3, 0=all)")
    parser.add_argument("--detail-module", nargs="+", default=None,
                        help="Module type(s) for detail sheets, in order; repeat a "
                             "name for multiple tabs of that type. With "
                             "--detail-instance: one module name = broadcast "
                             "instances to that type; several names = same-length "
                             "instance list zipped in order.")
    parser.add_argument("--module-index", type=int, default=None,
                        help="Which occurrence of the module to show detail for "
                             "(default: the instance closest to the median)")
    parser.add_argument("--detail-instance", nargs="+", type=int, default=None,
                        help="Instance ID(s): with one --detail-module, each value "
                             "is one tab; with several --detail-module names, give "
                             "the same number of integers (paired in order).")
    parser.add_argument("--mode", choices=["auto", "agent", "atom"], default="auto",
                        help="Hierarchy source when nn.Module events are missing. "
                             "auto (default) uses agent annotations if present, else "
                             "ATOM prefill[/decode[ spans, else kernel-only. "
                             "agent forces draft / TARGET_VERIFY / draft_extend "
                             "gpu_user_annotation roots.")
    parser.add_argument("--model-info", action="store_true",
                        help="Generate interactive module tree HTML visualization "
                             "and start HTTP server (requires visualize_module_tree.py)")
    parser.add_argument("--port", type=int, default=8765,
                        help="HTTP server port for --model-info (default: 8765)")
    parser.add_argument("--phase-index", default=None,
                        help="Restrict analysis to specific forward passes. Accepts: "
                             "prefill / extend / decode / target_verify / draft / "
                             "draft_extend / step_extend (agent speculative "
                             "sub-steps plus mixed step[EXTEND toks=N]; aliases: "
                             "target, verify); "
                             "a root name (CudaGraphReplay_Target_0, TargetVerify_0, Extend_0); "
                             "an integer index kept across roots (0); "
                             "NAME#N / NAME#N,M / NAME#N-M to pick the Nth occurrence of "
                             "a repeated root (chunked prefill emits one identically "
                             "named root per pass); or "
                             "kernel:SUBSTRING to keep roots that launched a matching "
                             "kernel (a cross-check, not a phase classifier -- do not use "
                             "it to decide what is extend)")
    parser.add_argument("--list-passes", action="store_true",
                        help="List every forward pass (index, kind, seqlens, attention "
                             "kernels) and exit. `kind` is derived from the attention "
                             "op's max_seqlen_q vs max_seqlen_k -- i.e. from whether the "
                             "batch has a prefix -- not from which kernel ran, so an "
                             "extend pass that was never re-routed still shows as extend "
                             "next to the old kernel it used.")
    parser.add_argument("--no-rocm-fix", action="store_true",
                        help="Disable automatic ROCm trace fix (hipGraphLaunch flow events)")
    parser.add_argument("--stable-detail-sheet-names", action="store_true",
                        help="Omit prefill/decode from Excel detail tab names (and from "
                             "--detail-instance tab titles) so cross-machine comparisons "
                             "line up; structural variant letters (A/B) are kept when present")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    # --recategorize: update categories in existing Excel, no trace needed
    if args.recategorize:
        for xlsx in args.recategorize:
            print(f"Recategorizing: {xlsx}")
            recategorize_excel(xlsx)
        return

    if not args.trace_file:
        parser.error("trace_file is required (unless using --recategorize)")

    # Resolve output path: if relative, save to same folder as trace file
    output_path = args.output
    if output_path and not os.path.isabs(output_path):
        trace_dir = os.path.dirname(os.path.abspath(args.trace_file))
        output_path = os.path.join(trace_dir, output_path)

    phase_index = args.phase_index
    if phase_index is not None:
        try:
            phase_index = int(phase_index)
        except ValueError:
            pass

    try:
        analyzer = TraceModuleAnalyzer(
            trace_path=args.trace_file,
            output_path=output_path,
            detail_modules=args.detail_module,
            module_index=args.module_index,
            detail_instances=args.detail_instance,
            phase_index=phase_index,
            list_passes=args.list_passes,
            max_detail_modules=args.max_detail_modules if args.max_detail_modules > 0 else 999,
            auto_fix_rocm=not args.no_rocm_fix,
            model_info=args.model_info,
            port=args.port,
            stable_detail_sheet_names=args.stable_detail_sheet_names,
            mode=args.mode,
        )
        analyzer.run()
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in trace file: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
