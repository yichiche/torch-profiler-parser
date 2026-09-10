#!/usr/bin/env python3
"""Unit tests for agent-mode phase parsing and synthetic tree building."""

import unittest

from trace_module_analyzer import (
    TraceModuleAnalyzer,
    parse_agent_phase_name,
    parse_agent_span_q,
    _AGENT_KIND_ALIASES,
    _dedupe_nested_agent_spans,
)


class ParseAgentPhaseNameTest(unittest.TestCase):
    def test_known_names(self):
        self.assertEqual(parse_agent_phase_name("draft"), "draft")
        self.assertEqual(parse_agent_phase_name("draft_extend"), "draft_extend")
        self.assertEqual(
            parse_agent_phase_name("step[TARGET_VERIFY bs=1]"), "target_verify")
        self.assertEqual(
            parse_agent_phase_name("step[Target_verify_bs=1]"), "target_verify")
        self.assertEqual(
            parse_agent_phase_name("step[TARGET_VERIFY bs=4]"), "target_verify")
        self.assertEqual(
            parse_agent_phase_name("step[EXTEND bs=1 toks=990]"), "extend")
        self.assertEqual(
            parse_agent_phase_name("step[EXTEND bs=1 toks=306]"), "extend")
        self.assertEqual(
            parse_agent_phase_name("sglang.vlm.language_model_prefill"),
            "prefill")
        self.assertEqual(parse_agent_span_q("step[EXTEND bs=1 toks=990]"), 990)
        self.assertEqual(parse_agent_span_q("step[TARGET_VERIFY bs=1]"), 0)

    def test_ignores_scheduler_and_nccl(self):
        for name in (
            "scheduler.run_batch",
            "scheduler.get_next_batch_to_run",
            "copy_result_to_cpu",
            "nccl:broadcast",
            "prefill[bs=1 tok=8]",
            "decode[bs=4]",
            "",
        ):
            self.assertIsNone(parse_agent_phase_name(name), name)

    def test_draft_is_not_draft_extend(self):
        self.assertNotEqual(
            parse_agent_phase_name("draft"),
            parse_agent_phase_name("draft_extend"))


class AgentTreeTest(unittest.TestCase):
    def _span(self, name, ts, dur, tid=7):
        return {"name": name, "ts": ts, "dur": dur, "tid": tid, "pid": 1,
                "cat": "gpu_user_annotation"}

    def _kernel(self, name, ts, dur, tid=3):
        return {"name": name, "ts": ts, "dur": dur, "tid": tid, "pid": 1,
                "cat": "kernel"}

    def test_builds_three_kinds_and_filters_verify(self):
        # One cycle: draft [0,100), verify [100,1000), draft_extend [1000,1100)
        phases = [
            self._span("draft", 0, 100),
            self._span("step[TARGET_VERIFY bs=1]", 100, 900),
            self._span("draft_extend", 1000, 100),
            self._span("draft", 2000, 100),
            self._span("step[TARGET_VERIFY bs=1]", 2100, 900),
            self._span("draft_extend", 3000, 100),
            # tiny duplicate on another stream must be ignored
            self._span("step[TARGET_VERIFY bs=1]", 100, 5, tid=6),
        ]
        kernels = [
            self._kernel("draft_gemm", 10, 20),
            self._kernel("verify_attn", 200, 50),
            self._kernel("verify_moe", 400, 80),
            self._kernel("extend_fmha", 1010, 30),
            self._kernel("draft_gemm", 2010, 20),
            self._kernel("verify_attn", 2200, 50),
            self._kernel("verify_moe", 2400, 80),
            self._kernel("extend_fmha", 3010, 30),
            self._kernel("outside", 5000, 10),
        ]
        analyzer = TraceModuleAnalyzer("/dev/null")
        roots = analyzer._build_agent_module_tree(phases, kernels)
        kinds = [r._pass_info["kind"] for r in roots]
        self.assertEqual(
            kinds,
            ["draft", "target_verify", "draft_extend",
             "draft", "target_verify", "draft_extend"])
        types = [r.module_type for r in roots]
        self.assertEqual(types.count("TargetVerify"), 2)
        self.assertEqual(types.count("Draft"), 2)
        self.assertEqual(types.count("DraftExtend"), 2)

        verify_names = {
            k["name"]
            for r in roots if r._pass_info["kind"] == "target_verify"
            for c in r.children for k in c.kernels
        }
        self.assertEqual(verify_names, {"verify_attn", "verify_moe"})

        from trace_module_analyzer import ModuleAggregator
        stats = ModuleAggregator().aggregate(roots, "full")
        for node, st in zip(roots, stats):
            st.pass_kind = node._pass_info["kind"]
        analyzer.phase_index = "target_verify"
        filtered = analyzer._filter_by_phase_index(stats)
        self.assertEqual(len(filtered), 2)
        self.assertTrue(all(s.pass_kind == "target_verify" for s in filtered))

        analyzer.phase_index = "verify"
        self.assertEqual(len(analyzer._filter_by_phase_index(stats)), 2)
        analyzer.phase_index = "draft"
        self.assertEqual(len(analyzer._filter_by_phase_index(stats)), 2)
        analyzer.phase_index = "draft_extend"
        self.assertEqual(len(analyzer._filter_by_phase_index(stats)), 2)

    def test_aliases_cover_cli_names(self):
        self.assertEqual(_AGENT_KIND_ALIASES["target"], "target_verify")
        self.assertEqual(_AGENT_KIND_ALIASES["verify"], "target_verify")
        self.assertEqual(_AGENT_KIND_ALIASES["step_extend"], "extend")

    def test_nested_extend_keeps_fmha_off_draft_extend(self):
        """Outer step[EXTEND] owns fmha even when draft_extend overlaps the tail."""
        # Long EXTEND [0, 125000) plus inner duplicate [118000, 125000)
        # and draft_extend overlapping the last kernel at [118200, 125200).
        phases = [
            self._span("step[EXTEND bs=1 toks=990]", 0, 125000),
            self._span("step[EXTEND bs=1 toks=990]", 118000, 7000),
            self._span("draft_extend", 118200, 7000),
        ]
        kernels = [
            self._kernel("aiter::fmha_fwd_hd256_fp8_causal_group_gfx950", 1000, 3500)
            for i in range(15)
        ]
        # last-layer fmha sits in all three spans
        kernels.append(self._kernel(
            "aiter::fmha_fwd_hd256_fp8_causal_group_gfx950", 120000, 3500))
        kernels.append(self._kernel("kernel_unified_attention_3d", 200000, 80))

        analyzer = TraceModuleAnalyzer("/dev/null")
        roots = analyzer._build_agent_module_tree(phases, kernels)
        kinds = [r._pass_info["kind"] for r in roots]
        self.assertIn("extend", kinds)
        self.assertEqual(kinds.count("extend"), 1)

        def names_for(kind):
            return {
                k["name"]
                for r in roots if r._pass_info["kind"] == kind
                for c in r.children for k in c.kernels
            }

        extend_names = names_for("extend")
        de_names = names_for("draft_extend")
        self.assertEqual(
            extend_names, {"aiter::fmha_fwd_hd256_fp8_causal_group_gfx950"})
        self.assertNotIn("aiter::fmha_fwd_hd256_fp8_causal_group_gfx950", de_names)
        extend_root = next(r for r in roots if r._pass_info["kind"] == "extend")
        n_fmha = sum(
            1 for c in extend_root.children for k in c.kernels
            if "fmha_fwd" in k["name"])
        self.assertEqual(n_fmha, 16)
        self.assertEqual(extend_root._pass_info["q"], 990)

    def test_adjacent_extend_same_toks_merges(self):
        phases = [
            self._span("step[EXTEND bs=1 toks=990]", 0, 125000),
            self._span("draft_extend", 124500, 2000),
            self._span("step[EXTEND bs=1 toks=990]", 125400, 7000),
        ]
        kernels = [
            self._kernel("aiter::fmha_fwd_hd256_fp8_causal_group_gfx950", 1000, 50),
            self._kernel("aiter::fmha_fwd_hd256_fp8_causal_group_gfx950", 126000, 50),
        ]
        analyzer = TraceModuleAnalyzer("/dev/null")
        roots = analyzer._build_agent_module_tree(phases, kernels)
        self.assertEqual(sum(1 for r in roots if r._pass_info["kind"] == "extend"), 1)
        n_fmha = sum(
            1 for r in roots if r._pass_info["kind"] == "extend"
            for c in r.children for k in c.kernels if "fmha" in k["name"])
        self.assertEqual(n_fmha, 2)

    def test_dedupe_keeps_outer_extend(self):
        spans = [
            {"kind": "extend", "ts": 0, "end": 100, "name": "outer"},
            {"kind": "extend", "ts": 80, "end": 100, "name": "inner"},
            {"kind": "draft_extend", "ts": 90, "end": 110, "name": "de"},
        ]
        kept = _dedupe_nested_agent_spans(spans)
        extend = [s for s in kept if s["kind"] == "extend"]
        self.assertEqual(len(extend), 1)
        self.assertEqual(extend[0]["end"] - extend[0]["ts"], 100)


if __name__ == "__main__":
    unittest.main()
