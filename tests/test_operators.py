import json
import unittest
from decimal import Decimal
from pathlib import Path

from operator_topk_shards import (
    Candidate,
    Disposition,
    RepairKind,
    ScorePrecision,
    ShardPage,
    TopKPolicy,
    exposure_log,
    load_scenario,
    merge_shards,
    plan_repair,
    shard_topk,
    to_rerank_payload,
    version_key,
)

BASE = Path(__file__).parents[1]
P3 = ScorePrecision(scale=3)


def cand(doc_id, score, evidence="e1", shard="s1", precision=P3):
    return Candidate(
        doc_id=doc_id,
        score=Decimal(score),
        evidence_version=evidence,
        shard_id=shard,
        precision=precision,
    )


def page(shard_id, candidates, depth=None):
    candidates = tuple(candidates)
    return ShardPage(
        shard_id=shard_id,
        requested_depth=depth if depth is not None else len(candidates),
        candidates=candidates,
    )


class ShardTopKTest(unittest.TestCase):
    def test_sorts_by_unified_key_and_truncates_with_boundary(self):
        policy = TopKPolicy()
        result = shard_topk(
            "s1",
            [cand("b", "0.7"), cand("a", "0.9"), cand("c", "0.8")],
            depth=2,
            policy=policy,
        )
        self.assertEqual([c.doc_id for c in result.page.candidates], ["a", "c"])
        self.assertEqual([c.doc_id for c in result.dropped], ["b"])
        self.assertEqual(result.boundary.doc_id, "c")
        self.assertEqual(result.page.requested_depth, 2)
        self.assertFalse(result.page.exhausted)

    def test_tie_break_is_deterministic_by_doc_id(self):
        policy = TopKPolicy()
        first = shard_topk("s1", [cand("b", "0.7"), cand("a", "0.7")], 2, policy)
        second = shard_topk("s1", [cand("a", "0.7"), cand("b", "0.7")], 2, policy)
        self.assertEqual(
            [c.doc_id for c in first.page.candidates],
            [c.doc_id for c in second.page.candidates],
        )
        self.assertEqual([c.doc_id for c in first.page.candidates], ["a", "b"])

    def test_precision_unifies_scores_and_removes_float_noise(self):
        policy = TopKPolicy()
        noisy = cand("a", "0.30000000000000004")  # 0.1 + 0.2 的浮点结果
        exact = cand("b", "0.3")
        result = shard_topk("s1", [noisy, exact], 2, policy)
        self.assertEqual(
            [c.doc_id for c in result.page.candidates], ["a", "b"],
            "scale=3 下两者应量化相等，按 doc_id 稳定裁定",
        )
        fine = TopKPolicy()
        hi = Candidate("a", Decimal("0.3001"), "e1", "s1", ScorePrecision(scale=4))
        lo = Candidate("b", Decimal("0.3"), "e1", "s1", ScorePrecision(scale=4))
        result = shard_topk("s1", [lo, hi], 2, fine)
        self.assertEqual([c.doc_id for c in result.page.candidates], ["a", "b"])

    def test_shards_with_different_precision_compare_reproducibly(self):
        policy = TopKPolicy()
        coarse = Candidate("a", Decimal("0.71"), "e1", "s1", ScorePrecision(scale=2))
        fine = Candidate("b", Decimal("0.705"), "e1", "s2", ScorePrecision(scale=3))
        pages = [
            page("s1", [coarse], depth=1),
            page("s2", [fine], depth=1),
        ]
        result = merge_shards(pages, 2, policy)
        # 0.71 > 0.705：各自量化后按 Decimal 精确比较，与精度声明无关。
        self.assertEqual([mc.candidate.doc_id for mc in result.selected], ["a", "b"])
        self.assertEqual(result.selected[0].candidate.quantized_score, Decimal("0.71"))
        self.assertEqual(result.selected[1].candidate.quantized_score, Decimal("0.705"))


class FixtureMergeTest(unittest.TestCase):
    def test_fixture_end_to_end(self):
        scenario = load_scenario(BASE / "data/input.json")
        policy = TopKPolicy()
        result = merge_shards(
            scenario.pages,
            scenario.k,
            policy,
            query_id=scenario.query_id,
            withdrawn=scenario.withdrawn,
        )
        # d2 已撤下：按回收记录，不能当成普通低分候选。
        dispositions = {mc.candidate.doc_id: mc for mc in result.eliminated}
        self.assertEqual(dispositions[("d2")].disposition, Disposition.WITHDRAWN)
        self.assertFalse(dispositions["d2"].entered_topk)
        # d1 跨分片重复：只保留声明的代表来源（证据 e2 更新的 gpu-b）。
        self.assertEqual(dispositions["d1"].disposition, Disposition.ABSORBED_DUPLICATE)
        self.assertEqual(dispositions["d1"].absorbed_by, "d1")
        self.assertEqual(dispositions["d1"].representative_shard, "gpu-b")
        # 入选者：代表 d1（gpu-b）与 d3；k=3 不足额，无边界。
        self.assertEqual(
            [(mc.rank, mc.candidate.doc_id, mc.candidate.shard_id) for mc in result.selected],
            [(1, "d1", "gpu-b"), (2, "d3", "gpu-b")],
        )
        self.assertIsNone(result.cutoff)

    def test_fixture_input_parses_scores_exactly(self):
        payload = json.loads(
            (BASE / "data/input.json").read_text(encoding="utf-8"),
            parse_float=Decimal,
        )
        score = payload["shards"][0]["candidates"][0]["score"]
        self.assertIsInstance(score, Decimal)
        self.assertEqual(score, Decimal("0.8"))


class MergeRulesTest(unittest.TestCase):
    def test_withdrawn_high_score_doc_is_reclaimed_not_ranked(self):
        policy = TopKPolicy()
        pages = [page("s1", [cand("a", "0.99"), cand("b", "0.1")], depth=2)]
        result = merge_shards(pages, 1, policy, withdrawn={"a"})
        self.assertEqual([mc.candidate.doc_id for mc in result.selected], ["b"])
        record = result.eliminated[0]
        self.assertEqual(record.disposition, Disposition.WITHDRAWN)
        self.assertFalse(record.disposition.counts_as_model_preference)

    def test_stale_evidence_is_rejected_without_consuming_slot(self):
        policy = TopKPolicy(min_evidence_version="e2")
        pages = [
            page("s1", [cand("a", "0.9", evidence="e1"), cand("b", "0.8", evidence="e2")], depth=2)
        ]
        result = merge_shards(pages, 1, policy)
        self.assertEqual([mc.candidate.doc_id for mc in result.selected], ["b"])
        self.assertEqual(result.eliminated[0].disposition, Disposition.EVIDENCE_STALE)

    def test_boundary_explains_eliminated_candidates(self):
        policy = TopKPolicy()
        pages = [
            page(
                "s1",
                [cand("a", "0.9"), cand("b", "0.8"), cand("c", "0.7"), cand("d", "0.6")],
                depth=4,
            )
        ]
        result = merge_shards(pages, 2, policy)
        self.assertEqual([mc.candidate.doc_id for mc in result.selected], ["a", "b"])
        self.assertEqual(result.cutoff.doc_id, "b")
        losers = {mc.candidate.doc_id: mc for mc in result.eliminated}
        self.assertEqual(set(losers), {"c", "d"})
        for mc in losers.values():
            self.assertEqual(mc.disposition, Disposition.NOT_IN_TOPK)
            self.assertIsNotNone(mc.lost_to)
            self.assertEqual(mc.lost_to.doc_id, "b")
            self.assertIn("b", mc.reason)

    def test_representative_prefers_fresher_evidence_then_priority(self):
        policy = TopKPolicy(shard_priority=("s2", "s1"))
        pages = [
            page("s1", [cand("d1", "0.9", evidence="e1", shard="s1")], depth=1),
            page("s2", [cand("d1", "0.8", evidence="e2", shard="s2")], depth=1),
        ]
        result = merge_shards(pages, 1, policy)
        # 声明的代表规则：证据新者优先，即使分数较低。
        self.assertEqual(result.selected[0].candidate.shard_id, "s2")
        absorbed = result.eliminated[0]
        self.assertEqual(absorbed.disposition, Disposition.ABSORBED_DUPLICATE)
        self.assertEqual(absorbed.representative_shard, "s2")

    def test_version_key_natural_order(self):
        self.assertLess(version_key("e2"), version_key("e10"))
        self.assertLess(version_key("e9"), version_key("e10"))
        self.assertEqual(version_key("v1.2"), version_key("v1.2"))

    def test_unsorted_page_violates_contract(self):
        policy = TopKPolicy()
        bad = page("s1", [cand("a", "0.1"), cand("b", "0.9")], depth=2)
        with self.assertRaises(ValueError):
            merge_shards([bad], 1, policy)


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.policy = TopKPolicy()

    def test_noop_when_invalidation_is_irrelevant(self):
        pages = [page("s1", [cand("a", "0.9"), cand("b", "0.8")], depth=2)]
        result = merge_shards(pages, 1, self.policy)
        plan = plan_repair(result, {"unknown-doc"})
        self.assertEqual(plan.kind, RepairKind.NOOP)

    def test_local_patch_when_coverage_holds(self):
        pages = [
            page("s1", [cand("a", "0.9", shard="s1"), cand("b", "0.8", shard="s1")], depth=2),
            page("s2", [cand("c", "0.85", shard="s2"), cand("d", "0.7", shard="s2")], depth=2),
        ]
        result = merge_shards(pages, 2, self.policy)
        self.assertEqual([mc.candidate.doc_id for mc in result.selected], ["a", "c"])
        # 重排阶段发现 c 的证据失效。
        plan = plan_repair(result, {"c"})
        self.assertEqual(plan.kind, RepairKind.LOCAL_PATCH)
        self.assertEqual(plan.refetch_shards, ())
        self.assertEqual(
            [mc.candidate.doc_id for mc in plan.result.selected], ["a", "b"]
        )
        rejected = {mc.candidate.doc_id: mc for mc in plan.result.eliminated}["c"]
        self.assertEqual(rejected.disposition, Disposition.EVIDENCE_STALE)
        self.assertTrue(rejected.entered_topk, "必须标记为进入后被证据拒绝")

    def test_refetch_when_unseen_tail_may_enter(self):
        pages = [
            page("s1", [cand("a", "0.95", shard="s1"), cand("b", "0.9", shard="s1")], depth=2),
            page("s2", [cand("c", "0.85", shard="s2"), cand("d", "0.8", shard="s2")], depth=2),
        ]
        result = merge_shards(pages, 2, self.policy)
        self.assertEqual([mc.candidate.doc_id for mc in result.selected], ["a", "b"])
        plan = plan_repair(result, {"a"})
        self.assertEqual(plan.kind, RepairKind.REFETCH)
        self.assertEqual(plan.refetch_shards, ("s1",))
        self.assertIn("s1", plan.reasons[0])

    def test_refetch_when_pool_cannot_fill_k(self):
        pages = [
            page("s1", [cand("a", "0.9", shard="s1")], depth=2),  # 已取尽
            page("s2", [cand("b", "0.8", shard="s2")], depth=1),  # 未取尽
        ]
        result = merge_shards(pages, 2, self.policy)
        plan = plan_repair(result, {"a"})
        self.assertEqual(plan.kind, RepairKind.REFETCH)
        self.assertEqual(plan.refetch_shards, ("s2",))

    def test_local_patch_with_short_result_when_all_shards_exhausted(self):
        pages = [
            page("s1", [cand("a", "0.9", shard="s1")], depth=2),
            page("s2", [cand("b", "0.8", shard="s2")], depth=2),
        ]
        result = merge_shards(pages, 2, self.policy)
        plan = plan_repair(result, {"a"})
        self.assertEqual(plan.kind, RepairKind.LOCAL_PATCH)
        self.assertEqual([mc.candidate.doc_id for mc in plan.result.selected], ["b"])


class ExposureAndRerankTest(unittest.TestCase):
    def test_exposure_log_distinguishes_three_states(self):
        policy = TopKPolicy()
        pages = [
            page("s1", [cand("dup", "0.9", shard="s1"), cand("gone", "0.85", shard="s1")], depth=2),
            page(
                "s2",
                [cand("dup", "0.9", evidence="e2", shard="s2"), cand("low", "0.1", shard="s2")],
                depth=2,
            ),
        ]
        result = merge_shards(pages, 1, policy, query_id="q", withdrawn={"gone"})
        log = {(r.doc_id, r.shard_id): r for r in exposure_log(result)}
        self.assertEqual(log[("dup", "s2")].disposition, Disposition.SELECTED)
        self.assertTrue(log[("dup", "s2")].counts_as_model_preference)
        self.assertEqual(log[("low", "s2")].disposition, Disposition.NOT_IN_TOPK)
        self.assertTrue(log[("low", "s2")].counts_as_model_preference)
        self.assertEqual(log[("dup", "s1")].disposition, Disposition.ABSORBED_DUPLICATE)
        self.assertFalse(log[("dup", "s1")].counts_as_model_preference)
        self.assertEqual(log[("gone", "s1")].disposition, Disposition.WITHDRAWN)
        self.assertFalse(log[("gone", "s1")].counts_as_model_preference)
        self.assertTrue(log[("gone", "s1")].is_reclamation)

    def test_exposure_marks_rejected_after_selection(self):
        policy = TopKPolicy()
        pages = [
            page("s1", [cand("a", "0.9", shard="s1"), cand("b", "0.8", shard="s1")], depth=2),
            page("s2", [cand("c", "0.85", shard="s2"), cand("d", "0.7", shard="s2")], depth=2),
        ]
        result = merge_shards(pages, 2, policy, query_id="q")
        plan = plan_repair(result, {"c"})
        log = {r.doc_id: r for r in exposure_log(plan.result)}
        self.assertEqual(log["c"].disposition, Disposition.EVIDENCE_STALE)
        self.assertTrue(log["c"].entered_topk)
        self.assertFalse(log["c"].counts_as_model_preference)
        self.assertEqual(log["d"].disposition, Disposition.NOT_IN_TOPK)
        self.assertFalse(log["d"].entered_topk)

    def test_rerank_payload_carries_precision_and_version(self):
        policy = TopKPolicy()
        fine = ScorePrecision(scale=4)
        pages = [
            page(
                "s1",
                [Candidate("a", Decimal("0.9"), "e3", "s1", fine)],
                depth=1,
            )
        ]
        result = merge_shards(pages, 1, policy, query_id="q-1")
        payload = to_rerank_payload(result)
        self.assertEqual(payload["semantics_version"], policy.semantics_version)
        entry = payload["candidates"][0]
        self.assertEqual(entry["doc_id"], "a")
        self.assertEqual(entry["quantized_score"], "0.9000")
        self.assertEqual(entry["score_scale"], 4)
        self.assertEqual(entry["evidence_version"], "e3")
        self.assertEqual(payload["cutoff"]["doc_id"], "a")
        json.dumps(payload)  # 必须可 JSON 序列化

    def test_merge_is_reproducible(self):
        policy = TopKPolicy()
        pages = [
            page("s1", [cand("a", "0.9", shard="s1"), cand("b", "0.9", shard="s1")], depth=2),
            page("s2", [cand("c", "0.9", shard="s2")], depth=1),
        ]
        first = merge_shards(pages, 2, policy)
        second = merge_shards(pages, 2, policy)
        self.assertEqual(
            [mc.candidate.doc_id for mc in first.selected],
            [mc.candidate.doc_id for mc in second.selected],
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
