"""候选失效后的修复算子：局部修补或回到受影响分片重新取数。

重排阶段可能在中央排序完成后才发现某个候选的证据已失效。失效候选
不能当成普通低分候选，必须重新裁定 TopK：

* 若已取回的局部结果仍覆盖新的候选范围（每个未取尽分片的未见尾部
  都不可能进入新 TopK），允许局部修补；
* 否则必须回到受影响的分片重新取数。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Collection

from .compare import sort_key
from .model import MergeResult
from .operators import merge_shards


class RepairKind(StrEnum):
    NOOP = "noop"  # 失效集合不影响已取结果
    LOCAL_PATCH = "local_patch"  # 局部结果仍覆盖候选范围，直接修补
    REFETCH = "refetch"  # 必须回到受影响分片重新取数


@dataclass(frozen=True)
class RepairPlan:
    """修复决策。

    ``result`` 在 LOCAL_PATCH/NOOP 时是修补后的合并结果；REFETCH 时
    是基于现有数据的重算结果（仅供参考，不能当作最终 TopK 使用），
    ``refetch_shards`` 与 ``reasons`` 说明必须重取的分片及原因。
    """

    kind: RepairKind
    result: MergeResult
    refetch_shards: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


def plan_repair(result: MergeResult, invalidated: Collection[str]) -> RepairPlan:
    """根据新发现的失效文档，决定局部修补还是回分片重取。

    覆盖性判断：修补后的 TopK 边界确定后，任何未取尽分片（返回数等于
    请求深度）的最后一个已取候选若不比新边界差，则其未见尾部可能进入
    新 TopK，该分片必须重取；若修补后连 ``k`` 个有效候选都凑不齐，
    所有未取尽分片都必须重取。
    """

    newly = frozenset(invalidated) - result.withdrawn - result.invalidated
    pool_docs = {c.doc_id for page in result.pages for c in page.candidates}
    effective = newly & pool_docs
    if not effective:
        return RepairPlan(kind=RepairKind.NOOP, result=result)

    patched = merge_shards(
        result.pages,
        result.k,
        result.policy,
        query_id=result.query_id,
        withdrawn=result.withdrawn,
        invalidated=result.invalidated | effective,
    )
    # 中央排序完成后才被证据拒绝的候选，必须标记“进入后被证据拒绝”，
    # 曝光记录才能把它和“未进入 TopK”区分开。
    previously_selected = {mc.candidate.doc_id for mc in result.selected}
    patched = replace(
        patched,
        eliminated=tuple(
            replace(
                mc,
                entered_topk=True,
                reason=mc.reason + "；该候选此前已进入 TopK，属于进入后被证据拒绝",
            )
            if mc.candidate.doc_id in previously_selected
            and mc.disposition.is_evidence_rejection
            else mc
            for mc in patched.eliminated
        ),
    )

    refetch: list[str] = []
    reasons: list[str] = []
    if len(patched.selected) < result.k:
        for page in result.pages:
            if not page.exhausted:
                refetch.append(page.shard_id)
                reasons.append(
                    f"分片 {page.shard_id}：失效后仅剩 {len(patched.selected)} 个有效候选，"
                    f"不足 k={result.k}，且该分片可能还有未取回的候选"
                )
    else:
        cutoff_key = sort_key(patched.selected[-1].candidate, result.policy)
        for page in result.pages:
            if page.exhausted or not page.candidates:
                continue
            tail_bound = sort_key(page.candidates[-1], result.policy)
            if tail_bound < cutoff_key:
                refetch.append(page.shard_id)
                reasons.append(
                    f"分片 {page.shard_id}：其未见尾部可能进入新 TopK"
                    f"（已取末位 {page.candidates[-1].doc_id} 排在新边界 "
                    f"{patched.selected[-1].candidate.doc_id} 之前），必须重新取数"
                )
    if refetch:
        return RepairPlan(
            kind=RepairKind.REFETCH,
            result=patched,
            refetch_shards=tuple(refetch),
            reasons=tuple(reasons),
        )
    return RepairPlan(kind=RepairKind.LOCAL_PATCH, result=patched)
