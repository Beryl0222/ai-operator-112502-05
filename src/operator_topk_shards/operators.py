"""分片 TopK 算子与中央合并算子。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Iterable

from .compare import TopKPolicy, representative_key, sort_key, version_key
from .model import (
    Boundary,
    Candidate,
    Disposition,
    MergedCandidate,
    MergeResult,
    ShardPage,
)


@dataclass(frozen=True)
class ShardTopKResult:
    """分片局部 TopK 的输出：排序截断后的页、被截掉的候选和边界。"""

    page: ShardPage
    dropped: tuple[Candidate, ...]
    boundary: Boundary | None  # 页内最后一名；其后的候选都排在它之外


def shard_topk(
    shard_id: str,
    candidates: Iterable[Candidate],
    depth: int,
    policy: TopKPolicy,
) -> ShardTopKResult:
    """分片局部 TopK：按统一比较语义排序并截取前 ``depth`` 名。

    分片只负责排名与截断；撤回、证据有效性和跨分片去重由中央合并
    裁定。返回的页即后续合并与修复算子的输入。
    """

    if depth < 1:
        raise ValueError("depth 必须 >= 1")
    ordered = sorted(candidates, key=lambda c: sort_key(c, policy))
    for candidate in ordered:
        if candidate.shard_id != shard_id:
            raise ValueError(
                f"候选 {candidate.doc_id} 的 shard_id={candidate.shard_id} 与分片 {shard_id} 不一致"
            )
    kept = tuple(ordered[:depth])
    dropped = tuple(ordered[depth:])
    boundary = None
    if kept:
        last = kept[-1]
        boundary = Boundary(
            rank=len(kept),
            doc_id=last.doc_id,
            shard_id=last.shard_id,
            quantized_score=last.quantized_score,
            evidence_version=last.evidence_version,
        )
    return ShardTopKResult(
        page=ShardPage(shard_id=shard_id, requested_depth=depth, candidates=kept),
        dropped=dropped,
        boundary=boundary,
    )


def _check_page_order(pages: tuple[ShardPage, ...], policy: TopKPolicy) -> None:
    """校验分片页满足统一排序契约（修复算子的覆盖性判断依赖它）。"""

    for page in pages:
        keys = [sort_key(c, policy) for c in page.candidates]
        if keys != sorted(keys):
            raise ValueError(
                f"分片 {page.shard_id} 的候选未按统一比较语义排序，违反 ShardPage 契约"
            )


def merge_shards(
    pages: Iterable[ShardPage],
    k: int,
    policy: TopKPolicy,
    *,
    query_id: str = "",
    withdrawn: Collection[str] = (),
    invalidated: Collection[str] = (),
    validate_order: bool = True,
) -> MergeResult:
    """中央合并：证据过滤 → 代表源去重 → 全序排名 → 边界标注。

    处理顺序保证撤回/过期文档不会占用 TopK 名额，也不会被当成普通
    低分候选：

    1. ``withdrawn``（已撤下）与 ``invalidated``/低于
       ``min_evidence_version``（证据过期）的候选直接以对应
       :class:`Disposition` 记录，不参与排名；
    2. 同一 ``doc_id`` 的重复候选按声明的代表规则裁定，非代表候选记为
       ``ABSORBED_DUPLICATE`` 并指向代表来源；
    3. 代表候选按统一全序排名，前 ``k`` 名为 ``SELECTED``，其余记为
       ``NOT_IN_TOPK`` 并携带淘汰它的边界，足以解释淘汰原因。
    """

    if k < 1:
        raise ValueError("k 必须 >= 1")
    pages = tuple(pages)
    if validate_order:
        _check_page_order(pages, policy)
    withdrawn_set = frozenset(withdrawn)
    invalidated_set = frozenset(invalidated)
    min_version = (
        version_key(policy.min_evidence_version)
        if policy.min_evidence_version is not None
        else None
    )

    eliminated: list[MergedCandidate] = []
    valid: list[Candidate] = []
    for page in pages:
        for candidate in page.candidates:
            if candidate.doc_id in withdrawn_set:
                eliminated.append(
                    MergedCandidate(
                        candidate=candidate,
                        disposition=Disposition.WITHDRAWN,
                        reason=(
                            f"文档 {candidate.doc_id} 已撤下，按回收处理，"
                            "不参与排名、不占用 TopK 名额"
                        ),
                    )
                )
            elif candidate.doc_id in invalidated_set:
                eliminated.append(
                    MergedCandidate(
                        candidate=candidate,
                        disposition=Disposition.EVIDENCE_STALE,
                        reason=(
                            f"文档 {candidate.doc_id} 的证据版本 "
                            f"{candidate.evidence_version} 已失效，按回收处理"
                        ),
                    )
                )
            elif min_version is not None and version_key(candidate.evidence_version) < min_version:
                eliminated.append(
                    MergedCandidate(
                        candidate=candidate,
                        disposition=Disposition.EVIDENCE_STALE,
                        reason=(
                            f"证据版本 {candidate.evidence_version} 低于要求的 "
                            f"{policy.min_evidence_version}，按回收处理"
                        ),
                    )
                )
            else:
                valid.append(candidate)

    # 代表源去重：每个 doc_id 只保留声明的代表来源。
    groups: dict[str, list[Candidate]] = {}
    for candidate in valid:
        groups.setdefault(candidate.doc_id, []).append(candidate)
    representatives: list[Candidate] = []
    for doc_id, members in groups.items():
        ordered_members = sorted(members, key=lambda c: representative_key(c, policy))
        representative = ordered_members[0]
        representatives.append(representative)
        for other in ordered_members[1:]:
            eliminated.append(
                MergedCandidate(
                    candidate=other,
                    disposition=Disposition.ABSORBED_DUPLICATE,
                    absorbed_by=doc_id,
                    representative_shard=representative.shard_id,
                    reason=(
                        f"与 {representative.shard_id} 的候选重复（doc_id={doc_id}），"
                        f"由代表来源吸收：代表证据版本 {representative.evidence_version}、"
                        f"量化分数 {representative.quantized_score}"
                    ),
                )
            )

    # 全序排名与边界标注。
    ranked = sorted(representatives, key=lambda c: sort_key(c, policy))
    selected: list[MergedCandidate] = []
    for index, candidate in enumerate(ranked[:k]):
        selected.append(
            MergedCandidate(
                candidate=candidate,
                disposition=Disposition.SELECTED,
                rank=index + 1,
                entered_topk=True,
                reason=f"排名第 {index + 1}，进入 TopK（k={k}），交付重排",
            )
        )
    cutoff: Boundary | None = None
    if len(selected) == k:
        last = selected[-1].candidate
        cutoff = Boundary(
            rank=k,
            doc_id=last.doc_id,
            shard_id=last.shard_id,
            quantized_score=last.quantized_score,
            evidence_version=last.evidence_version,
        )
    for candidate in ranked[k:]:
        eliminated.append(
            MergedCandidate(
                candidate=candidate,
                disposition=Disposition.NOT_IN_TOPK,
                lost_to=cutoff,
                reason=(
                    "有效候选，排名在边界之外；边界："
                    + (cutoff.explain() if cutoff is not None else "无")
                ),
            )
        )

    eliminated.sort(key=lambda mc: (mc.candidate.doc_id, mc.candidate.shard_id, mc.disposition))
    return MergeResult(
        query_id=query_id,
        k=k,
        policy=policy,
        pages=pages,
        selected=tuple(selected),
        eliminated=tuple(eliminated),
        cutoff=cutoff,
        withdrawn=withdrawn_set,
        invalidated=invalidated_set,
    )
