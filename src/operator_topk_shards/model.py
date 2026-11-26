"""算子数据模型：候选、处置类别、分片页、边界与合并结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from .compare import ScorePrecision, TopKPolicy


@dataclass(frozen=True)
class Candidate:
    """一个分片候选。

    ``score`` 在构造时强制转成 ``Decimal``（经 ``str`` 中转），避免
    二进制浮点噪声进入比较；``precision`` 是分片声明的分数精度，
    随候选一路传到重排阶段。
    """

    doc_id: str
    score: Decimal
    evidence_version: str
    shard_id: str
    precision: ScorePrecision = field(default_factory=ScorePrecision)

    def __post_init__(self) -> None:
        if not isinstance(self.score, Decimal):
            object.__setattr__(self, "score", Decimal(str(self.score)))

    @property
    def quantized_score(self) -> Decimal:
        """按声明精度量化后的分数，即参与统一比较的值。"""

        return self.precision.quantize(self.score)


class Disposition(StrEnum):
    """候选在中央排序/重排/曝光记录中的最终处置类别。

    下游策略据此区分“排名结果”与“回收”：只有 ``SELECTED`` 和
    ``NOT_IN_TOPK`` 反映模型偏好；撤回、证据过期和重复吸收都属于
    回收/归并，不能记成模型偏好。
    """

    SELECTED = "selected"  # 进入 TopK，交付重排
    NOT_IN_TOPK = "not_in_topk"  # 有效候选，排名在边界之外
    ABSORBED_DUPLICATE = "absorbed_duplicate"  # 重复文档，被代表来源吸收
    WITHDRAWN = "withdrawn"  # 文档已撤下
    EVIDENCE_STALE = "evidence_stale"  # 证据版本过期/失效

    @property
    def is_evidence_rejection(self) -> bool:
        """是否属于证据拒绝（撤下或过期），而非普通低分淘汰。"""

        return self in (Disposition.WITHDRAWN, Disposition.EVIDENCE_STALE)

    @property
    def counts_as_model_preference(self) -> bool:
        """是否可作为模型偏好信号（回收类一律为 False）。"""

        return self in (Disposition.SELECTED, Disposition.NOT_IN_TOPK)


@dataclass(frozen=True)
class ShardPage:
    """一个分片返回的局部 TopK 页。

    契约：``candidates`` 必须按统一比较语义（
    :func:`operator_topk_shards.compare.sort_key`）升序排好，
    修复算子的覆盖性判断依赖这一序。
    """

    shard_id: str
    requested_depth: int
    candidates: tuple[Candidate, ...] = ()

    def __post_init__(self) -> None:
        if self.requested_depth < 1:
            raise ValueError("requested_depth 必须 >= 1")
        if len(self.candidates) > self.requested_depth:
            raise ValueError("返回候选数超过请求深度")
        object.__setattr__(self, "candidates", tuple(self.candidates))

    @property
    def exhausted(self) -> bool:
        """返回数少于请求深度，说明该分片没有未见的尾部候选。"""

        return len(self.candidates) < self.requested_depth


@dataclass(frozen=True)
class Boundary:
    """TopK 边界：最后一个进入 TopK 的候选，用于解释被淘汰者。"""

    rank: int
    doc_id: str
    shard_id: str
    quantized_score: Decimal
    evidence_version: str

    def explain(self) -> str:
        return (
            f"rank {self.rank}: {self.doc_id} (shard={self.shard_id}, "
            f"score={self.quantized_score}, evidence={self.evidence_version})"
        )


@dataclass(frozen=True)
class MergedCandidate:
    """中央合并后的单个候选及其处置信息。

    ``entered_topk`` 区分“未进入 TopK”与“进入后被证据拒绝”：
    后者只在中央排序完成后证据失效（重排阶段发现）时出现。
    """

    candidate: Candidate
    disposition: Disposition
    reason: str
    rank: int | None = None
    entered_topk: bool = False
    absorbed_by: str | None = None  # 重复吸收时，代表文档的 doc_id
    representative_shard: str | None = None  # 代表来源所在分片
    lost_to: Boundary | None = None  # not_in_topk 时淘汰它的边界


@dataclass(frozen=True)
class MergeResult:
    """中央合并结果：入选、淘汰、边界与用于修复决策的溯源信息。"""

    query_id: str
    k: int
    policy: TopKPolicy
    pages: tuple[ShardPage, ...]
    selected: tuple[MergedCandidate, ...]
    eliminated: tuple[MergedCandidate, ...]
    cutoff: Boundary | None
    withdrawn: frozenset[str] = frozenset()
    invalidated: frozenset[str] = frozenset()

    @property
    def semantics_version(self) -> str:
        return self.policy.semantics_version
