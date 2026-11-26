"""统一比较语义：分数精度量化、证据版本序和业务 tie-break 链。

不同分片的分数精度可能不同。所有比较先按分片声明的精度把分数量化成
``Decimal``，再在同一条全序 tie-break 链上排序，因此结果与分片来源、
浮点表示噪声无关，可以复现。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
from functools import total_ordering
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型标注
    from .model import Candidate

#: 比较语义版本。语义变更必须提升版本号，重排阶段按此校验结果可复现。
COMPARE_SEMANTICS_VERSION = "topk-compare/v1"


@dataclass(frozen=True)
class ScorePrecision:
    """分片声明的分数精度：``scale`` 为小数点后有效位数。

    比较前用 ROUND_HALF_EVEN 把原始分数量化到该精度，消除
    ``0.1 + 0.2`` 之类的二进制浮点噪声，保证跨分片比较可复现。
    """

    scale: int = 6

    def __post_init__(self) -> None:
        if self.scale < 0:
            raise ValueError("scale 必须 >= 0")

    @property
    def quantum(self) -> Decimal:
        return Decimal(1).scaleb(-self.scale)

    def quantize(self, value: Decimal) -> Decimal:
        return value.quantize(self.quantum, rounding=ROUND_HALF_EVEN)


@total_ordering
class Desc:
    """把值包装成“越大越靠前”的比较方向，用于构造升序元组 key。"""

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Desc):
            return NotImplemented
        return self.value == other.value

    def __lt__(self, other: "Desc") -> bool:
        if not isinstance(other, Desc):
            return NotImplemented
        return other.value < self.value

    def __hash__(self) -> int:
        return hash(self.value)

    def __repr__(self) -> str:
        return f"Desc({self.value!r})"


_VERSION_TOKEN = re.compile(r"(\d+)")


def version_key(version: str) -> tuple:
    """证据版本的自然序 key：``e2 < e10``，且与具体格式无关。

    每段包装成 ``(kind, value)``，数字段 kind=1、文本段 kind=0，
    保证任意两个版本的 key 可以安全比较（同位类型一致）。
    """

    parts = _VERSION_TOKEN.split(version)
    key: list[tuple[int, object]] = []
    for index, part in enumerate(parts):
        if index % 2 == 1:
            key.append((1, int(part)))
        else:
            key.append((0, part))
    return tuple(key)


@dataclass(frozen=True)
class TopKPolicy:
    """分片 TopK 与中央合并共用的业务裁定策略。

    排名全序（靠前者优）：

    1. 量化后分数，高者优先；
    2. 证据版本，新者优先（``prefer_fresh_evidence`` 开启时）；
    3. 分片优先级表，表内靠前者优先，表外分片按 ``shard_id`` 字典序；
    4. ``doc_id`` 字典序（最终唯一键，保证全序、结果可复现）。

    ``min_evidence_version`` 声明中央接受的最低证据版本，低于它的候选
    视为证据过期，不能当成普通低分候选处理。
    """

    shard_priority: tuple[str, ...] = ()
    prefer_fresh_evidence: bool = True
    min_evidence_version: str | None = None
    semantics_version: str = COMPARE_SEMANTICS_VERSION

    def shard_rank(self, shard_id: str) -> tuple[int, str]:
        """分片在优先级表中的位次；未声明的分片排在表后、按 id 排序。"""

        try:
            return (self.shard_priority.index(shard_id), shard_id)
        except ValueError:
            return (len(self.shard_priority), shard_id)


def sort_key(candidate: "Candidate", policy: TopKPolicy) -> tuple:
    """候选的排名 key（升序 = 更优）。结构固定，可安全相互比较。"""

    key: list[object] = [Desc(candidate.precision.quantize(candidate.score))]
    if policy.prefer_fresh_evidence:
        key.append(Desc(version_key(candidate.evidence_version)))
    key.append(policy.shard_rank(candidate.shard_id))
    key.append(candidate.doc_id)
    return tuple(key)


def representative_key(candidate: "Candidate", policy: TopKPolicy) -> tuple:
    """重复文档的代表来源裁定 key（升序 = 更适合当代表）。

    声明的代表规则：证据版本新者优先，其次量化分数高者，再按分片
    优先级，最后 ``doc_id`` 兜底，保证结果确定且可解释。
    """

    key: list[object] = []
    if policy.prefer_fresh_evidence:
        key.append(Desc(version_key(candidate.evidence_version)))
    key.append(Desc(candidate.precision.quantize(candidate.score)))
    key.append(policy.shard_rank(candidate.shard_id))
    key.append(candidate.doc_id)
    return tuple(key)
