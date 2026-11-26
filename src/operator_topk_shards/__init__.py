"""分片 TopK 与中央合并算子包。

公开入口：统一比较语义（精度量化与业务 tie-break）、分片 TopK、
中央合并、失效修复决策、曝光记录与重排载荷。
"""

from .compare import (
    COMPARE_SEMANTICS_VERSION,
    ScorePrecision,
    TopKPolicy,
    representative_key,
    sort_key,
    version_key,
)
from .exposure import ExposureRecord, exposure_log, to_rerank_payload
from .loader import Scenario, load_scenario
from .model import (
    Boundary,
    Candidate,
    Disposition,
    MergedCandidate,
    MergeResult,
    ShardPage,
)
from .operators import ShardTopKResult, merge_shards, shard_topk
from .repair import RepairKind, RepairPlan, plan_repair

__all__ = [
    "COMPARE_SEMANTICS_VERSION",
    "Boundary",
    "Candidate",
    "Disposition",
    "ExposureRecord",
    "MergedCandidate",
    "MergeResult",
    "RepairKind",
    "RepairPlan",
    "Scenario",
    "ScorePrecision",
    "ShardPage",
    "ShardTopKResult",
    "TopKPolicy",
    "exposure_log",
    "load_scenario",
    "merge_shards",
    "plan_repair",
    "representative_key",
    "shard_topk",
    "sort_key",
    "to_rerank_payload",
    "version_key",
]
