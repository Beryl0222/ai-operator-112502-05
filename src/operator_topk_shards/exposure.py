"""曝光记录与重排载荷。

曝光记录把“未进入 TopK”“进入后被证据拒绝”“因重复被代表项吸收”
区分开，回收类记录 ``counts_as_model_preference=False``，下游策略
不会把回收误记成模型偏好。重排载荷携带量化分数、精度和证据版本，
保证重排阶段拿到与中央排序一致的比较语义。
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import Disposition, MergeResult


@dataclass(frozen=True)
class ExposureRecord:
    """一条曝光/淘汰记录，对应一个已取候选（含被吸收与被拒绝者）。"""

    query_id: str
    doc_id: str
    shard_id: str
    disposition: Disposition
    entered_topk: bool  # True 且为证据拒绝时表示“进入后被证据拒绝”
    counts_as_model_preference: bool
    rank: int | None
    detail: str

    @property
    def is_reclamation(self) -> bool:
        """是否属于回收（撤下/证据过期），与模型偏好无关。"""

        return self.disposition.is_evidence_rejection


def exposure_log(result: MergeResult) -> tuple[ExposureRecord, ...]:
    """从合并结果生成曝光记录，入选者在前，淘汰者按文档序在后。"""

    records: list[ExposureRecord] = []
    for mc in (*result.selected, *result.eliminated):
        records.append(
            ExposureRecord(
                query_id=result.query_id,
                doc_id=mc.candidate.doc_id,
                shard_id=mc.candidate.shard_id,
                disposition=mc.disposition,
                entered_topk=mc.entered_topk,
                counts_as_model_preference=mc.disposition.counts_as_model_preference,
                rank=mc.rank,
                detail=mc.reason,
            )
        )
    return tuple(records)


def to_rerank_payload(result: MergeResult) -> dict:
    """交给重排模型的载荷：入选候选及其精度/版本信息和比较语义版本。

    分数以字符串形式输出量化后的 ``Decimal``，避免 JSON 浮点丢失精度。
    """

    return {
        "query_id": result.query_id,
        "semantics_version": result.semantics_version,
        "k": result.k,
        "cutoff": (
            None
            if result.cutoff is None
            else {
                "rank": result.cutoff.rank,
                "doc_id": result.cutoff.doc_id,
                "shard_id": result.cutoff.shard_id,
                "quantized_score": str(result.cutoff.quantized_score),
                "evidence_version": result.cutoff.evidence_version,
            }
        ),
        "candidates": [
            {
                "rank": mc.rank,
                "doc_id": mc.candidate.doc_id,
                "shard_id": mc.candidate.shard_id,
                "quantized_score": str(mc.candidate.quantized_score),
                "score_scale": mc.candidate.precision.scale,
                "evidence_version": mc.candidate.evidence_version,
            }
            for mc in result.selected
        ],
    }
