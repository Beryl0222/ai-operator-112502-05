"""本地合成输入（data/input.json 格式）的加载器。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from .compare import ScorePrecision
from .model import Candidate, ShardPage


@dataclass(frozen=True)
class Scenario:
    """一次查询的分片输入：各分片页、TopK 大小和撤下列表。"""

    query_id: str
    k: int
    pages: tuple[ShardPage, ...]
    withdrawn: frozenset[str]


def load_scenario(path: str | Path, *, default_scale: int = 6) -> Scenario:
    """加载输入文件。

    分数用 ``parse_float=Decimal`` 精确解析，避免二进制浮点噪声进入
    比较。分片可用 ``score_scale`` 字段声明自己的分数精度，未声明时
    使用 ``default_scale``。每个分片列出的候选视为该分片已按请求深度
    返回的局部 TopK 页。
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal)
    pages: list[ShardPage] = []
    for shard in payload["shards"]:
        precision = ScorePrecision(scale=int(shard.get("score_scale", default_scale)))
        candidates = tuple(
            Candidate(
                doc_id=raw["doc_id"],
                score=raw["score"],
                evidence_version=raw["evidence_version"],
                shard_id=shard["shard_id"],
                precision=precision,
            )
            for raw in shard["candidates"]
        )
        pages.append(
            ShardPage(
                shard_id=shard["shard_id"],
                requested_depth=len(candidates),
                candidates=candidates,
            )
        )
    return Scenario(
        query_id=payload["query_id"],
        k=int(payload["k"]),
        pages=tuple(pages),
        withdrawn=frozenset(payload.get("withdrawn", ())),
    )
