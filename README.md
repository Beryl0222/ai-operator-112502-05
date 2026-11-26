# 分段 TopK 检索的并列裁定与候选回收

这是一个 Python 算子工程的资料基线，包含与 分片候选、并列分数、证据版本和撤回资料。 运行约定和合成输入。资料文件只描述输入对象、版本和边界，不包含算子实现。

## 环境

项目运行和资料检查仅依赖 Python 标准库。运行测试与打包验证前安装锁定的测试工具：

```bash
python -m pip install -e .
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python -m build --wheel --no-isolation
```

## 资料

`data/input.json` 是可重复使用的本地合成输入，`data/schema.json` 记录字段含义和允许的状态。包目录保留公开入口的命名空间；调用方可以在此基础上接入自己的批处理或推理流程。

## 算子

包内交付分片 TopK 与中央合并算子，仅依赖标准库：

- `shard_topk`：分片局部 TopK。所有比较先按分片声明的 `ScorePrecision` 把分数量化成 `Decimal`（ROUND_HALF_EVEN），再按统一业务 tie-break 链（量化分数 → 证据版本 → 分片优先级 → `doc_id`）排出全序，结果与分片来源和浮点噪声无关、可复现。
- `merge_shards`：中央合并。撤下（`withdrawn`）与证据过期（`invalidated` 或低于 `min_evidence_version`）的候选按回收记录，不参与排名、不占用 TopK 名额；同一 `doc_id` 只保留声明的代表来源（证据新者优先，其次分数与分片优先级），其余记为 `ABSORBED_DUPLICATE`；入选者之外的候选记为 `NOT_IN_TOPK` 并携带淘汰它的边界（`Boundary`），足以解释淘汰原因。
- `plan_repair`：重排阶段发现证据失效后的修复决策。若已取回的局部结果仍覆盖新的候选范围（每个未取尽分片的未见尾部都不可能进入新 TopK），返回 `LOCAL_PATCH`；否则返回 `REFETCH` 及必须重取的分片和原因。进入 TopK 后才被证据拒绝的候选会标记 `entered_topk=True`。
- `exposure_log` / `to_rerank_payload`：曝光记录区分“未进入 TopK”“进入后被证据拒绝”“因重复被代表项吸收”，回收类记录 `counts_as_model_preference=False`，避免被误记成模型偏好；重排载荷携带量化分数、精度（`score_scale`）、证据版本和比较语义版本（`semantics_version`）。

```python
from operator_topk_shards import TopKPolicy, load_scenario, merge_shards, plan_repair

scenario = load_scenario("data/input.json")
result = merge_shards(
    scenario.pages, scenario.k, TopKPolicy(),
    query_id=scenario.query_id, withdrawn=scenario.withdrawn,
)
plan = plan_repair(result, {"d3"})  # 重排阶段发现 d3 证据失效
```
