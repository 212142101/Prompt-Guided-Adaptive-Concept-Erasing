# CLLIP + CLASS + DOMAIN

## 中文

这是一个基于 CLIP 的域泛化实验项目，目前采用的主方法是 **多分支 residual expert + source-domain reliability router 动态选择**。

核心思想：

```text
branch_logits = [vanilla_clip, source_prompt, free_expert, text_expert]
final_logits = reliability_router(image_feature, branch_logits)
```

也就是说，不再只依赖某一个 expert，也不直接用 expert 替代 CLIP。系统先得到多个分支的预测，再训练一个动态 router，对每张测试图单独分配分支权重。

当前采用的方法是：

1. 缓存冻结 CLIP image features。
2. 训练两个轻量 residual experts：`free_expert` 和 `text_expert`。
3. 收集四个分支的 logits：原生 CLIP、source prompt、free expert、text expert。
4. 训练 `train_meta_router_dg.py`，每一步把一个 source domain 当作伪目标域，其它 source domains 当作 support，并学习每个分支在当前样本上的可靠性。
5. 用 source-domain balanced accuracy 选择 router checkpoint，不使用 target label。

当前推荐入口：

```bash
python scripts/run_dataset_all.py \
  --dataset PACS \
  --target_domain all \
  --cache_root feature_cache_20260507_fixed \
  --output_root runs_pacs_meta_20260507 \
  --devices 0,1,2,3 \
  --router_trainer meta \
  --router_objective reliability \
  --router_all4_tag meta_router_all4 \
  --router_no_clip_tag meta_router_no_clip
```

最新 PACS 结果保存在：

```text
runs_pacs_meta_20260507/PACS_all_ViT-B-16_summary.json
```

结果摘要：

```text
target          CLIP     source   free    text    meta_all4  meta_no_clip
art_painting    97.266   97.754   97.412  97.510  97.852     97.900
cartoon         99.104   99.232   99.275  99.445  99.317     99.317
photo           99.940   99.940   99.940  99.940  99.940     99.940
sketch          88.165   89.997   90.863  91.041  91.626     91.830
macro           96.119   96.731   96.872  96.984  97.184     97.247
```

更完整的方法说明和运行说明见：

```text
docs/METHOD_AND_RUNBOOK.md
```

## English

This is a CLIP-based domain generalization project. The current main method is **multi-branch residual experts plus source-domain reliability routing**.

Core idea:

```text
branch_logits = [vanilla_clip, source_prompt, free_expert, text_expert]
final_logits = reliability_router(image_feature, branch_logits)
```

The system does not let an expert directly replace CLIP. Instead, it collects predictions from multiple branches and trains a dynamic router that assigns branch weights per test image.

Current method:

1. Cache frozen CLIP image features.
2. Train two lightweight residual experts: `free_expert` and `text_expert`.
3. Collect logits from four branches: vanilla CLIP, source prompt, free expert, and text expert.
4. Train `train_meta_router_dg.py` with leave-one-source-domain episodes and per-sample branch reliability supervision.
5. Select the router checkpoint by source-domain balanced accuracy, without target labels.

Recommended entry point:

```bash
python scripts/run_dataset_all.py \
  --dataset PACS \
  --target_domain all \
  --cache_root feature_cache_20260507_fixed \
  --output_root runs_pacs_meta_20260507 \
  --devices 0,1,2,3 \
  --router_trainer meta \
  --router_objective reliability \
  --router_all4_tag meta_router_all4 \
  --router_no_clip_tag meta_router_no_clip
```

Latest PACS results:

```text
runs_pacs_meta_20260507/PACS_all_ViT-B-16_summary.json
```

See the full method and runbook:

```text
docs/METHOD_AND_RUNBOOK.md
```
