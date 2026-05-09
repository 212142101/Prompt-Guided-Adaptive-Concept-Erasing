# Method And Runbook / 方法与运行说明

## 1. Method Summary / 方法概览

### 中文

当前版本采用 **多分支预测 + 动态 reliability router**。稳定版默认四个预测分支分别是：

```text
0. vanilla_clip   原生 CLIP zero-shot logits
1. source_prompt  source-domain prompt logits
2. free_expert    自由 residual expert logits
3. text_expert    text-feature constrained residual expert logits
```

最终预测不是简单平均，也不是固定权重：

```text
final_logits = reliability_router(x, branch_logits)
```

router 对每张图单独判断每个分支是否可靠。`--router_objective reliability` 下默认是 hard selection；如果设置 `--router_topk_fusion > 1`，可以在 router 不确定时只融合 top-k 可靠分支。

Expert 的 residual anchor 已从 vanilla CLIP 改为 `source_prompt_logits`：

```text
expert_logits = source_prompt_logits + gate * delta
```

这样 CLIP 不再主导最终预测，只作为冻结 image/text feature 和保形参考。

训练 router 时不使用 target-domain label。`train_meta_router_dg.py` 会在 source domains 内部做 episode：

```text
support domains = source domains except one held-out source domain
query domain    = one held-out source domain
```

这样做的目的，是让 router 学会跨 source domain 的分支选择规律，而不是只在 pooled source 上过拟合。

### English

The current version uses **multi-branch prediction plus a dynamic reliability router**. The default five prediction branches are:

```text
0. vanilla_clip   vanilla CLIP zero-shot logits
1. source_prompt  source-domain prompt logits
2. free_expert    free residual expert logits
3. text_expert    text-feature constrained residual expert logits
```

The final prediction is not a fixed average:

```text
final_logits = reliability_router(x, branch_logits)
```

The router estimates branch reliability per image. With `--router_objective reliability`, inference uses hard selection by default. Setting `--router_topk_fusion > 1` enables top-k selective fusion when the router is uncertain.

The residual expert anchor is now `source_prompt_logits`, not vanilla CLIP:

```text
expert_logits = source_prompt_logits + gate * delta
```

CLIP is therefore a frozen feature/text-space reference, not the dominant final classifier.

The router does not use target-domain labels. `train_meta_router_dg.py` creates source-domain episodes:

```text
support domains = source domains except one held-out source domain
query domain    = one held-out source domain
```

This encourages the router to learn branch-selection behavior that transfers across source domains.

## 2. Pipeline / 流程

### 中文

完整流程由 `scripts/run_dataset_all.py` 串起来：

```text
cache_clip_features.py
  -> train_dg.py --model_type expert
  -> train_dg.py --model_type text
  -> train_attention_fusion_dg.py
  -> train_meta_router_dg.py --router_objective reliability
  -> summary json
```

各阶段作用：

```text
cache_clip_features.py
  缓存冻结 CLIP image features 和基础 logits。

train_dg.py --model_type expert
  训练 free residual expert。

train_dg.py --model_type text
  训练 text-feature constrained residual expert。

train_attention_fusion_dg.py
  这里主要用于收集五个 branch logits，不把它作为最终 fusion 结果。

train_meta_router_dg.py
  当前主方法，训练 source-domain reliability router。
```

### English

The complete pipeline is orchestrated by `scripts/run_dataset_all.py`:

```text
cache_clip_features.py
  -> train_dg.py --model_type expert
  -> train_dg.py --model_type text
  -> train_attention_fusion_dg.py
  -> train_meta_router_dg.py
  -> summary json
```

Stage roles:

```text
cache_clip_features.py
  Caches frozen CLIP image features and base logits.

train_dg.py --model_type expert
  Trains the free residual expert.

train_dg.py --model_type text
  Trains the text-feature constrained residual expert.

train_attention_fusion_dg.py
  Mainly used to collect the five branch logits.

train_meta_router_dg.py
  The current main method, training a source-domain reliability router.
```

## 3. Recommended Commands / 推荐命令

### PACS

```bash
cd /home/kwh/python_projects/GUIGD_AND_LANCE/CLLIP+CLASS+DOMAIN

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

### VLCS

```bash
cd /home/kwh/python_projects/GUIGD_AND_LANCE/CLLIP+CLASS+DOMAIN

python scripts/run_dataset_all.py \
  --dataset VLCS \
  --target_domain all \
  --cache_root feature_cache_20260507_fixed \
  --output_root runs_vlcs_meta \
  --devices 0,1,2,3 \
  --router_trainer meta \
  --router_objective reliability \
  --router_all4_tag meta_router_all4 \
  --router_no_clip_tag meta_router_no_clip
```

## 4. Previous PACS Baseline / 上一版 PACS 基线

下面是改成 reliability-router V2 之前的参考结果，保留用于对照。新版本会额外输出 `corrected`、`oracle_all` 和 `oracle_no_clip`。

The table below is the pre-V2 reference result, kept for comparison. The new version additionally reports `corrected`, `oracle_all`, and `oracle_no_clip`.

Result file:

```text
runs_pacs_meta_20260507/PACS_all_ViT-B-16_summary.json
```

```text
target          CLIP     source   free    text    meta_all4  meta_no_clip
art_painting    97.266   97.754   97.412  97.510  97.852     97.900
cartoon         99.104   99.232   99.275  99.445  99.317     99.317
photo           99.940   99.940   99.940  99.940  99.940     99.940
sketch          88.165   89.997   90.863  91.041  91.626     91.830
macro           96.119   96.731   96.872  96.984  97.184     97.247
```

### 中文解读

`meta_no_clip` 当前最好，PACS macro 为 `97.247%`。它只使用：

```text
source_prompt + free_expert + text_expert
```

不直接使用 vanilla CLIP 分支。这个结果说明：在当前 PACS 设置下，CLIP 分支本身不是最差的无用分支，但加入 CLIP 后 router 选择会更保守，整体略低于 no-clip 版本。

### English Interpretation

`meta_no_clip` is currently the best variant, with PACS macro accuracy of `97.247%`. It uses:

```text
source_prompt + free_expert + text_expert
```

without the vanilla CLIP branch. This suggests that vanilla CLIP is not useless, but including it makes the router more conservative under the current PACS setup.

## 5. Directory Layout / 目录结构

```text
scripts/
  cache_clip_features.py
  train_dg.py
  train_attention_fusion_dg.py
  train_meta_router_dg.py
  train_output_router_dg.py
  run_dataset_all.py
  eval_dg.py
  eval_attention_fusion_dg.py

src/residual_clip/
  model.py
  attention.py
  branches.py
  datasets.py
  data.py
  prompts.py
  io.py
  utils.py

feature_cache_20260507_fixed/
  Reusable cached CLIP features.

runs_pacs_meta_20260507/
  Latest PACS meta-router experiment.
```

### 中文说明

`train_output_router_dg.py` 目前还保留，因为 `train_meta_router_dg.py` 复用了其中的 helper，例如 branch loading、router loss 和 branch accuracy。之后如果要进一步整理，可以把这些 helper 抽到 `src/residual_clip/router_utils.py`，再删除旧 router 训练脚本。

### English Note

`train_output_router_dg.py` is still kept because `train_meta_router_dg.py` reuses helper functions from it, including branch loading, router loss, and branch accuracy. A future cleanup can move those helpers into `src/residual_clip/router_utils.py` and then remove the old router training script.

## 6. Notes / 注意事项

### 中文

- 不要用 target-domain label 选择 router，否则结果会变成 oracle，不具备通用性。
- 当前 checkpoint selection 使用 source-domain balanced accuracy。
- `runs_pacs_meta_20260507` 是当前确认采用的方法结果，不建议随手删除。
- `feature_cache_20260507_fixed` 可以保留，避免每次重新跑 CLIP encoder。
- 如果换新数据集，优先在 `src/residual_clip/datasets.py` 增加 dataset spec，不要把路径和类别名写死在训练脚本里。

### English

- Do not select the router with target-domain labels; that would become an oracle and would not generalize.
- Checkpoint selection currently uses source-domain balanced accuracy.
- `runs_pacs_meta_20260507` contains the current accepted method results and should be kept.
- `feature_cache_20260507_fixed` can be reused to avoid recomputing CLIP features.
- For a new dataset, add a dataset spec in `src/residual_clip/datasets.py` instead of hardcoding paths and class names in training scripts.
