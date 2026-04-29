# Prompt-Routed Concept Experts
# 提示路由的概念专家

This folder now contains a research prototype for PACS domain generalization built on top of frozen OpenAI CLIP.
这个文件夹现在对应一个基于冻结 OpenAI CLIP 的 PACS 域泛化研究原型。

The current implementation is no longer the original "adaptive concept erasing" prototype. The active code path is closer to:
当前实现已经不再是最早那版 “adaptive concept erasing” 原型，而更接近：

> source-only prompt routing + per-domain concept experts + prompt-fused concept bottleneck
> source-only prompt 路由 + 每域概念专家 + prompt 融合概念瓶颈

## 1. Core Idea

For each leave-one-domain-out PACS run:

1. choose one target domain;
2. use the other three domains as sources;
3. build one expert for each source domain;
4. let every expert read its own concept document;
5. use source-domain prompts to compute routing weights;
6. fuse expert concepts, not expert logits;
7. classify from the fused concept representation.

The key design choice is that the target-domain prompts are excluded from routing and from the source-prompt zero-shot baseline.
关键设计是：目标域 prompt 不参与路由，也不参与 source-prompt zero-shot baseline。

## 2. Current Model

The active model is defined in [src/model.py](/home/kwh/python_projects/GUIGD_AND_LANCE/Prompt-Guided%20Adaptive%20Concept%20Erasing/src/model.py:1).

Pipeline:

1. encode the image with frozen CLIP `ViT-L/14`;
2. compare image features against source-domain prompt prototypes;
3. turn similarities into `prompt_weights`;
4. run all source experts on the shared CLIP feature;
5. compute domain-specific raw concept activations inside each expert;
6. project each expert's concept vector into a shared fused concept space;
7. take the prompt-weighted sum of projected concepts;
8. classify from the fused concept vector.

Important tensors:

- `prompt_weights`: soft routing over source domains
- `expert_logits`: per-expert class predictions
- `expert_raw_concepts`: per-expert concept activations before projection
- `expert_projected_concepts`: per-expert concept vectors in the shared fused space
- `gated_concepts`: currently the fused concept vector used for classification

## 3. Training Logic

The training loop is in [src/trainer.py](/home/kwh/python_projects/GUIGD_AND_LANCE/Prompt-Guided%20Adaptive%20Concept%20Erasing/src/trainer.py:1).

The current objective is:

```text
L = L_fused_cls + alpha * L_expert_cls + beta * L_prompt_entropy
    + gamma * L_sparse + delta * L_stability
```

In practice:

- `L_fused_cls`: classification loss on the fused concept bottleneck
- `L_expert_cls`: auxiliary expert supervision using the batch `domain_id`
- `L_prompt_entropy`: routing regularizer
- `L_sparse` and `L_stability`: legacy-compatible terms, currently near zero in this model
- `L_erase`: legacy-compatible only, not active in the current expert model

The important change versus the previous version is that concept fusion is now the main prediction path, and training explicitly uses `domain_id` to supervise matched source experts.
相对上一版最重要的变化是：现在主预测路径是概念融合，而且训练显式用 `domain_id` 给匹配的源域 expert 加辅助监督。

## 4. Baselines Reported

Each run now reports three different views:

1. `vanilla CLIP`
   uses a generic prompt: `a photo of a {class}.`
2. `source-prompt zero-shot`
   averages only the source-domain prompt templates for each class
3. `trained prompt-routed concept experts`
   the full model trained on source domains

This matters because the source-prompt baseline is stronger than vanilla CLIP and should not be mislabeled as "raw CLIP".
这一点很重要：source-prompt baseline 比 vanilla CLIP 强，不能再把它误叫成 “原生 CLIP”。

## 5. Ablation Switch

`run.py` supports two model settings:

- `prompt_domain_experts`
  each source domain gets its own concept document
- `prompt_domain_experts_shared_concepts`
  all source experts share one concept bank

This is the main ablation for testing whether domain-specific concept priors really help.
这是当前最关键的消融，用来验证 domain-specific concept priors 是否真的有贡献。

## 6. PACS Protocol

We use leave-one-domain-out evaluation on PACS:

- `art_painting`
- `cartoon`
- `photo`
- `sketch`

Example:

- target = `sketch`
- source = `art_painting`, `cartoon`, `photo`

Data defaults:

- images: `/home/data/dg_dataset/pacs/images/kfold`
- splits: `/home/data/dg_dataset/pacs/splits`

## 7. Files

```text
Prompt-Guided Adaptive Concept Erasing/
  README.md
  DRAFT.md
  requirements.txt
  concept_docs/
  scripts/
  src/
    concept_bank.py
    data.py
    losses.py
    model.py
    prompts.py
    run.py
    trainer.py
    utils.py
```

## 8. Run

Install:

```bash
pip install -r requirements.txt
```

Single PACS target:

```bash
python -m src.run --dataset PACS --target_domain sketch --epochs 10 --batch_size 32
```

Shared-concept ablation:

```bash
python -m src.run --dataset PACS --target_domain sketch --epochs 10 --batch_size 32 \
  --model_variant prompt_domain_experts_shared_concepts
```

Run all four targets:

```bash
python -m src.run --dataset PACS --target_domain all --epochs 10 --batch_size 32
```

## 9. Outputs

Each run creates one folder under `logs/PACS/` with:

- `train.log`
- `config.json`
- `summary.json`
- `best.pt`
- `latest.pt`
- `concept_docs/` or `shared_concept_bank.txt`

`summary.json` stores:

- best source/target accuracy
- vanilla zero-shot metrics
- source-prompt zero-shot metrics

## 10. Notes

- CLIP is used as an external dependency from `requirements.txt`; the CLIP source code is not vendored into this folder.
- This is still a prototype. The code path is now aligned with prompt-routed concept experts, but the paper story and ablations still need more cleanup.
- If you want a stricter "pretrain one expert per domain, then exclude the target expert at test time" setup, that is a possible next step, but it is not the exact training logic of the current code.
