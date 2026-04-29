# Two-Stage Prompt-Routed Domain Experts
# 两阶段提示路由域专家

This project now implements a stricter domain-expert library pipeline for PACS domain generalization on top of frozen OpenAI CLIP.
这个项目现在实现的是一个更严格的域专家库流程：在冻结的 OpenAI CLIP 之上做 PACS 域泛化。

The active code path is:
当前代码主线是：

> pretrain one expert per PACS domain once -> build a reusable expert library -> freeze experts -> route and fuse only source experts for each target task
> 先把每个 PACS 域的 expert 预训练一次 -> 构建可复用 expert library -> 冻结 experts -> 针对每个 target task 只路由并融合 source experts

## 1. Core Idea

For a leave-one-domain-out PACS task:

1. pretrain one concept expert for each PACS domain once;
2. save them into a reusable expert library;
3. pick one target domain;
4. treat the other three domains as source domains;
5. load only the three source experts;
6. freeze those source experts;
7. build source-only prompt routing weights;
8. fuse only the source experts for the held-out target domain.

Example:

- target = `sketch`
- pretrained experts = `art_painting`, `cartoon`, `photo`
- test-time routing uses only those three source experts

Target-domain experts are not used inside that target run.
目标域 expert 不会在该 target run 里参与融合。

## 2. Two-Stage Training

The training logic is implemented in [src/trainer.py](/home/kwh/python_projects/GUIGD_AND_LANCE/Prompt-Guided%20Adaptive%20Concept%20Erasing/src/trainer.py:1).

### Stage 1: Build the expert library once

For each PACS domain `d`:

- build a domain-specific train loader
- train only `expert_d`
- evaluate only on domain `d`
- save `expert_d_best.pt`

This stage is done once and then reused by all later target-domain runs.
这一阶段只做一次，后续所有 target-domain run 直接复用。

### Stage 2: Freeze experts and train the fusion head

For a target-domain run:

- load the best checkpoint for each source expert
- freeze all experts
- keep the frozen CLIP backbone unchanged
- train only the fusion classifier on source-domain data

This stage learns how to combine source experts for a held-out target domain without changing the experts themselves.
这一阶段只学习“如何组合源域专家”，而不是继续改写专家本身。

## 3. Model Structure

The active model is defined in [src/model.py](/home/kwh/python_projects/GUIGD_AND_LANCE/Prompt-Guided%20Adaptive%20Concept%20Erasing/src/model.py:1).

Main components:

- frozen CLIP image encoder
- source-only prompt prototypes
- one reusable domain expert per PACS domain
- one domain-specific concept bank per PACS domain
- one shared fused concept space
- one fusion classifier

Per expert:

1. adapt the frozen CLIP feature
2. compute raw concept activations with its own concept bank
3. project the concept vector into the shared fused concept space

At target-time:

1. compute source-only prompt routing weights
2. run all source experts
3. fuse the projected concept vectors
4. classify from the fused concept bottleneck

## 4. Baselines

Each run reports:

1. `vanilla CLIP`
   uses the generic template `a photo of a {class}.`
2. `source-prompt zero-shot`
   averages only source-domain prompt templates for each class
3. `trained two-stage domain experts`
   the actual model after stage 1 + stage 2

This separation matters because the source-prompt zero-shot baseline is stronger than vanilla CLIP.
这个区分很重要，因为 source-prompt zero-shot baseline 会明显强于 vanilla CLIP。

## 5. PACS Protocol

We use leave-one-domain-out evaluation on:

- `art_painting`
- `cartoon`
- `photo`
- `sketch`

Default paths:

- images: `/home/data/dg_dataset/pacs/images/kfold`
- splits: `/home/data/dg_dataset/pacs/splits`

## 6. Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run one target domain with the new two-stage pipeline:

```bash
python -m src.run \
  --dataset PACS \
  --target_domain sketch \
  --clip_type ViT-B/16 \
  --expert_pretrain_epochs 5 \
  --epochs 10 \
  --batch_size 32
```

Run all four targets:

```bash
python -m src.run \
  --dataset PACS \
  --target_domain all \
  --clip_type ViT-B/16 \
  --expert_pretrain_epochs 5 \
  --epochs 10 \
  --batch_size 32
```

## 7. Config Notes

Important config fields in [src/run.py](/home/kwh/python_projects/GUIGD_AND_LANCE/Prompt-Guided%20Adaptive%20Concept%20Erasing/src/run.py:1):

- `expert_pretrain_epochs`
  stage-1 epochs for building the global expert library
- `epochs`
  stage-2 epochs for the fusion head
- `clip_type`
  e.g. `ViT-B/16` or `ViT-L/14`
- `model_variant`
  `prompt_domain_experts` or `prompt_domain_experts_shared_concepts`

## 8. Outputs

Each run creates one folder under `logs/PACS/` with:

- `train.log`
- `config.json`
- `summary.json`
- `best.pt`
- `latest.pt`
- `expert_<domain>_best.pt` in the reusable expert-library folder
- `concept_docs/` or `shared_concept_bank.txt`

`summary.json` stores:

- best target performance after stage 2
- stage-1 best source expert accuracies
- vanilla zero-shot metrics
- source-prompt zero-shot metrics

## 9. Current Positioning

This project is no longer best described as adaptive concept erasing.
现在这个项目已经不该再主要描述成 adaptive concept erasing。

The more accurate story is:

> source-only prompt routing over a reusable library of separately pretrained domain concept experts
> 在可复用的、分别预训练的域概念专家库之上做 source-only prompt routing

## 10. Notes

- CLIP is used as an external dependency from `requirements.txt`; the CLIP source is not vendored into this folder.
- This is still a prototype. The two-stage expert story is now reflected in code, but more ablations and cleaner large-scale runs are still needed.
