# Prompt-Routed Domain Experts with Concept Priors
# 提示路由的域专家与概念先验

This is a research prototype that combines the prompt-guidance intuition from `GUIDG/` with domain-specific concept priors inspired by concept bottleneck methods.
这是一个研究原型，把 `GUIDG/` 的 prompt guidance 思路和 concept bottleneck 风格的域特定概念先验结合起来。

The current implementation uses OpenAI CLIP as an external dependency from `requirements.txt`; the CLIP source code is not vendored into this folder.
当前实现通过 `requirements.txt` 安装 OpenAI CLIP 作为外部依赖；本文件夹里没有内置 CLIP 源码。

## 1. Core Idea
## 1. 核心想法

We use source-domain prompts as a router.
我们把 source-domain prompts 用作路由器。

For each leave-one-domain-out setting, the target-domain prompt templates are excluded. The model builds one expert per source domain, lets each expert read its own domain-specific concept document, and uses source-only prompt routing weights to fuse the expert logits.
在每个留一域设置中，目标域的 prompt 模板会被排除。模型为每个源域构建一个 expert，每个 expert 读取自己的域特定 concept 文档，再用 source-only prompt routing 权重融合各 expert 的 logits。

In short:
一句话概括：

> prompts route the sample, domain experts classify it, concept documents provide expert-specific priors.
> prompt 负责路由样本，域专家负责分类，concept 文档提供 expert-specific 先验。

## 2. What Is New
## 2. 创新点

The current novelty is **source-only prompt-routed domain experts**:
当前创新点是 **source-only prompt-routed domain experts**：

1. build source-domain prompt prototypes with frozen CLIP text encoder;
2. compute a soft routing distribution for each image using only source-domain prompts;
3. build one trainable expert for each source domain;
4. give every expert its own domain-specific concept document;
5. compute expert logits through concept activations;
6. fuse expert logits with the prompt routing weights.

This is different from vanilla CLIP and from a pure GuiDG-style prompt method: prompts are used as an expert router, while concept documents define expert-specific text priors.
这不同于 vanilla CLIP，也不同于纯 GuiDG-style prompt 方法：prompt 被用作 expert router，而 concept 文档用于定义每个 expert 的文本先验。

## 3. Method Overview
## 3. 方法概览

The current PACS prototype follows this pipeline:
当前 PACS 原型的流程是：

1. load PACS source domains and one target domain;
2. save one concept document per PACS domain;
3. initialize one expert per source domain only;
4. encode the image with frozen CLIP;
5. route the image with source-only prompt prototypes;
6. compute concept activations inside each source-domain expert;
7. classify with each expert;
8. fuse expert logits with prompt routing weights.

The model uses:
模型中使用的主要量是：

- `prompt_weights`: soft routing over source-domain prompt prototypes
- `expert_logits`: logits from source-domain experts
- `raw_concepts`: weighted source-domain concept activations for logging
- `zero_shot_logits`: source-only prompt ensemble CLIP baseline

## 4. Loss Function
## 4. 损失函数

The current training objective is:
当前训练目标写成：

```text
L = L_cls + alpha * L_erase + beta * L_prompt_entropy + gamma * L_sparse + delta * L_stability
```

For the current prompt-domain-experts model, `L_erase`, `L_sparse`, and `L_stability` are effectively zero because the new model no longer performs adaptive erasing. The active terms are mainly classification loss and the prompt entropy regularizer.
对于当前 prompt-domain-experts 模型，`L_erase`、`L_sparse` 和 `L_stability` 实际上为零，因为新模型不再执行 adaptive erasing。主要起作用的是分类损失和 prompt entropy 正则。

- `L_cls`: classification loss
- `L_prompt_entropy`: prompt routing regularizer
- `L_erase`, `L_sparse`, `L_stability`: legacy-compatible terms, currently zero in the expert model

Default values in the prototype:
原型中的默认值：

- `alpha = 1.0`
- `beta = 0.01`
- `gamma = 0.001`
- `delta = 0.01`

## 5. PACS Setup
## 5. PACS 设置

We use PACS with leave-one-domain-out evaluation.
我们使用 PACS 的留一域测试设置。

For a chosen target domain, the other three domains are source domains.
当选择一个目标域时，其余三个域作为源域。

Default data paths:
默认数据路径：

- images: `/home/data/dg_dataset/pacs/images/kfold`
- splits: `/home/data/dg_dataset/pacs/splits`

## 6. Directory Layout
## 6. 目录结构

```text
Prompt-Guided Adaptive Concept Erasing/
  README.md
  requirements.txt
  scripts/
    pacs_full.sh
  src/
    run.py
    model.py
    data.py
    concept_bank.py
    prompts.py
    losses.py
    trainer.py
    utils.py
  concept_docs/
  logs/
```

## 7. Run
## 7. 运行方式

Install dependencies first:
先安装依赖：

```bash
pip install -r requirements.txt
```

Run all four PACS target domains:
跑完 PACS 的四个测试域：

```bash
cd "/home/kwh/python_projects/GUIGD_AND_LANCE/Prompt-Guided Adaptive Concept Erasing"
bash scripts/pacs_full.sh
```

Run a single target domain:
只跑一个目标域：

```bash
python -m src.run --dataset PACS --target_domain sketch
```

## 8. Outputs
## 8. 输出文件

Each run creates one folder under `logs/PACS/`.
每次运行都会在 `logs/PACS/` 下创建一个目录。

Typical outputs:
典型输出包括：

- `train.log`: epoch-wise training and evaluation logs
- `config.json`: resolved configuration for reproducibility
- `concept_docs/`: generated domain-specific concept documents
- `best.pt`: best checkpoint by target accuracy
- `latest.pt`: latest checkpoint
- `summary.json`: final summary with best and zero-shot results

## 9. Suggested Ablations
## 9. 建议的消融实验

To make the method paper-ready, compare at least these variants:
为了让方法更像论文，建议至少比较以下版本：

1. `LANCE` style concept erasing only
2. `GUIDG` style prompt routing only
3. prompt routing + static erasing
4. prompt routing + adaptive erasing
5. full model with stability regularization

## 10. Notes
## 10. 说明

This is a prototype, not a final paper implementation.
这是原型代码，不是最终论文实现。

The main idea is already encoded in the codebase, but the exact paper-level design still needs ablations, tuning, and possibly a stronger concept bank construction strategy.
核心思路已经写进代码，但真正达到论文级别，仍然需要消融实验、参数调优，以及更强的 concept bank 构造策略。
