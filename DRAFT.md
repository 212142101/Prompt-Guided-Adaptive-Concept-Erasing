# Draft Notes: Prompt-Routed Concept Experts

## Working Title

Prompt-Routed Concept Experts for Domain Generalization

中文可暂写为：
提示路由的概念专家用于域泛化

## One-Sentence Story

We use source-only prompts to route an image across source-domain experts, let each expert reason through its own concept prior, and fuse the expert concepts into a shared bottleneck before classification.

## Why This Version Is Different From The Old Prototype

The old prototype story was:

- prompt estimates a shift direction
- concept erasing suppresses domain-aligned concepts
- classification happens after adaptive erasing

The current code story is different:

- prompts are used as a source-domain router
- each source domain has its own concept expert
- concepts are fused before classification
- auxiliary expert supervision uses domain labels during training

So the draft should no longer describe the active method as "adaptive concept erasing". That name is now historical context, not the main implementation.

## Problem Setting

We study domain generalization on PACS under leave-one-domain-out evaluation.

For each run:

- one domain is held out as target
- the other three domains are used as sources
- target-domain prompts are excluded from routing
- target-domain templates are excluded from the source-prompt zero-shot baseline

This keeps the prompt side source-only at evaluation time.

## Method Overview

### 1. Frozen CLIP backbone

We use a frozen OpenAI CLIP image encoder as the shared visual backbone.
Given an image `x`, we extract a normalized feature:

```text
z = CLIP_image(x)
```

### 2. Source-only prompt routing

For each source domain `d`, we build a domain prototype by averaging CLIP text embeddings over domain templates and class names:

```text
p_d = mean_t,c CLIP_text(template_d(c))
```

For an image feature `z`, routing logits are:

```text
r_d = z^T p_d
```

and routing weights are:

```text
w = softmax(r / tau_prompt)
```

The target-domain prompt templates are excluded from this routing pool.

### 3. Domain concept experts

Each source domain has its own expert. An expert contains:

- a lightweight feature adapter
- a domain-specific concept bank
- a projection module into a shared concept space
- an expert classifier

For source domain `d`, the expert first adapts the frozen CLIP feature:

```text
z_d = norm(z + Adapter_d(z))
```

Then it computes raw concept activations with its own concept bank `C_d`:

```text
a_d = z_d C_d^T
```

and maps them into a shared fused concept space:

```text
h_d = Proj_d(a_d)
```

### 4. Concept fusion

Instead of fusing expert logits directly, we fuse the projected concept vectors:

```text
h = sum_d w_d h_d
```

The final classifier reads only the fused concept vector:

```text
y = Classifier(h)
```

This makes concept fusion, rather than logit fusion, the center of the prediction path.

## Training Objective

The current implementation optimizes:

```text
L = L_fused_cls + alpha * L_expert_cls + beta * L_prompt_entropy
    + gamma * L_sparse + delta * L_stability
```

where:

- `L_fused_cls` is the main classification loss on the fused concept bottleneck
- `L_expert_cls` is an auxiliary expert loss that uses batch domain labels to supervise the matched source expert
- `L_prompt_entropy` regularizes routing sharpness
- `L_sparse` and `L_stability` are legacy-compatible terms and are currently weak / near-zero in this expert version

Important note:
the current code uses domain-aware auxiliary supervision, but it is still a jointly trained multi-expert system rather than a fully separate two-stage "pretrain expert A/B/C/D independently" pipeline.

## Baselines We Must Distinguish

The code now exposes three distinct baselines / outputs:

### 1. Vanilla CLIP

Uses a generic class template:

```text
a photo of a {class}.
```

This is the cleanest raw CLIP reference.

### 2. Source-prompt zero-shot CLIP

For a target domain, class embeddings are averaged only over source-domain prompt templates.
Example: when evaluating `sketch`, only `art_painting`, `cartoon`, and `photo` templates are used.

This is stronger than vanilla CLIP and should be reported separately.

### 3. Prompt-routed concept experts

The trained model with:

- source-only routing
- domain experts
- concept fusion
- auxiliary expert supervision

## Main Ablation

The most important ablation already supported in code is:

### A. Domain-specific concepts

Each source expert reads its own concept document.

### B. Shared concepts

All source experts share one concept bank:

```text
--model_variant prompt_domain_experts_shared_concepts
```

If A > B, we gain evidence that domain-specific concept priors add something beyond prompt routing alone.

## Suggested Experimental Table

For each PACS target domain, report:

- Vanilla CLIP
- Source-prompt zero-shot CLIP
- Prompt-routed experts with shared concepts
- Prompt-routed experts with domain-specific concepts
- GuiDG baseline

This will make the contribution much easier to explain.

## Honest Positioning

Right now the strongest truthful story is:

> We start from frozen CLIP, use source-only prompts to route across source-domain concept experts, and classify from a prompt-fused concept bottleneck.

This is a stronger and cleaner story than claiming we are still doing adaptive concept erasing, because the current active implementation no longer relies on erasing as the main mechanism.

## Next Method Step

If we want an even stricter domain-expert story later, the next refinement is:

1. pretrain one expert on each domain separately
2. freeze or partially freeze those experts
3. test target `A` using only source experts `B/C/D`

That would tighten the DG logic further, but it is not required to describe the current code honestly.
