# Draft Notes: Two-Stage Domain Concept Experts

## Working Title

Two-Stage Prompt-Routed Domain Concept Experts for Domain Generalization

中文可暂写为：
两阶段提示路由域概念专家用于域泛化

## One-Sentence Story

We pretrain one concept expert for each PACS domain once, store them in a reusable expert library, freeze those experts, and use source-only prompt routing to fuse only source experts when evaluating a held-out target domain.

## Why This Version Is Cleaner

The previous implementation still trained all source experts jointly inside each target run.
That made the experts look more like routed branches than true domain experts.

The new version is stricter:

1. pretrain one expert per PACS domain once
2. store them as a reusable expert library
3. freeze the source experts used by a target task
4. train only the fusion head for the leave-one-domain-out task
5. test target `A` using only source experts `B/C/D`

This is a much cleaner story for domain generalization.

## Problem Setting

We study PACS domain generalization with leave-one-domain-out evaluation.

For each run:

- one domain is held out as target
- the remaining three domains are sources
- target-domain prompt templates are excluded from routing
- source-only prompt zero-shot is reported as a stronger CLIP baseline

## Method Overview

### 1. Frozen CLIP backbone

Let:

```text
z = CLIP_image(x)
```

where the CLIP image encoder is frozen.

### 2. Stage-1 expert-library pretraining

For each PACS domain `d`, we pretrain one expert using only that domain's training split.

Each expert contains:

- a lightweight feature adapter
- a domain-specific concept bank
- a concept projector into a shared concept space
- an expert classifier

For expert `d`:

```text
z_d = norm(z + Adapter_d(z))
a_d = z_d C_d^T
h_d = Proj_d(a_d)
y_d = Cls_d(h_d)
```

During stage 1, only expert `d` is updated on domain `d`, and the resulting checkpoint is reused across all later target runs.

### 3. Stage-2 source-only fusion

For a target run, the needed source experts are loaded from the global expert library and frozen.

For a target run, we build routing weights using only source-domain prompt prototypes:

```text
w = softmax(r / tau_prompt)
```

Then we fuse only the source experts:

```text
h = sum_d w_d h_d
y = Cls_fuse(h)
```

Crucially, target-domain experts are not involved in that run.

## Training Objective

### Stage 1

For each source domain expert:

```text
L_stage1 = CE(y_d, y)
```

### Stage 2

With all source experts frozen:

```text
L_stage2 = CE(y, y_true)
```

This keeps the fusion stage focused on combining pretrained domain experts rather than rewriting them.

## Baselines To Report

For each target domain, report:

1. `vanilla CLIP`
2. `source-prompt zero-shot CLIP`
3. `two-stage domain experts`

Optionally:

4. `shared-concept experts`
5. `GuiDG`

## Main Ablation

The most natural ablation remains:

- domain-specific concept banks
- shared concept bank across experts

If domain-specific > shared, then concept priors are contributing beyond routing alone.

## Why This Story Helps

This version answers a likely reviewer concern:

> Are these really domain experts, or just jointly trained branches?

Now the answer is cleaner:

- each expert in the reusable library is pretrained on its own domain
- target runs only use source experts
- fusion happens after experts are fixed

That makes the "domain expert" claim much easier to defend.

## Next Experimental Step

The most important next check is whether the stricter two-stage training improves:

- `sketch`, where the previous setup already showed meaningful gains
- `cartoon` and `photo`, where the previous setup often fell below the strong source-prompt baseline

If the new two-stage version preserves or improves sketch while reducing degradation on easier domains, it becomes a much stronger method story.
