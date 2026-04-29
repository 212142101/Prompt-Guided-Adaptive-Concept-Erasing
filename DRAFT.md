# Prompt-Guided Adaptive Concept Erasing
# 提示引导的自适应概念擦除

## Abstract
## 摘要

Domain generalization aims to learn models that remain robust under unseen target domains. Existing prompt-guided visual-language methods can improve domain awareness, while concept-erasing methods can improve interpretability and suppress spurious domain-specific cues. However, most existing approaches either rely on static concept banks or apply uniform erasing across all concepts, which ignores that different target domains exhibit different shift patterns and that not every concept should be erased equally.

We propose **Prompt-Guided Adaptive Concept Erasing (PGA-CE)**, a new framework that combines dedicated prompt guidance with target-aware concept erasing. The key idea is to use domain prompts to estimate the shift tendency of each sample, route it toward a prompt prototype, and then score the concept bank against the estimated shift direction. Concepts that are more aligned with domain shift are erased more strongly, while stable concepts are preserved with an explicit stability regularizer. This produces a sample-adaptive and target-aware concept bottleneck model that maintains interpretability while improving out-of-domain generalization.

We instantiate the method on PACS in a leave-one-domain-out setting. The resulting framework is built as a clean prototype around frozen CLIP encoders, a generated visual concept bank, prompt routing, adaptive concept erasing, and standard classification loss. The design is intentionally modular so that future extensions can replace the prompt bank, concept bank, or erasing policy without changing the overall training pipeline.

## Introduction
## 引言

Out-of-domain robustness is a central problem in computer vision. Models trained on source domains often rely on brittle correlations that do not transfer to unseen domains. Domain generalization methods attempt to address this issue by learning representations that are less sensitive to domain-specific biases. At the same time, concept bottleneck models provide a more interpretable intermediate representation, since predictions are made through human-readable concepts rather than opaque latent features.

Two recent lines of work are especially relevant to this problem. The first uses prompt guidance in vision-language models to better capture domain-specific semantics and improve transfer. The second uses concept erasing or orthogonality constraints to suppress spurious or domain-specific concepts. Although both ideas are useful, they are usually treated separately. Prompt guidance is often used to improve classification directly, while concept erasing is often applied uniformly to all concepts. This leaves an important gap: different target domains may require different concept suppression strategies, and a static erasing policy may be too coarse.

This project is motivated by that gap. We ask a simple question: can prompts be used not only for classification, but also for identifying which concepts should be erased? If a prompt can summarize the visual shift of a sample or a domain, then it should also be able to indicate which concepts are likely to be unstable under that shift. Based on this intuition, we propose Prompt-Guided Adaptive Concept Erasing, where prompt routing estimates the shift direction and concept erasing is conditioned on the estimated shift.

Our method has three appealing properties. First, it is **target-aware**, because the erase mask is derived from the current target-domain prompt mixture. Second, it is **sample-adaptive**, because different images can be routed to different prompt prototypes and thus receive different erasing strengths. Third, it preserves **interpretability**, because the model still reasons through a concept bank instead of an unconstrained latent representation.

In the current prototype, we focus on PACS with leave-one-domain-out evaluation. We build a visual concept bank, encode prompts and images using frozen CLIP, compute concept activations, estimate prompt-based shift vectors, and learn an adaptive erase mask. The project is designed as a research scaffold: the main pipeline is already in place, and future work can refine the prompt bank, concept bank, or erasing objective without reworking the whole system.

## 中文版引言

域泛化的目标，是让模型在未见过的目标域上依然保持鲁棒性。现实中，源域训练得到的模型往往会过度依赖一些脆弱的相关性，这些相关性在新域中并不成立。域泛化方法试图缓解这一问题，让模型学到对域偏移更不敏感的表示。与此同时，concept bottleneck model 提供了更强的可解释性，因为模型的预测是通过人类可读的概念完成的，而不是完全黑盒的潜在特征。

与这个问题相关的两条研究线尤其值得关注。第一类方法使用 prompt guidance 来帮助视觉语言模型更好地捕获域相关语义，从而提升迁移能力。第二类方法使用 concept erasing 或 orthogonality 约束来抑制伪相关概念或域特有概念。虽然这两类方法都很有用，但通常是分开处理的：prompt guidance 更多用于提升分类效果，而 concept erasing 则往往对所有概念统一施加约束。这就留下了一个关键空白：不同目标域可能需要不同的概念抑制策略，而静态、一刀切的擦除方式往往过于粗糙。

这个项目正是围绕这个空白展开。我们提出一个简单的问题：prompt 能不能不仅用于分类，还能用于判断哪些概念应该被擦除？如果 prompt 能够概括一个样本或一个域的视觉偏移，那么它就应该能提示哪些概念在这种偏移下更不稳定。基于这一想法，我们提出 Prompt-Guided Adaptive Concept Erasing：通过 prompt 路由估计偏移方向，再根据估计到的偏移对概念进行自适应擦除。

这个方法有三个优势。第一，它是 **target-aware** 的，因为擦除掩码来自当前目标域的 prompt mixture。第二，它是 **sample-adaptive** 的，因为不同图像可以被路由到不同的 prompt 原型，从而获得不同的擦除强度。第三，它保留了 **interpretability**，因为模型仍然通过概念库进行推理，而不是完全依赖不可解释的隐空间表示。

在当前原型中，我们先在 PACS 的留一域设置上验证这个方法。具体做法是：构造视觉概念库，用冻结的 CLIP 编码图像和 prompt，计算 concept activation，估计基于 prompt 的 shift vector，并学习一个自适应的 erase mask。整个项目被设计成一个研究脚手架：主流程已经搭好，后续可以在不改整体框架的前提下继续替换 prompt bank、concept bank 或 erasing 目标。

