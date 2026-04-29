from __future__ import annotations

from typing import Dict, List

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from .prompts import DOMAIN_TEMPLATES, PACS_DOMAINS


def _l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    # Normalize feature vectors to unit length.
    # 将特征归一化到单位长度。
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def _encode_texts(clip_model, texts: List[str], device) -> torch.Tensor:
    # Encode prompts with frozen CLIP text encoder.
    # 使用冻结的 CLIP 文本编码器编码 prompt。
    tokenized = clip.tokenize(texts).to(device)
    with torch.no_grad():
        emb = clip_model.encode_text(tokenized).float()
    return _l2_normalize(emb)


class DomainExpert(nn.Module):
    def __init__(self, input_dim: int, concept_dim: int, num_classes: int):
        super().__init__()
        # A lightweight domain adapter lets each expert reinterpret shared CLIP features.
        # 轻量域适配器让每个 expert 在共享 CLIP 特征上学习自己的偏好。
        self.adapter = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(concept_dim),
            nn.Linear(concept_dim, num_classes),
        )

    def forward(self, image_feat: torch.Tensor, concept_embeddings: torch.Tensor):
        adapted_feat = _l2_normalize(image_feat + self.adapter(image_feat))
        concept_acts = adapted_feat @ concept_embeddings.T
        logits = self.classifier(concept_acts)
        return logits, concept_acts, adapted_feat


class PromptGuidedAdaptiveConceptErasing(nn.Module):
    def __init__(
        self,
        class_names: List[str],
        domain_concept_names: Dict[str, List[str]],
        source_domains: List[str],
        target_domain: str,
        clip_type: str = "ViT-L/14",
        prompt_temp: float = 0.07,
        erase_temp: float = 4.0,
        device: torch.device | str = "cuda:0",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.class_names = class_names
        self.domain_concept_names = domain_concept_names
        self.source_domains = source_domains
        self.target_domain = target_domain
        self.prompt_temp = prompt_temp
        self.erase_temp = erase_temp

        self.clip_model, _ = clip.load(clip_type, device=self.device, jit=False)
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.embed_dim = self.clip_model.visual.output_dim
        # Source-only prompt routing avoids leaking target-domain templates.
        # 只用 source-domain prompt 做路由，避免泄露 target-domain 模板。
        self.routing_domains = list(self.source_domains)

        # Domain prototypes summarize prompt space for each source PACS domain.
        # 域原型只为 source PACS 域构建。
        self.domain_prototypes = nn.Parameter(
            _l2_normalize(self._build_domain_prototypes().to(self.device)),
            requires_grad=False,
        )
        self.class_embeddings = nn.Parameter(
            _l2_normalize(self._build_class_embeddings().to(self.device)),
            requires_grad=False,
        )

        # Each source domain has its own concept document, concept embeddings, and expert head.
        # 每个源域都有独立的 concept 文档、concept embedding 和 expert head。
        self.domain_concept_embeddings = nn.ParameterDict()
        self.experts = nn.ModuleDict()
        for domain in self.source_domains:
            concept_names = self.domain_concept_names[domain]
            concept_embeddings = self._build_concept_embeddings(concept_names).to(self.device)
            self.domain_concept_embeddings[domain] = nn.Parameter(concept_embeddings, requires_grad=False)
            self.experts[domain] = DomainExpert(
                input_dim=self.embed_dim,
                concept_dim=len(concept_names),
                num_classes=len(self.class_names),
            )

    def _domain_index(self, domain: str) -> int:
        return PACS_DOMAINS.index(domain)

    def _build_concept_embeddings(self, concept_names: List[str]) -> torch.Tensor:
        return _encode_texts(self.clip_model, concept_names, self.device)

    def _build_domain_prototypes(self) -> torch.Tensor:
        prototypes = []
        class_tokens = [name.replace("_", " ") for name in self.class_names]
        for domain in self.routing_domains:
            templates = DOMAIN_TEMPLATES[domain]
            prompts = [template.format(cls) for template in templates for cls in class_tokens]
            emb = _encode_texts(self.clip_model, prompts, self.device)
            prototypes.append(emb.mean(dim=0))
        return torch.stack(prototypes, dim=0)

    def _build_class_embeddings(self) -> torch.Tensor:
        class_tokens = [name.replace("_", " ") for name in self.class_names]
        class_embeddings = []
        for cls in class_tokens:
            cls_prompts = [
                template.format(cls)
                for domain in self.source_domains
                for template in DOMAIN_TEMPLATES[domain]
            ]
            emb = _encode_texts(self.clip_model, cls_prompts, self.device)
            class_embeddings.append(emb.mean(dim=0))
        return torch.stack(class_embeddings, dim=0)

    def zero_shot_logits(self, images: torch.Tensor) -> torch.Tensor:
        image_feat = self.encode_image(images)
        return image_feat @ self.class_embeddings.T

    def zero_shot_logits_from_features(self, image_feat: torch.Tensor) -> torch.Tensor:
        return image_feat @ self.class_embeddings.T

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.clip_model.encode_image(images).float()
        return _l2_normalize(feat)

    def forward(self, images: torch.Tensor):
        image_feat = self.encode_image(images)

        # Prompt routing estimates how much the sample resembles each domain prototype.
        # prompt 路由估计样本更像哪个域的原型。
        prompt_logits = image_feat @ self.domain_prototypes.T
        prompt_weights = F.softmax(prompt_logits / self.prompt_temp, dim=-1)
        source_prompt_weights = prompt_weights

        expert_logits = []
        expert_concepts = []
        adapted_features = []
        for domain in self.source_domains:
            logits_i, concepts_i, adapted_feat_i = self.experts[domain](
                image_feat,
                self.domain_concept_embeddings[domain],
            )
            expert_logits.append(logits_i)
            expert_concepts.append(concepts_i)
            adapted_features.append(adapted_feat_i)

        stacked_logits = torch.stack(expert_logits, dim=1)
        fused_logits = (source_prompt_weights.unsqueeze(-1) * stacked_logits).sum(dim=1)

        # Aggregate source-domain concept activations for logging and regularizer compatibility.
        # 聚合源域概念激活，便于日志记录和兼容现有训练接口。
        weighted_concepts = []
        for idx, concepts_i in enumerate(expert_concepts):
            weighted_concepts.append(concepts_i * source_prompt_weights[:, idx].unsqueeze(-1))
        fused_concepts = torch.cat(weighted_concepts, dim=-1)
        erase_mask = torch.zeros_like(fused_concepts)
        shift_scores = erase_mask
        prompt_proto = prompt_weights @ self.domain_prototypes
        fused_feature = torch.stack(adapted_features, dim=1)
        fused_feature = (source_prompt_weights.unsqueeze(-1) * fused_feature).sum(dim=1)

        return fused_logits, {
            "raw_concepts": fused_concepts,
            "gated_concepts": fused_concepts,
            "erase_mask": erase_mask,
            "prompt_weights": prompt_weights,
            "source_prompt_weights": source_prompt_weights,
            "shift_scores": shift_scores,
            "prompt_proto": prompt_proto,
            "expert_logits": stacked_logits,
            "zero_shot_logits": self.zero_shot_logits_from_features(image_feat),
            "fused_feature": fused_feature,
        }
