from __future__ import annotations

from typing import Dict, List

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from .prompts import DOMAIN_TEMPLATES, PACS_DOMAINS


GENERIC_CLIP_TEMPLATE = "a photo of a {}."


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
    def __init__(self, input_dim: int, concept_dim: int, fused_concept_dim: int, num_classes: int):
        super().__init__()
        # Each expert adapts shared CLIP features before computing concept activations.
        # 每个 expert 先适配共享 CLIP 特征，再计算 concept activation。
        self.adapter = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim),
        )
        self.concept_projector = nn.Sequential(
            nn.LayerNorm(concept_dim),
            nn.Linear(concept_dim, fused_concept_dim),
            nn.GELU(),
            nn.Linear(fused_concept_dim, fused_concept_dim),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_concept_dim),
            nn.Linear(fused_concept_dim, num_classes),
        )

    def forward(self, image_feat: torch.Tensor, concept_embeddings: torch.Tensor):
        adapted_feat = _l2_normalize(image_feat + self.adapter(image_feat))
        raw_concepts = adapted_feat @ concept_embeddings.T
        projected_concepts = self.concept_projector(raw_concepts)
        expert_logits = self.classifier(projected_concepts)
        return expert_logits, raw_concepts, projected_concepts, adapted_feat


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
        fused_concept_dim: int = 128,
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
        self.fused_concept_dim = fused_concept_dim
        self.routing_domains = list(self.source_domains)
        self.source_domain_ids = [PACS_DOMAINS.index(domain) for domain in self.source_domains]

        self.clip_model, _ = clip.load(clip_type, device=self.device, jit=False)
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.embed_dim = self.clip_model.visual.output_dim
        self.domain_prototypes = nn.Parameter(
            _l2_normalize(self._build_domain_prototypes().to(self.device)),
            requires_grad=False,
        )
        self.source_prompt_class_embeddings = nn.Parameter(
            _l2_normalize(self._build_source_prompt_class_embeddings().to(self.device)),
            requires_grad=False,
        )
        self.vanilla_class_embeddings = nn.Parameter(
            _l2_normalize(self._build_vanilla_class_embeddings().to(self.device)),
            requires_grad=False,
        )

        self.domain_concept_embeddings = nn.ParameterDict()
        self.experts = nn.ModuleDict()
        for domain in self.source_domains:
            concept_names = self.domain_concept_names[domain]
            concept_embeddings = self._build_concept_embeddings(concept_names).to(self.device)
            self.domain_concept_embeddings[domain] = nn.Parameter(concept_embeddings, requires_grad=False)
            self.experts[domain] = DomainExpert(
                input_dim=self.embed_dim,
                concept_dim=len(concept_names),
                fused_concept_dim=self.fused_concept_dim,
                num_classes=len(self.class_names),
            )

        self.fused_classifier = nn.Sequential(
            nn.LayerNorm(self.fused_concept_dim),
            nn.Linear(self.fused_concept_dim, len(self.class_names)),
        )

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

    def _build_source_prompt_class_embeddings(self) -> torch.Tensor:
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

    def _build_vanilla_class_embeddings(self) -> torch.Tensor:
        class_tokens = [name.replace("_", " ") for name in self.class_names]
        prompts = [GENERIC_CLIP_TEMPLATE.format(cls) for cls in class_tokens]
        return _encode_texts(self.clip_model, prompts, self.device)

    def source_prompt_zeroshot_logits(self, images: torch.Tensor) -> torch.Tensor:
        image_feat = self.encode_image(images)
        return image_feat @ self.source_prompt_class_embeddings.T

    def vanilla_zeroshot_logits(self, images: torch.Tensor) -> torch.Tensor:
        image_feat = self.encode_image(images)
        return image_feat @ self.vanilla_class_embeddings.T

    def zero_shot_logits(self, images: torch.Tensor) -> torch.Tensor:
        # Keep backward compatibility with the trainer's existing call site.
        # 兼容 trainer 里已有的 zero-shot 调用。
        return self.source_prompt_zeroshot_logits(images)

    def source_prompt_zeroshot_logits_from_features(self, image_feat: torch.Tensor) -> torch.Tensor:
        return image_feat @ self.source_prompt_class_embeddings.T

    def vanilla_zeroshot_logits_from_features(self, image_feat: torch.Tensor) -> torch.Tensor:
        return image_feat @ self.vanilla_class_embeddings.T

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.clip_model.encode_image(images).float()
        return _l2_normalize(feat)

    def set_expert_trainable(self, domain: str, trainable: bool):
        for param in self.experts[domain].parameters():
            param.requires_grad = trainable

    def set_all_experts_trainable(self, trainable: bool):
        for domain in self.source_domains:
            self.set_expert_trainable(domain, trainable)

    def set_fused_classifier_trainable(self, trainable: bool):
        for param in self.fused_classifier.parameters():
            param.requires_grad = trainable

    def forward_expert_from_features(self, image_feat: torch.Tensor, domain: str):
        return self.experts[domain](image_feat, self.domain_concept_embeddings[domain])

    def forward_expert(self, images: torch.Tensor, domain: str):
        image_feat = self.encode_image(images)
        return self.forward_expert_from_features(image_feat, domain)

    def forward(self, images: torch.Tensor):
        image_feat = self.encode_image(images)

        # Prompt routing only sees source-domain prompt prototypes.
        # prompt 路由只看 source-domain prompt prototypes。
        prompt_logits = image_feat @ self.domain_prototypes.T
        prompt_weights = F.softmax(prompt_logits / self.prompt_temp, dim=-1)

        expert_logits = []
        raw_concepts = []
        projected_concepts = []
        adapted_features = []
        for domain in self.source_domains:
            logits_i, raw_concepts_i, projected_concepts_i, adapted_feat_i = self.forward_expert_from_features(
                image_feat,
                domain,
            )
            expert_logits.append(logits_i)
            raw_concepts.append(raw_concepts_i)
            projected_concepts.append(projected_concepts_i)
            adapted_features.append(adapted_feat_i)

        stacked_expert_logits = torch.stack(expert_logits, dim=1)
        stacked_projected_concepts = torch.stack(projected_concepts, dim=1)
        fused_concepts = (prompt_weights.unsqueeze(-1) * stacked_projected_concepts).sum(dim=1)
        fused_logits = self.fused_classifier(fused_concepts)

        prompt_proto = prompt_weights @ self.domain_prototypes
        fused_feature = torch.stack(adapted_features, dim=1)
        fused_feature = (prompt_weights.unsqueeze(-1) * fused_feature).sum(dim=1)

        return fused_logits, {
            "raw_concepts": fused_concepts,
            "gated_concepts": fused_concepts,
            "erase_mask": torch.zeros_like(fused_concepts),
            "prompt_weights": prompt_weights,
            "prompt_proto": prompt_proto,
            "expert_logits": stacked_expert_logits,
            "expert_raw_concepts": raw_concepts,
            "expert_projected_concepts": stacked_projected_concepts,
            "source_prompt_zero_shot_logits": self.source_prompt_zeroshot_logits_from_features(image_feat),
            "vanilla_zero_shot_logits": self.vanilla_zeroshot_logits_from_features(image_feat),
            "fused_feature": fused_feature,
        }
