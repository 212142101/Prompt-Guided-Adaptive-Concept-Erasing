from __future__ import annotations

from pathlib import Path


def _normalize(text: str) -> str:
    # Normalize spacing and case before deduplication.
    # 去重前先统一空格和大小写。
    return " ".join(text.strip().lower().split())


VISUAL_FAMILIES = {
    "shape": [
        "rounded silhouette",
        "elongated outline",
        "compact form",
        "wide contour",
        "narrow contour",
        "tapered outline",
        "arched profile",
        "angular structure",
        "symmetrical form",
        "irregular silhouette",
    ],
    "texture": [
        "smooth surface",
        "rough grain",
        "soft texture",
        "coarse texture",
        "fine texture",
        "matte finish",
        "glossy finish",
        "fibrous texture",
        "speckled surface",
        "layered texture",
    ],
    "color": [
        "muted tones",
        "high contrast colors",
        "warm color palette",
        "cool color palette",
        "bright tones",
        "dark tones",
        "low saturation",
        "balanced color blocks",
        "pastel palette",
        "monochrome shading",
    ],
    "structure": [
        "centered composition",
        "cropped composition",
        "open background",
        "tight framing",
        "dominant foreground",
        "layered depth",
        "balanced layout",
        "asymmetric arrangement",
        "clean scene structure",
        "busy scene structure",
    ],
    "contour": [
        "sharp edges",
        "soft edges",
        "defined boundary lines",
        "blurred boundary lines",
        "clear outline",
        "broken outline",
        "continuous contour",
        "thin contour lines",
        "thick contour lines",
        "sketched boundary",
    ],
    "material": [
        "wood-like surface",
        "metallic sheen",
        "fabric-like surface",
        "paper-like texture",
        "stone-like surface",
        "glass-like reflection",
        "plastic-like finish",
        "painted surface",
        "natural material feel",
        "synthetic material feel",
    ],
    "viewpoint": [
        "front-facing view",
        "side profile",
        "top-down view",
        "close-up crop",
        "distant view",
        "tilted perspective",
        "frontal framing",
        "angled perspective",
        "partial occlusion",
        "full-body framing",
    ],
    "pose": [
        "upright posture",
        "leaning posture",
        "static pose",
        "dynamic pose",
        "curved posture",
        "elongated posture",
        "compact posture",
        "spread-out posture",
        "forward-facing pose",
        "motion-aligned pose",
    ],
    "pattern": [
        "striped pattern",
        "speckled pattern",
        "patchy pattern",
        "layered pattern",
        "repeated pattern",
        "irregular pattern",
        "dense pattern",
        "sparse pattern",
        "flowing pattern",
        "fragmented pattern",
    ],
}

PREFIXES = [
    "a close-up view with",
    "a detailed depiction with",
    "a stylized depiction with",
    "an image characterized by",
    "a scene showing",
]


DOMAIN_VISUAL_FAMILIES = {
    "art_painting": {
        "surface": [
            "layered pigment texture",
            "brushed color buildup",
            "soft blended pigment",
            "textured color patches",
            "uneven pigment coverage",
            "canvas-like grain",
            "visible stroke overlap",
            "thick color accumulation",
        ],
        "edges": [
            "softened boundaries",
            "stroke-shaped edges",
            "blended contour transitions",
            "diffused shape borders",
            "brush-driven outlines",
            "melted edge separation",
        ],
        "color": [
            "rich pigment variation",
            "layered warm tones",
            "muted earthy tones",
            "blended color transitions",
            "expressive color contrast",
            "patch-based color grouping",
        ],
        "structure": [
            "painterly background treatment",
            "loosely defined detail regions",
            "composed foreground emphasis",
            "selective detail emphasis",
            "texture-led scene organization",
            "stylized spatial simplification",
        ],
    },
    "cartoon": {
        "outline": [
            "bold boundary lines",
            "clean closed contours",
            "thick outer edges",
            "simplified edge tracing",
            "consistent line thickness",
            "high-clarity silhouettes",
        ],
        "color": [
            "flat fill regions",
            "bright solid colors",
            "uniform color blocks",
            "minimal gradient shading",
            "high-saturation fills",
            "strong local color separation",
        ],
        "shape": [
            "simplified geometric forms",
            "exaggerated proportions",
            "rounded simplified shapes",
            "compact symbolic forms",
            "playful contour distortion",
            "reduced structural detail",
        ],
        "structure": [
            "clean foreground separation",
            "minimal background clutter",
            "iconic object presentation",
            "clear region segmentation",
            "shape-first composition",
            "highly legible arrangement",
        ],
    },
    "photo": {
        "lighting": [
            "natural illumination transitions",
            "localized shadow variation",
            "specular highlight response",
            "realistic light falloff",
            "depth-consistent shading",
            "view-dependent reflections",
        ],
        "texture": [
            "fine-grained surface detail",
            "material-consistent texture",
            "micro-texture variation",
            "natural surface irregularity",
            "high-frequency local detail",
            "real-world material response",
        ],
        "geometry": [
            "camera-centered perspective",
            "depth-aware scale change",
            "occlusion-based layering",
            "foreshortened object parts",
            "viewpoint-consistent geometry",
            "distance-aware detail decay",
        ],
        "composition": [
            "background depth separation",
            "focus-centered framing",
            "environment-driven context",
            "naturally cropped scene layout",
            "foreground-background continuity",
            "scene-realistic spatial arrangement",
        ],
    },
    "sketch": {
        "line": [
            "thin stroke structure",
            "hand-drawn contour lines",
            "broken line continuity",
            "stroke-direction variation",
            "sparse line layering",
            "pressure-sensitive line weight",
        ],
        "shading": [
            "minimal tonal fill",
            "hatching-based shading",
            "crosshatched dark regions",
            "sparse shadow indication",
            "line-built tonal variation",
            "unfinished fill regions",
        ],
        "shape": [
            "contour-first object definition",
            "structure from boundary lines",
            "open contour segments",
            "simplified interior detail",
            "partial edge completion",
            "outline-dominant forms",
        ],
        "surface": [
            "paper-like mark texture",
            "graphite-like residue",
            "stroke-accumulated darkening",
            "eraser-like light gaps",
            "dry mark roughness",
            "grain-sensitive line appearance",
        ],
    },
}

DOMAIN_PREFIXES = {
    "art_painting": [
        "a detailed depiction with",
        "an image characterized by",
        "a composed scene with",
        "a close-up view with",
    ],
    "cartoon": [
        "a stylized depiction with",
        "an image characterized by",
        "a clear scene with",
        "a simplified view with",
    ],
    "photo": [
        "a detailed view with",
        "an image characterized by",
        "a natural scene with",
        "a close-up view with",
    ],
    "sketch": [
        "a sparse depiction with",
        "an image characterized by",
        "a line-based view with",
        "a close-up view with",
    ],
}


def build_concept_bank(max_concepts: int = 450) -> list[str]:
    # Build a PACS-style visual concept bank with no class names.
    # 构造不包含类名的 PACS 风格视觉概念库。
    concepts: list[str] = []
    for family, anchors in VISUAL_FAMILIES.items():
        for prefix in PREFIXES:
            for anchor in anchors:
                concepts.append(_normalize(f"{prefix} {anchor}"))

    deduped: list[str] = []
    seen = set()
    for concept in concepts:
        if concept in seen:
            continue
        seen.add(concept)
        deduped.append(concept)
        if len(deduped) >= max_concepts:
            break
    return deduped


def save_concept_bank(path: str | Path, max_concepts: int = 450) -> list[str]:
    # Save the generated concept bank for reproducibility.
    # 保存生成好的 concept bank，便于复现实验。
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    concepts = build_concept_bank(max_concepts=max_concepts)
    path.write_text("\n".join(concepts) + "\n", encoding="utf-8")
    return concepts


def build_domain_concept_bank(domain: str, max_concepts: int = 180) -> list[str]:
    # Build a domain-specific concept bank without naming the domain explicitly.
    # 构建域特定的 concept bank，但不直接写域名。
    if domain not in DOMAIN_VISUAL_FAMILIES:
        raise KeyError(f"Unsupported domain: {domain}")

    concepts: list[str] = []
    for anchors in DOMAIN_VISUAL_FAMILIES[domain].values():
        for prefix in DOMAIN_PREFIXES[domain]:
            for anchor in anchors:
                concepts.append(_normalize(f"{prefix} {anchor}"))

    deduped: list[str] = []
    seen = set()
    for concept in concepts:
        if concept in seen:
            continue
        seen.add(concept)
        deduped.append(concept)
        if len(deduped) >= max_concepts:
            break
    return deduped


def save_domain_concept_bank(path: str | Path, domain: str, max_concepts: int = 180) -> list[str]:
    # Save one domain-specific concept bank for expert/domain-specific experiments.
    # 保存单个域的 concept bank，便于后续做 domain expert 实验。
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    concepts = build_domain_concept_bank(domain=domain, max_concepts=max_concepts)
    path.write_text("\n".join(concepts) + "\n", encoding="utf-8")
    return concepts


def save_all_domain_concept_banks(root_dir: str | Path, max_concepts: int = 180) -> dict[str, list[str]]:
    # Save one concept document per PACS domain.
    # 为 PACS 每个域各保存一份 concept 文档。
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for domain in DOMAIN_VISUAL_FAMILIES:
        outputs[domain] = save_domain_concept_bank(root / f"{domain}_concepts.txt", domain, max_concepts=max_concepts)
    return outputs
