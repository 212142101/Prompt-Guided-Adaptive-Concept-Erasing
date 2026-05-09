from __future__ import annotations

PACS_DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]

DOMAIN_TEMPLATES = {
    "art_painting": [
        "a painting of a {}.",
        "an artistic painting of a {}.",
        "a stylized painted {}.",
    ],
    "cartoon": [
        "a cartoon of a {}.",
        "a colorful cartoon {}.",
        "a playful cartoon version of a {}.",
    ],
    "photo": [
        "a photo of a {}.",
        "a realistic photo of a {}.",
        "a natural photo of a {}.",
    ],
    "sketch": [
        "a sketch of a {}.",
        "a hand-drawn sketch of a {}.",
        "a line drawing of a {}.",
    ],
}

DOMAIN_DESCRIPTORS = {
    "art_painting": [
        "brush texture",
        "painted edges",
        "layered color patches",
        "soft blended shading",
        "canvas grain",
    ],
    "cartoon": [
        "bold outlines",
        "bright flat colors",
        "exaggerated shapes",
        "simplified forms",
        "clean color regions",
    ],
    "photo": [
        "natural lighting",
        "realistic texture",
        "camera perspective",
        "fine-grained detail",
        "photographic contrast",
    ],
    "sketch": [
        "thin strokes",
        "minimal shading",
        "line-based contours",
        "unfinished edges",
        "monochrome structure",
    ],
}

VANILLA_TEMPLATE = "a photo of a {}."

DEFAULT_VANILLA_TEMPLATES = [
    "a photo of a {}.",
    "a clear photo of a {}.",
    "a natural image of a {}.",
    "a real-world photo of a {}.",
    "a cropped photo of a {}.",
]

DEFAULT_GENERAL_TEMPLATES = [
    "a photo of a {}.",
    "a clear photo of a {}.",
    "a natural image of a {}.",
    "a real-world photo of a {}.",
]


def class_tokens(class_names: list[str]) -> list[str]:
    return [name.replace("_", " ") for name in class_names]


def source_domain_templates(target_domain: str) -> list[str]:
    return [
        template
        for domain in PACS_DOMAINS
        if domain != target_domain
        for template in DOMAIN_TEMPLATES[domain]
    ]
