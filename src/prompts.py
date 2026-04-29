# PACS domain order used throughout the project.
# 项目里统一使用的 PACS 域顺序。
PACS_DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]

# Domain-specific templates for prompt routing.
# 用于 prompt 路由的域特定模板。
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

# Shift descriptors that summarize domain-specific style cues.
# 概括各域风格偏移的描述词。
SHIFT_DESCRIPTORS = {
    "art_painting": [
        "brush texture",
        "painted edges",
        "layered color patches",
        "artistically simplified contours",
        "soft blended shading",
    ],
    "cartoon": [
        "bold outlines",
        "bright flat colors",
        "exaggerated shapes",
        "simplified forms",
        "playful visual proportions",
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


def build_class_prompts(class_names, domain: str):
    # Build class prompts for one PACS domain.
    # 为某一个 PACS 域生成类别 prompt。
    templates = DOMAIN_TEMPLATES[domain]
    return [template.format(name.replace("_", " ")) for name in class_names for template in templates]


def build_domain_prompt_bank(class_names):
    # Build prompts for all PACS domains.
    # 为所有 PACS 域生成 prompt 库。
    return {domain: build_class_prompts(class_names, domain) for domain in PACS_DOMAINS}


def build_shift_descriptors(domain: str):
    # Return the textual shift cues for one domain.
    # 返回某个域对应的偏移描述词。
    return SHIFT_DESCRIPTORS[domain]
