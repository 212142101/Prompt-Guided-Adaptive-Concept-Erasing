from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    domains: list[str]
    data_root: str
    split_root: str
    class_names: list[str] | None
    vanilla_template: str
    domain_templates: dict[str, list[str]]


PACS_SPEC = DatasetSpec(
    name="PACS",
    domains=["art_painting", "cartoon", "photo", "sketch"],
    data_root="/home/data/dg_dataset/pacs/images/kfold",
    split_root="/home/data/dg_dataset/pacs/splits",
    class_names=None,
    vanilla_template="a photo of a {}.",
    domain_templates={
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
    },
)


VLCS_SPEC = DatasetSpec(
    name="VLCS",
    domains=["CALTECH", "LABELME", "PASCAL", "SUN"],
    data_root="/home/data/dg_dataset/VLCS/images/kfold",
    split_root="/home/data/dg_dataset/VLCS/splits",
    class_names=["bird", "car", "chair", "dog", "person"],
    vanilla_template="a photo of a {}.",
    domain_templates={
        "CALTECH": [
            "a clean object photo of a {}.",
            "a centered photo of a {}.",
            "a catalog-style photo of a {}.",
        ],
        "LABELME": [
            "a street scene photo containing a {}.",
            "an outdoor scene photo of a {}.",
            "a labeled scene image with a {}.",
        ],
        "PASCAL": [
            "a natural image of a {}.",
            "a web photo of a {}.",
            "a real-world photo containing a {}.",
        ],
        "SUN": [
            "a scene photo containing a {}.",
            "an indoor or outdoor scene with a {}.",
            "a contextual scene image of a {}.",
        ],
    },
)


DATASET_SPECS = {
    "PACS": PACS_SPEC,
    "VLCS": VLCS_SPEC,
}


def get_dataset_spec(dataset: str) -> DatasetSpec:
    key = dataset.upper()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset {dataset!r}. Available: {sorted(DATASET_SPECS)}")
    return DATASET_SPECS[key]
