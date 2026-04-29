from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .concept_bank import save_all_domain_concept_banks, save_concept_bank
from .data import build_pacs_loaders, build_single_domain_pacs_loaders
from .model import PromptGuidedAdaptiveConceptErasing
from .prompts import PACS_DOMAINS
from .trainer import DomainExpertPretrainer, FusionTrainer
from .utils import ensure_dir, set_seed, setup_logger, save_json


@dataclass
class Config:
    dataset: str = "PACS"
    data_root: str = "/home/data/dg_dataset/pacs/images/kfold"
    split_root: str = "/home/data/dg_dataset/pacs/splits"
    target_domain: str = "sketch"
    output_root: str = "logs"
    clip_type: str = "ViT-L/14"
    batch_size: int = 32
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 0
    num_workers: int = 4
    num_shots: int = 0
    model_variant: str = "prompt_domain_experts"
    fused_concept_dim: int = 128
    expert_pretrain_epochs: int = 10
    alpha: float = 1.0
    beta: float = 0.01
    gamma: float = 0.001
    delta: float = 0.01
    prompt_temp: float = 0.07
    erase_temp: float = 4.0
    amp: bool = True
    device: str = "cuda:0"
    source_domains: list[str] = field(default_factory=list)
    concept_names: list[str] = field(default_factory=list)


def _build_domain_concept_bank(cfg, bank_root: Path):
    if cfg.model_variant == "prompt_domain_experts_shared_concepts":
        shared_concepts = save_concept_bank(bank_root / "shared_concept_bank.txt", max_concepts=180)
        return {domain: shared_concepts for domain in PACS_DOMAINS}
    return save_all_domain_concept_banks(bank_root / "concept_docs", max_concepts=180)


def _library_name(cfg):
    return (
        f"expert_library_{cfg.dataset}_{cfg.model_variant}_clip_{cfg.clip_type.replace('/', '-')}"
        f"_s1ep{cfg.expert_pretrain_epochs}_bs{cfg.batch_size}"
    )


def ensure_expert_library(cfg):
    library_dir = ensure_dir(Path(cfg.output_root) / cfg.dataset / _library_name(cfg))
    concept_bank = _build_domain_concept_bank(cfg, library_dir)
    logger = setup_logger(library_dir / "pretrain.log")
    save_json(library_dir / "config.json", asdict(cfg))

    missing_domains = [
        domain for domain in PACS_DOMAINS
        if not (library_dir / f"expert_{domain}_best.pt").exists()
    ]
    if not missing_domains:
        logger.info("Expert library already exists. Reusing pretrained experts.")
        return library_dir, concept_bank

    logger.info("=" * 80)
    logger.info("Building global expert library")
    logger.info("=" * 80)

    for domain in missing_domains:
        set_seed(cfg.seed)
        loader_bundle = build_single_domain_pacs_loaders(
            data_root=cfg.data_root,
            split_root=cfg.split_root,
            domain=domain,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            num_shots=cfg.num_shots if cfg.num_shots > 0 else None,
            seed=cfg.seed,
        )
        model = PromptGuidedAdaptiveConceptErasing(
            class_names=loader_bundle["class_names"],
            domain_concept_names=concept_bank,
            source_domains=[domain],
            target_domain=domain,
            clip_type=cfg.clip_type,
            prompt_temp=cfg.prompt_temp,
            erase_temp=cfg.erase_temp,
            fused_concept_dim=cfg.fused_concept_dim,
            device=cfg.device,
        ).to(cfg.device)
        model.set_fused_classifier_trainable(False)
        model.set_all_experts_trainable(False)
        model.set_expert_trainable(domain, True)
        trainer = DomainExpertPretrainer(cfg, model, loader_bundle, logger, library_dir)
        trainer.fit()

    return library_dir, concept_bank


def build_parser():
    parser = argparse.ArgumentParser(description="Prompt-Guided Adaptive Concept Erasing")
    parser.add_argument("--dataset", default="PACS")
    parser.add_argument("--data_root", default=Config.data_root)
    parser.add_argument("--split_root", default=Config.split_root)
    parser.add_argument("--target_domain", default=Config.target_domain, choices=PACS_DOMAINS + ["all"])
    parser.add_argument("--output_root", default=Config.output_root)
    parser.add_argument("--clip_type", default=Config.clip_type)
    parser.add_argument("--batch_size", type=int, default=Config.batch_size)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--weight_decay", type=float, default=Config.weight_decay)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--num_workers", type=int, default=Config.num_workers)
    parser.add_argument("--num_shots", type=int, default=Config.num_shots)
    parser.add_argument("--model_variant", default=Config.model_variant)
    parser.add_argument("--fused_concept_dim", type=int, default=Config.fused_concept_dim)
    parser.add_argument("--expert_pretrain_epochs", type=int, default=Config.expert_pretrain_epochs)
    parser.add_argument("--alpha", type=float, default=Config.alpha)
    parser.add_argument("--beta", type=float, default=Config.beta)
    parser.add_argument("--gamma", type=float, default=Config.gamma)
    parser.add_argument("--delta", type=float, default=Config.delta)
    parser.add_argument("--prompt_temp", type=float, default=Config.prompt_temp)
    parser.add_argument("--erase_temp", type=float, default=Config.erase_temp)
    parser.add_argument("--device", default=Config.device)
    parser.add_argument("--no_amp", action="store_true")
    return parser


def run_one(cfg):
    set_seed(cfg.seed)
    shot_tag = f"_shot{cfg.num_shots}" if cfg.num_shots and cfg.num_shots > 0 else ""
    run_name = (
        f"{cfg.dataset}_{cfg.target_domain}_{cfg.model_variant}_clip_{cfg.clip_type.replace('/', '-')}"
        f"_ep{cfg.epochs}_bs{cfg.batch_size}{shot_tag}"
    )
    run_dir = ensure_dir(Path(cfg.output_root) / cfg.dataset / run_name)
    logger = setup_logger(run_dir / "train.log")
    expert_library_dir, domain_concept_bank = ensure_expert_library(cfg)

    # Build PACS loaders for one leave-one-domain-out setting.
    # 构建 PACS 的留一域训练/测试数据加载器。
    loaders = build_pacs_loaders(
        data_root=cfg.data_root,
        split_root=cfg.split_root,
        target_domain=cfg.target_domain,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        num_shots=cfg.num_shots if cfg.num_shots > 0 else None,
        seed=cfg.seed,
    )

    # Copy the concept bank description into the run folder for easier inspection.
    # 把 concept bank 描述同步到当前 run 目录，方便查看。
    if cfg.model_variant == "prompt_domain_experts_shared_concepts":
        save_concept_bank(run_dir / "shared_concept_bank.txt", max_concepts=180)
    else:
        save_all_domain_concept_banks(run_dir / "concept_docs", max_concepts=180)

    # The model uses prompt routing to fuse domain experts with domain-specific concept banks.
    # 模型用 prompt 路由融合多个域 expert，每个 expert 读自己的 concept bank。
    model = PromptGuidedAdaptiveConceptErasing(
        class_names=loaders["class_names"],
        domain_concept_names=domain_concept_bank,
        source_domains=loaders["source_domains"],
        target_domain=cfg.target_domain,
        clip_type=cfg.clip_type,
        prompt_temp=cfg.prompt_temp,
        erase_temp=cfg.erase_temp,
        fused_concept_dim=cfg.fused_concept_dim,
        device=cfg.device,
    )
    model = model.to(cfg.device)

    # Load only source experts from the global expert library, then freeze them.
    # 只加载当前 target run 所需的 source experts，并将其冻结。
    for domain in loaders["source_domains"]:
        expert_ckpt = expert_library_dir / f"expert_{domain}_best.pt"
        model.experts[domain].load_state_dict(
            __import__("torch").load(expert_ckpt, map_location=cfg.device)
        )
    model.set_all_experts_trainable(False)
    model.set_fused_classifier_trainable(True)

    # Store the resolved domains and concept names in the run config.
    # 将实际使用的域与概念词表写入配置，方便复现实验。
    cfg.source_domains = loaders["source_domains"]
    cfg.concept_names = [
        concept
        for domain in loaders["source_domains"]
        for concept in domain_concept_bank[domain]
    ]
    save_json(run_dir / "config.json", asdict(cfg))

    trainer = FusionTrainer(cfg, model, loaders, logger, run_dir)
    trainer.fit()
    return run_dir


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg_dict = vars(args).copy()
    # Convert the CLI flag into a boolean training switch.
    # 把命令行开关转换成布尔训练选项。
    cfg_dict["amp"] = not cfg_dict.pop("no_amp")
    cfg = Config(**cfg_dict)

    if cfg.target_domain == "all":
        # Run all four PACS target domains sequentially.
        # 顺序跑完 PACS 的四个测试域。
        for target in PACS_DOMAINS:
            cfg.target_domain = target
            run_one(cfg)
    else:
        run_one(cfg)


if __name__ == "__main__":
    main()
