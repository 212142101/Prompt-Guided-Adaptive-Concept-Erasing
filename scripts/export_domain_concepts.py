from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.concept_bank import save_all_domain_concept_banks


def main():
    out_dir = ROOT / "concept_docs"
    outputs = save_all_domain_concept_banks(out_dir, max_concepts=180)
    for domain, concepts in outputs.items():
        print(f"{domain}: {len(concepts)} concepts -> {out_dir / f'{domain}_concepts.txt'}")


if __name__ == "__main__":
    main()
