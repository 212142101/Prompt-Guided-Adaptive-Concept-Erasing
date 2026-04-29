# Domain Concept Docs

This folder stores one concept document per PACS domain.

Design rules:
- one domain, one concept file
- concepts should reflect domain-relevant visual cues
- concepts should not explicitly mention the domain name itself
- concepts should focus on observable visual evidence, not labels or explanations

Example:
- for `photo`, use cues like `natural illumination transitions` or `fine-grained surface detail`
- avoid writing words like `photo domain`, `photographic domain`, or direct domain descriptions

Recommended use in the next model version:
- build one domain-specific concept encoder or expert per file
- keep prompt routing as the sample-level gate
- route each image to expert mixtures using prompt weights
- let each expert read only its own concept document or concept embeddings
