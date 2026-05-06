# CLLIP + CLASS + DOMAIN

Clean PACS prototype for CLIP-preserving domain generalization.

Core idea:

```text
final_logits = clip_logits + gate(x) * residual_delta(x)
```

CLIP remains the main classifier. Class/domain modules only learn a small residual
correction, with KL preservation so strong CLIP predictions are not easily damaged.

## Scripts

```bash
# 1. Cache frozen CLIP image features.
CUDA_VISIBLE_DEVICES=0 python scripts/cache_clip_features.py --target_domain sketch

# 2. Train residual class/domain correction on cached source features.
CUDA_VISIBLE_DEVICES=0 python scripts/train_residual_prompt_dg.py --target_domain sketch

# 3. Evaluate CLIP, residual model, and oracle diagnostics.
CUDA_VISIBLE_DEVICES=0 python scripts/eval_residual_prompt_dg.py --target_domain sketch
```

Default PACS paths:

```text
/home/data/dg_dataset/pacs/images/kfold
/home/data/dg_dataset/pacs/splits
```
