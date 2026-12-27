# Probe A–E tables

Pilot diagnostic. Short 3000-update run, not a finished full training run.

A–C numbers below are copied from the frozen 3K concat checkpoint on pretok val n=494. D is a train-split diagnostic, n=256. E is a same-host timed train loop, not a val measurement.

## A. Half JEPA health

Teacher-forced, gold context, `delta=0`.

| Branch | MSE | V | NMSE | slot cosine | target rank |
| --- | --- | --- | --- | --- | --- |
| ell | 0.1612 | 0.0422 | 3.821 | 0.715 | 2.55 |
| L | 1.0725 | 1.3418 | 0.799 | 0.688 | 15.36 |
| fused 384 | 0.6168 | 0.6920 | 0.891 | 0.692 | 16.35 |

## B. Cross-depth geometry

| Matrix | width | effective rank | participation ratio |
| --- | --- | --- | --- |
| ell | 192 | 3.087 | 2.325 |
| L | 192 | 16.780 | 11.130 |
| fused | 384 | 17.521 | 11.737 |

Linear CKA(ell, L) = 0.214. Mean canonical correlation = 0.464.

## C. Inference-time counterfactuals

These rows replace or shuffle tensors on the frozen 3K concat checkpoint. They are not separately trained controls. `md.mode: duplicate_final` exists in code and was not trained for this comparison. A small shuffled-ell change does not prove the intermediate branch is intrinsically useless.

| Condition | jepa_384 | val EM |
| --- | --- | --- |
| full | 0.6168 | 15/494 |
| duplicate-final | 0.6404 | 15/494 |
| shuffled ell | 0.6198 | 15/494 |

## D. Diagnostic branch-gradient cosine, 3K concat

Train split, 8 microbatches of 32, n=256. Not pretok val n=494.

| Group | cosine |
| --- | --- |
| all_trainable | 0.098 |
| backbone_lora | 0.221 |
| pool_queries | 0.047 |
| md_fuse_squeeze | 0.067 |
| predictor_heads | -0.172 |

## E. Same-host update cost

Same-host timed train loop. Not pretok val n=494, and not a 3000-update clock.

| Job | mean step s | peak reserved GiB |
| --- | --- | --- |
| Concat | 16.128 | 21.086 |
| Vanilla | 15.882 | 21.412 |
