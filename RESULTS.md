# Pilot results

**Pilot diagnostic. Short 3000-update run. Not a finished full training run and not paper-table accuracy.**

Two K=4 jobs, seed 0, arm A, 3000 updates, production ramps, still inside epoch 1 of 3009. GPU on the published snapshot: RTX 5090, float32. A new host can change step time. Accuracy here is a small-n diagnostic.

Shared recipe: microbatch 32 × accum 4 = 128, pretok val n=494, train-eval n=128, same IDs.

## Money plots

Total train loss, both jobs:

![PILOT total loss, vanilla and concat](plots/total_loss_both.png)

Concat JEPA halves. Logged concat `jepa` is the half average. The intermediate half falls; the final half stays near 1:

![PILOT concat JEPA halves](plots/concat_jepa_halves.png)

Probe A, teacher-forced half MSE and NMSE on concat val:

![PILOT probe A MSE and NMSE](plots/a_mse_nmse.png)

WIDER-style prefix rank on concat predicted trajectories. Higher rank is not better reasoning:

![PILOT concat prefix rank](plots/concat_prefix_rank.png)

Diagnostic EM only. Four val hits is 0.008 EM:

![PILOT diagnostic EM](plots/em_bar_diagnostic.png)

Vanilla prefix rank, labeled separately because the feature map is last-layer 384-d slots packed to 1536-d:

![PILOT vanilla prefix rank](plots/vanilla_prefix_rank.png)

## 3K compare

Last-100 mean losses:

| Job | total | jepa | sigreg | rec | pdec | done | ans | cot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Concat | 3.3785 | 0.5922 | 0.0833 | 0.0231 | 0.2686 | 0.3402 | 0.2394 | 0.3323 |
| Vanilla | 3.5233 | 0.6318 | 0.0975 | 0.0253 | 0.2692 | 0.3538 | 0.2407 | 0.3328 |

Diagnostic EM:

| Job | Val hits | Val EM | Train-eval hits | Train-eval EM | Mean val halt |
| --- | --- | --- | --- | --- | --- |
| Concat | 15/494 | 0.0304 | 14/128 | 0.1094 | 3.075 |
| Vanilla | 11/494 | 0.0223 | 11/128 | 0.0859 | 3.791 |

Concat last-step halves: `jepa_ell` 0.1400, `jepa_L` 1.0143. Trainable params: concat 8,631,937; vanilla 8,558,209.

Full tables: `results/compare/`. Hub checkpoints: `Bogdan-zititank/e003-md-concat-k4-3k` and `Bogdan-zititank/e003-k4-off-3k`.

## Probe A–E, concat unless noted

| Branch | MSE | NMSE | target rank |
| --- | --- | --- | --- |
| ell | 0.1612 | 3.821 | 2.55 |
| L | 1.0725 | 0.799 | 15.36 |
| fused 384 | 0.6168 | 0.891 | 16.35 |

Intermediate raw JEPA is lower because the ell teacher has low variance. Ell NMSE 3.82 means that half does not beat its mean predictor.

B: linear CKA(ell, L) = 0.214. Ell rank 3.09, L rank 16.78, fused rank 17.52.

C: duplicate-final fused JEPA +0.0235; shuffled ell +0.0029; EM stays 15/494.

D at 3K: backbone LoRA cosine 0.221; predictor-head cosine −0.172.

E same-host timed loop: concat mean step 16.128 s, vanilla 15.882 s. Not a 3000-update clock.

## WIDER-style geometry, concat fused, T≥2, n=484

| Metric | mean |
| --- | --- |
| `r_eff` | 1.862 |
| `D_dom` | 0.945 |
| consecutive cosine | 0.932 |
| A.3 cancel count | 0 |

Prefix `r_eff` rises from 1.534 at t=2 to 2.358 at t=6 and stays far below t. Vanilla T≥2 n=487: `r_eff` 1.797, `D_dom` 0.968.

This is a geometry diagnostic inspired by Hao and Yang, Think Wider, Findings of EMNLP 2026. It is not a WIDER reproduction. StepJEPA rows are predicted slots, not implicit LM states.

## How to read this

- Concat total loss is modestly lower at step 3000. Answer and CoT CE are almost the same.
- The large concat move is the intermediate half, and probe A says that half is low-variance.
- Diagnostic EM is a little higher for concat on small n.
- Predicted trajectories occupy a narrow shared direction on both jobs.
- None of these rows is a finished full-training accuracy number.
