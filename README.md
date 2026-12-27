# StepJEPA 19M pilot: vanilla K=4 vs matched-budget MD concat

This repository is a first-look research snapshot. It is a short 3000-update pilot, not a finished full training run and not paper-table accuracy.

The published numbers are diagnostics on GSM8k-Aug after 3000 updates, seed 0. A full multi-epoch recipe was not run here.

## Three-way story

1. **Backbone.** Pretrained SMDM-AR 19M plus StepJEPA modules, trained on GSM8k-Aug. Default recipe: `K=2`, `md.mode: off`. See `configs/default.yaml`.
2. **Analysis and intervention.** A matched-budget comparison at `K=4`: vanilla last-layer slots versus concat of layers `[3, 8]` squeezed back to 384-d. After the 3K cap, frozen-checkpoint probes A–E and a geometry diagnostic. Same data, seed, batch, and eval IDs on both jobs. Probe C is an inference-time intervention on those frozen weights. It is not a separately trained duplicate-final control.
3. **Pilot results.** Two 3000-update K=4 jobs, seed 0, still inside epoch 1 of 3009 updates. Diagnostic val EM was 15/494 concat and 11/494 vanilla. Read `RESULTS.md`.

The published GPU jobs ran on an RTX 5090.

## Two pilot plots

K=4, seed 0, arm A, 3000 updates, still epoch 1. Diagnostic plots, not Table 14. More figures: `RESULTS.md`.

### Concat JEPA halves

![Concat JEPA halves: intermediate vs final](plots/concat_jepa_halves_pilot.png)

The model tries to guess two hidden states: a middle layer and the last layer. This is logged JEPA loss, not accuracy. The middle-layer guess fell a lot (0.1400 at step 3000). The last-layer guess stayed near 1 (1.0143). A smaller middle-layer number can look like the model got better at math. The next plot shows why that reading is incomplete.

### Probe A NMSE and target variance

![Probe A NMSE and target variance](plots/probe_a_nmse.png)

This is Probe A on the frozen concat 3K checkpoint: teacher-forced val, n=494. The middle-layer answers barely vary (target variance 0.0422), so raw error looks small (MSE 0.1612). Divide error by that small variance and NMSE is 3.821. NMSE above 1 means the guess is worse than predicting that half's mean. The last layer varies more (variance 1.3418, MSE 1.0725) and NMSE is 0.799. Fused NMSE is 0.891. Intermediate JEPA looks easier because those targets have lower variance. This does not say the intermediate branch is useless, and it does not say MD improved accuracy.

## Fairness

Vanilla and concat use the same GSM8k-Aug splits, seed 0, microbatch 32 × accumulation 4 = 128, float32, pretok row counts 385246 / 494, and the same val IDs. Concat adds a 73,728-parameter fuse, so full-model init hashes still differ. Vanilla fuses no layers `[3, 8]`.

The published 3K jobs ran before the paired-init fix. Concat fuse construction then consumed torch RNG, so shared later heads did not match vanilla at the same seed. Published seed-0 pretrained init hashes: vanilla `5f05e7db610dce70efcc5810cd0c99873f9f63971243cf4a3923779be1594fb4`, concat `6222416527a2cf4fddca49b67aab0aaad54afade7dc255e087efcc19d8d9e24b`. Those 3K checkpoints were not retrained.

Current code snapshots and restores torch RNG around `MDFuse`. A same-seed rebuild now matches vanilla shared later heads and post-init RNG. Vanilla rebuild hash stays `5f05e7db...4fb4`. The new concat rebuild hash is `ec3e38729933895c2e906d9f78fe82e8736ba6115c17a6945df53922bb563b00`. A retrain with current code is not the published 3K snapshot. The 15/494 vs 11/494 diagnostic is not an MD-only effect.

Paper/original split sizes are 385620 / 500 / 1319. Pretok keeps 385246 train and 494 val after `record_fits`: train drops 374 rows (89 empty gold steps, 170 first-fail step-canvas overflows, 115 first-fail answer-canvas overflows); val drops 6 empty-gold rows and no overflow rows. Test parquet is staged and unused by these results. Details: `REPRODUCE.md`.

## Hugging Face

Public artifacts for this pilot:

- Pretok cache: [Bogdan-zititank/e003-pretok-cache](https://huggingface.co/datasets/Bogdan-zititank/e003-pretok-cache)
- Concat 3K run: [Bogdan-zititank/e003-md-concat-k4-3k](https://huggingface.co/datasets/Bogdan-zititank/e003-md-concat-k4-3k)
- Vanilla 3K run: [Bogdan-zititank/e003-k4-off-3k](https://huggingface.co/datasets/Bogdan-zititank/e003-k4-off-3k)
- 50-update gate: [Bogdan-zititank/e003-md-concat-k4-gate](https://huggingface.co/datasets/Bogdan-zititank/e003-md-concat-k4-gate)
- Probes A–E: [Bogdan-zititank/e003-k4-3k-probe](https://huggingface.co/datasets/Bogdan-zititank/e003-k4-3k-probe)
- Geometry diagnostic: [Bogdan-zititank/e003-k4-3k-wider](https://huggingface.co/datasets/Bogdan-zititank/e003-k4-3k-wider)

Some Hub dataset pages may show a viewer cast/schema error; files remain downloadable. Use parquet download or `datasets.load_dataset`.

Public scientific assets stay on their original Hub repos: [nieshen/SMDM](https://huggingface.co/nieshen/SMDM), [TinyLlama tokenizer](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T), [whynlp/gsm8k-aug](https://huggingface.co/datasets/whynlp/gsm8k-aug).

## What to read

| File | Role |
| --- | --- |
| `REPRODUCE.md` | Install, data, train, eval, optional probes |
| `DECISIONS.md` | Deviations, assumptions, omissions, impact |
| `RESULTS.md` | Pilot tables and money plots |
| `CODEMAP.md` | File headers |
| `configs/` | Default recipe vs job configs |
| `requirements.txt` | Unpinned install list |
| `requirements.lock.txt` | Local CPU interpreter lock. Not the 5090 train freeze. |
| `environment_local.json` | Local CPU versions |
| `environment_3k_hosts.json` | Versions recorded by the 3K / 5090 artifacts |
| `results/filter_counts.json` | Pretok skip counts and reasons |
| `results/fusion_scale/` | Frozen concat token-RMS / pooling-entropy diagnostic |
| `results/probe/` | Frozen-checkpoint probes A–E |
| `results/wider/` | Geometry diagnostic on the frozen 3K checkpoints |
| `LICENSE` | MIT |

## Citations

- Elshabrawy, Utiyama, Aji. StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Adaptive Latent Reasoning in Language Models. arXiv:2611.40377, 2026.
- Nie et al. Scaling up Masked Diffusion Models on Text. ICLR 2025. arXiv:2410.18514. Weights: `nieshen/SMDM`.
- Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021. GSM8K.
- Deng, Choi, Shieber. From Explicit CoT to Implicit CoT: Learning to Internalize CoT Step by Step. arXiv:2405.14838, 2024. GSM8k-Aug.
- Hao and Yang. Think Wider: Mitigating Latent Rank Collapse in Implicit Chain-of-Thought Reasoning. Findings of EMNLP 2026. ACL Anthology 2026.findings-emnlp.1773. arXiv:2609.07406.
- Cui, Zhang, Wen, Cheng, Wang. A Generalization Theory for JEPA-Based World Models. arXiv:2606.27014, 2026. Introduces Multi-Depth JEPA (MD-JEPA) on a vision world model. This pilot borrows the multi-depth concat idea and keeps StepJEPA’s 384-d slot budget.

WIDER appears here only as a small geometry diagnostic inspired by Hao and Yang. This package is not a WIDER reproduction.

## Local checks

```bash
python tests/test_pure.py
python tests/test_shapes.py
python tests/test_md_jepa.py
python tests/test_md_init.py
python tests/test_k4_3k_probe.py
python tests/test_k4_3k_wider.py
python train.py --smoke --arm A --max-steps 2
```

`python` means the interpreter where `requirements.txt` is installed. CPU checks do not need the full GSM8k-Aug download. The 3K jobs do.
