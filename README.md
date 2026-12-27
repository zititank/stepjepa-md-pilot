# StepJEPA 19M pilot: vanilla K=4 vs matched-budget MD concat

This repository is a first-look research snapshot. It is a short 3000-update pilot, not a finished full training run and not paper-table accuracy.

The published numbers are diagnostics on GSM8k-Aug after 3000 updates, seed 0. A full multi-epoch recipe was not run here.

## Three-way story

1. **Backbone.** Pretrained SMDM-AR 19M plus StepJEPA modules, trained on GSM8k-Aug. Default recipe: `K=2`, `md.mode: off`. See `configs/default.yaml`.
2. **Analysis and intervention.** A matched-budget comparison at `K=4`: vanilla last-layer slots versus concat of layers `[3, 8]` squeezed back to 384-d. After the 3K cap, frozen-checkpoint probes A–E and a geometry diagnostic. Same data, seed, batch, and eval IDs on both jobs.
3. **Pilot results.** Two 3000-update K=4 jobs, seed 0, still inside epoch 1 of 3009 updates. Diagnostic val EM was 15/494 concat and 11/494 vanilla. Read `RESULTS.md`.

The published GPU jobs ran on an RTX 5090.

## Fairness

Vanilla and concat use the same GSM8k-Aug splits, seed 0, microbatch 32 × accumulation 4 = 128, float32, pretok row counts 385246 / 494, and the same val IDs. Concat adds a 73,728-parameter fuse, so init hashes differ. Vanilla does not fuse layers `[3, 8]`.

## Hugging Face

Public artifacts for this pilot:

- Pretok cache: [Bogdan-zititank/e003-pretok-cache](https://huggingface.co/datasets/Bogdan-zititank/e003-pretok-cache)
- Concat 3K run: [Bogdan-zititank/e003-md-concat-k4-3k](https://huggingface.co/datasets/Bogdan-zititank/e003-md-concat-k4-3k)
- Vanilla 3K run: [Bogdan-zititank/e003-k4-off-3k](https://huggingface.co/datasets/Bogdan-zititank/e003-k4-off-3k)
- 50-update gate: [Bogdan-zititank/e003-md-concat-k4-gate](https://huggingface.co/datasets/Bogdan-zititank/e003-md-concat-k4-gate)
- Probes A–E: [Bogdan-zititank/e003-k4-3k-probe](https://huggingface.co/datasets/Bogdan-zititank/e003-k4-3k-probe)
- Geometry diagnostic: [Bogdan-zititank/e003-k4-3k-wider](https://huggingface.co/datasets/Bogdan-zititank/e003-k4-3k-wider)

Public scientific assets stay on their original Hub repos: [nieshen/SMDM](https://huggingface.co/nieshen/SMDM), [TinyLlama tokenizer](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T), [whynlp/gsm8k-aug](https://huggingface.co/datasets/whynlp/gsm8k-aug).

## What to read

| File | Role |
| --- | --- |
| `REPRODUCE.md` | Install, data, train, eval, optional probes |
| `DECISIONS.md` | Deviations, assumptions, omissions, impact |
| `RESULTS.md` | Pilot tables and money plots |
| `CODEMAP.md` | File headers |
| `configs/` | Default recipe vs job configs |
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
python tests/test_k4_3k_probe.py
python tests/test_k4_3k_wider.py
python train.py --smoke --arm A --max-steps 2
```

`python` means the interpreter where `requirements.txt` is installed. CPU checks do not need the full GSM8k-Aug download. The 3K jobs do.
