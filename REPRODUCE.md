# Reproduce the K=4 3K pilot

This is a short 3000-update pilot protocol. Full multi-epoch seeds are out of scope for this package.

Use `python` after installing `requirements.txt`. CUDA is required for the 3K jobs and the optional probes. CPU is enough for the local checks in `README.md`.

## 1. Install

```bash
python -m pip install -r requirements.txt
```

## 2. Public assets

```bash
bash scripts/download_assets.sh
```

| Asset | Repo | Revision | File | SHA256 |
| --- | --- | --- | --- | --- |
| SMDM 19M | `nieshen/SMDM` | `bcda56bcd7ed225a60d61f12fd87ba0a35fa3aab` | `ar_safetensors/ar-19M-10e18.safetensors` | `1d5f22894bd086f1ce7d3d837ecddc15f2a103cae1827f683a7556312aca1808` |
| Tokenizer | `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` | `59f6f375b26bde864a6ca194a9a3044570490064` | `tokenizer.json` | `bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e` |
| GSM8k-Aug train | `whynlp/gsm8k-aug` | `62440e946e84a628b900b1777447cb06e31cad94` | `data/train-00000-of-00001.parquet` | `3b3e56a4412ec4edf1ac3efe75be5b911428744506529cb97c7f057d0a560e2b` |
| GSM8k-Aug val | same | same | `data/validation-00000-of-00001.parquet` | `b1d4694cbc7c4b8cd58d09f1454588dfb9e8565584df27d4d22f16c01efde7ff` |
| GSM8k-Aug test | same | same | `data/test-00000-of-00001.parquet` | `53fc5a1bd92fd316a6d7b02a598b2872499c48aa0f32c76eefafe02dc13682ff` |

Optional pretok cache from this pilot: `Bogdan-zititank/e003-pretok-cache`. Training can also rebuild `data/cache/train.jsonl` (385246 rows) and `data/cache/validation.jsonl` (494 rows). Empty gold-step rows and canvas overflow are skipped. Paper split sizes stay 385620 / 500 / 1319.

Published 3K checkpoints, if reused instead of retraining:

| Job | Hub dataset | File |
| --- | --- | --- |
| Concat | `Bogdan-zititank/e003-md-concat-k4-3k` | `checkpoint_last.pt` |
| Vanilla | `Bogdan-zititank/e003-k4-off-3k` | `checkpoint_last.pt` |
| Optional gate | `Bogdan-zititank/e003-md-concat-k4-gate` | `checkpoint.pt` |

## 3. Train

Same seed, batch, and data on both jobs.

```bash
bash scripts/train_vanilla_k4_3k.sh
bash scripts/train_concat_k4_3k.sh
```

Equivalent:

```bash
python train.py --pilot-updates 3000 --config configs/vanilla_k4_3k.yaml --arm A --seed 0 --n-eval 128
python train.py --pilot-updates 3000 --config configs/concat_k4_3k.yaml --arm A --seed 0 --n-eval 128
```

Default `configs/default.yaml` stays `K=2` and `md.mode: off`. Do not use it for these two jobs.

Each job stops at 3000 updates, still inside epoch 1. Production ramps stay on: warmup 900, `lambda_j` ramp 3000, `p_ro` ramp 15045 toward 0.35, live clock 30090.

## 4. Eval

The 3K train command already scores:

- full pretok val, n=494
- a fixed 128-example train-split diagnostic, panel seed 0

That train panel is not a test-set claim. Test parquet is staged and unused by this pilot.

## 5. Optional analysis

After both checkpoints exist:

```bash
bash scripts/probe_k4_3k.sh
bash scripts/wider_k4_3k.sh
```

The 50-update concat gate is optional. Probe D still runs on the 3K concat checkpoint if the gate file is absent.

## Expected artifacts

Vanilla:

```text
runs/k4_off_3k/A/0/checkpoint_last.pt
runs/k4_off_3k/A/0/train_metrics.csv
runs/k4_off_3k/A/0/summary.json
runs/k4_off_3k/A/0/val_diagnostic.json
runs/k4_off_3k/A/0/val_examples.jsonl
runs/k4_off_3k/A/0/train_eval_diagnostic.json
runs/k4_off_3k/A/0/train_eval_examples.jsonl
```

Concat: the same names under `runs/md_concat_k4_3k/A/0/`.

Optional:

```text
runs/k4_3k_probe/summary.json
runs/k4_3k_wider/summary.json
```

Published pilot tables and plots are in `results/` and `plots/`. A new GPU run can differ in the last digits. The published snapshot is one seed, 3000 updates.

## Configs

| File | Use |
| --- | --- |
| `configs/default.yaml` | Paper-shaped default. K=2, MD off. Smoke and the unused 10-epoch path. |
| `configs/vanilla_k4_3k.yaml` | Vanilla K=4 3K pilot |
| `configs/concat_k4_3k.yaml` | Concat K=4 3K pilot, layers `[3, 8]` |
| `configs/concat_k4_gate.yaml` | Optional 50-update gate |
