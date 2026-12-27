# Reproduce the K=4 3K pilot

This is a short 3000-update pilot protocol. Full multi-epoch seeds are out of scope for this package.

Use `python` after installing `requirements.txt`. CUDA is required for the 3K jobs and the optional probes. CPU is enough for the local checks in `README.md`.

## 1. Install

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` is an unpinned install list. It is not a complete environment lock.

Local CPU interpreter used for documentation diagnostics, recorded without installing or upgrading packages:

| Item | Local CPU diagnostic env | Published 3K / later 5090 artifacts |
| --- | --- | --- |
| Python | 3.12.14 | Probe/WIDER hosts: 3.12.16. 3K train manifests did not record Python. |
| torch | 2.14.1+cpu | stdout / probe env: 2.14.1+cu132 |
| CUDA (`torch.version.cuda`) | unavailable | 3K jobs ran on CUDA. Exact toolkit string was not written. |
| Driver | `nvidia-smi` unavailable | Not recorded in 3K, probe, or WIDER `environment.json` |
| GPU | none | NVIDIA GeForce RTX 5090 |
| tokenizers | 0.21.4 | not recorded |
| safetensors | 0.8.0 | not recorded |
| numpy | 2.5.3 | not recorded |
| transformers | not installed in the local venv | not recorded |

Full local package pins: `requirements.lock.txt`. Machine-readable copies: `environment_local.json` and `environment_3k_hosts.json`. The local CPU env is not the Vast 5090 train env. These pins do not claim bitwise GPU reproducibility. A new GPU host can change step time and last digits.

## 2. Public assets

`scripts/download_assets.sh` needs the `hf` CLI on PATH.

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

Optional pretok cache from this pilot: `Bogdan-zititank/e003-pretok-cache`. Training can also rebuild `data/cache/train.jsonl` (385246 rows) and `data/cache/validation.jsonl` (494 rows). Paper/original split sizes stay 385620 / 500 / 1319.

### Data filtering

Pretok calls `data.gsm8k_aug.record_fits`. A row is kept only if it has at least one non-empty gold step and every official canvas fits after adding EOS. Overflow is rejected. Truncation is not used. Question length is not a filter.

Canvas limits, EOS counted:

| Canvas | Limit |
| --- | --- |
| gold step / `s0` | `L_s=40` |
| answer | `L_a=10` |
| joined gold steps + answer | `cot_token_cap=256` |

Recount on the pinned parquet and official tokenizer matched the live pretok cache IDs.

| Split | Source rows | Empty gold steps | Other skip | Kept | Used by published 3K results |
| --- | --- | --- | --- | --- | --- |
| train | 385620 | 89 | 285 canvas overflows | 385246 | yes, live clock |
| validation | 500 | 6 | 0 | 494 | yes, val EM |
| test | 1319 | 18 | 1 answer overflow (`test-611`, gold `1,450,000`) | 1300 if filtered | no. Test parquet is staged and unused. |

Train skip total is 374. First-fail counts among those 374: 89 empty gold steps, 170 step-canvas overflows, 115 answer-canvas overflows. Any-reason counts: 170 step overflows, 135 answer overflows, 1 CoT overflow, 0 `s0` overflows. The val skip of 6 is exactly the empty-gold IDs `validation-89`, `validation-186`, `validation-327`, `validation-411`, `validation-445`, `validation-468`. JSON: `results/filter_counts.json`.

The 3K jobs loaded a pretok cache, so train stdout printed skip 0 at cache hit. The live skip happened when that cache was built.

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

Published 3K checkpoints used unmatched init. Current code restores torch RNG around concat fuse construction, so a new concat rebuild hash is `ec3e38729933895c2e906d9f78fe82e8736ba6115c17a6945df53922bb563b00`, not the published concat init hash `6222416527a2cf4fddca49b67aab0aaad54afade7dc255e087efcc19d8d9e24b`. Vanilla rebuild hash stays `5f05e7db610dce70efcc5810cd0c99873f9f63971243cf4a3923779be1594fb4`. Retraining with this tree does not rewrite the published 3K snapshot. These pins do not claim bitwise GPU reproducibility.

## 4. Eval

The 3K train command already scores:

- full pretok val, n=494
- a fixed 128-example train-split diagnostic, panel seed 0

That train panel is not a test-set claim. Test parquet is staged and unused by this pilot.

### Answer parser

The 3K jobs are arm A. Eval takes the generated answer span from readout greedy tokens after dropping EOS, then `strip()`. There is no extra `####` span cut.

`training.metrics.parse_number` is the scorer:

1. Convert the text to string and remove `$`.
2. Find every match of `[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?`.
3. Keep the last match, delete thousands commas, and parse a `Decimal`.
4. Gold `answer` uses the same parser. Exact match is Decimal equality.

Signs, decimals, and comma groups such as `1,400` are accepted. Fractions are not a single number: `3/4` yields last number `4`. A trailing decimal point is ignored: `36.` parses as `36`. A leading decimal point is not kept: `.45` parses as `45`. Scientific notation is not parsed as one value.

No number: `format_valid=false`, `exact_match=false`. Empty stripped text is `incomplete`. Multiple numbers: the last number wins. Format-valid only means a number was found.

On the published 3K JSONL, every concat and vanilla val/train-eval `pred_text` contained exactly one number. Multi-number generations: 0/494 val and 0/128 train-eval on both jobs. First-number and GSM8K-style `####` extractors flip 0 EM labels on those files. The last-number rule is the intended contract and was left unchanged.

Val gold answers are integers or comma-grouped integers. Test gold, inspected without scoring test EM: integers, comma-grouped integers, and two signed integers (`-10`, `-3`). Test was not scored.

## 5. Optional analysis

After both checkpoints exist:

```bash
bash scripts/probe_k4_3k.sh
bash scripts/wider_k4_3k.sh
```

The 50-update concat gate is optional. Probe D still runs on the 3K concat checkpoint if the gate file is absent.

Optional fusion-scale diagnostic, CPU is enough, checkpoint must already be local:

```bash
python -m probes.k4_3k_fusion_scale --n 32 --device cpu
```

Do not download a checkpoint for this diagnostic. If the checkpoint is absent, the measurement stays pending local/Hub access.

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
runs/k4_3k_fusion_scale/summary.json
```

Published pilot tables and plots are in `results/` and `plots/`. A new GPU run can differ in the last digits. The published snapshot is one seed, 3000 updates.

## Configs

| File | Use |
| --- | --- |
| `configs/default.yaml` | Paper-shaped default. K=2, MD off. Smoke and the unused 10-epoch path. |
| `configs/vanilla_k4_3k.yaml` | Vanilla K=4 3K pilot |
| `configs/concat_k4_3k.yaml` | Concat K=4 3K pilot, layers `[3, 8]` |
| `configs/concat_k4_gate.yaml` | Optional 50-update gate |
