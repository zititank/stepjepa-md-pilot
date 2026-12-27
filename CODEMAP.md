# Code map

Each published source file starts with a short header: purpose, inputs, outputs.
This page gathers those headers.

## `configs/concat_k4_3k.yaml`

- Purpose: Concat MD K=4 3000-update pilot. layers [3, 8]. Same data, seed, and batch as vanilla.
- Inputs: public SMDM 19M weights, TinyLlama tokenizer, GSM8k-Aug parquet.
- Outputs: consumed by train.py, evaluate.py, and probes.

## `configs/concat_k4_gate.yaml`

- Purpose: Optional 50-update concat K=4 gate. Not the published default path.
- Inputs: public SMDM 19M weights, TinyLlama tokenizer, GSM8k-Aug parquet.
- Outputs: consumed by train.py, evaluate.py, and probes.

## `configs/default.yaml`

- Purpose: Default StepJEPA recipe. md.mode off, K=2. Not the 3K pilot job.
- Inputs: public SMDM 19M weights, TinyLlama tokenizer, GSM8k-Aug parquet.
- Outputs: consumed by train.py, evaluate.py, and probes.

## `configs/vanilla_k4_3k.yaml`

- Purpose: Vanilla K=4 3000-update pilot. md.mode off. Same data, seed, and batch as concat.
- Inputs: public SMDM 19M weights, TinyLlama tokenizer, GSM8k-Aug parquet.
- Outputs: consumed by train.py, evaluate.py, and probes.

## `data/__init__.py`

- Purpose: GSM8k-Aug data package.
- Inputs: Imported by trainers.
- Outputs: No files.

## `data/buckets.py`

- Purpose: Optional length bucketing. Published pilots shuffle, then chunk.
- Inputs: Records and a window size.
- Outputs: Index batches.

## `data/collator.py`

- Purpose: Pad token canvases. Rejects a record that does not fit. Does not truncate.
- Inputs: Token id lists and pad id.
- Outputs: Padded canvases and masks.

## `data/gsm8k_aug.py`

- Purpose: Load public GSM8k-Aug parquet. Does not invent rows.
- Inputs: Local parquet under data/gsm8k-aug/, or a download flag.
- Outputs: Records with question, gold steps, and answer.

## `data/pretokenize.py`

- Purpose: Pretokenize GSM8k-Aug once. Training reads ids and does not retokenize.
- Inputs: Records, tokenizer, canvas limits.
- Outputs: data/cache/{train,validation}.jsonl.

## `evaluate.py`

- Purpose: Score GSM8k-Aug examples and write Tier 0 / Tier 1 metric files.
- Inputs: A model, records, and config.
- Outputs: Eval JSON, JSONL, and summary files under runs/.

## `load_config.py`

- Purpose: Load and validate one YAML recipe. Default file is configs/default.yaml.
- Inputs: Optional config path.
- Outputs: A dict with md.mode and K normalized.

## `model/__init__.py`

- Purpose: StepJEPA model package.
- Inputs: Imported by trainers and probes.
- Outputs: No files.

## `model/autoreg.py`

- Purpose: Greedy canvas decode helpers used by readout and decoder.
- Inputs: Logits and token ids.
- Outputs: Decoded token sequences.

## `model/backbone.py`

- Purpose: SMDM-AR 19M adapter: embeddings, caller position ids, role masks, LoRA.
- Inputs: Config and optional pretrained weights.
- Outputs: Hidden states for the four StepJEPA roles.

## `model/decoder.py`

- Purpose: Decoder D. Compact RoPE: K latent slots, then canvas tokens.
- Inputs: Latent slots and a token canvas.
- Outputs: Token logits for one step.

## `model/encoder.py`

- Purpose: Encoder E. Pools one gold or predicted step into K latent slots. Dropout stays off.
- Inputs: Token canvas and optional MD layer taps.
- Outputs: K slots of width 384.

## `model/md_jepa.py`

- Purpose: Matched-budget MD fuse. Built only when md.mode is concat or duplicate_final.
- Inputs: Two [B, K, 384] depth tensors.
- Outputs: One [B, K, 384] fused tensor after shared Linear(384, 192) squeeze-concat.

## `model/modules.py`

- Purpose: StepJEPA pieces beside the shared backbone: pool, halt, masks, role embeddings. MD fuse init restores torch RNG so same-seed later heads match vanilla.
- Inputs: Hidden states and config.
- Outputs: Pooled slots, halt scores, and attention masks.

## `model/modules_reference.py`

- Purpose: Reference copies of StepJEPA modules for equivalence tests.
- Inputs: Same tensors as model/modules.py.
- Outputs: Reference masks and reductions.

## `model/predictor.py`

- Purpose: Predictor P. Compact RoPE over problem tokens and consecutive latent slots.
- Inputs: Problem ids and previous latent chain.
- Outputs: Next K slots and halt logit.

## `model/readout.py`

- Purpose: Readout R. Compact RoPE over problem, latent chain, and answer tokens.
- Inputs: Problem ids, latent chain, answer canvas.
- Outputs: Answer token logits.

## `model/stepjepa.py`

- Purpose: StepJEPA graph: one SMDM GPT serves encoder, predictor, decoder, and readout.
- Inputs: Config, arm, optional pretrained SMDM weights.
- Outputs: Latent slots, halt scores, decoded steps, and answers.

## `model/stepjepa_reference.py`

- Purpose: Unoptimized StepJEPA snapshot used only for equivalence tests.
- Inputs: Same config as the live graph.
- Outputs: Reference forwards for tests/test_equivalence.py.

## `probes/__init__.py`

- Purpose: Frozen-checkpoint probes. Diagnostics only. Short 3000-update pilot, not a finished full training run.
- Inputs: Imported as python -m probes.k4_3k or probes.k4_3k_wider.
- Outputs: No files by itself.

## `probes/encode.py`

- Purpose: Concat tap extract and counterfactual fuse. Does not edit Encoder.forward.
- Inputs: A loaded concat model and token canvases.
- Outputs: Layer-3, layer-8, and fused slot tensors.

## `probes/k4_3k.py`

- Purpose: Frozen-checkpoint K=4 3K probes A-E. Does not retrain. Short 3000-update pilot, not a finished full training run.
- Inputs: Concat and vanilla 3K checkpoints, pretok val, CUDA.
- Outputs: runs/k4_3k_probe/ JSON summaries.

## `probes/k4_3k_wider.py`

- Purpose: WIDER-style geometry on frozen K=4 3K predicted trajectories. Not a WIDER reproduction.
- Inputs: 3K checkpoints, pretok val, CUDA.
- Outputs: runs/k4_3k_wider/ rank, D_dom, prefix, and NMI JSON.

## `probes/k4_3k_fusion_scale.py`

- Purpose: Frozen concat fusion-scale diagnostic. Does not retrain. Not Table 14.
- Inputs: Local concat 3K checkpoint and pretok val. CPU is enough. Does not download.
- Outputs: runs/k4_3k_fusion_scale/summary.json with token RMS, pooling entropy, and ell-norm sensitivity.

## `probes/metrics.py`

- Purpose: Shared probe reductions. Covariance rank, not evaluate.effective_rank.
- Inputs: Feature matrices.
- Outputs: MSE, NMSE, rank, CKA, CCA.

## `scripts/download_assets.sh`

- Purpose: Download public SMDM 19M weights, TinyLlama tokenizer, and GSM8k-Aug parquet.
- Inputs: hf CLI, network. Pins are listed in REPRODUCE.md.
- Outputs: weights/, assets/tokenizer/, data/gsm8k-aug/data/*.parquet

## `scripts/probe_k4_3k.sh`

- Purpose: Optional frozen-checkpoint probes A-E on the two 3K K=4 pilots. Does not retrain.
- Inputs: CUDA, pretok val cache, both 3K checkpoints. Gate checkpoint is optional.
- Outputs: runs/k4_3k_probe/. Pilot diagnostic from a short 3000-update run.

## `scripts/train_concat_k4_3k.sh`

- Purpose: Train the concat MD K=4 3000-update pilot, then score val and a 128-row train panel.
- Inputs: CUDA, staged public assets, configs/concat_k4_3k.yaml. Seed 0, arm A.
- Outputs: runs/md_concat_k4_3k/A/0/ including checkpoint_last.pt and diagnostics. Short 3000-update pilot.

## `scripts/train_vanilla_k4_3k.sh`

- Purpose: Train the vanilla K=4 3000-update pilot, then score val and a 128-row train panel.
- Inputs: CUDA, staged public assets, configs/vanilla_k4_3k.yaml. Seed 0, arm A.
- Outputs: runs/k4_off_3k/A/0/ including checkpoint_last.pt and diagnostics. Short 3000-update pilot.

## `scripts/wider_k4_3k.sh`

- Purpose: Optional WIDER-style geometry on frozen 3K predicted trajectories. Not a WIDER reproduction.
- Inputs: CUDA, pretok val cache, concat 3K checkpoint. Vanilla checkpoint is optional.
- Outputs: runs/k4_3k_wider/. Pilot diagnostic from a short 3000-update run.

## `smdm/__init__.py`

- Purpose: Vendored SMDM GPT pieces used by the 19M backbone.
- Inputs: Imported by model/backbone.py.
- Outputs: Config and GPT classes.

## `smdm/config.py`

- Purpose: Trimmed SMDM Config. Diff_LLaMA_19M width 384, 8 layers, 6 heads.
- Inputs: No runtime inputs.
- Outputs: A dataclass of architecture sizes.

## `smdm/model.py`

- Purpose: SMDM GPT with eager RMSNorm and RoPE fallbacks. State-dict names match Diff_LLaMA_19M.
- Inputs: Token or embedding inputs and position ids.
- Outputs: Hidden states. LM head is unused by StepJEPA pooling.

## `smdm/rmsnorm.py`

- Purpose: Eager RMSNorm. Official fused kernels are optional.
- Inputs: Hidden states.
- Outputs: Normalized hidden states.

## `smdm/tokenizer.py`

- Purpose: Official TinyLlama tokenizer from assets/tokenizer or a local Hub cache.
- Inputs: Tokenizer directory or hub id.
- Outputs: Token ids. Pad id stays 2, never 32000.

## `smoke.py`

- Purpose: Toy CPU path: tokenize, encode, predict, decode, readout. Not a train run.
- Inputs: Fixture rows and the default config.
- Outputs: runs/toy/record.json and runs/toy/eval.jsonl.

## `tests/test_encode_gather.py`

- Purpose: Encoder-gather check. CPU fixture. Encoder dropout stays off.
- Inputs: CPU fixture.
- Outputs: Pass/fail on stdout.

## `tests/test_equivalence.py`

- Purpose: Fixed-microbatch equivalence: reference graph vs batched graph. CPU, tiny.
- Inputs: Default config and fixture rows.
- Outputs: Pass/fail on stdout.

## `tests/test_halt_ce.py`

- Purpose: Halt, CE mask, M/S_ro, and schedule checks. CPU torch.
- Inputs: Default config.
- Outputs: Pass/fail on stdout.

## `tests/test_host_sync.py`

- Purpose: Host-sync loss and packing rewrites must match the old reductions.
- Inputs: CPU tensors.
- Outputs: Pass/fail on stdout.

## `tests/test_k4_3k_probe.py`

- Purpose: Cheap CPU tests for probes A-E. Fixture rows and synthetic tensors only.
- Inputs: configs/concat_k4_3k.yaml.
- Outputs: Pass/fail on stdout.

## `tests/test_k4_3k_wider.py`

- Purpose: Cheap CPU tests for the WIDER geometry diagnostic. Not a WIDER reproduction.
- Inputs: configs/concat_k4_3k.yaml.
- Outputs: Pass/fail on stdout.

## `tests/test_kv_greedy.py`

- Purpose: KV greedy tokens must match the full-forward canvas decode.
- Inputs: CPU fixture.
- Outputs: Pass/fail on stdout.

## `tests/test_mask_cache.py`

- Purpose: Mask cache must match the reference masks and stay pad-specific.
- Inputs: CPU fixture.
- Outputs: Pass/fail on stdout.

## `tests/test_md_jepa.py`

- Purpose: MD shape checks. Vanilla and MD both keep K x 384 slots.
- Inputs: Concat and off configs.
- Outputs: Pass/fail on stdout.

## `tests/test_md_init.py`

- Purpose: Paired init. Same seed matches vanilla and concat shared heads and RNG.
- Inputs: Default off config and K=4 concat.
- Outputs: Pass/fail on stdout.

## `tests/test_md_verify.py`

- Purpose: Cheap MD concat checks: per-depth LN stats, autograd, vanilla identity.
- Inputs: CPU fixture.
- Outputs: Pass/fail on stdout.

## `tests/test_pad_skip.py`

- Purpose: Pad-skip check. Dropout off. CPU fixture. Not a timing claim.
- Inputs: CPU fixture.
- Outputs: Pass/fail on stdout.

## `tests/test_pure.py`

- Purpose: Interface tests that need neither GPU nor torch.
- Inputs: Fixture rows and the default config.
- Outputs: Pass/fail on stdout.

## `tests/test_shapes.py`

- Purpose: Tensor shape checks. Skips with a blocked message if torch is missing.
- Inputs: Default config.
- Outputs: Pass/fail on stdout.

## `train.py`

- Purpose: Train entry for smoke, optional 10-epoch Arm A, and the 3000-update K=4 pilots.
- Inputs: CLI flags and a YAML config under configs/.
- Outputs: runs/<job>/A/<seed>/ metrics, diagnostics, and checkpoints.

## `training/__init__.py`

- Purpose: Training package.
- Inputs: Imported by train.py.
- Outputs: No files.

## `training/cadence.py`

- Purpose: Which evals run at which epoch. Does not score by itself.
- Inputs: Epoch index and config.
- Outputs: Boolean cadence flags.

## `training/collect.py`

- Purpose: CSV, JSONL, manifest, and summary writers. Missing values stay unavailable.
- Inputs: Metric rows and run metadata.
- Outputs: Files under the run directory.

## `training/epoch_train.py`

- Purpose: Arm A 10-epoch trainer. CUDA only. Included for the full recipe. Not a finished full training run.
- Inputs: Default config, pretok cache, CUDA.
- Outputs: Epoch checkpoints and cadence metrics.

## `training/gpu_smoke.py`

- Purpose: GPU helpers shared with the 3K pilot: assets, batch plan, VRAM, encoder stats.
- Inputs: Config and local weights/tokenizer/parquet.
- Outputs: Asset hashes and smoke diagnostics.

## `training/losses.py`

- Purpose: StepJEPA losses: JEPA, SIGReg, reconstruction, decode, halt, answer, CoT.
- Inputs: Predictions, gold slots, and config weights.
- Outputs: Scalar losses. MD halves are logs; live JEPA stays 384-d.

## `training/losses_reference.py`

- Purpose: Reference loss reductions for equivalence tests.
- Inputs: Same tensors as training/losses.py.
- Outputs: Reference scalar losses.

## `training/md_gate.py`

- Purpose: Optional 50-update concat K=4 GPU gate. Not the published default path.
- Inputs: configs/concat_k4_gate.yaml and CUDA.
- Outputs: Gate checkpoint and shape logs.

## `training/md_probe.py`

- Purpose: Start-of-job encoder activation stats for concat and vanilla K=4.
- Inputs: A freshly built model and one batch.
- Outputs: activation_stats.json.

## `training/metrics.py`

- Purpose: GSM8k exact numeric match and format checks. Last-number contract.
- Inputs: Predicted text and gold answer.
- Outputs: Hit flags and extracted numbers.

## `training/pilot_train.py`

- Purpose: Capped Arm A K=4 pilot on production ramps. 3000 updates. Short 3000-update pilot, not a finished full training run.
- Inputs: Job config, seed, pretok cache, CUDA.
- Outputs: checkpoint_last.pt, train_metrics.csv, val and train-eval diagnostics.

## `training/precision.py`

- Purpose: Precision helpers. Published pilots stay float32.
- Inputs: Config runtime.precision.
- Outputs: Autocast context and optimizer kwargs.

## `training/schedule.py`

- Purpose: Optimizer-step counts for the 19M GSM8k recipe. Does not train.
- Inputs: Config and live pretok row count.
- Outputs: Warmup, ramp, and epoch update counts.

## `training/trainer.py`

- Purpose: Shared train helpers: seed, model build, param groups, tiny CPU smoke.
- Inputs: Config, records, arm, seed.
- Outputs: A StepJEPA model and optional smoke metrics.
