# Decisions, deviations, assumptions, impact

This page records choices that a reader needs in order to judge the pilot. Hidden recipe changes are not used.

## Scope

| Item | Decision | Impact |
| --- | --- | --- |
| Publication unit | 3K-update K=4 pilot, seed 0, arm A | Early-clock snapshot. Not a finished seed. |
| Full recipe scores | Not run | Published paper GSM8k 19M numbers are citations, not results of this tree. |
| Default recipe | `configs/default.yaml` stays K=2, MD off | Job configs change only K and `md.mode`. |
| License | MIT | See `LICENSE`. |
| Result Hub repos | Public pilot artifacts | Checkpoints and diagnostics live on the Hub datasets linked from `README.md`. This tree ships tables and plots. |

## Fairness

Vanilla K=4 and concat K=4 share data, seed, batch, precision, ramps, pretok IDs, val IDs, and the 128-row train-eval panel rule. Concat adds `md_fuse` (73,728 trainable parameters). Init hashes therefore differ. Cross-job JEPA levels are different objects: vanilla taps last-layer 384-d LN; concat fuses squeezed `[3, 8]` halves.

## Recipe deviations from a silent paper-table copy

These were already in the working recipe. They are listed so they stay visible.

| ID | Choice | Kind | Impact |
| --- | --- | --- | --- |
| K | Pilot jobs use K=4. Paper default is K=2. | Decision | Tests the bandwidth knob named in StepJEPA §4.4. Not the paper-table K. |
| MD concat | Layers `[3, 8]`, shared `Linear(384, 192)`, concat back to 384 | Decision | Matched slot width. Intermediate tap is a depth-fraction map, not a paper index. |
| Live pretok clock | 385246 rows, 3009 updates/epoch, 30090 total | Live count | Paper yaml split would be 3012 / 30120. `p_ro` ramp ends at 15045, not 15060. |
| `p_ro` | Peak 0.35, ramp over first 50% of the live clock | Decision | At step 3000, `p_ro` is still ~0.07. |
| Weight decay / warmup | 0.1 and 900 | Decision | Appendix tables print the pairs 0.1/0.01 and 900/234. This recipe keeps 0.1 and 900. |
| `M`, `S_ro` | 2 and 3 | Decision | The main paper score table does not specify these. |
| Pad id | 2 | Assumption | Tokenizer pad is unset. Id 32000 is forbidden. |
| `add_bos` | false | Assumption | Matches the live tokenizer path. |
| LoRA dropout | 0.1 | Assumption | |
| Halt | Learned `p_done > 0.5`, `T_max=16` | Assumption retained | Gold length trains halt only. |
| Numeric extract | Last number, exact match | Assumption retained | |
| Precision | float32 | Decision | bf16 is wired and unused. |
| Length bucket | false | Decision | Shuffle, then chunk. |
| Schema host | `whynlp/gsm8k-aug` | Assumption | Public parquet with `question`, `steps`, `answer`. |

## Assumptions that affect reading

- One shared SMDM GPT serves encoder, predictor, decoder, and readout.
- Encoder dropout stays off.
- SIGReg is computed on the physical microbatch of 32.
- Intermediate layer 3 is the residual before `ln_f`. Layer 8 stays after `ln_f`.
- Geometry diagnostic uses predicted JEPA slots after K-flatten, not LM hidden states. Paper WIDER ranks are not targets.
- Probe C is inference-time sensitivity of a frozen model. It is not the MD-JEPA paper’s separately trained duplicate-final control.
- Probe D reports diagnostic half-gradients. Live training still backprops one 384-d JEPA MSE.
- NMSE near 1 means the predictor is no better than the target mean. It is not accuracy.

## What this package omits

Omitted on purpose. Science of the 3K comparison is unchanged.

| Omitted | Why |
| --- | --- |
| Working-tree runs, caches, profiler traces | Dirty operational tree. |
| Cloud launch scripts and host identifiers | Not part of the science protocol. |
| Arms B, C, DirectAnswer as published jobs | Code paths remain. The pilot jobs are arm A only. |
| 10-epoch `--epochs 10` as the default command | Code remains. Full seeds were not run. |
| 50-update gate as a required step | Optional bring-up. Listed because probe D can read it. |
| `duplicate_final` train | Probe C uses a frozen concat checkpoint only. |
| WIDER training loss | Geometry diagnostic only. |

## Packaging changes versus the working tree

These affect paths and checks, not the train loss.

- Configs moved to `configs/`. Default file is `configs/default.yaml`.
- Probe default checkpoints now follow the train output dirs.
- Probe `--check` no longer requires a private pretok sidecar or the optional gate file.
- Checkpoint SHA pins from the published snapshot are recorded. A newly trained checkpoint may differ; public weight, tokenizer, parquet, and pretok jsonl pins still fail closed.
- Geometry identity compares halt/EM to the published snapshot only when the checkpoint SHA matches that snapshot.
- CPU `--check` and shape tests can run before the pretok cache and official tokenizer exist. Dummy tokenizer skips the mixed-length pad assertion.
- `training/trainer.py` smoke logging keeps a row list separate from the per-step scalar dict. The working tree reuses one name and breaks `logged.append`.

## Open items

- Full 10-epoch seeds not run.
- Three seeds not run.
