# RELOAD camera-ready data supplement

This archive accompanies Tables 1–5 and the specific appendix checks below. All measurements come from the completed runs. This folder contains the statistical supplement. See [the main repository](../README.md) for code and checkpoint instructions.

## Recomputing the summaries

With Python 3.10 or later and NumPy available, change to this directory and run `python verify.py`. It checks the file sizes and SHA-256 values in `MANIFEST_SHA256.csv`, verifies pairing, and prints JSON. The optional shell redirection `python verify.py > results.json` saves the output. The script runs on CPU and never contacts a server. The outer manifest excludes itself.

The two timing columns use the ratio of the means. Values in three-element lists are the estimate, lower bound and upper bound of a two-sided paired percentile interval at 95%. Time is in seconds per batch. A batch of one corresponds to one request. AL is the mean of per-case strict accepted lengths. Pooled acceptance divides total accepted proposals by total proposals. GPU seconds count time on active ranks, including waits. They do not measure FLOPs or energy.

## Table and record map

| Location | File under records/ | Sampling and use |
|---|---|---|
| Tables 1 and 13 | T1.jsonl | 256 locked cases × 3 methods. Sort by sample index and pair by seed and class. Python random seed 20260831, 50,000 paired resamples. |
| Table 2 | T2_dedicated.jsonl | 128 pairs per schedule, 250 and 1,000 steps. Early Stage I 84,056 with a newly trained 7,000-update adapter. Eight active A100s for each method. No external process observed on the eight devices for any included shard. |
| Appendix C.3 | T2_shared.jsonl | Same case IDs and models. Separate run with competing processes. The monitor recorded contention for every shard. The ratios are descriptive because external load varied. These rows are excluded from Table 2. |
| Tables 3 and 18 | T3.jsonl | Seven single-GPU configurations on 256 cases. The four Table 3 arms are dflash180_anchor_onepass, dflash180_serial_frozen_rerun, dflash180_packed_frozen_rerun and reload_r8_role7000_ema. |
| Tables 4 and 5 | T4.jsonl | Full 180,120-update base with Main Role-LoRA at update 7,000. Each method uses 256 images per setting. Both tables use the same paired measurements. |
| Appendix E.8.6 | single_gpu.jsonl | Separate timing records for 5,000 images per method and schedule. Each row uses one image. These times do not enter the paired eight-rank comparisons. |

Records preserve the values of the selected fields. Files omit machine paths, per-device traces and identifiers for unrelated processes. For Table 2, `external_process_observed` is the Boolean presence of external process identifiers in the recorded run. The final-latent hashes in Tables 1 and 3 are retained where recorded. The earlier Table 1 evidence export omitted that field.

The first 128 of the 256 cases in `protocol/cases_T2_T4.json` were timed again for Table 2. Never pool these two campaigns. For each schedule and batch size in Tables 2 and 4, order the pairs by image IDs. Use NumPy default_rng with seed 20261107 for 20,000 resamples of whole pairs. At larger batch sizes each sampled pair contains a complete batch. The 180,120-update strict FREE EMA is the common baseline. The label reload_role7000 identifies different adapters in the early and full campaigns.

## Costs, parameters and identity

- `protocol/training.json` summarizes recovered process windows for the Table 9 and 10 estimates. Base costs assume four GPUs and extrapolate the missing updates at each run’s observed weighted rate. Stage I has 36,304,272 total and 30,832,256 trainable parameters. The Stage II training object includes both branches. The adapter adds 267,264 trainable parameters at rank eight. The full run trained to update 8,000 and used the EMA from 7,000 for the main comparison.
- `protocol/early_budget.json` retains the reported early cost inputs. The conservative estimate includes 1,194 updates beyond the checkpoint. The interpolation uses its position in the first resumed window. Both estimates include interrupted adapter attempts. Selection, evaluation, migration and unrecorded overhead are outside the training comparison. The recorded RELOAD selection time is separate. FREE selection time is unknown.
- `protocol/checkpoints.json` identifies verified weights and the later sweep in Table 23(c). The historical sweep file uses the internal variant label uniform. Its update-7,000 digest matches Main Role-LoRA. The separate uniform-weighting row of Table 23(b) uses update 1,000. For Table 21, the two additional seed runs used the internal label full for their conditioning-only checkpoints. This label has a different meaning in the four-arm comparison in Table 20.
- `protocol/source_digests.json` identifies source files used to construct selected-field exports. Its hashes refer to the source files before export. The package manifest refers to the exported files. The checkpoint hashes here describe the original training files. Use [WEIGHTS_MANIFEST.json](../WEIGHTS_MANIFEST.json) to validate the smaller EMA exports.


## Round times and paired results in Section 4.5

The four entries of T5 correspond to the four rows of Table 4. We group records by schedule and batch size, then pair the two speculative methods by the ordered list of image IDs. The runs have 256 pairs at batch size one, 128 at batch size two and 64 at batch size four. All eight ranks are active for each speculative method. The two methods use the same batch size and schedule in each comparison.

The script divides total sampler milliseconds by total speculative rounds for each method. Multiplying this figure by mean rounds per batch recovers the mean batch latency in milliseconds. The percentage saved is 100 times one minus the ratio of mean RELOAD time to mean strict FREE time. All calculations use unrounded timings. The output reports counts of pairs where RELOAD was faster, had lower strict AL, or met both conditions. Each count uses strict inequalities. At larger batch sizes, the unit is one paired batch. These measurements are from the supplementary A100 host, separate from the primary timing campaign in Table 1.
