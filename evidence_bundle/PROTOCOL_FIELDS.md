# Recorded protocol fields

Appendix C defines shared protocols; Appendix E places each study's recorded
protocol and coverage alongside its results.

## Model and environment

Checkpoint name, training run, selected update, EMA/model branch, initialization
base, model architecture, runtime configuration, case-bank namespace and seed/class
pairs, device allocation, GPU model when recorded, software versions, numeric mode,
and occupancy observations.

## Training

Dataset/subset selection, preprocessing, global batch size, optimizer, learning
rate, weight decay, horizon loss weights, maximum/selected update, selection rule,
EMA decay, numeric precision, gradient clipping, random seed, adapter placement,
and coarse-rollout/teacher detachment.

## Runtime

Strict verification mode, draft horizon, shared causal noise, terminal-coarse
omission, chain checks, coarse-head count, packed rerun batch size, merged adapters,
context-cache use, world size, and per-rank verification work.
