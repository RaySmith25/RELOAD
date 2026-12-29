# Table 21: adaptation across training seeds

This group adds Role-LoRA and conditioning-only training seeds 20260925 and
20260926 to the original seed 20260818. The original two methods' case rows are
reused from `../matched_adaptation/final128.json`, not duplicated here.

## Contents and verification

Each new method/seed directory contains its original anonymized training recipe,
protocol, eight 64-case checkpoint-selection results, selected-checkpoint record,
and 128-case final evaluation. `seed_extension_audit.json` retains recorded
per-seed comparisons, resource-validity flags and the three-seed summary.

From the evidence-bundle root, run:

```bash
python seed_extension.py
python -m unittest discover -s . -p test_seed_extension.py
```

The first command checks all 32 new selection results and four new final results,
reuses the original pair, and prints Table 21 statistics. It checks paired case
identities, selection/test separation, runtime gates, selected steps, saved means,
and the recorded per-seed intervals. It uses NumPy only and writes no files.
The same check is included in `verify_evidence.py`.

## Protocol and model identities

- Same Stage-I base EMA, frozen coarse drafter, learning rate 0.0001, effective
  batch 16, accumulation 16, weighted eight-position loss, EMA decay 0.99 and
  8,000-update maximum. The training seed also determines subset selection.
- Each new run selects the highest-AL EMA checkpoint on the same 64 selection
  cases from updates 200, 250, 500, 1000, 2000, 4000, 7000 and 8000. Ties prefer
  the earlier update. These cases are disjoint from the 128 test cases.
- Selected steps (Role-LoRA / conditioning-only): 7000/200 for seed 20260818,
  200/4000 for 20260925, and 8000/250 for 20260926.
- All three training seeds use the **same 128 test seed-class pairs**. They are
  three training replicates, not 384 independent test cases. Evaluation uses
  one GPU, B=1, H=8, CFG=1.5 and the unchanged strict sample-level verifier.
- In the two new conditioning-only result files, the method label `full` is an
  architecture-loader alias. It denotes conditioning-only tuning, not full
  fine-tuning. These models update context projection and block AdaLN parameters.
- Seed 20260818 uses Follow-up Rank8, not Primary Role7000. The other two seeds
  are newly trained models selected independently. No additional full-fine-tuning
  seeds or learning-rate sweep are included.

The paired bootstrap uses 10,000 resamples with `numpy.random.default_rng(20260925)`
and pointwise 2.5/97.5 percentiles, conditional on each selected checkpoint.
Table 20 keeps its original bootstrap seed 20260906. Table 21 recomputes all three
seeds with the extension's seed, explaining the slight difference between the
two tables' intervals for the reused pair. The three-seed average is descriptive;
the script also reproduces the recorded sample standard deviations across seeds.

## Reading the result

Mean AL is 4.802456 for Role-LoRA versus 4.770986 for conditioning-only, a
difference of 0.031471 (0.6596%). Mean logical target forwards are 313.7630 and
315.1953. All three AL point differences are positive and every per-seed paired
95% interval includes zero. Trainable parameters are 267,264 and 14,605,056,
respectively. These observations support parameter-efficient adaptation;
they do not establish equivalence or statistically significant superiority.

Original elapsed-time observations are retained, but no cross-device speed
comparison is reported. The seed-20260925 LoRA evaluation had external GPU
interference; all four new training-cost validity flags are false. These timers
are excluded from the manuscript's speed and training-cost claims. Table 20's
original matched-device sampling timing remains a separate comparison.

No weights, images, optimizer states, or new GPU validation are added by this
export. The YAML files document the measured recipes; anonymized path placeholders
are not directly runnable locations. This bundle supports statistics and selection
checks from retained records, not regeneration of these supplementary models.
