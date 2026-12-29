# RELOAD supplementary evidence

This archive accompanies *RELOAD: Packed Future-State Re-encoding for Low-Latency Exact Speculative Diffusion*. It contains measured records, available configurations and provenance, and a CPU-only verification entry point. The manuscript contains the proofs and detailed experimental protocols in Appendices A–E.

## Start here

1. Consult `EVIDENCE_MAP.md` for the connection between paper tables/figures and records.
2. With Python 3.10+ and NumPy installed, run `python verify_evidence.py` from this directory. It checks that the listed files are present, recomputes the primary timing means and all four primary paired intervals, component means, shared-noise results and matched-adaptation means/intervals (Tables 20–21), verifies all 32 new checkpoint-selection records, and checks the saved full-trajectory cache-audit results.
3. Other archived studies are indexed for inspection; the verification entry point does not independently reimplement every analysis in the paper.

The verification script neither runs a model nor downloads data. It prints its checks and does not modify the evidence. Installing the CPU dependency, if needed: `python -m pip install -r requirements-analysis.txt`.

`primary_bootstrap.py` preserves the original primary analysis: sample-index order,
Python `random.Random(20260831)`, 50,000 paired resamples, and linear percentile
interpolation. Run `python -m unittest discover -s . -p test_primary_bootstrap.py`
for its lightweight regression tests. The matched-adaptation intervals use that
study's separate NumPy protocol. `python seed_extension.py` prints the three-seed
comparison in Table 21, using its original NumPy bootstrap seed 20260925.
Run `python -m unittest discover -s . -p test_seed_extension.py` for the added
case-pairing, checkpoint-selection and statistical helper tests. Protocol and
file details are in `evidence/adaptation_seeds/README.md`.

## Experimental identities

| Artifact | Configuration | Use |
| --- | --- | --- |
| Target DiT-XL/2 | Official ImageNet-256 checkpoint | Designated target sampler |
| Stage-I base EMA | Step 180120 | Coarse drafter and frozen rerun |
| Primary Role7000 | Rank 8, step 7000 EMA, primary training run | Main latency, primary components and source-input study |
| Strict FREE EMA | Step 180120, separate autoregressive training run | Locally reproduced baseline |
| Follow-up Rank8 | Rank 8, step 7000 EMA, follow-up training run | Follow-up mechanism and matched-adaptation studies |

Primary Role7000 and Follow-up Rank8 are different checkpoints. Identical rank and update count do not make them the same model. The placement study also uses its own all-six reference. Do not pool overlapping banks or combine absolute times from different campaigns. Appendix C gives the common protocol and checkpoint map; Appendix E places each study's protocol beside its results.

## Measurement conventions

- Speedup is a ratio of mean sampler times within the same campaign, not the mean of per-case speedups.
- Mean accepted length (AL), pooled acceptance and mean per-case acceptance are different quantities. Follow the definition for the corresponding table.
- Target forwards are logical invocations; active/allocated GPU-seconds are wall-time products, not FLOPs or energy.
- The seven-method Final128 records retain their original timers for provenance, but those timers are excluded from paper comparisons because of GPU interference. Noise/placement follow-up times and online-policy timers have the narrower roles stated in the paper.
- Quality results use generated target samples as reference. The archive does not supply an official real-ImageNet-reference FID measurement.
- Table 20's original four-condition study uses one training seed and one learning rate. Table 21 extends Role-LoRA and conditioning-only to three training seeds at that learning rate, reusing the same 128 test cases. All per-seed AL intervals include zero. New cross-device sampling times and shared-GPU training costs are excluded; their original observations and validity flags remain available.

## Export and integrity

These files document completed runs. Identifying paths, device and process metadata have been removed or replaced with neutral labels. Measurements, case order, experimental configurations, and timing-validity flags are preserved. Personal directory prefixes, user/host identifiers, device UUIDs and contact strings are replaced in string-valued metadata and paths. File-identity bookkeeping is omitted from this export. `FILES.csv` lists the included files and their sizes.

Raw inputs are not changed by packaging. Incomplete run fragments, duplicate controller/progress files, private transfer logs, manuscript revision notes and experiments no longer cited by the current manuscript are not included. This filtering follows manuscript relevance and completion status, not a new result-selection procedure. Selected studies retain all their archived methods, including negative results and invalid-timing flags.

## Reproduction boundary

This is an **evidence and analysis archive**, not a complete GPU training/sampling software release. Model binaries, ImageNet images, generated image banks and a pinned end-to-end software environment are not included in this evidence-only archive. Configurations containing anonymized location placeholders document the original settings and are not launch-ready commands. See the [repository root](../README.md) for executable training and sampling code.

Re-running image generation or feature-extractor quality metrics additionally requires the correct model weights, the relevant image/feature banks, the full sampler/trainer implementation, its dependencies and the applicable data/model permissions. The CPU checks reproduce statistics from archived outputs; they do not regenerate those outputs or independently prove distributional exactness.

For training cost, the included original Stage-II log supports the measured 8,000-update loop cost. It does not establish full Stage-I GPU-hours, checkpoint-selection cost, or a total development budget. The Stage-I configuration snapshots retain their initial/resume scopes.

## Third-party assets

No ImageNet images, pretrained model binaries or third-party source tree are redistributed here. Their original access conditions and licenses continue to apply. This archive does not assign a new blanket license to underlying datasets or models.
