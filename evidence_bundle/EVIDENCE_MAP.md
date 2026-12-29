# Paper-to-evidence map

The page references follow the camera-ready manuscript. Group names refer to folders in [evidence](evidence/). JSONL and protocol files are in [camera_ready](../camera_ready/README.md). Table 23 has three panels. Some studies have records only. The [reproduction guide](../docs/REPRODUCING.md) describes executable coverage.

| Table | PDF page | Source label | Exported evidence group |
| --- | --- | --- | --- |
| 1 | 6 | `tab:main_results` | `T1.jsonl` and `primary_latency` |
| 2 | 7 | `tab:budget_matched` | `T2_dedicated.jsonl` and `protocol/early_budget.json` |
| 3 | 8 | `tab:core_components` | `T3.jsonl` and `core_components` |
| 4 | 9 | `tab:supp_schedule_batch` | `T4.jsonl` |
| 5 | 10 | `tab:round_breakdown` | `T4.jsonl` paired decomposition |
| 6 | 17 | `tab:adapter_count` | See the derivation or guide in the paper |
| 7 | 19 | `tab:experiment_evidence_map` | See the derivation or guide in the paper |
| 8 | 20 | `tab:training_recipe` | `training` |
| 9 | 21 | `tab:training_cost_estimates` | `protocol/early_budget.json`, `training` and paper cost estimates |
| 10 | 22 | `tab:training_runtime_windows` | Paper runtime windows and `protocol/early_budget.json` |
| 11 | 23 | `tab:timing_campaigns` | `primary_latency`, `verification_allocation` and supplementary records |
| 12 | 24 | `tab:supp_timing_protocol` | `protocol/cases_T2_T4.json`, `T2_dedicated.jsonl`, `T2_shared.jsonl` and `T4.jsonl` |
| 13 | 28 | `tab:primary_resources` | `T1.jsonl` and `primary_latency` |
| 14 | 28 | `tab:free_reproduction_validation` | `baseline_validation`; `primary_latency` |
| 15 | 29 | `tab:training_free_score_reuse` | `training_free` |
| 16 | 30 | `tab:diagnostic_exact` | `source_diagnostic_adapted`; `source_diagnostic_frozen` |
| 17 | 30 | `tab:sep08_cache` | `horizon_systems_cache` |
| 18 | 31 | `tab:core_ablation_exact` | `core_components` |
| 19 | 31 | `tab:role_holdout` | `adapter_holdout` |
| 20 | 32 | `tab:matched_role_adaptation` | `matched_adaptation` |
| 21 | 32 | `tab:role_adaptation_seeds` | `adaptation_seeds`; reused pair in `matched_adaptation` |
| 22 | 33 | `tab:sep15_final128` | `rank_objective` |
| 23 | 34 | `tab:planned_rank_capacity` | `rank_objective`; `mechanism_followups` |
| 23 | 34 | `tab:planned_objective` | `rank_objective`; `mechanism_followups` |
| 23 | 34 | `tab:sep15_checkpoint_sweep` | `rank_objective`; `mechanism_followups` |
| 24 | 34 | `tab:planned_placement` | `mechanism_followups` |
| 25 | 35 | `tab:sep15_noise_modes` | `mechanism_followups` |
| 26 | 36 | `tab:sep08_horizon_selection` | `horizon_systems_cache` |
| 27 | 36 | `tab:sep08_horizon_final` | `horizon_systems_cache` |
| 28 | 36 | `tab:sep08_packing` | `horizon_systems_cache` |
| 29 | 37 | `tab:scaling_exact` | `verification_allocation` |
| 30 | 37 | `tab:sep08_cfg` | `horizon_systems_cache` |
| 31 | 37 | `tab:sep15_cfg_channels` | `mechanism_followups` |
| 32 | 38 | `tab:sep08_hosts` | `horizon_systems_cache` |
| 33 | 38 | `tab:sep08_isolated_memory` | `horizon_systems_cache` |
| 34 | 39 | `tab:sep14_checkpoints` | `checkpoint_online_replay` |
| 35 | 39 | `tab:sep14_adaptive` | `checkpoint_online_replay` |
| 36 | 39 | `tab:sep14_adaptive_intervals` | `checkpoint_online_replay` |
| 37 | 40 | `tab:supp_round_cost` | `T4.jsonl` |
| 38 | 40 | `tab:u0_audit` | `implementation_checks` |
| 39 | 41 | `tab:sep08_extended_audit` | `horizon_systems_cache` |
| 40 | 41 | `tab:sep14_cfg_audit` | `density_audit` |
| 41 | 42 | `tab:sep14_replay_audit` | `checkpoint_online_replay` |
| 42 | 43 | `tab:quality_50k_relative` | `mechanism_followups` |
| 43 | 44 | `tab:quality_10k_relative` | `quality_10k` |

Figure 1 illustrates the method. Figure 2 uses the adapted source-input diagnostic. Figure 3 uses `mechanism_followups/noise_mode_final128.json`. The cache audit uses `cache_fulltrajectory/summary.json`. The Stage II log is `training/stage_ii_primary.log`.

## Files by group


### primary_latency

- `evidence/primary_latency/RUN_MANIFEST.json`
- `evidence/primary_latency/summary.json`
- `evidence/primary_latency/u2_g8_paper_three_strict256.json`

### primary_latency/config

- `evidence/primary_latency/config/u2_h8_locked256_bank_aug26.json`
- `evidence/primary_latency/config/u2_h8_methods_aug26.yaml`

### core_components

- `evidence/core_components/shard_0.json`
- `evidence/core_components/shard_1.json`
- `evidence/core_components/shard_2.json`
- `evidence/core_components/shard_3.json`
- `evidence/core_components/shard_4.json`
- `evidence/core_components/shard_5.json`
- `evidence/core_components/shard_6.json`
- `evidence/core_components/shard_7.json`
- `evidence/core_components/summary.json`

### source_diagnostic_adapted

- `evidence/source_diagnostic_adapted/shard_0.json`
- `evidence/source_diagnostic_adapted/shard_1.json`
- `evidence/source_diagnostic_adapted/shard_2.json`
- `evidence/source_diagnostic_adapted/shard_3.json`
- `evidence/source_diagnostic_adapted/shard_4.json`
- `evidence/source_diagnostic_adapted/shard_5.json`
- `evidence/source_diagnostic_adapted/shard_6.json`
- `evidence/source_diagnostic_adapted/shard_7.json`
- `evidence/source_diagnostic_adapted/u1_b012_dflash180_1024_summary.json`

### source_diagnostic_frozen

- `evidence/source_diagnostic_frozen/shard_0.json`
- `evidence/source_diagnostic_frozen/shard_1.json`
- `evidence/source_diagnostic_frozen/shard_2.json`
- `evidence/source_diagnostic_frozen/shard_3.json`
- `evidence/source_diagnostic_frozen/shard_4.json`
- `evidence/source_diagnostic_frozen/shard_5.json`
- `evidence/source_diagnostic_frozen/shard_6.json`
- `evidence/source_diagnostic_frozen/shard_7.json`
- `evidence/source_diagnostic_frozen/u1_plain_b012_dflash180_1024_summary.json`

### verification_allocation

- `evidence/verification_allocation/summary.json`
- `evidence/verification_allocation/u3_execution_graph_gate.json`
- `evidence/verification_allocation/u3_h8_g1_strict32.json`
- `evidence/verification_allocation/u3_h8_g2_strict32.json`
- `evidence/verification_allocation/u3_h8_g4_strict32.json`
- `evidence/verification_allocation/u3_h8_g8_strict32.json`

### adapter_holdout

- `evidence/adapter_holdout/role_lora7000_vs_frozen_h8_final64.json`
- `evidence/adapter_holdout/role_lora7000_vs_frozen_h8_final64_summary.json`

### baseline_validation

- `evidence/baseline_validation/strict64_free180_target_summary.json`

### implementation_checks

- `evidence/implementation_checks/u0_graph_production_h8_100cases_aug26.json`
- `evidence/implementation_checks/u0_graph_production_role7000_dflash180_h8_omitfixed_100cases_aug26.json`
- `evidence/implementation_checks/u0_graph_fp32strict_h8_100cases_aug26.json`
- `evidence/implementation_checks/u0_graph_fp32_strict_role7000_dflash180_h8_omitfixed_100cases_aug26.json`
- `evidence/implementation_checks/u0_reflection_coupling_100k_aug26.json`

### horizon_systems_cache

- `evidence/horizon_systems_cache/node-1/cache_input_sensitivity_g1/cache.json`
- `evidence/horizon_systems_cache/node-1/cache_input_sensitivity_g1/resource_validity.json`
- `evidence/horizon_systems_cache/node-1/cross_host_matched_g4/cross_host32.json`
- `evidence/horizon_systems_cache/node-1/cross_host_matched_g4/resource_validity.json`
- `evidence/horizon_systems_cache/node-1/extended_causal_numeric_g1/causal.json`
- `evidence/horizon_systems_cache/node-1/extended_causal_numeric_g1/resource_validity.json`
- `evidence/horizon_systems_cache/node-2/cfg_three_methods_g4/cfg1.0.json`
- `evidence/horizon_systems_cache/node-2/cfg_three_methods_g4/cfg1.5.json`
- `evidence/horizon_systems_cache/node-2/cfg_three_methods_g4/cfg3.0.json`
- `evidence/horizon_systems_cache/node-2/cfg_three_methods_g4/resource_validity.json`
- `evidence/horizon_systems_cache/node-2/cross_host_matched_g4/cross_host32.json`
- `evidence/horizon_systems_cache/node-2/cross_host_matched_g4/resource_validity.json`
- `evidence/horizon_systems_cache/node-2/fair_horizon_g4/final192.json`
- `evidence/horizon_systems_cache/node-2/fair_horizon_g4/resource_validity.json`
- `evidence/horizon_systems_cache/node-2/fair_horizon_g4/selected_horizons.json`
- `evidence/horizon_systems_cache/node-2/fair_horizon_g4/selection64.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/free_h16_isolated30.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/free_h4_isolated30.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/free_h8_isolated30.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/reload_h16_isolated30.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/reload_h4_isolated30.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/reload_h8_isolated30.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/resource_validity.json`
- `evidence/horizon_systems_cache/node-2/isolated_memory_profile_g4/target_h8_isolated30.json`
- `evidence/horizon_systems_cache/node-2/packing_microbenchmark_g1/packing.json`
- `evidence/horizon_systems_cache/node-2/packing_microbenchmark_g1/resource_validity.json`

### checkpoint_online_replay

- `evidence/checkpoint_online_replay/adaptive_free.json`
- `evidence/checkpoint_online_replay/adaptive_reload.json`
- `evidence/checkpoint_online_replay/checkpoint0.json`
- `evidence/checkpoint_online_replay/checkpoint1.json`
- `evidence/checkpoint_online_replay/manuscript_summary.json`
- `evidence/checkpoint_online_replay/robustness.json`

### density_audit

- `evidence/density_audit/done.json`
- `evidence/density_audit/inventory.json`
- `evidence/density_audit/provenance.json`
- `evidence/density_audit/summary.json`
- `evidence/density_audit/weight_metadata.json`

### rank_objective

- `evidence/rank_objective/final128.json`
- `evidence/rank_objective/selection/packed_free.json`
- `evidence/rank_objective/selection/rank16.json`
- `evidence/rank_objective/selection/rank4.json`
- `evidence/rank_objective/selection/reversed.json`
- `evidence/rank_objective/selection/uniform.json`
- `evidence/rank_objective/shard0.json`
- `evidence/rank_objective/shard1.json`

### mechanism_followups

- `evidence/mechanism_followups/cfg_channels_final128.json`
- `evidence/mechanism_followups/matched_rank8.json`
- `evidence/mechanism_followups/noise_mode_final128.json`
- `evidence/mechanism_followups/placement_final128.json`
- `evidence/mechanism_followups/reload_vs_target_50k_metrics.json`
- `evidence/mechanism_followups/reload_vs_target_50k_precision_recall.json`
- `evidence/mechanism_followups/target_even_vs_odd_25k_metrics.json`
- `evidence/mechanism_followups/u4_quality_locked50k_bank_aug26.json`
- `evidence/mechanism_followups/without_attention.json`
- `evidence/mechanism_followups/without_conditioning.json`
- `evidence/mechanism_followups/without_mlp.json`

### training_free

- `evidence/training_free/audit.json`
- `evidence/training_free/result.json`
- `evidence/training_free/summary.json`

### quality_10k

- `evidence/quality_10k/metrics.json`
- `evidence/quality_10k/selection.json`
- `evidence/quality_10k/u4_quality_locked30k_prefix_sep02.json`

### cache_fulltrajectory

- `evidence/cache_fulltrajectory/summary.json`

### matched_adaptation

- `evidence/matched_adaptation/final128.json`
- `evidence/matched_adaptation/final128_audit.json`
- `evidence/matched_adaptation/final128.protocol.json`
- `evidence/matched_adaptation/trainable_manifest.json`
- `evidence/matched_adaptation/checkpoint_audit.json`
- `evidence/matched_adaptation/selection_results.json`
- `evidence/matched_adaptation/selection_conditioning_200.json`
- `evidence/matched_adaptation/selection_conditioning_250.json`
- `evidence/matched_adaptation/selection_conditioning_500.json`
- `evidence/matched_adaptation/selection_conditioning_1000.json`
- `evidence/matched_adaptation/selection_conditioning_2000.json`
- `evidence/matched_adaptation/selection_conditioning_4000.json`
- `evidence/matched_adaptation/selection_conditioning_7000.json`
- `evidence/matched_adaptation/selection_conditioning_8000.json`

### training

- `configs/conditioning_only.yaml`
- `configs/train_parallel_dflash_weighted8_bf16.yaml`
- `configs/train_parallel_dflash_weighted8_bf16_resume180k.yaml`
- `configs/train_role_fullparam_dflash180120_effect_full8000_air_sep06.yaml`
- `configs/train_role_lora_matched_full8000_sep06.yaml`
- `configs/stage_ii_primary.yaml`
- `evidence/training/stage_ii_primary.log`

### documentation

- `PROTOCOL_FIELDS.md`

### adaptation_seeds
- `evidence/adaptation_seeds/README.md`: Table 21 protocol, selection rule, file map and timing exclusions.
- Four new final evaluations, 32 selection results, four training recipes, four selected-checkpoint records, four run protocols and the recorded seed-extension audit.
- Reused seed 20260818: `evidence/matched_adaptation/final128.json` (LoRA and conditioning rows).
- `seed_extension.py` recomputes all per-seed and three-seed AL/call statistics from case rows.

## Limits

The quality records omit image and feature banks. Training costs include estimates. Only the eight conditioning-only candidate records survive in the matched-adaptation bundle alongside the final run, audit and selected checkpoint identities.
