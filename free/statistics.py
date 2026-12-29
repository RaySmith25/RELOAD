from __future__ import annotations

from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Any


@dataclass
class RoundStatistics:
    round_id: int
    current_timestep: int
    proposed_length: int
    accepted_length: int
    first_rejection_position: int | None
    target_time_s: float = 0.0
    draft_time_s: float = 0.0
    parallel_base_time_s: float = 0.0
    coarse_rollout_time_s: float = 0.0
    verification_time_s: float = 0.0
    coupling_time_s: float = 0.0
    scheduler_time_s: float = 0.0
    position_acceptance_fraction: list[float] = field(default_factory=list)
    position_log_acceptance_mean: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SamplingStatistics:
    rounds: list[RoundStatistics] = field(default_factory=list)
    target_forwards: int = 0
    drafter_forwards: int = 0
    drafter_backbone_samples: int = 0
    drafter_head_predictions: int = 0

    @property
    def average_accepted_length(self) -> float:
        return mean([r.accepted_length for r in self.rounds]) if self.rounds else 0.0

    @property
    def average_proposed_length(self) -> float:
        proposed = [r.proposed_length for r in self.rounds if r.proposed_length]
        return mean(proposed) if proposed else 0.0

    @property
    def position_metrics(self) -> list[dict[str, float | int]]:
        max_positions = max(
            (len(item.position_acceptance_fraction) for item in self.rounds), default=0
        )
        metrics: list[dict[str, float | int]] = []
        speculative_rounds = [item for item in self.rounds if item.proposed_length]
        for position in range(max_positions):
            attempted = [
                item.position_acceptance_fraction[position]
                for item in speculative_rounds
                if len(item.position_acceptance_fraction) > position
            ]
            log_probabilities = [
                item.position_log_acceptance_mean[position]
                for item in speculative_rounds
                if len(item.position_log_acceptance_mean) > position
            ]
            eligible_rounds = sum(item.proposed_length > position for item in speculative_rounds)
            survived_rounds = sum(item.accepted_length > position for item in speculative_rounds)
            metrics.append(
                {
                    "position": position + 1,
                    "attempts": len(attempted),
                    "eligible_rounds": eligible_rounds,
                    "conditional_acceptance": mean(attempted) if attempted else 0.0,
                    "prefix_survival_probability": (
                        survived_rounds / eligible_rounds if eligible_rounds else 0.0
                    ),
                    "mean_log_acceptance_probability": (
                        mean(log_probabilities) if log_probabilities else float("nan")
                    ),
                }
            )
        return metrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": [asdict(item) for item in self.rounds],
            "target_forwards": self.target_forwards,
            "drafter_forwards": self.drafter_forwards,
            "drafter_backbone_samples": self.drafter_backbone_samples,
            "drafter_head_predictions": self.drafter_head_predictions,
            "average_accepted_length": self.average_accepted_length,
            "average_proposed_length": self.average_proposed_length,
            "position_metrics": self.position_metrics,
            "timing_totals_s": self.timing_totals_s,
        }

    @property
    def timing_totals_s(self) -> dict[str, float]:
        fields = (
            "target_time_s",
            "draft_time_s",
            "parallel_base_time_s",
            "coarse_rollout_time_s",
            "verification_time_s",
            "coupling_time_s",
            "scheduler_time_s",
        )
        return {name: sum(getattr(item, name) for item in self.rounds) for name in fields}
