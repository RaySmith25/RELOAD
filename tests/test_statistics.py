from __future__ import annotations

from free.statistics import RoundStatistics, SamplingStatistics


def test_position_acceptance_and_prefix_survival_statistics() -> None:
    statistics = SamplingStatistics(
        rounds=[
            RoundStatistics(
                0,
                10,
                3,
                3,
                None,
                position_acceptance_fraction=[1.0, 1.0, 1.0],
                position_log_acceptance_mean=[-0.1, -0.2, -0.3],
            ),
            RoundStatistics(
                1,
                7,
                3,
                1,
                1,
                position_acceptance_fraction=[1.0, 0.0],
                position_log_acceptance_mean=[-0.2, -2.0],
            ),
        ]
    )

    metrics = statistics.position_metrics
    assert statistics.average_proposed_length == 3
    assert statistics.average_accepted_length == 2
    assert metrics[0]["conditional_acceptance"] == 1
    assert metrics[0]["prefix_survival_probability"] == 1
    assert metrics[1]["conditional_acceptance"] == 0.5
    assert metrics[1]["prefix_survival_probability"] == 0.5
    assert metrics[2]["conditional_acceptance"] == 1
    assert metrics[2]["prefix_survival_probability"] == 0.5
