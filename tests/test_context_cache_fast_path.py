from __future__ import annotations

import torch

from test_kv_parallel_drafter import make_drafter, make_target


def test_cached_target_context_matches_expanded_hidden_path() -> None:
    torch.manual_seed(7)
    target = make_target()
    drafter = make_drafter(target).eval()
    batch, length = 2, 3
    anchor = torch.randn(batch, 1, 2, 2)
    labels = torch.tensor([0, 1])
    target_prediction = target.predict(
        anchor,
        torch.tensor([6, 6]),
        labels,
        capture_hidden_layers=drafter.target_hidden_layers,
    )
    assert target_prediction.target_hidden_features is not None
    packed_latent = torch.randn(batch * length, 1, 2, 2)
    packed_feature = target_prediction.feature.unsqueeze(1).expand(
        -1, length, -1, -1
    ).reshape(batch * length, 4, 4)
    packed_t = torch.tensor([[5], [4], [3], [5], [4], [3]])
    packed_labels = labels.unsqueeze(1).expand(-1, length).reshape(-1)
    expanded_hidden = tuple(
        value.unsqueeze(1).expand(-1, length, -1, -1).reshape(batch * length, 4, 4)
        for value in target_prediction.target_hidden_features
    )

    old = drafter.forward_parallel(
        packed_latent,
        packed_feature,
        packed_t,
        packed_labels,
        target_hidden_features=expanded_hidden,
    )
    cache = drafter.build_context_cache(target_prediction.target_hidden_features)
    new = drafter.forward_parallel(
        packed_latent,
        packed_feature,
        packed_t,
        packed_labels,
        target_context_kv=cache,
    )
    torch.testing.assert_close(new.epsilon, old.epsilon, rtol=0, atol=0)
    torch.testing.assert_close(new.feature, old.feature, rtol=0, atol=0)
