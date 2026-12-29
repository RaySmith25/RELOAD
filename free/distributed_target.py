from __future__ import annotations

def balanced_local_slice(count: int, world_size: int, rank: int) -> tuple[int, int]:
    """Return the contiguous proposal range assigned to one physical rank."""
    if count < 0:
        raise ValueError("proposal count must be non-negative")
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    base, remainder = divmod(count, world_size)
    local_count = base + int(rank < remainder)
    start = rank * base + min(rank, remainder)
    return start, start + local_count
