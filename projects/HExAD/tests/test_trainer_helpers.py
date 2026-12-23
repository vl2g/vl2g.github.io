from __future__ import annotations

import pytest

from hexad_ocr.trainer import micro_batches_per_step, rank_shard


def test_rank_shards_are_disjoint_equal_and_seeded():
    shards = [rank_shard(10, r, 4, seed=42, epoch=0) for r in range(4)]
    flat = [i for s in shards for i in s]
    assert len(set(flat)) == len(flat) == 8 and {len(s) for s in shards} == {2}  # remainder 2 dropped
    assert shards == [rank_shard(10, r, 4, seed=42, epoch=0) for r in range(4)]
    assert shards != [rank_shard(10, r, 4, seed=42, epoch=1) for r in range(4)]


def test_effective_batch_is_split_across_ranks():
    assert micro_batches_per_step(8, 4) == 2 and micro_batches_per_step(8, 2) == 4
    with pytest.raises(ValueError):
        micro_batches_per_step(6, 4)
