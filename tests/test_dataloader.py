"""Regression tests for the token files consumed by base_train."""

import sys
from pathlib import Path

import numpy as np
import pytest

from nanollama.dataloader import DistributedDataLoader
from scripts import base_train


def write_shard(path, token):
    # Exactly one input window and its shifted targets.
    np.full(5, token, dtype=np.uint16).tofile(path)


@pytest.mark.parametrize("rank", [0, 1])
def test_no_validation_tokens_across_shard_wraps(tmp_path, rank):
    write_shard(tmp_path / "train_0000.bin", 11)
    write_shard(tmp_path / "train_0001.bin", 22)
    write_shard(tmp_path / "val_0000.bin", 99)
    (tmp_path / "metadata.json").write_text("{}")

    loader = DistributedDataLoader(tmp_path, 4, 2, rank=rank, world_size=2)
    for _ in range(3):
        x, y = loader.next_batch()
        for batch in (x, y):
            assert sorted(batch.tolist()) == [[11] * 4, [22] * 4]
    assert sorted(Path(p).name for p in loader.shard_files) == [
        "train_0000.bin", "train_0001.bin"
    ]


def test_merged_shards_and_legacy_names(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    for name in ("train_0000.bin", "val_0000.bin"):
        write_shard(tmp_path / name, 11)
        (merged / f"fineweb_{name}").symlink_to(tmp_path / name)
    (merged / "other.bin").symlink_to(tmp_path / "val_0000.bin")
    write_shard(merged / "shard_0.bin", 22)
    write_shard(merged / "medieval_train_0000.bin", 33)
    (merged / "directory.bin").mkdir()

    loader = DistributedDataLoader(merged, 4, 1)
    assert sorted(Path(p).name for p in loader.shard_files) == [
        "fineweb_train_0000.bin", "medieval_train_0000.bin", "shard_0.bin"
    ]


def test_personality_excludes_held_out_shards(tmp_path):
    write_shard(tmp_path / "train_0000.bin", 11)
    personality = tmp_path / "personality"
    personality.mkdir()
    write_shard(personality / "personality_000.bin", 22)
    write_shard(personality / "val_0000.bin", 99)
    loader = DistributedDataLoader(
        tmp_path, 4, 2, personality_dir=personality, personality_ratio=0.5
    )
    assert loader.personality_shards == [str(personality / "personality_000.bin")]
    for batch in loader.next_batch():
        assert sorted(batch.tolist()) == [[11] * 4, [22] * 4]


def test_requested_personality_cannot_be_validation_only(tmp_path):
    write_shard(tmp_path / "train_0000.bin", 11)
    personality = tmp_path / "personality"
    personality.mkdir()
    write_shard(personality / "val_0000.bin", 99)
    with pytest.raises(ValueError, match="No training shards"):
        DistributedDataLoader(
            tmp_path, 4, 2, personality_dir=personality, personality_ratio=0.5
        )


@pytest.mark.parametrize("case", ["missing", "empty", "validation_only"])
def test_trainer_stops_before_compute_without_training_data(tmp_path, monkeypatch, case):
    data = tmp_path / "corpus"
    if case != "missing":
        data.mkdir()
    if case == "validation_only":
        for name in ("val_0000.bin", "valid.bin", "mix-validation.bin", "TEST.bin", "eval.bin"):
            write_shard(data / name, 99)
    monkeypatch.setattr(sys, "argv", ["base_train", "--data-dir", str(data)])
    monkeypatch.setattr(base_train, "compute_init", lambda *_: pytest.fail("compute started"))
    with pytest.raises(ValueError, match="No training shards"):
        base_train.main()
