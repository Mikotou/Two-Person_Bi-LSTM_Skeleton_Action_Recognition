import sys
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset
from tqdm.auto import tqdm

from data_utils import safe_torch_load

TQDM_STYLE = {
    "dynamic_ncols": True,
    "ascii": " \u2501",
    "colour": "green",
    "bar_format": "{desc} {n_fmt}/{total_fmt} {bar:28} {elapsed}<{remaining} {rate_inv_fmt}{postfix}",
}
ORIENTATION_TOKENS = 4


def stream_channels(dataset_obj: dict[str, Any], name: str, default: int) -> int:
    """Read channel number from metadata."""
    shape = dataset_obj.get("feature_shapes", {}).get(name)
    return default if shape is None else int(shape[-1])


def _shard_name(shard_files: Sequence[dict[str, Any] | str], shard_idx: int) -> str:
    info = shard_files[int(shard_idx)]
    return info["file"] if isinstance(info, dict) else str(info)


def preload_all_shards(dataset_obj: dict[str, Any], show_progress: bool = True) -> None:
    """Load all large blocks into shared metadata once."""
    if "_preloaded_blocks" in dataset_obj:
        return

    shard_root = Path(dataset_obj["shard_root"])
    shard_files = dataset_obj["shard_files"]
    blocks = []

    iterator = range(len(shard_files))
    if show_progress:
        iterator = tqdm(iterator, desc="Preloading large blocks", unit="block", **TQDM_STYLE)

    for shard_idx in iterator:
        shard_path = shard_root / _shard_name(shard_files, shard_idx)
        shard_obj = safe_torch_load(shard_path, map_location="cpu")
        blocks.append(shard_obj["block"])

    dataset_obj["_preloaded_blocks"] = blocks
    print(f"Preloaded blocks: {len(blocks)}")


class NTUPTDataset(Dataset):
    """Dataset for large-block NTU feature files."""

    def __init__(
        self,
        dataset_obj: dict[str, Any],
        indices: Iterable[int],
    ) -> None:
        self.indices = list(indices)
        if dataset_obj.get("storage_format") != "sharded_blocks":
            raise ValueError("This Dataset only supports sharded_blocks.")

        self.index_map = dataset_obj["index_map"]
        self.shard_root = Path(dataset_obj["shard_root"])
        self.shard_files = dataset_obj["shard_files"]
        self.preloaded_blocks = dataset_obj.get("_preloaded_blocks")
        self.shard_cache_size = int(dataset_obj.get("shard_cache_size", 2))
        self._shard_cache = OrderedDict()

        self.joint_channels = stream_channels(dataset_obj, "joint", 6)
        self.bone_channels = stream_channels(dataset_obj, "bone", 8)
        self.interaction_channels = stream_channels(dataset_obj, "interaction", 8)
        self.orientation_channels = int(
            dataset_obj["feature_shapes"]["orientation"][-1]
        )

    def __getstate__(self) -> dict[str, Any]:
        """Do not copy cached data into workers."""
        state = self.__dict__.copy()
        state["_shard_cache"] = OrderedDict()
        return state

    def __len__(self) -> int:
        return len(self.indices)

    def _load_shard(self, shard_idx: int) -> dict:
        """Load one block from memory or disk."""
        shard_idx = int(shard_idx)

        if self.preloaded_blocks is not None:
            return self.preloaded_blocks[shard_idx]

        if shard_idx in self._shard_cache:
            block = self._shard_cache.pop(shard_idx)
            self._shard_cache[shard_idx] = block
            return block

        shard_path = self.shard_root / _shard_name(self.shard_files, shard_idx)
        shard_obj = safe_torch_load(shard_path, map_location="cpu")
        block = shard_obj["block"]

        self._shard_cache[shard_idx] = block
        while len(self._shard_cache) > self.shard_cache_size:
            self._shard_cache.popitem(last=False)
        return block

    @staticmethod
    def slice_block(block: dict[str, torch.Tensor], local_idx: int) -> tuple[dict[str, torch.Tensor], int, int]:
        """Read one sample from a block."""
        local_idx = int(local_idx)
        start = int(block["offsets"][local_idx].item())
        end = int(block["offsets"][local_idx + 1].item())
        person_mask = block["person_mask_data"][start:end].bool()

        x = {
            "joint": block["joint_data"][start:end].float(),
            "bone": block["bone_data"][start:end].float(),
            "interaction": block["interaction_data"][start:end].float(),
            "orientation": block["orientation_data"][start:end].float(),
            "joint_confidence": block["joint_confidence_data"][start:end].float(),
            "person_mask": person_mask,
            "interaction_mask": person_mask[:, 0] & person_mask[:, 1],
            "orientation_mask": block["orientation_mask_data"][start:end].bool(),
        }
        length = end - start
        label = int(block["labels"][local_idx].item())
        return x, length, label

    def __getitem__(
        self,
        pos: int,
    ) -> tuple[dict[str, torch.Tensor], int, int, int]:
        sample_index = int(self.indices[pos])
        shard_idx, local_idx = self.index_map[sample_index]
        block = self._load_shard(int(shard_idx))
        x, length, label = self.slice_block(block, int(local_idx))

        if x["joint"].shape[1:] != (2, 25, self.joint_channels):
            raise ValueError(f"Bad joint shape: {tuple(x['joint'].shape)}")
        if x["bone"].shape[1:] != (2, 25, self.bone_channels):
            raise ValueError(f"Bad bone shape: {tuple(x['bone'].shape)}")
        if x["interaction"].shape[1:] != (51, self.interaction_channels):
            raise ValueError(f"Bad interaction shape: {tuple(x['interaction'].shape)}")
        if x["orientation"].shape[1:] != (ORIENTATION_TOKENS, self.orientation_channels):
            raise ValueError(f"Bad orientation shape: {tuple(x['orientation'].shape)}")
        if x["joint_confidence"].shape[1:] != (2, 25):
            raise ValueError(f"Bad joint confidence shape: {tuple(x['joint_confidence'].shape)}")
        if x["orientation_mask"].shape[1:] != (ORIENTATION_TOKENS,):
            raise ValueError(f"Bad orientation mask shape: {tuple(x['orientation_mask'].shape)}")

        return x, length, label, sample_index


def _empty_stats(channels: int) -> dict[str, torch.Tensor | int]:
    return {
        "sum": torch.zeros(channels, dtype=torch.float64),
        "sq_sum": torch.zeros(channels, dtype=torch.float64),
        "count": 0,
    }


def _empty_orientation_stats(tokens: int, channels: int) -> dict[str, torch.Tensor]:
    return {
        "sum": torch.zeros((tokens, channels), dtype=torch.float64),
        "sq_sum": torch.zeros((tokens, channels), dtype=torch.float64),
        "count": torch.zeros((tokens,), dtype=torch.long),
    }


def _finish_stats(acc: dict[str, torch.Tensor | int], name: str) -> dict[str, torch.Tensor | int]:
    count = int(acc["count"])
    channels = int(acc["sum"].numel())
    if count <= 0:
        print(f"Warning: no valid values for {name}. Use mean=0, std=1.")
        return {
            "mean": torch.zeros(channels, dtype=torch.float32),
            "std": torch.ones(channels, dtype=torch.float32),
            "count": 0,
        }

    mean = acc["sum"] / count
    var = acc["sq_sum"] / count - mean.pow(2)
    std = torch.sqrt(var.clamp_min(1e-12))
    return {"mean": mean.float(), "std": std.float().clamp_min(1e-6), "count": count}


def _finish_orientation_stats(
    acc: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    count = acc["count"].long()
    denominator = count.clamp_min(1).double().unsqueeze(-1)
    mean = acc["sum"] / denominator
    var = acc["sq_sum"] / denominator - mean.pow(2)
    std = torch.sqrt(var.clamp_min(1e-12))
    empty = count == 0
    mean[empty] = 0.0
    std[empty] = 1.0
    return {
        "mean": mean.float(),
        "std": std.float().clamp_min(1e-6),
        "count": count,
    }


def _add_sample_stats(
    x: dict[str, torch.Tensor],
    joint_c: int,
    bone_c: int,
    inter_c: int,
    joint_acc: dict[str, torch.Tensor | int],
    bone_acc: dict[str, torch.Tensor | int],
    inter_acc: dict[str, torch.Tensor | int],
    orientation_acc: dict[str, torch.Tensor],
) -> None:
    """Add one sample to mean/std counters."""
    person_valid = x["person_mask"].bool()
    if person_valid.any():
        joint_vals = x["joint"][person_valid].reshape(-1, joint_c).double()
        bone_vals = x["bone"][person_valid].reshape(-1, bone_c).double()
        joint_acc["sum"] += joint_vals.sum(0)
        joint_acc["sq_sum"] += joint_vals.pow(2).sum(0)
        joint_acc["count"] += int(joint_vals.shape[0])
        bone_acc["sum"] += bone_vals.sum(0)
        bone_acc["sq_sum"] += bone_vals.pow(2).sum(0)
        bone_acc["count"] += int(bone_vals.shape[0])

    inter_valid = x["interaction_mask"].bool()
    if inter_valid.any():
        inter_vals = x["interaction"][inter_valid].reshape(-1, inter_c).double()
        inter_acc["sum"] += inter_vals.sum(0)
        inter_acc["sq_sum"] += inter_vals.pow(2).sum(0)
        inter_acc["count"] += int(inter_vals.shape[0])

    orientation_mask = x["orientation_mask"].bool()
    orientation_vals = x["orientation"].double()
    orientation_valid = orientation_mask.unsqueeze(-1)
    orientation_acc["sum"] += (orientation_vals * orientation_valid).sum(0)
    orientation_acc["sq_sum"] += (
        orientation_vals.pow(2) * orientation_valid
    ).sum(0)
    orientation_acc["count"] += orientation_mask.sum(0).long()


def compute_stream_standardization_stats(
    dataset_obj: dict[str, Any],
    train_indices: Iterable[int],
    use_tqdm: bool = True,
) -> dict[str, dict[str, torch.Tensor | int]]:
    """Compute mean/std from training samples only."""
    joint_c = stream_channels(dataset_obj, "joint", 6)
    bone_c = stream_channels(dataset_obj, "bone", 8)
    inter_c = stream_channels(dataset_obj, "interaction", 8)
    orientation_shape = dataset_obj["feature_shapes"]["orientation"]
    orientation_tokens = int(orientation_shape[-2])
    orientation_c = int(orientation_shape[-1])
    if orientation_tokens != ORIENTATION_TOKENS:
        raise ValueError(f"Expected {ORIENTATION_TOKENS} orientation tokens, got {orientation_tokens}")

    by_shard = defaultdict(list)
    for sample_index in train_indices:
        shard_idx, local_idx = dataset_obj["index_map"][int(sample_index)]
        by_shard[int(shard_idx)].append(int(local_idx))

    joint_acc = _empty_stats(joint_c)
    bone_acc = _empty_stats(bone_c)
    inter_acc = _empty_stats(inter_c)
    orientation_acc = _empty_orientation_stats(orientation_tokens, orientation_c)

    iterator = sorted(by_shard.items())
    if use_tqdm:
        iterator = tqdm(
            iterator,
            desc="Computing train-only standardization stats",
            unit="shard",
            **TQDM_STYLE,
        )

    preloaded_blocks = dataset_obj.get("_preloaded_blocks")
    shard_root = Path(dataset_obj["shard_root"])
    shard_files = dataset_obj["shard_files"]

    for shard_idx, local_indices in iterator:
        if preloaded_blocks is not None:
            block = preloaded_blocks[int(shard_idx)]
        else:
            shard_path = shard_root / _shard_name(shard_files, shard_idx)
            shard_obj = safe_torch_load(shard_path, map_location="cpu")
            block = shard_obj["block"]

        for local_idx in local_indices:
            x, _, _ = NTUPTDataset.slice_block(block, local_idx)
            _add_sample_stats(
                x,
                joint_c,
                bone_c,
                inter_c,
                joint_acc,
                bone_acc,
                inter_acc,
                orientation_acc,
            )

        if preloaded_blocks is None:
            del shard_obj, block

    stats = {
        "joint": _finish_stats(joint_acc, "joint"),
        "bone": _finish_stats(bone_acc, "bone"),
        "interaction": _finish_stats(inter_acc, "interaction"),
        "orientation": _finish_orientation_stats(orientation_acc),
    }

    print("\nStandardization stats:")
    for name, item in stats.items():
        count = item["count"]
        if isinstance(count, torch.Tensor):
            count = count.tolist()
        print(f"  {name}: count={count} | channels={item['mean'].numel()}")
    return stats


def collate_fn(
    batch: Sequence[tuple[dict[str, torch.Tensor], int, int, int]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length samples after loading a batch."""
    samples, lengths, labels, sample_indices = zip(*batch)
    padded = {
        "joint": pad_sequence([s["joint"] for s in samples], batch_first=True, padding_value=0.0),
        "bone": pad_sequence([s["bone"] for s in samples], batch_first=True, padding_value=0.0),
        "interaction": pad_sequence([s["interaction"] for s in samples], batch_first=True, padding_value=0.0),
        "orientation": pad_sequence([s["orientation"] for s in samples], batch_first=True, padding_value=0.0),
        "joint_confidence": pad_sequence(
            [s["joint_confidence"] for s in samples],
            batch_first=True,
            padding_value=0.0,
        ),
        "person_mask": pad_sequence([s["person_mask"] for s in samples], batch_first=True, padding_value=False),
        "interaction_mask": pad_sequence(
            [s["interaction_mask"] for s in samples],
            batch_first=True,
            padding_value=False,
        ),
        "orientation_mask": pad_sequence(
            [s["orientation_mask"] for s in samples],
            batch_first=True,
            padding_value=False,
        ),
    }
    return (
        padded,
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(sample_indices, dtype=torch.long),
    )


class LengthBucketBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset: NTUPTDataset,
        batch_size: int,
        shuffle: bool,
        bucket_size_multiplier: int = 20,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.bucket_size = self.batch_size * max(1, int(bucket_size_multiplier))
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.lengths = [0] * len(dataset)

        positions_by_shard = defaultdict(list)
        for pos, sample_index in enumerate(dataset.indices):
            shard_idx, local_idx = dataset.index_map[int(sample_index)]
            positions_by_shard[int(shard_idx)].append((int(pos), int(local_idx)))

        for shard_idx, items in positions_by_shard.items():
            offsets = dataset._load_shard(shard_idx)["offsets"]
            local_indices = torch.tensor(
                [local_idx for _, local_idx in items],
                dtype=torch.long,
            )
            lengths = (
                offsets.index_select(0, local_indices + 1)
                - offsets.index_select(0, local_indices)
            ).tolist()
            for (pos, _), length in zip(items, lengths):
                self.lengths[pos] = int(length)

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        if self.shuffle:
            positions = torch.randperm(len(self.lengths), generator=generator).tolist()
            batches = []
            for start in range(0, len(positions), self.bucket_size):
                bucket = positions[start : start + self.bucket_size]
                bucket.sort(key=self.lengths.__getitem__, reverse=True)
                for batch_start in range(0, len(bucket), self.batch_size):
                    batch = bucket[batch_start : batch_start + self.batch_size]
                    if len(batch) == self.batch_size or not self.drop_last:
                        batches.append(batch)

            order = torch.randperm(len(batches), generator=generator).tolist()
            for batch_idx in order:
                yield batches[batch_idx]
            return

        positions = sorted(
            range(len(self.lengths)),
            key=self.lengths.__getitem__,
            reverse=True,
        )
        for start in range(0, len(positions), self.batch_size):
            batch = positions[start : start + self.batch_size]
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class ShardBatchSampler(BatchSampler):
    """Optional sampler that keeps each batch inside one block."""

    def __init__(
        self,
        dataset: NTUPTDataset,
        batch_size: int,
        shuffle: bool,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        self.positions_by_shard = defaultdict(list)
        for pos, sample_index in enumerate(dataset.indices):
            shard_idx, _ = dataset.index_map[int(sample_index)]
            self.positions_by_shard[int(shard_idx)].append(int(pos))

    def __iter__(self) -> Iterator[list[int]]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        shard_ids = sorted(self.positions_by_shard.keys())
        if self.shuffle:
            order = torch.randperm(len(shard_ids), generator=gen).tolist()
            shard_ids = [shard_ids[i] for i in order]

        for shard_id in shard_ids:
            positions = list(self.positions_by_shard[shard_id])
            if self.shuffle and len(positions) > 1:
                order = torch.randperm(len(positions), generator=gen).tolist()
                positions = [positions[i] for i in order]

            for start in range(0, len(positions), self.batch_size):
                batch = positions[start:start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        for positions in self.positions_by_shard.values():
            n = len(positions)
            total += (
                n // self.batch_size
                if self.drop_last
                else (n + self.batch_size - 1) // self.batch_size
            )
        return total


def build_dataloader(
    dataset: NTUPTDataset,
    config: dict[str, Any],
    device: str,
    shuffle: bool,
    worker_init: Callable[[int], None] | None = None,
) -> DataLoader:
    """Build DataLoader."""
    num_workers = int(config.get("num_workers", 0))
    use_multiworker = num_workers > 0

    kwargs = {
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": str(device).startswith("cuda"),
    }

    if use_multiworker:
        kwargs["persistent_workers"] = True
        kwargs["worker_init_fn"] = worker_init
        kwargs["prefetch_factor"] = int(config.get("prefetch_factor", 2))
        if config.get("use_spawn_context", False):
            kwargs["multiprocessing_context"] = "spawn"
        elif sys.platform.startswith("linux"):
            kwargs["multiprocessing_context"] = "fork"

    use_length_buckets = bool(config.get("use_length_bucket_sampler", True))
    use_shard_batches = bool(config.get("use_shard_batch_sampler", False))
    if use_length_buckets and use_shard_batches:
        raise ValueError("Length-bucket and shard batch samplers cannot both be enabled.")

    if use_length_buckets:
        sampler = LengthBucketBatchSampler(
            dataset=dataset,
            batch_size=int(config["batch_size"]),
            shuffle=shuffle,
            bucket_size_multiplier=int(
                config.get("length_bucket_size_multiplier", 20)
            ),
            drop_last=False,
            seed=int(config.get("val_seed", 42)),
        )
        return DataLoader(dataset, batch_sampler=sampler, **kwargs)

    if use_shard_batches:
        sampler = ShardBatchSampler(
            dataset=dataset,
            batch_size=int(config["batch_size"]),
            shuffle=shuffle,
            drop_last=False,
            seed=int(config.get("val_seed", 42)),
        )
        return DataLoader(dataset, batch_sampler=sampler, **kwargs)

    return DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=shuffle, **kwargs)
