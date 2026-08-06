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
        standardize: bool = False,
        standardization_stats: dict | None = None,
    ) -> None:
        self.dataset_obj = dataset_obj
        self.indices = list(indices)
        self.standardize = bool(standardize)
        self.standardization_stats = standardization_stats
        self.storage_format = dataset_obj.get("storage_format")

        if self.storage_format != "sharded_blocks":
            raise ValueError("This Dataset only supports sharded_blocks.")
        if self.standardize and self.standardization_stats is None:
            raise ValueError("standardize=True needs standardization_stats.")

        self.index_map = dataset_obj["index_map"]
        self.shard_root = Path(dataset_obj["shard_root"])
        self.shard_files = dataset_obj["shard_files"]
        self.preloaded_blocks = dataset_obj.get("_preloaded_blocks")
        self.shard_cache_size = int(dataset_obj.get("shard_cache_size", 2))
        self._shard_cache = OrderedDict()

        self.joint_channels = stream_channels(dataset_obj, "joint", 6)
        self.bone_channels = stream_channels(dataset_obj, "bone", 8)
        self.interaction_channels = stream_channels(dataset_obj, "interaction", 8)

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

        x = {
            "joint": block["joint_data"][start:end].float(),
            "bone": block["bone_data"][start:end].float(),
            "interaction": block["interaction_data"][start:end].float(),
            "joint_confidence": block["joint_confidence_data"][start:end].float(),
            "person_mask": block["person_mask_data"][start:end].bool(),
            "interaction_mask": block["interaction_mask_data"][start:end].bool(),
        }
        length = int(block["lengths"][local_idx].item())
        label = int(block["labels"][local_idx].item())
        return x, length, label

    def _standardize_stream(
        self,
        tensor: torch.Tensor,
        stats: dict,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        mean = stats["mean"].to(tensor.device, tensor.dtype).view(*shape)
        std = stats["std"].to(tensor.device, tensor.dtype).view(*shape)
        return (tensor - mean) / std.clamp_min(1e-6)

    def _apply_standardization(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply train-only mean/std."""
        stats = self.standardization_stats
        x = dict(x)

        x["joint"] = self._standardize_stream(x["joint"], stats["joint"], (1, 1, 1, -1))
        x["bone"] = self._standardize_stream(x["bone"], stats["bone"], (1, 1, 1, -1))
        x["interaction"] = self._standardize_stream(x["interaction"], stats["interaction"], (1, 1, -1))

        person_valid = x["person_mask"].float().unsqueeze(-1).unsqueeze(-1)
        interaction_valid = x["interaction_mask"].float().unsqueeze(-1).unsqueeze(-1)
        x["joint"] = x["joint"] * person_valid
        x["bone"] = x["bone"] * person_valid
        x["interaction"] = x["interaction"] * interaction_valid
        return x

    def __getitem__(self, pos: int) -> tuple[dict[str, torch.Tensor], int, int]:
        sample_index = int(self.indices[pos])
        shard_idx, local_idx = self.index_map[sample_index]
        block = self._load_shard(int(shard_idx))
        x, length, label = self.slice_block(block, int(local_idx))

        if x["joint"].shape[1:] != (2, 25, self.joint_channels):
            raise ValueError(f"Bad joint shape: {tuple(x['joint'].shape)}")
        if x["bone"].shape[1:] != (2, 25, self.bone_channels):
            raise ValueError(f"Bad bone shape: {tuple(x['bone'].shape)}")
        if x["interaction"].shape[1:] != (52, self.interaction_channels):
            raise ValueError(f"Bad interaction shape: {tuple(x['interaction'].shape)}")
        if x["joint_confidence"].shape[1:] != (2, 25):
            raise ValueError(f"Bad joint confidence shape: {tuple(x['joint_confidence'].shape)}")

        if self.standardize:
            x = self._apply_standardization(x)
        return x, length, label


def _empty_stats(channels: int) -> dict[str, torch.Tensor | int]:
    return {
        "sum": torch.zeros(channels, dtype=torch.float64),
        "sq_sum": torch.zeros(channels, dtype=torch.float64),
        "count": 0,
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


def _add_sample_stats(
    x: dict[str, torch.Tensor],
    joint_c: int,
    bone_c: int,
    inter_c: int,
    joint_acc: dict[str, torch.Tensor | int],
    bone_acc: dict[str, torch.Tensor | int],
    inter_acc: dict[str, torch.Tensor | int],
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


def compute_stream_standardization_stats(
    dataset_obj: dict[str, Any],
    train_indices: Iterable[int],
    use_tqdm: bool = True,
) -> dict[str, dict[str, torch.Tensor | int]]:
    """Compute mean/std from training samples only."""
    joint_c = stream_channels(dataset_obj, "joint", 6)
    bone_c = stream_channels(dataset_obj, "bone", 8)
    inter_c = stream_channels(dataset_obj, "interaction", 8)

    by_shard = defaultdict(list)
    for sample_index in train_indices:
        shard_idx, local_idx = dataset_obj["index_map"][int(sample_index)]
        by_shard[int(shard_idx)].append(int(local_idx))

    # accumulators for 3 streams
    joint_acc = _empty_stats(joint_c)
    bone_acc = _empty_stats(bone_c)
    inter_acc = _empty_stats(inter_c)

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
            _add_sample_stats(x, joint_c, bone_c, inter_c, joint_acc, bone_acc, inter_acc)

        # delete temp files
        if preloaded_blocks is None:
            del shard_obj, block

    stats = {
        "joint": _finish_stats(joint_acc, "joint"),
        "bone": _finish_stats(bone_acc, "bone"),
        "interaction": _finish_stats(inter_acc, "interaction"),
    }

    print("\nStandardization stats:")
    for name, item in stats.items():
        print(f"  {name}: count={item['count']} | channels={item['mean'].numel()}")
    return stats


def collate_fn(
    batch: Sequence[tuple[dict[str, torch.Tensor], int, int]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences in a batch after batchs loaded."""
    samples, lengths, labels = zip(*batch)
    padded = {
        "joint": pad_sequence([s["joint"] for s in samples], batch_first=True, padding_value=0.0),
        "bone": pad_sequence([s["bone"] for s in samples], batch_first=True, padding_value=0.0),
        "interaction": pad_sequence([s["interaction"] for s in samples], batch_first=True, padding_value=0.0),
        "joint_confidence": pad_sequence([s["joint_confidence"] for s in samples], batch_first=True, padding_value=0.0),
        "person_mask": pad_sequence([s["person_mask"] for s in samples], batch_first=True, padding_value=False),
        "interaction_mask": pad_sequence([s["interaction_mask"] for s in samples], batch_first=True, padding_value=False),
    }
    return padded, torch.tensor(lengths, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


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
        self.dataset = dataset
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
    num_workers: int | None = None,
) -> DataLoader:
    """Build DataLoader."""
    if num_workers is None:
        num_workers = int(config.get("num_workers", 0))
    num_workers = int(num_workers)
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

    if config.get("use_shard_batch_sampler", False):
        sampler = ShardBatchSampler(
            dataset=dataset,
            batch_size=int(config["batch_size"]),
            shuffle=shuffle,
            drop_last=False,
            seed=int(config.get("val_seed", 42)),
        )
        return DataLoader(dataset, batch_sampler=sampler, **kwargs)

    return DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=shuffle, **kwargs)
