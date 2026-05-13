import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class NTUPTDataset(Dataset):
    def __init__(self, dataset_obj: dict, indices, standardize: bool = False):
        self.samples = dataset_obj["samples"]
        self.indices = list(indices)
        self.standardize = standardize

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        #`idx` is the index within the current Dataset.
        #sample_index` is the index in the complete list of samples.
        sample_index = self.indices[idx]
        obj = self.samples[sample_index]

        x = obj["features"].float()  # [T, 2, 150]

        if x.ndim != 3:
            raise ValueError(
                f"Expected features with shape [T, 2, 150], "
                f"but got {tuple(x.shape)}"
            )

        if x.shape[1:] != (2, 150):
            raise ValueError(
                f"Expected features shape [T, 2, 150], "
                f"but got {tuple(x.shape)}"
            )

        length = x.shape[0]
        label = int(obj["label"])

        return x, length, label


def collate_fn(batch):
    sequences, lengths, labels = zip(*batch)

    padded = pad_sequence(sequences, batch_first=True)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    return padded, lengths_tensor, labels_tensor


def build_dataloader(dataset, config, device: str, shuffle: bool, worker_init=None):
    use_multiworker = config["num_workers"] > 0

    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=config["num_workers"],
        collate_fn=collate_fn,
        pin_memory=device.startswith("cuda"),
        persistent_workers=use_multiworker,
        worker_init_fn=worker_init if use_multiworker else None,
        multiprocessing_context="spawn" if use_multiworker else None,
        prefetch_factor=2 if use_multiworker else None,
    )