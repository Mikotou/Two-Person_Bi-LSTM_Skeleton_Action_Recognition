import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

class NTUPTDataset(Dataset):
    def __init__(self, paths, labels, mean=None, std=None, standardize: bool = False):
        self.paths = paths
        self.labels = labels
        self.mean = mean
        self.std = std
        self.standardize = standardize

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        file_path = self.paths[idx]
        label = int(self.labels[idx])

        obj = torch.load(file_path, map_location="cpu")
        x = obj["x"].float()

        if self.standardize and self.mean is not None and self.std is not None:
            x = (x - self.mean) / self.std

        length = x.shape[0]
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