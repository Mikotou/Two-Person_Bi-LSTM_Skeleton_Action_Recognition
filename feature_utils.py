import torch

from bone_feature import VALID_BONE_PAIRS, compute_bone_scale

MAX_BODIES = 2


def two_person_valid_mask(raw_x: torch.Tensor) -> torch.Tensor:
    """raw_x: [T, 2, 25, 3] -> [T, 2]."""

    #sum up the abs values of the tensor on dim 2 and 3, if > 0 means there is a valid person's data
    return raw_x.abs().sum(dim=(2, 3)) > 0


def normalize_person_sequence(person_xyz: torch.Tensor) -> torch.Tensor:
    """Root-center and scale one person sequence."""
    x = person_xyz.clone()
    #valid frames [T, 25, 3] -> [T]
    valid = x.abs().sum(dim=(1, 2)) > 0

    if not valid.any():
        return x

    #Change all node coordinates to coordinates relative to the 0th node.
    x = x - x[:, 0:1, :]

    lengths = []
    for joint, parent in VALID_BONE_PAIRS:
        vec = x[valid, joint, :] - x[valid, parent, :] # bone vector [N_valid, 3]
        lengths.append(torch.linalg.norm(vec, dim=-1))

    scale = torch.cat(lengths).mean().clamp_min(1e-6)
    x = x / scale # normalize joints tensor by average bone lenght
    x[~valid] = 0.0
    return x


def normalize_for_joint_bone(raw_x: torch.Tensor, person_mask: torch.Tensor) -> torch.Tensor:
    """Normalize each person separately."""
    persons = [normalize_person_sequence(raw_x[:, p]) for p in range(MAX_BODIES)]
    x = torch.stack(persons, dim=1)
    x[~person_mask] = 0.0
    return x


def normalize_for_interaction(raw_x: torch.Tensor, person_mask: torch.Tensor) -> torch.Tensor:
    """Keep person 2 relative to person 1 root."""
    scale = compute_bone_scale(raw_x, person_mask)
    root = raw_x[:, 0:1, 0:1, :]
    x = (raw_x - root) / scale
    x[~person_mask] = 0.0
    return x


def compute_velocity(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """First-order difference. Invalid steps are zero."""
    velocity = torch.zeros_like(x)

    # can't get v when it has only one frame
    if x.shape[0] <= 1:
        return velocity

    #two-person case: valid mask is the valid person tensor
    if valid_mask.ndim == 2:
        # Whether the speed of frame t is effective depends on whether the same
        # person is effective in both frame t and frame t-1.
        valid = valid_mask[1:] & valid_mask[:-1]
        valid = valid.view(valid.shape[0], valid.shape[1], *([1] * (x.ndim - 2)))

    #single case: valid mask is the valid frame tensor
    elif valid_mask.ndim == 1:
        valid = valid_mask[1:] & valid_mask[:-1]
        valid = valid.view(valid.shape[0], *([1] * (x.ndim - 1)))
    else:
        raise ValueError(f"Unsupported valid mask shape: {tuple(valid_mask.shape)}")

    velocity[1:] = torch.where(valid, x[1:] - x[:-1], torch.zeros_like(x[1:]))
    return velocity #[T, 25, 3] or [T, 2, 25, 3]
