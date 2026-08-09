import torch

from bone_feature import VALID_BONE_PAIRS, compute_bone_scale

MAX_BODIES = 2


def two_person_valid_mask(raw_x: torch.Tensor) -> torch.Tensor:
    """raw_x: [T, 2, 25, 3] -> [T, 2]."""

    return raw_x.abs().sum(dim=(2, 3)) > 0


def normalize_person_sequence(person_xyz: torch.Tensor) -> torch.Tensor:
    """Root-center and scale one person sequence."""
    x = person_xyz.clone()
    valid = x.abs().sum(dim=(1, 2)) > 0

    if not valid.any():
        return x

    x = x - x[:, 0:1, :]

    lengths = []
    for joint, parent in VALID_BONE_PAIRS:
        vec = x[valid, joint, :] - x[valid, parent, :]
        lengths.append(torch.linalg.norm(vec, dim=-1))

    scale = torch.cat(lengths).mean().clamp_min(1e-6)
    x = x / scale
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

    if x.shape[0] <= 1:
        return velocity

    if valid_mask.ndim == 2:
        # Whether the speed of frame t is effective depends on whether the same
        # person is effective in both frame t and frame t-1.
        valid = valid_mask[1:] & valid_mask[:-1]
        valid = valid.view(valid.shape[0], valid.shape[1], *([1] * (x.ndim - 2)))

    elif valid_mask.ndim == 1:
        valid = valid_mask[1:] & valid_mask[:-1]
        valid = valid.view(valid.shape[0], *([1] * (x.ndim - 1)))
    else:
        raise ValueError(f"Unsupported valid mask shape: {tuple(valid_mask.shape)}")

    velocity[1:] = torch.where(valid, x[1:] - x[:-1], torch.zeros_like(x[1:]))
    return velocity
