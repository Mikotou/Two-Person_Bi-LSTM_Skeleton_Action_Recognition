from collections.abc import Callable

import torch

MAX_BODIES = 2

# Project 25-slot bone topology used by the reported V4.5 experiments.
# HandTip -> Hand -> Wrist chains are retained for backward compatibility.
# Pair means: bone[joint] = joint[joint] - joint[parent].
NTU_BONE_PAIRS_1BASED = [
    (1, 2), (2, 21), (3, 21), (4, 3),
    (5, 21), (6, 5), (7, 6), (8, 7),
    (9, 21), (10, 9), (11, 10), (12, 11),
    (13, 1), (14, 13), (15, 14), (16, 15),
    (17, 1), (18, 17), (19, 18), (20, 19),
    (22, 23), (21, 21), (23, 8), (24, 25), (25, 12),
]

NTU_BONE_PAIRS = [(j - 1, p - 1) for j, p in NTU_BONE_PAIRS_1BASED]
BONE_PARENT = {j: p for j, p in NTU_BONE_PAIRS}
VALID_BONE_PAIRS = [(j, p) for j, p in NTU_BONE_PAIRS if j != p]


def compute_bone_scale(raw_x: torch.Tensor, person_mask: torch.Tensor) -> torch.Tensor:
    """Return mean bone length for one sample."""
    lengths = []
    for person_idx in range(MAX_BODIES):
        valid = person_mask[:, person_idx]
        if not valid.any():
            continue
        person = raw_x[:, person_idx]
        for joint, parent in VALID_BONE_PAIRS:
            vec = person[valid, joint, :] - person[valid, parent, :]
            lengths.append(torch.linalg.norm(vec, dim=-1))

    if not lengths:
        return torch.tensor(1.0, dtype=raw_x.dtype, device=raw_x.device)
    return torch.cat(lengths).mean().clamp_min(1e-6)


def compute_bone_vectors(joint_x: torch.Tensor) -> torch.Tensor:
    """Build 25 bone slots."""
    bones = torch.zeros_like(joint_x)
    for joint, parent in NTU_BONE_PAIRS:
        bones[:, :, joint, :] = joint_x[:, :, joint, :] - joint_x[:, :, parent, :]
    return bones


def compute_adjacent_bone_cos(bones: torch.Tensor) -> torch.Tensor:
    """Cosine between current bone and previous bone."""
    cos_feature = torch.zeros((*bones.shape[:-1], 1), dtype=bones.dtype, device=bones.device)

    for joint, parent in VALID_BONE_PAIRS:
        grandparent = BONE_PARENT.get(parent)
        if grandparent is None or parent == grandparent:
            continue

        current = bones[:, :, joint, :]
        previous = bones[:, :, parent, :]
        num = (current * previous).sum(dim=-1, keepdim=True)
        den = (
            torch.linalg.norm(current, dim=-1, keepdim=True)
            * torch.linalg.norm(previous, dim=-1, keepdim=True)
        ).clamp_min(1e-6)

        # cosθ = (current · previous) / (|current| |previous|)
        cos_feature[:, :, joint, :] = num / den

    return cos_feature.clamp(min=-1.0, max=1.0)


def build_bone_stream(
    joint_x: torch.Tensor,
    person_mask: torch.Tensor,
    compute_velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Return bone vector, length, velocity and adjacent cosine."""
    bones = compute_bone_vectors(joint_x)
    length = torch.linalg.norm(bones, dim=-1, keepdim=True)
    velocity = compute_velocity_fn(bones, person_mask)
    adjacent_cos = compute_adjacent_bone_cos(bones)

    bone = torch.cat([bones, length, velocity, adjacent_cos], dim=-1)
    bone[~person_mask] = 0.0
    return bone.contiguous()
