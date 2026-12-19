import torch

from bone_feature import VALID_BONE_PAIRS, compute_bone_scale

MAX_BODIES = 2
SPINE_BASE = 0
SPINE_SHOULDER = 20
SHOULDER_LEFT = 4
SHOULDER_RIGHT = 8
HIP_LEFT = 12
HIP_RIGHT = 16


def two_person_valid_mask(raw_x: torch.Tensor) -> torch.Tensor:
    """raw_x: [T, 2, 25, 3] -> [T, 2]."""

    return raw_x.abs().sum(dim=(2, 3)) > 0


def _weighted_sequence_vector(
    vectors: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    weighted_sum = (vectors * weights.unsqueeze(-1)).sum(dim=0)
    return weighted_sum / weights.sum().clamp_min(1e-6)


def _person_origin(
    person_xyz: torch.Tensor,
    confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    origin_ids = [SPINE_BASE, HIP_LEFT, HIP_RIGHT]
    weights = confidence[:, origin_ids]
    origin = (
        person_xyz[:, origin_ids] * weights.unsqueeze(-1)
    ).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    has_origin = weights.sum(dim=1) > 0.0
    origin = torch.where(
        has_origin.unsqueeze(-1),
        origin,
        person_xyz[:, SPINE_BASE],
    )
    return origin, weights.mean(dim=1)


def _person_scale(
    person_xyz: torch.Tensor,
    confidence: torch.Tensor,
) -> torch.Tensor:
    lengths = []
    weights = []
    for joint, parent in VALID_BONE_PAIRS:
        vector = person_xyz[:, joint] - person_xyz[:, parent]
        lengths.append(torch.linalg.norm(vector, dim=-1))
        weights.append(torch.minimum(confidence[:, joint], confidence[:, parent]))

    bone_lengths = torch.stack(lengths, dim=1)
    bone_weights = torch.stack(weights, dim=1)
    weighted_scale = (
        (bone_lengths * bone_weights).sum()
        / bone_weights.sum().clamp_min(1e-6)
    )
    valid_lengths = bone_lengths[bone_weights > 0.0]
    fallback_scale = (
        valid_lengths.mean()
        if valid_lengths.numel() > 0
        else person_xyz.new_tensor(1.0)
    )
    return torch.where(
        bone_weights.sum() > 0.0,
        weighted_scale,
        fallback_scale,
    ).clamp_min(1e-6)


def canonicalize_person_sequence(
    person_xyz: torch.Tensor,
    confidence: torch.Tensor,
) -> torch.Tensor:
    """Use a per-frame pelvis origin with sequence-stable body axes and scale."""
    valid = person_xyz.abs().sum(dim=(1, 2)) > 0.0
    if not valid.any():
        return torch.zeros_like(person_xyz)

    origin, origin_confidence = _person_origin(person_xyz, confidence)
    centered = person_xyz - origin.unsqueeze(1)

    up_vectors = person_xyz[:, SPINE_SHOULDER] - origin
    up_weights = confidence[:, SPINE_SHOULDER] * origin_confidence * valid
    up = _weighted_sequence_vector(up_vectors, up_weights)

    shoulder_vectors = person_xyz[:, SHOULDER_RIGHT] - person_xyz[:, SHOULDER_LEFT]
    hip_vectors = person_xyz[:, HIP_RIGHT] - person_xyz[:, HIP_LEFT]
    shoulder_weights = torch.minimum(
        confidence[:, SHOULDER_RIGHT],
        confidence[:, SHOULDER_LEFT],
    ) * valid
    hip_weights = torch.minimum(
        confidence[:, HIP_RIGHT],
        confidence[:, HIP_LEFT],
    ) * valid
    lateral = _weighted_sequence_vector(
        torch.cat([shoulder_vectors, hip_vectors], dim=0),
        torch.cat([shoulder_weights, hip_weights], dim=0),
    )

    up_norm = torch.linalg.norm(up)
    up = up / up_norm.clamp_min(1e-6)
    lateral = lateral - torch.dot(lateral, up) * up
    lateral_norm = torch.linalg.norm(lateral)
    lateral = lateral / lateral_norm.clamp_min(1e-6)
    forward = torch.cross(lateral, up, dim=0)
    forward = forward / torch.linalg.norm(forward).clamp_min(1e-6)
    lateral = torch.cross(up, forward, dim=0)

    basis = torch.stack([lateral, up, forward], dim=1)
    basis_valid = (up_norm > 1e-6) & (lateral_norm > 1e-6)
    basis = torch.where(
        basis_valid,
        basis,
        torch.eye(3, dtype=person_xyz.dtype, device=person_xyz.device),
    )
    x = torch.matmul(centered, basis) / _person_scale(person_xyz, confidence)
    x[~valid] = 0.0
    return x


def normalize_for_joint_bone(
    raw_x: torch.Tensor,
    person_mask: torch.Tensor,
    joint_confidence: torch.Tensor,
) -> torch.Tensor:
    """Canonicalize each person with sequence-stable axes and scale."""
    persons = [
        canonicalize_person_sequence(raw_x[:, p], joint_confidence[:, p])
        for p in range(MAX_BODIES)
    ]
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
