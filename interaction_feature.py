import torch

from bone_feature import compute_bone_vectors
from feature_utils import compute_velocity, normalize_for_interaction

SPINE_BASE = 0
SPINE_SHOULDER = 20
SHOULDER_LEFT = 4
SHOULDER_RIGHT = 8
HIP_LEFT = 12
HIP_RIGHT = 16


def _normalize_vector(x: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.norm(x, dim=-1, keepdim=True)
    return x / norm.clamp_min(1e-6)


def _body_orientation_confidence(
    joint_confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    up_confidence = (
        joint_confidence[..., SPINE_BASE]
        + joint_confidence[..., SPINE_SHOULDER]
    ) / 2.0
    shoulder_confidence = (
        joint_confidence[..., SHOULDER_LEFT]
        + joint_confidence[..., SHOULDER_RIGHT]
    ) / 2.0
    hip_confidence = (
        joint_confidence[..., HIP_LEFT]
        + joint_confidence[..., HIP_RIGHT]
    ) / 2.0
    lateral_confidence = (shoulder_confidence + hip_confidence) / 2.0
    orientation_confidence = (up_confidence + lateral_confidence) / 2.0
    return orientation_confidence, up_confidence, shoulder_confidence, hip_confidence


def compute_orientation_token_confidence(
    joint_confidence: torch.Tensor,
) -> torch.Tensor:
    orientation_confidence, up_confidence, _, _ = _body_orientation_confidence(
        joint_confidence
    )
    person1_confidence = orientation_confidence[..., 0]
    person2_confidence = orientation_confidence[..., 1]
    line_confidence = torch.minimum(
        up_confidence[..., 0],
        up_confidence[..., 1],
    )
    relative_confidence = torch.minimum(
        person1_confidence,
        person2_confidence,
    )
    return torch.stack(
        [
            person1_confidence,
            person2_confidence,
            line_confidence,
            relative_confidence,
        ],
        dim=-1,
    )


def _build_body_orientation(
    person_xyz: torch.Tensor,
    joint_confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, up_confidence, shoulder_confidence, hip_confidence = (
        _body_orientation_confidence(joint_confidence)
    )

    up = _normalize_vector(
        person_xyz[:, SPINE_SHOULDER] - person_xyz[:, SPINE_BASE]
    )
    shoulder_lateral = (
        person_xyz[:, SHOULDER_RIGHT] - person_xyz[:, SHOULDER_LEFT]
    )
    hip_lateral = person_xyz[:, HIP_RIGHT] - person_xyz[:, HIP_LEFT]
    lateral = _normalize_vector(
        shoulder_lateral * shoulder_confidence.unsqueeze(-1)
        + hip_lateral * hip_confidence.unsqueeze(-1)
    )
    forward = _normalize_vector(torch.cross(lateral, up, dim=-1))
    center = (
        person_xyz[:, SPINE_BASE] + person_xyz[:, SPINE_SHOULDER]
    ) / 2.0
    return forward, up, center, up_confidence


def _direction_change(
    direction: torch.Tensor,
    up_reference: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    turn_cos = torch.ones(
        (*direction.shape[:-1], 1),
        dtype=direction.dtype,
        device=direction.device,
    )
    turn_sin = torch.zeros_like(turn_cos)

    if direction.shape[0] > 1:
        pair_mask = valid_mask[1:] & valid_mask[:-1]
        current = direction[1:]
        previous = direction[:-1]
        pair_cos = (previous * current).sum(dim=-1, keepdim=True)
        pair_sin = (
            torch.cross(previous, current, dim=-1) * up_reference[1:]
        ).sum(dim=-1, keepdim=True)
        turn_cos[1:] = torch.where(pair_mask.unsqueeze(-1), pair_cos, turn_cos[1:])
        turn_sin[1:] = torch.where(pair_mask.unsqueeze(-1), pair_sin, turn_sin[1:])

    turn_cos[~valid_mask] = 0.0
    turn_sin[~valid_mask] = 0.0
    return turn_cos.clamp(-1.0, 1.0), turn_sin.clamp(-1.0, 1.0)


def _horizontal_projection(
    vector: torch.Tensor,
    up_reference: torch.Tensor,
) -> torch.Tensor:
    return vector - (
        (vector * up_reference).sum(dim=-1, keepdim=True) * up_reference
    )


def _project_horizontal(
    vector: torch.Tensor,
    up_reference: torch.Tensor,
) -> torch.Tensor:
    return _normalize_vector(_horizontal_projection(vector, up_reference))


def build_orientation_stream(
    raw_x: torch.Tensor,
    person_mask: torch.Tensor,
    joint_confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    interaction_mask = person_mask[:, 0] & person_mask[:, 1]
    forward1, up1, center1, up_confidence1 = _build_body_orientation(
        raw_x[:, 0],
        joint_confidence[:, 0],
    )
    forward2, up2, center2, up_confidence2 = _build_body_orientation(
        raw_x[:, 1],
        joint_confidence[:, 1],
    )

    up_reference = _normalize_vector(
        up1 * up_confidence1.unsqueeze(-1)
        + up2 * up_confidence2.unsqueeze(-1)
    )
    horizontal_delta = _horizontal_projection(center2 - center1, up_reference)
    distance = torch.linalg.norm(horizontal_delta, dim=-1, keepdim=True)
    direction12 = _normalize_vector(horizontal_delta)
    right12 = _normalize_vector(
        torch.cross(up_reference, direction12, dim=-1)
    )
    forward1 = _project_horizontal(forward1, up_reference)
    forward2 = _project_horizontal(forward2, up_reference)

    token_confidence = compute_orientation_token_confidence(joint_confidence)
    common_mask = (
        interaction_mask
        & (up_reference.abs().sum(dim=-1) > 0.0)
        & (direction12.abs().sum(dim=-1) > 0.0)
        & (right12.abs().sum(dim=-1) > 0.0)
    )
    person1_mask = (
        common_mask
        & (forward1.abs().sum(dim=-1) > 0.0)
        & (token_confidence[:, 0] > 0.0)
    )
    person2_mask = (
        common_mask
        & (forward2.abs().sum(dim=-1) > 0.0)
        & (token_confidence[:, 1] > 0.0)
    )
    line_mask = common_mask & (token_confidence[:, 2] > 0.0)
    relative_mask = (
        person1_mask
        & person2_mask
        & (token_confidence[:, 3] > 0.0)
    )

    person1_static = torch.cat(
        [
            (forward1 * direction12).sum(dim=-1, keepdim=True),
            (forward1 * right12).sum(dim=-1, keepdim=True),
        ],
        dim=-1,
    ).clamp(-1.0, 1.0)
    person2_static = torch.cat(
        [
            (forward2 * -direction12).sum(dim=-1, keepdim=True),
            (forward2 * -right12).sum(dim=-1, keepdim=True),
        ],
        dim=-1,
    ).clamp(-1.0, 1.0)
    relative_static = torch.cat(
        [
            (forward1 * forward2).sum(dim=-1, keepdim=True),
            (
                torch.cross(forward1, forward2, dim=-1) * up_reference
            ).sum(dim=-1, keepdim=True),
        ],
        dim=-1,
    ).clamp(-1.0, 1.0)
    turn_cos, turn_sin = _direction_change(
        direction12,
        up_reference,
        line_mask,
    )

    person1_token = torch.cat(
        [person1_static, compute_velocity(person1_static, person1_mask)],
        dim=-1,
    )
    person2_token = torch.cat(
        [person2_static, compute_velocity(person2_static, person2_mask)],
        dim=-1,
    )
    line_token = torch.cat(
        [distance, compute_velocity(distance, line_mask), turn_cos, turn_sin],
        dim=-1,
    )
    relative_token = torch.cat(
        [relative_static, compute_velocity(relative_static, relative_mask)],
        dim=-1,
    )

    orientation_mask = torch.stack(
        [person1_mask, person2_mask, line_mask, relative_mask],
        dim=-1,
    )
    orientation = torch.stack(
        [person1_token, person2_token, line_token, relative_token],
        dim=1,
    )
    orientation[~orientation_mask] = 0.0
    return orientation.contiguous(), orientation_mask.contiguous()


def _make_relation_tokens(
    rel: torch.Tensor,
    valid_mask: torch.Tensor,
    last_feature: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build relation, distance, velocity and one extra feature."""
    dist = torch.linalg.norm(rel, dim=-1, keepdim=True)
    velocity = compute_velocity(rel, valid_mask)

    if last_feature is None:
        last_feature = torch.zeros((*rel.shape[:-1], 1), dtype=rel.dtype, device=rel.device)

    return torch.cat([rel, dist, velocity, last_feature], dim=-1)


def build_interaction_stream(
    raw_x: torch.Tensor,
    person_mask: torch.Tensor,
) -> torch.Tensor:
    """Return interaction features with shape [T, 51, 8]."""
    interaction_mask = person_mask[:, 0] & person_mask[:, 1]
    x = normalize_for_interaction(raw_x, person_mask)

    # Person-2 joint minus person-1 joint.
    joint_rel = x[:, 1, :, :] - x[:, 0, :, :]
    joint_tokens = _make_relation_tokens(joint_rel, interaction_mask)

    # Extra root-to-root token.
    root_rel = joint_rel[:, 0:1, :]
    root_token = _make_relation_tokens(root_rel, interaction_mask)

    # Person-2 bone minus person-1 bone.
    bones = compute_bone_vectors(x)
    bone_rel = bones[:, 1, :, :] - bones[:, 0, :, :]

    bone1 = bones[:, 0, :, :]
    bone2 = bones[:, 1, :, :]
    bone_cos = (
        (bone1 * bone2).sum(dim=-1, keepdim=True)
        / (
            torch.linalg.norm(bone1, dim=-1, keepdim=True)
            * torch.linalg.norm(bone2, dim=-1, keepdim=True)
        ).clamp_min(1e-6)
    ).clamp(min=-1.0, max=1.0)

    bone_tokens = _make_relation_tokens(bone_rel, interaction_mask, last_feature=bone_cos)

    interaction = torch.cat(
        [root_token, joint_tokens, bone_tokens],
        dim=1,
    )
    interaction[~interaction_mask] = 0.0
    return interaction.contiguous()
