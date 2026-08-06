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


def compute_relative_orientation_confidence(
    joint_confidence: torch.Tensor,
) -> torch.Tensor:
    orientation_confidence, _, _, _ = _body_orientation_confidence(joint_confidence)
    return torch.minimum(
        orientation_confidence[..., 0],
        orientation_confidence[..., 1],
    ).unsqueeze(-1)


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


def _project_horizontal(
    vector: torch.Tensor,
    up_reference: torch.Tensor,
) -> torch.Tensor:
    projection = vector - (
        (vector * up_reference).sum(dim=-1, keepdim=True) * up_reference
    )
    return _normalize_vector(projection)


def _build_orientation_token(
    raw_x: torch.Tensor,
    joint_confidence: torch.Tensor,
    interaction_mask: torch.Tensor,
) -> torch.Tensor:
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
    direction12 = _project_horizontal(center2 - center1, up_reference)
    forward1 = _project_horizontal(forward1, up_reference)
    forward2 = _project_horizontal(forward2, up_reference)

    face1 = (forward1 * direction12).sum(dim=-1, keepdim=True)
    face2 = (forward2 * -direction12).sum(dim=-1, keepdim=True)
    alignment = (forward1 * forward2).sum(dim=-1, keepdim=True)
    yaw_sin = (
        torch.cross(forward1, forward2, dim=-1) * up_reference
    ).sum(dim=-1, keepdim=True)

    orientation = torch.cat([face1, face2, alignment, yaw_sin], dim=-1)
    orientation = orientation.clamp(min=-1.0, max=1.0)
    orientation_confidence = compute_relative_orientation_confidence(
        joint_confidence
    ).squeeze(-1)
    orientation_mask = (
        interaction_mask
        & (orientation_confidence > 0.0)
        & (up_reference.abs().sum(dim=-1) > 0.0)
        & (direction12.abs().sum(dim=-1) > 0.0)
        & (forward1.abs().sum(dim=-1) > 0.0)
        & (forward2.abs().sum(dim=-1) > 0.0)
    )
    orientation_velocity = compute_velocity(orientation, orientation_mask)
    orientation_token = torch.cat(
        [orientation, orientation_velocity],
        dim=-1,
    ).unsqueeze(1)
    orientation_token[~orientation_mask] = 0.0
    return orientation_token.contiguous()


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
    joint_confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return interaction features with shape [T, 52, 8]."""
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
    orientation_token = _build_orientation_token(
        raw_x,
        joint_confidence,
        interaction_mask,
    )

    interaction = torch.cat(
        [root_token, joint_tokens, bone_tokens, orientation_token],
        dim=1,
    )
    interaction[~interaction_mask] = 0.0
    return interaction.contiguous(), interaction_mask.contiguous()
