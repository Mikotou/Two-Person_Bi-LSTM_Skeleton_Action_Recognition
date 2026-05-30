import torch

from bone_feature import compute_bone_vectors
from feature_utils import compute_velocity, normalize_for_interaction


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
) -> tuple[torch.Tensor, torch.Tensor]:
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

    interaction = torch.cat([root_token, joint_tokens, bone_tokens], dim=1)
    interaction[~interaction_mask] = 0.0
    return interaction.contiguous(), interaction_mask.contiguous()
