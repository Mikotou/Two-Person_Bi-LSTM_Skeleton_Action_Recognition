import torch

from feature_utils import compute_velocity, normalize_for_joint_bone


def build_joint_stream(
    raw_x: torch.Tensor,
    person_mask: torch.Tensor,
    joint_confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return joint xyz plus velocity."""
    joint_xyz = normalize_for_joint_bone(raw_x, person_mask, joint_confidence)
    joint_vel = compute_velocity(joint_xyz, person_mask)
    joint = torch.cat([joint_xyz, joint_vel], dim=-1)
    joint[~person_mask] = 0.0
    return joint.contiguous(), joint_xyz
