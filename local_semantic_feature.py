import torch
import torch.nn as nn


PAIR_RELATIONS_1BASED = (
    # Forearm and hand geometry.
    (7, 8), (8, 22), (8, 23),
    (11, 12), (12, 24), (12, 25),
    # Cross-hand and hand-to-body relations.
    (8, 12),
    (8, 4), (12, 4),
    (8, 3), (12, 3),
    (8, 21), (12, 21),
    (8, 1), (12, 1),
    (8, 13), (8, 17), (12, 13), (12, 17),
    (8, 15), (8, 19), (12, 15), (12, 19),
    (8, 16), (8, 20), (12, 16), (12, 20),
)

ANGLE_RELATIONS_1BASED = (
    (5, 6, 7),
    (9, 10, 11),
    (6, 7, 22),
    (10, 11, 24),
    (14, 15, 16),
    (18, 19, 20),
)

PAIR_RELATIONS = tuple(
    (source - 1, target - 1)
    for source, target in PAIR_RELATIONS_1BASED
)
ANGLE_RELATIONS = tuple(
    (a - 1, b - 1, c - 1)
    for a, b, c in ANGLE_RELATIONS_1BASED
)

PAIR_RELATION_COUNT = len(PAIR_RELATIONS)
ANGLE_RELATION_COUNT = len(ANGLE_RELATIONS)
LOCAL_RELATION_COUNT = PAIR_RELATION_COUNT + ANGLE_RELATION_COUNT
LOCAL_RELATION_DIM = 8


def _normalize_vector(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.linalg.norm(x, dim=-1, keepdim=True)
    return x / norm.clamp_min(1e-6), norm.squeeze(-1) > 1e-6


def _temporal_difference(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    difference = torch.zeros_like(x)
    if x.shape[1] <= 1:
        return difference

    pair_mask = valid_mask[:, 1:] & valid_mask[:, :-1]
    difference[:, 1:] = torch.where(
        pair_mask.unsqueeze(-1),
        x[:, 1:] - x[:, :-1],
        torch.zeros_like(x[:, 1:]),
    )
    return difference


class LocalSemanticTokenBuilder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        pair_source, pair_target = zip(*PAIR_RELATIONS)
        angle_a, angle_b, angle_c = zip(*ANGLE_RELATIONS)
        self.register_buffer(
            "pair_source_ids",
            torch.tensor(pair_source, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "pair_target_ids",
            torch.tensor(pair_target, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "angle_a_ids",
            torch.tensor(angle_a, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "angle_b_ids",
            torch.tensor(angle_b, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "angle_c_ids",
            torch.tensor(angle_c, dtype=torch.long),
            persistent=False,
        )

    def _build_pair_tokens(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        joint_confidence: torch.Tensor,
        person_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source_position = position.index_select(-2, self.pair_source_ids)
        target_position = position.index_select(-2, self.pair_target_ids)
        source_velocity = velocity.index_select(-2, self.pair_source_ids)
        target_velocity = velocity.index_select(-2, self.pair_target_ids)

        relative_position = target_position - source_position
        distance = torch.linalg.norm(relative_position, dim=-1, keepdim=True)
        relative_velocity = target_velocity - source_velocity

        source_confidence = joint_confidence.index_select(-1, self.pair_source_ids)
        target_confidence = joint_confidence.index_select(-1, self.pair_target_ids)
        confidence = torch.minimum(source_confidence, target_confidence)
        valid_mask = person_mask.unsqueeze(-1) & (confidence > 0.0)
        distance_change = _temporal_difference(distance, valid_mask)

        tokens = torch.cat(
            [relative_position, distance, relative_velocity, distance_change],
            dim=-1,
        )
        tokens = tokens * valid_mask.unsqueeze(-1).to(tokens.dtype)
        return tokens, valid_mask, confidence * valid_mask.to(confidence.dtype)

    def _build_angle_tokens(
        self,
        position: torch.Tensor,
        joint_confidence: torch.Tensor,
        person_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        point_a = position.index_select(-2, self.angle_a_ids)
        point_b = position.index_select(-2, self.angle_b_ids)
        point_c = position.index_select(-2, self.angle_c_ids)

        direction_a, direction_a_valid = _normalize_vector(point_a - point_b)
        direction_c, direction_c_valid = _normalize_vector(point_c - point_b)
        angle_cosine = (
            (direction_a * direction_c)
            .sum(dim=-1, keepdim=True)
            .clamp(-1.0, 1.0)
        )

        confidence_a = joint_confidence.index_select(-1, self.angle_a_ids)
        confidence_b = joint_confidence.index_select(-1, self.angle_b_ids)
        confidence_c = joint_confidence.index_select(-1, self.angle_c_ids)
        confidence = torch.minimum(
            torch.minimum(confidence_a, confidence_b),
            confidence_c,
        )
        valid_mask = (
            person_mask.unsqueeze(-1)
            & direction_a_valid
            & direction_c_valid
            & (confidence > 0.0)
        )
        angle_change = _temporal_difference(angle_cosine, valid_mask)

        tokens = torch.cat(
            [direction_a, direction_c, angle_cosine, angle_change],
            dim=-1,
        )
        tokens = tokens * valid_mask.unsqueeze(-1).to(tokens.dtype)
        return tokens, valid_mask, confidence * valid_mask.to(confidence.dtype)

    def forward(
        self,
        joint: torch.Tensor,
        joint_confidence: torch.Tensor,
        person_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if joint.ndim != 5 or joint.shape[-3:] != (2, 25, 6):
            raise ValueError(f"Expected local joint [B, T, 2, 25, 6], got {tuple(joint.shape)}")
        if joint_confidence.shape != joint.shape[:-1]:
            raise ValueError(
                "Joint confidence shape should match local joint without channels, "
                f"got {tuple(joint_confidence.shape)} and {tuple(joint.shape)}"
            )
        if person_mask.shape != joint.shape[:3]:
            raise ValueError(
                f"Expected person mask {tuple(joint.shape[:3])}, got {tuple(person_mask.shape)}"
            )

        position = joint[..., :3]
        velocity = joint[..., 3:6]
        joint_confidence = joint_confidence.to(joint.dtype).clamp(0.0, 1.0)
        person_mask = person_mask.bool()

        pair_tokens, pair_mask, pair_confidence = self._build_pair_tokens(
            position,
            velocity,
            joint_confidence,
            person_mask,
        )
        angle_tokens, angle_mask, angle_confidence = self._build_angle_tokens(
            position,
            joint_confidence,
            person_mask,
        )

        tokens = torch.cat([pair_tokens, angle_tokens], dim=-2)
        valid_mask = torch.cat([pair_mask, angle_mask], dim=-1)
        confidence = torch.cat([pair_confidence, angle_confidence], dim=-1)
        return tokens.contiguous(), valid_mask.contiguous(), confidence.contiguous()
