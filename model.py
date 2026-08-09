from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from bone_feature import NTU_BONE_PAIRS
from interaction_feature import compute_orientation_token_confidence
from local_semantic_feature import (
    LOCAL_RELATION_COUNT,
    LOCAL_RELATION_DIM,
    PAIR_RELATION_COUNT,
    LocalSemanticTokenBuilder,
)


def _validate_attention_dimensions(d_model: int, num_heads: int) -> None:
    if d_model <= 0:
        raise ValueError(f"d_model must be positive, got {d_model}")
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")
    if d_model % num_heads != 0:
        raise ValueError(
            f"d_model must be divisible by num_heads, got d_model={d_model}, "
            f"num_heads={num_heads}"
        )


def _masked_attention_pool(
    weighted_features: torch.Tensor,
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool valid positions with normalized attention scores."""
    valid_mask = valid_mask.bool()
    has_valid = valid_mask.any(dim=1)
    masked_scores = scores.masked_fill(~valid_mask, -1e9)
    masked_scores = torch.where(
        has_valid.unsqueeze(1),
        masked_scores,
        torch.zeros_like(masked_scores),
    )

    weights = torch.softmax(masked_scores, dim=1) * valid_mask.float()
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

    pooled = torch.sum(weighted_features * weights.unsqueeze(-1), dim=1)
    pooled = torch.where(
        has_valid.unsqueeze(1),
        pooled,
        torch.zeros_like(pooled),
    )
    return pooled, weights


class TemporalAttention(nn.Module):
    """Convert temporal features [B, T, H] into one sequence feature [B, H]."""

    def __init__(self, hidden_size: int, attn_size: int = 128) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, attn_size),
            nn.Tanh(),
            nn.Linear(attn_size, 1),
        )

    def forward(
        self,
        outputs: torch.Tensor,
        valid_mask: torch.Tensor,
        confidence: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(outputs).squeeze(-1)  # [B, T]
        if confidence is not None:
            if confidence.shape != valid_mask.shape:
                raise ValueError(
                    f"Expected temporal confidence {tuple(valid_mask.shape)}, "
                    f"got {tuple(confidence.shape)}"
                )
            confidence = confidence.to(outputs.dtype).clamp(0.0, 1.0)
            scores = scores + torch.log(confidence.clamp_min(1e-6))
        return _masked_attention_pool(outputs, scores, valid_mask)


class SelfAttentionPooling(nn.Module):
    """
    token self-attention + attention pooling.

    Applied independently to each frame:
        input:  [B, T, N, C]
        output: [B, T, D]

    It includes token identity embeddings:
    - absolute token embedding: distinguishes token positions in a stream;
    - local id embedding: distinguishes joint/bone/relation index;
    - person embedding: distinguishes person-1 and person-2 tokens;
    - type embedding: distinguishes root/joint/bone interaction relation types.

    """

    def __init__(
        self,
        in_channels: int,
        num_tokens: int,
        d_model: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_absolute_token_embedding: bool = True,
        local_ids: Sequence[int] | torch.Tensor | None = None,
        local_num_embeddings: int | None = None,
        person_ids: Sequence[int] | torch.Tensor | None = None,
        person_num_embeddings: int | None = None,
        type_ids: Sequence[int] | torch.Tensor | None = None,
        type_num_embeddings: int | None = None,
    ) -> None:
        super().__init__()
        _validate_attention_dimensions(d_model, num_heads)

        self.in_channels = in_channels
        self.num_tokens = num_tokens
        self.d_model = d_model

        self.input_proj = nn.Linear(in_channels, d_model)

        if use_absolute_token_embedding:
            self.absolute_token_embedding = nn.Parameter(torch.zeros(1, num_tokens, d_model))
            nn.init.trunc_normal_(self.absolute_token_embedding, std=0.02)
        else:
            self.register_parameter("absolute_token_embedding", None)

        self.local_embedding = None
        if local_ids is not None:
            local_ids = torch.as_tensor(local_ids, dtype=torch.long)
            if local_ids.numel() != num_tokens:
                raise ValueError(f"local_ids length should be {num_tokens}, got {local_ids.numel()}")
            if local_num_embeddings is None:
                local_num_embeddings = int(local_ids.max().item()) + 1
            self.register_buffer("local_ids", local_ids, persistent=False)
            self.local_embedding = nn.Embedding(local_num_embeddings, d_model)
        else:
            self.register_buffer("local_ids", torch.empty(0, dtype=torch.long), persistent=False)

        self.person_embedding = None
        if person_ids is not None:
            person_ids = torch.as_tensor(person_ids, dtype=torch.long)
            if person_ids.numel() != num_tokens:
                raise ValueError(f"person_ids length should be {num_tokens}, got {person_ids.numel()}")
            if person_num_embeddings is None:
                person_num_embeddings = int(person_ids.max().item()) + 1
            self.register_buffer("person_ids", person_ids, persistent=False)
            self.person_embedding = nn.Embedding(person_num_embeddings, d_model)
        else:
            self.register_buffer("person_ids", torch.empty(0, dtype=torch.long), persistent=False)

        self.type_embedding = None
        if type_ids is not None:
            type_ids = torch.as_tensor(type_ids, dtype=torch.long)
            if type_ids.numel() != num_tokens:
                raise ValueError(f"type_ids length should be {num_tokens}, got {type_ids.numel()}")
            if type_num_embeddings is None:
                type_num_embeddings = int(type_ids.max().item()) + 1
            self.register_buffer("type_ids", type_ids, persistent=False)
            self.type_embedding = nn.Embedding(type_num_embeddings, d_model)
        else:
            self.register_buffer("type_ids", torch.empty(0, dtype=torch.long), persistent=False)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.pool_score = nn.Sequential(
            nn.Linear(d_model, max(d_model // 2, 1)),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(max(d_model // 2, 1), 1),
        )

    def _add_token_identity_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T, N, D]
        if self.absolute_token_embedding is not None:
            x = x + self.absolute_token_embedding

        if self.local_embedding is not None:
            x = x + self.local_embedding(self.local_ids).unsqueeze(0)

        if self.person_embedding is not None:
            x = x + self.person_embedding(self.person_ids).unsqueeze(0)

        if self.type_embedding is not None:
            x = x + self.type_embedding(self.type_ids).unsqueeze(0)

        return x

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        token_confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        tokens:           [B, T, N, C]
        token_mask:       [B, T, N], True means valid token.
        token_confidence: [B, T, N].

        return:
            pooled:     [B, T, D]
            pool_alpha: [B, T, N]
        """
        B, T, N, C = tokens.shape
        if N != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} tokens, got {N}")
        if C != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {C}")

        token_mask = token_mask.bool()
        token_confidence = token_confidence.to(tokens.dtype).clamp(0.0, 1.0)
        flat_tokens = tokens.reshape(B * T, N, C)
        flat_confidence = token_confidence.reshape(B * T, N)
        flat_mask = token_mask.reshape(B * T, N) & (flat_confidence > 0.0)
        flat_has_valid = flat_mask.any(dim=1)  # [B*T]

        x = self.input_proj(flat_tokens)
        x = self._add_token_identity_embeddings(x)
        x = x * flat_confidence.unsqueeze(-1)

        # MultiheadAttention treats True in key_padding_mask as invalid.
        # It can produce NaN when all tokens are masked. For empty rows,
        # temporarily unmask all tokens and zero the output after pooling.
        key_padding_mask = ~flat_mask
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[~flat_has_valid] = False

        # need_weights=False saves memory during training. Token importance is
        # still available from pool_alpha.
        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        x = self.norm(x + self.dropout(attn_out))

        pool_scores = self.pool_score(x).squeeze(-1)
        pool_scores = pool_scores + torch.log(flat_confidence.clamp_min(1e-6))
        pooled, pool_alpha = _masked_attention_pool(
            x,
            pool_scores,
            flat_mask,
        )

        pooled = pooled.reshape(B, T, self.d_model)
        pool_alpha = pool_alpha.reshape(B, T, N)

        return pooled, pool_alpha


class OrientationSelfAttentionPooling(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_tokens: int,
        d_model: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        _validate_attention_dimensions(d_model, num_heads)

        self.in_channels = int(in_channels)
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        self.token_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.in_channels, self.d_model),
                    nn.LayerNorm(self.d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.d_model, self.d_model),
                )
                for _ in range(self.num_tokens)
            ]
        )
        self.self_attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(dropout)
        self.pool_score = nn.Sequential(
            nn.Linear(self.d_model, max(self.d_model // 2, 1)),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(max(self.d_model // 2, 1), 1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        token_confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, N, C = tokens.shape
        if N != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} tokens, got {N}")
        if C != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {C}")

        token_mask = token_mask.bool()
        token_confidence = token_confidence.to(tokens.dtype).clamp(0.0, 1.0)
        flat_confidence = token_confidence.reshape(B * T, N)
        flat_mask = token_mask.reshape(B * T, N) & (flat_confidence > 0.0)
        flat_has_valid = flat_mask.any(dim=1)

        x = torch.stack(
            [
                projection(tokens[:, :, token_idx])
                for token_idx, projection in enumerate(self.token_projections)
            ],
            dim=2,
        ).reshape(B * T, N, self.d_model)
        x = x * flat_confidence.unsqueeze(-1)

        key_padding_mask = ~flat_mask
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[~flat_has_valid] = False

        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm(x + self.dropout(attn_out))

        pool_scores = self.pool_score(x).squeeze(-1)
        pool_scores = pool_scores + torch.log(flat_confidence.clamp_min(1e-6))
        pooled, pool_alpha = _masked_attention_pool(
            x,
            pool_scores,
            flat_mask,
        )
        return (
            pooled.reshape(B, T, self.d_model),
            pool_alpha.reshape(B, T, N),
        )


class StreamSelfAttentionFusion(nn.Module):
    """
    Self-attention among four stream tokens in each frame.

    It returns a fused frame feature, but the final temporal input also keeps
    the original stream features via concat fusion.
    """

    def __init__(self, d_model: int = 64, num_heads: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        _validate_attention_dimensions(d_model, num_heads)

        self.stream_embedding = nn.Parameter(torch.zeros(1, 4, d_model))
        nn.init.trunc_normal_(self.stream_embedding, std=0.02)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.pool_score = nn.Sequential(
            nn.Linear(d_model, max(d_model // 2, 1)),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(max(d_model // 2, 1), 1),
        )

    def forward(
        self,
        joint_frame: torch.Tensor,
        bone_frame: torch.Tensor,
        interaction_frame: torch.Tensor,
        orientation_frame: torch.Tensor,
        frame_mask: torch.Tensor,
        interaction_mask: torch.Tensor,
        orientation_frame_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = joint_frame.shape

        streams = torch.stack(
            [joint_frame, bone_frame, interaction_frame, orientation_frame],
            dim=2,
        )
        streams = streams + self.stream_embedding.view(1, 1, 4, D)

        flat_streams = streams.reshape(B * T, 4, D)

        stream_mask = torch.stack(
            [
                frame_mask,
                frame_mask,
                frame_mask & interaction_mask.bool(),
                frame_mask & orientation_frame_mask.bool(),
            ],
            dim=2,
        )
        flat_mask = stream_mask.reshape(B * T, 4)
        flat_has_valid = flat_mask.any(dim=1)

        key_padding_mask = ~flat_mask
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[~flat_has_valid] = False

        attn_out, _ = self.self_attn(
            flat_streams,
            flat_streams,
            flat_streams,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm(flat_streams + self.dropout(attn_out))

        fused, alpha = _masked_attention_pool(
            x,
            self.pool_score(x).squeeze(-1),
            flat_mask,
        )

        fused = fused.reshape(B, T, D)
        alpha = alpha.reshape(B, T, 4)

        return fused, alpha


class BiLSTMTemporalEncoder(nn.Module):
    """
    A single shared temporal encoder after stream fusion.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.num_directions = 2 if bidirectional else 1
        self.output_size = hidden_size * self.num_directions

        self.input_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.temporal_attention = TemporalAttention(self.output_size, attn_size=hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[1]
        x = self.input_norm(x)

        packed = pack_padded_sequence(
            x,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T)

        context, alpha = self.temporal_attention(outputs, frame_mask)
        return context, alpha


class LocalSemanticCrossAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        _validate_attention_dimensions(d_model, num_heads)
        if ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be positive, got {ffn_dim}")

        self.relation_in_channels = LOCAL_RELATION_DIM
        self.joint_in_channels = 6
        self.num_relations = LOCAL_RELATION_COUNT
        self.num_joints = 25
        self.d_model = int(d_model)

        self.relation_projection = nn.Linear(self.relation_in_channels, self.d_model)
        self.relation_embedding = nn.Embedding(self.num_relations, self.d_model)
        self.relation_type_embedding = nn.Embedding(2, self.d_model)
        self.joint_projection = nn.Linear(self.joint_in_channels, self.d_model)
        self.joint_embedding = nn.Embedding(self.num_joints, self.d_model)

        relation_type_ids = [0] * PAIR_RELATION_COUNT + [1] * (
            self.num_relations - PAIR_RELATION_COUNT
        )
        self.register_buffer(
            "relation_ids",
            torch.arange(self.num_relations, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "relation_type_ids",
            torch.tensor(relation_type_ids, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "joint_ids",
            torch.arange(self.num_joints, dtype=torch.long),
            persistent=False,
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(self.d_model)
        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, self.d_model),
        )

    def forward(
        self,
        relation_tokens: torch.Tensor,
        joint_tokens: torch.Tensor,
        relation_mask: torch.Tensor,
        relation_confidence: torch.Tensor,
        joint_confidence: torch.Tensor,
        person_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, P, R, relation_channels = relation_tokens.shape
        if R != self.num_relations or relation_channels != self.relation_in_channels:
            raise ValueError(
                f"Expected relation tokens [B, T, P, {self.num_relations}, "
                f"{self.relation_in_channels}], got {tuple(relation_tokens.shape)}"
            )
        if joint_tokens.shape != (B, T, P, self.num_joints, self.joint_in_channels):
            raise ValueError(
                f"Expected joint tokens [B, T, P, {self.num_joints}, "
                f"{self.joint_in_channels}], got {tuple(joint_tokens.shape)}"
            )
        if relation_mask.shape != relation_tokens.shape[:-1]:
            raise ValueError(
                f"Expected relation mask {tuple(relation_tokens.shape[:-1])}, "
                f"got {tuple(relation_mask.shape)}"
            )
        if relation_confidence.shape != relation_tokens.shape[:-1]:
            raise ValueError(
                f"Expected relation confidence {tuple(relation_tokens.shape[:-1])}, "
                f"got {tuple(relation_confidence.shape)}"
            )
        if joint_confidence.shape != joint_tokens.shape[:-1]:
            raise ValueError(
                f"Expected joint confidence {tuple(joint_tokens.shape[:-1])}, "
                f"got {tuple(joint_confidence.shape)}"
            )
        if person_mask.shape != joint_tokens.shape[:3]:
            raise ValueError(
                f"Expected person mask {tuple(joint_tokens.shape[:3])}, "
                f"got {tuple(person_mask.shape)}"
            )

        relation_mask = relation_mask.bool()
        relation_confidence = relation_confidence.to(relation_tokens.dtype).clamp(0.0, 1.0)
        joint_confidence = joint_confidence.to(joint_tokens.dtype).clamp(0.0, 1.0)
        joint_mask = person_mask.bool().unsqueeze(-1) & (joint_confidence > 0.0)

        query = self.relation_projection(relation_tokens)
        query = query + self.relation_embedding(self.relation_ids).view(1, 1, 1, R, self.d_model)
        query = query + self.relation_type_embedding(self.relation_type_ids).view(
            1, 1, 1, R, self.d_model
        )
        query = query * relation_confidence.unsqueeze(-1)

        joint_context = self.joint_projection(joint_tokens)
        joint_context = joint_context + self.joint_embedding(self.joint_ids).view(
            1, 1, 1, self.num_joints, self.d_model
        )
        joint_context = joint_context * joint_confidence.unsqueeze(-1)

        flat_query = query.reshape(B * T * P, R, self.d_model)
        flat_joint = joint_context.reshape(B * T * P, self.num_joints, self.d_model)
        flat_joint_mask = joint_mask.reshape(B * T * P, self.num_joints)
        flat_has_joint = flat_joint_mask.any(dim=1)
        key_padding_mask = ~flat_joint_mask
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[~flat_has_joint] = False

        attended, _ = self.cross_attention(
            flat_query,
            flat_joint,
            flat_joint,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        encoded = self.attention_norm(flat_query + self.dropout(attended))
        encoded = self.ffn_norm(encoded + self.dropout(self.ffn(encoded)))

        flat_relation_mask = relation_mask.reshape(B * T * P, R)
        encoded = encoded * flat_relation_mask.unsqueeze(-1).to(encoded.dtype)
        return encoded.reshape(B, T, P, R, self.d_model)


class LocalRelationAttentionPooling(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        hidden_size = max(d_model // 2, 1)
        self.score = nn.Sequential(
            nn.Linear(d_model, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        relation_mask: torch.Tensor,
        relation_confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, P, R, D = tokens.shape
        if relation_mask.shape != tokens.shape[:-1]:
            raise ValueError(
                f"Expected relation mask {tuple(tokens.shape[:-1])}, "
                f"got {tuple(relation_mask.shape)}"
            )
        if relation_confidence.shape != tokens.shape[:-1]:
            raise ValueError(
                f"Expected relation confidence {tuple(tokens.shape[:-1])}, "
                f"got {tuple(relation_confidence.shape)}"
            )
        flat_tokens = tokens.reshape(B * T * P, R, D)
        flat_mask = relation_mask.reshape(B * T * P, R).bool()
        flat_confidence = relation_confidence.reshape(B * T * P, R).to(tokens.dtype)

        scores = self.score(flat_tokens).squeeze(-1)
        scores = scores + torch.log(flat_confidence.clamp_min(1e-6))
        pooled, alpha = _masked_attention_pool(flat_tokens, scores, flat_mask)
        frame_confidence = torch.sum(alpha * flat_confidence, dim=1)
        return (
            pooled.reshape(B, T, P, D),
            alpha.reshape(B, T, P, R),
            frame_confidence.reshape(B, T, P),
        )


class SlidingWindowLocalBiLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        window_size: int,
        window_stride: int,
        window_samples: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_layers <= 0:
            raise ValueError("Local BiLSTM hidden size and layer count must be positive.")
        if window_size <= 0 or window_stride <= 0 or window_samples <= 0:
            raise ValueError("Local window settings must be positive.")
        if window_stride > window_size:
            raise ValueError("Local window stride cannot exceed window size.")
        if window_samples > window_size:
            raise ValueError("Local window samples cannot exceed window size.")

        self.input_size = int(input_size)
        self.output_size = 2 * int(hidden_size)
        self.window_size = int(window_size)
        self.window_stride = int(window_stride)
        self.window_samples = int(window_samples)

        self.input_norm = nn.LayerNorm(self.input_size)
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(dropout)
        self.window_temporal_attention = TemporalAttention(
            hidden_size=self.output_size,
            attn_size=self.output_size,
        )
        self.window_attention = TemporalAttention(
            hidden_size=self.output_size,
            attn_size=self.output_size,
        )

    def forward(
        self,
        frames: torch.Tensor,
        frame_mask: torch.Tensor,
        frame_confidence: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if frames.ndim != 4:
            raise ValueError(f"Expected local frames [B, T, P, D], got {tuple(frames.shape)}")
        B, T, P, D = frames.shape
        if D != self.input_size:
            raise ValueError(f"Expected local feature dimension {self.input_size}, got {D}")
        if frame_mask.shape != frames.shape[:-1]:
            raise ValueError(
                f"Expected local frame mask {tuple(frames.shape[:-1])}, "
                f"got {tuple(frame_mask.shape)}"
            )
        if frame_confidence.shape != frames.shape[:-1]:
            raise ValueError(
                f"Expected local frame confidence {tuple(frames.shape[:-1])}, "
                f"got {tuple(frame_confidence.shape)}"
            )
        if lengths.shape != (B,):
            raise ValueError(f"Expected sequence lengths [{B}], got {tuple(lengths.shape)}")

        device = frames.device
        cpu_lengths = lengths.detach().to(device="cpu", dtype=torch.long)
        if T <= self.window_size:
            max_windows = 1
        else:
            max_windows = (
                T - self.window_size + self.window_stride - 1
            ) // self.window_stride + 1

        window_ids = torch.arange(max_windows)
        window_starts = window_ids * self.window_stride
        extra_frames = (cpu_lengths - self.window_size).clamp_min(0)
        window_counts = torch.where(
            cpu_lengths <= self.window_size,
            torch.ones_like(cpu_lengths),
            (extra_frames + self.window_stride - 1) // self.window_stride + 1,
        )
        valid_windows = window_ids.unsqueeze(0) < window_counts.unsqueeze(1)
        valid_frames = (cpu_lengths.unsqueeze(1) - window_starts.unsqueeze(0)).clamp(
            min=0,
            max=self.window_size,
        )
        valid_frames = valid_frames * valid_windows

        sample_positions = torch.arange(self.window_samples)
        if self.window_samples == 1:
            uniform_offsets = torch.zeros_like(valid_frames).unsqueeze(-1)
        else:
            uniform_offsets = (
                sample_positions.view(1, 1, -1)
                * (valid_frames.unsqueeze(-1) - 1).clamp_min(0)
            ) // (self.window_samples - 1)
        sample_offsets = torch.where(
            valid_frames.unsqueeze(-1) >= self.window_samples,
            uniform_offsets,
            sample_positions.view(1, 1, -1),
        )
        sample_counts = valid_frames.clamp(max=self.window_samples)
        sample_mask = sample_positions.view(1, 1, -1) < sample_counts.unsqueeze(-1)
        sample_indices = window_starts.view(1, -1, 1) + sample_offsets
        sample_indices = sample_indices.clamp(max=T - 1).to(device, non_blocking=True)
        sample_mask = sample_mask.to(device, non_blocking=True)
        valid_windows = valid_windows.to(device, non_blocking=True)

        batch_indices = torch.arange(B, device=device).view(B, 1, 1)
        sampled_frames = frames[batch_indices, sample_indices]
        sampled_mask = frame_mask[batch_indices, sample_indices].bool()
        sampled_mask = sampled_mask & sample_mask.unsqueeze(-1)
        sampled_confidence = frame_confidence[batch_indices, sample_indices]
        sampled_confidence = sampled_confidence.to(frames.dtype).clamp(0.0, 1.0)
        sampled_confidence = sampled_confidence * sampled_mask.to(frames.dtype)
        sampled_frames = sampled_frames * sampled_mask.unsqueeze(-1).to(frames.dtype)

        sequences = sampled_frames.permute(0, 1, 3, 2, 4).reshape(
            B * max_windows * P,
            self.window_samples,
            D,
        )
        sequence_mask = sampled_mask.permute(0, 1, 3, 2).reshape(
            B * max_windows * P,
            self.window_samples,
        )
        sequence_confidence = sampled_confidence.permute(0, 1, 3, 2).reshape(
            B * max_windows * P,
            self.window_samples,
        )
        packed_lengths = sample_counts.unsqueeze(-1).expand(B, max_windows, P)
        packed_lengths = packed_lengths.reshape(-1).clamp_min(1)

        packed = pack_padded_sequence(
            self.input_norm(sequences),
            packed_lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        sequence_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=self.window_samples,
        )
        sequence_output = self.output_dropout(sequence_output)
        sequence_output = sequence_output * sequence_mask.unsqueeze(-1).to(frames.dtype)

        person_window_features, temporal_alpha = self.window_temporal_attention(
            sequence_output,
            sequence_mask,
            confidence=sequence_confidence,
        )
        person_window_confidence = torch.sum(
            temporal_alpha * sequence_confidence,
            dim=-1,
        )
        person_window_features = person_window_features.reshape(
            B,
            max_windows,
            P,
            self.output_size,
        )
        person_window_confidence = person_window_confidence.reshape(B, max_windows, P)
        temporal_alpha = temporal_alpha.reshape(
            B,
            max_windows,
            P,
            self.window_samples,
        )

        valid_people = sequence_mask.any(dim=-1).reshape(B, max_windows, P)
        person_weights = person_window_confidence * valid_people.to(frames.dtype)
        person_weight_sum = person_weights.sum(dim=-1, keepdim=True)
        normalized_person_weights = person_weights / person_weight_sum.clamp_min(1e-6)
        window_features = torch.sum(
            person_window_features * normalized_person_weights.unsqueeze(-1),
            dim=2,
        )
        window_mask = valid_people.any(dim=-1) & valid_windows
        window_confidence = person_weight_sum.squeeze(-1) / valid_people.sum(
            dim=-1
        ).clamp_min(1).to(frames.dtype)

        local_feature, window_alpha = self.window_attention(
            window_features,
            window_mask,
            confidence=window_confidence,
        )
        return local_feature, temporal_alpha, window_alpha


class GatedLateFusion(nn.Module):
    def __init__(self, global_dim: int, local_dim: int) -> None:
        super().__init__()
        self.global_norm = nn.LayerNorm(global_dim)
        self.local_norm = nn.LayerNorm(local_dim)
        self.gate = nn.Linear(global_dim + local_dim + 1, local_dim)

    def forward(
        self,
        global_feature: torch.Tensor,
        local_feature: torch.Tensor,
        has_interaction: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indicator = has_interaction.to(global_feature.dtype).unsqueeze(1)
        normalized_global = self.global_norm(global_feature)
        normalized_local = self.local_norm(local_feature)
        gate = torch.sigmoid(
            self.gate(torch.cat([normalized_global, normalized_local, indicator], dim=1))
        )
        fused = torch.cat([global_feature, gate * local_feature, indicator], dim=1)
        return fused, gate


class DualPathLocalSemanticBiLSTMClassifier(nn.Module):
    """
    Global-local dual-path skeleton action classifier.

    Pipeline:
        Four global streams -> frame fusion -> Bi-LSTM -> temporal attention
        Local relations -> cross-attention -> sliding-window Bi-LSTM -> window attention
        Global and gated local sequence features -> classifier
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_classes: int,
        bidirectional: bool = True,
        dropout: float = 0.0,
        d_model: int = 64,
        self_attn_nhead: int = 4,
        stream_attn_nhead: int = 1,
        local_d_model: int = 64,
        local_attn_nhead: int = 4,
        local_ffn_dim: int = 128,
        local_lstm_hidden_size: int = 32,
        local_lstm_num_layers: int = 1,
        local_window_size: int = 64,
        local_window_stride: int = 32,
        local_window_samples: int = 32,
    ) -> None:
        super().__init__()

        self.joint_num_tokens = 2 * 25
        self.bone_num_tokens = 2 * 25
        self.interaction_num_tokens = 1 + 25 + 25
        self.orientation_num_tokens = 4
        self.joint_in_channels = 6
        self.bone_in_channels = 8
        self.interaction_in_channels = 8
        self.orientation_in_channels = 4
        self.d_model = int(d_model)
        self.local_d_model = int(local_d_model)

        bone_parent_ids = [0] * 25
        for joint_idx, parent_idx in NTU_BONE_PAIRS:
            bone_parent_ids[joint_idx] = parent_idx
        self.register_buffer(
            "bone_parent_ids",
            torch.tensor(bone_parent_ids, dtype=torch.long),
            persistent=False,
        )

        person_ids = [0] * 25 + [1] * 25
        person_joint_ids = list(range(25)) + list(range(25))

        # Interaction tokens:
        #   token 0: root-to-root relation
        #   tokens 1..25: corresponding joint relations
        #   tokens 26..50: corresponding bone relations
        interaction_local_ids = [0] + list(range(25)) + list(range(25))
        interaction_type_ids = [0] + [1] * 25 + [2] * 25

        self.joint_encoder = SelfAttentionPooling(
            in_channels=self.joint_in_channels,
            num_tokens=self.joint_num_tokens,
            d_model=d_model,
            num_heads=self_attn_nhead,
            dropout=dropout,
            local_ids=person_joint_ids,
            local_num_embeddings=25,
            person_ids=person_ids,
            person_num_embeddings=2,
        )

        self.bone_encoder = SelfAttentionPooling(
            in_channels=self.bone_in_channels,
            num_tokens=self.bone_num_tokens,
            d_model=d_model,
            num_heads=self_attn_nhead,
            dropout=dropout,
            local_ids=person_joint_ids,
            local_num_embeddings=25,
            person_ids=person_ids,
            person_num_embeddings=2,
        )

        self.interaction_encoder = SelfAttentionPooling(
            in_channels=self.interaction_in_channels,
            num_tokens=self.interaction_num_tokens,
            d_model=d_model,
            num_heads=self_attn_nhead,
            dropout=dropout,
            local_ids=interaction_local_ids,
            local_num_embeddings=25,
            type_ids=interaction_type_ids,
            type_num_embeddings=3,
        )

        self.orientation_encoder = OrientationSelfAttentionPooling(
            in_channels=self.orientation_in_channels,
            num_tokens=self.orientation_num_tokens,
            d_model=d_model,
            num_heads=self_attn_nhead,
            dropout=dropout,
        )

        self.stream_fusion = StreamSelfAttentionFusion(
            d_model=d_model,
            num_heads=stream_attn_nhead,
            dropout=dropout,
        )

        # Concat fusion keeps each stream-specific feature and the stream-attended
        # fused feature, then projects them back to d_model for the shared Bi-LSTM.
        self.global_frame_projection = nn.Sequential(
            nn.LayerNorm(5 * d_model),
            nn.Linear(5 * d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.global_temporal_encoder = BiLSTMTemporalEncoder(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )

        temporal_dim = self.global_temporal_encoder.output_size

        self.local_token_builder = LocalSemanticTokenBuilder()
        self.local_cross_attention = LocalSemanticCrossAttention(
            d_model=self.local_d_model,
            num_heads=local_attn_nhead,
            ffn_dim=local_ffn_dim,
            dropout=dropout,
        )
        self.local_relation_pooling = LocalRelationAttentionPooling(
            d_model=self.local_d_model,
            dropout=dropout,
        )
        self.local_window_encoder = SlidingWindowLocalBiLSTM(
            input_size=self.local_d_model,
            hidden_size=local_lstm_hidden_size,
            num_layers=local_lstm_num_layers,
            window_size=local_window_size,
            window_stride=local_window_stride,
            window_samples=local_window_samples,
            dropout=dropout,
        )
        local_temporal_dim = self.local_window_encoder.output_size
        self.late_fusion = GatedLateFusion(
            global_dim=temporal_dim,
            local_dim=local_temporal_dim,
        )

        classifier_input_size = temporal_dim + local_temporal_dim + 1
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_input_size),
            nn.Dropout(dropout),
            nn.Linear(classifier_input_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

        self.last_attention: dict[str, torch.Tensor] = {}

    @staticmethod
    def _sequence_mask(
        lengths: torch.Tensor,
        max_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        device_lengths = lengths.to(device, non_blocking=True)
        return torch.arange(max_len, device=device).unsqueeze(0) < device_lengths.unsqueeze(1)

    def _build_global_token_confidence(
        self,
        joint_confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        parent_confidence = joint_confidence.index_select(-1, self.bone_parent_ids)
        bone_confidence = torch.minimum(joint_confidence, parent_confidence)

        joint_token_confidence = joint_confidence.flatten(2)
        bone_token_confidence = bone_confidence.flatten(2)

        joint_relation = torch.minimum(
            joint_confidence[:, :, 0],
            joint_confidence[:, :, 1],
        )
        bone_relation = torch.minimum(
            bone_confidence[:, :, 0],
            bone_confidence[:, :, 1],
        )
        interaction_token_confidence = torch.cat(
            [joint_relation[:, :, 0:1], joint_relation, bone_relation],
            dim=-1,
        )
        orientation_token_confidence = compute_orientation_token_confidence(
            joint_confidence
        )
        return (
            joint_token_confidence,
            bone_token_confidence,
            interaction_token_confidence,
            orientation_token_confidence,
        )

    def forward(self, batch: dict[str, torch.Tensor], lengths: torch.Tensor) -> torch.Tensor:
        global_joint = batch["global_joint"]
        joint_geometry = batch["joint"]
        bone = batch["bone"]
        interaction = batch["interaction"]
        orientation = batch["orientation"]
        person_mask = batch["person_mask"].bool()
        interaction_mask = batch["interaction_mask"].bool()
        orientation_mask = batch["orientation_mask"].bool()
        joint_confidence = batch["joint_confidence"].float().clamp(0.0, 1.0)
        joint_confidence = joint_confidence * person_mask.unsqueeze(-1).float()

        B, T = global_joint.shape[:2]
        frame_mask = self._sequence_mask(lengths, T, global_joint.device)

        joint_tokens = global_joint.reshape(
            B,
            T,
            self.joint_num_tokens,
            self.joint_in_channels,
        )
        bone_tokens = bone.reshape(B, T, self.bone_num_tokens, self.bone_in_channels)

        (
            joint_token_confidence,
            bone_token_confidence,
            interaction_token_confidence,
            orientation_token_confidence,
        ) = self._build_global_token_confidence(joint_confidence)

        joint_token_mask = (
            (joint_token_confidence > 0.0)
            & frame_mask.unsqueeze(-1)
        )
        bone_token_mask = (
            (bone_token_confidence > 0.0)
            & frame_mask.unsqueeze(-1)
        )
        interaction_token_mask = (
            (interaction_token_confidence > 0.0)
            & interaction_mask.unsqueeze(-1)
            & frame_mask.unsqueeze(-1)
        )
        orientation_token_mask = (
            (orientation_token_confidence > 0.0)
            & orientation_mask
            & frame_mask.unsqueeze(-1)
        )

        joint_frame, joint_token_alpha = self.joint_encoder(
            joint_tokens,
            joint_token_mask,
            joint_token_confidence,
        )
        bone_frame, bone_token_alpha = self.bone_encoder(
            bone_tokens,
            bone_token_mask,
            bone_token_confidence,
        )
        interaction_frame, interaction_token_alpha = self.interaction_encoder(
            interaction,
            interaction_token_mask,
            interaction_token_confidence,
        )
        orientation_frame, orientation_token_alpha = self.orientation_encoder(
            orientation,
            orientation_token_mask,
            orientation_token_confidence,
        )
        orientation_frame_mask = orientation_token_mask.any(dim=-1)

        fused_frame, stream_alpha = self.stream_fusion(
            joint_frame=joint_frame,
            bone_frame=bone_frame,
            interaction_frame=interaction_frame,
            orientation_frame=orientation_frame,
            frame_mask=frame_mask,
            interaction_mask=interaction_mask,
            orientation_frame_mask=orientation_frame_mask,
        )

        global_sequence = torch.cat(
            [
                joint_frame,
                bone_frame,
                interaction_frame,
                orientation_frame,
                fused_frame,
            ],
            dim=-1,
        )
        global_sequence = self.global_frame_projection(global_sequence)

        global_feature, global_temporal_alpha = self.global_temporal_encoder(
            global_sequence,
            lengths=lengths,
            frame_mask=frame_mask,
        )

        local_person_mask = person_mask & frame_mask.unsqueeze(-1)
        geometry_confidence = joint_confidence * frame_mask.unsqueeze(-1).unsqueeze(-1)
        (
            local_relation_tokens,
            local_relation_mask,
            local_relation_confidence,
        ) = self.local_token_builder(
            joint_geometry,
            geometry_confidence,
            local_person_mask,
        )
        local_tokens = self.local_cross_attention(
            relation_tokens=local_relation_tokens,
            joint_tokens=joint_geometry,
            relation_mask=local_relation_mask,
            relation_confidence=local_relation_confidence,
            joint_confidence=geometry_confidence,
            person_mask=local_person_mask,
        )
        (
            local_person_frame,
            local_relation_alpha,
            local_person_frame_confidence,
        ) = self.local_relation_pooling(
            local_tokens,
            local_relation_mask,
            local_relation_confidence,
        )
        local_person_frame_mask = local_relation_mask.any(dim=-1)
        local_person_frame_mask = local_person_frame_mask & frame_mask.unsqueeze(-1)
        (
            local_feature,
            local_window_temporal_alpha,
            local_window_alpha,
        ) = self.local_window_encoder(
            local_person_frame,
            local_person_frame_mask,
            local_person_frame_confidence,
            lengths,
        )

        has_interaction = (interaction_mask & frame_mask).any(dim=1)
        classifier_input, fusion_gate = self.late_fusion(
            global_feature,
            local_feature,
            has_interaction,
        )

        self.last_attention = {
            "joint_token_alpha": joint_token_alpha.detach(),
            "bone_token_alpha": bone_token_alpha.detach(),
            "interaction_token_alpha": interaction_token_alpha.detach(),
            "orientation_token_alpha": orientation_token_alpha.detach(),
            "stream_alpha": stream_alpha.detach(),
            "global_temporal_alpha": global_temporal_alpha.detach(),
            "local_relation_alpha": local_relation_alpha.detach(),
            "local_window_temporal_alpha": local_window_temporal_alpha.detach(),
            "local_window_alpha": local_window_alpha.detach(),
            "fusion_gate": fusion_gate.detach(),
        }

        return self.classifier(classifier_input)
