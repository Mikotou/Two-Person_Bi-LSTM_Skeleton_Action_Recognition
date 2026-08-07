from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from bone_feature import NTU_BONE_PAIRS
from interaction_feature import compute_orientation_token_confidence


def _masked_attention_pool(
    weighted_features: torch.Tensor,
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute an attention-weighted average of `value` using `scores`, while ignoring padding positions."""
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
    """
    Attention pooling over time after the Bi-LSTM.
    It converts Bi-LSTM outputs [B, T, H] into one sequence feature [B, H].
    """

    def __init__(self, hidden_size: int, attn_size: int = 128) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, attn_size),
            nn.Tanh(),
            nn.Linear(attn_size, 1),
        )

    def forward(self, outputs: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(outputs).squeeze(-1)  # [B, T]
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
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model must be divisible by num_heads, got d_model={d_model}, "
                f"num_heads={num_heads}"
            )

        self.in_channels = in_channels
        self.num_tokens = num_tokens
        self.d_model = d_model

        self.input_proj = nn.Linear(in_channels, d_model)

        if use_absolute_token_embedding:
            self.absolute_token_embedding = nn.Parameter(torch.zeros(1, num_tokens, d_model))# eg. [1, 50, 64]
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
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model must be divisible by num_heads, got d_model={d_model}, "
                f"num_heads={num_heads}"
            )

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
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model must be divisible by num_heads, got d_model={d_model}, "
                f"num_heads={num_heads}"
            )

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


class FourStreamsSelfAttention_BiLSTM_Classifier(nn.Module):
    """
    v3.5 model.

    Pipeline:
        Joint tokens       -> self-attention + token/person embedding -> token pooling
        Bone tokens        -> self-attention + token/person embedding -> token pooling
        Interaction tokens -> self-attention + relation-id/type embedding -> token pooling
        Orientation tokens -> token-specific projection + self-attention -> token pooling
        Stream frame features -> stream-level self-attention
        concat[joint, bone, interaction, orientation, fused] -> linear projection
        Projected sequence -> one Bi-LSTM -> temporal attention -> classifier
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
        joint_in_channels: int = 6,
        bone_in_channels: int = 8,
        interaction_in_channels: int = 8,
        orientation_in_channels: int = 4,
    ) -> None:
        super().__init__()

        self.joint_num_tokens = 2 * 25
        self.bone_num_tokens = 2 * 25
        self.interaction_num_tokens = 1 + 25 + 25
        self.orientation_num_tokens = 4
        self.joint_in_channels = int(joint_in_channels)
        self.bone_in_channels = int(bone_in_channels)
        self.interaction_in_channels = int(interaction_in_channels)
        self.orientation_in_channels = int(orientation_in_channels)
        self.d_model = d_model

        bone_parent_ids = [0] * 25
        for joint_idx, parent_idx in NTU_BONE_PAIRS:
            bone_parent_ids[joint_idx] = parent_idx
        self.register_buffer(
            "bone_parent_ids",
            torch.tensor(bone_parent_ids, dtype=torch.long),
            persistent=False,
        )

        person_ids = [0] * 25 + [1] * 25
        local_joint_or_bone_ids = list(range(25)) + list(range(25))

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
            local_ids=local_joint_or_bone_ids,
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
            local_ids=local_joint_or_bone_ids,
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
        self.concat_fusion_projection = nn.Sequential(
            nn.LayerNorm(5 * d_model),
            nn.Linear(5 * d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.temporal_encoder = BiLSTMTemporalEncoder(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )

        temporal_dim = self.temporal_encoder.output_size

        # classifier input = temporal context + has_interaction flag
        classifier_input_size = temporal_dim + 1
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

    def _build_token_confidence(
        self,
        joint_confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        parent_confidence = joint_confidence.index_select(-1, self.bone_parent_ids)
        bone_confidence = torch.minimum(joint_confidence, parent_confidence)

        joint_tokens = joint_confidence.flatten(2)
        bone_tokens = bone_confidence.flatten(2)

        joint_relation = torch.minimum(
            joint_confidence[:, :, 0],
            joint_confidence[:, :, 1],
        )
        bone_relation = torch.minimum(
            bone_confidence[:, :, 0],
            bone_confidence[:, :, 1],
        )
        interaction_tokens = torch.cat(
            [joint_relation[:, :, 0:1], joint_relation, bone_relation],
            dim=-1,
        )
        orientation_tokens = compute_orientation_token_confidence(
            joint_confidence
        )
        return joint_tokens, bone_tokens, interaction_tokens, orientation_tokens

    def forward(self, batch: dict[str, torch.Tensor], lengths: torch.Tensor) -> torch.Tensor:
        joint = batch["joint"]
        bone = batch["bone"]
        interaction = batch["interaction"]
        orientation = batch["orientation"]
        person_mask = batch["person_mask"].bool()
        interaction_mask = batch["interaction_mask"].bool()
        orientation_mask = batch["orientation_mask"].bool()
        joint_confidence = batch["joint_confidence"].float().clamp(0.0, 1.0)
        joint_confidence = joint_confidence * person_mask.unsqueeze(-1).float()

        B, T = joint.shape[:2]
        frame_mask = self._sequence_mask(lengths, T, joint.device)

        joint_tokens = joint.reshape(B, T, self.joint_num_tokens, self.joint_in_channels)
        bone_tokens = bone.reshape(B, T, self.bone_num_tokens, self.bone_in_channels)

        (
            joint_token_confidence,
            bone_token_confidence,
            interaction_token_confidence,
            orientation_token_confidence,
        ) = self._build_token_confidence(joint_confidence)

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

        temporal_input = torch.cat(
            [
                joint_frame,
                bone_frame,
                interaction_frame,
                orientation_frame,
                fused_frame,
            ],
            dim=-1,
        )
        temporal_input = self.concat_fusion_projection(temporal_input)

        temporal_feature, temporal_alpha = self.temporal_encoder(
            temporal_input,
            lengths=lengths,
            frame_mask=frame_mask,
        )

        has_interaction = (interaction_mask & frame_mask).any(dim=1)  # [B]
        classifier_input = torch.cat(
            [temporal_feature, has_interaction.float().unsqueeze(1)],
            dim=1,
        ) #[B, 256] + [B, 1]

        self.last_attention = {
            "joint_token_alpha": joint_token_alpha.detach(),
            "bone_token_alpha": bone_token_alpha.detach(),
            "interaction_token_alpha": interaction_token_alpha.detach(),
            "orientation_token_alpha": orientation_token_alpha.detach(),
            "stream_alpha": stream_alpha.detach(),
            "temporal_alpha": temporal_alpha.detach(),
        }

        return self.classifier(classifier_input)
