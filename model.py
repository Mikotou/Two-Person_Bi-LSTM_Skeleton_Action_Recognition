import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class PersonBiLSTMEncoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.input_norm = nn.LayerNorm(input_size)

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.output_size = hidden_size * self.num_directions

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, F]
        lengths: [B]

        return:
            final_hidden: [B, hidden_size * num_directions]
        """
        x = self.input_norm(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, (h_n, _) = self.lstm(packed)#h_n : [2, B, 128]

        if self.bidirectional:
            final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            final_hidden = h_n[-1]

        return final_hidden


class TwoPersonBiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        num_classes: int,
        bidirectional: bool = True,
        dropout: float = 0.0,
        share_person_streams: bool = False,
    ):
        super().__init__()

        self.share_person_streams = share_person_streams

        self.person1_encoder = PersonBiLSTMEncoder(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )

        if share_person_streams:
            self.person2_encoder = self.person1_encoder
        else:
            self.person2_encoder = PersonBiLSTMEncoder(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                bidirectional=bidirectional,
                dropout=dropout,
            )

        encoder_output_size = self.person1_encoder.output_size

        # fusion = [h1, h2, |h1-h2|, h1*h2]
        fusion_size = encoder_output_size * 4

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_size, hidden_size * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, 2, 150]
        lengths: [B]
        """
        person1_x = x[:, :, 0, :]
        person2_x = x[:, :, 1, :]

        h1 = self.person1_encoder(person1_x, lengths)
        h2 = self.person2_encoder(person2_x, lengths)

        fused = torch.cat(
            [
                h1,
                h2,
                torch.abs(h1 - h2),
                h1 * h2,
            ],
            dim=1,
        )

        logits = self.classifier(fused)
        return logits