import math
import torch
import torch.nn as nn


class PositionalEncodingFromEpisodeIndex(nn.Module):
    """
    Positional encoding using the standard sinusoidal formula:

        Pos(t, 2i)   = sin(t / 10000^(2i/m))
        Pos(t, 2i+1) = cos(t / 10000^(2i/m))

    where:
    - t is the episode index (or episode order)
    - m is the embedding dimension
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, episode_indices: torch.Tensor) -> torch.Tensor:
        """
        episode_indices:
            [T] or [B, T]

        returns:
            positional encodings of shape [T, D] or [B, T, D]
        """
        if episode_indices.dim() not in (1, 2):
            raise ValueError("episode_indices must have shape [T] or [B, T].")

        device = episode_indices.device
        dtype = torch.float32
        t = episode_indices.to(device=device, dtype=dtype)

        if t.dim() == 1:
            t = t.unsqueeze(-1)  # [T, 1]
        else:
            t = t.unsqueeze(-1)  # [B, T, 1]

        D = self.embedding_dim
        pe = torch.zeros(*t.shape[:-1], D, device=device, dtype=dtype)

        div_term = torch.exp(
            torch.arange(0, D, 2, device=device, dtype=dtype) *
            (-math.log(10000.0) / D)
        )

        pe[..., 0::2] = torch.sin(t * div_term)
        pe[..., 1::2] = torch.cos(t * div_term)

        return pe


class TerritoryEpisodeTransformer(nn.Module):
    """
    Transformer over the episode embeddings of one territory.

    Pipeline:
    1. take episode embeddings v_t
    2. add positional encoding based on episode index
    3. apply transformer encoder
    4. output contextualized sequence O
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1,
        ff_hidden_dim: int | None = None,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.pos_encoder = PositionalEncodingFromEpisodeIndex(embedding_dim)

        if ff_hidden_dim is None:
            ff_hidden_dim = embedding_dim * 2

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_hidden_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(
        self,
        episode_embeddings: torch.Tensor,
        episode_indices: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        episode_embeddings:
            [T, D] or [B, T, D]

        episode_indices:
            [T] or [B, T]

        padding_mask:
            [B, T], optional, True where padded

        returns:
            O = contextualized episode sequence
            same shape as episode_embeddings
        """
        squeeze_back = False

        if episode_embeddings.dim() == 2:
            episode_embeddings = episode_embeddings.unsqueeze(0)  # [1, T, D]
            episode_indices = episode_indices.unsqueeze(0)        # [1, T]
            squeeze_back = True
        elif episode_embeddings.dim() != 3:
            raise ValueError("episode_embeddings must have shape [T, D] or [B, T, D].")

        pos = self.pos_encoder(episode_indices)   # [B, T, D]
        x = episode_embeddings + pos              # v'_t = v_t + Pos_t
        # x = episode_embeddings            # v'_t = v_t + Pos_t
        O = self.encoder(x, src_key_padding_mask=padding_mask)

        if squeeze_back:
            O = O.squeeze(0)

        return O