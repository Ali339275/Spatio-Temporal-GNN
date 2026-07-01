import torch
import torch.nn as nn


class TimeEncoder(nn.Module):
    """
    Gated continuous-time modulation layer.

    For each episode embedding o_t and time gap Δ_t, the encoder learns:

        h_t = MLP([Δ_t / s, log1p(Δ_t) / log1p(s)])
        g_t = sigmoid(W_g h_t)
        f_t = W_f h_t
        v_t = o_t + g_t ⊙ f_t

    where:
        - s is a time scaling constant,
        - g_t is a feature-wise gate in [0, 1],
        - f_t is the learned time contribution,
        - v_t is the final time-aware embedding.

    Why this design:
        - It actually injects time into the embedding.
        - It is more expressive than a single additive projection.
        - The gate lets the model decide how strongly time should affect
          each embedding dimension.
        - It uses both raw scaled time and log-scaled time, which is often
          more stable for irregular temporal gaps.

    Inputs
    ------
    o_t: torch.Tensor
        Episode embeddings with shape [T, D] or [B, T, D].
    delta_t: torch.Tensor
        Time gaps with shape [T], [B, T], [T, 1], or [B, T, 1].

    Outputs
    -------
    v_t: torch.Tensor
        Time-aware embeddings with the same shape as o_t.
    f_t: torch.Tensor
        The gated time contribution actually added to o_t.
    """

    def __init__(self, embedding_dim: int, a: int = 32, time_scale: float = 180.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.a = a
        self.time_scale = float(time_scale)

        # Encode two complementary scalar time features:
        #   1) raw scaled delta_t
        #   2) log-scaled delta_t
        self.time_mlp = nn.Sequential(
            nn.Linear(2, a),
            nn.ReLU(),
            nn.Linear(a, a),
            nn.ReLU(),
        )

        # Feature-wise gate and time contribution.
        self.gate_proj = nn.Linear(a, embedding_dim, bias=True)
        self.feature_proj = nn.Linear(a, embedding_dim, bias=True)

    def _prepare_delta_t(self, delta_t: torch.Tensor, o_t: torch.Tensor) -> torch.Tensor:
        if delta_t.dim() == 1:
            delta_t = delta_t.unsqueeze(-1)
        elif delta_t.dim() == 2:
            if o_t.dim() == 3:
                delta_t = delta_t.unsqueeze(-1)
            elif o_t.dim() == 2 and delta_t.size(-1) != 1:
                delta_t = delta_t.unsqueeze(-1)
        elif delta_t.dim() == 3:
            pass
        else:
            raise ValueError("delta_t must have shape [T], [B, T], [T, 1], or [B, T, 1].")

        return delta_t.to(device=o_t.device, dtype=o_t.dtype)

    def forward(self, o_t: torch.Tensor, delta_t: torch.Tensor):
        if o_t.dim() not in (2, 3):
            raise ValueError("o_t must have shape [T, D] or [B, T, D].")

        delta_t = self._prepare_delta_t(delta_t, o_t)

        # Keep time non-negative and numerically stable.
        delta_t = torch.clamp(delta_t, min=0.0)

        scaled_delta = delta_t / self.time_scale
        log_scaled_delta = torch.log1p(delta_t) / torch.log1p(
            torch.tensor(self.time_scale, device=o_t.device, dtype=o_t.dtype)
        )

        # Concatenate the two scalar time views -> [..., 2]
        time_features = torch.cat([scaled_delta, log_scaled_delta], dim=-1)

        h_t = self.time_mlp(time_features)
        gate = torch.sigmoid(self.gate_proj(h_t))
        candidate_f_t = self.feature_proj(h_t)

        f_t = gate * candidate_f_t
        v_t = o_t + f_t

        return v_t, f_t
