import torch
import torch.nn as nn


class TimeEncoder(nn.Module):
    """
    Learnable time integration layer following:

        f_t = W_f (1 - tanh((W_e * (Δ_t / 180) + b_e)^2)) + b_f
        v_t = o_t + f_t

    Inputs
    ------
    o_t: torch.Tensor
        Episode/visit embeddings with shape [T, D] or [B, T, D].
    delta_t: torch.Tensor
        Time gaps with shape [T], [B, T], [T, 1], or [B, T, 1].

    Outputs
    -------
    v_t: torch.Tensor
        Time-aware embeddings with the same shape as o_t.
    f_t: torch.Tensor
        Time contribution with the same shape as o_t.
    """

    def __init__(self, embedding_dim: int, a: int = 16, time_scale: float = 180.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.a = a
        self.time_scale = time_scale

        # W_e and b_e
        self.time_proj = nn.Linear(1, a, bias=True)
        # W_f and b_f
        self.feature_proj = nn.Linear(a, embedding_dim, bias=True)

    def forward(self, o_t: torch.Tensor, delta_t: torch.Tensor):
        if o_t.dim() not in (2, 3):
            raise ValueError("o_t must have shape [T, D] or [B, T, D].")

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

        delta_t = delta_t.to(device=o_t.device, dtype=o_t.dtype)
        scaled_delta = delta_t / self.time_scale

        # (W_e * Δ_t / 180 + b_e)
        time_hidden = self.time_proj(scaled_delta)
        # 1 - tanh((...)^2)
        temporal_gate = 1.0 - torch.tanh(time_hidden.pow(2))
        # W_f(...) + b_f
        f_t = self.feature_proj(temporal_gate)
        # v_t = o_t + f_t
        v_t = o_t + f_t

        return v_t, f_t
