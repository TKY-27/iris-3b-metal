"""Feed-forward variants."""

import torch
from torch import nn

from iris3b.nn.modulation import gelu_bf16_, silu_mul_


def autocast_operand(x: torch.Tensor) -> torch.Tensor:
    """``x`` cast once, as autocast would cast it for every Linear reading it.

    Inference only: with autograd enabled, ``x`` is returned unchanged.
    """
    device = x.device.type
    if (
        torch.is_grad_enabled()
        or not torch.is_autocast_enabled(device)
        or not x.is_floating_point()
        or x.dtype == torch.float64
    ):
        return x
    return x.to(torch.get_autocast_dtype(device))


class SwiGLU(nn.Module):
    """Gated SiLU feed-forward with the 2/3 width rule, bias-free.

    Effective hidden width is ``int(2 * int(dim * mlp_ratio) / 3)`` so the
    three projections cost about the same as a classic 4x GELU MLP.
    """

    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(2 * int(dim * mlp_ratio) / 3)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = autocast_operand(x)
        return self.w2(silu_mul_(self.w1(x), self.w3(x)))


class GeluMLP(nn.Module):
    """Classic 2-layer GELU MLP with biases (used by the per-pixel branch)."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(gelu_bf16_(self.fc1(x)))
