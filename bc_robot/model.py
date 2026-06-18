from __future__ import annotations


def require_torch():
    try:
        import torch
        from torch import nn
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyTorch is required for training/inference. "
            "Install dependencies with: pip install -r requirements-bc.txt"
        ) from exc
    return torch, nn


def make_mlp(input_dim: int, output_dim: int, hidden_sizes: list[int], activation: str = "relu"):
    _, nn = require_torch()
    activation_cls = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
    }.get(activation)
    if activation_cls is None:
        raise ValueError(f"Unsupported activation: {activation}")

    layers = []
    previous_dim = input_dim
    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(previous_dim, hidden_dim))
        layers.append(activation_cls())
        previous_dim = hidden_dim
    layers.append(nn.Linear(previous_dim, output_dim))
    return nn.Sequential(*layers)


def make_simba(
    input_dim: int,
    output_dim: int,
    hidden_dim: int = 256,
    num_blocks: int = 2,
    expansion: int = 4,
):
    """Build the SimBa network from the diagram.

    RSNorm -> Linear -> [LayerNorm -> Linear -> ReLU -> Linear -> (+residual)] x N
          -> LayerNorm -> Linear(head)

    RSNorm normalizes the input with running statistics that are tracked during
    training and frozen at evaluation time. Each residual block is pre-norm
    (the skip connection branches before the LayerNorm), matching the figure.
    """
    torch, nn = require_torch()

    class RSNorm(nn.Module):
        """Running-statistics input normalization (running mean/var, no affine)."""

        def __init__(self, dim: int, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.register_buffer("running_mean", torch.zeros(dim))
            self.register_buffer("running_var", torch.ones(dim))
            self.register_buffer("count", torch.zeros(()))

        def forward(self, x):
            if self.training:
                batch_mean = x.mean(dim=0)
                batch_var = x.var(dim=0, unbiased=False)
                batch_count = x.shape[0]
                new_count = self.count + batch_count
                delta = batch_mean - self.running_mean
                self.running_mean = self.running_mean + delta * batch_count / new_count
                m_a = self.running_var * self.count
                m_b = batch_var * batch_count
                m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / new_count
                self.running_var = m2 / new_count
                self.count = new_count
            return (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

    class SimbaResidualBlock(nn.Module):
        """LayerNorm -> Linear -> ReLU -> Linear, added to the pre-norm input."""

        def __init__(self, dim: int, inner_dim: int):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, inner_dim)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(inner_dim, dim)

        def forward(self, x):
            h = self.norm(x)
            h = self.fc1(h)
            h = self.act(h)
            h = self.fc2(h)
            return x + h

    class SimbaNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.rsnorm = RSNorm(input_dim)
            self.embed = nn.Linear(input_dim, hidden_dim)
            self.blocks = nn.ModuleList(
                [SimbaResidualBlock(hidden_dim, hidden_dim * expansion) for _ in range(num_blocks)]
            )
            self.post_norm = nn.LayerNorm(hidden_dim)
            self.head = nn.Linear(hidden_dim, output_dim)

        def forward(self, x):
            x = self.rsnorm(x)
            x = self.embed(x)
            for block in self.blocks:
                x = block(x)
            x = self.post_norm(x)
            return self.head(x)

    return SimbaNet()


def parse_hidden_sizes(value: str) -> list[int]:
    sizes = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not sizes:
        raise ValueError("At least one hidden layer size is required")
    return sizes
