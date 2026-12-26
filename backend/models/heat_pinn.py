"""Week 1: PyTorch Physics-Informed Neural Network (PINN) for the 3D Heat Equation."""

from __future__ import annotations

import torch
import torch.nn as nn


class HeatEquationPINN(nn.Module):
    """Fully connected MLP with tanh activations mapping (x, y, z, t) -> T_norm."""

    def __init__(
        self,
        in_features: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 5,
        out_features: int = 1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_features, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_features))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return self.net(xyzt)


def compute_heat_pde_residual(
    model: nn.Module,
    xyzt: torch.Tensor,
    alpha: float | torch.Tensor,
) -> torch.Tensor:
    """Compute 3D heat equation residual dT/dt - alpha * Laplacian(T) via autograd."""
    xyzt = xyzt.clone().detach().requires_grad_(True)
    temp = model(xyzt)

    grads = torch.autograd.grad(
        outputs=temp,
        inputs=xyzt,
        grad_outputs=torch.ones_like(temp),
        create_graph=True,
        retain_graph=True,
    )[0]

    dT_dx, dT_dy, dT_dz, dT_dt = grads[:, 0:1], grads[:, 1:2], grads[:, 2:3], grads[:, 3:4]

    d2T_dx2 = torch.autograd.grad(
        dT_dx, xyzt, grad_outputs=torch.ones_like(dT_dx), create_graph=True
    )[0][:, 0:1]
    d2T_dy2 = torch.autograd.grad(
        dT_dy, xyzt, grad_outputs=torch.ones_like(dT_dy), create_graph=True
    )[0][:, 1:2]
    d2T_dz2 = torch.autograd.grad(
        dT_dz, xyzt, grad_outputs=torch.ones_like(dT_dz), create_graph=True
    )[0][:, 2:3]

    return dT_dt - alpha * (d2T_dx2 + d2T_dy2 + d2T_dz2)
