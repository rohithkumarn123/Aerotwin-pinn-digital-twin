"""Week 2: DeepXDE 3D Heat-Equation PINN Implementation (PyTorch Backend).

Demonstrates native DeepXDE geometry, TimeDomain, PDE residual via dde.grad.hessian,
and Adam + L-BFGS two-stage optimization.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG


def build_deepxde_model(
    n_domain: int = 8000,
    n_boundary: int = 1600,
    n_initial: int = 1600,
):
    """Build a DeepXDE TimePDE model for the 3D heat equation on the blade bounding box."""
    alpha_scaled = CONFIG.thermal_diffusivity * 1e4

    def pde(x, y):
        dy_t = dde.grad.jacobian(y, x, i=0, j=3)
        dy_xx = dde.grad.hessian(y, x, i=0, j=0)
        dy_yy = dde.grad.hessian(y, x, i=1, j=1)
        dy_zz = dde.grad.hessian(y, x, i=2, j=2)
        return dy_t - alpha_scaled * (dy_xx + dy_yy + dy_zz)

    geom = dde.geometry.Cuboid(
        xmin=[-0.06, -0.125, -0.02],
        xmax=[0.08, 0.125, 0.02],
    )
    timedomain = dde.geometry.TimeDomain(0.0, CONFIG.t_max)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    def on_root(x, on_boundary):
        return on_boundary and np.isclose(x[1], -0.125, atol=1e-3)

    def on_tip(x, on_boundary):
        return on_boundary and np.isclose(x[1], 0.125, atol=1e-3)

    bc_root = dde.icbc.DirichletBC(geomtime, lambda x: 0.0, on_root)
    bc_tip = dde.icbc.DirichletBC(geomtime, lambda x: 1.0, on_tip)
    ic = dde.icbc.IC(geomtime, lambda x: 0.0, lambda _, on_initial: on_initial)

    data = dde.data.TimePDE(
        geomtime,
        pde,
        [bc_root, bc_tip, ic],
        num_domain=n_domain,
        num_boundary=n_boundary,
        num_initial=n_initial,
    )

    net = dde.nn.FNN([4] + [64] * 4 + [1], "tanh", "Glorot normal")
    model = dde.Model(data, net)
    return model


def train_deepxde(iterations: int = 2000) -> dict:
    model = build_deepxde_model()
    model.compile("adam", lr=1e-3)
    losshistory, _ = model.train(iterations=iterations, display_every=max(iterations // 5, 1))
    model.compile("L-BFGS")
    losshistory, _ = model.train()
    return {
        "final_train_loss": [float(v) for v in losshistory.loss_train[-1]],
        "steps": int(losshistory.steps[-1]),
    }


if __name__ == "__main__":
    stats = train_deepxde(iterations=500)
    print(f"[DeepXDE] Completed training: {stats}")
