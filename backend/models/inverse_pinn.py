"""Week 3: Inverse Problem Solving — Exact 3D Heat Equation Conductivity Discovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG
from models.heat_pinn import HeatEquationPINN, compute_heat_pde_residual


def exact_3d_heat_solution(xyzt: np.ndarray, alpha_eff: float) -> np.ndarray:
    """Exact solution to dT/dt = alpha_eff * Laplacian(T) on [-1,1]^3 x [0,1]."""
    w = np.pi / 2.0
    x, y, z, t = xyzt[:, 0], xyzt[:, 1], xyzt[:, 2], xyzt[:, 3]
    val = np.exp(-3.0 * (w**2) * alpha_eff * t) * np.cos(w * x) * np.cos(w * y) * np.cos(w * z)
    return val.reshape(-1, 1).astype(np.float32)


def run_inverse_discovery(
    epochs: int = 1500,
    n_collocation: int = 8000,
    initial_k_guess: float = 6.5,
    noise_std: float = 0.003,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = 1e4 / (CONFIG.density_rho * CONFIG.specific_heat_cp)
    true_alpha_eff = CONFIG.true_conductivity_k * scale

    print(f"[Inverse PINN] Running on {device} | True k = {CONFIG.true_conductivity_k} W/(m*K), Initial guess = {initial_k_guess}")

    rng = np.random.default_rng(7)
    # 40 sensor points across the 3D domain x 10 time steps = 400 noisy readings
    s_xyz = rng.uniform(-0.85, 0.85, size=(40, 3))
    t_steps = np.linspace(0.0, 1.0, 10)
    sensor_xyzt = np.array([[p[0], p[1], p[2], tv] for tv in t_steps for p in s_xyz], dtype=np.float32)
    sensor_y_np = exact_3d_heat_solution(sensor_xyzt, true_alpha_eff)
    sensor_y_np += rng.normal(0.0, noise_std, size=sensor_y_np.shape).astype(np.float32)

    colloc_np = np.column_stack([
        rng.uniform(-1.0, 1.0, size=(n_collocation, 3)),
        rng.uniform(0.0, 1.0, size=(n_collocation, 1)),
    ]).astype(np.float32)

    sensor_x = torch.tensor(sensor_xyzt, device=device)
    sensor_y = torch.tensor(sensor_y_np, device=device)
    colloc_t = torch.tensor(colloc_np, device=device)

    model = HeatEquationPINN(in_features=4, hidden_dim=64, num_layers=4).to(device)
    log_k = nn.Parameter(torch.tensor([np.log(initial_k_guess)], dtype=torch.float32, device=device))

    optimizer = torch.optim.Adam(
        [{"params": model.parameters(), "lr": 2e-3}, {"params": [log_k], "lr": 2e-2}]
    )

    k_history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        k_pred = torch.exp(log_k)
        alpha_pred = k_pred * scale

        loss_sensor = torch.mean((model(sensor_x) - sensor_y) ** 2)
        if epoch <= 200:
            # Warm up network on sensor observations before enforcing inverse PDE
            loss = loss_sensor
        else:
            res = compute_heat_pde_residual(model, colloc_t, alpha=alpha_pred)
            loss_pde = torch.mean(res**2)
            loss = loss_pde + 10.0 * loss_sensor

        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % max(epochs // 12, 1) == 0 or epoch == epochs:
            k_val = float(torch.exp(log_k).item())
            k_history.append({"epoch": epoch, "k_pred": round(k_val, 3), "loss": round(float(loss.item()), 6)})
            print(f"Epoch {epoch:4d}/{epochs} | k_pred = {k_val:.3f} W/(m*K) | Loss = {loss.item():.6f}")

    final_k = float(torch.exp(log_k).item())
    rel_err = abs(final_k - CONFIG.true_conductivity_k) / CONFIG.true_conductivity_k * 100.0
    result = {
        "true_k": CONFIG.true_conductivity_k,
        "initial_guess_k": initial_k_guess,
        "discovered_k": round(final_k, 3),
        "relative_error_pct": round(rel_err, 2),
        "n_sensors": 40,
        "history": k_history,
    }
    out = Path(__file__).resolve().parents[1] / "data" / "inverse_discovery.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[Inverse PINN] True k={CONFIG.true_conductivity_k} | Discovered k={final_k:.3f} | Error={rel_err:.2f}%")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--n_collocation", type=int, default=8000)
    args = parser.parse_args()
    run_inverse_discovery(epochs=args.epochs, n_collocation=args.n_collocation)
