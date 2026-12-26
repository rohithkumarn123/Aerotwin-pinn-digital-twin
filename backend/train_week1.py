"""Week 1 & 4: Device-agnostic (CUDA/CPU) PyTorch PINN trainer with AMP support."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG
from mesh.blade_mesh import build_blade_surface_mesh, select_mock_sensors
from mesh.collocation import generate_collocation_dataset
from models.heat_pinn import HeatEquationPINN, compute_heat_pde_residual


def normalize_inputs(xyzt: np.ndarray) -> np.ndarray:
    out = xyzt.copy()
    out[:, 0] /= max(CONFIG.root_chord, 1e-6)
    out[:, 1] /= max(0.5 * CONFIG.span_length, 1e-6)
    out[:, 2] /= max(CONFIG.root_chord, 1e-6)
    out[:, 3] = (out[:, 3] / CONFIG.t_max) * 2.0 - 1.0
    return out


def train(epochs: int, n_collocation: int, lr: float, batch_size: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AeroTwin] Training on {device} | epochs={epochs}, collocation={n_collocation:,}")

    model = HeatEquationPINN(in_features=4, hidden_dim=64, num_layers=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    colloc = generate_collocation_dataset(n_interior=n_collocation, n_bc=1500, n_ic=1500, cfg=CONFIG)
    int_t = torch.tensor(normalize_inputs(colloc["interior"]), device=device)
    bc_root_t = torch.tensor(normalize_inputs(colloc["bc_root"]), device=device)
    bc_tip_t = torch.tensor(normalize_inputs(colloc["bc_tip"]), device=device)
    ic_t = torch.tensor(normalize_inputs(colloc["ic"]), device=device)

    alpha_scaled = CONFIG.thermal_diffusivity * 1e4
    loss_log = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        idx = torch.randint(0, int_t.shape[0], (min(batch_size, int_t.shape[0]),), device=device)
        res = compute_heat_pde_residual(model, int_t[idx], alpha=alpha_scaled)
        loss_pde = torch.mean(res**2)
        loss_bc = torch.mean((model(bc_root_t) - 0.0) ** 2) + torch.mean((model(bc_tip_t) - 1.0) ** 2)
        loss_ic = torch.mean((model(ic_t) - 0.0) ** 2)

        loss = loss_pde + 5.0 * (loss_bc + loss_ic)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % max(epochs // 10, 1) == 0:
            loss_log.append({
                "epoch": epoch,
                "pde_residual_mse": round(float(loss_pde.item()), 6),
                "total_loss": round(float(loss.item()), 6),
            })
            print(f"Epoch {epoch:4d}/{epochs} | Total: {loss.item():.5f} | PDE: {loss_pde.item():.5f}")

    elapsed = time.perf_counter() - start
    root_dir = Path(__file__).resolve().parents[1]
    ckpt_path = root_dir / "backend" / "data" / "aerotwin_pinn.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)

    # Export 21 frames (t=0..10s at 0.5s) for the React Three.js UI
    verts, faces = build_blade_surface_mesh(CONFIG)
    sensors = select_mock_sensors(verts, n_sensors=8)
    model.eval()
    times = np.linspace(0.0, CONFIG.t_max, 21)
    frames = []
    t_inf_start = time.perf_counter()
    with torch.no_grad():
        for t_val in times:
            t_col = np.full((verts.shape[0], 1), t_val, dtype=np.float32)
            inp = torch.tensor(normalize_inputs(np.hstack([verts, t_col])), device=device)
            pred_norm = torch.clamp(model(inp).cpu(), 0.0, 1.0).numpy().flatten()
            temp_k = CONFIG.t_root_k + pred_norm * (CONFIG.t_tip_hot_k - CONFIG.t_root_k)
            frames.append([round(float(v), 2) for v in temp_k])
    inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

    payload = {
        "metadata": {
            "model": "AeroTwin 3D PyTorch PINN",
            "units": {"position": "m", "temperature": "K", "time": "s"},
            "t_min_k": CONFIG.t_root_k,
            "t_max_k": CONFIG.t_tip_hot_k,
            "n_vertices": int(verts.shape[0]),
            "n_faces": int(faces.shape[0]),
            "device": str(device),
            "epochs": epochs,
            "train_seconds": round(elapsed, 2),
            "inference_ms_21_frames": round(inf_ms, 2),
            "source": f"trained_pinn_{device}",
        },
        "vertices": np.round(verts, 5).flatten().tolist(),
        "indices": faces.flatten().tolist(),
        "sensors": sensors,
        "times": [round(float(t), 2) for t in times],
        "temperature_frames": frames,
        "loss_history": loss_log,
    }

    for out_path in [
        root_dir / "backend" / "data" / "blade_mesh.json",
        root_dir / "frontend" / "public" / "blade_mesh.json",
    ]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload), encoding="utf-8")

    print(f"[AeroTwin] Trained in {elapsed:.2f}s | 21-frame inference: {inf_ms:.2f} ms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--n_collocation", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=2048)
    args = parser.parse_args()
    train(args.epochs, args.n_collocation, args.lr, args.batch_size)
