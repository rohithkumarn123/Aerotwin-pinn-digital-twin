"""Mid-Project Review: Physics Audit proving heat-equation compliance in sensor-free zones."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG
from mesh.collocation import generate_collocation_dataset
from models.heat_pinn import HeatEquationPINN, compute_heat_pde_residual
from train_week1 import normalize_inputs


def run_physics_audit(n_audit_points: int = 5000) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_dir = Path(__file__).resolve().parents[1]
    ckpt = root_dir / "data" / "aerotwin_pinn.pt"

    model = HeatEquationPINN(in_features=4, hidden_dim=64, num_layers=5).to(device)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    # Sample fresh unseen collocation points (strictly sensor-free regions)
    audit_pts = generate_collocation_dataset(n_interior=n_audit_points, n_bc=10, n_ic=10, seed=999)["interior"]
    pts_t = torch.tensor(normalize_inputs(audit_pts), device=device)

    res = compute_heat_pde_residual(model, pts_t, alpha=CONFIG.thermal_diffusivity * 1e4)
    res_np = res.detach().cpu().numpy().flatten()

    report = {
        "n_unseen_points": n_audit_points,
        "pde_residual_mse": round(float(np.mean(res_np**2)), 6),
        "pde_residual_mae": round(float(np.mean(np.abs(res_np))), 6),
        "pde_residual_p95": round(float(np.percentile(np.abs(res_np), 95)), 6),
        "pde_residual_max": round(float(np.max(np.abs(res_np))), 6),
        "checkpoint_loaded": ckpt.exists(),
    }
    out = root_dir / "data" / "physics_audit.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Physics Audit] {report}")
    return report


if __name__ == "__main__":
    run_physics_audit()
