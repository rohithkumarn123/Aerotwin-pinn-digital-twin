"""Week 2: Dense Collocation Point Generator for 3D Turbine Blade PINN.

Generates stratified (x, y, z, t) collocation sets:
  - interior: points strictly inside the twisted/tapered NACA blade volume
  - bc_root:  points on the cooled blade root (z = 0)
  - bc_tip:   points on the hot blade tip (z = span_length)
  - ic:       points across the blade at t = 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG, BladeConfig
from mesh.blade_mesh import naca_half_thickness


def _sample_blade_slice(
    rng: np.random.Generator,
    n_points: int,
    frac: np.ndarray,
    t_vals: np.ndarray,
    cfg: BladeConfig,
) -> np.ndarray:
    z = frac * cfg.span_length
    chord = cfg.root_chord * (1.0 - frac) + cfg.tip_chord * frac
    twist = np.deg2rad(cfg.twist_deg * frac)

    xc = rng.uniform(0.01, 0.99, size=n_points)
    yt = naca_half_thickness(xc, cfg.thickness_ratio) * chord
    camber = 0.08 * chord * np.sin(np.pi * xc)

    x_local = (xc - 0.35) * chord
    y_local = camber + rng.uniform(-1.0, 1.0, size=n_points) * yt

    cos_t, sin_t = np.cos(twist), np.sin(twist)
    x_rot = x_local * cos_t - y_local * sin_t
    y_rot = x_local * sin_t + y_local * cos_t

    return np.stack([x_rot, z - 0.5 * cfg.span_length, y_rot, t_vals], axis=1).astype(np.float32)


def generate_collocation_dataset(
    n_interior: int = 20000,
    n_bc: int = 2000,
    n_ic: int = 2000,
    cfg: BladeConfig = CONFIG,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    interior = _sample_blade_slice(
        rng,
        n_interior,
        rng.uniform(0.0, 1.0, size=n_interior),
        rng.uniform(0.0, cfg.t_max, size=n_interior),
        cfg,
    )
    bc_root = _sample_blade_slice(
        rng, n_bc, np.zeros(n_bc), rng.uniform(0.0, cfg.t_max, size=n_bc), cfg
    )
    bc_tip = _sample_blade_slice(
        rng, n_bc, np.ones(n_bc), rng.uniform(0.0, cfg.t_max, size=n_bc), cfg
    )
    ic = _sample_blade_slice(
        rng, n_ic, rng.uniform(0.0, 1.0, size=n_ic), np.zeros(n_ic), cfg
    )

    return {
        "interior": interior,
        "bc_root": bc_root,
        "bc_tip": bc_tip,
        "ic": ic,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate AeroTwin 3D collocation points")
    parser.add_argument("--n_interior", type=int, default=20000)
    parser.add_argument("--n_bc", type=int, default=2000)
    parser.add_argument("--n_ic", type=int, default=2000)
    args = parser.parse_args()

    dataset = generate_collocation_dataset(args.n_interior, args.n_bc, args.n_ic)
    out = Path(__file__).resolve().parents[1] / "data" / "collocation_points.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **dataset)
    total = sum(v.shape[0] for v in dataset.values())
    print(f"Saved {total:,} collocation points to {out.name}.")
