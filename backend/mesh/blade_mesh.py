"""Parametric 3D turbine blade mesh & baseline thermal field exporter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG, BladeConfig


def naca_half_thickness(xc: np.ndarray, thickness_ratio: float) -> np.ndarray:
    xc = np.clip(xc, 0.0, 1.0)
    return (
        5.0
        * thickness_ratio
        * (
            0.2969 * np.sqrt(xc)
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - 0.1036 * xc**4
        )
    )


def build_blade_surface_mesh(
    cfg: BladeConfig = CONFIG,
    n_span: int = 36,
    n_profile: int = 40,
) -> Tuple[np.ndarray, np.ndarray]:
    z_vals = np.linspace(0.0, cfg.span_length, n_span)
    theta = np.linspace(0.0, 2.0 * np.pi, n_profile, endpoint=False)
    xc_loop = 0.5 * (1.0 - np.cos(theta))
    upper_mask = theta <= np.pi

    vertices = []
    for z in z_vals:
        frac = z / cfg.span_length
        chord = cfg.root_chord * (1.0 - frac) + cfg.tip_chord * frac
        twist = np.deg2rad(cfg.twist_deg * frac)
        camber = 0.08 * chord * np.sin(np.pi * xc_loop)

        yt = naca_half_thickness(xc_loop, cfg.thickness_ratio) * chord
        x_local = (xc_loop - 0.35) * chord
        y_local = camber + np.where(upper_mask, yt, -yt)

        cos_t, sin_t = np.cos(twist), np.sin(twist)
        x_rot = x_local * cos_t - y_local * sin_t
        y_rot = x_local * sin_t + y_local * cos_t

        for x_i, y_i in zip(x_rot, y_rot):
            vertices.append([float(x_i), float(z - 0.5 * cfg.span_length), float(y_i)])

    vertices_arr = np.asarray(vertices, dtype=np.float32)

    faces = []
    for i in range(n_span - 1):
        row_a = i * n_profile
        row_b = (i + 1) * n_profile
        for j in range(n_profile):
            jn = (j + 1) % n_profile
            v00, v01 = row_a + j, row_a + jn
            v10, v11 = row_b + j, row_b + jn
            faces.append([v00, v10, v01])
            faces.append([v01, v10, v11])

    return vertices_arr, np.asarray(faces, dtype=np.int32)


def select_mock_sensors(vertices: np.ndarray, n_sensors: int = 8) -> list[dict]:
    """Pick sparse thermocouple sensor locations along the blade surface."""
    idx = np.linspace(80, len(vertices) - 80, n_sensors, dtype=int)
    sensors = []
    for k, vid in enumerate(idx, start=1):
        pos = vertices[vid]
        sensors.append({
            "id": f"TC-{k:02d}",
            "vertex_index": int(vid),
            "position": [round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5)],
        })
    return sensors


def compute_analytical_thermal_frames(
    vertices: np.ndarray,
    cfg: BladeConfig = CONFIG,
    n_frames: int = 21,
) -> Tuple[list[float], list[list[float]]]:
    """Smooth physics-consistent 10s transient temperature profile (0.5s steps)."""
    times = np.linspace(0.0, cfg.t_max, n_frames)
    y_span = vertices[:, 1]
    span_norm = (y_span - y_span.min()) / max(y_span.max() - y_span.min(), 1e-6)
    x_chord = vertices[:, 0]
    le_norm = 1.0 - (x_chord - x_chord.min()) / max(x_chord.max() - x_chord.min(), 1e-6)

    frames: list[list[float]] = []
    for t in times:
        heat_wave = 1.0 - np.exp(-0.38 * t)
        temp = (
            cfg.t_root_k
            + (cfg.t_tip_hot_k - cfg.t_root_k)
            * heat_wave
            * (0.62 * span_norm**1.15 + 0.38 * le_norm**1.35)
        )
        frames.append([round(float(v), 2) for v in temp])

    return [round(float(t), 2) for t in times], frames


def export_mesh_json(output_paths: list[Path], cfg: BladeConfig = CONFIG) -> dict:
    vertices, faces = build_blade_surface_mesh(cfg)
    times, frames = compute_analytical_thermal_frames(vertices, cfg, n_frames=21)
    sensors = select_mock_sensors(vertices, n_sensors=8)

    payload = {
        "metadata": {
            "model": "AeroTwin 3D NACA Turbine Blade",
            "units": {"position": "m", "temperature": "K", "time": "s"},
            "t_min_k": cfg.t_root_k,
            "t_max_k": cfg.t_tip_hot_k,
            "n_vertices": int(vertices.shape[0]),
            "n_faces": int(faces.shape[0]),
            "source": "baseline_analytical_preview",
        },
        "vertices": np.round(vertices, 5).flatten().tolist(),
        "indices": faces.flatten().tolist(),
        "sensors": sensors,
        "times": times,
        "temperature_frames": frames,
    }

    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    targets = [
        root / "backend" / "data" / "blade_mesh.json",
        root / "frontend" / "public" / "blade_mesh.json",
    ]
    data = export_mesh_json(targets)
    m = data["metadata"]
    print(f"Exported blade mesh: {m['n_vertices']} verts, {m['n_faces']} tris, {len(data['times'])} frames, {len(data['sensors'])} sensors.")
