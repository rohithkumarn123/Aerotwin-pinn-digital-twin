# AeroTwin — Full 4-Week PINN Digital Twin System

**Internship Project:** Infotact Solutions — Data Science & Machine Learning (Vol. IV, Project 1)  
**Timeline:** Dec 5, 2026 – Jan 5, 2027  
**Compute Workflow:** Local CPU (development, mesh generation, inference & 3D UI) + Google Colab Free T4 GPU (full 3D PINN training, inverse discovery & GPU acceleration benchmarks)

## Complete Module Map (Weeks 1–4)

| Week | Module | File |
| :--- | :--- | :--- |
| **Week 1** | 3D Heat Equation PyTorch PINN | `backend/models/heat_pinn.py`, `backend/train_week1.py` |
| **Week 1** | Parametric 3D Turbine Blade Mesh | `backend/mesh/blade_mesh.py` |
| **Week 2** | DeepXDE Integration & Autograd Physics Loss | `backend/models/deepxde_pinn.py` |
| **Week 2** | Dense Collocation Point Generator | `backend/mesh/collocation.py` |
| **Mid-Project** | Physics Audit (Sensor-Free PDE Residual Proof) | `backend/evaluation/physics_audit.py` |
| **Week 3** | Inverse Discovery (Thermal Conductivity Recovery) | `backend/models/inverse_pinn.py` |
| **Week 3** | 10-Second Time-Series Playback & Sensor Overlay | `frontend/src/App.jsx`, `TurbineBladeScene.jsx` |
| **Week 4** | GPU Mixed-Precision & PINN-vs-CFD Benchmarks | `backend/evaluation/benchmark_gpu_cfd.py` |
| **Week 4** | Analytics & Evaluation Dashboard | `frontend/src/components/AnalyticsPanel.jsx` |
| **Cloud GPU** | End-to-End Colab T4 Training Notebook | `notebooks/AeroTwin_Full_Pipeline_Colab_GPU.ipynb` |

## Quick Start (Local CPU)

### 1. Python Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Generate 3D blade mesh, collocation points, and baseline dashboard JSONs
python -m mesh.blade_mesh
python -m mesh.collocation --n_interior 10000

# Quick CPU smoke tests (for full training, use the Colab T4 notebook)
python train_week1.py --epochs 200 --n_collocation 1500
python -m models.inverse_pinn --epochs 300 --n_collocation 1500
python -m evaluation.physics_audit
python -m evaluation.benchmark_gpu_cfd
```

### 2. React + Three.js Digital Twin Dashboard
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. The dashboard ships with pre-generated mesh and analytics data in `frontend/public/` so you can inspect the 3D blade, 10-second playback animation, sensor markers, and evaluation charts immediately.

### 3. Full GPU Training on Google Colab (T4)
1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/AeroTwin_Full_Pipeline_Colab_GPU.ipynb`.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Run all cells to train the forward PINN, DeepXDE solver, inverse conductivity discovery, physics audit, and GPU benchmark.
4. Download the exported JSONs (`blade_mesh.json`, `evaluation_metrics.json`) into `frontend/public/` to display your trained GPU results locally.
