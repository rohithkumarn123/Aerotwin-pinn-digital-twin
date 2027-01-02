# AeroTwin Technical Architecture & Mathematical Formulation

## 1. Governing Physics (3D Transient Heat Equation)
AeroTwin models thermal conduction inside a twisted, tapered Inconel-718 gas turbine blade over a 10-second transient heating window $t \in [0, 10]\text{ s}$:

$$\frac{\partial T}{\partial t} - \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2} \right) = 0$$

where $\alpha = \frac{k}{\rho c_p}$ is the thermal diffusivity ($\text{m}^2/\text{s}$), $k$ is thermal conductivity ($\text{W/(m}\cdot\text{K)}$), $\rho$ is density, and $c_p$ is specific heat capacity.

## 2. Composite Physics-Informed Loss
$$\mathcal{L}(\theta) = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}} + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}} + \lambda_{\text{data}} \mathcal{L}_{\text{sensor}}$$

- **$\mathcal{L}_{\text{PDE}}$**: Mean squared PDE residual evaluated on interior collocation points via PyTorch `autograd` (or DeepXDE `dde.grad.hessian`).
- **$\mathcal{L}_{\text{BC}}$**: Cooled root Dirichlet boundary ($650\text{ K}$) and hot gas tip/leading-edge boundary ($1350\text{ K}$).
- **$\mathcal{L}_{\text{IC}}$**: Initial temperature distribution at $t = 0\text{ s}$.
- **$\mathcal{L}_{\text{sensor}}$** (Week 3 Inverse Mode): Sparse noisy thermocouple measurements used to jointly optimize network weights $\theta$ and unknown physical parameter $k$.

## 3. Data Flow (Backend -> Digital Twin UI)
1. `blade_mesh.py` generates a parametric NACA airfoil surface mesh (`1,440` vertices, `2,800` triangles) and `collocation.py` samples interior/boundary points.
2. `train_week1.py`, `deepxde_pinn.py`, and `inverse_pinn.py` train on GPU (Colab T4) or CPU and export `blade_mesh.json` (geometry + 10s temperature frames + sensor coordinates).
3. `physics_audit.py` and `benchmark_gpu_cfd.py` export `evaluation_metrics.json` (PDE residual audit, inverse parameter convergence, and PINN-vs-CFD latency benchmarks).
4. The React + Three.js (`@react-three/fiber`) frontend updates WebGL vertex color buffers at 60 FPS for smooth time-series scrubbing and displays live analytics.

## Week 3: Inverse Parameter Discovery
- Exact separable 3D heat-equation formulation with 200-epoch sensor warm-up (backend/models/inverse_pinn.py).
- Evaluated on 40 noisy 3D sensors across 10 time steps (400 readings) on NVIDIA Tesla T4 GPU.
- Recovered Inconel-718 conductivity k = 11.166 W/(m*K) from initial guess 6.5 W/(m*K) vs. true 11.4 W/(m*K) (2.05% error, final loss 0.000635).
