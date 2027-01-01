# AeroTwin — Model Evaluation Results

**Intern:** Nadakudhiti Rohith Kumar · **Ref. No.:** ITS/DSML/1813  
**Organization:** Infotact Solutions (Data Science & Machine Learning Internship)  
**Hardware:** Google Colab Tesla T4 GPU (Training & Benchmarks) + Local CPU (WebGL Dashboard)

## 1. Forward 3D PyTorch PINN & DeepXDE Convergence
- **PyTorch 3D PINN (62,000 collocation points, 2,500 epochs):** Trained in **44.68 s**; Total Loss reduced from **8.24337 → 0.02359** (PDE residual **0.00244**); 21-frame 3D blade inference took **61.85 ms** (~2.95 ms/frame).
- **DeepXDE (PyTorch backend):** 500 Adam steps (**9.59 s**, total loss **1.59e-02**) followed by L-BFGS to step 5,172 (**169.81 s**) achieving **6.45e-06** total loss (PDE **3.92e-06**, Root BC **7.77e-07**, Tip BC **8.50e-07**, IC **9.05e-07**).

![Training Convergence](chart_training_convergence.png)

## 2. Mid-Project Physics Audit (5,000 Unseen Sensor-Free Points)
| Metric | Value |
| :--- | ---: |
| Unseen Interior Points Evaluated | 5,000 |
| PDE Residual MSE | 0.001209 |
| PDE Residual MAE | 0.016536 |
| 95th Percentile Absolute Residual | 0.048161 |
| Max Absolute Residual | 0.797994 |

## 3. Week 3 Inverse Discovery (Thermal Conductivity k)
- **Setup:** 40 noisy 3D sensors × 10 time steps (400 readings), exact 3D heat-equation ground truth for Inconel-718 (**True k = 11.40 W/(m·K)**).
- **Result:** Initialized at **6.50 W/(m·K)** → converged to **11.166 W/(m·K)** at epoch 1,500 (**2.05% relative error**, final loss **0.000635**).

![Inverse Discovery](chart_inverse_discovery.png)

## 4. Week 4 Tesla T4 GPU vs. Reference Transient 3D CFD Benchmarks
| Mesh Resolution | AeroTwin PINN (Tesla T4) | Reference 3D CFD | Speedup |
| :--- | ---: | ---: | ---: |
| 10,000 points* | 0.0320 s (32.0 ms) | 45.0 s | 1,406.2× |
| 100,000 points | 0.0068 s (6.8 ms) | 420.0 s | 61,764.7× |
| 500,000 points | 0.0325 s (32.5 ms) | 2,400.0 s | 73,846.2× |
| 1,000,000 points | 0.0649 s (64.9 ms) | 5,400.0 s | 83,204.9× |

*\*Includes one-time CUDA kernel warm-up on the initial forward pass.*

![PINN vs CFD Benchmarks](chart_pinn_vs_cfd.png)
