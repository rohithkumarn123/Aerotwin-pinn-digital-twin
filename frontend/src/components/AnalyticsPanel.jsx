import React from 'react';

const DEEPXDE_VERIFIED = {
  adam_steps: 500,
  adam_loss: '1.59e-02',
  adam_sec: '9.59 s',
  lbfgs_step: 5172,
  lbfgs_loss: '6.45e-06',
  lbfgs_sec: '169.81 s',
  components: [
    { label: 'PDE Residual Loss', value: '3.92e-06' },
    { label: 'Root Boundary BC', value: '7.77e-07' },
    { label: 'Tip Boundary BC', value: '8.50e-07' },
    { label: 'Initial Condition IC', value: '9.05e-07' },
  ],
};

export default function AnalyticsPanel({ metrics, meshData }) {
  if (!metrics) {
    return (
      <div className="analytics-wrap">
        <div className="card"><h2>Loading Evaluation Metrics...</h2></div>
      </div>
    );
  }

  const { benchmarks, inverse_discovery: inv, physics_audit: audit, device } = metrics;
  const maxSpeedup = Math.max(...benchmarks.map((b) => b.speedup_x), 1);
  const lossHistory = meshData?.loss_history || [];
  const maxLoss = Math.max(...lossHistory.map((d) => d.total_loss), 1e-6);
  const meta = meshData?.metadata || {};

  const handleDownloadJson = () => {
    const bundle = {
      project: 'AeroTwin — 3D PINN Digital Twin (Infotact Solutions ITS/DSML/1813)',
      device,
      forward_pinn_metadata: meta,
      forward_pinn_loss_history: lossHistory,
      deepxde_lbfgs: DEEPXDE_VERIFIED,
      physics_audit: audit,
      inverse_discovery: inv,
      gpu_vs_cfd_benchmarks: benchmarks,
    };
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'AeroTwin_Model_Evaluation_Results.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="analytics-wrap">
      <div className="card" style={{ gridColumn: '1 / -1', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h2 style={{ marginBottom: 4 }}>AeroTwin Model Evaluation Results</h2>
          <div className="sub" style={{ marginBottom: 0 }}>
            Verified GPU Hardware: <strong style={{ color: '#38bdf8' }}>{device}</strong> · Ref. No. ITS/DSML/1813
          </div>
        </div>
        <button className="play-btn" onClick={handleDownloadJson}>
          Download Evaluation JSON
        </button>
      </div>

      <div className="card">
        <h2>Week 4 — PINN vs. Traditional CFD Benchmark</h2>
        <div className="sub">Measured on: {device}</div>
        {benchmarks.map((row) => (
          <div className="bar-row" key={row.label}>
            <div className="bar-head">
              <span>{row.label} mesh points</span>
              <strong>
                PINN {row.pinn_sec}s vs CFD {row.cfd_ref_sec}s ({row.speedup_x.toLocaleString()}x)
              </strong>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${Math.max(8, (row.speedup_x / maxSpeedup) * 100)}%`,
                  background: 'linear-gradient(90deg, #38bdf8, #22c55e)',
                }}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="card">
        <h2>Week 3 — Inverse Discovery (Conductivity k)</h2>
        <div className="sub">Recovered from {inv.n_sensors} noisy 3D sensors</div>
        <div className="kpi-row">
          <div className="kpi">
            <div className="k-label">True k (Inconel-718)</div>
            <div className="k-val">{inv.true_k} W/mK</div>
          </div>
          <div className="kpi">
            <div className="k-label">PINN Discovered k</div>
            <div className="k-val">{inv.discovered_k} W/mK</div>
          </div>
          <div className="kpi">
            <div className="k-label">Relative Error</div>
            <div className="k-val">{inv.relative_error_pct}%</div>
          </div>
        </div>
        {inv.history.slice(-6).map((pt) => (
          <div className="bar-row" key={pt.epoch}>
            <div className="bar-head">
              <span>Epoch {pt.epoch}</span>
              <span>k = {pt.k_pred} W/(m·K)</span>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${Math.min(100, (pt.k_pred / (inv.true_k * 1.1)) * 100)}%`,
                  background: '#a855f7',
                }}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="card">
        <h2>Mid-Project Review — Physics Audit</h2>
        <div className="sub">Evaluated on {audit.n_unseen_points.toLocaleString()} unseen sensor-free interior points</div>
        <div className="kpi-row">
          <div className="kpi">
            <div className="k-label">PDE Residual MSE</div>
            <div className="k-val">{audit.pde_residual_mse}</div>
          </div>
          <div className="kpi">
            <div className="k-label">PDE Residual MAE</div>
            <div className="k-val">{audit.pde_residual_mae}</div>
          </div>
          <div className="kpi">
            <div className="k-label">95th Percentile</div>
            <div className="k-val">{audit.pde_residual_p95}</div>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Week 1 &amp; 4 — Forward PyTorch PINN Convergence</h2>
        <div className="sub">
          {meta.epochs ? `${meta.epochs} epochs in ${meta.train_seconds}s · 21-frame inference: ${meta.inference_ms_21_frames} ms` : 'Loaded from blade_mesh.json'}
        </div>
        {lossHistory.length > 0 ? (
          lossHistory.slice(0, 8).map((pt) => (
            <div className="bar-row" key={pt.epoch}>
              <div className="bar-head">
                <span>Epoch {pt.epoch}</span>
                <span>Total: {pt.total_loss} · PDE: {pt.pde_residual_mse}</span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.max(4, (Math.log10(pt.total_loss + 1e-4) + 4) / (Math.log10(maxLoss + 1e-4) + 4) * 100)}%`,
                    background: '#38bdf8',
                  }}
                />
              </div>
            </div>
          ))
        ) : (
          <p style={{ fontSize: 12, color: '#94a3b8' }}>Load your trained blade_mesh.json into frontend/public/ to view live epoch losses.</p>
        )}
      </div>

      <div className="card">
        <h2>Week 2 — DeepXDE (Adam + L-BFGS) Verification</h2>
        <div className="sub">PyTorch backend · 500 Adam steps ({DEEPXDE_VERIFIED.adam_sec}) + L-BFGS to step {DEEPXDE_VERIFIED.lbfgs_step}</div>
        <div className="kpi-row">
          <div className="kpi">
            <div className="k-label">After Adam (500)</div>
            <div className="k-val">{DEEPXDE_VERIFIED.adam_loss}</div>
          </div>
          <div className="kpi">
            <div className="k-label">After L-BFGS</div>
            <div className="k-val">{DEEPXDE_VERIFIED.lbfgs_loss}</div>
          </div>
          <div className="kpi">
            <div className="k-label">Total Steps</div>
            <div className="k-val">{DEEPXDE_VERIFIED.lbfgs_step}</div>
          </div>
        </div>
        {DEEPXDE_VERIFIED.components.map((c) => (
          <div className="bar-head" key={c.label} style={{ padding: '4px 0', borderBottom: '1px solid #1e293b' }}>
            <span style={{ color: '#94a3b8' }}>{c.label}</span>
            <strong style={{ color: '#22c55e' }}>{c.value}</strong>
          </div>
        ))}
      </div>
    </div>
  );
}
