import React, { useEffect, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, OrbitControls } from '@react-three/drei';
import TurbineBladeScene from './components/TurbineBladeScene.jsx';
import AnalyticsPanel from './components/AnalyticsPanel.jsx';

export default function App() {
  const [meshData, setMeshData] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [activeTab, setActiveTab] = useState('twin');
  const [frameIndex, setFrameIndex] = useState(10);
  const [isPlaying, setIsPlaying] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [showSensors, setShowSensors] = useState(true);

  useEffect(() => {
    fetch('/blade_mesh.json').then((r) => r.json()).then(setMeshData).catch(console.error);
    fetch('/evaluation_metrics.json').then((r) => r.json()).then(setMetrics).catch(console.error);
  }, []);

  const times = meshData?.times || [0];

  useEffect(() => {
    if (!isPlaying || times.length <= 1) return;
    const timer = setInterval(() => {
      setFrameIndex((prev) => (prev + 1) % times.length);
    }, 350);
    return () => clearInterval(timer);
  }, [isPlaying, times.length]);

  const currentTime = times[frameIndex] ?? 0;
  const meta = meshData?.metadata;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <span className="badge">AeroTwin · Full Digital Twin</span>
        <h1>Turbine Blade PINN</h1>
        <p>3D Physics-Informed Neural Network thermal visualizer, inverse discovery &amp; CFD benchmark suite.</p>

        <div className="tab-bar">
          <button
            className={`tab-btn ${activeTab === 'twin' ? 'active' : ''}`}
            onClick={() => setActiveTab('twin')}
          >
            3D Digital Twin
          </button>
          <button
            className={`tab-btn ${activeTab === 'analytics' ? 'active' : ''}`}
            onClick={() => setActiveTab('analytics')}
          >
            Model Evaluation
          </button>
        </div>

        <div className="control-group">
          <label>
            <span>Thermal Heatmap</span>
            <input type="checkbox" checked={showHeatmap} onChange={(e) => setShowHeatmap(e.target.checked)} />
          </label>
          <label>
            <span>Thermocouple Sensors (8)</span>
            <input type="checkbox" checked={showSensors} onChange={(e) => setShowSensors(e.target.checked)} />
          </label>
          <label>
            <span>Wireframe Mesh</span>
            <input type="checkbox" checked={wireframe} onChange={(e) => setWireframe(e.target.checked)} />
          </label>
        </div>

        <div className="control-group">
          <label>
            <span>Time-Series Playback (0–10s)</span>
            <strong>{currentTime.toFixed(1)} s</strong>
          </label>
          <input
            type="range"
            min={0}
            max={Math.max(times.length - 1, 0)}
            value={frameIndex}
            onChange={(e) => {
              setIsPlaying(false);
              setFrameIndex(Number(e.target.value));
            }}
          />
          <button className="play-btn" onClick={() => setIsPlaying((p) => !p)}>
            {isPlaying ? 'Pause Playback' : 'Play 10s Heat Propagation'}
          </button>
        </div>

        <div className="control-group">
          <span style={{ fontSize: 12, color: '#cbd5e1' }}>Temperature Scale (K)</span>
          <div className="colorbar" />
          <div className="colorbar-labels">
            <span>{meta ? `${meta.t_min_k} K` : '650 K'}</span>
            <span>{meta ? `${Math.round((meta.t_min_k + meta.t_max_k) / 2)} K` : '1000 K'}</span>
            <span>{meta ? `${meta.t_max_k} K` : '1350 K'}</span>
          </div>
        </div>

        {meta && (
          <div className="control-group" style={{ fontSize: 12, color: '#94a3b8' }}>
            <div>Vertices: <strong style={{ color: '#f8fafc' }}>{meta.n_vertices}</strong></div>
            <div>Triangles: <strong style={{ color: '#f8fafc' }}>{meta.n_faces}</strong></div>
            <div>Data Source: <strong style={{ color: '#38bdf8' }}>{meta.source}</strong></div>
          </div>
        )}
      </aside>

      <main className="main-area">
        {activeTab === 'twin' ? (
          <Canvas camera={{ position: [3.2, 2.2, 3.8], fov: 45 }}>
            <color attach="background" args={['#0b1120']} />
            <ambientLight intensity={0.7} />
            <directionalLight position={[5, 8, 5]} intensity={1.1} />
            <directionalLight position={[-5, -4, -5]} intensity={0.4} />
            <TurbineBladeScene
              meshData={meshData}
              frameIndex={frameIndex}
              showHeatmap={showHeatmap}
              wireframe={wireframe}
              showSensors={showSensors}
            />
            <Grid infiniteGrid fadeDistance={18} cellColor="#1e293b" sectionColor="#334155" />
            <OrbitControls makeDefault />
          </Canvas>
        ) : (
          <AnalyticsPanel metrics={metrics} meshData={meshData} />
        )}
      </main>
    </div>
  );
}
