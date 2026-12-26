import React, { useMemo } from 'react';
import * as THREE from 'three';

function temperatureToRGB(t, tMin, tMax) {
  const u = Math.min(1, Math.max(0, (t - tMin) / Math.max(tMax - tMin, 1e-6)));
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * u - 3)));
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * u - 2)));
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * u - 1)));
  return [r, g, b];
}

export default function TurbineBladeScene({
  meshData,
  frameIndex,
  showHeatmap,
  wireframe,
  showSensors,
}) {
  const geometry = useMemo(() => {
    if (!meshData) return null;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(meshData.vertices), 3));
    geom.setIndex(meshData.indices);
    geom.computeVertexNormals();

    const temps = meshData.temperature_frames[frameIndex] || meshData.temperature_frames[0];
    const { t_min_k, t_max_k } = meshData.metadata;
    const colors = new Float32Array(temps.length * 3);

    for (let i = 0; i < temps.length; i++) {
      const [r, g, b] = temperatureToRGB(temps[i], t_min_k, t_max_k);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return geom;
  }, [meshData, frameIndex]);

  if (!geometry) return null;
  const scale = 12;

  return (
    <group>
      <mesh geometry={geometry} scale={[scale, scale, scale]}>
        <meshStandardMaterial
          vertexColors={showHeatmap}
          color={showHeatmap ? '#ffffff' : '#94a3b8'}
          metalness={0.35}
          roughness={0.45}
          wireframe={wireframe}
          side={THREE.DoubleSide}
        />
      </mesh>

      {showSensors &&
        (meshData.sensors || []).map((s) => (
          <mesh
            key={s.id}
            position={[s.position[0] * scale, s.position[1] * scale, s.position[2] * scale]}
          >
            <sphereGeometry args={[0.045, 16, 16]} />
            <meshStandardMaterial color="#facc15" emissive="#ca8a04" emissiveIntensity={0.6} />
          </mesh>
        ))}
    </group>
  );
}
