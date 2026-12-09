import * as THREE from 'three';
import { readPixelsTopDown } from '/tools/webgl_helpers.js';
export async function render({ width, height }) {
  const canvas = document.createElement('canvas');
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  r.setPixelRatio(1); r.setSize(width, height, false); r.shadowMap.enabled = true;
  const scene = new THREE.Scene(); scene.background = new THREE.Color('#bcd8f0');
  const cam = new THREE.PerspectiveCamera(35, width / height, 0.1, 100); cam.position.set(0, 1.2, 5); cam.lookAt(0, 0.5, 0);
  const sun = new THREE.DirectionalLight('#fff1d6', 3); sun.position.set(-3, 5, 2); sun.castShadow = true; scene.add(sun);
  scene.add(new THREE.HemisphereLight('#cfe6ff', '#6b8f3a', 1));
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.6, 64, 32), new THREE.MeshPhysicalMaterial({ color: '#e8a92c', roughness: 0.5, sheen: 1 }));
  ball.position.y = 0.6; ball.castShadow = true; scene.add(ball);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshStandardMaterial({ color: '#7fae4a' }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
  r.render(scene, cam);
  const gl = r.getContext();
  return { width, height, data: readPixelsTopDown(gl, width, height), meta: { three_revision: THREE.REVISION } };
}
