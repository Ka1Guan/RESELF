import * as THREE from 'three';
import { ArcballControls } from 'three/addons/controls/ArcballControls.js';

const canvas = document.getElementById('viewport');
const loading = document.getElementById('loading');
const timeline = document.getElementById('timeline');
const playButton = document.getElementById('play');
const frameNumber = document.getElementById('frame-number');
const inputFrame = document.getElementById('input-frame');
const sceneOverlay = document.getElementById('scene-overlay');
const bodyOverlay = document.getElementById('body-overlay');
const pointSize = document.getElementById('point-size');
const pointSizeValue = document.getElementById('point-size-value');
const confidence = document.getElementById('confidence');
const confidenceValue = document.getElementById('confidence-value');

async function readBinary(name, Type, expectedLength) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(`Could not load ${name} (${response.status})`);
  const buffer = await response.arrayBuffer();
  if (buffer.byteLength !== expectedLength * Type.BYTES_PER_ELEMENT) {
    throw new Error(`Unexpected ${name} size`);
  }
  return new Type(buffer);
}

async function start() {
  const response = await fetch('prediction.json');
  if (!response.ok) throw new Error('Could not load prediction.json');
  const meta = await response.json();
  const [vertices, faces, points, colors, cameraMatrices] = await Promise.all([
    readBinary('vertices.bin', Float32Array, meta.frameCount * meta.vertexCount * 3),
    readBinary('faces.bin', Uint32Array, meta.faceCount * 3),
    meta.sceneFrameCounts ? new Float32Array() : readBinary('points.bin', Float32Array, meta.pointCount * 3),
    meta.sceneFrameCounts ? new Uint8Array() : readBinary('colors.bin', Uint8Array, meta.pointCount * 3),
    readBinary('cameras.bin', Float32Array, meta.frameCount * 16),
  ]);
  if (!meta.frameCount) throw new Error('The prediction has no frames');

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#354550');
  const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
  camera.up.set(0, 0, -1);

  const bounds = new THREE.Box3(
    new THREE.Vector3(...meta.bounds[0]), new THREE.Vector3(...meta.bounds[1])
  );
  const center = bounds.getCenter(new THREE.Vector3());
  const radius = Math.max(1, bounds.getSize(new THREE.Vector3()).length() / 2);
  camera.far = Math.max(1000, radius * 50);
  camera.position.copy(center).add(new THREE.Vector3(1.4, -2.4, -1.2).multiplyScalar(radius));
  camera.lookAt(center);
  camera.updateProjectionMatrix();

  const controls = new ArcballControls(camera, canvas, scene);
  controls.target.copy(center);
  controls.setGizmosVisible(false);
  controls.enableAnimations = false;
  controls.update();
  controls.saveState();

  scene.add(new THREE.HemisphereLight(0xe5f3ff, 0x56637a, 2.2));
  const sunlight = new THREE.DirectionalLight(0xffffff, 2.3);
  sunlight.position.set(1, -2, 3);
  scene.add(sunlight);

  const bodyGeometry = new THREE.BufferGeometry();
  const bodyPositions = new Float32Array(meta.vertexCount * 3);
  bodyGeometry.setAttribute('position', new THREE.BufferAttribute(bodyPositions, 3).setUsage(THREE.DynamicDrawUsage));
  bodyGeometry.setIndex(new THREE.BufferAttribute(faces, 1));
  const body = new THREE.Mesh(bodyGeometry, new THREE.MeshStandardMaterial({
    color: '#e9aa70', roughness: 0.83, metalness: 0.04, side: THREE.DoubleSide,
  }));
  body.frustumCulled = false;
  scene.add(body);

  const pointMaterial = new THREE.PointsMaterial({
    size: Number(pointSize.value), vertexColors: true, sizeAttenuation: true,
  });
  const sceneClouds = new Array(meta.frameCount);
  const sceneLoads = new Array(meta.frameCount);
  const staticCloud = meta.sceneFrameCounts ? null : new THREE.Points(new THREE.BufferGeometry(), pointMaterial);
  if (staticCloud) {
    staticCloud.geometry.setAttribute('position', new THREE.BufferAttribute(points, 3));
    staticCloud.geometry.setAttribute('color', new THREE.Uint8BufferAttribute(colors, 3, true));
    staticCloud.frustumCulled = false;
    scene.add(staticCloud);
    sceneOverlay.disabled = true;
  }
  if (!meta.sceneConfidenceSorted) confidence.disabled = true;

  function refreshScene() {
    const index = Number(timeline.value);
    if (staticCloud) {
      staticCloud.visible = document.querySelector('[data-layer="scene"]').checked;
      return;
    }
    let shown = 0;
    let expected = 0;
    const percentile = Number(confidence.value);
    const visible = document.querySelector('[data-layer="scene"]').checked;
    for (let frame = 0; frame < meta.frameCount; frame++) {
      const active = sceneOverlay.checked ? frame <= index : frame === index;
      const count = Math.ceil(meta.sceneFrameCounts[frame] * (1 - percentile / 100));
      const cloud = sceneClouds[frame];
      if (cloud) {
        cloud.visible = active && visible;
        cloud.geometry.setDrawRange(0, count);
        if (active) shown += count;
      }
      if (active) expected += count;
    }
    const progress = shown === expected ? shown.toLocaleString() : `${shown.toLocaleString()} / ${expected.toLocaleString()}`;
    document.getElementById('details').textContent = `${meta.frameCount} frames · ${progress} scene points`;
  }

  function loadSceneFrame(index) {
    if (sceneLoads[index]) return sceneLoads[index];
    const count = meta.sceneFrameCounts[index];
    const filename = `scene/${String(index).padStart(4, '0')}`;
    sceneLoads[index] = Promise.all([
      readBinary(`${filename}.points.bin`, Float32Array, count * 3),
      readBinary(`${filename}.colors.bin`, Uint8Array, count * 3),
    ]).then(([framePoints, frameColors]) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(framePoints, 3));
      geometry.setAttribute('color', new THREE.Uint8BufferAttribute(frameColors, 3, true));
      const cloud = new THREE.Points(geometry, pointMaterial);
      cloud.frustumCulled = false;
      sceneClouds[index] = cloud;
      scene.add(cloud);
      refreshScene();
    }).catch(error => {
      sceneLoads[index] = null;
      document.getElementById('details').textContent = `Could not load scene points: ${error.message}`;
      console.error(error);
    });
    return sceneLoads[index];
  }

  function showSceneFrame(index) {
    if (!meta.sceneFrameCounts) return;
    const start = sceneOverlay.checked ? 0 : index;
    for (let frame = start; frame <= index; frame++) loadSceneFrame(frame);
    refreshScene();
  }

  const previousBodies = new Array(meta.frameCount);
  const previousBodyMaterial = new THREE.MeshBasicMaterial({
    color: '#f3c7a6', transparent: true, opacity: 0.42, depthWrite: false,
    side: THREE.DoubleSide,
  });
  function refreshBodies() {
    const index = Number(timeline.value);
    for (let frame = 0; frame < meta.frameCount; frame++) {
      if (frame < index && bodyOverlay.checked && !previousBodies[frame]) {
        const geometry = new THREE.BufferGeometry();
        const start = frame * meta.vertexCount * 3;
        geometry.setAttribute('position', new THREE.BufferAttribute(vertices.subarray(start, start + meta.vertexCount * 3), 3));
        geometry.setIndex(new THREE.BufferAttribute(faces, 1));
        previousBodies[frame] = new THREE.Mesh(geometry, previousBodyMaterial);
        previousBodies[frame].frustumCulled = false;
        scene.add(previousBodies[frame]);
      }
      if (previousBodies[frame]) {
        previousBodies[frame].visible = bodyOverlay.checked && frame < index && body.visible;
      }
    }
  }

  const pathPositions = new Float32Array(meta.frameCount * 3);
  const currentCamera = new THREE.Group();
  const frustumVertices = new Float32Array([
    0, 0, 0, -0.7, -0.7, 1,
    0, 0, 0,  0.7, -0.7, 1,
    0, 0, 0,  0.7,  0.7, 1,
    0, 0, 0, -0.7,  0.7, 1,
    -0.7, -0.7, 1,  0.7, -0.7, 1,
     0.7, -0.7, 1,  0.7,  0.7, 1,
     0.7,  0.7, 1, -0.7,  0.7, 1,
    -0.7,  0.7, 1, -0.7, -0.7, 1,
  ]);
  const frustumGeometry = new THREE.BufferGeometry();
  frustumGeometry.setAttribute('position', new THREE.BufferAttribute(frustumVertices, 3));
  const frustumLines = new THREE.LineSegments(frustumGeometry, new THREE.LineBasicMaterial({
    color: '#f6d37d',
  }));
  currentCamera.add(frustumLines);
  if (meta.hasImages) {
    const cameraTexture = new THREE.Texture(inputFrame);
    cameraTexture.colorSpace = THREE.SRGBColorSpace;
    inputFrame.addEventListener('load', () => { cameraTexture.needsUpdate = true; });
    const cameraImage = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 1.4), new THREE.MeshBasicMaterial({
      map: cameraTexture, side: THREE.DoubleSide, toneMapped: false,
    }));
    cameraImage.position.z = 1.002;
    currentCamera.add(cameraImage);
  }
  currentCamera.scale.setScalar(Math.max(0.12, radius * 0.12));
  scene.add(currentCamera);
  const cameraMatrix = new THREE.Matrix4();
  for (let index = 0; index < meta.frameCount; index++) {
    const offset = index * 16;
    pathPositions.set(cameraMatrices.subarray(offset + 3, offset + 4), index * 3);
    pathPositions[index * 3 + 1] = cameraMatrices[offset + 7];
    pathPositions[index * 3 + 2] = cameraMatrices[offset + 11];
  }
  const pathGeometry = new THREE.BufferGeometry();
  pathGeometry.setAttribute('position', new THREE.BufferAttribute(pathPositions, 3));
  const path = new THREE.Line(pathGeometry, new THREE.LineBasicMaterial({ color: '#f6d37d' }));
  scene.add(path);

  function showFrame(index) {
    const offset = index * meta.vertexCount * 3;
    bodyPositions.set(vertices.subarray(offset, offset + bodyPositions.length));
    bodyGeometry.attributes.position.needsUpdate = true;
    bodyGeometry.computeVertexNormals();
    const c = cameraMatrices.subarray(index * 16, (index + 1) * 16);
    cameraMatrix.set(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]);
    currentCamera.position.set(c[3], c[7], c[11]);
    currentCamera.quaternion.setFromRotationMatrix(cameraMatrix);
    timeline.value = index;
    frameNumber.textContent = `${index + 1} / ${meta.frameCount} · source ${meta.frameIndices[index]}`;
    if (meta.hasImages) inputFrame.src = `frames/${String(index).padStart(4, '0')}.jpg`;
    showSceneFrame(index);
    refreshBodies();
  }

  document.getElementById('title').textContent = meta.title;
  document.getElementById('details').textContent = `${meta.frameCount} frames · ${meta.pointCount.toLocaleString()} scene points`;
  if (!meta.hasImages) inputFrame.hidden = true;
  timeline.max = meta.frameCount - 1;
  timeline.addEventListener('input', () => showFrame(Number(timeline.value)));
  document.querySelectorAll('[data-layer]').forEach(input => {
    const objects = { body, path, camera: currentCamera };
    input.addEventListener('change', () => {
      if (input.dataset.layer === 'scene') refreshScene();
      else objects[input.dataset.layer].visible = input.checked;
      if (input.dataset.layer === 'body') refreshBodies();
    });
  });
  sceneOverlay.addEventListener('change', () => showSceneFrame(Number(timeline.value)));
  bodyOverlay.addEventListener('change', refreshBodies);
  pointSize.addEventListener('input', () => {
    pointMaterial.size = Number(pointSize.value);
    pointSizeValue.value = `${Math.round(pointMaterial.size * 1000)} mm`;
  });
  confidence.addEventListener('input', () => {
    confidenceValue.value = `${confidence.value}%`;
    refreshScene();
  });
  document.getElementById('reset').addEventListener('click', () => controls.reset());
  let playing = false;
  playButton.addEventListener('click', () => {
    playing = !playing;
    playButton.textContent = playing ? 'Pause' : 'Play';
  });
  showFrame(0);
  loading.remove();

  let lastTime = performance.now();
  let accumulator = 0;
  function render(now) {
    const elapsed = Math.min((now - lastTime) / 1000, 0.2);
    lastTime = now;
    if (playing) {
      accumulator += elapsed;
      if (accumulator >= 1 / meta.fps) {
        const framesElapsed = Math.floor(accumulator * meta.fps);
        accumulator -= framesElapsed / meta.fps;
        showFrame((Number(timeline.value) + framesElapsed) % meta.frameCount);
      }
    } else {
      accumulator = 0;
    }
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * renderer.getPixelRatio()) || canvas.height !== Math.round(height * renderer.getPixelRatio())) {
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      controls.update();
    }
    renderer.render(scene, camera);
    requestAnimationFrame(render);
  }
  requestAnimationFrame(render);
}

start().catch(error => {
  console.error(error);
  loading.textContent = `Unable to open the reconstruction: ${error.message}`;
});
