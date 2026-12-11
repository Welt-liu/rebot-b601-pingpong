import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const PRESETS = {
  default: { pos: [1.08, -1.32, 0.88], target: [0.24, 0.01, 0.36] },
  side: { pos: [0.44, -1.45, 0.52], target: [0.34, 0.0, 0.38] },
  top: { pos: [0.44, -0.18, 1.52], target: [0.34, 0.0, 0.36] },
};

const RALLY_PRESETS = {
  default: { pos: [2.00, -2.13, 1.16], target: [0.62, 0.03, 0.56] },
  side: { pos: [0.62, -2.55, 0.85], target: [0.62, 0.03, 0.58] },
  top: { pos: [0.62, -0.22, 2.42], target: [0.62, 0.03, 0.42] },
};

function duelPresets(middle) {
  return {
    default: { pos: [middle + 0.6, -2.95, 1.45], target: [middle, 0.1, 0.43] },
    side: { pos: [middle, -3.1, 0.85], target: [middle, 0.1, 0.43] },
    top: { pos: [middle, -0.18, 3.12], target: [middle, 0.1, 0.28] },
  };
}

function geometryFromModel(model, mesh) {
  const start = model.mesh_vertadr[mesh] * 3;
  const length = model.mesh_vertnum[mesh] * 3;
  const firstFace = model.mesh_faceadr[mesh] * 3;
  const lastFace = firstFace + model.mesh_facenum[mesh] * 3;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(model.mesh_vert.slice(start, start + length), 3));
  geometry.setIndex(new THREE.BufferAttribute(Uint32Array.from(model.mesh_face.subarray(firstFace, lastFace)), 1));
  geometry.computeVertexNormals();
  return geometry;
}

function updateMatrix(mesh, positions, matrices, id) {
  const p = id * 3;
  const r = id * 9;
  mesh.matrix.set(
    matrices[r], matrices[r + 1], matrices[r + 2], positions[p],
    matrices[r + 3], matrices[r + 4], matrices[r + 5], positions[p + 1],
    matrices[r + 6], matrices[r + 7], matrices[r + 8], positions[p + 2],
    0, 0, 0, 1,
  );
  mesh.matrixWorldNeedsUpdate = true;
}

export function createView(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.06;
  renderer.domElement.setAttribute('aria-hidden', 'true');
  container.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xede8dc);
  scene.fog = new THREE.FogExp2(0xede8dc, 0.14);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  scene.environmentIntensity = 0.4;
  pmrem.dispose();

  const camera = new THREE.PerspectiveCamera(34, 1, 0.05, 25);
  camera.up.set(0, 0, 1);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.09;
  controls.minDistance = 0.55;
  controls.maxDistance = 3.2;
  controls.minPolarAngle = 0.08;
  controls.maxPolarAngle = Math.PI * 0.485;
  controls.screenSpacePanning = false;

  let demo = null;
  let presets = PRESETS;
  let minHorizontalFov = 30;
  let cameraTransition = null;
  let cameraDirty = true;

  function snapCamera(name) {
    const preset = presets[name] ?? presets.default;
    camera.position.set(...preset.pos);
    controls.target.set(...preset.target);
    controls.update();
    cameraDirty = true;
  }

  function setPreset(name) {
    const preset = presets[name] ?? presets.default;
    cameraTransition = {
      toPos: new THREE.Vector3(...preset.pos),
      toTarget: new THREE.Vector3(...preset.target),
    };
    cameraDirty = true;
  }

  controls.addEventListener('change', () => { cameraDirty = true; });
  controls.addEventListener('start', () => { cameraTransition = null; });
  snapCamera('default');

  // Studio three-point lighting
  scene.add(new THREE.HemisphereLight(0xfffdf8, 0xa89f8d, 1.3));
  const key = new THREE.DirectionalLight(0xfff4e2, 2.35);
  key.position.set(0.35, -1.2, 2.5);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -0.95, right: 0.95, top: 0.95, bottom: -0.95, near: 0.1, far: 5 });
  key.shadow.normalBias = 0.002;
  key.shadow.bias = -0.0002;
  scene.add(key, key.target);

  const rim = new THREE.DirectionalLight(0xd9ebff, 1.05);
  rim.position.set(-0.4, 1.6, 1.05);
  scene.add(rim);

  // Studio floor + subtle turntable pad under the robot base
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(32, 32),
    new THREE.MeshStandardMaterial({ color: 0xe5dfd2, roughness: 0.96, metalness: 0.0 }),
  );
  floor.position.z = -0.002;
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(16, 160, 0xc3bba9, 0xd4cdbc);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = -0.001;
  grid.material.transparent = true;
  grid.material.opacity = 0.42;
  grid.material.depthWrite = false;
  scene.add(grid);

  const stagePad = new THREE.Mesh(
    new THREE.CylinderGeometry(0.62, 0.63, 0.004, 64),
    new THREE.MeshStandardMaterial({ color: 0xf4efe4, roughness: 0.9, metalness: 0.0 }),
  );
  stagePad.rotation.x = Math.PI / 2;
  stagePad.position.set(0.22, 0, 0);
  stagePad.receiveShadow = true;
  scene.add(stagePad);

  const stageOutline = new THREE.Mesh(
    new THREE.RingGeometry(0.618, 0.626, 72),
    new THREE.MeshBasicMaterial({ color: 0x181a1b, transparent: true, opacity: 0.22, side: THREE.DoubleSide }),
  );
  stageOutline.position.set(0.22, 0, 0.0025);
  scene.add(stageOutline);

  function stepCamera() {
    if (cameraTransition) {
      camera.position.lerp(cameraTransition.toPos, 0.16);
      controls.target.lerp(cameraTransition.toTarget, 0.16);
      if (camera.position.distanceTo(cameraTransition.toPos) < 0.004 &&
          controls.target.distanceTo(cameraTransition.toTarget) < 0.004) {
        camera.position.copy(cameraTransition.toPos);
        controls.target.copy(cameraTransition.toTarget);
        cameraTransition = null;
      }
      cameraDirty = true;
    }
    controls.update();
    const moved = cameraDirty;
    cameraDirty = false;
    return moved;
  }

  function render() {
    demo?.update?.();
    renderer.render(scene, camera);
  }

  function setSimulation(model, simulation, config, preset) {
    const next = createDemoObjects(container, camera, model, simulation, config);
    if (demo) {
      scene.remove(demo.root);
      demo.dispose();
    }
    demo = next;
    scene.add(demo.root);
    const duel = simulation.mode === 'duel';
    const middle = duel ? config.opponentBase[0] * 0.5 : 0.22;
    stagePad.position.x = middle;
    stageOutline.position.x = middle;
    const width = duel ? (middle + 0.34) / 0.62 : 1;
    stagePad.scale.x = width;
    stageOutline.scale.x = width;
    key.target.position.x = duel ? middle : 0;
    key.position.x = key.target.position.x + 0.35;
    const shadowSize = duel ? 1.65 : 0.95;
    Object.assign(key.shadow.camera, { left: -shadowSize, right: shadowSize, top: shadowSize, bottom: -shadowSize });
    key.shadow.camera.updateProjectionMatrix();
    presets = duel ? duelPresets(middle) : simulation.mode === 'rally' ? RALLY_PRESETS : PRESETS;
    minHorizontalFov = duel ? 52 : 30;
    fitCamera();
    cameraTransition = null;
    snapCamera(preset);
  }

  function fitCamera() {
    const halfWidth = THREE.MathUtils.degToRad(minHorizontalFov / 2);
    const portraitFov = 2 * Math.atan(Math.tan(halfWidth) / camera.aspect);
    camera.fov = Math.max(34, THREE.MathUtils.radToDeg(portraitFov));
    camera.updateProjectionMatrix();
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = container;
    if (!width || !height) return;
    camera.aspect = width / height;
    fitCamera();
    renderer.setSize(width, height, false);
    cameraDirty = true;
    render();
  }

  new ResizeObserver(resize).observe(container);
  resize();

  return {
    render,
    stepCamera,
    aimAt(x, y) { return demo.aimAt(x, y); },
    setAim(point) { demo.setAim(point); },
    setPreset,
    setSimulation,
    freezeSimulation() { if (demo) demo.update = null; },
  };
}

function createDemoObjects(container, camera, model, simulation, config) {
  const root = new THREE.Group();
  const rally = simulation.mode === 'rally';
  const balance = simulation.mode === 'balance';
  // Robot meshes
  const arm = [];
  const geometries = new Map();
  for (let id = 0; id < model.ngeom; id++) {
    // The URDF imports visible CAD parts in group 1 and collision meshes in group 0.
    const meshId = model.geom_dataid[id];
    if (model.geom_group[id] !== 1 || meshId < 0) continue;
    const [r, g, b] = model.geom_rgba.subarray(id * 4, id * 4 + 3);
    const material = new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace),
      metalness: r > 0.65 && b > 0.65 ? 0.56 : 0.12,
      roughness: 0.42,
    });
    if (!geometries.has(meshId)) geometries.set(meshId, geometryFromModel(model, meshId));
    const mesh = new THREE.Mesh(geometries.get(meshId), material);
    mesh.matrixAutoUpdate = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    root.add(mesh);
    arm.push({ id, mesh });
  }

  // Single ping-pong ball
  const sphere = new THREE.SphereGeometry(config.ballRadius, 36, 24);
  const orange = new THREE.MeshStandardMaterial({ color: 0xff6b2b, roughness: 0.38, metalness: 0.02 });
  const ballMesh = new THREE.Mesh(sphere, orange);
  ballMesh.castShadow = true;
  ballMesh.receiveShadow = true;
  ballMesh.matrixAutoUpdate = false;
  root.add(ballMesh);

  function updateObjects() {
    const { data, ball } = simulation;
    const positions = data.geom_xpos;
    const matrices = data.geom_xmat;
    for (const { id, mesh } of arm) updateMatrix(mesh, positions, matrices, id);
    ballMesh.visible = ball.visible;
    if (ball.visible) updateMatrix(ballMesh, positions, matrices, ball.geom);
  }

  function dispose() {
    const meshes = new Set();
    const materials = new Set();
    root.traverse(({ geometry, material }) => {
      if (geometry) meshes.add(geometry);
      if (material) materials.add(material);
    });
    meshes.forEach((geometry) => geometry.dispose());
    materials.forEach((material) => material.dispose());
  }

  if (simulation.mode === 'duel') return { root, update: updateObjects, dispose };

  // Horizontal drop zone, or an upright return target and a separate serve area.
  const { aimCenter, aimRadius, releasePoint } = simulation;
  const zone = new THREE.Group();
  zone.position.set(...(rally ? simulation.rallyTarget : aimCenter));
  if (rally) zone.rotation.y = Math.PI / 2;
  const radius = rally ? 0.09 : aimRadius;
  root.add(zone);

  const discMat = new THREE.MeshBasicMaterial({
    color: 0xff6b2b, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false,
  });
  const disc = new THREE.Mesh(new THREE.CircleGeometry(radius, 64), discMat);

  const ringMat = new THREE.MeshBasicMaterial({
    color: 0xff6b2b, transparent: true, opacity: 0.88, side: THREE.DoubleSide, depthWrite: false,
  });
  const ring = new THREE.Mesh(new THREE.RingGeometry(radius - 0.0032, radius, 64), ringMat);

  const tickGeo = new THREE.PlaneGeometry(0.014, 0.0024);
  const tickMat = new THREE.MeshBasicMaterial({
    color: 0x181a1b, transparent: true, opacity: 0.45, side: THREE.DoubleSide, depthWrite: false,
  });
  const ticks = new THREE.Group();
  for (let i = 0; i < 4; i++) {
    const tick = new THREE.Mesh(tickGeo, tickMat);
    const angle = (i * Math.PI) / 2;
    tick.position.set(Math.cos(angle) * (radius - 0.01), Math.sin(angle) * (radius - 0.01), 0.0004);
    tick.rotation.z = angle;
    ticks.add(tick);
  }
  zone.add(disc, ring, ticks);

  const aimZone = rally ? new THREE.Group() : zone;
  if (rally) {
    aimZone.position.set(...aimCenter);
    const outline = new THREE.Mesh(
      new THREE.RingGeometry(aimRadius - 0.002, aimRadius, 96),
      new THREE.MeshBasicMaterial({ color: 0x181a1b, transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false }),
    );
    aimZone.add(outline);
    root.add(aimZone);
  }

  const held = new THREE.Mesh(sphere, new THREE.MeshStandardMaterial({
    color: 0xff7c43, transparent: true, opacity: 0.62, roughness: 0.4, depthWrite: false,
  }));
  const dropHeight = config.dropHeight ?? 0;
  const guideGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, -config.ballRadius),
    new THREE.Vector3(0, 0, -dropHeight),
  ]);
  const guideLine = new THREE.Line(
    guideGeo,
    new THREE.LineDashedMaterial({ color: 0x181a1b, dashSize: 0.014, gapSize: 0.01, transparent: true, opacity: 0.55 }),
  );
  guideLine.computeLineDistances();

  const landingRing = new THREE.Mesh(
    new THREE.RingGeometry(config.ballRadius * 0.6, config.ballRadius * 0.95, 32),
    new THREE.MeshBasicMaterial({ color: 0x181a1b, transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false }),
  );
  landingRing.position.z = -dropHeight + 0.001;

  const previewGroup = new THREE.Group();
  previewGroup.add(held, guideLine, landingRing);
  guideLine.visible = !balance && !rally;
  landingRing.visible = !balance;
  aimZone.add(previewGroup);

  const ray = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const hit = new THREE.Vector3();
  const aimPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -aimCenter[2]);
  let aim = null;

  function aimAt(clientX, clientY) {
    const rect = container.getBoundingClientRect();
    pointer.set(2 * (clientX - rect.left) / rect.width - 1, 1 - 2 * (clientY - rect.top) / rect.height);
    ray.setFromCamera(pointer, camera);
    if (!ray.ray.intersectPlane(aimPlane, hit)) return null;
    return releasePoint(hit.x, hit.y);
  }

  function update() {
    updateObjects();
    const { ball, state } = simulation;

    if (rally) zone.position.set(...simulation.rallyTarget);
    if (balance) zone.visible = !ball.active || Boolean(aim);

    const showCenterPreview = !rally && !aim && state.phase === 'ready';
    previewGroup.visible = Boolean(aim) || showCenterPreview;
    previewGroup.position.set(
      aim ? aim[0] - aimCenter[0] : 0,
      aim ? aim[1] - aimCenter[1] : 0,
      0,
    );
    container.dataset.aim = aim ? 'ready' : '';
  }

  return {
    root,
    update,
    aimAt,
    setAim(point) { aim = point; },
    dispose,
  };
}
