import * as THREE from 'three';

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

export function createView(container, model, simulation, config) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.domElement.setAttribute('aria-hidden', 'true');
  container.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdbe5eb);
  scene.fog = new THREE.FogExp2(0xdbe5eb, 0.12);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 15);
  camera.up.set(0, 0, 1);

  scene.add(new THREE.HemisphereLight(0xf7fcff, 0x888b76, 1.45));
  const key = new THREE.DirectionalLight(0xfff2df, 2.5);
  key.position.set(0.22, -1.15, 2.6);
  key.castShadow = true;
  key.shadow.mapSize.set(1536, 1536);
  Object.assign(key.shadow.camera, { left: -0.95, right: 0.95, top: 0.95, bottom: -0.95, near: 0.1, far: 5 });
  key.shadow.normalBias = 0.002;
  key.shadow.bias = -0.0002;
  scene.add(key);

  const fill = new THREE.DirectionalLight(0xd0e7ff, 1.15);
  fill.position.set(0.3, 1.5, 0.9);
  scene.add(fill);

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(30, 30),
    new THREE.MeshStandardMaterial({ color: 0xcbdade, roughness: 0.98 }),
  );
  floor.position.z = -0.001;
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(16, 160, 0x9eafb3, 0x9eafb3);
  grid.rotation.x = Math.PI / 2;
  grid.material.transparent = true;
  grid.material.opacity = 0.32;
  grid.material.depthWrite = false;
  scene.add(grid);

  const arm = [];
  for (let id = 0; id < model.ngeom; id++) {
    // The URDF imports visible CAD parts in group 1 and collision meshes in group 0.
    const meshId = model.geom_dataid[id];
    if (model.geom_group[id] !== 1 || meshId < 0) continue;
    const [r, g, b] = model.geom_rgba.subarray(id * 4, id * 4 + 3);
    const material = new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace),
      metalness: r > 0.65 && b > 0.65 ? 0.53 : 0.12,
      roughness: 0.48,
    });
    const mesh = new THREE.Mesh(geometryFromModel(model, meshId), material);
    mesh.matrixAutoUpdate = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
    arm.push({ id, mesh });
  }

  const sphere = new THREE.SphereGeometry(config.ballRadius, 32, 20);
  const orange = new THREE.MeshStandardMaterial({ color: 0xff751e, roughness: 0.42 });
  const ballMeshes = simulation.balls.map(() => {
    const mesh = new THREE.Mesh(sphere, orange);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
    return mesh;
  });
  const { dropCenter, dropRadius } = simulation;
  const zone = new THREE.Group();
  zone.position.set(...dropCenter);
  scene.add(zone);
  const disc = new THREE.Mesh(new THREE.CircleGeometry(dropRadius, 64), new THREE.MeshBasicMaterial({
    color: 0xd05a26, transparent: true, opacity: 0.09, side: THREE.DoubleSide, depthWrite: false,
  }));
  const ring = new THREE.Mesh(new THREE.RingGeometry(dropRadius - 0.0025, dropRadius, 64), new THREE.MeshBasicMaterial({
    color: 0xa84728, transparent: true, opacity: 0.72, side: THREE.DoubleSide, depthWrite: false,
  }));
  zone.add(disc, ring);
  const held = new THREE.Mesh(sphere, new THREE.MeshStandardMaterial({
    color: 0xf37a40, transparent: true, opacity: 0.55, roughness: 0.52, depthWrite: false,
  }));
  zone.add(held);

  const ray = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const hit = new THREE.Vector3();
  const dropPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -dropCenter[2]);
  let aim = null;

  function aimAt(clientX, clientY) {
    const rect = container.getBoundingClientRect();
    pointer.set(2 * (clientX - rect.left) / rect.width - 1, 1 - 2 * (clientY - rect.top) / rect.height);
    ray.setFromCamera(pointer, camera);
    if (!ray.ray.intersectPlane(dropPlane, hit)) return null;
    if (Math.hypot(hit.x - dropCenter[0], hit.y - dropCenter[1]) > dropRadius) return null;
    return [hit.x, hit.y];
  }

  function render() {
    const { data, balls, state, releasePoint } = simulation;
    const positions = data.geom_xpos;
    const matrices = data.geom_xmat;
    for (const { id, mesh } of arm) updateMatrix(mesh, positions, matrices, id);
    for (const [i, ball] of balls.entries()) {
      const mesh = ballMeshes[i];
      mesh.visible = ball.visible;
      if (ball.visible) updateMatrix(mesh, positions, matrices, ball.geom);
    }
    const available = aim && releasePoint(...aim);
    held.visible = Boolean(available) || (!aim && state.phase === 'ready');
    held.position.set(available ? available[0] - dropCenter[0] : 0, available ? available[1] - dropCenter[1] : 0, 0);
    container.dataset.aim = available ? 'ready' : aim ? 'busy' : '';
    renderer.render(scene, camera);
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = container;
    if (!width || !height) return;
    const aspect = width / height;
    const halfHeight = Math.max(0.455, 0.53 / aspect);
    camera.left = -halfHeight * aspect;
    camera.right = halfHeight * aspect;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.position.set(1.30, -2.08, 1.17);
    camera.lookAt(0.25, 0.015, 0.40);
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    render();
  }
  new ResizeObserver(resize).observe(container);
  resize();
  return { render, aimAt, setAim(point) { aim = point; } };
}
