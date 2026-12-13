import * as T from './three.min.js';

const presets = {
  bright: [0xfff4e4, 2.4, 0.64, .92],
  warm: [0xffc593, 2.5, 0.56, 1.08],
  soft: [0xebf6ff, 1.0, 1.05, 1.12],
  dark: [0xcadfff, 1.6, 0.42, 0.96],
};

function dispose(group) {
  const textures = new Set();
  group.traverse(node => {
    node.geometry?.dispose();
    if (!node.material) return;
    for (const value of Object.values(node.material)) {
      if (value?.isTexture) textures.add(value);
    }
    node.material.dispose();
  });
  textures.forEach(t => { t.dispose(); t.image?.close?.(); });
  group.clear();
}

// Soft contact footprints on a transparent stage. The directional light
// casts the actual mesh shadows on the tabletop.
function footprints(model, table) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const gradient = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  gradient.addColorStop(0, '#000');
  gradient.addColorStop(0.45, '#0006');
  gradient.addColorStop(1, '#0000');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 128, 128);
  const map = new T.CanvasTexture(canvas);
  const group = new T.Group();
  function add(x, y, z, w, d, opacity) {
    const material = new T.MeshBasicMaterial({map, transparent: true, opacity, depthWrite: false});
    const mesh = new T.Mesh(new T.PlaneGeometry(w, d), material);
    mesh.position.set(x, y, z);
    mesh.rotation.x = -Math.PI / 2;
    group.add(mesh);
  }
  const {width_m: w, depth_m: d, height_m: h} = table;
  const floor = new T.Mesh(new T.PlaneGeometry(4, 4),
    new T.ShadowMaterial({opacity: .105, depthWrite: false}));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -h;
  floor.receiveShadow = true;
  group.add(floor);
  add(.04, -h, .01, w * 1.7, d * 1.78, .125);
  if (table.pedestal_style === 'single_post') {
    add(0, -h, 0, .65, .65, .47);
  } else {
    for (const x of [-1, 1]) for (const z of [-1, 1]) {
      const oval = table.shape === 'oval';
      const dx = x * (oval ? .31 : .537);
      const dz = z * (oval ? .165 : .25);
      add(dx, -h, dz, .21, .16, .24);
      add(dx, -h, dz, .1, .08, .48);
    }
  }
  for (const node of model.children) {
    if (node.name === 'table') continue;
    const box = new T.Box3().setFromObject(node);
    const center = box.getCenter(new T.Vector3());
    const size = box.getSize(new T.Vector3());
    const width = Math.min(w - 2 * Math.abs(center.x), size.x * 1.45);
    const depth = Math.min(d - 2 * Math.abs(center.z), size.z * 1.45);
    add(center.x, .001, center.z, width, depth, .36);
  }
  return group;
}

export function createStudio(canvas, {onPick, onMove, onDraw, onLost}) {
  const renderer = new T.WebGLRenderer({canvas, alpha: true, antialias: true, powerPreference: 'low-power'});
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const scene = new T.Scene();
  const room = new T.RoomEnvironment();
  const pmrem = new T.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(room, .04).texture;
  pmrem.dispose();
  room.dispose();
  const key = new T.DirectionalLight();
  key.position.set(-1.35, 3.6, .6);
  key.castShadow = true;
  key.shadow.mapSize.set(1536, 1536);
  Object.assign(key.shadow.camera, {left: -.83, right: .83, top: .83, bottom: -.83, near: .5, far: 6});
  key.shadow.camera.updateProjectionMatrix();
  Object.assign(key.shadow, {bias: -.00022, normalBias: .002, radius: 9});
  const rim = new T.DirectionalLight(0xebf3ff, .95);
  rim.position.set(1, 1, -2);
  const grid = new T.GridHelper(5, 50, 0xf1662c, 0x88919c);
  grid.material.transparent = true;
  grid.material.opacity = .23;
  grid.visible = false;
  const boxes = new T.Group();
  scene.add(key, rim, new T.HemisphereLight(0xffffff, 0xffefda, .33), grid, boxes);

  const camera = new T.PerspectiveCamera(28, 1, .01, 35);
  const controls = new T.OrbitControls(camera, canvas);
  controls.minDistance = .15;
  controls.maxDistance = 5;
  controls.maxPolarAngle = Math.PI * .86;
  controls.autoRotateSpeed = 1.05;
  controls.enablePan = false;
  const raycaster = new T.Raycaster();
  const loader = new T.GLTFLoader();
  const surfaces = new WeakMap();
  const lines = new T.MeshBasicMaterial({wireframe: true, color: 0x437499});
  let model, shadow, layout, selected, points, down;
  let frame = 0, visible = true, lastTime = 0, view = 'hero';
  let wire = false, bounds = false;

  function draw(time) {
    if (controls.autoRotate) controls.update(Math.min((time - lastTime) / 1000, .05));
    lastTime = time;
    frame = 0;
    if (!model) return;
    renderer.render(scene, camera);
    onDraw(name => {
      const point = points.get(name)?.clone().project(camera);
      if (point) return [(1 + point.x) * 50, (1 - point.y) * 50];
    });
    if (controls.autoRotate) invalidate();
  }
  function invalidate() {
    if (visible && !frame) frame = requestAnimationFrame(draw);
  }
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    invalidate();
  }).observe(canvas);
  let interacting = false;
  controls.addEventListener('start', () => { interacting = true; });
  controls.addEventListener('end', () => { interacting = false; });
  controls.addEventListener('change', () => {
    if (interacting) {
      controls.autoRotate = false;
      view = null;
      onMove();
    }
    invalidate();
  });
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); onLost(); });
  canvas.addEventListener('webglcontextrestored', () => location.reload());
  canvas.addEventListener('pointerdown', e => {
    down = e.isPrimary && !e.button ? [e.clientX, e.clientY] : null;
  });
  canvas.addEventListener('pointerup', e => {
    if (!model || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const rect = canvas.getBoundingClientRect();
    raycaster.setFromCamera(new T.Vector2(
      (e.clientX - rect.left) / rect.width * 2 - 1,
      1 - (e.clientY - rect.top) / rect.height * 2
    ), camera);
    let hit = raycaster.intersectObject(model)[0]?.object;
    while (hit && hit.parent !== model) hit = hit.parent;
    onPick(hit && hit.name !== 'table' ? hit.name : null);
  });
  canvas.addEventListener('keydown', e => {
    const moves = {
      ArrowLeft: () => controls.rotateLeft(.12), ArrowRight: () => controls.rotateLeft(-.12),
      ArrowUp: () => controls.rotateUp(.12), ArrowDown: () => controls.rotateUp(-.12),
      '+': () => controls.dollyIn(.9), '-': () => controls.dollyOut(.9)
    };
    if (!Object.hasOwn(moves, e.key)) return;
    e.preventDefault();
    controls.autoRotate = false;
    view = null;
    onMove();
    moves[e.key]();
  });

  // Fit the real mesh, not a fixed-radius sphere. The wide office desk
  // and narrow pedestal tables need very different camera distances.
  function setView(mode) {
    view = mode;
    if (!layout || !view) return;
    const {camera: cam, table} = layout;
    const top = mode === 'top';
    const desk = layout.scene_id === 'real_image_4';
    camera.fov = mode === 'photo' ? cam.fov_y_deg : 27;
    const target = controls.target;
    if (mode === 'photo') {
      camera.position.set(cam.eye[0], cam.eye[2], -cam.eye[1]);
      target.set(cam.target[0], cam.target[2], -cam.target[1]);
      if (camera.aspect < cam.width / cam.height) {
        camera.position.sub(target).multiplyScalar(cam.width / cam.height / camera.aspect).add(target);
      }
    } else {
      const direction = top ? new T.Vector3(0, 1, .0001) :
        new T.Vector3(desk ? -.56 : .54, desk ? .69 : .97, 1);
      direction.normalize();
      target.set(0, top ? 0 : -.22, 0);
      camera.position.copy(target).add(direction);
      camera.lookAt(target);
      camera.updateMatrixWorld();
      const right = new T.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new T.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      const f = Math.tan(camera.fov * Math.PI / 360);
      // Find the four limiting planes in camera space, then center between them.
      let l = -Infinity, r = -Infinity, b = -Infinity, t = -Infinity;
      const p = new T.Vector3();
      model.traverse(node => {
        if (!node.isMesh) return;
        const pos = node.geometry.attributes.position;
        for (let i = 0; i < pos.count; i += 3) {
          p.fromBufferAttribute(pos, i).applyMatrix4(node.matrixWorld).sub(target);
          const depth = p.dot(direction);
          const x = p.dot(right) / (camera.aspect * f);
          const y = p.dot(up) / f;
          l = Math.max(l, depth - x);
          r = Math.max(r, depth + x);
          b = Math.max(b, depth - y);
          t = Math.max(t, depth + y);
        }
      });
      const distance = Math.max((l + r) / 2, (t + b) / 2);
      target.addScaledVector(up, (t - b) * f / 2);
      target.addScaledVector(right, (r - l) * f * camera.aspect / 2);
      camera.position.copy(target).addScaledVector(direction, distance * (desk ? 1.10 : 1.16));
      controls.maxDistance = Math.max(distance * 2, table.width_m * 5);
    }
    camera.updateProjectionMatrix();
    controls.update();
    invalidate();
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2, Math.sqrt(3400000 / (w*h))));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    setView(view);
    invalidate();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  function highlight(id) {
    selected = id;
    dispose(boxes);
    if (!model) return;
    for (const node of model.children) {
      if (node.name !== 'table' && (bounds || selected === node.name)) {
        const box = new T.Box3().setFromObject(node).expandByScalar(.002);
        boxes.add(new T.Box3Helper(box, selected === node.name ? 0xff5200 : 0x2283fa));
      }
    }
    invalidate();
  }
  function setWire(enabled) {
    wire = enabled;
    if (!model) return;
    model.traverse(node => {
      if (node.isMesh) node.material = enabled ? lines : surfaces.get(node);
    });
    shadow.visible = !wire;
    invalidate();
  }
  function light(mode) {
    const [color, strength, ambient, exposure] = presets[mode];
    lines.color.setHex(mode === 'dark' ? 0x91c6ef : 0x315a78);
    key.color.setHex(color);
    key.intensity = strength;
    scene.environmentIntensity = ambient;
    renderer.toneMappingExposure = exposure;
    invalidate();
  }
  light('bright');

  async function load(data, buffer, signal) {
    const gltf = await loader.parseAsync(buffer, '');
    if (signal.aborted) return dispose(gltf.scene);
    if (model) {
      model.traverse(node => { if (node.isMesh) node.material = surfaces.get(node); });
      scene.remove(model, shadow);
      dispose(model);
      dispose(shadow);
    }
    model = gltf.scene;
    layout = data;
    model.traverse(node => {
      if (!node.isMesh) return;
      surfaces.set(node, node.material);
      node.castShadow = !node.material.transmission;
      node.receiveShadow = true;
    });
    model.updateMatrixWorld();
    points = new Map(model.children.map(node => [
      node.name, new T.Box3().setFromObject(node).getCenter(new T.Vector3())
    ]));
    shadow = footprints(model, layout.table);
    scene.add(model, shadow);
    grid.position.y = -layout.table.height_m;
    renderer.shadowMap.needsUpdate = true;
    setWire(wire);
    highlight(null);
    resize();
    setView('hero');
    await new Promise(requestAnimationFrame);
  }
  return {
    load, highlight, light, setView, setWire, resize,
    spin(value) { controls.autoRotate = value; invalidate(); },
    grid(value) { grid.visible = value; invalidate(); },
    bounds(value) { bounds = value; highlight(selected); },
    interactive(enabled) {
      controls.enablePan = enabled;
      controls.enableZoom = enabled;
      canvas.style.touchAction = enabled ? 'none' : 'pan-y';
    }
  };
}
