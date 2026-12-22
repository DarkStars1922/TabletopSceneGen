import * as T from './three.min.js';

const presets = {
  bright: [0xfff3da, 2.35, .53, .91],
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
  gradient.addColorStop(0.45, '#0009');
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
    new T.ShadowMaterial({opacity: .13, depthWrite: false}));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -h;
  floor.receiveShadow = true;
  group.add(floor);
  add(.04, -h, .01, w * 1.82, d * 2.12, .29);
  if (table.pedestal_style === 'single_post') {
    add(0, -h, 0, .65, .65, .47);
  } else {
    for (const x of [-1, 1]) for (const z of [-1, 1]) {
      const oval = table.shape === 'oval';
      const dx = x * (oval ? .31 : .537);
      const dz = z * (oval ? .165 : .25);
      add(dx, -h, dz, .23, .18, .33);
      add(dx, -h, dz, .12, .09, .60);
    }
  }
  for (const node of model.children) {
    if (node.name === 'table') continue;
    const box = new T.Box3().setFromObject(node);
    const center = box.getCenter(new T.Vector3());
    const size = box.getSize(new T.Vector3());
    const width = Math.min(w - 2 * Math.abs(center.x), size.x * 1.45);
    const depth = Math.min(d - 2 * Math.abs(center.z), size.z * 1.45);
    add(center.x, .001, center.z, width, depth, .47);
  }
  return group;
}

// Sample the actual triangle surfaces, including broad faces with only four
// vertices. This is a visualization of the GLB, not a depth-sensor capture.
function sampleSurface(model) {
  const position = [];
  const v = new T.Vector3();
  model.traverse(node => {
    if (!node.isMesh) return;
    const sampler = new T.MeshSurfaceSampler(node).build();
    const area = sampler.distribution.at(-1);
    if (!(area > 0)) return;
    const count = Math.min(42000, Math.ceil(area * 27500 + 240));
    for (let i = 0; i < count; i++) {
      sampler.sample(v);
      v.applyMatrix4(node.matrixWorld);
      position.push(v.x, v.y, v.z);
    }
  });
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(position, 3));
  const material = new T.ShaderMaterial({
    uniforms: {clock: {value: 0}, resolution: {value: 1}},
    transparent: true,
    vertexShader: `
      uniform float clock, resolution;
      varying vec3 shade;
      void main() {
        vec4 eye = modelViewMatrix * vec4(position, 1.);
        float wave = fract(clock * .22 + .45) * 1.9 - 1.;
        float scan = 1. - smoothstep(0., .085, abs(wave - position.y));
        float hue = smoothstep(-.7, .7, position.x + position.y * .5);
        shade = mix(vec3(.23,.54,1.), vec3(.14,1.,.72), hue);
        shade += .13 * sin(position.y * 160.) + scan * .7;
        gl_Position = projectionMatrix * eye;
        gl_PointSize = clamp((1. + scan) * resolution * .011 / -eye.z, 1., 10.);
      }`,
    fragmentShader: `
      varying vec3 shade;
      void main() {
        float radius = length(gl_PointCoord - vec2(.5));
        if (radius > .5) discard;
        gl_FragColor = vec4(shade, .96 - radius);
      }`
  });
  return new T.Points(geometry, material);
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
  key.position.set(-1.6, 3.6, .8);
  key.castShadow = true;
  key.shadow.mapSize.set(1536, 1536);
  Object.assign(key.shadow.camera, {left: -.83, right: .83, top: .83, bottom: -.83, near: .5, far: 6});
  key.shadow.camera.updateProjectionMatrix();
  Object.assign(key.shadow, {bias: -.00022, normalBias: .002, radius: 11});
  const rim = new T.DirectionalLight(0xd5fcff, 1.24);
  rim.position.set(1.6, .35, -2);
  const grid = new T.GridHelper(5, 50, 0x5fffd4, 0x99b4ae);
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
  controls.zoomToCursor = true;
  const raycaster = new T.Raycaster();
  const loader = new T.GLTFLoader();
  const surfaces = new WeakMap();
  // Dense neural meshes can look solid in uniform wireframe. Modulate the
  // lines with the view-space normals to retain surface relief at small sizes.
  const lines = new T.ShaderMaterial({
    wireframe: true,
    uniforms: {tint: {value: new T.Color()}, gain: {value: 1}},
    vertexShader: `
      varying vec3 direction;
      void main() {
        direction = normalMatrix * normal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec3 direction;
      uniform vec3 tint;
      uniform float gain;
      void main() {
        vec3 n = normalize(direction);
        float diffuse = .5 + .5 * dot(n, vec3(-.46,.82,.34));
        float edge = pow(1. - abs(n.z), 2.);
        gl_FragColor = vec4(gain * (tint * (.18 + diffuse * .78) + edge * vec3(.24,.15,.28)), 1.);
        #include <colorspace_fragment>
      }`
  });
  // In close-up, seeing both sides of the mesh at once obscures the topology.
  // Fill each visible triangle, then trace its edges in screen pixels.
  const detailLines = new T.ShaderMaterial({
    side: T.DoubleSide,
    uniforms: {pixelRatio: {value: 1}},
    vertexShader: `
      varying vec3 bary, direction;
      void main() {
        bary = vec3(0.);
        bary[gl_VertexID % 3] = 1.;
        direction = normalMatrix * normal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec3 bary, direction;
      uniform float pixelRatio;
      void main() {
        vec3 dx = dFdx(bary), dy = dFdy(bary);
        vec3 rate = max(vec3(.00001), sqrt(dx * dx + dy * dy)) * pixelRatio;
        vec3 d = bary / rate;
        float edge = 1. - smoothstep(.02, 1.02, min(d.x, min(d.y, d.z)));
        float dense = clamp(max(rate.x, max(rate.y, rate.z)), 0., 1.);
        vec3 n = normalize(direction);
        float key = .5 + .5 * dot(n, vec3(-.46,.82,.34));
        vec3 fill = mix(vec3(.10,.075,.06), vec3(.43,.16,.085), key * key);
        vec3 ink = mix(vec3(.94,.33,.13), vec3(1.,.87,.59), key);
        gl_FragColor = vec4(mix(fill, ink, edge * (1. - .61 * dense)), 1.);
      }`
  });
  const indexed = new Map();
  let model, shadow, layout, selected, points, down;
  let frame = 0, visible = true, lastTime = 0, view = 'hero';
  let mode = 'surface', bounds = false, cloud;
  let motion = false, expanded = false, phase = 0, elapsed = 0;
  let fitDistance, tabletopOffset;

  const floorPoint = new T.Vector3();
  function projectFloor(x, z) {
    floorPoint.set(x, -layout.table.height_m, z).project(camera);
    return [(1 + floorPoint.x) / 2, (1 - floorPoint.y) / 2];
  }
  function draw(time) {
    frame = 0;
    if (!model || !visible) return;
    // Small oscillation preserves the composition and the annotation layout.
    // Stop on input; never take the camera back while someone is inspecting it.
    const drift = motion && !expanded && view === 'hero' && !interacting && !controls.autoRotate;
    const animate = drift || controls.autoRotate || (motion && cloud?.visible);
    const dt = Math.min((time - lastTime) / 1000, .1);
    if (animate && dt < .03) return invalidate();
    lastTime = time;
    if (drift) {
      const next = phase + dt * .37;
      controls.rotateLeft(.155 * (Math.sin(next) - Math.sin(phase)));
      phase = next;
    } else if (controls.autoRotate) controls.update(dt);
    if (cloud?.visible) {
      if (motion) elapsed += dt;
      cloud.material.uniforms.clock.value = elapsed;
      cloud.material.uniforms.resolution.value = canvas.height;
    }
    renderer.render(scene, camera);
    onDraw(name => {
      const point = points.get(name)?.clone().project(camera);
      if (point) return [(1 + point.x) * 50, (1 - point.y) * 50];
    }, projectFloor, Math.round(100 * fitDistance / controls.getDistance()));
    if (animate) invalidate();
  }
  function invalidate() {
    if (visible && !frame) frame = requestAnimationFrame(draw);
  }
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    invalidate();
  }).observe(canvas);
  let interacting = false;
  function takeControl() {
    controls.autoRotate = false;
    view = null;
    onMove();
  }
  function zoom(factor) {
    takeControl();
    const before = controls.getDistance();
    controls.dollyIn(1 / factor);
    // Unlike the wheel, buttons have no cursor position. Keep the desk
    // surface in frame rather than dollying towards the middle of the legs.
    if (!expanded) controls.pan(0, tabletopOffset * canvas.clientHeight * (before / controls.getDistance() - 1));
  }
  controls.addEventListener('start', () => { interacting = true; });
  controls.addEventListener('end', () => { interacting = false; invalidate(); });
  controls.addEventListener('change', () => {
    if (interacting) takeControl();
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
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (['+', '=', '-'].includes(e.key)) {
      e.preventDefault();
      return zoom(e.key === '-' ? .9 : 1 / .9);
    }
    const moves = {
      ArrowLeft: () => controls.rotateLeft(.12), ArrowRight: () => controls.rotateLeft(-.12),
      ArrowUp: () => controls.rotateUp(.12), ArrowDown: () => controls.rotateUp(-.12)
    };
    if (!Object.hasOwn(moves, e.key)) return;
    e.preventDefault();
    takeControl();
    moves[e.key]();
  });

  // Fit the real mesh, not a fixed-radius sphere. The wide office desk
  // and narrow pedestal tables need very different camera distances.
  function setView(mode) {
    view = mode;
    phase = 0;
    if (!layout || !view) return;
    const {camera: cam, table} = layout;
    const top = mode === 'top';
    const desk = layout.scene_id === 'real_image_4';
    const detail = mode === 'detail' && model.getObjectByName(selected);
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
        new T.Vector3(desk ? -.60 : .54, desk ? .64 : .89, 1);
      if (detail) {
        // Look inward from the near edge of the tabletop. On a phone a
        // whole-scene view reduces the apple from the film to a few pixels.
        target.copy(points.get(selected));
        if (Math.hypot(target.x, target.z) > .01) {
          direction.set(target.x, 0, target.z).normalize();
          direction.y = .56;
        }
      } else target.set(0, top ? 0 : -.22, 0);
      direction.normalize();
      camera.position.copy(target).add(direction);
      camera.lookAt(target);
      camera.updateMatrixWorld();
      const right = new T.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new T.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      const f = Math.tan(camera.fov * Math.PI / 360);
      // Find the four limiting planes in camera space, then center between them.
      let l = -Infinity, r = -Infinity, b = -Infinity, t = -Infinity;
      const p = new T.Vector3();
      (detail || model).traverse(node => {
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
      // Keep the floor dimension lines inside the frame even when the
      // tabletop overhangs a narrow pedestal. Inspection fills the frame.
      if (!expanded && mode === 'hero') {
        for (const sign of [-1, 1]) {
          p.set(sign * table.width_m / 2, -table.height_m, table.depth_m / 2).sub(target);
          b = Math.max(b, p.dot(direction) - p.dot(up) / f);
        }
      }
      const distance = Math.max((l + r) / 2, (t + b) / 2);
      target.addScaledVector(up, (t - b) * f / 2);
      target.addScaledVector(right, (r - l) * f * camera.aspect / 2);
      camera.position.copy(target).addScaledVector(direction, Math.max(.15, distance * (detail ? 1.93 : desk ? 1.14 : 1.18)));
      controls.maxDistance = Math.max(distance * 2, table.width_m * 5);
    }
    // Zoom is relative to the fitted preset for this scene and viewport.
    fitDistance = controls.getDistance();
    controls.minDistance = expanded ? .15 : fitDistance / 4;
    camera.updateProjectionMatrix();
    controls.update();
    camera.updateMatrixWorld();
    tabletopOffset = new T.Vector3().project(camera).y / 2;
    invalidate();
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2, Math.sqrt(3400000 / (w*h))));
    detailLines.uniforms.pixelRatio.value = renderer.getPixelRatio();
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    setView(view);
    invalidate();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  function paintMeshes(wire) {
    lines.uniforms.gain.value = wire && selected ? .065 : 1;
    for (const object of model.children) {
      const focused = wire && object.name === selected;
      object.traverse(node => {
        if (!node.isMesh) return;
        // gl_VertexID labels triangle corners only on a non-indexed draw.
        // Keep a temporary copy for the selected object, not the whole desk.
        if (focused && node.geometry.index) {
          indexed.set(node, node.geometry);
          node.geometry = node.geometry.toNonIndexed();
        } else if (!focused && indexed.has(node)) {
          node.geometry.dispose();
          node.geometry = indexed.get(node);
          indexed.delete(node);
        }
        node.material = focused ? detailLines : wire ? lines : surfaces.get(node);
      });
    }
  }
  function highlight(id) {
    selected = id;
    dispose(boxes);
    if (!model) return;
    if (mode === 'wire') paintMeshes(true);
    for (const node of model.children) {
      if (node.name !== 'table' && (bounds || selected === node.name)) {
        const box = new T.Box3().setFromObject(node).expandByScalar(.002);
        boxes.add(new T.Box3Helper(box, selected === node.name ? 0xffa542 : 0x59f7c5));
      }
    }
    invalidate();
  }
  function setMode(next) {
    if (next === 'surface' && mode !== next) renderer.shadowMap.needsUpdate = true;
    mode = next;
    if (!model) return;
    if (mode === 'points' && !cloud) {
      cloud = sampleSurface(model);
      scene.add(cloud);
    }
    if (cloud) cloud.visible = mode === 'points';
    model.visible = mode !== 'points';
    paintMeshes(mode === 'wire');
    shadow.visible = mode === 'surface';
    invalidate();
  }
  function light(mode) {
    const [color, strength, ambient, exposure] = presets[mode];
    lines.uniforms.tint.value.setHex(mode === 'warm' ? 0xffbc86 : 0x74f4da);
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
      paintMeshes(false);
      if (cloud) {
        scene.remove(cloud);
        dispose(cloud);
        cloud = null;
      }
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
    setMode(mode);
    highlight(null);
    resize();
    setView('hero');
    await new Promise(requestAnimationFrame);
  }
  return {
    load, highlight, light, setView, setMode, resize, zoom,
    motion(value) { motion = value; invalidate(); },
    spin(value) { if (value) view = null; controls.autoRotate = value; invalidate(); },
    grid(value) { grid.visible = value; invalidate(); },
    bounds(value) { bounds = value; highlight(selected); },
    interactive(enabled) {
      expanded = enabled;
      controls.zoomToCursor = !expanded;
      controls.minDistance = expanded || !fitDistance ? .15 : fitDistance / 4;
    }
  };
}
