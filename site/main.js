import { createArchitecture } from './architecture.js?v=2';
import { createSlideshow } from './slideshow.js';

const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const lab = $('#lab');
const film = $('#film');
const stage = $('#stage');
const photo = id => 'data/raw_images/real_world/real_image_' + id + '.png';
const base = id => 'outputs/colab_vlm_refined/real_image_' + id + '/';
const entries = {
  1: {
    name: '几何方桌', pins: [3, 0],
    labels: ['蓝色杯子', '黑色包装盒', '粉色浅盘', '绿色方块', '橙色立方体'],
    note: '五件物体都直接放在桌上。根据立方体可见面的比例，缩短了橙色方块被高估的纵深。'
  },
  2: {
    name: '水果圆桌', pins: [4, 2],
    labels: ['红葡萄', '青苹果', '纸巾盒', '红苹果', '柿子', '粉色浅盘'],
    note: '校正粉色浅盘的厚度后，两颗苹果和柿子由盘子支撑，葡萄和纸巾盒直接放在桌上。'
  },
  3: {
    name: '木质茶几', pins: [3, 0],
    labels: ['绿色纸巾盒', '陶瓷杯', '剪刀', '木质折扇', '遥控器', '筋膜枪', '粘毛滚筒'],
    note: '剔除重复的滚筒头检测，将木棍识别为合拢的折扇。剪刀的建议长度为 22 cm，精修模型长 21.7 cm。'
  },
  4: {
    name: '办公桌面', pins: [6, 3],
    labels: ['鼠标', '键盘', '深色水壶', '显示器', '纸巾盒', '三层收纳柜', '阔叶盆栽', '香蕉', '小盆栽'],
    note: '半透明水壶的估计尺寸过大。校正整体尺度后，将两根香蕉作为一组，剔除两个重复检测框。'
  }
};

let current, layout, studio, controller, selection;
let preview, previewLayout;
let packing = false;
const params = new URLSearchParams(location.search);
const files = new Map();
// Four small, immutable sets of scene records back both the stills and the
// inspector. A failed fetch is retryable; switching slides never fetches a GLB.
function json(path) {
  if (!files.has(path)) {
    files.set(path, request(path).then(r => r.json()).catch(error => {
      files.delete(path);
      throw error;
    }));
  }
  return files.get(path);
}
const sceneData = id => Promise.all([json(base(id) + 'scene_layout.json'), json(base(id) + 'physics_report.json')]);
// The comparison, real intermediate frames and diagram always show one example.
for (const group of all('#method .photo-tabs, #architecture-view .photo-tabs')) {
  group.replaceChildren(...all('#showcase .photo-tabs button').map(button => button.cloneNode(true)));
}
const architecture = createArchitecture({entries, photo, base, json, sceneData,
  explore: inspectPreview, onSelect: () => slideshow.pause(), choose: chooseScene});
const slideshow = createSlideshow({
  pinned: ['scene','object','explore','step','part'].some(key => params.has(key)),
  next: () => preview % Object.keys(entries).length + 1,
  prepare: preparePreview, show: showPreview, onHold: () => pinPreview(preview),
  onPlay: () => showSketch(false)
});
let initialObject = params.get('object');
const action = name => $('[data-action="' + name + '"]');
const pressed = el => el.getAttribute('aria-pressed') === 'true';
const press = (el, value) => el.setAttribute('aria-pressed', value);
function syncButtons(key, id) {
  for (const btn of all('[data-' + key + ']')) press(btn, btn.dataset[key] === String(id));
}

// The photo card cycles through the same instances as the inspector. Hold
// the current box while the user is reading, hovering a pin or tabbing.
const source = $('#source-photo');
const focus = $('#focus-object');
const motionButtons = [$('#motion'), $('#lab-motion')];
const preference = matchMedia('(prefers-reduced-motion: reduce)');
const stepButtons = all('.step-object');
const hero = $('.hero');
let moving, inView = true, timer, tracked = 0;

function showTarget(index) {
  if (!layout) return;
  tracked = index;
  const obj = layout.objects[index];
  const [x, y, r, b] = obj.bbox_2d_norm;
  const box = $('#target-box');
  box.style.inset = [y, 1-r, 1-b, x].map(v => v * 100 + '%').join(' ');
  box.hidden = false;
  focus.disabled = false;
  stepButtons.forEach(btn => btn.disabled = false);
  $('#focus-object span').textContent = entries[current].labels[index];
  $('#progress').textContent = (index + 1) + ' / ' + layout.objects.length;
}
function fitPhoto() {
  const img = source.querySelector('img');
  if (!img.naturalWidth || !source.clientWidth || !source.clientHeight) return;
  const ratio = img.naturalWidth / img.naturalHeight;
  // Crop the outer margins only. Keep the detection overlay on the same
  // scaled and centred rectangle as the image, including on small screens.
  const w = Math.min(Math.max(source.clientWidth, source.clientHeight * ratio),
    source.clientWidth * 1.36, source.clientHeight * ratio * 1.12);
  const h = w / ratio;
  $('.capture').style.inset = (source.clientHeight - h) / 2 + 'px ' + (source.clientWidth - w) / 2 + 'px';
}
source.querySelector('img').onload = fitPhoto;
new ResizeObserver(fitPhoto).observe(source);
focus.onclick = () => explore(layout.objects[tracked].instance_id);
for (const btn of stepButtons) {
  btn.onclick = () => showTarget((tracked + Number(btn.dataset.delta) + layout.objects.length) % layout.objects.length);
}

function updateMotion() {
  clearInterval(timer);
  const covered = document.hidden || film.open || $('#lightbox').open;
  const blocked = covered || lab.open;
  slideshow.block(blocked);
  const active = inView && !blocked;
  hero.classList.toggle('sleeping', !active);
  if (pressed(action('spin'))) studio?.spin(!covered);
  studio?.motion(moving && (active || lab.open) && !covered && stage.dataset.state === 'ready');
  if (!moving || !active) return;
  timer = setInterval(() => {
    if (!layout || $('.source').matches(':hover, :focus-within') || $('#pins').matches(':hover, :focus-within')) return;
    showTarget((tracked + 1) % layout.objects.length);
  }, 3200);
}
function setMotion(enabled) {
  moving = enabled;
  slideshow.setMotion(enabled);
  document.documentElement.classList.toggle('paused', !enabled);
  for (const button of motionButtons) {
    button.title = enabled ? '暂停页面动效' : '播放页面动效';
    button.setAttribute('aria-label', button.title);
  }
  if (!enabled && pressed(action('spin'))) setSpin(false);
  updateMotion();
}
for (const button of motionButtons) button.onclick = () => setMotion(!moving);
preference.onchange = e => setMotion(!e.matches);
setMotion(!preference.matches);
document.addEventListener('visibilitychange', updateMotion);
new IntersectionObserver(([entry]) => {
  inView = entry.isIntersecting;
  updateMotion();
}).observe(hero);

function displayCm(value) {
  return Number((value * 100).toFixed(1));
}

function showAudit(physics) {
  const {width_m, depth_m, shape} = layout.table;
  $('#desk-size').textContent = (shape === 'round' ? 'Ø ' + displayCm(width_m) :
    displayCm(width_m) + ' × ' + displayCm(depth_m)) + ' cm';
  $('#stable').textContent = (100 * physics.stability_rate).toFixed(1) + '%';
  $('#depth').textContent = physics.max_penetration_mm.toFixed(2) + ' mm';
  $('#stability').replaceChildren(...physics.per_object.map((obj, index) => {
    const segment = document.createElement('i');
    segment.classList.toggle('unstable', !obj.stable);
    segment.style.animationDelay = index * 65 + 'ms';
    return segment;
  }));
  showTarget(entries[current].pins[1]);
  $('#lab-stable').textContent = $('#stable').textContent;
  $('#lab-depth').textContent = $('#depth').textContent;
}

const galleryPhotos = id => [photo(id), base(id) + 'render_perspective.png', base(id) + 'render_top_view.png'];
async function preparePreview(id) {
  const images = [...galleryPhotos(id), 'site/preview/scene-' + id + '.webp',
    'site/preview/mesh-' + id + '.webp', 'site/preview/finish-' + id + '.webp', ...architecture.extraImages(id)];
  await Promise.all([architecture.prepare(id), ...images.map(src => {
    const image = new Image();
    image.src = src;
    return image.decode();
  })]);
  return true;
}
function showPreview(id) {
  const entry = entries[id];
  preview = id;
  all('.photo-tabs [data-scene]').forEach(btn => press(btn, Number(btn.dataset.scene) === id));
  $('#case-title').textContent = entry.name + ' · ' + entry.labels.length + ' 个实例';
  $('#case-note').textContent = entry.note;
  const images = galleryPhotos(id);
  all('.gallery .zoom').forEach((link, index) => {
    const img = link.querySelector('img');
    img.alt = entry.name + ' · ' + link.nextElementSibling.firstChild.textContent;
    link.href = img.src = images[index];
  });
  $('#glb').href = base(id) + 'scene_assembled.glb';
  $('#glb').download = 'real_image_' + id + '.glb';
  if (!packing) $('#pack-status').textContent = '';
  previewLayout = null;
  $('#pack').disabled = true;
  json(base(id) + 'scene_layout.json').then(data => {
    if (preview !== id) return;
    previewLayout = data;
    $('#pack').disabled = packing;
  }).catch(() => {
    if (preview === id) $('#pack-status').textContent = '无法读取布局，请重新选择场景。';
  });
  architecture.show(id);
}
function goToScene(id) {
  const entry = entries[id];
  current = id;
  $('#scene-index').textContent = '0' + id + ' / 04';
  $('#choose').value = id;
  all('.switcher [data-scene]').forEach(btn => press(btn, Number(btn.dataset.scene) === id));
  $('#poster').src = 'site/preview/scene-' + id + '.webp';
  $('#poster').alt = entry.name + '三维重建预览';
  $('#audit').textContent = entry.note;
  source.href = $('#source-photo img').src = photo(id);
  source.style.setProperty('--photo', 'url("' + source.href + '")');
  $('#source-photo img').alt = entry.name + ' · 输入照片';
  $('#input').href = $('#input img').src = photo(id);
  $('#input img').alt = entry.name + ' · 输入照片';
  $('#compare').href = base(id) + 'comparison_panel.png';
  $('#layout').href = base(id) + 'scene_layout.json';
  $('#layout').download = 'real_image_' + id + '_layout.json';
  if (preview !== id) showPreview(id);
  loadScene(id);
}
async function request(path, signal) {
  const response = await fetch(path, {signal});
  if (!response.ok) throw Error('HTTP ' + response.status + ': ' + path);
  return response;
}
function fallback() {
  stage.dataset.state = 'error';
  $('.stage-status').textContent = '3D 暂不可用 · 当前为静态预览';
  const retry = document.createElement('button');
  retry.textContent = '重试';
  retry.className = 'text-link';
  retry.onclick = () => {
    if (current === preview) showPreview(current);
    loadScene(current);
  };
  $('.stage-status').append(retry);
  all('[data-action], [data-mode], .lab-tools select').forEach(b => b.disabled = true);
}

// Project the grid and the nominal table dimensions through the same camera
// as the GLB. Both axes are measured in metres on the floor plane.
const gridPath = $('.floor-grid');
const dimensions = all('.dimension');
const orbit = $('#orbit');
const graduations = $('#graduations');
function drawFloor(project, width, height) {
  const {width_m: w, depth_m: d, shape} = layout.table;
  function at(x, z) {
    const [u, v] = project(x, z);
    return [u * width, v * height];
  }
  const pt = ([x, y]) => x.toFixed(1) + ' ' + y.toFixed(1);
  let grid = '';
  // A circular grid has no near corner crossing behind the camera on a turn.
  for (let i = -21; i <= 21; i++) {
    const step = i / 10;
    const limit = Math.sqrt(2.2 ** 2 - step ** 2);
    grid += 'M' + pt(at(-limit, step)) + 'L' + pt(at(limit, step));
    grid += 'M' + pt(at(step, -limit)) + 'L' + pt(at(step, limit));
  }
  gridPath.setAttribute('d', grid);
  // Keep the dial just outside the support area. Like the 10 cm grid,
  // its pitch and perspective follow the actual orbit, not a fixed ellipse.
  const radius = Math.max(.53, Math.hypot(w, d) * .56);
  let arc = '', ticks = '';
  for (let i = 0; i < 120; i++) {
    const a = i * Math.PI / 60, x = Math.cos(a), z = Math.sin(a);
    const polar = r => pt(at(x * r, z * r));
    arc += (i ? 'L' : 'M') + polar(radius);
    ticks += 'M' + polar(radius + .016) + 'L' + polar(radius + (i % 5 ? .025 : .044));
  }
  orbit.setAttribute('d', arc + 'Z');
  graduations.setAttribute('d', ticks);

  if (lab.open || $('#pins').hidden) return;
  const front = d / 2, side = w / 2;
  // The camera can see the left or right end. Use the closer one.
  const end = at(side, front)[1] > at(-side, front)[1] ? side : -side;
  ruler(dimensions[0], at(-side, front), at(side, front), w, shape === 'round', width);
  dimensions[1].style.display = shape === 'round' ? 'none' : '';
  if (shape !== 'round') {
    ruler(dimensions[1], at(end, -front), at(end, front), d, false, width);
  }
}
function ruler(group, [x, y], [u, v], metres, diameter, width) {
  // Keep type upright as the camera moves, with a gap in the hairline.
  if (x > u) { [x, u] = [u, x]; [y, v] = [v, y]; }
  const length = Math.hypot(u - x, v - y);
  const angle = Math.atan2(v - y, u - x) * 180 / Math.PI;
  const gap = width < 520 ? 25 : 32;
  const mid = length / 2;
  const offset = width < 520 ? 6 : 10;
  const [line, text] = group.children;
  group.setAttribute('transform', `translate(${x} ${y}) rotate(${angle}) translate(0 ${offset})`);
  line.setAttribute('d', `M0 -4V4M0 0H${mid-gap}M${mid+gap} 0H${length}M${length} -4V4`);
  text.setAttribute('x', mid);
  const value = (diameter ? 'Ø ' : '') + displayCm(metres) + ' cm';
  if (text.textContent !== value) text.textContent = value;
}

const zoomLevel = $('#zoom-level');
function placePins(project, projectFloor, zoom) {
  if (zoomLevel.textContent !== zoom + '%') zoomLevel.textContent = zoom + '%';
  if (!layout || ($('#pins').hidden && !stage.classList.contains('turntable'))) return;
  const canvas = $('canvas');
  const {offsetTop, clientWidth, clientHeight} = canvas;
  drawFloor(projectFloor, clientWidth, clientHeight);
  if (lab.open || $('#pins').hidden) return;
  const wide = window.innerWidth > 760;
  for (const pin of $('#pins').children) {
    const position = project(pin.dataset.id);
    if (!position) continue;
    const x = position[0] * clientWidth / 100;
    pin.style.left = x + 'px';
    if (wide) {
      const room = pin.classList.contains('left') ? x : clientWidth - x;
      pin.style.setProperty('--lead', Math.min(158, Math.max(30, room - 122)) + 'px');
    } else {
      pin.style.removeProperty('--lead');
      pin.style.setProperty('--room', Math.floor(clientWidth - x - 7) + 'px');
    }
    pin.style.top = offsetTop + position[1] * clientHeight / 100 + 'px';
  }
}
function setSpin(value) {
  studio?.spin(value);
  press(action('spin'), value);
  if (value) {
    stage.classList.toggle('turntable', !lab.open && !$('#pins').hidden);
    manualView();
  } else stage.classList.remove('turntable');
}
function showPins(home) {
  $('#pins').hidden = !home;
  press(action('annotations'), home && !stage.classList.contains('clean'));
}
function manualView() {
  showPins(false);
  $('#view').value = 'free';
}
function resetView(view = 'hero') {
  setSpin(false);
  $('#view').value = view;
  showPins(view === 'hero');
  studio?.setView(view);
}
function buildInspector() {
  const {pins, labels} = entries[current];
  $('#pins').replaceChildren();
  $('#objects').replaceChildren();
  $('#object-count').textContent = '/ ' + layout.objects.length;
  layout.objects.forEach((obj, index) => {
    const button = document.createElement('button');
    button.textContent = labels[index];
    button.title = obj.name;
    button.dataset.id = obj.instance_id;
    button.style.setProperty('--swatch', 'rgb(' + obj.color_rgb.map(c => c * 255).join(',') + ')');
    button.onclick = () => selectObject(selection === obj.instance_id ? null : obj.instance_id);
    $('#objects').append(button);
    if (!pins.includes(index)) return;
    const pin = document.createElement('button');
    pin.className = 'pin' + (index === pins[0] ? ' left' : [1,4].includes(current) ? ' long' : '');
    pin.dataset.id = obj.instance_id;
    const label = document.createElement('span');
    label.textContent = labels[index];
    pin.append(label);
    pin.onpointerenter = pin.onfocus = () => showTarget(index);
    pin.onclick = () => explore(obj.instance_id);
    $('#pins').append(pin);
  });
  const valid = layout.objects.some(o => o.instance_id === initialObject);
  selectObject(valid ? initialObject : null);
  initialObject = null;
}
function selectObject(id) {
  selection = id;
  // The address bar can be copied to share a scene or a specific instance.
  const url = new URL(location.href);
  if (current !== 4 || lab.open || url.searchParams.has('scene')) url.searchParams.set('scene', current);
  if (lab.open) url.searchParams.set('explore', '1');
  else {
    url.searchParams.delete('explore');
    url.searchParams.delete('wire');
  }
  if (id) url.searchParams.set('object', id);
  else url.searchParams.delete('object');
  if (lab.open && pressed(action('wire'))) url.searchParams.set('wire', '1');
  if (url.href !== location.href) history.replaceState(null, '', url);
  $('#region').hidden = true;
  studio?.highlight(id);
  $('#view option[value=detail]').disabled = !id;
  if ($('#view').value === 'detail' && stage.dataset.state === 'ready') resetView(id ? 'detail' : 'hero');
  all('#objects button').forEach(b => press(b, b.dataset.id === id));
  const info = $('#properties');
  info.replaceChildren();
  const idx = layout?.objects.findIndex(obj => obj.instance_id === id);
  if (!(idx >= 0)) {
    info.textContent = '点选模型或上方物体，查看位姿、尺寸和支撑关系。';
    return;
  }
  const obj = layout.objects[idx];
  if (obj.bbox_2d_norm) {
    const [x, y, right, bottom] = obj.bbox_2d_norm;
    $('#region').style.inset = [y, 1 - right, 1 - bottom, x].map(v => v * 100 + '%').join(' ');
    $('#region').hidden = false;
  }
  const {pose} = obj;
  const label = key => entries[current].labels[layout.objects.findIndex(o => o.instance_id === key)];
  const cm = (v, sep) => v.map(x => (x * 100).toFixed(1)).join(sep) + ' cm';
  const title = document.createElement('b');
  title.textContent = label(id);
  const subtitle = document.createElement('small');
  subtitle.textContent = obj.name;
  const list = document.createElement('dl');
  const properties = {
    '位置 XYZ': cm(pose.position_m, ', '),
    '滚转 / 俯仰 / 偏航': [pose.roll_deg, pose.pitch_deg, pose.yaw_deg].map(v => v.toFixed(1) + '°').join(' / '),
    '尺寸': cm(obj.canonical_extents_m, ' × '),
    '估计质量': Number((obj.mass_kg * 1000).toFixed(1)) + ' g',
    '支撑物': label(obj.support_parent) || '桌面',
    '材质': obj.optimization_stats.material_pbr || 'Multi-Part PBR'
  };
  for (const [key, value] of Object.entries(properties)) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = key;
    dd.textContent = value;
    list.append(dt, dd);
  }
  const download = document.createElement('a');
  download.className = 'text-link';
  download.textContent = '下载单件 GLB ↓';
  download.href = base(current) + obj.mesh_path;
  download.download = obj.instance_id + '.glb';
  info.append(title, subtitle, list, download);
  $('aside').scrollTop = 0;
}

async function loadScene(id) {
  controller?.abort();
  controller = new AbortController();
  const {signal} = controller;
  setSpin(false);
  layout = null;
  selection = null;
  stage.dataset.state = 'loading';
  studio?.motion(false);
  $('#desk-size').textContent = $('#stable').textContent = $('#depth').textContent = '—';
  $('#stability').replaceChildren();
  $('#target-box').hidden = focus.disabled = true;
  stepButtons.forEach(btn => btn.disabled = true);
  $('#progress').textContent = '';
  $('#focus-object span').textContent = '识别物体';
  $('.stage-status').textContent = '正在载入 3D 场景…';
  $('#objects').replaceChildren();
  $('#region').hidden = true;
  $('#properties').textContent = '正在载入物体属性…';
  $('#lab-stable').textContent = $('#lab-depth').textContent = '—';
  $('#object-count').textContent = '';
  all('[data-action], [data-mode], .lab-tools select').forEach(b => b.disabled = true);
  const data = sceneData(id);
  const assets = Promise.all([import('./studio.js?v=2'), request(base(id) + 'scene_assembled.glb', signal).then(r => r.arrayBuffer())]);
  // Keep the audit and downloads usable even when WebGL or the binary fails.
  const inspector = data.then(([json, physics]) => {
    if (signal.aborted) return;
    layout = json;
    showAudit(physics);
    buildInspector();
  }).catch(error => {
    if (!signal.aborted) $('#properties').textContent = '无法载入场景信息，请重试。';
    throw error;
  });
  try {
    const [[{createStudio}, buffer]] = await Promise.all([assets, inspector]);
    if (signal.aborted) return;
    studio ??= createStudio($('canvas'), {
      onDraw: placePins, onLost: fallback,
      onPick: key => {
        if (lab.open) selectObject(key);
        else if (key) explore(key);
      },
      onMove: () => { manualView(); setSpin(false); }
    });
    studio.interactive(lab.open);
    showPins(true);
    $('#view').value = 'hero';
    await studio.load(layout, buffer, signal);
    if (signal.aborted) return;
    if (selection) studio.highlight(selection);
    if (lab.open && new URL(location.href).searchParams.get('wire') === '1') {
      displayMode('wire');
      if (selection) resetView('detail');
    }
    stage.dataset.state = 'ready';
    updateMotion();
    all('[data-action], [data-mode], .lab-tools select').forEach(b => b.disabled = false);
  } catch (error) {
    if (signal.aborted) return;
    console.warn(error);
    fallback();
  }
}

function inspectPreview(id) {
  slideshow.pause();
  if (current !== preview) goToScene(preview);
  if (!layout) initialObject = id;
  explore(id);
}
function explore(id) {
  $('#viewport').append(stage);
  lab.showModal();
  updateMotion();
  studio?.interactive(true);
  studio?.resize();
  selectObject(id);
  $('aside').scrollTop = 0;
}
lab.addEventListener('close', () => {
  initialObject = null;
  $('#stage-home').append(stage);
  studio?.interactive(false);
  selectObject(null);
  for (const name of ['wire', 'points', 'bounds', 'grid']) {
    if (pressed(action(name))) toggleTool(name);
  }
  setLighting('bright');
  resetView();
  updateMotion();
});
function displayMode(mode) {
  syncButtons('mode', mode);
  for (const name of ['wire', 'points']) press(action(name), mode === name);
  studio.setMode(mode);
  if (lab.open) {
    const url = new URL(location.href);
    if (mode === 'wire') url.searchParams.set('wire', '1');
    else url.searchParams.delete('wire');
    if (url.href !== location.href) history.replaceState(null, '', url);
  }
}
function toggleTool(name) {
  const enabled = !pressed(action(name));
  if (name === 'wire' || name === 'points') return displayMode(enabled ? name : 'surface');
  press(action(name), enabled);
  studio[name](enabled);
}
function setLighting(mode) {
  $('#lighting').value = mode;
  $('#viewport').classList.toggle('dark', mode === 'dark');
  studio?.light(mode);
}
all('[data-close]').forEach(btn => btn.onclick = () => btn.closest('dialog').close());
all('[data-explore]').forEach(btn => btn.onclick = () => btn.closest('#showcase') ? inspectPreview(null) : explore(null));
function showSketch(enabled) {
  $('.steps').classList.toggle('sketch', enabled);
  press($('#sketch'), enabled);
  $('#sketch span').textContent = enabled ? '切换实拍过程' : '切换原理图';
}
$('#sketch').onclick = () => {
  slideshow.pause();
  showSketch(!pressed($('#sketch')));
};
function pinPreview(id) {
  const url = new URL(location.href);
  url.searchParams.set('scene', id);
  if (url.href !== location.href) history.replaceState(null, '', url);
}
function chooseScene(id) {
  slideshow.pause();
  showSketch(false);
  pinPreview(id);
  if (current !== id) goToScene(id);
  else if (preview !== id || !previewLayout) showPreview(id);
}
all('[data-scene]').forEach(btn => btn.onclick = () => {
  chooseScene(Number(btn.dataset.scene));
  if (btn.closest('.switcher') && stage.getBoundingClientRect().top < 50) {
    stage.scrollIntoView({block:'start'});
  }
});
$('#choose').onchange = e => {
  slideshow.pause();
  goToScene(Number(e.target.value));
};
$('#view').onchange = e => resetView(e.target.value);
$('#lighting').onchange = e => setLighting(e.target.value);
action('spin').onclick = e => setSpin(!pressed(e.currentTarget));
action('zoom-in').onclick = () => studio.zoom(1.2);
action('zoom-out').onclick = () => studio.zoom(1 / 1.2);
action('reset').onclick = () => resetView();
action('annotations').onclick = e => {
  const show = !pressed(e.currentTarget);
  press(e.currentTarget, show);
  stage.classList.toggle('clean', !show);
  if (show && $('#pins').hidden) resetView();
};
all('[data-mode]').forEach(btn => btn.onclick = () => displayMode(btn.dataset.mode));
for (const name of ['wire','points','bounds','grid']) action(name).onclick = () => toggleTool(name);
const defaultScene = params.get('part') === '1' ? 1 : 4;
goToScene(/^[1-4]$/.test(params.get('scene')) ? Number(params.get('scene')) : defaultScene);
if (params.get('explore') === '1' || initialObject) explore(initialObject);

// Preserve the relative OBJ references used by both URDF and MJCF.
$('#pack').onclick = async () => {
  if (!previewLayout) return;
  slideshow.pause();
  const id = preview;
  const downloads = new AbortController();
  const names = ['table', ...previewLayout.objects.map(o => o.instance_id)];
  const status = $('#pack-status');
  const files = ['scene_layout.json', 'physics_report.json', 'simulation/scene_mujoco.xml',
    ...names.flatMap(name => ['assets/' + name + '.obj', 'assets/' + name + '.glb', 'simulation/' + name + '.urdf'])];
  packing = true;
  $('#pack').disabled = true;
  status.textContent = '正在打包' + entries[id].name + '的仿真文件…';
  try {
    let completed = 0;
    const [{zipSync}, data] = await Promise.all([
      import('./zip.min.js'),
      Promise.all(files.map(async path => {
        const res = await request(base(id) + path, downloads.signal);
        const file = new Uint8Array(await res.arrayBuffer());
        if (!downloads.signal.aborted) status.textContent = entries[id].name + ' · 下载仿真文件 ' + (++completed) + ' / ' + files.length;
        return [path, file];
      }))
    ]);
    const blob = new Blob([zipSync(Object.fromEntries(data), {level: 1})], {type: 'application/zip'});
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'real_image_' + id + '_simulation.zip';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    status.textContent = entries[id].name + '仿真包已生成，解压后请保留 assets 与 simulation 的相对位置。';
  } catch {
    downloads.abort();
    status.textContent = entries[id].name + '仿真文件下载失败，请检查网络后重试。';
  } finally {
    packing = false;
    $('#pack').disabled = !previewLayout;
  }
};

const menu = $('#menu');
function showMenu(open) {
  menu.setAttribute('aria-expanded', open);
  $('#nav').classList.toggle('open', open);
}
menu.onclick = () => showMenu(!$('#nav').classList.contains('open'));
document.addEventListener('click', e => { if (!menu.contains(e.target)) showMenu(false); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && $('#nav').classList.contains('open')) {
    showMenu(false);
    menu.focus();
  }
});
const anchors = all('nav a');
const sections = anchors.map(a => $(a.hash));
let active;
function currentSection() {
  const atEnd = scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const index = atEnd ? sections.length - 1 :
    sections.findLastIndex(s => s.getBoundingClientRect().top <= 100);
  if (active === index) return;
  active = index;
  anchors.forEach((a,j) => {
    if (j === index) a.setAttribute('aria-current', 'location');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', currentSection, {passive: true});
currentSection();

all('table').forEach(table => {
  const labels = [...table.querySelectorAll('thead th')];
  for (const td of table.querySelectorAll('tbody td')) {
    td.dataset.label = labels[td.cellIndex].textContent;
    if (td.textContent.endsWith('%')) {
      td.classList.add('percentage');
      td.style.setProperty('--rate', td.textContent);
    }
  }
});
all('[data-study]').forEach(button => button.onclick = () => {
  syncButtons('study', button.dataset.study);
  all('.study').forEach(panel => panel.hidden = panel.id !== button.dataset.study);
});
$('.physics').onclick = () => $('[data-study=neural]').click();
function explainDepth() {
  $('[data-study=neural]').click();
  $('#measure').open = true;
}
$('.metrics a').onclick = explainDepth;
if (location.hash === '#measure') explainDepth();

// Preview the comparison just once, without moving the handle after user input.
const reveal = $('.reveal');
const slider = $('.reveal input');
const stopPreview = () => reveal.classList.remove('preview');
const observer = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (!isIntersecting) continue;
    observer.unobserve(target);
    if (moving && !target.matches(':focus-within')) target.classList.add('preview');
  }
}, {threshold: .25});
for (const section of all('.metrics, .gallery, .steps, .reveal')) observer.observe(section);
slider.onpointerdown = slider.onfocus = stopPreview;
slider.oninput = () => {
  stopPreview();
  observer.unobserve(reveal);
  reveal.style.setProperty('--split', slider.value + '%');
};
all('[data-rescue]').forEach(button => button.onclick = () => {
  const id = button.dataset.rescue;
  syncButtons('rescue', id);
  $('#before').src = 'outputs/colab_runs/real_image_' + id + '/render_perspective.png';
  $('#after').src = base(id) + 'render_perspective.png';
  $('#before').alt = entries[id].name + '原始输出';
  $('#after').alt = entries[id].name + '精修结果';
  $('#rescue-title').textContent = id === '4' ? '为什么水壶遮住了整张桌子？' : '为什么同一把滚筒出现了两次？';
  $('#rescue-note').textContent = id === '4' ?
    '深色半透明表面使单目深度估计失真。根据 VLM 提供的尺度先验，将水壶高度校正至 23 cm。整张办公桌的最大穿透深度从 451.52 mm 降至 0.00 mm。' :
    '检测器将滚筒头和整把粘毛滚筒当作两件物体。去掉重复部件并调整布局后，茶几上保留 7 件物体，穿透物体从 2 对降至 0 对。';
  slider.value = 38;
  slider.oninput();
});
const sizes = {bowl: '15.07 × 15.34 × 8.73', box: '11.65 × 11.51 × 20.35',
  coffeecup: '13.50 × 13.88 × 10.08', coffeetable: '80.03 × 119.52 × 61.23'};
all('[data-sample]').forEach(button => button.onclick = () => {
  const key = button.dataset.sample;
  const id = 'ADT1292__' + key;
  syncButtons('sample', key);
  $('#sample img').alt = button.textContent + ' · 多视角输入、掩码、点云、预测网格与真值';
  $('#sample').href = $('#sample img').src = 'outputs/shaper_eval/VIS__' + id + '.jpg';
  $('#sample-title').textContent = id;
  $('#sample-size').textContent = '125,000 面 · ' + sizes[key] + ' cm';
  $('#sample-download').href = 'outputs/shaper_eval/' + id + '.glb';
});

// Use native dialogs for keyboard focus containment, Escape and focus return.
const watch = $('#watch-film');
const video = $('#film video');
const playFilm = $('#play-film');
const filmError = $('#film-error');
function syncFilm() {
  const url = new URL(location.href);
  if (film.open) url.searchParams.set('film', '1');
  else url.searchParams.delete('film');
  if (url.href !== location.href) history.replaceState(null, '', url);
  updateMotion();
}
function cueFilm() {
  video.controls = false;
  playFilm.hidden = false;
  playFilm.focus();
}
function startFilm() {
  filmError.hidden = playFilm.hidden = true;
  video.controls = true;
  video.src = watch.href;
  video.focus();
  video.play().catch(error => {
    if (film.open && error.name === 'NotAllowedError') cueFilm();
  });
}
playFilm.onclick = startFilm;
video.onerror = () => {
  if (!film.open) return;
  filmError.hidden = false;
  cueFilm();
};
function openFilm(autoplay) {
  video.poster = video.dataset.poster;
  film.showModal();
  syncFilm();
  if (autoplay) startFilm();
  else cueFilm();
}
watch.onclick = event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  openFilm(true);
};
film.onclick = e => { if (e.target === film) film.close(); };
film.onclose = () => {
  video.pause();
  video.removeAttribute('src');
  video.load();
  playFilm.hidden = filmError.hidden = true;
  syncFilm();
};
if (params.get('film') === '1' && !lab.open) openFilm(false);

const box = $('#lightbox');
let slides, index;
function displayImage(i) {
  index = (i + slides.length) % slides.length;
  const slide = slides[index];
  const image = $('.picture img');
  $('.picture').classList.remove('large');
  image.alt = $('#caption').textContent = slide.querySelector('img')?.alt || slide.textContent.trim();
  image.src = $('#lightbox a').href = slide.href;
  $('.pager span').textContent = (index + 1) + ' / ' + slides.length;
  $('.pager').hidden = slides.length === 1;
}
const figures = all('.figure').sort((a,b) => a.dataset.figure - b.dataset.figure);
for (const group of [figures, [source], all('.gallery .zoom'), [$('#sample')], [$('#input'), $('#compare')]]) {
  group.forEach((link, i) => link.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    slides = group;
    displayImage(i);
    box.showModal();
    updateMotion();
  });
}
box.addEventListener('close', updateMotion);
$('.picture img').onclick = event => {
  const frame = $('.picture');
  const rect = event.currentTarget.getBoundingClientRect();
  if (frame.classList.toggle('large')) {
    frame.scrollLeft = (event.clientX - rect.left) / rect.width * frame.scrollWidth - frame.clientWidth / 2;
    frame.scrollTop = (event.clientY - rect.top) / rect.height * frame.scrollHeight - frame.clientHeight / 2;
  }
};
$('.pager .prev').onclick = () => displayImage(index - 1);
$('.pager .next').onclick = () => displayImage(index + 1);
box.onkeydown = event => {
  if (event.key === 'ArrowRight') displayImage(index + 1);
  if (event.key === 'ArrowLeft') displayImage(index - 1);
};
box.onclick = e => { if (e.target === box) box.close(); };
