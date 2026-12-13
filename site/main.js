const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const lab = $('#lab');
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
    note: '剔除重复的滚筒头检测，将木棍识别为合拢的折扇，并将剪刀长度校正至 22 cm。'
  },
  4: {
    name: '办公桌面', pins: [6, 3],
    labels: ['鼠标', '键盘', '深色水壶', '显示器', '纸巾盒', '三层收纳柜', '阔叶盆栽', '香蕉', '小盆栽'],
    note: '半透明水壶的估计尺寸过大。校正整体尺度后，将两根香蕉作为一组，剔除两个重复检测框。'
  }
};

let current, layout, studio, controller, selection;
let packing = false;
const params = new URLSearchParams(location.search);
let initialObject = params.get('object');
const action = name => $('[data-action="' + name + '"]');
const pressed = el => el.getAttribute('aria-pressed') === 'true';
const press = (el, value) => el.setAttribute('aria-pressed', value);
function syncButtons(key, id) {
  for (const btn of all('[data-' + key + ']')) press(btn, btn.dataset[key] === String(id));
}

function goToScene(id) {
  const entry = entries[id];
  current = id;
  $('#choose').value = id;
  syncButtons('scene', id);
  $('#poster').src = 'site/preview/scene-' + id + '.webp';
  $('#poster').alt = entry.name + '三维重建预览';
  $('#case-title').textContent = entry.name + ' · ' + entry.labels.length + ' 个实例';
  $('#case-note').textContent = $('#audit').textContent = entry.note;
  const images = [photo(id), base(id) + 'render_perspective.png', base(id) + 'render_top_view.png'];
  all('.gallery .zoom').forEach((link, index) => {
    const img = link.querySelector('img');
    img.alt = entry.name + ' · ' + link.nextElementSibling.firstChild.textContent;
    link.href = img.src = images[index];
  });
  $('#input').href = $('#input img').src = photo(id);
  $('#input img').alt = entry.name + ' · 输入照片';
  $('#compare').href = base(id) + 'comparison_panel.png';
  $('#layout').href = base(id) + 'scene_layout.json';
  $('#layout').download = 'real_image_' + id + '_layout.json';
  $('#glb').href = base(id) + 'scene_assembled.glb';
  $('#glb').download = 'real_image_' + id + '.glb';
  if (!packing) $('#pack-status').textContent = '';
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
  retry.onclick = () => loadScene(current);
  $('.stage-status').append(retry);
  all('[data-action], .lab-tools select').forEach(b => b.disabled = true);
}

function placePins(project) {
  if (lab.open || !layout || $('#pins').hidden) return;
  const canvas = $('canvas');
  const {offsetTop, clientWidth, clientHeight} = canvas;
  for (const pin of $('#pins').children) {
    const position = project(pin.dataset.id);
    if (!position) continue;
    pin.style.left = position[0] * clientWidth / 100 + 'px';
    pin.style.top = offsetTop + position[1] * clientHeight / 100 + 'px';
  }
}
function setSpin(value) {
  studio?.spin(value);
  press(action('spin'), value);
  if (value) manualView();
}
function manualView() {
  $('#pins').hidden = true;
  $('#view').value = 'free';
}
function resetView(view = 'hero') {
  setSpin(false);
  $('#view').value = view;
  $('#pins').hidden = view !== 'hero';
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
    pin.className = 'pin' + (index === pins[0] ? ' left' : current === 4 ? ' long' : '');
    pin.dataset.id = obj.instance_id;
    const label = document.createElement('span');
    label.textContent = labels[index];
    pin.append(label);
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
  if (current !== 4 || lab.open) url.searchParams.set('scene', current);
  else url.searchParams.delete('scene');
  if (lab.open) url.searchParams.set('explore', '1');
  else url.searchParams.delete('explore');
  if (id) url.searchParams.set('object', id);
  else url.searchParams.delete('object');
  if (url.href !== location.href) history.replaceState(null, '', url);
  $('#region').hidden = true;
  studio?.highlight(id);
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
  $('.stage-status').textContent = '正在载入 3D 场景…';
  $('#objects').replaceChildren();
  $('#region').hidden = true;
  $('#properties').textContent = '正在载入物体属性…';
  $('#lab-stats').textContent = $('#object-count').textContent = '';
  $('#pack').disabled = true;
  all('[data-action], .lab-tools select').forEach(b => b.disabled = true);
  const data = Promise.all(['scene_layout.json', 'physics_report.json'].map(path =>
    request(base(id) + path, signal).then(r => r.json())));
  const assets = Promise.all([import('./studio.js'), request(base(id) + 'scene_assembled.glb', signal).then(r => r.arrayBuffer())]);
  // Keep the audit and downloads usable even when WebGL or the binary fails.
  const inspector = data.then(([json, physics]) => {
    if (signal.aborted) return;
    layout = json;
    $('#pack').disabled = packing;
    $('#lab-stats').textContent = '稳定率 ' + (100 * physics.stability_rate).toFixed(1) +
      '%　/　最大穿透 ' + physics.max_penetration_mm.toFixed(2) + ' mm　/　IBL + ACES';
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
      onMove: () => { manualView(); press(action('spin'), false); }
    });
    studio.interactive(lab.open);
    $('#pins').hidden = false;
    $('#view').value = 'hero';
    await studio.load(layout, buffer, signal);
    if (signal.aborted) return;
    if (selection) studio.highlight(selection);
    stage.dataset.state = 'ready';
    all('[data-action], .lab-tools select').forEach(b => b.disabled = false);
  } catch (error) {
    if (signal.aborted) return;
    console.warn(error);
    fallback();
  }
}

function explore(id) {
  $('#viewport').append(stage);
  lab.showModal();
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
  for (const name of ['wire', 'bounds', 'grid']) {
    if (pressed(action(name))) toggleTool(name);
  }
  setLighting('bright');
  resetView();
});
function toggleTool(name) {
  const enabled = !pressed(action(name));
  press(action(name), enabled);
  if (name === 'wire') studio.setWire(enabled);
  else studio[name](enabled);
}
function setLighting(mode) {
  $('#lighting').value = mode;
  $('#viewport').classList.toggle('dark', mode === 'dark');
  studio?.light(mode);
}
all('[data-close]').forEach(btn => btn.onclick = () => btn.closest('dialog').close());
all('[data-explore]').forEach(btn => btn.onclick = () => explore(null));
all('[data-scene]').forEach(btn => btn.onclick = () => {
  if (!pressed(btn)) goToScene(Number(btn.dataset.scene));
  if (btn.closest('.switcher') && stage.getBoundingClientRect().top < 50) {
    stage.scrollIntoView({block:'start'});
  }
});
$('#choose').onchange = e => goToScene(Number(e.target.value));
$('#view').onchange = e => resetView(e.target.value);
$('#lighting').onchange = e => setLighting(e.target.value);
action('spin').onclick = e => setSpin(!pressed(e.currentTarget));
action('reset').onclick = () => resetView();
for (const name of ['wire','bounds','grid']) action(name).onclick = () => toggleTool(name);
goToScene(/^[1-4]$/.test(params.get('scene')) ? Number(params.get('scene')) : 4);
if (params.get('explore') === '1' || initialObject) explore(null);

// Preserve the relative OBJ references used by both URDF and MJCF.
$('#pack').onclick = async () => {
  if (!layout) return;
  const id = current;
  const downloads = new AbortController();
  const names = ['table', ...layout.objects.map(o => o.instance_id)];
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
    $('#pack').disabled = !layout;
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
  for (const td of table.querySelectorAll('tbody td')) td.dataset.label = labels[td.cellIndex].textContent;
});
all('[data-study]').forEach(button => button.onclick = () => {
  syncButtons('study', button.dataset.study);
  all('.study').forEach(panel => panel.hidden = panel.id !== button.dataset.study);
});
const slider = $('.reveal input');
slider.oninput = () => $('.reveal').style.setProperty('--split', slider.value + '%');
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
for (const group of [figures, all('.gallery .zoom'), [$('#sample')], [$('#input'), $('#compare')]]) {
  group.forEach((link, i) => link.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    slides = group;
    displayImage(i);
    box.showModal();
  });
}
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
