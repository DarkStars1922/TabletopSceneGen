import { createLecture } from './lecture.js?v=2';
import { drawPipeline } from './diagrams.js?v=2';

// Follow one retained instance through the raw and refined layouts of each scene.
const examples = {
  1: {id: '04_orange_cube', axis: 1, dimension: '纵深', finish: '缎面漆木', faces: 588},
  2: {id: '01_green_apple', axis: 2, dimension: '高度', finish: '果皮清漆与果梗', faces: 1304},
  3: {id: '02_scissors', axis: 0, dimension: '长度', finish: '拉丝钢与聚合物手柄', faces: 14000},
  4: {id: '02_dark_water_bottle', axis: 2, dimension: '高度', finish: '半透明壶身与亮黑壶盖', faces: 14000}
};

const repo = 'https://github.com/DarkStars1922/TabletopSceneGen/blob/main/';
const notebook = repo + 'scripts/build_colab_notebooks.py';
const source = repo + 'src/';
const refine = repo + 'scripts/refine_colab_scenes.py#L89';

// Link the narrative to the exact stage that produced the example, not to
// the separate local ablation or the multi-view ShapeR evaluation.
function methods(raw, refined, objectId, note) {
  return {
    overview: {
      links: [['重建主程序', source + 'run_pipeline.py#L399'], ['精修脚本', refine],
        ['四场景数据', 'outputs/final_project_summary.json']]
    },
    detect: {
      title: '用检测框引导逐件分割',
      text: 'Grounding DINO 按类别提示定位物体。SAM ViT-Huge 以检测框为提示，分出物体和桌面。透明背景的物体裁片送去重建，桌面掩码用来筛选深度点。',
      links: [['检测与分割代码', notebook + '#L320-L432'], ['候选框记录', raw + 'scene_layout.json']]
    },
    depth: {
      title: '给每个像素估计距离',
      text: 'Depth Anything V2 Metric Indoor Large 从同一张 RGB 照片估计以米为单位的深度。把深度图缩放到输入分辨率后，就能按掩码取点，用相机内参将像素反投影到三维空间。',
      links: [['深度推理代码', notebook + '#L434-L440'], ['反投影代码', source + 'depth_and_plane.py#L26']]
    },
    mesh: {
      title: '先生成形状，再烘焙纹理',
      text: 'Hunyuan3D-2 Shape 以单件裁片为条件，通过 DiT 流匹配生成网格。清理碎片、减面后，Paint 将多视角纹理烘焙到 UV。后续旋转搜索使用轻量代理，保留带贴图的原网格。',
      links: [['Shape 与 Paint 代码', notebook + '#L549-L627'], ['原始网格 GLB', raw + 'assets/' + objectId + '.glb']]
    },
    plane: {
      title: '把桌面设为高度零点',
      text: '将桌面掩码内的深度点反投影，RANSAC 排除离群点，SVD 用内点精修平面。以法线为 Z 轴、桌面为 z = 0，再用物体点云的第 8 和第 92 百分位估计位置与尺寸。',
      links: [['平面拟合代码', source + 'depth_and_plane.py#L60'], ['拟合记录', raw + 'scene_metrics.json']]
    },
    dro: {
      title: '旋转网格，让投影贴合照片',
      text: 'DRO 每隔 15° 渲染一次，在损失最低的两个方向用 Nelder–Mead 精修偏航角。损失 = 1 − 轮廓 IoU + 0.35 × 边缘距离 + 0.25 × 颜色绝对误差。随后用俯视空间对齐（TSA）求解初始布局。',
      links: [['旋转优化代码', source + 'rotation_optimizer.py#L173'], ['本场景收敛曲线', raw + 'dro_convergence.png'],
        ['初始布局', raw + 'scene_layout.json']]
    },
    vlm: {
      title: '用原图复核尺度与支撑关系',
      text: '视觉语言模型（VLM）对照原图、候选框和估计尺寸，建议保留哪些物体、各有多大、由谁支撑。偏航角沿用 DRO 的结果。' + note,
      links: [['VLM 输入与输出', source + 'vlm_reasoner.py#L98'], ['本场景先验 JSON', refined + 'vlm_audit.json']]
    },
    tsa: {
      title: '按材质分区，按支撑关系消除穿透',
      text: 'Hybrid PBR 按物体保留神经纹理或重建分区材质。TSA 确定支撑高度后，用圆形轮廓或二维有向包围盒分离轴检测（OBB SAT）推开重叠物体，同时约束桌边和容器边界。直接支撑的物体对不互相排斥。',
      links: [['材质选择', source + 'pbr_materials.py#L1514'], ['布局求解', source + 'layout_solver.py#L251'],
        ['精修布局', refined + 'scene_layout.json']]
    },
    export: {
      title: '逐件导出，再检查静态接触',
      text: 'GLB 保留层级与材质，OBJ 网格供单件 URDF 和整场 MuJoCo MJCF 引用。这里采用解析静态审计：物体在桌面范围内，估计位移小于 25 mm、倾角小于 15°、穿透小于 5 mm 才算稳定。',
      links: [['场景导出代码', source + 'scene_assembler.py#L187'], ['审计代码', source + 'physics_sim.py#L53'],
        ['物理报告 JSON', refined + 'physics_report.json'], ['整场 MJCF', refined + 'simulation/scene_mujoco.xml']]
    }
  };
}

// Enlarge even the 2.4%-wide orange cube without stretching the photograph.
// The same crop transform places its measured box in the enlarged view.
function focusBox([x, y, r, b]) {
  const scale = Math.max(1, Math.min(8, .55 / Math.max(r - x, b - y)));
  const offset = center => Math.max(0, Math.min(scale - 1, scale * center - .5));
  const dx = offset((x + r) / 2), dy = offset((y + b) / 2);
  return {
    crop: `translate(${-dx * 100}%, ${-dy * 100}%) scale(${scale})`,
    box: [y * scale - dy, 1 - r * scale + dx, 1 - b * scale + dy, x * scale - dx]
      .map(n => n * 100 + '%').join(' ')
  };
}

function readings(example, entry, raw, before, layout, after, audit) {
  const {id, dimension, axis, finish} = example;
  const initial = raw.objects.find(o => o.instance_id === id);
  const object = layout.objects.find(o => o.instance_id === id);
  const prior = audit.objects.find(o => o.instance_id === id);
  const name = key => key === 'table' ? '桌面' : entry.labels[layout.objects.findIndex(o => o.instance_id === key)];
  const percent = x => (x * 100).toFixed(1) + '%';
  const size = extents => (extents[axis] * 100).toFixed(1) + ' cm';
  const {initial_iou, final_iou, optimized_yaw_deg} = initial.optimization_stats;
  const [x, y, r, b] = initial.bbox_2d_norm;
  return {
    name: name(id),
    ...focusBox(initial.bbox_2d_norm),
    overview: [
      ['实例数', before.total_objects, after.total_objects],
      ['穿透物体对数', before.collision_pairs, after.collision_pairs],
      ['解析静态稳定率', percent(before.stability_rate), percent(after.stability_rate)]
    ],
    detect: [
      ['物体候选框', raw.objects.length + ' 个'],
      ['示例类别', initial.category],
      ['框中心 · 相对原图左上角', percent((x + r) / 2) + ', ' + percent((y + b) / 2)]
    ],
    depth: [
      ['相机模型分辨率', raw.camera.width + ' × ' + raw.camera.height + ' px'],
      ['垂直视场角', raw.camera.fov_y_deg + '°'],
      ['采样步长 · 桌面 / 物体', '4 px / 2 px']
    ],
    mesh: [
      ['单体减面目标', '14,000 面'],
      ['DRO 代理目标', '1,800 面'],
      ['初始尺寸 · XYZ', initial.canonical_extents_m.map(x => (x * 100).toFixed(1)).join(' × ') + ' cm']
    ],
    plane: [
      ['RANSAC 采样', '400 轮'],
      ['内点距离阈值', '15 mm'],
      ['平面拟合 RMSE', raw.metadata.plane_fit_rmse_mm.toFixed(3) + ' mm']
    ],
    dro: [
      ['全局粗搜', '24 个方向'],
      ['偏航角', '0°', optimized_yaw_deg.toFixed(2) + '°'],
      ['裁片轮廓 IoU', percent(initial_iou), percent(final_iou)]
    ],
    vlm: [
      ['建议剔除重复框', audit.objects.filter(o => !o.keep).length + ' 个'],
      [name(id) + dimension, size(initial.canonical_extents_m), size(prior.target_extents_m)],
      ['建议支撑物', name(initial.support_parent), name(prior.support_parent)]
    ],
    tsa: [
      [name(id) + '材质', finish],
      ['最终' + dimension + ' · 支撑物', size(object.canonical_extents_m) + ' · ' + name(object.support_parent)],
      ['全场最大穿透', before.max_penetration_mm.toFixed(2) + ' mm', after.max_penetration_mm.toFixed(2) + ' mm']
    ],
    export: [
      ['静态稳定物体', after.stable_objects + ' / ' + after.total_objects],
      ['最大穿透', after.max_penetration_mm.toFixed(2) + ' mm'],
      ['单件 URDF（含桌子）', after.total_objects + 1 + ' 份']
    ]
  };
}

// Connect real button edges so both the wide and stacked graph can reflow
// with the fonts, the viewport and the dimensions of the selected photo.
function connect(map, nodes) {
  const svg = map.querySelector('svg');
  const edges = [
    ['overview','detect'], ['overview','depth'], ['detect','mesh'], ['detect','plane'],
    ['depth','plane'], ['mesh','dro'], ['plane','dro'], ['dro','vlm'], ['vlm','tsa'], ['tsa','export']
  ].map(([from, to]) => {
    const route = document.createElementNS(svg.namespaceURI, 'path');
    route.setAttribute('class', 'route');
    const pulse = route.cloneNode();
    pulse.setAttribute('class', 'pulse');
    svg.append(route, pulse);
    return {from, to, route, pulse};
  });
  const x = (el, fraction) => el.offsetLeft + el.offsetWidth * fraction;
  const y = (el, fraction) => el.offsetTop + el.offsetHeight * fraction;
  function draw() {
    const stacked = nodes.depth.offsetLeft !== nodes.detect.offsetLeft;
    for (const {from, to, route, pulse} of edges) {
      const a = nodes[from], b = nodes[to];
      const across = from === 'detect' && to === 'plane';
      const down = across || (stacked ? from !== 'vlm' : from === 'vlm');
      let path;
      if (down) {
        const x1 = x(a, across ? .75 : .5), y1 = y(a, 1) + 1;
        const x2 = x(b, across ? .25 : to === 'dro' ? (from === 'mesh' ? .3 : .7) : .5);
        const y2 = b.offsetTop - 3, mid = (y1 + y2) / 2;
        path = `M${x1} ${y1} C${x1} ${mid} ${x2} ${mid} ${x2} ${y2}`;
      } else {
        const x1 = x(a, 1) + 1, y1 = y(a, .5);
        const x2 = b.offsetLeft - 3, mid = (x1 + x2) / 2;
        const y2 = y(b, to === 'dro' ? (from === 'mesh' ? .3 : .7) : .5);
        path = `M${x1} ${y1} C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}`;
      }
      route.setAttribute('d', path);
      pulse.setAttribute('d', path);
    }
  }
  const observer = new ResizeObserver(draw);
  observer.observe(map);
  Object.values(nodes).forEach(node => observer.observe(node));
  return key => {
    for (const {from, to, route, pulse} of edges) {
      const lit = from === key || to === key;
      route.classList.toggle('lit', lit);
      pulse.style.display = lit ? '' : 'none';
    }
  };
}

export function createArchitecture({entries, photo, base, json, sceneData, explore, onSelect, choose}) {
  const $ = selector => document.querySelector(selector);
  const view = $('#architecture-view'), host = $('#architecture'), dialog = $('#presentation');
  const stages = [...document.querySelectorAll('.diagram[data-lesson]')];
  const nodes = Object.fromEntries([...view.querySelectorAll('[data-step]')].map(node => [node.dataset.step, node]));
  const keys = Object.keys(nodes);
  const highlight = connect($('.flow-map'), nodes);
  const title = $('#step-title'), description = $('#step-description'), facts = $('#step-facts');
  const status = $('#step-status'), trace = $('#trace-object');
  const overview = {title: title.textContent, text: description.textContent};
  const wanted = new URLSearchParams(location.search).get('step');
  let key = keys.includes(wanted) ? wanted : 'overview';
  let steps, values, sceneName, activeId;
  const rawBase = id => 'outputs/colab_runs/real_image_' + id + '/';
  const lecture = createLecture({
    explore, pause: onSelect, choose, base, rawBase,
    onChange() {
      if (!lecture.active) {
        key = 'overview';
        render();
        nodes.overview.focus({preventScroll:true});
      }
      share();
    }
  });
  lecture.render();

  // The workbench can start rendering without requesting the original
  // layouts, the earlier audit and the VLM records until the map is near.
  const nearMap = new Promise(resolve => {
    const observer = new IntersectionObserver(changes => {
      if (!changes.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      resolve();
    }, {rootMargin: '400px 0px'});
    observer.observe(view);
    observer.observe($('.steps'));
  });

  function render() {
    const step = steps[key];
    const number = nodes[key].querySelector('small')?.textContent || '总览';
    for (const node of Object.values(nodes)) node.setAttribute('aria-pressed', node === nodes[key]);
    highlight(key);
    lecture.linkStep(key);
    $('#step-number').textContent = number;
    const stepLabel = key === 'overview' ? number : number + ' / 08';
    $('#flow-home').textContent = stepLabel;
    $('#flow-home').setAttribute('aria-label', stepLabel + '，返回架构总览');
    title.textContent = step.title || overview.title;
    description.textContent = step.text || overview.text;
    $('#step-links').replaceChildren(...step.links.map(([label, url]) => {
      const a = $('#step-link').content.firstElementChild.cloneNode(true);
      a.href = url;
      if (url.endsWith('.glb')) a.download = url.split('/').pop();
      a.prepend(label);
      return a;
    }));
    renderFacts();
  }
  function renderFacts() {
    $('#flow-bbox').hidden = !values || ['overview', 'depth', 'plane', 'export'].includes(key);
    const comparison = {overview: ' · 原始 → 精修', vlm: ' · 初估 → 建议'};
    $('#step-scene').textContent = sceneName + (comparison[key] || '');
    facts.replaceChildren();
    if (!values) return;
    for (const [label, value, result] of values[key]) {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = label;
      if (result === undefined || result === value) dd.textContent = value;
      else {
        const first = document.createElement('span'), last = document.createElement('b');
        first.textContent = value + ' → ';
        last.textContent = result;
        dd.append(first, last);
      }
      facts.append(dt, dd);
    }
  }
  function share() {
    const url = new URL(location.href);
    url.searchParams.set('scene', activeId);
    if (key === 'overview' || lecture.active) url.searchParams.delete('step');
    else url.searchParams.set('step', key);
    lecture.updateURL(url);
    url.hash = 'architecture';
    history.replaceState(null, '', url);
  }
  function select(next) {
    onSelect();
    key = next;
    render();
    share();
    if (view.clientWidth < 660) $('.flow-detail').scrollIntoView({block: 'nearest'});
  }
  function advance(delta) {
    select(keys[(keys.indexOf(key) + delta + keys.length) % keys.length]);
  }
  for (const [name, node] of Object.entries(nodes)) node.onclick = () => select(name);
  $('#flow-prev').onclick = () => advance(-1);
  $('#flow-next').onclick = () => advance(1);
  $('#flow-home').onclick = () => select('overview');
  function onKey(event) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.target.matches('input')) return;
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const delta = event.key === 'ArrowRight' ? 1 : -1;
    if (lecture.active) {
      lecture.advance(delta);
      if (lecture.active && event.target.closest('[data-topic]')) {
        view.querySelector('[data-topic][aria-pressed=true]').focus({preventScroll:true});
      } else if (!view.contains(document.activeElement) || event.target.closest('[data-part]')) {
        view.querySelector('[data-part][aria-pressed=true]').focus({preventScroll:true});
      }
      return;
    }
    advance(delta);
    if (event.target.closest('[data-step], a')) nodes[key].focus({preventScroll: true});
  }
  host.addEventListener('keydown', onKey);
  dialog.addEventListener('keydown', onKey);

  const present = $('#present');
  present.onclick = () => {
    if (dialog.open) return dialog.close();
    host.style.height = host.offsetHeight + 'px';
    dialog.append(view);
    $('#flow-hint').textContent = '按 ← → 切换步骤，Esc 退出';
    $('#present span').textContent = '退出演示';
    $('#present use').setAttribute('href', 'site/icons.svg#x');
    dialog.showModal();
    present.focus({preventScroll: true});
  };
  dialog.onclose = () => {
    host.append(view);
    host.style.height = '';
    $('#flow-hint').textContent = '点选节点查看方法与数据';
    $('#present span').textContent = '演示模式';
    $('#present use').setAttribute('href', 'site/icons.svg#expand');
    present.focus({preventScroll: true});
  };

  function prepare(id) {
    return Promise.all([sceneData(id), json(rawBase(id) + 'scene_layout.json'),
      json(rawBase(id) + 'physics_report.json'), json(base(id) + 'vlm_audit.json'),
      json('outputs/final_project_summary.json').catch(() => null)]);
  }
  async function show(id) {
    const entry = entries[id], example = examples[id];
    activeId = id;
    sceneName = entry.name;
    values = null;
    const snapshot = methods(rawBase(id), base(id), example.id, entry.note);
    steps = snapshot;
    for (const link of stages) {
      const url = new URL(link.href);
      url.searchParams.set('scene', id);
      link.href = url;
      link.querySelector('.pipeline-frame')?.remove();
    }
    nodes.overview.querySelector('img').src = photo(id);
    nodes.overview.querySelector('img').alt = sceneName;
    nodes.dro.querySelector('img').src = 'site/preview/mesh-' + id + '.webp';
    nodes.dro.querySelector('img').alt = sceneName + '原始网格示例';
    nodes.export.querySelector('img').src = 'site/preview/scene-' + id + '.webp';
    nodes.export.querySelector('img').alt = sceneName + '重建结果';
    trace.disabled = true;
    status.textContent = '正在读取场景数据…';
    lecture.setScene({id, status:status.textContent});
    render();
    try {
      await nearMap;
      if (steps !== snapshot) return;
      const [[layout, after], initial, before, audit, summary] = await prepare(id);
      if (steps !== snapshot) return;
      values = readings(example, entry, initial, before, layout, after, audit);
      status.textContent = '';
      $('.flow-photo').style.setProperty('--crop', values.crop);
      $('#flow-bbox').style.inset = values.box;
      nodes.dro.querySelector('img').alt = values.name + '原始网格';
      trace.querySelector('span').textContent = '查看' + values.name;
      trace.onclick = () => explore(example.id);
      trace.disabled = false;
      renderFacts();
      const data = {id, entry, example, photo:photo(id), raw:rawBase(id), refined:base(id),
        initial, layout, values, entries, results:summary?.neural_vlm_comparison};
      drawPipeline(stages, data);
      lecture.setScene(data);
    } catch (error) {
      if (steps === snapshot) {
        status.textContent = '场景数据未能载入，请刷新重试。';
        lecture.setScene({id, status:status.textContent});
        console.warn(error);
      }
    }
  }
  return {show, prepare, extraImages:lecture.extraImages};
}
