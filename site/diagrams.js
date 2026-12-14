// Keep observed scene data distinct from the three adjustable teaching examples.
const arrow = '<svg class="icon" aria-hidden="true"><use href="site/icons.svg#arrow"/></svg>';
const diagram = (label, content, h = 138) =>
  `<svg class="lesson-svg" viewBox="0 0 360 ${h}" role="img" aria-label="${label}">${content}</svg>`;
const cap = text => `<div class="diagram-caption">${text}</div>`;
const mesh = (d, type = 'mesh') =>
  `<img src="site/preview/${type}-${d.id}.webp" alt="${d.values.name}${type === 'mesh' ? '原始网格' : '精修模型'}">`;
const crop = d =>
  `<div class="lesson-crop"><img src="${d.photo}" style="transform:${d.values.crop}" alt="${d.values.name}的原图局部">
    <i style="inset:${d.values.box}"></i></div>`;

function slider(el, label, min, max, step, initial, draw) {
  el.insertAdjacentHTML('beforeend', `<div class="figure-control">
    <label for="lesson-range">${label}</label>
    <input id="lesson-range" type="range" min="${min}" max="${max}" step="${step}" value="${initial}">
    <output for="lesson-range"></output></div>`);
  const input = el.querySelector('input'), output = el.querySelector('output');
  input.oninput = () => {
    const value = draw(input.valueAsNumber);
    output.value = value;
    input.setAttribute('aria-valuetext', value);
  };
  input.oninput();
}

function detectionPhoto({initial, example, entry, photo, values}) {
  const rects = initial.objects.map(o => {
    const [x, y, r, b] = o.bbox_2d_norm.map(v => v * 100);
    const selected = o.instance_id === example.id;
    return `<rect x="${x}" y="${y}" width="${r - x}" height="${b - y}" vector-effect="non-scaling-stroke"
      stroke="${selected ? 'var(--amber)' : 'var(--deep)'}" stroke-width="${selected ? 2.5 : 1.5}"
      fill="${selected ? '#ffbe5926' : 'none'}"/>`;
  });
  return `<div class="lesson-photo">
    <img src="${photo}" alt="${entry.name}，${rects.length} 个物体检测框，橙色框标出${values.name}">
    <svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">${rects.join('')}</svg>
    </div>`;
}

function boxes(el, data) {
  el.innerHTML = detectionPhoto(data) +
    cap(`${data.entry.name} · ${data.initial.objects.length} 个候选框　<strong>橙框：${data.values.name}</strong>`);
}

export function drawPipeline(links, data) {
  const {id, entry, layout, values} = data;
  const frames = [
    [detectionPhoto(data), ''],
    [mesh(data), values.name],
    [mesh(data, 'finish'), '偏航 ' + values.dro[1][2]],
    [`<img src="site/preview/scene-${id}.webp" alt="${entry.name}重建结果">`, layout.objects.length + ' 个实例']
  ];
  links.forEach((link, i) => {
    const [image, label] = frames[i];
    const frame = document.createElement('div');
    frame.className = 'pipeline-frame';
    frame.innerHTML = image + (label ? `<span>${label}</span>` : '');
    link.append(frame);
  });
}

function depth(el) {
  el.innerHTML = diagram('左：同一像素对应的三维点沿射线移动。右：桌面拟合保留内点、排除离群点。', `
    <text x="13" y="21">相机反投影</text><text x="205" y="21">桌面拟合</text>
    <path d="M186 10V136" stroke="var(--line)"/>
    <g transform="translate(20 94)">
      <path d="M0 -55V16M-6 0H152" class="guide"/>
      <path d="M0 0L150 -30" stroke="var(--deep)" stroke-width="2"/>
      <path d="M-9 -8H-3L5 -14V14L-3 8H-9Z" fill="var(--blue)"/>
      <g class="ray"><path stroke="var(--amber)" stroke-width="2"/><circle r="5" fill="var(--amber)"/></g>
      <text x="8" y="-52" fill="var(--amber)">X</text><text x="135" y="22">Z</text>
      <text x="35" y="-52" class="tiny">焦距 1,000 px</text>
      <text x="12" y="31" class="tiny">偏移 200 px</text>
    </g>
    <path d="M199 107L243 62H349L311 107Z" fill="#74e7c11a" stroke="var(--deep)"/>
    <path d="M214 92H324M228 77H337M237 107L280 62M274 107L314 62" stroke="#74e7c149"/>
    <path d="M276 84V35m-5 6 5-6 5 6" fill="none" stroke="var(--blue)" stroke-width="2"/>
    <path d="M221 49l8 8m-8 0 8-8M316 37l8 8m-8 0 8-8M304 119l8 8m-8 0 8-8"
      stroke="var(--amber)" stroke-width="2.2"/>
    <path d="M218 99h.1M238 81h.1M252 68h.1M263 96h.1M276 84h.1M295 90h.1M308 71h.1M321 85h.1"
      stroke="var(--deep)" stroke-width="6" stroke-linecap="round"/>
    <text x="207" y="130" class="tiny">内点</text><text x="252" y="130" fill="var(--amber)" class="tiny">离群点</text>
  `) + cap('示例　X = (200 / 1,000) × Z = <b></b>');
  const point = el.querySelector('circle'), line = el.querySelector('.ray path');
  slider(el, '深度 Z', .5, 2, .05, 1, z => {
    const x = z * 72, y = -x / 5;
    line.setAttribute('d', `M${x} 0V${y}`);
    point.setAttribute('cx', x);
    point.setAttribute('cy', y);
    el.querySelector('b').textContent = (z / 5).toFixed(2) + ' m';
    return z.toFixed(2) + ' m';
  });
}

function plan(el, {initial, example, values, results}) {
  const {width_m, depth_m, shape} = initial.table;
  const k = Math.min(202 / width_m, 142 / depth_m), w = width_m * k, h = depth_m * k;
  const outline = shape === 'rect'
    ? `<rect x="${-w/2}" y="${-h/2}" width="${w}" height="${h}" rx="4"/>`
    : `<ellipse rx="${w/2}" ry="${h/2}"/>`;
  const dots = initial.objects.map(o => {
    const [x, y] = o.pose.position_m;
    return `<circle cx="${x*k}" cy="${-y*k}" r="4.5" fill="var(--deep)" stroke="var(--base)"/>`;
  });
  const [x, y] = initial.objects.find(o => o.instance_id === example.id).pose.position_m;
  const cm = x => (x * 100).toFixed(1) + ' cm';
  el.innerHTML = diagram('原始布局俯视图，每个点表示一件物体的水平位置，橙色为' + values.name, `
    <g transform="translate(112 89)">
      <g fill="#74e7c110" stroke="#85edcd91" stroke-width="1.5">${outline}</g>
      <path class="guide" d="M-105 0H108M0 78V-79" stroke-dasharray="3 4"/>
      <text x="-104" y="-6" class="tiny">X</text><text x="6" y="-74" class="tiny">Y</text>
      ${dots.join('')}
      <circle cx="${x*k}" cy="${-y*k}" r="5.5" fill="var(--amber)"/>
      <circle cx="${x*k}" cy="${-y*k}" r="9" fill="none" stroke="var(--amber)"/>
    </g>
    <text x="237" y="32" fill="var(--amber)">${values.name}</text>
    <text x="237" y="59">X　${cm(x)}</text><text x="237" y="82">Y　${cm(y)}</text>
    <text x="237" y="122" class="tiny">平面 RMSE</text>
    <text x="237" y="145" fill="var(--deep)">${values.plane[2][1]}</text>
  `, 178) + cap('初次布局' + (results ? ` · 四场景平面残差均值 ${Number(results.colab_raw_mean.mean_plane_rmse_mm)} mm` : '') +
    '<br>残差描述点到平面的距离，不是物体定位误差。');
}

function shape(el, d) {
  el.innerHTML = `<div class="shape-pair">${crop(d)}
      <div class="source-chain"><span>图像条件</span>${arrow}<span>独立网格</span></div>${mesh(d)}
    </div>
    <div class="shape-route"><b>DINOv2</b>${arrow}<b>DiT × 40</b>${arrow}<b>ShapeVAE</b></div>` +
    cap(`${d.values.name} · 原图局部经分割后送入模型<br>噪声 + 图像特征 → 形状潜变量 → SDF 零等值面`);
}

function material(el, d) {
  el.innerHTML = `<div class="mesh-pair">
    <div>${mesh(d)}原始 · 14,000 面</div>
    <div>${mesh(d, 'finish')}精修 · ${d.example.faces.toLocaleString('en-US')} 面</div>
    </div>` + cap(`<b>${d.values.name}</b> · ${d.example.finish}<br>两图均为单件 GLB，搜索代理只参与对齐。`);
}

// Rasterize the same L drawn below. This little example illustrates the IoU
// term alone, not the measured DRO loss or the selected instance's angle.
function silhouette(degrees) {
  const mask = new Uint8Array(112 * 112);
  const a = degrees * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  let i = 0;
  for (let v = -55.5; v < 56; v++) {
    for (let u = -55.5; u < 56; u++) {
      const x = c*u + s*v, y = -s*u + c*v;
      mask[i++] = x >= -32 && x < 32 && y >= -42 && y < 42 && (x < -10 || y >= 20);
    }
  }
  return mask;
}

function rotation(el, {values}) {
  const target = silhouette(30), shape = 'M-32 -42H-10V20H32V42H-32Z';
  const [, start, end] = values.dro[2];
  el.innerHTML = diagram('L 形轮廓示意。旋转橙色投影，使它与绿色目标重合。', `
    <g transform="translate(72 61)">
      <circle r="58" class="guide" stroke-dasharray="2 5"/>
      <path d="${shape}" fill="#74e7c154" stroke="var(--deep)" stroke-width="2" transform="rotate(30)"/>
      <path d="${shape}" fill="#ffb16647" stroke="var(--amber)" stroke-width="2" class="yaw"/>
      <circle r="2" fill="var(--ink)"/>
    </g>
    <text x="156" y="25" fill="var(--deep)">目标 30°</text><text x="264" y="25" fill="var(--amber)">旋转投影</text>
    <text x="156" y="55" class="tiny">示意 IoU = 交集 / 并集</text>
    <text x="156" y="98" class="answer" fill="var(--deep)"></text>
    <path d="M156 110H339" stroke="var(--line)" stroke-width="5"/>
    <path class="score" stroke="var(--deep)" stroke-width="5"/>
  `, 126) + cap(`<b>${values.name}实测</b> · 偏航 ${values.dro[1][2]} · IoU ${start} → ${end}`);
  slider(el, '示意角度', -180, 180, 1, 0, angle => {
    const projected = silhouette(angle);
    let both = 0, either = 0;
    for (let i = 0; i < target.length; i++) {
      both += target[i] & projected[i];
      either += target[i] | projected[i];
    }
    const score = both / either;
    el.querySelector('.yaw').setAttribute('transform', `rotate(${angle})`);
    el.querySelector('.answer').textContent = (score * 100).toFixed(1) + '%';
    el.querySelector('.score').setAttribute('d', 'M156 110h' + 183 * score);
    return angle + '°';
  });
}

function scale(el, {entry, values, raw, refined, example, layout}) {
  const [dimension, estimate, proposal] = values.vlm[1];
  const object = layout.objects.find(o => o.instance_id === example.id);
  const result = (object.canonical_extents_m[example.axis] * 100).toFixed(1) + ' cm';
  el.innerHTML = `<div class="scale-pair">
    <div><img src="${raw}render_perspective.png" alt="${entry.name}初次布局">初次布局</div>
    <div><img src="${refined}render_perspective.png" alt="${entry.name}精修结果">精修结果</div>
    </div>
    <b>${dimension}</b>
    <div class="scale-route">
      <div>初估<strong>${estimate}</strong></div>${arrow}
      <div>VLM 建议<b>${proposal}</b></div>${arrow}
      <div>最终<b>${result}</b></div>
    </div>`;
}

function collision(el) {
  el.innerHTML = diagram('俯视分离示意：果盘与水果一起左移，杯子右移，橙红色重叠区域缩小。', `
    <defs><clipPath id="plate-area"><circle r="59" cx="123" cy="67"/></clipPath></defs>
    <g class="plate">
      <circle r="59" cx="123" cy="67" stroke="var(--deep)" fill="#24443e" stroke-width="2"/>
      <circle r="49" cx="123" cy="67" stroke="var(--deep)" fill="#0f2420"/>
      <circle r="16" cx="103" cy="59" fill="#a2d16b"/>
      <circle r="18" cx="139" cy="49" fill="#e78673"/>
      <circle r="17" cx="127" cy="89" fill="#ebaf5b"/>
      <path d="M102 48q0 -10 8 -10M137 38q0 -10 8 -10M125 78q0 -10 8 -10" stroke="#f4ffe2" stroke-width="2.6" fill="none"/>
      <path d="M53 67H18m7 -7-7 7 7 7" stroke="var(--deep)" fill="none" stroke-width="2"/>
    </g>
    <g class="cup" stroke="var(--blue)" stroke-width="2">
      <path d="M28 -13C60 -20 60 20 28 13" fill="none"/>
      <circle r="32" fill="#1c3445"/><circle r="26" fill="#5c4336"/>
      <path d="M-15 -11q4 -7 12 -8" stroke="#eee2d9" fill="none"/>
      <path d="M61 0H97m-7 -7 7 7-7 7" fill="none"/>
    </g>
    <g clip-path="url(#plate-area)"><circle class="overlap" r="32" cy="67" fill="#ff735d"/></g>
    <text x="18" y="151" class="plate-move" fill="var(--deep)"></text>
    <text x="203" y="151" class="cup-move" fill="var(--blue)"></text>
  `, 162) + cap('按权重分摊：承重盘 0.20，杯子 1.00<br>简化示意，忽略迭代步长、边界和扰动。');
  slider(el, '分离距离', 0, 18, 1, 6, distance => {
    const plate = distance / 6, cup = distance - plate;
    const a = -plate * 2, b = 123 + 59 + 32 - 36 + cup * 2;
    el.querySelector('.plate').setAttribute('transform', `translate(${a} 0)`);
    el.querySelector('#plate-area circle').setAttribute('cx', 123 + a);
    el.querySelector('.cup').setAttribute('transform', `translate(${b} 67)`);
    el.querySelector('.overlap').setAttribute('cx', b);
    el.querySelector('.plate-move').textContent = '盘左移 ' + plate.toFixed(1) + ' mm';
    el.querySelector('.cup-move').textContent = '杯右移 ' + cup.toFixed(1) + ' mm';
    return distance + ' mm';
  });
}

function audit(el, {id, entries, results}) {
  if (!results) {
    el.textContent = '未能加载四场景汇总，请刷新重试。';
    return;
  }
  const rows = results.per_scene_raw.map(raw => {
    const i = Number(raw.scene_id.split('_').pop());
    const final = results.per_scene_refined.find(item => item.scene_id === raw.scene_id);
    const delta = (k, digits = 0) => `<td>${raw[k].toFixed(digits)} → <b>${final[k].toFixed(digits)}</b></td>`;
    return `<tr${i === id ? ' class="selected"' : ''}><th scope="row">${entries[i].name}</th>
      ${delta('objects')}${delta('collisions')}${delta('max_pen_mm', 2)}</tr>`;
  });
  const a = results.colab_raw_mean, b = results.colab_vlm_refined_mean;
  el.innerHTML = `<table class="audit-grid">
    <caption>解析静态审计 · 初次布局 → 精修</caption>
    <thead><tr><th>场景</th><th>物体</th><th>穿透对数</th><th>最大穿透 / mm</th></tr></thead>
    <tbody>${rows.join('')}</tbody>
    </table>` + cap(`场均穿透 <b>${Number(a.mean_collisions)} → ${Number(b.mean_collisions)} 对</b>　剔除 <b>${Number(b.total_outliers_removed)} 个</b>重复候选`);
}

function review(el, d) {
  const {values, entry, part} = d;
  const clue = [
    `候选框 ${d.initial.objects.length} 个 · 平面残差 ${values.plane[2][1]}`,
    `${values.name} · 轮廓 IoU ${values.dro[2].slice(1).join(' → ')}`,
    `穿透物体对数 ${values.overview[1].slice(1).join(' → ')}`
  ][part - 1];
  el.innerHTML = `<b>${entry.name} · ${values.name}</b>
    <div class="review-pair">${crop(d)}${arrow}${mesh(d)}${arrow}${mesh(d, 'finish')}</div>` +
    cap(`<b>${clue}</b><br>${entry.note}`);
}

const figures = {'1.1': boxes, '1.2': depth, '1.3': plan, '2.1': shape, '2.2': material,
  '2.3': rotation, '3.1': scale, '3.2': collision, '3.3': audit, qa: review};

export function drawLesson(figure, tag, data) {
  figure.dataset.diagram = tag;
  figures[tag](figure, data);
}
