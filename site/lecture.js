import { drawLesson } from './diagrams.js';
import { openNotes } from './notes.js';

const repo = 'https://github.com/DarkStars1922/TabletopSceneGen/blob/main/';
const src = repo + 'src/';
const notebook = repo + 'scripts/build_colab_notebooks.py';
const refine = repo + 'scripts/refine_colab_scenes.py';
const paper = 'https://arxiv.org/html/2512.01204v1';
const summary = 'outputs/final_project_summary.json';

// Three topics per speaker; each part totals four minutes.
// Questions are separate from the timed sequence.
const parts = [
  {
    name: '视觉感知与空间定位', time: '00:00 – 04:00',
    anchors: [['检测与去重', '阈值 0.22 · 框 IoU 0.72'], ['平面拟合', '400 轮 · 15 mm'], ['位置与尺寸', 'P8 到 P92']],
    recap: '照片里有什么，放在哪里？检测和分割决定取哪些像素，深度把像素变成点，桌面平面给出共同的高度零点。',
    topics: [
      {
        name: '检测与分割', seconds: 70, title: '先找到杯子，再抠出杯把里的空隙',
        lead: '如果要把杯子单独拿起来，就得知道哪些像素属于它。检测框负责找，掩码负责分。',
        points: [
          ['Grounding DINO 找目标', '图像特征和类别词通过注意力匹配，输出框、类别与分数。阈值设为 0.22，尽量保留远处的小物体。'],
          ['筛掉异常框', '按分数从高到低保留。面积占全图 0.03%–28%；与已保留框的 IoU 超过 0.72 时，跨类别去重。'],
          ['SAM 划边界', '图像编码器看整图，提示编码器接收框，掩码解码器给出多个候选。选预测 IoU 最高的掩码，保留透明通道。']
        ],
        cue: ['一份掩码，两条路', '原图上的掩码用来取深度点；居中的透明裁片交给三维生成器。单独分出的桌面掩码用来拟合平面。'],
        links: [['检测与裁片', notebook + '#L320-L432'], ['Grounding DINO', 'https://arxiv.org/abs/2303.05499'], ['SAM', 'https://arxiv.org/abs/2304.02643']]
      },
      {
        name: '深度与平面', seconds: 95, title: '把一张照片变成有零点的坐标系',
        lead: '像素决定一条射线，深度决定射线上的位置。先找到桌面，才能说杯子离桌面有多高。',
        points: [
          ['估计米制深度', 'Depth Anything V2 室内版用 DINOv2 编码、DPT 融合多层特征。只取掩码内的有效深度，桌面每隔 4 像素采一点。'],
          ['RANSAC 找内点', '每轮随机抽 3 点定平面，距平面小于 15 mm 算内点。重复 400 轮，保留内点最多的一组。'],
          ['SVD 精修', '内点去中心化，取最小奇异值对应的右奇异向量为法向，朝向相机。法向定 Z 轴，相机右方向投到桌面定 X 轴。']
        ],
        cue: ['别混淆两个 Z', '相机深度指沿光轴的距离；桌面高度是坐标变换后沿法向的距离。桌面上任一点的高度都为 0。'],
        links: [['米制深度模型', 'https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth'], ['反投影与平面拟合', src + 'depth_and_plane.py#L26-L137']]
      },
      {
        name: '位置与尺度', seconds: 75, title: '从原图的深度点估计位置和尺寸',
        lead: '原版 TabletopGen 生成俯视图，再选尺度锚点。我们直接利用原图几何，省去重绘，但更依赖深度和相机内参。',
        points: [
          ['定位', '物体掩码每隔 2 像素采一点，反投影到桌面坐标系。分别取 X、Y 轴第 8 和第 92 百分位的中点作为初始中心。'],
          ['定尺度', '各轴 P92 − P8 给出可见包络。用包络与网格三轴尺寸比的中位数等比缩放。极端深度影响变小，但细把手也可能被截掉。'],
          ['深度不足时', '有效点少于 12 个或缺少平面变换时，取掩码纵坐标的第 90 百分位估计接触处，用射线与支撑平面求交。']
        ],
        cue: ['交给 PT 2', '我们已经有了每件物体的裁片、位置和大致尺寸。杯子背面看不见，杯把的方向也不知道，下一步要补全形状并找回朝向。'],
        links: [['点云定位', src + 'depth_and_plane.py#L186-L226'], ['等比缩放', src + 'run_pipeline.py#L460-L469'], ['原论文对照', paper + '#S3.SS3']]
      }
    ],
    questions: [
      ['为什么不生成一张俯视图？', '我们希望每个位置都能追到原图像素和深度。合成俯视图可能改变布局，单一尺度锚点偏差也会传给全场。直接反投影的代价是对透明、反光物体尤其敏感。'],
      ['深度图已经有三维信息，为什么还要生成网格？', '每条视线通常只记录最先看到的表面。深度能估计杯子在哪，但没有测到背面；三维生成器补出合理的背面，不能保证壁厚和容积真实。']
    ],
    next: '给同一批杯子标定位置和尺寸，分别使用俯视图与深度初始化。按透明和普通材质分组，比中心误差和尺寸相对误差。'
  },
  {
    name: '三维生成与朝向对齐', time: '04:00 – 08:00',
    anchors: [['混元 Shape', '40 步'], ['贴图 / 搜索目标', '14,000 / 1,800 面'], ['偏航角搜索', '24 个方向取 2 个']],
    recap: '物体长什么样，朝哪边？生成器补全看不见的形状，我们用原图检验网格的投影，再搜索偏航角。',
    topics: [
      {
        name: '形状生成', seconds: 90, title: '单张裁片怎样补出杯子的背面？',
        lead: '深度负责摆放，生成模型负责补形。我们调用预训练的 Hunyuan3D-2 做推理，没有重新训练它。',
        points: [
          ['图像条件', 'DINOv2 将前景图编码成图像特征。杯把、杯沿等可见轮廓约束生成方向，无法观测的部分依赖模型学到的形状先验。'],
          ['DiT 流匹配', '从随机噪声出发，结合图像条件、时间步与当前形状表示预测更新方向。项目默认走 40 个推理步，得到形状潜变量。'],
          ['解码与提面', 'ShapeVAE 解码器在空间网格上查询有符号距离场（SDF）。Marching Cubes 沿零等值面提取三角网格，形成独立实例。']
        ],
        cue: ['显存不足时', '项目把 20 GB 设为切换阈值。低于它时改用前馈式 TripoSR，并关闭混元 Paint；两条路线择一执行。'],
        links: [['生成配置', notebook + '#L135-L156'], ['Shape 推理', notebook + '#L560-L599'], ['混元论文', 'https://arxiv.org/html/2501.12202v1#S3']]
      },
      {
        name: '减面与材质', seconds: 60, title: '把精细网格留给展示，把轻量副本交给搜索',
        lead: '找一个杯把的方向，要把同一件物体渲染几十次。搜索关心轮廓，导出还要保住纹理。',
        points: [
          ['先减面再贴图', 'QEM 用合并点到邻接平面的平方距离衡量代价，优先简化平坦区域。清理碎片后，Paint 前的减面目标是 14,000 面。'],
          ['保留 UV 与材质', 'Paint 将多视角纹理烘焙到 UV。精修时 Hybrid PBR 按对象保留神经纹理或重建分区材质，例如壶身与壶盖使用不同材质。'],
          ['只给搜索减负', '超过 3,500 面时，另做目标 1,800 面的聚类代理给 DRO。导出不使用这份代理；面数降幅也不能当作运行时间降幅。']
        ],
        cue: ['渲染还是碰撞？', '立柱看起来穿过桌面，先查深度缓冲：透视投影应插值深度的倒数再取倒数。真实几何重叠才交给布局求解。'],
        links: [['QEM 与 Paint', notebook + '#L497-L627'], ['搜索代理', src + 'run_pipeline.py#L472-L482'], ['材质选择', src + 'pbr_materials.py#L1514']]
      },
      {
        name: '朝向对齐', seconds: 90, title: '旋转、渲染、比较，找出最像原图的朝向',
        lead: '网格里的零度不一定朝向相机。我们绕桌面法向搜索偏航角，比较渲染裁片与原图掩码。',
        points: [
          ['全局粗搜', '实拍流水线绕 Z 轴每隔 15° 试一次，共 24 个方向。代理网格在 72 × 72 的画布上渲染，保留损失最低的两个起点。'],
          ['三项损失', '损失 = 1 − IoU + 0.35 × 边缘距离 + 0.25 × RGB 平均绝对误差。颜色只比较共同前景。选总损失最低的方向，不只看 IoU。'],
          ['局部精修', '原论文用可微渲染和 Adam。这里用 Nelder–Mead 直接比较损失值，每个初值最多迭代 24 次，不要求渲染器给梯度。']
        ],
        cue: ['交给 PT 3', '受控几何实验中，轮廓 IoU 从 53.2% 到 60.2%，但平均仍有 4.25 对物体穿透。杯把朝对了，杯身仍可能挤进果盘。'],
        links: [['损失函数', src + 'rotation_optimizer.py#L104-L140'], ['搜索实现', src + 'rotation_optimizer.py#L208-L266'], ['受控实验', 'outputs/benchmark_report.json']]
      }
    ],
    questions: [
      ['这里的 DRO 和原论文一样吗？', '原论文每 5° 粗搜，取 8 个起点，用 Adam 做可微优化。我们在实拍场景中取 24 个方向、2 个起点，用软件渲染和 Nelder–Mead 做无导数偏航角优化。'],
      ['圆盘每个角度都一样，怎么找正面？', '无纹理圆盘的偏航角可能没有唯一解。杯把可以提供轮廓线索，图案可以提供颜色线索。评价角度误差时，要把旋转对称的方向视为等价。']
    ],
    next: '固定网格、相机和损失，比较两种优化器；再单独改变网格面数。分别记录对称性修正后的角度误差、轮廓 IoU、耗时和峰值显存。'
  },
  {
    name: '物理布局与实验验证', time: '08:00 – 12:00',
    anchors: [['水壶高度', '182.2 → 23.0 cm'], ['位移分摊示例', '杯 15 mm · 盘 3 mm'], ['解析静态稳定率', '68.8% → 100.0%']],
    recap: '放回桌上会不会撞到果盘？语义先验纠正尺度，几何程序调整位置，最后用同一套静态判据比较精修前后。',
    topics: [
      {
        name: '语义纠偏', seconds: 65, title: '先校正不合理的尺寸，再移动物体',
        lead: '如果半透明水壶被估成一人高，只把它推开没有用。先复核候选和尺度，再交给几何求解器。',
        points: [
          ['VLM 给建议', 'GPT-6.2 Astra 对照原图、检测框和尺寸，按实例编号返回是否保留、目标尺寸、相对位置、质量和支撑物。先剔除重复框。'],
          ['代码限制修改', '默认按目标和当前包围盒对角线之比等比缩放；只有标记严重拉伸时才允许分轴调整。建议尺寸不一定等于成品尺寸。'],
          ['朝向交给几何', 'VLM 不知道网格局部零度的方向，不能覆盖 DRO 的偏航角。更新支撑关系后重新做碰撞求解，检查删框是否损伤召回。']
        ],
        cue: ['看实拍案例', '办公桌上把重复的香蕉框合并为一组；木质茶几保留折扇、去掉重复的滚筒头。候选变少也会减少可能碰撞的物体对。'],
        links: [['模型输入与字段', src + 'vlm_reasoner.py#L98'], ['尺度与位姿', refine + '#L155-L229'], ['纠偏记录', 'vlm_audit.json']]
      },
      {
        name: '支撑与消碰', seconds: 85, title: '推开挤进盘沿的杯子，留下盘里的水果',
        lead: '从上往下看，水果和盘子本来就会重叠。先判断谁支撑谁，再决定哪些物体需要分开。',
        points: [
          ['先定高度', '让盘中水果的底面落在盘内支撑高度。跳过直接支撑的父子对，也跳过高度重叠不超过 2 mm 的物体对。'],
          ['再算穿透', '两件近圆物体比较半径和与中心距。其他形状用有向包围盒（OBB）和分离轴定理（SAT），减少斜放剪刀的空角误判。'],
          ['迭代约束', '精修以 0.55 步长分摊排斥，加入 14% 正交分量帮助解开拥挤。每轮限制桌边和容器边界，无排斥时弱拉回原始位置。']
        ],
        cue: ['术语辨析', '原论文 TSA 借助生成的俯视图恢复位置和尺度。这里沿用简称，实际做的是深度初始化后的支撑分配与几何消碰。'],
        links: [['碰撞判定', src + 'layout_solver.py#L53-L139'], ['布局迭代', src + 'layout_solver.py#L251-L328'], ['精修参数', refine + '#L278-L283']]
      },
      {
        name: '审计与导出', seconds: 90, title: '静态检查通过，能说明什么？',
        lead: '四张实拍照片共检出 30 个候选，精修后保留 27 件物体。用同一解析后端检查，穿透减少；抓取和动态稳定性仍要单独验证。',
        points: [
          ['同一口径', '每场景先取最大穿透，再对四组等权平均：114.31 → 0.00 mm。两张白桌本来就是零，变化主要来自办公桌。'],
          ['静态判据', '物体在桌内，估计位移 < 25 mm、倾角 < 15°、穿透 < 5 mm 才算稳定。按场景平均，解析静态稳定率从 68.8% 到 100.0%。'],
          ['逐件交付', 'GLB 供交互查看，OBJ 供单件 URDF 和整场 MJCF 引用。内部 Z 向上，转到 glTF 时将 (x, y, z) 变成 (x, z, −y)。']
        ],
        cue: ['收尾', '我们把一张图拆成独立物体，再用深度、投影和支撑约束把它们放回同一张桌子。下一步固定仿真条件，复测滑动、倾倒和抓取。'],
        links: [['四场景数据', summary], ['解析判据', src + 'physics_sim.py#L53-L89'], ['导出实现', src + 'scene_assembler.py#L187']]
      }
    ],
    questions: [
      ['多模态模型包办了整个布局吗？', '不是。去掉它，分割、深度定位、朝向优化和初次布局仍可运行。VLM 只提供可选先验；保留 DRO 朝向，几何程序决定支撑高度并重新消碰。'],
      ['能说动态稳定率从 29.8% 提高到 100% 吗？', '不能。早期 29.8% 来自 PyBullet 动态落桌，100% 来自解析检查。当前两组都用静态审计，能比较的是静态稳定率 68.8% → 100.0%，不能外推成抓取成功率。']
    ],
    next: '逐项关闭去重、尺度纠偏和支撑规则。固定物体集合、碰撞网格与物理参数，在同一版 PyBullet 复测位移和倾角，同时报告召回率。'
  }
];

const graphTopics = {
  overview:[1,1], detect:[1,1], depth:[1,2], plane:[1,3], mesh:[2,1],
  dro:[2,3], vlm:[3,1], tsa:[3,2], export:[3,3]
};

export function createLecture({onChange, explore, pause, choose, base, rawBase}) {
  const $ = selector => document.querySelector(selector);
  const view = $('#lesson'), visual = $('#lesson-visual'), object = $('#lesson-object');
  const buttons = [...view.querySelectorAll('[data-topic]')];
  const partButtons = [...document.querySelectorAll('[data-part]')];
  const params = new URLSearchParams(location.search);
  let part = /^[1-3]$/.test(params.get('part')) ? Number(params.get('part')) : 0;
  let topic = /^[1-4]$/.test(params.get('topic')) ? Number(params.get('topic')) : 1;
  let scene;
  const ref = () => parts[part - 1];

  function render() {
    for (const b of partButtons) b.setAttribute('aria-pressed', Number(b.dataset.part) === part);
    $('.architecture-board').hidden = Boolean(part);
    view.hidden = !part;
    if (!part) return;
    const section = ref(), page = section.topics[topic - 1];
    view.dataset.section = part;
    $('#part-speaker').textContent = '第' + '一二三'[part - 1] + '位讲解人';
    $('#part-time').textContent = section.time;
    view.setAttribute('aria-label', section.name);
    buttons.forEach((button, i) => {
      button.setAttribute('aria-pressed', i === topic - 1);
      if (i < 3) {
        const number = document.createElement('small');
        number.textContent = part + '.' + (i + 1);
        button.replaceChildren(number, section.topics[i].name);
      }
    });
    $('#lesson-next span').textContent = topic < 3 ? '下一节' : part < 3 ? '转 PT ' + (part + 1) : '回总览';
    $('#lesson-prev').title = part === 1 && topic === 1 ? '返回架构总览（←）' : '上一节（←）';
    $('#lesson-title').textContent = page?.title || section.name + ' · 验收追问';
    $('#lesson-duration').textContent = page ? '建议 ' + page.seconds + ' 秒' : '现场问答';
    $('#lesson-lead').textContent = page?.lead || section.recap;
    $('#lesson-points').replaceChildren(...(page?.points || section.questions).map(([label, text]) => {
      const row = document.createElement('p'), b = document.createElement('b');
      b.textContent = label;
      row.append(b, text);
      return row;
    }));
    const [tag, cue] = page?.cue || ['后续验证', section.next];
    $('#lesson-cue b').textContent = tag;
    $('#lesson-cue p').textContent = cue;
    draw();
  }
  function draw() {
    if (!part || !scene) return;
    const page = ref().topics[topic - 1];
    const links = page?.links || [['原论文', paper], ['当前实验结果', summary]];
    $('#lesson-links').replaceChildren(...links.map(([label, href]) => {
      const a = $('#step-link').content.firstElementChild.cloneNode(true);
      a.href = href === 'vlm_audit.json' ? base(scene.id) + href : href;
      a.prepend(label);
      return a;
    }));
    object.disabled = !scene.values;
    if (!scene.values) {
      delete visual.dataset.diagram;
      visual.textContent = scene.status;
      return;
    }
    object.querySelector('span').textContent = '查看' + scene.values.name;
    drawLesson(visual, topic === 4 ? 'qa' : part + '.' + topic, {...scene, part});
  }
  function select(nextPart, nextTopic = 1) {
    pause();
    part = nextPart;
    topic = nextTopic;
    render();
    onChange();
    const target = $('.parts');
    if (target.getBoundingClientRect().top < ($('dialog[open]') ? 0 : $('header').offsetHeight)) {
      target.scrollIntoView({block:'start'});
    }
  }
  function advance(delta) {
    const target = topic + delta;
    if (target < 1) select(part - 1, 3);
    else if (topic >= 3 && delta === 1) select((part + 1) % 4);
    else select(part, target);
  }
  function linkStep(key) {
    const [p, t] = graphTopics[key];
    $('#explain-step span').textContent = key === 'overview' ? '开始三人讲解' : '详讲 PT ' + p + '.' + t;
    $('#explain-step').onclick = () => {
      select(p, t);
      buttons[t - 1].focus({preventScroll:true});
    };
  }
  for (const b of partButtons) b.onclick = () => select(Number(b.dataset.part));
  for (const b of buttons) b.onclick = () => select(part, Number(b.dataset.topic));
  for (const link of document.querySelectorAll('.diagram[data-lesson]')) {
    link.onclick = event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      select(...link.dataset.lesson.split('.').map(Number));
      $('#architecture').focus({preventScroll:true});
      $('#architecture').scrollIntoView();
    };
  }
  $('#lesson-prev').onclick = () => advance(-1);
  $('#lesson-next').onclick = () => advance(1);
  $('#open-notes').onclick = () => {
    pause();
    openNotes(part, ref(), topic, (scene, nextTopic) => {
      choose(scene);
      select(part, nextTopic);
      buttons[nextTopic - 1].focus({preventScroll: true});
    });
  };
  object.onclick = () => explore(scene.example.id);
  visual.addEventListener('input', pause);
  return {
    get active() { return !!part; },
    updateURL(url) {
      if (part) url.searchParams.set('part', part);
      else url.searchParams.delete('part');
      if (part && topic > 1) url.searchParams.set('topic', topic);
      else url.searchParams.delete('topic');
    },
    setScene(data) { scene = data; draw(); },
    extraImages(id) {
      if (part === 3 && topic === 1) return [rawBase(id) + 'render_perspective.png'];
      return [];
    },
    linkStep, advance, render
  };
}
