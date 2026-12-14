import { drawLesson, perceptionExample } from './diagrams.js?v=2';

const repo = 'https://github.com/DarkStars1922/TabletopSceneGen/blob/main/';
const src = repo + 'src/';
const notebook = repo + 'scripts/build_colab_notebooks.py';
const refine = repo + 'scripts/refine_colab_scenes.py';
const summary = 'outputs/final_project_summary.json';

const parts = [
  {
    name: '视觉感知与空间定位',
    topics: [
      {
        name: '检测与分割', title: '哪些像素属于杯子？',
        lead: '看杯把中间的空隙。它也在检测框里，但透过它看到的是桌面。',
        points: [
          ['Grounding DINO 找物体', '给出桌面照片和“blue cup”等类别词，模型用矩形框标出目标。'],
          ['SAM 分轮廓', 'SAM 根据原图和检测框，逐个判断哪些像素属于杯子。把这些像素标出来，就得到了掩码。'],
          ['单独分出桌面', '桌面也有一张掩码，后面要用它来确定桌面的位置。']
        ],
        cue: ['分割结果', '原图上的掩码用于提取杯子的深度，透明背景的杯子裁图用于生成三维模型。'],
        links: [['检测与分割代码', notebook + '#L320-L432'], ['Grounding DINO', 'https://arxiv.org/abs/2303.05499'], ['SAM', 'https://arxiv.org/abs/2304.02643']]
      },
      {
        name: '单目深度', title: '杯子离相机有多远？',
        lead: '沿着同一条视线，近处和远处的点都能落在照片的同一个像素上。',
        points: [
          ['Depth Anything V2 估计远近', '模型读取整张桌面照片，为每个像素估计一个深度值，单位是米。'],
          ['掩码选出杯子', '把杯子掩码和深度图对齐，就能取出杯口、杯身和杯把各自的深度。'],
          ['区分深度和高度', '深度沿相机朝前的方向计算。要知道杯子有多高，还得先找到桌面。']
        ],
        cue: ['深度图', '拖动滑块，观察同一个像素如何对应不同的空间位置。滑块数值只用于演示。'],
        links: [['深度估计代码', notebook + '#L434-L440'], ['Depth Anything V2', 'https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth']]
      },
      {
        name: '桌面定位', title: '杯子放在哪儿，有多大？',
        lead: '桌面给所有物体提供同一个参照。即使相机斜着拍，也可以把桌面当作高度零点。',
        points: [
          ['反投影', '结合相机参数、像素位置和深度，把杯子和桌面上的像素还原成两组三维点。'],
          ['拟合桌面', 'RANSAC 先找出最像桌面的一组点，排除偏得太远的点。SVD 再用这组点把平面拟合得更准。'],
          ['估计位置和大小', '把杯子的三维点换算到桌面坐标系。看这些点的中心和分布范围，就能估计位置和尺寸。']
        ],
        cue: ['定位结果', '三维点给出杯子的初始位置和大致尺寸。三维生成模型根据杯子裁图补全照片中看不见的背面。'],
        links: [['反投影与桌面拟合', src + 'depth_and_plane.py#L26-L137'], ['物体定位', src + 'depth_and_plane.py#L186-L226']]
      }
    ]
  },
  {
    name: '三维生成与朝向对齐',
    topics: [
      {
        name: '形状生成', title: '单张裁片怎样补出杯子的背面？',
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
        name: '减面与材质', title: '把精细网格留给展示，把轻量副本交给搜索',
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
        name: '朝向对齐', title: '旋转、渲染、比较，找出最像原图的朝向',
        lead: '网格里的零度不一定朝向相机。我们绕桌面法向搜索偏航角，比较渲染裁片与原图掩码。',
        points: [
          ['全局粗搜', '实拍流水线绕 Z 轴每隔 15° 试一次，共 24 个方向。代理网格在 72 × 72 的画布上渲染，保留损失最低的两个起点。'],
          ['三项损失', '损失 = 1 − IoU + 0.35 × 边缘距离 + 0.25 × RGB 平均绝对误差。颜色只比较共同前景。选总损失最低的方向，不只看 IoU。'],
          ['局部精修', '原论文用可微渲染和 Adam。这里用 Nelder–Mead 直接比较损失值，每个初值最多迭代 24 次，不要求渲染器给梯度。']
        ],
        cue: ['对齐结果', '受控几何实验中，轮廓 IoU 从 53.2% 到 60.2%，但平均仍有 4.25 对物体穿透。杯把朝对了，杯身仍可能挤进果盘。'],
        links: [['损失函数', src + 'rotation_optimizer.py#L104-L140'], ['搜索实现', src + 'rotation_optimizer.py#L208-L266'], ['受控实验', 'outputs/benchmark_report.json']]
      }
    ]
  },
  {
    name: '物理布局与实验验证',
    topics: [
      {
        name: '语义纠偏', title: '先校正不合理的尺寸，再移动物体',
        lead: '如果半透明水壶被估成一人高，只把它推开没有用。先复核候选和尺度，再交给几何求解器。',
        points: [
          ['VLM 给建议', 'GPT-6.2 Astra 对照原图、检测框和尺寸，按实例编号返回是否保留、目标尺寸、相对位置、质量和支撑物。先剔除重复框。'],
          ['代码限制修改', '默认按目标和当前包围盒对角线之比等比缩放；只有标记严重拉伸时才允许分轴调整。建议尺寸不一定等于成品尺寸。'],
          ['朝向交给几何', 'VLM 不知道网格局部零度的方向，不能覆盖 DRO 的偏航角。更新支撑关系后重新做碰撞求解，检查删框是否损伤召回。']
        ],
        cue: ['实拍案例', '办公桌上把重复的香蕉框合并为一组；木质茶几保留折扇、去掉重复的滚筒头。候选变少也会减少可能碰撞的物体对。'],
        links: [['模型输入与字段', src + 'vlm_reasoner.py#L98'], ['尺度与位姿', refine + '#L155-L229'], ['纠偏记录', 'vlm_audit.json']]
      },
      {
        name: '支撑与消碰', title: '推开挤进盘沿的杯子，留下盘里的水果',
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
        name: '审计与导出', title: '静态检查通过，能说明什么？',
        lead: '四张实拍照片共检出 30 个候选，精修后保留 27 件物体。用同一解析后端检查，穿透减少；抓取和动态稳定性仍要单独验证。',
        points: [
          ['同一口径', '每场景先取最大穿透，再对四组等权平均：114.31 → 0.00 mm。两张白桌本来就是零，变化主要来自办公桌。'],
          ['静态判据', '物体在桌内，估计位移 < 25 mm、倾角 < 15°、穿透 < 5 mm 才算稳定。按场景平均，解析静态稳定率从 68.8% 到 100.0%。'],
          ['逐件交付', 'GLB 供交互查看，OBJ 供单件 URDF 和整场 MJCF 引用。内部 Z 向上，转到 glTF 时将 (x, y, z) 变成 (x, z, −y)。']
        ],
        cue: ['验证范围', '解析静态审计检查物体的位置、支撑和穿透情况。滑动、倾倒和抓取表现还需在相同的动力学仿真条件下验证。'],
        links: [['四场景数据', summary], ['解析判据', src + 'physics_sim.py#L53-L89'], ['导出实现', src + 'scene_assembler.py#L187']]
      }
    ]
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
  const url = new URL(location.href);
  const params = url.searchParams;
  let part = /^[1-3]$/.test(params.get('part')) ? Number(params.get('part')) : 0;
  if (params.has('topic') && (!part || !/^[1-3]$/.test(params.get('topic')))) {
    params.delete('topic');
    history.replaceState(history.state, '', url);
  }
  let topic = Number(params.get('topic') || 1);
  let scene;
  const ref = () => parts[part - 1];

  function render() {
    for (const b of partButtons) b.setAttribute('aria-pressed', Number(b.dataset.part) === part);
    $('.architecture-board').hidden = Boolean(part);
    view.hidden = !part;
    if (!part) return;
    const section = ref(), page = section.topics[topic - 1];
    view.dataset.section = part;
    view.setAttribute('aria-label', section.name);
    buttons.forEach((button, i) => {
      button.setAttribute('aria-pressed', i === topic - 1);
      const number = document.createElement('small');
      number.textContent = part + '.' + (i + 1);
      button.replaceChildren(number, section.topics[i].name);
    });
    $('#lesson-next span').textContent = topic < 3 ? '下一节' : part < 3 ? '下一章' : '回总览';
    $('#lesson-prev').title = part === 1 && topic === 1 ? '返回架构总览（←）' : '上一节（←）';
    $('#lesson-title').textContent = page.title;
    $('#lesson-lead').textContent = page.lead;
    $('#lesson-points').replaceChildren(...page.points.map(([label, text]) => {
      const row = document.createElement('p'), b = document.createElement('b');
      b.textContent = label;
      row.append(b, text);
      return row;
    }));
    const [tag, cue] = page.cue;
    $('#lesson-cue b').textContent = tag;
    $('#lesson-cue p').textContent = cue;
    draw();
  }
  function draw() {
    if (!part || !scene) return;
    const {links} = ref().topics[topic - 1];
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
    const active = part === 1 ? perceptionExample(scene) : scene;
    object.querySelector('span').textContent = '查看' + active.values.name;
    drawLesson(visual, part + '.' + topic, active);
  }
  function select(nextPart, nextTopic = 1) {
    pause();
    // Start the blue-cup walkthrough on the matching desk unless a scene was linked.
    if (!part && nextPart === 1 && scene?.id !== 1 && !/^[1-4]$/.test(params.get('scene'))) {
      choose(1);
    }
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
    else if (target > 3) select(part === parts.length ? 0 : part + 1);
    else select(part, target);
  }
  function linkStep(key) {
    const [p, t] = graphTopics[key];
    $('#explain-step span').textContent = key === 'overview' ? '查看技术详解' : '查看 ' + p + '.' + t + ' ' + parts[p - 1].topics[t - 1].name;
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
  object.onclick = () => explore((part === 1 ? perceptionExample(scene) : scene).example.id);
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
