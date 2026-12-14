// Speaker text is intentionally separate from the short, projected explanations.
// The recommended scenes are fixed so a printed cue and its link always agree.
const scripts = {
  '1.1': [
    4, '看香蕉的重叠框',
    '假设我把照片里的杯子拿起来，背面是什么样？原来放在哪儿？放回去会不会撞到果盘？我们把这三个问题分开解决。我先讲怎么把每件东西单独找出来。Grounding DINO 用类别词找出候选框。阈值放到 0.22 是为了保住小目标，再按面积和重叠程度筛选。看办公桌上的香蕉，整串和单根还是可能同时入选。还有一个问题：框住杯子，杯把中间的桌面也在框里。所以我们把框交给 SAM，选预测 IoU 最高的掩码。保留原图坐标的掩码用来取深度，透明裁片用来生成网格。'
  ],
  '1.2': [
    4, '把深度从 1 m 拖到 2 m',
    '现在我们知道哪个像素属于杯子，但还不知道它离相机多远。Depth Anything V2 给出米制深度。以图中的射线为例，像素在主点右侧 200 像素，水平焦距是 1,000 像素。两者相除再乘深度，就得到水平偏移。深度从一米变成两米，偏移也从 20 厘米变成 40 厘米。接着，把桌面掩码里的点单独拿出来。假如混进几个杯沿上的点，直接拟合就会偏。RANSAC 每次用三个点定平面，离它不到 15 毫米的算内点。试 400 轮，拿内点最多的一组做 SVD 精修。内点中心是原点，法向是向上的 Z 轴。这样相机看到的远近就能换算成离桌面的高度。'
  ],
  '1.3': [
    1, '指出橙色方块的中心',
    '原版 TabletopGen 要生成俯视图，再找一个尺度锚点。我们直接从原图取物体掩码里的三维点，把它们变换到桌面坐标系。如果边缘几颗像素误落在远处墙上，取最大值会把杯子拉长。所以我们按轴取第 8 到第 92 百分位，用中点定位置，用跨度估尺寸。图上是经过初次布局的中心。四个场景的平面拟合残差平均为 5.393 毫米。即使整张桌面估偏了一截，点也能很贴合这个平面，所以不能说物体定位也有这个精度。现在位置和大小有了初值，下一位来补全看不见的背面，再找回朝向。'
  ],
  '2.1': [
    2, '从青苹果的正面指向网格',
    '上一段交给我的是一张透明裁片和大致的摆放位置。我还得让大家能绕到背后看。单目深度只能告诉我们相机看见了什么，三维生成模型用学过的形状补出其余部分。我们直接调用预训练的 Hunyuan3D-2。DINOv2 先把前景编码成一组特征。DiT 从随机噪声出发，每一步都看图像条件、当前形状表示和时间步，预测往哪个方向更新。默认走 40 步，得到压缩的形状表示。ShapeVAE 再查询空间点到表面的有符号距离。沿着距离跨过零的位置，Marching Cubes 把表面连成三角形。如果杯把被完全遮挡，模型可能补出多个合理答案，真实背面仍需别的视角验证。'
  ],
  '2.2': [
    4, '对照水壶线框和精修材质',
    '找朝向要反复渲染，同一件物体有两种用途。第一种是展示。我们清理碎片，在贴图前把减面目标设为 14,000 面。以 QEM 为例，合并一条边时，看新顶点离附近的三角形平面有多远，优先合并误差小的边。之后再展开 UV、烘焙纹理。右边的水壶还给壶身和壶盖分配了不同材质。第二种是搜索，网格超过 3,500 面就另做目标 1,800 面的轻量副本。它只用来比投影，不会替换导出的精细模型。'
  ],
  '2.3': [
    3, '把 L 形转到 30°，再看剪刀',
    '杯把在图里朝右，不代表网格里的零度也朝右。我们绕桌面法向旋转模型，再把它渲染回二维。看左图，两个 L 形转到重合时，交集等于并集，IoU 就是 100%。实际评分还要看边缘距离和共同前景的颜色差，权重分别是 0.35 和 0.25。我们先每隔 15 度试一次，共 24 个候选，再取总损失最低的两个起点，用 Nelder-Mead 做无导数搜索。看木质茶几上的剪刀，偏航角调到 29.16 度，轮廓 IoU 从 30.6% 变成 62.1%。但在另一组受控实验里，做完旋转平均还有 4.25 对物体互相穿透。下一位来讲怎样让它们摆得下。'
  ],
  '3.1': [
    4, '对照水壶的初估、建议与成品',
    '左图几乎看不见桌子，因为半透明水壶的高度被估成了 182.2 厘米。这时候只把水壶往旁边推，怎么推都不合理。我们让视觉语言模型对照原图和候选清单，按编号给出尺寸、去重和支撑建议。程序默认按包围盒对角线的比例等比缩放，只有严重拉伸才分轴调整。水壶最后约 23 厘米高。模型能说出壶把在哪一侧，却不知道网格的零度指向哪里，所以保留上一段求出的偏航角。改完尺寸和支撑，还要重新计算布局。'
  ],
  '3.2': [
    2, '拖到 18 mm，再查看青苹果的支撑物',
    '俯视图里，水果和果盘重合，杯子和盘沿也重合。该推开哪一对？先看支撑关系。青苹果由粉色浅盘支撑，底面放在盘内的支撑高度，父子对跳过排斥。杯子和果盘不属于这种关系。如果两件都接近圆形，就比较半径之和与中心距；斜放的剪刀等物体则用有向包围盒和分离轴检测。现在拖动示意图。假设需要分开 18 毫米，杯子权重是 1，承载水果的盘子是 0.2。按五比一分，杯子移动 15 毫米，盘子只动 3 毫米。实际求解还要分步迭代，每轮检查桌边和盘内边界，尽量少改变原来的摆放。'
  ],
  '3.3': [
    4, '先看两张白桌，再指向办公桌',
    '这里比较的是同一批四张实拍图。精修前 30 个候选，去掉三个重复项，留下 27 件。两张白桌本来就没有穿透，变化主要来自办公桌，从 18 对降到零。每个场景先取最大穿透，再把四个值等权平均，结果从 114.31 毫米降到零。两组都用同一套解析静态检查，场均稳定率从 68.8% 变成 100%。删掉重复项也会减少可碰撞的组合，不能把所有改善都算给布局算法。最后我们导出 GLB 逐件查看，并提供 URDF 和 MJCF 做仿真。我们已经把照片拆成了能单独操作的三维物体。下一步要用相同的动力学条件测试滑动、倾倒和抓取。'
  ]
};

const timestamp = seconds => [Math.floor(seconds / 60), seconds % 60]
  .map(n => String(n).padStart(2, '0')).join(':');

export function openNotes(part, section, topic, demo) {
  const dialog = document.querySelector('#notes');
  const sheet = document.querySelector('#notes-sheet');
  let elapsed = (part - 1) * 240;
  const chapters = section.topics.map(({name, seconds}, i) => {
    const key = part + '.' + (i + 1);
    const [scene, action, text] = scripts[key];
    const start = timestamp(elapsed);
    elapsed += seconds;
    // Keep these real links usable in the printed PDF, too.
    const href = `?scene=${scene}&part=${part}&topic=${i + 1}#architecture`;
    return `<section>
      <div class="script-line">
        <h3><small>${key}</small> ${name}</h3>
        <span>${start} – ${timestamp(elapsed)} · ${seconds} 秒</span>
      </div>
      <p>${text}</p>
      <a href="${href}" data-demo="${scene}">演示　${action} <svg class="icon" aria-hidden="true"><use href="site/icons.svg#arrow"/></svg></a>
    </section>`;
  });
  sheet.innerHTML = `<div class="script-line script-meta"><span>TabletopSceneGen</span><span>${section.time} · 4 分钟</span></div>
    <h2 id="notes-title"><small>PT ${part}</small> ${section.name}</h2>
    <div class="script-cues">${section.anchors.map(([label, value]) =>
      `<div><span>${label}</span><b>${value}</b></div>`).join('')}</div>
    ${chapters.join('')}
    <section class="script-questions">
      <h3>验收追问</h3>
      ${section.questions.map(([q, a]) => `<p><b>${q}</b> ${a}</p>`).join('')}
    </section>`;
  sheet.querySelectorAll('[data-demo]').forEach((link, index) => {
    link.onclick = event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      dialog.close();
      demo(Number(link.dataset.demo), index + 1);
    };
  });
  dialog.querySelector('#print-notes').onclick = () => window.print();
  dialog.showModal();
  dialog.scrollTop = topic === 1 ? 0 : sheet.querySelectorAll('section')[topic - 1].offsetTop -
    dialog.querySelector('.notes-bar').offsetHeight;
}
