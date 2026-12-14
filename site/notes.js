// Speaker text is intentionally separate from the short, projected explanations.
// The recommended scenes are fixed so a printed cue and its link always agree.
const scripts = {
  '1.1': [
    1, '对比蓝杯的检测框和杯把空隙',
    '大家看这张桌面照片，粉色盘子右边有一个蓝色杯子。如果要在三维场景里单独拿起它，第一步就得把它和桌面分开。我们先把照片和“blue cup”这样的类别词交给 Grounding DINO。模型能找到杯子，给它画一个矩形框。再看杯把中间，那里明明是白色桌面，却也落在框里。所以我们再把原图和框交给 SAM，让它沿着杯子的轮廓把属于杯子的像素标出来。这张标记图就叫掩码。我们保留它在原图里的位置，方便下一步查深度。同时抠出一张透明背景的杯子图，交给下一位同学做三维生成。桌面也会单独分出来，稍后用它确定高度零点。'
  ],
  '1.2': [
    1, '拖动滑块，让同一个像素对应近点和远点',
    '现在我们已经知道杯子在照片里的位置。假设选中杯口的一个像素，能直接知道它在现实中离相机多远吗？看图中的这条视线。我把滑块从一米拖到两米，橙色的点向远处移动，但它在照片里仍然落在同一个像素上。要确定它落在哪儿，我们还缺一个量，就是深度。这里用的是 Depth Anything V2。它读取同一张完整的桌面照片，给每个像素估计一个深度值。我们再把掩码盖到深度图上，只取杯子对应的那些值。这里要注意，深度沿相机朝前的方向计算。比如桌子的远端和近端深度不同，但它们在同一个桌面上，高度相同。'
  ],
  '1.3': [
    1, '先看桌面拟合，再看俯视图里的蓝杯位置',
    '最后，我们要回答杯子放在桌上哪个位置，大概有多大。刚才那张图里，像素位置和相机参数一起确定了一条视线，深度帮我们在视线上找到一个三维点。这个过程叫反投影。对杯子和桌面的许多像素重复这个过程，我们就有了两组点，分别表示照片里能看到的杯子表面和桌面。先看桌面那组点。由于拍摄和深度估计都有误差，这些点不一定整齐地落在同一平面上。图里有几个点离其他点很远，如果把它们也算进去，桌面就可能歪掉。我们先用 RANSAC 找到大多数点都支持的平面，排除这些异常点，再用 SVD 根据留下的点把平面拟合得更准。接下来，把桌面当成高度为零的平面，相当于把斜着拍的桌子摆正。现在再看杯子的点，左右和前后的分布可以告诉我们杯子放在哪儿，这些点横向和竖向的跨度可以帮我们估计杯子有多宽、多高。这里得到的是初步估计，照片里还有一部分杯身被挡住了。接下来，第二位同学会介绍怎样用刚才的杯子裁图补出完整的三维形状。'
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
