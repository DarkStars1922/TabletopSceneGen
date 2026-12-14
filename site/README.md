# TabletopSceneGen 项目页

从仓库根目录执行 `python viewer/serve_viewer.py --no-browser`，打开 [首页](http://127.0.0.1:8088/)。Pages 直接发布 `main` 的根目录，无需构建。部署到项目子路径时，保留 `site/`、`data/`、`outputs/` 等目录之间的位置关系。

- 点击场景或物体后，复制地址栏即可分享。例：[水果圆桌上的红苹果](http://127.0.0.1:8088/?scene=2&explore=1&object=03_red_apple)。参数 `scene` 为 1–4，`object` 对应布局中的 `instance_id`。
- 工作台左侧切换场景，右侧照片轮流标出布局中的物体。用照片下的箭头逐件查看，点击名称或模型上的标注打开对应属性。场景检测卡读取当前场景的 `scene_layout.json` 和 `physics_report.json`。下方四项指标为跨场景汇总。
- 点击工具栏的标尺图标可以显示或收起物体与尺寸标注。地面网格间距为 10 cm，标尺显示重建模型的桌面宽度与纵深，圆桌显示直径。标注按相机投影绘制，并非对实物的直接测量。
- 在“材质 / 线框 / 点云”中切换显示方式。点云由浏览器按 GLB 网格的三角形面积采样，并非相机采集的点云。三种视图共用相机和拾取坐标，切换场景时释放上一个模型的资源。
- 右上角的暂停键可停止自动运镜、照片轮播和扫描等动效。系统设置“减少动态效果”时默认暂停。手动转动相机会接管视角，重置后恢复默认展示。
- 首页和展开的查看器都支持拖动或方向键旋转、右键拖动平移、滚轮或 `+` / `-` 缩放。手机上用双指捏合、张开或平移。首页滚轮朝指针位置缩放，工具栏显示相对预设视角的倍率。点击「重置视角」恢复整桌构图。按 Esc 关闭当前弹窗。
- “仿真包”在浏览器内生成，包含每件物体和桌子的 OBJ、GLB、URDF，以及整场 MJCF、布局和物理报告。解压时保留 `simulation/` 与 `assets/` 相对位置。
- `demo_standalone.html` 仍是原有单文件入口，内嵌数据、从 CDN 加载 Three.js。首页和 `viewer/index.html` 使用本地依赖。

## 演示模型和方法架构

打开[交互架构图](http://127.0.0.1:8088/#architecture)，点击「演示模式」。用左右方向键逐步讲解，或点选任一节点查看对应的代码、输入和结果。点击右下方的物体名称可在 3D 场景中定位它，按 Esc 返回。复制地址栏可分享当前场景和节点。

- [办公桌面 · 物理先验](http://127.0.0.1:8088/?scene=4&step=vlm#architecture)：对照水壶的初始高度与 VLM 建议，切到「场景精修」检查最终尺寸和全场最大穿透。
- [水果圆桌 · 场景精修](http://127.0.0.1:8088/?scene=2&step=tsa#architecture)：查看青苹果的实际支撑物。在 3D 视图里核对粉色浅盘和苹果的位置。

网页展示已保存的单图重建结果，不在浏览器中重新推理。总览的「原始」已经过 DRO 和初次 TSA，「精修」增加了物理先验、材质处理和再次布局求解。两者使用同一解析静态审计。ShapeR 是独立的多视角对照实验。

## 更新场景

1. 首页按需读取 `outputs/colab_vlm_refined/real_image_N/`。更新输出后，对照 `scene_layout.json` 内的对象顺序，核对 `main.js` 的中文名称、标注索引、案例描述和 `index.html` 的场景列表、物体数量与默认场景。照片中各物体的标注使用 `bbox_2d_norm`。
2. 用 `outputs/final_project_summary.json`、`outputs/benchmark_report.json` 和 `outputs/shaper_eval/shaper_stats.json` 更新指标与原图。神经重建表中两组均使用解析审计；旧版跨后端数据仅作历史参考。
3. `preview/scene-N.webp` 是对应 GLB 的透明背景快照。若网格、材质或相机改变，在 900 × 620 CSS 像素、设备像素比 1.75 的画布调用 `studio.js` 中的 `createStudio` 和 `load`，在 `onDraw` 内用 `canvas.toDataURL('image/webp', .95)` 导出默认视图。
4. 架构图按 `instance_id` 关联 `outputs/colab_runs/` 和 `outputs/colab_vlm_refined/` 的布局、物理报告及精修目录的 `vlm_audit.json`。更换示例时，更新 `architecture.js` 的 `examples` 和 `preview/mesh-N.webp`；后者是对应原始单件 GLB 的着色线框快照（540 × 408，透明背景），不使用精修后的网格。

## 可选的浏览器检查

使用 Node 和安装了 Chromium 的 Playwright。在仓库外安装 `playwright-core` 与 `fflate@0.8.2`，让 `NODE_PATH` 指向该目录的 `node_modules`。在服务运行时，从仓库根目录执行：

```sh
node tests/pages_smoke.cjs http://127.0.0.1:8088/
```

检查四组 GLB、动效开关、桌面尺寸标注、模型显示方式、照片标注联动、实例面板与深链接、仿真包内文件和网格引用、原图浏览、架构演示与场景数据联动、小屏导航、消融表切换、模型加载失败后的重试及多版本查看器。

## 本地依赖与授权

- `three.min.js`：Three.js 0.187.0，MIT，见 `three.LICENSE.txt`。
- `zip.min.js`：fflate 0.8.2 的 `zipSync`，MIT，见 `zip.LICENSE.txt`。
- `manrope.woff2`：@fontsource-variable/manrope 5.3.2 的 Latin 可变字重版。`noto-sc.woff2`：Noto Sans SC 2.04 可变字体，使用 subset-font 2.10.0 保留 `index.html`、`main.js` 和 `architecture.js` 中的中文字符及标点。均遵循 SIL OFL 1.1，见相应的 `*.OFL.txt`。新增字符可使用系统字体回退。

仅升级依赖时才需重新打包。以下命令在 esbuild 0.28.2、three 和 fflate 可解析时运行：

```sh
esbuild site/three-entry.js --bundle --format=esm --minify --supported:template-literal=false --outfile=site/three.min.js
echo "export { zipSync } from 'fflate';" | esbuild --bundle --format=esm --minify --outfile=site/zip.min.js
```
