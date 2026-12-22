# TabletopSceneGen 项目页

从仓库根目录执行 `python viewer/serve_viewer.py --no-browser`，打开 [首页](http://127.0.0.1:8088/)。Pages 直接发布 `main` 的根目录，无需构建。部署到项目子路径时，保留 `site/`、`data/`、`outputs/` 等目录之间的位置关系。若改用其他静态服务器，请确保 MP4 支持字节范围请求（HTTP 206），以便在缓冲完成前拖动进度条。

- 首页点击「观看短片」播放[《一张桌面，两套网格》](http://127.0.0.1:8088/?film=1)（60 秒，1080p60）。复制播放器地址即可分享，收件人点击封面后才加载 MP4。「数据与署名」打开[减面实测和素材出处](media/README.md)。点击「苹果线框」或扫描片尾二维码可直接进入[片中模型的线框视图](http://127.0.0.1:8088/?scene=2&explore=1&object=03_red_apple&wire=1)。右侧下载按钮保存视频，Esc 关闭播放器。
- 点击场景或物体后，复制地址栏即可分享。例：[水果圆桌上的红苹果](http://127.0.0.1:8088/?scene=2&explore=1&object=03_red_apple)。参数 `scene` 为 1–4，`object` 对应布局中的 `instance_id`。选中物体后可切换到「物体特写」。带 `wire=1` 的物体链接自动打开线框特写，点击「重置视角」回到整桌。
- 工作台左侧切换场景，右侧照片轮流标出布局中的物体。用照片下的箭头逐件查看，点击名称或模型上的标注打开对应属性。场景检测卡读取当前场景的 `scene_layout.json` 和 `physics_report.json`。下方四项指标为跨场景汇总。
- 点击工具栏的标尺图标可以显示或收起物体与尺寸标注。地面网格间距为 10 cm，标尺显示重建模型的桌面宽度与纵深，圆桌显示直径。标注按相机投影绘制，并非对实物的直接测量。
- 在“材质 / 线框 / 点云”中切换显示方式。点云由浏览器按 GLB 网格的三角形面积采样，并非相机采集的点云。三种视图共用相机和拾取坐标，切换场景时释放上一个模型的资源。
- 右上角的暂停键可停止自动运镜、照片轮播和扫描等动效。系统设置“减少动态效果”时默认暂停。手动转动相机会接管视角，重置后恢复默认展示。
- [场景对照](http://127.0.0.1:8088/#showcase)、[生成流程](http://127.0.0.1:8088/#method)和架构图每 5 秒同步切换一组照片、检测框、网格、精修模型和数据。轮播不切换首页的 3D 模型或相机。手选场景、讲解节点或分段会暂停；点击场景旁的播放键继续。点击过程图可打开对应讲解，「切换原理图」保留原有示意图。
- 首页和展开的查看器都支持拖动或方向键旋转、右键拖动平移、滚轮或 `+` / `-` 缩放。手机上用双指捏合、张开或平移。首页滚轮朝指针位置缩放，工具栏显示相对预设视角的倍率。点击「重置视角」恢复整桌构图。按 Esc 关闭当前弹窗。
- “仿真包”在浏览器内生成，包含每件物体和桌子的 OBJ、GLB、URDF，以及整场 MJCF、布局和物理报告。解压时保留 `simulation/` 与 `assets/` 相对位置。
- `demo_standalone.html` 仍是原有单文件入口，内嵌数据、从 CDN 加载 Three.js。首页和 `viewer/index.html` 使用本地依赖。

## 演示模型和方法架构

打开[交互架构图](http://127.0.0.1:8088/#architecture)，点击「演示模式」。用左右方向键逐步讲解，或点选任一节点查看对应的代码、输入和结果。点击右下方的物体名称可在 3D 场景中定位它，按 Esc 返回。复制地址栏可分享当前场景和节点。

- [办公桌面 · 物理先验](http://127.0.0.1:8088/?scene=4&step=vlm#architecture)：对照水壶的初始高度与 VLM 建议，切到「场景精修」检查最终尺寸和全场最大穿透。
- [水果圆桌 · 场景精修](http://127.0.0.1:8088/?scene=2&step=tsa#architecture)：查看青苹果的实际支撑物。在 3D 视图里核对粉色浅盘和苹果的位置。

### 技术详解

总览下方点击「查看技术详解」，或直接打开任一章节。用左右方向键浏览 3 章共 9 节，最后一节可返回总览。滑块获得焦点时，左右键只调整数值。

| 章节 | 交互示例 |
| --- | --- |
| [PT 1 视觉感知与空间定位](http://127.0.0.1:8088/?part=1#architecture) | 用场景 1 对照蓝杯检测框与掩码示意，拖动 1.2 的深度滑块，最后看 1.3 的桌面和橙点。 |
| [PT 2 三维生成与朝向对齐](http://127.0.0.1:8088/?part=2&scene=2#architecture) | 在 [2.3](http://127.0.0.1:8088/?part=2&topic=3&scene=3#architecture) 将 L 形转到 30°，再看剪刀的实际对齐结果。 |
| [PT 3 物理布局与实验验证](http://127.0.0.1:8088/?part=3#architecture) | 在 [3.2](http://127.0.0.1:8088/?part=3&topic=2&scene=2#architecture) 分离杯子和果盘，再点青苹果查看支撑物。 |

参数 `part=1..3` 选择章节，`topic=1..3` 选择小节。未指定小节或小节编号无效时，默认打开该章第一节。深度、轮廓和位移滑块仅用于演示，操作不会写回场景。正文和参考链接在 `lecture.js`，图示在 `diagrams.js`。

网页展示已保存的单图重建结果，不在浏览器中重新推理。总览的「原始」已经过 DRO 和初次 TSA，「精修」增加了物理先验、材质处理和再次布局求解。两者使用同一解析静态审计。ShapeR 是独立的多视角对照实验。

## 更新场景

1. 首页按需读取 `outputs/colab_vlm_refined/real_image_N/`。更新输出后，对照 `scene_layout.json` 内的对象顺序，核对 `main.js` 的中文名称、标注索引、案例描述和 `index.html` 的场景列表、物体数量与默认场景。照片中各物体的标注使用 `bbox_2d_norm`。
2. 用 `outputs/final_project_summary.json`、`outputs/benchmark_report.json` 和 `outputs/shaper_eval/shaper_stats.json` 更新指标与原图。神经重建表中两组均使用解析审计；旧版跨后端数据仅作历史参考。
3. `preview/scene-N.webp` 是对应 GLB 的透明背景快照。若网格、材质或相机改变，在 900 × 620 CSS 像素、设备像素比 1.75 的画布调用 `studio.js` 中的 `createStudio` 和 `load`，在 `onDraw` 内用 `canvas.toDataURL('image/webp', .95)` 导出默认视图。
4. 架构图按 `instance_id` 关联 `outputs/colab_runs/` 和 `outputs/colab_vlm_refined/` 的布局、物理报告及精修目录的 `vlm_audit.json`。更换示例时，更新 `architecture.js` 的 `examples`（含精修单件 GLB 三角面数）、技术详解中的实例读数和预览。使用同一观察方向导出 540 × 408 的透明背景图：`preview/mesh-N.webp` 为初次布局的单件着色线框，`preview/finish-N.webp` 为精修后的材质模型。

## 可选的浏览器检查

使用 Node 和安装了 Chromium 的 Playwright。在仓库外安装 `playwright-core` 与 `fflate@0.8.2`，让 `NODE_PATH` 指向该目录的 `node_modules`。在服务运行时，从仓库根目录执行：

```sh
node tests/pages_smoke.cjs http://127.0.0.1:8088/
```

检查短片的按需加载、播放与深链接（播放检查需浏览器支持 H.264 / AAC）、四组 GLB、首页缩放与平移、尺寸和照片标注、模型显示方式、实例面板与深链接、仿真包内文件和网格引用、原图浏览、四场景轮播、架构图、9 个技术小节、章节导航及旧链接回退、三种交互图示、小屏导航、消融表切换、模型加载失败后的重试及多版本查看器。

## 本地依赖与授权

短片采用项目的四组照片、重建模型和布局，配乐为 Kevin MacLeod 的《Cold Funk》（CC BY 4.0，剪辑版），音效为 8 条 Freesound 录音（CC0）。[影片说明与完整署名](media/README.md)列出减面方法、数据口径和各条录音出处。网页视频为 `media/tabletopscenegen.mp4`（H.264 / AAC），封面为 `media/apple.webp`。

- `three.min.js`：Three.js 0.187.0，MIT，见 `three.LICENSE.txt`。
- `zip.min.js`：fflate 0.8.2 的 `zipSync`，MIT，见 `zip.LICENSE.txt`。
- `manrope.woff2`：@fontsource-variable/manrope 5.3.2 的 Latin 可变字重版。`noto-sc.woff2`：Noto Sans SC 2.04 可变字体，使用 subset-font 2.10.0 保留 `index.html`、`main.js`、`architecture.js`、`lecture.js`、`diagrams.js` 和 `slideshow.js` 中的中文字符及标点。均遵循 SIL OFL 1.1，见相应的 `*.OFL.txt`。新增字符可使用系统字体回退。

仅升级依赖时才需重新打包。以下命令在 esbuild 0.28.2、three 和 fflate 可解析时运行：

```sh
esbuild site/three-entry.js --bundle --format=esm --minify --supported:template-literal=false --outfile=site/three.min.js
echo "export { zipSync } from 'fflate';" | esbuild --bundle --format=esm --minify --outfile=site/zip.min.js
```
