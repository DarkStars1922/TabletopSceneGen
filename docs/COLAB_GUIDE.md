# Google Colab 保姆级运行指南（适配 1,000 Compute Units · A100 / L4 / H100 / G4）

本指南带你用 **3 分钟操作** 在 Google Colab GPU 上跑完旗舰级开源 3D 桌面场景重建（`Grounding DINO + SAM-Huge + Depth Anything V2 Large + Hunyuan3D-2 + DRO + Collision-Free TSA + PyBullet/MuJoCo 仿真`），并将所有高精 3D 资产、仿真文件、对比图与视频打包回传到本地 `lab/` 目录使用。

---

## 一、准备工作（本地已完成）

以下文件已经全部在 `lab/colab/` 下为你准备好：
1. **主实验 Notebook（单图 TabletopGen 开源旗舰版）**：
   `lab/colab/01_TabletopGen_OpenSource_Colab.ipynb`
2. **多视角对比 Notebook（Meta ShapeR 官方评测版）**：
   `lab/colab/02_ShapeR_MultiView_Colab.ipynb`
3. **打包好的代码与真实桌面数据集压缩包**：
   `lab/colab/TabletopSceneGen_Colab_Bundle.zip`（包含全部 `src/` 算法、配置与 4 张真实桌面照片，约 3.5 MB）

---

## 二、GPU 选择建议（1,000 算力单位怎么花最划算）

| GPU 型号 | 显存 | 适合跑什么 | 4 张真实场景总耗时参考 | 性价比推荐 |
| :--- | :--- | :--- | :--- | :--- |
| **A100** | 40GB / 80GB | `Hunyuan3D-2 + PBR 贴图 + SAM-Huge + ShapeR quality` 全满血 | ~5–8 分钟 | ⭐⭐⭐⭐⭐ **最推荐** |
| **L4** | 24GB | `Hunyuan3D-2 + SAM-Huge + ShapeR balance` 稳定流畅 | ~8–12 分钟 | ⭐⭐⭐⭐⭐ **最省额度** |
| **H100 / G4** | 80GB / 96GB | 全满血极限速度（适合批量跑全部基准场景） | ~3–5 分钟 | ⭐⭐⭐⭐ 抢到就爽跑 |
| **T4（免费）** | 15GB | Notebook 会自动降级到 `TripoSR + SAM-Base + ShapeR speed` | ~6–10 分钟 | ⭐⭐⭐ 零额度兜底 |

> Notebook 内置了 **显存自动检测逻辑**：无论你抢到哪张卡，代码都会自动匹配最佳模型配置，不需要手动改一行代码。

---

## 三、一步步运行主实验 Notebook (`01_TabletopGen_OpenSource_Colab.ipynb`)

### Step 1：上传 Notebook 到 Google Colab
1. 打开浏览器访问：https://colab.research.google.com/ 并登录你的 Google 账号。
2. 在弹窗中切到 **「上传 (Upload)」** 标签页，选择本地文件：
   `d:\Worker\work\pi\lab\colab\01_TabletopGen_OpenSource_Colab.ipynb`
3. （推荐提前做，防止断连丢文件）顺手打开 Google Drive（https://drive.google.com），在 `我的云端硬盘 (MyDrive)` 下新建文件夹 `TabletopSceneGen`，把本地 `lab/colab/TabletopSceneGen_Colab_Bundle.zip` 拖进去。
   *(如果不放 Drive 也没关系，Cell 1 运行时会自动弹出网页上传按钮让你直接选这个 zip 文件。)*

### Step 2：切换高端 GPU 运行时
1. 点击 Colab 顶部菜单：**代码执行程序 (Runtime)** → **更改运行时类型 (Change runtime type)**。
2. 硬件加速器选择 **A100 GPU**（如果提示资源紧张，选 **L4 GPU** 或尝试 **H100**）。
3. 点击 **保存 (Save)**。

### Step 3：确认参数并「全部运行」
在 **Cell 2** 表单里可以按需勾选项（默认已是最优配置）：
- `SCENE_SELECTION`: 推荐先选 `real_image_2`（PPT 同款圆桌水果+纸巾盒）快速验一遍，确认满意后再改 `ALL_REAL` 一次跑完 4 张真实桌面！
- `MESH_BACKEND`: 默认 `hunyuan3d_2`（与 TabletopGen 论文同源的开源 3D 生成大模型）；如果实验报告想做 **Hunyuan3D-2 vs TripoSR 跨模型消融对比**，再切 `triposr` 跑一次即可。
- `ENABLE_HUNYUAN_PAINT`: 默认勾选 `True`（烘焙高保真 PBR 纹理贴图；若 Colab CUDA 扩展编译跳过会自动优雅回退为顶点着色，不中断流水线）。

点击顶部菜单 **代码执行程序 (Runtime)** → **全部运行 (Run all)**，在弹出 Google Drive 授权窗口时点「允许」即可静等完成。

### Step 4：把 Colab 跑完的结果拿回本地使用！
Cell 8 运行结束后会做两件事：
1. 自动把完整结果压缩包 **`TabletopSceneGen_Colab_Results.zip`** 备份到你的 Google Drive：`MyDrive/TabletopSceneGen/Outputs/`；
2. 自动触发浏览器下载到本地 `Downloads` 文件夹。

拿到 `TabletopSceneGen_Colab_Results.zip` 后，在本地 `d:\Worker\work\pi\lab` 目录下只需执行**两行命令**：

```powershell
# 1. 一键导入所有 Colab 神经 3D 模型、URDF/MJCF 仿真文件、对比图与 GIF
python -m src.colab_bridge import C:\Users\Darkstars\Downloads\TabletopSceneGen_Colab_Results.zip

# 2. 启动本地交互式 3D 数字孪生网页查看器
python viewer/serve_viewer.py
```

浏览器会自动打开 `http://127.0.0.1:8088/viewer/index.html`：
- 左上角下拉框里会直接出现 `[colab_neural] real_image_2` 等全部神经重建场景！
- 同时还能和本地基线、消融实验结果同屏对比、旋转缩放、点击单个物体查看 6DoF 位姿与物理稳定率、下载 `.glb` 和 MuJoCo `.xml` 文件。

---

## 四、（可选进阶）运行 ShapeR 多视角对比 Notebook (`02_ShapeR_MultiView_Colab.ipynb`)

为了在项目报告中同时覆盖题目给出的两篇参考仓库（`TabletopGen` + `ShapeR`）：
1. 上传 `lab/colab/02_ShapeR_MultiView_Colab.ipynb` 到 Colab（建议 A100 或 L4）。
2. 点击 **全部运行 (Run all)**，它会自动从 Hugging Face 下载 `facebook/ShapeR-Evaluation` 官方预处理多视角 `.pkl` 样例，运行 Meta `ShapeR` 推理并生成 `VIS__*.jpg`（多视角输入 vs 预测 3D vs Ground Truth 对比图）和真实尺度的 `.glb` 网格。
3. 运行结束下载 `ShapeR_Eval_Results.zip`，解压到 `lab/outputs/shaper_eval/` 即可直接用于报告中的「单图生成 vs 多视角重建」对比章节。

---

## 五、想让 AI 助手直接协同管理 Colab / Google Drive 文件？

如果你希望后续我直接帮你把更新后的代码推到 Google Drive、或者自动把 Colab 跑完保存到 Drive 里的结果拉回本地做后处理和写报告：
1. 在当前软件（Antigravity）侧边栏打开 **Plugins Manager**，给已安装的 **`gdrive` 插件**点击登录授权你的 Google 账号；
2. 授权完成后告诉我一声，我就能直接通过 `gdrive` CLI 与你 Drive 里的 `MyDrive/TabletopSceneGen/` 目录双向同步文件！

---

## 六、常见问题排查

- **Hugging Face 下载慢或偶发超时**：重新运行当前 Cell 即可断点续传（已下载的模型权重会缓存在 Colab 磁盘中）。
- **Colab 长时间无操作断连**：所有最终成果在 Cell 8 都会同步备份到 Google Drive `MyDrive/TabletopSceneGen/Outputs/`，即使网页关闭也不会丢失。
- **想换成自己手机拍的桌面照片**：把照片放进本地 `lab/data/raw_images/real_world/`，在 Cell 2 的 `SCENE_PROMPTS` 里加一行你桌面上物体的英文词（如 `"laptop . coffee cup . notebook ."`），重新执行 `python -m src.colab_bridge export` 打包上传即可！

### 从单张照片自动定位支撑面

将 JPEG 或 PNG 放进 data/raw_images/real_world，重新导出 Colab ZIP，在笔记本第 2 节填写 SINGLE_PHOTO（文件名）和 OBJECT_PROMPT（用句点分隔的英文物体名称）。流程先查找桌面或椅面，用物体分割和单目深度估计平面。组装结果里有 support_surface.json（轮廓类别、图中范围、估计位置）和 stage1_2_overview.png（轮廓叠图）。尺寸和三维位置是单目估计值。长方形多视角流程继续使用人工标出的四角和实测尺寸。

### 同一张桌面的多角度照片

在 Colab 笔记本的第 2 节填写 `MULTIVIEW_SCENE`，即可把一组照片合成一个场景。系统用长方形桌面的四个角对齐相机，把各角度的物体分割结果对应起来，再用多个轮廓共同估计物体的位置、朝向和大小。第一张照片用于生成单件网格。如果同一件物体在至少三个方向不同的视角中都能可靠匹配，程序还会尝试单独校正网格的长、宽、高。

1. 保持桌子和物体不动，用手机同一镜头和倍率从不同位置拍摄。至少需要两张，建议先选三到五张，第一张尽量让所有要重建的物体都清楚可见。每张都要拍到长方形桌面的四个角，角度要有明显差异。
2. 新建 `data/raw_images/real_world/my_desk/`，把照片和 `views.json` 放进去。测量桌面的实际宽和深。选定桌子的物理正面，所有照片都按同一顺序记录这四个角：**前左、前右、后右、后左**。绕到桌后时，原来标为「前左」的物理角仍使用相同编号。坐标使用正向显示后的照片，左上角是原点，分别将横、纵像素坐标除以照片宽、高。
3. 运行 `python -m src.colab_bridge export` 并上传新打包的 ZIP。在更新后的 `01_TabletopGen_OpenSource_Colab.ipynb` 第 2 节填入 `MULTIVIEW_SCENE = "my_desk"`，然后运行整个笔记本。输出中的 `multiview_report.json` 会列出每个角度的对齐误差，以及每件物体匹配和实际采用了哪些照片。各物体的 shape_scale_xyz 字段记录启用长宽高校正时使用的三个缩放系数。只有一个可靠观测的物体继续使用第一张照片的估计。

```json
{
  "prompt": "computer monitor . computer keyboard . computer mouse . desk lamp .",
  "table_prompt": "wooden tabletop .",
  "table": {"width_m": 1.20, "depth_m": 0.65, "height_m": 0.74, "pedestal_style": "four_legs"},
  "views": [
    {"file": "front.jpg", "table_corners": [[0.17, 0.76], [0.84, 0.75], [0.71, 0.41], [0.30, 0.41]]},
    {"file": "side.jpg", "table_corners": [[0.24, 0.62], [0.58, 0.85], [0.84, 0.58], [0.51, 0.37]]}
  ]
}
```

示例坐标需要换成实拍值。`fov_y_deg` 是可选的竖直视角。系统默认从桌面四角估计，也可以填写在整个场景或单张照片的配置里。对齐误差过大时，检查四角顺序、桌面尺寸和视角设置。多视图布局只会处理参考照片里检测到的物体；遮挡严重、相同物体摆得太近、或叠放关系复杂时，部分观测可能无法匹配。单件网格的背面仍由生成模型推断。若要在本机通过 `--colab-scene-dir` 重跑多视角组装，先按 README 安装本地依赖。

### 多视角标点审核

在项目目录运行：

```powershell
python -m src.review_points scene/front.jpg scene/side.jpg scene/back.jpg --out scene/point_review.html --wait
```

打开终端显示的本地网页。相同编号应对应不同照片里同一个固定点。候选点不全或有误时，点击「退回并手动标点」，选编号后逐张点击修正。保留至少四个分布较开的共面点，填写它们相对支撑面中心的 X、Y 实测坐标，单位为厘米。

点击「审核通过」后，程序会计算每张照片的相机位置，把标点和对齐结果保存为 approved_points.json 和 camera_alignment.json。对齐检查失败时，网页会显示错误并允许继续修改。对于已经生成了支撑面掩码的照片，可以通过 --mask 传入同顺序的掩码，减少对背景的匹配。省略 --wait 可以生成离线审核页，审核通过后会下载 approved_points.json。

用于 Colab 多视角重建时，将 approved_points.json 放在同一场景的 views.json 旁边。views.json 中每个视角只需指定 file，可以省略 table_corners。照片文件名应与审核时一致。使用圆形或椭圆支撑面时，在 table 里指定 shape 为 round 或 oval，并填写实测宽深。重新打包后按上面的多角度流程运行。


### Hunyuan3D-2 物体生成

默认的 MESH_BACKEND 为 hunyuan3d_2，默认生成 40 步。低于 20GB 显存时使用 CPU 分阶段卸载进行混元几何生成，并关闭 Paint；不会自动换成 TripoSR。每个物体使用第一张照片的透明抠图，审核后的相机方向同时用于摆正几何与纹理输入，再利用其他照片约束尺寸和摆放。大显存 GPU 默认开启 Hunyuan3D-2 Paint：先生成几何、减面至 PAINT_TARGET_FACES（默认 14000），释放几何模型后再生成纹理。纹理模型后续保留 UV，未贴图模型保留至最多 8000 面。需要保存减面前高模时勾选 SAVE_RAW_HIGHRES_BACKUP。


### HTML 重力预览

生成的 HTML 中可以点击「重力落下」，将场景物体从原始位置上方 4 厘米释放。浏览器使用 cannon-es 计算刚体运动和椅面碰撞，支持暂停、继续和恢复原始摆放。物体用最多 64 个顶点的凸包作为碰撞近似，帽子内部空腔会被填满。该预览只改变浏览器里的摆放，重新导出模型需要以场景数据为准。
