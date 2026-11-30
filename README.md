# TabletopSceneGen — 从真实桌面照片到可仿真 3D 数字孪生

计算机图形学最终大实验（**推荐主题 3：桌面场景生成**）完整工程仓库。参考并开源重构 `D-Robotics-AI-Lab/TabletopGen (ECCV 2026)` 与 `facebookresearch/ShapeR (Meta 2026)`，将商业闭源 API 全部替换为 **100% 开源免费的预训练模型与自研几何优化算法**，实现「**单张真实桌面照片 → 独立可交互 3D 资产 → 防穿模物理布局 → 多引擎仿真导出（GLB / URDF / MuJoCo MJCF）→ 实时 Web 3D 交互查看**」端到端闭环。

---

## 核心特性

1. **真实公开桌面数据集即用**：内置 `data/download_datasets.py`，已收录 4 张真实桌面照片（含 PPT 同款圆桌水果与纸巾盒场景 `real_image_2.png`、方桌积木与 RealSense 场景 `real_image_1.png`、杂乱茶几 `real_image_3.png`、多物体办公桌 `real_image_4.png`）与 6 张基准场景。
2. **核心图形学与几何优化引擎（纯 Python / NumPy / SciPy，本地零重型依赖可独立跑通）**：
   - **RANSAC + SVD 桌面平面拟合** (`src/depth_and_plane.py`)：从深度图反投影点云拟合 $z=0$ 规范桌面坐标系。
   - **由粗到精可微旋转优化器 DRO** (`src/rotation_optimizer.py`)：0°–360° 全局能量扫描 + Nelder-Mead 连续精修，最小化轮廓 IoU + 距离变换边缘 Chamfer + 外观着色复合损失。
   - **俯视空间对齐 TSA + 支撑层次与碰撞消解** (`src/layout_solver.py`)：自动识别容器支撑关系（如盘中水果），迭代求解零穿模、不悬空、不越界布局。
   - **多格式标准数字资产与仿真导出** (`src/mesh_io.py`, `src/scene_assembler.py`)：纯 Python 读写标准多节点二进制 **glTF 2.0 (`.glb`)**、**Wavefront `.obj`**、**PyBullet/Isaac `.urdf`** 与 **MuJoCo MJCF (`.xml`)**，并基于带符号四面体体积自动估算质量与惯性张量。
   - **透视矫正 Z-Buffer 软光栅渲染与物理审计** (`src/renderer.py`, `src/physics_sim.py`)：内置带平面软阴影的软光栅器（自动生成三栏对比图与 360° 环绕 GIF），支持 **PyBullet / MuJoCo 真实刚体落桌仿真**与零依赖解析刚体稳定性审计。
3. **一键运行的 Google Colab GPU 旗舰流水线（零付费 API）**：
   - [colab/01_TabletopGen_OpenSource_Colab.ipynb](colab/01_TabletopGen_OpenSource_Colab.ipynb)：适配 Colab **A100 / L4 / H100 / G4 / T4**，自动运行 `Grounding DINO + SAM-Huge + Depth Anything V2 Large + Hunyuan3D-2 (可切换 TripoSR) + DRO + Collision-Free TSA + PyBullet/MuJoCo`，打包回传本地一键导入。
   - [colab/02_ShapeR_MultiView_Colab.ipynb](colab/02_ShapeR_MultiView_Colab.ipynb)：运行 Meta `facebookresearch/ShapeR` 多视角评测，用于实验报告跨路线对比。
4. **零构建 Three.js 交互式 3D 数字孪生查看器** (`viewer/index.html`)：原图 / 三栏对比 / 俯视图 / 环绕 GIF 与实时可旋转交互 3D 场景同屏展示，支持点击单个物体查看 6DoF 位姿、质量、支撑父节点与碰撞 AABB 框。

---

## 目录结构

```text
lab/
├── demo_standalone.html                 # 零服务器双击即开 3D 交互演示页（内置 4 个真实神经 3D 场景）
├── 打开3D查看器.bat                       # Windows 双击启动完整 20 场景本地查看器
├── README.md                            # 项目说明、实验数据汇总与复现指南
├── LICENSE                              # MIT 开源协议
├── .env.example                         # OpenAI / Gemini VLM API 配置模板（.env 已忽略防泄露）
├── configs/default_pipeline.json        # 全流程超参数配置
├── data/
│   ├── download_datasets.py             # 公开桌面数据集下载脚本
│   ├── dataset_manifest.json            # 数据集元信息清单
│   └── raw_images/                      # 真实桌面照片与基准场景
├── src/                                 # 核心算法包
│   ├── scene_schema.py                  # 相机、桌面、6DoF 位姿与场景数据结构
│   ├── mesh_io.py                       # 纯 Python GLB 2.0 / OBJ 读写与网格规范化
│   ├── depth_and_plane.py               # 深度反投影与 RANSAC 桌面平面拟合
│   ├── rotation_optimizer.py            # 可微/由粗到精旋转优化器 (DRO)
│   ├── layout_solver.py                 # 俯视空间对齐 (TSA)、支撑层次与防穿模求解
│   ├── vlm_reasoner.py                  # OpenAI / Gemini 多模态物理先验审计模块
│   ├── scene_assembler.py               # 多节点 GLB + URDF + MuJoCo MJCF 导出
│   ├── renderer.py                      # 透视矫正 Z-Buffer 软阴影渲染与环绕动画
│   ├── physics_sim.py                   # PyBullet / MuJoCo & 解析刚体物理验证
│   ├── evaluation.py                    # Chamfer / F-Score / IoU 定量评估与绘图
│   ├── colab_bridge.py                  # Colab 代码打包与结果回传同步工具
│   └── run_pipeline.py                  # 统一命令行入口（本地基线 + Colab 神经资产）
├── colab/
│   ├── 01_TabletopGen_OpenSource_Colab.ipynb  # Colab GPU 旗舰流水线（零付费 API）
│   └── 02_ShapeR_MultiView_Colab.ipynb        # Meta ShapeR 多视角对比评测 Notebook
├── viewer/
│   ├── index.html                       # 完整版 Three.js 3D 数字孪生查看器
│   └── serve_viewer.py                  # 本地 HTTP 查看器服务
├── scripts/
│   ├── run_local_benchmark.py           # 4 真实场景本地基准与三阶段消融实验
│   ├── refine_colab_scenes.py           # Colab Hunyuan3D-2 + GPT/Gemini VLM 精修脚本
│   ├── build_final_report_assets.py     # 生成报告总览图、Failure-Case 对比图与消融柱状图
│   ├── build_standalone_demo.py         # 打包零服务器单文件 demo_standalone.html
│   ├── export_highres_glb.py            # 合成原始 50 万面超清 GLB（供 Blender 渲染）
│   ├── build_colab_notebooks.py         # Colab Notebook 自动生成脚本
│   └── package_submission.py            # 一键生成无密钥完整交付压缩包
├── outputs/                             # 精修后 3D 场景、对比图、消融图、ShapeR 评测与仿真文件
├── tests/test_pipeline.py               # 单元与集成测试套件（6/6 通过）
└── docs/
    ├── COLAB_GUIDE.md                   # Google Colab 保姆级使用指南
    └── REPORT_AND_VIDEO_GUIDE.md        # 项目报告撰写与演示视频脚本指南
```

---

## 快速开始（支持直接双击体验！）

### 0. 零配置双击直接看 3D 效果（推荐先试！）
- **方式 A（完全免 Python、免服务器，任何电脑直接双击浏览器打开）**：
  直接双击仓库根目录下的 **[demo_standalone.html](demo_standalone.html)**（仅 3.46 MB，已内置全部 4 个真实 `Hunyuan3D-2 + GPT-6.2-Astra` 可交互 3D 场景与物理审计信息，拖动旋转、滚轮缩放、点击单个物体查看 6DoF 位姿、开关碰撞 AABB 框！）。
- **方式 B（完整版 20 场景对比查看器，双击一键启动）**：
  直接双击 **[打开3D查看器.bat](打开3D查看器.bat)**（自动启动本地服务并打开浏览器 `http://127.0.0.1:8088/viewer/index.html`，可切换对比本地基线 / 消融 / Colab 原始版 / GPT-VLM 精修版，并一键下载 `.glb` 与 `MuJoCo XML`）。

### 1. 本地验证、消融实验与一键精修/打包
```powershell
# 运行全部单元测试
python tests/test_pipeline.py

# 运行 4 张真实桌面场景本地基线与三阶段消融实验
python scripts/run_local_benchmark.py

# 导入 Colab 神经 3D 结果并用 GPT/Gemini VLM 精修（需先复制 .env.example -> .env 填入 Key）
python scripts/refine_colab_scenes.py path\to\TabletopSceneGen_Colab_Results.zip

# 重新生成所有报告对比大图、单文件 demo_standalone.html 与完整提交压缩包
python scripts/build_final_report_assets.py
python scripts/build_standalone_demo.py
python scripts/package_submission.py
```

### 2. 使用 Google Colab GPU 生成旗舰神经 3D 资产并回传本地
详细图文步骤请阅读 **[docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md)**：
1. 在 Colab 上传 `colab/01_TabletopGen_OpenSource_Colab.ipynb` 并切换 **A100 / L4 GPU**；
2. 上传 `colab/TabletopSceneGen_Colab_Bundle.zip`（或放入 Google Drive），点击 **Run all**；
3. 下载 `TabletopSceneGen_Colab_Results.zip` 后，在本地执行一行导入：
```powershell
python -m src.colab_bridge import path\to\TabletopSceneGen_Colab_Results.zip
python viewer/serve_viewer.py
```

---

## 实验结果汇总（真实数据实测）

### 1. 本地 4 真实场景几何与优化三阶段消融（[benchmark_report.json](outputs/benchmark_report.json)）

| 流水线阶段 | 平均视觉轮廓 IoU ↑ | 平均穿模对数 ↓ | 平均最大穿模深度 (mm) ↓ | 物理稳定率 ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `01_raw_init`（单目初始反投影） | 53.2% | 4.50 | 61.82 mm | 28.9% |
| `02_dro_only`（+ DRO 旋转对齐） | 60.2% | 4.25 | 58.46 mm | 35.8% |
| `03_full_pipeline`（+ TSA 支撑与碰撞消解） | **83.0%** | **0.00** | **0.00 mm** | **100.0%** |

### 2. Colab G4 神经 3D 重建消融：纯单目 Hunyuan3D-2 vs +GPT-6.2-Astra VLM 物理先验（[final_project_summary.json](outputs/final_project_summary.json)）

在 Google Colab **G4 (NVIDIA RTX PRO 6000 Blackwell 96GB)** 上运行 `Grounding DINO + SAM-Huge + Depth Anything V2 Large (RANSAC 桌面拟合 RMSE 5.37 mm) + Hunyuan3D-2 (QEM 568k → 3k LOD 简化) + PyBullet / MuJoCo 500 步仿真验证`，并对比引入 **GPT-6.2-Astra** 视觉物理先验前后的效果：

| 评测维度 | Colab Raw（无 VLM 先验） | +GPT-6.2-Astra VLM + Collision-Free TSA | 改进幅度 |
| :--- | :---: | :---: | :---: |
| 平均穿模对数 / 场景 ↓ | 8.00 | **0.50**（3 场景严格为 0） | **-93.8%** |
| 平均最大穿模深度 ↓ | 241.47 mm | **0.32 mm** | **-99.9%** |
| 物理稳定率 ↑ | 29.8% | **100.0%** | **+70.2%** |
| 自动剔除背景离群/重复检测 | 0 | **4 处**（背景冰箱、重复滚筒头、2 处重叠香蕉框） | — |

### 3. Meta ShapeR 多视角尺度重建对比（[shaper_4way_showcase.png](outputs/shaper_eval/shaper_4way_showcase.png)）

在 Colab G4 上以最高 `quality` 档位（16 视角、50 步 Rectified Flow）完成 4 个桌面物体多视角评测样例（`ADT1292__bowl`, `box`, `coffeecup`, `coffeetable`），验证了多视角稀疏点云在消除单图纵深歧义上的优势，同时也直观印证了桌面场景必须进行**实例级分离**（避免物体与桌面融合成一体网格）以支持具身智能交互仿真。

### 4. 核心汇报成品图一览
- 四场景神经 3D 终版总览：[outputs/final_hero_showcase.png](outputs/final_hero_showcase.png)
- Failure Case 修复前后对比（冰箱误检 & 透明水壶深度爆炸）：[outputs/vlm_failure_case_rescue.png](outputs/vlm_failure_case_rescue.png)
- 神经 3D + VLM 消融柱状图：[outputs/colab_vlm_ablation.png](outputs/colab_vlm_ablation.png)
- Meta ShapeR 多视角 4 样本真值对比图：[outputs/shaper_eval/shaper_4way_showcase.png](outputs/shaper_eval/shaper_4way_showcase.png)
- 几何三阶段消融柱状图：[outputs/ablation_summary.png](outputs/ablation_summary.png)
