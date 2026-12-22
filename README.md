# TabletopSceneGen

计算机图形学课程大作业（主题：桌面场景生成）代码仓库。项目面向「从真实桌面照片生成可用于物理仿真的实例级 3D 场景」任务，参考 [D-Robotics-AI-Lab/TabletopGen](https://github.com/D-Robotics-AI-Lab/TabletopGen) 与 [facebookresearch/ShapeR](https://github.com/facebookresearch/ShapeR) 的方法框架，实现了一套基于开源预训练模型与几何布局优化的重建与仿真流水线。

[观看 60 秒短片《一张桌面，两套网格》](https://darkstars1922.github.io/TabletopSceneGen/?film=1) · [在线探索四组重建场景](https://darkstars1922.github.io/TabletopSceneGen/) · [模型和方法架构](https://darkstars1922.github.io/TabletopSceneGen/#architecture) · [查看红苹果的位姿与支撑物](https://darkstars1922.github.io/TabletopSceneGen/?scene=2&explore=1&object=03_red_apple) · [下载场景与仿真包](https://darkstars1922.github.io/TabletopSceneGen/#showcase)

短片用办公桌的 9 件模型演示旋转搜索代理：三角面总数从 112,664 降到 17,985，导出的带材质网格不变。[查看减面复算、轮廓对照与音频署名](site/media/README.md)。

技术详解　[PT 1 视觉感知与空间定位](https://darkstars1922.github.io/TabletopSceneGen/?part=1#architecture) · [PT 2 三维生成与朝向对齐](https://darkstars1922.github.io/TabletopSceneGen/?part=2&scene=2#architecture) · [PT 3 物理布局与实验验证](https://darkstars1922.github.io/TabletopSceneGen/?part=3#architecture)

网页使用 [当前实验汇总](outputs/final_project_summary.json) 与对应的解析刚体审计。点击物体可对照照片中的检测框，复制地址栏链接即可分享当前选择。本地预览与网页资源维护见 [site/README.md](site/README.md)。

---

## 1. 方法概述

相比原版 `TabletopGen` 依赖多个商业闭源接口（Seedream、混元云 API、GPT-4o）及 NVIDIA Isaac Sim 的部署方式，本项目将流程拆分为可在 Google Colab GPU 与本地轻量环境协同运行的模块：

1. **2D 实例检测与分割**：使用开源 Grounding DINO 与 SAM 提取桌面区域及桌面上的候选物体掩码与前景裁切图。
2. **深度估计与桌面平面拟合**：使用 Depth Anything V2 估计单目深度图，结合 RANSAC 与 SVD 拟合桌面支撑平面并构建 Z-up 规范坐标系（桌面位于 z = 0）。
3. **单物体 3D 网格重建与简化**：在 Colab GPU 上运行 Hunyuan3D-2（显存不足时切换到 TripoSR）。当前混元流程在 [Paint 贴图前](scripts/build_colab_notebooks.py#L560-L599) 清理网格，默认目标为 14,000 面。网格超过 3,500 面时，另建目标为 1,800 面的[旋转搜索代理](src/run_pipeline.py#L472-L482)，不替换导出用的带材质网格。
4. **位姿对齐与无碰撞布局求解**：
   - **旋转对齐（DRO）**：在 0°–360° 全局粗搜索后执行 Nelder-Mead 连续优化，最小化渲染轮廓 IoU、距离变换边缘 Chamfer 距离与着色误差的加权组合损失。
   - **俯视空间对齐与物理约束（TSA）**：识别开放容器支撑层次（如盘中水果），通过迭代排斥与桌面边界约束消除物体间穿透；可选接入 OpenAI 兼容多模态接口（`src/vlm_reasoner.py`）提供背景离群过滤与物理尺度先验。
5. **仿真资产导出与验证**：导出多节点二进制 glTF 2.0（`.glb`）、Wavefront `.obj`、URDF 与 MuJoCo MJCF（`.xml`），并根据带符号四面体体积估算质量与对角惯性张量；支持在 Colab 中调用 PyBullet / MuJoCo 执行刚体落桌仿真，或在本地执行无外部引擎依赖的解析刚体接触审计。
6. **多视角方法对照**：补充复现 Meta `ShapeR` 在公开多视角评测集（`facebook/ShapeR-Evaluation`）上的重建结果，分析单视角与多视角点云条件方法在尺度约束与实例分离上的差异。

---

## 2. 快速预览与复现

### 直接预览 3D 重建结果
- **免服务单文件预览**：在本地双击打开 [demo_standalone.html](demo_standalone.html)（内嵌 4 个重建场景的 `.glb` 与布局元数据，无需启动 Python 服务）。
- **本地多版本对比查看器**：运行 `python viewer/serve_viewer.py`，浏览器访问 `http://127.0.0.1:8088/viewer/index.html`，可切换查看本地几何基线、三阶段消融、Colab 原始神经输出与 VLM 先验精修结果。

### 本地环境安装与运行
本地几何优化、软光栅渲染与单元测试仅依赖常规科学计算库（已在 Windows Python 3.14 环境验证）：

```bash
pip install -r requirements_local.txt

# 1. 运行单元测试
python tests/test_pipeline.py

# 2. 运行 4 组真实桌面图像的本地几何基准与三阶段消融
python scripts/run_local_benchmark.py

# 3. 导入 Colab 输出结果并执行 VLM 物理先验精修（需配置 .env，见 .env.example）
python scripts/refine_colab_scenes.py path/to/TabletopSceneGen_Colab_Results.zip

# 4. 生成对比图表、单文件演示页与提交压缩包
python scripts/build_final_report_assets.py
python scripts/build_standalone_demo.py
python scripts/package_submission.py
```

### Colab GPU 推理流程
详细步骤见 [docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md)：
- [colab/01_TabletopGen_OpenSource_Colab.ipynb](colab/01_TabletopGen_OpenSource_Colab.ipynb)：运行 Grounding DINO + SAM + Depth Anything V2 + Hunyuan3D-2（显存低于 20 GB 时自动回退至 TripoSR）+ DRO/TSA + PyBullet/MuJoCo 验证。
- [colab/02_ShapeR_MultiView_Colab.ipynb](colab/02_ShapeR_MultiView_Colab.ipynb)：在 `facebook/ShapeR-Evaluation` 样例上运行 Meta ShapeR 推理与可视化对比。

---

## 3. 实验结果

实验采用公开数据集 `D-Robotics-AI-Lab/TabletopGen` 中的 4 张真实桌面照片（`real_image_1` 至 `real_image_4`，分别对应方桌、圆桌、椭圆茶几与办公桌），另附 6 张合成基准图可通过 [data/download_datasets.py](data/download_datasets.py) 获取。

### 3.1 几何优化三阶段消融（本地基准）

在统一参数化网格与受控初始位姿扰动下，评估各模块对轮廓对齐、穿透深度与静态稳定性的影响（数据见 [outputs/benchmark_report.json](outputs/benchmark_report.json)）：

| 实验配置 | 平均轮廓 IoU ↑ | 平均穿透物体对数 ↓ | 平均最大穿透深度 (mm) ↓ | 解析物理稳定率 ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `01_raw_init`（未优化初始位姿） | 53.2% | 4.50 | 61.82 | 28.9% |
| `02_dro_only`（加入 DRO 旋转优化） | 60.2% | 4.25 | 58.46 | 35.8% |
| `03_full_pipeline`（加入 TSA 支撑与碰撞消解） | 83.0% | 0.00 | 0.00 | 100.0% |

### 3.2 神经 3D 重建与 VLM 物理先验消融

当前发布版在 4 组照片中保留 27 个实例，剔除 3 个重复检测。采用相同的解析刚体审计，原始输出与精修结果的平均穿透物体对数为 **5.00 → 0.00**，平均最大穿透深度为 **114.31 → 0.00 mm**，场景平均静态稳定率为 **68.8% → 100.0%**。桌面平面拟合平均 RMSE 为 **5.39 mm**。详见 [逐场景结果](outputs/final_project_summary.json)。

#### 早期 Colab G4 实验（不同版本与审计后端）

在 Colab G4（96 GB VRAM）上对 4 张真实照片执行 Grounding DINO + SAM-Huge + Depth Anything V2 Large + Hunyuan3D-2 重建。4 组场景的 RANSAC 桌面平面拟合平均 RMSE 为 **5.37 mm**，导出之 MuJoCo MJCF 模型均通过 500 步仿真加载校验。下表对比无 VLM 原始单目输出（PyBullet 240 步落桌检测）与引入 VLM 物理先验及无碰撞求解后的本地解析审计结果：

| 场景 / 配置 | 保留实例数 | 剔除异常检测 | 穿透物体对数 ↓ | 最大穿透深度 (mm) ↓ | 物理稳定率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `real_image_1`（Raw → +VLM） | 5 → 5 | 0 | 0 → 0 | 0.00 → 0.00 | 60.0% → 100.0% |
| `real_image_2`（Raw → +VLM） | 6 → 6 | 0 | 0 → 0 | 0.00 → 0.00 | 0.0% → 100.0% |
| `real_image_3`（Raw → +VLM） | 8 → 6 | 2（背景冰箱、重复滚筒头） | 9 → 2 | 138.13 → 1.29 | 50.0% → 100.0% |
| `real_image_4`（Raw → +VLM） | 11 → 9 | 2（重叠香蕉框） | 23 → 0 | 827.73 → 0.00 | 9.1% → 100.0% |
| **4 场景均值（Raw → +VLM）** | — | **共 4 处** | **8.00 → 0.50** | **241.47 → 0.32** | **29.8% → 100.0%** |

> 注：表中 Raw 列的稳定率在 Colab PyBullet 环境下测得，+VLM 列在本地采用解析接触与穿透稳定性审计测得（两种后端均采用位移阈值 25 mm、倾角阈值 15°、穿透阈值 5 mm 标准）；原始高模经 QEM 从约 39 万–57 万面简化至约 3,000 面。

### 3.3 多视角对照实验（Meta ShapeR）

在 Colab G4 上以 `quality` 配置（16 视角、50 步流匹配）对 `facebook/ShapeR-Evaluation` 中 4 个桌面相关样例（`ADT1292__bowl`、`box`、`coffeecup`、`coffeetable`）进行推理，结果汇总于 [outputs/shaper_eval/shaper_4way_showcase.png](outputs/shaper_eval/shaper_4way_showcase.png) 与 [outputs/shaper_eval/shaper_stats.json](outputs/shaper_eval/shaper_stats.json)。实验表明，稀疏 3D SLAM 点云可有效缓解单视角纵深歧义，但在未做实例级分割时容易将桌面杂物与桌体表面融合成单一网格，难以直接用于物体级操作仿真。

### 主要结果图表索引
- 四场景重建总览：[outputs/final_hero_showcase.png](outputs/final_hero_showcase.png)
- 异常案例修复对比（背景冰箱与透明水壶深度失真）：[outputs/vlm_failure_case_rescue.png](outputs/vlm_failure_case_rescue.png)
- 神经 3D + VLM 消融对比图：[outputs/colab_vlm_ablation.png](outputs/colab_vlm_ablation.png)
- 本地几何三阶段消融图：[outputs/ablation_summary.png](outputs/ablation_summary.png)
- DRO 旋转优化能量曲线：[outputs/local_baseline/real_image_2/dro_convergence.png](outputs/local_baseline/real_image_2/dro_convergence.png)
- Meta ShapeR 多视角真值对比：[outputs/shaper_eval/shaper_4way_showcase.png](outputs/shaper_eval/shaper_4way_showcase.png)

---

## 4. 局限性与后续改进方向

1. **单视角开放词表漏检与遮挡**：对于非典型姿态物体（如 `real_image_3` 中合拢放置的木质折扇），开放词表检测器仍存在漏检风险；同时被严重遮挡的物体在缺少 2D 补全步骤时几何完整性受限。
2. **透明与反光材质深度失真**：单目深度网络在透明/深色反光表面（如 `real_image_4` 中的半透明水壶）易出现尺度跳变，本项目依赖 VLM 尺度先验校正，后续可结合多视角立体匹配或 RGB-D 传感器提升鲁棒性。
3. **碰撞包围体近似**：早期版本的旋转 AABB / 圆形投影近似对细长斜置物体（如 `real_image_3` 中的剪刀）存在少量保守重叠（残余 1.29 mm）。发布版采用 2D OBB SAT，仍使用简化的碰撞体；后续可替换为基于 CoACD 凸分解的精确网格间碰撞求解，并将精修后的场景回送至 PyBullet / MuJoCo 统一复测动力学稳定率。

---

## 5. 仓库结构

```text
.
├── index.html                           # GitHub Pages 项目主页
├── site/                                # 项目页样式、WebGL 交互、预览与本地依赖
├── demo_standalone.html                 # 零服务单文件交互式 3D 查看器
├── README.md                            # 项目说明与实验汇总
├── LICENSE                              # MIT License
├── .env.example                         # VLM API 环境变量配置模板（.env 不纳入版本控制）
├── requirements_local.txt               # 本地最小依赖
├── requirements_colab.txt               # Colab GPU 依赖参考
├── configs/default_pipeline.json        # 流水线默认超参数
├── data/                                # 数据集下载脚本、清单与公开桌面图像
├── src/                                 # 核心模块（几何 I/O、平面拟合、DRO、TSA、VLM、渲染与物理）
├── colab/                               # Colab GPU 运行 Notebook（TabletopGen 开源版与 ShapeR 对照）
├── viewer/                              # Three.js 本地交互式查看器与 HTTP 服务
├── scripts/                             # 基准消融、VLM 精修、图表生成与打包脚本
├── outputs/                             # 重建资产（GLB/OBJ/URDF/MJCF）、对比图与指标 JSON
├── tests/test_pipeline.py               # 单元与集成测试（6/6 通过）
└── docs/                                # Colab 使用文档与报告/演示准备说明
```

---

## 致谢与参考

- [D-Robotics-AI-Lab/TabletopGen](https://github.com/D-Robotics-AI-Lab/TabletopGen) (ECCV 2026)
- [facebookresearch/ShapeR](https://github.com/facebookresearch/ShapeR) (Meta Reality Labs Research)
- [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)、[Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)、Grounding DINO 与 Segment Anything (SAM)
