# 最终大实验报告结构与演示视频制作指南

对应课程要求中的三项提交物：**详细项目汇报**、**演示视频（可配音讲解）**、**项目核心代码仓库（GitHub / Gitee）**。

---

## 一、详细项目汇报建议结构（直接套用学院实验报告模板）

1. **项目背景与问题定义（故事线）**
   - 具身智能与机器人操作需要大量「可交互、物理真实、无穿模」的 3D 桌面数字孪生场景。
   - 调研两篇前沿参考工作：`TabletopGen (ECCV 2026)`（单图免训练流水线，但原仓库强依赖 Seedream / 腾讯混元云 / GPT-4o 三个商业付费 API 与 Isaac Sim）和 `ShapeR (Meta 2026)`（多视角稀疏点云条件尺度重建）。
   - **我们的核心贡献**：构建了一套**零付费 API、100% 开源可复现、支持 Colab GPU + 本地轻量化交互查看**的端到端桌面场景生成与仿真系统 **TabletopSceneGen**。

2. **系统总体架构与核心技术**
   - **Stage 1：开放词表 2D 实例感知**（Grounding DINO + SAM 自动提取桌面与每个独立物体 Mask）。
   - **Stage 2：单目尺度深度与 RANSAC 桌面平面拟合**（Depth Anything V2 + RANSAC + SVD 精修，建立 Z-up 规范桌面坐标系 $z=0$）。
   - **Stage 3：单物体 3D 资产生成与规范化**（Colab A100/L4 运行开源 `Hunyuan3D-2` / `TripoSR`，统一质心与底面贴地 $z_{\min}=0$，基于带符号四面体体积法自动计算质量与惯性张量）。
   - **Stage 4：可微/由粗到精旋转优化器（DRO）与俯视空间对齐（TSA）**
     - 复合损失：$\mathcal{L}(\theta) = w_{\text{sil}}(1 - \text{IoU}) + w_{\text{edge}}\mathcal{L}_{\text{DT-Chamfer}} + w_{\text{shade}}\mathcal{L}_{\text{L1}}$
     - 两阶段求解：0°–360° 全局粗搜避免局部极小 + Nelder-Mead 连续精修。
     - 支撑层次关系检测（如水果位于粉色盘子内部而非被错推到盘外）+ 迭代碰撞消解 + 桌面边界约束。
   - **Stage 5：多引擎仿真导出与物理稳定性验证**
     - 一键导出 **GLB 2.0（多节点独立可交互）+ URDF + MuJoCo MJCF**。
     - 在 PyBullet / MuJoCo 中执行 240–500 步重力落桌仿真，检验无穿模、不倾倒、不悬空。

3. **实验结果与定量消融分析**
   - **真实桌面定性对比**：放入 `outputs/local_baseline/real_image_1..4/comparison_panel.png` 以及 Colab 跑完后的 `outputs/colab_runs/*/comparison_panel.png`（特别是 `real_image_2` 与 PPT 首页同款圆桌场景对比！）。
   - **三阶段消融对比表与柱状图**：直接插入 `outputs/ablation_summary.png` 与 `outputs/benchmark_report.json` 数据（`01_raw_init` → `02_dro_only` → `03_full_pipeline`）：
     - 视觉轮廓对齐 `Silhouette IoU (%)` 显著提升
     - 最大穿模深度 `Max Penetration (mm)` 降至 **0.00 mm**
     - 物理稳定率 `Stability Rate (%)` 提升至 **100%**
   - **DRO 能量曲线与收敛诊断图**：插入 `dro_convergence.png`，直观展示 360° 角度能量谷与连续优化收敛过程。
   - **跨路线对比（TabletopGen 单图 vs ShapeR 多视角）**：放入 Colab `02_ShapeR_MultiView_Colab.ipynb` 生成的 `VIS__*.jpg` 对比图，讨论单图便捷性与遮挡补全难点 vs 多视角真实尺度的互补优势。

4. **使用说明、成员分工与感想**
   - 直接引用 `lab/README.md` 和 `lab/docs/COLAB_GUIDE.md` 的一键复现命令。
   - 明确列出每位成员的分工（若为 1 人独立完成，则按模块列出工作量与开发日志）。

---

## 二、演示视频脚本建议（2~3 分钟，节奏紧凑吸睛）

| 时间段 | 画面内容 | 建议配音要点 |
| :--- | :--- | :--- |
| **0:00–0:25** | 封面 + PPT 同款真实圆桌照片与重建 3D 数字孪生左右分屏对比 | 介绍具身智能数字资产痛点与我们「零付费 API、开源全流程」的目标 |
| **0:25–0:55** | Colab 跑 GroundingDINO + SAM 分割掩码 + Depth Anything V2 深度图 + Hunyuan3D-2 单物体 3D 生成过程 | 展示如何从一张普通照片拆解出独立可交互的 3D 物体几何资产 |
| **0:55–1:30** | 展示 `dro_convergence.png` + `ablation_summary.png` + 消融前后对比（穿模/旋转错位 → 完美对齐零穿模） | 重点讲图形学核心算法：RANSAC 桌面平面拟合、DRO 旋转对齐与俯视防穿模求解 |
| **1:30–2:15** | 录屏本地 **Three.js 交互式 3D 查看器**（`viewer/index.html`）：切换 4 个真实桌面场景、旋转缩放、开启碰撞 AABB 框、点击单个物体查看 6DoF 位姿与支撑关系、展示 360° `turntable.gif` | 展示系统的实时交互性与实例级可操作性 |
| **2:15–2:45** | 展示导出的 URDF / MuJoCo XML 与 PyBullet/MuJoCo 物理落桌仿真稳定运行 + ShapeR 多视角对比收尾 | 总结成果、开源仓库地址与未来扩展（接入机械臂抓取策略训练） |
