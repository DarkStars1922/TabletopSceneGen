# 一张桌面，两套网格

[播放 60 秒短片](https://darkstars1922.github.io/TabletopSceneGen/?film=1) · [转动水壶线框](https://darkstars1922.github.io/TabletopSceneGen/?scene=4&explore=1&object=02_dark_water_bottle&wire=1) · [查看红苹果及其支撑物](https://darkstars1922.github.io/TabletopSceneGen/?scene=2&explore=1&object=03_red_apple&wire=1) · [减面方法](https://darkstars1922.github.io/TabletopSceneGen/?part=2&topic=2&scene=4#architecture)

**导出保留材质和几何细节，旋转搜索只需要快速比较各个方向的投影。** 同一张办公桌的九件物体，搜索用的三角面数比导出少 84.0%。水壶的两套网格在 24 个方位的平均轮廓 IoU 为 96.3%。

[实测面数](#搜索用多少三角面) · [轮廓对照](#减面后轮廓还剩多少) · [音乐和音效](#音乐和音效)

## 为什么保留两套网格

**00:00–00:06**　左侧是原照，右侧是重建的三维模型。扫描带显示红苹果表面的采样点和三角网格。镜头绕到背面，青苹果和柿子先后出现在不同位置。切到办公桌后，镜头由水壶特写拉远，同一机位从材质切到线框。灯光、景深和倒影用于展示几何与材质。

**00:06–00:12**　Hunyuan3D-2 的[贴图前处理](../../scripts/build_colab_notebooks.py#L557-L599)以[单件 14,000 面](../../scripts/build_colab_notebooks.py#L139)为目标。为了估计物体在原图中的朝向，[旋转搜索](../../src/run_pipeline.py#L472-L482)先每隔 15° 渲染一次，比较轮廓、边缘和颜色，再从损失最低的两个候选出发，用 Nelder–Mead 细化偏航角。

**00:12–00:24**　单件网格超过 3,500 面时，另建目标为 1,800 面的搜索代理。镜头放大的水壶体素边长 12.09 mm，内含 12 个顶点，关联 40 个三角面。[聚类内核](../../src/mesh_io.py#L444-L586)以面面积为权重，最小化代表点到各面所在平面的距离平方和，另加偏离顶点质心的二次惩罚。重映射索引后删除退化面和重复面。体素内的插值说明顶点对应关系，实际内核直接解线性方程。

在水壶肩部的第 871 号体素中，质心到这些平面的面积加权均方根距离为 **1.23 mm**，求解后的代表点为 **0.36 mm**。这是单个体素的局部几何量。

<details>
<summary>展开：为什么不直接取顶点质心？</summary>

质心只反映顶点分布。壶肩有转折，邻接面的法线方向不同，把各个点直接拉到质心，可能把棱线也拉偏。这里让每个三角面在体素内贡献一次平面约束，用面积加权，使代表点尽量靠近这些面所在的平面。

$$
E(x)=\sum_i w_i(n_i^\top x+d_i)^2+\lambda\lVert x-\mu\rVert^2
$$

$n_i$ 是单位法向量，$d_i$ 是平面偏置，$w_i$ 取三角形面积的两倍，$\mu$ 是顶点质心。令 $A=\sum_i w_i n_i n_i^\top$，$\lambda=\max(0.025\,\mathrm{tr}(A),10^{-9})$。对 $E$ 求导并令其为零，只需解一个三元线性方程组：

$$
(A+\lambda I)x=-\sum_i w_i d_i n_i+\lambda\mu
$$

近似共面的区域对切向位置约束很弱，质心正则项可稳定求解。若行列式过小或解落在放宽的局部包围盒外，代码回退到质心。片中这个体素使用了求解结果。

</details>

## 搜索用多少三角面

**00:24–00:28**　对[已发布的办公桌资产](../../outputs/colab_vlm_refined/real_image_4/scene_layout.json)逐件重跑 [simplify_mesh_quadric_grid](../../src/mesh_io.py#L587)。1,800 是近似目标，实际值由体素分组和去重结果决定。收纳柜没有超过阈值，保留原网格。

| 实例 | 导出三角面 | 搜索三角面 |
|---|---:|---:|
| 鼠标 | 14,000 | 1,872 |
| 键盘 | 14,000 | 1,421 |
| 水壶 | 14,000 | 1,983 |
| 显示器 | 14,000 | 1,830 |
| 纸巾盒 | 14,000 | 2,172 |
| 三层收纳柜 | 2,976 | 2,976 |
| 阔叶盆栽 | 14,272 | 2,264 |
| 香蕉 | 14,000 | 1,784 |
| 小盆栽 | 11,416 | 1,683 |
| **总计** | **112,664** | **17,985** |

桌体的 632 面保持不变，不计入上表。**84.0%** 是此例九件物体的三角面数降幅；未测运行时间。带材质的导出模型仍保留原来的细节。

**水壶为何得到 1,983 面，而非 1,800 面？** 两次尝试各从原网格开始，改变体素大小。移除退化面后，两次分别得到 4,494 和 2,100 面。选取更接近目标的 2,100 面，按顶点索引去掉 117 个重复面，最终保留 1,983 面。

## 减面后轮廓还剩多少

**00:28–00:34**　以水壶为例，导出网格和搜索网格用同一仰角（33.69°）分别[渲染](../../src/rotation_optimizer.py#L142-L174)。在 0° 至 345° 间每隔 15° 取一对归一化的 72 × 72 遮罩，计算交集像素数除以并集像素数。米白表示重合，橘红表示差异。

24 个方向的平均轮廓 IoU 为 **96.3%**。最低值出现在 270°：1487 / 1660 ≈ **89.6%**。比较的两边都是模型，衡量的是减面后的轮廓一致性。实际 [DRO 对齐损失](../../src/rotation_optimizer.py#L104-L139)另有原图参照与边缘、颜色项。

<details>
<summary>展开：水壶的 24 对遮罩与像素计数</summary>

先逐个方向计算 IoU，再取 24 个比值的算术平均。表中百分数四舍五入到小数点后一位。

| 偏航角 | 交集 / 像素 | 并集 / 像素 | IoU |
|---:|---:|---:|---:|
| 0° | 1517 | 1664 | 91.2% |
| 15° | 1512 | 1663 | 90.9% |
| 30° | 1507 | 1654 | 91.1% |
| 45° | 1583 | 1590 | 99.6% |
| 60° | 1525 | 1541 | 99.0% |
| 75° | 1519 | 1545 | 98.3% |
| 90° | 1541 | 1549 | 99.5% |
| 105° | 1519 | 1540 | 98.6% |
| 120° | 1529 | 1556 | 98.3% |
| 135° | 1576 | 1590 | 99.1% |
| 150° | 1578 | 1591 | 99.2% |
| 165° | 1516 | 1668 | 90.9% |
| 180° | 1527 | 1673 | 91.3% |
| 195° | 1522 | 1654 | 92.0% |
| 210° | 1582 | 1594 | 99.2% |
| 225° | 1571 | 1576 | 99.7% |
| 240° | 1530 | 1552 | 98.6% |
| 255° | 1525 | 1552 | 98.3% |
| 270° | 1487 | 1660 | 89.6% |
| 285° | 1533 | 1548 | 99.0% |
| 300° | 1541 | 1562 | 98.7% |
| 315° | 1587 | 1597 | 99.4% |
| 330° | 1510 | 1662 | 90.9% |
| 345° | 1583 | 1609 | 98.4% |

</details>

## 从尺度校正到刚体落桌

**00:34–00:51**　水壶模型高度由 1.82 m 调整至 0.23 m。四个场景精修后共 27 件物体。[解析静态审计](../../outputs/final_project_summary.json)中，四组穿透对数由 0、0、2、18 变为 0、0、0、0，平均由 5 变为 0。精修包括尺度调整、剔除离群实例与布局求解。果盘分解演示支撑层级。

**00:51–01:00**　单独载入[圆桌 MJCF](../../outputs/colab_vlm_refined/real_image_2/simulation/scene_mujoco.xml)，设置红苹果的起始位姿、线速度和角速度，在 MuJoCo 3.17.0 中仿真，用 0.2 倍速回放。苹果质量为 185 g，橘红线框是碰撞盒。扫码可直接查看原场景。

照片来自 [D-Robotics-AI-Lab / TabletopGen](https://github.com/D-Robotics-AI-Lab/TabletopGen) 收录的真实桌面图片。三维模型、布局与仿真文件来自本项目。

## 音乐和音效

这支 60 秒的短片只使用下列已发表的配乐和录音。转载时，请把以下音乐署名连同原曲和许可链接放进视频简介：

> “Cold Funk” — Kevin MacLeod (incompetech.com). [Original track](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1100499) · Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Excerpts edited, mixed with location sounds and synchronized to picture for TabletopSceneGen.

[作者提供的 MP3](https://incompetech.com/music/royalty-free/mp3-royaltyfree/Cold%20Funk.mp3)（ISRC USUAN1100499）。未变速，按原曲 112 BPM 剪为 28 小节，保留原曲收尾。CC BY 4.0 允许免费商用及改编，须保留署名、许可和修改说明。

### 录音

均为 Freesound 作者以 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) 发布的素材，可免费商用。使用各素材页提供的高质量 MP3 版本，剪取单个动作，调整音量、淡入淡出及声像。

| 片中动作 | 原录音 | 作者 |
|---|---|---|
| 单张照片定格 | [CameraShutter.wav](https://freesound.org/people/Tony01726/sounds/362817/) | Tony01726 |
| 浅盘就位 | [Ceramic Plate Set Down.wav](https://freesound.org/people/bbrocer/sounds/382643/) | bbrocer |
| 相机推进和转场 | [Woosh (stick swung in the air)](https://freesound.org/people/Dalesome/sounds/352719/) | Dalesome |
| 线框扫过 | [Swoosh Metal Rod Swing Sound made with Bamboo Stick](https://freesound.org/people/qubodup/sounds/60006/) | qubodup |
| 顶点合并和视角选择 | [Click.wav](https://freesound.org/people/Lashim/sounds/584294/) | Lashim |
| 图版切换 | [Page Turn (1)](https://freesound.org/people/OwlStorm/sounds/151220/) | OwlStorm |
| 苹果触盘和落桌 | [apple falling.wav](https://freesound.org/people/bruno.auzet/sounds/706431/) | bruno.auzet |
| 桌面敲击 | [Generic Soft Wood/Floor Hits](https://freesound.org/people/SirBagel/sounds/732813/) | SirBagel |

音频核对日期：2026-12-22。上述许可仅针对声音。录音是按画面动作剪入的音效，不是物理引擎输出的声音。
