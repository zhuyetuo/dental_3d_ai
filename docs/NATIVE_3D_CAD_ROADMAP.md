# 原生 3D 条件牙冠生成（Constrained Freeform 3D CAD）三分支设计方案

> **背景**：牙冠生成本质上是**带硬装配约束的自由曲面 3D CAD**（颈缘密合 `0.03–0.05 mm`、壁厚 `≥ 0.5 mm`、邻接 `-0.03~+0.02 mm`、咬合间隙 `~0.30 mm`、100% 水密零翻边）。  
> 经过前序实验（纯 SDF 从头直出 `sdf_crown_128` 抹平窝沟且颈缘易长裙边，不上线；`voxel_crown_multi` 128³ 逐点精修在全后牙位显著优于 2D `radial_diffusion`），后续冲击 `< 0.20 mm` 真实病例剖面误差的原生 3D 架构划分为以下 **3 条独立实验分支**，全部保持与现有 `volumetric.py` 物理约束重建引擎解耦对接。

---

## 分支总览对比

| 分支 | 模块路径 | 核心架构 | 解决的核心痛点 | 预期 4090 训练耗时 | 推荐优先级 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **分支 A**：`VoxelCrown v2` | `ml/dental_ai/generation/voxel_crown_v2.py` | 128³ ResUNet + **Bottleneck 3D Self-Attention** + **FDI FiLM 牙位条件** + **连续截断 EDT 输入** + 逐点精修 | 局部卷积感受野受限、多牙位特征混杂、0/1 体素丢失亚体素距离 | ~40–60 min（热启动/精调） | **P0（最务实、立刻验证）** |
| **分支 B**：`VecSet VAE + 条件 DiT` | `ml/dental_ai/generation/vecset_dit.py` | Stage 1 **Perceiver 3D Shape VAE**（256×32 潜变量）+ Stage 2 **条件 Rectified Flow DiT**（12 步欧拉积分） | 学习真实技师牙冠流形先验，抗异常预备体、保持锐利解剖窝沟 | Stage 1 ~45 min + Stage 2 ~60 min | **P1（冲击天花板）** |
| **分支 C**：`Neural FFD` | `ml/dental_ai/generation/neural_ffd.py` | **标准技师模板库 + 3D 自由变形场（12³ 控制网格 + 逐点残差）** + 可微物理约束损失 | 100% 干净流形拓扑、保留技师尖峰、天然支持医生交互拖拽微调 | ~30 min | **P1（最像商用 3D CAD）** |

---

## 分支 A：`VoxelCrown v2`（稀疏体素 + 3D Attention + FDI 条件）

### 设计要点
1. **连续距离场输入（3 通道 EDT）**：
   - 将 `prep`、`neighbors`、`antagonist` 从二值 0/1 体素升级为连续截断欧氏距离场（`0..5 mm` 归一化至 `0..1`），保留亚体素邻接与咬合距离信息。
2. **FDI 牙位 FiLM 条件调制**：
   - 将目标牙号映射为规范牙位类别（右/左镜像统一到 8 类：`1..8` 上颌 + `1..8` 下颌 = 16 类），通过 `Embedding(16, 128)` 生成每层解码器的 `(scale, shift)` FiLM 参数，明确区分前磨牙（45/15）与磨牙（46/16）的解剖先验。
3. **Bottleneck 3D Multi-Head Self-Attention**：
   - 在 `8³ = 512` token 的瓶颈层加入 2 层 Transformer Block（4 heads + 3D 可学习位置编码），让网络全局同步感知近中邻牙、远中邻牙与对颌咬合尖的相对几何关系。
4. **复用并增强逐点精修头**：
   - 保留 `voxel_crown.py` 已验证有效的 `refine_points`（预测表面体素亚体素偏移 + 法向）与 `occl_w=2.0` 咬合面加权 Chamfer 损失。

### 运行命令（GPU 空闲后执行）
```bash
bash scripts/gpu/prep_tools/train_branch_a_voxv2.sh
```

---

## 分支 B：`VecSet 3D VAE + 条件 Rectified Flow DiT`（原生 3D 潜空间生成）

### 设计要点（借鉴 Hunyuan3D-2 / 3DShape2VecSet / Dora）
1. **Stage 1 — `CrownVecSetVAE`**：
   - **编码器**：用 256 个可学习查询 token（Perceiver Cross-Attention）对 4,096 个牙冠表面点+法线做压缩，再经 4 层 Self-Attention 输出 `(B, 256, 32)` 高斯潜变量（KL 权重 `1e-4`）。
   - **解码器**：给定任意 3D 查询点坐标 `q ∈ [-10, 10]³ mm`，经 Fourier 位置编码后对 256 个潜变量做 Cross-Attention，预测连续占有率/SDF。
2. **Stage 2 — `CrownCondDiT`（条件 3D 流匹配）**：
   - **条件编码器**：将 `prep`（1024 点）、`neighbors`（1024 点）、`antagonist`（1024 点）分别带类型标记编码为 128 个条件 tokens + FDI 牙位嵌入。
   - **主干**：6 层 DiT Block（AdaLN-Zero 时间步调制 + Cross-Attention 注入口腔条件），训练 Rectified Flow 速度场 `v = z_1 - z_0`。
   - **推理**：12 步欧拉积分（< 0.3 秒）采样出牙冠潜变量 `z_1`，解码为连续隐式场并接入现有 `volumetric.py` 保证颈缘、厚度、邻接与 0 翻边可打印。

### 运行命令（GPU 空闲后执行）
```bash
bash scripts/gpu/prep_tools/train_branch_b_vecset.sh
```

---

## 分支 C：`Neural FFD`（技师模板 + 神经 3D 自由变形场）

### 设计要点（商用 3D CAD 交互友好路线）
1. **固定干净拓扑模板**：按 FDI 选取标准技师牙冠网格 `V_0 (N, 3)`（天然具备完整尖峰、中央窝与边缘嵴）。
2. **粗-细两级 3D 变形预测**：
   - **上下文编码器**：PointNet++ / 轻量 Transformer 编码 `prep + neighbors + antagonist`（带通道类型）+ 模板初始特征。
   - **粗形变（3D FFD 控制网格）**：预测 `12×12×12×3` 的三维三线性控制网格位移场，保证整颗牙冠平滑、无自相交地贴合缺隙、邻接与对颌高度。
   - **细形变（逐顶点残差）**：结合局部三线性采样特征预测 `±0.5 mm` 精细顶点位移，微调咬合接触点与边缘嵴。
3. **可微物理约束损失**：
   - `L_chamfer`（贴近真值技师冠）+ `L_normal`（保尖峰窝沟法向）+ `L_lap`（保模板平滑拓扑、防折叠）+ `L_occl`（惩罚穿入对颌 `< 0.30 mm`）。

### 运行命令（GPU 空闲后执行）
```bash
bash scripts/gpu/prep_tools/train_branch_c_ffd.sh
```

---

## 统一评测标准（所有分支一视同仁，达标才上线）
1. **30 例真实 CrownFusion 病例（`eval_real_crown.py`）**：
   - 轮廓 IoU（基线 `0.93`）、36 刀剖面误差（基线 `0.220 mm`）、咬合细节相关（基线 `0.82`）、可打印率（目标 `30/30`）。
2. **全颌 46 / 45 / 16 三轴 2D 剖面（`slice_eval.py`）**：
   - XYZ 三轴剖面均值、牙尖高度差 `ΔZ_cusp`、邻接间隙/压进、0 翻边、最小厚度 `≥ 0.5 mm`。
3. **严格数据防泄漏**：训练一律带 `--exclude data/vox_lists/exclude_train.txt`。
