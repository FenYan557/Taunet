# TauNet（τ 网）

把分子表示成**键为中心的内坐标图**、二面角 τ 为唯一可变态的分子性质模型。
本仓库是 τ 网的**独立全量版**：双图架构（键图 + 原子图 + 双向 cross-attention）
为默认形态，数据格式面向 PCQM4Mv2 全量（329 万分子）构建。

## 设计

- **键图（线图 L(G)）通道**：节点 = 化学键（键型嵌入 + 键长 RBF），attention
  偏置 = 键角 θ 的 Fourier 特征 + 线图 SPD（cap=8）+ 自环。τ 状态
  (cos τ, sin τ, is_rot) 写在可旋转键节点上。
- **原子图通道**：节点 = 原子（元素类嵌入，14 类词表），偏置 = 原子图 SPD
  （cache 构建期预算）+ 自环。每层与键图做**双向 cross-attention**，带
  键-原子关联偏置（键是否以该原子为端点）。
- **端点原子特征**：键节点加两端点元素嵌入（求和，端点顺序不变）。
- **闭环修正（可开关）**：R 轮 `encode → Δτ 头 → τ 加法`，Δτ 头 zero-init，
  每轮限幅 ±60°；τ 空间精确角度加法，不碰坐标。`rounds=0` = 纯表示臂。
- **两项损失**：|Δgap|（meV）+ λτ·|Δτ_cum − 真值|（rad，wrap）。
- **输入课程（uni811）**：0.8 DFT+高斯噪声(1.0Å) / 0.1 插值(q~U(0.4,0.6)，
  Kabsch 对齐) / 0.1 原始 RDKit；τ 与 Δτ 监督目标随采样后几何现场重算。
- **评测四臂**（同一 checkpoint 的判决矩阵）：A = rounds0/RDKit 输入，
  B = roundsR/RDKit（机制主臂），C = rounds0/DFT 输入（oracle），
  D = rounds0/τ 分子内 shuffle（τ 敏感度）；税回收率 = (B−A)/(C−A)。

数学背书：连通图的线图除 K₃ 外唯一确定原图（Whitney 定理）；绕可旋转键
刚体旋转只改变该中心二面角，所以闭环修正是 τ 空间逐键标量加法。

## 布局

```
taunet/
  config.py     模型/训练配置（dataclass，显式全部字段）
  geom.py       内坐标与 τ 空间运算（二面角、tau_add、Kabsch、课程、SPD-BFS）
  model.py      双图模型（BiasedAttention / CrossAttention / TauNet）
  data.py       cache 读取 + collate（新格式；兼容旧 demol cache + plans 目录）
  cacheio.py    cache 构建/合并（分片写入，面向 329 万全量）
  featurize.py  RDKit 分子 -> 特征（词表、键感知、quads 判定、RDKit 构象嵌入）
  loss.py       两项损失 + 四臂评测
scripts/
  build_cache.py  SDF/CSV -> cache（多进程分片，支持官方 pcqm4m-v2-train.sdf）
  train.py        DDP 训练（EMA / resume / config.json dump / 终判 rounds 扫描）
  eval_pcq.py     官方口径零样本评测（valid split 全量，gap MAE meV）
  smoke.py        合成数据端到端自测（无需 RDKit）
```

## Cache 格式（新格式，meta.json 为权威说明）

ragged npy 布局，每分子变长记录用 `*_offsets.npy`（int64, n+1）寻址：

| 数组 | 形状/类型 | 含义 |
| --- | --- | --- |
| atom_class | (ΣN,) int8 | 元素类（14 类词表，见 featurize.ATOM_VOCAB） |
| atom_offsets | (n+1,) | 原子寻址 |
| pos | (ΣN,3) f32 | 输入构象（RDKit ETKDGv3+MMFF） |
| pos_dft | (ΣN,3) f32 | DFT 平衡构象（无则全 0，meta.has_dft=false） |
| bond_pairs | (ΣM,2) int32 | 键（i<j，按 i*n+j 排序） |
| bond_class | (ΣM,) int8 | 1..4 = SINGLE/DOUBLE/TRIPLE/AROMATIC，0 = pad |
| bond_offsets | (n+1,) | 键寻址 |
| line_shared | (ΣM²,) int16 | 线图共享原子矩阵（-1 = 无） |
| spd_line | (ΣM²,) int16 | 线图 SPD（截断 cap） |
| spd_atom | (ΣN²,) int16 | 原子图 SPD（截断 cap，构建期预算） |
| quads | (ΣQ,4) int16 | 可旋转键四元组 (a,f,r,d)，判定见下 |
| *_offsets | | line/spd/quads 各有自己的 offsets |
| targets | (n,1) f32 | gap（eV） |
| split | (n,) int8 | 0=train 1=val 2=test |

**可旋转键（quad）判定**：非环、单键、两端都是重原子、两侧各有至少一个
重原子邻居；锚点取原子序号最小的重邻居；f/r 取向按原子序号 f<r。
刚体旋转不变性保证锚点选取只影响 τ 的符号约定，不影响 Δτ 监督（同一
quad 定义下两几何求差，符号约定自洽抵消）。

## 快速开始

```bash
# 冒烟（无需 RDKit，CPU 即可）
python scripts/smoke.py

# 全量 cache（服务器，48 workers，官方 SDF 9.1G + labels csv）
python scripts/build_cache.py \
    --sdf data/pcq/pcqm4m-v2-train.sdf \
    --labels-csv data/pcq/pcq_train_labels.csv \
    --out data/pcq_cache_full --workers 48 --shard-size 50000

# valid 集（SMILES + gap，无 DFT）
python scripts/build_cache.py \
    --csv data/pcq/valid_smiles.csv \
    --out data/pcq_cache_valid --workers 48

# 训练（4 卡 DDP，全量默认配置 d768×12L×8头 ffn×1 ≈ 172M）
torchrun --nproc_per_node=4 scripts/train.py \
    --cache data/pcq_cache_full \
    --out runs/full_dual12 --steps 100000 \
    --input-curriculum uni811

# 官方口径零样本评测
python scripts/eval_pcq.py --cache data/pcq_cache_valid \
    --ckpt runs/full_dual12/ema.pt --rounds 0
```

## 口径纪律

- 官方成绩 = valid split 全量、RDKit 现场构象（ETKDG+MMFF）、gap MAE meV。
  论文基准 60.3 meV（DeMol，PCQM4Mv2 337 万预训练零样本）。
- 四臂切片（cache 内 carve）只用于内部横比，不与官方口径混排。
- 每次训练 config.json 为配置唯一权威（显式全部字段，不写 preset 名）。
