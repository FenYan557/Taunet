# DeMol 复现与 迁移实验记录

> 时间：2026-11-17 ~ 2026-11-26
环境：A100 服务器（4 卡，40GB/卡），仓库 `~/yangsensen/chem-lora/demol_qm9`
本地开发副本：`E:\deeplearn\创新创业\Chem-dbscan\demol_qm9`

## 0. 研究问题

**核心问题：QM9 预训练的 DeMol，加 LoRA 微调，能在 PCQM4Mv2 上追到什么程度？**

对照锚点是 DeMol 论文（Liu et al., ICLR 2026）Table 1：DeMol 在 PCQ 上从零预训练后**零样本** valid MAE = **60.3 meV**。

我们的路线不同：

- 论文：PCQM4Mv2（约 330 万分子）上直接预训练，再零样本/微调
- 我们：QM9（13.4 万小分子）预训练，再在 PCQ 14 万聚类子集上 **LoRA 低成本微调**

动机：QM9 预训练只要 33 分钟（4 卡），PCQ 全量预训练是超大开销。如果 QM9 + LoRA 能接近论文数字，说明"小数据集预训练 + 参数高效迁移"对 3D 分子模型是可行的低成本路线。

## 1. 数据链路

### 1.1 聚类子集（上游：Chem-dbscan 项目）

- 从 PCQM4Mv2 train（约 330 万 SMILES）用 ChemBERTa2 嵌入 + 聚类抽样，抽出 **140,000 条代表性子集**
- 名单文件：`subsets/train_only_140k/chemberta2_train_subset_140k.csv`（列：SMILES、y=gap eV）
- 注意：该 csv 的 idx 口径与官方不一致，**后续一律按 SMILES 匹配**

### 1.2 3D 坐标抽取（train）

- 官方 `pcqm4m-v2-train.sdf`（约 1.5GB，含 DFT 优化构象，从 HF 镜像下载）
- 脚本 `scripts/extract_pcq_subset_sdf.py`：流式扫 SDF，按 canonical SMILES 命中名单
- 结果：命中 **132,409 / 140,000**（约 5% 因 SDF 键感知与 SMILES 图不一致而损耗，预期内）
- 产物：`data/pcq/train_subset_140k.jsonl.gz`（43 MB）

### 1.3 验证集（valid）

- 官方没有给 valid 的 DFT 构象；从 HF `validation.parquet` 拿 73,545 条（idx/smiles/homolumogap）
- 脚本 `scripts/gen_pcq_valid_conformers.py`：RDKit ETKDGv3 + MMFF 生成 3D 构象（多进程）
- 结果：**73,257 条**（少量生成失败跳过）
- **口径提醒**：我们的 valid 是 RDKit 构象，与论文用的构象来源不同，数字只能近似对比

### 1.4 缓存

- `scripts/preprocess_pcq.py` 把 jsonl 特征化为张量缓存
- 产物：`data/pcq_cache_v2`（train 132,409 + val 73,257，target 只有 gap 一个，单位 eV）
- 元素覆盖：H B C N O F Si P S Cl Ge As Br Se I（14 种）。Ge/As 超出 QM9 词表，走 OTHER 兜底，**不扩词表**

## 2. 阶段一：QM9 预训练（完成）【多任务 prop 头：targets=all，12 性质】

配置：paper 预设（12 层 / 768 维 / 128 头维 / 8 注意力头），180.7M 参数。4 卡 DDP，单卡 batch 256（全局 1024），bf16，lr 2e-4（warmup 500 步 + 线性衰减），共 50,000 步。四任务联合：12 属性回归（标准化 MAE）+ 掩码原子预测（CE）+ 坐标恢复（MSE）+ 键预测（BCE）。

| 指标 | 数值 |
| --- | --- |
| 训练时长 | 32.8 min（50,000 步，约 20 s/50 步） |
| 最终 val loss | 0.0330 |
| test 总 loss | 0.0324 |
| test gap MAE | 44.2 meV |
| test homo / lumo MAE | 32.3 / 31.5 meV |
| test mu / alpha MAE | 0.078 D / 0.105 Bohr^3 |
| 坐标恢复 RMSE | 0.028 A |

产物：`runs/pretrain_paper/`（best.pt = step 47000，last.pt = 50000 步，ema_model.pt，standardizer.json）。

## 3. 阶段二：零样本迁移 QM9 -> PCQ（完成）

不训练，直接拿 QM9 预训练模型在 PCQ valid 上预测 gap（词表降级：未见元素 -> OTHER）。

| 模型 | PCQ valid gap MAE |
| --- | --- |
| 平凡基线（预测训练集均值） | 961 meV |
| **QM9 预训练，零样本** | **583 meV** |

结论：零样本显著优于平凡基线（583 < 961），说明 QM9 预训练学到的表征里**确实有可迁移到 PCQ 的信号**；但离论文 PCQ 预训练的 60.3 meV 还差近 10 倍，需要微调。

脚本：`scripts/eval_pcq_zeroshot.py`

## 4. 阶段三：LoRA 微调（r1/r2 完成）

LoRA 配置：r=8，alpha=16，注入全部注意力的 q/k/v/o 投影 + FFN 的 fc1/fc2。骨干全冻结，只训练 LoRA adapter + 属性头 + 词嵌入（mask_token 冻结，否则 DDP 报 unused parameter）。

| 实验 | 步数 | 验证策略 | train MAE | val MAE | 结论 |
| --- | --- | --- | --- | --- | --- |
| r1 | 20,000 | 无中途验证 | 21.0 meV | 187.1 meV | train/val 差 9 倍，明显过拟合 |
| r2 | 6,000 | eval_every=250 + best.pt | - | 196.8 meV | 早停+选优没救回来，上限就到这 |

关键观察：

- train 上 LoRA 能压到 21 meV，说明容量足够；val 卡在约 0.19 eV，是**泛化瓶颈**而不是优化瓶颈
- train 用 DFT 构象、valid 用 RDKit 构象，存在构象域偏移，会抬高 val 数字（这是与论文口径的额外差距）
- 训练日志里的 `val loss=0.086` 是标准化 MSE，**不是 eV MAE**，不能当 MAE 读

脚本：`scripts/run_pcq_finetune.py`（训练）、`scripts/eval_pcq_lora.py`（评估，自动重建 LoRA 结构并优先用 EMA 权重）。

## 5. 与论文及基线的对比

PCQM4Mv2 valid gap MAE（单位 meV，越低越好）：

| 模型 | MAE (meV) | 备注 |
| --- | --- | --- |
| MLP-Fingerprint | 173.5 | 论文 Table 1 |
| GCN | 137.9 | 论文 Table 1 |
| GIN | 119.5 | 论文 Table 1 |
| GIN-VN | 108.3 | 论文 Table 1 |
| DeeperGCN-VN | 102.1 | 论文 Table 1 |
| TokenGT | 91.0 | 论文 Table 1 |
| Graphormer | 86.4 | 论文 Table 1 |
| GEM-2 | 79.3 | 论文 Table 1 |
| GPS++ | 77.8 | 论文 Table 1 |
| Transformer-M | 77.2 | 论文 Table 1 |
| Unimol+ | 69.3 | 论文 Table 1 |
| TGT-At | 67.1 | 论文 Table 1 |
| **DeMol（PCQ 预训练，零样本）** | **60.3** | 论文 Table 1，锚点 |
| **QM9-pre + LoRA，RDKit 对齐（我们）** | **154.2** | 第 11 节，训练/推理构象对齐 |
| QM9-pre + LoRA，DFT 训练（我们） | 187.1 | r1，val=RDKit 构象 |
| QM9 零样本（我们） | 583 | 不训练直接测 |
| 平凡基线（预测均值） | 961 |  |

口径提醒：

- 论文的 60.3 是 PCQ 预训练后的零样本；我们是 QM9 预训练 + LoRA 微调，路线不同
- 我们的 valid 是 RDKit 构象，论文未披露 valid 3D 坐标来源，存在口径差
- 我们的 LoRA 只用 14 万子集（约 PCQ train 的 4%），参数量也远小于全量微调

## 6. 进行中的 4 卡对照实验

单卡单实验，6000 步，`pcq_cache_v2`，都在查"泛化瓶颈能不能被撬动"：

| GPU | 实验 | 假设 |
| --- | --- | --- |
| 0 | r8 + `--freeze-embeddings`（exp_r8_fzemb） | 冻结词嵌入，看新元素行是否拖累泛化 |
| 1 | r4（exp_r4） | 更小的 rank，减少过拟合 |
| 2 | r8 + weight_decay 0.1（exp_r8_wd） | 加正则压过拟合 |
| 3 | 全量微调 `--no-lora` batch128（exp_full） | 对照：全量微调的 val 上限在哪 |

<!--editor-kit-table-meta=%7B%22version%22%3A1%2C%22cells%22%3A%5B%7B%22row%22%3A1%2C%22col%22%3A1%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22r8%20%2B%20%22%7D%2C%7B%22insert%22%3A%22--freeze-embeddings%22%2C%22attributes%22%3A%7B%22inlineCode%22%3A%22true%22%7D%7D%2C%7B%22insert%22%3A%22%EF%BC%88exp_r8_fzemb%EF%BC%89%5Cn%22%7D%5D%7D%2C%7B%22row%22%3A4%2C%22col%22%3A1%2C%22ops%22%3A%5B%7B%22insert%22%3A%22*%22%2C%22attributes%22%3A%7B%22lmkr%22%3A%221%22%7D%7D%2C%7B%22insert%22%3A%22%E5%85%A8%E9%87%8F%E5%BE%AE%E8%B0%83%20%22%7D%2C%7B%22insert%22%3A%22--no-lora%22%2C%22attributes%22%3A%7B%22inlineCode%22%3A%22true%22%7D%7D%2C%7B%22insert%22%3A%22%20batch128%EF%BC%88exp_full%EF%BC%89%5Cn%22%7D%5D%7D%5D%7D-->

跑完后对比 4 个最终 val MAE，判断瓶颈在嵌入、rank、正则还是 LoRA 本身。

## 7. 过程中修掉的坑

代码/环境层面：

- `chem.py` 键级判定：`BOND_ORDER_BANDS` 按 cutoff 升序循环导致后面的赋值覆盖前面，所有键都被判成芳香键；改为降序
- EMA 设备不匹配：DDP 下 shadow 在 CPU、参数在 GPU，`update` 报 device 错误
- LoRA + DDP：mask_token 参与 forward 但无梯度，需冻结或开 `find_unused_parameters`
- 词表扩展：append-only 扩到 14 类，OTHER 固定索引 5；未知元素不写 "X" 喂 RDKit，退回几何后端
- `qm9.py` collate 的 targets 宽度原来写死 12，改为按实际 target 数
- `run_finetune.py` 的 `load_pretrained_weights` 支持嵌入前缀复制，兼容旧检查点

运维层面：

- torchrun 自装 SIGHUP 处理器，`nohup` 挡不住断线，训练一律用 `tmux`
- `--set-train` 每个键值对要重复写（`--set-train a=1 --set-train b=2`），不能塞一个里
- 本地到 A100 的 scp 不能用 `E:\...` 绝对路径（盘符冒号被当主机名），先 `cd` 再用 `.\`
- HF 下载常卡 16%，改用 hf-mirror 或本地中转
- 服务器上 venv 无 pandas，parquet 在本地转好再上传

## 8. 后续方向
1. **分行嵌入**：旧 6 行（QM9 元素）冻结，新元素行按同族初始化（S<-O、Cl<-F、P<-N、Si<-C）后单独训练
2. **模块级 LoRA 消融**：只开原子通道 / 只开键通道 / 只开注意力 / 只开 FFN，看哪个模块对迁移最关键
3. **聚类子集 vs 随机子集**：同样的 LoRA 设置，对比聚类抽样和随机抽样的迁移效果，验证聚类子集的价值
4. **论文定位**：不主打"LoRA 本身"（工程上已知），主打"用 LoRA 作探针，量化小分子预训练表示向大分子迁移的可行性与瓶颈"

## **迁移考虑因素**

**现有事实**

| **条件** | **train（DFT 构象）** | **valid（RDKit 构象）** |
| --- | --- | --- |
| QM9 零样本 | 538 meV | 583 meV |
| LoRA r1 后 | 21 meV | 187 meV |
| 论文 PCQ 预训练零样本 | — | 60.3 meV |

另外：子集分子中位 30 原子、99 分位 45、max 53；QM9 最大 29、平均 18。稀有元素占 ~1% 原子。LoRA train 拟合到 21 meV，容量和优化都不是问题。

**候选因素逐个盘**

**1. 构象偏移（DFT vs RDKit）——嫌疑：中**

零样本时它只值 45 meV（538 vs 583），这是同模型同分子分布下最直接的构象贡献测量。但注意 LoRA 可能放大它：微调时 14 万条全是 DFT 构象，模型有动机把"DFT 风格的几何"学进预测先验，越拟合 train 越依赖这种风格，到 RDKit 构象上就系统性偏。train 21 vs valid 187 的 9 倍差距里，构象很可能占一块，但不是全部——因为论文的 valid 大概率也是 RDKit 构象（官方不发，论文没披露来源），人家能到 60.3，说明这个构象上限至少在 60 以下。

**2. 分子大小外推——嫌疑：高**

这是最硬的结构性问题。QM9 预训练时模型见过的最大分子是 29 原子，而 PCQ 子集一半的分子比这个大。更要命的是 SPD 编码：QM9 里最短路径最多 8~10 跳，PCQ 大分子里能到 15+，离散的 SPD 嵌入表对没见过的距离只能外推或截断。注意力模式同理——大分子里长程相互作用（分子内氢键、折叠）在 QM9 里根本不存在。这类"表示空间先天没有"的东西，LoRA 的低秩修正很难补出来。

**3. 化学空间覆盖——嫌疑：低到中**

稀有元素只占 1% 原子，撑不起 100+ meV 的差距。但含 S/P 的局部化学环境（磺酰基、磷酸酯）对 gap 有系统性影响，QM9 完全没见过，这部分是真实的盲区，只是量级不大。

**4. 数据量——嫌疑：低**

14 万把 train 压到 21 meV，说明对"拟合见过的分子"是够的。问题从来不在拟合，在泛化。再加数据主要改善的是覆盖，不是优化。

**5. 预训练基础——嫌疑：高，且是根因**

把 2 和 3 合起来看：QM9 预训练的表示空间先天缺少大分子几何和杂原子化学。论文 60.3 的前提是预训练时就见过了 PCQ 的全部分子类型。LoRA 再省参数，也只能在已有表示空间的附近挪动，跳不出 QM9 划的圈。

**判断：**

187 meV 大致可以拆成：构象偏移贡献几十 meV（可缓解），大小外推 + 表示空间缺口贡献大头（难缓解），杂原子贡献小头。这个拆法对不对，一个零成本实验就能验证大半：**把现有 valid 的逐分子预测按大小分桶**——如果 ≤29 原子的分子 MAE 明显低于 >38 的，大小外推主因就坐实了；如果各桶都差不多差，那问题在更系统性的地方（构象/化学偏移）。

另外一个值得想清楚的点：如果最后结论真是"QM9 表示空间先天不足"，这不叫失败，这本身就是论文的核心发现——**3D 分子预训练里，数据域覆盖的优先级高于参数高效微调**。配上 ChemBERTa2 聚类 vs QM9-DeMol 嵌入聚类的子集对照，故事是完整的。

（2026-11-20 更新：构象偏移的嫌疑被第 10 节的 holdout 消融直接实锤，从"中"上调为"高"——187 meV 里约一半是构象来源造成的，不是分子新颖性。）

## 9. 子集选择对照：ChemBERTa2 vs 随机 vs 陌生（11-19 晚，完成）

背景：用 QM9 预训练模型的图表示（[atom_mean, atom_sum, bond_mean, bond_sum] 4×768 维）做嵌入空间分析。关键口径教训：**sum 段被分子大小主导，必须 drop-sum + L2 归一化**（用 mean 段），修正后距离与原子数的相关性 r=-0.111，口径干净。

嵌入距离事实（修正口径后）：

- PCQ 子集 → QM9 的最近邻距离 p50 = **0.509**，QM9 内部同类距离 p50 = 0.206——PCQ 对 QM9 系统性陌生约 2.5 倍
- 全量 PCQ train（337.5 万）已提取 embedding（17 个分片），k=2000 质心聚类 + 全量归类完成

三个子集同预算对照（都是 6000 步、eval_every=250、global batch 512、lr 曲线一致、同一个 QM9 预训练起点）：

| 子集 | 构成方式 | val MAE |
| --- | --- | --- |
| ChemBERTa2 聚类 | 上游项目的嵌入聚类代表抽样 | **196.8 meV** |
| 随机 | 从 train 补集随机抽 | 203.3 meV |
| 陌生（缺口） | 删掉与 QM9 距离 ≤0.354 的熟悉质心簇，专挑"陌生"分子 | 213.5 meV |

结论：

- **ChemBERTa2 > 随机 > 陌生**。专门挑陌生分子反而最差——陌生子集的 gap 分布更窄（5.35±0.93 eV vs 随机 5.70±1.17），覆盖度受损
- 子集策略是**二阶效应（±13%）**，一阶决定因素还是预训练表示本身
- 一个"桥接"子集（挑与 QM9 距离适中的熟悉簇，482 簇）已抽取备用，用于验证"熟悉→陌生渐进"策略

产物：`runs/emb/`（embedding、质心、归类、gap_rank.json）、`runs/pcq_lora_gap`、`runs/pcq_lora_random`。

## 10. 构象消融：同一批分子，DFT vs RDKit（11-20，完成）

**实验设计**：从 PCQ train 补集中随机抽 73,000 个**不在 LoRA 训练子集里**的分子（holdout），同一批分子分别用 DFT 构象（官方 SDF 抽取）和 RDKit 构象（ETKDGv3+MMFF，与 valid 同口径）特征化，用**同一个 LoRA 模型**（r1，20k 步，DFT 构象训练）评测。与 valid 唯一不同的是分子没见过，与 train 唯一不同的是构象来源——两个维度被干净分离。

| 评测集 | 构象 | MAE |
| --- | --- | --- |
| train 子集（见过的分子） | DFT | 21.0 meV |
| **holdout（没见过的分子）** | **DFT** | **87.4 meV** |
| **holdout（同一批分子）** | **RDKit** | **177.3 meV** |
| 官方 valid | RDKit | 187.1 meV |

三个硬结论：

1. **没有过拟合子集**：没见过的分子 + DFT 构象能到 87.4 meV，泛化能力真实存在
2. **构象来源是单项最大损失**：同批分子换 RDKit 构象直接 +90 meV（87.4→177.3）。valid 的 187 meV ≈ 87（分子新颖性）+ 90（构象偏移）+ 10（其余）
3. **valid 并不比 holdout 难**（177 vs 187 接近），评测口径自洽

对研究方向的直接指导：构象质量是最大杠杆。两条合规路线（官方规则：推理只能用 SMILES 自己生成 3D，不准用未发布的 DFT 构象）：

- **构象对齐**：训练也用 RDKit 构象，让模型习惯推理分布（见第 11 节）
- **构象精修**：训练 RDKit→DFT 的构象翻译模型（Uni-Mol+ 路线，他们有 leaderboard 先例，合规）。理论上限：精修完美则 valid 能到 ~90-100 meV

产物：`data/pcq/holdout_smiles.csv`、`holdout_rdkit/dft_common.jsonl.gz`、`data/pcq_cache_holdout_{rdkit,dft}`、日志 `runs/holdout_ablation.log`。

## 11. RDKit 构象对齐 LoRA（11-20，完成，早停于 step ~15950）

**假设**：如果"训练-推理构象一致"比"构象本身精确"更重要，那么训练也改用 RDKit 构象后，valid MAE 应明显下降。

设置：与 r1/r2 只差**训练构象来源**一个变量——同 132,409 分子、同 LoRA（r8/a16）、同 QM9 预训练起点，训练输入从 DFT 构象换成 RDKit 构象（`data/pcq_cache_rdkit`：train=RDKit 子集 132,383 + val=RDKit valid 73,257）。batch 128×4 卡，20,000 步计划，eval_every=500，step ~15950 早停（已收敛，无损失）。

val MAE 轨迹（全量 73,257 valid，EMA 权重）：

| step | 500 | 1500 | 3000 | 3500 | 5000 | 10500 | 15000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MAE (eV) | 0.957 | 0.331 | 0.184 | 0.174 | 0.161 | 0.154 | 0.153 |

**最终结果：best.pt（~step 10500）全量 valid MAE = 154.2 meV**（平凡基线 960.9 meV）。

结论：

1. **3500 步（0.174）就已超过所有 DFT 训练基线**（r1 187.1 / r2 196.8），最终 154.2 meV，比纯 DFT 训练提升约 18%
2. 构象**分布对齐**的免费红利约 33 meV，已吃干净；剩余 154 vs 87（holdout-DFT 上限）是输入信息差——RDKit 构象本身缺几何精度，训练侧无解，只能靠混合构象或构象精修从输入侧改善
3. 三方对照前两方齐了：纯 DFT 187.1 → **纯 RDKit 154.2** → 混合构象（进行中，见第 12 节）

过程中的坑（已修）：batch 256 + eval_every 触发 DDP 挂死——某 rank 先跑完评估后在下一个 allreduce 干等，超过 NCCL 默认 600s 超时被 watchdog SIGABRT。修复：`run_pcq_finetune.py` 的 `init_process_group` 加 `timeout=timedelta(minutes=30)`（注意这个脚本自己初始化 DDP，不走 run_common）。

## 12. 混合构象 LoRA（11-20/21，完成）

**假设**：DFT 的精细几何信息可能对 RDKit 侧预测仍有迁移价值；同分子双构象同标签 = 显式不变性学习 + 免费正则。

设置：同一批 132k 分子的 DFT 构象 + RDKit 构象合并成 **264,792** 条训练集（`data/pcq_cache_mix`），valid 仍是 RDKit 构象。LoRA 配置、batch、步数与第 11 节完全一致。训练步数不变（20k 计划），每步成本与显存不变，只是每分子被看到的次数减半。

对照判读：

- vs 纯 RDKit 154.2 meV：若更好，说明 DFT 精细信息有迁移价值，混合是最优策略
- 同时可测混合模型在 holdout-DFT 上的表现，看 DFT 侧能力是否保住（纯 RDKit 训练的代价未知，待测）

**结果（11-21 收尾）**：看门狗自动停在 step 10000（此时已收敛），**val MAE = 149.5 meV——当前全线最好成绩**。轨迹（val gap_mae, eV）：

| step | 500 | 2000 | 3000 | 5000 | 7000 | 10000 |
| --- | --- | --- | --- | --- | --- | --- |
| LoRA-mix | 0.957 | 0.249 | 0.186 | 0.159 | 0.153 | **0.1495** |

结论：混合构象 > 纯 RDKit（149.5 vs 154.2）> 纯 DFT（187.1）。DFT 精细几何信息对 RDKit 侧预测确有迁移价值，"同分子双构象同标签"的不变性学习成立。该 best.pt 也是后续商用库推理用的模型。

产物：`runs/pcq_lora_mix/`（best.pt / last.pt / train_log.txt）、`data/pcq_cache_mix`（264,792 条）。

## 13. SFT 全参微调对照：LoRA vs 全参（11-21，完成）

**问题**：LoRA 之外，全参微调（SFT）能不能更进一步？——这决定论文里"低成本迁移"的故事是否成立。

设置：与 LoRA 完全同数据、同步数（10k）、同预训练起点；`--no-lora` 解冻全部参数，lr 降为 5e-5（LoRA 的 1/10），batch 128×4（mix）/ 96×4（dft，因显存 39.6/40GB 过紧降档），eval_every=500，save_every=500。两个条件各跑一遍：

| | DFT 构象训练 | 混合构象训练 |
| --- | --- | --- |
| **LoRA (r8/a16)** | 187.1 meV | **149.5 meV** |
| **SFT 全参** | 192.7 meV | 153.6 meV |

轨迹对比（mix 条件，val gap_mae eV）：

| step | 1000 | 3000 | 5000 | 10000 |
| --- | --- | --- | --- | --- |
| LoRA-mix | 0.552 | 0.186 | 0.159 | **0.1495** |
| SFT-mix | 0.515 | 0.178 | — | 0.1536 |

结论（论文可直接用）：

1. **SFT 前期略快、后期被 LoRA 反超**：3k 步时 SFT 领先 ~4%（178 vs 186 meV），但 10k 步时 LoRA 反超 ~3%（149.5 vs 153.6）。两个条件方向一致（DFT 条件：LoRA 187.1 vs SFT 192.7）
2. 全参微调的可训练参数是 LoRA 的 ~200 倍，却没有带来任何收益，还更贵（显存 38-39.6/40GB 贴顶 vs LoRA 时期宽松）——**LoRA 是 QM9→PCQ 迁移的更优解**，"低成本追平甚至超越全参微调"这个论点成立
3. 可能解释：132k 下游数据对全参微调偏少，全参更新破坏了预训练表征（轻度灾难性遗忘），LoRA 的低秩约束恰好起了正则作用

工程记录：SFT-mix 途中被杀过一次（step 1000 时 last.pt 未生成，trainer 默认 save_every=10000 太稀疏），改 save_every=500 后从头重跑；两个 SFT 均挂看门狗（`scripts/watch_sft*.sh`：进程死自动续跑、OOM 自动降 batch），无人值守跑完。

产物：`runs/pcq_sft_mix/`（153.6）、`runs/pcq_sft_dft/`（192.7）、`scripts/watch_sft.sh`、`scripts/watch_sft_dft.sh`。

## 14. 商用分子库能隙筛选（11-21，完成）

**目标**：用最好的模型（LoRA-mix best.pt, 149.5 meV）对厦门大学平台整理的商用分子库做能隙推理，找 gap 最小/最大各 100 个。

管线：

1. `09_三库合并_去重唯一SMILES.smi`（254,047 分子）→ RDKit ETKDGv3+MMFF 生成构象（253,791 条，`data/commercial/library_rdkit.jsonl.gz`）
2. 特征化 `data/commercial_cache`（251,277 条）
3. 4 卡并行分块推理（`scripts/predict_chunks.sh`：13 块 × 2 万条，每卡 batch 64，单块 15 分钟超时）→ 合并出 top100

结果：**248,934 条有效预测**（过滤了 2,343 个 >60 原子的超大分子——超出训练分布，预测不可信；QM9 训练时最大 29 原子、PCQ 最大 53）：

- 全库预测范围 **-3.16 ~ 18.44 eV**
- **min100：-3.16 ~ 0.67 eV**（`runs/commercial_gap_min100.csv`）——前列全是大共轭体系：多磺酸基偶氮染料（第 1 名 72-57-1，直接蓝类）、卟啉类，化学上合理
- **max100：11.03 ~ 18.44 eV**（`runs/commercial_gap_max100.csv`）

**重要 caveat**：负 gap 非物理（PCQ 训练数据 gap ≥ 0.5 eV），是模型在超大共轭分子上的外推过头。min100 的**排序和结构类别**可信（小 gap 富集大共轭染料方向正确），但**具体数值不可定量引用**，尤其负值只能解读为"模型判定 gap 极小"的强信号。写入报告时建议只讲排序与结构类别。

过程中的坑（都已修，有复用价值）：

- RDKit 遇到商用库怪异分子（金属配合物等）会**死循环**（不是报错）：单进程空转 9.5 小时才发现。修复：`preprocess_pcq.py` 改为多进程分批 + 单批超时整批跳过（500 条/批、20s 超时），毒分子最多卡 20 秒
- 单卡推理在 ~4 万条处 OOM：根本原因是 336 原子的巨型分子（注意力 O(n²)，是 QM9 最大分子的 134 倍面积）。修复：`predict_pcq.py` 加 `--max-atoms 60` 过滤 + 4 卡并行 + batch 64
- tmux 杀会话不等于杀子进程；`pkill -f` 的模式会匹配到自己 shell 的命令行导致自杀（需用 `[x]` 括号技巧）

产物：`runs/commercial_gap_{min100,max100}.csv`、`runs/commercial_chunks/`、`data/commercial_cache`、`scripts/predict_chunks.sh`。

## 15. Molecule3D HDBSCAN 子集构建（11-22/23，完成）

**动机**：验证"子集微调能让 QM9 预训练 ≈ PCQ 直接预训练"之前，先把预训练池子做大。Alchemy 不行，改从 **Molecule3D / PubChemQC 派生版**抽一个和 QM9 等大的子集（~13.4 万），与 QM9 一起进预训练。要求**全域覆盖**而非随机抽样。

管线（全部在本地完成嵌入与聚类，产物传服务器）：

1. ChemBERTa2 嵌入整个候选池（`m3d/stage3_embed.py`，fp16 嵌入矩阵 1.5GB）
2. PCA(100) → cuML UMAP(15) → **cuML HDBSCAN**（用户指定用 HDBSCAN 而非 KMeans：密度聚类自动识别噪声点和自然簇，不需要预设 k）：得到 **316 个簇 + 29.5% 噪声点**
3. 簇内配额抽样 + 噪声点兜底，抽出 **133,885 分子**（= QM9 规模）
4. 抽后校验：gap 均值 **5.617 eV**，与 PCQ 全量（5.69 eV）匹配

产物：服务器 `data/m3d/`（子集 jsonl + 特征缓存），本地 `m3d/`（hdbscan_picked_idx.npy、stage*.py 管线脚本）。

## 16. QM9 + Molecule3D 混合预训练（11-23/24，完成）【多任务 prop 头：targets=all；M3D 仅 mu/homo/lumo/gap 4 列，其余 NaN 掩码】

配置与 QM9-only 预训练一致（12 层/768 维，180.7M），但训练集换成 **QM9 133,885 + M3D 子集 133,885 = 267,770 分子**（1:1），步数加倍到 **100,000 步**，4 卡 DDP，共跑 **28.5 小时**。

| 指标 | QM9-only 预训练 | QM9+M3D 混合预训练 |
| --- | --- | --- |
| QM9 val loss | 0.0330 | **0.0294** |
| QM9 test gap MAE | 44.2 meV | 45.9 meV |

QM9 本职任务不掉点（val loss 反而更低），说明混合预训练没有损伤原分布。

产物：`runs/pretrain_qm9_m3d/`（ema_model.pt）。

**零样本立刻见效**：

| 预训练 | PCQ valid gap MAE（零样本） |
| --- | --- |
| QM9-only | 583 meV（§3） |
| **QM9+M3D** | **263.7 meV（-55%）** |

大分子覆盖率上来后，零样本迁移直接砍半——这是"把 M3D 加进预训练"正确的最强证据。

## 17. 混合预训练后的 LoRA 微调（11-24，完成/提前停）

同样两套 LoRA 配方（r=8, α=16, lr 5e-4）跑在 QM9+M3D 骨干上：

| 微调数据 | QM9-only 骨干 | QM9+M3D 骨干 |
| --- | --- | --- |
| DFT 构象子集（132k） | 197.1 meV | **158.7 meV（-19.5%）** |
| mix（DFT+RDKit 各一份，264,792 条） | 149.5 meV @10k | **133.7 meV @11k**（平台期，手动停） |

结论：M3D 预训练对两条微调路线都有稳定的大幅增益；mix 仍是最好的微调配方。产物：`runs/pcq_lora_m3d/best.pt`（158.7）、`runs/pcq_lora_mix_m3d/best.pt`（133.7）。

## 18. 构象税的系统分析（11-24，完成）

目标：搞清楚 133.7 → 60.3 的差距里构象占多少、能不能低成本补。四个实验：

1. **构象税定量**（holdout 同分子对照）：同一批分子、同一个模型，DFT 构象评 **79.8 meV** vs RDKit 构象评 **159.6 meV** —— 构象一项值 **~80 meV**。RDKit 与 DFT 构象平均 RMSD **3.4 Å**。
2. **MMFF 能量选不出 DFT-like 构象**（n=2,923）：MMFF 能量与"离 DFT 多近"的 Spearman ≈ **-0.03**（无关），用最低 MMFF 能量选构象的命中率 **12.8% ≈ 随机**（1/8）。力场能量和 DFT 择优是两套标准，此路不通。
3. **8 构象集成只赚 -3.4 meV**（133.7 → 130.3）：同一分子 8 个构象的预测散布仅 **0.5 meV** —— 构象误差是**系统性协议偏差**而非随机噪声，靠多采样平均摊不掉。
4. **论文口径确认**：DeMol 论文 60.3 meV 是**零样本**（预训练含 gap 监督），评测时官方只给 SMILES、构象自行生成（未披露工具，社区惯例 RDKit ETKDG+MMFF）——与我们同口径，对比成立。

产物：`scripts/gen_pcq_valid_multiconf.py`、`scripts/validate_mmff_selection.py`、`scripts/eval_8conf.sh`、`data/pcq/valid_rdkit_k8.jsonl.gz`（73,274 分子 × 8 构象 + MMFF 能量）、`data/pcq_cache_valid_c{0..7}/`、`runs/conf_eval/pred_mixm3d_c{0..7}.csv`。

## 19. Uni-Mol+ 构象矫正实验（11-24，完成，结论：无效）

**想法**：Uni-Mol+ 能把 RDKit 构象精修（refine）成近 DFT 构象。先用它矫正 valid 的 RDKit 构象，再喂给我们已训好的模型，看能不能退掉构象税。

实施（全部当天完成）：

1. 服务器搭 Uni-Mol+ 环境：Uni-Mol 仓库 + Uni-Core（纯 Python 模式安装，跳过 CUDA 扩展编译——nvcc 11.6 与 torch cu128 不匹配）+ 官方 `unimol_plus_pcq_base.pt`（209MB，12 层/52.4M）
2. 自建 valid LMDB（`unimolplus_gen_valid_lmdb.py`，适配 rdkit 2026 的 ETKDGv3 参数接口）：73,545 分子 × 8 个 RDKit ETKDGv3+MMFF 构象，0 失败（255 个退 2D），56 核 14 分钟
3. 4 卡推理：586,556 个展开样本、1146 步、4.5 分钟
4. 坐标转换（`unimolplus_refined_to_jsonl.py`）：pos_pred 截掉 batch 尾部 padding → 重建成全原子分子（重原子用矫正坐标，H 从 conf0 移植后用"重原子固定"的约束 MMFF 弛豫）→ DeMol jsonl → 特征化 → predict

结果：

| 喂给 DeMol（mix-LoRA）的构象 | PCQ valid MAE |
| --- | --- |
| RDKit conf0（原样） | **133.5 meV** |
| Uni-Mol+ 矫正（单构象） | 150.6 meV |
| Uni-Mol+ 矫正（8 构象平均坐标） | 384.7 meV |
| holdout DFT 构象（上限参考） | 79.8 meV |

管线自检：Uni-Mol+ 自己的 valid gap MAE = **69.6 meV**，与论文 base 完全一致——权重、数据、推理全对，问题不在实现。

**为什么无效**（三个证据）：

1. 矫正后的坐标并没有更接近 DFT：对 holdout 里有 DFT 坐标的分子算重原子 RMSD，矫正后 **1.667 Å** vs RDKit 原始 **1.641 Å**，原地踏步。Uni-Mol+ 的精修方向是"它自己的 gap 头好预测"，不是真实 DFT。
2. 平均 8 个矫正坐标会糊掉局部几何（同分子各预测间差 0.4-0.7 Å），平均版直接崩到 385。
3. 矫正版的预测误差与原 RDKit 版误差相关性只有 **0.287** —— 是纯新增噪声。

**核心结论：构象税不是"离 DFT 多远"的连续函数，而是生成器/协议特异的。** mix-LoRA 见过 RDKit 和 DFT 两种分布所以都还行；Uni-Mol+ 矫正坐标是第三种没见过的分布，反而更差。外部矫正这条路堵死，剩下的差距只能靠**训练侧对齐**——像 Uni-Mol+ 那样直接用 RDKit 构象训练，让训练协议与评测协议（SMILES→RDKit 现场生成）一致。这是下一步的方向。

产物：服务器 `~/yangsensen/chem-lora/Uni-Mol/unimol_plus/`（data_pcq_valid/valid.lmdb、results_valid/valid_{0..3}.pkl）、`data/pcq/valid_unimolplus_refined{,_first}.jsonl.gz`、`data/pcq_cache_valid_refined{,_first}/`、`runs/conf_eval/pred_refined{,_first}_mixm3d.csv`。

## 20. 纯 RDKit 构象预训练 QM9+M3D（11-24 ~ 11-26，完成）【多任务 prop 头：targets=all】

**动机**：§19 证明构象税是生成器/协议特异的，外部矫正无效。那就让预训练直接长在 RDKit 构象分布上，与评测协议（SMILES → RDKit 现场生成）完全对齐——即 Uni-Mol+ 式做法。

**数据构建**（`scripts/build_rdkit8_cache.py`，新写）：

- 对缓存中每个分子：xyz2mol 从缓存 (pos, z) 感知一次 RDKit mol（保住缓存原子序），ETKDGv3 生成 **8 个构象** + MMFF 弛豫
- 键/SPD/线图等图特征与坐标无关，直接平铺复用；只替换 `pos` 数组。等价于"每分子 8 构象随机采样"的 Uni-Mol+ 式增强
- QM9 train 113,054 分子 → 904,432 行（91.3% 真构象，失败的回退原 DFT 坐标）；M3D 133,885 分子 → 1,071,080 行（94.5% 真构象）
- 合并 `data/qm9_m3d_rdkit8_cache`：**train 1,975,512 行** + QM9 DFT val 10,000 / test 10,831

**训练**：与 QM9+M3D 预训练同配置（12 层/768 维、batch 64×4 卡 × accum 4 = 有效 1024、lr 3e-4、100k 步），看门狗值守。11-25 晚服务器意外关机（93% 处），11-26 早从 last.pt 自动续跑完成。

| 指标 | QM9-only | QM9+M3D（DFT） | QM9+M3D 纯 RDKit8 |
| --- | --- | --- | --- |
| QM9 val loss | 0.0330 | 0.0294 | 0.0557* |
| QM9 val gap MAE | 44.2 meV | 45.9 meV | 90.0 meV* |
| **PCQ valid 零样本** | 583 meV | 263.7 meV | **224.5 meV** |

\* RDKit8 预训练的 val 是 QM9 **DFT** 构象而训练集是 RDKit 构象，QM9 口径数字偏高是协议差，不代表模型差。真正的判据是 PCQ valid（RDKit 构象，同口径）：**583 → 263.7 → 224.5**，三次预训练单调下降。

产物：`runs/pretrain_qm9_m3d_rdkit8/`（ema_model.pt、final_metrics.json）、`data/qm9_rdkit8_cache`、`data/m3d_rdkit8_cache`、`data/qm9_m3d_rdkit8_cache`、`scripts/watch_pretrain_rdkit8.sh`。

## 21. 无人值守接力管线与报警桥（11-25/26，基础设施）

为通宵/跨天实验搭的基础设施，后续所有实验都跑在上面：

1. **接力管线**（bash + tmux，每棒等待上一棒的 `final_metrics.json` 信号）：
   - `scripts/chain_rdkit8_eval_lora.sh`（rdk8chain）：预训练完 → 导出 EMA → PCQ valid 零样本 → chemberta2-RDKit LoRA
   - `scripts/chain_rdkit8_random.sh`（rdk8rand）：等 1 完 → random 子集 RDKit 构象化 + LoRA（子集消融）
   - `scripts/chain_rdkit8_sizes.sh`（rdk8sizes）：等 2 完 → chemberta2 配额子集 40k/70k/210k/280k 依次 LoRA（数据规模消融）
   - 每个 LoRA 都带看门狗：进程死自动从 last.pt 续跑、OOM 自动降 batch、连续 6 次失败才放弃
2. **报警桥**（本机 `m3d/alert_bridge.py`，10 分钟轮询）：监听服务器全部接力/训练日志，有新事件（报错、OOM、重启、阶段完成、val 指标）自动 `codex exec` 发起一个汇报线程到 app——服务器 → Codex 的消息通路实测打通
3. **尺寸子集抽样**（`scripts/make_size_subsets.py`）：2000 个 kmeans 簇（ChemBERTa2 嵌入，`runs/emb/assign_full.npz`）按比例配额 + 簇内固定种子洗牌取前缀，**40k ⊂ 70k ⊂ 210k ⊂ 280k 嵌套**，规模效应不被抽样噪声污染。SDF 无属性字段，gap 标签从 `pcq_train_labels.csv` 按 canonical SMILES join

## 22. RDKit8 骨干的 LoRA 系列（11-26 起，进行中）

全部同一骨干（§20 的 ema_model.pt）、同一配方（r=8/α=16、batch 224、lr 5e-4、6000 步、250 步一评）、同一 valid（pcq_cache_rdkit 的 RDKit valid，73,257 条），只动训练子集：

| 实验 | 训练子集 | 状态 | 结果 |
| --- | --- | --- | --- |
| chemberta2-132k × RDKit | ChemBERTa2 聚类 140k 子集（命中 132,383） | 进行中 | step 3000 时 val gap 169 meV |
| random-132k × RDKit | 随机抽 132k（同规模对照） | 排队 | — |
| chemberta2-40k / 70k / 210k / 280k × RDKit | 嵌套配额子集 | 排队 | — |

判读：chemberta2 vs random = 子集选择影响；40k→280k = 数据规模曲线。与 §17（DFT/mix 口径 158.7 / 133.7 meV）一起回答"纯 RDKit 路线 + 子集微调能追到哪"。

**更新（11-27）**：chemberta2-132k × RDKit 收敛 **164.5 meV**，random-132k × RDKit **164.2 meV**——子集选择无影响（聚类选样 ≈ 随机）；规模消融取消（164 离 133.7 太远，不值得扫）。RDKit8 骨干 + mix LoRA 的 holdout 双构象：RDKit 147.4 / DFT 138.4——构象税仅 9 meV，说明 RDKit8 骨干"构象无感"但上限也低，构象鲁棒性必须用 DFT 信息换。

## 23. GeoOpt-Net 零样本精修（11-27，完成，证伪）

试外部精修器路线：`~/yangsensen/chem-lora/GeoOpt_Net`（训练代码全，已修 RDKit API 兼容 maxAttempts→maxIterations）。零样本精修 holdout 的 RDKit 构象后喂 mix LoRA：gap MAE **573.8 meV**（崩），全局 RMSD 不动（4.4 Å）只动局部几何反而破坏结构。外部坐标精修第二条路线证伪（第一条是 §19 Uni-Mol+）。

## 24. G 坐标增量模型（11-27，完成，证伪）

自研轻量 G（62k 参数 EGNN，逐原子坐标增量），数据 pairs132k（132,141 对 RDKit/DFT 严格原子对齐构象 + gap 标签）：

| 配置 | PCQ valid gap MAE |
| --- | --- |
| G + LoRA 耦合（mix 数据） | 131.2 meV（G 学成恒等，位移 0.002 Å） |
| G + LoRA 耦合（纯 RDKit 数据） | 131.0 meV（同判死） |
| G + DFT 坐标监督（Kabsch 对齐）+ 预训 LoRA | 133.0 meV = 基线，零收益；coord 损失钉在 1.36 Å |
| G + DFT 坐标监督 + LoRA 从零联训 16k 步 | 160.9 → 140.2 meV（优于纯 RDKit 从头 LoRA 164.5，但后期过拟合） |

结论：逐原子坐标增量对**全局二面角差异**无解——局部 GNN 够不着全局构象重排，坐标损失降不动。

## 25. TorsionGNN（v1，11-27，完成，证伪）

换成"预测可旋转键扭转角修正 Δτ + 解析旋转算子"的分解（G 只出标量，全局变化由旋转完成）：

- **phase0 标签**（`scripts/build_torsion_labels.py`，CPU 48 核）：132k 行提取 763k 个扭转角四元组，符号自洽性 ≈ 0，**oracle 上限：完美修正 Δτ 后 Kabsch RMSD 1.63 → 0.51 Å**
- **phase1 监督**（99.7k 参数，3 层 MP）：只学掉 ~30% Δτ（残差 mean 54.7°）
- **phase2 耦合**（从 gsup_lora_scratch best 出发，gap L1 + 0.1×扭转监督）：平台 **135.3 meV**，过不去 133.7
- **交叉评测**：TorsionGNN 修过的 valid 构象 → 纯 DFT LoRA = **186.0 ≈ 原样 187.1**，G 输出不被 DFT 模型认可

## 26. TorsionGNN v2 + frag 符号 bug 修复（11-27，完成，阴性）

v2 加强：697.7k 参数、6 层 RBF 消息传递、2 轮共享权重迭代精修、Kabsch 坐标辅助损失、残差 Δτ 目标。

**过程中抓到一个真 bug**：`frag_collate` 永远旋转键的 b 侧片段，而建标签时旋的是"较小一侧"（翻侧时 Δτ 折负号）。单键扭转变化两种旋法相同（所以 tau 监督一直能收敛），但全局坐标被旋大片段毁掉——这解释了 v1 耦合期"tau 降、RMSD 涨"。修复后 oracle 验证通过（真标签走新管线 1.477 → 0.400 Å）。

**但 v2 仍是阴性结果**：val |Δτ err| 56.4°（mean）/ 35.9°（median），Kabsch RMSD 1.512 → 1.676 Å（越修越差）。Δτ 预测是多模态病态任务（同一 RDKit 构象附近可能有多个 DFT 极小），模型只学到系统性成分，剩余大角度误差旋转把坐标转坏。

**至此推理期/微调期修构象的路线全部证伪**：坐标增量（3 版）、GeoOpt 零样本/重训、TorsionGNN（v1 监督/耦合、v2 独立加强）。构象税只能在训练侧解决。

## 27. 全参数 mix 微调（11-27，完成）

假设：构象税要靠容量在训练期解决，LoRA（~2M）不够。配置与 mix LoRA 完全一致（同一 QM9+M3D 骨干、同一 264k mix 缓存、20k 步、bs 128×4、bf16、eval/500），唯一区别 `--no-lora` 全参数（180.7M）。注：lr 被代码自动改为 7e-5（paper 全量微调标准值，覆盖在 --set-train 之后）。

轨迹（val gap MAE，eV）：0.91 → 0.55(1k) → 0.35(1.5k) → 0.24(2k) → 0.186(2.5k) → 0.139(4k) → 0.134(5.5k) → 0.134(9.5k)。**5.5k 步即追平 mix LoRA 练满的成绩（133.7），随后平台期，step ~11000 早停，最终 133.9**。结论：容量（LoRA 2M → 全参 180.7M）不是瓶颈，微调期天花板与参数规模无关。

## 28. 坐标预适应 + LoRA 接力链（11-27，完成，证伪）

思路（用户提出）：DFT 构象送同一 LoRA 能到 87.4，说明 DFT 预训练把 gap 学好了，缺的是"把 RDKit 构象读成 DFT 构象"的映射——那就**在表征层补这课**：对 DeMol 骨干先做纯坐标监督预适应，再接 LoRA。

`scripts/chain_coord_lora.sh`（等 §27 跑完自动接力）：

1. **坐标预适应**（`scripts/run_coord_preadapt.py`，GPU0，6k 步，~1.5h）：输入 RDKit 构象 + σ=0.2 Å 噪声（防恒等捷径），坐标头目标 = DFT 坐标；损失 = Kabsch 对齐 MSE + 0.3×距离矩阵 L1；lr 1e-4 cosine。判据：coord RMSD 从恒等地板 ~1.63 Å 压到 1.0 以下
2. **mix LoRA 接力**（4 卡 DDP，20k 步，~3.5h）：从预适应骨干出发，配置与 pcq_lora_mix_m3d 完全一致（lr 5e-4 自动生效），对照 133.7

预期：若坐标预适应有效，RDKit 构象的 gap MAE 应明显低于 133.7 并向 87.4 收敛；另可做 holdout 双构象归因（构象税应从 ~90 meV 收窄）。

**更新（11-27 下午，提前终止）**：坐标预适应塌成恒等映射——step 4000 时 val coord RMSD pred=1.490 Å vs 恒等地板 1.512 Å，只把人为加的 0.2 Å 噪声学掉了，全局构象重排没学到（MSE 目标下多模态的条件均值解，与 §24-26 同根因）。用户决定终止整条链（含未启动的 stage2 LoRA），§27 全量 mix 也于 step ~11000 早停（平台期 133.9 ≈ mix LoRA 133.7）。

**阶段总结论**：模型侧消构象税的路线全部证伪（外部矫正 ×2、G 坐标增量 ×3、TorsionGNN ×3、表征层坐标预适应 ×1）。剩余方向收敛到**数据侧**：预训练期混入大规模 DFT 构象（Molecule3D/PubChemQC 量级），让"同一分子多种构象同一 gap"在预训练期被学到。

## 29. 数据侧消融矩阵（11-28，完成）

针对 §28 结论，在 mix LoRA 框架下系统消融"数据量 / 第二构象来源 / 曝光量"三个轴。所有实验同口径：PCQ valid 73,257 条 RDKit 构象、gap MAE（meV）、LoRA 默认配置（lr 5e-4）。

| 实验 | 数据构成 | 步数 | valid MAE (meV) | 结论 |
| --- | --- | --- | --- | --- |
| mix LoRA 132k（基线） | 132k 分子 × (DFT + RDKit) = 264k 行 | 12k | **133.7** | 微调期最优 |
| 210k mix LoRA | 210k 分子 × 2 = 420k 行 | 早停 @11k | 135.8 | 堆分子数 ≈ 无收益（+58% 数据仅 +2 meV 波动） |
| RDKit×2 双构象 | 132k 分子 × 2 个异种子 RDKit 构象 | best @5k | 137.8 | 双构象本身有效，第二构象不必是 DFT（仅差 4 meV）；终点 140.8 已过拟合 |
| DFT×2 重复行 | 132k 分子 × 同 DFT 构象重复 2 次 | 早停 @12k | 160.5 | 纯曝光量效应，远差于双构象 |

**消融矩阵结论**：

1. mix 的收益来自"同一分子多种构象"这一结构本身，第二构象是不是 DFT 几乎无所谓（RDKit×2 仅差 4 meV）——DFT 构象作为微调标签并未提供关键的额外信息。
2. 堆分子数（132k→210k）边际收益 ≈ 0，数据量轴在当前规模已判死。
3. 双构象收益在 5k 步即达峰，继续训练即过拟合。
4. 结合 §24–§28，模型侧 9 条路线 + 数据侧微调 3 个轴全部探明，微调期天花板锁定在 ~134 meV。剩余差距（133.7 → 60.3）只能来自预训练期：DeMol 用 3.37M 分子 × 1.5M 步 × batch 1024，我们 100k 步量级差了 15 倍曝光。

**过程记录**：

- `make_size_subsets.py` join bug 修复：PCQ SDF 的 smiles 带显式 [H]，需双侧去氢 + 去立体化学规范化后才能与 ChemBERTa2 聚类子集 join，可用分子 319.6 万。
- `build_pair_jsonl.py` 新增 `--emit-dft`（直接输出 DFT 坐标侧）与 `--seed-base`（异种子双构象）。
- 11-28 服务器再次意外关机，tmux 会话丢失但已完成实验的 best.pt 与日志无损失；链式任务通过 chain 脚本重启恢复。

## 30. RDKit8 骨干 + mix LoRA 交叉对照（11-26，完成）& 40k mix LoRA（11-28，进行中）

**RDKit8 骨干交叉对照**（补齐微调矩阵的最后一个格子，6000 步跑满）：

| 骨干 \ 微调 | 纯单构象 LoRA | mix 双构象 LoRA | mix 收益 |
| --- | --- | --- | --- |
| QM9+M3D DFT 骨干 | 187.1（纯 DFT） | **133.7** | **53 meV** |
| QM9+M3D 纯 RDKit8 骨干 | 164.5（纯 RDKit） | 162.8 | ~2 meV |

结论：双构象收益几乎全在 DFT 骨干上兑现。RDKit8 预训练已把 RDKit 几何学透，微调期再加 DFT 构象相当于噪声扰动；DFT 骨干的表征在 DFT 几何流形附近，mix 微调恰好弥合 RDKit→DFT 的构象差。与 §29 结论互证。

**40k mix LoRA（完成，提前终止 @4.7k 步）**：验证分子数下限——ChemBERTa2 聚类 40k 子集 × (DFT+RDKit) = 79,925 行，配置与 mix132k 完全一致。

轨迹：500=881 → 1000=515 → 2000=206 → 2500=169 → 3000=156 → 3500=152 → 4000=150.7 → 4500=**150.9**（val loss 平、coord_rmse 缓涨，平台+过拟合早期信号，终止）。

**结论：分子数下限在 40k 与 132k 之间**。40k 停在 ~151，比 132k 的 133.7 差 ~17 meV；而 132k→210k 无收益。数量曲线：40k=151 / 132k=134 / 210k=136，甜点在 ~10 万量级。修正"分子数完全不敏感"的初步猜测——敏感区间存在但很快饱和。

## 31. mix55 构象混合预训练 & gap-only 补救（11-28/29，进行中）

**背景**：§29 判定微调期天花板 ~134 后转向预训练期。用户提出 mix 构象预训练（QM9+M3D 每分子 DFT:RDKit = 1:1 配对采样，同一分子双视图必同 batch）。

**基础设施**：

- `scripts/build_mix55_cache.py`：从对齐的 DFT/RDKit8 缓存组装配对缓存（train 行交错 [dft_i, rdk_i]，每分子 RDKit 侧随机抽 1/8 构象；val/test 保持 DFT 原口径），写 `paired.json` 标记
- `demol/data.py`：新增 `PairedDistributedSampler`，检测到 `paired.json` 自动启用（按对洗牌，对内需偶数 batch）
- `demol/trainer.py`：新增 `pair_distill_w`（默认 0 关闭）：EMA 教师（复用现有 EMA 影子，eval 模式无梯度）看 DFT 视图的 gap 预测，学生 RDKit 视图向其对齐（SmoothL1）——DINO/BYOL 式双视图自蒸馏

**mix55（targets=all 多任务 prop 头）**：11-28 23:59 开跑，100k 步配置与 §16 一致。val gap_mae 轨迹：25k=164.5 → 35k=148.9 → 50k=140.4 → 60k=129.2 meV（仍在降）。**11-29 17:56 用户决定提前终止于 step ~63k**（last.pt 已存可恢复），让位于 gap-only 补救实验。

**mix55v2（EMA 蒸馏版）**：代码就绪（trainer 蒸馏项 + 链脚本），排队中被 gap-only 取代，暂未启动。

**gap-only 补救（11-29，进行中）**：学长指出 prop 头 targets=all 与论文"prop=仅 gap"不一致（QM9 12 性质全回归；M3D 仅 4 列有效）。补救：同 DFT 缓存 `qm9_m3d_cache`、同 100k 步配置，仅 `--targets gap`，17:56 开跑。对照基准：零样本 vs 263.7（多任务 DFT 骨干），微调 vs 133.7。判读：gap-only 明显更好 → 多任务占容量，后续架构设计突出 ΔE；持平/更差 → 多任务无害，现有骨干不用重训。

## 32. 多任务 vs 纯 gap 预训练对照（11-29 ~ 12-01，完成）

**触发**：学长指出 targets=all 与论文"prop=仅 gap"的口径不一致（§31）。两条对照链：

**gap-only(DFT)（11-29，提前终止于 70k）**：同 QM9+M3D DFT 缓存，仅 `--targets gap`。QM9 DFT val gap_mae 轨迹：10k=112.4 → **15k=107.2（谷底）** → 20k=159.8 → … → 70k=182.8（15k 后持续过拟合，lr 排除——同期多任务同 lr 平滑下降）。零样本 PCQ（best@15k）= 269.7 ≈ 多任务 263.7（域差主导，打平）。**mix LoRA 132k = 155.4 vs 多任务 133.7（差 22 meV）**。

**gap-only(RDKit)（11-30 ~ 12-01，完成）**：纯 RDKit8 构象（val/test 也换 RDKit，`qm9_m3d_rdkit8_full`），20k 步日程 + **早停 patience=5（trainer 新功能 `early_stop_patience`）**。**早停触发于 step 6,500（1.9h）**，best val @4k = 222.2（RDKit val 口径）。零样本 352.3；**纯 RDKit LoRA 132k best = 162.3 meV**。

**结论（分域）**：

1. **DFT 域：多任务大胜**（133.7 vs 155.4）。机制：gap ≡ lumo − homo，多性质相当于 gap 的三路监督 + 正则，支撑 100k 步持续学习（45.9 vs 107.2 的 QM9 val 差距）；单任务 15k 步即耗尽监督信息转为记忆噪声。
2. **RDKit 域：纯 gap 追平多任务**（162.3 vs 164.5），且预训练成本只有 **1.9h vs 30h（1/15）**。RDKit 几何噪声主导误差，多任务的精细监督穿不透；协议对齐（训练/评测同构象分布）才是唯一重要变量。
3. 工程结论：**RDKit 路线快速迭代只需 2h 级预训练**；DFT 路线必须保持多任务。注意 DFT 侧对照有步数混杂（gap-only best 在 15k，有效曝光只有多任务的 15%）——但"单任务撑不住长训"本身就是结论的一部分。

**补集构象税归因（12-01，`pcq_lora_mix_m3d` vs `pcq_lora_gaponly_mix`，holdout DFT/RDKit 双侧推理）**：

| holdout | 多任务+mix LoRA | gap-only+mix LoRA |
| --- | --- | --- |
| RDKit 构象 | 126.3 | 139.8 |
| DFT 构象 | 91.3 | 115.4 |
| 构象税 | 35.0 | 24.4 |

结论：mix 微调把构象税普适地压到 ~25–35 meV（此前纯 DFT LoRA 为 ~90）；两个骨干的整体差距（22 meV）**全部来自 DFT 构象下的绝对精度**（91.3 vs 115.4），即多任务赢在电子结构知识本身，与构象鲁棒性无关。推论：残余构象税 ~25–35 meV 是微调期下限，要消到论文水平只能靠预训练期构象多样性（mix55 路线）。

## 33. 构象税分层 & 几何差异归因（12-01，完成）& 8 层骨干预训练（进行中）

**分层分析**（`scripts/eval/analyze_tax_strat.py`，holdout 68,797 对，`pcq_lora_mix_m3d/best.pt`）：

| 旋转键数 | n | RDKit MAE | DFT MAE | 构象税 |
| --- | --- | --- | --- | --- |
| 0–1 | 14,775 | 129.8 | 112.1 | 17.7 |
| 2–3 | 26,165 | 118.2 | 86.9 | 31.4 |
| 4–6 | 23,337 | 129.1 | 83.5 | 45.6 |
| 7+ | 4,520 | 147.8 | 91.6 | 56.2 |

按重原子分层：3–12 → 税 30.2（n=15,957）；13–18 → 36.3（n=52,725）。

**naive baseline 对照**（|gap−均值| 平均，排除标签难度混杂）：小分子层 naive 1051 vs 中尺寸 840 meV（+25%），模型 DFT MAE +38%——小分子偏差主要是标签分布效应；旋转键分层 naive 持平（985→868），**构象税随旋转键数涨 3 倍是真实的模型几何敏感度问题**（当时记为支持"4 层感受野不足"假说；实为 12 层骨干，见 §35 勘误）。

**几何差异统计**（`scripts/eval/analyze_geom_diff.py`，holdout 2 万对，重原子图同构对齐，n=19,976）：

| 几何量 | RDKit vs DFT | 与逐分子税相关 (Spearman) |
| --- | --- | --- |
| Kabsch RMSD | 1.11 Å | 0.13 |
| 键长 MAE | 13.7 mÅ | -0.04（无关） |
| 键角 MAE | 1.79° | 0.07 |
| 二面角 MAE | 39.8° | 0.14（最强） |

税按二面角差分桶：0–5° → 4.9 meV；5–10° → 12.3；10–20° → 22.0；>20° → 39.0（单调 8 倍梯度）。**结论：RDKit 与 DFT 的差距几乎全部集中在二面角（扭转自由度），键长键角本来就是对的；Uni-Mol+ 式全坐标回归会把 99% 监督信号浪费在没坏的地方，修复目标应锁定扭转角**。详细表与解析见 `构象对比分析.md`。

**8 层 gap-only(RDKit8) 预训练（12-01 启动，进行中）**：直接验证层数假说。配置与 12 层对照完全等价（§35 勘误：原文误标 4 层）（targets=gap、20k 步、早停 patience=5、lr 3e-4、有效 batch 1024=128×2×4卡），链脚本 `scripts/chain_rdkit8_gaponly_L8.sh`，输出 `runs/pretrain_rdkit8_gaponly_L8/`。val loss 对比（同 step）：12 层 4000 步触底 0.174 后震荡（早停 @6.5k）；8 层 5500 步已到 0.119 且持续下降。若最终 LoRA < 162.3（4 层对照）则层数假说实锤。计划：20k 跑完看末段斜率，仍降则续到 40k（改 total_steps 续训，lr 自动重排）。

## 34. 扭转角几何手术：二面角归因的因果检验（12-01，完成）

**动机**：§33 的二面角归因是相关性证据（分桶梯度），本实验做因果检验——把 holdout 双侧 cache 的构象做"几何手术"：只把可旋转键二面角扳成另一侧的值，键长/键角/环不动，看构象税消多少。

**方法**（`scripts/eval/torsion_surgery.py`，本地副本 `scripts_remote/`）：重原子图同构对齐 → 非环单键（桥）按 BFS 生成树定向 → Rodrigues 旋转子树设目标二面角（绕键轴 +θ 恰好使二面角 +θ，BFS 序保证已设好的键不被后续旋转扰动，残差 ~1e-11°，24.1 万根键全成功）→ 复制 cache 仅换 pos.npy（aa_mask 等特征 collate 时从 pos 现算，无需重建）。手术集 = 单键+非环+重-重+双侧有重原子锚（~3.5 根/分子；末端甲基类 18.1 万根跳过——转了只动氢）。

**结果**（`scripts/eval/surgery_eval.py`，全量 68,797，`pcq_lora_mix_m3d/best.pt`，batch 48 bf16，rdkit/dft 复现 126.3/91.4 锁死口径）：

| lane | 构成 | MAE (meV) | 相对 DFT |
| --- | --- | --- | --- |
| rdkit | 原始 RDKit | 126.3 | +34.9 |
| r2d | RDKit 骨架 + DFT 二面角 | 114.2 | **+22.7** |
| d2r | DFT 骨架 + RDKit 二面角 | **130.2** | +38.8 |
| dft | 原始 DFT | 91.4 | 0 |

术后几何审计（`scripts/eval/surgery_geom_audit.py`，3k 对）：r2d vs dft 二面角差 40°→14.5°（中位 4°，残余全是环键+末端键）、RMSD 1.11→0.43 Å（杠杆臂效应：键角差 1.8° 沿碎片外推积累）、键长键角不变（0.5 mÅ/0.12°，手术干净）。

**结论（推翻 §33 的强表述）**：

1. **非环可旋转键扭转只携带 ~35% 的构象税**（修满回收 12.1 meV：126.3→114.2），§33 "唯一要修的自由度是扭转角"下修为"扭转角是最大单一可修复自由度，但天花板 ~114 meV"。分桶梯度（4.9→39）被分子柔性/尺寸混杂——二面角差是柔性的代理变量，因果份额远小于相关份额。
2. **骨架×扭转存在强交互**：扭转修正在 RDKit 骨架上值 12.1 meV，在 DFT 骨架上值 38.8 meV；且 d2r（好骨架+坏扭转，130.2）比纯 RDKit（126.3）更差——**模型奖励几何自洽性（天然力场/DFT 极小点），杂交构象（off-manifold）受罚**。部分修正打破自洽反而可能有害。
3. 对修正路线的含义：纯扭转修正头（候选 #2 的"预测 DFT 扭转"形态）对本模型的实测天花板 ~114 meV；残余 22.7 meV 在环构象/末端氢朝向/键长键角联合效应里。若仍要做修正，方向应是"自洽修正"（如扭转修正+约束弛豫回力场流形），而非裸扳二面角。
4. 注意口径：本结论是"对当前 mix LoRA 模型"的天花板；模型只见过天然 RDKit 构象，对杂交构象的惩罚部分是训练分布效应。训练期就纳入修正构象的方案不受此上限约束，但成本接近 Uni-Mol+ 路线。

## 34b. 8 层 gap-only(RDKit8) 预训练 20k 收官 + 零样本 PCQ（12-01，完成）& 40k 续训（完成）

> 本节原误编号为 §34（与扭转角手术节重号），现改 §34b。

**预训练（20k 跑满，未早停）**：val loss 0.0747（12 层对照谷底 0.174，低 57%），val gap_mae 88.9 / test 90.7 meV。末段（19.5k→20k）斜率已近平（-0.0002/500 步，退火尾效应）。EMA 从 best.pt 导出 `runs/pretrain_rdkit8_gaponly_L8/ema_best.pt`。

**零样本 PCQ valid（73,257 条，ema_best.pt）**：**gap MAE = 307.1 meV**（naive 960.9；预测分布 mean 5.30/std 1.27 vs 标签 5.44/1.25，健康）。对照 12 层 gap-only(RDKit8) 的 352.3，**好 45 meV（-13%）**——层数假说方向确认，但 QM9 val 降 57% 只换来零样本 13%，零样本段天花板主要卡在域差（QM9→PCQ、24.7 万 vs 337 万分子），不是容量/层数。

**40k 续训（12-01 16:29 启动，20:21 完成）**：用户拍板续训。链 `scripts/chains/chain_rdkit8_gaponly_L8_40k.sh`（tmux `r8gapL8_40k`，port 29563），从 last.pt(step 20000) resume，total_steps=40000，其余配置不变（lr 重排回跳 ~1.56e-4 再线性退火）。**配置变动：early_stop_patience 5→0**（lr 回跳后 val 先 regress，2500 步窗口可能不够 re-beat 0.0747，判据改为人工看曲线）。20k 快照已备份（last_20k.pt / best_20k.pt / final_metrics_20k.json）。

**40k 结果**：val loss **0.0680**（20k 版 0.0747，-9%），val gap_mae 79.7 meV。lr 回跳后 val 如期反弹至 0.078（22k 附近），~26k 收复 20k 最佳，退火尾降至 0.068。**零样本 PCQ valid = 299.8 meV**（20k 版 307.1，12 层 352.3）——续训再赚 7.3 meV，但 QM9 val -9% 到零样本 -2.4%，传导率持续走低，同配方继续加步数无意义（用户已拍板不续）。

**LoRA 132k（20:24 首跑作废，22:08 干净重启，进行中）**：`scripts/chains/chain_lora_rdkit8gapL8_40k.sh`（tmux `r8loraL8_40k`，port 29564），从 ema_best40k.pt 出发，配置同 12 层对照（20k 步、lr 5e-4、128×4 卡），输出 `runs/pcq_lora_rdkit8gapL8_40k_rdkit/`，对照 12 层的 162.3。**这是层数假说的终审数字。** ⚠️ 20:24 首跑因 run_pcq_finetune 结构错配 bug 把 8 层骨干装进 12 层模型（184.31M），~1.6h 全部作废；修复后 22:08 重启（126.16M，已验证），详见 §36。

## 35. 勘误："4 层对照"实为 12 层（12-01 晚）

**发现**：`runs/pretrain_rdkit8_gaponly/config.json` 写明 n_layers=12（日志参数汇总 180.69M 佐证）；全服务器 31 个实验除 L8 家族外全部 12 层 paper 预设，"4 层"只存在于 `small` 预设（本地 smoke 用，d=128）。§32–§34、小本本、构象对比分析.md 中所有"4 层对照 / 4 层骨干"均为 **12 层**之误标（最可能来源：small 预设的 n_layers=4，或架构文档"每 block 4 个注意力子层"的醒目数字）。

**影响**：数字全部有效（352.3 / 162.3 是 12 层早停版的真实结果）；但叙事方向反转——**实际是 8 层（123.76M）打败了 12 层（180.69M）**，层数假说应从"4 层感受野不足"改写为"12 层在纯 gap 弱监督（单标量）下优化困难/过参数化"。残余混淆：12 层对照 6.5k 步早停、未吃退火尾；若要钉死层数结论，需补 12 层满跑 20k 对照（patience=0，~2h）。

**教训（红线级）**：对照组配置一律以 run 目录 `config.json` 为准，叙述文档不作为配置依据；链条脚本未显式写 `n_layers`（吃 preset 默认值）是误标存活的条件——今后所有链条必须显式写出全部关键配置。

## 36. LoRA 结构错配事故（Frankenstein bug）：8 层骨干装进 12 层模型（12-01 晚，已修复）

**经过**：40k 链 20:21 收官后，LoRA 等待者链 20:24 自动启动。`run_pcq_finetune.py --preset paper` 按预设建 12 层模型、再按"名字+形状"加载权重——8 层骨干被装进 12 层模型：总参数 184.31M（应为 ~126M），atom_enc.8/9/10/11 等 282 个参数随机初始化。日志本有 `[init] 模型中未被覆盖的参数 282 个` 警告，但启动时无人盯日志，带 bug 跑了 ~1.6h（20:24→22:06，约 4k 步）。

**发现与处置**：22:06 核对启动日志参数总数时发现 184.31M ≠ 预期 126M。杀进程，删脏输出 `runs/pcq_lora_rdkit8gapL8_40k_rdkit/`（及同批误建的 `runs/pcq_lora_rdkit8gapL8_rdkit/`）。修复双保险：(a) `run_pcq_finetune.py` 新增骨干结构守卫——从骨干 checkpoint 附带的 config.json 同步 n_layers/d_atom/d_bond/n_heads/n_kernels/ffn_mult，显式参数与骨干冲突直接报错退出；(b) 链脚本显式加 `--set-model n_layers=8`。22:08 干净重启。

**验证**：新 run `[pcq-finetune] 126.16 M parameters`（8 层 123.76M 骨干 + LoRA/头部），244 个 adapter，未被覆盖参数仅 prop_head.3 两个（纯 gap 骨干 prop 头是 1 维、finetune 新建头，属预期）。

**影响范围**：零样本评测脚本从 checkpoint 内嵌 config 恢复结构，20k/40k 的 307.1/299.8 不受影响；其余历史 LoRA 实验骨干全是 12 层（同名同形状），不受此 bug 影响。**无历史数字需要作废。**

**记录注意**：`runs/pcq_lora_rdkit8gapL8_40k_rdkit.log` 是 append 模式，L1–258 为作废 run 残留（184.31M），L259 起才是干净 run（126.16M），引用勿混淆。

**教训（红线级）**：(1) 加载预训练权重必须校验结构一致，不能只按名字+形状匹配；(2) 新链启动后的首段启动日志（参数总数、未覆盖参数数）必须人工或 alert_bridge 过目——已为 LoRA 日志监视加"未被覆盖参数 ≥3"报警模式；(3) §35 的"链脚本显式写全部关键配置"红线再次验证有效（本次链脚本若早写 n_layers=8 即可避免）。

## 37. 层数终审：L8-40k + 纯 RDKit LoRA 132k = best 145.3；mix82 数据侧混训证伪（12-02，完成）

**LoRA 终审（链 `chain_lora_rdkit8gapL8_40k.sh`，12-01 22:08 干净重启 → 12-02 01:20 完成）**：
配置：骨干 `pretrain_rdkit8_gaponly_L8/ema_best40k.pt`（n_layers=8, d=768, gap-only, 40k 步）；LoRA 同 12 层对照配置（20k 步、lr 5e-4、batch 128×4 卡、patience=0、cache `pcq_cache_rdkit` 132k），输出 `runs/pcq_lora_rdkit8gapL8_40k_rdkit/`。
结果：**best val gap MAE = 145.3 meV @step 5500**；patience=0 跑满 20k，step ~5.5k 后缓慢过拟合回升，final@20k = 149.8 meV。
对照 12 层 gap-only(RDKit8) 骨干 LoRA 的 **162.3**：**8 层胜 17 meV，层数假说终审成立**（预训练零样本 299.8 vs 352.3、下游 LoRA 145.3 vs 162.3，两个层面一致）。
注：仍未破微调天花板 ~134（mix 多任务骨干的 133.7 仍是全局最优）——骨干域（RDKit8 gap-only）省钱但天花板略高，与 §32 结论一致。

**mix82 预训练（链 `chain_mix82_gaponly_L8.sh`，12-01 21:36 排队 → 12-02 05:17 完成）**：
配置：n_layers=8, d=768, targets=gap, total_steps=20000, lr 3e-4, batch 128×2×4 卡, patience=5, cache `data/qm9_m3d_mix82_full`（123.5 万行 = 24.7 万分子 ×(4 DFT + 1 RDKit)），与 L8-20k 唯一变量 = 构象配比 DFT:RDKit 0:10→8:2。输出 `runs/pretrain_mix82_gaponly_L8/`。
结果：**零样本 PCQ valid = 348.8 meV**——比纯 RDKit8 的 L8-20k（307.1）**差 41.7 meV**，接近 12 层对照水平（352.3）。

**mix82 骨干 + 纯 RDKit LoRA（12-02 05:19 → 08:30 完成）**：final@20k = **154.2 meV**，也差于纯 RDKit8 L8 骨干的 145.3。

**结论**：数据侧"预训练混 DFT 构象"在本规模/本协议下**证伪**——评测协议是 RDKit 现场构象，训练分布大比例偏向 DFT 反而拉远协议一致性（§19"构象税是生成器/协议特异的"再次验证：协议一致 > 几何质量）。消构象税的剩余路线收敛到用户拍板的**预训练期耦合修正器**（见 `耦合修正器设计.md`）：保持 RDKit 协议不变，把"修正"学进系统内部。

## 38. 独立修正器双头 A/B：内坐标参数化可学、xyz 参数化坍缩；功能裁判再证 off-manifold 惩罚（12-02，完成）

**动机**（用户拍板）：耦合 20k 门控点火前，先孤立回答"坐标映射可不可学、哪种参数化好学"——
双头 A/B：同主干（ConformerCorrector dim=256×14 层 + VN，同 seed 逐参数同初始化）、同数据
（rdkit8_full RDKit 构象输入 → qm9_m3d_cache DFT 内坐标监督，位置拉链）、同 T=3 轮共享权重、
同 zero-init、同优化配置（batch 64 单卡、lr 1e-3 线性到 0、warmup 1000、wd 0.01、clip 1.0、
20k 步、bf16、EMA 0.999、seed 42），**唯一变量 = 输出头**：
`torsion`（Δτ/Δr/Δθ + Rodrigues，10.86M）vs `xyz`（每原子 Δxyz tanh×±0.5 Å/轮，10.20M）。
纯几何监督（无骨干、无 gap loss）。脚本 `scripts/train/train_corrector_geo.py`，
链 `scripts/chains/chain_corrector_geo.sh`（watchdog + 续训 + 自动双裁判）。

**结果**：

| 判据 | torsion 臂 | xyz 臂 |
| --- | --- | --- |
| val tau（20k，mean/median） | **70.22°/58.85°**（恒等 72.25/67.82） | **= 恒等**（4k 步起 7 次 eval 与恒等小数年四位一致） |
| holdout 几何（3k 分子/10674 键，图同构对齐） | tau **67.9°/59.1°** vs 恒等 72.5°/79.2°（mean −4.6°、**median −20.1°**）；RMSD 1.114 vs 1.109 Å（持平） | tau/RMSD 与恒等五位有效数字一致（完全恒等） |
| holdout 功能（冻结 mix-LoRA，68,797 全量） | **129.5 meV** vs 恒等 126.3（**+3.2**，median 税 +0.0） | 126.34 vs 126.33（+0.004，零效应） |

功能裁判管线自检：恒等 lane 实测 126.33 meV，与 §34 锚点 126.3 精确复现。

**结论**：

1. **参数化决定可学性**：xyz 臂在 11M 容量 + 3 轮迭代 + 内坐标监督下仍精确坍缩为恒等
   ——§28 条件均值坍缩不是容量病，是输出空间病（多模态修正目标的 MSE 最优点 = 不动，
   且该点梯度为零）。torsion 臂不坍缩、真实修正、且泛化到未见过的 PCQ 大分子
   （holdout median 改善 20°，比 val 的 9° 还大）。
2. **多模态拖尾仍在**：torsion 臂 median ≫ mean 的改善差（−20° vs −4.6°）= 多数键修对方向、
   少数押错盆地贡献大角度尾巴（§26 病态在 11M 容量下缓和但未消除）。
3. **功能裁判负结果 = 预期内的 off-manifold 惩罚**（§34 结论 2/4 的第三次验证）：
   冻结骨干只见过天然构象，半修正的杂交构象受罚（+3.2 meV，方向与 d2r lane 130.2>126.3 一致）。
   这恰恰反证耦合训练的必要性——外部/冻结消费修正构象行不通，骨干必须与修正器共同进化。
4. **门控裁决**：探针通过（映射可学、参数化选对），耦合 20k 门控放行。

**口径备注（待核）**：本评测恒等基线 72.5°/79.2°（mean/median，holdout 手术键集），
与 §34 审计引用的 ~40° 不一致——疑似聚合口径差异（分子内先平均 vs 全键池化，
或 map_atoms 对对称基团取首个自同构而非几何最近者会系统性抬高）；A/B 内部同映射同键集，
相对比较不受影响。写论文图表前需对齐两处口径。

**产物**：`runs/corrector_geo_{torsion,xyz}/`（config.json/best.pt/holdout_geo.json/
holdout_functional.json）。同期落地：`CorrectorConfig.torsions_only` 开关（砍 Δr/Δθ 头与
stretch/angle 重建循环——训练损失分解 blen≈1e-4/angle≈2e-3 vs tau≈0.7，r/θ 监督信号≈0；
附带 apply 串行 op 数降一个量级，治 torsion 臂 1.8 vs xyz 6.0 it/s 的 launch-bound 慢）。
耦合门控建议带 `--torsions-only`；若差口气，重开 r/θ 头（§34 自洽修正）是第一个旋钮。

## 39. 耦合 20k 门控收官 + T0 消融：修正器推理期零贡献，双模块拓扑证伪（12-03，完成）

**配置**（runs/coupled_rdkit8_L8_gate20k/config.json）：L8 骨干（d768、ffn_mult 1、targets=gap[idx4]、
warm start 自 pretrain_rdkit8_gaponly_L8/ema_best40k.pt）+ 修正器（dim256×14 层 VN-MPNN 10.86M、
torsions_only、±30°/轮）耦合 20k 步；lr 3e-4、warmup 2000、batch 128×4、accum 2、bf16、
ema 0.999、R=3、geom 退火 1.0→0.2、课程 0.8 DFT+噪声 / 0.1 插值 / 0.1 RDKit。耗时 ~6.2h。

**结果**（零样本 PCQ valid 73,257 条，RDKit 现场构象，eval_pcq_zeroshot_coupled.py，GAP_INDEX=4）：

| 读数 | MAE (meV) |
| --- | --- |
| 耦合 last.pt（20k 全程，EMA），rounds=3 | **277.9** |
| 同一 ckpt，T=0（修正器不启用） | **278.0** |
| 对照：L8-40k 纯 RDKit8 零样本 | 299.8 |
| 口径假象：chain 自动评的 best.pt（val loss 选在 step ~1500，近恒等态） | 308.0 |

**结论**：

1. **修正器推理期贡献 ≈ 0**（T0 vs rounds=3 差 0.1 meV）。与 §38 双探针（xyz +0.004、
   torsion +3.2 meV）三测一致：**独立模块修几何，预测不为所动**。耦合修正器线证伪封存。
2. −21.9 meV 收益全部记在骨干头上（耦合共训的鲁棒化/课程效应），但注意口径瑕疵：
   对照 299.8 是 40k 步、本 run 只 20k 步，非同配置对比。
3. **死因（双模块拓扑）**：gap 梯度穿骨干 Jacobian 到修正器路径过窄 + 骨干直通梯度捷径
   （学不变性饿死修正器，val loss 5k 步后的上行-平台即耦合张力痕迹）+ 预测头从未在修正后
   几何上训练（off-manifold 第四次验证）。
4. **教训**：本 run val loss 从 step ~1500 起单调上行，best.pt≠全程模型，此类耦合 run
   门控读数一律用 last.pt（EMA）。CoupledTrainer.evaluate 的 gap_mae 打印有列错位 bug
   （prop 12 列宽 × target_names 只 1 个名字 → 打的是 mu 列），日志里的 gap_mae 不可读。

**后续**：用户拍板转向 Uni-Mol+ 式一体化改造（修正头长在骨干上、共享参数、闭环共训），
设计见 `UniMol化改造设计.md`。

## 40. Uni-Mol+ 式一体化改造（预登记，12-03 开工）

**假设**：耦合修正器之死是双模块拓扑问题（梯度捷径 + off-manifold，§39）；把 Δτ 修正头
（~1.6M，zero-init，±30°/轮）长在 L8 骨干末层表示上、同一骨干共享权重迭代 R=3 轮、
prop loss 只在末轮自修正几何上算（闭环），能解锁修正的任务价值。

**配置**：与耦合门控（runs/coupled_rdkit8_L8_gate20k/config.json）逐项一致，唯一变量 = 一体化
（修正头位置 + R 轮骨干前向）。warm start = pretrain_rdkit8_gaponly_L8/ema_best40k.pt（**不用**
耦合 last.pt，保对 299.8 的单变量对照）。R=3（用户拍板；±30°/轮 × 2 轮仅覆盖均值 39.8°，
尾部要第 3 轮；且保 n_rounds 与耦合同配置）。

**验收门（零样本 PCQ valid 73,257，RDKit 现场构象，last.pt/EMA 口径）**：
① rounds=3 < 277.9；② rounds=3 显著优于 rounds=0（证明迭代修正在干活，非又一次骨干鲁棒化）。
附带诊断：每轮 |Δτ| 分布（读"近恒等"是否复发）。

**预测登记**：若闭环假设成立，门控 rounds=3 应显著低于 T0 且 <277.9；若复发 T0≈T3（±2 meV 内），
则"闭环能解锁修正价值"证伪，构造息税路线整体封存，回规模路线。LoRA 阶段预测：门控通过后
LoRA 132k 落点 ~110–130（税上限 35 meV）。

**免费臂**：T0（头不启用）；Δ 条件化开关（已施加 Δτ 的 sin/cos 拼进下轮键特征，主臂内对照）；
Δxyz 头（课程保护下重测坐标映射坍缩，§38 的证据不含课程，门控后串行）。

### §40a 修订：预训练数据域 QM9 -> PCQ chemberta-132k 配对（12-03，用户拍板）

用户指令："预训练就用 PCQ 子集的预训练，现在要证明坐标映射与修正有效"、
"对 chemberta 的子集做配对"。门控训练数据从 QM9 rdkit8 换成**目标域配对数据**：

- **数据资产（全部现成，§29 时代产物复用）**：`data/pcq_cache_pairs132k`
  （132,141 行，RDKit 构象，build_pair_jsonl.py 在 SDF mol 副本上现场嵌入 ->
  与 DFT **严格原子对齐**，无需图同构映射）+ `data/pcq/pairs132k_dftpos.npz`
  （DFT 坐标 sidecar，行序对齐）+ 新建 `data/pcq_cache_pairs132k_plans`
  （build_surgery_plans.py，132,141 行全覆盖，464,586 个可旋转键四元组，
  平均 3.5/分子；原子序=SDF 序=DFT 序，计划对 pos/pos_dft 同时有效）。
- **代码**：`demol/pcqpair.py`（PCQPairDataset：targets 1 列 gap(eV) pad 成 12 列、
  col4 x1000 转 meV 对齐骨干 standardizer 单位，其余列 NaN 走损失掩码——保住
  warm start 的 12 宽 prop 头；val 按行位次 1/50 切 2,643 行，cache 无自带 split）；
  `run_unified_pretrain.py --data-mode pcq`；`chains/chain_unified_gate20k_pcq.sh`
  （port 29574，watchdog + stage2 双读数，结构同 QM9 版）。
- **配置**：与 QM9 版逐项一致（L8-40k ema warm start、rounds=3、micro 64 x accum 4
  = 等效 1024、lr 3e-4、20k 步、课程 0.8/0.1/0.1、geom 1.0->0.2），唯一变量 = 数据域。
  standardizer col4 换 PCQ 统计（mean 5694.3 / std 1167.7 meV，读自 cache_stats.json）。
- **口径变化（重要）**：PCQ 版门控的训练标签已是 PCQ 域 gap，valid 读数不再与
  277.9/299.8 同口径（那两个是 QM9 预训练的严格零样本）。**主判据改为条件②
  （同 ckpt rounds=3 vs rounds=0 的 T0 消融）**；条件①参考对象改为 LoRA 监督落点
  （145.3/133.7）——PCQ 版读数应落在"QM9 零样本 299.8"与"LoRA 监督 145.3"之间，
  越靠近后者说明配对+闭环共训在目标域解锁了几何监督价值。
- **冒烟（12-03，服务器实测全绿）**：单卡 6 步 + 4 卡 DDP 30 步全通过
  （warm start 缺键=6 全是修正头；dtau 从 0 起步增长；分片 129,498/2,643 互补正确；
  final eval + final_metrics.json 正常）。**速度：~2.1 s/步（4 卡 batch 64 x accum 4，
  与 QM9 持平），单卡峰值 ~35GB / 4 卡 31-33GB，20k 门控预计 ~12h。**

## 41. PCQ 版一体化门控收官：修正零贡献实锤（T0≡T3），v1 方案判死（12-03 深夜，完成）

**经过**：19:55 换模型选择集重启（val = PCQ valid 8k 等距子样本，目标口径）后从 step 8000
续训。探针（valid 前 2000 条/EMA/rounds=3）：2500=274.4 → 6000=**270.1（谷底）** →
9000=**299.9**——~6k 步过顶，域内收益全部吐回（132k gap-only 全参域内过拟合，
gap-only(DFT) 15k 过拟合同款；step-6000 权重被 save_every=1000 覆盖，270.1 只剩记录）。
重启后新口径 val 在 8500→11600 步走平于 300–308，无继续训练价值，
**23:03 用户拍板提前停 stage1（step ~11.6k/20k），手动 stage2**
（`scripts/chains/stage2_unified_pcq_manual.sh`）。

**stage2 终判**（全量 PCQ valid 73,257 条，last.pt step 11000 EMA，
`eval_pcq_zeroshot_unified.py`，口径正确）：

| 读数 | gap MAE (meV) |
| --- | --- |
| rounds=3（修正全开） | **300.9** |
| rounds=0（T0 消融臂） | **300.9** |

每轮 |Δτ| 均值 1.07°（三轮相同），修正确实在施加但对 gap 预测零影响。
对照：RDKit8 L8-40k 骨干零样本 299.8、耦合 20k 门控 277.9。

**判决（§40a 预登记口径）**：

1. **条件②（rounds=3 显著优于 rounds=0）：失败**——T0≡T3 精确相等，修正机制推理期
   零贡献在全量 73k 上实锤（探针期 T0≈T3 已在 2500/6000/9000 三点成立，非末段现象）。
2. **条件①（落点在 299.8 与 145.3 之间且越低越好）：失败**——300.9 ≈ 骨干零样本
   299.8，配对+闭环共训 11k 步对目标域零净收益，且显著差于耦合 20k 的 277.9
   （耦合收益归因=骨干鲁棒化，§39）。
3. 训练集侧 prop MAE 盘中已到 ~120–190 meV：学得了、不泛化，经典域内过拟合；
   valid 上 |Δτ| 只有 1.07°（训练日志盘中峰值 6.88°），近恒等解在目标分布上复发。

**嫌疑归因（按嫌疑度排序，v2 设计依据）**：① 课程稀释——0.8/0.1/0.1 里只有 10%
是推理分布（RDKit→DFT），修正技能只拿到 1/8 梯度信号；且 noise=1.0 Å 是 Uni-Mol+
（0.2 Å）的 5 倍，q=0 模式从"锚定流形"变成"破坏性加噪"，可能在反向教模型别信几何；
② 闭环信用赋值弱——R=3 且 prop loss 只算末轮，第一轮修正的影响要穿两轮循环才到 loss；
③ 单头同时编码方向+幅度，方向噪声在对称惩罚下把幅度压向零（近恒等解机制假说）；
④ EMA 滞后（次要）。**佐证：Uni-Mol+ 论文消融 R=0→1 仅 ~2 meV、R≥2 无增益，
修正机制在 SOTA 实现里也是零头，大头在骨干+规模+8 构象集成。**

**下一步**：v2 方案（`UniMol化改造设计.md` v2 节，12-03 深夜定稿）——R=1 单轮 +
方向×门控幅度头（zero-init 开局恒等，±60°）+ **真值 Δτ 辅助监督**（配对手术计划里
输入输出二面角俱全，Uni-Mol+ 没用过）+ 课程 5:5（noise 0.2，删 mid-q）。
数据仍 PCQ pairs132k（变量=机制可学性；QM9+M3D 1:1 配对留作下下轮的域/量问题）。
C1 对照臂（同数据关机制）待实现。

## 附：PCQ valid gap MAE 大模型对照表

论文 Table 1/Table 4 官方数字（PCQM4Mv2 leaderboard 口径，meV；注意这些大多经过 PCQ 训练集微调，DeMol 为 PCQ 预训练零样本）：

| 模型 | valid MAE (meV) |
| --- | --- |
| MLP-Fingerprint | 173.5 |
| GCN | 137.9 |
| GIN | 119.5 |
| GIN-VN | 108.3 |
| DeeperGCN-VN | 102.1 |
| TokenGT | 91.0 |
| Graphormer | 86.4 |
| GEM-2 | 79.3 |
| GPS++ | 77.8 |
| Transformer-M | 77.2 |
| Uni-Mol+ | 69.3 |
| TGT-At | 67.1 |
| **DeMol（PCQ 预训练，零样本）** | **60.3** |

我们的线（同一 73,257 条 RDKit 构象 valid，同口径）：

| 我们的模型 | valid MAE (meV) | 备注 |
| --- | --- | --- |
| QM9-only 骨干（零样本） | 583 | 基线 |
| QM9+M3D DFT 骨干（零样本） | 263.7 | |
| QM9+M3D 纯 RDKit8 骨干（零样本） | 224.5 | §20 |
| DFT LoRA 132k（DFT 骨干） | 187.1 | 构象税 ~90 meV（holdout DFT 构象 87.4） |
| RDKit8 骨干 + 纯 RDKit LoRA | 164.5 | random 164.2，选样无影响 |
| RDKit8 骨干 + mix LoRA（§30） | 162.8 | 双构象收益在 RDKit8 骨干上仅 ~2 meV |
| **mix LoRA 132k（DFT+RDKit 双构象）** | **133.7** | 微调期最优 |
| 40k mix LoRA（§30） | 150.7 | 早停 @4.7k，分子数下限在 40k~132k 之间 |
| 全参数 mix 微调（§27） | 133.9 | 早停 @11k，容量不是瓶颈 |
| 210k mix LoRA（§29） | 135.8 | 早停 @11k，加量无收益 |
| RDKit×2 异种子双构象（§29） | 137.8 | best @5k，双构象结构本身有效 |
| DFT×2 重复行（§29） | 160.5 | 纯曝光量效应 |
| 坐标预适应 + mix LoRA（§28） | 证伪 | 表征层坐标注入无效 |
| Uni-Mol+ 官方权重（管线自检） | 69.6（实测） | 与论文 69.3 一致 |
| gap-only(DFT) 骨干 + mix LoRA（§32） | 155.4 | 多任务 133.7 大胜，DFT 域多任务必须保留 |
| gap-only(RDKit8) 骨干 + 纯 RDKit LoRA（§32） | 162.3 | ≈ 多任务 164.5，预训练仅 1.9h（1/15 成本） |
| 耦合 L8 骨干+修正器 20k（零样本，last.pt，§39） | 277.9 | T0=278.0：修正器零贡献，收益在骨干；对照 L8-40k 299.8 |
| 一体化 PCQ 版 v1（零样本，last.pt@11k EMA，§41） | 300.9 | T0=300.9：修正零贡献实锤；训练=PCQ 132k 配对+闭环共训，~6k 步过拟合 |

> **注意**：以上所有骨干（QM9-only / QM9+M3D / RDKit8 / mix55）的预训练 prop 头都是 **targets=all 多任务**（QM9 12 性质；M3D 仅 mu/homo/lumo/gap 4 列有效，其余 NaN 掩码），与论文 PCQ 预训练的"prop=仅 gap"不一致。gap-only 对照见 §31。

定位：我们低成本路线目前最优 133.7，介于 GCN（137.9）和 GIN（119.5）之间；目标 <100 meV = 进入 TokenGT/Graphormer 区间。
## 42. TauNet（τ 网）机制探针收官：键图+内坐标表示 219 meV 爆冷，闭环 τ 修正机制未达标（12-04，全链 ~20 min）

**设计**（对话定稿无中生有版；代码 demol/taunet.py + scripts/train/run_taunet.py + chains/chain_taunet_probe.sh）：
- 一张图：键中心图（线图）。键=节点（键型嵌入+键长 RBF16）；键角 θ=Fourier(4) attention bias + 线图 SPD bias(cap 8)。无原子通道、无双图（Whitney 定理背书骨架无损）。
- 一个状态：每根可旋转键的 τ(cos,sin)。坐标映射 = τ 空间逐键标量加法——地基定理（绕可旋转键刚体旋转只改该中心二面角）冒烟数值验证 1e-4，全程无坐标/Rodrigues/手术计划。
- 骨干 d256×4层×4头 ffn2 = **2.31M**；Δτ 头 zero-init ±60° 读 [中心键+两侧键表示+当前τ]；gap 头 masked-mean+linear。R=1 训练，推理可扫 rounds。
- loss 就两项：|Δgap meV| + 20·|Δτ_cum − (τ_DFT−τ_RDKit)| rad。
- 数据：pairs132k train carve 129,498 / val 行位次 1/50 切片 2,643（同分布 RDKit 输入）。
- 配置（config.json 唯一权威）：20k 步、batch 128×4 卡 DDP、lr 1e-3 线性 warmup1k→0、bf16、EMA 0.999、wd 0、clip 1.0、eval_every 500；~25 it/s，全程 ~15 min。

**读数**（val gap MAE meV，RDKit 输入；last.pt / EMA 几乎一致）：

| 臂 | 读数 | 说明 |
| --- | --- | --- |
| A rounds=0（T0） | **219.6**（EMA 218.8） | 比 124M DeMol L8-40k 零样本 299.8 低 80 meV，2.31M 参数 15 min |
| B rounds=1（机制主臂） | 218.4（−1.2） | rounds=2/3 回退（219.5/220.8），无迭代增益 |
| C rounds=0 DFT 输入（oracle） | 266.6 | 比 A **差** 47 meV：DFT 几何对该模型 OOD |
| D rounds=0 shuffle τ | 221.8 | τ 敏感度仅 +2.2 meV——模型基本 τ 盲 |
| Δτ 留出精度 | 69.9°（floor 72.8°） | train l_tau 全程走平 ~1.2 rad——**训练集都拟合不动** |

**判决**（预登记判读表）：
1. 机制未达标：B<A 仅 1.2 meV 且无 rounds 增益；税回收率分母为负（C<A）——该模型身上**不存在可回收的构象税**（它没学会依赖 τ）。
2. Δτ 修正量键图表示下不可学：train/val 双平底 = 修正量被构象采样随机性主导（ETKDG 抽中哪个 rotamer）。判读表"配对数据 τ 信号弱"结局，机制线比 v1 死得更干净。
3. **副发现（大）**：键图+内坐标表示本身是强表示——2.31M/15 min/219 meV 碾压同分布自家 124M 骨干（299.8）；且天然 τ 鲁棒（D−A=2.2），构象税在此表示上基本不存在。

**下一步候选**（待拍板）：① τ 网 scale-up（A4：dim512×8层）+ 端点原子特征（A1：一行，Whitney 充分构造）纯表示路线；② 官方口径补测 pcq_cache_v2 73,257 全量，把 219 钉进对照表；③ 机制线封存（键图表示无税可收；DeMol 骨干 v2 一体化的预期不变，但与本发现无关）。

**官方口径补测（12-04 当日，eval_taunet_pcq.py）**：pcq_cache_v2 全量 73,257 RDKit 现场构象——last A=268.3/B=266.6，**EMA A=267.4/B=265.7 meV**。切片 219.6 偏乐观 ~49 meV（chemberta-132k 子集分布 ≠ valid 分布）。265.7 仍为自家零样本口径**最好成绩**（124M 骨干 299.8 / 耦合 277.9 / 论文 60.3 / LoRA 微调 145.3 不同 regime）。

**mix50 混合输入臂 + 扰动恢复探针（12-04 凌晨，学长假设判决，runs/taunet_mix50）**：
训练输入 50% 换 DFT 几何（坐标+τ 全换、标签不动，--mix-dft-prob 0.5，其余与探针逐项一致）。

- **学长假设①（C 臂惩罚 = 训练分布专业化伪影）：成立。** 切片四臂（EMA）：A 209.6（探针 218.8，+9.2）、**C 200.0（从 +47 惩罚翻成 −9.7 优势）**、D 212.9（τ 敏感度 2.2→3.3）、B−A=+0.15（修正不再有益）。官方 73,257：**257.6（EMA）/ 258.2（last）**，比探针 265.7 再进 8 meV，自家零样本口径新纪录。
- **学长假设②（修得不够狠）：不成立，方向相反。** 扰动恢复探针（probe_taunet_recovery.py，DFT 基准注入已知 δ）：mix50 头对 τ 扰动**零反应**（rec_err ≈ δ 精确相等：δ=90° 时恢复 0.4°）——不是限幅太小，是头根本没读 τ；探针原版头也只恢复 δ=120° 中的 ~14°。且探针 rounds 扫描已显示修得越狠（24°→42°）B 越差。
- **机制死因最终定案**：真实数据里不存在"错而有用"的 τ 区制——RDKit τ = 错且对标签无信息（D−A≈2-3 meV，头预测地板 72.6°）；DFT τ = 对且无需修（注入扰动后 gap 变差最多 ~16 meV 但头不动）。修正头唯一可能的用武之地是"错而有用"，该区制不存在。
- 副产物：mix50 证明**输入混合（RDKit+DFT 双分布）本身值 ~8 meV 官方**——训练分布覆盖比修正机制重要一个数量级。

**dft100 剂量-反应第三点（12-04 凌晨，runs/taunet_dft100）**：
训练输入 100% DFT 几何（--mix-dft-prob 1.0；唯一偏离：lambda_tau=0，因 DFT100 下 Δτ 监督语义失效，已声明）。其余配置与探针/mix50 逐项一致（config.json 权威：d256×4L、20k 步、batch 128×4、lr 1e-3 线性、EMA 0.999）。

- 切片四臂（EMA）：A 320.5（RDKit 输入 OOD，惩罚 ~111 meV）、**C 203.6（分布内最好，三档最低）**、D 322.1、B−A 修 rounds 反而劣化（rounds2/3 回退 +9/+16）。l_tau 恒 ~1.47 rad（无监督）。
- **官方 73,257（RDKit 输入推理）：last 364.8（r0）/ 356.9（r1）；EMA 364.5（r0）/ 356.7（r1）**。
- **剂量-反应曲线闭合**（官方口径，推理全为 RDKit 输入）：训练 RDKit100 → 265.7；mix50 → **257.6（最优）**；DFT100 → 356.7（OOD 惩罚 ~99 meV）。单分布训练各自在分布内最好（RDKit100 切片 A 219.6 / DFT100 切片 C 203.6），混合分布在两边都不极致但官方有效集上最优——**输入分布覆盖是主效应，且 mix50 没付分布内代价**（切片 C 200.0 仍优于探针 C 266.6）。

## 43. TauNet 机制复活判决炉：detach + λτ=200 救不回闭环修正；τ 监督从重反而有益表示本身（12-04，~15 min）

**设计**（学长两条建议的判决实验；runs/taunet_detach，config.json 权威）：
与 taunet_probe（§42）逐项一致（d256×4L×4头 2.31M、20k 步、batch 128×4、lr 1e-3 线性 warmup1k、EMA 0.999、pairs132k 纯 RDKit 输入），唯一改动两条：
- `--detach-dtau-gap`（新开关）：gap loss 仍在修正后几何上算，但梯度在 τ 处截断——修正头只吃 Δτ 监督、不背预测的锅（"修正只背修正的锅"）。
- `--lambda-tau 20 → 200`：τ 项量级反超 gap 项（末段 l_tau≈0.98 rad ×200 ≈ 195 vs l_gap≈50 meV）。

**读数**（val 切片 2,643，gap MAE meV，EMA；对照 = §42 探针同表）：

| 读数 | 探针（λ20，不 detach） | detach+λ200 |
| --- | --- | --- |
| A rounds=0（纯表示臂） | 218.8 | **215.2（−3.6）** |
| B rounds=1（机制主臂） | 217.6（B−A=−1.3） | 214.6（B−A=−0.6） |
| B rounds=3 | 220.1（回退） | 215.1（回退） |
| C rounds=0（DFT oracle） | 265.6 | **261.3（−4.3）** |
| D rounds=0（shuffle τ） | 221.0 | 217.8 |
| Δτ 留出 err（r1/r3；floor 72.8°） | 69.9°/66.7° | 66.8°/62.1° |
| dtau_abs（r1/r3） | 24.1°/41.7° | **32.9°/58.0°** |
| tax_recovery（r1） | −0.028 | −0.013 |

**判决**：
1. **机制第三次判死，死法定为"学得动也没用"**：detach 摘掉预测的锅 + λτ 反超 gap 一个量级后，修正头确实更努力（dtau_abs r3 42°→58°）、Δτ 拟合确实更好（r1 69.9°→66.8°），但 B−A 仍 ≈ −0.6 meV、rounds≥2 依旧回退、tax_recovery ≈ 0。锅的归属与惩罚力度都不是死因——死因仍是 §42 定案的"'错而有用'的 τ 区制不存在"。机制线维持封存。
2. **副发现（本炉真正的产出）：τ 监督从重是免费的表示塑形器。** A/C/D 三个 rounds=0 纯表示臂同步进 3–5 meV（eval 时 Δτ 头未参与几何），收益来自训练期 Δτ 辅助监督加重对骨干表示的塑形。**归因未分离**（detach 与 λτ 同改）：detach 影响训练期 gap→τ 梯度通路，λτ 影响辅助信号强度，需单变量臂才能拆。
3. 推论：τ 网纯表示路线的当前最优配方候选 = **mix50 输入混合（+8 meV 官方）× detach+λτ200（−4 meV 切片）**，两者作用机制正交（输入分布覆盖 vs 辅助监督强度），组合臂 ~15 min 可直接冲击 257.6 纪录。

**下一步候选**（待拍板）：① mix50 × detach+λτ200 组合臂（预期官方 <257.6）；② τ 网 scale-up（dim512×8层 + 端点原子特征）；③ detach/λτ 归因分离两臂（可选，各 ~15 min）。

## 44. TauNet von Mises 混合头：p(Δτ|输入) 只比均匀分布好 0.16 nats，零高置信键——机制死因定量化（12-04，~15 min）

**设计**（学长建议"学一个高斯分布"的标准实现；runs/taunet_vm，config.json 权威）：
与 taunet_probe（§42）逐项一致，唯一变量 = `--vm-k 6`：Δτ 头改 von Mises 混合分布
（K=6 分量 logit/μ(cos,sin)/κ，zero-init 起步 = 零修正+近均匀），τ loss 从 |Δτ−真值|
换混合 NLL（λτ=20 语义变 NLL 权重）。施加量 = 混合圆均值限幅 ±60°。eval 加
E 臂（高置信选择性修正：主分量 w>0.8 且 κ>10）+ 后验锐度诊断。
踩坑：混合权重必须用 log_softmax 归一——裸 logits 不扫和，模型把所有 logit 同步
推高白赚 logK（冒烟抓获：loss 无界下探，EMA 零初始化 NLL=−0.08 ≈ 1.838−log6 精确印证）。

**读数**（val 切片 2,643，EMA，rounds=1）：

| 读数 | 探针(§42) | detach+λ200(§43) | vm-k6 |
| --- | --- | --- | --- |
| A（纯表示） | 218.8 | 215.2 | 225.3 |
| B（修正臂） | 217.6 | 214.6 | 219.6 |
| **vm_nll（floor=log 2π≈1.838）** | — | — | **1.676** |
| 主分量权重 wmax | — | — | **0.167 = 1/6（精确均匀）** |
| κ_dom | — | — | 1.6（σ≈45°，极宽） |
| **frac_conf（w>0.8 且 κ>10）** | — | — | **0.000** |
| E 臂 | — | — | 225.3 ≡ A（无键可修） |

**判决**：混合分布头给出了诚实的定量回答——**p(Δτ|键图输入) ≈ 均匀分布**，
可学信号只有 0.16 nats/键；权重一个分量都没分化出来，全数据没有一根键的后验
是尖锐的（frac_conf=0，选择性修正无从谈起）。注意 B−A=−5.7 的表象是 A 自身
退化（218.8→225.3）后的自我找补，B 仍 ≈ 探针 A 水平。"τ 在键图表示上不可学"
从定性（贴 floor）升级为定量（0.16 nats）。机制线终章。

## 45. best-of-K 构象选择探针：训练数据本来就是 basin 配对的；重采样买不回 DFT 盆地（12-04，CPU ~1 min）

**背景**（学长提议）：多采 K 个 RDKit 构象、选离 DFT 最近的，消掉"翻面/跳盆地"
的错配，再让网络修剩余的小差异。

**方法**（scripts/eval/probe_bestofk.py）：pairs132k 等距抽 2,003 行（1,775 有效），
每分子 ETKDGv3+MMFF94s 采 K=16 个全新构象，Kabsch 对齐到 DFT 算 RMSD。
踩坑：jsonl/cache 原子序 ≠ SMILES 序（cache 按元素分组），必须 VF2 图同构求映射
（初版直接比坐标，全表 RMSD~3 Å 假象，z 序抽查 20/20 不匹配抓获）。

**读数**（RMSD to DFT, Å，mean/median/frac>1.5Å）：

| 构象来源 | mean | median | frac>1.5Å |
| --- | --- | --- | --- |
| **cache 默认（rdkit-paired，现状训练输入）** | **1.658** | 1.744 | 0.629 |
| best-of-1（全新 ETKDG） | 3.687 | 3.721 | 0.997 |
| best-of-8 | 3.518 | 3.563 | 0.992 |
| best-of-16 | 3.474 | 3.530 | 0.992 |
| best-by-MMFF 能量 | 3.691 | 3.709 | 0.997 |

**判决（三条全是反直觉的硬事实）**：
1. **训练数据已经是"离 DFT 最近的 RDKit 构象"**——rdkit-paired 的含义就是 DFT 从该
   构象出发弛豫，同盆地。学长的目标在数据侧已被满足，无需任何预处理。
2. **重新采样买不回盆地**：K=16 也只能从 3.69→3.47 Å，离 paired 的 1.66 差一倍——
   ETKDG 随机抽签几乎不可能落回 DFT 所在盆地。混沌案例（DFT 跳盆地的那些）靠
   重采样也救不回。
3. **MMFF 能量做选择器完全无效**（3.69 ≈ 随机）：推理期合法协议（不碰 DFT 的
   best-by-MMFF）不存在可用信号——评测输入无法向训练分布归一化。
4. 顺带实测成本回答学长：279 ms/分子/核（K=16 含 MMFF），132k 全量 ~10 核时
   （32 核 ~19 min）——预处理本身不贵，贵的是它没用。

**推论**：真正的分布断口在**评测侧**——官方 73,257 口径用现场 ETKDG 随机构象
（~3.7 Å 级），比训练输入（1.66 Å 级 paired）差得多。这再次指向 mix50 式
"训练分布覆盖"是唯一有效对冲（§42 已验证 +8 meV 官方）。

## 46. "RDKit-only 稳定选出近 DFT 构象"判决：三路全死（12-04，CPU ~2 min）

**问题**：能否只用 RDKit（+学习选择器）稳定产出接近 DFT 的构象——推理期合法
（不碰 DFT）的构象归一化协议是否存在。

**方法**（scripts/eval/probe_conf_scorer.py）：同 §45 的 1,775 分子 × K=16
ETKDG+MMFF 构象，每构象提 12 维"DFT 偏好指纹"（MMFF/UFF 能量、交错度偏差、
酰胺/胺 N 锥高、分子内氢键数、位阻碰撞数/最近接触、回转半径、PMI 比、
可旋转键数、原子数），按分子 80/20 组切分训岭回归，测试集分子内按预测分
选构象，读真实 RMSD to DFT。

**读数**（测试集，RMSD to DFT Å，均值）：

| 选择器 | RMSD |
| --- | --- |
| 随机 | 3.630 |
| MMFF-best | 3.628（=随机，§45 复证） |
| 指纹岭回归 | **3.558（只吃到 oracle 差距的 ~30%）** |
| oracle-best（K=16 采样下限） | 3.416 |

特征权重被 rog（+0.35）/n_atm（+0.25）主导——模型只学到"紧凑构象平均更近"
（尺寸伪影），化学指纹（氢键/锥高/交错度）权重全 <0.07。

**判决（RDKit-only 构象归一化三重死刑）**：
1. **采样天花板**：K=16 的 oracle 下限 3.42 Å ≫ paired 1.66 Å——要摸到 paired
   水平估计要 K~10³ 量级，且那时选择器更认不出来。
2. **选择器不可学**：学习器只比随机好 2%，有效信号被"紧凑度"伪影吃掉。
3. **力场尺子无效**：MMFF 能量与 DFT proximity 零相关（两次独立复证）。
结论：推理期构象归一化协议不存在；评测输入的构象抽签只能由模型侧
（mix50 覆盖/ensemble 平均）吸收。预处理路线封存。

## 47. τ 网补端点原子特征（不 scale-up 拆变量臂）：官方 178.2 meV，−79.4——原子通道是最大单一杠杆（12-04，~15 min）

**背景**：§42/§43 待拍板菜单"τ 网 scale-up（dim512×8层）+ 端点原子特征"
被用户拆开拍板——**不扩大规模（仍 d256×4L 2.31M），只补 3D/原子通道**，
隔离测量"信息多了多少"。

**设计**（runs/taunet_mix50atom，config.json 权威）：与 taunet_mix50（§42）
逐项一致（d256×4L×4头、20k 步、batch 128×4、lr 1e-3 线性、EMA 0.999、
λτ=20、--mix-dft-prob 0.5），唯一变量 `--atom-feat`：键节点加两端点原子类
嵌入（atom_class 词表 0..13，两端点共享一张表求和，端点顺序天然不变；
+4,096 参数 = 2.31M→2.32M）。代码：taunet.py（bond_z collate + atom_emb）
+ run_taunet.py（--atom-feat）+ eval_taunet_pcq.py（atom_class 透传）；
链 `scripts/chains/chain_taunet_mix50atom.sh`（stage2 自动官方补测）。

**读数**（切片 = pairs132k val 2,643；官方 = pcq_cache_v2 全量 73,257
RDKit 现场构象；EMA）：

| 读数 | mix50（§42 对照） | mix50+atom | Δ |
| --- | --- | --- | --- |
| **官方 73,257 r0** | 257.6 | **178.21** | **−79.4** |
| 官方 last r0 | 258.2 | 178.67 | −79.5 |
| 切片 A（r0） | 209.6 | **149.69** | −59.9 |
| 切片 C（DFT oracle） | 200.0 | **129.66** | −70.3 |
| 切片 D（shuffle τ） | 212.9 | 153.47 | −59.4 |
| B−A（修正臂 r1） | +0.15 | +0.18 | 机制依旧死 |
| Δτ 留出 err（floor 72.8°） | ~72.6 | 70.9 | 依旧贴 floor |

**因果验证**（probe_atomfeat_causality.py，同 ckpt EMA 切片 A）：normal
149.69 / **bond_z 全零消融 2831.3** / 分子内打乱（保留成分统计、破坏位置
对应）**1021.7**——收益由"哪根键连哪类原子"承载，不是成分直方图捷径，
非口径假象。

**判决**：
1. **原子通道是迄今最大单一杠杆**：官方 −79.4 meV（对比：mix50 输入混合
   −8.1、detach+λτ200 −3~5 切片、8→12 层 −52 但那是 124M 骨干）。此前键图
   无原子通道，模型只能靠键型+键长猜化学身份；补上后"键图+内坐标"表示
   信息完备（Whitney + 端点标签）。
2. 2.32M / 15 min / **官方 178.2** 碾压自家全部零样本纪录（124M 骨干 299.8、
   耦合 277.9、τ 网 mix50 257.6），且已进入 LoRA 微调 regime 的视野
   （mix LoRA 133.7 是 132k 微调后的数，本臂零样本）。
3. 附带读数：C−A 拉大到 −20.0（mix50 时代 −9.7）——原子身份补齐后 DFT
   几何的分布内优势显影；D−A=3.8（仍近 τ 盲）；机制线维持封存。
4. 归因说明：本臂是"原子特征"单变量（规模未动），scale-up（dim512×8层）
   仍未测——若要做是下一个独立臂。

## 48. 面审计（plane_audit）：无向面间角 RDKit↔DFT 均值 18.8°/中位 7.9°——旧二面角口径的噪声被定量化（12-07，纯数据分析）

**动机**（用户 + 学长）：旧 quad-τ 用"序号最小重原子锚"定义二面角所在平面，
定义不良（锚点任意、对称多峰、近共线退化、sp3 无物理面）。新定义 = **拓扑
划面，坐标测量**：sp2/芳香原子按双键/芳香键连通成面核心（酰胺 C–N 按
羰基规则合并、其余共轭单键切开，稠环天然一体），片段 = 核心+邻居（≥3
原子，纯拓扑定成员）；LSQ 拟合出法向 + 平面度 RMS；面间键 = 两端分属两
面的非环单键，θ = 两定向法向绕键轴的夹角（三元组定签名，跨域一致）。
脚本 `scripts/eval/plane_audit.py`（+flip_debug/export + 本地
`m3d/render_plane_flips.py`），全量 pairs132k 132,141 分子 ~2.2 min。

**读数**（RDKit 输入构象 vs DFT 配对构象，全量）：

| 口径 | mean | p50 | p90 | p95 |
| --- | --- | --- | --- | --- |
| 面间角 Δθ（360° 有向，n=99,845） | 87.4° | 82.8° | 178.7° | 179.6° |
| **面间角 Δθ（180° 周期 = 无向平面）** | **18.8°** | **7.9°** | 59.2° | 74.6° |
| 旧 quad Δτ（n=453,288，同数据复算） | 72.0° | 79.5° | 156.7° | 172.0° |

- 覆盖：2.07 面/分子、0.76 面间键/分子、48.8% 分子有 ≥1 面间键；
  平面度 RMS 两域均 ~0.024 Å（面是真实对象）。退化/跳过合计 21 例。
- **179° 尖峰的解剖**（plane_flip_debug，500 分子 98 案例）：360° 口径
  48.7% 的面间键 |Δθ|>90° 且尖峰精确压 179°。Kabsch 对齐后逐原子位移
  （含 H！）显示主体是**面内 H 换侧**（酚 O–H/醛基 H 翻到轴另一侧，重原子
  纹丝不动，H 位移 ~1.9 Å）+ 2 重对称翻面——**无向平面本身没变**。少量
  真实重排存在（羧基 180° 翻转，片段位移 2.4–4.6 Å）。
- 教训存档：位移诊断必须含 H（只测重原子会把 H 换侧误判成"没动"）。

**判决**：
1. "实际上的面定义"成立且必要：同一批分子上，无向面间角差（18.8°/7.9°）
   比旧 quad-τ（72.0°）小近 4 倍——**旧口径的"二面角差 40°"（QM9 口径）
   /71°（pairs132k）里大头是定义噪声**（任意锚点 + 对称多峰 + 面内 H 换侧）。
2. 但真实长尾存在：~10% 面间键 p180 差 >59°（真实扭转态差异，共轭被
   打断/恢复），这才是 gap 关心的构象自由度。
3. 对税归因的含义：构象税"集中在二面角"的结论需要在无向面口径下重测
   （税 vs p180 Δθ 分桶）；§42/44 的"τ 不可学/p(Δτ)≈均匀"判决用的是旧
   目标，污染程度 = 旧目标中翻转/锚点噪声的份额（不小），机制线若要第
   四次开庭，目标必须换 p180 面间角。
4. 下一步候选：① TauNet 特征侧换面间角（p180 的 cos2θ/sin2θ 天然 180°
   周期不变量）+ 平面度 RMS 特征，重测 D 臂敏感度；② 税-面间角分桶重测；
   ③ 修正机制在 p180 目标下重审（VM 探针复跑）。

**12-07 补（质量门 + 弱面门后重跑全量）**：用户看图发现"有的片段接近直线"，
加两道门：① 测量质量门（两域 jointly：面内短轴 RMS ≥0.15 Å 挡近共线、
离面 RMS ≤0.25 Å 挡褶皱）——剔 3,236 面（1.2%）；② 弱面门（3 原子片段
必为 {u,v,x} 形，θ 退化为端基方位角 = H 换侧噪声源）——剔 43,167 面
（15.8%）。面间键 99,845 → **59,330**（0.45/分子，33.9% 分子有 ≥1）。
清洗后 **p180 mean 23.3° / 中位 14.1° / p90 65.3°**（不降反升：被剔的
酚/甲酰类恰是 p180≈0 的噪声键，剩下的干净通道里真实扭转差异占比更高）。
分桶：≤5° 32.8%、≤20° 57.9%、>59° ~12%。旧 quad 对照不变（72.0°）。

**12-07 再补（手性审计，chirality_audit.py，全量 132k）**：
① 点手性干净——745,119 个 sp3 立体中心符号体积两域对比，仅 15 个翻转
（12 分子，0.002%），配对数据无构型噪声。② **轴手性是抛硬币**：
|θ| 双域均 >20° 的 32,062 根面间键中 49.8% 两域手性相反（DFT 极小值
±θ 镜像简并 + ETKDG 随机抽签的必然结果）——**有向 θ/Δτ 目标自带 ~50%
符号噪声**，这是 §42/44 "τ 不可学"判决的又一层污染。③ 23.4% 分子
improper Kabsch 明显更优（镜像相关内部排布）。④ 镜像盲口径（无符号面间
角 |θ|∈[0,90°] 之差，plane_mirror_post.py）：**mean 14.9° / 中位 8.9°
/ p90 37.8°**；双扭转键子集（n=17,033）p180 39.8° → 镜像盲 18.2°，
即扭转键"差异"里约一半纯粹是手性抽签。口径层级全链：quad 72.0° →
面间角有向 82.7° → p180 23.3° → 镜像盲 14.9°，每一层商掉一类对称性。
特征侧推论：gap 是宇称偶标量，面间角特征必须用偶不变量（cos2θ、
|sin2θ| 或无符号角）；有向 θ 仅可作修正机制的过程量。注意镜像盲口径对
含 stereocenter 的分子是近似（镜像非对映异构 gap 不简并，二阶修正）。

**环境备忘**：12-07 原实例（端口 20237）平台侧卡死失联，迁移到同集群
新实例 n1（SSH 172.21.1.101:**20301**，共享 ogfs 文件系统，数据/venv
原样可见，2×A100-40G）。本机 m3d/sshx.py、sftp_put.py、sftp_get.py 已
支持 `M3D_SSH_HOST/PORT/USER` 环境变量覆盖。

## 49. TauNet 面间角臂（plane-tau）：τ 通道换拓扑划面偶不变量，官方 179.5 meV——清洗定义噪声不换收益，τ 通道本身贡献就小（12-08，n1 2×A100，~15 min）

**动机**（用户拍板 12-08）：§48 证明旧 quad-τ 口径 ~3/4 是定义噪声
（任意锚点 + 180° 周期 + 轴手性抛硬币）。若噪声是 τ 通道不值钱的
原因，换成干净的面间角特征应解锁信号（D−A 应显著 >3.8）；反之则
判决"τ 通道在此架构对 gap 贡献本就微小"，与定义好坏无关。

**配置**（显式声明，红线 §35；链 `scripts/chains/chain_taunet_planetau.sh`。
与对照 runs/taunet_mix50atom 的 config.json 逐项一致，仅三处不同）：
数据 pairs132k train carve（val_mod=50，val 2,643 对）+ 面计划
`data/pcq_cache_pairs132k_pplanes`（`scripts/data/build_plane_plans.py`，
两域质量门：面内短轴 RMS≥0.15 Å、离面 RMS≤0.25 Å、弱面门剔 3 原子
片段；产物 59,330 面间键/0.449 每分子，与 §48 清洗后审计数逐一相符，
交叉验证通过）；模型 dim=256×4L×4H ffn=2（2.32M）键型+键长 RBF(16)
+端点原子嵌入(--atom-feat)+Fourier(4) 键角 bias+SPD(8)；**τ 通道 =
[cos2θ, |sin2θ|, is_plane]**（镜像盲+180° 周期偶不变量，collate 从
当前输入坐标现场算——mix50 交换发生在 collate 后的 batch 级
tau_cs/tau_cs_dft 二选一，语义天然正确）；**rounds=0、lambda_tau=0**
（偶不变量不可加，闭环修正关闭，纯表示臂；DDP 需
find_unused_parameters=True，Δτ 头不进 loss）；训练 steps=20,000、
batch 256×2 卡（全局 512 = 对照 128×4）、lr 1e-3 warmup 1000→0、
bf16、EMA 0.999、clip 1.0、wd 0、--mix-dft-prob 0.5、seed 42。

**读数**：

| 指标 | plane-tau（本臂） | mix50atom（对照 §47） |
| --- | --- | --- |
| 官方 73,257（EMA） | **179.5** | **178.2** |
| 官方 73,257（last） | 180.0 | — |
| 切片 A（rounds=0） | 155.3 | 149.7 |
| C−A（oracle 差） | −22.4 | — |
| D−A（τ 打乱敏感度） | 1.0 | 3.8 |

**判决**：
1. **平手**：官方 +1.3 meV（噪声级），切片 A +5.6 略差。把 τ 通道从
   噪声定义换成干净定义，**没有解锁任何收益**。
2. **D−A 不升反降（1.0 vs 3.8）**：模型对干净面间角的敏感度比对脏
   quad-τ 还低。结合 §44（p(Δτ|键图)≈均匀）与 §47（−79 meV 杠杆全在
   原子特征）——**τ/面间角通道在这个键图架构里对 gap 的贡献本就
   微小，定义噪声不是瓶颈**。§42/44 的"τ 不可学"判决在干净目标下
   依然成立，且不再有"目标污染"的借口。
3. 面定义管线本身交付可用资产：build_plane_plans.py（纯拓扑成员 +
   两域质量门，132k 全量 45 s）、taunet_collate 面臂（现场算 θ，
   与 plane_audit.interplane_theta 逐角度 unit-test 一致，本地
   `_tmp_planetau_test.py`）、eval_taunet_pcq --plane-plans（评测集
   单域门）。后续若做 p180 修正机制（orbifold/商空间 loss），数据侧
   零额外成本。
4. 下一步候选（待拍板）：① τ 通道整条拆掉（纯键图+原子特征）验证
   是否无损——若是，TauNet 表示线收口；② 修正机制线要复活只能换
   商空间目标（min over 对称像 / 双角 VM），且先解决"特征都不敏感"
   的前提问题；③ 回 DeMol 骨干线（demol4l_mix50 受控臂下落待查）。

## 50. 纯 Δτ 修正器 + DeMol 裁判（闭环外"修 vs 不修"）：τ 残差 72.8→65.5° 但坐标 RMSD 1.63→2.28 Å、裁判 MAE 134.4→137.3——修正劣化实锤，病根在监督目标（12-08，n1，~35 min）

**动机**（用户拍板 12-08）：§42/43/49 的"修正零贡献"都在 TauNet 内部
闭环里测，有"gap 头对 τ 通道不敏感（D−A≈1）所以测不出"的盲区。本实验
把修正拿到闭环外：纯 Δτ 监督训修正器（不背 gap loss），修正后的**坐标**
用手术计划真算出来，交给独立裁判（DeMol LoRA）评 gap。

**配置**（显式声明，红线 §35；链 `scripts/chains/chain_taunet_tauonly.sh`）：
训练 runs/taunet_tauonly：数据 pairs132k train carve + 手术计划 quads
（旧 quad-τ 定义——修正必须可加，面间角偶不变量不能进 τ 空间加法）；
模型 dim=256×4L×4H（2.32M，--atom-feat），rounds=1，Δτ 头 zero-init
±60°；steps=20,000，batch 256×2 卡，lr 1e-3 warmup 1000→0，bf16，EMA
0.999，clip 1.0，wd 0，**--lambda-gap 0.0 --lambda-tau 20.0**（新开关，
gap 头不学习），mix-dft-prob 0（纯 RDKit 输入，mix 的 Δτ 目标失配瑕疵
不适用）。新增 `--lambda-gap`（taunet.py/run_taunet.py；顺手修 log 行
硬编码 loss 聚合漏 lambda_gap 的显示 bug）+ `scripts/eval/
apply_tau_corrector.py`（GPU 批量预测 dtau_cum → apply_corrections 坐标
手术 → sanity/correct 双模式）。裁判 = runs/pcq_lora_mix_m3d/best.pt
（133.7 meV 的 mix 微调，两种几何都见过，分布偏移最小），评测脚本
**eval_pcq_lora.py**（教训：LoRA ckpt 用 eval_pcq_zeroshot.py 会
strict=False 静默漏键，读出 QM9 尺度 5779 meV 假数）。

**读数**：

| 指标（pairs132k val 2,643 分子，EMA） | 修正前 | 修正后 |
| --- | --- | --- |
| τ 残差 mean（quad 口径） | 72.8° | **65.5°** |
| τ 残差 p50 | 80.8° | **55.5°** |
| Kabsch RMSD vs DFT mean | 1.63 Å | **2.28 Å** |
| Kabsch RMSD p50 | 1.70 Å | **2.10 Å** |

| 裁判（PCQ valid 73,257，eval_pcq_lora） | MAE |
| --- | --- |
| 原 RDKit 构象（基线复现 ✓≈133.7） | 134.42 meV |
| τ 修正后构象 | **137.27 meV（+2.85 劣化）** |

训练侧：dtau_err 留出 65.6°（零动作地板 72.8°），mean|Δτ_pred| 27.9°
——修正器确实在修，不是坍缩成恒等。

**判决**：
1. **"修 vs 不修"的终局答案：修了更差，跨模型实锤。** τ 指标账面改善
   （−7°）与几何/下游指标恶化（+0.65 Å、+2.85 meV）并存——τ 残差降
   在那些本来就大的噪声键上（对称翻面类，L1 最优预测≈中位数），而
   逐键应用时错误修正的子树旋转搬动大量原子，坐标代价超过账面收益。
2. **病根不在机制在目标**（§48 的第三层含义落成实锤）：quad-τ 监督
   目标 ~3/4 是定义噪声（任意锚点、面内 H 换侧、轴手性抛硬币），在此
   目标下训练的修正器学到的是噪声中位数 + 少量真信号。§42/43/44 的
   机制判死可以追加这条外证：即使 gap 头对 τ 敏感，这条监督路径的
   修正质量天花板也是负收益。
3. 修正机制若要复活，**唯一良态路径** = 面间角商空间目标（59,330 根
   干净面间键，镜像盲/180° 周期已在目标层商掉对称性）+ 商空间 loss
   （min over 对称像或双角 VM）+ 坐标手术只在面间键上做。特征侧
   （§49 已交付）与手术侧（本节交付）都现成，缺的是"不可加偶不变量
   怎么指导旋转"的 loss 设计——先只做"是否该动"二分类+幅度回归的
   保守版也值得试。
4. 环境备忘：n1 实例 GPU0 被同宿主机其他容器占满（36GB/100%，ps 不
   可见），本次起评测/训练一律先 nvidia-smi 选空卡。

## 51. 内坐标目标分层残差审计（ic_audit）：键长 ~0.01 Å、键角 ~1.5°、面间角 10-18°（中位）——信号分层与学长方案一致，sp/sp3 层几乎没得修（12-08，n1，全量 132k，5 min）

**目的**（用户拍板）：三层修正目标（sp 键长 / sp3 键角 / sp2 面间角）
各自的 RDKit↔DFT 残差信号量分开统计；同时把面的成员原子全量落盘备查。
脚本 `scripts/eval/ic_audit.py`，产物 `data/pcq/ic_audit.{json,npz}`
（npz 含全量平面 ragged：成员原子/核心长度/keep/kind）+
`ic_audit_planes_sample.json`（人读版，逐面列原子）。

**键长 |Δr|（Å，主流组）**：全部 ≤0.02。X-H 0.002（"oth"=H 无杂化标记）；
sp 相关最小（t|sp-sp p50=0.0024）；sp3-sp3 单键 p50 0.0068-0.009；
sp2/芳香相关 0.009-0.019。**键长层（sp 层）没有可修的信号。**

**键角 |Δ∠|（°，中心杂化 | 邻居组成 | 环）**：sp3|XX|open mean 2.01 /
p50 1.52 / p90 4.35（n=707k）；sp2|XX|open mean 2.35；芳香环内角最准
（arom|XX|ring p50 0.67）；H 相关角 p50 ~1.0。**键角层（sp3 层）残差
中位 ~1.5°**——存在但小（1.5° @1.5 Å ≈ 0.04 Å 位移），修正收益上限
低。注意小样本组 oth|XX|ring（n=3,334，非常规杂化中心）mean 11.2°
有重尾，未来若修键角可定向处理。

**面间角（p180 °，按面型）**：arom-arom mean 26.4/p50 16.6（n=5,161，
信号最强，联苯型真实扭转态差异）；arom-sp2 24.0/14.8（n=28,084）；
arom-carbonyl 20.3/9.9；sp2-sp2 26.2/17.7。**真实信号集中在面间角层，
量级是键角层的 10 倍。**

**平面组成**（273,007 片段，keep 226,658）：kind = sp2 124,582
（keep 64.4%）/ arom 91,488（99%）/ carbonyl 56,937（98.2%）；尺寸
众数 12（苯环+6 邻居）、5/4/6（小核心+邻居）；核心尺寸众数 1/2/6
（孤立 sp2 原子 / 双键对 / 芳香环）。剔除样例复核 = 3 原子 {O,C,C}
弱面（弱面门符合预期）；sp2 类 keep 率低的主因是弱面门+褶皱门。

**判决**：学长三层分工得到数据背书——sp 层（键长）无信号不修；
sp3 层（键角）信号 ~1.5° 可修可不修；面间角层是真实构象差异的主载
体（p50 10-18°）。修正器若复活，优先级 = 面间角商空间目标 ≫ 键角
≫ 键长；键角可作为低风险辅助项顺带加（目标天然良态）。

## 52. TauNet 面间角修正器（planecorr）：修正器精确收敛到零动作——镜像盲偶特征使轨道 loss 对 δ 精确平坦（数学可证的死法）；修复方向 = 有符号 sin2θ（12-08，n1 2×A100，~30 min）

**目的**（用户定稿设计，"如果是人怎么修"）：模型要能看到面、loss 要能
指导修——基准面相对测量（θ 本身就是相对量）+ 链式修正（多轮 =
"第三相对第二"的向量加法）+ 对称性由 loss 商掉（不显式枚举对称像）。
相对 §49 plane-tau（纯表示，平手）的增量：① 状态 = 有向面间角 θ
（τ 空间精确可加，θ_new=θ+δ，§50 手术工具验证）；② 面描述符 x8 落在
面间键节点（尺寸/核心长/芳香/羰基，纯拓扑，build_plane_plans.py 新增
frag_meta.npy，两个 pplanes 目录 12-08 重建）；③ 同面注意力偏置
same_plane（Embedding(2,1) 加进 attention bias）；④ 监督 = 轨道 loss
|α(θ_final)−α(θ_tgt)|，α=|wrap_p180 θ| ∈ [0,90°]（商空间坐标，
min-over-images 的闭式等价，本地随机 10k 组验证 max_diff 1e-7）；
⑤ rounds=3 闭环修正。配置与 taunet_planetau 逐项一致，唯一变量 =
rounds 0→3 / lambda_tau 0→20（+同面偏置/面描述符两个新输入通道）。
链 scripts/chains/chain_taunet_planecorr.sh（OUT=runs/taunet_planecorr，
port 29586，steps=20000，batch 256×2，mix50，atom-feat，EMA 0.999）。

**冒烟卫生检查（60 步，2 卡 DDP）**：全臂无 NaN；orbit_floor_deg =
14.878 与 §48 审计镜像盲均值 14.9° 精确吻合（θ_in/θ_tgt 数据链路
口径正确实锤）；dtau_abs 随 rounds 线性长（修正头在动）。本地单测
_tmp_planetau_test.py 全绿（collate θ/偶不变量 vs plane_audit 权威
定义 6 角度、same_plane/plane_desc/tgt_mask、zero-init 恒等、轨道
loss 初值==地板、head_dtau 梯度通路、轨道等价性、_shuffle_rows）。

**成功判据**：val 轨道残差 dtau_err_deg << orbit_floor_deg（14.9°）；
随后 DeMol 裁判（复用 §50 apply_tau_corrector + eval_pcq_lora 管线）
判"修 vs 不修"的 gap 端效果。

**结果**（runs/taunet_planecorr，final_metrics.json + eval_pcq_valid{,_ema}.json）：
val 切片 last/ema A=152.1/151.7，C=133.4/133.1，D−A=+1.4；
**dtau_abs=0.011°（终态），dtau_err=14.874° ≡ orbit_floor 14.878°——
修正头精确学到"什么都不修"**；train l_tau 全程 0.127~0.132 rad ≈
mix50 零动作期望 0.5×0+0.5×14.9°（训练集上也没学）。官方 73,257：
180.75（last）/ 180.22（ema），rounds0 ≡ rounds3；表示端与 planetau
179.5 / mix50atom 178.2 平手。闭环修正第四次判死。

**死因（这次可证）**：特征 [cos2θ, |sin2θ|] 是偶函数（镜像盲），模型对
镜像对 (θ,α_t)/(−θ,α_t) 只能输出同一个 δ；两者轨道 loss 之和
|α(θ+δ)−α_t|+|α(−θ+δ)−α_t| 在 |δ| 小于镜像距离时**精确常数**
（例：θ=±30°→α_t=10°，(20+δ)+(20−δ)≡40）——梯度恒零，不是学不到，
是无梯度可学。输入态的符号（sin2θ 的符号）被特征层扔掉了，而它恰恰是
"该往哪边修"的唯一信息源。§48 的 50% 符号噪声在**目标侧**（已由商
空间 loss 正确商掉），输入侧符号是可观测状态（orient_normal 拓扑定向
确定），不是噪声。

**修复方向（一行改动，待拍板）**：_forward_plane 里 sin(2θ) 去掉 abs
——[cos2θ, sin2θ] 是 180° 圆周的忠实坐标，镜像对由此可分，方向可学；
目标侧轨道 loss 不变。θ 状态/可加性/同面偏置/面描述符全部保留。

## 53. planecorr_sgn（有符号验证）+ 面偏好边际分布统计：系统性偏好存在（DFT 更共面 −6.8°），mix50 零和才是修正器塌零的配方级死因（12-08，n1）

**sgn 版收官**（runs/taunet_planecorr_sgn，唯一变量 = sin2θ 去 abs）：
dtau_abs 终态 0.05°、dtau_err 14.90° ≡ 地板、tax_recovery≈0、官方
181.07（last，rounds 无关）。镜像盲平坦（§52）是真但不是主因——
符号还回去照样零动作。

**面偏好统计**（scripts/eval/plane_pref.py，全量 132k / 59,330 面间键，
α=|wrap_p180 θ|，产物 data/pcq/plane_pref.{json,npz}）——回答用户
"RDKit 与 DFT 的面偏好统计过没有"：
**ALL：mean 25.8°(RDKit) → 19.1°(DFT)，系统性位移 −6.8°；p50 13.1→7.0°；
DFT 在 [0,10°] bin 堆 54.4% vs RDKit 47.1%。DFT 系统性更共面（共轭
稳定化），RDKit ETKDG 扭转规则系统性更扭。** 分类位移：
carbonyl-carbonyl −11.5°（n=878）、sp2-arom −8.2°（最大组 n=28,084）、
sp2-carbonyl −7.1°、sp2-sp2 −6.5°、arom-carbonyl −4.7°、
arom-arom −4.0°（联苯型 p50 26.0→24.8 几乎不动，位阻主导，化学合理）。
配对残差 mean 14.9°/p50 8.9° 与 §48 精确复现（口径自洽校验 ✓）。
系统性成分（~7°）约占配对残差（~15°）的一半不到，其余是逐样本散布。

**修正器塌零的配方级死因（替代"目标不可预测"假说）**：mix50 下
一半样本输入=DFT 几何且目标≡输入，任何移动被 τ loss 罚（V 形零点
回拉，斜率 +1）；RDKit 半边的"往共面修"收益只有系统性方向分量
（~0.3 净斜率，因逐样本散布方向互抵）。两半精确抵消 → δ=0 是混合
均衡。加上两边际分布重叠太厚（[0,10°] bin 47% vs 54%），模型无法
可靠分辨当前输入来自哪个分布。**不是无可学，是配方毒死了学习信号。**

**待拍板修法**（按成本排序）：
① 查表修正器（零训练）：评测构象按面型把 α 往 DFT 偏好压
（α→α−shift_类，clip≥0，方向=−sign(θ_in)），面间键子树旋转手术
（§50 工具），直接过 DeMol 裁判——验证系统性偏好能否兑现成 gap；
② τ loss 掩码版 planecorr（~40 min）：mix50 保持（gap 端分布覆盖
不动），轨道 loss 只在 RDKit 输入样本上算（sw 掩码），均衡点移到
条件中位修正量。预期判据：dtau_err 14.9° → ~13°（系统性成分兑现），
跌破则还有上下文可学成分。

## 54. 查表修正器判决：系统性偏好兑现成几何（轨道残差 14.9→11.0°）但裁判打平（134.82 vs 134.42）——修正路线正式封存（12-08，n1，CPU 20s + GPU 4.5min）

**方案**（§53 待拍板①，用户拍板"试试看"）：scripts/eval/plane_table_correct.py
——零训练，per 面型 x α_in 10° bin -> median(α_t) 查表（plane_pref.npz
拟合，bin<20 样本回退面型中位），面间键轴子树旋转手术（Rodrigues +
BFS 树边校验，绕轴 +φ => θ+φ 约定）。

**sanity（pairs132k val 2,643 分子，944 个有面间键，1,171 处修正）**：
轨道残差 mean 14.88° -> 11.00°（-26%）、p50 8.71° -> 5.41°（-38%）；
Kabsch RMSD 1.592 -> 1.594 Å（不动）；手术自校验 max 误差 1.4e-5°
（符号约定与子树独立性精确成立）。

**裁判（PCQ valid 73,257，eval_pcq_lora + pcq_lora_mix_m3d/best.pt，
对照 §50 基线复现 134.42）**：修正版 cache data/pcq_cache_v2_planefix
（45,408 处旋转、3,173 跳过）= **134.82 meV（+0.40，打平）**。

**判决**：系统性偏好（DFT 更共面，§53）真实存在且可精确兑现成几何，
但 gap 端几乎零兑现——远好于学习式修正的 +2.85 劣化（§50），但同样
无收益。结论闭环：构象税在逐样本/系统性两个层面都不可追回（目标
不可修 + 修了对 gap 也无感），**修正路线（推理期）正式封存**；
构象税对策 = mix50 分布吸收 + 表示增强（§47 路线）。面间角工具体系
（划面/θ/手术/查表）留作测量与手术资产。

## §55. DFT 裁判翻案 §54 + planecorr_mskanneal（DFT 定方向 + 余弦退火 + msk）：修正机制复活、DFT 裁判下学习式修正 −4.0 meV 优于查表，但官方绝对值仍逊纯表示（12-08，n1 2×A100，训练 ~36 min + 评测）

**背景与用户拍板（12-08）**：§53 诊断 mix50 零和绞杀修正器（DFT 半监督
目标≡输入罚动，抵消 RDKit 半收益）后，用户拍板三合一修复并新增裁判要求：
① **DFT 定方向**（方向固定为 DFT 系统性共面偏好 −sign(wrap_p180 θ)，§53
统计 6 类面全负偏 −4.0~−11.5°）；② **步长余弦退火**（先大修后小修，
单步上限 60°→10° 随 20k 步余弦衰减，幅度=上下文条件化 sigmoid∈[0,1]×cap）；
③ **loss 只对 RDKit 输入**（msk：tau_sup_mask=(~sw)&theta_tgt_mask）；
④ **评测只用全 DFT 训练的 DeMol 做裁判**。⚠️ ①②③ 三变量同改（用户
显式指令），对照 sgn 181.07 归因需注明；④ 用现成 pcq_lora_dft132k2x
（§48 DFT 域 LoRA，训练输入全 DFT 构象；底座 qm9_m3d 亦 DFT 几何预训练，
多任务版 prop 头，引用需注明）。

**① DFT 裁判基线：翻案 §54 的"打平"判决**。同一批 pcq_cache_v2 valid
73,257，两裁判对照（`runs/judge_dft132k2x.log`）：

| 几何 | RDKit 裁判 pcq_lora_mix_m3d（§54） | DFT 裁判 pcq_lora_dft132k2x |
|---|---|---|
| RDKit v2（不修） | 134.42 | 158.27 |
| §54 查表 planefix | 134.82（+0.40 打平） | **154.73（−3.54 改善）** |

**§54"修了对 gap 也无感"是裁判口径假象**：RDKit 训练的裁判对修正后
（近 DFT）几何 OOD，看不见收益；换全 DFT 训练裁判，同一个零训练查表
修正立刻显出 −3.54 meV 真实改善。**修正路线的系统性成分对 gap 有收益，
§54 封存判决需翻案**（推理期修正并非无感，而是此前用错了裁判）。

**② mskanneal 臂配置（显式）**：taunet_planecorr_mskanneal，键图
transformer dim256×4 层×4 头 ffn2（~2.32M），**plane-tau + plane_dir_dft**
（方向固定 −sign(wrap_p180 θ)、幅度 head_dtau sigmoid×cap、零初始化→
起步半幅 30°），**max_dtau 60° 余弦退火→10°**（20k 步，评测用终态 cap），
rounds=3 链式闭环；数据 pairs132k（132,594 对）+ pplanes（59,330 面间键），
mix-dft-prob 0.5、atom-feat、**tau_sup_mask=msk（只 RDKit 半）**；
20k 步、batch 256×2 卡、lr 1e-3 warmup 1000 线性衰减、wd 0、λτ 20、
λgap 1、grad-clip 1.0、EMA 0.999、bf16、seed 42。tmux taunet_pmska，
chain `scripts/chains/chain_taunet_planecorr_mskanneal.sh`（stage1 训练→
stage2 官方评测→stage3 手术 sanity+correct→stage4 DFT 裁判）。

**③ 机制复活：摆脱 sgn 塌零**。冒烟 60 步 dtau_abs 11.4°≫0（sgn/mix50
是 0.0°），loss_tau 0.22→0.17 在降。val 切片终判（2,643，last/ema 一致，
`final_metrics.json`）：

| rounds | A（不修） | B（修正） | B−A | dtau_err | tax_recovery |
|---|---|---|---|---|---|
| 0 (T0) | 161.3 | 161.3 | 0 | 14.88°(地板) | 0 |
| 1 | 161.3 | 156.9 | −4.4 | 12.1° | 0.167 |
| 2 | 161.3 | 154.1 | −7.2 | 10.2° | 0.271 |
| 3 | 161.3 | **152.8** | **−8.5** | **9.06°** | **0.318** |

C 臂（DFT oracle 天花板）=134.7，构象税 A−C=26.6 meV，修正回收 32%。
轨道残差 14.9→9.1°、dtau_abs 9.7°（修正器真在动）。tax_recovery 中段
峰值 0.615（cap~50°）→终态 0.318（cap 10°）= 退火预期（幅度变小但更
精准，B−A 收益不掉）。**官方 73,257**（`eval_pcq_valid*.json`）：
last rounds0=190.41 / rounds3=**181.92**；ema rounds0=190.43 /
rounds3=**181.63**——修正 T0→B **−8.8 meV**（与 val −8.5 一致）。

**④ DFT 裁判判学习式修正（stage4，关键）**：mskanneal 修正版
pcq_cache_v2_planefix_mskanneal 经 DFT 裁判 = **154.26 meV**，vs RDKit
不修 158.27 = **−4.01 meV**，**略优于零训练查表的 −3.54**——上下文
条件化幅度（sigmoid×cap）比固定 0.7×δ 查表更精准。学习式修正路线在
DFT 裁判下确认有收益且优于查表。

**⑤ 官方绝对值定位（诚实负面）**：mskanneal 官方 rounds3 = 181.6（ema）
≈ sgn 181.07，**仍逊于纯表示 mix50atom 178.2 / planetau 179.5**。原因：
本臂 gap 头在 rounds=3 修正后几何上闭环训练，纯表示底噪（T0=190.4）
比纯表示臂高 ~12 meV，修正回收 −8.8 后净绝对值仍落在 181 档。**面间角
修正对 gap 的绝对贡献有限**（呼应 §49 plane-tau 179.5 vs 178.2 平手）：
机制复活、DFT 裁判下有收益，但不足以在官方 RDKit 裁判口径下超越纯表示
纪录。τ/面间角信息主要价值在表示侧与 DFT 域评测，不在推理期修正刷榜。

**⑥ 手术 sanity 与资产**（`plane_corrector_sanity.json`，EMA，val 2,643）：
轨道残差 mean 14.878→9.090°（p50 8.711→4.605）、Kabsch RMSD 1.5922→
1.5934 Å（坐标不失真）、手术自校验 max **2.16e-5°**（Rodrigues 符号
约定精确）、n_applied 1267 / n_skipped 2。新工具
`scripts/eval/apply_plane_corrector.py`（sanity/correct 双模式，支持
--split-id 吃 holdout）；修正版 cache `data/pcq_cache_v2_planefix_mskanneal`；
holdout 面计划 `data/pcq_cache_holdout_rdkit_pplanes`（68,797，单域门）。

**⑦ holdout 三方对照（收官，同分子配对消组成差异）**：DFT 裁判评
holdout 三几何（68,797 行对齐，split 全 0 用 --split train / --split-id 0，
chain_holdout_dft_judge.sh，`runs/holdout_dft_judge.log`）：

| 几何 | DFT 裁判 MAE (meV) |
|---|---|
| DFT（域内天花板） | **84.64** |
| RDKit（OOD 地板） | **158.70** |
| RDKit + mskanneal 修正 | **155.35** |

修正 **−3.35 meV**，修正版落在天花板与地板之间（向 DFT 域移动的直接
证据，与 pcq_cache_v2 的 −4.01 同量级一致）。但 holdout 构象税高达
**74.06 meV**（158.70−84.64，holdout 分子更大更多样），修正只回收
**4.5%**——再次印证系统性可修成分只占税的小头，逐样本噪声占大头。
修正版 cache `data/pcq_cache_holdout_rdkit_planefix_mskanneal`
（applied 30,096 / skipped 123）。

**结论**：(a) **DFT 裁判翻案 §54**——推理期系统性修正在 DFT 裁判下
有收益（查表 −3.54 / 学习式 −4.01 meV），此前"打平"是 RDKit 裁判 OOD
假象；(b) **msk+DFT 定方向+退火三合一复活修正器**（摆脱塌零，val/官方
B−A −8.5/−8.8 meV，tax_recovery 0.32，残差 14.9→9.1°）；(c) 但**官方
绝对值 181.6 仍逊纯表示 178.2**，面间角修正不足以刷榜，价值在表示侧
与 DFT 域；(d) 三变量合并归因待拆（如需定位主因，可跑纯 msk 单变量臂
chain_taunet_planecorr_msk.sh 对照）。**待拍板**：① 是否拆单变量归因；
② 修正路线定位改为"DFT 域评测/表示增强"而非推理期刷榜；③ holdout
三方补全后是否进一步验证 DFT 域收益。

## §56. 双图（原子图+键图）+ 大胆 cap（60→30）面间角修正臂 taunet_dual_msk：官方突破 181 档逼近纯表示纪录 178.2，收益主因在表示侧（12-08，n1 2×A100，训练 ~77 min + 评测）

**用户拍板（12-08）**："加入原图（原子图）双图、修二面角（**=面间角**，
用户澄清）、双图同时更新、退火简单推一推不要太小让它大胆修、tau 只修
rdk、用 demol 评测"。= §55 mskanneal 基础上**只动两变量**：① **双图
atom_graph=True**（键图 self-attn + 原子图 self-attn + 双向 cross-attn
逐层协同更新，`_encode_dual`；补单键图丢掉的非键三维上下文——位阻/氢键/
穿空间共轭；gap/Δτ 头仍读键图保持口径）；② **cap 余弦退火 60→30°**
（mskanneal 60→10 太保守，中段 B−A −11.3 > 终态 −8.5）。保留面间角商
空间 + plane_dir_dft（DFT 定方向）+ msk（只修 RDKit）+ mix50 + atom-feat。

**配置（显式，红线 §35；config.json 已核对）**：dim256×4L×4 头 ffn2，
**atom_graph=true / plane_tau=true / plane_dir_dft=true**，rbf16 th-fourier4
spd-cap8，max_dtau 60→**cap_end 30**，rounds3，**n_params 8.65M**（双图比
单图 2.32M 重 3.7×：原子图 4 层 + 双向 cross-attn 8 模块）；20k 步
batch256×2 卡 lr1e-3 warmup1000 线性→0 wd0 λτ20 λgap1 mix-dft-prob0.5
grad-clip1 EMA0.999 bf16 seed42；pairs132k+pplanes（59,330 面间键）。
DDP 需 `find_unused_parameters=True`（双图末层 cross_ab 输出被丢弃产生
未用参数，已修 run_taunet.py）。tmux taunet_dual，chain_taunet_dual_msk.sh。

**① val 切片终判（2,643，last/ema 一致）vs mskanneal**：

| 指标 | mskanneal（§55） | **dual_msk** |
|---|---|---|
| B−A（修正收益） | −8.5 | **−12.6 meV** |
| B 绝对（修正后） | 152.8 | 152.6（持平） |
| A（T0 不修底噪） | 161.3 | 165.2（更高 +3.9） |
| C（DFT oracle 天花板） | 134.7 | **131.3**（双图改善表示） |
| tax_recovery | 0.318 | **0.372** |
| dtau_err | 9.06° | **8.48°** |

last rounds3：A165.494 B152.723 C131.308，dtau_err8.513 dtau_abs11.833
tax_recovery0.374；ema：A165.179 B152.576 C131.341 dtau_err8.480
tax_recovery0.372。**大胆 cap + 双图确实"多修了"**（B−A −12.6 > −8.5，
残差更低、回收率更高），双图也抬高表示天花板（C 131.3 < 134.7）。**但
val 绝对 B 持平**（152.6 ≈ 152.8）——T0 底噪更高（A 165.2），多修收益
正好填底噪差。

**② 官方 73,257 突破（关键正面）**：last rounds0=193.88 / rounds3=**179.44**；
ema rounds0=193.31 / rounds3=**178.91**。**修正 T0→B −14.4 meV**（ema，
mskanneal 仅 −8.8）。**dual_msk 官方修正后 178.91 ≈ 纯表示纪录 mix50atom
178.2，打破 mskanneal/sgn 的 181 档**——修正路线首次推到表示纪录档。
注意路径不同：mix50atom 是 rounds0 纯表示（T0=178.2），dual_msk 是
T0 更差（193.31）+ 大幅修正（−14.4）落到 178.91。

**③ DFT 裁判判几何修正质量（stage4）**：dual_msk 修正版
pcq_cache_v2_planefix_dual_msk 经 DFT 裁判 = **154.13 meV**（vs RDKit
158.27 = −4.14，≈ mskanneal 154.26）。**几何修正质量与 mskanneal 持平**
——官方突破主要来自**表示侧**（双图改善 gap 头/特征），不是几何修得
更好。这与 ① C 天花板下降一致：双图的价值在表示，不在手术几何。

**④ 手术 sanity**（EMA，cap30，val 2,643）：轨道残差 mean 14.878→**8.480°**
（p50 8.711→4.053）、Kabsch RMSD 1.5922→1.5937 Å（不失真）、自校验
max **1.54e-5°**、n_applied 1259 / n_skipped 10。

**⑤ holdout 三方（dual_msk 修正版，15:46 完成）**：DFT/RDKit 基线同 §55⑦
（84.64 / 158.70，同裁判同几何，68,797 分子）；dual_msk 修正版经
chain_holdout_dual_msk.sh 手术+裁判 = **155.16 meV**（vs RDKit −3.54，
略优于 mskanneal 修 155.35 的 −3.35；税 74.06 回收 4.8%）。修正版 cache
`data/pcq_cache_holdout_rdkit_planefix_dual_msk`。**holdout 复证：几何修正
质量 dual_msk≈mskanneal（略好 0.19 meV），系统性成分占小头**——与主链
DFT 裁判 154.13≈154.26 一致，官方突破主因表示侧而非几何。

**结论**：(a) **双图+大胆 cap 把官方修正后推到 178.91 ≈ 纯表示纪录 178.2**，
突破 §55 的 181 档——修正路线不再"绝对值逊纯表示"；(b) **收益主因在
表示侧**：双图抬高 C 天花板（131.3<134.7）、改善 gap 头，DFT 裁判几何
修正质量持平（154.13≈154.26）；大胆 cap 贡献"多修"（B−A −12.6/官方
−14.4）但几何质量没超 mskanneal；(c) val 绝对 B 持平因 T0 底噪更高，
多修填底噪差；(d) **两变量（双图/cap30）归因待拆**——官方突破疑似双图
（表示侧）主导，cap30 主导多修幅度，需单变量臂确认。**待拍板**：① 拆
单变量（纯双图 cap10 / 纯 cap30 单图）定位主因；② 双图表示增强是否
独立成臂（不修几何，纯 rounds0 看官方能否 <178.2）。（holdout 已补全
155.16，几何质量≈mskanneal。）
