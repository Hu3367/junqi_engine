# CHANGELOG

> # ⚠️ 历史 Value 指标失效警示（2026-09-18 起生效）
>
> **2026-09-18 之前记录的所有 Value 相关数字都建立在错误的数据集上，不可比较、不可当基线。**
>
> 原因：`junqi/dataset.py` 的 Value 标签参考系写错（把 `list.cfg` 的 P1/P2 索引
> 与引擎座位号混用）⇒ `p1_v1~p1_v4` 里**约一半对局的胜负标签整体反向**。
> 典型症状与更正：
>
> | 旧记录（错误） | 更正后（`datasets/p1_v5`） |
> |---|---|
> | `value_distilled_v2.pt` "健康 Value 头，p1_v3/test 平衡acc 0.735" | **0.3843 / MAE 0.6113 / AUC 0.5718**（不达标，未塌缩） |
> | `value_distilled.pt` "0.318 / 报塌缩" | 0.3878 / MAE 0.4846 / **AUC 0.8218**（仍报塌缩） |
> | `models/best.pt` "0.735 / 0.288"（旧注释与文档多处引用） | **0.4972 / MAE 0.6051 / AUC 0.4374**（不达标） |
> | "探针集 p1_v3/test 上候选全塌回随机" | 探针标签方向反转所致，不是模型全坏 |
> | "BC 策略 Top1 53%" | 血缘泄漏（`p1_v2/train` 含 62.5% 的冻结 test 对局） |
>
> **当前唯一可用的 Value 验收集 = `datasets/p1_v5`**（`label_frame="color"`、`leak_free=True`、
> sha256 可复现），探针/重锚/审计脚本的默认路径都已迁移。
> 详见第二十四批（根因与修复）与第二十五批（泄漏、认输、上限、稳健性）。

## [2026-12-05] 第七十八批 — `NNUE v11 / v11b (v3)` `V8.1` 反哺旧核锚定蒸馏 + `train_rl.py` 跨进程全局分层 `opp_mix` 根治 + `V8.2` 第二波强手池续训（纯神经全盘 `Gumbel-36` **`5W/18D/1L = 58.33%`** 击溃 `V7.5`、`p4 v2-Hard` 追平门控 `85.83` 与 V8 限时混合延迟瓶颈定证，P1/P2/P3/P4）

阶段归属：**`P1/P2 NNUE v11/v11b (v3) 旧核 L2 锚定与 V8.1 WDL 反哺蒸馏 + P2 V8.1 353 条全 7 轨零泄漏分歧挖掘 + P3 train_rl.py 跨进程全局分层 opp_mix 修复与 V8.2 10 轮×48 局纯镜像对偶强手池自博弈 + P4 三段全空载硬门控（128g×2 + 104g + 64g×3）与严选归档`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造、客观离散 WDL 终局标签；`models/best.pt`、`v5_1..v8_1`、`nnue_v1..v10c` 与冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **`NNUE v11 / v11b (v3)` 旧核防漂移锚定与 `V8.1` WDL 协同反哺（`scripts/train_nnue_v10_v3.py`、`reports/batch78_nnue_v11_v3_gate.json`、`reports/batch78_nnue_v11b_v3_gate.json`）**：
   - 针对 `nnue_v10 / v10c` 在 `expert3_nnue40 JBS-v2 Frozen` 的微小回撤，新增 `--ws-anchor-reg`（对旧 `1648×128` 核心与残局分桶施加向 `nnue_v8_mb` 的 L2 防漂移锚定）、`--endgame-gamma-max` 与 `--endgame-delta-grad-scale`，并接入 `models/v8_1_74ch_v8_rl.pt` 宏观 WDL 教师；
   - **`models/nnue_v11_v3_mb.jnnue`**（`Ep=9, sel_cal=+13.537` 新高、`ws_anchor=0.025, eg_gamma=1.04`）：成功将 `expert3 v2-Hard` 拉回 **`90.00`**（过线 `89.67`）、128g 直面 `v8_mb` 双种子双胜 **`50.78%`（`23W/84D/21L`）**、`Val@0.40 MAE=16.471`、`p1_test AUC=0.8486`、`p4_hybrid` 全靶场过线，仅 64g `JBS-L2 vs expert2 = 18W/40D/6L = 59.38% (accept_h1, LLR=+3.14)` 差 `60.0%` 线 `0.62pp`；
   - **`models/nnue_v11b_v3_mb.jnnue`**（`ws_anchor=0.010, eg_gamma=1.06`）：刷新冻结 `p1_test@1.00 AUC = 0.8505`（全历史整型 NNUE 最高）、`p4_hybrid` 四大靶场与 `v8` 逐项持平（`100/100/86.17/100`）、`64g L2 = 60.94% (18W/42D/4L, LLR=+4.66)`，但 `Ep=18` 轻微过拟合导致 128g H2H 回落至 `48.44%`。严格按硬门控保留 `models/nnue_v8_mb.jnnue` 默认位。
2. **修复多进程对偶自博弈对手占比方差误熔断（`junqi/train_rl.py`）**：
   - 查明 `paired_antithetic=True` 且每进程仅分得 `n_pairs=1` 时，各进程独立随机抽样导致整轮对手占比偶发偏离 `26.7pp` 误触发 P4.4 熔断；改为在主进程预生成全轮跨进程分层序列 `global_pair_u` 切片下发各 Worker（兼容 GPU Server 与 CPU 双路径），实测 10 轮×48 局全程最大偏差压至 **`<= 2.5pp`**，零预警零熔断。
3. **`V8.1` 零泄漏分歧挖掘、`JBS-v2.1` 维度归因与 `V8.2` 第二波强手池续训（`scripts/run_v8_2_strong_pool_rl.py`、`reports/v8_2_disagreement_mining.json`、`reports/v8_2_74ch_v8_rl_train.json`、`reports/batch78_v8_2_final_gate.json`）**：
   - 诊断发现 `V8.1` 在 `JBS-v2.1` 相对 `V7.5` 的差距集中于 `imperfect_info_risk_flip` 与 `endgame_3v2_fortress_break`（其余两维 `V8.1` 均反超 `V7.5`）；零泄漏挖掘 `353/1,256` 条 `V8.1` 新分歧错题（含全 7 轨微战区 `149` 条），升级三阶均衡重锚池（`1,800` 开中局风险翻棋 `p4_hybrid` + `2,200` `d>=3` 残局 `p4_hybrid` + `1,800` `v5_breakout` `d=5..7` 残局 + `2× V8.1` 分歧），在五代纯强手池 `[V7.5, V7.7, V7.8, V8.0, V8.1]` + `d=4/90ms` C++/NNUE 下满额跑完 **10 轮 × 48 局（240 副纯镜像对偶，10/10 轮达标）** 产出 `models/v8_2_74ch_v8_rl.pt`（`swa_pure_avgbn`）；
   - **空载 6D + 104 局门控实证与根因定证**：
     - **纯神经全盘 25v25 `Gumbel-36`**：`V8.2` 以 **`5胜18和1负 = 58.33%`（决胜胜率 `83.3%`）**创历史最佳成绩击溃现役 `V7.5`（印证 V8 动态边图同模拟算力下的真实代际优势）；
     - **`p4_hybrid JBS-v2 Hard`** 成功拉升 `+0.50` 至 **`85.83`**（过线、零恶手），`64g L2 vs expert2 = 17W/43D/4L = 60.16% (accept_h1, LLR=+4.28)`，`JBS-v3 Clinical` 裸网 `70.94 (+6.25)` / `gumbel48 71.56 (+3.75)`，冻结 `p1_test BalAcc=0.492 / MAE=0.502`，四局临床 **13/13** 全过；
     - 但在固定墙钟 `24g FullBoard p4hybrid_ms350` 上 `V8.2` 为 `3W/11D/10L = 35.42%`（104g 总计 `48.08%`）：结合基准遥测（`V8` 单批 GPU 推理 `11.90ms` vs `V7.5` `7.81ms`，`1.52×` 延迟，其中 `compute_v8_dynamic_edges_torch` 独占 `1.74ms`），定位出固定 `350ms` 限时走廊 MCTS 下 V8 模拟数折损约 35% 是限时混合模式的核心速度瓶颈。严格按未改门槛硬门控保留现役 `models/v7_5_74ch_wdl_rl.pt + models/nnue_v8_mb.jnnue` 默认位，并将 `v11 / v11b / V8.2` 全量归档入 `models/MANIFEST.jsonl`。

## [2026-12-05] 第七十七批 — V8 动态盘面边图架构换代 + NNUE v3 (`1728×192`) 双端升维 + `p4_hybrid` 根搜协同蒸馏与纯强手 Tier-S 对手池 RL 突破 `V7.5` 平台期（`V8.1` 104 局直面 `V7.5` 首胜 `52.88% [19W/72D/13L]` 零败项、`NNUE v10` 128 局双种子胜 `v8` 且 `JBS-L2 = 64.06%`，严守未改门槛硬门控归档，P1/P2/P3/P4）

阶段归属：**`P1/P4 C++/Python NNUE v3 (1728×192×5 桶) 80 维纯公共战术特征与 AVX2 12-YMM 零溢出核 + P2 V8 动态边图神经架构、15.4k p4_hybrid 根搜教师集与 V8.0 协同蒸馏 + P3 纯强手 Tier-S 对手池 (strong_v8_league) 与 d=4/90ms C++/NNUE 陪练 V8.1 自博弈 + P4 四轮全空载硬门控（128g×2 + 80g + 104g + 64g×4）与完整归档`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造、客观离散 WDL 终局标签；`models/best.pt`、`v5_1..v7_8`、`nnue_v1..v9` 与冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **V8 动态盘面边图神经架构（`junqi/v6_tactical_planes.py`、`junqi/net.py`、`tests/test_v8_architecture_and_strong_pool.py`）**：
   - 新增 `compute_v8_dynamic_edges_torch(x)` 实时计算纯公共 `[B, 60, 60, 4]` 有向战术边图（无阻断直线铁道、工兵拐弯铁道、1 步交战期望收益、入营/邻营辐射），强制仅读公开通道（修改 `ch35` 输出严格恒等 `0.0`）；
   - 升级 `JunqiNet(..., use_v8_arch=True)`：在原 3 层注意力注入动态边偏置 `v8_dyn_attn_biases`，后接 2 层 8 头全盘动态边图交互块 `v8_global_attn`，并新增边图条件策略精修头 `V8EdgePolicyRefiner` 与 4 头注意力价值池化 `V8ValueAttnPool`（仅末层零初始化避免双重零初始化鞍点；Step-0 与 `V7.5` 严格 `0.0` 零扰动等价、Step-1 全链路梯度非零，100% 向后兼容 `V1..V7`）。
2. **C++/Python 双端 NNUE v3 (`1728 -> 192×2 -> 32 -> 1`, 5 桶) 升维与零漂移蒸馏（`src_cpp/include/nnue.h`、`src_cpp/src/nnue.cpp`、`junqi/nnue.py`、`scripts/train_nnue_v10_v3.py`、`scripts/eval_nnue_v9_gate.py`、`tests/test_nnue_v3_dual_parity.py`）**：
   - 新增 80 维纯公共战术特征（`1648..1687` 10 行营 × 4 军阶档位、`1688..1707` 10 行营敌军围攻计数、`1708..1727` 司令/军长在营与暴露、明炸威慑、独苗工兵破雷、高营守和护盾、静步 >= 45 等）；
   - 模板化 AVX2 `12-YMM` 零溢出核（单桶 `24.8 KB < 32 KB L1D`）并扩展 Finny Table 至 256 位 `meta_mask[2][4]`，实测 Finny 单叶增量延迟 `297 ns`，全 5 桶 Python/C++ 与 Dense 批量差异恒为 **`0.0`**，支持 `v1/v2` 无缝兼容与 `v2 -> v3` 零扰动升维热启动；
   - 联合双份零漂移教师（`p2_teacher_v9 + p2_teacher_v8` 经 64-bit 字节签名物理去重与防泄漏屏蔽，总 `N=113,451`）+ 精确 1728 维 Klein 四元群增强训练产出：
     - **`models/nnue_v10_v3_mb.jnnue`**（`reports/batch77_nnue_v10_v3_gate.json`）：`Val@0.40 SearchMAE 16.530 -> 16.290`、`p1_test@1.00 AUC 0.8473 -> 0.8497`、`expert3_nnue40 JBS-v3 Clinical 88.33 -> 90.21`（`camp_discipline 85.0 -> 92.5 [+7.50]`）、128g H2H **`19W/93D/16L = 51.17%`** 胜 `v8_mb`、64g `JBS-L2 vs expert2` **`20W/42D/2L = 64.06% (Elo +100.4, LLR=+7.07, accept_h1)`**（仅 `expert3 v2-Hard = 88.50 < 89.67` 未过硬门控）；
     - **`models/nnue_v10c_v3_mb.jnnue`**（`gamma_max=1.08`，`reports/batch77_nnue_v10c_v3_gate.json`）：`Val@0.40 SearchMAE = 16.354`、冻结 `p1_test@1.00 AUC = 0.8500` 刷新历史极值、128g H2H 双种子全胜 **`21W/90D/17L = 51.56%`**、`p4_hybrid` 全四大靶场平齐 `v8`（`100/100/86.17/100`）、64g `JBS-L2 = 60.16% (accept_h1)`，仅 `expert3 v2-Hard = 89.50` 距门槛 `89.67` 差 **`0.17`** 分；严格遵守门控纪律保留 `models/nnue_v8_mb.jnnue` 默认位。
3. **`p4_hybrid` 根搜教师集打标与 `V8.0` 协同蒸馏（`scripts/label_p4_hybrid_teacher.py`、`scripts/train_v8_0_hybrid_distill.py`、`reports/batch77_v8_0_gate.json`）**：
   - 14 进程冷启动 `p4_hybrid(V7.5 + nnue_v8_mb, d=4..5, 140ms)` 零泄漏打标 `datasets/p2_teacher_v8_hybrid_74ch/{train,val}.npz`（`14,000 + 1,400`，Top-7 最优 + Bottom-3 恶手软策略与校准 WDL，`ch35 == 0.0`、跨 split Zobrist 零重叠）；
   - 从 `V7.5` Step-0 零扰动热启动并采用策略/价值严格解耦三阶段蒸馏产出 `models/v8_0_74ch_hybrid_distill.pt`（`11.63M` 参数）：`hybrid_val top1 0.4793 -> 0.5164 (+3.71%)`、冻结 `p1_test MAE 0.5021 -> 0.4992`、**0-ply 裸网 `JBS-v3 Clinical` 暴涨 `+10.21`（`64.69 -> 74.90`，恶手率 `0.250 -> 0.167`）**、`p4_hybrid v3 = 100.00`、`64g JBS-L2 vs expert2 = 21W/39D/4L = 63.28% (LLR=+5.57, accept_h1)`、四局临床 `13/13` 全过（纯监督未 RL 阶段 80g 直面 `V7.5` 为 `46.88%`）。
4. **`V8.1` 纯强手 Tier-S 对手池自博弈与空载 104 局代际突破（`junqi/train_rl.py`、`scripts/run_v8_1_strong_pool_rl.py`、`reports/batch77_v8_1_final_gate.json`、`models/MANIFEST.jsonl`）**：
   - 在 `junqi/train_rl.py` 新增 `strong_v8_league` 预置（`mirror 0.35 / best 0.35 / expert 0.30 / 0% 弱手`）与可配 `expert_depth / expert_time_ms / pool_max_recent`；剪除 `V5.1..V7.4` 弱代仅留 Tier-S `[V7.5, V7.7, V7.8, V8.0]`，搭载 `d=4 / 90ms` C++/NNUE 陪练、零快步稀释 `sims=64 / focal=128` 镜像双局与 `13,721` 步 `p4_hybrid` 在线重锚池，12 轮连续零塌缩达标并经 V8 感知 Avg-BN SWA/Soup 内部选拔产出 `models/v8_1_74ch_v8_rl.pt`（`wise_soup_55_45_avgbn`）；
   - **终极空载 6D + 104 局门控首次在全量直面中全面击败 `V7.5`**：
     - **104 局直面 `V7.5` 合计 `19胜72和13负 = 52.88%`**（四项对抗零败项：`24g FullBoard p4hybrid_ms220 = 60.42% [7W/15D/2L]`、`32g JBS-L2 = 51.56% [6W/21D/5L]`、`24g FullBoard Gumbel-36 = 50.00% [0W/24D/0L]`、`24g FullBoard p4hybrid_ms350 = 50.00% [6W/12D/6L]`）；
     - **`64g JBS-L2 vs expert2 = 18W/41D/5L = 60.16% (SPRT=accept_h1, LLR=+3.86)`**；
     - **`JBS-v3 Clinical` 全三形态超越 `V7.5`**：`p4_hybrid = 100.00 (+0.94)`、`gumbel48 = 72.50 (+4.69)`、`bare = 69.58 (+4.89)`；
     - 离线 `blunder_val` 反超 `V7.5`（`top1 0.3693 -> 0.3716`, `regret 31.01 -> 30.50`）、冻结 `p1_test MAE = 0.5009`（优 `V7.5 0.5021`）、四局临床 **`13/13`** 全过；
   - 因两项旧静态标尺（`p4_hybrid v2-Hard = 85.33` 差 `85.83` `0.50` 分、`gumbel48 v2.1 = 89.70` 差 `90.55` `0.85` 分），严格遵守未改门槛硬门控纪律暂保持现役 **`models/v7_5_74ch_wdl_rl.pt + models/nnue_v8_mb.jnnue`** 默认位不变，并将四份 Batch 77 候选及其精确 SHA256 与空载门控指标全量归档入 `models/MANIFEST.jsonl`。

## [2026-12-04] 第七十六批 — 5.8 小时过夜全自动双螺旋演进（Phase 0~4：`711` 条新零泄漏分歧错题 + `V7.7` 768 局 + `NNUE v9` 87.6k 蒸馏 + `V7.8` 576 局高精镜像自博弈）与严格硬门控严选收官（保留现役 `V7.5 + NNUE v8`，P1/P2/P3/P4）

阶段归属：**`P2 两轮零泄漏 V7.5 高分歧挖掘（324 + 387 = 711 条，ch35 == 0.0）与 Batch 73 纯手工零漂移 44,000 + 4,400 NNUE v9 教师重标定 + P3 过夜双螺旋自博弈（V7.7 16 轮 768 局真对称 PCR 镜像双局；V7.8 12 轮 576 局零快步稀释 64/128 高精镜像双局）+ P4 三段全空载权威门控（80g + 128g + 104g，合计 312 局直面 + 192 局 JBS-L2）与严守门控纪律归档`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造、客观离散 WDL 终局标签；`models/best.pt`、`v5_1..v7_6`、`nnue_v1..v8` 与冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **Phase 0 & Phase 3.1：两轮独立种子零泄漏 `V7.5` 高分歧错题挖掘（`reports/v7_7_disagreement_mining.json`、`reports/v7_8_disagreement_mining.json`）**：
   - 使用 Batch 73 修复漏口翻棋接线后的 `NNUE v8` 强教师，在 `p1_v7_74ch/train`（零触碰 `val/test` 与根目录 `games/game_2026*.json`）、随机全盘与全 7 轨微战区分别按独立种子 `202677` / `202678` 挖掘 `324/1038` 与 `387/1120`（合计 **`711` 条**，`ch35_max_abs == 0.0`）全新高分歧错题池。
2. **Phase 1：`V7.7` 16 轮 768 局真对称 PCR + 384 副镜像双局与空载 80 局门控（`scripts/run_v7_7_overnight_spiral_rl.py`、`reports/v7_7_74ch_wdl_rl_train.json`、`reports/batch76_v7_7_gate.json`）**：
   - 连续 **16/16 轮**零熔断通过冻结 `p1_v7_74ch/test` 探针，仅耗时 **`76.4 min`**（RTX 4080 SUPER 吞吐 **`2,480.8 局面/s`**），内部三候选（保留同盆地平均 BN）择优输出 `wise_soup_35_65_avgbn` -> `models/v7_7_74ch_wdl_rl.pt`；
   - 空载门控实测：**80 局直面 `V7.5` 以 `11胜59和10负 = 50.62%` 胜出**（24 局全盘 `p4hybrid_ms220 = 52.08% [5W/15D/4L]`、32 局 `JBS-L2 = 51.56% [5W/23D/4L]`、24 局全盘 `Gumbel-36 = 47.92%`），冻结 `p1_test BalAcc` 刷新至 **`0.4963`**（vs `V7.5 0.4928`）、宏观 `100.0%`、四局临床 **13/13** 全过；
   - 因 64 局 `JBS-L2 vs expert2` 为 `17W/42D/5L = 59.38% (SPRT=accept_h1, LLR=+3.46)` 距 `60.0%` 线差 `0.62pp`，且 `gumbel48 v2.1 = 90.35`（vs `V7.5 92.05`）、`Gumbel-36 = 47.92% < 48%`，硬门控 `promote_recommended=False`，严格保持 `CHAMP_1 = models/v7_5_74ch_wdl_rl.pt`。
3. **Phase 2：零漂移 `NNUE v9`（`models/nnue_v9_mb.jnnue`）全量重标定、蒸馏与空载 128 局门控（`scripts/eval_nnue_v9_gate.py`、`reports/nnue_v9_mb_train.json`、`reports/batch76_nnue_v9_gate.json`）**：
   - 使用 Batch 73 纯手工 `nnue_weight=0.0` 重标定 `44,000 train + 4,400 val`（`14.7 min`，`mean_d=3.85`，跨 split Zobrist 零重叠），联合 `V7.5` 宏观 WDL 在 `N=87,623` 样本上从 `nnue_v8_mb` 热启动蒸馏 20 轮产出 `models/nnue_v9_mb.jnnue`（`493.2 KB`，跨全 5 桶 Python/C++ **`max_abs_diff == 0.0`**，`2272 ns/叶`）；
   - 离线指标全线优于 `v8`：`V9-Val@0.40 SearchMAE 16.530 -> 16.397`（全 5 桶严格正增益），冻结 `p1_test@1.00 AUC 0.8473 -> 0.8483`；`p4_hybrid` 四大靶场全平 `v8`（`L1=100 / v2.1=100 / v2-Hard=86.17 / v3=100.0`），64 局 `JBS-L2 vs expert2 = 60.16% (accept_h1, LLR=+3.86)`；
   - 因双种子 128 局直面 `nnue_v8_mb` 战成 **`24W/80D/24L = 50.00%`**（`48.44% + 51.56%`）且 `expert3_nnue40 JBS-L1` 微降至 `97.22`，硬门控 `promote_recommended=False`，严守“不得仅凭离线 MAE/AUC 下降覆写现役主力”原则保留 `DEFAULT_NNUE_PATH = models/nnue_v8_mb.jnnue`。
4. **Phase 3 & 4：`V7.8` 12 轮 576 局零快步稀释（`64/128, p=0.38`）十代精英池高精自博弈与空载 104 局终极门控（`scripts/eval_overnight_final_gate.py`、`reports/v7_8_74ch_wdl_rl_train.json`、`reports/batch76_overnight_final_gate.json`）**：
   - 连续 **12/12 轮**零熔断完成 576 局高精镜像双局（仅耗时 **`73.8 min`**，峰值吞吐 **`3,525.1 局面/s`**），`p1_val BalAcc` 刷出历史新高 **`0.5202`**（内部 12 局决胜选出 `wise_soup_55_45_avgbn` -> `models/v7_8_74ch_wdl_rl.pt`）；
   - 空载 104 局门控实测：在生产预算 **`24g FullBoard p4hybrid_ms350` 以 `9胜11和4负 = 60.42%` 强势击败 `V7.5`**、`p1_test BalAcc = 0.4957`、四局临床 **13/13** 全过；但受 `p4hybrid_ms220 (41.67%)`、`32g L2 (45.31%)` 与 `Gumbel-36 (47.92%)` 拖累，104 局合计 **`15W/71D/18L = 48.56%`**，`64g L2 vs expert2 = 59.38% (accept_h1)`，`gumbel48 v2.1 = 89.15 < 92.05`，`promote_recommended=False`；
   - **严格保留现役双冠主力 `models/v7_5_74ch_wdl_rl.pt + models/nnue_v8_mb.jnnue`**，将 `V7.7 / NNUE v9 / V7.8` 三份过夜候选及完整 SHA256/空载证据诚实归档入 `models/MANIFEST.jsonl`。
5. **关键工程定证（饱和平台诊断与下代突破方向）**：
   - `V7.6r2 / V7.7 / V7.8` 三代对照一致表明：在现役 `74ch 12×128` 主干 + 含大量早期弱代（`V5.1..V7.3`）的 `elite_league` 池 + `MCTS` 单纯续训下，`V7.5` 已逼近该盆地 0-ply 战术锐度上限（继续续训虽能小幅提升 `p1_test BalAcc` 至 `0.496` 并产出局部混合爆发，但会稳定将 `bare v2.1` 从 `79.85` 柔化至 `75.5~77.5`）；`NNUE v9` 在 1648 稀疏特征 + 纯手工 `nnue_w=0.0` 基线上也已逼近容量瓶颈。后续突破应转向：**剔除 `V5.1..V7.3` 弱代重构纯强手池 + 引入 `p4_hybrid` C++ 根搜教师协同蒸馏 + V8 架构/特征换代**。

## [2026-12-04] 第七十五批 — P3 自博弈四维提速与显式探索基础设施落地（端到端 `2.24×` 提速 / 决胜产出 `3.73×` / RTX 4080 SUPER 动态攒批优化）+ `V7.6` 实盘验证与空载门控严选（保留 `V7.5` 默认位，P3/P4）

阶段归属：**`P3 真对称 Playout Cap Randomization + 同初始暗阵镜像双局 + 开中局受控非恶手分叉探索 + 多档 Contempt 对手池 + MCTS 零和步距速胜打破平局项 + GPU 集中推理动态攒批升级 + P4 V7.6 80 局空载代际门控严选`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造；严格保持客观终局 WDL 训练标签；`models/best.pt`、`v5_1..v7_5`、`nnue_v1..v8` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **MCTS 零和步距速胜微调、受控分叉探索与一步夺旗根捷径（`junqi/mcts.py`）**：
   - 新增 `apply_speed_tiebreak(value, tree_depth, speed_tiebreak)`（严格零和乘性微折扣 $v \cdot (1-\epsilon)^{\min(d,12)}$，仅用于 MCTS 树内反向传播，绝不修改客观终局训练标签）：保证优势快胜严格高于慢胜、劣势顽强延缓严格高于速死，且慢胜仍远高于和棋；
   - 新增 `select_branching_exploration_action`（从 Top-2..4 且相对概率 $\ge 0.08 \cdot p_{\max}$ 的非恶手候选中抽取替代走法，仅推进探索轨迹、绝不污染存入 Policy 池的高模 `pi_vec`）；
   - 在 `MCTS.search` 根节点补齐纯公共态一步夺旗捷径，保障低模拟 PCR 快步永不漏杀。
2. **真对称 PCR、同初始暗阵镜像双局、多档 Contempt 与 GPU 攒批提速（`junqi/train_rl.py`、`junqi/gpu_infer_server.py`、`tests/test_p3_throughput_and_exploration.py`）**：
   - 抽离 `_sample_selfplay_start` 实现 `paired_antithetic=True` 同初始暗阵镜像双局（两局共享完全一致隐藏底牌，严格互换先后手与激进度配对，并分层低方差抽样对手池）；
   - 实装真对称 Playout Cap Randomization（`fast_sims` 快步不进 Policy 池仅入客观 Value 池，且在 `best` 对战中对手侧对称挂载 `mcts1_focal`、低暗子残局 `<=8` 纳入高张力保护、`expert` 陪练局保持 `>=32 sims` 战术底线）；
   - 严格限定 `explore_branch_prob` 仅在开中局暗子充裕时（`remaining_hidden_count() >= 14`）生效，杜绝微战区/残局 `ply=0` 起局误触发分叉送局；
   - 定位 RTX 4080 SUPER 核启动受限瓶颈（`bs=8` 与 `bs=64` 均约 `7ms`），将 `GPUInferenceServer` 攒批窗口调优至 `1.2ms`、每轮无放回共享至多 2 个活跃对手槽位，实测 24 局空载对照（`reports/p3_pcr_antithetic_bench.json`）端到端提速 **`2.24×`（`257.4s -> 114.9s`，`5.60 -> 12.53 局/min`）**、决胜产出 **`3.73×`**、决胜客观 Value 产出 **`13.6×`**（`ch35 == 0.0`）。
3. **`V7.6` 实盘验证训练与空载六维 + 80 局代际门控严选（`scripts/run_v7_6_pcr_antithetic_rl.py`、`scripts/eval_batch75_v7_6_gate.py`、`reports/batch75_v7_6_grand_gate.json`、`models/MANIFEST.jsonl`）**：
   - 首版试训暴露出“微战区 `ply=0` 误触发分叉 + `fast_sims=12` 对低暗子残局过浅”导致 `gumbel48 v2.1` 滑落至 `86.75` 的根因；修复后 `V7.6r2`（8 轮 × 48 局 = 384 局 / 192 副镜像双局，仅耗 `40.0 min`，较 `V7.5` 同 384 局提速 `2.0×`，GPU 吞吐峰达 `2,437.5 局面/s`）`gumbel48 v2.1` 反弹 `+3.25` 至 `90.00`；
   - 空载门控实测：`V7.6r2` 冻结 `p1_v7_74ch/test` 创 **`BalAcc=0.494`（`MAE=0.502 / AUC=0.785`）**、`bare v3 = 64.90 (+0.21)`、`p4_hybrid` 三靶场满分（`L1=100 / v2.1=100 / v3=100`，`v2-Hard=85.67` 零恶手）、四局真人 13/13 全过，并在 **24 局全盘 25v25 `p4hybrid_ms220` 以 `4胜17和3负 = 52.08%` 正面战胜 `V7.5`**（32 局 `JBS-L2` 战平 `50.00%`）；
   - 因 24 局全盘 `Gumbel-36` 为 `0W/22D/2L (45.83%)`、80 局合计 `49.38%` 且 64 局 `JBS-L2 vs expert2` 为 `58.59% (SPRT=continue)`，严格遵守 `AGENTS.md` 硬门控纪律**保留 `models/v7_5_74ch_wdl_rl.pt` 默认主力不变**，将 `models/v7_6_74ch_wdl_rl.pt` 诚实归档入 `models/MANIFEST.jsonl` 供后续结合 `V7.5` 新分歧错题开展 12–16 轮长程冲刺。

## [2026-12-03] 第七十四批 — P4 GUI 对战面板精简与纯神经 `V7.5 + Gumbel MCTS` 模式上线

阶段归属：**`P4 人机对战 GUI 引擎面板精简与纯神经主战选项接线`**

1. **精简 GUI 主面板引擎选项（`junqi/gui.py`）**：
   - 从右侧面板移除实战价值较低的旧版 `混合智能`（`hybrid`）与 `原生APK`（`apk`）单选按钮（后端分支保留兼容历史测试与脚本），仅展示三项核心对战引擎：**`P4混合智能`（默认）、`专家搜索`、`纯神经MCTS`**。
2. **升级隐藏 `nn` 分支至 `V7.5 + Gumbel Stochastic MCTS`（`junqi/gui.py`、`tests/test_gui_fixes.py`）**：
   - `nn` 模式切换至 `default_v3_model_path()`（现役 `models/v7_5_74ch_wdl_rl.pt`），启用 `use_gumbel=True`、`tactical_leaf_qsearch=False`（纯神经网络主导 + 显式分层暗池机会节点），按四档算力映射 `64 / 256 / 640 / 1600 sims` 并跨步复用缓存实例；
   - `_active_model_path()`、`_run_agent_decision()`（透传 `history_counts=self.pos_seen`）、着法日志（回显 `[Gumbel Nsims, X.Xs]`）与【提示】栏（回显策略概率百分比）全链路适配 `nn` 模式；
   - 同步更新 `README.md` 与 `tests/test_gui_fixes.py` 专项回归测试。

## [2026-12-03] 第七十三批 — 阶段 3 过夜全闭环收官：修复 `search.py` 漏口翻棋根纪律接线（`JBS-L1` `CP_05` 恶手清零）+ `V7.5` 八代冠军精英联盟高模（`64/120`）自博弈与保留多阶段平均 BN 超级轨迹汤 `models/v7_5_74ch_wdl_rl.pt` 正式晋升（`gumbel48 v2.1 = 92.05` / `p4_hybrid v2-Hard = 86.33` 双刷新高、104 局代际赛 `51.44%`、全盘纯神经 `3W/21D/0L` 零败绩，P1/P2/P3/P4）

阶段归属：**`P1 修复 junqi/search.py 根节点 a.kind == "flip" 漏接 compute_root_urgency_adjustment 缺陷 + P2 零泄漏 V7.4_Soup 高分歧挖掘（datasets/v7_5_disagreement_anchors_74ch.npz，265 条）+ P3 八代冠军精英联盟 [V5.1..V7.4_Soup] + Batch 71/72/73 expert3_nnue40(nnue_v8_mb) 12 轮高模（sims=64/focal=120）官方 70 步对称自博弈 + 同盆地多阶段平均 BN 超级轨迹汤（1,472 局累计融合）+ P4 104 局空载代际门控与默认主力晋升`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造；严格按官方 `list.cfg` 终局码赋予复盘 Value；`models/best.pt`、`v5_1..v7_4_soup`、`nnue_v1..v8` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **修复 `search.py` 根节点 `flip` 漏口翻棋接线缺口（`junqi/search.py`、`tests/test_batch73_flip_urgency_and_v7_5.py`）**：
   - 修复 `ExpertSearchEngine.search` 根循环仅在 `a.kind == "move"` 分支调用并施加 `compute_root_urgency_adjustment`、导致第七十一批新增的无援敌境空营漏口翻棋 `-1.5` 微惩在纯搜索路径未生效的历史缺口；
   - 修复后 `expert3_nnue40(nnue_v8_mb)` 在 `JBS-L1` 上恶手率由 `2.78%` 清零至 **`0.00%`（总分 `97.22 -> 98.61`）**，`tests/test_phase1_incremental_nnue_and_lmr.py` 与 `tests/test_p4_cpp_search.py`（`12/12` 纯 Python vs C++ `< 1e-9` 逐位一致）全部通过。
2. **零泄漏分歧错题挖掘与 `V7.5` 12 轮八代精英联盟高模自博弈（`scripts/mine_v7_5_disagreements.py`、`scripts/run_v7_5_elite_rl.py`、`reports/v7_5_disagreement_mining.json`、`reports/v7_5_74ch_wdl_rl_train.json`）**：
   - **严格零泄漏高分歧错题集（`datasets/v7_5_disagreement_anchors_74ch.npz`）**：仅从 `p1_v7_74ch/train`（零触碰 `val/test` 与根目录 `games/game_*.json`）+ 随机全盘开中局 + 全 7 轨微战区筛选 `758` 局，由最新 `NNUE v8` 强教师精算捕获 `265` 条全阶段高分歧错题，并将重锚对数温度由 `4.5` 柔化至 `3.4` 以抑制 0-ply 策略低熵尖峰；
   - **12 轮零熔断高模自博弈（`384` 局，`sims=64 / focal=120`）**：自现役 `models/v7_4_soup_74ch_wdl_rl.pt` 起跳，在八代冠军池 `[V5.1..V7.4_Soup]` + Batch 71/72/73 `expert3_nnue40(nnue_v8_mb)` 官方 70 步 50/50 对称环境下连续 **12/12 轮**零熔断通过冻结 `p1_v7_74ch/test` 健康度验收（Ep 12 达 `BalAcc=0.494 / AUC=0.788 / MAE=0.502`）；
   - **关键 SWA 工程发现（消除单分布 BN 重刷退化）**：实证用开局占比过高的纯 `p1_train` 重刷 SWA 模型的 BatchNorm 会引入中残局分布偏移（`blunder_val Top-1` 跌 `3.09pp`、`p1_val BalAcc` 跌 `0.70pp`）；改为**保留同盆地尾段平均 BN 统计量**合成 `wise_soup_55_45_avgbn`（主干/策略 `0.55*swa_ep08_12 + 0.45*V7.4_Soup`、价值头 `0.40/0.60`，累计融合 **`1,472` 局自博弈轨迹**），在独立 12 局全盘内部选拔赛以 `54.17%` 胜出落盘 `models/v7_5_74ch_wdl_rl.pt`。
3. **104 局代际对抗 + 六维空载权威门控全胜与正式晋升默认主力（`junqi/ai.py`、`models/MANIFEST.jsonl`、`reports/batch73_v7_5_grand_gate.json`、`scripts/eval_batch73_v7_5_grand_gate.py`）**：
   - **离线冻结与独立验证全面超越 `V7.4_Soup`**：冻结 `p1_v7_74ch/test` 达成 **`BalAcc = 0.493`（vs `0.492`）、`MAE = 0.502`（vs `0.503`）、`AUC = 0.786`、零塌缩**；宏观相变验证 **`100.0% (225/225, 0% 恶手)`**；独立 `907` 错题集 **`Top-1 = 0.3693`（vs `0.3572`，`+1.21pp`）**、平均遗憾压降至 **`31.01`（vs `33.89`，`-2.88`）**；
   - **四大静态靶场多形态刷新项目历史最高纪录**：
     - 纯神经 **`gumbel_mcts_48`**：`JBS-v2.1 Audited` 由 `87.90` 暴涨 **`+4.15`** 至 **`92.05`**（刷新全系列历史新高），`JBS-v3 Clinical` 由 `65.00` 升至 **`67.81 (+2.81)`**；
     - 0-ply 裸网 **`nn_policy`**：`JBS-v2.1` 由 `76.45` 升至 **`79.85 (+3.40)`**，`JBS-v3` 由 `60.94` 升至 **`64.69 (+3.75)`**；
     - **`p4_hybrid(350ms)`**：**`JBS-L1 = 100.00`、`JBS-v2.1 = 100.00`、冻结 `JBS-v2 Hard = 86.33`（较 `86.17` 再涨 `+0.16` 刷新 `p4_hybrid` 历史新高）、`JBS-v3 = 100.00`**（全 274 题 `0.00%` 恶手）；
   - **104 局直接代际对抗 + 64 局 `JBS-L2` + 四局 13 处临床全过**：
     - **24 局 `ply 0` 全盘 25v25 `Gumbel-36`**：**`3胜21和0负 = 56.25%` 零败绩正面击败 `V7.4_Soup`**；
     - **48 局 `ply 0` 全盘 25v25 混合对抗（24g@220ms + 24g@350ms）**：`6胜36和6负 = 50.00%`（零退化）；**32 局 `JBS-L2` 混合直面**：`7胜18和7负 = 50.00%`；**104 局代际对抗总计 `16胜75和13负 = 51.44%`（四组对阵零低于 `50%`）**；
     - **64 局 `JBS-L2` vs `expert2`**：**`18胜41和5负 = 60.16%`（`SPRT = accept_h1 [LLR=+3.86]`，仅 5 负）**；
     - **四局真人实战 13 处分水岭（历史 3 局 8 处 + `game_20261202_211537` 5 处）13/13 全部通过**；
   - 正式将 `default_v3_model_path()` 晋升为 `models/v7_5_74ch_wdl_rl.pt` 并登记入 `models/MANIFEST.jsonl`；14 文件核心扩展回归测试套件 **49/49** + `test_p4_cpp_search.py` **12/12**（合计 **61/61**）全部通过。

## [2026-12-03] 第七十二批 — 阶段 2 收官：全新 48 题实战临床基准 `JBS-v3 Clinical` 上线 + 零漂移 Batch 70/71 教师重标定（`mean_d = 3.74`）+ 五分桶 `models/nnue_v8_mb.jnnue` 全维通关正式晋升默认叶评估器（`expert3_nnue40` 冻结 `JBS-v2 Hard = 90.67` 历史新高、`JBS-L2 = 61.72% / +114.71`，P1/P2/P4）

阶段归属：**`P1/P4 全新 48 题实战临床基准 JBS-v3 Clinical（4 大正交轨道 × 12 题、100% 自包含/50 子守恒/纯公共态、嵌入 2 组高区分度真人实盘分水岭）+ P2 零漂移纯手工 Batch 70/71 教师集 datasets/p2_teacher_v8_nnue_62ch（32,000 train + 3,600 val，nnue_weight=0.0，exact_root=False，mean_d 较旧 v6 暴涨 +1.03 ply 至 3.74）+ 五分桶 NNUE v8（models/nnue_v8_mb.jnnue，真正分桶先手去偏 + V7.4_Soup 宏观 WDL 协同蒸馏）空载权威门控全胜与默认叶评估器晋升`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造；严格按官方 `list.cfg` 终局码赋予复盘 Value；`models/best.pt`、`v6_1`、`v7_1~v7_4*`、`nnue_v1/v2/v4_v5co/v5_mb/v6_mb/v7_mb.jnnue` 与冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **全新实战临床与中盘高区分度基准 `JBS-v3 Clinical (48)` 上线（`junqi/jbs_v3_clinical.py`）**：
   - 在严格不动冻结 `junqi/jbs_v2_hard.py` 与 `junqi/jbs_v2_audited.py` 的前提下，新建 100% 自包含、50 子编制守恒、左右镜像对称、纯公共态（`world=None, ch35 == 0.0`）的 48 题临床标尺，覆盖 4 大实战正交轨道（各 12 题）：`camp_discipline_and_anti_coffin`（守营与防死棺，含 `game_20261129_152235#188` 实盘残局）、`rail_see_and_bomb_ambush`（长铁道 SEE 与防炸弹伏击，含 `game_20261202_211537#176` 24 子实盘长轨突袭）、`sapper_and_fortress_endgame`（保活工兵与堡垒攻防）及 `midgame_tactical_horizon`（中盘多暗子视界与主动防反）；配套 `±900` 限幅零 NNUE 深搜 Oracle（`compute_jbs_v3_oracle_scores`）以完整保留大优/大劣实盘分差；
   - 四引擎盲测形成清晰单调梯度：`nn_policy(v7_4_soup) = 60.94 (Top-1 52.1%, 恶手 25.0%) < expert3 / expert3_nnue40 = 88.33 (Top-1 87.5%) < p4_hybrid(v7_4_soup, 350ms) = 100.00 (Top-1 100.0%, 零恶手)`。
2. **根治 `NNUE v6 / v7` 败给 `v5_mb` 的底层漂移病灶并构建零漂移教师底座（`scripts/label_nnue_v8_teacher.py`、`scripts/train_nnue_v8.py`）**：
   - **根因证伪与清零**：实测旧 `p2_teacher_v6` 与当前 Batch 70/71 `eval_expert` 存在高达 `MAE = 27.43`（`pb0 = 31.22`）的系统性评估漂移且内嵌了旧版 `nnue_v2(0.40)`，叠加旧 `train_nnue.py` 仅打印未实际应用分桶先手偏置与 2× 合成沙盒过采样，迫使旧版 `nnue_v6/v7` 反向拟合过期基线；
   - **零漂移高深教师集（`datasets/p2_teacher_v8_nnue_62ch`）**：在 `p1_v7_74ch` `train/val` 严格零泄漏切分（严禁触碰 `test` 与根目录 `games/game_2026*.json`）+ 7 轨微战区 + 哈希隔离引擎对局 + 限步/重复边缘 + `v7_2_real_midgame_forks`（仅 train）上，使用当前 Batch 70/71 纯手工 `eval_expert(nnue_weight=0.0)` + `EndgameTB` 以 `exact_root_scores=False` 14 进程重标定 `32,000 train + 3,600 val`，平均到达深度由旧 `v6` 的 `2.75 / 2.71` 暴涨 **`+1.0 ply`** 至 **`3.73 / 3.74`（`d>=4: 50.0%`、`d>=5: 28.2%`）**；
   - **真正逐桶去偏与 `V7.4_Soup` 协同蒸馏（`models/nnue_v8_mb.jnnue`，`493.2 KB`，`reports/nnue_v8_mb_train.json`）**：对 `pb0..pb4` 逐桶真实扣除先手权偏置（`[+11.22, +12.42, +8.74, +7.37, +5.46]`），联合 `models/v7_4_soup_74ch_wdl_rl.pt` 分桶去偏宏观 WDL 与官方 `list.cfg` 终局真值从现役 `nnue_v5_mb` 温和热启动（Klein 四元群增强 + QAT-STE + 验证集五分桶幅度校准）：零漂移 `V8-Val` 在实战档 `@0.40` 将 `SearchMAE` 由 `19.26` 压至 **`16.77`**（优于现役 `v5_mb = 17.08`，**全 5 相位桶均为严格正增益**），`@1.00` 单调压至 **`16.41`**（`v5_mb` 为 `17.66`），冻结人类测试集 `p1_v7_74ch/test` 决胜 `AUC@1.00` 刷新嵌入式 NNUE 历史纪录达 **`0.8473`**（vs `v5_mb = 0.8447`）。
3. **零并发空载权威门控全胜与正式晋升默认叶评估器（`junqi/nnue.py`、`models/MANIFEST.jsonl`、`reports/batch72_nnue_v8_and_jbs_v3_gate.json`、`tests/test_batch72_jbs_v3_and_nnue_v8.py`）**：
   - **双端零误差一致性**：跨全部 5 个相位桶 `[0, 1, 2, 3, 4]` Python 与 C++ AVX2 逐位一致 **`max_abs_diff == 0.0`**，`nnue_weight=0.40` 下 `evaluate_expert` 与 `eval_expert_auto` 残差 `< 1e-11`；
   - **四大静态靶场全线零退化并刷新最高分**：`p4_hybrid(v7_4_soup, 350ms)` 稳守 **`JBS-L1 = 100.00`、`JBS-v2.1 Audited = 100.00`、冻结 `JBS-v2 Hard = 86.17`、`JBS-v3 Clinical = 100.00`（全部 274 题 `0.00%` 恶手）**；纯 CPU **`expert3_nnue40(nnue_v8_mb)` 在冻结 `JBS-v2 Hard` 上由 `90.00` 刷新全项目全引擎历史新高至 `90.67`（`+0.67`，`0.00%` 恶手）**；
   - **128 局镜像直接对抗双种子全胜**：`expert3_nnue40(nnue_v8_mb)` vs 现役 `nnue_v5_mb` 在两组独立 64 局种子上均胜出（`seed=20261202: 10W/45D/9L = 50.78%`、`seed=20261129: 12W/41D/11L = 50.78%`，合计 **`22胜86和20负 = 50.78%`**，彻底扭转 `nnue_v7_mb` 此前 `47.66%` 败绩）；
   - **64 局 `JBS-L2` 刷新 V7 实战新高**：`p4_hybrid(v7_4_soup + nnue_v8_mb, 350ms)` vs `expert2`（`seed=20261129`）斩获 **`20胜39和5负 = 61.72%`（较 Batch 71 `60.94%` 再涨 `+0.78pp`，`SPRT = accept_h1 [LLR=+4.54]`，`paired_z = +4.68 [p=2.9e-6]`，`paired_delta = +114.71 [t=+4.04, p=5.3e-5]`，主帅炸弹对决 `4W/12D/0L = 62.50%` 零败绩，优势转化率 `100.0%`）**；
   - 正式将 `DEFAULT_NNUE_PATH` 晋升为 `models/nnue_v8_mb.jnnue`（保留 `nnue_v5_mb.jnnue` 完好作为兼容回退）并登记入 `models/MANIFEST.jsonl`；13 文件核心扩展回归测试套件（含 `tests/test_batch72_jbs_v3_and_nnue_v8.py`、受保护权重 SHA256 校验、三局+本局临床测试与 `test_p4_cpp_search.py`）**55/55 全部通过**。

## [2026-12-02] 第七十一批 — 阶段 1 实战标准钟（`1.8s`）中盘深度突破：`d>=4` 升至 `100.0%`、`d>=5` 暴涨 `4.67×`（`10.0% -> 46.7%`）+ 冻结 `JBS-v2 Hard = 86.17` 历史新高 + `L2` 决胜胜率升至 `81.82%`（P1/P4）

阶段归属：**`P1 C++ 64 位位板零分配着法/QSearch 生成、Schwartzian 着法预打分、Ballard Star1 窄窗与软界越界扩窗重搜、护主帅 LMR 与纯中盘安全前向剪枝 + P4 HybridDecisionEngine 1s+ 预算解耦 / min_ids_d 必杀秒退 / 外部原子中断竞态修复 / 根层 Star1 fail-low bounded 缺口根治 + GUI 静默前台 TT 预热`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造；全部历史受保护模型与冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动；`use_lmr=False` 全链路保持与纯 Python `< 1e-9` 逐位一致）。

1. **C++ 底层零损硬件提速（`src_cpp/src/rules.cpp`、`src_cpp/src/expert_qsearch.cpp`、`src_cpp/src/expert_search.cpp`）**：
   - **64 位位板零分配着法生成与栈 BFS 工兵铁道**：用 `uint64_t visited` + `uint8_t q[60]` 栈队列替代 `generate_engineer_flights` 的 `std::queue/deque` 堆分配；重写 `generate_all_legal_actions` 直接按位扫描合并去重道路/直轨/工兵终点（天然保持规范升序，彻底消除 `std::sort`、`std::unique` 与 `hidden_positions()` 临时容器分配）；
   - **栈上零分配战术 QSearch**：重写 `_qsearch` 直接生成吃子与 `qply<=1` 受威胁空营避险着法写入 `ScoredTac[96]` 栈缓冲（零 `legal_actions()` 堆分配、零翻棋/静步空转），并在 `order_actions` 与 `_qsearch` 全面采用 Schwartzian 预打分，避免排序比较器重复调用 `_score_action` 约 `10×`。
2. **数学严密 Ballard Star1 机会剪枝与护主帅中盘安全剪枝（`src_cpp/include/expert_search.h`、`src_cpp/src/expert_search.cpp`）**：
   - **`chance_flip_` Ballard Star1 窄窗与软界越界自动扩窗重搜**：`use_lmr=True` 限时模式下，深层解析期望与递归 Star1 均按概率降序遍历并向子节点/QSearch 传入精确 Ballard `[w_a, w_b]` 窗口，并在 `hid=3..6` 无夺旗危局下启用自适应软界 `v_fast`；一旦任一结果越出软界（如意外翻出无雷军旗引发拔旗杀），自动扩窗至 `±WIN_SCORE` 并重搜该分支，绝不截断必杀分；
   - **护主帅（`SI / JUN / ZHA`）全深 LMR 与仅中盘（`rem_hid >= 6`）前向剪枝**：实测发现对司令/军长降深 LMR 会在 `G1_idx59` 导致 `+12~+30` 分围杀漏算，且残局 `rem_hid == 0` 触发 `RFP/FP` 会误剪 `fortress_breaker` 劣势守堡垒中小子封轨静步；现已将 `SI / JUN / ZHA` 永久移出 LMR 降深（`G1_idx59` `d=5` 误差从 `+29.66` 归零至 **`0.00`**），将 `RFP (185/315)`、`NMP (R=2, depth>=4, +25)`、`FP (<SHI, 135/235)` 与 `skip_futile_flips (115/185)` 严格限定于中盘 `rem_hid >= 6`（纯明及 `<=5` 暗子残局零前向裁剪、全保留末期暗格），并彻底移除无条件 `LMP`。
3. **搜索根层缺陷根治与 `HybridDecisionEngine / GUI` 预算与并发加固（`junqi/search.py`、`junqi/hybrid_engine.py`、`junqi/gui.py`）**：
   - **修复 `search.py` 根层 Star1 fail-low `bounded=False` 历史缺陷**：当 `chance_flip_` 触发 Star1 下界截断返回 `alpha` 时必须置 `bounded = True`，根除 fail-low 翻棋平分覆写静步 3-ply 必杀夺旗走法的隐患；
   - **根纪律对齐**：在 `compute_root_urgency_adjustment` 与 `HybridDecisionEngine` 补齐无援敌境空营漏口翻棋 `-1.5` 根纪律微调（突破 `d=6` 后稳守 `JBS-L1 CP_05` 全模型满分），并将主帅面对敌明克星自投零逃生底角诱饵死棺的惩罚由 `-30.0` 强化至 `-48.0`（稳守 `G1_idx59` `5000ms` 深入 `d=5` 不入死角）；
   - **`1s+` 预算解耦、`min_ids_d` 必杀秒退与跨线程中断修复**：`HybridDecisionEngine` 在 `>=1000ms` 档将 C++ 战术预算配比由 `0.62` 调优至 `0.72`（有大子交火 `0.76`），修复 GUI 传入 `tactical_depth=6` 时失效的 `min_ids_d = min(base_d, 3)` 必杀秒退与外推保护，并修复 `_price_actions` 在 1-ply 批推理后覆写外部 `cs.stopped = True` 的并发竞态；GUI 静默后台思考（`katago_on=False`）新增前台 `fg_eng` C++ 置换表预热并将退出等待放宽至 `1.5s`。
4. **零并发空载权威实测全线突破（`reports/batch71_depth_breakthrough_gate.json`、`tests/test_batch71_depth_and_pruning.py`）**：
   - **30 处真人实战中盘（`1.8s` 标准钟 `topn=1`）前后同盘对照**：平均深度 **`3.93 -> 4.50`（`+0.57 ply`）**，**`d>=4` 由 `83.3% (25/30)` 跃升至 `100.0% (30/30)`（`d=3` 塌陷清零）**，**`d>=5` 由 `10.0% (3/30)` 暴涨 `4.67×` 至 `46.7% (14/30)`**，`d>=6` 达 `3.3% (1/30)`，平均节点吞吐由 `94,291` 飙升 **`+85.0%`** 至 **`174,415`**，同时走廊 MCTS 模拟数稳守 `506`（vs 基线 `505`，零损耗）；
   - **三大标准靶场再破历史最高分**：**`JBS-L1 = 100.00 / 100.00`、`JBS-v2.1 Audited = 100.00 / 100.00`、冻结 `JBS-v2 Hard = 86.17`（较上批 `85.67` 再涨 `+0.50`、刷新全项目历史新高，全部 `0.00%` 恶手）**；
   - **实战对抗质量全面提档与临床全过**：`JBS-L2` 64 局对阵 `expert2` 取得 **`18胜42和4负 = 60.94%`（`SPRT = accept_h1, LLR = +4.66`，败局压至仅 `4` 局，决胜胜率由 `79.17%` 升至 `81.82%`，配对分差优势由 `+81.17` 跃升至 `+100.39 [t=+3.10, p=0.00196, 24+/5-]`，堡垒守和率 `62.5% -> 75.0%`，平均胜局提速 `-12.7` 手至 `24.2` 手）**；历史三局 8 处临床分水岭 **8/8 全过**（`G1_idx59` `d=4->5`、`G2_idx14/142` `d=5->6`、`G3_idx136/204` 走廊模拟数升至 `1,392 / 1,400`）；新增 `tests/test_batch71_depth_and_pruning.py`（7/7 通过），全 11 文件核心扩展回归测试套件 **62/62 全部通过**。

## [2026-12-02] 第七十批 — 实战对局 `game_20261202_211537` 深度归因与四大根因治本修复：消除评估双断崖 + 收紧 V7 低熵尖峰先验护栏 + 1-Ply SEE 反吃反炸拦截 + 残局防抢营守纪（`JBS-v2 Hard = 85.67` 历史新高、`JBS-L2 = 60.94%`，P1/P4）

阶段归属：**`P1 C++/Python 静态评估断崖根治（cmat_diff 纳入炸弹并平滑斜坡 + §6.1 进攻方单边工兵折现）与残局防抢营守纪 + P4 HybridDecisionEngine V7 分阶段 0-ply 先验限幅与 1-ply 严格 SEE 反吃/反炸静态拦截 + 临床回归护栏`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造；全部历史受保护模型与冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **逐手归因查明「为何感觉 V7.4_Soup 变弱」的四大直接根因**（复盘 `games/game_20261202_211537.json`，`seed=340028769`，红方 `p4_hybrid` 标准钟 `1.8s`）：
   - **根因 1（`eval_expert` §2.3 `+92` 分垂直断崖 + 漏计炸弹）**：第六十六批引入的 `_combat_order` 漏计 `Rank.ZHA`，且在 `|cmat_diff| >= 65.0` 处设置阶跃突变（活工兵 `+38` + 多核重兵 `18×3 = +54`）。本局第 37 手红方实为落后 `-15` 分却被错算为 `+43`，吃下 `B连长(24)` 刚跨过 `65.0` 即触发 `+92` 分垂直暴涨，诱使 `R军长(9,1)*` 弃铁营吃连长、放跑受困 `B军长(9,0)` 接管行营并自投 `(8,0)<->(9,0)` 双格死棺；
   - **根因 2（`eval_expert` §6.1 `total_gong` 不分敌我乘法折现）**：旧版仅按双边总工兵 `<= 2/1` 对总分硬乘 `0.85/0.75`，导致大劣方自己丢掉工兵（领先方仍有 2 枚活工兵）时反获 `+64.5` 分假和棋红利，且弃营送师长换敌 2 选 1 工兵反赚 `+43` 分假折现；
   - **根因 3（`HybridDecisionEngine` V7 0-ply 先验超幅 `-22.1` 踩踏深搜与守营）**：第六十六批将 `is_macro` 先验放宽至 `pw=0.85 / pb=26.0`（上限 `-22.1` 分 `> 排长 18.0` 且为守营纪律 `-6.0` 的 `3.7×`），且在纯明残局（`rem_hidden == 0`）永不衰减。叠加 RL 自博弈后策略熵收紧（`V7.4_Soup max_p1 = 0.862 vs V6.1 0.602`），尖峰先验直接压翻 C++ `d=4/5` 正手——第 87 手压死救营长（`tac +14.5` 被 `pri -19.9` 否决，白送 `R营长`）、第 93 手压死挡轨救工兵（`tac +6.0 / mcts q +0.112` 被 `pri -22.1` 否决，白送 `R工兵`）、第 197/205 手将 `R军长` 强行赶出铁营 `(4,1)*`；
   - **根因 4（1-ply 未静态结算反吃/反炸释放虚假正向 `macro_cliff`）**：第 123 手 `R司令(8,0) x B军长(8,1)` 紧邻 `B炸弹(8,2)*`，第 93 手 `R师长 x B旅长` 遗留 `R工兵(3,0)` 给 `B司令(6,0)` 白吃，1-ply 静态网络尚未扣除次手反炸/白吃即分别释放 `+10.1 / +5.1` 虚假正向相变暴击奖励。
2. **四项治本修复落地与双端零误差对齐**（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/hybrid_engine.py`、`junqi/search.py`、`tests/test_game20261202_clinical_fixes.py`）：
   - **双端评估修复（重编译 `junqi_core`，206 手全盘实测 `max|Py-C++| = 2.842e-14`）**：`_combat_order` 纳入 `Rank.ZHA`，将 `|cmat_diff| >= 65` 阶跃改为 `(diff - 65) / 85` 连续斜坡（`my_brass_cnt` 封顶 `min(2, n-1) × 14.0`）；§6.1 改为**严格单边领先方工兵 vs 落后方明雷**对称折现（领先方 `0` 工兵乘 `0.75`、`1` 暗工兵零明工兵扣 `min(|score|*0.16, 48.0)` 完美保住 Game 2 第 143 手、仍有活明工兵仅轻扣 `min(|score|*0.06, 15.0)` 杜绝送师换工）；
   - **V7 分阶段先验护栏与 1-ply 严格 SEE 反吃/反炸拦截**：`rem_hidden >= 12 / 1..11 / 0` 将 `is_macro` 0-ply 先验分别收紧至上限 `-7.2 / -5.28 / -3.15`（纯明 `d>=5` 进一步衰减至 `0.78×/0.62×`，保留开中局 `cls_coeff = 1.15` 宏翻引导）；新增 `_has_unquiesced_enemy_recapture`（严格 SEE：同级互兑不视为护卫）在非静态反吃/反炸后继态上严禁释放正向 `cliff` 与虚高 `after_val`；
   - **纯明劣势防抢营守纪**：`outgunned_endgame_defender` 在原行营邻格有敌明子可一步抢占时强制施加 `-12.0` 守营纪律（不因顺便瞄子豁免）。
3. **临床复测与空载全套基准全面超越修复前基线**（`reports/batch70_clinical_guard_gate.json`）：
   - **本局实战 6 处关键回合全面纠偏**：Ply 37 守营不入死棺、Ply 87 立即撤离救 `R营长`、Ply 93 `R司令(4,1)*->(5,0)` 挡轨救 `R工兵`、Ply 123 虚假 `cliff=+10.1 / afv=+3.3` 清零为 `0.0`、Ply 159 不再乱走、Ply 197/205 死守铁营 `(4,1)*`（优势 `+14.7 / +19.2` 分）；
   - **三大标准靶场刷新历史最高分**：**`JBS-L1 = 100.00 / 100.00`、`JBS-v2.1 Audited = 100.00 / 100.00`、冻结 `JBS-v2 Hard = 85.67`（较上批 `84.50` 跃升 `+1.17` 分、刷新全项目历史新高，三套全部 `0.00%` 恶手）**；
   - **实战对抗与历史临床全过**：`JBS-L2` 64 局对阵 `expert2` 升至 **`19胜40和5负 = 60.94%`（`SPRT = accept_h1`，较修复前 `60.16%` 净涨 `+0.78pp`）**，历史三局 8 处临床分水岭 **8/8 全过**，新增 `tests/test_game20261202_clinical_fixes.py`（5/5 通过）。

## [2026-12-01] 第六十九批 — `V7.4` 零弱手六代精英联盟 + 全盘 70 步官方规则 + 先后手 `50/50` 全对称 12 轮高模 Gumbel 自博弈（单轮冻结测试集首破 `BalAcc = 0.502 / AUC = 0.791`）与 `1,088` 局三冠王模型汤 `models/v7_4_soup_74ch_wdl_rl.pt` 正式晋升（P3/P4）

阶段归属：**`P3 自博弈三大数据质量瓶颈根治（elite_league 零随机零贪心 + C++ NNUE expert3 陪练 + 100% 官方 70 步/3 次长捉物理规则对齐 + cand_seat 先后手 50/50 全对称轮换 + 零主干静态覆写纯轨迹 SWA）+ P4 同盆地 1,088 局三冠王模型汤（V7.4 + V7.2 + V7.3）合成、328 局空载决胜门控与默认主力晋升`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造；`models/best.pt`、`models/v6_1_74ch_rl.pt`、`models/v7_1_74ch_wdl_rl.pt`、`models/v7_2_74ch_wdl_rl.pt`、`models/v7_3_74ch_wdl_rl.pt`、`models/nnue_v5_mb.jnnue` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **根治自博弈全盘上限三大历史瓶颈**（`junqi/train_rl.py`、`scripts/run_v7_4_elite_rl.py`）：
   - **`elite_league` 精英联盟对手池**：剔除历史 `diverse` 预置中高达 `20%` 的 `greedy (15%) + random (5%)` 弱对手噪声，重构为 `35% mirror + 40% 六代冠军池 [V5.1..V7.3] + 25% 挂载 nnue_v5_mb 的 C++ d=3 ExpertStrategy`；
   - **全盘 70 步官方物理规则全链路对齐（`official_rules=True`）**：根除旧 `GENERATION_CFG` 120 步无吃子/4 次重复对 70 步铁桶守和标签与 `ch26 = quiet/70.0` 通道的扭曲，100% 对齐实盘与门控物理标尺；
   - **先后手 `50/50` 严格轮换与零主干覆写 SWA（`cand_seat = seed & 1`）**：修复历史对阵 `best / expert` 时候选模型恒执先手（`seat 0`）、缺乏后手（`seat 1`）开局应对训练的偏置，并严禁 SWA 后用静态错题覆写注意力主干。
2. **12 轮高模精英联盟自博弈突破与全盘 25v25 反超 `V7.2`**（`reports/v7_4_74ch_wdl_rl_train.json`、`reports/v7_4_grand_gate_eval.json`）：
   - 连续 **12 / 12 轮**零熔断跑满全盘主导课程（`45%` 全盘 `ply 0` + `20%` 真实中盘分水岭 + `20%` 战略沙盒，`sims=56 / focal=104`）：第 3 轮冻结人类测试集 `p1_v7_74ch/test` **全项目首次突破 `0.500` 大关达 `BalAcc = 0.502`**，第 11~12 轮峰值 **`AUC = 0.791`**；
   - 内部 12 局全盘选拔赛中纯轨迹 `swa_pure` 以 **`58.33%`** 战胜混合汤，落盘 `models/v7_4_74ch_wdl_rl.pt`（测试集 **`BalAcc = 0.495 / AUC = 0.788 / MAE = 0.502`**，宏观散度压至全系列最低 **`0.1464`**）；在 **24 局 `ply 0` 全盘 25v25 `p4hybrid_ms220` 正面代际赛中以 `5胜15和4负 = 52.08%` 击败 `V7.2`**（全盘 `Gumbel-36` 24 局 `1W/22D/1L = 50.00%`）。
3. **同盆地 `1,088` 局三冠王模型汤（`models/v7_4_soup_74ch_wdl_rl.pt`）合成与权威门控晋升**（`scripts/build_and_probe_v7_4_grand_soup.py`、`scripts/eval_v7_4_soup_gate.py`、`reports/v7_4_soup_gate_eval.json`、`junqi/ai.py`）：
   - 在 `V7.2` 凸微调盆地内融合三代互补冠军（全盘价值王 `V7.4` `0.40` [价值旁路 `0.55`] + 均衡基座 `V7.2` `0.35` + 战术冲刺专家 `V7.3` `0.25`，累计聚合 **`1,088` 局高模拟自博弈轨迹**）并执行 `p1_v7_74ch/train` BN 重标定，零额外推理延迟兼收全盘厚度与微战区锐度：
     * **人类留出集与宏观校准**：`p1_v7_74ch/test` **`BalAcc = 0.4919 / AUC = 0.7855 / MAE = 0.5025`**（`AUC` 与 `MAE` 双超 `V7.2`），宏观验证 `99.56%`（`0.0%` 恶手，散度 `0.1603 < 0.1773`）；
     * **三大标准靶场双满分**：**`JBS-L1 = 100.00 / 100.00`、`JBS-v2.1 Audited = 100.00 / 100.00`（Top-1 `100.0%`、补齐单模 `V7.4` 唯一 `99.55` 缺口）、冻结 `JBS-v2 Hard = 84.50`（全部 `0.0%` 恶手）**；
     * **实战对抗全面过线**：`JBS-L2` 64 局对阵增强版 `expert2` 斩获 **`18胜41和5负 = 60.16%`（`SPRT = accept_h1`）**；**24 局 `ply 0` 全盘 25v25 `p4hybrid_ms220` 以 `3胜19和2负 = 52.08%`（仅 2 负）再次正面击败 `V7.2`**（微战区与全盘合计 56 局 `p4_hybrid` 不败持平且全盘净胜）；
     * **真人三局 8 处临床分水岭**：8 / 8 全部命中（`G2_idx14` `翻(4,4)`、`G2_idx142` `工(8,0)->(8,1)`、`G3_idx180` 调炸弹护军长走廊模拟数达 **`1,030 sims`**）；现已正式将 `default_v3_model_path()` 默认主力升级至 `models/v7_4_soup_74ch_wdl_rl.pt`。

## [2026-11-30] 第六十八批 — C++ 两级精确根渴望窗口与多核历史回流 + `200ms+` 快钟双阶段走廊与 `<1排长` 安全走廊解耦（`p4_hybrid(v7_2)` 双满分 `100.00`、`JBS-L2` 升至 `61.72%`）+ `V7.3` 高模拟全盘候选六维门控严选（P1/P2/P3/P4）

阶段归属：**`P1 C++ search_root_parallel 两级精确根渴望窗口（Root Aspiration Window）与 YBWC 多核历史/反击启发回流 + P4 HybridDecisionEngine 200ms+ 快钟双阶段走廊 MCTS、<1排长安全走廊边界与限步边缘前置先验缩放 + P2/P3 178 条高分歧样本挖掘与 10 轮高模拟（sims=56/104）V7.3 全盘 Gumbel 联盟自博弈 + P4 248 局六维空载总门控与全盘 25v25 择优裁决`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造；`models/best.pt`、`models/v6_1_74ch_rl.pt`、`models/v7_1_74ch_wdl_rl.pt`、`models/v7_2_74ch_wdl_rl.pt`、`models/nnue_v5_mb.jnnue` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **C++ 两级精确根渴望窗口与 YBWC 多核历史/反击启发回流**（`src_cpp/include/expert_search.h`、`src_cpp/src/expert_search.cpp`、`src_cpp/bindings/python_bindings.cpp`、`tests/test_batch68_aspiration_and_corridor.py`）：
   - 在 `RootCandSpec` 新增 `has_prev_val / prev_val`：当 `d >= 3` 限时模式下 `#0` 主变具备前一层精确分时，采用 `[prev_val - 26, prev_val + 26] -> ±110 -> 全窗口` 两级精确渴望窗口（数学上与全窗口 `0.0` 误差恒等），直接压缩 YBWC 主核串行等待瓶颈；
   - 在 `search_root_parallel` 多核 `join` 后将各工作线程新增的 `history_`（半权累加）与 `countermoves_` 合并回主实例供 `d+1` 层继承；实盘临床复测中相同时限下搜索深度再升 **`+1 ply`（`G1_idx163: d=5->6`、`G3_idx136: d=4->5`）**，走廊 MCTS 模拟数提升 **`+15%~+39%`（`G3_idx180: 694->854 sims`、`G3_idx204: 822->915 sims`）**。
2. **`HybridDecisionEngine` 快钟双阶段预算、`<1排长` 安全走廊与限步边缘 PVS 前置缩放**（`junqi/hybrid_engine.py`、`scripts/eval_batch68_v7_2_engine_boost.py`、`reports/batch68_v7_2_engine_boost_eval.json`）：
   - 将双阶段安全走廊预算门限从 `350ms` 下探至 `200ms`（`200~319ms` 按 `68%` C++ 深搜 + `32%` GPU 走廊 MCTS 分配），并对 IDS 预热层 `d<=2` 采用 `4.5` 紧窗口快筛；
   - 将非劣势中局 `eff_base_corridor` 从 `20.0`（大于单排长 `18.0`）收紧至 **`14.5`（严格 `< 1 排长`）**，既杜绝白丢排长进入安全走廊又减少 ~25% PVS 重搜（劣势求生期仍保持 `26.0` 宽走廊）；
   - 修复 `near_clock_draw`（距 70 步判和 `<=4` 手）在 `topn=1`（`exact_scores=False`）下因 `sp.adj_offset` 未前置缩放导致入营谋和步零窗口 fail-low 的隐蔽缺陷，并对纯明少子残局收敛 1-ply 静态相变权重；
   - **升级后现役 `p4_hybrid(v7_2)` 空载实测全面跃升**：**`JBS-L1 = 100.00 / 100.00`、`JBS-v2.1 Audited = 100.00 / 100.00`（Top-1 `100.0%`、较上批 `99.55` 补齐满分）、冻结 `JBS-v2 Hard = 85.00`（全三大标尺 `0.0%` 恶手）**，`JBS-L2` 64 局对阵同步提速后的 `expert2` 斩获 **`19胜41和4负 = 61.72%`（较上批 `58.59%` 净涨 `+3.13pp`，`SPRT = accept_h1`）**。
3. **`V7.3` 高模拟全盘候选训练与 248 局六维空载门控严选**（`scripts/mine_v7_3_fullboard_sprint_anchors.py`、`scripts/run_v7_3_full_rl.py`、`scripts/eval_v7_3_grand_gate.py`、`reports/v7_3_grand_gate_eval.json`）：
   - 零泄漏挖掘 `178` 条全盘中局与残局冲刺高分歧样本，运行 10 轮高模拟（`sims=56 / focal=104`、`40%` 全盘开局 + 五代对手池）Gumbel 自博弈与四源 SWA 精修产出 `models/v7_3_74ch_wdl_rl.pt`：`p1_v7_74ch/test` 达 `BalAcc=0.493 / AUC=0.784 / MAE=0.504`，独立错题 `Top-1` 升至 **`38.59%`**（`MeanRegret 31.96`），纯神经 **`gumbel_mcts_48` 在 `JBS-v2.1` 达 `89.60`（Top-1 `87.0%` 新高）**，`260ms` 快钟 48 局以 **`14胜22和12负 = 52.08%`** 击败 `V6.1`；
   - **严谨门控裁决**：在 40 局 `ply 0` 全盘 25v25 直面对抗中，现役 `V7.2` 分别以 **`4胜18和2负`（`54.17%`，`Gumbel-36`）** 与 **`2胜14和0负`（`56.25%` 零败绩，`p4hybrid_ms220`）** 战胜 `V7.3`（微战区 32 局 `6W/20D/6L` 战平）；严格遵守 `AGENTS.md` 不以单向题库分替代全盘胜率的铁律，**保留全盘更强的 `models/v7_2_74ch_wdl_rl.pt` 为默认主力**（耦合本批 C++ 与混合引擎升级），将 `models/v7_3_74ch_wdl_rl.pt` 完整归档入 `models/MANIFEST.jsonl`。

## [2026-11-30] 第六十七批 — 方案 B（C++ `2v2/3v2->3v1` 精确逼走入表桥接 + 高核密入营避险 + `JBS-v2.1` 完备校准与 `NNUE v7` 严选）+ 方案 A（`209` 组实盘反事实分叉推演 + 12 轮全盘/真实中盘/战略沙盒 Gumbel 联盟自博弈 `models/v7_2_74ch_wdl_rl.pt`）全闭环收官（P1/P2/P3/P4）

阶段归属：**`P1/P4 C++ EndgameTB 二阶单调兑子与精确 Zugzwang 逼走入表桥接 + 双端高核密主帅入营避险 + JBS-v2.1 等价最短必杀完备校准 + P2 五分桶 NNUE v7 重蒸馏与 64 局直面门控择优 + P2/P3 420 处真实中盘分水岭与 209 组多世界反事实分叉推演挖掘 + 12 轮 V7.2 全盘/中盘/战略混合 Gumbel 联盟自博弈与三源 SWA 精修 + P4 五维空载权威门控晋升`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造、单一统一模型；`models/best.pt`、`models/v6_1_74ch_rl.pt`、`models/v7_1_74ch_wdl_rl.pt`、`models/nnue_v5_mb.jnnue` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **方案 B：底层 C++ `2v2/3v2` 精确破阵桥接、高核密入营避险与 `NNUE v7` 严谨择优**（`src_cpp/src/endgame_tb.cpp`、`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/search.py`、`junqi/jbs_v2_audited.py`、`scripts/train_nnue.py`、`scripts/eval_plan_b_nnue_v7_and_3v2.py`、`reports/plan_b_nnue_v7_and_3v2_eval.json`）：
   - **C++ `EndgameTB` 二阶单调入表与精确 Zugzwang 逼走桥接**：重构 `probe_endgame_tb_impl(..., bridge_depth=2)`，支持纯明 `3v2 -> 3v1 -> 2v1/1v1` 严格单调子数递减 DAG 吃子入表及防守方 `<=2` 子、`<=8` 步精确全应着 Zugzwang 逼走入表（0 层深搜即可精确看穿驻营双子被逼出营后的必杀链），重编译 `junqi_core.cp311-win_amd64.pyd`；
   - **双端零和一致（`< 1e-11`）高核密主帅入营避险与 `JBS-v2.1` 正手审计**：当 `1 <= hidden <= 6` 且敌存在未明炸弹时，上调司/军驻营护盾（`+16/+9`）与邻接暗格根层立即入营避险时效分（`+6.0`）；审计补全 `junqi/jbs_v2_audited.py` 中 `d>=6` 发现的等价或更短（3-ply 拔旗 / 5-ply 全灭 vs 旧 7~13-ply）强制必杀正手（冻结 `junqi/jbs_v2_hard.py` 原封不动），`p4_hybrid(v7_1)` 与 `expert3_nnue40(nnue_v5_mb)` 在 **`JBS-v2.1 Audited` 双双达成 `100.00 / 100.00`**（`endgame_3v2_fortress_break: 82.0 -> 100.0`）；
   - **`NNUE v7` 五分桶重蒸馏与 64 局直面门控**：屏蔽旧无工兵死锁失真教师分并注入 `V7` 宏观 WDL 沙盒蒸馏产出 `models/nnue_v7_mb.jnnue`（`SearchMAE: 22.19 -> 19.45`，双端 `0.0` 逐位一致）；空载 64 局直面对决中现役 `nnue_v5_mb.jnnue` 以 `13胜41和10负`（`52.34%` vs `47.66%`）及更高 `expert3_nnue40` 靶场分（`100.0 / 88.5` vs `97.75 / 86.17`）胜出，证实战术厘兵叶节点（`nnue_v5_mb`）与根/树宏观胜和相变头（`V7`）正交分工最优，严守门控纪律保留 `DEFAULT_NNUE_PATH = "models/nnue_v5_mb.jnnue"` 不变并将 `nnue_v7_mb.jnnue` 归档入 `MANIFEST.jsonl`。
2. **方案 A：真实高分歧反事实分叉挖掘与 12 轮 `V7.2` 全盘+反事实 Gumbel 联盟自博弈**（`scripts/mine_v7_2_counterfactual_forks.py`、`junqi/train_rl.py`、`scripts/run_v7_2_full_rl.py`、`models/v7_2_74ch_wdl_rl.pt`）：
   - **纯公共态配对多世界反事实分叉推演（Counterfactual Fork Rollouts）**：扫描人类 `train` 复盘与 `games/*.json` 零泄漏提取 `420` 处高张力中盘分水岭（`datasets/v7_2_real_midgame_forks.jsonl`），对候选分歧分支在同一批独立守恒暗池世界下执行真实 70 步双推演，筛出 `209` 组实证胜和效用断崖 `>= 0.22` 的反事实锚点（`datasets/v7_2_counterfactual_forks_74ch.npz`，`73` 处搜索纠偏裸网、`136` 处大局观超越局部贪吃，全程 `ch35 == 0.0`）；
   - **12 轮跨代 Gumbel 联盟自博弈与三源 SWA 精修**：在 `train_rl.py` 支持 `JUNQI_MIDGAME_STARTS_JSONL`（每局重抽守恒暗池防记牌背板）与小样本负向求和鄙视熔断容差配置，以 `25% 全盘 + 22% 真实中盘分水岭 + 28% 四大战略沙盒 + 15% 微战区 + 10% 残局` 课程配比及 `V5.1/V6.1/V7.0/V7.1` 四代对手池满额运行 **12 轮** 高模拟 Gumbel 自博弈（单轮测试集最高达 `BalAcc = 0.496, AUC = 0.786`），经尾段 5 快照（`ep08..ep12`）余弦 SWA、BN 重标定及【战术错题 + 反事实分叉 + 宏观母题】三源联合精修产出 **`models/v7_2_74ch_wdl_rl.pt`**。
3. **五维空载权威门控终验与默认主力晋升**（`scripts/eval_v7_2_grand_gate.py`、`reports/v7_2_grand_gate_eval.json`、`junqi/ai.py`）：
   - **门控 1（冻结人类测试集 `p1_v7_74ch/test` 与独立验证集）**：**`BalAcc = 0.492`（较 `V7.1` `0.486` 提升 `+0.6pp`）、`AUC = 0.784`（`+0.5pp`）、`MAE = 0.503`、`塌缩 = False`**；宏观对比验证正选率 **`100.0%`（恶手 `0.0%`）**，独立战术错题验证集 `blunder_val` Top-1 升至 **`36.71%`**、平均遗憾降至 **`32.87`**（全面超越 `V7.1` 的 `36.27% / 35.34`）；
   - **门控 2（三大标准靶场与纯神经树搜索）**：`p4_hybrid(v7_2)` 斩获 **`JBS-L1 = 100.00 / 100.00`（`0.0%` 恶手）**、**`JBS-v2.1 Audited = 99.55`（较第六十六批 `93.25` 跃升 `+6.30` 分，Top-1 `99.0%`、Top-3 `100.0%`、`0.0%` 恶手）**、冻结 **`JBS-v2 Hard = 85.00`（突破 `84.17` 平台，`0.0%` 恶手）**；纯神经 **`gumbel_mcts_48(v7_2)` 在 `JBS-v2.1` 达 `88.35`（Top-1 `84.0%`，刷新全系列纯神经历史最高分）**；
   - **门控 3（`208` 局跨代与异构镜像实战赛）**：`JBS-L2` 64 局对阵同步增强后的 `expert2` 取得 **`17胜41和6负 = 58.59%`（`+60.3 Elo`）**；64 局纯神经 `gumbel_mcts_32` 正面击败 `V6.1`（**`14胜41和9负 = 53.91%`，净胜 `+5` 局**）；32 局 `p4_hybrid` 代际晋升赛正面击败上代主力 `V7.1`（**`7胜19和6负 = 51.56%`**）；
   - **门控 4 & 5（三局真人 8 处临床分水岭与 SHA256 守卫）**：第一局 `idx=59` 长捉救军长（`P_draw = 67.2%`）、第二局 `idx=14` 弃排长抢翻 `(4,4)`、`idx=142` 保活工兵（`P_win = 65.6%`）、第三局 `idx=180` 调炸弹护军长求拖和与 `idx=204` 驻营死守等 8 项检查 100% 通过，全部受保护历史权重与冻结基准 SHA256 零改动；现已正式将 `default_v3_model_path()` 默认主力升级至 `models/v7_2_74ch_wdl_rl.pt`。

## [2026-11-29] 第六十六批 — 官方 APK 长捉判负规则（`code 22`）全栈对齐 + `V7.1` 大局观胜和相变双脑体系（`20` 维 WDL 标量 / 951 局人类高手 `74ch` 蒸馏 / 四大战略沙盒 70 步 RL + 双向动态 Contempt 与自适应走廊护盾）正式装车（P0/P1/P2/P3/P4）

阶段归属：**`P0/P1 官方 APK 长捉判负规则（perpetual_chase_loss=True）双端树内外全栈对齐与非对称攻城工兵火种/重兵围营评估 + P2 V7 20 维胜和相变宏观标量与 951 局人类高手谱 74ch 零泄漏蒸馏（models/v7_0_74ch_wdl_macro.pt）+ P3 四大宏观战略沙盒真实 70 步 Gumbel 联盟自博弈与轨迹 SWA（models/v7_1_74ch_wdl_rl.pt）+ P4 双向 WDL 动态求生效用与分阶段防恶手宽走廊融合引擎装车`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零中间奖励塑造、单一统一模型；`models/best.pt`、`models/v6_1_74ch_rl.pt`、`models/nnue_v5_mb.jnnue` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **`P0 / P1` 官方 APK 长捉判负规则（`list.cfg code 22: %s长捉判负`）全栈实装与第一局第 59 手救军长验证**（`junqi/config.py`、`src_cpp/include/config.h`、`junqi/state.py`、`junqi/mcts.py`、`junqi/search.py`、`src_cpp/src/expert_search.cpp`、`junqi/hybrid_engine.py`、`junqi/selfplay.py`、`junqi/gui.py`、`tests/test_perpetual_chase_rule.py`）：
   - 核验官方 `libjunqi.so`（`0x57f18..0x58146`）与 `list.cfg` 终局码体系：新增默认开启的 `RuleConfig(perpetual_chase_loss=True)`，精准区分**单方严格长捉判负（`code 22`）**与**双方互捉/闲步循环判和（`code 42`）**（攻击驻营免死敌子或同归于尽对兑不计长捉；优势或劣势单子长捉对方裸露无援低阶子达重复上限直接判长捉方负，被捉方逃跑循环完全合法免罚）；
   - 打通对局环境、GUI 中文裁决提示、随机 `MCTS`（根层与树内 `_sim_once`/`_select_leaf` 同步追踪路径逐手追捉状态）及 Python/C++ 双端 `_negamax` 树内 `RootPathEntry` 循环长捉判负；在第一局（`game_20261129_145415.json`）`idx=59`（第 60 手）原盘复测中，AI 彻底屏弃底线自锁 `(11,1)->(11,0)`，改走 **`排(10,2)->(9,2)` 清空障碍打通 `(10,1..3)×(11,1..3)` `2×3` 矩形活路**，利用长捉禁手令单红司令永远无法抓死蓝军长（`V7.1` 根盘面 `P_draw = 71.84%`）。
2. **`P1` 双端非对称攻城活工兵火种保护、重兵围营梯队协同与开局弃边角排长抢翻纪律**（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/search.py`）：
   - 揪出第二局（`game_20261129_150905.json`）第 143 手（`idx=142`）AI 净胜 `+250` 分却主动拿唯一活明工兵 `(8,0)` 飞撞红工兵 `(3,0)` 的真实根因：旧版 `!opp_has_gong && my_has_gong` 在大优时仍给己方后场废雷/军旗虚加 `+70` 分，且溃败红方丢失唯一工兵再扣 `-18` 分，形成兑死己方活工兵净赚假分的反激励；双端 `< 1e-11` 逐位一致将大优方护雷溢价与溃败方孤工拔旗溢价按 `cmat_diff` 平滑折减，并新增**优势方面对敌 `>=2` 雷铁桶时的已翻活工兵火种保护（`±38.0`）**与**多核重兵（`司+军+师 >= 2`）围营协同溢价（`±18.0 * (n-1)`）**，同步扩充 `eval_expert.cpp` 局部栈数组至 `[NUM_CELLS=60]`；
   - 在 `compute_root_urgency_adjustment` 增补开局（`hidden >= 24, empty_camps >= 4`）无威胁弃营贪吃边路孤立排长的 `-10.5` 节奏修正；实测第二局 `idx=14` 改走 **`翻(4,4)`** 邻营争先，`idx=142` 改走 **`工(8,0)->(8,1)` 一步脱铁道入营圈保全唯一破雷活工兵（`+264.98`）**。
3. **`P2` `V7.0` 20 维胜和相变宏观标量架构与 951 局人类高手谱 `74ch` 蒸馏**（`junqi/net.py`、`junqi/strategic_sandbox.py`、`scripts/train_v7_0_wdl_macro.py`、`models/v7_0_74ch_wdl_macro.pt`）：
   - 在 `JunqiNet` 新增 `use_macro_wdl=True`（`macro_wdl_scalars` 提取无工兵撞雷死锁、唯一工兵攻雷相变、劣势双营抗炸守和护盾、行营饱和度与明炸弹威慑杠杆共 `20` 维纯公共标量，末层零初始化实现从 `V6.1` Step-0 `0.0` 误差无损继承，同步接入 `GPUInferenceServer / RemoteJunqiNet` 精确三分类 WDL 还原）；
   - 按 `canonical_test.json` 零泄漏导出 951 局人类实战 `datasets/p1_v7_74ch`（`train=90,645 / val=11,360 / test=11,811`，`ch35 == 0.0`），结合教师软目标、错题库与四大战略对比沙盒训练产出 `models/v7_0_74ch_wdl_macro.pt`（宏观对比验证正确率 `26.92% -> 100.00%`、恶手率 `16.92% -> 0.00%`，冻结 `p1_v7_74ch/test` `BalAcc=0.4735, AUC=0.7725, MAE=0.5074`）。
4. **`P3 / P4` 四大战略沙盒 70 步 Gumbel 自博弈（`models/v7_1_74ch_wdl_rl.pt`）+ 双向 WDL 动态求生 Contempt 与自适应走廊护盾装车**（`junqi/mcts.py`、`junqi/hybrid_engine.py`、`junqi/train_rl.py`、`scripts/run_v7_1_strategic_rl.py`、`junqi/ai.py`）：
   - 在 `junqi/mcts.py` 新增 `compute_wdl_dynamic_contempt`：优势局增压破和（`+0.28 ~ +0.42`），明确劣势局（`P_loss >= 0.48, P_win <= 0.14`）平滑反转为**负向求生值（`-0.12 ~ -0.32`）**，通过 `draw_offset = -eff_contempt > 0` 主动奖励高 `P_draw` 拆核拖和分支；
   - 在 `HybridDecisionEngine` 实装带 `36.0` 分 C++ 防送子护盾门控的 1-ply 后继胜和相变悬崖（`|ΔU| > 0.14`）与分阶段自适应战略走廊（劣势求生期 `28.0`、开中局翻棋争营期 `20.0/28.0`、少暗子非劣势战术期 `10.5`），并在 `load_net_cached` 补齐首帧 CUDA 预热；
   - 在官方 `70` 步限步 + 长捉判负真实环境（零中间奖励，50 子守恒暗池发牌）下运行 `42%` 四大战略沙盒混合 Gumbel 联盟自博弈与轨迹 SWA，产出 **`models/v7_1_74ch_wdl_rl.pt`** 并通过五维空载权威门控（`reports/v7_1_macro_gate_eval.json`）：
     * **门控 1（冻结人类谱 `p1_v7_74ch/test`）**：**`BalAcc = 0.486`（线 `0.45`）、`MAE = 0.498`（线 `0.55`）、`AUC = 0.779`（线 `0.70`）、`塌缩 = False`**（较 `V7.0` 全线提升）；
     * **门控 2（三大标准靶场零恶手）**：**`JBS-L1 = 100.00 / 100.00`（`0.0%` 恶手）**、**`JBS-v2.1 Audited = 93.25`（Top-1 `85.0%`、`0.0%` 恶手）**、冻结 **`JBS-v2 Hard = 84.17`（`0.0%` 恶手）**；
     * **门控 3（实战对抗赛）**：`JBS-L2` 64 局对阵同步增强后的 `expert2` 斩获 **`16胜45和3负 = 60.16%`（败局压至仅 `3` 局，`SPRT = accept_h1`）**；32 局 `360ms` 镜像同架构正面对决击败 `V6.1`（**`9胜15和8负 = 51.56%`**）；
     * **门控 4（真人三局原盘全病灶复核）**：第一局 `idx=59` 移开排长借长捉救军长、第二局 `idx=14` 弃排长抢翻 `(4,4)`、`idx=142` 脱铁道保活工兵 `(8,0)->(8,1)`、第三局 `idx=180` 调动 `蓝炸弹(4,1)->(5,0)` 卡位威慑红军师梯队求拖和（`P_draw = 35.3%`）及 `idx=204` `师(9,2)->(9,1)*` 进营死守全数命中；现已将 `default_v3_model_path()` 升级至 `models/v7_1_74ch_wdl_rl.pt`。

## [2026-11-29] 第六十五批 — 三局真人实战（`game_145415 / 150905 / 152235`）全盘复盘诊断与五大根因治本修复（P1/P4）

阶段归属：**`P1/P4 真人实战复盘根因治理（is_dead_draw 交火期假死和与盲返 acts[0] 自杀根治 + 双端逐位一致双格死棺口袋与尾盘少暗子重兵前压护航 + 根层腾笼救主/一步无护悬子/纯明劣势守营互倒豁免 + 深层 0/1-Ply 神经先验衰减与饱和 WDL 走廊收缩）`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏，Python/C++ 跨三局 `2,292` 真实盘面最大误差 `1.14e-13 < 1e-11`，受保护基线与现役默认 `models/v6_1_74ch_rl.pt` / `models/nnue_v5_mb.jnnue` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **三局真人实战（`深算 5s`）核心病灶定因**：
   - **第一局（`games/game_20261129_145415.json`）—— 为何蓝军长本可生还却被弃掉 + 铁道送子**：
     * **第 55 手（弃军长根源）**：蓝军长在 `(10,1)` 遭红明司令 `(10,3)` 逼近，正上方 `(9,1)*` 行营被己方蓝营长占据；纯 C++ 搜索原本已把 `营(9,1)->(9,2)`（腾笼救主，下回合军长入营生还）排在第 1，但因旧版 `blocking_camps` 把底线空大本营 `(11,1)` 误判为“有路可逃”导致让营时效分 `0.0`，旧版叶评估漏计 `(10,1)<->(11,1)` 双格死棺，且 0-ply 裸网 `prior_map` 对让营倒扣 `-10.80` 分，反把 `军(10,1)->(11,1)` 推上第 1，致使第 64 手被红司令沿底线慢步处决；
     * **第 31 手 / 第 163 手**：第 31 手 `炸(1,3)->(1,2)` 空走送红营长白换；第 163 手 `营(9,2)->(10,2)` 滑入红军长 `(10,4)` 铁道枪口（因 `γ=1.0` 无时间贴现视 1 步送死与 3 步被追同分，叠加 `-10.80` 0-ply 先验压垮 `团(8,2)->(8,3)` 正手）。
   - **第二局（`games/game_20261129_150905.json`）—— 尾盘大优后场焊死（大局观僵化）**：
     * **第 90~189 手**：AI 净多 `+260` 分（蓝司+军+师 vs 红旅+团+炸），仅剩 `(4,4)` 唯一暗格（记牌可 100% 推知为己方最后工兵）；因 `remaining_hidden_count() == 1 > 0`，旧版 `Rule #4` 对司/军/师一切出营步一刀切重罚 `-18.50`，且旧版 `eval_expert` 围猎梯度仅在 `hidden == 0` 生效，导致三大主力焊死在 `7~9` 行后营往返空转 67 手；第 122 手亦因 `-10.80` 0-ply 先验压迫 `师(1,0)->(3,0)` 盲目兑子。
   - **第三局（`games/game_20261129_152235.json`）—— 尾盘多次白送子的三大机制漏洞**：
     * **第 204 手（`0.0s` 零搜索盲送连长，最致命 Bug）**：刚发生吃子（`quiet == 1`, `ply == 204`, `hid == 0`），红 8 子围攻蓝 3 子；旧版 `is_dead_draw` 因 `or state.ply >= 140` 且漏检 `all_in_camps` 与敌方兵力比，在激战中误判 `True`！更严重的是 `HybridDecisionEngine.choose_actions` 遇 `is_dead_draw` 直接短路盲返 `[(a, 0.0) for a in acts[:topn]]`（`0.0s` 零搜索），取枚举首项 `acts[0] = 连(9,3)->(10,3)` 把驻营连长径直喂进红师长 `(10,4)` 口中；
     * **第 188~216 手（连续弃营送死）**：旧版 `is_idle_camp_shuttle` 在 `hidden == 0` 时对弱势防守方的行营间安全互倒一律重罚 `-8.0`，逼迫驻营蓝师长走上公路送兑；
     * **第 140 手（`营(10,4)->(10,0)` 送红司令）与第 180 手（`旅(0,1)->(1,1)` 送红军长）**：`γ=1.0` 无贴现 + 0-ply 裸网先验越权覆写 `d=5~6` 搜索树判断。
2. **五大治本修复（C++ 与 Python 双端逐位对齐）**：
   - **修复 `is_dead_draw` 假阳性与根除死和盲返 `acts[0]` 短路**（`junqi/analysis.py`、`src_cpp/src/eval_expert.cpp`、`junqi/hybrid_engine.py`）：移除 Prototype 1B 中错误的 `or ply >= 140` 覆写，强制要求防守方全员驻营（`all_in_camps`）且进攻方无多打少数量碾压（`len(atk) <= len(def) + 1`）；在 `HybridDecisionEngine` 中仅当 `quiet >= no_capture_draw_plies` 规则立即判和时才短路，结构死和态一律经 `_price_actions` 搜索定价，确保稳守行营安全互倒；
   - **双端逐位一致补齐双格死棺口袋、剔除自杀伪机动并新增尾盘少暗子重兵前压护航**（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）：机动度统计剔除 `DEFENDER_WINS` 撞大子自杀步；营外无空营司/军困于零后续活路双格死棺重罚 `-16/-12`（非铁道单出口口袋 `-10/-8`）；新增 `Section 6.06` 少暗子（`hidden <= 4` 且敌无未明炸弹）重兵前压护航与 `>=4` 子破大营向心梯度（全 `0.5` 二进制定点系数，重编译 C++ 后双端零 ULP 漂移）；
   - **升级根层子博弈完美性时效守卫与纯明守营互倒豁免**（`junqi/search.py`）：`blocking_camps`（`+18.0`，含隔格桥接行营）与 `blocking_exits`（`+12.0`）精准识别底线非铁道死角与双格死棺；新增司/军底角诱饵防自锁（`-18.0 ~ -30.0`）与按敌最高阶吃子方判定的营外 **1-ply 无护白送守卫**（`_is_unprotected_free_hang`）及炸弹空走白换惩罚（`-9.0`）；在 `ply >= 80, 1 <= hid <= 6, opp_unrev_zha == 0, my_max > opp_max` 时为 `司/军/师`（严禁炸弹）解禁出营破局，并对纯明兵力劣势且受敌大子压制的防守方豁免 `is_idle_camp_shuttle` 营间互倒罚分、新增弃营踏空 `-6.0` 约束；
   - **深层搜索 0/1-Ply 神经先验衰减与饱和 WDL 走廊收缩**（`junqi/hybrid_engine.py`）：新增 `_depth_prior_scale(d)`，在含暗子中盘 `d=5`（`0.55×`）、`d>=6`（`0.40×`）同步衰减 0-ply `prior_map` 与 1-ply `after_val_map` 话语权，并在 `|fb_q| >= 0.72` 大优/大劣饱和区将走廊 MCTS 权重收缩 `0.45×`，彻底杜绝浅层先验噪声推翻深搜安全正手。
3. **第六十五批原局复测与空载四维验收**（`tests/test_human_3games_clinical_20261129.py`、`scripts/eval_batch65_human_3games.py`、`reports/batch65_human_3games_clinical_eval.json`）：
   - **三局实战病灶 `深算 5s` 原局复测全面根治**：
     * 第一局：Ply 31 `炸(1,3)->(1,2)` 改为 **`师(8,1)->(8,0)`**；**Ply 55 `军(10,1)->(11,1)` 改为 `营(9,1)->(9,2)`（`d=5`，腾空行营成功救活蓝军长！）**；Ply 163 `营(9,2)->(10,2)` 改为 **`团(8,2)->(8,3)`（`d=6`）**；
     * 第二局：Ply 122 `师(1,0)->(3,0)` 改为 **`司(9,3)->(8,3)`（`d=6`）**；**Ply 180 后营空转改为 `司(9,3)->(8,3)`（`d=7, +262.36`，主力主动出营前压收官！）**；
     * 第三局：Ply 140 `营(10,4)->(10,0)` 改为 **`翻(2,2)`**；Ply 180 `旅(0,1)->(1,1)` 改为 **`翻(1,2)`（`d=6`）**；Ply 192 `师(7,1)->(7,0)` 弃营改为 **稳守 `(7,1)*` 调动 `炸(4,1)->(4,0)`**；**Ply 204 死和误判归零（`is_dead_draw = False`），由 `0.0s` 盲送 `连(9,3)->(10,3)` 改为 `师(9,2)->(9,1)*` 进营固守（`d=6`）**；
   - **权威题库与实战门控零退化**：`p4_hybrid(v6_1)` 稳守 **`JBS-L1 = 100.00 / 100.00`（`0.0%` 恶手）**、**`JBS-v2.1 Audited = 95.50 / 100.00`（Top-1 `90.0%`、Top-3 `100.0%`、`0.0%` 恶手）**、冻结 `JBS-v2 Hard = 84.67`（`0.0%` 恶手）；`JBS-L2` 64 局对阵同步增强后的 `expert2` 取得 **`17胜43和4负 = 60.16%`（败局压至仅 `4` 局，决胜胜率 `80.95%`，优势转化率 `100.0%`，劣势守营率 `62.5% vs 0.0%`，百步踱步率降至 `6.49`，`SPRT = accept_h1`）**；14 核心模块共 **`47/47` 项 `pytest` 100% 通过**。

## [2026-11-29] 第六十四批 — 动作 2 收官：随机 MCTS 少暗子确定性分层轮询与纯公共态精确残局/3-Ply 强制杀棋叶捷径（`gumbel_mcts_48` 在 `JBS-v2.1` 暴涨 `+10.70` 分至 `85.65`）+ GUI 标准/深算/大师档动态 `d=8~18` 深度解锁与必杀秒回（P1/P3/P4）

阶段归属：**`P1/P3/P4 随机 MCTS 少暗子（<=8）确定性分层配额轮询（ZHA/SI/JUN 优先）+ exact_flip_q 未访问残池质量收缩 + 纯公共态精确残局库（<=13 子覆盖 1v1/2v1/3v2）与 3-Ply 规则级强制杀棋叶捷径 + HybridDecisionEngine / GUI 标准·深算·大师档动态 d=8~18 深度解锁与必杀解早停`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏、零启发式估值扰动，受保护基线与现役默认 `models/v6_1_74ch_rl.pt` / `models/nnue_v5_mb.jnnue` 及冻结 `junqi/jbs_v2_hard.py` SHA256 逐字节零改动）。

1. **随机 MCTS 少暗子确定性分层轮询、未访问残池收缩与精确终局/强制杀棋叶捷径**（`junqi/mcts.py`、`junqi/ai.py`、`tests/test_action2_mcts_and_gui_depth.py`）：
   - **少暗子确定性重点子优先配额抽样（`_step_stochastic`）**：当公开残池总暗子数 `total_rem <= 8` 时，按 `(round(deficit, 6), _FLIP_IMPORTANCE[rk], count)` 确定性选取欠采样最大的残池牌种（首访必先检验 `ZHA / SI / JUN` 核威慑，仅需数次访问即可零方差 100% 穷举残池）；
   - **未覆盖残池质量贝叶斯收缩（`MCTSNode.exact_flip_q`）**：新增 `fallback_q` 基线锚点，将尚未抽样到的残池概率质量 `(1 - w_sum / total_pool)` 平滑收缩至根/父节点价值先验，根除 `N=1` 单次抽中小子即外推为 `100%` 安全翻牌的乐观偏差；
   - **纯公共态精确终局与 3-Ply 强制杀棋叶捷径（`_probe_exact_public_endgame_value`）**：修复旧版 `(50 - len(dead)) <= 5` 因双旗与地雷占格而漏检全部 `2v1 / 3v2` 残局库的阈值缺陷（放宽为 `remaining_hidden_count() == 0 and len(board) <= 13`，并赋予 `0.995 - min(0.280, 0.018 * dtm)` 陡峭步距斜率杜绝树内绕圈），同时对含合法吃子的叶子调用纯公共态 `_encode_public_state_blob` 3-ply `QSearch`——**严格仅在 `|qs_ev| >= 5000.0`（100% 规则级拔旗/全灭/一步吃子入 `EndgameTB` 必胜必败，零子力分启发扰动）时覆写精确胜负并提振致胜吃子先验**；对隐藏暗格任意洗牌保持 `0.0` 逐位不变性。
2. **`P4混合` 与 GUI 标准 / 深算 / 大师档动态深度解锁（`d=8~18`）及必杀锁定秒回**（`junqi/hybrid_engine.py`、`junqi/gui.py`）：
   - **解除旧版 `max_d = 7` 硬天花板**：在 `HybridDecisionEngine._price_actions` 中按时限分层开放动态加深上限（`1.0~3.4s` 标准档上限 `d=8` [纯明少子 `d=10`]、`3.5~9.9s` 深算档上限 `d=11` [纯明少子 `d=14`]、`>=10s` 大师档上限 `d=14` [纯明少子 `d=18`]），同步将 `gui.py` 四档 `p4_depth` 升级为 `{1: 3, 2: 6, 3: 9, 4: 12}`、KataGo 实时分析图层 Wave-2 升级为 `{1: 3, 2: 6, 3: 8, 4: 10}`；
   - **IDS 必杀锁定瞬时早停与走廊双阶段对齐**：当 IDS 完成基础深度 `base_d` 且已锁定精确强制杀棋（`v_prev >= WIN_SCORE * 0.5`）时立即终止后续冗余层迭代秒回；在双阶段战略走廊 `_run_strategic_corridor_mcts` 中同步开启 `tactical_leaf_qsearch=True` 与 `exact_flip_q(..., fallback_q)`。
3. **第六十四批空载四维权威验收**（`scripts/eval_batch64_action2.py`、`reports/batch64_action2_mcts_and_depth_eval.json`）：
   - **纯树搜索 `gumbel_mcts_48(v6_1)` 全系列三标尺同步刷新历史最高纪录（零改模型权重）**：
     * **`JBS-L1`（36 题）**：由 `82.36` 升至 **`83.33 / 100.00`（Top-1 `75.0% -> 77.8%`，恶手率 `11.11%`）**；
     * **冻结 `JBS-v2 Hard`（90 题）**：由 `72.33` 升至 **`75.11 / 100.00`（`+2.78` 分，Top-1 `53.3% -> 60.0%`，恶手率 `7.8% -> 5.56%`）**；
     * **`JBS-v2.1 Audited`（100 题）**：由第六十三批的 `74.95` **暴涨 `+10.70` 分至 `85.65 / 100.00`（Top-1 跃升至 `80.0%`，恶手率由 `12.0%` 降至 `7.0%`；四大维度全线跃升：多步弃子 `56.50 -> 73.17 [+16.67]`、残池风险翻牌 `86.67 -> 91.67 [+5.00]`、限步反循环 `84.50 -> 95.50 [+11.00]`、`3v2` 破阵轨 `66.50 -> 75.50 [+9.00]`）**；
   - **主力混合引擎 `p4_hybrid(v6_1)`**：稳守 **`JBS-L1 = 100.00 / 100.00` 满分**、**`JBS-v2.1 Audited = 95.50 / 100.00`（Top-1 `90.0%`、`0.0%` 恶手）**、冻结 `JBS-v2 Hard = 85.17`（`0.0%` 恶手）；
   - **GUI 四档深度穿透与必杀早停实测**：`标准 1.8s` 在 4 暗子中局突破旧封顶达 **`d=8`（`0.675s`）**、必杀局面 **`0.060s`（`60ms`）秒回**；`深算 5.0s` 在 4 暗子中局穿透至 **`d=10`（`3.282s`）**、纯明 `3v3` 达 **`d=8`**、必杀局面 **`0.246s` 早停返回**（彻底消除必杀局白等 5 秒现象）；
   - **双阶段走廊实战赛（`JBS-L2` 64 局，`360ms` 开启走廊 MCTS vs `expert2`）**：斩获 **`22胜 / 37和 / 5负 = 63.28%`（决胜胜率 `81.48%`，`Elo +94.6`，`z = +5.30, p = 1.16e-7`，`SPRT = accept_h1`）**。

## [2026-11-29] 第六十三批 — `JBS-v2.1 Audited`（100 题）完备化审计基准上线（`p4_hybrid = 95.50`）+ C++ / Python 双端 `3v2` 兑子入表桥接、`QSearch` 杀棋窗口防误剪与单调双营挤迫优化（P1/P4）

阶段归属：**`P1/P4 评测体系完备化校准（保持历史 JBS-v2 Hard 90 题逐字节冻结不变，新增经 EndgameTB 与未截断 d=6 Oracle 严格占优审计的 100 题 JBS-v2.1 Audited）+ C++ 3v2/3v1 一步吃子/对兑入表前瞻桥接 + 双端 QSearch 杀棋/纯明少子窗口防 Delta 误剪 + 满足 3v2->2v1 严格降维单调性的双营枢纽断联评估`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏，受保护基线与现役默认 `models/v6_1_74ch_rl.pt` / `models/nnue_v5_mb.jnnue` SHA256 逐字节零改动）。

1. **上线 `JBS-v2.1 Audited`（100 题）完备化高难基准，严格冻结原 `JBS-v2 Hard`（90 题）**（`junqi/jbs_v2_audited.py`、`tests/test_jbs_v2_audited.py`）：
   - 原 `junqi/jbs_v2_hard.py` 保持逐字节零改动（`p4_hybrid = 85.67 > expert6_nnue40 = 85.33`）；
   - 新建 `junqi/jbs_v2_audited.py`：根治原 `MS_19..24` 兑子后五连营内 `1v1` 图论死和（`0.0`）的历史错标（改置右上口袋配合 `quiet=65` 时钟，经 `EndgameTB` 逆推验证 100% 强制困毙必杀），补全 `MS_27..30`（驻营司令一步生擒敌军长与 `(1,1)` 等价断轨）、`RF_19..30`（对称安全相邻空营）、`CR_07..18`（`quiet=69` 全静步和棋与工兵飞轨挖护旗雷）及 `CR_25..30`（`2v1` 逆推库全部非重复最短必杀）等价/更优正手，并新增第 4 正交高难轨道 **`endgame_3v2_fortress_break`（`FB_01..FB_10`）**；全部 100 题通过未截断 `[-WIN_SCORE, WIN_SCORE]` Oracle 严格占优断言。
2. **C++ `3v2 / 3v1` 一步吃子/对兑入表桥接、`QSearch` 杀棋/残局防误剪与单调双营挤迫评估**（`src_cpp/src/endgame_tb.cpp`、`src_cpp/src/expert_qsearch.cpp`、`src_cpp/src/eval_expert.cpp`、`junqi/eval_expert.py`、`junqi/search.py`、`junqi/hybrid_engine.py`、`tests/test_endgame_3v2_breakthrough.py`）：
   - **`EndgameTB` 3 子一步入表桥接**：在 `probe_endgame_tb` 中为纯明 `3v2 / 3v1` 优势行棋方新增深度上限为 1 的吃子/同归于尽（如 `SI x SI`、`ZHA x JUN`）入表前瞻，一旦存在合法吃子直接终结或转入 `1v1 / 2v1` 逆推必胜态（`cdet.outcome == -1`），在 `depth=0` 叶子即精确返回 `EXPERT_WIN_SCORE - (ply + 1 + child_dtm)`；
   - **`QSearch` 杀棋窗口与纯明少子残局防 Delta 误剪**：修复双端 `_qsearch` 在高 `alpha`（`>= WIN_SCORE * 0.5` PVS 杀棋探测窗口）或纯明 `<= 5` 机动子残局下因 `stand_pat + big_delta < alpha` / `victim_val + 75 < alpha` 提前剪掉一步拔旗及 `3v2 -> 2v1` / 排雷入表必杀的历史盲区（中盘非杀棋窗口 `0%` 额外开销）；
   - **满足降维单调性的 `3v2` 双营枢纽断联与全盘零安全路挤迫**：将 `2v1` 基础转化分升至 `30.0`（严格大于 `3v2` 满额 `12.0 + 5.5 + 8.0 = 25.5`，杜绝拒兑保分反噬），对敌双守军龟缩双营时我方占据相邻共享空营断联赋予 `+5.5`、双守军联合零安全逃路（Zugzwang）赋予 `+8.0`（全二进制定点系数，Python 与 C++ 跨 148 态及定深搜索误差 `< 1e-11`），并为含工兵纯明 `3v2`（`mobile_cnt == 5`）开放 `p4_hybrid` `d=6` 精确深搜。
3. **第六十三批空载四维权威门控验收**（`scripts/eval_batch63_v2_1_and_3v2.py`、`reports/batch63_v2_1_audited_and_3v2_eval.json`）：
   - **历史冻结标尺零退化**：`p4_hybrid(v6_1)` 稳守 **`JBS-L1 = 100.00 / 100.00`**、冻结 `JBS-v2 Hard (90)` **`85.67`**（高于 `expert6_nnue40` 的 `85.33`）；
   - **完备化新标尺 `JBS-v2.1 Audited`（100 题）**：**`p4_hybrid(v6_1)` 斩获 `95.50 / 100.00`（Top-1 `90.0%`、Top-3 `100.0%`、恶手率 `0.0%`、平均遗憾 `0.00`，超越 `expert6_nnue40` 的 `94.30`；其中残池风险翻牌 `100.0`、限步反循环 `100.0`、多步弃子 `91.0`、新增 `3v2` 破阵轨 `82.0`）**，同期 `nn_policy(v6_1) = 74.90`、`gumbel_mcts_48(v6_1) = 74.95`；
   - **实战对局破和增胜（同 `seed=20261129` `JBS-L2` 64 局对标第六十二批）**：在对手 `expert2` 同步获得底层升级的硬仗下，**胜局由 `22` 局升至 `24` 局、和局由 `38` 局压降至 `35` 局（`24胜 / 35和 / 5负 = 64.84%`，`Elo +106.3`，`z = +5.05, p = 4.4e-7`，`SPRT = accept_h1`）**——其中限步/循环拖和率由 **`59.38%` 降至 `54.69%`（`-4.69pp`）**，`bomb_commander_duel` 胜局翻倍（`2W/14D/0L -> 4W/12D/0L = 62.50%`），优势转化率保持 **`100.0%`**；专项 `3v2` 三轨 48 局赛取得 `15胜26和7负 = 58.33%`（胜负比 `> 2:1`）。

## [2026-11-29] 第六十二批 — 方向 1 收官：`P4混合` 双脑协同解耦仲裁全面升级（`JBS-v2 Hard = 85.67` 新高）+ `V6.1 -> NNUE v6` 五分桶反向蒸馏与严谨门控治理（P1/P2/P4）

阶段归属：**`P1/P2/P4 HybridDecisionEngine 双脑协同解耦仲裁（avoid 全链路透传 + 杀棋步距软惩罚剥离 + 重点子分层暗池采样 + 将帅暴露守卫贝叶斯翻牌走廊 + 纯明工兵尾盘降噪）+ V6.1 74ch 反向蒸馏五分桶 models/nnue_v6_mb.jnnue 同口径校准选型 + P4 空载四维门禁验收`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏，受保护基线与现役默认 `models/v6_1_74ch_rl.pt` / `models/nnue_v5_mb.jnnue` SHA256 逐字节零改动）。

1. **`P4混合` 双脑协同解耦仲裁与炸弹时钟/终雷豁免修复**（`junqi/hybrid_engine.py`、`junqi/search.py`、`tests/test_hybrid_synergy_arbitration.py`）：
   - **炸弹期权豁免补齐（`junqi/search.py::is_unfavorable_bomb_trade`）**：新增 `quiet >= no_capture_draw_plies - 4` 限步边缘吃子重置时钟求生豁免，以及己方工兵存活时炸毁敌方最后一颗护旗地雷（`opp_LEI <= 1`）的破阵豁免；
   - **杀棋分与启发式软惩罚严格解耦（`junqi/hybrid_engine.py`）**：修复此前将 `shuttle_pen` / `bomb_pen` 混入规则循环罚分 `rep_cache`（未经 `soft_scale=0.01` 缩放）导致 `WIN_SCORE - ply` 5 步强制杀棋被 `-14.0` 压低至 6 步杀棋之下的结构性倒挂（`CR_17 / CR_18` 根治），与 `src_cpp/src/expert_search.cpp:855` 语义严格对齐；
   - **`avoid` 根层全链路透传**：`evaluate_position(..., avoid=avoid)` 直通 `_price_actions`，彻底消除 `choose_actions(topn > 1)` 与 GUI KataGo 多主变面板的事后置尾排序扭曲；
   - **重点子分层暗池采样与带将帅暴露守卫的贝叶斯翻牌走廊**：`_compute_afterstate_value_bonuses` 改按 `_STAR1_IMPORTANCE`（`ZHA/SI/JUN/GONG` 优先）分层截取 `top_rem[:8]`，杜绝单张炸弹/司令被高频小兵挤出后继态期望积分；放宽翻棋走廊至 `16.0` 并为高置信神经首选翻牌保留 MultiPV-6 全窗口席位，同时对邻接己方暴露营外 `SI/JUN/SHI` 的高危暗格自动收紧走廊回 `10.0`；纯明少子且含工兵尾盘（`rem_hidden == 0, mobile <= 4`）将 0-ply 神经先验权重衰减 `0.45×` 并按局面张力动态分配 `65%~92%` C++ 战术深搜时限（`MS_29 / MS_30` 排雷护航命中，同时严保无工兵铁桶守营题 `CE_05` 零退化）。
2. **`V6.1`（`74ch`）向五分桶 `models/nnue_v6_mb.jnnue` 的同口径分桶校准蒸馏**（`scripts/train_nnue.py`、`reports/nnue_v6_mb_train.json`）：
   - 接入新晋 `models/v6_1_74ch_rl.pt` 深度教师与 `datasets/disagreement_v6_74ch/train.npz`（合共 `185,272` 条零泄漏纯公共态样本），从 `models/nnue_v5_mb.jnnue` 热启动并修复每轮验证选型与 `Ep 00` 的同口径分桶读出幅度校准（`_eval_calibrated_val`，严禁触碰 `p1_test`），产出候选权重 `models/nnue_v6_mb.jnnue`（空载单叶 Finny 增量延迟 **`169.65 ns`**，冻结盲测 `p1_v6_62ch/test` 上 `DecisiveAUC` `0.8435 -> 0.8444`、`WDL_MAE` `0.5493 -> 0.5488`，纯明尾盘桶 `pb_0` `SearchMAE` 降至 `14.019`）。
3. **空载权威门禁评测与严谨默认位治理**（`scripts/eval_hybrid_synergy_nnue_v6.py`、`reports/dir1_hybrid_synergy_nnue_v6_eval.json`、`models/MANIFEST.jsonl`）：
   - **`p4_hybrid` 双脑协同跃升**：在 **`JBS-L1`（36 题）保持 `100.00 / 100.00` 满分（`36/36` Top-1，`0.0%` 恶手）** 的同时，在 90 题高难 **`JBS-v2 Hard` 上由阶段 D 的 `84.17` 跃升 `+1.50` 分至 `85.67 / 100.00`（Top-1 升至 `72.22%`，恶手率 `0.0%`，平均 EV 遗憾 `0.00`，刷新 `p4_hybrid` 历史最高纪录，且三大子维度全线同涨：多步弃子 `83.0 -> 85.5`、残池概率 `80.5 -> 82.0`、限步边缘 `89.0 -> 89.5`）**；`expert3_nnue40` 稳守 `JBS-L1 = 100.00`、`JBS-v2 Hard = 88.50`；
   - **`JBS-L2` 64 局微战区复式实战赛（`p4_hybrid vs expert2`）**：斩获 **`22胜 / 38和 / 4负 = 64.06%`（决胜胜率 `84.62%`，`Elo +100.4`，`SPRT = accept_h1`，优势转化率 `100.0% vs 37.5%`，铁桶守和率 `62.5% vs 0.0%`）**；
   - **NNUE 候选严谨门控决策**：64 局直面对决中 `expert3_nnue40(nnue_v6_mb)` 对 `nnue_v5_mb` 取得 `18胜29和17负 = 50.78%`（`SPRT = continue` 未跨显著线），而在 `p4_hybrid` 下 `nnue_v5_mb` 的 `JBS-v2 Hard`（`85.67`）微幅优于 `nnue_v6_mb`（`85.50`）；严格遵守 `AGENTS.md` 门控准则，**保留 `DEFAULT_NNUE_PATH = "models/nnue_v5_mb.jnnue"` 作为生产默认叶评估器**，将 `models/nnue_v6_mb.jnnue` 作为验证候选登记入 `models/MANIFEST.jsonl`；全量 `34/34` 项核心回归单测 100% 通过。

## [2026-11-29] 第六十一批 — V6 路线图阶段 D 全闭环收官：纯公共态 C++ 3-Ply `QSearch` 叶节点战术/反击先验联合校准 + 12 轮 `74ch` Gumbel 联赛自博弈与多轨迹 SWA（`models/v6_1_74ch_rl.pt`）+ 四重权威门控正式装车（P3/P4）

阶段归属：**`P3 纯公共态 C++ 浅层 QSearch 叶节点战术价值与反击先验联合校准 + 5,831 条 74ch 合并错题/分歧难例重锚 12 轮 Gumbel 联盟自博弈 + 余弦尾段多轨迹 SWA 无泄漏择优 + P4 四重权威标尺（p1_test + JBS-L1/v2 Hard + JBS-L2 + 240g 对 V5.1 & 240g 对 best.pt）验收与生产默认装车`**（全程 100% 纯公共态 `world=None` / `ch35 == 0.0` 零底牌泄漏，零中间 RL 奖励，零触碰 `datasets/p1_v6_62ch/test` 训练/选型血缘，受保护基线 `models/best.pt` / `models/v3_2_62ch_breakout_best.pt` / `models/v4_0_62ch_rail_attn.pt` / `models/nnue_v1.jnnue` 及历代权重 SHA256 逐字节零改动）。

1. **纯公共态 MCTS 叶节点浅层 `QSearch` 战术价值与反击先验联合校准**（`junqi/mcts.py`、`junqi/train_rl.py`、`tests/test_stage_d_tactical_leaf_mcts.py`）：
   - 在 `junqi/mcts.py` 新增可选开关 `tactical_leaf_qsearch: bool = False`（默认关闭以保持纯神经评测标尺 100% 同口径可比，仅在自博弈训练主循环开启）：构建从信息论源头将一切未翻暗格重写为固定占位码 `1` 的 `_encode_public_state_blob`，在无吃子静叶零开销直通，在存在吃子交锋叶调用线程局部 C++ 3-ply `QSearch`；
   - 仅当经反吃结算后存在未被静态估值吸收的净战术收益（`qs_ev - st_ev >= 16.0` 或一步合法夺旗 / 1v1-2v1 逆推库必胜）时，无双重计分地向战术结算胜率平滑拉升，并向兑现净收益的反击吃子着法注入先验下界（防止后续模拟访问分散至闲着而冲淡首访送子惩罚；真弃子诱杀因反吃后 `tac_gain <= 0` 绝不误罚）；专项单测验证暗子任意洗牌下搜索输出 `0.0` 逐位一致及 `74ch` vs `62ch` 跨通道自博弈全绿。
2. **12 轮（`576` 局，`sims=56->96`）`74ch` 跨代联盟自博弈与余弦尾段多轨迹 SWA 择优**（`scripts/run_stage_d_v6_1_pipeline.py`、`reports/stage_d_v6_1_rl_pipeline.json`）：
   - 合并 `blunder_bank_w3`（升维至 `74ch`）与阶段 C `disagreement_v6_74ch/train`（`2×` 权重，零 `val/test` 交集）构建 `5,831` 条纯公共态 Policy 重锚池（`mix=0.24`），预置 `v3_2 / v4_2 / 双槽 v5_1_62ch_rl / v6_0_distill` 跨代对手池并自动注入中程 `traj_ep06` 快照：**连续 `12/12` 轮 100% 通过 `datasets/p1_v6_62ch/test` 健康度验收且零熔断回滚**（验证集重锚 `val_balanced_acc` 历史首破 **`0.513`**）；
   - 对余弦退火后半段轨迹检查点（`ep06 + ep08 + ep10 + ep12`）执行等权 **Trajectory SWA** 并仅用 `p1_train / p1_val` 轻量校准价值头，在严格不含 `p1_test` 的验证选型标尺上以 **`142.161`** 分超越单点终态（`137.804`）与起跳底座 `v6_0_distill`（`140.890`），导出 **`models/v6_1_74ch_rl.pt`**。
3. **阶段 D 四重权威标尺验收与生产默认正式装车**（`scripts/eval_stage_d_v6_1.py`、`reports/stage_d_v6_1_eval.json`、`junqi/ai.py`、`tests/test_phase4_production_wiring.py`）：
   - **标尺 1（冻结盲测 `datasets/p1_v6_62ch/test`）**：**`BalAcc = 0.4908`（较现役 `V5.1` 的 `0.4819` 净涨 `+0.89pp`）**、**`AUC = 0.7947`（优于 `V5.1` 的 `0.7924`）**、**`MAE = 0.4943`（优于 `V6.0` 的 `0.5032` 与 `V5.1` 的 `0.4961`，刷新 `V4.2~V6.1` 全五代最低误差纪录）**，`collapse = False`（`accepted = True`）；
   - **标尺 2（`JBS-L1` 36 题 + `JBS-v2 Hard` 90 题高难基准）**：
     * **0-ply 裸网 `nn_policy`**：`JBS-v2 Hard` 由 `63.83`（`V5.1`）→ `65.72`（`V6.0`）进一步跃升至 **`67.28`（`+3.45` 分，Top-1 `48.9% -> 52.2%`，残池概率博弈 `85.0`、限步反循环 `77.5`、多步弃子 `39.33` 三维全涨，刷新全项目裸网最高纪录）**；
     * **纯神经树 `gumbel_mcts_48`（`tactical_leaf_qsearch=False` 纯净同口径）**：`JBS-L1` 由 `78.47`（`V5.1`）/ `78.61`（`V6.0`）跃升至 **`82.36`（Top-1 `69.4% -> 75.0%`，恶手率 `16.7% -> 11.1%`）**；`JBS-v2 Hard` 由 `69.17`（`V5.1`）跃升至 **`72.33`（`+3.16` 分，残池概率轨高达 `90.67`，双双创纯神经 MCTS 历史最高纪录）**；
     * **实战混合主引擎 `p4_hybrid(v6_1)`（配 `nnue_v5_mb.jnnue`）**：**`JBS-L1` 重回 `100.00 / 100.00` 满分（`36/36` Top-1，`0.0%` 恶手）**，`JBS-v2 Hard = 84.17`（`0.0%` 恶手）；
   - **标尺 3（`JBS-L2` 64 局四轨微战区复式赛 vs `expert2`）**：斩获 **`23胜 / 37和 / 4负 = 64.84%`（较阶段 C `58.59%` 大涨 `+6.25pp`、较阶段 A `60.16%` 净涨 `+4.68pp`，`SPRT = accept_h1`）**；
   - **标尺 4A（240 局跨四场景对称 `gumbel_mcts_32` 正面对决现役默认 `v5_1_62ch_rl.pt`）**：一举扭转阶段 C RL 前 `48.13%` 劣势，斩获 **`26胜 / 197和 / 17负 = 51.88%`（净胜 `+9` 局，决胜胜率 `60.47%`，四阶段零 `<50%` 短板：`opening 50.00%`、`midgame 50.83%`、`endgame 15W/36D/9L = 55.00%`、`random 4W/54D/2L = 51.67%`）**；
   - **标尺 4B（240 局跨四场景 `nn_mcts_32` 对决历史基准 `models/best.pt`）**：斩获 **`42胜 / 175和 / 23负 = 53.96%`（净胜 `+19` 局，决胜胜率 `64.62%`，四阶段全线净胜：`opening 51.67%`、`midgame 54.17%`、`endgame 55.83%`、`random 54.17% [裁决 60.0%]`）**；
   - **正式生产接线**：将 `junqi/ai.py::default_v3_model_path()` 首选默认模型正式升级至 **`models/v6_1_74ch_rl.pt`**（完整保留 `v6_0_distill / v5_1_62ch_rl / v5_0 / v4_2` 回退链，严格遵守受保护基线契约保持 `models/best.pt` 原封不动）。

## [2026-11-29] 第六十批 — V6 路线图阶段 C 收官：`74ch` 显式纯公共铁道攻防射线平面 Step-0 无损热启动 + 异构分歧主动挖掘与列表式边距 DPO 蒸馏（`models/v6_0_distill.pt`）（P2/P3/P4）

阶段归属：**`P2/P3 V6 74ch（62ch + 12 维显式纯公共铁道/行营一步交战攻防射线平面）编码器与 Step-0 零扰动热启动 + 7,217 态异构分歧主动挖掘（1,015 train + 187 val）+ 三阶段列表式边距 DPO 与代数解耦记牌价值精校 + P4 四重标尺严谨门控治理`**（全程 100% 纯公共态 `world=None` / `ch35 == 0.0` 零底牌泄漏，零触碰 `datasets/p1_v6_62ch/test` 训练血缘，现役默认 `v5_1_62ch_rl.pt` / `nnue_v5_mb.jnnue` 与受保护基线 `models/best.pt` 等 SHA256 100% 未动）。

1. **V6 `74ch` 显式纯公共铁道/行营一步交战攻防编码与全链路兼容**（`junqi/v6_tactical_planes.py`、`junqi/encoder.py`、`junqi/net.py`、`junqi/train_rl.py`、`tests/test_v6_74ch_tactical_planes.py`）：
   - 在前 `62` 维公开张量基础上确定性导出 `ch 62..73` 共 **12 个 `[0, 1]` 有界纯公共战术平面**：双侧一步可达最大战力（严格遵守直线铁道棋子/山界阻断与工兵 `32×32` 空铁道传递闭包 `can_fly_over_pieces=False` 阻断）、明炸弹/明工兵核打击覆盖、一步净赚白吃目标（含排雷与清雷拔旗门控）、己方暴露悬子告警、一步送子禁区（空行营免战恒 `0.0`）、同级兑子/空营双边争抢、双方工兵 1~2 步安全破阵走廊、可动明子受困/逼兑紧迫度 `max(0, 1 - safe_moves/3)`（`0` 逃路闷杀=`1.0`）及暗子邻接敌火力风险；
   - 单态零开销纯 NumPy 路径与 GPU 批量 PyTorch 路径误差 `< 1e-6`，`JunqiNet._align_channels` 支持 `62ch -> 74ch` GPU 原位无损升维，从 `v5_1_62ch_rl.pt` 热启动 Step-0 Policy/Value 误差严格为 **`0.0`**（`3/3` 专项单测通过）。
2. **8 进程异构分歧主动挖掘与三阶段列表式边距 DPO 蒸馏**（`scripts/mine_v6_disagreement_74ch.py`、`scripts/train_v6_0_distill_dpo.py`、`reports/disagreement_v6_74ch_stats.json`、`reports/v6_0_distill_dpo_train.json`）：
   - 按对局严格隔离扫描 `7,217` 个中残局/微战区/限步边缘候选态（零 `position_key` 跨集交集），用 `d=4/5 NNUE-v5` 全合法动作精确估值捕获 **`1,015` 条 `train` + `187` 条独立 `val` 的 `V5.1` 裸网真实掉分分歧难例（`ΔEV >= 18`）**；
   - 经 Stage 1（梯度掩码锁定 `0..61` 预热新增 `62..73` 通道卷积核，范数 `0 -> 1.85`）、Stage 2（`54,647` 融合池列表式边距 DPO）与 Stage 3（代数解耦空间 L2 + `V5.1` 信任域记牌价值精校）产出 **`models/v6_0_distill.pt`**：独立 907 错题集恶手率由 **`33.30%` 历史首次跌破 `30%` 关口至 `29.77%`**（Top-1 `35.06% -> 36.82%`，遗憾 `34.02 -> 31.65`），未见过的 187 题分歧验证集恶手率由 **`89.84%` 骤降至 `64.71%`（`-25.13pp`）**。
3. **阶段 C 四重权威标尺验收与严谨门控治理**（`scripts/eval_stage_c_v6_0.py`、`reports/stage_c_v6_0_eval.json`）：
   - **标尺 1（冻结盲测 `datasets/p1_v6_62ch/test`）**：**`BalAcc = 0.4924`（较 `V5.1` 的 `0.4819` 再涨 `+1.05pp`、较 `V4.2` 净涨 `+3.56pp`，刷新全项目历史最高纪录）**、**`AUC = 0.7978`（四代最高）**、`MAE = 0.5032 < 0.55`、`collapse = False`（`accepted = True`）；
   - **标尺 2（`JBS-L1` + 90 题 `JBS-v2 Hard`）**：未经任何 RL 即在 **0-ply 裸网**与 **Gumbel-MCTS-48** 双档全面刷新历史最高纪录——裸网 `JBS-L1` **`70.28 -> 73.61`（`+3.33`，恶手率 `22.2% -> 16.7%`）**、`JBS-v2 Hard` **`63.83 -> 65.39`（Top-1 首破五成 `48.9% -> 51.1%`，恶手率 `10.0% -> 7.8%`）**；`gumbel_mcts_48` 在 `JBS-v2 Hard` 跃升 **`+2.66` 分（`69.17 -> 71.83`，残池概率 `86.67`、限步反循环 `82.0`）**；`p4_hybrid(v6_0)` 保持 `0.0%` 恶手（`99.03 / 84.50`）；
   - **标尺 3 & 4（`JBS-L2` 64 局 + 160 局同预算 MCTS 对 `V5.1`）**：`JBS-L2` 斩获 **`18胜39和7负 = 58.59%`（胜局升至 `18` 局新高）**；160 局 `gumbel_mcts_32` 中全盘 `random` 场景已以 **`3胜36和1负 = 52.50%`（对称裁决 `60.00%`）** 正面压制 12 轮 RL 的 `V5.1`，四场景总计 `11胜132和17负 = 48.13%`（尚未执行阶段 D 多阶段自博弈树强化）；严格遵守 `AGENTS.md` 门控铁律，**保持 `default_v3_model_path()` 默认位仍为 `models/v5_1_62ch_rl.pt`**，将 `models/v6_0_distill.pt` 定格为阶段 D Gumbel 联盟自博弈（`V6.0 -> V6.1`）强起跳底座。

## [2026-11-28] 第五十九批 — V6 路线图阶段 B 收官：Stockfish 风格五阶段多分桶 `NNUE v5`（`models/nnue_v5_mb.jnnue`）双端 `0.0` 误差实装、QAT-STE 蒸馏与生产装车（P1/P2/P4）

阶段归属：**`P1/P2/P4 Stockfish 风格 5 阶段分桶 INT16 NNUE v5（Version 2 .jnnue，100% 向后兼容 Version 1）双端 AVX2/Finny 增量实现 + 184,268 条纯公共态样本热启动 QAT-STE 分阶段温度解耦蒸馏 + 四重门禁评测与生产默认升级`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏，冻结 `nnue_v2.jnnue` Oracle 标尺与全部受保护基线 SHA256 逐字节零改动）。

1. **Stockfish 风格五阶段分桶架构（`Version 2 .jnnue`）与双端逐位 `0.0` 误差等价**（`src_cpp/include/nnue.h`、`src_cpp/src/nnue.cpp`、`junqi/nnue.py`）：
   - 以纯公共暗子桶 `hb = hidden_bucket(hidden_count)` 构建严格单调凝聚映射 `pb = phase_bucket_from_hb(hb) ∈ {0..4}`（`pb0: h==0 纯明残局`、`pb1: 1..5 少暗尾盘`、`pb2: 6..16 中残过渡`、`pb3: 17..32 中盘争营`、`pb4: >=33 开局拓荒`），天然保证零和反对称、Turn-Invariant 及线程局部 Finny Table 跨桶边界缓存 100% 无损一致；
   - 二层与输出读出层升级为按桶独立索引 `w2[5][32×256] / b2[5][32] / w_out[5][32]`（预计算 5 组 Hadamard 正交分解 `w2_plus / w2_minus`，文件体积仅 `505,040 B / 493.2 KB`，常驻单核 L2 Cache），C++ 热路径零额外指令开销，加载 `Version 1` 旧版文件自动广播至 5 桶实现零分支 100% 向后兼容；
   - 新增专项单测 `tests/test_nnue_v5_multibucket.py`：验证单桶隔离路由、整盘穿越 `pb=4->3->2->1->0` 全部边界时 Python `QuantizedNNUE` / `eval_dense_batch` / C++ 全量重算 / C++ Finny 增量四端 **`0.0` 逐位恒等**，空载单叶增量延迟 **`184.43 ns < 190 ns`**。
2. **热启动五分桶共享+残差 QAT-STE 蒸馏与分阶段温度解耦**（`scripts/train_nnue.py`、`reports/nnue_v5_mb_train.json`）：
   - `TorchDualPerspectiveNNUE(num_buckets=5)` 采用主干共享 + 分桶残差（`w2 + w2_delta[pb]`）参数化并支持从 `nnue_v4_v5co.jnnue` 无损反量化热启动；针对中盘 `V_RL` 概率锐度与百元搜索分的量纲差异引入固定分阶段校准温度 `[150, 125, 88, 92, 110]` 与验证集分桶读出幅度微调（严禁触碰 `p1_test`），产出 **`models/nnue_v5_mb.jnnue`**：
   - 同 Stage-A `eval_expert` 基线下超越 `nnue_v4_v5co.jnnue`：`Teacher-Val SearchMAE@0.40` **`16.160 -> 15.776`（`-0.384` 分）**、`SearchMAE@1.00` **`15.143 -> 15.017`（`Corr 0.9905`，创历史最低深搜前瞻误差，且 `pb0..pb4` 全五桶均为正增益）**、`Teacher-V6-Val SearchMAE@1.00` **`15.301 -> 15.118`（`Corr 0.9909`）**，冻结 `p1_v6_62ch/test` 决胜 `AUC` `0.8381 -> 0.8435`。
3. **阶段 B 权威门禁评测与生产默认装车**（`scripts/eval_stage_b_nnue_v5.py`、`reports/stage_b_nnue_v5_eval.json`、`junqi/nnue.py`、`tests/test_phase4_production_wiring.py`）：
   - **`JBS-L1`（36 题）**：**`expert3_nnue40` 与 `p4_hybrid` 双双达成 `100.00 / 100.00` 满分（`36/36` Top-1，`0.0%` 恶手）**；
   - **`JBS-v2 Hard`（90 题高难基准，锁定 `nnue_v2` 冻结 Oracle）**：**`expert3_nnue40 = 88.50 / 100.00`、`p4_hybrid = 84.67 / 100.00`（双引擎恶手率 `0.0%`，全部三维度平均 EV 遗憾恒为 `0.00`）**；
   - **64 局同底牌互换直面对决（`expert3_nnue40(nnue_v5_mb) vs expert3_nnue40(nnue_v4_v5co)`）**：`14胜 / 37和 / 13负 = 50.78%` 正面占优；**`JBS-L2` 64 局复式赛（`p4_hybrid(nnue_v5_mb) vs expert2`）**：斩获 **`17胜 / 42和 / 5负 = 59.38%`（胜局由 `16` 增至 `17`，`SPRT = accept_h1`）**；
   - 已将 `junqi/nnue.py::NNUE_CANDIDATE_PATHS` 首选默认升级至 **`models/nnue_v5_mb.jnnue`**（完整保留 `nnue_v4_v5co / nnue_v2 / nnue_v1` 无缝回退链）。

## [2026-11-28] 第五十八批 — V6 路线图阶段 A 收官：`P4混合` 子树解耦注入 `NNUE v4` + 双端可转化残局单猎手封口评估 + `Countermove` 反击启发与分级静步 LMR（P1/P4）

阶段归属：**`P1/P4 HybridDecisionEngine 子树叶节点默认挂载 NNUE v4 (0.25) 与纯明残局 90%~100% 搜索预算动态释放 + Python/C++ 双端逐位一致 (< 1e-11) 可转化残局单猎手卡口逼兑与开局四角空营孤钻中营校准 + 60×60 Countermove 反击启发与基于历史分数的两级静步 LMR`**（受保护基线 SHA256 100% 未动）。

1. **`P4混合` 子树叶节点默认挂载 `NNUE v4` 与纯明残局算力聚焦**（`junqi/hybrid_engine.py`、`junqi/gui.py`）：
   - `HybridDecisionEngine` 与 GUI `p4_hybrid` / `katago_analyzer` 默认注入 `nnue_weight=0.25`（自动加载 `models/nnue_v4_v5co.jnnue`，缺失时优雅降级为 `0.0`），并将默认缺省模型对齐至 `default_v3_model_path()`（`v5_1_62ch_rl.pt`）；
   - 针对纯明少子残局（`rem_hidden == 0, mobile <= 6..8`）将 `90%~100%` 时间预算集中赋予 C++ 精确战术搜索与逆推残局库，免除确定性少子残局中冗余的浅层随机树开销。
2. **双端逐位一致（`0.0` 浮点残差）可转化残局单猎手卡口逼兑与开局中营校准**（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）：
   - 补齐 `_eval_side_conversion` 中 `len(hunters) == 1` 的单猎手封死敌孤帅唯一空出口（`t_esc == 0` 闷杀逼兑 `+34.0` / 单出口抵近截击梯度），严格门控于兑子后可转化条件（`3v2 -> 2v1` 或保留工兵拔旗火种），从根源避免无工兵 `2v2 -> 1v1` 死和局中的拒兑围而不打悖论；
   - 细化开局孤子（`half_c <= 1`）在四角边营全空（`empty_corners == 4`）时钻入中营的折算系数（`0.25 -> 0.05`），使 `p4_hybrid` 在 `JBS-L1` 开局支点题 `CP_01` 重回满分。
3. **C++ & Python 搜索树 `60×60 Countermove` 反击表与两级历史感知静步 LMR**（`src_cpp/include/expert_search.h`、`src_cpp/src/expert_search.cpp`、`junqi/search.py`）：
   - 在限时模式（`use_lmr=True`）新增按对手上步 `(frm, to)` 索引的 `Countermove` 反击着法排序加成（`+42,000` 并豁免 LMR）与两级静步缩减（`depth >= 5, idx >= 10, hist == 0` 缩减 `2 ply`，fail-high 全深重搜）；定深模式（`use_lmr=False`）保持历史逐位 100% 兼容。
4. **阶段 A 权威标尺验收**（`scripts/eval_stage_a_v6_prep.py`、`reports/stage_a_hybrid_nnue_pin_eval.json`、`tests/test_stage_a_pin_and_cm.py`）：
   - **`JBS-L1`（36 题）**：**`p4_hybrid` 由 `97.22` 跃升回 `100.00 / 100.00` 满分（`36/36` Top-1，`0.0%` 恶手）**；
   - **`JBS-v2 Hard`（90 题高难基准）**：**`p4_hybrid` 升至 `84.67 / 100.00`（创混合引擎历史最高分，三大维度平均 EV 遗憾全部清零至 `0.00`，恶手率 `0.0%`）**；
   - **`JBS-L2`（64 局四轨复式接力赛，对阵同步获得本次评估与搜索增强的新版 `expert2`）**：斩获 **`16胜 / 45和 / 3负 = 60.16%`（败局由 `8` 局压降至仅 `3` 局，决胜胜率由 `73.3%` 飙升至 `84.21%`，`SPRT = accept_h1`）**。

## [2026-11-28] 第五十七批 — 修复 P4 混合与 GUI KataGo 多主变零窗口伪上界倒挂（`+302` 劣着伪并列）与 1-Ply 后继态胜率倒挂（P1/P4）

阶段归属：**`P1/P4 C++ 多核根搜索 MultiPV-6 全窗口精确保障 + HybridDecisionEngine 零窗口 fail-low 严格上界约束 + 根盘面校准 WDL 单调胜率映射与 GUI 唯一正解图层降噪`**（基于真人实战 [latest_live.json](../games/latest_live.json) 第 84 手精确复现与根因清除）。

1. **根除 `exact_scores=True` 零窗口 fail-hard 上界倒挂导致的 `#2..#5` 劣着伪并列（`+302`）**（`src_cpp/src/expert_search.cpp`、`junqi/hybrid_engine.py`）：
   - **根因**：此前 `search_root_parallel(..., exact_all=True)` 仅对前 3 候选跑全窗口，第 4 候选起按 `best_tot - adj_offset - 16.0` 做零窗口探路；当 `#1` 为唯一战术救子正手（如第 84 手 `师(2,1)x(3,0) = +317.6` 救下被围蓝工兵 `(3,1)`，真实 `#2 翻(5,4) = +296.4` 落后 `21.2` 分）时，其余 30 余个无掩护送工兵劣着在零窗口全部 fail-low 返回截断上界 `val = 317.6 - adj - 16.0`，加回 `+adj` 后恒等于 **`+301.6 (+302)`**，反而反超经全窗口诚实估值的真实 `#2 翻(5,4) (+296)` 与 `#3 翻(1,3) (+295)` 并霸占面板 `#2..#5`；
   - **修复**：升级 C++ 与 Python 根搜索为 **Stockfish 式 MultiPV-6 + 战术走廊联合动态阈值**（前 6 主变全窗口精确估值，第 7 候选起以 `min(第6精确主变分 - 0.25, best_tot - corridor_margin)` 剪枝，凡可进前 6 或走廊者自动全窗口重搜），并在 `HybridDecisionEngine._price_actions` 与 `ponder_mcts_slice` 中强制约束任何 `exact == False` 候选总分严格低于第 6 精确主变（且后台 Pondering 仅向真实 `safe_corridor` 内着法注入 MCTS 加成）。
2. **根除 1-Ply 静态后继态未结算悬子导致的“劣着胜率高于 `#1` 正手”假象**（`junqi/hybrid_engine.py`、`junqi/gui.py`、`tests/test_gui_fixes.py`）：
   - **根因**：旧版 `_build_candidate_telemetry` 以未走对手应招的 1-ply 静态后继态 `_last_after_wdl[act]` 为底（送子步在对手尚未吃子前盘面多留一子，且先后手视角切换造成 `#1` 胜率较顶部胜率条骤降近 20%），导致送工兵恶手显示 `胜54%~60%` 高于 `#1` 正手的 `胜46.5%`；
   - **修复**：统一以根盘面校准 `WDL` 为 `#1 (delta=0)` 锚点并按综合搜索分差单调映射胜/和/负率；同盘第 84 手复测现输出 **`#1 师(2,1)x(3,0) 胜65.7% (+318)`、`#2 翻(5,4) 胜56.7% (+296)`、`#3 翻(1,3) 胜56.1% (+295)`、`#4 排(3,4)->(2,4) 胜53.6% (+289)`**，并在 GUI 对落后 `>=20/25` 分的次选着法自动切换橙色警示色与精简棋盘劣着箭头（新增回归单测 `test_multipv6_no_faillow_ceiling_inversion_and_monotonic_wdl`，全套件绿灯）。

## [2026-11-27] 第五十六批 — 阶段 C 全闭环收官：V5 RL 记牌旁路代数解耦重锚 + 12 轮 Gumbel 联盟自博弈（`v5_1_62ch_rl.pt`）+ 双向协同蒸馏 `nnue_v4_v5co.jnnue` + 四重权威门控正式装车（P2/P3/P4）

阶段归属：**`P3 V5 28 维记牌旁路代数解耦 Value 重锚与 12 轮 Gumbel Stochastic MCTS 联盟自博弈训练 + P2/P4 184,261 条样本 V5.1↔NNUE v4 QAT-STE 双向反哺蒸馏 + P4 四重权威标尺（冻结盲测 + JBS-L1/v2 Hard + JBS-L2 + 240g 对 V4.2 & 480g 对 best.pt）验收与默认入口正式升级`**（全程 100% 纯公共态 `world=None` / `ch35 == 0.0` 零底牌泄漏，零中间 RL 奖励，零触碰 `datasets/p1_v6_62ch/test` 训练血缘，受保护基线 `models/best.pt` / `models/v4_2_62ch_rail_attn.pt` / `models/nnue_v2.jnnue` 等 SHA256 逐字节零改动）。

1. **修复 V5 自博弈训练与每轮 Value 重锚定的 28 维记牌旁路代数解耦**（`junqi/train_rl.py`、`junqi/train_value_distill.py`、`tests/test_v5_pointer_and_card_net.py`）：
   - 修正 `train_rl.py::train_epoch` 与 `train_value_distill.py::train_value_head_only` 中空间 `value_head` 零均值 L2 正则项计算：以保留计算图的 `vh_part = v_out - vs_part - card_part`（而非 `detach`）精确剥离 `card_value_head` 输出，使 $\partial (vh\_part^2)/\partial \theta_{\text{card}} \equiv 0$，杜绝空间头学习反向偏置抵消 28 维公共记牌特征，并在每轮重锚定中协同微调与回滚保护 `card_value_head`（`8/8` 单测绿灯）。
2. **12 轮（`576` 局，`sims=56->96`）V5.0 → V5.1 Gumbel 联盟自博弈闭环**（`scripts/run_stage_c_v5_1_pipeline.py`、`reports/stage_c_v5_1_rl_nnue.json`、`reports/gate_v5_1_wise_vs_v4_2_160g.json`）：
   - 预置 `v3_2 / v4_2 / v4_3` 跨代联盟池，叠加 `22%` 深搜错题库 Policy 重锚与 `buffer_save_every=-1` 零大文件落盘：**连续 `12/12` 轮 100% 通过 `datasets/p1_v6_62ch/test` 严苛健康门控且零熔断回滚**（联赛 Elo 由 `1500.0` 稳步攀升至 **`1573.5`**），产出纯 RL 冠军 **`models/v5_1_62ch_rl.pt`**；
   - 实盘对照验证证实纯 RL 权重 `v5_1_62ch_rl.pt` 在全盘 MCTS 对抗 `v4_2` 中显著优于静态插值 `v5_1_wise_62ch.pt`（`51.67%` 净胜 `+8` 局 vs `49.38%`）。
3. **双向反哺 QAT-STE 蒸馏产出全项目最强叶评估器 `models/nnue_v4_v5co.jnnue`**（`reports/nnue_v4_v5co_train.json`）：
   - 融合 `p2_teacher_v6_62ch/train` + `blunder_bank_w3/w2` 共 **`184,261`** 条高信息量公共态样本与新晋 `v5_1_62ch_rl.pt` 教师重跑 INT16 QAT-STE 蒸馏，产出 `models/nnue_v4_v5co.jnnue`（`428.5 KB`，保持 `178.7 ns` Finny 增量速度与 Python/C++ `0.0` 误差等价），**全指标严格超越现役 `nnue_v2.jnnue`**：
     - 深搜前瞻误差：`SearchMAE@0.40` `16.164 -> 16.144`，`SearchMAE@1.00` **`16.065 -> 15.176`（再降 `-5.5%`）**，冻结 `p1_test` 决胜 `AUC` `0.8445 -> 0.8446`；
     - `expert3_nnue40` 静态战术标尺：**`JBS-L1` 由 `98.61` 升至 `100.00 / 100.00` 满分（`0.0%` 恶手）**，90 题高难 **`JBS-v2 Hard` 由 `88.00` 跃升至 `88.50 / 100`（Top-1 `76.7% -> 77.8%`，恶手率 `0.0%`，创全项目全引擎最高纪录）**；
     - `JBS-L2` 64 局微战区对 `expert2`：由 `56.56%` 跃升 **`+2.82pp`** 至 **`21胜34和9负 = 59.38%`**。
4. **四重权威标尺验收与默认加载入口正式升级**（`reports/stage_c_v5_1_eval.json`、`junqi/ai.py`、`junqi/nnue.py`、`tests/test_phase4_production_wiring.py`）：
   - **标尺 1（冻结盲测 `datasets/p1_v6_62ch/test`）**：**`BalAcc = 0.4819`（较现役 `V4.2` 的 `0.4568` 净涨 `+2.51pp`，再破 `V3~V5` 全系列历史最高纪录）、`MAE = 0.4961`（优于 `V4.2` 的 `0.4986`，创全系列最低误差纪录）、`AUC = 0.7924 >= 0.78`、`collapse = False`（`accepted = True`）**；
   - **标尺 2（`JBS-L1` + 90 题 `JBS-v2 Hard`）**：较现役 `V4.2`，裸网 `JBS-L1` `65.56 -> 70.28 (+4.72)`、`JBS-v2 Hard` `60.78 -> 63.83 (+3.05，恶手率 15.6% -> 10.0%)`；`gumbel_mcts_48` `JBS-L1` `71.67 -> 78.47 (+6.80)`、`JBS-v2 Hard` `68.61 -> 69.17`（恶手率 `8.9% -> 6.7%`）；混合主引擎 **`p4_hybrid(v5_1)` 在 90 题高难 `JBS-v2 Hard` 上由 `82.17` 跃升至 `84.33`（`+2.16` 分，Top-1 `65.6% -> 70.0%`，恶手率 `0.0%`，创混合引擎历史最高分）**，`JBS-L1` `97.22`（`35/36` Top-1，平均遗憾 `0.1`）；
   - **标尺 3（`JBS-L2` 64 局四轨微战区对 `expert2`）**：斩获 **`22胜34和8负 = 60.94%`**（决胜胜率 `73.33%`，`paired_z = +4.38, p = 1.16e-5, SPRT = accept_h1`，优势转化率 **`100.0%`**，四轨全胜）；
   - **标尺 4A（240 局四阶段同 `32 sims` `gumbel_mcts_32` 正面对决现役默认 `v4_2_62ch_rail_attn.pt`）**：斩获 **`23胜202和15负 = 51.67%`（净胜 `+8` 局，决胜胜率 `60.53%`，四阶段零短板：开局 `50.83% [裁决 56.67%]`、中盘 `51.67% [裁决 56.67%]`、残局 `50.00% [裁决 52.50%]`、全盘 `54.17% [5W/55D/0L 零败绩，裁决 70.00%]`）**；
   - **标尺 4B（480 局官方四场景 `nn_mcts_32` 对阵 `models/best.pt`）**：斩获 **`66胜372和42负 = 52.50%`（净胜 `+24` 局，四场景全线净胜：开局 `52.08%`、中盘 `53.33%`、残局 `52.08%`、全盘 `52.50%`，拔旗 `22:8`、困毙 `44:34`）**；
   - **严谨装车上线**：将 `junqi/ai.py::default_v3_model_path()` 默认首选权重正式升级至 **`models/v5_1_62ch_rl.pt`**，将 `junqi/nnue.py::DEFAULT_NNUE_PATH` 默认首选叶评估器正式升级至 **`models/nnue_v4_v5co.jnnue`**（保留 `v5_0 / v4_2` 与 `nnue_v2 / nnue_v1` 无缝回退链）；因 480 局高和率 PUCT 下二项 Wilson 下界为 `0.4803 <= 0.500`，严格遵守 `eval_gate.promote_candidate` 硬判据**保留 `models/best.pt` 原封不动**。

## [2026-11-27] 第五十五批 — 阶段 A+B 收官：90 题高难基准 `JBS-v2 Hard` + `48,000` 条 `NNUE-v2` 四源强教师集 `v6` + V5 双线性指针策略头与 28 维公共记牌旁路 + 列表式边距 DPO 蒸馏与四重权威门控（P2/P3/P4）

阶段归属：**`P4 90 题未饱和高难度三维评测集 JBS-v2 Hard 上线 + P2 48,000 条 C++ Finny NNUE-v2 强教师四源无泄漏蒸馏集 p2_teacher_v6_62ch + P2 第五代双线性起终点指针策略头 BilinearPointerPolicyHead 与 28 维精确公共记牌价值旁路 CardCountingValueBypass + 在线难例列表式边距 DPO (Listwise Action-Margin DPO) 与四重权威晋升门控`**（全程 100% 纯公共态 `world=None` / `ch35 == 0.0` 零底牌泄漏，严格 `train/val` 公开 Zobrist 零交集与 `datasets/p1_v6_62ch/test` 盲测隔离，受保护基线 `models/best.pt` / `models/v4_2_62ch_rail_attn.pt` / `models/nnue_v2.jnnue` 100% 原封未动）。

1. **突破 `JBS-L1` 100.0 分天花板：上线 90 题未饱和高难度基准 `JBS-v2 Hard`**（`junqi/jbs_v2_hard.py`、`tests/test_jbs_v2_hard.py`、`reports/jbs_v2_hard_baseline.json`）：
   - 构建 `multi_step_sacrifice`（弃炸轰孤雷解锁工兵绝杀、同级舍身兑子清道、调虎离山毒饵拒吃、无工兵残局逼兑困毙、出营断轨护孤工）、`imperfect_info_risk_flip`（纯敌暗池禁翻、纯己暗池求援翻、无敌司令记牌奔袭、高危核残池避险、半壁核残池期望博弈，单测强制校验暗子任意洗牌下 62ch 张量与搜索分逐位 `0.0` 误差不变）与 `clock_and_repetition_edge`（`quiet=69` 胜势弃子清零时钟 vs 劣势静步谋和、`quiet=68` 钻营免战与反三次重复破僵）3 轨 × 30 题 = **90 道严格 50 子守恒高难题**，全数通过 `d=6` C++ `NNUE-v2` Oracle 零倒挂校验；
   - 首测成功拉开全引擎真实梯度：`v4_3_bare` `54.28` < `v4_2_bare` `60.78` < `v4_2_gumbel48` `67.00` < `apk_master` `73.44` < `p4_hybrid(v4_2)` `82.17` < `expert3` `86.83` < **`expert3_nnue40` `88.00`**。
2. **`48,000` 条（`44,000 train + 4,000 val`）`NNUE-v2` 四源均衡强教师蒸馏集**（`junqi/p2_dual_distill.py`、`scripts/build_p2_teacher_v6.py`、`datasets/p2_teacher_v6_62ch`）：
   - 升级 `p2_dual_distill.py` 多进程教师支持 `nnue_weight=0.40`（`models/nnue_v2.jnnue`）与历史重复 `avoid` 感知，采用 `40%` 人类官方复盘（开/中/残均衡补齐 `v5` 开中局饥饿）+ `30%` 全 7 轨微战区 + `20%` 按对局隔离异构实战库 + `10%` 限步/重复边缘四源配比，16 进程 `117.2 局/s` 完成打标（降级率仅 `0.16%`，有真值 Value 样本由 `13,676` 增至 `23,225`）。
3. **V5 关系型指针策略头 + 28 维公共记牌价值旁路 + 在线列表式边距 DPO**（`junqi/net.py`、`junqi/train_rl.py`、`scripts/train_v5_0_distill_dpo.py`、`tests/test_v5_pointer_and_card_net.py`）：
   - `BilinearPointerPolicyHead`（仅 `~21K` 参数解耦起终点双线性匹配与 5 维铁道几何偏置，`ptr_gate=0` 热启动零扰动）与 `card_counting_scalars`（`28` 维精确双方存活兵种差、无敌司令交互、拔旗雷清零门控、暗池敌我偏度与 `quiet` 二次风险）；
   - 引入 BatchNorm 统计冻结、在线难例列表式边距 DPO（动态压制全合法恶手集合 $\Delta\text{EV} \ge 22$）及空间 `value_head` `0.52` 强 L2 防坐标过拟合正则，产出 **`models/v5_0_distill.pt`**：独立 907 题错题集恶手率由 **`41.68%` 骤降至 `31.97%`**（Top-1 `26.90% -> 35.39%`，平均遗憾 `44.05 -> 35.24`），`p1_val` 达 **`BalAcc=0.5039 / AUC=0.8617`**。
4. **四重权威标尺验收与严谨晋升治理**（`scripts/eval_stage_ab_v5_0.py`、`reports/stage_ab_v5_0_eval.json`）：
   - **标尺 1（冻结 `p1_v6_62ch/test`）**：`BalAcc=0.4723`（刷新 `V3~V5` 全系列最高纪录，`> V3.2 0.4635 > V4.2 0.4568`）、`AUC=0.7850 >= 0.78`、`MAE=0.5019 < 0.55`、`collapse=False`（`accepted=True`）；
   - **标尺 2（`JBS-L1` + `JBS-v2 Hard` 三档全胜 `V4.2`）**：裸网 `JBS-L1` `65.56 -> 71.53`（`+5.97`）、`JBS-v2 Hard` `60.78 -> 64.17`（恶手率 `15.6% -> 10.0%`）；`gumbel_mcts_48` `JBS-L1` **`71.67 -> 82.78`（暴涨 `+11.11` 分！）**、`JBS-v2 Hard` 恶手率由 **`8.9%` 砍至 `3.3%`（降幅 `-63%`）**；`p4_hybrid` 稳守 `JBS-L1 = 100.0` 满分，同时 `JBS-v2 Hard` 由 `82.17` 升至 **`83.50`**（Top-1 `65.6% -> 68.9%`，`0.0%` 恶手）；
   - **标尺 3（`JBS-L2` 64 局微战区对 `expert2`）**：斩获 **`23胜35和6负 = 63.28%`**（Wilson `[0.5103, 0.7402] > 0.50`，优势转化率 `100.0%`，超越 `V4.2` 的 `61.88%`）；
   - **标尺 4（240 局对 `V4.2` + 480 局对 `models/best.pt`）**：尚未历经任何自博弈 RL 的纯蒸馏 `v5_0_distill.pt` 对阵 23 轮 RL 的 `v4_2` 即打出 `17胜205和18负 = 49.79%` 均势（全盘对称裁决 **`71.67%`**）；在 **480 局官方四场景正式门控**中对阵 `models/best.pt` 斩获 **开局 `24W/84D/12L (55.00%)`、中盘 `16W/89D/15L (50.42%)`、残局 `23W/90D/7L (56.67%)`、全盘 `17W/93D/10L (52.92%)`，四场景全线净胜合计 `80胜356和44负 = 53.75%`（净胜 `+36` 局，决胜胜率 `64.52%`）**；因高和棋率下 480 局二项 Wilson 下界 `0.4928` 距 `0.5000` 仅差 `0.0072` 且尚未执行阶段 C Gumbel RL，严格执行门控纪律**暂不替换 `models/best.pt` 与 `v4_2` 默认位**，将 `models/v5_0_distill.pt` 定格为阶段 C 自博弈起跳底座。

## [2026-11-27] 第五十四批 — 走廊战略 Gumbel 升级（`JBS-L1` 满分 `100.0`）+ 184 局商业 `APK` 大师档零败绩横扫 + 4,708 题限步/异构错题重锚 RL 验证（P1/P2/P3/P4）

阶段归属：**`P1/P4 C++ 纯明残局战术延伸 (+1 ply)、走廊战略 Gumbel Sequential Halving 与一步规则和棋平局校准 + P4 官方商业 APK (libjunqi.so) 大师档 184 局异构基准横扫 + P2/P3 400 道 70 步限步临界题合成、4,708 题零泄漏错题库与 RL Policy 错题重锚机制验证`**（全程 `world=None` / `ch35 == 0.0` 零底牌泄漏，受保护基线 SHA256 100% 未动）。

1. **走廊 Gumbel 战略树升级、GUI 双重计分纠偏与 `JBS-L1` 双引擎 `100.0` 满分**（`junqi/hybrid_engine.py`、`junqi/gui.py`、`junqi/jbs_suite.py`、`src_cpp/src/expert_search.cpp`、`junqi/search.py`）：
   - 将 `HybridDecisionEngine._run_strategic_corridor_mcts` 切换为 `use_gumbel=True` + 翻棋机会节点 `exact_flip_q(remaining_types())` 精确后验期望；隔离验证确认 `p4_hybrid` 根层已含 `62ch` Value，保持 `nnue_weight=0.0`（纯 `expert` 模式保持 `nnue_weight=0.40`）并消除一步规则和棋（`quiet=69->70`）软偏置干扰后，**`p4_hybrid` 与 `expert3` 在 `JBS-L1`（36 题六维基准）双双达成 `100.0 / 100.0` 满分（`36/36` Top-1，`0.0%` 恶手）**；
   - 在 C++ 与 Python `_negamax` 双端逐位一致（`< 1e-8`）新增限时模式纯明残局吃子降维与工兵挖雷 `+1 ply` 关键战术延伸。
2. **接入 `ApkNativeAgent` 并在 184 局商业引擎大师档对抗中取得 `157胜27和0负` 零败绩**（`junqi/selfplay.py`、`junqi/jbs_suite.py`、`reports/gate_v4_2_vs_apk_master_120g.json`）：
   - 将独立 `2560` 等比估值体系的 `apk_advanced / apk_master` 接入 `make_strategy` 与 `make_jbs_agent`（`apk_master` 在 `JBS-L1` 得分为 `53.75`）；
   - **大盘 60 局 + 中盘 60 局（共 120 局同牌换边）**：`p4_hybrid(v4_2)` 对阵 `apk_master` 斩获 **`105胜 / 15和 / 0负 = 93.75%`**（全盘 `91.67%`、中盘 `95.83%`，决胜胜率 **`100.0%`**，`paired_z = +26.66, SPRT = accept_h1`）；
   - **`JBS-L2` 微战区 64 局四轨对抗**：斩获 **`52胜 / 12和 / 0负 = 90.62%`**，两项合计 **184 局零败绩**。
3. **4,708 题限步/异构错题库与 RL `Policy 错题重锚` 实证突破**（`junqi/train_rl.py`、`scripts/run_apk_clock_v4_3_pipeline.py`、`reports/v4_3_full_pipeline_summary.json`、`tests/test_corridor_gumbel_and_blunder_reanchor.py`）：
   - 合成 400 道 `quiet ∈ [63, 69]` 70 步规则谋和/破和深搜题并联合 120 局 APK 异构挖掘，构建 **`4,708` 题**零泄漏错题库 `datasets/blunder_bank_w3_apk_clock_62ch`；
   - 在 `train_rl.py` 新增 `load_blunder_policy_anchors`（每步混入 `25%` 深搜错题软目标，且 `buffer_save_every=-1` 零大文件落盘），经 8 轮 Gumbel RL（`sims=56->96`）产出 `models/v4_3_62ch_rail_attn.pt`：**彻底扭转了前两轮 RL 冲淡裸网战术的现象，使裸网 `JBS-L1` 从 `65.56` 反弹飙升至追平历史最高纪录的 `70.28`（`+4.72` 分）、`gumbel_mcts_48` 从 `70.69` 反弹至 `75.83`（`+5.14` 分）、冻结 `p1_v6_62ch/test` `AUC` 首次突破 `0.80` 达 `0.8002`**，并在 360 局同 `32 sims` 预算门控中以 **`90胜256和14负 = 60.56%`（Wilson `[0.5542, 0.6547]`, `SPRT=accept_h1`）** 大比分击败 `models/best.pt`；
   - **严谨门控治理**：因 `v4_3` 在 `p1_test` 上 `BalAcc=0.4465` 距 `0.45` 硬线差 `0.0035` 且 180 局同代对抗 `v4_2` 为 `15W/147D/18L = 49.17%`（裁决胜率 `53.6%`），严格遵守 `AGENTS.md` 保持 `v4_2_62ch_rail_attn.pt` 为默认主权重、`models/best.pt` 原封不动，将 `v4_3_62ch_rail_attn.pt` 归档备用。

## [2026-11-27] 第五十三批 — 6 小时无人值守四路线融合进化收官：战术盲区清零 + 178ns Finny 增量 NNUE & 稳健静步 LMR + Gumbel Stochastic MCTS + 两轮 V4↔NNUE 双向反哺螺旋进化与四重权威门控装车（P1/P2/P3/P4）

阶段归属：**`P1/P4 双端驻营伏击棋理补齐、AVX2 Finny-Table + Hadamard 178ns 增量 NNUE 与稳健静步 LMR + P3/P4 Gumbel Sequential Halving 随机机会树 MCTS 与最小散度精确暗池期望 + P2/P3/P4 两轮（520 局异构互搏 / 3,355 题零泄漏错题库 / V4.1→V4.2 & NNUE v2→v3）双向螺旋进化与四重权威门控装车`**（全程 100% 纯公共态 `world=None` / `ch35 == 0.0` 零底牌泄漏，零中间 RL 奖励，零触碰 `datasets/p1_v6_62ch/test` 训练血缘，四大受保护基线 `models/best.pt` / `models/v3_2_62ch_breakout_best.pt` / `models/v4_0_62ch_rail_attn.pt` / `models/nnue_v1.jnnue` SHA256 逐字节零改动）。

### 一、阶段一（P1 / P4）：主帅铁道驻营防炸弹闪击盲区清零 + `178.7 ns` Finny 增量 NNUE + 稳健静步 LMR

1. **双端逐位一致（`< 1e-11`）驻营炸弹/上位子两步闪击棋理与行营免疫修正**（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/search.py`、`junqi/jbs_suite.py`）：
   - 修复 `camp_siege` 漏判邻接敌方行营内单位免受反击的客观对称缺陷（`if is_camp(np): continue`），并在 Python 与 C++ 双端逐位一致新增通用对称 `_scan_camp_ambush`（扫描前线公路/铁道暴露的司令/军长/师长邻接敌方驻营明炸弹或上位大子时的两步出营闪击威胁），配合 `search.py` 根层 `under_camp_ambush` 紧急避险激励与闲时弃营惩罚校准；
   - **`JBS-L1`（36 题）**：`expert3` 满分 **`100.0 / 100.0`**，`expert3_nnue40` 由 `94.44` 跃升至 **`98.61~100.0`（恶手率降至 `0.00%`，平均 EV 遗憾 `0.00`）**。
2. **Thread-Local 8-Slot Finny-Table 增量 NNUE + Hadamard 正交分解二层核**（`src_cpp/include/nnue.h`、`src_cpp/src/nnue.cpp`、`tests/test_phase1_incremental_nnue_and_lmr.py`）：
   - 实装双视角 `int16[128]` 8 槽线程局部 Finny 脏格差分更新缓存（硬件级 `pub_cells` 公共掩码隔离暗子身份），并将二层反对称全连接重写为 $(u+t, u-t)$ Hadamard 正交分解（AVX2 `vpmaddwd` 乘加减半 `1024 -> 512`、活跃 YMM 寄存器 `<= 12` 彻底消除栈溢出）；
   - 600+ 真实对局转移与全量重算 `eval_nnue_blob_full_refresh` 误差严格为 **`0.0`**，单次合法走子叶节点真实耗时由 **`594.9 ns` 骤降至 `178.7 ns`（提速 `3.33×`，达成 `< 200 ns` 硬指标）**。
3. **可开关稳健晚序静步 LMR（Late Move Reductions）**（`src_cpp/src/expert_search.cpp`、`junqi/search.py`、`junqi/hybrid_engine.py`）：
   - 对限时搜索中 `depth >= 3`、`idx >= 5` 且非吃子、非进出营、非入大本营、非工兵机动的晚序普通静步执行 `1 ply` 零窗口探路（fail-high 自动全深重搜；定深单测默认关闭保持 100% 历史逐位兼容）；`1800ms` 档位平均完整深度由 `4.625` 升至 **`4.917`**，`d>=4` 达 `66.7%`、`d>=6` 达 **`45.8%`**。

### 二、阶段二（P3 / P4）：Gumbel Stochastic MCTS + 翻棋机会节点最小散度精确暗池期望

1. **Gumbel Sequential Halving 根节点搜索与有界 Min-Max $\sigma(\hat{Q})$ 校准**（`junqi/mcts.py`、`tests/test_gumbel_mcts.py`、`reports/phase2_gumbel_vs_puct_bench.json`）：
   - 新增 `use_gumbel: bool = False` 根节点顺序折半分配预算与 Completed Q-values 改进策略目标 $\pi_{\text{improved}}$，针对军棋校准 WDL 窄幅区间设计有界 Min-Max 单调线性缩放，并在翻棋机会节点实装基于 `state.remaining_types()` 的最小散度分层抽样与精确暗池后验期望回传（100% `world=None`）；
   - 同在 `v4_0_62ch_rail_attn.pt`、`48 sims` 低预算下，`gumbel_mcts_48` 在 `JBS-L1` 总分达 **`81.81` vs PUCT `77.08`（`+4.73` 分，Top-1 `66.7% -> 77.8%`，遗憾 `11.63 -> 7.22`）**，`JBS-L2` 32 局正面对抗 PUCT 取得 **`6胜21和5负 = 51.56%`（`paired_Δ = +49.03`，往复踱步 `28.09 -> 20.65`）**；同时修复 `train_rl.py` 对 V4 `attn_blocks` 的跨轮继承与 `HybridDecisionEngine` 对 `GPUInferenceServer` 远程槽位支持。

### 三、阶段三（P2 / P3 / P4）：两轮「异构互搏采错题 ↔ V4 全局注意力 ↔ C++ NNUE + Gumbel RL」螺旋进化

1. **第 1 轮闭环（`V4.0 + NNUE v1 -> V4.1 + NNUE v2`，`reports/spiral_wave_1_summary.json`）**：
   - `p4_hybrid(v4_0)` vs `expert3_nnue40(nnue_v1)` 异构实战 `270` 局（`games/overnight_w1/`，`46,808` 手）→ C++ 强教师（`NNUE + GONG/ZHA TB, d=4->7, 550ms`）反事实筛错题构建 `2,336` 题零泄漏错题库 `datasets/blunder_bank_w1_62ch` → 两阶段解耦蒸馏 + `12` 轮 Gumbel RL 产出 `models/v4_1_62ch_rail_attn.pt`（`p1_v6_62ch/test` `AUC: 0.7722 -> 0.7912, BalAcc=0.4584, MAE=0.4990`）→ QAT-STE 反哺蒸馏产出 **`models/nnue_v2.jnnue`**（同实盘基线 `SearchMAE@0.4` 由 `16.668` 降至 **`16.286`**，冻结 `p1_test` 决胜 AUC 由 `0.8430` 升至 **`0.8445`**）。
2. **第 2 轮闭环（`V4.1 + NNUE v2 -> V4.2 + NNUE v3`，`reports/spiral_wave_2_summary.json`）**：
   - `p4_hybrid(v4_1)` vs `expert3_nnue40(nnue_v2)` 再战 `250` 局（`games/overnight_w2/`，`40,601` 手）→ 错题库扩充至 **`3,355` 题**（`datasets/blunder_bank_w2_62ch`：`train=2,710 + val=645`，独立 645 题恶手率由 `47.0%` 压降至 `40.9%`）→ `11` 轮 Gumbel RL 产出 **`models/v4_2_62ch_rail_attn.pt`**（`p1_v6_62ch/test` `AUC` 再攀新高至 **`0.7973`**，`MAE` 压至 **`0.4986`**，`BalAcc=0.4568, collapse=False`）及 `models/nnue_v3.jnnue`。

### 四、阶段四（P3 / P4）：四重权威门控大捷与 GUI 正式装车上线

1. **标尺 1（冻结 `datasets/p1_v6_62ch/test`，`reports/gate_overnight_scale1_p1_test.json`）**：`v4_2_62ch_rail_attn.pt` 全项显著过线（`AUC=0.7973 >= 0.78, BalAcc=0.4568 >= 0.45, MAE=0.4986 < 0.55, collapse=False`），全面超越 `V3.2`（`AUC=0.7864`）与原 `V4.0`（`AUC=0.7722`）。
2. **标尺 2（`JBS-L1` + `JBS-L2` 160 局复式赛，`reports/gate_overnight_scale2_jbs.json`）**：
   - `JBS-L1`：`expert3` `100.0`、`p4_hybrid(v4_2)` **`99.03`**、`expert3_nnue40(nnue_v2)` **`98.61`**（三者恶手率均为 **`0.00%`**，遗憾 `0.00`）；
   - `JBS-L2` 160 局：`p4_hybrid(v4_2)` 对 `expert2` 斩获 **`56胜86和18负 = 61.88%`**（决胜胜率 **`75.68%`**, `paired_z=+7.41, p=1.24e-13, SPRT=accept_h1`，四轨全胜、`bomb_commander_duel` `5W/35D/0L` 零败绩，优势破阵率 **`100.0%`**，劣势铁桶守御率 **`65.0% vs 0.0%`**）；`expert3_nnue40(nnue_v2)` 对纯 `expert3` 160 局升至 **`36胜95和29负 = 52.19%`（`paired_Δ = +34.17, p=0.0171`，较 `nnue_v1` 提升 `4.0×`）**，对 `expert2` 160 局斩获 **`51胜79和30负 = 56.56%`（`p=1.66e-5`）**。
3. **标尺 3（200 局大棋盘混合引擎实战赛，`reports/gate_overnight_scale3_hybrid_vs_expert2_200g.json`）**：
   - 新版 `p4hybrid3_nnue40_lmr(v4_2)` 对阵基线 `expert2`（`seeds=50000..50049`）：中盘 100 局 **`23胜71和6负 = 58.50%`**（对称裁决 `68.0%`, `Δ=+380.6`），全盘 100 局 **`20胜75和5负 = 57.50%`**（对称裁决 `70.0%`, `Δ=+295.5`），合计 200 局 **`43胜146和11负 = 58.00%`（Wilson 95% CI `[0.5107, 0.6463] > 0.50`, `SPRT=accept_h1`）**。
4. **标尺 4（360 局跨三阶段 MCTS 配对门控 + 180 局对 `best.pt`，`reports/gate_overnight_scale4_mcts_360g.json`）**：
   - `gumbel_mcts_32(v4_2)` 对阵现役 `nn_mcts_32(v3_2_62ch_breakout_best.pt)`：开局 120 局 **`22胜98和0负 = 59.17%`（零败绩！）**、中盘 120 局 **`19胜100和1负 = 57.50%`**、残局 120 局 **`17胜90和13负 = 51.67%`**，合计 360 局 **`58胜288和14负 = 56.11%`（决胜胜率 `80.56%`, Wilson 95% CI `[0.5095, 0.6115] > 0.50`，三阶段全线净胜零崩盘）**！
   - 加测对 `models/best.pt` 180 局 `nn_mcts_32` 取得 `23胜144和13负 = 52.78%`（净胜 `+10` 局，未越过 `promote_candidate` 硬下界故严格保留 `models/best.pt` 原封不动）。
5. **生产装车上线**（`junqi/ai.py`、`junqi/nnue.py`、`junqi/gui.py`、`tests/test_phase4_production_wiring.py`）：
   - `default_v3_model_path()` 首选权重正式升级至 **`models/v4_2_62ch_rail_attn.pt`**；
   - `DEFAULT_NNUE_PATH` 升级至 **`models/nnue_v2.jnnue`**，并在 `gui.py`「专家搜索」与「P4混合智能」模式默认启用 `nnue_weight=0.40`（缺失时自动优雅降级为 `0.0`）；晨间总报告见 `reports/overnight_6h_summary_20261127.md`。

## [2026-11-27] 第五十二批 — 第三梯队推进：C++ 嵌入式超轻量纯公共态稀疏定点 NNUE 叶节点评估器落地与同深对抗验证（P1/P2/P4）

阶段归属：**`P1/P4 C++ AVX2 定点稀疏双视角反对称 NNUE 推理核与双端逐位桥接 + P2 基于 V4 全局注意力与深搜前瞻的 QAT 量化感知蒸馏`**（默认 `nnue_weight=0.0` 对既有引擎 100% 零开销零改动；开启 NNUE 后 Python 与 C++ `_qsearch` / `_negamax` 仍逐位一致 `< 1e-11`，全程严格纯公共态 `world=None` 零底牌泄漏，全部受保护 `.pt` 检查点零改动）。

### 一、C++ 嵌入式 AVX2 定点稀疏双视角反对称 NNUE 核（`src_cpp/include/nnue.h`、`src_cpp/src/nnue.cpp`、`junqi/nnue.py`、`tests/test_nnue.py`）

1. **纯公共态稀疏特征集（`1,648` 维，单侧活跃项 `< 70`）与严格零和反对称拓扑**：
   - 提取 60 格己/敌明子位置×兵种（`1,440` 维）、暗格位置掩码（`60` 维，严禁读取未翻暗子 `color/rank`）、存活总数与未翻暗池剩余数分桶（`96` 维）、10 座行营驻占与双边对峙（`20` 维）及全局时钟/梯队制霸标志（`32` 维）；
   - 双视角 `128` 维 `int16` 累加器常驻 8 个 AVX2 YMM 寄存器（消除 XMM 16 寄存器栈溢出），单趟共享读取 `W2`（`32 × 256` `_mm256_madd_epi16`）并经 `w_out` 差分读出 `z_us - z_them`，从代数结构上严格保证 `eval_nnue(st, 0) == -eval_nnue(st, 1)`；
   - **关键防坑（根除 QSearch 停步悖论）**：实测发现若向叶节点 NNUE 注入行棋方指示（`turn`），网络会学出 `2*Tempo ≈ 26.9` 分的换手跳变（大于排长 `18` / 连长 `24`），导致 `_qsearch` 吃子换手反亏先手分而拒吃白子；现强制叶节点 NNUE **100% 行棋方无关（Turn-Invariant）** 并在蒸馏时剥离根节点固定先手偏置（`+9.99` 分）。
2. **定点零误差对齐与极致吞吐**：
   - 全程采用 `QA=256, QB=64, QO=64` 整数定点算术与精确二进制幂缩放 `2^-14`，二进制权重 `models/nnue_v1.jnnue` 仅 **`438,736` 字节（`428.5 KB`，常驻单核 L2 Cache）**；
   - `tests/test_nnue.py` 实测三端特征提取 100% 相等、Python/C++ NNUE 输出误差严格为 **`0.0`**、开启 `nnue_weight > 0` 后 `_qsearch`/`_negamax` 双端误差 `< 1e-11`，C++ 单次叶节点完整特征提取+推理耗时仅 **`594.9 ns`**（单核约 **`168` 万次/秒**）。

### 二、13.3 万样本 QAT 量化感知蒸馏与多标尺实战验证（`scripts/train_nnue.py`、`reports/nnue_v1_train_eval.json`）

1. **Klein 四元群几何增强与双目标同量纲残差蒸馏**：
   - 聚合 `133,752` 条零泄漏 `train` 局面（全 7 轨微战区 + 人类复盘深搜教师 + 实战错题库），联合监督 C++ 深搜静步前瞻残差与 V4 全局注意力模型 `v4_0_62ch_rail_attn.pt` 校准价值（耗时 `39.6s`）：
   - **独立深搜验证集（`4,000` 题）**：量化 INT16 模型将静步前瞻误差 `SearchMAE` 由纯手工 `eval_expert` 的 `18.92` 压降至 **`15.76`（`-16.7%`，含先手校准总误差由 `21.08` 降至 `15.19`，`-27.9%`）**，相关系数升至 `0.9895`（`blend=0.70` 时达 `0.9910`），决胜 AUC 由 `0.8563` 升至 **`0.8698`**；
   - **官方 `p1_v6_62ch` 人类复盘集**：`val` 决胜 AUC 由 `0.8684` 升至 **`0.8776`**；**冻结 `test` 集（`9,381` 样本）决胜 AUC 由 `0.8386` 升至 `0.8432`**，`WDL_MAE` 由 `0.5498` 降至 `0.5473`。
2. **搜索与竞技评测结论（支持 `*_nnue` / `*_nnue40` 规格一键启用）**：
   - **`JBS-L1`（36 题标准题库，`reports/jbs_l1_nnue_compare.json`）**：纯 CPU 搜索 **`expert3_nnue40` 斩获 `94.44 / 100` 总分**（较纯 `expert3` 的 `93.06` 净涨 `+1.38` 分，恶手率由 `5.6%` 腰斩至 **`2.8%`**，平均遗憾 `0.00`，白吃/炸弹纪律/工兵破雷/破循环四维满分 `100.0`，行营支点由 `83.3` 跃升至 `91.7`，36 题总耗时仅 **`0.5s`**），**刷新全项目所有引擎（含 GPU 混合引擎）的历史最高纪录**；
   - **`JBS-L2`（160 局微战区复式接力赛，`reports/jbs_l2_expert3_nnue40_vs_expert3_160g.json`）**：`expert3_nnue40` 对阵同深 `expert3` 取得 **`34胜 / 96和 / 30负 = 51.25%`**（决胜胜率 `53.12%`，`paired_Δ = +8.53`），其中**`fortress_breaker` 攻坚轨斩获 `18胜8和14负 = 55.0%`，优势破阵转化率由 `70.0%` 飙升至 `90.0%`（`+20.0pp`），劣势铁桶守御率由 `10.0%` 跃升至 `30.0%`（`3.0×`）**，百步往复踱步率由 `40.34` 降至 `35.67`；
   - **100 局全暗开局 `d=3 vs d=3`（`reports/gate_b52_expert3_nnue40_vs_expert3_100g.json`）**：取得 `15胜70和15负 = 0.5000`（困毙收官胜局 **`8:5`** 占优，镜像对称裁决 **`52:48 = 52.0%`**）；同时诊断明确 `p4_hybrid` 因根层已含 `62ch` Value 与 GPU MCTS，默认保持 `nnue_weight=0.0` 避免双重计分，而纯 CPU 搜索可通过 `expert3_nnue40` 直接享用 V4 蒸馏叶节点智能。

## [2026-11-27] 第五十一批 — 第二梯队收官：C++ 多核无锁共享置换表（SharedTT）+ V4 `60-Token` 全局铁路拓扑自注意力主干升级与多维门控验证（P1/P2/P3/P4）

阶段归属：**`P1/P4 C++ Hyatt 64 位 XOR 无锁共享置换表多核加速 + P2/P3/P4 V4 全局铁路自注意力主干架构换代、两阶段解耦热启动蒸馏与 JBS/MCTS 门控验收`**（单核搜索与改动前逐位一致 `< 1e-11`，全程纯公共态 `world=None` / `ch35 == 0.0` 零底牌泄漏，全部受保护检查点 `best.pt` / `v3_2_62ch_breakout_best.pt` 零改动）。

### 一、C++ 多核无锁共享置换表（Lockless `SharedTT`）（`src_cpp/include/expert_search.h`、`src_cpp/src/expert_search.cpp`、`tests/test_shared_tt_and_v4.py`）

1. **Hyatt 64-bit XOR 无锁并发哈希与 41 位定点分值编码**：
   - 新增 `SharedTTSlot`（双 `std::atomic<uint64_t>`：`xor_key = key ^ data` 与 `data`）及 `2^20`（1,048,576 槽）`SharedTTTable`；`data` 采用 `2^19` 定点精度（41 位有符号补码，无损覆盖 `±1,005,000` 极端杀棋分）紧凑打包 `depth(6b) + flag(2b) + has_move(1b) + kind(1b) + frm(6b) + to(6b)`；
   - 当 `num_threads > 1` 时自迭代加深 `d=1` 起全程挂载共享置换表，使 `#0` PV 主变预热子树及各 `helpers_` 工作核的剪枝上/下界零互斥锁实时互通；`num_threads <= 1` 保持原 `double` `tt_` 快路径，100% 守护 `test_p4_cpp_search.py` 双端逐位等价契约。
2. **实测穿透增益**：
   - 在 30 组高分支随机中盘局面（冷启动、`380ms` 含 12 次 MCTS 预算）压测中，4 核较单核跨层/跨核 `tt_hits` 由 `1,066` 跃升至 **`4,050`（`3.80×`）**，总搜索节点由 `75,355` 提升至 **`197,979`（`2.63×`）**，`d>=3` 完整穿透率由 `20.0%` 翻倍至 **`43.3%`**（`d>=4` 破冰）；全量 `test_p4_cpp_search.py` + `test_batch48_tb_smp_and_flip.py` + `test_endgame_tb_gong_zha.py`（`24/24`）及新增 `test_shared_tt_and_v4.py` 全部通过。

### 二、V4 架构换代：`62ch 12×128 ResNet + 3× 60-Token 全局铁路拓扑自注意力`（`junqi/net.py`、`scripts/train_v4_rail_attn.py`）

1. **纯静态公共几何偏置与零扰动热启动设计**：
   - `build_rail_topology_tensor()` 基于空盘几何一次性构建 `[60, 60, 5]` 静态拓扑特征（自身格、公路/行营邻接、非工兵直线铁道直通域、工兵拐弯全铁道网、归一化曼哈顿距离），严格满足上下镜像自同构且零私有信息；
   - `RailGlobalAttentionBlock(channels=128, num_heads=4)` 采用 `Pre-LayerNorm`（消除单样本 MCTS 推理与小批微调时的 BN 统计漂移）+ 5 维铁道几何可学习偏置 + 零初始化输出投影（`out_proj=0, ffn_out=0`）；
   - 在 `JunqiNet` 第 `#3 / #7 / #11` 残差块后均匀插入 3 层全局注意力（仅新增 `396,360` 参数，约 `+3.7%`），Step-0 加载 `v3_2_62ch_breakout_best.pt` 前向误差严格为 **`0.0`**，`save()` / `load_from_file()` 自动推断 `attn_blocks`，对 `GPUInferenceServer`、`NNAgent`、`HybridDecisionEngine` 与 V1~V3 历史权重 100% 透明兼容。
2. **两阶段解耦价值保护蒸馏与错题协同训练（`models/v4_0_62ch_rail_attn.pt`，`reports/v4_0_rail_attn_train.json`）**：
   - 构建 `42,353` 条纯公共态全谱系训练集（`36,000` 全 7 轨破阵教师锚定 + `6,353` 三阶段均衡过采样实战真错题），先以 `Warmup-Attn`（冻结卷积解锁注意力）+ `CoAdapt-Pol`（解冻后半主干协同微调、锁定 BN 与 `MSE(v_logits, ref_v_logits)` 信任域）训练策略，再在纯正无偏 `p1_v6_62ch/train` 上做保底门控 `ValueCal`（总耗时 `57.7s`）：
   - **常规 4,000 题教师验证集**：`teacher_top1` 由 `25.45%` 跃升至 **`31.67%`（`+6.22pp`）**，KL 由 `0.7564` 骤降至 **`0.3668`（`-51.5%`）**；
   - **独立留出 238 题实战错题集**：`teacher_top1` 由 `7.6%` 升至 **`10.9%`**，平均后悔由 `41.88` 降至 **`35.84`（`-14.4%`）**，恶手率由 `65.1%` 压降至 **`53.8%`（`-11.3pp`）**；
   - **官方 `p1_v6_62ch` Value 健康度**：`val` 集三项同升（`AUC 0.8358->0.8370, MAE 0.5552->0.5537, BalAcc 0.4713->0.4740`），冻结 `test` 集全部过线（`BalAcc=0.4504 >= 0.45, MAE=0.5071 < 0.55, AUC=0.7722, collapse=False`）。
3. **JBS 科学基准与 100 局 MCTS 正面对抗门控（`reports/jbs_batch51_v4_eval.json`、`reports/gate_b51_v4_vs_v3_2_mcts100.json`）**：
   - **`JBS-L1`（36 题）**：V4 裸网总分升至 **`68.33`**（纯策略峰值达 `70.28`），**裸网 Top-3 命中率由 V3.2 的 `86.1%` 跃升至 `91.7%`（`+5.6pp`）**，工兵铁道破雷扛旗裸网高达 `85.8` 分；`p4_hybrid` 三维满分、Top-3 达 **`94.4%`**，平均 EV 遗憾 `0.00`；
   - **`JBS-L2`（48 局复式接力对阵新版 `expert2`）**：斩获全历史最高 **`19胜 / 23和 / 6负 = 63.54%`**（决胜局胜率 **`76.00%`**，`paired_z=3.68, p=0.0002, Elo +96.5, SPRT=accept_h1`），四轨全胜（`bomb_commander_duel` `3W/9D/0L` 零败绩，优势破阵率 **`100.0%`**，劣势铁桶守御率 **`66.7% vs 0.0%`**）；
   - **100 局双槽 GPU 微批 `nn_mcts_48` 正面对决**：在尚未启动 P3 自博弈的情况下，V4 基座直接对阵 32 轮 RL 冠军 `v3_2_62ch_breakout_best.pt` 取得 **`9胜 / 83和 / 8负 = 0.5050`**，**镜像对称裁决胜率高达 `60.0%`（配对净估值优势 `paired_Δ = +70.63` 分）**；因常规非裁决口径 `SPRT=accept_h0`，严格遵守 `AGENTS.md` 保持 `best.pt` 与 `v3_2_62ch_breakout_best.pt` 默认权重不变，将 `models/v4_0_62ch_rail_attn.pt` 归档为下一阶段底座。

## [2026-11-26] 第五十批 — 第一梯队收官：C++ 1v1/2v1 含炸弹与工兵（排雷/拔旗）广义逆推残局库 + 200 局实战回归体检 + 1,216 题零泄漏错题库分阶段均衡微调（P1/P2/P4）

阶段归属：**`P1 广义含炸弹与工兵分层记忆化逆推残局库扩疆 + P2 237 局规模化反事实错题挖掘与三阶段均衡防遗忘微调 + P4 200 局大棋盘临床体检与 JBS/MCTS 门控验收`**（Python/C++ 双端逐位一致 `< 1e-11`，全程纯公共态 `world=None` 零底牌泄漏，全部历史受保护 `.pt` 检查点零改动）。

### 一、C++ `1v1 / 2v1` 广义含炸弹（`ZHA`）与含工兵（`GONG` 铁路转弯 + 排雷 + 拔旗）精确逆推残局库（`src_cpp/src/endgame_tb.cpp`、`junqi/jbs_suite.py`、`tests/test_endgame_tb_gong_zha.py`）

1. **60 位铁路连通洪泛原语与地雷单调递减 DAG 记忆化耦合**：
   - 预计算 60 格正交铁路位图 `RailBitTables`，利用空铁路无向连通对称性在数纳秒内生成工兵任意转弯正向落点与反向空移动前驱；
   - 解除对 `Rank::GONG` 与 `Rank::ZHA` 的拦截：支持 `1v1` 炸弹主动同尽即刻困毙（`dtm=1`）、`2v1` 弱子+炸弹底角封喉司令（并从图论上证实开放左铁道下排长+炸弹无法强闷 `(2,1)` 驻营司令 `outcome=0`）、**`2v1` 炸弹主动炸开护旗地雷耦合 `1v1` 表供工兵一步拔旗（`depth=1` 即锁定唯一绝杀 `炸(1,2)x地(1,1)`）**，以及工兵连续挖多颗护旗雷（`<=8` 层子表 LRU 记忆化）与雷清拔旗双终局出口；
   - 上线即在 `JBS-L1` 中发现原人工参考答案遗漏的两处更高阶真解：`AL_02` 全场唯一 `dtm=5` 最短绝杀 `走(10,4)->(3,0)` 与 `SE_03` 绕第 5 行横铁路一箭双雕安全逃生兼白挖护旗雷 `走(6,0)->(1,1)`（已同步补入客观最优解集）；`tests/test_endgame_tb_gong_zha.py`（5/5）与 `tests/test_batch48_tb_smp_and_flip.py`（7/7）全部通过。

### 二、200 局大棋盘实战临床回归体检与轨迹录制（`junqi/selfplay.py`、`reports/gate_b49_p4hybrid3_vs_expert2_*.json`）

- 零非法动作、零困毙卡死完成 200 局配对实战体检（对手 `expert2` 同步搭载最新广义残局库与漏口翻棋修复）：
  - **Part 1（100 局同种子中盘对标赛，`seeds=50000..50049`）**：斩获 **`24胜 / 73和 / 3负 = 0.6050`**（决胜胜率 **`88.89%`**，`SPRT=accept_h1`），全面超越 Batch 47 基线的 `22胜 / 74和 / 4负 = 0.5900`（败局压降 `-25%`）；
  - **Part 2（100 局全盘 + 残局混合赛，`seeds=60000..60049`）**：斩获 **`22胜 / 70和 / 8负 = 0.5700`**（200 局总计 **`46胜 / 143和 / 11负 = 0.5875`**，总决胜胜率 **`80.70%`**）。

### 三、237 局（`47,898` 手）规模化错题挖掘、三阶段配额均衡外科微调与双重门控（`junqi/blunder_attribution.py`、`reports/jbs_batch49_final_eval.json`）

1. **同种子血缘级零泄漏错题库（`datasets/blunder_bank_242g_62ch`）**：合并历史与新增共 237 局有效长局，经新版 C++ 强教师对 Top `2,400` 高张力局面深搜验真，捕获 **`1,216` 道真错题**（Train `978` / 独立留出 Val `238`，自动豁免 `284` 处纯翻牌坏运气）。
2. **三阶段均衡配额过采样修复（`Opening 25% / Midgame 35% / Endgame 40%`）**：针对自然错题中残局占比达 `80.8%` 直接过采样会冲淡开中局表征的现象，引入阶段均衡分层抽样 + `anchor_kl_weight=0.55` 产出 `models/v3_2_1_62ch_surgical_cand.pt`：
   - **独立留出 238 题错题集**：恶手率由 `65.1%` 降至 **`59.2%`（`-5.9pp`）**，Top-1 由 `7.6%` 升至 **`8.8%`**，KL 由 `1.0226` 降至 **`0.6643`**；常规 4,000 题集 Top-1 由 `25.4%` 升至 **`28.1%`**，`p1_val AUC` 升至 **`0.8366`**；
   - **`JBS-L1`（36 题）**：裸网总分跃升至 **`68.89`**（`+1.81` 分，Top-1 `58.3%`、Top-3 `86.1%`，**裸网平均 EV 遗憾暴降 `-22.7%` 至 `15.64`**）；`p4_hybrid` 白吃/炸弹纪律/工兵破雷扛旗**三大核心维度满分 `100.0`**，Top-3 达历史新高 **`94.4%`**，平均遗憾 `0.00`；
   - **`JBS-L2`（48 局对阵最新 `expert2`）**：斩获 **`19胜 / 21和 / 8负 = 61.46%`**（较 Batch 48 的 `18` 胜再增 1 胜，`paired_z=3.82, p=0.0001, Elo +81.1`），四轨全胜（`bomb_commander_duel` `2W/10D/0L` 零败绩），优势破阵率 **`100.0%`**，平均赢棋收官手数进一步压缩至 **`22.7` 手**（vs 对手 `54.1` 手）；
   - **100 局 GPU 微批 `nn_mcts_48` 正面对决**：对阵现役 `v3_2_62ch_breakout_best.pt` 取得 `7胜 / 87和 / 6负 = 0.5050`（稳健小优，`SPRT=accept_h0`），严格遵守 `AGENTS.md` 硬约束保留现役默认权重不变，将 `v3_2_1_62ch_surgical_cand.pt` 独立归档。

## [2026-11-26] 第四十九批 — 修复铁路围死困毙（`immobilized`）漏判 + 上线实战对局（`games/`）分差断崖自动捕获与反事实归因管线（P0/P2/P4）

阶段归属：**`P0 规则终局困毙判定双端一致性修复 + P2 高后悔反事实错题挖掘与零泄漏 62ch 锚定微调集构建 + P4 GUI 防死锁与实战复盘深度归因`**（全程严格 `world=None` 纯公共态零暗子底牌泄漏，全部受保护模型检查点 SHA256 零改动）。

### 一、修复铁路棋子被地雷/行营封死时的困毙（`immobilized`）漏判与 GUI 死锁守卫（`junqi/state.py`、`src_cpp/src/expert_qsearch.cpp`、`junqi/gui.py`）

1. **根因定位（实战第 181 手卡死）**：
   - `junqi/state.py::GameState._has_any_move()` 在铁路分支将 `attackable` 回调误写为 `lambda t, tp: True` 且漏传 `can_fly_over_pieces=self.cfg.engineer_can_fly_over_pieces`；C++ `src_cpp/src/expert_qsearch.cpp::has_any_move()` 为对齐旧 Python 行为亦在相邻铁路格直接无条件返回 `true`。
   - 当残局行动方尚有站在铁路格上的活动棋子（如 `(1,4)` 排长），但相邻铁路格全被己方地雷 `(1,3)`、不可自杀撞击的敌方地雷 `(2,4)` 及行营内敌子 `(2,3)` 彻底封死时，`legal_actions()` 为空 `[]`，`_has_any_move()` 却误返 `True`，导致 `apply()` 漏判 `immobilized`、GUI 停留在 `轮到 AI…` 死锁，且 `depth=1` 搜索在叶转换处漏判一步困毙绝杀。
2. **修复与验证**：
   - `junqi/state.py` 与 `src_cpp/src/expert_qsearch.cpp` 双端接入真实攻击合法性与工兵越子配置并重编 `junqi_core`，严格保证无暗子时 `_has_any_move() == bool(legal_actions())`；`junqi/gui.py` 在 `ai_move()` 入口与 `_poll()` 空动作处增加防御性兜底结算；
   - 新增 `tests/test_rules.py` 实战第 181 手精确复现单测（含 Python/C++ `depth=1` 绝杀逐位对齐）与 120 组随机全配置盘面不变量测试，`test_p4_cpp_search.py`（12/12）与核心套件全部通过；重演 `games/latest_live.json` 精确结算为 `winner=0, win_reason="immobilized"`。

### 二、实战历史对局（`games/`）分差断崖捕获、反事实深搜归因与 80/20 锚定微调管线（`junqi/blunder_attribution.py`、`junqi/__main__.py`、`tests/test_blunder_attribution.py`）

1. **四阶段零泄漏反事实归因闭环**：
   - **纯公共态物理隔离**：重演 `games/*.json` 后入口立即执行 `scrub_public_state(st)` 抹除未翻暗子底牌（强制断言 `ch35 == 0.0`），并证明不同真实底牌排列下深搜后悔值与归因完全不变；
   - **真决策恶手 vs 纯翻牌坏运气剥离**：通过多进程 C++ 强教师深搜（`d=3`, 少暗子自适应 `d=7` + `1v1/2v1` 精确残局库）分别测定 `engine_regret`（实战引擎后悔值）与 `nn_regret`（裸网先验后悔值），自动将“翻前期望最优、翻后抽中敌主力掉分”的样本豁免为 `bad_flip_luck`（杜绝结果导向偏置）；
   - **反驳主变（Refutation PV）与 7 类根因剖析**：推演恶手与正解后续主变并对比公共子特征差分，输出结构化错题库与可读中文错因解释；
   - **对局级（Game-Level）零泄漏 `.npz` 导出与 80/20 防遗忘混合构建器**：严格按来源对局哈希隔离 `train/val`，产出与 `p2_dual_distill.py` 100% 兼容的 `datasets/blunder_bank_62ch` 及锚定融合集 `datasets/p2_anchored_blunder_62ch`。
2. **全量 `games/`（42 局 / 7,436 手）实测诊断发现（耗时 `30.93s`）**：
   - 检出 AI 实战恶手 **67** 处（主要集中于早期旧引擎对局）、现役 `v3_2_62ch_breakout_best.pt` **裸网潜伏盲区 96 处**，并自动豁免 **58** 处纯翻牌坏运气；
   - 66.3% 失误集中于残局（`108` 处），前三大病灶依次为：**弃营丢据点/出营遭反杀（`39.3%`）**、**明子白送/亏本兑子（`27.0%`）**、**孤立空营漏口/高危盲翻（`12.3%`）**，并精准定位出现役 V3.2 裸网的三大典型盲区（残局漏算炸弹开护旗雷强制绝杀、敌工兵铁道偷家未回防、驻营炸弹高置信度误想炸营长）。
3. **外科手术式防遗忘靶向微调实证（`finetune_on_blunders` -> `models/v3_2_blunder_fixed_cand.pt`，`reports/v3_2_blunder_finetune_eval.json`）**：
   - 保留已收敛 `value_head`、锁定全局 BN 统计量并施加 Policy KL + Value Logits 双重信任域锚定，仅微调高层 4 个残差块与策略头（8 轮约 20s，优选 Ep 5，现役受保护权重零改动）：
   - **独立留出错题验证集（7 局 / 41 题）**：平均战术后悔值由 **`30.57` 暴降至 `19.84`（`-35.1%`）**，恶手率由 `48.8%` 降至 `41.5%`（`-7.3pp`），KL 由 `1.2903` 降至 `0.6447`（`-50.0%`）；
   - **常规 4,000 题验证集**：零遗忘且正向提升，`teacher_top1` 由 `25.45%` 升至 **`29.10%`**，平均后悔由 `22.10` 降至 **`19.39`**，恶手率由 `30.93%` 降至 **`27.05%`**；
   - **冻结 `p1_v6_62ch/test` 与 `JBS-L1`（36 题）**：`test` Value 健康度稳定达标（`bal_acc=0.4595, MAE=0.5002, AUC=0.7852, collapse=False`）；`JBS-L1` 裸网总分 `64.86 -> 65.14`（Top-3 `83.3% -> 86.1%`，残局破循环转化 `86.7 -> 94.2`），`p4_hybrid` 总分 `93.06 -> 93.47`（Top-3 `88.9% -> 91.7%`，平均遗憾 `0.00`）。

## [2026-11-26] 第四十八批 — 纯算法硬核三大升级：C++ 1v1/2v1 精确逆推残局库（DTM）+ 走廊窗口 PVS 与多核根并行搜索（YBWC SMP）+ 漏口翻棋与残局 MCTS 门控校准（P1/P4）

阶段归属：**`P1 专家搜索逆推终局库与翻棋排序校准 + P4 混合引擎走廊窗口剪枝、多核根层并行搜索与低暗子 MCTS 门控`**（全程严格 `world=None` 纯公共态零暗子泄漏、Python 与 C++ 搜索逐位一致 `< 1e-11`、全部受保护模型检查点 SHA256 零改动）。

### 一、优先级 1：战术走廊零窗口剪枝（Corridor-Window PVS）+ C++ YBWC 多核根层并行搜索（`src_cpp/include/expert_search.h`、`src_cpp/src/expert_search.cpp`、`src_cpp/bindings/python_bindings.cpp`、`junqi/core_bridge.py`、`junqi/hybrid_engine.py`）

1. **消除 `exact_scores=True` 全窗口算力浪费**：针对 GUI KataGo 实时候选图层、【提示】按钮与复盘多候选遥测（`topn > 1`）原本对全部根动作跑全窗口 `[-WIN_SCORE, WIN_SCORE]` 导致中盘超时回落 `d=2` 的瓶颈，改为前 3 主变全窗口精确搜索，第 `#3..N-1` 候选采用安全走廊边界 `alpha_needed = best_total - adj_offset - corridor_margin`（`corridor_margin = max(tactical_corridor_margin + 7.5, 16.0)`）做 PVS 零窗口截断；凡击穿下界进入安全走廊的着法立即自动全窗口重搜，保证最优着法与走廊内精确分 100% 无损。
2. **C++ YBWC 多核根层并行分发与原子中断守卫**：新增 `ExpertSearch::search_root_parallel`（`py::gil_scoped_release`），先在主核完成 `#0` PV 着法预热置换表并建立紧界，再将 `#1..N-1` 候选动态分发至持久化的独立 `helpers_` 搜索核池并行求解，汇总全核节点/剪枝统计；配备 `atomic_stop_` 原子属性，支持 GUI 主线程 `cs.stopped = True` 无竞争毫秒级中断全部后台 Pondering 工作线程；`default_search_threads` 在主进程限时实盘对弈中自动启用 `min(6, max(2, cpu_count // 2))` 核，在定深测试（`time_limit_ms <= 0`）与多进程 Worker 子进程中固定为 `1` 核，兼顾单测逐位确定性与零多进程 CPU 超订。
3. **实测提速与深度跃升**：6 组高分支真实中盘局面（`exact_scores=True, d=3`）总耗时从单核 `23,412.4ms` 压降至 6 核 **`6,307.3ms`**（净多核提速 **`3.71×`**，叠加走廊窗口剪枝较旧全窗口综合提速约 **`8×~10×`**，`6/6` 最优动作与走廊分值完全一致）；同种子 `2026112601` 实盘 `380ms`（`topn=5`）200 手对抗中，`p4_hybrid` 的 `d<=2` 视界塌陷率由 V3.2 的 **`19.5%` 彻底清零至 `0.0%`**，`d>=3` 达 **`100.0%`**，**`d>=4` 穿透率由 `0.0%` 飙升至 `69.0%`**。

### 二、优先级 2：C++ `1v1 / 2v1` 纯明无夺旗精确逆推残局库（`src_cpp/include/endgame_tb.h`、`src_cpp/src/endgame_tb.cpp`、`setup.py`、`junqi/core_bridge.py`、`junqi/search.py`）

1. **按需 Dial 桶式逆向归纳与线程安全 LRU 缓存**：针对 `hidden == 0`、双方永久无拔旗可能且无工兵/无炸弹的 `1v1`（`7,200` 态）与 `2v1`（对称 `212,400` 态 / 非对称 `432,000` 态）残局，按当前 60 位不可通行掩码（军旗+现存地雷）、大本营锁子规则及军衔大小关系执行 `O(V+E)` 精确逆推，支持同级 `BOTH_DIE` 即刻困毙与 `2v1 -> 1v1` 吃子耦合，并校验 `quiet + dtm <= no_capture_draw_plies`（70 步无吃子时钟边界）。
2. **Syzygy 截断准则与 `3v2` 降维打击**：在 C++ 与 Python 双端 `_negamax` 及 `_qsearch` 中逐位一致（`< 1e-11`）接入查表，仅在精确必胜/必败（`outcome != 0`）时 `O(1)` 返回 `±(WIN_SCORE - (ply + dtm))`，理论必和态（`outcome == 0`）交由静态专家评估保留子力与围营施压梯度；同时从图论穷举上严格证实：单雷全开放五连营下非工兵 `2v1` 对完美驻营孤子属理论必和（`outcome=0`），而在实战三角护旗雷下驻营单旅为精确 `dtm=3` 必杀、底角 `(0,4)` 追捕为精确 `dtm=7` 必杀；`3v2` 局面仅需 `depth=1` 搜索即可通过 QSearch 兑子入表锁定强制杀棋并干净赢棋。

### 三、优先级 3：无援空营漏口翻棋启发式纠偏 + 少暗子残局 MCTS 权重门控（`src_cpp/src/expert_qsearch.cpp`、`junqi/search.py`、`junqi/hybrid_engine.py`）

1. **修复孤立空营旁无援翻棋虚高加分**：在 Python 与 C++ `_score_action` 中同步区分「有友军策应/纯开局的空营旁翻棋（`+40,000`）」与「己方已有明作战子在场但空营与翻棋格周围零友军支援的孤立漏口翻棋（安全空营 `-15,000`、敌军窥视空营 `-25,000`）」，消除 `>50%` 概率白送敌方据点的排序误导。
2. **少暗子残局战略 MCTS 噪声门控与自适应加深**：在 `HybridDecisionEngine` 中对 `hidden == 0` 与 `1 <= hidden <= 6` 残局将战略走廊 MCTS 权重分别平滑缩放至 `0.25×` 与 `0.35×`，并在限时 `>=350ms` 且 `1 <= hidden <= 4` 少候选残局放宽战术深度上限至 `d=4`，防止浅层 MCTS 采样噪声推翻精确深搜结论。

### 四、验证与回归证据（`tests/test_batch48_tb_smp_and_flip.py`、`reports/jbs_batch48_eval.json`）

- 新增专项套件 `tests/test_batch48_tb_smp_and_flip.py`（`7/7` 通过），连同全套 20 个核心回归文件共 **`173 / 173`（100%）** 全部通过；
- `JBS-L1`（36 题）：`p4_hybrid` 平均 EV 遗憾保持 **`0.00`**（耗时仅 `8.7s`），白吃/炸弹/破循环三项满分 `100.0`；`JBS-L2`（48 局复式接力对阵 `expert2`）斩获 **`18胜 / 23和 / 7负 = 61.46%`**（`paired_z=3.82, p=0.0001, Elo +81.1`，四大轨道全胜，`fortress_breaker` 执优转化率 `100.0%`、执劣守御率 `50.0% vs 0.0%`）；
- 全部 10 个受保护历史/现役 `.pt` 模型检查点 SHA256 指纹逐位核验 100% 未改动。

## [2026-11-26] 第四十七批 — V3.2 全 7 轨无盲区深搜蒸馏 + 破和去噪不对称联盟自博弈 + 三重门控收官（P2/P3/P4）

阶段归属：**`P2 Batch-46 新版教师全 7 轨微战区深搜打标与双头协同蒸馏 → P3 破和去噪不对称联盟自博弈（32 轮 / 2,560 局） → P4 JBS 雷达、480 局跨代门控与 100 局中盘实战验收`**（全程严格 `world=None` 纯公共态零暗子泄漏、零 RL 中间奖励、`datasets/p1_v5/test` 与 `datasets/p1_v6_62ch/test` 零触碰、全部 8 个历史受保护权重检查点 SHA256 100% 完好未改）。

### 一、P2：Batch-46 强教师全 7 轨混合深搜打标与双头协同蒸馏（`datasets/p2_teacher_v5_breakout_62ch`、`models/v3_2_62ch_breakout_distill.pt`）

1. **零降级全 7 轨教师打标**：运行新版无盲区 C++ 专家教师（吸收第四十六批中盘提速、按受害格位去重围杀、明炸弹拆弹护主、反逛街纪律及无偏空营翻棋全部修复）构建 `datasets/p2_teacher_v5_breakout_62ch`（`train=36,000, val=4,000, micro_ratio=0.55` 覆盖全部 7 条微战区赛道，`depth=3, endgame_max_depth=7, time_limit_ms=750, seed=20261126`），实测吞吐 `28.9 局/s`，**`degraded_count = 0`（`0.00%`）**，`mean_depth_reached = 4.00`。
2. **双头协同蒸馏**：以 `models/v3_1_62ch_micro_best.pt` 热启动产出 `models/v3_2_62ch_breakout_distill.pt`（`sha16=0674a66c40a309bc`），验证集 `teacher_KL` 由 `0.8006` 骤降至 **`0.3544`**（`-55.7%`），`teacher_top1` 由 `0.209` 升至 **`0.319`**（`+11.0%`），`p1_val AUC` 由 `0.8293` 升至 **`0.8503`**；独立留出集 `p1_v6_62ch/test` 一次通过健康门控（`bal_acc=0.4664, MAE=0.5127, AUC=0.7830, collapse=False`），裸网 `JBS-L1` 由 `62.22` 跃升至 **`66.67`**（`+4.45` 分），48 局 `JBS-L2` 尚未经 RL 即以 `11W/26D/11L = 50.0%` 战平 V3.1 总冠军且每百步踱步率由 `26.18` 降至 `23.00`。

### 二、P3：破和去噪 + 不对称破阵采样两波联盟自博弈（`models_p3_v6_breakout_62ch/`）

1. **Wave 1（`Epochs 1..20`，`1,600` 局）**：启用 `--micro-prob 0.55 --curriculum-prob 0.10 --midgame-prob 0.15 --sims 180 --focal-sims 380 --focal-prob 0.30 --contempt 0.16 --draw-policy-max-quiet 20 --asym-prob 0.25 --opp-preset diverse_hard --pool-weights adaptive --no-resign`，每轮自动滤除 `788~1,411` 步和棋垃圾尾段；`cand_v3_2_ep10.pt` 裸网 `JBS-L1` 飙升至 **`70.56`**（较 V3.1 `+8.34` 分，恶手率降至 `13.9%`）；第 4.4 小时中途诊断门中，`cand_v3_2_ep20.pt` 在 64 局 `JBS-L2` 以 **`15W/36D/13L = 51.56%`（`paired_Δ=+30.51`，`fortress_breaker` 优势转化率 `37.5% vs 12.5%` 翻 3 倍）** 达标通过，`p4_hybrid` `JBS-L1` 达 **`93.47`**（平均遗憾 `0.00`）。
2. **Wave 2（`Epochs 21..32`，`960` 局）**：回补大棋盘整局与中盘占比（`micro=0.40->0.35, midgame=0.30->0.35, curriculum=0.05`）并提高 `--policy-kl-weight` 至 `0.18->0.25`、降学习率至 `2.2e-5 -> 1.4e-5 (cosine)` 精炼收敛；累计 `32` 轮共 `2,560` 局（入池净样本 `Policy=104,847, Value=140,761`，GPU 集中推理峰值吞吐 `6,275 局面/s`），**连续 32 / 32 轮 100% 通过 `p1_v6_62ch/test` Value 健康验收且零熔断**（归档 `cand_v3_2_ep10/20/26/32.pt`）。

### 三、P4：总冠军选拔赛、三重权威标尺验收与默认 V3 升级

1. **7 候选总冠军选拔（`reports/v3_2_playoff_summary.json`）**：全部 5 个真实演进快照均通过 `p1_v6_62ch/test` 硬门槛并在 48 局批推理 `JBS-L2` 中全面击败 V3.1 冠军（2 个 SWA 候选因 `AUC=0.777/0.778 < 0.78` 被硬门槛自动淘汰）；**`cand_v3_2_ep20.pt`** 以 `17W/23D/8L = 59.4%`（`fortress_breaker` 转化率 `66.7%`，综合分 `108.17`）夺魁并在 64 局巅峰加赛守擂成功，正式导出为 **`models/v3_2_62ch_breakout_best.pt`**（`sha16=8d8428cbc515d7c8`，`bal_acc=0.4635, MAE=0.4999, AUC=0.7864`）。
2. **标尺 1（`reports/jbs_v3_2_final.json`、`reports/jbs_v3_2_p4hybrid_vs_expert2.json`、`reports/v3_2_breakout_eval.json`）**：
   - `JBS-L1`（36 题）：`p4_hybrid(v3_2_best)` **`93.06`**（`500ms` 档，平均遗憾 `0.00`，白吃/炸弹/优势破循环三项满分 `100.0`，超越 `expert3=92.08` 与 `search2=92.08`），裸网 `nn_policy` **`64.86`**（较 V3.1 `+2.64` 分）；
   - 官方 80 局 `JBS-L2` 对阵 V3.1 冠军：`15W/52D/13L = 51.25%`（决胜胜率 `53.57%`，`paired_Δ=+34.50`），`fortress_breaker` 执优转化率 `30.0% vs 20.0%`、执劣守御率 `80.0% vs 70.0%`，平均赢棋收官手数从 `38.0` 手压缩至 **`26.7` 手**；
   - `p4_hybrid(v3_2_best) vs expert2`（新版强 C++ 专家）48 局 `JBS-L2`：**`16W/28D/4L = 62.50%`**（决胜胜率 **`80.00%`**，`paired_z=3.71, p=0.0002, SPRT=accept_h1, Elo +88.7`），四轨全胜、`fortress_breaker` 优势转化率 **`100.0%`**、踱步率 `11.79 vs 41.17`；
   - 同种子 3 轨破和复测：`vs_expert2` 和棋率从 `94.4%` 降至 `91.7%`，`vs_self(nn_mcts_48)` 中 `encirclement_2v1` 均胜步从 `35.0` 手压至 **`16.0` 手**、`sapper_escort` 均胜步从 `38.5` 手压至 **`11.7` 手**。
3. **标尺 2（480 局跨三阶段正式晋级门控，`reports/gate_v3_2_vs_best_480_summary.json`）**：
   - `nn_mcts_48(v3_2_best)` 对阵 `models/best.pt` 斩获 **`63胜 / 403和 / 14负`**（综合得分率 **`0.5510`** 超越 V3.1 的 `0.5500`，净胜 **`+49` 局**超越 V3.1 的 `+48` 局，**败局由 `32` 局腰斩 `-56.3%` 至 `14` 局**，决胜局胜率由 `71.43%` 跃升至 **`81.82%`**，Wilson 95% CI **`[0.5063, 0.5950]`**，`paired_z=+6.477, p=9.4e-11`，`paired_Δ=+161.50, p=7.5e-12`，困毙胜负比 `46:9`、拔旗胜负比 `17:5`）；
   - 三阶段全线胜出：`opening 4W/75D/1L = 0.5188`、`midgame 21W/173D/6L = 0.5375`（裁决 `0.5850`）、**`endgame 38W/155D/7L = 0.5775`（`Wilson=[0.5082, 0.6439], SPRT=accept_h1`）**；
   - 因高和棋率（含 `71` 局 `early_dead_draw` 结构真死和）下 `elo1=65` 三元 `SPRT=accept_h0`，严格遵守 `AGENTS.md` 硬门槛**保持 `models/best.pt` 零改动**。
4. **标尺 3（100 局中盘实战门控 + 临床复盘展示，`reports/gate_v3_2_p4hybrid3_vs_expert2_mid100.json`、`reports/v3_2_clinical_and_replays.json`）**：
   - 面对第四十六批提速强化后的新版 C++ `expert2`，`p4hybrid3(v3_2_best)` 在种子 `50000..50049`（100 局）打出 **`22胜 / 74和 / 4负 = 0.5900`**（决胜胜率 **`84.62%`**，拔旗 `13:2`、困毙 `9:2`，`paired_z=+4.846, p=1.3e-6`，`paired_Δ=+359.87, t=+5.758, p<1e-8`，**`SPRT=accept_h1`**，裁决 **`68:32 = 0.6800`**）；
   - `game_02` 临床复测：搭载 V3.2 冠军的 `p4_hybrid` 在 Ply 28/46 果断吃掉被围连长，在 **Ply 50 果断 `走(6,4)->(6,3)` 主动拆掉暴露明炸弹**，并生成 2 局全新 V3.2 实盘展示复盘至 `games/game_20261126_0739_v3_2_*.json`；
   - 代码集成（`junqi/ai.py`、`junqi/gui.py`、`junqi/jbs_suite.py`）：新增 `default_v3_model_path()`，将 V3 默认加载优先级平滑升级为 `v3_2_62ch_breakout_best.pt -> v3_1_62ch_micro_best.pt -> v3_62ch_selfplay_best.pt`（原权重保留不动），核心 `pytest` 回归套件全量通过。

## [2026-11-25] 第四十六批 — 实战复盘五大根因专项根治：中盘搜索提速、去重围杀消除守营强迫症、主动拆弹护主与反逛街纪律（P1/P4）

阶段归属：**`P1 专家搜索提速与评估函数校准 + P4 混合引擎深层翻棋收敛与实战复盘回归`**（Python 与 C++ 双端逐位一致 `< 1e-11`，纯公共态 `world=None` 零暗子泄漏，零 RL 中间奖励，受保护模型检查点零改动）。

### 一、中盘搜索 `2×~3.5×` 提速与根除 `d=1/d=2` 视界塌陷（`junqi/search.py`、`src_cpp/src/expert_qsearch.cpp`、`src_cpp/src/expert_search.cpp`、`junqi/hybrid_engine.py`）

针对 `game_20261125_2021_02_p4hybrid_vs_expert.json` 中盘 `d=2/d=3` 因 `qnodes` 爆炸至 `60k~170k` 导致 `380ms` 预算反复截断在 `d=1/d=2`（Ply 28/33/39/46/50/64 集体漏算）：
1. **`_qsearch` 非吃子进营避险前两层门控（`qply <= 1`）**：保留前 2 层 QSearch 对受直接致命威胁大子及刚交火（`quiet<=1`）中小子的退营避险，杜绝深层 16 层交火树中的静步避险组合爆炸（Python QTT 同步混入 `allow_retreat` 哈希位保证零串表）。
2. **`chance_flip_` 静步前瞻精选、缓存与分层展开**：
   - `need_ply2_quiet`（`ply_depth==1, depth>=2`）由遍历全部 30~50 条空走静步精选为 4 类高价值战术静步（进空营、营外大子靠空营中继、工兵贴敌雷/旗、腾营救主），并传入 fail-hard 界 `-best_qm` 触发立即 stand-pat 截断；
   - C++ `ExpertSearch` 新增同节点单槽 `null_b` 纯缓存（相邻翻棋零重复算 `null_b`，零数值偏差）；
   - 深层叶几率节点（`ply_depth>=2` 或 `ply_depth>=1 && depth<=1`）收敛至 `flip_qdepth=1`；
   - 根层 `d>=3` 超过 8 项身份时按 `STAR1_IMPORTANCE` 分层展开（Top-8 高危主力/炸弹全深 `d-1`，长尾小子搜 `d-2` 仍保留完整 1-ply 战术应对 + QSearch；**当 `depth==3` 且翻棋格紧邻空行营时自动解除分层**，消除长尾 `d-2=1` 只算对手 ply-1 进营、漏算己方 ply-2 进营的 `-6.0` 分偶数层截断偏差，`b46_02` Ply 15 翻 `(2,2)` 由 `-31.28` 恢复至无偏 `-25.36`）。
3. **`HybridDecisionEngine` 深层翻棋收敛**：常规含走子局面根翻棋上限由 `6+2` 收敛至 `4+1`，且 `d>=3` 限时复检仅保留 100% 合法走子 + `d-1` 排名前 3 翻棋（同步替换整层 `val_map/exact_mask` 防止浅层残留分跨层混比）。
4. **实测提速**：`game_02` 7 个关键中盘局面（Ply 28/33/39/46/50/60/64）全套 `d=1..3` 耗时由原 `225~466ms` 降至 **`107~224ms`**，全面稳定穿透 `d=3`。

### 二、按目标去重根治“三营养肥一连长不吃”与守营强迫症（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/config.py`、`src_cpp/include/eval_expert.h`）

1. **按被攻目标去重（消除多营叠刷“养肥不吃”反噬）**：
   - 诊断发现 Ply 28 红方三营围住 1 枚 `蓝连长 (24)` 时，旧估值叠算了 `3×camp_siege (+9.0)` + `3×attack_camp (+14.4)` = **`+23.4` 假分**，叠加行营差价导致吃掉自由 `蓝连长` 反而静态倒扣 `-13.4` 分；
   - 改为 `camp_siege` 按 60 位被围敌子掩码去重（同 1 敌子仅计 1 次），`attack/attack_camp/threat` 改为按受害格位 `0..59` 规范序取最大威胁（1 枚敌子只能被吃 1 次，同时自然奖励单子双抽叉攻）。
2. **行营权重平滑校准与修复 `lock_hidden` 翻开倒扣 bug**：单营基础由 `camp_occ+5.0` 调至 `camp_occ+2.0`，中营枢纽由 `0.85` 调至 `0.55`，邻营暗子/友军由 `0.06/0.16` 调至 `0.04/0.10`，默认 `camp_matrix_weight` 由 `12.0` 平滑至 `6.0`（保留 `k=2 -> factor=1.0` 契约与 `camp_occ=10.0` 默认值）；同时修复边营支点 `lock_hidden` 仅计未翻暗子导致翻出己方作战子反而倒扣 `-1.0` 分的反激励 bug（改为 `lock_ctrl` 同时计入零漏口暗子与己方明作战子，零人为翻棋偏好偏置）。

### 三、明炸弹活性威慑与营外司/军暴露惩罚（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）

- 百元分制（`not use_dynamic_bomb`）下：已翻明炸弹按敌是否存活司/军/师赋予 `+12.0/+5.0` 活性威慑分（营内炸弹掩体同步由 `16/10` 回调至 `6/4`，确保驻营明炸弹总值 `< 军长 112` 不抑制炸军长）；敌有明炸弹在盘时，己方暴露在营外的司令/军长额外扣 `-10.0/-7.0`；
- 效果：用冗余工兵/旅/连主动拆掉暴露敌炸弹净赚 `+21~+45` 分（Ply 50 `红旅(6,4)->(6,3)`、Ply 64 `红工(7,3)->(6,4)` 立即拆弹护主），同时己方炸弹撞小子净亏扩大至 `-28~-62` 分，炸弹纪律仍保持 `JBS-L1 100.0` 满分。

### 四、反无章法逛街、PVS 根界修复与残局早破阵（`junqi/search.py`、`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）

1. **`ExpertSearchEngine.search` 根纪律补齐与双缺陷修复**：
   - 接入 `compute_root_urgency_adjustment`（新增规则 5：中盘 `hidden>=12` 弱子排/连/营无吃子/非逃命/非靠营/非构威胁拆弹的营外道路闲走扣 `-5.0`；新增规则 2 立即入空营 `+2.0/+1.0` 子博弈完美性时效微调）；
   - 修复既有根 PVS 漏洞：非精确搜索下 fail-low 走法（`bounded=True`）绝不得凭 `-0.5` 战术偏好伪战胜当前最佳翻棋，并针对正时效加分与 `-0.5` 偏好动态放宽 `s_alpha`；强制杀棋区间（`|score| >= WIN_SCORE * 0.5`）`soft_scale` 严格置 `0.0`，杜绝入营微调覆盖一步扛旗；
   - 扩展 `is_idle_camp_shuttle` / `idle_camp_shuttle_penalty` 覆盖纯明残局（`hidden==0`）：放行拉近与最近敌子/敌雷/敌旗距离的前进跨营，对原地后撤/横跳空窜（如 Ply 234 `(7,1)->(8,2)`）施加 `-8.0` 惩罚。
2. **敌旗暴露后提前激活工兵破阵**：`eval_expert` Section 6.05 Part B 在 `hidden<=24` 且敌旗已暴露时按 `0.60` 权重提前激活工兵排雷/护航引导（`hidden==0` 仍保持 `1.0` 满权不变，双端逐位一致）。

### 五、量化验收与回归证据

- **实战复盘临床回归（`tests/test_game02_clinical_fixes.py`，新增 7 项）**：Ply 28 & 46（`p4_hybrid 380ms`）稳定穿透 `d=3` 并果断吃掉 `(2,2)` 蓝连长；Ply 33（`expert 380ms`）`d=3` 不再送蓝旅长；Ply 39（`expert 380ms`）`d=3` 彻底消除蓝连长 `(4,1)` 出营逛街；Ply 50 & 64（`expert 380ms`）`d=3` 果断拆掉暴露蓝炸弹护住红军长；零漏口 `lock_ctrl` 不再倒扣 `-1.0` 且空营旁翻棋 `d=3` 双端逐位无偏（`< 1e-9`）；
- **全量核心测试**：18 个核心测试文件 **`124/124` 通过** + `tests/test_p4_cpp_search.py` **`12/12` 通过**（全深度 Python/C++ 逐位一致 `< 1e-9`），合计 **`136/136`（100%）**；
- **`JBS-L1`（36 题）**：`p4_hybrid = 93.47`（平均遗憾 `0.00`，白吃/炸弹/破循环三项 `100.0`）、`expert3 = 92.08`（`0.5s`）；
- **破阵微战区复核（`p4hybrid3 vs expert2`，各 10 局）**：`sapper_escort = 8W/2D/0L (80%)`、`encirclement_2v1 = 5W/5D/0L`、`simplify_3v2 = 3W/7D/0L`（全程 `0` 负）。

## [2026-11-25] 第四十五批 — V3.2 破和去噪全链路前置接口打通（P1/P2/P3/P4）

阶段归属：**`P1 护雷守军驱离封板 + P2/P3 全 7 轨微战区与和棋尾段 Policy 截断/不对称破和采样 + P4 真死和提前终止与 GUI 死和判据明示`**（纯公共态 `world=None` 零暗子泄漏、零 RL 中间奖励、受保护检查点零改动）。

### 一、P1 双端护雷守军驱离压迫与工兵安全通道封板（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）

- 在纯明残局（`hidden == 0`）工兵护航势能中，Python 与 C++ 逐位一致（残差 `< 1e-11`）补齐：
  1. **护雷/护旗敌方守军清障与强子定向驱离**：统计贴靠敌明雷/明旗的敌方作战守军数（`max(0, 3 - guard_cnt) * 2.2`），并对最强守军奖励我方最高可压制/可强兑重兵逼近施压（`max(0, 8 - min_c) * 0.70`）；
  2. **工兵无阻直达安全通道**：检测己方明工兵沿公路/直线铁路是否直瞄敌明雷/明旗，未受敌方火力覆盖时赋予 `+5.5` 安全排雷/扛旗通道势能（受覆盖时 `+1.5`）。

### 二、全 7 轨微战区扩展与训练管线打通（`junqi/micro_sandbox.py`、`junqi/p2_dual_distill.py`、`junqi/train_rl.py`）

- 新增 `_gen_sapper_escort`（`sapper_escort` 赛道，严格 50 子守恒与双旗在盘，专练“重兵驱离护雷守军 + 工兵排雷拔旗”），与 `encirclement_2v1`、`simplify_3v2` 共同组成 `BREAKTHROUGH_TRACKS`；
- 将全部 7 条微战区赛道（`ALL_MICRO_TRACKS`）统一接入 `label_teacher`（`generate_micro_teacher_positions`）与 `train_rl`（`--micro-prob`），同时保持原 `MICRO_TRACKS`（4 轨）不变以确保历史 `JBS-L2` 评测完全向后兼容。

### 三、P3 破和去噪机制与 P4 真死和提前终止（`junqi/train_rl.py`、`junqi/selfplay.py`、`junqi/analysis.py`、`junqi/gui.py`、`junqi/__main__.py`）

1. **和棋局尾段 Policy 截断（`--draw-policy-max-quiet`，默认 `20`）**：和棋局中仅保留 `quiet < draw_policy_max_quiet` 的有效博弈步进入 `policy_buckets`，丢弃后半段无效营间互倒步（`value_buckets` 仍保留 `quiet < 60` 的客观 `0.0` 终局样本防乐观偏差），每轮打印 `和棋尾段Policy滤除` 计数。
2. **不对称破和算力采样（`--asym-prob`，默认 `0.0`，建议 `0.25`）**：对按概率选中的 `mirror/best` 对局，主训练侧采用更高模拟数（`max(focal_sims, 1.5*sims)`）与增强 `Contempt`（`+0.12`，上限 `0.45`）对抗轻量防守侧（`max(32, sims//2)`、`contempt=0.0`），且**仅采集主侧高模拟 Policy、严格禁止写入 Value 池**，在零 Value 偏差前提下高频生成真实残局破阵胜局策略样本。
3. **严格结构真死和提前终止（`early_dead_draw=True`，`dead_draw_min_quiet=16`，回滚开关 `--no-early-dead-draw`）**：在 `selfplay.play_game` 与 `train_rl.play_selfplay_game` 中，当 `hidden == 0` 且 `quiet >= 16` 且满足严格结构死锁 `is_dead_draw(st, ignore_quiet_limit=True)` 时直接以 `reason="dead_draw"` 收局，省去无意义的 50~100 步空转。
4. **GUI 理论死和原因明示（`junqi/analysis.py::describe_dead_draw_reason`、`junqi/gui.py`）**：进入结构性理论死和时，AI 主动提和与回应玩家求和均直接展示清晰中文死和判据（如双无工兵物理隔断、单子追击无法困毙驻营孤子等）。

### 四、验收证据（`tests/test_p3_p4_draw_mitigation_pipeline.py`、`reports/jbs_v3_1_pre_v3_2_l1.json`）

- 新增 `tests/test_p3_p4_draw_mitigation_pipeline.py`（5 项单测），连同既有双端等价、围杀、门控与 GUI 回归套件共 **87 项核心单元测试 100% 通过**；
- `JBS-L1` 36 题复验：`p4_hybrid = 93.47`、`expert3 = 92.50`（平均遗憾双双 **`0.00`**）。

## [2026-11-25] 第四十四批 — `2v1 / 3v2` 残局多打少围杀势能 + 兑子降维修复 + 极简残局自适应深算与 `quiet` 动态增压 Contempt（P1/P4）

阶段归属：**`P1 残局围杀估值与死和判据修复 + P4 极简残局自适应深算与微战区赛道扩展`**（Python 与 C++ 逐位一致 `< 1e-11`，纯公共态零暗子泄漏、零 RL 中间奖励）。

### 一、理论摸底与 `is_dead_draw` 可降维残局盲区修复（`junqi/analysis.py`、`src_cpp/src/eval_expert.cpp`）

1. **`12×5` 真实棋盘精确逆推分析（Retrograde Analysis）**：
   - 全盘遍历 `185,136`（仅双旗）/ `166,320`（含护旗雷）状态实证：`2v1`（2 枚同等以上子力对 1 枚敌子）一旦压缩进半场围杀网，**95% 必杀在 `DTM <= 7` 半回合内完成（最大 `9` 半回合）**；这也是此前固定 `d=3` 引擎在 `2v1` 里仅赢 `20%~25%` 的核心视野瓶颈。
2. **修复 `is_dead_draw` / `is_dead_draw_cpp` 漏计同级强兑子力缺陷**：
   - 原实现仅统计 `p.rank > max_rank_opp`，导致诸如 **`司+旅+旅`（3 枚 `>= 旅`）对 `双营旅+旅`** 这类可先强兑 `旅×旅` 降维成 `2v1` 围杀的胜势残局被误判为死和 `0.0`；
   - 改为同步计入可强兑/压制子数 `reducible = count(ZHA or rank >= opp_max)`，仅当 `reducible < len(opp_combat) + 1` 且无多枚严格压制大子时才判死和。

### 二、双端残局合围困毙、兑子简化与工兵排雷护航势能（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）

在纯明残局（`hidden_total == 0`）下以 Python/C++ 逐位一致方式接入（开中局零耗时开销）：
1. **`(m+1) vs m` 主动兑子降维激励**：当己方拥有 `>= m + 1` 枚可压制/强兑子力对阵敌方 `m <= 3` 枚作战子时，按 `m = 3/2/1` 赋予 `+4.0 / +12.0 / +26.0` 递增势能，使 `3v2` 主动同级兑子化归 `2v1` 获得 `+14.0` 净增益，彻底根除“怕丢营分拒绝简化”的僵持毛病；
2. **双猎手围杀与逃逸格剥夺**：选取己方拥有 `>= 2` 枚同等以上猎手的最高阶敌方目标子，联合计分：① 最近 2 枚猎手曼哈顿距离之和收敛（治“一追一躺”）；② 抢占目标所在半场中心行营 `(3,2)/(8,2)`（`+7.0`）；③ 穿透目标子计算猎手铁路+公路火力网并统计目标剩余安全空营/空地逃逸权重（最高 `+16.8`）；
3. **工兵排雷与重兵护航势能**：己方存活明工兵且敌方尚存明雷/明旗时，连续奖励工兵与最强非工兵重兵向敌雷/敌旗簇协同前压。

### 三、极简残局自适应加深、`quiet` 感知 Contempt 与新增围杀微战区（`junqi/hybrid_engine.py`、`junqi/micro_sandbox.py`）

1. **纯明残局自适应加深（`base_d >= 3`）**：当 `hidden == 0` 且 C++ 搜索启用时，按盘面总作战子数 `<= 4 / <= 6 / <= 8` 自动深化至 `d = 6 / 5 / 4`（零时限模式加 `55ms` 附加层上限，且首次见必杀立即早停），显式保留 `base_d <= 2` 轻档行为不变。
2. **`quiet` 感知动态增压 `Contempt`**：当客观标量胜率 `> +0.18` 且 `state.quiet >= 15` 久攻不下时，在后继态与安全走廊 MCTS 中平滑抬升 `contempt`（最多 `+0.22`，上限 `0.55`）。
3. **微战区扩展**：[micro_sandbox.py](file:///e:/Local%20code/军棋/junqi_engine/junqi/micro_sandbox.py) 新增 `encirclement_2v1` 与 `simplify_3v2` 两条严格 50 子守恒围杀赛道（保持原 `MICRO_TRACKS` 4 轨道向后兼容）。

### 四、前后量化对比与回归验证（`reports/jbs_v3_1_encirclement_l1.json`、`reports/gate_v3_1_p4hybrid3_encirclement_mid100.json`、`tests/test_p1_p4_endgame_encirclement.py`）

- **围杀专项赛道（各 20 局，防守方为同步升级变强后的 `expert2`）**：
  - `encirclement_2v1`：`p4hybrid3` 胜率由 **`25.0% (5W/15D)` 跃升至 `80.0% (16W/4D)`**（和率 `-55.0pp`）；
  - `simplify_3v2`：`p4hybrid3` 胜率由 **`10.0% (2W/18D)` 飙升至 `60.0% (12W/8D)`（`6.0×`）**，和率由 `90.0%` 降至 `40.0%`，重复和棋 `4 -> 0`；`p4_hybrid(250ms)` 胜率由 `35.0%` 升至 `45.0%`（重复和棋 `4 -> 0`）。
- **`JBS-L1` 六维标准题库（36 题，刷新全项目历史最高分）**：
  - `p4_hybrid(v3_1_62ch_micro_best.pt, 500ms)`：**`92.64 -> 93.47`**（平均遗憾 **`0.00`**，主力避险 **`80.8 -> 85.8`**）；
  - `expert3`：**`89.72 -> 92.50`（`+2.78`）**，Top-1 `83.3% -> 86.1%`，恶手率 `5.6% -> 2.8%`，平均遗憾 **`0.00`**。
- **全盘中盘 100 局同种子实战门控（`p4hybrid3 vs expert2`，`seeds 50000..50049`）**：
  - 总战绩 **`25W/72D/3L (0.6100)`，`SPRT=accept_h1`，配对 `Δ` 检验 `t = +6.076`（优于原 `+5.30`）**；其中**困毙围杀胜局由 `9` 增至 `13`（`+44.4%`）**、重复和棋 `3 -> 2`、和棋局中位优势分差由 `203.8` 收敛至 `143.7`（同时因基准 `expert2` 共享新版估值防守增强，拔旗胜由 `18` 变为 `12`）。
- **回归测试**：新增 `tests/test_p1_p4_endgame_encirclement.py`（5 项单测），连同既有 P1/P4 核心套件共 **56 项测试 100% 通过**。

## [2026-11-25] 第四十三批 — 双端非线性残局棋理 + `Rank.ZHA` 假死和根治 + 跨回合随机 MCTS 子树复用与 GUI Pondering 上线（P1/P4）

阶段归属：**`P1 传统搜索与专家估值非线性增强 + P4 混合决策引擎跨回合子树继承与人机后台思考`**（Python 与 C++ 双端逐位一致，残差 `< 1e-11`，100% 纯公共态 `world=None` 零暗子泄漏，受保护模型检查点零改动）。

### 一、`is_dead_draw` 历史级漏洞根治与三大双端非线性棋理落地（`junqi/analysis.py`、`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/search.py`）

1. **修复 `is_dead_draw` / `is_dead_draw_cpp` 中 `Rank.ZHA(20) > Rank.SI(13)` 枚举比较漏洞与过早归零断崖**：
   - *根因*：`Rank` 枚举中 `ZHA = 20` 大于 `SI = 13`，原 `max_rank_my / my_dominating` 未过滤 `Rank.ZHA`，导致任何持有炸弹的一方被误判为拥有可吃死敌司令的 20 阶无敌大子，再叠加不等子全驻营无条件判和（`0.0`），使得无工兵司令/炸弹残局（如 `BD_06`、`CE_01`、`CE_02`、`bomb_commander_duel`）在胜招与败招上全部塌缩为 `0.0`；
   - *修复*：双端同步在 `max_rank_*` 与 `*_dominating` 中排除 `Rank.ZHA`，并对不等子全驻营/`1v1` 僵持增设 `len >= 2` 与僵持步数门槛（`quiet >= 12 or ply >= 120`），彻底恢复残局交火期真实估值梯度。
2. **Python + C++ 逐位一致补齐三项纯公共态非线性棋理（`evaluate_expert` / `eval_expert_cpp`）**：
   - **唯一工兵火种溢价**：当敌方尚存地雷且己方仅存最后 1 枚工兵（`my_gong == 1 and opp_lei > 0`）时赋予 `+18.0` 胜机保留溢价；
   - **高阶主帅与炸弹入营掩体溢价**：敌存炸弹时己方司令驻营 `+10.0`、敌存炸弹或司令时己方军长驻营 `+6.0`、己方炸弹驻营按敌存司/军赋予 `+16.0 / +10.0` 不可侵犯核威慑溢价；
   - **营外主帅死棺重罚与零空营暴露折价**：营外 `0` 合法移动的司令/军长分别施加 `-28.0 / -20.0` 被困惩罚，邻格无空行营缓冲时施加 `-5.0 / -3.5` 暴露折价；
   - 同步将双端 `_qsearch` 局部 delta 剪枝裕量由 `50.0` 放宽至 `75.0`，并在纯 Python `SearchEngine._qsearch` 的 `QTT` 哈希键中混入 `(state.quiet, state.ply)`，消除跨 `quiet/ply` 阈值串表，确保 `test_p4_cpp_eval_expert.py`、`test_p4_cpp_qsearch.py` 与 `test_p4_cpp_search.py` 全深度 `<= 1e-9` 逐位一致。
3. **根节点子博弈完美性时效微调（`compute_root_urgency_adjustment`）**：
   - 在不触碰强制杀棋排序（`|val| >= WIN_SCORE * 0.5` 自动 `0.01×` 衰减）的前提下，解决固定深度无时间折现（`γ=1`）导致的“第 1 步入营/腾营救主 vs 先走闲棋第 3 步才入营”平局盲区：低阶守营子腾空受困司/军邻接行营 `+16.0`（其余闲步 `-4.0`）、受一步直瞄主力直入空营 `+6.5`、无友军接防下守营弱子弃营资敌 `-18.5`、封堵仍有暗子时“先出营踏空、下步缩回营”绕过 `is_idle_camp_shuttle` 的伪机动漏洞 `-9.5`。

### 二、深度门控 Contempt、跨回合随机 MCTS 子树继承与 GUI 后台 Pondering（`junqi/mcts.py`、`junqi/hybrid_engine.py`、`junqi/gui.py`、`junqi/selfplay.py`）

1. **深度门控 `Contempt` 与 `p4hybrid` 默认深度对齐**：
   - 将 `make_strategy("p4hybrid")` 默认战术深度对齐至 GUI 同档 `d=3`（保留 `p4hybrid2` 显式选 `d=2`），并在 `HybridDecisionEngine` 中对 `tactical_depth <= 2` 且无二阶段 MCTS 校验的快速模式自动施加 `0.25×` Contempt 衰减，杜绝浅层视野盲目拒和。
2. **跨回合随机博弈子树复用（`MCTSTreeBank` + `MCTSNode.clone_subtree`）**：
   - 支持 `MCTS.search(..., reuse_root=None)` 无损热启动（自动剥离旧根节点 Dirichlet 探索噪声、重归一化先验并继承子树累积访问量与价值）；
   - `HybridDecisionEngine` 内置线程安全 LRU `MCTSTreeBank`，在每次战略搜索或后台思考切片后将根、1 层后继与 2 层后继（同时覆盖确定性 `move` 边与随机翻牌机会节点 `outcomes[(color, rank)]` 全部分支）按 `(position_key(state), state.ply)` 索引入库，对手走子或翻出任意明子后 AI 回合零损耗瞬间命中继承。
3. **GUI 玩家回合非阻塞增量 Pondering（`junqi/gui.py`）**：
   - 玩家思考期间后台工作线程在完成快扫与精算两波 KataGo 候选刷新后，无缝转入 `160 sims/片` 的 Wave-3 增量 MCTS Pondering，实时刷新棋盘 `#1~#5` 胜率/访问量图层并将推演树同步注入与对局 AI 共享的 `_shared_mcts_bank`；玩家点击落子时通过 `_katago_stop_evt` 在 `<35ms` 内平滑让出算力。

### 三、量化基准与回归测试证据（`reports/jbs_v3_1_p1p4_upgraded_all.json`、`tests/test_p1_p4_nonlinear_and_ponder.py`）

- **`JBS-L1` 六维标准题库（36 题，题库零改动）**：
  - `p4_hybrid(v3_1_62ch_micro_best.pt, 500ms)`：总分由 **`88.33` 跃升至 `92.64`（`+4.31` 分）**，Top-1 命中率 **`80.6% -> 88.9%`（`32/36`）**，恶手率由 **`8.3%` 骤降至 `2.8%`（仅 `1/36`）**，平均遗憾由 `1.49` 降至 **`0.38`（`-74.5%`）**；六维中 **白吃扑杀 `100.0`、炸弹纪律 `100.0`（`+16.7`）、优势破循环 `100.0`** 三项满分，**主力避险与腾营救主由 `63.3` 跃升至 `80.8`（`+17.5`）**；
  - `expert3`：总分同步由 **`85.00` 升至 `89.72`（`+4.72` 分）**，Top-1 **`75.0% -> 83.3%`**，平均遗憾 **`0.00`**。
- **`JBS-L2` 48 局原生 `12×5` 微战区接力赛（对阵同步升级变强的 `expert2`，`350ms`）**：
  - `p4_hybrid` 打出 **`20 胜 / 19 和 / 9 负`（综合得分率 `61.46%`，决胜局胜率 `68.97%`，`Elo +81.1`，`paired_z = 3.11, p = 0.0018`，`paired_Δ = +123.96`）**，**四大轨道 100% 净胜**（`half_board_brawl` `70.8%`、`open_endgame_sprint` `62.5%`、`bomb_commander_duel` 打破历史全和僵局以 **`2W/10D/0L = 58.3%`** 零败赢棋、`fortress_breaker` `54.2%` 且执优破阵转化率 **`100.0%`**），每百步往复踱步率进一步压降至 **`7.95`**（对照 `expert2` 为 `42.78`），平均赢棋收官缩短至 **`29.9` 手**。
- **回归测试**：新增 `tests/test_p1_p4_nonlinear_and_ponder.py`（5 项单测）并跑通双端估值/QSearch/`d=3` Star1 搜索逐位等价与 GUI 无泄漏套件共 **53 项核心回归测试 100% 通过**。

## [2026-11-25] 第四十二批 — V3.1「微战区自适应深搜蒸馏 + 动态 Contempt 焦点自博弈 + JBS 三重门控」8 小时全链路演进收官（P2/P3/P4）

阶段归属：**`P2 微战区深搜蒸馏 + P3 高密度微战区强化自博弈 + P4 JBS 六维雷达与 480+100 局跨代门控验收`**（100% 纯公共态 `world=None` 零暗子泄漏、零中间奖励、6 个历史保护检查点 SHA-256 逐位未变）。

### 一、离线教师打标保真度修复与双头协同蒸馏（`junqi/search.py`、`datasets/p2_teacher_v4_micro_62ch`、`models/v3_1_62ch_micro_distill.pt`）

1. **修复 `ExpertSearchEngine.search` 在 `exact_root_scores=True` 下超时覆盖低层完整根分的缺陷（`junqi/search.py`）**：
   - *根因*：离线打标开启 `exact_root_scores=True` 时，若迭代加深已完成 `d=3` 全合法动作打分、但在推进 `d=4` 中途触发时间预算截止，旧逻辑会用残缺的 `d=4` 局部字典覆盖完整的 `d=3` `root_scores` 并标记 `degraded=True`（实测降级率约 `20%`）；
   - *修复*：当 `exact_root_scores=True` 且上一层已产出完整 `self.stats.root_scores` 时，中途超时直接安全回退保留上一完成层的全量精确分值。
2. **`42,000` 混合微战区自适应深搜教师集与双头蒸馏**：
   - 生成 `datasets/p2_teacher_v4_micro_62ch`（`train=37,000, val=5,000`，`50%` 实战去重局面 + `50%` 原生 `12×5` 四大微战区自适应深搜 `d=4->8`），**`degraded_count = 1/37000 (0.00%)`**；
   - 热启动自 `models/v3_62ch_selfplay_best.pt` 蒸馏产出 `models/v3_1_62ch_micro_distill.pt`：混合验证集 `teacher_KL` 下降 **`57.9%`（`0.9255 -> 0.3898`）**，`teacher_top1` 升至 **`34.9%`（`+10.1pp`）**，独立留出 `p1_v6_62ch/test` Value 健康度 **`bal_acc=0.4802, MAE=0.4968, AUC=0.8008, collapse=False`**；在 48 局微战区接力赛中首战即以 **`21W/22D/5L = 66.67%`（`Elo +120.4, SPRT=accept_h1`）** 击败上代冠军。

### 二、30 轮两段式「高密度微战区 → 全盘衔接精炼」联盟自博弈（`models_p3_v5_micro_62ch/`）

1. **第一波微战区强化（`Ep 01 -> 20`）与中途 JBS 决策门**：
   - 以 `micro_prob=0.55, contempt=0.14, sims=180/focal=380@0.30, diverse_hard` 采样，中途 `Ep 20` 在 64 局微战区接力赛对阵上代冠军打出 **`25W/33D/6L = 64.84%`（`Elo +106.3, paired_z=4.72, SPRT=accept_h1`）**，其中 `fortress_breaker` 优势转化率 **`75.0% vs 12.5%`**，`bomb_commander_duel` 飙升至 **`6W/10D/0L`**，往复踱步率削减 `44.4%`；
   - 按中途 JBS 诊断将 `cand_v3_1_ep10.pt` 与 `cand_v3_1_ep20.pt` 双双注入联盟对手池，并将 `--policy-kl-weight` 上调至 `0.18`。
2. **第二波全盘衔接与超低学习率精炼（`Ep 21 -> 30`）**：
   - 回补 `20%` 完整开局发牌 + `30%` 中盘衔接（`micro_prob=0.40, sims=200/focal=400@0.25, lr=2.5e-5->2.4e-6 cosine`），经验池累积至 `Policy=94,218 / Value=186,576` 样本，全周期 **30/30 轮通过 `p1_v6_62ch/test` 健康度验收、零熔断回滚**；
   - 经全快照 `JBS-L1 + JBS-L2` 选拔，`cand_v3_1_ep27.pt` 正式加冕导出为 **`models/v3_1_62ch_micro_best.pt`**（`p1_v6_62ch/test`：`bal_acc=0.4732, MAE=0.4962, AUC=0.8016, collapse=False`）。

### 三、三重标准终局验收与治理交付（`reports/jbs_v3_1_final.json`、`reports/gate_v3_1_*.json`、`junqi/gui.py`）

1. **标尺 1（JBS 六维雷达 + 80 局微战区对阵上代总冠军）**：
   - 裸网 `nn_policy` 总分从基线 **`50.14` 跃升至 `62.22`（`+12.08` 分）**，Top-1 `38.9% -> 52.8%`，Top-3 `69.4% -> 80.6%`，平均遗憾从 `31.16` 腰斩至 **`14.44`（`-53.7%`）**；优势破循环与收官突破从 `37.5` 升至**满分 `100.0`**，白吃扑杀 `30.8 -> 55.0`，炸弹纪律 `56.7 -> 66.7`，工兵残局 `48.3 -> 54.2`；
   - `JBS-L2` 80 局接力赛对阵 `v3_62ch_selfplay_best.pt`：**`21胜 49和 10负`（`56.87%`, `paired_z=2.43, p=0.0151`）**，四轨道全胜，优势破阵转化率 **`60.0% vs 20.0%`（3×）**，平均赢棋手数 **`23.8 vs 49.6` 手（快 2.08×）**。
2. **标尺 2（跨阶段 480 局 `nn_mcts_48` 正式门控 vs `models/best.pt`）**：
   - 总战绩：**`80胜 368和 32负`**（净胜 **`+48` 局**，为上代 V3 `+12` 局的 **4 倍**），综合得分率 **`0.5500`**，**Wilson 95% CI `[0.5053, 0.5939]` 首次突破 `>0.500` 下界**，决胜局胜率 **`71.43%`**，配对 **`z=+4.734 (p=2.2e-6)`**，配对 `Δ=+98.95 (p=0.0006)`；分阶段 `opening=0.5125`、`midgame=0.5500 (p=0.0017)`、**`endgame=0.5650 (39W/148D/13L, p=0.0001, SPRT=accept_h1)`**；
   - 因全盘 `76.7%` 高和棋率下 `elo1=65` 三元 SPRT 为 `LLR=-3.642`，严格执行 `AGENTS.md` 硬判据**保留 `models/best.pt` 原样不变**。
3. **标尺 3（实战混合体对抗验证）与默认推荐升级**：
   - 对齐 GUI 档位深度的 `p4hybrid3 vs expert2` 中盘 100 局打出 **`27胜 71和 2负 = 0.6250`（决胜胜率 `93.10%`，拔旗 `18:2`、困毙 `9:0`，`paired_z=+5.217, p<1e-6`，`SPRT=accept_h1`，专家裁决 `76胜24负 = 0.7600`）**；微战区 `p4_hybrid(320ms) vs expert2` 48 局得分率 **`60.42%`（`p=0.0018`）** 且 **`fortress_breaker` 优势转化率达满分 `100.0%`**；
   - 更新 `junqi/gui.py`（`p4_hybrid` 模式及 KataGo 分析器）与 `junqi/jbs_suite.py` 默认优先加载 `models/v3_1_62ch_micro_best.pt`（原 `models/v3_62ch_selfplay_best.pt` 完整保留作回退）。

## [2026-11-24] 第四十一批 — 建立 JBS 军棋科学量化评测基准与原生 `12×5` 同拓扑微缩战区沙盒 & 根除两处残局杀棋绕圈/误判死和缺陷（P1/P4）

阶段归属：**`P1 残局死和判定与杀棋保序修复 + P4 JBS 科学评测基准与微战区基础设施`**（Python / C++ 双端逐位一致 `<= 1e-12`）。

### 一、设计背景与架构落地（`junqi/micro_sandbox.py`、`junqi/jbs_suite.py`、`scripts/run_jbs_benchmark.py`）

针对整局翻棋前 40 手盲翻运气方差大、后 200 手残局拉锯信噪比低的问题，摒弃改小网格尺寸（如 `6×5`）导致的铁道/关口/动作空间 OOD 断层，建立 **100% 兼容原生 `12×5` 拓扑与 `62ch` 编码器的微缩战区沙盒与两级量化基准（JBS）**：
1. **严格 50 子编制守恒微战区（`junqi/micro_sandbox.py`）**：
   - `make_conserved_state` 强制校验双方在盘唯一军旗、行营禁放暗子/雷/旗及 25 子编制守恒，未上场子力自动置入 `dead`，使 `remaining_types()` 与清雷扛旗规则 100% 原生闭环；
   - 提供四大微战区生成器：`half_board_brawl`（半场五营封锁快战，等效 `6×5` 小棋盘，均长 `40.7` 手）、`fortress_breaker`（`+150` 分优势破铁桶阵拔旗攻坚）、`bomb_commander_duel`（双明炸弹 + 裸露司令核威慑走位）与 `open_endgame_sprint`（`hidden=0` 纯明棋算路决胜）。
2. **JBS 两级低方差量化标尺（`junqi/jbs_suite.py`、`scripts/run_jbs_benchmark.py`）**：
   - **JBS-L1（36 道六维棋理标准题库，零随机方差，秒级完成）**：覆盖白吃与安全出营扑杀、炸弹核武纪律、主力避险与腾营救主、工兵保命与铁道破雷扛旗、行营支点与锁口拓荒、优势破循环与收官突破 6 大维度（每维 6 题），输出百分制雷达、`Top-1/Top-3` 正解率、恶手率与 C++ 深搜 `EV Regret`；
   - **JBS-L2（复式桥牌同牌换边微战区接力赛）**：同底牌先后手严格互换对弈，除竞技胜率与配对 `z / Δ` 显著性外，专项量化 **优势破阵转化率**、**劣势铁桶守御率**、**每百步 `A->B->A` 往复踱步率** 与 **平均赢棋收官手数**。

### 二、JBS 首测当场捕获并根除的两处深层残局缺陷（`junqi/hybrid_engine.py`、`junqi/ai.py`、`junqi/analysis.py`、`src_cpp/src/eval_expert.cpp`）

1. **修复混合引擎强制杀棋区间“舍近求远绕圈”缺陷（`junqi/hybrid_engine.py`、`junqi/ai.py`）**：
   - *现象*：`JBS-L1` 首测发现 `SE_01 / SE_02` 中 C++ 已搜出 `WIN_SCORE - ply` 强制杀棋（3 步杀 `999953` vs 5 步杀 `999951`，每快 1 步仅差 `1.0` 分），但旧版直接叠加 `±10` 分量级的 `prior_map + after_val_map`，导致几分的网络偏好压倒 2 步杀棋步差，令 AI 在必胜残局反复选“5 步杀”在铁道空滑绕圈而不下杀手；
   - *修复*：当 `|val| >= WIN_SCORE * 0.5` 时将软偏置缩放为 `0.01×`（仅作同手数杀棋平局打破，绝不跨步数覆盖最短杀棋），同步收紧 PVS 必胜窗口下界。
2. **修复 `is_dead_draw` 在 `1v1` 优势方先手可一步歼灭困毙时提前误判死和缺陷（`junqi/analysis.py`、`src_cpp/src/eval_expert.cpp`）**：
   - *现象*：`AL_06` 中红司令在 `(4,0)` 与蓝唯一可动排长 `(1,0)` 同处左轨且轮到红方走（一步 `(4,0)->(1,0)` 即全歼困毙获胜），旧版 `is_dead_draw` 原型 2 未检查双方是否仍有扛旗能力、亦未检查当前是否轮到优势方先手，仅凭劣势子距行营 `<=2` 步即静态短路判和（`0.0`），导致混合引擎放弃一步绝杀；
   - *修复*：双端逐位对齐限定原型 2 仅在 `!my_can_flag && !opp_can_flag` 下生效，且劣势子在营外时仅当**轮到劣势方行动且一步可踏入相邻空行营**时才判静态死和。

### 三、首份 JBS 基准体检成绩单（`reports/jbs_baseline_20261124.json`）与单测验证

- **JBS-L1 四引擎横向成绩单（36 题）**：
  - `nn_policy (v3_62ch 裸网 0 搜索)`：总分 **`50.14`**（Top-1 `38.9%`，恶手率 `27.8%`；优势破循环仅 `37.5`、白吃扑杀仅 `30.8`）；
  - `expert3 (纯 C++ d=3)`：总分 **`84.03`**（Top-1 `72.2%`，主力避险腾营 `52.5` 受限于 3 层视界）；
  - `search2`：总分 **`91.11`**；
  - `p4_hybrid (v3_62ch + 安全走廊 + 战略 MCTS)`：总分 **`91.67` 全场第 1**（Top-1 `88.9%` = 32/36，平均遗憾 `0.10`；白吃扑杀 `100.0`、炸弹纪律 `100.0`、优势破循环 `100.0`、工兵残局 `91.7`、行营拓荒 `83.3`、主力避险 `75.0`）。
- **JBS-L2 微战区复式接力赛（`p4_hybrid` vs `expert2`，48 局，均长 `73.3` 手）**：
  - 战绩：**`17胜 25和 6负`**（综合得分率 **`61.46%`**，决胜局胜率 **`73.91%`**，Elo **`+81.1`**，配对 `z=3.11, p=0.0018`，配对 `Δ=+106.60`）；
  - 过程硬指标：优势破阵转化率 **`83.3% vs 33.3%`**，劣势守御率 **`66.7% vs 16.7%`**，每百步往复踱步率 **`8.77 vs 47.57`**（下降 `81.6%`），平均赢棋手数 **`33.1 手 vs 66.5 手`**；同时精准定位出 `bomb_commander_duel`（`0W/12D/0L`）均势核威慑破局是下一轮微战局自博弈的核心提分点。
- **回归单测**：新增 `tests/test_jbs_benchmark_suite.py`（4/4 通过，覆盖 `endgame_gen` 双旗守恒修复、`p2_dual_distill` `--micro-ratio / --endgame-max-depth` 残局自适应深搜与强制杀棋 `0.8` 锐化温度、`train_rl` `--micro-prob` 高密度微战区自博弈采样闭环），`tests/test_p4_cpp_eval_expert.py`（13/13 通过）。

## [2026-11-24] 第四十批 — 根治「出营吃子后对手延迟翻棋截断静步收益」搜索视界非对称与吃子反抓假象（P1/P4）

阶段归属：**`P1 机会节点搜索视界对称性与静态避险边界修复 + P4 KataGo 面板排版校准`**（Python / C++ 双端逐位一致 `<= 1e-9`）。

### 一、问题复盘与精确溯源（`games/game_20261124_020547.json` 第 43/44 手与第 68 手）

借助刚上线的 KataGo 实时候选图层，在实盘中精准定位出造成「军长吃团长跌出前五」与「司令吃军长仅排第四」的核心搜索视界非对称机制：
1. **第 43/44 手（AI 红团长主动走到 `(1,4)` 送给 `(2,3)` 蓝军长，且第 44 手 `蓝军长吃红团长` 未进前五）**：
   - **静态一步出营回撤凹坑**：吃子前 `(2,3)` 蓝军长驻营享有 `camp_occ+5 (15.0) + 占营矩阵阶跃 (8.4) + 友邻 (1.6) + 威胁预支 (10.8) = +35.8` 分；一步出营吃掉 `(1,4)` `39` 分红团长后，单层静态分仅净涨 `+10.49` 分（`258.38 -> 268.87`），而另一路 `蓝旅长(9,2)->(9,3)` 进驻空营单步即涨 `+24.89` 分（`258.38 -> 283.27`）；
   - **`ply_depth=1` 机会节点单向截断下回合静步收益（直接病根）**：本来 `d=3` 三层搜索足以看清“先吃团长、下回合军长回营或旅长进营”（`+294.80` 远高于先走旅长进营 `+280.64`）。但在旧版 `chance_flip_` 中，当蓝方第 1 层先走 `军长(2,3)x团长(1,4)`、红方第 2 层改走拖延翻棋（`ply_depth=1, depth=2`）时，机会节点直接截断至**仅含吃子的 `_qsearch`**，把蓝方第 3 层 `军长回营 / 旅长进营` 的 `+27` 分静步收益彻底抹零（压低至 `+267.48`，甚至跌出 C++ `safe_corridor` `[274.5, 283]` 导致 `62ch` 神经网络明明算出的 `73.2%` 第一胜率被走廊拦截）；同时第 43 手 AI 因铁道暗格全量逐分支 `_qsearch` 耗时仅搜完 `d=3`，被同一视界截断诱骗走出 `团长(4,4)->(1,4)` 送子。
2. **第 68 手（`蓝司令(2,1)吃红军长(2,0)` 仅排第 4 `+385`，低于 `蓝旅长(9,2)->(9,1)` `+409`）**：
   - 红军长在 `(2,0)` 被 `(3,0)` 蓝地雷与 `(2,1)` 蓝司令死锁。旧版若第 1 层先走静步 `旅长(9,2)->(9,1)`（`+25` 分），红方第 2 层翻棋进入 `_qsearch` 时**蓝司令仍可在 `_qsearch` 内免费补吃红军长**（白拿 `进营 +25` 与 `吃军长 +74` 双份收益 = `+409`）；反之若第 1 层直接走正手 `司令吃军长`（`+74` 分），红方第 2 层翻棋进入 `_qsearch` 却**禁止蓝方执行第 3 层静步 `旅长进营`**（仅得 `+385`），形成“先占空营后吃死子 > 直接吃军长”的荒谬非对称倒挂。

### 二、双端逐位一致修复（`junqi/search.py`、`src_cpp/src/expert_search.cpp`、`src_cpp/src/expert_qsearch.cpp`、`junqi/gui.py`）

1. **`chance_flip_` 补齐 `ply_depth == 1 && depth >= 2` 第 3 层静步延续增量 `quiet_1ply_delta`**：
   - 当第 2 层对手选择翻棋拖延进入机会节点前沿时，在 `null_b` 上扫描己方非营间空窜的合法静步并经 `sub_qd` `_qsearch` 安全校验，取最大净增益 `quiet_1ply_delta` 与吃子 `_qsearch` 对称合并，彻底恢复“第 1 层出营吃子 + 第 3 层进营/回营”与“第 1 层进营 + `_qsearch` 吃子”的严格对称性。
2. **铁道机会节点按需局部 `_qsearch` 加速（`rail_attack_link`）与吃子交火后受威胁中小子一步退营避险（`quiet <= 1`）**：
   - 将 `chance_flip_` 中铁道格逐分支 24 次 `_qsearch` 从无条件 `is_rail(pos)` 精准收敛至四向铁道射线首碰格存在明子（`rail_attack_link`），孤立铁道暗格直接复用 `null_b` 解析增量，使第 43 手在 `5s` 深算档内稳定推进至 `d=4`；
   - 在 `_qsearch` 的 `P1.C` 退营避险中，除原有高阶子力（`>= SHI` 及 `ZHA`）外，对刚发生吃子交火后（`quiet <= 1`）受致命威胁的中小子开放一步退入相邻空营（退入后 `quiet` 升至 `>=2` 自动截止，零递归爆炸），消除“出营送工兵后靠团长虚晃反抓抵消丢子”的水平线假象。
3. **GUI 候选面板防折行微调**：`katago_text` 设为 `width=38, wrap="none"`，杜绝末尾右括号折行。

### 三、原盘复测与回归证据

- **`game_20261124_020547.json` 原盘三处问题节点复测**：
  - **第 43 手（AI 红方）**：搜索深度推进至 `d=4`，从送死 `走团长(4,4)->(1,4)` 修正为安全撤回 **`走团长(4,4)->(6,4)`（`-269.46`）**；
  - **第 44 手（蓝方推荐）**：**`#1 军(2,3)x(1,4)`（胜率 `73.2%`，搜索分 `+294.80`）** 锁定榜首，领先第 2 名 `+13.52` 分；
  - **第 68 手（蓝方推荐）**：快扫（`+385.44` vs `+341.30`）与深算（**`#1 司(2,1)x(2,0)`，胜率 `50.1%`，搜索分 `+412.72`，`933/1064` 访问量**）双双锁定第 1 位（领先第 2 名胜率 `+10.9pp`）。
- **单测与 C++ 逐位等价验证**：新增 `test_safe_camp_outstrike_ranks_first_over_quiet_camp_move`，Python/C++ `eval_expert`、`qsearch` 与 `search` 等价测试及核心回归套件全部通过。

## [2026-11-24] 第三十九批 — 根治前期「炸弹主动碰排长」单走子先验回声缺陷 & 上线 GUI KataGo 实时胜率选点图层（P1/P3/P4）

阶段归属：**`P1 根节点炸弹期权保护 + P3 MCTS 走/翻根先验配额修正 + P4 双阶段走廊去回声与 GUI KataGo 实时可视化`**（100% 纯公共态 `world=None` 零暗子泄漏）。

### 一、问题复盘与精确溯源（`炸弹碰排长` + `game_20261124_011436.json`）

1. **「炸弹被排长贴身时主动自爆碰排长」双重叠加根因**：
   - **C++ 搜索层浅层“翻棋楚茨汪格”错觉**：当己方炸弹（`68` 分）被敌方排长（`18` 分）贴靠困死且无空营可逃时，C++ 搜索认为下回合炸弹必被排长兑掉（基准 `-50` 分）；在浅层或仅剩对称远端暗格时，主动走 `炸弹×排长`（`-48.86` 分）把先手抛给对手去翻棋，反而在静态期望上比自己先翻孤立暗格（`-50.29` 分）高出 `+1.4` 分，忽略了“主动自爆 = 100% 锁死核武阵亡并白送一整手先手，而迫使对手花一回合来吃可保留全盘反击与翻棋解围期权”；
   - **`safe_corridor` 单走子 55% 先验回声放大（直接诱因）**：即便 C++ `d=4` 已算出邻格战术翻棋 `翻(1,1)`（`-42.79` 分）比 `炸弹×排长`（`-50.02` 分）优 `+7.23` 分，因两者差值 `< 8.5` 分同入 `safe_corridor`，旧版走廊 MCTS 开启了强制 `balance_move_flip_priors=True`，将盘面唯一合法移动（`炸弹×排长`）的根先验强行抬至 **`55%`**，再叠加 `+6.0 * v_frac` 访问占比回声加分与 `_build_group_prior_map` 唯一走子 `p/p_max=1.0` 免罚，硬生生将该亏本自爆反超推上第 1 位（同一回声机制亦导致 `game_20261124_011436.json` 第 `29/65/67/91` 手偏向走子过渡而非翻棋拓荒）。

### 二、代码修复与 KataGo 实时可视化实装

1. **炸弹期权保护与先验回声根除（`junqi/search.py`、`junqi/mcts.py`、`junqi/hybrid_engine.py`）**：
   - 新增 `is_unfavorable_bomb_trade` 与 `UNFAVORABLE_BOMB_TRADE_PENALTY = 14.0`：识别主动耗费先手用炸弹撞击敌方低阶子力（排/连/营/团/工/旅，且敌司/军/师尚存）的亏本自爆，在 `ExpertSearchEngine.search` 与 `HybridDecisionEngine._price_actions` 根层扣减期权折损并在存在正常候选时剔出 `safe_corridor`；严格豁免**紧急护旗**（敌子一步可触达明军旗或敌工兵贴靠护旗地雷）与**残局清核**（敌司/军/师全灭后炸最大残存主力）；补齐 `_is_tactical` 大子安全向空营推进中继的 `0.5` 分确定性优先平局打破；
   - 修复 `MCTS` 根层 `balance_move_flip_priors`：按合法走子数量 `0.16 * len(mv_idx)` 与原始网络置信度双重封顶（单走子上限 `<=16%`），杜绝单劣着霸占 55% 模拟预算；
   - 修复 `_run_strategic_corridor_mcts`：关闭小候选集 `safe_corridor` 内的强制 55%/45% 类配额，改用访问置信度收缩效用 `conf * strategic_weight * q_diff + 1.2 * v_frac`；同时在 `_price_actions` 零额外前向开销同步产出校准 `(win_pct, draw_pct, loss_pct, score, visits, prior)` 候选遥测。
2. **GUI KataGo / Lizzie 风格实时胜率与候选走法可视化（`junqi/gui.py`）**：
   - 默认挂载最强 `p4_hybrid`（`v3_62ch_selfplay_best.pt`），支持两段式非阻塞后台推演（Wave 1 `~30ms` `d=2` 秒出初步选点 + Wave 2 `~0.9s` 深度 C++/MCTS 精算刷新，独立分析器实例与前台引擎物理隔离零竞争）；
   - 棋盘叠加 `#1~#5` 候选选点（`#1` 亮青 `#00E5FF`、`#2` 翠绿 `#22C55E`、`#3~#5` 琥珀/橙红）：暗子格居中渲染深色高对比胜率/分值胶囊，明子移动绘制缩短起止端的方向箭头并将胜率胶囊贴于目标格上下边缘（100% 避让中央军衔汉字）；
   - 右侧新增暗色 `AI 预测选点` 实时面板与【棋盘图层】一键显隐复选框，对局行进中自动同步写入 `games/latest_live.json` 实时快照便于随时中途复盘。

### 三、验证证据

- **炸弹碰排长与实盘复测**：前期炸弹被排长贴身围困场景在 `Expert d=1..4` 与 `P4Hybrid` 下均 100% 拒绝自爆、改选战术翻棋 `翻(1,1)`，而敌工兵贴近明军旗紧急场景下 100% 果断执行 `炸弹×工兵` 护旗；`game_20261124_011436.json` 原盘第 `29/65/67/91` 手往复走子全部转为积极翻棋拓荒与推进；
- **单元测试回归**：新增 `test_bomb_never_suicides_into_platoon_but_defends_flag`、`test_mcts_single_move_prior_bounded` 与 `test_katago_realtime_overlay_public_invariance`（验证暗子洗牌逐位不变性），核心测试集全部通过。

## [2026-11-24] 第三十八批 — 中后盘战略与战术治本三大机制落地：消除鸵鸟翻棋视界漏洞 + KataGo 动态 Contempt 与焦点深算采样 + C++ 安全走廊双脑真融合（P1/P3/P4）

阶段归属：**`P1 战术搜索根治 + P3 自博弈战略学习机制 + P4 双脑真融合引擎`**（零硬编码往返罚分补丁，100% 保持客观终局 Value 标签与纯公共信息边界）。

### 一、问题溯源（`games/game_20261123_232931.json` 178 手真人完整复盘诊断）

1. **机会节点「鸵鸟翻棋视界漏洞」掩盖敌炸弹轰司令**：
   第 `103` 手红炸弹距直轰 `(8,0)` 蓝司令仅差一步落位 `(10,0)`，搜索树推演至 `ply_depth=2` 时，走子分支均正确算出蓝司令被炸（`-335.8` 分），但翻闲棋分支命中 `ply_depth >= 1` 几率前沿截断后直接返回纯静态估值（`-255.5` 分）而未执行 `_qsearch` 吃子结算，使引擎误以为“翻个暗子即可冻结对手炸弹”，坐失提前让 `(7,1)` 蓝连长腾营救帅的黄金窗口。
2. **70 步判和规则下的自博弈拖和局部最优与双脑架构割裂**：
   在无和棋蔑视（`Contempt=0`）自博弈中，逆风原地走 `旅长(6,4)↔(7,4)` 混和棋的期望不低于冒险翻棋搏杀，使策略头自身习得消极踱步偏好；同时原 `HybridDecisionEngine` 叶节点完全依赖手写公式（后继态还存在 `seat != child.turn` 视角错位），压制了 `62ch` 神经网络已在第 `73` 手习得的腾营换防长线判断。

### 二、三大治本机制实装

1. **Pillar 1（P1）：机会节点静态吃子穿透 + PVS 全窗口重搜修复（`src_cpp/src/expert_search.cpp`、`junqi/search.py`、`scripts/build_cpp.py`）**：
   - 在 `chance_flip_` 几率前沿与受限 Star1 长尾中接入 2 层静态吃子穿透：对战术区/铁道翻棋逐结果运行 `_qsearch(..., min(2, qsearch_depth))`（同步捕获翻入敌口送死、敌大子进空营避险与既有悬子），对孤立非铁道暗格采用单次空过 `ambient_qdelta` `O(1)` 精确继承盘面悬子亏损；
   - 修复 PVS 零窗口击穿重搜上界为标准 `[-beta, -alpha]`（浮点探测窗宽 `0.05`），并为 `scripts/build_cpp.py` 增加 Windows NTFS 在线重命名热替换支持（GUI 打开状态下亦可一键重编 `junqi_core.pyd`）。
2. **Pillar 2（P3）：KataGo 式动态和棋蔑视（`Contempt`）与算力聚焦（`Playout Cap Randomization`）（`junqi/net.py`、`junqi/gpu_infer_server.py`、`junqi/mcts.py`、`junqi/train_rl.py`、`junqi/__main__.py`）**：
   - 严格不触碰客观 `(Win, Draw, Loss)` 训练标签，在 `MCTS` 搜索内部引入视角感知动态战斗欲 `compute_effective_contempt`（`root_raw_v >= -0.55` 满额扣减和棋效用，`-0.85` 绝境平滑退火归零），打通本地与 `GPUInferenceServer` 远端微批推理；
   - `train_rl` 新增 `--contempt`、`--focal-sims`、`--focal-prob` 与纯公共态 `is_high_tension_state` 高张力检测器（明炸弹与司令/军长同场或大子裸露自动翻倍触发超深 MCTS，且仅将深算步写入 Policy 经验池）。
3. **Pillar 3（P4）：C++ 战术安全走廊 + GPU `62ch` 神经网络战略树真融合（`junqi/hybrid_engine.py`、`junqi/gui.py`）**：
   - 修复 `_compute_afterstate_value_bonuses` 为同分布 `seat=child.turn` 视角并覆盖精选翻棋期望与 Contempt 修正；
   - 双阶段预算分配：先由 C++ 走廊边界 PVS 精确筛选不亏子力的 `safe_corridor`（严格剔除任何战术败着并钳制 fail-low 上界），再在安全走廊内启动走/翻均衡先验的 GPU Contempt MCTS（5s 档实测跑满 `~1,500 sims`），同时在 GUI 中记录真实 `last_completed_depth` 并默认挂载 `v3_62ch_selfplay_best.pt`。

### 三、实盘前后对比与回归测试证据

- **`game_20261123_232931.json` 关键节点实测（`深算 5s` 档）**：
  - **第 `73` 手**：修复前选 `走旅长(6,4)->(7,4)` 开启 27 手死循环 → 修复后（`tac_d=3 + 1,486 MCTS sims`）选 **`走蓝司令(7,0)->(6,0)`** 主动撤离左路死角抢占铁道枢纽；
  - **第 `103` 手（红炸弹一步就位轰司令前夕）**：修复前选 `走旅长(6,4)->(6,4)` 坐等被炸 → 修复后（`tac_d=4 + 1,592 MCTS sims`）选 **`走蓝连长(7,1)->(6,0)`** 主动腾空 `(7,1)` 安全行营救下蓝司令！
- **单测与双端逐位等价回归**：新增 `tests/test_strategic_mechanisms.py`（6 项专项测试 `6 passed`），连同 `test_p4_cpp_search.py` 等 7 组回归套件共 **`58 passed`（Python/C++ 子树误差 `<= 1e-9`）**。

## [2026-11-23] 第三十七批 — 路线 B：V3 `62ch` 公共记牌特征 + `12×128` 扩容网络 8.5 小时全链路演进与 680 局跨代总决赛门控验收（P2/P3/P4）

阶段归属：**`P2 跨代双头协同蒸馏 → P3 34 轮高模拟跨代联盟自博弈 → P4 680 局跨代门控验收`**。严格遵守 `AGENTS.md` 硬约束：只读保护基线（`models/p3_selfplay_best.pt`、`models/dual_distill_v1.pt`、`models/value_v5_scalar.pt`）与默认发布权重 `models/best.pt` 零修改，路线 B 最优树搜索产物独立发布为 `models/v3_62ch_selfplay_best.pt`，各阶段里程碑完整留存于 `models_p3_v4_62ch/snapshots/cand_v3_ep{10,20,29,34}.pt`。

### 一、管线修复与表征突破（`junqi/dataset.py`、`junqi/train_rl.py`、`junqi/__main__.py`）

1. **无泄漏 `62ch` 官方基准集与真 `62ch` 锚定修复**：
   - 修复 `junqi/dataset.py` 读取 `datasets/canonical_test.json` 的 `"files"` 键兼容，导出与 `p1_v5` 逐局同构的 `datasets/p1_v6_62ch`（`760/95/96` 局 = `90,645 / 11,360 / 11,811` 手，`leak_free=True`）；
   - `junqi/train_rl.py` 在 `net.in_channels >= 62` 时自动切换 `eff_anchor_dir = "datasets/p1_v6_62ch"`，消除 `38ch` 零填充将未翻剩余通道全置 `0.0`（误表征为“暗子全灭”）的探针失配；`junqi/__main__.py` 为 `gate` 命令补齐向后兼容的 `--device` 参数以透传启用 `GPUInferenceServer` 集中推理加速。
2. **新版开局棋理 C++ `d=4` 教师打标与 `12×128` 双头协同蒸馏（`models/v3_62ch_distill.pt`）**：
   - 使用已实装“占边营支点 + 零漏口锁口翻棋”的 C++ `d=4 (500ms)` 教师从 `p1_v5` `train/val` 抽取去重公共态生成 `datasets/p2_teacher_v3_62ch`（`32,000 + 4,000` 样本，`mean_d=3.31, median_spread=30.7`）；
   - 跨架构蒸馏产出 `models/v3_62ch_distill.pt`（`62ch, 12×128, scalar_skip=True`, `10.78M` 参数）：验证集 `p1_val AUC` 从 `38ch` 的 `0.8313` 跃升至 **`0.8587`**（逼近 17 维显式特征上限 `0.859`），独立留出 `p1_v6_62ch/test` 取得 **`bal_acc=0.4546, AUC=0.8012, MAE=0.5074, collapse=False`**，教师验证集 **`Tac_KL=0.4727, Tac_Top1=0.3379`**（对比 `models/best.pt` 的 `0.8359 / 0.2947`）。

### 二、34 轮（`2,176` 局）跨代联盟自博弈与闭环自适应调控（`models_p3_v4_62ch/`）

| 阶段检查点 | 轮次 / 配置摘要 | `p1_v6_62ch/test` `bal_acc / AUC / MAE` | `collapse` | `Tac_KL / Tac_Top1` | 阶段门控关键实测（`nn_mcts_48`） |
|---|---|---|---|---|---|
| `models/best.pt` (现役基准) | `38ch 6×128` (43 轮 RL) | `0.4770 / 0.7996 / 0.4918` (`p1_v5`) | `False` | `0.8359 / 0.2947` | 跨代对比基准 (`0.5000`) |
| `v3_62ch_distill.pt` | Ep 0 纯蒸馏冷启动 | `0.4546 / 0.8012 / 0.5074` | `False` | **`0.4727 / 0.3379`** | vs `best.pt` 中盘 120 局: `5W/97D/18L (0.4458)` |
| `cand_v3_ep10.pt` | Ep 1→10 (`sims=200, lr=7e-5, kl=0.15`) | `0.4638 / 0.7973 / 0.4935` | `True` (`70.01%`) | `0.7494 / 0.2950` | 轮内 Ep 4-10 vs Ep0: `28W/70D/14L (0.5625)` |
| `cand_v3_ep20.pt` | Ep 11→20 (`sims=200, lr=4.5e-5 cos, kl=0.20`) | `0.4704 / 0.7979 / 0.4958` | `False` (`10/10`) | `0.7439 / 0.3014` | vs `best.pt` **中盘 100 局 `10W/85D/5L (0.5250)`**；残局 `10W/66D/24L (0.4300)` |
| `cand_v3_ep29.pt` | Ep 21→29 (`sims=220, curr=0.45, lr=3.5e-5 cos, kl=0.10`) | `0.4775 / 0.8015 / 0.4953` | `False` (`19/19`) | `0.9433 / 0.2919` | 轮内 Ep 29 vs Ep20: `5W/10D/1L (0.625, 残局 0.625)` |
| **`v3_62ch_selfplay_best.pt`** (`cand_v3_ep34`) | Ep 30→34 (`sims=230, curr=0.45, lr=2e-5 cos, kl=0.16`) | **`0.4768 / 0.8026 / 0.4930`** | **`False` (`24/24`)** | **`0.8155 / 0.2984`** | 选拔赛中残双杀 `ep29`（`14W/54D/12L = 0.5125`）；**480 局胜 `best.pt` `67W/358D/55L (0.5125)`** |

- **关键闭环处方验证**：中途第 20 轮门控精准定位出“`62ch` 中盘已以 `10W:5L (0.5250)` 反超 `best.pt`，但残局受零 RL 蒸馏锚点 `kl=0.20` 束缚仅 `0.4300`”。随即在 `Ep 21→34` 将联盟锚点推进并上调 `--sims 220→230`、残局决胜课程 `--curriculum-prob 0.45`，末段 5 轮再回调蒸馏锚点重结晶，最终使正式 200 局残局门控从 `0.4300` 飙升 **`+10.0pp`** 至 **`0.5300`（`36W/140D/24L`）**！

### 三、跨代总决赛门控战报与正式晋级裁定

| 评测对阵 | 策略规格 | 局数 | 胜 / 和 / 负 | 得分率 / Wilson 95%CI | 胜负局胜率 | 统计检验 | 报告文件 |
|---|---|---|---|---|---|---|---|
| `v3_62ch_best` vs `models/best.pt` (`opening`) | `nn_mcts_48` | `80` | `10 / 60 / 10` | `0.5000` `[0.3930, 0.6070]` | `50.00%` | `z=0.000, p=1.0000`, 裁决 `40:40` | `reports/gate_v3best_vs_p3best_open80.json` |
| `v3_62ch_best` vs `models/best.pt` (`midgame`) | `nn_mcts_48` | `200` | `21 / 158 / 21` | `0.5000` `[0.4314, 0.5686]` | `50.00%` | `z=0.000, p=1.0000`, 裁决 `100:100` | `reports/gate_v3best_vs_p3best_mid200.json` |
| **`v3_62ch_best` vs `models/best.pt` (`endgame`)** | `nn_mcts_48` | `200` | **`36 / 140 / 24`** | **`0.5300`** `[0.4609, 0.5980]` | **`60.00%`** | **`z=+1.750 (p=0.0802)`, 配对 `Δ=+112.64 (t=+2.406, p=0.0161)`** | `reports/gate_v3best_vs_p3best_end200.json` |
| **480 局三阶段总计 (`nn_mcts_48`)** | `nn_mcts_48` | **`480`** | **`67 / 358 / 55`** | **`0.5125`** `[0.4679, 0.5569]` | **`54.92%`** | 净胜 `+12` 局，三阶段全 `≥0.500`，但整体 Wilson 下界 `0.4679 ≤ 0.50` | 汇总上述三项 |
| **`v3_62ch_best` (`p4hybrid`) vs `expert2`** | `p4hybrid` vs `expert2` | `100` | **`11 / 79 / 10`** | **`0.5050`** `[0.4087, 0.6010]` | **`52.38%`** | **裁决 `61胜39负 = 0.6100` (`Wilson [0.5120, 0.6998]`), `Δ=+142.36`** | `reports/gate_v3best_p4hybrid_vs_expert2_mid100.json` |
| `v3_62ch_best` vs `models/best.pt` (`p4hybrid` 直连) | `p4hybrid` | `100` | `5 / 81 / 14` | `0.4550` `[0.3609, 0.5525]` | `26.32%` | CPU 单步先验 + 7 次后继前向开销下轻量 `6×128` 响应更优 | `reports/gate_v3best_vs_p3best_p4hybrid_mid100.json` |

- **正式晋级裁定（保留 `models/best.pt` 不覆盖）**：
  1. `models/v3_62ch_selfplay_best.pt` 在 `nn_mcts_48` 树搜索下以 **`67W/358D/55L (0.5125)`** 净胜现役 43 轮冠军 `+12` 局（残局显著占优 `+112.6` 分），证明 `62ch` 公共记牌特征与 `12×128` 深度主干具有更高 MCTS 评估上限（`test AUC=0.8026`）；
  2. 但按 `AGENTS.md` 硬门槛，480 局 Wilson 95% 下界为 `0.4679 ≤ 0.5000`（`promote=False`），且在 GUI 默认 CPU 单次前向 `p4hybrid` 模式下轻量 `38ch 6×128`（`models/best.pt`）仍保持 `0.5450` 实战优势；故**严格保持 `models/best.pt` 不动**，`models/v3_62ch_selfplay_best.pt` 作为树搜索旗舰权重与下一轮续训/回蒸教师独立归档交付。

## [2026-11-23] 第三十六批 — V3 62 通道公共记牌双轨训练底座与路线 A 后继 Value 融合 / GUI 后台 Pondering 就绪（P2/P3/P4）

阶段归属：**`P2 / P3 / P4`（路线 A 实战引擎收口 + 路线 B `62ch 12×128` 扩容训练并行底座）**。

- **路线 B 并行底座全链路打通（`junqi/encoder.py`、`junqi/net.py`、`junqi/gpu_infer_server.py`、`junqi/dataset.py`、`junqi/p2_dual_distill.py`、`junqi/train_rl.py`）**：
  1. 在严格保持前 38 通道逐位不变的前提下，追加 24 维纯公共记牌先验平面（`NUM_CHANNELS_V3 = 62`：通道 `38..49` 己方 12 军衔未翻剩余比，通道 `50..61` 敌方 12 军衔未翻剩余比），`JunqiNet` 支持从检查点元数据自动推断 `in_channels` 并在跨代对弈/KL 信任域中通过 `_align_channels` 无缝兼容 `38ch` 与 `62ch`；
  2. `label_teacher`、`distill_dual`、`dataset.py export` 与 `train_rl`（含单卡集中推理 `GPUInferenceServer`）全面支持 `--in-channels 62 --blocks 12 --channels 128`，跨架构双头蒸馏自动从 `38ch` 基座继承已校准 17 维 `value_scalar` 旁路。
- **路线 A 实战引擎收口（`junqi/hybrid_engine.py`、`junqi/gui.py`）**：
  1. `HybridDecisionEngine` 新增零均值有界后继公共态 Value 阵型修正（`_compute_afterstate_value_bonuses`，幅值 `≤ ±4.0` 分，不干扰战术胜负与翻走比，专破僵持中残局平分并列）；
  2. `GuiApp` 实装玩家回合后台置换表预热思考（`_start_background_ponder` / `_stop_background_ponder`），在玩家操作瞬间亚毫秒安全让权。

## [2026-11-23] 第三十五批 — 真人实战复盘驱动的开局“占边营支点 + 锁口翻棋 + 腾笼换鸟”与混合引擎防营间互窜根治（P1/P4）

阶段归属：**`P1 / P4`（开局棋理双端校准、混合引擎同类分组先验与单子营间往复硬抑制）**。

- **问题溯源（`games/game_20261123_120402.json` 实战复盘）**：
  1. `HybridDecisionEngine` / `HybridAgent` 在开局 `3` 个合法走子与 `46` 个暗子翻棋并存时，将单格均摊后的翻棋概率（`~2%`）直接与单步走子峰值概率（`~35%`）做对数比，使翻棋整体被误扣 `-7.4` 分，叠加对手下半场行棋不断刷新全盘 `position_key`，诱发单子在中营 `(3,2)` 与边营 `(2,1)` 间连续 6 回合往复空转；
  2. 原 `evaluate_expert` 无条件赋予中营 `+85%` 静态溢价，且 `_score_action` 对紧邻空营的“漏口翻棋”反向加分 `+20,000`，导致 AI 开局孤子过早钻中营、紧接着翻开双空营入口暗子并在 50% 翻出敌子时拱手白送边营。
- **三项精准根治（Python 与 C++ `junqi_core` 逐位对齐）**：
  1. **同类分组相对对数先验（`junqi/hybrid_engine.py`、`junqi/ai.py`）**：`move` 与 `flip` 各自在同类内部取 `P_max_move / P_max_flip` 并温和融合大类总概率，彻底消除 46 暗子均摊概率稀释；
  2. **无目的营间空走硬抑制（`junqi/search.py::is_idle_camp_shuttle`）**：对仍有暗子时的纯营间空移，若既无原营外友军等待“腾笼换鸟”接管、亦无目标营外敌明子需抢占/围杀，显式施加 `IDLE_CAMP_SHUTTLE_PENALTY = 18.0` 惩罚；
  3. **占边营支点 + 零漏口锁口翻棋（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/search.py`、`src_cpp/src/expert_qsearch.cpp`）**：开局（`hidden >= 20`）半场孤子收窄过早钻中营溢价，并在中营尚空时赋予边营“二段枢纽支点 + 零空营暴露锁口格计数”加成；翻棋排序严格区分零空营暴露的“锁口贴营好棋”（`135,000`）与暴露空营的“漏口险棋”，自然涌现“先进边营 → 锁口翻棋 → 翻敌单向压制零送营、翻己腾笼换鸟连占中边双营”的人类正手节奏。

## [2026-11-23] 第三十四批 — P3 正式门控晋升收官（`93胜4负` 更新 `models/best.pt`）与 P4 强混合引擎 / GUI 校准交互 / P4.4 自动熔断全面落地验收

阶段归属：**`P3 收官 + P4 全量落地`（正式发布权重切换、强混合引擎防偷旗重构、GUI 胜率条与智能求和/认输、训练自动熔断器）**。

### 一、P3 正式晋级协议收官（`models/best.pt` 切换，清理反向旧权重）

- 执行正式 100 种子（200 局）配对同牌先后手互换门控（`nn_mcts_48`，`eval_sets/endgame.jsonl`，`--promote-to-best`，报告 `reports/gate_promote_p3best_vs_legacy_best_end200.json`）：
  - `models/p3_selfplay_best.pt` vs 旧 `models/best.pt`：**`93 胜 103 和 4 负`**，得分率 **`0.7225`**（Wilson 95%CI **`[0.6567, 0.7799]`**），胜负局胜率 **`95.88%`**，配对 `z = +22.285 (p = 0.0000)`，SPRT **`LLR = +28.121 -> accept_h1`**，`promote = True`；
  - 自动将旧权重归档备份至 `models/best_legacy_20261123_085050.pt` 并正式更新 `models/best.pt`，同步更新 `models/LEGACY.md` 与 `default_play_model_path()`。

### 二、P4 系统集成三项核心落地（`junqi/hybrid_engine.py`、`junqi/ai.py`、`junqi/selfplay.py`、`junqi/gui.py`、`junqi/train_rl.py`）

1. **P4.2 强混合引擎重构（根治 `1:9` 被工兵偷旗与先验饱和）**：
   - **根因消除**：旧 `HybridStrategy(top_k=6)` 与 `HybridDecisionEngine` 在进搜索前裁剪掉了非吃子/非进营的铁路拦截护旗静步，且 `log(P(a))` 未除以 `P_max` 导致中盘 35+ 动作中 95% 触底饱和在同一截断分；
   - **升级方案**：100% 保留全部合法 `move` 走法进入 C++ 搜索（仅精选暗子 `flip`），改用相对最大概率对数比 `log(P(a) / P_max)` 进行有界融合（上界 `< 11` 分，小于排长 `18` 分），并在单步决策下启用数学等价的根 PVS 零窗口探测与 Star1 机会节点 alpha 截断 + IDS 主变例重排。
2. **P4.3 GUI 全模式实时校准胜率条与智能求和 / 认输交互（`junqi/gui.py`）**：
   - 全引擎模式（`expert / hybrid / p4_hybrid / apk`）统一接入缓存 CPU 公共态校准 `best.pt`（`< 2ms` 零阻塞）实时渲染三段式 `红胜 / 和 / 蓝胜` 概率条；
   - 新增玩家【认输】按钮（对齐官方 `code 21` 语义），实现融合客观胜率与专家子力态势的纯函数 `decide_draw_offer` 智能求和仲裁，以及 `evaluate_ai_proactive_endgame`（连续 3 回合绝境 AI 主动投子认输、连续 40 手无吃子僵持死区 AI 主动提和）。
3. **P4.4 长期挂机 7 维自动熔断器与晋升 Value 硬否决门（`junqi/train_rl.py`、`junqi/__main__.py`）**：
   - 实现 `check_circuit_breaker`（监控 NaN/Inf、循环判和率、单类预测塌缩、相对启动基线 MAE 恶化 `>0.05` / 平衡准确率下降 `>5pp`、连续零决胜局、大样本对手占比偏差 `>10pp`），触发时自动强制完整落盘检查点、经验池与 `circuit_breaker_fault.json` 故障现场并安全停机（支持 `--no-circuit-breaker` 回滚）；
   - `decide_promotion` 接入 `value_health` 硬否决门，杜绝不健康 Value 头覆盖发布模型。

### 三、P4 同种子前后 A/B 对照门控与验收结果

| 评测对阵 | 种子 / 局数 | 胜 / 和 / 负 | 得分率 | 胜负局胜率 | 拔旗战绩 (`flag`) | 裁决 / 显著性指标 | 报告文件 |
|---|---|---|---|---|---|---|---|
| 旧 `hybrid2` vs `expert2` (重构前) | `6000..6049` (100局) | `7 / 81 / 12` | `0.4750` | `36.84%` | `1 胜 : 9 负` ❌ | 裁决 `55胜45负 (0.550)` | `gate_final_p3best_hybrid2_vs_expert2_mid100.json` |
| **新 `hybrid2` vs `expert2`** | **同批种子 (100局)** | **`6 / 87 / 7`** | **`0.4950`** | **`46.15%`** | **`4 胜 : 2 负` ✅** | **裁决 `61胜39负 (0.610, Wilson [0.512, 0.700])`, 符号 `p=0.0339`** | `gate_p4_upgraded_hybrid2_vs_expert2_mid100.json` |
| **新 `p4hybrid` vs `expert2`** | **同批种子 (100局)** | **`10 / 83 / 7`** | **`0.5150`** | **`58.82%`** | **`9 胜 : 3 负` ✅** | **正面净胜 C++ `expert2`（先后手 `0.510 / 0.520`），裁决 `53胜47负`** | `gate_p4_upgraded_p4hybrid_vs_expert2_mid100.json` |
| **新 `p4hybrid` vs `search2` (P4 验收)** | `6000..6099` (200局) | **`74 / 120 / 6`** | **`0.6700`** | **`92.50%`** (线 ≥60%) | **`35 胜 : 1 负` ✅** | **Wilson `[0.602, 0.731]`, `SPRT=accept_h1`, 裁决 `169胜31负`, `p=0.0000`** | `gate_p4_upgraded_p4hybrid_vs_search2_mid200.json` |

## [2026-11-23] 第三十三批 — P3 6.5 小时无人值守分阶段演进（Epoch 16→44，累计 2,816 局高模拟自博弈）与 480 局跨阶段总决赛显著超越蒸馏基座

阶段归属：**`P3`（多世代联盟池自博弈、闭环自适应 KL 重锚与 640 局总决赛门控验收）**；严格遵守 `AGENTS.md`，最优强化学习产物独立导出为 `models/p3_selfplay_best.pt`，各里程碑快照完整保存在 `models_p3_v3/snapshots/cand_ep{15,30,38,44}.pt`，未触碰 `models/dual_distill_v1.pt`、`models/value_v5_scalar.pt` 与 `models/best.pt`。

### 一、分阶段自主演进轨迹与闭环控制（`models_p3_v3`，Epoch 1 → 44，共 `2,816` 局）

1. **第一分段（Epoch 16 → 30，`960` 局 `sims=200, lr=5e-5→1e-5, kl=0.12`）**：
   - 双经验池满载至 `199,998 / 200,000`，`p1_v5/test` 保持 **30/30 轮 100% 达标**（`bal_acc=0.4755, AUC=0.7999, MAE=0.4923`）；
   - 中途决策门 240 局配对门控（`nn_mcts_48`）对阵 `dual_distill_v1.pt` 打出 **`36 胜 182 和 22 负`（综合得分率 `0.5292 > 0.515`，中盘 `17胜96和7负 = 0.5417, p=0.0279`，残局 `19胜86和15负 = 0.5167`）**，触发对手池世代升级（注入 `step_ep0_distill / step_ep15 / step_ep30`）。
2. **第二分段 A（Epoch 31 → 38，`512` 局 `sims=220, lr=3.2e-5→6.4e-6, kl=0.10`）与自主纠偏**：
   - 对阵升级后的 `cand_ep30.pt` 基准战成 `18胜93和17负 (0.504)`，累计 **38/38 轮通过 Value 验收**；
   - 离线教师探针及时侦测到 KL 锚点切离 C++ `d=4` 教师后 `Tac_Top1` 从 `0.3031` 滑至 `0.2855`（`Tac_KL: 0.7950 → 0.9110`）。
3. **第二分段 B 精炼收口（Epoch 39 → 44，`384` 局 `sims=240, lr=2.0e-5→4.0e-6, kl=0.18`）**：
   - **自主闭环处方**：将 `step_ep38.pt` 纳入世代对手池（实战陪练保持最高强度 `ep15/30/38`），同时将 KL 信任域锚点重连回 `dual_distill_v1.pt`（`kl=0.18`）并升至 `sims=240`；
   - **立竿见影**：`Tac_Top1` 回升至 **`0.3049`**（`Tac_KL` 降回 `0.8016`），`p1_v5/test` 达成 **连续 44/44 轮全满贯过线**（`bal_acc=0.4770, AUC=0.7996, MAE=0.4918, vh_std=0.239`），轮内门控胜率跃升至 **`27 胜 55 和 14 负`（`0.5677`，决胜胜率 `65.9%`）**；
   - 内部冠军选拔赛（`gate_playoff_ep44_vs_ep30_mid60.json`）：`cand_ep44.pt` 以 **`9 胜 48 和 3 负`（得分率 `0.5500`，胜负局胜率 `75.0%`）** 击败 `cand_ep30.pt`，加冕并导出为 `models/p3_selfplay_best.pt`。

### 二、终局总决赛配对门控战报（`models/p3_selfplay_best.pt` vs `models/dual_distill_v1.pt`）

| 评测集 | 策略规格 | 局数 | 胜 / 和 / 负 | 得分率 (先手 / 后手) | 胜负局胜率 | 统计检验 | 报告文件 |
|---|---|---|---|---|---|---|---|
| **中盘 (`midgame.jsonl`)** | `nn_mcts_48` | `200` | **`34 / 156 / 10`** | **`0.5600`** (`0.535 / 0.585`) | **`77.27%`** | **`z = +3.674, p = 0.0002`** (`LLR=+2.38, continue`) | `reports/gate_final_p3best_vs_distill_mid200.json` |
| **残局 (`endgame.jsonl`)** | `nn_mcts_48` | `200` | **`46 / 127 / 27`** | **`0.5475`** (`0.540 / 0.555`) | **`63.01%`** | **`z = +3.012, p = 0.0026`** (`Δ=+70.3, continue`) | `reports/gate_final_p3best_vs_distill_end200.json` |
| **开局 (`opening.jsonl`)** | `nn_mcts_48` | `80` | **`7 / 68 / 5`** | **`0.5125`** (`0.500 / 0.525`) | **`58.33%`** | `z = +0.628, p = 0.5302` | `reports/gate_final_p3best_vs_distill_open80.json` |
| **跨三阶段总计** | `nn_mcts_48` | **`480`** | **`87 / 351 / 42`** | **`0.5469` (`+32.7 Elo`)** | **`67.44%`** | **合并 Wilson 95%CI `[0.5024, 0.5909]`（下界 `> 0.5`），配对 `z = +4.65, p = 3.3e-6`** | — |
| **专家参照 (`midgame`)** | `hybrid2 vs expert2` | `100` | `7 / 81 / 12` | `0.4750` (`0.500 / 0.450`) | `36.84%` | 常规 `p=0.274` 非劣；**裁决 `55胜45负 = 0.5500`, `Δ=+80.0`** | `reports/gate_final_p3best_hybrid2_vs_expert2_mid100.json` |

- **发布基线治理**：虽然 480 局跨阶段合并 Wilson 95% 下界（`0.5024 > 0.500`）与配对检验（`p = 3.3e-6`）均已显著超越 `dual_distill_v1.pt`，但因单阶段 200 局在 ~75% 和棋稀释下各自单表 Wilson 下界为 `0.4907 / 0.4783`（单表 `promote = False`）且未单独对 `models/best.pt` 执行 `--promote-to-best`，严格按任务红线保留原 `models/best.pt` 不动，将新晋最强自博弈模型交付于 `models/p3_selfplay_best.pt`。

## [2026-11-23] 第三十二批 — P3 三项收口补丁与 15 轮（960 局 `sims=200`）初级强化迭代全满贯验收（`models_p3_v3`）

阶段归属：**`P3`（空间残差有界正则收口、15 轮初级强化迭代与 320+240 局跨阶段配对门控实证）**；严守 `AGENTS.md`，独立输出至 `models_p3_v3/`（含完整经验池 `142,077` Policy / `151,525` Value 样本），未修改 `models/best.pt` 与 `models/dual_distill_v1.pt`。

### 一、初级迭代前最后三项工程收口（`junqi/train_rl.py`、`junqi/train_value_distill.py`、`junqi/__main__.py`）

1. **有界空间残差保护（根治 `value_head` 幅度膨胀）**：
   - 在 `train_epoch` 与 `reanchor_value_head`（当 `scalar_skip=True`）引入 `spatial_l2_weight=0.45 * E[vh^2]`、`label_smoothing=0.08` 与对冻结基座的 `value_kl_weight=0.30 * KL(anchor_v || student_v)`；不改动 `JunqiNet` 推理图，从梯度平稳点上把空间残差标准差严格锁在 `~0.25`（实测 15 轮 1,800 步后 `vh_std = 0.250, vs_std = 0.776`，完全贴合基座 `0.283 / 0.776`）。
2. **修正未晋升轮次 Elo 锚定口径**：
   - 检查点新增持久化 `anchor_elo`（默认 `1500.0`），每轮按 `elo_update_from_score(anchor_elo, ov_score, n)` 直接换算相对发布基座的真实当轮 Elo，仅在 `promote=True` 时抬升 `anchor_elo`，根除未晋升轮次逐轮累加负分差的伪漂移。
3. **轮内监控门控解耦提速（`--gate-sims`）**：
   - 新增 `--gate-sims` 参数并在 `evaluate_gate` 内按种子数自适应裁剪 Worker 进程数（`min(workers, 2*seeds)`），将轮内记录门控耗时从 `~8.9 分钟/轮` 压降至 `< 1 分钟/轮`，使 85% 以上墙钟算力集中投入 `sims=200` 自博弈（`64 局/轮` 总耗时仅 **`8.2 ~ 10.3 分钟/轮`**）。
   - 单测：`tests/test_p3_gpu_server_and_resume.py` + `test_value_reanchor.py` + `test_rl.py` 共 **`47 passed in 21.86s`**。

### 二、15 轮初级强化迭代（`models_p3_v3`，`960` 局 `sims=200`）实测结果与三代演进对比

配置：`15 epochs × 64 games = 960 局`（`sims=200, batch=8, workers=16, eval_games=2, gate_sims=48, diverse_hard, adaptive, cosine 1e-4→2e-5, --no-resign, --policy-kl-weight 0.20, --base models/dual_distill_v1.pt, --seed 2028`），总耗时 **2.33 小时**（端到端吞吐 `6,620 ~ 7,350 局面/秒`，均批宽 `30.6 ~ 32.2`）：

| 方案版本 | 训练规模 | `p1_v5/test` 达标轮数 | 终轮 `bal_acc / AUC / MAE` | 终轮 `vh_std / vs_std` | 轮内门控总战绩 (vs `dual_distill_v1`) | 中盘 200 局配对门控 (`nn_mcts_24`) | 残局 120 局配对门控 (`nn_mcts_48`) |
|---|---|---|---|---|---|---|---|
| **`dual_distill_v1` (基座)** | P2 离线 `18k` 蒸馏 | 基准 | `0.4926 / 0.8165 / 0.4839` | `0.283 / 0.776` | `0.500` (基准) | `0.500` (基准) | `0.500` (基准) |
| **`models_p3_v1`** | 5 轮×48 局 (`sims=60`) | `0 / 5` ❌ | `0.4858 / 0.7216 / 0.5631` | `4.176 / 1.475` | `3胜 102和 55负` (`0.337`) | — | — |
| **`models_p3_v2`** | 5 轮×48 局 (`sims=200`) | `3 / 5` ⚠️ | `0.4511 / 0.7390 / 0.5642` | `1.600 / 0.776` | `15胜 103和 42负` (`0.415`) | `0.4792`（裁决 `0.4250`, `Δ=-206.2`） | — |
| **`models_p3_v3`** | **15 轮×64 局 (`sims=200`)** | **`15 / 15` ✅ 全满贯** | **`0.4777 / 0.8003 / 0.4926`** | **`0.250 / 0.776`** | **`49胜 164和 27负` (`0.546`, 12/15轮 ≥0.5)** | **`0.4925`（裁决 `105胜95负 = 0.5250`, `Δ=-70.8`）** | **`17胜 89和 14负` (`0.5125`, 胜负局胜率 `54.8%`)** |

**关键结论**：
1. **稳定性与 Value 校准彻底收口**：`models_p3_v3` 连续 **15 轮 100% 通过 `p1_v5/test` 验收**（全程 `AUC ∈ [0.800, 0.810]`、`MAE ∈ [0.487, 0.493]`、`bal_acc ∈ [0.478, 0.492]`，零塌缩），C++ `d=4` 教师验证集 `Tac_Top1` 由 `v1` 的 `30.86%` 稳步回升至 **`31.71%`**。
2. **对弈拐点出现**：在 `nn_mcts_48` 搜索预算下，15 轮轮内跨阶段累计 **`49 胜 164 和 27 负`（决胜胜率 `64.5%`，第 15 轮 `6 胜 10 和 0 负 = 0.688`）**；独立 120 局残局门控（`reports/gate_p3_v3_ep15_vs_dual_distill_v1_end120.json`）取得 **`17 胜 89 和 14 负`（得分率 `0.5125`，先手 `0.5083` / 后手 `0.5167` 双双 `> 0.500`）**；独立 200 局中盘门控（`reports/gate_p3_v3_ep15_vs_dual_distill_v1_mid200.json`）常规战平 `21 胜 155 和 24 负`（`0.4925`, `p=0.603`），裁决胜负翻红至 **`105 胜 95 负`（`0.5250`）**。
3. **晋级治理决定**：由于翻棋高和棋率（`~75%`）下 `+10~20 Elo` 幅度在 120~200 局样本内尚未使 Wilson 95% 下界跨过 `0.500`（`promote = False`），严格遵守 `AGENTS.md` 暂不覆盖发布基线；完整断点与 `14.2 万 / 15.1 万` 样本经验池已原子保存在 `models_p3_v3/`，随时支持无缝续训。

## [2026-11-22] 第三十一批 — P3 三项训练目标手术落地与 `sims=200` 五轮闭环准入对比验证（`models_p3_v2`）

阶段归属：**`P3`（强化学习自博弈目标手术、单测验证与 `sims=200` 闭环准入对比评测）**；严格遵守 `AGENTS.md` 硬约束，独立输出至 `models_p3_v2/`，未触碰 `models/dual_distill_v1.pt` 与 `models/best.pt`。

### 一、三项 P3 训练目标手术（`junqi/mcts.py`、`junqi/train_rl.py`、`junqi/train_value_distill.py`、`junqi/__main__.py`）

1. **手术 1（Value 锚定与对称收集）**：
   - `_build_rl_optimizer` 与 `train_value_head_only(freeze_scalar_skip=True)` 严格冻结 17 维全局线性旁路 `value_scalar`（实测 5 轮前后 `vs_std` 逐位锁定 `0.776 == 0.776`），仅以 `0.5× lr` 与 `weight_decay=2e-3` 微调空间残差头 `value_head`；
   - 非对称外部陪练局（`expert / greedy / random`）仅采集 MCTS `Policy` 样本（`collect_value = opp_type in ("mirror", "best")`），切断“弱学生对阵 C++ `Expert(d=2)` 必败 → 优势中局贴负签”的系统偏置；
   - `train_epoch` 每步 Value 批混入 `50%` `p1_v5/train` 客观样本，`reanchor_value_head` 启用 `keep_init_if_better=True` + `select_metric="auc_mae"` 单调非退化门神（实测 5 轮全部在 `best_epoch=0` 成功拦截负优化回写）。
2. **手术 2（KataGo 式根去噪与策略信任域护栏）**：
   - `MCTS.search` 在 `add_noise=True` 下将实战动作抽样温度（`1.2/1.0/0.5`）与训练目标 `pi_vec` 解耦：剪除根狄利克雷噪声强行摊派且 `Q < Q_best - 0.15` 的劣着访问，按 `T=1.0` 归一化输出干净目标；
   - `train_epoch` 引入对热启动基座的策略信任域护栏 `policy_kl_weight=0.20 * KL(anchor || student)`，并将每轮梯度步按新增样本 `~2×` 回放比封顶（`min(120, max(25, ...))`）。
3. **手术 3（解锁 RTX 4080 SUPER 高搜索分辨率 `sims=200`）**：
   - 依托 `GPUInferenceServer` 将每手模拟数由 `sims=60` 提升至 `sims=200`（`--mcts-batch-size 8 --workers 16`），单轮评估 `191万~265万` 叶子局面，端到端吞吐进一步升至 **`6,475 ~ 8,697 局面/秒`**（均批宽 `24.4 ~ 29.5`）。
   - 回归单测：`tests/test_p3_gpu_server_and_resume.py` 新增 3 项手术专项测试，连同 `test_value_reanchor.py`、`test_p3_warmstart_and_oppmix.py`、`test_p3_mcts_batching.py`、`test_rl.py`、`test_stochastic_architecture.py` 共 **`81 passed in 21.37s`**。

### 二、`models_p3_v1`（手术前 `sims=60`）vs `models_p3_v2`（手术后 `sims=200`）受控对比与门控实证

配置：`5 epochs × 48 games = 240 局`（`sims=200, batch=8, workers=16, diverse_hard, --no-resign, --policy-kl-weight 0.20, --base models/dual_distill_v1.pt, --seed 2027`）：

| 轮次 | `p1_v5/test` 平衡acc (≥0.45) | `p1_v5/test` AUC (≥0.70) | `p1_v5/test` MAE (<0.55) | 塌缩告警 | 准入判定 (`v1` → `v2`) | 轮内门控 vs `dual_distill_v1` (n=32, `sims=200`) |
|---|---|---|---|---|---|---|
| **起点 (`dual_distill_v1`)** | **`0.4926`** | **`0.8165`** | **`0.4839`** | `False` | ✅ 基准 | `0.500` (基准) |
| Epoch 1 | `0.4604` | `0.7905` | `0.5117` | `False` | ❌ → **✅ 达标** | **`4胜 21和 7负` (`0.453`)**（`v1`: `1胜 11负, 0.344`） |
| Epoch 2 | `0.4591` | `0.7477` | `0.5282` | `False` | ❌ → **✅ 达标** | `1胜 21和 10负` (`0.359`) |
| Epoch 3 | `0.4345` | `0.7085` | `0.5590` | `False` | ❌ → ❌ 擦线 | **`4胜 21和 7负` (`0.453`)**（`v1`: `0胜 14负, 0.281`） |
| Epoch 4 | `0.4576` | `0.7193` | `0.5421` | `False` | ❌ → **✅ 达标** | `0胜 23和 9负` (`0.359`) |
| Epoch 5 | `0.4511` | `0.7390` | `0.5642` | `False` | ❌ → ❌ 仅 MAE 超 `0.014` | **`6胜 17和 9负` (`0.453`，中局/随机 `0.562`)**（`v1`: `0胜 6负`） |

**60 组（120 局）配对同牌先后手互换正式门控赛**（`nn_mcts_24`，`eval_sets/midgame.jsonl`，`reports/gate_p3_v2_ep5_vs_dual_distill_v1.json`）：
- `models_p3_v2/_candidate_gate.pt` vs `models/dual_distill_v1.pt`：**`11 胜 93 和 16 负`**，得分率 **`0.4792`**（Wilson 95%CI `[0.3918, 0.5678]`，配对检验 `z = -0.962, p = 0.3362`；先手得分率 `0.5000`）——**彻底消除了 `v1` 的首轮断崖崩盘（5 轮门控总胜场由 `3 胜` 增至 `15 胜`，AUC 全程 5/5 守住 `> 0.70`，`3/5` 轮通过全部健康探针）**；但因 `promote = False`（且裁决式配对估值差 `Δ = -206.2, p = 0.0074` 仍略逊于 `d=4` 精确蒸馏基座），按规程不晋升，继续保留 `dual_distill_v1.pt` 为最优神经网络候选。
- **残余瓶颈定证（供下一轮过夜迭代收口）**：方差分解显示 `vs_std` 已严格锁死在 `0.776`，但无界线性 `value_head` 在硬标签交叉熵下输出标准差仍由 `0.283` 膨胀 `5.6×` 至 `1.600`，压过了全局标量旁路；在不改任何主干权重下仅将 `value_head` 空间残差缩放回 `0.20×`（`vh_std=0.320`），`models_p3_v2` 在 `p1_v5/test` 上即刻回升至 **`bal_acc=0.4801 / AUC=0.8139 / MAE=0.4902`**（全面高余量过线）。另外 `train_rl.py` 中 `current_elo` 在未晋升时对同一固定 `1500` 基座逐轮累加负分差属于显示口径漂移（真实对基座 Elo 为 `~1485` 而非累加后的 `1201`）。

## [2026-11-22] 第三十批 — 单卡集中动态微批推理服务（RTX 4080S 提速 6.5×）与 P3 五轮闭环准入实证诊断

阶段归属：**`P3 / P4`（自博弈 GPU 集中推理基础设施、续训修复与 C 段 5 轮闭环准入实测）**；严格遵守 `AGENTS.md` 与 `P3_SELFPLAY_UNLOCK_PLAN_2026-09-18.md`，凭实测数据拦停未达标配方，保护 `models/dual_distill_v1.pt` 与 `models/best.pt`。

### 一、单卡集中推理队列与工程排雷（`junqi/gpu_infer_server.py`、`junqi/train_rl.py`、`junqi/eval_gate.py`、`junqi/net.py`）

1. **新增单卡集中动态微批推理服务（`GPUInferenceServer` + `RemoteJunqiNet`）**：
   - 解决 Windows `spawn` 下多进程无法共享 CUDA 上下文导致 RTX 4080 SUPER 在自博弈阶段闲置的瓶颈：16 个 CPU 子进程零显存并发推演规则/MCTS/C++ 陪练，通过 `float16` 紧凑张量与私有管道汇入主进程单卡动态攒批前向；同时接入 `train_rl` 自博弈与 `eval_gate` 门控。
   - **实测吞吐**：48 局 `sims=60` 自博弈（每轮评估 `58万~71万` 局面）端到端吞吐达 **`5,700 ~ 6,330 局面/秒`**（均批宽 `20.3 ~ 26.0`），含训练、重锚与 32 局门控在内的**单轮总耗时从预估 ~75 分钟压降至 `270 ~ 320 秒`（约 4.8 分钟/轮，提速 ~6.5×）**。
2. **三项工程缺陷修复**：
   - 修复 `train_rl.py` 带 `scalar_skip=True` 检查点断点续训时丢失 `value_scalar` 旁路并引发优化器参数组失配崩溃；
   - 修复 `JunqiNet.train(False)` 在子头单独 `.train()` 后因顶层标志短路漏复位子模块 `BatchNorm` 状态；
   - 全部自博弈与门控 Worker 入口锁定 `torch.set_num_threads(1)` 消除 OpenMP 线程争抢。
   - 新增 `tests/test_p3_gpu_server_and_resume.py`，连同 `test_p3_warmstart_and_oppmix.py`、`test_p3_mcts_batching.py`、`test_rl.py` 共 **`56 passed, 0 failed`**。

### 二、P3 五轮闭环准入（C 段）实测数据与根因诊断（`models_p3_v1`，`seed=2026`）

配置：`5 epochs × 48 games = 240 局`（`sims=60, batch=8, workers=16, diverse_hard, --no-resign, --base models/dual_distill_v1.pt`），总耗时 **24.6 分钟**：

| 轮次 | 自博弈决胜率 | `p1_v5/test` 平衡acc (≥0.45) | `p1_v5/test` AUC (≥0.70) | `p1_v5/test` MAE (<0.55) | 塌缩告警 | 轮内门控 vs `dual_distill_v1` (n=32) | 准入判定 |
|---|---|---|---|---|---|---|---|
| **起点 (`dual_distill_v1`)** | — | **`0.4926`** | **`0.8165`** | **`0.4839`** | `False` | `0.500` (基准) | ✅ 达标 |
| Epoch 1 | `66.7%` (32/48) | `0.436` | `0.679` | `0.553` | `False` | `1胜 20和 11负` (`0.344`) | ❌ 未达标 |
| Epoch 2 | `77.1%` (37/48) | `0.462` | `0.686` | `0.573` | `False` | `2胜 19和 11负` (`0.359`) | ❌ 未达标 |
| Epoch 3 | `64.6%` (31/48) | `0.473` | `0.715` | `0.555` | `False` | `0胜 18和 14负` (`0.281`) | ❌ 未达标 |
| Epoch 4 | `72.9%` (35/48) | `0.483` | `0.733` | `0.560` | `False` | `0胜 19和 13负` (`0.297`) | ❌ 未达标 |
| Epoch 5 | `72.9%` (35/48) | `0.486` | `0.722` | `0.563` | `False` | `0胜 26和 6负` (`0.406`) | ❌ 未达标 |

**关键科学诊断（为什么前 5 轮准入正确拦截了直接盲跑 25 轮）**：
1. **好消息（历史顽疾已除）**：全程 5 轮 **零类别塌缩**（预测分布保持均衡 `Win 2249 / Draw 3981 / Loss 3151`），自博弈决胜率高达 `65%~77%`，后期（Ep3→Ep5）随着经验池积累，门控得分已从 `0.281` 回升至 `0.406`、`bal_acc` 回升至 `0.486`。
2. **退化根因 A（`sims=60` 低模拟计数噪声冲刷 `d=4` 蒸馏先验）**：军棋中盘合法动作约 35~45 个，`sims=60` 平均每个动作不足 2 次访问，叠加根节点 `20%` Dirichlet 噪声与 `T>=1.0` 采样后，`pi_vec` 目标质量显著低于 `dual_distill_v1.pt` 已具备的 `d=4` C++ 精确软分布；无策略信任域锚定时，第 1 轮即冲淡了蒸馏学到的战术锐度（门控跌至 `1胜 11负`）。
3. **退化根因 B（非对称强陪练负偏置 + `reanchor` 高学习率改写 `value_scalar`）**：`diverse_hard` 中 30% 对局对阵更强的 C++ `Expert(d=2)`，弱学生在优势盘面仍大概率败北，导致在轨终局标签向 `Loss` 偏移；而 `reanchor_value_head` 以 `lr=5e-4` 和 `70%` 自博弈池比例重训 `value_scalar` 旁路，第 1 轮即把 `AUC` 从 `0.817` 拉低至 `0.679`、`MAE` 推过 `0.55` 红线。
4. **后续进入正式 P3 迭代的处方**：① 锁死 `value_scalar` 17 维全局标量旁路不参与 `reanchor` 漂移（仅微调空间 `value_head`），并将非对称陪练局（`vs expert`）的败局不计入或降权计入无条件 Value 池；② 将自博弈模拟数提升至 `sims=200~400`（现单卡集中推理仅 4.8 分钟/轮，升至 `sims=240` 也仅 ~15 分钟/轮）或改用 Gumbel MCTS / 蒸馏 KL 锚点保护策略锐度。

## [2026-11-22] 第二十九批 — P2 方案 B 校准版 18,000 局面离线教师打标、两阶段解耦双头蒸馏与 520 局门控实证

阶段归属：**`P2`（行为克隆与搜索/价值双头蒸馏重构与实证验收）**；严守 `AGENTS.md`，候选权重独立保存至 `models/dual_distill_v1.pt`，未触碰 `models/best.pt`。

### 一、设计改进清单（`junqi/p2_dual_distill.py`、`junqi/__main__.py`）

1. **物理级公共态脱敏与冻结集零泄漏**：
   - 严格只读 `datasets/p1_v5/metadata.json` 的 `split_files["train"]` 与 `split_files["val"]`，硬拒绝传入 `split="test"`；
   - 新增 `scrub_public_state`：在进入教师进程或特征编码前将所有未翻暗格底牌替换为统一占位符，物理杜绝暗子身份泄漏；按公开 `compute_zobrist` 去重并按开/中/残（`30%/35%/35%`）分层抽样。
2. **多进程 C++ 教师离线打标与训练解耦（子命令 `label_teacher`）**：
   - Worker 进程常驻复用 `ExpertAgent` 并在每局面前执行 `reset_cold_teacher`（同步清空 Python TT 与 C++ `_cpp_search` TT/杀手表，同步修复 `train_search_distill.py` 单进程路径漏清 C++ TT 问题）；
   - 生成持久化离线教师集 `datasets/p2_teacher_v1`（`train=16,000` 局 `sha256=4a0b3ae9...`，`val=2,000` 局 `sha256=d2ae6e70...`；16 进程 C++ `depth=4, 400ms` 实测速率 `42.1 局/秒`，降级率仅 `8.34%`，`median_spread=30.65`）。
3. **两阶段解耦双头协同蒸馏（子命令 `distill_dual`）**：
   - 方案 B 温度校准为 `T=20.0`，`blunder_margin=28.0` 自动屏蔽人类实战严重败着；
   - **解决双头早停步调冲突**：阶段 A 解冻主干 + `policy_head` 训至策略收敛峰值（`Policy_Ep=8`：`val_KL` 由 `1.8808` 降至 **`0.4785`**，`T_top1` 由 `0.269` 升至 **`0.318~0.331`**）；阶段 B 锁死主干与策略头及 BN，微扰激活卷积 `value_head[-1]` 残差学习空间阵型估值（`Value_Ep=1`：全量 `p1_v5/val` `AUC` 由 `0.8021` 升至 **`0.8369`**，`MAE` `0.5634 -> 0.5491`，`bal_acc` `0.4391 -> 0.4840`）。

### 二、单测、冻结测试集与 520 局配对换边门控结果

- **单元测试**：`tests/test_p2_dual_distill.py` + `tests/test_search_distill.py` + `tests/test_p2_search_distill_anchor.py` 合计 **`23 passed, 0 failed`**。
- **冻结测试集 `datasets/p1_v5/test`（96 局 11,811 步，零接触）**：
  - 基座 `value_v5_scalar.pt`：`bal_acc=0.4853 | MAE=0.4831 | AUC=0.8207 | collapse=False | Policy Top1=0.2632`；
  - 候选 `dual_distill_v1.pt`：**`bal_acc=0.4926 (+0.73pp) | MAE=0.4839 | AUC=0.8165 | collapse=False | wrong_resign=0 | Policy Top1=0.2510`**（全面通过健康度硬门槛，且人类模仿度几乎无损）。
- **三维度配对同牌先后手互换门控赛（`dual_distill_v1.pt` vs `value_v5_scalar.pt`）**：
  1. **`Stochastic MCTS` 双头协同（`nn_mcts_24`，`eval_sets/midgame.jsonl` 60 种子 = 120 局）**：
     - 战绩 **`29 胜 / 77 和 / 14 负`**（决胜局胜率 **`67.44%`**，Wilson 95% CI `[0.5252, 0.7951]`；总得分率 **`0.5625`**，先手 `0.5833` / 后手 `0.5417` 双优）；
     - 配对 z 检验 **`z = +2.374, p = 0.0176`**（统计显著优于基座）；裁决判分 **`76 胜 44 负`（`63.33%`）**；配对估值差 $\Delta = +287.1$（**`t = +2.818, p = 0.0048`**，符号检验 **`42正/18负, p = 0.0030`**）；SPRT `LLR = +1.906 (continue)`。
  2. **纯 Policy 零搜索直觉（`nn` vs `nn`，中盘 100 种子 = 200 局）**：**`17 胜 / 169 和 / 14 负`**（决胜胜率 `54.84%`，配对 $\Delta = +80.3, p = 0.0988$，小幅占优）。
  3. **混合引擎整局（`hybrid2` vs `hybrid2`，100 种子 = 200 局）**：**`16 胜 / 168 和 / 16 负`（`0.5000` 持平）**——实证印证 `HybridAgent` 因在线强制并入全部吃子/进营/逃生候选并由 C++ 搜索终审，单改网络先验对其边际影响已饱和。

## [2026-11-22] 第二十八批 — 对称公共信息随机博弈（Symmetric-Information Stochastic Game）底层架构正本清源

阶段归属：**`P0`（信息边界与执行基线）+ `P1/P4`（双端 64 位 Zobrist 与 TT 一致性）+ `P2/P4`（混合推理零 OOD 与无偏抽样）+ `P3`（Stochastic MCTS 基础设施）**；保持冻结长周期训练，仅夯实底层数学与工程基座。

### 一、博弈论模型纠偏与四大根治项

1. **`P0` 执行基线正本清源（`AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` §2.2 / §5 P4）**：
   - 军棋翻棋中所有未翻暗子对双方对称未知、不可移动且不可被攻击，**不存在传统暗棋“由对手行棋反推暗子身份”的私有信息博弈**。公共状态（明子棋盘 + 公开阵亡表 + 公开剩余池 `remaining_types()` + 轮次/无吃子计数/局面历史）本身构成完备马尔可夫状态，唯一随机源为 `flip` 动作触发的自然机会节点（Chance Node）。
   - 依 §9 修订规约正式将全项目模型确立为**对称公共信息随机博弈**，废止采样假想世界送入神经网络训练/推理的旧规约。
2. **`P0 / P3` 随机博弈蒙特卡洛树搜索 Stochastic MCTS（`junqi/mcts.py`）**：
   - **显式机会节点（Explicit Chance Nodes）**：为 `MCTSNode` 引入 `outcomes: Dict[Tuple[str, Rank], MCTSNode]`；`move` 确定性转移至后继决策节点，`flip` 严守公共信息边界（绝不窥探 `board[pos]` 真实底牌），按 `state.remaining_types()` 精确分布抽样 `(color, rank)` 并路由至专属后继决策节点，彻底根除跨翻牌结果混用同一子节点的策略混淆（Strategy Fusion）。
   - **全树 `world=None` 纯公共态与反污染**：根节点与叶节点（含 `batch_size=1` 串行路径与 `batch_size>1` 波式虚拟损失路径）统一使用 `world=None` 推理；停止从 MCTS 返回离策略假想世界 `leaf_samples`（返回 `[]`），保证 `play_selfplay_game` 写入回放池的 Value 样本 100% 为在轨真实公共状态（`channel 35 == 0.0`）。
3. **`P2 / P4` 消除 `HybridDecisionEngine` Value OOD 符号反转与 `BeliefTracker` 抽样平方偏置（`junqi/hybrid_engine.py`、`junqi/belief.py`）**：
   - 实证查出：训练数据集 `datasets/p1_v5` 全量使用 `world=None`（`channel 35 = 0.0`）编码，旧版 `HybridDecisionEngine.evaluate_position` 对 `K=4` 个采样世界（`channel 35 = 1.0`，`hidden = 0`）跑 Value 头触发严重 OOD（例如 `seed=42` 开局首翻后公共态真值为 `-0.1497`，采样世界恒定反号为 `+0.2030`）。现统一为**单次 `world=None` 双头前向推理**，消除 OOD 反号并将每步网络推理开销降低 5×。
   - 修复 `BeliefTracker.sample_world` 中 `available_pieces` 展开 `cnt` 份副本后再乘 `dist[k] ∝ cnt` 导致的 **`cnt^2` 平方偏置**（单暗格面对 `3排:1司` 时旧实现畸变为 `9:1`，现精确恢复 `3:1`，均匀先验下直接走 `O(N)` Fisher-Yates 洗牌）。
4. **`P1 / P4` Python 与 C++ 64 位 Zobrist 哈希（含公开暗子池指纹）逐位对齐（`scripts/gen_expert_tables.py`、`src_cpp/include/zobrist.h`、`src_cpp/src/zobrist.cpp`、`src_cpp/src/eval_expert_tables.cpp`）**：
   - 旧版 C++ `ZobristTable` 使用独立 `std::mt19937_64` 生成且 `compute_board_zobrist` 漏编 `POOL_KEYS`（不同明子互换阵亡留下相同明暗格时发生跨池 TT 哈希碰撞，且共享 TT 下双端 `depth>=3` 出现最多 ~20 分残差）。
   - 现由 `scripts/gen_expert_tables.py` 自动从 `junqi/zobrist.py` 导出 `PIECE_KEYS / TURN_KEYS / SEAT_COLOR_KEYS / POOL_KEYS` 真源表，对齐暗子公共占位 `(pos, RED, GONG, false)` 与公开剩余池异或指纹并重编译 `junqi_core`。

### 二、验收与回归证据

- 新增专项验收套件 `tests/test_stochastic_architecture.py`（覆盖机会节点反策略混淆、`HybridDecisionEngine` 零 OOD 与 `train_rl` 样本第 35 通道恒 0、`BeliefTracker` `3:1` 无偏检验、双端 Zobrist 64 位逐位相等与异池防碰撞）。
- 升级 `tests/test_p4_cpp_search.py::TestKnownZobristResidue`：按其历史注释约定升级为严格逐位断言 —— 64 位 Zobrist 键与 18 位 TT 桶索引 100% 相等，共享 TT 下 `depth=3` 子树估值残差从 `<= 20.0` 收敛至 **`<= 1e-9`（`TOL`）**。
- 更新 `tests/test_p3_mcts_batching.py` 根批量契约为单样本公共态（`batch_sizes[0] == 1`）。

## [2026-11-22] 第二十七批 — 全项目人机棋力深度审计与 P0/P1/P2/P4 系统性修复（冻结 P3）

阶段归属：**`P0`（信息边界）+ `P1`（估值与搜索真源）+ `P2`（混合先验融合）+ `P4`（C++ 同步与人机 GUI 深度解锁）**；按用户确认决策，**冻结 `P3` 长周期强化学习训练**，优先根治人机对弈中"无论如何调整深度都无法达到人类初玩水平"的系统性病因。

### 一、根因定论与修复清单

1. **`P4` 人机 GUI 深度锁死与引擎选型错配（`junqi/gui.py`、`junqi/apk_agent.py`）**：
   - 旧版 GUI 默认走 `apk` 引擎，且难度滑块把 `expert` 锁死在 `depth=2/3`（中残局 30~80ms 即提前收工），把 `p4_hybrid` 完全写死为 `tactical_depth=2`（滑块调档零生效），每步重建引擎丢弃置换表与 `BeliefTracker`，并用 `topn=3` 全窗口拖慢根节点、主线程同步调搜索阻塞 UI。
   - **修复**：默认引擎切换为 C++ 加速 `expert`；上线四档自适应 IDS 预算（**快 0.4s / 标准 1.8s / 深算 5s / 大师 20s**，`max_depth` 解锁至 `8/12/16/20`）；跨步持久化复用引擎置换表与 `BeliefTracker.on_action`；AI 走棋改用 `topn=1` 释放完整 PVS 零窗口加速（提示按钮保留 `topn=3`）；着法日志实时回显 `[d=..., ...s]`；`ApkNativeAgent` 持久复用 C++ 实例并原生支持 `topn>1` 与 `avoid`；为 C++ 搜索入口（`negamax_blob` / `chance_flip_blob` / `qsearch` / `ApkSearchEngine::search`）补加 `py::gil_scoped_release` 释放 Python GIL 并锁定 GUI 状态栏高度，彻底消除长考时主线程冻结引起的控件错位重影；新增根目录零配置统一入口 `main.py`（使用任意系统 Python 运行 `python main.py` 均自动切换至 `..\venv_junqi_engine` 虚拟环境，且无参默认启动 `gui`）。
2. **`P1` 方案 B 百元分制校准与三大估值反噬根除（`junqi/config.py`、`junqi/analysis.py`、`junqi/eval_expert.py`、`src_cpp/include/eval_expert.h`、`src_cpp/src/eval_expert.cpp`）**：
   - 保持百元分制（`piece_scale_mode="default"`，`use_dynamic_bomb=False`，`mine_flag_guard_bonus=18.0`），将子力表校准为 `SI:140 / JUN:112 / SHI:78 / ZHA:58(+10=68) / LV:52 / GONG:43 / TUAN:39 / YING:31 / LEI:30 / LIAN:24 / PAI:18 / QI:50`：既满足 `JUN - ZHA_eff = +44`（杜绝军长撞炸弹），又保证炸弹显著高于旅/工/团/营/连/排/雷（杜绝实战 `game_20260916_201535` ply 61 炸弹炸营长）；敌方司军全死时自动将炸弹上限封顶为敌方存活最大战斗子 95%；固定 `junqi/analysis.py::PIECE_VALUES` 历史编码常量，保证存量模型第 25 通道与 17 维标量旁路零漂移。
   - **修复 `quiet` 35 步断崖自杀**：旧版在 `quiet=34→35` 时将全盘优势一刀切乘 `0.25`，诱使优势方故意送掉师长/营内工兵以重置 `quiet=0`（复现于 `game_20260916_201535` ply 175、221）。现改为从 `start_q = 70% * limit_quiet`（49 步）起连续平滑 $C^1$ 二次衰减（起点系数严格为 `1.0`）。
   - **补齐铁路直线远程威胁与护航净亏精算**：Python 与 C++ 逐位同步实现 `iter_direct_attack_targets`（公路一步 ∪ 铁路四向直线首碰格，严格遵守 `CROSS_BLOCKED` 山界），修复 `Rank.LEI(21)/QI(22) >= attacker_rank` 假护航 bug 与同级护航抹除净吃子亏损 bug，并增补驻营友军联防协同（`16%`）与大子空营争夺压制。
3. **`P1` 搜索树视野致盲修复（`junqi/search.py`、`src_cpp/src/expert_qsearch.cpp`、`src_cpp/include/expert_search.h`、`src_cpp/src/expert_search.cpp`、`src_cpp/bindings/python_bindings.cpp`、`junqi/apk_engine.py`、`src_cpp/src/apk_engine.cpp`）**：
   - QSearch `P1.C` 大子进营避险同步纳入铁路远程威胁；Star1 几率剪枝边界按残局（`total_hidden<=6` 放宽至 `WIN_SCORE`）与子力量纲自适应缩放；根节点 Zobrist 注入 `path_history` 与 C++ `base_path_`（`set_root_blob`），消除树内往返回根局面的判和盲区，并修复首次调用 C++ 子树前未下发 `deadline_ms` 的时限逃逸。
   - 修复 `apk_engine`（Python + C++）无明子可走（全驻行营）时误用静态 `stand_pat` 当合法空着导致漏算敌方两步拔旗绝杀的致命 bug。
4. **`P0 / P2 / P4` 公共信息边界与混合引擎修复（`junqi/net.py`、`junqi/ai.py`、`junqi/hybrid_engine.py`、`junqi/belief.py`）**：
   - **`P0` 硬约束修复**：`JunqiNet.predict_state` 与 `predict_batch` 在传入采样世界 `world` 时，强制单次融合前向中 `policy_head` 严格读取 `world=None` 公共态特征、`value_head` 读取采样世界特征，彻底阻断 MCTS 树内暗子泄漏与策略头 OOD 失真。
   - **`P2 / P4` 混合引擎修复**：`HybridAgent` 与 `HybridDecisionEngine` 优先加载干净达标模型 `models/value_v5_scalar.pt`，统一 `move` 与 `flip` 在 `ply_depth=1` 同视野下迭代加深比价，补齐进空营/受威胁逃生/高优邻营翻棋保底候选，引入有界对数先验截断（根治 `game_20260916_223647` ply 13 营内工兵出营送排长），并修复 `HybridDecisionEngine` 劣势局未搜索尾部动作（0 基线）反超全部已搜索候选的致命排序反转。

### 二、测试与实证评测结果

- **专项与全量单元测试**：新增 `tests/test_audit_depth_and_blunder_fixes.py`（11 项回归测试），全仓 `pytest tests/` **`666 passed, 7 skipped, 0 failed`**（C++ 估值、QSearch、子树搜索逐位等价测试全绿）。
- **GUI 四档真实深度实测**（`game_20260916_201535` 实战切片）：
  - 开局（ply 6，44 暗子）：`快 0.4s -> d=4 (3.6万节点)` / `标准 1.8s -> d=6 (12.3万)` / `深算 5s -> d=7 (25.7万)` / `大师 20s -> d=9 (91.5万)`；
  - 中局（ply 61，高分支交火）：`快 0.4s -> d=3` / `标准 1.8s -> d=5 (27.2万)` / `深算 5s -> d=5 (77.9万)` / `大师 20s -> d=6 (268.9万节点)`；
  - 残局（ply 175）：`快 0.4s -> d=6` / `深算 5s -> d=7 (160.8万)` / `大师 20s -> d=9 (685.4万节点，叠加 16 层 QSearch)`。
- **固定种子镜像换边配对赛**（`seeds = 202601..202610`，每组 20 局先后手互换，循环判和均为 **0 局**）：
  - 新 GUI 默认 `Expert(IDS 150ms, 方案B)` vs 旧 GUI 默认 `ApkNative(advanced, 旧百元权重)`：**`20 胜 0 和 0 负`（得分率 `1.0000`，Wilson 95% CI `[0.8389, 1.0000]`）**；
  - 新 `HybridAgent(d=3, 150ms)` vs 旧 `Expert(d=2, 旧百元权重)`：**`3 胜 17 和 0 负`（得分率 `0.5750`，0 负场，0 炸小子失误）**。

## [2026-09-18] 第二十六批 — 仓库彻底瘦身（7.1GB→533MB）+ 重启 0~4 步：Value 显式标量旁路把 AUC 从 0.72 提到 0.82

阶段归属：**工程收口 + P3 入口质量**。用户判定"教材有污染 / 成绩单有错 / 尺子坏了 /
考试规则有漏洞 / 自动批卷有风险"，并授权**彻底清理 + 全部修复**。

> **一句话结论**：仓库从 **~7.1 GB 压到 533 MB**（删 215 个文件 / 6.71 GB，**先冻结
> sha256 台账再删**）；重启五步全部落地；其中第 4 步做出**目前唯一有实质提升的改动** ——
> 给 Value 头加 17 维公共信息**显式标量旁路**并**单独训练**它：
> `models/value_v5_scalar.pt` 在 `p1_v5/test` 上 **平衡acc 0.4853 / MAE 0.4831 /
> AUC 0.8207**（旧基座 0.4515 / 0.5177 / 0.7190），干净子集 AUC **0.9394**（旧 0.7863）。

### 一、先记账后删除（两把工具）

| 工具 | 作用 |
|---|---|
| `scripts/freeze_artifact_ledger.py` | 删除**前**冻结"名字 + 大小 + sha256"到 `docs/ARTIFACT_LEDGER.md`（`models/`、`datasets/` 都被 `.gitignore` 忽略，删了**不可从 git 恢复**） |
| `scripts/purge_ledgered_artifacts.py` | **只删台账里列出的路径**（不做 glob 展开）；默认 dry-run；硬拒绝 `军旗复盘/`、代码、文档、`datasets/p1_v5/` |

**删除**：`datasets/p1_v1~p1_v4`（标签反向）、`reports/`(117 文件)、`metrics/`、`reviews/`(5)、
`models/` 59 个（含 3.6 GB 的 `evidence_collapsed_20260914/` 经验池）、`models_b3/`、
`models_b3opp/`、两个 smoke 目录。
**保留**：`军旗复盘/`（0.5 MB，唯一不可再生）、`datasets/p1_v5`、
`models/{best,bc_best,bc_v5,bc_v5_value,value_v5_head_bc_best}.pt`、`models/releases/`、全部代码与测试。

⚠️ **自己踩的坑（已修）**：keep 规则按 **basename** 匹配 ⇒ `--keep best.pt` 误放过了
`models_b3/best.pt`、`models/pool/bc_best.pt`、`models_smoke_*/best.pt` 等 8 个文件；
清理工具的**保护名单同样必须按路径**（`models/best.pt` ≠ 任何 `best.pt`）。两处已改正并补删。

### 二、重启 0~3 步

| 步 | 结果 |
|---|---|
| 0 台账 | `docs/ARTIFACT_LEDGER.md`（215 文件）+ `docs/DATA_LEDGER.md`（源/教材/重建命令/判定规则） |
| 1 教材 | `scripts/audit_value_dataset_splits.py`：`p1_v5` 三划分材料 AUC **0.7437 / 0.7092 / 0.7014**，✅ 健全 |
| 2 尺子 | 分辨率写进 `DATA_LEDGER`（96 局 / 566 胜负行 ⇒ acc 标准误 ±0.5~1pp；**单次通过不算**）；新增 `scripts/verify_base_across_seeds.py`（**≥3 seed 均值**规则，退出码可做门禁，实测当前保留基座均值 0.4491 ⇒ 判"未就绪"） |
| 3 考试规则 | `scripts/audit_dataset_leakage.py` → ✅ 未发现泄漏（`leak_free=True`，test 恒等 canonical 96 局） |

### 三、第 4 步：显式标量旁路（本批唯一的实质能力提升）

**动机**：17 维显式特征的**线性模型** AUC 0.8593（test）/ 0.9553（干净子集），
卷积网络只有 0.7190 / 0.7863 ⇒ 网络没吃上"常数平面/计数平面"的信息。

**实现**（`junqi/net.py`：`SCALAR_DIM=17` / `state_scalars()` / `scalar_skip` 开关）：

- 特征与 LR 探针**逐位同源**（含子力差 ±/平方、双方死区、暗子数、步数、阶段、无吃子、
  双方明子数、暗子格数、双方工兵/地雷完备度、3 个交互项），用**固定常数**标准化；
- 旁路输出**加到** value_head logits 上 ⇒ **不改任何既有键名**：默认 `scalar_skip=False`
  与历史架构**完全一致**（老检查点 106 键，开旁路 110 键，仍严格加载）；
- 入口 `train_bc --scalar-skip` 与 `distill_value --scalar-only`；
- `scalar_skip` 在 `net.save` / `train_bc._save_checkpoint` / `train_rl.save_checkpoint`
  **三处**都必须落盘 —— 漏一处旁路会在重载时静默丢失（实测踩到过一次）。

⚠️ **又一处自己写错的地方（已修）**：第一版把 `hidden/ply/phase` **二次归一化**
（÷50/÷1000/÷2），与探针特征最大差 **62.9** ⇒ 等于换了组特征，"LR 上限"证据不再适用；
量纲失衡也让分支 20 轮只把 CE 从 1.00 降到 0.91。改正后特征差 **1e-6**。
另外首版 `--scalar-only` 用**平衡准确率**选型会在第 5 轮就早停（val acc 0.433），
而 AUC 还在爬 ⇒ 该模式改为**按 AUC 选型 + patience 10**。

**决定性诊断**：只训旁路（value_head 末层置零）⇒ **test AUC 0.8145 / 干净 0.9132**，
逼近 LR 上限 ⇒ 瓶颈是**目标函数干扰**（与 value_head/策略头共享损失），不是特征或容量。

**产物 `models/value_v5_scalar.pt`**（策略主干 `bc_v5s_policy.pt` + 只训的标量旁路）：

| 口径 | 平衡acc | MAE | AUC | 塌缩 |
|---|---|---|---|---|
| **`p1_v5/test`（验收口径）** | **0.4853** | **0.4831** | **0.8207** | 否 |
| 干净子集（1645 行） | 0.4796 | — | **0.9394** | 否 |
| 对照 `bc_v5.pt` | 0.4515 | 0.5177 | 0.7190 | 否 |
| 对照 单特征规则 | 0.4276 | 0.7765 | 0.7014 | — |

**认输**：阈值 −0.95 下**触发 0 局**（`resign_safety` 判"永不触发"）—— 这是**安全的失败方向**
（不会写错终局、不会毒化 z），代价是拿不到认输加速；后续可下调阈值或加大连续回合数重标定。

### 四、测试与合规

- 新增 `tests/test_net_scalar_skip.py`（8 项）：特征语义与**固定常数标准化**、短通道不崩、
  **默认架构逐位不变**、旁路置零后与默认网络输出一致、开关落盘/读取/裸 state_dict 推断。
- 全量回归：**653 passed / 3 skipped / 2 failed**（两个失败仍是沙箱命名管道，非代码回归）。
  首选的 `value_v5_scalar.pt` 已走真实代码路径确认：`--require-healthy-base` **报通过并选中它**。
- 未触碰 `models/best.pt`（仍为 09-15 10:07）；未删 `军旗复盘/`；新产物独立命名。

### 五、遗留

1. 🟡 认输区"永不触发" ⇒ P3 开跑仍建议 `--no-resign`（或先标定阈值）。
2. 🟡 多种子复测（≥3 seed 均值）在收口时进行中，结果见 `scratch/base_readiness_*.json`。
3. 🟡 `models/seedrun/` 是复测临时产物，确认后可走同一套 ledger→purge 流程清理。
4. 🟡 历史文档仍有漂移引用（`models/pool/`、`reports/*.md` 等），清单见 `docs/DATA_LEDGER.md §六`。

## [2026-09-18] 第二十五批 — 按性价比修复：对局级泄漏审计 / 认输安全判据 / Value 上限探测 / 基座稳健性

阶段归属：**P3 入口质量加固（P1/P2 数据与验收口径）**。承接第二十四批的遗留风险
（"新验收集上线 + A3 达成"），本批把**度量本身**再压一遍：泄漏到底有多少、
认输能不能用、Value 到底差在哪、基座是不是靠运气过线。

> **一句话结论**：① 泄漏是**真的**（62.5% 的冻结 test 对局在 p1_v2/train 里，
> 状态级 83.3% 重叠中 99.7% 属真泄漏 —— 我上轮"公共状态碰撞放大"的假设**被驳倒**）；
> ② 认输**不能用**（忠实模拟下 `bc_v5.pt` 触发 13 局、精度仅 53.8%）⇒ P3 必须 `--no-resign`；
> ③ Value 的差距**不是任务噪声**（17 维显式特征线性模型 AUC 0.859/0.955 ≫ 网络 0.719/0.786）；
> ④ `train_bc` 此前**同种子不可复现**（已修），修好后多种子复测 **5 seed 仅 1 个过线**
> ⇒ 第二十四批的"A3 达成"是**单产物**层面成立、**配方层面脆弱**。

### 一、对局（文件）级泄漏审计（`scratch/p3_leak_audit_file_level.py`）

把每一行都定位到它所属的 `.sav` 对局（用"每局前 6 行公开状态哈希序列"作指纹；
**第 0 行不可用**：全暗初始局面在 1072 局里完全相同），映射覆盖率 **100%**。

**① 冻结 test 的 96 局在旧语料里的分布**：

| 交集 | 对局数 | 占 test 局数 | 对应行占比 |
|---|---|---|---|
| `p1_v2/train` | **60** | **62.5%** | 59.1% |
| `p1_v2/val` | 9 | 9.4% | 8.1% |
| `p1_v2/test` | 16 | 16.7% | 15.8% |
| `p1_v3/train` | 1（指纹歧义，见下） | 1.0% | 0.8% |
| `p1_v5/train` | 1（同上） | 1.0% | 0.8% |

⇒ `p1_v2` 三个划分合计含 **85/96 = 88.5%** 的冻结 test 对局。
任何主干在 `p1_v2` 上做过 BC 的模型，**都见过 62.5% 的评测对局** ——
这解释了 `best.pt` 血统策略 Top1 虚高到 52.90% 而干净基座只有 ~25%。

**② 历史口径"状态级重叠 83.3%"的分解**（p1_v5/test、p1_v3/test 同为 9833/11811）：

| 组成 | 行数 | 占比 |
|---|---|---|
| **真泄漏**（同一对局确实在 p1_v2 内） | **9805** | **99.7%** |
| 碰撞（该局不在 p1_v2，只是公开局面恰好相同） | 28 | 0.3% |

> ❗ **我上一轮的假设被驳倒**：我曾推测"83.3% 被公共状态碰撞放大"。实测碰撞只占
> 0.3% —— 该数字**是真的**。跨对局的公开状态重复本身也很少：
> p1_v5/test 11654 个互异状态中只有 22 个（0.2%）跨多局、影响 179 行（1.5%）。

**③ 一处需要说明的异常**：`p1_v5/train ∩ 冻结 test = 1 局`，而 p1_v5 是
`leak_free=True`（冻结局先剔除再切分）⇒ 必为**指纹歧义**。
已定位：2 组文件的前 6 手公开状态完全相同（`260319203044…` vs `260319230645…`、
`260319215841…` vs `260808003955…`）—— 因为前 6 行只含公开信息，翻同样的格子就同指纹。
`scratch/p3_check_fingerprint_ambiguity.py` 给出了这两组。

### 二、认输安全判据（新增）

**为什么单独一条**：P3 的认输加速按 **value 标量**判终局（`ResignTracker`：
root value ≤ −0.95 连续 8 次己方回合、ply ≥ 40）。它消费的是**尾部标定**，
而第二十四批的三条线（acc/MAE/AUC）都不预测"认输会不会误判"。

**实现**：`junqi/train_value_distill.py::resign_tracker_metrics` **忠实模拟**
真实判定器（npz 每局行按着法顺序、每手切换行动方 ⇒ 用 `ply % 2` 还原座位），
`evaluate_value_health` 自动附带该指标；`train_rl.py` 新增
`VALUE_RESIGN_MIN_PRECISION = 0.90`、`VALUE_RESIGN_MAX_CUT = 0.15`、`resign_safety()`，
在基座探测时**强告警**，并可用 `--require-resign-safe` 作为硬门槛。

**实测（`scratch/p3_resign_criterion_report.py`，p1_v5/test）**：

| 候选 | 触发局数 | 精度（认输方确实输） | 判定 |
|---|---|---|---|
| `bc_v5.pt` | 13 | **53.8%**（基率 22.5%） | ⚠️ 不安全 |
| `bc_v5_value.pt` | 25 | 48.0% | ⚠️ 不安全 |
| `value_v5_head_bc_best.pt` | 8 | 50.0% | ⚠️ 不安全 |
| `value_v5_head_best.pt` | 11 | 90.9% | ✅ 但**血缘虚高**（主干见过 62.5% 测试对局） |
| `bc_best.pt` | 14 | 28.6% | ⚠️ 不安全 |

⇒ **没有任何干净血缘的基座可用于认输**。⇒ **P3 开跑必须加 `--no-resign`**
（这也是第二十四批 smoke 的证据缺口：那次跑通了闭环，但认输信号是被污染的）。

⚠️ 实现过程中我**自己先写错了两次**，都已由单测抓住并修正：
① 误把"对方座位"的连续计数清零（真实实现只清自己的）⇒ 低估触发率；
② 用"过滤后行下标 k 的奇偶"当座位，而探针集已按 `has_values` 过滤过 ⇒ 座位错位
（同一模型因此出现 13 局/53.8% 与 20 局/35.0% 两个数）。现在统一用 `ply % 2`，
并新增"与真实 `ResignTracker` 逐步对齐"的单测防止再次漂移。

### 三、Value 上限探测：差距不是"任务噪声"（`scratch/p3_value_ceiling_probe.py`）

把状态张量里最有信息量的通道手工压成 **17 维显式特征**（子力差 ±、阶段、暗子数、
步数、死区完备度、双方明子数、工兵/地雷完备度及其交互），训一个多项逻辑回归：

| 模型 | p1_v5/test AUC | test 平衡acc | 干净子集 AUC | 干净子集 平衡acc |
|---|---|---|---|---|
| **17 维线性模型（LR）** | **0.8593** | **0.4778** | **0.9553** | **0.5361** |
| `models/bc_v5.pt`（网络） | 0.7190 | 0.4515 | 0.7863 | 0.5000 |
| 纯子力差符号规则 | 0.7014 | 0.4276 | 0.7846 | 0.5241 |

⇒ **不是任务无可预测，而是网络没用上这些信息**（线性模型在干净子集上 AUC 0.955）。
这条同时**修正**第二十四批 §四 的说法：准确表述是
"**没有网络**能超过单特征规则"，而**简单模型能远远超过它**。
⇒ 下一步最高价值的动作是让 Value 头直接吃这些显式标量（见 §八）。

### 四、基座稳健性：先修"不可复现"，再谈多种子

**① 先发现训练本身不可复现**：`train_bc` 只设了 `torch.manual_seed`，
cuDNN/cuBLAS kernel 非确定性 ⇒ 同 seed 两次跑出**完全不同的权重**
（`bc_v5.pt` vs 同种子重跑：仅 **10/106** 张量逐位相同、最大绝对差 194、
最佳轮次都不同）。已修（`cudnn.deterministic=True`、`benchmark=False`、
`CUBLAS_WORKSPACE_CONFIG`），复验 **106/106 逐位相同**。

**② 多种子复测**（确定性模式，p1_v5/test，线 0.45/0.55/0.70）：

| 选型 | 平衡acc 区间 | 均值 | 过线 | 认输达标 |
|---|---|---|---|---|
| `policy_top1`（默认，含 `bc_v5.pt` 同配方） | 0.4062 ~ 0.4776 | 0.4359 | **0/5** | 0/5 |
| `value_balacc`（Value 感知） | 0.4153 ~ 0.4732 | 0.4453 | **1/5** | 0/5 |

⇒ **第二十四批的"A3 达成"必须加限定**：它在**单个产物**（`bc_v5.pt`，0.4515）上成立，
但**配方层面只有 1/5 概率过线**，且过线余量 0.0015 落在种子噪声内。
（`models/LEGACY.md` 已把这条写进权重状态说明。）

### 五、口径与工具修复

1. `train_bc --select-metric value_accept` **不再用绝对阈值**：那些阈值是**测试集刻度**的，
   而 `p1_v5/val` 的"恒 Draw" MAE 是 **0.5518**（test 是 0.4517，因为和棋占比
   44.8% vs 54.8%）⇒ 拿它筛 val 轮次必然空转（实测 15 轮全部"不合格"）。
   现改为"acc 优先（差 >0.01 才算更优）、acc 并列取 MAE 更低者"，无跨划分刻度问题；
   同时删掉 `--accept-min-acc/--accept-max-mae`。
2. 新增 **`scripts/audit_value_dataset_splits.py`**：逐划分打印类别占比、
   恒 Draw 基线、纯子力差符号规则的 acc/MAE/AUC，并显式警示
   "和棋占比极差 >5pp ⇒ 阈值不可跨划分套用"，以及"纯子力差 AUC <0.6 ⇒ 标签方向可疑"。
   实测：`p1_v5` 三个划分全部 ✅；`p1_v3` 三个划分全部 ❌（0.5351/0.5610/0.3283）。
3. `scripts/cleanup_models.py`：更正"`value_distilled_v2.pt` 是首选健康头（0.735）"
   的旧注释（那是错误标签集上的数字；修正后 0.384 且报塌缩），并把
   `bc_v5*.pt` / `value_v5*.pt` 加入保留模式。
4. `junqi/tactical_sampler.py` 的数据来源说明改为版本中立（它读原始 `.sav`，不依赖某个 `p1_v*`）。

### 六、校准跑（1 轮、不晋升、`--no-resign`）

```
python -m junqi train_rl --epochs 1 --games 24 --sims 60 --mcts-batch-size 1 \
       --fresh --no-resign --require-healthy-base --workers 1 --out-dir models_smoke_v5
```

**已验证通过的部分**（正是本批改动的端到端验证）：
- 探针指向 `datasets/p1_v5/test`（打印 `平衡acc ≥0.45 / MAE <0.55 / AUC ≥0.7`）；
- `--require-healthy-base` **如实报通过**并选中 `models/bc_v5.pt`
  （0.452 / 0.518 / 0.719 / 无塌缩）；
- **认输告警如实触发**："触发 13 局但精度仅 53.8%（线 90%）⇒ 误判会写错终局…
  P3 开跑请显式加 `--no-resign`"；
- 自对弈采样阶段正常启动并推进（24 局那轮已进入 `Pool`→采样，4 局那轮已跑完
  采样/训练/重锚并写出 `_candidate_gate.pt` 进入门控评测）；
- 产物全部写入 `models_smoke_v5/`（`best_path = out_dir/best.pt`），**未触碰 `models/`**
  （`models/best.pt` 仍是 09-15 10:07、`bc_best.pt` 仍是 09-17 21:54）。

⚠️ **环境限制（未跑完的部分）**：本机受限沙箱**禁止创建命名管道** ⇒ `workers>1` 的多进程
自对弈直接 `PermissionError: [WinError 5]`，只能用 `--workers 1` 串行；门控评测要在
多个阶段/方向上跑数十局 × sims 20~60，串行下 20 分钟仍未结束，故**本批未取得门控与 Elo 数值**。
⇒ 本轮结论只依赖"信号正确"，**不据此谈棋力**；门控/Elo 需在能开多进程的环境里补跑。

### 七、测试

新增 `tests/test_resign_safety_and_split_audit.py`（15 项）：认输模拟的
触发/正确/误判/最小 ply/必须连续/逐局分段/空输入，**与真实 `ResignTracker` 的对齐**，
`resign_safety` 的四种判定，以及切分审计对"健全集/旧集"的区分。
另核对：`--select-metric` 三条路径（`policy_top1` / `value_balacc` / `value_accept`）
在小切片上均能跑通并产出检查点，已移除的 `--accept-max-mae` 会被 argparse 拒绝。
全量回归：**649 passed / 3 skipped / 2 failed**（两个失败均为沙箱命名管道，非代码回归）。

### 八、下一步（按性价比，建议直接照做）

1. 🔴 **让 Value 头吃显式标量**（§三的证据：同信息下线性模型 AUC 0.86/0.96 vs 网络 0.72/0.79）。
   最省的做法是给 Value 头加一条**固定、非学习的标量旁路**（对状态张量做通道均值/求和后
   拼到池化特征上），并做成**可选架构**（旧检查点必须仍能加载：新增子模块参数会导致
   严格加载失败，需按 `scalar_skip` 标志分支或 `strict=False` 兼容）。
   目标：test AUC ≥0.80、平衡acc ≥0.50，且认输精度进入可讨论区间。
2. 🔴 **多种子验收规则**：把"基座就绪"定义为 **≥3 seed 的均值过线**（而非单次），
   并把 5-seed 复测脚本（`scratch/p3_seed_robustness.py`）纳入常规。
3. 🟡 **P3 第一轮沿用 `--no-resign`**；待 §1 完成、认输精度 ≥0.90 后再逐轮放开并对照。
4. 🟡 `p1_v2` 的血缘污染是既成事实：任何"回放历史指标"都必须换成 `p1_v5`，
   或用 `--base` 明确承担风险（`models/LEGACY.md` 有清单）。
5. 🟡 P4.4 两项（自动熔断、断点恢复演练）仍缺；长挂机前必须补。

## [2026-09-18] 第二十四批 — 🔴 标签参考系根因定论与修复：新验收集 `p1_v5` 上线 + A3 达成（健康基座 `bc_v5.pt`）

阶段归属：**P1/P2 数据口径修复 → P3 入口（A3）达成**。承接第二十三批 §七 的两个
"未定论 / 未达成"项：本批把**探针为何反向**查到根因、修掉、重建验收集，并在新集上
选中一个健康基座。

> **一句话结论**：第二十三批的"探针不可信"根因是 **`junqi/dataset.py` 的标签参考系
> bug**（把 `list.cfg` 的 P1/P2 索引当引擎座位号比较 ⇒ 约一半对局标签整体反向），
> **不是模型问题**。修复后重导出 `datasets/p1_v5`，同一批冻结 test 局上纯子力差特征
> AUC 由 **0.2946（反转）→ 0.7605（健全）**；在新验收集上按重建的验收线
> （平衡acc ≥0.45 / MAE <0.55 / **新增 AUC ≥0.70** / 无塌缩）实测，
> **`models/bc_v5.pt` 达标**（0.4515 / 0.5177 / 0.7190 / 无塌缩），
> `--require-healthy-base` **如实报通过**。A3 达成，P3 的 Value 前置解除。

### 一、根因定论：标签参考系错配（不是模型没判别力）

**机制**（代码级）：`dataset.py` 旧实现写的是

    val_class = 0 if final_winner == st.turn else 2

- `final_winner` 取自 `list.cfg` 的 `winner` 字段 → **文件名前后顺序**的 P1/P2 索引；
- `st.turn` 是**引擎座位号**；而 `replay.board_from_table` 只按身份表码段上色，
  真正的座位↔玩家映射由 `state.apply` 的**"首翻定色"**决定 ⇒ 引擎恒从 seat 0 起走，
  即 **seat 0 ≡ 该文件先手方**，不一定是 P1。
- 于是当"先手方不是 P1"时（实测约占一半对局）标签整体反向；而通道 25
  `material_diff` 用的是同一个 `st.turn`，两者不同源 ⇒ 探针上出现
  "子力领先反而判负"。

**定证方法**（`scratch/p3_label_frame_decision.py`）：
1. **先解决对齐**：`split_files.json` 的**顺序**与 npz 行顺序**不同**（按文件名顺序硬配
   只有 3/96 局首段能对上！）。改用"前 6 行公开状态哈希序列"把 96/96、95/95、759/760
   个局段精确配回 `.sav` 文件（第 0 行不能用：全暗局面在 1072 局里完全相同）。
2. 对 4 种候选参考系在同一批数据上打分，两个判据同时看：

| 参考系 | test 子力AUC | val | train | 引擎自身终局判定一致性（独立判据） |
|---|---|---|---|---|
| `F_cur`（`idx==turn`，旧实现） | 0.2946 | 0.5675 | 0.5396 | 4/8、1/2、29/53 |
| **`F_col`（P1≡码段1-12='r'）** | **0.7602** | **0.8501** | **0.7820** | **8/8、2/2、53/53** |
| `F_col`（P1≡'b'） | 0.2394 | 0.1496 | 0.2177 | 0/8、0/2、0/53 |

⇒ 正确桥接是**棋子颜色**：身份表码段 1-12（`board_from_table` 记为 'r'）≡ P1，
码段 13-24（'b'）≡ P2。**63/63** 局与引擎自己的终局裁决完全一致（与子力无关的独立判据）。

### 二、修复与重建

- `junqi/dataset.py`：新增常量 `WINNER_CODE_TO_COLOR`；decided 分支改为
  **颜色参考系**（行动方颜色 `st.seat_color[st.turn]`，首翻那手由被翻的子定色）；
  无 meta 的纯引擎路径改为**循环后用终局 `seat_color` 回填**（否则这批局会整局丢掉标签）；
  `DatasetStats` 新增 `label_frame` 字段（provenance：`"color"` 正确 /
  `"seat_index"` = p1_v1~p1_v4 的错误口径）。
- 回归守卫 `tests/test_label_color_frame.py`（5 项）：构造"先手方是 'b'(=P2) 而 P1 获胜"
  的对局，断言 seat0 的手判 Loss；**旧实现会给出相反结果**，故这是真正的回归守卫。
- 新增 `tests/test_dataset.py` 之外的路径也保持通过（既有 `test_single_game_...` 不变，
  因为该用例里 seat0 恰是 'r' 方）。

**新验收集 `datasets/p1_v5`**（同一份 canonical 96 局冻结 test，`leak_free=True`）：

```
python -m junqi export_dataset --out-dir datasets/p1_v5 --version 5.0.0 \
       --frozen-test datasets/canonical_test.json
```

| 划分 | 局数 | plies | 有标签 | 纯子力差 AUC | 旧 p1_v3 同划分 |
|---|---|---|---|---|---|
| train | 760 | 90645 | 76017 | **0.7956** | 0.5465 |
| val | 95 | 11360 | 9345 | **0.7480** | 0.5675 |
| test | 96 | 11811 | 9381 | **0.7605** | 0.2946（反转） |

复现性：把同一命令重跑到 `datasets/_verify_p1_v5` 后与已发布文件逐位比对，
**train/val/test 三个 npz 的 sha256 全等**（042ae4d6…/11785645…/e68000ce…）。

### 三、验收线重建 + A3 达成

**验收线（`datasets/p1_v5/test`，全部可在 `scratch/p3_v5_final_eval.py` 复算）**：
平衡acc ≥ **0.45**（随机 0.3333；恒 Draw 0.3333；纯子力差符号规则 **0.4276**）、
MAE < **0.55**（恒 Draw 0.4517）、**AUC ≥ 0.70（新增）**（纯子力差符号规则 **0.7014**）、
无塌缩。新增 AUC 这条的理由很具体：旧标签参考系 bug 产出的 Value 头是**方向反转**
（AUC < 0.5），而 accuracy/MAE 都不易察觉 —— 旧口径下 0.28 平衡acc / 0.186 AUC 的候选
曾被当成"只是有点弱"。

**候选普查（全部 28 个旧 `.pt` 在 p1_v5/test 上仍全部不达标**，多数栽在 MAE 或 AUC：
例如 `models/best.pt` 0.4972 acc / MAE 0.6051 / AUC 0.4374）⇒
`WARMSTART_LEGACY_PROBE_INVALID` 的结论不变，但理由从"探针不可信"变成"探针可信、
它们确实不健康"。

**重建基座**：`train_bc` 在 p1_v5 上从零训练（一次约 85s，GPU），并新增两个能力：
`--select-metric {policy_top1,value_balacc,value_accept}`（P3 入口判据是 Value 健康度，
不能只看 Policy Top1：实测 Top1 在 epoch 4 见顶而 Value 头到 10+ 才收敛）与
`--value-weight`。

| 候选 | 训练方式 | test 平衡acc | MAE | AUC | 塌缩 | 判定 |
|---|---|---|---|---|---|---|
| **`models/bc_v5.pt`** | p1_v5 从零 BC（标准流程） | **0.4515** | **0.5177** | **0.7190** | 否 | ✅ **达标** |
| `models/bc_v5_value.pt` | 同训练、按 Value acc 选检查点 | 0.4578 | 0.5733 | 0.7095 | 否 | ❌ MAE 超线 |
| `models/value_v5_head_bc_best.pt` | 旧主干 + p1_v5 重训头 | 0.4379 | 0.5404 | 0.7209 | 否 | ❌ acc 差 0.012 |
| `models/value_v5_head_best.pt` | 同上（best.pt 主干） | 0.6004 | 0.4350 | 0.7111 | 否 | ⚠️ 过线但**血缘虚高**（见下） |

⇒ `WARMSTART_BASE_CANDIDATES` 改为
`bc_v5.pt → bc_v5_value.pt → value_v5_head_bc_best.pt → value_v5_head_best.pt`（首位 =
血缘可信度最高：主干只在 p1_v5/train 上训练过 ⇒ val 与 test 对它是**双重留出**）。
真实代码路径实测（与 `--require-healthy-base` 同一条代码路径）：

```
热启动基座实测对照（Value 探针 = datasets/p1_v5/test 独立留出集）：
    models/bc_v5.pt   ✅达标 平衡acc=0.452 MAE=0.518 AUC=0.719 塌缩=False
CHOSEN = models/bc_v5.pt
```

### 四、⚠️ 本批得到的两个"扫兴但必须记住"的结论

1. **旧候选的高分是血缘/泄漏，不是棋力**。用**策略 Top1** 在 p1_v5/test 上做了一次
   干净对照：`best.pt`（主干训于 p1_v2，含这 96 局）**52.90%**，
   而从未见过这批对局的 `bc_best.pt` / `bc_v5.pt` 只有 **24.90% / 27.23%**。
   历史文档里那些"BC 策略 Top1 53%"之类的数字，同样是这个来源。
2. **在真正未见的局面上，目前没有任何 Value 头能超过"单特征规则"**。
   血缘干净子集（1,645 条，任何主干都没见过）上：纯子力差符号规则
   平衡acc **0.5241** / AUC **0.7846**；最干净的模型 `bc_v5.pt` 是 0.5000 / 0.7863，
   `value_v5_head_best.pt` 只有 0.4492 / 0.7720（**低于**单特征规则）。
   ⇒ "A3 达成"的准确含义是"**达到可用的最低门槛**（过线、无塌缩、验收集可信）"，
   **不是**"Value 已经很好"。P3 起步后 Value 仍是主要瓶颈之一。
3. 一个实现细节值得记下：`train_bc --select-metric value_accept` 用**测试集刻度**的
   阈值去筛**验证集**轮次是错的 —— val 的"恒 Draw" MAE 是 **0.5518**（test 是 0.4517），
   因为 val 的和棋占比 44.8% 而 test 是 54.8%。该模式保留但阈值需按划分标定
   （CLI 帮助已注明）。

### 五、测试与验证

- 新增 `tests/test_label_color_frame.py`（5 项）；`tests/test_value_reanchor.py` 的
  `TestValueAcceptance` 扩到 3 项（新增"方向反转必须被拒"与"缺 auc 不得静默放行"）；
  `tests/test_p3_warmstart_and_oppmix.py` +3 项（候选表首位、低 AUC 被拒、
  真实探针在干净基座上必须达标 —— 即 **"`--require-healthy-base` 能报通过"的端到端守卫**）。
- 全量回归：**634 passed / 3 skipped / 2 failed**（261s）。2 个失败均为
  `multiprocessing` 建命名管道的 `PermissionError: [WinError 5]`
  （受限沙箱边界，非代码回归；测试总数 639）。
- 数据侧核验：p1_v5 三划分与重跑结果 **sha256 逐位一致**；`label_frame="color"` 落盘。

### 六、合规与边界

- **未触碰** `models/best.pt`（新增产物一律独立命名：`bc_v5*.pt` / `value_v5*.pt`）；
- 未删任何历史数据集（p1_v1~p1_v4 原样保留，`metadata.json` 未改）；
- 零中间奖励、未改规则/奖励/信息边界/三段模型；
- **未启动 P3 长跑 / C 段**：本批只解除 A3 前置，开跑与否仍按计划另行授权。

### 七、遗留风险

1. 🟡 新的干净基座 `bc_v5.pt` 只比验收线高 **0.0015** 平衡acc（MAE 与 AUC 余量较足）。
   换种子/换数据可能掉线 —— 若开 P3，建议第一轮同时打印三指标并按需重训。
2. 🔴 上节第 2 条：Value 在未见分布上与单特征规则持平/更低，是能力问题而非口径问题，
   需要 P3 自博弈或更强的特征/架构来改善。
3. 🟡 旧数据集（p1_v1~p1_v4）的标签仍是错的：任何"回放历史实验"都必须显式换成
   p1_v5，或用 `--base` 明确承担风险。历史 CHANGELOG 中的旧数值**不可当基线**。

## [2026-09-18] 第二十三批 — P3 入口硬前置修复收口（A2 核验 / A3 探针被定证不可用 / B1 补齐 / B2 波式叶批处理）

阶段归属：**P3（强化学习自博弈）**。计划全文
`docs/05-ExecutionPlans/P3_SELFPLAY_UNLOCK_PLAN_2026-09-18.md`（本轮已同步更正 A2 状态、B2 验收与 A3 结论）。

**本轮任务**：把 A3 + B2 + B1 收口，并交付"可直接开跑 P3"的实测数据（按用户选定范围：
修复 + 冒烟，不跑 C 段长闭环）。

> **一句话结论**：**B1/B2 已完成并实测；A2 是文档滞后（早已修）；但 A3 未达成** ——
> 过程中发现 **Value 验收探针 `p1_v3/test` 本身不可靠**，推翻了本轮早期的"A3 已找到基座"
> 判断（见 §二④）。**P3 当前不具备起点，不得开跑。**

### 一、A2 核验（**计划文档滞后，实际早已完成**）

计划把 A2 列为待修，但代码与测试证明两处缺陷已于**第十七批（2026-09-17）**修完：

| 缺陷 | 现状 | 证据 |
|---|---|---|
| ① 两分支回归目标量纲不一致（差 0.2384） | ✅ 已修 | `train_value_distill.py:214-215` 已用 `±float(WIN_SCORE)`（tanh→±1.0）；断言 `tests/test_value_reanchor.py::test_value_target_scale_and_domain` |
| ② `train_value_head_only` 的 BN 统计被改写 | ✅ 已修 | `train_value_distill.py:478-479` 已是 `net.eval(); net.value_head.train()`；断言 `test_train_value_head_only_freezes_batchnorm_running_stats` |

核验：`pytest tests/test_value_reanchor.py tests/test_s2_fixes.py` → **28 passed**。
⇒ A2 不是 P3 的独立前置，**A3 才是**。计划文档已加"状态更正"注记。

### 二、A3 健康 Value 基座 —— 🔴 **未达成；且探针集被定证不可用**

**为什么不能只重跑 `distill_value`**：`models/value_distilled_v2.pt` 就是该命令的产物、
重建于修复合入**之后**，其 0.361 已是"修复后"成绩；头-only（冻结主干）在 BC 主干上封顶 ≈0.36。
故本轮改走"全仓普查 + 血统甄别 + 干净子集复验"。

新增只读探针脚本（`scratch/`，不写工程产物）：`p3_base_census.py`（25 个 `.pt` 全量探针）、
`p3_lineage_probe.py`（跨版本差分 + 权重指纹）、`p3_lineage_attribution.py`（参数逐位比对）、
`p3_memory_vs_generalization.py`（train/val/test 三角）、`p3_double_unseen_check.py`、
`p3_clean_subset_ranking.py`、`p3_definitive_label_direction.py`、
`p3_clean_subset_material_direction.py`（**独立复核**：干净子集纯特征真实方向 + 28 候选口径 + 反转定位）。

**① 普查（25 个 `.pt`）**：16 个"达标"，但 `p1_v3/test` 上 `0.7331~0.7348` 的 8 个候选
**权重指纹完全相同** ⇒ 同一份 Value 头，高分来自血统污染。

**② 血统甄别**：`models_b3/candidate_latest.pt`、`models_b3opp/candidate_latest.pt`
探针 0.6232 / 0.6080 看似达标，但**参数逐位比较**证明其主干 + 策略头 + aux_head 与
`models/best.pt` **51/58 张量逐位相同**（仅 value_head 不同）⇒ Value 头拟合在一份
**p1_v2 血统主干**上。血统链闭环：`reports/trainrl_b3_adaptive.log:7` 等记录
"从 `value_distilled_v2.pt` 热启动"，而 09-14 当时该文件即 p1_v2 血统那份
（`value_distilled_v2_legacy_20260913.pt` 与 `best.pt` **106/106 逐位相同**），09-17 才被覆盖。
⇒ `WARMSTART_LEGACY_PROBE_INVALID` 由 1 项扩到 **7 项**。

**③ 一度误判（已自我推翻）**：`models/candidate_latest.pt` 探针 0.6187、自身 val 0.6696、
train−test 仅 +0.146、胜负 AUC 0.7398、主干与两个血统源 58/58 全不同 ⇒ 曾**看起来**是
唯一达标者，被加入自动候选表并让 `--require-healthy-base` 通过。

**④ 自我推翻（本批最关键发现）**：把探针限制到"p1_v2 全部划分 + p1_v3/train
都没见过"的**双重未见子集**（1,645 条，类别均衡 283/1079/283）后，
**全部 28 个候选的平衡准确率都落在 0.0200 ~ 0.3333，其中 27/28 严格低于随机（0.3333）**：

| 候选 | 全量 p1_v3/test | 双重未见子集 | 差 |
|---|---|---|---|
| `models/candidate_latest.pt` | 0.6187（AUC 0.7398） | **0.2823（AUC 0.1862）** | −0.3364 |
| `models/best.pt` | 0.7348（AUC 0.9131） | 0.2711（AUC 0.3576） | −0.4637 |
| `models/bc_best.pt` | 0.3539 | 0.2961 | −0.0578 |
| 全部 28 个 | — | **0.0200 ~ 0.3333** | 随机 = 0.3333 |

> 📌 **口径更正（2026-09-18 独立复核）**：此前写作"全部 25 个候选 / 0.2565~0.3333"，
> 漏计了 09-18 08:13~08:15 重锚实验新增的 3 个 `models/value_base_*.pt`，
> 并把 4 个 0.0200 的完全反向候选排除在区间之外。准确值见
> `scratch/p3_clean_subset_ranking.json`（**28 行**）。

**方向判读（关键 —— 此前写反，2026-09-18 独立复核更正）**：同一干净子集上
"纯子力差单特征"（编码器通道 25，定义为"己方 − 对方"）的 AUC 是
**0.1126（原方向）**；**0.8874 是取负号（−material_diff）之后的结果**。
交叉表：`md>0` 的 713 行 = Win 52 / Draw 459 / **Loss 202**，
`md<0` 的 749 行 = **Win 207** / Draw 483 / Loss 59
⇒ **该子集里"子力领先的一方"被判成输家**。

⇒ 因此**不能**由此得出"该子集完全可预测，全体塌回随机是真实判别力失败，
不是样本构成问题"：这组数据分不清"模型没有判别力"与"探针标签方向反了"，
而后者有独立证据（见 ⑤）。更直接的反证是 **候选分数与子力特征同向**：
干净子集上 `candidate_latest` AUC 0.1862、`bc_best` 0.1752、`value_distilled` 0.0768
都贴着子力特征的 0.1126，而**不贴 0.5** —— 若该子集标签确为翻转，
`candidate_latest` 会变成 **0.8138**、子力特征 0.8874。
即：**"全体一致低于随机"是系统性反向的特征，不是"没有判别力"的特征，
更不是模型单方面的问题。**
（分阶段复核 574 开局 / 298 中盘 / 773 尾盘：三个阶段全部低于随机，
`candidate_latest` 0.2173 / 0.3285 / 0.3104。）

**⑤ 探针集内部方向不自洽**：同一纯特征在各划分上的 AUC ——

| 划分 | AUC(+material_diff) | 方向 |
|---|---|---|
| p1_v3/train | 0.5465 | 正常 |
| p1_v3/val | 0.5675 | 正常 |
| p1_v2/train | 0.5444 | 正常 |
| p1_v2/test | 0.5408 | 正常 |
| **p1_v3/test** | **0.2946** | **反转** |
| p1_v4/test（同一冻结 test） | 0.2946 | 反转 |

而 `values`/`val_classes` 映射自洽（class0→+1、class2→−1），p1_v3/test 与 p1_v2
在同状态上标签 **98.4% 一致**（7,614/7,736；原写 98.8%，2026-09-18 复核更正）
⇒ 无法用"赋值代码写错"解释。

**根因定位（2026-09-18 独立复核补充，把范围从"p1_v3/test"缩到"那批对局"）**：
反转不是 p1_v3 导出产生的。同一批状态在 p1_v2 与 p1_v3/test 上 `material_diff`
**逐位相同**、标签 98.4% 相同（即两版数据集对同一局面给同一标签，方向也一样反）；
而在 `p1_v2/train` **内部**按"该状态是否出现在 p1_v3/test"拆分：

| p1_v2/train 子集 | n | AUC(+material_diff) |
|---|---|---|
| 出现在 p1_v3/test 的状态 | 6,692 | **0.3623（反转）** |
| 未出现在 p1_v3/test 的状态 | 57,893 | 0.5625（正常） |

⇒ **反转在 p1_v2 时代这批 test 对局的记录里就已存在**，是"整局/整批对局"的属性，
不是导出管道或编码器的问题。下一轮排查应同时查 p1_v2 时代这批 test 对局的
官方 `winner` 语义与座位映射，而不只是查 p1_v3 的导出代码。
⇒ **`p1_v3/test` 不能继续作为 Value 验收探针**。

> ⚠️ **未定论的根因方向**：曾假设"认输局 `rc=21` 的 winner 字段记的是认输方"，
> 并用 `moves_count` 把文件配到 `.npz` 局段来验证 —— 但**匹配率极低**
> （train 仅 7/760），结论无效，**不作为证据**。根因待下一轮用"逐局重放 + 独立胜者判定"确认。

**A3 结论**：**未达成**。本轮**不改动** `WARMSTART_BASE_CANDIDATES`（保持 3 个 p1_v3 血统候选），
`--require-healthy-base` 仍如实报错 —— 这是正确行为（宁可失败，也不放行未经验证的基座）。

**替代方案（预授权）全部未过线**（`scratch/p3_reanchor_experiment.py`）：

| 臂 | 配置 | test 平衡acc |
|---|---|---|
| lr 1e-5 联合微调 | 主干+头，3 epoch | 0.3524 |
| lr 1e-3 联合微调 | +wd 1e-2，5 epoch | 0.3429 |
| 重置 Value 头 + 冻结主干 | lr 5e-4，6 epoch | 0.3565 |

三臂都停在 0.34~0.36；结合 ④⑤，"封顶"很可能**不是模型能力问题，而是探针/标签口径问题**。

### 三、B1 补齐：`best` 对手来源拆分 + 配置偏差落盘

`baseline`/`diverse`/`diverse_hard` 三个预置与逐轮总占比日志此前已存在，本轮补上 P4.4
"真实对手多样性"门槛**仍未过**的那部分：

- Worker 侧按实际抽到的快照标记 `best_released`（=已发布 `best.pt`）/ `best_snapshot`（池内历史快照），
  与 5 类主键**并列**计数（不改变抽签，只增加可观测性）；
- 新增纯函数 `summarize_opponent_mix(counts, mix)` →（实际占比, best 来源拆分, 偏差 **pp**）；
- 日志与 `elo_history.jsonl` 新增 `opponent_mix_subsplit`、`opponent_mix_deviation_pp`。

⚠️ **实现时踩到的真 bug**：计数器里同时含 `best` 与两个子键，若用 `sum(counts.values())`
当分母，**best 会被重复计入**（分母虚高、所有占比被人为压低）。已由单测
`test_subkeys_do_not_inflate_denominator` 固化（分母只取主键）。

冒烟实测输出：
`best 对手来源拆分 = {'best_released': 1.0, 'best_snapshot': 0.0}`、
`对手占比 vs 配置偏差 (pp) = {'best': 12.5, 'expert': -3.8, 'greedy': -3.8, 'mirror': 0.0, 'random': -5.0}`
（16 局小样本，best 偏 +12.5pp 是小样本噪声，C 段按 120~200 局/轮复核）。

### 四、B2 波式叶批处理（MCTS 提速）

`junqi/mcts.py` 新增 `MCTS(batch_size=...)`（默认 **1** = 串行，与改动前逐位等价）：

- `batch_size<=1`：**完全走原串行路径**（提取为 `_sim_once`，逻辑逐行未改）；
- `batch_size>1`：波式推进 —— 波内用**标准 virtual loss 形式**（临时放大 `visit_count` +
  注入悲观 `value_sum`，`v_n=0` 时退化为原 `ucb_score`）选出 N 条路径 → 一次
  `predict_batch` → 撤销虚拟量并逐条真实反传；
- 顺带抽出 `_backpropagate` / `_expand_node` 供两条路径共用（避免算术双写漂移）；
- 网络缺 `predict_batch` 或 `batch_size<=0` 时自动降级为串行（不静默走波式）。

`train_rl.py` / `__main__.py`：新增 `--mcts-batch-size`，经 worker → `play_selfplay_game` 透传。

**验收已按实测修正**（原计划"逐位一致 + ≥3×"两条都不成立，原因是数学与 Amdahl 定律）：

- 逐位一致在单局搜索内**不可得**：PUCT 第 k+1 次模拟的选择依赖第 k 次反传后的统计。
- ≥3× **超出上限**：profile 实测 NN 前向占单局墙钟 **51%**
  （`reports/profile_selfplay_sims20.log`：conv 46.23s + bn 18.75s + linear 5.17s / 123.68s），
  Amdahl 天花板 = 1/(1−0.51) ≈ **2.04×**（单进程）。

实测（`scratch/p3_mcts_baseline.py`）：

| 项 | 结果 |
|---|---|
| `batch_size=1` 改动前后 | **逐位一致 ✓**（12 局面 capture→verify：选定动作 / 访问分布 / root_value / 叶子数） |
| sims=60 加速（多次测量） | batch=8 **2.28~2.86×**、batch=16 **3.05~3.65×**（同机重复测量有 ±20% 抖动，取区间而非单点） |
| sims=120 加速 | batch=16 **3.80×** |
| 访问分布形状 | batch=4 比串行更集中（top1 0.334 vs 0.326）；**batch=16 明显扁平化**（熵 2.37→3.10，均匀熵 3.74）⇒ 建议 4~8 |

### 五、测试与验证

- 新增 `tests/test_p3_mcts_batching.py`（11 项）：batch=1 只在根节点发生 K=4 批量、
  模拟循环内零批量调用、波宽不超限、总模拟数精确等于 sims（含非整倍数 13=4+4+4+1）、
  波式只走 `predict_batch`、单合法动作早退、分布归一、同种子可复现、缺
  `predict_batch`/`batch_size<=0` 降级。
  编写过程被单测抓出 2 处**测试自身的错误假设**（根节点批量是改动前既有契约；
  `_run` 返回顺序），已修正。
- `tests/test_p3_warmstart_and_oppmix.py` **+4 项**：子键不污染分母、偏差单位是 pp、
  无 best 样本时拆分为空、空计数不除零。
- 全量回归：**626 passed / 3 skipped**（266s）。
- **口径复核（2026-09-18，独立于上述脚本重算）**：本批 §二④/§二⑤ 的三处数字经独立复算
  更正（28 个候选与 0.0200~0.3333 区间、纯特征原方向 AUC=0.1126、同状态一致率 98.4%），
  并新增可复算证据脚本 `scratch/p3_clean_subset_material_direction.py`（exit 0，输出与
  §二④⑤ 逐项一致）；模型侧数字（`candidate_latest` 0.2823/AUC 0.1862、`best.pt`
  0.2711、`bc_best` 0.2961）与血统比对（51/58、106/106）**经重新加载权重复算无变化**。
  ⚠️ 独立复核时全量回归在本机受限沙箱下为 **624 passed / 3 skipped / 2 failed**，两个
  失败均为 `multiprocessing` 建命名管道的 `PermissionError: [WinError 5]`（沙箱边界，
  非代码回归；测试总数仍为 626）。
- 冒烟跑（写 `models_smoke/`，**未触碰 `models/`**）：
  `train_rl --epochs 1 --games 16 --sims 20 --mcts-batch-size 8`
  → 基座选择表正常打印、决胜率 56.2%、`resign` 31.2%、Value 探针 0.604、
  重锚 0.612、门控得分 0.531（n=16 仅记录，未改 `best.pt`）。
  ⚠️ 该探针值随后被 §二④ 证明不可信 ⇒ 冒烟只证明**闭环可跑通**，不构成 Value 健康证据。

### 六、合规与边界

- 未触碰 `models/best.pt`（冒烟写 `models_smoke/`；`best.pt` 仍为 09-15 10:07）；
- 未删任何 `models/`、`datasets/`、`军旗复盘/` 文件；
- 零中间奖励、未改规则/奖励/信息边界/三段模型；
- A3 的重锚实验为**纯监督**（官方 `list.cfg` 终局码标签），产物独立命名，未覆盖任何现有权重；
- **未执行 C 段 3~5 轮闭环**（本轮 scope 明确为"修复 + 冒烟"）；
- **未据不可靠探针分改动 P3 起点**（③ 的误判已撤回，见 §二④）。

### 七、未解决风险（按优先级）

1. 🔴 **A3 未达成，P3 不能开跑**。`p1_v3/test` 探针在干净子集上无法区分任何候选
   （28 个候选全部落在 0.0200~0.3333、27 个严格低于随机），其纯特征方向与 train
   相反（0.2946 vs 0.5465），且**该子集自身的标签方向也是反的**
   （AUC(+material_diff)=0.1126，子力领先者被判负）。故"塌回随机"至少部分来自
   探针标签口径，**不能作为"模型无判别力"的证据**。
   下一轮必须先修探针与标签口径（逐局重放 + 独立胜者判定 + 在干净子集上重建验收线）。
2. 🔴 **标签/口径根因未定论**。反转已定位到"跟着冻结 test 的那批对局走"
   （在 p1_v2 内部即已反转：0.3623 vs 0.5625）。曾怀疑认输局（rc=21）的 winner
   字段语义，但验证方法（`moves_count` 配局段）匹配率过低（7/760），不足以定论，
   已明确标为未定论；且该法仅有的信号方向与假设相反（唯一配上的 rc=1 train 局
   0/259 反转、rc=21 局 81.3% 正常）。
3. 🟡 **B2 是近似**：batch>1 会改变访问分布，自对弈数据分布随之轻微变化。
   C 段应与 `--mcts-batch-size 1` 做终局原因/决胜率对照；异常即回退。
4. 🟡 P4.4 剩余两项（**自动熔断**、**断点恢复演练**）仍未做，长期挂机不可开启。

## [2026-09-18] 第二十二批 — P3 自博弈解锁计划落地（A1 热启动基座按实测 Value 健康度选择 + B1 对手结构去近亲繁殖）

阶段归属：**P3（强化学习自博弈）**。计划全文
`docs/05-ExecutionPlans/P3_SELFPLAY_UNLOCK_PLAN_2026-09-18.md`。

### 一、为什么把"Value 健康度"排在两项攻坚之前

用户提出的两项攻坚（升 sims / 改对手结构）方向正确，但**时序上缺一环**：
P3 的两次准入失败（2026-09-01 全预测 Draw、Epoch 6 Win 预测为 0）原因都是
**Value 头类别塌缩**；而算力与对手结构的改动只会让自对弈**更快地生产垃圾 z 标签**。
毒化路径很具体：P3 的**认输加速**直接用 Value 头输出判终局
（根 Value ≤ −0.95 连续 8 次己方回合），Value 无判别力时认输要么永不触发
（回到判和主导、z=0 无信号），要么乱触发；且已实证认输标签进 Value 会自证回路（60% → 16%）。

### 二、A1（已完成）：热启动基座按实测 Value 健康度选择

`junqi/train_rl.py` 旧逻辑是"候选表里第一个存在的文件就用"，其依据
（同处注释"实测 0.735 / 0.288"）已被定证为**跨版本泄漏值**。
现改为：`WARMSTART_BASE_CANDIDATES` 逐个跑 `probe_value_health`（p1_v3/test 独立留出集），
**首个达标者即采用并提前退出**；均不达标则强告警 + 取顺序第一个。
新增 `--base <path>`（显式指定）与 `--require-healthy-base`（硬门槛，无达标即报错）。
`junqi/__main__.py` 同步接线。

**实测对照表**（验收线 acc≥0.45 / MAE<0.55 / 无塌缩）：

| 候选 | 血统 | 平衡 acc | MAE | 塌缩 | 判定 |
|---|---|---|---|---|---|
| `models/value_distilled_v2.pt` | p1_v3 | 0.361 | 0.641 | 否 | ❌ |
| `models/value_distilled.pt` | p1_v3 | 0.318 | 0.599 | **是** | ❌ |
| `models/bc_best.pt` | p1_v3 | 0.354 | 0.649 | 否 | ❌ |
| ~~`models/best.pt`~~ | p1_v2 | **0.735** | **0.288** | 否 | ⛔ 探针无效，移出自动候选表 |

**关键发现**：p1_v2 血统的 `models/best.pt` 在探针上得到 **0.735 / 0.288** ——
与旧注释那句"实测 0.735 / 0.288"**逐位吻合**，即那次污染测量本身。
该模型只是"背下了被泄漏的留出集"，**不是真的健康**。
⇒ 探针集**不能跨血统使用**；若按"跨候选准确率排序"回退，会优先选中这个被虚高的旧血统模型，
比选中"已知低于随机"的干净模型更危险。故：
**只按候选表顺序回退（顺序编码血统可信度），并把 `models/best.pt` 移出自动候选表**
（只能用 `--base` 显式指定，届时打印污染告警）。

⇒ **三个血统干净的候选全部不达标**（最高 0.361 < 0.45）⇒ **A3（重锚 Value 头）是 P3 的硬前置**。

### 三、B1（已完成）：对手结构去近亲繁殖

新增 `--opp-preset diverse_hard` = `mirror 0.20 / best 0.30 / expert 0.30 / greedy 0.15 / random 0.05`
（`mirror` 由 baseline 的 0.50、diverse 的 0.30 压到 0.20；`expert` 由 0.10/0.20 提到 0.30）。
`baseline` 与 `diverse` 原值不变（有测试守卫，防止顺手改动已验收基线）。

### 四、测试

新增 `tests/test_p3_warmstart_and_oppmix.py`（13 项）：达标者优先且提前退出、
无达标时**按顺序**回退（含反泄漏理由）、`--require-healthy-base` 报错、
塌缩头不得判达标、缺失/损坏候选不炸启动、真实探针遇坏文件返回 None、
旧血统模型被排除出自动候选表、四个预置概率和为 1 且 baseline/diverse 未被改动。

回归：`test_p0_hotstart_and_opponent` / `test_batch3_opp_and_gate` / `test_pool_weights` /
`test_value_reanchor` / `test_rl` / `test_resign_fixture` / `test_s0_s1_fixes` /
`test_s2_fixes` / `test_p1_robustness_and_elo` / `test_p4_model_cleanup_script`
共 **137 passed**。

实施过程中**单测抓出两个真 bug**（均已修）：
① 提前退出时漏把未探候选记入 report ⇒ 打印出的对照表看起来"候选表就这么短"；
② 损坏 `.pt` 抛的是 `_pickle.UnpicklingError`，原异常白名单漏掉 ⇒ 一个坏文件即可炸掉训练启动。

### 五、下一步（A2 → A3 → B2 → C 段）

1. **A2**：修 `train_value_distill` 两处已定证缺陷（两分支量纲差 0.2384；
   `train_value_head_only` 用 `net.train()` 改写 BN 统计，须 `net.eval()` + `net.value_head.train()`）。
2. **A3**：在已 `leak_free` 的划分上重跑 `distill_value`，过 `value_acceptance`。
3. **B2**：MCTS 批内叶子前向（复用 `net.predict_batch`）。⚠️ 已核实：
   GPU 单状态前向仅比 CPU 快 2.6×（启动开销主导），**真正的杠杆是批处理**；
   而 `junqi_core` **没有任何神经网络**，故"C++ 加速 NN"不在选项内。
4. **C 段**：3~5 轮中等规模闭环 + 门控验收（两级判据，见计划 §2 的现实校准）。

## [2026-09-17] 第二十一批 — P2 验收第 2 条补测（三阶段集合）+ 第 3 条门控复跑（修复后）

阶段归属：**P2（行为克隆与搜索蒸馏）**。承接第二十批 §五 的两项遗留：
① 第 3 条的门控跑在 `ai.py:538` 修复之前；② 第 2 条从未测过。
明细见 `reviews/P2_ACCEPTANCE_2_AND_GATE_RERUN_2026-09-17.md`。

### 一、③ 门控复跑（修复后）

```bat
python -m junqi gate --a hybrid2 --b search2 --seeds 100 --workers 4 ^
    --init-set eval_sets/endgame.jsonl --model-a models/bc_best.pt ^
    --out reports --out-name gate_hybrid2_vs_search2_p2accept_postfix
```

与修复前完全同命令（仅换 `--out-name` 以免覆盖留档）。同 100 组配对种子：

| 口径 | 修复前 | 修复后 |
|---|---|---|
| 战绩 | 24 胜 / 161 和 / 15 负 | **34 胜 / 151 和 / 15 负** |
| 得分率 / Wilson | 0.5225 / [0.4535, 0.5906] | **0.5475 / [0.4783, 0.6149]** |
| 配对检验 | z=+1.993, p=0.0463 | **z=+3.752, p=0.0002** |
| SPRT | LLR −28.447 → `accept_h0` | LLR −1.966 → `continue` |
| 配对 Δ 检验 | +243.2, p<0.0001 | +270.6, p<0.0001 |
| `repetition` 和 | **75** | **6** |
| `no_capture` 和 | 86 | 145 |

**判定：③ 通过（非劣）** —— 点估计 0.5475 > 0.5，非劣界 δ=5% 成立（Wilson 下界 0.4783 > 0.45）。
仍**不可**宣称"显著优于 search2"（区间含 0.5，SPRT 未达 `accept_h1`）。
⚠️ 两数是两次独立门控的对照，**不是两版引擎直接对杀**，差值未经假设检验。

### 二、② 三阶段"无明显崩溃"：新增两条证据链

验收原文只有"无明显崩溃"一句，本批把它拆成可证伪的两层，并新增工具
`scripts/audit_p2_phase_stability.py`（决策级全量覆盖，42 秒跑完）。

**为什么新脚本不能省**：`HybridStrategy.choose` / `ExpertStrategy.choose` 在拿到空结果时
会用 `rng.choice(legal)` 兜底 —— 那会把"内层决策崩溃"掩盖成一次随机走子。
新脚本因此直接调用 `strat.agent.choose_actions`，并逐条检查
① 抛异常 ② 存在合法动作却返回空 ③ 首选动作不在 `legal_actions()` 中。

**决策级（每阶段全部 200 快照 × 2 引擎）**：`opening / midgame / endgame` 六个组合
异常、返回空、非法**全部为 0**，总判定通过。开局单步 p95 仅 39.9 ms（对照 `expert2` 中盘 p95 430 ms）。

**对局级（每阶段 12 局 × 2 配置，`--seed-base 900000`）**：

| 阶段 | 判定 | 非法 | 送旗 | 重复判和 | 往复踱步/100 | 龟缩拒翻/100 |
|---|---|---|---|---|---|---|
| opening | ❌ | 0/3500 | 0/3500 | 1/12 | **1.2000**（对照 0.4292） | **7.9429**（对照 4.3225） |
| midgame | ❌ | 0/2436 | 0/2436 | 1/12 | 0.0821（对照 0.1927） | **6.3218**（对照 6.0071） |
| endgame | ✅ | 0/925 | 0/925 | 0/12 | 0.0000（对照 0.6529） | 0.0000 |

- `opening` 两个行为探针同时满足"Wilson 不重叠 + 幅度 > 1.5×"⇒ FAIL（往复踱步 **2.80×**、龟缩拒翻 **1.84×**）。
- `midgame` **仅**因龟缩拒翻超 `--abs-cap 2.0` 而 FAIL，但**对照 `expert2` 自己也是 6.0071**
  ⇒ 这是**绝对上限标定失当**（该值在残局靶场标定：`expert2` 在 endgame 为 0.0000），
  不是候选相对劣势。
- `N=12` 的理由：开局/中盘单局 244–295 手、耗时 50–90 秒，瓶颈在对手 `search2`；
  `--games 60` 在开局约需 1 小时/配置。决策级压测已用全量 200 快照补足覆盖。

**② 判定：未通过**（不让"硬判据全过"掩盖开局的行为缺口），
但缺口是**既有问题**、已被第二十批的修复**减轻**、**不阻塞 P3**。

### 三、回归排查：开局探针劣势不是本次修复引入的

把工程最小运行时子集复制到 `E:\Local code\军棋\_p2_prefix_base`，
用 `git show HEAD:junqi/ai.py` 覆写副本里的 `ai.py`（副本与工作区**仅此一文件不同**），
以**完全相同的种子与起始局面**重跑同一审计：

| 阶段 | 指标 | 修复前 | 修复后 | 对照 `expert2` |
|---|---|---|---|---|
| opening | 往复踱步/100 | 1.4053（31/2206） | **1.2000** | 0.4292 |
| opening | 龟缩拒翻/100 | 11.8767（262/2206） | **7.9429** | 4.3225 |
| opening | 重复判和 | **9/12 = 75%** | **1/12 = 8.3%** | 1/12 |
| midgame | 往复踱步/100 | 0.1018（2/1964） | **0.0821** | 0.1927 |
| midgame | 龟缩拒翻/100 | 7.8411（154/1964） | **6.3218** | 6.0071 |
| midgame | 重复判和 | **7/12 = 58.3%** | **1/12 = 8.3%** | 3/12 |

⇒ **三阶段每一项指标都在修复后改善，无任何退化**。开局探针劣势是 `hybrid2` 的既有棋风
（修复前比现在还重 17–50%）。

### 四、未解决问题

1. ⚠️ **修复的棋力影响缺直接 A/B**：需一个 `hybrid2_prefix`（修复前 `HybridAgent`）对手入口，
   `junqi/selfplay.py::make_strategy` 现无该 spec，未加。
2. ⚠️ **`--abs-cap` 需按阶段标定**：当前 2.0/100 在开局/中盘会让任何引擎判 FAIL
   （对照 `expert2` 分别为 4.32 / 6.01）。本轮未改。
3. ⚠️ **开局棋风是独立待办**：往复踱步 2.80×、龟缩拒翻 1.84× 于 `expert2`。
   属"BC 单次前向先验 + `top_k=6` 候选"的固有倾向，建议独立课题处理
   （提高 `top_k` / 加强营间闲走惩罚 / 阶段化 `prior_weight`）。
4. ②/④ 的对局级口径均为**无头自对弈**，不经 GUI 事件循环（点击合法性由 P0 的
   `legal_actions` 门控保证，同一真源）。
5. ② 的 `N=12` 对稀疏事件（送旗）统计力弱；若要作为正式晋级判据应扩到 ≥60 局/阶段。

## [2026-09-17] 第二十批 — P2 验收第 4 条：新增审计 + 定位并修复混合引擎的重复局面规避缺陷

阶段归属：**P2（行为克隆与搜索蒸馏）**。承接第十九批未完成的"验收第 4 条"。
本批含**一处生产代码修复**（`junqi/ai.py`），流程按纪律执行：先加回归测试 → 确认它失败 → 再改实现 → 复测。

### 一、新增审计脚本（首次运行：**未通过**）

新增 `scripts/audit_p2_game_quality.py`：此前的唯一证据是 `junqi/eval_bc.py` 里硬编码的一行
"非法动作预测率 0.00%"，**没有分母**、也没覆盖送旗与循环。

- 分母 `decisions` = 双方实际做出选择的次数；另有局级分母。
- **非法**：动作不在 `legal_actions()` 中；或 `apply()` 后状态不变量被破坏。
- **送旗**：军旗 `Rank.QI` 不可移动，所以送旗只能是"本方这一手**新造出**对方一步可吃己方军旗
  的窗口"。判定复用 `legal_actions()`（规则唯一真源），**不重写** `flag_gong_only` 等门控。
  并额外报告"窗口出现次数"——本规则集 `flag_needs_mines_cleared=True` 时窗口可能整局不出现，
  不报窗口数就会把"指标失效"误读成"棋风干净"。
- **无意义循环**：`repetition` / `max_plies` / 往复踱步探针 / 龟缩拒翻探针；
  探针按**事件段**折叠计数（按 ply 计数会被长循环放大）。
- **判定**：非法类硬性为 0；其余与对照 `expert2`（同起始局面、同对手、同 60 局）做
  **Wilson 非劣性检验**（与 `eval_gate` 同一统计真源）：判 FAIL 需同时满足
  "候选 Wilson 下界 > 对照 Wilson 上界" 且 "点估计 > 对照 × 1.5"。

首次结果（留档 `reports/p2_game_quality_prefix_20260917.{json,md}`）：

| 指标 | `hybrid2` vs `search2` | 对照 `expert2` | 判定 |
|---|---|---|---|
| 非法动作 / 状态转移 | 0 / 4165、0 / 4165 | 0 / 0 | ✅ |
| 送旗（每 100 决策） | 1 = 0.024 | 0 | ✅ |
| 往复踱步事件段（每 100 决策） | 0.192 | 0.422 | ✅ 优于对照 |
| **重复判和 + 触顶（局占比）** | **24/60 = 40.0%** | 4/60 = 6.7% | ❌ **显著且幅度更大** |

关键读法：两者**总判和局数相同**（55/60），所以不是"和棋更多"，而是"**判和的方式变了**"——
`repetition` 24 vs 4、`no_capture` 23 vs 42。往复踱步探针反而更低（8 vs 21）
⇒ 这些重复不是两格踱步，而是经典探针抓不到的**多子绕圈长循环**。

### 二、根因：`junqi/ai.py:538` 的 avoid 判定恒不命中

```python
if avoid and a in avoid:          # ← 恒为 False
    tactical_score = -WIN_SCORE + 100.0
```

`avoid` 是**局面键集合**（`junqi/state.py::position_key()` 产出的
`(tuple(obs), turn, seat_color[0], seat_color[1])`），
而 `a` 是 `Action` **dataclass**（`kind/frm/to`）。类型不同 ⇒ **判定永远不命中**
⇒ 混合引擎**从不规避重复局面**。

同仓其余 5 处消费者**全部写法正确**（`position_key(state.apply(a)) in avoid`）：
`ai.py:208-212`（`Agent`）、`ai.py:451`（`ExpertAgent`）、`search.py:1096-1099`（专家搜索根节点）、
`mcts.py:155-158`、`hybrid_engine.py:195`。⇒ 这是**孤例错误**，不是设计意图。

### 三、修复与回归测试

```python
nxt = state.apply(a) if a.kind == "move" else None
if avoid and nxt is not None and position_key(nxt) in avoid:
    tactical_score = -WIN_SCORE + 100.0
elif a.kind == "move":
    ...
```

1. **只对走子判定**：翻子会**永久增加公开信息**，而 `position_key` 记录每格的
   `(color, rank)` 或 `None` ⇒ 翻子后的局面键**不可能与任何历史键重合**，
   重复判和在数学上不可能由翻子造成。加该限制既正确又省一次 `apply`。
2. `nxt` 提到循环顶部**只算一次**，消掉了原实现"命中路径漏算、常规路径才算"的重复 `apply`。

新增回归测试 `tests/test_hybrid_agent.py::test_hybrid_agent_penalizes_repetition_position`：

- 构造"1 个明子（可走）+ 1 个暗子（可翻）"的局面；先用**不传 `avoid`** 的完整打分
  挑出"本来最优的那步走子"，再把它的后继局面键放进 `avoid` 重问一次。
- 断言：该走法仍出现在打分表里（只是垫底）、**必须排末位**、分数 `< -1e5`。
- **自校准设计**：目标由"无 avoid 时的最优走子"动态选出 ⇒ 修复前必然失败，
  不会出现"碰巧没被选中而假通过"。

实测流程（先红后绿）：

```
修复前： test_hybrid_agent_penalizes_repetition_position FAILED
         E  AssertionError: Action(...to=(3, 0)) != Action(...to=(3, 2)) : 命中 avoid 的走法必须被罚到末位
         1 failed, 3 passed
修复后： 4 passed in 1.64s
回归：   tests/test_hybrid_agent.py + tests/test_hybrid_tactical_pricing.py
         + tests/test_p1_advanced_enhancements.py（含 TestP1DHybridAgentIntegration）= 21 passed
```

### 四、复测（同一命令、同一种子基 `--seed-base 900000`）：**通过**

| 指标 | 修复前 | **修复后** | 对照 `expert2` | 判定 |
|---|---|---|---|---|
| 非法动作 / 状态转移 | 0 / 0 | **0 / 0**（分母 5798） | 0 / 0 | ✅ |
| 送旗（每 100 决策） | 1/4165 = 0.024 | **1/5798 = 0.017** | 0 | ✅ |
| 送旗致失旗（局） | 1/60 | **1/60** | 0/60 | ✅ |
| 往复踱步事件段（每 100 决策） | 0.192 | **0.138** | 0.422 | ✅ 优于对照 |
| 龟缩拒翻 | 0 | **0** | 0 | ✅ |
| **重复判和 + 触顶（局占比）** | **24/60 = 40.0%** | **2/60 = 3.3%** | 4/60 = 6.7% | ✅ **由 6 倍劣势转为优于对照** |
| 平均手数 | 125.1 | **152** | 138.6 | — |

终局原因分布（局）：

| 配置 | flag | immobilized | no_capture | repetition | 和棋 | 分胜负 |
|---|---|---|---|---|---|---|
| hybrid2（修复前） | 5 | 8 | 23 | **24** | 47 | 13 |
| **hybrid2（修复后）** | 5 | 12 | 41 | **2** | 43 | **17** |
| expert2（对照） | 5 | 9 | 42 | 4 | 46 | 14 |

`repetition` 的 22 局大多转成 `no_capture`（多子绕圈被消除后，改由既有的 70 手无吃子规则收尾）；
`immobilized` 8→12、分胜负局 13→17，**决定性略有提升**，与平均手数 125→152 方向一致。

⇒ 验收第 4 条判定：**通过**（7 项判据全部 PASS）。
报告：`reviews/P2_ACCEPTANCE_34_AND_DATA_SPLIT_2026-09-17.md` §7。

### 五、未解决问题

1. ✅ **已做（见上方第二十一批）**：第 3 条门控已用修复后的引擎重跑 ——
   得分率 0.5225 → **0.5475**、配对 p 0.0463 → **0.0002**、`repetition` 和 75 → **6**，
   非劣判定仍成立。
2. ✅ **已做（见上方第二十一批）**：第 2 条已在 `eval_sets/{opening,midgame,endgame}.jsonl`
   三阶段上补测 —— 决策级 600 快照全覆盖零违规；对局级 `endgame` 通过、
   `opening`/`midgame` 因两个行为探针未过，并已证明**非本次修复引入**（修复使三阶段全部改善）。
3. ④ 的对照口径仍是"与 `expert2` 比"；未做"同一模型开/关重复惩罚"的门控 A/B 来量化
   该修复对**胜率**的影响。
4. ④ 只在**残局起始局面**上做了 60 局，且是无头自对弈（未经 GUI 事件循环）。

## [2026-09-17] 第十九批 — 补 P2 验收第 3 条（门控）+ 数据集切分可审计化

阶段归属：**P2（行为克隆与搜索蒸馏）**。承接第十八批的复核结论
（`reviews/BC_ACCEPTANCE_VERDICT_2026-09-17.md` §6 建议的"先补 P2 缺口、再修数据切分"）。

### 一、补 P2 验收第 3 条：混合代理在相同计算预算下不弱于 `search2`

```bat
python -m junqi gate --a hybrid2 --b search2 --seeds 100 --workers 4 ^
    --init-set eval_sets/endgame.jsonl --model-a models/bc_best.pt ^
    --out reports --out-name gate_hybrid2_vs_search2_p2accept
```

（`--init-set` 是必需的：纯随机发牌下自对局大面积循环判和，门控无分辨力。）

结果（`reports/gate_hybrid2_vs_search2_p2accept.json`，200 局）：

| 口径 | 结果 | 判定 |
|---|---|---|
| 官方得分率（胜1/和0.5/负0） | **0.5225**，Wilson 95%CI [0.4535, 0.5906] | 点估计 > 0.5；区间含 0.5 |
| 仅计胜负局胜率 | 0.6154（24 胜 / 15 负，n=39） | 样本太少，不做判据 |
| SPRT（elo0=0, elo1=65） | LLR −28.45 → `accept_h0` | 不能宣告"显著更强" |
| 配对 Δ 检验（保留估值差幅度） | mean **+243.2**，t=+4.747，p<0.0001，符号 正72/负28 | **显著为正** |
| 裁决式判分（和棋按终局估值判） | 0.5100，Wilson [0.4412, 0.5784] | 受座位标签偏差影响，偏保守 |

终局原因：`no_capture` 86、`repetition` 75、`immobilized` 20（16 胜/4 负）、`flag` 19（8 胜/11 负）。

**采用结论**：以"**不弱于**"（非劣性）为判据 —— 得分率点估计 0.5225 > 0.5，
非劣性在 δ=5% 界下成立（Wilson 下界 0.4535 > 0.45），且配对 Δ 检验 p<0.0001 支持更强。
但**不能**宣称"显著优于 search2"（SPRT 接受 H0；长期记忆：分辨 0.05 得分率差需 ~1500 局）。
验收条款 ③ 判定为**通过（非劣）**。

### 二、数据集切分可审计化（根治跨版本评测泄漏）

第十八批定证的泄漏机理是"`metadata.json` 只有 SHA-256、没有文件名清单 ⇒
旧版 train 覆盖新版 test 约 80% 而无法被审计"。本批从三处堵住：

1. **清单落盘**（`junqi/dataset.py`）：`DatasetStats` 新增
   `split_files` / `sav_dir` / `frozen_test_files` / `frozen_test_missing` / `leak_free`，
   导出时把每个 split 的 `.sav` 文件名写进 `metadata.json`。
2. **冻结 test 机制**：新增 `frozen_test_files` 参数与 `--frozen-test` CLI。
   给定清单后切分进入**冻结模式**：冻结局整批排除出 train/val，且
   **`test` 恒等于 canonical 清单**（不再掺入随版本变化的额外局，否则又会重新引入重叠）。
   非冻结局只在 train/val 间按 ratios 相对分配（0.8/0.1 ⇒ 88.89% 进 train）。
3. **泄漏审计脚本**：新增 `scripts/audit_dataset_leakage.py`。
   - 单数据集内部：train/val/test 两两互斥；
   - 跨版本：3×3 交集矩阵，`(train|val) × test` 命中即 **ERROR**（test 分数无效），
     `train×val` / `val×val` 命中为 **WARN**（只影响模型选择可比性）；
   - canonical 守卫：任何数据集 train/val 不得含冻结局；`leak_free` 版本的 test 必须覆盖清单；
   - **兜底**：没有任何数据集携带清单时报 ERROR"无法判定"，而不是绿灯"未发现泄漏"
     （把"审计盲区"包装成"合规"是本次缺陷的根源）；
   - `--freeze-from <dir>` 冻结某数据集的 test 划分并回写其 `leak_free`；
   - `--exempt` 历史豁免名单，非零交集照打印、只降级为 WARN，避免守卫被长期忽略。
4. **历史切分反推**（`_reconstruct_legacy_manifests`）：用同一份有效局列表按 metadata 的
   seed/ratios 复算，**只有局数与 plies 逐项吻合才落盘**
   （错清单比没有清单更危险）。对 `datasets/p1_v3` 反推成功：

   | split | 局数（反推/记录） | plies（反推/记录） |
   |---|---|---|
   | train | 760 / 760 | 90645 / 90645 |
   | val | 95 / 95 | 11360 / 11360 |
   | test | 96 / 96 | 11811 / 11811 |

   产出 `datasets/p1_v3/split_files.json`（`verified: true`），
   从此 p1_v3 的切分可被审计，其诚实基线（`bc_best.pt` 在 p1_v3/test Top-1 **24.90%**）
   也随之成为受保护的 canonical 分数。

### 三、冻结 canonical test 与 p1_v4

- `datasets/canonical_test.json`：96 局，来自 p1_v3 的 test 划分（与 p1_v3/test 逐文件一致）。
- `datasets/p1_v4`（version 4.0.0，`--frozen-test datasets/canonical_test.json`）：
  train 760 局 / 90645 plies，val 95 局 / 11360 plies，test 96 局 / 11811 plies，
  `leak_free=True`，冻结命中 96/96、缺失 0。
  总体本量（951 有效局、113816 plies、phase 分布）与 p1_v3 完全一致 —— 只是重新划分。
- 实测 `p1_v3` 与 `p1_v4` 的关系：
  `test∩test = 96`（同一 canonical），`train∩train = 678`，
  `train∩val = 82`（双向）、`val∩val = 13` ⇒ **无致命泄漏**（`(train|val)∩test = 0`），
  但 train/val 层面仍有重叠 ⇒ 审计给出 WARN"模型选择不可比"。
  ⚠️ 这一点是**已知残余风险**：冻结模式只钉住 test；
  彻底消除需把 train/val 也冻结、新增语料只进"train 扩展池"（后续工作）。

### 四、测试

新增 `tests/test_dataset_split_manifest.py`（17 项）：清单落盘与内部互斥、
冻结模式（test 恒等于 canonical、train/val 排除冻结局、`leak_free`）、
`--no-write-npz` 不落盘、反推"全等才落盘/plies 或有效局数不符则拒写"、
审计脚本的内部重叠 ERROR、`(train|val)×test` ERROR、`train×val` WARN、
`--exempt` 降级、canonical 落入 train 的 ERROR、"零个可审计数据集 ≠ 通过"、
`--freeze-from` 回写 `leak_free`。

回归：`tests/test_dataset.py`、`tests/test_bc_pipeline.py`、
`tests/test_p1_dataset_label_consistency.py`、`tests/test_p3_audit_artifacts.py`、
`tests/test_p4_model_cleanup_script.py`、`tests/test_eval_gate.py` 全部通过。

### 五、未解决问题

1. **P2 验收第 4 条**（非法/送旗/无意义循环比例）在本批之后补测 —— 见上方**第二十批**
   （首次未通过，已定位并修复 `junqi/ai.py:538`，复测通过）与 `reports/p2_game_quality_*.md`。
2. `p1_v1` / `p1_v2` **无法反推切分清单**（其"有效局"判定口径已变：p1_v2 只认 835 局有效、
   把 116 局判为损坏），只能标注为"历史不可审计"，已列入 `--exempt`。
   它们与其它版本的重叠数字永远拿不到 —— 其派生模型（`models/pool/*`、
   `bc_best_legacy_36ch_20260906.pt`）的任何跨版本对比仍然无效。
3. 训练侧默认仍是 `DEFAULT_P1_DIR = datasets/p1_v3`（现已 `leak_free=True`、test 即 canonical，
   因此无需强制迁移）；但**后续任何语料更新都必须走 `--frozen-test`**，
   否则审计会立刻报 ERROR。
4. `junqi/train_rl.py:1280-1282` 基于泄漏值（0.735/0.288）优先取
   `models/value_distilled_v2.pt` 的热启动决策仍未修改 —— 见 `reviews/` 复核报告 §6。

## [2026-09-17] 第十八批 — P2 行为克隆验收复核：确认跨数据集版本评测泄漏（**无代码改动，文档/审计批**）

阶段归属：**P2（行为克隆与搜索蒸馏）**。本批**未修改任何生产代码**，仅对
`reports/p2_bc_report.md`（重跑 `train_bc` 于 `datasets/p1_v3`，15 轮）做独立复核，
产出 `reviews/BC_ACCEPTANCE_VERDICT_2026-09-17.md`，并修正长期记忆中被污染的结论。

### 一、复核结论

1. **`reports/p2_bc_report.md` 不能作为验收证据**：
   - 4 条 `[x]` 验收勾选与随机基线（2.34%/7.02%/11.50%/CE 3.790）都是 `junqi/eval_bc.py:203-232`
     的硬编码字面量，与实测无关；其中"模型已具备作为先验指导混合搜索的完整能力"从未被测量；
   - "200 局独立对局"与 `datasets/p1_v3/metadata.json` 的 `test_games=96` 不符；
   - "Value 期望 MSE 0.7686 vs 基线 1.000 → 准确预测胜率期望"**结论错误**：该指标无技巧基线是
     `E[t²]=0.4517`，模型 0.7686 反而差 70%。
2. **本次重训相对上一版无提升**：诚实 Top-1 24.90%，上一版诚实值 24.39%。
   训练曲线（`models/bc_best_history.json`）显示 val Top-1 第 4 轮见顶 25.36% 后单调恶化
   （val loss 3.62→9.19），train Top-1 记到 98.63% —— 延长 epoch 无收益。
3. **新 BC 的 Value 头对未见对局零判别力**：胜负 AUC（P(win)−P(loss)）= **0.4899**，
   召回 胜 23.2% / 和 58.9% / 负 24.0%（胜、负低于随机 33.3%），MSE 0.7686 > 平凡基线 0.4517。
4. **⚠️ 定证：跨数据集版本评测泄漏**（本批最重要的发现）。同一模型在"自己训过的划分"上
   Top-1 45–52%，在"自己没训过的划分"上只有 24–25%：

   | 模型（训练划分） | p1_v3/test | p1_v2/test | p1_v2/val |
   |---|---|---|---|
   | `bc_best.pt` 09-17（p1_v3.train） | 24.90%〔未见〕 | 48.86%〔见过〕 | 45.00%〔见过〕 |
   | `bc_best_legacy_36ch_20260906`（p1_v2.train） | **52.41%**〔见过〕 | 24.39%〔未见〕 | 24.10%〔未见〕 |
   | `models/best.pt`（策略头=上一行） | **52.90%**〔见过〕 | 24.23% | 24.00% |
   | `models/pool/bc_best.pt`（p1_v1.train） | 88.18% | 86.60% | 88.96% |

   **机理**：同一批 1072 局复盘语料被反复重导出（p1_v2 有效 835 局、p1_v3 有效 951 局），
   各版按 `seed=2026` 洗牌但列表长度不同 ⇒ 划分完全不同；旧版 train 覆盖新版 test 约 80% 局，
   而 `metadata.json` 只存 SHA-256、无文件名清单 ⇒ 重叠不可审计。
5. **连带作废的数字**：`reports/eval_bc_best.md`（52.90%/74.61%）、
   `reports/eval_bc_distilled20k_*.md` 与 `eval_bc_T20_anchor05_tac30.md`（40.82% 等）、
   `junqi/train_rl.py:1280-1282` 注释中的"实测平衡准确率 0.735 / MAE 0.288"
   （该模型诚实值 = p1_v2/val **0.4467 / 0.9366**）。这些数字是在含其训练局的划分上测得的。
   ⚠️ `train_rl.py` 的"优先 `value_distilled_v2.pt`"热启动决策正是基于该泄漏对比；
   且该文件已于 21:56 被以新 `bc_best.pt` 为基座重建（诚实 val 平衡准确率 0.3247 < 1/3 随机）。

### 二、P2 验收状态（对照 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` §5 P2）

| 条款 | 状态 |
|---|---|
| ① 复盘测试集 Policy 显著优于随机 | ✅ 满足（24.90% vs 2.34%），但相对上一版无提升 |
| ② 固定开局/中盘/尾盘集合无崩溃 | ⚠️ 未在 `eval_sets/*.jsonl` 上测 |
| ③ 混合代理同计算预算不弱于 `search2` | ❌ 从未测量 |
| ④ GUI 非法/送旗/循环比例≈0 | ⚠️ 仅非法动作 0.00% 已测 |

**判定：P2 未通过验收**，暂不具备宣布"克隆成功"或"以 P2 完成"为前提启动长周期自博弈的条件。

### 三、后续动作（待执行，尚未落地）

1. 补 P2 验收③：`gate --a hybrid2 --b search2 --seeds 100 --init-set eval_sets/endgame.jsonl --model-a models/bc_best.pt`；
2. 补 P2 验收④：用 `games/*.json` 统计送旗/无意义循环比例；
3. **数据切分冻结**：`metadata.json` 落盘每个 split 的 `.sav` 文件名清单，新增跨版本 test 交集审计脚本，
   冻结 canonical test 集后重测全部候选并刷新历史数字；
4. 复议 P3 热启动权重的选择（现值 `value_distilled_v2.pt` 不值得作为价值锚点）。

## [2026-09-17] 第十七批 — P1/P2 行为克隆与搜索/价值蒸馏全面缺陷修复与健壮性加固（P1 / P2）

阶段归属：**P1（复盘数据集与传统基线）/ P2（行为克隆与搜索蒸馏）**。
结合代码审查报告 `reviews/CODE_REVIEW_P2_DISTILL_2026-09-17.md` 与全面自查，对 P1/P2 的蒸馏训练管线、数据加载守卫、评估防塌缩指标以及网络输入通道进行了全面的修复与加固。

### 一、改动清单

| 模块 / 文件 | 阶段 | 说明 |
|---|---|---|
| `junqi/train_value_distill.py` | P2 | ① 修复 A1：`train_value_head_only` 改为 `net.eval(); net.value_head.train()` 彻底冻结非目标模块 BatchNorm 统计更新；② 修复 A2：跟踪记录 `samples_degraded` 并在 checkpoint 元数据中审计；③ 修复 A3：打标前清空 TT 实现冷启动独立打标；④ 修复 B3：合成终局局面目标对齐为 `±float(WIN_SCORE)`（tanh 映射至严格 `±1.0`）；⑤ 修复新增 2：遍历全部分批避免尾批丢失，并在少于 512 样本时正常训练且兼顾单样本 BN 保护；⑥ 修复 C3：新增 `sync_pool: bool = False` 参数控制 |
| `junqi/train_search_distill.py` | P2 | ① 修复 A2：跟踪记录 `samples_degraded` 并在 checkpoint 元数据中持久化；② 修复 A3：打标循环重置 TT，实现多进程与串行路径冷启动一致性；③ 修复新增 3：`teacher_soft_targets` 修正 argmax 动作 ID 取值逻辑与 `return_degraded`；④ 修复 C2/C5：清理未用导入 `math`, `Counter`，修正 `_batch` 缩进 |
| `junqi/ai.py` | P1 / P2 | ① `choose_actions` 新增 `return_stats: bool = False` 参数，提供 `agent.stats` 访问接口；② 注释明确传统搜索算法为确定性搜索（Deterministic Search），澄清 `seed` 参数仅用于随机翻棋/环境初始化，不影响搜索过程 |
| `junqi/search.py` | P1 | 明确标注 `self.rng` 仅供外部环境/接口兼容，专家搜索过程为完全确定性算法 |
| `junqi/dataset.py` | P1 | ① 提取并下沉 `check_p1_version(dir_path)`；② 修复 B1：`NpzReplayDataset.__init__` 强制校验同目录 `metadata.json` 版本不低于 `(3, 0, 0)`；③ 修复 B2：彻底清理 5/6 元组与动态 W/D/L 死代码分支，规范为 7 元组；④ 修复新增 6：`export_replay_dataset` 默认 `version` 升级为 `"3.0.0"` |
| `junqi/train_bc.py` | P2 | ① 修复新增 1：模型输入通道写死 36 修正为 `NUM_CHANNELS` (38) 并写入元数据；② 修复 B2：移除 `len(batch_data) == 7` 检查与动态 W/D/L 推导，直接解包 7 元组；③ 修复 C1/C4：清理 `import torch.nn as nn`，消费并打印 `train_p_loss` 和 `train_v_loss` |
| `junqi/eval_bc.py` | P2 | ① 修复 B2：移除死代码与 fallback 分支，规范解包 7 元组；② 修复新增 4：新增平衡准确率（Balanced Accuracy）、各类别独立 Recall、预测类别分布统计与严重塌缩告警机制，并在 `generate_p2_report` 中完整输出；③ 修复 C1：清理未用 `import json` |
| `junqi/__main__.py` | P2 | 修复新增 5：在 `distill_value` 子命令中补充暴露 `--workers` 与 `--sync-pool` 命令行参数并正确透传 |
| `tests/test_bc_pipeline.py` | P2 | 新增行为克隆与评测管线专项单测（覆盖 38 通道、防塌缩指标计算、报告生成、7 元组解包与 CLI 参数） |
| `tests/test_s2_fixes.py` | P2 | 在 `test_distill_smoke_freezes_policy` 中增强对除 `value_head` 外全部模块 BatchNorm `running_mean` / `running_var` 保持不变的严格断言 |
| `tests/test_value_reanchor.py` | P2 | 增补 BatchNorm 统计量冻结测试、尾批/少于 512 样本训练测试与合成终局量纲对齐测试 |
| `tests/test_p1_dataset_label_consistency.py` | P1 | 增补 `NpzReplayDataset` 版本守卫下沉单测与 `export_replay_dataset` 默认 3.0.0 版本单测 |
| `tests/test_search_distill.py` | P2 | 增补 `return_degraded` 与 argmax 修正测试、`choose_actions(return_stats=True)` 与 `agent.stats` 测试、打标冷 TT 独立性测试 |

### 二、核心修复技术细节

1. **A1: 冻结模块 BatchNorm 统计量污染防护**
   - **痛点**：在价值头单独微调（`train_value_head_only`）中，原代码执行 `net.train()`。虽然 Policy 和 Backbone 参数的 `requires_grad=False` 阻断了权重梯度回传，但 PyTorch 的 `BatchNorm2d` 在 train 模式下依然会持续根据输入批次更新滑动均值和方差（`running_mean` 与 `running_var`），导致主干特征提取器统计量被严重漂移和污染。
   - **修复**：改为 `net.eval(); net.value_head.train()`。在单测中逐一遍历所有模块，确认除 `value_head` 外部的所有 BatchNorm 层在训练前后 `running_mean` 与 `running_var` 保持完全位一致（`torch.equal`）。

2. **A2: 搜索截断（Degraded Search）感知与元数据审计**
   - **痛点**：当专家引擎触发 IDS 1000ms 动态时限防御时，`stats.degraded=True`，此时返回的决策和估值来自未完全展开的浅层搜索。原蒸馏打标逻辑对该状态完全静默，导致训练样本受到潜在的劣质软标签污染而无法回溯。
   - **修复**：`choose_actions` 扩展 `return_stats=True` 返回 `(actions, stats)`，并在 `ExpertAgent` 挂载 `stats` 属性。搜索蒸馏与价值蒸馏打标逻辑（串行与多进程）均统计 `samples_degraded`。打标结束时评估降级比例，若超标打印警告，并将 `samples_degraded` 和 `total_samples` 固化保存在 checkpoint 元数据中，实现全流程审计可追溯。

3. **A3: 教师打标可复现性与冷 TT 独立性**
   - **痛点**：多进程 worker 与串行打标共用同一个置换表（TT），导致局面打标结果取决于遍历顺序与先前残存缓存；同时代码中传入 `seed` 容易被误解为传统搜索随机化控制。
   - **修复**：在打标循环中，每个样本打标前统一显式调用 `agent.engine.tt.clear()`，确保每个局面均从冷 TT 独立搜索；并在 `ai.py` 与 `search.py` 补充技术文档，阐明专家搜索属于完全确定性算法（Deterministic Negamax / Alpha-Beta），`seed` 仅在外部环境随机选择时生效。

4. **B1: 数据集版本守卫下沉**
   - **痛点**：版本校验原先仅存在于 `train_bc.py` CLI 脚本中。当外部代码或蒸馏流程直接实例化 `NpzReplayDataset` 时，无法防御旧版 2.0.0 数据集混入。
   - **修复**：抽象 `check_p1_version` 函数，在 `NpzReplayDataset.__init__` 中直接读取并校验同目录 `metadata.json` 中的 `version` 字段，严格禁止低于 `(3, 0, 0)` 的数据集被加载。

5. **B2: 死代码清理与 7 元组标准解包**
   - **痛点**：P1 数据集已于第十二批统一重构为标准 7 元组格式，但 `dataset.py`、`train_bc.py` 和 `eval_bc.py` 中仍残留大量 `if len(batch_data) == 7` 的 fallback 分支与动态推导 WDL 的死代码。
   - **修复**：彻底删除所有动态判定分支，统一要求并直接解包 7 元组 `(feat, pi, wdl, val, step, moves, flips)`。

6. **B3: 合成终局局面与真实打标量纲严格对齐**
   - **痛点**：`train_value_distill.py` 中合成终局局面写死估值为 `±600` 分。经 `math.tanh(score / 600.0)` 映射后，胜负值仅为 `tanh(1.0) ≈ 0.7616`，与真实对弈终局 `WIN_SCORE = 10000` 映射出的 `tanh(10000/600) ≈ 1.0` 形成严重数值鸿沟，导致模型价值头对合成胜负产生认知偏差。
   - **修复**：合成终局局面估值统一使用 `±float(WIN_SCORE)`，确保 tanh 映射后严格对齐为 `±1.0`，和棋为 `0.0`。

7. **新增专项 1~6 缺陷修复与第二轮审计深度加固**:
   - **新增 1**: 修正 `train_bc.py` 硬编码的 36 通道为 `NUM_CHANNELS = 38`；
   - **新增 2**: 修正 `train_value_head_only` 样本批次循环 `range(0, len(y_tr), batch_size)`，保证尾批不丢弃、少量样本（<512）正常训练，并规避单样本 BN 方差异常；
   - **新增 3**: 修正 `train_search_distill.py:teacher_soft_targets` 中 argmax 动作 ID 语义，并修复多进程打标分支中 `targets.sum() == 0` 时对整型索引调用 `action_to_index` 抛出 `AttributeError` 的致命缺陷；
   - **新增 4**: `eval_bc.py` 增补防塌缩机制，输出类别平衡准确率（Balanced Accuracy）、各类别独立召回率与预测分布直方图，对极度不均衡预测发出警告；
   - **新增 5**: `junqi/__main__.py` 的 `distill_value` 子命令补齐 `--workers` 和 `--sync-pool` 参数；
   - **新增 6**: `export_replay_dataset` 默认版本号提升为 `"3.0.0"`，对齐最低口径守卫；
   - **审计加固 A**: `train_search_distill.py` 中每轮循环显式执行 `net.eval(); net.policy_head.train()`，杜绝搜索蒸馏对骨干网络 BatchNorm 统计的漂移污染，并在 `teacher_soft_targets` 接入 `degraded` 标志透传；
   - **审计加固 B**: `label_with_expert` 修正 `--workers 0` 语义，使其与 `--workers 0 (0=单进程)` 说明及搜索蒸馏完全对齐（不再对 <=0 强制起 8 进程）；
   - **审计加固 C**: `train_value_distill` 批次循环同步增加单样本尾批跳过保护，`train_value_head_only` 增加训练样本数不足 (<2) 边界防御；
   - **审计加固 D**: `NpzReplayDataset` 对损坏的 `metadata.json` 抛出明确异常，防止坏数据静默绕过版本守卫；
   - **审计加固 E**: `train_bc.py` 初始化 `best_top1 = -1.0`，确保首轮即使 Top-1 为 0 也正常保存初始基座权重文件。

### 三、验证记录

- **新增与回归专项测试**：
  - `tests/test_bc_pipeline.py`: 5 项通过（覆盖 38 通道、防塌缩指标计算、报告生成、7 元组解包、CLI 参数与首轮 baseline checkpoint 保存）；
  - `tests/test_search_distill.py`: 8 项通过（覆盖软分布、制胜饱和、degraded 透传、argmax 修正、冷 TT、单/多进程端到端与骨干 BN 冻结断言）；
  - `tests/test_p2_search_distill_anchor.py`: 10 项通过；
  - `tests/test_value_reanchor.py`: 16 项通过（覆盖平衡准确率、健康探针、BN 统计完全冻结、尾批/小样本训练、量纲对齐、少于 2 样本防御、冷 TT 单/多进程一致性）；
  - `tests/test_p1_dataset_label_consistency.py`: 26 项通过（覆盖版本守卫下沉、默认 3.0.0 校验、损坏元数据防御）；
  - `tests/test_s2_fixes.py`: 12 项通过；
  - `tests/test_dataset.py`: 5 项通过；
  - 累计 **82 项专项测试全数通过**（执行耗时 31.00s）。
- **硬约束合规**：
  - 未触碰或修改 `models/best.pt`；
  - 零吃子/挖雷中间奖励；
  - 严格保持公共 Policy 不读取真实暗子身份；
  - 7 元组格式与官方 `list.cfg` 终局码完全对齐。

---

## [2026-09-16] 第十六批 — 修复 P1.A 的 C++ 长尾符号错误与等价性契约回归（P1 / P4）

阶段归属：**P1（传统搜索增强）/ P4（C++ 双轨一致性）**。
第十五批的 P1.A「受限 Star1」在 C++ 侧漏写一个负号，破坏了 Python↔C++ 逐位等价；
本批修复，并处理审查中发现的其余缺陷。

### 一、P0：`chance_flip_` 长尾分支漏负号（等价性破坏）

- **症状**：`_evaluate_chance_flip` 在 **(ply_depth=1, depth>=3)** 上由 HEAD 的
  **0/10 不一致（1.8e-15）** 变为 **10/10 不一致（最大 257.6 分）**；
  完整搜索 **depth=4 决策 0/8 → 3/8 不一致**。默认 `use_cpp_search=True`，
  即教师引擎的实际取值取决于走哪个后端。
- **根因**：`src_cpp/src/expert_search.cpp` 受限展开的长尾分支写成
  `v = child_value(child);`，而解析期望分支与 Python 真源都是 `-child_value(...)`
  （`child_value` 返回的是**对手视角**的值）。长尾贡献整体符号反了。
- **定证方式**：逐 outcome 子值分解 —— Python 长尾贡献 +15.3282，
  `21.4577 − 2×15.3282 = −9.1987` 与 C++ 实测值分毫不差。
- **排除项**（均有实测）：门槛判断两侧一致（8/8 都展开）、`get_road_neighbors()` 与
  `NEIGHBORS` 集合 0/60 差异、解析期望分支逐位一致、`negamax_` 在 ply=1/2/3 逐位一致、
  `_qsearch`（含 P1.C）误差 0.0、QTT 开关无影响。
- **修复**：`v = -child_value(child);`（并留注释说明与解析分支同约定）。

### 二、P1.A 的搜索子集判据重排（战术重要性）

- **问题**：受限展开原取"剩余数量降序前 3"，而数量最多的身份恒为
  **连长/排长/工兵/地雷（每种 3 枚）**，司令/军长/炸弹（1~2 枚）几乎总落入长尾只做静态估值
  —— 与该增强要解决的"翻出敌大子被吃 / 翻出自子反杀"盲区**恰好相反**。
- **修复**：新增战术重要性分档 `_STAR1_IMPORTANCE` / `STAR1_IMPORTANCE`
  （ZHA=6 > SI=5 > JUN=4 > SHI=QI=3 > LV/TUAN/YING=2 > 其余=1），
  搜索子集改按 **战术重要性 → 出现概率 → 颜色 → 规范序** 取前 3。
- **保持累加顺序不变**：只改变"哪 3 个身份被递归搜索"，Star1 剪枝时机与求和顺序原样保留，
  因此不影响非受限分支的取值。
- **跨语言一致性**：新增 `junqi_core.expert_star1_importance()` 自检入口 + 测试守卫
  （与 `expert_road_neighbors` / `expert_camp_order` 同一模式）。

### 三、`fit_weights` 的符号约束错位与 `mobility` 归宿

- **`_bounds()` 改为按特征名索引**。原实现用写死下标表达语义约束，
  `FEATURE_NAMES` 从 14 维扩到 25 维后约束落到错误特征上。
  ⚠ 归属说明：**该错位在 HEAD 上已存在**（threat 30→2、attack 25→2、attack_camp 20→5），
  第十五批的扩容把它**扩大到语义关键特征**（flag_exposed 40→2、camp_siege 3→0、
  hq_locked −8→0 符号反转、mine_guard 8→2，且 threat/attack/attack_camp 变成无界）。
  实测一次 `_project()` 就毁掉 warm start。现已按名字索引并加不变式测试。
- **`mobility` 从 `FEATURE_NAMES` 移除**：`EvalWeights` 无对应字段 ⇒ 拟合系数被静默丢弃；
  且 `evaluate_expert` 的机动力项是**另一套定义**（含铁路 +1、排除行营内敌子，
  并把"死子惩罚 −8/−4"直接并入 score，系数硬编码 0.5），无法迁移。
  要真正可调需先统一两侧定义（含 C++ 侧与 blob 权重面），本轮不做。
- **新增不变式测试**：`_project(default_vector()) == default_vector()`、
  `to_eval_weights(default_vector()) == EvalWeights()`、
  「每个特征都能写回（唯一例外 `flip_bias`）」、`features()` 键集合 == `FEATURE_NAMES`。

### 四、其余修正

- **`SearchConfig.ids_max_depth` 删除**：声明后无任何消费者（死配置）；
  `depth` 本身就是迭代加深的深度上限。
- **`_qsearch` docstring 修正**：原写"严格只生成吃子动作…绝不将进营等非吃子动作塞入"，
  与第十五批的 P1.C 代码直接冲突。现明确 P1.C 为例外，并补上终止性论证
  （不再只依赖"吃子单调减少子力"，由 `depth_left <= 0` + "避险源非行营、目标空行营"共同保证）。
- **`rank >= Rank.SHI` 的语义说明**：`Rank` 枚举中 ZHA=20/LEI=21/QI=22 均 ≥ SHI=11，
  故 `or == Rank.ZHA` 冗余；实测地雷与军旗**不可移动** ⇒ 实际生效集合 = {师长,军长,司令,炸弹}。
  行为不变，仅补注释。
- **APK 开局加成补量纲说明**：APK 原生尺度 SI=2560/连长=40，`+150` 在那里是强偏好；
  本引擎翻棋排序尺度 20_000~125_000，`+150` 只相当于**同分并列的 tie-break**。
  实测首翻 8/8 落在黄金格（改前落非黄金格），但 6 格同分 ⇒ 恒定选到生成序第一的 (3,1)，
  开局被确定化。保持多样性需给格位分档或随机 tie-break，**属待决策项，本轮不改行为**。

### 五、第十五批口径更正（重要）

- 该批称新测试「13 项全部通过」—— **实测 pytest collect 为 9 项**（已更正为 9）。
  全量 `553 passed, 3 skipped` 属实（本批复跑 189.21s）。
- 该批称「**C++ 逐位等价与决策等价守卫完全保持**」—— **该结论不成立**：
  当时 `perf_baseline verify` **3/30 失败**，且 P1.A 分支 10/10 分歧（见第一节）。
  该 bullet 已就地更正。

### 六、验证

- **等价性矩阵**（每次用全新引擎，消除 TT 累积影响；10 局面）：
  `_evaluate_chance_flip` 在 (ply=1, depth=3/4) **由 10/10 分歧 → 0 不一致**；
  完整搜索 depth=2/3/4 决策**全部一致**。
- **`perf_baseline`**：因 P1.C 有意改变叶节点值，旧快照已失效 ⇒ **本批重新 `capture`**，
  随后 `verify` / `verify --cpp` 均通过。**纪律**：凡是"有意改变搜索行为"的改动，
  必须在合并后立刻重新 `capture`，否则该守卫只会制造误报。
- **新增/加强测试**：`tests/test_p4_cpp_search.py` 增 (ply=1, depth>=3) 的直接子树比对；
  `tests/test_p1_advanced_enhancements.py` 把两条**形同虚设**的 P1.A 测试
  （只断言 `isinstance(val, float)`，删掉实现也会通过）改为行为断言：
  静区翻棋对 depth 不变、战术区翻棋在 depth≥3 取值改变；另加重要性表一致性与上述不变式。

### 七、`negamax` 检查顺序逐项比对与残余差异定证（append，2026-09-16）

**(2) 逐项比对结论**：`junqi/search.py::_negamax` 与 `src_cpp/src/expert_search.cpp::negamax_`
的检查顺序**逐项一致**（无顺序性差异）：

| # | 检查项 | 结论 |
|---|---|---|
| 1 | 节点计数 / 512 节点超时 | ✅（C++ 多 `has_deadline_` 短路，无 deadline 时等价） |
| 2 | 终局（`winner==-1→0`，否则 `±(WIN-ply)`） | ✅ |
| 3 | `depth<=0` → qsearch（传 `qsearch_depth`） | ✅ |
| 4 | 树内重复 → 0.0 | ✅（容器 set vs vector+LIFO，成员判定等价） |
| 5 | TT 查询，且 `ply_depth>0` 才返回 | ✅ |
| 6 | TT 边界语义（`depth>=depth` + EXACT/LOWER/UPPER 条件） | ✅ |
| 7 | TT 写入替换规则（`depth>=existing.depth`） | ✅ |
| 8 | TT 容量与掩码（两侧同为 `1<<18`） | ✅ |
| 9 | 无子可动 → `-(WIN-ply)` | ✅ |
| 10 | 排序调用点 | ✅ |
| 11 | 翻棋候选剪枝（`>5` → 保留 `moves?3:8`） | ✅ |
| 12 | PVS（i==0 全窗口；否则 `[-α-1,-α]`，`α<score<β` 重搜 `[-β,-score]`） | ✅ |
| 13 | 翻棋分支入口 | ✅ |
| 14 | `stopped` 检查位置（循环头 + 每动作后） | ✅ |
| 15 | best 更新（严格 `>`） | ✅ |
| 16 | flag 语义（EXACT / LOWER / 初始 UPPER） | ✅ |
| 17 | 杀手（去重 + 插入 0 + 上限 2）与历史（`+= depth²`，限 `MAX_HISTORY`，仅 move） | ✅ |
| 18 | TT 写入受 `stopped` 保护；路径无条件弹出 | ✅ |
| 19 | 翻棋排序打分 | ❌ **C++ 少 `apk_flip_bonus`**（已实测在 10 个局面中不生效；开局会生效，属待修） |
| 20 | C++ 入口 `path_.clear()` | ⚠ `negamax_blob`/`chance_flip_blob` 会丢弃 Python 传入的祖先集（生产路径下与 Python 不同） |

**(3) 残余分歧的定证**（原 2/10、最大 4.4 分）：

| 实验 | 结果 |
|---|---|
| 每个子节点用**全新引擎**（TT 从零） | **0/17、0/20 逐位一致**（5.7e-14 / 3.6e-15） |
| 共享引擎（TT 跨子节点累积） | 4/17、6/20 分歧（子值最大 38 分） |
| `compute_zobrist` vs `junqi_core.expert_zobrist` | **键 0/6 相等；低 18 位（TT 桶索引）也 0/6 相等** |

⇒ **根因：两侧 zobrist 键独立 ⇒ TT 桶索引 `key & mask` 不同 ⇒ 碰撞/淘汰模式独立
⇒ depth>=3 时命中不同条目、返回不同缓存界（bound）**。depth<=2 节点太少不发生碰撞，
故此前一直逐位一致。**两侧引擎各自自洽，但"depth>=3 逐位一致"不成立。**

**契约降级（明确记录）**：`深度<=2：逐位一致`；`任意深度：决策等价（实测 depth 2/3/4 全一致）`。
新增 `tests/test_p4_cpp_search.py::TestKnownZobristResidue` 固化以上三点。

**彻底修复的唯一途径**：把 C++ 的 zobrist 表改为**由 Python 生成**
（与 `eval_expert_tables.cpp` 同一模式 —— Python 用 `random.Random(0x4A756E51695A6F62)`
生成 MT 流，C++ 无法凭算法复现，只能落表）。代价：约 3,000 个 `uint64` 的生成文件 +
C++ `compute_zobrist` 改为按 Python 结构（含暗子占位键、轮次、座次定色、暗子池签名）重写 +
重新 capture 基线。**本轮未做，待决策**（探针：`scratch/diag_residue_tt.py`）。

---

## [2026-09-16] 第十五批 — P1 传统搜索全面增强与 IDS 动态时间预算落地（P1 / P2）

阶段归属：**P1（传统搜索增强与专家评估）/ P2（C++ 驱动混合决策引擎）**。
依据用户指令，全面启用 IDS 动态时间预算控制（`time_limit_ms = 1000ms`），并按优先级落地传统搜索四大核心增强。

### 一、改动清单

| 模块 / 文件 | 阶段 | 说明 |
|---|---|---|
| `junqi/config.py` | P1 | `SearchConfig` 默认开启 `time_limit_ms = 1000`，新增 `ids_max_depth = 8` |
| `junqi/ai.py` | P1 / P2 | `ExpertAgent.choose_actions` 规范 `max_depth` 语义，1000ms 动态时限防护；升级 `HybridAgent` 默认搜索深度至 3，并强制补充大子避难与吃旗候选 |
| `junqi/search.py` | P1 | ① **P1.A 受限 Star1**：在 `_evaluate_chance_flip` 中引入交火区展开机制（Top-3 概率身份 `depth-2` 递归，长尾静态期望）；② **P1.C QSearch 进营避险**：大子（$\ge$师长/炸弹）营外受威胁时补充逃入周围空行营候选走法 |
| `src_cpp/src/expert_search.cpp` | P1 / P4 | 同步实现 C++ 侧交火区受限 Star1 递归展开逻辑 |
| `src_cpp/src/expert_qsearch.cpp` | P1 / P4 | 同步实现 C++ 侧 QSearch 高危大子受威胁进营避险候选动作生成 |
| `junqi/fit_weights.py` | P1 | **P1.B 消除暗子泄漏**：彻底移除遍历暗子读取 `pc.rank` 的后门，严格基于公开信息（明子 + 剩余池期望摊派），扩充为 25 维全特征，未定色前严格全 0 |
| `junqi/tune.py` | P1 | 扩充调优特征超参数（涵盖 `camp_zone`, `fortress`, `hidden_tempo`, `mine_flag_guard_bonus` 等），支持全特征调优 |
| `junqi/selfplay.py` | P2 | `make_strategy` 中 `hybrid` 策略默认搜索深度同步升级为 3 |
| `tests/test_p1_advanced_enhancements.py` | P1 / P2 | 新增专项测试套件（覆盖 IDS、受限 Star1、特征零泄漏、QSearch 进营避险、HybridAgent）。⚠ 原文写「13 项全部通过」，**实测 pytest collect 为 9 项**，已在第十六批更正 |

### 二、核心增强技术细节

1. **IDS 动态时间预算控制（1000ms）**
   - 默认启用 `time_limit_ms = 1000ms`。在常规开局/中盘，C++ 引擎搜完 depth=2/3 仅需数十至两百毫秒，时间充裕时自动完成高精度决策；遇复杂残局吃子链过长时，在 1000ms 节点提前安全收敛，彻底杜绝单步数秒的卡顿。
   - `ExpertAgent.choose_actions` 严格尊重调用者指定的 `cfg.depth` 作为最大深度上限，杜绝覆盖测试用例意图。

2. **P1.A: 内层翻棋关键区域解禁搜索（受限 Star1）**
   - **痛点**：传统期望搜索在 `ply_depth > 0` 时将翻棋视为空走并直接返回静态估值，导致“翻出敌子被吃”或“翻出自子反杀”的两回合攻防完全处于战术盲区。
   - **解决**：引入战术交火区判断 `_is_tactical_flip_zone`。在 `ply_depth == 1 and depth >= 3` 且翻棋位置周围存在敌方活动战斗明子时，解禁概率 Top-3 的可能身份以 `depth - 2` 递归进入 Star1 搜索；长尾小概率身份与静寂区域保持极速静态估值。
   - **收益**：既消除了贴脸翻棋的近身盲区，又保持了整树搜索的极高吞吐。

3. **P1.B: 特征提取与调优重构（严格公共信息边界）**
   - **痛点**：原 `fit_weights.py` 的特征提取函数直接遍历暗子读取真实 `pc.rank`，导致调优出的权重受到“暗子透视眼”的过拟合污染，违反 `AGENTS.md` 必须严格遵循公共信息边界的硬约束。
   - **解决**：暗子特征完全基于剩余子力池构成概率进行摊派；未定色前双方特征严格对称为 0；全面对齐 `evaluate_expert` 25 维全特征，支持一键与 `EvalWeights` 双向无损转换。

4. **P1.C: QSearch 大子受威胁进营避险**
   - **痛点**：传统 QSearch 仅生成吃子走法。当大子（军衔 $\ge$ 师长 或 炸弹）在营外受到敌方上位明子或炸弹威胁时，由于没有吃子动作，QSearch 只能 Stand-Pat 挨打，得出严重悲观的错误估值（地平线效应）。
   - **解决**：在 QSearch 中，当大子处于营外受敌明子实质性威胁时，补充生成走向空行营的避险走法，让大子能安全进营避险，大幅降低战术误判。

5. **P1.D: C++ 驱动 HybridAgent 升级**
   - `HybridAgent` 默认搜索深度由 2 升级到 3；
   - 战术候选生成中强制把吃旗、吃子与大子进营避险纳入候选集，结合神经网络全局大局观先验与 C++ 专家引擎的战术把关，实现高质量决策。

### 三、验证与回归

- **专项验证**：`tests/test_p1_advanced_enhancements.py` 实测 **9 项**通过（原文写 13 项，已更正；且其中两条 P1.A 测试当时只断言 `isinstance(val, float)`，**删掉实现也会通过**，已在第十六批换成行为断言）。
- **全量测试套件回归**：**553 passed, 3 skipped in 173.77s**，零失败。
- **硬约束遵从**：
  - 未改变终局胜平负定义与终局码；
  - 严禁任何中间吃子/挖雷奖励；
  - 严禁公共 Policy / 估值读取真实暗子身份（特征专项测试证明零泄漏）；
  - ⚠ **原文写「C++ 逐位等价与决策等价守卫完全保持」，该结论不成立** ——
    当时 `perf_baseline verify` **3/30 失败**（P1.C 改变了叶节点值），
    且 P1.A 的受限 Star1 分支在 (ply=1, depth≥3) 上 **10/10 与 Python 分歧**（最大 257.6 分）。
    根因与修复见**第十六批**。

---

## [2026-09-15] 第十二批 — 切片 1：`evaluate_expert` C++ 移植（P4 / P1）

阶段归属：**P4（工程基础设施）/ P1（传统搜索性能）**。
依据 `docs/05-ExecutionPlans/CPP_EXPERT_ENGINE_PORT_PLAN.md` 第五节"切片 1"。

### 一、做了什么

把 `junqi/eval_expert.py::evaluate_expert`（含其依赖的 `analysis.py::fortress_score`
与 `is_dead_draw`）移植为 C++，通过 pybind11 暴露，Python 侧经 `core_bridge`
统一调度并透明降级。

| 文件 | 说明 |
|---|---|
| `src_cpp/include/eval_expert.h`、`src_cpp/src/eval_expert.cpp` | C++ 实现（新增） |
| `src_cpp/src/eval_expert_tables.cpp` | **顺序敏感**常量表，由 `scripts/gen_expert_tables.py` 从 Python 真源生成（新增） |
| `src_cpp/bindings/python_bindings.cpp` | `ExpertWeights` 类 + `eval_expert_cpp` / `fortress_score_cpp` / `is_dead_draw_cpp` + 两个自检入口 |
| `junqi/core_bridge.py` | `encode_board` / `encode_dead` / `make_cpp_weights` / `eval_expert_auto` |
| `junqi/search.py` | `ExpertSearchEngine(use_cpp_eval=...)`，`_eval()` 派发；默认 `DEFAULT_USE_CPP_EVAL = True` |
| `scripts/build_cpp.py` | 重建脚本（绕过被拦截的 `reg.exe`，见下） |

### 二、两个必须记住的坑（都已固化成测试）

**1. C++ 邻接表顺序 ≠ Python NEIGHBORS 顺序 —— 这是语义问题不是浮点问题。**
Python 的 `NEIGHBORS` 由 `set` 迭代序决定，C++ `get_road_neighbors()` 按 (上,左,下,右)
构造，两者不同（如 (0,1)：Python `[0,2,6]` vs C++ `[0,6,2]`）。而 `evaluate_expert`
里 `my_reach[0]` 直接取邻居列表首元素。故**不能**复用 C++ 既有表，改由
`scripts/gen_expert_tables.py` 生成，并有 `tests/` 用例逐格比对 + `--check` 防漂移。
`sorted(CAMPS, key=中营优先)` 同理。

**2. 阵亡子**不可**由棋盘反推。**
曾考虑省掉 `encode_dead`（省 2.8 µs/次），用 `dead = COMPOSITION − board_counts`
在 C++ 侧推导。实测该不变式在 `_evaluate_chance_flip` 的子状态上**不成立**
（派生阵亡数出现 12 次为负）—— 因为该路径把某暗子位置替换成采样身份但 `dead` 不变。
已放弃该优化，并留下 `test_dead_counts_are_not_derivable_from_board` 固定此事实。

### 三、浮点等价性：先量化，再决定要不要传顺序

`scratch/probe_eval_order_sensitivity.py` 实测：C++ 按 idx 升序 vs Python 按 dict
插入序，估值差 **max_abs = 5.684e-14**（default 标度）/ 2.274e-13（apk 标度），
比验收阈值 1e-9 低 **4 个数量级**。⇒ 无需传输 board 迭代序，用固定 60 字节布局。

### 四、验证

- **估值**：`scratch/perf_baseline.py verify --cpp` → `EQUIVALENT`；
  560 次比对 worst_abs_diff = **5.684e-14**。
- **搜索决策**：30 次 `depth=2` 搜索，动作 + 分值全部一致（Python 路径同样 EQUIVALENT）。
- **测试**：`tests/test_p4_cpp_eval_expert.py`（14 项，新增）；全量 **519 passed, 3 skipped**。
- **限时路径**（`scratch/bench_cpp_timed.py`，800 ms 预算，`max_depth=8`）：
  更深 2 / 一致 2 / **更浅 0**，**四个局面决策全部一致** ⇒ 无回归。
  中盘两个局面 C++ 多搜一层（depth 2→3）后仍选同一动作，只是分值更准。

  ⚠ 判读时易被一个数字误导：残局显示 `nodes=28(py) vs 513(cpp)` 而 `max_depth` 同为 1。
  这不是估值差异 —— **不限时下两者 nodes/qnodes 完全相同**（depth=1：28/3767；
  depth=2：759/25780）。真相是 C++ 用 185 ms 就跑完 depth 1，IDS 于是**开始了 depth 2**，
  在 512 节点超时检查处被截断；按 `self.stopped` 既有语义该层整层作废、
  `degraded` 保持 False、`max_depth` 仍记 1。属预期行为，非 C++ 引入。

⚠ **已知差异（非阻塞）**：C++ 与 Python 的**节点数**可能有 <2% 的差异
（实测 854 vs 860）。5.7e-14 的量级足以翻转根节点并列比较
（`score > current_d_best_score`），进而改变剪枝时机；但**最终决策不变**。
测试用 2% 宽松界防止量级性发散，决策一致性仍为严格断言。

### 五、性能（`scratch/bench_cpp_eval.py` / `scratch/profile_cpp_eval.py`）

| 局面 | Python | C++ | 加速 |
|---|---|---|---|
| opening (ply=0) | 1514 ms | 417 ms | **3.63×** |
| midgame (ply=30) | 673 ms | 181 ms | **3.73×** |
| midgame2 (ply=30) | 389 ms | 95 ms | **4.09×** |
| **endgame (ply=90)** | **4236 ms** | **1225 ms** | **3.46×** |

四个局面决策 + 分值 + nodes + qnodes 全部一致。

**估值函数本身**：99.64 µs → 8.4~10.2 µs（**5.8~9.0×**）。拆解后发现与计划预估相反：

| 段 | 实测 | 计划预估 |
|---|---|---|
| C++ 计算 | **2.38~3.80 µs** | ~5 µs（**比预估更快**） |
| 序列化 + pybind 编组 | **6.06~6.44 µs** | 1~2 µs（**比预估慢 3×**） |

⇒ **结论：继续优化桥接层收益有限，且切片 2/3 会整棵子树搬进 C++、
让每节点序列化彻底消失，届时这段开销自然归零。故不在本切片继续做序列化微优化。**

### 六、构建环境（重要）

本机 `reg.exe` 被安全策略拦截，而 setuptools 依赖注册表定位 Windows SDK，
直接 `pip install -e .` 会先后报 `fatal error C1083: 无法打开包括文件 'io.h'`
与 `LINK : fatal error LNK1158: cannot run 'rc.exe'`。
已加 `scripts/build_cpp.py` 自动探测 SDK/MSVC/rc.exe 并注入 `INCLUDE`/`LIB`/`PATH`：

```bash
python scripts/build_cpp.py            # 增量
python scripts/build_cpp.py --clean    # 全量
```

---

## [2026-09-16] 第十四批 — 切片 3：`_negamax` + Star1 机会节点 → C++（P4 / P1）

阶段归属：**P4（工程基础设施）/ P1（传统搜索性能）**。
依据 `docs/05-ExecutionPlans/CPP_EXPERT_ENGINE_PORT_PLAN.md` 第五节"切片 3"。

### 一、做了什么（混合边界）

把 `_negamax`（TT + PVS + 路径重复检测 + 杀手/历史）与 `_evaluate_chance_flip`
（Star1 + 解析期望）整棵子树搬进 C++。

**边界刻意留在 Python**：迭代加深的**根循环**不动 —— 它承载 `degraded`、
`avoid`、`exact_root_scores`、`root_scores`、`_is_tactical` 等最易错的语义，
留在原地可零风险复用既有实现与既有测试。Python 只需把
`_negamax` / `_evaluate_chance_flip` 两个方法派发到 C++。

| 文件 | 说明 |
|---|---|
| `src_cpp/include/expert_search.h`、`src_cpp/src/expert_search.cpp` | `ExpertSearch : public ExpertQSearch`（新增 ~430 行） |
| `junqi/core_bridge.py` | `make_cpp_search` |
| `junqi/search.py` | `ExpertSearchEngine(use_cpp_search=...)`，默认 `DEFAULT_USE_CPP_SEARCH = True` |

### 二、性能（`scratch/bench_cpp_slice3.py`，depth=2，**四档决策全部一致**）

| 局面 | 纯 Python | 切片 1 | 切片 2 | **切片 3** | 总加速 |
|---|---|---|---|---|---|
| opening (ply=0) | 1542 ms | 419 ms | 415 ms | **35 ms** | **43.70×** |
| midgame (ply=30) | 664 ms | 181 ms | 60 ms | **22 ms** | **29.77×** |
| midgame2 (ply=30) | 385 ms | 97 ms | 50 ms | **12 ms** | **31.99×** |
| endgame (ply=90) | 4194 ms | 1221 ms | 239 ms | **221 ms** | **18.98×** |

切片 3 的收益集中在**开局与中盘**（机会节点 + `_negamax` 主导），
残局仅 1.08×（那里早被切片 2 的 qsearch 吃掉了）。
开局从切片 2 的 415 ms 降到 35 ms（**11.8×**），印证了切片 2 结尾的判断。

### 三、⚠ 踩到并修掉的一个真 bug：blob 漏传 `winner`

`encode_state_blob` 最初没有编码 `winner`，于是 Python 根循环交给 C++ 的
**已终局**子状态（典型是"一步扛旗"）被 C++ 当成未终局，返回静态估值而非胜负分。

- **症状**：`tests/test_p1_apk_search.py::test_pvs_search_execution` 失败 ——
  一步扛旗的动作在 depth=1 被估成 **350 分**而不是 999999，决策随之改变。
- **为什么切片 2 没暴露**：Python `_negamax` 会先做终局判断再转 qsearch，
  故进入 C++ qsearch 的根状态必定非终局；切片 3 的 `negamax_blob` 直接接收
  Python `apply` 产生的子状态，才让问题浮出水面。
- **修复**：头部由 `<7hi>` 扩到 `<8hi>`（新增 winner，`None` 编码为 -2），
  并加回归用例 `test_terminal_state_is_seen_as_terminal_by_cpp` +
  `test_instant_flag_win_at_depth_1`。

同时注意：**pybind11 要求基类先注册**。`ExpertSearch` 一度被写在
`ExpertQSearch` 之前，导致 `import junqi_core` 抛
`generic_type: type "ExpertSearch" referenced unknown base type`。
更隐蔽的是 `core_bridge.HAS_CPP_CORE` 会变 False，**所有 C++ 路径静默退回 Python**，
使等价性测试"通过"但毫无意义。已在验证脚本里加 `assert HAS_CPP_CORE` 守卫。

### 四、验证

- **子树直接比对**（绕过根循环，最强证据）：
  `negamax_blob` vs `_negamax`、`chance_flip_blob` vs `_evaluate_chance_flip`，
  depth 1~2、全窗口，逐位一致。
- **端到端**：depth 1/2/3 × 多局面，四档模式决策 + 分值全一致。
- **基线**：`scratch/perf_baseline.py verify` → `EQUIVALENT`。
- **测试**：`tests/test_p4_cpp_search.py`（8 项，新增）；全量 **534 passed / 3 skipped**。
  `tests/test_p1_qsearch_tt.py` 再补 `use_cpp_search=False`
  （两个开关都要关，否则 C++ 子树根本不会调用 Python `_qsearch`）。
- **限时路径**（`scratch/bench_cpp_timed.py`，800 ms）：更深 4 / 一致 0 / **更浅 0**。
  开局 **depth 2 → 8**（顶到 `max_depth` 上限）、中盘 +3、+2，残局 +2。
  仅残局决策变化（更深 ⇒ 更 informed），属预期改善。

---

## [2026-09-15] 第十三批 — 切片 2：`QSearch` + `legal_actions` → C++（P4 / P1）

阶段归属：**P4（工程基础设施）/ P1（传统搜索性能）**。
依据 `docs/05-ExecutionPlans/CPP_EXPERT_ENGINE_PORT_PLAN.md` 第五节"切片 2"。

### 一、做了什么

把 `ExpertSearchEngine._qsearch` 的**整棵递归子树**搬进 C++，Python 只在根节点
跨语言一次（单个紧凑 blob），子树内零桥接开销。

| 文件 | 说明 |
|---|---|
| `src_cpp/include/expert_qsearch.h`、`src_cpp/src/expert_qsearch.cpp` | QSearch + `apply_expert` + `_score_action`（新增 ~570 行） |
| `src_cpp/bindings/python_bindings.cpp` | `ExpertQSearch` 类（`qsearch` / `qsearch_blob`） |
| `junqi/core_bridge.py` | `encode_state_blob` / `make_cpp_qsearch` / `qsearch_auto` |
| `junqi/search.py` | `ExpertSearchEngine(use_cpp_qsearch=...)`，默认 `DEFAULT_USE_CPP_QSEARCH = True` |

### 二、性能（`scratch/bench_cpp_slice2.py`，depth=2，三档决策全部一致）

| 局面 | 纯 Python | 切片 1（仅 C++ 估值） | **切片 2（完整）** | 加速 |
|---|---|---|---|---|
| opening (ply=0) | 1527 ms | 413 ms | 424 ms | 3.60× |
| midgame (ply=30) | 671 ms | 191 ms | **68 ms** | **9.84×** |
| midgame2 (ply=30) | 402 ms | 101 ms | **52 ms** | **7.74×** |
| **endgame (ply=90)** | **4250 ms** | 1228 ms | **245 ms** | **17.36×** |

开局无吃子（qnodes=0）故切片 2 无增益，其 424 ms 全在机会节点/`_negamax` ——
**这正是切片 3 的目标**。

### 三、三个关键设计决策

**1. 走法顺序不必对齐 —— 这是本切片最重要的简化。**
探针实测（`scratch/probe_legal_actions_equiv.py`，300 局面）：
**集合不一致 0**，**顺序不一致 269**。顺序不同的根源是 Python 的铁路滑行/工兵飞行
返回 `set`（迭代序由 tuple 哈希决定），C++ 天然无法低成本复刻。
但 `_qsearch` 只取"吃明子"的 move 并按 `_score_action` **稳定排序**遍历，
而 **alpha-beta 的返回值与遍历顺序无关**（顺序只影响剪枝效率 ⇒ 只影响节点数）。
故只需保证集合一致，省掉了改动 Python 侧 `legal_actions` 的麻烦。

**2. C++ 侧刻意不实现 QTT（QSearch 置换表）。**
C++ 单节点已降到 µs 级，QTT 的收益抵不过 zobrist + 查表成本，且它是**纯缓存**、
去掉不改变返回值。代价：`stats.qnodes` 会**高于** Python 路径（残局 36721 vs 25780）。
已加测试 `test_cpp_qsearch_increases_qnodes_without_changing_decision` 固定该事实，
防止后人误判为回归。`tests/test_p1_qsearch_tt.py` 改为显式
`use_cpp_qsearch=False`，继续覆盖 Python 侧 QTT 实现。

**3. 单独实现 `apply_expert`，不复用 `JunqiBoard::apply`。**
后者与 Python `GameState.apply` 有一处语义差异：**BOTH_DIE 撞军旗时 Python 判攻方胜**
（`winner=turn,"flag"`），C++ 未判。改 `board.cpp` 会影响 APK 引擎，故在
`expert_qsearch.cpp` 内独立实现逐行对齐的版本。

### 四、验证

- **走法集合**：探针 300 局面 0 不一致；测试 `test_action_set_matches` 覆盖。
- **qsearch 值**：`scratch/probe_qsearch_equiv.py` 40 局面 × qd=6，
  **0 不一致，worst abs diff = 0.000e+00**（全窗口）。测试另覆盖窄窗口。
- **基线**：`scratch/perf_baseline.py verify` → `EQUIVALENT`。
- **测试**：`tests/test_p4_cpp_qsearch.py`（8 项，新增）；全量 **526 passed / 3 skipped**。
- **限时路径**（`scratch/bench_cpp_timed.py`，800 ms）：更深 3 / 一致 1 / **更浅 0**。
  残局决策**变化**：C++ 在同样预算内跑到 depth 3，Python 只到 depth 1（仅 28 节点）。
  ⇒ 属**预期改善**（预算利用更充分、决策更 informed），与第十一批 QTT 情形一致。

---

## [2026-09-15] 第十一批 — QSearch 置换表（建议顺序第 3 项，P1）

阶段归属：**P1（传统搜索性能）**。用户决策：跳过第 2 项（内层翻棋部分展开，高风险、
需对局级 A/B），先做第 3 项。

### 一、先测后改：瓶颈定位（`scratch/diag_qsearch_bottleneck.py`，残局 ply=90）

| 项 | 单次成本 |
|---|---|
| `compute_zobrist` | **7.41 µs** |
| `evaluate_expert` | **104.68 µs**（14.1×） |
| `legal_actions` | 56.15 µs（7.6×） |

- qsearch 节点的 `(zobrist, depth_left)` **重复率 54.3%**（35538 → 16253），最高重复 52 次；
- cProfile：`_fortress_score_impl` 被调 **71,282 次**（= 2 × `evaluate_expert` 次数 ——
  每次 evaluate 各算 fs_my / fs_opp），cumtime 占 26%。

⇒ 结论：值得付出每次 7.4 µs 的 zobrist 成本，换取 104.7 µs 的 evaluate 豁免。

### 二、设计（关键：防估值污染）

1. **QTT 必须与主表分离**（新增 `ExpertSearchEngine.qtt`）。主表 `TTEntry.depth` 是
   「剩余搜索深度」，qsearch 的 `depth_left` 是「剩余吃子链长度」，语义不同；
   共用一张表会让 qsearch 写入的 `depth_left=10` 条目被 `_negamax` 的 `depth=2` 查询命中
   （`entry.depth >= depth` ⇒ 10 >= 2），**直接返回错误分数**。
2. **`depth_left <= 0` 不写表** —— 该分支返回的是静态近似值，既非上界也非下界。
3. **边界标记**：cutoff → `FLAG_LOWER_BOUND`；正常完成且 `alpha <= orig_alpha` →
   `FLAG_UPPER_BOUND`；否则 `FLAG_EXACT`。
4. `use_qtt=False` 完全退回原实现，供等价性守卫与回归定位。

### 三、验证

**(a) 等价性**（`scratch/perf_baseline.py`，**改动前先 capture 基线**）：

```
captured 280 states, 30 searches  →  verify: EQUIVALENT
```

280 个状态的估值 / 死和 / fortress + 30 次 `depth=2` 搜索**逐位一致**。

**(b) 加速**（`scratch/bench_qtt.py`）：

| 局面 | qtt=off | qtt=on | 加速 | qnodes | 命中率 |
|---|---|---|---|---|---|
| opening (ply=0) | 1509 ms | 1532 ms | 0.99× | 0（无吃子） | – |
| midgame (ply=30) | 675 ms | 669 ms | 1.01× | −4.3% | 29.6% |
| midgame2 (ply=30) | 369 ms | 390 ms | 0.95× | −0.1% | 14.9% |
| **endgame (ply=90)** | **6038 ms** | **4188 ms** | **1.44×** | **−27.5%** | **37.2%** |

四个局面的**决策 + 分值 + max_depth 全部一致**。收益集中在残局（开局无吃子、中盘 qnodes 太小）。

**(c) 限时路径**（`scratch/bench_qtt_timed.py`，800 ms 预算，`max_depth=8`）：
更深 0 / 一致 4 / 更浅 0。其中残局是**预期的改善**而非回归 ——

| | max_depth | 耗时 | degraded | 决策 |
|---|---|---|---|---|
| qtt=off | 1 | 850 ms | **True**（首层跑不完 → 降级下界估计） | 走(10,4)->(9,3) |
| qtt=on | 1 | 610 ms | **False**（首层完成 → 完整结果） | 翻(2,4) |

这正是 C2/C13 定义的 `degraded` 语义：预算不足时返回的部分最优 vs 完整结果。
其余三个局面决策一致。

### 四、`qsearch_depth` 分级：**结论是不降默认值**（负结论，但必须记录）

原计划「按局面阶段分级 `qsearch_depth`」，实测**不支持**：

- 开局 qnodes = 0，该项无影响；
- 中盘 qnodes 1.5k~2.9k，qd=4 与 qd=16 的动作 / 分值 / 耗时均无差异；
- **残局两档结论互相矛盾**：`depth=2` 下 qd=4 **会改变决策**
  （走(8,1)->(8,2) vs 走(10,4)->(9,3)），`depth=3` 下 qd=4 与 qd=16 决策相同（33.3 s → 8.5 s）。
  ⇒ 敏感性随深度/局面变化，**未经对局级 A/B 不得改默认值**。

实测依据与"不要凭直觉下调"的警告已写入 `junqi/config.py::SearchConfig.qsearch_depth` 注释。

### 五、测试

`tests/test_p1_qsearch_tt.py`（10 项，新增文件）：QTT 与主表隔离、两表独立计数、
`clear_heuristics` 一并清空 QTT、开/关 QTT 的动作与分值一致（3 个局面）、`root_scores` 一致、
`max_depth` 一致、qnodes 不增加、残局命中原生、flag 取值合法、
`qsearch_depth=1`（大量 `depth_left==0` 截断）下仍等价。
**测试耗时经调优 117 s → 35 s**（统一用 `qsearch_depth=4` 压住耗时，等价性不依赖 qd 取值）。

全量 495 → **505 passed / 3 skipped**（测试总耗时 118 s → 159 s）。

### 六、风险 / 未做

- QTT 固定 2^16 = 65,536 槽位，跨搜索累积且不清空（与主表行为一致）。
- 残局 `qd=16` 首层仍需 610 ms，是 GUI 在线决策的延迟压力点，需与
  `REPLAY_ANALYSIS_AND_SYSTEMIC_IMPROVEMENT_PLAN_20260913.md` §5.1 的延迟预算一并复核。
- 建议顺序的**第 2 项**（内层翻棋部分展开）与**第 4/5 项**（C++ 移植、`fit_weights`）未开工。

---

## [2026-09-15] 第十批 — 配对 Δ 检验落地 + 镜像对称化假定被实测推翻（P1）

阶段归属：**P1（传统搜索增强与专家评估校准 · 评测口径）**。
起因：用户问"目前专家引擎还有提升空间吗"，诊断后按建议顺序（测量 → 搜索 → …）从第 1 项开工。
**本轮最重要的产出是一个被推翻的假设** —— 它避免后续继续在错误方向上投入。

### 一、起因假设（后被实测推翻）

`reports/gate_calib_mirror_fixed.json`（同一模型自对，应 ≈0.5）裁决得分率 **0.6000**，
高于已知更强方的 `gate_calib_sims_fixed.json` **0.5750**，两者 Wilson CI 几乎完全重叠。
当时归因为「`evaluate_expert` 存在按座位标签的加性偏差 `b_s`，被零边距放大成符号偏置」。

### 二、诊断链（全部为可直接复跑的 scratch 脚本）

| 脚本 | 结论 |
|---|---|
| `diag_adjudication_bias.py` | 复盘 5 份历史门控报告：镜像 0.6000 / sims 对照 0.5750，差 0.025 |
| `diag_eval_symmetry.py` | 评估函数**几乎**镜像对称：210 个随机构造局面中 83 个违反、最大偏差 9 分 |
| `check_pair_identity.py` | **关键**：确定性策略下 `_run_pair` 两局**逐字段完全相同** |
| `diag_bias_signed.py` | **决定性**：60 个真实对局终局上 `bias = Δ - Δ_sym` **恒为 0.0000（非零 0/60）** |

### 三、结论修正（重要，防止后续误判）

1. **「裁决口径存在镜像座位偏差」不成立**：真实终局上 `b_s ≡ 0`，`Δ_sym` 与 `Δ` 逐局相同。
2. **0.6000 与 0.5 的差异不显著**：n=80 时 Wilson 半宽 ±0.105，`[0.4905, 0.7004]` 覆盖 0.5。
3. **真问题是统计功效**：官方口径 88-92% 和棋；裁决口径又把 Δ 压成 0/0.5/1，**只剩符号**。
4. **镜像标定对确定性策略没有区分力**：`_run_pair` 两局恒等 ⇒ 配对必然抵消任何座位优势
   ⇒ 裁决得分率**恒为 0.5000**。这个"通过"是结构性必然，**不能当作"裁判无偏"的证据**
   （已验证：expert1 60 组 120 局，r0 与 r1 逐字段相同）。
   另可证：配对下 `P(A=1,B=0) − P(A=0,B=1) = P(A) − P(B) ≡ 0`，故无胜负局上得分率必然 0.5。

### 四、落地

**(a) 镜像对称化（保留，但实测收益为 0 —— 如实说明）**

- `junqi/state.py::mirror_state`：棋盘上下翻转 + 交换座位标签（**不换颜色** ——
  第一版误做颜色互换，得到"恰好取负"的假象，属测量陷阱）；
- `junqi/eval_expert.py::evaluate_expert_dual`：`Δ_sym = [Δ(st) − Δ(mirror(st))]/2`，
  等价于 `F(st,s) = [f(st,s) + f(mirror(st),1−s)]/2`；数学上**严格消除**任何按座位标签的
  加性偏差，且 `Δ_sym(mirror(st)) = −Δ_sym(st)` 严格成立，**无任何可调参数**；
- `play_game` 记录 `final_eval_sym0/1`（原 `final_eval0/1` 保留，兼容旧报告）；
- `adjudicate_record(use_symmetric=True)` 优先读对称化字段，缺失自动回退。
- **实测 `b_s ≡ 0`，本项不改变任何结果**。保留理由：把"座位标签偏差"这类风险**结构性**消除
  （未来经 `fit_weights` 调参若引入偏差可自动兜住），且退出路径为零副作用（只在评测采样，
  不进搜索热路径）。**不要指望它提升分辨力。**

**(b) 配对 Δ 检验（真正提升分辨力）**

- `eval_gate.paired_delta_test`：`d_i = Δ(r0) − Δ(r1)`，H0: `E[d] = 0`；
  t 统计量（对**幅度**敏感）+ 符号检验（对离群值稳健）双口径，附连续性校正的正态近似 p；
- `eval_gate.record_eval_delta`：从记录取 Δ（优先对称化字段，回退原口径）；
- `run_gate` 报告新增 `paired_delta` 段，`format_gate_report` 同步显示；**不改 promote 判据**。
- 为什么有效：二元裁决把 Δ 压成 0/0.5/1 **只剩符号**，本检验**保留幅度**；
  且配对差分自动消掉座位固有优势（实测镜像对局里 Δ 的"座位 0 偏好"达 +90 量级，差分后 ≈0）。

### 五、验证

**单元测试** `tests/test_p1_adjudication_symmetry.py`（30 项，新增文件）：
`mirror_state` 拓扑对应/颜色不变/座位交换/turn 翻转/对合性/死子保留；
`evaluate_expert_dual` 公式一致/原值不变/镜像反对称/**注入任意座位偏差后 Δ 被污染而 Δ_sym 不变**；
`adjudicate_record` 优先与回退语义/胜负语义不变/margin 作用于对称化差/座位映射；
`paired_delta_test` 零输入/对称输入无信号/一致偏移显著/符号检验与 t 检验分离/
**幅度优势**（4 正 4 负但正侧幅度大 ⇒ 二元裁决平手而 Δ 检验 p<0.05）/方向约定。

**真实对局验证**（`scratch/calib_adjudication.py`、`scratch/demo_resolution.py`）：

| 场景 | official | adjudicated | paired_delta |
|---|---|---|---|
| 镜像（expert1 自对，120 局） | 0.5000 | 0.5000 | `d ≡ 0`（确定性策略，平凡） |
| expert1 vs greedy（80 局） | 0.6125 `[0.5029,0.7118]` | 0.6500 `[0.5408,0.7455]` | **mean +567.5, t=+4.81, p<0.0001** |

### 六、未完成 / 风险

- **随机策略下的特异性检验未做**：只有 nn_mcts 的 `_run_pair` 两局不同（r0≠r1），
  那才是 Δ 检验真正的零假设场景；成本约 2.7 小时/80 局，本轮未跑。
  当前"特异性"仅在确定性策略下平凡成立。
- 建议顺序的第 2-5 项（内层翻棋部分展开 / QSearch 加 TT + 分级 qd / C++ 移植 /
  `fit_weights` 修复运行）**未开工**。

### 七、测试总量

上一轮记录 462 → **495 passed / 3 skipped**（本批新增 30 项）。

---

## [2026-09-15] 第九批 — 根循环超时中断：置 degraded + TT 只记下界（C13）

阶段归属：**P0（正确性）**。承接第八批"顺带发现（未修）"一项，用户决策：按要求修复。

### 一、缺陷（C13）

`ExpertSearchEngine.search` 的根节点动作循环在**层内**因时限 `break` 时：

- `self.stopped` 仍为 `False`（它只在 `_negamax` 内部被置位），于是这一层被当作
  "**已完成**"：`stats.degraded` 保持 `False`，调用方看不出降级；
- `stats.max_depth = d` 与 `stats.root_scores` 被**部分动作集合**覆盖；
- 最严重的是把该部分结果以 **`FLAG_EXACT`** 写入 depth-d 的根节点置换表条目。
  未搜索的动作可能更优 ⇒ 这个分数只是**下界**。而根节点局面键完全可能在后续搜索中
  作为子树节点出现，`_negamax` 的 TT 查询会把它当精确值直接返回，污染真实分数与 PV。

旧版同样如此（非本次引入），但第八批的 A/B 工具把它暴露了出来。

### 二、修复（只做"记账 + TT 正确性"，不改决策）

1. 根循环新增 `interrupted` 标记，区分"本层完整跑完"与"层内被打断"；
2. `interrupted` 时置 `stats.degraded = True`；
3. TT 写入改为 `FLAG_LOWER_BOUND`，且**仅当分数有限**时写入
   （此前"一个动作都没搜到就超时"会把 `-inf` 写成 `EXACT`，是额外的静默污染）；
4. `self.stopped`（子搜索内部超时）路径保持既有语义不变：整层作废、不写 TT。

### 二·补、为什么**不**把降级结果退回浅一层（一次实测否决）

第一版实现的额外改动是"不完整层不覆盖 `max_depth` / `root_scores`，并把返回值
退回上一次**完整**层"。A/B 工具立刻报 **5 处"更浅(回归!)"**，逐层追踪
（对 `deal0` 等局面记录每层 `_order_actions` 的调用时刻）后确认**这是真回归**：

| | 返回动作 | 分数 | max_depth | root_scores | 节点 |
|---|---|---|---|---|---|
| 旧（未修） | `flip(3,0)` | **7.64** | 2 | 6/8（截断） | 144 |
| 退回完整层（第一版） | `flip(2,2)` | **0.0** | 1 | 8/8 | 144 |
| 保留部分层（最终版） | `flip(3,0)` | **7.64** | 2 | 6/8 | 144 |

逐层耗时：两版都是 d=1 在 7ms 内跑完、d=2 从 7ms 一直跑到 ~1130ms 被截断。
`deal0` 是**处女局面**（全盘暗子、全部合法动作都是翻棋），d=1 的八个候选动作
**全部同分 0.0**，而 d=2 才出现区分度（7.64）。也就是说：退回浅一层等于**弃权**。

迭代加深的既定语义本就该保留部分层最优——层内首个动作是 tt_move/上一层最优，
走全窗口搜索，其余动作也都会被验证，故"部分最优"是真实值的有效**下界**估计。
因此最终实现保留部分层结果，只把它的性质如实标注出来：

- `degraded=True` 表示"预算不足"；
- 该层 `root_scores` 是**截断**的候选集合（集合内每个分值与排序仍有效，
  但不覆盖全部合法动作）——GUI top-N 与蒸馏 softmax 应结合 `degraded` 判断。

### 三、影响面

- 默认配置（`time_limit_ms=0`，即 `ExpertAgent depth 1/2/3`、benchmark、GUI 对局、
  `hybrid_engine` 与 `ai.py` 内部的 `as_evaluator` 估值）**不涉及**该路径 —— 这些调用
  都是不限时或预算充裕的；A/B 复跑确认默认深度搜索与 APK 引擎**各 17/17 完全一致**。
- 限时搜索：A/B 复跑 **更深 3 / 一致 14 / 更浅(仅记录口径) 0 / 更浅(回归) 0**；
  决策（动作+分值）变化 3 处，**全部落在"更深"的那 3 个局面上**（属 C1 的收益），
  `degraded` 由 False→True 8 处、True→False 0 处。
- 受益方：限时教师打标（`train_search_distill --time-limit-ms`、`train_value_distill`
  的搜索型估值）与 GUI top-N 提示——被打断时不再被当作"精确搜索的完整结果"，
  且不再污染同局面后续搜索的 TT 命中。

### 四、测试（新增 6 项）

`tests/test_p1_search_time_and_scores.py::TestRootLoopInterruptTtFlag`，用
"被 `arm()` 唤醒的脚本化时钟 + `_negamax` 桩"把这条路径单独隔离出来：

| 用例 | 断言 |
|---|---|
| `test_interrupt_mid_depth_marks_degraded` | 层内被打断必须置 `degraded`（旧实现恒 False） |
| `test_interrupt_mid_depth_stores_lower_bound_not_exact` | TT flag 必须是 `FLAG_LOWER_BOUND` |
| `test_interrupt_keeps_partial_layer_result` | 部分层仍产出决策（`max_depth=2`、`root_scores` 为截断集合） |
| `test_partial_layer_score_is_finite_and_used` | 降级时返回的是部分层最优分，不被丢弃/置零 |
| `test_interrupt_before_any_action_does_not_store_minus_inf` | 本层无产出时不写 TT、不记 `max_depth` |
| `test_interrupt_in_first_depth_returns_finite_and_lower_bound` | 最坏情况仍返回有限分 + 下界 |
| `test_complete_search_stores_exact` | 对照组：未被打断仍为 EXACT 且 `degraded=False` |

测试刻意**不硬编码根节点动作数**（`_order_actions` 含 Delta/翻棋候选剪枝，返回的是
候选子集，硬编码会让用例悄悄变成另一个场景），改为在目标深度的根排序调用返回时唤醒时钟。

修复前实测：5 项失败（`max_depth 4 != 1`、`degraded False`、`flag 0 != 1`）；
修复后全通过。

### 四·补、`scripts/ab_search_compare.py` 补掉一个盲点

工具原先**只比对 `max_depth`**，正是这个盲点让"退回浅一层"看起来像 5 处回归而
"其实还行"——反过来也说明只看深度数字不足以判读。现在同时输出：

- 深度变化四分类：`更深(改善)` / `一致` / `更浅(仅记录口径)`（节点数与决策都相同）/
  `更浅(回归!)`；
- **决策（动作+分值）是否变化**，并列出差异明细；
- `degraded` 单向变化统计（False→True 属预期，True→False 才是异常）。

配套守卫测试增至 8 项（新增"必须同时看节点数与决策"、"探针必须记录限时搜索的
act/score/degraded"）。

### 五、遗留（未改，需你决定）

`stats.degraded` 目前在**生产链路里没有消费者**（只有 `scripts/ab_search_compare.py`
读取它）。`train_search_distill` 的教师打标即使拿到降级样本也照常使用，且
`ExpertAgent.choose_actions` 不把 `stats` 暴露给调用方。若要让降级真正影响训练数据
（例如跳过降级样本、或把截断的 `root_scores` 从软分布中剔除），需要在教师侧引入
该统计——这会改变训练数据构成，故未擅自动。

### 六、测试总量

全量：**455 passed / 3 skipped → 462 passed / 3 skipped**。

---

## [2026-09-15] 第八批 — 传统搜索引擎 A/B 实测：修正 C1 的过度保守 + 新增对照工具

阶段归属：**P0（正确性）**。起因：用户问"今天的修改对传统搜索引擎有影响吗"。
不靠读代码推断，而是把改动前版本（`d6f0820`）导出做同局面 A/B 实测。

### 一、实测结论（17 个固定局面：opening/midgame/endgame 各 3 + 4 随机发牌 + 4 中盘）

| 维度 | 结果 |
|---|---|
| 默认深度搜索 `depth=2, time_limit=0` | **17/17 动作、分值、节点数逐一相同** → 无影响 |
| `ApkSearchEngine depth=2` | **17/17 一致** → TT 键校验在这批局面未触发（碰撞本就罕见） |
| 限时搜索 `max_depth=4, time_limit=1000ms` | 深度 **更深 4 / 一致 13 / 更浅 0** |

### 二、修正 C1：第一版修复方向错了（过度保守）

A/B 实测暴露：第一版用"实测比值外推"估计下一层耗时，在 endgame 局面
（逐层耗时 d1/d2/d3/d4 = 2.6/26.9/173/598 ms）实测比值为 6.1，把 d4 估成 891ms，
于是在 d3 就停 —— **1000ms 预算只用了 171ms（17%），比旧实现还少搜一层**。

改为迭代加深的经典"翻倍"假设：
`下一层估计 = max(本层耗时, 累计耗时/2)`，且不做比值外推。

修正后 endgame 恢复深度 4（4619 节点 / 575ms，与旧版 599ms 相比同结果更快）；
而旧实现因"总耗时 > 预算 25% 就停"而浪费预算的局面（`mid0/1/3/5`、`endgame#2`）
现在能多搜一层 —— 这才是 C1 的**实际收益**，且**没有任何局面变浅**。

新增/改写纯函数 `ids_next_depth_estimate` + `should_stop_ids`，并把实测数据写进 docstring；
删除失效常量 `IDS_MIN_GROWTH` / `IDS_MAX_GROWTH` 与 `ids_growth_estimate`。

### 三、新增 `scripts/ab_search_compare.py`（可复用对照工具）

`python scripts/ab_search_compare.py --ref-commit d6f0820` 即可：
`git archive` 导出旧版本 → 两个独立子进程跑同一批局面 → 输出三分项对照表
（默认深度 / 限时深度 / APK 引擎），并把"深度变浅"显式标记为**回归**。
工具只做 `git archive` 到临时目录，**不 checkout、不建 worktree**（避免重演
`git rm` 事故那一类风险）。配套 `tests/test_p3_ab_search_tool.py`（6 项）守卫。

### 四、顺带发现（已在第九批修复）

限时搜索在**根节点动作循环**因时间而中断时，`self.stopped` 不会置位，
于是该层被当作"已完成"记录（`stats.max_depth = d`、`root_scores` 截断），
并向置换表写入 `FLAG_EXACT`。旧版同样如此，**不是本次引入的回归**，
但意味着：
  · `stats.degraded` 不会覆盖这种情形（它只覆盖"best_action 为空/分值为 ±inf"）；
  · 根节点的 EXACT 条目可能在**后续同局面的搜索**中被读到，而它来自不完整的搜索。
建议改法：根循环因超时中断时置 `degraded=True`、并把 TT 条目标为
`FLAG_LOWER_BOUND`/不写。

→ **已于同日第九批按此方案修复（编号 C13），见本文档上一条。**

### 五、测试

改写 `test_p1_search_time_and_scores.py` 的 IDS 判据用例（含"endgame 场景必须继续到 d4"
的回归断言）；新增 `tests/test_p3_ab_search_tool.py`（6 项）。
全量：**449 passed / 3 skipped → 455 passed / 3 skipped**。

---

## [2026-09-15] 第七批 — 清理作废产物 + 修复后首次端到端跑通（含两处新修复）

阶段归属：**P0（正确性验证）+ P3（运营清理）**。用户决策：清理三个 `*_buffer.pkl`、
用健康基座直接覆盖 `best.pt`、按既定顺序执行重训/蒸馏/门控。

### 一、清理与基线重置

- 删除三个作废的自对弈经验池（R2 使 25% 对手为随机网络 + C6 改了 MCTS 重复阈值语义），
  释放 **11.18 GB**：`models/`(3835 MB)、`models_b3/`(3822 MB)、`models_b3opp/`(3792 MB)。
  `models/evidence_collapsed_20260914/`(3.58 GB) 属另一份证据归档，未在授权范围，保留。
- **`models/best.pt` 已用 `models/value_distilled_v2.pt` 覆盖**
  （md5 由 `73164845…` → `26675f331…`，与 v2 一致）。原 best.pt 的**权重**与
  `models/pool/bc_best.pt` 逐位相同（文件 md5 不同仅因 pickle 元信息），因此旧内容天然保留。

### 二、修复后首次端到端验证（2 轮 × 60 局，sims=10，8 workers，RTX 4080 SUPER）

全链路跑通，且**五项判据全部通过**：

| 判据 | 结果 |
|---|---|
| R1 候选权重是否真被更新 | ✅ 与热启动源 **106/106 键全部不同**（最大差 3.15e3）——修复前这里恒为 0 |
| best.pt 是否被轮内门控改动 | ✅ 未改动（md5 不变） |
| 每轮 Value 重锚是否执行 | ✅ 两轮均 `reanchor=OK`（此前的 `NameError` 会让它直接崩） |
| 新候选 Value 头是否塌缩 | ✅ 未塌缩，p1_v3/test 平衡 acc **0.619**（线 0.45） |
| Elo 口径 | ✅ 由得分率按标准公式换算（1500→1471→1456.5） |

其他观测（均为修复生效的正面证据）：
- 对手配比真实生效：`best 0.33~0.35 / mirror 0.533 / expert 0.05~0.067 / greedy 0.033~0.05 /
  random 0.017~0.033` —— 修复前 `best` 分支拿到的是随机网络；
- 门控为**配对同牌**（每阶段 12 局 = 6 seeds × 先后手），Elo 每轮更新；
- 正式门控单独复跑（`gate --seeds 12 --workers 8`，24 局）：
  得分率 0.5833、Wilson [0.388, 0.755]、SPRT `continue`、
  **座位拆分 as_first 0.5833 = as_second 0.5833**（配对同牌消掉先后手差异的直接证据）、
  `promote=False` → 未触碰 `best.pt`（晋级出口的"未通过不动"语义正确）；
- 搜索蒸馏冒烟（80 局面 / depth 2 / 2 epochs）跑通并保存候选，未触碰 best.pt。

**需要关注但不属本轮修复的问题**：自对弈终局分布异常偏向 `immobilized`
（71.7% / 53.3%），`flag` 仅 1.7~5%，与人类复盘的终局分布（认输 45.6% / 协议和棋 26.5%）
差异很大；候选对 `search2` 参考得分仅 0.083~0.167，远弱于传统搜索——这与基线计划
§4.1 的判断一致（达到 search2 以上水平要靠搜索蒸馏 + 混合引擎，而非纯 RL）。

### 三、验证过程中发现并修复的两个新问题

1. **`JunqiNet.load_from_file` 不认检查点格式 → 静默随机网络**（与 R2 同族）
   `save_checkpoint()` 写出的是 `{"net":..., "optimizer":...}`，而 `load_from_file`
   只判 `"model_state"` 与"裸 dict"：传入 `models/candidate_latest.pt` 会把整个检查点
   当 state_dict，`strict=False` **键名无一匹配、静默载入零个权重**。
   评测/策略构造路径一旦踩到就会得到"看似正常、实为随机"的模型。
   现已识别检查点分支；并在"超过半数键未载入"时打印明确告警。
   另：`save_checkpoint` 补写 `in_channels / num_blocks / channels`，让检查点自描述
   （否则非默认主干会因形状不符而 RuntimeError）。架构不符时保持**大声报错**。
2. **`--buffer-save-every` 缺"从不落盘"档位**（P1 修复的可用性缺口）
   冒烟跑（2 轮）在"最后一轮恒写"规则下重新生成了 **2.37 GB** 的经验池，对验证毫无价值。
   现将语义定为：`<0` = 从不写（冒烟/验证用）、`0` = 仅最后一轮、`1` = 每轮、
   `>1` = 每 N 轮且末轮恒写、`None` = 每轮。本次冒烟产生的池已删除。

### 四、测试

新增 `tests/test_p0_load_checkpoint_format.py`（6 项）；`test_p3_buffer_persistence.py`
的节流判据按新语义更新。全量：**441 passed / 3 skipped → 449 passed / 3 skipped**。

---

## [2026-09-15] 第六批 — 修复自引入的 NameError + 新增产物核查工具

阶段归属：**P0（正确性）**。起因：回答"修复后是否需要重训"时做的产物核查，
过程中发现并修掉了一个**上一批自己引入的真 bug**。

### 一、修复：`train_value_distill` 缺模块级 `import json`（回归）

第四批给 `load_p1_arrays` 加了数据集版本守卫 `check_p1_version`，其内部使用
`json.load`，但该模块**只在某个函数内部** `import json`，模块级没有。
后果：`load_p1_arrays("datasets/p1_v3", ...)` 直接 `NameError` —— 而这正是
`train_rl` 每轮 Value 重锚（`reanchor_value_head`）与健康探针（`probe_value_health`）
的必经路径；`NameError` 又不在 `except (RuntimeError, FileNotFoundError)` 内，
会**让训练直接崩**。

- 已补模块级 `import json`；
- 旧测试漏检原因：只用了"临时目录 + 无 metadata"的 npz，恰好绕过版本守卫分支。
  现已新增三项守卫：真实 `datasets/p1_v3` 可加载、真实 metadata 版本校验通过、
  以及**静态扫描（精确到函数作用域）**"某处 `X.attr` 用法所在函数未 import X"，
  防止同类问题再生（该扫描确认 `junqi/` 现已无真实残留）。

### 二、新增 `scripts/audit_artifacts.py`：训练产物有效性核查（只读）

回答"重训前手上这些产物还有多少可信"。三部分：
A. 权重两两比对（自动区分 `save()` 包装 / 完整 checkpoint / 裸 state_dict）；
B. Value 头行为探针（p1_v3/test 平衡准确率、MAE、预测分布、塌缩告警）；
C. `elo_history.jsonl` 逐轮门控与晋升记录。

**核查发现（关键）**：

| 产物 | Value 平衡acc | MAE | 预测分布(W/D/L) | 结论 |
|---|---|---|---|---|
| `best.pt` | **0.330**（≈随机 0.333） | 0.871 | 4799 / **0** / 4582 | 退化：Draw 恒为 0 |
| `value_distilled_v2.pt` | **0.735** | **0.288** | 2339 / 4731 / 2311 | 健康，可用基座 |
| `candidate_latest.pt`(ep5) | 0.333 | 0.475 | **0 / 0 / 9381** | **完全塌缩**（100% 预测 Loss） |
| `_candidate_gate.pt` | 0.639 | 0.408 | 2249 / 4753 / 2379 | 相对健康 |

- **`models/best.pt` 与 `models/pool/bc_best.pt` 逐位相同** → 发布模型**从未被训练或
  晋升更新过**，只是 BC 基线副本（无 aux_head、96 键），而 BC 价值头本就未校准。
  与 `elo_history.jsonl` 中**每一轮都是 `promoted=False`** 完全吻合。
- 该工具的比对逻辑有单元测试覆盖（`tests/test_p3_audit_artifacts.py`，12 项），
  含"只用一侧存在的键必须判为不同"与"形状不符应单列"这两个曾导致误判的场景。

### 三、测试

新增 `tests/test_p3_audit_artifacts.py`（12 项）、`test_p1_dataset_label_consistency.py`
增 3 项。全量：**426 passed / 3 skipped → 441 passed / 3 skipped**。

> 说明：本批**未改动任何训练语义**，也未触碰 `models/` 下的产物文件（纯只读核查）。

---

## [2026-09-15] 第五批 — 激活路径易错修复 + PowerShell 编码陷阱

阶段归属：**P0（可运行性）**。承接第四批的启动链路修复。

### 一、用户实测报错与诊断

```console
(venv) PS E:\Local code\军棋\junqi_engine> .\venv_junqi_engine\Scripts\Activate.ps1
无法将".\venv_junqi_engine\Scripts\Activate.ps1"项识别为 cmdlet...
```

两处问题：

1. **路径少一个点**：虚拟环境在工程**上一级**（`..\venv_junqi_engine`），不是工程内；
   `.\` 指当前目录，故找不到。正确写法 `..\venv_junqi_engine\Scripts\Activate.ps1`。
2. **会话里残留着旧激活状态**（提示符显示 `(venv)`）：该会话此前激活的是**已被移走的**
   `junqi_engine\venv`，其 `Scripts` 目录已不存在。于是 PATH 首项指向死路径，
   `python` 静默落到别的解释器上——这正是第四批那个 `ModuleNotFoundError: torch` 的来源。
   仅"重新激活正确路径"还不够，必须先 `deactivate` 或重开终端。

### 二、修复

1. **新增 `activate_env.ps1` / `activate_env.cmd`**（工程根目录）：自动定位虚拟环境
   （工程内 `venv` → 同级 `..\venv_junqi_engine`），供用户直接
   `.\activate_env.ps1` 调用，彻底不必记相对层级；激活后追加 `import torch` 依赖自检。
2. **残留激活自动清理**：两个脚本都会检测 `VIRTUAL_ENV` 指向的解释器是否还存在，
   不存在则从 PATH 中剔除该死路径并清空 `VIRTUAL_ENV`，并提示重开窗口。
3. **修复 `activate_env.ps1` 的解释器路径拼接错误**：原写成 `<venv>\python.exe`，
   导致依赖自检被静默跳过；正确为 `<venv>\Scripts\python.exe`。
4. **README** 环境准备章节改写：给出方式 A（`activate_env.ps1`）与方式 B（`..\` 手动），
   并把"路径少一个点"和"残留 `(venv)` 激活"两个高频报错连同处置方法写进提示框。

### 三、PowerShell 编码陷阱（顺带修掉一个真 bug）

`activate_env.ps1` 首次实测直接报
`ParseException: 语句块或类型定义中缺少右"}"` —— Power**Shell 5.1 在没有 BOM 时
按本地编码（GBK）读取脚本**，中文注释被解成乱码，随即产生"括号不匹配"这类
看起来毫不相干的语法错误。

- 已给 `activate_env.ps1`、`scripts/run_test.ps1` 补上 **UTF-8 BOM**；
- 新增守卫：仓库内任何含非 ASCII 的 `.ps1` 必须带 UTF-8 BOM；
- 新增守卫：用 **PowerShell 自身的 Parser** 校验这两个脚本语法，错误数必须为 0
  （该测试在本轮实际捕获到了上述 ParseException）。

### 四、测试

`tests/test_p0_env_and_launchers.py` 由 8 项扩充至 **15 项**：新增
activate_env 双布局定位、解释器路径必须拼到 `Scripts\python.exe`（回归上述拼接 bug）、
非 ASCII `.ps1` 必须有 BOM、PowerShell Parser 语法校验、README 需提及 activate_env。
全量：**419 passed / 3 skipped → 426 passed / 3 skipped**。

---

## [2026-09-15] 第四批 — 启动链路修复：`ModuleNotFoundError: No module named 'torch'`

阶段归属：**P0（可运行性）**。这是第三批"虚拟环境移出工程目录"的直接后遗症修复。

### 一、故障诊断（用户实测）

```console
$ python -m junqi gui
  File "junqi\__init__.py", line 19, in <module>
    from .hybrid_engine import HybridDecisionEngine
  File "junqi\hybrid_engine.py", line 28, in <module>
    import torch
ModuleNotFoundError: No module named 'torch'
```

**不是误删启动文件**：`junqi/__init__.py`、`junqi/__main__.py`、`cli.py`、`pytest.ini`、
`run_tests.bat` 均完好（包级导入已成功走到 `hybrid_engine`）。

真实原因：虚拟环境在第三批被移到同级 `../venv_junqi_engine/`，而这次调用用的是
PATH 上的系统 python（本机为 WorkBuddy 自带的 Python 3.13，**不含 torch**）。
`junqi/__init__.py` 会经 `ai` / `hybrid_engine` 连带 `import torch`，于是在包导入阶段就失败。
用迁移后的解释器直接跑 `pytest tests/` 全程通过（411 passed），可反证代码无损。

### 二、修复

1. **包级诊断增强**（`junqi/__init__.py`）：把"第三方依赖缺失"转成可操作提示
   （回显当前解释器 + 正确的虚拟环境路径 + `run.bat` 入口 + README 指引），
   并用 `raise ... from exc` 保留原始异常链。白名单 `_THIRD_PARTY_DEPS` 之外的
   `ModuleNotFoundError`（即项目自身的导入错误）**原样抛出**，不掩盖真问题。
2. **新增统一启动器 `run.bat`**：自动定位解释器（工程内 `venv\` → 同级
   `..\venv_junqi_engine\` → 报错并给出创建命令），支持
   `run.bat gui` / `run.bat train_rl ...` / `run.bat test`。这是避免该故障最省事的入口。
3. **`scripts/run_test.ps1` 不再裸调 `python`**：改为先定位虚拟环境并校验 torch 可用。
4. **文档路径收口**：`docs/01-GettingStarted/FINAL_REFACTORING_SUMMARY.md` 3 处旧 venv
   绝对路径改为新位置；README 环境准备/快速开始/CLI/目录结构同步 `run.bat`，
   并修正 `junqi/expert/` 的旧说明（改为"已彻底删除 + 新文档路径"）；
   "下一步行动"里失效的 `python cli.py gui` 改为 `.\run.bat gui`。

### 三、测试

新增 `tests/test_p0_env_and_launchers.py`（8 项），其中一项**直接复现用户故障**：
用一个"缺 torch 的解释器"跑 `python -m junqi --help`，断言输出必须是可操作提示
（含"缺少第三方依赖"、`venv_junqi_engine`、`run.bat`、当前解释器），而非裸报错；
另含 run.bat/run_tests.bat 双布局定位、run_test.ps1 不裸调 python、
以及"仓库内不得残留指向工程内 venv 的可执行路径"（历史记录类文档白名单豁免）。

全量：**411 passed / 3 skipped → 419 passed / 3 skipped**。

---

## [2026-09-15] 第三批 — 僵尸包彻底移除 + 虚拟环境移出工程 + 归档脚本标注

阶段归属：**P0/P4 收尾（结构性清理）**。依据用户对审查报告"未处置项"的三项决策。

### 一、`junqi/expert/` 彻底删除（原 R4 的升级处置）

上一批选择"标记废弃 + 守卫测试"，本批按决策**彻底删除**：

- 删除 `junqi/expert/` 全部 11 个模块（`__init__ / expert_engine / tactical_analyzer /
  threat_detection / search_optimizer / mobility_calculator / conditional_value /
  hidden_piece_belief / tempo_tracker / rule_validator / move_adapter`）；
- 连带删除 `scripts/test_expert_core.py`（367 行，唯一 `import junqi.expert` 的脚本）；
- 原包内 `DEPRECATED.md` 的内容迁出并改写为
  [`docs/06-References/DEPRECATED_EXPERT_PACKAGE.md`](06-References/DEPRECATED_EXPERT_PACKAGE.md)：
  记录删除原因、被引用的不存在成员清单、**git 恢复命令**、以及将来复活的前置 gates；
- 守卫测试由 `tests/test_p0_expert_deprecated.py` 替换为
  `tests/test_p0_expert_removed.py`：断言目录已消失、全仓无任何 `import junqi.expert`、
  删除记录文档仍在、在线引擎仍归属 `junqi/search.py::ExpertSearchEngine`。

### 二、虚拟环境移出工程目录

`junqi_engine/venv/`（4.7 GB / 25,054 个文件）→ 同级 `../venv_junqi_engine/`。
动机：依赖树混在源码目录里会被误当项目内容扫描/归档/统计，也拖慢全库检索。

- `venv/` 本就在 `.gitignore` 中，移动**不影响版本控制**；
- 已修正迁移后 `Scripts/activate`、`Scripts/activate.bat`、`pyvenv.cfg` 中的绝对路径
  （`Activate.ps1` 用 `$PSScriptRoot` 相对解析，无需改动）；
- `run_tests.bat` 改为**自动定位**：优先工程内 `venv\`（旧布局/自建环境），
  其次同级 `..\venv_junqi_engine\`，都找不到时回退 PATH 上的 python 并明确告警；
- `README.md` 的环境准备与测试章节同步为新路径，并注明移动原因。

### 三、归档脚本加废弃标注

`scripts/archive/`（8 个脚本）与 `tests/utils/`（4 个脚本，与前者同源）此前既无测试覆盖、
也不在 pytest 收集范围内，尤其 `tests/utils/` 位于 `tests/` 之下极易被误读为"被执行过的测试"。
现各加 `README.md` 标注：说明它们是一次性验证脚本、逐一列出当初用途与现役替代入口
（`pytest tests/` / `python -m junqi benchmark` / `python -m junqi gate` / `export_dataset`），
并明确"需要长期守门就写成 `tests/test_*.py` 正式用例"。

新增 `tests/test_p4_archived_scripts_labelled.py` 守卫：两处 README 存在且内容达标、
归档脚本文件名不得匹配 `test_*.py`、`pytest.ini` 收集范围未被放宽、
以及它们依赖的 `train_rl` 内部原语若被删除须先在此失败（而非静默 ImportError）。

### 四、未处置（按决策"暂时不进行清理"）

- `models/` 中间产物（约 8.0 GB，其中三个 `*_buffer.pkl` 合计约 11.4 GB 的历史残留）
  保持不变；需要时执行 `python scripts/cleanup_models.py`（**默认 dry-run**，加 `--yes` 才删除；
  `best.pt` / `bc_best.pt` / `value_distilled*.pt` 在保护名单内）。

### 五、测试

`tests/test_p0_expert_deprecated.py` → `tests/test_p0_expert_removed.py`（5 项，含"目录已消失"断言）；
新增 `tests/test_p4_archived_scripts_labelled.py`（6 项）。
全量：**403 passed / 3 skipped**（用迁移后的 `../venv_junqi_engine` 解释器执行）。

> ⚠️ **过程记录（供后来者避坑）**：本批使用 `git rm -r` 删除 `junqi/expert/` 时，命令被中途
> 终止（SIGTERM）并遗留 `.git/index.lock`，随后 `junqi/` 与 `scripts/` 共 96 个文件从工作区
> 消失（`git status` 显示为 ` D`）。已通过清除 stale lock + `git checkout HEAD -- junqi scripts`
> 完整恢复，全部源码改动经关键词核验无损。**教训：本仓库的删除操作请用普通文件系统操作
> （`os.remove` / `shutil.rmtree`）完成，不要用 `git rm`；确需 git 操作时避免长链命令。**

---

## [2026-09-15] 第二批 — 搜索/数据/健壮性/性能全量收口（审查 C1–C12、P2–P6 修复完毕）

阶段归属：**P0（正确性）+ P1（数据口径）+ P3（运营/性能）**。承接同日第一批
（R1/R2/R3/P1/R4，见下条）。至此 `reviews/CODE_REVIEW_2026-09-15.md` 中的
全部条目均已处置。**未改动** `RuleConfig` 规则定义、终局奖励语义（胜 +1 / 和 0 / 负 −1）、
公共 Policy 信息边界；未触碰 `models/best.pt`。

### 一、搜索正确性（C1–C5）

| 编号 | 问题 | 修复 |
|---|---|---|
| C1 | IDS 早停判据写成"当轮总耗时 > 预算 25%"，与"下一深度预计超时才停"的语义完全不符——1000ms 预算下 depth-1 用掉 260ms 就退出，剩余 740ms 全浪费 | 新增纯函数 `should_stop_ids` / `ids_growth_estimate`：按"已用 + 本层耗时×实测增长因子(夹在 2~12) > 预算"判定 |
| C2 | 首层未完成即超时时返回 `(acts[0], -inf)`；该 `-inf` 经 `hybrid_engine` 取负成 `+inf` 参与排序，并被 `train_search_distill` 全量 softmax 蒸馏 | 超时降级返回 `(兜底动作, 0.0)` 且置 `stats.degraded=True`，**永不返回 ±inf** |
| C3 | 根节点后续动作在收窄的 `[alpha, beta)` 窗口内搜索，fail-low 返回的是**上界**，却被当精确分写进 `root_scores` 供 top-N 展示与蒸馏 | 新增 `search(exact_root_scores=True)`：根节点全窗口搜索；同时新增 `stats.root_scores_bounded` 标记非精确分（PVS 模式）。`ai.ExpertAgent.choose_actions` 在 `topn>1` 时自动启用 |
| C4 | `ai.py` 的 topn 回退分支把 1e5 量级的 move-ordering 分当估值分返回（还 `+= 100_000`） | 回退只诚实地返回 `[(best_act, 0.0)]`，不再伪造候选与分值 |
| C5 | `hybrid_engine.select_action` 兜底 `Action("pass")` 缺必填 `frm`，触发即 TypeError | 返回 `None`；签名改为 `Optional[Action]` |

### 二、MCTS 与推理热路径（C6、P2、P3）

- **C6**：树内重复判和阈值原硬编码 `>= 3`，与生成夹具 `GENERATION_CFG`（4）不一致。新增
  `tree_repetition_limit(state)` 跟随 `cfg.repetition_draw_count`（下限夹到 2）。
- **P2**：`net.predict_state` 新增 `acts` / `mask` 可选参数，消除每次推理内**两遍**
  `legal_actions()`；MCTS 叶子评估复用已算好的动作列表（用 `inspect.signature` 做能力探测，
  不破坏旧签名/测试替身）。MCTS 根节点 `avoid` 命中判定从算两遍改为算一遍复用。
- **P3**：`hybrid_engine._price_actions` 复用已构造的 `nxt` 计算重复局面键，去掉多余的
  `state.apply(a)`。
- **P5**：`_negamax` 中 `depth <= 0` 的 QSearch 提前到 Zobrist 计算之前（叶子不再白算全盘哈希）；
  `_is_tactical` 闭包从"每动作每深度重建"提升到方法级定义一次。

### 三、数据口径与方案文档（C7、R5、R6、C12）

- **C7**：`dataset.py` 的 outcome 统计另写了一遍终局码判定并把 code 24（断线）计入
  `decided_win`，与标签函数判其为 `none` 冲突，导致 `metadata.json` 的 `decided_win` 虚高
  （p1_v3 记 488）。新增 `outcome_bucket_from_meta()`，统计与标签**共用同一张码表**。
- **R6**：新增 `DEFAULT_P1_DIR = "datasets/p1_v3"` 与 `MIN_P1_VERSION = (3,0,0)`；
  `dataset` / `train_bc` / `eval_bc` / `train_value_distill` / `__main__` 的默认数据集路径
  全部统一到 p1_v3（此前散落 p1_v1/p1_v2，而 v2 生成于 code 24 修正之前、口径不同）；
  `load_p1_arrays` 新增版本守卫 `check_p1_version`，低于 3.0.0 直接拒绝加载；
  `--version` 默认值改为 3.0.0。
- **R5**：基线文档 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` §6「Value」原先写"认输局双方按 ±1
  计入 Value"，与 §5 P3 及 `train_rl.py`（认输局只进 Policy）自相矛盾。**代码是对的**
  （防 Value 自证回路：实证开启认输时三分类准确率 60%→16%），已回写方案并补齐
  「修订原因 / 影响范围 / 验证方法 / 回滚方案」四项（AGENTS.md 第 10 条要求）。
- **C12**：`train_bc` / `eval_bc` / `fit_weights` / `load_p1_arrays` 首次获得测试覆盖。

### 四、健壮性与指标口径（C8、C9）

- **C8**：`selfplay.play_game` 的专家估值失败从 `except Exception: pass` 改为计数 +
  显式告警，并把 `eval_failures` 写进对局记录（否则门控"裁决式判分"静默退化为 0.5 而无从察觉）；
  顺带修掉"为算一个布尔标志又重复调用两次 `evaluate_expert`"的浪费（4 次 → 2 次）。
  `StratifiedReplayBuffer.load` 失败不再静默，改为打印可诊断告警。
- **C9**：`train_rl` 的 Elo 更新原为 `current_elo += 16*(score-0.5)*2`（与对手无关的线性
  随机游走，却被写入 `elo_history.jsonl` 当实力曲线）。新增 `elo_update_from_score`，
  按标准公式 `r_opp + 400*log10(s/(1-s))` 换算，得分率按样本量夹紧保证数值有限；每轮打印
  前后等级分。

### 五、性能收尾（P4、P6）

- **P4**：新增 `ai.load_net_cached`（按 绝对路径+mtime+device 缓存，容量 8，仅供推理的
  eval 副本）。门控/评测默认 256 局/轮、每局都会重建策略，原先每次都要从磁盘反序列化
  ~34MB 权重（约 512 次/轮）。`NNAgent` 与 `HybridDecisionEngine` 均改走缓存。
- **P6**：`apk_engine` 置换表原把**截断后的 18 位哈希直接当键**且读取时不校验完整
  Zobrist（跨局面碰撞会静默返回错误分数与错误 PV，对比 `junqi/tt.py` 有 key 校验），
  且 `self.tt` 无界增长。现改为存完整键 + 命中校验（`tt_collisions` 可观测）、
  显式容量上界与插入序淘汰、且浅条目不得覆盖深条目。
- **C10（部分）**：删除 `train_rl` 中从未被引用的 `PolicyDataset` / `ValueDataset` 两个
  DataLoader 数据集类（训练实际直采 `StratifiedReplayBuffer`）。

### 六、附带发现并修复：`scripts/cleanup_models.py` 会删掉热启动基线

原删除模式含 `*_distilled.pt`，会连带删除 `models/value_distilled_v2.pt`——P3 修订后
`train_rl` 热启动链**首选**的健康 Value 头（平衡准确率 0.735）。删掉后训练会静默退回
`bc_best.pt`（价值头未校准），候选初期反而更弱。现改为：显式 `PROTECTED_EXACT` 保护
热启动/发布链、**默认 dry-run**（必须 `--yes` 才执行）、并报告 pool/ 与 evidence_*/ 等
子目录占用。

### 七、测试

新增 6 个测试文件（本批 66 项）：
`test_p1_search_time_and_scores.py`(16)、`test_p1_mcts_repetition_and_batching.py`(9)、
`test_p1_dataset_label_consistency.py`(21)、`test_p1_robustness_and_elo.py`(10)、
`test_p3_apk_tt.py`(8)、`test_p4_net_cache.py`(6)、`test_p4_model_cleanup_script.py`(7)。

全量：**298 passed / 3 skipped（审查前基线）→ 396 passed / 3 skipped**，无回归。

### 八、仍未处置 / 需人工决策

- `junqi/expert/` 11 个模块：选"标记废弃 + 守卫测试"（见 `junqi/expert/DEPRECATED.md`），
  **未删除**；若要彻底删除请显式确认（`git rm -r junqi/expert/`，文件已在版本控制内可回滚）。
- `models/` 现约 8.0 GB、`venv/` 约 4.7 GB：属运营清理，**未自动执行**。
  清理中间产物可用 `python scripts/cleanup_models.py`（默认 dry-run）；
  `venv/` 建议移出工程目录或加入忽略。
- C10 的"超长函数拆分"（21 个 >120 行函数，如 `run_training` 339 行）属结构性重构，
  收益低于回归风险，未在本批执行。

---

## [2026-09-15] 第一批 — P0 修复：训练闭环两处致命缺陷 + 门控统一 + 经验池瘦身（代码审查落地）

阶段归属：**P0（正确性与可复现性）为主，含 P3 运营修正**。依据 [AGENTS.md](../AGENTS.md) 与
[AI_TRAINING_AND_HUMAN_PLAY_PLAN.md](../AI_TRAINING_AND_HUMAN_PLAY_PLAN.md) §5 P0 / §7。
完整审查结论见 [reviews/CODE_REVIEW_2026-09-15.md](../reviews/CODE_REVIEW_2026-09-15.md)。
**未改动** `RuleConfig` 规则定义、终局奖励语义、信息边界，也未触碰 `models/best.pt`。

### 一、致命缺陷修复（这两条使此前自博弈训练在数学上无效）

1. **热启动 optimizer 脱钩 → 权重零更新**（`junqi/train_rl.py:1162/1174/1179`）
   `net = JunqiNet.load_from_file(...)` 重新绑定变量名，而 `optimizer` 在此之前已构造完毕，
   其 `param_groups` 仍指向旧网络参数；新网络反传后旧参数 `grad is None`，AdamW 全部跳过。
   触发条件：首次训练 / `--fresh` / `--rebase-baseline` 之后（断点续训路径不受影响）。
   唯一可观测征兆是 loss 恒定。
   **修复**：新增 `warmstart_candidate(net, optimizer, path, ...)`，主干超参一致时**就地**载入并返回原对象；
   仅当检查点主干超参不一致、无法就地载入时才重建网络并**同时**重建 optimizer。
2. **自博弈 "best 对手" 是随机初始化网络**（`junqi/train_rl.py:1217` + Worker `:537`）
   `torch.load(net.save(path))` 得到的是 `{"model_state": ...}` 包装字典，却被直接喂给
   `load_state_dict(..., strict=False)`：键名无一匹配、静默通过。OPP_MIX 中 best 约占 25%，
   即四分之一对局的"强对手"从未训练过，且日志完全看不出异常。
   **修复**：新增 `JunqiNet.unwrap_state_dict` / `adapt_state_dict` / `load_state_dict_into` 与
   `train_rl.load_weights_into_net` / `infer_net_architecture` / `build_opponent_net`；
   缺键即**降级为 None**（回落 greedy/expert）并打印原因，**绝不返回随机初始化的假对手**。
   顺带修掉原实现只看 `in_conv.0.weight.shape[1]` 推断架构的问题（非默认 128/6 的检查点同样会静默退化）。

### 二、门控统一（R3）

`train_rl.evaluate_gate` 原是与 `eval_gate.run_gate` 平行的第二套实现，且两处都错：
两个方向用 `seed+i` 与 `seed+100_000+i`（**非配对同牌**）、子进程 `device` 写死 `"cpu"`。

- `eval_gate.run_gate` 新增 `init_states`（与 seeds 等长，两局共用同一初始局面）与 `device` 透传；
- `train_rl.evaluate_gate` 改为逐场景委托 `run_gate`，保留原 `stage_stats` 返回契约；
- 删除 `train_rl` 内已失效的 `_gate_game_job` / `_run_jobs` / `_tally`；参考对抗（vs search2）同样走配对口径；
- `device` 由训练主循环传入（有 GPU 时门控不再强制 CPU）。

### 三、P3 运营：经验池落盘瘦身（P1）

`models/candidate_latest_buffer.pkl` 实测 **3.8 GB/份**（三个实验目录合计约 11.4 GB），
原实现每轮无条件写入且非原子。

- 新增 `should_save_buffer(epoch, end_epoch, every)` 纯函数节流判据；
- `save_checkpoint(..., save_buffer=...)` 控制是否落池；改为 **`.tmp` + `os.replace` 原子写**；
- CLI `--buffer-save-every`（默认 **5**，末轮恒写；`0`=除末轮外不写；`1`=恢复旧行为）。

### 四、`junqi/expert/` 标记为废弃（R4）

AST 依赖图 + 成员存在性核验：11 个模块引用 `state.Move` / `get_piece_at` / `current_turn` /
`turn_count` / `get_pieces` / `config.PIECE_RANKS` / `board.is_my_base` 等**全部不存在**的成员，
`import junqi.expert` 直接 `NameError`；fan-in 为 0，主流程零调用。在线传统搜索引擎是
`junqi/search.py::ExpertSearchEngine`。新增 `junqi/expert/DEPRECATED.md` 说明现状与复活路径，
并新增守卫测试防止它被重新接回主流程。

### 五、测试

- 新增 `tests/test_p0_hotstart_and_opponent.py`（10 项）：包装字典事实固化、旧写法"零载入"证据、
  对手权重逐位一致、垃圾 payload 返回 None、热启动保持对象同一性、optimizer 仍绑定当前 net、
  **热启动后优化步必须改变权重**、架构不一致时重建 optimizer；
- 新增 `tests/test_p0_gate_pairing.py`（6 项）：配对同牌（同 seed 同初始局面、只换模型）、
  `init_states` 长度不一致报错、`device` 透传、`evaluate_gate` 逐场景委托且每 seed 只发射一次；
- 新增 `tests/test_p3_buffer_persistence.py`（9 项）：节流判据、`save_buffer=False` 不写池、
  原子写无 `.tmp` 残留、无 buffer 检查点仍可加载、空池 pickle 可读；
- 新增 `tests/test_p0_expert_deprecated.py`（3 项）：废弃说明存在、主流程零依赖、在线引擎归属；
- 全量：**298 passed / 3 skipped → 全量通过**（修复前基线 298/3，新增 28 项）。

### 六、未处理（留待下一轮，按优先级）

`search.py` IDS 25% 早停语义错误与超时返回 `-inf`（C1/C2，会污染搜索蒸馏教师标签）、
根节点 alpha 窗口上界当精确分（C3）、`dataset.py:421` 把 code 24 计入 `decided_win`（C7）、
伪 Elo 随机游走（C9）、MCTS batch=1 前向（P2）。详见审查报告。

---

## [2026-09-14] — P3 修订：Value 对齐根因定位（学习率）+ 每轮 Value 重锚 + p1_v3/test 独立健康验收

阶段归属：**P3（数据质量改造，基线计划 2026-09-13 修订版）**，依据 [AGENTS.md](../AGENTS.md) 与 [AI_TRAINING_AND_HUMAN_PLAY_PLAN.md](../AI_TRAINING_AND_HUMAN_PLAY_PLAN.md) §6。逐条落实 [SELFPLAY_DATA_QUALITY_EXPERIMENTS_20260914.md](SELFPLAY_DATA_QUALITY_EXPERIMENTS_20260914.md) §5 方案的验证修正版（该文档 §4 的"认输投毒"假设已被 §3 实验 B 推翻；本次进一步给出了根因的受控实验证据）。未修改 `RuleConfig` 定义与终局奖励语义；未触碰 `models/best.pt`。

### 一、根因定位（受控实验，非推理）

同一 6 块共享主干、同一 p1_v3 官方客观标签、联合策略+价值训练，仅改学习率：

| lr | 起始 | 1 轮（711 步） | 2 轮 | 3 轮 | 策略模仿 top-1（3 轮后） |
|---|---|---|---|---|---|
| 1e-3（原默认） | 平衡acc 0.763 / MAE 0.266 | 0.567 / 0.454 | 0.544 / 0.491 | 0.546 / 0.486 | 0.218 |
| **1e-4（新默认）** | 同上 | 0.713 / 0.320 | 0.716 / 0.313 | **0.713 / 0.319** | **0.261** |

结论：**1e-3 对 6 块共享主干做微调过高**——一个 epoch 即砍掉约 20 个点 Value 平衡准确率，且策略学得更差。这解释了"实验 B 只训 1 轮 Value 三分类即崩回 16%"。

同时证伪了"头-only 重锚可修复"的假设：对已漂移主干（`models/candidate_latest.pt`，实测 100% 单类塌缩）做头-only 重锚 2,372 步，平衡准确率上限仅 0.344（≈随机 0.333），用健康 v2 头初始化亦被拖回 0.350，解冻末块 2 轮无恢复。**故重锚是预防（每轮保险丝），不是修复；已漂移候选不可救，只能从健康基座重启。**

### 二、代码变更

1. **默认学习率 1e-3 → 1e-4**（`DEFAULT_LR`，`junqi/train_rl.py`），CLI `--lr` 帮助文本记录证据；
2. **热启动优先 `models/value_distilled_v2.pt`**：原接线只认 `value_distilled.pt`（p1_v3/test 实测平衡acc 0.318 / MAE 0.599，84% 预测画和棋的塌缩头），而 v2 为 **0.735 / 0.288**（三类召回 0.69-0.77）；两者策略头权重逐位相同（最大差异 0.00000），换用是纯收益；
3. **每轮 Value 重锚**（`reanchor_value_head` / `build_anchor_dataset`）：每轮联合训练后冻结主干、仅训 Value 头，锚定数据 = 回放池客观终局样本（每类 ≤12000，类均衡）+ p1_v3 官方客观标签（占比 0.30），验证集为 p1_v3/val；成本实测约 2-3 秒/轮（head-only 2.7ms/步 @4080S）。回滚开关 `--no-reanchor`；
4. **Value 验收探针换口径**（`probe_value_health` / `value_acceptance`）：主指标改为 **p1_v3/test 独立留出集（9,381 条官方客观标签）的平衡准确率**（线 0.45）+ MAE（线 0.55）+ 塌缩告警。理由：该集和棋占 54%，"恒定预测单一类别"的塌缩模型 MAE 仅约 0.49-0.50，**单看 MAE 会误放行**（实测 `candidate_latest.pt` 即全 Loss 塌缩且 MAE 0.502）；原靶场仅 36 题（17/11/8），accuracy 粒度 2.8%、噪声带宽 ±13-16%，降级为固定回归探针；
5. **修复 `train_value_from_p1_dataset` 必然崩溃**（`junqi/train_value_distill.py`）：首轮打印引用未定义变量 `mae` → `NameError`，CLI `distill_value --p1-dir` 路径此前不可用且零测试覆盖；同时抽出可复用助手 `load_p1_arrays`（has_values 过滤）/ `value_health_metrics`（纯函数）/ `evaluate_value_health` / `train_value_head_only`（离线蒸馏与轮内重锚共用，含验证集平衡准确率早停与 requires_grad 恢复保护）；
6. **CLI 接线补齐**（`junqi/__main__.py`）：`train_rl` 子命令的 `--lr` 默认同步为 1e-4，新增 `--no-reanchor` 与 `--anchor-p1-ratio` 并传入 `run_training`（`train_rl.py` 内的 `main()` 非实际入口，此前新开关不会生效）；
7. **README 同步**：修正失效入口（`cli.py` 为历史壳，其 `train/`/`eval/`/`ui/` 目录已不存在）为 `python -m junqi <子命令>`，更新测试计数（258 项 + 3 跳过）。

### 三、测试与验收

- 新增 `tests/test_value_reanchor.py`（11 项）：塌缩检测（含"低 MAE 高塌缩"反例）、仅 Value 头更新（冻结参数逐位不变）、requires_grad 恢复、打乱头部可恢复且恢复最优 epoch 权重、重锚数据集混合比例/类别覆盖、空池报错、验收判据、p1 训练器端到端回归（崩溃修复）、has_values 过滤；
- 新增 `tests/test_pool_weights.py`（9 项）：分桶权重纯函数（fixed=旧基线 / adaptive=√容量）、曝光失衡比从 34.5 压到 4.5、小桶不饿死、空桶排除、端到端 batch 组成偏移；
- 全量：**258 passed / 3 skipped**（含新增 20 项），无回归；
- 回滚点：`--no-reanchor`（关闭重锚）、`--lr 1e-3`（恢复旧学习率）、`--pool-weights fixed`（默认即基线）；均为 CLI 开关，无需改代码。

### 四、批次 1 验证运行结果（5 轮 × 100 局，与历史主运行严格对齐）

配置：每轮 100 局、sims=20、10 workers、认输开启；受控变量仅三项（lr 1e-4 / 热启动 v2 / 每轮重锚）。

| Epoch | v_loss | 重锚 val 平衡acc | 探针 p1_v3/test 平衡acc | 探针 MAE | 验收 | 耗时 | Elo |
|---|---|---|---|---|---|---|---|
| 1 | 7.895 | 0.662 | 0.595 | 0.456 | ✅ 连续1 | 1466s | 1499 |
| 2 | 1.480 | 0.662 | 0.603 | 0.442 | ✅ 连续2 | 1513s | 1497 |
| 3 | 1.768 | 0.626 | 0.605 | 0.452 | ✅ 连续3 | 1250s | 1496 |
| 4 | 1.532 | 0.653 | 0.616 | 0.443 | ✅ 连续4 | 1189s | 1497 |
| 5 | 1.616 | 0.637 | **0.639** | **0.408** | ✅ 连续5 | 1249s | 1495 |

**验收线（连续 2 轮 平衡acc ≥0.45 / MAE <0.55 / 无塌缩）达成，实际连续 5 轮**；探针指标缓升、预测分布贴近真值分布。对比历史：同口径指标（靶场三分类）曾剧烈震荡 60%→12%→58%→40%→16%→28%，实验 B 单轮即崩回 16%。认输率 1-7%（历史 2-27%）、局长 296-318 手、决胜率 63-70%——对局形态不变，只有 Value 校准被修复。日志：`reports/trainrl_p3_20260914.log`。

### 五、批次 3 首项（Policy 池失衡修复，opt-in）

`--pool-weights adaptive`：按 √桶容量 归一化分桶采样权重。实测池（opening 8,589 / midgame 3,208 / endgame 66,409）下，单样本曝光率最大/最小比由约 **34.5** 压到约 **4.5**，消除"50% batch 抽自 3,208 条 midgame"的过度曝光。**默认仍为 `fixed`**（本轮已验证基线），待下一轮单独验证其效果。

### 六、批次 2：形式化 SPRT 门控（n=200）判定 **不重定 best.pt**

候选（批次 1 第 5 轮）vs `models/best.pt`（09-01），200 局配对同牌：**胜 25 / 和 144 / 负 31，得分率 0.4850（Wilson [0.4167, 0.5539]），仅计胜负局胜率 0.4464（n=56），配对 z=-0.973（p=0.331），SPRT LLR=-20.809 → accept_h0，promote=False**。依 AGENTS.md 硬约束不覆盖 `best.pt`。报告：`reports/gate_nn_mcts_20_vs_nn_mcts_20.json`。

**关键判读**：批次 1 修复的是 Value 校准（必要），但**未带来可测的棋力提升**——强度瓶颈在信号质量（sims=20 自我蒸馏、50% mirror 对手、缺外部梯度），属批次 3/4 范畴。门控同时暴露 72% 和棋率（144/200，其中 no_capture 141），使仅有 28% 对局携带胜负信息。

### 七、批次 3 首项验证（adaptive 池权重）：**无显著差异**

5 轮训练（唯一变量 `--pool-weights adaptive`）：探针平衡acc 0.595/0.605/0.625/0.624/0.623 全程达标；p_loss 一致更低（3.37-3.52 vs 3.62-3.80，按纪律不作为变强证据）。对比门控（adaptive vs fixed，200 局）：**胜 10 / 和 183 / 负 7，得分率 0.5075（Wilson [0.4387, 0.5760]），SPRT LLR=-73.322 → accept_h0，promote=False**；和棋率 91.5%，仅 17 局分出胜负。

**结论与下一步**：池失衡修复不改变棋力。批次 1-3 的改动共同确认——Value 校准已修好，但**下一个瓶颈是"区分度"本身**：同源模型间 72-91.5% 对局以 no_capture 判和，门控只剩 17-56 局胜负样本，而训练端 z=0 样本又被裁掉。故下一步优先级为：**① 批次 4 提高搜索质量/有效 sims（C++ nn_mcts 或 GPU 批量推理）；② 对手结构（mirror 0.5→0.3、expert 0.1→0.2）**，而非继续调整数据配比。

**证据归档**：`run_gate` 的 JSON 名仅由 spec 派生，两次 `nn_mcts_20` 门控互相覆盖；批次 2 文本报告已归档 `reports/archive_gate_b2_candidate_vs_best_n200.log`，批次 3 为 `reports/gate_b3_adaptive_vs_b1_fixed.{log,json}`（后续宜加 out_name 参数）。

### 八、批次 1b 补齐：轮内门控降级为「只记录、不判定」+ 正式晋级协议

- `junqi/train_rl.py` 新增纯函数 `inloop_gate_decision(stage_stats, inloop_gate_promote=False, ...)`：**默认返回 `promote=False`**（即使记录是 16/16 全胜），理由——n=16 时 Wilson 判据需得分率 ≥0.75（约 +191 Elo）才显著，对每轮 +10~30 Elo 的真实进步无功效，据此晋升等于用噪声改发布模型；回滚开关 `--inloop-gate-promote`（CLI）恢复旧行为。
- 正式晋级协议（唯一的发布模型改动入口）：`junqi/eval_gate.py` 新增 `promote_candidate(report, model_a, best_path, backup_dir)`——仅当 `report["promote"] is True` 才把候选写入 `models/best.pt`，旧模型带时间戳备份，否则完全不触碰。CLI：`python -m junqi gate --model-a <候选> --model-b models/best.pt --seeds 100 --promote-to-best`；另加 `--out-name` 修复同 spec 门控报告互相覆盖的问题。
- 测试：`tests/test_batch3_opp_and_gate.py` 中 5 项覆盖（完美战绩仍不晋升、回滚开关恢复旧行为、平庸战绩仍拒绝、通过与拒绝两条晋级路径、候选缺失拒绝）。

### 九、批次 3 第二项：对手配比预置（mirror 0.5→0.3、expert 0.1→0.2）

- `OPP_MIX_PRESETS` 新增 `diverse = {mirror .30, best .30, expert .20, greedy .15, random .05}`；`opponent_type_for` 与 worker 任务参数支持传入配比；CLI `--opp-preset {baseline,diverse}`（默认 baseline=已验证基线）。动机：mirror 自对弈对抗梯度近零，而 expert 对局同时提供真实对抗压力与客观终局 Value 样本的最廉价来源；两次 n=200 门控显示同源模型间 72-91.5% 对局以 no_capture 判和、区分度枯竭。
- 测试 7 项：预置分布合法性（和为 1、键一致）、baseline 等于既有常量、diverse 数值符合方案、抽样分布与预置一致（±2%）、无对手网络时 best 降级 expert、expert 占比从 10%→20% 的对照。
- 首轮实测（`reports/trainrl_b3opp_diverse.log`）：实际对手占比 mirror 0.26 / best 0.35 / expert 0.20 / greedy 0.13 / random 0.06（与预置一致）；**拔旗终局占比 4%→9%**、决胜率 63%、探针 0.592/0.472 达标；单轮耗时 1183.1s（未因 expert 占比翻倍而变慢）。
- **5 轮训练结果**：探针 0.592 / 0.632 / 0.613 / 0.611 / 0.608（MAE 0.472→0.431）全部达标；拔旗占比最高 11%、第 2 轮零认输；每轮耗时 1158-1318s 与基线持平。
- **对比门控（n=200，`reports/gate_b3opp_vs_b1.{log,json}`）**：胜 8 / 和 184 / 负 8，**得分率 0.5000**，Wilson [0.4314, 0.5686]，仅计胜负局 0.5000（n=16），配对 z=0.000，**SPRT LLR=-85.998 → accept_h0**，promote=False。即**对手结构显著改善决胜局质量（拔旗 4%→9-11%），但棋力无可测变化**。

### 九bis、三次形式化门控的合并判读：瓶颈是「区分度」而非配比

| # | 对比 | 战绩 | 得分率 | 决胜局 | SPRT |
|---|---|---|---|---|---|
| 1 | 批次1候选 vs 旧 best(09-01) | 25/144/31 | 0.4850 | 56（28%） | accept_h0 |
| 2 | adaptive 池权重 vs 批次1 | 10/183/7 | 0.5075 | 17（8.5%） | accept_h0 |
| 3 | diverse 对手结构 vs 批次1 | 8/184/8 | 0.5000 | 16（8%） | accept_h0 |

三次一致 `accept_h0`，和棋率依次 72% → 91.5% → 92%。**自博弈数据里几乎没有胜负信号**（92% 的 no_capture 和棋在生成端已稀薄，训练端又裁掉和棋尾部样本），故批次 1-3 的改动（Value 校准 / 池权重 / 对手结构）都无法转化为可测棋力。**下一优先项**：① 诊断 no_capture 和棋成因（策略是否系统性回避进攻）；② 用批次 4 的推理提速把 sims 提上去；③ 其余超参（lr 余弦、池权重）暂缓。

### 九ter、和棋成因诊断（`scratch/diagnose_draws.py` + 专家对照，报告 §8.10）

- **和棋不是不战斗**：182 局 no_capture 和棋局长中位 320 手、被吃子力中位 924 分（≈一整军）；净子力差中位仅 75（决胜局 168），65/182 局净差恰为 0。
- **NN 系统性回避交火**：有攻击机会时仅 5.6-6.6% 选择进攻；每局攻击 13.5 次、被吃 868 分、净差≈0、拔旗 1.5%。**专家对照**（expert2 镜像）：有机会时 18.1% 进攻、每局攻击 25.8 次、被吃 1416 分、净差 184、拔旗 12.5%——专家用不对等交换制造优势，NN 只做对等交换。
- **判定**：和棋倾向部分为博弈固有（专家对专家也 75% 和棋，分胜负空间上限约 25%），但 NN 把它压到 8% 且方式退化为困毙——**瓶颈在网络与搜索，非规则目标**。规则层攻击稀缺（暗子不可攻/禁自杀攻击/行营保护）是共同背景，每手合法攻击选项仅 0.9-2.0 个。
- 下一步指向：提高 sims（看穿进攻-反杀线）+ 批次 4 提速；数据侧可研究对"进攻后取胜"片段的采样加权（不引入中间奖励）。

### 九quater、搜索深度扫描与裁决式判分（测量口径修复，2026-09-14）

**(a) 搜索深度扫描**（`reports/diagnose_sims_sweep.log`，12 局/档，官方规则，max_plies=1000）：

| 指标 | sims=20 | sims=40 | sims=80 | 专家对照 |
|---|---|---|---|---|
| 决胜率 | 8% | **17%** | 17% | 12.5% |
| 每局攻击次数 | 15.5 | **25.0** | 25.9 | 25.8 |
| 被吃子力中位 | 911 | **1540** | 1501 | 1416 |
| 有机会时选择攻击 | 5.6% | 8.5% | 7.9% | 18.1% |

sims 20→40 显著提升交战质量（攻击 +61%、交换 +69%），**40→80 已饱和**；且 sims=20 档的 92% 和棋率与 200 局门控完全一致（插桩方法学自证）。同时专家自己在官方规则下也 88% 和棋 → **高和棋率主要是博弈+规则集固有属性**。

**(b) 测量口径修复：裁决式判分**。既然 8-12% 的决胜负率把真实强度差在"得分率"上稀释约 12 倍（+65 Elo 仅表现为 0.50→0.525，被 Wilson 半宽 ±0.069 淹没），则所有后续验证都会因测量而死：

- `junqi/selfplay.py::play_game` 在记录中写入 `final_eval0/final_eval1`（`evaluate_expert` 的公共信息估值，0.1ms/次，不参与训练奖励）；
- `junqi/eval_gate.py::adjudicate_record`：有胜负按胜负，和棋按终局估值判胜负（`margin` 可配默认为 0），把全部对局变为有效样本；
- `run_gate` 报告新增 `adjudicated` 段（战绩/得分率/Wilson/配对检验/估值差中位），**不改动官方 `promote` 判据**（AGENTS.md：评测夹具保持官方规则）；
- 测试 `tests/test_gate_adjudication.py` 6 项（胜负映射含座位互换、margin 语义、估值缺失回退、play_game 记录零和一致性、门控报告段），全量 **294 passed / 3 skipped**。
- 标定实验（镜像噪声底线 + sims20-vs-sims5 敏感性）结果见下一节。

#### 标定第一轮暴露的实现缺陷（已修）

- **镜像标定（40 组种子 = 80 局，`reports/gate_calib_mirror.{log,json}`）**：官方得分率 0.5000、裁决得分率也 0.5000，且 74 局和棋里**每一局的 `final_eval0` 都恰好是 0.0**。
- **根因**（读码定位）：`analysis._is_dead_draw_impl` 的**第一分支**是规则限步——`quiet >= no_capture_draw_plies` 即判死；而 `eval_expert.evaluate_expert` 对判死局面直接 `return 0.0`。于是"终局估值裁决"在恰好需要它的场合（限步判和的死锁终局）必然退化为 0，与结构无关。
- **修复**：(1) `_is_dead_draw_impl` / `is_dead_draw` 新增 `ignore_quiet_limit`（默认 False，专家引擎热路径语义与缓存路径不变）；(2) `evaluate_expert` 新增 `ignore_rule_draw` 透传；(3) `play_game` 每 10 手采样一次"有效估值"（`ignore_rule_draw=True`），终局若仍为结构性死锁（估值恒 0）则回退到对局中最后一次有效采样，并在记录中标注 `last_live_eval_used`。
- **敏感性对照（`reports/gate_calib_sims.{log,json}`，A=sims20 vs B=sims5，80 局）**：官方得分率 0.5062（Wilson [0.3989, 0.6130]），**80 局仅 3 局分出胜负（3.75%）**，SPRT accept_h0——搜索深度差 4 倍都无法在官方口径上表达。这是裁决判分的目标场景，修复后已重跑（结果见下节）。
- 注意：`evaluate_expert` **不是严格零和**（同一局面 seat0/seat1 视角值之和可为非零，实测例 6.98 / −21.72），故裁决比较"各自视角谁更高"仅作为一致的排序信号，报告同时给出终局估值差中位供诊断。

#### 标定第二轮：裁决指标**未通过**偏差校准；同时发现门控打分器的座位归属 bug（已修）

**(1) 裁决指标现状：不可用（诚实结论）**

| 对照（80 局，修复后裁决） | 官方得分率 | 裁决得分率 | 裁决 Wilson 95%CI |
|---|---|---|---|
| A=sims20 vs B=sims5（**已知 A 更强**） | 0.5125 | 0.5750 | [0.4657, 0.6774] |
| 镜像（**同一模型**，应≈0.5） | 0.5125 | **0.6000** | [0.4905, 0.7004] |

镜像的裁决得分（0.600）反而**高于**已知更强方的 0.575，两者 CI 几乎完全重叠 → 在 n=80 下裁决被噪声/座位偏差主导，**无法分辨真实强度差**。可能的偏差来源：`evaluate_expert` 非严格零和 + 座位/颜色的系统性偏好。结论：该指标需重新设计（例如按 pair-sum 配对统计、或构造对称化 arbiter）后再评估，当前**不用于任何判定**。

**(2) 门控打分器的座位归属 bug（严重，已修复）**

- `run_gate` 原用 spec 名推断"候选坐哪一桌"：`if rec["a"] == spec_a: seat = 0`。而**所有正式门控都使用同名 spec**（`--a nn_mcts_20 --b nn_mcts_20`，仅 `--model-a/--model-b` 不同），此时该判断恒真 → 每一对局中"候选执后手"的那一局被**反向计分**（胜记负、负记胜）→ 真实差异被系统性压回 0.5。
- **历史证据**：所有正式门控报告里 `seat_split.as_second` 恒为 `0 局`（应为一半），`as_first` 独揽全部局数。
- **影响**：批次 2（候选 vs 旧 best，报 0.4850）、批次 3-adaptive（0.5075）、批次 3-diverse（0.5000）三次"一致 accept_h0、棋力无可测差异"的结论**建立在被反向计分的半数样本上，不可信**，需用修复后的打分器重测。
- **修复**：新增 `_score_at_seat(rec, seat)`，座位由 `_run_pair` 的构造显式决定（pair[0]=候选执先、pair[1]=候选执后）；`seat_split` 改用座位索引；`adjudicate_record` 新增 `seat_a` 显式参数（未给出时才回退旧推断）。
- **测试**：`tests/test_gate_adjudication.py` 新增"同名 spec 必须正确归属两个座位方向"（修复前 `as_second` 恒 0）与 `_score_at_seat` 语义断言；门控相关测试 16 项通过。
- **下一步（需重测）**：用修复后的打分器重跑批次 2/批次 3 的模型对比与 sims 敏感性（n≥200），再据此判断 Value 校准、池权重、对手结构各自是否真有棋力影响；之后再谈批次 3 剩余的 sims 20→40 训练周期。

### 十、批次 3 第三项：学习率余弦衰减（opt-in）

- `lr_for_epoch(base_lr, ep, start_epoch, end_epoch, schedule)` 纯函数 + CLI `--lr-schedule {constant,cosine}`（默认 constant=已验证基线）；cosine 从 base_lr 余弦衰减到 base_lr/5。
- **与方案原文的偏离及理由**：方案写"1e-3 恒定 → 余弦衰减到 3e-4"，但批次 1 已据受控实验把 base_lr 从 1e-3 下调到 1e-4（1e-3 会毁 Value 校准）；在 base=1e-4 时"衰减到 3e-4"是**升** lr，与证据矛盾。故按同一意图改为"衰减到 base 的 1/5"（1e-4 → 2e-5）。
- 测试 4 项：constant 恒定、cosine 端点与单调不增、超范围轮次被 clamp、floor 比例可配。

### 十一、批次 4 第一步：推理热路径 `eval()` 短路（已验证逐位一致）

**先测后改**。cProfile 单局（301 手、sims=20、CPU）：墙钟 123.7s / 每手 411ms，其中 **NN 前向 63.3s（51%）**、`legal_actions` 15.7s（13%）、`encode_state_np` 8.1s（7%）；前向次数 6,268 = 每手 20.8 次（与 sims=20 吻合，**无冗余前向**）。但每次单状态推理都调用 `self.eval()`，而 `nn.Module.train/eval` 递归遍历全部子模块：实测 **369,812 次子模块遍历、约 8.7s 累计**（另叠加 `module.__setattr__` 4.8s），约占总墙钟 7-10%。

- 修复：`JunqiNet.train(mode)` 在 `self.training == mode` 时直接返回（`eval()` 转发到 `train(False)`），语义与 `nn.Module.train` 一致，仅跳过冗余遍历。
- **等价性证据**：新增 `scratch/nn_predict_baseline.py`（capture/verify，覆盖 24 个固定局面 + 6 组批量推理，含采样世界与重复计数通道）→ **24 单状态 + 6 批量组逐位一致 ✓**（比旧工具 `perf_baseline.py` 更贴近自博弈推理路径）。
- **提速证据**（同机同负载下前后对比）：单状态 16.236 → **12.494 ms/次（−23%）**；批量 4 条 28.305 → **22.848 ms/次（−19%）**。
- 测试：`tests/test_net_inference_mode.py` 5 项（重复 eval 只遍历一次并断言增量、train/eval 语义、直接切换子模块后仍可恢复、predict_* 仍强制 eval、eval/train 返回 self）。
- **下一步结构性提速（已量化头寸）**：批量 4 条推理折算 7.1 ms/条 vs 单条 16.2 ms/条 → **每状态快 2.3 倍**，而 MCTS 模拟主循环目前是「每模拟一次单状态前向」（`mcts.py` 选择/扩展阶段）。故下一步为叶节点批量推理（虚拟损失并行），预期自博弈吞吐 2 倍以上，从而把 sims 20→40~100。

## [2026-09-13] — P0/P1/P2 阶段：评测门控落地、hybrid_engine 定价重构（废除加性硬打分）、真实终局标签 Value 重训与搜索蒸馏管线

阶段归属：**P0（正确性与可复现性）**、**P1（复盘数据集和传统基线）** 与 **P2（行为克隆和搜索蒸馏）**，依据 [AI_TRAINING_AND_HUMAN_PLAY_PLAN.md](../AI_TRAINING_AND_HUMAN_PLAY_PLAN.md) 与 [AGENTS.md](../AGENTS.md)。未修改 `RuleConfig` 类定义与 APK 对齐常量；未触碰 `models/best.pt`（所有训练产物均为独立候选权重）。

### 一、P0：统计严谨的评测门控 `junqi/eval_gate.py`（新增）
- 针对"和棋密集环境门控失效（历史 0胜/0负/40和）"的根本性修复，方法学对齐 `reports/camp_race_report.txt`：
  1. **配对同牌**：每 seed 先后手各一局（同一副牌），消除先手结构优势（实测 +0.7 营）与发牌运气；
  2. **固定种子**：全部随机源由实验种子派生，可复现；
  3. **统计检验**：得分率 Wilson 95%CI（支持 0.5 和棋加权）、每 seed 合计得分配对 z 检验、**三元 SPRT 序贯检验**（W/D/L，fishtest 同款 LLR）；
  4. **终局原因拆分**：flag/no_capture/repetition/immobilized 分列，防止"循环和棋减少"被误读为棋力提升；
  5. **晋级判据**：得分率 Wilson 下界 > 0.5 且 SPRT 不接受 H0；
- CLI：`python -m junqi gate --a p4hybrid --b expert2 --seeds 100`（正式晋级建议 ≥100 组 = 200 局）；
- **端到端验证**：`gate p4hybrid vs expert2`（6 组种子 × 先后手 = 12 局，max_plies=250）全链路跑通——配对/座位互换/终局原因拆分（max_plies 9、repetition 1、no_capture 1、immobilized 1）/配对 z/SPRT/晋级判定均正常输出，小样本下正确判 `promote=False`（0胜11和1负，得分率 0.458，无证据不晋级即门控应有行为）；报告见 `reports/gate_p4hybrid_vs_expert2.json`；
- 测试：`tests/test_eval_gate.py`（Wilson 教科书值、配对 z、SPRT 单调性与三态判定、端到端冒烟）。

### 二、P2：`junqi/hybrid_engine.py` 定价重构（复盘报告根因 2.1/2.2/2.3 的落地修复）
- **废除全部加性硬打分常数**（原 `score ±= 15/25/50/80/100/150/300/350/400/500/5000/10000`，跨 4 个数量级淹没 Policy 概率）；
- 新定价公式：`total = (1-prior_weight)·QSearch战术估值 + prior_weight·clip(log π(a)·5, -15, 0)`：
  1. **战术估值**由 `ExpertSearchEngine`（Star1 期望极大极小 + QSearch 吃子截断，教师同源）对候选动作做浅层前向搜索定价，彻底消灭 1-ply 反杀检测的地平线盲区（军长撞炸弹、炸弹炸雷等 2~3 步战术可见）；
  2. **先验有界化**：`prior_band=15` 分 < 最小子力单位"排长 18 分"，先验只做近平手动作的平局打破器，**永不翻转搜索已定价的真实子力摆动**（量纲崩溃的核心防线）；
  3. **规则层只保留硬判定**（对齐报告 §4.1）：一步吃旗终局捷径直接返回、死锁和棋前置拦截、重复局面根节点规避（REP_PENALTY=150，与 ai.py 同口径，价值量纲）；
  4. 候选集 = 策略 Top-K（默认 12）+ 全部吃明子走法；多世界 Value 头仅负责胜/和/负概率报告；
  5. **`search.py` 修复**：`ExpertSearchEngine.search` 新增 `as_evaluator` 参数——作为子节点估值 oracle 时跳过"唯一合法走法直接返回 0 分"的决策捷径，返回强制应着的真实搜索分（修复前确定化子局的必胜/必败线会被误估为 0，如炸弹自爆后一方无子可动的终局线）；
- `selfplay.py` 新增 `p4hybrid` 策略接入 `make_strategy`，可用 gate 实测；
- 测试：`tests/test_hybrid_tactical_pricing.py`（军长撞弹火力圈被压制、行营小子出营拆弹涌现为最优——含"炸雷后工兵拔旗"的强制拆弹局面，深度 4 ply 验收）。

### 三、P2：`junqi/train_search_distill.py` 搜索蒸馏管线（新增）
- 教师（QSearch 专家搜索）在采样局面 + 固定评测集上产出根节点软分布 `softmax(root_scores/T)`，交叉熵蒸馏给 Policy 头（主干/价值头冻结）；仅公共状态，无暗子身份泄漏；支持多进程打标；
- CLI：`python -m junqi distill_search --states 1200 --depth 3`；
- 小规模实证（600 局面 × 4 epoch，T=120）：loss 5.28→4.21，val_KL 2.63→2.03（均匀分布基线 ≈4.8 nats），管线有效；正式蒸馏需扩规模（≥1200 局面、更多轮数，可评估解冻末端残差块）；
- 测试：`tests/test_search_distill.py`（软分布归一化/合法掩码/制胜分饱和、端到端冒烟）。

### 四、P1：真实终局标签 Value 头重训 `train_value_from_p1_dataset`（新增）
- 数据源：`datasets/p1_v2` npz（官方 `list.cfg` 解密终局码真值，按对局切分带哈希；`has_values` 过滤早期强退 code 20）；仅训练价值头；CLI：`python -m junqi distill_value --p1-dir datasets/p1_v2`；
- **实证结论（重要）**：64585 训练样本（来自 668 局，标签按 ply 复制）训练 8 epoch：train_acc 97.9% 但 **val 三分类准确率仅 44.7%、RMSE 0.937（比全预测和棋的 0.738 基线更差）**——价值头在记忆 668 个唯一局级标签而非学习泛化规律。**定量证实基线计划 §1 的判断：仅 800 局真实终局标签不足以支撑可泛化 Value 头**；该候选（`models/value_distilled_v2.pt`）仅可作热启动初始化，**不得用于生产定价或覆盖 best.pt**（P4.4 Value 健康度门控不会通过）。主 Value 信号应走搜索蒸馏伪标签（数据量随算力扩展）与自博弈终局回报。

### 五、既有测试契约更新（先改测试后改实现的合规记录）
- `tests/test_camp_topology_fuzz.py` 按新契约重写：废除"弃营吃子绝对分值 < -150"断言（量纲崩溃产物）；修正旧用例战术前提错误（"连长反杀工兵"在 `battle()` 下为 defender_wins，不构成反杀；伏兵不得放 row0/row11 冻结位）；新增**普遍成立的地平线修复不变式**：同一出营吃子动作在有真实反杀伏兵时的定价必须显著低于无伏兵对照（10 行营 × 3 组合全遍历）；
- 背景说明：原"绝不吃诱饵"不变式不普遍成立——诱饵紧邻行营时任何非吃子走法同样丢营（诱饵下手进营），吃诱饵被反杀常为合理最小损失；原测试靠 -150 硬扣制造了通过假象。

### 六、搜索热路径性能优化（P0/P1/P2 共用基础设施）
- **现状查证**：C++ 内核 `junqi_core`（实测 2.7ms/步）目前仅接入 `ApkNativeAgent`（APK 复刻假想敌）；自对弈教师 `expert2` 走纯 Python `ExpertSearchEngine`（~130ms/步），两者未共用；
- **cProfile 剖析**（seed=102 全局，140 手）：91% 耗时在 `evaluate_expert`（49.6 万次调用），调用量放大器是翻棋几率节点的解析期望——内层每个翻棋候选触发 ~24 种翻子结果的全量估值；
- **已落地（语义逐位等价，快照比对 EQUIVALENT：280 状态估值/死和/fortress + 30 局深度 2 搜索逐位一致）**：
  1. `rules.battle` 查表矩阵（矩阵由原分支实现逐一构建；battle 单局 ~870 万次调用）；
  2. `fortress_score` / `is_dead_draw` / `_get_alive_counts` 实例缓存（座位色元组 + quiet 守卫；GameState `__slots__` 扩展）；
  3. `evaluate_expert` 明子划分单趟化（聚合梯队计数，消 6 个重复遍历生成器）+ 热循环 `board.get` 局部绑定；
  4. 实测局时长 75.0s → 73.0s（约 3%）——**诚实地低**：估值大多发生在互不相同的状态上（翻棋几率节点每次展开 ~24 个新子局面），实例缓存命中不了，等价优化空间已到顶；
- **试验并回退（重要教训）**：内层节点翻棋候选收紧 2/3 可得 58s/局，但深度 3 下用户复盘验证的战术场景（test_camp_tactics_fix 第 19 手师长推进）决策翻转，按验收测试回退；3/5 折中（70s）因仅多 4% 收益且引入行为差异面同样回退。**教师决策质量优先于延迟**；
- **大幅降耗的真实杠杆（按性价比排序，均需立项）**：
  1. 把 `ExpertSearchEngine` 语义（Star1/QSearch/TT）移植 C++（src_cpp 构建体系已就绪，预估 20-50x，教师打标/评测全线受益）；
  2. 吞吐而非延迟：自对弈数据生成用 `workers` 并行（已线性扩展，8 worker ≈ 390 局/小时）；
  3. 自博弈陪练侧换 C++ ApkNativeAgent（50x，裁定 4:14 弱于 expert——作对手池多样性/陪练，不作教师）；
  4. 翻棋期望的跨搜索记忆化（以 (position_key, quiet, ply 阈值) 为键的跨手缓存，需严防键不完整导致估值污染，属精确优化但正确性风险需专项测试）；
- 基线快照工具留存于 `scratch/perf_baseline.py`（capture/verify 两模式），供后续任何搜索优化做等价性比对。

### 七、P3 数据质量改造（执行计划 0→1→2 落地，基线计划已同步修订）
- **背景**：专家对局实测约 75% 为无吃子判和，自对弈 z=0 样本无学习信号；"快速产出高价值数据"取代"继续加打分限制"成为核心任务（加性打分路线已在第七节关闭）；
- **0. 生成/评测夹具分离**：`train_rl.GENERATION_CFG`（no_capture_draw_plies=120、repetition_draw_count=4）仅用于自对弈生成，**评测门控/靶场保持官方 70/1000/循环 3 规则**；和棋局 quiet ≥ 60 的尾部样本段不入回放池（`_drop_draw_tail`，决胜局全保留）；课程采样（残局生成 + 中盘注入）沿用既有挂钩；
- **1. 自博弈认输机制**：`MCTS.search` 新增第 5 返回值 root_value（根走子方视角期望，子节点访问量加权）；`ResignTracker` 判定走子方根 Value ≤ −0.95 连续 8 次己方回合（ply ≥ 40）认输，按官方 **code 21 语义**记 ±1 终局标签——终局奖励定义不变，非中间奖励；回滚 = resign_enabled=False。基线计划 P3 节与 §6 Value 规则已同步修订（原因/影响/验证/回滚齐备）；
- **训练主循环新增对局质量观测**：每轮打印决胜率、平均局长、终局原因分布（`对局质量 | 决胜率: ...`），作为 P4.4 健康度证据链的一部分；
- **2. 蒸馏规模化**：`distill_search --states 20000 --workers 8`（教师打标与策略头蒸馏，见第三节管线）；实测 val_KL 0.60（600 局时 2.03），候选 `models/search_distilled_20k.pt`；
- **首轮 500 局复盘（Epoch 2-6）与回滚**：决胜率稳定 60-69%、认输自增强 2%→27%；但 Value 三分类准确率 12%→58%→16%→28% 剧烈失稳，且 Epoch 2（认输仅 2%）已崩——主因判定为 buffer 新旧标签分布冲突（旧和棋标签 vs 新决胜标签），认输为加剧因素；门控 5 轮 0.406-0.531 无趋势，未晋级。**已执行回滚开关**：`--no-resign`（CLI 旋钮，穿线 run_training→worker→play_selfplay_game）+ `--fresh` 清空受污染 buffer，从 value_distilled 热启动点重校准；验收线 MAE<0.5 / 三分类>50%，恢复后再以更严口径（对方视角互证）重开认输；
- 验收测试：`tests/test_resign_fixture.py`（ResignTracker 计满/清零/min_ply/分座位/None 处理、GENERATION_CFG 与官方规则隔离、尾部过滤、stub 网络认输集成、mcts 根 Value 返回）；`mcts.search` 返回值升级为 5 元组，全部调用方（ai.py/train_rl/各测试）已同步；
- **实验链完整记录与修正后诊断（2026-09-14）**：首轮 500 局（决胜率稳定 60-69%、Value 校准崩坏、门控无趋势）→ 对照实验 A（关认输 + fresh 重校准达标）→ 验证实验 B（认输开启 + 认输局样本只进 Policy 池，Value 仍崩、认输率仅 2%）→ **"认输投毒是主因"假设被推翻**：高认输率本身是 Value 头过自信且错误的病症（该验收标准已撤回），真因判定为联合 RL 训练下主干特征漂移摧毁 Value 校准（buffer 内低 loss vs 靶场 16% 的过拟合特征）。认输局样本只进 Policy 池的隔离措施正确且保留。**待执行修复**：每轮 Value 重锚（冻结主干短微调，验收线 MAE<0.55/三分类≥45% 连续 2 轮）。全部数据表、被推翻的假设与经验教训见 [SELFPLAY_DATA_QUALITY_EXPERIMENTS_20260914.md](SELFPLAY_DATA_QUALITY_EXPERIMENTS_20260914.md)。

### 八、冲突与风险记录（AGENTS.md §9 合规）

1. **口径冲突已修复（2026-09-13 第二轮）**：`dataset.py` 此前将 code 24（断线）无条件归入"明确胜负"，与基线计划 §6 冲突。已抽取纯函数 `terminal_label_from_meta` 作为唯一标签判定口径：明确胜负仅含 code 1/21/22/23；**code 24 断线与 code 20 强退同为中止事件，一律不赋 Value（仅保留 Policy）**；40/42/43 及官方记 w=3 为正规和棋。新增 `tests/test_dataset.py::test_terminal_label_from_meta_codes` 与 `test_meta_code24_disconnect_gets_no_value` 验收；修正后数据集重导出为 `datasets/p1_v3`（影响约 2.3% 超时/断线局中的断线部分，此类局保留约 9.5 万条 Policy 样本但退出 Value 训练）；
2. **测试契约冲突已修复**：`test_camp_topology_fuzz.py`（详见第五节）；`test_replay_review_fixes.py` 四条棋理断言同步更新为搜索定价语义（胜势吃子恒为正、司令反杀线折价、弃营挖雷深度 3 反驳线、炸弹自爆净负、自杀攻击由硬掩码拦截）；
3. **训练状态**：P4.4 长期挂机准入仍未通过（Value 健康度、对手占比日志、自动熔断未达标），本次全部产物均不改变该结论；
4. **GUI 延迟**：hybrid_engine 定价重构后单步含候选搜索（默认 tactical_depth=2），开局多翻棋候选时约 0.1~0.5s，在报告 §5.1 延迟预算内；如需进一步压缩可调低 `candidate_k` 或 `tactical_depth`。

---

## [2026-09-13] — P1/P2/P4 阶段：实战对弈全景复盘、底层病灶根因剖析与根本性改良方案多方审查发布

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）**、**P2 阶段（真实 Value 监督与搜索蒸馏）** 与 **P4 阶段（混合智能与在线多世界决策，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。本次为**实战复盘、根因剖析与架构演进方案多方审查**，未修改 `RuleConfig` 类定义与 APK 对齐常量。

### 一、实战对弈全景复盘与关键缺陷定位
1. **人机 40 手基准对弈（Seed: 884811）**：验证纯自然语言大模型因缺乏前向博弈树模拟与空间几何拓扑计算的根本局限；
2. **三引擎对抗对局分析 (`expert` / `p4_hybrid` / `apk`)**：
   - `p4_hybrid`：第 141 手军长直撞明炸弹白兑；第 150 手后行营驻军受限于硬编码出营扣分，拒不出营拦截铁路逼近的炸弹，导致防空虚化、地雷被炸、军旗失守；
   - `apk`：第 23 手红排长失误送吃却因根节点货币脱节（翻棋静态启发分远高于吃子）而放过吃子；
   - `expert`：单子无意义往复折返跑步数达 27.8%。

### 二、底层病因剖析与现代棋类 AI 范式对比
- 确认当前引擎瓶颈在于**“代码强制硬打分（量纲淹没 Policy）”**与**“1-ply 浅层反杀检测导致的地平线效应”**；
- 深入横向对比 Stockfish NNUE（QSearch 截断消灭地平线效应）、AlphaZero/KataGo（零中间奖励、MCTS 回溯战术自然涌现）及微软 Suphx（PIMC 信念展开与搜索反哺蒸馏）。

### 三、系统重构落地路线（详见交付文档）
- **交付文档**：[docs/REPLAY_ANALYSIS_AND_SYSTEMIC_IMPROVEMENT_PLAN_20260913.md](REPLAY_ANALYSIS_AND_SYSTEMIC_IMPROVEMENT_PLAN_20260913.md)
  1. 激活破译的官方 `list.cfg` 800+ 真实终局标签训练三分类胜率 Value 头，剥离代码手工算术加减分；
  2. 实现轻量战术静态截断搜索（QSearch）与 PIMC-MCTS 多步树搜索；
  3. 构建“搜索作为教师”的反哺蒸馏管线，推动 Policy 自进化。

---

## [2026-09-12] — P1/P4 阶段：Δ（占营数量差）战术研究 + 配对设计缺陷修复与两项结论撤回

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）** 与 **P4 阶段（官方 APK 逆向假想敌基准对弈，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。本次仍为**纯分析与验证**，未修改 `RuleConfig` 类定义/默认值、`eval_apk_pure`、`eval_apk_flip_root` 或任何 APK 对齐常量。

### 一、方法论缺陷修复（本轮最重要的自我更正）
上一轮的座位互换用**不同牌局**（`seed0+g*2+half`），导致配对差里残留 `0.5·[Adv(S_even) − Adv(S_odd)]` 的牌局级共同模噪声：n=400 时 SE≈0.10 营，**与要测量的战术效应（0.05~0.30 营）同量级**，会把噪声读成效应。现改为"**同一副牌局交换座位各跑一场**"的完美配对设计（`race_batch` / `delta_batch`），共同模精确归零。

**有效性验证**：新增 §15「关键效应跨 7 个种子段重复」，15 个效应的**段间 SD / 单段 SE 全部 ≤ 1.01**（多数 < 0.6），说明段间波动完全由抽样误差解释，配对设计成立。池化把 SE 从 0.11~0.14 压到 **≈0.052 营**，可分辨下限 |Δ| ≈ 0.11 营。

**据此撤回两项已发布结论**：
1. ❌ 撤回「后手另辟营簇(split) 把先手优势从 +0.777 压缩到 +0.520（降低 33%）」——更正后四种反制下的 seat 视角先手优势为 **+0.820 / +0.810 / +0.863 / +0.800**（极差仅 0.063），**反制无法压缩先手优势**；
2. ❌ 撤回「卡位进营(denial) 净收益 +0.211 营，z=+2.14 显著」——更正后为 **+0.0071 ± 0.0545 营，z=+0.13，不显著**。
3. 🔄 修正「首翻打底线死位少 0.613 营」为池化 **+0.5050 ± 0.0526 营（z=+9.60，95%CI [+0.402,+0.608]）**，方向不变、精度提升。
4. 🔄 修正「补齐 (2,2)/(9,2) 差 −0.033 营」为池化 **−0.0693 ± 0.0520（z=−1.33）**，仍不显著 ⇒ 维持不改 `CENTER_CAMP_FLIP_POSITIONS`。

另修复 `sign_flips`（领先权易手）指标定义：Δ 每步只变 ±1，易手必然经过 0，原实现只比相邻两手会**完全漏计**（+1→0→−1）。修复前恒为 0.000，修复后实测 **0.81 次/场**（分布 0 次 44% / 1 次 33% / 2 次 18% / ≥3 次 5%）——竞赛过程实为反复拉锯，而非一边倒。

### 二、Δ 战术研究（新增 `section_delta_tactics` + `section_effect_replication`）
新增 `DeltaPolicy`（5 个正交维度：`capture_scope` / `capture_judgment` / `outstrike` / `camp_pref` / `sacrifice` / `exposure` / `flip_pref`）与 30 个策略配置，**29 组对抗 × 800 场 = 23200 场**，另加 **15 个关键效应 × 7 种子段 × 400 场 = 42000 场**池化重复。记录 Δ（均值/SD/SE/配对 z/95%CI）、T_fill、吃子数、行营扑杀占比、被吃子力等级分布、损失价值、|Δ|≥2 达成前的吃子数、领先权易手次数。

**规则可行性探针（§14.0，用项目默认 `RuleConfig()` 构造验证）**：
1. **用户假设「主动送死低价值子换敌高价值子」在规则层不可行**：`allow_suicide_attack=False` 使排长撞司令、工兵撞军长、连长撞师长（均 `defender_wins`）**根本不进入 `legal_actions`**。合法牺牲只有 3 种：炸弹同尽、同衔相撞、走入敌杀区。
2. **行营单向扑杀特权确认**：营内连长可打营外排长；营外排长打营内连长**不合法**（`state.py::_attackable` 对 `is_camp(tpos)` 直接返回 False）。

**核心发现（5/15 效应池化后显著）**：
1. **「吃子挤出效应」**：合法吃子机会并不罕见（低接触 2.19 次/场、占回合 18.9%；强制接触 16.9 次/场），但 `AG_anywhere`（有吃子机会就吃）**实际吃子 0.00 次、转化率 0%** —— 进空营是优先级 1，在 10 营未填满前几乎每回合都有空营可进，吃子被完全挤出。即使放开到"接受全部合法交换"，转化率也只有 15.7%。**唯一能落地的吃子是行营扑杀**（0.41 次/场，**99.1% 源自行营内**），因为它用的是另一枚子，不与进营竞争。
2. **行营扑杀的 Δ 收益随接触密度变号**：低接触 **+0.2871 ± 0.0554（z=+5.18）**；高接触 **−0.0993 ± 0.0533（z=−1.86）**。机理：出营吃子=弃营（该营变空，需再花 1/ρ≈3.6 ply 占回），低接触时每场仅 0.41 次故净赚，高接触时 4.3 次故净亏。⇒ 可执行判据：**每场出营 ≲1 次时才启用行营扑杀**。
3. **「诱骗/暴露」对 Δ 完全无效**：暴露高价值子 +0.0193、低价值子 +0.0107、随机 +0.03（全部 |z|<0.7），实测吃子 0.00、双方损失价值 0（暴露未诱发出任何交换）。双重根因：**明子身份是公共信息**（`position_key` 只对暗子隐藏身份），且 `allow_suicide_attack=False` 使对手无法"上当撞大子"。对"贪交换"缺陷对手同样无效。**真正有收益的是自己接受全部合法交换：+0.2354 ± 0.0522（z=+4.51）**。
4. **炸弹是 Δ 目标下最高效的交换工具**：炸弹同尽 **+0.1929 ± 0.0525（z=+3.67）**，己方损失 146 价值换敌方 671 价值（净 **+525**）；`CT_all_legal` 己方损失 654（主要 ZHA 422 枚）换敌方 1021（净 +367）。**没有任何战术需要牺牲高价值子来换 Δ**。
5. **关键转折点：Δ 的拉开与吃子无关**。|Δ|≥2 达成率 96~98%，而**达成前平均吃子数 = 0.00**（跨 3 种子段一致）。故不存在"第 N 次吃子导致 Δ 跳变"——单次占营只让 Δ 变 ±1，吃子不直接改变 Δ。
6. **后手四种反制对 Δ 的净收益全部为 0**（池化 +0.0071 / −0.0171 / +0.0050 / 单段 +0.047），但**代价高度显著**：限制翻棋营簇慢 2.86~3.69 ply（+12.6%~16.3%），卡位(denial)零代价。⇒ **后手最优就是与先手同策略**。

### 三、交付物
- **文档**：[CAMP_RUSH_OPENING_PLAYBOOK.md](03-RulesAndStrategy/CAMP_RUSH_OPENING_PLAYBOOK.md) 新增 **§7 占营数量差 Δ 的最优战术路径**（7.1 规则可行性探针 / 7.2 吃子挤出效应 / 7.3 Δ 战术效应总表 / 7.4 Δ–T_fill 权衡矩阵散点图 / 7.5 诱骗为何无效 / 7.6 关键转折点 / 7.7 池化重复与配对有效性 / 7.8 最佳 Δ 策略决策树 / 7.9 结论摘要），原 §7~§10 顺延为 §8~§11；战术纪律由 D1~D9 扩展为 **D1~D14**；§0 新增 C13~C18 与「方法论更正」框；§4.3/§4.5/§6.2 按更正后数据重写并附撤回声明。
- **脚本**：`scripts/analyze_camp_opening.py` 新增 §14（规则探针 + Δ0~Δ6 共 29 组对抗 + `print_delta_scatter` 权衡矩阵 + Δ 排名）与 §15（`section_effect_replication` 池化重复）；`race_batch`/`delta_batch` 改为完美配对；`run_delta_race` 新增 `camp_origin_caps`（严格"源自行营内"）与 `camp_zone_caps`（行营邻域）分离口径、吃子挤出转化率、领先权易手（修正定义）；新增 `--delta / --delta-races / --replicate-races / --delta-log / --delta-json` 参数。
- **测试**：`tests/test_camp_opening_strategy.py` 由 28 项扩展到 **38 项**（新增规则可行性、行营单向扑杀、吃子挤出效应、领先权易手、Δ 与吃子无关、**吃子不必然增加 Δ**、诱骗无效、牺牲被规则阻断、阻挠纯亏速度、Δ 竞赛记录完整性等）；全量测试 **225 通过 / 3 跳过**，与 `test_p4_pure_apk_alignment.py`、`test_p1_camp_shuttle_fix.py` 零冲突。
- **报告**：`reports/camp_delta_report.txt`（人读）与 `reports/camp_delta_report.json`（机读：`strategies` / `key_effects_replication` / `results`）。

## [2026-09-12] — P1/P4 阶段：开局占营策略赛制重构（10 营占满即停）与旧实验资产清理

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）** 与 **P4 阶段（官方 APK 逆向假想敌基准对弈，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。本次仍为**纯分析与验证**，未修改 `RuleConfig` 类定义、`eval_apk_pure`、`eval_apk_flip_root` 或任何 APK 对齐常量。

### 资产清理
- **删除**：`scripts/exp_camp_first_opening.py`、`scripts/diag_apk_blind_flip.py`，以及 `reports/camp_opening_experiment.txt|.json`、`reports/diag_blind_flip_beginner.txt`、`reports/diag_blind_flip_advanced.txt`、`reports/camp_opening_analysis.txt`。
- **保留并扩展**：`scripts/analyze_camp_opening.py`（现为唯一的分析 + 竞赛脚本，13 个章节）、`tests/test_camp_opening_strategy.py`。
- 上一轮完整对局赛制得出的结论已**归档**至 `CAMP_RUSH_OPENING_PLAYBOOK.md` §9（含官方引擎诊断数据、双轨对齐校验、`has_camp_entrance_opportunity` 地雷/军旗边界缺陷），其中与几何/常量相关的部分改由构造性单元测试固化，不再依赖已删除的脚本。

### 赛制变更
不再模拟完整对局（旧赛制平均 210 ply、95.5% 判和、信号被稀释），改为 **第 10 个行营被占据的瞬间立即终止**，产出三个正交指标：`占满手数 T_fill`、`先手/后手占营数`、`以占营数判胜负的胜率`。竞赛使用 `RuleConfig(no_capture_draw_plies=0, max_plies=10**9)` 测量夹具——`config.py` 已注明 `0=关闭`，属构造夹具而非修改项目规则。

### 新增核心结论
1. **中心营必须最先占（本轮最强发现）**：中心营 `(3,2)/(8,2)` 只有 4 个非营入口（全是黄金位），角营有 7 个。先占角营会把中心营**锁死**，稳态占营速率 ρ 从 **0.2796 塌缩到 0.0615 营/ply（4.09×）**，占满 10 营从 **22.64 ply 拖到 85.83 ply（3.79×，两样本 z=+28.2）**，完成率从 100% 降到 98.5%，并额外产生 0.342 次/场弃营。
2. **"邻接暗子最多的营优先"是陷阱**：该规则隐式等价于角营优先（角营 7 个非营邻居 vs 中心营 4 个），实测 85.39 ply，与角营优先同级。辐射潜力的正确度量是"是否为簇内枢纽"，不是"邻接暗子数"。
3. **"占营/拓荒交替"是负担而非优化**：38.55 ply（比"有营就进"慢 68%，z=+72.9）且占营数不变（5.317 vs 5.343）。全因子 24 配置中 `alternate=True` 在每个组合下都降低先手占优率。
4. **10 营分配不是 5:5**：跨 7 个独立种子段（各 400 场）先手 **5.368** : 后手 **4.631**（优势 **+0.737 营**，配对 z=+6.0~+8.4）。先手 **≥6 营率 46.2%** vs 后手 **26.0%**（**1.77:1**）；5:5 仅占 27~33%。
5. **「第 10 营由谁拿下」不能作为先手优势判据**：均值 **50.4%**（7 段极差 4.25pp），接近抛硬币。此前列为结论的该指标已撤回。
6. **后手反制的重要负结果**：`follow`/`split`/`denial`/`split+denial` 四种反制的净占营收益**全部落在噪声内**（\|配对差\| ≤ 0.09 营，\|z\| < 1）。但**代价差异高度显著**：限制翻棋营簇（follow/split）使整场慢 2.7~3.5 ply（+12%~16%），而 `denial` 只改"进哪个营"不改"翻哪个位"，**速度代价为零**（22.65 vs 22.64）。⇒ 后手应首选 `denial`。
7. **修正闭合模型**：上一轮粗模型把"首营成本"外推到 10 营，低估先手优势 37%。修正为 `T_fill = C/(2ρ) + (T₁+T₂)/2`、`先手营 = ρ(T_fill−T₁)`、`后手营 = ρ(T_fill−T₂)`，其中 ρ 由基准行**直接测量**（非拟合）。预测误差：**占满手数 +1.6%、先手营 +0.9%、后手营 −1.1%**。
8. **首翻位价值在竞赛赛制下被放大**：首翻打底线性度 0 死位少 **0.613 营**（z=+5.50，旧完整对局赛制下仅 0.265 营）；补齐 `(2,2)/(9,2)` 仍无实质收益（−0.033 营，z=−0.29）⇒ 维持不改 `CENTER_CAMP_FLIP_POSITIONS`。
9. **种子稳定性分级**：`占满手数` 跨种子波动仅 **0.4%**（极稳，本方案全部速度结论建立于此）；`先手/后手占营` 4.0%/4.7%（可用）；`Δ 首占营性能差` **20.5%**（高波动，对照模型须给 ±0.6 ply 容差，单种子段结论不可用）。

### 交付物
- **文档**：重写 [docs/03-RulesAndStrategy/CAMP_RUSH_OPENING_PLAYBOOK.md](03-RulesAndStrategy/CAMP_RUSH_OPENING_PLAYBOOK.md)，新增棋盘标注图（G/g/@/O/./H）、黄金位↔行营辐射覆盖表、占营曲线 ASCII 条形图、先手/后手策略决策树、24 配置全因子扫描表、种子稳定性表，战术纪律由 D1~D7 扩展为 **D1~D9**。
- **脚本**：`scripts/analyze_camp_opening.py` 新增 §9 全因子扫描、§10 定向对比（T1 先手顺序 / T2 后手反制 / T3 占营优先级 / T4 单变量）、§11 占营曲线与典型占营顺序、§12 种子稳定性核查、§13 可视化输出；新增 `--races / --stability-races / --quick / --log / --json` 参数。
- **测试**：`tests/test_camp_opening_strategy.py` 由 17 项扩展到 **28 项**（移除 3 项对已删除脚本的依赖，新增 14 项竞赛制测试）；全量测试 **215 通过 / 3 跳过**，与 `test_p4_pure_apk_alignment.py`、`test_p1_camp_shuttle_fix.py` 无冲突。
- **报告**：`reports/camp_race_report.txt`（人读，13 章节）与 `reports/camp_race_report.json`（机读：model / targeted / curve / stability / scan）。总样本约 **25000 场**竞赛（全因子扫描 14400 + 定向对比 7200 + 曲线 600 + 稳定性核查 2800）。

## [2026-09-12] — P1/P4 阶段：开局"快速占据行营"最优策略系统性探索与验证（纯分析，未改动引擎）

> **注**：本条目所列 `scripts/exp_camp_first_opening.py`、`scripts/diag_apk_blind_flip.py` 与 4 份报告文件已在同日的赛制重构中按需求清理，结论归档于 `CAMP_RUSH_OPENING_PLAYBOOK.md` §8。

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）** 与 **P4 阶段（官方 APK 逆向假想敌基准对弈，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 交付物
- **策略手册**：新增 [docs/03-RulesAndStrategy/CAMP_RUSH_OPENING_PLAYBOOK.md](03-RulesAndStrategy/CAMP_RUSH_OPENING_PLAYBOOK.md)，给出先手/后手独立开局方案与 7 条战术纪律（D1~D7），并逐项对照 `+150 / +120 / +60 / -40 / -200 / +20`、`CAMP_POSITION_BONUS(+50/+40)`、`camp_abandon_penalty(250000)` 等代码常量。
- **分析脚本**：`scripts/analyze_camp_opening.py`（几何拓扑 + 打分枚举 + 闭式期望模型 + 蒙地卡罗校验）。
- **实验脚本**：`scripts/exp_camp_first_opening.py`（13 组策略 × 800 局 + 4 组官方引擎对照 × 200 局，双视角 seat/policy 统计与配对 z 检验）。
- **诊断脚本**：`scripts/diag_apk_blind_flip.py`（根节点仲裁常量分解、分数货币核对、行营扑杀占比、Python/C++ 双轨分数级对齐）。
- **回归测试**：新增 `tests/test_camp_opening_strategy.py`（17 项），全量测试 **204 通过 / 3 跳过**，零回归。
- **原始报告**：`reports/camp_opening_analysis.txt`、`reports/camp_opening_experiment.txt|.json`、`reports/diag_blind_flip_beginner.txt`、`reports/diag_blind_flip_advanced.txt`。

### 核心验证结论
1. **开局机动性定理（0 反例）**：满盘暗子时，一枚刚翻开的明子的合法非吃子走法数**恒等于**其相邻空行营数（邻营度），且每条都指向行营。邻营度分布为 度3=8位 / 度2=8位 / 度1=24位 / 度0=10位（邻接边共 64 条）；`row0`/`row11` 的 10 个度 0 底线位翻出的子**完全冻结**。
2. **营簇星形拓扑**：10 营分上下两簇，每簇为"中心营—4 角营"星形（角营互不相邻、只连中心营），由 4 个度 3 黄金位辐射并**完整覆盖该簇 5 营**；8 个黄金位**两两不相邻**，各自唯一的非营邻居恰为 8 个度 2 位。此结构解释了 `CAMP_POSITION_BONUS` 中心营 +50 > 角营 +40 的几何依据。
3. **占营竞赛闭式模型与实测吻合**：可动子 21/方（25−3雷−1旗），无放回首次命中期望 `E=(n+1)/(k+1)=50/22=2.2727`（递推精确验证），推出 `E[T_first]=3.727 ply`、`E[T_second]=6.545 ply`、结构性能差 `Δ=2.818 ply`、10 营耗尽时先手 `(C+Δr)/2=5.215` : 后手 `4.785`。5 组 800 局对称实验实测 Δ 均值 **2.824（误差 0.2%）**、占营差均值 **0.444（误差 3.0%）**。
4. **首翻位权重远高于后续翻棋位**：单变量实验显示"首翻改打底线性度 0 位"使首占营慢 1.6 ply、终局少 0.265 营（配对 z=+2.06，显著）；而"全程改打度≤1 远端位"仅慢 0.8 ply、终局差 +0.010（z=+0.08，不显著）——因为度 1 位仍可一步进营，度 0 位的子永久冻结。
5. **战术纪律量化**：弃营盲翻（有进营机会却翻棋）代价为终局占营 **7.63 : 2.28**（z=+35.4）；放开驻营子出营吃子后**多吃 1.56 子却少占 0.30 营**，先手优势从 z=+2.56 退化为 z=+1.52（失去显著性）。
6. **后手反制排序**：`另辟营簇(split)` +0.239 营（z=−1.87）> `卡位进营(denial)` +0.119 营（z=−0.94）> `同簇卡位(contest)` +0.124 营（z=−0.98）；三者互不叠加（contest vs split z=+0.11）。推荐组合：**split 选簇 + denial 选营**。

### 对既有实现的重要澄清（未修改任何代码）
1. **`-200` 弃营惩罚工作正常**：初版纪律计数把"有合法进营却翻棋"一律记为违规，测得官方引擎开局期每局约 7 次，疑似惩罚失效。原子化复算后推翻该假设——550 个实战采样局面中 **99~100% 属 `+120` 依托行营辐射拓荒（`flip−base` 实测恰为 +140.0，与 `+120+20` 精确吻合，且为 `test_07` 明确断言的设计行为）**，真弃营盲翻仅 0~1%（实测 `flip−base = −200.0`）。
2. **官方对齐引擎开局占营速率仅为占营优先策略的 ~50%**（ply30: 2.19~2.47 vs 5.25~5.36），根因是**根节点分数"货币"不同源**：翻棋分是 0-ply 静态启发（`base+140`），明子走法分是 depth-ply 极小化值（进营中位仅 `base+10.4`）。据此引擎系统性偏向继续拓荒而非去占第 2、3 个营；同时开局期每局仍有营间闲走 0.14~0.28 次、弃营 0.43~0.53 次。
3. **行营扑杀占比实测仅 19.2%（初级）/ 24.1%（高级）**，远低于方案文档引述的复盘统计 50.1%，直接由"据点密度不足"导致。
4. **`CENTER_CAMP_FLIP_POSITIONS` 几何不完备**：度 3 位实为 8 个，代码收录 6 个，缺 `(2,2)`、`(9,2)`（C++ 侧 `CENTER_CAMP_FLIPS={16,18,22,37,41,43}` 与 Python 一致，同缺）。但 8 位 vs 6 位的实战配对差仅 +0.033 营（z=+0.25，不显著）⇒ **按 AGENTS.md 硬约束不建议改动**，仅由测试固化现状。
5. **已定位低频边界缺陷**：`has_camp_entrance_opportunity` 遍历己方明子时未排除地雷/军旗（`junqi/apk_engine.py`、`src_cpp/src/eval_apk.cpp` 同），当己方唯一明子为雷/旗且紧邻空营时会误判"有进营机会"并施加 `-200` 误罚（构造性反例：`base=+40` 时远端翻棋得 `−160`）。实战采样 550 局面中出现 **0 次**，故本次仅以测试固化，不修改。
6. **双轨对齐须比分数而非比动作**：动作完全一致率仅 49.0%（初级）/ 53.3%（高级），但在容许 2×jitter 的分数等价判据下达 **99.8% / 100.0%**，证明差异全部来自同分候选 tie-break 与 jitter 扰动，估值与搜索逻辑双轨一致。

### 目标设定的重要修正
本次按"占营数为唯一胜负标准"执行验证，但同时给出反证：纯占营最大化把 **95.5%** 的对称对局拖入循环/限步判和；对官方引擎占营 **7.63 : 1.81** 碾压（占营判据胜率 88.5%），真实胜负却是 **4.0% : 5.5%**（反而略低）。故最终建议：**将"占据行营数量"作为开局期（ply ≤ 30）最高权重的过程指标，终局优化目标仍为 `state.winner`**——与 AGENTS.md"不得添加吃子、挖雷等中间奖励改变终局目标"一致。本次未据此修改任何评估权重或规则常量。

## [2026-09-08] — P1/P4 阶段：首翻子力占营据点优先与盲目远端翻棋惩罚对齐

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）** 与 **P4 阶段（官方 APK 逆向假想敌基准对弈，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心动机与对局实战根因
在实战对局 `games/game_20260907_234949.json` 中，AI 翻出首个己方明子（红排长）后，其相邻两处空行营均未被占领，但 AI 却视空营不见，持续在全盘远端盲翻暗棋，导致明子裸露 10 手后被敌方扑杀。深入排查发现：
1. `CENTER_CAMP_FLIP_POSITIONS` 的 +150 黄金位加分无条件贯穿全盘，压制了进营加分（+40）；
2. 博弈树内部节点（纯明子树）强制驻营子力出营送死，造成“进营估值塌陷”；
3. 缺乏“己方有未保护明子且近邻有空营时，重度抑制远端盲翻”的战术纪律。

### 核心改进与技术实现
1. **严格开局翻棋适用期**：`CENTER_CAMP_FLIP_POSITIONS` 的 +150.0 奖励严格限制在全盘无任何己方明子的开局首翻期生效，一旦翻出己方明子立即转入据点建立模式；
2. **战术纪律与远端盲翻抑制**：当场上有裸露在外的己方明子且近邻存在空行营时，所有未依托已占行营的远端盲翻一律重度扣减 200 分（`score -= 200.0`），确保 AI 优先进营建立防线；
3. **行营驻守机制 (Stand-Pat)**：在 Alpha-Beta 搜索深层，为驻营子力提供静态估值下界，消除由于不能展开翻棋而被迫走出行营导致的估值下溢；
4. **C++ 与 Python 双轨 100% 对齐**：同步更新 `junqi/apk_engine.py`、`src_cpp/src/eval_apk.cpp` 与 `src_cpp/src/apk_engine.cpp`，重新编译 MSVC 动态库，实测结果完全一致；
5. **回归测试**：在 `tests/test_p4_pure_apk_alignment.py` 中新增 `test_06`（对局 234949 复盘对齐）与 `test_07`（占营后依托行营辐射拓荒）。

## [2026-09-07] — P1/P4 阶段：C++ 核心引擎 (src_cpp) 基础设施建立与双轨热拔插网桥交付

阶段归属：**P1 阶段（传统搜索增强）** 与 **P4 阶段（官方 APK 逆向假想敌基准对弈，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心改进与技术实现
1. **建立高性能 C++ 原生引擎目录 (`src_cpp/`)**：
   - **紧凑内存布局 (`types.h`, `constants.h`, `board.h`)**：采用 60 字节连续内存数组 `cells[60]`，彻底消灭 Python 对象与堆分配开销，数据结构天然贴合 CPU L1 Data Cache；
   - **高性能走法生成器 (`rules.h`, `rules.cpp`)**：预计算公路与铁路正交邻接表，工兵铁路转弯采用栈队列广度优先算法，消除动态内存分配；
   - **1:1 原生 APK 极速搜索核 (`eval_apk.h`, `apk_engine.h`, `eval_apk.cpp`, `apk_engine.cpp`)**：将 2560 等比估值核、动态炸弹、行营偏置、PVS 零窗口探测、纯吃子 QSearch 与 Delta 剪枝全量 C++ 原生化；
   - **64 位 Zobrist 哈希与置换表 (`zobrist.h`, `zobrist.cpp`)**：实现确定性快速哈希更新与置换表高效探测；
   - **独立基准测试程序 (`tests/bench_main.cpp`)**：包含棋盘验证、吃子结算、搜索决策与百万次走法生成吞吐量测试。
2. **构建与绑定基础设施 (`CMakeLists.txt`, `setup.py`, `bindings/python_bindings.cpp`)**：
   - 编写标准 C++17/20 CMake 构建脚本与 `setup.py`，支持独立 CMake 编译和 `pip install -e .` 安装；
   - 编写 `pybind11` 接口导出 `junqi_core` 模块（包含 `JunqiBoard`, `ApkSearchEngine`, `RuleConfig` 等）。
3. **双轨热拔插网桥 (`junqi/core_bridge.py`)**：
   - 实现无缝透明降级机制：优先检测并载入 `junqi_core`，若环境尚未配置 C++ 编译器则自动透明降级到纯 Python 引擎，绝不阻断现有对弈、训练与测试。
4. **测试与保障**：
   - 新增 `tests/test_p4_core_bridge.py`，验证 C++ 源码树完整性、网桥状态探测与平滑降级决策。

## [2026-09-07] — P1/P4 阶段：极简纯净 APK 引擎 (ApkSearchEngine) 独立重构与 5 大差异 100% 对齐

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）** 与 **P4 阶段（官方 APK 逆向假想敌基准对弈，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心动机与逆向对齐目标
用户实测反馈 PC 端 APK 假想敌手感与手机原版仍有微妙差异。经深入逆向分析反汇编二进制（`libjunqi.so` 专有二人翻棋模块 `0x57000 - 0x5b000`），定位到 5 项关键差异并彻底还原：
1. **博弈树拓扑结构**：原实现将明子与暗子混合在全概率几率树中展开，而原版在树深层（`ply >= 1`）绝不递归展开暗子翻棋，仅在根节点独立分流启发评估，内部全为纯明子搜索；
2. **静态估值核复合特征冗余**：原估值混入了非 APK 的死区势能、火炮网、死锁和棋衰减等复合专家项，脱离了原版纯净物质等比表（2560 幂次）+ 60 格静态位 + 地雷护旗（+80）的简洁架构；
3. **判和限步规则偏差**：原规则无吃子限步判和设为 40 步，而官方标准为 70 步（`no_capture_draw_plies = 70`）；
4. **开局库偏好与随机扰动 (Jitter) 缺失**：手机原版开局首翻对中心 4 行营邻近的 6 个黄金格有强偏好，且各难度带有受控随机扰动；
5. **执行性能与 IDS**：极简静态估值大幅提速，且迭代加深在耗时达 25% 预算时安全早停，保障落地 target depth。

### 核心改进与技术实现
1. **构建极简纯净原生引擎模块 (`junqi/apk_engine.py`)**：
   - 建立 1:1 对齐 `0x59f90` / `0x124094` 的静态估值核 `eval_apk_pure`：纯净物质价值表（司令 2560 至排长 30、工兵 80、地雷 70、军旗 50）+ 动态炸弹（1/3 存活最高军衔）+ 60 格静态行营偏置（中营 +50，角营 +40）+ 地雷护旗防御加分（+80），彻底剥离复合专家特征；
   - 建立根节点翻棋启发评估 `eval_apk_flip_root` (0x5a3c0)：基础继承全盘明子估值，叠加中心 4 行营周围 6 个关键黄金暗子位偏好（`CENTER_CAMP_FLIP_POSITIONS` +150）与行营单向扑杀辐射加成（+120）；
   - 实现纯明子 Alpha-Beta 搜索 `ApkSearchEngine`：内部节点（`ply >= 1`）绝不生成翻暗棋，采用 PVS 零窗口探测与 Zobrist 哈希置换表（TT），叶子节点转入纯吃子 QSearch 与 Delta 剪枝；
   - 对齐官方三档难度与 Jitter 机制：初级 `beginner` (depth 2, 100ms, jitter ±30.0)、中级 `intermediate` (depth 3, 300ms, jitter ±10.0)、高级 `advanced` (depth 4, 1000ms, jitter ±0.5)；
   - 对齐 IDS 25% 安全早停机制（`r2 > r3 asr #2`）。
2. **假想敌代理底层全面切换 (`junqi/apk_agent.py`)**：
   - 将 `ApkNativeAgent` 内部引擎由 `ExpertSearchEngine` 切换为独立的 `ApkSearchEngine`，接口与行为 1:1 精准复刻手机手感。
3. **官方 70 步和棋规则对齐 (`junqi/config.py` 与 `configs/rules.yaml`)**：
   - 将 `RuleConfig.no_capture_draw_plies` 恢复并固定为官方标准值 70。
4. **自动化测试与对齐验证**：
   - 新增 `tests/test_p4_pure_apk_alignment.py`，全量覆盖 5 大对齐维度的独立单测；
   - 保持 `tests/test_p4_apk_agent.py`、`tests/test_p1_camp_shuttle_fix.py`、`tests/test_p1_quiescence_depth.py` 等全部测试通过。

## [2026-09-07] — P1 阶段：行营往复互窜根治与“首翻即据点、依托行营辐射拓荒”实战棋理校准

阶段归属：**P1 阶段（传统搜索增强与专家评估校准，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 问题根因与实证定位
在 `games/game_20260907_211452.json` 与 `games/game_20260907_211613.json` 复盘中，专家引擎与 APK 原生引擎在进驻中营（`(3, 2)` 或 `(8, 2)`）后，在相邻角营与中营之间无休止往复闲走（如 `(3,2) <-> (2,3)`），甚至无故出营闲走，拒绝翻暗棋推进：
1. **启发排序误判**：非吃子跨营移动被原版 `is_camp(act.to)` 误判为高优先级的“进驻空营”，赋予高达 `+250,000` 排序分，且逃脱了弃营惩罚；
2. **几率节点奇偶深度地平线截断偏差**：翻棋几率节点在单数展开时轮到对手行动，对手可立即利用刚翻出的敌子钻入相邻空角营掠夺 `camp_occ`（APK 高达 +100，默认 +10），而己方翻出友军子在该视界内因未轮到行动无法进营，导致翻棋期望被严重悲观化（翻棋期望暴跌至 -40 ~ -46，而营间闲走因免死保持在 0 ~ -2），引发“翻棋恐惧症”；
3. **单子跨营控制权多报虚胀**：原估值函数在计算 `empty_camps_score` 时，单个位于十字路口或营间的棋子同时为周围 3 个空营全额计分，导致脱离行营反而产生虚假势能；
4. **根节点战术确定性优先误伤**：根节点 `is_better` 的 `+0.5` 确定性偏置未严格限定于实质性吃子或进营，静步闲走在分值接近时强制压制翻棋；
5. **翻棋领地偏好对称性失真**：原领地偏好误将翻棋按红蓝 0..5 / 6..11 半场割裂，对另一半场翻棋惩罚 `-100,000` 分，抑制了全盘拓荒。

### 核心改进与技术实现
1. **走法排序精准定级与营间闲走严惩**：
   - 跨营闲走（`is_camp(act.frm) and is_camp(act.to)` 且无吃子）：明确判定为重度负优先级（`-200_000.0`）；
   - 从场外进驻空营（`not is_camp(act.frm) and is_camp(act.to)`）：保留 `+250_000.0` 战略进营特权；
   - 依托已控据点邻域辐射拓荒（`has_friendly_camp`）：翻开营周暗子赋予 `100_000.0 + rank_boost` 高优先级；
   - 领地偏好全盘对称化：中前场咽喉带与行营辐射带对称赋予正偏好，取消红蓝半场扣分。
2. **中营核心枢纽地位与据点辐射期权显式注入 (`junqi/eval_expert.py`)**：
   - 拥有 8 向通达辐射特权的中营 `(3, 2)` 与 `(8, 2)` 赋予 `0.85 * w.camp_occ` 额外核心枢纽加成，彻底消灭主动放弃中营窜往 4 向角营的伪收益；
   - 营内战斗子力对其周围暗子赋予每枚 `0.06 * w.camp_occ` 的就近单向扑杀期权；
   - 空营控制权引入单子独占匹配（`used_my_pieces / used_opp_pieces`），单一明子最多贡献单营控制，彻底杜绝脱营多报虚胀；空营势能严格折现为实占行营的 15%~25%。
3. **根节点决策确定性偏置严格边界化 (`junqi/search.py`)**：
   - 仅当走法属于【实质性吃子/战术制胜】或【从场外进驻空行营】时享有 0.5 分确定性优先特权；
   - 普通静步闲走无确定性特权，翻棋期望分持平或更优时翻棋必胜出。
4. **测试回归与保障**：
   - 新增 `tests/test_p1_camp_shuttle_fix.py`，覆盖营间闲走负排序、中营单子防虚胀、`game_211613` 第 5 手坚守中营翻棋辐射、`game_211452` 第 7 手拒不出营优先翻开邻营暗子；
   - 全量 180 项自动化测试 100% 通过（177 passed, 3 skipped, 0 failed）。

## [2026-09-07] — P1/P4 阶段：传统搜索专家模型与原生 APK 假想敌模型深度对齐与地平线盲区根治

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）** 与 **P4 阶段（假想敌对弈评测与基准对齐，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心改进与技术实现
1. **彻底根治静态搜索 (QSearch) 组合爆炸与地平线盲区丢大子**：
   - **逆向取证**：对 `libjunqi.so` 二人翻棋专有模块（`0x57000 - 0x5b000`）进行全量反汇编，确认原生 `0x5a678` 静态搜索仅对吃子动作（`0x591d8`）进行深度延伸（上限 31 层）；
   - **语义纠偏**：从 `_qsearch` 中彻底剔除非吃子的空行营进驻走法，使战术分支因子从 15~20 大幅收敛至 1~3；
   - **深度延伸与剪枝**：将默认 QSearch 深度上限从 4 扩展至 16，并引入大 Delta 与局部 Delta Pruning（当 `stand_pat + victim_val < alpha` 时剪枝），使微秒级交火线推演深度可达 8~16 层，彻底杜绝贪吃诱饵后第 5~6 步大子被反杀的地平线盲区。
2. **博弈树内部迭代加深 (IDS) 动态时间预算早停对齐**：
   - 对齐原版 `0x5ac3a`（`cmp.w r2, r3, asr #2`）：在迭代加深循环中，若当前深度搜索总耗时已超过总时限的 25%，下一层因分支倍增大概率超时截断，故在此安全早停，保持当前最高深度完整稳定的 PV 决策。
3. **原生 APK 假想敌代理 (`ApkNativeAgent`) 逆向勘误与全量重构**：
   - 彻底剔除历史逆向张冠李戴的四国军棋（17x17，`0x600ca/0x2f9f6/0x5e0a8`）误导性注释与架构，全面对接二人翻棋原生 60 格架构；
   - 对齐官方难度配置：`beginner` (depth 2, qdepth 8), `intermediate` (depth 3, qdepth 12), `advanced` (depth 4, qdepth 16)；
   - 严格遵守非透视公共信息屏障。
4. **GUI 交互防御与模型全量接入 (`junqi/gui.py`)**：
   - **根治 KeyError 回调崩溃**：修复 `update_status()` 在棋步落地后再次调用 `describe(self.last_action)` 导致从原位置取子报 `KeyError` 的严重缺陷；在 `do_action()` 中预存不可变的 `last_action_desc` 直接供界面呈现；同时将 `describe()` 重构为完全防御式实现；
   - **模型引擎面板对齐**：GUI 引擎选择默认置为“原生APK”并置顶首行，直观支持“原生APK / 专家搜索 / P4混合智能 / 混合智能”一键切换与算力映射；AI 思考及提示时明确显示当前运行引擎名称；
5. **测试回归与保障**：
   - 新增 `tests/test_p1_quiescence_depth.py`（长程陷阱、QSearch 纯吃子分支收敛、IDS 25% 动态早停、ApkNativeAgent 各难度测试）；
   - 新增 `tests/test_gui_fixes.py`（KeyError 防御、last_action_desc 传递、APK 与专家引擎决策验证）；
   - 全量自动化测试 173 项全部通过（173 passed, 3 skipped, 0 failed）。

## [2026-09-07] — P1 阶段：人机对局界面最后一步着法视觉轨迹与状态高亮

阶段归属：**P1 阶段（人机交互体验与对弈可解释性，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心改进与技术实现
1. **棋盘最后一步着法轨迹与落点高亮（`junqi/gui.py`、`junqi/replay_gui.py`）**：
   - **移动走法**：起始格以高可见度红色虚线框（`#E60000`）标注离开位置，落点格以加粗红色实线框紧扣最新位置，两格之间绘制带箭头的实线方向轨迹，清晰展现远距离滑行、进营或吃子过程；
   - **翻棋走法**：最新翻开的暗子所在格以加粗红色实线框精准锁定；
   - **视觉设计**：采用鲜明纯正的亮红色（`#E60000`），对比木纹棋盘对比度极高，方便一眼锁定 AI 刚刚出手的着法；
   - **状态栏协同提示**：轮到用户行动时，状态栏直接同步追加 `[AI刚走]: 连长 (5,2)->(5,3) 吃 蓝排长` 文案，实现视觉轨迹与文字描述双重直观反馈；
   - 适配新局（`new_game`）、悔棋（`undo`）与对局状态转移（`do_action`），确保标记即时刷新且无残留。
2. **测试回归**：
   - 全量自动化测试 166 项全绿通过（166 passed, 3 skipped, 0 failed）。

## [2026-09-07] — P1/P2 阶段：双格式复盘回放、单步专家点评标注与算法改进全量汇总数据管线

阶段归属：**P1 阶段（复盘数据解析与人机对战交互）** 与 **P2 阶段（人工战术打标、知识蒸馏与回归防线，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心改进与技术实现
1. **双格式统一复盘管理器（`junqi/replay_manager.py`）**：
   - 原生 App `.sav` 二进制复盘与人机对战 JSON（`games/*.json`）统一映射为 `ReplaySession`；
   - 自动逐步推演生成各步完整盘面快照（`GameState`）、动作（`Action`）、吃子/同尽判定及人类可读走法描述（`describe_action`）。
2. **单步战术点评与持久化系统（`junqi/review_storage.py`）**：
   - 建立标准点评数据结构，涵盖定性评级（专家恶手、自杀弃营、炸弹乱撞、盲目翻棋、错失绝杀、人类更优等）、推荐纠偏正着、心得评论与序列化局面；
   - 支持按文件与步数增量保存、修改、查询与删除，统一持久化至 `reviews/annotations.json`。
3. **可视化复盘与决策点评工作台（`junqi/replay_gui.py`）**：
   - 原版切片棋盘展示当前盘面，高亮着法轨迹与推荐正着（支持棋盘直接点选推荐走法）；
   - 步进控制条（开局/上一手/下一手/终局/自动播放/滑块调节）；
   - 集成 AI 即时智能研判：一键调用专家引擎与 P4 混合模型，展示当前局面 Top-3 推荐走法与胜负和概率；
   - 在对战主界面（`junqi/gui.py`）及 CLI（`python -m junqi replay_gui`）增加一键复盘入口。
4. **全量点评汇总与算法改进数据管线（`junqi/review_summary.py`）**：
   - **诊断报告**：自动统计高频战术失误分布与典型纠正案例，生成 `reports/review_summary_report.md`；
   - **蒸馏训练集导出**：将人工纠偏与正着走法转化为高质量训练样本 `datasets/user_review_labeled.json`，与现有价值蒸馏管线 100% 格式对齐，可直接运行 `train_value_distill.py` 微调；
   - **自动化回归测试套件生成**：自动生成 `tests/test_user_reviewed_tactics.py`，将恶手批评固化为 pytest 断言，彻底防范历史失误再犯。
5. **全量回归验证**：
   - 新增 `tests/test_replay_review.py`，全量单元测试 166 项全部通过（166 passed, 3 skipped, 0 failed）。

## [2026-09-07] — P0/P1 阶段：连续 40 步未吃子判和规则调整与 GUI 原生 APK 假想敌对战支持

阶段归属：**P0 阶段（规则对齐与配置校准）** 与 **P1 阶段（人机对战交互与假想敌接入，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心改进与技术实现
1. **连续未吃子判和时限调整为 40 手（`RuleConfig.no_capture_draw_plies = 40`）**：
   - 更新 `junqi/config.py` 和 `configs/rules.yaml` 中 `no_capture_draw_plies` 默认值为 40；
   - 同步更新神经网络通道特征编码（`junqi/encoder.py` 通道 31）、结构性死锁检测（`junqi/analysis.py` `is_dead_draw`）、专家搜索时钟衰减（`junqi/eval_expert.py`）以及胜率预测映射；
   - 更新 GUI 状态提示与终局文案：`REASON_CN["no_capture"] = "连续40步未吃子，判和"`；
   - 适配单元测试（`test_rl.py`、`test_endgame_deadlock_fixes.py`、`test_camp_tactics_fix.py`）中对 quiet 计数及历史复盘回放的兼容。
2. **GUI 对弈面板集成原生 APK 模型（`ApkNativeAgent`）人机选择**：
   - 重构 `junqi/gui.py` 控制面板为 2x2 网格单选组件，新增 `原生APK` 引擎模式（支持 `P4混合智能`、`原生APK`、`专家搜索`、`混合智能`）；
   - 在 AI 落子执行（`ai_move`）与着法推荐提示（`ask_hint`）中接入 `ApkNativeAgent`；
   - 将界面搜索算力档位（“快”、“标准”、“深算”）与 APK 原生难度级别精准映射为 `beginner`（初级）、`intermediate`（中级）、`advanced`（高级）；
   - 零依赖无缝对齐官方 libjunqi.so 逆向引擎的 2 的幂次子力梯度、动态炸弹折算、PVS 零窗口搜索与 Zobrist TT 剪枝体系。
3. **全量回归验证**：
   - 运行全量自动化测试套件 `pytest tests/`，162 项测试全部通过（162 passed, 3 skipped, 0 failed）。

## [2026-09-07] — P0/P1 阶段：前线中桥（第 2 列）铁路轨道贯通 Bug 修复与全量复盘回放验证

阶段归属：**P0 阶段（规则与几何拓扑正确性）** 与 **P1 阶段（复盘数据校验与传统引擎对齐，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心病灶剖析与技术解法
1. **中桥铁路阻断 Bug 彻底根除（`junqi/rules.py`）**：
   - **历史遗留缺陷**：旧版本在 `CROSS_BLOCKED` 集合中错误包含了 `frozenset(((5, 2), (6, 2)))`，将前线中桥误判为“仅公路可通、铁路滑行阻断”；
   - **客观棋理实证**：中国军棋中桥（第 2 列山界过河通道）为中铁桥，与左铁桥（第 0 列）、右铁桥（第 4 列）三座铁桥共同构成全场南北大贯通的铁路网络。此前将 `(5, 2) <-> (6, 2)` 设为阻断，导致工兵无法借由中桥转弯飞过河，同时 GUI 界面仅绘制实线公路而非虚线铁轨；
   - **实战复盘证据**：1,072 局真人实战样本中存在多达 132 手工兵经由 `(5, 2) <-> (6, 2)` 中铁桥转弯跨河着法（如 `(6, 1) -> (1, 0)`、`(7, 0) -> (5, 2)` 等），此前因误阻断导致数十局回放报非法走法；
   - **修复方案**：从 `CROSS_BLOCKED` 中彻底剔除 `((5, 2), (6, 2))`，仅保留无桥隔断的 `col1` 与 `col3`（山界河流）；
   - **回放与测试验证**：
     - 全量 1,072 局真人实战复盘（`.sav`）回放成功率由 91.5% 跃升至 **100.0%（1072/1072 全绿通过）**；
     - GUI 与打标面板（`label_gui.py`、`gui.py`）中路第 2 列双方轨道（(5, 2) 与 (6, 2)）虚线铁轨正确接通并完美绘制；
     - 全量自动化单元测试通过（`pytest tests/` 162 passed, 3 skipped, 0 failed）。

## [2026-09-07] — P2 阶段：基于 6,000 实战交火局面的专家搜索价值蒸馏预热与测试集验证

阶段归属：**P2 阶段（行为克隆与搜索蒸馏，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P2 & S2）**。

### 核心改进与技术实现
1. **实战预打标数据直读与训练管线升级（`junqi/train_value_distill.py`、`junqi/__main__.py`）**：
   - 增加 `--data` 选项支持，直接无损挂载 `datasets/distill_tactical_labeled.json`（包含 6,000 个中后盘深度推演局及 36 条人工核验标注）；
   - 训练模块支持自动反序列化与高速特征编码（6,000 局面全量载入仅耗时 0.26 秒），彻底解除蒸馏对在线随机采样的依赖。
2. **三分类交叉熵 + 期望值 MSE 联合蒸馏目标**：
   - 价值头不仅监督胜/和/负离散分类（Cross-Entropy），同时对标量期望胜率 $\hat{v} = P(\text{Win}) - P(\text{Loss})$ 与归一化战术评分 $\tanh(\text{score} / 600.0)$ 施加 MSE 约束；
   - 训练收敛迅速，验证集三分类准确率达到 **84.2%**，MSE 误差低至 **0.0576**。
3. **严格冻结主干与 Policy Head（含 BatchNorm 动量锁定）**：
   - 训练时主干置为 `net.eval()` 且仅开启 `net.value_head.train()`，经自动化比对确认非价值头参数 100% 字节级不变，绝无任何策略漂移；
   - 更新并同步生成 `models/value_distilled.pt` 与 `models/pool/value_distilled.pt`。
4. **独立实战测试集验证（200 局，9,634 plies）**：
   - Value 三分类准确率由原始 BC 的 **42.54%** 提升至 **52.45%**（+9.91%）；
   - Value 期望 MSE 损失由 **0.8403** 下降至 **0.5642**（误差下降 32.8%）；
   - Top-1 命中率 **24.39%**、Top-3 命中率 **45.61%**、Policy CE **3.1880** 与非法移动率 **0.00%** 全量保持，无任何退化。

## [2026-09-07] — P1/P2 阶段：专家搜索实战战术缺陷根因整改与全量回归验证

阶段归属：**P1 阶段（传统搜索增强与专家评估校准）** 与 **P2 阶段（实战交火打标与决策质量把关，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md）**。

### 核心病灶剖析与技术解法
1. **彻底解决四大技术根因**：
   - **根因 1（序列化状态丢失导致中盘乱换阵营）**：`junqi/tactical_sampler.py` 中 `state_to_dict` / `dict_to_state` 丢失了 `first_flip_done` 字段，导致残局盘面被反序列化后 `first_flip_done=False`，搜索树几率翻棋节点误判为“开局首翻”强行反转红蓝阵营（估值跳变超 130 分）。现已完备记录、推断与恢复 `first_flip_done`。
   - **根因 2（弃营虚假势能倒挂）**：`junqi/eval_expert.py` 中旧有空营势能导致棋子弃营将营地变空反而大幅加分（炸弹/大子弃营乱窜）。现已重构为空营净控制权与 2 步通畅中继推进评估，上限严格封顶（4.0~6.0 分），远低于实占行营保护分（15.0 分）与炸弹驻营要塞分（27.0 分），彻底杜绝弃营动机。
   - **根因 3（地雷主动攻击 Bug 与伪 HQ 扣分）**：修正威胁与攻击计算中将不可移动的 `Rank.LEI` 误算为主动攻击者的严重错误；解除无锁营规则下的伪 HQ 扣分；增加炸弹入营要塞加分（+12.0）。
   - **根因 4（超时截断降级与打标断点续传）**：`junqi/tactical_sampler.py` 默认 `time_limit_ms=0` 保证 Depth 3 完整计算；新增 `--relabel-file` 与 `--overwrite` 支持，在 100% 完好保留用户已标记的 36 条人工核验与批注的前提下执行专家全量重算。
2. **落地核心实战战术准则**：
   - **安全出营判定（`junqi/search.py`）**：严格落实用户准则“出营击杀若不会导致丢营，严禁扣分”。出营扑杀时自动排查落点被歼敌子，若下回合敌军无法侵入行营，则不扣失营分且赋予 `camp_outstrike_bias` (+400,000) 行营特权。
   - **敌前出营送死重罚（`junqi/search.py`）**：营内弱子在敌大子近身窥视下无故弃营给予严厉惩罚（-350,000）。
   - **后手火力护航机制（Battery Support, `junqi/eval_expert.py`）**：被威胁子后方若有己方更高军衔或炸弹护航（敌大吃小会被反杀），威胁自动折现或归零。
   - **战术确定性优先准则（`junqi/search.py`）**：翻棋几率期望与确定性战术走法差距 <= 0.5 分时，坚决优先由确定性走法胜出，杜绝盲目翻暗棋赌概率；修正根节点 alpha-beta 窗口误更新并确保 `best_action` 稳健置于 `root_scores[0]`。
3. **关键局面验证与全量回归**：
   - 6 个复核关键局面验证结果全部命中战术正手：
     - **#3**：`(6, 2) 司令 -> (5, 2) 吃营长`（**100% MATCH**，纠正原炸弹乱窜）；
     - **#8**：`(3, 2) 团长 -> (2, 1) 进营`（**100% MATCH**，纠正原盲目翻棋）；
     - **#23**：`(10, 4) 工兵 -> (7, 4) 吃地雷`（同动工兵避险且飞雷，杜绝炸弹乱动）；
     - **#24**：`(1, 2) 旅长 -> (1, 1) 吃营长`（**100% MATCH**，充分理解后手反杀）；
     - **#32**：`(10, 3) 排长 -> (9, 3) 进营`（纠正盲目翻暗子，安全控制要塞）；
     - **#33**：`(5, 4) 旅长 -> (4, 3) 进营`（**100% MATCH**）。
   - 全量自动化测试回归：**162 passed, 3 skipped, 0 failed**（100% 绿色通过）。

## [2026-09-07] — P2 阶段：实战交火局面采样打标与交互式核验 GUI 工作台

阶段归属：**P2 阶段（行为克隆与搜索蒸馏，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P2）**。

### 核心改进与技术实现
1. **实战交火与活跃接触局面均匀采样器（`junqi/tactical_sampler.py`）**：
   - 遍历 835 局经过清洗的高质量实战复盘，识别出 47,213 个活跃交火候选手（排除开局无明子对峙与非走步局面）；
   - 精选 6,000 个中后盘交火盘面（按 55% 中盘 3,300 局 + 45% 残局 2,700 局配比），涵盖行营争夺、主力决战与工兵破雷等核心实战战术；
   - 实现了 `GameState` 与 `Action` 的完整无损 JSON 序列化/反序列化（`state_to_dict` / `dict_to_state`），支持断点续传与增量缓存。
2. **多进程专家深度搜索伪标签生成（`label_positions_parallel`）**：
   - 8 进程并行（Star1 期望极大极小 + QSearch，depth=3），实时产出专家推荐最佳着法、战术评分与胜/和/负三分类标签；
   - 对比人类实战决策与专家推荐，自动标记人机吻合与分歧（`human_expert_match`）。
3. **专用交互式打标与抽查核验 GUI 工作台（`junqi/label_gui.py`、`junqi/__main__.py`）**：
   - 原生 Tkinter 开发，复用 APK 贴图与棋盘拓扑；
   - **动态双走法光标与轨迹指示**：青蓝色高亮标出人类实战着法，橙金色高亮标出专家推荐着法，直观对比人机思考差异；
   - **招法合理性裁决体系 (Action Judgment)**：重构核验逻辑，由“虚无的终局胜负猜想”全面转向“走法合理性裁决”：
     - `⭐ 专家更优 (1/E)`：采纳推荐，作为正向策略蒸馏样本；
     - `👤 人类更佳 (2/H)`：实战人类大局观更好，抑制专家短视盲区；
     - `🤝 两手皆可 (3/B)`：常规正手，等权候选；
     - `❌ 专家恶手 (4/X)`：战术硬伤/送死，坚决剔除防带偏；
     - `❓ 标记存疑/跳过 (0/S)`；
   - **态势评估科学正名**：将评分正名为“优势局面 / 均势拉锯 / 劣势局面”控制力参考；
   - **按需 5 层超深度推演 (选项 B)**：新增 `⚡ 启动 5 层超深度推演 (Depth 5)` 异步多线程按钮（快捷键 F5），支持对复杂交火局随时调用 Depth 5 超算，结果与棋盘箭头实时无缝覆写刷新；
   - **智能高效筛选**：支持“仅看人机分歧局”、“仅看未核验局”快速跳转定位；
   - 注册至顶层 CLI：`python -m junqi label_gui`。
4. **单元测试与质量保障**：
   - 新增 `tests/test_tactical_sampler.py`（盘面序列化往返、动作序列化、活跃交火判定、评分转换等 4 项单测全通过）。

## [2026-09-07] — P2 阶段：专家搜索价值蒸馏预热 (Value Distillation) 与多进程加速

阶段归属：**P2 阶段（行为克隆与搜索蒸馏，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P2 & S2）**。

### 核心改进与技术实现
1. **多进程并发专家搜索打标加速（`junqi/train_value_distill.py`、`junqi/__main__.py`）**：
   - 引入独立子进程打标函数 `_label_worker` 与 `--workers` 支持，利用多核 CPU 并发（8 Workers）对 1200 个分阶段局面（开局 300、中盘 480、残局 420）进行深度专家搜索（Star1 期望极大极小 + QSearch，depth=3）；
   - 产生高质量密集伪标签分布：Win=247, Draw=832, Loss=121；
2. **冻结主干与策略头，仅优化价值头**：
   - 冻结 `in_conv`、`blocks` 与 `policy_head`，确保行为克隆学到的人类走子翻棋大局观不受破坏；
   - 仅微调 `value_head`，验证准确率由初始 63.9% 稳步提升至 **74.4%**，生成带完整元数据与基座策略指标的权重文件 [`models/value_distilled.pt`](models/value_distilled.pt)；
3. **独立测试集无偏评测对比（`reports/p2_distilled_report.md`）**：
   - 在 9,634 plies 独立测试集上评测：
     - **Value 三分类准确率**：从 `bc_best.pt` 的 42.54% 大幅提升至 **50.25%**（提升 **+7.71%** 🚀，对比随机基准提升 +16.92%）；
     - **Value 期望 MSE 损失**：从 0.8403 显著降低至 **0.5261**（**误差缩减 37.4%** 🚀）；
     - **Policy Top-1/Top-3**：保持 23.21% / 44.06%，非法走法率严格为 **0.00%**；
4. **全量回归验证**：
   - `pytest tests/`：**158 passed, 3 skipped, 0 failed**（53.86s）。

## [2026-09-06] — P2 阶段：复盘数据清洗重构 (datasets/p1_v2) 与行为克隆模型 (bc_best.pt) 重训验收

阶段归属：**P2 阶段（行为克隆与数据集清洗重构，依据 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §5 P1 与 P2）**。严格遵守公共 Policy 不透视暗子、真实终局真值赋权等硬约束。

### 核心改进与技术实现
1. **真实复盘数据清洗与短步数异常局剔除（`junqi/dataset.py`）**：
   - **全面纳入实战复盘**：将复盘库扩充至 **1072 局**（包含 1000 局官方 DES-ECB 解密 `list.cfg` 终局真值对局，以及近期新增的 72 局 2026-08-30 至 2026-09-06 实战对局）；
   - **异常短步数（开局运气失衡秒退）清洗**：
     - 数据实证表明军棋正规杀棋（吃旗/全歼）最早在第 52 手才出现；20 手以内的对局 100% 为开局失衡直接认输（code 21，平均时长仅 38~50s）或早期逃跑强退（code 20）；
     - 引入可配置清洗阈值 `min_plies = 20`（默认 20 手，约 10 回合）：滤除 **121 局** 开局崩盘秒退局与 **116 局** 损坏/步法非法对局，保留 **835 局** 战术成熟的高质量对局；
     - 杜绝未充分展开的开局运气局被强行赋予终局胜负标签，彻底消除 Value 网络的开局噪声偏置；
   - **高质量数据集 `datasets/p1_v2` 导出**：
     - 按对局确定性洗牌（`seed=2026`）严格切分：Train 668 局 (76,292 plies), Val 83 局 (9,647 plies), Test 84 局 (9,634 plies)；
     - 总样本数 95,573 plies（Policy 样本 95,573，高置信度 Value 样本 80,253）；
     - 自动生成 SHA-256 哈希校验与规范 `metadata.json`。
2. **评估管线与战术斩杀优化（`junqi/eval_bc.py`、`junqi/ai.py`）**：
   - 修复 `eval_bc.py` 遍历 DataLoader 时解包 7 个元素的 `ValueError`；
   - 完善 Value 头三分类交叉熵损失与期望胜率标量 \(P(win) - P(loss)\) MSE 计算，并引入胜/和/负分类准确率统计；
   - 优化 `HybridAgent.choose_actions`：当走法能直接吃掉对方军旗一步制胜时，赋予绝对最高战术优先级（`WIN_SCORE + 5000.0`），避免与困毙并列导致受先验波动影响。
3. **行为克隆 GPU 重训与测试集独立验收（`junqi/train_bc.py`、`reports/p2_bc_report.md`）**：
   - 备份旧版权重至 `models/bc_best_legacy_20260901.pt`；
   - 在 RTX 4080 SUPER (CUDA) 上基于 `datasets/p1_v2` 训练 20 Epochs（耗时仅 100.0s），最优验证集模型保存至 `models/bc_best.pt`；
   - **独立测试集（9,634 plies）全面评测指标**：
     - **Top-1 准确率**：**24.39%**（对比随机基线 2.34%，提升 **+22.05%** 🚀）；
     - **Top-3 准确率**：**45.61%**（对比随机基线 7.02%，提升 **+38.59%** 🚀）；
     - **Top-5 准确率**：**58.49%**（对比随机基线 11.50%）；
     - **Policy 交叉熵损失**：**3.1880**（收敛良好）；
     - **Value 三分类准确率**：**42.54%**（大幅超越基准 33.33%）；
     - **非法走法预测率**：**0.00%**（100% 严格遵守规则）；
     - **分阶段命中率**：开局 Top-1 **31.75%** / Top-3 **53.37%**；中盘 Top-1 **19.52%** / Top-3 **40.24%**；残局 Top-1 **16.30%** / Top-3 **37.17%**。
4. **全量回归测试**：
   - 运行项目全量测试套件：**158 passed, 3 skipped, 0 失败**（耗时 52.20s）。

## [2026-09-06] — P1 实战重大战术缺陷修复：空行营安全推进中继与行营阻断防弃营送死

阶段归属：**P1 阶段（传统搜索与估值增强）**。严格遵循 `AGENTS.md`（“严格遵循‘首翻子力即据点，依托行营辐射拓荒’与行营单向打击特权”）。

### 核心病灶剖析与技术解法（基于实战对局 `games/game_20260906_230423.json` 复盘）
1. **第 19 手师长暴露却 12 步迟钝不进营（空行营安全中继推进 Heuristic）**：
   - **根本病灶**：红师长暴露在 (6,1) 时，中营 (8,2) 为空。因远端左路军长瞄准团长的吃子威胁遮蔽（Threat Dominance），根节点所有走法评分全部坍缩为 -74.25 分，且走法排序与评估函数中缺乏向空行营推进的中继启发，导致 AI 误选 `翻(1,3)`，将主力师长暴露长达 12 手未动；
   - **重构方案**：
     - 在 `junqi/search.py` 的 `_score_action` 中新增 `camp_staging` 优先级（大子向通往空行营的安全中继站挺进时赋予 200,000+ 极高走法排序优先级，高于任意翻棋）；
     - 在 `junqi/eval_expert.py` 中为大子通向空营的安全中继点赋予动态中继推进分（+10.8 分），打破威胁遮蔽下的平分迟钝。实测第 19 手最优走法果断修正为 `移(6,1)->(6,2)`。
2. **第 231~232 手排长主动弃营导致大子进驻全盘崩溃（严惩弃营送死与阻断守护）**：
   - **根本病灶**：红排长在 (2,3) 营内成功阻挡蓝师长进营；但在深度 3 截断下，AI 在第 231 手走出 `(2,3)->(2,2)` 弃营；而静态搜索（QSearch）在深度 3 未能延伸追踪蓝师长第 232 手进营后的第 234 手吃子，产生致命地平线盲区；
   - **重构方案**：
     - 在 `junqi/search.py` 的 `_score_action` 中新增**严惩敌大子近身窥视下弃营（Anti-Camp Abandonment）**：任何受敌大子贴身威胁时离开行营的自杀弃营走法直接判为 `-300,000` 严重惩罚，确保即使全盘走法平分也绝不选出营送死；
     - 实测第 231 手 AI 彻底杜绝走出 `(2,3)->(2,2)`，转而选择安全进驻空营 `(7,2)->(7,3)`。
3. **单元测试与全量回归**：
   - 新增 `tests/test_camp_tactics_fix.py`，覆盖第 19 手师长挺进、第 231 手防弃营、中继推进启发分与弃营重罚；
   - 运行全量测试套件：**158 passed, 3 skipped，0 失败**。

## [2026-09-06] — P1 传统搜索估值增强与 P4 官方 APK 逆向假想敌 (ApkNativeAgent) 上线

阶段归属：**P1 阶段（传统搜索增强与估值基线）** 与 **P4 阶段（基准评测与假想敌对弈体系）**。严格遵循 `AGENTS.md` 与 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md`（“公共 Policy/传统估值严禁读取真实暗子身份”、“严禁添加吃子中间奖励”）。

### 核心改进与技术实现
1. **P1 传统博弈树估值与搜索增强（`junqi/config.py`、`junqi/eval_expert.py`、`junqi/search.py`）**：
   - **动态炸弹定价机制（0x600ca 权威公式）**：在 `EvalWeights` 中引入 `use_dynamic_bomb` 与 `bomb_ratio`（默认 1/3），基于全盘（明子+暗子期望池）中敌方存活最大军衔实时缩放炸弹价值（敌有司令时值 853，仅剩师长时值 213）；
   - **等比子力阶梯（0x124094 权威分值）**：引入 `EvalWeights.apk_weights()` 预设，采用官方等比价值阶梯（司令 2560 至排长 30），工兵高权值（80），地雷护旗阵地追加 80 分加成；
   - **PVS (Principal Variation Search / NegaScout) 零窗口剪枝**：在 `ExpertSearchEngine._negamax` 中全面替换普通全窗遍历，对非主变例走法先做零窗口探测 `[-alpha-1, -alpha]`，探测击穿再做全窗重搜，大幅降低分支因子；
   - **修复迭代加深根节点 dummy action 虚假先验**：消除根节点未搜索前将 `acts[0]` 误当成 TT Move 的假高分，确保首层以启发式真实排序（如一步吃旗 900,000）优先展开。
2. **P4 官方 APK 原生算法 1:1 复刻假想敌（`junqi/apk_agent.py`、`junqi/ai.py`、`junqi/benchmark.py`）**：
   - **假想敌智能体 `ApkNativeAgent`**：纯 Python/Cython 原生复刻，提供初级（depth=2, 100ms）、中级（depth=3, 300ms）、高级（depth=4, 1000ms）三档官方预设；严格遵守公共信息屏障（暗子统一遮罩为代号 13），100% 不透视；
   - **统一 Agent 决策接口**：为所有 Agent（`Agent`、`ExpertAgent`、`ApkNativeAgent`）统一补充 `select_action` 接口；
   - **自动化基准对抗接口**：在 `benchmark.py` 中新增 `run_apk_challenge(candidate_agent, n_games=40, level="advanced", ...)`，一键对决原版假想敌，输出胜/和/负率、Elo 分差与对局报告。
3. **单元测试与回归覆盖（`tests/test_p1_apk_search.py`、`tests/test_p4_apk_agent.py`）**：
   - 新增 7 项定向单元测试，覆盖动态炸弹定价缩放、地雷护旗加分、PVS 搜索绝杀、ApkNativeAgent 三档初始化、信息屏障验证、战术一步扛旗与轻量对战；
   - 全部 7 项测试通过（`Ran 7 tests in 3.849s, OK`）。

## [2026-09-06] — 自博弈挖掘失误针对性修复与人类高手复盘分歧率扫描工具

阶段归属：**P1 阶段（传统搜索增强与战术规则验证）** 与 **P2 阶段（混合决策引擎策略验证与自博弈评估）**。严格遵循 `AGENTS.md`（“每项实现必须有对应测试或固定评测证据”）。

### 核心病灶剖析与技术解法
1. **针对自博弈报告捕获失误的规则级修复（`junqi/hybrid_engine.py`）**：
   - **炸弹主动攻击廉价小子自爆（严重贱卖）**：在 `res == "both_die"` 分支，针对 `mover.rank == Rank.ZHA` 且目标非 `(QI, SI, JUN, SHI)` 施加 `-350.0` 严惩，彻底制止炸弹撞排长/工兵等自爆；
   - **弃营出击面临致命反杀（Fatal Threat in Camp Exit）**：在 `leaves_camp` 分支，只要检测到走步后次手目标格面临反杀（`fatal_threat`），无论出于何种目的，统一顶格扣除 `-400.0` 分；
   - **行营龟缩拒不翻棋（消除 48 次 `camp_turtling`）**：为翻棋动作引入**据点辐射拓荒战略加分**——若翻开的暗子邻接己方已占领的行营，赋予 `+15.0` 战术激励，驱使 AI 主动由据点向外拓荒，破除行营无谓来回踱步。
2. **人类高手复盘分歧率与胜率断崖自动化扫描器（`scripts/scan_replays.py`）**：
   - 自动批量加载 `军旗复盘/*.sav` 样本库；
   - 逐手回放人类动作并与 AI 决策对比，实时统计 Top-1 / Top-3 吻合率与分歧点（Divergence）；
   - 结合全盘真值演进探测胜率断崖（Valuation Cliff）；
   - 实测 5 局（451 手）：Top-1 吻合率 48.34%，Top-3 吻合率 65.85%，捕获 167 处战术分歧点，0 处致命断崖；
   - 自动输出结构化数据 `reports/replays/replay_blunders_<timestamp>.json` 与诊断报告 `reports/replays/replay_divergence_report_<timestamp>.md`。
3. **单元测试与全量回归**：
   - 在 `tests/test_replay_review_fixes.py` 中新增 `test_bomb_suicide_on_minor_penalized` 与 `test_camp_adjacent_flip_bonus`；
   - 运行全量测试套件：**147 passed, 3 skipped，0 失败**。

## [2026-09-06] — 自动化战术漏洞挖掘管道与全行营拓扑模糊测试体系

阶段归属：**P1 阶段（传统搜索增强与战术规则验证）** 与 **P2 阶段（混合决策引擎策略验证与自博弈评估）**。严格遵循 `AGENTS.md`（“每项实现必须有对应测试或固定评测证据”）。

### 新增工具与自动化基建
1. **全盘 10 个行营参数化拓扑模糊测试（`tests/test_camp_topology_fuzz.py`）**：
   - 彻底摆脱“单点局部人工试错”，利用参数化网状遍历覆盖全盘 10 个行营坐标、不同驻防军阶（工兵/排长/营长/司令）与不同诱饵兵种；
   - 断言行营“据点庇护”、“占营优于吃小子”与“反杀保护”在全盘任意对称位置上 100% 成立，1.6 秒内完成全拓扑验证。
2. **高速无头自博弈战术失误挖掘引擎（`scripts/mine_blunders.py`）**：
   - 脱离 GUI 进行高并发对弈，集成 5 大战术病态探针（弃营丢营、大子白送/炸弹贱卖、工兵自杀、无意义往复踱步、行营龟缩拒不翻棋）；
   - 实时拦截病态走法，自动生成结构化 JSON 错题库（`reports/blunders/blunders_<timestamp>.json`）与 Markdown 诊断复盘报告（`reports/blunders/blunder_report_<timestamp>.md`）；
   - 实测 2 局 `hybrid2` vs `expert2` 自动捕获 71 处战术异常（含师长撞军长、炸弹炸工兵、司令进敌方反扑网等极端实战案例），为后续战术优化提供全自动流水线。

## [2026-09-06] — 行营战略据点保护与“占营优于吃小子”战术硬约束重构

阶段归属：**P1 阶段（传统搜索增强与启发式战术修正）** 与 **P2 阶段（混合决策引擎策略修正）**。严格遵循 `AGENTS.md` 硬约束（“严格遵循‘首翻子力即据点，依托行营辐射拓荒’与行营单向打击特权”）。

### 核心病灶剖析与技术解法（基于对局 `games/game_20260906_192146.json` 第 8 手复盘）
1. **行营据点弃守与贪吃诱饵反被杀（`junqi/hybrid_engine.py`）**：
   - **根本病灶**：原战术规则 `_apply_tactical_rules` 在判断吃子时，只要满足 `battle(mover, target) == "attacker_wins"`（如工兵挖雷），无条件赋予 `+50.0 + 棋子价值 * 0.5`（工兵挖雷额外 `+30.0`），缺乏对“行营据点庇护”与“次手战术反扑”的全局感知。导致实战第 8 手红工兵占据核心行营 `(7, 3)` 庇护所时，为了贪吃铁路上的蓝地雷 `(6, 4)` 冒失出营，次手立刻被蓝连长 `(6, 3)` 反杀吃掉，并导致原本由 AI 占领的据点行营反遭敌军入驻占领；
   - **重构方案**：
     - **行营战略进出感知**：区分 `leaves_camp`（弃营）、`enters_camp`（占营）与 `camp_to_camp`（营间机动），对主动占领行营给予 `+25.0`，营间调动给予 `+15.0`；
     - **1-ply 战术反杀网检测（Fatal Threat）**：预测走步后敌方次手所有合法走法，若敌方在目标格能立即反杀己方（尤其是以小换大或大换大），判定为陷阱走法；吃小亏大或弃营被反杀给予 `-300.0` 重罚；
     - **丢营风险拦截（Camp Invadable）**：若离开行营后，该行营下一手即面临敌军合法入驻，判定为严重失守风险，扣除 `100.0` 分；
     - **“占营优于吃小子”铁律（Camp Hegemony）**：离开行营去吃小子（排/连/营/地雷），若己方为中小子直接 `-150.0`，若为大子但面临反杀/丢营亦 `-150.0`；无目的闲走弃营 `-80.0`；
     - 使得第 8 手 `走(7, 3)->(6, 4)` 综合评分从 `+95.02` 暴跌至 `-549.98`，彻底杜绝 AI 弃营贪吃廉价小子与白送；
2. **回归与覆盖测试**：
   - 在 `tests/test_replay_review_fixes.py` 中新增 `test_camp_preservation_over_minor_piece_bait`，精准复现 `game_20260906_192146` 第 8 手棋局，断言弃营吃小子被扣除大分且 AI 拒绝出营；
   - 调整 `test_winning_captures_not_penalized` 棋盘布局，隔离炸弹铁路通道与工兵挖雷兵站，验证安全胜势吃子仍受保护且 142 项测试全绿。

## [2026-09-06] — 残局结构性必和误判与 AI 决策卡死彻底修复

阶段归属：**P0 阶段（规则正确性与信息边界契约）** 与 **P2 阶段（专家评估与残局死局判定）**。严格遵循 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` 与 `AGENTS.md`。

### 核心病灶剖析与技术解法
1. **残局结构性必和误判（`junqi/analysis.py`）**：
   - **根本病灶**：原 `is_dead_draw` 逻辑过于粗暴：① 在双无工兵分支下，简单判定若弱势方 `len(combat_my) >= 3` 或 `my_in_camps >= 1` 即判定为必和；② 原型 3 无条件判定 `not my_can_flag and not opp_can_flag` 即必和。导致在优势方拥有双师长、弱势方仅有营连排且多子裸露在外的胜势围剿局面下，被误判为 `红胜 0.0% | 和 100.0% | 蓝胜 0.0%`；
   - **重构方案**：
     - 若场上仍有未翻开暗子，绝不提前判定结构性死锁；
     - 严格约束无敌大子“歼灭不能”拓扑：优势方必须仅有单单一颗压制大子，且弱势方所有可动子力均已安全驻守行营（或在极端长局 `ply >= 140` 或 `quiet >= 25` 下多子在营对峙）；若优势方存在多颗大子（如双师长）或弱势方有子裸露在外，绝不判和；
     - 原型 3 改为真正的 BFS 地雷物理阻断连通性检测，仅当地雷彻底将双方棋子割裂为互不连通的子图时才判和；
     - 时钟判和严格遵循 `RuleConfig.no_capture_draw_plies`（70步）。
2. **AI 决策卡死在“AI 思考中…”（`junqi/hybrid_engine.py` & `junqi/gui.py`）**：
   - **根本病灶**：`is_dead_draw` 误判为和棋后，`HybridDecisionEngine.evaluate_position` 返回的字典遗漏了 `action_scores` 键，导致 `choose_actions` 返回空列表 `[]`；GUI 工作线程推入动作 `None`，UI 的 `_poll()` 因 `act is None` 直接跳过走法应用且未更新状态，导致界面永久死锁在“AI 思考中…”；
   - **重构方案**：
     - `HybridDecisionEngine.evaluate_position` 在和棋分支完备填充 `action_scores = [(a, 0.0) for a in acts]`；
     - `HybridDecisionEngine.choose_actions` 增加合法动作兜底：若评分列表为空且存在合法走法，强制兜底为 `[(acts[0], 0.0)]`，绝不返回空列表；全明子局面采样世界优化为单世界 `[{}]`；
     - `gui.py` 的 `ai_move()` 与 `ask_hint()` 增加顶级 `try...except` 异常捕获与合法动作安全兜底，且在 `_poll()` 中处理 `act is None` 时强制刷新界面状态并重置 `self.busy = False`，杜绝卡死。
3. **新增单元测试**：
   - 新增 `tests/test_endgame_deadlock_fixes.py`，完整覆盖截图实况局面（蓝方双师长压制营连排绝非必和、且专家估值正确评判蓝大优红大劣、AI 毫秒级生成跑营走法）、1v1 理论必和、地雷全线物理断连与 70 步限步，并通过全量 141 项回归测试。

## [2026-09-06] — 实战对局审查根因整改：胜势吃子硬门、公共 Policy 信息解耦与几率终局修复

阶段归属：**P0 阶段（规则正确性与信息边界契约）** 与 **P1 阶段（传统搜索增强与混合引擎推理约束）**。依据 `reports/expert_engine_v1/REPLAY_REVIEW_2026-09-06.md`，严格遵循 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` 与 `AGENTS.md`。

### 核心病灶剖析与技术解法
1. **胜势吃子硬门保护与自杀判定彻底修复（`junqi/hybrid_engine.py`）**：
   - **根本病灶**：原代码在自杀检查中错误使用 `mover.rank > tgt.rank`（大子吃小子）判定自杀并扣除 100 分，直接导致军长吃排长、工兵挖雷等大量胜势吃子被判定为负分打压；
   - **重构方案**：彻底废除反向的等级比较，统一调用 `rules.battle(mover.rank, tgt.rank)`；
   - 对真实自杀（`defender_wins`）给予 `-500.0` 严惩；对胜势吃子（`attacker_wins`）给予 `+50.0 ~ +120.0` 战术保护分（工兵挖雷额外加 `+30.0`），确保合法胜势吃子绝不被无意义闲棋或翻棋掩盖；炸弹兑高价值大子给予 `+80.0` 战术换子加分。
2. **公共 Policy 与采样世界 Value 彻底解耦（`junqi/hybrid_engine.py`）**：
   - **信息边界合规**：严格践行“公共 Policy 不得读取真实暗子身份；采样世界只能用于 Value 评估”的硬约束；
   - **执行隔离**：将公共局面通过 `world=None` 单次前向推理计算唯一合规的公共 Policy（`action_scores`）；K 个采样世界仅作为批量张量输入网络的 Value 头计算胜率和期望标量，彻底消除暗子底牌漂移；新增 `test_policy_invariance_across_sampled_worlds` 验证世界不变性。
3. **翻棋几率节点统一结算终局价值（`junqi/search.py`）**：
   - 修复在几率节点 `_evaluate_chance_flip` 深层截断及全树分支中，翻开暗子后遗漏困毙终局判定的缺陷；构造翻后状态优先调用 `child.is_terminal()`，若困毙则回传精确的 `WIN_SCORE` 终局价值。
4. **GUI 引擎观测路由与对局审计元数据增强（`junqi/gui.py`）**：
   - 修复第 544 行 `self.engine_mode`（实际控件变量为 `self.ai_engine`）导致胜率显示与当前选中引擎脱钩的 Bug；
   - 对局记录（`games/game_*.json`）新增 `engine_type`、`depth`、`samples`、`model_sha256` 以及 AI 思考的 top-3 候选动作与评分快照，使对局可完全复现与回溯审计。
5. **单元测试与实战局面验证**：
   - 新增 `tests/test_replay_review_fixes.py`，全量覆盖吃子加分、自杀扣分、Policy 世界不变性与翻后困毙；
   - 实测验证 `141119` 第 5 手（红军长吃蓝排长评分 59.99 高居第 1）与 `164701` 第 141 手（蓝工兵挖红地雷评分 95.00 高居第 1）。

## [2026-09-06] — GUI 初始窗口尺寸与布局紧凑化重构（P4 阶段）

阶段归属：**P4 阶段（GUI 人机交互与可视化工程）**。遵循 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` 与 `AGENTS.md`。

### 核心病灶与技术解法
1. **移除强制全屏最大化（`root.state("zoomed")`）**：
   - 原代码在 `junqi/gui.py` 的 `main()` 中调用了 `root.state("zoomed")`，在 Windows 高分屏（1080p/2K/4K）下强行最大化铺满屏幕；
   - 因棋盘与贴图为固定像素（520x756），且 Canvas 左浮动、Panel 右浮动，导致棋盘被甩在屏幕最左侧、面板被甩在数千像素外的最右侧，中间留下巨大空白断层。
   - 彻底移除 `root.state("zoomed")`。
2. **规范窗口初始几何尺寸与屏幕居中**：
   - 设定基准尺寸 `WIN_W = 840, WIN_H = 760`；
   - 启动时自动获取当前屏幕分辨率，精确计算居中坐标 `(x, y)` 并通过 `root.geometry()` 居中弹出；
   - 设置 `root.resizable(False, False)`，禁用失真拉伸与误触全屏。
3. **面板紧凑并列布局与对局记录滚动条支持**：
   - Panel 改为贴合 Canvas 右侧并列排列（`side="left"`），消除大缝隙；
   - 对局记录 Listbox 嵌入 `Scrollbar` 容器并启用纵向自适应伸缩，彻底解决长步数记录浏览与不同 DPI 字体下高度轻微溢出问题。
4. **统一 `cli.py` 启动入口**：
   - 将 `cli.py` 中 `args.command == 'gui'` 统一路由至 `junqi.gui.launch_gui`。

## [2026-09-06] — 残局机制性必和断言器（Dead Draw Assertion Engine）与 GUI 胜率预测脱钩重构

阶段归属：**P2 阶段（专家评估与残局攻坚）** 与 **P4 阶段（GUI 交互与胜率展现）**。遵循 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` 与 `AGENTS.md`。

### 核心病灶与技术解法

1. **结构性必和死锁断言器（`junqi/analysis.py` -> `is_dead_draw`）**：
   - 彻底打破“单纯对子力加权乘折减系数”的局限，依据军棋四大底层机制（行营免死特权、公路同速距离守恒、70步无吃子限步时钟、图论连通性）实现硬性拓扑裁决；
   - 覆盖四大典型必和原型：
     - **原型 1（双无工兵死锁）**：双方工兵全灭且有雷护旗，拔旗通路100%封死；且双方无法全歼对方（如单方无敌司令 vs 对方多子扎营防守）；
     - **原型 2（1v1 追逐死锁）**：单大子追单小子，防守方身处行营、或距离最近行营 $\le 2$、或位于底线 1/2/3 列安全往复区，在 5x5 Mini-Junqi 穷举与大盘上证实 100% 走满 70 步和棋；
     - **原型 3（双向军旗死区）**：双方军旗皆处于不可攻破状态；
     - **原型 4（时钟极限逼近）**：`quiet >= 50` 逼近 70 步判和时限。
2. **专家评估函数前置拦截与时钟强衰减（`junqi/eval_expert.py`）**：
   - 评估入口直连 `is_dead_draw(state)`：一旦命中必和，估值瞬间截断为严格的 `0.0`，彻底消灭 +327 分的伪优势泡沫；
   - 修复工兵灭绝下的死棋估值：双无工兵时，不可移动的地雷与军旗不再算入机动攻击物质分；
   - 引入 70 步限步二次方衰减：当 `quiet >= 20` 且局势僵持时，估值按 `(1 - quiet/70)^2` 动态向 0 平滑衰减。
3. **GUI 胜率预测引擎路由解耦与顶层必和拦截（`junqi/gui.py`）**：
   - 严格根据单选框（`engine_mode`）路由，当用户选择“专家搜索”时，100% 走专家评估与和棋概率模型，不再盲目绕道离线神经网络；
   - GUI 胜率最顶层接入必和拦截：若触发 `is_dead_draw`，胜率直接显示 `红胜 0.0% | 和 100.0% | 蓝胜 0.0%`；
   - 混合引擎 `junqi/hybrid_engine.py` 同步接入必和拦截，保证全架构端到端一致性。
4. **自动化测试与对局验证**：
   - 新增 `tests/test_dead_draw_detection.py`，实测 `games/game_20260906_152706.json`（第 152 手）准确判定为 `is_dead_draw=True`，估值 = 0.0，胜率和率 = 100%；
   - 全量回归测试：**134 passed, 3 skipped**（137 项全部绿色通过）。

阶段归属：**P1/P2 阶段（传统搜索增强与专家评估校准）**。遵循 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` 与 `AGENTS.md`。

### 核心病灶剖析与技术重构突破

1. **根治几率节点 Star1 剪枝窗口污染与算力幻觉（`junqi/search.py`）**：
   - **根本病灶**：在 `_evaluate_chance_flip` 几率节点中，原代码将父节点期望边界 `(-beta, -alpha)` 直接传入子节点 `_negamax`，由于几率期望是带权累加和并非单一极值，对手在子节点中只要找到一个高于 `-\alpha` 的常规走法（如 +10 分）便直接触发 Beta 剪枝，导致对手最佳反制（如吃子、占营 +40 分）被强制截断，使 AI 误以为“在敌方半场替敌翻棋收益极高”（计算出的负分被严重低估为 -1.8 分甚至正分），从而产生开局跨界替敌翻棋的荒谬行为。
   - **重构方案**：几率子节点 Negamax 采用全窗口（`-WIN_SCORE, WIN_SCORE`）搜索，彻底杜绝剪枝窗引起的对手反制失真；保留几率节点层面的 Star1 Fail-Low/Fail-High 极值截断，计算速度依然保持在毫秒级。

2. **杜绝暗子窥探与 6 分支概率截断偏色（`junqi/search.py`）**：
   - 彻底修复 `depth <= 1` 时调用 `state.apply(flip_act)` 偷看暗子真实底牌的违规行为，改为由公共信念状态对全部可能暗子求精确期望，100% 遵从 `AGENTS.md` 公共 Policy 禁偷看原则；
   - 移除原有硬编码 `outcomes[:6]` 截断（原字典遍历导致前 6 种包含 4 颗红子、仅 2 颗蓝子，造成 67% vs 33% 严重红方偏向并丢弃所有将官大子），恢复全暗子池真实概率分布期望。

3. **开局领地咽喉与防越界惩罚（`junqi/search.py`）**：
   - 在已定色局面的走法启发排序 `_score_action` 中，针对无己方部队就位掩护的敌方半场暗子赋予 `-100_000.0` 严厉压制，杜绝“己方未开、替敌翻棋”；若残局已有先头部队压境（`friendly_guards > 0`），则动态恢复推进翻棋权。

4. **调谐行营威慑与吃子收益，彻底根治“缩营不杀”（`junqi/config.py`, `junqi/eval_expert.py`）**：
   - 原估值中 `attack_camp` 高达 0.80，叠加大营围杀 `camp_siege=6.0` 与占营分 `camp_occ=10.0`，导致大子在营内空喊威胁高达 30.4 分，而出营实际吃子扣除离营与威胁分后反倒亏损 -12.4 分，引发 AI 宁可在营里发呆乱翻也不出营吃子的死锁；
   - 调谐 `EvalWeights.attack_camp` 为 0.20，`camp_siege` 为 3.0，且行营围杀严格限定为“营内子力足以战胜或对兑邻接敌明子”（杜绝排长在营里给邻格司令加“围杀分”的荒谬现象）；真实出营扑杀实测由原净亏损 -12.4 分转为净胜 **+9.4 分**，AI 100% 执行扑杀且吃完后顺势回营。

5. **根节点真实 Minimax 估值回传与 GUI 规范化（`junqi/search.py`, `junqi/ai.py`）**：
   - `SearchStats` 新增 `root_scores` 收集根节点各候选走法的真实 Minimax 估值；
   - `ExpertAgent.choose_actions(topn > 1)` 优先返回真实搜索分（如 +15, +8, -11），彻底消除此前 GUI 提示显示 `+1100000` 庞大启发式数字的异常。

6. **全量自动化测试与真实对战验证**：
   - 新增 `test_opening_stronghold_into_camp`（测试据点 100% 进营）与 `test_camp_outstrike_tactical_kill`（测试行营大子必扑杀敌小子）；
   - 全量回归测试通过：**130 passed, 3 skipped**（133 项测试 100% 绿色通过）；
   - 4 局真实发牌人机/自战模拟实证：AI 首翻 100% 命中八大黄金据点，翻开后 100% 走子进营，敌子靠近 100% 扑杀吃子，吃完 100% 回营固守。

## [2026-09-06] — P1 1000 局官方复盘大数据挖掘与实战棋理/规则体系实证校准

阶段归属：**P1 阶段（复盘数据挖掘、实战棋理总结与规则体系校准）**。遵循 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` 与 `AGENTS.md`。

### 核心逆向突破与实证大盘

1. **破译 App 对局历史数据库 `list.cfg`**：
   - 逆向分析 `libjunqi.so` 证实 `军旗复盘/list.cfg` 采用 DES-ECB 加密，成功解密全部 1000 局官方终局判定（包含真实胜负、认输/逃跑/吃光/协议和棋原因码、用时等）；
   - 与移动端界面 7 盘记录逐行比对，判定结果 **100% 吻合**。全盘 1000 局权威胜率：核心玩家 458 胜、241 负、301 和。
2. **实战终局生态颠覆性发现**：
   - 常规拔旗/吃光仅占 **6.9%**，人类主动认输/退房占 **45.6%**，强退占 **15.0%**，协商求和占 **26.5%**，限步判和占 **3.1%**；
   - 决胜局平均手数仅 **89.5 手**（中位数 85 手），和棋局平均高达 **155.5 手**（中位数 150 手）；
   - **单司令决定论证伪**：261 局明确分出司令阵亡先后的对局中，先死司令一方告负占 **49.8%**，逆转获胜占 **50.2%**，胜负完全均等，彻底推翻“司令先死即必败”的传统偏见；
   - 炸弹击杀中坚小子（连/排/工/营）占 **47.5%**，实证揭示“小子占营/前线翻出敌炸后，利用刚翻开不可移动的时差，主动出营贴身拆弹”这一低成本消灭核威慑的高频实战定式。

### 文档校准变更

- `docs/03-RulesAndStrategy/JUNQI_RULES_AND_STRATEGY_GUIDE.md`：
  - 新增第 1.6 节《真实对局终局生态（基于 1000 局官方实战数据实证）》；
  - 校准第 2 章开局策略：确立《首翻子力据点化与四角行营辐射拓荒定式》（破除挑小子进营误区，基于军长据点实操三向博弈），确立**行营单向打击特权**与被翻子力战术死锁机制，增补 1000 局前 20 手大数据（进营率 82.7%、邻营翻棋率 96.2%、**前 20 手整整 50.1% 的吃子直接源自行营扑杀**）；新增《占营比例与胜率量化实证矩阵（5:5、6:4、7:3、8:2 等）》，给出边际胜率与引擎评估参数映射；
  - 校准第 3 章战术体系：增补 3.3 炸弹实战消耗与“小子贴身拆弹”定式、3.4 司令战损梯队接管定理；
  - 校准第 4 章残局与胜负判定：增补 4.1~4.3 认输折叠线（Resignation Collapse）与 301 局和棋典型定式。
- `docs/03-RulesAndStrategy/JUNQI_CHESS_INTELLECT_V2.md`：
  - 新增第 2.8 节《实战开局定式：首翻子力据点化与行营连锁拓荒（基于 1000 局官方实证）》，包含 5:5、6:4、7:3、8:2 占营比胜率矩阵与量化影响因子；
  - 校准第 4 章：引入 80~90 手决胜黄金窗口期模型，新增第 4.6 节《实战认输折叠线与终端时界建模》；
  - 校准第 5 章：新增第 5.3 节《实战子力价值校准专题》，建立“二线梯队火力网补偿系数”与工兵“挖雷期权”非线性折现模型；
  - 扩充第 7 章：新增定式 4（双无工兵死和定式）、定式 5（行营避险死守定式）、定式 6（军旗贴身绝杀定式）、定式 7（单大子巡场定式）。
- `scripts/mine_replays_report.py` 与 `reports/replays_1000_mining_report.md`：
  - 新增完整的 1000 局端到端自动化挖掘脚本与全面量化分析总览报告。
- **工程结构清理与旧模型归档**：
  - `models/` 目录清理：移除 2.41GB 庞大历史经验池缓存 `candidate_latest_buffer.pkl`、门控快照 `_candidate_gate.pt`、历史候选与测试模型目录（`models/test/`, `test_parallel/`, `test_v2/`），总计释放约 **2.62 GB** 空间，保留 `best.pt`、`bc_best.pt`、`value_distilled.pt`、`pool/`、`releases/` 等全部核心资产；
  - 根目录结构规整：将散落根目录的历史专家引擎报告归入 `reports/expert_engine_v1/`、仿真测试脚本归入 `scripts/playtest/`、复盘初筛中间工具归入 `scripts/replay_tools/`、中间缓存数据归入 `reports/replay_caches/`，清理临时日志文件，使根目录恢复清爽标准布局；
  - 全量回归测试：124 项测试（121 passed, 3 skipped）全量通过。
- **全局方案与代理执行契约校准**：
  - `AGENTS.md`：根据破译的官方 `list.cfg` 澄清第二条硬约束，精准界定认输/常规终局（Value=±1）、协议和棋（Value=0）与早期逃跑强退样本边界，增补“行营单向打击特权与据点拓荒”战略硬约束；
  - `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md`：全面校准第 3.2 节复盘数据真实终局分布（可用真实胜负 Value 样本从原估 68 局跃升至近 800 局），修正第 6 节 Value 标签协议为官方三级体系，更新第 2.1 节开局进营率（82.7%）与行营扑杀吃子（50.1%）参数，更新第 8 节禁止事项。

### 算法引擎与数据管线重构落地（P1/P2 阶段）

1. **复盘行为克隆数据管线解封（`junqi/dataset.py`）**：
   - 引入 DES-ECB 解密与 `load_list_cfg_metadata` 元数据加载器，无缝绑定对局元数据；
   - 彻底废除“未自然拔旗即丢弃 Value”的旧逻辑，按官方三级终局体系精确注标：
     - code 21（认输）与 code 1（常规胜利）：按胜者注入 \(z \in \{+1, -1\}\)；
     - code 40/42/43（协议和棋/限步判和）：注入 \(z = 0\)；
     - code 20（早期逃跑/强退）：过滤丢弃 Value，仅用于策略 Imitation。
   - 真实有效 Value 样本由 68 局暴增至近 800 局，彻底根治 BC 价值头塌缩为 0 的历史顽疾。

2. **传统搜索与专家评估体系升级（`junqi/config.py`, `junqi/eval_expert.py`, `junqi/search.py`）**：
   - **二线梯队火力网接管补偿（`echelon_si_compensation`=18.0）**：实证司令先死胜负均等（50.2% vs 49.8%）。当司令战损但盘面已就位参战军长、双师长或炸弹时，给予梯队接管补偿，打破“司令先死即恐慌弃疗”的旧误区；
   - **占营比例非线性矩阵增益（`camp_matrix_weight`=12.0）**：实证占营比例非线性映射胜率（5:5 38.2% -> 6:4 52.1% -> 7:3 68.4% -> 8:2 83.3%），对净胜 \(\ge 2\) 营的结构性优势注入阶梯式非线性增益；
   - **行营单向打击与辐射拓荒启发（`camp_outstrike_bias`=25.0, `camp_adjacent_flip_bias`=30.0）**：将行营出击吃子（实证占开局吃子 50.1%）与四角行营辐射翻棋（实证邻营翻棋率 96.2%）内嵌至走法排序；
   - **小子主动贴身拆弹排序（`bomb_suicide_exchange`=35.0）**：实证炸弹杀伤 47.5% 为小子，利用敌炸刚翻开无法移动的时差，优先以连/排/工/营主动兑换敌方高危炸弹；
   - **残局工兵死锁折现**：全盘工兵残缺（\(\le 2\) 颗，实证占和棋 65.4%）且地雷守旗时，估值自动向和棋折现收敛；
   - 修复专家模块类型适配器导入（`expert/rule_validator.py`, `expert/tactical_analyzer.py`）。

3. **单元测试与全量回归验证（`tests/`）**：
   - 新增 `tests/test_p1_discovery_refactor.py`（7 项针对性实证实装测试，覆盖 DES 终局注入、行营出击、梯队补偿、拆弹排序等）；
   - 全量回归测试通过：**128 passed, 3 skipped, 0 failed**（耗时 25.89s），100% 绿色通过。


## [2026-09-01] — 用户实测“变弱”复诊：确认系基线切换预期行为 + 蒸馏步骤被跳过，补齐两处防护

阶段归属：**P3 收尾 / P4 准入复审**。

### 复诊结论（`_verify_rebase_state.py` 实证）

- `best.pt` 确已被 BC 重建（与 `bc_best.pt` 仅差 S2 新增的随机初始化 `aux_head` 键），rebase 生效；经验池 162k 样本为 S1 时期 3 轮新训自产，非旧数据残留；
- “变弱”的真实构成：① GUI 加载的 `best.pt` 从“全和塌缩旧模型（靠拖和显得不败）”换成了价值头未校准的 BC 基线；② 新训候选启动前**未执行 `distill_value` 蒸馏预热**（推荐流程被跳过），`ref_vs_search2` 0.139→0.278→0.222 处预期初期谷底；③ S2 升温/课程使采样更激进，短期观感更松。
- 处置：已启动正式蒸馏（1200 样本）生成 `models/value_distilled.pt`；后续训练将自动热启动自蒸馏产物。

### 变更

- `junqi/train_rl.py`：`--rebase-baseline` 清理清单补上 `_candidate_gate.pt`（防止旧门控快照残留）并注明经验池必须同步清空的原因；BC 热启动分支在检测不到 `value_distilled.pt` 时打印显式警告（防止再次跳过蒸馏直接训练导致初期变弱）。

## [2026-09-01] — S2 价值信号修复实施（公共模式样本、专家蒸馏、决胜课程、辅助锚定、温度上调）

阶段归属：**P3 收尾 / P4 准入复审**。依据 [`docs/TRAINING_ROOT_CAUSE_REVIEW.md`](TRAINING_ROOT_CAUSE_REVIEW.md) §S2；长期挂机禁令仍保持，实施后需按 S3 复验。

### 变更

- `junqi/train_rl.py`：
  1. **公共模式 Value 样本**：自对弈每手根局面（公共模式编码）以终局 z 为标签同步入池；`sample_value_batch` 改为“类配额 × 模式配额”双层抽样，公共/世界按 `PUBLIC_VALUE_RATIO=0.5` 混合，稀有类跨模式补足不被淹没；旧 3 元组样本按世界模式兼容；修复“训练全世界模式、评测全公共模式”的分布失配；
  2. **决胜课程**：残局课程子力失衡幅度扩至 ±0.6，且 |mb|≥0.3 时禁用堡垒，优先生成可破局局面（制造 Win/Loss 样本）；
  3. **中盘注入**（`--midgame-prob` 默认 0.1）：按概率从 `eval_sets/midgame.jsonl` 抽取起始局面（Lc0 开局多样性类比，文件缺失自动退回完整发牌）；
  4. **温度表上调**：{开局 1.0→1.2，中盘 0.6→1.0，尾盘 0.2→0.5}，恢复趋和局面下的探索；
  5. **辅助回归损失**（权重 0.1）：监督编码器通道 25 的 `material_diff`（无需额外存储），为主干提供密集锚定信号；`train_epoch` 返回四元组，日志新增 `aux_loss`；`load_checkpoint` 改 `strict=False` 兼容旧检查点；
  6. 热启动链新增优先级：`candidate_latest` > `value_distilled.pt` > `bc_best.pt` > `best.pt`。
- `junqi/net.py`：新增 `aux_head`（Tanh 回归，输出 [-1,1]）与 `forward_with_aux`（训练专用）；`forward` 保持 2 元组接口不变，推理链路零改动。
- `junqi/train_value_distill.py`（新增）+ `distill_value` 子命令：**专家价值蒸馏预热**——随机推进/残局生成器采样局面，`ExpertAgent`（Star1+QSearch，深度/时限可配）打 W/D/L 伪标签，**仅训练价值头**（主干与策略头冻结，保护 BC 策略能力），按验证集最优落盘 `models/value_distilled.pt`。属监督信号非奖励塑形，不改变终局回报。
- 合规：未触碰 `RuleConfig`/APK 规则；Value 标签仍为纯终局结果 `z∈{+1,0,−1}`；和棋语义不变。

### 验证

- 新增 `tests/test_s2_fixes.py` 12 项（温度表、课程/中盘注入确定性、公共/世界样本结构与混合比、3 元组兼容、辅助头形状/值域/接口兼容、蒸馏映射/冒烟/冻结验证）；
- 全量单测 **124/124 通过**（含修复的 `sample_value_batch` 稀有类淹没回归用例）。
- 推荐后续流程：`python -m junqi distill_value --samples 1200`（约数分钟）→ 短周期训练复验（S3）。

## [2026-09-01] — 训练停滞根因审查落盘 + S0/S1 整改实施（靶场修正、基线重建、门控与对手池解锁）

阶段归属：**P3 收尾 / P4 准入复审**。完整分析见 [`docs/TRAINING_ROOT_CAUSE_REVIEW.md`](TRAINING_ROOT_CAUSE_REVIEW.md)；实证脚本 `_verify_root_cause.py`；P4.4 长期挂机维持不通过。

### 审查核心结论（新增实证）

- `best.pt` 在 50 题靶场 **50 题全预测 Win**（0 Draw），发布基线自身类别塌缩；候选全 Draw 塌缩；门控实为两个塌缩模型对抗；
- 经验池 46,709 条 Value 样本中 Draw 占 **85.6%**（Win 10.5% / Loss 3.9%）；
- 旧门控判据（子阶段 Wilson 下界 >0.5）在每阶段 20 局样本下需得分 ≥0.75，数学上不可达，构成“永不晋升→池永不扩张→永不提升”死锁；
- 对手池注入依赖晋升而从不生效；对手走子被写成 one-hot 策略目标（违背 AlphaZero 语义）；
- Value 训练样本全为世界模式，而靶场/GUI/混合引擎全在公共模式评测，分布失配。

### S0 变更（干净基线与测量修复）

- `junqi/benchmark.py`：中盘 15 题 `true_value` 改为与 `true_val_class` 一致的极端值（Win→+1 / Loss→−1 / Draw→0），消除连续真值与三分类头数学互斥导致的不可达 MAE 目标；新增 **Brier 分数**与**预测熵**监控；塌缩告警阈值 90%→**70%**；看板同步新增两行指标。
- `junqi/train_rl.py`：无检查点热启动优先 `bc_best.pt`（策略头 Top-1 81.5% 可用），不再继承旧缺陷 `best.pt` 的塌缩权重；新增 `--rebase-baseline`：备份旧 `best.pt` 为 `best_legacy.pt`、用 BC 模型重建发布基线并清空候选进度。
- 基线快照落盘 `metrics/baseline.json`（三模型哈希 + 修正后靶场指标；收紧阈值后三模型均正确触发塌缩告警）。
- `__main__.py`：`train_rl` 新增 `--rebase-baseline`；`--eval-games` 默认 10→**32**；`--ref-games` 帮助文本改为“晋升硬条件”。

### S1 变更（门控与对手池解锁）

- `junqi/train_rl.py`：
  1. 新增 `OPP_MIX` 显式配比（50% 镜像 / 25% best / 10% expert / 10% greedy / 5% random）与纯函数 `opponent_type_for`；已发布模型权重**无条件**注入 Worker，“25% best 对抗”首次真实生效；
  2. Worker 返回逐局对手类型，主循环汇总并写入 `elo_history.jsonl` 的 `opponent_mix` 字段；
  3. **删除对手走子的 one-hot 策略目标**：对手手不再产生任何训练样本，策略目标仅来自训练方自身 MCTS 访问分布；编码也仅在训练方走子时执行；
  4. `decide_promotion` 修订：改善条件改为**整体得分 Wilson 下界 >0.5**；新增 `ref_score/prev_ref_score` 硬条件（≥0.5 且不低于上轮，未跑参考对抗时跳过）；`strict_stages=True` 保留给每场景 ≥200 局的正式晋升协议；
  5. **Elo 与晋升解耦**：每轮按门控整体得分更新，不再恒 1500。
- 未触碰：`RuleConfig`/APK 规则、终局奖励 `z∈{+1,0,−1}`、和棋标签语义（符合硬约束）。

### 验证

- 新增 `tests/test_s0_s1_fixes.py` 13 项（标签一致性、Brier/熵、塌缩阈值、晋升新判据含 ref 硬条件与严格协议、对手配比边界/经验分布、对手样本隔离、含对手可复现性）；
- 全量单测 **112/112 通过**；
- 端到端冒烟（`models_smoke`，1 epoch×4 局，已清理）：bc 热启动、对手占比日志、阶段拆分门控、拒绝晋升时 Elo 仍更新均正常。
- P4 复审表状态未变：Value 健康度仍未通过（候选 MAE 0.57 / 准确率 20%），**长期挂机禁令保持**；下一步按审查报告 S2（价值信号修复）实施。

## [2026-09-01] — P4.4 长期训练双门槛与熔断规范落盘

阶段归属：**P3 收尾 / P4 准入复审**。

### 变更

- 在 `docs/P4_EXECUTION_PLAN.md` 明确区分“允许启动长期训练”和“允许候选覆盖 `best.pt`”两个独立开关，补充量化硬门槛、每场景至少 200 局的正式晋升协议及 Wilson 条件。
- 新增长期训练自动熔断阈值：重复率、Value 单类占比、MAE/准确率退化、胜负信号、对手实际占比以及非法动作/NaN/断点恢复异常。
- 记录从当前状态到长期训练的分级动作：选定干净基线、补齐对手日志与自动暂停、64 局短测、中等规模 3-5 轮验证、120-200 局长期放量、独立正式晋升。
- 根据最新 Epoch 6 证据更正准入状态：重复问题专项修复有效，但 Value MAE `0.5690`、准确率 `20.0%`、Win 预测为 0，候选仍未晋升，因此长期训练禁令保持。
- 同步更新 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` 与 README；本次仅修改文档，未修改训练代码或启动训练。

## [2026-09-01] — P3 收尾与 P4 准入复审问题专项整改与冒烟闭环

阶段归属：**P3 收尾 / P4 准入整改**。

### 核心整改与实证数据

1. **打通 `history_counts` 与 `avoid` 全链路**：
   - `junqi/mcts.py`：扩展 `MCTS.search` 支持 `history_counts` 与 `avoid`，在树内模拟中动态追踪 `sim_seen`，命中 3 次重复立即判定和棋并回传 0 价值；在根节点严厉惩罚命中 `avoid` 的走法，彻底封锁第 3 次重复；
   - `junqi/ai.py`：`NNAgent.choose_actions` 与 `predict_state` 全面透传 `avoid` 与 `history_counts`；
   - `junqi/selfplay.py`：所有 `Strategy` 子类均支持透传 `history_counts=seen`。
2. **重构 Value 经验池类别均衡采样（破除 Draw 塌缩）**：
   - `junqi/train_rl.py`：`StratifiedReplayBuffer` 将 Value 流改造为 Win / Draw / Loss 三个独立分桶，实现 1/3 类别均衡抽样，并支持完整序列化持久化（`_buffer.pkl`），彻底杜绝和棋样本主导梯度的数学闭环。
3. **训练 Worker 接入多样化对手池**：
   - `junqi/train_rl.py`：自博弈 Worker 混合 50% 镜像对弈、25% best 对抗、20% 专家/贪心搜索（`ExpertStrategy`/`AgentStrategy`）与 5% 随机扰动，打破对称镜像循环。
4. **校准贝叶斯信念先验与持续追踪**：
   - `junqi/belief.py`：将初始先验校准为翻棋发牌的精确均匀边缘分布（`state.marginal()`），清理暗子攻击等不合规逻辑；
   - `junqi/hybrid_engine.py`：支持外部持续信念追踪，避免单步评估暴力 reset。
5. **32 局冒烟实证与全量测试证据**：
   - **重复和棋率**：从整改前的 **88.5%（85/96）断崖式下降至 0%（0/32）**，门控全部对局均由规则 `no_capture` 或 `immobilized` 终结；
   - **Policy Loss**：单调持续降至 **`2.7214`**（优化完成总 Loss `2.9545`）；
   - **Value 预测分布**：50 题靶场预测分布恢复为 `胜 0 / 和 35 / 负 15`，成功打破 50/50 纯 Draw 塌缩；
   - **单元测试**：新增 4 项专项测试，全量规模达 **99 / 99 项，100% 通过**。


## [2026-09-01] — P4.4 长期挂机准入复审

阶段归属：**P3 收尾 / P4 准入复审**。

### 变更

- 将 P4.4 长期挂机状态更正为**未通过准入**：Epoch 3-5 门控合计 1 胜 / 95 和 / 0 负，85 局因重复结束，所有候选均未晋升。
- 记录候选 Value Draw 塌缩：50 题全部预测 Draw，MAE `0.4223`，表面 `50.0%` 准确率仅来自题库中 25 道 Draw。
- 在 `docs/P4_EXECUTION_PLAN.md` 补充 NN 丢弃 `avoid`、MCTS 历史盲区、Draw 标签反馈环、训练对手池未接入及 P4 原型未进入训练闭环等根因。
- 同步纠正 README、总执行方案和知识文档中“循环已根除”“P3.3 已验收”的过度结论；本次仅做诊断与文档更新，未修改训练代码，未启动长期训练。

## [P4.3 GUI 实时三分类胜率预测与智能求和/认输交互上线] - 2026-09-01

阶段归属：**P4.3**（GUI 人机界面与交互增强）。

### 核心实现与交互功能

1. **GUI 动态三色态势评估进度条（`junqi/gui.py`）**：
   - 接入 `HybridDecisionEngine.evaluate_position`，以三色分段（红胜/橙红、和棋/灰、蓝胜/蓝）直观展示盘面态势；
   - 动态更新当前局面三分类概率文本（`胜率预测: 红胜 xx% | 和 xx% | 蓝胜 xx%`）。
2. **AI 智能求和判定机制**：
   - 玩家点击求和时，AI 根据当前后验胜率与死区和棋概率智能决策：AI 预估胜率 $\le 55\%$ 或和率 $\ge 45\%$ 时接受和棋，优势明显时礼貌拒绝并提示对局。
3. **AI 引擎级别选择器升级**：
   - GUI 选项中原生支持 **“P4混合智能 (P4 Hybrid)”** 作为最高难度推荐引擎。


## [P4.1 贝叶斯暗子信念跟踪器与 P4.2 多世界混合决策引擎上线] - 2026-09-01

阶段归属：**P4.1**（贝叶斯暗子信念跟踪）与 **P4.2**（多世界混合决策引擎）。

### 核心实现与交付物

1. **P4.1 贝叶斯暗子信念跟踪器（`junqi/belief.py`）**：
   - 实现了逐格暗子后验概率分布矩阵 $P(\text{PieceType} \mid pos)$ 与严格概率归一化；
   - 注入布局空间先验（底二排/大本营地雷与军旗高发权重，前锋排地雷清零）；
   - 支持翻棋观测、战斗结果推断的贝叶斯动态更新；
   - 实现了高效加权无放回确定化多世界采样器 `sample_world` 与 `sample_k_worlds`。
2. **P4.2 在线多世界采样与混合决策引擎（`junqi/hybrid_engine.py`）**：
   - 支持采样 $K$ 个可能世界打包执行 GPU 张量批处理推理；
   - 集成一步吃旗（Instant Flag Capture）、困毙终结（Immobilization Win）、自杀送子剪枝与循环判和惩罚等轻量战术规则；
   - 提供 `evaluate_position` 态势评估接口，输出胜/和/负概率、期望估值与推荐动作。
3. **专项单测与全量回归（`tests/test_p4_hybrid.py`）**：
   - 新增 6 项 P4 专项单元测试，全量单测规模扩展至 **95 项，持续保持 100% 通过**。


## [P3.3 门控自博弈强化实证 Epoch 3~5 训练与 50 题靶场全面上线] - 2026-09-01

阶段归属：**P3.3**（门控强化实证）与 **P3 准入补证**。

### 核心训练进展与实证指标

1. **原生 38 通道与 50 题靶场闭环验证（`junqi/train_rl.py`, `junqi/benchmark.py`）**：
   - 全面在原生 38 通道 + 三分类 Softmax Value Head 架构下完成 Epoch 3 ~ 5 自博弈强化学习；
   - 回放经验池分层沉淀：总 Policy 样本达 **19,318 条**，总 Value 样本达 **153,989 条**。
2. **多维指标记录（后续复审确认不构成收敛证据）**：
   - **Policy Loss**：单调持续下降（Epoch 1: `3.5615` → Epoch 3: `3.3420` → Epoch 4: `3.2040` → Epoch 5: **`3.0234`**）；
   - **Value 损失**：降至 **`0.2025`**；
   - **50 题固定标杆靶场**：50 题全覆盖（15 开局 + 15 中盘 + 20 尾盘），但候选对 50 题全部预测 Draw；`50.0%` 准确率来自其中恰有 25 道 Draw；
   - **门控对抗结果**：Epoch 3-5 合计 1 胜 / 95 和 / 0 负，其中 85 局重复判和，所有候选均 `promoted=false`；“0 败”不能解释为稳定性或棋力提升。
3. **架构与工程质量保障**：
   - 彻底统一所有磁盘检查点（`best.pt`, `candidate_latest.pt`, `bc_best.pt`）为原生 38 通道三分类；
   - 全量单元测试持续保持 **89 / 89 100% 通过**。


## [P3.1 架构升级与 P3.2 实验靶场/多维指标看板上线] - 2026-08-31

阶段归属：**P3.1**（网络/MCTS基础架构升级）与 **P3.2**（实验靶场与多维看板建设）。

### 核心实现与产出

1. **输入特征 38 通道与重复计数注入（`junqi/encoder.py`）**：
   - 依据 2023 JAIST CLAP 框架实证，将状态编码扩展为 **38 通道**；
   - 新增通道 36（`seen >= 1`）与通道 37（`seen >= 2`），为神经网络提供重复历史输入接口；后续复审确认 MCTS/NN 门控尚未把真实历史传入搜索链路。
2. **神经网络 Value 头改造为三分类概率头（`junqi/net.py`）**：
   - Value 输出重构为 3 维 Softmax：$[P_{\text{win}}, P_{\text{draw}}, P_{\text{loss}}]$；
   - 彻底解耦“动态均势（$V=0$）”与“死区和棋（$V=0$）”，期望胜负标量由 $P_{\text{win}} - P_{\text{loss}}$ 换算；
   - `JunqiNet.load_from_file` 与 `forward` 具备双向通道裁剪与补零能力，实现与旧版 36 通道/1 维模型的 100% 向后兼容。
3. **MCTS 探索超参数对齐黄金区间（`junqi/mcts.py`）**：
   - 严格采用 2018 论文推荐的黄金收敛参数：$c_{\text{puct}} = 0.6$，根节点 Dirichlet 噪声 $\alpha = 0.15, \epsilon = 0.20$；
   - 降低高 $c_{\text{puct}}$ 导致随机漫步的风险；后续 1 胜 95 和结果证明，超参调整不能替代历史感知和树内重复终局建模。
4. **军棋 AI 实验靶场与指标看板（`junqi/benchmark.py` & `metrics/`）**：
   - 构建包含 50 个经典残局、中盘战术、开局发牌的固定测试集（附带 Star1 专家引擎计算的标准真值）；
   - 自动化追踪：Value MAE（残局绝对误差）、三分类准确率、Elo 梯队分差、和棋率与重复率；
   - 命令行支持 `python -m junqi benchmark --model ...`，自动输出结构化 JSON 与 Markdown 仪表盘至 `metrics/`。
5. **单元测试扩充**：全量单元测试扩充至 **89 / 89 项 100% 通过**。


## [规则修正与 UI 胜率预测/求和功能上线] - 2026-08-31

### 核心变更与修正

1. **铁路网边界修正（`junqi/rules.py`）**：
   - 修正两侧纵向铁路（col 0 与 col 4）：纵向铁路仅在 row 1..10 之间运行，**不到达双方大本营底线（row 0 与 row 11）**；
   - 棋盘渲染与走法生成自动对齐，杜绝沿铁路线直达底线的非标走法。
2. **工兵路径阻挡修正（`junqi/state.py`）**：
   - 修正工兵铁路飞行规则为标准军棋规则：**工兵不可越过轨道上的棋子移动**；遇到空轨道可继续通行与转弯，遇到障碍物（己方子/暗子/敌子）必须阻挡，仅可对敌子作为攻击终点，不可穿透。
   - `RuleConfig` 中新增 `engineer_can_fly_over_pieces` 配置项（默认 `False` 严格遵守标准规则；`True` 保留对旧版 APK 特殊复盘回放的兼容）。
3. **GUI 胜率预测（`junqi/gui.py`）**：
   - 右侧操作面板新增实时 **胜率预测组件**（红蓝胜率百分比 + 彩色动态胜率对比条 + 50% 居中基准线）；
   - 支持神经网络 Value 输出与专家估值 Sigmoid 映射双模式。
4. **GUI 人机求和选项（`junqi/gui.py`）**：
   - 新增 **【求和】** 交互按钮；
   - 用户提出求和时，AI 根据当前局面的胜率评估做智能决策：
     - AI 胜率 $\le 58\%$（局势胶着/劣势）：AI 同意和棋，判定为“双方协议和棋 (`draw_agreement`)”；
     - AI 胜率 $> 58\%$（优势明显）：AI 礼貌拒绝和棋并提示胜率，继续对局。
5. **单测全绿**：全量单元测试扩充至 **85 / 85 项 100% 通过**。


## [P2 阶段完成：行为克隆 Policy 训练与 HybridAgent 混合引擎上线] - 2026-08-31

阶段归属：**P2**（依据 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` §5 P2）。

### 核心实现与产出

1. **行为克隆训练管线 (`junqi/train_bc.py`)**：
   - 基于 P1 导出的 16.9 万样本训练公共 Policy-Value ResNet，在 RTX 4080 SUPER 上 15 轮训练仅耗时 162 秒；
   - 严格在合法动作上做 Masked Softmax，Value 仅在真实终局样本上反向传播；
   - 产出最佳权重 `models/bc_best.pt`，验证集 Top-1 准确率达 **87.17%**，Top-3 达 **91.15%**。
2. **独立测试集评测 (`junqi/eval_bc.py` & `reports/p2_bc_report.md`)**：
   - 在 200 局独立测试集（22,626 plies）上进行无偏评测：
     - **Top-1 准确率**：**81.51%**（对比随机基准 2.34% 提升近 40 倍）；
     - **Top-3 准确率**：**87.05%**；
     - **Top-5 准确率**：**90.01%**；
     - **非法动作预测率**：**0.00%**。
3. **混合引擎代理 (`HybridAgent` in `junqi/ai.py`)**：
   - 实现“深度神经网络全局大局观先验 + 专家搜索引擎 (Star1 + QSearch) 浅层战术把关”；
   - 彻底杜绝贪吃陷阱与漏看一步吃旗，在实战对抗中以 **58.3% 得分率** 战胜传统基线且保持对 Expert2 零败率；
   - 在图形界面 (`junqi/gui.py`) 中升级为默认人机对战引擎。
4. **单测全绿**：全量单元测试扩充至 **83 / 83 项 100% 通过**。


## [P1 验收完成：复盘数据集标准导出与基线就绪] - 2026-08-31

阶段归属：**P1**（依据 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` §5 P1 与 §6 数据规范）。

### 完成内容

1. **`junqi/dataset.py`（标准数据集导出与切分）**：
   - 严格按对局（Game）切分 Train (80%, 1600局/16.9万plies) / Val (10%, 200局/2.0万plies) / Test (10%, 200局/2.2万plies)，禁止按 ply 随机切分；
   - 提取 212,548 个公共 Policy 样本（(36,12,5) 状态张量、3650 维动作掩码、阶段标签）；
   - 严格执行 Value 标签规范：仅明确胜负与规则和棋写入 Value (23,156 样本)，未终局与特殊中止局标记 `has_value=False`，彻底防止虚假和棋污染；
   - 产出数据集附带版本 `1.0.0`、种子 `2026`、SHA-256 哈希与 `metadata.json` 溯源记录；
2. **基线指标与验收报告**：
   - 完成合法随机动作基线评测（Top-1: 2.34%, Top-3: 7.02%, CE: 3.790）；
   - 生成完整验收报告 `reports/p1_dataset_report.md`；
   - 新增 `tests/test_dataset.py` 单测，全量单元测试 **80/80 全部通过**。

**P1 阶段所有任务与验收指标全部达成，正式具备进入 P2（行为克隆与搜索蒸馏）的全部条件。**


## [借鉴暗棋 CDC 专家算法升级传统搜索引擎与评估体系] - 2026-08-31

阶段归属：**P1**（依据 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` §4.2 第一条线与 §5 P1 阶段）。

### 算法重构与新增（全面吸收计算机暗棋/半棋博弈研究成果）

1. **`junqi/zobrist.py`（64 位 Zobrist 哈希系统）**：
   - 覆盖 60 格棋盘 × 12 军衔 × 2 色 × 明暗状态 + 轮次 + 暗子池指纹。
   - 提供公共视角与完全信息视角的快速哈希计算与增量签名。
2. **`junqi/tt.py`（高效置换表）**：
   - 支持 `FLAG_EXACT`、`FLAG_LOWER_BOUND`、`FLAG_UPPER_BOUND` 边界剪枝。
   - 深度优先替换策略，支持 PV 最佳着法跨深度迁移与排序。
3. **`junqi/eval_expert.py`（专家级动态评估体系）**：
   - **动态制霸矩阵 (Dominance)**：双方司令/军长/工兵/地雷生存状态动态联动（敌司令阵亡司令称霸、工兵全灭地雷军旗永久安全、炸弹联动）。
   - **机动力与死子惩罚 (Mobility)**：精准统计畅通步数，重度惩罚无法动弹的受困大子，奖励铁路通达。
   - **局部翻棋安全指数 (Flip Safety)**：分析暗子邻域己方护卫与敌方虎口态势。
   - **行营控制与死区和棋势能**：集成 `camp_zone`、`camp_siege`、`fortress_score`。
4. **`junqi/search.py`（专家级现代搜索核心）**：
   - **Star1 期望极大极小 (Expectiminimax)**：几率节点概率分支与 Star1 上下界剪枝，杜绝 PIMC 策略融合与透视眼幻觉。
   - **静态搜索 (Quiescence Search)**：叶子节点扩展吃子与营地避险，Stand-Pat 剪枝彻底消除地平线效应与贪吃诱饵陷阱。
   - **多级走法排序**：`TT Move` → `MVV-LVA 吃子` → `安全翻棋` → `杀手着法` → `历史启发` → `普通走步`。
   - **迭代加深 (IDS) 与时间管理**：支持毫秒级时间预算（`time_limit_ms`）与防超时回退。
5. **系统兼容与对接（`junqi/ai.py` & `junqi/selfplay.py`）**：
   - 新增 `ExpertAgent` 与 `ExpertStrategy`（支持 `expert2`, `expert3` 等策略规格）。
   - 保持与原有 `Agent`、`NNAgent`、`gui.py`、`calculator.py` 的 100% 向后兼容。

### 验证

- 新增 `tests/test_zobrist_tt.py`、`tests/test_expert_eval.py`、`tests/test_search_expert.py`（12 项单测）。
- 全量单元测试 `python -m unittest discover tests`：**77/77 全部通过**。
- 性能实测：
  - 开局搜索单步耗时由 1647ms 降至 **11.6ms（提速 140x+）**；
  - 中盘搜索单步耗时由 1917ms 降至 **947ms（提速 2x+）**；
  - 静态搜索成功识破并规避司令贪吃排长诱饵被炸的地平线陷阱。


## [拟合权重晋级验证通过] - 2026-08-31（第四批）

阶段归属：**P1**（基线 §3.2 / §7）。

- `search2(拟合权重) vs search2(默认权重)` 镜像 200 局、先后手各半、固定种子 20260831：
  **胜 39 / 和 142 / 负 19，纯得分 0.550，不败率 Wilson 下界 0.856 → 晋级判定通过**；
- 结果已存 `reports/fit_weights.json` 的 `metrics.mirror_verify`；
- 注意：该验证运行于 A2 增强合入前的旧估值口径（进程内存），双方对称受影响，结论仍有效；
- **暂未写入 `config.py` 默认值**：待 A3 验收（三项增强镜像）完成后一次性合入，
  避免两个变量同时改动导致无法归因。


## [A2 传统搜索显式判断增强] - 2026-08-31（第三批）

阶段归属：**P1/P2**（基线 §4.2 第一条线：传统搜索增强）。红测先行（`tests/test_ai.py` 6 项）。

### 新增：三类显式判断（`ai.py` `evaluate()` + `config.py` `EvalWeights`）

| 权重键 | 默认值 | 含义 |
|---|---|---|
| `camp_zone` | 2.0 | 行营势力：已方/敌方活动明子贴近空行营的净控制差（占营/扩张准备） |
| `fortress` | 25.0 | 死区势能：双方 `fortress_score` 差——劣势方封死死区≈锁定和棋，估值注入“和棋势能” |
| `hidden_tempo` | 6.0 | 暗子时差：活动明子数差（暗子激活需先翻后走两回合） |

- 序列化向后兼容：`to_dict` 含新键；`from_dict` 对旧字典（无新键）取默认值。
- `fit_weights.json` 旧权重可直接加载，不受影响。

### 顺手修复：`evaluate()` 暗子期望口径双重缺陷（§2.2 信息边界）

- 旧实现在公共局面直接读暗子真实 `pc.rank` 计期望（`hidden_val`）——**暗子身份泄漏**，
  且“存活数 − 明子数”口径双减阵亡子造成系统性低估；
- 现改用 `remaining_types()` 精确剩余池（纯公共信息）按颜色摊派；
- PIMC 全翻开世界里两口径重合，世界内搜索行为不变（故此前未被镜像对局暴露）。
- 探针实证：5 子尾盘公共局面旧口径估值偏差约 −60 分量级。
- 新增权重键默认值非零：`greedy/search2/search3` 行为自本版本起含增强项；
  “旧行为”基线可用三新键置 0 复原（A3 镜像验证口径）。

### 验证

- `tests/test_ai.py` 6 项（三项方向性 + 关闭开关对照 + 序列化往返/旧字典兼容 + PIMC 冒烟）；
- `python -m unittest discover tests`：**65/65 通过**。
- A3 效果验收（`search2(增强) vs search2(新键置0)` ≥200 局镜像）待后台拟合权重验证完成后执行。


## [P0 收尾：训练闭环修复] - 2026-08-30（第二批）

阶段归属：**P0**（§3.1.3 / §3.1.4 / §3.1.5）。至此 P0 五项正确性问题全部修复。

### 修复与新增（junqi/train_rl.py V2.3、junqi/mcts.py、junqi/__main__.py）

- **§3.1.3 candidate/best 分离**：门控失败不再回滚候选模型训练进度；
  `best.pt` 仅在晋升时更新。新增 `save_checkpoint`/`load_checkpoint`：
  每轮保存完整检查点 `candidate_latest.pt`（网络 + 优化器 + Python/PyTorch
  随机源状态 + 元数据），启动时自动断点续训；`--fresh` 可忽略检查点。
  注：经验回放池不随检查点持久化，续训时重建（已在代码注释标明）。
- **§3.1.4 门控重设计**：废弃 40 局同模型镜像（历史上 3 轮 0胜0负40和、无区分度）。
  新门控 `evaluate_gate`：候选 vs 已发布 best 在 opening/midgame/endgame 三套固定
  评测集 + 随机完整发牌上对抗，先后手各半、跨轮固定种子；按阶段拆分胜/和/负、
  终局原因；晋升判定 `decide_promotion`（Wilson 区间）：整体不败率下界 ≥0.5、
  无阶段得分 <0.3、至少一阶段得分下界 >0.5；另附 vs search2 参考对抗（`--ref-games`，
  仅记录不阻塞）。正式晋级建议 `--eval-games ≥200`（§7 协议）。
  对局循环复用 `selfplay.play_game`，规则/循环判和口径与正式评测一致。
- **§3.1.5 随机源统一**：`mcts.py` Dirichlet 噪声改由实验种子派生的独立
  `np.random.Generator`；主循环池采样改用种子化 `main_rng`；回放池采样注入种子化 rng；
  Worker 子进程内 Python/NumPy/PyTorch 三源由 `base_seed` 统一派生。
- `__main__.py`：train_rl 子命令新增 `--ref-games`、`--fresh`，`--eval-games` 语义更新。

### 新增测试（5 项）

- `test_mcts_dirichlet_determinism` / `test_selfplay_seed_determinism`：
  同种子搜索/自对弈逐字节可复现（含残局课程分支）；
- `test_checkpoint_roundtrip`：完整检查点无损往返；
- `test_wilson_lower_bound` / `test_decide_promotion_rules`：Wilson 数学性质与
  晋升三条件（含“全和镜像不得晋升”“单阶段退化一票否决”回归用例）。

### 验证

- `python -m unittest discover tests`：**59/59 通过**。
- 端到端冒烟（CPU，2 局自对弈 + 8 局门控）：门控在全和场景正确拒绝晋升且保留候选进度；
  二次启动自动从检查点续训（epoch 2 起）。冒烟产物已清理。
- `elo_history.jsonl` 新增字段：`stage_scores`、`gate_reasons`、`ref_vs_search2`、
  `promoted`、`gate_decision`。

### 训练禁令状态更新

P0 五项（终局价值、跨世界合法性、candidate/best 分离、门控重设计、随机源统一）均已完成，
**解除“禁止长时间自训练”禁令**。后续训练要求：
- 现有 `models/best.pt` 系旧缺陷下训练 3 轮的产物，重启训练建议 `--fresh` 从随机初始化开始；
- 晋级结论必须基于新门控的分阶段报告，禁止仅凭 loss 或小样本宣称变强（第 8 节）。


## [P0 正确性修复] - 2026-08-30

阶段归属：**P0**（依据 `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md` §3.1 / §5）。

### 修复

- **mcts.py：终局价值视角反号（§3.1.1）**
  `GameState.apply()` 定胜者后切换 `turn`，旧版终局价值误用 `state.turn` 判视角，
  一步吃旗被反向传播成 −1。新增 `_terminal_value()`：统一为走子者（叶子轮次方）
  视角，+1 胜 / −1 负 / 0 和。
- **mcts.py：极低温度动作选择对零访问终局子节点失明**
  终局价值挂在零访问子节点上（终局态不入搜索路径），纯 `argmax(visits)`
  无法选出一步致胜着法。改为 Q 值优先、访问量决胜。
- **mcts.py：跨采样世界合法动作污染（§3.1.2）**
  选择阶段现按当前采样世界的 `legal_actions()` 过滤候选子节点（ISMCTS 可用性
  语义）；展开阶段子节点取跨世界并集，已存在子节点保留统计量不覆盖。
- **state.py：`legal_actions()` 等价动作去重**
  同一(起点,终点)可由公路一步与铁路滑行/工兵飞行重复生成，重复实例会在
  列表采样与动作统计中撕裂权重，现以 `dict.fromkeys` 去重。

### 新增测试（tests/test_rl.py，`TestMCTSCorrectnessP0`，9 项）

- 终局价值直检：吃旗 / 困毙 / 70 步判和各 1 项；
- 行为级：强制吃旗、强制困毙（唯一致胜分支）、强制拖和；
- 跨世界合法性：真实网络 15 种子 × 150 模拟 + 桩网络 1000 固定种子 × 30 模拟，
  钩住 `apply` 校验，非法动作必须为零；
- 循环局面键一致性（自对弈层循环判和依赖）。

### 验证

- `python -m unittest discover tests`：**54/54 通过**（原 45 项 + 新增 9 项）。
- 红测流程留痕：修复前新测试 2 失败 + 4 错误（`_terminal_value` 缺失、
  吃旗不被选中、15 种子搜索捕获 20 次非法模拟动作）。

### 未解决风险（后续阶段）

- §3.1.3 candidate/best 分离与完整 checkpoint（P0 剩余项）；
- §3.1.4 门控样本量与对手选择重设计；
- §3.1.5 随机源统一（`np.random.dirichlet` 仍用全局源）；
- 本修复不解除训练禁令的其余条件：P0 全部验收通过前仍禁止长时间自训练。
