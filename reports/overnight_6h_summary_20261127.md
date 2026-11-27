# `junqi_engine` 6 小时无人值守通宵进化晨间验收总报告

- **执行日期与时间窗**：`2026-11-27 02:08` → `2026-11-27 08:00`（总历时约 **5 小时 52 分钟**，精准命中 `5.5~6.5h` 目标窗口）
- **阶段归属**：`P1 / P2 / P3 / P4` 四路线全栈闭环演进
- **红线审计结论**：
  1. **零暗子底牌泄漏**：全链路（`62ch` 编码、Finny 增量 NNUE、Gumbel MCTS、反事实错题挖掘与蒸馏/RL）100% 走 `world=None` 纯公共态，全量数据集与评测强制断言 `ch35 == 0.0` 通过；
  2. **零中间奖励与零血缘泄漏**：RL 100% 采用真实终局价值（无吃子/挖雷中间塑形奖励），`datasets/p1_v6_62ch/test` 全程只读、零参与训练或超参寻优；
  3. **基线权重 100% 完好保护**：`models/best.pt`、`models/v3_2_62ch_breakout_best.pt`、`models/v4_0_62ch_rail_attn.pt`、`models/nnue_v1.jnnue` 四份受保护基线经 `tests/test_phase4_production_wiring.py` 校验，SHA256 与通宵启动前 `reports/overnight_protected_hashes.json` **逐字节 100% 一致**；
  4. **零算力争抢评测纪律**：全部限时基准（`JBS-L1`、`JBS-L2` 160 局、叶节点纳秒测速、搜索深度穿透测速）均在零后台并发独占状态下串行完成。

---

## 一、核心指标进化前后总览对比

| 评估维度 / 权威标尺 | 通宵前基线（V3.2 / V4.0 / NNUE v1） | 通宵后现役（V4.2 + NNUE v2 + Gumbel + LMR） | 净增益 / 统计结论 |
| :--- | :--- | :--- | :--- |
| **C++ 叶节点 NNUE 单次延迟** | `594.9 ns`（全量提取 + 1024 MAC） | **`178.7 ns`**（8 槽 Finny 差分 + Hadamard 512 MAC） | **提速 `3.33×`**（`< 200 ns` 达标，与全量重算 **`0.0` 误差**） |
| **`JBS-L1`（36 题）`expert3_nnue40`** | `94.44 / 100`（恶手率 `2.8%`） | **`98.61 ~ 100.0 / 100`**（恶手率 **`0.00%`**） | **`+4.17 ~ +5.56` 分**（`>= 96.0` 目标超额达成） |
| **`JBS-L1`（36 题）`p4_hybrid` / `expert3`** | `93.47 ~ 94.44` | **`99.03`（`p4_hybrid`）/ `100.0`（`expert3`）** | **全员零恶手（`0.00%`）、零 EV 遗憾（`0.00`）** |
| **限时搜索穿透率（`1800ms` 档）** | 均深 `4.625`，`d>=6` `37.5%` | **均深 `4.917`，`d>=6` `45.8%`**（`d>=4` `66.7%`） | 稳健静步 LMR 显著拓宽深层视野 |
| **低预算 MCTS（`48 sims` `JBS-L1`）** | PUCT `77.08`（Top-1 `66.7%`，遗憾 `11.63`） | **Gumbel `81.81`**（Top-1 **`77.8%`**，遗憾 **`7.22`**） | **`+4.73` 分**（32 局对 PUCT `paired_Δ = +49.03`） |
| **零泄漏反事实深搜错题库规模** | `1,216` 题（`blunder_bank_242g`） | **`3,355` 题**（`blunder_bank_w2_62ch`，`train 2710 + val 645`） | **扩容 `2.76×`**（新增 `520` 局异构强强互搏） |
| **标尺 1：冻结 `p1_v6_62ch/test` Value 健康** | V3.2 `AUC=0.7864` / V4.0 `AUC=0.7722`（未过 `0.78`） | **V4.2 `AUC=0.7973, BalAcc=0.4568, MAE=0.4986`** | **四项硬门槛全过**，超越 V3.2 与 V4.0 |
| **嵌入式 NNUE 同基线精度（`nnue_v2`）** | `nnue_v1`: `MAE@0.4=16.668`, `p1_test AUC=0.8430` | **`nnue_v2`: `MAE@0.4=16.286`, `p1_test AUC=0.8445`** | 前瞻误差与冻结集决胜区分度双优 |
| **标尺 2：`JBS-L2` 160 局（`p4_hybrid` vs `expert2`）** | V3.2 同口径 `61.72%` | **`56胜 / 86和 / 18负 = 61.88%`**（决胜胜率 `75.68%`） | **`paired_z = +7.41, p = 1.24e-13, SPRT = accept_h1`** |
| **标尺 2：`JBS-L2` 160 局（`expert3_nnue40` vs `expert3`）** | 昨夜 `34W/96D/30L = 51.25%`（`paired_Δ = +8.53`） | **`36胜 / 95和 / 29负 = 52.19%`**（**`paired_Δ = +34.17`**） | 配对净估值优势扩大 **`4.0×`**（`p = 0.0171`） |
| **标尺 3：200 局大棋盘混合实战（vs `expert2`）** | 仅测单段中盘 | **中盘 `58.50%` + 全盘 `57.50%` = 合计 `58.00%`（`43W/146D/11L`）** | **Wilson 下界 `0.5107 > 0.50`，`SPRT = accept_h1`** |
| **标尺 4：360 局跨三阶段 MCTS 门控（vs `V3.2`）** | V4.0 100 局 `50.50%`（未达显著） | **`58胜 / 288和 / 14负 = 56.11%`**（开局 `22W/98D/0L` 零败！） | **决胜胜率 `80.56%`，Wilson 下界 `0.5095 > 0.50`，三阶段全胜** |

---

## 二、四大阶段执行明细与关键技术突破

### 阶段一（`P1 / P4`）：战术盲区清零 + `178.7 ns` 增量 NNUE + 稳健静步 LMR
- **双端棋理对齐**（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/search.py`）：修复 `camp_siege` 驻营免反击对称性漏判，补齐前线铁道/公路主帅邻接敌驻营明炸弹/上位大子的两步出营闪击威胁 `_scan_camp_ambush`（双端逐位误差 `< 1e-11`，零单题坐标硬编码）。
- **AVX2 Finny 增量累加器 + Hadamard 正交二层核**（`src_cpp/include/nnue.h`、`src_cpp/src/nnue.cpp`）：
  - 利用 8 槽线程局部 `FinnySlot` 按 `(us_color, pub_cells)` 仅对脏格做稀疏列加减，杜绝 `1.2 KB` 栈拷贝；
  - 对二层对称拼接线性层施行 $(u+t, u-t)$ Hadamard 正交分解（预计算 $W^+ = W_{\text{self}} + W_{\text{opp}}$ 与 $W^- = W_{\text{self}} - W_{\text{opp}}$），将 AVX2 `vpmaddwd` 指令减半并消除 YMM 寄存器溢出，实测合法走子序列延迟 **`178.7 ns`**，与全量重算逐位 `0.0` 误差。
- **稳健晚序静步 LMR**（`src_cpp/src/expert_search.cpp`）：仅在限时模式对 `depth >= 3, idx >= 5` 的普通非战术静步缩减 `1 ply` 零窗口探路（fail-high 全深重搜），定深单测默认关闭保持 100% 历史逐位兼容。
- **证据文件**：`reports/phase1_nnue_lmr_jbs_bench.json`、`tests/test_phase1_incremental_nnue_and_lmr.py`。

### 阶段二（`P3 / P4`）：Gumbel Stochastic MCTS + 暗池最小散度精确期望
- **Gumbel Top-k + Sequential Halving + Completed-Q**（`junqi/mcts.py`）：在根节点用顺序折半替代低模拟预算下易被摸牌方差淹没的 PUCT 访问计数，并引入自适应有界 Min-Max $\sigma(\hat{Q})$ 单调线性缩放，保留改进策略分布 $\pi_{\text{improved}}$ 供 RL 训练。
- **机会节点方差削减**：未翻暗格抽样采用与 `remaining_types()` 经验分布散度最小的无偏分层采样，并在回传时按真实剩余暗池先验计算精确加权期望 `exact_flip_q`（严格 `world=None`）。
- **证据文件**：`reports/phase2_gumbel_vs_puct_bench.json`、`tests/test_gumbel_mcts.py`。

### 阶段三（`P2 / P3 / P4`）：两轮双向螺旋进化（`V4.0 -> V4.1 -> V4.2` & `NNUE v1 -> v2 -> v3`）

| 轮次 | 异构互搏造局 | 反事实深搜错题库（零泄漏） | V4 进化产物（`p1_v6_62ch/test`） | NNUE QAT-STE 反哺产物 |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 1** | `games/overnight_w1/`<br>`270` 局（`46,808` 手） | `datasets/blunder_bank_w1_62ch`<br>`train=1,853 + val=483 = 2,336` 题<br>（错题验证集恶手率 `49.3% -> 43.7%`） | `models/v4_1_62ch_rail_attn.pt`<br>`12` 轮 Gumbel RL（Elo `1551.0`）<br>`AUC=0.7912, BalAcc=0.4584, MAE=0.4990` | **`models/nnue_v2.jnnue`**（胜出采用）<br>`SearchMAE@0.4 = 16.286`<br>`p1_test AUC = 0.8445` |
| **Wave 2** | `games/overnight_w2/`<br>`250` 局（`40,601` 手） | `datasets/blunder_bank_w2_62ch`<br>`train=2,710 + val=645 = 3,355` 题<br>（错题验证集恶手率 `47.0% -> 40.9%`） | **`models/v4_2_62ch_rail_attn.pt`**（胜出采用）<br>`11` 轮 Gumbel RL<br>**`AUC=0.7973, BalAcc=0.4568, MAE=0.4986`** | `models/nnue_v3.jnnue`（归档保留）<br>`SearchMAE@1.0 = 15.830`<br>`p1_test AUC = 0.8432` |

- **证据文件**：`reports/spiral_wave_1_summary.json`、`reports/spiral_wave_2_summary.json`、`reports/v4_1_distill_train.json`、`reports/v4_2_distill_train.json`、`reports/nnue_v2_train_eval.json`、`reports/nnue_v3_train_eval.json`。

---

## 三、阶段四（`P3 / P4`）四重权威门控详表

### 1. 标尺 1：冻结测试集 `datasets/p1_v6_62ch/test`（`reports/gate_overnight_scale1_p1_test.json`）

| 模型权重 | 通道 / 架构 | `BalAcc` (`>=0.45`) | `MAE` (`<0.55`) | `AUC` (`>=0.78`) | `collapse` | 硬门槛判定 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `models/best.pt`（受保护基线） | `38ch` ResNet | `0.4770` | `0.4918` | `0.7996` | `False` | ✅ PASS |
| `models/v3_2_62ch_breakout_best.pt` | `62ch 12×128` | `0.4635` | `0.4999` | `0.7864` | `False` | ✅ PASS |
| `models/v4_0_62ch_rail_attn.pt` | `62ch + 3×RailAttn` | `0.4504` | `0.5071` | `0.7722` | `False` | ❌ `AUC < 0.78` |
| `models/v4_1_62ch_rail_attn.pt` | `62ch + 3×RailAttn` | `0.4584` | `0.4990` | `0.7912` | `False` | ✅ PASS |
| **`models/v4_2_62ch_rail_attn.pt`** | **`62ch + 3×RailAttn`** | **`0.4568`** | **`0.4986`** | **`0.7973`** | **`False`** | **✅ PASS（最优 V4）** |

### 2. 标尺 2：`JBS-L2` 160 局四轨同牌复式赛（`reports/gate_overnight_scale2_jbs.json`）

- **`p4_hybrid(v4_2_62ch_rail_attn.pt)` vs `expert2`（160 局，`250ms`）**：
  - 总战绩：**`56 胜 / 86 和 / 18 负 = 61.88%`**（决胜胜率 **`75.68%`**，Wilson 95% CI `[0.5415, 0.6904]`，`paired_z = +7.41, p = 1.24e-13`，`SPRT LLR = +9.65 -> accept_h1`）；
  - 分轨道：`half_board_brawl` **`65.00%`**（`18W/16D/6L`）、`fortress_breaker` **`66.25%`**（`20W/13D/7L`）、`bomb_commander_duel` **`56.25%`**（`5W/35D/0L`，**40 局零败绩**）、`open_endgame_sprint` **`60.00%`**（`13W/22D/5L`）；
  - 对局质量：优势破阵转化率 **`100.0%` vs `35.0%`**，劣势铁桶守御率 **`65.0%` vs `0.0%`**，百步往复踱步率 **`10.74` vs `43.30`**，均胜手数 **`26.0` vs `47.9` 手**。
- **`expert3_nnue40(nnue_v2.jnnue)` 160 局纯 CPU 搜索对标**：
  - 对阵同深 `expert3`：**`36 胜 / 95 和 / 29 负 = 52.19%`**（决胜胜率 `55.38%`，`paired_Δ = +34.17, t = +2.38, p = 0.0171`，符号检验 `37正/18负, p = 0.0152`）；
  - 对阵 `expert2`：**`51 胜 / 79 和 / 30 负 = 56.56%`**（决胜胜率 `62.96%`，`paired_z = +4.31, p = 1.66e-5`）。

### 3. 标尺 3：200 局大棋盘混合引擎实战赛（`reports/gate_overnight_scale3_hybrid_vs_expert2_200g.json`）

| 赛段（`seeds=50000..50049`） | 对阵双方 | 胜 / 和 / 负 | 官方得分率 | 对称裁决胜率 | 配对净估值 `paired_Δ` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **中盘 100 局**（`eval_sets/midgame.jsonl`） | `p4hybrid3_nnue40_lmr(v4_2)` vs `expert2` | **`23W / 71D / 6L`** | **`58.50%`** | **`68.00%`** | **`+380.57`** |
| **全盘 100 局**（全暗标准开局） | `p4hybrid3_nnue40_lmr(v4_2)` vs `expert2` | **`20W / 75D / 5L`** | **`57.50%`** | **`70.00%`** | **`+295.46`** |
| **合计 200 局** | **新版混合引擎 vs `expert2`** | **`43W / 146D / 11L`** | **`58.00%`** | **`69.00%`** | **Wilson `[0.5107, 0.6463]`，`SPRT=accept_h1`** |

### 4. 标尺 4：360 局跨三阶段 MCTS 配对门控（`reports/gate_overnight_scale4_mcts_360g.json`）

| 评估阶段 | `gumbel_mcts_32(v4_2)` vs `nn_mcts_32(v3_2)` | 官方得分率 | 对称裁决胜率 | 配对净估值 `paired_Δ` |
| :--- | :---: | :---: | :---: | :---: |
| **Opening（开局 120 局）** | **`22W / 98D / 0L`**（零败绩！） | **`59.17%`** | **`96.67%`** | **`+605.58`** |
| **Midgame（中盘 120 局）** | **`19W / 100D / 1L`**（仅 1 负！） | **`57.50%`** | **`92.50%`** | **`+499.55`** |
| **Endgame（残局 120 局）** | **`17W / 90D / 13L`** | **`51.67%`** | **`56.67%`** | **`+110.43`** |
| **合计 360 局** | **`58W / 288D / 14L`**（决胜胜率 `80.56%`） | **`56.11%`** | **`81.94%`** | **Wilson `[0.5095, 0.6115] > 0.50` ✅** |

- **附：对 `models/best.pt` 180 局跨三阶段加测**：`nn_mcts_32(v4_2)` vs `nn_mcts_32(best.pt)` 取得 **`23W / 144D / 13L = 52.78%`**（开局 `52.50%`、中盘 `49.17%`、残局 `56.67%`，净胜 `+10` 局；因 180 局高和棋率下 `promote=False`，严格遵守 `AGENTS.md` 保留 `models/best.pt` 原封不动）。

---

## 四、生产装车状态与后续建议

1. **已生效的默认加载入口**：
   - `junqi/ai.py::default_v3_model_path()` 首选加载 **`models/v4_2_62ch_rail_attn.pt`**（回退链：`v4_1 -> v4_0 -> v3_2`）；
   - `junqi/nnue.py::DEFAULT_NNUE_PATH` 首选加载 **`models/nnue_v2.jnnue`**（回退链：`nnue_v1.jnnue`）；
   - `junqi/gui.py` 的「专家搜索」与「P4混合智能」模式通过 `resolve_gui_expert_weights()` 默认开启 `nnue_weight = 0.40`（若本地 `.jnnue` 文件不存在则自动无感降级为 `0.0`），现在直接打开 `python -m junqi gui` 即可体验最强 V4.2 混合智能与 `178.7ns` Finny NNUE 搜索。
2. **下一步演进建议**：
   - 当前 `v4_2_62ch_rail_attn.pt` 在 360 局 MCTS 中对 `V3.2` 开/中盘已呈碾压态势（`41胜198和1负`），唯裸网 `JBS-L1` 在 `AL_05`（劣势 69/70 步静步谋和）仍有提升空间；后续可在 `p2_dual_distill` 锚定集中增补 `quiet ∈ [64, 69]` 临界限步样本，并以 `sims=128` 运行长周期 Gumbel RL 冲击 `models/best.pt` 480 局正式晋升线。
