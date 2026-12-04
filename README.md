# 军棋翻棋推演引擎（junqi_engine） v2.0

两人陆战棋 · **翻棋（翻明棋）模式**的 AI 推演与强化学习研究引擎：规则建模 + **AlphaZero/MCTS 深度强化学习自对弈** + 不完全信息搜索 + 局面计算器。

> **版本**: v2.0 (2026-09-07) - 工程化重构版  
> **重要更新**: 
> - ✅ 全新的目录结构与配置文件体系
> - ✅ 传统搜索专家模型 (ExpertSearchEngine) 与官方 APK (ApkNativeAgent) 深度对齐：消除 QSearch 视界盲区、引入 Delta 剪枝与 IDS 25% 耗时控制
> - ✅ 根治中营与角营往复互窜缺陷，全面校准“首翻即据点、依托行营辐射拓荒”实战棋理
> - ✅ 1:1 独立极简纯净 APK 引擎 (ApkSearchEngine)：5 大逆向差异全量对齐（2560 等比估值核、纯明子树拓扑、开局 6 黄金位、Jitter 抖动与 70 步和棋）
> - ✅ 高性能 C++ 原生引擎基础设施 (`src_cpp/`) 与双轨热拔插网桥 (`junqi/core_bridge.py`)：60 字节紧凑内存布局、50~100 倍潜在算力加速、未编译环境透明自动降级
> - ✅ **（2026-09-15）`evaluate_expert` 已移植至 C++**（移植切片 1）：残局单步 4236 → 1225 ms（3.46×），估值函数 5.8~9.0×，`scratch/perf_baseline.py verify --cpp` 逐位一致（worst 5.68e-14）。开关 `ExpertSearchEngine(use_cpp_eval=...)`，默认开、可回滚。
> - ✅ **（2026-09-15）QSearch 也已移植至 C++**（移植切片 2）：残局单步 4250 → 245 ms（**17.36×**，切片 1 后为 1228 ms），中盘 9.84× / 7.74×。开关 `ExpertSearchEngine(use_cpp_qsearch=...)`，默认开、可回滚。
> - ✅ **（2026-09-16）搜索子树也已移植至 C++**（切片 3，`_negamax` + Star1 机会节点）：开局 1542 → 35 ms（**43.70×**），中盘 29.77×，残局 4194 → 221 ms（18.98×）。三切片累计、四档决策全一致。开关 `ExpertSearchEngine(use_cpp_search=...)`。迭代加深根循环仍留在 Python（语义最复杂处不冒险）。
> - ✅ **（2026-09-16）传统搜索 P1 全面增强与 IDS 1000ms 动态时间预算落地**：默认启用 1000ms 时限防护与 IDS 迭代加深；引入战术交火区受限 Star1 消除两回合翻棋盲区；QSearch 增补大子受威胁进营避险；彻底重构 `fit_weights` 消除暗子泄漏、严格守住公共信息边界；`HybridAgent` 升级深度至 3 并全面接通 C++ 高速战术把关。
> - ✅ **（2026-09-17）P1/P2 行为克隆与搜索/价值蒸馏全面缺陷修复与健壮性加固**：冻结模块 BatchNorm 统计量保护；搜索截断（Degraded Search）感知与元数据审计；教师打标冷 TT 独立性；NpzReplayDataset 强制版本守卫（>=3.0.0）与 7 元组规范解包；合成终局局面与真实打标量纲严格对齐；修正 38 通道、尾批保护、Argmax 动作 ID 与防塌缩平衡准确率评估指标。
> - ✅ **（2026-09-17）数据集切分可审计化（根治跨版本评测泄漏）**：导出时把每个 split 的 `.sav` 文件名清单落盘进 `metadata.json`；新增冻结 test 机制（`--frozen-test datasets/canonical_test.json`，test 恒等于 canonical 清单、整批排除出 train/val）；新增 `scripts/audit_dataset_leakage.py` 做跨版本 3×3 交集矩阵与 canonical 守卫（含"零个可审计数据集 ≠ 无泄漏"的兜底）。已反推 `p1_v3` 切分清单（局数+plies 逐项吻合）并冻结 96 局 canonical test，导出 `datasets/p1_v4`（leak_free=True）。
> - ✅ **（2026-09-17）修复混合引擎的重复局面规避缺陷（P2 验收第 4 条）**：`junqi/ai.py` 的 `HybridAgent.choose_actions` 把 `avoid` 判定写成 `a in avoid`（`a` 是 `Action`，而 `avoid` 装的是 `position_key()` 的局面键）⇒ **恒不命中，从不规避重复局面**。修正为 `position_key(nxt) in avoid` 并限定走子（翻子会永久增加公开信息，其局面键不可能与历史键重合）。新增审计脚本 `scripts/audit_p2_game_quality.py`：重复判和率 **24/60 = 40% → 2/60 = 3.3%**（对照 `expert2` 6.7%），非法 0、送旗 1/5798，第 4 条由未通过转为**通过**。
> - ✅ **（2026-09-17）P2 验收第 2、3 条补测**：③ 门控用修复后的引擎复跑 —— 得分率 0.5225 → **0.5475**（Wilson [0.4783, 0.6149]，非劣成立），配对检验 p 0.0463 → **0.0002**，`repetition` 判和 75 → **6**。② 新增 `scripts/audit_p2_phase_stability.py` 做**决策级全量覆盖**压测（三阶段各 200 快照 × 2 引擎，检查异常/返回空/非法动作），六组合**零违规**；对局级三阶段审计 `endgame` ✅、`opening`/`midgame` ❌（两个既有行为探针：往复踱步 2.80×、龟缩拒翻 1.84× 于对照），并用「`git show HEAD:junqi/ai.py` 覆写对照副本」证明该劣势**非本次修复引入**（修复使三阶段全部改善、开局重复判和 75% → 8.3%）。
> - ⚙️ **（2026-09-18）P3 自博弈解锁计划启动（A1/B1 落地）**：热启动基座改为**按实测 Value 健康度选择**（`select_warmstart_base` + `--base` / `--require-healthy-base`），不再按文件名顺序取第一个。实测**三个血统干净的候选全部不达标**（0.361 / 0.318 / 0.354，线 0.45），而 p1_v2 血统的 `models/best.pt` 得到 **0.735 / 0.288** —— 与旧注释那句"实测 0.735/0.288"逐位吻合，**证实那是污染测量**，该模型已移出自动候选表。对手结构新增 `--opp-preset diverse_hard`（mirror 0.20 / expert 0.30）。计划全文见 [docs/05-ExecutionPlans/P3_SELFPLAY_UNLOCK_PLAN_2026-09-18.md](docs/05-ExecutionPlans/P3_SELFPLAY_UNLOCK_PLAN_2026-09-18.md)。
> - 🎯 **（2026-09-18）Value 标签参考系根因定论与修复 → 新验收集 `p1_v5` 上线 + A3 达成**：查实 `junqi/dataset.py` 把 `list.cfg` 的 P1/P2 索引当**引擎座位号**比较（引擎 seat 0 ≡ 该文件先手方）⇒ **约一半对局标签整体反向**，这正是上一批"探针不可信"的根因（定证：按颜色参考系时 test/val/train 子力方向 AUC 0.7602/0.8501/0.7820，并与引擎自身终局判定 **63/63** 一致；按座位号仅 34/63）。修复后重导出 `datasets/p1_v5`（冻结 96 局 test、leak_free、sha256 可复现），纯子力差 AUC **0.2946 → 0.7605**；验收线重建为 平衡acc ≥0.45 / MAE <0.55 / **AUC ≥0.70** / 无塌缩，实测 **`models/bc_v5.pt` 达标**（0.4515 / 0.5177 / 0.7190），`--require-healthy-base` **如实报通过** ⇒ **P3 的 Value 前置（A3）解除**。⚠️ 同时查明：旧候选的高分来自血缘/泄漏（`best.pt` 策略 Top1 在本测试集上虚高到 52.90%，没见过的基座只有 ~25%），且**在真正未见的局面上目前没有任何 Value 头能超过"单特征规则"**。详见 docs/CHANGELOG.md 第二十四批。
> - 🔬 **（2026-09-18）按性价比加固（第二十五批）**：① **对局级泄漏审计** —— 冻结 test 的 96 局里 **60 局（62.5%）在 `p1_v2/train` 内**（+val 9 +test 16 = 88.5%），状态级 83.3% 重叠中 **99.7% 属真泄漏**（"公共状态碰撞"假设不成立）；② **认输安全判据**（新增 `resign_tracker_metrics` 忠实模拟 ResignTracker + `--require-resign-safe`）—— `bc_v5.pt` 触发 13 局、精度仅 **53.8%** ⇒ **P3 必须 `--no-resign`**；③ **Value 上限探测** —— 17 维显式特征的线性模型 AUC **0.859/0.955** ≫ 网络 0.719/0.786 ⇒ 差距是**网络没用上信息**，不是任务噪声；④ **基座稳健性** —— 先修掉 `train_bc` 同种子不可复现（cuDNN 非确定性），修好后多种子复测 **5 seed 仅 1 个过线**（均值 0.4453 vs 线 0.45）⇒ "A3 达成"是**单产物层面**成立、**配方层面脆弱**（见 `models/LEGACY.md`）。
> - 🛡️ **（2026-11-22）全项目人机棋力深度审计与 P0/P1/P2/P4 系统性修复（冻结 P3）**：① **解锁人机真实搜索深度（P4）** —— GUI 切换默认引擎为 C++ 加速 `expert`，上线四档自适应 IDS 时限（`快 0.4s / 标准 1.8s / 深算 5s / 大师 20s`，`max_depth` 最高 20，跨步复用置换表与信念跟踪，实测开局达 `d=9`、中局达 `d=6`/269 万节点、残局达 `d=9`/685 万节点）；② **方案 B 百元分制校准与估值反噬根除（P1）** —— 校准 `SI:140 / JUN:112 / ZHA:58(+10) / SHI:78` 级差（杜绝炸弹贱卖炸中小子与军长撞炸弹），修复 `quiet>=35` 估值 0.25× 断崖导致的优势方故意送大子重置时钟反噬，补齐双端（Python + C++ 逐位一致）铁路直线远程威胁扫描、同级护航净亏识别、QSearch 铁路威胁进营避险、根节点 Zobrist 入树防往复判和盲区及 APK 引擎驻营空着致盲；③ **公共信息边界与混合引擎修复（P0/P2/P4）** —— `JunqiNet.predict_state/predict_batch` 强制 Policy 头走 `world=None` 公共态（零暗子泄漏、零 OOD），`HybridAgent` 与 `HybridDecisionEngine` 统一 `ply_depth=1` 搜索视野、引入有界对数先验截断并修复劣势局未搜索尾部反超 bug。镜像换边配对赛（`seeds=202601..202610`）新默认引擎对旧 GUI 默认引擎 **20 胜 0 和 0 负（100%）**。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第二十七批。
> - 🧭 **（2026-11-23）对称公共信息随机博弈（Symmetric-Information Stochastic Game）底层架构正本清源与 P3 44 轮（2,816 局）自博弈显著超越蒸馏基座（P0/P1/P2/P3/P4）**：① **Stochastic MCTS（`junqi/mcts.py`）** —— 引入显式翻棋机会节点（`outcomes[(color, rank)]` 按 `remaining_types()` 无偏抽样并路由至独立后继决策节点），全树及自博弈样本 100% 采用 `world=None` 纯公共态，实装 KataGo 式根狄利克雷劣着剪枝与 `T=1.0` 训练目标解耦；② **Python/C++ 64 位 Zobrist 逐位对齐** —— 双端共享 TT `depth>=3` 子树估值残差归零至 `<= 1e-9`；③ **P2 双头协同蒸馏（`junqi/p2_dual_distill.py`）** —— 产出 `models/dual_distill_v1.pt`；④ **单卡集中动态微批推理与 P3 44 轮自博弈演进（`junqi/gpu_infer_server.py`、`junqi/train_rl.py`）** —— `p1_v5/test` 连续 44/44 轮 100% 达标，产出 `models/p3_selfplay_best.pt` 在 480 局跨三阶段配对门控中以 **`87胜351和42负`（`0.5469`, `p=3.3e-6`）** 显著击败蒸馏基座。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第二十八至三十三批。
> - 🚀 **（2026-11-23）P3 正式门控晋升收官与 P4 强混合引擎 / GUI 校准胜率交互 / 自动熔断全量落地**：① **默认权重正式升级** —— `p3_selfplay_best.pt` 在 200 局配对门控中以 **`93胜103和4负`（得分率 `0.7225`, 决胜胜率 `95.88%`, `SPRT=accept_h1`）** 正式晋升更新 `models/best.pt`（旧反向权重自动备份）；② **P4 强混合引擎重构（`junqi/hybrid_engine.py`、`junqi/ai.py`）** —— 100% 全明子走法覆盖 + 根 PVS 零窗口与 Star1 机会节点界剪枝 + 相对最大概率对数先验融合 `log(P(a)/P_max)`，同种子对阵 C++ `expert2` 拔旗战绩从重构前 `1:9` 逆转为 **`9:3`**（`p4hybrid` 总战绩 **`10胜83和7负 = 0.5150`** 正面击败 `expert2`；`hybrid2` 裁决 **`61胜39负 = 0.610`**），对阵 `search2` 200 局打出 **`74胜120和6负`（决胜胜率 `92.50%`, `SPRT=accept_h1`）** 远超 P4 `≥60%` 验收线；③ **P4.3 GUI 与 P4.4 守护（`junqi/gui.py`、`junqi/train_rl.py`）** —— 全模式接入缓存 CPU 毫秒级校准胜率条、新增玩家【认输】按钮与 AI 智能求和/绝境主动认输/僵持主动提和，训练主循环实装 7 维自动熔断器（`check_circuit_breaker`）与晋升 Value 硬否决门。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第三十四批。
> - 🧬 **（2026-11-23）路线 B：V3 `62ch` 公共记牌特征 + `12×128` 扩容网络全链路演进（`36k` 教师打标 → 双头协同蒸馏 → `34` 轮高模拟联盟自博弈 → `680` 局跨代总决赛门控，P2/P3/P4）**：① **表征突破** —— 导出无泄漏 `datasets/p1_v6_62ch`（`760/95/96` 局）与新版 C++ `d=4` 教师集 `datasets/p2_teacher_v3_62ch`（`32k+4k`），蒸馏基座 `models/v3_62ch_distill.pt` 在 `p1_v6_62ch/val` 上 `AUC` 跃升至 **`0.8587`**（逼近 17 维特征理论上限 `0.859`），独立留出 `test` 达 `AUC=0.8012`、`Tac_KL=0.4727 / Tac_Top1=0.3379`；② **34 轮（`2,176` 局，`sims=200→230`）跨代联盟自博弈** —— 连续 24 轮（`Ep 11→34`）100% 通过 `p1_v6_62ch/test` 健康验收，定向残局课程（`curriculum=0.45`）将跨代残局得分率从 `Ep 20` 的 `0.4300` 逆转拉升 **`+10.0pp`** 至 **`0.5300`（`36胜140和24负`, 配对 `Δ=+112.6, p=0.0161`）**，总冠军 `models/v3_62ch_selfplay_best.pt`（`bal_acc=0.4768, AUC=0.8026, MAE=0.4930`）在 **480 局跨三阶段 `nn_mcts_48` 配对总决赛**中对阵 43 轮现役 `models/best.pt` 取得 **`67胜358和55负`（综合得分率 `0.5125`，决胜胜率 `54.92%`，开/中/残全场景 `≥0.500`）**，`p4hybrid` 对 `expert2` 100 局正面 **`11胜79和10负 (0.5050)`、裁决 `61胜39负 (0.6100)`**；③ **严谨晋级治理** —— 因 480 局高和棋率下整体 Wilson 下界 `0.4679 ≤ 0.500`（未达硬晋级线）且单次前向 CPU `p4hybrid` 模式下轻量 `6×128` 仍具微秒响应与校准优势，严格遵守 `AGENTS.md` **保留 `models/best.pt` 不变**，将 V3 树搜索冠军独立发布于 `models/v3_62ch_selfplay_best.pt`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第三十七批。
> - 🧠 **（2026-11-24）中后盘战略与战术治本三大机制落地（零硬编码罚分补丁，P1/P3/P4）**：① **根除机会节点「鸵鸟翻棋视界漏洞」（`src_cpp/src/expert_search.cpp`、`junqi/search.py`）** —— 双端逐位一致（`<= 1e-9`）在几率前沿截断处接入 2 层静态吃子穿透（交火区/铁道逐分支 `_qsearch` + 孤立暗格 `O(1)` 悬子差值继承）并修正 PVS 全窗口重搜 `[-beta, -alpha]`，彻底消灭“树内靠随便翻闲棋冻结敌炸弹轰司令”的视界盲区；② **KataGo 式动态战斗欲（`Contempt`）与焦点深算采样（`Playout Cap Randomization`）（`junqi/mcts.py`、`junqi/train_rl.py`、`junqi/gpu_infer_server.py`）** —— 不改客观终局标签，在搜索选点引入视角感知和棋蔑视效用 `U = P_win - P_loss - c * P_draw` 破除 70 步拖和局部最优，支持 `--contempt` 与 `--focal-sims / --focal-prob`（对明炸弹/裸露司令高张力局面自动翻倍倾斜深算预算，仅深算步入 Policy 池）；③ **「C++ 战术安全走廊 + GPU `62ch` 神经网络长线战略 MCTS」双脑真融合（`junqi/hybrid_engine.py`、`junqi/gui.py`）** —— 修复后继态 `seat=child.turn` 同分布视角，先由 C++ PVS 走廊边界锁死战术底线，再在无损走廊内运行 `~1500 sims` Contempt 战略树；在真人复盘 `game_20261123_232931.json` 原盘验证中，第 `73` 手从死循环改为 **`走蓝司令(7,0)->(6,0)` 主动跳出左路深坑**，第 `103` 手从坐等被炸改为 **`走蓝连长(7,1)->(6,0)` 主动腾空行营救下蓝司令**。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第三十八批。
> - 📊 **（2026-11-24）根治「炸弹碰排长」单走子先验回声缺陷 & 上线 GUI KataGo 实时胜率选点图层 & 修复「出营吃子与对手延迟翻棋搜索视界非对称」（P1/P3/P4）**：① **根除孤立劣质走子 55% 先验膨胀与炸弹亏本自爆（`junqi/mcts.py`、`junqi/hybrid_engine.py`、`junqi/search.py`）** —— 修复 `balance_move_flip_priors` 按合法走子数与原始网络置信度双重封顶（单走子上限 `<=16%`），关闭 `safe_corridor` 子集强制 55%/45% 配额并改用访问置信度收缩 `Q` 增益，增补 `is_unfavorable_bomb_trade` 炸弹期权保护（豁免紧急护旗与残局清核）；② **根除「先占营后吃子 vs 先出营吃子后占营」搜索视界非对称（`junqi/search.py`、`src_cpp/src/expert_search.cpp`、`src_cpp/src/expert_qsearch.cpp`）** —— 双端逐位一致（`<= 1e-9`）在 `chance_flip_`（`ply_depth==1, depth>=2`）接入经 `_qsearch` 验证的第 3 层静步延续增量 `quiet_1ply_delta`，补齐 `_qsearch` 刚吃子交火后（`quiet<=1`）受威胁中小子一步退回空营避险，并将铁道局部逐分支 `_qsearch` 精准收敛至四向直连明子（`rail_attack_link`）；在 `game_20261124_020547.json` 原盘复测中第 `43` 手 AI 升至 `d=4` 改走安全撤回 `走团长(4,4)->(6,4)`，第 `44` 手 `军长吃团长`（`+294.80` 胜 `73.2%`）与第 `68` 手 `司令吃军长`（`+412.72` 胜 `50.1%`）双双锁定 `#1` 主选点；③ **KataGo / Lizzie 风格实时预测走法与胜率可视化（`junqi/gui.py`）** —— 新增两段式非阻塞后台推演（快扫预览 + 深算精算刷新，严格 `world=None` 零暗子泄漏），在棋盘实时叠加 `#1~#5` 青/绿/琥珀色选点框、方向箭头与胜率/分值/访问量胶囊徽章（自动避让明子中央军衔文字），配套右侧单行对齐暗色候选面板与【棋盘图层】一键开关。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第三十九、四十批。
> - 📏 **（2026-11-24）上线 JBS 科学量化评测基准（L1 六维棋理题库 + L2 原生 `12×5` 微缩战区复式接力赛）、根除残局杀棋绕圈/误判死和缺陷 & 打通「CDC 残局深搜蒸馏 + 微战区快节奏 RL」全管线（P1/P2/P3/P4）**：① **原生 `12×5` 同拓扑微缩战区（`junqi/micro_sandbox.py`、`junqi/endgame_gen.py`）** —— 严格保持 50 子编制守恒与双旗在盘（顺手修复旧 `endgame_gen.py` 漏放敌方军旗导致残局课程无旗可拔的历史缺陷），构造 `half_board_brawl`（等效 `6×5` 半场快战，均长 `40.7` 手）、`fortress_breaker`、`bomb_commander_duel` 与 `open_endgame_sprint` 四大快战轨道，`62ch` 特征零损耗直通大盘；② **JBS 两级量化标尺（`junqi/jbs_suite.py`、`scripts/run_jbs_benchmark.py`）与首测除虫** —— 建立 36 道零方差六维题库与复式同牌换边接力评测，首测揪出并修复 `HybridDecisionEngine` 强制杀棋区间软偏置覆盖 `WIN_SCORE - ply` 绕圈及 `is_dead_draw`（Python + C++ 双端对齐）在优势方先手可一步困毙获胜时提前误判 `1v1` 死和两处 bug；修复后 `p4_hybrid` 在 **JBS-L1 拿下 `91.67/100` 总分**，在 **JBS-L2 48 局接力赛**以 **`17胜25和6负 = 61.46%`（`p=0.0018`, `Elo +81.1`）** 显著击败 `expert2`（优势转化率 `83.3% vs 33.3%`，每百步踱步率 `8.77 vs 47.57`，平均收官 `33.1` 手）；③ **训练主干接口全打通（`junqi/p2_dual_distill.py`、`junqi/train_rl.py`）** —— `label_teacher` 新增 `--micro-ratio` 与 `--endgame-max-depth`（少暗子/零暗子残局自动加深至 `d=6~9` 并在强制杀棋区间收紧软化温度至 `0.8`），`train_rl` 新增 `--micro-prob` 对称换边微战区高密度自博弈课程。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十一批。
> - 🏆 **（2026-11-25）V3.1「微战区自适应深搜蒸馏 + 动态 Contempt 焦点自博弈 + JBS 三重门控」8 小时全链路演进收官（P2/P3/P4）**：① **零降级微战区深搜教师与双头蒸馏（`junqi/search.py`、`datasets/p2_teacher_v4_micro_62ch`、`models/v3_1_62ch_micro_distill.pt`）** —— 修复 `ExpertSearchEngine.search` 在 `exact_root_scores=True` 下高层超时覆盖已完成低层完整根分的缺陷（`42,000` 混合局面降级率从 `20%` 压降至 **`0.00%`**），蒸馏基座教师 KL 骤降 **`57.9%`**（`0.9255 -> 0.3898`），64 局微战区接力赛首战即以 **`21胜22和5负 = 66.67%`（`SPRT=accept_h1`）** 击败上代冠军；② **30 轮（`2,296` 局，`94,218` Policy / `186,576` Value 样本）微战区-全盘两段式联盟自博弈** —— 连续 **30/30 轮**通过 `p1_v6_62ch/test` 健康度验收且零熔断回滚，总冠军 `models/v3_1_62ch_micro_best.pt`（`bal_acc=0.4732, AUC=0.8016, MAE=0.4962`）裸网 `JBS-L1` 总分从基线 **`50.14` 跃升至 `62.22`（`+12.08` 分，平均遗憾腰斩 `-53.7%`，优势破循环裸网满分 `100.0`）**，80 局微战区接力赛以 **`21胜49和10负 = 56.87%`（`p=0.0151`，优势转化率 `60.0% vs 20.0%` 提升 3 倍，收官手数 `23.8 vs 49.6` 手提速逾 2 倍）** 全轨道战胜上代 `v3_62ch_selfplay_best.pt`；③ **跨阶段 480 局正式门控与 `p4hybrid3` 实战大捷** —— 在 480 局 `nn_mcts_48` 配对总决赛中对阵 `models/best.pt` 斩获 **`80胜368和32负`（净胜 `+48` 局，为上代 `+12` 局的 4 倍，综合得分率 `0.5500`，Wilson 95% CI `[0.5053, 0.5939]` 首次突破 `>0.500` 下界，决胜胜率 `71.43%`，`p=2.2e-6`，残局 `SPRT=accept_h1`）**；搭载新冠军的 GUI 同深度 `p4hybrid3` 对阵 `expert2` 中盘 100 局打出 **`27胜71和2负 = 0.6250`（决胜胜率 `93.10%`，拔旗 `18:2`、困毙 `9:0`，`SPRT=accept_h1`，裁决 `76:24`）**，微战区 `p4_hybrid` 优势转化率达 **`100.0%`**。按 `AGENTS.md` 硬判据保留 `models/best.pt` 不变，`gui.py`（`p4_hybrid` 模式）默认优先加载 `models/v3_1_62ch_micro_best.pt`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十二批。
> - ⚡ **（2026-11-25）双端非线性残局棋理 + `Rank.ZHA` 假死和根治 + 跨回合随机 MCTS 子树复用与 GUI 后台思考（Pondering）全量上线（P1/P4）**：① **根除 `is_dead_draw` 炸弹枚举比较缺陷与补齐三大双端非线性棋理（`junqi/analysis.py`、`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`、`junqi/search.py`）** —— 修复 `Rank.ZHA(20) > Rank.SI(13)` 把持炸方误判为拥有压死司令无敌大子及交火期（`quiet < 12`）提前归零死和的历史级漏洞，Python 与 C++ 逐位一致（残差 `< 1e-11`）补齐「唯一工兵火种溢价（`+18.0`）」「高阶主帅与炸弹入营掩体价值」「营外司令/军长零路死棺重罚（`-28/-20`）与零空营暴露折价」及根层子博弈完美性时效微调（腾笼救主、受直瞄一步入营、严禁弃营资敌与出营踏空伪机动），并修复纯 Python `QTT` 跨 `quiet/ply` 哈希串表；在未改一字的 **JBS-L1 36 题基准**上，`p4_hybrid` 总分从 **`88.33` 跃升至 `92.64`（Top-1 `80.6% -> 88.9%`，恶手率 `8.3% -> 2.8%`，白吃扑杀/炸弹纪律/优势破循环三项满分 `100.0`，主力避险 `63.3 -> 80.8`）**，`expert3` 同步从 `85.00` 升至 **`89.72`**；在 **JBS-L2 48 局接力赛**中对阵同步增强后的 `expert2` 斩获 **`20胜19和9负 = 61.46%`（`p=0.0018, Elo +81.1`，四大轨道全胜，`bomb_commander_duel` 首次以 `2W/10D/0L` 破冰赢棋，优势转化率 `100.0%`，踱步率降至 `7.95`）**；② **深度门控 Contempt + 跨回合机会子树继承 + GUI Pondering（`junqi/mcts.py`、`junqi/hybrid_engine.py`、`junqi/gui.py`、`junqi/selfplay.py`）** —— 对齐 `p4hybrid` 默认深度至 `d=3` 并对浅层无 MCTS 模式自动衰减 `Contempt`，上线线程安全 `MCTSTreeBank`（支持跨 1~2 层走子与翻棋 `outcomes[(color, rank)]` 全部机会分支无损克隆继承，严格 `world=None` 零暗子泄漏）及 GUI 玩家思考期 `160 sims/片` 增量后台 Pondering（点击中断延迟 `<35ms`）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十三批。
> - 🎯 **（2026-11-25）`2v1 / 3v2` 残局多打少围杀势能 + 兑子降维链修复 + 极简残局自适应深算 `d=4~6` 上线（P1/P4）**：① **精确逆推与死和修正（`junqi/analysis.py`、`src_cpp/src/eval_expert.cpp`）** —— 实证 `12×5` 全盘 `2v1` 精确逆推（`185,136` 态，必杀网 `P95=7 / max=9` 半回合），修复 `is_dead_draw` 仅统计严格大于 `>` 而将可兑子降维的 `3v2`（如 `司+旅+旅 vs 双营旅+旅`）误判死和的历史盲区；② **双端逐位一致（`<1e-11`）残局合围与工兵护航梯度（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）** —— 新增 `(m+1)v m` 兑子简化激励（`3v2 -> 2v1` 净增益 `+14.0`）、双猎手收敛、半场中营封锁、安全逃逸格剥夺及工兵排雷/重兵护航势能；③ **极简残局自适应加深与 `quiet` 动态增压 Contempt（`junqi/hybrid_engine.py`、`junqi/micro_sandbox.py`）** —— 零暗子少子残局（`base_d>=3`）自动深化至 `d=4~6`（零时限附 `55ms` 安全上限），并新增 `encirclement_2v1` / `simplify_3v2` 微战区轨道；实测 `p4hybrid3` 在 **`2v1` 围杀胜率由 `25.0%` 跃升至 `80.0%`（和率 `75% -> 20%`）**、**`3v2` 双营降维胜率由 `10.0%` 飙升至 `60.0%`（`6×`，和率 `90% -> 40%`，重复和棋归零）**，**JBS-L1 刷新全历史最高纪录：`p4_hybrid = 93.47`、`expert3 = 92.50`（平均遗憾双双归零至 `0.00`）**，100 局中盘大棋盘实战门控困毙胜局由 `9` 增至 **`13`（`+44.4%`）**、`SPRT=accept_h1`（`t=+6.08`）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十四批。
> - 🧱 **（2026-11-25）V3.2 破和去噪全链路前置接口打通（P1/P2/P3/P4）**：① **P1 护雷守军驱离与工兵直达安全通道封板（`junqi/eval_expert.py`、`src_cpp/src/eval_expert.cpp`）** —— Python/C++ 逐位一致（`<1e-11`）补齐护雷/护旗敌方守军计数清障、强子定向驱离压迫及工兵直瞄无守敌雷通道势能（`JBS-L1` 稳守 `p4_hybrid=93.47 / expert3=92.50` 零遗憾）；② **全 7 轨微战区接入蒸馏与自博弈（`junqi/micro_sandbox.py`、`junqi/p2_dual_distill.py`、`junqi/train_rl.py`）** —— 新增 `sapper_escort`（工兵护航排雷）微战区，将原 4 轨与新增 3 轨（`encirclement_2v1 / simplify_3v2 / sapper_escort`）共 7 条赛道统一接入 `label_teacher` 与 `train_rl`；③ **和棋去噪 Policy 截断 + 不对称破和采样 + 真死和提前终止与 GUI 原因明示（`junqi/train_rl.py`、`junqi/selfplay.py`、`junqi/analysis.py`、`junqi/gui.py`、`junqi/__main__.py`）** —— 新增 `--draw-policy-max-quiet`（默认 `20`，滤除和棋局尾段营间互倒步进 Policy，同时 Value 池严格保留客观 `0.0`）、`--asym-prob`（不对称高算力破阵采样，仅采主侧高模拟 Policy 零污染 Value）、`early_dead_draw`（严格结构死锁 `quiet>=16` 提前止损提速自博弈与门控）及 GUI 中文死和判据弹窗明示（`87` 项全链路回归单测 100% 通过）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十五批。
> - 🔧 **（2026-11-25）实战复盘五大根因专项根治：中盘搜索提速 `2×~3.5×` + 根除“守营养肥敌子” + 明炸弹拆弹护主 + 反逛街纪律（P1/P4）**：基于真实展示对局 `game_20261125_2021_02_p4hybrid_vs_expert.json` 逐手剖析，在 Python 与 C++ 双端逐位一致（`< 1e-11`）落地五项治本修复：① **中盘搜索提速** —— `QSearch` 避险门控收敛至前两层（`qply<=1`）、`chance_flip_` 静步前瞻精选战术静步 + fail-hard `beta` 剪枝 + 同节点 `null_b` 缓存 + 深层 `flip_qdepth=1` + 根层 Top-8 关键子力分层 Star1，叠加 `HybridDecisionEngine` `d>=3` 翻棋收敛至 Top-3，中盘 `d=3` 耗时由 `371~466ms` 压降至 **`107~224ms`**；② **按被攻目标去重根治“三营养肥一连长不吃”与守营强迫症** —— `camp_siege` 与 `attack/attack_camp/threat` 改为按受害格位去重取最大威胁（单敌子绝不被多营叠刷 3 次假分），同步平滑行营基础/中营/矩阵权重（`camp_matrix_weight: 12->6`）；③ **明炸弹活性威慑与营外司/军暴露重罚** —— 驱动冗余工兵/小子主动拆掉暴露敌炸弹保护军长/司令，且总值严控低于军长杜绝己方炸弹乱撞小子；④ **反无章法逛街与残局营间空窜守卫** —— `ExpertSearchEngine.search` 补齐 `compute_root_urgency_adjustment`（新增中盘 `hidden>=12` 弱子无目的道路逛街 `-5.0` 与立即入营时效微调），修复根层 PVS `bounded` 伪战胜翻棋漏洞并收紧强制杀棋 `soft_scale=0.0`，扩展 `is_idle_camp_shuttle` 拦截纯明残局无推进跨营空窜；⑤ **敌旗暴露后提前激活工兵破阵（`hidden<=24` 按 `0.60` 权重）**。新增临床回归套件 `tests/test_game02_clinical_fixes.py`（并同步修掉 `lock_hidden` 翻出自子倒扣 `-1.0` 与 `depth==3` 空营旁翻棋偶数层 `-6.0` 截断误差两处客观 bug，零人为翻棋偏置），全量核心 `136` 项测试（含全深度 `test_p4_cpp_search.py`）**100% 通过**，`JBS-L1` 稳守 `p4_hybrid = 93.47`（平均遗憾 `0.00`），`sapper_escort` 转化率达 `80%`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十六批。
> - 🏅 **（2026-11-26）V3.2「Batch-46 无盲区全 7 轨微战区深搜蒸馏 + 破和去噪不对称联盟自博弈 + JBS / 480 局三重门控」8.4 小时全链路演进收官（P2/P3/P4）**：① **全 7 轨零降级深搜教师与双头协同蒸馏（`datasets/p2_teacher_v5_breakout_62ch`、`models/v3_2_62ch_breakout_distill.pt`）** —— `36,000+4,000` 混合局面（`55%` 全 7 轨微战区，`d=3->7`）实测降级率 **`0.00%`**，蒸馏后教师 KL 再降 **`55.7%`**（`0.8006 -> 0.3544`）、裸网 `JBS-L1` 由 `62.22` 跃升至 **`66.67`**；② **32 轮（`2,560` 局，`104,847` Policy / `140,761` Value 样本）破和去噪两波联盟自博弈** —— 全程 32/32 轮 100% 通过 `p1_v6_62ch/test` 独立健康验收且零熔断（`cand_v3_2_ep10.pt` 裸网 `JBS-L1` 飙升至 **`70.56`**、恶手率压至 `13.9%`），经 7 席选拔与 64 局巅峰加赛决出总冠军 `models/v3_2_62ch_breakout_best.pt`（`bal_acc=0.4635, AUC=0.7864, MAE=0.4999`）；③ **三重权威标尺全面超越上代** —— 标尺 1：微战区 `JBS-L2` 批推理 48 局以 **`17胜23和8负 = 59.4%`（`fortress_breaker` 破阵率 `66.7%`）**、官方串行 80 局以 **`15胜52和13负 = 51.25%`（均胜步从 `38.0` 手压缩至 `26.7` 手）** 击败 V3.1 总冠军，`p4_hybrid(v3_2_best)` 对阵 Batch-46 新版 C++ `expert2` 48 局打出 **`16胜28和4负 = 62.50%`（决胜胜率 `80.00%, p=0.0002, SPRT=accept_h1, Elo +88.7`，四轨全胜、破铁桶阵 `100.0%`）**；标尺 2：480 局 `nn_mcts_48` 对阵 `models/best.pt` 斩获 **`63胜403和14负 = 0.5510`（净胜 `+49` 局超越 V3.1 的 `+48` 局，败局由 `32` 局腰斩 `-56.3%` 至 `14` 局，决胜胜率由 `71.43%` 跃升至 `81.82%`，Wilson 下界 `0.5063 > 0.500`，`p=9.4e-11`，开/中/残全线 `>0.500`、残局 `38W/155D/7L = 0.5775, SPRT=accept_h1`）**；标尺 3：大棋盘中盘 100 局 `p4hybrid3 vs expert2`（新版强搜索基线）斩获 **`22胜74和4负 = 0.5900`（决胜胜率 `84.62%, p<1e-5, SPRT=accept_h1`，裁决 `68:32`）**，`game_02` 临床关键步（含 Ply 50 主动拆弹）全数命中。严格遵守 `AGENTS.md` 硬门槛保持 `models/best.pt` 不变，新增 `default_v3_model_path()` 并将 GUI `p4_hybrid` / `jbs_suite` 默认 V3 权重升级至 `models/v3_2_62ch_breakout_best.pt`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十七批。
> - ⚙️ **（2026-11-26）纯算法硬核三大升级：C++ `1v1/2v1` 精确逆推残局库（DTM） + 走廊窗口 PVS 与多核根层并行搜索（YBWC SMP） + 漏口翻棋与残局 MCTS 门控校准（P1/P4）**：① **C++ 线程安全 LRU 逆推残局库（`src_cpp/src/endgame_tb.cpp`、`junqi/core_bridge.py`、`junqi/search.py`）** —— 基于 Dial 桶式队列逆向归纳精确求解纯明无夺旗 `1v1`（`7,200` 态）与 `2v1`（`212,400 / 432,000` 态）最长 `120` 半回合精确困毙步数（DTM），遵循 Syzygy 准则仅在精确必胜/必败（`outcome != 0` 且满足 70 步时钟）时 `O(1)` 返回 `±(WIN_SCORE-(ply+dtm))`，Python/C++ 双端逐位一致（`< 1e-11`），使 `3v2` 兑子简化残局仅需 `depth=1` 即可看穿入表必杀，并从图论上严格证伪了“单雷全开放五连营下非工兵 `2v1` 可强杀驻营单子”的伪命题（三角护旗雷下驻营 `dtm=3` 必杀、底角 `(0,4)` 追捕 `dtm=7` 必杀）；② **战术走廊窗口 PVS + C++ 多核根并行搜索（`src_cpp/src/expert_search.cpp`、`junqi/hybrid_engine.py`）** —— 根治 `exact_scores=True`（GUI KataGo 实时图层 / 提示 / 复盘遥测）全窗口失速，前 3 主变保持全窗口、第 4 候选起启用走廊下界零窗口快筛，并实现全程释放 GIL 的 C++ YBWC 多核并行分发与跨线程原子停止守卫（主进程限时实盘自动多核，多进程 Worker 与定深单测固定单核防超订）；实测复杂中盘 `exact_scores=True` 6 核较单核再提速 **`3.71×`**（最优着法与走廊内精确分 **100% 一致**），同种子 `380ms` `topn=5` 实盘 `d<=2` 塌陷率从 **`19.5%` 清零至 `0.0%`**、`d>=3` 达 **`100.0%`**、`d>=4` 穿透率从 `0.0%` 跃升至 **`69.0%`**；③ **无援空营漏口翻棋纠偏与少暗子 MCTS 收缩** —— 剥离无友军策应孤立空营旁翻棋的 `+40,000` 虚高扩张分，对 `hidden<=6` 残局平滑缩放战略 MCTS 权重（`0.25×/0.35×`），`JBS-L1` 平均遗憾保持 `0.00`、`JBS-L2` 48 局对 `expert2` 斩获 **`18胜23和7负 = 61.46%`（`p=0.0001`，四轨全胜）**，20 文件共 **`173/173`** 项核心测试全部通过。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十八批。
> - 🔍 **（2026-11-26）修复铁路围死困毙（`immobilized`）漏判 + 上线实战对局（`games/`）分差断崖反事实错题归因管线（P0/P2/P4）**：修复 `state.py` 与 `expert_qsearch.cpp` 铁路分支漏检攻击合法性导致残局铁路棋子被地雷/行营封死时漏判困毙的同源缺陷；新增 `python -m junqi mine_game_blunders`（`junqi/blunder_attribution.py`），在严格 `world=None` 纯公共态下自动扫描 `games/` 全量历史对局（42 局 / 7,436 手耗时 `30.9s`），精准剥离 58 处纯翻牌坏运气，捕获 67 处 AI 实战恶手与 96 处 V3.2 裸网潜伏盲区，并按对局零泄漏导出 62ch 错题集与 80/20 防遗忘微调集。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第四十九批。
> - ♟️ **（2026-11-26）第一梯队收官：C++ `1v1/2v1` 含炸弹与工兵（排雷/拔旗）广义逆推残局库 + 200 局实战体检 + `1,216` 题三阶段均衡外科微调（P1/P2/P4）**：扩展 `endgame_tb.cpp` 纳入 60 位工兵铁路转弯位图洪泛、地雷单调递减 DAG 记忆化逆推及“炸弹主动开护旗雷耦合 `1v1` 拔旗”精确必杀；200 局大棋盘体检中同种子中盘 100 局升至 **`24胜73和3负 = 0.6050`（决胜胜率 `88.89%, SPRT=accept_h1`）**；合并 237 局（`47,898` 手）构建 `1,216` 题零泄漏错题库并经三阶段均衡微调产出 `models/v3_2_1_62ch_surgical_cand.pt`，`JBS-L1` 裸网升至 **`68.89`（遗憾降 `22.7%`）**，`p4_hybrid` 三维满分、Top-3 达 **`94.4%`**，`JBS-L2` 48 局斩获 **`19胜21和8负 = 61.46%`（均胜步压至 `22.7` 手）**。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十批。
> - 🌐 **（2026-11-27）第二梯队收官：C++ 多核无锁共享置换表（`SharedTT`）+ V4 `60-Token` 全局铁路拓扑自注意力主干换代（P1/P2/P3/P4）**：① `expert_search.cpp` 实装 Hyatt 64-bit XOR 无锁共享置换表（`2^20` 槽、41 位定点无损编码杀棋分），4 核冷启动压测 `tt_hits` 提升 **`3.80×`**、`d>=3` 穿透率翻倍（单核保持 `<1e-11` 逐位一致）；② `junqi/net.py` 新增 `RailGlobalAttentionBlock`（5 维纯公共铁道几何偏置 + Pre-LN + 零初始化输出投影，Step-0 与 V3.2 零误差等价，`load_from_file` 自动识别），经 `42,353` 条全谱系教师+错题两阶段解耦热启动产出 `models/v4_0_62ch_rail_attn.pt`：常规集 Top-1 `25.45% -> 31.67%`（KL `-51.5%`）、独立错题集恶手率 `65.1% -> 53.8%`、`p1_v6_62ch/test` 全项达标，`JBS-L1` 裸网 Top-3 跃升至 **`91.7%`**（`68.33` 分），`JBS-L2` 48 局对 `expert2` 创历史新高 **`19胜23和6负 = 63.54%`（决胜胜率 `76.00%, SPRT=accept_h1, Elo +96.5`）**，100 局 `nn_mcts_48` 未经自博弈即对 32 轮 RL 冠军 V3.2 取得 **`9胜83和8负 = 0.5050`（对称裁决胜率 `60.0%`，`paired_Δ = +70.63`）**。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十一批。
> - ⚡ **（2026-11-27）第三梯队推进：C++ 嵌入式超轻量纯公共态稀疏定点 NNUE 叶节点评估器（`428.5 KB` / `595 ns`）（P1/P2/P4）**：实装 `1,648 -> 128×2 -> 32 -> 1` AVX2 寄存器驻留双视角反对称整数定点核（`src_cpp/src/nnue.cpp`、`junqi/nnue.py`），严格 Turn-Invariant 根除 QSearch 吃子换手倒扣悖论，Python/C++ 双端 `0.0` 误差逐位对齐；经 `133,752` 条样本联合 V4 全局注意力与深搜前瞻 QAT 蒸馏产出 `models/nnue_v1.jnnue`，深搜前瞻误差压降 **`-27.9%`**、冻结 `p1_v6_62ch/test` 决胜 AUC 升至 **`0.8432`**；纯 CPU 引擎 **`expert3_nnue40` 在 `JBS-L1` 斩获 `94.44 / 100`（36 题仅 `0.5s`、恶手率 `2.8%`、零遗憾），刷新全项目全引擎历史最高分**，并在 `JBS-L2` 160 局接力赛以 `34胜96和30负` 战胜纯 `expert3`（破铁桶阵转化率 **`90.0% vs 70.0%`**、铁桶守御率 **`30.0% vs 10.0%`**）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十二批。
> - 🚀 **（2026-11-27）6 小时四路线融合进化收官：`178.7 ns` Finny 增量 NNUE + 稳健静步 LMR + Gumbel Stochastic MCTS + 两轮 V4↔NNUE 双向反哺螺旋进化与四重门控装车（P1/P2/P3/P4）**：① **底层算力与盲区清零** —— 双端逐位一致补齐前线主帅驻营炸弹两步闪击棋理（`JBS-L1` `expert3=100.0` / `expert3_nnue40=98.61~100.0` / `p4_hybrid=99.03` 全部零恶手），实装 8 槽线程局部 Finny 差分累加器 + Hadamard 二层正交核将 C++ NNUE 真实叶耗时从 `595 ns` 压至 **`178.7 ns`（`3.33×`、`0.0` 误差）** 并上线可开关稳健静步 LMR；② **Gumbel Stochastic MCTS（`junqi/mcts.py`）** —— 引入根节点 Sequential Halving、有界 Min-Max $\sigma(\hat{Q})$ 与翻棋暗池最小散度精确后验期望，同 `48 sims` 下 `JBS-L1` 较 PUCT 净涨 **`+4.73` 分（`81.81 vs 77.08`）**；③ **两轮双向螺旋进化（`520` 局异构互搏 + `3,355` 题零泄漏错题库 + `23` 轮 Gumbel RL）** —— 产出 **`models/v4_2_62ch_rail_attn.pt`** 与 **`models/nnue_v2.jnnue`**，四重权威门控全线告捷：冻结 `p1_v6_62ch/test` `AUC` 跃升至 **`0.7973`**（超越 `V3.2` 的 `0.7864` 与 `V4.0` 的 `0.7722`），`JBS-L2` 160 局对 `expert2` **`56胜86和18负 = 61.88%`（`SPRT=accept_h1`）**、`expert3_nnue40(nnue_v2)` 对 `expert3` 160 局 **`36胜95和29负 = 52.19%`（`paired_Δ = +34.17` 提升 `4×`）**，200 局大盘混合实战赛 **`43胜146和11负 = 58.00%`（`SPRT=accept_h1`）**，360 局跨三阶段 MCTS 门控对阵现役 `v3_2_62ch_breakout_best.pt` 斩获 **`58胜288和14负 = 56.11%`（开局 120 局 `22胜98和0负` 零败绩，Wilson 下界 `0.5095 > 0.50`）**；正式将 `default_v3_model_path()` 升级至 `v4_2_62ch_rail_attn.pt` 并在 GUI 默认启用 `nnue_v2.jnnue (0.40)`（`models/best.pt` 严格保留不动）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十三批与 [晨间验收报告](reports/overnight_6h_summary_20261127.md)。
> - 🏅 **（2026-11-27）走廊 Gumbel 满分封顶 + 184 局商业 `APK` 大师档零败绩横扫 + 4,708 题限步/异构错题重锚 RL 突破（P1/P2/P3/P4）**：① 升级 `HybridDecisionEngine` 安全走廊战略树为 Gumbel + 精确暗池期望并补齐 C++ 纯明残局 `+1 ply` 战术延伸，**`p4_hybrid` 与 `expert3` 在 `JBS-L1`（36 题）双双达成 `100.0 / 100.0` 满分**；② 接入独立商业引擎 `apk_master`（`libjunqi.so` 大师档，`JBS-L1 = 53.75`），在 **120 局大盘+中盘对抗中打出 `105胜15和0负 = 93.75%`（`z=+26.66, SPRT=accept_h1`）、`JBS-L2` 64 局打出 `52胜12和0负 = 90.62%`（合计 184 局零败绩）**；③ 扩充 `4,708` 题限步与异构错题库并在 `train_rl.py` 实装 **Policy 错题重锚**，产出 `models/v4_3_62ch_rail_attn.pt` 将裸网 `JBS-L1` 从 `65.56` 拉回 **`70.28`**、`p1_v6_62ch/test` `AUC` 首破 **`0.8002`**，360 局同预算门控以 **`90胜256和14负 = 60.56%`（`SPRT=accept_h1`）** 击败 `best.pt`（因 `BalAcc=0.4465` 严守硬门槛保留 `v4_2` 默认位不变）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十四批。
> - 🧬 **（2026-11-27）V5 架构与阶段 A+B 升级收官：90 题高难基准 `JBS-v2 Hard` + `48k` `NNUE-v2` 强教师集 `v6` + 双线性指针策略头与 28 维记牌旁路 + 列表式边距 DPO（P2/P3/P4）**：① 上线 90 题未饱和基准 `junqi/jbs_v2_hard.py`（多步弃子/残池概率/限步边缘，`expert3_nnue40=88.00`、`p4_hybrid(v4_2)=82.17`、`v4_2_bare=60.78`）与四源均衡蒸馏集 `datasets/p2_teacher_v6_62ch`（`48,000` 条，降级率 `0.16%`）；② `junqi/net.py` 新增 Step-0 零扰动兼容的 `BilinearPointerPolicyHead`（`~21K` 参数）与 `card_counting_scalars`（`28` 维公共记牌特征），配合在线难例列表式边距 DPO 与空间头 `0.52` 强 L2 防过拟合训练产出 **`models/v5_0_distill.pt`**：独立 907 题错题恶手率 `41.68% -> 31.97%`，冻结 `p1_v6_62ch/test` 达成 **`BalAcc=0.4723`（`V3~V5` 最高）/ `AUC=0.7850` / `MAE=0.5019`（`accepted=True`）**，`gumbel_mcts_48` 在 `JBS-L1` 暴涨 **`+11.11` 分（`71.67 -> 82.78`）** 且 `JBS-v2 Hard` 恶手率压至 **`3.3%`**，`p4_hybrid(v5_0)` 在 `JBS-v2 Hard` 升至 **`83.50`**、`JBS-L2` 64 局对 `expert2` 达 **`63.28%`**，未经 RL 即在 480 局四场景门控中以 **`80胜356和44负 = 53.75%`（四场景全线净胜 `+36` 局）** 压制 `best.pt`（因二项 Wilson 下界 `0.4928 < 0.500` 严守纪律暂不替换默认权重，作为阶段 C Gumbel RL 强起跳底座）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十五批。
> - 🏆 **（2026-11-27）阶段 C 全闭环收官与 V5.1 / NNUE v4 正式装车：12 轮 Gumbel 联盟自博弈 + 双向协同蒸馏 `nnue_v4_v5co.jnnue` + 四重权威门控全面过关（P2/P3/P4）**：① 修正 RL 与重锚定中 28 维记牌旁路与空间 L2 正则的代数解耦，运行 12 轮（`576` 局，`sims=56->96`）跨代 Gumbel 联盟自博弈（**12/12 轮全过 `p1_test` 零回滚，Elo `1500.0 -> 1573.5`**）产出 **`models/v5_1_62ch_rl.pt`**；② 经 `184,261` 条样本双向 QAT-STE 反哺蒸馏产出 **`models/nnue_v4_v5co.jnnue`**（`SearchMAE@1.0: 16.065 -> 15.176 (-5.5%)`，`expert3_nnue40` 在 **`JBS-L1` 达 `100.0` 满分、`JBS-v2 Hard` 达 `88.50` 全引擎历史最高分**，`JBS-L2` 对 `expert2` 升至 **`59.38%`**）；③ 四重权威门控全线告捷：冻结 `p1_v6_62ch/test` 刷新全系列最高纪录 **`BalAcc=0.4819 (+2.51pp) / MAE=0.4961 / AUC=0.7924`**，高难 `JBS-v2 Hard` 上 **`p4_hybrid(v5_1)` 跃升至 `84.33`（Top-1 `70.0%`，`0.0%` 恶手）**，`JBS-L2` 64 局 **`60.94% (SPRT=accept_h1)`**，240 局同预算 MCTS 正面击败现役 `v4_2`（**`23胜202和15负 = 51.67%`，全盘 `5W/55D/0L` 零败绩，四阶段零 `<50%`**），480 局四场景全胜 `best.pt`（**`66胜372和42负 = 52.50%`**）；已将 GUI 与 CLI 默认权重升级至 `models/v5_1_62ch_rl.pt` + `models/nnue_v4_v5co.jnnue`（严守 `promote_candidate` Wilson 规则保留 `models/best.pt` 原封不动）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十六批。
> - 🎯 **（2026-11-28）修复 P4 混合与 GUI KataGo 多主变零窗口伪上界倒挂（`+302` 劣着伪并列）及候选胜率倒挂（P1/P4）**：升级 C++ / Python `exact_scores=True` 为 **MultiPV-6 + 战术走廊动态下界**，根除 `#1` 唯一救子正手大幅领先时零窗口 fail-low 上界反超真实 `#2..#5` 好手的缺陷，并以根盘面校准 WDL 单调映射各候选胜率、对大幅掉分次选降噪显示。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十七批。
> - ⚡ **（2026-11-28）V6 路线图阶段 A 收官：`P4混合` 子树挂载 `NNUE v4` + 可转化残局单猎手封口 + `Countermove` 两级静步 LMR（P1/P4）**：`HybridDecisionEngine` 与 GUI 默认启用子树 `nnue_weight=0.25`（`nnue_v4_v5co.jnnue`）并在纯明少子残局释放 `90%~100%` C++ 深搜预算，双端 `0.0` 误差补齐可转化残局单猎手卡口逼兑与四角空营中营折价，C++ 搜索新增 `60×60 Countermove` 反击启发与两级历史静步 LMR；实测 **`p4_hybrid` 在 `JBS-L1` 重回 `100.0 / 100.0` 满分**、**`JBS-v2 Hard` 升至 `84.67`（三维度平均 EV 遗憾全部归零 `0.00`，`0.0%` 恶手）**，并在 `JBS-L2` 64 局对抗同步增强后的 `expert2` 中取得 **`16胜45和3负 = 60.16%`（败局压至仅 `3` 局，决胜胜率升至 `84.21%`，`SPRT=accept_h1`）**。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十八批。
> - 🧠 **（2026-11-28）V6 路线图阶段 B 收官：Stockfish 风格五阶段多分桶 `NNUE v5`（`models/nnue_v5_mb.jnnue`）双端实装与正式装车（P1/P2/P4）**：将 C++ AVX2 Hadamard 二层与读出头按公开暗子桶凝聚扩展为 5 个独立相位桶（`pb0 纯明残局 .. pb4 开局拓荒`，`493.2 KB` 常驻 L2，100% 兼容 `v1` 旧格式），Python/C++ 全量/Finny 增量跨全部 5 桶边界保持 **`0.0` 逐位恒等** 且空载单叶延迟 **`184.43 ns`**；经 `184,268` 样本热启动分阶段温度解耦 QAT-STE 蒸馏将 `SearchMAE@0.40` 压降至 **`15.78`**、`SearchMAE@1.00` 刷新最低纪录 **`15.02`（`V6-Val 15.12`，全五桶正增益）**，**`expert3_nnue40` 与 `p4_hybrid` 在 `JBS-L1` 双双 `100.0` 满分、`JBS-v2 Hard` 达 `88.50 / 84.67`（零恶手、零遗憾）**，64 局直面对决 `v4_v5co` `50.78%`、`p4_hybrid` 对 `expert2` 64 局 `17胜42和5负 = 59.38% (SPRT=accept_h1)`，默认叶评估器正式切换至 `models/nnue_v5_mb.jnnue`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第五十九批。
> - 🔭 **（2026-11-29）V6 路线图阶段 C 收官：`74ch` 显式纯公共铁道攻防射线平面无损热启动 + 异构分歧难例列表式 DPO 蒸馏（`models/v6_0_distill.pt`）（P2/P3/P4）**：新增 `ch 62..73` 共 12 个纯公共一步铁道/工兵拐弯阻挡射线、核威慑、净赚吃子、悬子告警、送子禁区与孤帅受困平面（`JunqiNet` Step-0 零扰动热启动且支持 `62ch->74ch` GPU 原位升维），并行挖掘 `1,202` 条 `V5.1` 裸网分歧难例联合训练产出 **`models/v6_0_distill.pt`**：独立 907 错题集恶手率首破 `30%`（`33.30% -> 29.77%`）、冻结盲测 `p1_v6_62ch/test` 创历史新高 **`BalAcc=0.4924 (+1.05pp) / AUC=0.7978`**，未经 RL 即刷新 **0-ply 裸网（`JBS-L1 73.61`、`JBS-v2 Hard 65.39 / Top-1 51.1%`）** 与 **`gumbel_mcts_48`（`JBS-v2 Hard 71.83`）** 全系列最高分，全盘 `gumbel_mcts_32` 对 `V5.1` 打出 `3W/36D/1L = 52.50%`（裁决 `60.0%`）；严守门控纪律保留 `v5_1_62ch_rl.pt` 默认位不变，作为阶段 D Gumbel 联盟自博弈强底座。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十批。
> - 👑 **（2026-11-29）V6 路线图阶段 D 全闭环收官与 `V6.1`（`models/v6_1_74ch_rl.pt`）正式装车：纯公共态 C++ 3-Ply `QSearch` 叶节点战术/反击先验联合校准 + 12 轮 `74ch` Gumbel 联赛自博弈与余弦尾段多轨迹 SWA（P3/P4）**：在 `junqi/mcts.py` 实装零底牌泄漏 `_encode_public_state_blob` 与 C++ 3-ply `QSearch` 叶节点战术价值/反击先验联合校准（`tactical_leaf_qsearch=True`，真弃子诱杀免罚），挂载 `5,831` 条 `74ch` 错题+分歧难例重锚池运行 12 轮跨代联盟自博弈（**12/12 轮全过 `p1_test` 零熔断，`val_balanced_acc` 首破 `0.513`**），经余弦尾段轨迹 SWA（`ep06+ep08+ep10+ep12`）无泄漏择优产出 **`models/v6_1_74ch_rl.pt`**：冻结 `p1_v6_62ch/test` 达成 **`BalAcc=0.4908 (+0.89pp over V5.1) / AUC=0.7947 / MAE=0.4943`（全五代最低误差）**，90 题高难 `JBS-v2 Hard` 刷新 **0-ply 裸网（`67.28 / Top-1 52.2%`）** 与 **纯神经 `gumbel_mcts_48`（`72.33`，`JBS-L1 82.36`）** 全系列最高纪录，实战 **`p4_hybrid(v6_1)` 重回 `JBS-L1 = 100.00` 满分**、`JBS-L2` 64 局对 `expert2` 跃升至 **`23胜37和4负 = 64.84% (SPRT=accept_h1)`**，并在 240 局同预算 `gumbel_mcts_32` 正面对决中以 **`26胜197和17负 = 51.88%`（四阶段零 `<50%`）** 击败现役 `V5.1`、240 局 `nn_mcts_32` 四阶段全胜 `best.pt`（**`42胜175和23负 = 53.96%`**）；现已将 `default_v3_model_path()` 默认主力升级至 `models/v6_1_74ch_rl.pt`（`models/best.pt` 等受保护基线 SHA256 原封不动）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十一批。
> - 🤝 **（2026-11-29）方向 1 收官：`P4混合` 双脑协同解耦仲裁（`JBS-v2 Hard = 85.67` 新高）+ `V6.1 -> NNUE v6` 五分桶反向蒸馏与严谨门控（P1/P2/P4）**：剥离 `HybridDecisionEngine` 中启发式软惩罚与规则重复罚分（根除 `WIN_SCORE - ply` 强制杀棋步距倒挂），补齐 `avoid` 根层全链路透传、炸弹限步边缘/末雷清障豁免、`_STAR1_IMPORTANCE` 重点子分层暗池采样、带将帅暴露守卫的贝叶斯翻牌走廊及纯明工兵尾盘降噪；**`p4_hybrid(v6_1)` 在稳守 `JBS-L1 = 100.00` 满分的同时，将 90 题高难 `JBS-v2 Hard` 推升 `+1.50` 分至 `85.67 / 100.00`（Top-1 `72.2%`、`0.0%` 恶手、三维度全线同涨）**，`JBS-L2` 64 局对 `expert2` 达 **`22胜38和4负 = 64.06% (SPRT=accept_h1，优势转化率 100%)`**；同步蒸馏候选 `models/nnue_v6_mb.jnnue`（`169.65 ns`、盲测 `AUC 0.8444 / MAE 0.5488`、64 局直面 `nnue_v5_mb` `50.78% [SPRT=continue]`），因 `p4_hybrid` 下 `nnue_v5_mb`（`85.67`）微幅优于 `nnue_v6_mb`（`85.50`），严守门控纪律保留 `nnue_v5_mb.jnnue` 默认位并将 `nnue_v6_mb.jnnue` 归档入 `MANIFEST.jsonl`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十二批。
> - 🏰 **（2026-11-29）`JBS-v2.1 Audited`（100 题）完备化审计基准上线（`p4_hybrid = 95.50`）+ C++ / Python 双端 `3v2` 兑子入表桥接与破营转换优化（P1/P4）**：① 在保持历史 `JBS-v2 Hard`（90 题）逐字节冻结不变的前提下，上线经 `EndgameTB` 与未截断 `d=6` Oracle 严格占优审计的 **`JBS-v2.1 Audited`（100 题，修正 `MS_19..24` 五连营死和错标、补全等价/更优正手并新增 10 题 `3v2` 破阵轨）**，**`p4_hybrid(v6_1)` 斩获 `95.50 / 100.00`（Top-1 `90.0%`、Top-3 `100.0%`、`0.0%` 恶手，超越同深度纯 C++ `expert6_nnue40` 的 `94.30`）**；② 在 `endgame_tb.cpp` 新增纯明 `3v2 / 3v1` 一步吃子/对兑入表精确前瞻桥接，修复双端 `QSearch` 在高 `alpha` 杀棋窗口与纯明 `<=5` 子残局下的 Delta 误剪，并补齐满足 `3v2 -> 2v1` 严格降维单调性的双营枢纽断联与全盘零安全路挤迫评估（双端误差 `< 1e-11`）；同种子 `JBS-L2` 64 局实战赛胜局升至 **`24胜35和5负 = 64.84% (SPRT=accept_h1, Elo +106.3)`**、限步/循环拖和率再降 **`-4.69pp`**（`59.38% -> 54.69%`，主帅炸弹对决胜局翻倍 `4W/12D/0L`）。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十三批。
> - 🚀 **（2026-11-29）动作 2 收官：随机 MCTS 少暗子确定性分层轮询与纯公共态精确残局/3-Ply 强制杀棋叶捷径（`gumbel_mcts_48` 在 `JBS-v2.1` 暴涨 `+10.70` 分至 `85.65`）+ GUI 标准/深算/大师档动态 `d=8~18` 深度解锁与必杀秒回（P1/P3/P4）**：① 在 `junqi/mcts.py` 实装 `<=8` 暗子确定性重点子优先配额轮询（首访必测 `ZHA/SI/JUN`）、`exact_flip_q` 未访问残池概率质量收缩，以及纯公共态 `<=13` 子 `EndgameTB` 查表与 3-ply `|qs_ev|>=5000` 规则级强制杀棋叶捷径（零底牌泄漏、零子力启发扰动），**零改模型权重即将 `gumbel_mcts_48(v6_1)` 推升至全系列历史最高分：`JBS-L1 = 83.33`、冻结 `JBS-v2 Hard = 75.11 (+2.78)`、`JBS-v2.1 Audited = 85.65 (+10.70，四维全涨、Top-1 80.0%)`**，同时 `p4_hybrid(v6_1)` 稳守 **`JBS-L1 = 100.00`、`JBS-v2.1 Audited = 95.50`**；② 解除 `HybridDecisionEngine` 与 `gui.py` 标准/深算/大师档旧版 `d=7` 封顶（最高动态延伸至 `d=8~18`）并新增必杀锁定瞬时早停——实测 `标准 1.8s` 穿透 `d=8`（必杀 `60ms` 秒回）、`深算 5s` 穿透 `d=10`（必杀 `0.25s` 秒回），`360ms` 双阶段走廊 `JBS-L2` 64 局对 `expert2` 斩获 **`22胜37和5负 = 63.28% (SPRT=accept_h1)`**。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十四批。
> - 🛡️ **（2026-11-29）三局真人实战（`game_145415 / 150905 / 152235`）深度复盘与五大根因治本修复（P1/P4）**：① 根治 `is_dead_draw` 在 `ply>=140` 交火期误判死和及 `HybridDecisionEngine` 盲返 `acts[0]`（`0.0s` 零搜索走出营送死，第三局第 204 手）的致命缺陷，并对纯明劣势守营方豁免行营间安全互倒罚分（劣势堡垒守和率 `62.5% vs 0.0%`）；② 双端逐位一致（`< 1e-11`）补齐营外司/军双格死棺口袋重罚、剔除撞大子伪机动，并新增少暗子（`hidden<=4` 且敌无暗炸）重兵前压护航与破营梯度；③ 升级根层腾笼救主（救活第一局第 55 手蓝军长）、按敌最高阶吃子方判定的 1-ply 无护白送守卫（根除第一局第 163 手与第三局第 140/180 手铁道送子）、少暗子 `司/军/师` 出营解禁（根除第二局 67 手后营僵化）及 `d>=5` 深搜下 0/1-ply 神经先验衰减；实测稳守 **`JBS-L1 = 100.00`、`JBS-v2.1 Audited = 95.50`（全套 `0.0%` 恶手）**，`JBS-L2` 64 局败局压至仅 **`4` 局（`17W/43D/4L = 60.16%, SPRT=accept_h1`，优势转化率 `100%`）**。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十五批。
> - ♟️ **（2026-11-29）官方 APK 长捉判负规则（`code 22`）全栈对齐 + `V7.1` 大局观胜和相变双脑体系（`models/v7_1_74ch_wdl_rl.pt`）正式装车（P0/P1/P2/P3/P4）**：① 对齐官方 `libjunqi.so` 与 `list.cfg code 22` 默认开启单方长捉判负（`perpetual_chase_loss=True`，覆盖对局/GUI/随机 MCTS 树内外与 Python/C++ `_negamax`），在第一局 `idx=59` 原盘主动走 `排(10,2)->(9,2)` 打通 `2×3` 矩形借长捉规则救活蓝军长；② 双端 `< 1e-11` 逐位一致根除大优时兑死唯一活工兵的 `+70/+18` 虚假护雷溢价并补齐活工兵破雷火种保护（`±38`）与多核重兵围营协同（第二局 `idx=14` 弃排长抢翻 `(4,4)`、`idx=142` 走 `工(8,0)->(8,1)` 脱铁道保活工兵）；③ 在 `JunqiNet` 新增 Step-0 零扰动兼容的 `20` 维胜和相变宏观标量（`use_macro_wdl=True`），经 951 局人类高手 `74ch` 蒸馏（`v7_0`）与四大战略沙盒真实 70 步 Gumbel 联盟自博弈 + 轨迹 SWA 产出 **`models/v7_1_74ch_wdl_rl.pt`**，配合双向 WDL 动态求生 Contempt（劣势自动反转负值奖励守和，第三局 `idx=180` 主动调动 `炸(4,1)->(5,0)` 威慑拆核拖和）与防恶手自适应走廊通过五维空载门控：冻结 `p1_v7_74ch/test` **`BalAcc=0.486 / MAE=0.498 / AUC=0.779 / 无塌缩`**，**`JBS-L1 = 100.00`、`JBS-v2.1 = 93.25`、`JBS-v2 Frozen = 84.17`（全三大标尺 `0.0%` 恶手）**，`JBS-L2` 64 局对 `expert2` **`16胜45和3负 = 60.16% (SPRT=accept_h1)`**，32 局直面击败 `V6.1`（`9W/15D/8L = 51.56%`），正式晋升为 `default_v3_model_path()` 默认主力。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十六批。
> - 🏆 **（2026-11-30）方案 B（C++ `2v2/3v2->3v1` 精确逼走入表桥接 + 高核密入营避险 + `JBS-v2.1` 100.00 校准与 `NNUE v7` 严选）+ 方案 A（`209` 组实盘反事实分叉推演 + 12 轮全盘/中盘/战略混合 Gumbel 联盟自博弈 `models/v7_2_74ch_wdl_rl.pt`）全闭环装车（P1/P2/P3/P4）**：① **方案 B 底层闭环** —— 升级 `endgame_tb.cpp` 支持 `bridge_depth=2` 单调 `3v2->3v1` 兑子入表与 `<=2` 守子精确 Zugzwang 逼走入表（0 层深搜即可精确看穿双营破阵），双端 `<1e-11` 补齐高暗炸密度主帅入营避险并完成 `JBS-v2.1 Audited` 等价更短必杀正手审计（`p4_hybrid(v7_1)` 与 `expert3_nnue40(nnue_v5_mb)` 均达 **`100.00 / 100.00`**）；重蒸馏 `models/nnue_v7_mb.jnnue` 后经 64 局直面门控（`nnue_v5_mb` 以 `52.34%` 胜出）严守纪律保留 `nnue_v5_mb.jnnue` 默认位；② **方案 A 反事实分叉挖掘与 12 轮 `V7.2` 自博弈晋升** —— 零泄漏挖掘 `420` 处真实人类/实盘高张力中盘分水岭与 `209` 组显著反事实分叉推演集（`datasets/v7_2_counterfactual_forks_74ch.npz`，`ch35 == 0.0`），运行满额 **12 轮** 全盘+真实中盘（每局重抽守恒暗池）+战略沙盒 Gumbel 联盟自博弈与 5 快照余弦尾段 SWA 三源精修产出 **`models/v7_2_74ch_wdl_rl.pt`**，五维空载权威门控全线告捷：冻结 `p1_v7_74ch/test` 升至 **`BalAcc=0.492 (+0.6pp) / AUC=0.784 (+0.5pp) / MAE=0.503 / 无塌缩`**（宏观验证 `100.0%`、独立错题 `Top-1 36.71% / Regret 32.87` 全超 `V7.1`），**`p4_hybrid(v7_2)` 斩获 `JBS-L1 = 100.00`、`JBS-v2.1 = 99.55`（Top-1 `99.0%`、Top-3 `100.0%`）、冻结 `JBS-v2 Hard = 85.00`（全零恶手）**，纯神经 **`gumbel_mcts_48(v7_2)` 在 `JBS-v2.1` 跃升至 `88.35`（全系列历史最高）**，实战对抗击败 `expert2`（`17W/41D/6L = 58.59%`）、64 局纯神经 `Gumbel-32` 正面击败 `V6.1`（**`14W/41D/9L = 53.91%`**）、32 局 `p4_hybrid` 代际赛正面击败 `V7.1`（**`7W/19D/6L = 51.56%`**），三局真人全部 8 处临床分水岭 100% 命中，现已正式晋升 `models/v7_2_74ch_wdl_rl.pt` 为 `default_v3_model_path()` 默认主力。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十七批。
> - ⚡ **（2026-11-30）C++ 两级精确根渴望窗口与多核历史回流 + `200ms+` 快钟双阶段走廊 / `<1排长` 安全走廊解耦（`p4_hybrid(v7_2)` 双满分 `100.00`、`JBS-L2` 升至 `61.72%`）+ `V7.3` 高模拟全盘候选六维门控严选（P1/P2/P3/P4）**：① **C++ 根层算力加速** —— 在 `expert_search.cpp` 为 `d>=3` 主变 `#0` 实装数学精确的两级根渴望窗口（`±26 -> ±110 -> 全窗口`）压缩 YBWC 串行瓶颈，并在并行 `join` 后回流多核历史/反击启发，实盘临床深度再升 **`+1 ply`（`G1_idx163: d=5->6`、`G3_idx136: d=4->5`）** 且同钟走廊 MCTS 模拟数提升 **`+15%~+39%`**；② **双阶段快钟与走廊边界校准** —— `HybridDecisionEngine` 下探 `200ms+` 启用双阶段安全走廊 MCTS，将非劣势中局安全走廊从 `20.0` 收紧至 **`14.5`（严格 `<1 排长 18.0`，根除白丢排长入走廊并提速 PVS）**，并在限步判和边缘前置缩放静态先验（修复 `topn=1` 零窗口 fail-low 漏入营），驱动现役 **`p4_hybrid(v7_2)` 在 `JBS-L1` 与百题 `JBS-v2.1 Audited` 双双达成 `100.00 / 100.00` 满分（Top-1 `100.0%`）、冻结 `JBS-v2 Hard = 85.00`（全零恶手）**，`JBS-L2` 64 局对阵同步提速的 `expert2` 跃升至 **`19胜41和4负 = 61.72% (SPRT=accept_h1)`**；③ **`V7.3` 六维门控严选** —— 挖掘 `178` 条高分歧样本并完成 10 轮高模拟（`sims=56/104`）自博弈产出候选 `models/v7_3_74ch_wdl_rl.pt`（独立错题 `Top-1 38.59%`、纯神经 `gumbel_mcts_48` `JBS-v2.1 = 89.60`、`260ms` 48 局胜 `V6.1` `52.08%`），但在 40 局 `ply 0` 全盘 25v25 直面对抗中 `V7.2` 以 `4W/18D/2L` 与 **`2W/14D/0L` 零败绩**胜出，严守 `AGENTS.md` 保留全盘更强的 `v7_2_74ch_wdl_rl.pt` 默认主力并将 `v7_3` 归档入 `MANIFEST.jsonl`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十八批。
> - 👑 **（2026-12-01）`V7.4` 零弱手六代精英联盟 + 全盘 70 步官方规则 + 先后手 `50/50` 全对称 12 轮高模自博弈（单轮测试集首破 `BalAcc=0.502 / AUC=0.791`）与 `1,088` 局三冠王模型汤 `models/v7_4_soup_74ch_wdl_rl.pt` 正式晋升（P3/P4）**：① **自博弈三大瓶颈根治** —— 在 `train_rl.py` 新增 `elite_league`（`mirror 35% + 六代冠军池 [V5.1..V7.3] 40% + C++ Finny-NNUE expert3 25%`，`0%` random/greedy）、`official_rules=True`（100% 对齐 70 步无吃子判和 + 3 次长捉禁手，`ch26` 零偏移）与 `cand_seat` 先后手 `50/50` 严格轮换；连续 **12/12 轮**零熔断跑满高模拟自博弈（单轮冻结 `p1_v7_74ch/test` 全项目首破 **`BalAcc=0.502`**、峰值 **`AUC=0.791`**），零主干静态覆写产出 `models/v7_4_74ch_wdl_rl.pt`（`BalAcc=0.495 / AUC=0.788 / MAE=0.502`，宏观散度压至全系列最低 **`0.1464`**），在 **24 局 `ply 0` 全盘 25v25 `p4hybrid` 正面代际赛中以 `5胜15和4负 = 52.08%` 击败 `V7.2`**（全盘 `Gumbel` `1W/22D/1L = 50.0%`）；② **三冠王模型汤合成与六维通关装车** —— 在同优化盆地内融合 `V7.4 + V7.2 + V7.3` 共 **`1,088` 局自博弈轨迹**并重标定 BN 产出 **`models/v7_4_soup_74ch_wdl_rl.pt`**：冻结 `p1_v7_74ch/test` **`AUC=0.7855 / MAE=0.5025`**（双超 `V7.2`），**`JBS-L1` 与百题 `JBS-v2.1 Audited` 双双斩获 `100.00 / 100.00` 满分**、冻结 `JBS-v2 Hard = 84.50`（全部零恶手），`JBS-L2` 64 局对 `expert2` **`18胜41和5负 = 60.16% (SPRT=accept_h1)`**，**24 局 `ply 0` 全盘 25v25 `p4hybrid` 再以 `3胜19和2负 = 52.08%`（仅 2 负）正面战胜 `V7.2`**，三局真人 8 处临床分水岭 100% 命中（`G3_idx180` 走廊模拟数首破 `1,030 sims`），现已正式晋升为 `default_v3_model_path()` 默认主力。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第六十九批。
> - 🛡️ **（2026-12-02）真人对局 `game_20261202_211537` 深度归因与四大根因治本修复（`JBS-v2 Hard = 85.67` 历史新高、`JBS-L2 = 60.94%`，P1/P4）**：针对实战暴露的弃营入死棺（Ply 37）、低熵尖峰先验压翻救子与强赶守将出营（Ply 87/93/197/205）及 1-ply 撞炸弹假相变暴击（Ply 123），在 C++/Python 双端逐位一致（`max|Py-C++| = 2.84e-14`）落地四项治本修复：① `_combat_order` 纳入炸弹并将 `cmat_diff >= 65` 的 `+92` 分阶跃改为连续斜坡，§6.1 残局工兵折现改为严格单边领先方工兵 vs 落后方明雷；② `HybridDecisionEngine` 将 V7 0-ply 先验上限由 `-22.1` 按阶段收紧至 `-7.2 / -5.28 / -3.15`（纯明 `d>=5` 进一步衰减）并保留开中局宏翻引导；③ 新增严格 SEE 1-ply 反吃/反炸静态守卫（`_has_unquiesced_enemy_recapture`），非静态交火后继态严禁释放正向 `macro_cliff` 与虚高 `after_val`；④ 纯明劣势守营邻格有敌明子可抢营时强化 `-12.0` 守营纪律。空载验证 **`JBS-L1 = 100.00`、`JBS-v2.1 Audited = 100.00`、冻结 `JBS-v2 Hard = 85.67`（刷新历史最高纪录，全部 `0.00%` 恶手）**，`JBS-L2` 64 局对 `expert2` 升至 **`19胜40和5负 = 60.94% (SPRT=accept_h1)`**，历史三局 8 处分水岭与本局临床测试（`tests/test_game20261202_clinical_fixes.py`）100% 通过。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十批。
> - ⚡ **（2026-12-02）阶段 1 实战标准钟（`1.8s`）中盘深度突破：C++ 位板零分配着法/QSearch + Ballard Star1 软界扩窗 + 护主帅中盘剪枝（`d>=4: 100%`、`d>=5: 46.7% [4.67×]`、`JBS-v2 Hard = 86.17` 新高，P1/P4）**：① 重构 `rules.cpp`（64 位位板着法生成与栈 BFS 工兵铁道，零堆分配零排序）与 `expert_qsearch.cpp`（栈缓冲直出战术着法 + Schwartzian 预打分），`use_lmr=False` 全链路保持与纯 Python `<1e-9` 逐位一致；② 在 `expert_search.cpp` 实装带软界越界自动扩窗重搜的 Ballard Star1 机会窄窗、永久豁免 `SI/JUN/ZHA` 的护主帅 LMR 及严格限定中盘（`rem_hid>=6`）的 `RFP/NMP/FP`（纯明/少暗子残局零前向裁剪保护堡垒防守）；③ 根治 `search.py` 根层 Star1 fail-low `bounded` 缺口与 `hybrid_engine.py` `min_ids_d` 必杀秒退/跨线程中断竞态，调优 `1s+` 战术预算至 `72%~76%` 并补齐 GUI 静默前台 TT 预热。空载实测 30 处真人中盘 `1.8s` 平均深度 **`3.93 -> 4.50 (+0.57 ply)`**、**`d>=4: 83.3% -> 100.0%`**、**`d>=5: 10.0% -> 46.7% (4.67×)`**、平均节点吞吐 **`+85.0%`**（走廊 MCTS `506 sims` 零损）；三大靶场再刷新高 **`JBS-L1 = 100.00`、`JBS-v2.1 = 100.00`、冻结 `JBS-v2 Hard = 86.17 (+0.50，0% 恶手)`**，`JBS-L2` 64 局对 `expert2` **`18胜42和4负 = 60.94%`（决胜胜率 `81.82%`、`SPRT=accept_h1 [LLR=+4.66]`、`paired_Δ = +100.39`、堡垒守和率 `75.0%`、均胜步压至 `24.2` 手）**，历史三局 8 处临床分水岭 8/8 全过（多处升 `+1 ply`），62/62 扩展回归测试全部通过。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十一批。
> - 🧠 **（2026-12-03）阶段 2 收官：全新 48 题实战临床基准 `JBS-v3 Clinical` + 零漂移 Batch 70/71 深搜教师底座（`mean_d=3.74`）+ 五分桶 `models/nnue_v8_mb.jnnue` 全维通关正式晋升默认叶评估器（`expert3_nnue40` 冻结 `JBS-v2 Hard = 90.67` 历史新高、`JBS-L2 = 61.72%`，P1/P2/P4）**：① 上线 100% 自包含、50 子守恒、纯公共态 48 题临床标尺 `junqi/jbs_v3_clinical.py`（4 大正交轨道 × 12 题，嵌入 2 组高区分度真人实盘分水岭，清晰区分 `nn_policy=60.94 < expert3/nnue40=88.33 < p4_hybrid=100.00`）；② 查明旧 `v6/v7` NNUE 败因系过期教师集漂移（`MAE=27.43` 且混入 `nnue_v2`）与未真实逐桶扣除先手偏置，使用当前 Batch 70/71 纯手工 `eval_expert(nnue_weight=0.0)` 重标定零漂移教师集 `datasets/p2_teacher_v8_nnue_62ch`（`32k+3.6k`，`mean_d = 3.73/3.74` 暴涨 `+1.0 ply`），结合真实分桶去偏与 `V7.4_Soup` 宏观 WDL 蒸馏产出 **`models/nnue_v8_mb.jnnue`（`493.2 KB`、全 5 桶 `0.0` 双端误差）**：零漂移 `V8-Val SearchMAE@0.40 = 16.77`（优于 `v5_mb=17.08`，全 5 桶正增益）、`@1.00 = 16.41`（vs `17.66`）、冻结 `p1_v7_74ch/test AUC@1.00 = 0.8473` 创嵌入式 NNUE 纪录；③ 空载门控全胜：`p4_hybrid` 稳守四大靶场最高分（`L1=100.0 / v2.1=100.0 / v2-Hard=86.17 / v3=100.0`，零恶手），`expert3_nnue40` 在冻结 `JBS-v2 Hard` 刷新全项目纪录 **`90.67 (+0.67)`**，128 局镜像直面对决 `nnue_v5_mb` 双 64 局种子双胜（**`22胜86和20负 = 50.78%`**），64 局 `JBS-L2` 对 `expert2` 升至 **`20胜39和5负 = 61.72%`（`SPRT=accept_h1 [LLR=+4.54]`、`paired_z=+4.68 [p=2.9e-6]`、`paired_Δ=+114.71`、主帅炸弹对决 `4W/12D/0L` 零败绩）**，正式将 `DEFAULT_NNUE_PATH` 升级至 `models/nnue_v8_mb.jnnue` 并通过 13 文件 `55/55` 扩展回归测试。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十二批。
> - 🏆 **（2026-12-03）阶段 3 过夜全闭环收官：修复 `search.py` 漏口翻棋接线 + `V7.5` 八代精英联盟高模（`64/120`）自博弈与保留平均 BN `1,472` 局超级轨迹汤 `models/v7_5_74ch_wdl_rl.pt` 正式晋升（`gumbel48 v2.1 = 92.05` / `p4_hybrid v2-Hard = 86.33` 双刷新高、104 局代际赛 `51.44%`、全盘纯神经 `3W/21D/0L`，P1/P2/P3/P4）**：① 修复 `junqi/search.py` 根循环漏对 `a.kind == "flip"` 调用 `compute_root_urgency_adjustment` 的历史缺口，`expert3_nnue40(nnue_v8_mb)` 在 `JBS-L1` 上恶手率清零至 `0.00%`（`98.61` 分），`test_p4_cpp_search.py` 12/12 双端逐位一致；② 零泄漏挖掘 `265` 条 `V7.4_Soup` 对新版 `NNUE v8` 教师的高分歧错题并柔化重锚温度至 `3.4`，在八代冠军池 `[V5.1..V7.4_Soup]` + Batch 71/72/73 `expert3_nnue40(nnue_v8_mb)` 官方 70 步对称环境下连续 **12/12 轮**零熔断跑满高模自博弈（`sims=64/120`）；改用同盆地尾段平均 BN 统计量（根除纯 `p1_train` 重刷 BN 的中残局退化）合成 `1,472` 局超级轨迹汤 **`models/v7_5_74ch_wdl_rl.pt`**；③ 空载六维门控全胜：冻结 `p1_v7_74ch/test` 全面超越 `V7.4_Soup`（**`BalAcc=0.493 / MAE=0.502 / AUC=0.786`**），独立 `907` 错题 `Top-1` 跃升至 **`0.3693 (+1.21pp，遗憾 31.01 [-2.88])`**，宏观验证 **`100.0%`**；纯神经 **`gumbel_mcts_48` 在 `JBS-v2.1` 暴涨 `+4.15` 刷新全历史纪录至 `92.05`（`JBS-v3 = 67.81 [+2.81]`）**、裸网 `JBS-v2.1 = 79.85 (+3.40) / JBS-v3 = 64.69 (+3.75)`、**`p4_hybrid(350ms)` 斩获 `L1=100.0 / v2.1=100.0 / v2-Hard=86.33 (+0.16 新高) / v3=100.0`（全 274 题零恶手）**；**104 局直接代际赛对 `V7.4_Soup` 总战绩 `16胜75和13负 = 51.44%`（24 局全盘 25v25 `Gumbel-36` `3W/21D/0L = 56.25%` 零败绩，48 局全盘混合 `6W/36D/6L` 与 32 局 `L2` 混合 `7W/18D/7L` 全线零退化）**，`JBS-L2` 64 局对 `expert2` **`18胜41和5负 = 60.16% (SPRT=accept_h1)`**，四局真人 13 处临床分水岭 **13/13 全部通过**，正式晋升为 `default_v3_model_path()` 默认主力并通过 `61/61` 核心扩展回归测试。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十三批。
> - ⚡ **（2026-12-04）GUI 纯神经 `V7.5 + Gumbel MCTS` 上线 & P3 自博弈四维提速与探索基础设施全面升级（`2.24×` 局速提速 / `3.73×` 决胜速率 / `V7.6` 空载门控严选归档，P3/P4）**：① 精简 GUI 右侧引擎面板移除旧版 `混合智能`/`原生APK` 按钮，将隐藏 `nn` 分支升级直连 `V7.5 + Gumbel Stochastic MCTS`（`64/256/640/1600 sims`、`history_counts` 透传与策略概率提示）；② 在不改客观终局 WDL 标签前提下落地四项 P3 提速与显式探索基础设施（`junqi/mcts.py`、`junqi/train_rl.py`、`junqi/gpu_infer_server.py`）：真对称 Playout Cap Randomization（快步 2 轮 Gumbel + 低暗子残局与 `expert` 保护）、同初始暗阵镜像双局（`paired_antithetic` 先后手与激进度严格对称）、开中局受控非恶手分叉探索（严格限定 `remaining_hidden >= 14` 且永不污染 Policy 目标）、多档 Contempt 对手池 `(0.0, 0.18, 0.36)`、MCTS 零和步距速胜打破平局项与 RTX 4080 SUPER `1.2ms` 动态攒批优化；③ 24 局空载对照实测端到端局速提速 **`2.24×`（`5.60 -> 12.53 局/min`）**、决胜产出 **`3.73×`**、决胜客观 Value 产出 **`13.6×`**（`ch35 == 0.0`）；④ 基于新引擎试训 `V7.6`（`384` 局仅 `40.0 min`，较 `V7.5` 实盘提速 `2.0×`，冻结 `p1_v7_74ch/test BalAcc=0.494` 新高、24 局全盘 `p4hybrid_ms220` 以 **`4胜17和3负 = 52.08%`** 胜 `V7.5`、13/13 临床全过），因 80 局合计 `49.38%` 及 `gumbel48 v2.1 = 90.00 < V7.5 92.05`，严守 `AGENTS.md` 门控纪律保留 `models/v7_5_74ch_wdl_rl.pt` 默认主力并将 `V7.6` 诚实归档入 `models/MANIFEST.jsonl`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十四、七十五批。
> - 🔬 **（2026-12-04）5.8 小时过夜双螺旋演进与严格硬门控严选收官（`V7.7` 768 局 / `NNUE v9` 87.6k / `V7.8` 576 局全部空载验收归档，稳守现役 `V7.5 + NNUE v8`，P1/P2/P3/P4）**：全自动完成 Phase 0~4 过夜双螺旋（挖掘两轮共 `711` 条零泄漏 `V7.5` 高分歧错题、`V7.7` 16 轮 768 局真对称 PCR 镜像双局、`NNUE v9` 44k+4.4k 零漂移重标定与 20 轮蒸馏、`V7.8` 12 轮 576 局零快步稀释 `64/128` 高精镜像双局，GPU 吞吐峰达 **`3,525.1 局面/s`**），并完成 312 局直面 + 192 局 `JBS-L2` 全空载权威门控：① **`V7.7`** 在 80 局直面中以 **`11胜59和10负 = 50.62%`** 击败 `V7.5`（全盘 `p4hybrid_ms220 = 52.08%`、`JBS-L2 = 51.56%`、`p1_test BalAcc = 0.4963`、13/13 临床全过），但 `64g L2 vs expert2 = 59.38%` 与 `gumbel48 v2.1 = 90.35` 未过硬门控；② **`NNUE v9`** 跨全 5 桶 Python/C++ `0.0` 一致、离线 `Val@0.40 SearchMAE 16.530 -> 16.397` 与 `p1_test AUC 0.8473 -> 0.8483` 全超 `v8`，但双种子 128 局直面战平 `50.00% (24W/80D/24L)` 且 `expert3 JBS-L1` 微降至 `97.22` 未过门控；③ **`V7.8`** 在生产预算 `24g FullBoard p4hybrid_ms350` 以 **`9胜11和4负 = 60.42%`** 强势击败 `V7.5`（`p1_val BalAcc = 0.5202` 新高、`p1_test BalAcc = 0.4957`、13/13 临床全过），但 104 局总计 `48.56%` 且 `gumbel48 v2.1 = 89.15` 未过门控。严守 `AGENTS.md` 硬门控纪律保持现役双冠 **`models/v7_5_74ch_wdl_rl.pt + models/nnue_v8_mb.jnnue`** 默认主力不变，全量归档三份候选及完整 SHA256/空载报告至 `models/MANIFEST.jsonl`，并定位现役 `74ch 12×128` 盆地与 `V5.1..V7.3` 旧池饱和瓶颈。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十六批。
> - 🚀 **（2026-12-05）V8 动态盘面边图架构换代 + NNUE v3 (`1728×192`) 双端升维 + `p4_hybrid` 根搜协同蒸馏与纯强手 Tier-S 对手池 RL 突破 `V7.5` 平台期（`V8.1` 104 局直面 `V7.5` 首胜 `52.88% [19W/72D/13L]` 零败项、`NNUE v10` 128 局双种子胜 `v8` 且 `JBS-L2 = 64.06%`，P1/P2/P3/P4）**：① **NNUE v3 升维底座（`src_cpp/src/nnue.cpp`、`junqi/nnue.py`）** —— 扩充 +80 维纯公共行营军阶/围攻/堡垒/独苗工兵/明炸震慑特征（`1728×192×5` 桶，AVX2 12-YMM 零溢出核 + 256 位 Finny `meta_mask`，`297 ns/叶`，跨 5 桶 Py/C++ 差异 `0.0`，兼容 `v1/v2` 与零扰动 `v2->v3` 热启动），在物理去泄漏 `N=113k` 双零漂移教师集上产出 `nnue_v10_v3_mb`（`Val@0.40 MAE 16.530 -> 16.290`、`expert3 JBS-v3 88.33 -> 90.21 [camp_discipline +7.50]`、128g H2H **`51.17%`**、64g `JBS-L2` **`20W/42D/2L = 64.06% [Elo +100.4, LLR=+7.07]`**）与 `nnue_v10c_v3_mb`（冻结 `p1_test AUC = 0.8500` 历史新高、128g H2H 双种子全胜 **`21W/90D/17L = 51.56%`**、`p4_hybrid` 全四大靶场平齐 `v8`，仅因 `expert3 JBS-v2 Hard = 89.50` 差硬门槛 `89.67` 仅 `0.17` 分严守纪律保留 `nnue_v8_mb` 默认位）；② **V8 动态边图架构与 `p4_hybrid` 根搜协同蒸馏（`junqi/v6_tactical_planes.py`、`junqi/net.py`、`scripts/label_p4_hybrid_teacher.py`、`scripts/train_v8_0_hybrid_distill.py`）** —— 实时计算 `[B, 60, 60, 4]` 纯公共动态边图并接入 2 层 8 头全盘边图交互块、`V8EdgePolicyRefiner` 与 `V8ValueAttnPool`（Step-0 与 `V7.5` `0.0` 等价，参数 `11.22M -> 11.63M`）；冷启动零泄漏打标 `14,000 + 1,400` `p4_hybrid(d=4..5)` 根搜教师集蒸馏产出 **`V8.0`**，0-ply 裸网 `JBS-v3 Clinical` 暴涨 **`+10.21`（`64.69 -> 74.90`，恶手率 `0.250 -> 0.167`）**、`p4_hybrid v3 = 100.00`、`64g L2 = 63.28% (LLR=+5.57)`；③ **`V8.1` 纯强手 Tier-S 对手池自博弈（`junqi/train_rl.py`、`scripts/run_v8_1_strong_pool_rl.py`）** —— 剪除 `V5.1..V7.4` 弱代仅留 `[V7.5, V7.7, V7.8, V8.0]`（`strong_v8_league`）+ `d=4/90ms` C++/NNUE 陪练 + 零快步稀释 `64/128` 镜像对偶 + `p4_hybrid` 在线重锚，空载 104 局代际门控**首次全面击败 `V7.5`：`19胜72和13负 = 52.88%`（四项对抗零败项，全盘 `p4hybrid_ms220 = 60.42% [7W/15D/2L]`、`JBS-L2 = 51.56%`、`Gumbel-36/ms350 = 50.00%`）**，`64g L2 vs expert2 = 60.16% (accept_h1)`，`JBS-v3 Clinical` 全三形态超 `V7.5`（`p4 100.00 / gumbel48 72.50 [+4.69] / bare 69.58 [+4.89]`），`blunder_val` 与 `p1_test MAE (0.501)` 双超 `V7.5`，四局临床 **13/13** 全过；因静态旧标尺 `p4_hybrid v2-Hard (85.33 vs 85.83)` 与 `gumbel48 v2.1 (89.70 vs 90.55)` 微差 `0.50/0.85` 分，严格遵守未改门槛硬门控暂留现役 `V7.5 + NNUE v8` 默认位并将全套 V8 / NNUE v3 候选归档入 `models/MANIFEST.jsonl`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十七批。
> - 🧪 **（2026-12-05）`NNUE v11 / v11b (v3)` 旧核锚定反哺蒸馏 + 跨进程全局分层 `opp_mix` 修复 + `V8.2` 第二波强手池续训（纯神经全盘 `Gumbel-36` **`5W/18D/1L = 58.33%`** 击溃 `V7.5`、`p4 v2-Hard` 追平门控 `85.83`，揭示 V8 限时混合延迟瓶颈，P1/P2/P3/P4）**：① 为 [train_nnue_v10_v3.py](scripts/train_nnue_v10_v3.py) 新增旧 `v8` 核心 L2 防漂移锚定与残局桶独立 `gamma` 上限，基于 `V8.1` 宏观 WDL 产出 **`nnue_v11_v3_mb`**（成功将 `expert3 v2-Hard` 拉回 **`90.00`** 过线、128g H2H 双种子双胜 **`50.78%`**，仅 64g L2 `59.38% [accept_h1]` 差半胜）与 **`nnue_v11b_v3_mb`**（冻结 `p1_test@1.00 AUC = 0.8505` 再创新高、`64g L2 = 60.94% [LLR=+4.66]`、`p4_hybrid` 全靶场平齐 `v8`）；② 修复 [junqi/train_rl.py](junqi/train_rl.py) 多进程对偶自博弈单进程 `n_pairs=1` 引发的对手占比方差误熔断（改为跨进程全局分层 `global_pair_u`，实测 10 轮最大偏差压降至 **`<=2.5pp`** 零预警）；③ 零泄漏挖掘 `353` 条 `V8.1` 全 7 轨高分歧错题，结合三阶均衡重锚池（开中局风险翻棋 + `d>=3` / `v5_breakout` 残局）运行 10 轮 × 48 局（240 副纯镜像对偶）产出 **`V8.2`**（`swa_pure_avgbn`）：**纯神经全盘 25v25 `Gumbel-36` 以 `5W/18D/1L = 58.33%`（决胜 `83.3%`）创历史最佳击溃 `V7.5`**、`p4_hybrid v2-Hard` 成功拉升至 **`85.83`**（过线、零恶手）、`64g L2 vs expert2 = 60.16% (LLR=+4.28)`、`p1_test BalAcc=0.492 / MAE=0.502`、四局临床 **13/13** 全过，同时定位 V8 `1.52×` 推理延迟导致固定 `350ms` 限时混合走廊模拟数折损约 35%（`ms350 = 35.42%`）。严格按未改门槛硬门控保持现役 `V7.5 + NNUE v8` 默认位并将全套候选归档至 `models/MANIFEST.jsonl`。详见 [CHANGELOG.md](docs/CHANGELOG.md) 第七十八批。
> - ⚠️ **重建 C++ 扩展请用 `python scripts/build_cpp.py`**（`--clean` 全量）：本机 `reg.exe` 被安全策略拦截，setuptools 无法靠注册表定位 Windows SDK，直接 `pip install -e .` 会报 `C1083: 无法打开包括文件 'io.h'`。
> - ✅ 13 份专业文档 (>120k 字)
> - ✅ 全量单元测试通过（`python -m pytest tests/ -q`，数量随迭代增长，以 CI 输出为准）
> - ⚠️ Python ≥ 3.10，必须使用虚拟环境运行
>
> **代码审查报告（2026-09-15）**：原件已在 2026-09-18 瘦身中删除（指纹见 `docs/ARTIFACT_LEDGER.md`），
> 逐条结论与"在标签参考系修复后是否仍成立"的判读见 [docs/ARCHIVE_DECISIONS.md](docs/ARCHIVE_DECISIONS.md)
> — 全部条目已处置（含 P0 两处致命缺陷：热启动 optimizer 脱钩、对手权重加载）。
> ⚠️ **Value 相关数据集请用 `datasets/p1_v5`**（`ANCHOR_VAL_DIR`，探针/重锚默认）；
> `p1_v1~p1_v4` 的 Value 标签仍带参考系 bug（约一半对局反向），只可作历史存档。
> ⚠️ `junqi/expert/` 已**彻底删除**（2026-09-15）：该包不可导入且主流程零调用，
> 在线搜索引擎是 `junqi/search.py::ExpertSearchEngine`。删除原因、被引用的不存在成员、
> git 恢复命令见 [docs/06-References/DEPRECATED_EXPERT_PACKAGE.md](docs/06-References/DEPRECATED_EXPERT_PACKAGE.md)。

---

## 📚 核心文档导航

### 必读书单（按顺序）

1. **[AI_TRAINING_AND_HUMAN_PLAY_PLAN.md](AI_TRAINING_AND_HUMAN_PLAY_PLAN.md)** - P0-P4 执行基线与标签规则 ⭐
2. **[AGENTS.md](AGENTS.md)** - 大模型代理硬约束与契约 ⭐
3. **[JUNQI_RULES_AND_STRATEGY_GUIDE.md](docs/03-RulesAndStrategy/JUNQI_RULES_AND_STRATEGY_GUIDE.md)** - 规则细则、实战棋理与1000局官方大数据实证手册 ⭐
4. **[JUNQI_CHESS_INTELLECT_V2.md](docs/03-RulesAndStrategy/JUNQI_CHESS_INTELLECT_V2.md)** - 不完全信息博弈理论与棋理本体体系

### 详细文档目录

- **架构设计**: [PROJECT_REFACTORING_PROPOSAL.md](docs/02-Architecture/PROJECT_REFACTORING_PROPOSAL.md), [MODULAR_ARCHITECTURE_GUIDE.md](docs/02-Architecture/MODULAR_ARCHITECTURE_GUIDE.md)
- **实施指南**: [FOLDER_REFACTORING_IMPLEMENTATION_PLAN.md](docs/02-Architecture/FOLDER_REFACTORING_IMPLEMENTATION_PLAN.md), [REFACTORING_CHECKLIST.md](docs/01-GettingStarted/REFACTORING_CHECKLIST.md)
- **快速参考**: [QUICK_REFERENCE_CARDS.md](docs/QUICK_REFERENCE_CARDS.md), [QUICK_REFERENCE_V2.0.md](docs/QUICK_REFERENCE_V2.0.md)
- **理论体系**: [PROJECT_KNOWLEDGE_AND_THEORY.md](docs/03-RulesAndStrategy/PROJECT_KNOWLEDGE_AND_THEORY.md), [RL_TRAINING_ROADMAP.md](docs/05-ExecutionPlans/RL_TRAINING_ROADMAP.md)
- **开局行营争夺**: [CAMP_RUSH_OPENING_PLAYBOOK.md](docs/03-RulesAndStrategy/CAMP_RUSH_OPENING_PLAYBOOK.md) - 邻营度定理、闭合期望模型、25000 场占营竞赛与先手/后手策略决策树
- **变更记录**: [CHANGELOG.md](docs/CHANGELOG.md)

---

## 玩法与规则（已按 APK 解包规则对齐，权威对照见 ../apk_extracted/RULES_FROM_APK.md）

50 枚棋子（双方各 25：司令1 军长1 师长2 旅长2 团长2 营长2 连长3 排长3 工兵3 炸弹2 地雷3 军旗1——与 App `default.lay` 解码一致）洗乱、背面朝上铺满全盘 50 个非行营位置。双方轮流行动，**首次翻子颜色决定阵营**；每回合可"翻开一枚暗子"或"移动一枚己方明子"。吃掉对方军旗、或使对方无子可动即获胜。

- 棋盘 5 列 × 12 行；每方 5 行营（安全区，不可被攻击，开局空）+ 2 大本营（末排 2/4 位）
- **大本营不锁行动**（App 实测，可用 `hq_locks_pieces` 开启旧规则）
- **铁路一律直线滑行**，不拐弯（含四角弧线位置）；前线三通道中 col1/col3 完全不通、col2 为公路
- **工兵铁路飞行：全场任意转弯，且可飞越路径上的棋子**（1000 局真实复盘反推验证；早期"底线不转弯/不可越子"的实测结论均被数据推翻，见 `junqi/replay.py`）
- **禁止自杀攻击**：小子不可撞大子、非工兵不可碰雷（可用 `allow_suicide_attack` 开启旧规则）
- 战斗：大吃小、同级同尽；炸弹与任何子同尽；地雷不能动（工兵挖除、炸弹同尽）
- **扛旗双门槛（APK ruleflip.txt 原文）**：需先清光对方 3 雷（`flag_needs_mines_cleared`），且**只有工兵能扛旗**（`flag_gong_only`，对应 App"吃军旗:工兵"默认档）
- **和棋与长捉细则（APK 官方细则对齐）**：连续 70 步未吃子判和（`no_capture_draw_plies`）；总步数 1000 判和（`max_plies`）；可观察局面重复达 3 次（`repetition_draw_count`）时，若属单方连续严格追捉营外无援敌子则按官方 `list.cfg code 22` 判长捉方负（`perpetual_chase_loss=True`），若属双方互捉或非追捉往复则按 `code 42` 循环判和

与具体 App 细则有差异时，改 `junqi/config.py` 即可对齐（App"规则设置"对话框另有 大本营吃子开关/吃地雷者/吃军旗者 三项可选档；引擎默认取其"工兵/允许吃"默认档，中间档"最小棋子"未建模）。

---

## 🚀 快速开始

### 环境准备（必须）

本项目使用独立的虚拟环境管理依赖。**切勿直接使用系统 Python**！

> **虚拟环境位置（2026-09-15 起）**：虚拟环境已移出工程目录，位于同级
> `../venv_junqi_engine/`——避免 4.7 GB 的依赖树混在源码目录里（也避免被
> 误当项目内容扫描/归档）。`venv/` 已在 `.gitignore` 中，移动不影响版本控制。

```bash
cd junqi_engine

# 方式 A（最省事）: 用根目录脚本自动定位并激活，无需记相对层级
.\activate_env.ps1          # PowerShell
activate_env.cmd            # cmd.exe

# 方式 B: 手动激活（注意是 ..\ 不是 .\ —— 虚拟环境在上一级）
..\venv_junqi_engine\Scripts\Activate.ps1

# 验证
python -c "import torch; print(torch.__version__)"
```

> **两个高频报错**：
> 1. `.venv_junqi_engine\Scripts\Activate.ps1 : 无法将...识别为 cmdlet` —— 路径少了一个点：
>    venv 在**上一级**，应写 `..\venv_junqi_engine\...`（或用 `.\activate_env.ps1`）。
> 2. `ModuleNotFoundError: No module named 'torch'` —— 当前会话用的不是项目虚拟环境。
>    常见于「旧 venv 被移动/删除后，会话里仍显示 `(venv)` 却实际指向已失效路径」：
>    提示符看着正常，但 `python` 已落到别的解释器上。**先 `deactivate`，或直接重开一个终端**，
>    再用上面方式 A 激活。

### 运行测试

```bash
# 方法 0（推荐）: 统一启动器，自动定位虚拟环境，避免用错解释器
.\run.bat test              # 等价于 pytest tests/
.\run.bat gui               # 启动人机对战
.\run.bat train_rl --epochs 5 --games 24

# 方法 1: 测试专用脚本（同样会自动定位虚拟环境）
.\run_tests.bat

# 方法 2: 使用完整路径（Windows / Git Bash）
"../venv_junqi_engine/Scripts/python.exe" -m pytest tests/ -v

# 方法 3: 激活虚拟环境后运行
python -m pytest tests/test_rules.py -v

# 运行所有单元测试（数量随迭代增长，此处不写死，以 `pytest` 输出为准）
python -m pytest tests/ -v --tb=short
```

> **常见坑**：直接敲 `python -m junqi gui` 时，若 PATH 上的 python 不是项目虚拟环境，
> 会报 `ModuleNotFoundError: No module named 'torch'`。现在包级导入会把它转成
> 明确提示（回显当前解释器 + 正确路径），但**最省事的做法是统一用 `run.bat`**。

### CLI 命令

统一入口推荐使用 **`python main.py [子命令]`**（支持任意终端直接运行 `python main.py`，会自动检测并切换至 `..\venv_junqi_engine` 虚拟环境，且**不带子命令默认直接打开人机对战 GUI**）；也可使用 `run.bat <子命令>` 或激活虚拟环境后运行 `python -m junqi [子命令]`。

```bash
# 最简一键启动人机对战界面（任意 Python 环境均可直接运行，自动切换虚拟环境）
python main.py              # 等价于 python main.py gui / run.bat gui

# 测试套件
python main.py test         # 或 run.bat test

# GUI 界面
python main.py gui          # 或 run.bat gui

# 局面计算器
python main.py calc         # 或 run.bat calc

# 训练（需要 PyTorch/GPU）
run.bat train_rl --epochs 5 --games 24

# 训练（P3 修订 2026-09-18：默认 lr=1e-4 + 每轮 Value 重锚 + p1_v5/test 健康验收）
#   热启动基座**按实测 Value 健康度选择**：
#   候选表 models/bc_v5.pt → bc_v5_value.pt → value_v5_head_bc_best.pt → value_v5_head_best.pt，
#   逐个跑 p1_v5/test 探针，首个达标者即采用（实测选中 bc_v5.pt）。
#   ⚠️ 以下模型**不在自动候选表**（`WARMSTART_LEGACY_PROBE_INVALID`），只能 --base 显式指定：
#      · models/best.pt —— 主干训于 p1_v2（含这 96 局冻结 test）⇒ 分数虚高（策略 Top1 52.90%
#        vs 没见过的基座 ~25%），且在修正后的验收集上 0.4972 acc / MAE 0.6051 / AUC 0.4374 不达标；
#      · models_b3/*、models_b3opp/* —— 主干+策略头与 models/best.pt **完全相同**（51/58 张量）。
#   🔴 **重要（2026-09-18 根因定论）**：`p1_v1~p1_v4` 的 Value 标签用了**错误的参考系** ——
#      把 list.cfg 的 P1/P2 索引当引擎座位号比较，而引擎 seat 0 ≡ 该文件先手方
#      ⇒ 约一半对局标签整体反向（探针上表现为"子力领先反而判负"，纯特征 AUC 0.2946）。
#      已修并重导出 **`datasets/p1_v5`**（AUC 0.7605 健全，sha256 可复现）。
#      ⇒ 做任何 Value 评测/训练**必须用 p1_v5**；旧集上的历史数值不可当基线。
#      详见 docs/CHANGELOG.md 第二十四批。
python -m junqi train_rl --epochs 5 --games 500 --sims 60 --fresh
#   ⚠️⚠️ **认输必须先关**（2026-09-18 实测）：Value 头在认输阈值邻域不可信 ——
#      忠实模拟 ResignTracker 得到 bc_v5.pt 触发 13 局、精度仅 53.8%（基率 22.5%）
#      ⇒ 误判的认输会写错终局、毒化 z 样本。第一轮请加 `--no-resign`，
#      或用 `--require-resign-safe` 做硬门槛（当前无干净基座达标）。
#   --base <path>              显式指定基座（跳过健康度探测）
#   --require-healthy-base     硬门槛：无基座达标即报错（P3 正式跑建议开启；
#                              线 = 平衡acc ≥0.45 / MAE <0.55 / 胜负 AUC ≥0.70 / 无塌缩，
#                              实测在 bc_v5.pt 上✅通过 —— 但**余量仅 0.0015**，
#                              5 seed 复测只有 1 个过线，见 models/LEGACY.md）
#   --mcts-batch-size N        MCTS 波式叶子批宽（P3/B2，2026-09-18）：
#                              1=串行（默认，与改动前逐位等价）；4~8 实测提速 2~2.9×
#                              （sims=60 时 batch=8 为 2.28~2.86×）。⚠️ batch>1 是**近似**
#                              （PUCT 选择顺序改变），batch=16 会让访问分布明显扁平化。
#   回滚开关：--no-reanchor 关闭每轮重锚（此时仅低学习率起作用）
#             --mcts-batch-size 1 回到逐位等价的串行搜索

# 重建"健康 Value 基座"（A3）—— 用修正后的数据集从零 BC：
#   python -m junqi train_bc --train-npz datasets/p1_v5/train.npz \
#          --val-npz datasets/p1_v5/val.npz --out models/bc_v5.pt \
#          --select-metric value_balacc      # 也可 policy_top1(默认) / value_accept
#   ⚠️ value_accept 的阈值（--accept-min-acc/--accept-max-mae）是**测试集刻度**的，
#      用来筛**验证集**轮次会因两集和棋占比不同（44.8% vs 54.8%）而失准，需按划分标定。

# Benchmark 评测
python -m junqi benchmark     # 50 题固定评测

# P0 评测门控（配对同牌/座位互换/Wilson 区间 + 三元 SPRT）
python -m junqi gate --a hybrid2 --b expert2 --seeds 100

# P1 真实终局标签 Value 头重训（官方 list.cfg 解密标签，候选权重不覆盖 best.pt）
python -m junqi distill_value --p1-dir datasets/p1_v3 --out models/value_distilled_v2.pt

# P2 搜索蒸馏（QSearch 专家教师软分布 -> Policy 头交叉熵）
python -m junqi distill_search --base models/bc_best.pt --states 1200 --depth 3
```

---

## 📁 项目结构（v2.0）

```
junqi_engine/
├── docs/                      # 核心文档库（13 份专业文档）⭐
│   ├── FINAL_REFACTORING_SUMMARY.md      # 重构总结
│   ├── JUNQI_RULES_AND_STRATEGY_GUIDE.md # 规则与策略手册
│   ├── ELO_RATING_SYSTEM_DESIGN.md       # 等级分设计
│   ├── PROJECT_REFACTORING_PROPOSAL.md   # 完整方案
│   ├── MODULAR_ARCHITECTURE_GUIDE.md     # 模块化指南
│   └── ... (共 13 份 >120k 字)
│
├── configs/                     # 配置文件目录 ⭐
│   ├── rules.yaml              # 规则参数
│   ├── training.yaml           # 训练超参数
│   ├── search.yaml             # 搜索参数
│   └── boards/                 # 棋盘配置
│       ├── standard.yaml       # 12×5 标准棋盘
│       └── compact.yaml        # 6×6 紧凑棋盘
│
├── scripts/                     # 工具脚本 ⭐
│   ├── gen_assets.py
│   ├── gen_eval_sets.py
│   ├── benchmark_p2.py
│   └── benchmark_expert.py
│
├── tests/utils/                 # 验证工具 ⭐
│   ├── _verify_a2.py
│   ├── _verify_fit_weights.py
│   └── ... (共 4 个文件)
│
├── models/                      # 模型输出目录
│   ├── MANIFEST.jsonl          # 模型注册表 ⭐
│   ├── checkpoints/            # 训练快照
│   ├── releases/               # 发布版本
│   └── pool/                   # 模型池
│
├── junqi/                       # 核心业务模块（保持平铺结构）
│   ├── __init__.py
│   ├── rules.py                # 规则定义
│   ├── state.py                # 状态机
│   ├── net.py                  # 神经网络
│   └── ... (共 31 个文件)
│
├── cli.py                       # CLI 入口点（历史壳，等价功能见 `python -m junqi`）⭐
├── run.bat                      # 统一启动器（自动定位虚拟环境）⭐
├── run_tests.bat                # 测试启动器 ⭐
├── requirements.txt             # Python 依赖 ⭐
├── AGENTS.md                    # 大模型规则
└── README.md                    # 本文件
```

---

## 🔧 高级配置

> **现状说明（2026-09-15 审查）**：`configs/*.yaml` 目前是**待接线的配置模板**，
> 运行期真正生效的是代码里的 `junqi/config.py`（`RuleConfig` / `SearchConfig` /
> `EvalWeights` 三个 dataclass）。**修改 YAML 不会影响运行行为**，也无热加载。
> 需要改参数请直接改 `junqi/config.py`，或先实现 YAML 加载再加开关。
> 目前仅有 `scripts/mini_junqi_experiment.py` 读取 `configs/mini_junqi_config.json`。

- **规则开关**: `junqi/config.py::RuleConfig` - APK 对齐参数（`configs/rules.yaml` 为模板）
- **训练超参**: `junqi/config.py` 与 `train_rl` CLI（`configs/training.yaml` 为模板）
- **搜索配置**: `junqi/config.py::SearchConfig`（`configs/search.yaml` 为模板）
- **棋盘规格**: `configs/boards/*.yaml` - 支持多棋盘尺寸（模板）

---

## 📖 详细文档索引

欲了解更详细信息，请查阅以下文档：

- **架构总览**: [PROJECT_REFACTORING_PROPOSAL.md](docs/02-Architecture/PROJECT_REFACTORING_PROPOSAL.md)
- **实施细节**: [FOLDER_REFACTORING_IMPLEMENTATION_PLAN.md](docs/02-Architecture/FOLDER_REFACTORING_IMPLEMENTATION_PLAN.md)  
- **模块化设计**: [MODULAR_ARCHITECTURE_GUIDE.md](docs/02-Architecture/MODULAR_ARCHITECTURE_GUIDE.md)
- **规则与实战策略**: [JUNQI_RULES_AND_STRATEGY_GUIDE.md](docs/03-RulesAndStrategy/JUNQI_RULES_AND_STRATEGY_GUIDE.md)
- **评估体系**: [ELO_RATING_SYSTEM_DESIGN.md](docs/04-TrainingAndEvaluation/ELO_RATING_SYSTEM_DESIGN.md)
- **快速参考**: [QUICK_REFERENCE_CARDS.md](docs/QUICK_REFERENCE_CARDS.md)

---

## 🎯 下一步行动

### 立即开始
1. ✅ 阅读 [`FINAL_REFACTORING_SUMMARY.md`](docs/01-GettingStarted/FINAL_REFACTORING_SUMMARY.md) 了解工程重构
2. ✅ 运行 `.\run.bat test` 验证安装（会自动定位虚拟环境）
3. ✅ 启动 GUI: `.\run.bat gui` 体验人机对战

### 深入学习
1. 📚 阅读 [`AI_TRAINING_AND_HUMAN_PLAY_PLAN.md`](AI_TRAINING_AND_HUMAN_PLAY_PLAN.md) 了解 P0-P4 路线图与官方标签规则
2. 🎓 研读 [`JUNQI_RULES_AND_STRATEGY_GUIDE.md`](docs/03-RulesAndStrategy/JUNQI_RULES_AND_STRATEGY_GUIDE.md) 掌握实战棋理
3. 🔬 探索 [`JUNQI_CHESS_INTELLECT_V2.md`](docs/03-RulesAndStrategy/JUNQI_CHESS_INTELLECT_V2.md) 学习不完全信息博弈理论

---

```bash
python -m junqi gui
```

参照手机 App 截图风格：木纹棋盘、铁路虚线、行营圆圈、大本营括号。**棋子贴图为 APK 原版资源**（`gen_assets.py` 从解包精灵表切片生成 `assets_app/cells/`，缺文件时自动回退矢量绘制）；状态栏实时显示官方规则线（手数/1000、无吃子/70、循环线）。

- 点己方明子 → 红框选中、红框高亮合法落点（虚线=移动，实线=吃子）→ 点落点执行
- 点暗子两次确认翻开（防误触）
- 右侧面板：AI 引擎选择（默认 **P4混合智能 `p4_hybrid`**，可选 **专家搜索 `expert`** / **纯神经MCTS `nn`**；其中纯神经MCTS直连最新 `V7.5` 权重 + Gumbel Stochastic MCTS）、四档算力（**快 0.4s / 标准 1.8s / 深算 5s / 大师 20s**，搜索最高解锁至 20 层并回显 `[d=..., ...s]`，纯神经MCTS 映射 `64 / 256 / 640 / 1600 sims` 并回显 `[Gumbel ...sims, ...s]`）、**发牌种子**（同种子同布局，便于复现检验具体走法）、执先手/后手、暗子剩余构成（公开信息推断）、对局记录
- **提示**按钮：AI 给你推荐前 3 个走法（金框标注推荐步）
- **悔棋**：一键回退到你上一次行动前
- AI 与提示都会**主动规避循环判和局面**（可观察局面重复计数传入搜索根节点罚分）

---

## 局面计算器（交互式）

```bash
python -m junqi calc
```

常用命令：

```
deal 42                新开真实发牌局（内部可见底牌，用于研究）
set 5,2 r师            手动放子（r/b + 司军师旅团营连排工炸雷旗，?? 表示暗子）
color r                设当前行动方执红（录入实战中盘局面用）
best 3 2 4             前3个建议，搜索深度2、翻子采样4（约0.3秒）
best 3 3 3             深度3深算（约10秒）
move 5,2 6,2           走子（自动战斗结算）
play 10                双方搜索自动走10手
undo / save 1.json / load 1.json / show / quit
```

---

## 真实复盘数据：回放与权重拟合（AI 训练）

`军旗复盘/` 下的 1000 局真实对局（.sav，含完整暗子身份表，已全量验证与引擎规则零矛盾）：

```bash
python -m junqi replay ../军旗复盘           # 解码+回放校验+统计报告（1000/1000 通过）
python -m junqi fit ../军旗复盘 --verify 60  # 行为克隆拟合估值权重（条件logistic）
python scripts/mine_replays_report.py        # 1000局官方历史数据库(list.cfg)联合大数据挖掘报告
```

- **官方胜负数据库破译**：成功逆向 `libjunqi.so` 破译 `list.cfg`（DES-ECB 加密），获得全部 1000 局 100% 权威终局胜负与原因码（核心玩家 458 胜 241 负 301 和；认输折叠 45.6%、协议和棋 26.5%）。
- **实战棋理与量化挖掘报告**：报告文件已在 2026-09-18 瘦身中删除（指纹见 `docs/ARTIFACT_LEDGER.md`），
  结论已全面融入 [`JUNQI_RULES_AND_STRATEGY_GUIDE.md`](docs/03-RulesAndStrategy/JUNQI_RULES_AND_STRATEGY_GUIDE.md)
  与 [`JUNQI_CHESS_INTELLECT_V2.md`](docs/03-RulesAndStrategy/JUNQI_CHESS_INTELLECT_V2.md)；
  需要原件时用 `python scripts/mine_replays_report.py`（从 `军旗复盘/` 重算，可完全复现）。
- fit：每局采样决策点，人类动作 vs 候选动作做条件 logistic 回归（验证集早停+符号约束），产出 `reports/fit_weights.json`。
- 实测效果（1000 局，85/15 训练/验证）：人类动作命中率 top1 0.482→0.525、top3 0.698→0.745；新权重 vs 旧权重镜像分 0.544。

---

## 深度强化学习自对弈训练（AlphaZero / MCTS 范式）

基于 PyTorch + CUDA（适配 RTX 4080 SUPER 等现代显卡）：

```bash
# 仅用于短周期/中等规模复验；当前禁止据此启动 P4.4 长期挂机训练。
# 首次从旧基线重启可加 --rebase-baseline（备份旧 best 并用 bc_best 重建发布基线）。
python -m junqi train_rl --epochs 5 --games 24 --sims 25 --eval-games 4 --workers 4 --out-dir models

# 经验池落盘默认每 5 轮一次（实测约 3.8 GB/份）；--buffer-save-every 0 除末轮外不写，
# 1 恢复旧的"每轮写 4GB"行为
python -m junqi train_rl --epochs 5 --games 24 --buffer-save-every 5

# 清理 models/ 中间产物（默认 dry-run，必须 --yes 才真正删除；
# 热启动链上的 best.pt / bc_best.pt / value_distilled*.pt 受保护）
python scripts/cleanup_models.py

# 运行固定 50 题实验靶场基准测试（S0 起真值与类别一致，含 Brier/预测熵指标）
python -m junqi benchmark --model models/best.pt

# S2 专家价值蒸馏预热（仅训练价值头，产物被 train_rl 热启动链自动优先采用）
python -m junqi distill_value --base models/bc_best.pt --out models/value_distilled.pt --samples 1200
```

- **状态张量化（38 通道双模式）**：包含己方/敌方 12 级明子分布、暗子掩码、精确子力差平面、死区潜力、铁路/行营几何掩码、工兵地雷存活全局状态、连续无吃子步数进度、阶段标记、世界模式标志、以及 **通道36/37的重复历史计数（seen >= 1 / seen >= 2）**。
- **双头网络架构 (`JunqiNet`)**：6-Block 残差卷积（ResNet）主干，Policy Head（输出 3650 维动作 logits）+ Value Head（输出 Win / Draw / Loss 三分类概率）。
- **MCTS 搜索 (`MCTS`)**：使用 $c_{\text{puct}} = 0.6$ 与 $\epsilon = 0.20, \alpha = 0.15$ Dirichlet 探索噪声；历史重复计数已接入 NN/MCTS 根、叶与树内终局判断，并新增循环规避专项测试。
- **训练闭环与门控（V2.3）**：candidate 与 best 已分离，检查点可恢复真实 Replay Buffer；Worker 已有多类对手分支。
- **晋升门控唯一真源（`junqi/eval_gate.py`）**：2026-09-15 起训练主循环的 `train_rl.evaluate_gate` 直接委托 `eval_gate.run_gate`（配对同牌 + 先后手互换 + Wilson + 三元 SPRT），
  此前它是另一套**非配对同牌**且 `device` 写死 `cpu` 的平行实现，其数字不具备统计效力。
- **数据质量改造（2026-09-13）**：自对弈生成侧使用独立夹具（无吃子判和 70→120 步、循环判和 3→4 次），评测门控保持官方规则；认输机制（走子方根 Value ≤ −0.95 连续 8 回合、ply ≥ 40）按官方 code 21 语义提前终局（认输局的 Value 样本不入训练池，仅保留 Policy——防止未校准 Value 的自证回路）；和棋局 quiet ≥ 60 的尾部垃圾样本不入池；每轮打印决胜率与终局原因分布。详见 [AI_TRAINING_AND_HUMAN_PLAY_PLAN.md](AI_TRAINING_AND_HUMAN_PLAY_PLAN.md) P3 节修订。

> **训练状态（2026-09-01）**：P4.4 长期挂机准入仍未通过。Epoch 6 已将重复和棋降至 0/32，但候选仍 `promoted=false`，Value MAE `0.5690`、准确率 `20.0%`、Win 预测为 0。启动训练和自动晋升采用两套独立门槛，详见 [P4 执行计划](docs/P4_EXECUTION_PLAN.md#p44-长期挂机准入复审与开启条件2026-09-01)。

---

## 目录结构

```
junqi/rules.py       棋盘几何、铁路网、走法生成辅助、战斗结算
junqi/state.py       对局状态、发牌、合法走法、机会节点翻子、JSON 记谱、可观察局面键
junqi/encoder.py     状态空间 38 通道双模式张量编码与 3650 维动作空间编解码
junqi/net.py         双头 Policy-Value 残差网络（JunqiNet，三分类 Value Head）
junqi/mcts.py        神经网络引导的 PUCT 蒙特卡洛树搜索（黄金探索区间 c_puct=0.6）
junqi/train_rl.py    深度强化学习自对弈训练流水线（P3.3 门控增强闭环）
junqi/benchmark.py   实验靶场题库（50标杆残局）与指标看板生成器
junqi/ai.py          估值函数 + 期望化搜索 + NNAgent 深度学习代理
junqi/selfplay.py    策略池（含 NNStrategy）、批量对局、统计聚合、Markdown 报告
junqi/tune.py        估值权重调优（镜像自对弈爬山）
junqi/replay.py      App .sav 复盘解码与引擎回放
junqi/fit_weights.py 复盘数据行为克隆拟合权重
junqi/calculator.py  交互式局面计算器
junqi/config.py      规则开关、估值权重、搜索参数
junqi/gui.py         人机对战图形界面
tests/               全量单元测试（规则 + 复盘 + RL/MCTS + P3/P4 + 开局占营竞赛与 Δ 战术专项）
metrics/             实验靶场看板（按需重建；2026-09-18 瘦身已清空）
models/              核心权重：best.pt（发布基线）、bc_best.pt、bc_v5.pt / bc_v5_value.pt（过线基座）
                     状态与"哪些能用/哪些已失效"见 models/LEGACY.md；被删权重指纹见 docs/ARTIFACT_LEDGER.md
reports/             评测归档（按需重建；原件已删除，指纹见 docs/ARTIFACT_LEDGER.md）
datasets/            唯一可用教材 = p1_v5（口径与重建命令见 docs/DATA_LEDGER.md）
scripts/             挖掘流水线、性能评测基准、人机 playtest 仿真与工具集
docs/                01~08 分类体系化理论文档、规则手册与 CHANGELOG.md
军旗复盘/            官方 1000 局原始 .sav 对局样本与 list.cfg 历史数据库
```
