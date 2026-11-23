# P3 自博弈解锁修复计划（2026-09-18）

> **阶段归属**：`P3`（强化学习自博弈）
> **目标**：让"长期免看管自博弈"具备准入资格 —— 依次通过 **A 段（训练信号健康化）→
> B 段（你的两项攻坚：算力 / 对手结构）→ C 段（3~5 轮中等规模闭环验证）**。
> **初始基线文件**：`AI_TRAINING_AND_HUMAN_PLAY_PLAN.md`（P3 章节 + §7 评估协议）、
> `docs/05-ExecutionPlans/P4_EXECUTION_PLAN.md`（P4.4 双开关与量化阈值）。
> **本计划的两个来源**：用户提出的两项攻坚（算力升 sims、对手结构去近亲繁殖）
> ＋ 复核中发现的**入口缺陷**（Value 头健康度）。

---

## 0. 为什么把"Value 健康度"排在两项攻坚之前

用户的判断是"破算力 + 改对手结构 → 3~5 轮闭环 → 开长跑"。方向正确，但**时序上缺一环**：

- P3 章节的两次准入失败（2026-09-01、Epoch 6）**原因完全一致 —— Value 头类别塌缩**
  （全预测 Draw；Epoch 6 预测分布 0 Win / 35 Draw / 15 Loss）。
- 而当前热启动链首选 `models/value_distilled_v2.pt`，该文件 2026-09-17 21:56 重建后
  **诚实 val 平衡准确率 0.3247（低于 1/3 随机）**、MAE 0.710。
- **算力与对手结构的改动会让自对弈跑得更快、更久、产生更多样本；如果 Value 头没有判别力，
  只是更快地生产垃圾 z 标签。** 具体毒化路径在 §1 第 7 条。

⇒ **A 段是 B 段的前置**，而不是可选项。A 段本身很小（两处缺陷 + 一个选择逻辑），
不会推迟 B 段。

---

## 1. 已核实的事实基础（避免计划建在错误前提上）

| # | 事实 | 证据 / 来源 |
|---|---|---|
| 1 | **GPU 可用**：RTX 4080 SUPER、torch 2.5.1+cu121、20 核 | `scratch/_probe_p3_compute.py` |
| 2 | **单局面 NN 前向：CPU 4.16 ms、CUDA 1.62 ms** ⇒ 单状态换 GPU 只有 **2.6×**，瓶颈是 kernel 启动开销 | 同上 |
| 3 | ⇒ **真正的杠杆是"批处理"而不是"换设备"**：把一手 60 次模拟的叶子合成一批做一次前向 | 由 2 推得；`net.predict_batch` 已存在（`net.py:231`） |
| 4 | ⚠️ **`junqi_core` 只导出专家/APK 能力，没有任何神经网络** | 探针打印的导出列表；`core_bridge.py` 只有 `eval_expert_cpp` / `ExpertQSearch` / `ExpertSearch` / `ApkSearchEngine` |
| 5 | ⇒ **"C++ 核心加速"帮不了自对弈的 NN 推理**；它加速的是 **expert 对手**（已 19~43×）与规则/合法动作层 | 同上 |
| 6 | 对手配比**已有** `--opp-preset`：`baseline`（mirror .50 / best .25 / expert .10 / greedy .10 / random .05）、`diverse`（mirror .30 / best .30 / expert .20 / greedy .15 / random .05） | `train_rl.py:60-71` |
| 7 | 自对弈**生成侧与评测侧已分离**：`GENERATION_CFG`（no_capture 120、repetition 4）⇒ ④ 里 40% 判和**不会**按原样搬进自对弈 | `train_rl.py:73-78` |
| 8 | Value 探针机制**齐备可复用**：`probe_value_health`（p1_v3/test，9,381 条官方标签）、`value_acceptance`（acc≥0.45、MAE<0.55、无塌缩）、每轮 `accept_streak` | `train_rl.py:454-474`、`train_rl.py:1416-1423` |
| 9 | 🔴 热启动链 `ckpt → value_distilled_v2.pt → value_distilled.pt → bc_best.pt → best.pt`，**无 `--base` 参数**（只有 `--fresh`） | `train_rl.py:1276-1288` |
| 10 | 🔴 选择 `value_distilled_v2.pt` 的理由（同处注释 0.735/0.288）是**已作废的泄漏值** | `reviews/BC_ACCEPTANCE_VERDICT_2026-09-17.md:105` |
| 11 | 🔴 "健康 Value 头"这一**失真说法仍在 3 处** | `README.md:148`、`scripts/cleanup_models.py:25`、`train_rl.py:1280-1282` |
| 12 | P3 有**认输加速**：走子方根 Value ≤ −0.95 连续 8 次己方回合（ply ≥ 40）判认输 | `train_rl.py:125-140` |
| 13 | 已实证认输标签进 Value 会**自证回路**（首轮 500 局准确率 60% → 16%），故认输局只进 Policy 池 | `AI_TRAINING_AND_HUMAN_PLAY_PLAN.md:191` |
| 14 | P4.4 量化门槛：任一预测类别占比 `<90%`；相对启动基线 MAE 恶化 `≤0.05`、准确率下降 `≤5pp`；**W/D/L 都必须有可学习信号** | `docs/05-ExecutionPlans/P4_EXECUTION_PLAN.md:74` |
| 15 | 🔴 **探针集不能跨血统使用（A1 实施时实测取证）**：三个 p1_v3 血统候选在探针上为 **0.361 / 0.318 / 0.354（全部不达标）**，而 p1_v2 血统的 `models/best.pt` 是 **0.735 / MAE 0.288** —— 与旧注释那句"实测 0.735 / 0.288"**逐位吻合**，即那次污染测量。⇒ 该数字是"背下了被泄漏的留出集"，**不是真的健康** | `scratch/_real_base_selection.py` 实跑输出 |

**第 7 条的直接推论（必须写进计划）**：Value 头若无判别力，
认输判定（第 12 条）要么**永不触发**（回到判和主导、z=0 样本无信号），
要么**乱触发**（把未定的局面提前判死）。这正是第 13 条那个"60%→16%"事故的机制。

---

## 2. 阶段划分、验收与回滚

### A 段 —— 训练信号健康化（前置，P3 入口）

| 项 | 内容 | 验收 | 回滚 |
|---|---|---|---|
| **A1** | 热启动基座改为**按实测 Value 健康度选择**（复用 `probe_value_health` + `value_acceptance`）；新增 `--base <path>` 显式覆盖；新增 `--require-healthy-base` 硬门槛（无达标基座即报错）；清理 3 处失真注释 | 单测（注入 stub 探针）覆盖：达标者优先、`--base` 覆盖、无达标时硬门槛报错；实跑打印候选对照表 | 删 `--base` / `--require-healthy-base` 即回到旧链 |
| **A2** | 修 `train_value_distill` 两处已定证缺陷：① 两分支回归目标量纲不一致（`tanh(1e6/600)=1.0` vs `tanh(1)=0.7616`，差 0.2384）；② `train_value_head_only` 用 `net.train()` 会把 BN 统计改写（须 `net.eval()` + `net.value_head.train()`） | 单测断言：冻结分支下 `policy_head.*.running_mean` 不变；两分支标签量纲一致 | 独立 commit，可 revert |

> **A2 状态更正（2026-09-18 核验）**：⚠️ **本项在写此计划时即已完成** —— 两处缺陷
> 已于**第十七批（2026-09-17）**修完并有测试固化，本计划把它列为"待修"是文档滞后：
> ① 采样分支回归目标已改 `±float(WIN_SCORE)`（`train_value_distill.py:214-215`），
> 断言见 `tests/test_value_reanchor.py::test_value_target_scale_and_domain`；
> ② `train_value_head_only` 已是 `net.eval(); net.value_head.train()`
> （`train_value_distill.py:478-479`），冻结断言见同文件
> `test_train_value_head_only_freezes_batchnorm_running_stats`。
> 核验方式：`pytest tests/test_value_reanchor.py tests/test_s2_fixes.py` → **28 passed**。
> ⇒ A2 不构成 P3 的独立前置，A3 才是。
| **A3** | 在**干净划分**（p1_v3 已 `leak_free`；p1_v4 的 test 恒等于 canonical）上重跑 `distill_value` | **平衡 acc ≥ 0.45、MAE < 0.55、`collapse_warning=False`**（即 `value_acceptance` 通过）+ W/D/L 三类都有预测 | 产物另存文件名，不覆盖旧权重 |

#### A1 执行结果（2026-09-18，已完成）

改动：`junqi/train_rl.py` 新增 `select_warmstart_base`（纯函数，探针可注入）+
`_probe_base_value_health`（在**独立新网络**上探测，绝不触碰训练用的 net/optimizer）+
`WARMSTART_BASE_CANDIDATES`；新增 `--base` / `--require-healthy-base`；
`junqi/__main__.py` 同步接线；新测试 `tests/test_p3_warmstart_and_oppmix.py`（13 项）；
清理 3 处"健康 Value 头"失真注释（`README.md`、`scripts/cleanup_models.py`、`train_rl.py`）。

**实测对照表**（探针 = p1_v3/test 独立留出集，验收线 acc≥0.45 / MAE<0.55 / 无塌缩）：

| 候选 | 血统 | 平衡 acc | MAE | 塌缩 | 判定 |
|---|---|---|---|---|---|
| `models/value_distilled_v2.pt` | p1_v3 | 0.361 | 0.641 | 否 | ❌ |
| `models/value_distilled.pt` | p1_v3 | 0.318 | 0.599 | **是** | ❌ |
| `models/bc_best.pt` | p1_v3 | 0.354 | 0.649 | 否 | ❌ |
| ~~`models/best.pt`~~ | p1_v2 | 0.735 | 0.288 | 否 | ⛔ **探针无效，已移出自动候选表** |

**关键结论**：**三个血统干净的候选全部不达标**（最高 0.361 < 0.45 线），
⇒ **A3（重锚 Value 头）是 P3 的硬前置**，不是可选项。
默认行为 = 强告警 + 取顺序第一个（`value_distilled_v2.pt`）；
正式跑应加 `--require-healthy-base` 让它直接失败，逼出 A3。

设计要点（都来自踩过或被测试抓出的坑）：
1. **提前退出**：探针要跑 9,381 条样本，首个达标者即返回；未探候选仍记 `skipped` 行
   （否则对照表看起来"候选表就这么短"，掩盖被省略的条目 —— 这一条是被单测抓出来的 bug）。
2. **不按"跨候选准确率"回退，只按候选表顺序回退**：顺序本身编码血统可信度，
   而"准确率排序"恰好依赖第 15 条那个被污染的指标。
3. **坏文件不得炸掉训练启动**：`_probe_base_value_health` 在探测边界刻意兜底宽泛 `Exception`
   —— 实测损坏 `.pt` 会抛 `_pickle.UnpicklingError`，逐个列举异常类型必然漏
   （这一条也是被单测抓出来的 bug）。
4. `--base` 指向旧血统模型时打印污染告警，但尊重运维意图。

#### A3 执行结果（2026-09-18）—— 🔴 **未达成；探针集本身被定证不可用**

本轮先做了全仓普查与血统甄别（4 个只读脚本），**中途一度以为找到了合格基座，
但在"双重未见子集"复验时自我推翻**。完整证据链如下（全部实测可复现）。

**① 普查：25 个 `.pt` 里有 16 个"达标"，但高分集中在两组重复指纹上**
（`scratch/p3_base_census.py`）。`p1_v3/test` 上 `0.7331~0.7348` 的 8 个候选指纹
完全相同 ⇒ 它们是同一份 Value 头，高分来自血统污染。

**② 血统甄别：`models_b3/*`、`models_b3opp/*` 的主干就是 p1_v2 血统**
（`scratch/p3_lineage_attribution.py` 参数逐位比对）：其 `candidate_latest.pt` 探针
0.6232 / 0.6080 看似达标，但主干 + 策略头 + aux_head 与 `models/best.pt`
**51/58 张量逐位相同**（仅 value_head 不同）。血统链闭环：运行日志记录"从
`value_distilled_v2.pt` 热启动"，而 09-14 当时该文件即 p1_v2 血统那份
（`value_distilled_v2_legacy_20260913.pt` 与 `best.pt` **106/106 逐位相同**）。
⇒ 加入 `WARMSTART_LEGACY_PROBE_INVALID`（扩到 7 项）。

**③ 一度误判**：`models/candidate_latest.pt` 探针 0.6187、自身 val 0.6696、
train−test 仅 +0.146、胜负 AUC 0.7398，且主干与两个血统源 58/58 全不同 ——
**看起来**是唯一同时过探针与诚实口径的候选，曾被加入自动候选表并让
`--require-healthy-base` 通过。

**④ 自我推翻（本轮最重要的发现）**：把探针限制到
"p1_v2 全部划分 + p1_v3/train 都没见过"的**双重未见子集**
（1,645 条，类别均衡 283/1079/283），**全部 28 个候选的平衡准确率落入
0.0200 ~ 0.3333，其中 27/28 严格低于随机（0.3333）**：

| 候选 | 全量 p1_v3/test | 双重未见子集 | 差距 |
|---|---|---|---|
| `models/candidate_latest.pt` | 0.6187（AUC 0.7398） | **0.2823（AUC 0.1862）** | −0.3364 |
| `models/bc_best.pt` | 0.3539 | 0.2961 | −0.0578 |
| `models/best.pt` | 0.7348（AUC 0.9131） | 0.2711（AUC 0.3576） | −0.4637 |
| 全部 28 个候选 | — | **0.0200 ~ 0.3333** | 随机 = 0.3333 |

> 📌 **口径更正（2026-09-18 独立复核）**："全部 25 个 / 0.2565~0.3333"漏计了
> 09-18 重锚实验新增的 3 个 `models/value_base_*.pt`，并排除了 4 个 0.0200 的
> 完全反向候选。准确值见 `scratch/p3_clean_subset_ranking.json`（28 行）。

**方向判读（此前写反，2026-09-18 独立复核更正）**：同一干净子集上
"纯子力差单特征"（编码器通道 25，"己方 − 对方"）的 AUC 是 **0.1126（原方向）**；
**0.8874 是取负号（−material_diff）之后的结果**。交叉表：`md>0` 的 713 行
= Win 52 / Draw 459 / **Loss 202**，`md<0` 的 749 行 = **Win 207** / Draw 483 / Loss 59
⇒ **该子集里"子力领先的一方"被判成输家**。

⇒ **不能**据此得出"该子集完全可预测、全体塌回随机是真实判别力失败"：这组数据
分不清"模型无判别力"与"探针标签方向反了"，而后者另有独立证据（见 ⑤）。反证是
**候选分数与子力特征同向**（`candidate_latest` 0.1862 / `bc_best` 0.1752 /
`value_distilled` 0.0768，都贴 0.1126 而非 0.5）；若该子集标签确为翻转，
`candidate_latest` 会变成 **0.8138**。即"全体一致低于随机"是**系统性反向**的特征。
（分阶段复核：干净子集 574 开局 / 298 中盘 / 773 尾盘，三阶段全部低于随机。）

**⑤ 更严重：探针集自身的标签方向在内部不自洽**（`scratch/p3_definitive_label_direction.py`）
用同一个纯特征做方向检验：

| 划分 | AUC(+material_diff) | 方向 |
|---|---|---|
| p1_v3/train | 0.5465 | 正常 |
| p1_v3/val | 0.5675 | 正常 |
| p1_v2/train | 0.5444 | 正常 |
| p1_v2/test | 0.5408 | 正常 |
| **p1_v3/test** | **0.2946** | **反转** |
| p1_v4/test | 0.2946 | 反转（同一冻结 test） |

而 `values`/`val_classes` 映射自洽（class0→+1、class2→−1），且 p1_v3/test 与 p1_v2
在同状态上标签 **98.4% 一致**（原写 98.8%，2026-09-18 复核更正）。⇒ 矛盾无法用
"赋值代码写错"解释，但足以判定：**`p1_v3/test` 不能作为 Value 验收探针**（它既与 train
方向不一致，又无法在未见分布上区分任何候选）。

**根因定位（2026-09-18 独立复核补充）**：反转**跟着冻结 test 的那批对局走**，不是
p1_v3 导出的产物 —— 同一批状态在 p1_v2 与 p1_v3/test 上 `material_diff` 逐位相同、
标签 98.4% 相同；而在 `p1_v2/train` 内部按"是否出现在 p1_v3/test"拆分：
出现的 6,692 条 AUC **0.3623（反转）**，未出现的 57,893 条 AUC 0.5625（正常）。
⇒ 下一轮排查必须覆盖 **p1_v2 时代这批 test 对局的官方 `winner` 语义与座位映射**，
不能只查 p1_v3 的导出代码。

> ⚠️ 一个**未定论**的方向：曾试图按官方终局码分组（假设认输局 `rc=21` 的 winner
> **✅ 根因已定论（2026-09-18 第二轮，见 `docs/CHANGELOG.md` 第二十四批）**：
> 上面那个"未定论"其实是**标签参考系错配**，与 `rc=21` 的 `winner` 语义无关。
> `junqi/dataset.py` 旧实现把 `list.cfg` 的 P1/P2 索引直接与**引擎座位号**比较，
> 而引擎恒从 seat 0 起走、"首翻定色"让 seat 0 ≡ 该文件先手方 ⇒ 约一半对局标签反向。
> 定证方式（`scratch/p3_label_frame_decision.py`）：先用"前 6 行公开状态哈希序列"把
> npz 局段**精确**配回 `.sav`（`split_files.json` 的顺序与 npz 行顺序不同！），
> 再对照 4 种参考系 —— 按颜色（P1≡码段1-12='r'）时三个划分的子力方向 AUC
> 0.7602/0.8501/0.7820，且与引擎自身终局判定 **63/63** 一致；按座位号仅 34/63。
> 已修 + 重导出 `datasets/p1_v5`（纯子力差 AUC 0.2946 → **0.7605**）。

**A3 结论（2026-09-18 第二轮更新）：*已达成*。**
- 新验收集 `datasets/p1_v5` 上线（同一批 96 局冻结 test、`leak_free`、sha256 可复现）；
- 验收线在新集上重建：平衡acc ≥0.45（随机/恒Draw 0.3333、纯子力差规则 0.4276）、
  MAE <0.55（恒Draw 0.4517）、**AUC ≥0.70（新增；纯子力差规则 0.7014）**、无塌缩；
- 用修正后的数据从零训练 **`models/bc_v5.pt`**：test **0.4515 / 0.5177 / 0.7190 / 无塌缩
  ⇒ 达标**；`--require-healthy-base` 走真实代码路径实测**报通过**并选中它。
- 全部 28 个旧候选在新集上**依然全部不达标** ⇒ `WARMSTART_LEGACY_PROBE_INVALID`
  结论不变，但理由从"探针不可信"变成"探针可信、它们确实不健康"。

**替代方案（第二十三批，预授权）也已按序跑完并全部未过线**（`scratch/p3_reanchor_experiment.py`）：

| 臂 | 配置 | test 平衡acc | 判定 |
|---|---|---|---|
| lr 1e-5 联合微调 | 主干+头，3 epoch | 0.3524 | ❌ |
| lr 1e-3 联合微调 | +wd 1e-2，5 epoch | 0.3429 | ❌ |
| 重置 Value 头 + 冻结主干 | lr 5e-4，6 epoch | 0.3565 | ❌ |

那三臂都停在 0.34~0.36 —— 现在可以确认：**那不是"模型封顶"，而是当时用的标签是反的**。
用正确标签从零训练即可到 0.45+（且这是**血缘干净**、未见过评测对局的诚实数字）。

**下一步**：A3 已解除，可进入 C 段；但开跑前请先看第二十四批 §四的第 2 条 ——
在真正未见的局面上，目前**没有任何 Value 头能超过"单特征规则"**
（干净子集上单特征 0.5241/0.7846，最干净的模型 0.5000/0.7863），
故 P3 起步后的主要瓶颈仍在 Value 能力，而不是入口口径。

### B 段 —— 用户提出的两项攻坚

| 项 | 内容 | 验收 | 回滚 |
|---|---|---|---|
| **B1** | **对手结构去近亲繁殖**：新增 `--opp-preset diverse_hard` = `mirror 0.20 / best 0.30 / expert 0.30 / greedy 0.15 / random 0.05`；并补 **逐轮对手实际占比日志**（P4.4 至今未过的一项） | 日志能证明实际占比 ≈ 目标占比（含 `best` 中"历史快照 vs 已发布模型"的拆分）；mirror ≤ 0.25 | `--opp-preset baseline` |
| **B2** | **算力：MCTS 批内叶子前向**。把"选叶子 → 逐个前向"改成"选 N 个叶子 → `predict_batch` 一次前向"。复用 `net.predict_batch`，不改搜索语义 | **验收已按实测修正（2026-09-18，见下）** | `--mcts-batch-size 1`（等价串行） |

> **B2 验收修正（2026-09-18 实施后实测）**：原判据"决策与访问分布**逐位一致** + 每手墙钟
> **≥3×**"**两条都不成立**，原因是数学与 Amdahl 定律，不是实现质量问题：
>
> 1. **逐位一致在本方案内不可得**：PUCT 第 k+1 次模拟的选择依赖第 k 次反传后的统计
>    （`visit_count` / `value_sum`），把 60 次模拟的叶子合成一批必然改变选择顺序。
>    要严格逐位等价只能改为**跨局批处理**（worker 内多局交错），工期与风险显著更高。
> 2. **≥3× 超出上限**：profile 实测 NN 前向占单局墙钟 **51%**（
>    `reports/profile_selfplay_sims20.log`：conv 46.23s + bn 18.75s + linear 5.17s / 123.68s）。
>    按 Amdahl 定律，非 NN 部分（`legal_actions` / `encode_state` / 规则推进）不变时
>    单进程理论天花板 = 1 / (1 − 0.51) ≈ **2.04×**。
>
> **修正后的验收（已全部实测通过）**：
> - ✅ **`batch_size=1` 与改动前逐位一致** —— `scratch/p3_mcts_baseline.py`
>   capture（改动前 12 局面）→ verify（改动后）**逐位一致 ✓**；
>   `tests/test_p3_mcts_batching.py` 另固化"batch=1 只发生根节点那一次 K=4 批量、
>   模拟循环内零批量调用"。
> - ✅ **batch>1 的近似度实测**（sims=60，12 局面）：batch=8 时 argmax 一致率 41.7%、
>   平均 L1 1.06；**batch=4 时访问分布甚至比串行更集中**（top1 0.334 vs 0.326）。
> - ✅ **速度**：sims=60 时 batch=8 加速 **2.28~2.86×**、batch=16 加速 **3.05~3.65×**
>   （同机重复测量抖动约 ±20%，故给区间不给单点）；sims=120 时 batch=16 加速 **3.80×**。
>   均落在 Amdahl 上限内的合理位置。
> - ⚠️ **batch=16 会让访问分布明显扁平化**（熵 2.37 → 3.10，均匀分布熵为 3.74）
>   ⇒ **建议 batch 取 4~8**，默认仍为 1（回滚位）。
> - 边界已测：sims 非批宽整倍数（13=4+4+4+1）、单合法动作早退、全终局波、
>   网络缺 `predict_batch` 时降级、同种子可复现。
>
> **为什么仍值得做**：batch=8 的 2.86× 直接换算成"同等墙钟下 sims 可提升 ~2.9×"
> （20→57 或 60→170），正是 C1 的 `--sims 60` 乃至更高的算力来源。

> **明确不做（并说明理由）**：不把 NN 移植到 C++。第 4/5 条已证 C++ 侧没有任何 NN 落点，
> 移植等于重写网络+算子，收益/风险比远差于批处理；C++ 的既有收益应通过
> **把 expert 对手留在 C++ 快路径**（B1 提高 expert 占比后正好吃到）来兑现。

### C 段 —— 3~5 轮中等规模闭环验证（用户第 3 项）
| 项 | 内容 | 验收 |
|---|---|---|
| **C1** | `--epochs 5 --games 120~200 --sims 60 --opp-preset diverse_hard`，每轮记录：决胜率、终局原因分布、Value 健康（`accept_streak`）、对手实际占比、门控得分 | 5 轮内**无熔断**、Value 健康不出现单轮断崖、决胜率不为 0 |
| **C2** | `gate --a <候选> --b search2 --seeds 100 --init-set eval_sets/endgame.jsonl` | **两级判据**：**必达** = Wilson 下界 > 0.5 且 SPRT 不接受 H0；**理想** = SPRT 接受 H1（即"拒绝 H0"的强形式） |

### C2 的现实校准 ⚠️

用户写的判据是"Wilson 区间显著分离 + SPRT 拒绝 H0"。**当前实测水平离这条线还很远**：

- 修复后的 `hybrid2` vs `search2` 200 局：得分率 0.5475、Wilson [0.4783, 0.6149]（**区间含 0.5**）、
  SPRT LLR = −1.966 → `continue`（`accept_h0` 与 `accept_h1` 都没到）。
- SPRT 接受 H1（elo1=65）需要**数千局量级**的持续优势，200 局大概率只能给出"非劣"。

⇒ 因此 C2 设两级判据，**避免把"未达标"误读成"闭环失败"**：
闭环成功的必要条件是"训练信号健康 + 非劣不退"，而不是"200 局就显著压倒 search2"。

---

## 3. 执行顺序与依赖

```
A1 ─┬─ A2 ── A3 ──┐
    │             ├── C1 ── C2 ── (长跑准入)
B1 ─┴─ B2 ────────┘
```

- A1 与 B1 都是**小改动**，可立即做；
- A2/A3 与 B2 无依赖，可并行；
- **C1 必须等 A3（Value 健康）与 B 段（算力+对手结构）都完成**；
- C2 之后才谈长期挂机，且仍需补 P4.4 另外两项（**自动熔断**、**断点恢复**）的验证。

---

## 3.5 本轮执行状态（2026-09-18 收口）

| 项 | 状态 | 证据 |
|---|---|---|
| **A1** 热启动按实测 Value 健康度选择 | ✅ 已完成 | `train_rl.py` `select_warmstart_base`；`--base` / `--require-healthy-base` |
| **A2** 两处已定证缺陷 | ✅ **第十七批已修，本轮仅核验** | `pytest tests/test_value_reanchor.py tests/test_s2_fixes.py` → 28 passed |
| **A3** 健康 Value 基座 | ✅ **已达成（2026-09-18 第二轮）** | 根因 = 标签参考系错配（见上）；修 `dataset.py` + 重导出 `datasets/p1_v5`（子力AUC 0.2946→**0.7605**，sha256 可复现）；验收线重建为 0.45 / 0.55 / **AUC 0.70** / 无塌缩；从零训练 **`models/bc_v5.pt`** 实测 **0.4515 / 0.5177 / 0.7190 / 无塌缩 ⇒ 达标**，`--require-healthy-base` 报通过。详见 `docs/CHANGELOG.md` 第二十四批 |
| **B1** 对手结构去近亲繁殖 | ✅ 已完成 | `diverse_hard` preset + **新增** `best_released`/`best_snapshot` 拆分 + 配置偏差(pp) 落盘；`tests/test_p3_warmstart_and_oppmix.py` 4 项汇总单测 |
| **B2** MCTS 波式叶批处理 | ✅ 已完成（验收已按实测修正） | `--mcts-batch-size`（默认 1）；batch=1 **逐位一致 ✓**；sims=60 时 batch=8 加速 **2.28~2.86×** |
| **C1** 3~5 轮中等规模闭环 | ⏸️ **未执行**（须另行授权） | 冒烟 1 轮 `--games 16 --sims 20` 已通过（仅证明**闭环可跑通**）；A3 已解除，但见下方"起点质量"提醒 |

**✅ P3 入口结论（2026-09-18 第二轮更新）：A3 已达成 ⇒ P3 具备起点。**
`--require-healthy-base` 在 `models/bc_v5.pt` 上报**通过**（走真实代码路径实测）。

**⚠️ 第四轮（第二十五批）对上述结论的三条限定 —— 开跑前必读**：

1. **配方层面脆弱**：`bc_v5.pt` 只比线高 **0.0015** 平衡acc；修掉 `train_bc` 的
   非确定性后多种子复测，**5 个 seed 只有 1 个过线**（acc 0.4153~0.4732，均值 0.4453）。
   ⇒ 建议把"基座就绪"改成 **≥3 seed 均值过线**，并把 5-seed 脚本纳入常规。
2. **认输必须关闭**：忠实模拟 `ResignTracker`（value ≤ −0.95 连续 8 回合）显示
   `bc_v5.pt` 触发 13 局、**精度仅 53.8%**（基率 22.5%）⇒ 误判会写错终局、毒化 z 样本。
   第一轮请用 `--no-resign`（新增 `--require-resign-safe` 可做硬门槛，当前无干净基座达标）。
3. **Value 能力是主瓶颈，且差距不是噪声**：17 维显式特征的线性模型可达
   AUC **0.859（test）/0.955（干净子集）**，而网络只有 0.719/0.786 ⇒
   优先做"让 Value 头吃显式标量"（可选架构 `scalar_skip`，注意旧检查点兼容），
   目标 test AUC ≥0.80、平衡acc ≥0.50。

**仍需注意的两项长期挂机前置**（P4.4，不阻塞 P3 短周期）：自动熔断、断点恢复演练。

**本轮新增/改动的测试**：`tests/test_label_color_frame.py`（5 项，标签参考系回归守卫）、
`tests/test_value_reanchor.py::TestValueAcceptance`（+2 项：方向反转必须被拒 / 缺 auc 不得静默放行）、
`tests/test_p3_warmstart_and_oppmix.py`（+3 项，含"`--require-healthy-base` 在干净基座上必须达标"的端到端守卫）；
全量回归 **634 passed / 3 skipped**（另 2 项为受限沙箱下的 multiprocessing 命名管道失败，非代码回归）。

---

## 4. 本轮不做的事（scope 边界）

- 不改 `ai.py` / `search.py` / `dataset.py`（P2 已收尾）；
- 不动 `models/best.pt`（唯一真源发布基线，只有正式晋级门控可覆盖）；
- 不删 `models/` 下任何权重；
- 不加任何中间奖励（项目硬约束）；
- 不启动长时间自训练（须 C 段验收通过后另行决定）。
