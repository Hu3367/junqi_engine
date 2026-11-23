# junqi_engine 长期记忆 · 索引

> **详情分册在同目录 `MEMORY_DETAILS.md`**（含全部陷阱、行号、工具与实测数字）——需要动手前先读它。
> 流水账见 `.workbuddy/memory/<日期>.md`、`docs/CHANGELOG.md`、`reviews/`。本文件只放**不可违背的告警与入口**。

## 🚨 最高优先级告警（2026-09-18 新增，先看这条）
**Value 验收探针 `p1_v3/test` 已被定证不可靠 ⇒ A3 未达成 ⇒ P3 当前不具备起点，不得开跑。**
- 把探针限制到"p1_v1/p1_v2 全部划分 + p1_v3/train 都没见过"的**干净子集**（1,645 条，
  类别均衡 283/1079/283）后，**全部 25 个候选全部塌回随机**（0.2565~0.3333，随机=0.3333）：
  `candidate_latest` 0.6187→**0.2823**、`best.pt` 0.7348→0.2711、`bc_best` 0.3539→0.2961。
- **对照**：同一干净子集上"纯子力差单特征"（编码器通道 25）AUC = **0.8874** ⇒ 子集完全可预测，
  "全体塌回随机"是真实判别力失败，**不是样本问题**（分阶段均如此，连尾盘 0.31）。
- 更严重：纯特征在各划分上的 **方向** 不自洽 —— p1_v3/train 0.5465 / val 0.5675 /
  p1_v2-train 0.5444 / p1_v2-test 0.5408 全部正常，而 **p1_v3/test 0.2946（反转）**、
  p1_v4/test 同样 0.2946。而 `values`/`val_classes` 映射自洽（class0→+1、class2→−1），
  且 p1_v3/test 与 p1_v2 同状态标签 **98.8% 一致** ⇒ 无法用赋值代码解释。
- ⇒ **结论：修好探针与标签口径前，不要据探针分选 P3 起点。** 工具：
  `scratch/p3_clean_subset_ranking.py`、`p3_definitive_label_direction.py`、`p3_double_unseen_check.py`。
- ⚠️ **未定论的根因方向**：曾假设认输局（`rc=21`）的 `winner` 字段记的是认输方，
  用 `moves_count` 配 `.npz` 局段验证时**匹配率过低**（train 仅 7/760），**结论无效、不作为证据**。
  下一轮需用"逐局重放 + 独立胜者判定"确认。

## ⚠️ 四条硬告警
1. **跨数据集版本评测泄漏（最高优先级）**：同一批 1072 局 `.sav` 反复重导出，同 seed 但列表长度不同 ⇒ 划分全变，旧版 train 覆盖新版 test 约 80%。
   ⇒ **任何"用数据集 B 评模型 A"的数字，若 A 的训练语料与 B.test 重叠一律无效；唯一诚实基线是模型训练期记录的 val 指标。** BC 诚实天花板 ≈ Top-1 **24–25%**（52.90%/74.61%、0.735/0.288 等均已作废）。已修：`split_files` 清单 + `datasets/canonical_test.json`(96 局冻结) + `datasets/p1_v4`(leak_free)。审计工具 `scripts/audit_dataset_leakage.py`。
   **2026-09-18 补**：实测 p1_v3/test 有 **83.3%** 的状态出现在 p1_v2 的任意划分里（状态级哈希），
   远超此前"约 80%"的估计 —— 污染面比原先认为的更广，且**连 p1_v3 内部 train↔test 也有 58/11811 的重合**。
2. **`requires_grad=False` ≠ 冻结**：BatchNorm `running_mean/var` 在 `training=True` 时无条件更新。冻结某头训练时用 `net.eval()` + `net.value_head.train()`，**禁止** `net.train()`。
3. **`seed` 在搜索链路上是死参数**：`ExpertSearchEngine.rng` 与 `ExpertAgent.rng` 全仓只赋值、从不读取 ⇒ 专家搜索完全确定性，别用它论证可复现性。
4. **"改动是否影响引擎"必须 A/B 实测**：读代码推断会得出**相反**结论。工具 `scripts/ab_search_compare.py --ref-commit <旧提交>`。

## 当前卡点（2026-09-18 收尾）
- 🔴 **P3 未准入（A3 未达成）**：见上方最高优先级告警。B1/B2 已完成、A2 是文档滞后（早已修）。
- ✅ **B2 波式叶批处理已落地**（`--mcts-batch-size`，默认 1）：`batch=1` 与改动前**逐位一致 ✓**
  （`scratch/p3_mcts_baseline.py` capture→verify，12 局面）；sims=60 时 batch=8 提速 **2.28~2.86×**；
  ⚠️ batch=16 会让访问分布明显扁平化（熵 2.37→3.10，均匀熵 3.74）⇒ **建议 4~8**。
  原验收"逐位一致 + ≥3×"两条都不成立（数学 + Amdahl 上限 2.04×，NN 前向占 51%），已修正。
- ✅ **B1 补齐**：`best_released`/`best_snapshot` 拆分 + 配置偏差(pp) 落盘（P4.4 未过项）。
  ⚠️ 实现时踩到真 bug：子键与主键同在一个 Counter，用 `sum(values())` 当分母会**重复计入 best**，
  已由 `test_subkeys_do_not_inflate_denominator` 固化（分母只取主键）。
- ✅ **血统甄别新发现**：`models_b3/*`、`models_b3opp/*` 的 `candidate_latest.pt` 探针 0.62/0.61 看似达标，
  但主干+策略头+aux_head 与 `models/best.pt` **51/58 张量逐位相同**（仅 value_head 不同）⇒
  血统链闭环：09-14 从 `value_distilled_v2.pt` 热启动，而当时该文件就是 p1_v2 血统那份
  （`value_distilled_v2_legacy_20260913.pt` 与 `best.pt` **106/106 逐位相同**）。
  ⇒ 已扩入 `WARMSTART_LEGACY_PROBE_INVALID`（7 项）。工具 `scratch/p3_lineage_attribution.py`。
- **P2 ④ 已修复并通过**：`junqi/ai.py:538` 的 `if avoid and a in avoid:` 是**孤例错误**（`avoid` 装 `position_key()` 局面键、`a` 是 `Action` dataclass）⇒ 混合引擎从不规避重复。改为 `position_key(nxt) in avoid` 且限定走子后，重复判和 **24/60=40% → 2/60=3.3%**（对照 expert2 6.7%）。守卫：`test_hybrid_agent_penalizes_repetition_position`（自校准，修复前必红）、审计脚本 `scripts/audit_p2_game_quality.py`。
- **P2 ③ 已用修复后引擎复跑并通过（非劣）**：0.5225 → **0.5475**，Wilson [0.4783,0.6149]，配对检验 p 0.0463 → **0.0002**；SPRT `accept_h0` → `continue` ⇒ **仍不可宣称"显著更强"**。⚠️ 两数是两次独立门控的对照、非两版引擎对杀，差值未经检验。
- **P2 ② 已测但未通过**：决策级全覆盖（3 阶段 × 200 快照 × 2 引擎，`scripts/audit_p2_phase_stability.py`）异常/返回空/非法**全 0** ✅；对局级 `endgame` ✅、`opening` ❌（往复踱步 **2.80×**、龟缩拒翻 **1.84×** 于 expert2）、`midgame` ❌（**仅**因 `--abs-cap 2.0` 标定失当，对照 expert2 也 6.01）。
- 报告：`reviews/P2_ACCEPTANCE_2_AND_GATE_RERUN_2026-09-17.md`（②③）、`reviews/P2_ACCEPTANCE_34_AND_DATA_SPLIT_2026-09-17.md`（④ 修复）、`reviews/BC_ACCEPTANCE_VERDICT_2026-09-17.md`、`reviews/CODE_REVIEW_P2_DISTILL_2026-09-17.md`。

## 入口速查
- 跑任何 Python：`run.bat <子命令>` / venv 在 `E:\Local code\军棋\venv_junqi_engine`（**别用 PATH 上的 python**）。重建 C++：`python scripts/build_cpp.py --clean`（**不要 `pip install -e .`**）。
- 数据集默认 `datasets/p1_v3`（<3.0.0 被 `check_p1_version` 拒载）；门控唯一真源 `junqi/eval_gate.py::run_gate`；Value 标签唯一真源 `dataset.terminal_label_from_meta`。
- ⚠️ `models/value_distilled_v2.pt` 已于 21:56 重建，诚实 val 平衡准确率 **0.3247 < 1/3 随机**，而 `train_rl` 热启动**优先取它** ⇒ 启动 P3 前先改这个选择依据。
- **删文件一律用 Python 文件系统操作，禁止 `git rm`**（曾因 SIGTERM 留下 `.git/index.lock` 导致 96 文件消失）。
