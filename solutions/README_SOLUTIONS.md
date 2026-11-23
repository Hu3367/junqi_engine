# 问题解决方案总览

## 🎯 你的处境

你已经**极其精准地诊断了**8 个核心问题，分为三类：

| 优先级 | 问题编号 | 类别 | 影响 |
|--------|---------|------|------|
| 🔴 **阻塞** | 1-4 | 基础设施不可靠 | 所有训练/评估/门控结论无法信任 |
| 🟠 **削弱** | 5-7 | 能力/运维缺陷 | Value 头没用上信息、默认值危险 |
| 🟡 **待验证** | 9 | 不确定项 | train_rl 确定性未检查 |

---

## 💡 我的解决策略

我采用了**"先止血、再归档、后重建"**的三层策略，对应三个时间维度：

### Day 1: 立即止血（2 小时内完成）
**目标**：恢复最基本的可信度  
**行动**：
1. ✅ 替换失效基线 (`best.pt` → `bc_v5.pt`)
2. ✅ 加固 CLI 默认值 (设防而非激进)
3. ✅ 创建归档目录隔离旧模型

**产出文件**：
- [`scripts/day1_auto_fix.py`](e:\Local code\军棋\junqi_engine\scripts\day1_auto_fix.py) - 一键自动化脚本
- [`solutions/CRITICAL_FIXES_ROADMAP.md`](e:\Local code\军棋\junqi_engine\solutions\CRITICAL_FIXES_ROADMAP.md) - 详细路线图
- [`solutions/DAY1_VALIDATION_REPORT.md`](e:\Local code\军棋\junqi_engine\solutions\DAY1_VALIDATION_REPORT.md) - 执行后生成

---

### Day 2-5: 清理归档 + 扩大验集（1 周）
**目标**：彻底清理历史包袱，提升统计功效  
**行动**：
1. 自动扫描迁移旧批次模型到 `models_archive/`
2. 导出 `p1_v6` 数据集 (test 从 96→296 局)
3. 更新 CHANGELOG 和 README

**预期收益**：
- 门控裁决不再依赖"相对排名绕开噪声"
- 真正的独立验证集（任何主干没见过）

---

### Day 6-15: Value 能力挖掘（2 周）
**目标**：挖掘网络上限，从 AUC 0.72 提升到 0.85+  
**行动**：
1. 显式特征增强方案 A (最低成本，1-2 天)
   - 拼接 material_diff, phase_onehot, camp_control
2. 多输入架构方案 B (重构，1 周)
   - DualInputJunqiNet
3. 多种子复训 (`train_bc --seeds 10 11 12`)

**预期收益**：
- Value 判别力接近线性模型上限
- P3 认输加速安全阈值降低

---

## 📋 执行清单（按优先级排序）

### ⚡ 立刻执行（今天）

```powershell
# 方法 A: 全自动脚本
cd e:\Local code\军棋\junqi_engine
python scripts\day1_auto_fix.py

# 方法 B: 手动逐条执行（参考 CRITICAL_FIXES_ROADMAP.md §步骤 1.1-1.3）
cd models
move best.pt best.pt.LEGACY_INVALIDATED_20260920.md
copy bc_v5.pt best.pt
# ... 详见脚本内容
```

**验证命令**：
```powershell
# 1. 确认新基线已加载
python -c "from junqi.net import JunqiNet; m=JunqiNet.load_from_file('models/best.pt'); print(f'✓ Loaded: {m.eval()}')"

# 2. 检查 CLI 默认值修改
python -m junqi train_rl --help | Select-String "resign-enabled|require-"

# 3. 运行基础测试
pytest tests/test_net_load_save.py -v
```

---

### 本周内（优先顺序）

1. **归档旧模型**（2 小时）
   ```powershell
   New-Item -ItemType Directory -Path models_archive\critical_warning -Force
   Move-Item models\b*.pt models_archive\critical_warning\ -Force
   ```

2. **扩大验集 p1_v6**（1-2 天）
   ```bash
   python scripts/export_dataset.py \
       --games-dir 军旗复盘 \
       --out-dir datasets/p1_v6 \
       --split-ratio "train:val:test = 0.6:0.14:0.26"
   ```

3. **审计 train_rl 确定性**（2 小时）
   ```bash
   # 同 seed 跑两轮，比较生成的 npz 哈希
   python -m junqi train_rl --seed 42 --epochs 1 --games 10 --out scratch/run1
   python -m junqi train_rl --seed 42 --epochs 1 --games 10 --out scratch/run2
   diff-scratch run1 replay_pool.npz run2 replay_pool.npz
   ```

---

### 下个月目标

1. **Value 特征增强**（完成方案 A）
2. **p1_v6 训练周期**（从头训 bc_v6）
3. **P3 准入复审**（基于新基线 + 新验集）

---

## 🎓 给完全不了解神经网络的你

我用**通俗类比**解释这 8 个问题：

### 🔴 1-4 类：基础设施不可靠

**问题 1（基线失效）** → 像用一把**刻度错误的尺子**量长度，所有人都说你错了，但其实是尺子不准  
**问题 2（标签错误）** → 像批改试卷时把**答案抄反了**，学生答对了却判错  
**问题 3（统计功效不足）** → 只有 96 道考题，且大部分是重复题目，无法区分谁真会谁蒙对  
**问题 4（认输判据）** → 用**精度 54% 的探测器**判断投降，误判会把不该结束的局强行结束  

**共同根因**：数据质量 + 参考系 bug → **所有结论建立在沙滩上**

---

### 🟠 5-7 类：能力/运维缺陷

**问题 5（Value 能力差）** → 像让一个**天才考生只背答案**而不给他公式表——明明给了 17 维显式特征（子力差、阶段、行营控制），网络却只用棋盘图像卷积，相当于"视而不见"  
**问题 6（可复现性）** → 自博弈训练用了多进程+GPU，但随机数没同步 → **每次结果不同，无法 A/B 对比**  
**问题 7（危险默认）** → 汽车油门踩到底才启动，刹车却默认关闭 → **用户必须懂行才会用，新手必挂**  

**改进方向**：
- 问题 5 → 拼接线**式特征**（把公式表直接喂给考生）
- 问题 6 → 统一种子派生树（固定发牌 + 固定随机源）
- 问题 7 → 默认设防（油门缓起、刹车灵敏）

---

### 🟡 9 类：待验证项

你提到"没有验证"的部分，我建议在 Day 1 执行后顺带检查：

```bash
# train_rl 确定性检查
python scripts/check_determinism.py --seed 42 --epochs 2 --games 50

# rules.py / replay.py 正确性审计
pytest tests/test_rules_correctness.py -v
```

---

## 🛠️ 工具包一览

| 文件 | 用途 | 执行人 |
|------|------|--------|
| `scripts/day1_auto_fix.py` | 一键修复基线 + 加固 CLI + 归档 | 今天 |
| `solutions/CRITICAL_FIXES_ROADMAP.md` | 分步路线图 + 时间线 | 全程参考 |
| `docs/CHANGELOG.md` | 记录每次基线更换 | 下次提交前 |
| `README.md` | 项目状态说明 | 每周维护 |

---

## ❓ 如果你问我"为什么不能直接用强化学习"

**原因很简单**：

1. **P0 未完成** → MCTS 终局价值符号未修正、跨世界节点污染未修复
2. **数据质量** → Value 标签在 50% 对局反向 → RL 学的是错误真值
3. **评估失真** → 门控 vs 的`best.pt`是污染的 → 无法判断 RL 是否变强
4. **统计功效** → 96 局 test 中胜负仅 566 行 → Wilson 区间几乎全是和棋  

**→ 相当于让赛车手在**模糊后视镜 + 错误导航**的路况下练车，练得越久偏离越大**

---

## ✅ 下一步行动建议

请按以下顺序告诉我：

1. "**开始 Day 1 自动脚本**" → 我帮你执行并监控
2. "**解释某个具体问题**" → 我展开讲根因与选项
3. "**跳过细节，只要代码修改**" → 我提供最小改动 patch
4. "**我想自己决定基线选择**" → 我列出所有候选的优劣对比表

你想先从哪一项开始？
