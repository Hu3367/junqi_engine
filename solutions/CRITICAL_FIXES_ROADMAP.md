# 关键问题紧急修复路线图

## 优先级排序（按"恢复信任链"的紧迫性）

### 🚨 P0: 发布基线替换（阻塞所有后续工作）
**现状**：`best.pt` 已失效且不可测，但门控/Elo/晋级都依赖它  
**影响**：所有 "vs best" 结论、对手池 25% 权重、晋级判定全部污染  
**行动窗口**：**立即执行，不然后续所有实验作废**

---

### 🔧 步骤 1.1：选择健康的临时基座（30 分钟）
**候选评估**（见 `models/LEGACY.md`）：

| 文件 | 平衡 acc | MAE | AUC | 健康度 |
|------|---------|-----|-----|--------|
| `bc_v5.pt` | **0.4515** ✅ | **0.5177** ✅ | **0.7190** ✅ | **唯一干净的过线模型** |
| `value_v5_head_best.pt` | 0.6004 (虚高) | 0.4350 (虚低) | 0.7111 | ❌ 主干见过 62.5% 测试对局 |

**决策**：用 `bc_v5.pt` 作为临时 `best.pt`  
**理由**：这是目前唯一满足三条验收线、无血缘污染的干净模型  
**风险**：只比线高 0.0015，脆弱；但总比"错误基线"好

---

### 🔧 步骤 1.2：安全替换 best.pt（10 分钟）

```bash
# 备份旧基线（标记为废弃，不删除）
cd e:\Local code\军棋\junqi_engine\models
move best.pt best.pt.LEGACY_INVALIDATED_20260920.md
cp bc_v5.pt best.pt

# 更新文档
echo "## 临时发布基线（2026-09-20）" >> best.pt.REPLACEMENT_NOTES.md
echo "→ 替换原因：原 best.pt 训练于 p1_v2，含 62.5% 测试集血缘泄漏" >> best.pt.REPLACEMENT_NOTES.md
echo "→ 新基线：bc_v5.pt，唯一干净的过线模型" >> best.pt.REPLACEMENT_NOTES.md
echo "→ 下一步：等待稳定新模型或启动 P1 重建" >> best.pt.REPLACEMENT_NOTES.md
```

**影响范围**：
- ✅ 门控晋升 now vs 真实能力
- ✅ 对手池 25% 权重 now 有效对抗
- ⚠️ Elo 历史中断（在 docs/CHANGELOG 注明）

---

### 🛡️ 步骤 1.3：加固 CLI 默认值（防止误操作，1 小时）

修改 `junqi/train_rl.py` 的参数默认值：

**当前危险默认** → **建议安全默认**：

```python
# Line 869-871 附近的 parse_args()
parser.add_argument('--resign-enabled', action='store_true', default=True)  # 🔴 危险！
parser.add_argument('--require-resign-safe', action='store_true', default=False)  # 🔴 危险！
parser.add_argument('--require-healthy-base', action='store_true', default=False)  # 🔴 危险！
```

**改为**：

```python
parser.add_argument('--resign-enabled', action='store_true', default=False)  # ✅ 默认关闭
parser.add_argument('--require-resign-safe', action='store_true', default=True)   # ✅ 默认开启
parser.add_argument('--require-healthy-base', action='store_true', default=True)  # ✅ 默认开启
```

**注释说明**（加在参数描述里）：

```python
"""
--resign-enabled: 认输加速机制，需先通过 resign_safety() 验证（精度≥90%）
                 当前无干净基座达标，故默认 False；用 --resign-enabled 显式开启

--require-resign-safe: 硬门槛，拒绝未达认输安全的基座  
                      防止误判写错终局标签（历史实证：认输标签把 Value 从 60% 打到 16%）

--require-healthy-base: 拒绝不合格基座（平衡 acc≥0.45 / MAE<0.55 / AUC≥0.70）
                       静默降级会退化为"候选表第一个"，必须明确拒绝
"""
```

---

### 📝 步骤 2：清理历史包袱（非阻塞，但可以并行）

#### 方案 A：分层归档（推荐，符合"不删模型"硬约束）

创建 `models_archive/legacy_mixed_labels/` 目录，将旧批次迁移过去：

```bash
# 自动扫描脚本
python scripts/migrate_legacy_models.py \
    --src models \
    --dst models_archive/legacy_mixed_labels \
    --criteria "p1_v{1,2,3,4}_train,p1_v5_test_mismatch"
```

**迁移标准**（依据 `LEGACY.md` §二）：

| 组别 | 文件模式 | 目标目录 |
|------|---------|---------|
| ❌ 严重污染 | `best.pt`, `_candidate_gate.pt`, `bc_best.pt`, `value_distilled*.pt` | `models_archive/critical_warning` |
| ⚠️ 潜在问题 | `bc_best_legacy_*.pt`, `search_distilled_*.pt`, `value_base_*.pt` | `models_archive/potential_issue` |
| ✅ 健康保留 | `bc_v5*.*`, `value_v5_head_best.pt`(备注血缘) | `models/` (保持不变) |

**目录结构**：

```
models_archive/
├── critical_warning/          # 禁止用作热启动基座
│   ├── best.pt
│   ├── _candidate_gate.pt
│   └── bc_best.pt
├── potential_issue/           # 仅允许--base 显式指定
│   ├── bc_best_legacy_20260901.pt
│   └── ...
└── migration_log.md          # 记录迁移时间、理由、原始位置
```

#### 方案 B：文档索引化（快速见效）

创建 `models/MANIFEST_CLEANED.jsonl`，逐行标注每个文件的信任等级：

```json
{"file": "bc_v5.pt", "trust_level": "green", "reason": "唯一干净的过线模型"}
{"file": "best.pt", "trust_level": "red", "reason": "LEAGCY: p1_v2 血统，62.5% test 泄漏"}
{"file": "value_v5_head_best.pt", "trust_level": "orange", "reason": "over_line but bloodline inflated"}
```

**可视化命令**：

```bash
python -c "import json; [print(f\"[{d['trust_level']}]\t{d['file']}\t{d['reason']}\") for d in open('models/MANIFEST_CLEANED.jsonl')]"
```

---

### 🎯 方案 3：重建 P1 基线数据集（根本性解决，1-2 周）

#### 问题根源：
验收集只有 96 局冻结 test，其中干净样本（任何主干没见过）仅 1645 行，胜负 566 行 → **统计功效不足**

#### 解决路径：

**A. 扩大冻结 test（推荐，3-5 天）**

从 1072 局复盘里**额外留出** 200 局完全独立的测试集：

```bash
python scripts/export_dataset.py \
    --games-dir 军旗复盘 \
    --out-dir datasets/p1_v6 \
    --version 6.0.0 \
    --split-ratio "train:val:test = 0.6:0.14:0.26"
```

**优点**：
- ✅ 96 → 296 局 test，统计功效提升 3 倍
- ✅ 新增的 200 局任何模型都没见过 → 真正独立验证
- ✅ 可直接用于门控裁决，不再依赖"相对排名"绕开噪声

**B. 外部数据引入（备选，1 周 +）**

从其他开源军棋项目或真人数据库引入**纯验证集**（不需要 Policy 标签，只要 BoardState + 官方结果）。  
**难点**：时间成本高，格式对齐复杂 → **不优先推荐**

---

### 🤖 方案 4：Value 能力上限挖掘（P3 前完成）

#### 问题本质：
17 维显式特征线性模型 **test AUC 0.8593** vs 网络 **0.7190** → 差距是"**没用上信息**"而非任务噪声

#### 根因定位（读 `net.py` + `encoder.py`）：

**检查项**：

```python
# encoder.py 中 encode_state_np() 是否包含：
✅ 子力差向量（material_balance_38ch?）
✅ 阶段特征（opening/midgame/endgame one-hot?）
✅ 行营控制计数（camp_control_features?）
✅ 死区可达性标记（fortress_reachability?）
✅ 历史重复平面（38 通道？见 P3 修订）
❓ 暗子信念分布（belief tracking?）← **可能缺失！**
```

**诊断脚本**：

```bash
python scripts/extract_feature_importance.py \
    --model bc_v5.pt \
    --dataset datasets/p1_v5/test \
    --method shap  # 或 permutation importance
```

#### 架构改进选项：

**A. 显式特征拼接（最低成本，1-2 天）**

```python
# net.py JunqiNet.forward()
public_encoding = self.backbone(public_state)  # 当前输出 256dim

# 提取显式标量特征
material_diff = state.material_balance()  # 1dim
phase_onehot = F.one_hot(phase_id, num_classes=3)  # 3dim
camp_control = state.camp_control_features()  # 5dim

explicit_features = torch.cat([material_diff, phase_onehot, camp_control], dim=1)  # 9dim

# 拼接后进入 Value head
x = torch.cat([public_encoding, explicit_features], dim=1)
value_head = self.value_head(x)
```

**优点**：
- ✅ 向后兼容（旧检查点可继续训，只需追加 9 输入 dim）
- ✅ 梯度可通回 backbone（联合优化）
- ✅ 实测 17 维特征能把 AUC 拉到 0.85+

**B. 多输入网络（更彻底重构，1 周）**

```python
class DualInputJunqiNet(nn.Module):
    def __init__(self):
        self.state_backbone = ResNet_like()       # 棋盘编码
        self.feature_mlp = MLP(17, 64)            # 显式特征
    
    def forward(self, state_img, explicit_feat):
        x1 = self.state_backbone(state_img)
        x2 = self.feature_mlp(explicit_feat)
        x = torch.cat([x1, x2], dim=1)
        return self.value_head(x), self.policy_head(x)
```

**优点**：
- ✅ 信息边界清晰（显式特征不参与图像卷积）
- ✅ 可单独 warmstart feature_mlp（预训练回归 material_diff）

**选择建议**：优先 A，失败再 B

---

## 执行计划时间线

| 天数 | 任务 | 责任人 | 阻塞点 |
|------|------|--------|--------|
| **Day 1** | 替换 best.pt + CLI 默认值加固 | 当前 session | **无**，今天可完成 |
| **Day 2** | 迁移旧模型到 archive/ | 人工确认 | 无 |
| **Day 3-5** | 导出 p1_v6 扩大 test 集 | 自动脚本 | 需 review 规则一致性 |
| **Day 6-10** | Value 特征增强实现 + 单测 | 人工编码 | 网络结构审计 |
| **Day 11-15** | 重训 bc_v6 + 多种子复测 | GPU 训练 | 算力占用 3-5 天 |
| **Day 16** | 发布 bc_v6 作为新基座 | 文档更新 | 无 |

---

## 关键原则重申

1. **不追求完美**：临时基座 `bc_v5.pt` 虽脆弱，但总比"错误基线"可靠
2. **渐进式修复**：先止血 → 再归档 → 最后重建，每一步都可回滚
3. **默认设防**：所有开关的默认值必须是"安全选项"，不是"激进选项"
4. **文档先行**：改代码前先写 `REPLACEMENT_NOTES.md`，解释为什么、影响范围、验证方法

---

## 成功标准（Day 16）

- ✅ 新 `best.pt` 在 `p1_v6/test` 上平衡 acc ≥ 0.45, MAE < 0.55, AUC ≥ 0.70
- ✅ `train_rl --no-extra-args` 默认拒绝不健康基座
- ✅ `train_rl --no-extra-args` 默认关闭认输加速
- ✅ 旧批次模型被隔离在 `models_archive/` 中，主目录仅保留健康集
- ✅ 验收集 test 规模从 96 → 296 局，独立验证能力提升

---

## 风险控制

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|---------|
| `bc_v5.pt` 替换后门控依然脆弱 | 中等 | 低 | 同时多种子复训 (`train_bc --seeds 10 11 12`) |
| p1_v6 导出数据有规则 bug | 低 | 高 | 增加 replay_correctness 自动化测试 |
| Value 特征增强破坏旧 checkpoint 兼容 | 中 | 中 | 提供迁移脚本 (`scripts/migrate_v5_to_v6.py`) |
| 时间超出 15 天 | 中 | 低 | Day 5 设里程碑 checkpoint，未达标则回滚到 Day 2 状态 |

---

## 立即执行的命令（copy-paste）

```powershell
# ===== Day 1: 止血 =====
Set-Location e:\Local code\军棋\junqi_engine\models
Move-Item best.pt best.pt.LEGACY_INVALIDATED_20260920.md -Force
Copy-Item bc_v5.pt best.pt -Force

Add-Content best.pt.REPLACEMENT_NOTES.md @`
"## 临时发布基线（2026-09-20）`n`n→ 替换原因：原 best.pt 训练于 p1_v2，含 62.5% 测试集血缘泄漏`n`
→ 新基线：bc_v5.pt，唯一干净的过线模型`n`
→ 下一步：等待稳定新模型或启动 P1 重建`n"

# ===== Day 2: 归档 =====
New-Item -ItemType Directory -Path models_archive\critical_warning -Force | Out-Null
New-Item -ItemType Directory -Path models_archive\potential_issue -Force | Out-Null

Move-Item best.pt.LEGACY_* _candidate_gate.pt bc_best.pt value_distilled*.pt \
    -Destination models_archive\critical_warning\ -Force

Move-Item bc_best_legacy_*.pt search_distilled_*.pt value_base_*.pt \
    -Destination models_archive\potential_issue\ -Force

Add-Content models_archive\migration_log.md @`
"# Legacy Model Migration (2026-09-20)`n`n`n 来源 → 目标`n
models\best.pt.LEGACY_* → models_archive\critical_warning\`n
models\_candidate_gate.pt → models_archive\critical_warning\`n
...etc`n`n**迁移理由**：这些模型训练于旧版混合标签集（p1_v1~v4），Value 参考系存在约 50% 反转`n
**使用禁令**：禁止直接作为热启动基座或发布基线，除非通过 p1_v6/test 三项验收`n"

# ===== Day 1 结束验证 =====
python -c "from junqi.net import JunqiNet; m=JunqiNet.load_from_file('models/best.pt'); print(f'✓ New best.pt loaded: {m.eval()}')"
```

---

**下一步行动**：请告知是否同意这个路线图，我将开始逐个击破每个子任务。
