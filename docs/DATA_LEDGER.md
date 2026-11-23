# 数据与判定台账（DATA LEDGER）

> 2026-09-18 彻底瘦身后，本文件是**唯一权威的数据/判定入口说明**。
> 删除过的产物见 `docs/ARTIFACT_LEDGER.md`；被删报告里的决策见 `docs/ARCHIVE_DECISIONS.md`。

---

## 一、来源（不可再生，**永不删除**）

| 项 | 说明 |
|---|---|
| `军旗复盘/*.sav` | 1072 局真人对局原始复盘，**唯一一手数据**（明文格式：99B 头 + 3B/手） |
| `军旗复盘/list.cfg` | 官方终局真值（终局码 / winner / 步数），解码见 `junqi/dataset.py::load_list_cfg_metadata` |

**规则**：任何"清理"都不许碰 `军旗复盘/`。它的体积只有 **0.5 MB**，
但删了就没有任何东西可以重建 —— 所有 `datasets/p1_v*` 都只是它的导出。

## 二、教材（唯一可用版本）

| 项 | 说明 |
|---|---|
| 目录 | `datasets/p1_v5/` |
| 版本 / 口径 | `version=5.0.0`、`label_frame="color"`、`leak_free=True`、`seed=2026`、`min_plies=20` |
| 切分 | train 760 局 / 90645 plies；val 95 局 / 11360；test 96 局 / 11811（= 冻结 canonical 96 局） |
| sha256 | 见 `datasets/p1_v5/metadata.json` 的 `hashes`（train `042ae4d6…` / val `11785645…` / test `e68000ce…`） |

**重建命令（逐位可复现，已验证 sha256 全等）**：

```bash
python -m junqi export_dataset --out-dir datasets/p1_v5 --version 5.0.0 \
       --frozen-test datasets/canonical_test.json
```

**核验命令**：

```bash
python scripts/audit_value_dataset_splits.py            # 三划分材料 AUC 必须 ≥0.6
```

**为什么旧版本被删**：`p1_v1~p1_v4` 的 Value 标签用了错误的参考系
（把 `list.cfg` 的 P1/P2 索引当引擎座位号比较 ⇒ **约一半对局胜负写反**），
在它们上面量出来的任何 Value 指标都是错的。指纹见 `docs/ARTIFACT_LEDGER.md`。

## 三、尺子的分辨率（**必须知道，否则会过度解读**）

| 项 | 数值 | 含义 |
|---|---|---|
| 验收集规模 | 96 局 / 9381 行（Win 2128 / Draw 5144 / Loss 2109） | 平衡acc 的标准误约 **±0.5~1pp** |
| 真正"任何模型都没见过"的子集 | **1645 行**（其中胜负仅 **566 行**） | 跨血缘比较只能用它，噪声更大 |
| 冻结 test 与旧语料的血缘 | 96 局中 **60 局**在 `p1_v2/train` 内（+val 9 +test 16） | ⇒ **`p1_v2` 血统的模型永远拿不到诚实分数** |
| 划分间和棋占比 | train 48.1% / val 44.8% / test 54.8% | ⇒ **阈值不可跨划分套用**（恒 Draw MAE：0.5190 / 0.5517 / 0.4517） |

## 四、判定规则（2026-09-18 起生效）

1. **基座验收**（`--require-healthy-base`，在 `datasets/p1_v5/test` 上）：
   平衡acc ≥ **0.45**、MAE < **0.55**、胜负 AUC ≥ **0.70**、无塌缩。
   参考基线：随机 0.3333；恒 Draw 0.3333 / MAE 0.4517；纯子力差符号规则 acc 0.4276 / AUC 0.7014。
2. **多种子规则（重要）**：单次通过**不算**"基座就绪"，须 **≥3 个 seed 的均值过线**。
   实证：`bc_v5.pt` 单次 0.4515（+0.0015），5 seed 复测只有 1/5 过线（均值 0.4453）。
   工具：`python scratch/p3_seed_robustness.py "models/<模板>{seed}.pt" <out.json>`
3. **认输安全**（`--require-resign-safe`）：忠实模拟 `ResignTracker`，要求触发精度 ≥ **0.90**、
   砍 plies ≤ **15%**、且**必须会触发**。
   ⚠️ 当前**没有任何干净血缘基座达标**（`bc_v5.pt` 触发 13 局、精度 53.8%，真实基率 22.5%）
   ⇒ **P3 第一轮必须 `--no-resign`**。
4. **诚实比较的前提**：任何跨候选比较都必须报告"干净子集"分数
   （`scratch/p3_v5_clean_subset_eval.py`），否则血缘虚高会伪装成能力。

## 五、当前保留的权重（详见 `models/LEGACY.md`）

| 文件 | 角色 |
|---|---|
| **`models/value_v5_scalar.pt`** | **首选基座**（2026-09-18）：p1_v5 主干 + 只训的 17 维标量旁路；test **0.4853 / 0.4831 / AUC 0.8207**、干净子集 AUC 0.9394；**4 seed 全部过线**（均值 0.4971/0.4878/0.8286） |
| `models/seedrun/scalar2027~2029.pt` | 同配方其他种子（回退与多种子证据）；确认无需再评估后可按 ledger→purge 清理 |
| `models/best.pt` | 发布基线；**只当对手用**，其 Value 头已失效（AUC 0.4374） |
| `models/bc_best.pt` | 干净血缘的上一代 BC（策略可用，Value 不达标 0.3833） |
| `models/bc_v5.pt` | 第二十四批的过线基座（0.4515 / 0.5177 / 0.7190），余量仅 +0.0015，多种子 1/5 ⇒ 回退 |
| `models/bc_v5_value.pt` | 同训练、按 Value 选检查点（MAE 超线，回退） |
| `models/value_v5_head_bc_best.pt` | 干净血缘备选（acc 差 0.012 未过线） |
| `models/releases/v1.0_current.pt` | 发布记录（历史留档，Value 同样失效） |

### 复现"首选基座"的两条命令（2026-09-18 第二十六批）

```bash
# ① 策略主干（带标量旁路，按策略 Top-1 选型）
python -m junqi train_bc --train-npz datasets/p1_v5/train.npz \
       --val-npz datasets/p1_v5/val.npz --out models/seedrun/trunk.pt \
       --epochs 15 --batch-size 256 --lr 1e-3 --scalar-skip --select-metric policy_top1
# ② 只训标量旁路（按 AUC 选型 + patience 10）
python -m junqi distill_value --base models/seedrun/trunk.pt --p1-dir datasets/p1_v5 \
       --out models/value_v5_scalar.pt --epochs 40 --lr 1e-2 --scalar-only
# ③ 判定（≥3 seed 均值规则，退出码可做门禁）
python scripts/verify_base_across_seeds.py --template "models/seedrun/scalar{seed}.pt"
```

关键点：`scalar_skip` 必须随检查点落盘（`net.save` / `train_bc._save_checkpoint` /
`train_rl.save_checkpoint` 三处）——漏一处会让旁路在重载时静默丢失。

其余 59 个权重 / 6.3 GB 已删除，指纹见 `docs/ARTIFACT_LEDGER.md`。

## 六、已知的过时引用（未逐处改写，按需修）

彻底瘦身后，以下位置仍会提到已删除的路径；它们是**文档漂移**，不影响运行：

| 位置 | 过时引用 | 正确做法 |
|---|---|---|
| `README.md` 结构树 | `metrics/`、`reports/` | 两目录按需重建（已注明） |
| `docs/CHANGELOG.md` 历史批次 | `reports/*.md`、`reviews/*.md`、`models/pool/*` | 属历史叙述；决策判读看 `docs/ARCHIVE_DECISIONS.md` |
| `docs/QUICK_REFERENCE_V2.0.md`、`docs/01-GettingStarted/*`、`docs/02-Architecture/*` | `models/checkpoints/`、`models/releases/`、`models/pool/` 的目录说明 | 目录结构说明已过期（当前只保留 `releases/`） |
| `docs/03-RulesAndStrategy/JUNQI_CHESS_INTELLECT_V2.md` | `reports/replays_1000_mining_report.md` | 用 `scripts/mine_replays_report.py` 重算 |
| `scripts/archive/README.md`、`tests/utils/README.md` | `reviews/CODE_REVIEW_2026-09-15.md` | 见 `docs/ARCHIVE_DECISIONS.md` §1 |
