# 数据集切分泄漏审计

- 生成时间：2026-09-20 08:54:37
- 审计数据集：p1_v5
- canonical test 清单：`datasets/canonical_test.json`
- 可审计数据集：1/1（0 个 ⇒ 判定为**无法判定**，不是「无泄漏」）
- 结论：**✅ 未发现泄漏**（ERROR 0 / WARN 0）

## 一、数据集清单与清单来源

| 数据集 | 版本 | seed | min_plies | 清单来源 | leak_free | train | val | test |
|---|---|---|---|---|---|---|---|---|
| p1_v5 | 5.0.0 | 2026 | 20 | metadata.json.split_files | True | 760 | 95 | 96 |

## 二、单数据集内部切分

| 数据集 | 可审计 | train∩val | train∩test | val∩test | 合格 |
|---|---|---|---|---|---|
| p1_v5 | ✅ | 0 | 0 | 0 | ✅ |

## 三、跨版本切分交集矩阵

矩阵单元 = `A 的行 × B 的列` 的交集局数。

- `ERROR`：`A.train/val × B.test` 非零（或反向）⇒ 测试分数无效；
- `WARN`：仅 `train/val` 之间重叠（模型选择层面不可比）或 test 交集未受冻结保护；
- `legacy-exempt`：命中 ERROR 但已列入历史豁免名单。

## 四、canonical test 守卫

| 数据集 | leak_free | canonical 落入 train/val | test 覆盖 canonical | 结论 |
|---|---|---|---|---|
| p1_v5 | True | 0 | 96 | ok |

## 七、说明

- canonical test 清单 datasets/canonical_test.json: 96 局
- 训练默认数据集 datasets/p1_v5: leak_free=True ✔
