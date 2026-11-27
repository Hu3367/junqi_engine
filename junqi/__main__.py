"""命令行入口。

  python -m junqi calc                     局面计算器
  python -m junqi selfplay --games 200     自对弈批量研究
  python -m junqi test                     运行单元测试
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="junqi", description="军棋翻棋推演引擎（不带子命令默认启动 gui）")
    sub = parser.add_subparsers(dest="cmd", required=False)

    sub.add_parser("calc", help="交互式局面计算器")
    sub.add_parser("gui", help="人机对战图形界面")

    lg = sub.add_parser("label_gui", help="启动实战交火打标与核验 GUI 工作台")
    lg.add_argument("--data", default="datasets/distill_tactical_labeled.json",
                    help="待核验打标数据集 JSON 路径")

    rg = sub.add_parser("replay_gui", help="启动对局复盘与决策点评工作台")
    rg.add_argument("--file", "-f", default=None, help="初始载入的复盘文件 (.sav 或 .json)")

    sr = sub.add_parser("summarize_reviews", help="一键全量汇总复盘点评并导出算法改进数据集")
    sr.add_argument("--storage", default="reviews/annotations.json", help="点评数据存储路径")
    sr.add_argument("--out-report", default="reports/review_summary_report.md", help="输出诊断报告路径")
    sr.add_argument("--out-dataset", default="datasets/user_review_labeled.json", help="输出算法改进数据集路径")
    sr.add_argument("--out-test", default="tests/test_user_reviewed_tactics.py", help="输出自动化回归测试代码路径")

    mgb = sub.add_parser("mine_game_blunders", help="自动扫描 games/ 对局分差断崖、反事实深搜归因并导出零泄漏错题库")
    mgb.add_argument("--games-dir", default="games", help="历史对局 JSON 目录")
    mgb.add_argument("--out-json", default="reports/games_blunder_bank.json", help="结构化错题库 JSON 输出路径")
    mgb.add_argument("--out-md", default="reports/games_blunder_attribution.md", help="Markdown 归因诊断报告路径")
    mgb.add_argument("--out-dataset", default="datasets/blunder_bank_62ch", help="导出的 62ch 教师打标错题集目录")
    mgb.add_argument("--model", default=None, help="待审计神经网络模型路径（默认自动选用最新 V3 模型）")
    mgb.add_argument("--max-candidates", type=int, default=360, help="进入 C++ 深搜验真的最高可疑局面数（0=全量）")
    mgb.add_argument("--regret-threshold", type=float, default=18.0, help="判定战术后悔恶手的分差阈值")
    mgb.add_argument("--depth", type=int, default=3, help="C++ 教师基础搜索深度")
    mgb.add_argument("--endgame-max-depth", type=int, default=7, help="少暗子/零暗子残局自适应加深上限")
    mgb.add_argument("--time-limit-ms", type=int, default=450, help="单局面教师搜索预算（毫秒）")
    mgb.add_argument("--workers", type=int, default=0, help="并行进程数（0=自动）")
    mgb.add_argument("--seed", type=int, default=2026, help="随机种子")
    mgb.add_argument("--merge-anchor", default=None, help="可选：与指定蒸馏基座目录融合生成防遗忘 80/20 微调集")
    mgb.add_argument("--merged-out", default="datasets/p2_anchored_blunder_62ch", help="融合后的防遗忘微调集输出目录")
    mgb.add_argument("--blunder-ratio", type=float, default=0.20, help="融合微调集中错题样本占比（默认 0.20）")

    sp = sub.add_parser("selfplay", help="自对弈批量研究")
    sp.add_argument("--games", type=int, default=100, help="每组对局数")
    sp.add_argument("--a", default="greedy", help="先手策略: random/greedy/search2/search3")
    sp.add_argument("--b", default="random", help="后手策略")
    sp.add_argument("--workers", type=int, default=1, help="并行进程数")
    sp.add_argument("--seed", type=int, default=0, help="随机种子基数")
    sp.add_argument("--max-plies", type=int, default=None,
                    help="和棋手数上限（默认=引擎默认，APK 规则 1000）")
    sp.add_argument("--out", default="reports", help="报告输出目录")
    sp.add_argument("--no-swap", action="store_true", help="不跑先后手互换组")

    sp.add_argument("--eval-set", default=None, help="从 jsonl 评测集文件加载起始局面")
    sp.add_parser_model_a = sp.add_argument("--model-a", default=None, help="策略A模型权重文件路径")
    sp.add_parser_model_b = sp.add_argument("--model-b", default=None, help="策略B模型权重文件路径")

    tp = sub.add_parser("tune", help="估值权重调优（镜像自对弈爬山）")
    tp.add_argument("--rounds", type=int, default=2, help="爬山轮数")
    tp.add_argument("--candidates", type=int, default=6, help="每轮候选权重数")
    tp.add_argument("--games", type=int, default=40, help="每候选对局数（镜像）")
    tp.add_argument("--workers", type=int, default=1, help="并行进程数")
    tp.add_argument("--spec", default="greedy", help="对局策略: greedy/search2")
    tp.add_argument("--margin", type=float, default=0.06, help="显著改进阈值")
    tp.add_argument("--seed", type=int, default=0, help="随机种子")
    tp.add_argument("--max-plies", type=int, default=None,
                    help="和棋手数上限（默认=引擎默认 1000）")
    tp.add_argument("--out", default="reports/tune.json", help="结果输出 JSON")

    tr = sub.add_parser("train_rl", help="深度强化学习自对弈训练")
    tr.add_argument("--epochs", type=int, default=5, help="训练轮数")
    tr.add_argument("--games", type=int, default=40, help="每轮自对弈局数")
    tr.add_argument("--sims", type=int, default=60, help="MCTS 每手模拟次数")
    tr.add_argument("--eval-games", type=int, default=32,
                    help="门控评测：每阶段每方向局数（S1 起默认 32；正式晋级建议 ≥200）")
    tr.add_argument("--ref-games", type=int, default=6,
                    help="vs search2 参考对抗：每阶段局数（S1 起为晋升硬条件，0=关闭）")
    tr.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="并发 Worker 进程数")
    tr.add_argument("--curriculum-prob", type=float, default=0.3, help="残局课程采样概率")
    tr.add_argument("--midgame-prob", type=float, default=0.1,
                    help="S2：中盘评测集起始局面注入概率（开局多样性）")
    tr.add_argument("--micro-prob", type=float, default=0.0,
                    help="原生 12×5 四大微战区快战采样概率（如 0.50，单局 30~50 手高密度终局信号）")
    tr.add_argument("--batch-size", type=int, default=128, help="批处理大小")
    tr.add_argument("--lr", type=float, default=1e-4,
                    help="学习率（P3 修订 2026-09-14，等于 train_rl.DEFAULT_LR：受控实验证实 "
                         "1e-3 微调一轮即把 Value 平衡准确率 0.763→0.567 且策略学得更差）")
    tr.add_argument("--seed", type=int, default=42, help="随机种子")
    tr.add_argument("--out-dir", type=str, default="models", help="模型输出目录")
    tr.add_argument("--device", type=str, default=None, help="计算设备 (cuda/cpu)")
    tr.add_argument("--fresh", action="store_true", help="忽略已有检查点，从头训练")
    tr.add_argument("--no-reanchor", action="store_true",
                    help="P3 修订回滚开关：关闭每轮 Value 重锚（此时仅低学习率起作用）")
    tr.add_argument("--anchor-p1-ratio", type=float, default=0.30,
                    help="重锚数据集中 p1_v5 官方客观标签占比（默认 0.30）")
    tr.add_argument("--pool-weights", type=str, default="fixed",
                    choices=("fixed", "adaptive"),
                    help="Policy 分桶权重：fixed=已验证基线；adaptive=√桶容量（修复池失衡）")
    tr.add_argument("--lr-schedule", type=str, default="constant",
                    choices=("constant", "cosine"),
                    help="学习率调度：constant=已验证基线；cosine=余弦衰减到 base/5（1e-4→2e-5）")
    tr.add_argument("--opp-preset", type=str, default="baseline",
                    choices=("baseline", "diverse", "diverse_hard"),
                    help="对手配比预置：baseline=mirror .5/expert .1（已验证基线）；"
                         "diverse=mirror .3/expert .2（批次 3 对手结构）；"
                         "diverse_hard=mirror .2/expert .3（去近亲繁殖强化版，2026-09-18）")
    tr.add_argument("--inloop-gate-promote", action="store_true",
                    help="回滚开关：恢复轮内 n=16 门控晋升判定（默认降级为只记录，"
                         "晋升改由正式 SPRT 门控裁定）")
    tr.add_argument("--buffer-save-every", type=int, default=5,
                    help="经验池落盘频率（实测约 2~3.8GB/份）：每 N 轮写一次，"
                         "最后一轮恒写入；0=仅最后一轮；-1=从不写（冒烟/验证跑，"
                         "断点续训会丢历史样本）；1=每轮写（旧行为）")
    tr.add_argument("--no-resign", action="store_true",
                    help="2026-09-13 回滚开关：关闭自博弈认输（Value 重校准模式）")
    tr.add_argument("--rebase-baseline", action="store_true",
                    help="S0：用 bc_best.pt 重建发布基线（旧 best 备份），并清空候选进度")
    tr.add_argument("--base", type=str, default=None,
                    help="显式指定热启动基座权重路径（跳过 Value 健康度探测）。"
                         "不指定时按实测 Value 健康度在候选表中自动选择")
    tr.add_argument("--require-healthy-base", action="store_true",
                    help="硬门槛：无基座通过 Value 验收（平衡acc≥0.45、MAE<0.55、无塌缩）"
                         "时直接报错，而不是退化为'准确率最高的那个'")
    tr.add_argument("--mcts-batch-size", type=int, default=1,
                    help="MCTS 波式叶子批宽（P3/B2，2026-09-18）：1=串行（默认，"
                         "与改动前逐位等价）；>1 把同一波的 N 个叶子合成一次 "
                         "predict_batch 前向，实测 sims=60 时 batch=8 提速约 2.9×。"
                         "⚠️ batch>1 是近似（PUCT 选择顺序改变）：实测 batch=16 会让"
                         "访问分布明显扁平化（熵 2.37→3.10），建议 4~8。"
                         "回滚：--mcts-batch-size 1")
    tr.add_argument("--no-gpu-selfplay", action="store_true",
                    help="回滚开关：关闭主进程单卡集中推理队列，退回 CPU 子进程独立推理")
    tr.add_argument("--policy-kl-weight", type=float, default=0.20,
                    help="P3 策略信任域护栏权重（默认 0.20）：向热启动基座施加 KL 正则，防初期低访问噪声冲刷蒸馏战术")
    tr.add_argument("--gate-sims", type=int, default=None,
                    help="轮内记录门控的 MCTS 模拟次数（默认跟随 --sims；可设如 48 以省出算力给高模拟自博弈）")
    tr.add_argument("--no-circuit-breaker", action="store_true",
                    help="P4.4 回滚开关：关闭训练主循环自动熔断保护（默认开启自动监控暂停与故障现场保存）")
    tr.add_argument("--contempt", type=float, default=0.0,
                    help="KataGo 动态和棋蔑视系数（如 0.28）：在自博弈 PUCT 搜索中扣减和棋效用，根治劣势消极踱步拖和（不改终局客观标签）")
    tr.add_argument("--focal-sims", type=int, default=0,
                    help="KataGo 焦点深算模拟数（如 800；>sims 且配合 --focal-prob>0 时启用 Playout Cap Randomization）")
    tr.add_argument("--focal-prob", type=float, default=0.0,
                    help="焦点深算触发基础概率（如 0.25，高张力局面自动翻倍，仅深算步写入 Policy 训练池）")
    tr.add_argument("--draw-policy-max-quiet", type=int, default=20,
                    help="和棋局 Policy 样本最大允许 quiet 步数（默认 20；0=退回旧版 60；Value 池仍严格保留客观 0.0）")
    tr.add_argument("--asym-prob", type=float, default=0.0,
                    help="不对称破和算力采样概率（默认 0.0；建议 0.25：主训练侧高模拟+高 Contempt 破阵，仅采集 Policy 不污染 Value）")
    tr.add_argument("--no-early-dead-draw", action="store_true",
                    help="回滚开关：关闭自博弈严格结构真死和（is_dead_draw）提前终止")

    dv = sub.add_parser("distill_value", help="S2: 专家价值蒸馏预热（仅训练价值头）")
    dv.add_argument("--base", default="models/bc_best.pt", help="基座模型路径")
    dv.add_argument("--out", default="models/value_distilled.pt", help="输出权重路径")
    dv.add_argument("--data", default="datasets/distill_tactical_labeled.json",
                    help="预打标数据集 JSON 路径（若存在则优先加载）")
    dv.add_argument("--p1-dir", default=None,
                    help="P1: 使用 export_dataset 导出的 npz 数据集目录"
                         "（官方 list.cfg 真实终局标签，优先级高于 --data）")
    dv.add_argument("--samples", type=int, default=None, help="蒸馏局面数（默认使用全部数据或1200）")
    dv.add_argument("--epochs", type=int, default=8, help="训练轮数")
    dv.add_argument("--batch-size", type=int, default=128, help="批大小")
    dv.add_argument("--lr", type=float, default=5e-4, help="学习率")
    dv.add_argument("--val-ratio", type=float, default=0.15, help="验证集占比")
    dv.add_argument("--seed", type=int, default=2026, help="随机种子")
    dv.add_argument("--depth", type=int, default=3, help="专家搜索深度")
    dv.add_argument("--time-limit-ms", type=int, default=300, help="专家搜索单步时间预算（毫秒）")
    dv.add_argument("--workers", type=int, default=0, help="专家打标并行进程数 (0=单进程/自动)")
    dv.add_argument("--sync-pool", action="store_true", help="蒸馏成功后同步更新对手池权重 models/pool/value_distilled.pt")
    dv.add_argument("--scalar-only", action="store_true",
                    help="只训**显式标量旁路**（需基座带 --scalar-skip 旁路）："
                         "实测 test AUC 0.8145 / 干净子集 0.9132，远高于与 value_head 合训")
    dv.add_argument("--device", default=None, help="计算设备")

    g = sub.add_parser("gate", help="P0: 统计严谨的模型晋级评测门控（配对同牌/座位互换/Wilson+SPRT）")
    g.add_argument("--a", default="hybrid2", help="候选策略 (random/greedy/search2/expert2/hybrid2/nn)")
    g.add_argument("--b", default="expert2", help="基准策略")
    g.add_argument("--seeds", type=int, default=100,
                   help="配对种子数（每种子先后手各一局；正式晋级建议 >=100 组即 200 局）")
    g.add_argument("--seed-base", type=int, default=2026, help="种子基数")
    g.add_argument("--workers", type=int, default=1, help="并行进程数")
    g.add_argument("--max-plies", type=int, default=None, help="和棋手数上限（默认引擎规则 1000）")
    g.add_argument("--model-a", default=None, help="候选策略模型权重路径")
    g.add_argument("--model-b", default=None, help="基准策略模型权重路径")
    g.add_argument("--elo0", type=float, default=0.0, help="SPRT H0 Elo 差")
    g.add_argument("--elo1", type=float, default=65.0, help="SPRT H1 Elo 差")
    g.add_argument("--out", default="reports", help="报告输出目录")
    g.add_argument("--out-name", default=None,
                   help="报告文件名（不含扩展名）。默认由 spec 名派生，同名会互相覆盖")
    g.add_argument("--init-set", default=None,
                   help="起始局面 jsonl（如 eval_sets/midgame.jsonl）。给定后每个种子"
                        "从该集合按位取一个局面（**配对同牌**），用于避免对称开局"
                        "全部拖成循环判和导致门控无分辨力。文件行数不足时循环取用")
    g.add_argument("--promote-to-best", action="store_true",
                   help="正式晋级协议：门控判定 promote=True 时把 --model-a 写入 models/best.pt"
                        "（旧模型自动带时间戳备份）；未通过则不改动 best.pt")
    g.add_argument("--device", default="cpu",
                   help="门控推理设备（cpu 或 cuda；cuda 自动启用单卡集中微批推理服务加速）")

    ds = sub.add_parser("distill_search", help="P2: 搜索蒸馏（QSearch 教师软分布 -> Policy 头）")
    ds.add_argument("--base", default="models/bc_best.pt", help="基座模型路径")
    ds.add_argument("--out", default="models/search_distilled.pt", help="输出权重路径")
    ds.add_argument("--states", type=int, default=1200, help="蒸馏局面数")
    ds.add_argument("--eval-sets", nargs="*", default=None, help="附加固定评测集 jsonl")
    ds.add_argument("--epochs", type=int, default=6, help="训练轮数")
    ds.add_argument("--batch-size", type=int, default=128, help="批大小")
    ds.add_argument("--lr", type=float, default=3e-4, help="学习率")
    ds.add_argument("--depth", type=int, default=3, help="教师搜索深度")
    ds.add_argument("--time-limit-ms", type=int, default=300, help="教师单步时间预算（毫秒）")
    ds.add_argument("--temperature", type=float, default=120.0, help="教师软分布温度")
    ds.add_argument("--seed", type=int, default=2026, help="随机种子")
    ds.add_argument("--workers", type=int, default=0, help="教师打标并行进程数 (0=单进程)")
    ds.add_argument("--anchor-weight", type=float, default=0.0,
                    help="人类策略锚点权重 β（0=旧行为）。损失 = CE(教师软分布) "
                         "+ β·CE(基座软分布)，防止蒸馏把 BC 策略整体覆盖")
    ds.add_argument("--tac-min-spread", type=float, default=0.0,
                    help="教师置信度过滤阈值：根分值 max−median 低于此值的局面不参与训练（0=不过滤）。教师没意见时学不到东西，只会把策略推向均匀分布")
    ds.add_argument("--device", default=None, help="计算设备")

    lt = sub.add_parser("label_teacher",
                        help="P2: 从 p1_v5 提取去重公共局面并用 C++ 专家教师多进程精确打标落盘 (.npz)")
    lt.add_argument("--out-dir", default="datasets/p2_teacher_v1", help="输出教师数据集目录")
    lt.add_argument("--p1-dir", default="datasets/p1_v5", help="源 p1 数据集目录（需含 split_files）")
    lt.add_argument("--sav-dir", default=None, help=".sav 复盘目录（默认自动定位 军旗复盘）")
    lt.add_argument("--train-states", type=int, default=15000, help="训练集抽样去重局面数")
    lt.add_argument("--val-states", type=int, default=2000, help="验证集抽样去重局面数")
    lt.add_argument("--depth", type=int, default=4, help="C++ 专家教师最大搜索深度")
    lt.add_argument("--endgame-max-depth", type=int, default=8,
                    help="少暗子/零暗子残局自动加深搜索深度上限（默认 8，近似残局真值库）")
    lt.add_argument("--micro-ratio", type=float, default=0.0,
                    help="混合注入原生 12×5 四大微战区局面占比（0.0~0.95，如 0.50）")
    lt.add_argument("--time-limit-ms", type=int, default=400, help="教师单步时间预算（毫秒）")
    lt.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 4)),
                    help="多进程并行打标进程数")
    lt.add_argument("--seed", type=int, default=2026, help="随机种子")
    lt.add_argument("--max-games", type=int, default=None, help="限制最多读取局数（冒烟调试用）")
    lt.add_argument("--in-channels", type=int, default=38, help="编码输入通道数（38=标准，62=V3 记牌扩展）")

    dd = sub.add_parser("distill_dual",
                        help="P2: 基于离线教师数据集执行方案 B 温度校准的 Policy-Value 双头协同蒸馏")
    dd.add_argument("--teacher-dir", default="datasets/p2_teacher_v1", help="离线教师打标数据集目录")
    dd.add_argument("--p1-dir", default="datasets/p1_v5", help="官方终局验证集所在 p1 目录")
    dd.add_argument("--base", default="models/value_v5_scalar.pt", help="热启动干净基座权重路径")
    dd.add_argument("--out", default="models/dual_distill_v1.pt", help="输出候选模型路径（严禁写 best.pt）")
    dd.add_argument("--epochs", type=int, default=16, help="训练轮数")
    dd.add_argument("--batch-size", type=int, default=256, help="批大小")
    dd.add_argument("--backbone-lr", type=float, default=1e-4, help="ResNet 主干学习率")
    dd.add_argument("--policy-lr", type=float, default=3e-4, help="Policy 头学习率")
    dd.add_argument("--value-lr", type=float, default=1e-4, help="空间 Value 头学习率")
    dd.add_argument("--scalar-lr", type=float, default=1e-5, help="17 维标量旁路微调学习率")
    dd.add_argument("--temperature", type=float, default=20.0, help="方案 B 教师软分布温度（默认 20.0）")
    dd.add_argument("--tac-min-spread", type=float, default=12.0, help="战术展布阈值 max-median（默认 12.0）")
    dd.add_argument("--human-blend", type=float, default=0.20, help="非败着人类动作融合比例")
    dd.add_argument("--anchor-weight", type=float, default=0.15, help="基座策略 KL 信任域权重")
    dd.add_argument("--value-weight", type=float, default=0.60, help="Value 联合损失权重")
    dd.add_argument("--teacher-val-blend", type=float, default=0.35, help="Value 监督中教师战术分融合权重")
    dd.add_argument("--patience", type=int, default=5, help="早停耐心轮数")
    dd.add_argument("--seed", type=int, default=2026, help="随机种子")
    dd.add_argument("--device", default=None, help="计算设备 (cuda/cpu)")
    dd.add_argument("--in-channels", type=int, default=None, help="学生模型输入通道数（默认跟教师 npz 自动对齐，如 62）")
    dd.add_argument("--blocks", type=int, default=None, help="学生模型 ResNet 残差块数（如 12）")
    dd.add_argument("--channels", type=int, default=None, help="学生模型隐藏通道数（如 128）")

    sub.add_parser("test", help="运行单元测试")

    an = sub.add_parser("analyze", help="分析人机对战记录（games/*.json）")
    an.add_argument("--dir", default="games")
    an.add_argument("--out", default="reports/human_analysis.md")

    rp = sub.add_parser("replay", help="解码并回放 App .sav 复盘文件")
    rp.add_argument("path", help=".sav 文件或包含 .sav 的目录")
    rp.add_argument("--no-check", action="store_true", help="跳过逐步合法性校验")
    rp.add_argument("--out", default="reports/replay_report.md", help="报告输出路径")

    fw = sub.add_parser("fit", help="从复盘数据行为克隆拟合估值权重")
    fw.add_argument("path", help=".sav 文件或包含 .sav 的目录")
    fw.add_argument("--points-per-game", type=int, default=20, help="每局采样决策点数")
    fw.add_argument("--max-cands", type=int, default=24, help="每决策点最多候选动作数")
    fw.add_argument("--epochs", type=int, default=60, help="训练轮数")
    fw.add_argument("--lr", type=float, default=0.5, help="学习率")
    fw.add_argument("--seed", type=int, default=0, help="随机种子")
    fw.add_argument("--out", default="reports/fit_weights.json", help="拟合权重输出")
    fw.add_argument("--verify", type=int, default=0, help="验证镜像对局数（0=跳过）")
    fw.add_argument("--workers", type=int, default=8, help="验证对局并行进程数")

    from .dataset import DEFAULT_P1_DIR, FROZEN_TEST_MANIFEST

    ed = sub.add_parser("export_dataset", help="P1: 从复盘数据导出标准行为克隆数据集")
    default_sav = "军旗复盘" if os.path.exists("军旗复盘") else "../军旗复盘"
    ed.add_argument("--sav-dir", default=default_sav, help=".sav 复盘文件目录")
    ed.add_argument("--out-dir", default=DEFAULT_P1_DIR, help="输出 npz 目录")
    ed.add_argument("--seed", type=int, default=2026, help="随机种子")
    ed.add_argument("--version", default="3.0.0",
                    help="数据集版本号（低于 3.0.0 的数据集会被训练侧拒绝加载）")
    ed.add_argument("--min-plies", type=int, default=20,
                    help="短步数弃赛局过滤阈值（默认 20，改动会改变有效局集合）")
    ed.add_argument("--frozen-test", default=FROZEN_TEST_MANIFEST,
                    help="冻结 test 清单 JSON（默认 datasets/canonical_test.json；"
                         "none = 不启用冻结排除，leak_free 记为 False）")
    ed.add_argument("--legacy-reconstruct", nargs="*", default=None,
                    help="一次性迁移：反推这些历史数据集目录（如 datasets/p1_v3）的切分清单，"
                         "仅在局数/plies 逐项吻合时写入其 split_files.json")
    ed.add_argument("--no-write-npz", action="store_true",
                    help="只统计/反推清单，不写 npz 与 metadata（用于迁移与口径核对）")

    evd = sub.add_parser("eval_dataset", help="P1: 评估数据集上的 Policy 基准与分阶段覆盖率")
    evd.add_argument("--dataset", default=f"{DEFAULT_P1_DIR}/val.npz",
                    help="npz 数据集文件路径")
    evd.add_argument("--samples", type=int, default=1000, help="评估样本量")

    tbc = sub.add_parser("train_bc", help="P2: 训练复盘行为克隆神经网络 (BC)")
    tbc.add_argument("--train-npz", default=f"{DEFAULT_P1_DIR}/train.npz", help="训练集 npz")
    tbc.add_argument("--val-npz", default=f"{DEFAULT_P1_DIR}/val.npz", help="验证集 npz")
    tbc.add_argument("--out", default="models/bc_best.pt", help="输出权重路径")
    tbc.add_argument("--epochs", type=int, default=15, help="训练轮数")
    tbc.add_argument("--batch-size", type=int, default=256, help="批大小")
    tbc.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    tbc.add_argument("--value-weight", type=float, default=0.5,
                     help="Value 损失权重（提高可让主干/头更偏价值；P3 入口判据是 Value 健康度）")
    tbc.add_argument("--blocks", type=int, default=6, help="ResNet 块数")
    tbc.add_argument("--channels", type=int, default=128, help="隐藏通道数")
    tbc.add_argument("--device", default=None, help="设备")
    tbc.add_argument("--seed", type=int, default=2026, help="随机种子")
    tbc.add_argument("--scalar-skip", action="store_true",
                     help="启用显式标量旁路（17 维公共信息标量直连 Value 头）")
    tbc.add_argument("--select-metric", default="policy_top1",
                     choices=("policy_top1", "value_balacc", "value_accept"),
                     help="检查点选择依据：policy_top1（默认）、value_balacc，"
                          "或 value_accept（acc 优先、MAE 并列打破）")

    bm = sub.add_parser("benchmark", help="P3.2: 运行固定残局靶场评测与多维指标看板输出")
    bm.add_argument("--model", default="models/bc_best.pt", help="待评测模型路径")
    bm.add_argument("--device", default="cpu", help="计算设备")
    bm.add_argument("--out-dir", default="metrics", help="看板输出目录")

    ebc = sub.add_parser("eval_bc", help="P2: 在独立测试集上评测 BC 模型")
    ebc.add_argument("--model", default="models/bc_best.pt", help="模型路径")
    ebc.add_argument("--test-npz", default=f"{DEFAULT_P1_DIR}/test.npz", help="测试集 npz")
    ebc.add_argument("--out", default="reports/p2_bc_report.md", help="输出 Markdown 报告路径")

    args = parser.parse_args(argv)
    if args.cmd is None:
        args.cmd = "gui"

    if args.cmd == "calc":
        from .calculator import Calculator
        Calculator().loop()
    elif args.cmd == "gui":
        from .gui import main as run_gui
        run_gui()
    elif args.cmd == "label_gui":
        from .label_gui import main as run_label_gui
        run_label_gui(["--data", args.data])
    elif args.cmd == "selfplay":
        from .selfplay import run_selfplay
        result = run_selfplay(args.a, args.b, args.games, workers=args.workers,
                              base_seed=args.seed, out_dir=args.out,
                              max_plies=args.max_plies, also_swap=not args.no_swap,
                              model_path_a=args.model_a, model_path_b=args.model_b,
                              eval_set=args.eval_set)
        print(result["report_text"])
        print(f"\n明细 CSV: {result['csv']}\n报告: {result['report']}")
    elif args.cmd == "tune":
        from .tune import tune
        tune(rounds=args.rounds, candidates=args.candidates, games=args.games,
             workers=args.workers, spec=args.spec, margin=args.margin,
             seed=args.seed, out=args.out, max_plies=args.max_plies)
    elif args.cmd == "train_rl":
        from .train_rl import run_training
        run_training(epochs=args.epochs, games_per_epoch=args.games,
                     sims=args.sims, eval_games=args.eval_games,
                     ref_games=args.ref_games,
                     workers=args.workers, curriculum_prob=args.curriculum_prob,
                     midgame_prob=args.midgame_prob,
                     batch_size=args.batch_size, lr=args.lr,
                     seed=args.seed, out_dir=args.out_dir, device=args.device,
                     fresh=args.fresh, rebase_baseline=args.rebase_baseline,
                     resign_enabled=not args.no_resign,
                     reanchor_enabled=not args.no_reanchor,
                     anchor_p1_ratio=args.anchor_p1_ratio,
                     pool_weights=args.pool_weights,
                     opp_preset=args.opp_preset,
                     inloop_gate_promote=args.inloop_gate_promote,
                     lr_schedule=args.lr_schedule,
                     buffer_save_every=args.buffer_save_every,
                     base=args.base,
                     require_healthy_base=args.require_healthy_base,
                     mcts_batch_size=args.mcts_batch_size,
                     gpu_selfplay=not args.no_gpu_selfplay,
                     policy_kl_weight=args.policy_kl_weight,
                     gate_sims=args.gate_sims,
                     circuit_breaker=not args.no_circuit_breaker,
                     contempt=args.contempt,
                     focal_sims=args.focal_sims,
                     focal_prob=args.focal_prob,
                     micro_prob=args.micro_prob,
                     draw_policy_max_quiet=args.draw_policy_max_quiet,
                     asym_prob=args.asym_prob,
                     early_dead_draw=not args.no_early_dead_draw)
    elif args.cmd == "distill_value":
        if getattr(args, "p1_dir", None):
            from .train_value_distill import train_value_from_p1_dataset
            train_value_from_p1_dataset(p1_dir=args.p1_dir, base_model=args.base,
                                        out_path=args.out, epochs=args.epochs,
                                        batch_size=args.batch_size, lr=args.lr,
                                        seed=args.seed, device=args.device,
                                        scalar_only=args.scalar_only)
        else:
            from .train_value_distill import train_value_distill
            train_value_distill(base_model=args.base, out_path=args.out,
                                data_path=getattr(args, "data", None),
                                n_samples=args.samples, epochs=args.epochs,
                                batch_size=args.batch_size, lr=args.lr,
                                val_ratio=args.val_ratio, seed=args.seed,
                                depth=args.depth, time_limit_ms=args.time_limit_ms,
                                workers=args.workers, device=args.device,
                                sync_pool=args.sync_pool)
    elif args.cmd == "gate":
        from .eval_gate import format_gate_report, run_gate
        seeds = list(range(args.seed_base, args.seed_base + args.seeds))
        init_states = None
        if args.init_set:
            with open(args.init_set, "r", encoding="utf-8") as f:
                pool = [ln.strip() for ln in f if ln.strip()]
            if not pool:
                raise SystemExit(f"--init-set 文件为空: {args.init_set}")
            # 必须与 seeds 等长（run_gate 强制一一对应）；不足则循环取用
            init_states = [pool[i % len(pool)] for i in range(len(seeds))]
            print(f"[gate] 使用起始局面集 {args.init_set}（{len(pool)} 个局面，"
                  f"按位取 {len(init_states)} 个，配对同牌）")
        rep = run_gate(args.a, args.b, seeds=seeds, workers=args.workers,
                       max_plies=args.max_plies, model_a=args.model_a,
                       model_b=args.model_b, elo0=args.elo0, elo1=args.elo1,
                       out_dir=args.out, out_name=args.out_name,
                       init_states=init_states, device=args.device)
        print(format_gate_report(rep))
        json_name = args.out_name or f"gate_{args.a}_vs_{args.b}"
        print(f"JSON 已保存: {os.path.join(args.out, json_name + '.json')}")
        if args.promote_to_best:
            from .eval_gate import promote_candidate
            _changed, _msg = promote_candidate(rep, args.model_a)
            print(_msg)
    elif args.cmd == "distill_search":
        from .train_search_distill import train_search_distill
        train_search_distill(base_model=args.base, out_path=args.out,
                             n_states=args.states, eval_sets=args.eval_sets,
                             epochs=args.epochs, batch_size=args.batch_size,
                             lr=args.lr, depth=args.depth,
                             time_limit_ms=args.time_limit_ms,
                             temperature=args.temperature, seed=args.seed,
                             workers=args.workers, device=args.device,
                             anchor_weight=args.anchor_weight,
                             tac_min_spread=args.tac_min_spread)
    elif args.cmd == "label_teacher":
        from .p2_dual_distill import build_teacher_dataset
        build_teacher_dataset(
            out_dir=args.out_dir, p1_dir=args.p1_dir, sav_dir=args.sav_dir,
            train_states=args.train_states, val_states=args.val_states,
            depth=args.depth, endgame_max_depth=args.endgame_max_depth,
            micro_ratio=args.micro_ratio, time_limit_ms=args.time_limit_ms,
            workers=args.workers, seed=args.seed, max_games=args.max_games,
            in_channels=args.in_channels,
        )
    elif args.cmd == "distill_dual":
        from .p2_dual_distill import train_dual_distill
        train_dual_distill(
            teacher_dir=args.teacher_dir, p1_dir=args.p1_dir,
            base_model=args.base, out_path=args.out,
            epochs=args.epochs, batch_size=args.batch_size,
            backbone_lr=args.backbone_lr, policy_lr=args.policy_lr,
            value_lr=args.value_lr, scalar_lr=args.scalar_lr,
            temperature=args.temperature, tac_min_spread=args.tac_min_spread,
            human_blend=args.human_blend, anchor_weight=args.anchor_weight,
            value_loss_weight=args.value_weight,
            teacher_val_blend=args.teacher_val_blend,
            patience=args.patience, seed=args.seed, device=args.device,
            in_channels=args.in_channels, num_blocks=args.blocks, channels=args.channels,
        )
    elif args.cmd == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover("tests")
        runner = unittest.TextTestRunner(verbosity=2)
        ok = runner.run(suite).wasSuccessful()
        sys.exit(0 if ok else 1)
    elif args.cmd == "analyze":
        from .analyze import load_records, analyze
        records = load_records(args.dir)
        print(analyze(records, args.out))
        print(f"\n报告已保存: {args.out}")
    elif args.cmd == "replay_gui":
        from .replay_gui import run_replay_gui
        run_replay_gui(initial_file=args.file)
    elif args.cmd == "summarize_reviews":
        from .review_storage import ReviewStorage
        from .review_summary import ReviewSummaryPipeline
        storage = ReviewStorage(storage_path=args.storage)
        pipeline = ReviewSummaryPipeline(storage=storage)
        res = pipeline.run_all(
            out_report_path=args.out_report,
            out_dataset_path=args.out_dataset,
            out_test_path=args.out_test,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "mine_game_blunders":
        from .blunder_attribution import build_anchored_blunder_dataset, run_games_blunder_pipeline
        res = run_games_blunder_pipeline(
            games_dir=args.games_dir,
            out_json_path=args.out_json,
            out_md_path=args.out_md,
            out_dataset_dir=args.out_dataset,
            model_path=args.model,
            max_candidates=args.max_candidates,
            regret_threshold=args.regret_threshold,
            depth=args.depth,
            endgame_max_depth=args.endgame_max_depth,
            time_limit_ms=args.time_limit_ms,
            workers=args.workers,
            seed=args.seed,
        )
        if args.merge_anchor:
            res["anchored_merge"] = build_anchored_blunder_dataset(
                blunder_dir=args.out_dataset,
                anchor_dir=args.merge_anchor,
                out_dir=args.merged_out,
                blunder_ratio=args.blunder_ratio,
                seed=args.seed,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "replay":
        from .replay import load_dir, summarize
        games = load_dir(args.path, check=not args.no_check)
        report = summarize(games)
        print(report)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\n报告已保存: {args.out}")
    elif args.cmd == "fit":
        from .fit_weights import run_fit
        run_fit(path=args.path, points_per_game=args.points_per_game,
                max_cands=args.max_cands, epochs=args.epochs, lr=args.lr,
                seed=args.seed, out=args.out, verify=args.verify,
                workers=args.workers)
    elif args.cmd == "export_dataset":
        from .dataset import export_replay_dataset, load_frozen_test_files
        frozen = ([] if str(args.frozen_test).lower() == "none"
                  else load_frozen_test_files(args.frozen_test))
        if args.frozen_test and str(args.frozen_test).lower() != "none":
            print(f"[export_dataset] 冻结 test 清单 {args.frozen_test}: "
                  f"{len(frozen)} 个文件")
        stats = export_replay_dataset(
            args.sav_dir, out_dir=args.out_dir, seed=args.seed, version=args.version,
            min_plies=args.min_plies, frozen_test_files=frozen,
            legacy_manifest_targets=args.legacy_reconstruct,
            write_npz=not args.no_write_npz)
        print(f"P1 数据集已成功生成至 {args.out_dir}:")
        print(f"  - 总局数: {stats.total_sav_files} (有效: {stats.valid_games}, 无效: {stats.invalid_games})")
        print(f"  - 切分: Train {stats.train_games} 局 ({stats.train_plies} plies), Val {stats.val_games} 局 ({stats.val_plies} plies), Test {stats.test_games} 局 ({stats.test_plies} plies)")
        print(f"  - Policy 样本数: {stats.policy_samples_count}, Value 样本数: {stats.value_samples_count}")
        print(f"  - 阶段覆盖率: {stats.phase_distribution}")
        print(f"  - leak_free={stats.leak_free}，frozen 命中 {len(stats.frozen_test_files)} 局，"
              f"缺失 {len(stats.frozen_test_missing)} 个")
    elif args.cmd == "eval_dataset":
        from .dataset import evaluate_dataset_policy
        report = evaluate_dataset_policy(args.dataset, max_samples=args.samples)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.cmd == "train_bc":
        from .train_bc import train_bc
        train_bc(train_npz=args.train_npz, val_npz=args.val_npz, out_path=args.out,
                 epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                 value_weight=args.value_weight,
                 num_blocks=args.blocks, channels=args.channels, device=args.device,
                 seed=args.seed, select_metric=args.select_metric,
                 scalar_skip=args.scalar_skip)
    elif args.cmd == "eval_bc":
        from .eval_bc import evaluate_test_set, generate_p2_report
        res = evaluate_test_set(model_path=args.model, test_npz=args.test_npz)
        generate_p2_report(res, out_md=args.out)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "benchmark":
        from .benchmark import evaluate_net_benchmark, save_metrics_report
        from .net import JunqiNet
        if os.path.exists(args.model):
            net = JunqiNet.load_from_file(args.model, device=args.device)
            print(f"Loaded model from {args.model}")
        else:
            net = JunqiNet().to(args.device)
            print("Using initialized JunqiNet")
        metrics_res = evaluate_net_benchmark(net, device=args.device)
        print("\n=== Benchmark Evaluation Results ===")
        for k, v in metrics_res.items():
            print(f"  {k}: {v}")
        save_metrics_report({"value_mae": metrics_res}, output_dir=args.out_dir)
        print(f"\nDashboard saved to {args.out_dir}/benchmark_dashboard.md")


if __name__ == "__main__":
    main()
