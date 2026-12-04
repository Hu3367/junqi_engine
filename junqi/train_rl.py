"""深度强化学习自对弈训练流水线（V2.3 P0 收尾版：多进程并发 + 批量推理 + 阶段加权 + 残局课程）。

核心特性：
1. 多进程并发 (Multiprocessing Actors)：并行运行自对弈 Worker；
2. 批量根节点推理 (Batched Root Evaluation)：充分释放 RTX 4080 SUPER 算力；
3. 残局课程混入 (Curriculum Endgame Mix)：混入残局局面，强化死区与拖和；
4. 阶段感知分层经验池；
5. P0 修复（§3.1.3）：candidate 与 best 分离——门控失败不再回滚训练进度，
   best.pt 只在晋升时更新；每轮保存完整 checkpoint（网络+优化器+随机源+元数据）；
6. P0 修复（§3.1.4）：门控重设计——候选 vs 已发布 best 在三套固定评测集 + 随机
   完整发牌上对抗（先后手各半、固定种子），按阶段拆分胜/和/负与终局原因，
   Wilson 区间判定晋升；另附 search2 参考对抗（仅记录，不阻塞）；
7. P0 修复（§3.1.5）：Python/NumPy/PyTorch/Worker 随机源全部由实验种子派生。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, deque
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .analysis import (PHASE_ENDGAME, PHASE_MIDGAME, PHASE_OPENING,
                       detect_phase)
from .config import RuleConfig
from .encoder import (ACTION_SPACE_SIZE, NUM_CHANNELS, encode_state_np,
                      legal_action_mask)
from .endgame_gen import gen_endgame
from .eval_gate import run_gate            # P0 修复 R3：统一门控实现（唯一真源）
from .mcts import MCTS, select_branching_exploration_action
from .net import JunqiNet, state_scalars
from .selfplay import play_game
from .state import GameState, adjudicate_repetition, deal, position_key

# S2：温度表上调（AlphaZero 前中期高温探索；原尾盘 0.2 在趋和局面下等于关闭探索，
# 导致破死区/围猎暗子的决胜样本永远采不到）。
TEMP_BY_PHASE = {
    PHASE_OPENING: 1.2,
    PHASE_MIDGAME: 1.0,
    PHASE_ENDGAME: 0.5,
}

# S2：Value 批内公共模式样本目标占比（与世界模式叶子约 1:1 混合，修复模式失配）
PUBLIC_VALUE_RATIO = 0.5
# S2：辅助回归损失权重（监督 material_diff，非奖励塑形）
AUX_LOSS_WEIGHT = 0.1

# S1 修复：显式对手配比（原代码“25% best 对抗”因池扩张依赖晋升而从不生效）。
# mirror=同模型镜像、best=已发布模型/池内快照、expert=专家搜索、
# greedy=贪心期望搜索、random=随机扰动。
OPP_MIX = {"mirror": 0.50, "best": 0.25, "expert": 0.10,
           "greedy": 0.10, "random": 0.05}

# P3 批次 3（2026-09-14）：对手结构预置。动机——mirror 自对弈对抗梯度接近零，
# 而 expert 对局是**客观终局 Value 样本的最廉价来源**且提供真实对抗压力；
# 门控实测同源模型间 72-91.5% 对局以 no_capture 判和（区分度枯竭），
# 故降低 mirror 占比、提高 expert 占比。一次只改这一个变量。
OPP_MIX_PRESETS: Dict[str, Dict[str, float]] = {
    "baseline": dict(OPP_MIX),
    "diverse": {"mirror": 0.30, "best": 0.30, "expert": 0.20,
                "greedy": 0.15, "random": 0.05},
    # P3 解锁计划（2026-09-18）第 B1 项：去近亲繁殖强化版。
    # mirror 压到 0.20（用户建议区间 20%~30% 的下沿），expert 提到 0.30
    # （客观终局 Value 样本的最廉价来源，且提供真实对抗压力），
    # best（已发布模型 + 池内历史快照）维持 0.30。一次只改这一个变量。
    "diverse_hard": {"mirror": 0.20, "best": 0.30, "expert": 0.30,
                     "greedy": 0.15, "random": 0.05},
    "elite_league": {"mirror": 0.35, "best": 0.40, "expert": 0.25,
                     "greedy": 0.00, "random": 0.00},
    "strong_v8_league": {"mirror": 0.35, "best": 0.35, "expert": 0.30,
                         "greedy": 0.00, "random": 0.00},
}

# 生成/评测夹具分离（2026-09-13 计划修订）：自对弈"生成侧"调稀平局触发器
# （70→120 步无吃子、循环判和 3→4 次），迫使对局必须分出胜负或真死锁，
# 大幅压缩 z=0 垃圾样本占比；"评测侧"（gate/靶场）仍严格使用官方
# RuleConfig() 默认规则（70/1000/循环 3），策略若学会在生成规则下钻空子，
# 由门控直接暴露。此为数据生成夹具，不改变任何规则定义与终局奖励语义。
GENERATION_CFG = RuleConfig(no_capture_draw_plies=120, repetition_draw_count=4)

# 和棋局的连续无吃子尾部样本截断阈值：
# - Value 样本保持 quiet < 60（GENERATION_CFG 下限 120 步，保留 0..59 的客观 0.0 估值样本防乐观偏差）；
# - Policy 样本对和棋局默认收紧至 quiet < 20，剔除后半段无效营间互倒步，打破“和棋步回流教坏策略头”闭环。
QUIET_TAIL_CUTOFF = 60
DRAW_POLICY_MAX_QUIET = 20
EARLY_DEAD_DRAW_MIN_QUIET = 16

# 每轮 Value 重锚（P3 修订 2026-09-14，见 docs/SELFPLAY_DATA_QUALITY_EXPERIMENTS_20260914.md）
#
# 受控实验证据（同一 6 块共享主干、同一 p1_v3 客观标签数据、联合策略+价值训练）：
#   lr=1e-3 微调 1 轮（711 步）即把 Value 平衡准确率 0.763 → 0.567，3 轮稳定 0.546，
#           且策略模仿 top-1 反而更低（0.218 < 0.261）；
#   lr=1e-4 保持 0.713，策略 top-1 更高（0.261）。
# 结论：1e-3 对 6 块共享主干做微调过高（既毁校准又不利于策略），故
#   ① DEFAULT_LR 下调至 1e-4（根因修复）；
#   ② 每轮联合训练后追加一次"冻结主干、仅训 Value 头"的重锚（保险丝），
#      锚定数据 = 回放池客观终局样本 + p1_v3 官方客观标签。
# 另需知：一旦主干已漂移，头-only 重锚无法恢复 OOD 校准（实测上限 ≈ 0.35 平衡准确率，
# 即随机水平），故重锚是预防而非修复——已漂移的候选不可救，只能从健康基座重启。
DEFAULT_LR = 1e-4
ANCHOR_P1_RATIO = 0.30            # 锚定集中 p1_v3 官方客观标签的样本占比
ANCHOR_POOL_PER_CLASS = 12000     # 每类回放池样本上限（Win/Draw/Loss 各取）
ANCHOR_EPOCHS = 3
ANCHOR_LR = 5e-4
ANCHOR_VAL_DIR = "datasets/p1_v5"  # 官方客观标签数据集目录（train/val/test 三划分）
# ⚠️ 2026-09-18 数据集迁移：p1_v1~p1_v4 的 Value 标签用了**错误的参考系**
# （把 list.cfg 的 P1/P2 索引直接与引擎座位号比较，而引擎 seat 0 ≡ 先手方，
#  故约一半对局的标签整体反向；详见 junqi/dataset.py 的 WINNER_CODE_TO_COLOR）。
# p1_v5 起改用颜色参考系重导出，同一批冻结 test 局上的纯子力差特征 AUC
# 由 **0.2946（反转）** 变为 **0.7605（健全）**；该集用
# `python -m junqi export_dataset --out-dir datasets/p1_v5 --version 5.0.0` 复现。
# 探针与重锚都必须用 p1_v5：用旧集会把"健康"判成"不达标"（实测旧集上健康头 ≤0.44）。
# lr 调度（P3 批次 3 第三项）：constant = 已验证基线；cosine = 从 base_lr 余弦衰减到
# base_lr*LR_FLOOR_RATIO。方案原文写"1e-3 恒定 → 余弦衰减到 3e-4"，但批次 1 已据受控
# 实验把 base_lr 下调到 1e-4（1e-3 会毁 Value 校准），此时"衰减到 3e-4"反而是升 lr、
# 与证据矛盾，故按同一意图改为"衰减到 base 的 1/5"（1e-4 → 2e-5）。
LR_FLOOR_RATIO = 0.2


def lr_for_epoch(base_lr: float, ep: int, start_epoch: int, end_epoch: int,
                 schedule: str = "constant", floor_ratio: float = LR_FLOOR_RATIO) -> float:
    """按轮次计算学习率（纯函数，可单测）。cosine 从 base_lr 衰减到 base_lr*floor_ratio。"""
    if schedule != "cosine":
        return float(base_lr)
    total = max(1, end_epoch - start_epoch)
    t = min(1.0, max(0.0, (ep - start_epoch) / total))
    return float(base_lr) * (floor_ratio + (1.0 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


# Value 验收线（在 datasets/p1_v5/test 独立留出集上；2026-09-18 在新验收集上重建）
#
# 为什么三条线是这些数值（全部可在 p1_v5/test 上复算，见 scratch/p3_v5_final_eval.py）：
#   平衡准确率  随机 = 0.3333；恒预测 Draw = 0.3333（且触发塌缩告警）；
#              纯子力差符号规则（一行 if）= 0.4276 ⇒ 0.45 要求"至少比单特征规则强"。
#   MAE        恒预测 Draw = 0.4517 ⇒ 0.55 是值域标定的下限（防止 Value 输出整体跑偏）。
#   AUC(胜负)  纯子力差符号规则 = 0.7014 ⇒ 0.70 要求"至少不输给单特征规则"。
#              ⚠️ 这条是 2026-09-18 新增：旧标签参考系 bug 把约一半对局的标签写反，
#              产出的 Value 头呈**方向反转**（AUC < 0.5），而 accuracy/MAE 都不易察觉。
VALUE_ACCEPT_MAE = 0.55
VALUE_ACCEPT_BALANCED_ACC = 0.45
VALUE_ACCEPT_AUC = 0.70

# 认输安全线（2026-09-18 新增，**独立于上面三条**）
#
# 为什么需要单独一条：P3 的认输加速按 value 标量判终局（≤ -0.95 连续 8 回合），
# 它消费的是**尾部标定**，而上面的 acc/MAE/AUC 都不预测"认输会不会误判"。
# 忠实模拟（`train_value_distill.resign_tracker_metrics`，用 p1_v5/test 真实逐局）实测：
#   bc_v5.pt            T=-0.95 触发 20 局，精度 **35.0%**（基率 22.5%）
#   bc_v5_value.pt      T=-0.95 触发 33 局，精度 36.4%
#   bc_best.pt          T=-0.95 触发 20 局，精度 20.0%（**低于基率**）
#   value_v5_head_best  T=-0.95 触发 13 局，精度 76.9%（但其主干见过 62.5% 的测试对局 ⇒ 虚高）
# ⇒ **当前没有任何干净血缘的基座可用于认输**。故：
#   · 本线默认只**报告 + 强告警**（不改既有的"基座是否达标"判定）；
#   · P3 开跑请用 `--no-resign`（或先修尾部标定）；
#   · 需要硬门槛时用 `--require-resign-safe`。
VALUE_RESIGN_MIN_PRECISION = 0.90   # 认输是"抄近路"，误判会把终局标签写错
VALUE_RESIGN_MAX_CUT = 0.15         # 砍掉过多 plies 会让自博弈数据分布异常


class ResignTracker:
    """自博弈认输判定器（2026-09-13 计划修订，P3 数据质量改造）。

    走子方根 Value <= threshold 连续 consecutive 次己方回合（且 ply >= min_ply）
    时判该方认输——语义对齐官方 code 21（主动认输属明确胜负，Value=±1）。
    终局奖励定义不变：这不是中间奖励，而是用 Value 头自身输出捷径一个
    已定的结局；回滚 = resign_enabled=False（或 threshold=-2.0 永不触发）。
    """

    def __init__(self, threshold: float = -0.95, consecutive: int = 8,
                 min_ply: int = 40):
        self.threshold = float(threshold)
        self.consecutive = int(consecutive)
        self.min_ply = int(min_ply)
        self._streak = {0: 0, 1: 0}

    def observe(self, seat: int, value: Optional[float], ply: int) -> bool:
        """记录 seat 方在其回合的根估值，返回是否应判该方认输。

        value=None（强制单着无估值）不计数也不清零；ply < min_ply 阶段
        开局评估不确定性大，一律不触发认输。
        """
        if ply < self.min_ply:
            return False
        if value is None:
            return self._streak[seat] >= self.consecutive
        if value <= self.threshold:
            self._streak[seat] += 1
        else:
            self._streak[seat] = 0
        return self._streak[seat] >= self.consecutive


def _drop_draw_tail(items: list, final_winner, quiet_idx: int,
                    cutoff: int = QUIET_TAIL_CUTOFF) -> list:
    """和棋局的 quiet >= cutoff 尾部样本段丢弃（决胜局全保留）。"""
    if final_winner is not None and final_winner != -1:
        return items
    return [it for it in items if it[quiet_idx] < cutoff]


def summarize_opponent_mix(counts: Dict[str, int],
                           mix: Dict[str, float]) -> Tuple[Dict[str, float],
                                                           Dict[str, float],
                                                           Dict[str, float]]:
    """把 Worker 回报的对手计数汇总成 (实际占比, best 来源拆分, 与配置偏差pp)。

    纯函数（可单测）。三个返回值的口径：
      · 实际占比：分母只含 `mix` 的**主键**。为什么必须这样——计数器里还带
        `best_released` / `best_snapshot` 两个**子键**，它们是 `best` 的细分，
        若把计数器全部求和，best 会被重复计入分母（本工程曾因"分母口径"出过
        多次静默错统计，故显式隔离）。
      · best 来源拆分：占 best 内部的比例（P4.4"真实对手多样性"要求能证明
        有多少对手是历史快照）。无 best 样本时返回空 dict。
      · 偏差：实际占比 − 配置占比，单位**百分点**（P4.4 熔断阈值 >10pp）。
    """
    main = set(mix)
    total = sum(v for k, v in counts.items() if k in main)
    total = max(1, total)
    actual = {k: round(counts.get(k, 0) / total, 3) for k in sorted(main)}
    best_total = counts.get("best", 0)
    subsplit: Dict[str, float] = {}
    if best_total > 0:
        subsplit = {
            "best_released": round(counts.get("best_released", 0) / best_total, 3),
            "best_snapshot": round(counts.get("best_snapshot", 0) / best_total, 3),
        }
    dev = {k: round((counts.get(k, 0) / total - mix.get(k, 0.0)) * 100, 1)
           for k in sorted(main)}
    return actual, subsplit, dev


def opponent_type_for(r: float, net1_available: bool = True,
                      mix: Optional[Dict[str, float]] = None) -> str:
    """按对手配比把均匀随机数映射为对手类型（纯函数，可单测）。
    net1_available=False 时 'best' 区间降级为 'expert'（防御分支，主循环已无条件注入）。
    默认使用 OPP_MIX；P3 批次 3 起可传入预置配比（见 OPP_MIX_PRESETS）。"""
    mix = OPP_MIX if mix is None else mix
    if r < mix["mirror"]:
        return "mirror"
    if r < mix["mirror"] + mix["best"]:
        return "best" if net1_available else "expert"
    if r < mix["mirror"] + mix["best"] + mix["expert"]:
        return "expert"
    if r < 1.0 - mix["random"]:
        return "greedy"
    return "random"


# ------------------------------------------------------------- 经验回放数据集
#
# 审查 C10（2026-09-15）：原 `PolicyDataset` / `ValueDataset` 两个 Dataset 子类
# 从未被任何代码引用——`train_epoch` 直接从 `StratifiedReplayBuffer` 采样
# numpy 数组再转 tensor，不经过 DataLoader。连同 `DataLoader` 导入一并删除，
# 避免后来者误以为存在一条基于 DataLoader 的训练路径。

def effective_policy_weights(counts, base_weights=(0.2, 0.5, 0.3),
                             mode: str = "fixed") -> np.ndarray:
    """计算 Policy 分桶采样权重（纯函数，可单测）。

    `fixed`（默认，已验证基线）= 固定 (0.2, 0.5, 0.3)；
    `adaptive` = 按 √桶容量 归一化。动机（2026-09-14 实测）：实战池严重失衡
    （opening 8,589 / midgame 3,208 / endgame 66,409），固定权重下 50% 的 batch
    从仅 3,208 条 midgame 样本里抽，单样本每轮被重复曝光约 12 次，而 endgame
    （占池 85%）只过 0.35 遍——既过拟合 midgame 又浪费多数数据。√容量权重把
    曝光比压缩到约 3-4 倍以内，同时不饿死小桶。
    """
    counts = np.asarray(counts, dtype=np.float64)
    nz = counts > 0
    if not nz.any():
        return np.zeros(3, dtype=np.float64)
    if mode == "adaptive":
        w = np.sqrt(counts)
        w[~nz] = 0.0
        return w / w.sum()
    w = np.asarray(base_weights, dtype=np.float64).copy()
    w[~nz] = 0.0
    if w.sum() <= 0:
        w = nz.astype(np.float64)
    return w / w.sum()


class StratifiedReplayBuffer:
    """按阶段与胜负类别分桶的经验回放池（解决 Draw 样本淹没与类别塌缩）。"""

    def __init__(self, capacity: int = 200000, rng: random.Random | None = None):
        self.capacity = capacity
        self.rng = rng or random.Random()
        # P3 批次 3：Policy 分桶权重模式（"fixed" = 已验证基线；"adaptive" = 池失衡修复）
        self.policy_weight_mode = "fixed"
        # Policy 流按阶段分桶: 0=opening, 1=midgame, 2=endgame
        self.policy_buckets: Dict[int, deque] = {
            PHASE_OPENING: deque(maxlen=capacity // 3),
            PHASE_MIDGAME: deque(maxlen=capacity // 3),
            PHASE_ENDGAME: deque(maxlen=capacity // 3),
        }
        # Value 流按胜负类别分桶: 0=Win, 1=Draw, 2=Loss
        self.value_buckets: Dict[int, deque] = {
            0: deque(maxlen=capacity // 3),
            1: deque(maxlen=capacity // 3),
            2: deque(maxlen=capacity // 3),
        }

    def add_policy(self, sample: Tuple[np.ndarray, np.ndarray, np.ndarray, int]):
        phase = sample[3]
        self.policy_buckets[phase].append(sample)

    def add_value(self, sample: Tuple[np.ndarray, int, int]):
        z_cls = sample[1]
        if z_cls in self.value_buckets:
            self.value_buckets[z_cls].append(sample)

    def total_policy_samples(self) -> int:
        return sum(len(b) for b in self.policy_buckets.values())

    def total_value_samples(self) -> int:
        return sum(len(b) for b in self.value_buckets.values())

    def sample_policy_batch(self, batch_size: int, weights: Tuple[float, float, float] = (0.2, 0.5, 0.3)) -> List:
        """按阶段配比采样 Policy 数据。"""
        counts = [len(self.policy_buckets[p]) for p in (0, 1, 2)]
        tot = sum(counts)
        if tot == 0:
            return []
        w = np.array(weights, dtype=np.float32)
        for i in range(3):
            if counts[i] == 0:
                w[i] = 0.0
        if w.sum() == 0:
            w = np.ones(3, dtype=np.float32)
        w = w / w.sum()
        # 分桶权重模式（P3 批次 3）：fixed = 已验证基线；adaptive = 按 √桶容量（池失衡修复）
        w = effective_policy_weights(counts, tuple(w), mode=self.policy_weight_mode)

        samples = []
        for p in (0, 1, 2):
            n_p = int(round(batch_size * w[p]))
            if n_p > 0 and len(self.policy_buckets[p]) > 0:
                sampled = self.rng.sample(self.policy_buckets[p], min(n_p, len(self.policy_buckets[p])))
                samples.extend(sampled)

        while len(samples) < batch_size and tot > 0:
            p = self.rng.choices([0, 1, 2], weights=counts, k=1)[0]
            if len(self.policy_buckets[p]) > 0:
                samples.append(self.rng.choice(self.policy_buckets[p]))
        return samples

    def sample_value_batch(self, batch_size: int, weights: Tuple[float, float, float] = (0.34, 0.33, 0.33),
                           prob_public: float = PUBLIC_VALUE_RATIO) -> List:
        """按类别均衡采样 Value 数据（Win : Draw : Loss 各占 weights，彻底破除 Draw 塌缩）。
        S2：双层配额抽样——先按类别分配配额（稀有类保证不被淹没），再在每个类内按
        prob_public 在公共模式根样本与世界模式叶子间分配（修复训练/评测模式失配）；
        某模式存量不足时由另一模式补足。旧版 3 元组样本按世界模式处理。"""
        counts = [len(self.value_buckets[c]) for c in (0, 1, 2)]
        tot = sum(counts)
        if tot == 0:
            return []
        w = np.array(weights, dtype=np.float32)
        for i in range(3):
            if counts[i] == 0:
                w[i] = 0.0
        if w.sum() == 0:
            w = np.ones(3, dtype=np.float32)
        w = w / w.sum()

        def _mode(s) -> int:
            return s[3] if len(s) > 3 else 1

        samples = []
        for c in (0, 1, 2):
            n_c = int(round(batch_size * w[c]))
            if n_c <= 0 or counts[c] == 0:
                continue
            pub = [s for s in self.value_buckets[c] if _mode(s) == 0]
            world = [s for s in self.value_buckets[c] if _mode(s) == 1]
            n_pub = int(round(n_c * prob_public))
            n_world = n_c - n_pub
            # 存量不足时跨模式补足，保证类配额不被接受过滤损耗（稀有类不被淹没）
            if n_pub > len(pub):
                n_world += n_pub - len(pub)
                n_pub = len(pub)
            if n_world > len(world):
                n_pub += n_world - len(world)
                n_world = len(world)
                n_pub = min(n_pub, len(pub))
            if n_pub > 0:
                samples.extend(self.rng.sample(pub, min(n_pub, len(pub))))
            if n_world > 0:
                samples.extend(self.rng.sample(world, min(n_world, len(world))))

        while len(samples) < batch_size and tot > 0:
            c = self.rng.choices([0, 1, 2], weights=counts, k=1)[0]
            if len(self.value_buckets[c]) > 0:
                samples.append(self.rng.choice(self.value_buckets[c]))
        self.rng.shuffle(samples)
        return samples[:batch_size]

    def stats(self) -> dict:
        return {
            "policy_buckets": {p: len(b) for p, b in self.policy_buckets.items()},
            "value_buckets": {c: len(b) for c, b in self.value_buckets.items()},
            "total_policy": self.total_policy_samples(),
            "total_value": self.total_value_samples(),
        }

    def save(self, path: str):
        """序列化持久化经验池内容。"""
        import pickle
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "policy": {p: list(b) for p, b in self.policy_buckets.items()},
            "value": {c: list(b) for c, b in self.value_buckets.items()},
        }
        with open(path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path: str):
        """从文件恢复经验池内容。"""
        import pickle
        if not os.path.exists(path):
            return
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            for p, lst in data.get("policy", {}).items():
                if p in self.policy_buckets:
                    self.policy_buckets[p] = deque(lst, maxlen=self.capacity // 3)
            for c, lst in data.get("value", {}).items():
                if c in self.value_buckets:
                    self.value_buckets[c] = deque(lst, maxlen=self.capacity // 3)
        except Exception as exc:                      # noqa: BLE001
            # C8 修复：原为静默 `pass`。经验池是断点续训的核心状态，
            # 加载失败却继续训练＝用空池起步，且外部完全看不到（只能从
            # "样本数突然归零"倒推）。现在显式告警，让故障可诊断。
            print(f"⚠️ 经验池加载失败：{path}（{type(exc).__name__}: {exc}）"
                  f"——将以空池继续，断点续训的历史样本已丢失", flush=True)


# ------------------------------------------------------------- 每轮 Value 重锚（P3 修订）

_ANCHOR_P1_CACHE: Dict[str, dict] = {}


def _load_anchor_p1(p1_dir: str, split: str, target_channels: Optional[int] = None) -> dict:
    """缓存加载 p1 客观标签划分（支持 62ch -> 74ch V6 显式攻防平面无损缓存升级）。"""
    base_key = f"{p1_dir}:{split}"
    if base_key not in _ANCHOR_P1_CACHE:
        from .train_value_distill import load_p1_arrays
        _ANCHOR_P1_CACHE[base_key] = load_p1_arrays(p1_dir, split)
    base_d = _ANCHOR_P1_CACHE[base_key]
    if target_channels is None or base_d["x"].shape[1] == target_channels:
        return base_d
    up_key = f"{base_key}:{int(target_channels)}"
    if up_key not in _ANCHOR_P1_CACHE:
        if int(target_channels) == 74 and base_d["x"].shape[1] == 62:
            from .v6_tactical_planes import upgrade_62ch_to_74ch_np
            x_up = upgrade_62ch_to_74ch_np(base_d["x"])
        elif base_d["x"].shape[1] > int(target_channels):
            x_up = base_d["x"][:, :int(target_channels)]
        else:
            pad_w = ((0, 0), (0, int(target_channels) - base_d["x"].shape[1]), (0, 0), (0, 0))
            x_up = np.pad(base_d["x"], pad_w, mode="constant")
        _ANCHOR_P1_CACHE[up_key] = {"x": x_up, "y": base_d["y"], "v": base_d["v"]}
    return _ANCHOR_P1_CACHE[up_key]


def build_anchor_dataset(buffer: StratifiedReplayBuffer, *,
                         p1_dir: str = ANCHOR_VAL_DIR,
                         per_class: int = ANCHOR_POOL_PER_CLASS,
                         p1_ratio: float = ANCHOR_P1_RATIO,
                         seed: int = 42) -> dict:
    """组装重锚数据集：回放池客观终局样本（类均衡抽取）+ p1_v5 官方客观标签。

    两类样本都是**客观终局**标签：池样本来自困毙/拔旗/真死锁/规则和棋（认输局样本
    在生成侧已丢弃），p1 样本来自官方 list.cfg 终局码。不引入任何中间奖励，
    也不读取真实暗子身份（池样本编码与训练同口径）。
    返回 {"train": {x,y,v}, "val": {x,y,v}, "sources": {...}}；val 固定为 p1 验证划分。
    """
    rng = random.Random(seed)
    xs, ys, per_cls = [], [], {}
    for c, bucket in buffer.value_buckets.items():
        items = list(bucket)
        if not items:
            continue
        k = min(per_class, len(items))
        pick = rng.sample(items, k)
        xs.extend(it[0] for it in pick)
        ys.extend(int(it[1]) for it in pick)
        per_cls[int(c)] = k
    n_pool = len(ys)
    if n_pool == 0:
        raise RuntimeError("回放池无 Value 样本，无法重锚")

    p1_tr = _load_anchor_p1(p1_dir, "train")
    n_p1 = int(round(n_pool * p1_ratio / max(1e-6, 1.0 - p1_ratio)))
    n_p1 = min(n_p1, len(p1_tr["y"]))
    idx = rng.sample(range(len(p1_tr["y"])), n_p1)
    x_pool = np.stack(xs) if xs else np.zeros((0, NUM_CHANNELS, 12, 5), dtype=np.float32)
    x_p1_sub = p1_tr["x"][idx]
    if x_pool.shape[1] != x_p1_sub.shape[1]:
        target_c = x_pool.shape[1] if len(x_pool) > 0 else x_p1_sub.shape[1]
        if target_c == 74 and x_p1_sub.shape[1] == 62:
            from .v6_tactical_planes import upgrade_62ch_to_74ch_np
            x_p1_sub = upgrade_62ch_to_74ch_np(x_p1_sub)
        elif x_p1_sub.shape[1] < target_c:
            pad_w = ((0, 0), (0, target_c - x_p1_sub.shape[1]), (0, 0), (0, 0))
            x_p1_sub = np.pad(x_p1_sub, pad_w, mode="constant")
        elif x_p1_sub.shape[1] > target_c:
            x_p1_sub = x_p1_sub[:, :target_c]
    tr = {
        "x": np.concatenate([x_pool, x_p1_sub], axis=0),
        "y": np.concatenate([np.asarray(ys, dtype=np.int64),
                             p1_tr["y"][idx]], axis=0),
        "v": np.concatenate([np.asarray([1.0 if c == 0 else (0.0 if c == 1 else -1.0)
                                         for c in ys], dtype=np.float32),
                             p1_tr["v"][idx]], axis=0),
    }
    order = np.random.RandomState(seed).permutation(len(tr["y"]))
    tr = {k: v[order] for k, v in tr.items()}
    return {"train": tr, "val": _load_anchor_p1(p1_dir, "val"),
            "sources": {"pool_per_class": per_cls, "pool_total": n_pool,
                        "p1_total": int(n_p1), "p1_ratio_actual":
                            round(n_p1 / max(1, n_p1 + n_pool), 4)}}


def reanchor_value_head(net: JunqiNet, buffer: StratifiedReplayBuffer, device: str, *,
                        epochs: int = ANCHOR_EPOCHS, lr: float = 1e-4,
                        batch_size: int = 128, seed: int = 42,
                        p1_dir: str = ANCHOR_VAL_DIR,
                        p1_ratio: float = ANCHOR_P1_RATIO,
                        verbose: bool = True) -> dict:
    """冻结主干与 17 维全局标量旁路，单调非退化地重锚空间 Value 头，对抗联合训练造成的主干特征漂移。

    2026-11-22 P3 手术 1：
    - 若基座带 `scalar_skip=True`（已在 p1_v5 全量校准好的 17 维线性旁路），严格冻结 `value_scalar`，
      仅用 `lr=1e-4, weight_decay=2e-3` 微调空间残差头 `value_head`；
    - 启用 `keep_init_if_better=True` 与 `select_metric="auc_mae"`：重锚前先测当前头在 `p1_v5/val`
      的基线，仅当重锚严格改善 `AUC - 0.35 * MAE` 且无塌缩时才更新，从数学上杜绝重锚把好头训坏。
    """
    from .train_value_distill import train_value_head_only
    eff_ratio = max(float(p1_ratio), 0.50) if getattr(net, "scalar_skip", False) else float(p1_ratio)
    data = build_anchor_dataset(buffer, p1_dir=p1_dir, p1_ratio=eff_ratio, seed=seed)
    has_skip = bool(getattr(net, "scalar_skip", False))
    res = train_value_head_only(
        net, data["train"], data["val"],
        epochs=epochs, lr=lr, weight_decay=(2e-3 if has_skip else 1e-4),
        mse_weight=(0.25 if has_skip else 0.50),
        batch_size=batch_size, seed=seed, device=device,
        tag="[重锚]", verbose=verbose,
        freeze_scalar_skip=has_skip,
        keep_init_if_better=True,
        select_metric=("auc_mae" if has_skip else "balanced_acc"),
        spatial_l2_weight=(0.45 if has_skip else 0.0),
        label_smoothing=(0.08 if has_skip else 0.0),
    )
    res["sources"] = data["sources"]
    return res


def probe_value_health(net: JunqiNet, device: str, p1_dir: str = ANCHOR_VAL_DIR,
                       split: str = "test") -> dict:
    """Value 健康度探针：``{ANCHOR_VAL_DIR}/test`` 独立留出集（9,381 条官方客观标签）。

    指标口径 = 平衡准确率（主）+ MAE + 预测分布 + 塌缩告警。理由：该集和棋占 54.8%，
    恒定预测单一类别的 MAE 仅约 0.45，单看 MAE 无法识别塌缩。
    ⚠️ 探针集自 2026-09-18 起为 **p1_v5/test**（颜色参考系标签）。旧集 p1_v3/test
    的标签有一半对局反向，会把健康头判成不达标、把"背下反转标签"的模型判成达标。
    """
    from .train_value_distill import evaluate_value_health
    d = _load_anchor_p1(p1_dir, split)
    return evaluate_value_health(net, d["x"], d["y"], d["v"], device=device)


def value_acceptance(health: dict) -> Tuple[bool, str]:
    """Value 验收判定：平衡准确率 + MAE + 胜负 AUC 三达标且无塌缩。

    `auc` 缺失按 0.0 处理（= 未证明，判不达标），避免旧式 stub 静默放行 ——
    方向反转的 Value 头正是靠这条被拦住的。
    """
    auc = float(health.get("auc", 0.0) or 0.0)
    ok = (health["balanced_acc"] >= VALUE_ACCEPT_BALANCED_ACC
          and health["mae"] < VALUE_ACCEPT_MAE
          and auc >= VALUE_ACCEPT_AUC
          and not health["collapse_warning"])
    detail = (f"平衡acc={health['balanced_acc']:.3f} (线 {VALUE_ACCEPT_BALANCED_ACC})，"
              f"MAE={health['mae']:.3f} (线 {VALUE_ACCEPT_MAE})，"
              f"AUC={auc:.3f} (线 {VALUE_ACCEPT_AUC})，"
              f"塌缩={health['collapse_warning']}")
    return ok, detail


def resign_safety(health: dict) -> Tuple[bool, str]:
    """认输安全性判定（与 `value_acceptance` **解耦**：默认不参与基座达标判定）。

    依据 `health["resign"]`（由 `evaluate_value_health` 忠实模拟 ResignTracker 得到）：
    触发精度 ≥ `VALUE_RESIGN_MIN_PRECISION`、砍掉的 plies 占比 ≤ `VALUE_RESIGN_MAX_CUT`、
    且**必须真的会触发**（永不触发意味着自博弈回到判和主导、z=0 样本无信号）。
    """
    r = health.get("resign")
    if not r:
        return False, "无认输模拟数据（该探针集未提供 resign 指标）"
    fired = int(r.get("fired", 0))
    prec = r.get("precision")
    cut = float(r.get("cut_share", 0.0))
    if fired == 0:
        return False, "永不触发（自博弈会退回判和主导，z=0 无信号）"
    if prec is None or prec < VALUE_RESIGN_MIN_PRECISION:
        return False, (f"触发 {fired} 局但精度仅 "
                       f"{'—' if prec is None else f'{prec * 100:.1f}%'}"
                       f"（线 {VALUE_RESIGN_MIN_PRECISION * 100:.0f}%）⇒ 误判会写错终局")
    if cut > VALUE_RESIGN_MAX_CUT:
        return False, f"砍掉 plies {cut * 100:.1f}%（线 {VALUE_RESIGN_MAX_CUT * 100:.0f}%）"
    return True, (f"触发 {fired} 局、精度 {prec * 100:.1f}%、"
                  f"砍 plies {cut * 100:.1f}%")


# ------------------------------------------------- 权重热启动与 Worker 载入
#
# P0 修复（2026-09-15 审查 R1 / R2，详见 reviews/CODE_REVIEW_2026-09-15.md）
#   R1 热启动曾写成 `net = JunqiNet.load_from_file(...)` 重新绑定变量名，而
#      optimizer 在此之前已经构造完毕 → 两者脱钩，全部 AdamW step 因参数
#      grad is None 被跳过 → 训练全程权重零更新。
#   R2 `torch.load(net.save(path))` 得到的是 {"model_state": ...} 包装字典，
#      worker 却把它直接喂给 load_state_dict(strict=False) → 键名无一匹配、
#      静默通过 → OPP_MIX 中约 25% 的 "best 对手" 退化为随机初始化网络。

# 旧检查点没有 S2 辅助回归头，这些键缺失属正常向后兼容
TOLERATED_MISSING_PREFIXES = ("aux_head.", "value_logit_adj")


def load_weights_into_net(net: JunqiNet, payload, role: str = "net") -> bool:
    """把 Worker 收到的权重 payload 就地载入 net，返回是否**完整**载入。

    同时兼容 `net.save()` 的包装字典与裸 state_dict。不完整时返回 False 并打印
    原因，由调用方决定是报错（候选网络）还是降级（对手网络）。
    绝不静默通过——那正是 R2 的成因。
    """
    try:
        missing, unexpected = JunqiNet.load_state_dict_into(net, payload)
    except (RuntimeError, TypeError, KeyError, ValueError) as exc:
        print(f"⚠️ [{role}] 权重载入失败：{type(exc).__name__}: {exc}", flush=True)
        return False
    real_missing = [k for k in missing
                    if not k.startswith(TOLERATED_MISSING_PREFIXES)]
    if real_missing or unexpected:
        print(f"⚠️ [{role}] 权重不完全匹配：缺失 {len(real_missing)} 键"
              f"（例 {real_missing[:3]}）、多余 {len(unexpected)} 键", flush=True)
        return False
    return True


def infer_net_architecture(payload) -> Tuple[int, int, int, int]:
    """从权重 payload 推断 (in_channels, channels, num_blocks, value_out)。

    优先取 `net.save()` 写入的元信息；裸 state_dict 则从张量形状推导。
    原实现只看 `in_conv.0.weight.shape[1]`（输入通道）就构造 JunqiNet，
    一旦 any 检查点的主干宽度/深度非默认（128 / 6），同样会静默退化为随机网络。
    """
    meta = payload if isinstance(payload, dict) else {}
    sd = JunqiNet.unwrap_state_dict(payload)
    sd = sd if isinstance(sd, dict) else {}

    def _meta_int(key, default):
        v = meta.get(key) if isinstance(meta, dict) else None
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    w = sd.get("in_conv.0.weight")
    has_w = hasattr(w, "shape") and len(tuple(w.shape)) >= 2
    in_c = int(w.shape[1]) if has_w else _meta_int("in_channels", NUM_CHANNELS)
    channels = _meta_int("channels", int(w.shape[0]) if has_w else 128)

    num_blocks = _meta_int("num_blocks", -1)
    if num_blocks < 0:
        n = 0
        while f"blocks.{n}.conv1.weight" in sd:
            n += 1
        num_blocks = n or 6

    vw = sd.get("value_head.6.weight")
    val_out = (int(vw.shape[0]) if hasattr(vw, "shape") and len(tuple(vw.shape)) >= 1
               else 3)
    return in_c, channels, num_blocks, val_out


def infer_scalar_skip(payload) -> bool:
    """payload 是否带"显式标量旁路"（2026-09-18 新增的可选架构）。

    优先取 `net.save()` 写入的 `scalar_skip` 元信息；裸 state_dict 则看有没有
    `value_scalar.*` 键。**旧检查点没有该字段 ⇒ False ⇒ 结构与历史完全一致**，
    因此老权重仍可严格加载（这是本开关能安全引入的前提）。
    """
    if isinstance(payload, dict):
        if "scalar_skip" in payload:
            return bool(payload["scalar_skip"])
        sd = JunqiNet.unwrap_state_dict(payload)
        if isinstance(sd, dict):
            return any(str(k).startswith("value_scalar.") for k in sd)
    return False


def infer_attn_blocks(payload) -> int:
    """推断 payload 的 V4 全局注意力层数（int，旧模型为 0，V4 为 3）。"""
    if isinstance(payload, dict):
        if payload.get("attn_blocks") is not None:
            try:
                return int(payload["attn_blocks"])
            except (TypeError, ValueError):
                pass
        sd = JunqiNet.unwrap_state_dict(payload)
        if isinstance(sd, dict):
            idxs = [
                int(k.split(".")[1])
                for k in sd
                if str(k).startswith("attn_layers.") and len(str(k).split(".")) > 1 and str(k).split(".")[1].isdigit()
            ]
            return (max(idxs) + 1) if idxs else 0
    return 0


def infer_v5_flags(payload) -> Tuple[bool, bool, int]:
    """推断 V5 扩展头开关 `(use_pointer_policy, use_card_scalars, ptr_dim)`（旧模型恒为 `(False, False, 64)`）。"""
    use_ptr = False
    use_card = False
    ptr_dim = 64
    if isinstance(payload, dict):
        use_ptr = bool(payload.get("use_pointer_policy", False))
        use_card = bool(payload.get("use_card_scalars", False))
        ptr_dim = int(payload.get("ptr_dim", 64))
        sd = JunqiNet.unwrap_state_dict(payload)
        if isinstance(sd, dict):
            if not use_ptr:
                use_ptr = any(str(k).startswith("pointer_policy_head.") for k in sd)
            if not use_card:
                use_card = any(str(k).startswith("card_value_head.") for k in sd)
            if use_ptr and "pointer_policy_head.q_proj.weight" in sd:
                ptr_dim = int(sd["pointer_policy_head.q_proj.weight"].shape[0])
    return use_ptr, use_card, ptr_dim


def infer_macro_wdl(payload) -> bool:
    """推断 V7 宏观胜和相变扩展开关 `use_macro_wdl`（旧模型恒为 `False`）。"""
    if isinstance(payload, dict):
        if payload.get("use_macro_wdl", False):
            return True
        sd = JunqiNet.unwrap_state_dict(payload)
        if isinstance(sd, dict):
            return any(str(k).startswith("macro_value_head.") for k in sd)
    return False


def infer_v8_arch(payload) -> bool:
    """推断 V8 动态边图全局交互与注意力价值池化开关 `use_v8_arch`（旧模型恒为 `False`）。"""
    if isinstance(payload, dict):
        if payload.get("use_v8_arch", False):
            return True
        sd = JunqiNet.unwrap_state_dict(payload)
        if isinstance(sd, dict):
            return any(
                str(k).startswith(("v8_global_attn.", "v8_value_attn_pool.", "v8_edge_policy_head."))
                for k in sd
            )
    return False


def build_opponent_net(payload, device: torch.device | str = "cpu"):
    """自博弈 Worker：由主进程传来的权重 payload 构造对手网络。

    载入失败返回 None（交由上层回落到 greedy / expert 分支），
    **绝不返回随机初始化的假对手**——那会让约 25% 的自博弈对局失去意义（R2）。
    """
    if payload is None:
        return None
    in_c, channels, num_blocks, val_out = infer_net_architecture(payload)
    attn_b = infer_attn_blocks(payload)
    use_ptr, use_card, ptr_dim = infer_v5_flags(payload)
    use_macro = infer_macro_wdl(payload)
    use_v8 = infer_v8_arch(payload)
    net = JunqiNet(in_channels=in_c, num_blocks=num_blocks, channels=channels,
                   scalar_skip=infer_scalar_skip(payload), attn_blocks=attn_b,
                   use_pointer_policy=use_ptr, use_card_scalars=use_card,
                   ptr_dim=ptr_dim, use_macro_wdl=use_macro, use_v8_arch=use_v8)
    if val_out == 1:
        net.value_head[6] = nn.Linear(128, 1)
    if not load_weights_into_net(net, payload, role="对手"):
        return None
    net.to(device)
    net.eval()
    return net


def _build_rl_optimizer(net: JunqiNet, lr: float, weight_decay: float = 1e-4,
                        freeze_scalar_skip: bool = True) -> torch.optim.Optimizer:
    """构造 P3 差异化参数组优化器：
    当模型携带已校准的 17 维全局标量旁路 (`scalar_skip=True`) 时，冻结 `value_scalar` 防漂移，
    并对空间 `value_head` 与 `card_value_head` 施加 0.5× 学习率与 2e-3 强正则，使其稳定维持校准。
    """
    has_skip = bool(getattr(net, "scalar_skip", False)) and freeze_scalar_skip
    if not has_skip:
        for p in net.parameters():
            p.requires_grad = True
        return torch.optim.AdamW(
            [{"params": list(net.parameters()), "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay}]
        )

    main_params, val_head_params = [], []
    for name, p in net.named_parameters():
        if name.startswith("value_scalar"):
            p.requires_grad = False
        elif name.startswith(("value_head", "card_value_head", "macro_value_head", "v8_value_attn_pool")):
            p.requires_grad = True
            val_head_params.append(p)
        else:
            p.requires_grad = True
            main_params.append(p)

    return torch.optim.AdamW([
        {"params": main_params, "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
        {"params": val_head_params, "lr": lr * 0.5, "lr_mult": 0.5, "weight_decay": 2e-3},
    ])


def warmstart_candidate(net: JunqiNet, optimizer, path: str, *, device,
                        lr: float, weight_decay: float = 1e-4,
                        freeze_scalar_skip: bool = False):
    """训练主循环热启动：把检查点权重载入**已存在**的 net。

    返回 (net, optimizer)。主干超参一致时就地载入并返回原对象，保证 optimizer
    与 net 仍然绑定；仅当检查点的主干超参与当前 net 不一致、无法就地载入时才
    重建网络，并**同时**重建 optimizer（缺一即回到 R1 的"权重零更新"缺陷）。
    """
    tmp = JunqiNet.load_from_file(path, device=device)
    same_arch = (tmp.in_channels == net.in_channels
                 and len(tmp.blocks) == len(net.blocks)
                 and tmp.in_conv[0].out_channels == net.in_conv[0].out_channels
                 and tmp.scalar_skip == net.scalar_skip
                 and int(getattr(tmp, "attn_blocks", 0)) == int(getattr(net, "attn_blocks", 0))
                 and bool(getattr(tmp, "use_pointer_policy", False)) == bool(getattr(net, "use_pointer_policy", False))
                 and bool(getattr(tmp, "use_card_scalars", False)) == bool(getattr(net, "use_card_scalars", False))
                 and bool(getattr(tmp, "use_macro_wdl", False)) == bool(getattr(net, "use_macro_wdl", False))
                 and bool(getattr(tmp, "use_v8_arch", False)) == bool(getattr(net, "use_v8_arch", False)))
    if same_arch and not (tmp.scalar_skip and freeze_scalar_skip):
        missing, unexpected = JunqiNet.load_state_dict_into(net, tmp.state_dict())
        real_missing = [k for k in missing
                        if not k.startswith(TOLERATED_MISSING_PREFIXES)]
        if real_missing or unexpected:
            print(f"⚠️ 热启动权重部分缺失（缺失 {len(real_missing)} 键、"
                  f"多余 {len(unexpected)} 键）：{path}", flush=True)
        net.to(device)
        return net, optimizer

    print(f"热启动源 {path} 架构配置（blocks={len(tmp.blocks)}, "
          f"channels={tmp.in_conv[0].out_channels}, scalar_skip={tmp.scalar_skip}, "
          f"freeze_scalar={freeze_scalar_skip}），构建候选网络与差异化优化器", flush=True)
    opt = (_build_rl_optimizer(tmp, lr=lr, weight_decay=weight_decay, freeze_scalar_skip=True)
           if freeze_scalar_skip
           else torch.optim.AdamW(tmp.parameters(), lr=lr, weight_decay=weight_decay))
    return tmp, opt


# --------------------------------------------------- 热启动基座的"实测"选择（P3 入口）
#
# 背景（2026-09-18 定证）：旧逻辑是"候选列表里第一个存在的文件就用"，其依据是
# train_rl 旧注释里的 **0.735 / 0.288** —— 该数是**跨版本泄漏值**（模型训于 p1_v2，
# 却在 p1_v3/test 上测）。而 `models/value_distilled_v2.pt` 已于 2026-09-17 21:56
# 被以新 `bc_best.pt` 为基座重建，诚实 val 平衡准确率只有 **0.3247（低于 1/3 随机）**。
#
# 为什么这不是"起点弱一点"而是必须先修：P3 的**认输加速**直接用 Value 头输出判定终局
# （根 Value <= -0.95 连续 8 次己方回合）。Value 头若无判别力，认输要么永不触发
# （回到判和主导、z=0 样本无信号），要么乱触发；且已实证认输标签进 Value 会形成
# 自证回路（首轮 500 局准确率 60% -> 16%）。P3 的两次准入失败（2026-09-01 全预测
# Draw、Epoch 6 Win 预测为 0）原因都是 Value 头塌缩。
#
# 故：基座改为**按同一探针的实测结果**选择，而不是按文件名顺序。

WARMSTART_BASE_CANDIDATES: Tuple[str, ...] = (
    "models/value_v5_scalar.pt",
    "models/p3_selfplay_best.pt",
    "models/dual_distill_v1.pt",
    "models/seedrun/scalar2027.pt",
    "models/seedrun/scalar2028.pt",
    "models/seedrun/scalar2029.pt",
    "models/bc_v5.pt",
    "models/bc_v5_value.pt",
)
# 顺序 = 血缘可信度（第一优先），不是分数排序。
#
# ① `value_v5_scalar.pt`（2026-09-18 第二十六批新增，**首选**）：
#    = p1_v5 上训练的 BC 主干 + **只训的 17 维公共信息标量旁路**（`--scalar-only`）。
#    实测（p1_v5/test）：平衡acc **0.4853** / MAE **0.4831** / AUC **0.8207**，无塌缩；
#    干净子集 AUC **0.9394**（旧基座 0.7863）。**多种子（4 seeds）全部过线**，
#    均值 0.4971 / 0.4878 / 0.8286 ⇒ 按"≥3 seed 均值"规则**就绪**（余量充足）。
#    同在 `models/seedrun/scalar2027~2029.pt`（同配方不同种子，作回退与证据）。
#    参考：纯子力差符号规则 acc 0.4276 / AUC 0.7014 —— 本基座在两项上都明显更强。
#    ⚠️ 认输区在 −0.95 下**触发 0 局**（安全方向：不会写错终局），故开跑仍建议 `--no-resign`。
#
# ② `bc_v5.pt` / `bc_v5_value.pt`（第二十四批）：主干只在 p1_v5/train 上训练过，
#    但过线余量极小（0.4515，仅 +0.0015 平衡acc），多种子复测 5 个 seed 仅 1 个过线
#    ⇒ 仅作回退。
#
# ③ 旧血统（p1_v2 等）的模型**不在本表**，见 `WARMSTART_LEGACY_PROBE_INVALID`。
# 顺序 = 血缘可信度（第一优先），不是分数排序（跨候选比分会选中血缘虚高的模型）。
# 为什么 `bc_v5.pt` 排第一（2026-09-18，新验收集 p1_v5 上线后重排）：
#   它是**标准流程**在修正后数据上的产物 ——
#   `python -m junqi train_bc --train-npz datasets/p1_v5/train.npz
#    --val-npz datasets/p1_v5/val.npz --out models/bc_v5.pt`（默认 select_metric=policy_top1），
#   主干只在 p1_v5/train 上训练过 ⇒ p1_v5/val 与 p1_v5/test 对它是**双重留出**，
#   验收数字无血缘混淆。实测（真实探针，p1_v5/test）：平衡acc **0.4515**（线 0.45）、
#   MAE **0.5177**（线 0.55）、AUC **0.7190**（线 0.70）、无塌缩 ⇒ **达标**。
# 其余候选的注意点：
#   · `bc_v5_value.pt`：同一次训练但按 Value 平衡acc 选（epoch 7）⇒ test acc 更高
#     (0.4578) 而 MAE 0.5733 **超线**，故排在后面；
#   · `value_v5_head_*.pt`：Value 头在 p1_v5 上重训，但**主干**来自旧语料
#     （bc_best / best），对 p1_v5/test 的 96 局有不同程度的"见过" ⇒ 分数含血缘虚高。
#     尤其 `value_v5_head_best.pt` 的主干（p1_v2 血统）在本测试集上策略 Top1 虚高到
#     52.90%，而没见过的 `bc_best`/`bc_v5` 只有 24.90%/27.23%。
#     ⚠️ 它们只是"过线"的回退候选，不要据其分数认为棋力更强。

# ⚠️ 探针结果对这些模型**无效**，故不进入自动候选表。三组独立证据：
#
# 1) `models/best.pt`（p1_v2 血统）：本探针集 `p1_v3/test` 与其训练语料**状态级重叠
#    83.3%**（同一批 1072 局 `.sav` 反复重导出）。实测：三个 p1_v3 血统候选在探针上
#    为 0.361 / 0.318 / 0.354，而 p1_v2 血统的 `models/best.pt` 却是 **0.735 / 0.288**
#    —— 与旧注释那句"实测 0.735 / 0.288"**逐位吻合**，正是那次污染测量。
#
# 2) `models_b3/*`、`models_b3opp/*`（2026-09-18 定证）：其 `candidate_latest.pt` 探针
#    0.6232 / 0.6080 看似达标，但**参数逐位比较**证明主干 + 策略头 + aux_head 与
#    `models/best.pt` **完全相同**（51/58 张量逐位相等，仅 value_head 不同），
#    即 Value 头拟合在一份 **p1_v2 血统主干**上。血统链已闭环：运行日志
#    （`reports/trainrl_b3_adaptive.log:7` 等）记录"从 value_distilled_v2.pt 热启动"，
#    而 09-14 当时该文件就是 p1_v2 血统那份（`value_distilled_v2_legacy_20260913.pt`
#    与 `best.pt` **106/106 张量逐位相同**），09-17 才被覆盖。
#
# 3) 🔴 **根因已定位并修复（2026-09-18 第二轮）**：上面 ①② 说的"探针虚高"背后是
#    一个**标签参考系 bug**，不是模型问题 —— `junqi/dataset.py` 旧实现写的是
#    `val_class = 0 if final_winner == st.turn else 2`，把 `list.cfg` 的 P1/P2 索引
#    直接与**引擎座位号**比较；而引擎恒从 seat 0 起走、`state.apply` 的"首翻定色"
#    让 seat 0 ≡ **该文件先手方**，故约一半对局的标签整体写反。
#    定证（`scratch/p3_label_frame_decision.py`，用"前 6 行公开状态哈希序列"把 npz 局段
#    精确配回 .sav 文件 —— 注意 split_files 的**顺序**与 npz 行顺序不同，按文件名顺序
#    硬配会得到错误结论；对照 4 种候选参考系）：
#      按颜色（P1≡码段1-12='r'）⇒ test/val/train 子力方向 AUC 0.7602/0.8501/0.7820，
#                                 与引擎自身终局判定 **63/63** 一致；
#      按座位号（旧实现）      ⇒ 0.2946/0.5675/0.5396，仅 34/63 一致。
#    修复后重导出 `datasets/p1_v5`（同一批 96 局冻结 test，leak_free），纯子力差特征
#    在本验收集上 AUC = **0.7605**（旧集 0.2946 反转）。
#
#    在**修正后的** p1_v5/test 上，本表 7 个模型与其它旧候选**依然全部不达标**
#    （多数栽在 MAE 或 AUC 线上：`best.pt` 0.4972 acc / MAE 0.6051 / AUC 0.4374），
#    故"不得进自动候选表"的结论不变 —— 但理由从"探针不可信"变成"探针可信，
#    它们确实不健康"。
#
# ⇒ 结论：这些模型只能 `--base` 显式指定（会给旧血统告警）。
WARMSTART_LEGACY_PROBE_INVALID: Tuple[str, ...] = (
    "models/best.pt",
    "models_b3/candidate_latest.pt",
    "models_b3/_candidate_gate.pt",
    "models_b3/best.pt",
    "models_b3opp/candidate_latest.pt",
    "models_b3opp/_candidate_gate.pt",
    "models_b3opp/best.pt",
)


def select_warmstart_base(candidates, probe, *, require_healthy: bool = False,
                          require_resign_safe: bool = False):
    """按**实测** Value 健康度在候选基座中选一个。

    `probe(path) -> dict | None`：None 表示该文件不可加载；否则须含
    `balanced_acc` / `mae` / `collapse_warning` / `accepted` / `detail`。
    真实实现由 `_probe_base_value_health` 提供，单测注入 stub 即可离线验证。

    选取策略：按 `candidates` 顺序逐个实测，**首个达标者即采用并提前退出**
    （探针要跑 9,381 条留出样本，提前退出是必要的成本控制；顺序即优先级，
    故意把"蒸馏产物"排在"BC 裸模型"之前）。

    ⚠️ **为什么"无达标者"时按顺序取第一个，而不是取准确率最高的那个**：
    跨候选按分数排序在本工程历史上被**血缘混淆**反复坑过：某个候选的主干若在
    评测集所属的对局上训练过（各版本语料都由同一批 1072 局 `.sav` 重导出，
    只是切分不同），它的分数会系统性虚高。实测（2026-09-18）：`best.pt` 血统的
    主干在 p1_v5/test 上策略 Top1 虚高到 52.90%，而从未见过这批对局的
    `bc_best`/`bc_v5` 只有 24.90%/27.23%。
    故：**只用逐候选的通过/不通过判定，不用跨候选的准确率排序**；
    候选表的顺序编码"血缘可信度"（主干只在当前验收集训练集上训过的排最前）。

    若无达标者：`require_healthy=True` 时抛 `RuntimeError`；否则退化为
    "顺序上第一个可加载的候选"，并把该退化事实写进返回的 report
    （调用方负责强告警）。

    返回 `(chosen_path | None, report)`。report 每项含 `exists` / `skipped` /
    `accepted` / `balanced_acc` / `mae` / `collapse_warning`，
    未探到的候选标 `skipped=True`（提前退出的那些），便于打印对照表与事后审计。
    """
    report: List[Dict[str, Any]] = []
    first_usable: Optional[str] = None

    for idx, path in enumerate(candidates):
        if not os.path.exists(path):
            report.append({"path": path, "exists": False, "skipped": True})
            continue

        health = probe(path)
        if health is None:
            report.append({"path": path, "exists": True, "skipped": False,
                           "accepted": False, "error": "无法加载"})
            continue

        row = {
            "path": path,
            "exists": True,
            "skipped": False,
            "accepted": bool(health.get("accepted")),
            "balanced_acc": float(health.get("balanced_acc", 0.0)),
            "mae": float(health.get("mae", float("inf"))),
            "auc": float(health.get("auc", 0.0) or 0.0),
            "collapse_warning": bool(health.get("collapse_warning")),
            "resign": health.get("resign"),
            "resign_safe": health.get("resign_safe"),
            "resign_detail": str(health.get("resign_detail", "")),
            "detail": str(health.get("detail", "")),
        }
        # 硬门槛开启时，"达标"含认输安全（默认不含：见 VALUE_RESIGN_MIN_PRECISION 注释）
        row["accepted"] = bool(row["accepted"]) and (
            bool(row.get("resign_safe")) if require_resign_safe else True)
        report.append(row)

        if row["accepted"]:
            # 提前退出，但**仍把未探候选记为 skipped**：否则 report 会缺行，
            # 打印出来的对照表看起来像"候选表就这么短"，掩盖了被省略的条目。
            for rest in candidates[idx + 1:]:
                report.append({"path": rest, "exists": os.path.exists(rest),
                               "skipped": True})
            _print_warmstart_report(report, len(candidates))
            return path, report

        if first_usable is None:
            first_usable = path

    _print_warmstart_report(report, len(candidates))

    if first_usable is None:
        msg = ("无任何可用的热启动基座（候选文件都不存在或均无法加载）。"
               "请先运行 distill_value 或提供 --base。")
        if require_healthy:
            raise RuntimeError(msg)
        print(f"⚠️ {msg}", flush=True)
        return None, report

    if require_healthy:
        raise RuntimeError(
            f"--require-healthy-base 已开启，但没有基座通过 Value 验收"
            f"（线：平衡acc ≥ {VALUE_ACCEPT_BALANCED_ACC}、MAE < {VALUE_ACCEPT_MAE}、"
            f"AUC ≥ {VALUE_ACCEPT_AUC}、无塌缩"
            + (f"、且认输精度 ≥ {VALUE_RESIGN_MIN_PRECISION}" if require_resign_safe
               else "") + f"）。"
            f"已探候选均未达标，顺序上第一个可用者为 {first_usable}。"
            f"\nℹ️ 验收集自 2026-09-18 起为 {ANCHOR_VAL_DIR}/test（颜色参考系标签）。"
            f"若候选表里的新基座也全部不达标，可用同一命令重建一个：\n"
            f"  python -m junqi train_bc --train-npz {ANCHOR_VAL_DIR}/train.npz "
            f"--val-npz {ANCHOR_VAL_DIR}/val.npz --out <新基座>.pt "
            f"--select-metric value_balacc\n"
            f"确需强行走旧基座时，用 --base 显式指定并自行承担风险。")
    return first_usable, report


def _print_warmstart_report(report: List[Dict[str, Any]], total: int) -> None:
    """打印基座候选的实测对照表（不判定，只呈现证据）。"""
    print(f"热启动基座实测对照（Value 探针 = {ANCHOR_VAL_DIR}/test 独立留出集）：", flush=True)
    for row in report:
        if row.get("skipped"):
            state = "未探测（已提前退出）" if row.get("exists") else "文件不存在"
        elif row.get("error"):
            state = f"❌ {row['error']}"
        else:
            mark = "✅达标" if row.get("accepted") else "❌未达标"
            state = (f"{mark} 平衡acc={row['balanced_acc']:.3f} "
                     f"MAE={row['mae']:.3f} "
                     f"AUC={float(row.get('auc') or 0.0):.3f} "
                     f"塌缩={row['collapse_warning']}")
            r = row.get("resign")
            if isinstance(r, dict):
                prec = r.get("precision")
                state += (f" | 认输: 触发 {r.get('fired', 0)} 局 "
                          f"精度 {'—' if prec is None else f'{prec * 100:.0f}%'}"
                          f"{'✅安全' if row.get('resign_safe') else ' ⚠️不安全'}")
        print(f"    {row['path']:38s} {state}", flush=True)
    probed = sum(1 for r in report if not r.get("skipped"))
    if probed < total:
        print(f"    （提前退出：已探 {probed}/{total}，其余未探）", flush=True)


def _probe_base_value_health(path: str, device: str) -> Optional[dict]:
    """实测某候选基座的 Value 健康度。

    **在独立的新网络实例上探测**，绝不触碰训练主循环正在用的 net/optimizer
    —— R1 的教训是"重新绑定 net 会让 optimizer 脱钩、权重零更新"。

    任何异常都吞掉并返回 None（由调用方标记该候选不可用），**不让一个坏文件炸掉
    整个训练启动**。这里刻意捕获宽泛的 `Exception`：损坏/异构的 `.pt`
    可以抛出任意类型（实测 `_pickle.UnpicklingError`、`EOFError`、
    `RuntimeError`、`zipfile.BadZipFile` 都会出现），逐个列举必然漏。
    `Exception` 不含 `KeyboardInterrupt`/`SystemExit`，故不会吞掉中断。
    """
    try:
        scratch = JunqiNet.load_from_file(path, device=device)
        scratch.eval()
        with torch.no_grad():
            health = probe_value_health(scratch, device)
    except Exception as exc:            # noqa: BLE001 —— 边界处刻意兜底，理由见上
        print(f"⚠️ [基座探测] {path} 不可用：{type(exc).__name__}: {exc}", flush=True)
        return None

    ok, detail = value_acceptance(health)
    r_ok, r_detail = resign_safety(health)
    out = dict(health)
    out["accepted"] = ok
    out["detail"] = detail
    out["resign_safe"] = r_ok
    out["resign_detail"] = r_detail
    return out


# ------------------------------------------------------------- 模块级多进程 Worker

def is_high_tension_state(state: GameState) -> bool:
    """纯公共态高张力战术局面检测（零暗子窥探）：
    识别「明炸弹与己方司令/军长同场」、「己方司令/军长裸露营外」或「存在高价值吃子交锋」的关键回合，
    供 KataGo 式 Playout Cap Randomization 定向倾斜超深树搜索预算。
    """
    from .rules import Rank, is_camp
    my = state.my_color()
    if my is None:
        return False
    enemy_bomb_open = False
    my_apex_open = False
    my_apex_exposed = False
    for pos, pc in state.board.items():
        if not pc.revealed:
            continue
        if pc.color != my and pc.rank == Rank.ZHA:
            enemy_bomb_open = True
        elif pc.color == my and pc.rank in (Rank.SI, Rank.JUN):
            my_apex_open = True
            if not is_camp(pos):
                my_apex_exposed = True
    if my_apex_exposed or (enemy_bomb_open and my_apex_open):
        return True
    for a in state.legal_actions():
        if a.kind == "move":
            tgt = state.board.get(a.to)
            if tgt is not None and tgt.revealed and tgt.color != my:
                if tgt.rank in (Rank.SI, Rank.JUN, Rank.SHI, Rank.LV, Rank.ZHA, Rank.QI):
                    return True
    return False


def sample_multi_contempt_pair(
    base_contempt: float,
    levels: Tuple[float, ...] | List[float] | None,
    rng: random.Random,
) -> Tuple[float, float]:
    """为一对自博弈对局抽样多档激进度组合 `(c_a, c_b)`（纯函数，可单测）。
    - 若未配置 `levels`，退化为对称 `(base_contempt, base_contempt)`；
    - 60% 抽对称档位 `(c, c)`（覆盖稳健 0.0 / 均衡 / 锐利破和），
      40% 抽高低对抗档位 `(c_hi, c_lo)`，迫使模型同时磨炼攻坚破垒与逆风守和；
    - 镜像双局中 A/B 互换 `(c_a, c_b)` 与 `(c_b, c_a)`，保证双方先手/激进度期望 100% 对称无偏。
    """
    if not levels:
        c = float(base_contempt)
        return c, c
    clean = sorted({max(0.0, min(0.45, float(x))) for x in levels})
    if not clean:
        c = float(base_contempt)
        return c, c
    if len(clean) == 1 or rng.random() < 0.60:
        c = rng.choice(clean)
        return c, c
    return clean[-1], clean[0]


def _sample_selfplay_start(
    rng: random.Random,
    cfg: RuleConfig,
    *,
    micro_prob: float = 0.0,
    strategic_prob: float = 0.0,
    curriculum_prob: float = 0.0,
    midgame_prob: float = 0.0,
) -> Tuple[GameState, RuleConfig]:
    """抽取单局或同阵镜像双局共享的起始盘面与对应规则配置（100% 保持原分布）。"""
    r_start = rng.random()
    if micro_prob > 0 and r_start < micro_prob:
        from .micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
        from .state import mirror_state
        track = ALL_MICRO_TRACKS[rng.randrange(len(ALL_MICRO_TRACKS))]
        st = gen_micro_scenario(track, rng, cfg=cfg)
        if rng.random() < 0.5:
            st = mirror_state(st)
        return st, cfg
    if strategic_prob > 0 and r_start < micro_prob + strategic_prob:
        from .strategic_sandbox import sample_strategic_curriculum_state
        official_cfg = RuleConfig()
        st, _strat_tag = sample_strategic_curriculum_state(rng, cfg=official_cfg)
        return st, official_cfg
    if curriculum_prob > 0 and r_start < micro_prob + strategic_prob + curriculum_prob:
        mb = rng.uniform(-0.6, 0.6)
        fortress_flag = rng.random() < 0.5 and abs(mb) < 0.3
        st = gen_endgame(
            rng, cfg,
            material_balance=mb,
            hidden_k=rng.randint(2, 5),
            my_engineers=rng.randint(0, 1),
            opp_engineers=0 if fortress_flag else rng.randint(0, 1),
            fortress=fortress_flag,
        )
        return st, cfg
    if midgame_prob > 0 and r_start < micro_prob + strategic_prob + curriculum_prob + midgame_prob:
        starts = _load_midgame_starts()
        st = None
        if starts:
            try:
                cand = GameState.from_json(rng.choice(starts), cfg)
                if not cand.is_terminal() and cand.legal_actions():
                    if cand.hidden_positions():
                        cand = cand.instantiate(cand.sample_world(rng, reveal=False))
                    st = cand
            except (ValueError, KeyError):
                st = None
        if st is None:
            st = deal(rng, cfg)
        return st, cfg
    return deal(rng, cfg), cfg


def _selfplay_worker_chunk(job_args):
    """子进程任务：执行 n_games 局自对弈（支持残局课程采样、中盘注入、真 PCR、同阵镜像双局与多档 Contempt）。
    P0 修复（§3.1.5）：子进程内所有随机源由 base_seed 统一派生。
    """
    (net_dict, opp_net_dict, n_games, sims, c_puct, device_str,
     base_seed, cur_prob, mid_prob, resign_enabled, opp_mix,
     mcts_batch_size, opp_net_tag, *extra_args) = job_args
    contempt = float(extra_args[0]) if len(extra_args) > 0 else 0.0
    focal_sims = int(extra_args[1]) if len(extra_args) > 1 else 0
    focal_prob = float(extra_args[2]) if len(extra_args) > 2 else 0.0
    micro_prob = float(extra_args[3]) if len(extra_args) > 3 else 0.0
    draw_policy_max_quiet = int(extra_args[4]) if len(extra_args) > 4 else DRAW_POLICY_MAX_QUIET
    asym_prob = float(extra_args[5]) if len(extra_args) > 5 else 0.0
    early_dead_draw = bool(extra_args[6]) if len(extra_args) > 6 else True
    use_gumbel = bool(extra_args[7]) if len(extra_args) > 7 else False
    tactical_leaf_qsearch = bool(extra_args[8]) if len(extra_args) > 8 else False
    strategic_prob = float(extra_args[9]) if len(extra_args) > 9 else 0.0
    official_rules = bool(extra_args[10]) if len(extra_args) > 10 else False
    elite_expert = bool(extra_args[11]) if len(extra_args) > 11 else False
    fast_sims = int(extra_args[12]) if len(extra_args) > 12 else 0
    paired_antithetic = bool(extra_args[13]) if len(extra_args) > 13 else False
    explore_branch_prob = float(extra_args[14]) if len(extra_args) > 14 else 0.0
    explore_branch_max_ply = int(extra_args[15]) if len(extra_args) > 15 else 28
    multi_contempt_levels = tuple(extra_args[16]) if len(extra_args) > 16 and extra_args[16] else ()
    speed_tiebreak = float(extra_args[17]) if len(extra_args) > 17 else 0.0
    expert_depth = int(extra_args[18]) if len(extra_args) > 18 else 3
    expert_time_ms = int(extra_args[19]) if len(extra_args) > 19 else 45
    assigned_pair_u = list(extra_args[20]) if len(extra_args) > 20 and extra_args[20] is not None else None
    torch.set_num_threads(1)
    random.seed(base_seed)
    np.random.seed(base_seed % (2 ** 32))
    torch.manual_seed(base_seed % (2 ** 31))
    device = torch.device(device_str)
    if elite_expert:
        from .nnue import ensure_default_nnue_loaded
        ensure_default_nnue_loaded()

    # 支持单卡集中推理槽位代理（int 槽位号 -> RemoteJunqiNet）与常规字典载入双模式
    if isinstance(net_dict, int):
        from .gpu_infer_server import RemoteJunqiNet
        net0 = RemoteJunqiNet(slot_id=net_dict)
    else:
        net0 = build_opponent_net(net_dict, device)
        if net0 is None:
            raise RuntimeError("自博弈 Worker 无法载入候选网络权重，终止该 worker")

    if isinstance(opp_net_dict, int):
        from .gpu_infer_server import RemoteJunqiNet
        net1 = RemoteJunqiNet(slot_id=opp_net_dict) if opp_net_dict >= 0 else None
    else:
        net1 = build_opponent_net(opp_net_dict, device)

    all_p_samples = []
    all_v_samples = []
    opp_counter = Counter()
    game_records = []

    def _build_opp(opp_type: str, seed_i: int):
        opp_strat = None
        target_net1 = None
        if opp_type == "best":
            target_net1 = net1
        elif opp_type == "expert":
            from .selfplay import ExpertStrategy
            if elite_expert:
                from .config import EvalWeights
                opp_strat = ExpertStrategy(
                    depth=max(2, expert_depth),
                    time_limit_ms=max(20, expert_time_ms),
                    weights=EvalWeights(nnue_weight=0.40),
                    seed=seed_i,
                )
            else:
                opp_strat = ExpertStrategy(depth=2, seed=seed_i)
        elif opp_type == "greedy":
            from .selfplay import AgentStrategy
            opp_strat = AgentStrategy(depth=0, samples=4, seed=seed_i)
        elif opp_type == "random":
            from .selfplay import RandomStrategy
            opp_strat = RandomStrategy()
        return target_net1, opp_strat

    eff_game_cfg = RuleConfig() if official_rules else GENERATION_CFG

    if paired_antithetic and n_games >= 2:
        n_pairs = n_games // 2
        rng_worker = random.Random(base_seed * 2654435761 % (2 ** 32))
        if assigned_pair_u is not None and len(assigned_pair_u) >= n_pairs:
            strat_u = [float(x) for x in assigned_pair_u[:n_pairs]]
        else:
            strat_u = [(p_i + rng_worker.random()) / float(n_pairs) for p_i in range(n_pairs)]
            rng_worker.shuffle(strat_u)

        for p_i in range(n_pairs):
            pair_seed = base_seed + p_i * 2
            rng_pair = random.Random(pair_seed * 10007 + 7)
            opp_type = opponent_type_for(strat_u[p_i], net1_available=net1 is not None, mix=opp_mix)
            shared_st, shared_cfg = _sample_selfplay_start(
                rng_pair, eff_game_cfg,
                micro_prob=micro_prob, strategic_prob=strategic_prob,
                curriculum_prob=cur_prob, midgame_prob=mid_prob,
            )
            c_hi, c_lo = sample_multi_contempt_pair(contempt, multi_contempt_levels, rng_pair)
            is_asym = (
                asym_prob > 0.0
                and opp_type in ("mirror", "best")
                and rng_pair.random() < asym_prob
            )
            eff_sims0 = max(int(focal_sims), int(round(sims * 1.5))) if is_asym else sims
            eff_opp_sims = max(32, int(sims) // 2) if is_asym else None
            collect_val = (opp_type in ("mirror", "best")) and (not is_asym)

            for leg in (0, 1):
                seed_leg = pair_seed + leg
                eff_cand_seat = leg
                target_net1, opp_strat = _build_opp(opp_type, seed_leg)
                opp_counter[opp_type] += 1
                if opp_type == "best":
                    opp_counter[opp_net_tag] += 1
                if is_asym:
                    opp_counter["asym_breakout"] += 1
                    c_cand = min(0.45, float(c_hi) + 0.12)
                    c_opp = 0.0
                else:
                    # 对称互换激进度配对：leg 0 (c_hi vs c_lo), leg 1 (c_lo vs c_hi)，保证双局期望完全无偏
                    c_cand = c_hi if leg == 0 else c_lo
                    c_opp = c_lo if leg == 0 else c_hi
                eff_fast_sims = 0 if is_asym else (
                    max(32, int(fast_sims)) if (fast_sims > 0 and opp_type == "expert") else fast_sims
                )
                p_samples, v_samples, pub_v_samples, game_record = play_selfplay_game(
                    net0, net1=target_net1, opp_strategy=opp_strat,
                    sims=eff_sims0, c_puct=c_puct, device=device_str,
                    cfg=shared_cfg,
                    seed=seed_leg, curriculum_prob=0.0, midgame_prob=0.0,
                    resign_enabled=resign_enabled,
                    mcts_batch_size=mcts_batch_size,
                    collect_value=collect_val,
                    contempt=c_cand,
                    focal_sims=focal_sims if not is_asym else 0,
                    focal_prob=focal_prob if not is_asym else 0.0,
                    micro_prob=0.0,
                    draw_policy_max_quiet=draw_policy_max_quiet,
                    opp_sims=eff_opp_sims,
                    opp_contempt=c_opp,
                    early_dead_draw=early_dead_draw,
                    use_gumbel=use_gumbel,
                    tactical_leaf_qsearch=tactical_leaf_qsearch,
                    strategic_prob=0.0,
                    cand_seat=eff_cand_seat,
                    init_state=shared_st.copy(),
                    init_cfg=shared_cfg,
                    fast_sims=eff_fast_sims,
                    explore_branch_prob=explore_branch_prob,
                    explore_branch_max_ply=explore_branch_max_ply,
                    speed_tiebreak=speed_tiebreak,
                )
                game_record["pair_id"] = pair_seed
                game_record["cand_seat"] = eff_cand_seat
                game_record["opp_type"] = opp_type
                game_record["contempt_cand"] = round(c_cand, 3)
                game_record["contempt_opp"] = round(c_opp, 3)
                all_p_samples.extend(p_samples)
                all_v_samples.extend(v_samples)
                all_v_samples.extend(pub_v_samples)
                game_records.append(game_record)
        rem_start = n_pairs * 2
    else:
        rem_start = 0

    for i in range(rem_start, n_games):
        seed = base_seed + i
        rng_game = random.Random(seed * 10007 + 7)
        opp_type = opponent_type_for(rng_game.random(), net1_available=net1 is not None,
                                     mix=opp_mix)
        target_net1, opp_strat = _build_opp(opp_type, seed)
        opp_counter[opp_type] += 1
        if opp_type == "best":
            opp_counter[opp_net_tag] += 1      # best_released / best_snapshot（P3/B1）

        c_a, c_b = sample_multi_contempt_pair(contempt, multi_contempt_levels, rng_game)
        is_asym = (
            asym_prob > 0.0
            and opp_type in ("mirror", "best")
            and rng_game.random() < asym_prob
        )
        eff_sims0 = max(int(focal_sims), int(round(sims * 1.5))) if is_asym else sims
        eff_contempt0 = min(0.45, float(c_a) + 0.12) if is_asym else c_a
        eff_opp_sims = max(32, int(sims) // 2) if is_asym else None
        eff_opp_contempt = 0.0 if is_asym else (c_b if multi_contempt_levels else None)
        if is_asym:
            opp_counter["asym_breakout"] += 1

        collect_val = (opp_type in ("mirror", "best")) and (not is_asym)
        eff_cand_seat = (seed & 1) if (official_rules or elite_expert) else 0
        p_samples, v_samples, pub_v_samples, game_record = play_selfplay_game(
            net0, net1=target_net1, opp_strategy=opp_strat,
            sims=eff_sims0, c_puct=c_puct, device=device_str,
            cfg=eff_game_cfg,
            seed=seed, curriculum_prob=cur_prob, midgame_prob=mid_prob,
            resign_enabled=resign_enabled,
            mcts_batch_size=mcts_batch_size,
            collect_value=collect_val,
            contempt=eff_contempt0,
            focal_sims=focal_sims if not is_asym else 0,
            focal_prob=focal_prob if not is_asym else 0.0,
            micro_prob=micro_prob,
            draw_policy_max_quiet=draw_policy_max_quiet,
            opp_sims=eff_opp_sims,
            opp_contempt=eff_opp_contempt,
            early_dead_draw=early_dead_draw,
            use_gumbel=use_gumbel,
            tactical_leaf_qsearch=tactical_leaf_qsearch,
            strategic_prob=strategic_prob,
            cand_seat=eff_cand_seat,
            fast_sims=0 if is_asym else (
                max(32, int(fast_sims)) if (fast_sims > 0 and opp_type == "expert") else fast_sims
            ),
            explore_branch_prob=explore_branch_prob,
            explore_branch_max_ply=explore_branch_max_ply,
            speed_tiebreak=speed_tiebreak,
        )
        game_record["cand_seat"] = eff_cand_seat
        game_record["opp_type"] = opp_type
        all_p_samples.extend(p_samples)
        all_v_samples.extend(v_samples)
        all_v_samples.extend(pub_v_samples)
        game_records.append(game_record)

    return all_p_samples, all_v_samples, opp_counter, game_records


# ------------------------------------------------------------- 门控评测（P0 重设计，§3.1.4 / §7）
#
# 旧版门控（40 局同模型镜像、温度 0、无阶段拆分）在和棋密集规则下完全失去区分度。
# 新门控：候选模型 vs 已发布 best，在三套固定评测集 + 随机完整发牌上对抗，
# 先后手各半、固定种子（跨轮可比），按阶段拆分胜/和/负与终局原因，
# 用 Wilson 区间判定晋升；另附 vs search2 参考对抗（仅记录，不阻塞晋升）。
# 正式晋级建议将 --eval-games 提到 ≥ 200/阶段（§7 协议）；默认值为逐轮快速门控。

GATE_STAGES = ("opening", "midgame", "endgame")
_EVAL_SET_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_sets")


def wilson_lower_bound(successes: float, n: int, z: float = 1.96) -> float:
    """Wilson 分数区间下界（广义：successes 可为小数，如 胜局数 + 0.5×和局数）。"""
    if n <= 0:
        return 0.0
    p = min(1.0, max(0.0, successes / n))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return max(0.0, centre - half)


def elo_update_from_score(opponent_elo: float, score_rate: float,
                          n_games: int) -> float:
    """按标准 Elo 公式把"对基准的得分率"换算成新的等级分（纯函数，可单测）。

    C9 修复（2026-09-15）：原实现是与对手等级分无关的线性随机游走
    （按得分率偏移固定 16 分、且与样本量无关），却被当成 Elo 写进
    elo_history.jsonl，任何人都无法据此判断"这一轮到底强了多少"。

    现在用标准换算：new = r_opp + 400 * log10(s / (1 - s))，
    其中 s 为候选对已发布基准的得分率（胜 1 / 和 0.5 / 负 0 口径）。
    s 会被夹到 [1/(n+1), n/(n+1)]，保证样本量小或全胜/全负时不产生 ±inf。
    """
    n = max(1, int(n_games))
    lo, hi = 1.0 / (n + 1), float(n) / (n + 1)
    s = min(max(float(score_rate), lo), hi)
    return float(opponent_elo) + 400.0 * math.log10(s / (1.0 - s))


def _stage_score(s: dict) -> Tuple[float, int]:
    n = s["wins"] + s["draws"] + s["losses"]
    return ((s["wins"] + 0.5 * s["draws"]) / n if n else 0.0), n


def decide_promotion(stage_stats: Dict[str, dict],
                     min_stage_score: float = 0.30,
                     ref_score: Optional[float] = None,
                     prev_ref_score: Optional[float] = None,
                     strict_stages: bool = False,
                     value_health: Optional[dict] = None) -> Tuple[bool, str]:
    """晋升判定（纯函数，可单测）。stage_stats: {阶段名: {wins,draws,losses,reasons}}，
    必须含 "overall"。晋升条件（全部满足）：
      1. 整体得分 ≥0.5 且“不败率（胜+和）”Wilson 下界 ≥0.5（整体不显著退化）；
      2. 任一阶段得分不低于 min_stage_score（无严重退化）；
      3. S1 修订：**整体得分**的 Wilson 下界 >0.5（统计显著改善）。
         原“任一子阶段下界 >0.5”在快速门控样本量（每阶段 ≤32 局）下需得分 ≥0.75，
         数学上不可达，构成“永不晋升→池永不扩张”死锁；仅在正式晋升协议（每场景 ≥200 局）
         时通过 strict_stages=True 恢复子阶段显著性要求；
      4. S1 新增：若跑了参考对抗（ref_score 非 None），要求 ref_score ≥0.5 且不低于上轮；
         未跑参考对抗时跳过该检查。stage_stats 内的 "ref_vs_search2" 条目仅作记录。"""
    overall = stage_stats.get("overall")
    if not overall:
        return False, "缺少 overall 统计"
    if value_health is not None:
        v_ok, v_detail = value_acceptance(value_health)
        if not v_ok:
            return False, f"Value 健康度硬门槛否决（{v_detail}）"
    _skip = {"overall", "ref_vs_search2"}
    o_score, o_n = _stage_score(overall)
    nonloss_lower = wilson_lower_bound(overall["wins"] + overall["draws"], o_n)
    if o_score < 0.5 or nonloss_lower < 0.5:
        return False, (f"整体退化风险（得分={o_score:.3f}，"
                       f"不败 Wilson 下界={nonloss_lower:.3f}）")
    for name, s in stage_stats.items():
        if name in _skip:
            continue
        sc, n = _stage_score(s)
        if n == 0:
            continue                     # 未评测的阶段不参与退化判定
        if sc < min_stage_score:
            return False, f"阶段 {name} 严重退化（得分={sc:.3f} < {min_stage_score}）"
    overall_lower = wilson_lower_bound(o_score * o_n, o_n)
    if overall_lower <= 0.5:
        return False, (f"整体得分 Wilson 下界={overall_lower:.3f} ≤ 0.5，"
                       f"无统计显著改善（得分={o_score:.3f}，n={o_n}）")
    if strict_stages:
        improved = [name for name, s in stage_stats.items()
                    if name not in _skip
                    for sc, n in [_stage_score(s)]
                    if n > 0 and wilson_lower_bound(sc * n, n) > 0.5]
        if not improved:
            return False, "正式协议：无阶段出现统计显著改善"
    if ref_score is not None:
        if ref_score < 0.5:
            return False, f"参考对抗不达标（ref_vs_search2={ref_score:.3f} < 0.5）"
        if prev_ref_score is not None and ref_score < prev_ref_score:
            return False, (f"参考对抗退化（ref_vs_search2={ref_score:.3f} "
                           f"< 上轮 {prev_ref_score:.3f}）")
    detail = f"整体得分={o_score:.3f}，Wilson 下界={overall_lower:.3f}"
    if ref_score is not None:
        detail += f"，ref_vs_search2={ref_score:.3f}"
    return True, detail


def inloop_gate_decision(stage_stats: Dict[str, dict],
                         inloop_gate_promote: bool = False,
                         ref_score: Optional[float] = None,
                         prev_ref_score: Optional[float] = None,
                         value_health: Optional[dict] = None) -> Tuple[bool, str]:
    """轮内门控晋级判定（纯函数，可单测）。

    批次 1b（2026-09-14）默认行为：**只记录、不判定**。理由——轮内门控 n=16 时
    "整体得分 Wilson 下界 > 0.5" 需要得分率 ≥0.75（约 +191 Elo）才有显著性，
    对每轮 +10~30 Elo 的真实进步完全无功效，据此晋升等于用噪声改发布模型。
    正式晋级协议：`python -m junqi gate --model-a <候选> --model-b models/best.pt --seeds 100 --promote-to-best`（配对同牌 + Wilson + 三元 SPRT，n=200）。
    回滚：inloop_gate_promote=True 恢复旧行为（同时强制接入 Value 健康度否决门）。
    """
    if not inloop_gate_promote:
        ov = stage_stats.get("overall") or {}
        n = ov.get("wins", 0) + ov.get("draws", 0) + ov.get("losses", 0)
        return False, (f"轮内门控仅记录（n={n}，无统计功效）；"
                       f"晋升须经正式 SPRT 门控 --promote-to-best")
    return decide_promotion(stage_stats, ref_score=ref_score,
                            prev_ref_score=prev_ref_score,
                            value_health=value_health)


def check_circuit_breaker(
    *,
    loss_vals: Tuple[float, ...],
    reason_mix: Dict[str, float],
    decisive_games: int,
    n_games: int,
    mix_dev_pp: Dict[str, float],
    health: Dict[str, Any],
    baseline_health: Optional[Dict[str, Any]] = None,
    prev_state: Optional[Dict[str, Any]] = None,
    rep_trip_limit: float = 0.10,
    rep_consec_limit: float = 0.05,
) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    """P4.4 长期挂机训练自动熔断纯判定函数（对齐 docs/05-ExecutionPlans/P4_EXECUTION_PLAN.md 熔断表）。

    返回: `(tripped, triggers, warnings, next_state)`
    监控 7 项指标：
      1. 工程正确性：Loss 含 NaN / Inf 立即熔断；
      2. repetition 占比：单轮 >=rep_consec_limit 告警；单轮 >=rep_trip_limit 或连续两轮 >=rep_consec_limit 熔断；
      3. Value 单类预测占比：>=80% 告警；>=90% 熔断；
      4. Value MAE 恶化（相对启动基线）：上升 >0.02 告警；上升 >0.05 熔断；
      5. Value 平衡准确率退化（相对启动基线）：下降 >2pp 告警；下降 >5pp 熔断；
      6. Win/Loss 学习信号：单轮决胜局=0 告警；连续两轮决胜局=0 熔断；
      7. 对手实际占比偏差：>5pp 告警；大样本轮次（n_games>=120）>10pp（小样本自适应 3σ 容差）熔断。
    """
    triggers: List[str] = []
    warnings: List[str] = []
    prev = prev_state or {}

    if any(not math.isfinite(float(v)) for v in loss_vals):
        triggers.append(f"工程异常：训练损失出现非有限值 {loss_vals}")

    rep_rate = float(reason_mix.get("repetition", 0.0))
    prev_rep_high = bool(prev.get("rep_ge_5pct", False))
    if rep_rate >= rep_trip_limit:
        triggers.append(f"循环判和率单轮超限 ({rep_rate:.1%} >= {rep_trip_limit:.1%})")
    elif rep_rate >= rep_consec_limit and prev_rep_high:
        triggers.append(f"循环判和率连续两轮 >= {rep_consec_limit:.1%} (本轮 {rep_rate:.1%})")
    elif rep_rate >= rep_consec_limit:
        warnings.append(f"循环判和率告警 ({rep_rate:.1%} >= {rep_consec_limit:.1%})")

    pred_counts = health.get("pred_counts") or {}
    tot_preds = sum(int(v) for v in pred_counts.values())
    max_prop = float(health.get("max_pred_prop", 0.0))
    if tot_preds > 0 and max_prop <= 0.0:
        max_prop = max(int(v) for v in pred_counts.values()) / float(tot_preds)
    if max_prop >= 0.90:
        triggers.append(f"Value 严重单类塌缩 (最大类占比 {max_prop:.1%} >= 90.0%)")
    elif max_prop >= 0.80:
        warnings.append(f"Value 单类偏置告警 (最大类占比 {max_prop:.1%} >= 80.0%)")

    if baseline_health:
        base_mae = float(baseline_health.get("mae", 0.0))
        cur_mae = float(health.get("mae", 0.0))
        if base_mae > 0.0:
            mae_rise = cur_mae - base_mae
            if mae_rise > 0.05:
                triggers.append(f"Value MAE 相对启动基线恶化超限 (+{mae_rise:.4f} > 0.05, 当前 {cur_mae:.4f})")
            elif mae_rise > 0.02:
                warnings.append(f"Value MAE 相对启动基线上升告警 (+{mae_rise:.4f} > 0.02)")

        base_acc = float(baseline_health.get("balanced_acc", 0.0))
        cur_acc = float(health.get("balanced_acc", 0.0))
        if base_acc > 0.0:
            acc_drop = base_acc - cur_acc
            if acc_drop > 0.05:
                triggers.append(f"Value 平衡准确率相对启动基线下降超限 (-{acc_drop * 100:.2f}pp > 5.0pp)")
            elif acc_drop > 0.02:
                warnings.append(f"Value 平衡准确率下降告警 (-{acc_drop * 100:.2f}pp > 2.0pp)")

    prev_zero_decisive = bool(prev.get("zero_decisive", False))
    if decisive_games <= 0 and prev_zero_decisive:
        triggers.append("连续两轮无任何胜负决胜局（Win/Loss 学习信号断绝）")
    elif decisive_games <= 0:
        warnings.append("本轮无胜负决胜局（decisive_games=0）")

    if mix_dev_pp:
        max_dev = max(abs(float(v)) for v in mix_dev_pp.values())
        # 正式长挂机（n>=120）按严格 10pp 熔断；小样本短轮叠加二项分布 3σ 容差防随机抖动误杀
        eff_n = max(1, int(n_games))
        trip_tol = 10.0 if eff_n >= 120 else max(10.0, 100.0 * 3.0 * math.sqrt(0.21 / eff_n))
        if max_dev > trip_tol:
            triggers.append(f"对手实际占比偏差超限 (最大偏差 {max_dev:.1f}pp > {trip_tol:.1f}pp)")
        elif max_dev > 5.0:
            warnings.append(f"对手实际占比轻微偏差 (最大偏差 {max_dev:.1f}pp > 5.0pp)")

    next_state = {
        "rep_ge_5pct": rep_rate >= rep_consec_limit,
        "zero_decisive": decisive_games <= 0,
    }
    return bool(triggers), triggers, warnings, next_state


def _tally_from_report(rep: dict) -> dict:
    """把 eval_gate.run_gate 的报告折算成本模块的 stage_stats 条目。

    reason_breakdown 的原结构为 {原因: {wins, draws, losses}}，这里压平成
    {原因: 局数} 以对齐本模块 stage_stats 的历史契约。
    """
    t = rep["totals"]
    reasons = {r: sum(c.values()) for r, c in rep.get("reason_breakdown", {}).items()}
    return {"wins": t["wins"], "draws": t["draws"], "losses": t["losses"],
            "games": t["wins"] + t["draws"] + t["losses"], "reasons": reasons}


def evaluate_gate(candidate_pt: str, best_pt: str, sims: int,
                  games_per_side: int, seed: int, workers: int = 4,
                  ref_games: int = 0, device: str = "cpu") -> Tuple[Dict[str, dict], Optional[float]]:
    """门控评测。返回 (stage_stats, ref_vs_search2 得分)。
    stage_stats 含 opening/midgame/endgame/random/overall 五项，
    每项 {wins, draws, losses, games, reasons}（候选视角）。

    P0 修复（审查 R3，2026-09-15）：本函数过去是与 eval_gate.run_gate 平行的
    第二套实现，且两处都错：
      1. 两个方向用 seed+i 与 seed+100_000+i → 非配对同牌，先后手差异与发牌
         运气没有被消去，和棋密集规则下分辨力极低；
      2. 子进程 device 写死 "cpu"。
    现在统一委托给 eval_gate.run_gate（配对同牌 + 显式座位 + Wilson + 三元 SPRT），
     device 由训练主循环透传。
    """
    spec = f"nn_mcts_{sims}"
    stage_stats: Dict[str, dict] = {}
    overall = {"wins": 0, "draws": 0, "losses": 0, "games": 0, "reasons": {}}

    scenarios = [(st, _load_eval_jsons(st, games_per_side)) for st in GATE_STAGES]
    scenarios.append(("random", [None] * games_per_side))

    for name, jsons in scenarios:
        if not jsons:
            stage_stats[name] = {"wins": 0, "draws": 0, "losses": 0,
                                 "games": 0, "reasons": {}}
            continue
        # 每个种子一副牌：run_gate 内部对该种子跑先后手两局（真配对）
        seeds = [seed + i for i in range(len(jsons))]
        eff_w = min(workers, max(1, len(seeds) * 2))
        rep = run_gate(spec, spec, seeds=seeds, workers=eff_w,
                       model_a=candidate_pt, model_b=best_pt,
                       init_states=jsons, device=device)
        stage_stats[name] = _tally_from_report(rep)
        overall = _merge_tally(overall, stage_stats[name])

    stage_stats["overall"] = overall

    # search2 参考对抗（仅记录，不参与晋升判定）；同样走配对同牌口径
    ref_score: Optional[float] = None
    if ref_games > 0:
        ref_n = max(1, (ref_games + 1) // 2)          # 每+种子贡献先后手两局
        ref_seeds = [seed + 500_000 + i for i in range(ref_n)]
        ref_tally = {"wins": 0, "draws": 0, "losses": 0}
        n_ref = 0
        for st_name in GATE_STAGES:
            js_list = _load_eval_jsons(st_name, ref_n)
            if not js_list:
                continue
            rep = run_gate(spec, "search2", seeds=ref_seeds[:len(js_list)],
                           workers=workers, model_a=candidate_pt,
                           model_b=None, init_states=js_list, device=device)
            t = rep["totals"]
            ref_tally["wins"] += t["wins"]
            ref_tally["draws"] += t["draws"]
            ref_tally["losses"] += t["losses"]
            n_ref += t["wins"] + t["draws"] + t["losses"]
        ref_score = ((ref_tally["wins"] + 0.5 * ref_tally["draws"]) / n_ref
                     if n_ref else None)
        stage_stats["ref_vs_search2"] = {**ref_tally, "games": n_ref}

    return stage_stats, ref_score


def _load_eval_jsons(stage: str, limit: int) -> List[str]:
    path = os.path.join(_EVAL_SET_DIR, f"{stage}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return lines[:limit]


def _merge_tally(a: dict, b: dict) -> dict:
    return {"wins": a["wins"] + b["wins"], "draws": a["draws"] + b["draws"],
            "losses": a["losses"] + b["losses"],
            "games": a["games"] + b["games"],
            "reasons": dict(Counter(a["reasons"]) + Counter(b["reasons"]))}


# ------------------------------------------------------------- 完整 checkpoint（§3.1.3）

def should_save_buffer(epoch: int, end_epoch_exclusive: int,
                       every: int = 1) -> bool:
    """经验池落盘节流判据（纯函数，可单测）。

    every is None      ：每轮保存（历史默认行为，会产生 GB 级文件）；
    every  < 0         ：**从不保存**（冒烟/验证跑用；断点续训将丢失历史样本）；
    every == 0         ：仅最后一轮保存；
    every == 1         ：每轮保存；
    every  > 1         ：每 every 轮保存一次，且**最后一轮恒写**。

    end_epoch_exclusive 为本轮之后即将执行的下一轮编号（即最后一轮 +1）。

    为什么需要"从不保存"：实测单份池可达成 2~3.8 GB，而短程冒烟跑（如 2 轮 ×
    60 局）在"最后一轮恒写"规则下会重新生成一个 2.4 GB 文件，对验证毫无价值。
    """
    if every is None:
        return True
    if every < 0:
        return False
    if epoch >= end_epoch_exclusive - 1:        # 最后一轮恒写
        return True
    if every == 0:
        return False
    return epoch % every == 0


def save_checkpoint(path: str, net: JunqiNet, optimizer, epoch: int, elo: float,
                    main_rng: random.Random,
                    buffer: Optional[StratifiedReplayBuffer] = None,
                    save_buffer: bool = True,
                    anchor_elo: float = 1500.0):
    """完整检查点：网络 + 优化器 + 随机源状态 + 元数据 + （可选）经验池样本。

    P3 修订（审查 P1，2026-09-15）：经验池 pickle 实测约 3.8 GB/份，过去每轮
    无条件写入。现由 `save_buffer` 控制是否落盘（配合 `should_save_buffer` 节流），
    并改为**原子写**：先写 .tmp 再 os.replace，避免中断留下损坏的巨文件。
    """
    payload = {
        "net": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "elo": elo,
        "anchor_elo": float(anchor_elo),
        "python_rng_state": main_rng.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "buffer_stats": buffer.stats() if buffer is not None else None,
        # 让检查点自描述：否则 `JunqiNet.load_from_file` 只能用默认超参重建网络，
        # 遇到非默认主干（blocks/channels 不同）就会因形状不符而 RuntimeError。
        "in_channels": net.in_channels,
        "num_blocks": len(net.blocks),
        "channels": net.in_conv[0].out_channels,
        # 2026-09-18：架构开关必须落盘，否则带标量旁路的网络在重载时会被静默降级
        # （value_scalar.* 变成 missing key，等于丢掉整条价值旁路）。
        "scalar_skip": bool(getattr(net, "scalar_skip", False)),
        "attn_blocks": int(getattr(net, "attn_blocks", 0)),
        "use_pointer_policy": bool(getattr(net, "use_pointer_policy", False)),
        "use_card_scalars": bool(getattr(net, "use_card_scalars", False)),
        "use_macro_wdl": bool(getattr(net, "use_macro_wdl", False)),
        "use_v8_arch": bool(getattr(net, "use_v8_arch", False)),
        "ptr_dim": int(getattr(net, "ptr_dim", 64)),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)
    if buffer is not None and save_buffer:
        buf_path = path.replace(".pt", "_buffer.pkl")
        buffer.save(buf_path)


def load_checkpoint(path: str, net: JunqiNet,
                    optimizer=None, device: str = "cpu",
                    buffer: Optional[StratifiedReplayBuffer] = None) -> dict:
    """加载完整检查点（自产可信文件，含随机源状态故用完整反序列化）。
    strict=False：兼容 S2 前的旧检查点（无 aux_head 键），并自动补齐 scalar_skip 旁路结构。"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    want_skip = infer_scalar_skip(ckpt)
    if want_skip and not getattr(net, "scalar_skip", False):
        from .net import SCALAR_DIM
        net.scalar_skip = True
        net.value_scalar = nn.Sequential(
            nn.Linear(SCALAR_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        ).to(device)
    missing, _unexp = net.load_state_dict(ckpt["net"], strict=False)
    real_missing = [k for k in missing if not k.startswith(TOLERATED_MISSING_PREFIXES)]
    if real_missing:
        raise RuntimeError(f"检查点恢复缺失关键参数: {real_missing[:5]}")
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if buffer is not None:
        buf_path = path.replace(".pt", "_buffer.pkl")
        buffer.load(buf_path)
    return ckpt


# ------------------------------------------------------------- 单局自对弈

_MIDGAME_STARTS_CACHE: Optional[List[str]] = None
_MIDGAME_STARTS_SRC: Optional[str] = None


def _load_midgame_starts() -> List[str]:
    """S2 / V7.2：缓存加载中盘起始局面集（优先读取 JUNQI_MIDGAME_STARTS_JSONL 指定之零泄漏实盘分水岭库）。"""
    global _MIDGAME_STARTS_CACHE, _MIDGAME_STARTS_SRC
    env_p = os.environ.get("JUNQI_MIDGAME_STARTS_JSONL", "").strip()
    path = env_p if (env_p and os.path.isfile(env_p)) else os.path.join(_EVAL_SET_DIR, "midgame.jsonl")
    if _MIDGAME_STARTS_CACHE is None or _MIDGAME_STARTS_SRC != path:
        _MIDGAME_STARTS_SRC = path
        try:
            with open(path, "r", encoding="utf-8") as f:
                _MIDGAME_STARTS_CACHE = [ln.strip() for ln in f if ln.strip()]
        except OSError:
            _MIDGAME_STARTS_CACHE = []
    return _MIDGAME_STARTS_CACHE


def play_selfplay_game(net0: JunqiNet, net1: Optional[JunqiNet] = None,
                       opp_strategy=None,
                       sims: int = 60, c_puct: float = 0.6,
                       device: str = "cpu", cfg: RuleConfig | None = None,
                       seed: int | None = None,
                       curriculum_prob: float = 0.0,
                       midgame_prob: float = 0.0,
                       resign_enabled: bool = True,
                       resign_threshold: float = -0.95,
                       resign_consecutive: int = 8,
                       resign_min_ply: int = 40,
                       quiet_tail_cutoff: int = QUIET_TAIL_CUTOFF,
                       mcts_batch_size: int = 1,
                       collect_value: bool = True,
                       contempt: float = 0.0,
                       focal_sims: int = 0,
                       focal_prob: float = 0.0,
                       micro_prob: float = 0.0,
                       draw_policy_max_quiet: int = DRAW_POLICY_MAX_QUIET,
                       opp_sims: Optional[int] = None,
                       opp_contempt: Optional[float] = None,
                       early_dead_draw: bool = True,
                       dead_draw_min_quiet: int = EARLY_DEAD_DRAW_MIN_QUIET,
                       use_gumbel: bool = False,
                       tactical_leaf_qsearch: bool = False,
                       strategic_prob: float = 0.0,
                       cand_seat: int = 0,
                       init_state: Optional[GameState] = None,
                       init_cfg: Optional[RuleConfig] = None,
                       fast_sims: int = 0,
                       explore_branch_prob: float = 0.0,
                       explore_branch_max_ply: int = 28,
                       speed_tiebreak: float = 0.0) -> Tuple[List, List, List, dict]:
    """执行一局自对弈（支持混合对手、课程采样、真 Playout Cap Randomization、同阵镜像双局、
    受控分叉探索、零和速胜微调与认输加速），返回
    (policy_samples, value_samples, public_value_samples, game_record)。
    """
    from .rules import Rank
    cfg = init_cfg or cfg or RuleConfig()
    rng = random.Random(seed)
    resign = ResignTracker(resign_threshold, resign_consecutive, resign_min_ply) \
        if resign_enabled else None
    resigned_seat = None

    if init_state is not None:
        st = init_state.copy()
    else:
        st, cfg = _sample_selfplay_start(
            rng, cfg,
            micro_prob=micro_prob,
            strategic_prob=strategic_prob,
            curriculum_prob=curriculum_prob,
            midgame_prob=midgame_prob,
        )

    high_sims = max(int(focal_sims), int(sims))
    pcr_active = (int(fast_sims) > 0) and (high_sims > int(fast_sims)) and (float(focal_prob) > 0.0)
    use_focal = pcr_active or ((int(focal_sims) > int(sims)) and (float(focal_prob) > 0.0))
    base_sims0 = int(fast_sims) if pcr_active else int(sims)
    eff_sims1 = int(opp_sims) if opp_sims is not None else base_sims0
    eff_contempt1 = float(opp_contempt) if opp_contempt is not None else float(contempt)
    is_asym_opp = (opp_sims is not None and eff_sims1 < int(sims))
    is_pure_mirror = (net1 is None and opp_strategy is None and not is_asym_opp)
    c_seat = 0 if is_pure_mirror else (1 if int(cand_seat) == 1 else 0)
    opp_seat = 1 - c_seat
    mcts1_net = net1 if net1 is not None else net0

    fast_gumbel_k = min(6, max(4, base_sims0 // 4)) if pcr_active else 10
    mcts0 = MCTS(net0, simulations=base_sims0, c_puct=c_puct, device=device,
                 batch_size=mcts_batch_size, contempt=contempt, use_gumbel=use_gumbel,
                 gumbel_max_considered=fast_gumbel_k,
                 tactical_leaf_qsearch=tactical_leaf_qsearch,
                 speed_tiebreak=speed_tiebreak)
    mcts0_focal = (
        MCTS(net0, simulations=high_sims, c_puct=c_puct, device=device,
             batch_size=mcts_batch_size, contempt=contempt, use_gumbel=use_gumbel,
             tactical_leaf_qsearch=tactical_leaf_qsearch,
             speed_tiebreak=speed_tiebreak)
        if use_focal else None
    )
    mcts1 = MCTS(mcts1_net, simulations=eff_sims1,
                 c_puct=c_puct, device=device, batch_size=mcts_batch_size,
                 contempt=eff_contempt1, use_gumbel=use_gumbel,
                 gumbel_max_considered=fast_gumbel_k if (pcr_active and not is_asym_opp) else 10,
                 tactical_leaf_qsearch=tactical_leaf_qsearch,
                 speed_tiebreak=speed_tiebreak)
    mcts1_focal = (
        MCTS(mcts1_net, simulations=high_sims, c_puct=c_puct, device=device,
             batch_size=mcts_batch_size, contempt=eff_contempt1, use_gumbel=use_gumbel,
             tactical_leaf_qsearch=tactical_leaf_qsearch,
             speed_tiebreak=speed_tiebreak)
        if (use_focal and (is_pure_mirror or (pcr_active and not is_asym_opp))) else None
    )

    root_records = []
    root_value_records = []
    leaf_records = []
    seen = Counter()
    recent_quiet_steps = []
    dead_draw_detail: Optional[str] = None
    pcr_full_steps = 0
    pcr_fast_steps = 0
    branch_explores = 0

    while not st.is_terminal():
        seen[position_key(st)] += 1
        if seen[position_key(st)] >= cfg.repetition_draw_count:
            rep_w, rep_reason = adjudicate_repetition(recent_quiet_steps, st)
            st.winner, st.win_reason = rep_w, rep_reason
            break

        acts = st.legal_actions()
        if not acts:
            st.winner, st.win_reason = 1 - st.turn, "immobilized"
            break

        # 严格结构性真死和提前终止：暗子归零且连续无吃子僵持 >= dead_draw_min_quiet 时，
        # 对经 is_dead_draw(ignore_quiet_limit=True) 认证的纯结构死局直接判和，省去 50~100 步无效营间互倒
        if early_dead_draw and st.quiet >= dead_draw_min_quiet and st.remaining_hidden_count() == 0:
            from .analysis import is_dead_draw
            is_dd, dd_reason = is_dead_draw(st, ignore_quiet_limit=True)
            if is_dd:
                st.winner, st.win_reason = -1, "dead_draw"
                dead_draw_detail = dd_reason
                break

        current_phase = detect_phase(st)
        temp = TEMP_BY_PHASE[current_phase]
        avoid = {k for k, n in seen.items() if n >= cfg.repetition_draw_count - 1}

        # 若对手座位配置了外部多样化策略（专家/贪心/随机；支持 cand_seat=0/1 先后手对称轮换）
        if st.turn == opp_seat and opp_strategy is not None:
            act = opp_strategy.choose(st, rng=rng, avoid=avoid, history_counts=seen)
        else:
            cand_in_ch = int(getattr(net0, "in_channels", NUM_CHANNELS))
            state_arr = encode_state_np(st, seat=st.turn, world=None,
                                        history_counts=seen, in_channels=cand_in_ch)
            mask_arr = legal_action_mask(st)
            is_cand_turn = is_pure_mirror or (st.turn == c_seat)
            base_mcts = mcts0 if st.turn == c_seat else mcts1
            focal_mcts = mcts0_focal if st.turn == c_seat else mcts1_focal
            if use_focal:
                is_focal_step = False
                if focal_mcts is not None:
                    if pcr_active:
                        is_sharp_tactic = is_high_tension_state(st) or (st.remaining_hidden_count() <= 8)
                        eff_fp = min(0.36, float(focal_prob) * 1.70) if is_sharp_tactic else float(focal_prob)
                    else:
                        eff_fp = min(1.0, float(focal_prob) * 2.0) if is_high_tension_state(st) else float(focal_prob)
                    is_focal_step = (rng.random() < eff_fp)
                chosen_mcts = focal_mcts if is_focal_step else base_mcts
                if is_focal_step:
                    pcr_full_steps += 1
                else:
                    pcr_fast_steps += 1
                act, pi_vec, _pi_dict, leaf_samples, root_value = chosen_mcts.search(
                    st, temperature=temp, add_noise=is_focal_step, rng=rng,
                    history_counts=seen, avoid=avoid
                )
                if is_focal_step and is_cand_turn:
                    root_records.append((state_arr, mask_arr, pi_vec, st.turn, current_phase, st.quiet))
            else:
                act, pi_vec, _pi_dict, leaf_samples, root_value = base_mcts.search(
                    st, temperature=temp, add_noise=True, rng=rng,
                    history_counts=seen, avoid=avoid
                )
                if is_cand_turn or (cand_seat == 0 and not is_asym_opp):
                    root_records.append((state_arr, mask_arr, pi_vec, st.turn, current_phase, st.quiet))

            # 受控开中局主动分叉探索：仅改变实际执行走法以打开全新棋路，绝不污染已写入 root_records 的高模 pi_vec；
            # 严格限定于开中局暗子充裕阶段（remaining_hidden_count() >= 14），绝不在低暗子残局/微战区战术局
            # 强行偏离导致送掉必胜残局污染 Value 池，且绝不偏离一步直接吃旗必杀。
            if (
                explore_branch_prob > 0.0
                and st.ply < int(explore_branch_max_ply)
                and st.remaining_hidden_count() >= 14
                and len(acts) > 1
                and rng.random() < float(explore_branch_prob)
            ):
                is_flag_cap = (
                    act.kind == "move"
                    and act.to is not None
                    and (tgt_f := st.board.get(act.to)) is not None
                    and tgt_f.revealed
                    and tgt_f.rank == Rank.QI
                )
                if not is_flag_cap:
                    act_alt, did_branch = select_branching_exploration_action(
                        act, _pi_dict, rng, min_rel_prob=0.08, max_rank=4
                    )
                    if did_branch:
                        act = act_alt
                        branch_explores += 1

            # S2：公共模式根局面同步作为 Value 样本（与靶场/GUI/混合引擎评测分布对齐）
            root_value_records.append((state_arr, st.turn, current_phase, st.quiet))
            for leaf_arr, leaf_turn in leaf_samples:
                leaf_records.append((leaf_arr, leaf_turn, current_phase, st.quiet))

            if resign is not None and resign.observe(st.turn, root_value, st.ply):
                st.winner, st.win_reason = 1 - st.turn, "resign"
                resigned_seat = st.turn
                break

        st_prev = st
        is_quiet_move = (act.kind == "move" and act.to is not None and act.to not in st.board)
        st = st.apply(act)
        if is_quiet_move:
            recent_quiet_steps.append((st_prev, act, st))
        else:
            recent_quiet_steps.clear()

    final_winner = st.winner

    def _tail(items, quiet_idx, cutoff=quiet_tail_cutoff):
        return _drop_draw_tail(items, final_winner, quiet_idx, cutoff)

    p_cutoff = int(draw_policy_max_quiet) if int(draw_policy_max_quiet) > 0 else int(quiet_tail_cutoff)
    kept_roots = _tail(root_records, 5, cutoff=p_cutoff)
    dropped_draw_policy = len(root_records) - len(kept_roots)
    game_record = {
        "winner": final_winner,
        "reason": st.win_reason,
        "plies": st.ply,
        "resigned_seat": resigned_seat,
        "dropped_draw_policy": dropped_draw_policy,
        "pcr_full_steps": pcr_full_steps,
        "pcr_fast_steps": pcr_fast_steps,
        "branch_explores": branch_explores,
    }
    if dead_draw_detail is not None:
        game_record["dead_draw_detail"] = dead_draw_detail

    policy_samples = [
        (state_arr, mask_arr, pi_vec, phase)
        for state_arr, mask_arr, pi_vec, _seat, phase, _q in kept_roots
    ]

    # Value 样本标签（0=Win, 1=Draw, 2=Loss，纯终局结果；第 4 位为模式标志）
    def _label(leaf_turn: int) -> int:
        if final_winner == -1 or final_winner is None:
            return 1
        return 0 if final_winner == leaf_turn else 2

    # 认输局的样本只进 Policy 回放池：其 ±1 标签来自模型自身 Value 判断而非
    # 客观终局，喂给 Value 头会形成"误判->认输->强化误判"的自证回路
    # （2026-09-13 首轮 500 局实证：认输开启时三分类准确率 60%->16%）。
    # Value 头只吃客观终局（困毙/拔旗/真死锁/规则和棋）标签。
    if resigned_seat is not None or not collect_value:
        value_samples = []
        public_value_samples = []
    else:
        value_samples = [(arr, _label(leaf_turn), phase, 1)
                         for arr, leaf_turn, phase, _q in _tail(leaf_records, 3)]
        public_value_samples = [(arr, _label(seat), phase, 0)
                                for arr, seat, phase, _q in _tail(root_value_records, 3)]

    return policy_samples, value_samples, public_value_samples, game_record


# ------------------------------------------------------------- 训练步骤

def load_blunder_policy_anchors(npz_path: str, in_channels: int = 62) -> dict:
    """加载纯公共态反事实深搜错题库作为 RL 步内 Policy 战术重锚样本（严防自博弈冲淡精确战术与限步纪律）。"""
    with np.load(npz_path) as d:
        raw_st = d["states"].astype(np.float32)
        assert raw_st.shape[1] <= 35 or float(np.abs(raw_st[:, 35]).max()) == 0.0, f"致命违规：{npz_path} ch35 != 0"
        if in_channels == 74 and raw_st.shape[1] == 62:
            from .v6_tactical_planes import upgrade_62ch_to_74ch_np
            st = upgrade_62ch_to_74ch_np(raw_st)
        else:
            st = raw_st[:, :in_channels]
        mk = d["masks"].astype(bool)
        idx_a = d["teacher_act_indices"]
        sc_a = d["teacher_act_scores"].astype(np.float64)

    n = len(st)
    pi_arr = np.zeros((n, 3650), dtype=np.float32)
    keep: List[int] = []
    for i in range(n):
        valid = idx_a[i] >= 0
        ia = idx_a[i][valid]
        sa = sc_a[i][valid]
        if len(ia) == 0:
            continue
        max_s = float(sa.max())
        tau = 0.8 if abs(max_s) >= 100_000.0 else 4.5
        shifted = np.clip((sa - max_s) / tau, -60.0, 0.0)
        exps = np.exp(shifted)
        s_exp = float(exps.sum())
        if s_exp <= 0.0:
            continue
        probs = (exps / s_exp).astype(np.float32)
        pi_arr[i, ia] = probs
        # 确保合法动作掩码严格覆盖教师动作
        mk[i, ia] = True
        keep.append(i)

    k_arr = np.array(keep, dtype=np.int64)
    return {
        "x": st[k_arr],
        "mask": mk[k_arr],
        "pi": pi_arr[k_arr],
    }


def train_epoch(net: JunqiNet, buffer: StratifiedReplayBuffer,
                optimizer: torch.optim.Optimizer,
                batch_size: int = 128, steps_per_epoch: int = 50,
                device: str = "cpu",
                anchor_net: Optional[JunqiNet] = None,
                policy_kl_weight: float = 0.0,
                p1_train_data: Optional[dict] = None,
                p1_val_mix: float = 0.5,
                spatial_l2_weight: float = 0.45,
                value_kl_weight: float = 0.30,
                blunder_policy_data: Optional[dict] = None,
                blunder_policy_mix: float = 0.0) -> Tuple[float, float, float, float]:
    """从分层回放池中执行一个 Epoch 的联合优化。
    P3 手术 1 & 2 增强：
    1. 支持 `anchor_net` 策略信任域护栏 `policy_kl_weight * KL(anchor || student)`，防止初期冲淡蒸馏战术；
    2. 支持在每步 Value 批中混入 `p1_val_mix` 比例的 `p1_v5/train` 官方客观终局样本，锚定全局分布；
    3. 保持冻结 `value_scalar` 参数的 eval/无梯度状态。
    """
    nn.Module.train(net, True)
    if getattr(net, "scalar_skip", False) and not any(p.requires_grad for p in net.value_scalar.parameters()):
        nn.Module.train(net.value_scalar, False)

    total_loss, total_p_loss, total_v_loss, total_aux_loss = 0.0, 0.0, 0.0, 0.0
    actual_steps = 0
    p1_len = len(p1_train_data["y"]) if (p1_train_data and len(p1_train_data.get("y", ())) > 0) else 0
    bp_len = len(blunder_policy_data["x"]) if (blunder_policy_data and len(blunder_policy_data.get("x", ())) > 0) else 0

    for _ in range(steps_per_epoch):
        p_batch = buffer.sample_policy_batch(batch_size)
        v_batch = buffer.sample_value_batch(batch_size)
        if not p_batch or (not v_batch and p1_len == 0):
            break

        # 1. Policy Forward（融合自博弈改进策略 + 可选反事实深搜错题库重锚 + KL 信任域护栏）
        if bp_len > 0 and blunder_policy_mix > 0.0:
            n_bp = max(1, int(round(batch_size * min(0.50, float(blunder_policy_mix)))))
            n_sp_p = max(1, batch_size - n_bp)
            sp_p_sub = p_batch[:n_sp_p]
            bp_idx = np.random.randint(0, bp_len, size=n_bp)
            ps_np = np.concatenate([np.stack([item[0] for item in sp_p_sub]), blunder_policy_data["x"][bp_idx]], axis=0)
            pm_np = np.concatenate([np.stack([item[1] for item in sp_p_sub]), blunder_policy_data["mask"][bp_idx]], axis=0)
            pt_np = np.concatenate([np.stack([item[2] for item in sp_p_sub]), blunder_policy_data["pi"][bp_idx]], axis=0)
            p_states = torch.from_numpy(ps_np).float().to(device)
            p_masks = torch.from_numpy(pm_np).bool().to(device)
            p_targets = torch.from_numpy(pt_np).float().to(device)
        else:
            p_states = torch.from_numpy(np.stack([item[0] for item in p_batch])).float().to(device)
            p_masks = torch.from_numpy(np.stack([item[1] for item in p_batch])).bool().to(device)
            p_targets = torch.from_numpy(np.stack([item[2] for item in p_batch])).float().to(device)

        optimizer.zero_grad()
        p_logits, _ = net(p_states, legal_mask=p_masks)
        log_probs = F.log_softmax(p_logits, dim=-1)
        p_loss = -torch.sum(p_targets * log_probs, dim=-1).mean()

        if anchor_net is not None and policy_kl_weight > 0.0:
            with torch.no_grad():
                ref_logits, _ = anchor_net(p_states, legal_mask=p_masks)
                ref_probs = F.softmax(ref_logits, dim=-1)
            kl_guard = (ref_probs * (torch.log(ref_probs.clamp_min(1e-9)) - log_probs)).sum(dim=-1).mean()
            p_loss = p_loss + float(policy_kl_weight) * kl_guard

        # 2. Value Forward（融合对称自博弈客观样本 + p1_v5/train 官方客观样本）
        if p1_len > 0 and p1_val_mix > 0.0:
            n_p1 = int(round(batch_size * min(1.0, float(p1_val_mix)))) if v_batch else batch_size
            n_sp = max(0, batch_size - n_p1)
            p1_idx = np.random.randint(0, p1_len, size=max(1, n_p1))
            xs_parts = [p1_train_data["x"][p1_idx]]
            ys_parts = [p1_train_data["y"][p1_idx]]
            if n_sp > 0 and v_batch:
                sp_sub = v_batch[:n_sp]
                xs_parts.append(np.stack([item[0] for item in sp_sub]))
                ys_parts.append(np.array([item[1] for item in sp_sub], dtype=np.int64))
            v_states = torch.from_numpy(np.concatenate(xs_parts, axis=0)).float().to(device)
            v_targets = torch.from_numpy(np.concatenate(ys_parts, axis=0)).long().to(device)
        else:
            v_states = torch.from_numpy(np.stack([item[0] for item in v_batch])).float().to(device)
            v_targets = torch.tensor([item[1] for item in v_batch], dtype=torch.long).to(device)

        _, v_out, aux_out = net.forward_with_aux(v_states)
        if v_out.shape[-1] == 3:
            if getattr(net, "scalar_skip", False):
                # 有界空间残差保护：防止线性 value_head 在有限样本硬标签上输出膨胀淹没 value_scalar
                v_ce = F.cross_entropy(v_out, v_targets, label_smoothing=0.08)
                v_loss = 0.50 * v_ce
                if anchor_net is not None and value_kl_weight > 0.0:
                    with torch.no_grad():
                        _, ref_v = anchor_net(v_states)
                        ref_v_probs = F.softmax(ref_v, dim=-1)
                    v_log_probs = F.log_softmax(v_out, dim=-1)
                    v_kl = (ref_v_probs * (torch.log(ref_v_probs.clamp_min(1e-9)) - v_log_probs)).sum(dim=-1).mean()
                    v_loss = v_loss + float(value_kl_weight) * v_kl
                if spatial_l2_weight > 0.0:
                    al_vs = net._align_channels(v_states)
                    with torch.no_grad():
                        vs_part = net.value_scalar(state_scalars(al_vs))
                    vh_part = v_out - vs_part
                    if getattr(net, "use_card_scalars", False):
                        from .net import card_counting_scalars
                        vh_part = vh_part - (net.card_value_head(card_counting_scalars(al_vs)) + net.value_logit_adj)
                    if getattr(net, "use_macro_wdl", False):
                        from .net import macro_wdl_scalars
                        vh_part = vh_part - net.macro_value_head(macro_wdl_scalars(al_vs))
                    v_loss = v_loss + float(spatial_l2_weight) * (vh_part ** 2).mean()
            else:
                v_loss = F.cross_entropy(v_out, v_targets)
        else:
            v_scalar = torch.where(v_targets == 0, 1.0, torch.where(v_targets == 2, -1.0, 0.0))
            v_loss = F.mse_loss(v_out.squeeze(-1), v_scalar)

        # 3. 辅助回归损失：material_diff 已广播在编码器通道 25，直接读取作监督目标。
        aux_targets = v_states[:, 25, 0, 0]
        aux_loss = F.mse_loss(aux_out, aux_targets)

        loss = p_loss + v_loss + AUX_LOSS_WEIGHT * aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in net.parameters() if p.requires_grad], max_norm=3.0
        )
        optimizer.step()

        total_loss += loss.item()
        total_p_loss += p_loss.item()
        total_v_loss += v_loss.item()
        total_aux_loss += aux_loss.item()
        actual_steps += 1

    steps = max(1, actual_steps)
    return (total_loss / steps, total_p_loss / steps,
            total_v_loss / steps, total_aux_loss / steps)


# ------------------------------------------------------------- 训练主循环（V2.3）

def run_training(epochs: int = 10, games_per_epoch: int = 40,
                 sims: int = 60, eval_games: int = 32,
                 ref_games: int = 6,
                 workers: int = 4, curriculum_prob: float = 0.3,
                 midgame_prob: float = 0.1,
                 batch_size: int = 128, lr: float = DEFAULT_LR,
                 buffer_size: int = 200000, out_dir: str = "models",
                 seed: int = 42, device: str | None = None,
                 fresh: bool = False,
                 rebase_baseline: bool = False,
                 resign_enabled: bool = True,
                 reanchor_enabled: bool = True,
                 anchor_p1_ratio: float = ANCHOR_P1_RATIO,
                 pool_weights: str = "fixed",
                 opp_preset: str = "baseline",
                 inloop_gate_promote: bool = False,
                 buffer_save_every: int = 5,
                 lr_schedule: str = "constant",
                 base: Optional[str] = None,
                 require_healthy_base: bool = False,
                 require_resign_safe: bool = False,
                 mcts_batch_size: int = 1,
                 gpu_selfplay: bool = True,
                 policy_kl_weight: float = 0.20,
                 gate_sims: Optional[int] = None,
                 circuit_breaker: bool = True,
                 contempt: float = 0.0,
                 focal_sims: int = 0,
                 focal_prob: float = 0.0,
                 micro_prob: float = 0.0,
                 draw_policy_max_quiet: int = DRAW_POLICY_MAX_QUIET,
                 asym_prob: float = 0.0,
                 early_dead_draw: bool = True,
                 use_gumbel: bool = False,
                 blunder_anchor_npz: Optional[str] = None,
                 blunder_policy_mix: float = 0.22,
                 tactical_leaf_qsearch: bool = False,
                 snapshot_every: int = 0,
                 strategic_prob: float = 0.0,
                 rep_trip_limit: float = 0.10,
                 rep_consec_limit: float = 0.05,
                 official_rules: bool = False,
                 elite_expert: bool = False,
                 fast_sims: int = 0,
                 paired_antithetic: bool = False,
                 explore_branch_prob: float = 0.0,
                 explore_branch_max_ply: int = 28,
                 multi_contempt_levels: Tuple[float, ...] | List[float] = (),
                 speed_tiebreak: float = 0.0,
                 expert_depth: int = 3,
                 expert_time_ms: int = 45,
                 pool_max_recent: int = 7) -> JunqiNet:
    """深度强化学习自对弈训练主闭环（V2.3 + S0/S1/S2 整改）。

    candidate/best 分离（§3.1.3）：net 是持续训练的候选模型，门控失败不回滚；
    best.pt 是发布模型，仅在晋升时更新。每轮保存完整 checkpoint，支持断点续训。
    S0：rebase_baseline=True 时用 bc_best.pt 重建发布基线；热启动优先 bc_best。
    S1：对手池无条件注入；逐轮记录实际对手占比；晋升判据整体 Wilson + ref 硬条件；Elo 解耦。
    S2：公共模式 Value 样本与世界模式叶子约 1:1 混合；决胜课程与中盘注入；
    温度表上调；辅助回归头监督 material_diff；热启动优先 value_distilled.pt（若存在）。
    P3 修订（2026-09-14，据 docs/SELFPLAY_DATA_QUALITY_EXPERIMENTS_20260914.md 及其验证）：
    默认学习率降至 1e-4；每轮联合训练后追加
    "冻结主干、仅训 Value 头"的重锚；Value 验收改用 p1_v5/test 独立留出集的平衡准确率。
    P3 入口修复（2026-09-18）：热启动基座**按实测 Value 健康度选择**
    （`select_warmstart_base` + `--base` / `--require-healthy-base`），
    不再按文件名顺序取第一个存在的文件 —— 旧顺序的首选文件其选择依据是
    跨版本泄漏值，且该文件已被重建为诚实值 0.3247（低于 1/3 随机）。
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== 军棋深度强化学习系统 V2.3（P3.3 门控增强版）启动 ===")
    print(f"计算设备: {device.upper()} | 并发 Workers: {workers} | 随机种子: {seed}")
    print(f"自博弈认输: {'开启 (threshold=-0.95 x8 回合)' if resign_enabled else '关闭（回滚开关，Value 重校准模式）'}")
    print(f"学习率: {lr} | 每轮 Value 重锚: {'开启' if reanchor_enabled else '关闭（--no-reanchor）'}"
          f" | Value 验收探针: {ANCHOR_VAL_DIR}/test 平衡acc ≥{VALUE_ACCEPT_BALANCED_ACC}"
          f" / MAE <{VALUE_ACCEPT_MAE} / AUC ≥{VALUE_ACCEPT_AUC}")
    if opp_preset not in OPP_MIX_PRESETS:
        raise ValueError(f"未知对手配比预置: {opp_preset}（可选 {sorted(OPP_MIX_PRESETS)}）")
    opp_mix = OPP_MIX_PRESETS[opp_preset]
    print(f"对手配比预置: {opp_preset} -> {opp_mix}")
    print(f"MCTS 叶子批宽: {mcts_batch_size}"
          + ("（串行，等价基线）" if mcts_batch_size <= 1
             else "（波式批处理；batch>1 为近似，见 docs/05-ExecutionPlans/"
                  "P3_SELFPLAY_UNLOCK_PLAN_2026-09-18.md 的 B2 验收）"))
    print(f"学习率调度: {lr_schedule}" + ("" if lr_schedule == "constant"
          else f"（{lr} -> {lr * LR_FLOOR_RATIO:.2e} 余弦衰减）"))
    print(f"Policy 分桶权重模式: {pool_weights}"
          + ("（√桶容量自适应，修复池失衡）" if pool_weights == "adaptive" else "（已验证基线 0.2/0.5/0.3）"))
    mc_levels = tuple(float(x) for x in multi_contempt_levels) if multi_contempt_levels else ()
    if (contempt != 0.0 or (focal_sims > sims and focal_prob > 0.0) or fast_sims > 0
            or asym_prob > 0.0 or paired_antithetic or explore_branch_prob > 0.0
            or mc_levels or speed_tiebreak > 0.0):
        pcr_tag = (
            f"真对称PCR(fast={fast_sims}, full={max(focal_sims, sims)}, p={focal_prob})"
            if (fast_sims > 0 and max(focal_sims, sims) > fast_sims and focal_prob > 0.0)
            else (f"焦点加权(base={sims}, focal={focal_sims}, p={focal_prob})" if (focal_sims > sims and focal_prob > 0.0) else "关闭")
        )
        print(f"战略探索与提速机制: Contempt={contempt:.2f}"
              + (f" (多档池={mc_levels})" if mc_levels else "")
              + f" | {pcr_tag}"
              + f" | 同阵镜像双局={'开' if paired_antithetic else '关'}"
              + f" | 分叉探索={explore_branch_prob:.2f}(ply<{explore_branch_max_ply})"
              + f" | 零和速胜微调={speed_tiebreak:.4f}"
              + f" | 和棋Policy截断(quiet<{draw_policy_max_quiet}) | 不对称破和={asym_prob:.2f}")
    if tactical_leaf_qsearch:
        print("MCTS 战术叶校准: 开启 (纯公共态 C++ 3-ply QSearch 无泄漏吃子/反吃校准)")
    if device == "cuda":
        print(f"GPU 型号: {torch.cuda.get_device_name(0)}")

    # 全局随机源由实验种子派生（§3.1.5）
    torch.manual_seed(seed)
    main_rng = random.Random((seed * 2654435761) % (2 ** 32))

    os.makedirs(out_dir, exist_ok=True)
    pool_dir = os.path.join(out_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)

    best_path = os.path.join(out_dir, "best.pt")
    ckpt_path = os.path.join(out_dir, "candidate_latest.pt")
    elo_log_path = os.path.join(out_dir, "elo_history.jsonl")

    net = JunqiNet().to(device)                       # candidate：持续训练
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    buffer = StratifiedReplayBuffer(capacity=buffer_size,
                                    rng=random.Random(seed + 777))
    buffer.policy_weight_mode = pool_weights
    start_epoch = 1
    current_elo = 1500.0
    anchor_elo = 1500.0
    if fresh and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    bc_path = os.path.join("models", "bc_best.pt")
    if rebase_baseline:
        # S0 基线重建：旧 best 系旧缺陷产物（50 题靶场全 Win 塌缩，见审查报告根因 2），
        # 备份后用 BC 模型（策略头 Top-1 81.5%）重建发布基线，并清空候选进度强制重训。
        if os.path.exists(bc_path):
            legacy = best_path.replace("best.pt", "best_legacy.pt")
            if os.path.exists(best_path) and not os.path.exists(legacy):
                os.replace(best_path, legacy)
                print(f"旧发布模型已备份: {legacy}")
            JunqiNet.load_from_file(bc_path, device=device).save(best_path)
            print(f"发布基线已用 bc_best 重建: {best_path}")
            # 必须同时清空候选检查点与经验池：否则 load_checkpoint 会把旧池（Draw 主导、
            # 无模式标志）整体读回，污染新起点（实证：重训 3 轮后池内 100% 旧式样本）。
            for stale in (ckpt_path, ckpt_path.replace(".pt", "_buffer.pkl"),
                          os.path.join(out_dir, "_candidate_gate.pt")):
                if os.path.exists(stale):
                    os.remove(stale)
            print("候选检查点、经验池与门控快照已清空，将从新基线重新训练")
        else:
            print(f"--rebase-baseline 需要 {bc_path}，文件不存在，跳过基线重建")
    if os.path.exists(ckpt_path):
        # 断点续训：先按检查点自描述超参（含 scalar_skip）对齐网络与优化器，防止参数组失配崩溃
        ckpt_peek = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ck_in = int(ckpt_peek.get("in_channels", NUM_CHANNELS))
        ck_blocks = int(ckpt_peek.get("num_blocks", 6))
        ck_ch = int(ckpt_peek.get("channels", 128))
        ck_skip = infer_scalar_skip(ckpt_peek)
        ck_attn = infer_attn_blocks(ckpt_peek)
        ck_ptr, ck_card, ck_pdim = infer_v5_flags(ckpt_peek)
        ck_macro = infer_macro_wdl(ckpt_peek)
        ck_v8 = infer_v8_arch(ckpt_peek)
        if (ck_in != net.in_channels or ck_blocks != len(net.blocks)
                or ck_ch != net.in_conv[0].out_channels
                or ck_skip != getattr(net, "scalar_skip", False)
                or int(ck_attn) != int(getattr(net, "attn_blocks", 0))
                or bool(ck_ptr) != bool(getattr(net, "use_pointer_policy", False))
                or bool(ck_card) != bool(getattr(net, "use_card_scalars", False))
                or bool(ck_macro) != bool(getattr(net, "use_macro_wdl", False))
                or bool(ck_v8) != bool(getattr(net, "use_v8_arch", False))):
            net = JunqiNet(in_channels=ck_in, num_blocks=ck_blocks,
                           channels=ck_ch, scalar_skip=ck_skip,
                           attn_blocks=ck_attn, use_pointer_policy=ck_ptr,
                           use_card_scalars=ck_card, ptr_dim=ck_pdim,
                           use_macro_wdl=ck_macro, use_v8_arch=ck_v8).to(device)
            optimizer = _build_rl_optimizer(net, lr=lr, weight_decay=1e-4, freeze_scalar_skip=True)
        del ckpt_peek
        try:
            ckpt = load_checkpoint(ckpt_path, net, optimizer, device=device, buffer=buffer)
        except ValueError:
            # 兼容从旧式单参数组检查点无缝切换到差异化冻结参数组
            ckpt = load_checkpoint(ckpt_path, net, optimizer=None, device=device, buffer=buffer)
            optimizer = _build_rl_optimizer(net, lr=lr, weight_decay=1e-4, freeze_scalar_skip=True)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        current_elo = float(ckpt.get("elo", 1500.0))
        anchor_elo = float(ckpt.get("anchor_elo", 1500.0))
        try:
            main_rng.setstate(ckpt["python_rng_state"])
            torch.set_rng_state(ckpt["torch_rng_state"])
        except (KeyError, TypeError):
            pass
        print(f"已从检查点续训: epoch {start_epoch} 起，Elo={current_elo:.1f}，恢复经验池: {buffer.stats()}")
    else:
        # P3 入口修复（2026-09-18）：基座改为**按实测 Value 健康度选择**。
        # 旧逻辑（"候选表里第一个存在的文件就用"）的依据是跨版本泄漏值，
        # 且首选文件已被重建为诚实值 0.3247（低于 1/3 随机）。详见本文件
        # 上方「热启动基座的实测选择」注释块。
        if base:
            chosen = base
            print(f"热启动基座由 --base 显式指定: {chosen}（跳过健康度探测）", flush=True)
            if os.path.basename(base) in WARMSTART_LEGACY_PROBE_INVALID:
                print(f"⚠️ --base 指向**旧血统**模型：它的主干曾在本工程历史语料上训练，"
                      f"而历史语料与当前验收集（{ANCHOR_VAL_DIR}/test）的 96 局存在"
                      f"状态级重叠 ⇒ 其探针分**被系统性虚高**（实测 `models/best.pt` 血统"
                      f"策略 Top1 虚高到 52.90%，而没见过的基座只有 ~25%）。"
                      f"更关键的是它们**在修正后的验收集上全部不达标**。"
                      f"若要用它做基座，请自行确认其价值头在真正未见分布上的表现。",
                      flush=True)
        else:
            chosen, warm_report = select_warmstart_base(
                WARMSTART_BASE_CANDIDATES,
                lambda p: _probe_base_value_health(p, device),
                require_healthy=require_healthy_base,
                require_resign_safe=require_resign_safe,
            )
            # 认输安全是**独立**判据：默认不阻止启动，但必须响亮地提醒 ——
            # 误判的认输会把该局终局写错（实测 bc_v5.pt 在 T=-0.95 时精度仅 35%）。
            ch_row = next((r for r in warm_report
                           if r.get("path") == chosen and not r.get("skipped")), None)
            if chosen is not None and ch_row is not None:
                if ch_row.get("resign_safe"):
                    print(f"✅ 认输安全性：{ch_row.get('resign_detail')}", flush=True)
                else:
                    print(f"\n⚠️⚠️ **认输安全性未达标**：{ch_row.get('resign_detail')}\n"
                          f"    当前基座 ({chosen}) 的 Value 头在认输阈值邻域不可信 ⇒"
                          f" 若开启认输加速（默认开启），会**写错终局标签**、毒化 z 样本。\n"
                          f"    ⇒ P3 开跑请显式加 `--no-resign`，或先修尾部标定；"
                          f"需要硬门槛请用 `--require-resign-safe`。\n", flush=True)

        if chosen is None:
            print("⚠️ 无任何可用热启动基座（候选文件均不存在）——"
                  "候选网络将保持随机初始化；强烈建议先跑 distill_value 生成价值锚点。",
                  flush=True)
        else:
            # P0 修复（R1）：就地载入或同步重建差异化优化器（冻结 scalar_skip 防漂移）
            net, optimizer = warmstart_candidate(net, optimizer, chosen,
                                                 device=device, lr=lr, weight_decay=1e-4,
                                                 freeze_scalar_skip=True)
    if not os.path.exists(best_path):
        net.save(best_path)

    # 加载冻结基座副本用于 Policy KL 信任域护栏，以及 p1_v5/train 客观样本用于步内 Value 锚定
    anchor_net: Optional[JunqiNet] = None
    if policy_kl_weight > 0.0 and os.path.exists(best_path):
        try:
            anchor_net = JunqiNet.load_from_file(best_path, device=device)
            nn.Module.train(anchor_net, False)
            for p in anchor_net.parameters():
                p.requires_grad = False
        except Exception:
            anchor_net = None

    if getattr(net, "in_channels", NUM_CHANNELS) >= 74 and os.path.exists("datasets/p1_v7_74ch/test.npz"):
        eff_anchor_dir = "datasets/p1_v7_74ch"
    elif getattr(net, "in_channels", NUM_CHANNELS) >= 62 and os.path.exists("datasets/p1_v6_62ch/test.npz"):
        eff_anchor_dir = "datasets/p1_v6_62ch"
    else:
        eff_anchor_dir = ANCHOR_VAL_DIR

    p1_tr_cache: Optional[dict] = None
    try:
        p1_tr_cache = _load_anchor_p1(
            eff_anchor_dir,
            "train",
            target_channels=int(getattr(net, "in_channels", NUM_CHANNELS)),
        )
    except Exception:
        p1_tr_cache = None

    blunder_p_cache: Optional[dict] = None
    if blunder_anchor_npz and os.path.isfile(blunder_anchor_npz) and blunder_policy_mix > 0.0:
        try:
            blunder_p_cache = load_blunder_policy_anchors(
                blunder_anchor_npz, in_channels=int(getattr(net, "in_channels", NUM_CHANNELS))
            )
            print(f"已挂载 Policy 反事实错题重锚池: {blunder_anchor_npz} "
                  f"(N={len(blunder_p_cache['x']):,}, mix={blunder_policy_mix:.2f})", flush=True)
        except Exception as exc:
            print(f"⚠️ 加载错题重锚池失败 ({exc})，降级为纯自博弈 Policy", flush=True)
            blunder_p_cache = None

    pool_models: List[str] = [best_path]
    if os.path.isdir(pool_dir):
        snaps = sorted(
            (os.path.join(pool_dir, fn) for fn in os.listdir(pool_dir) if fn.endswith(".pt")),
            key=os.path.getmtime,
        )
        keep_n = max(1, int(pool_max_recent))
        for sp in snaps[-keep_n:]:
            if sp not in pool_models:
                pool_models.append(sp)
    gate_seed = seed * 90000 + 7                       # 门控固定种子，跨轮可比（§7）
    end_epoch = start_epoch + epochs
    accept_streak = 0                                  # Value 验收连续达标轮数（P3 修订）
    cb_state: Dict[str, Any] = {}
    baseline_health: Optional[dict] = None
    if circuit_breaker:
        try:
            baseline_health = probe_value_health(net, device, p1_dir=eff_anchor_dir)
            print(f"启动熔断基线快照({eff_anchor_dir}/test) | "
                  f"平衡acc={baseline_health['balanced_acc']:.4f} "
                  f"MAE={baseline_health['mae']:.4f} "
                  f"AUC={float(baseline_health.get('auc') or 0.0):.4f}", flush=True)
        except Exception:
            baseline_health = None

    def _prev_ref_score() -> Optional[float]:
        """从 elo_history.jsonl 读取上一轮 ref_vs_search2（用于晋升不退化硬条件）。"""
        if not os.path.exists(elo_log_path):
            return None
        try:
            with open(elo_log_path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if not lines:
                return None
            return json.loads(lines[-1]).get("ref_vs_search2")
        except (OSError, json.JSONDecodeError):
            return None

    for ep in range(start_epoch, end_epoch):
        t0 = time.time()
        use_gpu_srv = bool(gpu_selfplay and str(device).startswith("cuda") and workers > 1)
        mode_desc = f"单卡集中推理 ({device.upper()})" if use_gpu_srv else "CPU 子进程独立推理"
        print(f"\n==================== Epoch {ep} ====================", flush=True)
        print(f"执行多进程自对弈采样 ({games_per_epoch} 局, 并发 {workers} 进程, "
              f"MCTS Sims={sims}, Batch={mcts_batch_size}, 模式={mode_desc})...", flush=True)

        chunk_size = max(1, games_per_epoch // workers)
        # GPU 单卡集中推理模式下，每轮从历史池中无放回抽选至多 2 个活跃对手槽位跨 Worker 共享，
        # 既保持多轮跨代全覆盖，又避免 8 个槽位将单次 GPU Batch 切碎导致吞吐腰斩。
        if use_gpu_srv and len(pool_models) > 2:
            active_pool = main_rng.sample(pool_models, 2)
        else:
            active_pool = pool_models
        worker_specs = []
        for w in range(workers):
            n_g = chunk_size if w < workers - 1 else games_per_epoch - chunk_size * (workers - 1)
            if n_g > 0:
                opp_path = active_pool[w % len(active_pool)] if use_gpu_srv else main_rng.choice(pool_models)
                opp_tag = ("best_released"
                           if os.path.abspath(opp_path) == os.path.abspath(best_path)
                           else "best_snapshot")
                w_seed = seed * 1_000_000 + ep * 10_000 + w * 500
                worker_specs.append((n_g, opp_path, opp_tag, w_seed))

        # 跨进程全局分层抽样 opp_mix（彻底消除单进程 n_pairs=1 引发的二项方差误熔断）
        total_pairs_ep = sum(n_g // 2 for n_g, _, _, _ in worker_specs) if paired_antithetic else 0
        global_pair_u: List[float] = []
        if total_pairs_ep > 0:
            global_pair_u = [(k + main_rng.random()) / float(total_pairs_ep) for k in range(total_pairs_ep)]
            main_rng.shuffle(global_pair_u)

        if use_gpu_srv and worker_specs:
            import multiprocessing as mp
            from .gpu_infer_server import GPUInferenceServer, init_gpu_worker

            slot_models: Dict[int, JunqiNet] = {0: net}
            path_to_slot: Dict[str, int] = {}
            next_slot = 1
            jobs = []
            u_cursor = 0
            for n_g, opp_path, opp_tag, w_seed in worker_specs:
                abs_p = os.path.abspath(opp_path)
                if abs_p not in path_to_slot:
                    opp_payload = torch.load(opp_path, map_location="cpu", weights_only=False)
                    opp_net = build_opponent_net(opp_payload, device=device)
                    if opp_net is not None:
                        slot_models[next_slot] = opp_net
                        path_to_slot[abs_p] = next_slot
                        next_slot += 1
                    else:
                        path_to_slot[abs_p] = -1
                n_p_w = (n_g // 2) if paired_antithetic else 0
                w_pair_u = tuple(global_pair_u[u_cursor : u_cursor + n_p_w]) if n_p_w > 0 else None
                u_cursor += n_p_w
                jobs.append((
                    0, path_to_slot[abs_p], n_g, sims, 0.6, "cpu", w_seed,
                    curriculum_prob, midgame_prob, resign_enabled, opp_mix,
                    mcts_batch_size, opp_tag, contempt, focal_sims, focal_prob, micro_prob,
                    draw_policy_max_quiet, asym_prob, early_dead_draw, use_gumbel,
                    tactical_leaf_qsearch, strategic_prob, official_rules, elite_expert,
                    fast_sims, paired_antithetic, explore_branch_prob, explore_branch_max_ply,
                    mc_levels, speed_tiebreak, expert_depth, expert_time_ms, w_pair_u,
                ))

            ctx = mp.get_context("spawn")
            with GPUInferenceServer(slot_models, num_workers=len(jobs), device=device) as gpu_srv:
                with ctx.Pool(processes=len(jobs), initializer=init_gpu_worker,
                              initargs=gpu_srv.worker_initargs()) as pool:
                    results = pool.map(_selfplay_worker_chunk, jobs)
                gs = gpu_srv.stats_summary()
            print(f"GPU集中推理遥测 | 批次: {gs['batches']} | 评估局面: {gs['states']} | "
                  f"均批宽: {gs['avg_batch_states']} | 纯GPU耗时: {gs['gpu_forward_sec']}s | "
                  f"端到端吞吐: {gs['states_per_wall_sec']} 局面/s", flush=True)
        else:
            cand_payload = {
                "model_state": net.state_dict(),
                "in_channels": net.in_channels,
                "num_blocks": len(net.blocks),
                "channels": net.in_conv[0].out_channels,
                "scalar_skip": bool(getattr(net, "scalar_skip", False)),
                "attn_blocks": int(getattr(net, "attn_blocks", 0)),
                "use_pointer_policy": bool(getattr(net, "use_pointer_policy", False)),
                "use_card_scalars": bool(getattr(net, "use_card_scalars", False)),
                "use_macro_wdl": bool(getattr(net, "use_macro_wdl", False)),
                "use_v8_arch": bool(getattr(net, "use_v8_arch", False)),
                "ptr_dim": int(getattr(net, "ptr_dim", 64)),
            }
            jobs = []
            u_cursor = 0
            for n_g, opp_path, opp_tag, w_seed in worker_specs:
                opp_dict = torch.load(opp_path, map_location="cpu", weights_only=False)
                n_p_w = (n_g // 2) if paired_antithetic else 0
                w_pair_u = tuple(global_pair_u[u_cursor : u_cursor + n_p_w]) if n_p_w > 0 else None
                u_cursor += n_p_w
                jobs.append((
                    cand_payload, opp_dict, n_g, sims, 0.6, "cpu", w_seed,
                    curriculum_prob, midgame_prob, resign_enabled, opp_mix,
                    mcts_batch_size, opp_tag, contempt, focal_sims, focal_prob, micro_prob,
                    draw_policy_max_quiet, asym_prob, early_dead_draw, use_gumbel,
                    tactical_leaf_qsearch, strategic_prob, official_rules, elite_expert,
                    fast_sims, paired_antithetic, explore_branch_prob, explore_branch_max_ply,
                    mc_levels, speed_tiebreak, expert_depth, expert_time_ms, w_pair_u,
                ))
            if workers > 1 and len(jobs) > 1:
                with Pool(len(jobs)) as pool:
                    results = pool.map(_selfplay_worker_chunk, jobs)
            else:
                results = [_selfplay_worker_chunk(j) for j in jobs]

        opp_mix_total = Counter()
        reason_total = Counter()
        decisive_games = 0
        total_plies = 0
        n_finished = 0
        new_p_added = 0
        dropped_p_total = 0
        pcr_full_total = 0
        pcr_fast_total = 0
        branch_exp_total = 0
        paired_buckets: Dict[int, List[dict]] = {}
        for p_samples, v_samples, opp_counts, game_records in results:
            opp_mix_total.update(opp_counts)
            new_p_added += len(p_samples)
            for s in p_samples:
                buffer.add_policy(s)
            for s in v_samples:
                buffer.add_value(s)
            for rec in game_records:
                reason_total[rec.get("reason") or "unknown"] += 1
                if rec.get("winner") is not None and rec["winner"] != -1:
                    decisive_games += 1
                total_plies += rec.get("plies", 0)
                dropped_p_total += int(rec.get("dropped_draw_policy", 0))
                pcr_full_total += int(rec.get("pcr_full_steps", 0))
                pcr_fast_total += int(rec.get("pcr_fast_steps", 0))
                branch_exp_total += int(rec.get("branch_explores", 0))
                if "pair_id" in rec:
                    paired_buckets.setdefault(int(rec["pair_id"]), []).append(rec)
                n_finished += 1

        # 汇总同阵镜像双局遥测（对非 mirror 对手盘面实时反映无运气偏置的候选净胜趋势）
        paired_summary: Optional[dict] = None
        if paired_buckets:
            p_boards = 0
            p_non_mirror_boards = 0
            p_cand_pts = 0.0
            p_non_mirror_pts = 0.0
            p_cand_w = p_cand_d = p_cand_l = 0
            for _pid, pair_recs in paired_buckets.items():
                if len(pair_recs) != 2:
                    continue
                p_boards += 1
                pair_pts = 0.0
                for pr in pair_recs:
                    w = pr.get("winner")
                    cs = int(pr.get("cand_seat", 0))
                    if w is None or w == -1:
                        pair_pts += 0.5
                        p_cand_d += 1
                    elif w == cs:
                        pair_pts += 1.0
                        p_cand_w += 1
                    else:
                        p_cand_l += 1
                p_cand_pts += pair_pts
                if pair_recs[0].get("opp_type") != "mirror":
                    p_non_mirror_boards += 1
                    p_non_mirror_pts += pair_pts
            paired_summary = {
                "boards": p_boards,
                "cand_w": p_cand_w,
                "cand_d": p_cand_d,
                "cand_l": p_cand_l,
                "score_rate": round(p_cand_pts / max(1, p_boards * 2), 4),
                "vs_opp_boards": p_non_mirror_boards,
                "vs_opp_score_rate": (
                    round(p_non_mirror_pts / max(1, p_non_mirror_boards * 2), 4)
                    if p_non_mirror_boards > 0 else None
                ),
            }

        # ⚠️ opp_mix_total 同时含 5 个主键与 best 的 2 个子键（best_released/
        # best_snapshot）；汇总口径见 summarize_opponent_mix 的 docstring
        # （分母只取主键，否则 best 被重复计入）。
        opponent_mix, opp_mix_subsplit, mix_dev = summarize_opponent_mix(
            opp_mix_total, opp_mix)
        decisive_rate = decisive_games / max(n_finished, 1)
        reason_mix = {k: round(v / max(n_finished, 1), 3)
                      for k, v in reason_total.most_common()}
        asym_cnt = int(opp_mix_total.get("asym_breakout", 0))
        print(f"自对弈完成 | 总 Policy 样本: {buffer.total_policy_samples()}, 总 Value 样本: {buffer.total_value_samples()} | 实际对手占比: {opponent_mix}", flush=True)
        if opp_mix_subsplit:
            print(f"  best 对手来源拆分（占 best 内部比例）: {opp_mix_subsplit}", flush=True)
        # P4.4 门槛口径：配置与实际偏差 >10pp 视为不合格，这里显式给出偏差供熔断/审计
        print(f"  对手占比 vs 配置偏差 (pp): {mix_dev}", flush=True)
        pcr_tot = pcr_full_total + pcr_fast_total
        pcr_msg = f" | PCR全步={pcr_full_total}/{pcr_tot} ({100.0 * pcr_full_total / max(1, pcr_tot):.1f}%)" if pcr_tot > 0 else ""
        br_msg = f" | 分叉探索={branch_exp_total}" if branch_exp_total > 0 else ""
        pair_msg = (
            f" | 镜像双局={paired_summary['boards']}副 (vs对手得分={paired_summary['vs_opp_score_rate']})"
            if paired_summary else ""
        )
        print(f"对局质量 | 决胜率: {decisive_rate:.1%} ({decisive_games}/{n_finished}) | "
              f"平均局长: {total_plies / max(n_finished, 1):.0f} 手 | 终局原因分布: {reason_mix} | "
              f"和棋尾段Policy滤除: {dropped_p_total} 步"
              + (f" | 不对称破和局: {asym_cnt}" if asym_cnt else "")
              + pcr_msg + br_msg + pair_msg, flush=True)

        # 网络参数优化（GPU 训练，按本轮新增样本 ~2x 回放比封顶步数防过拟合）
        cur_lr = lr_for_epoch(lr, ep, start_epoch, end_epoch, schedule=lr_schedule)
        for _g in optimizer.param_groups:
            _g["lr"] = cur_lr * float(_g.get("lr_mult", 1.0))
        target_steps = min(120, max(25, (max(new_p_added, batch_size * 10) * 2) // batch_size))
        print(f"优化神经网络参数 (Policy + Value + Aux on {device.upper()}, "
              f"lr={cur_lr:.2e}, steps={target_steps}, kl_guard={policy_kl_weight})...",
              flush=True)
        loss, p_loss, v_loss, aux_loss = train_epoch(
            net, buffer, optimizer, batch_size=batch_size,
            steps_per_epoch=target_steps,
            device=device,
            anchor_net=anchor_net,
            policy_kl_weight=policy_kl_weight,
            p1_train_data=p1_tr_cache,
            p1_val_mix=0.50,
            blunder_policy_data=blunder_p_cache,
            blunder_policy_mix=blunder_policy_mix,
        )
        print(f"优化完成 | 总 Loss: {loss:.4f} (Policy: {p_loss:.4f}, Value: {v_loss:.4f}, Aux: {aux_loss:.4f})", flush=True)

        # 每轮 Value 重锚（P3 修订 2026-09-14）：联合训练漂移主干特征 → Value 头失准。
        # 冻结主干、仅训 Value 头（池客观终局样本 + p1_v5 官方客观标签），成本约 2-3s/轮。
        anchor_res = None
        if reanchor_enabled:
            try:
                anchor_res = reanchor_value_head(net, buffer, device,
                                                 seed=seed * 31 + ep,
                                                 p1_dir=eff_anchor_dir,
                                                 p1_ratio=anchor_p1_ratio)
                print(f"每轮 Value 重锚 | 验证平衡acc={anchor_res['val_balanced_acc']:.3f} "
                      f"MAE={anchor_res['val_mae']:.4f} | 数据源 {anchor_res['sources']}",
                      flush=True)
            except (RuntimeError, FileNotFoundError) as exc:
                print(f"⚠️ Value 重锚跳过：{type(exc).__name__}: {exc}", flush=True)

        # Value 健康度探针：独立留出集（9,381 条官方客观标签，未参与早停）
        health = probe_value_health(net, device, p1_dir=eff_anchor_dir)
        health_ok, health_detail = value_acceptance(health)
        accept_streak = accept_streak + 1 if health_ok else 0
        print(f"Value 健康探针({eff_anchor_dir}/test) | 平衡acc={health['balanced_acc']:.3f} "
              f"AUC={float(health.get('auc') or 0.0):.3f} "
              f"MAE={health['mae']:.3f} 原始acc={health['class_acc']:.3f} "
              f"预测分布={health['pred_counts']} 塌缩={health['collapse_warning']} | "
              f"验收 {'✅达标' if health_ok else '❌未达标'} 连续 {accept_streak} 轮（{health_detail}）",
              flush=True)

        # 运行靶场基准评测（降级为固定回归探针，仅 36 题，不作为 Value 验收依据）
        from .benchmark import evaluate_net_benchmark, save_metrics_report
        bm_res = evaluate_net_benchmark(net, device=device)
        print(f"靶场回归探针 | Value MAE: {bm_res['value_mae_overall']:.4f}, 三分类准确率: {bm_res['value_class_acc']*100:.1f}%", flush=True)
        save_metrics_report({
            "value_mae": bm_res,
            "training_status": {"epoch": ep, "loss": loss, "p_loss": p_loss, "v_loss": v_loss, "elo": current_elo}
        }, output_dir="metrics")

        # 门控评测（§3.1.4 重设计）：候选落盘后与已发布 best 对抗
        cand_pt = os.path.join(out_dir, "_candidate_gate.pt")
        net.save(cand_pt)
        eff_gate_sims = sims if gate_sims is None else max(1, int(gate_sims))
        if eval_games > 0:
            print(f"执行门控评测 (候选 vs 已发布 best，每阶段/方向 {eval_games} 局, gate_sims={eff_gate_sims})...")
            stage_stats, ref_score = evaluate_gate(
                cand_pt, best_path, sims=eff_gate_sims, games_per_side=eval_games,
                seed=gate_seed, workers=workers, ref_games=ref_games,
                device=device)
            ov = stage_stats["overall"]
            ov_score, _ = _stage_score(ov)
            print(f"门控总体: 胜 {ov['wins']} / 和 {ov['draws']} / 负 {ov['losses']} | 得分 {ov_score:.3f}", flush=True)
            for name in (*GATE_STAGES, "random"):
                sc, n = _stage_score(stage_stats[name])
                print(f"  阶段 {name:<8} 得分 {sc:.3f} ({n} 局) 终局原因: {stage_stats[name]['reasons']}", flush=True)
            if ref_score is not None:
                print(f"  参考 vs search2: 得分 {ref_score:.3f}（仅记录）", flush=True)

            promote, reason = inloop_gate_decision(
                stage_stats, inloop_gate_promote=inloop_gate_promote,
                ref_score=ref_score, prev_ref_score=_prev_ref_score(),
                value_health=health)
            if not inloop_gate_promote:
                print(f"轮内门控：{reason}", flush=True)
            # C9 + 锚定口径修正：候选对已发布基准 (anchor_elo) 直接换算当轮真实相对 Elo，
            # 仅在 promote=True 更新 best.pt 时同步抬升 anchor_elo，杜绝未晋升轮次的累加伪漂移。
            prev_elo = current_elo
            current_elo = elo_update_from_score(anchor_elo, ov_score, stage_stats["overall"]["games"])
            if promote:
                anchor_elo = current_elo
                print(f"🎉 晋升成功：{reason} → 更新 best.pt (新基准 Elo={anchor_elo:.1f})", flush=True)
                net.save(best_path)
                snapshot_path = os.path.join(pool_dir, f"step_ep{ep}.pt")
                net.save(snapshot_path)
                pool_models.append(snapshot_path)
                if len(pool_models) > 8:
                    pool_models.pop(0)
            else:
                # §3.1.3：门控失败不回滚候选训练进度，仅不更新发布模型
                print(f"⚠️ 未达晋升条件：{reason}（候选训练进度保留，不回滚）", flush=True)
            print(f"Elo 评估（vs 基准 {anchor_elo:.1f}）：上轮 {prev_elo:.1f} → 本轮 {current_elo:.1f} "
                  f"（得分率 {ov_score:.3f}，n={stage_stats['overall']['games']}）", flush=True)
        else:
            empty_s = {"wins": 0, "draws": 0, "losses": 0, "games": 0, "reasons": {}}
            stage_stats = {k: dict(empty_s) for k in (*GATE_STAGES, "random", "overall")}
            ov = stage_stats["overall"]
            ov_score, ref_score = 0.5, None
            promote, reason = False, "轮内门控已跳过 (eval_games=0)"
            print(f"跳过轮内门控 (eval_games=0)；保持估算 Elo={current_elo:.1f}", flush=True)

        cb_tripped, cb_triggers, cb_warnings = False, [], []
        if circuit_breaker:
            cb_tripped, cb_triggers, cb_warnings, cb_state = check_circuit_breaker(
                loss_vals=(loss, p_loss, v_loss, aux_loss),
                reason_mix=reason_mix,
                decisive_games=decisive_games,
                n_games=n_finished,
                mix_dev_pp=mix_dev,
                health=health,
                baseline_health=baseline_health,
                prev_state=cb_state,
                rep_trip_limit=rep_trip_limit,
                rep_consec_limit=rep_consec_limit,
            )
            for w_msg in cb_warnings:
                print(f"⚠️ [P4.4 熔断预警] {w_msg}", flush=True)

        # 每轮保存完整检查点（熔断触发时强制完整落盘经验池以保留故障现场）
        save_buf = True if cb_tripped else should_save_buffer(ep, end_epoch, buffer_save_every)
        if not save_buf:
            print(f"跳过经验池落盘（每 {buffer_save_every} 轮一次），"
                  f"仅保存网络/优化器状态", flush=True)
        save_checkpoint(ckpt_path, net, optimizer, ep, current_elo, main_rng, buffer,
                        save_buffer=save_buf, anchor_elo=anchor_elo)
        if snapshot_every > 0 and health_ok and not cb_tripped and (ep % int(snapshot_every) == 0 or ep == end_epoch - 1):
            traj_snap = os.path.join(out_dir, f"traj_ep{ep:02d}.pt")
            net.save(traj_snap)
            if ep == start_epoch + max(1, epochs // 2) - 1 and traj_snap not in pool_models:
                pool_models.append(traj_snap)

        elapsed = time.time() - t0
        log_entry = {
            "epoch": ep,
            "loss": round(loss, 4),
            "p_loss": round(p_loss, 4),
            "v_loss": round(v_loss, 4),
            "aux_loss": round(aux_loss, 4),
            "lr": round(cur_lr, 8),
            "lr_schedule": lr_schedule,
            "opp_preset": opp_preset,
            "inloop_gate_promote": inloop_gate_promote,
            "value_health": {
                "balanced_acc": round(health["balanced_acc"], 4),
                "auc": round(float(health.get("auc") or 0.0), 4),
                "mae": round(health["mae"], 4),
                "class_acc": round(health["class_acc"], 4),
                "pred_counts": health["pred_counts"],
                "per_class_recall": health["per_class_recall"],
                "collapse_warning": health["collapse_warning"],
            },
            "value_accepted": health_ok,
            "value_accept_streak": accept_streak,
            "reanchor": None if anchor_res is None else {
                "val_balanced_acc": anchor_res["val_balanced_acc"],
                "val_mae": anchor_res["val_mae"],
                "best_epoch": anchor_res["best_epoch"],
                "sources": anchor_res["sources"],
            },
            "benchmark_regression": {
                "value_mae": round(bm_res["value_mae_overall"], 4),
                "value_class_acc": round(bm_res["value_class_acc"], 4),
            },
            "gate_score": round(ov_score, 3),
            "gate_wins": ov["wins"], "gate_draws": ov["draws"], "gate_losses": ov["losses"],
            "stage_scores": {k: round(_stage_score(v)[0], 3)
                             for k, v in stage_stats.items() if k != "ref_vs_search2"},
            "gate_reasons": ov["reasons"],
            "opponent_mix": opponent_mix,
            # P3/B1：best 内部来源拆分 + 与配置的偏差（pp），供 P4.4 熔断直接消费
            "opponent_mix_subsplit": opp_mix_subsplit,
            "opponent_mix_deviation_pp": mix_dev,
            "mcts_batch_size": mcts_batch_size,
            "ref_vs_search2": None if ref_score is None else round(ref_score, 3),
            "promoted": promote,
            "gate_decision": reason,
            "gate_sims": eff_gate_sims,
            "anchor_elo": round(anchor_elo, 1),
            "elo": round(current_elo, 1),
            "circuit_broken": cb_tripped,
            "circuit_triggers": cb_triggers,
            "circuit_warnings": cb_warnings,
            "pcr_full_steps": pcr_full_total,
            "pcr_fast_steps": pcr_fast_total,
            "branch_explores": branch_exp_total,
            "paired_summary": paired_summary,
            "games_finished": n_finished,
            "decisive_games": decisive_games,
            "avg_plies": round(total_plies / max(n_finished, 1), 1),
            "time_sec": round(elapsed, 1),
        }
        with open(elo_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        print(f"Epoch {ep} 耗时: {elapsed:.1f}s | 当前估算 Elo: {current_elo:.1f}", flush=True)

        if cb_tripped:
            fault_path = os.path.join(out_dir, "circuit_breaker_fault.json")
            fault_payload = {
                "epoch": ep,
                "triggers": cb_triggers,
                "warnings": cb_warnings,
                "baseline_health": baseline_health,
                "current_health": log_entry["value_health"],
                "reason_mix": reason_mix,
                "opponent_mix": opponent_mix,
                "opponent_mix_deviation_pp": mix_dev,
                "checkpoint_preserved": ckpt_path,
                "best_preserved": best_path,
            }
            with open(fault_path, "w", encoding="utf-8") as f:
                json.dump(fault_payload, f, ensure_ascii=False, indent=2)
            print(f"\n🛑 [P4.4 自动熔断触发] 第 {ep} 轮检测到异常：{cb_triggers}\n"
                  f"    已完整保留候选检查点、经验池与故障现场快照: {fault_path}（未清空进度、未触碰 best.pt），安全暂停训练。",
                  flush=True)
            break

    return net


def main():
    default_workers = min(8, os.cpu_count() or 4)
    parser = argparse.ArgumentParser(description="军棋翻棋深度强化学习自训练 V2.3 (P0 收尾版)")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--games", type=int, default=40, help="每轮自对弈局数")
    parser.add_argument("--sims", type=int, default=60, help="MCTS 每手模拟次数")
    parser.add_argument("--eval-games", type=int, default=32,
                        help="门控评测：每阶段每方向局数（S1 起默认 32；正式晋级建议 ≥200）")
    parser.add_argument("--ref-games", type=int, default=6,
                        help="vs search2 参考对抗：每阶段局数（仅记录，0=关闭）")
    parser.add_argument("--workers", type=int, default=default_workers, help="并发 Worker 进程数")
    parser.add_argument("--curriculum-prob", type=float, default=0.3, help="残局课程采样概率")
    parser.add_argument("--midgame-prob", type=float, default=0.1,
                        help="S2：中盘评测集起始局面注入概率（开局多样性）")
    parser.add_argument("--micro-prob", type=float, default=0.0,
                        help="原生 12×5 四大微战区快战采样概率（如 0.50，单局 30~50 手高密度终局信号）")
    parser.add_argument("--strategic-prob", type=float, default=0.0,
                        help="V7 四大宏观大局观沙盒（保工破雷/持炸求拖和/抢营翻棋/满营跨界）实战推演概率")
    parser.add_argument("--batch-size", type=int, default=128, help="批处理大小")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR,
                        help="学习率（P3 修订：默认 1e-4。受控实验证据——1e-3 微调一轮即把 "
                             "Value 平衡准确率 0.763→0.567 且策略学得更差；1e-4 保持 0.713）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--out-dir", type=str, default="models", help="模型输出目录")
    parser.add_argument("--device", type=str, default=None, help="计算设备 (cuda/cpu)")
    parser.add_argument("--fresh", action="store_true", help="忽略已有检查点，从头训练")
    parser.add_argument("--no-reanchor", action="store_true",
                        help="P3 修订回滚开关：关闭每轮 Value 重锚（此时仅低学习率起作用）")
    parser.add_argument("--anchor-p1-ratio", type=float, default=ANCHOR_P1_RATIO,
                        help="重锚数据集中 p1_v5 官方客观标签占比（默认 0.30）")
    parser.add_argument("--pool-weights", type=str, default="fixed",
                        choices=("fixed", "adaptive"),
                        help="Policy 分桶权重模式：fixed=已验证基线；adaptive=√桶容量（修复池失衡）")
    parser.add_argument("--lr-schedule", type=str, default="constant",
                        choices=("constant", "cosine"),
                        help="学习率调度：constant=已验证基线；cosine=余弦衰减到 base/5")
    parser.add_argument("--opp-preset", type=str, default="baseline",
                        choices=tuple(OPP_MIX_PRESETS),
                        help="对手配比预置：baseline=已验证基线（mirror .5/expert .1）；"
                             "diverse=mirror .3/expert .2（批次 3 对手结构）")
    parser.add_argument("--inloop-gate-promote", action="store_true",
                        help="回滚开关：恢复轮内 n=16 门控的晋升判定（默认已降级为只记录，"
                             "晋升改由正式 SPRT 门控裁定）")
    parser.add_argument("--rebase-baseline", action="store_true",
                        help="S0：用 bc_best.pt 重建发布基线（旧 best 备份），并清空候选进度")
    parser.add_argument("--base", type=str, default=None,
                        help="显式指定热启动基座权重路径（跳过 Value 健康度探测）。"
                             "不指定时按实测 Value 健康度在候选表中自动选择")
    parser.add_argument("--require-healthy-base", action="store_true",
                        help="硬门槛：无基座通过 Value 验收"
                             "（平衡acc≥0.45、MAE<0.55、AUC≥0.70、无塌缩）时直接报错，"
                             "而不是退化为'准确率最高的那个'")
    parser.add_argument("--require-resign-safe", action="store_true",
                        help="硬门槛：基座的**认输安全性**也必须达标"
                             f"（忠实模拟 ResignTracker，触发精度 ≥{VALUE_RESIGN_MIN_PRECISION}、"
                             f"砍 plies ≤{VALUE_RESIGN_MAX_CUT * 100:.0f}%、且会触发）。"
                             "默认只告警：当前没有任何干净血缘基座达标 ⇒ 认输应保持关闭")

    parser.add_argument("--use-gumbel", action="store_true",
                        help="启用 Gumbel Sequential Halving + 翻棋暗池分层精确期望 MCTS")
    parser.add_argument("--tactical-leaf-qsearch", action="store_true",
                        help="启用纯公共态 C++ 浅层 QSearch 叶节点战术校准")
    parser.add_argument("--fast-sims", type=int, default=0,
                        help="真 Playout Cap Randomization 快步模拟数（如 16；>0 时非焦点步快步推进不进 Policy 池）")
    parser.add_argument("--focal-sims", type=int, default=0,
                        help="全步/焦点步高模拟数（如 128）")
    parser.add_argument("--focal-prob", type=float, default=0.0,
                        help="全步/焦点步采样基础概率（如 0.22）")
    parser.add_argument("--paired-antithetic", action="store_true",
                        help="开启同初始暗阵镜像双局（Antithetic Paired Self-Play，抵消牌运方差）")
    parser.add_argument("--explore-branch-prob", type=float, default=0.0,
                        help="开中局受控非恶手次优分叉探索概率（如 0.10，不污染 Policy 目标）")
    parser.add_argument("--explore-branch-max-ply", type=int, default=28,
                        help="主动分叉探索生效的最大 ply 上限（默认 28）")
    parser.add_argument("--multi-contempt", type=str, default="",
                        help="多档激进度列表（逗号分隔，如 0.0,0.18,0.36）")
    parser.add_argument("--speed-tiebreak", type=float, default=0.0,
                        help="MCTS 零和步距速胜打破平局微调系数（如 0.004，严禁修改训练 Value 标签）")
    args = parser.parse_args()
    mc_parsed = tuple(float(x.strip()) for x in args.multi_contempt.split(",") if x.strip()) if args.multi_contempt else ()
    run_training(
        epochs=args.epochs,
        games_per_epoch=args.games,
        sims=args.sims,
        eval_games=args.eval_games,
        ref_games=args.ref_games,
        workers=args.workers,
        curriculum_prob=args.curriculum_prob,
        midgame_prob=args.midgame_prob,
        micro_prob=args.micro_prob,
        strategic_prob=args.strategic_prob,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_dir=args.out_dir,
        device=args.device,
        fresh=args.fresh,
        rebase_baseline=args.rebase_baseline,
        reanchor_enabled=not args.no_reanchor,
        anchor_p1_ratio=args.anchor_p1_ratio,
        pool_weights=args.pool_weights,
        opp_preset=args.opp_preset,
        inloop_gate_promote=args.inloop_gate_promote,
        lr_schedule=args.lr_schedule,
        base=args.base,
        require_healthy_base=args.require_healthy_base,
        require_resign_safe=args.require_resign_safe,
        use_gumbel=args.use_gumbel,
        tactical_leaf_qsearch=args.tactical_leaf_qsearch,
        fast_sims=args.fast_sims,
        focal_sims=args.focal_sims,
        focal_prob=args.focal_prob,
        paired_antithetic=args.paired_antithetic,
        explore_branch_prob=args.explore_branch_prob,
        explore_branch_max_ply=args.explore_branch_max_ply,
        multi_contempt_levels=mc_parsed,
        speed_tiebreak=args.speed_tiebreak,
    )


if __name__ == "__main__":
    main()
