"""决策核心：PIMC 完全信息蒙特卡洛 + negamax(alpha-beta) + 公开信息估值。

不完全信息处理：每个决策点采样 K 个与公开信息一致的完整世界（暗子
身份精确均匀采样），世界内按完全信息搜索，根动作取跨世界期望。
选择 PIMC 而非期望估值的原因：期望法会给"翻开自己的子"虚增物质分，
导致 AI 迷恋翻子、错失免费吃子；PIMC 叶子按世界真实子力计分，无此偏差。
"""
from __future__ import annotations

import math
import os
import random
import time

from .analysis import fortress_score
from .config import EvalWeights, SearchConfig
from .eval_expert import evaluate_expert, iter_direct_attack_targets
from .rules import (CAMPS, COMPOSITION, NEIGHBORS, Rank, battle, is_camp,
                    is_hq, other)
from .apk_agent import ApkNativeAgent
from .search import ExpertSearchEngine
from .state import WIN_SCORE, Action, GameState, position_key
from .tt import TranspositionTable
from .zobrist import compute_zobrist

REP_PENALTY = 150.0    # 走成"即将循环判和"局面的罚分（高于常规战术分，低于胜负分）


def evaluate(state: GameState, seat: int, w: EvalWeights) -> float:
    """公开信息估值（seat 视角）。暗子按剩余池精确构成摊派期望价值。
    注意：剩余池 = 总构成 − 明子 − 阵亡，与“存活数 − 明子数”不同口径，
    后者在公共局面（存在暗子）下会双减阵亡子造成系统性低估；
    PIMC 全翻开世界里两者重合，故该修正在世界内搜索中行为不变。"""
    my = state.seat_color[seat]
    opp = other(my)
    my_revealed = 0.0
    opp_revealed = 0.0
    for pc in state.board.values():
        if pc.revealed:
            v = w.piece[pc.rank]
            if pc.color == my:
                my_revealed += v
            else:
                opp_revealed += v
    hidden = any(not pc.revealed for pc in state.board.values())
    if hidden:
        # 暗子池精确构成（公开信息）：按颜色将池价值摊派给双方，
        # 位置与身份细节不可知，只计入物质期望，不产生虚假的翻子增值。
        my_pool = opp_pool = 0.0
        for (clr, rk), n in state.remaining_types().items():
            v = n * w.piece[rk]
            if clr == my:
                my_pool += v
            elif clr == opp:
                opp_pool += v
        score = (my_revealed + my_pool) - (opp_revealed + opp_pool)
    else:
        score = my_revealed - opp_revealed

    my_revealed_pieces = [(p, pc) for p, pc in state.board.items()
                          if pc.revealed]
    for pos, pc in my_revealed_pieces:                    # 位置项
        if is_camp(pos):
            score += w.camp_occ if pc.color == my else -w.camp_occ
            # 围杀压力：营内子每邻接一个敌子（含暗子）都是潜在围杀点
            siege = sum(1 for np in NEIGHBORS[pos]
                        if (e := state.board.get(np)) is not None
                        and e.color != pc.color)
            score += (w.camp_siege if pc.color == my else -w.camp_siege) * siege
        if is_hq(pos) and pc.rank != Rank.QI:
            score += w.hq_locked if pc.color == my else -w.hq_locked

    def pieces_of(color):
        return [(p, pc) for p, pc in my_revealed_pieces if pc.color == color]

    mine = pieces_of(my)
    theirs = pieces_of(opp)
    my_flag = next(((p, pc) for p, pc in mine if pc.rank == Rank.QI), None)
    opp_flag = next(((p, pc) for p, pc in theirs if pc.rank == Rank.QI), None)

    # 扛旗资格（与 state._attackable 同口径）：默认只有工兵能扛旗，且需先清光
    # 旗主一方的地雷——不满足条件的"威胁"不是真威胁，不计分。
    def can_take_flag(flag_color: str, attacker_rank: Rank) -> bool:
        if attacker_rank == Rank.LEI:
            return False
        if state.cfg.flag_gong_only and attacker_rank != Rank.GONG:
            return False
        if state.cfg.flag_needs_mines_cleared:
            mines_left = COMPOSITION[Rank.LEI] - sum(
                1 for d in state.dead
                if d.color == flag_color and d.rank == Rank.LEI)
            if mines_left > 0:
                return False
        return True

    # 军旗暴露：相邻（含行营斜道）有能扛旗的敌明子
    def flag_threat(flag_pos, flag_color, attackers):
        return any(flag_pos in NEIGHBORS[ap] and can_take_flag(flag_color, e.rank)
                   for ap, e in attackers)

    if my_flag and flag_threat(my_flag[0], my, theirs):
        score -= w.flag_exposed
    if opp_flag and flag_threat(opp_flag[0], opp, mine):
        score += w.flag_exposed

    # 相邻明子的威胁/机会（正交+斜道一环）。行营内的子不可被攻击：
    # 作为攻击目标是假机会，作为被威胁对象是假风险，一律跳过。
    for pos, e in theirs:
        if e.rank == Rank.QI:
            continue
        best_gain = 0.0
        for np in NEIGHBORS[pos]:
            if is_camp(np):
                continue
            m = state.board.get(np)
            if m is None or not m.revealed or m.color != my or m.rank == Rank.QI:
                continue
            res = battle(e.rank, m.rank)
            v = w.piece[m.rank]
            if res == "attacker_wins":
                best_gain = max(best_gain, v)
            elif res == "both_die":
                best_gain = max(best_gain, v * 0.5)
        score -= w.threat * best_gain
    for pos, m in mine:
        if m.rank == Rank.QI:
            continue
        best_gain = 0.0
        for np in NEIGHBORS[pos]:
            if is_camp(np):
                continue
            e = state.board.get(np)
            if e is None or not e.revealed or e.color != opp or e.rank == Rank.QI:
                continue
            res = battle(m.rank, e.rank)
            v = w.piece[e.rank]
            if res == "attacker_wins":
                best_gain = max(best_gain, v)
            elif res == "both_die":
                best_gain = max(best_gain, v * 0.5)
        # 行营内的子不可被反吃，其发起的威胁接近无风险，给高权重
        score += (w.attack_camp if is_camp(pos) else w.attack) * best_gain

    # ---- A2 增强项（基线 §4.2：行营势力 / 死区势能 / 暗子时差）----
    # 1) 行营势力范围：贴近空行营的活动子 = 占营/扩张潜力（已占营由 camp_occ 计）。
    #    只统计明子（公共信息），不计暗子。
    zone_net = 0
    for cp in CAMPS:
        if cp in state.board:
            continue
        for np_ in NEIGHBORS[cp]:
            e = state.board.get(np_)
            if e is not None and e.revealed and e.rank not in (Rank.LEI, Rank.QI):
                zone_net += 1 if e.color == my else -1
    score += w.camp_zone * zone_net

    # 2) 死区势能：fortress_score 差——劣势方封死死区≈锁定和棋，
    #    估值必须反映“和棋势能”，否则搜索会放弃筑垒而求战致败。
    score += w.fortress * (fortress_score(state, seat)
                           - fortress_score(state, 1 - seat))

    # 3) 暗子时差：暗子激活需“先翻后走”两回合，活动明子数差 = 行动节奏优势。
    #    物质项已计暗子期望价值，此处补其“不可立即行动”的折价。
    my_active = sum(1 for p, pc in mine
                    if pc.rank not in (Rank.LEI, Rank.QI)
                    and not (state.cfg.hq_locks_pieces and is_hq(p)))
    opp_active = sum(1 for p, pc in theirs
                     if pc.rank not in (Rank.LEI, Rank.QI)
                     and not (state.cfg.hq_locks_pieces and is_hq(p)))
    score += w.hidden_tempo * (my_active - opp_active)
    return score


class Agent:
    """PIMC（完全信息蒙特卡洛）搜索代理。

    每个决策点采样 K 个与公开信息一致的完整世界；世界内暗子全部按采样
    结果翻开，双方在完全信息下 negamax(alpha-beta) 对弈，根动作取跨世界
    期望。叶子用世界真实子力计分——翻开动作因此不产生虚假的物质增值
    （期望估值法会高估翻子，本方法无此偏差）。

    已知偏差（PIMC 固有）：世界内双方对暗子"全知"，会略微高估针对暗子的
    战术（如炸弹猎杀司令）。双方对称受影响，用于比较走法仍然可靠。
    """

    def __init__(self, search: SearchConfig | None = None,
                 weights: EvalWeights | None = None, seed=None):
        self.cfg = search or SearchConfig()
        self.w = weights or EvalWeights()
        self.rng = random.Random(seed)
        self.nodes = 0

    # ------------------------------------------------------------- 根决策

    def choose_actions(self, state: GameState, topn: int = 1,
                       avoid: set | None = None):
        """返回 [(action, 跨世界平均分)] 按分降序，最多 topn 个。

        avoid：近期出现过的可观察局面键集合（对局层传入）。走完后命中这些
        键的动作视为"送对方循环判和/被捉长捉"，统一罚 REP_PENALTY——搜索
        本身看不到历史，重复规避只能在根节点做。"""
        acts = state.legal_actions()
        if not acts or state.is_terminal():
            return []
        if len(acts) == 1:
            return [(acts[0], 0.0)]
        rep_hits = set()
        if avoid:
            for a in acts:
                if a.kind == "move" and \
                        position_key(state.apply(a)) in avoid:
                    rep_hits.add(a)
        seat = state.turn
        worlds = [state.instantiate(state.sample_world(self.rng, reveal=True))
                  for _ in range(self.cfg.samples)]
        acc = {a: 0.0 for a in acts}
        for wst in worlds:
            ordered = self._order(wst, acts)
            for a in ordered:
                child = wst.apply(a)
                if self.cfg.depth <= 0:
                    acc[a] += evaluate(child, seat, self.w)
                else:
                    acc[a] += -self._negamax(child, self.cfg.depth - 1,
                                             -math.inf, math.inf)
        result = sorted(((a, s / self.cfg.samples - (REP_PENALTY if a in rep_hits else 0.0))
                         for a, s in acc.items()),
                        key=lambda t: t[1], reverse=True)
        return result[:topn]

    def select_action(self, state: GameState, avoid: set | None = None) -> Optional[Action]:
        """返回最优单步决策动作 (统一 Agent 规范)。"""
        scored = self.choose_actions(state, topn=1, avoid=avoid)
        if scored:
            return scored[0][0]
        acts = state.legal_actions()
        return acts[0] if acts else None

    # ------------------------------------------------------------- 搜索

    def _order(self, st: GameState, acts):
        """吃明子 > 普通走子/进营 > 翻子；吃子按被吃价值降序。"""

        def key(a: Action):
            if a.kind == "flip":
                return (2, 0.0)
            t = st.board.get(a.to)
            if t is not None and t.revealed and t.color != st.my_color():
                return (0, -self.w.piece[t.rank])
            return (1, 0.0)

        return sorted(acts, key=key)

    def _negamax(self, st: GameState, depth: int, alpha: float, beta: float) -> float:
        self.nodes += 1
        if st.winner is not None:
            if st.winner == -1:
                return 0.0
            win = WIN_SCORE - st.ply
            return win if st.winner == st.turn else -win
        if depth <= 0:
            return evaluate(st, st.turn, self.w)
        acts = st.legal_actions()
        if not acts:
            return -(WIN_SCORE - st.ply)
        best = -math.inf
        for a in self._order(st, acts):
            v = -self._negamax(st.apply(a), depth - 1, -beta, -alpha)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                if alpha >= beta:
                    break
        return best


class ExpertAgent:
    """专家级传统搜索引擎代理 (Star1 Expectiminimax + QSearch + TT + IDS + Dynamic Dominance)。

    借鉴计算机暗棋 (Chinese Dark Chess) 领域专家算法体系：
    - Star1 期望极大极小 (Expectiminimax) 严格评估暗子翻棋几率节点，彻底杜绝 PIMC 策略融合与透视眼幻觉
    - 静态搜索 (Quiescence Search) 消除吃子地平线盲区与战术震荡
    - 64 位 Zobrist 置换表 (Transposition Table) 深度剪枝与 PV 走法迁移
    - 专家级动态制霸矩阵、棋子机动力、死子惩罚与局部翻棋安全度评估
    - 迭代加深搜索 (IDS) 支持毫秒级时间预算管理
    """

    def __init__(self, search: SearchConfig | None = None,
                 weights: EvalWeights | None = None,
                 tt_size_power: int = 18,
                 seed: int | None = None):
        self.cfg = search or SearchConfig()
        self.w = weights or EvalWeights()
        qdepth = getattr(self.cfg, "qsearch_depth", 16)
        self.engine = ExpertSearchEngine(weights=self.w, tt_size_power=tt_size_power, seed=seed,
                                         qsearch_depth=qdepth)
        # 注：专家搜索核心（Expectiminimax + alpha-beta）为完全确定性算法，
        # self.rng 保留仅用于兼容外部可能访问 agent.rng 的场景；搜索结果不受 seed 影响。
        self.rng = random.Random(seed)

    @property
    def nodes(self) -> int:
        return self.engine.stats.nodes

    @property
    def stats(self):
        return self.engine.stats

    def choose_actions(self, state: GameState, topn: int = 1,
                       avoid: set | None = None,
                       return_stats: bool = False):
        """返回 [(action, score)] 列表，按分数降序。

        若 return_stats=True，则返回 (scored, stats)。
        """
        acts = state.legal_actions()
        if not acts or state.is_terminal():
            from .search import SearchStats
            res = []
            return (res, SearchStats()) if return_stats else res
        if len(acts) == 1:
            from .search import SearchStats
            res = [(acts[0], 0.0)]
            return (res, SearchStats()) if return_stats else res

        max_depth = max(1, self.cfg.depth)

        best_act, best_score, stats = self.engine.search(
            state,
            max_depth=max_depth,
            time_limit_ms=self.cfg.time_limit_ms,
            avoid=avoid,
            qsearch_depth=getattr(self.cfg, "qsearch_depth", 16),
            # C3 修复：需要 top-N 时必须拿精确分，否则 fail-low 动作只会拿到
            # 被 alpha 窗口截断的上界，展示与蒸馏都会失真。
            exact_root_scores=topn > 1,
        )

        if topn <= 1 or best_act is None:
            res = [(best_act or acts[0], best_score)]
        # 如果需要 topn 个候选走法，优先返回根节点真实搜索估值
        elif stats.root_scores:
            res = stats.root_scores[:topn]
        else:
            # C4 修复：无根节点搜索分（首层超时降级）时，原实现回退到
            # `engine._score_action` —— 那是量级 1e5 的 **move-ordering** 分，
            # 还额外给 best_act 加了 100_000，直接当估值分返回会彻底破坏量纲。
            # 现在只诚实地返回"当前最优 + 0 分"，绝不伪造候选与分值。
            res = [(best_act, 0.0)]

        if return_stats:
            return res, stats
        return res

    def select_action(self, state: GameState, avoid: set | None = None) -> Optional[Action]:
        """返回最优单步决策动作 (统一 Agent 规范)。"""
        scored = self.choose_actions(state, topn=1, avoid=avoid)
        if scored:
            return scored[0][0]
        acts = state.legal_actions()
        return acts[0] if acts else None


def win_probability(score: float, scale: float = 250.0) -> float:
    """把估值分粗略映射到胜率（仅用于展示，非严格校准）。"""
    return 1.0 / (1.0 + math.exp(-score / scale))


# P4（审查 P4）：评测/门控链路里每个 Worker 会为**每一局**重新构造策略，
# 原先每次都要从磁盘反序列化一份 ~34MB 权重并重建网络（默认 256 局/轮 ≈ 512 次）。
# 这里按 (绝对路径, mtime, 设备) 缓存**只读推理副本**：
#   - 仅缓存 load_from_file 的产物，缓存对象不参与训练（训练侧走 warmstart_candidate）；
#   - 以 mtime 作为失效键，权重文件被改写（晋升/重新蒸馏）后自动重新加载；
#   - 容量固定为 8（门控同时最多用到 cand/best/pool 快照各一）。
_NET_CACHE: dict = {}
_NET_CACHE_MAX = 8


def load_net_cached(model_path: str, device: str):
    """按路径+修改时间缓存权重加载，返回只读推理用网络（调用方不得原地训练）。"""
    from .net import JunqiNet

    try:
        key = (os.path.abspath(model_path), os.path.getmtime(model_path), str(device))
    except OSError:
        return JunqiNet.load_from_file(model_path, device=device)

    hit = _NET_CACHE.get(key)
    if hit is not None:
        return hit
    net = JunqiNet.load_from_file(model_path, device=device)
    if str(device).startswith("cuda"):
        import torch
        if torch.cuda.is_available():
            with torch.inference_mode():
                dummy = torch.zeros((1, int(getattr(net, "in_channels", 38)), 12, 5), device=device)
                net(dummy)
            torch.cuda.synchronize()
    if len(_NET_CACHE) >= _NET_CACHE_MAX:
        _NET_CACHE.pop(next(iter(_NET_CACHE)), None)
    _NET_CACHE[key] = net
    return net


class NNAgent:
    """深度学习策略-价值网络代理（支持纯网络策略与 MCTS 搜索）。"""

    def __init__(self, model_path: str | None = None, net=None,
                 simulations: int = 100, c_puct: float = 0.6,
                 device: str | None = None, seed: int | None = None,
                 batch_size: int = 1, use_gumbel: bool = False,
                 tactical_leaf_qsearch: bool | None = None):
        import torch
        from .net import JunqiNet
        from .mcts import MCTS

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.simulations = simulations
        self.c_puct = c_puct
        self.rng = random.Random(seed)

        if net is not None:
            self.net = net.to(device)
        elif model_path and str(model_path).startswith("__gpu_slot_") and str(model_path).endswith("__"):
            from .gpu_infer_server import RemoteJunqiNet
            slot_id = int(str(model_path)[len("__gpu_slot_"):-2])
            self.net = RemoteJunqiNet(slot_id=slot_id)
            if batch_size <= 1 and simulations >= 16:
                batch_size = min(8, simulations)
        elif model_path and os.path.exists(model_path):
            self.net = load_net_cached(model_path, device)
            if batch_size <= 1 and simulations >= 16 and str(device).startswith("cuda"):
                batch_size = min(8, simulations)
        else:
            self.net = JunqiNet().to(device)
            self.net.eval()

        self.use_gumbel = bool(use_gumbel)
        eff_tac_qs = False if tactical_leaf_qsearch is None else bool(tactical_leaf_qsearch)
        self.mcts = MCTS(self.net, simulations=simulations, c_puct=c_puct,
                         device=device, batch_size=batch_size,
                         use_gumbel=self.use_gumbel,
                         tactical_leaf_qsearch=eff_tac_qs)

    def choose_actions(self, state: GameState, topn: int = 1,
                       avoid: set | None = None,
                       history_counts: dict | None = None):
        """返回 [(action, score)] 列表。"""
        acts = state.legal_actions()
        if not acts or state.is_terminal():
            return []
        if len(acts) == 1:
            return [(acts[0], 1.0)]

        if self.simulations > 0:
            act, pi_vec, pi_dict, _, _ = self.mcts.search(state, temperature=1e-3, add_noise=False,
                                                        rng=self.rng, history_counts=history_counts,
                                                        avoid=avoid)
            scored = sorted(((a, pi_dict.get(a, 0.0)) for a in acts),
                            key=lambda t: t[1], reverse=True)
            return scored[:topn]
        else:
            policy_map, value = self.net.predict_state(state, seat=state.turn,
                                                       history_counts=history_counts,
                                                       device=self.device)
            from .state import position_key
            scored_list = []
            for a in acts:
                score = policy_map.get(a, 0.0)
                if avoid and position_key(state.apply(a)) in avoid:
                    score -= 100.0
                scored_list.append((a, score))
            scored_list.sort(key=lambda t: t[1], reverse=True)
            return scored_list[:topn]

    def select_action(self, state: GameState, avoid: set | None = None) -> Optional[Action]:
        """返回最优单步决策动作 (统一 Agent 规范)。"""
        scored = self.choose_actions(state, topn=1, avoid=avoid)
        if scored:
            return scored[0][0]
        acts = state.legal_actions()
        return acts[0] if acts else None


def default_play_model_path() -> str:
    """选择最健康的实战推理模型权重（优先选用正式晋升后的 best.pt / p3_selfplay_best.pt）。"""
    for cand in (
        "models/p3_selfplay_best.pt",
        "models/best.pt",
        "models/dual_distill_v1.pt",
        "models/value_v5_scalar.pt",
        "models/bc_v5.pt",
        "models/bc_best.pt",
    ):
        if os.path.exists(cand):
            return cand
    return "models/best.pt"


def default_v3_model_path() -> str:
    """选择推荐的 V7/V6/V5/V4/V3 (74ch 显式铁道射线 + 20维大局观WDL胜和相变 + 12×128 + RailGlobalAttn + Pointer/Card) 树搜索与 P4 强混合推理模型权重（原历史权重保留不动）。"""
    for cand in (
        "models/v7_5_74ch_wdl_rl.pt",
        "models/v7_4_soup_74ch_wdl_rl.pt",
        "models/v7_4_74ch_wdl_rl.pt",
        "models/v7_2_74ch_wdl_rl.pt",
        "models/v7_1_74ch_wdl_rl.pt",
        "models/v7_0_74ch_wdl_macro.pt",
        "models/v6_1_74ch_rl.pt",
        "models/v6_0_distill.pt",
        "models/v5_1_62ch_rl.pt",
        "models/v5_0_distill.pt",
        "models/v4_2_62ch_rail_attn.pt",
        "models/v4_1_62ch_rail_attn.pt",
        "models/v4_0_62ch_rail_attn.pt",
        "models/v3_2_62ch_breakout_best.pt",
        "models/v3_1_62ch_micro_best.pt",
        "models/v3_62ch_selfplay_best.pt",
    ):
        if os.path.exists(cand):
            return cand
    return default_play_model_path()


class HybridAgent:
    """P4 升级版强混合引擎代理（纯公共态双头先验 + C++ 全走子 PVS/Star1 战术深搜）。

    工作机制：
    1. 由深度神经网络 (JunqiNet) 在纯公共态 (world=None) 下单次前向提供全局走子先验概率；
    2. 100% 保留全部合法明子移动（杜绝铁路防偷旗/封锁静步被 Top-K 误裁）并精选高优翻棋格；
    3. 由 C++ 专家搜索引擎执行带根 PVS 零窗口与 Star1 机会节点 alpha 截断的迭代加深验证；
    4. 采用相对最大概率对数比 `log(P(a)/P_max)` 进行有界融合（上界 < 排长 18 分），兼顾深度战术零漏算与强化学习大局观。
    """

    def __init__(self, model_path: str | None = None,
                 search_depth: int = 3, top_k: int = 12,
                 prior_weight: float = 0.60,
                 prior_log_scale: float = 6.0,
                 prior_band: float = 18.0,
                 time_limit_ms: int = 0,
                 weights: EvalWeights | None = None,
                 device: str | None = None, seed: int | None = None):
        import torch
        from .net import JunqiNet

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.search_depth = max(1, search_depth)
        self.top_k = max(2, top_k)
        self.prior_weight = float(prior_weight)
        self.prior_log_scale = float(prior_log_scale)
        self.prior_band = float(prior_band)
        self.time_limit_ms = max(0, int(time_limit_ms))
        self.weights = weights or EvalWeights()
        self.engine = ExpertSearchEngine(weights=self.weights, seed=seed)
        self.rng = random.Random(seed)

        resolved_path = model_path if model_path is not None else default_play_model_path()
        if resolved_path and os.path.exists(resolved_path):
            self.net = load_net_cached(resolved_path, device)
        else:
            self.net = JunqiNet().to(device)
            self.net.eval()

    def choose_actions(self, state: GameState, topn: int = 1,
                       avoid: set | None = None,
                       history_counts: dict | None = None) -> list[tuple[Action, float]]:
        """综合神经网络先验与专家搜索，返回 [(action, score)] 列表。"""
        from .core_bridge import encode_state_blob
        from .search import IDLE_CAMP_SHUTTLE_PENALTY, compute_zobrist, is_idle_camp_shuttle

        acts = state.legal_actions()
        if not acts or state.is_terminal():
            return []
        if len(acts) == 1:
            return [(acts[0], 1.0)]

        # 一步吃旗制胜捷径
        for a in acts:
            if a.kind == "move":
                tgt = state.board.get(a.to)
                if tgt is not None and tgt.revealed and tgt.rank == Rank.QI:
                    if topn <= 1:
                        return [(a, float(WIN_SCORE + 5000.0))]

        # 1. 获取神经网络纯公共状态先验概率（注入重复历史计数）
        policy_map, _ = self.net.predict_state(
            state, seat=state.turn, history_counts=history_counts,
            device=self.device, acts=acts,
        )

        root_zkey = compute_zobrist(state)
        _, tt_move = self.engine.tt.lookup(root_zkey, 0, -WIN_SCORE, WIN_SCORE)

        # 2. 候选组装：100% 保留全部合法 move 走法（根除防工兵偷旗等静步漏筛），仅对暗子翻棋按需精选
        k_req = max(self.top_k, topn)
        moves = [a for a in acts if a.kind == "move"]
        flips = [a for a in acts if a.kind != "move"]
        cand_set = set(moves)
        if flips:
            if k_req >= len(acts):
                cand_set.update(flips)
            else:
                max_flips = 6 if moves else 8
                by_heur = sorted(flips, key=lambda a: self.engine._score_action(a, state, 0, tt_move), reverse=True)
                by_nn = sorted(flips, key=lambda a: policy_map.get(a, 0.0), reverse=True)
                cand_set.update(by_heur[:max_flips])
                cand_set.update(by_nn[:2])

        p_max_move = max((float(policy_map.get(a, 0.0)) for a in moves), default=1.0)
        p_max_flip = max((float(policy_map.get(a, 0.0)) for a in flips), default=1.0)
        s_move = sum(float(policy_map.get(a, 0.0)) for a in moves)
        s_flip = sum(float(policy_map.get(a, 0.0)) for a in flips)
        s_max_cls = max(s_move, s_flip, 1e-6)
        both_present = bool(moves and flips)
        cls_move = 0.35 * math.log(min(1.0, max(s_move, 1e-6) / s_max_cls)) if both_present else 0.0
        cls_flip = 0.35 * math.log(min(1.0, max(s_flip, 1e-6) / s_max_cls)) if both_present else 0.0

        def _prior_bonus(a: Action) -> float:
            if self.prior_weight == 0.0:
                return 0.0
            p = max(float(policy_map.get(a, 1e-6)), 1e-6)
            p_ref = max(p_max_move if a.kind == "move" else p_max_flip, 1e-6)
            cls_term = cls_move if a.kind == "move" else cls_flip
            rel_log = math.log(min(1.0, p / p_ref)) + cls_term
            prior_term = max(-self.prior_band, min(0.0, rel_log * self.prior_log_scale))
            return self.prior_weight * prior_term

        def _order_key(a: Action) -> tuple[int, float]:
            if tt_move is not None and a == tt_move:
                return (2, 1e9)
            h_sc = self.engine._score_action(a, state, 0, tt_move)
            is_cap = 1 if (a.kind == "move" and (t := state.board.get(a.to)) is not None and t.revealed) else 0
            return (is_cap, float(policy_map.get(a, 0.0)) * 100.0 + h_sc * 1e-5)

        candidates = sorted(cand_set, key=_order_key, reverse=True)
        nxt_cache: dict[Action, GameState] = {
            a: state.apply(a) for a in candidates if a.kind == "move"
        }
        shuttle_pen_map: dict[Action, float] = {
            a: (IDLE_CAMP_SHUTTLE_PENALTY if is_idle_camp_shuttle(state, a) else 0.0)
            for a in candidates
        }

        cs = self.engine._cpp_search_engine() if self.engine.use_cpp_search else None
        self.engine.stopped = False
        root_path = {root_zkey}
        if cs is not None:
            cs.reset_stats()
            cs.stopped = False
            cs.set_root_blob(encode_state_blob(state))

        if self.time_limit_ms > 0:
            self.engine.deadline = time.perf_counter() + self.time_limit_ms / 1000.0
            if cs is not None:
                cs.set_deadline_ms(float(self.time_limit_ms))
        else:
            self.engine.deadline = math.inf
            if cs is not None:
                cs.set_deadline_ms(0.0)

        exact_scores = topn > 1
        tactical_map: dict[Action, float] = {}
        start_d = 1 if self.time_limit_ms > 0 else self.search_depth
        try:
            for d in range(start_d, self.search_depth + 1):
                layer_scores: dict[Action, float] = {}
                layer_totals: dict[Action, float] = {}
                best_total_so_far = -math.inf
                aborted = False
                for idx, a in enumerate(candidates):
                    if self.time_limit_ms > 0 and time.perf_counter() >= self.engine.deadline:
                        self.engine.stopped = True
                        if cs is not None:
                            cs.stopped = True
                    if self.engine.stopped or (cs is not None and cs.stopped):
                        aborted = True
                        break

                    nxt = nxt_cache.get(a)
                    is_avoid = bool(avoid and nxt is not None and position_key(nxt) in avoid)
                    adj_offset = _prior_bonus(a) - shuttle_pen_map.get(a, 0.0)
                    use_window = (not exact_scores) and (not is_avoid) and idx > 0 and best_total_so_far > -WIN_SCORE * 0.5
                    alpha_needed = (
                        max(-float(WIN_SCORE), min(float(WIN_SCORE) - 1.0, best_total_so_far - adj_offset - 0.25))
                        if use_window else -float(WIN_SCORE)
                    )

                    if is_avoid:
                        t_score = -WIN_SCORE + 100.0
                    elif a.kind == "move":
                        if nxt.is_terminal() and nxt.winner == state.turn:
                            tgt = state.board.get(a.to)
                            t_score = (WIN_SCORE + 5000.0) if (tgt and tgt.rank == Rank.QI) else float(WIN_SCORE)
                        elif nxt.is_terminal() and nxt.winner == -1:
                            t_score = 0.0
                        elif nxt.is_terminal():
                            t_score = -float(WIN_SCORE)
                        elif use_window and alpha_needed > -WIN_SCORE + 2.0:
                            t_score = -self.engine._negamax(
                                nxt, d - 1, 1, -alpha_needed - 1.0, -alpha_needed, set(root_path)
                            )
                            if t_score > alpha_needed and not (self.engine.stopped or (cs is not None and cs.stopped)):
                                t_score = -self.engine._negamax(
                                    nxt, d - 1, 1, -WIN_SCORE, -alpha_needed, set(root_path)
                                )
                        else:
                            t_score = -self.engine._negamax(
                                nxt, d - 1, 1, -WIN_SCORE, WIN_SCORE, set(root_path)
                            )
                    else:
                        t_score = self.engine._evaluate_chance_flip(
                            state, a, d, 0, alpha_needed, WIN_SCORE, set(root_path)
                        )

                    if d > start_d and (self.engine.stopped or (cs is not None and cs.stopped)):
                        aborted = True
                        break
                    layer_scores[a] = t_score
                    tot_a = t_score + adj_offset
                    layer_totals[a] = tot_a
                    if not is_avoid and tot_a > best_total_so_far:
                        best_total_so_far = tot_a

                if not aborted or not tactical_map:
                    tactical_map.update(layer_scores)
                    if layer_totals and d < self.search_depth:
                        candidates.sort(key=lambda act: layer_totals.get(act, -math.inf), reverse=True)
                if aborted:
                    break
        finally:
            self.engine.deadline = math.inf
            self.engine.stopped = False
            if cs is not None:
                cs.set_deadline_ms(0.0)
                cs.clear_root_path()
                cs.stopped = False

        scored: list[tuple[Action, float]] = []
        non_terminal_scores: list[float] = []
        for a in candidates:
            tactical_score = tactical_map.get(a, 0.0)
            soft_scale = 0.01 if abs(tactical_score) >= WIN_SCORE * 0.5 else 1.0
            total_score = tactical_score - shuttle_pen_map.get(a, 0.0) + soft_scale * _prior_bonus(a)
            scored.append((a, total_score))
            if abs(tactical_score) < WIN_SCORE * 0.5:
                non_terminal_scores.append(total_score)

        if topn > len(scored):
            tail_anchor = (min(non_terminal_scores) - 1.0) if non_terminal_scores else (
                (min(s for _, s in scored) - 1.0) if scored else 0.0
            )
            priced = {a for a, _ in scored}
            for a in acts:
                if a not in priced:
                    scored.append((a, tail_anchor + _prior_bonus(a)))

        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:topn]

    def select_action(self, state: GameState, avoid: set | None = None,
                      history_counts: dict | None = None) -> Optional[Action]:
        """返回最优单步决策动作 (统一 Agent 规范)。"""
        scored = self.choose_actions(state, topn=1, avoid=avoid, history_counts=history_counts)
        if scored:
            return scored[0][0]
        acts = state.legal_actions()
        return acts[0] if acts else None

