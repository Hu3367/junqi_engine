"""对称公共信息随机博弈蒙特卡洛树搜索（Stochastic MCTS with Explicit Chance Nodes）。

架构说明（对齐 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 2026-11-22 正本清源修订）：
1. 军棋翻棋中未翻暗子不可移动、不可被攻击且对双方对称未知，公共状态即完备马尔可夫状态；
2. 全树（根节点与叶节点）统一采用纯公共状态（world=None）送入双头网络，消除采样世界 OOD 失真；
3. 走子动作（move）确定性转移至下一决策节点；翻棋动作（flip）通过显式机会节点（outcomes 字典）
   按公开剩余池 `state.remaining_types()` 精确概率无偏抽样 `(color, rank)`，并路由至各自独立的
   公开后继决策节点，彻底根除跨翻牌结果混用同一子节点的策略混淆（Strategy Fusion）；
4. 同时支持串行精确搜索（batch_size=1）与虚拟损失波式叶子批处理（batch_size>1）。
"""
from __future__ import annotations

import inspect
import math
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .encoder import action_to_index
from .net import JunqiNet
from .rules import Rank
from .state import Action, GameState, Piece, position_key


class MCTSNode:
    """随机博弈树节点：既承载父决策点上的动作边统计 (Q, N, P)，
    对 move 直接充当后继决策节点，对 flip 通过 outcomes 路由至具体翻牌结果对应的后继决策节点。
    """
    __slots__ = ("prior", "visit_count", "value_sum", "children", "outcomes", "is_expanded")

    def __init__(self, prior: float = 0.0):
        self.prior: float = prior
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[Action, MCTSNode] = {}
        self.outcomes: Dict[Tuple[str, Rank], MCTSNode] = {}
        self.is_expanded: bool = False

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def ucb_score(self, parent_visits: int, c_puct: float = 0.6) -> float:
        u = c_puct * self.prior * math.sqrt(max(1, parent_visits)) / (1 + self.visit_count)
        return self.q_value + u

    def clone_subtree(self, max_depth: int = 4, decay: float = 0.85) -> "MCTSNode":
        """深拷贝前 max_depth 层搜索统计以安全跨步复用（线程隔离 + 温和衰减防陈旧锁定）。"""
        out = MCTSNode(prior=self.prior)
        if self.visit_count > 0:
            if decay < 0.999:
                nv = max(1, int(round(self.visit_count * decay)))
                out.visit_count = nv
                out.value_sum = self.value_sum * (nv / float(self.visit_count))
            else:
                out.visit_count = self.visit_count
                out.value_sum = self.value_sum
        if max_depth <= 0:
            out.is_expanded = False
            return out
        out.is_expanded = self.is_expanded
        for act, ch in self.children.items():
            out.children[act] = ch.clone_subtree(max_depth=max_depth - 1, decay=decay)
        for key, oc in self.outcomes.items():
            out.outcomes[key] = oc.clone_subtree(max_depth=max_depth - 1, decay=decay)
        return out


def tree_repetition_limit(state: GameState, default: int = 3) -> int:
    """树内重复判和阈值：跟随对局规则 `cfg.repetition_draw_count`（下限夹到 2）。"""
    cfg = getattr(state, "cfg", None)
    n = getattr(cfg, "repetition_draw_count", None) if cfg is not None else None
    try:
        n = int(n) if n else int(default)
    except (TypeError, ValueError):
        n = int(default)
    return max(2, n)


def compute_effective_contempt(base_contempt: float, root_raw_value: float = 0.0) -> float:
    """KataGo 风格动态战斗欲（Dynamic Contempt）：
    - 优势、均势与中度逆风（root_raw_value >= -0.55）保持满额和棋蔑视，拒绝原地踱步混 70 步和棋；
    - 极端绝境（root_raw_value < -0.55）平滑线性退火至 -0.85 处归零，保留大劣残局正当筑垒守和能力。
    """
    c = float(base_contempt)
    if c == 0.0:
        return 0.0
    rv = float(root_raw_value)
    if rv >= -0.55:
        return c
    if rv <= -0.85:
        return 0.0
    return c * (rv + 0.85) / 0.30


def _terminal_value(state: GameState, root_turn: Optional[int] = None,
                    eff_contempt: float = 0.0) -> float:
    """终局价值：走子者（叶子轮次方）视角，+1 胜 / -1 负 / 和棋带视角感知 Contempt。

    GameState.apply() 在判定胜者后会将 turn 切换给对手，
    因此终局态下走子者为 `1 - state.turn`。
    """
    mover = 1 - state.turn
    if state.winner is None or state.winner == -1:
        if eff_contempt != 0.0 and root_turn is not None:
            return -eff_contempt if mover == root_turn else eff_contempt
        return 0.0
    return 1.0 if state.winner == mover else -1.0


VIRTUAL_VALUE = 1.0


def _backpropagate(search_path, value: float, leaf_state: GameState) -> None:
    """反向传播（串行与波式共用同一套算术）。"""
    leaf_turn = leaf_state.turn if not leaf_state.is_terminal() else (1 - leaf_state.turn)
    for p_node, act, turn in reversed(search_path):
        step_val = value if turn == leaf_turn else -value
        p_node.visit_count += 1
        child_node = p_node.children[act]
        child_node.visit_count += 1
        child_node.value_sum += step_val


def _expand_node(node: MCTSNode, acts_curr, policy_map) -> None:
    """展开决策节点（幂等：已存在动作保留既有统计）。"""
    for a in acts_curr:
        if a not in node.children:
            node.children[a] = MCTSNode(prior=policy_map.get(a, 1e-4))
    node.is_expanded = True


def _step_stochastic(state: GameState, edge_node: MCTSNode, act: Action,
                     rng: random.Random) -> Tuple[GameState, MCTSNode]:
    """执行一步随机博弈转移：
    - move：确定性调用 `state.apply(act)`，返回 `(nxt, edge_node)`；
    - flip：严守公共信息边界，绝不窥探 `state.board[act.frm]` 的隐藏底牌，
            而是按 `state.remaining_types()` 精确分布抽样 `(clr, rk)`，构造公开后继态并路由至
            `edge_node.outcomes[(clr, rk)]` 专属决策节点。
    """
    if act.kind != "flip":
        return state.apply(act), edge_node

    rem = state.remaining_types()
    if rem:
        items = list(rem.items())
        keys = [k for k, _ in items]
        weights = [cnt for _, cnt in items]
        chosen_key = rng.choices(keys, weights=weights, k=1)[0]
        tmp = state.copy()
        tmp.board[act.frm] = Piece(chosen_key[0], chosen_key[1], revealed=False)
        nxt = tmp.apply(act)
    else:
        # 极端手工构造残缺盘面（剩余池已空但棋盘仍有暗格）的安全回退
        nxt = state.apply(act)
        flipped = nxt.board[act.frm]
        chosen_key = (flipped.color, flipped.rank)

    out_node = edge_node.outcomes.get(chosen_key)
    if out_node is None:
        out_node = MCTSNode(prior=1.0)
        edge_node.outcomes[chosen_key] = out_node
    return nxt, out_node


class MCTS:
    """随机博弈 PUCT 树搜索控制器（纯公共状态推理 + 显式翻棋机会节点）。"""

    def __init__(self, net: JunqiNet, simulations: int = 100,
                 c_puct: float = 0.6, dirichlet_eps: float = 0.20,
                 device: torch.device | str = "cpu",
                 batch_size: int = 1,
                 contempt: float = 0.0,
                 root_policy_temp: float = 1.0,
                 balance_move_flip_priors: bool = False):
        self.net = net
        self.simulations = simulations
        self.c_puct = c_puct
        self.dirichlet_eps = dirichlet_eps
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.contempt = float(contempt)
        self.root_policy_temp = max(0.2, float(root_policy_temp))
        self.balance_move_flip_priors = bool(balance_move_flip_priors)
        try:
            params = inspect.signature(net.predict_state).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            self._predict_accepts_acts = ("acts" in params or has_var_kw)
            self._predict_accepts_draw_off = ("draw_offset" in params or has_var_kw)
        except (TypeError, ValueError):
            self._predict_accepts_acts = False
            self._predict_accepts_draw_off = False
        self._can_batch = hasattr(net, "predict_batch")
        if self.batch_size > 1 and not self._can_batch:
            self.batch_size = 1

    def search(self, root_state: GameState, temperature: float = 1.0,
               add_noise: bool = False, rng: Optional[random.Random] = None,
               history_counts: Optional[dict] = None,
               avoid: Optional[Set] = None,
               allowed_actions: Optional[Set[Action]] = None,
               deadline: Optional[float] = None,
               reuse_root: Optional[MCTSNode] = None,
               _debug_out_root: Optional[list] = None
               ) -> Tuple[Action, np.ndarray, Dict[Action, float], List[Tuple[np.ndarray, int]], Optional[float]]:
        """执行 Stochastic MCTS 搜索。
        返回: (选定动作, 访问概率分布 pi_vec [3650], 动作访问分布 dict,
               空列表 []（已废除离策略假想世界叶子样本）, 根走子方视角期望值 root_value)
        """
        rng = rng or random.Random()
        root = MCTSNode(prior=1.0)
        if _debug_out_root is not None:
            _debug_out_root.append(root)

        all_acts = root_state.legal_actions()
        if not all_acts or root_state.is_terminal():
            raise ValueError("无合法走法或已终局")
        acts = [a for a in all_acts if a in allowed_actions] if allowed_actions else all_acts
        if not acts:
            acts = all_acts
        if len(acts) == 1:
            pi_dict = {acts[0]: 1.0}
            pi_vec = np.zeros(3650, dtype=np.float32)
            pi_vec[action_to_index(acts[0])] = 1.0
            return acts[0], pi_vec, pi_dict, [], None

        rep_limit = tree_repetition_limit(root_state)
        root_turn = root_state.turn

        # 1. 根节点展开：纯公共状态（world=None）单次先验评估
        batch_items = [(root_state, root_state.turn, None, history_counts)]
        if self._can_batch:
            policy_map, root_raw_v = self.net.predict_batch(batch_items, device=self.device)[0]
        elif self._predict_accepts_acts:
            policy_map, root_raw_v = self.net.predict_state(
                root_state, seat=root_state.turn, world=None,
                history_counts=history_counts, device=self.device, acts=all_acts
            )
        else:
            policy_map, root_raw_v = self.net.predict_state(
                root_state, seat=root_state.turn, world=None,
                history_counts=history_counts, device=self.device
            )

        eff_contempt = compute_effective_contempt(self.contempt, float(root_raw_v))

        avoid_hit: Set[Action] = set()
        if avoid:
            avoid_hit = {a for a in acts
                         if a.kind == "move" and position_key(root_state.apply(a)) in avoid}

        orig_priors = [max(float(policy_map.get(a, 1e-4)), 1e-6) for a in acts]
        orig_sum = sum(orig_priors) or 1.0
        orig_priors = [p / orig_sum for p in orig_priors]
        raw_priors = list(orig_priors)
        if abs(self.root_policy_temp - 1.0) > 1e-3:
            inv_t = 1.0 / self.root_policy_temp
            tempered = [p ** inv_t for p in raw_priors]
            s_t = sum(tempered) or 1.0
            raw_priors = [p / s_t for p in tempered]

        if self.balance_move_flip_priors:
            mv_idx = [i for i, a in enumerate(acts) if a.kind == "move" and a not in avoid_hit]
            fl_idx = [i for i, a in enumerate(acts) if a.kind == "flip"]
            if mv_idx and fl_idx:
                orig_mv_sum = sum(orig_priors[i] for i in mv_idx)
                mv_sum = sum(raw_priors[i] for i in mv_idx) or 1.0
                fl_sum = sum(raw_priors[i] for i in fl_idx) or 1.0
                # 按合法走子个数与网络原始置信度双重封顶，严禁在仅有 1~2 个劣质走子时强行抬升至 55%
                max_by_count = min(0.50, 0.16 * len(mv_idx))
                max_by_conf = max(orig_mv_sum, min(0.50, orig_mv_sum * 2.5 + 0.03))
                target_mv = min(max_by_count, max_by_conf)
                if mv_sum < target_mv and (1.0 - target_mv) > 1e-6:
                    target_fl = 1.0 - target_mv
                    for i in mv_idx:
                        raw_priors[i] = target_mv * (raw_priors[i] / mv_sum)
                    for i in fl_idx:
                        raw_priors[i] = target_fl * (raw_priors[i] / fl_sum)

        for a, prior_val in zip(acts, raw_priors):
            if a in avoid_hit:
                prior_val = 1e-6
            if reuse_root is not None and a in reuse_root.children and a not in avoid_hit:
                reused_ch = reuse_root.children[a]
                reused_ch.prior = prior_val
                root.children[a] = reused_ch
            else:
                root.children[a] = MCTSNode(prior=prior_val)
        root.visit_count = sum(ch.visit_count for ch in root.children.values())
        root.is_expanded = True

        # 2. 添加 Dirichlet 探索噪声（由实验种子 rng 派生确定性 Generator）
        if add_noise and len(root.children) > 1:
            num_acts = len(root.children)
            alphas = [0.15] * num_acts
            np_rng = np.random.default_rng(rng.randrange(1 << 31))
            dir_samples = np_rng.dirichlet(alphas)
            for (_act, child), d in zip(root.children.items(), dir_samples):
                child.prior = (1.0 - self.dirichlet_eps) * child.prior + self.dirichlet_eps * float(d)

        leaf_samples: List[Tuple[np.ndarray, int]] = []

        def _sim_once() -> None:
            """单次串行模拟：选择（含翻棋机会节点抽样分叉） → 公共态展开/评估 → 反传。"""
            node = root
            state = root_state
            sim_history = Counter(history_counts) if history_counts else Counter()
            sim_history[position_key(state)] += 1
            search_path: List[Tuple[MCTSNode, Action, int]] = []

            while node.is_expanded and not state.is_terminal():
                if not node.children:
                    break
                parent_visits = node.visit_count
                best_act, best_edge = None, None
                best_score = -float("inf")

                for act, edge in node.children.items():
                    score = edge.ucb_score(parent_visits, self.c_puct)
                    if score > best_score:
                        best_score = score
                        best_act = act
                        best_edge = edge

                if best_act is None:
                    break

                search_path.append((node, best_act, state.turn))
                state, node = _step_stochastic(state, best_edge, best_act, rng)
                pk = position_key(state)
                sim_history[pk] += 1
                if sim_history[pk] >= rep_limit:
                    state.winner, state.win_reason = -1, "repetition"

            value = 0.0
            if state.is_terminal():
                value = _terminal_value(state, root_turn=root_turn, eff_contempt=eff_contempt)
            else:
                acts_curr = state.legal_actions()
                if acts_curr:
                    d_off = (-eff_contempt if state.turn == root_turn else eff_contempt) if eff_contempt != 0.0 else 0.0
                    kw_extra: dict = {}
                    if self._predict_accepts_acts:
                        kw_extra["acts"] = acts_curr
                    if self._predict_accepts_draw_off and d_off != 0.0:
                        kw_extra["draw_offset"] = d_off
                    pol_leaf, v = self.net.predict_state(
                        state, seat=state.turn, world=None,
                        history_counts=sim_history, device=self.device,
                        **kw_extra)
                    _expand_node(node, acts_curr, pol_leaf)
                    value = v

            _backpropagate(search_path, value, state)

        def _select_leaf(virtual: Dict[Tuple[MCTSNode, Action], Tuple[int, float]]):
            """波式选择（含虚拟损失与翻棋机会节点抽样）：返回 (path, state, sim_history, leaf_node)。"""
            node = root
            state = root_state
            sim_history = Counter(history_counts) if history_counts else Counter()
            sim_history[position_key(state)] += 1
            path: List[Tuple[MCTSNode, Action, int]] = []

            while node.is_expanded and not state.is_terminal():
                if not node.children:
                    break
                parent_visits = node.visit_count
                best_act, best_edge = None, None
                best_score = -float("inf")
                for act, edge in node.children.items():
                    vk = virtual.get((node, act))
                    if vk is None:
                        score = edge.ucb_score(parent_visits, self.c_puct)
                    else:
                        v_n, v_val = vk
                        q = (edge.value_sum + v_val) / (edge.visit_count + v_n)
                        u = (self.c_puct * edge.prior
                             * math.sqrt(max(1, parent_visits))
                             / (1 + edge.visit_count + v_n))
                        score = q + u
                    if score > best_score:
                        best_score = score
                        best_act = act
                        best_edge = edge
                if best_act is None:
                    break
                path.append((node, best_act, state.turn))
                prev = virtual.get((node, best_act), (0, 0.0))
                virtual[(node, best_act)] = (prev[0] + 1, prev[1] - VIRTUAL_VALUE)
                state, node = _step_stochastic(state, best_edge, best_act, rng)
                pk = position_key(state)
                sim_history[pk] += 1
                if sim_history[pk] >= rep_limit:
                    state.winner, state.win_reason = -1, "repetition"
            return path, state, sim_history, node

        # 3. 模拟主循环
        if self.batch_size <= 1:
            for sim_i in range(self.simulations):
                if deadline is not None and sim_i > 0 and time.perf_counter() >= deadline:
                    break
                _sim_once()
        else:
            done = 0
            while done < self.simulations:
                if deadline is not None and done > 0 and time.perf_counter() >= deadline:
                    break
                width = min(self.batch_size, self.simulations - done)
                virtual: Dict[Tuple[MCTSNode, Action], Tuple[int, float]] = {}
                picked = [_select_leaf(virtual) for _ in range(width)]

                pending = []
                values = [0.0] * width
                for k, (_path, state, _hist, _node) in enumerate(picked):
                    if state.is_terminal():
                        values[k] = _terminal_value(state, root_turn=root_turn, eff_contempt=eff_contempt)
                        continue
                    acts_curr = state.legal_actions()
                    if not acts_curr:
                        continue
                    pending.append((k, state, acts_curr))

                if pending:
                    items = []
                    for k, _st, ac in pending:
                        st_leaf = picked[k][1]
                        hist_leaf = picked[k][2]
                        if eff_contempt != 0.0:
                            d_off = -eff_contempt if st_leaf.turn == root_turn else eff_contempt
                            items.append((st_leaf, st_leaf.turn, None, hist_leaf, ac, d_off))
                        else:
                            items.append((st_leaf, st_leaf.turn, None, hist_leaf))
                    try:
                        results = self.net.predict_batch(items, device=self.device)
                    except (AttributeError, TypeError):
                        results = [self.net.predict_state(
                            it[0], seat=it[1], world=None, history_counts=it[3],
                            device=self.device)
                            for it in items]
                    for (k, _state, acts_curr), (pol_leaf, v) in zip(pending, results):
                        values[k] = v
                        _expand_node(picked[k][3], acts_curr, pol_leaf)

                for k, (path, state, _hist, _node) in enumerate(picked):
                    _backpropagate(path, values[k], state)
                done += width

        # 4. 计算动作访问分布
        acts_list = list(root.children.keys())
        visits = np.array([root.children[a].visit_count for a in acts_list], dtype=np.float32)
        q_vals = np.array([root.children[a].q_value for a in acts_list], dtype=np.float32)

        if avoid:
            avoid_indices = [i for i, a in enumerate(acts_list) if a in avoid_hit]
            if len(avoid_indices) < len(acts_list):
                for idx in avoid_indices:
                    visits[idx] = 0.0
                    q_vals[idx] = -999.0

        if temperature <= 1e-3:
            best_idx = int(np.lexsort((visits, q_vals))[-1])
            probs = np.zeros_like(visits)
            probs[best_idx] = 1.0
        else:
            visits_temp = visits ** (1.0 / temperature)
            total = visits_temp.sum()
            probs = visits_temp / (total if total > 0 else 1.0)
            if probs.sum() == 0:
                probs[np.argmax(q_vals)] = 1.0

        # KataGo 风格自博弈策略目标去噪（仅在 add_noise=True 的训练采样态激活）：
        # 1. 落子抽样仍按相位温度 probs 保持探索多样性；
        # 2. 写入回放池的 pi_vec 始终采用 T=1.0 真实访问占比（拒绝 T>1 人为拉平熵增），
        #    并剪除因根 Dirichlet 噪声强推但实测 Q 值明显劣于最优着（< best_q - 0.15）的败着访问。
        if add_noise and visits.max() > 0:
            target_visits = visits.copy()
            best_idx = int(np.lexsort((target_visits, q_vals))[-1])
            best_q = float(q_vals[best_idx])
            best_n = float(target_visits[best_idx])
            for idx_i in range(len(target_visits)):
                if (idx_i != best_idx
                        and 0.0 < target_visits[idx_i] < best_n
                        and q_vals[idx_i] < best_q - 0.15):
                    target_visits[idx_i] = 0.0
            t_sum = float(target_visits.sum())
            target_probs = (target_visits / t_sum) if t_sum > 0 else probs
        else:
            target_probs = probs

        pi_vec = np.zeros(3650, dtype=np.float32)
        pi_dict = {}
        for a, p_act, p_tgt in zip(acts_list, probs, target_probs):
            pi_dict[a] = float(p_act)
            pi_vec[action_to_index(a)] = float(p_tgt)

        chosen_act = rng.choices(acts_list, weights=probs.tolist(), k=1)[0]

        total_visits = sum(c.visit_count for c in root.children.values())
        root_value = None
        if total_visits > 0:
            root_value = sum(c.value_sum for c in root.children.values()) / total_visits

        return chosen_act, pi_vec, pi_dict, leaf_samples, root_value
