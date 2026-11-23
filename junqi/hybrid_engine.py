"""P4.2 在线多世界采样与混合决策引擎 (Hybrid Online Decision Engine)。

核心机制：
1. 结合贝叶斯暗子信念跟踪 (BeliefTracker) 与并行确定化多世界采样 (PIMC)；
2. 批量将 K 个采样世界打包输入深度神经网络 (JunqiNet) 进行 GPU 张量推理；
3. 规则层只保留硬判定：一步吃旗终局捷径、结构性死锁和棋前置拦截、
   重复局面根节点规避（价值量纲罚分）；
4. 动作定价 = QSearch 战术搜索估值 + 神经网络对数先验融合，
   彻底移除 ±15/±150/±400 等加性硬打分常数（2026-09-13 复盘分析报告
   根因 2.1"量纲崩溃"与 2.3"规则踩踏"的根本性修复，归属阶段 P2）。

价值量纲说明（对齐 HybridAgent / ai.py）：
  - 战术估值与终局分同处搜索分值空间（±WIN_SCORE / 百分级物质分）；
  - 先验项 = clip(log P(a|s) * prior_log_scale, -prior_band, 0)，影响上界
    prior_band=15 分 < 最小子力单位（排长 18 分），仅作为近平手动作的
    平局打破器，永不翻转搜索已定价的真实战术摆动；
  - 重复和棋规避使用 REP_PENALTY=150（高于常规战术分、低于胜负分），
    与 ai.py 的 Agent 根节点规避同口径。
"""
from __future__ import annotations

import math
import os
import random
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .analysis import is_dead_draw
from .belief import BeliefTracker
from .config import EvalWeights
from .encoder import action_to_index, encode_state_np, legal_action_mask
from .eval_expert import iter_direct_attack_targets
from .net import JunqiNet
from .rules import Rank, battle, is_camp
from .search import ExpertSearchEngine
from .state import WIN_SCORE, Action, GameState, position_key


class HybridDecisionEngine:
    """P4.2 多世界采样与神经网络混合决策引擎。"""

    def __init__(self, model_path: Optional[str] = None,
                 k_worlds: int = 4,
                 device: Optional[str] = None,
                 seed: Optional[int] = None,
                 weights: Optional[EvalWeights] = None,
                 candidate_k: int = 12,
                 tactical_depth: int = 3,
                 time_limit_ms: int = 0,
                 prior_weight: float = 0.60,
                 prior_log_scale: float = 6.0,
                 prior_band: float = 18.0,
                 rep_penalty: float = 150.0):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.k_worlds = max(1, k_worlds)
        self.rng = random.Random(seed)
        self.tracker = BeliefTracker(seed=seed)
        self.weights = weights or EvalWeights()

        # P2：QSearch 战术定价器（吃子截断 + Star1 几率节点），与教师搜索同源
        self.engine = ExpertSearchEngine(weights=self.weights, seed=seed)
        self.candidate_k = max(4, candidate_k)
        self.tactical_depth = max(1, tactical_depth)
        self.time_limit_ms = max(0, int(time_limit_ms))
        self.prior_weight = float(prior_weight)
        self.prior_log_scale = float(prior_log_scale)
        self.prior_band = float(prior_band)
        self.rep_penalty = float(rep_penalty)

        from .ai import default_play_model_path, load_net_cached
        resolved_path = model_path if model_path is not None else default_play_model_path()
        if resolved_path and os.path.exists(resolved_path):
            # P4：走缓存加载（评测/门控每局重建策略时避免重复反序列化权重）
            self.net = load_net_cached(resolved_path, device)
        else:
            self.net = JunqiNet().to(device)
            self.net.eval()

    def reset(self):
        """重置内部信念跟踪器。"""
        self.tracker = BeliefTracker(seed=self.rng.randint(0, 2**31 - 1))

    def _infer_public(self, state: GameState, acts: List[Action],
                      history_counts: Optional[dict] = None) -> Tuple[Dict[Action, float], Tuple[float, float, float, float]]:
        """纯公共状态（world=None）单次双头前向推理：返回 (policy_probs, (win, draw, loss, scalar_val))。"""
        mask_np = legal_action_mask(state)
        public_tensor = encode_state_np(state, seat=state.turn, world=None,
                                        history_counts=history_counts)
        public_t = torch.from_numpy(public_tensor).unsqueeze(0).float().to(self.device)
        public_mask_t = torch.from_numpy(mask_np).unsqueeze(0).bool().to(self.device)

        self.net.eval()
        with torch.inference_mode():
            public_logits, val_out = self.net(public_t, legal_mask=public_mask_t)
            public_probs = F.softmax(public_logits, dim=-1).squeeze(0).cpu().numpy()

            if val_out.shape[-1] == 3:
                val_probs = F.softmax(val_out, dim=-1).squeeze(0).cpu().numpy()
                mean_win = float(val_probs[0])
                mean_draw = float(val_probs[1])
                mean_loss = float(val_probs[2])
                scalar_val = mean_win - mean_loss
            else:
                scalar_val = float(val_out.squeeze().item())
                mean_win = max(0.0, scalar_val)
                mean_loss = max(0.0, -scalar_val)
                mean_draw = max(0.0, 1.0 - mean_win - mean_loss)

        policy_probs: Dict[Action, float] = {}
        for a in acts:
            policy_probs[a] = float(public_probs[action_to_index(a)])
        return policy_probs, (mean_win, mean_draw, mean_loss, scalar_val)

    def evaluate_position(self, state: GameState,
                          tracker: Optional[BeliefTracker] = None,
                          history_counts: Optional[dict] = None) -> dict:
        """评估当前局面的胜/和/负概率、期望标量值与关键推荐走法。"""
        acts = state.legal_actions()
        if not acts or state.is_terminal():
            if state.winner == -1:
                return {"win": 0.0, "draw": 1.0, "loss": 0.0, "value": 0.0, "best_action": None}
            elif state.winner == state.turn:
                return {"win": 1.0, "draw": 0.0, "loss": 0.0, "value": 1.0, "best_action": None}
            else:
                return {"win": 0.0, "draw": 0.0, "loss": 1.0, "value": -1.0, "best_action": None}

        # 结构性必和死锁前置拦截（规则层硬判定：直接返回 Draw）
        is_draw, _ = is_dead_draw(state)
        if is_draw:
            scored_acts = [(a, 0.0) for a in acts]
            return {
                "win": 0.0,
                "draw": 1.0,
                "loss": 0.0,
                "value": 0.0,
                "best_action": acts[0] if acts else None,
                "action_scores": scored_acts,
            }

        # 同步公开暗子池跟踪器（供外部调试/面板读取），决策推理严格使用纯公共态（world=None）
        active_tracker = tracker or self.tracker
        hidden_set = set(state.hidden_positions())
        if hidden_set and (not active_tracker.beliefs or active_tracker.hidden_positions != hidden_set):
            active_tracker.reset(state)

        policy_probs, (mean_win, mean_draw, mean_loss, scalar_val) = self._infer_public(
            state, acts, history_counts=history_counts
        )

        # QSearch + Expectiminimax 全走子覆盖战术定价 + 相对对数先验有界融合
        scored_actions = self._price_actions(
            state, policy_probs, history_counts=history_counts, avoid=None, exact_scores=True
        )
        best_act = scored_actions[0][0] if scored_actions else acts[0]

        return {
            "win": mean_win,
            "draw": mean_draw,
            "loss": mean_loss,
            "value": scalar_val,
            "best_action": best_act,
            "action_scores": scored_actions,
        }

    def choose_actions(self, state: GameState, topn: int = 1,
                       avoid: Optional[Set] = None,
                       history_counts: Optional[dict] = None) -> List[Tuple[Action, float]]:
        """实现 Agent 接口：返回排序后的 [(action, score)] 列表（搜索分值量纲）。"""
        acts = state.legal_actions()
        if not acts or state.is_terminal():
            return []
        if len(acts) == 1:
            return [(acts[0], 1.0)]

        is_draw, _ = is_dead_draw(state)
        if is_draw:
            return [(a, 0.0) for a in acts[:topn]]

        # topn == 1 实战/门控快路径：直接启用根节点 PVS 零窗口 + Star1 界剪枝（保持最优着法数学等价）
        if topn <= 1:
            policy_probs, _ = self._infer_public(state, acts, history_counts=history_counts)
            scored = self._price_actions(
                state, policy_probs, history_counts=history_counts,
                avoid=avoid, exact_scores=False,
            )
            return scored[:1] if scored else [(acts[0], 0.0)]

        eval_info = self.evaluate_position(state, history_counts=history_counts)
        scored = eval_info.get("action_scores", [])
        if not scored and acts:
            scored = [(acts[0], 0.0)]

        if avoid:
            adjusted = []
            for a, s in scored:
                if a.kind == "move" and position_key(state.apply(a)) in avoid:
                    s -= self.rep_penalty
                adjusted.append((a, s))
            adjusted.sort(key=lambda t: t[1], reverse=True)
            scored = adjusted

        if not scored and acts:
            scored = [(acts[0], 0.0)]

        return scored[:topn]

    def select_action(self, state: GameState,
                      avoid: Optional[Set] = None,
                      history_counts: Optional[dict] = None) -> Optional[Action]:
        """返回最优单步决策动作；无合法动作时返回 None。

        C5 修复：原兜底构造了一个缺 `frm` 必填参数的空动作，一旦触发就是
        TypeError。翻棋规则里没有"过手"动作，无子可动即终局，
        返回 None 才是正确表达。
        """
        scored = self.choose_actions(state, topn=1, avoid=avoid,
                                     history_counts=history_counts)
        if scored:
            return scored[0][0]
        acts = state.legal_actions()
        return acts[0] if acts else None

    # ------------------------------------------------------------- 动作定价

    def _compute_prior_bonus(self, prob: float, p_max: float) -> float:
        """计算相对最大概率的有界对数先验加成（<= 0，幅值受 prior_band 约束）。"""
        if self.prior_weight == 0.0:
            return 0.0
        p = max(float(prob), 1e-6)
        rel_log = math.log(min(1.0, p / max(p_max, 1e-6)))
        prior_term = max(-self.prior_band, min(0.0, rel_log * self.prior_log_scale))
        return self.prior_weight * prior_term

    def _root_order_key(self, a: Action, state: GameState,
                        policy_probs: Dict[Action, float],
                        tt_move: Optional[Action]) -> Tuple[int, float]:
        """根层 PVS 主变排序键：置换表最佳着优先，其次明子吃子与 NN 先验高分着。"""
        if tt_move is not None and a == tt_move:
            return (2, 1e9)
        h_sc = self.engine._score_action(a, state, 0, tt_move)
        is_cap = 1 if (a.kind == "move" and (t := state.board.get(a.to)) is not None and t.revealed) else 0
        return (is_cap, float(policy_probs.get(a, 0.0)) * 100.0 + h_sc * 1e-5)

    def _price_actions(self, state: GameState,
                       policy_probs: Dict[Action, float],
                       history_counts: Optional[dict] = None,
                       avoid: Optional[Set] = None,
                       exact_scores: bool = True) -> List[Tuple[Action, float]]:
        """P4 强混合动作定价：全明子走法覆盖 + PVS/Star1 根界剪枝 + 相对对数先验有界融合。

        规则层硬判定（不经评分）：
          1. 一步吃旗必胜 -> 终局捷径直接返回；
          2. 走后立即终局的动作 -> ±WIN_SCORE / 0；
        关键升级（根治混合引擎防偷旗漏筛与先验截断饱和）：
          - 100% 保留全部合法 move 动作进入 C++ 搜索（杜绝铁路封堵/护旗静步被 Top-K 误裁），仅对大量暗子翻棋做精选；
          - 采用相对最大概率对数比 `log(P(a) / P_max)` 计算有界先验项（上界 < 排长 18 分），消除 35+ 动作下 `log(P)` 集体触底失明；
          - `exact_scores=False`（单步决策）时启用精确等价的根 PVS 零窗口与 Star1 机会节点 alpha 截断，大幅释放搜索深度。
        """
        # 终局捷径：一步吃旗制胜，直接选为决策动作
        for a in policy_probs:
            if a.kind == "move":
                tgt = state.board.get(a.to)
                if tgt is not None and tgt.revealed and tgt.rank == Rank.QI:
                    return [(a, float(WIN_SCORE))]

        from .core_bridge import encode_state_blob
        from .search import compute_zobrist

        root_zkey = compute_zobrist(state)
        _, tt_move = self.engine.tt.lookup(root_zkey, 0, -WIN_SCORE, WIN_SCORE)

        moves: List[Action] = []
        flips: List[Action] = []
        for a in policy_probs:
            if a.kind == "move":
                moves.append(a)
            else:
                flips.append(a)

        cand_set: Set[Action] = set(moves)
        if flips:
            if self.candidate_k >= len(policy_probs):
                cand_set.update(flips)
            else:
                max_flips = 4 if moves else 8
                by_heur = sorted(flips, key=lambda a: self.engine._score_action(a, state, 0, tt_move), reverse=True)
                by_nn = sorted(flips, key=lambda a: policy_probs.get(a, 0.0), reverse=True)
                cand_set.update(by_heur[:max_flips])
                cand_set.update(by_nn[:2])

        p_max = max((float(v) for v in policy_probs.values()), default=1.0)
        p_max = max(p_max, 1e-6)
        prior_map: Dict[Action, float] = {
            a: self._compute_prior_bonus(float(prob), p_max)
            for a, prob in policy_probs.items()
        }

        ordered_cands = sorted(
            cand_set,
            key=lambda a: self._root_order_key(a, state, policy_probs, tt_move),
            reverse=True,
        )
        nxt_cache: Dict[Action, GameState] = {}
        rep_cache: Dict[Action, Tuple[float, bool]] = {}
        for a in ordered_cands:
            if a.kind == "move":
                nxt = state.apply(a)
                nxt_cache[a] = nxt
                pkey = position_key(nxt)
                pen = 0.0
                hit = False
                if avoid and pkey in avoid:
                    pen += self.rep_penalty
                    hit = True
                if history_counts:
                    c = history_counts.get(pkey, 0)
                    if c >= 2:
                        pen += self.rep_penalty
                        hit = True
                    elif c == 1:
                        pen += self.rep_penalty * 0.1
                rep_cache[a] = (pen, hit)
            else:
                rep_cache[a] = (0.0, False)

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

        max_d = max(1, self.tactical_depth)
        start_d = 1 if self.time_limit_ms > 0 else max_d
        val_map: Dict[Action, float] = {}
        try:
            for d in range(start_d, max_d + 1):
                layer_vals: Dict[Action, float] = {}
                layer_totals: Dict[Action, float] = {}
                best_total_so_far = -math.inf
                aborted = False
                for idx, a in enumerate(ordered_cands):
                    if self.time_limit_ms > 0 and time.perf_counter() >= self.engine.deadline:
                        self.engine.stopped = True
                        if cs is not None:
                            cs.stopped = True
                    if self.engine.stopped or (cs is not None and cs.stopped):
                        aborted = True
                        break

                    r_pen, _ = rep_cache[a]
                    adj_offset = prior_map.get(a, 0.0) - r_pen
                    use_window = (not exact_scores) and idx > 0 and best_total_so_far > -WIN_SCORE * 0.5
                    alpha_needed = (
                        max(-float(WIN_SCORE), min(float(WIN_SCORE) - 1.0, best_total_so_far - adj_offset - 0.25))
                        if use_window else -float(WIN_SCORE)
                    )

                    if a.kind == "move":
                        nxt = nxt_cache[a]
                        if nxt.is_terminal():
                            if nxt.winner == state.turn:
                                val = float(WIN_SCORE)
                            elif nxt.winner == -1:
                                val = 0.0
                            else:
                                val = -float(WIN_SCORE)
                        elif use_window and alpha_needed > -WIN_SCORE + 2.0:
                            # PVS 零窗口快速截断探测，击穿后精确重搜
                            val = -self.engine._negamax(
                                nxt, d - 1, 1, -alpha_needed - 1.0, -alpha_needed, set(root_path)
                            )
                            if val > alpha_needed and not (self.engine.stopped or (cs is not None and cs.stopped)):
                                val = -self.engine._negamax(
                                    nxt, d - 1, 1, -WIN_SCORE, -alpha_needed, set(root_path)
                                )
                        else:
                            val = -self.engine._negamax(
                                nxt, d - 1, 1, -WIN_SCORE, WIN_SCORE, set(root_path)
                            )
                    else:
                        val = self.engine._evaluate_chance_flip(
                            state, a, d, 0, alpha_needed, WIN_SCORE, set(root_path)
                        )

                    if d > start_d and (self.engine.stopped or (cs is not None and cs.stopped)):
                        aborted = True
                        break
                    layer_vals[a] = val
                    tot_a = val + adj_offset
                    layer_totals[a] = tot_a
                    if tot_a > best_total_so_far:
                        best_total_so_far = tot_a

                if not aborted or not val_map:
                    val_map.update(layer_vals)
                    if layer_totals and d < max_d:
                        ordered_cands.sort(key=lambda act: layer_totals.get(act, -math.inf), reverse=True)
                if aborted:
                    break
        finally:
            self.engine.deadline = math.inf
            self.engine.stopped = False
            if cs is not None:
                cs.set_deadline_ms(0.0)
                cs.clear_root_path()
                cs.stopped = False

        scored: List[Tuple[Action, float]] = []
        non_terminal_scores: List[float] = []
        for a in ordered_cands:
            val = val_map.get(a, 0.0)
            r_pen, rep_hit = rep_cache[a]
            total = val - r_pen + prior_map.get(a, 0.0)
            scored.append((a, total))
            if not rep_hit and abs(val) < WIN_SCORE * 0.5:
                non_terminal_scores.append(total)

        tail_anchor = (min(non_terminal_scores) - 1.0) if non_terminal_scores else (
            (min(s for _, s in scored) - 1.0) if scored else 0.0
        )
        priced = {a for a, _ in scored}
        for a in policy_probs:
            if a in priced:
                continue
            total = tail_anchor + prior_map.get(a, 0.0)
            if a.kind == "move":
                pkey = position_key(state.apply(a))
                if avoid and pkey in avoid:
                    total -= self.rep_penalty
                if history_counts and history_counts.get(pkey, 0) >= 2:
                    total -= self.rep_penalty
            scored.append((a, total))

        scored.sort(key=lambda t: t[1], reverse=True)
        return scored
