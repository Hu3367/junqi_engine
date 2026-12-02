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
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .analysis import is_dead_draw
from .belief import BeliefTracker
from .config import EvalWeights
from .encoder import action_to_index, encode_state_np, legal_action_mask
from .eval_expert import DEFAULT_PIECE_VALUES, iter_direct_attack_targets
from .mcts import MCTSNode
from .net import JunqiNet
from .rules import ATTACKER_WINS, BOTH_DIE, Rank, battle, is_camp, other
from .search import ExpertSearchEngine
from .state import (WIN_SCORE, Action, GameState, Piece,
                    classify_root_repetition_move, is_strict_chase_action,
                    position_key)


class MCTSTreeBank:
    """线程安全的随机博弈树跨步子树缓存池（严格基于公共态 position_key + ply 索引，零暗子泄漏）。"""

    def __init__(self, max_entries: int = 128):
        self.max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._store: "OrderedDict[Tuple[Any, int], MCTSNode]" = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def _put_locked(self, key: Tuple[Any, int], node: MCTSNode) -> None:
        existing = self._store.get(key)
        if existing is not None and existing.visit_count > node.visit_count:
            return
        self._store[key] = node
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def get_reusable_root(self, state: GameState, decay: float = 0.85,
                          min_visits: int = 4) -> Optional[MCTSNode]:
        if state.is_terminal():
            return None
        key = (position_key(state), int(state.ply))
        with self._lock:
            hit = self._store.get(key)
            if hit is None or hit.visit_count < min_visits or not hit.children:
                return None
            self._store.move_to_end(key)
            return hit.clone_subtree(max_depth=4, decay=decay)

    def put_tree(self, state: GameState, root_node: MCTSNode,
                 max_ply_index: int = 2) -> None:
        if state.is_terminal() or root_node.visit_count < 4:
            return
        entries: List[Tuple[Tuple[Any, int], MCTSNode]] = [
            ((position_key(state), int(state.ply)), root_node)
        ]
        if max_ply_index >= 1:
            for act, edge in root_node.children.items():
                if edge.visit_count < 2:
                    continue
                if act.kind == "move":
                    s1 = state.apply(act)
                    if not s1.is_terminal():
                        entries.append(((position_key(s1), int(s1.ply)), edge))
                        if max_ply_index >= 2 and edge.visit_count >= 6 and edge.children:
                            top2 = sorted(
                                edge.children.items(),
                                key=lambda kv: kv[1].visit_count,
                                reverse=True,
                            )[:4]
                            for act2, edge2 in top2:
                                if edge2.visit_count < 3:
                                    continue
                                if act2.kind == "move":
                                    s2 = s1.apply(act2)
                                    if not s2.is_terminal():
                                        entries.append(((position_key(s2), int(s2.ply)), edge2))
                                else:
                                    for (clr2, rk2), oc2 in edge2.outcomes.items():
                                        if oc2.visit_count < 2:
                                            continue
                                        tmp2 = s1.copy()
                                        tmp2.board[act2.frm] = Piece(clr2, rk2, revealed=False)
                                        s2 = tmp2.apply(act2)
                                        if not s2.is_terminal():
                                            entries.append(((position_key(s2), int(s2.ply)), oc2))
                else:
                    for (clr, rk), oc in edge.outcomes.items():
                        if oc.visit_count < 2:
                            continue
                        tmp1 = state.copy()
                        tmp1.board[act.frm] = Piece(clr, rk, revealed=False)
                        s1 = tmp1.apply(act)
                        if not s1.is_terminal():
                            entries.append(((position_key(s1), int(s1.ply)), oc))
                            if max_ply_index >= 2 and oc.visit_count >= 6 and oc.children:
                                top2 = sorted(
                                    oc.children.items(),
                                    key=lambda kv: kv[1].visit_count,
                                    reverse=True,
                                )[:3]
                                for act2, edge2 in top2:
                                    if edge2.visit_count >= 3 and act2.kind == "move":
                                        s2 = s1.apply(act2)
                                        if not s2.is_terminal():
                                            entries.append(((position_key(s2), int(s2.ply)), edge2))
        with self._lock:
            for k, nd in entries:
                self._put_locked(k, nd)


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
                 value_weight: float = 0.50,
                 value_scale: float = 10.0,
                 contempt: float = 0.28,
                 strategic_sims: int = 0,
                 strategic_weight: float = 14.0,
                 tactical_corridor_margin: float = 8.5,
                 rep_penalty: float = 150.0,
                 search_threads: Optional[int] = None,
                 use_corridor_gumbel: bool = True):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.k_worlds = max(1, k_worlds)
        self.rng = random.Random(seed)
        self.tracker = BeliefTracker(seed=seed)
        if weights is None:
            from .nnue import ensure_default_nnue_loaded
            if ensure_default_nnue_loaded():
                self.weights = EvalWeights(nnue_weight=0.25)
            else:
                self.weights = EvalWeights(nnue_weight=0.0)
        else:
            self.weights = weights

        # P2：QSearch 战术定价器（吃子截断 + Star1 几率节点 + Finny NNUE 叶评估），与教师搜索同源
        self.engine = ExpertSearchEngine(weights=self.weights, seed=seed)
        self.candidate_k = max(4, candidate_k)
        self.tactical_depth = max(1, tactical_depth)
        self.time_limit_ms = max(0, int(time_limit_ms))
        self.prior_weight = float(prior_weight)
        self.prior_log_scale = float(prior_log_scale)
        self.prior_band = float(prior_band)
        self.value_weight = float(value_weight)
        self.value_scale = float(value_scale)
        self.contempt = float(contempt)
        self.strategic_sims = max(0, int(strategic_sims))
        self.strategic_weight = float(strategic_weight)
        self.tactical_corridor_margin = max(4.0, float(tactical_corridor_margin))
        self.rep_penalty = float(rep_penalty)
        self.search_threads: Optional[int] = (
            max(1, int(search_threads)) if search_threads is not None else None
        )
        self.use_corridor_gumbel: bool = bool(use_corridor_gumbel)
        self.last_completed_depth: int = 0
        self.last_mcts_sims: int = 0
        self.last_reused_sims: int = 0
        self.last_root_wdl: Tuple[float, float, float] = (0.33, 0.34, 0.33)
        self.last_analysis: List[dict] = []
        self._last_after_wdl: Dict[Action, Tuple[float, float, float]] = {}
        self._last_macro_cliff: Dict[Action, float] = {}
        self._last_mcts_stats: Dict[Action, Tuple[int, float, float]] = {}
        self._last_corridor_ctx: Optional[dict] = None
        self.tree_bank: MCTSTreeBank = MCTSTreeBank()

        from .ai import default_v3_model_path, load_net_cached
        resolved_path = model_path if model_path is not None else default_v3_model_path()
        if resolved_path and str(resolved_path).startswith("__gpu_slot_") and str(resolved_path).endswith("__"):
            from .gpu_infer_server import RemoteJunqiNet
            slot_id = int(str(resolved_path)[len("__gpu_slot_"):-2])
            self.net = RemoteJunqiNet(slot_id=slot_id)
        elif resolved_path and os.path.exists(resolved_path):
            # P4：走缓存加载（评测/门控每局重建策略时避免重复反序列化权重）
            self.net = load_net_cached(resolved_path, device)
        else:
            self.net = JunqiNet().to(device)
            self.net.eval()

    def reset(self):
        """重置内部信念跟踪器与跨步 MCTS 子树缓存。"""
        self.tracker = BeliefTracker(seed=self.rng.randint(0, 2**31 - 1))
        self.tree_bank.clear()
        self._last_corridor_ctx = None

    def set_shared_tree_bank(self, bank: MCTSTreeBank) -> None:
        """挂载外部共享的线程安全 MCTS 子树池（供 GUI 后台 Pondering 与前台 AI 零锁竞争复用）。"""
        self.tree_bank = bank

    def _infer_public(self, state: GameState, acts: List[Action],
                      history_counts: Optional[dict] = None) -> Tuple[Dict[Action, float], Tuple[float, float, float, float]]:
        """纯公共状态（world=None）单次双头前向推理：返回 (policy_probs, (win, draw, loss, scalar_val))。"""
        if hasattr(self.net, "slot_id"):
            if hasattr(self.net, "predict_root_wdl"):
                pol_map, (mean_win, mean_draw, mean_loss) = self.net.predict_root_wdl(
                    state, seat=state.turn, history_counts=history_counts, acts=acts
                )
                sv = float(mean_win - mean_loss)
                self.last_root_wdl = (mean_win, mean_draw, mean_loss)
                return dict(pol_map), (mean_win, mean_draw, mean_loss, sv)
            pol_map, scalar_val = self.net.predict_state(
                state, seat=state.turn, world=None, history_counts=history_counts, acts=acts
            )
            sv = float(scalar_val)
            mean_win = max(0.0, sv)
            mean_loss = max(0.0, -sv)
            mean_draw = max(0.0, 1.0 - mean_win - mean_loss)
            self.last_root_wdl = (mean_win, mean_draw, mean_loss)
            return dict(pol_map), (mean_win, mean_draw, mean_loss, sv)

        in_ch = int(getattr(self.net, "in_channels", 38))
        mask_np = legal_action_mask(state)
        public_tensor = encode_state_np(state, seat=state.turn, world=None,
                                        history_counts=history_counts, in_channels=in_ch)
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
        self.last_root_wdl = (mean_win, mean_draw, mean_loss)
        return policy_probs, (mean_win, mean_draw, mean_loss, scalar_val)

    def evaluate_position(self, state: GameState,
                          tracker: Optional[BeliefTracker] = None,
                          history_counts: Optional[dict] = None,
                          avoid: Optional[Set] = None) -> dict:
        """评估当前局面的胜/和/负概率、期望标量值与关键推荐走法。"""
        acts = state.legal_actions()
        if not acts or state.is_terminal():
            if state.winner == -1:
                return {"win": 0.0, "draw": 1.0, "loss": 0.0, "value": 0.0, "best_action": None}
            elif state.winner == state.turn:
                return {"win": 1.0, "draw": 0.0, "loss": 0.0, "value": 1.0, "best_action": None}
            else:
                return {"win": 0.0, "draw": 0.0, "loss": 1.0, "value": -1.0, "best_action": None}

        # 规则层已达连续无吃子判和步数时直接返回和棋；结构性死和（is_dead_draw）仍须经过
        # _price_actions 安全定价选点，严禁跳过搜索直接盲返 acts[0] 走出营送子自杀（Game 3 Ply 204 根治）
        max_q = getattr(state.cfg, "no_capture_draw_plies", 0)
        if max_q > 0 and state.quiet >= max_q:
            scored_acts = [(a, 0.0) for a in acts]
            return {
                "win": 0.0,
                "draw": 1.0,
                "loss": 0.0,
                "value": 0.0,
                "best_action": acts[0] if acts else None,
                "action_scores": scored_acts,
            }
        is_struct_draw, _ = is_dead_draw(state)

        # 同步公开暗子池跟踪器（供外部调试/面板读取），决策推理严格使用纯公共态（world=None）
        active_tracker = tracker or self.tracker
        hidden_set = set(state.hidden_positions())
        if hidden_set and (not active_tracker.beliefs or active_tracker.hidden_positions != hidden_set):
            active_tracker.reset(state)

        self.engine.stopped = False
        _cs_pre = self.engine._cpp_search_engine() if self.engine.use_cpp_search else None
        if _cs_pre is not None:
            _cs_pre.stopped = False

        policy_probs, (mean_win, mean_draw, mean_loss, scalar_val) = self._infer_public(
            state, acts, history_counts=history_counts
        )

        # QSearch + Expectiminimax 全走子覆盖战术定价 + 相对对数先验有界融合
        scored_actions = self._price_actions(
            state, policy_probs, history_counts=history_counts, avoid=avoid,
            exact_scores=True, root_scalar_val=(0.0 if is_struct_draw else scalar_val),
            _stop_reset_done=True,
        )
        best_act = scored_actions[0][0] if scored_actions else acts[0]
        if is_struct_draw:
            return {
                "win": 0.0,
                "draw": 1.0,
                "loss": 0.0,
                "value": 0.0,
                "best_action": best_act,
                "action_scores": scored_actions,
            }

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
            self.last_analysis = [{
                "rank": 1, "action": acts[0], "score": 0.0, "tac_score": 0.0,
                "exact": True, "prior": 1.0, "visits": 0, "visit_share": 1.0,
                "win_pct": 33.3, "draw_pct": 33.4, "loss_pct": 33.3,
            }]
            return [(acts[0], 1.0)]

        max_q = getattr(state.cfg, "no_capture_draw_plies", 0)
        if max_q > 0 and state.quiet >= max_q:
            self.last_analysis = [
                {
                    "rank": i + 1, "action": a, "score": 0.0, "tac_score": 0.0,
                    "exact": True, "prior": 1.0 / len(acts), "visits": 0, "visit_share": 0.0,
                    "win_pct": 0.0, "draw_pct": 100.0, "loss_pct": 0.0,
                }
                for i, a in enumerate(acts[:6])
            ]
            return [(a, 0.0) for a in acts[:topn]]

        # topn == 1 实战/门控快路径：直接启用根节点 PVS 零窗口 + Star1 界剪枝（保持最优着法数学等价）
        if topn <= 1:
            self.engine.stopped = False
            _cs_pre = self.engine._cpp_search_engine() if self.engine.use_cpp_search else None
            if _cs_pre is not None:
                _cs_pre.stopped = False
            policy_probs, (_, _, _, scalar_val) = self._infer_public(state, acts, history_counts=history_counts)
            scored = self._price_actions(
                state, policy_probs, history_counts=history_counts,
                avoid=avoid, exact_scores=False, root_scalar_val=scalar_val,
                _stop_reset_done=True,
            )
            return scored[:1] if scored else [(acts[0], 0.0)]

        eval_info = self.evaluate_position(state, history_counts=history_counts, avoid=avoid)
        scored = eval_info.get("action_scores", [])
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

    def _compute_prior_bonus(self, prob: float, p_group_max: float,
                             class_log_term: float = 0.0,
                             prior_weight_override: Optional[float] = None,
                             prior_band_override: Optional[float] = None) -> float:
        """计算同类分组相对对数先验加成（消除 46 暗子 vs 3 走子的概率稀释失真）。"""
        pw = self.prior_weight if prior_weight_override is None else float(prior_weight_override)
        if pw == 0.0:
            return 0.0
        pband = self.prior_band if prior_band_override is None else float(prior_band_override)
        p = max(float(prob), 1e-6)
        within_log = math.log(min(1.0, p / max(p_group_max, 1e-6)))
        prior_term = max(-pband, min(0.0, (within_log + class_log_term) * self.prior_log_scale))
        return pw * prior_term

    def _build_group_prior_map(self, policy_probs: Dict[Action, float],
                               moves: List[Action],
                               flips: List[Action],
                               rem_hidden: int = 0) -> Dict[Action, float]:
        """按 move / flip 两类分别归一化最大概率，并温和融合大类总概率偏好。"""
        is_macro = bool(getattr(self.net, "use_macro_wdl", False))
        p_max_move = max((float(policy_probs.get(a, 0.0)) for a in moves), default=1.0)
        p_max_flip = max((float(policy_probs.get(a, 0.0)) for a in flips), default=1.0)
        s_move = sum(float(policy_probs.get(a, 0.0)) for a in moves)
        s_flip = sum(float(policy_probs.get(a, 0.0)) for a in flips)
        s_max_class = max(s_move, s_flip, 1e-6)
        both_present = bool(moves and flips)
        # 当盘面仅有 1~2 个可走子且移动总概率偏低时，防止唯一劣质走子因 p/p_max_move==1.0 白拿零惩罚
        p_ref_move = p_max_move
        if both_present and len(moves) <= 2 and s_move < s_flip * 0.35:
            p_ref_move = max(p_max_move, p_max_flip * 0.85)
        cls_coeff = 0.35
        pw_ovr: Optional[float] = None
        pb_ovr: Optional[float] = None
        if is_macro and self.prior_weight > 0.0:
            # 严格守住 0-ply 裸网先验护栏（恒低于排长 18.0，并随暗子归零平滑收紧），
            # 保留开中局大局观引导的同时，绝不以低熵 RL 尖峰先验压翻 C++ d=4/5 救子或残局守营正手
            if rem_hidden >= 12:
                pw_ovr = max(0.55, min(self.prior_weight, 0.62))
                pb_ovr = min(self.prior_band, 12.0)
                if both_present and s_flip > s_move * 1.45:
                    cls_coeff = 1.15
            elif rem_hidden > 0:
                pw_ovr = min(self.prior_weight, 0.48)
                pb_ovr = min(self.prior_band, 11.0)
            else:
                pw_ovr = min(self.prior_weight, 0.35)
                pb_ovr = min(self.prior_band, 9.0)
        cls_move = cls_coeff * math.log(min(1.0, max(s_move, 1e-6) / s_max_class)) if both_present else 0.0
        cls_flip = cls_coeff * math.log(min(1.0, max(s_flip, 1e-6) / s_max_class)) if both_present else 0.0
        out: Dict[Action, float] = {}
        for a, prob in policy_probs.items():
            if a.kind == "move":
                out[a] = self._compute_prior_bonus(float(prob), p_ref_move, cls_move, pw_ovr, pb_ovr)
            else:
                out[a] = self._compute_prior_bonus(float(prob), p_max_flip, cls_flip, pw_ovr, pb_ovr)
        return out

    @staticmethod
    def _has_unquiesced_enemy_recapture(state: GameState, act: Action, nxt: GameState) -> bool:
        """检测 1-ply 后继态 `nxt` 是否处于未静态结算的高危交火半途（纯公共态，零耗时）：
        1. 我方刚落子格 `act.to`（非行营）正被敌方明子一步反吃或被敌方炸弹/低等价子反炸；
        2. 或盘面存在我方非行营高价值子（营长及以上或工兵）处于敌方一步无保护白吃火力下。
        此类非静态后继态上 1-ply 裸网估值尚未扣除对手下一手反吃，绝不允许释放正向 `macro_cliff` 或虚高 `after_val`。
        """
        if act.kind != "move" or act.to is None or nxt.is_terminal():
            return False
        my = state.my_color()
        if my is None:
            return False
        opp = other(my)
        board_nxt = nxt.board

        # 1. 刚落子格是否立刻面临敌方直接反吃 / 炸弹反炸
        mover_after = board_nxt.get(act.to)
        if (
            mover_after is not None
            and mover_after.revealed
            and mover_after.color == my
            and not is_camp(act.to)
        ):
            mv_v = DEFAULT_PIECE_VALUES.get(mover_after.rank, 20.0)
            for ep, epc in board_nxt.items():
                if not epc.revealed or epc.color != opp or epc.rank in (Rank.LEI, Rank.QI):
                    continue
                res = battle(epc.rank, mover_after.rank)
                if res not in (ATTACKER_WINS, BOTH_DIE):
                    continue
                if act.to not in iter_direct_attack_targets(board_nxt, ep):
                    continue
                if res == ATTACKER_WINS:
                    return True
                # 炸弹反炸我方司/军/师，或同归于尽对手付出 <= 我方子力
                if epc.rank == Rank.ZHA and mover_after.rank in (Rank.SI, Rank.JUN, Rank.SHI):
                    return True
                if DEFAULT_PIECE_VALUES.get(epc.rank, 20.0) <= mv_v * 1.05:
                    return True

        # 2. 我方吃子动作（或非静步）后，盘面是否仍遗留我方无保护高价值悬子（>=营长或工兵）遭敌一步白吃
        for mp, mpc in board_nxt.items():
            if not mpc.revealed or mpc.color != my or is_camp(mp):
                continue
            if mpc.rank not in (Rank.SI, Rank.JUN, Rank.SHI, Rank.LV, Rank.TUAN, Rank.YING, Rank.GONG):
                continue
            killers: List[Rank] = []
            for ep, epc in board_nxt.items():
                if not epc.revealed or epc.color != opp or epc.rank in (Rank.LEI, Rank.QI):
                    continue
                if battle(epc.rank, mpc.rank) == ATTACKER_WINS:
                    if mp in iter_direct_attack_targets(board_nxt, ep):
                        killers.append(epc.rank)
            if not killers:
                continue
            non_zha = [r for r in killers if r != Rank.ZHA]
            best_killer = max(non_zha, key=lambda r: int(r)) if non_zha else killers[0]
            mpc_v = DEFAULT_PIECE_VALUES.get(mpc.rank, 20.0)
            killer_v = DEFAULT_PIECE_VALUES.get(best_killer, 20.0)
            defended = False
            for ap, apc in board_nxt.items():
                if ap == mp or not apc.revealed or apc.color != my or apc.rank in (Rank.LEI, Rank.QI):
                    continue
                res_def = battle(apc.rank, best_killer)
                if res_def == ATTACKER_WINS:
                    if mp in iter_direct_attack_targets(board_nxt, ap):
                        defended = True
                        break
                elif res_def == BOTH_DIE:
                    # 严格 SEE：仅当反兑净不亏（如廉价炸弹+小子换敌司令）才视作有效护卫；
                    # 己方同级主帅（如司令兑司令）无法挽回被白吃的悬子损失，不视作受保护
                    apc_v = DEFAULT_PIECE_VALUES.get(apc.rank, 20.0)
                    if apc_v + mpc_v <= killer_v * 1.05:
                        if mp in iter_direct_attack_targets(board_nxt, ap):
                            defended = True
                            break
            if not defended:
                return True
        return False

    @torch.no_grad()
    def _compute_afterstate_value_bonuses(self, state: GameState,
                                          nxt_cache: Dict[Action, GameState],
                                          flip_cands: Optional[List[Action]] = None,
                                          eff_contempt: float = 0.0) -> Dict[Action, float]:
        """对非终局根走子及精选翻棋候选的后继公共态（严格对齐 seat=child.turn 同分布视角）
        执行单次批处理 Value 推理，输出带 Contempt 战斗欲修正的零均值阵型评估分。
        """
        self._last_after_wdl = {}
        self._last_macro_cliff = {}
        if self.value_weight <= 0.0 or self.prior_weight == 0.0:
            return {}
        from .state import Piece
        from .rules import other

        is_macro = bool(getattr(self.net, "use_macro_wdl", False))
        in_ch = int(getattr(self.net, "in_channels", 38))
        is_remote = hasattr(self.net, "slot_id")
        arrs: List[np.ndarray] = []
        remote_states: List[GameState] = []
        move_slots: List[Tuple[Action, int]] = []
        flip_slots: List[Tuple[Action, List[Tuple[int, float]]]] = []

        for a, nxt in nxt_cache.items():
            if nxt.is_terminal():
                continue
            move_slots.append((a, len(remote_states) if is_remote else len(arrs)))
            if is_remote:
                remote_states.append(nxt)
            else:
                arrs.append(encode_state_np(nxt, seat=nxt.turn, world=None, in_channels=in_ch))

        if flip_cands:
            from .search import _STAR1_IMPORTANCE
            rem = state.remaining_types()
            total_hidden = sum(rem.values())
            if total_hidden > 0:
                # 优先覆盖炸弹/司令/军长等高战术冲击身份，避免仅按剩余枚数前4截断而漏掉敌方核威胁
                top_rem = sorted(
                    rem.items(),
                    key=lambda kv: (_STAR1_IMPORTANCE.get(kv[0][1], 1), kv[1], kv[0][0], int(kv[0][1])),
                    reverse=True,
                )[:8]
                top_cnt_sum = sum(cnt for _, cnt in top_rem) or 1
                max_fl_eval = 8 if is_macro else 6
                for fa in flip_cands[:max_fl_eval]:
                    sub_indices: List[Tuple[int, float]] = []
                    for (clr, rk), cnt in top_rem:
                        b = dict(state.board)
                        b[fa.frm] = Piece(clr, rk, revealed=True)
                        sc = dict(state.seat_color)
                        ffd = state.first_flip_done
                        if not ffd:
                            sc[state.turn] = clr
                            sc[1 - state.turn] = other(clr)
                            ffd = True
                        ch = GameState(
                            board=b, dead=state.dead, seat_color=sc, turn=1 - state.turn,
                            first_flip_done=ffd, ply=state.ply + 1, winner=state.winner,
                            win_reason=state.win_reason, cfg=state.cfg, quiet=state.quiet + 1,
                        )
                        cur_idx = len(remote_states) if is_remote else len(arrs)
                        sub_indices.append((cur_idx, float(cnt) / float(top_cnt_sum)))
                        if is_remote:
                            remote_states.append(ch)
                        else:
                            arrs.append(encode_state_np(ch, seat=ch.turn, world=None, in_channels=in_ch))
                    if sub_indices:
                        flip_slots.append((fa, sub_indices))

        if len(move_slots) + len(flip_slots) < 2 or (not remote_states if is_remote else not arrs):
            return {}

        if is_remote:
            # 远端单卡集中微批：d_off = +eff_contempt 使得 -(opp_v + eff_contempt * p_draw) == my_u
            r_items = [
                (st_c, st_c.turn, None, None, None, float(eff_contempt))
                for st_c in remote_states
            ]
            r_outs = self.net.predict_batch(r_items, device=self.device)
            my_u = np.array([-float(v_out) for _pol, v_out in r_outs], dtype=np.float32)
            my_w_arr = np.maximum(0.0, my_u)
            my_l_arr = np.maximum(0.0, -my_u)
            my_d_arr = np.maximum(0.0, 1.0 - my_w_arr - my_l_arr)
        else:
            self.net.eval()
            batch_t = torch.from_numpy(np.stack(arrs)).float().to(self.device)
            _, val_out = self.net.forward(batch_t)
            if val_out.shape[-1] == 3:
                vp = F.softmax(val_out, dim=-1).cpu().numpy()
                # 后继态以对手 ch.turn 为行棋方：vp[:,2]=P(对手负)=我胜，vp[:,0]=P(对手胜)=我负，vp[:,1]=P(和)
                my_u = (vp[:, 2] - vp[:, 0]) - float(eff_contempt) * vp[:, 1]
                my_w_arr = vp[:, 2]
                my_d_arr = vp[:, 1]
                my_l_arr = vp[:, 0]
            else:
                opp_v = val_out.squeeze(-1).cpu().numpy()
                my_u = -opp_v
                my_w_arr = np.maximum(0.0, my_u)
                my_l_arr = np.maximum(0.0, -my_u)
                my_d_arr = np.maximum(0.0, 1.0 - my_w_arr - my_l_arr)

        raw_map: Dict[Action, float] = {}
        wdl_map: Dict[Action, Tuple[float, float, float]] = {}
        for a, idx in move_slots:
            raw_map[a] = float(my_u[idx])
            wdl_map[a] = (float(my_w_arr[idx]), float(my_d_arr[idx]), float(my_l_arr[idx]))
        for fa, subs in flip_slots:
            raw_map[fa] = sum(w_p * float(my_u[idx]) for idx, w_p in subs)
            wdl_map[fa] = (
                sum(w_p * float(my_w_arr[idx]) for idx, w_p in subs),
                sum(w_p * float(my_d_arr[idx]) for idx, w_p in subs),
                sum(w_p * float(my_l_arr[idx]) for idx, w_p in subs),
            )
        self._last_after_wdl = wdl_map

        if len(raw_map) < 2:
            return {}
        mean_u = sum(raw_map.values()) / len(raw_map)
        eff_v_scale = max(self.value_scale, 14.0) if is_macro else self.value_scale
        out: Dict[Action, float] = {}
        cliff_out: Dict[Action, float] = {}
        for a, u_val in raw_map.items():
            u_diff = u_val - mean_u
            centered = max(-1.0, min(1.0, u_diff))
            val_b = self.value_weight * centered * eff_v_scale
            unquiesced = (
                a.kind == "move"
                and a in nxt_cache
                and self._has_unquiesced_enemy_recapture(state, a, nxt_cache[a])
            )
            if unquiesced and val_b > 0.0:
                val_b = 0.0
            out[a] = val_b
            if is_macro and abs(u_diff) > 0.14:
                # V7 胜和相变死区放大器：|ΔU|<=0.14 零触发防抖动；对未静态结算反吃/反炸后继态严禁释放正向相变幻觉
                if u_diff > 0.0 and unquiesced:
                    continue
                cliff_exc = math.copysign(abs(u_diff) - 0.14, u_diff)
                cliff_out[a] = max(-24.0, min(24.0, 38.0 * cliff_exc))
        self._last_macro_cliff = cliff_out
        return out

    def _run_strategic_corridor_mcts(
        self,
        state: GameState,
        safe_corridor: Set[Action],
        history_counts: Optional[dict],
        avoid: Optional[Set],
        deadline: Optional[float],
        max_sims: int,
        reuse_decay: float = 0.85,
        contempt_override: Optional[float] = None,
    ) -> Dict[Action, float]:
        """在 C++ 战术排雷验证后的安全走法走廊（safe_corridor）内运行带 Contempt 的神经网络长线 MCTS，
        支持从 `tree_bank` 继承前序回合/后台 Pondering 累积的子树访问统计。
        """
        self._last_mcts_stats = {}
        self.last_reused_sims = 0
        if len(safe_corridor) < 2 or max_sims < 16 or self.prior_weight == 0.0 or self.strategic_weight <= 0.0:
            self.last_mcts_sims = 0
            return {}
        from .mcts import MCTS
        bsz = 8 if str(self.device).startswith("cuda") else 4
        reuse_root = self.tree_bank.get_reusable_root(state, decay=reuse_decay)
        if reuse_root is not None:
            self.last_reused_sims = sum(
                ch.visit_count for a, ch in reuse_root.children.items() if a in safe_corridor
            )
        is_macro = bool(getattr(self.net, "use_macro_wdl", False))
        mcts = MCTS(
            self.net,
            simulations=max_sims,
            c_puct=0.90,
            device=self.device,
            batch_size=bsz,
            contempt=self.contempt if contempt_override is None else float(contempt_override),
            root_policy_temp=1.20,
            balance_move_flip_priors=False,
            use_gumbel=self.use_corridor_gumbel,
            tactical_leaf_qsearch=True,
            use_wdl_contempt=True if is_macro else None,
        )
        root_holder: list = []
        mcts.search(
            state,
            temperature=1.0,
            add_noise=False,
            rng=self.rng,
            history_counts=history_counts,
            avoid=avoid,
            allowed_actions=safe_corridor,
            deadline=deadline,
            reuse_root=reuse_root,
            _debug_out_root=root_holder,
        )
        if not root_holder:
            self.last_mcts_sims = 0
            return {}
        root_node = root_holder[0]
        tot_v = sum(ch.visit_count for ch in root_node.children.values())
        self.last_mcts_sims = int(tot_v)
        if tot_v >= 8:
            self.tree_bank.put_tree(state, root_node, max_ply_index=2)
        if tot_v < 8:
            return {}
        rem_pool = state.remaining_types()
        fb_q = float(self.last_root_wdl[0] - self.last_root_wdl[2])
        q_by_act: Dict[Action, float] = {}
        for a, ch in root_node.children.items():
            if ch.visit_count > 0:
                qv = float(ch.exact_flip_q(rem_pool, fallback_q=fb_q)) if a.kind == "flip" else float(ch.q_value)
                q_by_act[a] = qv
                self._last_mcts_stats[a] = (
                    int(ch.visit_count),
                    float(ch.visit_count) / float(max(1, tot_v)),
                    qv,
                )
        visited_qs = [q_by_act[a] for a in root_node.children.keys()
                      if a in safe_corridor and a in q_by_act]
        if len(visited_qs) < 2:
            return {}
        hidden_cnt = state.remaining_hidden_count()
        is_inf_mcts = (
            float(self.last_root_wdl[2]) > float(self.last_root_wdl[0]) + 0.12
            and float(self.last_root_wdl[0]) < 0.25
        )
        if hidden_cnt == 0:
            endgame_mcts_scale = 0.25
        elif hidden_cnt <= 6:
            endgame_mcts_scale = 0.55 if (is_macro and is_inf_mcts) else 0.35
        else:
            endgame_mcts_scale = 1.0
        if abs(fb_q) >= 0.72 and not (is_macro and is_inf_mcts):
            # 悬殊胜负区间（|W-L|>=0.72）神经网络 WDL 趋近饱和，收缩走廊 MCTS 权重防止饱和噪声翻转 C++ 精确分差
            endgame_mcts_scale *= 0.45
        base_sw = max(self.strategic_weight, 22.0) if is_macro else self.strategic_weight
        eff_sw = base_sw * endgame_mcts_scale
        eff_vf = (2.0 if is_macro else 1.2) * endgame_mcts_scale
        mean_q = sum(visited_qs) / len(visited_qs)
        bonuses: Dict[Action, float] = {}
        for a, ch in root_node.children.items():
            if a in safe_corridor and a in q_by_act:
                v_cnt = float(ch.visit_count)
                v_frac = v_cnt / float(tot_v)
                conf = v_cnt / (v_cnt + 6.0)
                q_diff = max(-1.0, min(1.0, q_by_act[a] - mean_q))
                bonuses[a] = conf * eff_sw * q_diff + eff_vf * v_frac
        return bonuses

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
                       exact_scores: bool = True,
                       root_scalar_val: float = 0.0,
                       _stop_reset_done: bool = False) -> List[Tuple[Action, float]]:
        """P4 强混合动作定价：全明子走法覆盖 + PVS/Star1 根界剪枝 + 同类分组先验融合。

        规则层硬判定（不经评分）：
          1. 一步吃旗必胜 -> 终局捷径直接返回；
          2. 走后立即终局的动作 -> ±WIN_SCORE / 0；
        关键升级（根治混合引擎防偷旗漏筛、开局翻棋概率稀释与营间互窜）：
          - 100% 保留全部合法 move 动作进入 C++ 搜索（杜绝铁路封堵/护旗静步被 Top-K 误裁）；
          - `move` 与 `flip` 同类内部独立计算相对最大概率对数比，消除 46 暗子均摊概率被罚 `-7.4` 分的失真；
          - 对无友军腾笼接应且无敌军贴营威胁的纯营间空走施加 `IDLE_CAMP_SHUTTLE_PENALTY` 硬抑制；
          - `exact_scores=False`（单步决策）时启用精确等价的根 PVS 零窗口与 Star1 机会节点 alpha 截断。
        """
        # 终局捷径：一步吃旗制胜，直接选为决策动作
        for a in policy_probs:
            if a.kind == "move":
                tgt = state.board.get(a.to)
                if tgt is not None and tgt.revealed and tgt.rank == Rank.QI:
                    self.last_analysis = [{
                        "rank": 1, "action": a, "score": float(WIN_SCORE),
                        "tac_score": float(WIN_SCORE), "exact": True,
                        "prior": float(policy_probs.get(a, 1.0)),
                        "visits": 0, "visit_share": 1.0,
                        "win_pct": 99.9, "draw_pct": 0.0, "loss_pct": 0.1,
                    }]
                    return [(a, float(WIN_SCORE))]

        from .core_bridge import (HAS_CPP_CORE, default_search_threads,
                                  encode_state_blob, junqi_core,
                                  py_action_to_cpp)
        from .search import (UNFAVORABLE_BOMB_TRADE_PENALTY,
                             compute_root_urgency_adjustment, compute_zobrist,
                             idle_camp_shuttle_penalty,
                             is_unfavorable_bomb_trade)

        root_zkey = compute_zobrist(state)
        _, tt_move = self.engine.tt.lookup(root_zkey, 0, -WIN_SCORE, WIN_SCORE)

        moves: List[Action] = []
        flips: List[Action] = []
        for a in policy_probs:
            if a.kind == "move":
                moves.append(a)
            else:
                flips.append(a)

        is_macro_net = bool(getattr(self.net, "use_macro_wdl", False))
        rem_hidden = state.remaining_hidden_count()
        cand_set: Set[Action] = set(moves)
        top_nn_flip: Optional[Action] = None
        s_flip_mass = sum(float(policy_probs.get(a, 0.0)) for a in flips)
        if flips:
            by_nn = sorted(flips, key=lambda a: policy_probs.get(a, 0.0), reverse=True)
            top_nn_flip = by_nn[0] if by_nn else None
            if self.candidate_k >= len(policy_probs):
                cand_set.update(flips)
            else:
                max_flips = (7 if moves else 10) if is_macro_net else (5 if moves else 8)
                by_heur = sorted(flips, key=lambda a: self.engine._score_action(a, state, 0, tt_move), reverse=True)
                cand_set.update(by_heur[:max_flips])
                cand_set.update(by_nn[:(5 if is_macro_net else 3)])

        prior_map = self._build_group_prior_map(policy_probs, moves, flips, rem_hidden=rem_hidden)

        ordered_cands = sorted(
            cand_set,
            key=lambda a: self._root_order_key(a, state, policy_probs, tt_move),
            reverse=True,
        )
        nxt_cache: Dict[Action, GameState] = {}
        rep_cache: Dict[Action, Tuple[float, bool]] = {}
        urgency_map: Dict[Action, float] = {}
        bad_bomb_set: Set[Action] = set()
        chase_forfeit_set: Set[Action] = set()
        for a in ordered_cands:
            if a.kind == "move":
                nxt = state.apply(a)
                nxt_cache[a] = nxt
                pkey = position_key(nxt)
                rep_pen = 0.0
                hit = False
                is_rep_limit = bool(
                    (avoid and pkey in avoid)
                    or (history_counts and history_counts.get(pkey, 0) >= max(1, state.cfg.repetition_draw_count - 1))
                )
                if is_rep_limit:
                    rep_kind = classify_root_repetition_move(state, a, nxt)
                    if rep_kind == "loss_by_my_chase":
                        chase_forfeit_set.add(a)
                        rep_pen += float(WIN_SCORE)
                        hit = True
                    elif rep_kind == "draw":
                        if avoid and pkey in avoid:
                            rep_pen += self.rep_penalty
                            hit = True
                        if history_counts and history_counts.get(pkey, 0) >= 2:
                            rep_pen += self.rep_penalty
                            hit = True
                elif history_counts and history_counts.get(pkey, 0) == 1:
                    rep_kind_soft = classify_root_repetition_move(state, a, nxt)
                    if rep_kind_soft in ("loss_by_my_chase", "draw"):
                        rep_pen += self.rep_penalty * 0.1
                urg = compute_root_urgency_adjustment(state, a)
                shuttle_pen = idle_camp_shuttle_penalty(state, a)
                if shuttle_pen > 0.0:
                    urg -= shuttle_pen
                if is_unfavorable_bomb_trade(state, a):
                    urg -= UNFAVORABLE_BOMB_TRADE_PENALTY
                    bad_bomb_set.add(a)
                urgency_map[a] = urg
                rep_cache[a] = (rep_pen, hit)
            else:
                urgency_map[a] = compute_root_urgency_adjustment(state, a)
                rep_cache[a] = (0.0, False)

        from .mcts import compute_effective_contempt, compute_wdl_dynamic_contempt
        if is_macro_net:
            eff_contempt = compute_wdl_dynamic_contempt(self.contempt, self.last_root_wdl)
        else:
            eff_contempt = compute_effective_contempt(self.contempt, root_scalar_val)
        # 深度门控 Contempt：当战术搜索仅 <=2 层且无 MCTS 二阶段长线校验时，自动衰减正向和棋蔑视，杜绝浅层盲目拒和送困毙
        if eff_contempt > 0.0 and self.tactical_depth <= 2 and self.time_limit_ms < 350 and self.strategic_sims == 0:
            eff_contempt *= 0.25
        # 优势久攻不下动态增压：当客观胜率明确占优且连续无吃子步数持续攀升时，平滑提高和棋蔑视打破僵持
        mcts_contempt = self.contempt
        if eff_contempt >= 0.0 and root_scalar_val > 0.18 and state.quiet >= 15 and self.contempt > 0.0:
            quiet_boost = min(0.22, ((state.quiet - 15) / 25.0) * 0.22)
            eff_contempt = min(0.55, eff_contempt + quiet_boost)
            mcts_contempt = min(0.55, self.contempt + quiet_boost)
        sel_flips = [a for a in ordered_cands if a.kind == "flip"]
        is_struct_draw_root, _ = is_dead_draw(state)
        after_val_map = self._compute_afterstate_value_bonuses(
            state, nxt_cache, flip_cands=sel_flips, eff_contempt=(0.0 if is_struct_draw_root else eff_contempt)
        )
        if is_struct_draw_root:
            prior_map = {k: v * 0.20 for k, v in prior_map.items()}
            after_val_map = {k: v * 0.20 for k, v in after_val_map.items()}
        raw_cliff_map = dict(self._last_macro_cliff) if (is_macro_net and not is_struct_draw_root) else {}

        cs = self.engine._cpp_search_engine() if self.engine.use_cpp_search else None
        if not _stop_reset_done:
            self.engine.stopped = False
            if cs is not None:
                cs.stopped = False
        if self.engine.stopped or (cs is not None and cs.stopped):
            return [(a, 0.0) for a in ordered_cands]
        root_path = {root_zkey}
        root_blob: Optional[bytes] = None
        child_blob_cache: Dict[Action, bytes] = {}
        if cs is not None:
            cs.reset_stats()
            if hasattr(cs, "use_lmr"):
                eff_lmr = (self.time_limit_ms > 0) if self.engine.use_lmr is None else bool(self.engine.use_lmr)
                cs.use_lmr = eff_lmr
            if hasattr(cs, "perpetual_chase_loss"):
                cs.perpetual_chase_loss = bool(getattr(state.cfg, "perpetual_chase_loss", True))
            root_blob = encode_state_blob(state)
            cs.set_root_blob(root_blob)

        mobile_cnt_all = sum(
            1 for pc in state.board.values()
            if pc.revealed and pc.rank not in (Rank.LEI, Rank.QI)
        )
        pure_open_few_endgame = (rem_hidden == 0 and mobile_cnt_all <= 8)
        has_high_cap = any(
            (t := state.board.get(a.to)) is not None
            and t.revealed
            and (t.rank in (Rank.SI, Rank.JUN, Rank.SHI, Rank.LV, Rank.ZHA, Rank.QI)
                 or (t.rank == Rank.LEI and (m := state.board.get(a.frm)) is not None and m.rank == Rank.GONG))
            for a in moves
        )
        overall_deadline: Optional[float] = None
        use_dual_stage_budget = (
            self.time_limit_ms >= 200
            and self.prior_weight > 0.0
            and self.strategic_weight > 0.0
            and not (rem_hidden == 0 and mobile_cnt_all <= 6)
        )
        if self.time_limit_ms > 0:
            overall_deadline = time.perf_counter() + self.time_limit_ms / 1000.0
            if pure_open_few_endgame:
                tac_ratio = 0.92
            elif self.time_limit_ms < 320:
                tac_ratio = 0.68
            elif self.time_limit_ms >= 1000:
                # 1s+ 标准/深算/大师档：给 C++ 深搜分配 72%~76%（仍留足 ~500ms / 500+ GPU MCTS sims）冲击 d=5~6
                tac_ratio = 0.76 if has_high_cap else 0.72
            elif has_high_cap:
                tac_ratio = 0.72 if is_macro_net else 0.76
            else:
                tac_ratio = 0.66 if is_macro_net else 0.65
            tac_ms = int(self.time_limit_ms * tac_ratio) if use_dual_stage_budget else self.time_limit_ms
            self.engine.deadline = time.perf_counter() + tac_ms / 1000.0
            if cs is not None:
                cs.set_deadline_ms(float(tac_ms))
        else:
            self.engine.deadline = math.inf
            if cs is not None:
                cs.set_deadline_ms(0.0)

        need_corridor = (self.strategic_sims > 0 or use_dual_stage_budget)
        is_inferior_root = (
            float(self.last_root_wdl[2]) > float(self.last_root_wdl[0]) + 0.12
            and float(self.last_root_wdl[0]) < 0.25
        )
        if is_macro_net:
            if is_inferior_root:
                eff_base_corridor = max(self.tactical_corridor_margin, 26.0)
            elif rem_hidden <= 6:
                eff_base_corridor = max(self.tactical_corridor_margin, 10.5)
            else:
                # 非劣势中局严格控制在单排长 (18.0) 以内，防止白丢排长进入安全走廊同时加速根层 PVS 截断
                eff_base_corridor = max(self.tactical_corridor_margin, 14.5)
        else:
            eff_base_corridor = self.tactical_corridor_margin
        if need_corridor:
            win_margin = eff_base_corridor + 0.25
        else:
            win_margin = 0.25
        corridor_prune_margin = max(eff_base_corridor + 7.5, 30.0 if is_macro_net else 16.0)
        eff_threads = default_search_threads(self.time_limit_ms, self.search_threads)

        # 纯明/极少暗子残局自适应加深（2v1/3v2 围杀与少子排雷收官）：暗子归零或极少且可动子少时，
        # 自动把战术视野放宽至 d=4~10（零时限模式下加 55ms 安全上限，保证基线层必完且绝不卡顿）
        has_open_sapper = any(pc.revealed and pc.rank == Rank.GONG for pc in state.board.values())
        base_d = max(1, self.tactical_depth)
        max_d = base_d
        if cs is not None and base_d >= 3 and rem_hidden == 0:
            mobile_cnt = mobile_cnt_all
            if mobile_cnt <= 4 or (mobile_cnt == 5 and has_open_sapper):
                max_d = max(base_d, 6)
            elif mobile_cnt <= 6:
                max_d = max(base_d, 5)
            elif mobile_cnt <= 8 and len(ordered_cands) <= 16:
                max_d = max(base_d, 4)
        elif cs is not None and base_d >= 3 and self.time_limit_ms >= 350 and 1 <= rem_hidden <= 4 and len(ordered_cands) <= 14:
            max_d = max(base_d, 5)
        if cs is not None and base_d >= 3 and self.time_limit_ms >= 350:
            if self.time_limit_ms >= 10000:
                dyn_cap = 18 if rem_hidden <= 4 else 14
            elif self.time_limit_ms >= 3500:
                dyn_cap = 14 if rem_hidden <= 4 else 11
            elif self.time_limit_ms >= 1000:
                dyn_cap = 10 if rem_hidden == 0 else 8
            else:
                dyn_cap = 5
            max_d = max(max_d, dyn_cap)

        # 极简纯明工兵破阵收官（零暗子、可动明子 <= 5 [涵盖含工兵 3v2] 且盘面存有工兵火种、C++ 深搜层 >= 6）：
        # 温和收敛 0/1-ply 神经网络先验权重至 0.45，防止 0-ply 视界偏差翻转 C++ d=6 精确断轨护工与排雷拔旗正手
        max_q_cfg = getattr(state.cfg, "no_capture_draw_plies", 0)
        near_clock_draw = (max_q_cfg > 0 and state.quiet >= max_q_cfg - 4)
        if near_clock_draw:
            prior_map = {k: v * 0.12 for k, v in prior_map.items()}
            after_val_map = {k: v * 0.12 for k, v in after_val_map.items()}
        elif rem_hidden == 0 and mobile_cnt_all <= 5 and has_open_sapper and cs is not None and max_d >= 6:
            open_nn_scale = 0.45
            prior_map = {k: v * open_nn_scale for k, v in prior_map.items()}
            after_val_map = {k: v * open_nn_scale for k, v in after_val_map.items()}

        def _depth_prior_scale(depth_cur: int) -> float:
            if rem_hidden == 0:
                if depth_cur <= 4:
                    return 1.0
                return 0.78 if depth_cur == 5 else 0.62
            if depth_cur <= 4:
                return 1.0
            if is_macro_net:
                return 0.85 if depth_cur == 5 else 0.72
            if depth_cur == 5:
                return 0.55
            return 0.40

        use_cpp_batch_root = (
            cs is not None
            and HAS_CPP_CORE
            and root_blob is not None
            and hasattr(cs, "search_root_parallel")
        )

        start_d = 1 if self.time_limit_ms > 0 else base_d
        bonus_deadline_set = False
        val_map: Dict[Action, float] = {}
        exact_mask: Dict[Action, bool] = {}
        self.last_completed_depth = 0
        prev_layer_sec = 0.0
        min_ids_d = min(base_d, 3) if self.time_limit_ms > 0 else base_d
        try:
            for d in range(start_d, max_d + 1):
                d_pri_scale = _depth_prior_scale(d)
                if self.time_limit_ms > 0 and d > min_ids_d and math.isfinite(self.engine.deadline):
                    # 若前一层已完成搜索且锁定了精确必杀解 (>= WIN_SCORE*0.5)，立即瞬回免除深算/大师档无效空转等待
                    if val_map and any(
                        exact_mask.get(act_k, False) and v_prev >= WIN_SCORE * 0.5
                        for act_k, v_prev in val_map.items()
                    ):
                        break
                    rem_tac_sec = self.engine.deadline - time.perf_counter()
                    if rem_tac_sec <= 0.015:
                        break
                    extrap_mult = 1.05 if rem_hidden > 0 else 1.40
                    if prev_layer_sec > 0.0 and rem_tac_sec < prev_layer_sec * extrap_mult:
                        break
                layer_t0 = time.perf_counter()
                if self.time_limit_ms == 0 and d > base_d and not bonus_deadline_set:
                    bonus_deadline_set = True
                    bonus_ms = 55.0
                    self.engine.deadline = time.perf_counter() + bonus_ms / 1000.0
                    if cs is not None:
                        cs.set_deadline_ms(bonus_ms)
                layer_vals: Dict[Action, float] = {}
                layer_exact: Dict[Action, bool] = {}
                layer_totals: Dict[Action, float] = {}
                best_total_so_far = -math.inf
                aborted = False
                if d >= 3 and self.time_limit_ms > 0 and moves and val_map:
                    # 深层（d>=3）限时模式：100% 保留全部合法 move，翻棋保留 d-1 高分候选及网络首选翻棋
                    layer_cands: List[Action] = []
                    kept_flips = 0
                    max_kept_flips = 5 if is_macro_net else 3
                    for cand_a in ordered_cands:
                        if cand_a.kind == "move":
                            layer_cands.append(cand_a)
                        elif kept_flips < max_kept_flips or (top_nn_flip is not None and cand_a == top_nn_flip and s_flip_mass >= 0.18):
                            layer_cands.append(cand_a)
                            kept_flips += 1
                else:
                    layer_cands = list(ordered_cands)

                # 当网络对翻棋具有显著总概率偏好 (s_flip_mass >= 0.18) 时，确保网络 #1 翻棋进入 MultiPV-6 全窗口槽位获得精确 Star1 估值
                if top_nn_flip is not None and s_flip_mass >= 0.18 and top_nn_flip in layer_cands:
                    fl_pos = layer_cands.index(top_nn_flip)
                    if fl_pos >= 6:
                        layer_cands.pop(fl_pos)
                        layer_cands.insert(5, top_nn_flip)

                if use_cpp_batch_root and layer_cands:
                    specs = []
                    for a in layer_cands:
                        sp = junqi_core.RootCandSpec()
                        sp.act = py_action_to_cpp(a)
                        r_pen, _ = rep_cache[a]
                        urg_a = urgency_map.get(a, 0.0)
                        sp.r_pen = float(r_pen)
                        sp.adj_offset = float(
                            d_pri_scale * (prior_map.get(a, 0.0) + after_val_map.get(a, 0.0)) + urg_a - r_pen
                        )
                        if a in val_map and exact_mask.get(a, False):
                            sp.has_prev_val = True
                            sp.prev_val = float(val_map[a])
                        if a.kind == "move":
                            nxt = nxt_cache[a]
                            if a in chase_forfeit_set:
                                sp.is_terminal_move = True
                                sp.terminal_val = -float(WIN_SCORE - nxt.ply)
                                sp.r_pen = 0.0
                                sp.adj_offset = 0.0
                            elif nxt.is_terminal():
                                sp.is_terminal_move = True
                                if nxt.winner == state.turn:
                                    sp.terminal_val = float(WIN_SCORE)
                                elif nxt.winner == -1:
                                    sp.terminal_val = 0.0
                                else:
                                    sp.terminal_val = -float(WIN_SCORE)
                            else:
                                c_blob = child_blob_cache.get(a)
                                if c_blob is None:
                                    c_blob = encode_state_blob(nxt)
                                    child_blob_cache[a] = c_blob
                                sp.child_blob = c_blob
                        specs.append(sp)

                    layer_wm = (
                        min(float(win_margin), 4.5)
                        if (self.time_limit_ms > 0 and d <= 2 and not exact_scores)
                        else float(win_margin)
                    )
                    cpp_res = cs.search_root_parallel(
                        root_blob,
                        specs,
                        int(d),
                        layer_wm,
                        bool(exact_scores),
                        float(corridor_prune_margin),
                        int(eff_threads),
                    )
                    self.engine._sync_cpp_search_stats()
                    if d > start_d and (self.engine.stopped or cs.stopped):
                        aborted = True
                    else:
                        for a, res_item in zip(layer_cands, cpp_res):
                            if not res_item.completed:
                                aborted = True
                                break
                            val = float(res_item.val)
                            is_exact_eval = bool(res_item.exact)
                            r_pen, _ = rep_cache[a]
                            urg_a = urgency_map.get(a, 0.0)
                            layer_vals[a] = val
                            layer_exact[a] = is_exact_eval
                            soft_scale = 0.01 if abs(val) >= WIN_SCORE * 0.5 else 1.0
                            tot_a = (val - r_pen) + soft_scale * (
                                d_pri_scale * (prior_map.get(a, 0.0) + after_val_map.get(a, 0.0)) + urg_a
                            )
                            layer_totals[a] = tot_a
                            if is_exact_eval and tot_a > best_total_so_far:
                                best_total_so_far = tot_a
                        if cs.stopped:
                            aborted = True
                else:
                    multipv_k = 6
                    top_exact_tots: List[float] = []
                    for idx, a in enumerate(layer_cands):
                        if math.isfinite(self.engine.deadline) and time.perf_counter() >= self.engine.deadline:
                            self.engine.stopped = True
                            if cs is not None:
                                cs.stopped = True
                        if self.engine.stopped or (cs is not None and cs.stopped):
                            aborted = True
                            break

                        r_pen, _ = rep_cache[a]
                        urg_a = urgency_map.get(a, 0.0)
                        adj_offset = d_pri_scale * (prior_map.get(a, 0.0) + after_val_map.get(a, 0.0)) + urg_a - r_pen
                        if exact_scores:
                            use_window = (idx >= multipv_k and best_total_so_far > -WIN_SCORE * 0.5)
                            has_kth = len(top_exact_tots) >= multipv_k
                            if use_window and best_total_so_far >= WIN_SCORE * 0.5 and not has_kth:
                                alpha_needed = max(-float(WIN_SCORE), min(float(WIN_SCORE) - 0.5, best_total_so_far + r_pen - 20.0))
                            elif use_window:
                                corridor_floor = best_total_so_far - corridor_prune_margin
                                multipv_floor = (top_exact_tots[multipv_k - 1] - 0.25) if has_kth else (
                                    best_total_so_far - max(corridor_prune_margin, 60.0)
                                )
                                target_tot = min(corridor_floor, multipv_floor)
                                if target_tot >= WIN_SCORE * 0.5:
                                    alpha_needed = max(-float(WIN_SCORE), min(float(WIN_SCORE) - 0.5, target_tot + r_pen - 0.5))
                                else:
                                    alpha_needed = max(-float(WIN_SCORE), min(float(WIN_SCORE) - 1.0, target_tot - adj_offset))
                            else:
                                alpha_needed = -float(WIN_SCORE)
                        else:
                            use_window = (idx > 0 and best_total_so_far > -WIN_SCORE * 0.5)
                            if use_window and best_total_so_far >= WIN_SCORE * 0.5:
                                alpha_needed = max(-float(WIN_SCORE), min(float(WIN_SCORE) - 0.5, best_total_so_far + r_pen - 0.5))
                            elif use_window:
                                alpha_needed = max(-float(WIN_SCORE), min(float(WIN_SCORE) - 1.0, best_total_so_far - adj_offset - win_margin))
                            else:
                                alpha_needed = -float(WIN_SCORE)
                        is_exact_eval = not use_window

                        if a.kind == "move":
                            nxt = nxt_cache[a]
                            r_ch = (
                                bool(getattr(state.cfg, "perpetual_chase_loss", True))
                                and a.to not in state.board
                                and is_strict_chase_action(state, a, nxt)
                            )
                            py_root_path = [(root_zkey, state.turn, r_ch)]
                            if a in chase_forfeit_set:
                                is_exact_eval = True
                                val = -float(WIN_SCORE - nxt.ply)
                                r_pen = 0.0
                            elif nxt.is_terminal():
                                is_exact_eval = True
                                if nxt.winner == state.turn:
                                    val = float(WIN_SCORE)
                                elif nxt.winner == -1:
                                    val = 0.0
                                else:
                                    val = -float(WIN_SCORE)
                            elif use_window and alpha_needed > -WIN_SCORE + 2.0:
                                # PVS 走廊边界零窗口快速截断探测：跌破走廊下界直接淘汰，进入走廊则精确重搜
                                val = -self.engine._negamax(
                                    nxt, d - 1, 1, -alpha_needed - 0.05, -alpha_needed, list(py_root_path)
                                )
                                if val > alpha_needed and not (self.engine.stopped or (cs is not None and cs.stopped)):
                                    val = -self.engine._negamax(
                                        nxt, d - 1, 1, -WIN_SCORE, -alpha_needed, list(py_root_path)
                                    )
                                    is_exact_eval = True
                            else:
                                is_exact_eval = True
                                val = -self.engine._negamax(
                                    nxt, d - 1, 1, -WIN_SCORE, WIN_SCORE, list(py_root_path)
                                )
                        else:
                            val = self.engine._evaluate_chance_flip(
                                state, a, d, 0, alpha_needed, WIN_SCORE, [(root_zkey, state.turn, False)]
                            )
                            is_exact_eval = (not use_window) or (val > alpha_needed)

                        if d > start_d and (self.engine.stopped or (cs is not None and cs.stopped)):
                            aborted = True
                            break
                        layer_vals[a] = val
                        layer_exact[a] = is_exact_eval
                        is_imm_draw = (a.kind == "move" and nxt_cache[a].is_terminal() and nxt_cache[a].winner == -1)
                        soft_scale = 0.0 if is_imm_draw else (0.01 if abs(val) >= WIN_SCORE * 0.5 else 1.0)
                        tot_a = (val - r_pen) + soft_scale * (d_pri_scale * (prior_map.get(a, 0.0) + after_val_map.get(a, 0.0)) + urg_a)
                        layer_totals[a] = tot_a
                        if is_exact_eval:
                            top_exact_tots.append(tot_a)
                            top_exact_tots.sort(reverse=True)
                            if len(top_exact_tots) > multipv_k:
                                del top_exact_tots[multipv_k:]
                            if tot_a > best_total_so_far:
                                best_total_so_far = tot_a

                if not aborted or not val_map:
                    if not aborted and len(layer_cands) < len(ordered_cands):
                        ordered_cands = list(layer_cands)
                        val_map = dict(layer_vals)
                        exact_mask = dict(layer_exact)
                    else:
                        val_map.update(layer_vals)
                        exact_mask.update(layer_exact)
                    self.last_completed_depth = d
                    prev_layer_sec = time.perf_counter() - layer_t0
                    if layer_totals and d < max_d:
                        ordered_cands.sort(key=lambda act: (1 if layer_exact.get(act) else 0, layer_totals.get(act, -math.inf)), reverse=True)
                    # 已搜到明确必胜杀棋（迭代加深首次见杀即最短杀），立即早停省时
                    if not aborted and d >= base_d and best_total_so_far >= WIN_SCORE * 0.5:
                        break
                if aborted:
                    break
        finally:
            self.engine.deadline = math.inf
            self.engine.stopped = False
            if cs is not None:
                cs.set_deadline_ms(0.0)
                cs.clear_root_path()
                cs.stopped = False

        # 第二阶段：仅对经精确验证落入无亏损「安全走廊」内的着法启动带 Contempt 的神经网络长线 MCTS
        strat_mcts_map: Dict[Action, float] = {}
        self.last_mcts_sims = 0
        self._last_mcts_stats = {}
        non_rep_tacs = [
            val_map.get(a, 0.0) - rep_cache[a][0] + (0.0 if abs(val_map.get(a, 0.0)) >= WIN_SCORE * 0.5 else urgency_map.get(a, 0.0))
            for a in ordered_cands
            if (not rep_cache[a][1]) and exact_mask.get(a, True)
        ]
        best_tac: Optional[float] = max(non_rep_tacs) if non_rep_tacs else None
        my_clr = state.my_color()
        my_hidden_cnt = (
            sum(cnt for (clr, _), cnt in state.remaining_types().items() if clr == my_clr)
            if (my_clr is not None and rem_hidden > 0)
            else rem_hidden
        )
        flip_corridor_margin = (
            max(eff_base_corridor, (26.0 if rem_hidden > 12 else 15.5) if is_macro_net else 16.0)
            if (my_hidden_cnt > 0 and s_flip_mass >= 0.18)
            else eff_base_corridor
        )
        from .rules import NEIGHBORS, is_camp

        def _eff_corridor_margin(act: Action) -> float:
            if act.kind != "flip":
                if urgency_map.get(act, 0.0) <= -8.0:
                    mv_pc = state.board.get(act.frm)
                    if mv_pc is None or mv_pc.rank != Rank.ZHA:
                        return self.tactical_corridor_margin
                return eff_base_corridor
            if my_clr is not None:
                for nb in NEIGHBORS[act.frm]:
                    if is_camp(nb):
                        continue
                    pc = state.board.get(nb)
                    if pc is not None and pc.revealed and pc.color == my_clr and pc.rank in (Rank.SI, Rank.JUN, Rank.SHI):
                        return min(eff_base_corridor, 14.0) if is_macro_net else self.tactical_corridor_margin
            return flip_corridor_margin

        if best_tac is not None and need_corridor:
            if abs(best_tac) < WIN_SCORE * 0.5:
                safe_corridor = {
                    a for a in ordered_cands
                    if (not rep_cache[a][1])
                    and exact_mask.get(a, True)
                    and (val_map.get(a, 0.0) - rep_cache[a][0] + urgency_map.get(a, 0.0)) >= (
                        best_tac - _eff_corridor_margin(a)
                    )
                }
                # 若走廊内存在正常非亏本自爆着法，剔除主动拿炸弹撞小子的着法进入 MCTS 战略重排
                non_bomb_waste = safe_corridor - bad_bomb_set
                if non_bomb_waste:
                    safe_corridor = non_bomb_waste
                if len(safe_corridor) >= 2:
                    if self.strategic_sims > 0:
                        mcts_dl = (overall_deadline - 0.015) if overall_deadline is not None else None
                        strat_mcts_map = self._run_strategic_corridor_mcts(
                            state, safe_corridor, history_counts, avoid, mcts_dl, self.strategic_sims,
                            contempt_override=mcts_contempt,
                        )
                    elif overall_deadline is not None:
                        rem_s = (overall_deadline - 0.015) - time.perf_counter()
                        if rem_s >= 0.035:
                            cap_sims = 800 if str(self.device).startswith("cuda") else 240
                            strat_mcts_map = self._run_strategic_corridor_mcts(
                                state, safe_corridor, history_counts, avoid,
                                overall_deadline - 0.015, cap_sims,
                                contempt_override=mcts_contempt,
                            )

        # 按最终完成搜索深度同步衰减 0/1-ply 裸网先验与后继估值幅度（保持内部比例不变，杜绝深算 d>=5 时翻转深搜战术结论）
        final_pri_scale = _depth_prior_scale(self.last_completed_depth)
        if self.last_mcts_sims == 0 and self.last_completed_depth >= 4 and not is_inferior_root and rem_hidden <= 12:
            final_pri_scale *= 0.72
        if final_pri_scale != 1.0:
            prior_map = {k: v * final_pri_scale for k, v in prior_map.items()}
            after_val_map = {k: v * final_pri_scale for k, v in after_val_map.items()}
        if is_macro_net:
            for act_k, urg_v in urgency_map.items():
                if urg_v <= -8.0 and act_k.kind == "move":
                    mv_pc = state.board.get(act_k.frm)
                    if mv_pc is None or mv_pc.rank != Rank.ZHA:
                        if prior_map.get(act_k, 0.0) > -6.0:
                            prior_map[act_k] = min(prior_map.get(act_k, 0.0), -4.5)

        best_exact_tac = max(non_rep_tacs) if non_rep_tacs else None

        # V7 战术防恶手护盾门控下的胜和相变加成：纯明残局与限步判和边缘尊重 C++ 精确深搜，绝不允许 1-ply 相变翻转精确战术
        shielded_cliff_map: Dict[Action, float] = {}
        if raw_cliff_map:
            if rem_hidden == 0 and mobile_cnt_all <= 6:
                cliff_scale = 0.0
            elif rem_hidden == 0:
                cliff_scale = 0.30 * final_pri_scale
            else:
                cliff_scale = final_pri_scale
            tac_shield_tol = 12.0 if (rem_hidden <= 6 and not is_inferior_root) else (
                22.0 if is_inferior_root else 16.0
            )
            if cliff_scale > 0.0:
                for a, cv in raw_cliff_map.items():
                    if a in chase_forfeit_set:
                        continue
                    if near_clock_draw and abs(val_map.get(a, 0.0)) < 1e-6:
                        continue
                    if cv > 0.0:
                        if a in bad_bomb_set:
                            continue
                        tac_adj_a = val_map.get(a, 0.0) - rep_cache[a][0] + urgency_map.get(a, 0.0)
                        if best_exact_tac is not None and tac_adj_a < best_exact_tac - tac_shield_tol:
                            continue
                    shielded_cliff_map[a] = cv * cliff_scale

        # 先结算全部经全窗口精确验证 (exact == True) 候选的综合总分，确定零窗口 fail-low 候选的严格上界天花板
        exact_non_rep_totals: List[float] = []
        for a in ordered_cands:
            if not exact_mask.get(a, True):
                continue
            val = val_map.get(a, 0.0)
            r_pen, rep_hit = rep_cache[a]
            is_imm_draw = (a.kind == "move" and nxt_cache[a].is_terminal() and nxt_cache[a].winner == -1)
            soft_scale = 0.02 if is_imm_draw else (0.01 if abs(val) >= WIN_SCORE * 0.5 else 1.0)
            tot_ex = (
                val - r_pen
                + soft_scale * (
                    urgency_map.get(a, 0.0)
                    + prior_map.get(a, 0.0)
                    + after_val_map.get(a, 0.0)
                    + shielded_cliff_map.get(a, 0.0)
                    + strat_mcts_map.get(a, 0.0)
                )
            )
            if not rep_hit:
                exact_non_rep_totals.append(tot_ex)
        exact_non_rep_totals.sort(reverse=True)
        kth_exact_ref: Optional[float] = (
            exact_non_rep_totals[min(5, len(exact_non_rep_totals) - 1)]
            if exact_non_rep_totals else None
        )

        scored: List[Tuple[Action, float]] = []
        non_terminal_scores: List[float] = []
        clamped_tac_map: Dict[Action, float] = {}
        for a in ordered_cands:
            val = val_map.get(a, 0.0)
            r_pen, rep_hit = rep_cache[a]
            is_exact_a = bool(exact_mask.get(a, True))
            if best_exact_tac is not None and not is_exact_a:
                val = min(val, best_exact_tac + r_pen - eff_base_corridor - 0.5)
            clamped_tac_map[a] = val - r_pen
            # 强制杀棋/必败区间 (|val| >= WIN_SCORE*0.5) 内每 1.0 分代表快 1 步杀棋 (WIN_SCORE - ply)，
            # 一步即达规则终局和棋（is_imm_draw）时所有达成终局和棋着法客观终局等价，仅保留极微弱入营/先验平局打破
            is_imm_draw = (a.kind == "move" and nxt_cache[a].is_terminal() and nxt_cache[a].winner == -1)
            soft_scale = 0.02 if is_imm_draw else (0.01 if abs(val) >= WIN_SCORE * 0.5 else 1.0)
            total = (
                val - r_pen
                + soft_scale * (
                    urgency_map.get(a, 0.0)
                    + prior_map.get(a, 0.0)
                    + after_val_map.get(a, 0.0)
                    + shielded_cliff_map.get(a, 0.0)
                    + strat_mcts_map.get(a, 0.0)
                )
            )
            if not is_exact_a and kth_exact_ref is not None:
                # 零窗口 fail-low 候选仅证明其真实分低于零窗口下界，绝不能因 fail-hard 截断上界而倒挂排在
                # 任何前 6 主变精确候选之上，同时保留网络先验斜率打破平局（消除多劣着同为 +302 的伪并列）
                cap_tot = (kth_exact_ref - 0.75) + 0.25 * prior_map.get(a, 0.0)
                if total > cap_tot:
                    excess = total - cap_tot
                    total = cap_tot
                    clamped_tac_map[a] = clamped_tac_map[a] - excess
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
        priced_sorted_cands = [a for a, _ in scored if a in priced]
        self._last_corridor_ctx = {
            "pkey": position_key(state),
            "ply": int(state.ply),
            "policy_probs": dict(policy_probs),
            "prior_map": dict(prior_map),
            "after_val_map": dict(after_val_map),
            "cliff_map": dict(shielded_cliff_map),
            "urgency_map": dict(urgency_map),
            "clamped_tac_map": dict(clamped_tac_map),
            "exact_mask": dict(exact_mask),
            "kth_exact_ref": kth_exact_ref,
            "ordered_cands": priced_sorted_cands,
            "safe_corridor": (
                {
                    a for a in ordered_cands
                    if (not rep_cache[a][1])
                    and exact_mask.get(a, True)
                    and best_exact_tac is not None
                    and abs(best_exact_tac) < WIN_SCORE * 0.5
                    and (val_map.get(a, 0.0) - rep_cache[a][0] + urgency_map.get(a, 0.0)) >= (
                        best_tac - _eff_corridor_margin(a)
                    )
                } - bad_bomb_set
            ) if non_rep_tacs else set(),
        }
        self.last_analysis = self._build_candidate_telemetry(
            scored[:6], policy_probs, clamped_tac_map, exact_mask
        )
        return scored

    def ponder_mcts_slice(
        self,
        state: GameState,
        sims_slice: int = 160,
        history_counts: Optional[dict] = None,
        avoid: Optional[Set] = None,
    ) -> Optional[List[dict]]:
        """在玩家思考空闲期增量扩展 MCTS 机会树（每次 sims_slice 模拟，decay=1.0 无损累加），
        并将全部 1~2 层走子与翻牌结果后继子树实时推入 `tree_bank` 供玩家落子后 AI 瞬间继承。
        """
        if state.is_terminal():
            return None
        ctx = self._last_corridor_ctx
        true_safe_corridor: Set[Action] = set()
        if ctx is not None and ctx.get("ply") == int(state.ply) and ctx.get("pkey") == position_key(state):
            true_safe_corridor = set(ctx.get("safe_corridor") or ())
            corridor = set(true_safe_corridor)
            if len(corridor) < 2:
                corridor = set(ctx.get("ordered_cands", [])[:6])
        else:
            acts = state.legal_actions()
            if len(acts) < 2:
                return None
            corridor = set(acts[:12])

        if len(corridor) < 2:
            return None

        strat_mcts_map = self._run_strategic_corridor_mcts(
            state, corridor, history_counts, avoid,
            deadline=None, max_sims=max(16, int(sims_slice)),
            reuse_decay=1.0,
        )
        if ctx is None or ctx.get("ply") != int(state.ply) or ctx.get("pkey") != position_key(state):
            return None

        clamped_tac_map = ctx["clamped_tac_map"]
        prior_map = ctx["prior_map"]
        after_val_map = ctx["after_val_map"]
        cliff_map = ctx.get("cliff_map") or {}
        urg_map = ctx.get("urgency_map") or {}
        policy_probs = ctx["policy_probs"]
        exact_mask = ctx["exact_mask"]
        use_strat_bonus = len(true_safe_corridor) >= 2
        exact_pond_tots: List[float] = []
        raw_pond_tots: Dict[Action, float] = {}
        for a in ctx["ordered_cands"]:
            tac_v = clamped_tac_map.get(a, 0.0)
            soft_scale = 0.01 if abs(tac_v) >= WIN_SCORE * 0.5 else 1.0
            mcts_b = strat_mcts_map.get(a, 0.0) if (use_strat_bonus and a in true_safe_corridor) else 0.0
            tot = tac_v + soft_scale * (
                urg_map.get(a, 0.0)
                + prior_map.get(a, 0.0)
                + after_val_map.get(a, 0.0)
                + cliff_map.get(a, 0.0)
                + mcts_b
            )
            raw_pond_tots[a] = tot
            if exact_mask.get(a, True):
                exact_pond_tots.append(tot)
        exact_pond_tots.sort(reverse=True)
        pond_kth_ref = (
            exact_pond_tots[min(5, len(exact_pond_tots) - 1)]
            if exact_pond_tots else ctx.get("kth_exact_ref")
        )
        rescored: List[Tuple[Action, float]] = []
        for a in ctx["ordered_cands"]:
            tot = raw_pond_tots[a]
            if not exact_mask.get(a, True) and pond_kth_ref is not None:
                tot = min(tot, (pond_kth_ref - 0.75) + 0.25 * prior_map.get(a, 0.0))
            rescored.append((a, tot))
        rescored.sort(key=lambda t: t[1], reverse=True)
        self.last_analysis = self._build_candidate_telemetry(
            rescored[:6], policy_probs, clamped_tac_map, exact_mask
        )
        return self.last_analysis

    def _build_candidate_telemetry(
        self,
        top_scored: List[Tuple[Action, float]],
        policy_probs: Dict[Action, float],
        tac_map: Dict[Action, float],
        exact_mask: Dict[Action, bool],
    ) -> List[dict]:
        """组装 KataGo 风格候选走法遥测列表（以根节点校准 WDL 为 #1 锚点并按搜索分差单调映射）。"""
        if not top_scored:
            return []
        best_tot = float(top_scored[0][1])
        rw, rd, rl = self.last_root_wdl
        out: List[dict] = []
        for idx, (act, tot) in enumerate(top_scored):
            tot_f = float(tot)
            tac_f = float(tac_map.get(act, tot_f))
            is_ex = bool(exact_mask.get(act, False))
            vis, v_share, _ = self._last_mcts_stats.get(act, (0, 0.0, 0.0))
            if tot_f >= WIN_SCORE * 0.5:
                w_pct, d_pct, l_pct = 99.9, 0.0, 0.1
            elif tot_f <= -WIN_SCORE * 0.5:
                w_pct, d_pct, l_pct = 0.1, 0.0, 99.9
            else:
                # 统一以根盘面校准 WDL (rw, rd, rl) 为 #1 最优着法锚点，按相对最优着法的综合搜索分差
                # 单调衰减胜率，彻底消除 1-ply 静态后继态未结算悬子与先后手节奏导致的劣着胜率倒挂。
                delta = max(-300.0, min(0.0, tot_f - best_tot))
                shift = delta / 42.0
                w_base = max(1e-4, float(rw))
                d_base = max(1e-4, float(rd))
                l_base = max(1e-4, float(rl), min(0.03, -delta / 1800.0))
                w_raw = w_base * math.exp(0.65 * shift)
                l_raw = l_base * math.exp(-0.65 * shift)
                d_raw = d_base
                z = w_raw + d_raw + l_raw
                w_pct = 100.0 * w_raw / z
                d_pct = 100.0 * d_raw / z
                l_pct = 100.0 * l_raw / z
            out.append({
                "rank": idx + 1,
                "action": act,
                "score": round(tot_f, 2),
                "tac_score": round(tac_f, 2),
                "exact": is_ex,
                "prior": round(float(policy_probs.get(act, 0.0)), 4),
                "visits": int(vis),
                "visit_share": round(float(v_share), 3),
                "win_pct": round(w_pct, 1),
                "draw_pct": round(d_pct, 1),
                "loss_pct": round(l_pct, 1),
            })
        return out
