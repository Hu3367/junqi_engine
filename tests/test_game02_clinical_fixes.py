"""P1 + P4 实战复盘临床修复专项回归测试（源自 game_20261125_2021_02_p4hybrid_vs_expert.json 复盘缺陷）。

覆盖五项根治修复及其 Python / C++ 逐位等价契约：
  1. 中盘搜索提速（QSearch 避险前两层门控 + 机会节点分层 QSearch/Top-8 Star1 + 混合引擎 d>=3 翻棋收敛），
     380ms 实战预算下稳定穿透 d=3，根除 d=1/d=2 视界塌陷；
  2. 消除“守营强迫症”与“三营围一连长叠刷 attack_camp/camp_siege 养肥不吃”反噬（按目标去重 + 适度行营权重）；
  3. 明炸弹活性威慑溢价与营外司/军暴露惩罚（驱动冗余工兵/小子果断拆弹护主，且绝不诱导己方炸弹乱撞小子）；
  4. Expert 根节点补齐 `compute_root_urgency_adjustment` + 中盘弱子无目的逛街惩罚 + 残局无推进营间空窜守卫；
  5. 敌旗暴露后（暗子<=24）提前按 0.60 权重激活工兵排雷与破阵引导。
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path

from junqi.ai import default_play_model_path
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, eval_expert_auto, make_cpp_weights
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.replay_manager import ReplayManager
from junqi.rules import Rank
from junqi.search import (
    ExpertSearchEngine,
    compute_root_urgency_adjustment,
    idle_camp_shuttle_penalty,
    is_idle_camp_shuttle,
)
from junqi.state import Action, GameState, Piece

GAME02_PATH = Path("games/game_20261125_2021_02_p4hybrid_vs_expert.json")


class TestGame02ClinicalFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert GAME02_PATH.exists(), f"缺少复盘基线文件: {GAME02_PATH}"
        cls.sess = ReplayManager.load_game(str(GAME02_PATH))

    def test_per_victim_siege_and_attack_dedup_rewards_capturing_surrounded_lian(self):
        """三营围攻同一枚敌连长时，不得叠算 3×(attack_camp+camp_siege) 导致吃掉连长反而扣分。"""
        st = self.sess.steps[28].state_before
        eat_act = Action("move", (2, 1), (2, 2))
        nxt = st.apply(eat_act)
        v_before = evaluate_expert(st, 0)
        v_after = evaluate_expert(nxt, 0)
        self.assertGreater(
            v_after, v_before,
            f"吃掉被三营包围的自由蓝连长静态分应净增而非倒扣: before={v_before:.2f}, after={v_after:.2f}",
        )

    def test_ply28_and_ply46_hybrid_reaches_d3_and_captures_lian(self):
        """Ply 28 & Ply 46：p4_hybrid 在 380ms 预算下必须穿透 d=3 并直接吃掉 (2,2) 蓝连长。"""
        hyb = HybridDecisionEngine(
            model_path=default_play_model_path(),
            tactical_depth=3,
            time_limit_ms=380,
            strategic_sims=64,
            seed=42,
        )
        for ply in (28, 46):
            st = self.sess.steps[ply].state_before
            hyb.reset()
            act = hyb.select_action(st)
            self.assertGreaterEqual(hyb.last_completed_depth, 3, f"Ply {ply} 未穿透 d=3")
            self.assertEqual(act.kind, "move", f"Ply {ply} 应果断吃蓝连长而非翻棋，实选={act}")
            self.assertEqual(act.to, (2, 2), f"Ply {ply} 应吃掉 (2,2) 蓝连长，实选={act}")

    def test_ply33_and_ply39_expert_reaches_d3_without_blunder_or_wandering(self):
        """Ply 33 & Ply 39：Expert 在 380ms 预算下稳定穿透 d=3，不送蓝旅长，不让蓝连长弃营逛街。"""
        # Ply 33: 严禁蓝旅长 (5,2)->(5,1) 吃连长白送红军长
        st33 = self.sess.steps[33].state_before
        eng33 = ExpertSearchEngine(seed=42)
        act33, _sc33, stats33 = eng33.search(st33, max_depth=3, time_limit_ms=380)
        self.assertEqual(stats33.max_depth, 3, "Ply 33 应在 380ms 内完成 d=3")
        self.assertNotEqual(
            act33, Action("move", (5, 2), (5, 1)),
            f"Ply 33 严禁再用蓝旅长吃 (5,1) 白送红军长，实选={act33}",
        )

        # Ply 39: 严禁蓝连长 (4,1) 无故弃营走到红营长嘴边逛街
        st39 = self.sess.steps[39].state_before
        self.assertLess(
            compute_root_urgency_adjustment(st39, Action("move", (4, 1), (3, 1))), 0.0
        )
        eng39 = ExpertSearchEngine(seed=42)
        act39, _sc39, stats39 = eng39.search(st39, max_depth=3, time_limit_ms=380)
        self.assertEqual(stats39.max_depth, 3, "Ply 39 应在 380ms 内完成 d=3")
        self.assertFalse(
            act39.kind == "move" and act39.frm == (4, 1),
            f"Ply 39 严禁蓝连长 (4,1) 无故出营逛街，实选={act39}",
        )

    def test_ply50_and_ply64_proactively_clear_exposed_enemy_bomb(self):
        """Ply 50 & Ply 64：面对裸露蓝炸弹威胁红军长，Expert 在 380ms 内穿透 d=3 并果断用子拆弹。"""
        # Ply 50: 裸露蓝炸弹在 (6,3)，红旅 (6,4) 自身正受蓝师威胁，顺势 (6,4)->(6,3) 拆弹大赚
        st50 = self.sess.steps[50].state_before
        eng50 = ExpertSearchEngine(seed=42)
        act50, _sc50, stats50 = eng50.search(st50, max_depth=3, time_limit_ms=380)
        self.assertEqual(stats50.max_depth, 3, "Ply 50 应在 380ms 内完成 d=3")
        self.assertEqual(act50.kind, "move")
        self.assertEqual(act50.to, (6, 3), f"Ply 50 应主动拆掉 (6,3) 明炸弹，实选={act50}")

        # Ply 64: 蓝炸弹 (6,4) 直瞄红军长 (4,4)，红工兵 (7,3)->(6,4) 必须果断碰死蓝炸弹救军长
        st64 = self.sess.steps[64].state_before
        eng64 = ExpertSearchEngine(seed=42)
        act64, _sc64, stats64 = eng64.search(st64, max_depth=3, time_limit_ms=380)
        self.assertEqual(stats64.max_depth, 3, "Ply 64 应在 380ms 内完成 d=3")
        self.assertEqual(
            act64, Action("move", (7, 3), (6, 4)),
            f"Ply 64 必须用冗余红工兵 (7,3)->(6,4) 碰死蓝炸弹救军长，实选={act64}",
        )

    def test_endgame_idle_camp_shuttle_blocks_backward_bounce_allows_advance(self):
        """纯明残局：允许向敌阵推进的跨营调运，但拦截原地后撤/横跳空窜（如 Ply 234 (7,1)->(8,2)）。"""
        st234 = self.sess.steps[234].state_before
        back_shuttle = Action("move", (7, 1), (8, 2))
        self.assertTrue(is_idle_camp_shuttle(st234, back_shuttle))
        self.assertGreater(idle_camp_shuttle_penalty(st234, back_shuttle), 0.0)

        # 前进跨营（向敌子/敌旗靠近）放行
        st232 = self.sess.steps[232].state_before
        fwd_move = Action("move", (8, 2), (7, 1))
        self.assertFalse(is_idle_camp_shuttle(st232, fwd_move))

    def test_early_sapper_breakthrough_and_cpp_bit_exact_parity(self):
        """敌旗暴露且暗子<=24 时，工兵贴近敌雷/敌旗估值严格升高，且 Python/C++ 双端逐位一致 (< 1e-11)。"""
        cfg = RuleConfig()
        base_board = {
            (0, 3): Piece("b", Rank.QI, True),
            (1, 3): Piece("b", Rank.LEI, True),
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (5, 0): Piece("r", Rank.PAI, False),
            (5, 4): Piece("b", Rank.PAI, False),
            (4, 4): Piece("r", Rank.JUN, True),
            (6, 4): Piece("b", Rank.ZHA, True),
        }
        b_far = dict(base_board)
        b_far[(9, 3)] = Piece("r", Rank.GONG, True)
        b_near = dict(base_board)
        b_near[(2, 3)] = Piece("r", Rank.GONG, True)  # 注意 (9,3) 与 (2,3) 同为边营，消除行营差异

        st_far = GameState(board=b_far, seat_color={0: "r", 1: "b"}, turn=0, first_flip_done=True, ply=60, cfg=cfg)
        st_near = GameState(board=b_near, seat_color={0: "r", 1: "b"}, turn=0, first_flip_done=True, ply=60, cfg=cfg)

        v_far = evaluate_expert(st_far, 0)
        v_near = evaluate_expert(st_near, 0)
        self.assertGreater(
            v_near, v_far + 1.5,
            f"敌旗已暴露（暗子<=24）时工兵抵近敌雷/敌旗估值应提升: near={v_near:.2f} vs far={v_far:.2f}",
        )

        if HAS_CPP_CORE:
            cw = make_cpp_weights(EvalWeights())
            for ply in (28, 33, 39, 46, 50, 64, 234):
                st = self.sess.steps[ply].state_before
                for seat in (0, 1):
                    py_v = evaluate_expert(st, seat)
                    cpp_v = eval_expert_auto(st, seat, None, False, cpp_w=cw)
                    self.assertLessEqual(
                        abs(py_v - cpp_v), 1e-11,
                        f"Ply {ply} seat={seat} Python/C++ 估值不一致: py={py_v} vs cpp={cpp_v}",
                    )
            for st in (st_far, st_near):
                py_v = evaluate_expert(st, 0)
                cpp_v = eval_expert_auto(st, 0, None, False, cpp_w=cw)
                self.assertLessEqual(abs(py_v - cpp_v), 1e-11)

    def test_lock_ctrl_no_anti_flip_drop_and_empty_camp_star1_unbiased(self):
        """两处客观 Bug 回归守卫：
        1. 边营支点周围零漏口暗格翻出己方作战子时，不再因 lock_hidden 减 1 倒扣；
        2. 紧邻空营的翻棋在 ply_depth=0, d=3 不被长尾 d-2=1 截断造成偶数层单边送营偏差，且 Python/C++ 逐位一致。
        """
        from junqi.state import deal
        import random

        cfg = RuleConfig()
        st = deal(random.Random(2026112502), cfg)
        st = st.apply(Action("flip", (10, 2)))  # 红团
        st = st.apply(Action("flip", (7, 2)))   # 红工
        st = st.apply(Action("move", (10, 2), (9, 3)))  # 红团进右下角营，中营 (8,2) 仍空
        # 比较 (9,4) 为暗子 vs 翻出己方红排长（均零漏口）：翻出己方后静态估值必须严格上升而非倒扣
        b_rev = dict(st.board)
        b_rev[(9, 4)] = Piece("r", Rank.PAI, True)
        st_rev = GameState(
            board=b_rev, dead=st.dead, seat_color=dict(st.seat_color),
            turn=st.turn, first_flip_done=True, ply=st.ply, cfg=cfg,
        )
        v_hid = evaluate_expert(st, 0)
        v_rev = evaluate_expert(st_rev, 0)
        # (9,4) 三面被围 moves==0(-4.0)，翻出己方排长：+6.0(tempo)+0.6(adj)+0.5(rail)-4.0(trapped)=+3.10；
        # 修复前因 lock_hidden 减 1 额外倒扣 -1.0，净增只有 +2.10。
        self.assertAlmostEqual(
            v_rev - v_hid, 3.10, places=6,
            msg=f"边营零漏口翻出己方作战子不应被 lock_hidden 倒扣 -1.0: hid={v_hid:.2f}, rev={v_rev:.2f}",
        )
        if HAS_CPP_CORE:
            cw = make_cpp_weights(EvalWeights())
            self.assertLessEqual(abs(v_hid - eval_expert_auto(st, 0, None, False, cpp_w=cw)), 1e-11)
            self.assertLessEqual(abs(v_rev - eval_expert_auto(st_rev, 0, None, False, cpp_w=cw)), 1e-11)

            # 紧邻空营翻棋 (2,2) 在 ply_depth=0, d=3 下 Python 与 C++ 逐位一致且无 -6 分截断误差
            flip_emp = Action("flip", (2, 2))
            py_eng = ExpertSearchEngine(
                use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False, seed=42
            )
            cpp_eng = ExpertSearchEngine(
                use_cpp_eval=True, use_cpp_qsearch=True, use_cpp_search=True, seed=42
            )
            v_py = py_eng._evaluate_chance_flip(st, flip_emp, 3, 0, -1e6, 1e6, set())
            v_cpp = cpp_eng._evaluate_chance_flip(st, flip_emp, 3, 0, -1e6, 1e6, set())
            self.assertLessEqual(abs(v_py - v_cpp), 1e-9, f"空营旁翻棋双端不一致: py={v_py} vs cpp={v_cpp}")


if __name__ == "__main__":
    unittest.main()
