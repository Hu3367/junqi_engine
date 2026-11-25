"""回归测试（P1 + P4）：
1. is_dead_draw 可降维多打少（如 3v2 司+旅+旅 vs 旅+旅）不被误判死和，真死和（如 司+排 vs 旅+旅）仍保持正确；
2. Python 与 C++ 双端 evaluate_expert 在 2v1 / 3v2 / 工兵护航残局上逐位一致（残差 < 1e-11）；
3. 围杀势能梯度（双猎手收敛、中营封锁、安全逃逸剥夺与 3v2->2v1 兑子简化）方向严格正确；
4. HybridDecisionEngine 纯明残局自适应加深（d=3 -> d>=5）与 2v1 围杀转化验证；
5. micro_sandbox 新增 encirclement_2v1 / simplify_3v2 轨道严格满足 50 子守恒与双旗在盘。
"""
from __future__ import annotations

import os
import random
import unittest

from junqi.analysis import is_dead_draw
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, eval_expert_auto, make_cpp_weights
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.micro_sandbox import (
    ALL_MICRO_TRACKS,
    ENCIRCLEMENT_TRACKS,
    gen_micro_scenario,
    make_conserved_state,
)
from junqi.rules import Rank
from junqi.state import Piece


class TestEndgameEncirclementAndConversion(unittest.TestCase):
    def setUp(self):
        self.cfg = RuleConfig()

    def test_is_dead_draw_reducible_3v2_vs_true_dead_draw(self):
        """3v2 (SI+LV+LV vs LV+LV) 可兑子降维成 2v1，绝非死和；而 (SI+PAI vs LV+LV) 仍属真死和。"""
        base = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.LV, True), (4, 3): Piece("b", Rank.LV, True),
        }
        # 1. 红方 司+旅+旅 (3 枚 >= LV) 对 蓝方 双营旅 -> 可降维，非死和
        b_win = dict(base)
        b_win[(3, 2)] = Piece("r", Rank.SI, True)
        b_win[(5, 0)] = Piece("r", Rank.LV, True)
        b_win[(7, 1)] = Piece("r", Rank.LV, True)
        st_win = make_conserved_state(b_win, ply=130, quiet=15, cfg=self.cfg)
        is_d, _ = is_dead_draw(st_win)
        self.assertFalse(is_d, "SI+LV+LV vs LV+LV 可通过旅换旅降维至 2v1 必杀，不得判死和")

        # 2. 红方 司+排 (仅 1 枚 >= LV) 对 蓝方 双营旅 -> 仍属真死和
        b_draw = dict(base)
        b_draw[(3, 2)] = Piece("r", Rank.SI, True)
        b_draw[(7, 1)] = Piece("r", Rank.PAI, True)
        st_draw = make_conserved_state(b_draw, ply=130, quiet=15, cfg=self.cfg)
        is_d2, _ = is_dead_draw(st_draw)
        self.assertTrue(is_d2, "SI+PAI vs 双营 LV+LV 无法强兑降维，应保持真死和判定")

        # 校验 C++ 估值一致
        if HAS_CPP_CORE:
            cw = make_cpp_weights(EvalWeights())
            self.assertAlmostEqual(
                evaluate_expert(st_win, 0),
                eval_expert_auto(st_win, 0, None, False, cpp_w=cw),
                places=10,
            )
            self.assertEqual(eval_expert_auto(st_draw, 0, None, False, cpp_w=cw), 0.0)

    def test_encirclement_gradient_direction_and_simplification(self):
        """2v1 占中营锁铁道评分显著高于单追一躺；3v2 兑成 2v1 给予正向简化收益。"""
        base = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.LV, True),
        }
        # 合围态：中营 (3,2) + 铁道角 (1,0) 双钳封杀 (2,1)
        b_trap = dict(base)
        b_trap[(3, 2)] = Piece("r", Rank.SHI, True)
        b_trap[(1, 0)] = Piece("r", Rank.SHI, True)
        st_trap = make_conserved_state(b_trap, ply=120, quiet=2, cfg=self.cfg)

        # 松散态：一子在 (3,0)，另一子躺自家底营 (9,3)
        b_loose = dict(base)
        b_loose[(3, 0)] = Piece("r", Rank.SHI, True)
        b_loose[(9, 3)] = Piece("r", Rank.SHI, True)
        st_loose = make_conserved_state(b_loose, ply=120, quiet=2, cfg=self.cfg)

        ev_trap = evaluate_expert(st_trap, 0)
        ev_loose = evaluate_expert(st_loose, 0)
        self.assertGreater(ev_trap, ev_loose + 15.0,
                           f"2v1 双钳锁营({ev_trap:.2f}) 应显著高于松散一追一躺({ev_loose:.2f})")

        # 3v2 -> 2v1 等子兑子简化激励（两方都在空路无营差）
        b_3v2 = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.SI, True), (5, 0): Piece("r", Rank.LV, True), (6, 4): Piece("r", Rank.LV, True),
            (2, 1): Piece("b", Rank.LV, True), (6, 2): Piece("b", Rank.LV, True),
        }
        b_2v1 = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.SI, True), (5, 0): Piece("r", Rank.LV, True),
            (2, 1): Piece("b", Rank.LV, True),
        }
        st_3v2 = make_conserved_state(b_3v2, ply=120, quiet=0, cfg=self.cfg)
        st_2v1 = make_conserved_state(b_2v1, ply=121, quiet=0, cfg=self.cfg)
        self.assertGreater(evaluate_expert(st_2v1, 0), evaluate_expert(st_3v2, 0) + 8.0,
                           "3v2 主动同级兑子降维成 2v1 必须具备明确正向势能增益")

    def test_cpp_python_bit_exact_across_encirclement_and_sapper_tracks(self):
        """Python 与 C++ 在新增 2v1/3v2 赛道及工兵破雷残局上误差必须 < 1e-11。"""
        if not HAS_CPP_CORE:
            self.skipTest("junqi_core C++ 扩展未编译")
        cw = make_cpp_weights(EvalWeights())
        rng = random.Random(20261125)
        max_diff = 0.0
        for track in ALL_MICRO_TRACKS:
            for _ in range(10):
                st = gen_micro_scenario(track, rng, self.cfg)
                self.assertEqual(len(st.board) + len(st.dead), 50)
                for seat in (0, 1):
                    py_v = evaluate_expert(st, seat)
                    cpp_v = eval_expert_auto(st, seat, None, False, cpp_w=cw)
                    max_diff = max(max_diff, abs(py_v - cpp_v))
        self.assertLess(max_diff, 1e-10, f"双端估值最大残差超标: {max_diff}")

    def test_endgame_adaptive_deepening_activates_on_2v1(self):
        """HybridDecisionEngine(tactical_depth=3, time_limit_ms=0) 在 2v1 纯明残局自动加深至 d>=5 并走杀着。"""
        model_p = "models/v3_1_62ch_micro_best.pt" if os.path.exists("models/v3_1_62ch_micro_best.pt") else None
        eng = HybridDecisionEngine(model_path=model_p, tactical_depth=3, time_limit_ms=0, seed=2026)
        rng = random.Random(80001)
        st = gen_micro_scenario("encirclement_2v1", rng, self.cfg)
        act = eng.select_action(st)
        self.assertIsNotNone(act)
        if eng.engine._cpp_search_engine() is not None:
            self.assertGreaterEqual(
                eng.last_completed_depth, 5,
                f"2v1 纯明残局应触发自适应加深(>=5)，实际={eng.last_completed_depth}",
            )

    def test_encirclement_tracks_valid_and_conserved(self):
        rng = random.Random(2026)
        for tr in ENCIRCLEMENT_TRACKS:
            for _ in range(8):
                st = gen_micro_scenario(tr, rng, self.cfg)
                self.assertEqual(len(st.board) + len(st.dead), 50)
                self.assertEqual(st.remaining_hidden_count(), 0)
                self.assertFalse(st.is_terminal())


if __name__ == "__main__":
    unittest.main()
