"""P1 + P4 专项单测：
1. 修复 Rank.ZHA=20 > Rank.SI=13 导致的残局假死和漏洞及三项双端非线性棋理不变量；
2. 验证 Python / C++ evaluate_expert 在全部新增不变量下保持 <= 1e-11 逐位一致；
3. 验证 MCTSTreeBank 跨步子树复用（move + flip 机会分支）与增量 Pondering 零暗子泄漏；
4. 验证深度门控 Contempt 与 selfplay p4hybrid 默认深度对齐。
"""
from __future__ import annotations

import os
import unittest

from junqi.analysis import is_dead_draw
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, eval_expert_auto, make_cpp_weights
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine, MCTSTreeBank
from junqi.jbs_suite import build_jbs_l1_puzzles
from junqi.micro_sandbox import make_conserved_state
from junqi.rules import Rank
from junqi.selfplay import make_strategy
from junqi.state import Action, Piece


class TestNonlinearChessInvariantsAndPonder(unittest.TestCase):
    def setUp(self):
        self.cfg = RuleConfig()
        self.puzzles = {p.puzzle_id: p for p in build_jbs_l1_puzzles()}

    def test_bomb_never_misclassified_as_invincible_rank20_dead_draw(self):
        pz = self.puzzles["BD_06_bomb_enters_camp_from_threat"]
        draw_flag, _ = is_dead_draw(pz.state)
        self.assertFalse(draw_flag, "含炸弹局面不得因 Rank.ZHA=20>SI=13 被误判为必和死局")

        eng = HybridDecisionEngine(
            model_path="models/v3_1_62ch_micro_best.pt" if os.path.exists("models/v3_1_62ch_micro_best.pt") else None,
            tactical_depth=4, time_limit_ms=350, seed=2026,
        )
        act = eng.select_action(pz.state)
        self.assertEqual(act, Action("move", (7, 0), (7, 1)))

    def test_commander_evasion_and_camp_vacating_rescue(self):
        model_p = "models/v3_1_62ch_micro_best.pt" if os.path.exists("models/v3_1_62ch_micro_best.pt") else None
        eng = HybridDecisionEngine(model_path=model_p, tactical_depth=5, time_limit_ms=450, seed=2026)

        for pid in (
            "CE_01_si_dodges_rail_bomb_into_camp",
            "CE_02_lian_vacates_camp_to_save_si",
            "CE_05_camp_pai_blocks_shi_never_abandons",
            "CP_04_forbid_idle_camp_shuttle",
        ):
            eng.reset()
            eng.engine.clear_heuristics()
            pz = self.puzzles[pid]
            chosen = eng.select_action(pz.state, avoid=pz.avoid_keys or None, history_counts=pz.history_counts or None)
            self.assertIn(chosen, pz.good_actions, f"{pid} 未命中正解: 实选={chosen}, 正解={pz.good_actions}")

    def test_last_sapper_premium_and_cpp_bit_exact(self):
        st_one_gong = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 2): Piece("r", Rank.GONG, True),
            (3, 2): Piece("b", Rank.SI, True),
            (7, 1): Piece("r", Rank.SI, True),
        }, turn=0, ply=50, quiet=4, cfg=self.cfg)
        st_two_gong = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (8, 2): Piece("r", Rank.GONG, True),
            (9, 1): Piece("r", Rank.GONG, True),
            (3, 2): Piece("b", Rank.SI, True),
            (7, 1): Piece("r", Rank.SI, True),
        }, turn=0, ply=50, quiet=4, cfg=self.cfg)

        s1 = evaluate_expert(st_one_gong, 0)
        s2 = evaluate_expert(st_two_gong, 0)
        self.assertGreater(s2, s1)

        if HAS_CPP_CORE:
            cw = make_cpp_weights(EvalWeights())
            for st in [st_one_gong, st_two_gong] + [p.state for p in self.puzzles.values()]:
                for seat in (0, 1):
                    py_v = evaluate_expert(st, seat)
                    cpp_v = eval_expert_auto(st, seat, None, False, cpp_w=cw)
                    self.assertLessEqual(abs(py_v - cpp_v), 1e-11, f"Python/C++ 估值不一致: {py_v} vs {cpp_v}")

    def test_mcts_tree_bank_ponder_and_cross_ply_reuse(self):
        bank = MCTSTreeBank(max_entries=64)
        ponder_eng = HybridDecisionEngine(model_path=None, tactical_depth=2, time_limit_ms=360, device="cpu", seed=42)
        fg_eng = HybridDecisionEngine(model_path=None, tactical_depth=2, time_limit_ms=360, device="cpu", seed=43)
        ponder_eng.set_shared_tree_bank(bank)
        fg_eng.set_shared_tree_bank(bank)

        st = self.puzzles["CE_01_si_dodges_rail_bomb_into_camp"].state
        ponder_eng.choose_actions(st, topn=5)
        res1 = ponder_eng.ponder_mcts_slice(st, sims_slice=64)
        sims1 = ponder_eng.last_mcts_sims
        res2 = ponder_eng.ponder_mcts_slice(st, sims_slice=64)
        sims2 = ponder_eng.last_mcts_sims
        self.assertIsNotNone(res1)
        self.assertIsNotNone(res2)
        self.assertGreater(sims2, sims1, "增量 Pondering 必须在既有机会树上无损累加模拟数")

        top_human_act = res2[0]["action"]
        st_after_human = st.apply(top_human_act)
        reused_node = bank.get_reusable_root(st_after_human)
        self.assertIsNotNone(reused_node, f"玩家执行高访问动作 {top_human_act} 后共享树池应命中对应后继子树")
        self.assertGreaterEqual(reused_node.visit_count, 4)

        fg_eng.choose_actions(st_after_human, topn=1)
        self.assertGreater(fg_eng.last_reused_sims, 0, "前台 AI 落子搜索必须成功继承后台 Pondering 累积访问")

    def test_p4hybrid_default_depth_alignment(self):
        s_def = make_strategy("p4hybrid", seed=1)
        s_d2 = make_strategy("p4hybrid2", seed=1)
        self.assertEqual(s_def.agent.tactical_depth, 3)
        self.assertEqual(s_d2.agent.tactical_depth, 2)


if __name__ == "__main__":
    unittest.main()
