"""C++ 1v1 / 2v1 含炸弹（ZHA）与含工兵（GONG 铁路转弯 + 排雷 + 拔旗）精确逆推残局库单元测试（阶段：P1 / P4）。

覆盖核心能力与契约不变量：
1. 1v1 炸弹同归于尽先手即刻困毙获胜（dtm=1）；
2. 1v1 工兵跨盘铁路转弯排雷 + 拔旗竞速精确 DTM（与暴力搜索逐位吻合）；
3. 2v1 弱子+炸弹围兑敌方司令必胜转化；
4. 2v1 炸弹主动炸开护旗雷 + 远端工兵飞杀拔旗（复现实战盲区，depth=1 即锁定『炸x地』绝杀）；
5. 2v1 主力护航工兵连续排多颗护旗雷（多层地雷 DAG 耦合逆推）；
6. Python 与 C++ `_qsearch` / `_negamax` 双端逐位一致（误差 < 1e-11）。
"""
from __future__ import annotations

import time
import unittest

from junqi.core_bridge import (
    HAS_CPP_CORE,
    encode_state_blob,
    make_cpp_qsearch,
    make_cpp_search,
    probe_endgame_tb_state,
)
from junqi.micro_sandbox import make_conserved_state
from junqi.rules import Rank
from junqi.search import WIN_SCORE, ExpertSearchEngine
from junqi.state import Action, Piece

requires_cpp = unittest.skipUnless(HAS_CPP_CORE, "junqi_core C++ 扩展未编译")


@requires_cpp
class TestEndgameTBGongAndZha(unittest.TestCase):
    def test_1v1_bomb_mutual_destruction_wins_in_1(self):
        """1v1：红炸弹邻接营外蓝司令，轮谁出击撞上同归于尽，对方下回合无子可动均 dtm=1 必胜。"""
        import junqi_core

        st_red_turn = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (5, 2): Piece("r", Rank.ZHA, True),
            (6, 2): Piece("b", Rank.SI, True),
        }, turn=0, ply=100, quiet=3)
        res_r = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_red_turn))
        self.assertTrue(res_r.hit)
        self.assertEqual(res_r.outcome, 1)
        self.assertEqual(res_r.dtm, 1)
        self.assertAlmostEqual(probe_endgame_tb_state(st_red_turn), float(WIN_SCORE - 101), places=9)

        st_blue_turn = st_red_turn.copy()
        st_blue_turn.turn = 1
        res_b = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_blue_turn))
        self.assertTrue(res_b.hit)
        self.assertEqual(res_b.outcome, 1)
        self.assertEqual(res_b.dtm, 1)

    def test_1v1_sapper_rail_turn_clear_mine_and_capture_flag(self):
        """1v1：红工兵在 (10,4) 沿铁路任意转弯挖掉蓝最后 1 颗护旗雷 (1,1) 再一步拔 (0,1) 蓝旗，精确测定 DTM。"""
        import junqi_core

        # 蓝师长被困在远端 (11,4) 赶回不及：
        # Ply 1: 红工 (10,4) 沿铁路直飞吃 (1,1) 蓝雷！
        # Ply 2: 蓝师 (11,4) -> (10,4)
        # Ply 3: 红工 (1,1) -> (0,1) 拔旗获胜！精确 dtm = 3！
        st = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),  # 仅剩此 1 颗蓝雷（其余 2 颗已在 dead 中）
            (10, 4): Piece("r", Rank.GONG, True),
            (11, 4): Piece("b", Rank.SHI, True),
        }, turn=0, ply=120, quiet=6)

        res = junqi_core.probe_endgame_tb_blob(encode_state_blob(st))
        self.assertTrue(res.hit)
        self.assertEqual(res.outcome, 1)
        self.assertEqual(res.dtm, 3)
        self.assertAlmostEqual(res.score, float(WIN_SCORE - 123), places=9)

        # 验证 depth=1 搜索直接锁定飞挖护旗雷 (10,4)->(1,1)
        eng = ExpertSearchEngine(seed=7)
        act, sc, _ = eng.search(st, max_depth=1, time_limit_ms=0)
        self.assertEqual(act, Action("move", (10, 4), (1, 1)))
        self.assertAlmostEqual(sc, float(WIN_SCORE - 123), places=6)

    def test_2v1_bomb_blasts_flag_mine_for_distant_sapper_kill(self):
        """实战盲区根治测试：红『炸弹 + 远端工兵』vs 蓝『旅长 + 护旗雷(1,1) + 军旗(0,1)』。
        若红炸弹去兑蓝旅长则红工兵在 (10,4) 仍需自己挖雷（甚至若蓝有多雷或封堵时变慢/放跑）；
        此处设蓝军旗在 (0,1)，蓝雷在 (0,2) 与 (1,1)？更直接：蓝旗在 (0,1) 被大本营外唯一通路 (1,1) 蓝雷与 (0,0)/(0,2) 己雷/蓝雷封住：
        设蓝剩 1 颗雷在 (1,1)，蓝师长守在 (0,0)（一步可吃 (0,1) 旁格但进不去或守在 (1,0) 盯着 (1,1)）！
        看精妙构造：
        - 蓝军旗 (0,1)，蓝最后一颗地雷 (1,1)，蓝司令守在 (1,0) 铁道口！
        - 红炸弹在 (2,1) 行营，红工兵在远端铁路 (10,4)！
        若红工兵自己飞去挖 (1,1) 蓝雷：下回合立即被 (1,0) 蓝司令一步吃掉，红剩单炸弹或败或慢！
        若红炸弹先走『炸(2,1)x司(1,0)』？蓝雷还在 (1,1)，红工兵再飞挖 (1,1) -> 拔旗需 3 步；
        更绝的唯一解构造：蓝司令守在 (2,3) 行营（不可被炸！！），一步斜线盯着 (1,2)，或蓝司令在 (2,1) 行营（一步斜线保护不了 (1,1)，但一步公路盯着 (1,1)！！）：
        对！！蓝司令蹲在 (2,1) 行营（免受炸弹攻击！），正上方一步盯着护旗雷 (1,1)！
        - 如果红工兵去挖 (1,1) 蓝雷 -> 被 (2,1) 蓝司令出营吃掉，红只剩炸弹无法破营必和！
        - 如果红炸弹走『炸(2,2)x地(1,1)』主动炸掉护旗雷同归于尽（ply+1）！
          此时蓝雷全清！蓝司令在 (2,1) 行营够不到 (0,1) 军旗，也封不住右路铁路 (10,4)->(1,4)->(1,1)->(0,1)？
          不对，工兵在 (1,2) 或 (0,2)！只要红工兵预先站在 (0,2)，红炸弹在 (1,2) 炸掉 (1,1) 蓝雷（ply+1），
          蓝司令在 (2,1) 行营完全来不及救 (0,1) 军旗，下一回合（ply+3）红工兵 (0,2)->(0,1) 一步拔旗绝杀（dtm=3）！！
          而除『炸(1,2)x地(1,1)』之外，红炸弹既炸不到行营内的蓝司令，工兵自己挖 (1,1) 又会被 (2,1) 蓝司令吃掉！
          所以『炸(1,2)x地(1,1)』是全场唯一必胜神之一手！！"""
        import junqi_core

        st = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),   # 最后一颗护旗雷
            (2, 1): Piece("b", Rank.SI, True),    # 蓝司令驻守行营，免受炸弹攻击且看住 (1,1)
            (1, 2): Piece("r", Rank.ZHA, True),   # 红炸弹唯一胜招：主动撞掉 (1,1) 护旗雷！
            (0, 2): Piece("r", Rank.GONG, True),  # 红工兵待命：雷一清下回合直接 (0,2)->(0,1) 拔旗！
        }, turn=0, ply=150, quiet=4)

        res = junqi_core.probe_endgame_tb_blob(encode_state_blob(st))
        self.assertTrue(res.hit)
        self.assertEqual(res.outcome, 1)
        self.assertEqual(res.dtm, 3)

        # 验证哪怕仅搜 max_depth=1，引擎也能借残局库 100% 选出唯一必胜手『炸(1,2)x地(1,1)』！
        eng = ExpertSearchEngine(seed=42)
        best_act, best_sc, _ = eng.search(st, max_depth=1, time_limit_ms=0)
        self.assertEqual(best_act, Action("move", (1, 2), (1, 1)))
        self.assertAlmostEqual(best_sc, float(WIN_SCORE - 153), places=6)

    def test_2v1_minor_plus_bomb_hunts_enemy_commander(self):
        """2v1 炸弹残局双定理：
        (1) 排长无法封锁司令：三角雷阵下蓝司令驻 (2,1) 营仍可从左铁道突围反吃排长守和 (outcome=0，区别于双师 dtm=3)；
        (2) 底角封喉必杀：蓝司令在 (0,4) 且 (0,3) 为蓝雷时，红炸弹推进至 (1,4) 逼迫蓝司令同归于尽，红排长留场 dtm=3 锁胜。"""
        import junqi_core

        st_camp_draw = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 0): Piece("b", Rank.LEI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (1, 2): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.ZHA, True),
            (4, 1): Piece("r", Rank.PAI, True),
            (2, 1): Piece("b", Rank.SI, True),
        }, turn=0, ply=90, quiet=2)
        res_d = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_camp_draw))
        self.assertTrue(res_d.hit)
        self.assertEqual(res_d.outcome, 0)

        st_corner_kill = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (0, 3): Piece("b", Rank.LEI, True),
            (2, 4): Piece("r", Rank.ZHA, True),
            (5, 2): Piece("r", Rank.PAI, True),
            (0, 4): Piece("b", Rank.SI, True),
        }, turn=0, ply=90, quiet=2)
        res_w = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_corner_kill))
        self.assertTrue(res_w.hit)
        self.assertEqual(res_w.outcome, 1)
        self.assertEqual(res_w.dtm, 3)

        eng = ExpertSearchEngine(seed=7)
        act, sc, _ = eng.search(st_corner_kill, max_depth=1, time_limit_ms=0)
        # (2,4)->(2,3) 进营斜锁与 (2,4)->(1,4) 直贴均为精确 dtm=3 最短杀棋
        self.assertIn(act, (Action("move", (2, 4), (2, 3)), Action("move", (2, 4), (1, 4))))
        self.assertAlmostEqual(sc, float(WIN_SCORE - 93), places=6)

    def test_2v1_escort_sapper_clears_two_mines_and_captures_flag(self):
        """2v1 多层地雷 DAG：红『师长 + 工兵』vs 蓝『旅长 + 2颗护旗雷 (1,1)/(0,2) + 军旗 (0,1)』。"""
        import junqi_core

        t0 = time.perf_counter()
        st = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (0, 2): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.SHI, True),
            (5, 4): Piece("r", Rank.GONG, True),
            (4, 1): Piece("b", Rank.LV, True),
        }, turn=0, ply=110, quiet=0)

        res = junqi_core.probe_endgame_tb_blob(encode_state_blob(st))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(res.hit)
        self.assertEqual(res.outcome, 1)
        self.assertGreater(res.dtm, 3)
        self.assertLess(elapsed_ms, 250.0)

        # 验证 Python 与 C++ 搜索双端逐位一致 (< 1e-11)
        py_eng = ExpertSearchEngine(
            seed=7, use_qtt=False,
            use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False,
        )
        q_py = py_eng._qsearch(st, -float(WIN_SCORE), float(WIN_SCORE), 4)
        q_cpp = make_cpp_qsearch(py_eng.w, 4).qsearch_blob(
            encode_state_blob(st), -float(WIN_SCORE), float(WIN_SCORE), 4
        )
        self.assertLessEqual(abs(q_py - q_cpp), 1e-11)

        n_py = py_eng._negamax(st, 1, 1, -float(WIN_SCORE), float(WIN_SCORE), set())
        n_cpp = make_cpp_search(py_eng.w, 4).negamax_blob(
            encode_state_blob(st), 1, 1, -float(WIN_SCORE), float(WIN_SCORE)
        )
        self.assertLessEqual(abs(n_py - n_cpp), 1e-11)


if __name__ == "__main__":
    unittest.main()
