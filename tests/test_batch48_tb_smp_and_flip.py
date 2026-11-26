"""P1 + P4（Batch 48）纯算法硬核升级专项回归测试：
1. 1v1 / 2v1 纯明无夺旗精确逆推残局库（Retrograde Endgame Tablebase, DTM）：
   - 精确区分必胜最短 DTM（如三角护旗雷下双师闷杀营内单旅 dtm=3、底角追捕 dtm=7）、
     开放五连营下 2v1 理论铁桶和棋（outcome=0，遵循 Syzygy 准则交由静态评估保留围营梯度）与 70 步时钟边界；
   - Python / C++ `_qsearch` 与 `_negamax` 在残局库开启下严格逐位一致（误差 < 1e-11）；
   - `3v2 -> 2v1` 兑子简化入表锁胜：仅需 2 层搜索即可看穿 3v2 强兑入 2v1 必胜态并实战干净拿胜；
2. 战术安全走廊零窗口剪枝（Corridor-Window PVS）+ C++ YBWC 多核根层并行搜索：
   - `exact_scores=True` 下单核 / 多核（4 线程）最优着法与走廊内精确分完全等价；
   - 跨线程 `cs.stopped = True` 原子停止零死锁、零残留；
3. 无援敌营漏口翻棋（Leaky Flip）启发式纠偏 + 低暗子残局 MCTS 战略门控收敛：
   - 无己方近邻支援的空营漏口翻棋不再虚拿 +40,000 加分；
   - `CP_05_lock_flip_over_leaky_flip` 及全部 36 道 JBS-L1 标准题 `p4_hybrid` 恶手率降为 0.0%。
"""
from __future__ import annotations

import random
import threading
import time
import unittest

from junqi.ai import default_play_model_path
from junqi.config import RuleConfig
from junqi.core_bridge import (
    HAS_CPP_CORE,
    encode_state_blob,
    make_cpp_qsearch,
    make_cpp_search,
    probe_endgame_tb_state,
)
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import build_jbs_l1_puzzles, evaluate_jbs_l1, make_jbs_agent
from junqi.micro_sandbox import gen_micro_scenario, make_conserved_state
from junqi.rules import Rank
from junqi.search import ExpertSearchEngine, WIN_SCORE
from junqi.state import Action, Piece, position_key

requires_cpp = unittest.skipUnless(HAS_CPP_CORE, "junqi_core C++ 扩展未编译")


def _play_micro_game(st, ag_red, ag_blue, max_steps: int = 60):
    cur = st.copy()
    seen = {}
    for _ in range(max_steps):
        if cur.is_terminal():
            break
        pk = position_key(cur)
        seen[pk] = seen.get(pk, 0) + 1
        avoid = {k for k, v in seen.items() if v >= 2}
        ag = ag_red if cur.my_color() == "r" else ag_blue
        act = ag.select_action(cur, avoid=avoid)
        if act is None:
            break
        cur = cur.apply(act)
    return cur


@requires_cpp
class TestRetrogradeEndgameTablebase(unittest.TestCase):
    def test_1v1_inferior_in_camp_is_exact_draw_while_exposed_is_win(self):
        """1v1：蓝旅躲在行营且周围有逃生格无法单子闷死 -> 理论必和 outcome=0；蓝旅裸露邻接红司 -> dtm=1 必胜。"""
        import junqi_core

        st_draw = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (2, 2): Piece("r", Rank.SI, True),
            (2, 1): Piece("b", Rank.LV, True),
        }, turn=0, ply=60, quiet=4)
        res_d = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_draw))
        self.assertTrue(res_d.hit)
        self.assertEqual(res_d.outcome, 0)
        # Syzygy 准则：outcome=0 不截断搜索分数（交由静态评估保留子力/围营梯度）
        self.assertIsNone(probe_endgame_tb_state(st_draw))

        st_win1 = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (2, 2): Piece("r", Rank.SI, True),
            (1, 2): Piece("b", Rank.LV, True),
        }, turn=0, ply=60, quiet=4)
        res_w = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_win1))
        self.assertTrue(res_w.hit)
        self.assertEqual(res_w.outcome, 1)
        self.assertEqual(res_w.dtm, 1)
        self.assertAlmostEqual(res_w.score, float(WIN_SCORE - 61), places=9)
        self.assertAlmostEqual(probe_endgame_tb_state(st_win1), float(WIN_SCORE - 61), places=9)

    def test_2v1_exact_dtm_for_mine_camp_and_corner_and_quiet_guard(self):
        """2v1：三角护旗雷下营内单旅 dtm=3 必胜、底角 (0,4) 追捕 dtm=7 必胜、单雷全开放营理论必和，且严守 70 步时钟。"""
        import junqi_core

        # 1) 经典实战三角雷阵 (1,0)/(1,1)/(1,2)：双师封锁 (3,2) 与左翼铁道，营内 (2,1) 蓝旅 dtm=3 必死
        st_mine_camp = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 0): Piece("b", Rank.LEI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (1, 2): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.SHI, True),
            (4, 1): Piece("r", Rank.SHI, True),
            (2, 1): Piece("b", Rank.LV, True),
        }, turn=0, ply=80, quiet=5)
        res_mc = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_mine_camp))
        self.assertTrue(res_mc.hit)
        self.assertEqual(res_mc.outcome, 1)
        self.assertEqual(res_mc.dtm, 3)
        self.assertAlmostEqual(res_mc.score, float(WIN_SCORE - 83), places=9)

        # 70 步无吃子时钟边界校验：quiet=69 时仅剩 1 步即判和，dtm=3 不可误判必胜
        st_late_quiet = st_mine_camp.copy()
        st_late_quiet.quiet = 69
        self.assertIsNone(probe_endgame_tb_state(st_late_quiet))

        # 2) 底角远端围捕：蓝旅在 (0,4)，红双师在 (1,0)/(0,2) -> 精确 dtm=7 步强制困毙
        st_corner = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (1, 0): Piece("r", Rank.SHI, True),
            (0, 2): Piece("r", Rank.SHI, True),
            (0, 4): Piece("b", Rank.LV, True),
        }, turn=0, ply=60, quiet=0)
        res_c = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_corner))
        self.assertTrue(res_c.hit)
        self.assertEqual(res_c.outcome, 1)
        self.assertEqual(res_c.dtm, 7)

        # 3) 军棋残局定理验证：仅单颗雷 (1,1) 且五营全开放时，驻营 (2,1) 蓝旅可完美守和 (outcome=0)
        st_open_draw = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.SHI, True),
            (4, 2): Piece("r", Rank.SHI, True),
            (2, 1): Piece("b", Rank.LV, True),
        }, turn=0, ply=80, quiet=5)
        res_od = junqi_core.probe_endgame_tb_blob(encode_state_blob(st_open_draw))
        self.assertTrue(res_od.hit)
        self.assertEqual(res_od.outcome, 0)

    def test_python_and_cpp_search_bit_exact_parity_on_2v1_and_3v2(self):
        """Python 与 C++ 在必胜 2v1/3v2 及微战区局面下的 _qsearch 与 _negamax 返回值必须逐位一致。"""
        st_3v2_win = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 0): Piece("b", Rank.LEI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (1, 2): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.SHI, True),
            (2, 0): Piece("r", Rank.SHI, True),
            (2, 3): Piece("r", Rank.LV, True),
            (2, 1): Piece("b", Rank.LV, True),
            (2, 2): Piece("b", Rank.LV, True),
        }, turn=0, ply=70, quiet=4)

        rng = random.Random(20261126)
        states = [
            st_3v2_win,
            gen_micro_scenario("encirclement_2v1", rng, cfg=RuleConfig()),
            gen_micro_scenario("simplify_3v2", rng, cfg=RuleConfig()),
        ]
        for idx, st in enumerate(states):
            py_eng = ExpertSearchEngine(
                seed=7, use_qtt=False,
                use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False,
            )
            q_py = py_eng._qsearch(st, -float(WIN_SCORE), float(WIN_SCORE), 6)
            q_cpp = make_cpp_qsearch(py_eng.w, 6).qsearch_blob(
                encode_state_blob(st), -float(WIN_SCORE), float(WIN_SCORE), 6
            )
            self.assertLessEqual(abs(q_py - q_cpp), 1e-11, f"case#{idx} qsearch 分歧: {q_py} vs {q_cpp}")

            for d in (1, 2):
                n_py = py_eng._negamax(st, d, 1, -float(WIN_SCORE), float(WIN_SCORE), set())
                n_cpp = make_cpp_search(py_eng.w, py_eng.qsearch_depth).negamax_blob(
                    encode_state_blob(st), d, 1, -float(WIN_SCORE), float(WIN_SCORE)
                )
                self.assertLessEqual(abs(n_py - n_cpp), 1e-11, f"case#{idx} d={d} negamax 分歧: {n_py} vs {n_cpp}")

    def test_3v2_trade_into_2v1_tablebase_locks_mate_at_depth_1_and_converts(self):
        """3v2 降维打击验证：红 (双师+旅) vs 蓝 (营内旅+营外旅)，仅需 depth=1 即可借 QSearch+2v1 表看穿兑子必杀并实战拿胜。"""
        st_3v2 = make_conserved_state({
            (11, 1): Piece("r", Rank.QI, True),
            (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (1, 0): Piece("b", Rank.LEI, True),
            (1, 1): Piece("b", Rank.LEI, True),
            (1, 2): Piece("b", Rank.LEI, True),
            (3, 2): Piece("r", Rank.SHI, True),
            (2, 0): Piece("r", Rank.SHI, True),
            (2, 3): Piece("r", Rank.LV, True),
            (2, 1): Piece("b", Rank.LV, True),
            (2, 2): Piece("b", Rank.LV, True),
        }, turn=0, ply=70, quiet=4)

        eng = ExpertSearchEngine(seed=42)
        act, sc, _ = eng.search(st_3v2, max_depth=1)
        self.assertGreater(sc, WIN_SCORE * 0.5, f"depth=1 即应通过兑子进 2v1 残局库检出强制必胜杀棋，实际 sc={sc}")
        self.assertEqual(act.to, (2, 2))

        hyb = HybridDecisionEngine(
            model_path=default_play_model_path(), tactical_depth=3, time_limit_ms=220,
            strategic_sims=0, seed=42, search_threads=2,
        )
        opp = make_jbs_agent("expert3", seed=99)
        fin = _play_micro_game(st_3v2, hyb, opp, max_steps=30)
        self.assertEqual(fin.winner, 0, f"3v2 实战应迅速兑子围杀获胜，实际 winner={fin.winner}, reason={fin.win_reason}")


@requires_cpp
class TestCorridorWindowAndRootSMP(unittest.TestCase):
    def test_single_vs_multithread_corridor_equivalence_and_atomic_stop(self):
        """exact_scores=True 下 1 核与 4 核根并行搜索选出完全一致的最优着法及走廊精确分，且支持跨线程原子中断。"""
        rng = random.Random(20261126)
        from junqi.state import deal
        st = deal(rng, RuleConfig())
        for _ in range(28):
            acts = st.legal_actions()
            st = st.apply(rng.choice(acts))

        mp = default_play_model_path()
        h1 = HybridDecisionEngine(
            model_path=mp, tactical_depth=3, time_limit_ms=0,
            strategic_sims=0, seed=7, search_threads=1,
        )
        h4 = HybridDecisionEngine(
            model_path=mp, tactical_depth=3, time_limit_ms=0,
            strategic_sims=0, seed=7, search_threads=4,
        )
        r1 = h1.evaluate_position(st)
        r4 = h4.evaluate_position(st)
        self.assertEqual(r1["best_action"], r4["best_action"])
        s4 = dict(r4["action_scores"])
        best_sc = r1["action_scores"][0][1]
        for act, sc1 in r1["action_scores"]:
            if sc1 >= best_sc - 8.5:
                self.assertAlmostEqual(
                    sc1, s4[act], places=6,
                    msg=f"安全走廊内着法 {act} 单核/多核分值不一致: {sc1} vs {s4[act]}",
                )

        # 验证跨线程 cs.stopped = True 原子中断
        h_long = HybridDecisionEngine(
            model_path=mp, tactical_depth=7, time_limit_ms=8000,
            strategic_sims=0, seed=7, search_threads=4,
        )
        cs = h_long.engine._cpp_search_engine()
        done_ev = threading.Event()

        def _bg():
            h_long.evaluate_position(st)
            done_ev.set()

        th = threading.Thread(target=_bg, daemon=True)
        th.start()
        time.sleep(0.04)
        h_long.engine.stopped = True
        if cs is not None:
            cs.stopped = True
        self.assertTrue(done_ev.wait(timeout=1.5), "跨线程设置 cs.stopped=True 后应在 1.5s 内干净退出")


class TestLeakyFlipAndJBSZeroBlunder(unittest.TestCase):
    def test_unsupported_leaky_flip_penalized_and_python_cpp_order_consistent(self):
        """无己方子力策应的敌半场空营漏口翻棋在 _score_action 中不得再拿 +40,000 虚高分。"""
        puzzles = {p.puzzle_id: p for p in build_jbs_l1_puzzles()}
        cp05 = puzzles["CP_05_lock_flip_over_leaky_flip"]
        eng = ExpertSearchEngine(seed=7)
        sc_lock = eng._score_action(Action("flip", (8, 0)), cp05.state, 0)
        sc_leaky = eng._score_action(Action("flip", (2, 4)), cp05.state, 0)
        self.assertGreater(sc_lock, 120_000.0)
        self.assertLess(sc_leaky, 35_000.0, f"无援敌营漏口翻(2,4)不应再拿 +40000 扩张奖: {sc_leaky}")

    def test_p4_hybrid_zero_ev_regret_on_jbs_l1(self):
        """p4_hybrid 在 JBS-L1 全部 36 道题上实现 0.00 平均 EV 遗憾，总分 >= 93.0。"""
        puzzles = build_jbs_l1_puzzles()
        ag = make_jbs_agent("p4_hybrid", model_path=default_play_model_path(), seed=42)
        rep = evaluate_jbs_l1(ag, puzzles=puzzles)
        self.assertEqual(
            rep["mean_ev_regret"], 0.0,
            f"p4_hybrid 在 JBS-L1 平均 EV 遗憾应为 0.00，missed={rep['missed_puzzles']}",
        )
        self.assertGreaterEqual(rep["overall_score_100"], 93.0)


if __name__ == "__main__":
    unittest.main()
