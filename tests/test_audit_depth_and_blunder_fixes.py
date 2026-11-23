"""全项目审计专项验收测试：人机下棋深度解锁、搜索致盲修复、估值反噬根除与信息边界对齐。

阶段标注（符合 AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §9）：
- P0: JunqiNet / MCTS 公共 Policy 严格隔离采样世界暗子身份（零泄漏、零 OOD）
- P1: 方案 B 百元分制炸弹/子力量纲修复、quiet 断崖反噬修复、铁路远程威胁与 QSearch 避险、
      C++ 树内根路径重复检测贯通、APK 引擎驻营空着幻觉修复
- P2: HybridAgent 对数先验有界截断（严禁先验压倒子力亏损强行送工兵）与逃生候选补齐
- P4: HybridDecisionEngine 深度/时间预算接线、GUI 四档深度（最高 20s 大师档）与引擎跨步复用
"""
from __future__ import annotations

import json
import random
import tkinter as tk
import unittest
from pathlib import Path

from junqi.ai import ExpertAgent, HybridAgent
from junqi.apk_agent import ApkNativeAgent
from junqi.config import EvalWeights, RuleConfig, SearchConfig
from junqi.core_bridge import HAS_CPP_CORE, eval_expert_auto, make_cpp_weights
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.net import JunqiNet
from junqi.rules import CAMPS, PLAY_POSITIONS, Rank
from junqi.search import ExpertSearchEngine
from junqi.state import Action, GameState, Piece, deal

ROOT = Path(__file__).resolve().parent.parent


def _replay_to_ply(game_file: str, target_ply: int) -> GameState:
    path = ROOT / "games" / game_file
    with open(path, "r", encoding="utf-8") as f:
        rec = json.load(f)
    cfg = RuleConfig()
    st = deal(random.Random(rec["seed"]), cfg)
    for mv in rec["moves"]:
        if st.ply == target_ply:
            break
        act = Action(mv["kind"], tuple(mv["frm"]),
                     tuple(mv["to"]) if mv["to"] else None)
        st = st.apply(act)
    return st


class TestP1ValuationAndQuietClockFixes(unittest.TestCase):
    """P1：方案 B 炸弹定价、护旗雷比例与 quiet 无吃子时钟连续性验收。"""

    def test_scheme_b_bomb_above_medium_and_minor_pieces(self):
        """默认 EvalWeights 下，炸弹估值必须高于旅/工/团/营/连/排/雷，且低于军长/司令超 40 分（防军长撞炸弹）。"""
        w = EvalWeights()
        self.assertGreater(w.piece[Rank.SI], w.piece[Rank.JUN] + 20.0)
        self.assertGreater(w.piece[Rank.JUN], (w.piece[Rank.ZHA] + 10.0) + 40.0,
                           "军长必须高于满加成炸弹至少 40 分，严禁军长主动撞炸弹！")
        for rk in (Rank.LV, Rank.GONG, Rank.TUAN, Rank.YING, Rank.LIAN, Rank.PAI, Rank.LEI):
            self.assertGreater(
                w.piece[Rank.ZHA], w.piece[rk] + 5.0,
                f"炸弹基础分 ({w.piece[Rank.ZHA]}) 必须显著高于 {rk.name} ({w.piece[rk]})"
            )
            self.assertGreater(
                w.piece[Rank.ZHA] + 10.0, w.piece[rk] + 15.0,
                f"炸弹常规有效分 ({w.piece[Rank.ZHA] + 10.0}) 必须远高于 {rk.name} ({w.piece[rk]})"
            )

        # 在真实评估函数中：用炸弹去同归于尽敌方营长或团长，估值必须显著下降
        board = {
            (5, 2): Piece("r", Rank.ZHA, True),
            (6, 2): Piece("b", Rank.TUAN, True),
            (0, 1): Piece("r", Rank.QI, False),
            (11, 1): Piece("b", Rank.QI, False),
        }
        st = GameState(board=board, seat_color={0: "r", 1: "b"},
                       turn=0, first_flip_done=True, ply=20, quiet=0)
        before = evaluate_expert(st, 0, w)
        after = evaluate_expert(st.apply(Action("move", (5, 2), (6, 2))), 0, w)
        self.assertLess(after, before - 15.0,
                        f"炸弹炸团长必须净亏，实际 before={before:.2f}, after={after:.2f}")

    def test_game_201535_ply61_never_bombs_ying(self):
        """实战回归 (game_20260916_201535 ply 61)：严禁开炸弹沿铁路去炸敌方营长。"""
        st = _replay_to_ply("game_20260916_201535.json", 61)
        agent = ExpertAgent(SearchConfig(depth=3, time_limit_ms=2000), seed=42)
        act = agent.select_action(st)
        self.assertNotEqual(act, Action("move", (8, 4), (10, 4)),
                            "严禁用 (8,4) 炸弹去炸 (10,4) 营长！")

    def test_quiet_clock_no_cliff_and_no_suicide_reset(self):
        """实战回归 (game_20260916_201535 ply 175 & 221)：
        quiet=34->35 与 49->50 均不得出现断崖暴跌，优势方严禁为重置 quiet 故意送师长/营内工兵！"""
        from junqi.rules import COMPOSITION
        board = {
            (2, 2): Piece("b", Rank.SI, True),
            (7, 3): Piece("b", Rank.GONG, True),
            (5, 2): Piece("r", Rank.JUN, True),
            (0, 1): Piece("b", Rank.QI, True),
            (11, 1): Piece("r", Rank.QI, True),
        }
        alive = {(p.color, p.rank): 0 for p in board.values()}
        for p in board.values():
            alive[(p.color, p.rank)] += 1
        dead = []
        for clr in ("r", "b"):
            for rk, cnt in COMPOSITION.items():
                rem_dead = cnt - alive.get((clr, rk), 0)
                dead.extend([Piece(clr, rk, True)] * rem_dead)

        for q_a, q_b in ((34, 35), (49, 50)):
            sta = GameState(board=board, dead=dead, seat_color={0: "r", 1: "b"},
                            turn=1, first_flip_done=True, ply=100, quiet=q_a)
            stb = GameState(board=board, dead=dead, seat_color={0: "r", 1: "b"},
                            turn=1, first_flip_done=True, ply=101, quiet=q_b)
            va = evaluate_expert(sta, 1)
            vb = evaluate_expert(stb, 1)
            self.assertGreater(va, 50.0)
            # 单步 quiet 推进绝不允许砍掉超过 5% 分数（旧版在 34->35 从 1.0 暴跌至 0.25）
            self.assertLess(abs(va - vb), va * 0.05,
                            f"quiet {q_a}->{q_b} 发生断崖跳水: {va:.2f} -> {vb:.2f}")

        # 实战 ply 175: (11,1) 蓝师长紧邻 (10,1) 红司令，必须逃跑或反制，严禁留在原地白送
        st_175 = _replay_to_ply("game_20260916_201535.json", 175)
        ag_175 = ExpertAgent(SearchConfig(depth=3, time_limit_ms=2000), seed=42)
        act_175 = ag_175.select_action(st_175)
        nxt_175 = st_175.apply(act_175)
        # 走完后 (11,1) 绝不能还留着蓝师长给 (10,1) 红司令白吃
        p11_1 = nxt_175.board.get((11, 1))
        self.assertFalse(
            p11_1 is not None and p11_1.color == "b" and p11_1.rank == Rank.SHI,
            f"ply 175 未救 (11,1) 蓝师长！实际选择了: {act_175}"
        )

        # 实战 ply 221: (7,3) 行营内的蓝工兵严禁冲去挖 (6,2) 地雷送给 (5,2) 红司令吃
        st_221 = _replay_to_ply("game_20260916_201535.json", 221)
        ag_221 = ExpertAgent(SearchConfig(depth=3, time_limit_ms=2000), seed=42)
        act_221 = ag_221.select_action(st_221)
        self.assertNotEqual(act_221, Action("move", (7, 3), (6, 2)),
                            "ply 221 严禁把行营工兵拉去挖雷喂红司令！")


class TestP1RailThreatsAndSearchFixes(unittest.TestCase):
    """P1：铁路远程威胁、QSearch 铁路避险、APK 驻营幻觉修复与 C++ 等价守卫。"""

    def test_rail_long_range_threat_and_qsearch_retreat(self):
        """铁路远端敌方大子直瞄我方营外大子时，静态估值必须扣分，且 depth=1 QSearch 触发进营避险。"""
        dead = [Piece("b", Rank.LEI, True)] * 3 + [Piece("r", Rank.LEI, True)] * 3
        board_danger = {
            (6, 0): Piece("r", Rank.JUN, True),   # 红军长暴露在西侧长铁路
            (1, 0): Piece("b", Rank.SI, True),    # 蓝司令在远端同列铁路直瞄！
            (0, 1): Piece("b", Rank.QI, True),
            (11, 1): Piece("r", Rank.QI, True),
        }
        board_safe = dict(board_danger)
        board_safe[(0, 2)] = board_safe.pop((1, 0))  # 蓝司令在非铁路格，无一步威胁

        st_danger = GameState(board=board_danger, dead=dead, seat_color={0: "r", 1: "b"},
                              turn=0, first_flip_done=True, ply=40, quiet=0)
        st_safe = GameState(board=board_safe, dead=dead, seat_color={0: "r", 1: "b"},
                            turn=0, first_flip_done=True, ply=40, quiet=0)

        v_danger = evaluate_expert(st_danger, 0)
        v_safe = evaluate_expert(st_safe, 0)
        self.assertLess(v_danger, v_safe - 15.0,
                        f"铁路远程瞄准未被评估识别: danger={v_danger:.2f}, safe={v_safe:.2f}")

        if HAS_CPP_CORE:
            cw = make_cpp_weights(EvalWeights())
            cpp_danger = eval_expert_auto(st_danger, 0, None, False, cpp_w=cw)
            self.assertAlmostEqual(v_danger, cpp_danger, places=9)

        # QSearch 避险验证：假设红方在另一侧走了一步闲棋，轮到蓝方会吃军长；
        # 反过来当轮到红方且 depth=0 直接调 _qsearch 时，红军长应能逃入相邻空行营 (7,1)！
        eng = ExpertSearchEngine(seed=7)
        q_val = eng._qsearch(st_danger, -999999.0, 999999.0, 4)
        self.assertGreater(q_val, v_danger + 10.0,
                           f"QSearch 未生成铁路受威胁大子进营逃生走法: q_val={q_val:.2f} vs stand_pat={v_danger:.2f}")

    def test_equal_rank_battery_does_not_mask_free_capture(self):
        """敌师长吃我旅长、旁侧仅有我师长同尽时，敌净赚旅长，绝不可判为 0 威胁。"""
        board_unguarded = {
            (5, 2): Piece("r", Rank.LV, True),
            (6, 2): Piece("b", Rank.SHI, True),
            (10, 4): Piece("r", Rank.SHI, True),  # 远端我师长，不相邻
        }
        board_equal_guard = {
            (5, 2): Piece("r", Rank.LV, True),
            (6, 2): Piece("b", Rank.SHI, True),
            (4, 2): Piece("r", Rank.SHI, True),   # 紧邻我师长（仅能与敌师长同尽，救不回旅长净亏）
        }
        board_safe = {
            (5, 2): Piece("r", Rank.LV, True),
            (8, 2): Piece("b", Rank.SHI, True),   # 敌师长远离，无威胁
            (4, 2): Piece("r", Rank.SHI, True),
        }
        st_eq = GameState(board=board_equal_guard, seat_color={0: "r", 1: "b"},
                          turn=0, first_flip_done=True)
        st_safe = GameState(board=board_safe, seat_color={0: "r", 1: "b"},
                            turn=0, first_flip_done=True)
        # 注意 st_safe 敌师长在 (8,2) 中营有占营分，改放非行营 (8,0) 保持位置分公平
        st_safe.board[(8, 0)] = st_safe.board.pop((8, 2))
        v_eq = evaluate_expert(st_eq, 0)
        v_safe = evaluate_expert(st_safe, 0)
        self.assertLess(v_eq, v_safe - 5.0,
                        f"同级师长护航仍净亏旅长，不得抹除威胁: v_eq={v_eq:.2f} vs v_safe={v_safe:.2f}")

    def test_apk_engine_sees_two_step_flag_mate_with_enemy_in_camp(self):
        """APK 引擎驻营空着幻觉修复：即使蓝方远端行营有排长，红工兵两步拔旗也必须算出必胜分！"""
        dead = [Piece("b", Rank.LEI, True)] * 3 + [Piece("r", Rank.LEI, True)] * 3
        board = {
            (0, 1): Piece("b", Rank.QI, True),
            (9, 3): Piece("b", Rank.PAI, True),   # 蓝排长在远端行营！
            (10, 0): Piece("b", Rank.LIAN, True),
            (1, 0): Piece("r", Rank.GONG, True),  # 红工兵走 (1,0)->(1,1)/(1,4) 等威胁下一步飞拔蓝旗
            (11, 4): Piece("r", Rank.SHI, True),
            (11, 1): Piece("r", Rank.QI, True),
        }
        st = GameState(board=board, dead=dead, seat_color={0: "r", 1: "b"},
                       turn=0, first_flip_done=True, ply=80, quiet=0)
        apk = ApkNativeAgent(level="advanced", seed=42)
        scored = apk.choose_actions(st, topn=3)
        best_act, best_score = scored[0]
        self.assertGreater(best_score, 200_000.0,
                           f"APK 引擎被敌方营内排长致盲，未识别两步必胜拔旗: {scored}")
        self.assertNotEqual(best_act, Action("move", (1, 0), (2, 1)),
                            "红工兵有必胜拔旗绝杀，严禁缩回 (2,1) 行营！")


class TestP0MctsPublicPolicyAndP2HybridFixes(unittest.TestCase):
    """P0/P2/P4：公共 Policy 零暗子泄漏、HybridAgent 先验截断防送子、GUI/P4 深度真生效。"""

    def test_net_predict_policy_strictly_ignores_sampled_world(self):
        """P0 硬约束：predict_state / predict_batch 即使传入不同采样世界，Policy 必须严格一致！"""
        net = JunqiNet(num_blocks=1, channels=16)
        net.eval()
        st = deal(random.Random(123), RuleConfig())
        st = st.apply(Action("flip", (3, 1)))  # 首翻定色

        w1 = st.sample_world(random.Random(1), reveal=False)
        w2 = st.sample_world(random.Random(999), reveal=False)
        self.assertNotEqual(w1, w2)

        p1, _v1 = net.predict_state(st, seat=st.turn, world=w1, device="cpu")
        p2, _v2 = net.predict_state(st, seat=st.turn, world=w2, device="cpu")
        p_pub, _ = net.predict_state(st, seat=st.turn, world=None, device="cpu")

        for a in st.legal_actions():
            self.assertAlmostEqual(p1[a], p_pub[a], places=6)
            self.assertAlmostEqual(p2[a], p_pub[a], places=6)

        b_res = net.predict_batch([(st, st.turn, w1, None), (st, st.turn, w2, None)], device="cpu")
        for a in st.legal_actions():
            self.assertAlmostEqual(b_res[0][0][a], p_pub[a], places=6)
            self.assertAlmostEqual(b_res[1][0][a], p_pub[a], places=6)

    def test_hybrid_agent_bounded_prior_never_feeds_gong_to_pai(self):
        """P2 实战回归 (game_20260916_223647 ply 13)：
        即使网络先验强推工兵出营送死，有界先验也绝不能压倒战术搜索的子力亏损警告！"""
        st = _replay_to_ply("game_20260916_223647.json", 13)
        suicide_move = Action("move", (9, 3), (9, 2))  # 营内红工兵出营送到 (8,2) 蓝排长嘴边

        agent = HybridAgent(search_depth=3, seed=42)
        # 注入极端病态先验：给送死走法 0.95 概率，其余合法动作均摊 0.05
        acts = st.legal_actions()
        bad_prior = {a: 0.05 / max(1, len(acts) - 1) for a in acts}
        bad_prior[suicide_move] = 0.95

        orig_predict = agent.net.predict_state
        agent.net.predict_state = lambda *a, **kw: (bad_prior, 0.0)
        try:
            chosen = agent.select_action(st)
        finally:
            agent.net.predict_state = orig_predict

        self.assertNotEqual(chosen, suicide_move,
                            "即使网络给 0.95 病态先验，HybridAgent 也绝不能让营内工兵出营喂排长！")

    def test_p4_hybrid_and_gui_depth_levels_are_wired(self):
        """P4：GUI 支持最高 20000ms 大师档，且不同档位真实改变搜索深度/预算。"""
        import subprocess
        import sys
        code = (
            "import tkinter as tk\n"
            "from junqi.gui import GuiApp, DIFFICULTY_PRESETS\n"
            "root = tk.Tk(); root.withdraw()\n"
            "app = GuiApp(root)\n"
            "assert max(s['time_ms'] for s in DIFFICULTY_PRESETS.values()) >= 20000\n"
            "assert max(s['max_depth'] for s in DIFFICULTY_PRESETS.values()) >= 14\n"
            "assert app.ai_engine.get() in ('expert', 'hybrid', 'p4_hybrid')\n"
            "status_box = app.status.master\n"
            "assert int(status_box.tk.call('pack', 'propagate', status_box._w)) == 0\n"
            "assert int(status_box.cget('height')) >= 50\n"
            "root.destroy()\n"
        )
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, f"GUI 档位与布局自检失败:\n{proc.stderr}")

    def test_p4_hybrid_disadvantaged_never_promotes_unsearched_tail(self):
        """P4 回归：劣势局（val < 0）下，未搜索尾部动作绝不得因 0 基线反超已搜索候选！"""
        st = _replay_to_ply("game_20260916_223647.json", 13)
        eng = HybridDecisionEngine(k_worlds=2, device="cpu", seed=42,
                                   candidate_k=4, tactical_depth=2)
        info = eng.evaluate_position(st)
        scored = info["action_scores"]
        self.assertGreater(len(scored), 10)
        # 顶层最优动作必须来自经过战术搜索验证的前排候选，而非排在最后的垃圾翻底棋
        best_act, best_score = scored[0]
        worst_act, worst_score = scored[-1]
        self.assertGreater(best_score, worst_score)
        # 在该劣势局（约 -65 分），最优动作综合分也应为负分（绝非未搜索尾部的 -3 分幻觉）
        self.assertLess(best_score, -20.0,
                        f"劣势局未搜索尾部动作反超已搜索候选: top={scored[:3]}")

    def test_cpp_root_path_prevents_shuttle_draw_blindness(self):
        """P1/P4 回归：根节点 Zobrist 注入 C++ base_path_ 后，往返回到根局面必须按 0.0 和棋计价。"""
        from junqi.core_bridge import encode_state_blob
        board = {
            (5, 0): Piece("r", Rank.SI, True),
            (5, 4): Piece("b", Rank.PAI, True),
            (11, 1): Piece("r", Rank.QI, True),
            (0, 1): Piece("b", Rank.QI, True),
        }
        st = GameState(board=board, seat_color={0: "r", 1: "b"},
                       turn=0, first_flip_done=True, ply=40, quiet=0)
        # 走一步 (5,0)->(6,0)，再由蓝走 (5,4)->(6,4)，红走 (6,0)->(5,0)，蓝走 (6,4)->(5,4) 即回根局面 st！
        s1 = st.apply(Action("move", (5, 0), (6, 0)))
        s2 = s1.apply(Action("move", (5, 4), (6, 4)))
        s3 = s2.apply(Action("move", (6, 0), (5, 0)))
        s4 = s3.apply(Action("move", (6, 4), (5, 4)))  # 与 st 棋盘/行棋方完全一致！

        eng = ExpertSearchEngine(seed=7)
        if HAS_CPP_CORE:
            cs = eng._cpp_search_engine()
            cs.set_root_blob(encode_state_blob(st))
            try:
                val = cs.negamax_blob(encode_state_blob(s4), 2, 4, -999999.0, 999999.0)
            finally:
                cs.clear_root_path()
            self.assertEqual(val, 0.0, "回到根局面的子树节点必须被 C++ 判为 0.0 重复和棋！")

    def test_cpp_search_releases_gil_and_gui_status_never_shifts_layout(self):
        """P4 UI 残影回归：C++ 搜索必须释放 Python GIL（防冻结主线程重绘），且状态栏固定高度防控件跳动重叠。"""
        import threading
        import time

        if HAS_CPP_CORE:
            st = _replay_to_ply("game_20260916_201535.json", 61)
            ag = ExpertAgent(SearchConfig(depth=12, time_limit_ms=350), seed=42)
            done = threading.Event()

            def bg_search():
                try:
                    ag.select_action(st)
                finally:
                    done.set()

            t = threading.Thread(target=bg_search, daemon=True)
            t.start()
            ticks = 0
            while not done.is_set():
                time.sleep(0.01)
                ticks += 1
            t.join(timeout=2.0)
            # 若 C++ 死占 GIL，350ms 搜索期间主线程 sleep 循环几乎无法获得调度（仅 1~2 次）
            self.assertGreaterEqual(ticks, 8, f"C++ 搜索未释放 GIL，主线程仅调度 {ticks} 次！")


if __name__ == "__main__":
    unittest.main()
