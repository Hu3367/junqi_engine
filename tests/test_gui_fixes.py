"""测试 GUI 界面修复：防范 KeyError 回调异常、last_action_desc 正确传递、APK 与专家模型正确接入。"""
import tkinter as tk
import unittest

from junqi.ai import ApkNativeAgent, ExpertAgent
from junqi.config import RuleConfig, SearchConfig
from junqi.gui import GuiApp
from junqi.rules import Rank
from junqi.state import Action, GameState, Piece


class TestGuiFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.app = GuiApp(cls.root)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.root.destroy()
        except Exception:
            pass

    def test_describe_defensive(self):
        """测试 describe() 在棋子已被移走（落地后）时不会引发 KeyError。"""
        st = GameState(board={
            (3, 2): Piece("b", Rank.PAI, True),
            (3, 3): Piece("r", Rank.GONG, True),
        }, turn=1, first_flip_done=True, seat_color={0: "r", 1: "b"}, cfg=RuleConfig())
        self.app.state = st

        act = Action("move", (3, 2), (3, 3))
        # 移动前生成描述
        desc_before = self.app.describe(act)
        self.assertIn("排长吃", desc_before)

        # 模拟走子后
        st_after = st.apply(act)
        self.app.state = st_after

        # 以前在 st_after 上调用 describe(act) 会报 KeyError: (3, 2)
        # 现在必须防御式安全降级，绝不抛出异常
        desc_after = self.app.describe(act)
        self.assertIsInstance(desc_after, str)
        self.assertIn("(3,2)->(3,3)", desc_after)

    def test_update_status_after_ai_move(self):
        """测试 AI 走子后 update_status() 正常呈现 [AI刚走] 提示，无异常。"""
        st = GameState(board={
            (3, 2): Piece("b", Rank.PAI, True),
            (3, 3): Piece("r", Rank.GONG, True),
            (4, 4): Piece("r", Rank.SHI, True),
            (4, 2): Piece("b", Rank.SHI, True),
        }, turn=1, first_flip_done=True, seat_color={0: "r", 1: "b"}, cfg=RuleConfig())
        self.app.state = st
        self.app.human_seat = 0

        act = Action("move", (3, 2), (3, 3))
        # 执行动作
        self.app.do_action(act, ai_meta={"engine": "apk"})

        # 检查是否轮到人类，并且 last_action_desc 完整记录且呈现在状态栏中
        self.assertEqual(self.app.state.turn, 0)
        self.assertIn("排长吃", self.app.last_action_desc)
        status_text = self.app.status.cget("text")
        self.assertIn("[AI刚走]", status_text)
        self.assertIn("排长吃", status_text)

    def test_gui_engines_integration(self):
        """测试 GUI 界面中的原生 APK 引擎与专家搜索引擎能够正常初始化并做出合法决策。"""
        self.app.new_game(human_seat=0)
        # 测试 APK 引擎对接
        self.app.ai_engine.set("apk")
        self.assertEqual(self.app.ai_engine.get(), "apk")
        apk_agent = ApkNativeAgent(level="advanced", seed=42)
        act = apk_agent.select_action(self.app.state)
        self.assertIn(act, self.app.state.legal_actions())

        # 测试专家引擎对接与 QSearch 深度
        self.app.ai_engine.set("expert")
        self.assertEqual(self.app.ai_engine.get(), "expert")
        expert_agent = ExpertAgent(SearchConfig(depth=2, time_limit_ms=500, qsearch_depth=12), seed=42)
        act2 = expert_agent.engine.search(self.app.state, max_depth=1)[0]
        self.assertIn(act2, self.app.state.legal_actions())

    def test_katago_realtime_overlay_public_invariance(self):
        """测试 GUI KataGo 实时候选走法与胜率面板正常渲染，且严格保持暗子零泄漏（world=None）。"""
        self.app.new_game(human_seat=0)
        st1 = self.app.state.copy()
        st1.seat_color = {0: "r", 1: "b"}
        st1.first_flip_done = True
        st1.turn = 0
        st1.ply = 4
        # 显露一枚红军长在 (6,2)，其余保持暗子
        b1 = dict(st1.board)
        b1[(6, 2)] = Piece("r", Rank.JUN, True)
        st1.board = b1

        # 构造暗子身份完全打乱的对偶盘面 st2（公开状态完全一致）
        st2 = st1.copy()
        b2 = dict(st2.board)
        dark_pos = [p for p, pc in b2.items() if not pc.revealed]
        dark_pcs = [b2[p] for p in dark_pos]
        dark_pcs_rev = list(reversed(dark_pcs))
        for p, pc in zip(dark_pos, dark_pcs_rev):
            b2[p] = pc
        st2.board = b2

        self.app.state = st1
        az = self.app._get_katago_analyzer()
        az.engine.tt.clear()
        az.engine.clear_heuristics()
        if az.engine._cpp_search is not None:
            az.engine._cpp_search.clear_tt()
        res1 = self.app.compute_katago_analysis(st1, fast=True, max_cands=5)

        az.engine.tt.clear()
        az.engine.clear_heuristics()
        if az.engine._cpp_search is not None:
            az.engine._cpp_search.clear_tt()
        res2 = self.app.compute_katago_analysis(st2, fast=True, max_cands=5)

        self.assertGreaterEqual(len(res1["candidates"]), 3)
        for c1, c2 in zip(res1["candidates"], res2["candidates"]):
            self.assertEqual(c1["action"], c2["action"])
            self.assertEqual(c1["label"], c2["label"])
            self.assertAlmostEqual(c1["win_pct"], c2["win_pct"], places=4)
            self.assertAlmostEqual(c1["score"], c2["score"], places=4)
            # 暗子翻棋标签绝不能泄漏真实军衔字样
            if c1["action"].kind == "flip":
                self.assertTrue(c1["label"].startswith("翻("))

        # 应用至 GUI 画布与面板，验证图层绘制与开关切换无异常
        self.app.katago_enabled.set(True)
        self.app.apply_katago_payload(res1)
        items_on = len(self.app.canvas.find_all())
        panel_txt = self.app.katago_text.get("1.0", "end").strip()
        self.assertIn("#1", panel_txt)
        self.assertIn("胜", panel_txt)

        self.app.katago_enabled.set(False)
        self.app.refresh()
        items_off = len(self.app.canvas.find_all())
        self.assertLess(items_off, items_on)

    def test_multipv6_no_faillow_ceiling_inversion_and_monotonic_wdl(self):
        """回归验证：当 #1 为唯一战术救子正手（领先 #2 逾 20 分）时，#2..#5 必须全部经全窗口精确估值，
        绝不出现零窗口 fail-hard 伪上界 (+302) 倒挂压过真实好手或劣着胜率高于 #1 的假象。
        """
        from junqi.ai import default_v3_model_path
        from junqi.hybrid_engine import HybridDecisionEngine
        from junqi.rules import COMPOSITION, Rank
        from junqi.state import Action, GameState, Piece, position_key
        from collections import Counter

        # 构造复现特征盘面（严格 50 子守恒）：蓝工兵 (3,1) 被红师长 (3,0) 盯死且四周封堵，蓝师长驻营 (2,1) 唯一正手为兑掉 (3,0)，
        # 同时蓝工兵 (6,3) 在铁道上拥有大量劣质滑行着法（曾因零窗口 fail-low 上界全部伪并列排上 #2..#5）
        bd = {
            (11, 4): Piece("r", Rank.QI, True),
            (10, 3): Piece("r", Rank.LEI, True),
            (6, 1): Piece("b", Rank.QI, True),
            (4, 4): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.SHI, True),
            (2, 3): Piece("b", Rank.PAI, True),
            (3, 0): Piece("r", Rank.SHI, True),
            (3, 1): Piece("b", Rank.GONG, True),
            (3, 2): Piece("b", Rank.LIAN, True),
            (3, 3): Piece("b", Rank.SHI, True),
            (3, 4): Piece("b", Rank.PAI, True),
            (4, 1): Piece("b", Rank.ZHA, True),
            (4, 2): Piece("r", Rank.YING, True),
            (4, 3): Piece("b", Rank.LIAN, True),
            (6, 3): Piece("b", Rank.GONG, True),
            (7, 3): Piece("r", Rank.GONG, True),
            (9, 3): Piece("r", Rank.LV, True),
            (1, 3): Piece("b", Rank.PAI, False),
            (5, 4): Piece("r", Rank.PAI, False),
            (0, 1): Piece("r", Rank.JUN, False),
        }
        on_board = Counter((pc.color, pc.rank) for pc in bd.values())
        dead_list = []
        for clr in ("r", "b"):
            for rk, total_cnt in COMPOSITION.items():
                for _ in range(max(0, total_cnt - on_board[(clr, rk)])):
                    dead_list.append(Piece(clr, rk, True))
        st = GameState(
            board=bd,
            dead=dead_list,
            seat_color={0: "b", 1: "r"},
            turn=0,
            first_flip_done=True,
            ply=84,
            quiet=3,
        )
        seen = Counter([position_key(st)])
        hyb = HybridDecisionEngine(
            model_path=default_v3_model_path(),
            tactical_depth=4, time_limit_ms=900, strategic_sims=0, device="cpu", seed=2026
        )
        eval_res = hyb.evaluate_position(st, history_counts=seen)
        self.assertEqual(eval_res["best_action"], Action("move", (2, 1), (3, 0)))

        cands = hyb.last_analysis
        self.assertGreaterEqual(len(cands), 5)
        for item in cands[:5]:
            self.assertTrue(item["exact"], f"前 5 推荐着法必须全窗口精确验证，实际 {item}")

        # 胜率必须单调不增（#1 严格对齐根盘面胜率且不低于任何次选劣着）
        for i in range(len(cands) - 1):
            self.assertGreaterEqual(
                cands[i]["win_pct"],
                cands[i + 1]["win_pct"],
                f"候选胜率发生倒挂: {cands[i]} vs {cands[i + 1]}",
            )
            self.assertGreaterEqual(cands[i]["score"], cands[i + 1]["score"])

        # 无掩护送工兵给红师长/红营长的明显恶手绝不能排进前 4
        top4_acts = {c["action"] for c in cands[:4]}
        self.assertNotIn(Action("move", (6, 3), (5, 2)), top4_acts)
        self.assertNotIn(Action("move", (6, 3), (5, 0)), top4_acts)
        self.assertNotIn(Action("move", (6, 3), (7, 0)), top4_acts)
        self.assertNotIn(Action("move", (6, 3), (8, 4)), top4_acts)

    def test_gui_visible_engines_and_pure_nn_gumbel_v7_5(self):
        """测试 GUI 面板仅展示实战引擎（移除混合智能与原生APK按钮）并将纯神经MCTS接入 V7.5 + Gumbel MCTS。"""
        from junqi.ai import NNAgent, default_v3_model_path
        from junqi.gui import DIFFICULTY_PRESETS, VISIBLE_ENGINES

        expected_vals = ("p4_hybrid", "expert", "nn")
        self.assertEqual(tuple(v for v, _ in VISIBLE_ENGINES), expected_vals)
        self.assertEqual(tuple(self.app.engine_radiobuttons.keys()), expected_vals)
        self.assertNotIn("hybrid", self.app.engine_radiobuttons)
        self.assertNotIn("apk", self.app.engine_radiobuttons)
        self.assertEqual(self.app.engine_radiobuttons["nn"].cget("text"), "纯神经MCTS")

        self.app.new_game(human_seat=0)
        self.app.ai_engine.set("nn")
        self.assertEqual(self.app._active_model_path(), default_v3_model_path())

        ag1, spec1 = self.app._get_configured_agent("nn", diff_level=1, seed=42)
        self.assertIsInstance(ag1, NNAgent)
        self.assertTrue(ag1.use_gumbel)
        self.assertTrue(ag1.mcts.use_gumbel)
        self.assertFalse(ag1.mcts.tactical_leaf_qsearch)
        self.assertEqual(ag1.simulations, DIFFICULTY_PRESETS[1]["nn_sims"])
        self.assertEqual(ag1.mcts.simulations, DIFFICULTY_PRESETS[1]["nn_sims"])
        self.assertEqual(getattr(ag1, "_model_path", None), default_v3_model_path())

        # 切换算力档位时复用同一缓存实例并同步更新模拟预算
        ag2, _ = self.app._get_configured_agent("nn", diff_level=2, seed=43)
        self.assertIs(ag1, ag2)
        self.assertEqual(ag2.simulations, DIFFICULTY_PRESETS[2]["nn_sims"])
        self.assertEqual(ag2.mcts.simulations, DIFFICULTY_PRESETS[2]["nn_sims"])

        # 真实调用纯神经 Gumbel MCTS 决策与胜率条
        scored, reached_d, elapsed_s = self.app._run_agent_decision(
            "nn", self.app.state, diff_level=1, seed=42, avoid=set(), topn=3
        )
        self.assertIsNone(reached_d)
        self.assertGreaterEqual(elapsed_s, 0.0)
        self.assertGreaterEqual(len(scored), 1)
        self.assertIn(scored[0][0], self.app.state.legal_actions())
        self.assertGreater(scored[0][1], 0.0)
        self.assertLessEqual(scored[0][1], 1.0 + 1e-6)

        r_pct, d_pct, b_pct = self.app.get_winrate()
        self.assertAlmostEqual(r_pct + d_pct + b_pct, 100.0, places=3)

        # 着法日志正确回显 Gumbel 模拟数而非搜索层数
        act0 = scored[0][0]
        self.app.do_action(act0, ai_meta={"engine": "nn", "nn_sims": spec1["nn_sims"], "elapsed_s": 0.15})
        last_log = self.app.log_lines[-1][1]
        self.assertIn(f"[Gumbel {spec1['nn_sims']}sims, 0.1s]", last_log)

