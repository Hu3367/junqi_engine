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
