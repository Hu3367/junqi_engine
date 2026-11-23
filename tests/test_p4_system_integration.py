"""P4 系统集成专项验收单测：
1. P4.2 强混合引擎（全明子走法覆盖防工兵偷旗 + 根 PVS/Star1 等价加速 + 相对对数先验防饱和）；
2. P4.3 GUI 全模式校准胜率条、玩家认输与智能求和/主动认输纯判定；
3. P4.4 训练自动熔断器 (check_circuit_breaker) 与晋升 Value 硬否决门。
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import unittest

from junqi.ai import HybridAgent, default_play_model_path
from junqi.config import RuleConfig
from junqi.gui import decide_draw_offer, evaluate_ai_proactive_endgame
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.rules import Rank
from junqi.state import Action, GameState, Piece, deal
from junqi.train_rl import check_circuit_breaker, decide_promotion


class TestP4StrongHybridEngine(unittest.TestCase):

    def setUp(self):
        self.cfg = RuleConfig()

    def test_default_play_model_points_to_healthy_p3_checkpoint(self):
        mp = default_play_model_path()
        self.assertTrue(os.path.exists(mp), f"默认实战模型不存在: {mp}")
        self.assertIn(
            os.path.basename(mp),
            ("p3_selfplay_best.pt", "best.pt", "dual_distill_v1.pt", "value_v5_scalar.pt"),
        )

    def test_railway_flag_block_never_pruned_under_small_topk(self):
        """回归守卫（解决 hybrid2 vs expert2 1:9 被偷旗根因）：
        敌方工兵在铁路 (5,1) 直瞄我方底线入口 (10,1) -> (11,1) 军旗（三雷已清），
        我方连长在 (9,2) 必须平一步到铁路 (9,1) 堵死工兵长途偷旗线（静步，非吃子、非进营、自身未受威胁）。
        即使 top_k=2 极小时，全明子走法覆盖也必须保住该救命封锁步！
        """
        dead = [Piece("r", Rank.LEI, True)] * 3 + [Piece("b", Rank.LEI, True)] * 3
        board = {
            (11, 1): Piece("r", Rank.QI, True),    # 红方军旗在大本营 (11,1)
            (10, 1): Piece("r", Rank.PAI, False),  # 假若 (10,1) 为空，工兵沿 col=1 铁路直达 (10,1) 下一手拔旗
            (9, 2): Piece("r", Rank.LIAN, True),   # 红连长可走静步 (9,2)->(9,1) 封锁 col=1？注：col=0/4 为纵铁
            (0, 1): Piece("b", Rank.QI, True),
        }
        # 标准纵铁在 col=0 与 col=4：设红军旗在 (11,1)，蓝工兵在 (1,0) 沿西侧纵铁飞至 (10,0) 再拐底铁/进 (11,1)
        board = {
            (11, 1): Piece("r", Rank.QI, True),
            (1, 0): Piece("b", Rank.GONG, True),   # 蓝工兵可飞跃空纵铁直达 (10,0) 威胁 (11,1) 或直接飞至邻格
            (10, 2): Piece("r", Rank.SHI, True),   # 红师长在公路 (10,2)，可下移或左移至 (10,1) 护旗！
            (6, 4): Piece("r", Rank.PAI, True),    # 远处多给十几个合法走法干扰 Top-K
            (5, 4): Piece("r", Rank.LIAN, True),
            (0, 3): Piece("b", Rank.QI, True),
        }
        st = GameState(board=board, dead=dead, seat_color={0: "r", 1: "b"},
                       turn=0, first_flip_done=True, ply=60, quiet=0, cfg=self.cfg)

        # (10,0) 与 (11,1) 不直连，蓝工兵可飞到 (11,0)（底排铁路！），下一手 (11,0)->(11,1) 拔红旗！
        # 红师长从 (10,2) 走到 (10,1) 或 (11,0) 附近拦截，避免两步被拔旗败北
        h_agent = HybridAgent(search_depth=3, top_k=2, device="cpu", seed=7)
        p4_eng = HybridDecisionEngine(candidate_k=2, tactical_depth=3, device="cpu", seed=7)

        act_h = h_agent.select_action(st)
        act_p4 = p4_eng.select_action(st)
        for name, act in (("HybridAgent", act_h), ("HybridDecisionEngine", act_p4)):
            s1 = st.apply(act)
            # 蓝工兵飞 (11,0) 叫杀后，红方必须来得及吃掉或封死工兵，不至于强制丢旗
            sc = p4_eng.engine._negamax(s1, 2, 1, -1_000_000.0, 1_000_000.0, set())
            self.assertLess(sc, 500_000.0, f"{name} 在 top_k=2 下漏防工兵偷旗: 选了 {act}, 敌方评分={sc}")

    def test_pvs_fast_path_matches_exact_best_action(self):
        """验证 HybridDecisionEngine 单步 PVS/Star1 剪枝快路径与全窗口 evaluate_position 最优动作严格一致。"""
        eng = HybridDecisionEngine(tactical_depth=2, device="cpu", seed=123, prior_weight=0.5)
        rng = random.Random(2026)
        for i in range(4):
            st = deal(rng, self.cfg)
            for _ in range(12 + i * 8):
                acts = st.legal_actions()
                if not acts or st.is_terminal():
                    break
                st = st.apply(rng.choice(acts))
            if st.is_terminal() or len(st.legal_actions()) <= 1:
                continue
            exact_best = eng.evaluate_position(st)["best_action"]
            fast_best = eng.choose_actions(st, topn=1)[0][0]
            self.assertEqual(fast_best, exact_best)


class TestP4GuiSmartEndgameAndWinrate(unittest.TestCase):

    def test_smart_draw_and_proactive_resign_pure_functions(self):
        # AI 大优拒绝求和
        ok, _ = decide_draw_offer(ai_win_pct=68.0, draw_pct=22.0, ai_loss_pct=10.0, ai_expert_score=140.0)
        self.assertFalse(ok)
        # 均势高和率接受求和
        ok2, _ = decide_draw_offer(ai_win_pct=20.0, draw_pct=62.0, ai_loss_pct=18.0, ai_expert_score=5.0)
        self.assertTrue(ok2)
        # AI 劣势接受求和
        ok3, _ = decide_draw_offer(ai_win_pct=12.0, draw_pct=30.0, ai_loss_pct=58.0, ai_expert_score=-120.0)
        self.assertTrue(ok3)

        # AI 连续 3 次绝境才触发主动认输
        streak = 0
        for step in range(1, 4):
            kind, streak = evaluate_ai_proactive_endgame(
                ply=60, quiet=10, ai_win_pct=2.0, draw_pct=8.0, ai_loss_pct=90.0,
                ai_expert_score=-380.0, lost_streak=streak, draw_already_offered=False,
            )
            self.assertEqual(kind, "resign" if step == 3 else "none")

        # 连续 40 步无吃子且高和率触发一次主动提和
        kind_d, _ = evaluate_ai_proactive_endgame(
            ply=120, quiet=44, ai_win_pct=15.0, draw_pct=68.0, ai_loss_pct=17.0,
            ai_expert_score=12.0, lost_streak=0, draw_already_offered=False,
        )
        self.assertEqual(kind_d, "offer_draw")

    def test_gui_winrate_and_resign_in_isolated_subprocess(self):
        code = (
            "import tkinter as tk\n"
            "from junqi.gui import GuiApp\n"
            "root = tk.Tk(); root.withdraw()\n"
            "app = GuiApp(root, interactive_prompts=False)\n"
            "for mode in ('expert', 'hybrid', 'p4_hybrid'):\n"
            "    app.ai_engine.set(mode)\n"
            "    r, d, b = app.get_winrate()\n"
            "    assert abs((r + d + b) - 100.0) < 1e-3, (mode, r, d, b)\n"
            "assert app.resign_game(confirm=False) is True\n"
            "assert app.state.winner == 1 - app.human_seat\n"
            "assert app.state.win_reason == 'resign'\n"
            "root.destroy()\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, msg=f"GUI 子进程测试失败:\n{proc.stderr}")


class TestP4CircuitBreakerAndValueVeto(unittest.TestCase):

    def test_circuit_breaker_trips_on_all_defined_hazards(self):
        base_h = {"balanced_acc": 0.48, "mae": 0.49, "auc": 0.80}
        good_h = {"balanced_acc": 0.475, "mae": 0.495, "auc": 0.80,
                  "pred_counts": {"Win": 1800, "Draw": 5500, "Loss": 2000}}

        # 正常健康轮不触发
        tripped, trigs, warns, st1 = check_circuit_breaker(
            loss_vals=(3.0, 2.5, 0.5, 0.001),
            reason_mix={"immobilized": 0.5, "no_capture": 0.47, "repetition": 0.03},
            decisive_games=32, n_games=64,
            mix_dev_pp={"best": 2.0, "expert": -2.0},
            health=good_h, baseline_health=base_h,
        )
        self.assertFalse(tripped)
        self.assertEqual(trigs, [])
        self.assertEqual(warns, [])

        # 连续两轮 repetition >= 5% 触发熔断
        t_rep1, _, w_rep1, st_rep1 = check_circuit_breaker(
            loss_vals=(3.0, 2.5, 0.5), reason_mix={"repetition": 0.06},
            decisive_games=20, n_games=64, mix_dev_pp={}, health=good_h, baseline_health=base_h,
        )
        self.assertFalse(t_rep1)
        self.assertEqual(len(w_rep1), 1)
        t_rep2, trigs_rep2, _, _ = check_circuit_breaker(
            loss_vals=(3.0, 2.5, 0.5), reason_mix={"repetition": 0.055},
            decisive_games=20, n_games=64, mix_dev_pp={}, health=good_h,
            baseline_health=base_h, prev_state=st_rep1,
        )
        self.assertTrue(t_rep2)
        self.assertTrue(any("连续两轮" in s for s in trigs_rep2))

        # MAE 恶化 > 0.05 或 单类占比 >= 90% 或 大样本对手占比偏差 > 10pp 均触发熔断
        bad_h = {"balanced_acc": 0.41, "mae": 0.56, "auc": 0.72,
                 "pred_counts": {"Win": 100, "Draw": 9100, "Loss": 100}}
        t_bad, trigs_bad, _, _ = check_circuit_breaker(
            loss_vals=(float("nan"), 2.5, 0.5), reason_mix={"repetition": 0.12},
            decisive_games=0, n_games=160, mix_dev_pp={"expert": -14.5},
            health=bad_h, baseline_health=base_h, prev_state={"zero_decisive": True},
        )
        self.assertTrue(t_bad)
        self.assertGreaterEqual(len(trigs_bad), 6)

    def test_decide_promotion_vetoes_unhealthy_value_head(self):
        strong_stage_stats = {
            "opening": {"wins": 70, "draws": 20, "losses": 10},
            "midgame": {"wins": 70, "draws": 20, "losses": 10},
            "endgame": {"wins": 70, "draws": 20, "losses": 10},
            "overall": {"wins": 210, "draws": 60, "losses": 30},
        }
        bad_value = {"balanced_acc": 0.48, "mae": 0.58, "auc": 0.75, "collapse_warning": False}
        ok, reason = decide_promotion(strong_stage_stats, value_health=bad_value)
        self.assertFalse(ok)
        self.assertIn("Value 健康度硬门槛否决", reason)


class TestP4OpeningCampAndShuttleFixes(unittest.TestCase):
    """P4 开局实战修复守卫：同类分组先验防翻棋稀释、防单子营间往复互窜、占边营锁口翻棋。"""

    def test_idle_camp_shuttle_blocks_pingpong_but_allows_relay_and_block(self):
        from junqi.search import is_idle_camp_shuttle

        st = deal(random.Random(325009501))
        st = st.apply(Action("flip", (7, 2)))
        st = st.apply(Action("flip", (4, 2)))
        st = st.apply(Action("move", (7, 2), (7, 3)))
        st = st.apply(Action("move", (4, 2), (3, 2)))
        # 此时蓝排长孤坐 (3,2)，周围无友军接应、目标 (2,1) 无敌军窥伺 -> 属无效营间互窜
        self.assertTrue(is_idle_camp_shuttle(st, Action("move", (3, 2), (2, 1))))

        # 腾笼换鸟场景：红旅长在 (7,3)，且 (6,3) 翻出己方红团长等待补位 -> 滑入中营 (8,2) 合法放行
        st_relay = st.apply(Action("flip", (6, 3)))  # (6,3) 为红团长，轮到蓝走一步翻棋后回到红
        st_relay = st_relay.apply(Action("flip", (3, 3)))
        self.assertFalse(is_idle_camp_shuttle(st_relay, Action("move", (7, 3), (8, 2))))

    def test_opening_prefers_side_camp_and_zero_leak_lock_flips(self):
        from junqi.search import ExpertSearchEngine

        # 1. 首枚明子在 (7,2) 与 (4,2) 均应优先进驻边营支点而非孤钻中营
        st = deal(random.Random(325009501))
        st = st.apply(Action("flip", (7, 2)))
        st = st.apply(Action("flip", (4, 2)))
        p4 = HybridDecisionEngine(model_path=default_play_model_path(), tactical_depth=3, device="cpu")
        act_seat0 = p4.select_action(st)
        self.assertEqual(act_seat0.kind, "move")
        self.assertIn(act_seat0.to, ((7, 1), (7, 3)), f"首子应优先进边营支点，实际: {act_seat0}")

        st_b = st.apply(act_seat0)
        act_seat1 = p4.select_action(st_b)
        self.assertEqual(act_seat1.kind, "move")
        self.assertIn(act_seat1.to, ((4, 1), (4, 3)), f"后手首子也应优先进边营支点，实际: {act_seat1}")

        # 2. 占住边营 (4,3) 后，锁口格 (5,3)/(4,4)/(5,4) 排序优先级必须高于漏口格 (3,3)
        st_lock = st_b.apply(Action("move", (4, 2), (4, 3)))
        st_lock = st_lock.apply(Action("flip", (6, 3)))  # 轮回 seat 1
        eng = ExpertSearchEngine()
        s_lock = eng._score_action(Action("flip", (5, 3)), st_lock, 0, None)
        s_leak = eng._score_action(Action("flip", (3, 3)), st_lock, 0, None)
        self.assertGreater(s_lock, s_leak + 30_000.0, "零空营暴露的锁口翻棋必须显著高于漏口翻棋")

    def test_user_game_ply7_no_longer_camp_shuttles(self):
        """复现用户实战 game_20261123_120402.json 第 7 手：严禁再走 (3,2)->(2,1) 营间折返。"""
        st = deal(random.Random(325009501))
        prefix = [
            Action("flip", (7, 2)),
            Action("flip", (4, 2)),
            Action("move", (7, 2), (7, 3)),
            Action("move", (4, 2), (3, 2)),
            Action("flip", (6, 3)),
            Action("flip", (3, 3)),
            Action("move", (3, 3), (4, 3)),
        ]
        for a in prefix:
            st = st.apply(a)
        p4 = HybridDecisionEngine(model_path=default_play_model_path(), tactical_depth=3, device="cpu")
        chosen = p4.select_action(st)
        self.assertEqual(chosen.kind, "flip", f"第 7 手应翻棋拓荒而非营间折返，实际: {chosen}")


class TestV3DualTrack62ChAndValueFusion(unittest.TestCase):
    """路线 A/B 双线并行底座守卫：62 通道记牌双轨兼容 + 12x128 扩容载入 + 混合引擎后继 Value 融合。"""

    def test_62ch_card_counting_encoder_and_net_roundtrip(self):
        import tempfile
        import numpy as np
        import torch
        from junqi.encoder import NUM_CHANNELS, NUM_CHANNELS_V3, encode_state_np
        from junqi.net import JunqiNet

        st = deal(random.Random(20261123))
        st = st.apply(Action("flip", (7, 2)))
        st = st.apply(Action("flip", (4, 2)))
        a38 = encode_state_np(st, in_channels=NUM_CHANNELS)
        a62 = encode_state_np(st, in_channels=NUM_CHANNELS_V3)
        self.assertEqual(a38.shape, (38, 12, 5))
        self.assertEqual(a62.shape, (62, 12, 5))
        np.testing.assert_array_equal(a38, a62[:38])
        # 62 通道记牌先验必须在 [0, 1] 范围内且包含有效非零编制信息
        self.assertTrue(float(a62[38:].min()) >= 0.0 and float(a62[38:].max()) <= 1.0)
        self.assertGreater(float(a62[38:].sum()), 10.0)

        # 验证 62ch 12x128 JunqiNet 保存与 load_from_file 自描述推断，及 38ch 基座对 62ch 输入的自动裁剪兼容
        with tempfile.TemporaryDirectory() as tmp:
            p62 = os.path.join(tmp, "v3_62ch.pt")
            net62 = JunqiNet(in_channels=62, num_blocks=12, channels=128, scalar_skip=True)
            net62.save(p62)
            loaded = JunqiNet.load_from_file(p62, device="cpu")
            self.assertEqual(loaded.in_channels, 62)
            self.assertEqual(len(loaded.blocks), 12)
            self.assertEqual(loaded.in_conv[0].out_channels, 128)
            self.assertTrue(loaded.scalar_skip)
            pol, val = loaded.predict_state(st, device="cpu")
            self.assertGreater(len(pol), 0)
            self.assertTrue(-1.0 <= val <= 1.0)

            net38 = JunqiNet(in_channels=38, num_blocks=2, channels=32, scalar_skip=True)
            x62_t = torch.from_numpy(a62).unsqueeze(0)
            logits38, v38 = net38(x62_t)
            self.assertEqual(logits38.shape, (1, 3650))
            self.assertEqual(v38.shape, (1, 3))

    def test_hybrid_afterstate_value_fusion_zero_mean_bounded(self):
        st = deal(random.Random(20261123))
        for a in (Action("flip", (7, 2)), Action("flip", (4, 2))):
            st = st.apply(a)
        p4 = HybridDecisionEngine(
            model_path=default_play_model_path(), tactical_depth=2,
            value_weight=0.5, value_scale=8.0, device="cpu",
        )
        moves = [a for a in st.legal_actions() if a.kind == "move"]
        nxt_map = {a: st.apply(a) for a in moves}
        bonuses = p4._compute_afterstate_value_bonuses(st, nxt_map)
        self.assertEqual(len(bonuses), len(moves))
        self.assertAlmostEqual(sum(bonuses.values()) / len(bonuses), 0.0, places=5)
        for v in bonuses.values():
            self.assertLessEqual(abs(v), 4.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
