"""P1/P3/P4 战略与战术治本三大机制专项单元测试：
1. Pillar 1 (P1): 机会节点静态吃子穿透（消除鸵鸟翻棋视界漏洞）与 Python/C++ 逐位等价；
2. Pillar 2 (P3): KataGo 式动态和棋蔑视（Contempt Utility）与算力聚焦（Playout Cap Randomization）；
3. Pillar 3 (P4): C++ 战术安全走廊 + 神经网络长线战略 MCTS 真融合搜索（战术零漏算 + 战略有方向）。
"""
from __future__ import annotations

import random
import unittest

import numpy as np
import torch

from junqi.config import RuleConfig
from junqi.core_bridge import HAS_CPP_CORE
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.mcts import MCTS, compute_effective_contempt
from junqi.net import JunqiNet
from junqi.rules import Rank
from junqi.search import ExpertSearchEngine
from junqi.state import Action, GameState, Piece
from junqi.train_rl import is_high_tension_state, play_selfplay_game


class _MockContemptNet:
    """可控三分类概率桩网络：测试 MCTS 在 Contempt 下主动放弃高和棋率踱步、选择争胜路线。"""

    in_channels = 38

    def __init__(self, move_fight: Action, move_shuffle: Action):
        self.move_fight = move_fight
        self.move_shuffle = move_shuffle
        self.after_fight_key = None
        self.after_shuffle_key = None

    def predict_state(self, state: GameState, seat=None, world=None,
                      history_counts=None, device="cpu", acts=None,
                      draw_offset: float = 0.0):
        from junqi.state import position_key
        acts = acts if acts is not None else state.legal_actions()
        unif = 1.0 / max(1, len(acts))
        pol = {a: unif for a in acts}

        pk = position_key(state)
        # 注意：根走子后轮到对手 (turn != root_turn)，因此对手视角的 (win, draw, loss) 为：
        # - 消极踱步分支：我方 5% 胜 / 85% 和 / 10% 负 => 对手视角 win=0.10, draw=0.85, loss=0.05
        #   无 Contempt 时我方 Q = 0.05 - 0.10 = -0.05；
        #   开启 Contempt=0.35 时我方 U = -0.05 - 0.35*0.85 = -0.3475！
        # - 积极争胜分支：我方 30% 胜 / 20% 和 / 50% 负 => 对手视角 win=0.50, draw=0.20, loss=0.30
        #   无 Contempt 时我方 Q = 0.30 - 0.50 = -0.20（低于消极踱步）；
        #   开启 Contempt=0.35 时我方 U = -0.20 - 0.35*0.20 = -0.2700（显著高于消极踱步 -0.3475！）
        # 按蓝旅长所在列区分“右翼踱步混和区 (col==4)”与“中路推进搏杀区 (col<=3)”整棵子树：
        # 无论轮到哪一方，右翼踱步子树的和棋率恒为 85%，中路搏杀子树的和棋率仅 15%
        lv_pos = next((p for p, pc in state.board.items() if pc.color == "b" and pc.rank == Rank.LV), (6, 4))
        in_shuffle_zone = (lv_pos[1] == 4)
        if state.turn == 0:  # 对手（红方）行棋视角
            if in_shuffle_zone:
                p_win, p_draw, p_loss = 0.10, 0.85, 0.05   # 蓝胜5%, 和85%, 蓝负10%
            else:
                p_win, p_draw, p_loss = 0.50, 0.20, 0.30   # 蓝胜30%, 和20%, 蓝负50%
        else:                # 我方（蓝方）行棋视角
            if in_shuffle_zone:
                p_win, p_draw, p_loss = 0.05, 0.85, 0.10
            else:
                p_win, p_draw, p_loss = 0.30, 0.20, 0.50
        v = (p_win - p_loss) + float(draw_offset) * p_draw
        return pol, float(v)


class TestStrategicMechanisms(unittest.TestCase):

    def setUp(self):
        self.cfg = RuleConfig()

    def test_ostrich_flip_horizon_eliminated_and_cpp_bit_exact(self):
        """敌炸弹已瞄准己方裸露司令时，深层翻闲棋不得掩盖被炸亏损（且 Python/C++ 逐位等价）。"""
        board = {
            (8, 0): Piece("b", Rank.SI, True),     # 蓝司令裸露在左路铁道
            (7, 1): Piece("b", Rank.LIAN, True),   # 蓝连长占住唯一邻营
            (10, 0): Piece("r", Rank.ZHA, True),   # 红炸弹已在同列铁道就位，下步直轰 (8,0)
            (0, 2): Piece("r", Rank.PAI, False),   # 远处无关暗子（旧版翻此子会触发鸵鸟截断漏算被炸）
            (0, 3): Piece("b", Rank.PAI, False),   # 另一暗子保证剩余池非单一
            (1, 3): Piece("b", Rank.QI, True),
            (11, 3): Piece("r", Rank.QI, True),
            (6, 4): Piece("b", Rank.LV, True),
            (9, 4): Piece("r", Rank.LV, True),
        }
        st = GameState(board=board, seat_color={0: "r", 1: "b"}, turn=1,
                       first_flip_done=True, ply=40, cfg=self.cfg)
        flip_ostrich = Action("flip", (0, 2))

        py_eng = ExpertSearchEngine(
            use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False,
            use_qtt=False, seed=42
        )
        v_flip_py = py_eng._evaluate_chance_flip(st, flip_ostrich, 1, 1, -1e6, 1e6, set())
        # 未被炸前蓝方子力显著领先（司令 140 vs 炸弹 68），一旦翻闲棋让红炸弹轰掉蓝司令，分值必须暴跌至负值区
        self.assertLess(v_flip_py, -10.0, f"翻闲棋未能穿透敌炸弹轰司令亏损: {v_flip_py}")

        if HAS_CPP_CORE:
            cpp_eng = ExpertSearchEngine(
                use_cpp_eval=True, use_cpp_qsearch=True, use_cpp_search=True, seed=42
            )
            v_flip_cpp = cpp_eng._evaluate_chance_flip(st, flip_ostrich, 1, 1, -1e6, 1e6, set())
            self.assertAlmostEqual(v_flip_py, v_flip_cpp, places=7)

    def test_dynamic_contempt_curve(self):
        """验证 KataGo 动态 Contempt 在均势/中度逆风保持满额，绝境平滑退火归零。"""
        self.assertAlmostEqual(compute_effective_contempt(0.30, 0.25), 0.30)
        self.assertAlmostEqual(compute_effective_contempt(0.30, -0.45), 0.30)
        mid = compute_effective_contempt(0.30, -0.70)
        self.assertGreater(mid, 0.0)
        self.assertLess(mid, 0.30)
        self.assertAlmostEqual(compute_effective_contempt(0.30, -0.90), 0.0)
        self.assertAlmostEqual(compute_effective_contempt(0.0, 0.0), 0.0)

    def test_mcts_contempt_rejects_draw_shuffling(self):
        """开启 Contempt 后，MCTS 必须拒绝高和棋率踱步分支而选择高胜率搏杀分支。"""
        from junqi.state import position_key
        board = {
            (6, 4): Piece("b", Rank.LV, True),
            (1, 3): Piece("b", Rank.QI, True),
            (11, 3): Piece("r", Rank.QI, True),
            (10, 0): Piece("r", Rank.SHI, True),
        }
        st = GameState(board=board, seat_color={0: "r", 1: "b"}, turn=1,
                       first_flip_done=True, ply=30, cfg=self.cfg)
        a_shuffle = Action("move", (6, 4), (7, 4))
        a_fight = Action("move", (6, 4), (6, 3))
        mock_net = _MockContemptNet(move_fight=a_fight, move_shuffle=a_shuffle)
        mock_net.after_shuffle_key = position_key(st.apply(a_shuffle))
        mock_net.after_fight_key = position_key(st.apply(a_fight))

        # Contempt=0.0 时：踱步 (-0.05) > 搏杀 (-0.20)，选踱步
        mcts_passive = MCTS(mock_net, simulations=80, c_puct=0.6, batch_size=1, contempt=0.0)
        act0, _, _, _, _ = mcts_passive.search(
            st, temperature=1e-3, add_noise=False, rng=random.Random(7), allowed_actions={a_shuffle, a_fight}
        )
        self.assertEqual(act0, a_shuffle)

        # Contempt=0.35 时：搏杀 (-0.27) > 踱步 (-0.3475)，主动选搏杀！
        mcts_fight = MCTS(mock_net, simulations=80, c_puct=0.6, batch_size=1, contempt=0.35)
        act1, _, _, _, _ = mcts_fight.search(
            st, temperature=1e-3, add_noise=False, rng=random.Random(7), allowed_actions={a_shuffle, a_fight}
        )
        self.assertEqual(act1, a_fight)

    def test_playout_cap_randomization_keeps_pure_value_labels(self):
        """验证焦点深算采样仅将深算步写入 Policy 池，且终局 Value 标签严格保持客观 {0,1,2}。"""
        net = JunqiNet(in_channels=38, num_blocks=1, channels=16)
        net.eval()
        p_samps, _v_samps, pub_v_samps, rec = play_selfplay_game(
            net, sims=2, focal_sims=6, focal_prob=0.35, contempt=0.25,
            curriculum_prob=1.0, resign_enabled=False, seed=2026
        )
        self.assertGreater(rec["plies"], 0)
        # 焦点采样只收录约 35%~70% 步进入 Policy 池，少于或等于全量 Value 根样本
        if pub_v_samps:
            self.assertLessEqual(len(p_samps), len(pub_v_samps))
            for _arr, z_cls, _phase, is_world in pub_v_samps:
                self.assertIn(z_cls, (0, 1, 2))
                self.assertEqual(is_world, 0)

    def test_high_tension_detector_is_public_only(self):
        """验证高张力检测仅依赖已翻明子，暗子炸弹/暗子司令绝不触发泄漏。"""
        st_dark = GameState(board={
            (8, 0): Piece("b", Rank.SI, False),
            (10, 0): Piece("r", Rank.ZHA, False),
            (1, 3): Piece("b", Rank.QI, True),
            (11, 3): Piece("r", Rank.QI, True),
        }, seat_color={0: "r", 1: "b"}, turn=1, first_flip_done=True, cfg=self.cfg)
        self.assertFalse(is_high_tension_state(st_dark))

        st_open = st_dark.copy()
        st_open.board[(8, 0)] = Piece("b", Rank.SI, True)
        st_open.board[(10, 0)] = Piece("r", Rank.ZHA, True)
        self.assertTrue(is_high_tension_state(st_open))

    def test_hybrid_corridor_blocks_tactical_blunder_and_runs_strategic_mcts(self):
        """验证双阶段混合引擎：C++ 安全走廊死锁送司令败着，且走廊内正常执行战略 MCTS。"""
        board = {
            (6, 2): Piece("r", Rank.JUN, True),
            (5, 1): Piece("b", Rank.ZHA, True),   # 威胁 (5,2)
            (10, 1): Piece("r", Rank.PAI, True),
            (1, 1): Piece("b", Rank.PAI, True),
            (0, 1): Piece("b", Rank.QI, True),
            (11, 1): Piece("r", Rank.QI, True),
        }
        st = GameState(board=board, seat_color={0: "r", 1: "b"}, turn=0,
                       first_flip_done=True, cfg=self.cfg)
        eng = HybridDecisionEngine(
            model_path=None, device="cpu", tactical_depth=2,
            strategic_sims=24, contempt=0.28, seed=42
        )
        best = eng.select_action(st)
        self.assertNotEqual(best, Action("move", (6, 2), (5, 2)))
        self.assertEqual(eng.last_completed_depth, 2)
        self.assertGreaterEqual(eng.last_mcts_sims, 16)

    def test_bomb_never_suicides_into_platoon_but_defends_flag(self):
        """验证前期炸弹被排长贴身围困时绝不主动自爆碰排长，但敌工兵威胁军旗时必定果断护旗。"""
        from junqi.search import is_unfavorable_bomb_trade
        from junqi.state import deal

        st = deal(random.Random(42), self.cfg)
        st.seat_color = {0: "b", 1: "r"}
        st.first_flip_done = True
        st.turn = 1
        st.ply = 13
        b = dict(st.board)
        orig_z, orig_p = b[(0, 1)], b[(0, 2)]
        sw_z = sw_p = False
        for p, pc in list(b.items()):
            if p in ((0, 1), (0, 2)):
                continue
            if not sw_z and pc.color == "r" and pc.rank == Rank.ZHA:
                b[p] = orig_z
                sw_z = True
            elif not sw_p and pc.color == "b" and pc.rank == Rank.PAI:
                b[p] = orig_p
                sw_p = True
        b[(0, 1)] = Piece("r", Rank.ZHA, True)
        b[(0, 2)] = Piece("b", Rank.PAI, True)
        st.board = b

        suicide_act = Action("move", (0, 1), (0, 2))
        self.assertTrue(is_unfavorable_bomb_trade(st, suicide_act))

        exp = ExpertSearchEngine(seed=42)
        best_exp, _, _ = exp.search(st, max_depth=2, time_limit_ms=600)
        self.assertNotEqual(best_exp, suicide_act)

        hyb = HybridDecisionEngine(
            model_path=None, device="cpu", tactical_depth=2,
            strategic_sims=32, seed=42
        )
        best_hyb = hyb.select_action(st)
        self.assertNotEqual(best_hyb, suicide_act)
        self.assertTrue(len(hyb.last_analysis) >= 2)

        # 紧急护旗豁免：红地雷全清，敌工兵一步可扛红军旗 (0,1)，红炸弹 (0,3) 必须豁免并击杀工兵
        st_flag = GameState(board={
            (0, 1): Piece("r", Rank.QI, True),
            (0, 2): Piece("b", Rank.GONG, True),
            (0, 3): Piece("r", Rank.ZHA, True),
            (11, 1): Piece("b", Rank.QI, True),
            (5, 0): Piece("r", Rank.PAI, False),
            (5, 4): Piece("b", Rank.PAI, False),
        }, dead=tuple([Piece("r", Rank.LEI, True)] * 3),
           seat_color={0: "b", 1: "r"}, turn=1, first_flip_done=True, cfg=self.cfg)
        save_flag_act = Action("move", (0, 3), (0, 2))
        self.assertFalse(is_unfavorable_bomb_trade(st_flag, save_flag_act))
        self.assertEqual(hyb.select_action(st_flag), save_flag_act)

    def test_mcts_single_move_prior_bounded(self):
        """验证单合法走子面对大量暗子时，balance_move_flip_priors 不会将其强行抬升至 55%。"""
        board = {
            (0, 1): Piece("r", Rank.ZHA, True),
            (0, 2): Piece("b", Rank.PAI, True),
        }
        for r in range(2, 6):
            for c in range(5):
                if (r, c) not in ((2, 1), (2, 3), (3, 2), (4, 1), (4, 3)):
                    board[(r, c)] = Piece("r" if (r + c) % 2 == 0 else "b", Rank.LIAN, False)
        st = GameState(board=board, seat_color={0: "b", 1: "r"}, turn=1,
                       first_flip_done=True, cfg=self.cfg)
        net = JunqiNet(in_channels=38, num_blocks=1, channels=16)
        net.eval()
        mcts = MCTS(net, simulations=8, batch_size=1, balance_move_flip_priors=True)
        holder = []
        mcts.search(st, rng=random.Random(7), _debug_out_root=holder)
        mv_edge = holder[0].children[Action("move", (0, 1), (0, 2))]
        self.assertLessEqual(mv_edge.prior, 0.20)

    def test_safe_camp_outstrike_ranks_first_over_quiet_camp_move(self):
        """验证安全出营吃子（军长吃团长、司令吃军长）不会被假扣弃营断崖分或延迟翻棋截断压制。"""
        import json
        import os
        from collections import Counter
        from junqi.state import deal, position_key

        gpath = "games/game_20261124_020547.json"
        if not os.path.exists(gpath):
            self.skipTest("复盘文件不存在")
        with open(gpath, "r", encoding="utf-8") as f:
            rec = json.load(f)
        st = deal(random.Random(rec["seed"]), self.cfg)
        seen = Counter([position_key(st)])
        snaps = {}
        for m in rec["moves"]:
            act = Action(m["kind"], tuple(m["frm"]), tuple(m["to"]) if m["to"] else None)
            st = st.apply(act)
            seen[position_key(st)] += 1
            if st.ply in (44, 68):
                snaps[st.ply] = (st.copy(), Counter(seen))

        eng = ExpertSearchEngine(seed=42)
        a44, _, _ = eng.search(snaps[44][0], max_depth=3, time_limit_ms=1200)
        self.assertEqual(a44, Action("move", (2, 3), (1, 4)))

        a68, _, _ = eng.search(snaps[68][0], max_depth=3, time_limit_ms=1200)
        self.assertEqual(a68, Action("move", (2, 1), (2, 0)))


if __name__ == "__main__":
    unittest.main()
