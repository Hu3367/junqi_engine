"""P1/P2/P3/P4 破和闭环前置接口综合单测：
1. sapper_escort 赛道 50 子守恒、护雷守军驱离压迫与工兵安全通道双端（Python/C++）逐位一致；
2. label_teacher 微战区采样覆盖全部 7 条赛道（含 encirclement_2v1 / simplify_3v2 / sapper_escort）；
3. train_rl 和棋尾段 Policy 截断（过滤 quiet >= draw_policy_max_quiet，保留 Value 客观 0.0）与不对称破和仅采主侧 Policy；
4. play_game 与 play_selfplay_game 真死和提前终止（对真实死局在 quiet>=16 提前截停，对可降维 3v2 绝不误杀）；
5. analysis.describe_dead_draw_reason 中文判据映射完整可读。
"""
from __future__ import annotations

import random
import unittest

import numpy as np

from junqi.analysis import describe_dead_draw_reason, is_dead_draw
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, eval_expert_auto, make_cpp_weights
from junqi.eval_expert import evaluate_expert
from junqi.micro_sandbox import ALL_MICRO_TRACKS, BREAKTHROUGH_TRACKS, gen_micro_scenario, make_conserved_state
from junqi.p2_dual_distill import generate_micro_teacher_positions
from junqi.rules import Rank
from junqi.selfplay import play_game
from junqi.state import Piece
from junqi.train_rl import play_selfplay_game


class _DummyUniformNet:
    in_channels = 38

    def predict_state(self, state, seat, device="cpu", world=None, history_counts=None):
        acts = state.legal_actions()
        p = 1.0 / max(1, len(acts))
        return {a: p for a in acts}, 0.0

    def predict_batch(self, items, device="cpu"):
        return [self.predict_state(it[0], it[1], device=device) for it in items]


class TestDrawMitigationPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = RuleConfig()

    def test_sapper_escort_conservation_and_guard_clearance_gradient(self):
        """sapper_escort 满足 50 子守恒与双端逐位一致，且驱离护雷守军+开通工兵安全通道评分显著更高。"""
        rng = random.Random(20261125)
        cw = make_cpp_weights(EvalWeights()) if HAS_CPP_CORE else None
        for _ in range(12):
            st = gen_micro_scenario("sapper_escort", rng, self.cfg)
            self.assertEqual(len(st.board) + len(st.dead), 50)
            self.assertFalse(st.is_terminal())
            if cw is not None:
                for seat in (0, 1):
                    self.assertAlmostEqual(
                        evaluate_expert(st, seat),
                        eval_expert_auto(st, seat, None, False, cpp_w=cw),
                        places=10,
                    )

        # 构造对照：同一盘面下，“红工兵直瞄无守军敌雷” vs “敌连长贴雷看守 + 红工兵远滞底线”
        b_guarded = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.LIAN, True),  # 贴靠 (1,1) 护雷
            (9, 0): Piece("r", Rank.SI, True),
            (10, 0): Piece("r", Rank.GONG, True),
        }
        b_open = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (6, 4): Piece("b", Rank.LIAN, True),  # 守军远离敌雷
            (2, 0): Piece("r", Rank.SI, True),    # 重兵已压上
            (1, 0): Piece("r", Rank.GONG, True),  # 工兵直瞄无守敌雷 (1,1)
        }
        st_guarded = make_conserved_state(b_guarded, ply=100, quiet=2, cfg=self.cfg)
        st_open = make_conserved_state(b_open, ply=100, quiet=2, cfg=self.cfg)
        self.assertGreater(
            evaluate_expert(st_open, 0),
            evaluate_expert(st_guarded, 0) + 12.0,
            "清离护雷守军并建立工兵直瞄无守敌雷通道必须具备显著正势能",
        )

    def test_all_seven_micro_tracks_in_teacher_generator(self):
        self.assertEqual(len(ALL_MICRO_TRACKS), 7)
        for tr in BREAKTHROUGH_TRACKS:
            self.assertIn(tr, ALL_MICRO_TRACKS)
        recs = generate_micro_teacher_positions(14, seed=2026, rollout_max_plies=2)
        self.assertEqual(len(recs), 14)

    def test_draw_policy_tail_truncation_preserves_objective_value(self):
        """和棋局截断 quiet >= draw_policy_max_quiet 的 Policy 尾部，同时保留 Value 池客观 0.0 样本。"""
        # 构造 1v1 同级死和残局，用极短限步强制判和
        board = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.LV, True),
            (8, 2): Piece("r", Rank.LV, True),
        }
        st0 = make_conserved_state(board, ply=120, quiet=0, cfg=RuleConfig(no_capture_draw_plies=14, repetition_draw_count=10))
        net = _DummyUniformNet()

        # 使用自定义小盘循环直接校验 play_selfplay_game（通过 early_dead_draw=False 让其走满 no_capture=14）
        from unittest.mock import patch
        with patch("junqi.train_rl.deal", return_value=st0):
            p_tight, _v_t, pub_v_t, rec_t = play_selfplay_game(
                net, sims=2, device="cpu",
                cfg=RuleConfig(no_capture_draw_plies=14, repetition_draw_count=10),
                seed=7, resign_enabled=False,
                draw_policy_max_quiet=4, quiet_tail_cutoff=60, early_dead_draw=False,
            )
        self.assertEqual(rec_t["winner"], -1)
        self.assertGreater(rec_t["dropped_draw_policy"], 0, "和棋局应明确滤除 quiet>=4 的尾段 Policy 步")
        self.assertLessEqual(len(p_tight), 4, f"截断阈值=4 时仅应保留 quiet<4 的 Policy 步，实际={len(p_tight)}")
        self.assertGreater(len(pub_v_t), len(p_tight), "Value 池应保留完整的客观 0.0 样本不被 Policy 截断误删")
        for _arr, z_cls, _ph, _iw in pub_v_t:
            self.assertEqual(z_cls, 1, "和棋局 Value 样本标签必须严格为客观 1 (Draw=0.0)")

    def test_early_dead_draw_triggers_only_on_true_structural_deadlock(self):
        """真死和在 quiet>=16 提前终止为 dead_draw，而 3v2 胜势残局绝不触发真死和提前终止。"""
        # 1. 真死和：1v1 同级无工兵残局，quiet=16 起步
        b_dead = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.LV, True),
            (8, 2): Piece("r", Rank.LV, True),
        }
        st_dead = make_conserved_state(b_dead, ply=140, quiet=16, cfg=self.cfg)
        rec = play_game("expert2", "expert2", seed=1, cfg=self.cfg, init_state=st_dead, early_dead_draw=True)
        self.assertEqual(rec["winner"], -1)
        self.assertEqual(rec["reason"], "dead_draw")
        self.assertEqual(rec["plies"], 140, "真死和应在 quiet=16 立即提前终止，省去 54 步空转")
        self.assertIn("dead_draw_detail", rec)
        self.assertTrue(len(describe_dead_draw_reason(rec["dead_draw_detail"])) >= 8)

        # 2. 非死和：3v2 (SI+LV+LV vs 双营 LV+LV) quiet=16 起步绝不提前判死和
        b_3v2 = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.LV, True), (4, 3): Piece("b", Rank.LV, True),
            (3, 2): Piece("r", Rank.SI, True), (5, 0): Piece("r", Rank.LV, True), (7, 1): Piece("r", Rank.LV, True),
        }
        st_3v2 = make_conserved_state(b_3v2, ply=140, quiet=16, cfg=self.cfg)
        self.assertFalse(is_dead_draw(st_3v2, ignore_quiet_limit=True)[0])

    def test_asymmetric_breakout_records_only_candidate_policy(self):
        """不对称破和模式 (opp_sims < sims) 仅采集主训练侧 (seat=0) 的高模拟 Policy，杜绝低模拟对手噪声入池。"""
        board = {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (2, 1): Piece("b", Rank.LV, True),
            (3, 2): Piece("r", Rank.SI, True), (1, 0): Piece("r", Rank.SHI, True),
        }
        st0 = make_conserved_state(board, ply=120, quiet=0, cfg=RuleConfig(no_capture_draw_plies=10, repetition_draw_count=10))
        net = _DummyUniformNet()
        from unittest.mock import patch
        with patch("junqi.train_rl.deal", return_value=st0):
            p_asym, v_asym, pv_asym, _rec = play_selfplay_game(
                net, sims=6, opp_sims=2, opp_contempt=0.0, device="cpu",
                cfg=RuleConfig(no_capture_draw_plies=10, repetition_draw_count=10),
                seed=9, resign_enabled=False, collect_value=False,
                draw_policy_max_quiet=0, early_dead_draw=False,
            )
            p_sym, _v_s, _pv_s, _rec2 = play_selfplay_game(
                net, sims=4, opp_sims=None, device="cpu",
                cfg=RuleConfig(no_capture_draw_plies=10, repetition_draw_count=10),
                seed=9, resign_enabled=False, collect_value=False,
                draw_policy_max_quiet=0, early_dead_draw=False,
            )
        self.assertEqual(len(v_asym), 0)
        self.assertEqual(len(pv_asym), 0)
        self.assertGreater(len(p_asym), 0)
        self.assertLessEqual(len(p_asym), (len(p_sym) + 1) // 2 + 1)


if __name__ == "__main__":
    unittest.main()
