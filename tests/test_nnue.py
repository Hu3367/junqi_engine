"""Tier 3（Batch 52）C++ 嵌入式超轻量纯公共态稀疏 NNUE 单元测试：
1. 三端特征提取 100% 逐位对齐（Python GameState vs C++ ExpertState vs 62ch 向量化反演）；
2. 零暗子身份泄漏硬约束（随机重排场上全部未翻暗子底牌，Python 与 C++ NNUE 输出恒等不变）；
3. 严格零和反对称（eval(st, 0) == -eval(st, 1) 零误差）与 Python/C++ INT16/SSE2 逐位零误差一致（diff == 0.0）；
4. 开启 nnue_weight > 0 时，Python 与 C++ _qsearch / _negamax 搜索分继续保持 < 1e-11 逐位等价；
5. C++ 单次叶节点 NNUE 推理耗时压测（目标百纳秒级）。
"""
from __future__ import annotations

import os
import random
import tempfile
import unittest

import numpy as np
import torch

from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, encode_state_blob, make_cpp_qsearch, make_cpp_search
from junqi.encoder import NUM_CHANNELS_V3, encode_state_np
from junqi.eval_expert import evaluate_expert
from junqi.nnue import (
    TorchDualPerspectiveNNUE,
    clear_global_nnue_dual,
    eval_expert_from_62ch_batch,
    extract_nnue_dense_from_62ch,
    extract_nnue_features_py,
    load_global_nnue_dual,
)
from junqi.search import ExpertSearchEngine, WIN_SCORE
from junqi.state import GameState, deal

requires_cpp = unittest.skipUnless(HAS_CPP_CORE, "junqi_core C++ 扩展未编译")


def _gen_test_states(n: int = 30, seed: int = 20261127):
    rng = random.Random(seed)
    cfg = RuleConfig()
    states = []
    while len(states) < n:
        st = deal(rng, cfg)
        steps = rng.randint(4, 110)
        for _ in range(steps):
            if st.is_terminal():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        if not st.is_terminal() and st.my_color() is not None:
            states.append(st)
    return states


@requires_cpp
class TestEmbeddedNNUE(unittest.TestCase):
    def tearDown(self):
        clear_global_nnue_dual()

    def test_three_way_feature_extraction_and_62ch_expert_reconstruction(self):
        import junqi_core

        states = _gen_test_states(25, seed=101)
        arrs = np.stack([encode_state_np(st, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V3) for st in states])
        xu_batch, xt_batch = extract_nnue_dense_from_62ch(arrs, is_seat_turn=True)
        exp_batch = eval_expert_from_62ch_batch(arrs)

        base_w = EvalWeights(nnue_weight=0.0)
        for i, st in enumerate(states):
            fu_py, ft_py = extract_nnue_features_py(st, st.turn)
            fu_cpp, ft_cpp = junqi_core.extract_nnue_features_blob(encode_state_blob(st), st.turn)
            fu_62 = np.where(xu_batch[i] > 0)[0].tolist()
            ft_62 = np.where(xt_batch[i] > 0)[0].tolist()

            self.assertEqual(sorted(fu_py), sorted(fu_cpp), f"state#{i} us 特征 Python/C++ 不一致")
            self.assertEqual(sorted(ft_py), sorted(ft_cpp), f"state#{i} them 特征 Python/C++ 不一致")
            self.assertEqual(sorted(fu_py), sorted(fu_62), f"state#{i} us 特征 62ch 向量化不一致")
            self.assertEqual(sorted(ft_py), sorted(ft_62), f"state#{i} them 特征 62ch 向量化不一致")

            ev_true = evaluate_expert(st, st.turn, w=base_w)
            self.assertAlmostEqual(ev_true, float(exp_batch[i]), places=3,
                                   msg=f"state#{i} 62ch 重建专家分偏离: {ev_true} vs {exp_batch[i]}")

    def test_zero_hidden_identity_leakage_and_exact_antisymmetry_and_cpp_parity(self):
        import junqi_core

        torch.manual_seed(2026)
        t_net = TorchDualPerspectiveNNUE()
        q_net = t_net.export_quantized()

        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "test.jnnue")
            q_net.save(jpath)
            self.assertLess(os.path.getsize(jpath), 450_000)
            self.assertTrue(load_global_nnue_dual(jpath))

            rng = random.Random(2026)
            states = _gen_test_states(20, seed=202)
            for i, st in enumerate(states):
                blob = encode_state_blob(st)
                v0_cpp = junqi_core.eval_nnue_blob(blob, 0)
                v1_cpp = junqi_core.eval_nnue_blob(blob, 1)
                v0_py = q_net.evaluate(st, 0)
                v1_py = q_net.evaluate(st, 1)

                # 1) Python 与 C++ INT16/SSE2 推理必须逐位 0.0 误差一致
                self.assertEqual(v0_py, v0_cpp, f"state#{i} seat=0 Py/C++ 不等: {v0_py} vs {v0_cpp}")
                self.assertEqual(v1_py, v1_cpp, f"state#{i} seat=1 Py/C++ 不等: {v1_py} vs {v1_cpp}")

                # 2) 严格零和反对称：f(st, 0) == -f(st, 1)
                self.assertEqual(v0_cpp, -v1_cpp, f"state#{i} 违反严格零和反对称: {v0_cpp} + {v1_cpp}")

                # 2b) 严格行棋方无关（Turn-Invariant）：翻转 turn 不改变叶节点静态估值（根除 QSearch 停步悖论）
                st_flip_turn = st.copy()
                st_flip_turn.turn = 1 - st.turn
                self.assertEqual(
                    v0_cpp,
                    junqi_core.eval_nnue_blob(encode_state_blob(st_flip_turn), 0),
                    f"state#{i} 叶估值随 turn 跳变，存在 QSearch 换手倒扣风险",
                )

                # 3) 随机重排未翻暗子真实底牌，输出必须恒等不变（零泄漏）
                hid_pos = [p for p, pc in st.board.items() if not pc.revealed]
                if len(hid_pos) >= 2:
                    hid_pcs = [st.board[p] for p in hid_pos]
                    rng.shuffle(hid_pcs)
                    perm_board = dict(st.board)
                    for p, pc in zip(hid_pos, hid_pcs):
                        perm_board[p] = pc
                    st_perm = GameState(
                        board=perm_board, dead=st.dead, seat_color=dict(st.seat_color),
                        turn=st.turn, first_flip_done=st.first_flip_done,
                        ply=st.ply, winner=st.winner, win_reason=st.win_reason,
                        cfg=st.cfg, quiet=st.quiet,
                    )
                    self.assertEqual(v0_cpp, junqi_core.eval_nnue_blob(encode_state_blob(st_perm), 0))

            # 4) 开启 nnue_weight=0.65 后，Python 与 C++ _qsearch / _negamax 仍逐位对齐
            w_nnue = EvalWeights(nnue_weight=0.65)
            for idx, st in enumerate(states[:5]):
                py_eng = ExpertSearchEngine(
                    weights=w_nnue, seed=7, use_qtt=False,
                    use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False,
                )
                q_py = py_eng._qsearch(st, -float(WIN_SCORE), float(WIN_SCORE), 4)
                q_cpp = make_cpp_qsearch(py_eng.w, 4).qsearch_blob(
                    encode_state_blob(st), -float(WIN_SCORE), float(WIN_SCORE), 4
                )
                self.assertLessEqual(abs(q_py - q_cpp), 1e-11, f"qsearch 分歧: {q_py} vs {q_cpp}")

                n_py = py_eng._negamax(st, 2, 1, -float(WIN_SCORE), float(WIN_SCORE), set())
                n_cpp = make_cpp_search(py_eng.w, py_eng.qsearch_depth).negamax_blob(
                    encode_state_blob(st), 2, 1, -float(WIN_SCORE), float(WIN_SCORE)
                )
                self.assertLessEqual(abs(n_py - n_cpp), 1e-11, f"negamax 分歧: {n_py} vs {n_cpp}")

            # 5) C++ 单次叶节点 NNUE 耗时压测（200,000 次迭代平均）
            ns_per_eval = junqi_core.bench_nnue_ns(encode_state_blob(states[0]), 200_000)
            print(f"\n[NNUE-Bench] C++ SSE2 单次叶节点评估耗时: {ns_per_eval:.1f} ns")
            self.assertGreater(ns_per_eval, 0.0)
            self.assertLess(ns_per_eval, 1000.0, f"C++ NNUE 推理耗时过高: {ns_per_eval:.1f} ns")


if __name__ == "__main__":
    unittest.main()
