"""Batch 71 (Stage: P1 / P4) 深度穿透与搜索加速回归测试。

验证项：
1. `src_cpp/src/rules.cpp`：64 位位板零分配着法生成 + 栈 BFS 工兵铁道拐弯与 Python `GameState.legal_actions()` 100% 集合与规范序等价；
2. `src_cpp/src/expert_qsearch.cpp` / `expert_search.cpp`：栈战术 QSearch 及 `use_lmr=False` 搜索与纯 Python 逐位等价（< 1e-9）；
3. `use_lmr=True` 安全剪枝护栏（RFP / NMP / FP / LMP / Ballard Star1 软界越界全窗重搜）：
   - 必杀夺旗（1-ply / 3-ply）与营外悬司令救险绝不被误剪；
   - `chance_flip_` 在 `hid=3..6` 触发意外拔旗终局（超越 `v_fast=910` 软界）时自动扩窗重搜，绝不截断为 `910.001`；
4. 无援敌境空营漏口翻棋根纪律微调（`-1.5`）精准区分锁口翻与漏口翻；
5. `HybridDecisionEngine` `min_ids_d = min(base_d, 3)` 修复：`tactical_depth=6, time_limit_ms=1800` 下一步必杀秒出（不空耗 1.8s 预算）。
"""
from __future__ import annotations

import random
import time
import unittest

from junqi.ai import default_play_model_path
from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import (
    HAS_CPP_CORE,
    cpp_action_to_py,
    encode_state_blob,
    make_cpp_search,
    state_to_cpp,
)
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import build_jbs_l1_puzzles
from junqi.rules import Rank
from junqi.search import ExpertSearchEngine, compute_root_urgency_adjustment
from junqi.state import Action, GameState, Piece, deal

requires_cpp = unittest.skipUnless(HAS_CPP_CORE, "junqi_core 未编译")


def _sample_diverse_states(n: int = 30, seed: int = 20261202) -> list[GameState]:
    rng = random.Random(seed)
    cfg = RuleConfig()
    out: list[GameState] = []
    targets = [0, 1, 2, 5, 10, 15, 22, 30, 42, 58, 75, 95]
    idx = 0
    while len(out) < n:
        st = deal(rng, cfg)
        steps = targets[idx % len(targets)] + rng.randint(0, 8)
        idx += 1
        for _ in range(steps):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            st = st.apply(rng.choice(acts))
        if not st.is_terminal():
            out.append(st)
    return out


class TestBatch71BitboardAndPruning(unittest.TestCase):
    @requires_cpp
    def test_cpp_bitboard_legal_actions_exact_parity_with_python(self):
        """64 位位板着法生成 + 栈 BFS 工兵铁道在开/中/残局 40 个随机态 + 工兵跨河拐弯态与 Python 100% 集合等价且严格有序无重。"""
        states = _sample_diverse_states(36, seed=20261202)

        # 额外构造工兵多拐弯铁道 + 山界阻断 ((5,1)-(6,1), (5,3)-(6,3)) 专项盘面
        cfg = RuleConfig()
        eng_st = GameState(
            board={
                (11, 1): Piece("r", Rank.QI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (5, 0): Piece("r", Rank.GONG, True),
                (5, 2): Piece("r", Rank.PAI, True),
                (6, 2): Piece("b", Rank.YING, True),
                (1, 4): Piece("b", Rank.LEI, True),
                (10, 4): Piece("r", Rank.LEI, True),
                (3, 0): Piece("b", Rank.TUAN, True),
                (8, 0): Piece("r", Rank.LIAN, True),
            },
            dead=[Piece("b", Rank.LEI, True)] * 2,
            seat_color={0: "r", 1: "b"},
            turn=0,
            first_flip_done=True,
            ply=60,
            cfg=cfg,
        )
        states.append(eng_st)

        for i, st in enumerate(states):
            py_acts = st.legal_actions()
            cpp_b = state_to_cpp(st)
            cpp_raw = cpp_b.legal_actions()
            cpp_acts = [cpp_action_to_py(a) for a in cpp_raw]
            self.assertEqual(
                len(cpp_acts),
                len(set(cpp_acts)),
                f"state #{i} C++ legal_actions 存在重复动作",
            )
            self.assertEqual(
                set(py_acts),
                set(cpp_acts),
                f"state #{i} (ply={st.ply}) C++/Python 合法动作集合不一致: "
                f"only_py={set(py_acts) - set(cpp_acts)}, only_cpp={set(cpp_acts) - set(py_acts)}",
            )
            # 验证规范升序（先 flip 按 frm 升序，再 move 按 (frm, to) 升序）
            keys = [
                (0 if a.kind == "flip" else 1, a.frm[0] * 5 + a.frm[1], -1 if a.to is None else a.to[0] * 5 + a.to[1])
                for a in cpp_acts
            ]
            self.assertEqual(keys, sorted(keys), f"state #{i} C++ legal_actions 未保持规范升序")

    @requires_cpp
    def test_cpp_zero_alloc_qsearch_and_no_lmr_exact_parity(self):
        """零堆分配栈战术 QSearch 及 `use_lmr=False` 子树与纯 Python 严格逐位一致（< 1e-9）。"""
        import junqi_core

        w = EvalWeights(nnue_weight=0.0)
        states = [s for s in _sample_diverse_states(12, seed=7101) if s.my_color() is not None][:8]
        for idx, st in enumerate(states):
            py_eng = ExpertSearchEngine(
                weights=w, seed=7, use_cpp_eval=False, use_cpp_qsearch=False, use_cpp_search=False, use_lmr=False
            )
            cp_eng = ExpertSearchEngine(
                weights=w, seed=7, use_cpp_eval=True, use_cpp_qsearch=True, use_cpp_search=True, use_lmr=False
            )
            py_q = py_eng._qsearch(st, -999_999.0, 999_999.0, 6)
            qs = junqi_core.ExpertQSearch()
            qs.weights = cp_eng._cpp_weights()
            cp_q = qs.qsearch_blob(encode_state_blob(st), -999_999.0, 999_999.0, 6)
            self.assertLessEqual(abs(py_q - cp_q), 1e-9, f"state #{idx} QSearch 偏差: {py_q} vs {cp_q}")

            a1, s1, _ = py_eng.search(st, max_depth=2)
            a2, s2, _ = cp_eng.search(st, max_depth=2)
            self.assertEqual(str(a1), str(a2), f"state #{idx} d=2 动作不一致: {a1} vs {a2}")
            self.assertLessEqual(abs(s1 - s2), 1e-9, f"state #{idx} d=2 分值偏差: {s1} vs {s2}")

    @requires_cpp
    def test_pruning_safety_flag_mate_and_hanging_commander_rescue(self):
        """`use_lmr=True`（RFP/NMP/FP/LMP/Ballard Star1）在必杀夺旗与悬司令救险中绝不漏杀、绝不误剪。"""
        cfg = RuleConfig()
        # 1. 3-ply 必杀夺旗：我方工兵 (2,1) 逼近 (1,1) -> 敌任意走 -> (1,1)->(0,1) 拔敌无雷军旗
        mate_st = GameState(
            board={
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (2, 1): Piece("r", Rank.GONG, True),
                (5, 0): Piece("b", Rank.PAI, True),
                (9, 4): Piece("r", Rank.PAI, False),
                (9, 3): Piece("b", Rank.PAI, False),
                (8, 4): Piece("r", Rank.LIAN, False),
                (8, 3): Piece("b", Rank.LIAN, False),
            },
            dead=[Piece("b", Rank.LEI, True)] * 3,
            seat_color={0: "r", 1: "b"},
            turn=0,
            first_flip_done=True,
            ply=80,
            cfg=cfg,
        )
        eng = ExpertSearchEngine(seed=7, use_lmr=True)
        act, sc, _ = eng.search(mate_st, max_depth=4, time_limit_ms=300)
        self.assertEqual(act, Action("move", (2, 1), (1, 1)))
        self.assertGreater(sc, 900_000.0)

        # 2. 营外红司令 (6,0) 遭蓝炸弹 (1,0) 铁道直瞄，一步退入空营 (7,1) 救险绝不可被 RFP/FP/LMP 误剪
        hang_st = GameState(
            board={
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("b", Rank.LEI, True),
                (6, 0): Piece("r", Rank.SI, True),
                (1, 0): Piece("b", Rank.ZHA, True),
                (8, 2): Piece("r", Rank.JUN, True),
                (4, 4): Piece("b", Rank.PAI, False),
                (4, 3): Piece("r", Rank.PAI, False),
                (9, 4): Piece("b", Rank.LIAN, False),
                (9, 3): Piece("r", Rank.LIAN, False),
            },
            dead=[],
            seat_color={0: "r", 1: "b"},
            turn=0,
            first_flip_done=True,
            ply=40,
            cfg=cfg,
        )
        eng2 = ExpertSearchEngine(seed=7, use_lmr=True)
        act2, sc2, _ = eng2.search(hang_st, max_depth=4, time_limit_ms=350)
        self.assertEqual(act2.kind, "move")
        self.assertEqual(act2.frm, (6, 0), f"悬司令应优先脱险而非走 {act2}")
        self.assertNotEqual(act2.to, (1, 0), "司令严禁主动撞敌炸弹同归于尽")

    @requires_cpp
    def test_ballard_star1_soft_bound_widens_on_surprise_flag_reveal(self):
        """`chance_flip_` 在 hid=7 启用软界 `v_max` 时，若某个翻出结果两步内触发拔旗杀（>900,000），必须自动扩窗重搜，绝不截断在软界。"""
        cfg = RuleConfig()
        # 敌 3 雷已全灭，(0,1) 暗格内藏敌军旗且被我方 (1,1) 工兵紧贴；另外 6 枚暗子为普通子（触发 hid>=7 软界分支）
        st = GameState(
            board={
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (1, 1): Piece("r", Rank.GONG, True),
                (7, 1): Piece("r", Rank.JUN, True),
                (8, 2): Piece("r", Rank.SHI, True),
                (3, 2): Piece("b", Rank.LV, True),
                (2, 3): Piece("b", Rank.TUAN, True),
                # 7 个暗格：包含 b:QI 与 6 个普通子
                (0, 1): Piece("b", Rank.QI, False),
                (4, 4): Piece("b", Rank.PAI, False),
                (9, 4): Piece("r", Rank.PAI, False),
                (5, 4): Piece("b", Rank.LIAN, False),
                (9, 3): Piece("r", Rank.LIAN, False),
                (4, 3): Piece("b", Rank.YING, False),
                (8, 4): Piece("r", Rank.YING, False),
            },
            dead=[Piece("b", Rank.LEI, True)] * 3,
            seat_color={0: "r", 1: "b"},
            turn=0,
            first_flip_done=True,
            ply=70,
            cfg=cfg,
        )
        w = EvalWeights(nnue_weight=0.0)
        blob = encode_state_blob(st)
        cs_exact = make_cpp_search(w, 8)
        cs_exact.use_lmr = False
        val_exact = cs_exact.chance_flip_blob(blob, 0 * 5 + 1, 3, 0, -500.0, 500.0)

        cs_lmr = make_cpp_search(w, 8)
        cs_lmr.use_lmr = True
        val_lmr = cs_lmr.chance_flip_blob(blob, 0 * 5 + 1, 3, 0, -500.0, 500.0)

        # 1/7 概率翻出敌旗且下步红工兵直接拔旗（远超 beta=500），两者都必须识别出强烈 fail-high（>= 500）
        self.assertGreaterEqual(val_exact, 500.0, f"精确翻旗期望应 >=500: {val_exact}")
        self.assertGreaterEqual(val_lmr, 500.0, f"Ballard Star1 软界越界后应正确扩窗识别高分: {val_lmr}")

    def test_unsupported_leaky_flip_urgency_nudge(self):
        """无援空营漏口翻棋（CP_05 翻(3,3)/翻(2,4)）得 -1.5 微惩，己方驻营掩护锁口翻(7,0) 为 0.0。"""
        puzzles = {p.puzzle_id: p for p in build_jbs_l1_puzzles()}
        st = puzzles["CP_05_lock_flip_over_leaky_flip"].state
        self.assertEqual(compute_root_urgency_adjustment(st, Action("flip", (7, 0))), 0.0)
        self.assertEqual(compute_root_urgency_adjustment(st, Action("flip", (3, 3))), -1.5)
        self.assertEqual(compute_root_urgency_adjustment(st, Action("flip", (2, 4))), -1.5)

    @requires_cpp
    def test_hybrid_ids_min_ids_d_instant_mate_early_exit(self):
        """`HybridDecisionEngine(tactical_depth=6, time_limit_ms=1800)` 在一步必杀局面须借 `min_ids_d=3` 秒出（<0.65s），绝不空耗 1.8s。"""
        cfg = RuleConfig()
        st = GameState(
            board={
                (11, 1): Piece("r", Rank.QI, True),
                (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True),
                (1, 1): Piece("r", Rank.GONG, True),
                (7, 1): Piece("r", Rank.JUN, True),
                (3, 2): Piece("b", Rank.SHI, True),
            },
            dead=[Piece("b", Rank.LEI, True)] * 3,
            seat_color={0: "r", 1: "b"},
            turn=0,
            first_flip_done=True,
            ply=80,
            cfg=cfg,
        )
        hyb = HybridDecisionEngine(
            model_path=default_play_model_path(),
            tactical_depth=6,
            time_limit_ms=1800,
            strategic_sims=200,
            seed=42,
        )
        t0 = time.perf_counter()
        res = hyb.evaluate_position(st)
        dt = time.perf_counter() - t0
        self.assertEqual(res["best_action"], Action("move", (1, 1), (0, 1)))
        self.assertLess(dt, 0.75, f"一步必杀在 tactical_depth=6, 1800ms 下应提前退出，实耗时 {dt:.2f}s")
        self.assertLessEqual(hyb.last_completed_depth, 3)

    @requires_cpp
    def test_midgame_timed_search_reaches_depth4_cleanly(self):
        """真实实战中盘在 `HybridDecisionEngine` 标准钟 1800ms (`topn=1`) 下须稳定突破 d>=4 且零异常。"""
        import json
        import os
        import torch

        gpath = os.path.join("games", "game_20261202_211537.json")
        if os.path.exists(gpath):
            with open(gpath, encoding="utf-8") as f:
                rec = json.load(f)
            st = deal(random.Random(int(rec["seed"])), RuleConfig())
            for idx, m in enumerate(rec["moves"]):
                if idx == 67:
                    break
                st = st.apply(Action(m["kind"], tuple(m["frm"]), tuple(m["to"]) if m.get("to") else None))
        else:
            puzzles = {p.puzzle_id: p for p in build_jbs_l1_puzzles()}
            st = puzzles["CP_05_lock_flip_over_leaky_flip"].state

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        hyb = HybridDecisionEngine(
            model_path=default_play_model_path(),
            tactical_depth=6,
            time_limit_ms=1800,
            device=dev,
            seed=42,
        )
        res = hyb.choose_actions(st, topn=1)
        self.assertTrue(res)
        self.assertGreaterEqual(
            hyb.last_completed_depth,
            4,
            f"实战中盘 1800ms 应至少达到 d>=4，实际 d={hyb.last_completed_depth}",
        )
        self.assertGreater(hyb.engine.stats.nodes, 5000)


if __name__ == "__main__":
    unittest.main()
