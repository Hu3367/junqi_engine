"""第六十八批（阶段：P1 / P4）回归单测：
1. C++ `search_root_parallel` 两级精确根渴望窗口（Root Aspiration Window）与全窗口分值严格数学等价且减少主变节点数；
2. `HybridDecisionEngine` 在 `260ms` 快钟下激活双阶段安全走廊 MCTS（`last_mcts_sims > 0`）；
3. 限步判和边缘 `CR_20`（68/70 步钻营谋和）与纯明残局相变护盾精准收敛，修复 1-ply 静态相变越权。
"""
from __future__ import annotations

import random

from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import encode_state_blob, junqi_core, py_action_to_cpp
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles
from junqi.nnue import ensure_default_nnue_loaded
from junqi.search import ExpertSearchEngine
from junqi.state import deal


def _make_midgame_state(seed: int = 202668):
    rng = random.Random(seed)
    st = deal(rng, RuleConfig())
    for _ in range(28):
        if st.is_terminal():
            break
        acts = st.legal_actions()
        flips = [a for a in acts if a.kind == "flip"]
        mv = rng.choice(flips if (flips and rng.random() < 0.65) else acts)
        st = st.apply(mv)
    return st


def test_cpp_root_aspiration_exact_pv_and_node_reduction():
    ensure_default_nnue_loaded()
    st = _make_midgame_state(202668)
    moves = [a for a in st.legal_actions() if a.kind == "move"]
    assert len(moves) >= 2
    root_blob = encode_state_blob(st)

    eng_full = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.25), seed=42)
    cs_full = eng_full._cpp_search_engine()
    cs_full.use_lmr = True
    cs_full.clear_tt()
    cs_full.clear_heuristics()
    cs_full.set_root_blob(root_blob)

    sp0_no_asp = junqi_core.RootCandSpec()
    sp0_no_asp.act = py_action_to_cpp(moves[0])
    sp0_no_asp.child_blob = encode_state_blob(st.apply(moves[0]))
    sp0_no_asp.has_prev_val = False

    # Warm d=3 first to get realistic d-1 PV estimate
    r_d3 = cs_full.search_root_parallel(root_blob, [sp0_no_asp], 3, 14.75, False, 30.0, 1)
    prev_v = float(r_d3[0].val)

    cs_full.reset_stats()
    r_d4_full = cs_full.search_root_parallel(root_blob, [sp0_no_asp], 4, 14.75, False, 30.0, 1)
    nodes_full = int(cs_full.nodes)

    # Fresh engine with identical d=3 TT warmup, then d=4 with Root Aspiration enabled
    eng_asp = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.25), seed=42)
    cs_asp = eng_asp._cpp_search_engine()
    cs_asp.use_lmr = True
    cs_asp.clear_tt()
    cs_asp.clear_heuristics()
    cs_asp.set_root_blob(root_blob)
    cs_asp.search_root_parallel(root_blob, [sp0_no_asp], 3, 14.75, False, 30.0, 1)

    sp0_asp = junqi_core.RootCandSpec()
    sp0_asp.act = py_action_to_cpp(moves[0])
    sp0_asp.child_blob = encode_state_blob(st.apply(moves[0]))
    sp0_asp.has_prev_val = True
    sp0_asp.prev_val = prev_v

    cs_asp.reset_stats()
    r_d4_asp = cs_asp.search_root_parallel(root_blob, [sp0_asp], 4, 14.75, False, 30.0, 1)
    nodes_asp = int(cs_asp.nodes)

    assert r_d4_asp[0].exact is True
    assert abs(float(r_d4_asp[0].val) - float(r_d4_full[0].val)) < 1e-6
    assert nodes_asp <= nodes_full


def test_fast_260ms_dual_stage_mcts_and_cr20_camp_draw():
    ensure_default_nnue_loaded()
    hyb = HybridDecisionEngine(
        model_path="models/v7_2_74ch_wdl_rl.pt",
        tactical_depth=3,
        time_limit_ms=260,
        seed=202668,
    )
    st = _make_midgame_state(202670)
    acts = hyb.choose_actions(st, topn=1)
    assert len(acts) == 1
    assert hyb.last_mcts_sims > 0

    cr20 = next(p for p in build_jbs_v2_1_audited_puzzles() if p.puzzle_id == "CR_20")
    hyb350 = HybridDecisionEngine(
        model_path="models/v7_2_74ch_wdl_rl.pt",
        tactical_depth=3,
        time_limit_ms=350,
        seed=202668,
    )
    chosen = hyb350.choose_actions(
        cr20.state,
        topn=1,
        avoid=getattr(cr20, "avoid_keys", None),
        history_counts=cr20.history_counts,
    )[0][0]
    assert chosen in cr20.good_actions
