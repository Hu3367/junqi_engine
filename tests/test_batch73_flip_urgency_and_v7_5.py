"""Batch 73（阶段：P1 / P2 / P3 / P4）专项回归与护栏测试：
1. 验证 `junqi/search.py` 根节点已对 `a.kind == "flip"` 正确应用 `compute_root_urgency_adjustment`
   （消除 `JBS-L1 CP_05` 无援敌境空营漏口盲翻遗留缺口，且双端保持零误差对齐）；
2. 验证 `default_v3_model_path()` 已正式升级至 `models/v7_5_74ch_wdl_rl.pt`（74ch + 3-attn + Pointer + Card + Macro WDL），
   可与 `models/nnue_v8_mb.jnnue` 无缝协同推演；
3. 验证 `scripts/run_v7_5_elite_rl.py::PROTECTED_MODELS` 严格覆盖 `v7_4` 与 `v7_4_soup` 等全部历史基线。
"""
from __future__ import annotations

import os
import random

from junqi.ai import default_v3_model_path
from junqi.config import EvalWeights, RuleConfig
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import build_jbs_l1_puzzles, make_jbs_agent
from junqi.nnue import ensure_default_nnue_loaded
from junqi.search import ExpertSearchEngine, compute_root_urgency_adjustment
from junqi.state import Action, deal
from scripts.run_v7_5_elite_rl import PROTECTED_MODELS


def test_search_root_flip_urgency_wiring_fixes_cp05():
    pzs = build_jbs_l1_puzzles()
    cp05 = next(p for p in pzs if p.puzzle_id.startswith("CP_05"))

    # 确认漏口翻棋与锁口翻棋在 compute_root_urgency_adjustment 下有明确 -1.5 区分
    assert compute_root_urgency_adjustment(cp05.state, Action("flip", (3, 3))) == -1.5
    assert compute_root_urgency_adjustment(cp05.state, Action("flip", (2, 4))) == -1.5
    assert compute_root_urgency_adjustment(cp05.state, Action("flip", (7, 0))) == 0.0

    # ExpertSearchEngine (含默认 NNUE v8) 必须选中安全锁口翻棋且零恶手
    assert ensure_default_nnue_loaded()
    ag = make_jbs_agent("expert3_nnue40", time_limit_ms=500, seed=2026)
    top1 = ag.choose_actions(cp05.state, topn=3)[0][0]
    assert top1 in cp05.good_actions, f"CP_05 should hit good_actions, got {top1}"
    assert top1 not in cp05.bad_actions

    # 纯 Python vs C++ 在 use_lmr=False 下仍严格逐位一致
    w = EvalWeights(nnue_weight=0.40)
    eng_py = ExpertSearchEngine(weights=w, seed=7, use_cpp_search=False, use_lmr=False)
    eng_cpp = ExpertSearchEngine(weights=w, seed=7, use_cpp_search=True, use_lmr=False)
    a_py, s_py, _ = eng_py.search(cp05.state, max_depth=3, time_limit_ms=0)
    a_cpp, s_cpp, _ = eng_cpp.search(cp05.state, max_depth=3, time_limit_ms=0)
    assert a_py == a_cpp
    assert abs(s_py - s_cpp) < 1e-9


def test_default_v3_model_points_to_v7_5_and_protects_v7_4_soup():
    mp = default_v3_model_path()
    assert mp == "models/v7_5_74ch_wdl_rl.pt"
    assert os.path.isfile(mp)
    assert ensure_default_nnue_loaded()

    hyb = HybridDecisionEngine(model_path=mp, tactical_depth=2, time_limit_ms=80, device="cpu", seed=73)
    assert getattr(hyb.net, "in_channels", 0) == 74
    assert getattr(hyb.net, "attn_blocks", 0) == 3
    assert getattr(hyb.net, "use_pointer_policy", False) is True
    assert getattr(hyb.net, "use_card_scalars", False) is True
    assert getattr(hyb.net, "use_macro_wdl", False) is True

    st = deal(random.Random(202675), RuleConfig())
    acts = hyb.choose_actions(st, topn=2)
    assert len(acts) >= 1

    for must_protect in (
        "models/best.pt",
        "models/v7_2_74ch_wdl_rl.pt",
        "models/v7_4_74ch_wdl_rl.pt",
        "models/v7_4_soup_74ch_wdl_rl.pt",
    ):
        assert os.path.abspath(must_protect) in PROTECTED_MODELS
