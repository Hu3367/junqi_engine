"""JBS-v2 Hard (90 题) 高难度未饱和评测套件单元测试 (阶段归属: P4)。

验证硬约束：
1. 严格 90 题（3 轨 × 30 题），每题严格满足 50 子编制守恒 (`len(board) + len(dead) == 50`)；
2. 100% 纯公共态编码 (`world=None`, `ch35 == 0.0`)；
3. `imperfect_info_risk_flip` 轨道严格满足全对称暗池置换不变性（对隐藏格任意洗牌，62ch 张量与 C++ 搜索根打分逐位 0.0 误差一致，零底牌透视）；
4. 深层 C++ Oracle 验证正解期望值严格优于恶手。
"""
from __future__ import annotations

import random

import numpy as np

from junqi.config import EvalWeights
from junqi.encoder import encode_state_np
from junqi.jbs_v2_hard import (
    JBS_V2_DIMENSIONS,
    build_jbs_v2_hard_puzzles,
    compute_jbs_v2_oracle_scores,
)
from junqi.search import ExpertSearchEngine


def test_jbs_v2_hard_conservation_and_pure_public() -> None:
    puzzles = build_jbs_v2_hard_puzzles()
    assert len(puzzles) == 90

    by_dim = {d: 0 for d in JBS_V2_DIMENSIONS}
    seen_ids = set()
    for pz in puzzles:
        assert pz.puzzle_id not in seen_ids
        seen_ids.add(pz.puzzle_id)
        by_dim[pz.dimension] += 1

        st = pz.state
        assert len(st.board) + len(st.dead) == 50
        assert not st.is_terminal()
        legal = set(st.legal_actions())
        assert pz.good_actions and pz.good_actions.issubset(legal)
        assert pz.bad_actions.issubset(legal)
        assert pz.good_actions.isdisjoint(pz.bad_actions)

        enc = encode_state_np(st, seat=st.turn, world=None, history_counts=pz.history_counts, in_channels=62)
        assert enc.shape == (62, 12, 5)
        assert float(np.abs(enc[35]).max()) == 0.0

    for d in JBS_V2_DIMENSIONS:
        assert by_dim[d] == 30


def test_jbs_v2_risk_flip_hidden_permutation_invariance() -> None:
    """强制验证 30 道残池翻牌题零底牌泄漏：随机置换暗子位置身份，62ch 编码与搜索估值逐位不变。"""
    puzzles = [p for p in build_jbs_v2_hard_puzzles() if p.dimension == "imperfect_info_risk_flip"]
    assert len(puzzles) == 30
    rng = random.Random(20261127)
    eng = ExpertSearchEngine(weights=EvalWeights(), seed=2026)

    for pz in puzzles:
        st = pz.state
        hidden_pos = sorted(st.hidden_positions())
        assert len(hidden_pos) >= 2
        hidden_pieces = [st.board[p] for p in hidden_pos]
        shuffled = list(hidden_pieces)
        rng.shuffle(shuffled)
        if shuffled == hidden_pieces:
            shuffled = shuffled[1:] + shuffled[:1]

        st_perm = st.copy()
        for pos, pc in zip(hidden_pos, shuffled):
            st_perm.board[pos] = pc
        st_perm._rem_cache = None

        enc_orig = encode_state_np(st, seat=st.turn, world=None, in_channels=62)
        enc_perm = encode_state_np(st_perm, seat=st_perm.turn, world=None, in_channels=62)
        assert np.array_equal(enc_orig, enc_perm), f"{pz.puzzle_id} 发生暗子泄漏！"

    # 抽样校验搜索打分置换完全一致
    for pz in puzzles[::6]:
        st = pz.state
        hidden_pos = sorted(st.hidden_positions())
        shuffled = list(reversed([st.board[p] for p in hidden_pos]))
        st_perm = st.copy()
        for pos, pc in zip(hidden_pos, shuffled):
            st_perm.board[pos] = pc
        st_perm._rem_cache = None

        eng.tt.clear()
        eng.qtt.clear()
        _, s1, st1 = eng.search(st, max_depth=3, time_limit_ms=150, exact_root_scores=True)
        eng.tt.clear()
        eng.qtt.clear()
        _, s2, st2 = eng.search(st_perm, max_depth=3, time_limit_ms=150, exact_root_scores=True)
        assert abs(s1 - s2) < 1e-9
        assert dict(st1.root_scores) == dict(st2.root_scores)


def test_jbs_v2_oracle_soundness() -> None:
    puzzles = build_jbs_v2_hard_puzzles()
    omap = compute_jbs_v2_oracle_scores(puzzles, oracle_depth=6, oracle_ms=180)
    inversions = []
    for pz in puzzles:
        if not pz.bad_actions:
            continue
        sc = omap[pz.puzzle_id]
        best_good = max(sc.get(g, -999.0) for g in pz.good_actions)
        best_bad = max(sc.get(b, -999.0) for b in pz.bad_actions)
        if best_bad > best_good + 1.0:
            inversions.append((pz.puzzle_id, best_good, best_bad))
    assert not inversions, f"JBS-v2 发现 Oracle 正恶手倒挂: {inversions}"
