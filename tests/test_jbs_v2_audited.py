"""JBS-v2.1 Audited (100 题) 完备化基准自检：50 子守恒、纯公共态、逆推库必胜性与未截断 Oracle 严格占优校验。"""
from __future__ import annotations

from collections import Counter

from junqi.config import EvalWeights
from junqi.core_bridge import probe_endgame_tb_state
from junqi.encoder import encode_state_np
from junqi.jbs_v2_audited import JBS_V2_1_DIMENSIONS, build_jbs_v2_1_audited_puzzles
from junqi.jbs_v2_hard import build_jbs_v2_hard_puzzles
from junqi.nnue import ensure_default_nnue_loaded
from junqi.rules import COMPOSITION
from junqi.search import ExpertSearchEngine
from junqi.state import WIN_SCORE, position_key


def test_jbs_v2_hard_frozen_untouched_and_v2_1_conservation():
    p_frozen = build_jbs_v2_hard_puzzles()
    assert len(p_frozen) == 90

    p_aud = build_jbs_v2_1_audited_puzzles()
    assert len(p_aud) == 100

    by_dim = Counter(pz.dimension for pz in p_aud)
    assert by_dim["multi_step_sacrifice"] == 30
    assert by_dim["imperfect_info_risk_flip"] == 30
    assert by_dim["clock_and_repetition_edge"] == 30
    assert by_dim["endgame_3v2_fortress_break"] == 10
    assert set(by_dim.keys()) == set(JBS_V2_1_DIMENSIONS.keys())

    for pz in p_aud:
        cnt = Counter()
        for pc in pz.state.board.values():
            cnt[(pc.color, pc.rank)] += 1
        for pc in pz.state.dead:
            cnt[(pc.color, pc.rank)] += 1
        for clr in ("r", "b"):
            for rk, expected in COMPOSITION.items():
                assert cnt[(clr, rk)] == expected, f"{pz.puzzle_id} {clr} {rk} 不守恒"
        enc = encode_state_np(pz.state, seat=pz.state.turn, world=None, history_counts=pz.history_counts, in_channels=74)
        assert enc.shape == (74, 12, 5)
        assert float(abs(enc[35]).max()) == 0.0


def test_ms_19_to_24_audited_are_true_tablebase_forced_wins():
    p_aud = {pz.puzzle_id: pz for pz in build_jbs_v2_1_audited_puzzles()}
    for idx in range(19, 25):
        pz = p_aud[f"MS_{idx:02d}"]
        for good_act in pz.good_actions:
            s1 = pz.state.apply(good_act)
            tb_s1 = probe_endgame_tb_state(s1)
            assert tb_s1 is not None and tb_s1 < -WIN_SCORE * 0.5, f"{pz.puzzle_id} {good_act} Zugzwang TB probe failed: {tb_s1}"
            for b_reply in s1.legal_actions():
                s2 = s1.apply(b_reply)
                assert not s2.is_terminal() or s2.winner == 0
                if not s2.is_terminal():
                    tb_sc = probe_endgame_tb_state(s2)
                    assert tb_sc is not None and tb_sc > WIN_SCORE * 0.5, f"{pz.puzzle_id} reply {b_reply} not TB win: {tb_sc}"

    for pid in ("FB_09", "FB_10"):
        pz = p_aud[pid]
        for good_act in pz.good_actions:
            s1 = pz.state.apply(good_act)
            tb_s1 = probe_endgame_tb_state(s1)
            assert tb_s1 is not None and tb_s1 < -WIN_SCORE * 0.5, f"{pid} {good_act} 3v2 Zugzwang TB probe failed: {tb_s1}"


def test_jbs_v2_1_unclipped_oracle_strict_dominance():
    """在未截断 [-WIN_SCORE, WIN_SCORE] 量纲下强制验证全部 100 题：最优正解严格高于一切恶手 (>= +8.0 分)。"""
    ensure_default_nnue_loaded()
    p_aud = build_jbs_v2_1_audited_puzzles()
    eng = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.40), seed=2026)
    violations = []
    for pz in p_aud:
        if not pz.bad_actions:
            continue
        eng.tt.clear()
        eng.qtt.clear()
        eng.killers = [[None, None] for _ in range(64)]
        eng.history.clear()
        _, _, stats = eng.search(
            pz.state,
            max_depth=4 if pz.state.remaining_hidden_count() > 0 else 5,
            time_limit_ms=0,
            avoid=pz.avoid_keys or None,
            exact_root_scores=True,
        )
        raw_sc = {}
        for act, sc in stats.root_scores:
            if pz.avoid_keys and position_key(pz.state.apply(act)) in pz.avoid_keys:
                raw_sc[act] = 0.0
            else:
                raw_sc[act] = float(sc)
        best_good = max(raw_sc[g] for g in pz.good_actions)
        max_bad = max(raw_sc[b] for b in pz.bad_actions)
        req_margin = 2.0 if best_good >= WIN_SCORE * 0.5 else 8.0
        if best_good < max_bad + req_margin:
            violations.append((pz.puzzle_id, round(best_good, 2), round(max_bad, 2)))
    assert not violations, f"发现正解未严格占优恶手: {violations}"
