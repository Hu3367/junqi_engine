"""V7 大局观胜和相变架构、双向 WDL 动态效用、非对称攻城工兵火种保护与宽走廊防恶手单测（阶段：P1 / P2 / P3 / P4）。"""
from __future__ import annotations

import json
import os
import random
import tempfile
from collections import Counter

import numpy as np
import pytest
import torch

from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import eval_expert_auto
from junqi.encoder import NUM_CHANNELS_V6, encode_state_np
from junqi.eval_expert import evaluate_expert
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.mcts import MCTS, compute_effective_contempt, compute_wdl_dynamic_contempt
from junqi.micro_sandbox import make_conserved_state
from junqi.net import MACRO_SCALAR_DIM, JunqiNet, macro_wdl_scalars
from junqi.nnue import ensure_default_nnue_loaded
from junqi.p2_dual_distill import scrub_public_state
from junqi.rules import Rank
from junqi.state import Action, Piece, deal, position_key
from junqi.strategic_sandbox import (
    build_macro_contrastive_tensors,
    sample_strategic_curriculum_state,
)


def _replay_to_idx(gpath: str, target_idx: int):
    cfg = RuleConfig()
    with open(gpath, encoding="utf-8") as f:
        rec = json.load(f)
    st = deal(random.Random(int(rec["seed"])), cfg)
    seen = Counter([position_key(st)])
    for i, mv in enumerate(rec["moves"]):
        if i == target_idx:
            av = {k for k, v in seen.items() if v >= cfg.repetition_draw_count - 1}
            return mv, scrub_public_state(st), dict(seen), av
        act = Action(mv["kind"], tuple(mv["frm"]), tuple(mv["to"]) if mv.get("to") else None)
        st = st.apply(act)
        seen[position_key(st)] += 1
    raise AssertionError(f"idx {target_idx} out of range for {gpath}")


def test_macro_wdl_scalars_pure_public_and_net_step0_equivalence():
    """校验 20 维宏观胜和相变标量纯公共零泄漏，且 use_macro_wdl=True 支持 Step-0 零扰动与完整存取。"""
    cfg = RuleConfig()
    board = {
        (0, 1): Piece("r", Rank.QI, True),
        (1, 1): Piece("r", Rank.LEI, True),
        (1, 3): Piece("r", Rank.LEI, True),
        (2, 1): Piece("r", Rank.LV, True),
        (11, 1): Piece("b", Rank.QI, True),
        (7, 1): Piece("b", Rank.SI, True),
        (8, 2): Piece("b", Rank.JUN, True),
        (9, 3): Piece("b", Rank.SHI, True),
    }
    st_no_sapper = scrub_public_state(make_conserved_state(board, turn=1, seat_color={0: "r", 1: "b"}, cfg=cfg))
    x_np = encode_state_np(st_no_sapper, seat=1, world=None, in_channels=NUM_CHANNELS_V6)
    assert float(np.abs(x_np[35]).max()) == 0.0
    x_t = torch.from_numpy(x_np).unsqueeze(0).float()
    sc = macro_wdl_scalars(x_t)
    assert sc.shape == (1, MACRO_SCALAR_DIM)
    # 强攻方 0 工兵面对敌护旗双雷：my_no_sap_vs_mines (dim 0) 必须等于 1.0，my_sole_sap (dim 2) 等于 0.0
    assert float(sc[0, 0].item()) == pytest.approx(1.0)
    assert float(sc[0, 2].item()) == pytest.approx(0.0)
    # 放入 1 枚活工兵后：my_sole_sap (dim 2) 翻转为 1.0，my_no_sap_vs_mines (dim 0) 降为 0.0
    board_sole = dict(board)
    board_sole[(10, 0)] = Piece("b", Rank.GONG, True)
    st_sole = scrub_public_state(make_conserved_state(board_sole, turn=1, seat_color={0: "r", 1: "b"}, cfg=cfg))
    sc_sole = macro_wdl_scalars(torch.from_numpy(encode_state_np(st_sole, seat=1, world=None, in_channels=NUM_CHANNELS_V6)).unsqueeze(0).float())
    assert float(sc_sole[0, 0].item()) == pytest.approx(0.0)
    assert float(sc_sole[0, 2].item()) == pytest.approx(1.0)

    base = JunqiNet(
        in_channels=NUM_CHANNELS_V6, num_blocks=2, channels=32,
        scalar_skip=True, attn_blocks=1, use_pointer_policy=True, use_card_scalars=True,
        use_macro_wdl=False,
    )
    v7 = JunqiNet(
        in_channels=NUM_CHANNELS_V6, num_blocks=2, channels=32,
        scalar_skip=True, attn_blocks=1, use_pointer_policy=True, use_card_scalars=True,
        use_macro_wdl=True,
    )
    v7.load_state_dict(base.state_dict(), strict=False)
    base.eval()
    v7.eval()
    with torch.no_grad():
        p0, v0 = base(x_t)
        p1, v1 = v7(x_t)
    assert float((p0 - p1).abs().max().item()) == 0.0
    assert float((v0 - v1).abs().max().item()) == 0.0

    with tempfile.TemporaryDirectory() as td:
        pt_path = os.path.join(td, "v7_roundtrip.pt")
        torch.nn.init.normal_(v7.macro_value_head[-1].weight, std=0.05)
        v7.save(pt_path)
        reloaded = JunqiNet.load_from_file(pt_path, device="cpu")
        assert reloaded.use_macro_wdl is True
        with torch.no_grad():
            pr, vr = reloaded(x_t)
            p_orig, v_orig = v7(x_t)
        assert torch.allclose(pr, p_orig, atol=1e-6)
        assert torch.allclose(vr, v_orig, atol=1e-6)


def test_bidirectional_wdl_dynamic_contempt_curve_and_mcts_draw_salvage():
    """校验双向 WDL 动态效用：优势增压拒和、均势保持正向战斗欲、明确劣势反转为负值主动奖励守和！"""
    # 保持旧函数向后兼容不变
    assert compute_effective_contempt(0.28, -0.90) == pytest.approx(0.0)

    # 1) 优势局面 (W=0.72, D=0.22, L=0.06) -> 正向增压 (> 0.28)
    c_win = compute_wdl_dynamic_contempt(0.28, (0.72, 0.22, 0.06))
    assert c_win > 0.28

    # 2) 开局均势 (W=0.34, D=0.36, L=0.30) -> 正向原值 0.28
    c_even = compute_wdl_dynamic_contempt(0.28, (0.34, 0.36, 0.30))
    assert c_even == pytest.approx(0.28)

    # 3) 明确劣势求生局面 (W=0.02, D=0.32, L=0.66，如第三局双师抗军师梯队) -> 负向求 Contempt (< -0.15)
    c_lose = compute_wdl_dynamic_contempt(0.28, (0.02, 0.32, 0.66))
    assert c_lose < -0.15

    # 验证 MCTS 在负向求生 Contempt 下主动选择高和棋率分支而非盲目送死搏杀
    class _InferiorSalvageMockNet:
        in_channels = 38
        use_macro_wdl = True

        def __init__(self, act_draw_fort: Action, act_reckless: Action):
            self.act_draw_fort = act_draw_fort
            self.act_reckless = act_reckless

        def predict_root_wdl(self, state, seat=None, history_counts=None, device="cpu", acts=None):
            acts = acts or state.legal_actions()
            u = 1.0 / len(acts)
            return {a: u for a in acts}, (0.03, 0.30, 0.67)

        def predict_state(self, state, seat=None, world=None, history_counts=None,
                          device="cpu", acts=None, draw_offset: float = 0.0):
            acts = acts or state.legal_actions()
            u = 1.0 / len(acts)
            # 蓝旅长进营 (7,3) -> 80% 守和 / 18% 负 / 2% 胜 => 红方视角 W=0.18, D=0.80, L=0.02
            # 蓝旅长冲出 (6,3) -> 10% 守和 / 78% 负 / 12% 胜 => 红方视角 W=0.78, D=0.10, L=0.12
            in_camp_fort = (7, 3) in state.board and state.board[(7, 3)].color == "b"
            if state.turn == 0:  # 对手红方行棋视角
                pw, pd, pl = (0.18, 0.80, 0.02) if in_camp_fort else (0.78, 0.10, 0.12)
            else:
                pw, pd, pl = (0.02, 0.80, 0.18) if in_camp_fort else (0.12, 0.10, 0.78)
            val = (pw - pl) + float(draw_offset) * pd
            return {a: u for a in acts}, float(val)

    cfg = RuleConfig()
    st = make_conserved_state(
        {
            (11, 1): Piece("b", Rank.QI, True),
            (0, 1): Piece("r", Rank.QI, True),
            (6, 4): Piece("b", Rank.LV, True),
            (2, 1): Piece("r", Rank.SI, True),
        },
        turn=1, seat_color={0: "r", 1: "b"}, cfg=cfg,
    )
    a_fort = Action("move", (6, 4), (7, 3))
    a_reck = Action("move", (6, 4), (6, 3))
    m_net = _InferiorSalvageMockNet(a_fort, a_reck)
    mcts = MCTS(m_net, simulations=48, c_puct=0.7, contempt=0.28, use_wdl_contempt=True)
    chosen, _, _, _, _ = mcts.search(
        st, temperature=1e-3, add_noise=False, rng=random.Random(42), allowed_actions={a_fort, a_reck}
    )
    assert chosen == a_fort


def test_asymmetric_sapper_and_brass_echelon_cpp_python_bit_exact():
    """验证新增非对称攻城活工兵保护与多核重兵梯队协同满足镜像零和反对称及 C++/Python <1e-11 逐位一致。"""
    from junqi.eval_expert import evaluate_expert_dual
    from junqi.state import mirror_state

    ensure_default_nnue_loaded()
    # 复盘 Game 2 idx=142：蓝方净胜司+军+师，含 3 雷 + 1 明工 + 1 暗工 vs 红方 3 雷 + 1 明工
    _, pub142, _, _ = _replay_to_idx("games/game_20261129_150905.json", 142)
    w = EvalWeights(nnue_weight=0.0)
    v0_py = evaluate_expert(pub142, 0, w)
    v0_cpp = eval_expert_auto(pub142, 0, w)
    v1_py = evaluate_expert(pub142, 1, w)
    v1_cpp = eval_expert_auto(pub142, 1, w)
    assert abs(v0_py - v0_cpp) < 1e-11
    assert abs(v1_py - v1_cpp) < 1e-11

    _, _, sym0, sym1 = evaluate_expert_dual(pub142, w)
    _, _, msym0, msym1 = evaluate_expert_dual(mirror_state(pub142), w)
    assert abs((sym0 - sym1) + (msym0 - msym1)) < 1e-11

    # 静态与下铁路避兑校验：脱铁道保住唯一明工兵 (8,0)->(8,1) 显著优于盲目兑掉 (8,0)->(3,0)！
    mover_seat = pub142.turn
    after_save = pub142.apply(Action("move", (8, 0), (8, 1)))
    after_trade = pub142.apply(Action("move", (8, 0), (3, 0)))
    assert evaluate_expert(after_save, mover_seat, w) > evaluate_expert(after_trade, mover_seat, w) + 15.0


def test_strategic_sandbox_leak_free_and_conserved():
    """验证四大宏观战略沙盒张量 100% 零暗子泄漏 (ch35==0) 且自博弈起点满足 50 子守恒发牌。"""
    data = build_macro_contrastive_tensors(n_groups=24, seed=2026)
    assert len(data["states"]) >= 24
    assert data["states"].shape[1] == NUM_CHANNELS_V6
    assert float(np.abs(data["states"][:, 35]).max()) == 0.0

    rng = random.Random(99)
    for _ in range(40):
        st, _tag = sample_strategic_curriculum_state(rng)
        assert len(st.board) + len(st.dead) == 50
        # 校验所有在盘 + 阵亡棋子严格满足红蓝各 25 枚标准编制（绝不出现 47 枚工兵占位符）
        gong_cnt = sum(1 for pc in list(st.board.values()) + list(st.dead) if pc.rank == Rank.GONG)
        assert gong_cnt == 6


def test_real_games_macro_decisions_opening_tempo_and_sapper_keep():
    """验证真实对局原盘：Game 2 第 15 手优先邻营翻棋、第 143 手拒绝兑光唯一活工兵。"""
    ensure_default_nnue_loaded()
    model_p = "models/v7_1_74ch_wdl_rl.pt" if os.path.exists("models/v7_1_74ch_wdl_rl.pt") else "models/v7_0_74ch_wdl_macro.pt"
    if not os.path.exists(model_p):
        pytest.skip("V7 模型尚未生成")
    hyb = HybridDecisionEngine(model_path=model_p, tactical_depth=5, time_limit_ms=900, seed=2026)

    # Game 2 Ply 15 (idx=14)：不再从 (7,3)* 跑去吃边角无害红排长 (7,4)，而是翻棋争营
    _, pub14, hist14, av14 = _replay_to_idx("games/game_20261129_150905.json", 14)
    act14 = hyb.choose_actions(pub14, topn=2, avoid=av14 or None, history_counts=hist14)[0][0]
    assert act14.kind == "flip", f"Expected opening flip at G2 idx=14, got {act14}"

    # Game 2 Ply 143 (idx=142)：绝不走 bGONG(8,0)->(3,0) 与红工兵同归于尽锁死雷阵
    _, pub142, hist142, av142 = _replay_to_idx("games/game_20261129_150905.json", 142)
    act142 = hyb.choose_actions(pub142, topn=2, avoid=av142 or None, history_counts=hist142)[0][0]
    assert act142 != Action("move", (8, 0), (3, 0)), f"Should preserve live sapper at G2 idx=142, got {act142}"
