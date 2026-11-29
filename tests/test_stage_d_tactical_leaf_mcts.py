"""Stage D (P3) 专项单测：纯公共态 C++ 浅层 QSearch 叶节点战术校准与 74ch/62ch 跨通道自博弈回归。

验收契约（遵守 AGENTS.md 与 AI_TRAINING_AND_HUMAN_PLAY_PLAN.md §2.2 / §5 P3）：
1. 零暗子身份泄漏：在 `tactical_leaf_qsearch=True`（含串行 `batch_size=1` 与波式 `batch_size=8`）下，
   置换未翻暗子真实底牌（保持公开剩余池 `remaining_types()` 不变）时，`_encode_public_state_blob`、
   `chosen_act`、`pi_vec` 与 `root_value` 必须 100% 逐位一致；
2. 战术送子即罚与真弃子诱杀免罚：
   - 平坦零估值哑网络下，`tactical_leaf_qsearch=True` 能识别并重罚铁道送师长昏招，同时对「团长诱师长、军长反吃」的真弃子绝不误罚；
   - 叶子存在一步合法拔旗时直接校准至 `>= 0.99`；
3. 74ch 候选网络 vs 62ch 历史网络跨代自博弈端到端冒烟：
   产出样本严格为 `(74, 12, 5)`、`ch35 == 0.0` 且概率和为 `1.0`。
"""
from __future__ import annotations

import random

import numpy as np
import torch

from junqi.config import RuleConfig
from junqi.mcts import MCTS, _calibrate_tactical_leaf_value, _encode_public_state_blob
from junqi.net import JunqiNet
from junqi.rules import Rank
from junqi.state import Action, GameState, Piece, deal
from junqi.train_rl import play_selfplay_game


class _FlatZeroNet:
    """恒定返回均匀先验与 0.0 价值的纯公共态桩网络，用于隔离检验叶节点战术校准。"""

    def predict_state(self, state: GameState, seat: int = 0, world=None, history_counts=None, device="cpu", acts=None, **kw):
        assert world is None, "严禁向网络传入非空 world"
        legal = acts if acts is not None else state.legal_actions()
        u = 1.0 / max(1, len(legal))
        return {a: u for a in legal}, 0.0

    def predict_batch(self, items, device="cpu"):
        out = []
        for it in items:
            st, seat, world = it[0], it[1], it[2]
            acts = it[4] if len(it) > 4 else None
            out.append(self.predict_state(st, seat=seat, world=world, acts=acts))
        return out


def _shuffle_hidden_pieces(st: GameState, seed: int = 99) -> GameState:
    """保持公开明子与公开暗池构成不变，彻底洗牌所有未翻暗格的真实底牌身份。"""
    cp = st.copy()
    hidden_positions = [pos for pos, pc in cp.board.items() if not pc.revealed]
    hidden_pieces = [Piece(cp.board[p].color, cp.board[p].rank, revealed=False) for p in hidden_positions]
    rng = random.Random(seed)
    rng.shuffle(hidden_pieces)
    for pos, pc in zip(hidden_positions, hidden_pieces):
        cp.board[pos] = pc
    return cp


def test_tactical_leaf_zero_dark_card_leakage():
    rng = random.Random(20261129)
    st = deal(rng, RuleConfig())
    # 翻开若干棋子形成既有明子又有大量未翻暗子的中前盘混合态
    for pos in [(1, 0), (1, 4), (5, 0), (5, 2), (6, 0), (6, 4), (10, 0), (10, 4)]:
        if pos in st.board and not st.board[pos].revealed:
            st = st.apply(Action("flip", pos))
    # 清空中间一列制造真实铁道吃子交锋路径
    my_c = st.my_color() or "r"
    opp_c = "b" if my_c == "r" else "r"
    st.board[(2, 0)] = Piece(my_c, Rank.SHI, revealed=True)
    st.board[(3, 0)] = Piece(opp_c, Rank.JUN, revealed=True)
    for r in (4, 5):
        st.board.pop((r, 0), None)

    st_shuf = _shuffle_hidden_pieces(st, seed=777)
    assert st.remaining_types() == st_shuf.remaining_types()
    assert _encode_public_state_blob(st) == _encode_public_state_blob(st_shuf)

    net = _FlatZeroNet()
    for bsz in (1, 8):
        m1 = MCTS(net, simulations=24, batch_size=bsz, use_gumbel=True, tactical_leaf_qsearch=True)
        m2 = MCTS(net, simulations=24, batch_size=bsz, use_gumbel=True, tactical_leaf_qsearch=True)
        act1, pi1, _, _, rv1 = m1.search(st, temperature=0.0, add_noise=False, rng=random.Random(42))
        act2, pi2, _, _, rv2 = m2.search(st_shuf, temperature=0.0, add_noise=False, rng=random.Random(42))
        assert act1 == act2
        assert np.allclose(pi1, pi2, atol=0.0)
        assert rv1 == rv2


def test_tactical_leaf_punishes_blunder_and_spares_sound_bait():
    cfg = RuleConfig(flag_needs_mines_cleared=False, flag_gong_only=False)
    st = GameState(board={}, turn=0, seat_color={0: "r", 1: "b"}, first_flip_done=True, cfg=cfg)
    st.board[(0, 1)] = Piece("b", Rank.QI, revealed=True)
    st.board[(11, 1)] = Piece("r", Rank.QI, revealed=True)
    # 红师长在 (6, 1)，若走到 (6, 0) 左纵铁道会被 (1, 0) 蓝军长直接长程冲杀白吃；
    # 若退入 (7, 1) 行营则绝对安全（双方其余子力均稳居行营互不挂子）
    st.board[(6, 1)] = Piece("r", Rank.SHI, revealed=True)
    st.board[(1, 0)] = Piece("b", Rank.JUN, revealed=True)
    st.board[(9, 3)] = Piece("r", Rank.JUN, revealed=True)
    st.board[(2, 3)] = Piece("b", Rank.SHI, revealed=True)
    st.board[(0, 3)] = Piece("b", Rank.PAI, revealed=False)
    st.board[(11, 3)] = Piece("r", Rank.PAI, revealed=False)

    blunder_act = Action("move", (6, 1), (6, 0))
    safe_act = Action("move", (6, 1), (7, 1))
    legal = st.legal_actions()
    assert blunder_act in legal and safe_act in legal

    net = _FlatZeroNet()
    m_off = MCTS(net, simulations=32, batch_size=1, use_gumbel=True, tactical_leaf_qsearch=False)
    out_root_off = []
    m_off.search(st, temperature=0.0, add_noise=False, rng=random.Random(1), _debug_out_root=out_root_off)
    assert abs(out_root_off[0].children[blunder_act].q_value) < 1e-6

    m_on = MCTS(net, simulations=32, batch_size=1, use_gumbel=True, tactical_leaf_qsearch=True)
    out_root_on = []
    chosen, _, _, _, _ = m_on.search(st, temperature=0.0, add_noise=False, rng=random.Random(1), _debug_out_root=out_root_on)
    q_blunder = out_root_on[0].children[blunder_act].q_value
    q_safe = out_root_on[0].children[safe_act].q_value
    assert q_blunder < -0.15, f"预期铁道送师长被显著扣分，实测 q_blunder={q_blunder}"
    assert q_safe > q_blunder + 0.15
    assert chosen != blunder_act

    # 真弃子诱杀免罚检验：红团长在 (5, 0)，蓝师长在 (2, 0)，但红司令在 (9, 0) 同轨架炮护航！
    # 蓝师长若吃红团长，下一层会被红司令立刻反吃净亏师长，故蓝方在 (5,0) 叶子的真实净战术收益 <= 0
    bait_leaf = GameState(board={}, turn=1, seat_color={0: "r", 1: "b"}, first_flip_done=True, cfg=cfg)
    bait_leaf.board[(0, 1)] = Piece("b", Rank.QI, revealed=True)
    bait_leaf.board[(11, 1)] = Piece("r", Rank.QI, revealed=True)
    bait_leaf.board[(5, 0)] = Piece("r", Rank.TUAN, revealed=True)
    bait_leaf.board[(2, 0)] = Piece("b", Rank.SHI, revealed=True)
    bait_leaf.board[(9, 0)] = Piece("r", Rank.SI, revealed=True)
    # 纯明 2v1 (SI+TUAN vs SHI) 触发 C++ 逆推残局库精确判蓝必败 (-0.98)
    assert _calibrate_tactical_leaf_value(bait_leaf, bait_leaf.legal_actions(), 0.0) <= -0.98
    # 附带未翻暗子进入常规中盘态时，QSearch 识别反吃诱杀，绝不给蓝方虚增正价值
    bait_leaf.board[(0, 3)] = Piece("b", Rank.PAI, revealed=False)
    bait_leaf.board[(11, 3)] = Piece("r", Rank.PAI, revealed=False)
    v_bait = _calibrate_tactical_leaf_value(bait_leaf, bait_leaf.legal_actions(), 0.0)
    assert abs(v_bait - 0.0) < 1e-6, f"真弃子诱杀不应给对手虚增叶价值，实测 v_bait={v_bait}"

    # 一步合法夺旗直接校准至 >= 0.99
    flag_leaf = GameState(board={}, turn=0, seat_color={0: "r", 1: "b"}, first_flip_done=True, cfg=cfg)
    flag_leaf.board[(0, 1)] = Piece("b", Rank.QI, revealed=True)
    flag_leaf.board[(1, 1)] = Piece("r", Rank.GONG, revealed=True)
    flag_leaf.board[(11, 1)] = Piece("r", Rank.QI, revealed=True)
    v_flag = _calibrate_tactical_leaf_value(flag_leaf, flag_leaf.legal_actions(), -0.2)
    assert v_flag >= 0.99


def test_cross_channel_74ch_vs_62ch_selfplay_smoke():
    torch.manual_seed(2026)
    net74 = JunqiNet(
        in_channels=74,
        num_blocks=2,
        channels=32,
        scalar_skip=True,
        attn_blocks=1,
        use_pointer_policy=True,
        use_card_scalars=True,
        ptr_dim=16,
    ).eval()
    net62 = JunqiNet(
        in_channels=62,
        num_blocks=2,
        channels=32,
        scalar_skip=True,
        attn_blocks=1,
        use_pointer_policy=True,
        use_card_scalars=True,
        ptr_dim=16,
    ).eval()

    p_samples, v_samples, pub_v_samples, rec = play_selfplay_game(
        net74,
        net1=net62,
        sims=8,
        mcts_batch_size=4,
        seed=20261129,
        micro_prob=1.0,
        resign_enabled=False,
        use_gumbel=True,
        tactical_leaf_qsearch=True,
    )
    assert rec["plies"] > 0
    assert len(p_samples) > 0
    for st_arr, mk_arr, pi_vec, _ph in p_samples:
        assert st_arr.shape == (74, 12, 5)
        assert float(np.abs(st_arr[35]).max()) == 0.0
        assert mk_arr.shape == (3650,)
        assert abs(float(pi_vec.sum()) - 1.0) < 1e-4
    for arr, z_cls, _ph, _mode in pub_v_samples:
        assert arr.shape == (74, 12, 5)
        assert z_cls in (0, 1, 2)
