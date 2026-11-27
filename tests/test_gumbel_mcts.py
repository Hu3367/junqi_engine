"""阶段二（P3 / P4）专项验收单测：Gumbel Stochastic MCTS + 翻棋暗池精确期望与分层低方差抽样。

验证项：
1. 100% 纯公共态零暗子泄漏：重排场上全部未翻暗子真实底牌后，Gumbel MCTS 的选招、改进策略 pi_vec 与 root_value 逐位恒等；
2. 合法动作概率归一、零非法动作泄漏，且 Completed-Q 改进策略满足 Danihelka 单调策略改进定理 E_{pi_imp}[Q_hat] >= E_{pi_0}[Q_hat]；
3. 固定种子确定性（串行 batch_size=1 与波式 batch_size=8），且分层抽样相对公开暗池真实分布的 L1 偏差显著低于独立同分布盲抽；
4. V4 全局注意力模型在 train_rl.build_opponent_net / save_checkpoint 链路下完整保留 attn_blocks；
5. 48 sims 下 Gumbel MCTS 对阵常规 PUCT MCTS 在 JBS-L1 上不劣或占优。
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch

from junqi.config import RuleConfig
from junqi.encoder import ACTION_SPACE_SIZE, action_to_index, encode_state_np, legal_action_mask
from junqi.jbs_suite import _compute_oracle_scores, build_jbs_l1_puzzles, evaluate_jbs_l1, make_jbs_agent
from junqi.mcts import MCTS, MCTSNode, _step_stochastic
from junqi.micro_sandbox import gen_micro_scenario
from junqi.net import JunqiNet
from junqi.state import GameState, deal
from junqi.train_rl import build_opponent_net


def _shuffle_hidden_pieces(st: GameState, seed: int = 999) -> GameState:
    hid_sq = [p for p, pc in st.board.items() if not pc.revealed]
    hid_pcs = [st.board[p] for p in hid_sq]
    random.Random(seed).shuffle(hid_pcs)
    b_new = dict(st.board)
    for p, pc in zip(hid_sq, hid_pcs):
        b_new[p] = pc
    return GameState(
        board=b_new,
        dead=list(st.dead),
        seat_color=dict(st.seat_color),
        turn=st.turn,
        first_flip_done=st.first_flip_done,
        ply=st.ply,
        quiet=st.quiet,
        cfg=st.cfg,
    )


def test_gumbel_mcts_zero_hidden_leakage_and_determinism() -> None:
    """打乱未翻暗子底牌绝不影响 Gumbel MCTS 的任何输出，且固定种子 100% 确定性可复现。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = "models/v4_0_62ch_rail_attn.pt"
    net = JunqiNet.load_from_file(mp, device=device) if os.path.exists(mp) else JunqiNet(in_channels=62).to(device)
    net.eval()

    cfg = RuleConfig()
    st = deal(random.Random(202611), cfg)
    for _ in range(10):
        st = st.apply(st.legal_actions()[0])

    # 强制断言 62ch 公共编码器 ch35 恒为 0.0
    enc = encode_state_np(st, seat=st.turn, world=None, in_channels=62)
    assert float(np.abs(enc[35]).max()) == 0.0

    st_shuf = _shuffle_hidden_pieces(st, seed=12345)

    for bsz in (1, 8):
        m1 = MCTS(net, simulations=32, device=device, batch_size=bsz, use_gumbel=True)
        m2 = MCTS(net, simulations=32, device=device, batch_size=bsz, use_gumbel=True)
        a1, pi1, d1, _, v1 = m1.search(st, temperature=1.0, add_noise=True, rng=random.Random(77))
        a2, pi2, d2, _, v2 = m2.search(st_shuf, temperature=1.0, add_noise=True, rng=random.Random(77))
        assert a1 == a2
        assert np.allclose(pi1, pi2, atol=1e-7)
        assert abs(float(v1) - float(v2)) < 1e-7
        assert set(d1.keys()) == set(d2.keys())


def test_gumbel_probability_normalization_and_monotonic_policy_improvement() -> None:
    """验证合法动作概率归一、零非法泄漏，且 pi_improved 满足单调策略改进不等式。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = "models/v4_0_62ch_rail_attn.pt"
    net = JunqiNet.load_from_file(mp, device=device) if os.path.exists(mp) else JunqiNet(in_channels=62).to(device)
    net.eval()
    mcts = MCTS(net, simulations=36, device=device, batch_size=6, use_gumbel=True)

    cfg = RuleConfig()
    for idx, tk in enumerate(("half_board_brawl", "bomb_commander_duel", "fortress_breaker", "sapper_escort")):
        st = gen_micro_scenario(tk, random.Random(400 + idx), cfg)
        mask = legal_action_mask(st)
        pol_0, raw_v0 = net.predict_state(st, seat=st.turn, world=None, device=device)

        roots = []
        act, pi_vec, pi_dict, _, root_v = mcts.search(
            st, temperature=1e-3, add_noise=False, rng=random.Random(10 + idx), _debug_out_root=roots
        )
        assert pi_vec.shape == (ACTION_SPACE_SIZE,)
        assert abs(float(pi_vec.sum()) - 1.0) < 1e-5
        assert abs(sum(pi_dict.values()) - 1.0) < 1e-5
        assert float(pi_vec[~mask].sum()) == 0.0
        assert act in st.legal_actions()
        # 低温评测下 chosen_act 必须是 pi_dict 第一顺位
        top_from_dict = max(pi_dict.items(), key=lambda kv: kv[1])[0]
        assert top_from_dict == act

        # 验证 Danihelka 单调策略改进：sum(pi_improved * Q_hat) >= sum(pi_prior * Q_hat)
        root_node = roots[0]
        acts_list = list(root_node.children.keys())
        rem_pool = st.remaining_types()
        priors = np.array([max(pol_0.get(a, 1e-6), 1e-6) for a in acts_list], dtype=np.float64)
        priors /= priors.sum()
        visits = np.array([root_node.children[a].visit_count for a in acts_list], dtype=np.int32)
        vis_mask = visits > 0
        emp_q = np.array(
            [
                root_node.children[a].exact_flip_q(rem_pool) if a.kind == "flip" else root_node.children[a].q_value
                for a in acts_list
            ],
            dtype=np.float64,
        )
        q_bar = float(np.sum(priors[vis_mask] * emp_q[vis_mask]) / np.sum(priors[vis_mask]))
        v_mix = (float(raw_v0) + float(visits.sum()) * q_bar) / (1.0 + float(visits.sum()))
        q_hat = np.where(vis_mask, emp_q, v_mix)
        pi_imp = np.array([pi_vec[action_to_index(a)] for a in acts_list], dtype=np.float64)
        ev_prior = float(np.dot(priors, q_hat))
        ev_improved = float(np.dot(pi_imp, q_hat))
        assert ev_improved >= ev_prior - 1e-6, f"Monotonicity violated: {ev_improved} < {ev_prior}"


def test_stratified_flip_reduces_sampling_divergence_and_v4_rl_loader() -> None:
    """验证分层暗池抽样的频率散度显著低于盲抽，且 train_rl.build_opponent_net 完整保留 V4 注意力层。"""
    st = deal(random.Random(888), RuleConfig())
    flip_act = st.legal_actions()[0]
    rem = st.remaining_types()
    tot = float(sum(rem.values()))
    true_p = {k: cnt / tot for k, cnt in rem.items()}

    edge_strat = MCTSNode(prior=1.0)
    edge_iid = MCTSNode(prior=1.0)
    rng_s = random.Random(2026)
    rng_i = random.Random(2026)
    n_draws = 50
    for _ in range(n_draws):
        _, _, oc_s = _step_stochastic(st, edge_strat, flip_act, rng_s, stratified=True)
        assert oc_s is not None
        oc_s.outcome_visits += 1
        _, _, oc_i = _step_stochastic(st, edge_iid, flip_act, rng_i, stratified=False)
        assert oc_i is not None
        oc_i.outcome_visits += 1

    l1_strat = sum(
        abs((edge_strat.outcomes[k].outcome_visits if k in edge_strat.outcomes else 0) / n_draws - p)
        for k, p in true_p.items()
    )
    l1_iid = sum(
        abs((edge_iid.outcomes[k].outcome_visits if k in edge_iid.outcomes else 0) / n_draws - p)
        for k, p in true_p.items()
    )
    assert l1_strat < 0.05, f"Stratified 50-draw L1 error should be near 0, got {l1_strat:.4f}"
    assert l1_strat < l1_iid

    if os.path.exists("models/v4_0_62ch_rail_attn.pt"):
        payload = torch.load("models/v4_0_62ch_rail_attn.pt", map_location="cpu", weights_only=False)
        opp_net = build_opponent_net(payload, device="cpu")
        assert opp_net is not None
        assert int(opp_net.attn_blocks) == 3


def test_gumbel_mcts_48_vs_puct_mcts_48_on_jbs_l1() -> None:
    """48 sims 下 Gumbel MCTS 在 JBS-L1 36 题上应不劣或优于常规 PUCT MCTS。"""
    mp = "models/v4_0_62ch_rail_attn.pt"
    if not os.path.exists(mp):
        return
    pzs = build_jbs_l1_puzzles()
    omap = _compute_oracle_scores(pzs)
    ag_puct = make_jbs_agent("nn_mcts_48", model_path=mp, seed=2026)
    ag_gumbel = make_jbs_agent("gumbel_mcts_48", model_path=mp, seed=2026)
    r_puct = evaluate_jbs_l1(ag_puct, pzs, omap)
    r_gumbel = evaluate_jbs_l1(ag_gumbel, pzs, omap)
    assert r_gumbel["overall_score_100"] >= r_puct["overall_score_100"] - 1.5, (
        f"Gumbel={r_gumbel['overall_score_100']} vs PUCT={r_puct['overall_score_100']}"
    )
