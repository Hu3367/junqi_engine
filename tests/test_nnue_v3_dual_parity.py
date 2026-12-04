"""NNUE v3（1728 -> 192×2 -> 32 -> 1，五分桶 + 80 维行营/堡垒/炸弹/工兵特征）双端 0.0 逐位一致性与向后兼容测试。"""
from __future__ import annotations

import os
import random

import numpy as np
import pytest
import torch

from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, encode_state_blob, eval_expert_auto, junqi_core
from junqi.encoder import encode_state_np
from junqi.eval_expert import evaluate_expert
from junqi.micro_sandbox import make_conserved_state
from junqi.nnue import (
    DEFAULT_NNUE_PATH,
    NNUE_H1_V3,
    NNUE_INPUT_DIM_V3,
    NNUE_NUM_BUCKETS,
    QuantizedNNUE,
    TorchDualPerspectiveNNUE,
    extract_nnue_dense_from_62ch,
    extract_nnue_features_py,
    load_global_nnue_dual,
)
from junqi.p2_dual_distill import scrub_public_state
from junqi.rules import Rank
from junqi.state import Piece, deal


@pytest.mark.skipif(not HAS_CPP_CORE, reason="C++ junqi_core extension required")
def test_nnue_v3_py_cpp_finny_and_dense_bit_exact(tmp_path):
    torch.manual_seed(202680)
    tnet = TorchDualPerspectiveNNUE(
        input_dim=NNUE_INPUT_DIM_V3,
        h1=NNUE_H1_V3,
        num_buckets=NNUE_NUM_BUCKETS,
    )
    # 赋予全部 1728 特征与 5 桶非零权重，充分检验新 80 维特征 + H1=192 + Finny 4-word 差分
    with torch.no_grad():
        tnet.w1.normal_(0.0, 0.06)
        tnet.b1.uniform_(-0.15, 0.25)
        tnet.w2.normal_(0.0, 0.25)
        tnet.w2_delta.normal_(0.0, 0.08)
        tnet.b2.normal_(0.0, 0.15)
        tnet.b2_delta.normal_(0.0, 0.08)
        tnet.w_out.normal_(0.0, 4.0)
        tnet.w_out_delta.normal_(0.0, 1.5)

    qnet = tnet.export_quantized()
    v3_path = str(tmp_path / "test_nnue_v3.jnnue")
    qnet.save(v3_path)

    q_reload = QuantizedNNUE.load(v3_path)
    assert q_reload.input_dim == NNUE_INPUT_DIM_V3
    assert q_reload.h1 == NNUE_H1_V3
    assert q_reload.num_buckets == NNUE_NUM_BUCKETS

    try:
        assert load_global_nnue_dual(v3_path) is True
        rng = random.Random(202681)
        cfg = RuleConfig()
        states_pub = []
        max_py_cpp_inc = 0.0
        max_py_cpp_full = 0.0
        max_antisym = 0.0
        buckets_seen = set()

        # 构造连续合法走子轨迹以重度覆盖 Finny 增量缓存（单步移动、吃子、翻棋、行营进出、quiet>=45）
        for g_idx in range(18):
            st = deal(rng, cfg)
            steps = rng.randint(12, 95)
            for s_i in range(steps):
                if st.is_terminal():
                    break
                acts = st.legal_actions()
                if not acts:
                    break
                st = st.apply(rng.choice(acts))
                if st.is_terminal() or st.my_color() is None:
                    continue
                if s_i % 3 == 0 or s_i >= steps - 4:
                    pub = scrub_public_state(st)
                    # 在部分局手工推高 quiet 测试 1727 (quiet >= 45) 切换
                    if g_idx % 4 == 0 and s_i >= steps - 3:
                        pub = pub.copy()
                        pub.quiet = 46 if (s_i & 1) else 44
                    b = encode_state_blob(pub)
                    fu_py, ft_py = extract_nnue_features_py(pub, 0, include_v3=True)
                    fu_c, ft_c = junqi_core.extract_nnue_features_blob(b, 0)
                    assert sorted(fu_py) == sorted(fu_c), f"v3 us feature mismatch at g={g_idx} s={s_i}"
                    assert sorted(ft_py) == sorted(ft_c), f"v3 them feature mismatch at g={g_idx} s={s_i}"

                    vp0 = q_reload.evaluate(pub, 0)
                    vp1 = q_reload.evaluate(pub, 1)
                    vc_inc0 = junqi_core.eval_nnue_blob(b, 0)
                    vc_inc1 = junqi_core.eval_nnue_blob(b, 1)
                    vc_full0 = junqi_core.eval_nnue_blob_full_refresh(b, 0)

                    max_py_cpp_inc = max(max_py_cpp_inc, abs(vp0 - vc_inc0), abs(vp1 - vc_inc1))
                    max_py_cpp_full = max(max_py_cpp_full, abs(vp0 - vc_full0))
                    max_antisym = max(max_antisym, abs(vp0 + vp1), abs(vc_inc0 + vc_inc1))

                    hid = pub.remaining_hidden_count()
                    hb = (
                        0 if hid <= 0 else 1 if hid <= 2 else 2 if hid <= 5 else 3 if hid <= 10
                        else 4 if hid <= 16 else 5 if hid <= 24 else 6 if hid <= 32 else 7 if hid <= 40 else 8
                    )
                    buckets_seen.add(min(4, (hb + 1) >> 1))
                    if len(states_pub) < 64:
                        states_pub.append(pub)

        # 补充纯明残局（pb=0）覆盖司令/军长在营、唯一工兵、炸弹威慑与高 quiet
        st_eg = make_conserved_state(
            {
                (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
                (2, 1): Piece("r", Rank.SI, True), (4, 1): Piece("r", Rank.SHI, True),
                (3, 2): Piece("b", Rank.ZHA, True), (7, 1): Piece("r", Rank.GONG, True),
                (8, 2): Piece("b", Rank.JUN, True),
            },
            turn=0,
            seat_color={0: "r", 1: "b"},
            cfg=cfg,
        )
        st_eg.quiet = 50
        b_eg = encode_state_blob(st_eg)
        buckets_seen.add(0)
        assert sorted(extract_nnue_features_py(st_eg, 0, include_v3=True)[0]) == sorted(
            junqi_core.extract_nnue_features_blob(b_eg, 0)[0]
        )
        vp_eg = q_reload.evaluate(st_eg, 0)
        vc_eg_inc = junqi_core.eval_nnue_blob(b_eg, 0)
        vc_eg_full = junqi_core.eval_nnue_blob_full_refresh(b_eg, 0)
        max_py_cpp_inc = max(max_py_cpp_inc, abs(vp_eg - vc_eg_inc))
        max_py_cpp_full = max(max_py_cpp_full, abs(vp_eg - vc_eg_full))
        states_pub.append(st_eg)

        assert max_py_cpp_inc == 0.0, f"NNUE v3 Finny incremental mismatch: {max_py_cpp_inc}"
        assert max_py_cpp_full == 0.0, f"NNUE v3 full refresh mismatch: {max_py_cpp_full}"
        assert max_antisym == 0.0, f"NNUE v3 anti-symmetry mismatch: {max_antisym}"

        # 校验 62ch 批量提取 extract_nnue_dense_from_62ch(..., input_dim=1728) 与单态评估 0.0 一致
        x62 = np.stack([encode_state_np(s, seat=s.turn, world=None, in_channels=62) for s in states_pub], axis=0)
        xu, xt = extract_nnue_dense_from_62ch(x62, is_seat_turn=True, input_dim=NNUE_INPUT_DIM_V3)
        assert xu.shape == (len(states_pub), NNUE_INPUT_DIM_V3)
        batch_vals = q_reload.eval_dense_batch(xu, xt)
        single_vals = np.array([q_reload.evaluate(s, s.turn) for s in states_pub], dtype=np.float32)
        assert float(np.abs(batch_vals - single_vals).max()) == 0.0

        # 校验 evaluate_expert 与 eval_expert_auto 在 nnue_weight=0.40 下逐位一致
        w40 = EvalWeights(nnue_weight=0.40)
        assert abs(evaluate_expert(st_eg, 0, w40) - eval_expert_auto(st_eg, 0, w40)) < 1e-11

        # 校验零暗子泄漏：互换未翻暗子真实身份，v3 输出严格 0.0 变化
        st_h1 = deal(random.Random(999), cfg)
        for _ in range(10):
            st_h1 = st_h1.apply(st_h1.legal_actions()[0])
        h_pos = [p for p, pc in st_h1.board.items() if not pc.revealed]
        assert len(h_pos) >= 2
        st_h2 = st_h1.copy()
        st_h2.board[h_pos[0]], st_h2.board[h_pos[1]] = st_h2.board[h_pos[1]], st_h2.board[h_pos[0]]
        assert junqi_core.eval_nnue_blob(encode_state_blob(st_h1), 0) == junqi_core.eval_nnue_blob(
            encode_state_blob(st_h2), 0
        )
    finally:
        load_global_nnue_dual(DEFAULT_NNUE_PATH)


@pytest.mark.skipif(not HAS_CPP_CORE, reason="C++ junqi_core extension required")
def test_nnue_v2_to_v3_zero_perturbation_warmstart_and_v8_compat(tmp_path):
    if not os.path.isfile("models/nnue_v8_mb.jnnue"):
        pytest.skip("nnue_v8_mb.jnnue not found")

    q_v8 = QuantizedNNUE.load("models/nnue_v8_mb.jnnue")
    t_v3 = TorchDualPerspectiveNNUE(
        input_dim=NNUE_INPUT_DIM_V3,
        h1=NNUE_H1_V3,
        num_buckets=NNUE_NUM_BUCKETS,
    )
    t_v3.load_from_quantized(q_v8)
    q_v3_ws = t_v3.export_quantized()
    v3_ws_path = str(tmp_path / "nnue_v3_ws_from_v8.jnnue")
    q_v3_ws.save(v3_ws_path)

    cfg = RuleConfig()
    rng = random.Random(202682)
    samples = []
    for _ in range(12):
        st = deal(rng, cfg)
        for _ in range(rng.randint(8, 50)):
            if st.is_terminal():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        if not st.is_terminal() and st.my_color() is not None:
            samples.append(scrub_public_state(st))

    try:
        # 1. 现役 v8 (v2 1648x128) 双端 0.0 一致
        assert load_global_nnue_dual("models/nnue_v8_mb.jnnue") is True
        v8_vals = []
        for s in samples:
            b = encode_state_blob(s)
            vp = q_v8.evaluate(s, 0)
            vc = junqi_core.eval_nnue_blob(b, 0)
            assert abs(vp - vc) == 0.0
            v8_vals.append(vp)

        # 2. v3 零扰动升维热启动后，与源 v8 逐位 0.0 等价！
        assert load_global_nnue_dual(v3_ws_path) is True
        for s, ref_v in zip(samples, v8_vals):
            b = encode_state_blob(s)
            vp3 = q_v3_ws.evaluate(s, 0)
            vc3 = junqi_core.eval_nnue_blob(b, 0)
            assert abs(vp3 - vc3) == 0.0
            assert abs(vp3 - ref_v) == 0.0, f"v2->v3 warmstart drifted: {vp3} vs {ref_v}"
    finally:
        load_global_nnue_dual(DEFAULT_NNUE_PATH)
