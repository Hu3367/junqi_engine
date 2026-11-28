"""阶段 B（P1 / P2 / P4）Stockfish 风格五阶段多分桶 NNUE v5（Version 2 `.jnnue`）专项验收单测：
1. Version 1 旧版 `.jnnue` 100% 向后兼容加载与输出零漂移；
2. Version 2 五分桶（`pb=0..4`）独立分桶路由验证：修改单一桶权重仅改变对应暗子数区间的估值，其余 4 桶逐位不变；
3. Python `QuantizedNNUE.evaluate`、`eval_dense_batch`、C++ 全量重算 `eval_nnue_blob_full_refresh` 与
   C++ 线程局部 Finny Table 增量更新 `eval_nnue_blob` 在跨阶段连续走子/翻棋序列（跨越全部 5 个阶段桶 `pb=4->3->2->1->0`）上
   逐位 `0.0` 误差恒等；
4. 严格零暗子身份泄漏、严格零和反对称（`eval(s, 0) == -eval(s, 1)`）与严格行棋方无关（Turn-Invariant）；
5. 五分桶 C++ AVX2 单叶增量推理耗时 `< 200 ns`。
"""
from __future__ import annotations

import os
import random
import tempfile

import numpy as np
import torch

from junqi.config import RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, encode_state_blob
from junqi.encoder import NUM_CHANNELS_V3, encode_state_np
from junqi.micro_sandbox import gen_micro_scenario, make_conserved_state
from junqi.nnue import (
    NNUE_NUM_BUCKETS,
    QuantizedNNUE,
    TorchDualPerspectiveNNUE,
    _hidden_bucket,
    _phase_bucket_from_hb,
    clear_global_nnue_dual,
    ensure_default_nnue_loaded,
    extract_nnue_dense_from_62ch,
    load_global_nnue_dual,
)
from junqi.rules import Rank
from junqi.state import GameState, Piece, deal


def _make_state_with_exact_hidden_count(target_hidden: int, seed: int = 2026) -> GameState:
    """从合法发牌出发，翻开指定数量暗子以精确落入任意目标 hidden_count (0..48)。"""
    rng = random.Random(seed + target_hidden * 37)
    st = deal(rng, RuleConfig())
    # 先首翻两次定色
    for _ in range(2):
        flips = [a for a in st.legal_actions() if a.kind == "flip"]
        st = st.apply(rng.choice(flips))

    # 直接将多余暗子翻为公开态（保持总兵力严格守恒且合法）
    hid_positions = [pos for pos, pc in st.board.items() if not pc.revealed]
    rng.shuffle(hid_positions)
    need_reveal = max(0, len(hid_positions) - target_hidden)
    new_board = dict(st.board)
    for pos in hid_positions[:need_reveal]:
        pc = new_board[pos]
        new_board[pos] = Piece(pc.color, pc.rank, True)
    return GameState(
        board=new_board,
        dead=list(st.dead),
        seat_color=dict(st.seat_color),
        turn=st.turn,
        first_flip_done=True,
        ply=st.ply + need_reveal,
        quiet=st.quiet,
        cfg=st.cfg,
    )


def test_v1_backward_compatibility_and_v2_bucket_isolation() -> None:
    assert HAS_CPP_CORE
    import junqi_core

    try:
        # 1. 验证现有 v1 模型加载与双端 0.0 对齐
        assert os.path.isfile("models/nnue_v4_v5co.jnnue")
        q_v1 = QuantizedNNUE.load("models/nnue_v4_v5co.jnnue")
        assert q_v1.num_buckets == 1
        assert load_global_nnue_dual("models/nnue_v4_v5co.jnnue")
        for h_cnt in (0, 3, 10, 24, 40):
            st = _make_state_with_exact_hidden_count(h_cnt, seed=11)
            blob = encode_state_blob(st)
            assert q_v1.evaluate(st, 0) == junqi_core.eval_nnue_blob(blob, 0)
            assert q_v1.evaluate(st, 0) == junqi_core.eval_nnue_blob_full_refresh(blob, 0)

        # 2. 构造五分桶 v2 模型，并验证单桶隔离性（改动 pb=2 不影响 pb=0,1,3,4）
        torch.manual_seed(202658)
        t_mb = TorchDualPerspectiveNNUE(num_buckets=NNUE_NUM_BUCKETS)
        with torch.no_grad():
            t_mb.w2_delta.normal_(0.0, 0.25)
            t_mb.w_out_delta.normal_(0.0, 2.5)
        q_base = t_mb.export_quantized()
        assert q_base.num_buckets == NNUE_NUM_BUCKETS

        # 代表 5 个阶段桶的典型暗子数：0->pb0, 3->pb1, 10->pb2, 24->pb3, 40->pb4
        bucket_h_samples = [(0, 0), (1, 3), (2, 10), (3, 24), (4, 40)]
        sample_states = {}
        for pb_exp, h_cnt in bucket_h_samples:
            assert _phase_bucket_from_hb(_hidden_bucket(h_cnt)) == pb_exp
            sample_states[pb_exp] = _make_state_with_exact_hidden_count(h_cnt, seed=99)

        with tempfile.TemporaryDirectory() as td:
            p_base = os.path.join(td, "mb_base.jnnue")
            q_base.save(p_base)
            assert os.path.getsize(p_base) == 505_040
            assert load_global_nnue_dual(p_base)
            base_vals = {pb: junqi_core.eval_nnue_blob(encode_state_blob(st), 0) for pb, st in sample_states.items()}

            # 翻转 pb=2 的输出权重符号，其余 4 个桶权重保持逐字节原样
            w_out_mod = q_base.w_out_buckets.copy()
            w_out_mod[2] = -w_out_mod[2]
            q_mod = QuantizedNNUE(q_base.w1, q_base.b1, q_base.w2_buckets, q_base.b2_buckets, w_out_mod)
            p_mod = os.path.join(td, "mb_mod.jnnue")
            q_mod.save(p_mod)
            assert load_global_nnue_dual(p_mod)

            for pb, st in sample_states.items():
                v_cpp = junqi_core.eval_nnue_blob(encode_state_blob(st), 0)
                v_py = q_mod.evaluate(st, 0)
                assert v_cpp == v_py
                if pb == 2:
                    assert v_cpp == -base_vals[pb] and v_cpp != 0.0
                else:
                    assert v_cpp == base_vals[pb], f"pb={pb} 被跨桶污染: {v_cpp} vs {base_vals[pb]}"
    finally:
        clear_global_nnue_dual()
        ensure_default_nnue_loaded()


def test_v2_finny_cross_bucket_transitions_bit_exact_and_sub_200ns() -> None:
    assert HAS_CPP_CORE
    import junqi_core

    try:
        torch.manual_seed(777)
        t_mb = TorchDualPerspectiveNNUE(num_buckets=NNUE_NUM_BUCKETS)
        with torch.no_grad():
            t_mb.w2_delta.normal_(0.0, 0.30)
            t_mb.b2_delta.normal_(0.0, 0.50)
            t_mb.w_out_delta.normal_(0.0, 3.0)
        q_mb = t_mb.export_quantized()

        with tempfile.TemporaryDirectory() as td:
            jpath = os.path.join(td, "v5_mb_test.jnnue")
            q_mb.save(jpath)
            assert load_global_nnue_dual(jpath)

            # 模拟一整盘从 48 暗子一路翻开+吃子杀至 0 暗子（完整穿越 pb=4->3->2->1->0 全部边界！）
            rng = random.Random(20261128)
            seen_pbs = set()
            batch_states = []
            for g in range(6):
                st = deal(random.Random(5000 + g), RuleConfig())
                for step in range(95):
                    if st.is_terminal():
                        break
                    acts = st.legal_actions()
                    if not acts:
                        break
                    # 偏向翻棋以快速贯穿全部 5 个阶段桶边界
                    flips = [a for a in acts if a.kind == "flip"]
                    act = rng.choice(flips) if (flips and rng.random() < 0.65) else rng.choice(acts)
                    st = st.apply(act)
                    if st.my_color() is None or st.is_terminal():
                        continue

                    h_cnt = sum(1 for pc in st.board.values() if not pc.revealed)
                    pb = _phase_bucket_from_hb(_hidden_bucket(h_cnt))
                    seen_pbs.add(pb)
                    batch_states.append(st)

                    blob = encode_state_blob(st)
                    for seat in (0, 1):
                        v_inc = junqi_core.eval_nnue_blob(blob, seat)
                        v_ref = junqi_core.eval_nnue_blob_full_refresh(blob, seat)
                        v_py = q_mb.evaluate(st, seat)
                        assert v_inc == v_ref, f"Finny cross-bucket mismatch g={g} step={step} pb={pb}: {v_inc} != {v_ref}"
                        assert v_inc == v_py, f"Py/C++ mismatch g={g} step={step} pb={pb}: {v_py} != {v_inc}"
                    # 严格零和反对称
                    assert junqi_core.eval_nnue_blob(blob, 0) == -junqi_core.eval_nnue_blob(blob, 1)

            assert seen_pbs == {0, 1, 2, 3, 4}, f"未能覆盖全部 5 个阶段桶: {seen_pbs}"

            # 验证 eval_dense_batch 与逐状态 C++ 推理逐位 0.0 对齐
            sub_states = batch_states[::5][:60]
            arrs = np.stack([encode_state_np(s, seat=s.turn, world=None, in_channels=NUM_CHANNELS_V3) for s in sub_states])
            xu, xt = extract_nnue_dense_from_62ch(arrs, is_seat_turn=True)
            batch_vals = q_mb.eval_dense_batch(xu, xt)
            for idx, s in enumerate(sub_states):
                v_cpp = junqi_core.eval_nnue_blob(encode_state_blob(s), s.turn)
                assert abs(float(batch_vals[idx]) - v_cpp) == 0.0

            # 验证零暗子泄漏
            st_dark = _make_state_with_exact_hidden_count(20, seed=314)
            v0 = junqi_core.eval_nnue_blob(encode_state_blob(st_dark), 0)
            hid_sq = [p for p, pc in st_dark.board.items() if not pc.revealed]
            hid_pcs = [st_dark.board[p] for p in hid_sq]
            rng.shuffle(hid_pcs)
            perm_b = dict(st_dark.board)
            for p, pc in zip(hid_sq, hid_pcs):
                perm_b[p] = pc
            st_perm = GameState(
                board=perm_b, dead=list(st_dark.dead), seat_color=dict(st_dark.seat_color),
                turn=st_dark.turn, first_flip_done=True, ply=st_dark.ply, quiet=st_dark.quiet, cfg=st_dark.cfg,
            )
            assert v0 == junqi_core.eval_nnue_blob(encode_state_blob(st_perm), 0)

            # 验证五分桶 C++ 单叶增量延迟 < 200 ns
            st_bench = gen_micro_scenario("bomb_commander_duel", random.Random(2026), RuleConfig())
            blob_bench = encode_state_blob(st_bench)
            junqi_core.bench_nnue_incremental_ns(blob_bench, 5000)
            ns_eval = junqi_core.bench_nnue_incremental_ns(blob_bench, 250_000)
            print(f"\n[NNUE-v5 MultiBucket Bench] C++ AVX2 单次增量推理耗时: {ns_eval:.1f} ns")
            assert 0.0 < ns_eval < 200.0, f"五分桶 NNUE 延迟超限: {ns_eval:.1f} ns"
    finally:
        clear_global_nnue_dual()
        ensure_default_nnue_loaded()
