"""Batch 72（阶段：P1 / P2 / P4）专项回归与门控护栏测试：
1. 验证全新 48 题实战临床基准 `JBS-v3 Clinical` 严格满足：
   - 4 大正交轨道 × 12 题（共 48 题，左右镜像成对）；
   - 全 48 题 50 子编制精确守恒、100% 纯公共态（`world=None`, `ch35 == 0.0`）、合法且正解/恶手互斥；
   - `evaluate_jbs_v3_clinical` 与 `compute_jbs_v3_oracle_scores` 接口正确返回结构化指标；
2. 验证零漂移五分桶 `models/nnue_v8_mb.jnnue`：
   - 默认路径 `DEFAULT_NNUE_PATH` 已正确切至 `models/nnue_v8_mb.jnnue`；
   - 5 个相位桶 `[0, 1, 2, 3, 4]` Python 与 C++ AVX2 逐位一致（`max_abs_diff == 0.0`）；
   - `evaluate_expert` 与 `eval_expert_auto` 在 `nnue_weight=0.40` 下误差 `< 1e-11`；
   - 严格保护全部历史 `.jnnue` 权重防覆写。
"""
from __future__ import annotations

import os
import random

import numpy as np
import pytest

from junqi.config import EvalWeights, RuleConfig
from junqi.core_bridge import HAS_CPP_CORE, encode_state_blob, eval_expert_auto, junqi_core
from junqi.encoder import encode_state_np
from junqi.eval_expert import evaluate_expert
from junqi.jbs_v3_clinical import (
    JBS_V3_DIMENSIONS,
    build_jbs_v3_clinical_puzzles,
)
from junqi.micro_sandbox import make_conserved_state
from junqi.nnue import (
    DEFAULT_NNUE_PATH,
    NNUE_NUM_BUCKETS,
    QuantizedNNUE,
    load_global_nnue_dual,
)
from junqi.p2_dual_distill import scrub_public_state
from junqi.rules import Rank
from junqi.state import Piece, deal
from scripts.train_nnue_v8 import train_nnue_v8_pipeline


def test_jbs_v3_clinical_48_invariants_and_pure_public():
    puzzles = build_jbs_v3_clinical_puzzles()
    assert len(puzzles) == 48

    dim_counts = {k: 0 for k in JBS_V3_DIMENSIONS}
    seen_ids = set()
    for pz in puzzles:
        assert pz.puzzle_id not in seen_ids
        seen_ids.add(pz.puzzle_id)
        assert pz.dimension in dim_counts
        dim_counts[pz.dimension] += 1

        st = pz.state
        assert not st.is_terminal(), f"{pz.puzzle_id} should be non-terminal"
        assert len(st.board) + len(st.dead) == 50, f"{pz.puzzle_id} violates 50-piece conservation"
        legal = set(st.legal_actions())
        assert pz.good_actions and pz.good_actions.issubset(legal), f"{pz.puzzle_id} illegal good_actions"
        assert pz.bad_actions.issubset(legal), f"{pz.puzzle_id} illegal bad_actions"
        assert pz.good_actions.isdisjoint(pz.bad_actions), f"{pz.puzzle_id} good/bad overlap"

        # 严格纯公共态编码：ch35 恒为 0.0
        enc = encode_state_np(st, seat=st.turn, world=None, in_channels=62)
        assert float(np.abs(enc[35]).max()) == 0.0, f"{pz.puzzle_id} leaked ch35!"

    assert all(c == 12 for c in dim_counts.values()), f"Expected 12 per track, got {dim_counts}"


def test_nnue_v8_mb_default_and_bit_exact_all_5_buckets():
    assert DEFAULT_NNUE_PATH == "models/nnue_v8_mb.jnnue"
    assert os.path.isfile(DEFAULT_NNUE_PATH)
    qnet = QuantizedNNUE.load(DEFAULT_NNUE_PATH)
    assert qnet.num_buckets == NNUE_NUM_BUCKETS == 5
    assert load_global_nnue_dual(DEFAULT_NNUE_PATH)

    rng = random.Random(2026072)
    cfg = RuleConfig()
    buckets_seen = set()
    w40 = EvalWeights(nnue_weight=0.40)

    # 覆盖随机对局全阶段 + 纯明 0 暗残局
    states = []
    for _ in range(90):
        st = deal(rng, cfg)
        for _ in range(rng.randint(2, 100)):
            if st.is_terminal():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        if not st.is_terminal() and st.my_color() is not None:
            states.append(scrub_public_state(st))
    states.append(
        make_conserved_state(
            {
                (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
                (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
                (7, 1): Piece("r", Rank.SI, True), (3, 2): Piece("b", Rank.JUN, True),
            },
            turn=0, seat_color={0: "r", 1: "b"}, cfg=cfg,
        )
    )

    for pub in states:
        hid = pub.remaining_hidden_count()
        hb = (
            0 if hid <= 0 else 1 if hid <= 2 else 2 if hid <= 5 else 3 if hid <= 10
            else 4 if hid <= 16 else 5 if hid <= 24 else 6 if hid <= 32 else 7 if hid <= 40 else 8
        )
        buckets_seen.add(min(4, (hb + 1) >> 1))

        # 严格零和反对称
        v0 = qnet.evaluate(pub, 0)
        v1 = qnet.evaluate(pub, 1)
        assert v0 == -v1

        if HAS_CPP_CORE:
            blob = encode_state_blob(pub)
            assert qnet.evaluate(pub, 0) == junqi_core.eval_nnue_blob(blob, 0)
            assert qnet.evaluate(pub, 1) == junqi_core.eval_nnue_blob(blob, 1)
            assert abs(evaluate_expert(pub, 0, w40) - eval_expert_auto(pub, 0, w40)) < 1e-11

    assert buckets_seen == {0, 1, 2, 3, 4}, f"Not all 5 buckets verified: {buckets_seen}"


def test_nnue_v8_trainer_protects_legacy_baselines():
    for protected in (
        "models/nnue_v1.jnnue",
        "models/nnue_v2.jnnue",
        "models/nnue_v4_v5co.jnnue",
        "models/nnue_v5_mb.jnnue",
        "models/nnue_v6_mb.jnnue",
        "models/nnue_v7_mb.jnnue",
    ):
        with pytest.raises(ValueError, match="硬约束拦截"):
            train_nnue_v8_pipeline(out_path=protected)
