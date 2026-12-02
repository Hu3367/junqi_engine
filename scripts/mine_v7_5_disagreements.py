"""第七十三批第 2 步（阶段：P2）— 挖掘 V7.4_Soup 零泄漏全盘开中残高分歧锚点集（datasets/v7_5_disagreement_anchors_74ch.npz）：
1. 严格零泄漏：仅从 `datasets/p1_v7_74ch` 的 `train` 人类谱（严禁触碰 `val / canonical_test.json` 及根目录 `games/game_*.json` 临床/JBS-v3 对局）、
   随机开中局推演及全 7 轨原生 12×5 微战区沙盒（独立种子）采样，全部经 `scrub_public_state` 脱敏保证 `world=None / ch35 == 0.0`；
2. 以最新 Batch 71/72/73 强教师（`HybridDecisionEngine(tactical_depth=4, nnue_v8_mb, strategic_sims=0)` + 修复后 `search.py` 漏口翻棋根纪律）
   精算 Top-8 动作分，筛选 `V7.4_Soup` 0-ply 裸网存在显著遗憾（`regret >= 9.0`、漏杀或高优错选）的高价值错题；
3. 采用温和对数温度（不过度尖锐化），避免 RL 重锚引发 0-ply 策略低熵尖峰。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.config import RuleConfig
from junqi.encoder import NUM_CHANNELS_V6, action_to_index, encode_state_np, legal_action_mask
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.p2_dual_distill import extract_split_positions, scrub_public_state
from junqi.state import GameState, WIN_SCORE, deal, mirror_state


def _gen_opening_midgame_state(rng: random.Random) -> GameState:
    st = deal(rng, RuleConfig())
    target_plies = rng.randint(6, 38)
    for _ in range(target_plies):
        if st.is_terminal():
            break
        acts = st.legal_actions()
        if not acts:
            break
        flips = [a for a in acts if a.kind == "flip"]
        moves = [a for a in acts if a.kind == "move"]
        if flips and (not moves or rng.random() < 0.60):
            act = rng.choice(flips)
        else:
            act = rng.choice(moves)
        st = st.apply(act)
    return scrub_public_state(st)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine zero-leakage V7.4_Soup disagreements with Batch 72/73 NNUE v8 teacher")
    ap.add_argument("--model", default="models/v7_4_soup_74ch_wdl_rl.pt")
    ap.add_argument("--p1-dir", default="datasets/p1_v7_74ch")
    ap.add_argument("--out-npz", default="datasets/v7_5_disagreement_anchors_74ch.npz")
    ap.add_argument("--report", default="reports/v7_5_disagreement_mining.json")
    ap.add_argument("--n-human", type=int, default=320)
    ap.add_argument("--n-open", type=int, default=120)
    ap.add_argument("--n-micro", type=int, default=320)
    ap.add_argument("--seed", type=int, default=202675)
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert ensure_default_nnue_loaded(), "Failed to load default NNUE v8"
    rng = random.Random(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    net = JunqiNet.load_from_file(args.model, device=device)
    net.eval()

    teacher = HybridDecisionEngine(
        model_path=args.model,
        tactical_depth=4,
        time_limit_ms=145,
        strategic_sims=0,
        device=device,
        seed=args.seed,
    )

    candidates: List[Tuple[str, GameState]] = []

    # 1) 严格仅取 p1_v7_74ch 的 train 人类谱（绝不碰 val/test 与 games/game_*.json）
    human_recs = extract_split_positions(
        p1_dir=args.p1_dir,
        split="train",
        max_positions=args.n_human,
        seed=args.seed,
        phase_quotas=(0.25, 0.45, 0.30),
        min_plies=16,
    )
    for rec in human_recs:
        st = scrub_public_state(rec["state"])
        if not st.is_terminal() and st.my_color() is not None and len(st.legal_actions()) >= 3:
            candidates.append(("human_p1_train", st))

    # 2) 随机全盘开中局切面
    for _ in range(args.n_open):
        st = _gen_opening_midgame_state(rng)
        if not st.is_terminal() and st.my_color() is not None and len(st.legal_actions()) >= 4:
            candidates.append(("open_fullboard", st))

    # 3) 全 7 轨微战区 + 推演切面
    for i in range(args.n_micro):
        trk = ALL_MICRO_TRACKS[i % len(ALL_MICRO_TRACKS)]
        st = gen_micro_scenario(trk, rng)
        if rng.random() < 0.5:
            st = mirror_state(st)
        for _ in range(rng.randint(0, 8)):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            st = st.apply(rng.choice(acts))
        st = scrub_public_state(st)
        if not st.is_terminal() and st.my_color() is not None and len(st.legal_actions()) >= 2:
            candidates.append((trk, st))

    rng.shuffle(candidates)
    print(f"[V7.5-MINE] 待筛候选池就绪: N={len(candidates)} (human={len(human_recs)}, open={args.n_open}, micro={args.n_micro})", flush=True)

    kept_states: List[np.ndarray] = []
    kept_masks: List[np.ndarray] = []
    kept_act_idx: List[np.ndarray] = []
    kept_act_sc: List[np.ndarray] = []
    by_source: Dict[str, int] = {}
    inspected = 0

    for src_tag, st in candidates:
        inspected += 1
        acts = st.legal_actions()
        if len(acts) < 2:
            continue
        pol_map, _ = net.predict_state(st, seat=st.turn, world=None, device=device, acts=acts)
        bare_top1 = max(acts, key=lambda a: pol_map.get(a, 0.0))

        teacher.reset()
        scored = teacher.choose_actions(st, topn=min(8, len(acts)))
        if not scored:
            continue
        t_best_act, t_best_sc = scored[0]
        sc_dict = dict(scored)
        bare_sc = sc_dict.get(bare_top1, t_best_sc - 25.0)
        regret = float(t_best_sc - bare_sc)
        p_on_best = float(pol_map.get(t_best_act, 0.0))

        is_mate = abs(t_best_sc) >= WIN_SCORE * 0.5 and t_best_sc > 0
        keep = (
            (t_best_act != bare_top1 and regret >= 9.0)
            or (is_mate and p_on_best < 0.55)
            or (
                src_tag in ("open_endgame_sprint", "fortress_breaker", "simplify_3v2", "sapper_escort")
                and p_on_best < 0.30
                and len(scored) >= 2
                and (scored[0][1] - scored[1][1]) >= 10.0
            )
        )
        if not keep:
            continue

        x = encode_state_np(st, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V6)
        assert float(np.abs(x[35]).max()) == 0.0, "Leakage check failed: ch35 != 0.0!"
        m = legal_action_mask(st)

        top_k = 8
        a_idx = np.full((top_k,), -1, dtype=np.int64)
        a_sc = np.full((top_k,), -1e9, dtype=np.float32)

        top_slice = scored[:top_k]
        ref0 = float(top_slice[0][1])
        for k_i, (act_k, raw_s) in enumerate(top_slice):
            a_idx[k_i] = action_to_index(act_k)
            if abs(ref0) >= WIN_SCORE * 0.5:
                gap = max(-60.0, float(raw_s - ref0) * 4.5) if raw_s >= WIN_SCORE * 0.5 else -50.0
                a_sc[k_i] = float(gap)
            else:
                a_sc[k_i] = float(max(-75.0, raw_s - ref0))

        kept_states.append(x.astype(np.float32))
        kept_masks.append(m.astype(bool))
        kept_act_idx.append(a_idx)
        kept_act_sc.append(a_sc)
        by_source[src_tag] = by_source.get(src_tag, 0) + 1

        if inspected % 150 == 0:
            print(f"[V7.5-MINE] 进度 {inspected}/{len(candidates)} | 已捕获 {len(kept_states)} 条高分歧错题 ({time.perf_counter()-t0:.1f}s)", flush=True)

    all_x = np.stack(kept_states, axis=0)
    all_m = np.stack(kept_masks, axis=0)
    all_idx = np.stack(kept_act_idx, axis=0)
    all_sc = np.stack(kept_act_sc, axis=0)
    assert float(np.abs(all_x[:, 35]).max()) == 0.0

    os.makedirs(os.path.dirname(args.out_npz) or ".", exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        states=all_x,
        masks=all_m,
        teacher_act_indices=all_idx,
        teacher_act_scores=all_sc,
    )

    rep = {
        "stage": "Batch 73 Step 2 — P2 V7.5 Zero-Leakage V7.4_Soup Disagreement Mining (NNUE v8 Teacher)",
        "base_model": args.model,
        "inspected": inspected,
        "kept_anchors": int(len(all_x)),
        "by_source": by_source,
        "ch35_max_abs": float(np.abs(all_x[:, 35]).max()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "out_npz": args.out_npz,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"[V7.5-MINE] 完成: kept={len(all_x)}/{inspected} by_source={by_source} elapsed={rep['elapsed_sec']}s -> {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()
