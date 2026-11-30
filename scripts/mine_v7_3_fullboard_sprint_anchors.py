"""第六十八批第 3 步（阶段：P2）— 挖掘 V7.3 全盘中局与残局冲刺高分歧锚点集：
1. 严守 `canonical_test.json` 零泄漏与 `world=None` (`ch35 == 0.0`) 纯公共信息边界；
2. 联合采样两类核心战区：
   - 全盘开中局真实人类分水岭 (`datasets/v7_2_real_midgame_forks.jsonl` + 随机对局推进至 ply 8..40 开中局)；
   - 少暗子/纯明残局冲刺与破阵 (`open_endgame_sprint / fortress_breaker / sapper_escort / bomb_commander_duel`)；
3. 以升级后的 C++ 根渴望窗口 + MultiPV-6 `HybridDecisionEngine` 为精确教师，筛选 `V7.2` 0-ply 裸网发生显著分歧 (`regret >= 10.0` 或漏看必杀/高价值战术吃子) 的硬核样本，导出 `datasets/v7_3_fullboard_sprint_anchors_74ch.npz`。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.config import RuleConfig
from junqi.encoder import ACTION_SPACE_SIZE, NUM_CHANNELS_V6, action_to_index, encode_state_np, legal_action_mask
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.micro_sandbox import gen_micro_scenario
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.rules import Rank
from junqi.state import GameState, Piece, WIN_SCORE, deal
from scripts.mine_v7_2_counterfactual_forks import _collect_train_trajectories


def _gen_opening_midgame_state(rng: random.Random) -> GameState:
    st = deal(rng, RuleConfig())
    target_plies = rng.randint(6, 34)
    for _ in range(target_plies):
        if st.is_terminal():
            break
        acts = st.legal_actions()
        if not acts:
            break
        flips = [a for a in acts if a.kind == "flip"]
        moves = [a for a in acts if a.kind == "move"]
        if flips and (not moves or rng.random() < 0.62):
            act = rng.choice(flips)
        else:
            act = rng.choice(moves)
        st = st.apply(act)
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/v7_2_74ch_wdl_rl.pt")
    ap.add_argument("--forks-jsonl", default="datasets/v7_2_real_midgame_forks.jsonl")
    ap.add_argument("--out-npz", default="datasets/v7_3_fullboard_sprint_anchors_74ch.npz")
    ap.add_argument("--report", default="reports/v7_3_disagreement_mining.json")
    ap.add_argument("--n-fullboard", type=int, default=300)
    ap.add_argument("--n-sprint", type=int, default=280)
    ap.add_argument("--seed", type=int, default=202673)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ensure_default_nnue_loaded()
    rng = random.Random(args.seed)
    np.random.seed(args.seed % (2 ** 32))

    device = "cuda"
    net = JunqiNet.load_from_file(args.model, device=device)
    net.eval()

    teacher = HybridDecisionEngine(
        model_path=args.model,
        tactical_depth=4,
        time_limit_ms=130,
        strategic_sims=0,
        device=device,
        seed=args.seed,
    )

    candidates: List[Tuple[str, GameState]] = []
    real_snaps = _collect_train_trajectories(max_sav_games=180, seed=args.seed)
    rng.shuffle(real_snaps)
    for st in real_snaps[: int(args.n_fullboard * 0.65)]:
        if not st.is_terminal() and len(st.legal_actions()) >= 3:
            candidates.append(("real_midgame_fork", st))

    while sum(1 for tag, _ in candidates if tag.startswith(("real_", "open_full"))) < args.n_fullboard:
        st = _gen_opening_midgame_state(rng)
        if not st.is_terminal() and len(st.legal_actions()) >= 4:
            candidates.append(("open_fullboard", st))

    sprint_tracks = [
        "open_endgame_sprint",
        "open_endgame_sprint",
        "fortress_breaker",
        "sapper_escort",
        "bomb_commander_duel",
        "simplify_3v2",
    ]
    for i in range(args.n_sprint):
        trk = sprint_tracks[i % len(sprint_tracks)]
        st = gen_micro_scenario(trk, rng)
        # Advance 0..6 random plies for broader tactical coverage
        for _ in range(rng.randint(0, 6)):
            if st.is_terminal():
                break
            acts = st.legal_actions()
            if not acts:
                break
            st = st.apply(rng.choice(acts))
        if not st.is_terminal() and len(st.legal_actions()) >= 2:
            candidates.append((trk, st))

    rng.shuffle(candidates)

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
        bare_p_best = float(pol_map.get(bare_top1, 0.0))

        scored = teacher.choose_actions(st, topn=min(8, len(acts)))
        if not scored:
            continue
        t_best_act, t_best_sc = scored[0]
        sc_dict = dict(scored)
        bare_sc = sc_dict.get(bare_top1, t_best_sc - 25.0)
        regret = float(t_best_sc - bare_sc)
        p_on_teacher_best = float(pol_map.get(t_best_act, 0.0))

        is_mate = abs(t_best_sc) >= WIN_SCORE * 0.5 and t_best_sc > 0
        keep = (
            (t_best_act != bare_top1 and regret >= 8.5)
            or (is_mate and p_on_teacher_best < 0.55)
            or (src_tag in ("open_endgame_sprint", "fortress_breaker", "simplify_3v2") and p_on_teacher_best < 0.32 and len(scored) >= 2 and (scored[0][1] - scored[1][1]) >= 10.0)
        )
        if not keep:
            continue

        x = encode_state_np(st, seat=st.turn, world=None, in_channels=NUM_CHANNELS_V6)
        assert float(np.abs(x[35]).max()) == 0.0, "Leakage check failed: ch35 != 0.0!"
        m = legal_action_mask(st)

        top_k = 8
        a_idx = np.full((top_k,), -1, dtype=np.int64)
        a_sc = np.full((top_k,), -1e9, dtype=np.float32)

        # Normalize mate scores cleanly to sharp Boltzmann logits while preserving tactical centipawn gaps
        top_slice = scored[:top_k]
        ref0 = float(top_slice[0][1])
        for k_i, (act_k, raw_s) in enumerate(top_slice):
            a_idx[k_i] = action_to_index(act_k)
            if abs(ref0) >= WIN_SCORE * 0.5:
                gap = max(-80.0, float(raw_s - ref0) * 6.0) if raw_s >= WIN_SCORE * 0.5 else -65.0
                a_sc[k_i] = float(gap)
            else:
                a_sc[k_i] = float(max(-90.0, raw_s - ref0))

        kept_states.append(x.astype(np.float32))
        kept_masks.append(m.astype(bool))
        kept_act_idx.append(a_idx)
        kept_act_sc.append(a_sc)
        by_source[src_tag] = by_source.get(src_tag, 0) + 1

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
        "stage": "Batch 68 Step 3 — P2 V7.3 Full-Board & Open-Sprint Disagreement Mining",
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
    print(f"[V7.3-MINE] Done: kept={len(all_x)}/{inspected} by_source={by_source} elapsed={rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
