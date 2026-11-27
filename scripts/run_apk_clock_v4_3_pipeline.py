"""自动化进阶级联管线（P1 / P2 / P3 / P4）：
  Step 1. 120 局异构商业引擎对抗摸底：p4_hybrid(v4_2 + Corridor Gumbel) vs apk_master (libjunqi.so 大师档)，
          全量对局轨迹落盘 `games/vs_apk_master_120g/`，输出统计门控 `reports/gate_v4_2_vs_apk_master_120g.json`。
  Step 2. 挖掘 APK 异构盲区 + 合成 420 道 `quiet ∈ [62, 69]` 70 步限步临界深搜题库（谋和 + 破和），
          严格零重叠合并产出 `datasets/blunder_bank_w3_apk_clock_62ch`。
  Step 3. 两阶段解耦蒸馏 + 8 轮「Policy 错题重锚」Gumbel RL（根治 RL 冲淡战术锐度），
          择优产出 `models/v4_3_62ch_rail_attn.pt`。
  Step 4. 执行 `V4.3 vs V4.2`（180 局三阶段）及 `V4.3 vs models/best.pt`（360 局三阶段对称正式门控），
          落盘 `reports/gate_v4_3_promotion_summary.json`。
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junqi.apk_agent import ApkNativeAgent
from junqi.blunder_attribution import run_games_blunder_pipeline
from junqi.config import EvalWeights, RuleConfig
from junqi.encoder import action_to_index, encode_state_np, legal_action_mask
from junqi.p2_dual_distill import MAX_LEGAL_ACTIONS
from junqi.eval_gate import paired_z_test, run_gate, sprt_trinomial, wilson_ci
from junqi.gpu_infer_server import GPUInferenceServer, init_gpu_worker
from junqi.hybrid_engine import HybridDecisionEngine
from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.micro_sandbox import ALL_MICRO_TRACKS, gen_micro_scenario
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.p2_dual_distill import evaluate_value_health, load_p1_arrays
from junqi.rules import COMPOSITION, Rank
from junqi.search import ExpertSearchEngine
from junqi.state import GameState, Piece, deal, position_key
from junqi.train_rl import detect_phase, run_training
from scripts.run_spiral_wave import NPZ_KEYS, _board_digest, _merge_blunder_split
from scripts.train_v4_rail_attn import train_v4_rail_attention

PROTECTED_FILES = {
    os.path.normcase(os.path.abspath(p))
    for p in (
        "models/best.pt",
        "models/v3_2_62ch_breakout_best.pt",
        "models/v4_0_62ch_rail_attn.pt",
        "models/v4_1_62ch_rail_attn.pt",
        "models/v4_2_62ch_rail_attn.pt",
        "models/nnue_v1.jnnue",
        "models/nnue_v2.jnnue",
    )
}


def _assert_safe_out(path: str) -> None:
    if os.path.normcase(os.path.abspath(path)) in PROTECTED_FILES:
        raise RuntimeError(f"禁止覆盖受保护权重: {path}")


# =====================================================================
# Step 1: 120 局 p4_hybrid(v4_2) vs apk_master 实战对弈落盘 + JBS-L2 对抗
# =====================================================================

def _apk_match_worker(args: Tuple[List[Dict[str, Any]], str, int, int]) -> Dict[str, Any]:
    specs, out_dir, hyb_ms, apk_ms = args
    torch.set_num_threads(1)
    cfg = RuleConfig()
    ensure_default_nnue_loaded()

    hyb = HybridDecisionEngine(
        model_path="__gpu_slot_0__",
        k_worlds=6,
        candidate_k=12,
        tactical_depth=5,
        time_limit_ms=hyb_ms,
        weights=EvalWeights(nnue_weight=0.0),
        device="cuda",
        seed=2026,
        search_threads=1,
        use_corridor_gumbel=True,
    )
    apk = ApkNativeAgent(level="advanced", depth=6, time_limit_ms=apk_ms, seed=2026)

    os.makedirs(out_dir, exist_ok=True)
    per_seed_pts: Dict[int, float] = {}
    w_hyb, d_cnt, l_hyb, tot_plies = 0, 0, 0, 0
    by_mode: Dict[str, Dict[str, int]] = {}

    for sp in specs:
        gid = int(sp["gid"])
        seed = int(sp["seed"])
        swap = int(sp["swap"])
        mode = str(sp["mode"])
        init_json = sp.get("init_json")
        fname = os.path.join(out_dir, f"apk_game_{gid:04d}_{mode}_s{seed}_sw{swap}.json")
        by_mode.setdefault(mode, {"wins": 0, "draws": 0, "losses": 0})

        if os.path.isfile(fname):
            with open(fname, encoding="utf-8") as f:
                rec = json.load(f)
            hs = int(rec["hyb_seat"])
            wn = rec["winner"]
            tot_plies += len(rec.get("moves", []))
        else:
            st = GameState.from_json(init_json, cfg) if init_json else deal(random.Random(seed), cfg)
            hyb.reset()
            hyb.engine.tt.clear()
            hyb_seat = 0 if swap == 0 else 1
            seen = Counter([position_key(st)])
            moves_rec = []
            max_p = min(cfg.max_plies, st.ply + 360)

            while not st.is_terminal() and st.ply < max_p:
                acts = st.legal_actions()
                if not acts:
                    st.winner, st.win_reason = 1 - st.turn, "immobilized"
                    break
                rep_lim = cfg.repetition_draw_count
                avoid = {k for k, c in seen.items() if c >= rep_lim - 1} if rep_lim > 1 else None
                if st.turn == hyb_seat:
                    act = hyb.select_action(st, avoid=avoid, history_counts=seen)
                    etag = "p4_hybrid_v4_2"
                else:
                    act = apk.select_action(st, avoid=avoid)
                    etag = "apk_master"
                if act is None or act not in acts:
                    act = acts[0]
                moves_rec.append({
                    "kind": act.kind,
                    "frm": list(act.frm),
                    "to": list(act.to) if act.to is not None else None,
                    "engine": etag,
                })
                st = st.apply(act)
                if not st.is_terminal():
                    pk = position_key(st)
                    seen[pk] += 1
                    if rep_lim > 0 and seen[pk] >= rep_lim:
                        st.winner, st.win_reason = -1, "repetition"
                        break
            if st.winner is None:
                st.winner, st.win_reason = -1, "max_plies"

            hs = hyb_seat
            wn = st.winner
            rec = {
                "game_id": gid,
                "seed": seed,
                "mode": mode,
                "hyb_seat": hs,
                "winner": wn,
                "reason": st.win_reason or "draw",
                "moves": moves_rec,
            }
            if init_json:
                rec["init_state_json"] = init_json
            with open(fname, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False)
            tot_plies += len(moves_rec)

        key_s = seed * 10 + (0 if mode == "full" else 1)
        if wn == hs:
            w_hyb += 1
            by_mode[mode]["wins"] += 1
            per_seed_pts[key_s] = per_seed_pts.get(key_s, 0.0) + 1.0
        elif wn == 1 - hs:
            l_hyb += 1
            by_mode[mode]["losses"] += 1
            per_seed_pts[key_s] = per_seed_pts.get(key_s, 0.0) + 0.0
        else:
            d_cnt += 1
            by_mode[mode]["draws"] += 1
            per_seed_pts[key_s] = per_seed_pts.get(key_s, 0.0) + 0.5

    return {
        "wins": w_hyb,
        "draws": d_cnt,
        "losses": l_hyb,
        "plies": tot_plies,
        "by_mode": by_mode,
        "per_seed_pts": per_seed_pts,
    }


def step1_run_apk_master_benchmark(
    v4_model: str = "models/v4_2_62ch_rail_attn.pt",
    games_dir: str = "games/vs_apk_master_120g",
    out_report: str = "reports/gate_v4_2_vs_apk_master_120g.json",
    workers: int = 6,
) -> Dict[str, Any]:
    if os.path.isfile(out_report):
        print(f"[APK-Bench] 复用已完成报告: {out_report}", flush=True)
        with open(out_report, encoding="utf-8") as f:
            return json.load(f)

    t0 = time.perf_counter()
    with open("eval_sets/midgame.jsonl", encoding="utf-8") as f:
        mid_lines = [ln.strip() for ln in f if ln.strip()][:30]

    specs: List[Dict[str, Any]] = []
    gid = 0
    for i in range(30):
        sd = 80000 + i
        for sw in (0, 1):
            specs.append({"gid": gid, "seed": sd, "swap": sw, "mode": "full", "init_json": None})
            gid += 1
    for i in range(30):
        sd = 80000 + i
        for sw in (0, 1):
            specs.append({"gid": gid, "seed": sd, "swap": sw, "mode": "midgame", "init_json": mid_lines[i]})
            gid += 1

    # 按同牌成对分块，保证 per_seed_pts 统计完整
    pair_groups = [specs[i: i + 2] for i in range(0, len(specs), 2)]
    chunks = [[sp for grp in pair_groups[w::workers] for sp in grp] for w in range(workers)]
    jobs = [(ch, games_dir, 240, 240) for ch in chunks if ch]

    print(f"[Step 1] 启动 120 局异构商业 APK 大师档摸底赛: p4_hybrid({os.path.basename(v4_model)}) vs apk_master ...", flush=True)
    net = JunqiNet.load_from_file(v4_model, device="cuda")
    ctx = mp.get_context("spawn")
    with GPUInferenceServer({0: net}, num_workers=len(jobs), device="cuda") as srv:
        with ctx.Pool(processes=len(jobs), initializer=init_gpu_worker, initargs=srv.worker_initargs()) as pool:
            res_list = pool.map(_apk_match_worker, jobs)
    del net
    torch.cuda.empty_cache()

    w = sum(r["wins"] for r in res_list)
    d = sum(r["draws"] for r in res_list)
    l = sum(r["losses"] for r in res_list)
    plies = sum(r["plies"] for r in res_list)
    n = w + d + l
    sr = (w + 0.5 * d) / max(1, n)
    wil = wilson_ci(w + 0.5 * d, n)
    sprt = sprt_trinomial(w, d, l, elo0=0.0, elo1=65.0)
    merged_seed_pts: List[float] = []
    for r in res_list:
        merged_seed_pts.extend(r["per_seed_pts"].values())
    pz = paired_z_test(merged_seed_pts)

    mode_agg: Dict[str, Any] = {}
    for m in ("full", "midgame"):
        mw = sum(r["by_mode"].get(m, {}).get("wins", 0) for r in res_list)
        md = sum(r["by_mode"].get(m, {}).get("draws", 0) for r in res_list)
        ml = sum(r["by_mode"].get(m, {}).get("losses", 0) for r in res_list)
        mn = mw + md + ml
        mode_agg[m] = {
            "games": mn, "wins": mw, "draws": md, "losses": ml,
            "score_rate": round((mw + 0.5 * md) / max(1, mn), 4),
        }

    print(
        f"  [APK 大盘+中盘 120g] p4_hybrid {w}W/{d}D/{l}L = {sr:.2%} "
        f"(full={mode_agg['full']['score_rate']:.2%}, mid={mode_agg['midgame']['score_rate']:.2%}, "
        f"z={pz['z']:+.2f}, SPRT={sprt['decision']})",
        flush=True,
    )

    # JBS-L2 64 局四轨同牌对抗 apk_master
    l2_apk = run_jbs_l2_duplicate(
        "p4_hybrid", "apk_master",
        boards_per_track=8,
        model_a=v4_model,
        time_limit_ms=240,
        seed=20261127,
    )
    print(
        f"  [APK JBS-L2 64g] p4_hybrid vs apk_master: "
        f"{l2_apk['wins_a']}W/{l2_apk['draws']}D/{l2_apk['losses_a']}L = {l2_apk['score_rate_a']:.2%}",
        flush=True,
    )

    rep = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "v4_model": v4_model,
        "opponent": "apk_master (libjunqi.so advanced d=6 240ms)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "match_120g": {
            "n_games": n,
            "totals": {"wins": w, "draws": d, "losses": l},
            "score_rate": round(sr, 4),
            "decisive_win_rate": round(w / max(1, w + l), 4),
            "wilson_95_ci": [round(wil[0], 4), round(wil[1], 4)],
            "paired_z": pz,
            "sprt": sprt,
            "total_plies": plies,
            "by_mode": mode_agg,
        },
        "jbs_l2_64g_vs_apk_master": l2_apk,
    }
    os.makedirs(os.path.dirname(out_report) or ".", exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    return rep


# =====================================================================
# Step 2: 合成 70 步限步临界深搜题库 + 挖掘 APK 异构盲区 -> blunder_bank_w3
# =====================================================================

def _make_conserved_dead(board: Dict[Tuple[int, int], Piece]) -> List[Piece]:
    used: Counter = Counter()
    for pc in board.values():
        used[(pc.color, pc.rank)] += 1
    dead: List[Piece] = []
    for clr in ("r", "b"):
        for rk, tot in COMPOSITION.items():
            rem = tot - used[(clr, rk)]
            for _ in range(max(0, rem)):
                dead.append(Piece(clr, rk, True))
    return dead


def synthesize_clock_edge_npz(out_train_npz: str, out_val_npz: str, total_samples: int = 400, seed: int = 20261127) -> Dict[str, int]:
    """合成纯公共态 `quiet ∈ [63, 69]` 70 步规则临界局面（一半劣势静步谋和，一半优势吃子破和），
    由 C++ ExpertSearchEngine (d=5, NNUE v2 + TB) 精确打标全部根动作分值。
    """
    if os.path.isfile(out_train_npz) and os.path.isfile(out_val_npz):
        with np.load(out_train_npz) as dt, np.load(out_val_npz) as dv:
            return {"train": int(len(dt["states"])), "val": int(len(dv["states"]))}

    print(f"[Step 2A] 合成并深搜标注 {total_samples} 道 `quiet ∈ [63, 69]` 限步临界战术题 ...", flush=True)
    rng = random.Random(seed)
    cfg = RuleConfig()
    ensure_default_nnue_loaded()
    teacher = ExpertSearchEngine(weights=EvalWeights(nnue_weight=0.40), use_lmr=False, seed=seed)

    rows_tr: List[Dict[str, Any]] = []
    rows_va: List[Dict[str, Any]] = []
    attempts = 0
    while (len(rows_tr) + len(rows_va)) < total_samples and attempts < total_samples * 8:
        attempts += 1
        tk = ALL_MICRO_TRACKS[attempts % len(ALL_MICRO_TRACKS)]
        st = gen_micro_scenario(tk, rng, cfg=cfg)
        # 推演若干步至纯明/少暗子高张力残局
        for _ in range(rng.randint(4, 18)):
            if st.is_terminal() or not st.legal_actions():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        if st.is_terminal():
            continue
        acts = st.legal_actions()
        if len(acts) < 3:
            continue
        has_cap = any(a.kind == "move" and a.to in st.board for a in acts)
        has_quiet = any(a.kind == "move" and a.to not in st.board for a in acts)
        if not (has_cap and has_quiet):
            continue

        # 注入 63..69 临界无吃子时钟
        st.quiet = rng.choice([63, 65, 66, 67, 68, 69, 69])
        st.ply = max(st.ply, rng.randint(150, 260))

        teacher.tt.clear()
        teacher.qtt.clear()
        teacher.clear_heuristics()
        best_a, best_s, stats = teacher.search(
            st, max_depth=5, time_limit_ms=260, exact_root_scores=True
        )
        if best_a is None or not stats.root_scores or len(stats.root_scores) < 2:
            continue
        scs = [float(s) for _, s in stats.root_scores]
        # 仅保留“选对走法与选错走法存在真实胜负/和负分差 >= 25 分”的高价值临界题！
        if (max(scs) - min(scs)) < 25.0:
            continue

        arr_62 = encode_state_np(st, st.turn, world=None, in_channels=62)
        assert float(np.abs(arr_62[35]).max()) == 0.0
        mask = legal_action_mask(st).astype(bool)

        max_k = MAX_LEGAL_ACTIONS
        t_idx = np.full(max_k, -1, dtype=np.int16)
        t_sc = np.zeros(max_k, dtype=np.float32)
        sorted_rs = sorted(stats.root_scores, key=lambda x: x[1], reverse=True)[:max_k]
        for j, (ra, rs) in enumerate(sorted_rs):
            t_idx[j] = np.int16(action_to_index(ra))
            t_sc[j] = float(max(-1_000_000.0, min(1_000_000.0, rs)))

        # 客观价值映射：必胜 -> +1, 必败 -> -1, 临界守和(|best_s|<=8) -> 0
        if best_s >= 150.0:
            v_z, v_cls, has_v = 1.0, 0, True
        elif best_s <= -150.0:
            v_z, v_cls, has_v = -1.0, 2, True
        elif abs(best_s) <= 8.0:
            v_z, v_cls, has_v = 0.0, 1, True
        else:
            v_z, v_cls, has_v = float(np.tanh(best_s / 90.0)), 1, False

        item = {
            "states": arr_62.astype(np.float32),
            "masks": mask,
            "human_actions": np.int16(action_to_index(best_a)),
            "phases": np.int8(detect_phase(st)),
            "values": np.float32(v_z),
            "val_classes": np.int8(v_cls),
            "has_values": np.bool_(has_v),
            "teacher_act_indices": t_idx,
            "teacher_act_scores": t_sc,
            "teacher_best_score": np.float32(best_s),
            "teacher_depth_reached": np.int8(min(127, stats.max_depth)),
            "teacher_degraded": np.bool_(False),
        }
        if (len(rows_tr) + len(rows_va)) % 5 == 0:
            rows_va.append(item)
        else:
            rows_tr.append(item)

    def _pack_and_save(rows: List[Dict[str, Any]], path: str) -> int:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        packed = {k: np.stack([r[k] for r in rows], axis=0) for k in NPZ_KEYS}
        assert float(np.abs(packed["states"][:, 35]).max()) == 0.0
        np.savez_compressed(path, **packed)
        return len(rows)

    ntr = _pack_and_save(rows_tr, out_train_npz)
    nva = _pack_and_save(rows_va, out_val_npz)
    print(f"  [Clock-Edge 完成] train={ntr}, val={nva} (总计 {ntr + nva} 题)", flush=True)
    return {"train": ntr, "val": nva}


def step2_build_w3_blunder_bank(
    apk_games_dir: str = "games/vs_apk_master_120g",
    prev_bank_dir: str = "datasets/blunder_bank_w2_62ch",
    out_bank_dir: str = "datasets/blunder_bank_w3_apk_clock_62ch",
    v4_model: str = "models/v4_2_62ch_rail_attn.pt",
) -> Dict[str, Any]:
    meta_p = os.path.join(out_bank_dir, "meta.json")
    if os.path.isfile(meta_p) and os.path.isfile(os.path.join(out_bank_dir, "train.npz")):
        print(f"[Step 2] 复用已完成错题库: {out_bank_dir}", flush=True)
        with open(meta_p, encoding="utf-8") as f:
            return json.load(f)

    clock_dir = f"{out_bank_dir}_clock_raw"
    clk_stat = synthesize_clock_edge_npz(
        os.path.join(clock_dir, "train.npz"),
        os.path.join(clock_dir, "val.npz"),
        total_samples=400,
    )

    apk_mine_dir = f"{out_bank_dir}_apk_raw"
    print(f"[Step 2B] 反事实深搜挖掘 APK 120 局异构对局盲区 -> {apk_mine_dir} ...", flush=True)
    apk_mine_res = run_games_blunder_pipeline(
        games_dir=apk_games_dir,
        out_json_path="reports/blunder_mine_w3_apk.json",
        out_md_path="reports/blunder_mine_w3_apk.md",
        out_dataset_dir=apk_mine_dir,
        model_path=v4_model,
        min_plies=10,
        max_candidates=1200,
        regret_threshold=12.0,
        depth=4,
        endgame_max_depth=7,
        time_limit_ms=500,
        teacher_nnue_weight=0.40,
        teacher_nnue_path="models/nnue_v2.jnnue",
        workers=6,
        in_channels=62,
        device="cuda",
        seed=2029,
    )

    os.makedirs(out_bank_dir, exist_ok=True)
    n_val, val_digests = _merge_blunder_split(
        [
            os.path.join(prev_bank_dir, "val.npz"),
            os.path.join(apk_mine_dir, "val.npz"),
            os.path.join(clock_dir, "val.npz"),
        ],
        os.path.join(out_bank_dir, "val.npz"),
        forbid_digests=None,
    )
    n_train, _ = _merge_blunder_split(
        [
            os.path.join(prev_bank_dir, "train.npz"),
            os.path.join(apk_mine_dir, "train.npz"),
            os.path.join(clock_dir, "train.npz"),
        ],
        os.path.join(out_bank_dir, "train.npz"),
        forbid_digests=val_digests,
    )
    meta = {
        "clock_edge_synthesized": clk_stat,
        "apk_mine_summary": apk_mine_res,
        "train_samples": n_train,
        "val_samples": n_val,
        "total_samples": n_train + n_val,
        "zero_overlap_verified": True,
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[Step 2 完成] 扩充错题库 {out_bank_dir}: train={n_train:,} + val={n_val:,} = {n_train + n_val:,} 题", flush=True)
    return meta


# =====================================================================
# Step 3: 两阶段蒸馏 + 8 轮「错题重锚」Gumbel RL -> V4.3
# =====================================================================

def step3_train_v4_3(
    in_v4: str = "models/v4_2_62ch_rail_attn.pt",
    blunder_dir: str = "datasets/blunder_bank_w3_apk_clock_62ch",
    workers: int = 6,
) -> Dict[str, Any]:
    distill_cand = "models/v4_3_distill_cand.pt"
    final_v4_3 = "models/v4_3_62ch_rail_attn.pt"
    _assert_safe_out(distill_cand)
    _assert_safe_out(final_v4_3)

    distill_rep_p = "reports/v4_3_distill_train.json"
    if os.path.isfile(distill_cand) and os.path.isfile(distill_rep_p):
        print(f"[Step 3A] 复用已完成蒸馏产物: {distill_cand}", flush=True)
        with open(distill_rep_p, encoding="utf-8") as f:
            distill_rep = json.load(f)
    else:
        print(f"[Step 3A] 两阶段解耦蒸馏: {in_v4} -> {distill_cand}", flush=True)
        distill_rep = train_v4_rail_attention(
            base_model=in_v4,
            out_path=distill_cand,
            anchor_dir="datasets/p2_teacher_v5_breakout_62ch",
            blunder_dir=blunder_dir,
            p1_dir="datasets/p1_v6_62ch",
            report_path=distill_rep_p,
            attn_blocks=3,
            warmup_epochs=2,
            coadapt_epochs=5,
            value_cal_epochs=4,
            batch_size=256,
            blunder_share=0.22,
            attn_lr_warmup=1.0e-4,
            attn_lr_coadapt=6.5e-5,
            backbone_lr=1.2e-5,
            policy_lr=3.5e-5,
            value_lr=2.5e-5,
            seed=2056,
        )

    rl_dir = "models/rl_w3_v4_3"
    pool_dir = os.path.join(rl_dir, "pool")
    os.makedirs(pool_dir, exist_ok=True)
    for hm in ("models/v3_2_62ch_breakout_best.pt", "models/v4_1_62ch_rail_attn.pt", "models/v4_2_62ch_rail_attn.pt"):
        if os.path.isfile(hm):
            shutil.copy2(hm, os.path.join(pool_dir, os.path.basename(hm)))
    rl_best = os.path.join(rl_dir, "best.pt")
    if not os.path.isfile(rl_best):
        shutil.copy2(distill_cand, rl_best)

    rl_final = os.path.join(rl_dir, "v4_3_rl_final.pt")
    if not os.path.isfile(rl_final):
        print(f"[Step 3B] 启动 8 轮「错题重锚」Gumbel RL (sims=56->96, blunder_mix=0.25) -> {rl_dir} ...", flush=True)
        rl_net = run_training(
            epochs=8,
            games_per_epoch=42,
            sims=56,
            eval_games=6,
            ref_games=0,
            workers=workers,
            curriculum_prob=0.15,
            midgame_prob=0.15,
            micro_prob=0.55,
            batch_size=128,
            lr=2.4e-5,
            buffer_size=120_000,
            out_dir=rl_dir,
            seed=4600,
            device="cuda",
            fresh=True,
            resign_enabled=False,
            reanchor_enabled=True,
            anchor_p1_ratio=0.40,
            pool_weights="adaptive",
            opp_preset="diverse",
            inloop_gate_promote=True,
            buffer_save_every=-1,  # 禁止落盘 GB 级经验池快照
            lr_schedule="cosine",
            base=distill_cand,
            mcts_batch_size=8,
            gpu_selfplay=True,
            policy_kl_weight=0.28,
            gate_sims=32,
            circuit_breaker=True,
            contempt=0.18,
            focal_sims=96,
            focal_prob=0.25,
            draw_policy_max_quiet=20,
            asym_prob=0.30,
            early_dead_draw=True,
            use_gumbel=True,
            blunder_anchor_npz=os.path.join(blunder_dir, "train.npz"),
            blunder_policy_mix=0.25,
        )
        rl_net.save(rl_final)
        del rl_net
        torch.cuda.empty_cache()

    p1_test = load_p1_arrays("datasets/p1_v6_62ch", "test")
    pzs = build_jbs_l1_puzzles()
    omap = _compute_oracle_scores(pzs)

    cands = []
    for cp in (distill_cand, rl_best, rl_final):
        if os.path.isfile(cp) and cp not in cands:
            cands.append(cp)

    eval_rows = []
    for cp in cands:
        net = JunqiNet.load_from_file(cp, device="cuda")
        vh = evaluate_value_health(net, p1_test["x"], p1_test["y"], p1_test["v"], device="cuda")
        del net
        torch.cuda.empty_cache()
        l1_pol = evaluate_jbs_l1(make_jbs_agent("nn_policy", model_path=cp, seed=2026), pzs, omap)
        l1_gum = evaluate_jbs_l1(make_jbs_agent("gumbel_mcts_48", model_path=cp, seed=2026), pzs, omap)
        l1_hyb = evaluate_jbs_l1(make_jbs_agent("p4_hybrid", model_path=cp, time_limit_ms=380, seed=2026), pzs, omap)
        healthy = (
            (not bool(vh["collapse_warning"]))
            and float(vh["balanced_acc"]) >= 0.45
            and float(vh["mae"]) < 0.55
            and float(vh["auc"]) >= 0.78
        )
        comp = (
            0.40 * float(l1_gum["overall_score_100"])
            + 0.35 * float(l1_pol["overall_score_100"])
            + 0.25 * float(l1_hyb["overall_score_100"])
            + 100.0 * float(vh["auc"])
        )
        row = {
            "model_path": cp,
            "healthy": healthy,
            "p1_test": {
                "auc": round(float(vh["auc"]), 4),
                "balanced_acc": round(float(vh["balanced_acc"]), 4),
                "mae": round(float(vh["mae"]), 4),
                "collapse": bool(vh["collapse_warning"]),
            },
            "jbs_l1_policy": l1_pol["overall_score_100"],
            "jbs_l1_gumbel48": l1_gum["overall_score_100"],
            "jbs_l1_p4_hybrid": l1_hyb["overall_score_100"],
            "al05_policy_hit": "AL_05_losing_side_claims_70ply_draw" not in [m["id"] for m in l1_pol["missed_puzzles"]],
            "composite": round(comp, 3),
        }
        eval_rows.append(row)
        print(f"  [V4.3 候选审定] {cp}: healthy={healthy} | p1_test={row['p1_test']} | L1(pol={row['jbs_l1_policy']}, gum48={row['jbs_l1_gumbel48']}, hyb={row['jbs_l1_p4_hybrid']}) | AL05_pol={row['al05_policy_hit']}", flush=True)

    healthy_rows = [r for r in eval_rows if r["healthy"]]
    chosen = max(healthy_rows or eval_rows, key=lambda r: r["composite"])
    shutil.copy2(chosen["model_path"], final_v4_3)
    print(f"[Step 3 完成] 选定 V4.3 胜出模型 -> {final_v4_3} (源自 {chosen['model_path']})", flush=True)
    return {
        "selected_v4_3": final_v4_3,
        "selected_metrics": chosen,
        "candidates": eval_rows,
        "distill_blunder_val_after": distill_rep["blunder_val_after"],
    }


# =====================================================================
# Step 4: V4.3 vs V4.2 (180g) & V4.3 vs models/best.pt (360g) 权威门控
# =====================================================================

def _run_3phase_gate(spec_a: str, spec_b: str, model_a: str, model_b: str, seeds_per_phase: int, base_seed: int, workers: int = 6) -> Dict[str, Any]:
    phase_files = {
        "opening": "eval_sets/opening.jsonl",
        "midgame": "eval_sets/midgame.jsonl",
        "endgame": "eval_sets/endgame.jsonl",
    }
    subs = {}
    for idx_p, (pname, pfile) in enumerate(phase_files.items()):
        with open(pfile, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()][:seeds_per_phase]
        seeds = [base_seed + idx_p * 1000 + i for i in range(len(lines))]
        r = run_gate(
            spec_a, spec_b,
            seeds=seeds, init_states=lines,
            workers=workers, model_a=model_a, model_b=model_b, device="cuda",
        )
        subs[pname] = r
        print(f"    [{pname} {r['n_games']}g] {r['totals']['wins']}W/{r['totals']['draws']}D/{r['totals']['losses']}L = {r['score_rate']:.2%} (adj={r['adjudicated']['score_rate']:.2%}, Δ={r['paired_delta']['mean']:+.2f})", flush=True)

    w = sum(r["totals"]["wins"] for r in subs.values())
    d = sum(r["totals"]["draws"] for r in subs.values())
    l = sum(r["totals"]["losses"] for r in subs.values())
    n = w + d + l
    sr = (w + 0.5 * d) / max(1, n)
    wil = wilson_ci(w + 0.5 * d, n)
    sprt = sprt_trinomial(w, d, l, elo0=0.0, elo1=65.0)
    promote = bool(n > 0 and wil[0] > 0.5 and sprt["decision"] != "accept_h0")
    return {
        "spec_a": spec_a,
        "spec_b": spec_b,
        "model_a": model_a,
        "model_b": model_b,
        "n_games": n,
        "totals": {"wins": w, "draws": d, "losses": l},
        "score_rate": round(sr, 4),
        "score_rate_wilson": [round(wil[0], 4), round(wil[1], 4)],
        "decisive_only_win_rate": round(w / max(1, w + l), 4),
        "sprt": sprt,
        "promote": promote,
        "phases": {
            k: {
                "n_games": v["n_games"],
                "totals": v["totals"],
                "score_rate": round(v["score_rate"], 4),
                "adjudicated_score_rate": round(v["adjudicated"]["score_rate"], 4),
                "paired_delta_mean": round(float(v["paired_delta"]["mean"]), 2),
            }
            for k, v in subs.items()
        },
    }


def step4_run_v4_3_gates(v4_3_path: str = "models/v4_3_62ch_rail_attn.pt", out_path: str = "reports/gate_v4_3_promotion_summary.json", workers: int = 6) -> Dict[str, Any]:
    if os.path.isfile(out_path):
        print(f"[Step 4] 复用已完成门控报告: {out_path}", flush=True)
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)

    print(f"[Step 4A] 启动 180 局同代晋升门控: gumbel_mcts_32(v4_3) vs gumbel_mcts_32(v4_2) ...", flush=True)
    vs_v4_2 = _run_3phase_gate(
        "gumbel_mcts_32", "gumbel_mcts_32",
        v4_3_path, "models/v4_2_62ch_rail_attn.pt",
        seeds_per_phase=30, base_seed=91000, workers=workers,
    )
    print(f"  [V4.3 vs V4.2 合计 180g] {vs_v4_2['totals']['wins']}W/{vs_v4_2['totals']['draws']}D/{vs_v4_2['totals']['losses']}L = {vs_v4_2['score_rate']:.2%}", flush=True)

    print(f"[Step 4B] 启动 360 局对 models/best.pt 正式对称晋级门控 (gumbel_mcts_32 vs nn_mcts_32 同 32 sims 预算) ...", flush=True)
    vs_best_gumbel = _run_3phase_gate(
        "gumbel_mcts_32", "nn_mcts_32",
        v4_3_path, "models/best.pt",
        seeds_per_phase=60, base_seed=95000, workers=workers,
    )
    print(
        f"  [V4.3 vs best.pt 合计 360g] {vs_best_gumbel['totals']['wins']}W/{vs_best_gumbel['totals']['draws']}D/{vs_best_gumbel['totals']['losses']}L "
        f"= {vs_best_gumbel['score_rate']:.2%} (Wilson95={vs_best_gumbel['score_rate_wilson']}, promote={vs_best_gumbel['promote']})",
        flush=True,
    )

    rep = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "v4_3_path": v4_3_path,
        "vs_v4_2_180g": vs_v4_2,
        "vs_best_pt_360g": vs_best_gumbel,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    return rep


def main() -> None:
    t0 = time.perf_counter()
    s1 = step1_run_apk_master_benchmark()
    s2 = step2_build_w3_blunder_bank()
    s3 = step3_train_v4_3()
    s4 = step4_run_v4_3_gates(s3["selected_v4_3"])
    summary = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "apk_benchmark": s1["match_120g"],
        "w3_blunder_bank": {
            "train": s2["train_samples"],
            "val": s2["val_samples"],
            "total": s2["total_samples"],
        },
        "v4_3_evolution": s3,
        "v4_3_gates": s4,
    }
    with open("reports/v4_3_full_pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n✅ [V4.3 全链路进化与门控完成] 总耗时 {summary['elapsed_min']} 分钟 -> reports/v4_3_full_pipeline_summary.json", flush=True)


if __name__ == "__main__":
    main()
