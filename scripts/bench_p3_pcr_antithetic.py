"""阶段 P3 受控吞吐与探索多样性对照基准：
在现役默认主力 `models/v7_5_74ch_wdl_rl.pt` 与同 GPUInferenceServer (8 workers) 环境下，
严格对比：
- Baseline (旧 V7.5 配置)：sims=64, focal_sims=120, focal_prob=0.40, paired=False, branch=0.0, static contempt=0.26
- Upgraded (新 P3 引擎)：fast_sims=16, focal_sims=128, focal_prob=0.22, paired_antithetic=True,
  explore_branch_prob=0.10 (ply<28), multi_contempt=(0.0, 0.18, 0.36), speed_tiebreak=0.004

输出结构化遥测至 reports/p3_pcr_antithetic_bench.json。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.gpu_infer_server import GPUInferenceServer, init_gpu_worker
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.train_rl import OPP_MIX_PRESETS, _selfplay_worker_chunk


def run_profile(
    label: str,
    model_path: str,
    *,
    games: int,
    workers: int,
    mcts_batch_size: int,
    coalesce_sec: float,
    seed: int,
    sims: int,
    fast_sims: int,
    focal_sims: int,
    focal_prob: float,
    paired_antithetic: bool,
    explore_branch_prob: float,
    multi_contempt: tuple[float, ...],
    speed_tiebreak: float,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = JunqiNet.load_from_file(model_path, device=device)
    net.eval()
    opp_net = JunqiNet.load_from_file("models/v7_4_soup_74ch_wdl_rl.pt", device=device)
    opp_net.eval()

    chunk = max(1, games // workers)
    jobs = []
    for w in range(workers):
        n_g = chunk if w < workers - 1 else games - chunk * (workers - 1)
        if n_g <= 0:
            continue
        w_seed = seed + w * 500
        jobs.append((
            0, 1, n_g, sims, 0.6, "cpu", w_seed,
            0.05, 0.20, False, OPP_MIX_PRESETS["elite_league"],
            mcts_batch_size, "best_snapshot",
            0.26, focal_sims, focal_prob, 0.10, 22, 0.15, True, True, True, 0.20, True, True,
            fast_sims, paired_antithetic, explore_branch_prob, 28, multi_contempt, speed_tiebreak,
        ))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with GPUInferenceServer(
        {0: net, 1: opp_net}, num_workers=len(jobs), device=device, coalesce_sec=coalesce_sec
    ) as gpu_srv:
        with ctx.Pool(processes=len(jobs), initializer=init_gpu_worker, initargs=gpu_srv.worker_initargs()) as pool:
            results = pool.map(_selfplay_worker_chunk, jobs)
        gs = gpu_srv.stats_summary()
    elapsed = time.perf_counter() - t0

    p_cnt = 0
    v_cnt = 0
    decisive_v = 0
    decisive_g = 0
    total_plies = 0
    pcr_full = 0
    pcr_fast = 0
    branches = 0
    unique_state_hashes = set()
    ch35_max = 0.0
    n_games = 0
    for p_s, v_s, _oc, recs in results:
        p_cnt += len(p_s)
        v_cnt += len(v_s)
        for st_arr, _mk, _pi, _ph in p_s:
            ch35_max = max(ch35_max, float(np.abs(st_arr[35]).max()))
            unique_state_hashes.add(st_arr[:28].tobytes())
        for st_arr, z_cls, _ph, _iw in v_s:
            if z_cls in (0, 2):
                decisive_v += 1
        for r in recs:
            n_games += 1
            total_plies += int(r.get("plies", 0))
            if r.get("winner") is not None and r["winner"] != -1:
                decisive_g += 1
            pcr_full += int(r.get("pcr_full_steps", 0))
            pcr_fast += int(r.get("pcr_fast_steps", 0))
            branches += int(r.get("branch_explores", 0))

    pcr_tot = pcr_full + pcr_fast
    res = {
        "label": label,
        "games": n_games,
        "workers": workers,
        "elapsed_sec": round(elapsed, 2),
        "games_per_min": round(n_games / max(elapsed / 60.0, 1e-6), 2),
        "plies_total": total_plies,
        "avg_plies": round(total_plies / max(1, n_games), 1),
        "decisive_games": decisive_g,
        "decisive_games_per_min": round(decisive_g / max(elapsed / 60.0, 1e-6), 2),
        "policy_samples": p_cnt,
        "unique_policy_states": len(unique_state_hashes),
        "unique_policy_per_min": round(len(unique_state_hashes) / max(elapsed / 60.0, 1e-6), 1),
        "value_samples": v_cnt,
        "decisive_value_samples": decisive_v,
        "decisive_value_per_min": round(decisive_v / max(elapsed / 60.0, 1e-6), 1),
        "pcr_full_steps": pcr_full,
        "pcr_fast_steps": pcr_fast,
        "pcr_full_ratio": round(pcr_full / max(1, pcr_tot), 4) if pcr_tot else None,
        "branch_explores": branches,
        "ch35_max_abs": ch35_max,
        "gpu_stats": gs,
    }
    print(f"[BENCH] {label}: {elapsed:.1f}s | {res['games_per_min']:.2f} 局/min | "
          f"决胜={decisive_g}/{n_games} ({res['decisive_games_per_min']:.2f}/min) | "
          f"Policy={p_cnt} (去重={len(unique_state_hashes)}) | Value={v_cnt} (决胜={decisive_v}) | "
          f"PCR全步={res['pcr_full_ratio']} | 分叉={branches} | ch35_max={ch35_max}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--base-workers", type=int, default=8)
    ap.add_argument("--new-workers", type=int, default=12)
    ap.add_argument("--model", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--out", default="reports/p3_pcr_antithetic_bench.json")
    args = ap.parse_args()

    assert ensure_default_nnue_loaded(), "NNUE v8 load failed"
    base_res = run_profile(
        "old_v7_5_baseline",
        args.model,
        games=args.games,
        workers=args.base_workers,
        mcts_batch_size=8,
        coalesce_sec=0.0003,
        seed=20267500,
        sims=64,
        fast_sims=0,
        focal_sims=120,
        focal_prob=0.40,
        paired_antithetic=False,
        explore_branch_prob=0.0,
        multi_contempt=(),
        speed_tiebreak=0.0,
    )
    new_res = run_profile(
        "new_p3_pcr_antithetic_explore",
        args.model,
        games=args.games,
        workers=args.new_workers,
        mcts_batch_size=16,
        coalesce_sec=0.0012,
        seed=20267500,
        sims=64,
        fast_sims=12,
        focal_sims=112,
        focal_prob=0.14,
        paired_antithetic=True,
        explore_branch_prob=0.10,
        multi_contempt=(0.0, 0.18, 0.36),
        speed_tiebreak=0.004,
    )
    speedup = round(base_res["elapsed_sec"] / max(new_res["elapsed_sec"], 1e-6), 3)
    out = {
        "stage": "P3 Controlled Throughput & Exploration Benchmark",
        "model": args.model,
        "baseline": base_res,
        "upgraded": new_res,
        "wall_clock_speedup_x": speedup,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n=== 对比总结: 端到端对局吞吐提速 {speedup:.2f}x "
          f"({base_res['elapsed_sec']:.1f}s -> {new_res['elapsed_sec']:.1f}s, "
          f"{base_res['games_per_min']:.2f} -> {new_res['games_per_min']:.2f} 局/min) ===", flush=True)


if __name__ == "__main__":
    main()
