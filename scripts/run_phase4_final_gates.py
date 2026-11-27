"""阶段四（P3 / P4）：四重权威门控评测编排器。

严格顺序单任务执行（杜绝后台多进程争抢污染限时基准）：
  - 标尺 1 (`reports/gate_overnight_scale1_p1_test.json`)：
      冻结测试集 `datasets/p1_v6_62ch/test` Value 健康度校验（BalAcc >= 0.45, MAE < 0.55,
      AUC >= 0.78, collapse == False），对比 best.pt / V3.2 / V4.0 / V4.1 / V4.2 / V4.2-SWA，
      并同基线对比 NNUE v1 / v2 / v3。
  - 标尺 2 (`reports/gate_overnight_scale2_jbs.json`)：
      `JBS-L1`（36 题六维雷达）全谱系评测 + `JBS-L2` 160 局（boards_per_track=20，四轨同牌复式赛）
      对标 V3.2、V4.0、最优 V4.x 与 `expert3_nnue40`。
  - 标尺 3 (`reports/gate_overnight_scale3_hybrid_vs_expert2_200g.json`)：
      200 局大棋盘混合引擎实战赛：新版 `p4hybrid3(V4.x + NNUE + LMR + SharedTT)` 对阵基线 `expert2`
      （`seeds=50000..50049` 中盘 100 局 + 全盘 100 局，启用 `GPUInferenceServer(workers=6, device='cuda')`）。
  - 标尺 4 (`reports/gate_overnight_scale4_mcts_360g.json`)：
      360 局跨三阶段（opening / midgame / endgame 各 120 局）MCTS 配对门控：
      最优 `V4.x` 对阵现役 `models/v3_2_62ch_breakout_best.pt`（并加测 180 局对 `models/best.pt` 正式晋级门控）。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junqi.eval_gate import paired_delta_test, paired_z_test, run_gate, sprt_trinomial, wilson_ci
from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.net import JunqiNet
from junqi.nnue import QuantizedNNUE, extract_nnue_dense_from_62ch, load_global_nnue_dual
from junqi.p2_dual_distill import evaluate_value_health, load_p1_arrays
from scripts.train_nnue import _compute_quiet_damp, _eval_split_metrics, eval_expert_from_62ch_batch


def _eval_nnue_all(paths: List[str]) -> Dict[str, Any]:
    with np.load("datasets/p2_teacher_v5_breakout_62ch/val.npz") as d_vt:
        st = d_vt["states"]
        assert float(np.abs(st[:, 35]).max()) == 0.0
        vm = (st[:, 0:24].sum(axis=(1, 2, 3)) > 0.5)
        st = st[vm]
        xu, xt = extract_nnue_dense_from_62ch(st, True)
        exp = eval_expert_from_62ch_batch(st)
        qd = _compute_quiet_damp(st)
        tb = np.clip(d_vt["teacher_best_score"].astype(np.float32)[vm] - 9.65, -400.0, 400.0)
        hs = (~d_vt["teacher_degraded"].astype(bool)[vm]) & (np.abs(tb - exp) <= 85.0)
        hv = d_vt["has_values"].astype(bool)[vm]
        vz = d_vt["values"].astype(np.float32)[vm]
    with np.load("datasets/p1_v6_62ch/test.npz") as d_te:
        ste = d_te["states"]
        assert float(np.abs(ste[:, 35]).max()) == 0.0
        vme = (ste[:, 0:24].sum(axis=(1, 2, 3)) > 0.5)
        ste = ste[vme]
        xue, xte = extract_nnue_dense_from_62ch(ste, True)
        expe = eval_expert_from_62ch_batch(ste)
        qde = _compute_quiet_damp(ste)
        hve = d_te["has_values"].astype(bool)[vme]
        vze = d_te["values"].astype(np.float32)[vme]

    def _qdel(q: QuantizedNNUE, u: np.ndarray, t: np.ndarray) -> np.ndarray:
        au = np.clip(q.b1.astype(np.int32)[None, :] + u.astype(np.int32) @ q.w1.astype(np.int32), 0, 256)
        at = np.clip(q.b1.astype(np.int32)[None, :] + t.astype(np.int32) @ q.w1.astype(np.int32), 0, 256)
        wt = q.w2.astype(np.int32).T
        zu = np.clip(np.right_shift(q.b2[None, :] + np.concatenate([au, at], axis=1) @ wt, 6), 0, 256)
        zt = np.clip(np.right_shift(q.b2[None, :] + np.concatenate([at, au], axis=1) @ wt, 6), 0, 256)
        return np.clip(((zu - zt) @ q.w_out.astype(np.int32)).astype(np.float64) / 16384.0, -80.0, 80.0).astype(np.float32)

    out: Dict[str, Any] = {}
    for p in paths:
        if not os.path.isfile(p):
            continue
        q = QuantizedNNUE.load(p)
        dl = _qdel(q, xu, xt)
        dle = _qdel(q, xue, xte)
        m40 = _eval_split_metrics(exp, dl, qd, has_val=hv, val_z=vz, has_search=hs, search_sc=tb, blend=0.40)
        m100 = _eval_split_metrics(exp, dl, qd, has_val=hv, val_z=vz, has_search=hs, search_sc=tb, blend=1.00)
        mte40 = _eval_split_metrics(
            expe, dle, qde, has_val=hve, val_z=vze,
            has_search=np.zeros(len(ste), dtype=bool), search_sc=np.zeros(len(ste), dtype=np.float32), blend=0.40,
        )
        mte100 = _eval_split_metrics(
            expe, dle, qde, has_val=hve, val_z=vze,
            has_search=np.zeros(len(ste), dtype=bool), search_sc=np.zeros(len(ste), dtype=np.float32), blend=1.00,
        )
        sel_score = -float(m40["search_mae_nnue"]) + 200.0 * float(mte100["decisive_auc_nnue"])
        out[p] = {
            "search_mae_base": float(m40["search_mae_base"]),
            "search_mae_blend040": float(m40["search_mae_nnue"]),
            "search_mae_blend100": float(m100["search_mae_nnue"]),
            "search_corr_blend040": float(m40["search_corr_nnue"]),
            "p1_test_auc_base": float(mte100["decisive_auc_base"]),
            "p1_test_auc_blend040": float(mte40["decisive_auc_nnue"]),
            "p1_test_auc_blend100": float(mte100["decisive_auc_nnue"]),
            "p1_test_wdl_mae_blend100": float(mte100["wdl_mae_nnue"]),
            "rank_score": round(sel_score, 4),
        }
    return out


def run_scale1(out_path: str) -> Dict[str, Any]:
    if os.path.isfile(out_path):
        print(f"[Scale 1] 复用已有结果: {out_path}", flush=True)
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)

    print("[Scale 1] 开始评测冻结测试集 datasets/p1_v6_62ch/test 与 NNUE v1/v2/v3 ...", flush=True)
    p1_test = load_p1_arrays("datasets/p1_v6_62ch", "test")
    assert float(np.abs(p1_test["x"][:, 35]).max()) == 0.0

    models = [
        "models/best.pt",
        "models/v3_2_62ch_breakout_best.pt",
        "models/v4_0_62ch_rail_attn.pt",
        "models/v4_1_62ch_rail_attn.pt",
        "models/v4_2_62ch_rail_attn.pt",
        "models/v4_2_swa_62ch_rail_attn.pt",
    ]
    v4_results: Dict[str, Any] = {}
    for mp in models:
        if not os.path.isfile(mp):
            continue
        net = JunqiNet.load_from_file(mp, device="cuda")
        in_ch = int(getattr(net, "in_channels", 62))
        x_in = p1_test["x"][:, :in_ch]
        vh = evaluate_value_health(net, x_in, p1_test["y"], p1_test["v"], device="cuda")
        del net
        torch.cuda.empty_cache()
        pass_gate = (
            (not bool(vh["collapse_warning"]))
            and float(vh["balanced_acc"]) >= 0.45
            and float(vh["mae"]) < 0.55
            and float(vh["auc"]) >= 0.78
        )
        v4_results[mp] = {
            "in_channels": in_ch,
            "balanced_acc": round(float(vh["balanced_acc"]), 4),
            "mae": round(float(vh["mae"]), 4),
            "auc": round(float(vh["auc"]), 4),
            "collapse": bool(vh["collapse_warning"]),
            "pred_counts": vh.get("pred_counts", {}),
            "pass_hard_gate": pass_gate,
        }
        print(f"  [V-Health] {mp}: pass={pass_gate} | AUC={v4_results[mp]['auc']} BalAcc={v4_results[mp]['balanced_acc']} MAE={v4_results[mp]['mae']} collapse={v4_results[mp]['collapse']}", flush=True)

    nnue_res = _eval_nnue_all(["models/nnue_v1.jnnue", "models/nnue_v2.jnnue", "models/nnue_v3.jnnue"])
    for np_k, nv in nnue_res.items():
        print(f"  [NNUE-Eval] {np_k}: MAE@0.4={nv['search_mae_blend040']} MAE@1.0={nv['search_mae_blend100']} p1_test_AUC={nv['p1_test_auc_blend100']}", flush=True)

    nnue_best = max(nnue_res.keys(), key=lambda k: nnue_res[k]["rank_score"])
    rep = {
        "scale": "Scale 1 - Frozen p1_v6_62ch/test Value Health & NNUE Comparison",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hard_criteria": {"balanced_acc_min": 0.45, "mae_max": 0.55, "auc_min": 0.78, "collapse": False},
        "models": v4_results,
        "nnue_models": nnue_res,
        "selected_nnue_best": nnue_best,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    return rep


def _compact_l1(res: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "overall_score_100": res["overall_score_100"],
        "top1_rate": res["top1_rate"],
        "top3_rate": res["top3_rate"],
        "blunder_rate": res["blunder_rate"],
        "mean_ev_regret": res["mean_ev_regret"],
        "dimensions": {k: v["score_100"] for k, v in res["dimensions"].items()},
        "missed_ids": [m["id"] for m in res.get("missed_puzzles", [])],
    }


def run_scale2(scale1_rep: Dict[str, Any], out_path: str) -> Dict[str, Any]:
    if os.path.isfile(out_path):
        print(f"[Scale 2] 复用已有结果: {out_path}", flush=True)
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)

    nnue_best = scale1_rep["selected_nnue_best"]
    load_global_nnue_dual(nnue_best)
    print(f"[Scale 2] 已加载最优 NNUE: {nnue_best}，开始 JBS-L1 六维雷达评测 ...", flush=True)

    pzs = build_jbs_l1_puzzles()
    omap = _compute_oracle_scores(pzs)

    l1_table: Dict[str, Any] = {}
    for eng in ("expert2", "expert3", "expert3_nnue40"):
        r = evaluate_jbs_l1(make_jbs_agent(eng, time_limit_ms=380, seed=2026), pzs, omap)
        l1_table[eng] = _compact_l1(r)
        print(f"  [JBS-L1] {eng}: {l1_table[eng]['overall_score_100']} (blunder={l1_table[eng]['blunder_rate']:.2%})", flush=True)

    model_tags = [
        ("v3_2", "models/v3_2_62ch_breakout_best.pt"),
        ("v4_0", "models/v4_0_62ch_rail_attn.pt"),
        ("v4_1", "models/v4_1_62ch_rail_attn.pt"),
        ("v4_2", "models/v4_2_62ch_rail_attn.pt"),
        ("v4_2_swa", "models/v4_2_swa_62ch_rail_attn.pt"),
    ]
    for tag, mp in model_tags:
        if not os.path.isfile(mp):
            continue
        l1_table[f"{tag}:nn_policy"] = _compact_l1(evaluate_jbs_l1(make_jbs_agent("nn_policy", model_path=mp, seed=2026), pzs, omap))
        l1_table[f"{tag}:nn_mcts_48"] = _compact_l1(evaluate_jbs_l1(make_jbs_agent("nn_mcts_48", model_path=mp, seed=2026), pzs, omap))
        l1_table[f"{tag}:gumbel_mcts_48"] = _compact_l1(evaluate_jbs_l1(make_jbs_agent("gumbel_mcts_48", model_path=mp, seed=2026), pzs, omap))
        l1_table[f"{tag}:p4_hybrid"] = _compact_l1(evaluate_jbs_l1(make_jbs_agent("p4_hybrid", model_path=mp, time_limit_ms=380, seed=2026), pzs, omap))
        print(
            f"  [JBS-L1] {tag} ({os.path.basename(mp)}): policy={l1_table[f'{tag}:nn_policy']['overall_score_100']} | "
            f"puct48={l1_table[f'{tag}:nn_mcts_48']['overall_score_100']} | "
            f"gumbel48={l1_table[f'{tag}:gumbel_mcts_48']['overall_score_100']} | "
            f"p4_hybrid={l1_table[f'{tag}:p4_hybrid']['overall_score_100']}",
            flush=True,
        )

    # 在通过标尺 1 硬门槛的新一代 V4.x 候选中选出综合冠军 v4_best
    v4x_cands = [
        ("v4_1", "models/v4_1_62ch_rail_attn.pt"),
        ("v4_2", "models/v4_2_62ch_rail_attn.pt"),
        ("v4_2_swa", "models/v4_2_swa_62ch_rail_attn.pt"),
    ]
    passing_v4x = [(t, p) for t, p in v4x_cands if scale1_rep["models"].get(p, {}).get("pass_hard_gate", False)]
    if not passing_v4x:
        passing_v4x = v4x_cands

    def _v4x_rank_key(item):
        t, p = item
        s1 = scale1_rep["models"][p]
        return (
            0.40 * l1_table[f"{t}:gumbel_mcts_48"]["overall_score_100"]
            + 0.30 * l1_table[f"{t}:nn_policy"]["overall_score_100"]
            + 0.30 * l1_table[f"{t}:p4_hybrid"]["overall_score_100"]
            + 100.0 * s1["auc"]
        )

    best_tag, v4_best = max(passing_v4x, key=_v4x_rank_key)
    print(f"[Scale 2] 选定最优健康 V4.x 候选: {v4_best} ({best_tag})，启动 JBS-L2 160 局四轨同牌复式赛 ...", flush=True)

    # 1. 最优 V4.x p4_hybrid vs expert2 (160 局: 20 副/轨 × 4 轨 × 先后手)
    l2_v4_best_160g = run_jbs_l2_duplicate(
        "p4_hybrid", "expert2",
        boards_per_track=20,
        model_a=v4_best,
        time_limit_ms=250,
        seed=20261124,
    )
    print(
        f"  [JBS-L2 160g] p4_hybrid({os.path.basename(v4_best)}) vs expert2: "
        f"{l2_v4_best_160g['wins_a']}W/{l2_v4_best_160g['draws']}D/{l2_v4_best_160g['losses_a']}L "
        f"= {l2_v4_best_160g['score_rate_a']:.2%} (SPRT={l2_v4_best_160g['sprt']['decision']})",
        flush=True,
    )

    # 2. expert3_nnue40(nnue_best) vs expert3 (160 局同种子对标) & vs expert2 (160 局同种子对标)
    l2_nnue_vs_exp3_160g = run_jbs_l2_duplicate(
        "expert3_nnue40", "expert3",
        boards_per_track=20,
        time_limit_ms=250,
        seed=20261124,
    )
    print(
        f"  [JBS-L2 160g] expert3_nnue40({os.path.basename(nnue_best)}) vs expert3: "
        f"{l2_nnue_vs_exp3_160g['wins_a']}W/{l2_nnue_vs_exp3_160g['draws']}D/{l2_nnue_vs_exp3_160g['losses_a']}L "
        f"= {l2_nnue_vs_exp3_160g['score_rate_a']:.2%} (paired_delta={l2_nnue_vs_exp3_160g['paired_delta']['mean']:+.2f})",
        flush=True,
    )
    l2_nnue_vs_exp2_160g = run_jbs_l2_duplicate(
        "expert3_nnue40", "expert2",
        boards_per_track=20,
        time_limit_ms=250,
        seed=20261124,
    )
    print(
        f"  [JBS-L2 160g] expert3_nnue40({os.path.basename(nnue_best)}) vs expert2: "
        f"{l2_nnue_vs_exp2_160g['wins_a']}W/{l2_nnue_vs_exp2_160g['draws']}D/{l2_nnue_vs_exp2_160g['losses_a']}L "
        f"= {l2_nnue_vs_exp2_160g['score_rate_a']:.2%}",
        flush=True,
    )

    # 3. 同等条件 V4.0 对照 (64 局: 8 副/轨 × 4 轨) 与 V3.2 历史/现场对照
    l2_v4_0_64g = run_jbs_l2_duplicate(
        "p4_hybrid", "expert2",
        boards_per_track=8,
        model_a="models/v4_0_62ch_rail_attn.pt",
        time_limit_ms=250,
        seed=20261124,
    )
    l2_v3_2_64g = run_jbs_l2_duplicate(
        "p4_hybrid", "expert2",
        boards_per_track=8,
        model_a="models/v3_2_62ch_breakout_best.pt",
        time_limit_ms=250,
        seed=20261124,
    )
    print(
        f"  [JBS-L2 对照] V3.2={l2_v3_2_64g['score_rate_a']:.2%} | V4.0={l2_v4_0_64g['score_rate_a']:.2%} | "
        f"{best_tag}(160g)={l2_v4_best_160g['score_rate_a']:.2%}",
        flush=True,
    )

    rep = {
        "scale": "Scale 2 - JBS-L1 (36 Puzzles) & JBS-L2 (160-Game 4-Track Duplicate)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selected_v4_best": v4_best,
        "selected_v4_tag": best_tag,
        "selected_nnue_best": nnue_best,
        "jbs_l1": l1_table,
        "jbs_l2_160g_v4_best_vs_expert2": l2_v4_best_160g,
        "jbs_l2_160g_expert3_nnue40_vs_expert3": l2_nnue_vs_exp3_160g,
        "jbs_l2_160g_expert3_nnue40_vs_expert2": l2_nnue_vs_exp2_160g,
        "jbs_l2_64g_v4_0_vs_expert2": l2_v4_0_64g,
        "jbs_l2_64g_v3_2_vs_expert2": l2_v3_2_64g,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    return rep


def _combine_gate_subreports(sub_reps: Dict[str, Dict[str, Any]], spec_a: str, spec_b: str, model_a: str, model_b: str | None) -> Dict[str, Any]:
    w = sum(r["totals"]["wins"] for r in sub_reps.values())
    d = sum(r["totals"]["draws"] for r in sub_reps.values())
    l = sum(r["totals"]["losses"] for r in sub_reps.values())
    n = w + d + l
    sc_sum = w + 0.5 * d
    sr = sc_sum / max(1, n)
    wil = wilson_ci(sc_sum, n)
    dec_n = w + l
    dec_wr = w / max(1, dec_n)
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
        "decisive_only_win_rate": round(dec_wr, 4),
        "sprt": sprt,
        "promote": promote,
        "phases": {
            k: {
                "n_games": r["n_games"],
                "totals": r["totals"],
                "score_rate": round(r["score_rate"], 4),
                "score_rate_wilson": [round(r["score_rate_wilson"][0], 4), round(r["score_rate_wilson"][1], 4)],
                "adjudicated_score_rate": round(r["adjudicated"]["score_rate"], 4),
                "paired_delta_mean": round(float(r["paired_delta"]["mean"]), 3),
                "paired_z": r["paired"],
                "reason_breakdown": r["reason_breakdown"],
            }
            for k, r in sub_reps.items()
        },
    }


def run_scale3(scale2_rep: Dict[str, Any], out_path: str) -> Dict[str, Any]:
    if os.path.isfile(out_path):
        print(f"[Scale 3] 复用已有结果: {out_path}", flush=True)
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)

    v4_best = scale2_rep["selected_v4_best"]
    nnue_best = scale2_rep["selected_nnue_best"]
    load_global_nnue_dual(nnue_best)
    print(f"[Scale 3] 启动 200 局大棋盘混合引擎实战赛: p4hybrid3_nnue40_lmr({os.path.basename(v4_best)}) vs expert2 ...", flush=True)

    seeds_50 = list(range(50000, 50050))
    with open("eval_sets/midgame.jsonl", encoding="utf-8") as f:
        mid_lines = [ln.strip() for ln in f if ln.strip()][:50]

    t0 = time.perf_counter()
    rep_mid = run_gate(
        "p4hybrid3_nnue40_lmr",
        "expert2",
        seeds=seeds_50,
        init_states=mid_lines,
        workers=6,
        model_a=v4_best,
        device="cuda",
    )
    print(
        f"  [Scale 3 | 中盘 100 局] {rep_mid['totals']['wins']}W/{rep_mid['totals']['draws']}D/{rep_mid['totals']['losses']}L "
        f"= {rep_mid['score_rate']:.2%} | adj={rep_mid['adjudicated']['score_rate']:.2%} | Δ={rep_mid['paired_delta']['mean']:+.2f}",
        flush=True,
    )

    rep_full = run_gate(
        "p4hybrid3_nnue40_lmr",
        "expert2",
        seeds=seeds_50,
        init_states=None,
        workers=6,
        model_a=v4_best,
        device="cuda",
    )
    print(
        f"  [Scale 3 | 全盘 100 局] {rep_full['totals']['wins']}W/{rep_full['totals']['draws']}D/{rep_full['totals']['losses']}L "
        f"= {rep_full['score_rate']:.2%} | adj={rep_full['adjudicated']['score_rate']:.2%} | Δ={rep_full['paired_delta']['mean']:+.2f}",
        flush=True,
    )

    combined = _combine_gate_subreports(
        {"midgame_100g": rep_mid, "full_board_100g": rep_full},
        "p4hybrid3_nnue40_lmr",
        "expert2",
        v4_best,
        None,
    )
    combined["scale"] = "Scale 3 - 200-Game Full & Midgame Hybrid vs Expert2 Match"
    combined["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(
        f"  [Scale 3 合计 200 局] {combined['totals']['wins']}W/{combined['totals']['draws']}D/{combined['totals']['losses']}L "
        f"= {combined['score_rate']:.2%} (Wilson95={combined['score_rate_wilson']}, SPRT={combined['sprt']['decision']})",
        flush=True,
    )
    return combined


def run_scale4(scale2_rep: Dict[str, Any], out_path: str) -> Dict[str, Any]:
    if os.path.isfile(out_path):
        print(f"[Scale 4] 复用已有结果: {out_path}", flush=True)
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)

    v4_best = scale2_rep["selected_v4_best"]
    v3_2_path = "models/v3_2_62ch_breakout_best.pt"
    print(f"[Scale 4] 启动 360 局跨三阶段 MCTS 配对门控: gumbel_mcts_32({os.path.basename(v4_best)}) vs nn_mcts_32(v3_2_62ch_breakout_best.pt) ...", flush=True)

    phase_files = {
        "opening": "eval_sets/opening.jsonl",
        "midgame": "eval_sets/midgame.jsonl",
        "endgame": "eval_sets/endgame.jsonl",
    }
    t0 = time.perf_counter()
    sub_v32: Dict[str, Dict[str, Any]] = {}
    for idx_p, (pname, pfile) in enumerate(phase_files.items()):
        with open(pfile, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()][:60]
        seeds_60 = [60000 + idx_p * 1000 + i for i in range(len(lines))]
        r = run_gate(
            "gumbel_mcts_32",
            "nn_mcts_32",
            seeds=seeds_60,
            init_states=lines,
            workers=6,
            model_a=v4_best,
            model_b=v3_2_path,
            device="cuda",
        )
        sub_v32[pname] = r
        print(
            f"  [Scale 4 vs V3.2 | {pname} 120g] {r['totals']['wins']}W/{r['totals']['draws']}D/{r['totals']['losses']}L "
            f"= {r['score_rate']:.2%} | adj={r['adjudicated']['score_rate']:.2%} | Δ={r['paired_delta']['mean']:+.2f}",
            flush=True,
        )

    comb_v32 = _combine_gate_subreports(sub_v32, "gumbel_mcts_32", "nn_mcts_32", v4_best, v3_2_path)
    print(
        f"  [Scale 4 vs V3.2 合计 360 局] {comb_v32['totals']['wins']}W/{comb_v32['totals']['draws']}D/{comb_v32['totals']['losses']}L "
        f"= {comb_v32['score_rate']:.2%} (Wilson95={comb_v32['score_rate_wilson']}, SPRT={comb_v32['sprt']['decision']})",
        flush=True,
    )

    # 加测对 models/best.pt 的跨三阶段 180 局正式晋级门控（同算法同模拟预算 nn_mcts_32 对等检验 + Gumbel 检验）
    comb_best = None
    if os.path.isfile("models/best.pt"):
        print(f"[Scale 4-Bonus] 加测 180 局跨三阶段对 models/best.pt 正式门控 ...", flush=True)
        sub_best: Dict[str, Dict[str, Any]] = {}
        for idx_p, (pname, pfile) in enumerate(phase_files.items()):
            with open(pfile, encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()][:30]
            seeds_30 = [70000 + idx_p * 1000 + i for i in range(len(lines))]
            r = run_gate(
                "nn_mcts_32",
                "nn_mcts_32",
                seeds=seeds_30,
                init_states=lines,
                workers=6,
                model_a=v4_best,
                model_b="models/best.pt",
                device="cuda",
            )
            sub_best[pname] = r
            print(
                f"  [Scale 4 vs best.pt | {pname} 60g] {r['totals']['wins']}W/{r['totals']['draws']}D/{r['totals']['losses']}L "
                f"= {r['score_rate']:.2%} | adj={r['adjudicated']['score_rate']:.2%}",
                flush=True,
            )
        comb_best = _combine_gate_subreports(sub_best, "nn_mcts_32", "nn_mcts_32", v4_best, "models/best.pt")
        print(
            f"  [Scale 4 vs best.pt 合计 180 局] {comb_best['totals']['wins']}W/{comb_best['totals']['draws']}D/{comb_best['totals']['losses']}L "
            f"= {comb_best['score_rate']:.2%} (promote={comb_best['promote']})",
            flush=True,
        )

    out_rep = {
        "scale": "Scale 4 - 360-Game Cross-3-Phase MCTS Paired Gate",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vs_v3_2_360g": comb_v32,
        "vs_best_pt_180g": comb_best,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_rep, f, indent=2, ensure_ascii=False)
    return out_rep


def main() -> None:
    t_all = time.perf_counter()
    s1 = run_scale1("reports/gate_overnight_scale1_p1_test.json")
    s2 = run_scale2(s1, "reports/gate_overnight_scale2_jbs.json")
    s3 = run_scale3(s2, "reports/gate_overnight_scale3_hybrid_vs_expert2_200g.json")
    s4 = run_scale4(s2, "reports/gate_overnight_scale4_mcts_360g.json")
    print(f"\n✅ [Phase 4 四重权威门控全部完成] 总耗时 {(time.perf_counter() - t_all)/60.0:.2f} 分钟", flush=True)


if __name__ == "__main__":
    main()
