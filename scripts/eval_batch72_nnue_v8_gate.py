"""Batch 72（阶段：P1 / P2 / P4）空载权威验收门控脚本：
1. 核验五分桶 `models/nnue_v8_mb.jnnue` Python/C++ 跨全 5 桶 `0.0` 逐位一致性与单叶 AVX2 延迟；
2. 同口径空载对比 `nnue_v8_mb` vs 现役 `nnue_v5_mb` 在四大基准上的表现：
   - `JBS-L1 (36)`
   - `JBS-v2.1 Audited (100)`
   - 冻结 `JBS-v2 Hard (90)`
   - 全新未饱和实战临床基准 `JBS-v3 Clinical (48)`
   同时覆盖 `expert3_nnue40` 与 `p4_hybrid(v7_4_soup, 350ms)` 双形态；
3. 运行 64 局镜像直接对抗：`expert3_nnue40(nnue_v8_mb)` vs `expert3_nnue40(nnue_v5_mb)`；
4. 运行 64 局 `JBS-L2` 镜像对抗：`p4_hybrid(v7_4_soup + nnue_v8_mb, 350ms)` vs `expert2` (`seed=20261129`)；
5. 严格遵守 AGENTS.md 晋级纪律：仅报告实证结果，由硬门控决定是否替换 `DEFAULT_NNUE_PATH`。
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import sys
import time
from typing import Any, Dict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.config import EvalWeights, RuleConfig, SearchConfig
from junqi.core_bridge import encode_state_blob, eval_expert_auto, junqi_core
from junqi.eval_expert import evaluate_expert
from junqi.jbs_suite import (
    JBSAgentAdapter,
    _compute_oracle_scores,
    _play_single_micro_game,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.jbs_v2_audited import build_jbs_v2_1_audited_puzzles, evaluate_jbs_v2_1_audited
from junqi.jbs_v2_hard import (
    build_jbs_v2_hard_puzzles,
    compute_jbs_v2_oracle_scores,
    evaluate_jbs_v2_hard,
)
from junqi.jbs_v3_clinical import (
    build_jbs_v3_clinical_puzzles,
    compute_jbs_v3_oracle_scores,
    evaluate_jbs_v3_clinical,
)
from junqi.micro_sandbox import MICRO_TRACKS, gen_micro_scenario, make_conserved_state
from junqi.nnue import QuantizedNNUE, load_global_nnue_dual
from junqi.p2_dual_distill import scrub_public_state
from junqi.rules import Rank
from junqi.state import Piece, deal


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_nnue_bit_exact_and_latency(jpath: str) -> Dict[str, Any]:
    assert load_global_nnue_dual(jpath), f"Failed to load {jpath}"
    qnet = QuantizedNNUE.load(jpath)
    rng = random.Random(202672)
    cfg = RuleConfig()
    blobs = []
    buckets_seen = set()
    max_diff = 0.0
    for _ in range(120):
        st = deal(rng, cfg)
        steps = rng.randint(2, 110)
        for _ in range(steps):
            if st.is_terminal():
                break
            st = st.apply(rng.choice(st.legal_actions()))
        if st.is_terminal() or st.my_color() is None:
            continue
        pub = scrub_public_state(st)
        hid = pub.remaining_hidden_count()
        hb = (
            0 if hid <= 0 else 1 if hid <= 2 else 2 if hid <= 5 else 3 if hid <= 10
            else 4 if hid <= 16 else 5 if hid <= 24 else 6 if hid <= 32 else 7 if hid <= 40 else 8
        )
        pb = min(4, (hb + 1) >> 1)
        buckets_seen.add(pb)
        b = encode_state_blob(pub)
        blobs.append(b)
        for s in (0, 1):
            vp = qnet.evaluate(pub, s)
            vc = junqi_core.eval_nnue_blob(b, s)
            max_diff = max(max_diff, abs(vp - vc))
        w_chk = EvalWeights(nnue_weight=0.40)
        assert abs(evaluate_expert(pub, 0, w_chk) - eval_expert_auto(pub, 0, w_chk)) < 1e-11

    # 补充 0 暗子残局态确保 pb=0 必被覆盖
    st_eg = make_conserved_state(
        {
            (11, 1): Piece("r", Rank.QI, True), (10, 1): Piece("r", Rank.LEI, True),
            (0, 1): Piece("b", Rank.QI, True), (1, 1): Piece("b", Rank.LEI, True),
            (7, 1): Piece("r", Rank.SI, True), (3, 2): Piece("b", Rank.JUN, True),
        },
        turn=0, seat_color={0: "r", 1: "b"}, cfg=cfg,
    )
    b_eg = encode_state_blob(st_eg)
    buckets_seen.add(0)
    for s in (0, 1):
        max_diff = max(max_diff, abs(qnet.evaluate(st_eg, s) - junqi_core.eval_nnue_blob(b_eg, s)))
    assert max_diff == 0.0, f"NNUE Py/C++ mismatch: {max_diff}"

    for _ in range(500):
        junqi_core.eval_nnue_blob(blobs[0], 0)
    n_iters = 20000
    t0 = time.perf_counter()
    for i in range(n_iters):
        junqi_core.eval_nnue_blob(blobs[i % len(blobs)], i & 1)
    ns_per_eval = (time.perf_counter() - t0) * 1e9 / n_iters
    return {
        "max_abs_diff": max_diff,
        "blob_eval_ns": round(ns_per_eval, 2),
        "n_checked": len(blobs) + 1,
        "buckets_verified": sorted(buckets_seen),
    }


def _eval_all_jbs_with_nnue(
    nnue_path: str,
    model_path: str,
    p_l1, o_l1,
    p_v2a, o_v2a,
    p_v2f, o_v2f,
    p_v3, o_v3,
    device: str,
) -> Dict[str, Any]:
    assert load_global_nnue_dual(nnue_path)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ag_hyb = make_jbs_agent("p4_hybrid", model_path=model_path, time_limit_ms=350, device=device)
    assert load_global_nnue_dual(nnue_path)
    r_l1 = evaluate_jbs_l1(ag_hyb, p_l1, o_l1)
    assert load_global_nnue_dual(nnue_path)
    r_v2a = evaluate_jbs_v2_1_audited(ag_hyb, p_v2a, o_v2a)
    assert load_global_nnue_dual(nnue_path)
    r_v2f = evaluate_jbs_v2_hard(ag_hyb, p_v2f, o_v2f)
    assert load_global_nnue_dual(nnue_path)
    r_v3 = evaluate_jbs_v3_clinical(ag_hyb, p_v3, o_v3)

    ag_exp = make_jbs_agent("expert3_nnue40", time_limit_ms=350, device="cpu")
    assert load_global_nnue_dual(nnue_path)
    e_l1 = evaluate_jbs_l1(ag_exp, p_l1, o_l1)
    assert load_global_nnue_dual(nnue_path)
    e_v2a = evaluate_jbs_v2_1_audited(ag_exp, p_v2a, o_v2a)
    assert load_global_nnue_dual(nnue_path)
    e_v2f = evaluate_jbs_v2_hard(ag_exp, p_v2f, o_v2f)
    assert load_global_nnue_dual(nnue_path)
    e_v3 = evaluate_jbs_v3_clinical(ag_exp, p_v3, o_v3)

    return {
        "p4_hybrid": {
            "jbs_l1": r_l1["overall_score_100"],
            "jbs_l1_blunder": r_l1["blunder_rate"],
            "jbs_v2_1": r_v2a["overall_score_100"],
            "jbs_v2_1_blunder": r_v2a["blunder_rate"],
            "jbs_v2_frozen": r_v2f["overall_score_100"],
            "jbs_v2_frozen_blunder": r_v2f["blunder_rate"],
            "jbs_v3_clinical": r_v3["overall_score_100"],
            "jbs_v3_top1": r_v3["top1_rate"],
            "jbs_v3_blunder": r_v3["blunder_rate"],
            "jbs_v3_regret": r_v3["mean_ev_regret"],
            "jbs_v3_dims": {k: v["score_100"] for k, v in r_v3["dimensions"].items()},
        },
        "expert3_nnue40": {
            "jbs_l1": e_l1["overall_score_100"],
            "jbs_v2_1": e_v2a["overall_score_100"],
            "jbs_v2_frozen": e_v2f["overall_score_100"],
            "jbs_v2_frozen_blunder": e_v2f["blunder_rate"],
            "jbs_v3_clinical": e_v3["overall_score_100"],
            "jbs_v3_top1": e_v3["top1_rate"],
            "jbs_v3_blunder": e_v3["blunder_rate"],
            "jbs_v3_dims": {k: v["score_100"] for k, v in e_v3["dimensions"].items()},
        },
    }


def _run_nnue_h2h_64g(nnue_cand: str, nnue_base: str, seed: int = 20261202) -> Dict[str, Any]:
    from junqi.ai import ExpertAgent

    exp_a = ExpertAgent(SearchConfig(depth=3, time_limit_ms=180), weights=EvalWeights(nnue_weight=0.40), seed=2026)
    exp_b = ExpertAgent(SearchConfig(depth=3, time_limit_ms=180), weights=EvalWeights(nnue_weight=0.40), seed=2027)

    def _act_a(st, k, av, hc):
        load_global_nnue_dual(nnue_cand)
        return exp_a.choose_actions(st, topn=k, avoid=av)

    def _act_b(st, k, av, hc):
        load_global_nnue_dual(nnue_base)
        return exp_b.choose_actions(st, topn=k, avoid=av)

    ad_a = JBSAgentAdapter("expert3(nnue_v8_mb)", _act_a)
    ad_b = JBSAgentAdapter("expert3(nnue_v5_mb)", _act_b)

    wins_a = draws = losses_a = 0
    track_rec: Dict[str, Dict[str, int]] = {}
    rng = random.Random(seed)
    for trk in MICRO_TRACKS:
        tw = td = tl = 0
        for _ in range(8):
            st0 = gen_micro_scenario(trk, rng)
            g1 = _play_single_micro_game(st0, ad_a, ad_b, max_extra_plies=160)
            if g1["winner"] == 0:
                wins_a += 1; tw += 1
            elif g1["winner"] == 1:
                losses_a += 1; tl += 1
            else:
                draws += 1; td += 1

            g2 = _play_single_micro_game(st0, ad_b, ad_a, max_extra_plies=160)
            if g2["winner"] == 1:
                wins_a += 1; tw += 1
            elif g2["winner"] == 0:
                losses_a += 1; tl += 1
            else:
                draws += 1; td += 1
        track_rec[trk] = {"w": tw, "d": td, "l": tl}

    tot = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(1, tot)
    dec = wins_a + losses_a
    return {
        "seed": seed,
        "games": tot,
        "wins_v8": wins_a,
        "draws": draws,
        "losses_v8": losses_a,
        "score_rate_v8": round(sc, 4),
        "decisive_win_rate_v8": round(wins_a / max(1, dec), 4) if dec else 0.5,
        "tracks": track_rec,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cand_nnue = "models/nnue_v8_mb.jnnue"
    base_nnue = "models/nnue_v5_mb.jnnue"
    model_path = "models/v7_4_soup_74ch_wdl_rl.pt"

    parity = _verify_nnue_bit_exact_and_latency(cand_nnue)
    print(f"[PARITY] nnue_v8_mb Py/C++ diff={parity['max_abs_diff']} | eval={parity['blob_eval_ns']} ns | buckets={parity['buckets_verified']}", flush=True)

    print("[GATE] 预计算 JBS-L1 / JBS-v2.1 / JBS-v2 Hard / JBS-v3 Clinical 纯手工 Oracle...", flush=True)
    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)
    p_v3 = build_jbs_v3_clinical_puzzles()
    o_v3 = compute_jbs_v3_oracle_scores(p_v3, oracle_depth=5, oracle_ms=550)

    print("[GATE] 评测现役基线 nnue_v5_mb ...", flush=True)
    res_v5 = _eval_all_jbs_with_nnue(base_nnue, model_path, p_l1, o_l1, p_v2a, o_v2a, p_v2f, o_v2f, p_v3, o_v3, device)
    print(f"[JBS | nnue_v5_mb] {json.dumps(res_v5, ensure_ascii=False)}", flush=True)

    print("[GATE] 评测候选零漂移 nnue_v8_mb ...", flush=True)
    res_v8 = _eval_all_jbs_with_nnue(cand_nnue, model_path, p_l1, o_l1, p_v2a, o_v2a, p_v2f, o_v2f, p_v3, o_v3, device)
    print(f"[JBS | nnue_v8_mb] {json.dumps(res_v8, ensure_ascii=False)}", flush=True)

    print("[GATE] 启动 64 局镜像直接对抗: expert3_nnue40(nnue_v8_mb) vs expert3_nnue40(nnue_v5_mb) ...", flush=True)
    h2h_v8_vs_v5 = _run_nnue_h2h_64g(cand_nnue, base_nnue, seed=20261202)
    print(f"[H2H 64g | nnue_v8_mb vs nnue_v5_mb] {json.dumps(h2h_v8_vs_v5, ensure_ascii=False)}", flush=True)

    # 也在 Batch 67 同种子 20261129 上跑一次 64 局直接对抗，消除单一种子方差
    print("[GATE] 启动第 2 组 64 局镜像直接对抗 (seed=20261129) ...", flush=True)
    h2h_seed2 = _run_nnue_h2h_64g(cand_nnue, base_nnue, seed=20261129)
    print(f"[H2H 64g seed2 | nnue_v8_mb vs nnue_v5_mb] {json.dumps(h2h_seed2, ensure_ascii=False)}", flush=True)

    tot_w = h2h_v8_vs_v5["wins_v8"] + h2h_seed2["wins_v8"]
    tot_d = h2h_v8_vs_v5["draws"] + h2h_seed2["draws"]
    tot_l = h2h_v8_vs_v5["losses_v8"] + h2h_seed2["losses_v8"]
    tot_g = tot_w + tot_d + tot_l
    h2h_128g = {
        "games": tot_g,
        "wins_v8": tot_w,
        "draws": tot_d,
        "losses_v8": tot_l,
        "score_rate_v8": round((tot_w + 0.5 * tot_d) / max(1, tot_g), 4),
    }
    print(f"[H2H 128g 汇总 | nnue_v8_mb vs nnue_v5_mb] {h2h_128g}", flush=True)

    # 64 局 JBS-L2: p4_hybrid(v7_4_soup + nnue_v8_mb, 350ms) vs expert2 (同种子 20261129 对照 Batch 71)
    print("[GATE] 启动 64 局 JBS-L2: p4_hybrid(v7_4_soup + nnue_v8_mb, 350ms) vs expert2 ...", flush=True)
    load_global_nnue_dual(cand_nnue)
    l2_64g = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        seed=20261129,
        model_a=model_path,
        time_limit_ms=350,
        device=device,
    )
    pd_mean = float(l2_64g.get("paired_delta", {}).get("mean", 0.0))
    print(
        f"[JBS-L2 64g | v7_4_soup + nnue_v8_mb] {l2_64g['wins_a']}W/{l2_64g['draws']}D/{l2_64g['losses_a']}L "
        f"= {l2_64g['score_rate_a']*100:.2f}% | SPRT={l2_64g['sprt']['decision']} (LLR={l2_64g['sprt']['llr']:+.2f}) "
        f"| paired_delta={pd_mean:+.2f}",
        flush=True,
    )

    # 恢复默认现役权重到全局槽位，避免副作用
    load_global_nnue_dual(base_nnue)

    # 严格自动判定建议（仅作证据，真正切线仍由人工审阅报告后决定）
    p4_v5 = res_v5["p4_hybrid"]
    p4_v8 = res_v8["p4_hybrid"]
    promote_recommended = (
        parity["max_abs_diff"] == 0.0
        and h2h_128g["score_rate_v8"] > 0.50
        and tot_w > tot_l
        and p4_v8["jbs_l1"] >= p4_v5["jbs_l1"] - 0.5
        and p4_v8["jbs_v2_1"] >= p4_v5["jbs_v2_1"] - 0.5
        and p4_v8["jbs_v2_frozen"] >= p4_v5["jbs_v2_frozen"] - 0.5
        and p4_v8["jbs_v3_clinical"] >= p4_v5["jbs_v3_clinical"] - 0.5
        and l2_64g["score_rate_a"] >= 0.59
        and l2_64g["sprt"]["decision"] == "accept_h1"
    )

    report = {
        "stage": "P1/P2/P4 Batch 72 Unloaded Gate (JBS-v3 Clinical + Zero-Drift NNUE v8)",
        "model_used": model_path,
        "cand_nnue": cand_nnue,
        "cand_sha256": _sha256(cand_nnue),
        "cand_bytes": os.path.getsize(cand_nnue),
        "base_nnue": base_nnue,
        "base_sha256": _sha256(base_nnue),
        "parity_and_latency": parity,
        "jbs_nnue_v5_mb": res_v5,
        "jbs_nnue_v8_mb": res_v8,
        "h2h_64g_seed_20261202": h2h_v8_vs_v5,
        "h2h_64g_seed_20261129": h2h_seed2,
        "h2h_128g_combined": h2h_128g,
        "jbs_l2_64g_v7_4_soup_nnue_v8": l2_64g,
        "promote_recommended": promote_recommended,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    os.makedirs("reports", exist_ok=True)
    out_report = "reports/batch72_nnue_v8_and_jbs_v3_gate.json"
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[GATE] 全部完成 ({report['elapsed_sec']:.1f}s) | promote_recommended={promote_recommended} -> {out_report}", flush=True)


if __name__ == "__main__":
    main()
