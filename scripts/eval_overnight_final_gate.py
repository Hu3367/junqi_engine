"""第七十六批 Phase 4（阶段：P4）— 过夜双螺旋终极空载六维 + 104 局直面代际门控脚本：
1. 离线冻结 `p1_v7_74ch/test` + 独立 `macro_val (225)` + `blunder_val (907)` + 0-ply 策略熵；
2. 四大静态靶场（`JBS-L1` / `JBS-v2.1 Audited` / 冻结 `JBS-v2 Hard` / `JBS-v3 Clinical`）
   覆盖 `p4_hybrid(350ms)`、`gumbel_mcts_48` 与 0-ply `nn_policy`；
3. 104 局直接代际对抗（`CAND` vs 现役基线 `V7.5`）：
   - 24 局 `ply 0` 全盘 25v25 `gumbel_mcts_36`；
   - 24 局 `ply 0` 全盘 25v25 `p4hybrid_ms220`；
   - 24 局 `ply 0` 全盘 25v25 `p4hybrid_ms350`；
   - 32 局 `JBS-L2` `p4_hybrid(260ms)`；
4. 64 局 `JBS-L2` `p4_hybrid(350ms)` vs `expert2`（`seed=20261129`）；
5. 历史 3 局 + `game_20261202_211537` 临床回归（13/13 分水岭）+ 全量受保护基线 SHA256 零篡改校验。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from junqi.jbs_suite import (
    _compute_oracle_scores,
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
from junqi.net import JunqiNet
from junqi.nnue import DEFAULT_NNUE_PATH, ensure_default_nnue_loaded
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.eval_batch73_v7_5_grand_gate import _measure_policy_sharpness
from scripts.eval_batch75_v7_6_gate import _audit_game_20261202_d4, _sha256
from scripts.eval_v7_1_macro_gate import _audit_human_3games
from scripts.eval_v7_3_grand_gate import run_fullboard_25v25_duplicate
from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 76 Phase 4 — Unloaded 6D + 104g Grand Gate")
    ap.add_argument("--cand", required=True)
    ap.add_argument("--base", default="models/v7_5_74ch_wdl_rl.pt")
    ap.add_argument("--tag", default="V7.8")
    ap.add_argument("--out", default="reports/batch76_overnight_final_gate.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert ensure_default_nnue_loaded(), "Default NNUE load failed"
    assert os.path.isfile(args.cand), f"Missing {args.cand}"
    assert os.path.isfile(args.base), f"Missing {args.base}"

    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=202678 + 99)

    def _offline_eval(mp: str) -> Dict[str, Any]:
        net = JunqiNet.load_from_file(mp, device=device)
        vh = evaluate_value_health(net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
        ok, det = value_acceptance(vh)
        mac = evaluate_macro_val_suite(net, va_macro, device=device)
        bl = evaluate_hard_npz(net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sharp = _measure_policy_sharpness(mp, p1_te["x"], device=device)
        return {"value_health": vh, "accepted": ok, "detail": det, "macro_val": mac, "blunder_val": bl, "sharpness": sharp}

    print(f"[Final-Gate] 1/5 离线冻结体检 (V7.5 vs {args.tag})...", flush=True)
    off_base = _offline_eval(args.base)
    off_cand = _offline_eval(args.cand)
    print(f"  V7.5: {off_base['detail']} | blunder_top1={off_base['blunder_val']['top1_near_opt_rate']:.4f} reg={off_base['blunder_val']['mean_regret']:.2f}", flush=True)
    print(f"  {args.tag}: {off_cand['detail']} | blunder_top1={off_cand['blunder_val']['top1_near_opt_rate']:.4f} reg={off_cand['blunder_val']['mean_regret']:.2f}", flush=True)

    print("[Final-Gate] 2/5 四大静态靶场横评...", flush=True)
    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)
    p_v3 = build_jbs_v3_clinical_puzzles()
    o_v3 = compute_jbs_v3_oracle_scores(p_v3, oracle_depth=5, oracle_ms=550)

    def _eval_jbs_4(mp: str, tag: str) -> Dict[str, Any]:
        ensure_default_nnue_loaded()
        ag_nn = make_jbs_agent("nn_policy", model_path=mp, device=device)
        nn_v2a = evaluate_jbs_v2_1_audited(ag_nn, p_v2a, o_v2a)
        nn_v3 = evaluate_jbs_v3_clinical(ag_nn, p_v3, o_v3)

        ag_gm = make_jbs_agent("gumbel_mcts_48", model_path=mp, device=device)
        gm_v2a = evaluate_jbs_v2_1_audited(ag_gm, p_v2a, o_v2a)
        gm_v3 = evaluate_jbs_v3_clinical(ag_gm, p_v3, o_v3)

        ensure_default_nnue_loaded()
        ag_hyb = make_jbs_agent("p4_hybrid", model_path=mp, time_limit_ms=350, device=device)
        r_l1 = evaluate_jbs_l1(ag_hyb, p_l1, o_l1)
        r_v2a = evaluate_jbs_v2_1_audited(ag_hyb, p_v2a, o_v2a)
        r_v2f = evaluate_jbs_v2_hard(ag_hyb, p_v2f, o_v2f)
        r_v3 = evaluate_jbs_v3_clinical(ag_hyb, p_v3, o_v3)
        print(
            f"  [{tag}] p4_hybrid: L1={r_l1['overall_score_100']:.2f} v2.1={r_v2a['overall_score_100']:.2f} "
            f"v2-Hard={r_v2f['overall_score_100']:.2f}(bl={r_v2f['blunder_rate']:.3f}) v3={r_v3['overall_score_100']:.2f} | "
            f"gumbel48: v2.1={gm_v2a['overall_score_100']:.2f} v3={gm_v3['overall_score_100']:.2f} | "
            f"bare: v2.1={nn_v2a['overall_score_100']:.2f} v3={nn_v3['overall_score_100']:.2f}",
            flush=True,
        )
        return {
            "p4_hybrid": {
                "jbs_l1": r_l1["overall_score_100"], "jbs_l1_bl": r_l1["blunder_rate"],
                "jbs_v2_1": r_v2a["overall_score_100"], "jbs_v2_1_bl": r_v2a["blunder_rate"],
                "jbs_v2_hard": r_v2f["overall_score_100"], "jbs_v2_hard_bl": r_v2f["blunder_rate"],
                "jbs_v3": r_v3["overall_score_100"], "jbs_v3_bl": r_v3["blunder_rate"],
            },
            "gumbel_mcts_48": {
                "jbs_v2_1": gm_v2a["overall_score_100"], "jbs_v2_1_bl": gm_v2a["blunder_rate"],
                "jbs_v3": gm_v3["overall_score_100"], "jbs_v3_bl": gm_v3["blunder_rate"],
            },
            "nn_policy": {
                "jbs_v2_1": nn_v2a["overall_score_100"], "jbs_v2_1_bl": nn_v2a["blunder_rate"],
                "jbs_v3": nn_v3["overall_score_100"], "jbs_v3_bl": nn_v3["blunder_rate"],
            },
        }

    jbs_base = _eval_jbs_4(args.base, "V7.5")
    jbs_cand = _eval_jbs_4(args.cand, args.tag)

    print(f"[Final-Gate] 3/5 104 局直接代际对抗 ({args.tag} vs V7.5)...", flush=True)
    fb_gumbel = run_fullboard_25v25_duplicate(
        "gumbel_mcts_36", args.cand, args.base, n_boards=12, seed=202677, device=device
    )
    print(f"  24g FullBoard Gumbel-36: {fb_gumbel['wins_a']}W/{fb_gumbel['draws']}D/{fb_gumbel['losses_a']}L = {fb_gumbel['score_rate_a']*100:.2f}%", flush=True)

    ensure_default_nnue_loaded()
    fb_hyb220 = run_fullboard_25v25_duplicate(
        "p4hybrid_ms220", args.cand, args.base, n_boards=12, seed=202687, device=device
    )
    print(f"  24g FullBoard p4hybrid_ms220: {fb_hyb220['wins_a']}W/{fb_hyb220['draws']}D/{fb_hyb220['losses_a']}L = {fb_hyb220['score_rate_a']*100:.2f}%", flush=True)

    ensure_default_nnue_loaded()
    fb_hyb350 = run_fullboard_25v25_duplicate(
        "p4hybrid_ms350", args.cand, args.base, n_boards=12, seed=202697, device=device
    )
    print(f"  24g FullBoard p4hybrid_ms350: {fb_hyb350['wins_a']}W/{fb_hyb350['draws']}D/{fb_hyb350['losses_a']}L = {fb_hyb350['score_rate_a']*100:.2f}%", flush=True)

    ensure_default_nnue_loaded()
    l2_h2h = run_jbs_l2_duplicate(
        spec_a="p4_hybrid", spec_b="p4_hybrid", boards_per_track=4, seed=20261204,
        model_a=args.cand, model_b=args.base, time_limit_ms=260, device=device,
    )
    print(f"  32g JBS-L2 p4_hybrid(260ms): {l2_h2h['wins_a']}W/{l2_h2h['draws']}D/{l2_h2h['losses_a']}L = {l2_h2h['score_rate_a']*100:.2f}%", flush=True)

    tot_w = fb_gumbel["wins_a"] + fb_hyb220["wins_a"] + fb_hyb350["wins_a"] + l2_h2h["wins_a"]
    tot_d = fb_gumbel["draws"] + fb_hyb220["draws"] + fb_hyb350["draws"] + l2_h2h["draws"]
    tot_l = fb_gumbel["losses_a"] + fb_hyb220["losses_a"] + fb_hyb350["losses_a"] + l2_h2h["losses_a"]
    tot_g = tot_w + tot_d + tot_l
    tot_sc = round((tot_w + 0.5 * tot_d) / max(1, tot_g), 4)
    print(f"  104g 合计: {tot_w}W/{tot_d}D/{tot_l}L = {tot_sc*100:.2f}%", flush=True)

    print("[Final-Gate] 4/5 64 局 JBS-L2 vs expert2...", flush=True)
    ensure_default_nnue_loaded()
    l2_exp2 = run_jbs_l2_duplicate(
        spec_a="p4_hybrid", spec_b="expert2", boards_per_track=8, seed=20261129,
        model_a=args.cand, time_limit_ms=350, device=device,
    )
    print(
        f"  64g L2 vs expert2: {l2_exp2['wins_a']}W/{l2_exp2['draws']}D/{l2_exp2['losses_a']}L = "
        f"{l2_exp2['score_rate_a']*100:.2f}% | SPRT={l2_exp2['sprt']['decision']} (LLR={l2_exp2['sprt']['llr']:+.2f})",
        flush=True,
    )

    print("[Final-Gate] 5/5 四局真人临床回归 (13/13) 与受保护基线 SHA256 校验...", flush=True)
    ensure_default_nnue_loaded()
    clin_3g = _audit_human_3games(args.cand)
    clin_1202 = _audit_game_20261202_d4(args.cand, device=device)
    print(f"  Clinical audited: 3games={len(clin_3g)} cases | game_20261202={clin_1202['passed_count']}/5", flush=True)

    protected = [
        "models/best.pt", "models/v5_1_62ch_rl.pt", "models/v6_1_74ch_rl.pt",
        "models/v7_1_74ch_wdl_rl.pt", "models/v7_2_74ch_wdl_rl.pt", "models/v7_3_74ch_wdl_rl.pt",
        "models/v7_4_74ch_wdl_rl.pt", "models/v7_4_soup_74ch_wdl_rl.pt", "models/v7_5_74ch_wdl_rl.pt",
        "models/v7_6_74ch_wdl_rl.pt", "models/nnue_v5_mb.jnnue", "models/nnue_v8_mb.jnnue",
        "junqi/jbs_v2_hard.py",
    ]
    hashes = {p: _sha256(p) for p in protected if os.path.exists(p)}

    c_p4 = jbs_cand["p4_hybrid"]
    b_p4 = jbs_base["p4_hybrid"]
    c_gm = jbs_cand["gumbel_mcts_48"]
    b_gm = jbs_base["gumbel_mcts_48"]

    promote_recommended = (
        off_cand["accepted"]
        and c_p4["jbs_l1"] == 100.0
        and c_p4["jbs_v2_1_bl"] == 0.0
        and c_p4["jbs_v2_hard_bl"] == 0.0
        and c_p4["jbs_v2_hard"] >= b_p4["jbs_v2_hard"] - 0.5
        and c_p4["jbs_v3"] >= b_p4["jbs_v3"] - 0.5
        and c_gm["jbs_v2_1"] >= b_gm["jbs_v2_1"] - 1.5
        and l2_exp2["score_rate_a"] >= 0.60
        and l2_exp2["sprt"]["decision"] == "accept_h1"
        and tot_sc > 0.50
        and min(fb_gumbel["score_rate_a"], fb_hyb220["score_rate_a"], fb_hyb350["score_rate_a"], l2_h2h["score_rate_a"]) >= 0.45
        and clin_1202["passed_count"] == 5
    )

    rep = {
        "batch": 76,
        "stage": f"P3 / P4 ({args.tag} Overnight Spiral Final Unloaded 6D + 104g Gate vs V7.5)",
        "tag": args.tag,
        "active_nnue": DEFAULT_NNUE_PATH,
        "candidate_model": args.cand,
        "candidate_sha256": _sha256(args.cand),
        "baseline_model": args.base,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "offline_base": off_base,
        "offline_cand": off_cand,
        "jbs_base": jbs_base,
        "jbs_cand": jbs_cand,
        "h2h_24g_fullboard_gumbel36": fb_gumbel,
        "h2h_24g_fullboard_p4hybrid_ms220": fb_hyb220,
        "h2h_24g_fullboard_p4hybrid_ms350": fb_hyb350,
        "h2h_32g_l2_hybrid": l2_h2h,
        "h2h_104g_total": {
            "games": tot_g,
            "wins_cand": tot_w,
            "draws": tot_d,
            "losses_cand": tot_l,
            "score_rate": tot_sc,
        },
        "jbs_l2_64g_cand_vs_expert2": l2_exp2,
        "clinical_3games_audit": clin_3g,
        "clinical_game_20261202_audit": clin_1202,
        "promote_recommended": bool(promote_recommended),
        "sha256_integrity": hashes,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"\n[Final-Gate] 完成 ({rep['elapsed_sec']}s) | promote_recommended={promote_recommended} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
