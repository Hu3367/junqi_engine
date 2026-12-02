"""第六十九批终极加赛门控（阶段：P4）：
空载检验三冠王融合模型 `models/v7_4_soup_74ch_wdl_rl.pt` (融合 1,088 局自博弈轨迹：0.40 V7.4 + 0.35 V7.2 + 0.25 V7.3)：
1. `p1_v7_74ch/test` + `macro_val` + `blunder_val` + 三大 `JBS` 标准靶场；
2. `JBS-L2` 64 局对阵 `expert2` (350ms)；
3. 32 局 `JBS-L2` `p4_hybrid` 直面对决 `V7.2` (260ms)；
4. 24 局 `ply 0` 全盘 25v25 `p4hybrid_ms220` 直面对决 `V7.2`；
5. 三局真人全部 8 处临床分水岭复测。
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
from junqi.net import JunqiNet
from junqi.nnue import ensure_default_nnue_loaded
from junqi.strategic_sandbox import build_macro_contrastive_tensors
from junqi.train_rl import value_acceptance
from junqi.train_value_distill import evaluate_value_health, load_p1_arrays
from scripts.eval_v7_1_macro_gate import _audit_human_3games
from scripts.eval_v7_3_grand_gate import run_fullboard_25v25_duplicate
from scripts.train_v7_0_wdl_macro import evaluate_hard_npz, evaluate_macro_val_suite


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert ensure_default_nnue_loaded()

    cand = "models/v7_4_soup_74ch_wdl_rl.pt"
    v7_2 = "models/v7_2_74ch_wdl_rl.pt"

    net = JunqiNet.load_from_file(cand, device=device)
    p1_te = load_p1_arrays("datasets/p1_v7_74ch", "test")
    vh = evaluate_value_health(net, p1_te["x"], p1_te["y"], p1_te["v"], device=device)
    v_ok, v_detail = value_acceptance(vh)
    assert v_ok, v_detail
    va_macro = build_macro_contrastive_tensors(n_groups=180, seed=202674 + 99)
    mv = evaluate_macro_val_suite(net, va_macro, device=device)
    bv = evaluate_hard_npz(net, "datasets/blunder_bank_w3_apk_clock_62ch/val.npz", device=device)
    del net
    torch.cuda.empty_cache()

    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)

    ag = make_jbs_agent("p4_hybrid", model_path=cand, time_limit_ms=350, device=device)
    r_l1 = evaluate_jbs_l1(ag, p_l1, o_l1)
    r_v2a = evaluate_jbs_v2_1_audited(ag, p_v2a, o_v2a)
    r_v2f = evaluate_jbs_v2_hard(ag, p_v2f, o_v2f)
    assert r_l1["overall_score_100"] == 100.0
    assert r_v2a["blunder_rate"] == 0.0
    assert r_v2f["blunder_rate"] == 0.0

    l2_exp = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        seed=20261129,
        model_a=cand,
        time_limit_ms=350,
        device=device,
    )
    print(f"[SOUP | L2 64g vs expert2] {l2_exp['wins_a']}W/{l2_exp['draws']}D/{l2_exp['losses_a']}L score={l2_exp['score_rate_a']:.4f} sprt={l2_exp['sprt']['decision']}", flush=True)

    h2h_l2 = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="p4_hybrid",
        boards_per_track=4,
        seed=20261133,
        model_a=cand,
        model_b=v7_2,
        time_limit_ms=260,
        device=device,
    )
    print(f"[SOUP | L2 32g vs V7.2] {h2h_l2['wins_a']}W/{h2h_l2['draws']}D/{h2h_l2['losses_a']}L score={h2h_l2['score_rate_a']:.4f}", flush=True)

    fb_hyb = run_fullboard_25v25_duplicate(
        "p4hybrid_ms220", cand, v7_2, n_boards=12, seed=202688, device=device
    )
    print(f"[SOUP | Full-Board 24g p4hybrid vs V7.2] {fb_hyb['wins_a']}W/{fb_hyb['draws']}D/{fb_hyb['losses_a']}L score={fb_hyb['score_rate_a']:.4f}", flush=True)

    clinical = _audit_human_3games(cand)

    rep = {
        "candidate": cand,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "p1_v7_test_value_health": vh,
        "macro_val": mv,
        "blunder_val": bv,
        "jbs_l1": r_l1["overall_score_100"],
        "jbs_v2_1_audited": r_v2a["overall_score_100"],
        "jbs_v2_hard_frozen": r_v2f["overall_score_100"],
        "jbs_l2_64g_vs_expert2": l2_exp,
        "h2h_32g_l2_vs_v7_2": h2h_l2,
        "h2h_24g_fullboard_hybrid_vs_v7_2": fb_hyb,
        "clinical_3games_audit": clinical,
    }
    out_p = "reports/v7_4_soup_gate_eval.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {out_p} ({rep['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
