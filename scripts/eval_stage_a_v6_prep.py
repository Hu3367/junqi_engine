"""Stage A (P1/P4) authoritative evaluation script:
- JBS-L1 (36 puzzles) for expert3_nnue40 & p4_hybrid
- JBS-v2 Hard (90 puzzles) for expert3_nnue40 & p4_hybrid
- JBS-L2 64-game duplicate match: p4_hybrid vs expert2
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from junqi.jbs_suite import (
    _compute_oracle_scores,
    build_jbs_l1_puzzles,
    evaluate_jbs_l1,
    make_jbs_agent,
    run_jbs_l2_duplicate,
)
from junqi.jbs_v2_hard import (
    build_jbs_v2_hard_puzzles,
    compute_jbs_v2_oracle_scores,
    evaluate_jbs_v2_hard,
)
from junqi.nnue import DEFAULT_NNUE_PATH, ensure_default_nnue_loaded


def main() -> None:
    t0 = time.perf_counter()
    ensure_default_nnue_loaded()

    p1 = build_jbs_l1_puzzles()
    o1 = _compute_oracle_scores(p1)
    p2 = build_jbs_v2_hard_puzzles()
    o2 = compute_jbs_v2_oracle_scores(p2, oracle_depth=6, oracle_ms=250)

    ag_exp = make_jbs_agent("expert3_nnue40", time_limit_ms=350)
    ag_hyb = make_jbs_agent("p4_hybrid", time_limit_ms=350)

    l1_exp = evaluate_jbs_l1(ag_exp, p1, o1)
    l1_hyb = evaluate_jbs_l1(ag_hyb, p1, o1)
    print(f"[JBS-L1] expert3_nnue40={l1_exp['overall_score_100']:.2f} (blun={l1_exp['blunder_rate']:.4f}) | "
          f"p4_hybrid={l1_hyb['overall_score_100']:.2f} (blun={l1_hyb['blunder_rate']:.4f})")

    v2_exp = evaluate_jbs_v2_hard(ag_exp, p2, o2)
    v2_hyb = evaluate_jbs_v2_hard(ag_hyb, p2, o2)
    print(f"[JBS-v2] expert3_nnue40={v2_exp['overall_score_100']:.2f} (top1={v2_exp['top1_rate']:.4f}, blun={v2_exp['blunder_rate']:.4f})")
    for k, v in v2_exp["dimensions"].items():
        print(f"   exp {k}: {v['score_100']:.2f}")
    print(f"[JBS-v2] p4_hybrid     ={v2_hyb['overall_score_100']:.2f} (top1={v2_hyb['top1_rate']:.4f}, blun={v2_hyb['blunder_rate']:.4f})")
    for k, v in v2_hyb["dimensions"].items():
        print(f"   hyb {k}: {v['score_100']:.2f}")

    l2_res = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        time_limit_ms=260,
        seed=20261128,
    )
    print(f"[JBS-L2 64g] p4_hybrid vs expert2: {l2_res['wins_a']}W/{l2_res['draws']}D/{l2_res['losses_a']}L "
          f"score={l2_res['score_rate_a']:.4f} sprt={l2_res['sprt']['decision']}")

    out = {
        "stage": "V6-Roadmap Stage A (P1/P4: Subtree NNUE v4 + Single-Hunter Pin + Countermove/2-Tier LMR)",
        "default_nnue": DEFAULT_NNUE_PATH,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "jbs_l1": {
            "expert3_nnue40": {
                "score_100": l1_exp["overall_score_100"],
                "top1_rate": l1_exp["top1_rate"],
                "blunder_rate": l1_exp["blunder_rate"],
                "missed": [m["id"] for m in l1_exp["missed_puzzles"]],
            },
            "p4_hybrid": {
                "score_100": l1_hyb["overall_score_100"],
                "top1_rate": l1_hyb["top1_rate"],
                "blunder_rate": l1_hyb["blunder_rate"],
                "missed": [m["id"] for m in l1_hyb["missed_puzzles"]],
            },
        },
        "jbs_v2_hard": {
            "expert3_nnue40": {
                "score_100": v2_exp["overall_score_100"],
                "top1_rate": v2_exp["top1_rate"],
                "blunder_rate": v2_exp["blunder_rate"],
                "dimensions": v2_exp["dimensions"],
                "missed": [(m["id"], m["score"], m["chosen"]) for m in v2_exp["missed_puzzles"]],
            },
            "p4_hybrid": {
                "score_100": v2_hyb["overall_score_100"],
                "top1_rate": v2_hyb["top1_rate"],
                "blunder_rate": v2_hyb["blunder_rate"],
                "dimensions": v2_hyb["dimensions"],
                "missed": [(m["id"], m["score"], m["chosen"]) for m in v2_hyb["missed_puzzles"]],
            },
        },
        "jbs_l2_64g": l2_res,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/stage_a_hybrid_nnue_pin_eval.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Saved reports/stage_a_hybrid_nnue_pin_eval.json")


if __name__ == "__main__":
    main()
