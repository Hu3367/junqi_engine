"""第六十八批终验增补脚本（阶段：P1 / P4）：
在 `V7.2` 在全盘 25v25 (4W/18D/2L & 2W/14D/0L) 正面战胜候选 `V7.3` 后，
空载实测【第六十八批 C++ 根渴望窗口 + 多核历史回流 + 200ms+ 快钟双阶段走廊 + <1排长安全走廊】搭载 `models/v7_2_74ch_wdl_rl.pt` 的完整表现：
1. 三大标准靶场：`JBS-L1 (36)`、`JBS-v2.1 Audited (100)`、冻结 `JBS-v2 Hard (90)`；
2. `JBS-L2` 64 局 `p4_hybrid(v7_2, 350ms)` vs 同步增强后的 `expert2`；
3. 48 局快钟 `p4_hybrid(v7_2, 260ms)` vs `p4_hybrid(v6_1, 260ms)`；
4. 三局真人全部 8 处临床分水岭搜索深度与模拟数复测。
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
from junqi.nnue import ensure_default_nnue_loaded
from scripts.eval_v7_1_macro_gate import _audit_human_3games


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert ensure_default_nnue_loaded()

    v7_2 = "models/v7_2_74ch_wdl_rl.pt"
    v6_1 = "models/v6_1_74ch_rl.pt"

    p_l1 = build_jbs_l1_puzzles()
    o_l1 = _compute_oracle_scores(p_l1)
    p_v2a = build_jbs_v2_1_audited_puzzles()
    o_v2a = compute_jbs_v2_oracle_scores(p_v2a, oracle_depth=6, oracle_ms=250)
    p_v2f = build_jbs_v2_hard_puzzles()
    o_v2f = compute_jbs_v2_oracle_scores(p_v2f, oracle_depth=6, oracle_ms=250)

    ag = make_jbs_agent("p4_hybrid", model_path=v7_2, time_limit_ms=350, device=device)
    r_l1 = evaluate_jbs_l1(ag, p_l1, o_l1)
    r_v2a = evaluate_jbs_v2_1_audited(ag, p_v2a, o_v2a)
    r_v2f = evaluate_jbs_v2_hard(ag, p_v2f, o_v2f)
    print(
        f"[V7.2+B68 | JBS] L1={r_l1['overall_score_100']:.2f} | "
        f"v2.1={r_v2a['overall_score_100']:.2f} (top1={r_v2a['top1_rate']:.4f}, bl={r_v2a['blunder_rate']:.4f}) | "
        f"v2-Frozen={r_v2f['overall_score_100']:.2f} (bl={r_v2f['blunder_rate']:.4f})",
        flush=True,
    )

    l2_exp = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="expert2",
        boards_per_track=8,
        seed=20261129,
        model_a=v7_2,
        time_limit_ms=350,
        device=device,
    )
    print(
        f"[V7.2+B68 | L2 64g vs expert2] {l2_exp['wins_a']}W/{l2_exp['draws']}D/{l2_exp['losses_a']}L "
        f"score={l2_exp['score_rate_a']:.4f} sprt={l2_exp['sprt']['decision']}",
        flush=True,
    )

    h2h_260 = run_jbs_l2_duplicate(
        spec_a="p4_hybrid",
        spec_b="p4_hybrid",
        boards_per_track=6,
        seed=20261130,
        model_a=v7_2,
        model_b=v6_1,
        time_limit_ms=260,
        device=device,
    )
    print(
        f"[V7.2+B68 | 260ms 48g V7.2 vs V6.1] {h2h_260['wins_a']}W/{h2h_260['draws']}D/{h2h_260['losses_a']}L "
        f"score={h2h_260['score_rate_a']:.4f} sprt={h2h_260['sprt']['decision']}",
        flush=True,
    )

    clinical = _audit_human_3games(v7_2)

    out = {
        "batch": 68,
        "production_model": v7_2,
        "decision": "retain_v7_2_default_with_batch68_cpp_and_hybrid_upgrades",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "jbs_l1": {
            "score_100": r_l1["overall_score_100"],
            "top1_rate": r_l1["top1_rate"],
            "blunder_rate": r_l1["blunder_rate"],
        },
        "jbs_v2_1_audited": {
            "score_100": r_v2a["overall_score_100"],
            "top1_rate": r_v2a["top1_rate"],
            "blunder_rate": r_v2a["blunder_rate"],
            "dimensions": {k: v["score_100"] for k, v in r_v2a["dimensions"].items()},
        },
        "jbs_v2_hard_frozen": {
            "score_100": r_v2f["overall_score_100"],
            "top1_rate": r_v2f["top1_rate"],
            "blunder_rate": r_v2f["blunder_rate"],
        },
        "jbs_l2_64g_vs_expert2": l2_exp,
        "h2h_48g_260ms_v7_2_vs_v6_1": h2h_260,
        "clinical_3games_audit": clinical,
    }
    out_p = "reports/batch68_v7_2_engine_boost_eval.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {out_p} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
